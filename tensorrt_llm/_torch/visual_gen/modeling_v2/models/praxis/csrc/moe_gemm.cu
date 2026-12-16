// Grouped BF16 GEMMs for praxis.moe_experts on SM120 (RTX PRO 6000): cp.async multistage pipeline,
// ldmatrix + mma.sync.m16n8k16 (bf16 in, fp32 accumulate), K ascending in k16 steps with the accumulator
// carried (no split-K): every output is the same chain of mma instructions as main's Triton kernels
// (kernels/moe_triton.py), so the outputs are bitwise equal whatever the tile shape.
//
//   fc1  act[row, n] = bf16(silu(bf16(gate)) * bf16(up)), up / gate = x[token(row)] . fc1[e][n] / fc1[e][H + n]
//        silu(g) = g / (1 + exp(-g)) with IEEE division and the accurate expf (no fast math)
//   fc2  picks[pick(row), n] = bf16(acc * w[pick(row)]), acc = act[row] . fc2[e][n]
//
// Rows: main's expert-sorted order (moe_triton.align with block_m = PAD), counts = [cnt E | pad_start E | .].
// Tiles (mixed M): each expert's PAD-padded rows are cut into 128-row tiles and one tail tile of 32, 64 or
// 96 rows. A CTA computes a (32 * MI) x 256 tile over K in 32-wide k-tiles with 8 warps (2 x 4, warp tile
// 16 * MI x 64), MI = rows / 32. fc1's B tile interleaves up and gate rows per warp column (32 up + 32 gate
// rows), so the SwiGLU epilogue is per thread. Epilogues stage the bf16 tile in shared memory and store whole
// rows.
// Tile order (order_kernel, the scheduler): tinfo[num_m] lists (expert, local tile) per tile position, read
// through main's group-M swizzle. Experts with more than `thr` padded rows (compute-heavy, the expert's weights
// read once for many rows) and the others (weight-stream-heavy) form two streams, each in expert index order,
// merged in proportion to their cumulative rows, so every window of concurrent CTAs mixes tensor-bound and
// DRAM-bound tiles (measured: experiments/czeo/moe79/sweep.py), when the big stream's rows per expert are at
// least twice the small stream's (skewed routing). Otherwise, or thr < 0: expert index order. The order only
// decides which CTA computes a tile and when: each tile's MMA chain and epilogue are unchanged, so every
// output is bitwise the same whatever the order.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int BK = 32;        // 64 bytes per smem row = 4 x 16 B chunks
constexpr int BM = 128;       // rows of a full tile
constexpr int BN = 256;       // B rows per tile (fc1: 128 up + 128 gate columns)
constexpr int WM = 2, WN = 4;
constexpr int NT = WM * WN * 32;
constexpr int STAGES = 4;
constexpr int STAGE_BYTES = (BM + BN) * BK * 2;
constexpr int SMEM_BYTES = STAGES * STAGE_BYTES;   // 96 KB

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  int n = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
// L2 policy (PRAXIS_MOE_L2_POLICY, a bit set per launch; 0 = main's kernels). Cache hints, CTA order and
// discarding dead lines only: no value, MMA chain or epilogue changes, so every output is bitwise the same.
constexpr int L2_B_EF = 1;       // (a) weight (B) cp.async with an L2 evict_first policy
constexpr int L2_REV = 2;        // (b) fc2 (MODE 1 / 2): tile positions walked in reverse (act read LIFO)
constexpr int L2_ST_EL = 4;      // (c) MODE 0 act stores / MODE 2 slot stores evict_last; their readers
                                 //     (fc2's act loads, the finalize slot loads) demote them to evict_normal
constexpr int L2_DISCARD = 8;    // (d) MODE 2: discard.global.L2 a finalized token's slot lines (dead)
constexpr int L2_A_EL = 16;      // (e) fc1's x gathers evict_last
constexpr int L2_PF256 = 32;     //     B cp.async with .L2::256B prefetch

__device__ __forceinline__ uint64_t pol_evict_first() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ uint64_t pol_evict_normal() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}

// cp.async 16 B with an optional L2 cache policy (HINT) and 256 B L2 prefetch (PF)
template <bool HINT, bool PF>
__device__ __forceinline__ void cp_async16_l2(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  int n = pred ? 16 : 0;
  if (HINT && PF)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint.L2::256B [%0], [%1], 16, %2, %3;\n" ::"r"(dst),
                 "l"(src), "r"(n), "l"(pol));
  else if (HINT)
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src),
                 "r"(n), "l"(pol));
  else if (PF)
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
  else
    cp_async16(dst, src, pred);
}

__device__ __forceinline__ void st16_l2(void* dst, const uint4& v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n" ::"l"(dst), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w), "l"(pol)
               : "memory");
}
__device__ __forceinline__ uint4 ldcg16_l2(const void* src, uint64_t pol) {
  uint4 v;
  asm volatile("ld.global.cg.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src), "l"(pol)
               : "memory");
  return v;
}
__device__ __forceinline__ void discard_l2_line(const void* p) {
  asm volatile("discard.global.L2 [%0], 128;\n" ::"l"(p) : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// EARLY (PRAXIS_MOE_FC2_EARLY, kernels/moe_cuda.py; idea 149): scheduling only. fc1 (MODE 0) triggers its
// PDL dependents at entry and, after its tile's act stores, releases them (the block barrier, then tid 0's
// __threadfence and one atomicAdd on ready[tile]); fc2 (MODE 1 / 2), launched with programmatic stream
// serialization behind fc1, waits per tile until ready[tile] == fc1's num_n (an acquire load) before its
// mainloop reads act (cp.async.cg: L2, coherent). Integer counters only order CTAs: every tile's MMA chain
// and epilogue are unchanged, so every output is bitwise main's. EARLY false is main's kernel.
__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
}

// Debug builds only (experiments/czeo/moe149): MOE_TRACE records per CTA (smid, start, spin end, end) in
// %globaltimer ns; MOE_STRESS adds pseudo-random __nanosleep delays to fc1 (entry and before the release).
#ifdef MOE_TRACE
__device__ unsigned long long* g_trace[3];
__device__ __forceinline__ unsigned long long gtimer() {
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}
struct TraceGuard {
  unsigned long long* p;
  __device__ explicit TraceGuard(int mode) {
    p = g_trace[mode];
    if (p != nullptr && threadIdx.x == 0) {
      unsigned s;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
      p += (long)blockIdx.x * 4;
      p[0] = s;
      p[1] = gtimer();
      p[2] = 0;
    }
  }
  __device__ void mark() {
    if (p != nullptr && threadIdx.x == 0) p[2] = gtimer();
  }
  __device__ ~TraceGuard() {
    if (p != nullptr && threadIdx.x == 0) p[3] = gtimer();
  }
};
#endif
#ifdef MOE_STRESS
__device__ __forceinline__ void stress_sleep(unsigned salt) {
  if (threadIdx.x == 0) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    unsigned h = (unsigned)(t >> 5) ^ (blockIdx.x * 2654435761u) ^ (salt * 40503u);
    h ^= h >> 13;
    h *= 0x5bd1e995u;
    h ^= h >> 15;
    if ((h & 7) == 0) __nanosleep(h % 40000u);   // 1 CTA in 8: up to ~40 us
  }
  __syncthreads();
}
#endif

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}

__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// byte offset of (row, 16 B chunk) in a [rows][BK] bf16 tile, XOR-swizzled so ldmatrix is conflict-free
__device__ __forceinline__ uint32_t swz(int row, int chunk) {
  return (uint32_t)((row * 4 + (chunk ^ ((row >> 1) & 3))) * 16);
}

__device__ __forceinline__ float silu_ref(float g) {
  // torch's silu as main's Triton epilogue: div_rn(g, 1 + exp(-g))
  return __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  __nv_bfloat162 v;
  v.x = __float2bfloat16_rn(a);
  v.y = __float2bfloat16_rn(b);
  return *reinterpret_cast<uint32_t*>(&v);
}

struct TileArgs {
  const __nv_bfloat16* A;
  const __nv_bfloat16* W;   // this expert's [rows, K] weights
  __nv_bfloat16* out;
  int K, HN, top_k, pid_n, row0, valid;
};

// One tile of MI m16 tiles per warp row (tile rows 32 * MI); MODE 0 fc1, 1 fc2.
template <int MODE, int MI, int POL>
__device__ __forceinline__ void tile_compute(const TileArgs& t, uint8_t* smem, const int* s_pick,
                                             const float* s_w) {
  constexpr bool B_HINT = (POL & L2_B_EF) != 0, B_PF = (POL & L2_PF256) != 0;
  // A: fc1's x gathers evict_last (e); fc2's act loads evict_normal under (c), demoting fc1's evict_last act
  constexpr bool A_HINT = MODE == 0 ? (POL & L2_A_EL) != 0 : (POL & L2_ST_EL) != 0;
  constexpr bool ST_HINT = (POL & L2_ST_EL) != 0 && MODE != 1;
  uint64_t pol_b = 0, pol_a = 0, pol_st = 0;
  if (B_HINT) pol_b = pol_evict_first();
  if (A_HINT) pol_a = MODE == 0 ? pol_evict_last() : pol_evict_normal();
  if (ST_HINT) pol_st = pol_evict_last();
  constexpr int ROWS = 32 * MI;
  constexpr int A_CHUNKS = (ROWS * 4 + NT - 1) / NT;
  constexpr int B_CHUNKS = BN * 4 / NT;
  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int warp_m = warp / WN, warp_n = warp % WN;
  const int K = t.K;

  const __nv_bfloat16* a_src[A_CHUNKS];
  bool a_ok[A_CHUNKS], a_issue[A_CHUNKS];
  uint32_t a_dst[A_CHUNKS];
#pragma unroll
  for (int i = 0; i < A_CHUNKS; ++i) {
    int idx = tid + i * NT;
    int r = idx >> 2, c = idx & 3;
    a_issue[i] = r < ROWS;
    a_ok[i] = r < t.valid;
    const int rr = a_ok[i] ? r : 0;
    long arow = MODE == 0 ? (long)(s_pick[rr] / t.top_k) : (long)(t.row0 + rr);
    a_src[i] = t.A + arow * K + c * 8;
    a_dst[i] = swz(r, c);
  }
  const __nv_bfloat16* b_src[B_CHUNKS];
  uint32_t b_dst[B_CHUNKS];
#pragma unroll
  for (int i = 0; i < B_CHUNKS; ++i) {
    int idx = tid + i * NT;
    int r = idx >> 2, c = idx & 3;
    long wrow;
    if (MODE == 0) {
      int g = r >> 6, h = r & 63;   // per warp column: 32 up rows, then 32 gate rows
      int col = t.pid_n * (BN / 2) + g * 32 + (h & 31);
      wrow = (h < 32 ? 0 : t.HN) + col;
    } else {
      wrow = (long)t.pid_n * BN + r;
    }
    b_src[i] = t.W + wrow * K + c * 8;
    b_dst[i] = BM * BK * 2 + swz(r, c);
  }

  const uint32_t sbase = smem_u32(smem);
  auto load_stage = [&](int stage, int kt) {
    const uint32_t st = sbase + stage * STAGE_BYTES;
    const int koff = kt * BK;
#pragma unroll
    for (int i = 0; i < A_CHUNKS; ++i)
      if (a_issue[i]) cp_async16_l2<A_HINT, false>(st + a_dst[i], a_src[i] + koff, a_ok[i], pol_a);
#pragma unroll
    for (int i = 0; i < B_CHUNKS; ++i) cp_async16_l2<B_HINT, B_PF>(st + b_dst[i], b_src[i] + koff, true, pol_b);
  };

  float acc[MI][8][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;

  const int KT = K / BK;
#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) {
    if (s < KT) load_stage(s, s);
    cp_commit();
  }

  const int a_row_l = warp_m * (16 * MI) + (lane & 15);
  const int a_chk_l = lane >> 4;
  const int b_row_l = warp_n * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int b_chk_l = (lane >> 3) & 1;

  uint32_t af[2][MI][4], bfr[2][8][2];
  auto load_frags = [&](int buf, int stage, int ks) {
    const uint32_t sa = sbase + stage * STAGE_BYTES, sb = sa + BM * BK * 2;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm_x4(af[buf][mi], sa + swz(a_row_l + mi * 16, ks * 2 + a_chk_l));
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t r[4];
      ldsm_x4(r, sb + swz(b_row_l + nj * 16, ks * 2 + b_chk_l));
      bfr[buf][2 * nj][0] = r[0];
      bfr[buf][2 * nj][1] = r[1];
      bfr[buf][2 * nj + 1][0] = r[2];
      bfr[buf][2 * nj + 1][1] = r[3];
    }
  };

  // CUTLASS-style multistage mainloop: the fragments of the next k16 step load while this step's mma
  // issue; the k-tile STAGES - 1 ahead is fetched with cp.async into the stage read one tile ago.
  cp_wait<STAGES - 2>();
  __syncthreads();
  int read_stage = 0;
  int write_stage = STAGES - 1;
  int fetch_kt = STAGES - 1;
  load_frags(0, 0, 0);
  for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      if (ks == 1) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        read_stage = read_stage + 1 == STAGES ? 0 : read_stage + 1;
        if (kt + 1 < KT) load_frags(0, read_stage, 0);
      } else {
        load_frags(1, read_stage, 1);
        if (fetch_kt < KT) load_stage(write_stage, fetch_kt);
        cp_commit();
        ++fetch_kt;
        write_stage = write_stage + 1 == STAGES ? 0 : write_stage + 1;
      }
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
          const int njs = (mi & 1) ? 7 - nj : nj;   // serpentine order
          mma16816(acc[mi][njs], af[ks][mi], bfr[ks][njs]);
        }
    }
  }
  cp_wait<0>();
  __syncthreads();   // every warp is done with the pipeline smem: reuse it for the output tile

  // epilogue: bf16 tile into smem (row stride OUT_COLS * 2 + 16 bytes), then whole rows to global
  constexpr int OUT_COLS = MODE == 0 ? BN / 2 : BN;
  constexpr int SROW = OUT_COLS * 2 + 16;
  const int qr = lane >> 2, qc = (lane & 3) * 2;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = warp_m * (16 * MI) + mi * 16 + qr + hh * 8;
      uint8_t* srow = smem + r * SROW;
      if (MODE == 0) {
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          float u0 = bf16_round(acc[mi][nj][hh * 2]), u1 = bf16_round(acc[mi][nj][hh * 2 + 1]);
          float g0 = bf16_round(acc[mi][nj + 4][hh * 2]), g1 = bf16_round(acc[mi][nj + 4][hh * 2 + 1]);
          const int col = warp_n * 32 + nj * 8 + qc;
          *reinterpret_cast<uint32_t*>(srow + col * 2) =
              pack_bf16(__fmul_rn(silu_ref(g0), u0), __fmul_rn(silu_ref(g1), u1));
        }
      } else {
        const float w = s_w[r];
#pragma unroll
        for (int nj = 0; nj < 8; ++nj) {
          const int col = warp_n * 64 + nj * 8 + qc;
          *reinterpret_cast<uint32_t*>(srow + col * 2) =
              pack_bf16(__fmul_rn(acc[mi][nj][hh * 2], w), __fmul_rn(acc[mi][nj][hh * 2 + 1], w));
        }
      }
    }
  __syncthreads();
  constexpr int CHUNKS_PER_ROW = OUT_COLS * 2 / 16;
  for (int idx = tid; idx < t.valid * CHUNKS_PER_ROW; idx += NT) {
    const int r = idx / CHUNKS_PER_ROW, c = idx % CHUNKS_PER_ROW;
    const uint4 v = *reinterpret_cast<const uint4*>(smem + r * SROW + c * 16);
    __nv_bfloat16* dst;
    if (MODE == 0)
      dst = t.out + (long)(t.row0 + r) * t.HN + t.pid_n * OUT_COLS + c * 8;
    else
      dst = t.out + (long)s_pick[r] * t.HN + t.pid_n * OUT_COLS + c * 8;
    if (ST_HINT)
      st16_l2(dst, v, pol_st);
    else
      *reinterpret_cast<uint4*>(dst) = v;
  }
}

// MODE 2 (fc2 + fused finalize): the finalize of main's Triton _finalize_kernel by last arrival. After a
// tile's slot stores, each valid row bumps its (token, n-tile) counter (integer atomics order CTAs only and
// never touch values); the CTA whose row lands a token's last (top_k-th) slot sums that token's 8 slots of
// the n-tile in pick order k = 0..7 in fp32 from 0.f, rounds to bf16, then adds res and skip as main's
// eager bf16 adds: out = bf16(f32(out) + f32(res)), out = bf16(f32(skip) + f32(out)). Which CTA arrives
// last varies; the values summed and their order do not: bitwise main's fc2 + finalize.
struct FinArgs {
  int* arrive;                    // [T * num_n] int32, zeroed per call
  const __nv_bfloat16* res;       // [T, HN] or nullptr
  const __nv_bfloat16* skip;      // [T, HN] or nullptr
  __nv_bfloat16* fout;            // [T, HN]
  int* ready;                     // EARLY: [num_m] int32, zeroed per call (fc1 bumps, fc2 waits); else unused
};

constexpr int FIN_TOPK = 8;

// One token's finalized 8 columns from its 8 slot chunks v (pick order), + res, + skip, stored to fout.
__device__ __forceinline__ void fin_store(const uint4* v, const FinArgs& f, long tok, long col, int HN) {
  uint4 rv = make_uint4(0, 0, 0, 0), sv = make_uint4(0, 0, 0, 0);
  if (f.res) rv = __ldcg(reinterpret_cast<const uint4*>(f.res + tok * HN + col));
  if (f.skip) sv = __ldcg(reinterpret_cast<const uint4*>(f.skip + tok * HN + col));
  const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
  const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
  uint4 o;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&o);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < FIN_TOPK; ++k)
      acc = __fadd_rn(acc, __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&v[k])[j]));
    __nv_bfloat16 ov = __float2bfloat16_rn(acc);
    if (f.res) ov = __float2bfloat16_rn(__fadd_rn(__bfloat162float(ov), __bfloat162float(rb[j])));
    if (f.skip) ov = __float2bfloat16_rn(__fadd_rn(__bfloat162float(sb[j]), __bfloat162float(ov)));
    ob[j] = ov;
  }
  *reinterpret_cast<uint4*>(f.fout + tok * HN + col) = o;
}

// After the tile's slot stores: one block release, each valid row's arrival, a compacted list of the tokens
// whose last slot this tile landed, then all 256 threads finalize them (one 16 B chunk of 8 columns per
// item: the token's 8 slot chunks from L2 / DRAM via ld.global.cg, res, skip). Stage 0 (experiments/czeo/
// moe83, jobs 1225 / 1229 / 1231): a per-warp arrival with the own slot from smem, or 2-4 items per thread
// in flight, were no faster -- the finalize phase is DRAM-bound.
// POL: under L2_ST_EL the slot loads carry evict_normal (demoting the evict_last slot stores); under
// L2_DISCARD, once every thread's slot loads have returned (the block barrier after the loop), the CTA
// discards the finalized tokens' slot lines: each token's n-tile slot is 512 B = 4 whole 128 B lines per
// pick, read by this CTA only, in a fresh torch.empty buffer nothing else reads, so the lines are dead and
// need no write-back.
template <int POL>
__device__ __forceinline__ void fin_block(const __nv_bfloat16* picks, const FinArgs& f, const int* s_pick,
                                          int valid, int HN, int num_n, int pid_n) {
  constexpr bool LD_HINT = (POL & L2_ST_EL) != 0;
  constexpr bool DISCARD = (POL & L2_DISCARD) != 0;
  __shared__ int s_tok[BM];
  __shared__ int s_n;
  const int tid = threadIdx.x;
  if (tid == 0) s_n = 0;
  __threadfence();   // release: this CTA's slot stores are visible device-wide before its arrivals
  __syncthreads();
  if (tid < valid) {
    const int tok = s_pick[tid] / FIN_TOPK;
    const int old = atomicAdd(f.arrive + (long)tok * num_n + pid_n, 1);
    if (old == FIN_TOPK - 1) s_tok[atomicAdd(&s_n, 1)] = tok;   // order in s_tok: work split only
  }
  __syncthreads();
  const int n = s_n;
  if (n == 0) return;
  __threadfence();   // acquire: the other CTAs' slots of these tokens
  constexpr int CPR = BN * 2 / 16;   // 16 B chunks (8 columns) per row of the n-tile
  uint64_t pol_ld = 0;
  if (LD_HINT) pol_ld = pol_evict_normal();
  for (int idx = tid; idx < n * CPR; idx += NT) {
    const int r = idx / CPR, c = idx % CPR;
    const long tok = s_tok[r];
    const long col = (long)pid_n * BN + c * 8;
    uint4 v[FIN_TOPK];
#pragma unroll
    for (int k = 0; k < FIN_TOPK; ++k) {
      const void* src = picks + (tok * FIN_TOPK + k) * HN + col;
      if (LD_HINT)
        v[k] = ldcg16_l2(src, pol_ld);
      else
        v[k] = __ldcg(reinterpret_cast<const uint4*>(src));
    }
    fin_store(v, f, tok, col, HN);
  }
  if (DISCARD) {
    __syncthreads();   // every slot load of this CTA has returned (its values were consumed above)
    constexpr int LPR = BN * 2 / 128;   // 128 B lines per pick row of the n-tile (4)
    for (int idx = tid; idx < n * FIN_TOPK * LPR; idx += NT) {
      const int l = idx % LPR, k = (idx / LPR) % FIN_TOPK, r = idx / (LPR * FIN_TOPK);
      const long tok = s_tok[r];
      discard_l2_line(picks + (tok * FIN_TOPK + k) * HN + (long)pid_n * BN + l * 64);
    }
  }
}

template <int MODE, int POL, bool EARLY>
__global__ void __launch_bounds__(NT, 1)
    moe_gemm_kernel(const __nv_bfloat16* __restrict__ A, const __nv_bfloat16* __restrict__ W,
                    __nv_bfloat16* __restrict__ out, const int* __restrict__ sorted_ids,
                    const int* __restrict__ counts, const int* __restrict__ tinfo, const float* __restrict__ wts,
                    int E, int K, int HN, int top_k, int pad, int num_m, int group_m, long stride_we,
                    FinArgs fin) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_info[4];
  __shared__ int s_pick[BM];
  __shared__ float s_w[BM];
  const int tid = threadIdx.x;
#ifdef MOE_TRACE
  TraceGuard trace(MODE);
#endif
  // EARLY fc1: every CTA lets the PDL-launched fc2 launch at once; fc2's CTAs only take SMs as fc1's drain
  // (the trigger fires once every fc1 CTA has started), and each fc2 tile waits for its ready counter.
  if constexpr (EARLY && MODE == 0) pdl_launch_dependents();
#ifdef MOE_STRESS
  if constexpr (EARLY && MODE == 0) stress_sleep(1);
#endif

  // grid swizzle (main's _swizzle): pid -> (tile, pid_n)
  const int num_n = MODE == 0 ? HN / (BN / 2) : HN / BN;
  const int pid = (MODE != 0 && (POL & L2_REV)) ? (int)gridDim.x - 1 - (int)blockIdx.x : (int)blockIdx.x;
  const int width = group_m * num_n;
  const int group = pid / width;
  const int first_m = group * group_m;
  const int gsize = min(num_m - first_m, group_m);
  const int tile = first_m + (pid % width) % gsize;
  const int pid_n = (pid % width) / gsize;

  {
    if (tid == 0) {
      const int info = tinfo[tile];   // expert | local tile << 8, -1 past the last tile
      if (info < 0) {
        s_info[1] = 0;
      } else {
        const int ex = info & 255;
        const int local = info >> 8;
        s_info[0] = ex;
        const int cnt = counts[ex];
        const int padded = (cnt + pad - 1) / pad * pad - local * BM;
        s_info[1] = min(padded, BM);              // tile rows (32, 64, 96 or 128)
        s_info[2] = min(cnt - local * BM, BM);    // valid rows
        s_info[3] = counts[E + ex] + local * BM;  // first row
      }
    }
    __syncthreads();
  }
  const int rows = s_info[1];
  if (rows <= 0) return;
  TileArgs t;
  t.A = A;
  t.W = W + (long)s_info[0] * stride_we;
  t.out = out;
  t.K = K;
  t.HN = HN;
  t.top_k = top_k;
  t.pid_n = pid_n;
  t.row0 = s_info[3];
  t.valid = s_info[2];
  if (tid < BM) {
    const int p = tid < t.valid ? sorted_ids[t.row0 + tid] : 0;
    s_pick[tid] = p;
    if (MODE != 0) s_w[tid] = tid < t.valid ? wts[p] : 0.f;
  }
  // EARLY fc2 (PDL-launched behind fc1, no griddepcontrol.wait: a documented exception to kernels/pdl.py R1 /
  // R2). Before this point it reads only tinfo / counts / sorted_ids / wts, written by kernels that completed
  // before fc1 started (fc1 is a plain launch), and writes nothing. Its outputs (slots, out, arrive) were
  // allocated before fc1 and fc1's inputs stay referenced past this launch (no WAR alias). act, fc1's output,
  // is read only after tid 0's acquire of ready[tile] == fc1's num_n (K / 128: every fc1 n-tile of this tile
  // position released its stores); padded positions returned above (fc1 skips them too). A CTA-uniform
  // prologue: the wait sits before the block barrier every thread reaches.
  // The waiting thread is the last one (tid >= BM loads no s_pick / s_w), so its acquire overlaps those loads.
  if constexpr (EARLY && MODE != 0) {
    if (tid == NT - 1) {
      const int need = K / (BN / 2);
      while (ld_acquire_gpu(fin.ready + tile) < need) __nanosleep(64);
    }
  }
  __syncthreads();
#ifdef MOE_TRACE
  trace.mark();
#endif
  switch (rows >> 5) {
    case 4: tile_compute<MODE, 4, POL>(t, smem, s_pick, s_w); break;
    case 3: tile_compute<MODE, 3, POL>(t, smem, s_pick, s_w); break;
    case 2: tile_compute<MODE, 2, POL>(t, smem, s_pick, s_w); break;
    default: tile_compute<MODE, 1, POL>(t, smem, s_pick, s_w); break;
  }
  if constexpr (EARLY && MODE == 0) {
#ifdef MOE_STRESS
    stress_sleep(2);
#endif
    // release (cooperative groups' grid-sync pattern): the block barrier orders every thread's act stores
    // before tid 0's gpu-scope fence, then the bump
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(fin.ready + tile, 1);
    }
  }
  if (MODE == 2) fin_block<POL>(out, fin, s_pick, t.valid, HN, num_n, pid_n);
}

// The tile table. Each expert's PAD-padded rows give nt = ceil(p / BM) tiles. Experts with p > thr form the
// "big" stream, the others the "small" stream, each in expert index order with an expert's tiles in order.
// A tile's key is its stream's cumulative padded rows through the tile; the streams are merged by key / the
// stream's total (ties to the big stream), so both streams advance in proportion. thr < 0, an empty stream,
// a stream over MAXT tiles or big-stream rows per expert under twice the small stream's: expert index order
// (main's order). One block of 1024 threads, E <= 256.
// tinfo[pos] = expert | local tile << 8 for pos < total tiles, -1 for total <= pos < num_m.
constexpr int MAXT = 2048;
__global__ void __launch_bounds__(1024) order_kernel(const int* __restrict__ counts, int* __restrict__ tinfo,
                                                     int E, int pad, int num_m, int thr) {
  __shared__ int sc[4][256];   // inclusive scans over experts: big tiles, big rows, small tiles, small rows
  __shared__ int keys[2][MAXT];
  __shared__ int s_nt[256], s_p[256], s_big[256];
  const int t = threadIdx.x;
  if (t < 256) {
    const int c = t < E ? counts[t] : 0;
    const int p = (c + pad - 1) / pad * pad;
    const int nt = (p + BM - 1) / BM;
    const int big = thr >= 0 && p > thr;
    s_nt[t] = nt;
    s_p[t] = p;
    s_big[t] = big;
    sc[0][t] = big ? nt : 0;
    sc[1][t] = big ? p : 0;
    sc[2][t] = big ? 0 : nt;
    sc[3][t] = big ? 0 : p;
  }
  __syncthreads();
  for (int off = 1; off < 256; off <<= 1) {
    int v[4] = {0, 0, 0, 0};
    if (t < 256 && t >= off)
#pragma unroll
      for (int q = 0; q < 4; ++q) v[q] = sc[q][t - off];
    __syncthreads();
    if (t < 256)
#pragma unroll
      for (int q = 0; q < 4; ++q) sc[q][t] += v[q];
    __syncthreads();
  }
  const int tot_t0 = sc[0][255], tot_r0 = sc[1][255], tot_t1 = sc[2][255], tot_r1 = sc[3][255];
  const int total = tot_t0 + tot_t1;
  // experts per stream: merge only when the big stream's rows per expert are at least twice the small
  // stream's (skewed routing); near-uniform counts keep index order
  const int n0 = __syncthreads_count(t < E && s_big[t]);
  const int n1 = __syncthreads_count(t < E && !s_big[t] && s_p[t] > 0);
  const bool merge = thr >= 0 && tot_t0 > 0 && tot_t1 > 0 && tot_t0 <= MAXT && tot_t1 <= MAXT &&
                     (long long)tot_r0 * n1 >= 2LL * tot_r1 * n0;
  if (merge && t < E) {
    const int s = s_big[t] ? 0 : 1;
    const int nt = s_nt[t], p = s_p[t];
    const int toff = sc[2 * s][t] - nt, roff = sc[2 * s + 1][t] - p;
    for (int l = 0; l < nt; ++l) keys[s][toff + l] = roff + min((l + 1) * BM, p);
  }
  __syncthreads();
  for (int j = t; j < num_m; j += blockDim.x) {
    if (j >= total) {
      tinfo[j] = -1;
      continue;
    }
    // j-th tile in expert index order: its expert is the first e whose inclusive tile count exceeds j
    int lo = 0, hi = E - 1;
    while (lo < hi) {
      const int mid = (lo + hi) >> 1;
      if (sc[0][mid] + sc[2][mid] > j) hi = mid; else lo = mid + 1;
    }
    const int e = lo, nt = s_nt[e];
    const int l = j - (sc[0][e] + sc[2][e] - nt);
    int pos = j;
    if (merge) {
      const int s = s_big[e] ? 0 : 1, o = 1 - s;
      const int own = sc[2 * s][e] - nt + l;
      const long long km = keys[s][own];
      const long long tm = s == 0 ? tot_r0 : tot_r1, to = s == 0 ? tot_r1 : tot_r0;
      // the other stream's tiles ahead of this one: key_o / to < key_m / tm, ties to the big stream
      int a = 0, b = o == 0 ? tot_t0 : tot_t1;
      while (a < b) {
        const int mid = (a + b) >> 1;
        const long long lhs = (long long)keys[o][mid] * tm, rhs = km * to;
        if (lhs < rhs || (lhs == rhs && o == 0)) a = mid + 1; else b = mid;
      }
      pos = own + a;
    }
    tinfo[pos] = e | (l << 8);
  }
}

void check(const at::Tensor& A, const at::Tensor& W, const at::Tensor& out, const at::Tensor& sorted_ids,
           const at::Tensor& counts, const at::Tensor& tinfo) {
  TORCH_CHECK(A.is_cuda() && A.scalar_type() == at::kBFloat16 && A.is_contiguous(), "A: contiguous cuda bf16");
  TORCH_CHECK(W.is_cuda() && W.scalar_type() == at::kBFloat16 && W.is_contiguous(), "W: contiguous cuda bf16");
  TORCH_CHECK(out.is_cuda() && out.scalar_type() == at::kBFloat16 && out.is_contiguous(), "out: contiguous bf16");
  TORCH_CHECK(sorted_ids.scalar_type() == at::kInt && counts.scalar_type() == at::kInt &&
                  tinfo.scalar_type() == at::kInt,
              "int32 ids / counts / tinfo");
  TORCH_CHECK(W.size(0) <= 256, "at most 256 experts");
  TORCH_CHECK(W.size(2) % BK == 0, "K multiple of 32");
}

template <int MODE, int POL, bool EARLY>
void launch_pol(const at::Tensor& A, const at::Tensor& W, at::Tensor& out, const at::Tensor& sorted_ids,
                const at::Tensor& counts, const at::Tensor& tinfo, const float* wts, int top_k, int pad,
                int num_m, int group_m, FinArgs fin) {
  const int E = W.size(0);
  const int K = W.size(2);
  const int HN = MODE == 0 ? W.size(1) / 2 : W.size(1);
  const int num_n = MODE == 0 ? HN / (BN / 2) : HN / BN;
  auto kern = moe_gemm_kernel<MODE, POL, EARLY>;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    attr = true;
  }
  const auto stream = at::cuda::getCurrentCUDAStream();
  const auto* a = reinterpret_cast<const __nv_bfloat16*>(A.data_ptr());
  const auto* w = reinterpret_cast<const __nv_bfloat16*>(W.data_ptr());
  auto* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  const int* sid = sorted_ids.data_ptr<int>();
  const int* cnt = counts.data_ptr<int>();
  const int* ti = tinfo.data_ptr<int>();
  if constexpr (EARLY && MODE != 0) {
    // fc2 behind EARLY fc1: programmatic stream serialization (the kernel's ready wait orders the reads)
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(num_m * num_n);
    cfg.blockDim = dim3(NT);
    cfg.dynamicSmemBytes = SMEM_BYTES;
    cfg.stream = stream;
    cudaLaunchAttribute la[1];
    la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    la[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = la;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, a, w, o, sid, cnt, ti, wts, E, K, HN, top_k, pad, num_m,
                                      group_m, (long)W.stride(0), fin));
  } else {
    kern<<<num_m * num_n, NT, SMEM_BYTES, stream>>>(a, w, o, sid, cnt, ti, wts, E, K, HN, top_k, pad, num_m,
                                                     group_m, W.stride(0), fin);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// The policy bits each mode reads; the others are dropped before dispatch.
constexpr int pol_mask(int mode) {
  return mode == 0 ? (L2_B_EF | L2_ST_EL | L2_A_EL | L2_PF256)
                   : mode == 1 ? (L2_B_EF | L2_REV | L2_ST_EL | L2_PF256)
                               : (L2_B_EF | L2_REV | L2_ST_EL | L2_DISCARD | L2_PF256);
}

// Compiled policy sets per mode (each is one more kernel per mode). MOE_L2_STAGE0 (experiments/czeo/moe_l2)
// builds the measured superset.
#ifdef MOE_L2_STAGE0
#define MOE_L2_POLS_0 X(1) X(4) X(5) X(16) X(17) X(20) X(21) X(32) X(33)
#define MOE_L2_POLS_1 X(1) X(2) X(3) X(4) X(5) X(7) X(33)
#define MOE_L2_POLS_2 X(1) X(2) X(3) X(4) X(5) X(8) X(9) X(10) X(11) X(12) X(13) X(14) X(15) X(33)
#else
// served (settings/rtx_pro_6000.py PRAXIS_MOE_L2_POLICY): fc1 (c)+(e), fused fc2 (c)+(d)
// (MODE 1 keeps fc2 bits 12 & its mask = 4 for an explicit fused=False call under the same table)
#define MOE_L2_POLS_0 X(20)
#define MOE_L2_POLS_1 X(4)
#define MOE_L2_POLS_2 X(12)
#endif

template <int MODE>
void launch(const at::Tensor& A, const at::Tensor& W, at::Tensor& out, const at::Tensor& sorted_ids,
            const at::Tensor& counts, const at::Tensor& tinfo, const float* wts, int top_k, int pad, int num_m,
            int group_m, int pol, FinArgs fin = FinArgs{nullptr, nullptr, nullptr, nullptr, nullptr},
            bool early = false) {
  pol &= pol_mask(MODE);
#define X(P)                                                                                               \
  case P:                                                                                                  \
    if (early)                                                                                             \
      launch_pol<MODE, P, true>(A, W, out, sorted_ids, counts, tinfo, wts, top_k, pad, num_m, group_m, fin); \
    else                                                                                                   \
      launch_pol<MODE, P, false>(A, W, out, sorted_ids, counts, tinfo, wts, top_k, pad, num_m, group_m, fin); \
    return;
  switch (pol) {
    X(0)
    default:
      break;
  }
  if constexpr (MODE == 0) {
    switch (pol) { MOE_L2_POLS_0 default: break; }
  } else if constexpr (MODE == 1) {
    switch (pol) { MOE_L2_POLS_1 default: break; }
  } else {
    switch (pol) { MOE_L2_POLS_2 default: break; }
  }
#undef X
  TORCH_CHECK(false, "moe_gemm: L2 policy ", pol, " not compiled for mode ", MODE);
}

}  // namespace

void order(at::Tensor counts, at::Tensor tinfo, int64_t num_experts, int64_t pad, int64_t num_m, int64_t thr) {
  TORCH_CHECK(num_experts <= 256 && (pad == 32 || pad == 64 || pad == 128), "E <= 256, pad 32 / 64 / 128");
  TORCH_CHECK(counts.scalar_type() == at::kInt && tinfo.scalar_type() == at::kInt && tinfo.numel() >= num_m,
              "int32 counts, int32 tinfo of num_m entries");
  order_kernel<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(counts.data_ptr<int>(), tinfo.data_ptr<int>(),
                                                                  (int)num_experts, (int)pad, (int)num_m, (int)thr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fc1_swiglu(at::Tensor x, at::Tensor fc1, at::Tensor act, at::Tensor sorted_ids, at::Tensor counts,
                at::Tensor tinfo, int64_t top_k, int64_t pad, int64_t num_m, int64_t group_m, int64_t pol) {
  check(x, fc1, act, sorted_ids, counts, tinfo);
  TORCH_CHECK(x.size(1) == fc1.size(2), "x width vs fc1 K");
  TORCH_CHECK((fc1.size(1) / 2) % (BN / 2) == 0, "H multiple of 128");
  launch<0>(x, fc1, act, sorted_ids, counts, tinfo, nullptr, top_k, pad, num_m, group_m, (int)pol);
}

void fc2_scatter(at::Tensor act, at::Tensor fc2, at::Tensor picks, at::Tensor wts, at::Tensor sorted_ids,
                 at::Tensor counts, at::Tensor tinfo, int64_t pad, int64_t num_m, int64_t group_m, int64_t pol) {
  check(act, fc2, picks, sorted_ids, counts, tinfo);
  TORCH_CHECK(wts.scalar_type() == at::kFloat && wts.is_contiguous(), "fp32 weights");
  TORCH_CHECK(act.size(1) == fc2.size(2), "act width vs fc2 K");
  TORCH_CHECK(fc2.size(1) % BN == 0, "N multiple of 256");
  launch<1>(act, fc2, picks, sorted_ids, counts, tinfo, wts.data_ptr<float>(), 1, pad, num_m, group_m, (int)pol);
}

// Stage-0 diagnostics: the persisting-L2 set-aside (cudaLimitPersistingL2CacheSize), set and read back.
int64_t persisting_l2(int64_t bytes) {
  if (bytes >= 0) C10_CUDA_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)bytes));
  size_t v = 0;
  C10_CUDA_CHECK(cudaDeviceGetLimit(&v, cudaLimitPersistingL2CacheSize));
  return (int64_t)v;
}

void fc2_finalize(at::Tensor act, at::Tensor fc2, at::Tensor picks, at::Tensor wts, at::Tensor sorted_ids,
                  at::Tensor counts, at::Tensor tstart, at::Tensor arrive, at::Tensor res, at::Tensor skip,
                  at::Tensor out, bool has_res, bool has_skip, int64_t pad, int64_t num_m, int64_t group_m,
                  int64_t pol) {
  check(act, fc2, picks, sorted_ids, counts, tstart);
  TORCH_CHECK(wts.scalar_type() == at::kFloat && wts.is_contiguous(), "fp32 weights");
  TORCH_CHECK(act.size(1) == fc2.size(2), "act width vs fc2 K");
  TORCH_CHECK(fc2.size(1) % BN == 0, "N multiple of 256");
  const long C = fc2.size(1), T = out.size(0);
  TORCH_CHECK(picks.size(0) == T * FIN_TOPK && picks.size(1) == C, "picks [T * 8, C]");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(1) == C, "out [T, C] bf16");
  TORCH_CHECK(arrive.scalar_type() == at::kInt && arrive.is_contiguous() && arrive.numel() == T * (C / BN),
              "arrive [T * C / 256] int32");
  for (const at::Tensor* x : {&res, &skip})
    TORCH_CHECK(x->scalar_type() == at::kBFloat16 && x->is_contiguous() && x->size(0) == T && x->size(1) == C,
                "res / skip [T, C] bf16 contiguous");
  FinArgs fin{arrive.data_ptr<int>(),
              has_res ? reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()) : nullptr,
              has_skip ? reinterpret_cast<const __nv_bfloat16*>(skip.data_ptr()) : nullptr,
              reinterpret_cast<__nv_bfloat16*>(out.data_ptr())};
  launch<2>(act, fc2, picks, sorted_ids, counts, tstart, wts.data_ptr<float>(), 1, pad, num_m, group_m, (int)pol,
            fin);
}

// EARLY variants (idea 149): `ready` [>= num_m] int32, zeroed before fc1, shared by the fc1 / fc2 pair.
void check_ready(const at::Tensor& ready, int64_t num_m) {
  TORCH_CHECK(ready.is_cuda() && ready.scalar_type() == at::kInt && ready.is_contiguous() && ready.numel() >= num_m,
              "ready: contiguous int32 cuda, >= num_m entries");
}

void fc1_swiglu_early(at::Tensor x, at::Tensor fc1, at::Tensor act, at::Tensor sorted_ids, at::Tensor counts,
                      at::Tensor tinfo, at::Tensor ready, int64_t top_k, int64_t pad, int64_t num_m,
                      int64_t group_m, int64_t pol) {
  check(x, fc1, act, sorted_ids, counts, tinfo);
  check_ready(ready, num_m);
  TORCH_CHECK(x.size(1) == fc1.size(2), "x width vs fc1 K");
  TORCH_CHECK((fc1.size(1) / 2) % (BN / 2) == 0, "H multiple of 128");
  FinArgs fin{nullptr, nullptr, nullptr, nullptr, ready.data_ptr<int>()};
  launch<0>(x, fc1, act, sorted_ids, counts, tinfo, nullptr, top_k, pad, num_m, group_m, (int)pol, fin, true);
}

void fc2_scatter_early(at::Tensor act, at::Tensor fc2, at::Tensor picks, at::Tensor wts, at::Tensor sorted_ids,
                       at::Tensor counts, at::Tensor tinfo, at::Tensor ready, int64_t pad, int64_t num_m,
                       int64_t group_m, int64_t pol) {
  check(act, fc2, picks, sorted_ids, counts, tinfo);
  check_ready(ready, num_m);
  TORCH_CHECK(wts.scalar_type() == at::kFloat && wts.is_contiguous(), "fp32 weights");
  TORCH_CHECK(act.size(1) == fc2.size(2), "act width vs fc2 K");
  TORCH_CHECK(fc2.size(1) % BN == 0 && fc2.size(2) % (BN / 2) == 0, "N multiple of 256, K of 128");
  FinArgs fin{nullptr, nullptr, nullptr, nullptr, ready.data_ptr<int>()};
  launch<1>(act, fc2, picks, sorted_ids, counts, tinfo, wts.data_ptr<float>(), 1, pad, num_m, group_m, (int)pol,
            fin, true);
}

void fc2_finalize_early(at::Tensor act, at::Tensor fc2, at::Tensor picks, at::Tensor wts, at::Tensor sorted_ids,
                        at::Tensor counts, at::Tensor tstart, at::Tensor arrive, at::Tensor ready, at::Tensor res,
                        at::Tensor skip, at::Tensor out, bool has_res, bool has_skip, int64_t pad, int64_t num_m,
                        int64_t group_m, int64_t pol) {
  check(act, fc2, picks, sorted_ids, counts, tstart);
  check_ready(ready, num_m);
  TORCH_CHECK(wts.scalar_type() == at::kFloat && wts.is_contiguous(), "fp32 weights");
  TORCH_CHECK(act.size(1) == fc2.size(2), "act width vs fc2 K");
  TORCH_CHECK(fc2.size(1) % BN == 0 && fc2.size(2) % (BN / 2) == 0, "N multiple of 256, K of 128");
  const long C = fc2.size(1), T = out.size(0);
  TORCH_CHECK(picks.size(0) == T * FIN_TOPK && picks.size(1) == C, "picks [T * 8, C]");
  TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.is_contiguous() && out.size(1) == C, "out [T, C] bf16");
  TORCH_CHECK(arrive.scalar_type() == at::kInt && arrive.is_contiguous() && arrive.numel() == T * (C / BN),
              "arrive [T * C / 256] int32");
  for (const at::Tensor* x : {&res, &skip})
    TORCH_CHECK(x->scalar_type() == at::kBFloat16 && x->is_contiguous() && x->size(0) == T && x->size(1) == C,
                "res / skip [T, C] bf16 contiguous");
  FinArgs fin{arrive.data_ptr<int>(),
              has_res ? reinterpret_cast<const __nv_bfloat16*>(res.data_ptr()) : nullptr,
              has_skip ? reinterpret_cast<const __nv_bfloat16*>(skip.data_ptr()) : nullptr,
              reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ready.data_ptr<int>()};
  launch<2>(act, fc2, picks, sorted_ids, counts, tstart, wts.data_ptr<float>(), 1, pad, num_m, group_m, (int)pol,
            fin, true);
}

#ifdef MOE_TRACE
// debug: per-CTA trace buffer of kernel `mode` (0 fc1, 1 fc2 scatter, 2 fc2 finalize): uint64 [grid, 4], or
// an empty tensor to stop tracing that mode
void trace_set(int64_t mode, at::Tensor buf) {
  unsigned long long* p = buf.numel() ? reinterpret_cast<unsigned long long*>(buf.data_ptr()) : nullptr;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_trace, &p, sizeof(p), mode * sizeof(p)));
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef MOE_TRACE
  m.def("trace_set", &trace_set, "debug: per-CTA (smid, start, spin end, end) globaltimer trace buffer per mode");
#endif
  m.def("fc1_swiglu_early", &fc1_swiglu_early, "fc1_swiglu that triggers PDL dependents and bumps ready[tile]");
  m.def("fc2_scatter_early", &fc2_scatter_early, "fc2_scatter launched with PDL, waiting per tile on ready");
  m.def("fc2_finalize_early", &fc2_finalize_early, "fc2_finalize launched with PDL, waiting per tile on ready");
  m.def("order", &order, "the tile table: expert | local tile << 8 per tile position (scheduler order)");
  m.def("fc2_finalize", &fc2_finalize, "grouped fc2 + pick weight + last-arrival finalize (+ res, + skip)");
  m.def("fc1_swiglu", &fc1_swiglu, "grouped fc1 + SwiGLU (bf16, fp32 accumulate)");
  m.def("fc2_scatter", &fc2_scatter, "grouped fc2 + pick-weight scatter (bf16, fp32 accumulate)");
  m.def("persisting_l2", &persisting_l2, "set (bytes >= 0) and read the persisting-L2 set-aside");
}
