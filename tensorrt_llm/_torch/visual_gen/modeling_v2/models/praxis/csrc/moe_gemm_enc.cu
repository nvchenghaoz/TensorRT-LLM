// fc1 + SwiGLU of praxis.moe_experts over a LOSSLESS 12-bit re-encoding of the BF16 expert bank (idea 123):
// the same grouped GEMM as moe_gemm.cu's MODE 0 (same A gather, same grid swizzle and mixed-M tiles, the same
// ldmatrix + mma.sync.m16n8k16 chain in ascending K with the fp32 accumulator carried, no split-K, the same
// epilogue), with only the B tile's source changed: each B tile (256 rows x 32 k of one expert's n-tile, rows
// in moe_gemm.cu's smem order) is stored as
//   LO   8192 B  the low byte of every bf16 (exponent bit 0 + mantissa), [k half 2][row 256][16]
//   CODE 4096 B  a 4-bit code of the high byte (sign + exponent bits 7..1): sign << 3 | (base - mag), for the
//                magnitudes mag = hb & 0x7f in [base - 7, base]; [row 256][4 words], word c byte i holds the
//                codes of k = 8c + i (low nibble) and k = 8c + 4 + i (high nibble)
//   EXC  64 B    up to 16 exceptions (elements whose magnitude is outside the window): u32 (tile offset
//                row * 32 + k) | (bf16 bits << 16), sorted, 0xffffffff after the last
// The decoder rebuilds the exact bf16 bits into a swizzled smem tile laid out as moe_gemm.cu's B stage, and
// the exception list patches its elements before the tile is read, so the B values entering mma.sync are
// bit-identical to the holder's bank: every output is bitwise moe_gemm.cu's (and main's Triton kernels').
// A tile with more than 16 exceptions is never encoded (the encoder refuses the bank). verify() decodes every
// tile with the same device functions and counts mismatches against the bf16 bank (the attach-time proof).
//
// Pipeline (one CTA per SM, 8 warps): A in a 3-slot cp.async ring (prefetch 2 k-tiles), encoded B in a
// 3-slot ring (prefetch 3), decoded B double-buffered: k-tile kt+1 is decoded while kt's MMAs issue.
// Integer ops only in the decode (no float math); the epilogue is moe_gemm.cu's MODE 0, verbatim.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int BK = 32;
constexpr int BM = 128;
constexpr int BN = 256;
constexpr int WM = 2, WN = 4;
constexpr int NT = WM * WN * 32;
constexpr int A_BYTES = BM * BK * 2;                       // 8192
constexpr int LO_BYTES = BN * BK;                          // 8192
constexpr int CODE_BYTES = BN * BK / 2;                    // 4096
constexpr int EXC_SLOTS = 16;
constexpr int EXC_BYTES = EXC_SLOTS * 4;                   // 64
constexpr int ENC_TILE = LO_BYTES + CODE_BYTES + EXC_BYTES;  // 12352
constexpr int ENC_CHUNKS = ENC_TILE / 16;                  // 772
constexpr int BDEC_BYTES = BN * BK * 2;                    // 16384
constexpr int RING = 3;
constexpr int SMEM_ENC = RING * A_BYTES;                   // 24576
constexpr int SMEM_BDEC = SMEM_ENC + RING * ENC_TILE;      // 61632
constexpr int SMEM_BYTES = SMEM_BDEC + 2 * BDEC_BYTES;     // 94400
static_assert(ENC_TILE % 16 == 0 && SMEM_BDEC % 16 == 0, "16 B alignment");
static_assert(BM * (BN / 2 * 2 + 16) <= SMEM_BYTES, "epilogue tile fits");

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  int n = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
// L2 hints (PRAXIS_MOE_ENC_L2; idea 233, moe_gemm.cu's fc1 bits L2_A_EL | L2_ST_EL): the x gathers and the
// act stores carry an L2 evict_last policy. Cache hints only: no value, order or address changes.
__device__ __forceinline__ uint64_t pol_evict_last() {
  uint64_t p;
  asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(p));
  return p;
}
__device__ __forceinline__ void cp_async16_el(uint32_t dst, const void* src, bool pred, uint64_t pol) {
  int n = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n" ::"r"(dst), "l"(src),
               "r"(n), "l"(pol));
}
__device__ __forceinline__ void st16_l2(void* dst, const uint4& v, uint64_t pol) {
  asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;\n" ::"l"(dst), "r"(v.x), "r"(v.y),
               "r"(v.z), "r"(v.w), "l"(pol)
               : "memory");
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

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

// moe_gemm.cu's swizzle: byte offset of (row, 16 B chunk) in a [rows][BK] bf16 tile
__device__ __forceinline__ uint32_t swz(int row, int chunk) {
  return (uint32_t)((row * 4 + (chunk ^ ((row >> 1) & 3))) * 16);
}

__device__ __forceinline__ float silu_ref(float g) {
  return __fdiv_rn(g, __fadd_rn(1.0f, expf(-g)));
}

__device__ __forceinline__ float bf16_round(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }

__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  __nv_bfloat162 v;
  v.x = __float2bfloat16_rn(a);
  v.y = __float2bfloat16_rn(b);
  return *reinterpret_cast<uint32_t*>(&v);
}

// ---- decode (integer only) ----
// 4 codes, one per byte (bits 0..3: bit 3 sign, bits 0..2 d) -> 4 high bytes sign << 7 | (base - d).
// base4 = base * 0x01010101 with 7 <= base <= 127: no borrow between bytes, bit 7 of base - d is clear.
__device__ __forceinline__ uint32_t hi4(uint32_t e, uint32_t base4) {
  return ((e << 4) & 0x80808080u) | (base4 - (e & 0x07070707u));
}

// 8 bf16 (one 16 B chunk, k = 8c .. 8c + 7) from their low bytes lo0 (k 0..3), lo1 (k 4..7) and code word w
__device__ __forceinline__ uint4 decode8(uint32_t lo0, uint32_t lo1, uint32_t w, uint32_t base4) {
  const uint32_t h0 = hi4(w & 0x0F0F0F0Fu, base4);
  const uint32_t h1 = hi4((w >> 4) & 0x0F0F0F0Fu, base4);
  uint4 o;
  o.x = __byte_perm(lo0, h0, 0x5140);
  o.y = __byte_perm(lo0, h0, 0x7362);
  o.z = __byte_perm(lo1, h1, 0x5140);
  o.w = __byte_perm(lo1, h1, 0x7362);
  return o;
}

// Thread `row` decodes its row (32 k) of the encoded tile at `enc` (smem) into the swizzled bf16 tile at
// `bdec` (smem), then patches its row's exceptions (same thread: program order). Conflict-free 16 B smem
// accesses (LO / CODE rows at row * 16, swizzled stores).
__device__ __forceinline__ void decode_row(const uint8_t* enc, uint8_t* bdec, int row, uint32_t base4) {
  const uint4 la = *reinterpret_cast<const uint4*>(enc + row * 16);
  const uint4 lb = *reinterpret_cast<const uint4*>(enc + 4096 + row * 16);
  const uint4 cw = *reinterpret_cast<const uint4*>(enc + LO_BYTES + row * 16);
  *reinterpret_cast<uint4*>(bdec + swz(row, 0)) = decode8(la.x, la.y, cw.x, base4);
  *reinterpret_cast<uint4*>(bdec + swz(row, 1)) = decode8(la.z, la.w, cw.y, base4);
  *reinterpret_cast<uint4*>(bdec + swz(row, 2)) = decode8(lb.x, lb.y, cw.z, base4);
  *reinterpret_cast<uint4*>(bdec + swz(row, 3)) = decode8(lb.z, lb.w, cw.w, base4);
}

// one exception entry: patch it when it is in this thread's row (the sentinel's offset 0xffff is row 2047,
// never a tile row)
__device__ __forceinline__ void patch_one(uint32_t v, uint8_t* bdec, int row) {
  const int off = (int)(v & 0xFFFFu);
  if ((off >> 5) == row) {
    const int k = off & 31;
    *reinterpret_cast<uint16_t*>(bdec + swz(row, k >> 3) + (k & 7) * 2) = (uint16_t)(v >> 16);
  }
}

// the tile's exceptions, 4 entries per broadcast 16 B load; stops after the group holding the sentinel (the
// same data for every thread: a uniform branch)
__device__ __forceinline__ void patch_row(const uint8_t* enc, uint8_t* bdec, int row) {
  const uint4* ex = reinterpret_cast<const uint4*>(enc + LO_BYTES + CODE_BYTES);
#pragma unroll
  for (int q = 0; q < EXC_SLOTS / 4; ++q) {
    const uint4 v = ex[q];
    patch_one(v.x, bdec, row);
    patch_one(v.y, bdec, row);
    patch_one(v.z, bdec, row);
    patch_one(v.w, bdec, row);
    if (v.w == 0xFFFFFFFFu) break;
  }
}

struct TileArgs {
  const __nv_bfloat16* A;
  const uint8_t* enc;   // this expert's n-tile: KT encoded tiles of ENC_TILE bytes
  __nv_bfloat16* out;
  int K, HN, top_k, pid_n, row0, valid;
  uint32_t base4;
};

template <int MI, bool HINT>
__device__ __forceinline__ void tile_compute_enc(const TileArgs& t, uint8_t* smem, const int* s_pick) {
  constexpr int ROWS = 32 * MI;
  constexpr int A_CHUNKS = (ROWS * 4 + NT - 1) / NT;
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
    long arow = (long)(s_pick[rr] / t.top_k);
    a_src[i] = t.A + arow * K + c * 8;
    a_dst[i] = swz(r, c);
  }

  const uint32_t sbase = smem_u32(smem);
  auto load_a = [&](int slot, int kt) {
    const uint32_t st = sbase + slot * A_BYTES;
    const int koff = kt * BK;
#pragma unroll
    for (int i = 0; i < A_CHUNKS; ++i)
      if (a_issue[i]) {
        if constexpr (HINT)
          cp_async16_el(st + a_dst[i], a_src[i] + koff, a_ok[i], pol_evict_last());
        else
          cp_async16(st + a_dst[i], a_src[i] + koff, a_ok[i]);
      }
  };
  auto load_enc = [&](int slot, int kt) {
    const uint32_t st = sbase + SMEM_ENC + slot * ENC_TILE;
    const uint8_t* src = t.enc + (long)kt * ENC_TILE;
#pragma unroll
    for (int j = 0; j < 3; ++j) cp_async16(st + (tid + j * NT) * 16, src + (tid + j * NT) * 16, true);
    if (tid < ENC_CHUNKS - 3 * NT) cp_async16(st + (tid + 3 * NT) * 16, src + (tid + 3 * NT) * 16, true);
  };
  auto decode = [&](int slot, int buf) {
    const uint8_t* enc = smem + SMEM_ENC + slot * ENC_TILE;
    uint8_t* bdec = smem + SMEM_BDEC + buf * BDEC_BYTES;
    decode_row(enc, bdec, tid, t.base4);
    patch_row(enc, bdec, tid);
  };

  float acc[MI][8][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[i][j][q] = 0.f;

  const int KT = K / BK;
  // prologue: {A0, E0, E1}, {A1, E2}; decode E0
  load_a(0, 0);
  load_enc(0, 0);
  if (KT > 1) load_enc(1, 1);
  cp_commit();
  if (KT > 1) load_a(1, 1);
  if (KT > 2) load_enc(2, 2);
  cp_commit();
  cp_wait<1>();
  __syncthreads();
  decode(0, 0);
  __syncthreads();

  const int a_row_l = warp_m * (16 * MI) + (lane & 15);
  const int a_chk_l = lane >> 4;
  const int b_row_l = warp_n * 64 + (lane & 7) + ((lane >> 4) << 3);
  const int b_chk_l = (lane >> 3) & 1;

  uint32_t af[2][MI][4], bfr[2][8][2];
  auto load_frags = [&](int rb, int aslot, int buf, int ks) {
    const uint32_t sa = sbase + aslot * A_BYTES;
    const uint32_t sb = sbase + SMEM_BDEC + buf * BDEC_BYTES;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi) ldsm_x4(af[rb][mi], sa + swz(a_row_l + mi * 16, ks * 2 + a_chk_l));
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) {
      uint32_t r[4];
      ldsm_x4(r, sb + swz(b_row_l + nj * 16, ks * 2 + b_chk_l));
      bfr[rb][2 * nj][0] = r[0];
      bfr[rb][2 * nj][1] = r[1];
      bfr[rb][2 * nj + 1][0] = r[2];
      bfr[rb][2 * nj + 1][1] = r[3];
    }
  };
  auto mma_step = [&](int rb) {
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
      for (int nj = 0; nj < 8; ++nj) {
        const int njs = (mi & 1) ? 7 - nj : nj;   // serpentine order (any order: each acc's k chain is fixed)
        mma16816(acc[mi][njs], af[rb][mi], bfr[rb][njs]);
      }
  };

  // Per k-tile kt: fragments of k16 step 1 load while step 0's MMAs issue; tile kt + 1 is decoded behind
  // step 0's MMAs; one barrier (A(kt + 1) landed, Bdec(kt + 1) complete, every warp done with A(kt) /
  // Bdec(kt) in smem), then step 0 of kt + 1's fragments load before step 1's MMAs issue.
  load_frags(0, 0, 0, 0);
  int aslot = 0, eslot_next = 1;
  for (int kt = 0; kt < KT; ++kt) {
    // A(kt + 2) -> slot (kt + 2) % 3 (A(kt - 1)'s fragments were read before the last barrier); E(kt + 3)
    // -> slot kt % 3 (E(kt) was decoded before the last barrier)
    const int a_fetch = aslot == 0 ? 2 : aslot - 1;
    if (kt + 2 < KT) load_a(a_fetch, kt + 2);
    if (kt + 3 < KT) load_enc(aslot, kt + 3);
    cp_commit();
    const int buf = kt & 1;
    load_frags(1, aslot, buf, 1);
    mma_step(0);
    if (kt + 1 < KT) decode(eslot_next, buf ^ 1);
    cp_wait<1>();
    __syncthreads();
    aslot = aslot == 2 ? 0 : aslot + 1;
    eslot_next = eslot_next == 2 ? 0 : eslot_next + 1;
    if (kt + 1 < KT) load_frags(0, aslot, buf ^ 1, 0);
    mma_step(1);
  }
  cp_wait<0>();
  __syncthreads();   // every warp is done with the pipeline smem: reuse it for the output tile

  // epilogue: moe_gemm.cu MODE 0, verbatim
  constexpr int OUT_COLS = BN / 2;
  constexpr int SROW = OUT_COLS * 2 + 16;
  const int qr = lane >> 2, qc = (lane & 3) * 2;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int r = warp_m * (16 * MI) + mi * 16 + qr + hh * 8;
      uint8_t* srow = smem + r * SROW;
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        float u0 = bf16_round(acc[mi][nj][hh * 2]), u1 = bf16_round(acc[mi][nj][hh * 2 + 1]);
        float g0 = bf16_round(acc[mi][nj + 4][hh * 2]), g1 = bf16_round(acc[mi][nj + 4][hh * 2 + 1]);
        const int col = warp_n * 32 + nj * 8 + qc;
        *reinterpret_cast<uint32_t*>(srow + col * 2) =
            pack_bf16(__fmul_rn(silu_ref(g0), u0), __fmul_rn(silu_ref(g1), u1));
      }
    }
  __syncthreads();
  constexpr int CHUNKS_PER_ROW = OUT_COLS * 2 / 16;
  for (int idx = tid; idx < t.valid * CHUNKS_PER_ROW; idx += NT) {
    const int r = idx / CHUNKS_PER_ROW, c = idx % CHUNKS_PER_ROW;
    const uint4 v = *reinterpret_cast<const uint4*>(smem + r * SROW + c * 16);
    __nv_bfloat16* dst = t.out + (long)(t.row0 + r) * t.HN + t.pid_n * OUT_COLS + c * 8;
    if constexpr (HINT)
      st16_l2(dst, v, pol_evict_last());
    else
      *reinterpret_cast<uint4*>(dst) = v;
  }
}

// EARLY (PRAXIS_MOE_FC2_EARLY; idea 149, moe_gemm.cu's EARLY MODE 0): every CTA triggers the PDL-launched fc2
// at entry and, after its act stores, releases ready[tile] (the block barrier, then tid 0's __threadfence and
// one atomicAdd). Scheduling only: EARLY false is the kernel as before.
#ifdef MOE_TRACE
__device__ unsigned long long* g_trace_enc;
struct TraceGuard {
  unsigned long long* p;
  __device__ TraceGuard() {
    p = g_trace_enc;
    if (p != nullptr && threadIdx.x == 0) {
      unsigned s;
      unsigned long long t;
      asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      p += (long)blockIdx.x * 4;
      p[0] = s;
      p[1] = t;
      p[2] = 0;
    }
  }
  __device__ ~TraceGuard() {
    if (p != nullptr && threadIdx.x == 0) {
      unsigned long long t;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
      p[3] = t;
    }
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
    if ((h & 7) == 0) __nanosleep(h % 40000u);
  }
  __syncthreads();
}
#endif

template <bool EARLY, bool HINT>
__global__ void __launch_bounds__(NT, 1)
    fc1_enc_kernel(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ enc,
                   __nv_bfloat16* __restrict__ out, const int* __restrict__ sorted_ids,
                   const int* __restrict__ counts, const int* __restrict__ tinfo, int E, int K, int HN,
                   int top_k, int pad, int num_m, int group_m, uint32_t base4, int* __restrict__ ready) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_info[4];
  __shared__ int s_pick[BM];
  const int tid = threadIdx.x;
#ifdef MOE_TRACE
  TraceGuard trace;
#endif
  if constexpr (EARLY) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#ifdef MOE_STRESS
  if constexpr (EARLY) stress_sleep(1);
#endif

  // grid swizzle (moe_gemm.cu / main's _swizzle): pid -> (tile, pid_n)
  const int num_n = HN / (BN / 2);
  const int pid = blockIdx.x;
  const int width = group_m * num_n;
  const int group = pid / width;
  const int first_m = group * group_m;
  const int gsize = min(num_m - first_m, group_m);
  const int tile = first_m + (pid % width) % gsize;
  const int pid_n = (pid % width) / gsize;

  {
    // moe_gemm.cu's tile table (moe_cuda.prepare -> order_kernel): tinfo[num_m] = expert | local tile << 8
    // per tile position in the scheduler's order, -1 past the last tile
    if (tid == 0) {
      const int info = tinfo[tile];
      if (info < 0) {
        s_info[1] = 0;
      } else {
        const int ex = info & 255;
        const int local = info >> 8;
        s_info[0] = ex;
        const int cnt = counts[ex];
        const int padded = (cnt + pad - 1) / pad * pad - local * BM;
        s_info[1] = min(padded, BM);
        s_info[2] = min(cnt - local * BM, BM);
        s_info[3] = counts[E + ex] + local * BM;
      }
    }
    __syncthreads();
  }
  const int rows = s_info[1];
  if (rows <= 0) return;
  const int KT = K / BK;
  TileArgs t;
  t.A = A;
  t.enc = enc + ((long)s_info[0] * num_n + pid_n) * KT * (long)ENC_TILE;
  t.out = out;
  t.K = K;
  t.HN = HN;
  t.top_k = top_k;
  t.pid_n = pid_n;
  t.row0 = s_info[3];
  t.valid = s_info[2];
  t.base4 = base4;
  if (tid < BM) s_pick[tid] = tid < t.valid ? sorted_ids[t.row0 + tid] : 0;
  __syncthreads();
  switch (rows >> 5) {
    case 4: tile_compute_enc<4, HINT>(t, smem, s_pick); break;
    case 3: tile_compute_enc<3, HINT>(t, smem, s_pick); break;
    case 2: tile_compute_enc<2, HINT>(t, smem, s_pick); break;
    default: tile_compute_enc<1, HINT>(t, smem, s_pick); break;
  }
  if constexpr (EARLY) {
#ifdef MOE_STRESS
    stress_sleep(2);
#endif
    // release (cooperative groups' grid-sync pattern): the block barrier orders every thread's act stores
    // before tid 0's gpu-scope fence, then the bump
    __syncthreads();
    if (tid == 0) {
      __threadfence();
      atomicAdd(ready + tile, 1);
    }
  }
}

// The attach-time proof: one CTA per encoded tile (e, pid_n, kt) decodes it with decode_row / patch_row into
// smem and compares every element with the bf16 bank W [E, 2H, K] (tile row r -> bank row as moe_gemm.cu's
// MODE 0 B tile: per warp column 32 up rows, then 32 gate rows). Mismatches counted (integer atomics).
__global__ void __launch_bounds__(NT) verify_kernel(const uint8_t* __restrict__ enc, const uint16_t* __restrict__ W,
                                                    unsigned long long* __restrict__ bad, int num_n, int KT, int HN,
                                                    int K, uint32_t base4) {
  __shared__ __align__(16) uint8_t s_enc[ENC_TILE];
  __shared__ __align__(16) uint8_t s_dec[BDEC_BYTES];
  const long tile = blockIdx.x;
  const int kt = (int)(tile % KT);
  const int pid_n = (int)((tile / KT) % num_n);
  const long e = tile / ((long)KT * num_n);
  const uint8_t* src = enc + tile * ENC_TILE;
  for (int i = threadIdx.x; i < ENC_CHUNKS; i += NT)
    reinterpret_cast<uint4*>(s_enc)[i] = reinterpret_cast<const uint4*>(src)[i];
  __syncthreads();
  const int r = threadIdx.x;
  decode_row(s_enc, s_dec, r, base4);
  patch_row(s_enc, s_dec, r);
  __syncthreads();
  const int g = r >> 6, h = r & 63;
  const long wrow = (h < 32 ? 0 : HN) + pid_n * (BN / 2) + g * 32 + (h & 31);
  const uint16_t* wr = W + (e * 2 * HN + wrow) * (long)K + kt * BK;
  int nbad = 0;
#pragma unroll
  for (int k = 0; k < BK; ++k) {
    const uint16_t d = *reinterpret_cast<const uint16_t*>(s_dec + swz(r, k >> 3) + (k & 7) * 2);
    nbad += d != wr[k];
  }
  if (nbad) atomicAdd(bad, (unsigned long long)nbad);
}

}  // namespace

void fc1_enc_launch(at::Tensor x, at::Tensor enc, at::Tensor act, at::Tensor sorted_ids, at::Tensor counts,
                    at::Tensor tinfo, int64_t E, int64_t H, int64_t base, int64_t top_k, int64_t pad, int64_t num_m,
                    int64_t group_m, int* ready, bool hint) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kBFloat16 && x.is_contiguous(), "x: contiguous cuda bf16");
  TORCH_CHECK(act.is_cuda() && act.scalar_type() == at::kBFloat16 && act.is_contiguous(), "act: contiguous bf16");
  TORCH_CHECK(enc.is_cuda() && enc.scalar_type() == at::kByte && enc.is_contiguous(), "enc: contiguous uint8");
  TORCH_CHECK(sorted_ids.scalar_type() == at::kInt && counts.scalar_type() == at::kInt &&
                  tinfo.scalar_type() == at::kInt, "int32 ids / counts / tinfo");
  TORCH_CHECK(E <= 256 && H % (BN / 2) == 0, "E <= 256, H multiple of 128");
  // the tile table (moe_cuda.prepare: one entry per tile position) and align's counts ([cnt E | start E | .])
  TORCH_CHECK(tinfo.is_contiguous() && tinfo.numel() == num_m, "tinfo: num_m entries (moe_gemm.cu order)");
  TORCH_CHECK(counts.is_contiguous() && counts.numel() >= 2 * E, "counts: [cnt E | start E]");
  TORCH_CHECK(sorted_ids.is_contiguous() && act.size(0) == sorted_ids.numel(), "act rows == sorted ids");
  const int K = x.size(1);
  TORCH_CHECK(K % BK == 0, "K multiple of 32");
  const int num_n = H / (BN / 2);
  TORCH_CHECK(enc.numel() == E * num_n * (long)(K / BK) * ENC_TILE, "enc size");
  TORCH_CHECK(act.size(1) == H, "act width");
  TORCH_CHECK(base >= 7 && base <= 127, "base in [7, 127]");
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(fc1_enc_kernel<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaFuncSetAttribute(fc1_enc_kernel<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaFuncSetAttribute(fc1_enc_kernel<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaFuncSetAttribute(fc1_enc_kernel<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    attr = true;
  }
  const uint32_t base4 = (uint32_t)base * 0x01010101u;
  auto kern = ready != nullptr ? (hint ? fc1_enc_kernel<true, true> : fc1_enc_kernel<true, false>)
                               : (hint ? fc1_enc_kernel<false, true> : fc1_enc_kernel<false, false>);
  kern<<<num_m * num_n, NT, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), enc.data_ptr<uint8_t>(),
      reinterpret_cast<__nv_bfloat16*>(act.data_ptr()), sorted_ids.data_ptr<int>(), counts.data_ptr<int>(),
      tinfo.data_ptr<int>(), (int)E, K, (int)H, (int)top_k, (int)pad, (int)num_m, (int)group_m, base4, ready);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void fc1_swiglu_enc(at::Tensor x, at::Tensor enc, at::Tensor act, at::Tensor sorted_ids, at::Tensor counts,
                    at::Tensor tinfo, int64_t E, int64_t H, int64_t base, int64_t top_k, int64_t pad, int64_t num_m,
                    int64_t group_m, bool hint) {
  fc1_enc_launch(x, enc, act, sorted_ids, counts, tinfo, E, H, base, top_k, pad, num_m, group_m, nullptr, hint);
}

// EARLY (idea 149): triggers the PDL-launched fc2 at entry, bumps ready[tile] after the act stores
void fc1_swiglu_enc_early(at::Tensor x, at::Tensor enc, at::Tensor act, at::Tensor sorted_ids, at::Tensor counts,
                          at::Tensor tinfo, at::Tensor ready, int64_t E, int64_t H, int64_t base, int64_t top_k,
                          int64_t pad, int64_t num_m, int64_t group_m, bool hint) {
  TORCH_CHECK(ready.is_cuda() && ready.scalar_type() == at::kInt && ready.is_contiguous() && ready.numel() >= num_m,
              "ready: contiguous int32 cuda, >= num_m entries");
  fc1_enc_launch(x, enc, act, sorted_ids, counts, tinfo, E, H, base, top_k, pad, num_m, group_m,
                 ready.data_ptr<int>(), hint);
}

#ifdef MOE_TRACE
void trace_set(at::Tensor buf) {
  unsigned long long* p = buf.numel() ? reinterpret_cast<unsigned long long*>(buf.data_ptr()) : nullptr;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(g_trace_enc, &p, sizeof(p)));
}
#endif

// Returns the number of elements whose decoded bits differ from W (0: lossless). Enqueued on the current
// stream; the caller reads the count.
void verify(at::Tensor enc, at::Tensor W, at::Tensor bad, int64_t base) {
  TORCH_CHECK(W.is_cuda() && W.scalar_type() == at::kBFloat16 && W.is_contiguous() && W.dim() == 3, "W [E, 2H, K] bf16");
  TORCH_CHECK(enc.is_cuda() && enc.scalar_type() == at::kByte && enc.is_contiguous(), "enc uint8");
  TORCH_CHECK(bad.scalar_type() == at::kLong && bad.numel() == 1, "bad: one int64");
  const long E = W.size(0), HN = W.size(1) / 2, K = W.size(2);
  TORCH_CHECK(HN % (BN / 2) == 0 && K % BK == 0, "shapes");
  const int num_n = HN / (BN / 2), KT = K / BK;
  TORCH_CHECK(enc.numel() == E * num_n * (long)KT * ENC_TILE, "enc size");
  const long tiles = E * num_n * (long)KT;
  verify_kernel<<<(unsigned)tiles, NT, 0, at::cuda::getCurrentCUDAStream()>>>(
      enc.data_ptr<uint8_t>(), reinterpret_cast<const uint16_t*>(W.data_ptr()),
      reinterpret_cast<unsigned long long*>(bad.data_ptr<int64_t>()), num_n, KT, (int)HN, (int)K,
      (uint32_t)base * 0x01010101u);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// registers / local memory (spills) of the GEMM kernel, for the build log
// variant: bit 0 EARLY, bit 1 HINT
std::vector<int64_t> kernel_info(int64_t variant) {
  cudaFuncAttributes a;
  const bool early = variant & 1, hint = variant & 2;
  auto kern = early ? (hint ? fc1_enc_kernel<true, true> : fc1_enc_kernel<true, false>)
                    : (hint ? fc1_enc_kernel<false, true> : fc1_enc_kernel<false, false>);
  cudaFuncGetAttributes(&a, kern);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, SMEM_BYTES};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#ifdef MOE_TRACE
  m.def("trace_set", &trace_set, "debug: per-CTA (smid, start, 0, end) globaltimer trace buffer");
#endif
  namespace py = pybind11;
  m.def("fc1_swiglu_enc_early", &fc1_swiglu_enc_early, "fc1_swiglu_enc that triggers PDL dependents, bumps ready",
        py::arg("x"), py::arg("enc"), py::arg("act"), py::arg("sorted_ids"), py::arg("counts"), py::arg("tinfo"),
        py::arg("ready"), py::arg("E"), py::arg("H"), py::arg("base"), py::arg("top_k"), py::arg("pad"),
        py::arg("num_m"), py::arg("group_m"), py::arg("hint") = false);
  m.def("kernel_info", &kernel_info, "[regs, local bytes, static smem, dynamic smem] of the GEMM kernel "
        "(variant bit 0 EARLY, bit 1 HINT)", py::arg("variant") = 0);
  m.def("fc1_swiglu_enc", &fc1_swiglu_enc, "grouped fc1 + SwiGLU over the 12-bit encoded bank (bitwise MODE 0)",
        py::arg("x"), py::arg("enc"), py::arg("act"), py::arg("sorted_ids"), py::arg("counts"), py::arg("tinfo"),
        py::arg("E"), py::arg("H"), py::arg("base"), py::arg("top_k"), py::arg("pad"), py::arg("num_m"),
        py::arg("group_m"), py::arg("hint") = false);
  m.def("verify", &verify, "decode every encoded tile and count mismatches against the bf16 bank");
}
