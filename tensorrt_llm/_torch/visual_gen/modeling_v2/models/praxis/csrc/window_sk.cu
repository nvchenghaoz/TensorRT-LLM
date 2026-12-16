// Stream-K window attention for praxis.window_attention's encoder windows on SM120 (idea 99).
//
// One persistent launch of P CTAs (P = SMs x CTAs/SM) covers every (pass, kv head, 128-row GQA-packed
// q tile) of one or two windows. A tile's work is its sequence of 32-key iterations over the
// segment's (1 to 3) contiguous key ranges; all tiles' iterations are concatenated (host order:
// heaviest first) and CTA w takes iterations [T*w/P, T*(w+1)/P). A tile inside one CTA is normalized
// and stored as bf16 directly. A tile split over CTAs: every piece writes its fp32 partial
// (unnormalized O, running max m in log2 units, per-thread row sums l) to its own workspace slot,
// then increments the tile's counter (synchronization only: no atomics in any arithmetic); the
// piece that arrives last merges all pieces in piece order 0, 1, ... (the same arithmetic whoever
// merges, so the result is bitwise reproducible), resets the counter and stores bf16. No CTA ever
// waits for another, so concurrent launches on other streams cannot deadlock it.
//
// Math per element (the FA2 recipe, fp32 everywhere except the MMA inputs): S = Q K^T in fp32
// (mma.sync m16n8k16 bf16 x bf16 -> f32); m = max(m, rowmax(S) * scale * log2 e);
// p = exp2f(S * scale * log2 e - m) (CUDA exp2f, no fast math / FTZ); l = l * alpha + sum(p) in fp32;
// O = O * alpha + bf16(p) V (fp32 accumulate); out = bf16(O * (1 / l)) with an IEEE division.
// Piece merge: m' = max(m0, m1), O = O0 exp2f(m0 - m') + O1 exp2f(m1 - m'), l likewise.
// Build flags: -O3 only (no -use_fast_math, no FTZ).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

constexpr int HD = 128;                        // head dim
constexpr int BQ = 128;                        // packed q rows per tile
constexpr int BKV = 32;                        // keys per iteration
constexpr int NT = 128;                        // 4 warps x 32 rows
constexpr int ROWB = HD * 2;                   // bytes per smem row
constexpr int SQ_BYTES = BQ * ROWB;            // 32 KB
constexpr int SKV_BYTES = BKV * ROWB;          // 8 KB
constexpr int SMEM_BYTES = SQ_BYTES + 2 * SKV_BYTES;   // 48 KB -> 2 CTAs per SM
constexpr int TI = 16;                         // ints per tile record
constexpr int SLOT_F4 = 34 * NT;               // float4 per partial slot: 32 O + m + l per thread

struct Pass {
  const __nv_bfloat16* q;
  const __nv_bfloat16* k;
  const __nv_bfloat16* v;
  __nv_bfloat16* o;
  const __nv_bfloat16* g;   // gate logits [Nq, Hq] (idea 182) or null: main's ungated store
  int sqn, sqh, skn, skh, svn, svh, son, soh;   // element strides (token, head)
  int sgn, sgh;                                 // gate logit strides (token, head)
};

struct Params {
  Pass ps[2];
  const int* tiles;      // [n_tiles][TI]
  const int* cta_tile;   // [P]: the tile holding the CTA's first iteration
  const int* cta_start;  // [P + 1]: CTA w runs iterations [cta_start[w], cta_start[w + 1]) (non-empty)
  float4* part;          // [2P][SLOT_F4]
  int* counters;         // [n_tiles], zero between launches
  int total;             // T, all tiles' iterations
  int P;
  int group;             // q heads per kv head
  float sl2e;            // scale * log2(e)
};

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
  return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
  int n = pred ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

__device__ __forceinline__ void ldsm_x4(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, uint32_t addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
      "{%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<uint32_t*>(&v);
}
// byte offset of (row, 16 B chunk) in a [rows][128] bf16 tile; XOR swizzle keeps ldmatrix conflict-free
__device__ __forceinline__ uint32_t swz(int row, int chunk) {
  return (uint32_t)(row * ROWB + ((chunk ^ (row & 7)) << 4));
}

// exp2 of the softmax numerators. Served: CUDA exp2f (no FTZ). SK_EXP_FTZ (diagnostic builds only,
// never served): ex2.approx.ftz.f32, to measure what the non-FTZ subnormal handling costs.
__device__ __forceinline__ float exp2_p(float x) {
#ifdef SK_EXP_FTZ
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
#else
  return exp2f(x);
#endif
}

// GatedAttention's gate (idea 182) on one 16 B chunk of 8 bf16 attention outputs of query row qr, head hh,
// bitwise kernels/attn_gate.py (praxis.attn_gate_merge "triton", the reference's bf16 sigmoid and product):
// logit to fp32; g = bf16(1 / (1 + expf(-logit))) with the accurate expf (no fast math, no FTZ), an IEEE
// add and an IEEE division; out_i = bf16(float(a_i) * float(g)), one rounded multiply (no fma).
// gate_chunk is the whole step for one chunk; the v1 body below runs the same two halves split (gate_value
// once per row, its logit loaded before the merge / normalization, then apply_gate per stored chunk, whole
// tiles and split-tile merges alike), so the logit's load latency stays off the store loop.
__device__ __forceinline__ float gate_value(__nv_bfloat16 logit_bf16) {   // bf16(sigmoid(logit)) as fp32
  const float logit = __bfloat162float(logit_bf16);
  const float e = expf(-logit);
  return __bfloat162float(__float2bfloat16_rn(__fdiv_rn(1.0f, __fadd_rn(1.0f, e))));
}
__device__ __forceinline__ uint4 apply_gate(uint4 c, float gt) {   // bf16(a_i * g) per value
  uint32_t w[4] = {c.x, c.y, c.z, c.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w[i]));
    w[i] = pack_bf16(__fmul_rn(f.x, gt), __fmul_rn(f.y, gt));
  }
  return make_uint4(w[0], w[1], w[2], w[3]);
}
__device__ __forceinline__ uint4 gate_chunk(uint4 c, const __nv_bfloat16* g, int sgn, int sgh, int qr, int hh) {
  return apply_gate(c, gate_value(g[(long long)qr * sgn + (long long)hh * sgh]));
}

struct Ranges {
  int a0, l0, a1, l1, a2, l2, keys;
  __device__ __forceinline__ int key(int vk) const {
    return vk < l0 ? a0 + vk : (vk < l0 + l1 ? a1 + (vk - l0) : a2 + (vk - l0 - l1));
  }
};

__device__ __forceinline__ void cp_async16_full(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src));
}

// one 32-key tile of K or V (4 x 16 B chunks per thread, rows row0 + 8 j, chunk ch); keys past the
// tile's end are zero-filled. base: the kv head's [N, D] rows; p0 = base + row0 * stride_n + ch * 8.
// Fast path (CTA-uniform): the tile's 32 keys lie in one contiguous range, so row j reads key
// vk0 + off + row0 + 8 j through one pointer and constant offsets.
__device__ __forceinline__ void load_kv(uint32_t dst, const __nv_bfloat16* base, const __nv_bfloat16* p0,
                                        int stride_n, const Ranges& r, int it, int tid) {
  const int ch = tid & 15, row0 = tid >> 4;
  const int vk0 = it * BKV;
  int off, end;
  if (vk0 < r.l0) {
    off = r.a0; end = r.l0;
  } else if (vk0 < r.l0 + r.l1) {
    off = r.a1 - r.l0; end = r.l0 + r.l1;
  } else {
    off = r.a2 - r.l0 - r.l1; end = r.keys;
  }
  const uint32_t d0 = dst + swz(row0, ch);   // rows row0 + 8 j share the swizzle: + 8 j rows
  if (vk0 + BKV <= end) {
    const __nv_bfloat16* src = p0 + (long long)(vk0 + off) * stride_n;
    const long long step = 8LL * stride_n;
#pragma unroll
    for (int j = 0; j < 4; ++j) cp_async16_full(d0 + j * 8 * ROWB, src + j * step);
    return;
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int row = row0 + 8 * j;
    const int vk = vk0 + row;
    const bool ok = vk < r.keys;
    const __nv_bfloat16* src = base + (ok ? (long long)r.key(vk) * stride_n : 0) + ch * 8;
    cp_async16(d0 + j * 8 * ROWB, src, ok);
  }
}

__global__ void __launch_bounds__(NT, 2) window_sk_kernel(const Params p) {
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ int s_last;
  const uint32_t sQ = smem_u32(smem), sK = sQ + SQ_BYTES, sV = sK + SKV_BYTES;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int w = blockIdx.x;
  const int s = p.cta_start[w];
  const int e = p.cta_start[w + 1];
  int t = p.cta_tile[w];
  int cur = s;
  const float NEG_INF = -__int_as_float(0x7f800000);

  while (cur < e) {
    const int* td = p.tiles + t * TI;
    const int pi = td[0], kvh = td[1], p0 = td[2], pend = td[3];
    Ranges rg{td[4], td[5], td[6], td[7], td[8], td[9], td[14]};
    const int ts = td[10], n_it = td[11], head = td[12], npieces = td[13];
    const int a = cur - ts;
    const int b = min(e - ts, n_it);

    const __nv_bfloat16* qb = pi ? p.ps[1].q : p.ps[0].q;
    const __nv_bfloat16* kb = pi ? p.ps[1].k : p.ps[0].k;
    const __nv_bfloat16* vb = pi ? p.ps[1].v : p.ps[0].v;
    const int sqn = pi ? p.ps[1].sqn : p.ps[0].sqn, sqh = pi ? p.ps[1].sqh : p.ps[0].sqh;
    const int skn = pi ? p.ps[1].skn : p.ps[0].skn, skh = pi ? p.ps[1].skh : p.ps[0].skh;
    const int svn = pi ? p.ps[1].svn : p.ps[0].svn, svh = pi ? p.ps[1].svh : p.ps[0].svh;
    kb += (long long)kvh * skh;
    vb += (long long)kvh * svh;
    const __nv_bfloat16* kp0 = kb + (long long)(tid >> 4) * skn + (tid & 15) * 8;
    const __nv_bfloat16* vp0 = vb + (long long)(tid >> 4) * svn + (tid & 15) * 8;

    __syncthreads();   // the previous piece is done with every smem buffer
    {
      const int ch = tid & 15;
#pragma unroll 4
      for (int j = 0; j < 16; ++j) {
        const int row = (tid >> 4) + 8 * j;
        const int pr = p0 + row;
        const bool ok = pr < pend;
        const int qr = ok ? pr / p.group : 0;
        const int hh = ok ? kvh * p.group + (pr - qr * p.group) : 0;
        cp_async16(sQ + swz(row, ch), qb + (long long)qr * sqn + (long long)hh * sqh + ch * 8, ok);
      }
    }
    load_kv(sK, kb, kp0, skn, rg, a, tid);
    cp_commit();
    load_kv(sV, vb, vp0, svn, rg, a, tid);
    cp_commit();

    float o[2][16][4];
    float m[2][2], l[2][2];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
      for (int dt = 0; dt < 16; ++dt) o[mt][dt][0] = o[mt][dt][1] = o[mt][dt][2] = o[mt][dt][3] = 0.f;
      m[mt][0] = m[mt][1] = NEG_INF;
      l[mt][0] = l[mt][1] = 0.f;
    }
    const int wrow = warp * 32;

    for (int it = a; it < b; ++it) {
      cp_wait<1>();
      __syncthreads();   // Q and K(it) landed
      float sc[2][4][4];
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) sc[mt][nt][0] = sc[mt][nt][1] = sc[mt][nt][2] = sc[mt][nt][3] = 0.f;
#pragma unroll
      for (int ks = 0; ks < 8; ++ks) {
        uint32_t qa[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
          ldsm_x4(qa[mt], sQ + swz(wrow + mt * 16 + (lane & 15), 2 * ks + (lane >> 4)));
#pragma unroll
        for (int np = 0; np < 2; ++np) {
          uint32_t kf[4];
          ldsm_x4(kf, sK + swz(np * 16 + (lane & 7) + ((lane >> 4) << 3), 2 * ks + ((lane >> 3) & 1)));
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma16816(sc[mt][2 * np], qa[mt], kf[0], kf[1]);
            mma16816(sc[mt][2 * np + 1], qa[mt], kf[2], kf[3]);
          }
        }
      }
      __syncthreads();   // every warp is done with sK
      if (it + 1 < b) load_kv(sK, kb, kp0, skn, rg, it + 1, tid);
      cp_commit();

      if ((it + 1) * BKV > rg.keys) {   // the tile's last iteration: keys past its end read nothing
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            const int col = it * BKV + nt * 8 + (lane & 3) * 2 + j;
            if (col >= rg.keys) {
#pragma unroll
              for (int mt = 0; mt < 2; ++mt) sc[mt][nt][j] = sc[mt][nt][2 + j] = NEG_INF;
            }
          }
      }
      float alpha[2][2];
      bool rescale = false;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float mx = NEG_INF;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(sc[mt][nt][2 * h], sc[mt][nt][2 * h + 1]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
          const float mn = fmaxf(m[mt][h], mx * p.sl2e);
          alpha[mt][h] = exp2f(m[mt][h] - mn);
          rescale |= alpha[mt][h] != 1.0f;
          m[mt][h] = mn;
          float rs = 0.f;
#pragma unroll
          for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int j = 0; j < 2; ++j) {
              const float pv = exp2_p(fmaf(sc[mt][nt][2 * h + j], p.sl2e, -mn));
              sc[mt][nt][2 * h + j] = pv;
              rs += pv;
            }
          l[mt][h] = l[mt][h] * alpha[mt][h] + rs;
        }
      }
      // O *= alpha; skipped (bitwise the same) when every row of the warp keeps its max (alpha == 1)
      if (__any_sync(0xffffffffu, rescale)) {
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
          for (int dt = 0; dt < 16; ++dt) {
            o[mt][dt][0] *= alpha[mt][0];
            o[mt][dt][1] *= alpha[mt][0];
            o[mt][dt][2] *= alpha[mt][1];
            o[mt][dt][3] *= alpha[mt][1];
          }
      }

      cp_wait<1>();
      __syncthreads();   // V(it) landed
#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t pa[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
          pa[mt][0] = pack_bf16(sc[mt][2 * kk][0], sc[mt][2 * kk][1]);
          pa[mt][1] = pack_bf16(sc[mt][2 * kk][2], sc[mt][2 * kk][3]);
          pa[mt][2] = pack_bf16(sc[mt][2 * kk + 1][0], sc[mt][2 * kk + 1][1]);
          pa[mt][3] = pack_bf16(sc[mt][2 * kk + 1][2], sc[mt][2 * kk + 1][3]);
        }
#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
          uint32_t vf[4];
          ldsm_x4_t(vf, sV + swz(kk * 16 + (lane & 7) + (((lane >> 3) & 1) << 3), 2 * dp + (lane >> 4)));
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            mma16816(o[mt][2 * dp], pa[mt], vf[0], vf[1]);
            mma16816(o[mt][2 * dp + 1], pa[mt], vf[2], vf[3]);
          }
        }
      }
      __syncthreads();   // every warp is done with sV
      if (it + 1 < b) load_kv(sV, vb, vp0, svn, rg, it + 1, tid);
      cp_commit();
    }

    // the gate logit of this lane's row wrow + lane (idea 182), loaded now so its latency hides behind the
    // merge / normalization; the store loop broadcasts each row's gate from its lane
    const __nv_bfloat16* gb = pi ? p.ps[1].g : p.ps[0].g;
    __nv_bfloat16 glog = __float2bfloat16_rn(0.0f);
#define SK_LOAD_GATE_LOGIT()                                                                        \
    if (gb != nullptr) {                                                                            \
      const int pr = p0 + wrow + lane;                                                              \
      if (pr < pend) {                                                                              \
        const int qr = pr / p.group;                                                                \
        const int hh = kvh * p.group + (pr - qr * p.group);                                         \
        const int sgn = pi ? p.ps[1].sgn : p.ps[0].sgn, sgh = pi ? p.ps[1].sgh : p.ps[0].sgh;       \
        glog = gb[(long long)qr * sgn + (long long)hh * sgh];                                       \
      }                                                                                             \
    }
#ifndef SK_GATE_LATE
    SK_LOAD_GATE_LOGIT()
#endif

    bool store = true;
    if (npieces > 1) {
      // split tile: write this piece's partial, count it in; the last piece to arrive merges
      const int piece = (a == 0) ? 0 : (w - head);
      const int slot = (a == 0) ? 2 * head + 1 : 2 * w;
      float4* dst = p.part + (size_t)slot * SLOT_F4;
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int dt = 0; dt < 16; ++dt)
          __stcg(dst + (mt * 16 + dt) * NT + tid, make_float4(o[mt][dt][0], o[mt][dt][1], o[mt][dt][2], o[mt][dt][3]));
      __stcg(dst + 32 * NT + tid, make_float4(m[0][0], m[0][1], m[1][0], m[1][1]));
      __stcg(dst + 33 * NT + tid, make_float4(l[0][0], l[0][1], l[1][0], l[1][1]));
      __threadfence();
      __syncthreads();
      if (tid == 0) {
        const int old = atomicAdd(p.counters + t, 1);
        s_last = (old == npieces - 1);
        if (s_last) p.counters[t] = 0;   // ready for the next launch on this stream
      }
      __syncthreads();
      store = s_last;
      if (store) {
        __threadfence();
        // merge pieces 0, 1, ... in order (fixed order whoever merges)
        for (int j = (piece == 0 ? 1 : 0); j < npieces; ++j) {
          const float4* src = p.part + (size_t)(j == 0 ? 2 * head + 1 : 2 * (head + j)) * SLOT_F4;
          const float4 mm = __ldcg(src + 32 * NT + tid), ll = __ldcg(src + 33 * NT + tid);
          if (j == 0) {
            m[0][0] = mm.x; m[0][1] = mm.y; m[1][0] = mm.z; m[1][1] = mm.w;
            l[0][0] = ll.x; l[0][1] = ll.y; l[1][0] = ll.z; l[1][1] = ll.w;
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
              for (int dt = 0; dt < 16; ++dt) {
                const float4 x = __ldcg(src + (mt * 16 + dt) * NT + tid);
                o[mt][dt][0] = x.x; o[mt][dt][1] = x.y; o[mt][dt][2] = x.z; o[mt][dt][3] = x.w;
              }
            continue;
          }
          const float mj[2][2] = {{mm.x, mm.y}, {mm.z, mm.w}};
          const float lj[2][2] = {{ll.x, ll.y}, {ll.z, ll.w}};
          float sa[2][2], sb[2][2];
#pragma unroll
          for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const float mn = fmaxf(m[mt][h], mj[mt][h]);
              sa[mt][h] = exp2f(m[mt][h] - mn);
              sb[mt][h] = exp2f(mj[mt][h] - mn);
              m[mt][h] = mn;
              l[mt][h] = l[mt][h] * sa[mt][h] + lj[mt][h] * sb[mt][h];
            }
#pragma unroll
          for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) {
              const float4 x = __ldcg(src + (mt * 16 + dt) * NT + tid);
              o[mt][dt][0] = o[mt][dt][0] * sa[mt][0] + x.x * sb[mt][0];
              o[mt][dt][1] = o[mt][dt][1] * sa[mt][0] + x.y * sb[mt][0];
              o[mt][dt][2] = o[mt][dt][2] * sa[mt][1] + x.z * sb[mt][1];
              o[mt][dt][3] = o[mt][dt][3] * sa[mt][1] + x.w * sb[mt][1];
            }
        }
      }
    }

    if (store) {
#ifdef SK_GATE_LATE
      SK_LOAD_GATE_LOGIT()
#endif
      __nv_bfloat16* ob = pi ? p.ps[1].o : p.ps[0].o;
      const int son = pi ? p.ps[1].son : p.ps[0].son, soh = pi ? p.ps[1].soh : p.ps[0].soh;
      // normalize, stage the warp's 32 rows in its own rows of sQ, store 16 B chunks
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float lt = l[mt][h];
          lt += __shfl_xor_sync(0xffffffffu, lt, 1);
          lt += __shfl_xor_sync(0xffffffffu, lt, 2);
          const float inv = __fdiv_rn(1.0f, lt);
          const int row = wrow + mt * 16 + (lane >> 2) + 8 * h;
#pragma unroll
          for (int dt = 0; dt < 16; ++dt) {
            const uint32_t v2 = pack_bf16(o[mt][dt][2 * h] * inv, o[mt][dt][2 * h + 1] * inv);
            asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(sQ + swz(row, dt) + (lane & 3) * 4), "r"(v2));
          }
        }
      __syncwarp();
      const float gl = gb != nullptr ? gate_value(glog) : 1.0f;   // this lane's row's gate (gate_chunk's math)
#pragma unroll 4
      for (int i = 0; i < 16; ++i) {
        const int row = wrow + i * 2 + (lane >> 4);
        const int ch = lane & 15;
        const int pr = p0 + row;
        float gt = 1.0f;
        if (gb != nullptr) gt = __shfl_sync(0xffffffffu, gl, i * 2 + (lane >> 4));   // CTA-uniform branch
        if (pr < pend) {
          const int qr = pr / p.group;
          const int hh = kvh * p.group + (pr - qr * p.group);
          uint32_t r0, r1, r2, r3;
          asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];\n"
                       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                       : "r"(sQ + swz(row, ch)));
          uint4* dstp = reinterpret_cast<uint4*>(ob + (long long)qr * son + (long long)hh * soh + ch * 8);
          uint4 val = make_uint4(r0, r1, r2, r3);
          if (gb != nullptr) val = apply_gate(val, gt);
          *dstp = val;
        }
      }
    }
    cur = ts + b;
    ++t;
  }
}

Pass make_pass(const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v, const torch::Tensor& o) {
  // q [Hq, N, D], k / v [Hkv, N, D], o [Hq, N, D] (any strides with unit channel stride)
  Pass ps;
  ps.q = reinterpret_cast<const __nv_bfloat16*>(q.data_ptr());
  ps.k = reinterpret_cast<const __nv_bfloat16*>(k.data_ptr());
  ps.v = reinterpret_cast<const __nv_bfloat16*>(v.data_ptr());
  ps.o = reinterpret_cast<__nv_bfloat16*>(o.data_ptr());
  ps.sqh = (int)q.stride(0); ps.sqn = (int)q.stride(1);
  ps.skh = (int)k.stride(0); ps.skn = (int)k.stride(1);
  ps.svh = (int)v.stride(0); ps.svn = (int)v.stride(1);
  ps.soh = (int)o.stride(0); ps.son = (int)o.stride(1);
  ps.g = nullptr;
  ps.sgn = ps.sgh = 0;
  return ps;
}

void set_gate(Pass& ps, const torch::Tensor& g) {
  // g [Nq, Hq] bf16 gate logits (any strides), rows as the pass's q / o rows
  TORCH_CHECK(g.is_cuda() && g.scalar_type() == at::kBFloat16 && g.dim() == 2);
  ps.g = reinterpret_cast<const __nv_bfloat16*>(g.data_ptr());
  ps.sgn = (int)g.stride(0); ps.sgh = (int)g.stride(1);
}

// gate_chunk alone (stage-0 proof of its arithmetic): a [N, H, D] bf16 (D % 8 == 0, contiguous), g [N, H]
// logits (any strides); out [N, H, D] = a * bf16(sigmoid(g)) per (n, h), as the SK store applies it
__global__ void gate_test_kernel(const __nv_bfloat16* a, const __nv_bfloat16* g, __nv_bfloat16* out, int n, int h,
                                 int d, int sgn, int sgh) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;   // 16 B chunk index
  const int cpr = d / 8;
  if (i >= (long long)n * h * cpr) return;
  const int row = (int)(i / cpr);
  const int qr = row / h, hh = row - qr * h;
  const uint4 c = reinterpret_cast<const uint4*>(a)[i];
  reinterpret_cast<uint4*>(out)[i] = gate_chunk(c, g, sgn, sgh, qr, hh);
}

}  // namespace

void gate_test(torch::Tensor a, torch::Tensor g, torch::Tensor out) {
  TORCH_CHECK(a.is_contiguous() && out.is_contiguous() && a.dim() == 3 && a.size(2) % 8 == 0 &&
              a.scalar_type() == at::kBFloat16 && out.scalar_type() == at::kBFloat16 && g.dim() == 2 &&
              g.scalar_type() == at::kBFloat16 && g.size(0) == a.size(0) && g.size(1) == a.size(1));
  const long long chunks = a.numel() / 8;
  auto stream = at::cuda::getCurrentCUDAStream();
  gate_test_kernel<<<(unsigned)((chunks + 255) / 256), 256, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(a.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(g.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)a.size(0), (int)a.size(1), (int)a.size(2),
      (int)g.stride(0), (int)g.stride(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t max_ctas() {
  int dev = 0, sms = 0, nb = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaFuncSetAttribute(window_sk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
  cudaFuncSetAttribute(window_sk_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, window_sk_kernel, NT, SMEM_BYTES);
  return (int64_t)sms * nb;
}

std::vector<int64_t> attrs() {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, window_sk_kernel);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes, a.maxThreadsPerBlock};
}

void run(std::vector<torch::Tensor> qs, std::vector<torch::Tensor> ks, std::vector<torch::Tensor> vs,
         std::vector<torch::Tensor> os, std::vector<torch::Tensor> gs, torch::Tensor tiles, torch::Tensor cta_tile,
         torch::Tensor cta_start, torch::Tensor part, torch::Tensor counters, int64_t total, int64_t P, int64_t group,
         double sl2e) {
  TORCH_CHECK(qs.size() >= 1 && qs.size() <= 2 && ks.size() == qs.size() && vs.size() == qs.size() &&
              os.size() == qs.size() && (gs.empty() || gs.size() == qs.size()));
  Params p;
  for (size_t i = 0; i < 2; ++i) {
    const size_t j = i < qs.size() ? i : 0;
    p.ps[i] = make_pass(qs[j], ks[j], vs[j], os[j]);
    if (!gs.empty()) set_gate(p.ps[i], gs[j]);
  }
  p.tiles = tiles.data_ptr<int>();
  p.cta_tile = cta_tile.data_ptr<int>();
  p.cta_start = cta_start.data_ptr<int>();
  p.part = reinterpret_cast<float4*>(part.data_ptr<float>());
  p.counters = counters.data_ptr<int>();
  p.total = (int)total;
  p.P = (int)P;
  p.group = (int)group;
  p.sl2e = (float)sl2e;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(window_sk_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM_BYTES);
    cudaFuncSetAttribute(window_sk_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  auto stream = at::cuda::getCurrentCUDAStream();
  window_sk_kernel<<<(unsigned)P, NT, SMEM_BYTES, stream>>>(p);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("max_ctas", &max_ctas);
  m.def("run", &run);
  m.def("attrs", &attrs);
  m.def("gate_test", &gate_test);
}
