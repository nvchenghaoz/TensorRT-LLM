// Fused sigmoid top-k router for praxis.moe_route (128 experts, top 8), bitwise equal to the
// reference composition on CUDA:
//   logits = F.linear(tokens.float(), router_weight.float())
//   scores = torch.sigmoid(logits)                              (1 / (1 + expf(-x)), IEEE div)
//   top8   = torch.topk(scores + bias, 8)                       (torch's set and order, ties included)
//   w      = (picked / picked.sum(-1)).to(bf16)                 (sum order: sum8 below)
// plus the MoE feed-forward's inputs to the fused experts: int32 ids and float(w) * scale.
//
// cuBLAS computes the [T, C] x [C, 128] fp32 GEMM with a SIMT sgemm in split-K: S contiguous K
// ranges of `ksplit` (the last one shorter), one sequential fp32 FMA chain per logit and range
// starting at +0, the S partials summed left to right (measured: 20 x 160 at T = 484, 9 x 352 at
// 1252, 7 x 448 at 1540, 10 x 320 at 3076; S is cuBLAS's per-shape choice). route_partial computes
// the same partials from the bf16 inputs directly (the fp32 conversions are exact); route_epilogue
// sums them in the same order and does the rest. The Python side finds S per T once by comparing
// with cuBLAS bitwise, and otherwise feeds cuBLAS's own logits to the epilogue as one partial.
//
// Built WITHOUT -use_fast_math: expf and the divisions must be the accurate ones.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>

#include <cstdint>

namespace {

constexpr int E = 128;
constexpr int K = 8;
constexpr int BK = 32;

__device__ __forceinline__ void bf16x8_to_f32(const uint4& v, float* out) {
  const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    out[2 * i] = __uint_as_float(u[i] << 16);
    out[2 * i + 1] = __uint_as_float(u[i] & 0xffff0000u);
  }
}

// Column swizzle of the k-major weight tile: the 4 16-byte segments of one weight row chunk land in
// different banks; XOR with a multiple of 8 keeps every aligned group of TN <= 8 columns contiguous.
__device__ __forceinline__ int wswz(int k) { return ((k >> 3) & 3) << 3; }

// torch.sum over a contiguous last dim of 8 fp32 on CUDA (measured bitwise on 65536 rows):
// ((p0 + p4) + (p2 + p6)) + ((p1 + p5) + (p3 + p7)).
__device__ __forceinline__ float sum8(const float* p) {
  const float a = __fadd_rn(__fadd_rn(p[0], p[4]), __fadd_rn(p[2], p[6]));
  const float b = __fadd_rn(__fadd_rn(p[1], p[5]), __fadd_rn(p[3], p[7]));
  return __fadd_rn(a, b);
}

template <int BT, int TM, int TN>
struct Cfg {
  static constexpr int COLS = E / TN;
  static constexpr int ROWS = BT / TM;
  static constexpr int NT = COLS * ROWS;
  static constexpr int WV = E * BK / 8;   // 16-byte weight vectors per chunk
  static constexpr int XV = BT * BK / 8;  // 16-byte token vectors per chunk
  static constexpr int WPT = (WV + NT - 1) / NT;
  static constexpr int XPT = (XV + NT - 1) / NT;
  static_assert(BT % TM == 0 && E % TN == 0, "tile");
  static_assert(NT % 32 == 0 && NT <= 1024, "threads");
  static_assert(TN <= 8 && (TN & (TN - 1)) == 0, "TN");
  static_assert(TM % 4 == 0 || TM == 2 || TM == 1, "TM");
};

// part[s][t][e] = sequential FMA chain over k in [s * ksplit, min(C, (s + 1) * ksplit)), from +0.
template <int BT, int TM, int TN>
__global__ void __launch_bounds__(Cfg<BT, TM, TN>::NT)
route_partial(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int T, int C, int ksplit,
              float* __restrict__ part) {
  using G = Cfg<BT, TM, TN>;
  __shared__ __align__(16) float ws[2][BK][E];
  __shared__ __align__(16) float xs[2][BK][BT];

  const int tid = threadIdx.x;
  const int t0 = blockIdx.x * BT;
  const int split = blockIdx.y;
  const int kb = split * ksplit;
  const int ke = min(C, kb + ksplit);
  const int col = tid % G::COLS;
  const int row = tid / G::COLS;

  uint4 wreg[G::WPT];
  uint4 xreg[G::XPT];

  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < G::WPT; ++i) {
      const int v = tid + i * G::NT;
      if (G::WV % G::NT == 0 || v < G::WV) {
        const int e = v >> 2, seg = v & 3;
        wreg[i] = __ldg(reinterpret_cast<const uint4*>(w + (size_t)e * C + k0 + seg * 8));
      }
    }
#pragma unroll
    for (int i = 0; i < G::XPT; ++i) {
      const int v = tid + i * G::NT;
      if (G::XV % G::NT == 0 || v < G::XV) {
        const int t = v >> 2, seg = v & 3;
        xreg[i] = (t0 + t < T) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(t0 + t) * C + k0 + seg * 8))
                               : make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store = [&](int buf) {
#pragma unroll
    for (int i = 0; i < G::WPT; ++i) {
      const int v = tid + i * G::NT;
      if (G::WV % G::NT == 0 || v < G::WV) {
        const int e = v >> 2, seg = v & 3;
        float f[8];
        bf16x8_to_f32(wreg[i], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int k = seg * 8 + j;
          ws[buf][k][e ^ wswz(k)] = f[j];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < G::XPT; ++i) {
      const int v = tid + i * G::NT;
      if (G::XV % G::NT == 0 || v < G::XV) {
        const int t = v >> 2, seg = v & 3;
        float f[8];
        bf16x8_to_f32(xreg[i], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) xs[buf][seg * 8 + j][t] = f[j];
      }
    }
  };

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

  const int nchunks = (ke - kb) / BK;
  load(kb);
  store(0);
  __syncthreads();
  for (int c = 0; c < nchunks; ++c) {
    const int buf = c & 1;
    if (c + 1 < nchunks) load(kb + (c + 1) * BK);
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
      const float* xp = &xs[buf][kk][row * TM];
      if constexpr (TM % 4 == 0) {
#pragma unroll
        for (int i = 0; i < TM; i += 4) {
          const float4 q = *reinterpret_cast<const float4*>(xp + i);
          a[i] = q.x; a[i + 1] = q.y; a[i + 2] = q.z; a[i + 3] = q.w;
        }
      } else {
#pragma unroll
        for (int i = 0; i < TM; ++i) a[i] = xp[i];
      }
      const float* wp = &ws[buf][kk][(col * TN) ^ wswz(kk)];
      if constexpr (TN % 4 == 0) {
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
          const float4 q = *reinterpret_cast<const float4*>(wp + j);
          b[j] = q.x; b[j + 1] = q.y; b[j + 2] = q.z; b[j + 3] = q.w;
        }
      } else if constexpr (TN == 2) {
        const float2 q = *reinterpret_cast<const float2*>(wp);
        b[0] = q.x; b[1] = q.y;
      } else {
        b[0] = wp[0];
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = __fmaf_rn(a[i], b[j], acc[i][j]);
    }
    if (c + 1 < nchunks) store(buf ^ 1);
    __syncthreads();
  }

  float* out = part + (size_t)split * T * E;
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int t = t0 + row * TM + i;
    if (t >= T) continue;
    float* o = out + (size_t)t * E + col * TN;
    if constexpr (TN == 2) {
      *reinterpret_cast<float2*>(o) = make_float2(acc[i][0], acc[i][1]);
    } else if constexpr (TN % 4 == 0) {
#pragma unroll
      for (int j = 0; j < TN; j += 4)
        *reinterpret_cast<float4*>(o + j) = make_float4(acc[i][j], acc[i][j + 1], acc[i][j + 2], acc[i][j + 3]);
    } else {
      o[0] = acc[i][0];
    }
  }
}

// One warp, one token, from its 128 logits (lane holds experts lane + 32 m): sigmoid; + bias; top 8;
// normalize; outputs.
__device__ __forceinline__ void route_row(const float (&lg)[4], int lane, int tok, const float* __restrict__ bias,
                                          float scale, int32_t* __restrict__ ids32, int64_t* __restrict__ ids64,
                                          __nv_bfloat16* __restrict__ wbf, float* __restrict__ wscaled,
                                          float* __restrict__ logits_out) {
  float s[4], v[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int e = lane + 32 * m;
    const float acc = lg[m];
    if (logits_out) logits_out[(size_t)tok * E + e] = acc;
    s[m] = __fdiv_rn(1.0f, __fadd_rn(1.0f, expf(-acc)));
    v[m] = __fadd_rn(s[m], bias[e]);
  }
  unsigned taken = 0;
  int mine = 0;
  float pick = 0.0f, mybv = 0.0f;
#pragma unroll
  for (int k = 0; k < K; ++k) {
    float bv = 0.0f;
    int bi = -1;
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      if (!(taken & (1u << m)) && (bi < 0 || v[m] > bv)) {   // ascending index: ties keep the lower
        bv = v[m];
        bi = lane + 32 * m;
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) {
        bv = ov;
        bi = oi;
      }
    }
    const int m = bi >> 5;   // warp-uniform
    const float sv = __shfl_sync(0xffffffffu, m == 0 ? s[0] : m == 1 ? s[1] : m == 2 ? s[2] : s[3], bi & 31);
    if ((bi & 31) == lane) taken |= 1u << m;
    if (lane == k) {
      mine = bi;
      pick = sv;
      mybv = bv;
    }
  }
  // The set of 8 is torch.topk's (ties at the boundary to the lower index). Its order: torch.topk
  // gathers the values > kth in index order, then those == kth in index order, then sorts the k pairs
  // with PyTorch's bitonic network (SortUtils.cuh bitonicSort, 32 entries, invalid ones last,
  // comparator GTOp), which does not keep ties in order. Reproduced on the warp, lane = entry.
  {
    const float kth = __shfl_sync(0xffffffffu, mybv, K - 1);
    const int key = lane < K ? ((mybv > kth ? 0 : 1) << 8) | mine : 0x7fffffff;
    int pos = 0;
#pragma unroll
    for (int i = 0; i < K; ++i) pos += __shfl_sync(0xffffffffu, key, i) < key;
    float gk = 0.0f, gs = 0.0f;
    int gv = -1;
#pragma unroll
    for (int i = 0; i < K; ++i) {
      const int pi = __shfl_sync(0xffffffffu, pos, i);
      const float ki = __shfl_sync(0xffffffffu, mybv, i);
      const float si = __shfl_sync(0xffffffffu, pick, i);
      const int vi = __shfl_sync(0xffffffffu, mine, i);
      if (pi == lane) {
        gk = ki;
        gs = si;
        gv = vi;
      }
    }
    bool ok = lane < K;
    auto step = [&](int stride, bool dir) {
      const float pk = __shfl_xor_sync(0xffffffffu, gk, stride);
      const float pss = __shfl_xor_sync(0xffffffffu, gs, stride);
      const int pv = __shfl_xor_sync(0xffffffffu, gv, stride);
      const bool pok = __shfl_xor_sync(0xffffffffu, (int)ok, stride) != 0;
      const bool high = (lane & stride) != 0;
      const float kA = high ? pk : gk, kB = high ? gk : pk;
      const bool okA = high ? pok : ok, okB = high ? ok : pok;
      const bool gt = (isnan(kA) && !isnan(kB)) || kA > kB;   // GTOp<float, true>
      const bool s = (gt && okA) || !okB;
      if (s == dir) {
        gk = pk;
        gs = pss;
        gv = pv;
        ok = pok;
      }
    };
#pragma unroll
    for (int size = 2; size < 32; size *= 2) {
#pragma unroll
      for (int stride = size / 2; stride > 0; stride /= 2) {
        const int lo = lane & ~stride;
        const int t = (lo & (stride - 1)) | ((lo >> 1) & ~(stride - 1));
        step(stride, (t & (size / 2)) != 0);
      }
    }
#pragma unroll
    for (int stride = 16; stride > 0; stride /= 2) step(stride, false);
    mine = gv;
    pick = gs;
  }
  float ps[K];
#pragma unroll
  for (int k = 0; k < K; ++k) ps[k] = __shfl_sync(0xffffffffu, pick, k);
  const float total = sum8(ps);
  if (lane < K) {
    const __nv_bfloat16 wb = __float2bfloat16_rn(__fdiv_rn(pick, total));
    const size_t o = (size_t)tok * K + lane;
    ids32[o] = mine;
    if (ids64) ids64[o] = mine;
    if (wbf) wbf[o] = wb;
    if (wscaled) wscaled[o] = __fmul_rn(__bfloat162float(wb), scale);
  }
}

// One warp per token: logits = ((p_0 + p_1) + p_2) + ...; then route_row.
__global__ void __launch_bounds__(128)
route_epilogue(const float* __restrict__ part, int nsplit, const float* __restrict__ bias, int T, float scale,
               int32_t* __restrict__ ids32, int64_t* __restrict__ ids64, __nv_bfloat16* __restrict__ wbf,
               float* __restrict__ wscaled, float* __restrict__ logits_out) {
  const int lane = threadIdx.x & 31;
  const int tok = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (tok >= T) return;
  float lg[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int e = lane + 32 * m;
    float acc = part[(size_t)tok * E + e];
    for (int p = 1; p < nsplit; ++p) acc = __fadd_rn(acc, part[((size_t)p * T + tok) * E + e]);
    lg[m] = acc;
  }
  route_row(lg, lane, tok, bias, scale, ids32, ids64, wbf, wscaled, logits_out);
}

// ---------------------------------------------------------------------------------------------
// route_partial2: the same partials as route_partial (part[s][t][e] = one sequential __fmaf_rn
// chain from +0 over k ascending in [s * ksplit, min(C, (s + 1) * ksplit)), on the exact bf16 ->
// fp32 conversions), with bigger register tiles: grid (nsplit, ceil(T / BT)), splits of one row
// block adjacent in launch order. Thread tile TM x TN; a warp's lanes are 4 row groups x 8 column
// groups (x reads broadcast within a row group, w reads 8 distinct 16-byte vectors per instruction,
// conflict-free), warps WM x WN; BK 16 halves the tiles' smem; MINB caps registers for occupancy.
// (A one-launch variant, the last-arriving CTA of a row block folding the partials and running
// route_row, measured slower at every served T: the per-row top-8 is a latency-bound shuffle chain
// and one CTA's few warps serialize it, where route_epilogue spreads it over T / 4 CTAs.)
template <int BT, int TM, int TN, int BK>
struct FCfg {
  static constexpr int WN = E / (8 * TN);
  static constexpr int WM = BT / (4 * TM);
  static constexpr int NT = 32 * WM * WN;
  static constexpr int WV = E * BK / 8;
  static constexpr int XV = BT * BK / 8;
  static constexpr int WPT = (WV + NT - 1) / NT;
  static constexpr int XPT = (XV + NT - 1) / NT;
  static_assert(TN % 4 == 0 && E % (8 * TN) == 0, "TN");
  static_assert(TM % 4 == 0 && BT % (4 * TM) == 0, "TM");
  static_assert(NT <= 1024 && BK % 8 == 0 && 32 % BK == 0, "threads / BK");
};

// x tile column swizzle (row index within the tile): distinct banks for the 4 k-segments of a store,
// aligned groups of 4 rows stay contiguous for the float4 reads.
template <int BT, int BK>
__device__ __forceinline__ int xswz(int k) {
  if constexpr (BK == 16) return BT >= 32 ? (((k >> 3) & 1) << 4) : 0;
  return BT >= 32 ? (((k >> 3) & 3) << 3) : BT == 16 ? (((k >> 3) & 1) << 3) : 0;
}
// Weight tile swizzle for BK 16 (2 segments: XOR 16) or 32 (wswz).
template <int BK>
__device__ __forceinline__ int wswzk(int k) {
  if constexpr (BK == 16) return ((k >> 3) & 1) << 4;
  return wswz(k);
}

// One (split, row block) tile of route_partial2: the body of the kernel, shared by the grouped launch.
template <int BT, int TM, int TN, int BK>
__device__ __forceinline__ void partial2_tile(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
                                              int T, int C, int ksplit, float* __restrict__ part, int split, int rb) {
  using G = FCfg<BT, TM, TN, BK>;
  __shared__ __align__(16) float ws[2][BK][E];
  __shared__ __align__(16) float xs[2][BK][BT];

  const int tid = threadIdx.x;
  const int t0 = rb * BT;
  const int kb = split * ksplit;
  const int ke = min(C, kb + ksplit);
  const int lane = tid & 31, warp = tid >> 5;
  const int wm = warp / G::WN, wn = warp % G::WN;
  const int r = lane >> 3, c = lane & 7;
  const int row0 = wm * (4 * TM) + r * TM;          // the thread's TM consecutive tile rows
  const int col0 = wn * (8 * TN) + c * 4;           // + h * 32 + q, h < TN / 4, q < 4

  uint4 wreg[G::WPT];
  uint4 xreg[G::XPT];
  constexpr int SEGS = BK / 8;

  auto load = [&](int k0) {
#pragma unroll
    for (int i = 0; i < G::WPT; ++i) {
      const int v = tid + i * G::NT;
      if (G::WV % G::NT == 0 || v < G::WV) {
        const int e = v / SEGS, seg = v % SEGS;
        wreg[i] = __ldg(reinterpret_cast<const uint4*>(w + (size_t)e * C + k0 + seg * 8));
      }
    }
#pragma unroll
    for (int i = 0; i < G::XPT; ++i) {
      const int v = tid + i * G::NT;
      if (G::XV % G::NT == 0 || v < G::XV) {
        const int t = v / SEGS, seg = v % SEGS;
        xreg[i] = (t0 + t < T) ? __ldg(reinterpret_cast<const uint4*>(x + (size_t)(t0 + t) * C + k0 + seg * 8))
                               : make_uint4(0, 0, 0, 0);
      }
    }
  };
  auto store = [&](int buf) {
#pragma unroll
    for (int i = 0; i < G::WPT; ++i) {
      const int v = tid + i * G::NT;
      if (G::WV % G::NT == 0 || v < G::WV) {
        const int e = v / SEGS, seg = v % SEGS;
        float f[8];
        bf16x8_to_f32(wreg[i], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int k = seg * 8 + j;
          ws[buf][k][e ^ wswzk<BK>(k)] = f[j];
        }
      }
    }
#pragma unroll
    for (int i = 0; i < G::XPT; ++i) {
      const int v = tid + i * G::NT;
      if (G::XV % G::NT == 0 || v < G::XV) {
        const int t = v / SEGS, seg = v % SEGS;
        float f[8];
        bf16x8_to_f32(xreg[i], f);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int k = seg * 8 + j;
          xs[buf][k][t ^ xswz<BT, BK>(k)] = f[j];
        }
      }
    }
  };

  float acc[TM][TN];
#pragma unroll
  for (int i = 0; i < TM; ++i)
#pragma unroll
    for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;

  const int nchunks = (ke - kb) / BK;
  load(kb);
  store(0);
  __syncthreads();
  for (int ch = 0; ch < nchunks; ++ch) {
    const int buf = ch & 1;
    if (ch + 1 < nchunks) load(kb + (ch + 1) * BK);
#pragma unroll
    for (int kk = 0; kk < BK; ++kk) {
      float a[TM], b[TN];
      const int xo = row0 ^ xswz<BT, BK>(kk);
#pragma unroll
      for (int i = 0; i < TM; i += 4) {
        const float4 q = *reinterpret_cast<const float4*>(&xs[buf][kk][xo + i]);
        a[i] = q.x; a[i + 1] = q.y; a[i + 2] = q.z; a[i + 3] = q.w;
      }
#pragma unroll
      for (int h = 0; h < TN / 4; ++h) {
        const float4 q = *reinterpret_cast<const float4*>(&ws[buf][kk][(col0 + h * 32) ^ wswzk<BK>(kk)]);
        b[4 * h] = q.x; b[4 * h + 1] = q.y; b[4 * h + 2] = q.z; b[4 * h + 3] = q.w;
      }
#pragma unroll
      for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = __fmaf_rn(a[i], b[j], acc[i][j]);
    }
    if (ch + 1 < nchunks) store(buf ^ 1);
    __syncthreads();
  }

  float* out = part + (size_t)split * T * E;
#pragma unroll
  for (int i = 0; i < TM; ++i) {
    const int t = t0 + row0 + i;
    if (t >= T) continue;
#pragma unroll
    for (int h = 0; h < TN / 4; ++h)
      __stcg(reinterpret_cast<float4*>(out + (size_t)t * E + col0 + h * 32),
             make_float4(acc[i][4 * h], acc[i][4 * h + 1], acc[i][4 * h + 2], acc[i][4 * h + 3]));
  }
}

template <int BT, int TM, int TN, int BK, int MINB>
__global__ void __launch_bounds__(FCfg<BT, TM, TN, BK>::NT, MINB)
route_partial2(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int T, int C, int ksplit,
               float* __restrict__ part) {
  partial2_tile<BT, TM, TN, BK>(x, w, T, C, ksplit, part, blockIdx.x, blockIdx.y);
}

// ---------------------------------------------------------------------------------------------
// Grouped router over up to 4 token sets held one after the other (rows [row_off[s], row_off[s] +
// T[s])), each with its own split size ks[s]: set s's partials are exactly ext.partials2(set s,
// ks[s]) (the same tile body, the same chains), in one allocation at part_off[s]; the grouped
// epilogue sums each row's partials in route_epilogue's order and runs route_row, writing the
// concatenated outputs. Bitwise per-set route_partial2 + route_epilogue + torch.cat.
constexpr int MAXG = 4;
struct GroupArgs {
  int n;
  int row_off[MAXG + 1];
  int T[MAXG];
  int ks[MAXG];
  int nsplit[MAXG];
  int item_off[MAXG + 1];   // flat (row block, split) items: set order[j] owns [item_off[j], item_off[j + 1])
  int order[MAXG];          // launch order of the sets' items (longest split first: fewer tail waves)
  long long part_off[MAXG];
};

template <int BT, int TM, int TN, int BK, int MINB>
__global__ void __launch_bounds__(FCfg<BT, TM, TN, BK>::NT, MINB)
route_partial2_grouped(const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w, int C, GroupArgs g,
                       float* __restrict__ part) {
  const int item = blockIdx.x;
  int j = 0;
#pragma unroll
  for (int i = 1; i < MAXG; ++i)
    if (i < g.n && item >= g.item_off[i]) j = i;
  const int local = item - g.item_off[j];
  const int s = g.order[j];
  const int split = local % g.nsplit[s];   // splits of one row block adjacent, as route_partial2's grid
  const int rb = local / g.nsplit[s];
  partial2_tile<BT, TM, TN, BK>(x + (size_t)g.row_off[s] * C, w, g.T[s], C, g.ks[s], part + g.part_off[s], split, rb);
}

__global__ void __launch_bounds__(128)
route_epilogue_grouped(const float* __restrict__ part, GroupArgs g, const float* __restrict__ bias, int T, float scale,
                       int32_t* __restrict__ ids32, int64_t* __restrict__ ids64, __nv_bfloat16* __restrict__ wbf,
                       float* __restrict__ wscaled, float* __restrict__ logits_out) {
  const int lane = threadIdx.x & 31;
  const int tok = blockIdx.x * 4 + (threadIdx.x >> 5);
  if (tok >= T) return;
  int s = 0;
#pragma unroll
  for (int i = 1; i < MAXG; ++i)
    if (i < g.n && tok >= g.row_off[i]) s = i;
  const int lt = tok - g.row_off[s];
  const int Ts = g.T[s], ns = g.nsplit[s];
  const float* base = part + g.part_off[s];
  float lg[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    const int e = lane + 32 * m;
    float acc = base[(size_t)lt * E + e];
    for (int p = 1; p < ns; ++p) acc = __fadd_rn(acc, base[((size_t)p * Ts + lt) * E + e]);
    lg[m] = acc;
  }
  route_row(lg, lane, tok, bias, scale, ids32, ids64, wbf, wscaled, logits_out);
}

template <int BT, int TM, int TN, int BK, int MINB>
void launch_partial2_grouped(const torch::Tensor& x, const torch::Tensor& w, const GroupArgs& g, torch::Tensor& part,
                             cudaStream_t stream) {
  const int C = x.size(1);
  const int nitems = g.item_off[g.n];
  route_partial2_grouped<BT, TM, TN, BK, MINB><<<nitems, FCfg<BT, TM, TN, BK>::NT, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), C, g,
      part.data_ptr<float>());
}

constexpr int cfg_bt(int config) {
  return config == 1 ? 16 : (config == 0 || config == 6 || config == 8 || config == 9) ? 32
         : (config == 7 || config == 12) ? 128 : 64;
}

// [ids32, ids64 | None, w bf16 | None, w * scale | None, logits | None] over the concatenated sets, bitwise
// per-set partials2(ks[s]) + epilogue + cat. Sizes and splits go by value in the kernel arguments.
std::vector<torch::Tensor> route_grouped(torch::Tensor x, torch::Tensor w, torch::Tensor bias, std::vector<int64_t> sizes,
                                         std::vector<int64_t> kss, double scale, int64_t config, bool want_ref,
                                         bool want_scaled, bool want_logits, bool order_by_ks) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "tokens");
  TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.scalar_type() == torch::kBFloat16 && w.is_contiguous(), "router");
  TORCH_CHECK(w.size(0) == E && w.size(1) == x.size(1) && x.size(1) % 32 == 0, "shapes");
  TORCH_CHECK(bias.scalar_type() == torch::kFloat32 && bias.numel() == E && bias.is_contiguous(), "bias");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "alignment");
  TORCH_CHECK(!sizes.empty() && sizes.size() <= MAXG && sizes.size() == kss.size(), "1 to 4 sets, one split each");
  TORCH_CHECK(config >= 0 && config <= 13, "unknown partials2 config ", config);
  const at::cuda::CUDAGuard guard(x.device());
  const int64_t C = x.size(1);
  const int BT = cfg_bt((int)config);
  GroupArgs g{};
  g.n = (int)sizes.size();
  int64_t rows = 0, items = 0, poff = 0;
  for (int s = 0; s < g.n; ++s) {
    TORCH_CHECK(sizes[s] >= 0 && kss[s] > 0 && kss[s] % 32 == 0, "set size / split");
    const int64_t ns = (C + kss[s] - 1) / kss[s];
    g.row_off[s] = (int)rows;
    g.T[s] = (int)sizes[s];
    g.ks[s] = (int)kss[s];
    g.nsplit[s] = (int)ns;
    g.part_off[s] = poff;
    g.order[s] = s;
    rows += sizes[s];
    poff += ns * sizes[s] * E;
  }
  g.row_off[g.n] = (int)rows;
  if (order_by_ks)   // stable: sets with longer splits first
    for (int a = 1; a < g.n; ++a)
      for (int b = a; b > 0 && g.ks[g.order[b]] > g.ks[g.order[b - 1]]; --b) std::swap(g.order[b], g.order[b - 1]);
  for (int j = 0; j < g.n; ++j) {
    const int s = g.order[j];
    g.item_off[j] = (int)items;
    items += g.nsplit[s] * (((int64_t)g.T[s] + BT - 1) / BT);
  }
  g.item_off[g.n] = (int)items;
  TORCH_CHECK(rows == x.size(0), "set sizes must sum to the token count");
  const auto opts = x.options().dtype(torch::kFloat32);
  auto part = torch::empty({poff}, opts);
  const int64_t T = rows;
  auto ids32 = torch::empty({T, K}, opts.dtype(torch::kInt32));
  torch::Tensor ids64, wbf, wsc, lg;
  if (want_ref) {
    ids64 = torch::empty({T, K}, opts.dtype(torch::kInt64));
    wbf = torch::empty({T, K}, opts.dtype(torch::kBFloat16));
  }
  if (want_scaled) wsc = torch::empty({T, K}, opts);
  if (want_logits) lg = torch::empty({T, E}, opts);
  if (T == 0) return {ids32, ids64, wbf, wsc, lg};
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
#define CZ_G2(BT_, TM, TN, BK, MINB) launch_partial2_grouped<BT_, TM, TN, BK, MINB>(x, w, g, part, stream)
  switch (config) {
    case 0: CZ_G2(32, 8, 4, 16, 4); break;
    case 1: CZ_G2(16, 4, 4, 16, 6); break;
    case 2: CZ_G2(64, 8, 8, 16, 3); break;
    case 3: CZ_G2(64, 8, 8, 16, 4); break;
    case 4: CZ_G2(64, 8, 4, 16, 2); break;
    case 5: CZ_G2(64, 8, 4, 16, 3); break;
    case 6: CZ_G2(32, 8, 4, 32, 4); break;
    case 7: CZ_G2(128, 8, 8, 16, 2); break;
    case 8: CZ_G2(32, 8, 8, 16, 6); break;
    case 9: CZ_G2(32, 4, 4, 16, 3); break;
    case 10: CZ_G2(64, 4, 8, 16, 2); break;
    case 11: CZ_G2(64, 8, 8, 32, 3); break;
    case 12: CZ_G2(128, 8, 8, 16, 1); break;
    case 13: CZ_G2(64, 8, 8, 16, 2); break;
  }
#undef CZ_G2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  route_epilogue_grouped<<<(T + 3) / 4, 128, 0, stream>>>(
      part.data_ptr<float>(), g, bias.data_ptr<float>(), (int)T, (float)scale, ids32.data_ptr<int32_t>(),
      want_ref ? ids64.data_ptr<int64_t>() : nullptr, want_ref ? reinterpret_cast<__nv_bfloat16*>(wbf.data_ptr()) : nullptr,
      want_scaled ? wsc.data_ptr<float>() : nullptr, want_logits ? lg.data_ptr<float>() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return {ids32, ids64, wbf, wsc, lg};
}

template <int BT, int TM, int TN, int BK, int MINB>
void launch_partial2(const torch::Tensor& x, const torch::Tensor& w, int ksplit, int nsplit, torch::Tensor& part,
                     cudaStream_t stream) {
  const int T = x.size(0), C = x.size(1);
  const dim3 grid(nsplit, (T + BT - 1) / BT);
  route_partial2<BT, TM, TN, BK, MINB><<<grid, FCfg<BT, TM, TN, BK>::NT, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), T, C,
      ksplit, part.data_ptr<float>());
}

// The same split-K partials as `partials` (bitwise, any config) from route_partial2's tiles.
torch::Tensor partials2(torch::Tensor x, torch::Tensor w, int64_t ksplit, int64_t config) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "tokens");
  TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.scalar_type() == torch::kBFloat16 && w.is_contiguous(), "router");
  TORCH_CHECK(w.size(0) == E && w.size(1) == x.size(1) && x.size(1) % 32 == 0 && ksplit % 32 == 0 && ksplit > 0,
              "shapes");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "alignment");
  const at::cuda::CUDAGuard guard(x.device());
  const int64_t T = x.size(0), C = x.size(1);
  const int nsplit = (int)((C + ksplit - 1) / ksplit);
  auto part = torch::empty({nsplit, T, E}, x.options().dtype(torch::kFloat32));
  if (T == 0) return part;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int ks = (int)ksplit;
#define CZ_P2(BT, TM, TN, BK, MINB) launch_partial2<BT, TM, TN, BK, MINB>(x, w, ks, nsplit, part, stream)
  switch (config) {
    case 0: CZ_P2(32, 8, 4, 16, 4); break;
    case 1: CZ_P2(16, 4, 4, 16, 6); break;
    case 2: CZ_P2(64, 8, 8, 16, 3); break;
    case 3: CZ_P2(64, 8, 8, 16, 4); break;
    case 4: CZ_P2(64, 8, 4, 16, 2); break;
    case 5: CZ_P2(64, 8, 4, 16, 3); break;
    case 6: CZ_P2(32, 8, 4, 32, 4); break;
    case 7: CZ_P2(128, 8, 8, 16, 2); break;
    case 8: CZ_P2(32, 8, 8, 16, 6); break;
    case 9: CZ_P2(32, 4, 4, 16, 3); break;
    case 10: CZ_P2(64, 4, 8, 16, 2); break;
    case 11: CZ_P2(64, 8, 8, 32, 3); break;
    case 12: CZ_P2(128, 8, 8, 16, 1); break;
    case 13: CZ_P2(64, 8, 8, 16, 2); break;
    default: TORCH_CHECK(false, "unknown partials2 config ", config);
  }
#undef CZ_P2
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return part;
}

template <int BT, int TM, int TN>
void launch_partial(const torch::Tensor& x, const torch::Tensor& w, int ksplit, int nsplit, torch::Tensor& part,
                    cudaStream_t stream) {
  const int T = x.size(0), C = x.size(1);
  const dim3 grid((T + BT - 1) / BT, nsplit);
  route_partial<BT, TM, TN><<<grid, Cfg<BT, TM, TN>::NT, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), T, C,
      ksplit, part.data_ptr<float>());
}

// Split-K partial logits [nsplit, T, 128] fp32 in cuBLAS's order for split size `ksplit`.
torch::Tensor partials(torch::Tensor x, torch::Tensor w, int64_t ksplit, int64_t config) {
  TORCH_CHECK(x.is_cuda() && x.dim() == 2 && x.scalar_type() == torch::kBFloat16 && x.is_contiguous(), "tokens");
  TORCH_CHECK(w.is_cuda() && w.dim() == 2 && w.scalar_type() == torch::kBFloat16 && w.is_contiguous(), "router");
  TORCH_CHECK(w.size(0) == E && w.size(1) == x.size(1) && x.size(1) % BK == 0 && ksplit % BK == 0 && ksplit > 0,
              "shapes");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0 && reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0,
              "alignment");
  const at::cuda::CUDAGuard guard(x.device());
  const int64_t T = x.size(0), C = x.size(1);
  const int nsplit = (int)((C + ksplit - 1) / ksplit);
  auto part = torch::empty({nsplit, T, E}, x.options().dtype(torch::kFloat32));
  if (T == 0) return part;
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  const int ks = (int)ksplit;
#define CZ_PART(BT, TM, TN) launch_partial<BT, TM, TN>(x, w, ks, nsplit, part, stream)
  switch (config) {
    case 0: CZ_PART(16, 8, 2); break;
    case 1: CZ_PART(8, 8, 2); break;
    case 2: CZ_PART(16, 4, 4); break;
    case 3: CZ_PART(32, 8, 4); break;
    case 4: CZ_PART(8, 4, 2); break;
    case 5: CZ_PART(8, 2, 4); break;
    case 6: CZ_PART(16, 8, 4); break;
    case 7: CZ_PART(32, 8, 2); break;
    case 8: CZ_PART(4, 4, 2); break;
    case 9: CZ_PART(8, 4, 4); break;
    case 10: CZ_PART(16, 4, 2); break;
    case 11: CZ_PART(32, 4, 4); break;
    default: TORCH_CHECK(false, "unknown config ", config);
  }
#undef CZ_PART
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return part;
}

// From partials [nsplit, T, 128] fp32: [ids32 int32, ids64 int64 | None, w bf16 | None, w * scale fp32 | None,
// logits fp32 | None] (each [T, 8]; logits [T, 128], a checking output).
std::vector<torch::Tensor> epilogue(torch::Tensor part, torch::Tensor bias, double scale, bool want_ref,
                                    bool want_scaled, bool want_logits) {
  TORCH_CHECK(part.is_cuda() && part.dim() == 3 && part.size(2) == E && part.scalar_type() == torch::kFloat32 &&
                  part.is_contiguous(), "partials");
  TORCH_CHECK(bias.scalar_type() == torch::kFloat32 && bias.numel() == E && bias.is_contiguous(), "bias");
  const at::cuda::CUDAGuard guard(part.device());
  const int64_t T = part.size(1);
  const auto opts = part.options();
  auto ids32 = torch::empty({T, K}, opts.dtype(torch::kInt32));
  torch::Tensor ids64, wbf, wsc, lg;
  if (want_ref) {
    ids64 = torch::empty({T, K}, opts.dtype(torch::kInt64));
    wbf = torch::empty({T, K}, opts.dtype(torch::kBFloat16));
  }
  if (want_scaled) wsc = torch::empty({T, K}, opts);
  if (want_logits) lg = torch::empty({T, E}, opts);
  if (T > 0) {
    route_epilogue<<<(T + 3) / 4, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        part.data_ptr<float>(), (int)part.size(0), bias.data_ptr<float>(), (int)T, (float)scale,
        ids32.data_ptr<int32_t>(), want_ref ? ids64.data_ptr<int64_t>() : nullptr,
        want_ref ? reinterpret_cast<__nv_bfloat16*>(wbf.data_ptr()) : nullptr,
        want_scaled ? wsc.data_ptr<float>() : nullptr, want_logits ? lg.data_ptr<float>() : nullptr);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
  return {ids32, ids64, wbf, wsc, lg};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("partials", &partials, "split-K fp32 router logit partials in cuBLAS's SIMT sgemm order");
  m.def("epilogue", &epilogue, "sum the partials, sigmoid, bias, top 8, normalize (bitwise as the reference)");
  m.def("partials2", &partials2, "the same split-K partials from bigger register tiles (route_partial2)");
  m.def("route_grouped", &route_grouped,
        "per-set split partials2 + epilogue over up to 4 concatenated sets in two launches (bitwise per set + cat)");
}
