// CUTLASS 2.x implicit-GEMM conv3d fprop for the Wan2.2 VAE decoder's 3x3x3 convs, with an NCDHW epilogue
// (kernels/vae_cutlass.py).
//
// Mainloop: stock CUTLASS (vae_cutlass_conv.cuh): Sm80 mma.sync m16n8k16, fp16 in, fp32 accumulate, K tile 64 (cudnn's
// K chunk at the decoder's up1 / up2 / up3 shapes, so the same k16 chain into each accumulator: torch.equal with
// F.conv3d channels-last, idea 124 S0 job 1697), no split-K.
//
// Epilogue (replaces CUTLASS's NDHWC one and main's separate _to_ncdhw_kernel copy): each accumulator is rounded to fp16
// (RN; the conv's output y), staged in shared memory transposed ([n][m]), then each channel's run of the tile's output
// positions is stored NCDHW (index n * M + m, M = Z * P * Q, batch 1) with main's roundings:
//   o = fp16(fp32(y) + fp32(b16[n]))  then, with a residual,  o = fp16(fp32(o) + fp32(r[n * M + m]))
// (__fadd_rn, no contraction): _to_ncdhw_kernel's arithmetic exactly.
//
// Built by vae_cutlass.py with load_extension (no fast-math). Every config is guarded bitwise against main's path
// before it serves.
#include "vae_cutlass_conv.cuh"

#include <cuda_fp16.h>

namespace vae_cutlass {

template <class K>
struct Epi {
  using Mma = typename K::Mma;
  static constexpr int TM = Mma::Shape::kM;
  static constexpr int TN = Mma::Shape::kN;
  static constexpr int WM = Mma::Policy::Operator::Shape::kM;
  static constexpr int WN = Mma::Policy::Operator::Shape::kN;
  static constexpr int WCM = TM / WM;
  static constexpr int WCN = TN / WN;
  static constexpr int LD = TM + 8;   // halfs per staged channel row (16-byte aligned rows, fewer bank conflicts)
  static constexpr int kThreads = K::kThreadCount;
  static constexpr size_t kEpiBytes = size_t(TN) * LD * sizeof(__half);
  static constexpr size_t kSmem =
      sizeof(typename K::SharedStorage) > kEpiBytes ? sizeof(typename K::SharedStorage) : kEpiBytes;
};

// HAS_RB (idea 228, branch 153's fold): the residual is a 1x1x1 shortcut's GEMM output g before its bias rbias;
// each residual element is first r = fp16(fp32(g) + fp32(rbias[n])) (__fadd_rn, RN: main's g + bias, materialized
// there as its own tensor), then added as above.
template <class K, bool HAS_RES, bool VEC, bool HAS_RB = false>
__global__ void __launch_bounds__(K::kThreadCount)
    conv_ncdhw_kernel(typename K::Params params, const __half* __restrict__ bias, const __half* __restrict__ res,
                      __half* __restrict__ out, long long M, int Kc, long long rsc, long long rst, long long HW,
                      const __half* __restrict__ rbias = nullptr) {
  auto rfix = [&](__half r, float rbn) -> __half {
    if (HAS_RB) return __float2half_rn(__fadd_rn(__half2float(r), rbn));
    return r;
  };
  // residual element (n, m) (m = z * HW + p * Q + q) at n * rsc + z * rst + (m % HW): each frame's P x Q plane
  // contiguous, any channel / frame strides (a contiguous residual: rsc = M, rst = HW)
  // (contiguous: no division; else 32-bit: M < 2^31 checked on the host)
  const bool rcontig = (rsc == M) && (rst == HW);
  const unsigned hw32 = (unsigned)HW;
  auto roff = [&](int n, long long m) -> long long {
    if (rcontig) return n * M + m;
    unsigned mm = (unsigned)m;
    unsigned z = mm / hw32;
    return n * rsc + (long long)z * rst + (mm - z * hw32);
  };
  using Mma = typename K::Mma;
  using P = Epi<K>;
  extern __shared__ __align__(16) unsigned char smem_raw[];
  auto& ss = *reinterpret_cast<typename K::SharedStorage*>(smem_raw);

  typename K::ThreadblockSwizzle sw;
  cutlass::gemm::GemmCoord tile = sw.get_tile_offset(params.swizzle_log_tile);
  if (params.grid_tiled_shape.m() <= tile.m() || params.grid_tiled_shape.n() <= tile.n()) return;

  int tid = threadIdx.x;
  long long m0 = (long long)tile.m() * P::TM;
  int n0 = tile.n() * P::TN;
  if (HAS_RES) {
    // the epilogue's residual tile (TN channel rows of TM * 2 bytes) to L2 while the mainloop runs: its loads then
    // hit L2 instead of waiting on DRAM in the CTA's serial epilogue. A hint only (no data or ordering effect).
    constexpr int LINES = P::TM * 2 / 128;   // 128-byte lines per channel row
    for (int i = tid; i < P::TN * LINES; i += P::kThreads) {
      int n = n0 + i / LINES;
      long long m = m0 + (i % LINES) * 64;
      if (n < Kc && m < M) {
        const __half* p = res + roff(n, m);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p));
      }
    }
  }
  typename Mma::IteratorA ia(params.iterator_A, params.problem_size, params.ptr_A, tid,
                             cutlass::MatrixCoord(tile.m() * Mma::Shape::kM, tile.k() * Mma::Shape::kK));
  typename Mma::IteratorB ib(params.iterator_B, params.problem_size, params.ptr_B, tid,
                             cutlass::MatrixCoord(tile.k() * Mma::Shape::kK, tile.n() * Mma::Shape::kN));
  int warp_idx = cutlass::canonical_warp_idx_sync();
  int lane = tid % 32;
  Mma mma(ss.main_loop, tid, warp_idx, lane);
  typename Mma::FragmentC acc;
  acc.clear();
  // the stock CUTLASS mainloop (ends with cp.async drained and __syncthreads: shared memory free for the epilogue)
  mma(params.gemm_k_iterations, acc, ia, ib, acc, params.gemm_k_iterations_per_channel);

  // stage: accumulator fragment -> fp16 (RN) -> smem [n][m]. MmaTensorOp's fragment: m16n8 tile (mi, ni) at
  // (mi + ni * RI) * 4, its 4 floats at rows lane / 4 (+ 8 for 2, 3), columns 2 * (lane % 4) (+ 1 for 1, 3).
  __half* st = reinterpret_cast<__half*>(smem_raw);
  constexpr int RI = P::WM / 16;
  constexpr int CI = P::WN / 8;
  static_assert(Mma::FragmentC::kElements == RI * CI * 4, "unexpected accumulator fragment");
  int wmn = warp_idx % (P::WCM * P::WCN);
  int wm = wmn % P::WCM;
  int wn = wmn / P::WCM;
  const float* a = reinterpret_cast<const float*>(&acc);
  CUTLASS_PRAGMA_UNROLL
  for (int ni = 0; ni < CI; ++ni) {
    CUTLASS_PRAGMA_UNROLL
    for (int mi = 0; mi < RI; ++mi) {
      CUTLASS_PRAGMA_UNROLL
      for (int i = 0; i < 4; ++i) {
        int row = wm * P::WM + mi * 16 + (lane >> 2) + (i >> 1) * 8;
        int col = wn * P::WN + ni * 8 + (lane & 3) * 2 + (i & 1);
        st[col * P::LD + row] = __float2half_rn(a[(mi + ni * RI) * 4 + i]);
      }
    }
  }
  __syncthreads();

  // store: channel rows of TM output positions, 8 positions (16 bytes) per access, consecutive threads along m
  constexpr int VPR = P::TM / 8;
  constexpr int ITER = P::TN * VPR / P::kThreads;
  static_assert(ITER * P::kThreads == P::TN * VPR, "tile not a multiple of the CTA's accesses");
  if (VEC) {
    // full-vector path: every residual load of the thread first (in flight together), then the adds and stores
    uint4 rv[HAS_RES ? ITER : 1];
    if (HAS_RES) {
      CUTLASS_PRAGMA_UNROLL
      for (int it = 0; it < ITER; ++it) {
        int v = tid + it * P::kThreads;
        int n = n0 + v / VPR;
        long long m = m0 + (v % VPR) * 8;
        if (n < Kc && m + 8 <= M) rv[it] = *reinterpret_cast<const uint4*>(res + roff(n, m));
      }
    }
    CUTLASS_PRAGMA_UNROLL
    for (int it = 0; it < ITER; ++it) {
      int v = tid + it * P::kThreads;
      int nl = v / VPR;
      int ml = (v % VPR) * 8;
      int n = n0 + nl;
      long long m = m0 + ml;
      if (n >= Kc || m >= M) continue;
      const __half* src = st + nl * P::LD + ml;
      float b = __half2float(bias[n]);
      float rbn = HAS_RB ? __half2float(rbias[n]) : 0.0f;
      long long base = (long long)n * M + m;
      if (m + 8 <= M) {
        uint4 yv = *reinterpret_cast<const uint4*>(src);
        const __half* yh = reinterpret_cast<const __half*>(&yv);
        const __half* rh = reinterpret_cast<const __half*>(&rv[HAS_RES ? it : 0]);
        uint4 ov;
        __half* oh = reinterpret_cast<__half*>(&ov);
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 8; ++j) {
          __half o = __float2half_rn(__fadd_rn(__half2float(yh[j]), b));
          if (HAS_RES) o = __float2half_rn(__fadd_rn(__half2float(o), __half2float(rfix(rh[j], rbn))));
          oh[j] = o;
        }
        *reinterpret_cast<uint4*>(out + base) = ov;
      } else {
        for (int j = 0; j < 8 && m + j < M; ++j) {
          __half o = __float2half_rn(__fadd_rn(__half2float(src[j]), b));
          if (HAS_RES)
            o = __float2half_rn(__fadd_rn(__half2float(o), __half2float(rfix(res[roff(n, m + j)], rbn))));
          out[base + j] = o;
        }
      }
    }
    return;
  }
  for (int v = tid; v < P::TN * VPR; v += P::kThreads) {
    int nl = v / VPR;
    int ml = (v % VPR) * 8;
    int n = n0 + nl;
    long long m = m0 + ml;
    if (n >= Kc || m >= M) continue;
    const __half* src = st + nl * P::LD + ml;
    float b = __half2float(bias[n]);
    float rbn = HAS_RB ? __half2float(rbias[n]) : 0.0f;
    long long base = (long long)n * M + m;
    if (VEC && m + 8 <= M) {
      uint4 yv = *reinterpret_cast<const uint4*>(src);
      const __half* yh = reinterpret_cast<const __half*>(&yv);
      uint4 rv;
      if (HAS_RES) rv = *reinterpret_cast<const uint4*>(res + roff(n, m));
      const __half* rh = reinterpret_cast<const __half*>(&rv);
      uint4 ov;
      __half* oh = reinterpret_cast<__half*>(&ov);
      CUTLASS_PRAGMA_UNROLL
      for (int j = 0; j < 8; ++j) {
        __half o = __float2half_rn(__fadd_rn(__half2float(yh[j]), b));
        if (HAS_RES) o = __float2half_rn(__fadd_rn(__half2float(o), __half2float(rfix(rh[j], rbn))));
        oh[j] = o;
      }
      *reinterpret_cast<uint4*>(out + base) = ov;
    } else {
      for (int j = 0; j < 8 && m + j < M; ++j) {
        __half o = __float2half_rn(__fadd_rn(__half2float(src[j]), b));
        if (HAS_RES)
          o = __float2half_rn(__fadd_rn(__half2float(o), __half2float(rfix(res[roff(n, m + j)], rbn))));
        out[base + j] = o;
      }
    }
  }
}

// out[0, n, z, p, q] = conv3d(x, w)[...] + b[n] (+ res[0, n, z, p, q]); x / w channel stride 1 (any NDHWC strides
// for x), out packed NCDHW, res with contiguous P x Q planes, batch 1. Returns 0 on success, else a status code (nothing launched).
template <class C, bool ALLOW_RB = false>
int run_ncdhw(const at::Tensor& x, const at::Tensor& w, const at::Tensor& b, const std::optional<at::Tensor>& r,
              const at::Tensor& out, const std::optional<at::Tensor>& rb = std::nullopt) {
  using Conv = typename C::Conv;
  using K = typename C::Kernel;
  using P = Epi<K>;
  int N = x.size(0), Ci = x.size(1), D = x.size(2), H = x.size(3), W = x.size(4);
  int Kc = w.size(0), T = w.size(2), R = w.size(3), S = w.size(4);
  int Z = out.size(2), Pp = out.size(3), Q = out.size(4);
  if (N != 1 || x.stride(1) != 1 || w.stride(1) != 1 || w.size(1) != Ci || out.size(1) != Kc) return 10;
  if (Z != D - T + 1 || Pp != H - R + 1 || Q != W - S + 1 || !out.is_contiguous()) return 11;
  if (b.numel() != Kc || !b.is_contiguous()) return 12;
  bool has_res = r.has_value();
  // the residual: out's shape, each frame's P x Q plane contiguous (w stride 1, h stride Q); channel and frame
  // strides free (the upsampler's output is [t][c] ordered)
  long long rsc = 0, rst = 0, HW = (long long)Pp * Q;
  if (has_res) {
    if (r->sizes() != out.sizes() || r->scalar_type() != at::kHalf || r->stride(4) != 1 || r->stride(3) != Q)
      return 13;
    if (r->stride(1) <= 0 || r->stride(2) <= 0) return 14;
    rsc = r->stride(1);
    rst = r->stride(2);
  }
  bool has_rb = rb.has_value();
  if (has_rb && (!ALLOW_RB || !has_res || rb->scalar_type() != at::kHalf || rb->numel() != Kc || !rb->is_contiguous()))
    return 17;
  cutlass::conv::Conv3dProblemSize prob(
      cutlass::Tensor5DCoord(N, D, H, W, Ci), cutlass::Tensor5DCoord(Kc, T, R, S, Ci), cutlass::make_Coord(0, 0, 0),
      cutlass::make_Coord(1, 1, 1), cutlass::make_Coord(1, 1, 1), cutlass::Tensor5DCoord(N, Z, Pp, Q, Kc),
      cutlass::conv::Mode::kCrossCorrelation, 1);
  cutlass::TensorRef<E, L> rx(reinterpret_cast<E*>(x.data_ptr()), layout_of(x));
  cutlass::TensorRef<E, L> rw(reinterpret_cast<E*>(w.data_ptr()), layout_of(w));
  // the CUTLASS output refs are unused (this kernel's own epilogue writes `out`); a packed NDHWC view of out's bytes
  cutlass::TensorRef<E, L> ry(reinterpret_cast<E*>(out.data_ptr()),
                              L::packed(cutlass::Tensor5DCoord(N, Z, Pp, Q, Kc)));
  typename Conv::Arguments args(prob, rx, rw, ry, ry, {1.0f, 0.0f});
  if (Conv::can_implement(args) != cutlass::Status::kSuccess) return 100;
  typename K::Params params(args, nullptr);
  long long M = (long long)Z * Pp * Q;
  if (M >= (1LL << 31)) return 15;
  bool vec = (M % 8 == 0) && (reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0) &&
             (!has_res || (reinterpret_cast<uintptr_t>(r->data_ptr()) % 16 == 0 && HW % 8 == 0 && rsc % 8 == 0 &&
                           rst % 8 == 0));
  typename K::ThreadblockSwizzle sw;
  dim3 grid = sw.get_grid_shape(params.grid_tiled_shape);
  dim3 block(K::kThreadCount, 1, 1);
  int smem = int(P::kSmem);
  auto stream = at::cuda::getCurrentCUDAStream();
  const __half* bp = reinterpret_cast<const __half*>(b.data_ptr());
  const __half* rp = has_res ? reinterpret_cast<const __half*>(r->data_ptr()) : nullptr;
  __half* op = reinterpret_cast<__half*>(out.data_ptr());
  const __half* rbp = has_rb ? reinterpret_cast<const __half*>(rb->data_ptr()) : nullptr;
#define VAE_LAUNCH(HR, VC, RB)                                                                                \
  {                                                                                                          \
    auto kern = conv_ncdhw_kernel<K, HR, VC, RB>;                                                            \
    static bool attr = false;                                                                                \
    if (!attr) {                                                                                             \
      if (cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) != cudaSuccess)       \
        return 300;                                                                                          \
      attr = true;                                                                                           \
    }                                                                                                        \
    kern<<<grid, block, smem, stream>>>(params, bp, rp, op, M, Kc, rsc, rst, HW, rbp);                       \
  }
  if constexpr (ALLOW_RB) {
    if (has_rb) {
      if (vec) VAE_LAUNCH(true, true, true) else VAE_LAUNCH(true, false, true)
      return cudaPeekAtLastError() == cudaSuccess ? 0 : 400;
    }
  }
  if (has_res) {
    if (vec) VAE_LAUNCH(true, true, false) else VAE_LAUNCH(true, false, false)
  } else {
    if (vec) VAE_LAUNCH(false, true, false) else VAE_LAUNCH(false, false, false)
  }
#undef VAE_LAUNCH
  return cudaPeekAtLastError() == cudaSuccess ? 0 : 400;
}

}  // namespace vae_cutlass

// ---- the config table: id -> (CTA tile, warp tile, stages, swizzle[, epilogue width]), all at K tile 64 ----
// 0: 128x128x64, warps 64x64x64 (4), 3 stages: cudnn's tile
// 1: 128x128x64, warps 64x32x64 (8), 3 stages
// 2: 128x128x64, warps 64x64x64 (4), 3 stages, swizzle 4
// (The decoder head, 256 -> 12, has no bitwise K64 config: N-32 tiles 128x32 / 64x32 differ from cudnn's indexed
//  kernel by up to 0.0039, idea 124 job 1828; it keeps cudnn.)
// The encoder's (idea 159; K tile = cudnn's K chunk there: 32 at Cin 16 / 160, 64 at Cin 320), run as Cout parts
// (one launch per part over a Cout slice of the weight, writing its channel slice of one output):
// 3: 256x128x32, warps 64x64x32 (8), 3 stages     4: 256x32x32, warps 64x32x32 (4), 3 stages
// 5: 128x128x32, warps 64x64x32 (4), 3 stages     6: 256x32x32, warps 64x32x32 (4), 4 stages
// 7: 256x64x32, warps 64x64x32 (4), 3 stages      8: 128x64x64, warps 64x32x64 (4), 4 stages
#ifndef VAE_CUTLASS_NO_BIND   // (experiment builds include this file for its templates only)
#define VAE_CFG_0 vae_cutlass::Cfg<128, 128, 64, 64, 64, 64, 3, 1>
#define VAE_CFG_1 vae_cutlass::Cfg<128, 128, 64, 64, 32, 64, 3, 1>
#define VAE_CFG_2 vae_cutlass::Cfg<128, 128, 64, 64, 64, 64, 3, 4>
#define VAE_CFG_3 vae_cutlass::Cfg<256, 128, 32, 64, 64, 32, 3, 1>
#define VAE_CFG_4 vae_cutlass::Cfg<256, 32, 32, 64, 32, 32, 3, 1>
#define VAE_CFG_5 vae_cutlass::Cfg<128, 128, 32, 64, 64, 32, 3, 1>
#define VAE_CFG_6 vae_cutlass::Cfg<256, 32, 32, 64, 32, 32, 4, 1>
#define VAE_CFG_7 vae_cutlass::Cfg<256, 64, 32, 64, 64, 32, 3, 1>
#define VAE_CFG_8 vae_cutlass::Cfg<128, 64, 64, 64, 32, 64, 4, 1>

int conv_ncdhw(at::Tensor x, at::Tensor w, at::Tensor b, std::optional<at::Tensor> r, at::Tensor out, int64_t cfg) {
  switch (cfg) {
    case 0: return vae_cutlass::run_ncdhw<VAE_CFG_0>(x, w, b, r, out);
    case 1: return vae_cutlass::run_ncdhw<VAE_CFG_1>(x, w, b, r, out);
    case 2: return vae_cutlass::run_ncdhw<VAE_CFG_2>(x, w, b, r, out);
    case 3: return vae_cutlass::run_ncdhw<VAE_CFG_3>(x, w, b, r, out);
    case 4: return vae_cutlass::run_ncdhw<VAE_CFG_4>(x, w, b, r, out);
    case 5: return vae_cutlass::run_ncdhw<VAE_CFG_5>(x, w, b, r, out);
    case 6: return vae_cutlass::run_ncdhw<VAE_CFG_6>(x, w, b, r, out);
    default: return 1;
  }
}

// conv_ncdhw with a 1x1x1 shortcut's bias rb folded into the residual (r = fp16(g + rb[n]) as it loads; idea 228):
// the decoder's up block 2 / 3 conv2 configs only
int conv_ncdhw_rb(at::Tensor x, at::Tensor w, at::Tensor b, at::Tensor r, at::Tensor rb, at::Tensor out, int64_t cfg) {
  switch (cfg) {
    case 0: return vae_cutlass::run_ncdhw<VAE_CFG_0, true>(x, w, b, r, out, rb);
    case 1: return vae_cutlass::run_ncdhw<VAE_CFG_1, true>(x, w, b, r, out, rb);
    default: return 1;
  }
}

// y = conv3d(x, w) into y, an NDHWC-strided view (channel stride 1: e.g. a channel slice of one channels-last
// output), CUTLASS's own epilogue (fp32 accumulator -> fp16 RN, alpha 1, beta 0)
int conv_ndhwc(at::Tensor x, at::Tensor w, at::Tensor y, int64_t cfg) {
  switch (cfg) {
    case 0: return vae_cutlass::run<VAE_CFG_0>(x, w, y);
    case 3: return vae_cutlass::run<VAE_CFG_3>(x, w, y);
    case 4: return vae_cutlass::run<VAE_CFG_4>(x, w, y);
    case 7: return vae_cutlass::run<VAE_CFG_7>(x, w, y);
    case 8: return vae_cutlass::run<VAE_CFG_8>(x, w, y);
    default: return 1;
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("conv_ncdhw", &conv_ncdhw, "conv3d + bias (+ residual), NCDHW out");
  m.def("conv_ncdhw_rb", &conv_ncdhw_rb, "conv3d + bias + (shortcut GEMM output + its bias), NCDHW out");
  m.def("conv_ndhwc", &conv_ndhwc, "conv3d into an NDHWC-strided output (no bias)");
}
#endif  // VAE_CUTLASS_NO_BIND
