// Stock CUTLASS 2.x implicit-GEMM conv3d fprop for the Wan2.2 VAE decoder's 3x3x3 convs
// (kernels/vae_cutlass.py): Sm80 mma.sync m16n8k16, fp16 in, fp32 accumulate, fp16 out (RN),
// NDHWC activation / filter / output, optimized iterator, no split-K, LinearCombination(1, 0).
//
// Bits: the iterator walks the filter taps (t, r, s) and, inside each tap, the channel chunk; the K tile fixes the
// order of the k16 MMA chain into each fp32 accumulator, so a kernel whose K tile equals cudnn's K chunk sums in
// cudnn's order (branch 92 S0c: torch.equal with F.conv3d channels-last with any M / N tile, stage count or warp
// tile). Every config is still checked bitwise against cudnn at first sight before it serves (vae_cutlass.py).
//
// The activation may be any NDHWC-strided view (c stride 1, 16-byte aligned base and strides): the iterator takes
// the w / h / d / n strides from the tensor. The output is packed NDHWC (the epilogue treats it as [M, K]).
#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

#include "cutlass/cutlass.h"
#include "cutlass/conv/kernel/default_conv3d_fprop.h"
#include "cutlass/conv/device/implicit_gemm_convolution.h"
#include "cutlass/epilogue/thread/linear_combination.h"

namespace vae_cutlass {

using E = cutlass::half_t;
using L = cutlass::layout::TensorNDHWC;

// EV: the (stock) epilogue's vector width; it must divide Cout (4 for the decoder head's 12 channels)
template <int TM, int TN, int TK, int WM, int WN, int WK, int ST, int SW, int EV = 8>
struct Cfg {
  using Kernel = typename cutlass::conv::kernel::DefaultConv3dFprop<
      E, L, E, L, E, L, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<TM, TN, TK>, cutlass::gemm::GemmShape<WM, WN, WK>,
      cutlass::gemm::GemmShape<16, 8, 16>, cutlass::epilogue::thread::LinearCombination<E, EV, float, float>,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<SW>, ST, cutlass::arch::OpMultiplyAdd,
      cutlass::conv::IteratorAlgorithm::kOptimized>::Kernel;
  using Conv = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
};

inline L layout_of(const at::Tensor& t) {
  // NDHWC strides (w, h, d, n) of a [N, C, D, H, W] tensor whose channel stride is 1
  L::Stride s;
  s[0] = t.stride(4);
  s[1] = t.stride(3);
  s[2] = t.stride(2);
  s[3] = t.stride(0);
  return L(s);
}

// y = conv3d(x, w) (no padding, stride 1, no bias): x [N, C, D, H, W], w [K, C, T, R, S], y [N, K, Z, P, Q], all
// fp16 with channel stride 1; y packed NDHWC. Returns 0 on success, else a status code (nothing launched).
template <class C>
int run(const at::Tensor& x, const at::Tensor& w, const at::Tensor& y) {
  using Conv = typename C::Conv;
  int N = x.size(0), Ci = x.size(1), D = x.size(2), H = x.size(3), W = x.size(4);
  int K = w.size(0), T = w.size(2), R = w.size(3), S = w.size(4);
  int Z = y.size(2), P = y.size(3), Q = y.size(4);
  if (x.stride(1) != 1 || w.stride(1) != 1 || y.stride(1) != 1 || w.size(1) != Ci || y.size(1) != K) return 10;
  if (Z != D - T + 1 || P != H - R + 1 || Q != W - S + 1 || y.size(0) != N) return 11;
  cutlass::conv::Conv3dProblemSize prob(
      cutlass::Tensor5DCoord(N, D, H, W, Ci), cutlass::Tensor5DCoord(K, T, R, S, Ci), cutlass::make_Coord(0, 0, 0),
      cutlass::make_Coord(1, 1, 1), cutlass::make_Coord(1, 1, 1), cutlass::Tensor5DCoord(N, Z, P, Q, K),
      cutlass::conv::Mode::kCrossCorrelation, 1);
  cutlass::TensorRef<E, L> rx(reinterpret_cast<E*>(x.data_ptr()), layout_of(x));
  cutlass::TensorRef<E, L> rw(reinterpret_cast<E*>(w.data_ptr()), layout_of(w));
  cutlass::TensorRef<E, L> ry(reinterpret_cast<E*>(y.data_ptr()), layout_of(y));
  typename Conv::Arguments args(prob, rx, rw, ry, ry, {1.0f, 0.0f});
  Conv op;
  cutlass::Status st = op.can_implement(args);
  if (st != cutlass::Status::kSuccess) return 100 + int(st);
  if (op.get_workspace_size(args) != 0) return 200;
  auto stream = at::cuda::getCurrentCUDAStream();
  st = op.initialize(args, nullptr, stream);
  if (st != cutlass::Status::kSuccess) return 300 + int(st);
  st = op(stream);
  return st == cutlass::Status::kSuccess ? 0 : 400 + int(st);
}

}  // namespace vae_cutlass
