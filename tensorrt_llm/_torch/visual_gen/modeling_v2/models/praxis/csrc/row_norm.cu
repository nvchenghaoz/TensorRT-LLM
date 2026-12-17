// Register-resident row kernels of Praxis-1 (ideas P20 / P21 / P23): bitwise equal to main's Triton kernels
// (kernels/rms_norm.py _block_rms_norm_kernel, kernels/residual_norm.py _residual_norm_kernel,
// ops/silu_mul.py, kernels/swiglu.py silu_mul2) and to the reference ops.
//
// block_rms_norm / residual_norm (N = TT * 4 * J columns = 3072): TT threads per row, thread t holds the
// 4-vectors t, t + TT, .. of its row in registers (J x uint2), so the row is read once. The sum of squares is
// reduced in the running torch's F.rms_norm order (kernels/rms_norm.torch_order, main's Triton kernels): per
// thread a sequential fma over its vectors' elements in column order, then the warp shuffle-down tree
// (offsets 16 .. 1); TT = 32 (torch 2.15's QuACK RMSNorm: one warp per row, J = 24) ends there, TT = 128
// (torch 2.14's vectorized_layer_norm, J = 6) adds the cross-warp halving tree ((w0 + w2) + (w1 + w3)).
// sigma2 = sum / N (div.rn), rstd = rsqrt.approx.f32
// (sigma2 + eps) (the instruction torch's rsqrtf compiles to), y = bf16(w * (rstd * v)) with w = 1 + weight,
// then bf16(y * s). Every fp32 op is an explicit IEEE intrinsic (__fadd_rn / __fmul_rn / __fmaf_rn /
// __fdiv_rn: round to nearest, no FMA contraction, no flush to zero); built without -use_fast_math.
//
// residual_norm's prologue (the decoder / encoder block entry):
//   ADD  v = bf16(x + d)
//   MOD  v = bf16(v * bf16(1 + scale[r]) + shift[r]), r the decoder grid's source row of the token
//   STORE_X  xo = v
//
// silu_mul / silu_mul2: bf16(float(bf16(x / (1 + expf(-x)))) * up), 8 bf16 per thread per step (uint4),
// grid-stride; expf the accurate CUDA expf (torch's silu), the division IEEE.
//
// Launches take raw device pointers on torch's current stream (no allocation, no sync: graph capturable).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

typedef __nv_bfloat16 bf16;

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float rbf(float f) { return __bfloat162float(__float2bfloat16_rn(f)); }
__device__ __forceinline__ uint32_t pack2(float lo, float hi) {
  uint32_t a = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo));
  uint32_t b = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi));
  return a | (b << 16);
}
__device__ __forceinline__ float rsqrt_approx(float a) {
  float r;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(a));
  return r;
}
__device__ __forceinline__ void unpack4(uint2 u, float* f) {
  f[0] = bf_lo(u.x); f[1] = bf_hi(u.x); f[2] = bf_lo(u.y); f[3] = bf_hi(u.y);
}

constexpr int N_COLS = 3072;

// rstd of a row from each thread's partial sum: the warp tree; at TT = 128 then the cross-warp halving tree
template <int TT, int RPB>
__device__ __forceinline__ float row_rstd(float acc, float (*red)[4], int grp, int t, float n, float eps) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc = __fadd_rn(acc, __shfl_down_sync(0xffffffffu, acc, off));
  float total;
  if constexpr (TT == 32) {
    total = __shfl_sync(0xffffffffu, acc, 0);
  } else {
    static_assert(TT == 128, "32 or 128 threads per row");
    if ((t & 31) == 0) red[grp][t >> 5] = acc;
    __syncthreads();
    total = __fadd_rn(__fadd_rn(red[grp][0], red[grp][2]), __fadd_rn(red[grp][1], red[grp][3]));
  }
  float sigma2 = __fdiv_rn(total, n);
  return rsqrt_approx(__fadd_rn(sigma2, eps));
}

template <int T, int J>
__device__ __forceinline__ void normalize_store(const float (*v)[4], const bf16* __restrict__ w, bf16* yrow,
                                                int t, float rstd, bool has_s, float s) {
#pragma unroll
  for (int j = 0; j < J; ++j) {
    const int col = 4 * (t + T * j);
    uint2 wu = *reinterpret_cast<const uint2*>(w + col);
    float wf[4];
    unpack4(wu, wf);
    float y[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float yy = rbf(__fmul_rn(__fadd_rn(1.0f, wf[i]), __fmul_rn(rstd, v[j][i])));
      y[i] = has_s ? __fmul_rn(yy, s) : yy;
    }
    uint2 o;
    o.x = pack2(y[0], y[1]);
    o.y = pack2(y[2], y[3]);
    *reinterpret_cast<uint2*>(yrow + col) = o;
  }
}

template <int T, int RPB, bool HAS_S>
__global__ void __launch_bounds__(T * RPB) block_rms_norm_kernel(const bf16* __restrict__ x,
                                                                  const bf16* __restrict__ w,
                                                                  const bf16* __restrict__ s,
                                                                  bf16* __restrict__ y, long rows, long sx,
                                                                  long sy, float eps) {
  constexpr int J = N_COLS / (4 * T);
  __shared__ float red[RPB][4];
  const int grp = threadIdx.x / T, t = threadIdx.x % T;
  long row = (long)blockIdx.x * RPB + grp;
  const bool live = row < rows;
  if (!live) row = rows - 1;   // keep every thread in the barrier; dead groups store nothing
  const bf16* xr = x + row * sx;
  uint2 u[J];
#pragma unroll
  for (int j = 0; j < J; ++j) u[j] = *reinterpret_cast<const uint2*>(xr + 4 * (t + T * j));
  float v[J][4];
  float acc = 0.0f;
#pragma unroll
  for (int j = 0; j < J; ++j) {
    unpack4(u[j], v[j]);
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = __fmaf_rn(v[j][i], v[j][i], acc);
  }
  const float rstd = row_rstd<T, RPB>(acc, red, grp, t, (float)(T * 4 * J), eps);
  const float sf = HAS_S ? rbf(__bfloat162float(*s)) : 0.0f;
  if (live) normalize_store<T, J>(v, w, y + row * sy, t, rstd, HAS_S, sf);
}

struct ResArgs {
  const bf16 *x0, *x1, *d0, *d1, *sh0, *sh1, *sc0, *sc1;
  bf16* xo;
  const bf16* w;
  const bf16* s;
  bf16* y;
  long n0, sx0, sx1, sd0, sd1, ssh0, ssh1, ssc0, ssc1, sxo, sy, rows;
  long n_reg, plane, width, lo_plane, lo_width, ph, pw;
  float eps;
};

template <int T, int RPB, bool ADD, bool MOD, bool STORE_X>
__global__ void __launch_bounds__(T * RPB) residual_norm_kernel(const ResArgs a) {
  constexpr int J = N_COLS / (4 * T);
  __shared__ float red[RPB][4];
  const int grp = threadIdx.x / T, t = threadIdx.x % T;
  long row = (long)blockIdx.x * RPB + grp;
  const bool live = row < a.rows;
  if (!live) row = a.rows - 1;
  const bool second = row >= a.n0;
  const long local = second ? row - a.n0 : row;
  const bf16* xr = second ? a.x1 + local * a.sx1 : a.x0 + local * a.sx0;
  uint2 ux[J], ud[J], ush[J], usc[J];
#pragma unroll
  for (int j = 0; j < J; ++j) ux[j] = *reinterpret_cast<const uint2*>(xr + 4 * (t + T * j));
  if (ADD) {
    const bf16* dr = second ? a.d1 + local * a.sd1 : a.d0 + local * a.sd0;
#pragma unroll
    for (int j = 0; j < J; ++j) ud[j] = *reinterpret_cast<const uint2*>(dr + 4 * (t + T * j));
  }
  if (MOD) {
    // decoder grid row map (kernels/modulate.py MODE 1): registers read row 0
    // 32-bit row map (the host checks every quantity fits; 64-bit division is emulated and slow)
    long src = 0;
    if (local >= a.n_reg) {
      const unsigned uu = (unsigned)(local - a.n_reg);
      const unsigned plane = (unsigned)a.plane, width = (unsigned)a.width;
      const unsigned f = uu / plane;
      const unsigned rem = uu - f * plane;
      const unsigned yy = rem / width;
      const unsigned xx = rem - yy * width;
      src = 1 + (long)f * a.lo_plane + (long)(yy / (unsigned)a.ph) * a.lo_width + (long)(xx / (unsigned)a.pw);
    }
    const bf16* shr = second ? a.sh1 + src * a.ssh1 : a.sh0 + src * a.ssh0;
    const bf16* scr = second ? a.sc1 + src * a.ssc1 : a.sc0 + src * a.ssc0;
#pragma unroll
    for (int j = 0; j < J; ++j) {
      ush[j] = *reinterpret_cast<const uint2*>(shr + 4 * (t + T * j));
      usc[j] = *reinterpret_cast<const uint2*>(scr + 4 * (t + T * j));
    }
  }
  float v[J][4];
  float acc = 0.0f;
  bf16* xo = a.xo + row * a.sxo;
#pragma unroll
  for (int j = 0; j < J; ++j) {
    unpack4(ux[j], v[j]);
    if (ADD) {
      float d[4];
      unpack4(ud[j], d);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[j][i] = rbf(__fadd_rn(v[j][i], d[i]));
    }
    if (MOD) {
      float sh[4], sc[4];
      unpack4(ush[j], sh);
      unpack4(usc[j], sc);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float s1 = rbf(__fadd_rn(sc[i], 1.0f));
        v[j][i] = rbf(__fadd_rn(__fmul_rn(v[j][i], s1), sh[i]));
      }
    }
    if (STORE_X && live) {
      uint2 o;
      o.x = pack2(v[j][0], v[j][1]);
      o.y = pack2(v[j][2], v[j][3]);
      *reinterpret_cast<uint2*>(xo + 4 * (t + T * j)) = o;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) acc = __fmaf_rn(v[j][i], v[j][i], acc);
  }
  const float rstd = row_rstd<T, RPB>(acc, red, grp, t, (float)(T * 4 * J), a.eps);
  const float sf = rbf(__bfloat162float(*a.s));
  if (live) normalize_store<T, J>(v, a.w, a.y + row * a.sy, t, rstd, true, sf);
}

__device__ __forceinline__ float silu_r(float x) {
  return rbf(__fdiv_rn(x, __fadd_rn(1.0f, expf(-x))));
}

__device__ __forceinline__ uint32_t silu_mul_pair(uint32_t g, uint32_t u) {
  return pack2(__fmul_rn(silu_r(bf_lo(g)), bf_lo(u)), __fmul_rn(silu_r(bf_hi(g)), bf_hi(u)));
}

// out[r, c] = silu(a[r * sa + c]) * b[r * sb + c], out contiguous [rows, H]; 8 columns per thread, one row per
// blockIdx.y and its 8-column vectors over blockIdx.x (no index division)
__global__ void silu_mul_kernel(const bf16* __restrict__ a, const bf16* __restrict__ b, bf16* __restrict__ out,
                                int h8, long sa, long sb) {
  const int v = blockIdx.x * blockDim.x + threadIdx.x;
  if (v >= h8) return;
  const long r = blockIdx.y;
  const long c = 8L * v;
  const uint4 g = *reinterpret_cast<const uint4*>(a + r * sa + c);
  const uint4 u = *reinterpret_cast<const uint4*>(b + r * sb + c);
  uint4 o;
  o.x = silu_mul_pair(g.x, u.x);
  o.y = silu_mul_pair(g.y, u.y);
  o.z = silu_mul_pair(g.z, u.z);
  o.w = silu_mul_pair(g.w, u.w);
  *reinterpret_cast<uint4*>(out + r * h8 * 8 + c) = o;
}

template <typename P>
inline P ptr(int64_t p) { return reinterpret_cast<P>(static_cast<uintptr_t>(p)); }

template <int T, int RPB>
void launch_brn(int64_t x, int64_t w, int64_t s, int64_t y, int64_t rows, int64_t sx, int64_t sy, float eps,
                bool has_s, cudaStream_t st) {
  const unsigned grid = (unsigned)((rows + RPB - 1) / RPB);
  if (has_s)
    block_rms_norm_kernel<T, RPB, true><<<grid, T * RPB, 0, st>>>(ptr<const bf16*>(x), ptr<const bf16*>(w),
                                                                 ptr<const bf16*>(s), ptr<bf16*>(y), rows, sx, sy,
                                                                 eps);
  else
    block_rms_norm_kernel<T, RPB, false><<<grid, T * RPB, 0, st>>>(ptr<const bf16*>(x), ptr<const bf16*>(w),
                                                                  ptr<const bf16*>(s), ptr<bf16*>(y), rows, sx,
                                                                  sy, eps);
}

}  // namespace

// x [rows, 3072] rows at stride sx (elements), y rows at sy; s a 0-dim bf16 (has_s) or ignored; threads per row
// 128 (rows per block 1, 2 or 4) or 32 (4 or 8)
void block_rms_norm(int64_t x, int64_t w, int64_t s, int64_t y, int64_t rows, int64_t sx, int64_t sy, double eps,
                    bool has_s, int64_t rpb, int64_t threads) {
  if (rows <= 0) return;
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  const float e = (float)eps;
  const int64_t key = threads * 16 + rpb;
  switch (key) {
    case 128 * 16 + 1: launch_brn<128, 1>(x, w, s, y, rows, sx, sy, e, has_s, st); break;
    case 128 * 16 + 2: launch_brn<128, 2>(x, w, s, y, rows, sx, sy, e, has_s, st); break;
    case 128 * 16 + 4: launch_brn<128, 4>(x, w, s, y, rows, sx, sy, e, has_s, st); break;
    case 32 * 16 + 4: launch_brn<32, 4>(x, w, s, y, rows, sx, sy, e, has_s, st); break;
    case 32 * 16 + 8: launch_brn<32, 8>(x, w, s, y, rows, sx, sy, e, has_s, st); break;
    default: TORCH_CHECK(false, "threads per row 128 (rows per block 1, 2, 4) or 32 (4, 8)");
  }
}

template <int T, int RPB, bool ADD, bool MOD, bool STORE_X>
static void launch_res(const ResArgs& a, cudaStream_t st) {
  const unsigned grid = (unsigned)((a.rows + RPB - 1) / RPB);
  residual_norm_kernel<T, RPB, ADD, MOD, STORE_X><<<grid, T * RPB, 0, st>>>(a);
}

template <int T, int RPB>
static void dispatch_res(const ResArgs& a, bool add, bool mod, bool store_x, cudaStream_t st) {
  const int key = (add ? 4 : 0) | (mod ? 2 : 0) | (store_x ? 1 : 0);
  switch (key) {
    case 0: launch_res<T, RPB, false, false, false>(a, st); break;
    case 1: launch_res<T, RPB, false, false, true>(a, st); break;
    case 2: launch_res<T, RPB, false, true, false>(a, st); break;
    case 3: launch_res<T, RPB, false, true, true>(a, st); break;
    case 4: launch_res<T, RPB, true, false, false>(a, st); break;
    case 5: launch_res<T, RPB, true, false, true>(a, st); break;
    case 6: launch_res<T, RPB, true, true, false>(a, st); break;
    default: launch_res<T, RPB, true, true, true>(a, st); break;
  }
}

// ptrs: x0 x1 d0 d1 sh0 sh1 sc0 sc1 xo w s y; ints: n0 sx0 sx1 sd0 sd1 ssh0 ssh1 ssc0 ssc1 sxo sy rows n_reg
// plane width lo_plane lo_width ph pw
void residual_norm(std::vector<int64_t> p, std::vector<int64_t> n, double eps, bool add, bool mod, bool store_x,
                   int64_t rpb, int64_t threads) {
  TORCH_CHECK(p.size() == 12 && n.size() == 19, "12 pointers, 19 ints");
  ResArgs a;
  a.x0 = ptr<const bf16*>(p[0]); a.x1 = ptr<const bf16*>(p[1]);
  a.d0 = ptr<const bf16*>(p[2]); a.d1 = ptr<const bf16*>(p[3]);
  a.sh0 = ptr<const bf16*>(p[4]); a.sh1 = ptr<const bf16*>(p[5]);
  a.sc0 = ptr<const bf16*>(p[6]); a.sc1 = ptr<const bf16*>(p[7]);
  a.xo = ptr<bf16*>(p[8]); a.w = ptr<const bf16*>(p[9]); a.s = ptr<const bf16*>(p[10]); a.y = ptr<bf16*>(p[11]);
  a.n0 = n[0]; a.sx0 = n[1]; a.sx1 = n[2]; a.sd0 = n[3]; a.sd1 = n[4]; a.ssh0 = n[5]; a.ssh1 = n[6];
  a.ssc0 = n[7]; a.ssc1 = n[8]; a.sxo = n[9]; a.sy = n[10]; a.rows = n[11]; a.n_reg = n[12]; a.plane = n[13];
  a.width = n[14]; a.lo_plane = n[15]; a.lo_width = n[16]; a.ph = n[17]; a.pw = n[18];
  a.eps = (float)eps;
  if (a.rows <= 0) return;
  if (mod) TORCH_CHECK(a.plane > 0 && a.width > 0 && a.ph > 0 && a.pw > 0 && a.rows < (1L << 31), "decoder grid");
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  if (threads == 32) {
    TORCH_CHECK(rpb == 4, "32 threads per row: 4 rows per block");
    dispatch_res<32, 4>(a, add, mod, store_x, st);
    return;
  }
  TORCH_CHECK(threads == 128, "threads per row 32 or 128");
  switch (rpb) {
    case 1: dispatch_res<128, 1>(a, add, mod, store_x, st); break;
    case 2: dispatch_res<128, 2>(a, add, mod, store_x, st); break;
    case 4: dispatch_res<128, 4>(a, add, mod, store_x, st); break;
    default: TORCH_CHECK(false, "rows per block 1, 2 or 4");
  }
}

// out [rows, h] contiguous = silu(a) * b, a / b rows at strides sa / sb (elements); h, sa, sb multiples of 8
void silu_mul(int64_t a, int64_t b, int64_t out, int64_t rows, int64_t h, int64_t sa, int64_t sb, int64_t threads,
              int64_t max_blocks) {
  (void)max_blocks;
  if (rows <= 0) return;
  TORCH_CHECK(rows < 65536, "silu_mul: rows < 65536 (grid y)");
  const int h8 = (int)(h / 8);
  const int t = (int)(threads < h8 ? threads : h8);
  const dim3 grid((unsigned)((h8 + t - 1) / t), (unsigned)rows);
  silu_mul_kernel<<<grid, (unsigned)t, 0, at::cuda::getCurrentCUDAStream()>>>(
      ptr<const bf16*>(a), ptr<const bf16*>(b), ptr<bf16*>(out), h8, sa, sb);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("block_rms_norm", &block_rms_norm, "register-resident block_rms_norm, N = 3072");
  m.def("residual_norm", &residual_norm, "register-resident residual_norm (ADD / MOD / STORE_X), N = 3072");
  m.def("silu_mul", &silu_mul, "bf16(bf16(silu(a)) * b), 8 bf16 per thread step");
}
