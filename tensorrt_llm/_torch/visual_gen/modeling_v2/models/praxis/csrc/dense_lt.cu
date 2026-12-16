// cuBLASLt dense GEMMs with a chosen algorithm (op praxis.dense_linear, impl "lt_pinned"; reference
// F.linear). BF16 operands and output, CUBLAS_COMPUTE_32F (fp32 accumulation), fp32 alpha / beta, as torch's
// own bf16 GEMMs. Layouts (row-major torch views):
//   0 "tn": out[M, N] = x[M, K] @ w[N, K]^T (+ bias[N] via CUBLASLT_EPILOGUE_BIAS)   (F.linear)
//   1 "nn": out[M, N] = x[M, K] @ w[K, N]                                          (x @ w)
// Runs on torch's cublasLt handle and current stream; the workspace comes from torch's caching allocator on
// that stream. No host sync. An algorithm is the 8-word cublasLtMatmulAlgo_t (int64 CPU tensor [8]), from
// heuristics() or from_config() (the algo's config attributes, rebuilt with cublasLtMatmulAlgoInit).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cublasLt.h>

#include <cstring>
#include <map>
#include <memory>
#include <tuple>
#include <vector>

#define LT_CHECK(expr)                                                                         \
  do {                                                                                         \
    cublasStatus_t s_ = (expr);                                                                \
    TORCH_CHECK(s_ == CUBLAS_STATUS_SUCCESS, "cublasLt status ", (int)s_, " at " #expr);       \
  } while (0)

namespace {

struct Problem {
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
  ~Problem() {
    if (op) cublasLtMatmulDescDestroy(op);
    if (a) cublasLtMatrixLayoutDestroy(a);
    if (b) cublasLtMatrixLayoutDestroy(b);
    if (c) cublasLtMatrixLayoutDestroy(c);
  }
};

using Key = std::tuple<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t>;
std::map<Key, std::unique_ptr<Problem>>& problems() {
  static std::map<Key, std::unique_ptr<Problem>> m;
  return m;
}

// The cached descriptors of one problem (M, N, K, layout, bias, ldx, ldo); the bias pointer is set per call.
Problem& problem(int64_t M, int64_t N, int64_t K, int64_t layout, bool bias, int64_t ldx, int64_t ldo) {
  Key key{M, N, K, layout, bias ? 1 : 0, ldx, ldo};
  auto& m = problems();
  auto it = m.find(key);
  if (it != m.end()) return *it->second;
  auto p = std::make_unique<Problem>();
  LT_CHECK(cublasLtMatmulDescCreate(&p->op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  cublasOperation_t ta = layout == 0 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
  LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (bias) {
    cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi)));
    cudaDataType_t bt = CUDA_R_16BF;
    LT_CHECK(cublasLtMatmulDescSetAttribute(p->op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bt, sizeof(bt)));
  }
  // column-major views: A = w, B = x, C = D = out^T [N, M]
  if (layout == 0) {
    LT_CHECK(cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, K, N, K));
  } else {
    LT_CHECK(cublasLtMatrixLayoutCreate(&p->a, CUDA_R_16BF, N, K, N));
  }
  LT_CHECK(cublasLtMatrixLayoutCreate(&p->b, CUDA_R_16BF, K, M, ldx));
  LT_CHECK(cublasLtMatrixLayoutCreate(&p->c, CUDA_R_16BF, N, M, ldo));
  auto& ref = *p;
  m.emplace(key, std::move(p));
  return ref;
}

void check_operands(const torch::Tensor& x, const torch::Tensor& w, const torch::Tensor& out, int64_t layout,
                    int64_t* M, int64_t* N, int64_t* K) {
  TORCH_CHECK(x.dim() == 2 && w.dim() == 2 && out.dim() == 2, "dense_lt: 2-D operands");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && w.scalar_type() == at::kBFloat16 &&
                  out.scalar_type() == at::kBFloat16, "dense_lt: bf16 operands");
  TORCH_CHECK(x.stride(1) == 1 && w.stride(1) == 1 && out.stride(1) == 1, "dense_lt: unit inner stride");
  TORCH_CHECK(w.is_contiguous(), "dense_lt: contiguous weight");
  *M = x.size(0);
  *K = x.size(1);
  *N = layout == 0 ? w.size(0) : w.size(1);
  TORCH_CHECK((layout == 0 ? w.size(1) : w.size(0)) == *K, "dense_lt: K mismatch");
  TORCH_CHECK(out.size(0) == *M && out.size(1) == *N, "dense_lt: out shape");
}

cublasLtMatmulAlgo_t algo_of(const torch::Tensor& t) {
  TORCH_CHECK(t.device().is_cpu() && t.scalar_type() == at::kLong && t.numel() == 8, "dense_lt: algo int64[8]");
  cublasLtMatmulAlgo_t algo;
  static_assert(sizeof(algo) == 64, "cublasLtMatmulAlgo_t is 8 words");
  std::memcpy(&algo, t.data_ptr<int64_t>(), sizeof(algo));
  return algo;
}

torch::Tensor algo_tensor(const cublasLtMatmulAlgo_t& algo) {
  auto t = torch::empty({8}, torch::dtype(torch::kLong));
  std::memcpy(t.data_ptr<int64_t>(), &algo, sizeof(algo));
  return t;
}

template <typename T>
int64_t cfg(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) {
  T v{};
  size_t got = 0;
  if (cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &v, sizeof(v), &got) != CUBLAS_STATUS_SUCCESS) return -1;
  return (int64_t)v;
}

// [algo id, tile, stages, splitK, reduction scheme, swizzle, custom option, inner shape, cluster shape]
std::vector<int64_t> config_of(const cublasLtMatmulAlgo_t& algo) {
  return {cfg<int32_t>(algo, CUBLASLT_ALGO_CONFIG_ID),
          cfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_TILE_ID),
          cfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_STAGES_ID),
          cfg<int32_t>(algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM),
          cfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME),
          cfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING),
          cfg<uint32_t>(algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION),
          cfg<uint16_t>(algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID),
          cfg<uint16_t>(algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID)};
}

}  // namespace

int64_t version() { return (int64_t)cublasLtGetVersion(); }

// Up to max_algos heuristic algorithms for the problem at workspace ws_bytes: (algos int64 [n, 8],
// info int64 [n, 11] = config_of + [workspace bytes, waves * 1000]).
std::vector<torch::Tensor> heuristics(int64_t M, int64_t N, int64_t K, int64_t layout, bool bias, int64_t ldx,
                                      int64_t ldo, int64_t ws_bytes, int64_t max_algos) {
  auto& p = problem(M, N, K, layout, bias, ldx, ldo);
  cublasLtMatmulPreference_t pref;
  LT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
  uint64_t ws = (uint64_t)ws_bytes;
  LT_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)));
  std::vector<cublasLtMatmulHeuristicResult_t> res(max_algos);
  int n = 0;
  auto handle = at::cuda::getCurrentCUDABlasLtHandle();
  cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(handle, p.op, p.a, p.b, p.c, p.c, pref, (int)max_algos,
                                                     res.data(), &n);
  cublasLtMatmulPreferenceDestroy(pref);
  if (st != CUBLAS_STATUS_SUCCESS) n = 0;
  auto algos = torch::empty({n, 8}, torch::dtype(torch::kLong));
  auto info = torch::empty({n, 11}, torch::dtype(torch::kLong));
  for (int i = 0; i < n; ++i) {
    std::memcpy(algos[i].data_ptr<int64_t>(), &res[i].algo, sizeof(res[i].algo));
    auto c = config_of(res[i].algo);
    c.push_back((int64_t)res[i].workspaceSize);
    c.push_back((int64_t)(res[i].wavesCount * 1000.0f));
    for (int j = 0; j < 11; ++j) info[i][j] = c[j];
  }
  return {algos, info};
}

std::vector<int64_t> config(torch::Tensor algo) { return config_of(algo_of(algo)); }

// The algorithm with these config attributes (config_of's first 9 fields) for the problem.
torch::Tensor from_config(int64_t M, int64_t N, int64_t K, int64_t layout, bool bias, int64_t ldx, int64_t ldo,
                          std::vector<int64_t> c) {
  TORCH_CHECK(c.size() >= 9, "dense_lt: config has 9 fields");
  (void)problem(M, N, K, layout, bias, ldx, ldo);
  cublasLtMatmulAlgo_t algo;
  auto handle = at::cuda::getCurrentCUDABlasLtHandle();
  LT_CHECK(cublasLtMatmulAlgoInit(handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, CUDA_R_16BF,
                                  CUDA_R_16BF, (int)c[0], &algo));
  uint32_t tile = c[1], stages = c[2], red = c[4], swz = c[5], cust = c[6];
  int32_t split = c[3];
  uint16_t inner = c[7], cluster = c[8];
  LT_CHECK(cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tile, sizeof(tile)));
  LT_CHECK(cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &stages, sizeof(stages)));
  LT_CHECK(cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &split, sizeof(split)));
  LT_CHECK(cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)));
  LT_CHECK(cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &swz, sizeof(swz)));
  LT_CHECK(cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cust, sizeof(cust)));
  if (c[7] >= 0)
    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &inner, sizeof(inner));
  if (c[8] >= 0)
    cublasLtMatmulAlgoConfigSetAttribute(&algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cluster, sizeof(cluster));
  return algo_tensor(algo);
}

// cublasLtMatmulAlgoCheck: workspace bytes the algorithm needs for the problem, or -1 if unsupported.
int64_t check(int64_t M, int64_t N, int64_t K, int64_t layout, bool bias, int64_t ldx, int64_t ldo,
              torch::Tensor algo_t) {
  auto& p = problem(M, N, K, layout, bias, ldx, ldo);
  auto algo = algo_of(algo_t);
  cublasLtMatmulHeuristicResult_t r;
  auto handle = at::cuda::getCurrentCUDABlasLtHandle();
  if (cublasLtMatmulAlgoCheck(handle, p.op, p.a, p.b, p.c, p.c, &algo, &r) != CUBLAS_STATUS_SUCCESS) return -1;
  return (int64_t)r.workspaceSize;
}

// out = x @ op(w) (+ bias) with the algorithm, on the current stream; ws_bytes of workspace (0: none).
void matmul(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias, torch::Tensor out,
            torch::Tensor algo_t, int64_t layout, int64_t ws_bytes) {
  int64_t M, N, K;
  check_operands(x, w, out, layout, &M, &N, &K);
  bool has_bias = bias.has_value() && bias->defined();
  auto& p = problem(M, N, K, layout, has_bias, x.stride(0), out.stride(0));
  if (has_bias) {
    TORCH_CHECK(layout == 0 && bias->scalar_type() == at::kBFloat16 && bias->numel() == N && bias->is_contiguous(),
                "dense_lt: bias bf16 [N], tn");
    const void* bp = bias->data_ptr();
    LT_CHECK(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp)));
  }
  auto algo = algo_of(algo_t);
  float alpha = 1.0f, beta = 0.0f;
  auto stream = at::cuda::getCurrentCUDAStream();
  torch::Tensor ws;
  void* wsp = nullptr;
  if (ws_bytes > 0) {
    ws = torch::empty({ws_bytes}, x.options().dtype(torch::kByte));
    wsp = ws.data_ptr();
  }
  auto handle = at::cuda::getCurrentCUDABlasLtHandle();
  LT_CHECK(cublasLtMatmul(handle, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &beta, out.data_ptr(), p.c,
                          out.data_ptr(), p.c, &algo, wsp, (size_t)ws_bytes, stream.stream()));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("version", &version);
  m.def("heuristics", &heuristics);
  m.def("config", &config);
  m.def("from_config", &from_config);
  m.def("check", &check);
  m.def("matmul", &matmul, py::arg("x"), py::arg("w"), py::arg("bias"), py::arg("out"), py::arg("algo"),
        py::arg("layout"), py::arg("ws_bytes"));
}
