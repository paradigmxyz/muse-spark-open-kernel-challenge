// Python bindings of router_splitk.cu
#include <torch/extension.h>
void sv_run(torch::Tensor x, torch::Tensor w, torch::Tensor ws, torch::Tensor cnt, torch::Tensor out_b, torch::Tensor out_f, int64_t kid, int64_t n_bf, int64_t S);
void sv_split(torch::Tensor in, torch::Tensor out_b, torch::Tensor out_f, int64_t n_bf, int64_t nr);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sv_run", torch::wrap_pybind_function(sv_run), "sv_run");
  m.def("sv_split", torch::wrap_pybind_function(sv_split), "sv_split");
}
