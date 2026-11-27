// Python bindings of moe_fused.cu
#include <torch/extension.h>
void moe_fused_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
std::vector<int64_t> moe_fused_attrs();

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_fused_run", torch::wrap_pybind_function(moe_fused_run), "moe_fused_run");
  m.def("moe_fused_attrs", torch::wrap_pybind_function(moe_fused_attrs), "moe_fused_attrs");
}
