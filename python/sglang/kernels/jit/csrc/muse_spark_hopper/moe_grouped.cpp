// Python bindings of moe_grouped.cu
#include <torch/extension.h>
void grouped_init(int64_t smem);
std::vector<int64_t> grouped_attrs();
void grouped_routes(torch::Tensor ids, int64_t ls, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt);
void grouped_gather_plan(torch::Tensor x, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts, torch::Tensor xt,
                    torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles,
                    torch::Tensor rows, int64_t order);
void grouped_fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y,
              torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas,
              int64_t smem, torch::Tensor zb, int64_t flags);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("grouped_init", torch::wrap_pybind_function(grouped_init), "grouped_init");
  m.def("grouped_attrs", torch::wrap_pybind_function(grouped_attrs), "grouped_attrs");
  m.def("grouped_routes", torch::wrap_pybind_function(grouped_routes), "grouped_routes");
  m.def("grouped_gather_plan", torch::wrap_pybind_function(grouped_gather_plan), "grouped_gather_plan");
  m.def("grouped_fused", torch::wrap_pybind_function(grouped_fused), "grouped_fused");
}
