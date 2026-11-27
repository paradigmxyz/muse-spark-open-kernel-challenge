// SPDX-License-Identifier: Apache-2.0
// Python binding of sm90_moe.cu.
#include <torch/extension.h>
void muse_sm90_moe_run(
    std::vector<torch::Tensor> w,
    std::vector<torch::Tensor> scratch,
    torch::Tensor x,
    torch::Tensor ids,
    torch::Tensor tw,
    torch::Tensor out,
    torch::Tensor lmap,
    int64_t nloc,
    int64_t grid);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("muse_sm90_moe_run", torch::wrap_pybind_function(muse_sm90_moe_run), "muse_sm90_moe_run");
}
