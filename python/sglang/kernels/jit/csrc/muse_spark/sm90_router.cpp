// SPDX-License-Identifier: Apache-2.0
// Python binding of sm90_router.cu.
#include <torch/extension.h>
int rr_small(int64_t w, int64_t x, int64_t out, int m, int64_t stream);
void rk(torch::Tensor Wc, torch::Tensor x, torch::Tensor out, int64_t S, torch::Tensor zc);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("rr_small", torch::wrap_pybind_function(rr_small), "rr_small");
  m.def("rk", torch::wrap_pybind_function(rk), "rk");
}
