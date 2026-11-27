// SPDX-License-Identifier: Apache-2.0
// Python binding of sm90_moe_prefill.cu.
#include <torch/extension.h>
void moe_prefill_route(torch::Tensor ids, torch::Tensor lmap, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt);
void moe_prefill_gather_plan(
    torch::Tensor p,
    torch::Tensor gw,
    torch::Tensor lid,
    torch::Tensor pos,
    torch::Tensor counts,
    torch::Tensor xt,
    torch::Tensor rrow,
    torch::Tensor offsets,
    torch::Tensor tiles,
    torch::Tensor ntiles,
    torch::Tensor rows,
    int64_t fine,
    double pn_eps);
void moe_prefill_fused(
    torch::Tensor w13,
    torch::Tensor w2,
    torch::Tensor xt,
    torch::Tensor inter,
    torch::Tensor y,
    torch::Tensor tiles,
    torch::Tensor ntiles,
    torch::Tensor gs13,
    torch::Tensor gs2,
    int64_t nctas,
    int64_t smem,
    torch::Tensor counter,
    torch::Tensor done,
    int64_t flags);
void moe_prefill_combine(
    torch::Tensor y, torch::Tensor rrow, torch::Tensor lid, torch::Tensor topw, torch::Tensor pw, torch::Tensor out);
void moe_prefill_init(int64_t smem);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("moe_prefill_route", torch::wrap_pybind_function(moe_prefill_route), "moe_prefill_route");
  m.def("moe_prefill_gather_plan", torch::wrap_pybind_function(moe_prefill_gather_plan), "moe_prefill_gather_plan");
  m.def("moe_prefill_fused", torch::wrap_pybind_function(moe_prefill_fused), "moe_prefill_fused");
  m.def("moe_prefill_combine", torch::wrap_pybind_function(moe_prefill_combine), "moe_prefill_combine");
  m.def("moe_prefill_init", torch::wrap_pybind_function(moe_prefill_init), "moe_prefill_init");
}
