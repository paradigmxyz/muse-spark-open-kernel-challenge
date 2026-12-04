// SPDX-License-Identifier: Apache-2.0
// Derived from vjeux, alygg77, trxphxle; full notices in okc_moe_license.py.
// Modified 2026-11-01: serving integration.

#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);

void okc_init(int64_t device);
