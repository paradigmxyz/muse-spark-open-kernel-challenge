// Declaration of the WGS extension's entry point (wgs_launch.cu) for torch's load_inline.
// Derived from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0): the okc_run prototype in
// kernels/muse_moe_w4a16.py @ 34352903, renamed wgs_moe_forward; see srt/layers/moe/muse_spark_wgs/__init__.py
// for the retained NOTICE and the list of changes.
// clang-format off

#include <torch/extension.h>
void wgs_moe_forward(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
                     torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void wgs_grouped_forward(std::vector<torch::Tensor> w, torch::Tensor owners, torch::Tensor tokens, torch::Tensor x,
                         torch::Tensor workspace, torch::Tensor intermediate, torch::Tensor partials, int64_t tiles, int64_t sms);
