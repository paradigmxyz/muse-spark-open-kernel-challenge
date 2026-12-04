// SPDX-License-Identifier: Apache-2.0
// Derived from vjeux, alygg77, trxphxle; full notices in okc_moe_license.py.
// Modified 2026-11-01: prefill consumer entry points of grouped.cuh (built with OKC_M2).

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

void grouped_m2_init_cuda();
void grouped_m2_launch_cuda(const void*, const void*, const float*, const void*, const void*, const float*,
                            const void*, const void*, const int*, void*, void*, void*, int*, int*, int*, int*, int*,
                            int*, int*, int*, int*, int*, int, int, int, int, cudaStream_t);

void grouped_init(int64_t device) {
  const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
  grouped_m2_init_cuda();
}

// s: {xt, inter, y (may alias xt), lid, pos, counts, rrow, offsets, tiles, ntiles, rows, counter, done}
void grouped_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> s, torch::Tensor x, torch::Tensor ids,
                 int64_t lo, int64_t nctas, torch::Tensor gain) {
  TORCH_CHECK(w.size() == 14 && s.size() == 13, "grouped state length");
  TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == at::kBFloat16,
              "grouped requires contiguous CUDA BF16 input");
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 4096 && x.size(0) > 0 && x.size(0) <= 16384, "grouped input bounds");
  TORCH_CHECK(ids.scalar_type() == at::kInt && ids.is_contiguous() &&
              ids.dim() == 2 && ids.size(0) == x.size(0) && ids.size(1) == 8, "grouped route metadata");
  TORCH_CHECK(ids.device() == x.device(), "grouped route device");
  TORCH_CHECK(gain.numel() == 0 || (gain.numel() == 4096 && gain.is_contiguous() && gain.device() == x.device() &&
              gain.scalar_type() == at::kBFloat16), "grouped pre-norm gain");
  for (const auto& t : s) TORCH_CHECK(t.is_contiguous() && t.device() == x.device(), "grouped scratch device/layout");
  for (int i : {0, 1, 2, 3, 4, 5}) TORCH_CHECK(w[i].is_contiguous() && w[i].device() == x.device(), "grouped weight device/layout");
  const c10::cuda::CUDAGuard guard(x.device());
  grouped_m2_launch_cuda(w[0].data_ptr(), w[1].data_ptr(), w[2].data_ptr<float>(),
      w[3].data_ptr(), w[4].data_ptr(), w[5].data_ptr<float>(), x.data_ptr(),
      gain.numel() ? gain.data_ptr() : nullptr, ids.data_ptr<int>(),
      s[0].data_ptr(), s[1].data_ptr(), s[2].data_ptr(), s[3].data_ptr<int>(), s[4].data_ptr<int>(),
      s[5].data_ptr<int>(), s[6].data_ptr<int>(), s[7].data_ptr<int>(), s[8].data_ptr<int>(),
      s[9].data_ptr<int>(), s[10].data_ptr<int>(), s[11].data_ptr<int>(), s[12].data_ptr<int>(),
      static_cast<int>(x.size(0)), static_cast<int>(lo), static_cast<int>(s[12].numel()),
      static_cast<int>(nctas), at::cuda::getCurrentCUDAStream(x.get_device()));
}
