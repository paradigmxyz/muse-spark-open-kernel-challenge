// Extracted from muse_official_moe_prefill.py; original attributions and license notices remain there.
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime_api.h>
int grouped_init(int);
void grouped_route(const int*, int*, int*, int*, int, int, cudaStream_t);
void grouped_gather(const void*, const int*, const int*, const int*, void*, int*, int*, int*, int*, int*, int, cudaStream_t);
void grouped_gemm(const void*, const void*, const int*, const int*, const float*, void*, int, int, bool, bool, int, cudaStream_t);
void grouped_combine(const void*, const int*, const int*, const float*, const void*, void*, int, cudaStream_t);
void init(int bytes) { TORCH_CHECK(grouped_init(bytes) == cudaSuccess, "grouped shared memory init"); }
void route(torch::Tensor ids, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt, int offset) {
  grouped_route(ids.data_ptr<int>(), lid.data_ptr<int>(), pos.data_ptr<int>(), cnt.data_ptr<int>(), ids.numel(), offset, c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gather(torch::Tensor x, torch::Tensor lid, torch::Tensor pos, torch::Tensor cnt, torch::Tensor xt,
            torch::Tensor rr, torch::Tensor off, torch::Tensor tiles, torch::Tensor nt, torch::Tensor rows) {
  grouped_gather(x.data_ptr(), lid.data_ptr<int>(), pos.data_ptr<int>(), cnt.data_ptr<int>(), xt.data_ptr(), rr.data_ptr<int>(),
                  off.data_ptr<int>(), tiles.data_ptr<int>(), nt.data_ptr<int>(), rows.data_ptr<int>(), x.size(0), c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void gemm(torch::Tensor w, torch::Tensor x, torch::Tensor tiles, torch::Tensor nt, torch::Tensor scale,
          torch::Tensor out, int n, int grid_y, bool gated, bool batch, int bytes) {
  grouped_gemm(w.data_ptr(), x.data_ptr(), tiles.data_ptr<int>(), nt.data_ptr<int>(), scale.data_ptr<float>(),
               out.data_ptr(), n, grid_y, gated, batch, bytes, c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void combine(torch::Tensor y, torch::Tensor rr, torch::Tensor lid, torch::Tensor scores, torch::Tensor norm, torch::Tensor out) {
  grouped_combine(y.data_ptr(), rr.data_ptr<int>(), lid.data_ptr<int>(), scores.data_ptr<float>(), norm.data_ptr(), out.data_ptr(), out.size(0), c10::cuda::getCurrentCUDAStream());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
