// Adapted from vjeux/okc-2026 f35a41ee1c13e316dabbf772830d47b23b453393, Apache2.

#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime_api.h>
void k_moe_gather_plan(const void* p, const void* gw, const int* lid, const int* pos, const int* counts, void* xt, int* rrow,
                       int* offsets, int* tiles, int* ntiles, int* rows, int order, int T, cudaStream_t st);
void k_moe_combine(const void* y, const int* rrow, const int* lid, const float* topw, const void* pw, void* out, int T,
                   cudaStream_t st);
void k_moe_init(int smem);
void k_moe_fused(const void* w13, const void* w2, const void* s13, const void* s2, const void* xt, void* inter, void* y, const int* tiles, const int* ntiles,
                 const float* gs13, const float* gs2, int nctas, int smem, int* counter, int* done, int fine,
                 cudaStream_t st);
static cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream(); }
void moe_gather_plan(torch::Tensor p, torch::Tensor gw, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts,
                     torch::Tensor xt, torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles,
                     torch::Tensor rows, int64_t order) {
  const int T = (int)p.size(0);
  k_moe_gather_plan(p.data_ptr(), gw.numel() ? gw.data_ptr() : nullptr, lid.data_ptr<int>(), pos.data_ptr<int>(), counts.data_ptr<int>(), xt.data_ptr(),
                    rrow.data_ptr<int>(), offsets.data_ptr<int>(), tiles.data_ptr<int>(), ntiles.data_ptr<int>(), rows.data_ptr<int>(),
                    (int)order, T, cur());
}

void moe_combine(torch::Tensor y, torch::Tensor rrow, torch::Tensor lid, torch::Tensor topw, torch::Tensor pw, torch::Tensor out) {
  k_moe_combine(y.data_ptr(), rrow.data_ptr<int>(), lid.data_ptr<int>(), topw.data_ptr<float>(), pw.data_ptr(),
                out.data_ptr(), (int)out.size(0), cur());
}

void moe_fused(torch::Tensor w13, torch::Tensor w2, torch::Tensor s13, torch::Tensor s2, torch::Tensor xt, torch::Tensor inter, torch::Tensor y, torch::Tensor tiles,
               torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas, int64_t smem, torch::Tensor counter,
               torch::Tensor done, int64_t fine) {
  k_moe_fused(w13.data_ptr(), w2.data_ptr(), s13.data_ptr(), s2.data_ptr(), xt.data_ptr(), inter.data_ptr(), y.data_ptr(), tiles.data_ptr<int>(),
              ntiles.data_ptr<int>(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), (int)nctas, (int)smem, counter.data_ptr<int>(),
              done.data_ptr<int>(), (int)fine, cur());
}

void moe_init(int64_t smem) { k_moe_init((int)smem); }

PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) {
  m.def("moe_gather_plan", &moe_gather_plan);
  m.def("moe_combine", &moe_combine);
  m.def("moe_fused", &moe_fused);
  m.def("moe_init", &moe_init);
}
