// Muse Spark NVFP4 W4A16 routed-expert kernel (WGS), part 4 of 4: the host launcher (the extension's entry point).
// Derived from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0); see
// srt/layers/moe/muse_spark_wgs/__init__.py for the retained NOTICE and the list of changes.
// clang-format off

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>

static size_t wgs_smem_bytes() {
  size_t base = ((sizeof(muse_wgs::Smem) + 127) / 128) * 128;
  return base + (size_t)muse_wgs::WGS_NS * muse_wgs::WEIGHT_SLOT_BYTES + (size_t)muse_wgs::WGS_NX * muse_wgs::WGS_XS;
}

// One launch over x [M <= MMAX, 4096] (runner.py chunks longer inputs).
// w: gate/up bank (uint8), gate/up global scales (FP32, one per local expert), down bank, down global scales,
//    post-expert norm w' (bf16 [4096]).
// scratch (shared by every layer on the device, left ready for the next launch by the kernel):
//    [0] int32: 8 + 1024 unused ints, the second ss copy (EMAX), the flag region (MF_INTS);
//    [1] fp32: ss (EMAX), ybuf (EMAX x 4096), the stream-K fixup area (WGS_FIXF);
//    [2] bf16: an unused EMAX x 4096 region, then xA and xB (WGS_XROWS x 4096 each).
void wgs_moe_forward(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
                     torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid) {
  muse_wgs::Params p{};
  TORCH_CHECK(w.size() == 5, "WGS: want 5 weight tensors (gate/up bank, its scales, down bank, its scales, norm)");
  p.wAs = (const unsigned char*)w[0].data_ptr(); p.gsA = (const float*)w[1].data_ptr();
  p.wBs = (const unsigned char*)w[2].data_ptr(); p.gsB = (const float*)w[3].data_ptr();
  p.normw = (const __nv_bfloat16*)w[4].data_ptr();
  TORCH_CHECK((size_t)scratch[1].numel() >= (size_t)muse_wgs::EMAX + (size_t)muse_wgs::EMAX * muse_wgs::HD + muse_wgs::WGS_FIXF,
              "WGS: scratch[1] needs the stream-K fixup area after ybuf");
  // a middle share's fixup slot is its CTA's: every CTA index needs one (and the share index fits the counter)
  TORCH_CHECK(grid >= 1 && grid < muse_wgs::WGS_SLOTS, "WGS: the grid must be below WGS_SLOTS (one fixup slot per CTA)");
  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr(); p.topk_ids = (const int*)ids.data_ptr(); p.topk_w = (const float*)tw.data_ptr();
  p.M = (int)x.size(0); p.lo = (int)lo; p.nloc = (int)nloc;
  TORCH_CHECK(((uintptr_t)ids.data_ptr() & 15) == 0 && ids.is_contiguous(), "topk_ids must be 16 B aligned and contiguous");
  int* ib = (int*)scratch[0].data_ptr();
  p.ss = (float*)scratch[1].data_ptr();
  TORCH_CHECK(scratch[0].numel() >= 8 + 1024 + muse_wgs::EMAX, "WGS: scratch[0] needs the second ss copy");
  p.ss1 = reinterpret_cast<float*>(ib + 8 + 1024);
  p.mfl = ib + 8 + 1024 + muse_wgs::EMAX;
  p.ybuf = p.ss + muse_wgs::EMAX;
  TORCH_CHECK((size_t)scratch[2].numel() >= ((size_t)muse_wgs::EMAX + 2 * (size_t)muse_wgs::WGS_XROWS) * muse_wgs::HD,
              "WGS: scratch[2] needs xA / xB");
  p.xA = (__nv_bfloat16*)scratch[2].data_ptr() + (size_t)muse_wgs::EMAX * muse_wgs::HD;
  p.xB = p.xA + (size_t)muse_wgs::WGS_XROWS * muse_wgs::HD;
  p.xready = p.mfl + muse_wgs::MF_XR;
  p.doneAs = p.mfl + muse_wgs::MF_DA;
  TORCH_CHECK((size_t)scratch[0].numel() >= (size_t)(8 + 1024 + muse_wgs::EMAX + muse_wgs::MF_INTS), "WGS: scratch[0] needs the flag region");
  p.out = (__nv_bfloat16*)out.data_ptr();
  static bool attr = false;
  size_t sm = wgs_smem_bytes();
  if (!attr) {
    cudaError_t e0 = cudaFuncSetAttribute(muse_wgs::fused_moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    TORCH_CHECK(e0 == cudaSuccess, "WGS smem attribute failed");
    int occ0 = 0;
    cudaError_t o0 = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ0, muse_wgs::fused_moe_kernel, muse_wgs::NTL, sm);
    TORCH_CHECK(o0 == cudaSuccess && occ0 >= 1, "WGS requires one resident CTA per SM with actual dynamic smem");
    attr = true;
  }
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(muse_wgs::NTL);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = st;
  // Cooperative: every CTA is resident at once, which the kernel's cross-CTA waits rely on (they have no timeout,
  // see "Waits" in wgs_common.cuh); a launch that cannot be co-resident returns an error instead.
  cudaLaunchAttribute attrs[1];
  attrs[0].id = cudaLaunchAttributeCooperative;
  attrs[0].val.cooperative = 1;
  cfg.attrs = attrs;
  cfg.numAttrs = 1;
  const cudaError_t err = cudaLaunchKernelEx(&cfg, muse_wgs::fused_moe_kernel, p);
  TORCH_CHECK(err == cudaSuccess, "WGS cooperative launch failed: ", cudaGetErrorString(err));
}
