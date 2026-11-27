// Host entry points of pf (pf_moe_device.cuh): the routed Muse Spark experts of one EP8 rank (32 local NVFP4 experts,
// hidden 4096, intermediate 4096, top-8 of 256) as grouped register-A wgmma GEMMs. Configuration of the judged
// build: 2 consumer warpgroups (setmaxnreg 232 / producer 40), 128-token tiles, one k-step per wgmma group.
//
// Every launch goes to TVMFFIEnvGetStream(kDLCUDA, device of the tensors), which tvm-ffi sets for the duration of
// the call to torch's current stream on that device (taken from the first CUDA tensor argument); under
// torch.cuda.graph that is the capture stream. No host synchronisation, readback or allocation happens here.
#pragma once

#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>

#include <dlpack/dlpack.h>
#include <tvm/ffi/container/tensor.h>

#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>

#include "pf_moe_device.cuh"

namespace sglang {

struct PfMoe {
  using Cfg = pf::Cfg<2, 128>;
  using GemmFn = void (*)(pf::GP, CUtensorMap, CUtensorMap, CUtensorMap, CUtensorMap);
  using Gemm12Fn = void (*)(pf::GP12, CUtensorMap, CUtensorMap, CUtensorMap, CUtensorMap, CUtensorMap, CUtensorMap);
  static constexpr int kTokenTile = 128;
  static constexpr int kTopK = 8;
  static constexpr int kStages = pf::NST;
  static constexpr int kMaxDevices = 72;

  // ids int32 [T, 8] (global expert ids), ls int32 [1] (first local expert), x bf16 [T, 4096], prew fp32 [4096]
  // (1 + pre-expert norm w); meta int32 [256] (zeroed once before the first call), pos int32 [T, 8],
  // sq fp32 [P], xg bf16 [P, 4096] with P >= 8 T, dep int32 [8192].
  static void prep(
      const tvm::ffi::TensorView x,
      const tvm::ffi::TensorView ids,
      const tvm::ffi::TensorView ls,
      const tvm::ffi::TensorView prew,
      const tvm::ffi::TensorView meta,
      const tvm::ffi::TensorView pos,
      const tvm::ffi::TensorView sq,
      const tvm::ffi::TensorView xg,
      const tvm::ffi::TensorView dep,
      bool pdl) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"num_positions"};
    auto device = SymbolicDevice{};
    TensorMatcher({T, pf::D}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(x);
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(ids);
    TensorMatcher({1}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(ls);
    TensorMatcher({pf::D}).with_dtype<float>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(prew);
    TensorMatcher({pf::M_SIZE}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(meta);
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(pos);
    TensorMatcher({P}).with_dtype<float>().with_device<kDLCUDA>(device).verify(sq);
    TensorMatcher({P, pf::D}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(xg);
    TensorMatcher({pf::DEP_MAX}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(dep);
    const int64_t num_tokens = T.unwrap();
    RuntimeCheck(num_tokens > 0, "pf_prep: no tokens");
    RuntimeCheck(P.unwrap() >= kTopK * num_tokens, "pf_prep: positions ", P.unwrap(), " < 8 x tokens");
    RuntimeCheck(num_tokens * kTopK / kTokenTile + 33 <= pf::DEP_MAX, "pf_prep: too many tokens ", num_tokens);
    const DLDevice dev = device.unwrap();
    check_current_device(dev);
    const int tk = static_cast<int>(num_tokens * kTopK);
    const int t = static_cast<int>(num_tokens);
    // The first launch may follow work on another stream (a captured cross-stream join): no PDL here.
    LaunchKernel((tk + 1023) / 1024, 1024, dev)(
        pf::pf_route,
        static_cast<const int*>(ids.data_ptr()),
        tk,
        static_cast<const int*>(ls.data_ptr()),
        static_cast<int*>(meta.data_ptr()),
        static_cast<int*>(dep.data_ptr()),
        kTokenTile,
        1);
    LaunchKernel((t + 7) / 8, 256, dev)
        .enable_pdl(pdl)(
            pf::pf_gather,
            static_cast<const __nv_bfloat16*>(x.data_ptr()),
            static_cast<const int*>(ids.data_ptr()),
            static_cast<const int*>(ls.data_ptr()),
            static_cast<const float*>(prew.data_ptr()),
            static_cast<int*>(meta.data_ptr()),
            static_cast<int*>(pos.data_ptr()),
            static_cast<float*>(sq.data_ptr()),
            static_cast<__nv_bfloat16*>(xg.data_ptr()),
            t);
  }

  // One GEMM. gemm 1: w uint8 [32, 32, 64, 2, 4608], src = xg, out = inter (silu(gate) * up rows);
  // gemm 2: w uint8 [32, 16, 64, 2, 4608], src = inter, out = z (written into xg), pw1 / sq used.
  // gs fp32 [32] = global scale * 2^20; pw1 fp32 [4096] = effective post-expert norm weight.
  static void gemm(
      int64_t which,
      const tvm::ffi::TensorView w,
      const tvm::ffi::TensorView gs,
      const tvm::ffi::TensorView meta,
      const tvm::ffi::TensorView src,
      const tvm::ffi::TensorView out,
      const tvm::ffi::TensorView pw1,
      const tvm::ffi::TensorView sq,
      bool pdl) {
    using namespace host;
    RuntimeCheck(which == 1 || which == 2, "pf_gemm: gemm 1 or 2, got ", which);
    const int xb = which == 1 ? 32 : 16;
    auto P = SymbolicSize{"num_positions"};
    auto device = SymbolicDevice{};
    TensorMatcher({pf::NE, xb, kStages, 2, pf::SLAB}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(w);
    TensorMatcher({pf::NE}).with_dtype<float>().with_device<kDLCUDA>(device).verify(gs);
    TensorMatcher({pf::M_SIZE}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(meta);
    TensorMatcher({P, pf::D}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(src);
    TensorMatcher({P, pf::D}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);
    TensorMatcher({pf::D}).with_dtype<float>().with_device<kDLCUDA>(device).verify(pw1);
    TensorMatcher({P}).with_dtype<float>().with_device<kDLCUDA>(device).verify(sq);
    const DLDevice dev = device.unwrap();
    check_current_device(dev);
    static bool ready[kMaxDevices] = {};
    setup_once(kGemm, dev, ready);
    pf::GP p;
    p.w = static_cast<const uint8_t*>(w.data_ptr());
    p.gs = static_cast<const float*>(gs.data_ptr());
    p.meta = static_cast<int*>(meta.data_ptr());
    p.out = static_cast<__nv_bfloat16*>(out.data_ptr());
    p.pw1 = which == 2 ? static_cast<const float*>(pw1.data_ptr()) : nullptr;
    p.sq = which == 2 ? static_cast<float*>(sq.data_ptr()) : nullptr;
    p.XB = xb;
    p.gemm = static_cast<int>(which);
    const CUtensorMap m32 = token_map(src, 32), m64 = token_map(src, 64), m128 = token_map(src, 128);
    LaunchKernel(runtime::get_sm_count(dev.device_id), Cfg::THREADS, dev, Cfg::SMEM)
        .enable_pdl(pdl)(kGemm, p, m32, m64, m128, m128);
  }

  // Both GEMMs in one persistent launch: xg -> inter (gemm 1), inter -> z written into xg (gemm 2).
  static void gemm12(
      const tvm::ffi::TensorView w1,
      const tvm::ffi::TensorView gs1,
      const tvm::ffi::TensorView w2,
      const tvm::ffi::TensorView gs2,
      const tvm::ffi::TensorView meta,
      const tvm::ffi::TensorView xg,
      const tvm::ffi::TensorView inter,
      const tvm::ffi::TensorView pw1,
      const tvm::ffi::TensorView sq,
      const tvm::ffi::TensorView dep,
      bool pdl) {
    using namespace host;
    auto P = SymbolicSize{"num_positions"};
    auto device = SymbolicDevice{};
    TensorMatcher({pf::NE, 32, kStages, 2, pf::SLAB}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(w1);
    TensorMatcher({pf::NE}).with_dtype<float>().with_device<kDLCUDA>(device).verify(gs1);
    TensorMatcher({pf::NE, 16, kStages, 2, pf::SLAB}).with_dtype<uint8_t>().with_device<kDLCUDA>(device).verify(w2);
    TensorMatcher({pf::NE}).with_dtype<float>().with_device<kDLCUDA>(device).verify(gs2);
    TensorMatcher({pf::M_SIZE}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(meta);
    TensorMatcher({P, pf::D}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(xg);
    TensorMatcher({P, pf::D}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(inter);
    TensorMatcher({pf::D}).with_dtype<float>().with_device<kDLCUDA>(device).verify(pw1);
    TensorMatcher({P}).with_dtype<float>().with_device<kDLCUDA>(device).verify(sq);
    TensorMatcher({pf::DEP_MAX}).with_dtype<int32_t>().with_device<kDLCUDA>(device).verify(dep);
    const DLDevice dev = device.unwrap();
    check_current_device(dev);
    static bool ready[kMaxDevices] = {};
    setup_once(kGemm12, dev, ready);
    pf::GP12 p;
    p.g1.w = static_cast<const uint8_t*>(w1.data_ptr());
    p.g1.gs = static_cast<const float*>(gs1.data_ptr());
    p.g1.meta = static_cast<int*>(meta.data_ptr());
    p.g1.out = static_cast<__nv_bfloat16*>(inter.data_ptr());
    p.g1.pw1 = nullptr;
    p.g1.sq = nullptr;
    p.g1.XB = 32;
    p.g1.gemm = 1;
    p.g2.w = static_cast<const uint8_t*>(w2.data_ptr());
    p.g2.gs = static_cast<const float*>(gs2.data_ptr());
    p.g2.meta = static_cast<int*>(meta.data_ptr());
    p.g2.out = static_cast<__nv_bfloat16*>(xg.data_ptr());
    p.g2.pw1 = static_cast<const float*>(pw1.data_ptr());
    p.g2.sq = static_cast<float*>(sq.data_ptr());
    p.g2.XB = 16;
    p.g2.gemm = 2;
    p.dep = static_cast<int*>(dep.data_ptr());
    const CUtensorMap x32 = token_map(xg, 32), x64 = token_map(xg, 64), x128 = token_map(xg, 128);
    const CUtensorMap i32 = token_map(inter, 32), i64 = token_map(inter, 64), i128 = token_map(inter, 128);
    LaunchKernel(runtime::get_sm_count(dev.device_id), Cfg::THREADS, dev, Cfg::SMEM)
        .enable_pdl(pdl)(kGemm12, p, x32, x64, x128, i32, i64, i128);
  }

  // Per token: sum over its local routes of tw * z * rsqrt(mean z^2 + 1e-8). pos int32 [T, 8], tw fp32 [T, 8],
  // sq fp32 [P], z bf16 [P, 4096] -> out bf16 [T, 4096].
  static void combine(
      const tvm::ffi::TensorView pos,
      const tvm::ffi::TensorView tw,
      const tvm::ffi::TensorView sq,
      const tvm::ffi::TensorView z,
      const tvm::ffi::TensorView out,
      bool pdl) {
    using namespace host;
    auto T = SymbolicSize{"num_tokens"};
    auto P = SymbolicSize{"num_positions"};
    auto device = SymbolicDevice{};
    TensorMatcher({T, kTopK}).with_dtype<int32_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(pos);
    TensorMatcher({T, kTopK}).with_dtype<float>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(tw);
    TensorMatcher({P}).with_dtype<float>().with_device<kDLCUDA>(device).verify(sq);
    TensorMatcher({P, pf::D}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(z);
    TensorMatcher({T, pf::D}).with_dtype<bf16_t>().with_device<kDLCUDA>(device).ensure_alignment(16).verify(out);
    const int64_t num_tokens = T.unwrap();
    RuntimeCheck(num_tokens > 0, "pf_combine: no tokens");
    const DLDevice dev = device.unwrap();
    check_current_device(dev);
    LaunchKernel(static_cast<uint32_t>(num_tokens), 256, dev)
        .enable_pdl(pdl)(
            pf::pf_final,
            static_cast<const int*>(pos.data_ptr()),
            static_cast<const float*>(tw.data_ptr()),
            static_cast<const float*>(sq.data_ptr()),
            static_cast<const __nv_bfloat16*>(z.data_ptr()),
            static_cast<__nv_bfloat16*>(out.data_ptr()));
  }

  // Bytes of dynamic shared memory the GEMM kernels launch with (218,336 for this configuration).
  static int64_t smem_bytes() {
    return Cfg::SMEM;
  }

 private:
  static constexpr GemmFn kGemm = pf::pf_gemm<2, 128, 0, 1, false>;
  static constexpr Gemm12Fn kGemm12 = pf::pf_gemm12<2, 128, 1>;

  // cudaFuncSetAttribute and the launches act on the calling thread's current device.
  static void check_current_device(DLDevice dev) {
    int current = -1;
    host::RuntimeDeviceCheck(cudaGetDevice(&current));
    host::RuntimeCheck(
        current == dev.device_id, "pf: tensors on cuda:", dev.device_id, " but the current device is ", current);
  }

  // Once per kernel and device: the consumers' setmaxnreg.inc must fit in the registers the CTA is launched with
  // (else it stalls forever), and the GEMMs need more than 48 KB of dynamic shared memory.
  template <typename KF>
  static void setup_once(KF kern, DLDevice dev, bool (&ready)[kMaxDevices]) {
    host::RuntimeCheck(dev.device_id >= 0 && dev.device_id < kMaxDevices, "pf: device id ", dev.device_id);
    if (ready[dev.device_id]) return;
    cudaFuncAttributes fa;
    host::RuntimeDeviceCheck(cudaFuncGetAttributes(&fa, kern));
    const int need = 2 * 128 * Cfg::REGS + 128 * Cfg::PREGS;
    host::RuntimeCheck(
        fa.numRegs * Cfg::THREADS >= need,
        "pf: setmaxnreg budget ",
        need,
        " exceeds launch registers ",
        fa.numRegs,
        " x ",
        Cfg::THREADS);
    host::RuntimeDeviceCheck(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, Cfg::SMEM));
    ready[dev.device_id] = true;
  }

  static auto encode_tiled() -> PFN_cuTensorMapEncodeTiled_v12000 {
    static const auto fn = [] {
      void* sym = nullptr;
      cudaDriverEntryPointQueryResult status;
      host::RuntimeDeviceCheck(
          cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &sym, 12000, cudaEnableDefault, &status));
      host::RuntimeCheck(status == cudaDriverEntryPointSuccess && sym != nullptr, "pf: cuTensorMapEncodeTiled");
      return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(sym);
    }();
    return fn;
  }

  // [rows x 64] bf16 boxes of a [P, 4096] token matrix, 128-byte swizzle (the GEMMs' B operand).
  static CUtensorMap token_map(const tvm::ffi::TensorView& src, int rows) {
    CUtensorMap m;
    const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(pf::D), static_cast<cuuint64_t>(src.size(0))};
    const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(pf::D) * 2};
    const cuuint32_t box[2] = {64u, static_cast<cuuint32_t>(rows)};
    const cuuint32_t estr[2] = {1u, 1u};
    const CUresult cr = encode_tiled()(
        &m,
        CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        2,
        src.data_ptr(),
        gdim,
        gstr,
        box,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        CU_TENSOR_MAP_SWIZZLE_128B,
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    host::RuntimeCheck(cr == CUDA_SUCCESS, "pf: tensor map ", static_cast<int>(cr));
    return m;
  }
};

}  // namespace sglang
