#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>
#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/type.cuh>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/optional.h>
#include "attn_fused_mainloop.cuh"
#include "attn_fused_verify_cta.cuh"
namespace sglang {
struct MuseSparkAttnFused {
 using TensorView = tvm::ffi::TensorView;
 using Mode = muse_attn_fused::decode::Mode;
 static constexpr int kQueryLen = muse_attn_fused::kQueryLen;
 static constexpr int kRowsPerRequest = muse_attn_fused::kRowsPerRequest;
 static constexpr int64_t kQkvWidth =
   (2 * muse_attn_fused::kNumQHeads + 2 * muse_attn_fused::kNumKvHeads) * muse_attn_fused::kHeadDim;
 static constexpr int64_t kOutWidth = muse_attn_fused::kNumQHeads * muse_attn_fused::kHeadDim;
 static constexpr int64_t kMaxSplits = 1024;
 static constexpr int64_t kMaxVerifyBatch = MUSE_ATTN_MAX_BATCH;
 static constexpr int kMergeSlotsPerThread = 8;
 template <Mode MODE>
 using DecodeLaunch = muse_attn_fused::decode::SplitKvLaunch<kQueryLen, MODE>;
 static void set_verify_limits(DLDevice device) {
  using namespace muse_attn_fused::verify;
  host::runtime::init_per_device<MuseSparkAttnFused>(
    device, [] { host::runtime::set_smem_carveout(qk_norm_append_kv, cudaSharedmemCarveoutMaxShared); });
  host::runtime::set_max_dynamic_smem_per_device<attn_verify_warp_specialized>(device, kSmemBytes);
 }
 template <Mode MODE>
 static void launch_decode(const muse_attn_fused::decode::Params& p, DLDevice device) {
  using Launch = DecodeLaunch<MODE>;
  host::runtime::set_max_dynamic_smem_per_device<muse_attn_fused::decode::attn_decode_split_kv<kQueryLen, MODE>>(
    device, Launch::kSmemBytes);
  host::LaunchKernel(dim3(p.n_splits, p.batch, Launch::kGridZ), Launch::kThreads, device, Launch::kSmemBytes)(
    muse_attn_fused::decode::attn_decode_split_kv<kQueryLen, MODE>, p);
 }
 static void check_common(
   TensorView qkv,
   TensorView cache_seqlens,
   TensorView cache_loc,
   TensorView k_cache,
   TensorView v_cache,
   TensorView page_table,
   TensorView out,
   int64_t batch) {
  using host::is_type;
  CHECK_HOST(is_type<bf16_t>(qkv.dtype()) && is_type<bf16_t>(out.dtype())) << "qkv and output must be bf16";
  CHECK_HOST(is_type<int32_t>(cache_seqlens.dtype()) && is_type<int32_t>(page_table.dtype()))
    << "sequence lengths and page table must be int32";
  CHECK_HOST(is_type<int64_t>(cache_loc.dtype())) << "cache locations must be int64";
  CHECK_HOST(qkv.size(0) == batch * kQueryLen && qkv.size(1) >= kQkvWidth) << "qkv shape does not fit the kernel";
  CHECK_HOST(out.size(0) == batch * kQueryLen && out.size(1) == kOutWidth) << "output shape does not fit the kernel";
  CHECK_HOST(qkv.stride(1) == 1 && out.stride(1) == 1 && out.stride(0) == kOutWidth) << "rows must be contiguous";
  CHECK_HOST(k_cache.stride(0) == muse_attn_fused::kRowBytes && v_cache.stride(0) == muse_attn_fused::kRowBytes)
    << "KV rows must be 128 B apart";
  CHECK_HOST(page_table.stride(1) == 1) << "page table rows must be contiguous";
 }
 static muse_attn_fused::verify::VerifyParams base_verify_params(
   TensorView qkv,
   TensorView cache_seqlens,
   TensorView cache_loc,
   TensorView k_cache,
   TensorView v_cache,
   TensorView page_table,
   TensorView out,
   TensorView o_part,
   TensorView l_part,
   int64_t batch,
   double eps,
   double scale_log2) {
  muse_attn_fused::verify::VerifyParams args{};
  args.qkv = static_cast<const __nv_bfloat16*>(qkv.data_ptr());
  args.cache_seqlens = static_cast<const int*>(cache_seqlens.data_ptr());
  args.page_table = static_cast<const int*>(page_table.data_ptr());
  args.cache_loc = static_cast<const int64_t*>(cache_loc.data_ptr());
  args.k_cache = static_cast<uint8_t*>(k_cache.data_ptr());
  args.v_cache = static_cast<uint8_t*>(v_cache.data_ptr());
  args.o_part = static_cast<float*>(o_part.data_ptr());
  args.l_part = static_cast<float*>(l_part.data_ptr());
  args.out = static_cast<__nv_bfloat16*>(out.data_ptr());
  args.qkv_stride = static_cast<int>(qkv.stride(0));
  args.page_stride = static_cast<int>(page_table.stride(0));
  args.q_len = kQueryLen;
  args.eps = static_cast<float>(eps);
  args.scale_log2 = static_cast<float>(scale_log2);
  args.p_scale = muse_attn_fused::kPScale;
  args.batch = static_cast<int>(batch);
  return args;
 }
 static void run_decode(
   TensorView qkv,
   TensorView positions,
   tvm::ffi::Optional<TensorView> cos_sin,
   TensorView cache_seqlens,
   TensorView cache_loc,
   TensorView k_cache,
   TensorView v_cache,
   TensorView page_table,
   TensorView out,
   TensorView o_part,
   TensorView l_part,
   int64_t batch,
   int64_t window,
   int64_t n_splits,
   int64_t path,
   int64_t balanced,
   double eps,
   double scale_log2) {
  using namespace muse_attn_fused::decode;
  check_common(qkv, cache_seqlens, cache_loc, k_cache, v_cache, page_table, out, batch);
  CHECK_HOST(n_splits >= 1 && n_splits <= kMaxSplits) << "split count is outside the kernel range";
  CHECK_HOST(l_part.size(0) >= (n_splits * batch + batch) * kRowsPerRequest) << "attention scratch is too small";
  auto args = base_verify_params(
    qkv, cache_seqlens, cache_loc, k_cache, v_cache, page_table, out, o_part, l_part, batch, eps, scale_log2);
  args.slot_stride = args.batch * kRowsPerRequest;
  args.n_splits = static_cast<int>(n_splits);
  args.window = static_cast<int>(window);
  args.balanced = static_cast<int>(balanced);
  args.tail = static_cast<Mode>(path) == Mode::kTail ? 1 : 0;
  Params p{
    args.qkv,
    args.page_table,
    args.k_cache,
    args.v_cache,
    args.batch,
    args.page_stride,
    args.window,
    args.n_splits,
    args.qkv_stride,
    args.scale_log2,
    args.cache_seqlens,
    static_cast<const int64_t*>(positions.data_ptr()),
    cos_sin.has_value() ? static_cast<const float*>(cos_sin.value().data_ptr()) : nullptr,
    args.cache_loc,
    args.eps,
    args.out,
    args.o_part,
    args.l_part,
    args.balanced,
  };
  const auto device = qkv.device();
  switch (static_cast<Mode>(path)) {
   case Mode::kSplitKv:
    launch_decode<Mode::kSplitKv>(p, device);
    break;
   case Mode::kPipeline:
    launch_decode<Mode::kPipeline>(p, device);
    break;
   case Mode::kTail:
    launch_decode<Mode::kTail>(p, device);
    break;
   default:
    CHECK_HOST(false) << "unknown decode path";
  }
  launch_merge(args, merge_groups(p.n_splits), device);
 }
 static int merge_groups(int slots) {
  int groups = 2;
  while (groups < 2 * muse_attn_fused::verify::kMergeWarps && groups * kMergeSlotsPerThread < slots) {
   groups *= 2;
  }
  return groups;
 }
 static void launch_merge(const muse_attn_fused::verify::VerifyParams& args, int groups, DLDevice device) {
  using namespace muse_attn_fused::verify;
  const auto launch = [&](auto kernel, int g) {
   host::LaunchKernel(args.batch * kQueryLen * g, kMergeThreads, device).enable_pdl()(kernel, args);
  };
  switch (groups) {
   case 2:
    return launch(merge_states<2>, 2);
   case 4:
    return launch(merge_states<4>, 4);
   case 8:
    return launch(merge_states<8>, 8);
   default:
    return launch(merge_states<16>, 16);
  }
 }
 static void run_verify(
   TensorView qkv,
   TensorView cache_seqlens,
   TensorView cache_loc,
   TensorView k_cache,
   TensorView v_cache,
   TensorView page_table,
   TensorView out,
   TensorView q_scratch,
   TensorView o_part,
   TensorView l_part,
   int64_t batch,
   int64_t ctas,
   int64_t seg_cost,
   double eps,
   double scale_log2) {
  using namespace host;
  using namespace muse_attn_fused::verify;
  check_common(qkv, cache_seqlens, cache_loc, k_cache, v_cache, page_table, out, batch);
  CHECK_HOST(batch >= 1 && batch <= kMaxVerifyBatch) << "batch is outside the kernel range";
  CHECK_HOST(l_part.size(0) >= (ctas + batch) * kRowsPerRequest) << "attention scratch is too small";
  set_verify_limits(qkv.device());
  auto args = base_verify_params(
    qkv, cache_seqlens, cache_loc, k_cache, v_cache, page_table, out, o_part, l_part, batch, eps, scale_log2);
  args.q_scratch = static_cast<uint8_t*>(q_scratch.data_ptr());
  args.ctas = static_cast<int>(ctas);
  args.seg_cost = static_cast<int>(seg_cost);
  args.slot_stride = kRowsPerRequest;
  const auto device = qkv.device();
  LaunchKernel(static_cast<int>(batch * kQueryLen), kAppendThreads, device)(qk_norm_append_kv, args);
  LaunchKernel(static_cast<int>(ctas), kThreads, device, kSmemBytes).enable_pdl()(attn_verify_warp_specialized, args);
  launch_merge(args, 2, device);
 }
};
}
