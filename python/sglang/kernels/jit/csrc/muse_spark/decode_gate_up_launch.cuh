#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.cuh>
#include <cuda.h>
#include <cstring>
#include <limits>

namespace sglang {
struct MuseDecodeGateUp {
  using Tensor = tvm::ffi::TensorView;
  struct Maps { CUtensorMap weight, scale; };

  template <bool Prompt>
  static bool bank_map(Tensor bank, uint64_t inner, bool weight, CUtensorMap* out) {
    const cuuint64_t x = weight ? inner / 8 : inner / 16;
    const cuuint64_t dims[] = {16, x, 2, uint64_t(bank.size(0)) * bank.size(1)};
    const cuuint64_t stride[] = {weight ? 64u : 16u, (weight ? 64u : 16u) * x, (weight ? 128u : 32u) * x};
    const cuuint32_t box[] = {16, weight ? 16u : 8u, 2, Prompt ? 4u : 8u}, step[] = {1, 1, 1, 1};
    return cuTensorMapEncodeTiled(out, weight ? CU_TENSOR_MAP_DATA_TYPE_UINT32 : CU_TENSOR_MAP_DATA_TYPE_UINT8,
        4, bank.data_ptr(), dims, stride, box, step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
  }

  static void check_storage(Tensor storage) {
    host::TensorMatcher({int64_t(sizeof(Maps))}).with_dtype<uint8_t>().with_device<kDLCPU>().verify(storage);
  }

  template <bool Prompt>
  static bool prepare(Tensor bank, Tensor scales, Tensor storage) {
    check_storage(storage);
    if (!bank.IsContiguous() || !scales.IsContiguous() || bank.ndim() != 3 || scales.ndim() != 3
        || bank.device().device_type != kDLCUDA || scales.device().device_type != kDLCUDA
        || scales.device().device_id != bank.device().device_id || bank.size(0) != scales.size(0)
        || bank.size(1) != scales.size(1) || bank.size(2) != 2 * scales.size(2)
        || bank.dtype().code != kDLInt || bank.dtype().bits != 32 || scales.dtype().code != kDLUInt || scales.dtype().bits != 8
        || scales.size(2) % 256 || scales.size(2) < 256 || bank.size(0) <= 0 || bank.size(1) <= 0
        || bank.size(0) > INT32_MAX / bank.size(1)) return false;
    Maps maps{};
    const auto inner = scales.size(2) / 2;
    if (!bank_map<Prompt>(bank, inner, true, &maps.weight) || !bank_map<Prompt>(scales, inner, false, &maps.scale)) return false;
    std::memcpy(storage.data_ptr(), &maps, sizeof(maps));
    return true;
  }

  static bool configure(int64_t function, int64_t shared) {
    return function && shared > 0 && shared < INT32_MAX && cuFuncSetAttribute(reinterpret_cast<CUfunction>(function),
        CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, static_cast<int>(shared)) == CUDA_SUCCESS;
  }

  template <bool Prompt>
  static bool run(Tensor input, Tensor output, Tensor ids, Tensor offsets, Tensor scales, Tensor storage,
                  int64_t function, int64_t shared, int64_t tile, int64_t sms) {
    using namespace host;
    check_storage(storage);
    auto rows = SymbolicSize{"rows"}, k = SymbolicSize{"K"}, i = SymbolicSize{"intermediate"}, e = SymbolicSize{"experts"};
    auto dev = SymbolicDevice{};
    dev.set_options<kDLCUDA>();
    TensorMatcher({rows, k}).with_dtype<bf16_t>().with_device(dev).verify(input);
    TensorMatcher({rows, i}).with_dtype<bf16_t>().with_device(dev).verify(output);
    TensorMatcher({rows}).with_dtype<int32_t>().with_device(dev).verify(ids);
    TensorMatcher({e}).with_dtype<bf16_t>().with_device(dev).verify(scales);
    TensorMatcher({e.unwrap() + 1}).with_dtype<int32_t>().with_device(dev).verify(offsets);
    if (i.unwrap() < 128 || i.unwrap() % 128 || k.unwrap() % 128 || rows.unwrap() <= 0
        || rows.unwrap() > INT32_MAX / (i.unwrap() / 128)
        || tile <= 0 || tile > 256 || sms <= 0 || sms > INT32_MAX) return false;

    CUtensorMap a{};
    const cuuint64_t dims[] = {uint64_t(k.unwrap()), uint64_t(rows.unwrap())}, stride[] = {2 * dims[0]};
    const cuuint32_t box[] = {64, uint32_t(tile)}, step[] = {1, 1};
    if (cuTensorMapEncodeTiled(&a, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, input.data_ptr(), dims, stride, box, step,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return false;
    Maps maps{};
    std::memcpy(&maps, storage.data_ptr(), sizeof(maps));
    void* c = output.data_ptr(), *factor = scales.data_ptr(), *experts = ids.data_ptr(), *layout = offsets.data_ptr();
    void* none = nullptr;
    uint32_t m = rows.unwrap(), key_shift = 0;
    // _plan_grouped_decode packs (local_expert + 1) above ceil(log2(slots)) bits.
    for (uint32_t bits = m - 1; bits; bits >>= 1) ++key_shift;
    bool int64_layout = false;
    void* args[] = {&a, &maps.weight, &c, &none, &maps.scale, &none, &none, &factor, &none,
                    &experts, &none, &layout, &none, &none, &m, &key_shift, &int64_layout};
    auto stream = static_cast<CUstream>(::TVMFFIEnvGetStream(kDLCUDA, dev.unwrap().device_id));
    const auto status = cuLaunchKernel(reinterpret_cast<CUfunction>(function), sms, 1, 1, Prompt ? 384 : 640, 1, 1, shared, stream, args, nullptr);
    RuntimeCheck(status == CUDA_SUCCESS, "grouped gate/up launch failed: ", static_cast<int>(status));
    return true;
  }
};
}  // namespace sglang
