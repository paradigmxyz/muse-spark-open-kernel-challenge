// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Patrick Steele <p@psteele.net>, <patrick@hyperprior.net>
// Licensed under the Apache License, Version 2.0 (http://www.apache.org/licenses/LICENSE-2.0).

// SM90 building blocks of the NVFP4 MoE engine in nvfp4_swizzled.cuh: shared-memory addresses, mbarrier waits, TMA
// bulk and tensor-map copies, programmatic-dependent-launch waits, and the Marlin epilogue's rounding (round_scaled) so
// the engine keeps the Marlin path's BF16 operands and roundings. Included only by nvfp4_swizzled.cuh (SM90 only).

#pragma once
#include <sgl_kernel/tensor.h>
#include <sgl_kernel/utils.h>

#include <sgl_kernel/runtime.cuh>
#include <sgl_kernel/utils.cuh>

#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>
namespace sglang::nvfp4_common {
using bf16 = nv_bfloat16;
template <int Value>
using Constant = std::integral_constant<int, Value>;

template <class Element>
SGL_DEVICE uint32_t shared_address(Element* pointer) {
	return uint32_t(__cvta_generic_to_shared(pointer));
}
SGL_DEVICE uint32_t shared_address(uint32_t address) {
	return address;
}

template <class Barrier>
SGL_DEVICE void initialize_barrier(Barrier barrier, int arrivals = 1) {
	uint32_t address = shared_address(barrier);
	asm volatile("mbarrier.init.shared::cta.b64 [%0],%1;" ::"r"(address), "r"(arrivals) : "memory");
}

template <class Barrier>
SGL_DEVICE void expect_bytes(Barrier barrier, int bytes) {
	uint32_t address = shared_address(barrier);
	asm volatile(
			"mbarrier.arrive.expect_tx.shared::cta.b64 "
			"_,[%0],%1;"
			:
			: "r"(address), "r"(bytes)
			: "memory");
}

template <class Barrier>
SGL_DEVICE void wait_barrier(Barrier barrier, uint32_t phase) {
	uint32_t ready;
	do {
		asm volatile(
				"{.reg .pred complete;"
				"mbarrier.try_wait.parity.shared::cta.b64 complete,[%1],%2;"
				"selp.u32 %0,1,0,complete;}"
				: "=r"(ready)
				: "r"(shared_address(barrier)), "r"(phase)
				: "memory");
	} while (!ready);
}

template <class Destination, class Barrier>
SGL_DEVICE void copy_bulk(Destination destination, const void* source, int bytes, Barrier barrier) {
	uint32_t address = shared_address(destination), arrival = shared_address(barrier);
	asm volatile(
			"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
			"[%0],[%1],%2,[%3];"
			:
			: "r"(address), "l"(source), "r"(bytes), "r"(arrival)
			: "memory");
}

SGL_DEVICE void copy_rows(uint32_t dst, const CUtensorMap* map, int x, int y, uint32_t barrier) {
	asm volatile(
			"cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes "
			"[%0],[%1,{%2,%3}],[%4];"
			:
			: "r"(dst), "l"(map), "r"(x), "r"(y), "r"(barrier)
			: "memory");
}

SGL_DEVICE void wait_predecessor() {
	asm volatile("griddepcontrol.wait;" ::: "memory");
}

SGL_DEVICE void launch_dependents() {
	asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// Marlin's epilogue: BF16(acc), then a BF16 multiply by the global scale; the power-of-two `restore` is exact.
SGL_DEVICE bf16 round_scaled(float accumulator, bf16 scale, float restore) {
	return __hmul(__float2bfloat16_rn(accumulator * restore), scale);
}

template <class ScaleWord>
SGL_DEVICE float restore_exponent(const ScaleWord* scale_words, int expert, int N, int K) {
	const auto* scales = reinterpret_cast<const unsigned short*>(scale_words);
	int shift = scales[size_t(expert) * (N / 64) * (K / 64) * 128] & 15;
	return ldexpf(1.0f, -shift);
}

template <int N, int CHAINS>
struct Mma;
#include "nvfp4_mma_bindings.cuh"
using TensorView = tvm::ffi::TensorView;
using host::LaunchKernel;
using host::RuntimeCheck;
using host::RuntimeDeviceCheck;

struct TensorPointer {
	void* pointer;
	template <class Element>
	operator Element*() const {
		return static_cast<Element*>(pointer);
	}
};
inline TensorPointer data(TensorView tensor) {
	return {tensor.data_ptr()};
}

template <int... Choices, class Function>
void dispatch_value(int64_t value, Function function) {
	bool found = ((value == Choices && (function(Constant<Choices>{}), true)) || ...);
	RuntimeCheck(found, "Unsupported NVFP4 specialization: ", value);
}

struct PdlLaunch : LaunchKernel {
	PdlLaunch(dim3 grid, dim3 block, DLDevice device, size_t shared_bytes = 0)
			: LaunchKernel(grid, block, device, shared_bytes) {
		enable_pdl(true);
	}
};

inline int sm_count(DLDevice device) {
	return host::runtime::get_sm_count(device.device_id);
}

template <class Kernel>
int occupancy(Kernel kernel, int threads, int bytes) {
	int blocks = 0;
	auto attribute = cudaFuncAttributeMaxDynamicSharedMemorySize;
	RuntimeDeviceCheck(cudaFuncSetAttribute(kernel, attribute, bytes));
	auto status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, threads, bytes);
	RuntimeDeviceCheck(status);
	return blocks;
}

inline CUtensorMap make_tensor_map(const void* base, int rows, int cols, int box, bool l2_256) {
	static auto encode = [] {
		void* symbol = nullptr;
		cudaDriverEntryPointQueryResult status;
		auto name = "cuTensorMapEncodeTiled";
		auto query = cudaGetDriverEntryPointByVersion(name, &symbol, 12000, cudaEnableDefault, &status);
		RuntimeDeviceCheck(query);
		RuntimeCheck(status == cudaDriverEntryPointSuccess && symbol, "TMA driver entry missing");
		return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(symbol);
	}();
	CUtensorMap map;
	uint64_t sizes[2] = {uint64_t(cols), uint64_t(rows)}, strides[1] = {uint64_t(cols) * 2};
	uint32_t box_size[2] = {64, uint32_t(box)}, element_strides[2] = {1, 1};
	auto attempt = [&](CUtensorMapL2promotion promotion) {
		return encode(
				&map,
				CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
				2,
				const_cast<void*>(base),
				sizes,
				strides,
				box_size,
				element_strides,
				CU_TENSOR_MAP_INTERLEAVE_NONE,
				CU_TENSOR_MAP_SWIZZLE_128B,
				promotion,
				CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
	};
	auto fallback = CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
	auto result = attempt(l2_256 ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : fallback);
	if (l2_256 && result == CUDA_ERROR_INVALID_VALUE) result = attempt(fallback);
	RuntimeCheck(result == CUDA_SUCCESS, "TMA map encoding failed");
	return map;
}
}  // namespace sglang::nvfp4_common
