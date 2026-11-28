// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <sgl_kernel/utils.h>
#include <sgl_kernel/utils.cuh>
#include <tvm/ffi/container/tensor.h>
#include <cstdint>
namespace sglang {
constexpr int kSpAgMaxWorld = 8;
struct SpAgSignalPads {
	uint32_t* ptr[kSpAgMaxWorld];
};
__global__ void sp_ag_barrier_kernel(const SpAgSignalPads pads, int channel, int rank, int world) {
	const int peer = threadIdx.x;
	if (peer >= world || peer == rank) return;
	__threadfence_system();
	uint32_t* put = pads.ptr[peer] + channel * world + rank;
	while (atomicCAS_system(put, 0u, 1u) != 0u) {}
	uint32_t* wait = pads.ptr[rank] + channel * world + peer;
	while (atomicCAS_system(wait, 1u, 0u) != 1u) {}
	__threadfence_system();
}
struct SpAgGroup {
	int device = -1, rank = 0, world = 0;
	cudaStream_t copy = nullptr;
	void* buffers[kSpAgMaxWorld] = {};
	SpAgSignalPads pads{};
	cudaEvent_t events[3] = {};
};
inline SpAgGroup& sp_ag_group() {
	static SpAgGroup group;
	return group;
}
inline cudaStream_t sp_ag_main_stream(const SpAgGroup& g) { return static_cast<cudaStream_t>(::TVMFFIEnvGetStream(kDLCUDA, g.device)); }
inline void sp_ag_copies(SpAgGroup& g, void** dsts, const void** srcs, int n, size_t bytes, bool batch) {
#if CUDA_VERSION >= 13000
	if (batch) {
		size_t sizes[kSpAgMaxWorld], attrs_idx = 0;
		for (int i = 0; i < n; ++i) sizes[i] = bytes;
		cudaMemcpyAttributes attrs{};
		attrs.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
		host::RuntimeDeviceCheck(cudaMemcpyBatchAsync(reinterpret_cast<const void* const*>(dsts), srcs, sizes, n, &attrs, &attrs_idx, 1, g.copy));
		return;
	}
#endif
	for (int i = 0; i < n; ++i) host::RuntimeDeviceCheck(cudaMemcpyAsync(dsts[i], srcs[i], bytes, cudaMemcpyDeviceToDevice, g.copy));
}
inline void sp_ag_setup(tvm::ffi::TensorView buffers, tvm::ffi::TensorView pads, int64_t copy_stream, int64_t rank, int64_t world) {
	auto& g = sp_ag_group();
	host::RuntimeDeviceCheck(cudaGetDevice(&g.device));
	g.rank = static_cast<int>(rank);
	g.world = static_cast<int>(world);
	g.copy = reinterpret_cast<cudaStream_t>(copy_stream);
	const auto* buf = static_cast<const int64_t*>(buffers.data_ptr());
	const auto* pad = static_cast<const int64_t*>(pads.data_ptr());
	for (int r = 0; r < g.world; ++r) {
		g.buffers[r] = reinterpret_cast<void*>(buf[r]);
		g.pads.ptr[r] = reinterpret_cast<uint32_t*>(pad[r]);
	}
	for (auto& ev : g.events)
		if (ev == nullptr) host::RuntimeDeviceCheck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
}
inline void sp_ag_issue(tvm::ffi::TensorView x, tvm::ffi::TensorView out) {
	auto& g = sp_ag_group();
	const size_t bytes = static_cast<size_t>(x.numel()) * x.dtype().bits / 8;
	const auto main = sp_ag_main_stream(g);
	auto* dst = static_cast<char*>(out.data_ptr());
	const int r = g.rank, w = g.world, half = w / 2;
	cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
	host::RuntimeDeviceCheck(cudaStreamIsCapturing(main, &capture));
	const bool batch = capture == cudaStreamCaptureStatusNone;
	host::RuntimeDeviceCheck(cudaEventRecord(g.events[0], main));
	host::RuntimeDeviceCheck(cudaStreamWaitEvent(g.copy, g.events[0], 0));
	sp_ag_barrier_kernel<<<1, 32, 0, g.copy>>>(g.pads, 0, r, w);
	void* dsts[kSpAgMaxWorld] = {g.buffers[r], dst + r * bytes};
	const void* srcs[kSpAgMaxWorld] = {x.data_ptr(), x.data_ptr()};
	sp_ag_copies(g, dsts, srcs, 2, bytes, batch);
	sp_ag_barrier_kernel<<<1, 32, 0, g.copy>>>(g.pads, 1, r, w);
	host::RuntimeDeviceCheck();
	const int base = r / half * half;
	for (int part = 0; part < 2; ++part) {
		const int lo = part == 0 ? base : (base + half) % w;
		int n = 0;
		for (int i = 1; i <= half; ++i) {
			const int peer = lo + (r + i) % half;
			if (peer == r) continue;
			dsts[n] = dst + peer * bytes;
			srcs[n++] = g.buffers[peer];
		}
		if (n > 0) sp_ag_copies(g, dsts, srcs, n, bytes, batch);
		host::RuntimeDeviceCheck(cudaEventRecord(g.events[1 + part], g.copy));
	}
	host::RuntimeDeviceCheck(cudaStreamWaitEvent(main, g.events[1], 0));
}
inline void sp_ag_wait_rest(tvm::ffi::TensorView out) {
	const auto& g = sp_ag_group();
	host::RuntimeDeviceCheck(cudaStreamWaitEvent(sp_ag_main_stream(g), g.events[2], 0));
}
}  // namespace sglang
