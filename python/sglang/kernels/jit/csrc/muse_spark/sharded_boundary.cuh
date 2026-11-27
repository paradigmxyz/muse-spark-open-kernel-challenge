#pragma once
#include <sgl_kernel/distributed/communicator.cuh>
#include <sgl_kernel/distributed/ptx.cuh>
#include "norm_residual.cuh"
namespace sglang::muse_sharded {
using namespace device;
using namespace device::norm_residual;
using BF16Vec = AlignedVector<bf16x2_t, kPairs>;
using F32Vec = AlignedVector<fp32x2_t, kFPairs>;
constexpr uint32_t kWorld = 8;
struct Params {
	NormResidualParams norm;
	uint8_t* mc;
	std::array<uint8_t*, distributed::kMaxWorldSize> ws;
	distributed::Semaphore *sem, *sem_mc;
	uint32_t rank, rows;
};
template <int64_t kHidden, int kThreads, bool kIsA2A>
__global__ void __launch_bounds__(kThreads, 1) boundary_kernel(const __grid_constant__ Params p) {
	constexpr int kPacks = kHidden / (kThreads * kVec), kWarps = kThreads / kWarpThreads;
	constexpr uint32_t kRowVecs = kHidden / kVec, kSliceVecs = kRowVecs / kWorld;
	const uint32_t bx = blockIdx.x, tx = threadIdx.x, r = p.rank, row = r * p.rows + bx;
	const auto& n = p.norm;
	const auto* stream = static_cast<const fp32_t*>(n.stream) + int64_t(bx) * kHidden;
	__shared__ float smem[2 * kWarps];
	uint32_t window = 0;
	if (tx == 0) window = p.sem[bx].counter_ptr()->inc(2 * kWorld);
	PDLWaitPrimary<true>();
	if constexpr (kIsA2A) {
		for (uint32_t i = tx; i < kWorld * kSliceVecs; i += kThreads) {
			const uint32_t v = (i / kSliceVecs * p.rows + bx) * kSliceVecs + i % kSliceVecs;
			BF16Vec x;
			x.load(n.branch, v);
			x.store(p.ws[r], v);
		}
		__syncthreads();
	}
	distributed::McBarrier::arrive_at<true>(p.sem, p.sem_mc, kWorld, window);
	__syncthreads();
	fp32x2_t x[kPacks][kPairs];
	F32Vec s[kPacks][kFParts];
	float sum = 0.0f;
#pragma unroll
	for (int k = 0; k < kPacks; ++k) {
		const uint32_t idx = tx + k * kThreads;
		BF16Vec v, w;
#pragma unroll
		for (int j = 0; j < kFParts; ++j) s[k][j].load(stream, idx * kFParts + j);
		if constexpr (kIsA2A) {
			v.load(p.ws[idx / kSliceVecs], row * kSliceVecs + idx % kSliceVecs);
			distributed::LamportTrait<bf16_t, 8, 2>::clear_pos_zero(v.data());
			w.load(n.post_weight, idx);
		} else {
			ptx::ld_multimem_16B(v, p.mc, row * kRowVecs + idx);
		}
#pragma unroll
		for (int q = 0; q < kPairs; ++q) {
			auto a = cast<fp32x2_t>(v[q]);
			if constexpr (kIsA2A) {
				const auto b = cast<fp32x2_t>(w[q]);
				a = round_bf16({a.x * b.x, a.y * b.y});
			}
			x[k][q] = a;
			sum = fmaf(a.x, a.x, sum);
			sum = fmaf(a.y, a.y, sum);
		}
	}
	const float post = math::rsqrt(cta::reduce_sum<kThreads>(sum, smem) / kHidden + n.post_eps);
	sum = 0.0f;
#pragma unroll
	for (int k = 0; k < kPacks; ++k) {
		const uint32_t idx = tx + k * kThreads;
		F32Vec ga[kFParts], gb[kFParts], ns[kFParts];
#pragma unroll
		for (int j = 0; j < kFParts; ++j) {
			ga[j].load(n.alpha, idx * kFParts + j);
			gb[j].load(n.beta, idx * kFParts + j);
		}
#pragma unroll
		for (int q = 0; q < kPairs; ++q) {
			const int h = q / kFPairs, l = q % kFPairs;
			auto& a = x[k][q];
			const fp32x2_t b = round_bf16({a.x * post, a.y * post}), c = s[k][h][l];
			fp32x2_t y;
			y.x = ga[h][l].x * c.x + gb[h][l].x * b.x;
			y.y = ga[h][l].y * c.y + gb[h][l].y * b.y;
			ns[h][l] = y;
			a = n.pre_norm_bf16 ? round_bf16(y) : y;
			sum = fmaf(a.x, a.x, sum);
			sum = fmaf(a.y, a.y, sum);
		}
#pragma unroll
		for (int j = 0; j < kFParts; ++j) ns[j].store(static_cast<fp32_t*>(n.new_stream) + int64_t(bx) * kHidden, idx * kFParts + j);
	}
	const float pre = math::rsqrt(cta::reduce_sum<kThreads>(sum, smem + kWarps) / kHidden + n.pre_eps);
#pragma unroll
	for (int k = 0; k < kPacks; ++k) {
		const uint32_t idx = tx + k * kThreads;
		BF16Vec w, o;
		w.load(n.pre_weight, idx);
#pragma unroll
		for (int q = 0; q < kPairs; ++q) {
			const auto b = cast<fp32x2_t>(w[q]);
			const fp32x2_t a = {x[k][q].x * pre * b.x, x[k][q].y * pre * b.y};
			o[q] = cast<bf16x2_t>(n.pre_norm_bf16 ? round_bf16(a) : a);
		}
		ptx::st_multimem_16B(o, p.mc + (kIsA2A ? 512 : 256) * kRowVecs * 16, row * kRowVecs + idx);
	}
	__syncthreads();
	distributed::McBarrier::arrive_at<true>(p.sem, p.sem_mc, kWorld, window + kWorld);
	PDLTriggerSecondary<true>();
}
}  // namespace sglang::muse_sharded
namespace sglang {
template <int64_t kHidden, int kThreads>
struct MuseSparkSharded {
	using TensorView = tvm::ffi::TensorView;
	template <bool kIsA2A>
	static void run(host::distributed::CommunicatorRef ref, TensorView branch, TensorView stream, TensorView new_stream,
	  tvm::ffi::Optional<TensorView> post_weight, TensorView pre_weight, TensorView alpha, TensorView beta, double post_eps, double pre_eps, bool pre_norm_bf16,
	  int64_t mc) {
		const auto& pull = ref.get()->get_pull_obj();
		const muse_sharded::Params p{
		  {branch.data_ptr(), stream.data_ptr(), nullptr, new_stream.data_ptr(), nullptr, kIsA2A ? post_weight.value().data_ptr() : nullptr, pre_weight.data_ptr(),
		    alpha.data_ptr(), beta.data_ptr(), static_cast<float>(post_eps), static_cast<float>(pre_eps), 0, true, true, pre_norm_bf16},
		  reinterpret_cast<uint8_t*>(mc), pull.workspaces, pull.semaphores[pull.rank], pull.mc_semaphore, pull.rank, static_cast<uint32_t>(stream.size(0))};
		host::LaunchKernel(p.rows, kThreads, stream.device()).enable_pdl(true)(muse_sharded::boundary_kernel<kHidden, kThreads, kIsA2A>, p);
	}
};
}  // namespace sglang
