#pragma once

#include <sgl_kernel/tensor.h>

#include "common.cuh"

namespace sglang::muse_spark_prefill::dqf {

using namespace sglang::muse_spark_fp4_experts;
using namespace host;

template <int ID, int N>
SGL_DEVICE bool any_of(bool q) {
	u32 r;
	asm volatile(
			"{\n.reg .pred p, q;\nsetp.ne.u32 q, %1, 0;\nbarrier.red.or.pred p, %2, %3, q;\nselp.u32 %0, 1, 0, p;\n}\n"
			: "=r"(r)
			: "r"((u32)q), "n"(ID), "n"(N)
			: "memory");
	return r != 0;
}

template <class Count>
SGL_DEVICE void drain_full(u32 full, Count it) {
	u64 t0 = globaltimer_ns();
	for (Count i = it > 4 ? it - 4 : 0; i < it; ++i)
		while (!mbar_test(full + 8 * (i % 4), (i / 4) & 1) && globaltimer_ns() - t0 <= 20000000ull) {
		}
}

SGL_DEVICE u32 sc2(u32 x) {
	u32 y = x << 4;
	return y + 7u * (y & 0x08000800u);
}

SGL_DEVICE u32 pk2(float lo, float hi) {
	bf16x2_t b = __floats2bfloat162_rn(lo, hi);
	return *(u32*)&b;
}
SGL_DEVICE void stsm4t(u32 a, u32 r0, u32 r1, u32 r2, u32 r3) {
	asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
			:
			: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
			: "memory");
}

template <int N>
SGL_DEVICE void stage_bf16(u32 at, int row_bytes, const float* acc) {
	for (int q = 0; q < N / 8; q += 2)
		stsm4t(at + 8 * q * row_bytes, pk2(acc[4 * q], acc[4 * q + 1]), pk2(acc[4 * q + 2], acc[4 * q + 3]),
				pk2(acc[4 * q + 4], acc[4 * q + 5]), pk2(acc[4 * q + 6], acc[4 * q + 7]));
}

// SiLU(g) in FP32, stock's expression (activation.cuh): g / (1 + exp(-g)). Not bitwise stock's silu_and_mul: no
// --use_fast_math (accurate expf, IEEE divide, subnormals kept).
SGL_DEVICE float silu(float g) {
	return g / (1.f + expf(-g));
}
constexpr int SILU_VALUES = 65536;
__device__ float silu_of[SILU_VALUES];
__global__ void silu_table_kernel(int values) {
	int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
	if (b < values) silu_of[b] = silu(__uint_as_float((u32)b << 16));
}

// The mailbox (dqf_run_mailbox): W2 rows go to their token's row owner, not out. Packed row r (token t, route k) goes
// to row slot_of[r] & 0xFFFFFF = (t - d R) * 8 + k of box[d], d = slot_of[r] >> 24 = t / R (R rows a rank;
// gather_norm_slots_cuda). flag[d]: rank d's done words; ctl: this rank's [CTA count, epoch]. slot_of null: out.
struct Mbox {
	bf16_t* box[8];
	int* flag[8];
	int* ctl;
	const int* slot_of;
	int world;
	int rank;
};
// After a CTA's last W2 store: the grid's last CTA bumps the epoch and posts it to every rank's flag[rank]. join: the
// join of the CTA's writer threads (te 0 counts the CTA once every writer's stores are fenced).
template <class Join>
SGL_DEVICE void mbox_done(const Mbox& mb, int te, Join join) {
	__threadfence_system();
	join();
	if (te != 0) return;
	int n;
	asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(n) : "l"(mb.ctl) : "memory");
	if (n != (int)gridDim.x - 1) return;
	int e = (int)((unsigned)mb.ctl[1] + 1u);
	mb.ctl[0] = 0;
	mb.ctl[1] = e;
	__threadfence_system();
	for (int p = 0; p < mb.world; ++p)
		asm volatile("st.release.sys.global.b32 [%0], %1;" ::"l"(mb.flag[p] + mb.rank), "r"(e) : "memory");
}

SGL_DEVICE uint4 silu_mul8(uint4 a, uint4 b, float gsc) {
	u32 gp[4] = {a.x, a.y, a.z, a.w}, up[4] = {b.x, b.y, b.z, b.w};
	u32 o4[4];
	for (int i = 0; i < 4; ++i) {
		bf16x2_t gv = *(const bf16x2_t*)&gp[i];
		bf16x2_t uv = *(const bf16x2_t*)&up[i];
		float h[2];
		for (int k = 0; k < 2; ++k) {
			const __nv_bfloat16 gg = __float2bfloat16_rn((k ? __high2float(gv) : __low2float(gv)) * gsc);
			const float uu = bfr((k ? __high2float(uv) : __low2float(uv)) * gsc);
			h[k] = silu_of[__bfloat16_as_ushort(gg)] * uu;
		}
		o4[i] = pk2(h[0], h[1]);
	}
	return make_uint4(o4[0], o4[1], o4[2], o4[3]);
}

SGL_DEVICE uint4 scale8(uint4 v, float g) {
	u32* vw = (u32*)&v;
	for (int i = 0; i < 4; ++i) {
		float2 f = __bfloat1622float2(*(const bf16x2_t*)&vw[i]);
		vw[i] = pk2(f.x * g, f.y * g);
	}
	return v;
}

template <int MODE>
SGL_DEVICE void epilogue_tile(const u8* stg, int te, int e, int rb, int row0, int nt, int lmw,
		const bf16_t* __restrict__ gs, bf16_t* __restrict__ out, int ldo, const Mbox& mb) {
	int epr = (256 << lmw) + 16;
	if constexpr (MODE == 0) {
		float gsc = __bfloat162float(gs[e]);
		int gl = 3 + lmw;
		for (int item = te; item < (nt << gl); item += 96) {
			int tok = item >> gl, grp = item & ((1 << gl) - 1);
			const u8* rowp = stg + tok * epr + (grp >> 3) * 256 + (grp & 7) * 16;
			*(uint4*)(out + (size_t)(row0 + tok) * ldo + rb * 64 + grp * 8) =
					silu_mul8(*(const uint4*)rowp, *(const uint4*)(rowp + 128), gsc);
		}
	} else {
		float g = __bfloat162float(gs[e]);
		int gl = 4 + lmw;
		for (int item = te; item < (nt << gl); item += 96) {
			int tok = item >> gl, seg = item & ((1 << gl) - 1);
			uint4 v = *(const uint4*)(stg + tok * epr + seg * 16);
			bf16_t* dst = out + (size_t)(row0 + tok) * ldo;
			if (mb.slot_of) {
				int sl = mb.slot_of[row0 + tok];
				v = scale8(v, g);
				dst = mb.box[sl >> 24] + (size_t)(sl & 0xFFFFFF) * 4096;
			}
			*(uint4*)(dst + rb * 128 + seg * 8) = v;
		}
	}
}

void bank_check(View wq, View ws, i64 nn) {
	RuntimeCheck(wq.device().device_type == kDLCUDA && ws.device().device_type == kDLCUDA &&
									 wq.device().device_id == ws.device().device_id,
			"bank device");
	RuntimeCheck(wq.ndim() == 3 && wq.size(0) == 32 && wq.size(1) == 256 && wq.size(2) == 2 * nn && wq.is_contiguous() &&
									 dtype_bytes(wq.dtype()) == 4,
			"code bank");
	RuntimeCheck(ws.ndim() == 3 && ws.size(0) == 32 && ws.size(1) == 256 && ws.size(2) == nn && ws.is_contiguous() &&
									 dtype_bytes(ws.dtype()) == 1,
			"scale bank");
}

TmaMap make_map(View t, int rows) {
	TmaMap m;
	cuuint64_t k = t.size(1), n = t.size(0), row_bytes = (cuuint64_t)t.stride(0) * 2;
	encode(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, t.data_ptr(), {{k, 0, 64}, {n, row_bytes, (cuuint32_t)rows}}, "tokens",
			CU_TENSOR_MAP_SWIZZLE_128B);
	return m;
}

int g_sms = 0, g_silu_device = -1;

template <class... Kernel>
void setup(int smem, Kernel... kernels) {
	encode_fn();
	(RuntimeDeviceCheck(cudaFuncSetAttribute(kernels, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)), ...);
	int dev = 0;
	RuntimeDeviceCheck(cudaGetDevice(&dev));
	RuntimeDeviceCheck(cudaDeviceGetAttribute(&g_sms, cudaDevAttrMultiProcessorCount, dev));
	LaunchKernel(SILU_VALUES / 1024, 1024, DLDevice{kDLCUDA, dev})(silu_table_kernel, SILU_VALUES);
	RuntimeDeviceCheck(cudaDeviceSynchronize());
	g_silu_device = dev;
}

Mbox mailbox(View ptrs, View slot_of, View ctl, i64 rank) {
	int world = (int)(ptrs.numel() / 2);
	RuntimeCheck(ptrs.device().device_type == kDLCPU && is_type<i64>(ptrs.dtype()) && world >= 1 && world <= 8 &&
									 ptrs.numel() == 2 * world && 0 <= rank && rank < world,
			"mailbox ptrs");
	RuntimeCheck(is_type<int32_t>(slot_of.dtype()) && ctl.numel() >= 2, "slot_of, ctl");
	Mbox mb{};
	const i64* p = (const i64*)ptrs.data_ptr();
	for (int i = 0; i < world; ++i) {
		mb.box[i] = (bf16_t*)p[i];
		mb.flag[i] = (int*)p[world + i];
	}
	mb.ctl = data_ptr<int>(ctl);
	mb.slot_of = data_ptr<const int>(slot_of);
	mb.world = world;
	mb.rank = (int)rank;
	return mb;
}

}  // namespace sglang::muse_spark_prefill::dqf
