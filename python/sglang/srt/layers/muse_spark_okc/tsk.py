"""tsk: TMA-streamed skinny GEMM for the qkv projection at m <= 32 (in-process NVRTC, driver launch).

Ported from our ``muse_bf16_proj`` board entry (scored run ``0807446a``, commit ``0aed6ba``,
``_TSK_CU`` / ``_Tsk``): only the two plans the board picked for qkv_gate at m = 8, 16 and 32,
K split over a cluster pair; the single-CTA, router and x-multicast variants are left out.

    out[m, n] = x[m, k] @ W[n, k]^T, bf16 in, fp32 accumulate, bf16 out

One CTA per SM. Cluster c owns W rows [r0, r0 + R) (R = r_lo or r_lo + 1) over the whole K, so no
partial ever goes to global memory: the two CTAs of a cluster each stream half of K, and their
partial tiles meet in rank 0's shared memory (DSMEM stores and one cluster barrier). A bounded
mbarrier wait turns a stuck TMA into NaN output instead of a hang. Nothing in a launch depends on
device values, and the tensor maps are by-value kernel parameters, so a CUDA graph captures it.
"""

from __future__ import annotations

import ctypes

import torch

__all__ = ["Tsk"]

_TSK_SRC = r"""// tsk: TMA-streamed skinny GEMM, K split over a cluster of S CTAs (header-free CUDA C for NVRTC).
//   out[m, n] = x[m, k] @ W[n, k]^T, bf16 in / fp32 accumulate / bf16 out.
// Per stage (BK = 256 k) thread 0 issues 2 x 4 TMA box loads (W: R rows x 64 k, x: 16*MT rows x 64 k,
// 128-byte swizzle) on one mbarrier; warp w consumes 64-k chunk w of every stage with ldmatrix and
// mma.sync.m16n8k16 (x as A, W rows as B).  The 4 warps' partials are summed through shared memory,
// then the S CTAs' sums meet in rank 0's shared memory.
typedef unsigned int u32;
typedef unsigned long long u64;
typedef unsigned short u16;

struct __align__(64) TmaDesc { u64 opaque[16]; };

#define TSK_BK 256
#define TSK_NCH 4

__device__ __forceinline__ u32 smem_u32(const void* p) {
    u32 r;
    asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ void mbar_init(u32 bar, u32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(u32 bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ u64 gtimer() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}
// bounded wait: gives up after ~20 ms, so a broken launch shows up as NaN output instead of a hang
__device__ __forceinline__ int mbar_wait(u32 bar, u32 parity) {
    u32 ok = 0;
    asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }"
                 : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    if (ok) return 1;
    const u64 t0 = gtimer();
    while (!ok && gtimer() - t0 < 20000000ull) {
        asm volatile("{ .reg .pred P; mbarrier.try_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }"
                     : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
    }
    return (int)ok;
}
__device__ __forceinline__ void tma_2d(u32 dst, const TmaDesc* map, int c0, int c1, u32 bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"((u64)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(u32 addr, u32& r0, u32& r1, u32& r2, u32& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(u32 addr, u32& r0, u32& r1) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* d, const u32* a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u16 f2bf(float v) {
    u16 r;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(v));
    return r;
}
// byte offset of 16-byte chunk `ch` (0..7) of row `row` in a 128B-swizzled tile of 128-byte rows
__device__ __forceinline__ u32 swz(int row, int ch) { return (u32)(row * 128 + ((ch ^ (row & 7)) << 4)); }
__device__ __forceinline__ u32 cluster_rank() {
    u32 r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
__device__ __forceinline__ u32 mapa(u32 addr, u32 rank) {
    u32 r;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(addr), "r"(rank));
    return r;
}
__device__ __forceinline__ void st_cluster(u32 addr, float v) {
    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(addr), "f"(v) : "memory");
}
__device__ __forceinline__ void cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}

template <int MT, int NT, int STAGES, int S>
__device__ __forceinline__ void tsk_body(const TmaDesc* __restrict__ wmap_lo, const TmaDesc* __restrict__ wmap_hi,
                                         const TmaDesc* __restrict__ xmap, u16* __restrict__ out,
                                         int M, int N_out, int r_lo, int n_hi, int K) {
    constexpr int W_CH = NT * 1024;          // one 64-k chunk of W: NT*8 rows x 128 B
    constexpr int X_CH = MT * 2048;          // one 64-k chunk of x: MT*16 rows x 128 B
    constexpr int STAGE = TSK_NCH * (W_CH + X_CH);
    constexpr int TOK = MT * 16, COLS = NT * 8;
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    // the 128-byte swizzle pattern follows address bits 7-9: align the tiles to 1 KB ourselves
    unsigned char* smem = smem_raw + ((1024 - (smem_u32(smem_raw) & 1023)) & 1023);
    u64* full = (u64*)(smem + STAGES * STAGE);
    float* slots = (float*)(smem + STAGES * STAGE + 128);   // S x TOK x COLS partials (rank 0)

    const int rank = (int)cluster_rank();
    const int c = (int)(blockIdx.x / S);
    const bool hi = c < n_hi;
    const int R = hi ? r_lo + 1 : r_lo;
    const int r0 = hi ? c * (r_lo + 1) : n_hi * (r_lo + 1) + (c - n_hi) * r_lo;
    const TmaDesc* wmap = hi ? wmap_hi : wmap_lo;
    const int kspan = K / S, kbase = rank * kspan;
    const int nk = kspan / TSK_BK;
    const u32 tx = (u32)(TSK_NCH * (R * 128 + MT * 16 * 128));
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const u32 sbase = smem_u32(smem);

    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)wmap) : "memory");
        asm volatile("prefetch.tensormap [%0];" :: "l"((u64)xmap) : "memory");
        for (int s = 0; s < STAGES; ++s) mbar_init(smem_u32(full + s), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int s = 0; s < STAGES && s < nk; ++s) {
            const u32 bar = smem_u32(full + s);
            mbar_expect_tx(bar, tx);
            for (int ch = 0; ch < TSK_NCH; ++ch) {
                const int kk = kbase + s * TSK_BK + ch * 64;
                tma_2d(sbase + s * STAGE + ch * W_CH, wmap, kk, r0, bar);
                tma_2d(sbase + s * STAGE + TSK_NCH * W_CH + ch * X_CH, xmap, kk, 0, bar);
            }
        }
    }

    float acc[MT][NT][4];
#pragma unroll
    for (int i = 0; i < MT; ++i)
#pragma unroll
        for (int j = 0; j < NT; ++j)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    int bad = 0;
    for (int kb = 0; kb < nk; ++kb) {
        const int s = kb % STAGES;
        const u32 bar = smem_u32(full + s);
        bad |= !mbar_wait(bar, (u32)((kb / STAGES) & 1));
        __syncwarp();                         // reconverge before the .aligned ldmatrix / mma
        const u32 wch = sbase + s * STAGE + warp * W_CH;
        const u32 xch = sbase + s * STAGE + TSK_NCH * W_CH + warp * X_CH;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {     // four 16-k steps in this warp's 64-k chunk
            u32 a[MT][4];
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const int row = mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                ldsm_x4(xch + swz(row, 2 * ks + (lane >> 4)), a[mt][0], a[mt][1], a[mt][2], a[mt][3]);
            }
#pragma unroll
            for (int nt = 0; nt + 1 < NT; nt += 2) {
                const int q = lane >> 3;
                const int row = nt * 8 + (lane & 7) + (q >> 1) * 8;
                u32 b0, b1, b2, b3;
                ldsm_x4(wch + swz(row, 2 * ks + (q & 1)), b0, b1, b2, b3);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    mma16816(acc[mt][nt], a[mt], b0, b1);
                    mma16816(acc[mt][nt + 1], a[mt], b2, b3);
                }
            }
            if (NT & 1) {
                const int nt = NT - 1;
                const int row = nt * 8 + (lane & 7);
                u32 b0, b1;
                ldsm_x2(wch + swz(row, 2 * ks + ((lane >> 3) & 1)), b0, b1);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) mma16816(acc[mt][nt], a[mt], b0, b1);
            }
        }
        __syncthreads();                      // stage s fully consumed by all warps
        if (threadIdx.x == 0 && kb + STAGES < nk) {
            mbar_expect_tx(bar, tx);
            for (int ch = 0; ch < TSK_NCH; ++ch) {
                const int kk = kbase + (kb + STAGES) * TSK_BK + ch * 64;
                tma_2d(sbase + s * STAGE + ch * W_CH, wmap, kk, r0, bar);
                tma_2d(sbase + s * STAGE + TSK_NCH * W_CH + ch * X_CH, xmap, kk, 0, bar);
            }
        }
    }

    // cross-warp reduction: red[warp][token][col], col over NT*8 rows of W
    float* red = (float*)smem;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
            const int t0 = mt * 16 + (lane >> 2), c0 = nt * 8 + (lane & 3) * 2;
            float* base = red + warp * TOK * COLS;
            base[t0 * COLS + c0] = acc[mt][nt][0];
            base[t0 * COLS + c0 + 1] = acc[mt][nt][1];
            base[(t0 + 8) * COLS + c0] = acc[mt][nt][2];
            base[(t0 + 8) * COLS + c0 + 1] = acc[mt][nt][3];
        }
    __syncthreads();
    // push this CTA's 4-warp sum into rank 0's slot, then rank 0 sums the S slots in rank order
    const u32 dst = mapa(smem_u32(slots) + (u32)(rank * TOK * COLS * 4), 0);
    for (int i = threadIdx.x; i < TOK * COLS; i += 128) {
        float v = red[i] + red[TOK * COLS + i] + red[2 * TOK * COLS + i] + red[3 * TOK * COLS + i];
        if (bad) v = __int_as_float(0x7fc00000);
        st_cluster(dst + 4 * i, v);
    }
    cluster_sync();
    if (rank != 0) return;
    for (int i = threadIdx.x; i < M * R; i += 128) {
        const int t = i / R, col = i - t * R;
        float v = 0.f;
        for (int q = 0; q < S; ++q) v += slots[q * TOK * COLS + t * COLS + col];
        out[(long long)t * N_out + r0 + col] = f2bf(v);
    }
}

#define TSKC_INST(MT, NT, ST, S)                                                                     \
    extern "C" __global__ void __cluster_dims__(S, 1, 1) __launch_bounds__(128, 1)                   \
    tskc_##MT##_##NT##_##ST##_##S(                                                                   \
        const __grid_constant__ TmaDesc wmap_lo, const __grid_constant__ TmaDesc wmap_hi,              \
        const __grid_constant__ TmaDesc xmap, u16* __restrict__ out, int M, int N, int r_lo,          \
        int n_hi, int K) {                                                                             \
        tsk_body<MT, NT, ST, S>(&wmap_lo, &wmap_hi, &xmap, out, M, N, r_lo, n_hi, K);                  \
    }

TSKC_INST(1, 5, 6, 2)
TSKC_INST(2, 5, 5, 2)
"""


class _LaunchAttr(ctypes.Structure):     # CUlaunchAttribute: id, pad, 64-byte value union
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("val", ctypes.c_uint * 16)]


class _LaunchCfg(ctypes.Structure):      # CUlaunchConfig
    _fields_ = [("gx", ctypes.c_uint), ("gy", ctypes.c_uint), ("gz", ctypes.c_uint),
                ("bx", ctypes.c_uint), ("by", ctypes.c_uint), ("bz", ctypes.c_uint),
                ("smem", ctypes.c_uint), ("stream", ctypes.c_void_p),
                ("attrs", ctypes.POINTER(_LaunchAttr)), ("nattrs", ctypes.c_uint)]


# The oldest NVRTC tsk is built with.  On an H200 the kernel faulted (Xid 13, misaligned address, a sticky context error
# that ends the process) when NVRTC 12.4 compiled it, and was correct with 12.9 and 13.0 (serving/NOTES-modal.md
# section 2).  The judge's serving image carries 13.0 only.
_NVRTC_MIN = (12, 9)


def _pip_nvrtc():
    """libnvrtc from the pip wheels (cu13 first: its soname differs from a toolkit 12.x copy already loaded)."""
    import glob
    import os
    import site

    roots = list(site.getsitepackages()) + [os.path.dirname(os.path.dirname(torch.__file__))]
    out = []
    for pat in ("nvidia/cu13/lib/libnvrtc.so*", "nvidia/*/lib/libnvrtc.so*"):
        for root in roots:
            out += sorted((f for f in glob.glob(os.path.join(root, pat)) if "builtins" not in f and f not in out), reverse=True)
    return out


def _nvrtc_for_tsk(make, pip):
    """The loader `make(prefer)` builds by default, or one preferring `pip` when the default is older than _NVRTC_MIN;
    raises if neither reaches it (the qkv kind then stays on cuBLAS with the reason in `dense:`)."""
    rtc = make(())
    if tuple(rtc.version) < _NVRTC_MIN and pip:
        alt = make(tuple(pip))
        if tuple(alt.version) >= _NVRTC_MIN:
            rtc = alt
    if tuple(rtc.version) < _NVRTC_MIN:
        raise RuntimeError("NVRTC %d.%d (%s) is older than %d.%d, which tsk needs" % (
            rtc.version[0], rtc.version[1], getattr(rtc, "rtc_path", "?"), _NVRTC_MIN[0], _NVRTC_MIN[1]))
    return rtc


class _Driver:
    """NVRTC and libcuda through the experts module's loader, plus tensor maps and cluster launches."""

    def __init__(self):
        from sglang.srt.layers.muse_spark_okc.experts_mq import _moe_Nvrtc

        self.rtc = _nvrtc_for_tsk(lambda prefer: _moe_Nvrtc(prefer=prefer), _pip_nvrtc())
        self.cu = self.rtc.cu

    def compile(self, src):
        return self.rtc.compile(src)

    def load(self, image, names):
        return self.rtc.load_many(image, names)

    def set_smem(self, fn, nbytes):
        st = self.cu.cuFuncSetAttribute(fn, 8, nbytes)   # CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
        if st != 0:
            raise RuntimeError("cuFuncSetAttribute %d" % st)

    def tensor_map_2d(self, ptr, rows, cols, box_rows):
        """CUtensorMap for a row-major bf16 [rows, cols] tensor, [box_rows, 64] boxes, 128-byte swizzle,
        128-byte L2 promotion; rows past the end read as zero. Returns (keep-alive buffer, address)."""
        buf = (ctypes.c_uint64 * 24)()
        addr = (ctypes.addressof(buf) + 63) & ~63
        dims = (ctypes.c_uint64 * 2)(cols, rows)
        strides = (ctypes.c_uint64 * 1)(cols * 2)
        box = (ctypes.c_uint * 2)(64, box_rows)
        estr = (ctypes.c_uint * 2)(1, 1)
        st = self.cu.cuTensorMapEncodeTiled(ctypes.c_void_p(addr), 9, 2, ctypes.c_void_p(ptr), dims, strides,
                                            box, estr, 0, 3, 2, 0)
        if st != 0:
            raise RuntimeError("cuTensorMapEncodeTiled %d (rows %d cols %d box %d)" % (st, rows, cols, box_rows))
        return buf, addr

    @staticmethod
    def _cfg(grid, smem, cluster, stream):
        attr = _LaunchAttr()
        attr.id = 4                      # CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        attr.val[0], attr.val[1], attr.val[2] = cluster, 1, 1
        cfg = _LaunchCfg(grid, 1, 1, 128, 1, 1, smem, ctypes.c_void_p(stream), ctypes.pointer(attr), 1)
        return cfg, attr

    def max_active_clusters(self, fn, grid, smem, cluster):
        cfg, _attr = self._cfg(grid, smem, cluster, 0)
        n = ctypes.c_int(0)
        st = self.cu.cuOccupancyMaxActiveClusters(ctypes.byref(n), fn, ctypes.byref(cfg))
        if st != 0:
            raise RuntimeError("cuOccupancyMaxActiveClusters %d" % st)
        return n.value

    def launch_cluster(self, fn, grid, addrs, smem, cluster, stream):
        cfg, _attr = self._cfg(grid, smem, cluster, stream)
        ptrs = (ctypes.c_void_p * len(addrs))(*addrs)
        st = self.cu.cuLaunchKernelEx(ctypes.byref(cfg), fn, ctypes.cast(ptrs, ctypes.c_void_p), None)
        if st != 0:
            raise RuntimeError("cuLaunchKernelEx %d" % st)


def _name(plan) -> str:
    return "tskc_%d_%d_%d_%d" % plan


def _smem(plan) -> int:
    mt, nt, st, sc = plan
    need = st * 4 * (nt * 1024 + mt * 2048) + 1024 + 128 + sc * mt * 16 * nt * 8 * 4
    return max(need, 116 * 1024)      # more than half the SM: one CTA per SM


class Tsk:
    """The compiled cluster-pair kernels and the W tensor maps of every registered qkv matrix."""

    def __init__(self, plans, sms: int, driver=None):
        self.drv = driver if driver is not None else _Driver()
        self.sms = sms
        self.image = self.drv.compile(_TSK_SRC)
        fns = self.drv.load(self.image, [_name(p) for p in plans])
        self.fn, self.groups, self.notes = {}, {}, []
        for p in plans:
            fn, smem, sc = fns[_name(p)], _smem(p), p[3]
            if smem > 227 * 1024:
                raise RuntimeError("tsk %s needs %d B of shared memory" % (_name(p), smem))
            self.drv.set_smem(fn, smem)
            g = sms // sc
            fit = self.drv.max_active_clusters(fn, g * sc, smem, sc)
            if fit < g:  # every cluster must be resident at once (a second wave would double the time)
                self.notes.append("%s fits %d of %d clusters" % (_name(p), fit, g))
                g = fit
            self.fn[p], self.groups[p] = (fn, smem), g
        self.maps = {}

    def register(self, w: torch.Tensor) -> None:
        """Build the W maps of one matrix for every plan (host-only; weights never move after load)."""
        n, k = w.shape
        for p, g in self.groups.items():
            key = (w.data_ptr(), n, g)
            if key in self.maps:
                continue
            r_lo = n // g
            n_hi = n - g * r_lo
            nt = -(-(r_lo + (1 if n_hi else 0)) // 8)
            if g <= 0 or nt != p[1] or k % (256 * p[3]):
                raise ValueError("tsk %s does not tile %d rows over %d groups" % (_name(p), n, g))
            lo = self.drv.tensor_map_2d(w.data_ptr(), n, k, r_lo)
            hi = self.drv.tensor_map_2d(w.data_ptr(), n, k, r_lo + 1) if n_hi else lo
            self.maps[key] = (lo, hi, r_lo, n_hi)

    def run(self, x: torch.Tensor, w: torch.Tensor, plan) -> torch.Tensor:
        """``x @ w.T`` (bf16) for a registered ``w``; x contiguous bf16 [M, K] with M <= 16 * MT."""
        M, K = x.shape
        n = w.shape[0]
        mt, _nt, _st, sc = plan
        if M > 16 * mt or x.data_ptr() % 16:
            raise ValueError("tsk %s cannot take m=%d (or an unaligned x)" % (_name(plan), M))
        g = self.groups[plan]
        (_lk, lo), (_hk, hi), r_lo, n_hi = self.maps[(w.data_ptr(), n, g)]
        out = torch.empty((M, n), device=x.device, dtype=torch.bfloat16)
        _xk, xm = self.drv.tensor_map_2d(x.data_ptr(), M, K, 16 * mt)
        vals = [ctypes.c_void_p(out.data_ptr()), ctypes.c_int(M), ctypes.c_int(n), ctypes.c_int(r_lo),
                ctypes.c_int(n_hi), ctypes.c_int(K)]
        fn, smem = self.fn[plan]
        self.drv.launch_cluster(fn, g * sc, [lo, hi, xm] + [ctypes.addressof(v) for v in vals], smem, sc,
                                torch.cuda.current_stream().cuda_stream)
        return out
