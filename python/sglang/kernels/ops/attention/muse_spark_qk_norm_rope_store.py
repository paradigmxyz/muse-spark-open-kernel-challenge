"""Fused per-head RMS norm of the Q and K slices of a QKV projection.

Fuses, per attention layer:
    q = rms_norm(qkv[:, :q_size].reshape(-1, head_dim)).reshape_as(q)
    k = rms_norm(qkv[:, q_size:q_size + kv_size].reshape(-1, head_dim)).reshape_as(k)

``q`` and ``k`` are strided slices of ``qkv``, so ``reshape(-1, head_dim)``
materializes a contiguous copy of each before either norm starts. This op reads
the slices in place and writes the two contiguous normed tensors.

Used in MuseSpark1x attention. The caller folds the query scale into the
attention softmax scale, so no scale is applied here.
"""

from __future__ import annotations

import ctypes
import struct
from typing import Any, Optional

import torch
import triton
import triton.language as tl

import sglang.kernels.fused_op as _fused_op
from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

FP8_E4M3_MAX = 448.0
T, bf16, fp8, _f32, i32, i64 = torch.Tensor, torch.bfloat16, torch.float8_e4m3fn, torch.float32, torch.int32, torch.int64
_is_compiling = torch.compiler.is_compiling
_QKNORM_MODS: dict[int, Any] = {}
_DEV_CAPS: dict[int, tuple[int, int]] = {}
_QK_PACK = struct.Struct("<10Q4qf2i").pack_into
_QKNORM_CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
typedef long long i64;
#define DEVICE_INLINE __device__ __forceinline__

#if __CUDA_ARCH__ >= 900
// Programmatic dependent launch.
#define PDL_WAIT asm volatile("griddepcontrol.wait;" ::: "memory");
#define PDL_LAUNCH_DEPENDENTS __syncthreads(); asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#else
#define PDL_WAIT
#define PDL_LAUNCH_DEPENDENTS
#endif

// Field order matches _QK_PACK. x64 / x32: int64 or int32 index (the other is null).
struct QKParams {
  const u32* qkv;  // [tokens, sq] bf16, read as pairs
  void* qo;        // normed q [tokens, nq * D]
  u32* ko;         // normed k [tokens, nk * D]
  const i64* p64;  // rope positions
  const int* p32;
  const float* cs;  // [max_pos, D] FP32: cos half, then sin half
  void* kc;         // KV cache rows [cap, nk * D]
  void* vc;
  const i64* l64;  // cache row of token t at t * ls
  const int* l32;
  i64 sq, nr, cap, ls;  // nr = warp rows
  float eps;
  int nq, nk;  // q / kv heads
};

DEVICE_INLINE void unpack_bf16x2(u32 v, float& a, float& b) {
  u16 lo = (u16)v, hi = (u16)(v >> 16);
  asm("cvt.f32.bf16 %0,%1;" : "=f"(a) : "h"(lo));
  asm("cvt.f32.bf16 %0,%1;" : "=f"(b) : "h"(hi));
}

DEVICE_INLINE u32 pack_bf16x2(float a, float b) {
  u32 r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(b), "f"(a));
  return r;
}

DEVICE_INLINE void round_bf16(float& a, float& b) { unpack_bf16x2(pack_bf16x2(a, b), a, b); }

DEVICE_INLINE float clamp_fp8(float v) {
  asm("max.f32 %0,%0,%1;" : "+f"(v) : "f"(-448.0f));
  asm("min.f32 %0,%0,%1;" : "+f"(v) : "f"(448.0f));
  return v;
}

DEVICE_INLINE i64 load_index(const i64* idx64, const int* idx32, i64 i) {
  return idx64 ? idx64[i] : (i64)idx32[i];
}

// FP8 variants are only launched on sm_90+.
DEVICE_INLINE u16 pack_e4m3x2(float a, float b) {
#if __CUDA_ARCH__ >= 900
  u16 r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0,%1,%2;" : "=h"(r) : "f"(b), "f"(a));
  return r;
#else
  return 0;
#endif
}

// One head row from a warp: lane l stores pairs l, l + 32, ...
template <int NP, bool F8>
DEVICE_INLINE void store_row(void* dst, i64 offset, float* x0, float* x1, int lane) {
  if constexpr (F8) {
    u16* __restrict__ d = (u16*)dst + offset;
#pragma unroll
    for (int i = 0; i < NP; ++i) d[i * 32 + lane] = pack_e4m3x2(x0[i], x1[i]);
  } else {
    u32* __restrict__ d = (u32*)dst + offset;
#pragma unroll
    for (int i = 0; i < NP; ++i) d[i * 32 + lane] = pack_bf16x2(x0[i], x1[i]);
  }
}

// qknorm_<D>_<R>_<K>_<F>: per-head RMS norm of q and k read in place from qkv, one warp per (token, head) row
// (D = head_dim), R = apply rope, K = also store k/v into the KV cache (slot 0 is CUDA-graph padding), F = FP8
// output (round to bf16, clamp to +-448, cvt.rn.satfinite e4m3, as the Triton op).
template <int D, bool HR, bool HK, bool F8>
DEVICE_INLINE void qk_norm_row(QKParams p) {
  constexpr int NP = D / 64;  // pairs per lane
  int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
  i64 row = (i64)blockIdx.x * 4 + warp;
  if (row >= p.nr) return;
  int nq = p.nq, nk = p.nk, H = nq + (HK ? 2 * nk : nk);
  i64 token;
  int h;
  if (p.nr < (1LL << 31)) {  // 32-bit division
    u32 urow = (u32)row, uH = (u32)H, utok = urow / uH;
    token = (i64)utok;
    h = (int)(urow - utok * uH);
  } else {
    token = row / H;
    h = (int)(row - token * H);
  }
  bool is_q = h < nq, is_k = h >= nq && h < nq + nk, is_v = HK && h >= nq + nk;
  const u32* __restrict__ src = p.qkv + ((token * p.sq + (i64)h * D) >> 1);
  if constexpr (HK) {
    if (is_v) {
      i64 loc = load_index(p.l64, p.l32, token * p.ls);
      if (loc > 0 && loc < p.cap) {
        i64 offset = ((loc * nk + (h - nq - nk)) * D) >> 1;
        if constexpr (F8) {
          u16* __restrict__ d = (u16*)p.vc + offset;
#pragma unroll
          for (int i = 0; i < NP; ++i) {
            float a, b;
            unpack_bf16x2(__ldg(&src[i * 32 + lane]), a, b);
            d[i * 32 + lane] = pack_e4m3x2(clamp_fp8(a), clamp_fp8(b));
          }
        } else {
          u32* __restrict__ d = (u32*)p.vc + offset;
#pragma unroll
          for (int i = 0; i < NP; ++i) d[i * 32 + lane] = __ldg(&src[i * 32 + lane]);
        }
      }
      return;
    }
  }
  float x0[NP], x1[NP], sum_sq = 0.0f;
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    unpack_bf16x2(__ldg(&src[i * 32 + lane]), x0[i], x1[i]);
    sum_sq += x0[i] * x0[i] + x1[i] * x1[i];
  }
  for (int m = 16; m >= 1; m >>= 1) sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, m);
  float var_eps = sum_sq * (1.0f / (float)D) + p.eps, rstd;
  asm("rsqrt.approx.f32 %0,%1;" : "=f"(rstd) : "f"(var_eps));
#pragma unroll
  for (int i = 0; i < NP; ++i) {
    x0[i] *= rstd;
    x1[i] *= rstd;
  }
  if constexpr (HR) {  // interleaved rope on the bf16-rounded values
    i64 pos = load_index(p.p64, p.p32, token);
    const float* __restrict__ cos_sin = p.cs + pos * D;
#pragma unroll
    for (int i = 0; i < NP; ++i) {
      round_bf16(x0[i], x1[i]);
      int f = i * 32 + lane;
      float c = __ldg(&cos_sin[f]), s = __ldg(&cos_sin[(D >> 1) + f]);
      float n0 = x0[i] * c - x1[i] * s, n1 = x1[i] * c + x0[i] * s;
      x0[i] = n0;
      x1[i] = n1;
    }
  }
  if constexpr (F8) {
#pragma unroll
    for (int i = 0; i < NP; ++i) round_bf16(x0[i], x1[i]);
  }
  if (is_k) store_row<NP, false>(p.ko, ((token * nk + (h - nq)) * D) >> 1, x0, x1, lane);
  if constexpr (HK && F8) {
#pragma unroll
    for (int i = 0; i < NP; ++i) {
      x0[i] = clamp_fp8(x0[i]);
      x1[i] = clamp_fp8(x1[i]);
    }
  }
  if constexpr (HK) {
    if (is_k) {
      i64 loc = load_index(p.l64, p.l32, token * p.ls);
      if (loc > 0 && loc < p.cap) store_row<NP, F8>(p.kc, ((loc * nk + (h - nq)) * D) >> 1, x0, x1, lane);
    }
  }
  if (is_q) store_row<NP, F8>(p.qo, ((token * nq + h) * D) >> 1, x0, x1, lane);
}

#define QK_INST(D, R, K, F) \
  extern "C" __global__ void __launch_bounds__(128) qknorm_##D##_##R##_##K##_##F(QKParams p) { \
    PDL_WAIT \
    qk_norm_row<D, R, K, F>(p); \
    PDL_LAUNCH_DEPENDENTS \
  }
"""
def _get_qknorm_mod(di: int):
    if (entry := _QKNORM_MODS.get(di)) is None:
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe_stream_kernel import _Cuda
        cfgs = [(d, r, k, f) for d in (64, 128) for r in (0, 1) for k in (0, 1) for f in (0, 1)]
        with torch.cuda.device(di):
            mod = _Cuda(_QKNORM_CUDA_SRC + "".join(f"QK_INST({d},{r},{k},{f})\n" for d, r, k, f in cfgs))
            fns = tuple(mod.func(f"qknorm_{d}_{r}_{k}_{f}", 0) for d, r, k, f in cfgs)
        cap = _DEV_CAPS.get(di) or _DEV_CAPS.setdefault(di, torch.cuda.get_device_capability(di))
        sm90 = cap[0] >= 9
        params = (ctypes.c_uint64 * 16)()  # the 128-byte QKParams (124 bytes of fields), filled by _QK_PACK
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        entry = _QKNORM_MODS[di] = (mod.launch_pdl, fns, params, argv, ctypes.addressof(argv), sm90)
    return entry


@triton.jit
def _qk_rms_norm_fwd_kernel(
    QKV,  # [T, qkv_width] source projection output
    Q_OUT,  # [T, NUM_Q_HEADS * D]
    K_OUT,  # [T, NUM_KV_HEADS * D]
    POS,  # [T] positions; only read when HAS_ROPE
    COS_SIN,  # [max_pos, D] fp32, cos then sin halves; only read when HAS_ROPE
    K_CACHE,  # [N, NUM_KV_HEADS * D] BF16/FP8 pool; written when HAS_KV_STORE
    V_CACHE,  # [N, NUM_KV_HEADS * D]
    CACHE_LOC,  # [T] pool row per token
    eps,
    stride_qkv,  # row stride of QKV, in elements
    n_rows,  # T * (NUM_Q_HEADS + NUM_KV_HEADS [+ NUM_KV_HEADS for V])
    kv_capacity,
    NUM_Q_HEADS: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    D: tl.constexpr,
    BD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HAS_ROPE: tl.constexpr,
    HAS_KV_STORE: tl.constexpr,
    FP8_KV_STORE: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    FP8_MAX: tl.constexpr = FP8_E4M3_MAX,
):
    # One (token, head) row per lane of the block; fp32 RMS reduction over D.
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        # ---- PDL: Trigger next kernel here to increase overlap
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BD)
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]

    # Q, K (and V when storing the cache) are adjacent in the projection, so
    # one combined head index addresses all of them with one offset.
    if HAS_KV_STORE:
        HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    else:
        HEADS: tl.constexpr = NUM_Q_HEADS + NUM_KV_HEADS
    token = (rows // HEADS).to(tl.int64)
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS

    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]

    if HAS_ROPE:
        # Rope reads the bf16-rounded row, as the separate rope kernel did.
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
        partner_cols = cols ^ 1
        xp = tl.load(
            QKV + src[:, None] + partner_cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cs_mask = row_mask[:, None] & (cols < D)[None, :]
        cos = tl.load(
            COS_SIN + pos[:, None] * D + freq[None, :], mask=cs_mask, other=1.0
        )
        sin = tl.load(
            COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=cs_mask, other=0.0
        )
        is_even = (cols % 2 == 0)[None, :]
        x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)
    if FP8_KV_STORE:
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
    k_dst = tl.where(is_k, (token * NUM_KV_HEADS + head - NUM_Q_HEADS) * D, 0)
    tl.store(K_OUT + k_dst[:, None] + cols[None, :], x, mask=mask & is_k[:, None])
    if HAS_KV_STORE:
        x = tl.where(is_v[:, None], raw.to(tl.float32), x)
        if FP8_KV_STORE:
            x = tl.minimum(tl.maximum(x, -FP8_MAX), FP8_MAX)
        loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
        # Slot zero is reserved for CUDA-graph padding.
        kv_mask = mask & ((loc > 0) & (loc < kv_capacity))[:, None]
        kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
        kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
        tl.store(
            K_CACHE + kv_dst[:, None] + cols[None, :], x, mask=kv_mask & is_k[:, None]
        )
        tl.store(
            V_CACHE + kv_dst[:, None] + cols[None, :], x, mask=kv_mask & is_v[:, None]
        )

    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    tl.store(Q_OUT + q_dst[:, None] + cols[None, :], x, mask=mask & is_q[:, None])


def _triton_config(n_rows: int) -> tuple[int, int]:
    """``(block_m, num_warps)``, swept on B300 (bf16, head_dim 64).

    num_warps was flat at 4 across the sweep.
    """
    if n_rows < 1024:
        return 4, 4
    if n_rows < 8192:
        return 8, 4
    if n_rows < 65536:
        return 16, 4
    return 32, 4


class FusedQKNorm(BaseFusedOp):
    """Per-head RMS norm of the Q and K slices of a QKV projection output."""

    op = "attention.muse_spark_qk_norm_rope_store"
    priority = (KernelBackend.TRITON, KernelBackend.HELION)
    capabilities = {
        KernelBackend.HELION: {CapabilityRequirement.CUDA},
        KernelBackend.TRITON: {
            CapabilityRequirement.CUDA,
        },
    }

    def __init__(
        self,
        *,
        head_dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        eps: float,
    ):
        super().__init__()
        self._head_dim = head_dim
        self._num_q_heads = num_q_heads
        self._num_kv_heads = num_kv_heads
        self._eps = eps
        self._fast_cap = self._fast_ok = torch.version.cuda is not None and head_dim in (64, 128) and num_q_heads > 0 and num_kv_heads > 0
        self._q_elems, self._kv_elems, self._h_base = num_q_heads * head_dim, num_kv_heads * head_dim, num_q_heads + num_kv_heads
        self._fast_dims = (head_dim, num_q_heads, num_kv_heads, self._q_elems, self._kv_elems, self._h_base, float(eps), head_dim == 128)
        try:
            if self._fast_ok and torch.cuda.is_available() and not torch.cuda.is_current_stream_capturing():
                di = torch.cuda.current_device()
                cap = _DEV_CAPS.get(di) or _DEV_CAPS.setdefault(di, torch.cuda.get_device_capability(di))
                if cap[0] >= 8 and di not in _QKNORM_MODS:
                    _get_qknorm_mod(di)
        except Exception:
            pass

    def _slices(self, qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        q_size = self._num_q_heads * self._head_dim
        kv_size = self._num_kv_heads * self._head_dim
        return qkv[:, :q_size], qkv[:, q_size : q_size + kv_size]

    def forward_native(
        self,
        qkv: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        kv_store: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-head norm of q and k, optionally with interleaved rope and a
        KV-cache store of the final k and the raw v at ``cache_loc``.

        An FP8 cache also returns FP8 q, matching the TRT-LLM quantization the
        attention backend would otherwise do in its own kernel. Cache scales
        must be unity.
        """
        q, k = self._slices(qkv)
        d = self._head_dim
        normed = [
            torch.nn.functional.rms_norm(
                t.reshape(-1, d), (d,), None, self._eps
            ).reshape(t.shape)
            for t in (q, k)
        ]
        if positions is not None:
            normed = list(self._rope_native(normed, positions, cos_sin_cache))
        if kv_store is not None:
            self._store_kv(qkv, normed, kv_store)
        return normed[0], normed[1]

    def _store_kv(self, qkv, normed: list, kv_store) -> None:
        """Reference KV-cache write; an FP8 pool saturates as the kernel does.

        Rewrites ``normed[0]`` to FP8 for an FP8 pool, as the kernel does.
        """
        k_cache, v_cache, cache_loc = kv_store
        slots = cache_loc[: qkv.shape[0]].long()
        if torch.any(slots >= k_cache.shape[0]):
            raise ValueError("KV cache slot out of bounds")
        # Slot zero is reserved for CUDA-graph padding.
        live = slots > 0
        fp8 = k_cache.dtype == torch.float8_e4m3fn

        def cast(value):
            if fp8:
                value = value.float().clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX)
            return value.to(k_cache.dtype)

        k_cache[slots[live]] = cast(normed[1][live])
        v_cache[slots[live]] = cast(self._v_slice(qkv)[live])
        if fp8:
            normed[0] = cast(normed[0])

    def _v_slice(self, qkv: torch.Tensor) -> torch.Tensor:
        q_size = self._num_q_heads * self._head_dim
        kv_size = self._num_kv_heads * self._head_dim
        return qkv[:, q_size + kv_size : q_size + 2 * kv_size]

    def forward_cpu(
        self,
        qkv: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        kv_store: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``forward_native`` with the per-head norm on sgl-kernel.

        Only the norm moves; rope and the KV store stay on the reference path,
        which is where the remaining CPU work for this op is.
        """
        if qkv.dtype not in (torch.bfloat16, torch.float16):
            return self.forward_native(qkv, positions, cos_sin_cache, kv_store)

        q, k = self._slices(qkv)
        d = self._head_dim
        normed = [
            torch.ops.sgl_kernel.l2norm_cpu(t.reshape(-1, d), self._eps).reshape(
                t.shape
            )
            for t in (q, k)
        ]
        if positions is not None:
            normed = list(self._rope_native(normed, positions, cos_sin_cache))
        if kv_store is not None:
            self._store_kv(qkv, normed, kv_store)
        return normed[0], normed[1]

    def _rope_native(self, normed, positions, cos_sin_cache):
        d = self._head_dim
        cos, sin = cos_sin_cache[positions].float().chunk(2, dim=-1)  # [T, d/2]
        out = []
        for t in normed:
            x = t.float().reshape(t.shape[0], -1, d // 2, 2)
            c = cos[:, None, :, None]
            s_ = sin[:, None, :, None]
            x0, x1 = x[..., 0:1], x[..., 1:2]
            rot = torch.cat([x0 * c - x1 * s_, x0 * s_ + x1 * c], dim=-1)
            out.append(rot.reshape(t.shape).to(t.dtype))
        return out[0], out[1]

    def backend_eligible(
        self,
        backend: KernelBackend,
        qkv: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        kv_store: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> bool:
        if not super().backend_eligible(backend, qkv):
            return False
        if backend is KernelBackend.HELION:
            return self._helion_eligible(qkv, positions, cos_sin_cache, kv_store)
        if backend is not KernelBackend.TRITON:
            return True
        if not (qkv.dim() == 2 and qkv.numel() > 0 and qkv.stride(-1) == 1):
            return False
        need_cols = (self._num_q_heads + (2 if kv_store is not None else 1) * self._num_kv_heads) * self._head_dim
        if qkv.shape[1] < need_cols:
            return False
        if kv_store is not None and not (
            kv_store[0].dtype in (qkv.dtype, torch.float8_e4m3fn)
            and kv_store[0].dim() == 2
            and kv_store[0].shape[1] == self._num_kv_heads * self._head_dim
            and kv_store[1].shape == kv_store[0].shape
            and kv_store[1].dtype == kv_store[0].dtype
            and kv_store[0].is_contiguous()
            and kv_store[1].is_contiguous()
            and kv_store[2].dim() == 1
            and kv_store[2].shape[0] >= tokens_of(qkv)
        ):
            return False
        return positions is None or (
            cos_sin_cache is not None
            and cos_sin_cache.dtype == torch.float32
            and cos_sin_cache.dim() == 2
            and cos_sin_cache.shape[-1] == self._head_dim
            and cos_sin_cache.is_contiguous()
            and positions.dim() == 1
            and positions.shape[0] == tokens_of(qkv)
            and positions.is_contiguous()
            and self._head_dim % 2 == 0
        )

    def enter_torch_compile(self, num_tokens: int) -> None:
        super().enter_torch_compile(num_tokens)
        self._fast_ok = False

    def leave_torch_compile(self) -> None:
        super().leave_torch_compile()
        self._fast_ok = self._fast_cap

    def __call__(self, qkv, positions=None, cos_sin_cache=None, kv_store=None, **kw):
        # Eager fast path: skip the dispatcher unless hooks, a forced backend or tracing need it.
        if (self._fast_ok and not kw and not self._forward_hooks and not self._forward_pre_hooks and not _is_compiling()
                and _fused_op._forced_backend is None and not _fused_op._trace_enabled):
            return self.forward_triton(qkv, positions, cos_sin_cache, kv_store)
        return super().__call__(qkv, positions, cos_sin_cache, kv_store=kv_store, **kw)

    def _forward_cuda_fast(self, qkv, pos=None, cs=None, kv=None, out=None):
        # The NVRTC kernel, or None when an input is outside what it handles (the caller then runs Triton).
        # ``out``: caller-owned (q, k) outputs, without a KV store.
        if (not self._fast_ok or _is_compiling() or not isinstance(qkv, T) or qkv.dtype != bf16 or qkv.dim() != 2
                or (di := qkv.get_device()) < 0):
            return None
        n, ncols = qkv.shape
        sq, sq1 = qkv.stride()
        qp = qkv.data_ptr()
        if n <= 0 or sq1 != 1 or (sq & 1) or (qp & 3):
            return None
        d, nqh, nkvh, q_elems, kv_elems, h_base, eps_f, is_d128 = self._fast_dims
        if (entry := _QKNORM_MODS.get(di)) is None:
            cap = _DEV_CAPS.get(di) or _DEV_CAPS.setdefault(di, torch.cuda.get_device_capability(di))
            if cap[0] < 8 or torch.cuda.is_current_stream_capturing():
                return None
            sm90 = cap[0] >= 9
        else:
            sm90 = entry[5]
        # Rope: fp32 [max_pos, D] cos/sin cache, int32 or int64 positions, one per row.
        if (hr := pos is not None):
            if (not isinstance(pos, T) or not isinstance(cs, T) or pos.get_device() != di or cs.get_device() != di
                    or cs.dtype != _f32 or cs.dim() != 2 or cs.shape[1] != d or not cs.is_contiguous()
                    or ((pd := pos.dtype) != i32 and pd != i64) or pos.dim() != 1 or pos.shape[0] != n
                    or not pos.is_contiguous()):
                return None
            csp = cs.data_ptr()
            pp = pos.data_ptr()
            pp64, pp32 = (pp, 0) if pd == i64 else (0, pp)
        else:
            csp = pp64 = pp32 = 0
        if kv is None:
            if ncols < q_elems + kv_elems:
                return None
            qo, ko = out or (qkv.new_empty((n, q_elems)), qkv.new_empty((n, kv_elems)))
            nr = n * h_base
            qop, kop = qo.data_ptr(), ko.data_ptr()
            kcp = vcp = lp64 = lp32 = kv_cap = ls = 0
            fn_idx = (is_d128 << 3) | (hr << 2)
        else:
            # KV store: (k_cache, v_cache, cache_loc), bf16 or FP8 (SM90) pools of [N, kv heads * D] rows.
            if ncols < q_elems + 2 * kv_elems or not isinstance(kv, (tuple, list)) or len(kv) != 3:
                return None
            kc, vc, loc = kv
            if (not isinstance(kc, T) or not isinstance(vc, T) or not isinstance(loc, T) or kc.get_device() != di
                    or vc.get_device() != di or loc.get_device() != di):
                return None
            if (kd := kc.dtype) != bf16 and kd != fp8:
                return None
            f8 = kd == fp8
            if ((f8 and not sm90) or vc.dtype != kd or kc.dim() != 2 or kc.shape[1] != kv_elems or vc.shape != kc.shape
                    or not (kc.is_contiguous() and vc.is_contiguous()) or ((ld := loc.dtype) != i32 and ld != i64)
                    or loc.dim() != 1 or loc.shape[0] < n):
                return None
            qo = qkv.new_empty((n, q_elems), dtype=fp8) if f8 else qkv.new_empty((n, q_elems))
            ko = qkv.new_empty((n, kv_elems))
            nr = n * (h_base + nkvh)
            qop, kop, kcp, vcp, lp = qo.data_ptr(), ko.data_ptr(), kc.data_ptr(), vc.data_ptr(), loc.data_ptr()
            lp64, lp32 = (lp, 0) if ld == i64 else (0, lp)
            kv_cap, ls = kc.shape[0], loc.stride(0)
            fn_idx = (is_d128 << 3) | (hr << 2) | 2 | f8
        if entry is None:
            entry = _get_qknorm_mod(di)
        lfn, fns, params, _argv, argv_addr, _ = entry
        _QK_PACK(params, 0, qp, qop, kop, pp64, pp32, csp, kcp, vcp, lp64, lp32, sq, nr, kv_cap, ls, eps_f, nqh, nkvh)
        lfn(fns[fn_idx], (nr + 3) >> 2, 128, 0, argv_addr)
        return qo, ko

    def forward_triton(
        self,
        qkv: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        kv_store: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        out = self._forward_cuda_fast(qkv, positions, cos_sin_cache, kv_store)
        return out if out is not None else self._forward_triton(qkv, positions, cos_sin_cache, kv_store)

    def _forward_triton(
        self,
        qkv: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        kv_store: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the Triton implementation without model-specific dispatch."""

        tokens = qkv.shape[0]
        d = self._head_dim
        fp8_kv = kv_store is not None and kv_store[0].dtype == torch.float8_e4m3fn
        q_out = torch.empty(
            tokens,
            self._num_q_heads * d,
            dtype=torch.float8_e4m3fn if fp8_kv else qkv.dtype,
            device=qkv.device,
        )
        k_out = torch.empty(
            tokens, self._num_kv_heads * d, dtype=qkv.dtype, device=qkv.device
        )
        has_kv = kv_store is not None
        heads = self._num_q_heads + self._num_kv_heads * (2 if has_kv else 1)
        n_rows = tokens * heads
        block_m, num_warps = _triton_config(n_rows)
        has_rope = positions is not None
        pdl = {"USE_PDL": True, "launch_pdl": True} if is_arch_support_pdl() else {}
        if has_rope:
            assert cos_sin_cache.is_contiguous() and positions.is_contiguous()
        if has_kv:
            k_cache, v_cache, cache_loc = kv_store
            assert k_cache.is_contiguous() and v_cache.is_contiguous()
            cache_loc = cache_loc.contiguous()
        _qk_rms_norm_fwd_kernel[(triton.cdiv(n_rows, block_m),)](
            qkv,
            q_out,
            k_out,
            positions if has_rope else qkv,
            cos_sin_cache if has_rope else qkv,
            k_cache if has_kv else qkv,
            v_cache if has_kv else qkv,
            cache_loc if has_kv else qkv,
            self._eps,
            qkv.stride(0),
            n_rows,
            k_cache.shape[0] if has_kv else 0,
            self._num_q_heads,
            self._num_kv_heads,
            d,
            triton.next_power_of_2(d),
            block_m,
            HAS_ROPE=has_rope,
            HAS_KV_STORE=has_kv,
            FP8_KV_STORE=fp8_kv,
            num_warps=num_warps,
            **pdl,
        )
        return q_out, k_out

    def _helion_eligible(
        self,
        qkv: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        kv_store: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> bool:
        from sglang.kernels.jit.utils.helion_runtime import helion_supported

        return (
            helion_supported(qkv)
            and (kv_store is None or kv_store[0].dtype == qkv.dtype)
            and qkv.shape[0] > 0
            and qkv.dtype == torch.bfloat16
            and qkv.dim() == 2
            and qkv.stride(-1) == 1
            and self._head_dim == 64
            and positions is not None
            and cos_sin_cache is not None
            and self.backend_eligible(
                KernelBackend.TRITON,
                qkv,
                positions,
                cos_sin_cache,
                kv_store,
            )
        )

    def forward_helion(
        self,
        qkv: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        kv_store: Optional[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run Helion behind the existing fused operation boundary."""

        from sglang.kernels.jit.utils.helion_runtime import (
            run_pinned_helion,
        )
        from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store_helion import (
            QK_NORM_CONFIGS,
            _qk_norm_helion_kernel,
        )

        if kv_store is None:
            k_cache = v_cache = cache_loc = None
        else:
            k_cache, v_cache, cache_loc = kv_store
        return run_pinned_helion(
            _qk_norm_helion_kernel,
            QK_NORM_CONFIGS,
            (
                qkv,
                positions,
                cos_sin_cache,
                k_cache,
                v_cache,
                cache_loc,
                self._eps,
                self._num_q_heads,
                self._num_kv_heads,
                self._head_dim,
            ),
            num_tokens=qkv.shape[0],
            launch_pdl=is_arch_support_pdl(),
        )


def tokens_of(qkv: torch.Tensor) -> int:
    return qkv.shape[0]
