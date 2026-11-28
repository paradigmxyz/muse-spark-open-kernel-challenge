"""Small, torch-native layer primitives used by the Muse Spark model."""

from __future__ import annotations

import ctypes
import enum
import math
import struct
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F
from torch import nn

from sglang.srt.distributed import divide
from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    LinearParallelGroup,
    resolve_linear_parallel_group,
)
from sglang.srt.utils import is_cpu

_is_cpu = is_cpu()
_is_compiling = torch.compiler.is_compiling
_bf16 = torch.bfloat16
_RMS_PACK = struct.Struct("<3Qif").pack_into
_RMS_MODS = {}
_RMS_CAPS = {}
# rmsnorm_<H>_<WMODE>: RMSNorm of bf16 rows of width H, one 256-thread CTA per
# row (grid-stride), FP32 sum of squares, one bf16 rounding of x * rstd * w.
# WMODE: 0 = no weight, 1 = bf16 weight, 2 = FP32 weight.
_RMS_CUDA_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
struct RMSParams {
  const u16* x;  // [M, H] bf16
  const void* w;
  u16* out;
  int M;
  float eps;
};

template <int H, int WMODE>
__device__ __forceinline__ void rmsnorm_impl(RMSParams p) {
  constexpr int NVEC = H / (256 * 8);  // 8-element vectors per thread
  const int tid = (int)threadIdx.x, lane = tid & 31, wid = tid >> 5;
  // The weight is loaded once, before the PDL wait (it does not depend on the previous kernel).
  float wf[NVEC][8];
  if constexpr (WMODE == 1) {
    const uint4* wp = reinterpret_cast<const uint4*>(p.w);
#pragma unroll
    for (int v = 0; v < NVEC; ++v) {
      uint4 wv = __ldg(wp + v * 256 + tid);
      u32 ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        asm("cvt.f32.bf16 %0, %1;" : "=f"(wf[v][2 * j]) : "h"((u16)(ws[j] & 0xffffu)));
        asm("cvt.f32.bf16 %0, %1;" : "=f"(wf[v][2 * j + 1]) : "h"((u16)(ws[j] >> 16)));
      }
    }
  } else if constexpr (WMODE == 2) {
    const float4* wp = reinterpret_cast<const float4*>(p.w);
#pragma unroll
    for (int v = 0; v < NVEC; ++v) {
      float4 w0 = __ldg(wp + (v * 256 + tid) * 2);
      float4 w1 = __ldg(wp + (v * 256 + tid) * 2 + 1);
      wf[v][0] = w0.x;
      wf[v][1] = w0.y;
      wf[v][2] = w0.z;
      wf[v][3] = w0.w;
      wf[v][4] = w1.x;
      wf[v][5] = w1.y;
      wf[v][6] = w1.z;
      wf[v][7] = w1.w;
    }
  }
  __shared__ float s_sum[8], s_rstd;
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
  for (int row = (int)blockIdx.x; row < p.M; row += (int)gridDim.x) {
    const uint4* xp = reinterpret_cast<const uint4*>(p.x + (size_t)row * H);
    uint4 xv[NVEC];
#pragma unroll
    for (int v = 0; v < NVEC; ++v) xv[v] = __ldg(xp + v * 256 + tid);
    float xf[NVEC][8], sq = 0.0f;
#pragma unroll
    for (int v = 0; v < NVEC; ++v) {
      u32 xs[4] = {xv[v].x, xv[v].y, xv[v].z, xv[v].w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float f0, f1;
        asm("cvt.f32.bf16 %0, %1;" : "=f"(f0) : "h"((u16)(xs[j] & 0xffffu)));
        asm("cvt.f32.bf16 %0, %1;" : "=f"(f1) : "h"((u16)(xs[j] >> 16)));
        xf[v][2 * j] = f0;
        xf[v][2 * j + 1] = f1;
        sq += f0 * f0 + f1 * f1;
      }
    }
    // Block sum of squares: warp shuffle, then the 8 warp sums in warp 0.
#pragma unroll
    for (int m = 16; m >= 1; m >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, m);
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (wid == 0) {
      float tot = (lane < 8) ? s_sum[lane] : 0.0f;
#pragma unroll
      for (int m = 4; m >= 1; m >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, m);
      if (lane == 0) asm("rsqrt.approx.f32 %0, %1;" : "=f"(s_rstd) : "f"(tot * (1.0f / (float)H) + p.eps));
    }
    __syncthreads();
    const float rstd = s_rstd;
    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)row * H);
#pragma unroll
    for (int v = 0; v < NVEC; ++v) {
      u32 os[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float y0 = xf[v][2 * j] * rstd, y1 = xf[v][2 * j + 1] * rstd;
        if constexpr (WMODE != 0) {
          y0 *= wf[v][2 * j];
          y1 *= wf[v][2 * j + 1];
        }
        asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(os[j]) : "f"(y0), "f"(y1));
      }
      uint4 ov{os[0], os[1], os[2], os[3]};
      op[v * 256 + tid] = ov;
    }
  }
#if __CUDA_ARCH__ >= 900
  __syncthreads();
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

#define RMS_INST(H, WM) \
  extern "C" __global__ void rmsnorm_##H##_##WM(RMSParams p) { rmsnorm_impl<H, WM>(p); }
RMS_INST(4096, 0)
RMS_INST(4096, 1)
RMS_INST(4096, 2)
RMS_INST(8192, 0)
RMS_INST(8192, 1)
RMS_INST(8192, 2)
"""
def _rmsnorm_cap_ok(di: int) -> bool:
    ok = _RMS_CAPS.get(di)
    if ok is None:
        ok = torch.version.cuda is not None and torch.cuda.get_device_capability(di)[0] >= 8
        _RMS_CAPS[di] = ok
    return ok
def _get_rmsnorm_mod(di: int):
    entry = _RMS_MODS.get(di)
    if entry is None:
        from sglang.srt.layers.muse_spark.muse_spark_fp4_moe_stream_kernel import _Cuda
        with torch.cuda.device(di):
            mod = _Cuda(_RMS_CUDA_SRC)
            fns = {(h, wm): mod.func(f"rmsnorm_{h}_{wm}", 0) for h in (4096, 8192) for wm in (0, 1, 2)}
        max_grid = min(65535, torch.cuda.get_device_properties(di).multi_processor_count * 4)
        params = (ctypes.c_uint64 * 4)()  # the 32-byte RMSParams, filled by _RMS_PACK
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        entry = (mod.launch_pdl, max_grid, fns, params, argv, ctypes.addressof(argv))
        _RMS_MODS[di] = entry
    return entry


class GainCenterType(enum.Enum):
    ONE = "one"
    ZERO = "zero"
    INVERSE_RESIDUAL_INDEX = "inverse_residual_index"
    INVERSE_RESIDUAL_INDEX_V2 = "inverse_residual_index_v2"
    INVERSE_SQRT_RESIDUAL_INDEX = "inverse_sqrt_residual_index"
    INVERSE_SQRT_LAYERS = "inverse_sqrt_layers"


def calculate_gain_center(
    gain_center_type: str, residual_id: int, n_layers: Optional[int] = None
) -> float:
    gain_center = GainCenterType(gain_center_type)
    if gain_center == GainCenterType.ONE:
        return 1.0
    if gain_center == GainCenterType.ZERO:
        return 0.0
    if gain_center == GainCenterType.INVERSE_RESIDUAL_INDEX:
        return 1.0 / (2.0 * math.ceil(residual_id / 2.0))
    if gain_center == GainCenterType.INVERSE_RESIDUAL_INDEX_V2:
        return 1.0 / (residual_id + 1.0)
    if gain_center == GainCenterType.INVERSE_SQRT_RESIDUAL_INDEX:
        return 1.0 / math.sqrt(2.0 * math.ceil(residual_id / 2.0))
    if gain_center == GainCenterType.INVERSE_SQRT_LAYERS:
        if n_layers is None:
            raise ValueError("n_layers is required for inverse_sqrt_layers")
        return 1.0 / math.sqrt(n_layers)
    raise ValueError(f"Unknown gain_center_type: {gain_center_type}")


class MuseSpark1xRMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        has_weight: bool = True,
        is_post_norm: bool = False,
        zero_centered_gamma: bool = False,
        post_norm_gain_center_type: str = "one",
        output_norm_gain_center_type: str = "zero",
        residual_id: Optional[int] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.has_weight = has_weight
        self.zero_centered_gamma = zero_centered_gamma
        self.weight = nn.Parameter(torch.empty(hidden_size)) if has_weight else None
        # object.__setattr__ so this inference-only cache never registers as a
        # second Parameter; filled by precompute_effective_weight() after load.
        object.__setattr__(self, "_frozen_weight", None)
        object.__setattr__(self, "_fi_cache", None)
        self.gain_center = 1.0
        if residual_id is not None and is_post_norm:
            self.gain_center = calculate_gain_center(
                post_norm_gain_center_type, residual_id
            )
        elif residual_id == -1:
            self.gain_center = calculate_gain_center(
                output_norm_gain_center_type, residual_id
            )

    def _get_effective_weight(self) -> Optional[torch.Tensor]:
        if self.weight is None or not self.zero_centered_gamma:
            return self.weight
        if self._frozen_weight is not None:
            return self._frozen_weight
        return self.weight + self.gain_center

    def _inspect_weight(self, w: Optional[torch.Tensor]) -> Tuple[int, int, int]:
        if w is None:
            return 0, 0, -1
        if w.is_cuda and w.is_contiguous() and w.numel() == self.hidden_size and ((ptr := w.data_ptr()) & 15) == 0:
            dt = w.dtype
            if dt == torch.bfloat16:
                return 1, ptr, w.device.index
            if dt == torch.float32:
                return 2, ptr, w.device.index
        return -1, 0, -1

    @torch.no_grad()
    def precompute_effective_weight(self) -> None:
        if self.weight is not None and self.zero_centered_gamma:
            object.__setattr__(
                self, "_frozen_weight", (self.weight + self.gain_center).detach()
            )
        object.__setattr__(self, "_fi_cache", None)
        if not _is_cpu and self.weight is not None and self.weight.is_cuda and self.hidden_size in (4096, 8192) and not torch.cuda.is_current_stream_capturing():
            di = self.weight.device.index
            if _rmsnorm_cap_ok(di):
                _get_rmsnorm_mod(di)

    def __call__(self, x: torch.Tensor, *a, **kw):
        if not a and not kw and not self._forward_hooks and not self._forward_pre_hooks:
            return self.forward(x)
        return super().__call__(x, *a, **kw)

    def _build_fi_cache(self, di: int, h: int):
        if not _rmsnorm_cap_ok(di):
            return None
        entry = _RMS_MODS.get(di)
        if entry is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            entry = _get_rmsnorm_mod(di)
        eff_w = self._get_effective_weight()
        w_mode, w_ptr, w_dev = self._inspect_weight(eff_w)
        if not (w_mode == 0 or (w_mode > 0 and w_dev == di)):
            return None
        launch_fn, max_grid, fns, params, _argv, argv_addr = entry
        w_obj = self._frozen_weight if self.zero_centered_gamma else self.weight
        w_ver = 0 if w_obj is None else w_obj._version
        c = (di, w_ver, launch_fn, max_grid, fns[(h, w_mode)], params, argv_addr, w_ptr, self.eps)
        if w_obj is not None or self.weight is None:
            object.__setattr__(self, "_fi_cache", c)
        return c, eff_w

    def _launch_config(self, di: int, h: int):
        """``(config, weight)`` for the CUDA kernel on device ``di``, or None: the cached config
        while the weight is unchanged, else a rebuilt one (``weight`` keeps a temporary
        effective weight alive until the launch)."""
        c = self._fi_cache
        if c is not None:
            c_di, c_ver, _, _, _, _, _, w_ptr, eps_f = c
            w_obj = self._frozen_weight if self.zero_centered_gamma else self.weight
            if c_di == di and eps_f == self.eps and ((w_obj is None and self.weight is None and c_ver == 0) or (w_obj is not None and w_obj._version == c_ver and w_obj.data_ptr() == w_ptr)):
                return c, None
        return self._build_fi_cache(di, h)

    def forward_into(self, x: torch.Tensor, out_ptr: int, M: int) -> bool:
        """Write RMSNorm output for contiguous BF16 (M, H) CUDA tensor `x` into `out_ptr`."""
        h = self.hidden_size
        if (
            _is_cpu
            or type(self) is not MuseSpark1xRMSNorm
            or M <= 0
            or (out_ptr & 15) != 0
            or (h != 4096 and h != 8192)
            or (di := x.get_device()) < 0
            or x.dtype != _bf16
            or x.shape != (M, h)
            or not x.is_contiguous()
            or _is_compiling()
            or ((x_ptr := x.data_ptr()) & 15) != 0
        ):
            return False
        if (res := self._launch_config(di, h)) is None:
            return False
        (_, _, launch_fn, max_grid, fn, params, argv_addr, w_ptr, eps_f), _w_keep = res
        _RMS_PACK(params, 0, x_ptr, w_ptr, out_ptr, M, eps_f)
        launch_fn(fn, M if M < max_grid else max_grid, 256, 0, argv_addr)
        return True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x
        dtype = x.dtype
        h = self.hidden_size
        if (not _is_cpu and type(self) is MuseSpark1xRMSNorm and (h == 4096 or h == 8192)
            and (di := x.get_device()) >= 0 and x.dtype == _bf16 and x.ndim >= 1 and x.size(-1) == h
            and x.is_contiguous() and not _is_compiling() and ((x_ptr := x.data_ptr()) & 15) == 0
        ) and (res := self._launch_config(di, h)) is not None:
            (_, _, launch_fn, max_grid, fn, params, argv_addr, w_ptr, eps_f), _w_keep = res
            M = x.numel() // h
            out = x.new_empty(x.shape)
            _RMS_PACK(params, 0, x_ptr, w_ptr, out.data_ptr(), M, eps_f)
            launch_fn(fn, M if M < max_grid else max_grid, 256, 0, argv_addr)
            return out
        weight = self._get_effective_weight()
        if (
            _is_cpu
            and x.dtype in (torch.bfloat16, torch.float16)
            and (weight is None or weight.dtype == x.dtype)
        ):
            x_2d = x.reshape(-1, self.hidden_size)
            output = (
                torch.ops.sgl_kernel.l2norm_cpu(x_2d, self.eps)
                if weight is None
                else torch.ops.sgl_kernel.rmsnorm_cpu(x_2d, weight, self.eps)
            )
            return output.reshape(x.shape)
        return F.rms_norm(x, (self.hidden_size,), weight, self.eps).to(dtype)


class MuseSpark1xRMSNormWithInputScale(MuseSpark1xRMSNorm):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() == 0:
            return x
        dtype = x.dtype
        weight = self._get_effective_weight()
        if weight is not None:
            x = weight * x
        if _is_cpu and x.dtype in (torch.bfloat16, torch.float16):
            return torch.ops.sgl_kernel.l2norm_cpu(
                x.reshape(-1, self.hidden_size), self.eps
            ).reshape(x.shape)
        return F.rms_norm(x, (self.hidden_size,), None, self.eps).to(dtype)


class MuseSpark1xResidualConnection(nn.Module):
    def forward(self, stream: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        return stream + branch.to(stream.dtype)


class MuseSpark1xNormPreservingResidualConnection(nn.Module):
    """Training-compatible gated residual implemented only with torch ops."""

    def __init__(
        self,
        dim: int,
        temperature: float = 0.3,
        channel_wise: bool = True,
        use_stream_gate: bool = True,
        eps: float = 1e-3,
    ):
        super().__init__()
        self.temperature = temperature
        self.use_stream_gate = use_stream_gate
        self.eps = eps
        self.gate = nn.Parameter(torch.empty(dim if channel_wise else 1))
        self.register_buffer("_alpha", None, persistent=False)
        self.register_buffer("_beta", None, persistent=False)

    def _coefficients(
        self, w: torch.Tensor
    ) -> Tuple[Union[torch.Tensor, float], torch.Tensor]:
        beta = torch.sigmoid(w)
        if not self.use_stream_gate:
            return 1.0, beta
        alpha_sq = torch.sigmoid(-w) * (1.0 + beta)
        return torch.sqrt(torch.clamp(alpha_sq, min=self.eps)), beta

    def precompute_coefficients(self) -> None:
        with torch.no_grad():
            alpha, beta = self._coefficients(
                self.gate.view(1, -1).float() / self.temperature
            )
            self._alpha = (
                alpha if isinstance(alpha, torch.Tensor) else torch.tensor(alpha)
            )
            self._beta = beta

    def forward(self, stream: torch.Tensor, branch: torch.Tensor) -> torch.Tensor:
        if stream.numel() == 0:
            return stream
        if self._alpha is None:
            alpha, beta = self._coefficients(
                self.gate.view(1, -1).float() / self.temperature
            )
        else:
            alpha, beta = self._alpha, self._beta
        return (alpha * stream + beta * branch.to(stream.dtype)).to(stream.dtype)


class QKVOGateParallelLinear(ColumnParallelLinear):
    """Tensor-parallel Q/K/V projection with one additional query-sized gate."""

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: Optional[int] = None,
        bias: bool = False,
        prefix: str = "",
        parallel_group: LinearParallelGroup = "attn_tp",
    ):
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        _, tp_size = resolve_linear_parallel_group(parallel_group)
        self.num_heads = divide(total_num_heads, tp_size)
        if tp_size >= total_num_kv_heads:
            self.num_kv_heads = 1
            self.num_kv_head_replicas = divide(tp_size, total_num_kv_heads)
        else:
            self.num_kv_heads = divide(total_num_kv_heads, tp_size)
            self.num_kv_head_replicas = 1
        self.q_proj_shard_size = self.num_heads * head_size
        self.kv_proj_shard_size = self.num_kv_heads * head_size
        self.g_proj_shard_size = self.q_proj_shard_size
        local = (
            self.q_proj_shard_size
            + 2 * self.kv_proj_shard_size
            + self.g_proj_shard_size
        )
        super().__init__(
            input_size=hidden_size,
            output_size=local * tp_size,
            bias=bias,
            gather_output=False,
            quant_config=None,
            prefix=prefix,
            parallel_group=parallel_group,
        )

    def weight_loader(
        self,
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: Optional[str] = None,
    ):
        if loaded_shard_id not in ("q", "k", "v", "g"):
            raise ValueError(f"Unsupported QKV gate shard: {loaded_shard_id}")
        sizes = {
            "q": self.q_proj_shard_size,
            "k": self.kv_proj_shard_size,
            "v": self.kv_proj_shard_size,
            "g": self.g_proj_shard_size,
        }
        offsets = {
            "q": 0,
            "k": self.q_proj_shard_size,
            "v": self.q_proj_shard_size + self.kv_proj_shard_size,
            "g": self.q_proj_shard_size + 2 * self.kv_proj_shard_size,
        }
        output_dim = getattr(param, "output_dim", 0)
        tp_rank, _ = get_group_rank_size(self.tp_group)
        shard_size = sizes[loaded_shard_id]
        param_data = param.data.narrow(output_dim, offsets[loaded_shard_id], shard_size)
        if loaded_shard_id in ("q", "g"):
            start = tp_rank * shard_size
        else:
            start = (tp_rank // self.num_kv_head_replicas) * shard_size
        if _is_cpu:
            # Unaligned CPU TP pads the head count, so the parameter is wider
            # than the checkpoint tensor and a plain narrow runs off its end.
            from sglang.srt.model_loader.weight_utils import (
                narrow_padded_param_and_loaded_weight,
            )

            param_data, loaded_weight = narrow_padded_param_and_loaded_weight(
                param_data, loaded_weight, 0, start, output_dim, shard_size
            )
        else:
            loaded_weight = loaded_weight.narrow(output_dim, start, shard_size)
        param_data.copy_(loaded_weight)
