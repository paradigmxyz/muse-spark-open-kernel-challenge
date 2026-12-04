"""Per-layer entry point of the fused Muse Spark verify attention."""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_STATE = {"ready": None}
_DRAFT_TOKENS = 8

_ENV = "SGLANG_MUSE_SPARK_FUSED_VERIFY_ATTN"
_ENV_XE = "SGLANG_MUSE_SPARK_FUSED_VERIFY_XE"


def _flash_attention_imports():
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.layers.cp.utils import is_cp_active
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    return FlashAttentionBackend, KVWriteLoc, is_cp_active


def fused_verify_buffers(backend, layer, forward_batch, imports=None, decline=None):
    """``(k_buffer, v_buffer, write_locations, page_table)`` of ``layer`` in a target-verify step of SGLang's FA3"""
    fail = decline or (lambda reason: None)
    FlashAttentionBackend, KVWriteLoc, is_cp_active = imports or _flash_attention_imports()
    if not isinstance(backend, FlashAttentionBackend):
        return fail("backend")
    checks = (
        ("mode", not forward_batch.forward_mode.is_target_verify()),
        ("fa", getattr(backend, "fa_impl_ver", None) != 3),
        ("kv", getattr(backend, "kv_cache_dtype_str", "auto") == "auto"
         or backend.kv_cache_dtype != torch.float8_e4m3fn or backend.kv_cache_is_mxfp8),
        ("branch", backend.topk > 1), ("page", backend.page_size != 1),
        ("mla", backend.use_mla), ("cross", layer.is_cross_attention),
        ("scale", layer.k_scale is not None or layer.v_scale is not None),
        ("shard", backend._kv_shard_pool is not None), ("skip", backend.fa_skip_kv_cache),
        ("cp", is_cp_active(forward_batch) or forward_batch.dcp_kv_mask is not None),
        ("ragged", getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None),
    )
    for reason, bad in checks:
        if bad:
            return fail(reason)
    metadata = backend.forward_metadata
    if metadata is None or metadata.swa_spec_metadata is not None:
        return fail("metadata")
    if backend.local_attn_builder is not None and backend.local_attn_builder.applies(layer, metadata):
        return fail("local")
    is_swa_layer = layer.sliding_window_size is not None and layer.sliding_window_size > -1
    write_loc = KVWriteLoc.for_layer(forward_batch, layer, swa_loc=metadata.swa_out_cache_loc)
    if backend.kv_index_translator.is_translating:


        if (not is_swa_layer or not getattr(write_loc, "physical", False)
                or getattr(backend.kv_index_translator, "defer_read_translate", False)):
            return fail("virtual")
    if is_swa_layer and backend.use_sliding_window_kv_pool:
        locations, page_table = write_loc.swa_loc, metadata.swa_page_table
    else:
        locations, page_table = write_loc.loc, metadata.page_table
    if locations is None or page_table is None:
        return fail("locations")
    k_buffer, v_buffer = backend.token_to_kv_pool.get_kv_buffer(layer.layer_id)
    return k_buffer, v_buffer, locations, page_table


def _ensure_ready() -> bool:
    """Compile the kernels once per process (outside graph capture). A failure disables the fused path."""
    device_index = torch.cuda.current_device()
    if _STATE["ready"] and _STATE.get("device_index") != device_index:
        return False
    if _STATE["ready"] is None:
        try:
            from sglang.kernels.ops.attention.muse_spark_verify import _host

            _host.init()
            _STATE["host"] = _host
            _STATE["ones"] = torch.ones((), dtype=torch.float32, device=torch.device("cuda", device_index))
            _STATE["device_index"] = device_index
            _STATE["ready"] = True
        except Exception as e:
            logger.warning("Muse Spark fused verify attention disabled: %s", e)
            _STATE["ready"] = False
            _STATE["error"] = f"{type(e).__name__}: {str(e)[:80]}"
    return _STATE["ready"]


class MuseSparkFusedVerifyAttention:
    """Fused verify attention for one layer; ``maybe_create`` returns None when the layer's geometry is unsupported."""

    def __init__(self, *, layer_id: int, window: int, rope_theta: float, sm_scale: float, qk_scale_factor: float):
        self.layer_id = layer_id
        self.window = window
        self.rope_theta = rope_theta
        self.sm_scale = sm_scale
        self.qk_scale_factor = qk_scale_factor

    @classmethod
    def maybe_create(cls, **kw) -> Optional["MuseSparkFusedVerifyAttention"]:
        """``_maybe_create`` plus the per-kind counts the MUSE_KERNELS startup line prints (status_parts)."""
        kind = "sliding" if kw.get("sliding_window") is not None else "full"
        op = cls._maybe_create(**kw)
        _COUNTS[kind][0 if op is not None else 1] += 1
        if op is None and kind not in _WHY:
            _WHY[kind] = _decline_reason(kind)
        return op

    @classmethod
    def _maybe_create(
        cls,
        *,
        layer_id: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        sliding_window: Optional[int],
        rope_theta: float,
        is_neox_style: bool,
        qk_norm_weightless: bool,
        o_norm_weightless: bool,
        use_o_gate: bool,
        eps: float,
        qk_scale_factor: float,
    ) -> Optional["MuseSparkFusedVerifyAttention"]:
        if sliding_window is None:
            return None
        if os.environ.get(_ENV, "1").lower() in ("0", "false", "no", "off"):
            return None
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
            return None



        if (num_heads, num_kv_heads, head_dim) != (16, 2, 64) or eps != 1e-5:
            return None
        if not (qk_norm_weightless and o_norm_weightless and use_o_gate):
            return None
        if sliding_window is not None:
            window = sliding_window + 1
            if not (window == 2048 and rope_theta > 0 and not is_neox_style):
                return None
            if os.environ.get(_ENV_XE, "1").lower() in ("0", "false", "no", "off"):
                return None
        elif rope_theta:
            return None
        else:
            window = 0

        try:
            from sglang.srt.runtime_context import get_disagg, get_exec

            if get_disagg().enable_pdmux or get_exec().overlap.enable_two_batch_overlap:
                return None
        except Exception:
            return None
        if not _ensure_ready():
            return None
        if not window and getattr(_STATE["host"], "_XD_MOD", True) is None:
            return None
        op = cls(layer_id=layer_id, window=window, rope_theta=float(rope_theta) if window else 0.0,
                 sm_scale=head_dim**-0.5, qk_scale_factor=qk_scale_factor)
        if window and not op._xe_ready():
            return None
        return op

    def _config(self, bs):
        return dict(batch=bs, q_len=_DRAFT_TOKENS, num_q_heads=16, num_kv_heads=2, head_dim=64, page_size=1,
                    window=self.window, rope_theta=self.rope_theta, qk_scale_factor=self.qk_scale_factor,
                    sm_scale=self.sm_scale, kv_scale=1.0)

    def _xe_ready(self) -> bool:
        """Sliding layers: compile and qualify XE once (RoPE bit check, no spills, a full call against SGLang's         chain; see _host.init_xe)."""
        host = _STATE["host"]
        if "xe" not in _STATE:
            _STATE["xe"] = host.init_xe(self._config(1))

            logger.warning("Muse Spark fused sliding verify attention (XE) %s: %s", "on" if _STATE["xe"] else "off",
                           host._XE_STATE["info"])
        return _STATE["xe"]

    def __call__(self, qkv: torch.Tensor, forward_batch, layer, backend, imports=None, **kw) -> Optional[torch.Tensor]:
        out = self._call(qkv, forward_batch, layer, backend, imports, **kw)
        _CALLS["sliding" if self.window else "full"][0 if out is not None else 1] += 1
        return out

    def _decline(self, reason):
        counts = _DECLINES["sliding" if self.window else "full"]
        counts[reason] = counts.get(reason, 0) + 1
        return None

    def _call(self, qkv: torch.Tensor, forward_batch, layer, backend, imports=None,
                 cos_sin_cache=None) -> Optional[torch.Tensor]:
        if qkv.device.index != _STATE.get("device_index"):
            return self._decline("device")
        bufs = fused_verify_buffers(backend, layer, forward_batch, imports, self._decline)
        if bufs is None:
            return None
        k_buf, v_buf, cache_loc, page_table = bufs
        bs = forward_batch.batch_size
        tokens = qkv.shape[0]
        for reason, bad in (
            ("draft", getattr(backend, "speculative_num_draft_tokens", None) != _DRAFT_TOKENS),
            ("tokens", tokens != bs * _DRAFT_TOKENS), ("qtype", qkv.dtype != torch.bfloat16),
            ("qshape", qkv.dim() != 2 or qkv.shape[1] != 2304), ("qlayout", not qkv.is_contiguous() or qkv.data_ptr() % 16),
        ):
            if bad:
                return self._decline(reason)
        rows = k_buf.shape[0]
        for buf in (k_buf, v_buf):
            if (buf.dtype != torch.float8_e4m3fn or tuple(buf.shape) != (rows, 2, 64)
                    or buf.stride()[-2:] != (64, 1) or buf.stride(0) < 128 or buf.stride(0) >= 2**31 or buf.stride(0) % 16 or buf.data_ptr() % 16
                    or (not self.window and not buf.is_contiguous())):
                return self._decline("cache")
        if (
            page_table.dim() != 2
            or page_table.dtype != torch.int32
            or page_table.shape[0] != bs
            or page_table.stride(1) != 1 or page_table.stride(0) < page_table.shape[1]
            or (not self.window and not page_table.is_contiguous())
            or cache_loc.dim() != 1 or cache_loc.dtype != torch.int64
            or cache_loc.shape[0] != tokens
            or not cache_loc.is_contiguous()
        ):
            return self._decline("table")
        seq_lens = forward_batch.seq_lens
        if (seq_lens.dim() != 1 or seq_lens.dtype not in ((torch.int32, torch.int64) if self.window else (torch.int32,))
                or not seq_lens.is_contiguous() or seq_lens.shape[0] != bs):
            return self._decline("seq")
        positions = forward_batch.positions
        if self.window and bs not in getattr(getattr(_STATE["host"], "_XE_MODULE", None), "batches", {1}):
            return self._decline("batch")
        if self.window and (
            cos_sin_cache is None
            or cos_sin_cache.dtype != torch.float32
            or cos_sin_cache.device != qkv.device
            or cos_sin_cache.dim() != 2
            or cos_sin_cache.shape[1] != 64
            or not cos_sin_cache.is_contiguous()
            or positions is None
            or positions.dtype != torch.int64
            or positions.device != qkv.device
            or positions.numel() != tokens
            or not positions.is_contiguous()
        ):
            return self._decline("rope/pos")
        ones = _STATE["ones"]
        data = dict(
            config=self._config(bs),
            qkv=qkv.view(bs, _DRAFT_TOKENS, 2304),
            positions=positions,
            cos_sin_cache=cos_sin_cache,
            cache_loc=cache_loc,
            seq_lens=seq_lens,
            k_cache=k_buf.view(rows, 1, 2, 64),
            v_cache=v_buf.view(rows, 1, 2, 64),
            k_scale=ones,
            v_scale=ones,
            page_table=page_table,
        )
        out = _STATE["host"].kernel_fn(data)
        if out is None:
            return self._decline("host")
        return out.view(tokens, 1024)



_COUNTS = {"full": [0, 0], "sliding": [0, 0]}
_CALLS = {"full": [0, 0], "sliding": [0, 0]}
_WHY = {}
_DECLINES = {"full": {}, "sliding": {}}


def _decline_reason(kind: str) -> str:
    if kind == "full":
        return "not installed (byte budget)"

    if os.environ.get(_ENV, "1").lower() in ("0", "false", "no", "off"):
        return "env"
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return "device"
    if _STATE.get("ready") is False:
        return "init " + _STATE.get("error", "")
    host = _STATE.get("host")
    if kind == "full" and getattr(host, "_XD_MOD", True) is None:
        return "init " + (getattr(host, "_XD_SOURCE_LOG", "") or " ".join(getattr(host, "_XD_ERR", [])))[:600]
    if kind == "sliding":
        if not hasattr(MuseSparkFusedVerifyAttention, "_xe_ready"):
            return "not in this patch"
        env_xe = globals().get("_ENV_XE")
        if env_xe and os.environ.get(env_xe, "1").lower() in ("0", "false", "no", "off"):
            return "env"
        if _STATE.get("xe") is False:
            host = _STATE.get("host")
            return "self-check: " + (getattr(host, "_XE_STATE", {}).get("summary") or getattr(host, "_XE_STATE", {}).get("info", "") if host else "")[:300]
    return "precondition"


def status_parts() -> list:
    """Fields xd=... and xe=... of the MUSE_KERNELS line."""
    parts = []
    for name, kind in (("xd", "full"), ("xe", "sliding")):
        made, skipped = _COUNTS[kind]
        fused, back = _CALLS[kind]
        if made == 0:
            parts.append(f"{name}=off({_WHY.get(kind, 'no layer')})")
        else:
            rung = _rung_text(kind)
            declines = _DECLINES[kind]
            if declines:
                rung = "; decline " + ",".join(f"{k}:{v}" for k, v in declines.items()) + rung
            parts.append(f"{name}=on({made}/{made + skipped} layers, calls {fused} fused/{back} stock{rung})")
    return parts


def _rung_text(kind: str) -> str:
    """V6: '; rungs ...' when the kernel runs from a ladder rung other than plain NVRTC (muse_spark_nvrtc)."""
    host = _STATE.get("host")
    if kind == "full":
        notes = getattr(host, "_XD_SOURCE_LOG", "") or " ".join(getattr(host, "_XD_ERR", []))
    else:
        mod = getattr(host, "_XE_MODULE", None)
        selection = getattr(mod, "selection", "")
        notes = selection or getattr(mod, "rung", "")
        qualification = getattr(mod, "qualification", "")
        if qualification:
            return f"; qual {qualification[:140]}; rungs {notes[:300]}"
    return f"; rungs {notes[:600 if kind == 'full' else 300]}" if notes else ""
