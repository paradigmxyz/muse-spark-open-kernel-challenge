"""One-kernel decode / verify attention for MuseSpark1xAttention on the FA3 backend.

On a decode step or a fixed-width speculative verify step, the stock chain
(FusedQKNorm, FP8 KV store, FP8 query cast, FA3, RMS-norm gate) becomes one
launch of ``sglang.kernels.ops.attention.muse_spark_gated_attention``, reading
the same FA3 metadata (page tables, cache lengths, SWA write locations). Any
step it does not cover returns None and the caller runs the stock chain.

The kernel is armed once per process, after weight loading: it is compiled and
checked against an FP32 reference of the stock chain on synthetic caches; a
failure leaves every layer on the stock path.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence

import torch

from sglang.kernels.ops.attention import muse_spark_gated_attention as gated_op
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.layers.rotary_embedding import RotaryEmbedding
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_parallel, get_server_args
from sglang.srt.utils.common import get_device_capability, is_cuda

logger = logging.getLogger(__name__)

# None until arm_fused_decode_attention ran; then whether the self-check passed.
_armed: Optional[bool] = None
_arm_summary = ""
_first_call_logged = False
_fallbacks_logged: set = set()


class MuseSparkFusedDecodeAttention:
    """Fused gated attention for one layer's decode / verify steps, or None to fall back."""

    def __init__(
        self,
        *,
        attn: RadixAttention,
        rotary_emb: Optional[RotaryEmbedding],
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        eps: float,
    ):
        self._attn = attn
        self.rotary_emb = rotary_emb
        self._num_heads = num_heads
        self._num_kv_heads = num_kv_heads
        # FA3's window_size = (sliding_window_size, 0): the query plus that many keys before it.
        self.window = attn.sliding_window_size + 1 if attn.sliding_window_size >= 0 else 0
        plain_rope = rotary_emb is None or (
            type(rotary_emb) is RotaryEmbedding
            and not rotary_emb.is_neox_style
            and rotary_emb.rotary_dim == head_dim
            and rotary_emb.position_start == 0
        )
        self.supported = (
            is_cuda()
            and get_device_capability()[0] == 9
            and head_dim == gated_op.HEAD_DIM
            and num_kv_heads % 2 == 0
            and num_heads == 8 * num_kv_heads
            and eps == 1e-5
            and plain_rope
            and not attn.logit_cap
            and not attn.is_cross_attention
            and attn.attn_type == AttentionType.DECODER
        )
        _STATUS["constructed"] += 1
        if self.supported:
            _STATUS["supported"] += 1
        elif not _STATUS["unsupported"]:
            failed = [
                name
                for name, ok in (
                    ("cuda", is_cuda()),
                    ("sm90", get_device_capability()[0] == 9),
                    (f"head_dim {head_dim}", head_dim == gated_op.HEAD_DIM),
                    (f"kv_heads {num_kv_heads}", num_kv_heads % 2 == 0),
                    (f"heads {num_heads}/{num_kv_heads}", num_heads == 8 * num_kv_heads),
                    (f"eps {eps}", eps == 1e-5),
                    (f"rope {type(rotary_emb).__name__}", plain_rope),
                    ("logit_cap", not attn.logit_cap),
                    ("cross", not attn.is_cross_attention),
                    ("type", attn.attn_type == AttentionType.DECODER),
                )
                if not ok
            ]
            _STATUS["unsupported"] = ",".join(failed)

    def __call__(
        self, qkv: torch.Tensor, positions: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[torch.Tensor]:
        mode = forward_batch.forward_mode
        if mode.is_target_verify() or mode.is_decode():
            _STATUS["calls"] += 1
        if not (
            mode.is_target_verify()
            or (mode.is_decode() and forward_batch.spec_info is None)
        ):
            return None
        if not self.supported:
            return None
        if not _armed:
            # Repeated where graph capture logs it: the load-time line may be cut from long logs.
            _log_fallback(f"disabled: {_arm_summary or 'not armed'}")
            return None
        args = self._launch_args(qkv, positions, forward_batch)
        if isinstance(args, str):
            _log_fallback(args)
            return None
        try:
            out = gated_op.muse_spark_gated_attention(**args)
        except Exception as e:  # a launch check failed: keep serving on the stock path
            _disable(f"launch failed ({_short_error(e)})")
            return None
        _log_first_call(mode, args)
        return out

    def _launch_args(self, qkv, positions, forward_batch):
        """Keyword arguments of the fused op for this step, or the reason it is not covered."""
        # Imported here: the FA3 backend module pulls in sgl_kernel's FA3 build.
        from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
        from sglang.srt.layers.attention.kv_shard_hooks import get_kv_shard_pool

        attn = self._attn
        backend = get_attn_backend()
        if type(backend) is not FlashAttentionBackend or backend.fa_impl_ver != 3:
            return "attention backend is not FA3"
        if (
            backend.use_mla
            or backend.kv_cache_dtype != torch.float8_e4m3fn
            or backend.kv_cache_is_mxfp8
            or backend.kv_index_translator.is_translating
            or get_kv_shard_pool(backend.token_to_kv_pool) is not None
            or backend.fa_skip_kv_cache
            or backend.is_prefill_aware_swa
            or backend.local_attn_builder is not None
            or backend.topk > 1
            or backend.page_size & (backend.page_size - 1)
        ):
            return "FA3 configuration (KV layout, spec tree or local attention)"
        if is_cp_active(forward_batch) or forward_batch.dcp_kv_mask is not None:
            return "context parallel"
        if attn.k_scale is not None or attn.v_scale is not None:
            return "KV cache scales"
        metadata = backend.forward_metadata
        if metadata is None or metadata.swa_spec_metadata is not None:
            return "FA3 metadata"
        if forward_batch.forward_mode.is_target_verify():
            if getattr(forward_batch.spec_info, "ragged_verify_layout", None) is not None:
                return "ragged verify"
            q_len = metadata.max_seq_len_q
        else:
            q_len = 1
        cache_seqlens = metadata.cache_seqlens_int32
        batch = cache_seqlens.shape[0]
        num_tokens = qkv.shape[0]
        if q_len not in gated_op.SUPPORTED_Q_LENS or num_tokens != batch * q_len:
            return f"q_len {q_len} or token count"
        if batch > gated_op.MAX_BATCH:
            return "batch too large"

        if attn.sliding_window_size >= 0 and backend.use_sliding_window_kv_pool:
            page_table = metadata.swa_page_table
            cache_loc = metadata.swa_out_cache_loc
        else:
            page_table = metadata.page_table
            cache_loc = forward_batch.out_cache_loc
        if page_table is None or cache_loc is None or cache_loc.shape[0] < num_tokens:
            return "page table / write locations"
        cache_loc = cache_loc[:num_tokens]
        if cache_loc.dtype != torch.int64:
            cache_loc = cache_loc.long()
        if (
            page_table.dtype != torch.int32
            or page_table.dim() != 2
            or page_table.shape[0] != batch
            or not page_table.is_contiguous()
            or positions.dtype != torch.int64
            or positions.dim() != 1
            or positions.shape[0] != num_tokens
            or not positions.is_contiguous()
            or not cache_loc.is_contiguous()
            or cache_seqlens.dtype != torch.int32
            or not cache_seqlens.is_contiguous()
        ):
            return "metadata layout"

        width = self._num_kv_heads * gated_op.HEAD_DIM
        k_cache, v_cache = backend.token_to_kv_pool.get_kv_buffer(attn.layer_id)
        for cache in (k_cache, v_cache):
            if (
                cache.element_size() != 1
                or cache.dim() != 3
                or cache.shape[1:] != (self._num_kv_heads, gated_op.HEAD_DIM)
                or cache.stride() != (width, gated_op.HEAD_DIM, 1)
            ):
                return "KV cache layout"
        if (
            qkv.dtype != torch.bfloat16
            or qkv.dim() != 2
            or qkv.shape[1] != 2 * (self._num_heads + self._num_kv_heads) * gated_op.HEAD_DIM
            or qkv.stride(1) != 1
            or qkv.stride(0) % 8
            or qkv.data_ptr() % 16
        ):
            return "qkv layout"
        device = qkv.device
        if not gated_op.is_prepared(device):
            return "buffers not prepared"
        # RoPE reads the stock table directly, as FusedQKNorm does.
        cos_sin = self.rotary_emb.cos_sin_cache if self.rotary_emb is not None else None
        if cos_sin is not None and (
            cos_sin.dtype != torch.float32
            or cos_sin.dim() != 2
            or cos_sin.shape[1] != gated_op.HEAD_DIM
            or not cos_sin.is_contiguous()
            or cos_sin.device != device
        ):
            return "RoPE table layout"
        rows = gated_op.workspace_rows_needed(
            batch, self._num_kv_heads, q_len, self.window, page_table.shape[1], backend.page_size, device
        )
        if rows > gated_op.workspace_rows():
            return "workspace too small"
        return dict(
            qkv=qkv,
            positions=positions,
            cache_seqlens=cache_seqlens,
            cache_loc=cache_loc,
            k_cache=k_cache.view(torch.uint8).view(-1, width),
            v_cache=v_cache.view(torch.uint8).view(-1, width),
            page_table=page_table,
            q_len=q_len,
            num_q_heads=self._num_heads,
            num_kv_heads=self._num_kv_heads,
            page_size=backend.page_size,
            window=self.window,
            cos_sin_cache=cos_sin,
            softmax_scale=attn.scaling,
        )


_STATUS = {"constructed": 0, "supported": 0, "unsupported": "", "calls": 0}


def fused_decode_attention_status() -> str:
    """One line for the late startup log: why the fused path is or is not serving steps."""
    return (
        f"layers {_STATUS['constructed']}, supported {_STATUS['supported']}"
        f"{' (' + _STATUS['unsupported'] + ')' if _STATUS['unsupported'] else ''}, "
        f"armed {_armed} ({_arm_summary}), decode/verify calls {_STATUS['calls']}"
    )


def arm_fused_decode_attention(layers: Sequence[MuseSparkFusedDecodeAttention]) -> None:
    """Compile and self-check the fused kernel once per process (outside graph capture)."""
    global _armed, _arm_summary
    layers = [layer for layer in layers if layer.supported]
    if _armed is not None or not layers:
        return
    server_args = get_server_args()
    if server_args.enable_pdmux or server_args.enable_two_batch_overlap:
        # The kernel's persistent workspace assumes one attention launch in flight at a time.
        _armed, _arm_summary = False, "PD multiplexing / two-batch overlap"
        return
    device = torch.device("cuda", torch.cuda.current_device())
    # The sliding cases rotate with the model's own RoPE table when it has one.
    tables = [layer.rotary_emb.cos_sin_cache for layer in layers if layer.rotary_emb is not None]
    check_window = max(layer.window for layer in layers) or 2048
    try:
        gated_op.prepare(device)
        _armed, _arm_summary = gated_op.self_check(
            device, cos_sin_cache=tables[0] if tables else None, window=check_window
        )
    except Exception as e:
        _armed, _arm_summary = False, _short_error(e)
    torch.cuda.empty_cache()
    if _armed:
        if get_parallel().tp_rank == 0:
            logger.info("Muse Spark fused decode attention armed (self-check: %s)", _arm_summary)
    else:
        logger.warning("Muse Spark fused decode attention disabled: self-check failed: %s", _arm_summary)


def _short_error(e: Exception) -> str:
    """The head of an exception message plus its error lines (a JIT build failure carries the whole log)."""
    text = f"{type(e).__name__}: {e}"
    errors = [line.strip()[:300] for line in text.splitlines()[1:] if "error" in line.lower()]
    return " | ".join([text.splitlines()[0][:300]] + errors[:8]) if text else type(e).__name__


def _disable(reason: str) -> None:
    global _armed
    _armed = False
    logger.warning("Muse Spark fused decode attention disabled: %s", reason)


def _log_first_call(mode, args: dict) -> None:
    global _first_call_logged
    if _first_call_logged:
        return
    _first_call_logged = True
    if get_parallel().tp_rank == 0:
        logger.info(
            "Muse Spark fused decode attention in use: %s, %d requests x q_len %d (window %d); self-check: %s",
            mode.name,
            args["cache_seqlens"].shape[0],
            args["q_len"],
            args["window"],
            _arm_summary,
        )


def _log_fallback(reason: str) -> None:
    if reason in _fallbacks_logged:
        return
    _fallbacks_logged.add(reason)
    if get_parallel().tp_rank == 0:
        logger.info("Muse Spark fused decode attention: stock path for this step (%s)", reason)
