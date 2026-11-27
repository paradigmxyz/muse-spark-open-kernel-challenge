"""Copy-free multimem collectives fused into the Muse Spark boundary norms for SP prefill (SM90, TP8, NVSwitch).

On the sequence-parallel prefill layout (residual stream token-sharded, rank r owns rows [r*T_pad/8, (r+1)*T_pad/8))
this replaces the NCCL collectives of a decoder layer, using one symmetric-memory staging buffer per rank:

* o_proj reduce-scatter + attention boundary: o_proj writes its partial sums straight into the staging buffer
  (RowParallelLinear output_tensor=, no reduce); one kernel multimem.ld_reduce's this rank's rows (fp32 accumulation
  in the switch, one bf16 rounding) and applies the boundary (post-norm -> gated residual on the fp32 stream shard ->
  pre-norm, plus the fp32 router copy) with the row in registers.
* FFN boundary + all-gather of the next attention input: the boundary runs on the shard and multimem.st's the bf16
  normed rows into every rank's staging buffer, so the next layer's QKV GEMM reads the full rows in place.
* The replicated-token expert path's input all-gather and output reduce-scatter (the buffer is free between the two
  boundaries: first half = gathered inputs, second half = expert outputs).

The boundary math is bitwise SGLang's norm_residual.cuh (see sp_collectives.cu). Ordering: every kernel brackets its work with an acq_rel signal-pad
barrier per CTA (self-resetting pads, CUDA-graph safe), so no rank reads a peer's partials before the peer's GEMM
finished, no rank overwrites its buffer while a peer still reduces from it, and multicast stores land before any rank
reads them. All kernels run on the current stream in program order.
"""

from __future__ import annotations

import logging
import os
import threading

import torch

logger = logging.getLogger(__name__)
_DIR = os.path.dirname(os.path.abspath(__file__))
_LOCK = threading.Lock()
_CTAS = 32  # CTAs of the fused boundary kernels
_THREADS = 512
_COLL_CTAS = 16  # CTAs of the expert all-gather / reduce-scatter kernels
_H = 8192
_ROWS = 16384 + 512  # max padded chunk rows; 16384 x 8192 bf16 is exactly 256 MiB, keep spare rows
_ST = {}
_EMPTY = {}


def enabled() -> bool:
    from sglang.srt.layers import layernorm_sp

    return layernorm_sp.muse_sm90_sp_enabled()


def _ext():
    if "ext" not in _ST:
        with _LOCK:
            if "ext" not in _ST:
                from torch.utils.cpp_extension import load

                _ST["ext"] = load(
                    name="muse_sp_collectives", sources=[os.path.join(_DIR, "sp_collectives.cu")],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_cflags=["-O3"],
                    verbose=False)
    return _ST["ext"]


def prepare(device) -> None:
    """Allocate + rendezvous the symmetric staging buffer and build the kernels (all TP ranks, before graph capture)."""
    if not enabled() or "buf" in _ST:
        return
    import torch.distributed._symmetric_memory as symm_mem
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    if tp.world_size != 8:
        logger.warning("SP prefill multimem collectives need TP 8 (TP %d): off", tp.world_size)
        _ST["buf"] = None
        return
    try:
        symm_mem.set_backend("CUDA")
    except Exception:  # noqa: BLE001
        pass
    _ext()
    buf = symm_mem.empty((_ROWS, _H), dtype=torch.bfloat16, device=device)
    hdl = symm_mem.rendezvous(buf, tp.device_group.group_name)
    if not hdl.multicast_ptr:
        logger.warning("SP prefill multimem collectives: no multicast support, off")
        _ST["buf"] = None
        return
    rank = hdl.rank
    _ST.update(buf=buf, hdl=hdl, rank=rank, world=hdl.world_size,
               mc=hdl.multicast_ptr + (buf.data_ptr() - hdl.buffer_ptrs[rank]), pads=hdl.signal_pad_ptrs_dev)
    buf.zero_()
    torch.cuda.synchronize(device)
    tp.barrier()


def _empty(device):
    e = _EMPTY.get(device)
    if e is None:
        e = _EMPTY[device] = torch.empty(0, device=device)
    return e


def ready(stream: torch.Tensor) -> bool:
    """Whether this layer of an SP forward takes the multimem path (same answer on every rank: shapes only)."""
    if _ST.get("buf") is None:
        return False
    from sglang.srt.runtime_context import get_forward

    if not getattr(get_forward(), "sp_active", False):
        return False
    return stream.dim() == 2 and stream.shape[0] * 8 <= _ROWS and stream.shape[-1] == _H


def is_full(t: torch.Tensor) -> bool:
    """attn_input is the full-row view of the staging buffer written by boundary_ag."""
    b = _ST.get("buf")
    return b is not None and t.dim() == 2 and t.data_ptr() == b.data_ptr()


def _bnd_ok(mod) -> bool:
    return (mod is not None and mod._use_residual_gate and mod._pre_norm.has_weight and mod.jit_selected()
            and mod._hidden_size == _H
            and ((not mod._post_norm_is_input_scale and not mod._post_norm.has_weight)
                 or (mod._post_norm_is_input_scale and mod._post_norm.has_weight)))


def _kind(mod, router: bool) -> int:
    ffn = bool(mod._post_norm_is_input_scale)
    return (1 if not router else 3) if ffn else (0 if router else 2)


def _launch(mod, mode, branch, out, stream, new_stream, router, rows):
    mod._ensure_cached_weights(torch.bfloat16)
    s = _ST
    e = _empty(stream.device)
    _ext().fused(_kind(mod, router is not None), mode, _THREADS, s["mc"], branch if branch is not None else e,
                 out if out is not None else e, stream, new_stream, router if router is not None else e,
                 mod._cc_post_weight if mod._post_norm.has_weight else e, mod._cc_pre_weight, mod._cc_alpha, mod._cc_beta,
                 float(mod._post_norm.eps), float(mod._pre_norm.eps), s["rank"] * rows, rows, s["pads"], s["rank"],
                 s["world"], _CTAS, 0, -1, 0)


def oproj_rs_boundary(o_proj, core: torch.Tensor, mod, stream: torch.Tensor, router_dtype):
    """o_proj partials -> staging buffer; fused multimem reduce-scatter + attention boundary on this rank's rows.

    core: [T, K/tp] attention output (all tokens); stream: [T_pad/8, H] fp32 shard.
    Returns (ffn_input [rows, H] bf16, new stream [rows, H] fp32, router input [rows, H] fp32 or None), or None when
    the stock SP path must run (decided identically on every rank)."""
    if router_dtype not in (None, torch.float32) or not _bnd_ok(mod):
        return None
    t = core.shape[0]
    rows = stream.shape[0]
    tp_pad = rows * 8
    if rows == 0 or tp_pad < t or tp_pad - t >= 8 or stream.dtype != torch.float32 or not stream.is_contiguous():
        return None
    buf = _ST["buf"]
    if tp_pad > t:  # as the stock SP path: zero rows appended to the o_proj input, GEMM over M = T_pad
        core = torch.nn.functional.pad(core, (0, 0, 0, tp_pad - t))
    o_proj(core, skip_all_reduce=True, output_tensor=buf[:tp_pad])
    out = torch.empty((rows, _H), dtype=torch.bfloat16, device=stream.device)
    new_stream = torch.empty_like(stream)
    router = torch.empty_like(stream) if router_dtype is not None else None
    _launch(mod, 2, None, out, stream, new_stream, router, rows)
    return out, new_stream, router


def boundary_ag(mod, stream: torch.Tensor, branch: torch.Tensor, num_tokens: int):
    """FFN boundary on this rank's rows + multicast store of the next attention input into every rank's buffer.

    Returns (next attention input = full-row view [num_tokens, H] of the staging buffer, new stream shard), or None."""
    if not _bnd_ok(mod):
        return None
    rows = stream.shape[0]
    if (rows == 0 or branch.shape != stream.shape or branch.dtype != torch.bfloat16 or not branch.is_contiguous()
            or stream.dtype != torch.float32 or rows * 8 < num_tokens):
        return None
    new_stream = torch.empty_like(stream)
    _launch(mod, 3, branch, None, stream, new_stream, None, rows)
    return _ST["buf"][:num_tokens], new_stream


def qkv_full(qkv_proj, attn_full: torch.Tensor) -> torch.Tensor:
    """The QKV GEMM on the full rows already in the staging buffer (replaces the SP all-gather + GEMM)."""
    bias = qkv_proj.bias if not qkv_proj.skip_bias_add else None
    return qkv_proj.quant_method.apply(qkv_proj, attn_full, bias)


def exp_ready(m: int, width: int) -> bool:
    """Whether the SP expert path's [m, width] -> [m * 8, width] all-gather / reduce-scatter fit the buffer halves."""
    if _ST.get("buf") is None:
        return False
    return width % 8 == 0 and m * 8 * width <= (_ROWS * _H) // 2


def all_gather_rows(local: torch.Tensor) -> torch.Tensor:
    """[m, width] bf16 shard -> [m * 8, width] view of the staging buffer's first half (every rank's rows)."""
    s = _ST
    m, width = local.shape
    n = m * s["world"] * width // 8
    vb, ve = n * s["rank"] // s["world"], n * (s["rank"] + 1) // s["world"]
    _ext().mm_coll(2, s["mc"], vb, ve, local.contiguous(), s["pads"], s["rank"], s["world"], _COLL_CTAS, 4, 0, -1, 0)
    return s["buf"].view(-1)[: m * s["world"] * width].view(m * s["world"], width)


def reduce_scatter_rows(y: torch.Tensor) -> torch.Tensor:
    """[m * 8, width] bf16 partial sums -> this rank's [m, width] rows (copy into the buffer's second half + ld_reduce)."""
    s = _ST
    rows, width = y.shape
    half = (_ROWS * _H) // 2
    stage = s["buf"].view(-1)[half: half + rows * width].view(rows, width)
    stage.copy_(y)
    m = rows // s["world"]
    out = torch.empty((m, width), dtype=y.dtype, device=y.device)
    n = rows * width // 8
    vb, ve = n * s["rank"] // s["world"], n * (s["rank"] + 1) // s["world"]
    _ext().mm_coll(1, s["mc"] + half * 2, vb, ve, out, s["pads"], s["rank"], s["world"], _COLL_CTAS, 4, 0, -1, 0)
    return out
