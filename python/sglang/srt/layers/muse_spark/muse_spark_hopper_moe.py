"""Muse Spark routed experts on Hopper (SM90): W4A16 MoE kernels with their own weight layout.

Replaces the NVFP4 Marlin MoE on compute capability 9.0 (``SGLANG_ENABLE_MUSE_SPARK_HOPPER_MOE``, on by
default there; 0 keeps the current Marlin path exactly). The kernels are ported from the open-source OKC 2026
MoE kernels of adamleex (Apache-2.0; lineage alygg77 / vjeux, see
``kernels/jit/csrc/muse_spark/moe_w4a16_sm90.cuh`` for what was kept and what changed).

Weights: ``prepare_weights`` repacks the checkpoint experts once, at load, into the kernels' unit layout
(16 weight rows x the full K per unit: E2M1 codes in mma.sync fragment order + the E4M3 block scales) and
frees the checkpoint tensors. It is the only copy of the experts: no Marlin layout is built. The first
layer checks the packing and the kernels against a torch reference before anything is freed; if that
fails, every layer keeps Marlin.

``expert_outputs`` returns the per-route expert outputs [tokens, top_k, hidden] in BF16, the tensor
Marlin's second GEMM produces, for the caller's stock post-expert norm and weighted sum:
 - kernels (decode, verify, CUDA graphs, any size): phase A = GEMM1 + SwiGLU (and the routes' local ids),
   phase B = GEMM2, one launch each per <= 1024 tokens, FP32 accumulation, Marlin's epilogue rounding;
   launches of at least ``_FAT_MIN_TOKENS`` tokens use the kernels' fat build (experts with more than 16
   routes stream their weights once per up to 48 tokens; both builds compile with the module at load);
 - dense (eager batches of at least ``SGLANG_MUSE_SPARK_HOPPER_MOE_DENSE_MIN_TOKENS`` tokens): the dense
   prefill pipeline of ``muse_spark_dense_prefill`` with an exact BF16 dequant of the routed experts from
   this layout, cuBLAS GEMMs with FP32 reductions, Marlin's epilogue order (BF16 accumulator, then the BF16
   global scale); experts with only a few rows run on the kernels instead;
 - wgmma (eager batches of at least ``SGLANG_MUSE_SPARK_HOPPER_MOE_WGMMA_MIN_TOKENS`` tokens, ahead of dense): the
   routes sorted by expert once and their rows gathered, then one grouped-GEMM launch per phase on wgmma with the
   weights decoded exactly from this layout into its register A operand (the dense path's BF16 weight values, never
   written to memory), FP32 accumulation and the dense path's epilogue: only the FP32 summation order differs from
   it. Optionally capped at ``SGLANG_MUSE_SPARK_HOPPER_MOE_WGMMA_MAX_TOKENS`` tokens (H200, vs the dense path: 1.5-1.6x
   at 1.5K-4K tokens, 1.3-1.4x at 8K, 1.05-1.3x at 16K). Checked on the first layer at load (TP ranks agree).
Marlin's global-scale handling is kept: one BF16-rounded scale per expert, the gate column's for both
gate and up (the post-expert norm cancels the up half's constant gain, as on the Marlin path).
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.utils.common import get_device_capability, is_cuda

logger = logging.getLogger(__name__)

_WIDTH = 4096  # the kernels' hidden and intermediate size
_TOP_K = 8
_MAX_LOCAL_EXPERTS = 32
# Dense path: experts with fewer routed rows run on the kernels (cheaper than expanding their weights;
# H200, 1.5K-4K tokens: 128 beat 32, 64 and 256).
_DENSE_KERNEL_ROWS = 128

# Kernel launches of at least this many tokens use the fat build (jobs of up to 48 routes for experts with more
# than 16: their weights stream once per 48 tokens; H200: from 128 tokens on faster than the 16-token jobs).
_FAT_MIN_TOKENS = 128

# None: the first layer has not been checked yet; then True / False for every layer of the process.
_CHECKED: Optional[bool] = None
_WGMMA_OK = False  # the wgmma prefill build passed the first layer's check (agreed over TP)


def wanted(layer) -> bool:
    """Whether this layer should use the Hopper kernels (decided at construction, before loading)."""
    if not envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_MOE.get() or _CHECKED is False:
        return False
    if not is_cuda() or get_device_capability() != (9, 0):
        return False
    group = getattr(layer.quant_config, "group_size", 16)
    return (
        layer.moe_runner_backend.is_marlin()
        and layer.hidden_size == _WIDTH
        and layer.intermediate_size_per_partition == _WIDTH
        and layer.top_k == _TOP_K
        and 1 <= layer.num_local_experts <= _MAX_LOCAL_EXPERTS
        and group == 16
        and layer.params_dtype == torch.bfloat16
    )


def _bf16_scale(scale: torch.Tensor) -> torch.Tensor:
    """FP32 value of the BF16 global scale Marlin's epilogue multiplies by."""
    return scale.to(torch.bfloat16).to(torch.float32).contiguous()


def _reference_dequant(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """[R, K/2] uint8 codes + [R, K/16] e4m3 -> fp32 [R, K] = e2m1 * block scale."""
    grid = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), device=codes.device)
    nib = torch.stack((codes & 15, codes >> 4), -1).flatten(-2).long()
    mag = grid[nib & 7]
    val = torch.where((nib & 8) != 0, -mag, mag)
    return val * scales.float().repeat_interleave(16, dim=-1)


@torch.no_grad()
def _self_check(layer, w13, w13_sf, w2, w2_sf) -> bool:
    """Packing (bitwise, one expert) and both kernels (rel. L2 vs an FP32 torch reference) on the real
    weights of the first layer, while the checkpoint tensors still exist."""
    from sglang.kernels.ops.moe import muse_spark_moe_w4a16 as mk

    device = w13.device
    e = 0
    for units, codes, sf, gated in (
        (layer.hopper_moe_w13, w13, w13_sf, True),
        (layer.hopper_moe_w2, w2, w2_sf, False),
    ):
        out = torch.empty((1, _WIDTH, codes.shape[1]), dtype=torch.bfloat16, device=device)
        mk.dequant_units(units, torch.tensor([e], dtype=torch.int32, device=device), out, gated)
        ref = _reference_dequant(codes[e], sf[e]).t().to(torch.bfloat16)
        if not torch.equal(out[0].view(torch.int16), ref.contiguous().view(torch.int16)):
            logger.warning("Muse Spark Hopper MoE: packed experts do not dequantize exactly.")
            return False
    # Routes to experts 0 and 1 (local ids), 1 and 40 tokens: 1-tile and 2-tile jobs, and an expert split
    # into three jobs (the sibling-block unit order).
    gen = torch.Generator(device=device).manual_seed(7)
    tokens = 41
    x = torch.randn((tokens, _WIDTH), generator=gen, device=device).to(torch.bfloat16)
    local = torch.full((tokens, _TOP_K), -1, dtype=torch.int32, device=device)
    local[0, 3] = 0
    local[1:, 5] = 1
    topk_ids = torch.where(local >= 0, local + layer.local_expert_offset, -1).to(torch.int32)
    for fat in (False, True):  # 16-token jobs, and the fat build (one 40-route job for expert 1)
        got = _kernel_expert_outputs(layer, x, topk_ids, fat=fat)[0].float()
        if not _check_against_reference(layer, x, got, w13, w13_sf, w2, w2_sf, tokens):
            return False
    global _WGMMA_OK  # the wgmma prefill build (compiled with the module): on only if it passes too (on every rank)
    _WGMMA_OK = False
    if envs.SGLANG_MUSE_SPARK_HOPPER_MOE_WGMMA_MIN_TOKENS.get() > 0:
        try:
            _WGMMA_OK = _wgmma_self_check(layer, w13, w13_sf, w2, w2_sf)
        except Exception as exc:  # noqa: BLE001 - only this build is turned off
            logger.warning("Muse Spark Hopper MoE: wgmma prefill build failed its check: %r", exc)
    return True


def _wgmma_self_check(layer, w13, w13_sf, w2, w2_sf) -> bool:
    """The wgmma prefill build on the real weights of the first layer vs an FP32 torch reference: 300 tokens, routes
    to local experts 0 (all tokens: a 256-route tile and a 64-wide rest), 1 (150: a 192-wide tile) and 2 (100: a
    128-wide tile), the other slots another rank's; also bitwise determinism over two runs."""
    device = w13.device
    gen = torch.Generator(device=device).manual_seed(11)
    tokens = 300
    x = torch.randn((tokens, _WIDTH), generator=gen, device=device).to(torch.bfloat16)
    local = torch.full((tokens, _TOP_K), -1, dtype=torch.int32, device=device)
    local[:, 0] = 0
    local[:150, 3] = 1
    local[50:150, 6] = 2
    topk_ids = torch.where(local >= 0, local + layer.local_expert_offset, -1).to(torch.int32)
    got, ids = _wgmma_expert_outputs(layer, x, topk_ids)
    again, _ = _wgmma_expert_outputs(layer, x, topk_ids)
    live = ids >= 0
    if not torch.equal(ids, local) or not torch.equal(got[live].view(torch.int16), again[live].view(torch.int16)):
        logger.warning("Muse Spark Hopper MoE: wgmma prefill build ids or determinism check failed.")
        return False
    got = got.float()
    for exp, slot, t0, t1 in ((0, 0, 0, tokens), (1, 3, 0, 150), (2, 6, 50, 150)):
        w13f = _reference_dequant(w13[exp], w13_sf[exp]) * layer.hopper_moe_gs13[exp]
        w2f = _reference_dequant(w2[exp], w2_sf[exp]) * layer.hopper_moe_gs2[exp]
        h = x[t0:t1].float() @ w13f.t()
        ref = (torch.nn.functional.silu(h[:, :_WIDTH]) * h[:, _WIDTH:]) @ w2f.t()
        out = got[t0:t1, slot]
        err = float((out - ref).norm() / ref.norm().clamp_min(1e-30))
        if not err < 1e-2:
            logger.warning("Muse Spark Hopper MoE: wgmma prefill self-check error %.2e on expert %d.", err, exp)
            return False
    return True


def _check_against_reference(layer, x, got, w13, w13_sf, w2, w2_sf, tokens) -> bool:
    device = x.device
    for exp, rows in ((0, [(0, 3)]), (1, [(t, 5) for t in range(1, tokens)])):
        w13f = _reference_dequant(w13[exp], w13_sf[exp]) * layer.hopper_moe_gs13[exp]
        w2f = _reference_dequant(w2[exp], w2_sf[exp]) * layer.hopper_moe_gs2[exp]
        t_idx = torch.tensor([r[0] for r in rows], device=device)
        h = x[t_idx].float() @ w13f.t()
        act = torch.nn.functional.silu(h[:, :_WIDTH]) * h[:, _WIDTH:]
        ref = act @ w2f.t()
        out = got[t_idx, rows[0][1]]
        err = float((out - ref).norm() / ref.norm().clamp_min(1e-30))
        if not err < 1e-2:
            logger.warning("Muse Spark Hopper MoE: kernel self-check error %.2e on expert %d.", err, exp)
            return False
    return True


def _min_over_tp(flags):
    """MIN of int ``flags`` over the TP ranks (CPU group), as ``muse_spark._min_over_tp_ranks``: every rank makes
    the same choice. Without torch.distributed (a standalone layer) this process is the only rank."""
    t = torch.tensor(flags, dtype=torch.int32)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        if parallel.tp_size > 1:
            torch.distributed.all_reduce(t, op=torch.distributed.ReduceOp.MIN, group=parallel.tp_group.cpu_group)
    return t.tolist()


@torch.no_grad()
def prepare_weights(layer) -> bool:
    """Repack the checkpoint experts of ``layer`` into the unit layout and free them.

    The first layer runs the checks and the TP ranks agree on their result (MIN): on a failure anywhere this
    returns False on every rank (checkpoint tensors untouched) and the caller prepares Marlin as before. A
    failure on a later layer raises: the ranks would otherwise run that layer on different paths.
    """
    global _CHECKED, _WGMMA_OK
    if _CHECKED is False:
        return False
    first = _CHECKED is None
    w13, w13_sf = layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data
    w2, w2_sf = layer.down_proj.data, layer.down_proj_weight_scale.data
    gs13 = layer.gate_up_proj_weight_scale_2.data
    if gs13.dim() == 2:  # Marlin keeps one scale per expert: the gate column's
        gs13 = gs13[:, 0]
    ok = True
    try:
        from sglang.kernels.ops.moe import muse_spark_moe_w4a16 as mk

        layer.hopper_moe_w13 = mk.pack_units(w13, w13_sf, gated=True)
        layer.hopper_moe_w2 = mk.pack_units(w2, w2_sf, gated=False)
        layer.hopper_moe_gs13 = _bf16_scale(gs13)
        layer.hopper_moe_gs2 = _bf16_scale(layer.down_proj_weight_scale_2.data)
        # host floats for the dense path's mul_ (same values; a scalar keeps the vectorized kernel)
        layer.hopper_moe_host_scales = (layer.hopper_moe_gs13.tolist(), layer.hopper_moe_gs2.tolist())
        layer.hopper_moe_grid = torch.cuda.get_device_properties(w13.device).multi_processor_count
        if first:
            ok = _self_check(layer, w13, w13_sf, w2, w2_sf)
    except Exception as exc:  # noqa: BLE001 - on the first layer any failure keeps Marlin
        if not first:
            raise
        logger.warning("Muse Spark Hopper MoE disabled after a load-time failure: %r", exc)
        ok = False
    if first:  # every rank gets here once, whatever happened above
        agreed = _min_over_tp([int(ok), int(ok and _WGMMA_OK)])
        logger.info("Muse Spark Hopper MoE load check: this rank %s, agreed over TP %s.", [ok, _WGMMA_OK], agreed)
        _CHECKED, _WGMMA_OK = bool(agreed[0]), bool(agreed[1])
        if _WGMMA_OK:
            logger.info("Muse Spark Hopper MoE: wgmma prefill build enabled (load check passed).")
        if _CHECKED:
            logger.info("Muse Spark Hopper MoE kernels enabled (layout and kernel checks passed).")
            from sglang.srt.layers.muse_spark import muse_spark_dense_prefill

            muse_spark_dense_prefill.check_fused_epilogue(w13.device)
    if not _CHECKED:
        for name in ("hopper_moe_w13", "hopper_moe_w2", "hopper_moe_gs13", "hopper_moe_gs2"):
            if hasattr(layer, name):
                delattr(layer, name)
        return False
    for name in (
        "gate_up_proj",
        "down_proj",
        "gate_up_proj_weight_scale",
        "down_proj_weight_scale",
    ):
        if name in layer._parameters:
            del layer._parameters[name]
    return True


def _kernel_expert_outputs(
    layer, hidden_states: torch.Tensor, topk_ids: torch.Tensor, lo: Optional[int] = None, fat: Optional[bool] = None
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``lo``: the first local expert's id in ``topk_ids`` (default: the global offset; 0 for local ids).
    ``fat``: force fat launches on / off (default: by the launch's token count)."""
    from sglang.kernels.ops.moe import muse_spark_moe_w4a16 as mk

    chunk = mk.MAX_TOKENS
    num_tokens = hidden_states.shape[0]
    out = hidden_states.new_empty((num_tokens, _TOP_K, _WIDTH))
    local_ids = torch.empty((num_tokens, _TOP_K), dtype=torch.int32, device=hidden_states.device)
    inter = hidden_states.new_empty((min(num_tokens, chunk) * _TOP_K, _WIDTH))
    lo = layer.local_expert_offset if lo is None else lo
    nloc, grid = layer.num_local_experts, layer.hopper_moe_grid
    for t0 in range(0, num_tokens, chunk):
        t1 = min(num_tokens, t0 + chunk)
        ids = topk_ids[t0:t1]
        big = t1 - t0 >= _FAT_MIN_TOKENS if fat is None else fat
        mk.phase_a(
            layer.hopper_moe_w13, layer.hopper_moe_gs13, hidden_states[t0:t1], ids, inter, local_ids[t0:t1],
            lo, nloc, grid, big,
        )
        # phase B may start while phase A drains (programmatic dependent launch) and waits for it in-kernel
        mk.phase_b(
            layer.hopper_moe_w2, layer.hopper_moe_gs2, ids, inter, out[t0:t1].view(-1, _WIDTH), lo, nloc, grid,
            True, big,
        )
    return out, local_ids


def _wgmma_expert_outputs(
    layer, hidden_states: torch.Tensor, topk_ids: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The wgmma prefill build: the routes sorted by expert once, their rows gathered, then one launch per phase for
    the whole batch. The scratch has a row per local route: one host sync sizes it (eager only)."""
    from sglang.kernels.ops.moe import muse_spark_moe_w4a16 as mk

    num_tokens, device = hidden_states.shape[0], hidden_states.device
    nloc, grid = layer.num_local_experts, layer.hopper_moe_grid
    out = hidden_states.new_empty((num_tokens, _TOP_K, _WIDTH))
    local_ids = torch.empty((num_tokens, _TOP_K), dtype=torch.int32, device=device)
    meta = torch.empty(mk.route_meta_size(num_tokens * _TOP_K), dtype=torch.int32, device=device)
    srt = torch.empty(num_tokens * _TOP_K, dtype=torch.int32, device=device)
    mk.wg_route(topk_ids, meta, srt, local_ids, layer.local_expert_offset, nloc)
    routes = int(meta[64])  # the host sync
    if routes == 0:
        return out, local_ids
    # the routes' rows by sorted position (TMA source of phase A) and phase A's rows (of phase B); at least one 256-row
    # TMA box (rows past the routes only feed output columns that are never stored)
    rows = max(routes, 256)
    xs = hidden_states.new_empty((rows, _WIDTH))
    mk.wg_gather(hidden_states, srt, xs, 0, routes)
    inter = hidden_states.new_empty((rows, _WIDTH))
    mk.wg_phase(layer.hopper_moe_w13, layer.hopper_moe_gs13, xs, meta, srt, inter, nloc, grid, False)
    del xs
    mk.wg_phase(layer.hopper_moe_w2, layer.hopper_moe_gs2, inter, meta, srt, out.view(-1, _WIDTH), nloc, grid, True)
    return out, local_ids


def _dense_expert_outputs(
    layer, hidden_states: torch.Tensor, topk_ids: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """The dense prefill pipeline of muse_spark_dense_prefill (routed experts only, dequant on a side stream,
    GEMMs on two more, FP32 reductions), fed from this layout; experts with few rows run on the kernels.
    Eager only (one host sync)."""
    from sglang.kernels.ops.moe import muse_spark_moe_w4a16 as mk
    from sglang.srt.layers.muse_spark.muse_spark_dense_prefill import dense_expert_outputs

    local_topk_ids = layer._local_topk_ids(topk_ids)

    def dequant(expert_ids: torch.Tensor, w13_out: torch.Tensor, w2_out: torch.Tensor) -> None:
        mk.dequant_units(layer.hopper_moe_w13, expert_ids, w13_out, gated=True)
        mk.dequant_units(layer.hopper_moe_w2, expert_ids, w2_out, gated=False)

    def run_small(rows: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:  # ids: [rows, 1] local expert ids
        ids8 = torch.full((rows.shape[0], _TOP_K), -1, dtype=torch.int32, device=ids.device)
        ids8[:, :1] = ids
        return _kernel_expert_outputs(layer, rows.contiguous(), ids8, lo=0)[0][:, 0]

    out = dense_expert_outputs(
        layer, hidden_states, local_topk_ids, layer._dense_prefill_group, _DENSE_KERNEL_ROWS, run_small, dequant,
        layer.hopper_moe_host_scales,
    )
    return out, local_topk_ids


def expert_outputs(
    layer,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    allow_dense: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-route expert outputs [tokens, top_k, hidden] (BF16; rows of non-local routes are undefined,
    as on the Marlin path) and the local expert ids (-1: not on this rank) for the finalize."""
    hidden_states = hidden_states.contiguous()
    topk_ids = topk_ids.to(torch.int32).contiguous()
    num_tokens = hidden_states.shape[0]
    if num_tokens == 0:
        return hidden_states.new_empty((0, _TOP_K, _WIDTH)), layer._local_topk_ids(topk_ids)
    min_tokens = envs.SGLANG_MUSE_SPARK_HOPPER_MOE_DENSE_MIN_TOKENS.get()
    wg_min = envs.SGLANG_MUSE_SPARK_HOPPER_MOE_WGMMA_MIN_TOKENS.get()
    wg_max = envs.SGLANG_MUSE_SPARK_HOPPER_MOE_WGMMA_MAX_TOKENS.get()
    eager = not torch.cuda.is_current_stream_capturing()
    in_window = 0 < wg_min <= num_tokens and (wg_max <= 0 or num_tokens <= wg_max)
    if allow_dense and eager and _WGMMA_OK and in_window:
        return _wgmma_expert_outputs(layer, hidden_states, topk_ids)
    if allow_dense and eager and 0 < min_tokens <= num_tokens:
        return _dense_expert_outputs(layer, hidden_states, topk_ids)
    return _kernel_expert_outputs(layer, hidden_states, topk_ids)


__all__ = ["expert_outputs", "prepare_weights", "wanted"]
