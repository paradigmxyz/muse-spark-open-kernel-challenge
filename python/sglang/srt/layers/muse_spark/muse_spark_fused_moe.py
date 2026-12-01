"""Muse Spark Open's routed experts on Hopper from one packed NVFP4 copy.

Marlin repacks the experts into its own layout and runs the pre-expert norm, GEMM1, SiLU, GEMM2 and the post-expert
norm weighted sum as separate kernels. Here the checkpoint's NVFP4 codes and E4M3 block scales are permuted once,
losslessly, into the layout three kernel sets read: kernels/ops/moe/muse_spark_moe_decode_sm90.py (up to 64 tokens:
verify of up to 8 requests), kernels/ops/moe/muse_spark_moe_sm90.py (up to 1024 tokens: larger verify batches, short
extends) and kernels/ops/moe/muse_spark_moe_prefill_sm90.py (prefill chunks). Each applies
the pre-expert RMSNorm, both GEMMs with SiLU in between, the post-expert RMSNorm and the routing-weighted sum over this
rank's experts. The packed copy takes the place of Marlin's (the same size). The kernels are fed Marlin's effective
parameters (gate-column global scale for gate and up, both rounded to bf16, and the norms' bf16 effective weights).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import contextmanager
from typing import Callable, Optional

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_HIDDEN = 4096
_INTER = 4096
_LOCAL = 32
_TOP_K = 8
# The small-batch kernel's routing table holds up to 8192 routes.
_MAX_SMALL_T = 1024
# The decode chain's routing table holds up to 4096 routes.
_MAX_DECODE_T = 512
# Built into the kernels.
_PRE_EPS = 1e-5
_POST_EPS = 1e-8
_NATIVE = ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale",
           "gate_up_proj_weight_scale_2", "down_proj_weight_scale_2")

_packed_layers = 0
# Set when the kernels cannot be built here (no NVRTC, a failed compile): later layers do not retry.
_build_failed = False


class FusedExperts:
    """One layer's packed local experts and the kernels' states."""

    def __init__(self, decode: Optional[dict], small: dict, large: dict, local_start: torch.Tensor, reference: bool):
        # One state per layer: its grid-sync counters reset themselves, so it must not run on two streams at once.
        self.decode = decode
        self.small = small
        self.large = large
        self.local_start = local_start
        # Check mode: Marlin is kept as well, both run, Marlin's output is served.
        self.reference = reference
        # bf16 [H], applied by the kernels as 1 + w_pre; None runs the stock pre-expert norm module first.
        self.w_pre: Optional[torch.Tensor] = None
        # Set by _connect_lending once every TP rank's packed experts of this layer are mapped here.
        self.lend = False
        # The symmetric-memory handles of w13p and w2p: they keep the peers' mappings alive.
        self.lend_handles: Optional[tuple] = None


def _kernels():
    from sglang.kernels.ops.moe import muse_spark_moe_prefill_sm90 as large
    from sglang.kernels.ops.moe import muse_spark_moe_sm90 as small

    return small, large


def _decode_kernels():
    from sglang.kernels.ops.moe import muse_spark_moe_decode_sm90 as decode

    return decode


def _decode_max_t() -> int:
    return min(max(envs.SGLANG_MUSE_SPARK_FUSED_MOE_DECODE_MAX_TOKENS.get(), 0), _MAX_DECODE_T)


def _supported(layer) -> bool:
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    if not envs.SGLANG_ENABLE_MUSE_SPARK_FUSED_MOE.get() or not isinstance(layer, MuseSpark1xFp4Experts):
        return False
    post = layer.post_expert_norm
    return (
        torch.cuda.get_device_capability(layer.gate_up_proj.device) == (9, 0)
        and layer.use_marlin
        and layer.num_local_experts == _LOCAL
        and layer.global_num_experts == 256
        and layer.hidden_size == _HIDDEN
        and layer.intermediate_size_per_partition == _INTER
        and layer.top_k == _TOP_K
        and isinstance(post, MuseSpark1xRMSNormWithInputScale)
        and post.weight is not None
        and abs(post.eps - _POST_EPS) < 1e-15
    )


def _bf16_offset(effective: torch.Tensor) -> Optional[torch.Tensor]:
    """w with 1 + w == effective exactly in fp32 (the kernels apply 1 + w), or None."""
    w = (effective.float() - 1.0).to(torch.bfloat16).contiguous()
    return w if torch.equal(1.0 + w.float(), effective.float()) else None


def pack(layer) -> Optional[FusedExperts]:
    """Pack a MuseSpark1xFp4Experts layer's native NVFP4 parameters, or None (the layer stays on Marlin)."""
    global _build_failed
    if not _supported(layer):
        return None
    lends = _lends()
    fused = None
    if not _build_failed:
        try:
            fused = _pack(layer, symmetric=lends)
        except (ImportError, OSError, RuntimeError) as err:
            # The native parameters are untouched until the caller drops them, so Marlin can still take the layer.
            _build_failed = True
            logger.warning("Muse Spark fused MoE is unavailable, the experts stay on Marlin: %s", err)
            torch.cuda.empty_cache()
    if lends:
        from sglang.srt.runtime_context import get_parallel

        parallel = get_parallel()
        tp_group = parallel.tp_group
        # Collective: every TP rank gets here for every supported layer, in module order, packed or not.
        _connect_lending(
            fused,
            device_group=tp_group.device_group,
            rank=tp_group.rank_in_group,
            world=tp_group.world_size,
            owner_rank=parallel.moe_ep_rank if parallel.moe_ep_size == tp_group.world_size else -1,
            layer_key=_layer_key(layer),
        )
    return fused


def _layer_key(layer) -> int:
    """A fingerprint every TP rank shares for this layer: its replicated post-expert norm weight."""
    w = layer.post_expert_norm._get_effective_weight().detach().float().reshape(-1)
    pos = torch.arange(1, w.numel() + 1, device=w.device, dtype=torch.float32)
    return int(torch.round((w * pos).sum() * 64).item())


def _lends() -> bool:
    """Whether the prefill kernel may lend routes across the TP group: in LayerNorm SP's gather mode every rank runs
    its experts over the same tokens and routes, and the ranks' outputs are summed."""
    from sglang.srt.layers import layernorm_sp

    return envs.SGLANG_ENABLE_MUSE_SPARK_MOE_LEND.get() and layernorm_sp.gathers_experts()


def _symmetric_empty(shape: tuple, *, device: torch.device) -> torch.Tensor:
    import torch.distributed._symmetric_memory as symm_mem

    return symm_mem.empty(*shape, dtype=torch.uint8, device=device)


@contextmanager
def _without_symm_multicast():
    """Rendezvous without an NVLS multicast object: the lent experts are only read peer to peer."""
    key = "TORCH_SYMM_MEM_DISABLE_MULTICAST"
    old = os.environ.get(key)
    os.environ[key] = "1"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(key)
        else:
            os.environ[key] = old


def _connect_lending(
    fused: Optional[FusedExperts], *, device_group, rank: int, world: int, owner_rank: int, layer_key: int
) -> None:
    """Map this layer's packed experts of every rank into this process and hand them to the prefill kernel. All ranks
    agree first (packed here, owner of experts [32 rank, 32 rank + 32), the same layer), else none lends."""
    import torch.distributed as dist
    import torch.distributed._symmetric_memory as symm_mem

    dev = torch.device("cuda", torch.cuda.current_device())
    ready = int(fused is not None and owner_rank == rank and world * _LOCAL <= 256)
    votes = torch.tensor([ready, layer_key, -layer_key], dtype=torch.int64, device=dev)
    dist.all_reduce(votes, op=dist.ReduceOp.MIN, group=device_group)
    if votes[0].item() != 1 or votes[1].item() != -votes[2].item():
        return
    st = fused.large
    group_name = device_group.group_name
    with _without_symm_multicast():
        handles = (symm_mem.rendezvous(st["w13p"], group_name), symm_mem.rendezvous(st["w2p"], group_name))
    # The same offset into every rank's buffer (symmetric layout).
    peers = [[p + t.data_ptr() - h.buffer_ptrs[rank] for p in h.buffer_ptrs]
             for h, t in zip(handles, (st["w13p"], st["w2p"]))]
    own = torch.cat((st["gsc13"][:_LOCAL], st["gsc2"][:_LOCAL]))
    every = torch.empty((world, 2, _LOCAL), dtype=own.dtype, device=dev)
    dist.all_gather_into_tensor(every, own, group=device_group)
    gsc_all = torch.cat((every[:, 0].reshape(-1), every[:, 1].reshape(-1)))
    _kernels()[1].mb_connect_lending(st, peers[0], peers[1], gsc_all, rank, world)
    fused.lend_handles = handles
    fused.lend = True


def _pack(layer, *, symmetric: bool) -> Optional[FusedExperts]:
    global _packed_layers
    small, large = _kernels()
    w13, w2 = layer.gate_up_proj.data, layer.down_proj.data
    sf13 = layer.gate_up_proj_weight_scale.data.view(torch.uint8)
    sf2 = layer.down_proj_weight_scale.data.view(torch.uint8)
    if (
        tuple(w13.shape) != (_LOCAL, 2 * _INTER, _HIDDEN // 2)
        or tuple(w2.shape) != (_LOCAL, _HIDDEN, _INTER // 2)
        or tuple(sf13.shape) != (_LOCAL, 2 * _INTER, _HIDDEN // 16)
        or tuple(sf2.shape) != (_LOCAL, _HIDDEN, _INTER // 16)
    ):
        return None
    post_weight = layer.post_expert_norm._get_effective_weight()
    pw = _bf16_offset(post_weight.detach()) if post_weight.dtype == torch.bfloat16 else None
    if pw is None:
        return None
    dev = w13.device
    # m16 tile i of GEMM1 = gate rows [8i, 8i + 8) then up rows [8i, 8i + 8)
    perm = torch.arange(2 * _INTER, device=dev).view(2, _INTER // 8, 8).permute(1, 0, 2).reshape(-1)
    try:
        for e in range(_LOCAL):
            small._check_scales(sf13[e], w13[e])
            small._check_scales(sf2[e], w2[e])
    except NotImplementedError as err:
        logger.info("Muse Spark fused MoE: a layer stays on Marlin (%s)", err)
        return None
    # The packed buffers outlive this call; given only fresh segments, they cannot pin part of a cached block (an
    # earlier layer's freed native weights, a temporary) that empty_cache could otherwise release.
    torch.cuda.empty_cache()
    if symmetric:
        # Other ranks read lent experts straight from these buffers.
        w13p = _symmetric_empty((_LOCAL, 64, 64, small.PIECE), device=dev)
        w2p = _symmetric_empty((_LOCAL, 32, 64, small.PIECE), device=dev)
    else:
        w13p = torch.empty((_LOCAL, 64, 64, small.PIECE), dtype=torch.uint8, device=dev)
        w2p = torch.empty((_LOCAL, 32, 64, small.PIECE), dtype=torch.uint8, device=dev)
    for e in range(_LOCAL):
        w13p[e] = small._pack_chunks(small._unpack_codes(w13[e])[perm], sf13[e][perm])
        w2p[e] = small._pack_chunks(small._unpack_codes(w2[e]), sf2[e])
    torch.cuda.empty_cache()
    # Marlin's effective global scales: the gate column for gate and up (the post-expert norm cancels the up
    # half's constant gain), rounded to bf16; times 2^7, which the kernels' exact dequant folds out.
    gsc13 = (layer.gate_up_proj_weight_scale_2.data[:, 0].to(torch.bfloat16).float() * 128.0).contiguous()
    gsc2 = (layer.down_proj_weight_scale_2.data.reshape(_LOCAL).to(torch.bfloat16).float() * 128.0).contiguous()
    local_start = torch.tensor([layer.local_expert_offset], dtype=torch.int32, device=dev)
    reference = _packed_layers < envs.SGLANG_DEBUG_MUSE_SPARK_FUSED_MOE_LAYERS.get()
    _packed_layers += 1
    if reference:
        _ensure_check(dev)
    decode = (
        _decode_kernels().build_state(w13p, w2p, gsc13, gsc2, pw, local_start, _LOCAL) if _decode_max_t() > 0 else None
    )
    fused = FusedExperts(
        decode,
        small.build_state(w13p, w2p, gsc13, gsc2, pw, local_start, _LOCAL),
        large.mb_state_from_piece_pack(w13p, w2p, gsc13, gsc2, pw),
        local_start,
        reference,
    )
    if layer.muse_pre_expert_norm is not None:
        bind_pre_norm(fused, layer.muse_pre_expert_norm)
    _log_build_once(small, large)
    _log_memory_once(dev)
    return fused


def _log_build_once(small, large) -> None:
    if _packed_layers != 1:
        return
    parts = [f"small-T STOCK_ROUND={int(small.STOCK_ROUND)}",
             f"prefill STOCK_ROUND={int(large.STOCK_ROUND)} SHARED_PIECE_LAYOUT={int(large.SHARED_PIECE_LAYOUT)}"]
    if _decode_max_t() > 0:
        decode = _decode_kernels()
        parts.insert(0, f"decode (T <= {_decode_max_t()}) STOCK_ROUND={int(decode.STOCK_ROUND)} "
                        f"PIECE_LAYOUT={int(decode.PIECE_LAYOUT)} STOCK_FUSED_PN={int(decode.STOCK_FUSED_PN)}")
    logger.info("Muse Spark fused MoE kernels compiled with: %s", "; ".join(parts))


def _log_memory_once(dev) -> None:
    if _packed_layers in (1, 30, 60):
        free, total = torch.cuda.mem_get_info(dev)
        logger.info("Muse Spark fused MoE: %d layers packed; allocated %.2f GiB, reserved %.2f GiB, free %.2f GiB",
                    _packed_layers, torch.cuda.memory_allocated(dev) / 2**30,
                    torch.cuda.memory_reserved(dev) / 2**30, free / 2**30)


def drop_native_weights(layer) -> None:
    """Free the checkpoint layout once packed (as Marlin's repack does)."""
    for name in _NATIVE:
        param = layer._parameters.pop(name, None)
        if param is not None:
            # Release the storage itself: other holders of the Parameter object must not keep it alive.
            param.data = torch.empty(0, dtype=param.dtype, device=param.device)
    torch.cuda.empty_cache()


def bind_pre_norm(fused: FusedExperts, pre_expert_norm) -> None:
    """Let the kernels apply the pre-expert norm when they compute exactly what the module does (standard form, bf16
    effective weight, eps 1e-5). The effective weight is final by then: the model's post-load fixup runs inside
    load_weights, before the quant methods' process_weights_after_loading packs the experts."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )

    weight = pre_expert_norm._get_effective_weight()
    if (
        type(pre_expert_norm) is MuseSpark1xRMSNorm
        and not isinstance(pre_expert_norm, MuseSpark1xRMSNormWithInputScale)
        and weight is not None
        and weight.dtype == torch.bfloat16
        and abs(pre_expert_norm.eps - _PRE_EPS) < 1e-15
    ):
        fused.w_pre = _bf16_offset(weight.detach())


def _lends_now(num_tokens: int) -> bool:
    """This call runs the gathered experts (the same routes on every TP rank) on enough tokens to lend."""
    from sglang.srt.layers import layernorm_sp
    from sglang.srt.runtime_context import get_forward

    return (
        num_tokens >= envs.SGLANG_MUSE_SPARK_MOE_LEND_MIN_TOKENS.get()
        and layernorm_sp.gathers_experts()
        and get_forward().sp_active
    )


def forward(
    fused: FusedExperts,
    hidden_states: torch.Tensor,
    topk_scores: torch.Tensor,
    topk_ids: torch.Tensor,
    pre_expert_norm,
    marlin_forward: Callable[[], torch.Tensor],
) -> torch.Tensor:
    """bf16 [T, H] pooler output -> bf16 [T, H], the sum over this rank's experts (before the all-reduce)."""
    num_tokens = hidden_states.shape[0]
    if num_tokens == 0:
        return hidden_states.new_zeros((0, _HIDDEN))
    small, large = _kernels()
    x = hidden_states.contiguous()
    w_pre = fused.w_pre
    if w_pre is None and pre_expert_norm is not None:
        x = pre_expert_norm(x)
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_scores.to(torch.float32).contiguous()
    if fused.decode is not None and num_tokens <= _decode_max_t():
        kind = 0
        out = _decode_kernels().moe_forward(x, ids, weights, fused.decode, local_start_dev=fused.local_start, w_pre=w_pre)
    elif num_tokens <= _MAX_SMALL_T:
        kind = 1
        out = small.moe_forward(x, ids, weights, fused.small, local_start_dev=fused.local_start, w_pre=w_pre)
    else:
        kind = 2
        out = large.mb_forward(x, ids, weights, fused.local_start, fused.large, w_pre=w_pre,
                               lend=fused.lend and _lends_now(num_tokens))
    if not fused.reference:
        return out
    ref = marlin_forward()
    _check.record(out, ref, kind)
    return ref


# ----------------------------------------------------------------------------------------------- check mode
class _Check:
    """Per token row |fused - Marlin| / |Marlin| (L2) over the check layers, per kernel: max, mean, rows."""

    def __init__(self, device):
        # [max, sum, rows] for the decode, small-batch and prefill kernels
        self.stats = torch.zeros(9, dtype=torch.float32, device=device)
        self.host = torch.zeros(9, dtype=torch.float32, pin_memory=True)
        self.stream = torch.cuda.Stream(device)
        if torch.distributed.is_initialized() and torch.distributed.get_rank() != 0:
            return
        threading.Thread(target=self._report, daemon=True).start()

    def record(self, out: torch.Tensor, ref: torch.Tensor, kind: int) -> None:
        r = (out.float() - ref.float()).norm(dim=1) / ref.float().norm(dim=1).clamp_min(1e-30)
        i = 3 * kind
        s = self.stats
        s[i : i + 1].copy_(torch.maximum(s[i : i + 1], r.amax().view(1)))
        s[i + 1 : i + 2].add_(r.sum().view(1))
        s[i + 2 : i + 3].add_(float(r.shape[0]))

    def _report(self):
        try:  # this thread's CUDA calls must not invalidate graph captures running on the scheduler thread
            from cuda.bindings import runtime as cudart

            cudart.cudaThreadExchangeStreamCaptureMode(cudart.cudaStreamCaptureMode.cudaStreamCaptureModeRelaxed)
        except Exception:  # noqa: BLE001
            logger.warning("fused-MoE check: no relaxed capture mode; reports start after 30 min")
            time.sleep(1800)
        while True:
            time.sleep(60)
            with torch.cuda.stream(self.stream):
                self.host.copy_(self.stats, non_blocking=True)
                self.stats.zero_()
            self.stream.synchronize()
            s = self.host.tolist()
            logger.info(
                "fused-MoE check (last 60 s, per token row |fused - Marlin| / |Marlin|): decode kernels max %.3g "
                "mean %.3g over %d rows; small-T kernel max %.3g mean %.3g over %d rows; prefill kernel max %.3g "
                "mean %.3g over %d rows",
                *(v for i in range(3) for v in (s[3 * i], s[3 * i + 1] / max(s[3 * i + 2], 1.0), int(s[3 * i + 2]))))


_check: Optional[_Check] = None


def _ensure_check(device) -> None:
    global _check
    if _check is None:
        _check = _Check(device)
