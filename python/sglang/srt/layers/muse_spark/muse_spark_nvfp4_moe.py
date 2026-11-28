"""Muse-specific gated alignment for FlashInfer's TRT-LLM FP4 MoE kernel."""

from __future__ import annotations

import ctypes
import functools
import logging
from typing import cast

import torch
import torch.distributed as dist

from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    nvfp4_marlin_process_global_scale,
)
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptNvFp4FusedMoEMethod,
    _compute_gemm1_alphas,
)
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.runtime_context import get_parallel

logger = logging.getLogger(__name__)
_BANK_LOCAL_EXPERTS = (8, 32)
_BANK_HIDDEN = 4096
_BANK_TOP_K = 8
_BORROW_RANKS = 8
_BORROW_HOMES = 32
_BORROW_K = 3
_BORROW_SLOTS = 8
# Pull CTAs take whole SMs from the home call while they run (its CTAs fill an SM); timed at 24 only.
_BORROW_PULL_CTAS = 24
_REPLICA_SLOTS = 2
REPLICA_BOOT_RID_PREFIX = "muse-replica-boot-"


def write_replica_table(table: torch.Tensor, counts: list[int]) -> None:
    rows = table.numpy()
    rows[:, 1:] = -1
    for r in range(_BORROW_RANKS):
        homes = range(r * _BORROW_HOMES, (r + 1) * _BORROW_HOMES)
        hot = sorted(homes, key=lambda e: (-counts[e], e))[:_REPLICA_SLOTS]
        for j, e in enumerate(hot):
            rows[e, 1:] = (r + 1 + j) % _BORROW_RANKS, _BORROW_HOMES + j


def _align_fp4_moe_weights_for_flashinfer_trtllm(layer) -> None:
    """Align Muse's ``[w1, w3]`` checkpoint layout in-place.

    The kernel permutation interleaves gated rows but does not exchange the
    checkpoint's logical gate/up halves. Muse therefore performs the explicit
    ``[w1, w3] -> [w3, w1]`` reorder before the standard shuffle. The aligned
    tensors replace the canonical parameters so the model keeps only one copy.
    """
    from sglang.srt.layers.quantization.utils import (
        prepare_static_weights_for_trtllm_fp4_moe,
        reorder_w1w3_to_w3w1,
    )
    from sglang.srt.layers.utils import copy_or_rebind_param

    w13_weight = cast(torch.Tensor, layer.gate_up_proj)
    w2_weight = cast(torch.Tensor, layer.down_proj)
    w13_weight_scale = cast(torch.Tensor, layer.gate_up_proj_weight_scale)
    w2_weight_scale = cast(torch.Tensor, layer.down_proj_weight_scale)

    if layer.moe_runner_config.is_gated:
        w13_weight, w13_weight_scale = reorder_w1w3_to_w3w1(
            w13_weight, w13_weight_scale
        )

    (
        gemm1_weights_fp4_shuffled,
        gemm1_scales_fp4_shuffled,
        gemm2_weights_fp4_shuffled,
        gemm2_scales_fp4_shuffled,
    ) = prepare_static_weights_for_trtllm_fp4_moe(
        w13_weight,
        w2_weight,
        w13_weight_scale,
        w2_weight_scale,
        w2_weight.size(-2),
        w13_weight.size(-2) // 2,
        w13_weight.size(0),
        is_gated=layer.moe_runner_config.is_gated,
    )

    copy_or_rebind_param(layer, "gate_up_proj", gemm1_weights_fp4_shuffled.contiguous())
    copy_or_rebind_param(layer, "down_proj", gemm2_weights_fp4_shuffled.contiguous())
    copy_or_rebind_param(
        layer, "gate_up_proj_weight_scale", gemm1_scales_fp4_shuffled.contiguous()
    )
    copy_or_rebind_param(
        layer, "down_proj_weight_scale", gemm2_scales_fp4_shuffled.contiguous()
    )

    # The up-projection (w3), not the gate (w1), supplies TRT-LLM's extra
    # GEMM1-output dequantization factor before GEMM2 requantization.
    w2_input_scale_quant = cast(torch.Tensor, layer.w2_input_scale_quant)
    w13_weight_scale_2 = cast(torch.Tensor, layer.gate_up_proj_weight_scale_2)
    if (
        layer.moe_runner_config.is_gated
        and w13_weight_scale_2.dim() == 2
        and w13_weight_scale_2.shape[1] >= 2
    ):
        w13_input_scale = (1.0 / layer.w13_input_scale_quant).to(torch.float32)
        g1_scale_c = (
            w13_input_scale * w13_weight_scale_2[:, 1] * w2_input_scale_quant
        ).to(torch.float32)
    else:
        g1_alphas = cast(torch.Tensor, layer.g1_alphas)
        g1_scale_c = (w2_input_scale_quant * g1_alphas).to(torch.float32)
    copy_or_rebind_param(layer, "g1_scale_c", g1_scale_c.contiguous())


def _nvfp4_bank_supported(layer) -> bool:
    w13, w2 = layer.gate_up_proj, layer.down_proj
    e, h = w13.shape[0], _BANK_HIDDEN
    return (
        w13.is_cuda
        and torch.cuda.get_device_capability(w13.device)[0] == 9
        and layer.params_dtype == torch.bfloat16
        and layer.moe_runner_config.top_k == _BANK_TOP_K
        and e in _BANK_LOCAL_EXPERTS
        and w13.shape == (e, 2 * h, h // 2)
        and w2.shape == (e, h, h // 2)
        and layer.gate_up_proj_weight_scale.shape == (e, 2 * h, h // 16)
        and layer.down_proj_weight_scale.shape == (e, h, h // 16)
        and _scales_positive_normal(layer.gate_up_proj_weight_scale)
        and _scales_positive_normal(layer.down_proj_weight_scale)
    )


def _scales_positive_normal(scale: torch.Tensor) -> bool:
    # The bank decode equals Marlin's only for positive normal E4M3 scales: bytes 0x08..0x7E.
    b = scale.view(torch.uint8)
    return bool(((b >= 0x08) & (b <= 0x7E)).all())


def _e2m1_codes(packed: torch.Tensor) -> torch.Tensor:
    p = packed.to(torch.int64)
    return torch.stack((p & 0xF, p >> 4), dim=-1).flatten(-2)


_HOT_PACK_PAIR = (
    (
        (8, 0, 1, 0), (7, 3, 1, 1), (4, 0, 3, 2), (3, 3, 1, 5),
        (0, 0, 2, 6), (6, 0, 3, 8), (4, 3, 1, 11), (2, 0, 3, 12),
        (0, 3, 1, 15), (9, 0, 1, 16), (6, 3, 1, 17), (5, 0, 3, 18),
        (2, 3, 1, 21), (1, 0, 2, 22), (7, 0, 3, 24), (5, 3, 1, 27),
        (3, 0, 3, 28), (1, 3, 1, 31),
    ),
    (
        (11, 2, 1, 0), (8, 1, 2, 1), (15, 3, 1, 3), (12, 0, 3, 4),
        (11, 3, 1, 7), (0, 2, 1, 8), (8, 3, 1, 9), (14, 0, 3, 10),
        (12, 3, 1, 13), (10, 0, 3, 14), (9, 1, 2, 17), (14, 3, 1, 19),
        (13, 0, 3, 20), (10, 3, 1, 23), (1, 2, 1, 24), (9, 3, 1, 25),
        (15, 0, 3, 26), (13, 3, 1, 29), (11, 0, 2, 30),
    ),
)  # fmt: skip


def _pack_codes(codes: torch.Tensor) -> torch.Tensor:
    r, k = codes.shape
    c = codes.view(r // 128, 8, 2, 8, k // 64, 4, 2, 4, 2)
    c = c.permute(0, 4, 1, 3, 7, 5, 2, 6, 8)
    c = c.reshape(r // 128, k // 64, 8, 8, 4, 2, 16)
    words = []
    for terms in _HOT_PACK_PAIR:
        word = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
        for code, source_bit, count, destination_bit in terms:
            word |= (
                (c[..., code] >> source_bit) & ((1 << count) - 1)
            ) << destination_bit
        words.append(word)
    word = torch.stack(words, dim=-1)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.reshape(r // 128, k // 64, 1024).view(torch.uint8)


def _pack_scales(scale: torch.Tensor) -> torch.Tensor:
    r, kb = scale.shape
    b = scale.view(torch.uint8).view(r // 128, 8, 2, 8, kb // 4, 2, 2)
    b = b.permute(0, 4, 1, 3, 5, 2, 6).reshape(r // 128, kb // 4, 512).contiguous()
    v = b.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    v = ((v << 4) | (v >> 28)) & 0xFFFFFFFF
    return torch.where(v >= 2**31, v - 2**32, v).to(torch.int32).view(torch.uint8)


def _gate_up_row_perm(rows: int, device: torch.device) -> torch.Tensor:
    r = torch.arange(rows, device=device)
    return ((r // 8) % 2) * (rows // 2) + (r // 16) * 8 + r % 8


def _pack_bank(
    weight: torch.Tensor,
    scale: torch.Tensor,
    row_perm: torch.Tensor | None = None,
    extra_slots: int = 0,
) -> torch.Tensor:
    e, r, half_k = weight.shape
    bank = torch.empty(
        (e + extra_slots, r // 128, half_k // 32, 4608),
        dtype=torch.uint8,
        device=weight.device,
    )
    for i in range(e):
        q, s = weight[i], scale[i]
        if row_perm is not None:
            q, s = q[row_perm], s[row_perm]
        bank[i, :, :, :4096] = _pack_codes(_e2m1_codes(q))
        bank[i, :, :, 4096:] = _pack_scales(s)
    return bank


class _BorrowScratch:
    def __init__(self, device: torch.device) -> None:
        from sglang.kernels.ops.moe.muse_spark_expert_borrow import (
            _jit_expert_borrow_module,
        )

        h = _BANK_HIDDEN
        self.w13 = torch.empty(
            (_BORROW_SLOTS, 2 * h // 128, h // 64, 4608),
            dtype=torch.uint8,
            device=device,
        )
        self.w2 = torch.empty(
            (_BORROW_SLOTS, h // 128, h // 64, 4608), dtype=torch.uint8, device=device
        )
        self.s13 = torch.zeros(_BORROW_SLOTS, dtype=torch.bfloat16, device=device)
        self.s2 = torch.zeros(_BORROW_SLOTS, dtype=torch.bfloat16, device=device)
        self.pulls = torch.zeros(1, dtype=torch.int32, device=device)
        self.side = torch.cuda.Stream(device)
        # At load, never inside a request or a capture.
        _jit_expert_borrow_module()


@functools.cache
def _borrow_scratch(device: torch.device) -> _BorrowScratch:
    return _BorrowScratch(device)


@functools.cache
def _log_borrow_off() -> None:
    logger.warning(
        "Muse NVFP4 MoE: the expert borrow is off: an EP rank cannot map another's expert bank by CUDA IPC "
        "(ranks on more than one host, no peer access, VMM memory from expandable segments or the memory "
        "saver, or a failed export or open)"
    )


@functools.cache
def _borrow_peers_reachable(device: torch.device) -> bool:
    from sglang.srt.distributed.parallel_state import in_the_same_node_as

    group = get_parallel().moe_ep_group.cpu_group
    if not all(in_the_same_node_as(group, source_rank=0)):
        return False
    uuids = [None] * dist.get_world_size(group)
    dist.all_gather_object(
        uuids, str(torch.cuda.get_device_properties(device).uuid), group=group
    )
    visible = {
        str(torch.cuda.get_device_properties(i).uuid): i
        for i in range(torch.cuda.device_count())
    }
    peers = [visible.get(uuid) for uuid in uuids]
    return all(
        peer is not None
        and (peer == device.index or torch.cuda.can_device_access_peer(device, peer))
        for peer in peers
    )


def _serves_borrow(layer) -> bool:
    return (
        torch.distributed.is_initialized()
        and get_parallel().moe_ep_size == _BORROW_RANKS
        and layer.global_num_experts == _BORROW_RANKS * _BORROW_HOMES
        and layer.num_local_experts == _BORROW_HOMES
    )


def _bank_agreed(layer) -> bool:
    supported = _nvfp4_bank_supported(layer)
    if not torch.distributed.is_initialized():
        return supported
    group = get_parallel().tp_group
    if group.world_size == 1:
        return supported
    every = torch.tensor([int(supported)], dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(
        every, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group
    )
    return bool(every.item())


def _bank_tensors(layer) -> tuple[torch.Tensor, ...]:
    return (
        layer.w13_weight,
        layer.w2_weight,
        layer.w13_weight_scale_2,
        layer.w2_weight_scale_2,
    )


def _refresh_borrow_peers(layer) -> None:
    from sglang.kernels.ops.communication.all_reduce import IPCManager
    from sglang.kernels.ops.moe.muse_spark_nvfp4_experts import _num_sms
    from sglang.srt.utils.cuda_vmm_utils import is_vmm_pointer

    group = get_parallel().moe_ep_group
    device = layer.w13_weight.device
    ptrs = [t.data_ptr() for t in _bank_tensors(layer)]
    ipc = IPCManager()
    handles = None
    if _borrow_peers_reachable(device) and not any(is_vmm_pointer(p) for p in ptrs):
        try:
            handles = [(list(h), int(o)) for h, o in ipc.batch_get_handles(ptrs)]
        except RuntimeError:
            logger.exception("Muse NVFP4 MoE: exporting this rank's expert bank failed")
            ctypes.CDLL(
                f"libcudart.so.{torch.version.cuda.split('.')[0]}"
            ).cudaGetLastError()
    gathered = [None] * group.world_size
    dist.all_gather_object(gathered, (_num_sms(device), handles), group=group.cpu_group)
    sms = [s for s, _ in gathered]
    if len(set(sms)) != 1:
        raise RuntimeError(
            f"Muse NVFP4 MoE: the expert borrow needs one SM count on every EP rank, got {sms}"
        )
    cols = None
    if all(h is not None for _, h in gathered):
        try:
            cols = [
                ptrs if j == group.rank_in_group else list(ipc.batch_open_handles(h))
                for j, (_, h) in enumerate(gathered)
            ]
        except RuntimeError:
            logger.exception("Muse NVFP4 MoE: opening a peer's expert bank failed")
            ctypes.CDLL(
                f"libcudart.so.{torch.version.cuda.split('.')[0]}"
            ).cudaGetLastError()
    opened = torch.tensor([int(cols is not None)], dtype=torch.int32, device="cpu")
    dist.all_reduce(opened, op=dist.ReduceOp.MIN, group=group.cpu_group)
    if not opened.item():
        ipc.destroy()
        layer.borrow_peers = None
        _log_borrow_off()
        return
    layer.borrow_ipc = ipc
    table = torch.tensor(cols, dtype=torch.int64).T.contiguous()
    if layer.borrow_peers is None:
        layer.borrow_peers = tuple(table.to(device).unbind(0))
        layer.borrow_moves = torch.full(
            (_BORROW_RANKS * _BORROW_K, 5), -1, dtype=torch.int32, device=device
        )
        layer.borrow_scratch = _borrow_scratch(device)


@torch.no_grad()
def rebuild_replicas(layer) -> None:
    from sglang.kernels.ops.moe.muse_spark_expert_borrow import borrow_pull

    group = get_parallel().moe_ep_group
    # The reads drain this rank's stream before the gather, so no pull starts before every bank is written.
    old = layer.rep_table.cpu()
    new = old.clone()
    write_replica_table(new, layer.expert_counts.tolist())
    rows, previous = new.tolist(), old.tolist()
    tables = [None] * group.world_size
    dist.all_gather_object(tables, rows, group=group.cpu_group)
    if any(t != rows for t in tables):
        raise RuntimeError(
            "Muse NVFP4 MoE replicas: the EP ranks built different replica tables"
        )
    first = layer.w13_weight.shape[0] - _BORROW_SLOTS
    moves = [
        [e, home, holder, 0, slot - first]
        for e, (home, holder, slot) in enumerate(rows)
        if holder >= 0 and rows[e] != previous[e]
    ]
    if moves:
        layer.borrow_moves.fill_(-1)
        layer.borrow_moves[: len(moves)].copy_(torch.tensor(moves, dtype=torch.int32))
        borrow_pull(
            layer.borrow_moves,
            group.rank_in_group,
            *layer.borrow_peers,
            *(t[first:] for t in _bank_tensors(layer)),
            layer.borrow_scratch.pulls,
            _BORROW_PULL_CTAS,
        )
    layer.rep_table.copy_(new)


def _fill_replicas(layer) -> None:
    if layer.borrow_peers is None:
        names = ("w13_weight", "w2_weight", "w13_weight_scale_2", "w2_weight_scale_2")
        for name, t in zip(names, _bank_tensors(layer)):
            copy_or_rebind_param(layer, name, t[:_BORROW_HOMES])
        layer.rep_table = None
        return
    n, device = _BORROW_RANKS * _BORROW_HOMES, layer.w13_weight.device
    layer.rep_table = torch.full((n, 3), -1, dtype=torch.int32, device=device)
    layer.rep_table[:, 0] = torch.arange(n, device=device) // _BORROW_HOMES
    layer.expert_counts = torch.zeros(n, dtype=torch.int32, device=device)
    rebuild_replicas(layer)
    group = get_parallel().moe_ep_group
    rank, sums = group.rank_in_group, {}
    for e, (home, holder, slot) in enumerate(layer.rep_table.tolist()):
        if holder >= 0 and rank in (home, holder):
            s = e % _BORROW_HOMES if rank == home else slot
            sums[e, rank == home] = [
                int(
                    t[s : s + 1]
                    .view(torch.int64 if t.dtype == torch.uint8 else torch.int16)
                    .sum()
                )
                for t in _bank_tensors(layer)
            ]
    gathered = [None] * group.world_size
    dist.all_gather_object(gathered, sums, group=group.cpu_group)
    merged = {k: v for part in gathered for k, v in part.items()}
    if differ := [
        e for e, home in merged if home and merged[e, True] != merged[e, False]
    ]:
        raise RuntimeError(
            f"Muse NVFP4 MoE replicas: the copies of experts {differ} do not hold their home bytes"
        )


class MuseSparkNvFp4FusedMoEMethod(ModelOptNvFp4FusedMoEMethod):
    """Prepare Muse FP4 experts without process-global mutation or duplication."""

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **extra_weight_attrs,
    ):
        """Allocate the serialized HF expert tensors without renaming them."""
        n, h, i = num_experts, hidden_size, intermediate_size_per_partition
        group = self.quant_config.group_size
        for name, shape, dtype in (
            ("gate_up_proj", (n, 2 * i, h // 2), torch.uint8),
            ("down_proj", (n, h, i // 2), torch.uint8),
            ("gate_up_proj_weight_scale", (n, 2 * i, h // group), torch.float8_e4m3fn),
            ("down_proj_weight_scale", (n, h, i // group), torch.float8_e4m3fn),
            ("gate_up_proj_weight_scale_2", (n, 2), torch.float32),
            ("down_proj_weight_scale_2", (n,), torch.float32),
            ("gate_up_proj_input_scale", (n, 2), torch.float32),
            ("down_proj_input_scale", (n,), torch.float32),
        ):
            layer.register_parameter(
                name,
                torch.nn.Parameter(
                    torch.empty(shape, dtype=dtype), requires_grad=False
                ),
            )

    # The base method's Marlin branch, and prepare_moe_nvfp4_layer_for_marlin
    # underneath it, address the experts by their pre-rename names.
    _MARLIN_PARAM_ALIASES = (
        ("w13_weight", "gate_up_proj"),
        ("w2_weight", "down_proj"),
        ("w13_weight_scale", "gate_up_proj_weight_scale"),
        ("w2_weight_scale", "down_proj_weight_scale"),
        ("w13_weight_scale_2", "gate_up_proj_weight_scale_2"),
        ("w2_weight_scale_2", "down_proj_weight_scale_2"),
    )

    def _process_weights_for_marlin(self, layer):
        for alias, native in self._MARLIN_PARAM_ALIASES:
            setattr(layer, alias, getattr(layer, native))
        result = super().process_weights_after_loading(layer)
        # Marlin repacks into freshly allocated parameters. Drop the native
        # names so the unpacked originals are freed instead of being kept
        # alive at full size alongside the repacked copies.
        for _, native in self._MARLIN_PARAM_ALIASES:
            if native in layer._parameters:
                del layer._parameters[native]
            elif hasattr(layer, native):
                delattr(layer, native)
        return result

    def _process_weights_for_nvfp4_bank(self, layer) -> None:
        # Return freed native blocks to the device first: the bank's other sizes would split them and strand the rest.
        torch.cuda.empty_cache()
        # Global scales as Marlin's preparation builds them: w13 takes the gate column for both halves.
        w13_scale_2 = nvfp4_marlin_process_global_scale(
            layer.gate_up_proj_weight_scale_2[:, 0].contiguous().to(torch.bfloat16)
        )
        w2_scale_2 = nvfp4_marlin_process_global_scale(
            layer.down_proj_weight_scale_2.to(torch.bfloat16)
        )
        extra = _REPLICA_SLOTS if _serves_borrow(layer) else 0
        w13_bank = _pack_bank(
            layer.gate_up_proj,
            layer.gate_up_proj_weight_scale,
            row_perm=_gate_up_row_perm(
                layer.gate_up_proj.shape[1], layer.gate_up_proj.device
            ),
            extra_slots=extra,
        )
        w2_bank = _pack_bank(
            layer.down_proj, layer.down_proj_weight_scale, extra_slots=extra
        )
        if extra:
            w13_scale_2 = torch.cat((w13_scale_2, w13_scale_2.new_empty(extra)))
            w2_scale_2 = torch.cat((w2_scale_2, w2_scale_2.new_empty(extra)))
            logger.info(
                "Muse NVFP4 MoE: EP rank %d allocates %d expert replica slot(s) in a layer, %d bytes",
                get_parallel().moe_ep_rank,
                extra,
                sum(
                    t[-extra:].nbytes
                    for t in (w13_bank, w2_bank, w13_scale_2, w2_scale_2)
                ),
            )
        for _, native in self._MARLIN_PARAM_ALIASES:
            delattr(layer, native)
        layer.w13_weight = torch.nn.Parameter(w13_bank, requires_grad=False)
        layer.w2_weight = torch.nn.Parameter(w2_bank, requires_grad=False)
        layer.w13_weight_scale_2 = torch.nn.Parameter(w13_scale_2, requires_grad=False)
        layer.w2_weight_scale_2 = torch.nn.Parameter(w2_scale_2, requires_grad=False)
        layer.use_nvfp4_bank = True
        layer._derived_weight_cache_error = (
            "Online weight updates are not supported with the Muse NVFP4 expert bank: captured graphs and the "
            "borrow's peer mappings read the packed bank, not the freed native weights."
        )

    def process_weights_after_loading(self, layer):
        """Prepare the TRT-LLM layout from native HF parameters in place."""
        backend = getattr(self, "_moe_runner_backend", None)
        if backend is not None and backend.is_marlin():
            serves = _serves_borrow(layer)
            bank = _bank_agreed(layer)
            if bank:
                logger.info("Muse NVFP4 MoE: a layer uses the NVFP4 expert bank")
                result = self._process_weights_for_nvfp4_bank(layer)
            else:
                logger.warning(
                    "Muse NVFP4 MoE: a layer keeps stock Marlin (the NVFP4 expert bank needs SM90, BF16, "
                    "8 or 32 local experts of hidden 4096, top-8 and positive normal E4M3 "
                    "block scales, on every EP rank when it serves the expert borrow)"
                )
                result = self._process_weights_for_marlin(layer)
            if serves and bank:
                _refresh_borrow_peers(layer)
                _fill_replicas(layer)
            return result
        input_scale = layer.gate_up_proj_input_scale.max().float()
        output_scale = layer.down_proj_input_scale.max().float()
        if self.quant_config.use_per_token_activation:
            input_scale = torch.ones_like(input_scale)
            output_scale = torch.ones_like(output_scale)
        gate_alpha, up_alpha = _compute_gemm1_alphas(
            layer.gate_up_proj_weight_scale_2, input_scale, True
        )
        copy_or_rebind_param(layer, "g1_alphas", gate_alpha)
        copy_or_rebind_param(layer, "g1_alphas_up", up_alpha)
        copy_or_rebind_param(
            layer, "g2_alphas", output_scale * layer.down_proj_weight_scale_2
        )
        copy_or_rebind_param(layer, "w13_input_scale_quant", input_scale.reciprocal())
        copy_or_rebind_param(layer, "w2_input_scale_quant", output_scale.reciprocal())
        for weight, scale in (
            (layer.gate_up_proj, layer.gate_up_proj_weight_scale),
            (layer.down_proj, layer.down_proj_weight_scale),
        ):
            if (
                scale.dtype != torch.float8_e4m3fn
                or scale.shape[-1] != weight.shape[-1] * 2 // 16
            ):
                raise ValueError(
                    "Muse NVFP4 requires one FP8 scale per 16 weight elements"
                )
        self._align_fp4_moe_weights_for_flashinfer_trtllm(layer)

    def _align_fp4_moe_weights_for_flashinfer_trtllm(self, layer) -> None:
        if getattr(layer, "use_megamoe", False):
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
                build_nvfp4_megamoe_weights,
            )

            # Capture scale metadata while gate/up order is still canonical.
            build_nvfp4_megamoe_weights(layer)
        _align_fp4_moe_weights_for_flashinfer_trtllm(layer)
        if getattr(layer, "use_megamoe", False):
            from sglang.srt.layers.muse_spark.muse_spark_megamoe import (
                bind_megamoe_shared_weights,
            )

            bind_megamoe_shared_weights(layer, "nvfp4xnvfp4")


__all__ = [
    "MuseSparkNvFp4FusedMoEMethod",
    "_align_fp4_moe_weights_for_flashinfer_trtllm",
]
