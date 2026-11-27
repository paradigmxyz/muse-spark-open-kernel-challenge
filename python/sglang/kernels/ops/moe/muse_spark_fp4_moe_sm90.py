"""Grouped NVFP4 W4A16 routed experts for Muse Spark on SM90 (CUDA JIT).

Route tables, a gather into token tiles, one persistent kernel for both expert GEMMs and a combine kernel (see
``muse_spark/fp4_moe_sm90.cuh``) replace ``moe_align_block_size``, the two Marlin GEMMs, ``silu_and_mul`` and
``fused_post_expert_norm_weighted_sum`` on Hopper expert-parallel ranks with at most 32 local experts. They round where
that path rounds: each GEMM output to BF16 times the BF16 global scale, the SwiGLU output to BF16, then the norm in
FP32. FP32 summation order differs; the SiLU uses the stock activation kernel's fast-math arithmetic.

Weights are repacked once after loading from the checkpoint's NVFP4 tensors into blocks of 128 rows x 64 K elements
(4,096 code bytes + 512 scale bytes): the E2M1 codes and E4M3 block scales are only permuted, never requantized. The
packed copy replaces the checkpoint tensors, so the experts are held once, as with Marlin.

Kernels and packing are adapted from vjeux's Apache-2.0 Open Kernel Challenge prefill-layer experts
(github.com/vjeux/okc-2026 @ f35a41e).
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Callable, Optional

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# the kernels are specialized to Muse Spark's square 4096 x 4096 expert MLP
HIDDEN_SIZE = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32  # the tile plan gives each local expert one warp lane; layers with more keep Marlin
_ROWS_PER_TILE = 128  # weight rows per packed tile
_K_STAGES = 64  # K stages of 64 elements per row of 4096
_CODE_BYTES = 4096  # per (tile, K stage): 128 x 64 E2M1 codes
# per (tile, K stage): 128 x 4 E4M3 block scales (one per 16 elements)
_SCALE_BYTES = 512
_BLOCK_BYTES = _CODE_BYTES + _SCALE_BYTES
# Tokens per call, bounding the per-call activation workspace: 2 x (8 T + 8192) rows of 8 KB, about 2.3 GB at 16384.
_MAX_CALL_TOKENS = 16384

# E4M3 bytes the fast build's integer decode maps exactly: positive normals, 0x08 (2^-6) to 0x7E (448). The other build
# decodes every positive finite byte with cvt; a zero byte is exact only on a block whose magnitudes are all zero.
_FAST_MIN, _FINITE_MAX = 0x08, 0x7E


@cache_once
def _jit_module(fast_scales: bool) -> Module:
    return load_jit(
        "muse_spark_fp4_moe_sm90",
        int(fast_scales),
        cuda_files=["muse_spark/fp4_moe_sm90.cuh"],
        cuda_wrappers=[
            ("muse_fp4_moe_sm90", "muse_fp4_moe_sm90"),
            ("int_workspace_words", "muse_fp4_moe_sm90_int_workspace_words"),
            ("act_workspace_elems", "muse_fp4_moe_sm90_act_workspace_elems"),
            ("ctas_per_sm", "muse_fp4_moe_sm90_ctas_per_sm"),
        ],
        extra_cuda_cflags=[f"-DMUSE_FP4_MOE_FAST_SCALE={int(fast_scales)}"],
    )


OWNER_SUM_MAX_WORLD = 8  # kOwnerSumMaxWorld in sp_owner_sum.cuh


@cache_once
def _owner_sum_module() -> Module:
    return load_jit(
        "muse_spark_sp_owner_sum",
        cuda_files=["muse_spark/sp_owner_sum.cuh"],
        cuda_wrappers=[("owner_sum", "muse_sp_owner_sum")],
    )


def prepare_owner_sum() -> bool:
    """Build owner_sum's kernel at load time rather than inside the first SP forward; False if the build fails."""
    try:
        _owner_sum_module()
    except Exception as e:  # a failed JIT build must not take the server down
        logger.warning("SP owner-sum kernel unavailable (%s)", e)
        return False
    return True


# The tile plan, the K-stage pipeline and the epilogue layout are compile-time for square 4096-wide experts with 8
# routes per token and one warp lane per local expert, on SM90 only. Any other geometry, dtype or architecture keeps
# the stock Marlin path for that layer, so other MoE models are unaffected.
def is_supported(
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_local_experts: int,
    params_dtype: torch.dtype,
) -> bool:
    return (
        params_dtype == torch.bfloat16
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (9, 0)
        and hidden_size == HIDDEN_SIZE
        and intermediate_size == HIDDEN_SIZE
        and top_k == TOP_K
        and 1 <= num_local_experts <= MAX_LOCAL_EXPERTS
    )


# ----------------------------------------------------------------------------- weight packing
# Bit positions in a 32-bit word of the 4 bits (m0, m1, m2, sign) of the code in nibble slot i; the kernel's
# convert8 moves each code to BF16 bits 6, 7, 8, 15 of an A-fragment register half with one shift or rotate and a mask.
_CODE_POS = {
    3: (6, 7, 8, 15),
    7: (22, 23, 24, 31),
    2: (2, 3, 4, 11),
    6: (18, 19, 20, 27),
    1: (28, 29, 30, 5),
    5: (12, 13, 14, 21),
    0: (0, 1, 26, 9),
    4: (16, 17, 10, 25),
}
_SLOT_ORDER = (3, 7, 1, 5, 2, 6, 0, 4)  # nibble slot of (half, hk, b) in that order


def _nibbles(codes: torch.Tensor) -> torch.Tensor:
    """uint8 [R, K/2], two codes per byte, low nibble first -> uint8 [R, K]."""
    return torch.stack((codes & 0xF, codes >> 4), -1).reshape(codes.shape[0], -1)


def _gate_up_rows(rows: int, device: torch.device) -> torch.Tensor:
    """Gate and up rows interleaved in 8-row groups within each 128-row tile, so one thread holds both SwiGLU inputs."""
    nt = torch.arange(rows // _ROWS_PER_TILE, device=device).view(-1, 1, 1)
    q = torch.arange(8, device=device).view(1, 8, 1)
    lr = torch.arange(16, device=device).view(1, 1, 16)
    half = rows // 2
    return torch.where(
        lr < 8, 64 * nt + 8 * q + lr, half + 64 * nt + 8 * q + lr - 8
    ).reshape(-1)


def _pack_matrix(
    codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """One expert's matrix -> uint8 [N / 128, 64, 4608]: per 128-row tile and 64-wide K stage, the code bytes in
    A-fragment order, then the scale bytes."""
    n_tiles = rows.numel() // _ROWS_PER_TILE
    c = _nibbles(codes.index_select(0, rows))
    # rows [tile, warpgroup, warp, half, g]; k [stage, j, hk, t, b] -> [tile, stage, wg, warp, g, t, j, (half, hk, b)]
    c = c.view(n_tiles, 2, 4, 2, 8, _K_STAGES, 4, 2, 4, 2)
    c = c.permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(
        n_tiles, _K_STAGES, 2, 4, 8, 4, 4, 8
    )
    words = torch.zeros(c.shape[:-1], dtype=torch.int64, device=c.device)
    # one code and bit at a time keeps the temporaries at one word tensor
    for slot, i in enumerate(_SLOT_ORDER):
        code = c[..., slot].to(torch.int64)
        for bit, pos in enumerate(_CODE_POS[i]):
            words |= ((code >> bit) & 1) << pos
    code_bytes = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], -1).to(
        torch.uint8
    )
    s = (
        scales.view(torch.uint8)
        .index_select(0, rows)
        .view(n_tiles, 2, 4, 2, 8, _K_STAGES, 4)
    )
    s = s.permute(0, 5, 1, 2, 4, 6, 3).reshape(n_tiles, _K_STAGES, _SCALE_BYTES)
    return torch.cat(
        [code_bytes.reshape(n_tiles, _K_STAGES, _CODE_BYTES), s], -1
    ).contiguous()


def scale_decode(
    codes: tuple[torch.Tensor, ...], scales: tuple[torch.Tensor, ...]
) -> Optional[bool]:
    """How the kernel decodes these E4M3 block scales: True for the fast integer decode, False for the cvt decode, None
    if neither is exact (the layer keeps Marlin)."""
    fast = True
    for c, sf in zip(codes, scales):
        b = sf.view(torch.uint8)
        if bool((b > _FINITE_MAX).any()):  # NaN or negative scales
            return None
        if bool(((b != 0) & (b < _FAST_MIN)).any()):
            fast = False
        if bool((b == 0).any()):
            # per expert: the nibble view of a whole layer is several GB
            for e in range(b.shape[0]):
                mag = (_nibbles(c[e]) & 7).view(*b.shape[1:], 16)
                if bool(((b[e] == 0) & (mag != 0).any(-1)).any()):
                    return None
    return fast


def pack_weights(
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Checkpoint NVFP4 experts -> the kernel's layout.

    w13 uint8 [E, 2 I, H / 2] (gate rows, then up rows), w13_scale e4m3 [E, 2 I, H / 16]; w2 uint8 [E, H, I / 2],
    w2_scale e4m3 [E, H, I / 16]. Packs one expert at a time into a preallocated buffer so the transient memory is
    one expert's, not one layer's."""
    device = w13.device
    return (
        _pack_experts(w13, w13_scale, _gate_up_rows(w13.shape[1], device)),
        _pack_experts(w2, w2_scale, torch.arange(w2.shape[1], device=device)),
    )


def _pack_experts(
    codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    packed = torch.empty(
        (codes.shape[0], rows.numel() // _ROWS_PER_TILE, _K_STAGES, _BLOCK_BYTES),
        dtype=torch.uint8,
        device=codes.device,
    )
    for e in range(codes.shape[0]):
        packed[e].copy_(_pack_matrix(codes[e], scales[e], rows))
    return packed


# ----------------------------------------------------------------------------- launch
@cache_once
def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


@cache_once
def prepare_device(device: torch.device, fast_scales: bool) -> bool:
    """Build the kernel a layer will use at load time rather than inside the first forward or a CUDA graph capture.
    False (the layer keeps Marlin) if the build fails or a CTA of the expert kernel (227 KB of shared memory) does not
    fit on an SM."""
    try:
        ok = int(_jit_module(fast_scales).ctas_per_sm()) >= 1
    except Exception as e:  # a failed JIT build must not take the server down
        logger.warning("Fused SM90 MoE kernel unavailable (%s); keeping Marlin", e)
        return False
    if not ok:
        logger.warning("Fused SM90 MoE kernel does not fit on an SM; keeping Marlin")
    return ok


_layer_counts = {"fused": 0, "marlin": 0}


def count_layer(*, fused: bool) -> None:
    """Record, at weight processing, which path a Muse Spark MoE layer of this process uses."""
    _layer_counts["fused" if fused else "marlin"] += 1


@cache_once
def log_layer_counts_once(describe_sp: Optional[Callable[[], str]] = None) -> None:
    """One line per process at the first MoE forward, when every layer has been processed; describe_sp, if given,
    adds the caller's layernorm-SP state to the same line."""
    logger.info(
        "Muse Spark routed experts: %d layers on the fused SM90 kernel, %d on Marlin%s",
        _layer_counts["fused"],
        _layer_counts["marlin"],
        f"; {describe_sp()}" if describe_sp is not None else "",
    )


class PeerInputs(msgspec.Struct, frozen=True):
    """Every rank's expert inputs of a sequence-parallel forward, in symmetric memory.

    addresses: [world] int64 device tensor of each rank's [rows_per_rank, 4096] bf16 input rows; token t of the forward
    is row t % rows_per_rank of rank t // rows_per_rank; rank is this rank's index in addresses."""

    addresses: torch.Tensor
    rows_per_rank: int
    rank: int


def fused_moe(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    local_expert_offset: int,
    fast_scales: bool,
    pre_norm_weight: Optional[torch.Tensor] = None,
    pre_norm_eps: float = 0.0,
) -> torch.Tensor:
    """sum_k topk_weights[t, k] * rms_norm(norm_weight * expert_k(x[t])) over this rank's experts, in BF16.

    With pre_norm_weight, x is first replaced by rms_norm(x) * pre_norm_weight (as torch's rms_norm computes it)."""
    return _run(
        x=hidden_states.contiguous(),
        peers=None,
        out=None,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w13=w13,
        w2=w2,
        w13_global_scale=w13_global_scale,
        w2_global_scale=w2_global_scale,
        norm_weight=norm_weight,
        eps=eps,
        local_expert_offset=local_expert_offset,
        fast_scales=fast_scales,
        pre_norm_weight=pre_norm_weight,
        pre_norm_eps=pre_norm_eps,
    )


def fused_moe_from_peers(
    peers: PeerInputs,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    local_expert_offset: int,
    fast_scales: bool,
    pre_norm_weight: Optional[torch.Tensor] = None,
    pre_norm_eps: float = 0.0,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """fused_moe over all tokens of a sequence-parallel forward (topk_ids / topk_weights: [T, 8] of all ranks' rows),
    reading each token routed to this rank's experts from its owner's input rows; tokens without such a route are not
    read. The owners' rows must stay unchanged until this call's kernels have finished on this rank's stream. out: an
    optional [T, 4096] bf16 destination (e.g. a symmetric buffer), else a new tensor."""
    return _run(
        x=None,
        peers=peers,
        out=out,
        topk_ids=topk_ids,
        topk_weights=topk_weights,
        w13=w13,
        w2=w2,
        w13_global_scale=w13_global_scale,
        w2_global_scale=w2_global_scale,
        norm_weight=norm_weight,
        eps=eps,
        local_expert_offset=local_expert_offset,
        fast_scales=fast_scales,
        pre_norm_weight=pre_norm_weight,
        pre_norm_eps=pre_norm_eps,
    )


def _run(
    *,
    x: Optional[torch.Tensor],
    peers: Optional[PeerInputs],
    out: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    eps: float,
    local_expert_offset: int,
    fast_scales: bool,
    pre_norm_weight: Optional[torch.Tensor],
    pre_norm_eps: float,
) -> torch.Tensor:
    ids = topk_ids.to(torch.int32).contiguous()
    weights = topk_weights.to(torch.float32).contiguous()
    num_tokens = ids.shape[0]
    device = ids.device
    if out is None:
        out = torch.empty(
            (num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=device
        )
    if num_tokens == 0:
        return out
    module = _jit_module(fast_scales)
    if pre_norm_weight is None:
        pre_norm_weight = out.new_empty((0,))
    no_rows = out.new_empty((0, HIDDEN_SIZE))
    no_peers = ids.new_empty((0,), dtype=torch.int64)
    num_ctas = _num_sms(device)
    for start in range(0, num_tokens, _MAX_CALL_TOKENS):
        end = min(num_tokens, start + _MAX_CALL_TOKENS)
        n = end - start
        ints = torch.empty(
            int(module.int_workspace_words(n)), dtype=torch.int32, device=device
        )
        acts = torch.empty(
            int(module.act_workspace_elems(n)), dtype=torch.bfloat16, device=device
        )
        module.muse_fp4_moe_sm90(
            x[start:end] if x is not None else no_rows,
            ids[start:end],
            weights[start:end],
            w13,
            w2,
            w13_global_scale,
            w2_global_scale,
            norm_weight,
            pre_norm_weight,
            ints,
            acts,
            out[start:end],
            local_expert_offset,
            eps,
            num_ctas,
            pre_norm_eps,
            peers.addresses if peers is not None else no_peers,
            peers.rows_per_rank if peers is not None else 0,
            peers.rank if peers is not None else 0,
            start,
        )
    return out


def owner_sum(
    partial_addresses: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    rank: int,
    num_local_experts: int,
    num_tokens: int,
) -> torch.Tensor:
    """This rank's [R, 4096] rows of a sequence-parallel forward's expert output (R = topk_ids.shape[0]): the FP32 sum,
    in rank order, of the ranks' bf16 partial sums (partial_addresses: [world] int64 addresses of each rank's
    [num_tokens, 4096] partials in token order) over the ranks with a route of the row (topk_ids: [R, 8] global ids of
    this rank's rows; expert_offsets: [world] int32 first expert of each rank), rounded to bf16 once; rows at or past
    num_tokens are zero."""
    out = torch.empty(
        (topk_ids.shape[0], HIDDEN_SIZE), dtype=torch.bfloat16, device=topk_ids.device
    )
    _owner_sum_module().owner_sum(
        partial_addresses,
        topk_ids.to(torch.int32).contiguous(),
        expert_offsets,
        out,
        rank,
        num_local_experts,
        num_tokens,
    )
    return out


__all__ = [
    "is_supported",
    "scale_decode",
    "pack_weights",
    "prepare_device",
    "fused_moe",
    "PeerInputs",
    "fused_moe_from_peers",
    "owner_sum",
    "prepare_owner_sum",
    "count_layer",
    "log_layer_counts_once",
]
