"""Muse Spark routed experts on Hopper: a persistent RS-wgmma kernel over a repacked bank.

``pack_experts`` repacks one layer's 32 local experts (4-bit E2M1 codes, one E4M3
scale per 16 K, one FP32 global scale per expert and projection) from the checkpoint
tensors into the byte layout that ``csrc/muse_spark/expert_wgmma.cuh`` streams: the
same number of bytes as the checkpoint, so a repacked layer replaces the Marlin
repack instead of adding to it. ``forward`` runs routing, the fused gate/up GEMM with
SwiGLU and the down GEMM in one launch per 384 tokens and writes each local route's
expert output, ``BF16(down(silu(gate) * up))``, to ``out[t, k]``; the caller applies
the post-expert norm and the top-k weighted sum.

The kernel reproduces the roundings of stock Marlin W4A16 (``moe_wna16_marlin_gemm``
followed by ``silu_and_mul``): FP32 accumulation, BF16 gate/up before SwiGLU, a BF16
multiply by the BF16 global scale, and Marlin's view of the block scales (sign
dropped, scales below the E4M3 normal range flushed to zero).

``build_bank`` is the entry point of the weight processing: it packs one layer and
checks the result against an FP32 reference of that layer's own weights, and returns
None when the layer has to stay on Marlin. The first layer of a process also builds
the kernel and runs the full check; if anything fails there, every layer stays on
Marlin. A later layer's failure keeps only that layer on Marlin.
"""

from __future__ import annotations

import contextlib
import logging
import math
import signal
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, Iterator, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

# Hidden size of the experts, which is also their intermediate size.
HIDDEN = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
# Tokens per launch (the kernel's bound); forward launches once per chunk.
CHUNK_TOKENS = 384

# Mirrors of the sizes in expert_wgmma.cuh (the launcher checks the buffers' sizes).
_MAX_ROUTES = CHUNK_TOKENS * TOP_K
_MAX_JOBS = LOCAL_EXPERTS + _MAX_ROUTES // 64 + 8
_FLAG_INTS = 4096
_FIXUP_SLOTS = 160
_FIXUP_FLOATS = 2 * _FIXUP_SLOTS * 4 * (8 * 512) + 2 * _FIXUP_SLOTS * 4 + 136 * 16
_X_ROWS = _MAX_ROUTES + 8 * _MAX_JOBS


# The kernel is one translation unit and builds in about 15 s. A build, or the wait for
# another rank's build, that outlives this makes every layer keep Marlin.
_BUILD_TIMEOUT_S = 300


class _DeadlineExpired(BaseException):
    """Raised by the alarm. Not an Exception, so that the handlers inside the JIT cache
    and loader (``except OSError``, ``except Exception``) cannot swallow it."""


@contextlib.contextmanager
def _deadline(seconds: float) -> Iterator[None]:
    """Raise TimeoutError in the main thread if the block outlives ``seconds``.

    Without a bound the block just runs: in another thread, without SIGALRM, or when the
    process already has an alarm pending.
    """
    if (
        threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "setitimer")
        or signal.getitimer(signal.ITIMER_REAL)[0] > 0
    ):
        yield
        return

    def on_alarm(signum, frame):
        raise _DeadlineExpired

    previous = signal.signal(signal.SIGALRM, on_alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        try:
            yield
        finally:
            # Cancelled before the handler is restored, so that an alarm that fires as
            # the block ends still lands in the except clause below.
            signal.setitimer(signal.ITIMER_REAL, 0)
    except _DeadlineExpired:
        raise TimeoutError(f"no result after {seconds:.0f} s") from None
    finally:
        signal.signal(signal.SIGALRM, previous or signal.SIG_DFL)


@cache_once
def _jit_module() -> Module:
    # load_jit builds once per node: ranks that arrive together wait on a file lock
    # and then load the cached library.
    with _deadline(_BUILD_TIMEOUT_S):
        return load_jit(
            "muse_spark_expert_wgmma",
            cuda_files=["muse_spark/expert_wgmma.cuh"],
            cuda_wrappers=[("run", "MuseSparkExpertWgmma::run")],
        )


def supports(
    device: torch.device,
    num_local_experts: int,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    group_size: int,
    dtype: torch.dtype,
) -> bool:
    """Whether the kernel serves this expert geometry on ``device`` (Hopper, SM90)."""
    return (
        device.type == "cuda"
        and torch.cuda.get_device_capability(device) == (9, 0)
        and (num_local_experts, hidden_size, intermediate_size, top_k, group_size)
        == (LOCAL_EXPERTS, HIDDEN, HIDDEN, TOP_K, 16)
        and dtype == torch.bfloat16
    )


# ---------------------------------------------------------------- weight packing


def _stored_pos() -> Dict[Tuple[int, int, int], int]:
    """(register, upper half, code bit) -> bit of the packed 32-bit word holding it.

    The packer scatters each 4-bit code's bits to these positions; the kernel's
    ``dequant_e2m1x8`` reads them back with shifts and one mask. The positions are a
    permutation of 0..31.
    """
    pos = {}
    for reg in range(4):
        for up in range(2):
            out_bit = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for bit, out in out_bit.items():
                # Register 0 reads the word as stored, 1 = word << 4, 2 = rotl 10,
                # 3 = word << 6 except the exponent bit that comes from rotl 14.
                shift = (0, 28, 22, 18 if bit == 2 else 26)[reg]
                pos[(reg, up, bit)] = (out + shift) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS = _stored_pos()


def _split_nibbles(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Codes (uint8, 2 per byte, low nibble first) of ``rows`` -> [rows, K] nibbles."""
    c = codes.index_select(0, rows)
    return torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)


def _scatter_code_bits(
    word: torch.Tensor, code: torch.Tensor, reg: int, up: int
) -> torch.Tensor:
    """OR one code's 4 bits into ``word`` at the positions of (reg, up)."""
    for bit in range(4):
        word |= ((code >> bit) & 1) << _POS[(reg, up, bit)]
    return word


def _pack_codes(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Codes of ``rows`` as int32 words, in the natural mma k order of each k16 step.

    Word (rb, w, c, g, t, s) holds k = 512 w + 64 c + 16 s + 8 q + 2 t + e of rows g
    (h = 0) and g + 8 (h = 1) of 16-row block rb.
    """
    nib = _split_nibbles(codes, rows)
    nb = nib.shape[0] // 16
    # rb, h, g, w, c, s, q, t, e
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
    # rb, w, c, g, t, s, h, q, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            word = _scatter_code_bits(word, n[..., h, q, up], reg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src() -> torch.Tensor:
    """Stage position p -> column k of a 256-wide K stage.

    p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane t = (c >> 1) & 3,
    i = (c & 1) | ((c >> 3) << 1)) holds k = 16 (4 t + j) + 4 lg + i, so that lane t's
    columns of step j in all four load groups are exactly scale block 4 t + j.
    """
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes: torch.Tensor) -> torch.Tensor:
    """Codes uint8 [R, K / 2] -> the same codes with K permuted in each 256-K stage."""
    rows, k = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(rows, k // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(rows, k // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _kperm_rows(rows: torch.Tensor) -> torch.Tensor:
    """Row order of the fused gate/up projection: gate and up in interleaved 8-row groups.

    The 16-row block r16, lane row g holds intermediate channel colmap(P) with
    P = 8 r16 + g and colmap(P) = 256 (P >> 8) + kperm(P & 255): the column phase B
    reads at K position P, where phase A stores its SwiGLU output.
    """
    r = rows.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    p = torch.arange(gate.numel(), device=rows.device)
    colmap = (p >> 8) * 256 + _kperm_src().to(rows.device)[p & 255]
    gate = gate.index_select(0, colmap).view(-1, 8)
    up = up.index_select(0, colmap).view(-1, 8)
    return torch.stack((gate, up), 1).reshape(-1)


def _pack_projection(
    codes: torch.Tensor, sf: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """One projection of one expert in the kernel's layout, as uint8.

    Layout: [256-row unit][stage (16)][warpgroup (4)][9216 B]. Warpgroup q owns rows
    64 q .. 64 q + 63 of the unit; stage st holds the k16 steps 16 st .. 16 st + 15:
    8192 B of codes [group][warp][lane][4 words] (word (group, j) = k16 step
    16 st + 4 group + j), then 1024 B of scales [group][warp][g][j][h].
    """
    wn = _pack_codes(_kperm_codes(codes), rows)
    r = rows.numel()
    nb, nub = r // 16, r // 256
    # rb16, w8, c8, g, t, s
    w = wn.view(nb, 8, 8, 8, 4, 4)
    # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    # ub, q, warp, st, grp, j, lane
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    # ub, st, q, grp, warp, lane, j
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    codes_bytes = w.view(torch.uint8).view(nub, 16, 4, 8192)
    # [R, 256]: one scale byte per row per 16 K
    s = sf.view(torch.uint8).index_select(0, rows)
    # ub, q, warp, h, g, st, t, j (scale block 16 st + 4 t + j)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    # ub, st, q, warp, g, t, j, h
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([codes_bytes, s], dim=3).contiguous().view(-1)


def _marlin_view_of_blocks(
    codes: torch.Tensor, sf: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """One expert's codes and block scales as stock Marlin sees them, ready to decode.

    Codes are uint8 [R, K / 2], scales E4M3 [R, K / 16]. Every returned scale byte is
    a positive normal E4M3 value (0x08..0x7E), which the kernel's scale decode needs.
    Stock Marlin cannot represent other scales either: it drops the sign and flushes
    scales below the normal range to zero, which is done first. A zero scale zeroes
    its block's codes (any normal scale then gives 0). Raises on a NaN scale.
    """
    mag = sf.contiguous().view(torch.uint8) & 0x7F
    mag = torch.where(mag < 0x08, torch.zeros_like(mag), mag)
    if bool((mag == 0x7F).any()):
        raise ValueError("NaN block scale in the expert weights")
    # 8 bytes = the 16 codes of a block
    c = codes.contiguous().view(torch.uint8).view(mag.shape[0], mag.shape[1], 8)
    c = torch.where((mag == 0)[..., None], torch.zeros_like(c), c)
    s = torch.where(mag == 0, torch.full_like(mag, 0x38), mag)
    return c.view(codes.shape[0], -1).contiguous(), s.view(torch.float8_e4m3fn)


def _gate_up_rows(device: torch.device) -> torch.Tensor:
    """Rows of the fused gate/up projection, in the order the packer lays them out."""
    rb = torch.arange(HIDDEN // 8, device=device)
    g = torch.arange(8, device=device)
    gate = 8 * rb[:, None] + g[None, :]
    rows = torch.stack((gate, HIDDEN + gate), 1).reshape(-1)
    return _kperm_rows(rows)


def _expert_bytes() -> Tuple[int, int]:
    """Bytes of one expert's gate/up and down copies (codes + a scale byte per 16)."""
    per_row = HIDDEN // 2 + HIDDEN // 16
    return 2 * HIDDEN * per_row, HIDDEN * per_row


@dataclass
class ExpertBank:
    """One layer's packed experts.

    The FP32 global scales are those of the fused gate/up projection (the gate column,
    as stock Marlin carries it) and of the down projection, one per local expert.
    """

    gate_up_w: torch.Tensor  # uint8 [32 * gate/up bytes per expert]
    down_w: torch.Tensor  # uint8 [32 * down bytes per expert]
    gate_up_scale: torch.Tensor  # float32 [32]
    down_scale: torch.Tensor  # float32 [32]
    large_qualified: bool = False


def _allocate_packed_weights(experts, gate_up_bytes, down_bytes, device):
    """One owner avoids allocating a down bank from a freed native gate segment.

    Both projections remain contiguous, disjoint views in the existing layout;
    their tensor bases retain the owner without another bank field.
    """
    gate_up_size = experts * gate_up_bytes
    storage = torch.empty(
        (gate_up_size + experts * down_bytes,), dtype=torch.uint8, device=device
    )
    return storage[:gate_up_size], storage[gate_up_size:]


def pack_experts(
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_gs: torch.Tensor,
) -> ExpertBank:
    """Pack one layer's local experts.

    w13 is uint8 [32, 8192, 2048] (gate rows, then up rows), w13_sf E4M3
    [32, 8192, 256], w13_gs fp32 [32]; w2 is uint8 [32, 4096, 2048], w2_sf E4M3
    [32, 4096, 256], w2_gs fp32 [32]. One expert at a time, so the packer's transients
    stay small; the caller frees the inputs afterwards.
    """
    e = w13.shape[0]
    assert e == LOCAL_EXPERTS, "one bank holds the 32 local experts"
    assert tuple(w13.shape[1:]) == (2 * HIDDEN, HIDDEN // 2), "gate/up weight shape"
    assert tuple(w2.shape[1:]) == (HIDDEN, HIDDEN // 2), "down weight shape"
    assert w13_gs.numel() == e and w2_gs.numel() == e, "one global scale per expert"
    dev = w13.device
    gate_up_bytes, down_bytes = _expert_bytes()
    gate_up_w, down_w = _allocate_packed_weights(
        e, gate_up_bytes, down_bytes, dev
    )
    gate_up_rows, down_rows = _gate_up_rows(dev), torch.arange(HIDDEN, device=dev)
    for i in range(e):
        c, s = _marlin_view_of_blocks(w13[i], w13_sf[i])
        gate_up = _pack_projection(c, s, gate_up_rows)
        gate_up_w[i * gate_up_bytes : (i + 1) * gate_up_bytes] = gate_up
        c, s = _marlin_view_of_blocks(w2[i], w2_sf[i])
        down = _pack_projection(c, s, down_rows)
        down_w[i * down_bytes : (i + 1) * down_bytes] = down
    return ExpertBank(
        gate_up_w,
        down_w,
        w13_gs.reshape(e).float().contiguous(),
        w2_gs.reshape(e).float().contiguous(),
    )


# ---------------------------------------------------------------- forward


@dataclass
class _Workspace:
    """Scratch that every layer shares (one launch at a time per device).

    The launch-parity counters and hand-off flags (the kernel resets them itself), the
    stream-K fix-up area, and the x / SwiGLU staging rows.
    """

    flags: torch.Tensor
    scratch: torch.Tensor
    x_staging: torch.Tensor
    grid: int


_workspaces: Dict[torch.device, _Workspace] = {}


def _workspace(device: torch.device) -> _Workspace:
    ws = _workspaces.get(device)
    if ws is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "the expert kernel's workspace must be allocated before graph capture"
            )
        scratch_floats = _MAX_ROUTES * HIDDEN + _FIXUP_FLOATS
        ws = _Workspace(
            flags=torch.zeros((_FLAG_INTS,), dtype=torch.int32, device=device),
            scratch=torch.zeros((scratch_floats,), dtype=torch.float32, device=device),
            x_staging=torch.zeros(
                (2 * _X_ROWS * HIDDEN,), dtype=torch.bfloat16, device=device
            ),
            # Every CTA waits for the others, so the grid is what can be resident at
            # once: one CTA per SM.
            grid=torch.cuda.get_device_properties(device).multi_processor_count,
        )
        _workspaces[device] = ws
    return ws


def _forward_keell(
    bank: ExpertBank,
    hidden: torch.Tensor,
    local_ids: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Expert outputs of every local route, before the post-expert norm.

    hidden is bf16 [T, 4096] contiguous; local_ids is int32 [T, 8] contiguous (0..31
    for experts of this rank, -1 for others; a token's experts are distinct, as top-k
    routing gives). Returns bf16 [T, 8, 4096] holding ``down(silu(gate) * up)`` of
    every local route; the rows of non-local routes are left unwritten. Any T >= 1,
    one launch per 384 tokens (each reads every routed expert's weights once).

    Safe to capture in a CUDA graph: no host synchronization, and the workspace is
    fixed and allocated before the first launch (an allocation while capturing
    raises); the output tensor comes from the caching allocator as in the Marlin path.
    """
    if not _stats.reported and not _checking:
        _report()
    tokens = hidden.shape[0]
    assert hidden.dtype == torch.bfloat16 and hidden.is_contiguous()
    assert tuple(hidden.shape) == (tokens, HIDDEN)
    assert local_ids.dtype == torch.int32 and local_ids.is_contiguous()
    assert tuple(local_ids.shape) == (tokens, TOP_K)
    if out is None:
        out = torch.empty(
            (tokens, TOP_K, HIDDEN), dtype=torch.bfloat16, device=hidden.device
        )
    if tokens == 0:
        return out
    if local_ids.data_ptr() % 16:  # the kernel loads the ids 16 bytes at a time
        local_ids = local_ids.clone()
    ws = _workspace(hidden.device)
    run = _jit_module().run
    routes = out.view(tokens * TOP_K, HIDDEN)
    # Slices of whole rows keep the 16-byte alignment.
    for t0 in range(0, tokens, CHUNK_TOKENS):
        t1 = min(tokens, t0 + CHUNK_TOKENS)
        run(
            hidden[t0:t1],
            local_ids[t0:t1],
            routes[TOP_K * t0 : TOP_K * t1],
            bank.gate_up_w,
            bank.down_w,
            bank.gate_up_scale,
            bank.down_scale,
            ws.flags,
            ws.scratch,
            ws.x_staging,
            ws.grid,
        )
    return out


def forward(bank, hidden, local_ids, out=None):
    if not _stats.reported and not _checking:
        _report()
    if bank.large_qualified:
        from sglang.kernels.ops.moe import muse_spark_expert_wgs as large
        if local_ids.data_ptr() % 16:
            local_ids = local_ids.clone()
        return large.forward(bank, hidden, local_ids, out, _forward_keell)
    return _forward_keell(bank, hidden, local_ids, out)


# ---------------------------------------------------------------- startup check


def _marlin_flush(sf: torch.Tensor) -> torch.Tensor:
    """Stock Marlin's view of the block scales: sign dropped, subnormals flushed."""
    b = sf.view(torch.uint8) & 0x7F
    return torch.where(b < 0x08, torch.zeros_like(b), b).view(torch.float8_e4m3fn)


def _dequantize(w_u8: torch.Tensor, sf: torch.Tensor, gs: torch.Tensor) -> torch.Tensor:
    """FP32 dequantization of NVFP4 rows (E2M1 codes, low nibble first; scales of 16)."""
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
        + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        device=w_u8.device,
    )
    w = w_u8.view(torch.uint8)
    v = torch.stack((lut[(w & 15).long()], lut[(w >> 4).long()]), -1).flatten(-2)
    return v * sf.float().repeat_interleave(16, dim=-1) * gs.float()


def _local_ids(
    tokens: int, counts: Dict[int, int], device: torch.device
) -> torch.Tensor:
    """Local ids [tokens, 8] in which expert e gets up to counts[e] distinct tokens.

    A token has at most 8 routes and never two to one expert, as top-k routing gives;
    the other slots are -1.
    """
    ids = torch.full((tokens, TOP_K), -1, dtype=torch.int32)
    fill = [0] * tokens
    start = 0
    for e, count in counts.items():
        got = 0
        for j in range(tokens):
            if got == count:
                break
            tok = (start + j) % tokens
            if fill[tok] < TOP_K:
                ids[tok, fill[tok]] = e
                fill[tok] += 1
                got += 1
        start = (start + count) % tokens
    return ids.to(device).contiguous()


# Full check (the first layer): tokens per expert for experts 0..15, covering one to
# eight n-tiles, multi-chunk, one-token and empty experts, and for experts 25 and 31.
# The sizes include extra coverage at 288 rows (target verification is 8 rows per
# request, including bonus), and a batch that
# takes two launches (600).
_FULL_COUNTS = dict(
    enumerate((1, 7, 8, 9, 16, 17, 31, 33, 64, 65, 100, 129, 0, 3, 24, 48))
)
_FULL_COUNTS.update({25: 24, 31: 40})
_FULL_SIZES = (1, 8, 37, 64, 256, 288, 600)
# Light check (every other layer): four experts spread over the bank, each unit of
# their few jobs split between many CTAs.
_LIGHT_COUNTS = {3: 1, 12: 9, 25: 24, 31: 40}
_LIGHT_SIZES = (48,)

# True while check_bank runs, so that its launches do not trigger the summary line.
_checking = False


def check_bank(
    bank: ExpertBank,
    w13: torch.Tensor,
    w13_sf: torch.Tensor,
    w13_gs: torch.Tensor,
    w2: torch.Tensor,
    w2_sf: torch.Tensor,
    w2_gs: torch.Tensor,
    full: bool = True,
    seed: int = 1234,
    provider=None,
    sizes=None,
    counts_template=None,
) -> Tuple[bool, float]:
    """Run the kernel on a packed layer against an FP32 reference of its checkpoint.

    Run it before the checkpoint tensors are freed. The full check covers 18 experts
    with empty, one-token and multi-chunk loads, every n-tile count, and T = 1, odd T,
    a verify batch of 288 and a two-launch T; the light one four experts at one T.
    Returns (ok, worst relative L2 error over the checked experts' routes); ok when it
    is below 3e-2 (stock Marlin's own rounding is about 1e-2 against FP32) and every
    output is finite. The inputs are seeded, so the verdict does not vary between runs.
    """
    global _checking
    default_sizes, template = (
        (_FULL_SIZES, _FULL_COUNTS) if full else (_LIGHT_SIZES, _LIGHT_COUNTS)
    )
    sizes = default_sizes if sizes is None else sizes
    template = template if counts_template is None else counts_template
    provider = forward if provider is None else provider
    dev = w13.device
    g = torch.Generator(device=dev).manual_seed(seed)
    worst = 0.0
    _checking = True
    try:
        for tokens in sizes:
            counts = {e: min(c, tokens) for e, c in template.items()}
            while sum(counts.values()) > TOP_K * tokens:  # fit the routes
                counts[max(counts, key=counts.get)] //= 2
            x = torch.randn((tokens, HIDDEN), generator=g, device=dev)
            x = x.to(torch.bfloat16)
            ids = _local_ids(tokens, counts, dev)
            if provider is not forward:
                # Place live routes at the far end to exercise chunk/tail output.
                ids = ids.flip(0).contiguous()
            out = provider(bank, x, ids)
            torch.cuda.synchronize(dev)
            for e in counts:
                tok, slot = (ids == e).nonzero(as_tuple=True)
                if tok.numel() == 0:
                    continue
                sf13, sf2 = _marlin_flush(w13_sf[e]), _marlin_flush(w2_sf[e])
                xg = x[tok].float()
                # Gate and up rows are dequantized separately (64 MB each).
                hg = xg @ _dequantize(w13[e][:HIDDEN], sf13[:HIDDEN], w13_gs[e]).T
                hu = xg @ _dequantize(w13[e][HIDDEN:], sf13[HIDDEN:], w13_gs[e]).T
                inter = (torch.nn.functional.silu(hg) * hu).to(torch.bfloat16)
                del hg, hu
                ref = inter.double() @ _dequantize(w2[e], sf2, w2_gs[e]).double().T
                got = out[tok, slot].double()  # the other rows are unspecified
                err = float((got - ref).norm() / ref.norm().clamp_min(1e-300))
                finite = math.isfinite(err) and bool(torch.isfinite(got).all())
                worst = max(worst, err if finite else float("inf"))
                del xg, inter, ref, got
            del x, ids, out
    finally:
        _checking = False
    return worst < 3e-2, worst


# ---------------------------------------------------------------- weight processing


@dataclass
class _Stats:
    """What this process did with its layers, for the one summary line."""

    layers: int = 0  # layers served by the bank
    marlin: int = 0  # layers that stayed on Marlin after the bank was tried
    worst: float = 0.0  # worst relative L2 error over all checks
    build_s: float = 0.0  # kernel build (or load from the node's cache)
    pack_s: float = 0.0
    check_s: float = 0.0
    reported: bool = False


_stats = _Stats()
_enabled = True  # cleared by the first layer's failure: every layer keeps Marlin
_first_done = False


def _report() -> None:
    _stats.reported = True
    logger.info(
        "Muse wgmma experts: %d layers on the bank, %d on Marlin (worst check "
        "rel. L2 %.1e; kernel build %.1f s, packing %.1f s, checks %.1f s)",
        _stats.layers,
        _stats.marlin,
        _stats.worst,
        _stats.build_s,
        _stats.pack_s,
        _stats.check_s,
    )


def _synchronize_packing(bank):
    # Packing copies may still be asynchronous. Surface their faults before the
    # recoverable compilation handler, at load time only.
    torch.cuda.synchronize(bank.gate_up_w.device)


def _keep_marlin(first, exc, workspace_device=None):
    global _enabled
    index = _stats.layers + _stats.marlin
    _stats.marlin += 1
    if first:
        _enabled = False
        # First conversion cannot have an admitted bank. Release only this
        # device's unadmitted scratch; later failures keep prior banks alive.
        if workspace_device is not None:
            _workspaces.pop(workspace_device, None)
        logger.warning("Muse wgmma experts unavailable, keeping Marlin: %r", exc)
    else:
        logger.warning("Muse wgmma experts: layer %d keeps Marlin: %r", index, exc)
    return None


def build_bank(weights: Tuple[torch.Tensor, ...]) -> Optional[ExpertBank]:
    """Pack and qualify before originals are freed, with no CUDA fault replay."""
    global _first_done
    if not _enabled:
        return None
    first = not _first_done
    _first_done = True
    try:
        t = time.perf_counter()
        bank = pack_experts(*weights)
        _stats.pack_s += time.perf_counter() - t
    except (ValueError, AssertionError, torch.OutOfMemoryError) as exc:
        return _keep_marlin(first, exc)
    _synchronize_packing(bank)
    if first:
        # Compilation has no expert-kernel launch; failure is recoverable.
        try:
            t = time.perf_counter()
            _jit_module()
            _stats.build_s = time.perf_counter() - t
        except Exception as exc:
            return _keep_marlin(first, exc)
    # A CUDA launch/synchronization failure is never converted into a fallback.
    t = time.perf_counter()
    try:
        ok, worst = check_bank(bank, *weights, full=first)
    except torch.OutOfMemoryError as exc:
        return _keep_marlin(first, exc, workspace_device=bank.gate_up_w.device)
    _stats.check_s += time.perf_counter() - t
    _stats.worst = max(_stats.worst, worst)
    if not ok:
        return _keep_marlin(
            first, ValueError(f"check failed, worst relative L2 {worst:.2e}"),
            workspace_device=bank.gate_up_w.device,
        )
    # Caller still owns the originals here; both providers qualify before release.
    _qualify_large(bank, weights, full=first)
    _stats.layers += 1
    return bank


_large_available = True


def _qualify_large(bank, weights, full):
    global _large_available
    if not _large_available:
        return
    from sglang.kernels.ops.moe import muse_spark_expert_wgs as large
    # Only compilation is caught: no WGS CUDA work has been launched yet.
    try:
        large._jit_module()
    except Exception as exc:
        _large_available = False
        logger.warning("Muse WGS build unavailable; qualified Keell retained: %r", exc)
        return
    # CUDA initialization, allocation and qualification errors propagate. Never
    # catch an asynchronous fault and replay on the same possibly poisoned context.
    try:
        large.prepare(bank)
    except torch.OutOfMemoryError as exc:
        # Allocator exhaustion is recoverable; CUDA execution faults propagate.
        _large_available = False
        logger.warning("Muse WGS workspace unavailable; qualified Keell retained: %r", exc)
        return

    def provider(b, x, ids):
        return large.forward(b, x, ids, None, _forward_keell)

    sizes = (511, 512, 513, 4096, 4097, 4608) if full else (513,)
    try:
        ok, worst = check_bank(bank, *weights, full=full, provider=provider, sizes=sizes)
        if full and ok:
            dense_ok, dense_worst = check_bank(
                bank, *weights, full=True, provider=provider, sizes=(513,),
                counts_template={e: 513 for e in range(8)},
            )
            ok, worst = dense_ok, max(worst, dense_worst)
    except torch.OutOfMemoryError as exc:
        _large_available = False
        if full:
            # No bank has been admitted yet; later layers may share a live one.
            large._workspaces.pop(bank.gate_up_w.device, None)
        logger.warning("Muse WGS qualification allocation failed; qualified Keell retained: %r", exc)
        return
    bank.large_qualified = ok
    if full and not ok:
        _large_available = False
        large._workspaces.pop(bank.gate_up_w.device, None)
    logger.info("Muse WGS qualification: enabled=%s full=%s worst relative L2=%.2e",
                ok, full, worst)
