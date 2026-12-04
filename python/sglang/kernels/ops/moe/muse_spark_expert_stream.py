# Derived in part from muse_moe_w4a16.py of https://github.com/vjeux/okc-2026, commit
# f35a41e (Apache-2.0); modified for SGLang. See the notice in
# muse_spark/expert_stream.cuh.
"""Routed NVFP4 experts of Muse Spark at decode / DFlash verify sizes in one kernel.

The kernel (``muse_spark/expert_stream.cuh``) replaces the Marlin chain (GEMM1, SwiGLU,
GEMM2, post-expert norm and weighted sum) on SM90 for the token counts the caller
picks. It streams each active local expert's weights through the TMA once and reads
Marlin's own tensors, in the bit order ``scatter_marlin_words`` gives the bank at load;
Marlin's scattered-word build reads the same order, so Marlin keeps running at every
other size.

Units of work split between CTAs are summed with float atomics, so those outputs can
differ in their last bits from launch to launch (see the kernel's notes); everything
else is deterministic. The CTAs wait on each other, so the kernel is launched
cooperatively: it starts only when all of them are resident, or fails to launch.

Memory: one workspace per (GPU, stream) that runs the kernel, about 98 MB each. The
startup checks use one on the load stream and then park it (``park``); the first other
stream to launch takes it over, and the scheduler calls ``prewarm_stream_workspace`` on
the serving stream before the final KV sizing, so the serving stream's workspace exists
(taken over or allocated) before the KV cache is sized. A further stream (a CUDA-graph
capture stream) allocates its own at its first launch. All of a GPU's are freed with the
last layer's claim (``release``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Dict, Hashable, Optional, Tuple

import torch

from sglang.kernels.jit.utils import cache_once, cuda_stubs_dir, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# The shapes the kernel is built for (mirrors of expert_stream.cuh).
HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
MAX_LOCAL_EXPERTS = 32
# Global expert ids go through a 256-entry lane table (RouteTables in the kernel).
MAX_GLOBAL_EXPERTS = 256
# (token, slot) routes per launch (kMaxRoutes): the kernel's route table, an expert, a
# sorted entry and an output position per route (10 KB), is what fits in a CTA's shared
# memory next to its weight and activation rings; the workspace keeps one FP32 output
# row per route. At top-8 that is 256 tokens.
_MAX_ROUTES = 2048
MAX_TOKENS = _MAX_ROUTES // TOP_K
_MAX_JOBS = 32 + _MAX_ROUTES // 64 + 8
_FIXUP_SLOTS = 160
_FIXUP_FLOATS = 8 * 512
_FIXUP_AREA = (
    2 * _FIXUP_SLOTS * 4 * _FIXUP_FLOATS + 2 * _FIXUP_SLOTS * 4 + _MAX_JOBS * 16
)
_X_ROWS = _MAX_ROUTES + 8 * _MAX_JOBS

# Per-stage cost by n-tiles (1..8), tuned by the upstream authors on H200 for 96..256
# tokens; relative units that split each phase's stages between CTAs.
_STAGE_COST_A = (112, 135, 140, 158, 173, 185, 200, 207)
_STAGE_COST_B = (100, 104, 115, 123, 132, 144, 156, 174)

# Marlin's processed global scales carry 2^119 (nvfp4_marlin_process_global_scale), and
# the kernel's accumulators hold code * block scale * 2^-62.
_GLOBAL_SCALE_RENORM = 2.0**-57

# (w13 codes, w13 scales, w13 global scales, w2 codes, w2 scales, w2 global scales) in
# the kernel's convention.
Bank = Tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
]

# Scattered word format: register R of a word reads a bf16x2 of E2M1 codes
# (decode_scattered_word in expert_stream.cuh). Left shift -> mask of the bits of a
# gptq_marlin_repack word that move by it; the masks partition the 32 bits, so the
# scatter is a permutation of the bits inside each word.
_MARLIN_WORD_MOVES = {
    -20: 0x40000000,
    -12: 0x30003000,
    -8: 0x700000,
    -6: 0x87008700,
    -2: 0x800080,
    0: 0x8000800,
    6: 0x70007,
    12: 0x84008,
    24: 0x70,
}

# Workspaces (counters, FP32 fixup, BF16 staging) by (GPU, stream), shared by the GPU's
# layers: launches on one stream never overlap and the kernel leaves its workspace
# clean, while launches on two streams may overlap, so each stream has its own.
# _HOLDERS: the layers using a GPU's workspaces.
Workspace = Tuple[torch.Tensor, torch.Tensor, torch.Tensor]
_WORKSPACES: Dict[Tuple[torch.device, int], Workspace] = {}
_HOLDERS: Dict[torch.device, set] = {}
# The parked workspace of a GPU, taken over by the next stream that needs one.
_SPARE: Dict[torch.device, Workspace] = {}
# Per GPU, the CUDA-graph check's verdict: None if a captured launch (a cooperative
# node) replayed and matched, else why not. Missing until the GPU's first check.
_GRAPH_VERDICT: Dict[torch.device, Optional[str]] = {}


def _device_key(device: torch.device) -> torch.device:
    """``cuda`` and ``cuda:N`` are one GPU: key per-GPU state by the explicit index."""
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


def pack_stage_costs(costs: Tuple[int, ...]) -> int:
    packed = sum(cost << (8 * i) for i, cost in enumerate(costs))
    return packed - (1 << 64) if packed >= 1 << 63 else packed


@torch.no_grad()
def scatter_marlin_words(words: torch.Tensor, *, inverse: bool = False) -> None:
    """Permute the bits of each word of a Marlin NVFP4 bank in place, or back.

    No code changes value: codes only move inside their word. Works one expert at a
    time on scratch taken first, so running out of memory leaves the bank as it was.
    """
    moves = _MARLIN_WORD_MOVES
    if inverse:
        moves = {-s: m << s if s >= 0 else m >> -s for s, m in moves.items()}
    wide = torch.empty_like(words.data[0], dtype=torch.int64)
    moved = torch.empty_like(wide)
    out = torch.empty_like(wide)
    for expert in words.data:
        wide.copy_(expert).bitwise_and_(0xFFFFFFFF)
        out.zero_()
        for shift, mask in moves.items():
            moved.copy_(wide).bitwise_and_(mask)
            if shift >= 0:
                moved.bitwise_left_shift_(shift)
            else:
                moved.bitwise_right_shift_(-shift)
            out.bitwise_or_(moved)
        # Bit 31 set: back to the negative int32 value.
        moved.copy_(out).bitwise_right_shift_(31).bitwise_left_shift_(32)
        expert.copy_(out.sub_(moved))


def make_bank(
    *,
    w13_weight: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2_weight: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
) -> Bank:
    """The kernel's view of a scattered Marlin NVFP4 layer.

    Codes and block scales are the layer's own tensors; the global scales are
    renormalized into a copy here, so the bank must be made again whenever the layer's
    weights change (``prepare_expert_stream`` does that after every Marlin repack).
    """

    def renorm(global_scale: torch.Tensor) -> torch.Tensor:
        return (global_scale.float() * _GLOBAL_SCALE_RENORM).contiguous()

    return (
        w13_weight,
        w13_scale,
        renorm(w13_global_scale),
        w2_weight,
        w2_scale,
        renorm(w2_global_scale),
    )


@cache_once
def _jit_module() -> Module:
    return load_jit(
        "muse_spark_expert_stream",
        cuda_files=["muse_spark/expert_stream.cuh"],
        cuda_wrappers=[
            ("run", "muse_spark_expert_stream"),
            ("capacity", "muse_spark_expert_stream_capacity"),
        ],
        # cuTensorMapEncodeTiled is a driver API call.
        extra_ldflags=[f"-L{cuda_stubs_dir()}", "-lcuda"],
    )


def _workspace(device: torch.device) -> Workspace:
    """The workspace of ``device``'s current stream: the parked one, or a new one, at
    the stream's first launch (the kernel leaves a workspace clean: a parked one is
    ready)."""
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    if key not in _WORKSPACES:
        _WORKSPACES[key] = _SPARE.pop(device, None) or (
            torch.zeros(8 + _MAX_JOBS, dtype=torch.int32, device=device),
            torch.zeros(
                _MAX_ROUTES * HIDDEN + _FIXUP_AREA, dtype=torch.float32, device=device
            ),
            torch.empty(2 * _X_ROWS * HIDDEN, dtype=torch.bfloat16, device=device),
        )
    return _WORKSPACES[key]


def park(device: torch.device) -> None:
    """Hand the current stream's workspace to the next stream that needs one (or drop
    it if one is parked already). Ends a startup check: SGLang does not serve on the
    load stream."""
    key = _device_key(device)
    workspace = _WORKSPACES.pop((key, torch.cuda.current_stream(key).cuda_stream), None)
    if workspace is not None and key in _HOLDERS:
        _SPARE.setdefault(key, workspace)


def prewarm_stream_workspace(device: torch.device) -> None:
    """Make the current stream's workspace if a layer on ``device`` runs the kernel.

    The scheduler calls it on the serving stream (forward_stream, or schedule_stream
    without overlap) before the final KV sizing, so the workspace is counted there.
    """
    key = _device_key(device)
    if key in _HOLDERS:
        _workspace(key)


def allocate(device: torch.device, holder: Hashable) -> None:
    """Compile the kernel; reserve ``device``'s workspaces for layer ``holder``.

    Runs at load time, before the KV cache is sized: a first compile or allocation
    inside a forward pass could trip the watchdog. Makes the current stream's workspace.
    """
    key = _device_key(device)
    _jit_module()
    _workspace(key)
    _HOLDERS.setdefault(key, set()).add(holder)


def release(device: torch.device, holder: Hashable) -> None:
    """Drop ``holder``'s claim; the GPU's workspaces are freed with the last claim."""
    key = _device_key(device)
    holders = _HOLDERS.get(key)
    if holders is None:
        return
    holders.discard(holder)
    if not holders:
        del _HOLDERS[key]
        for workspace in [k for k in _WORKSPACES if k[0] == key]:
            del _WORKSPACES[workspace]
        _SPARE.pop(key, None)


def launch_problem(device: torch.device) -> Optional[str]:
    """Why the kernel cannot run on ``device`` (None if it can).

    Its CTAs wait on each other, so all of them, one per SM, must be resident at once:
    the launch is cooperative, which needs device support and room for one CTA per SM.
    """
    key = _device_key(device)
    with torch.cuda.device(key):
        capacity = int(_jit_module().capacity())
    sms = torch.cuda.get_device_properties(key).multi_processor_count
    if capacity == 0:
        return "the device cannot launch kernels cooperatively"
    if capacity < sms:
        return f"a cooperative launch fits {capacity} of its {sms} CTAs"
    return None


def graph_check(
    device: torch.device,
    launch: Callable[[], torch.Tensor],
    compare: Callable[[torch.Tensor], Optional[str]],
) -> Optional[str]:
    """The GPU's CUDA-graph check: None if ``launch()``, captured in a CUDA graph and
    replayed, passes ``compare`` (None), else why not. It runs at the GPU's first check
    only (whether cooperative nodes capture and replay is the same for every layer);
    later layers get the stored verdict. The failure is stored before the attempt, so a
    capture or replay error (which raises) also keeps every later layer on Marlin."""
    key = _device_key(device)
    if key not in _GRAPH_VERDICT:
        _GRAPH_VERDICT[key] = "the CUDA-graph check of this GPU did not finish"
        stream = torch.cuda.Stream(key)
        stream.wait_stream(torch.cuda.current_stream(key))
        with torch.cuda.stream(stream):
            launch()  # makes this stream's workspace outside the capture
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
            out = launch()
        graph.replay()
        result = out.clone()
        torch.cuda.current_stream(key).synchronize()
        del graph, out
        _WORKSPACES.pop((key, stream.cuda_stream), None)
        _GRAPH_VERDICT[key] = compare(result)
    return _GRAPH_VERDICT[key]


def expert_stream(
    *,
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    bank: Bank,
    norm_weight: torch.Tensor,
    local_expert_offset: int,
    eps: float,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """``[T, 4096]`` BF16 (1 <= T <= MAX_TOKENS): the weight-first post-expert-normed,
    route-weighted sum over this rank's experts, written to ``out`` if given (the
    kernel writes every row and reads none). ``allocate`` must have run for this
    GPU."""
    topk_ids = topk_ids.to(torch.int32).contiguous()
    # The routing loads take 16 B at a time; only an offset view needs the copy.
    if topk_ids.data_ptr() & 15:
        topk_ids = topk_ids.clone()
    device = hidden_states.device
    counters, ybuf, xbuf = _workspace(_device_key(device))
    if out is None:
        out = torch.empty(hidden_states.shape, dtype=torch.bfloat16, device=device)
    _jit_module().run(
        hidden_states.contiguous(),
        topk_ids,
        topk_scores.to(torch.float32).contiguous(),
        out,
        *bank,
        norm_weight,
        counters,
        ybuf,
        xbuf,
        local_expert_offset,
        eps,
        pack_stage_costs(_STAGE_COST_A),
        pack_stage_costs(_STAGE_COST_B),
    )
    return out
