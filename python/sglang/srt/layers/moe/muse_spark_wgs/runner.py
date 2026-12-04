# Derived from https://github.com/keell0renz/muse-open-kernel-challenge (Apache-2.0), kernels/muse_moe_w4a16.py: the
# scratch setup and the chunk loop. See __init__.py for the retained NOTICE and the list of changes.
"""The prepared fast MoE state of one layer and its forward: chunked launches of the WGS kernel, and for large
calls the same kernel on routes regrouped by local expert (run_regrouped)."""

from __future__ import annotations

from typing import NamedTuple

import torch

from sglang.srt.layers.moe.muse_spark_wgs import finalize

HIDDEN = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
# Each launch handles at most this many tokens; the shared scratch below is sized for it. Every chunk, of any
# width, runs the same build.
CHUNK_TOKENS = 384

_EMAX = CHUNK_TOKENS * TOP_K  # (token, route) entries per chunk
# Stream-K fixup area: the CUDA-side WGS_FIXF formula. xA / xB rows: an upper bound of the CUDA-side WGS_XROWS
# (EMAX + 8 x 88 = 3,776 rows; this allocates 4,160); the launcher checks both sizes.
WGS_SLOTS = 160  # fixup slots per phase (>= grid + 1)
_WGS_FIXW = 4096  # floats per (slot, warpgroup) fixup
_WGS_FIXF = 2 * WGS_SLOTS * 4 * _WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
_WGS_XROWS = _EMAX + 8 * (32 + _EMAX // 32 + 8)

# Large calls (run_regrouped): this rank's routes sorted by local expert into slots of JOB_TOKENS rows of one expert,
# CHUNK_TOKENS rows per launch, so every job of a launch carries JOB_TOKENS tokens (the kernel's largest job, FT_T in
# csrc/wgs_common.cuh) and an expert's weights stream once per JOB_TOKENS routes instead of once per chunk. A call
# regroups when it gives each expert REGROUP_JOBS_PER_EXPERT full jobs on average (regroup_min_tokens). One pass holds
# at most REGROUP_MAX_ROWS rows (16 KB of FP32 route output each); a larger call is split.
JOB_TOKENS = 64
REGROUP_JOBS_PER_EXPERT = 4
REGROUP_MAX_ROWS = 24576
# The post-expert norm's eps: admission requires it, and the kernel compiles it in.
POST_NORM_EPS = 1e-8
# Why the load-time regroup check failed in this process (admission); if it did, large calls run the chunk loop.
REGROUP_FAILED: list = []

# Device index -> the scratch and SM count shared by every fast layer on that device.
_SHARED: dict = {}


def _make_scratch(dev):
    """Per-call scratch, laid out as the launcher (wgs_moe_forward) indexes it; zero-initialized.

    [0] int32: 8 + 1024 unused ints, the second ss copy (EMAX), the flag region (4096 ints);
    [1] fp32: ss (EMAX) + ybuf (EMAX x HIDDEN) + the stream-K fixup area;
    [2] bf16: an unused EMAX x HIDDEN region + xA / xB (2 x _WGS_XROWS x HIDDEN).
    The kernel leaves it ready for the next launch. The unused regions keep the allocation sizes unchanged.
    """
    return [
        torch.zeros(8 + 1024 + _EMAX + 4096, dtype=torch.int32, device=dev),
        torch.zeros(
            _EMAX + _EMAX * HIDDEN + _WGS_FIXF, dtype=torch.float32, device=dev
        ),
        torch.zeros(
            (_EMAX + 2 * _WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=dev
        ),
    ]


def shared_state(dev: torch.device) -> dict:
    """One scratch set per device: every MoE call on a device runs on the model's one forward stream
    (server modes that could run two at once are refused at load)."""
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    if idx not in _SHARED:
        _SHARED[idx] = {
            "scratch": _make_scratch(dev),
            "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
            # a regrouped launch's gathered rows, and the kernel's own sum of them (not used; see run_regrouped)
            "xbuf": torch.zeros(
                (CHUNK_TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev
            ),
            "obuf": torch.zeros(
                (CHUNK_TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev
            ),
        }
    return _SHARED[idx]


class FastMoe:
    """One layer's fast path: its compiled extension and the launcher's weight tensors.

    weights = [gate/up bank, gate/up global scales, down bank, down global scales, norm w'] (see
    wgs_moe_forward); the layer owns them as non-persistent buffers.
    """

    def __init__(
        self,
        *,
        weights: list,
        local_start: int,
        defines: tuple,
        ext,
        post_expert_norm,
        device,
    ):
        self.weights = weights
        self.local_start = local_start
        self.defines = defines
        self.ext = ext
        self.device = device
        # The owning layer's buffer dict (set at admission); a replaced bank means a device move or offload.
        self.owner_buffers = None
        # Not registered as a submodule: the norm already belongs to the experts module.
        object.__setattr__(self, "post_expert_norm", post_expert_norm)

    @property
    def w13_global_scale(self) -> torch.Tensor:
        return self.weights[1]

    @property
    def w2_global_scale(self) -> torch.Tensor:
        return self.weights[3]

    @property
    def norm_weight(self) -> torch.Tensor:
        """w' of the post-expert norm (bf16): the kernel applies the gain 1 + w'."""
        return self.weights[4]

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        post_expert_norm,
    ):
        self._check_call(hidden_states, topk_ids, topk_weights, post_expert_norm)
        return run(self, x=hidden_states, ids=topk_ids, tw=topk_weights)

    def forward_regrouped(
        self,
        *,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        post_expert_norm,
        out: torch.Tensor,
    ) -> None:
        """A large call (the experts layer's eager graph node): forward's result, written to out, from the kernel
        run on routes regrouped by expert; the chunk loop if the load-time regroup check failed in this process."""
        self._check_call(hidden_states, topk_ids, topk_weights, post_expert_norm)
        if (
            out.shape != hidden_states.shape
            or out.dtype != torch.bfloat16
            or out.device != self.device
            or not out.is_contiguous()
        ):
            raise RuntimeError(
                f"fast MoE: want a contiguous bf16 output shaped like the input, got {out.dtype} {tuple(out.shape)}"
            )
        if REGROUP_FAILED:
            out.copy_(run(self, x=hidden_states, ids=topk_ids, tw=topk_weights))
            return
        run_regrouped(self, x=hidden_states, ids=topk_ids, tw=topk_weights, out=out)

    def _check_call(self, hidden_states, topk_ids, topk_weights, post_expert_norm):
        # Host-side metadata checks only (graph-safe). The checkpoint weights are gone, so a mismatch cannot
        # fall back: fail loudly instead of computing something else.
        if post_expert_norm is not self.post_expert_norm:
            raise RuntimeError(
                "fast MoE: post_expert_norm differs from the module bound at load"
            )
        if hidden_states.dtype != torch.bfloat16 or hidden_states.shape[-1] != HIDDEN:
            raise RuntimeError(
                f"fast MoE: want bf16 [T, {HIDDEN}], got {hidden_states.dtype} {tuple(hidden_states.shape)}"
            )
        if hidden_states.device != self.device:
            raise RuntimeError(
                f"fast MoE: input on {hidden_states.device}, banks on {self.device}"
            )
        if self.owner_buffers is not None and (
            self.owner_buffers.get("_fast_moe_w13_bank") is not self.weights[0]
        ):
            raise RuntimeError(
                "fast MoE: banks replaced after admission (device move or offload)"
            )
        if topk_ids.shape[-1] != TOP_K or topk_weights.shape != topk_ids.shape:
            raise RuntimeError(
                f"fast MoE: want top-{TOP_K} ids/weights, got {tuple(topk_ids.shape)} / {tuple(topk_weights.shape)}"
            )


def run(
    fast: FastMoe, *, x: torch.Tensor, ids: torch.Tensor, tw: torch.Tensor
) -> torch.Tensor:
    """Global expert ids in, this rank's normalized top-k sum out (bf16)."""
    x = x.contiguous()
    m = x.shape[0]
    ids = ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:  # the WGS routing loads topk_ids 16 B at a time
        ids = ids.clone()
    tw = tw.to(torch.float32).contiguous()
    out = torch.empty((m, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if m == 0:
        return out
    sh = shared_state(x.device)
    for m0 in range(0, m, CHUNK_TOKENS):
        m1 = min(m, m0 + CHUNK_TOKENS)
        fast.ext.wgs_moe_forward(
            fast.weights,
            sh["scratch"],
            x[m0:m1],
            ids[m0:m1],
            tw[m0:m1],
            out[m0:m1],
            fast.local_start,
            LOCAL_EXPERTS,
            sh["grid"],
        )
    return out


class RoutePlan(NamedTuple):
    """One regrouped pass (plan_routes): rows in expert order, in slots of JOB_TOKENS rows of one expert.

    rows: a multiple of JOB_TOKENS. row_token [rows] int64: each row's token (padding rows: token 0).
    row_ids [rows, TOP_K] int32: column 0 the global id of the row's expert (padding rows too), then -1.
    row_tw [rows, TOP_K] FP32 zeros: the kernel's own sum of the rows is not used.
    pos [M, TOP_K] int32: the row of each local (token, slot), -1 for the other slots.
    """

    rows: int
    row_token: torch.Tensor
    row_ids: torch.Tensor
    row_tw: torch.Tensor
    pos: torch.Tensor


def regroup_min_tokens(top_k: int, global_experts: int) -> int:
    """The smallest call that regroups: tokens x top_k >= REGROUP_JOBS_PER_EXPERT x JOB_TOKENS x global experts."""
    routes = REGROUP_JOBS_PER_EXPERT * JOB_TOKENS * global_experts
    return -(-routes // top_k)


def regroup_rows_cap(m: int) -> int:
    """Rows of a pass's route output for m tokens: a bound for any routing (TOP_K routes per token plus at most
    JOB_TOKENS - 1 padding rows per expert) in whole launches, at most REGROUP_MAX_ROWS. It depends on m only, so
    the allocator sees one size per token count."""
    bound = TOP_K * m + LOCAL_EXPERTS * (JOB_TOKENS - 1)
    return min(REGROUP_MAX_ROWS, CHUNK_TOKENS * -(-bound // CHUNK_TOKENS))


def count_routes(ids: torch.Tensor, lo: int) -> tuple:
    """(the local expert of each (token, slot), LOCAL_EXPERTS where it is not this rank's; the routes per local
    expert on the device; the same counts as host ints). The host copy is a regrouped pass's one sync."""
    local = ids.to(torch.int64) - lo
    le = torch.where((local >= 0) & (local < LOCAL_EXPERTS), local, LOCAL_EXPERTS)
    counts = torch.bincount(le.view(-1), minlength=LOCAL_EXPERTS + 1)[:LOCAL_EXPERTS]
    return le, counts, counts.tolist()


def plan_routes(
    le: torch.Tensor, counts: torch.Tensor, host_counts: list, *, lo: int
) -> RoutePlan:
    """The rows of a regrouped pass, from count_routes: this rank's routes in (expert, token, slot) order, each
    expert's padded to whole slots of JOB_TOKENS rows. A launch of CHUNK_TOKENS rows then holds whole slots of one
    route per row, and the kernel's own expert sort (route() in csrc/wgs_common.cuh, stable in entry order) keeps
    them in row order, so a launch's ybuf rows are its rows. Padding rows run token 0 through their slot's expert
    (finite work that pos never points to)."""
    m = le.shape[0]
    n = m * TOP_K
    dev = le.device
    routes = sum(host_counts)
    rows = sum(JOB_TOKENS * -(-c // JOB_TOKENS) for c in host_counts)
    flat = le.view(-1)
    # One sort of unique keys: the local routes come first, by (expert, token, slot).
    entry = torch.sort(flat * n + torch.arange(n, device=dev)).indices[:routes]
    expert = flat[entry]
    slot_rows = (counts + JOB_TOKENS - 1) // JOB_TOKENS * JOB_TOKENS
    start = torch.cumsum(slot_rows, 0) - slot_rows  # each expert's first row
    first = torch.cumsum(counts, 0) - counts  # each expert's first sorted route
    row = start[expert] + torch.arange(routes, device=dev) - first[expert]
    row_token = torch.zeros(rows, dtype=torch.int64, device=dev)
    row_token[row] = entry // TOP_K
    row_ids = torch.full((rows, TOP_K), -1, dtype=torch.int32, device=dev)
    row_ids[:, 0] = lo + torch.repeat_interleave(
        torch.arange(LOCAL_EXPERTS, device=dev), slot_rows, output_size=rows
    )
    pos = torch.full((n,), -1, dtype=torch.int32, device=dev)
    pos[entry] = row.to(torch.int32)
    row_tw = torch.zeros((rows, TOP_K), dtype=torch.float32, device=dev)
    return RoutePlan(rows, row_token, row_ids, row_tw, pos.view(m, TOP_K))


def copy_route_rows(y: torch.Tensor, ybuf: torch.Tensor, a: int, b: int) -> None:
    """Rows a..b of a pass: one launch's per-route FP32 output, which the kernel leaves in ybuf in the launch's
    row order (see plan_routes)."""
    y[a:b].copy_(ybuf[: b - a])


def run_regrouped(
    fast: FastMoe,
    x: torch.Tensor,
    ids: torch.Tensor,
    tw: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Global expert ids in, this rank's normalized top-k sum written to out (bf16): run's result, from the kernel
    run on regrouped routes (plan_routes), the per-route rows kept (copy_route_rows) and summed per token in slot
    order (finalize.route_norm_weighted_sum, stock's finalize arithmetic). The jobs differ from run's chunks, so
    stream-K partial sums can group differently in FP32."""
    x = x.contiguous()
    tw = tw.to(torch.float32).contiguous()
    if x.shape[0] == 0:
        return
    if ids.is_cuda and ids.dtype == torch.int32:
        from sglang.srt.layers.moe.muse_spark_wgs import route_plan

        # A bounded on-device scan reconstructs the same recursive split as
        # the general planner. Exceptionally large plans use the general path.
        leaves = route_plan.compatible_leaves(
            x.shape[0], LOCAL_EXPERTS, TOP_K, JOB_TOKENS, REGROUP_MAX_ROWS
        )
        if leaves <= 64:
            _run_device_grouped(fast, x, ids.contiguous(), tw, out)
            return
    _regroup_pass(
        fast, shared_state(x.device), x=x, ids=ids.contiguous(), tw=tw, out=out
    )


def _run_device_grouped(fast, x, ids, tw, out):
    from sglang.srt.layers.moe.muse_spark_wgs import route_plan

    sms = shared_state(x.device)["grid"]
    owners, tokens, pos, bounds = route_plan.compatible_rows(
        ids, fast.local_start, LOCAL_EXPERTS, JOB_TOKENS, REGROUP_MAX_ROWS
    )
    # All potential passes reuse the same stream-ordered storage. The row
    # bound holds even when every route on every token belongs to this rank.
    shape = (tokens.shape[1], HIDDEN)
    workspace = torch.empty(shape, dtype=torch.float32, device=x.device)
    intermediate = torch.empty(shape, dtype=torch.bfloat16, device=x.device)
    partials = torch.empty(
        (4 * sms, JOB_TOKENS, 256), dtype=torch.float32, device=x.device
    )
    for j in range(owners.shape[0]):
        fast.ext.wgs_grouped_forward(
            fast.weights,
            owners[j],
            tokens[j],
            x,
            workspace,
            intermediate,
            partials,
            owners.shape[1] - 1,
            sms,
        )
        finalize.route_norm_pass(
            workspace, pos, tw, out, bounds[j], eps=POST_NORM_EPS, programs=4 * sms
        )


def _regroup_pass(fast: FastMoe, sh: dict, *, x, ids, tw, out) -> None:
    # Tile indices and histogram prefixes are int32. Keep the general planner
    # for other integer widths and an unusually large unsplit input.
    tiled = ids.is_cuda and ids.dtype == torch.int32 and ids.numel() < 2**30
    if tiled:
        from sglang.srt.layers.moe.muse_spark_wgs import route_plan

        prefix = route_plan.count_tiles(ids, fast.local_start, LOCAL_EXPERTS)
        host_counts = prefix[-1].tolist()
    else:
        le, counts, host_counts = count_routes(ids, fast.local_start)
    if sum(host_counts) == 0:
        # no local route: exactly +0, as the kernel and stock give
        out.zero_()
        return
    rows = sum(JOB_TOKENS * -(-c // JOB_TOKENS) for c in host_counts)
    if rows > REGROUP_MAX_ROWS:
        # Split the tokens in half: a token has at most TOP_K routes, so small enough halves always fit.
        h = x.shape[0] // 2
        for s in (slice(0, h), slice(h, None)):
            _regroup_pass(fast, sh, x=x[s], ids=ids[s], tw=tw[s], out=out[s])
        return
    if tiled:
        plan = RoutePlan(
            rows, *route_plan.make_rows(ids, prefix, fast.local_start, rows, JOB_TOKENS)
        )
    else:
        plan = plan_routes(le, counts, host_counts, lo=fast.local_start)
    y = torch.empty(
        (regroup_rows_cap(x.shape[0]), HIDDEN), dtype=torch.float32, device=x.device
    )
    ybuf = sh["scratch"][1][_EMAX : _EMAX + CHUNK_TOKENS * HIDDEN].view(
        CHUNK_TOKENS, HIDDEN
    )
    xbuf, obuf = sh["xbuf"], sh["obuf"]
    for a in range(0, plan.rows, CHUNK_TOKENS):
        b = min(plan.rows, a + CHUNK_TOKENS)
        torch.index_select(x, 0, plan.row_token[a:b], out=xbuf[: b - a])
        fast.ext.wgs_moe_forward(
            fast.weights,
            sh["scratch"],
            xbuf[: b - a],
            plan.row_ids[a:b],
            plan.row_tw[a:b],
            obuf[: b - a],
            fast.local_start,
            LOCAL_EXPERTS,
            sh["grid"],
        )
        copy_route_rows(y, ybuf, a, b)
    finalize.route_norm_weighted_sum(y, plan.pos, tw, out, eps=POST_NORM_EPS)
