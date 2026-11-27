"""okc_prefill: prefill-size (T >= 1024) routed-expert path for Muse Spark's NVFP4 Marlin experts, sm_90a.

Stock runs two Marlin W4A16 GEMMs per layer (mma.sync, ~24% of the BF16 peak at 512 rows per expert). This path instead, per
block of <= 8192 tokens:
  1. sorts the local (token, slot) routes by expert (one host sync for the 33 expert boundaries),
  2. dequantizes 1-2 experts at a time from the Marlin tensors SGLang already holds into persistent BF16 scratch (okc_dq.cu,
     exact: e2m1 * e4m3 scale fits BF16; global scale excluded),
  3. runs torch's CUTLASS grouped GEMM (BF16 wgmma, FP32 accumulation) on tiles of <= 2048 rows, gather and SwiGLU included,
  4. applies Marlin's epilogue exactly: bf16(acc) * bf16(global scale), writes the block's expert outputs into persistent
     scratch, then runs the stock finalization (post-expert norm + weighted sum) on the block.
The dequant of chunk i+1 (side stream, double-buffered scratch) overlaps the GEMM of chunk i.
Memory: one persistent allocation (~736 MiB at K=inter=4096, topk=8) made at weight load before KV sizing, plus torch's GEMM
outputs (<= 2048 rows) and small index tensors; nothing scales with T beyond the [T, K] output stock also returns.
Every failure (build, shape, exception, self-test, graph capture) falls back to stock Marlin. The startup self-test runs this
same tiled path against stock Marlin on the real weights of the first layer and times both (graph-break emulation included);
the path is enabled only where it is correct and more than 5% faster, and the decision is all-reduced (min) over the TP group.
A second, Marlin-only knob (tier 1): moe block size for 256 < T <= 3072, picked by the same kind of startup A/B.
Log: grep "OKC-COMPONENT moe_prefill" and "OKC-COMPONENT moe_marlin_blocks" (TP0, before serving).
"""
from __future__ import annotations

import logging
import os
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "okc_dq.cu")
_MODS: dict = {}
_HW: dict = {}
_NODE: dict = {}

_TOPK_DEFAULT = 8
# level -> smallest token count (rows of hidden_states per GPU) served by the grouped-GEMM path
_LEVEL_MIN_T = (None, 16384, 5049, 1024)
_T_GRID = (1024, 5049, 16384)  # self-test token counts, ascending; the production chunk sizes
_BS_GRID = (384, 768, 1536, 2560)  # tier 1 self-test token counts
_BS_CANDS = (16, 32, 48, 64)  # Marlin moe_block_size values compared with the stock choice
_BS_MIN_T, _BS_MAX_T = 256, 3072  # tier 1 applies for _BS_MIN_T < T <= _BS_MAX_T only (T <= 256: safe1 / stock untouched)
_TB = 8192  # tokens per block: expert outputs of one block live in persistent scratch (tb*topk*K bf16 = 512 MiB)
_RT = 2048  # rows per GEMM tile (a, inter scratch; torch's GEMM outputs are at most rt rows)
_W_BYTES = 192 << 20  # dequantized expert weights, split in nbuf buffers (one expert is 96 MiB at K=inter=4096)
_MIN_SPEEDUP = 1.05  # tier 2 must beat Marlin by more than 5%
_BS_MIN_SPEEDUP = 1.03
_REL_L2_TOL = 2.5e-3  # ||new - stock|| / ||stock|| over valid slots; bf16 rounding noise is ~4e-4, a wrong layout gives ~1
_MAX_REL_TOL = 0.05  # max |new - stock| / max |stock|
_GS_UNBIAS = 2.0**-119  # Marlin stores bf16(gs) * 2^(126-7) (nvfp4_marlin_process_global_scale)
_MARLIN_BS_LOOP = (8, 16, 32, 48, 64)

_ST = {
    "status": "disabled", "reason": "not_started", "selftest": "skip", "err": "-", "level": 0, "nbuf": 1,
    "bs_table": None, "tested": False, "detail": "", "bs_status": "disabled", "bs_reason": "not_started",
}


def _short(exc: BaseException) -> str:
    return (type(exc).__name__ + ":" + str(exc)).replace("\n", " ").replace("\r", " ")[:200]


def _is_rank0() -> bool:
    try:
        return (not torch.distributed.is_initialized()) or torch.distributed.get_rank() == 0
    except Exception:  # noqa: BLE001
        return True


def _log(msg: str, *args) -> None:
    if _is_rank0():
        logger.info(msg, *args)


def _env_off() -> bool:
    return os.environ.get("OKC_PREFILL", "1") == "0"


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _build():
    if "dq" not in _MODS:
        from torch.utils.cpp_extension import load

        _MODS["dq"] = load(
            name="okc_dq_v1",
            sources=[_SRC],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--expt-relaxed-constexpr"],
            verbose=False,
        )
    return _MODS["dq"]


def prebuild() -> None:
    """Compile okc_dq.cu at model construction (before any graph capture); any failure leaves the stock path."""
    if _ST["reason"] != "not_started":
        return
    if _env_off():
        _ST.update(status="disabled", reason="env_off", bs_status="disabled", bs_reason="env_off")
        return
    if not _is_sm90():
        _ST.update(status="disabled", reason="not_sm90", bs_status="disabled", bs_reason="not_sm90")
        return
    _ST.update(status="pending", reason="awaiting_selftest", bs_status="pending", bs_reason="awaiting_selftest")
    try:
        _build()
    except Exception as exc:  # noqa: BLE001
        _ST.update(status="fallback", reason="build_failed", err=_short(exc))
        logger.warning("okc_prefill build failed, using stock Marlin: %s", _short(exc))


# ---------------------------------------------------------------------------------------------------------------- helpers
def _default_block_size(num_tokens: int, topk: int, num_local_experts: int) -> int:
    """The stock choice in MuseSpark1xFp4Experts._marlin_expert_outputs."""
    bs = _MARLIN_BS_LOOP[-1]
    for bs in _MARLIN_BS_LOOP:
        if num_tokens * topk / num_local_experts / bs < 0.9:
            break
    return bs


def _shapes_ok(experts, hidden_states: torch.Tensor) -> bool:
    try:
        w13, w2 = experts.w13_weight, experts.w2_weight
        k = hidden_states.shape[1]
        inter = w2.shape[1] * 16
        e = experts.num_local_experts
        return (
            hidden_states.dtype == torch.bfloat16
            and hidden_states.is_contiguous()
            and w13.dtype == torch.int32 and w2.dtype == torch.int32
            and w13.is_contiguous() and w2.is_contiguous()
            and experts.w13_weight_scale.is_contiguous() and experts.w2_weight_scale.is_contiguous()
            and experts.w13_weight_scale.element_size() == 1 and experts.w2_weight_scale.element_size() == 1
            and w13.shape == (e, k // 16, 4 * inter) and w2.shape == (e, inter // 16, 2 * k)
            and experts.w13_weight_scale.shape == (e, k // 16, 2 * inter)
            and experts.w2_weight_scale.shape == (e, inter // 16, k)
            and experts.w13_weight_scale_2.dtype == torch.bfloat16 and experts.w13_weight_scale_2.numel() == e
            and experts.w2_weight_scale_2.dtype == torch.bfloat16 and experts.w2_weight_scale_2.numel() == e
            and k % 128 == 0 and inter % 128 == 0
        )
    except Exception:  # noqa: BLE001
        return False


def _global_scales(experts):
    """bf16 effective global scales [E] (gate/up, down): the processed value times 2^-119, exact in bf16."""
    cached = getattr(experts, "_okc_pf_gs", None)
    if cached is None:
        g13 = (experts.w13_weight_scale_2.reshape(-1).float() * _GS_UNBIAS).to(torch.bfloat16)
        g2 = (experts.w2_weight_scale_2.reshape(-1).float() * _GS_UNBIAS).to(torch.bfloat16)
        cached = (g13, g2)
        object.__setattr__(experts, "_okc_pf_gs", cached)
    return cached


class _Hw:
    """Per-device persistent scratch (one allocation, made at weight load before KV sizing), side stream and reuse events.

    Layout (bf16 elements): outb [tb*topk*k] expert outputs of one token block | w [w_bytes/2] dequantized expert weights
    (nbuf buffers) | a [rt*k] gathered activations | inter [rt*inter] SwiGLU output. Nothing else is persistent.
    """

    def alloc(self, device, k: int, inter_n: int, topk: int, tb: int, rt: int, w_bytes: int):
        self.device, self.k, self.inter_n, self.topk, self.tb, self.rt, self.w_bytes = device, k, inter_n, topk, tb, rt, w_bytes
        self.eb = 3 * inter_n * k * 2  # bytes of one dequantized expert: gate+up (2*inter x k) and down (k x inter)
        sizes = (tb * topk * k, w_bytes // 2, rt * k, rt * inter_n)
        self.nbytes = sum(sizes) * 2
        self.buf = torch.empty(sum(sizes), dtype=torch.bfloat16, device=device)
        o, parts = 0, []
        for n in sizes:
            parts.append(self.buf[o:o + n])
            o += n
        self.outb, self.wbuf = parts[0], parts[1]
        self.a, self.inter = parts[2].view(rt, k), parts[3].view(rt, inter_n)

    def __init__(self, device: torch.device, k: int, inter_n: int, topk: int):
        self.alloc(device, k, inter_n, topk, _TB, _RT, _W_BYTES)
        self.stream = torch.cuda.Stream(device=device)
        self.ready = [torch.cuda.Event(), torch.cuda.Event()]
        self.done = [torch.cuda.Event(), torch.cuda.Event()]

    def chunk_experts(self, nbuf: int) -> int:
        return (self.w_bytes // nbuf) // self.eb

    def current(self):
        return torch.cuda.current_stream(self.device)

    def on_side(self):
        return torch.cuda.stream(self.stream)

    def hold(self, t: torch.Tensor) -> None:
        t.record_stream(self.stream)


def _make_hw(device: torch.device, k: int, inter_n: int, topk: int):
    return _Hw(device, k, inter_n, topk)


def _hw(device: torch.device, experts):
    key = (device.type, device.index)
    if key not in _HW:
        _HW[key] = _make_hw(device, experts.hidden_size, experts.w2_weight.shape[1] * 16, experts.top_k)
    return _HW[key]


def _grouped_mm(a: torch.Tensor, w_nk: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """a [rows, K] bf16 row-major; w_nk [G, N, K] bf16 contiguous (used as the column-major [G, K, N] operand); offs int32 [G]."""
    fn = getattr(torch.nn.functional, "grouped_mm", None) or torch._grouped_mm
    return fn(a, w_nk.transpose(1, 2), offs=offs)


def _silu_and_mul(x: torch.Tensor, out: torch.Tensor) -> None:
    from sglang.kernels.ops.activation.activation import silu_and_mul

    silu_and_mul(x, out)


def _dequant(q: torch.Tensor, s: torch.Tensor, ids: torch.Tensor, out: torch.Tensor) -> None:
    _MODS["dq"].run(q, s.view(torch.uint8), ids, out)


def _local_ids(experts, topk_ids: torch.Tensor) -> torch.Tensor:
    """Global top-k ids -> local expert ids (-1 for remote), exactly as MuseSpark1xFp4Experts._marlin_expert_outputs does."""
    ids = topk_ids.to(torch.int32)
    if experts._expert_map is not None:
        from sglang.srt.layers.moe.token_dispatcher.standard import _map_topk_ids_to_local_experts

        ids = _map_topk_ids_to_local_experts(ids, experts._expert_map)
    return ids.contiguous()


# --------------------------------------------------------------------------------------------------------------- pipeline
def _run_block(experts, hw, xb: torch.Tensor, lidb: torch.Tensor, nbuf: int) -> None:
    """Expert outputs of one token block (<= hw.tb tokens) into hw.outb viewed [tb, topk, K]; remote slots stay undefined.

    Only persistent scratch is written; the GEMM outputs (torch allocates them) are at most rt rows each.
    """
    dev = xb.device
    tb_, k = xb.shape
    topk = lidb.shape[1]
    e = experts.num_local_experts
    inter_n, rt = hw.inter_n, hw.rt
    n13 = 2 * inter_n
    ce = hw.chunk_experts(nbuf)
    if ce < 1 or tb_ > hw.tb or topk != hw.topk or k != hw.k:
        raise RuntimeError("okc_prefill: block does not fit the scratch")
    flat = lidb.reshape(-1)
    key = torch.where(flat >= 0, flat, torch.full_like(flat, e))
    sorted_key, order = torch.sort(key, stable=True)
    bounds = torch.searchsorted(sorted_key, torch.arange(e + 1, device=dev, dtype=sorted_key.dtype))
    b = bounds.tolist()  # the one host sync per block: first sorted row of each local expert
    rows = b[e]
    if rows == 0:
        return
    order_v = order[:rows]
    src_tok = order_v // topk
    row_e = sorted_key[:rows].long()
    g13, g2 = _global_scales(experts)
    gs13, gs2 = g13.index_select(0, row_e), g2.index_select(0, row_e)
    out2d = hw.outb[: tb_ * topk * k].view(tb_ * topk, k)

    active = [i for i in range(e) if b[i + 1] > b[i]]
    chunks, meta = [], []  # chunk: (experts, offset of their ids in meta, [(first row, one past last row, offset of tile offsets)])
    for i in range(0, len(active), ce):
        ch = active[i:i + ce]
        r0, r1 = b[ch[0]], b[ch[-1] + 1]
        ids_off = len(meta)
        meta.extend(ch)
        tiles = []
        for s0 in range(r0, r1, rt):
            s1 = min(s0 + rt, r1)
            tiles.append((s0, s1, len(meta)))
            meta.extend(min(max(b[c + 1], s0), s1) - s0 for c in ch)  # cumulative row ends of each expert inside the tile
        chunks.append((ch, ids_off, tiles))
    meta_dev = torch.tensor(meta, dtype=torch.int32).to(dev)
    main = hw.current()
    hw.stream.wait_stream(main)  # meta_dev and everything the dequant may read were produced on `main`
    hw.hold(meta_dev)
    half = hw.wbuf.numel() // nbuf
    bufs = [hw.wbuf[i * half:(i + 1) * half] for i in range(nbuf)]

    def views(bi: int, n: int):
        w13 = bufs[bi][: n * n13 * k].view(n, n13, k)
        w2 = bufs[bi][n * n13 * k: n * n13 * k + n * k * inter_n].view(n, k, inter_n)
        return w13, w2

    def issue(j: int) -> None:
        ch, ids_off, _ = chunks[j]
        bi = j % nbuf
        with hw.on_side():
            hw.stream.wait_event(hw.done[bi])  # the GEMMs that last read this buffer (previous chunk or previous call)
            w13, w2 = views(bi, len(ch))
            ids = meta_dev[ids_off:ids_off + len(ch)]
            _dequant(experts.w13_weight, experts.w13_weight_scale, ids, w13)
            _dequant(experts.w2_weight, experts.w2_weight_scale, ids, w2)
            hw.ready[bi].record(hw.stream)

    nxt = 0
    for j, (ch, _, tiles) in enumerate(chunks):
        while nxt < len(chunks) and nxt <= j + nbuf - 1:
            issue(nxt)
            nxt += 1
        bi = j % nbuf
        main.wait_event(hw.ready[bi])
        n = len(ch)
        w13, w2 = views(bi, n)
        for s0, s1, off in tiles:
            m = s1 - s0
            offs = meta_dev[off:off + n]
            a = hw.a[:m]
            torch.index_select(xb, 0, src_tok[s0:s1], out=a)
            y = _grouped_mm(a, w13, offs)
            y.mul_(gs13[s0:s1].unsqueeze(1))  # Marlin: bf16(acc) * bf16(global scale)
            it = hw.inter[:m]
            _silu_and_mul(y, it)
            y2 = _grouped_mm(it, w2, offs)
            y2.mul_(gs2[s0:s1].unsqueeze(1))
            out2d.index_copy_(0, order_v[s0:s1], y2)
        hw.done[bi].record(main)


def _final_tiled(experts, x: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor, nbuf: int, fin) -> torch.Tensor:
    """Routed experts plus finalization for [T, K] activations, tiled over token blocks of hw.tb tokens.

    fin(expert_outputs [tb, topk, K], scores, local_ids, t0, t1) -> [tb, K] (the post-expert norm + weighted sum).
    """
    dev = x.device
    t, k = x.shape
    topk = topk_ids.shape[1]
    lid = _local_ids(experts, topk_ids)
    hw = _hw(dev, experts)
    out = torch.empty((t, k), dtype=x.dtype, device=dev)
    for t0 in range(0, t, hw.tb):
        t1 = min(t0 + hw.tb, t)
        _run_block(experts, hw, x[t0:t1], lid[t0:t1], nbuf)
        eo = hw.outb[: (t1 - t0) * topk * k].view(t1 - t0, topk, k)
        out[t0:t1].copy_(fin(eo, topk_scores[t0:t1], lid[t0:t1], t0, t1))
    return out


def _real_fin(experts):
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum

    def fin(eo, sc, lid, t0, t1):
        return fused_post_expert_norm_weighted_sum(
            eo, sc, norm_weight=experts._post_expert_norm_weight, eps=experts._post_expert_norm_eps,
            weight_first=experts._post_expert_norm_weight_first, slot_expert_ids=lid,
        )

    return fin


def _stock_final(experts, x, topk_scores, topk_ids) -> torch.Tensor:
    eo, lid = experts._marlin_expert_outputs(x, topk_scores, topk_ids, _stock_only=True)
    return _real_fin(experts)(eo, topk_scores, lid, 0, x.shape[0])


# ----------------------------------------------------------------------------------------------------------------- entry
def _level_min_tokens() -> Optional[int]:
    return _LEVEL_MIN_T[_ST["level"]]


def _active() -> bool:
    return _ST["status"] == "enabled" and _ST["level"] > 0 and "dq" in _MODS


def block_size_override(num_tokens: int) -> Optional[int]:
    """Tier 1: Marlin moe_block_size chosen by the startup A/B for 256 < T <= 3072; None keeps the stock choice."""
    tbl = _ST["bs_table"]
    if not tbl or _ST["bs_status"] != "enabled" or not (_BS_MIN_T < num_tokens <= _BS_MAX_T):
        return None
    idx = 0
    for i, g in enumerate(_BS_GRID):
        if g <= num_tokens:
            idx = i
    return tbl[idx] or None


def _eager_final(experts, x, topk_scores, topk_ids) -> torch.Tensor:
    """The grouped-GEMM path with a runtime fallback to stock Marlin (a path failure never propagates)."""
    try:
        with torch.no_grad():
            return _final_tiled(experts, x, topk_scores, topk_ids, _ST["nbuf"], _real_fin(experts))
    except Exception as exc:  # noqa: BLE001
        _ST.update(status="fallback", reason="runtime_error", err=_short(exc))
        logger.warning("OKC-COMPONENT moe_prefill status=fallback reason=runtime_error selftest=pass err=%s", _short(exc))
        return _stock_final(experts, x, topk_scores, topk_ids)


def _get_node():
    if "n" not in _NODE:
        try:
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import eager_on_graph

            def impl(experts, hidden_states, topk_scores, topk_ids, out):
                out.copy_(_eager_final(experts, hidden_states, topk_scores, topk_ids))

            def stub(experts, hidden_states, topk_scores, topk_ids, out):
                return None  # capture pass only: contents are never consumed; warmup and replay run `impl`

            _NODE["n"] = eager_on_graph(True, capture_stub=stub)(impl)
        except Exception as exc:  # noqa: BLE001
            logger.warning("okc_prefill: no breakable-graph node (%s)", _short(exc))
            _NODE["n"] = None
    return _NODE["n"]


def forward(experts, hidden_states: torch.Tensor, topk_scores: torch.Tensor, topk_ids: torch.Tensor) -> Optional[torch.Tensor]:
    """Replacement for expert GEMMs + finalization ([T, K] out) when the grouped-GEMM path serves this size; else None (stock)."""
    if not _active() or not hidden_states.is_cuda:
        return None
    lo = _level_min_tokens()
    if lo is None or hidden_states.shape[0] < lo or not _shapes_ok(experts, hidden_states):
        return None
    if torch.cuda.is_current_stream_capturing():
        try:
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import is_in_breakable_cuda_graph

            if not is_in_breakable_cuda_graph():
                return None
        except Exception:  # noqa: BLE001
            return None
        node = _get_node()
        if node is None:
            return None
        out = torch.empty_like(hidden_states)  # graph-pool buffer; the eager node fills it on every replay
        node(experts, hidden_states, topk_scores, topk_ids, out)
        return out
    return _eager_final(experts, hidden_states, topk_scores, topk_ids)


# ------------------------------------------------------------------------------------------------------------- self-test
def _make_inputs(experts, t: int, gen: torch.Generator):
    dev = experts.w13_weight.device
    k, topk = experts.hidden_size, experts.top_k
    x = torch.randn(t, k, device=dev, dtype=torch.float32, generator=gen).to(torch.bfloat16)
    pop = torch.exp(0.5 * torch.randn(experts.global_num_experts, device=dev, generator=gen))  # skewed expert popularity
    ids = torch.multinomial(pop.expand(t, -1), topk, replacement=False, generator=gen).to(torch.int32)
    sc = torch.rand(t, topk, device=dev, generator=gen) + 0.1
    return x, (sc / sc.sum(-1, keepdim=True)).float(), ids


def _close(a: torch.Tensor, b: torch.Tensor):
    a, b = a.float(), b.float()
    if not bool(torch.isfinite(a).all()):
        return False, float("inf"), float("inf")
    den = float(b.norm()) + 1e-30
    rel = float((a - b).norm()) / den
    mx = float((a - b).abs().max()) / (float(b.abs().max()) + 1e-30)
    return (rel <= _REL_L2_TOL and mx <= _MAX_REL_TOL), rel, mx


def _bench(fn, iters: int = 3) -> float:
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


# Allowance for the two extra graph-segment boundaries (end one captured segment, replay the next) that the eager node costs
# in serving and that an eager benchmark cannot show; unmeasured, deliberately on the pessimistic side.
_BREAK_OVERHEAD_S = 100e-6


def _bench_as_node(fn, x, iters: int = 3) -> float:
    """Time the grouped-GEMM path as the breakable-graph eager node runs it in serving.

    Per call: the GPU is drained first (the preceding captured segment must finish before the node's host sync can return, so
    its launches start on an idle GPU), then the whole tiled path (per block: sort + host sync + dequant + both GEMMs + epilogue
    + scatter + finalization), then the node's output copy (`out.copy_` into the graph-pool buffer). Wall clock covers all of it,
    plus _BREAK_OVERHEAD_S per call.
    """
    sink = torch.empty_like(x)

    def one():
        torch.cuda.synchronize()
        sink.copy_(fn())

    return _bench(one, iters) + _BREAK_OVERHEAD_S


def _stock(experts, x, sc, ids, bs=None):
    return experts._marlin_expert_outputs(x, sc, ids, _stock_only=True, _block_size_m=bs)


def _synth_fin(k: int, device):
    """Finalization with a synthetic post-expert norm weight (the real one is set later, in the first forward); same kernel."""
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum

    w = (1.0 + 0.1 * torch.randn(k, device=device, generator=torch.Generator(device=device).manual_seed(5))).to(torch.bfloat16)

    def fin(eo, sc, lid, t0, t1):
        return fused_post_expert_norm_weighted_sum(eo, sc, norm_weight=w, eps=1e-8, weight_first=True, slot_expert_ids=lid)

    return fin


def _tier2(experts, res: dict) -> None:
    """Runs the shipped tiled path (_final_tiled: persistent scratch, token blocks, row tiles) against stock Marlin."""
    dev = experts.w13_weight.device
    gen = torch.Generator(device=dev)
    gen.manual_seed(20260613)
    detail = []
    best_nbuf, level = 1, 0
    passed = {}
    fin = _synth_fin(experts.hidden_size, dev)
    for t in sorted(_T_GRID, reverse=True):
        x, sc, ids = _make_inputs(experts, t, gen)
        ref, lid = _stock(experts, x, sc, ids)
        mask = lid >= 0
        t_stock = _bench(lambda: _stock_with_fin(experts, x, sc, ids, fin))
        trials = (2, 1) if t == _T_GRID[-1] else (best_nbuf,)
        best = None
        for nb in trials:
            try:
                cap = torch.empty_like(ref)  # expert outputs seen at the finalization input (correctness check)

                def capfin(eo, s_, l_, t0, t1):
                    cap[t0:t1].copy_(eo)
                    return eo[:, 0]

                _final_tiled(experts, x, sc, ids, nb, capfin)
                ok, rel, mx = _close(cap[mask], ref[mask])
                del cap
                t_new = _bench_as_node(lambda: _final_tiled(experts, x, sc, ids, nb, fin), x) if ok else float("inf")
            except Exception as exc:  # noqa: BLE001
                ok, rel, mx, t_new = False, float("inf"), float("inf"), float("inf")
                res["err"] = _short(exc)
            detail.append(f"T={t} nbuf={nb} stock_ms={t_stock * 1e3:.2f} new_ms={t_new * 1e3:.2f} rel_l2={rel:.2e} max_rel={mx:.2e} ok={int(ok)}")
            if ok and (best is None or t_new < best[1]):
                best = (nb, t_new)
        good = best is not None and best[1] * _MIN_SPEEDUP < t_stock
        passed[t] = good
        if t == _T_GRID[-1] and best is not None:
            best_nbuf = best[0]
        del x, sc, ids, ref, lid, mask
    for lv, lo in ((3, _T_GRID[0]), (2, _T_GRID[1]), (1, _T_GRID[2])):
        if all(passed[t] for t in _T_GRID if t >= lo):
            level = lv
            break
    res.update(level=level, nbuf=best_nbuf)
    res["detail"] += " | ".join(detail)


def _stock_with_fin(experts, x, sc, ids, fin):
    eo, lid = _stock(experts, x, sc, ids)
    return fin(eo, sc, lid, 0, x.shape[0])


def _tier1(experts, res: dict) -> None:
    gen = torch.Generator(device=experts.w13_weight.device)
    gen.manual_seed(20260614)
    table, detail = [], []
    e = experts.num_local_experts
    for t in _BS_GRID:
        x, sc, ids = _make_inputs(experts, t, gen)
        ref, lid = _stock(experts, x, sc, ids)
        mask = lid >= 0
        default = _default_block_size(t, experts.top_k, e)
        t_def = _bench(lambda: _stock(experts, x, sc, ids))
        pick, t_pick = 0, t_def
        for bs in _BS_CANDS:
            if bs == default:
                continue
            try:
                new, _ = _stock(experts, x, sc, ids, bs)
                ok, rel, _ = _close(new[mask], ref[mask])
                t_c = _bench(lambda: _stock(experts, x, sc, ids, bs)) if ok else float("inf")
            except Exception:  # noqa: BLE001
                ok, t_c = False, float("inf")
            if ok and t_c * _BS_MIN_SPEEDUP < t_pick:
                pick, t_pick = bs, t_c
        detail.append(f"T={t} default_bs={default} default_ms={t_def * 1e3:.3f} pick={pick} pick_ms={t_pick * 1e3:.3f}")
        table.append(pick)
        del x, sc, ids, ref, lid, mask
    res["bs"] = table
    res["bs_detail"] = " | ".join(detail)


def _consensus(res: dict) -> dict:
    """min over the TP group (CPU group, never CUDA): disabled anywhere -> disabled everywhere."""
    vec = [res["level"], res["nbuf"]] + [int(v) for v in res["bs"]]
    try:
        from sglang.srt.distributed import get_tp_group

        grp = get_tp_group()
        if getattr(grp, "world_size", 1) > 1 and grp.cpu_group is not None:
            tens = torch.tensor(vec, dtype=torch.int32)
            torch.distributed.all_reduce(tens, op=torch.distributed.ReduceOp.MIN, group=grp.cpu_group)
            vec = [int(v) for v in tens.tolist()]
    except Exception as exc:  # noqa: BLE001
        # cannot agree with the other ranks: stay on stock everywhere that fails here (others reduce with their own result)
        res["err"] = _short(exc)
        vec = [0, 1] + [0] * len(res["bs"])
    res["level"], res["nbuf"], res["bs"] = vec[0], vec[1], vec[2:]
    return res


@torch.no_grad()
def selftest(experts) -> None:
    """Run once, on the first Marlin experts module after its weights are processed (real weights, real routing shape)."""
    if _ST["tested"]:
        return
    _ST["tested"] = True
    res = {"level": 0, "nbuf": 1, "bs": [0] * len(_BS_GRID), "err": "-", "detail": "", "bs_detail": "", "skip2": True, "skip1": True}
    if _ST["status"] == "pending" and hasattr(experts, "_marlin_expert_outputs") and torch.cuda.is_available():
        try:
            if "dq" in _MODS and _shapes_ok(experts, torch.empty(1, experts.hidden_size, dtype=torch.bfloat16)):
                res["skip2"] = False
                _tier2(experts, res)
        except Exception as exc:  # noqa: BLE001
            res.update(level=0, err=_short(exc))
        try:
            res["skip1"] = False
            _tier1(experts, res)
        except Exception as exc:  # noqa: BLE001
            res.update(bs=[0] * len(_BS_GRID), err=_short(exc))
    res = _consensus(res)
    try:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    lvl, bs = res["level"], res["bs"]
    if lvl == 0:
        _HW.clear()  # tier 2 not shipping: give the persistent scratch back (still before KV sizing)
        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass
    if _ST["status"] == "pending":
        _ST.update(level=lvl, nbuf=res["nbuf"], bs_table=bs if any(bs) else None, detail=res["detail"])
        if lvl > 0:
            _ST.update(status="enabled", reason=f"T>={_LEVEL_MIN_T[lvl]}", selftest="pass", err="-")
        else:
            _ST.update(status="disabled", reason="not_faster_or_mismatch" if not res["skip2"] else "skipped", selftest="fail" if not res["skip2"] else "skip", err=res["err"])
        if any(bs):
            _ST.update(bs_status="enabled", bs_reason="ab_table")
        else:
            _ST.update(bs_status="disabled", bs_reason="no_gain")
    _log(
        "OKC-COMPONENT moe_prefill status=%s reason=%s selftest=%s err=%s",
        _ST["status"], _ST["reason"], _ST["selftest"], _ST["err"],
    )
    _log("OKC-DETAIL moe_prefill level=%d nbuf=%d scratch_mb=%d %s", _ST["level"], _ST["nbuf"], sum(h.nbytes for h in _HW.values()) >> 20, _ST["detail"])
    _log(
        "OKC-COMPONENT moe_marlin_blocks status=%s reason=%s selftest=%s err=%s table=%s grid=%s",
        _ST["bs_status"], _ST["bs_reason"], "pass" if _ST["bs_table"] else "skip", "-", _ST["bs_table"], list(_BS_GRID),
    )
    _log("OKC-DETAIL moe_marlin_blocks %s", res.get("bs_detail", ""))
