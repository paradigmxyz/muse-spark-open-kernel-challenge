"""MoE prefill path (T >= okc_moe.PREFILL_MIN_TOKENS): grouped NVFP4 GEMMs on the decode kernel's weight image. The persistent kernel (w4fp) is adapted from keell0renz/muse-open-kernel-challenge 890809c (moe_fused_persistent, Apache-2.0)."""

from __future__ import annotations

import ctypes
import logging

import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.layers import okc_gemm
from sglang.srt.runtime_context import get_context, get_forward, get_schedule

_CPP = """
#include <torch/extension.h>
void w4_grouped_rs(torch::Tensor a, torch::Tensor w, torch::Tensor wx, torch::Tensor cnt, torch::Tensor start, torch::Tensor d, int64_t N,
                   int64_t nt, int64_t maxrows, torch::Tensor gs, torch::Tensor pw, torch::Tensor ss);
std::vector<torch::Tensor> w4_route(torch::Tensor ids, torch::Tensor ls, int64_t mmax, int64_t nl);
std::vector<torch::Tensor> w4_route_dst(torch::Tensor ids, torch::Tensor ls, int64_t mmax, int64_t nl, torch::Tensor bases);
void w4_fused(torch::Tensor a, torch::Tensor w1, torch::Tensor w2, torch::Tensor x1, torch::Tensor x2, torch::Tensor cnt,
              torch::Tensor start, torch::Tensor a2, torch::Tensor gs, torch::Tensor pw, torch::Tensor ss, int64_t pairs,
              torch::Tensor dst, torch::Tensor inv, std::vector<int64_t> fx);
void m1rs_wait(torch::Tensor ctl, int64_t want);
void m1rs_push(torch::Tensor ss, torch::Tensor dst, torch::Tensor sig);
void sp_cols_push(torch::Tensor x, torch::Tensor dst, int64_t rank, torch::Tensor sig);
void sp_push(torch::Tensor x, torch::Tensor dst, torch::Tensor sig, int64_t rank, int64_t off);
void sp_xchg(torch::Tensor x, torch::Tensor dst, torch::Tensor sig, torch::Tensor ctl, std::vector<int64_t> a);
void w4_pull(torch::Tensor plan, torch::Tensor peers, torch::Tensor d13, torch::Tensor d2, int64_t rank);
std::vector<torch::Tensor> w4_plan(torch::Tensor ids, torch::Tensor own13, torch::Tensor own2, torch::Tensor all13,
                                   torch::Tensor all2, int64_t rank, int64_t slots, int64_t pen);
"""
HIDDEN = 4096
INTERMEDIATE = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
LOCAL_BINS = LOCAL_EXPERTS + min(8, max(4, envs.SGLANG_OPT_MUSE_MOE_REPLICAS.get()))
EP_RANKS = 8
REPLICA_MIN_TOKENS = 8192
PF_BAL = envs.SGLANG_OPT_MUSE_MOE_PF_BAL.get()
SS64 = envs.SGLANG_OPT_MUSE_MOE_SS64.get()
_PEN, _FREE = (int(v) for v in envs.SGLANG_OPT_MUSE_MOE_PF_BAL_ARGS.get())
REPLICA_PULL_NS = _PEN if PF_BAL & 2 else 137600
GROUP_ALIGN = 16
COMBINE_C = 1024
POST_NORM_EPS = 1e-8
TILE_SMALL, TILE_MID, TILE_BIG = 1129, 1130, 1256
BIG_TILE_MIN_TOKENS = 8192
FUSED_MIN_TOKENS = envs.SGLANG_OPT_MUSE_MOE_FUSED_MIN_TOKENS.get()
FUSED_MAX_TILES = 4096
M1RS_MAX_TOKENS = 32768
PLANE_MAX_TOKENS = (FUSED_MAX_TILES - LOCAL_BINS - 1) * 32
WIN_TOKENS, WIN_SPLIT = 16384, 4
WIN_IN_KERNEL = envs.SGLANG_OPT_MUSE_MOE_W4FP_WINDOWS.get()
M1RS_ROW = HIDDEN + 32
M1RS_SLOT_BYTES = M1RS_MAX_TOKENS // EP_RANKS * TOP_K * M1RS_ROW * 2
FETCH_OFF = M1RS_SLOT_BYTES + 128


logger = logging.getLogger(__name__)
_mods = {}
_rep_cache = {}


def _size_planes(tokens: int | None = None) -> None:
    global M1RS_MAX_TOKENS, M1RS_SLOT_BYTES, FETCH_OFF, SPO_ROWS
    if tokens is None and get_context().is_config_namespace_published("schedule"):
        tokens = get_schedule().chunked_prefill_size
    M1RS_MAX_TOKENS = max(32768, min(tokens or M1RS_MAX_TOKENS, PLANE_MAX_TOKENS))
    M1RS_SLOT_BYTES = M1RS_MAX_TOKENS // EP_RANKS * TOP_K * M1RS_ROW * 2
    FETCH_OFF, SPO_ROWS = M1RS_SLOT_BYTES + 128, M1RS_MAX_TOKENS // EP_RANKS


def _windows(mmax: int) -> tuple[int, int]:
    win = min(mmax, max(WIN_TOKENS * TOP_K + LOCAL_BINS * GROUP_ALIGN, -(-mmax // (WIN_SPLIT * GROUP_ALIGN)) * GROUP_ALIGN))
    return win, -(-mmax // win)


def _warn_once(why: str) -> None:
    if why not in _rep_cache.setdefault("why", set()):
        _rep_cache["why"].add(why)
        logger.warning(why)


_PH = (("auto step = [&](int kg, int buf, int k4n) {\n", "auto run = [&](auto kcc) {\nconstexpr int kc = decltype(kcc)::value;\n"
        "auto step = [&](int kg, int buf, int k4n) {\n", 1),
       ("decode(0, 0, 0);\nfor (int kg = 0; kg < 64; kg += 4) {", "decode(0, 0, 0);\n#pragma unroll 1\nfor (int kg = 0; kg < 64; kg += 4) {", 1),
       ("pin(acc);\nconst int warp = tw >> 5;", "};\nswitch (kc) {\n" + "".join(f"case {k}: run(std::integral_constant<int, {k}>{{}}); break;\n" for k in range(6))
        + "default: run(std::integral_constant<int, 6>{}); break;\n}\npin(acc);\nconst int warp = tw >> 5;", 1))
_PW = (("int want, S, nap;", "int want, S, nap, lo = 0, hi = 1 << 30;", 1),
       ("if (tid < NB)\nscnt[tid] = p.cnt[tid], sst[tid] = p.start[tid];\n", "int c0 = 0;\nif (tid < NB) {\nconst int s = p.start[tid], s0 = max(s, p.lo);\n"
        "c0 = scnt[tid] = max(min(s + p.cnt[tid], p.hi) - s0, 0), sst[tid] = s0 - p.lo;\n}\nif (!__syncthreads_or(c0))\nreturn;\n", 1),
       ("const int c = p.cnt[x];", "const int c = scnt[x];", 1),
       ("fx.size() == 12 &&", "(fx.size() == 12 || fx.size() == 14) &&", 1),
       ("p.nap = (int)fx[11];", "p.nap = (int)fx[11];\nif (fx.size() == 14)\np.lo = (int)fx[12], p.hi = (int)fx[13];", 1))


_PB = (("return t[r] + pen * k;", f"return t[r] + max(pen * k - {_FREE}, 0);", 1),
       ("const int v = t[r] + pen * ch[r];", f"const int v = t[r] + max(pen * ch[r] - {_FREE}, 0);", 1))
_PF = (("pull_k<<<dim3(64, slots, 2)", "pull_k<<<dim3(256, slots, 2)", 1),)
_PS = (("float *__restrict__ ssp", "double *__restrict__ ssp", 2), ("const __nv_bfloat16 *pwp, float *ssp) {", "const __nv_bfloat16 *pwp, double *ssp) {", 1),
       ("float *ssp = ss.numel() > 0 ? ss.data_ptr<float>() : nullptr;", "double *ssp = ss.numel() > 0 ? ss.data_ptr<double>() : nullptr;", 1),
       ("float *ss;", "double *ss;", 1), ("ss.data_ptr<float>(),", "ss.data_ptr<double>(),", 1),
       ("atomicAdd(ssp + row0 + t, ps);", "atomicAdd(ssp + row0 + t, (double)ps);", 1), ("atomicAdd(p.ss + row0 + t, ps);", "atomicAdd(p.ss + row0 + t, (double)ps);", 1),
       ("m1rs_push_k(const float *ss,", "m1rs_push_k(const double *ss,", 1), ("(const float *)ss.data_ptr(),", "(const double *)ss.data_ptr(),", 1),
       ("*reinterpret_cast<float *>(dst[r] + 2 * 4096) = ss[r];", "*reinterpret_cast<float *>(dst[r] + 2 * 4096) = (float)ss[r];", 1))


def module(sc6: bool):
    if sc6 not in _mods:
        from sglang.srt.layers import okc_moe

        flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DOKC_SC6W=1"] if sc6 else [])
        src = CUDA_SRC.replace("NB = 36;", f"NB = {LOCAL_BINS};").replace("PL_S = 4;", f"PL_S = {LOCAL_BINS - 32};")
        pipe = envs.SGLANG_OPT_MUSE_MOE_W4FP_PIPE.get()
        for a, b, n in (_PH if pipe & 4 else ()) + (_PW if WIN_IN_KERNEL else ()) + (_PB if PF_BAL & 2 else ()) + (_PF if PF_BAL & 8 else ()) + (_PS if SS64 else ()):
            if src.count(a) != n:
                raise RuntimeError(f"okc_moe_prefill: the build edit at {a[:48]!r} no longer matches CUDA_SRC")
            src = src.replace(a, b)
        try:
            _mods[sc6] = okc_moe._load_locked(
                "okc_moe_prefill_fx", _CPP, src, ["w4_grouped_rs", "w4_route", "w4_route_dst", "w4_fused", "w4_pull", "w4_plan", "m1rs_wait", "m1rs_push", "sp_cols_push", "sp_push", "sp_xchg"], flags
            )
        except Exception as e:
            _mods[sc6] = e
    if isinstance(_mods[sc6], Exception):
        raise _mods[sc6]
    return _mods[sc6]


@triton.jit
def _gather_kernel(x_ptr, rows_ptr, key_ptr, a_ptr, D: tl.constexpr, NB: tl.constexpr):
    """A[row(pair)] = x[token(pair)], columns in the image's K order (okc_moe_src._kperm_src)."""
    p = tl.program_id(0)
    if tl.load(key_ptr + p) >= NB:
        return
    row = tl.load(rows_ptr + p).to(tl.int64)
    v = tl.arange(0, D)
    w = v % 256
    c = w % 16
    src = (v // 256) * 256 + 64 * ((c // 2) % 4) + 16 * ((w // 16) % 4) + 4 * (w // 64) + (c % 2) + 2 * (c // 8)
    tl.store(a_ptr + row * D + v, tl.load(x_ptr + (p // 8).to(tl.int64) * D + src))


@triton.jit
def _combine_kernel(
    d2_ptr, rows_ptr, key_ptr, w_ptr, gs_ptr, pw_ptr, ss_ptr, out_ptr, D: tl.constexpr, C: tl.constexpr,
    EPS: tl.constexpr, NB: tl.constexpr,
):
    t = tl.program_id(0)
    offs = tl.program_id(1) * C + tl.arange(0, C)
    s8 = tl.arange(0, 8)
    e8 = tl.load(key_ptr + t * 8 + s8)
    r8 = tl.load(rows_ptr + t * 8 + s8)
    loc8 = e8 < NB
    g8 = tl.load(gs_ptr + e8, mask=loc8, other=1.0)
    ss8 = tl.load(ss_ptr + r8, mask=loc8, other=0.0)
    c8 = tl.load(w_ptr + t * 8 + s8) * g8 * tl.rsqrt(g8 * g8 * ss8 / D + EPS)
    l8 = loc8.to(tl.int32)
    pos8 = tl.cumsum(l8, 0) - 1
    n = tl.sum(l8, 0)
    acc = tl.zeros([C], dtype=tl.float32)
    for i in range(n):
        pick = loc8 & (pos8 == i)
        row = tl.sum(tl.where(pick, r8, 0), 0).to(tl.int64)
        coef = tl.sum(tl.where(pick, c8, 0.0), 0)
        acc += tl.load(d2_ptr + row * D + offs).to(tl.float32) * coef
    pw = 1.0 + tl.load(pw_ptr + offs).to(tl.float32)
    tl.store(out_ptr + t * D + offs, (acc * pw).to(tl.bfloat16))


@triton.jit
def _receive_kernel(y_ptr, ss_ptr, ids_ptr, w_ptr, gs_ptr, pw_ptr, out_ptr, ROW: tl.constexpr, C: tl.constexpr, EPS: tl.constexpr):
    """M1-RS, after m1rs_wait: _combine_kernel's out over the token's 8 slot rows; ids < 0 are padding."""
    t, c, s8 = tl.program_id(0), tl.program_id(1) * C + tl.arange(0, C), tl.arange(0, 8)
    e8 = tl.load(ids_ptr + t * 8 + s8)
    live, r8 = e8 >= 0, (t * 8 + s8).to(tl.int64) * ROW
    g8 = tl.load(gs_ptr + e8, mask=live, other=1.0)
    ss = tl.load(ss_ptr + r8 // 2 + 2048, mask=live, other=1.0)
    coef = tl.where(live, tl.load(w_ptr + t * 8 + s8) * g8 * tl.rsqrt(g8 * g8 * ss / 4096 + EPS), 0.0)
    y = tl.load(y_ptr + r8[:, None] + c[None, :], mask=live[:, None], other=0.0).to(tl.float32)
    pw = 1.0 + tl.load(pw_ptr + c).to(tl.float32)
    tl.store(out_ptr + t * 4096 + c, (tl.sum(y * coef[:, None], 0) * pw).to(tl.bfloat16))


@torch.no_grad()
def forward(x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, st: dict, m1rs: int | None = None) -> torch.Tensor | None:
    m = module(st["sc6"])
    T, D = ids.shape[0], HIDDEN
    P = T * TOP_K
    dev = ids.device
    fetch = x.shape[0] != T
    mmax = -(-P // GROUP_ALIGN) * GROUP_ALIGN + LOCAL_BINS * GROUP_ALIGN
    win, nwin = _windows(mmax) if fetch else (mmax, 1)
    if m1rs is not None and not fetch and T > WIN_TOKENS:
        _warn_once("M1-RS without fetch: a and a2 hold every route row of the forward")
    mmax = win * nwin
    rep = st["rep"]
    bases = st["none"] if m1rs is None else st["m1rs"]["mem"]["bases"][m1rs]
    if rep is not None and T >= REPLICA_MIN_TOKENS and getattr(get_forward(), "sp_active", False):
        keys, pulls, gs13, gs2 = m.w4_plan(ids, st["gs13x"], st["gs2x"], rep["gs13x"], rep["gs2x"], rep["rank"], rep["slots"], REPLICA_PULL_NS)
        side = _rep_cache.get(("pull", dev))
        if side is None:
            side = _rep_cache[("pull", dev)] = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            m.w4_pull(pulls, rep["peers"], rep["x13"], rep["x2"], rep["rank"])
        key, rows, inv, cnt, starts, _, dst = m.w4_route_dst(keys, rep["zero"], mmax, LOCAL_BINS, bases)
        x13, x2 = rep["x13"], rep["x2"]
    else:
        side = None
        key, rows, inv, cnt, starts, _, dst = m.w4_route_dst(ids.reshape(-1), st["ls"], mmax, LOCAL_EXPERTS, bases)
        gs13, gs2, x13, x2 = st["gs13x"], st["gs2x"], st["w"][12], st["w"][13]
    a = torch.empty((win + GROUP_ALIGN, D), dtype=torch.bfloat16, device=dev)
    if not fetch:
        _gather_kernel[(P,)](x, rows, key, a, D=D, NB=LOCAL_BINS, num_warps=4)
    big = BIG_TILE_MIN_TOKENS
    nt = TILE_SMALL if T <= 1024 else TILE_BIG if T >= big else TILE_MID
    a2 = torch.empty((win + GROUP_ALIGN, INTERMEDIATE), dtype=torch.bfloat16, device=dev)
    ss = torch.zeros((mmax + GROUP_ALIGN,), dtype=torch.float64 if SS64 else torch.float32, device=dev)
    if side is not None:
        torch.cuda.current_stream().wait_stream(side)
    if m1rs is not None:
        mem, want = st["m1rs"]["mem"], EP_RANKS * st["nsm"]
        fx = mem["xb"][m1rs] + [mem["ctl"][m1rs][2:].data_ptr(), want, T // EP_RANKS, 0] if fetch else []
        for lo in range(0, mmax, win):
            c, s = cnt, starts
            if nwin > 1 and not WIN_IN_KERNEL:
                s = starts.clamp(min=lo)
                c, s = ((starts + cnt).clamp(max=lo + win) - s).clamp(min=0), s - lo
            m.w4_fused(a, st["w"][12], st["w"][13], x13, x2, c, s, a2, gs13, st["w"][7], ss[lo:], P, dst[lo:], inv[lo:lo + win + GROUP_ALIGN], fx + [lo, lo + win] if fx and WIN_IN_KERNEL else fx)
        m.m1rs_push(ss, dst, mem["sig"][m1rs])
        if fetch:
            m.m1rs_wait(mem["ctl"][m1rs][2:], want)
        return None
    if T >= FUSED_MIN_TOKENS and P // 256 + LOCAL_BINS + 1 <= FUSED_MAX_TILES:
        m.w4_fused(a, st["w"][12], st["w"][13], x13, x2, cnt, starts, a2, gs13, st["w"][7], ss, P, st["none"], inv, [])
        return _combine(a, rows, key, w, gs2, st["w"][7], ss.float())
    none = st["none"]
    m.w4_grouped_rs(a, st["w"][12], x13, cnt, starts, a2, 2 * INTERMEDIATE, nt, T, gs13, none, none)
    d2 = a
    m.w4_grouped_rs(a2, st["w"][13], x2, cnt, starts, d2, D, nt, T, none, st["w"][7], ss)
    return _combine(d2, rows, key, w, gs2, st["w"][7], ss.float())


def _combine(d2, rows, key, w, gs2, pw, ss):
    T, D = w.shape[0], d2.shape[1]
    out = torch.empty((T, D), dtype=torch.bfloat16, device=d2.device)
    _combine_kernel[(T, D // COMBINE_C)](d2, rows, key, w, gs2, pw, ss, out, D=D, C=COMBINE_C, EPS=POST_NORM_EPS, NB=LOCAL_BINS, num_warps=4)
    return out


def m1rs_ready(st, num_tokens: int) -> bool:
    big = max(FUSED_MIN_TOKENS, BIG_TILE_MIN_TOKENS)
    ok = st is not None and st.get("m1rs") is not None and big <= num_tokens
    if ok and num_tokens > M1RS_MAX_TOKENS:
        _warn_once(f"SP forwards above {M1RS_MAX_TOKENS} tokens keep the experts' reduce-scatter")
    return ok and num_tokens <= M1RS_MAX_TOKENS


def fetch_slot(st, num_tokens: int, parity: int) -> torch.Tensor | None:
    return st["m1rs"]["mem"]["x"][parity][: num_tokens // EP_RANKS] if m1rs_ready(st, num_tokens) else None


def fetch_release(st, x: torch.Tensor, parity: int) -> bool:
    slot = fetch_slot(st, x.shape[0] * EP_RANKS, parity)
    if slot is None or slot.data_ptr() != x.data_ptr():
        return False
    module(st["sc6"]).m1rs_push(st["none"], st["none"], st["m1rs"]["mem"]["xsig"][parity])
    return True


def m1rs_receive(st, parity: int, ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    mem = st["m1rs"]["mem"]
    out = torch.empty((ids.shape[0], HIDDEN), dtype=torch.bfloat16, device=ids.device)
    module(st["sc6"]).m1rs_wait(mem["ctl"][parity], EP_RANKS * st["nsm"])
    y = mem["slots"][parity]
    _receive_kernel[(ids.shape[0], HIDDEN // COMBINE_C)](y, y.view(torch.float32), ids, w, st["m1rs"]["gs"], st["w"][7], out, ROW=M1RS_ROW,
                                                         C=COMBINE_C, EPS=POST_NORM_EPS, num_warps=4)
    return out


SPO_ROWS, SPO_WIDTH = M1RS_MAX_TOKENS // EP_RANKS, 8192


def setup_sp_o(st) -> None:
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group

    tp = get_tp_group()
    if not envs.SGLANG_OPT_MUSE_SP_O_PROJ_FULL.get() or (key := ("spo", tp.rank_in_group * LOCAL_EXPERTS)) in _rep_cache:
        return

    def gather(obj):
        got = [None] * tp.world_size
        dist.all_gather_object(got, obj, group=tp.cpu_group)
        return got

    _size_planes()
    nbytes, me = SPO_ROWS * SPO_WIDTH * 2, tp.rank_in_group
    mine = st is not None and tp.world_size == EP_RANKS
    dev = st["w"][12].device if mine else None
    mem = torch.zeros(nbytes + 64, dtype=torch.uint8, device=dev) if mine else None
    hs = gather(_export(mem) if mine else None)
    try:
        base = [mem.data_ptr() if r == me else _open_ipc(hs[r]) for r in range(EP_RANKS)]
    except (RuntimeError, TypeError, AttributeError) as e:
        logger.warning("SP o_proj on full weights: cannot map a peer buffer: %s", e)
        base = None
    ok = all(gather(base is not None))
    if ok:
        new = lambda v: torch.tensor(v, dtype=torch.int64, device=dev)
        ctl, m = mem[-64:].view(torch.int32), module(st["sc6"])
        state = {"buf": mem[:-64].view(torch.bfloat16).view(SPO_ROWS, SPO_WIDTH), "ctl": ctl, "dst": new(base),
                 "sig": new([b + nbytes for b in base]), "m": m, "want": EP_RANKS * st["nsm"], "rank": me}
        m.sp_cols_push(torch.zeros(EP_RANKS, SPO_WIDTH // EP_RANKS, dtype=torch.bfloat16, device=dev), state["dst"], me, state["sig"])
        torch.cuda.synchronize()
        dist.barrier(tp.cpu_group)
        ok = all(gather(int(ctl[0]) == state["want"]))
        ctl.zero_()
        torch.cuda.synchronize()
        dist.barrier(tp.cpu_group)
    _rep_cache[key] = ok and state
    if not ok:
        logger.warning("SGLANG_OPT_MUSE_SP_O_PROJ_FULL: o_proj keeps the reduce-scatter (a peer buffer is not mapped, or the probe failed)")


def sp_o_full(x: torch.Tensor, full: torch.Tensor) -> torch.Tensor | None:
    from sglang.srt.distributed import get_tp_group

    state = _rep_cache.get(("spo", get_tp_group().rank_in_group * LOCAL_EXPERTS))
    rows = x.shape[0] // EP_RANKS
    if not state or rows > SPO_ROWS or x.shape[1] * EP_RANKS != SPO_WIDTH or (full is not None and full.shape[1] != SPO_WIDTH) or x.dtype != torch.bfloat16:
        return None
    lt, me = envs.SGLANG_OPT_MUSE_SP_LTSYNC.get() and (full is None or x.shape[0] < BIG_TILE_MIN_TOKENS), state["rank"]
    if lt:
        state["m"].sp_xchg(x, state["dst"], state["sig"], state["ctl"], [me, rows, 128, 1024, rows * 128, me * 128])
    else:
        state["m"].sp_cols_push(x, state["dst"], me, state["sig"])
    return sp_o_receive(state, rows, full, lt)


def sp_o_receive(state, rows: int, full: torch.Tensor, waited: bool = False) -> torch.Tensor:
    if not waited:
        state["m"].m1rs_wait(state["ctl"], state["want"])
    if full is None:
        return state["buf"][:rows].view(rows, EP_RANKS, -1).sum(1, dtype=torch.float32)
    y = okc_gemm.linear(state["buf"][:rows], full) if okc_gemm.SP_DENSE_LT else None
    return torch.mm(state["buf"][:rows], full.t()) if y is None else y


def sp_plane(tokens):
    from sglang.srt.distributed import get_tp_group

    mem, spo = (_rep_cache.get((k, get_tp_group().rank_in_group * LOCAL_EXPERTS)) for k in ("m1rs", "spo"))
    return (mem, spo) if envs.SGLANG_OPT_MUSE_SP_PUSH.get() and mem and spo and tokens < BIG_TILE_MIN_TOKENS else None


def sp_wait(spo, ctl):
    spo["m"].m1rs_wait(ctl, spo["want"])


def sp_gather(*xs, buf=1):
    p, ns, off = sp_plane(xs[0].shape[0] * EP_RANKS), [EP_RANKS * x.numel() * x.element_size() for x in xs], 0
    if p is None or sum(ns) > M1RS_SLOT_BYTES:
        return None
    (mem, spo), out, lt, me = p, {}, envs.SGLANG_OPT_MUSE_SP_LTSYNC.get(), p[1]["rank"]
    for x, n in zip(xs, ns):
        y, c = x.contiguous(), x.nbytes // 16
        if lt and x is xs[-1]:
            spo["m"].sp_xchg(y, mem["bases"][buf], mem["sig"][buf], mem["ctl"][buf], [me, 1, c, c, 0, off // 16 + me * c])
        else:
            spo["m"].sp_push(y, mem["bases"][buf], mem["sig"][buf][: EP_RANKS * (x is xs[-1])], me, off)
        out[id(x)] = mem["slots"][buf].view(torch.uint8)[off : off + n].view(x.dtype).view(-1, *x.shape[1:])
        off += n
    if not lt:
        sp_wait(spo, mem["ctl"][buf])
    return out


def setup_layer_m1rs(st) -> str | None:
    import torch.distributed as dist
    from sglang.srt.distributed import get_tp_group
    from sglang.srt.layers import layernorm_sp

    if not (envs.SGLANG_OPT_MUSE_SP_M1RS.get() and layernorm_sp.layernorm_sp_enabled()):
        return "off"
    tp = get_tp_group()

    def gather(obj):
        got = [None] * tp.world_size
        dist.all_gather_object(got, obj, group=tp.cpu_group)
        return got

    per = gather(None if st is None else (st["lo"], st["gs2x"][:LOCAL_EXPERTS].tolist()))
    why = "a rank keeps Marlin" if None in per else f"TP size {tp.world_size}" if tp.world_size != EP_RANKS else None
    _size_planes()
    if why is None and (key := ("m1rs", st["lo"])) not in _rep_cache:
        mem = [torch.zeros(FETCH_OFF + SPO_ROWS * HIDDEN * 2, dtype=torch.uint8, device=st["w"][12].device) for _ in range(2)]
        hs, me = gather([_export(t) for t in mem]), tp.rank_in_group
        try:
            base = [[t.data_ptr() if r == me else _open_ipc(hs[r][j]) for r in range(EP_RANKS)] for j, t in enumerate(mem)]
        except (RuntimeError, TypeError) as e:
            logger.warning("M1-RS: cannot map a peer slot buffer: %s", e)
            base = None
        ok = all(gather(base is not None))
        if ok:
            new = lambda v: torch.tensor(v, dtype=torch.int64, device=mem[0].device)
            ctl, sig = [t[M1RS_SLOT_BYTES:][:64].view(torch.int32) for t in mem], [new([b + M1RS_SLOT_BYTES for b in bb]) for bb in base]
            module(st["sc6"]).m1rs_push(st["none"], st["none"], sig[0])
            torch.cuda.synchronize()
            dist.barrier(tp.cpu_group)
            ok = all(gather(int(ctl[0][0]) == EP_RANKS * st["nsm"]))
            ctl[0].zero_()
            torch.cuda.synchronize()
            dist.barrier(tp.cpu_group)
        _rep_cache[key] = ok and {"slots": [t[:M1RS_SLOT_BYTES].view(torch.bfloat16) for t in mem], "ctl": ctl, "sig": sig, "bases": [new(b) for b in base],
                                  "x": [t[FETCH_OFF:].view(torch.bfloat16).view(-1, HIDDEN) for t in mem],
                                  "xb": [[b + FETCH_OFF for b in bb] for bb in base], "xsig": [g + 8 for g in sig]}
    why = why or (None if _rep_cache[key] else "a peer slot buffer is not mapped, or the probe failed")
    if why:
        logger.warning("SGLANG_OPT_MUSE_SP_M1RS: this MoE layer keeps the reduce-scatter: %s", why)
        return why
    gs = torch.tensor([g for _, g in sorted(per)], dtype=torch.float32, device=st["w"][12].device).flatten()
    st["m1rs"] = {"mem": _rep_cache[key], "gs": gs}
    return None


def setup_layer_replicas(st) -> None:
    from sglang.srt.distributed import get_tp_group

    slots = envs.SGLANG_OPT_MUSE_MOE_REPLICAS.get()
    if not slots:
        return
    tp = get_tp_group()
    why = setup_replicas(st, group=tp.cpu_group, slots=slots) if tp.world_size == EP_RANKS else f"TP size {tp.world_size}"
    if why and why not in _rep_cache.setdefault("why", set()):
        _rep_cache["why"].add(why)
        logger.warning("SGLANG_OPT_MUSE_MOE_REPLICAS=%d, but MoE layers get no helper slots: %s", slots, why)
    elif not _rep_cache.get("logged"):
        _rep_cache["logged"] = True
        logger.info("OKC MoE prefill: %d helper slots per layer from %d tokens", slots, REPLICA_MIN_TOKENS)


def setup_replicas(st, *, group, slots: int) -> str | None:
    import torch.distributed as dist

    if not 0 < slots <= LOCAL_BINS - LOCAL_EXPERTS:
        raise ValueError(f"helper slots must be 1..{LOCAL_BINS - LOCAL_EXPERTS}, got {slots}")

    def gather(obj):
        got = [None] * dist.get_world_size(group)
        dist.all_gather_object(got, obj, group=group)
        return got

    if st is not None:
        torch.cuda.synchronize()
    per = gather(None if st is None else (st["rep"] is not None, st["lo"] // LOCAL_EXPERTS, st["sc6"],
                                          [_export(st["w"][i]) for i in (12, 13)], st["gs13x"].tolist(), st["gs2x"].tolist()))
    if any(p is None for p in per):
        return "a rank keeps Marlin"
    if any(p[0] for p in per):
        return ""
    per.sort(key=lambda p: p[1])
    if [p[1] for p in per] != list(range(EP_RANKS)) or len({p[2] for p in per}) > 1 or any(None in p[3] for p in per):
        return "EP ranks, scale formats or IPC-exportable images differ from what the slots need"
    own, dev = st["lo"] // LOCAL_EXPERTS, st["w"][12].device
    try:
        peers = [[st["w"][j].data_ptr() if r == own else _open_ipc(per[r][3][j - 12]) for r in range(EP_RANKS)] for j in (12, 13)]
        for r in (r for r in range(EP_RANKS) if r != own):
            for j, h in zip((12, 13), per[r][3]):
                if _peek(peers[j - 12][r] + h[2], len(h[3]), dev) != h[3]:
                    raise RuntimeError(f"rank {r}'s image {j} reads back differently through its mapping")
    except Exception as e:
        logger.warning("helper slots: cannot use a peer image: %s", e)
        peers = None
    if not all(gather(peers is not None)):
        return "a rank could not open a peer image"
    size = tuple(slots * st["w"][j].numel() // LOCAL_EXPERTS for j in (12, 13))
    if (dev, size) not in _rep_cache:
        _rep_cache[(dev, size)] = [torch.empty(n, dtype=torch.uint8, device=dev) for n in size]
    x13, x2 = _rep_cache[(dev, size)]
    st["rep"] = {"rank": own, "slots": slots, "peers": torch.tensor(peers, dtype=torch.int64, device=dev),
        "gs13x": torch.tensor([g for p in per for g in p[4]], dtype=torch.float32, device=dev),
        "gs2x": torch.tensor([g for p in per for g in p[5]], dtype=torch.float32, device=dev), "x13": x13, "x2": x2,
        "zero": torch.zeros(1, dtype=torch.int32, device=dev)}
    return None


def _export(t):
    try:
        h = t.untyped_storage()._share_cuda_()
        if h[1][-65:-64] != b"c":
            return None
        return (h[1][-64:], h[3] + t.data_ptr() - t.untyped_storage().data_ptr(), *_probe(t))
    except Exception:
        return None


def _probe(t) -> tuple:
    i = t.numel() // 2
    return i * t.element_size(), t.flatten()[i : i + 64].cpu().numpy().tobytes()


def _peek(ptr: int, n: int, dev) -> bytes:
    from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary

    if "rt" not in _rep_cache:
        _rep_cache["rt"] = CudaRTLibrary()
    buf = torch.empty(n, dtype=torch.uint8, device=dev)
    _rep_cache["rt"].cudaMemcpy(ctypes.c_void_p(buf.data_ptr()), ctypes.c_void_p(ptr), n)
    return buf.cpu().numpy().tobytes()


def _open_ipc(h) -> int:
    from sglang.srt.distributed.device_communicators.cuda_wrapper import CudaRTLibrary, cudaIpcMemHandle_t

    if h[0] not in _rep_cache:
        handle = cudaIpcMemHandle_t()
        ctypes.memmove(handle.internal, h[0], len(h[0]))
        _rep_cache[h[0]] = CudaRTLibrary().cudaIpcOpenMemHandle(handle).value
    return _rep_cache[h[0]] + h[1]


def _wg_lists() -> str:
    out = ""
    for n in range(16, 129, 16):
        out += f"#define WG_R{n} " + (f'WG_R{n - 16} ",' if n > 16 else '"') + ",".join(f"%{i}" for i in range(n - 16, n)) + '"\n'
    out += "#define WG_O(i0, i1, i2, i3, i4, i5, i6, i7) " + ", ".join(f'"+f"(d[i{i}])' for i in range(8)) + "\n"
    o8 = lambda i: "WG_O(" + ", ".join(map(str, range(i, i + 8))) + ")"
    for n, lo in ((16, 0), (32, 16), (48, 32), (64, 48), (80, 64), (128, 80)):
        out += f"#define WG_O{n} " + ", ".join([f"WG_O{lo}"] * (lo > 0) + [o8(i) for i in range(lo, n, 8)]) + "\n"
    return out


CUDA_SRC = r"""#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <algorithm>
#include <cstdint>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
namespace w4 {
constexpr int KG = 64;
constexpr int NB = 36;
__device__ __forceinline__ void wg_fence() {
asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}
__device__ __forceinline__ void wg_commit() {
asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}
template <int N> __device__ __forceinline__ void wg_wait() {
asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void pin(float (&d)[N]) {
#pragma unroll
for (int i = 0; i < N; i++)
asm volatile("" : "+f"(d[i])::"memory");
}
__device__ __forceinline__ uint64_t sw128_desc(uint32_t addr) {
return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) |
((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int NT>
__device__ __forceinline__ void
wg_mma_rs(float (&d)[NT / 2], const uint32_t (&a)[4], uint64_t db, int sd);
#define WG_MMA_RS(N, H, H1, H2, H3, H4, H5) \
template <> \
__device__ __forceinline__ void \
wg_mma_rs<N>(float (&d)[H], const uint32_t (&a)[4], uint64_t db, int sd) { \
asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %" #H5 ", 0;\nwgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" WG_R##H "}, {%" #H ", %" #H1 ", %" #H2 ", %" #H3 "}, %" #H4 ", p, 1, 1, 0;\n}" \
: WG_O##H \
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "r"(sd)); \
}
//WG_LISTS
WG_MMA_RS(64, 32, 33, 34, 35, 36, 37)
template <int NT>
__device__ __forceinline__ void
wg_mma_rs(float (&d)[NT / 2], const uint32_t (&a)[4], uint64_t db, int sd);
WG_MMA_RS(160, 80, 81, 82, 83, 84, 85)
template <int NT>
__device__ __forceinline__ void
wg_mma_rs(float (&d)[NT / 2], const uint32_t (&a)[4], uint64_t db, int sd);
WG_MMA_RS(256, 128, 129, 130, 131, 132, 133)
WG_MMA_RS(128, 64, 65, 66, 67, 68, 69)
WG_MMA_RS(32, 16, 17, 18, 19, 20, 21)
WG_MMA_RS(96, 48, 49, 50, 51, 52, 53)
#define WG_F8(i) "+f"(d[i]), "+f"(d[i + 1]), "+f"(d[i + 2]), "+f"(d[i + 3]), "+f"(d[i + 4]), "+f"(d[i + 5]), "+f"(d[i + 6]), "+f"(d[i + 7])
#define WG_O96 WG_F8(0), WG_F8(8), WG_F8(16), WG_F8(24), WG_F8(32), WG_F8(40), WG_F8(48), WG_F8(56), WG_F8(64), WG_F8(72), WG_F8(80), WG_F8(88)
#define WG_O112 WG_O96, WG_F8(96), WG_F8(104)
WG_MMA_RS(224, 112, 113, 114, 115, 116, 117)
WG_MMA_RS(192, 96, 97, 98, 99, 100, 101)
#undef WG_F8
__device__ __forceinline__ void cp16(uint32_t dst, const void *src) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src)
: "memory");
}
__device__ __forceinline__ void cp4(uint32_t dst, const void *src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src)
: "memory");
}
__device__ __forceinline__ void cp_commit() {
asm volatile("cp.async.commit_group;" ::: "memory");
}
template <int N> __device__ __forceinline__ void cp_wait() {
asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t bar, int n) {
asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(n)
: "memory");
}
__device__ __forceinline__ void tma_x(uint32_t dst, const CUtensorMap *tm,
int c0, int c1, uint32_t bar,
uint32_t bytes) {
if (bytes)
asm volatile(
"mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar),
"r"(bytes)
: "memory");
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::"
"complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
"l"(reinterpret_cast<uint64_t>(tm)), "r"(c0), "r"(c1), "r"(bar)
: "memory");
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void *src,
uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::"
"bytes [%0], [%1], %2, [%3];" ::"r"(dst),
"l"(src), "r"(bytes), "r"(bar)
: "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
asm volatile(
"{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, "
"[%0], %1;\n@!p bra WAIT_%=;\n}" ::"r"(bar),
"r"(parity)
: "memory");
}
#ifndef OKC_SC6W
#define OKC_SC6W 0
#endif
constexpr int PIECE = OKC_SC6W ? 8960 : 9216;
__device__ __forceinline__ void dq4(uint32_t q, uint32_t &r0, uint32_t &r1,
uint32_t &r2, uint32_t &r3) {
constexpr uint32_t M = 0x81C081C0u;
const uint32_t x = __funnelshift_l(q, q, 10);
r0 = (q ^ (q * 256u)) & M;
r1 = (q * 16u) & M;
r2 = x & M;
r3 = (x * 16u) & M;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162 *>(&a),
__low2bfloat162(*reinterpret_cast<__nv_bfloat162 *>(&b)));
return *reinterpret_cast<uint32_t *>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162 *>(&a),
__high2bfloat162(*reinterpret_cast<__nv_bfloat162 *>(&b)));
return *reinterpret_cast<uint32_t *>(&r);
}
__device__ __forceinline__ void stage_scales(uint32_t s0, uint32_t s1,
uint32_t (&sg)[4]) {
#if OKC_SC6W
const uint32_t X = s0 & 0xFCFCFCFCu, Hm = s1 & 0xFCFCu;
const uint32_t p6 = (s0 & 0x00030303u) * 0x04104000u;
const uint32_t p7 = ((s1 & 0x0303u) | (s0 & 0x03000000u)) * 0x10400004u;
sg[0] = __byte_perm(X, 0u, 0x4140u) * 4u + 0x79807980u;
sg[1] = __byte_perm(X, 0u, 0x4342u) * 4u + 0x79807980u;
sg[2] = __byte_perm(Hm, 0u, 0x4140u) * 4u + 0x79807980u;
sg[3] = __byte_perm(p6, p7, 0x0703u) * 4u + 0x79807980u;
#else
sg[0] = __byte_perm(s0, 0u, 0x4140u) * 16u + 0x75807580u;
sg[1] = __byte_perm(s0, 0u, 0x4342u) * 16u + 0x75807580u;
sg[2] = __byte_perm(s1, 0u, 0x4140u) * 16u + 0x75807580u;
sg[3] = __byte_perm(s1, 0u, 0x4342u) * 16u + 0x75807580u;
#endif
}
__device__ __forceinline__ float silu(float x) { return __fdividef(x, 1.0f + __expf(-x)); }
__device__ __forceinline__ float sumsq8(uint4 v, uint4 p) {
const uint32_t vv[4] = {v.x, v.y, v.z, v.w}, pp[4] = {p.x, p.y, p.z, p.w};
float s = 0.f;
#pragma unroll
for (int i = 0; i < 4; i++) {
const float2 y =
__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&vv[i]));
const float2 w =
__bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pp[i]));
const float a = y.x * (1.f + w.x), b = y.y * (1.f + w.y);
s += a * a + b * b;
}
return s;
}
template <int NT> constexpr int stage_bytes() { return NT * 128 + 5632; }
template <int NT, int S> constexpr int ring_slots() { return NT >= 256 ? 12 : S; }
__device__ __forceinline__ void dec_words(const uint4 &pk, const uint32_t (&sg)[4],
uint32_t (&af)[4][4]) {
const uint32_t words[4] = {pk.x, pk.y, pk.z, pk.w};
#pragma unroll
for (int j = 0; j < 4; j++) {
uint32_t r0, r1, r2, r3;
dq4(words[j], r0, r1, r2, r3);
af[j][0] = bmul2l(r0, sg[j]);
af[j][1] = bmul2h(r1, sg[j]);
af[j][2] = bmul2l(r2, sg[j]);
af[j][3] = bmul2h(r3, sg[j]);
}
}
__device__ __forceinline__ void cp8(uint32_t dst, const void *src) {
asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(dst), "l"(src)
: "memory");
}
template <int NT, int S, int NN, bool FUSE>
__device__ __forceinline__ void
rs_tile(const CUtensorMap *tmAp, const uint8_t *__restrict__ W, const uint8_t *__restrict__ WX,
const uint8_t *__restrict__ SF, __nv_bfloat16 *__restrict__ D, int K,
int N, const float *__restrict__ gsp,
const __nv_bfloat16 *__restrict__ pwp, float *__restrict__ ssp,
uint32_t base, uint32_t mbar, int e, int j, int c, int row0, int mb) {
const int tid = threadIdx.x, wg = tid >> 7, tw = tid & 127, wid = tid >> 5,
lane = tid & 31, g = lane >> 2;
const int nk = K / KG, nb = N / 128;
const int wp = wid & 3, q = 2 * (mb & 1) + wg;
const uint8_t *Wq = (e < 32 ? W : WX) + (size_t)(e & 31) * (N / 256) * 64 * PIECE +
(size_t)(mb >> 1) * 64 * PIECE + (size_t)q * PIECE;
#define tmA (*tmAp)
auto issue_stage = [&](int kg, int st) {
const uint32_t xb = base + st * stage_bytes<NT>(), bar = mbar + 8 * st;
tma_x(xb, tmAp, kg * KG, row0, bar, NT * 128);
};
constexpr int SC = ring_slots<NT, S>();
const uint32_t cring = mbar + 64;
auto issue_lane = [&](int kg) {
const uint32_t cp = cring + (kg % SC) * 6144;
const uint8_t *pc = Wq + (size_t)(kg >> 2) * 4 * PIECE;
cp16(cp + (wid * 32 + lane) * 16, pc + (kg & 3) * 2048 + wp * 512 + lane * 16);
if ((kg & 3) == 0) {
#if OKC_SC6W
cp4(cp + 4096 + (wid * 32 + lane) * 8, pc + 8192 + (wp * 32 + lane) * 4);
cp4(cp + 4100 + (wid * 32 + lane) * 8, pc + 8704 + ((wp * 32 + lane) >> 1) * 4);
#else
cp8(cp + 4096 + (wid * 32 + lane) * 8, pc + 8192 + (wp * 32 + lane) * 8);
#endif
}
cp_commit();
};
float acc[NN / 2];
uint32_t af[2][4][4], sg[4];
auto decode = [&](int gk, int buf, bool fresh) {
const uint32_t cp = cring + (gk % SC) * 6144;
uint4 pk;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(pk.x), "=r"(pk.y), "=r"(pk.z), "=r"(pk.w)
: "r"(cp + (wid * 32 + lane) * 16));
if (fresh) {
uint32_t s0, s1;
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];"
: "=r"(s0), "=r"(s1)
: "r"(cp + 4096 + (wid * 32 + lane) * 8));
#if OKC_SC6W
s1 = (s1 >> (16 * (lane & 1))) & 0xFFFFu;
#endif
stage_scales(s0, s1, sg);
}
dec_words(pk, sg, af[buf]);
};
auto mma_step = [&](int kg, int buf, bool fresh) {
const uint32_t xb = base + (kg % S) * stage_bytes<NT>();
if (kg + SC - 1 < nk)
issue_lane(kg + SC - 1);
else
cp_commit();
wg_fence();
#pragma unroll
for (int ks = 0; ks < 4; ks++)
wg_mma_rs<NN>(acc, af[buf][ks], sw128_desc(xb + ks * 32), (kg | ks) != 0);
wg_commit();
if (kg + 1 < nk) {
__syncthreads();
if (tid == 0 && kg + S - 1 < nk)
issue_stage(kg + S - 1, (kg + S - 1) % S);
cp_wait<SC - 2>();
mbar_wait(mbar + 8 * ((kg + 1) % S), ((kg + 1) / S) & 1);
decode(kg + 1, (kg + 1) & 1, fresh);
}
wg_wait<0>();
};
if (tid == 0) {
for (int s = 0; s < S; s++)
mbar_init(mbar + 8 * s, 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (tid == 0)
for (int s = 0; s < S - 1; s++)
if (s < nk)
issue_stage(s, s);
for (int s = 0; s < SC - 1; s++) {
if (s < nk)
issue_lane(s);
else
cp_commit();
}
cp_wait<SC - 2>();
mbar_wait(mbar, 0);
decode(0, 0, true);
for (int kg = 0; kg < nk; kg += 2) {
mma_step(kg, 0, false);
mma_step(kg + 1, 1, ((kg + 2) & 3) == 0);
}
pin(acc);
__syncthreads();
const int warp = (tw >> 5);
const uint32_t sbs = base + (wg * (NT * 128));
if (FUSE) {
const float gsv = gsp[e];
#pragma unroll
for (int i2 = 0; i2 < NN / 16; i2++) {
#pragma unroll
for (int q = 0; q < 2; q++) {
float gt = acc[8 * i2 + q] * gsv, up = acc[8 * i2 + 2 + q] * gsv;
acc[8 * i2 + q] = w4::silu(gt) * up;
gt = acc[8 * i2 + 4 + q] * gsv, up = acc[8 * i2 + 6 + q] * gsv;
acc[8 * i2 + 4 + q] =
w4::silu(gt) * up;
}
}
}
auto pk2 = [](float lo, float hi) {
uint32_t r;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
return r;
};
if (FUSE) {
#pragma unroll
for (int i2 = 0; i2 < 16; i2++) {
if (i2 * 16 >= NN)
break;
const int k = (lane >> 3) & 1, t = 8 * (2 * i2 + k) + (lane & 7);
const uint32_t ad = sbs + t * 128 + ((warp ^ (t & 7)) << 4);
const uint32_t r0 = pk2(acc[8 * i2], acc[8 * i2 + 1]),
r2 = pk2(acc[8 * i2 + 4], acc[8 * i2 + 5]);
asm volatile(
"stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::
"r"(ad),
"r"(r0), "r"(r2)
: "memory");
}
asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
const int left = c - j * NT;
asm volatile("bar.sync 0, 256;" ::: "memory");
for (int idx = tw + wg * 128; idx < NN * 8; idx += 256) {
const int t = idx >> 3, ch = idx & 7;
if (t < left) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
: "r"(base + (ch >> 2) * (NT * 128) + t * 128 +
(((ch & 3) ^ (t & 7)) << 4)));
__stcs(reinterpret_cast<uint4 *>(D + (size_t)(row0 + t) * (N / 2) +
mb * 64 + ch * 8),
v);
}
}
} else {
#pragma unroll
for (int i2 = 0; i2 < NN / 16; i2++) {
const int k = lane >> 3, t = 8 * (2 * i2 + (k >> 1)) + (lane & 7),
chunk = 2 * warp + (k & 1);
const uint32_t ad = sbs + t * 128 + ((chunk ^ (t & 7)) << 4);
const uint32_t r0 = pk2(acc[8 * i2], acc[8 * i2 + 1]),
r1 = pk2(acc[8 * i2 + 2], acc[8 * i2 + 3]);
const uint32_t r2 = pk2(acc[8 * i2 + 4], acc[8 * i2 + 5]),
r3 = pk2(acc[8 * i2 + 6], acc[8 * i2 + 7]);
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, "
"%2, %3, %4};" ::"r"(ad),
"r"(r0), "r"(r1), "r"(r2), "r"(r3)
: "memory");
}
asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory");
const int left = c - j * NT;
const int ostride = FUSE ? N / 2 : N,
ocol = FUSE ? mb * 64 : mb * 128 + wg * 64;
#pragma unroll 4
for (int idx = tw; idx < NN * 8; idx += 128) {
const int t = idx >> 3, ch = idx & 7;
if (t < left) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
: "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
: "r"(sbs + t * 128 + ((ch ^ (t & 7)) << 4)));
__stcs(reinterpret_cast<uint4 *>(D + (size_t)(row0 + t) * ostride +
ocol + ch * 8),
v);
if (ssp != nullptr) {
float ps = w4::sumsq8(
v, *reinterpret_cast<const uint4 *>(pwp + ocol + ch * 8));
const unsigned gm = 0xffu << (lane & 24);
ps += __shfl_xor_sync(gm, ps, 1);
ps += __shfl_xor_sync(gm, ps, 2);
ps += __shfl_xor_sync(gm, ps, 4);
if (ch == 0)
atomicAdd(ssp + row0 + t, ps);
}
}
}
}
__syncthreads();
#undef tmA
}
template <int NT, int S, int MB, bool FUSE>
__global__ void __launch_bounds__(256, MB)
w4rc(const __grid_constant__ CUtensorMap tmA, const uint8_t *__restrict__ W, const uint8_t *__restrict__ WX,
const uint8_t *__restrict__ SF, const int *__restrict__ cnt,
const int *__restrict__ start, __nv_bfloat16 *__restrict__ D, int K,
int N, const float *__restrict__ gsp,
const __nv_bfloat16 *__restrict__ pwp, float *__restrict__ ssp) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t base =
(static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) + 1023u) &
~1023u;
const uint32_t mbar = base + S * stage_bytes<NT>();
const int nb = N / 128, G = gridDim.x;
if constexpr (NT >= 256) {
constexpr int NCL = 7;
constexpr int CLS_NN[NCL] = {NT, 224, 192, 160, 128, 64, 32};
static_assert(NT == 256, "class table assumes 256-row blocks");
__shared__ int cpre[NCL][NB + 1], cend[NCL + 1];
if (threadIdx.x < NCL) {
const int k = threadIdx.x;
int a = 0;
for (int x = 0; x < NB; x++) {
cpre[k][x] = a;
const int c = cnt[x], nbk = (c + NT - 1) / NT, l = c - (nbk - 1) * NT;
const int kl = l > 128 ? (256 - ((l + 31) & ~31)) / 32 : l > 64 ? 4 : l > 32 ? 5 : 6;
if (nbk)
a += (k == 0) * (nbk - 1) + (kl == k);
}
cpre[k][NB] = a;
}
__syncthreads();
if (threadIdx.x == 0)
for (int k = 0, s = 0; k <= NCL; k++) {
cend[k] = s;
if (k < NCL)
s += cpre[k][NB] * nb;
}
__syncthreads();
#define PASS(KK, NNV) \
for (int tile = cend[KK] + (int)(blockIdx.x + G - cend[KK] % G) % G, e = 0; \
tile < cend[KK + 1]; tile += G) { \
const int t = tile - cend[KK], mb = t % nb, q = t / nb; \
while (q >= cpre[KK][e + 1]) \
e++; \
const int c = cnt[e], j = KK ? (c - 1) / NT : q - cpre[0][e]; \
rs_tile<NT, S, NNV, FUSE>(&tmA, W, WX, SF, D, K, N, gsp, pwp, ssp, base, \
mbar, e, j, c, start[e] + j * NT, mb); \
}
PASS(0, CLS_NN[0])
PASS(1, CLS_NN[1])
PASS(2, CLS_NN[2])
PASS(3, CLS_NN[3])
PASS(4, CLS_NN[4])
PASS(5, CLS_NN[5])
PASS(6, CLS_NN[6])
#undef PASS
} else {
__shared__ int tpre[NB + 1];
if (threadIdx.x == 0) {
int a = 0;
tpre[0] = 0;
for (int x = 0; x < NB; x++)
tpre[x + 1] = (a += (cnt[x] + NT - 1) / NT);
}
__syncthreads();
const int total = tpre[NB] * nb;
#define PASS(COND, NNV) \
for (int tile = blockIdx.x; tile < total; tile += G) { \
const int mb = tile % nb, rr = tile / nb; \
int e = 0; \
while (rr >= tpre[e + 1]) \
e++; \
const int j = rr - tpre[e], c = cnt[e], left = c - j * NT; \
if (COND) \
rs_tile<NT, S, NNV, FUSE>(&tmA, W, WX, SF, D, K, N, gsp, pwp, ssp, base, \
mbar, e, j, c, start[e] + j * NT, mb); \
}
PASS(left > 64, NT)
PASS(left > 32 && left <= 64, 64)
PASS(left <= 32, 32)
#undef PASS
}
}
constexpr int FP_S = 4, FP_WS = 3, FP_WL = FP_WS - 2, FP_NCL = 7, FP_MAXT = 4096;
constexpr int FP_WH = 4096 + PIECE - 8192;
constexpr int FP_XB = 256 * 128, FP_WB = 2 * FP_WH, FP_STG = 2 * 256 * 128;
constexpr int FP_BARS = FP_S * FP_XB + FP_WS * FP_WB + FP_STG;
constexpr long long FP_SPIN = 4000000000ll;
#ifndef OKC_FETCH_K
#define OKC_FETCH_K 4   // 16-byte loads in flight per gatherer lane
#endif
constexpr int FP_RD = 1 + FP_MAXT;   // g_fq[FP_RD + t]: tile t's rows in a
__device__ int g_fq[FP_RD + FP_MAXT];
struct FPA {
const uint8_t *W1, *W2, *X1, *X2;   // X1 / X2: the helper slots' images (experts 32 .. NB - 1)
const int *cnt, *start;
__nv_bfloat16 *A2, *D2;
const float *gs;
const __nv_bfloat16 *pw;
float *ss;
const long long *dst;   // M1-RS (else null): GEMM2 row r's slot row address on its token's home rank
const int *inv;   // GEMM1 row -> pair (w4_route's m_idx)
long long xb[8];   // owners' rows [S, 4096]
unsigned *xw;   // release word (xw[1]: consumed)
int want, S, nap;
};
__device__ __forceinline__ void m1rs_release(const long long *sig, int r) {
  asm volatile("fence.acq_rel.sys;" ::: "memory");
  asm volatile("red.release.sys.global.add.u32 [%0], 1;" ::"l"(sig[r]) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
uint64_t s;
asm volatile("mbarrier.arrive.shared::cta.b64 %0, [%1];" : "=l"(s) : "r"(bar) : "memory");
}
__device__ __forceinline__ void warp_release(uint32_t bar) {
__syncwarp();
if ((threadIdx.x & 31) == 0)
mbar_arrive(bar);
}
template <int NN> __device__ __forceinline__ void fp_mma4(float (&acc)[128], const uint32_t (&af)[4][4], uint32_t xb, int kg) {
#pragma unroll
for (int ks = 0; ks < 4; ks++)
wg_mma_rs<NN>(*reinterpret_cast<float(*)[NN / 2]>(&acc), af[ks], sw128_desc(xb + ks * 32), (kg | ks) != 0);
}
constexpr int FP_SPLIT = 128;
struct FPT {
int k0, ka, kb, na;
};
__device__ __forceinline__ FPT fp_tiles(int c) {
const int nbk = (c + 255) / 256, l = c - (nbk - 1) * 256;
if (nbk >= 2 && l <= FP_SPLIT) {
const int na = 256 + l <= 320 ? 160 : 192;
return {nbk - 2, na == 160 ? 3 : 2, 256 + l - na <= 160 ? 3 : 2, na};
}
const int ka = l > 128 ? (256 - ((l + 31) & ~31)) / 32 : l > 64 ? 3 : l > 32 ? 5 : 6;
return {nbk - 1, ka, -1, l};
}
__device__ __forceinline__ int fp_nn(int kc) { return kc <= 4 ? 256 - 32 * kc : kc == 5 ? 64 : 32; }
__device__ __forceinline__ int fp_row(int c, int kc, int idx) {
const FPT f = fp_tiles(c);
return kc == 0 ? 256 * idx : 256 * f.k0 + (kc == f.ka && idx == 0 ? 0 : f.na);
}
__device__ __forceinline__ void fp_item(const FPA &p, uint32_t sm, int &xs, uint32_t &xph, int &ws, uint32_t &wph,
bool g1, int kc, int e, int row0, int left, int mb, int tile) {
const int NN = fp_nn(kc);
const int tid = threadIdx.x - 128, wg = tid >> 7, tw = tid & 127, wid = tid >> 5, lane = tid & 31, wp = wid & 3;
const uint32_t wr = sm + FP_S * FP_XB, stg = wr + FP_WS * FP_WB, bars = sm + FP_BARS;
const uint32_t XF = bars, XE = bars + 8 * FP_S, WF = bars + 16 * FP_S, WE = WF + 8 * FP_WS;
const uint32_t lo = wg * FP_WH + wp * 512 + lane * 16;
float acc[128];
uint32_t af[2][4][4], sg[4];
auto decode = [&](int kg, int buf, int k4) {
const uint32_t cp = wr + ws * FP_WB;
if (!(k4 & 1))
mbar_wait(WF + 8 * ws, wph);
if (k4 == 0) {
uint32_t s0, s1;
#if OKC_SC6W
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(s0) : "r"(cp + wg * FP_WH + 4096 + (wp * 32 + lane) * 4));
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(s1) : "r"(cp + wg * FP_WH + 4608 + ((wp * 32 + lane) >> 1) * 4));
s1 = (s1 >> (16 * (lane & 1))) & 0xFFFFu;
#else
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(s0), "=r"(s1) : "r"(cp + wg * FP_WH + 4096 + (wp * 32 + lane) * 8));
#endif
stage_scales(s0, s1, sg);
}
uint4 pk;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(pk.x), "=r"(pk.y), "=r"(pk.z), "=r"(pk.w) : "r"(cp + lo + (k4 & 1) * 2048));
dec_words(pk, sg, af[buf]);
if (k4 & 1) {
mbar_arrive(WE + 8 * ws);
if (++ws == FP_WS) ws = 0, wph ^= 1;
}
};
auto step = [&](int kg, int buf, int k4n) {
mbar_wait(XF + 8 * xs, xph);
const uint32_t xb = sm + xs * FP_XB;
wg_fence();
switch (kc) {
case 0: fp_mma4<256>(acc, af[buf], xb, kg); break;
case 1: fp_mma4<224>(acc, af[buf], xb, kg); break;
case 2: fp_mma4<192>(acc, af[buf], xb, kg); break;
case 3: fp_mma4<160>(acc, af[buf], xb, kg); break;
case 4: fp_mma4<128>(acc, af[buf], xb, kg); break;
case 5: fp_mma4<64>(acc, af[buf], xb, kg); break;
default: fp_mma4<32>(acc, af[buf], xb, kg); break;
}
wg_commit();
if (kg + 1 < 64)
decode(kg + 1, buf ^ 1, k4n);
wg_wait<0>();
warp_release(XE + 8 * xs);
if (++xs == FP_S) xs = 0, xph ^= 1;
};
decode(0, 0, 0);
for (int kg = 0; kg < 64; kg += 4) {
step(kg, 0, 1);
step(kg + 1, 1, 2);
step(kg + 2, 0, 3);
step(kg + 3, 1, 0);
}
pin(acc);
const int warp = tw >> 5;
const uint32_t sbs = stg + wg * (256 * 128);
auto pk2 = [](float lo, float hi) {
uint32_t r;
asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
return r;
};
if (g1) {
const float gsv = p.gs[e];
#pragma unroll
for (int i2 = 0; i2 < 16; i2++) {
if (i2 * 16 >= NN)
break;
#pragma unroll
for (int q = 0; q < 2; q++) {
float gt = acc[8 * i2 + q] * gsv, up = acc[8 * i2 + 2 + q] * gsv;
acc[8 * i2 + q] = w4::silu(gt) * up;
gt = acc[8 * i2 + 4 + q] * gsv, up = acc[8 * i2 + 6 + q] * gsv;
acc[8 * i2 + 4 + q] = w4::silu(gt) * up;
}
const int k = (lane >> 3) & 1, t = 8 * (2 * i2 + k) + (lane & 7);
const uint32_t ad = sbs + t * 128 + ((warp ^ (t & 7)) << 4);
asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(ad), "r"(pk2(acc[8 * i2], acc[8 * i2 + 1])),
"r"(pk2(acc[8 * i2 + 4], acc[8 * i2 + 5])) : "memory");
}
asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll 4
for (int idx = tid; idx < NN * 8; idx += 256) {
const int t = idx >> 3, ch = idx & 7;
if (t < left) {
uint4 v;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
: "r"(stg + (ch >> 2) * (256 * 128) + t * 128 + (((ch & 3) ^ (t & 7)) << 4)));
*reinterpret_cast<uint4 *>(p.A2 + (size_t)(row0 + t) * 4096 + mb * 64 + ch * 8) = v;
}
}
asm volatile("bar.sync 1, 256;" ::: "memory");
if (tid == 0) {
__threadfence();
atomicAdd(g_fq + 1 + tile, 1);
}
} else {
#pragma unroll
for (int i2 = 0; i2 < 16; i2++) {
if (i2 * 16 >= NN)
break;
const int k = lane >> 3, t = 8 * (2 * i2 + (k >> 1)) + (lane & 7), chunk = 2 * warp + (k & 1);
const uint32_t ad = sbs + t * 128 + ((chunk ^ (t & 7)) << 4);
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(ad), "r"(pk2(acc[8 * i2], acc[8 * i2 + 1])),
"r"(pk2(acc[8 * i2 + 2], acc[8 * i2 + 3])), "r"(pk2(acc[8 * i2 + 4], acc[8 * i2 + 5])), "r"(pk2(acc[8 * i2 + 6], acc[8 * i2 + 7])) : "memory");
}
long long dr[8];   // M1-RS: this thread's rows' slot addresses, loaded before the barrier
#pragma unroll
for (int k = 0; k < 8; k++)
dr[k] = p.dst && (tw >> 2) + 32 * k < min(NN, left) ? p.dst[row0 + (tw >> 2) + 32 * k] : 0;
asm volatile("bar.sync %0, 128;" ::"r"(2 + wg) : "memory");
const int ch = 2 * (tw & 3), ocol = mb * 128 + wg * 64 + ch * 8;   // a thread's 16 columns are the same in every row
float w1[16];
#pragma unroll
for (int i = 0; i < 16; i += 8) {
const uint4 pv = *reinterpret_cast<const uint4 *>(p.pw + ocol + i);
const uint32_t pp[4] = {pv.x, pv.y, pv.z, pv.w};
#pragma unroll
for (int j = 0; j < 4; j++) {
const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&pp[j]));
w1[i + 2 * j] = 1.f + f.x, w1[i + 2 * j + 1] = 1.f + f.y;
}
}
auto ssq = [&](const uint4 &v, int o) {
const uint32_t vv[4] = {v.x, v.y, v.z, v.w};
float r = 0.f;
#pragma unroll
for (int j = 0; j < 4; j++) {
const float2 y = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&vv[j]));
const float a = y.x * w1[o + 2 * j], b = y.y * w1[o + 2 * j + 1];
r += a * a + b * b;
}
return r;
};
#pragma unroll
for (int k = 0; k < 8; k++) {
const int t = (tw >> 2) + 32 * k;
if (t >= min(NN, left))
break;
uint4 v0, v1;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w) : "r"(sbs + t * 128 + ((ch ^ (t & 7)) << 4)));
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w) : "r"(sbs + t * 128 + (((ch + 1) ^ (t & 7)) << 4)));
__nv_bfloat16 *drow = p.dst ? reinterpret_cast<__nv_bfloat16 *>(dr[k]) : p.D2 + (size_t)(row0 + t) * 4096;
__stcs(reinterpret_cast<uint4 *>(drow + ocol), v0);
__stcs(reinterpret_cast<uint4 *>(drow + ocol + 8), v1);
float ps = ssq(v0, 0) + ssq(v1, 8);
const unsigned gm = 0xfu << (lane & 28);
ps += __shfl_xor_sync(gm, ps, 1);
ps += __shfl_xor_sync(gm, ps, 2);
if (ch == 0)
atomicAdd(p.ss + row0 + t, ps);
}
}
}
template <bool FX>
__global__ void __launch_bounds__(384, 1)
w4fp(const __grid_constant__ CUtensorMap tm1, const __grid_constant__ CUtensorMap tm2, const FPA p) {
extern __shared__ __align__(1024) uint8_t smem_raw[];
const uint32_t sm = (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) + 1023u) & ~1023u;
const uint32_t bars = sm + FP_BARS, XF = bars, XE = bars + 8 * FP_S, WF = bars + 16 * FP_S, WE = WF + 8 * FP_WS,
IF = WE + 8 * FP_WS, IE = IF + 16;
__shared__ int cpre[FP_NCL][NB + 1], ctile[FP_NCL + 1], scnt[NB], sst[NB];
__shared__ volatile int iring[2][4];
const int tid = threadIdx.x;
if (tid < NB)
scnt[tid] = p.cnt[tid], sst[tid] = p.start[tid];
if (tid < FP_NCL) {
int a = 0;
for (int x = 0; x < NB; x++) {
cpre[tid][x] = a;
const int c = p.cnt[x];
const FPT f = fp_tiles(c);
if (c)
a += (tid == 0) * f.k0 + (f.ka == tid) + (f.kb == tid);
}
cpre[tid][NB] = a;
}
if (tid == 0) {
for (int s = 0; s < FP_S; s++)
mbar_init(XF + 8 * s, 1), mbar_init(XE + 8 * s, 8);
for (int s = 0; s < FP_WS; s++)
mbar_init(WF + 8 * s, 1), mbar_init(WE + 8 * s, 256);
for (int s = 0; s < 2; s++)
mbar_init(IF + 8 * s, 1), mbar_init(IE + 8 * s, 256);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (tid == 0)
for (int k = 0, s = 0; k <= FP_NCL; k++) {
ctile[k] = s;
if (k < FP_NCL)
s += cpre[k][NB];
}
__syncthreads();
const int n1 = ctile[FP_NCL] * 64, nitems = n1 + ctile[FP_NCL] * 32;
auto locate = [&](int it, bool &g1, int &e, int &row0, int &left, int &mb, int &tile, int &kc) {
g1 = it < n1;
const int i2 = g1 ? it : it - n1;
tile = g1 ? i2 >> 6 : i2 >> 5;
mb = g1 ? i2 & 63 : i2 & 31;
kc = 0;
while (tile >= ctile[kc + 1])
kc++;
const int qq = tile - ctile[kc];
e = 0;
while (qq >= cpre[kc][e + 1])
e++;
const int c = scnt[e], idx = qq - cpre[kc][e];
const FPT f = fp_tiles(c);
const int r = kc == 0 ? 256 * idx : 256 * f.k0 + (kc == f.ka && idx == 0 ? 0 : f.na);
row0 = sst[e] + r;
left = c - r;
};
if (tid < 128) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
if (FX && tid >= 32) {   // warps 1-3 copy the routed rows from their owners into a; row i of the tile order: warp i % nw
const int lane = tid & 31, nw = 3 * gridDim.x, gw = 3 * blockIdx.x + (tid >> 5) - 1;
for (long long t0 = clock64();; __nanosleep(64)) {   // 60x cap, as m1rs_wait_k
unsigned v;
asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p.xw) : "memory");
if ((int)(v - p.xw[1] - p.want) >= 0)
break;
if (clock64() - t0 > 60 * FP_SPIN)
__trap();
}
for (int kc = 0, tile = 0, seq = 0; kc < FP_NCL; kc++)
for (int e = 0; e < NB; e++)
for (int i = 0; i < cpre[kc][e + 1] - cpre[kc][e]; i++, tile++) {
const int r = fp_row(scnt[e], kc, i), n = min(scnt[e] - r, fp_nn(kc)), j = (gw - seq % nw + nw) % nw;
seq += n;
if (j >= n)
continue;
const int row = sst[e] + r + j, tok = p.inv[row] >> 3, own = tok / p.S;
const uint32_t *src = reinterpret_cast<const uint32_t *>(p.xb[own]) + (size_t)(tok - own * p.S) * 2048 + 8 * (lane >> 1 & 3) +
2 * (lane >> 3) + (lane & 1);
uint4 *d = reinterpret_cast<uint4 *>(p.D2 + (size_t)row * 4096) + lane;
for (int g0 = 0; g0 < 16; g0 += OKC_FETCH_K) {
uint32_t v[OKC_FETCH_K][4];
#pragma unroll
for (int g = 0; g < OKC_FETCH_K; g++)
#pragma unroll
for (int q = 0; q < 4; q++)
if (g0 + g < 16)
asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v[g][q]) : "l"(src + (g0 + g) * 128 + 32 * q));
if (p.nap)
__nanosleep(p.nap);
#pragma unroll
for (int g = 0; g < OKC_FETCH_K; g++)
if (g0 + g < 16)
d[(g0 + g) * 32] = make_uint4(v[g][0], v[g][1], v[g][2], v[g][3]);
}
__syncwarp();
if (lane == 0) {
__threadfence();
atomicAdd(g_fq + FP_RD + tile, 1);
}
}
return;
}
if (tid != 0)
return;
int k = 0, xs = 0, ws = 0;
uint32_t iph = 0, xph = 0, wph = 0;
auto issue_w = [&](const uint8_t *src, int h) {
mbar_wait(WE + 8 * ws, wph ^ 1);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
const uint32_t bar = WF + 8 * ws, dst = sm + FP_S * FP_XB + ws * FP_WB;
asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(h ? 8192 : FP_WB) : "memory");
for (int q = 0; q < 2; q++) {
bulk_g2s(dst + q * FP_WH, src + q * PIECE + h * 4096, 4096, bar);
if (!h)
bulk_g2s(dst + q * FP_WH + 4096, src + q * PIECE + 8192, PIECE - 8192, bar);
}
if (++ws == FP_WS)
ws = 0, wph ^= 1;
};
while (true) {
mbar_wait(IE + 8 * k, iph ^ 1);
const int cur = atomicAdd(g_fq, 1);
bool g1 = false;
int e = 0, r0 = 0, lf = 0, mb = 0, tl = 0, kc = 0;
if (cur < nitems)
locate(cur, g1, e, r0, lf, mb, tl, kc);
iring[k][0] = cur, iring[k][1] = kc | e << 4 | g1 << 12, iring[k][2] = r0, iring[k][3] = lf << 6 | mb;
mbar_arrive(IF + 8 * k);
if (++k == 2)
k = 0, iph ^= 1;
if (cur >= nitems)
break;
const uint8_t *wc = (e < 32 ? (g1 ? p.W1 : p.W2) : (g1 ? p.X1 : p.X2)) + ((size_t)(e & 31) * (g1 ? 32 : 16) + (mb >> 1)) * 64 * PIECE +
(size_t)(2 * (mb & 1)) * PIECE;
for (int h = 0; h <= FP_WL; h++)
issue_w(wc + (size_t)(h >> 1) * 4 * PIECE, h & 1);
if (!g1 || FX) {
const int want = g1 ? min(lf, fp_nn(kc)) : 64, *ctr = g_fq + (g1 ? FP_RD : 1) + tl;
const long long t0 = clock64();
int v;
while (true) {
asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(ctr) : "memory");
if (v >= want)
break;
if (clock64() - t0 > FP_SPIN)
__trap();
__nanosleep(64);
}
if (v > want)
__trap();
asm volatile("fence.proxy.async.global;" ::: "memory");
}
for (int kg = 0; kg < 64; kg++) {
mbar_wait(XE + 8 * xs, xph ^ 1);
tma_x(sm + xs * FP_XB, g1 ? &tm1 : &tm2, kg * KG, r0, XF + 8 * xs, FP_XB);
if (++xs == FP_S)
xs = 0, xph ^= 1;
if (kg && !(kg & 1) && kg < 64 - 2 * FP_WL) {
const int hh = (kg >> 1) + FP_WL;
issue_w(wc + (size_t)(hh >> 1) * 4 * PIECE, hh & 1);
}
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
int k = 0, xs = 0, ws = 0;
uint32_t iph = 0, xph = 0, wph = 0;
while (true) {
mbar_wait(IF + 8 * k, iph);
const int it = __shfl_sync(~0u, iring[k][0], 0), v1 = __shfl_sync(~0u, iring[k][1], 0), r0 = __shfl_sync(~0u, iring[k][2], 0),
v3 = __shfl_sync(~0u, iring[k][3], 0);
mbar_arrive(IE + 8 * k);
if (++k == 2)
k = 0, iph ^= 1;
if (it >= nitems)
break;
const bool g1 = v1 >> 12;
const int kc = v1 & 15, e = (v1 >> 4) & 255, lf = v3 >> 6, mb = v3 & 63, tl = g1 ? it >> 6 : (it - n1) >> 5;
fp_item(p, sm, xs, xph, ws, wph, g1, kc, e, r0, lf, mb, tl);
}
}
}
static CUtensorMap make_map(const torch::Tensor &a, int nt) {
static PFN_cuTensorMapEncodeTiled_v12000 enc = [] {
void *p = nullptr;
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000,
cudaEnableDefault, &q);
TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
return reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
}();
CUtensorMap tm;
const cuuint64_t dims[2] = {(cuuint64_t)a.size(1), (cuuint64_t)a.size(0)},
strides[1] = {(cuuint64_t)a.size(1) * 2};
const cuuint32_t box[2] = {64, (cuuint32_t)nt}, es[2] = {1, 1};
CUresult r = enc(
&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, a.data_ptr(), dims, strides,
box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
return tm;
}
__global__ void route_k(const int *__restrict__ ids,
const int *__restrict__ lsp, int P, int mmax, int nl,
int *__restrict__ key, int *__restrict__ rows,
int *__restrict__ m_idx, int *__restrict__ cnt,
int *__restrict__ starts, int *__restrict__ npad) {
__shared__ int hist[w4::NB + 1], fill[w4::NB + 1], st[w4::NB + 1];
const int ls = *lsp, tid = threadIdx.x;
if (tid <= w4::NB)
hist[tid] = 0, fill[tid] = 0;
__syncthreads();
for (int p = tid; p < P; p += blockDim.x) {
const unsigned u = (unsigned)(ids[p] - ls);
const int k = u < (unsigned)nl ? (int)u : w4::NB;
key[p] = k;
atomicAdd(&hist[k], 1);
}
for (int i = tid; i < mmax + 16; i += blockDim.x)
m_idx[i] = -1;
__syncthreads();
if (tid == 0) {
int acc = 0;
for (int e = 0; e < w4::NB; e++) {
st[e] = acc;
starts[e] = acc;
cnt[e] = hist[e];
acc += (hist[e] + 15) / 16 * 16;
}
npad[0] = acc;
}
__syncthreads();
for (int p = tid; p < P; p += blockDim.x) {
const int k = key[p];
if (k < w4::NB) {
const int r = st[k] + atomicAdd(&fill[k], 1);
rows[p] = r;
m_idx[r] = p;
} else {
rows[p] = mmax;
}
}
}
__device__ int g_rt[128];
__global__ void route1_k(const int *__restrict__ ids,
const int *__restrict__ lsp, int P, int mmax, int nl,
int *__restrict__ key, int *__restrict__ m_idx, long long *__restrict__ dst) {
__shared__ int h[w4::NB + 1];
const int ls = *lsp, tid = threadIdx.x, gt = blockIdx.x * blockDim.x + tid,
gs = gridDim.x * blockDim.x;
if (tid <= w4::NB)
h[tid] = 0;
__syncthreads();
for (int p = gt; p < P; p += gs) {
const unsigned u = (unsigned)(ids[p] - ls);
const int k = u < (unsigned)nl ? (int)u : w4::NB;
key[p] = k;
atomicAdd(&h[k], 1);
}
for (int i = gt; i < mmax + 16; i += gs) {
m_idx[i] = -1;
if (dst)
dst[i] = 0;
}
__syncthreads();
if (tid < w4::NB && h[tid])
atomicAdd(&g_rt[tid], h[tid]);
}
__global__ void route2_k(int *__restrict__ cnt, int *__restrict__ starts,
int *__restrict__ npad) {
if (threadIdx.x == 0) {
int acc = 0;
for (int e = 0; e < w4::NB; e++) {
const int c = g_rt[e];
g_rt[80 + e] = acc;
starts[e] = acc;
cnt[e] = c;
acc += (c + 15) / 16 * 16;
}
npad[0] = acc;
}
}
__global__ void route3_k(const int *__restrict__ key, int P, int mmax,
int *__restrict__ rows, int *__restrict__ m_idx, const long long *__restrict__ bases, long long *__restrict__ dst) {
const int gt = blockIdx.x * blockDim.x + threadIdx.x,
gs = gridDim.x * blockDim.x, lane = threadIdx.x & 31;
for (int p0 = blockIdx.x * blockDim.x; p0 < P; p0 += gs) {
const int p = p0 + threadIdx.x;
const bool in = p < P;
const int k = in ? key[p] : w4::NB;
const unsigned same = __match_any_sync(0xffffffffu, k);
const int rank = __popc(same & ((1u << lane) - 1u));
int base = 0;
if (k < w4::NB && rank == 0)
base = atomicAdd(&g_rt[40 + k], __popc(same));
base = __shfl_sync(0xffffffffu, base, __ffs(same) - 1);
if (in) {
if (k < w4::NB) {
const int r = g_rt[80 + k] + base + rank;
rows[p] = r;
m_idx[r] = p;
if (dst)   // pair p's slot row: home rank p / (P / 8), M1RS_ROW bf16 a row
dst[r] = bases[p / (P >> 3)] + (long long)(p % (P >> 3)) * 8256;
} else {
rows[p] = mmax;
}
}
}
}
std::vector<torch::Tensor> w4_route_dst(torch::Tensor ids, torch::Tensor ls,
int64_t mmax, int64_t nl, torch::Tensor bases) {
TORCH_CHECK(nl == 32 || nl == w4::NB, "local bins");
const int P = ids.numel();
const bool m1 = bases.numel() > 0;
TORCH_CHECK(!m1 || (bases.numel() == 8 && bases.scalar_type() == torch::kInt64 && P >= 8192 && P % 64 == 0), "M1-RS routes");
auto i32 = ids.options().dtype(torch::kInt32);
auto key = torch::empty({P}, i32), rows = torch::empty({P}, i32),
m_idx = torch::empty({mmax + 16}, i32), cnt = torch::empty({w4::NB}, i32),
starts = torch::empty({w4::NB}, i32), npad = torch::empty({1}, i32),
dst = torch::empty({m1 ? mmax + 17 : 0}, ids.options().dtype(torch::kInt64));
long long *d = m1 ? (long long *)dst.data_ptr<int64_t>() : nullptr;
auto st = at::cuda::getCurrentCUDAStream();
if (P >= 8192) {
static int *rt = [] {
void *p = nullptr;
cudaGetSymbolAddress(&p, g_rt);
return (int *)p;
}();
cudaMemsetAsync(rt, 0, 128 * sizeof(int), st);
const int G = std::min(64, (P + 1023) / 1024);
route1_k<<<G, 1024, 0, st>>>(ids.data_ptr<int>(), ls.data_ptr<int>(), P,
(int)mmax, (int)nl, key.data_ptr<int>(),
m_idx.data_ptr<int>(), d);
route2_k<<<1, 32, 0, st>>>(cnt.data_ptr<int>(), starts.data_ptr<int>(),
npad.data_ptr<int>());
route3_k<<<64, 1024, 0, st>>>(key.data_ptr<int>(), P, (int)mmax,
rows.data_ptr<int>(), m_idx.data_ptr<int>(), m1 ? (const long long *)bases.data_ptr<int64_t>() : nullptr, d);
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {key, rows, m_idx, cnt, starts, npad, dst};
}
route_k<<<1, 1024, 0, st>>>(
ids.data_ptr<int>(), ls.data_ptr<int>(), P, (int)mmax, (int)nl,
key.data_ptr<int>(), rows.data_ptr<int>(), m_idx.data_ptr<int>(),
cnt.data_ptr<int>(), starts.data_ptr<int>(), npad.data_ptr<int>());
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {key, rows, m_idx, cnt, starts, npad, dst};
}
std::vector<torch::Tensor> w4_route(torch::Tensor ids, torch::Tensor ls, int64_t mmax, int64_t nl) {
auto v = w4_route_dst(ids, ls, mmax, nl, torch::empty({0}, ids.options()));
v.pop_back();
return v;
}
template <int NT, int S, int MB, bool FUSE>
static void launch_w4rc(torch::Tensor &a, torch::Tensor &w, torch::Tensor &wx, torch::Tensor &sf,
torch::Tensor &cnt, torch::Tensor &start,
torch::Tensor &d, int64_t N, const float *gs,
const __nv_bfloat16 *pwp, float *ssp) {
constexpr int smem = S * w4::stage_bytes<NT>() + 64 + w4::ring_slots<NT, S>() * 6144 + 1024;
static bool once = [&] {
C10_CUDA_CHECK(cudaFuncSetAttribute(w4::w4rc<NT, S, MB, FUSE>,
cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
return true;
}();
(void)once;
const int K = a.size(1);
static const int sms =
at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
w4::w4rc<NT, S, MB, FUSE>
<<<dim3(sms * MB), 256, smem, at::cuda::getCurrentCUDAStream()>>>(
make_map(a, NT), w.data_ptr<uint8_t>(), wx.data_ptr<uint8_t>(),
(const uint8_t *)sf.data_ptr(), cnt.data_ptr<int>(),
start.data_ptr<int>(), (__nv_bfloat16 *)d.data_ptr(), K, (int)N, gs,
pwp, ssp);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void w4_grouped_rs(torch::Tensor a, torch::Tensor w, torch::Tensor wx, torch::Tensor cnt,
torch::Tensor start, torch::Tensor d, int64_t N, int64_t nt,
int64_t maxrows, torch::Tensor gs, torch::Tensor pw,
torch::Tensor ss) {
torch::Tensor &sf = w;
const __nv_bfloat16 *pwp =
ss.numel() > 0 ? (const __nv_bfloat16 *)pw.data_ptr() : nullptr;
float *ssp = ss.numel() > 0 ? ss.data_ptr<float>() : nullptr;
TORCH_CHECK(ss.numel() == 0 || (pw.numel() == N && ss.numel() >= d.size(0)),
"ss shape");
TORCH_CHECK(N % 256 == 0 && a.size(1) == 4096 && w.scalar_type() == torch::kUInt8 &&
w.numel() == (int64_t)32 * (N / 256) * 64 * w4::PIECE && wx.scalar_type() == torch::kUInt8 &&
wx.numel() % ((N / 256) * 64 * w4::PIECE) == 0,
"weight image shape");
const bool fuse = gs.numel() > 0;
const float *g = fuse ? gs.data_ptr<float>() : nullptr;
if (nt == 1129) {
if (fuse)
launch_w4rc<96, 4, 2, true>(a, w, wx, sf, cnt, start, d, N, g, pwp, ssp);
else
launch_w4rc<96, 4, 2, false>(a, w, wx, sf, cnt, start, d, N, g, pwp, ssp);
} else if (nt == 1256) {
if (fuse)
launch_w4rc<256, 4, 1, true>(a, w, wx, sf, cnt, start, d, N, g, pwp, ssp);
else
launch_w4rc<256, 4, 1, false>(a, w, wx, sf, cnt, start, d, N, g, pwp, ssp);
} else {
if (fuse)
launch_w4rc<128, 3, 2, true>(a, w, wx, sf, cnt, start, d, N, g, pwp, ssp);
else
launch_w4rc<128, 3, 2, false>(a, w, wx, sf, cnt, start, d, N, g, pwp, ssp);
}
}
void w4_fused(torch::Tensor a, torch::Tensor w1, torch::Tensor w2, torch::Tensor x1, torch::Tensor x2, torch::Tensor cnt,
torch::Tensor start, torch::Tensor a2, torch::Tensor gs, torch::Tensor pw, torch::Tensor ss, int64_t pairs,
torch::Tensor dst, torch::Tensor inv, std::vector<int64_t> fx) {
constexpr int smem = w4::FP_BARS + 256 + 1024;
static bool once = [] {
C10_CUDA_CHECK(cudaFuncSetAttribute(w4::w4fp<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
C10_CUDA_CHECK(cudaFuncSetAttribute(w4::w4fp<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
return true;
}();
(void)once;
static int *q = [] {
void *p = nullptr;
cudaGetSymbolAddress(&p, w4::g_fq);
return (int *)p;
}();
static const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
const int ntmax = (int)(pairs / 256) + w4::NB + 1;   // tiles <= sum over the local bins of ceil(rows / 256)
TORCH_CHECK(ntmax <= w4::FP_MAXT && a.size(1) == 4096 && a2.size(1) == 4096 && ss.numel() >= a.size(0), "fused shapes");
TORCH_CHECK(w1.numel() == (int64_t)32 * 32 * 64 * w4::PIECE && w2.numel() == (int64_t)32 * 16 * 64 * w4::PIECE &&
x1.numel() % (32 * 64 * w4::PIECE) == 0 && x1.numel() / 2 == x2.numel(), "weight image shape");
auto st = at::cuda::getCurrentCUDAStream();
const bool f = !fx.empty();
TORCH_CHECK(!f || (fx.size() == 12 && dst.numel() && inv.numel() == a.size(0) && inv.scalar_type() == torch::kInt32), "fetch args");
C10_CUDA_CHECK(cudaMemsetAsync(q, 0, ((f ? w4::FP_RD : 1) + ntmax) * sizeof(int), st));
w4::FPA p{w1.data_ptr<uint8_t>(), w2.data_ptr<uint8_t>(), x1.data_ptr<uint8_t>(), x2.data_ptr<uint8_t>(), cnt.data_ptr<int>(), start.data_ptr<int>(),
(__nv_bfloat16 *)a2.data_ptr(), (__nv_bfloat16 *)a.data_ptr(), gs.data_ptr<float>(),
(const __nv_bfloat16 *)pw.data_ptr(), ss.data_ptr<float>(),
dst.numel() ? (const long long *)dst.data_ptr<int64_t>() : nullptr};
TORCH_CHECK(!dst.numel() || dst.numel() > a.size(0), "M1-RS table");
if (f) {
p.inv = inv.data_ptr<int>();
for (int i = 0; i < 8; i++)
p.xb[i] = fx[i];
p.xw = (unsigned *)fx[8], p.want = (int)fx[9], p.S = (int)fx[10], p.nap = (int)fx[11];
}
auto kern = f ? &w4::w4fp<true> : &w4::w4fp<false>;
kern<<<sms, 384, smem, st>>>(make_map(a, 256), make_map(a2, 256), p);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__global__ void pull_k(const int *__restrict__ plan, const long long *__restrict__ peers, uint4 *__restrict__ d13,
uint4 *__restrict__ d2, int rank) {
const int s = blockIdx.y, z = blockIdx.z;
if (plan[3 * s + 2] != rank)
return;
const size_t n = (size_t)(z ? 16 : 32) * 64 * w4::PIECE / 16;
const uint4 *src = reinterpret_cast<const uint4 *>(peers[8 * z + plan[3 * s]]) + plan[3 * s + 1] * n;
uint4 *dst = (z ? d2 : d13) + s * n;
for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
dst[i] = src[i];
}
constexpr int PL_G = 64, PL_S = 4;   // planner blocks; most moves (= helper slots, w4::NB - 32)
__device__ __forceinline__ int pl_ns(int k) {
return k == 0 ? 36018 : k == 1 ? 35402 : k == 2 ? 31163 : k == 3 ? 29052 : k == 5 ? 23561 : k == 6 ? 19843 : 0;
}
__device__ __forceinline__ int pl_cost(int c) {
if (c <= 0)
return 0;
const w4::FPT f = w4::fp_tiles(c);
return f.k0 * 36018 + pl_ns(f.ka) + (f.kb < 0 ? 0 : pl_ns(f.kb));
}
__global__ void __launch_bounds__(1024) plan1_k(const int *__restrict__ ids, int P, int chunk, int *__restrict__ ph) {
__shared__ int cnt[256];
if (threadIdx.x < 256)
cnt[threadIdx.x] = 0;
__syncthreads();
for (int p = blockIdx.x * chunk + threadIdx.x; p < min(P, (blockIdx.x + 1) * chunk); p += blockDim.x)
if ((unsigned)ids[p] < 256u)
atomicAdd(&cnt[ids[p]], 1);
__syncthreads();
if (threadIdx.x < 256)
ph[256 * blockIdx.x + threadIdx.x] = cnt[threadIdx.x];
}
__global__ void __launch_bounds__(1024) plan2_k(const int *__restrict__ ids, int P, int chunk, const int *__restrict__ ph,
int rank, int slots, int pen, const float *__restrict__ own13,
const float *__restrict__ own2, const float *__restrict__ all13,
const float *__restrict__ all2, int *__restrict__ key,
int *__restrict__ pulls, float *__restrict__ g13, float *__restrict__ g2) {
__shared__ int cnt[256], t[8], pre[33], ba[8], bd[8], rest[8], lb[3], tab[16], mv[PL_S][5], val[PL_S + 1], xs[PL_S], lo[PL_S], hi[PL_S], hs[PL_S], wb[PL_S][33];
__shared__ unsigned long long b1;
__shared__ unsigned b2, ub;
const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5, bk = blockIdx.x;
if (tid < 256) {
int c = 0;
for (int j = 0; j < (int)gridDim.x; j++)
c += ph[256 * j + tid];
cnt[tid] = c;
c = __reduce_add_sync(~0u, pl_cost(c));
if (lane == 0)
t[wid] = c;
if (tid < 16)
tab[tid] = pl_cost(32 * tid + 1) - (tid < 8 ? 0 : 36018);
}
auto cost = [&](int c) { return c <= 0 ? 0 : ((c - 1) >> 8) * 36018 + tab[(c > 256) << 3 | ((c - 1) >> 5 & 7)]; };
auto pulled = [&](int r, int n) {
int k = 0;
for (int i = 0; i < n; i++) {
if (mv[i][2] != r)
continue;
int by = 0, fr = 0;
for (int q = 0; q < n; q++)
by += mv[q][2] == r, fr += mv[q][0] == mv[i][0];
k = max(k, max(by, fr));
}
return t[r] + pen * k;
};
__syncthreads();
int n = 0, pv = pulled(lane & 7, 0), mx = __reduce_max_sync(~0u, pv);
for (; n < slots; n++) {
const int A = __ffs(__ballot_sync(~0u, pv == mx)) - 1;
if (tid == 0)
val[n] = mx;
if (tid < 8) {   // candidate helper tid: the charges of the n moves so far with (A -> tid) appended
int dd[PL_S + 1], aa[PL_S + 1], ch[8] = {0, 0, 0, 0, 0, 0, 0, 0};
for (int i = 0; i < n; i++)
dd[i] = mv[i][2], aa[i] = mv[i][0];
dd[n] = tid, aa[n] = A;
for (int i = 0; i <= n; i++) {
int by = 0, fr = 0;
for (int q = 0; q <= n; q++)
by += dd[q] == dd[i], fr += aa[q] == aa[i];
ch[dd[i]] = max(ch[dd[i]], max(by, fr));
}
int a = 0, b = 0, rs = 0;
for (int r = 0; r < 8; r++) {
const int v = t[r] + pen * ch[r];
a = r == A ? v : a, b = r == tid ? v : b, rs = r == A || r == tid ? rs : max(rs, v);
}
const int x = tid == A ? 0x7fffffff : 0;
ba[tid] = a, bd[tid] = b, rest[tid] = rs;
lb[0] = __reduce_min_sync(0xffu, max(a, x)), lb[1] = __reduce_min_sync(0xffu, max(b, x)), lb[2] = __reduce_min_sync(0xffu, max(rs, x));
}
if (wid == 1) {
int s = (cnt[32 * A + lane] + 31) >> 5;
for (int o = 1; o < 32; o <<= 1) {
const int y = __shfl_up_sync(~0u, s, o);
s += lane >= o ? y : 0;
}
pre[lane + 1] = s;
if (lane == 0)
pre[0] = 0;
}
if (tid == 0)
b1 = ~0ull, b2 = ~0u, ub = ~0u;
__syncthreads();
if (tid < 256) {
const int d = tid & 7, c = cnt[32 * A + (tid >> 3)], m = min(c, max(1, (int)((long long)(ba[d] - bd[d]) * 128 / 36018)));
const unsigned v = d == A || !c ? ~0u : max(max(ba[d] + cost(c - m) - cost(c), bd[d] + cost(m)), rest[d]);
if (const unsigned w = __reduce_min_sync(~0u, v); lane == 0)
atomicMin(&ub, w);
}
__syncthreads();
unsigned long long k1 = ~0ull;
unsigned k2 = ~0u;
for (int i = tid; i < pre[32]; i += blockDim.x) {
int j = 0;
for (int h = 16; h; h >>= 1)
j += pre[j + h] <= i ? h : 0;
const int q = i - pre[j], c = cnt[32 * A + j], cc = cost(c);
for (int e = 0; e < 2; e++) {
const int m = e ? c - 32 * q : 32 * q + 1, ca = cost(c - m) - cc, cd = cost(m);
if ((unsigned)max(max(lb[0] + ca, lb[1] + cd), lb[2]) > ub)
continue;
for (int d = 0; d < 8; d++) {
const int pair = max(ba[d] + ca, bd[d] + cd);
const unsigned long long y = (unsigned long long)max(pair, rest[d]) << 32 | (unsigned)pair;
const unsigned z = d << 27 | j << 22 | m;
if (d != A && (y < k1 || (y == k1 && z < k2)))
k1 = y, k2 = z;
}
}
}
for (int o = 16; o; o >>= 1) {
const unsigned long long y = __shfl_xor_sync(~0u, k1, o);
const unsigned z = __shfl_xor_sync(~0u, k2, o);
if (y < k1 || (y == k1 && z < k2))
k1 = y, k2 = z;
}
if (lane == 0)
atomicMin(&b1, k1);
__syncthreads();
if (lane == 0 && k1 == b1)
atomicMin(&b2, k2);
__syncthreads();
if (b1 == ~0ull)
break;
if (tid == 0) {
const int d = b2 >> 27, x = 32 * A + (b2 >> 22 & 31), m = b2 & 0x3FFFFF, c = cnt[x];
t[A] += cost(c - m) - cost(c), t[d] += cost(m), cnt[x] = c - m;
mv[n][0] = A, mv[n][1] = x, mv[n][2] = d, mv[n][3] = m, mv[n][4] = c;
}
__syncthreads();
pv = pulled(lane & 7, n + 1), mx = __reduce_max_sync(~0u, pv);
}
if (tid == 0) {
val[n] = mx;
int keep = 0;
for (int i = 1; i <= n; i++)
keep = val[i] < val[keep] ? i : keep;
for (int s = 0; s < PL_S; s++) {
const bool on = s < keep;
const int x = on ? mv[s][1] : 0;
xs[s] = on ? x : -2, lo[s] = on ? mv[s][4] - mv[s][3] : 0, hi[s] = on ? mv[s][4] : 0, hs[s] = on ? mv[s][2] : -1;
if (bk == 0 && s < slots) {
pulls[3 * s] = x >> 5, pulls[3 * s + 1] = x & 31, pulls[3 * s + 2] = hs[s];
g13[32 + s] = all13[x], g2[32 + s] = all2[x];
}
}
}
if (bk == 0 && tid < 32)
g13[tid] = own13[tid], g2[tid] = own2[tid];
__syncthreads();
const int nw = blockDim.x >> 5, c0 = bk * chunk, c1 = min(P, c0 + chunk), seg = ((c1 - c0 + nw - 1) / nw + 31) & ~31;
const int p0 = c0 + wid * seg, p1 = min(c1, p0 + seg);
int run[PL_S] = {0, 0, 0, 0};
for (int p = p0 + lane; p < p1; p += 32)
for (int s = 0; s < PL_S; s++)
run[s] += ids[p] == xs[s];
for (int s = 0; s < PL_S; s++) {
const int c = __reduce_add_sync(~0u, run[s]);
if (lane == 0)
wb[s][wid] = c;
}
if (tid < PL_S) {
int c = 0;
for (int j = 0; j < bk && xs[tid] >= 0; j++)
c += ph[256 * j + xs[tid]];
wb[tid][32] = c;
}
__syncthreads();
for (int s = 0; s < PL_S; s++) {
run[s] = wb[s][32];
for (int w = 0; w < wid; w++)
run[s] += wb[s][w];
}
for (int q = p0; q < p1; q += 32) {
const int p = q + lane, e = p < p1 ? ids[p] : -1;
int k = (unsigned)(e - 32 * rank) < 32u ? e - 32 * rank : w4::NB;
for (int s = 0; s < PL_S; s++) {
const unsigned b = __ballot_sync(~0u, e == xs[s]);
const int pos = run[s] + __popc(b & ((1u << lane) - 1u));
run[s] += __popc(b);
if (e == xs[s] && pos >= lo[s] && pos < hi[s])
k = hs[s] == rank ? 32 + s : w4::NB;
}
if (p < p1)
key[p] = k;
}
}
std::vector<torch::Tensor> w4_plan(torch::Tensor ids, torch::Tensor own13, torch::Tensor own2, torch::Tensor all13,
torch::Tensor all2, int64_t rank, int64_t slots, int64_t pen) {
TORCH_CHECK(ids.scalar_type() == torch::kInt32 && ids.is_contiguous() && ids.numel() < (1 << 22) && slots >= 1 &&
slots <= w4::NB - 32 && slots <= PL_S && pen >= 0 && all13.numel() == 256 && all2.numel() == 256, "plan inputs");
const int P = ids.numel(), chunk = (P + PL_G - 1) / PL_G;
auto st = at::cuda::getCurrentCUDAStream();
auto key = torch::empty({P}, ids.options()), pulls = torch::empty({slots, 3}, ids.options()),
ph = torch::empty({PL_G, 256}, ids.options()), g13 = torch::empty({32 + slots}, own13.options()),
g2 = torch::empty({32 + slots}, own13.options());
plan1_k<<<PL_G, 1024, 0, st>>>(ids.data_ptr<int>(), P, chunk, ph.data_ptr<int>());
plan2_k<<<PL_G, 1024, 0, st>>>(ids.data_ptr<int>(), P, chunk, ph.data_ptr<int>(), (int)rank, (int)slots, (int)pen,
own13.data_ptr<float>(), own2.data_ptr<float>(), all13.data_ptr<float>(), all2.data_ptr<float>(),
key.data_ptr<int>(), pulls.data_ptr<int>(), g13.data_ptr<float>(), g2.data_ptr<float>());
C10_CUDA_KERNEL_LAUNCH_CHECK();
return {key, pulls, g13, g2};
}
void w4_pull(torch::Tensor plan, torch::Tensor peers, torch::Tensor d13, torch::Tensor d2, int64_t rank) {
const int slots = plan.size(0);
TORCH_CHECK(plan.size(1) == 3 && plan.is_contiguous() && peers.numel() == 16 && d13.numel() == slots * (int64_t)32 * 64 * w4::PIECE &&
d2.numel() == slots * (int64_t)16 * 64 * w4::PIECE, "pull shapes");
pull_k<<<dim3(64, slots, 2), 512, 0, at::cuda::getCurrentCUDAStream()>>>(
plan.data_ptr<int>(), (const long long *)peers.data_ptr<int64_t>(), (uint4 *)d13.data_ptr(), (uint4 *)d2.data_ptr(), (int)rank);
C10_CUDA_KERNEL_LAUNCH_CHECK();
}
constexpr long long M1RS_SPIN = 60 * w4::FP_SPIN;
__device__ void m1rs_spin(unsigned *ctl, unsigned want) {
  for (long long t0 = clock64();; __nanosleep(64)) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ctl) : "memory");
    if ((int)(v - ctl[1] - want) >= 0)
      break;
    if (clock64() - t0 > M1RS_SPIN)
      __trap();
  }
  ctl[1] += want;
}
__global__ void m1rs_wait_k(unsigned *ctl, unsigned want) { m1rs_spin(ctl, want); }
__global__ void m1rs_push_k(const float *ss, const long long *dst, int rows, const long long *sig) {
  for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < rows; r += gridDim.x * blockDim.x)
    if (dst[r])
      *reinterpret_cast<float *>(dst[r] + 2 * 4096) = ss[r];
  __syncthreads();
  if (threadIdx.x < 8)
    w4::m1rs_release(sig, threadIdx.x);
}
__global__ void sp_cols_push_k(const uint4 *x, const long long *dst, int rows, int rank, const long long *sig) {
  const long long n = 8ll * rows * 128, first = (long long)rank * rows * 128;
  for (long long j = (long long)blockIdx.x * blockDim.x + threadIdx.x; j < n; j += (long long)gridDim.x * blockDim.x) {
    const long long i = j + first < n ? j + first : j + first - n, row = i >> 7;
    const int h = (int)(row / rows);
    reinterpret_cast<uint4 *>(dst[h] + ((row - (long long)h * rows) * 8192 + rank * 1024) * 2)[i & 127] = x[i];
  }
  __syncthreads();
  if (threadIdx.x < 8)
    w4::m1rs_release(sig, threadIdx.x);
}
void sp_cols_push(torch::Tensor x, torch::Tensor dst, int64_t rank, torch::Tensor sig) {
  static const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  TORCH_CHECK(x.dim() == 2 && x.size(1) == 1024 && x.size(0) % 8 == 0 && x.is_contiguous() && x.scalar_type() == at::kBFloat16 &&
              dst.numel() == 8 && sig.numel() == 8 && rank >= 0 && rank < 8, "sp_cols_push inputs");
  sp_cols_push_k<<<sms, 1024, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4 *)x.data_ptr(), (const long long *)dst.data_ptr<int64_t>(),
                                                                     (int)(x.size(0) / 8), (int)rank, (const long long *)sig.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__global__ void sp_push_k(const uint4 *x, const long long *dst, const long long *sig, int W, int rank, long long n, long long off) {
  for (int j = 1; j <= W; j++) {
    uint4 *d = reinterpret_cast<uint4 *>(dst[(rank + j) % W] + off) + rank * n;
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
      d[i] = x[i];
  }
  __syncthreads();
  if (threadIdx.x < 8 && sig)
    w4::m1rs_release(sig, threadIdx.x);
}
void sp_push(torch::Tensor x, torch::Tensor dst, torch::Tensor sig, int64_t rank, int64_t off) {
  static const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t n = x.nbytes(), S = sig.numel();
  TORCH_CHECK(x.is_contiguous() && (n | off) % 16 == 0 && S % 8 == 0, "sp_push");
  sp_push_k<<<S ? sms : 1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint4 *)x.data_ptr(), (const long long *)dst.data_ptr(), S ? (const long long *)sig.data_ptr() : nullptr, dst.numel(), rank, n / 16, off);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
__global__ void __launch_bounds__(1024) sp_xchg_k(const uint4 *__restrict__ x, const long long *__restrict__ dst, const long long *__restrict__ sig, unsigned *ctl, int rank, int rp,
                                                  int c, int d, long long ss, long long doff) {
  const int p = (rank + 1 + blockIdx.x % 8) % 8, E = rp * c, step = gridDim.x / 8 * blockDim.x;
  for (int e = blockIdx.x / 8 * blockDim.x + threadIdx.x; e < E; e += step) {
    const int r = e / c;
    reinterpret_cast<uint4 *>(dst[p])[doff + (long long)r * d + e - r * c] = x[p * ss + e];
  }
  __syncthreads();
  if (!threadIdx.x) {
    w4::m1rs_release(sig, p);
    if (blockIdx.x == gridDim.x - 1)
      m1rs_spin(ctl, gridDim.x);
  }
}
void sp_xchg(torch::Tensor x, torch::Tensor dst, torch::Tensor sig, torch::Tensor ctl, std::vector<int64_t> a) {
  static const int g = at::cuda::getCurrentDeviceProperties()->multiProcessorCount / 8 * 8;
  TORCH_CHECK(x.nbytes() % 16 == 0 && a.size() == 6, "sp_xchg");
  sp_xchg_k<<<g, 1024, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4 *)x.data_ptr(), (const long long *)dst.data_ptr<int64_t>(), (const long long *)sig.data_ptr<int64_t>(),
                                                              (unsigned *)ctl.data_ptr(), a[0], a[1], a[2], a[3], a[4], a[5]);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void m1rs_wait(torch::Tensor ctl, int64_t want) {
  m1rs_wait_k<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>((unsigned *)ctl.data_ptr(), (unsigned)want);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
void m1rs_push(torch::Tensor ss, torch::Tensor dst, torch::Tensor sig) {   // rows: dst's but the spare last entry
  static const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  m1rs_push_k<<<sms, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const float *)ss.data_ptr(), (const long long *)dst.data_ptr(),
                                                                   std::max<int>(dst.numel() - 1, 0), (const long long *)sig.data_ptr<int64_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
""".replace("//WG_LISTS\n", _wg_lists())
