"""Dispatch for Muse Spark Open's dense BF16 projections and FP32 router on Hopper (qkv_gate, o, pooler, unpooler
and its 1024-row slice, router [256, 8192]): cuBLASLt plans searched at load plus a split-K mma.sync router kernel.

hopper_proj_setup(model), once after the weights load and before graph capture:
  1. weights stay where SGLang put them (layouts that read W [n, k] in place). Per MoE layer the pooler moves into one
     buffer [pooler; hi; lo] (the router's BF16 hi / lo split appended) and its weight becomes a view of it;
  2. one plan per (call, bucket rep m): every cuBLASLt candidate for the two in-place layouts, checked against an FP64
     reference (relative L2 <= 1.5x stock's, worst row <= 2x), the fastest kept one taken only if it beats stock with
     a cold L2 by max(0.3 us, 2%); TP rank 0 races, the table is broadcast so every rank builds the same plans;
  3. every captured graph size is checked again (bar and race); ours runs at a size only if it is
     >= HOPPER_PROJ_SIZE_MARGIN us faster.
Every call that is not registered, not a checked size, or has a bias takes the stock path (returns None).
"""

import logging
import threading
import time

import torch

from sglang.srt.layers.muse_spark.muse_spark_hopper import (
    hopper_enabled,
    hopper_unsupported,
)

HOPPER_PROJ_CELLS = (
    ("o", 3072),
    ("o", 16384),
    ("pooler", 8),
    ("pooler", 16),
    ("pooler", 32),
    ("pooler", 64),
    ("pooler", 128),
    ("pooler", 256),
    ("pooler", 16384),
    ("qkv_gate", 8),
    ("qkv_gate", 16),
    ("qkv_gate", 32),
    ("qkv_gate", 64),
    ("qkv_gate", 128),
    ("qkv_gate", 256),
    ("qkv_gate", 768),
    ("router", 16),
    ("router", 32),
    ("router", 64),
    ("router", 128),
    ("router", 256),
    ("router", 768),
    ("router", 16384),
    ("unpooler", 8),
    ("unpooler", 128),
    ("unpooler", 3072),
    ("unpooler", 16384),
)
HOPPER_PROJ_SV_ROUTER = (8,)
HOPPER_PROJ_REPS = (8, 16, 32, 64, 128, 256, 768, 3072, 16384)
HOPPER_PROJ_SIZE_MARGIN = 0.3
HOPPER_PROJ_SHAPES = {
    "qkv_gate": (2304, 8192),
    "o": (8192, 1024),
    "pooler": (4096, 8192),
    "unpooler": (8192, 4096),
}
HOPPER_PROJ_SV_INST = (8, 1, 4)
_PJ = {
    "ready": False,
    "reg": {},
    "plans": {},
    "ws": {},
    "mods": {},
    "router": {},
    "sz": {},
}
_pj_logger = logging.getLogger(__name__)


def _pj_build_lx():
    import glob
    import os

    from torch.utils.cpp_extension import CUDA_HOME

    from sglang.kernels.jit.utils import KERNEL_PATH
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    major = (torch.version.cuda or "13").split(".")[0]
    dirs = [
        d
        for d in {
            os.path.join(CUDA_HOME or "/usr/local/cuda", "lib64"),
            os.path.join(
                os.path.dirname(os.path.dirname(torch.__file__)),
                "nvidia",
                "cublas",
                "lib",
            ),
        }
        if glob.glob(os.path.join(d, "libcublasLt.so*"))
    ]
    src = KERNEL_PATH / "csrc" / "muse_spark_hopper"
    return load_extension_with_recovery(
        name=f"muse_spark_hopper_proj_cublaslt_so_{major}",
        sources=[str(src / "proj_cublaslt.cpp")],
        extra_cflags=["-O3"],
        extra_ldflags=[f"-L{d}" for d in sorted(dirs)] + [f"-l:libcublasLt.so.{major}"],
        with_cuda=True,
    )


def _pj_build_sv():
    from sglang.kernels.jit.utils import KERNEL_PATH
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    src = KERNEL_PATH / "csrc" / "muse_spark_hopper"
    return load_extension_with_recovery(
        name="muse_spark_hopper_router_splitk",
        sources=[str(src / "router_splitk.cu"), str(src / "router_splitk.cpp")],
        with_cuda=True,
        extra_cuda_cflags=[
            "-O3",
            "-gencode=arch=compute_90a,code=sm_90a",
            "-Xcompiler",
            "-fvisibility=hidden",
        ],
    )


def hopper_proj_rep(m):
    for r in HOPPER_PROJ_REPS:
        if m <= r:
            return r
    return None


def _pj_ws(dev, role):
    key = (str(dev), role)
    if key not in _PJ["ws"]:
        _PJ["ws"][key] = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
    return _PJ["ws"][key]


def _pj_inputs(m, k, dev, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((m, k), generator=g, device=dev).to(torch.bfloat16)
    for r in range(3, m, 8):
        x[r] = 0
        x[r, (131 * r + 7) % k] = 32.0
    return x


def hopper_proj_err(out, ref):
    o, r = out.double(), ref.double()
    if not bool(torch.isfinite(o).all()):
        return float("inf"), float("inf")
    rn = r.norm(dim=1)
    floor = 0.1 * rn.mean()
    rel = float((o - r).norm() / r.norm().clamp_min(1e-30))
    row = float(((o - r).norm(dim=1) / torch.maximum(rn, floor).clamp_min(1e-30)).max())
    return rel, row


def hopper_proj_time(fns, rounds, flush):
    import statistics

    # one side stream for every race: torch keeps a cuBLAS workspace (32 MiB on Hopper) for each stream it ran on,
    # and each new torch.cuda.Stream() takes the next of a pool of 32
    if "stream" not in _PJ:
        _PJ["stream"] = torch.cuda.Stream()
    s = _PJ["stream"]
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for fn in fns.values():
            fn()
    torch.cuda.current_stream().wait_stream(s)
    graphs = {}
    for key, fn in fns.items():
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        graphs[key] = gr
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = {key: [] for key in graphs}
    for rnd in range(rounds + 1):
        for key, gr in graphs.items():
            flush.sum()
            a.record()
            gr.replay()
            b.record()
            b.synchronize()
            if rnd >= 1:
                ts[key].append(a.elapsed_time(b) * 1000.0)
    del graphs
    torch.cuda.empty_cache()
    return {key: statistics.median(v) for key, v in ts.items()}


def _pj_split2(x, hi, lo):
    acc = torch.mm(x, hi.t(), out_dtype=torch.float32)
    acc += torch.mm(x, lo.t(), out_dtype=torch.float32)
    return acc


def _pj_tf32_linear(x, w32):
    prev = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return torch.nn.functional.linear(x.float(), w32)
    finally:
        torch.set_float32_matmul_precision(prev)


def _pj_run(mod, plan, i, x, w, f32, ws):
    lay = int(mod.lx_info(plan, i)[10])
    out = torch.empty(
        (x.shape[0], w.shape[1] if (lay >> 1) & 1 else w.shape[0]),
        dtype=torch.float32 if f32 else torch.bfloat16,
        device=x.device,
    )
    mod.lx_run(plan, i, x, w, out, ws)
    return out


def _pj_tune(
    mod, m, wmap, x, xx, parts, refs, stock_parts, stock_fn, flush, f32=False, rounds=7
):
    dev = x.device
    n = wmap[0].shape[0]
    kk = wmap[0].shape[1]
    es = [hopper_proj_err(sp, r) for sp, r in zip(stock_parts, refs)]
    ws = _pj_ws(dev, "tune")
    cap = 160 if m <= 256 else 96 if m <= 3072 else 40
    cands = []
    for lay in wmap:
        plan = mod.lx_plan(m, n, kk, int(f32), lay, ws.numel(), 32, 1, cap)
        cands += [(plan, i, lay) for i in range(mod.lx_count(plan))]

    def passing(cs):
        ok = {}
        for plan, i, lay in cs:
            info = mod.lx_info(plan, i)
            if not _pj_red_ok(int(info[2]), int(info[3]), f32):
                continue
            out = _pj_run(mod, plan, i, xx, wmap[lay], f32, ws)
            e = [hopper_proj_err(o, r) for o, r in zip(parts(out), refs)]
            if all(
                a[0] <= 1.5 * b[0] + 1e-9 and a[1] <= 2.0 * b[1] + 1e-9
                for a, b in zip(e, es)
            ):
                ok[(plan, i, lay)] = e
        return ok

    ok = passing(cands)
    if not ok:
        return None

    def fn(c):
        return lambda: mod.lx_run(
            c[0],
            c[1],
            xx,
            wmap[c[2]],
            torch.empty(
                (m, n), dtype=torch.float32 if f32 else torch.bfloat16, device=dev
            ),
            ws,
        )

    t1 = hopper_proj_time({c: fn(c) for c in ok}, 2, flush)
    lead = sorted(t1, key=t1.get)[:4]
    more = []
    for plan, i, lay in lead:
        n0 = mod.lx_count(plan)
        mod.lx_refine(plan, i, ws.numel(), 24)
        more += [(plan, j, lay) for j in range(n0, mod.lx_count(plan))]
    ok2 = passing(more)
    ok.update(ok2)
    fns = {c: fn(c) for c in set(lead) | set(ok2)}
    fns["stock"] = stock_fn
    t = hopper_proj_time(fns, rounds, flush)
    ts = t.pop("stock")
    best = min(t, key=t.get)
    rec = (best[0], best[1], best[2], t[best], ts, ok[best], es, len(cands), len(ok))
    return rec if t[best] < ts - max(0.3, 0.02 * ts) else ("stock",) + rec[3:]


def _pj_layers(model):
    out = []
    for mod in model.modules():
        if type(mod).__name__ == "MuseSpark1xRouter":
            out.append(("router", mod))
            continue
        w = getattr(mod, "weight", None)
        if (
            not isinstance(w, torch.Tensor)
            or w.dim() != 2
            or w.dtype != torch.bfloat16
            or not w.is_cuda
        ):
            continue
        for call, shape in HOPPER_PROJ_SHAPES.items():
            if tuple(w.shape) == shape:
                out.append((call, mod))
    return out


def _pj_split(w32):
    hi = w32.to(torch.bfloat16)
    return hi, (w32 - hi.float()).to(torch.bfloat16)


def _pj_sv_rows(hi, lo, br):
    r, k = hi.shape
    h = br // 2
    assert r % h == 0, (
        f"Muse Spark Hopper projections: sv router rows need the expert count ({r}) to be a multiple of {h}"
    )
    return (
        torch.stack([hi.view(r // h, h, k), lo.view(r // h, h, k)], dim=1)
        .reshape(2 * r, k)
        .contiguous()
    )


def hopper_proj_sizes():
    from sglang.srt.runtime_context import get_exec, get_spec

    graph = get_exec().graph.cuda_graph_config
    k = get_spec().speculative_num_draft_tokens or 1
    return tuple(
        sorted({k * b for b in graph.decode.bs or ()} | set(graph.prefill.bs or ()))
    )


def hopper_proj_setup(model, world=8, rank=0, sizes=None, group=None):
    if _PJ["ready"] or not hopper_enabled("PROJ", hopper_unsupported()):
        return
    _PJ["ready"] = True
    t0 = time.time()
    _pj_setup(
        model,
        world,
        rank,
        t0,
        hopper_proj_sizes() if sizes is None else tuple(sizes),
        group,
    )


def _pj_setup(model, world, rank, t0, sizes, group):
    layers = _pj_layers(model)
    if not layers:
        return
    dev = layers[0][1].weight.device
    box = {}
    th = threading.Thread(
        target=lambda: box.update(sv=_pj_build_sv()) if HOPPER_PROJ_SV_ROUTER else None
    )
    th.start()
    mod = _pj_build_lx()
    th.join()
    sv = box.get("sv")
    _PJ["mods"]["lx"], _PJ["mods"]["sv"] = mod, sv
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    flush.fill_(1.0)
    extra = 0
    first = {}
    for call, m_ in layers:
        if call == "pooler":
            gate = _pj_parent_router(model, m_)
            if gate is None:
                continue
            npool = m_.weight.shape[0]
            nr = gate.weight.shape[0]
            assert (
                gate.weight.dim() == 2 and gate.weight.shape[1] == m_.weight.shape[1]
            ), (
                f"Muse Spark Hopper projections: router weight {tuple(gate.weight.shape)} does not match the pooler's input width "
                f"{m_.weight.shape[1]}"
            )
            hi, lo = _pj_split(gate.weight.float())
            buf = torch.cat([m_.weight, hi, lo], dim=0).contiguous()
            m_.weight.data = buf[:npool]
            ent = {"hl": buf[npool:], "npool": npool, "nr": nr, "w32": gate.weight}
            extra += hi.numel() * 4
            if (
                sv is not None
                and HOPPER_PROJ_SV_ROUTER
                and nr % (8 * HOPPER_PROJ_SV_INST[0]) == 0
                and nr <= 2048
            ):
                ent["sv"] = _pj_sv_rows(hi, lo, 16 * HOPPER_PROJ_SV_INST[0])
                extra += hi.numel() * 4
            _PJ["router"][id(gate.weight)] = ent
            first.setdefault("router", ent)
        if call != "router":
            first.setdefault(call, m_)
    reg = {}
    for call, m_ in layers:
        if call == "router":
            continue
        w = m_.weight
        reg[(w.data_ptr(), tuple(w.shape))] = {"call": call, "w": w}
        if call == "unpooler":
            nl = w.shape[0] // world
            sl = w[rank * nl : (rank + 1) * nl]
            reg[(sl.data_ptr(), tuple(sl.shape))] = {"call": "unpooler_s", "w": sl}
    _PJ["reg"] = reg
    shared = group is not None and world > 1
    if not shared or rank == 0:
        _pj_race_all(mod, sv, first, sizes, world, rank, dev, flush)
        table = _pj_export(mod, _PJ["sz_local"])
    else:
        table = torch.zeros((0, len(_PJ_ROW)), dtype=torch.int64)
    if shared:
        table = _pj_broadcast(table, group, dev)
    _PJ["sz"] = _pj_import(mod, table)
    if rank == 0:
        _pj_logger.info(
            "Muse Spark Hopper projection plans (%s): %s",
            ",".join(_PJ_ROW),
            ";".join(",".join(str(v) for v in r) for r in table.tolist()),
        )
    del flush
    torch.cuda.synchronize()
    _pj_logger.info(
        "Muse Spark Hopper projections: %d weights, %d cells (%d ours), %d sizes ours, extra %.1f MB per MoE layer, %.0f s",
        len(reg),
        len(_PJ["plans"]),
        sum(1 for r in _PJ["plans"].values() if r[0] != "stock"),
        len(_PJ["sz"]),
        extra / 2**20 / max(1, len(_PJ["router"])),
        time.time() - t0,
    )


def _pj_race_all(mod, sv, first, sizes, world, rank, dev, flush):
    plans = {}
    for call, rep in sorted(HOPPER_PROJ_CELLS, key=lambda c: (c[1], c[0])):
        key = "unpooler_s" if (call == "unpooler" and rep <= 8) else call
        got = _pj_cell(mod, call, rep, first, world, rank, dev, flush)
        if got is not None:
            plans[(key, rep)] = got
    _PJ["plans"] = plans
    _PJ["sz_local"] = _pj_sizes(mod, sv, plans, first, sizes, world, rank, dev, flush)


_PJ_KEYS = ("qkv_gate", "o", "pooler", "unpooler", "unpooler_s", "router", "sv")
_PJ_ROW = (
    "key",
    "m",
    "sv",
    "layout",
    "f32",
    "n",
    "k",
    "algo",
    "tile",
    "splitk",
    "reduction",
    "swizzle",
    "custom",
    "stages",
    "inner",
    "cluster",
)
HOPPER_PROJ_REDUCTIONS = (2,)


def _pj_red_ok(split, red, f32):
    return split in (0, 1) or red in HOPPER_PROJ_REDUCTIONS or (bool(f32) and red == 4)


def _pj_export(mod, sz):
    rows = []
    for (key, m), got in sorted(
        sz.items(), key=lambda kv: (_PJ_KEYS.index(kv[0][0]), kv[0][1])
    ):
        if got[0] == "sv":
            rows.append([_PJ_KEYS.index(key), m, 1] + [0] * (len(_PJ_ROW) - 3))
            continue
        mm, n, k, f32, lay = (int(v) for v in mod.lx_dims(got[0]))
        cfg = [int(v) for v in mod.lx_info(got[0], got[1])[:9]]
        assert mm == m and _pj_red_ok(cfg[2], cfg[3], f32), (
            f"Muse Spark Hopper projections: export {key} m{m}: {mm} / {cfg}"
        )
        rows.append([_PJ_KEYS.index(key), m, 0, lay, f32, n, k] + cfg)
    return torch.tensor(rows, dtype=torch.int64).reshape(-1, len(_PJ_ROW))


def _pj_broadcast(table, group, dev):
    import torch.distributed as dist

    src = dist.get_global_rank(group, 0)
    rows = torch.tensor([table.shape[0]], dtype=torch.int64, device=dev)
    dist.broadcast(rows, src, group=group)
    out = (
        table.to(dev)
        if table.shape[0] == int(rows.item())
        else torch.zeros(
            (int(rows.item()), len(_PJ_ROW)), dtype=torch.int64, device=dev
        )
    )
    dist.broadcast(out, src, group=group)
    return out.cpu()


def _pj_import(mod, table):
    sz = {}
    for row in table.tolist():
        key, m, is_sv = _PJ_KEYS[row[0]], row[1], row[2]
        if is_sv:
            sz[(key, m)] = ("sv",)
            continue
        lay, f32, n, k, cfg = row[3], row[4], row[5], row[6], row[7:16]
        assert _pj_red_ok(cfg[2], cfg[3], f32), (
            f"Muse Spark Hopper projections: {key} m{m}: reduction scheme {cfg[3]} at split-K {cfg[2]}"
        )
        p = mod.lx_from_cfg(m, n, k, f32, lay, cfg, 32 << 20)
        if p < 0:
            raise RuntimeError(
                f"Muse Spark Hopper projections: this rank cannot build the broadcast plan {key} m{m} {cfg}"
            )
        got = [int(v) for v in mod.lx_info(p, 0)[:9]]
        if any(c >= 0 and g != c for g, c in zip(got, cfg)):
            raise RuntimeError(
                f"Muse Spark Hopper projections: {key} m{m}: rebuilt configuration {got} != broadcast {cfg}"
            )
        sz[(key, m)] = (p, 0)
    return sz


def _pj_case(call, m, first, world, rank, dev, seed):
    lin = torch.nn.functional.linear
    if call == "router":
        ent = first["router"]
        nr = ent["nr"]
        hi, lo = ent["hl"][:nr], ent["hl"][nr:]
        x = _pj_inputs(m, 8192, dev, seed)
        xr = x[:256]
        rref = xr.double() @ (hi.double() + lo.double()).T
        w32 = ent["w32"].float()
        sfn = (
            (lambda: _pj_tf32_linear(x, w32))
            if m <= 8
            else (lambda: _pj_split2(x, hi, lo))
        )
        return (
            x,
            ent["hl"],
            lambda o: [o[:256, :nr] + o[:256, nr:]],
            [rref],
            [_pj_split2(xr, hi, lo)],
            sfn,
            True,
        )
    w = first[call].weight
    if call == "unpooler" and m <= 8:
        nl = w.shape[0] // world
        w = w[rank * nl : (rank + 1) * nl]
    x = _pj_inputs(m, w.shape[1], dev, seed)
    xr = x[:256]
    return (
        x,
        w,
        lambda o: [o[:256]],
        [xr.double() @ w.double().T],
        [lin(xr, w)],
        (lambda: lin(x, w)),
        False,
    )


def _pj_cell(mod, call, rep, first, world, rank, dev, flush):
    if call not in first:
        return None
    x, w, parts, refs, sparts, sfn, f32 = _pj_case(
        call, rep, first, world, rank, dev, 2900 + rep
    )
    return _pj_tune(
        mod, rep, {0: w, 1: w}, x, x, parts, refs, sparts, sfn, flush, f32=f32
    )


def _pj_bar(out_parts, refs, sparts):
    es = [hopper_proj_err(sp, r) for sp, r in zip(sparts, refs)]
    eo = [hopper_proj_err(o, r) for o, r in zip(out_parts, refs)]
    return all(
        a[0] <= 1.5 * b[0] + 1e-9 and a[1] <= 2.0 * b[1] + 1e-9 for a, b in zip(eo, es)
    )


def _pj_out(mod, plan, i, x, w, f32, ws):
    return _pj_run(mod, plan, i, x.contiguous(), w, f32, ws)


def _pj_sizes(mod, sv, plans, first, sizes, world, rank, dev, flush):
    out = {}
    ws = _pj_ws(dev, "tune")
    for m in sizes:
        rep = hopper_proj_rep(m)
        if rep is None:
            continue
        mine = {}
        for key in ("qkv_gate", "o", "pooler", "unpooler", "unpooler_s", "router"):
            res = plans.get((key, rep))
            if (
                res is None
                or res[0] == "stock"
                or (key == "unpooler_s") != (m <= 8 and key.startswith("unpooler"))
            ):
                continue
            call = "unpooler" if key == "unpooler_s" else key
            got = _pj_race(mod, res, call, m, first, world, rank, dev, flush, ws)
            if got is not None:
                out[(key, m)] = mine[key] = got
        if (
            sv is not None
            and rep in HOPPER_PROJ_SV_ROUTER
            and "router" in first
            and "sv" in first["router"]
            and m <= 8 * HOPPER_PROJ_SV_INST[1]
        ):
            x, w, parts, refs, sparts, sfn, f32 = _pj_case(
                "router", m, first, world, rank, dev, 4900 + m
            )
            ent = first["router"]
            cnt = torch.zeros(64, dtype=torch.int32, device=dev)
            wsv = torch.empty(1 << 20, dtype=torch.float32, device=dev)

            def svf(x=x):
                o = torch.empty(
                    (x.shape[0], ent["nr"]), dtype=torch.float32, device=dev
                )
                sv.sv_run(x, ent["sv"], wsv, cnt, o, o, 0, 0, 32)
                return o

            o = svf()
            if _pj_bar([o[:256]], refs, sparts):
                t = hopper_proj_time({"o": svf, "s": sfn}, 5, flush)
                if t["o"] <= t["s"] - HOPPER_PROJ_SIZE_MARGIN:
                    out[("sv", m)] = mine["router"] = ("sv",)
    return out


def _pj_race(mod, res, call, m, first, world, rank, dev, flush, ws):
    p = mod.lx_port(res[0], res[1], m, 32 << 20)
    if p < 0:
        return None
    x, w, parts, refs, sparts, sfn, f32 = _pj_case(
        call, m, first, world, rank, dev, 3900 + m
    )
    if not _pj_bar(parts(_pj_out(mod, p, 0, x, w, f32, ws)), refs, sparts):
        return None
    if call == "router":
        ofn = lambda: _pj_hl(mod, p, 0, x, w, ws, _PJ["mods"]["sv"])
    else:
        ofn = lambda: _pj_out(mod, p, 0, x, w, f32, ws)
    t = hopper_proj_time({"o": ofn, "s": sfn}, 5, flush)
    return (p, 0) if t["o"] <= t["s"] - HOPPER_PROJ_SIZE_MARGIN else None


def _pj_split_out(sv, y, ob, of, n_bf):
    nr = of.shape[1]
    assert y.shape[1] == n_bf + 2 * nr, (
        f"Muse Spark Hopper projections: split of width {y.shape[1]} into {n_bf} + 2 x {nr}"
    )
    if sv is not None:
        sv.sv_split(y, ob, of, n_bf, nr)
    else:
        if n_bf:
            ob.copy_(y[:, :n_bf])
        torch.add(y[:, n_bf : n_bf + nr], y[:, n_bf + nr :], out=of)


def _pj_hl(mod, plan, i, x, hl, ws, sv):
    y = _pj_out(mod, plan, i, x, hl, True, ws)
    of = torch.empty(
        (x.shape[0], hl.shape[0] // 2), dtype=torch.float32, device=x.device
    )
    _pj_split_out(sv, y, of, of, 0)
    return of


def _pj_parent_router(model, pooler_lin):
    for mod in model.modules():
        if getattr(mod, "pre_expert_proj", None) is pooler_lin:
            return getattr(mod, "gate", None)
    return None


def hopper_proj_gemm(x, weight, bias=None):
    if bias is not None or not _PJ["reg"]:
        return None
    ent = _PJ["reg"].get((weight.data_ptr(), tuple(weight.shape)))
    if ent is None or x.dtype != torch.bfloat16:
        return None
    x2 = x.reshape(-1, x.shape[-1])
    m = x2.shape[0]
    got = _PJ["sz"].get((ent["call"], m))
    if got is None:
        return None
    out = torch.empty((m, weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    _PJ["mods"]["lx"].lx_run(
        got[0], got[1], x2.contiguous(), ent["w"], out, _pj_ws(x.device, "main")
    )
    return out.view(*x.shape[:-1], weight.shape[0])


def hopper_proj_router(x, router_weight):
    r = _PJ["router"].get(id(router_weight))
    if r is None or x.dtype not in (torch.bfloat16, torch.float32):
        return None
    m = x.shape[0]
    dev = x.device
    if ("sv", m) in _PJ["sz"] and "sv" in r:
        xb = x.to(torch.bfloat16) if x.dtype == torch.float32 else x.contiguous()
        ws = _PJ["ws"].setdefault(
            (str(dev), "svw"), torch.empty(1 << 20, dtype=torch.float32, device=dev)
        )
        cnt = _PJ["ws"].setdefault(
            (str(dev), "svc"), torch.zeros(64, dtype=torch.int32, device=dev)
        )
        out = torch.empty((m, r["nr"]), dtype=torch.float32, device=dev)
        _PJ["mods"]["sv"].sv_run(xb, r["sv"], ws, cnt, out, out, 0, 0, 32)
        return out
    got = _PJ["sz"].get(("router", m))
    if got is None:
        return None
    xb = x.to(torch.bfloat16) if x.dtype == torch.float32 else x
    return _pj_hl(
        _PJ["mods"]["lx"],
        got[0],
        got[1],
        xb,
        r["hl"],
        _pj_ws(dev, "side"),
        _PJ["mods"]["sv"],
    )
