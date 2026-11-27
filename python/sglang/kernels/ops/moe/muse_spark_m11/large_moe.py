# SPDX-License-Identifier: Apache-2.0
"""Qualified full-chunk MoE on the existing M11 layout, with bounded expert waves."""
import ctypes
import math
import os
import statistics

import torch

from . import m11_moe as mm
from ._src_mt import source

MIN_T = 2048
CHUNK = 16896  
_STATE = {}


class Params(ctypes.Structure):
    _fields_ = [(k, ctypes.c_void_p) for k in (
        "x", "ids", "tw", "w13", "w2", "gs13", "gs2", "nw", "buf", "inter", "out", "acc",
        "counts", "bucket", "slot", "route_wave", "waves", "bar", "tiles"
    )] + [(k, ctypes.c_int) for k in ("M", "count", "start", "pmax", "cap")]


def smem(tile, stages):
    return max(stages * (32768 + tile * 256), tile * 132 * 4) + stages * 16 + 1024


def workspace_bytes(tokens, count=32):
    """No route-count assumption: even duplicate top-k IDs fit bounded waves."""
    n = min(tokens, CHUNK)
    cap = (n + 255) // 256 * 256
    routes = 8 * n
    tiles = count + (routes + 7) // 8
    return 4 * cap * 4096 + 4 * n * 4096 + 4 * (count * routes + 2 * routes + count + count + 12) + 16 * tiles


def _key(state):
    return str(state["l13"].device), bool(state.get("s8", False))


def _reference(x, ids, weights, state):
    out = x.new_empty(x.shape)
    for first in range(0, len(x), mm.MAX_M):
        end = min(first + mm.MAX_M, len(x))
        mm.kernel_fn(x[first:end], ids[first:end], weights[first:end], state, out=out[first:end])
    return out


def _run(x, ids, weights, state, candidate):
    out = torch.zeros_like(x)
    mod = candidate["mod"]
    for first in range(0, len(x), CHUNK):
        end = min(first + CHUNK, len(x))
        n = end - first
        if n < MIN_T:
            out[first:end].copy_(_reference(x[first:end], ids[first:end], weights[first:end], state))
            continue
        pmax, cap = n * 8, (n + 255) // 256 * 256
        buf = x.new_empty((cap, 4096))
        inter = torch.empty_like(buf)
        acc = torch.zeros((n, 4096), dtype=torch.float32, device=x.device)
        counts = torch.zeros(state["count"], dtype=torch.int32, device=x.device)
        bucket = torch.empty((state["count"], pmax), dtype=torch.int32, device=x.device)
        slot = torch.empty(pmax, dtype=torch.int32, device=x.device)
        route_wave = torch.empty_like(slot)
        waves = torch.empty(state["count"] + 11, dtype=torch.int32, device=x.device)
        bar = torch.zeros(2, dtype=torch.int32, device=x.device)
        
        tiles = torch.empty((state["count"] + (pmax + 7) // 8, 4), dtype=torch.int32, device=x.device)
        params = Params(
            x[first:end].data_ptr(), ids[first:end].data_ptr(), weights[first:end].data_ptr(),
            state["l13"].data_ptr(), state["l2"].data_ptr(), state["gs13"].data_ptr(), state["gs2"].data_ptr(),
            state["nw1"].data_ptr(), buf.data_ptr(), inter.data_ptr(), out[first:end].data_ptr(), acc.data_ptr(),
            counts.data_ptr(), bucket.data_ptr(), slot.data_ptr(), route_wave.data_ptr(), waves.data_ptr(),
            bar.data_ptr(), tiles.data_ptr(), n, state["count"], state["start"], pmax, cap,
        )
        mod.launch("m16_bucket", (pmax + 255) // 256, 256, 0, params)
        mod.launch("m16_plan", 1, 32, 0, params)
        
        from sglang.srt.layers.muse_spark.muse_spark_prefill_comm import reserve_sms
        grid = max(1, state["sms"] - reserve_sms())
        mod.launch("m16_main", grid, 384, smem(candidate["tile"], candidate["stages"]), params)
        del params, buf, inter, acc, counts, bucket, slot, route_wave, waves, bar, tiles
    return out


def _candidates(state, record):
    from sglang.kernels.ops import muse_spark_nvrtc as nv

    candidates = []
    for tile, stages in ((256, 2), (128, 2), (256, 1), (128, 1)):
        tag = f"n{tile}s{stages}"
        src = ("#define MOE_S8\n" if state.get("s8") else "") + mm.CUDA_SRC + source(tile, stages)
        try:
            mod = mm._Cuda(src)
            mod.m16_owners = []
            properties = nv.report(src, b"moe16k.cu", mod.opts)
            ok = True
            for name, block, shared in (("m16_bucket", 256, 0), ("m16_plan", 32, 0),
                                        ("m16_main", 384, smem(tile, stages))):
                owner = mod.module
                function, regs, local, ctas = nv.measure(owner, name, block, shared)
                text = nv.text("n", regs, local, properties.get(name))
                if name not in properties:
                    text += "(sf?)"
                if local or ctas < 1:
                    try:
                        owner, notes = nv.ladder(src, b"moe16k.cu", mod.opts, name, block, shared, 0, owner)
                        function, regs, local, ctas = nv.measure(owner, name, block, shared)
                        text = "/".join(v if "(sf" in v else v + "(sf?)" for v in notes)
                    except Exception as exc:
                        text += "/" + str(exc).replace("\n", " ")[:100]
                        ok = False
                ok = ok and local == 0 and ctas >= 1
                mod.funcs[name] = function
                mod.m16_owners.append(owner)
                record["notes"].append(f"{tag}.{name[4:]}:{text},cta{ctas}")
            if ok:
                candidates.append(dict(mod=mod, tile=tile, stages=stages, tag=tag))
        except Exception as exc:
            record["notes"].append(f"{tag}:build({type(exc).__name__}:{str(exc).replace(chr(10), ' ')[:90]})")
    return candidates


def _agrees(out, reference):
    """Original M11 relative-error class; chunked to bound diagnostic FP32 memory."""
    norms = torch.cat([reference[i:i+512].float().norm(dim=1) for i in range(0, len(reference), 512)])
    floor = (norms.mean() * 0.1).clamp(min=1e-12)
    diff2, norm2, worst = 0.0, 0.0, 0.0
    for i in range(0, len(reference), 512):
        a, b = out[i:i+512].float(), reference[i:i+512].float()
        if not bool(torch.isfinite(a).all()) or not bool(torch.isfinite(b).all()):
            return False
        diff = (a - b).norm(dim=1)
        norm = norms[i:i+512]
        diff2 += float(diff.square().sum())
        norm2 += float(norm.square().sum())
        worst = max(worst, float((diff / norm.clamp(min=floor)).max()))
    return math.sqrt(diff2 / max(norm2, 1e-24)) <= 0.015 and worst <= 0.075


def _capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def _time(graph):
    values = []
    for _ in range(3):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        begin.record()
        graph.replay()
        end.record()
        end.synchronize()
        values.append(begin.elapsed_time(end))
    return statistics.median(values)


def _qualify(state, candidate, record):
    dev = state["l13"].device
    generator = torch.Generator(device=dev).manual_seed(7141)
    
    probe = dict(state, nw1=torch.linspace(0.75, 1.25, 4096, dtype=torch.float32, device=dev))
    timings = record["timings"] = {}
    reason = "resources" if candidate is None else ""
    for shape, skew in ((2048, False), (2049, True), (4097, False), (16384, False)):
        if skew and reason:
            continue
        x = torch.randn((shape, 4096), dtype=torch.bfloat16, device=dev, generator=generator)
        route = torch.arange(shape * 8, device=dev).view(shape, 8)
        ids = (route * 17 + 13) % (min(state["count"], 8) if skew else state["count"] * 8)
        ids = (ids + state["start"]).to(torch.int32)
        ids[0].fill_(-1)
        ids[-1].fill_(state["start"] + state["count"] + 1)
        weights = torch.rand((shape, 8), dtype=torch.float32, device=dev, generator=generator) * 0.125
        weights[1].zero_()
        reference, expected = _capture(lambda: _reference(x, ids, weights, probe))
        if not skew:
            timings[shape] = (_time(reference), float("nan"))
        
        expected = expected.clone()
        torch.cuda.synchronize()
        del reference
        torch.cuda.empty_cache()
        native = actual = None
        if not reason:
            try:
                native, actual = _capture(lambda: _run(x, ids, weights, probe, candidate))
                if not _agrees(actual, expected):
                    reason = "numerics"
                elif not skew:
                    timings[shape] = (timings[shape][0], _time(native))
            except Exception as exc:
                reason = f"{type(exc).__name__}:{str(exc).replace(chr(10), chr(32))[:80]}"
        del native, actual, expected, x, ids, weights, route
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    if not reason and any(not math.isfinite(a) or a <= 0 or not math.isfinite(b) or b <= 0 or b > a / 1.05 for a, b in timings.values()):
        reason = "speed"
    return not reason, reason, timings


def prepare(state):
    key = _key(state)
    if key in _STATE:
        return
    record = _STATE[key] = {"on": False, "reason": "unqualified", "notes": [], "calls": 0}
    if os.environ.get("SGLANG_MUSE_SPARK_MOE16K", os.environ.get("SGLANG_MUSE_SPARK_MT", "1")).lower() in ("0", "false", "off", "no"):
        record["reason"] = "environment"
        return
    try:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare during capture")
        if torch.cuda.mem_get_info(state["l13"].device)[0] < 2 * 10**9:
            raise RuntimeError("qualification needs 2GB free")
        candidates = _candidates(state, record)
        
        for candidate in candidates or [None]:
            ok, reason, timings = _qualify(state, candidate, record)
            record["timings"] = timings
            record["notes"].append(f"{candidate['tag'] if candidate else 'ref'}:{reason or 'pass'}")
            record["reason"] = reason
            if ok:
                record.update(on=True, candidate=candidate)
                break
    except Exception as exc:
        record["reason"] = f"{type(exc).__name__}:{str(exc).replace(chr(10), chr(32))[:80]}"


def run(x, ids, weights, state):
    record = _STATE.get(_key(state), {})
    if len(x) < MIN_T or not record.get("on"):
        return None
    try:
        result = _run(x, ids, weights, state, record["candidate"])
    except Exception as exc:
        record.update(on=False, reason=f"runtime:{str(exc).replace(chr(10), ' ')[:60]}")
        return None
    record["calls"] += 1
    return result


def status_text():
    if not _STATE:
        return "off(no layer offered)"
    parts, active = [], []
    calls = 0
    for (_, s8), record in sorted(_STATE.items()):
        tag = "s8" if s8 else "s6"
        timings = record.get("timings", {})
        if record["on"]:
            active.append((tag, record))
            calls += record["calls"]
        probes = "/".join(f"{n}:{a:.3f}>{b:.3f}" for n, (a, b) in timings.items())
        parts.append(f"{tag}:{record['reason'] or 'pass'} probe={probes};" + ";".join(record["notes"]))
    if active:
        pair = active[0][1].get("timings", {}).get(16384, (float("nan"), float("nan")))
        variants = "/".join(f"{tag}.{record['candidate']['tag']}" for tag, record in active)
        head = f"on(ms={pair[0]:.3f}>{pair[1]:.3f},calls={calls},variant={variants};"
    else:
        head = "off(" + "/".join(r["reason"] for r in _STATE.values()) + ";"
    return head + " ".join(parts) + ")"
