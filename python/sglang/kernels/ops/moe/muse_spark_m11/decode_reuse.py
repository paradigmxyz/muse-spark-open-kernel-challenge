# SPDX-License-Identifier: Apache-2.0
"""Resource- and speed-qualified tile adjacency on the existing expert layout."""
import statistics

import torch

from . import m11_moe as mm

_STATE = {}


def _ms(fn):
    fn()
    samples = []
    for _ in range(5):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b))
    return statistics.median(samples)


def prepare(state):
    from sglang.srt.utils.muse_stack import allowed
    if not allowed("dec"):
        return
    key = str(state["l13"].device), state.get("s8", False)
    if key in _STATE:
        return
    rec = _STATE[key] = {"notes": [], "ms": "unavailable", "mods": {}}
    try:
        from sglang.kernels.ops import muse_spark_nvrtc as nv
        from .large_moe import _agrees

        cfgs = [c for c in mm.serving_cfgs(not key[1]) if c[1] >= 8]
        head = "#define MOE_DEC_W1R 1\n" + ("#define MOE_S8\n" if key[1] else "") + mm.CUDA_SRC
        src = head + "".join("INST(%s)\n" % ",".join(map(str, c)) for c in cfgs)
        mod = mm._Cuda(src)
        props = nv.report(src, b"moe.cu", mod.opts)
        bad = set()
        for c in cfgs:
            _, r, l, n = nv.measure(mod.module, mm.kernel_name(c), 384, mm._smem_bytes(c[0], c[1], c[3], c[4], not key[1]))
            rec["notes"].append(f"{c[4]}:" + nv.text("n", r, l, props.get(mm.kernel_name(c))) + f"/{n}cta")
            if l or n < 1:
                bad.add(c)
        if bad:
            bad, notes = mm._refit(mod, head, bad, key[1])
            rec["notes"].extend(notes)
        for c in cfgs:
            try:
                mod.check_resources(mm.kernel_name(c), 384, mm._smem_bytes(c[0], c[1], c[3], c[4], not key[1]))
            except RuntimeError as e:
                bad.add(c)
                rec["notes"].append(f"{c[4]}:strict0 {str(e)[:70]}")
        g = torch.Generator(device=state["l13"].device).manual_seed(661)
        times = []
        for m in (8, 128, 256, 512):
            c = mm.kernel_cfg(m, not key[1])
            probe = dict(state, decode_module=None)
            x = torch.randn((m, 4096), dtype=torch.bfloat16, device=state["l13"].device, generator=g)
            tw = torch.rand((m, 8), dtype=torch.float32, device=x.device, generator=g) / 8
            supported = c in cfgs and c not in bad and m not in mm._SPLIT.get("s8" if key[1] else "m", {})
            good = supported
            for count in (state["count"] * 8, state["count"], min(3, state["count"])):
                ids = ((torch.arange(m * 8, device=x.device).view(m, 8) * 17 + 3) % count + state["start"]).int()
                ids[0].fill_(-1)
                ref = mm.kernel_fn(x, ids, tw, probe).clone()
                a = _ms(lambda: mm.kernel_fn(x, ids, tw, probe))
                b = float("nan")
                if supported:
                    probe["decode_module"] = mod
                    actual = mm.kernel_fn(x, ids, tw, probe)
                    agrees = _agrees(actual, ref)
                    if agrees:
                        b = _ms(lambda: mm.kernel_fn(x, ids, tw, probe))
                    good = good and agrees and b <= a / 1.02
                    probe["decode_module"] = None
                if count == state["count"]:
                    times.append(f"{m}:{a:.3f}" + (f">{b:.3f}" if m != 8 else ""))
            if good:
                rec["mods"][c] = mod
                mm._DECODE_MODS[(*key, c)] = mod
        rec["ms"] = ",".join(times)
    except Exception as e:
        rec["notes"].append(type(e).__name__)


def status_text():
    return ";".join(f"w1r={'on' if s['mods'] else 'off'} ms={s['ms']} res={','.join(s['notes'])[:600]}" for s in _STATE.values())
