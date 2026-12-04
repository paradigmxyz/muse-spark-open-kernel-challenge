"""Startup probe: wgmma NVFP4 expert kernel against the Marlin path, on synthetic weights.

Runs as its own process before the server loads anything, prints one line per
measurement with the prefix ``[okc-probe]`` and never affects serving.
"""

import math
import os
import shutil
import sys
import tempfile
import threading
import time
import traceback
import types

T0 = time.time()
BUDGET_S = 300.0
STEP_LIMIT_S = {"build": 200.0, "case": 120.0}
# Sizes the kernel was written for come first, so a failure at a small one costs nothing.
TOKENS = (753, 3012, 16384, 288, 144, 36, 9, 1)
STEP = {"name": "build", "start": time.time()}
# Local-route counts per expert at 16,384 tokens on the busiest EP rank.
SKEW_16K = (12547, 11910, 2820, 2392, 270, 242, 97, 60, 34, 16, 14, 2, 1, 1, 1)
NUM_EXPERTS = 256
LOCAL = 32
TOP_K = 8
D = 4096


def log(*parts):
    print("[okc-probe]", f"t={time.time() - T0:6.1f}s", *parts, flush=True)


def over_budget():
    return time.time() - T0 > BUDGET_S


def start_step(kind, name):
    STEP.update(kind=kind, name=name, start=time.time())


def watchdog():
    """A hung kernel can't be interrupted from Python: report it and end the process."""
    while True:
        time.sleep(1.0)
        if time.time() - STEP["start"] > STEP_LIMIT_S[STEP.get("kind", "build")]:
            log("WATCHDOG: step", STEP["name"], "exceeded its limit; exiting")
            sys.stdout.flush()
            os._exit(3)


def log_env(torch):
    for tool in ("nvcc", "g++", "c++", "ninja"):
        log("tool", tool, shutil.which(tool))
    for key in ("CUDA_HOME", "CUDA_PATH", "TORCH_EXTENSIONS_DIR", "HOME", "TMPDIR", "CUDA_VISIBLE_DEVICES"):
        log("env", key, os.environ.get(key))
    for path in (os.path.expanduser("~"), tempfile.gettempdir(), "/dev/shm"):
        log("writable", path, os.access(path, os.W_OK))
    log("torch", torch.__version__, "cuda", torch.version.cuda, "devices", torch.cuda.device_count())
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info(0)
    log("gpu0", props.name, torch.cuda.get_device_capability(0), "sms", props.multi_processor_count,
        f"free {free / 2**30:.1f} of {total / 2**30:.1f} GiB")


def random_nvfp4(torch, rows, k, gen, dev):
    packed = torch.randint(0, 256, (LOCAL, rows, k // 2), dtype=torch.uint8, generator=gen, device=dev)
    z = torch.randn((LOCAL, rows, k // 16), generator=gen, device=dev)
    sf = torch.exp2(7.0 + 0.4 * z).clamp(8.0, 448.0).to(torch.float8_e4m3fn)
    mean_sq = 4.0**7.0 * math.exp(2 * (math.log(2) * 0.4) ** 2)
    gs = torch.full((LOCAL,), 1.0 / (8.6 * mean_sq * k) ** 0.5, dtype=torch.float32, device=dev)
    gs = gs * (1.0 + 0.25 * torch.arange(LOCAL, device=dev) / LOCAL)
    return packed, sf, gs.contiguous()


def dequantize(torch, packed, sf, gs):
    grid = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0), dtype=torch.float32, device=packed.device)
    codes = torch.stack((packed & 0x0F, (packed >> 4) & 0x0F), dim=-1).flatten(-2)
    mag = grid[(codes & 0x7).long()]
    vals = torch.where((codes & 0x8) != 0, -mag, mag)
    blocks = vals.view(*vals.shape[:-1], vals.shape[-1] // 16, 16)
    return (blocks * (sf.float() * gs).unsqueeze(-1)).view_as(vals)


def route_counts(tokens, profile):
    """Per-expert local route counts: every count <= tokens, and the total fits the token slots."""
    if profile == "flat":
        per_expert = max(1, min(tokens, round(tokens * TOP_K / NUM_EXPERTS)))
        return [per_expert] * min(LOCAL, tokens * TOP_K // per_expert)
    counts = []
    for c in SKEW_16K:
        n = min(tokens, max(1, round(c * tokens / 16384)))
        if counts and sum(counts) + n > 2 * tokens:
            break
        counts.append(n)
    return counts


def build_routes(torch, K, tokens, counts, gen, dev):
    """Local ids, positions and counts for our kernel; global ids and weights for both paths."""
    lid, pos, cnt = K._routes_from_counts(tokens, counts, dev)
    slot = torch.arange(TOP_K, device=dev, dtype=torch.int32).view(1, TOP_K)
    tok = torch.arange(tokens, device=dev, dtype=torch.int32).view(tokens, 1)
    filler = LOCAL + slot * 28 + tok % 28  # distinct non-local experts per slot
    ids = torch.where(lid >= 0, lid, filler).to(torch.int32).contiguous()
    w = torch.rand((tokens, TOP_K), generator=gen, device=dev) + 0.05
    w = (w / w.sum(-1, keepdim=True)).float().contiguous()
    return lid.contiguous(), pos.contiguous(), cnt, ids, w


def time_eager(torch, fn, reps=7):
    fn()
    fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1e6)
    ts.sort()
    return ts[len(ts) // 2]


def time_graph(K, fn):
    try:
        return K._time(fn, reps=7)
    except Exception as exc:  # noqa: BLE001
        log("graph timing failed:", repr(exc)[:300])
        return float("nan")


def build_ours(torch, weights, dev):
    """The serving path's own state for one synthetic layer, through the same functions the server calls."""
    from sglang.srt.layers.muse_spark import muse_spark_wgmma_moe as W

    t = time.time()
    kernel, _ = W.load_kernel()
    log(f"extension built and loaded in {time.time() - t:.1f}s in {W.extension_dir()}")
    param = lambda x: torch.nn.Parameter(x, requires_grad=False)  # noqa: E731
    expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device=dev)
    expert_map[:LOCAL] = torch.arange(LOCAL, dtype=torch.int32, device=dev)
    layer = types.SimpleNamespace(
        w13_weight=param(weights["w13"]), w2_weight=param(weights["w2"]),
        w13_weight_scale=param(weights["w13_sf"]), w2_weight_scale=param(weights["w2_sf"]),
        w13_weight_scale_2=param(torch.stack((weights["w13_gs"], 2.0 * weights["w13_gs"]), dim=1)),
        w2_weight_scale_2=param(weights["w2_gs"]),
        top_k=TOP_K, moe_runner_config=types.SimpleNamespace(is_gated=True), params_dtype=torch.bfloat16,
        _expert_map=expert_map, global_num_experts=NUM_EXPERTS,
    )
    log("shape check:", W._shape_supported(layer))
    t = time.time()
    st = W._pack(kernel, layer)
    st["emap"] = W._expert_map(layer, dev)
    torch.cuda.synchronize()
    log(f"repack of one layer's 32 experts took {time.time() - t:.1f}s")
    # 1 + w must equal the BF16 weights the Marlin side multiplies by.
    st["g_pre_expert_norm"] = (weights["pre_eff"].float() - 1.0).to(torch.bfloat16)
    st["g_post_expert_norm"] = (weights["post_eff"].float() - 1.0).to(torch.bfloat16)
    return W, st


def ours_forward(W, st, x, ids, w):
    return W.run(st, x, w, ids)


def build_marlin(torch, weights, dev):
    from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin

    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=D,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    t = time.time()
    prepare_moe_nvfp4_layer_for_marlin(layer)
    torch.cuda.synchronize()
    log(f"marlin preparation of one layer took {time.time() - t:.1f}s")
    expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device=dev)
    expert_map[:LOCAL] = torch.arange(LOCAL, dtype=torch.int32, device=dev)
    layer._expert_map = expert_map
    layer.num_local_experts = LOCAL
    layer.global_num_experts = NUM_EXPERTS
    return layer


def marlin_forward(torch, layer, weights, x, ids, w):
    """Stock path: pre-expert norm, MuseSpark1xFp4Experts._marlin_expert_outputs, post-norm weighted sum."""
    from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

    h = torch.nn.functional.rms_norm(x, (D,), weight=weights["pre_eff"], eps=1e-5)
    y, local_ids = MuseSpark1xFp4Experts._marlin_expert_outputs(layer, h, w, ids)
    return fused_post_expert_norm_weighted_sum(y, w, norm_weight=weights["post_eff"], eps=1e-8, weight_first=True,
                                               slot_expert_ids=local_ids)


def reference(torch, weights, x, lid, w):
    """FP32 math on BF16-rounded activations, the same rounding points as both kernels."""
    xf = x.float()
    h = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + 1e-5) * (1.0 + weights["pre_expert_norm"].float()))
    h = h.to(torch.bfloat16).float()
    out = torch.zeros((x.shape[0], D), dtype=torch.float32, device=x.device)
    post = 1.0 + weights["post_expert_norm"].float()
    for e in range(LOCAL):
        tok, slot = (lid == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        w13 = dequantize(torch, weights["w13"][e], weights["w13_sf"][e], weights["w13_gs"][e])
        w2 = dequantize(torch, weights["w2"][e], weights["w2_sf"][e], weights["w2_gs"][e])
        hh = h[tok] @ w13.T
        inter = (torch.nn.functional.silu(hh[:, :D]) * hh[:, D:]).to(torch.bfloat16).float()
        y = (inter @ w2.T) * post
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, y * w[tok, slot].unsqueeze(-1))
        del w13, w2
    return out


def rel(torch, a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-30))


def run():
    import torch

    log("python", sys.version.split()[0], "pid", os.getpid())
    log_env(torch)
    dev = torch.device("cuda:0")
    gen = torch.Generator(device=dev).manual_seed(1234)
    weights = {}
    weights["w13"], weights["w13_sf"], weights["w13_gs"] = random_nvfp4(torch, 2 * D, D, gen, dev)
    weights["w2"], weights["w2_sf"], weights["w2_gs"] = random_nvfp4(torch, D, D, gen, dev)
    for name in ("pre_expert_norm", "post_expert_norm"):
        weights[name] = (0.1 * torch.randn((D,), generator=gen, device=dev)).to(torch.bfloat16)
    weights["pre_eff"] = (1.0 + weights["pre_expert_norm"].float()).to(torch.bfloat16)
    weights["post_eff"] = (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16)

    K = W = st = layer = None
    threading.Thread(target=watchdog, daemon=True).start()
    start_step("build", "extension build and weight repack")
    try:
        from sglang.srt.layers.muse_spark import okc_prefill_kernel as K

        W, st = build_ours(torch, weights, dev)
    except Exception:  # noqa: BLE001
        log("OURS build failed\n" + traceback.format_exc()[-3000:])
        st = None
    start_step("build", "marlin preparation")
    try:
        layer = build_marlin(torch, weights, dev)
    except Exception:  # noqa: BLE001
        log("MARLIN build failed\n" + traceback.format_exc()[-3000:])
    if K is None:
        return

    for tokens in TOKENS:
        for profile in ("skew", "flat"):
            if over_budget():
                log("budget reached; stopping")
                return
            counts = route_counts(tokens, profile)
            start_step("case", f"T={tokens} {profile}")
            try:
                probe_case(torch, K, W, st, layer, weights, tokens, profile, counts, gen, dev)
            except Exception:  # noqa: BLE001
                log(f"case T={tokens} {profile} failed\n" + traceback.format_exc()[-2000:])
    log("done")


def probe_case(torch, K, W, st, layer, weights, tokens, profile, counts, gen, dev):
    lid, pos, cnt, ids, w = build_routes(torch, K, tokens, counts, gen, dev)
    x = torch.randn((tokens, D), generator=gen, device=dev).to(torch.bfloat16)
    tag = f"T={tokens} {profile} routes={sum(counts)} experts={len(counts)}"
    ours = stock = None
    if st is not None:
        try:
            ours = ours_forward(W, st, x, ids, w)
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            log(tag, "OURS forward failed\n" + traceback.format_exc()[-2000:])
    if layer is not None:
        try:
            stock = marlin_forward(torch, layer, weights, x, ids, w)
            torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            log(tag, "MARLIN forward failed\n" + traceback.format_exc()[-2000:])
    errs = []
    if tokens <= 3012:
        ref = reference(torch, weights, x, lid, w)
        if ours is not None:
            errs.append(f"ours_vs_ref={rel(torch, ours, ref):.5f}")
        if stock is not None:
            errs.append(f"marlin_vs_ref={rel(torch, stock, ref):.5f}")
        del ref
    if ours is not None and stock is not None:
        errs.append(f"ours_vs_marlin={rel(torch, ours, stock):.5f}")
    for name, out in (("ours", ours), ("marlin", stock)):
        if out is not None:
            errs.append(f"{name}_finite={bool(torch.isfinite(out.float()).all())}")
    times = []
    if ours is not None:
        fn = lambda: ours_forward(W, st, x, ids, w)  # noqa: E731
        times.append(f"ours eager {time_eager(torch, fn):.0f}us graph {time_graph(K, fn):.0f}us")
    if stock is not None:
        fn = lambda: marlin_forward(torch, layer, weights, x, ids, w)  # noqa: E731
        times.append(f"marlin eager {time_eager(torch, fn):.0f}us graph {time_graph(K, fn):.0f}us")
    log(tag, "|", " ".join(errs), "|", " | ".join(times))
    del ours, stock
    torch.cuda.empty_cache()


def main():
    try:
        run()
    except BaseException:  # noqa: BLE001
        log("probe aborted\n" + traceback.format_exc()[-4000:])
    sys.stdout.flush()


if __name__ == "__main__":
    main()
