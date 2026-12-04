"""Large-T (prefill) path for the Muse Spark NVFP4 routed experts on SM90: vjeux's fused persistent prefill MoE kernel
(patch 07; team AkshitPareek, Open Kernel Challenge 2026).

Third-party code, used under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0): the expert kernels in
``jit/csrc/muse_spark_okc/moe_vj.cu`` are vjeux's prefill-layer MoE (https://github.com/vjeux/okc-2026,
muse_prefill_layer.py v116s, Copyright (c) vjeux); see that file for our changes. The repack and the glue are ours.

One call computes, for T tokens (from ``vj_min_tokens()`` up), ``sum_k w_k * post_norm(expert_k(x))`` over the routes
that land on this rank's 32 experts:

  route    deterministic row position of every local route inside its expert (token order), per-expert counts
  weights  07c ("l02" build, -DOKC7_L02=1): the kernel reads moe_fused's one lossless NVFP4 copy (WGS stages, KPERM K
           order, DQ8 bits) directly; the gather writes x in the same KPERM K order. Fallback ("rp" build = patch 07):
           repack the touched experts to vjeux's layout (128-row x 64-K blocks, DQ7 bits) into a reused 864 MiB buffer
  gather   x rows into 256/224/.../32-row tiles per expert (x is already pre-expert-normed) + the tile plan
  fused    one persistent launch: GEMM1 (NVFP4 dequantized in registers as the wgmma A operand, BF16 activations,
           FP32 accumulation), SwiGLU in FP32 with the GEMM1 global scale -> BF16, GEMM2 -> BF16 rows
  combine  sum_k w_k * post_norm(y_k) (weight-first RMSNorm with eff = 1 + moe_fused's okc_norm_weight, eps 1e-8)

Precision is Marlin's class (W4A16, BF16 activations / intermediate / expert outputs, FP32 accumulation). Global scales
are moe_fused's okc_gs13 / okc_gs2 (the up/gate ratio sits in GEMM2's), as in its own kernel. Shapes depend only on T
and nothing syncs with the host, so the path captures into the breakable prefill CUDA graphs. A load-time self-test
(bitwise repack, reference, determinism, all-remote zeros, graph capture) gates it; on any failure the path stays off
and patch 05 / 06 serve every T as before.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import os
import threading
from typing import Dict, Optional

import torch

logger = logging.getLogger(__name__)

VJ_HIDDEN = 4096
VJ_LOCAL = 32
VJ_TOPK = 8
# Weight blocks of vjeux's layout: [32 experts][N/128 n-tiles][64 k-stages][4096 code bytes | 512 scale bytes].
VJ_BLK = 4608
VJ_W13_BYTES = VJ_LOCAL * 64 * 64 * VJ_BLK
VJ_W2_BYTES = VJ_LOCAL * 32 * 64 * VJ_BLK
# The persistent kernel's dynamic shared memory (vjeux: 227 KB on SM90) and his tile-order / remainder-tile choices.
VJ_SMEM = 227 * 1024
VJ_ORDER = 1  # biggest tiles first
VJ_FINE_MIN_T = 2048  # remainder tiles rounded to 32 rows from this many tokens (plan and kernel agree)
# Default threshold (tokens per MoE call); SGLANG_MUSE_SPARK_OKC_VJ_MOE_MIN_TOKENS overrides it (A/B only).
# Measured vs 06's wide loop: 07 (repack) won from ~3K tokens on skewed routing and from ~6K on uniform (check
# cd3f36c9); 07c's direct read wins from 3012 under both (check 6db3a138; at 2048 the routings disagree by -17 / +16%).
VJ_MIN_TOKENS_DEFAULT = 3012
_VJ_FLAGS = ("-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math")
# 07c: "l02" reads moe_fused's copy directly; "rp" (OKC7_L02=0: patch 07's kernel, same SASS) repacks first.
_VJ_BUILDS = {"l02": ("-DOKC7_L02=1",), "rp": ()}
_VJ_CPP_DECL = r"""
#include <torch/extension.h>
void vj_init(int64_t smem);
void vj_route(torch::Tensor ids, torch::Tensor ls, torch::Tensor lid, torch::Tensor pos, torch::Tensor zb);
void vj_repack(torch::Tensor w13, torch::Tensor w2, torch::Tensor inv13, torch::Tensor cnt, torch::Tensor w13r,
               torch::Tensor w2r);
void vj_gather_plan(torch::Tensor x, torch::Tensor lid, torch::Tensor pos, torch::Tensor counts, torch::Tensor xt,
                    torch::Tensor rrow, torch::Tensor offsets, torch::Tensor tiles, torch::Tensor ntiles,
                    torch::Tensor rows, int64_t order);
void vj_fused(torch::Tensor w13r, torch::Tensor w2r, torch::Tensor xt, torch::Tensor inter, torch::Tensor y,
              torch::Tensor tiles, torch::Tensor ntiles, torch::Tensor gs13, torch::Tensor gs2, int64_t nctas,
              int64_t smem, torch::Tensor zb, int64_t flags, torch::Tensor rrow, torch::Tensor lid);
void vj_combine(torch::Tensor y, torch::Tensor rrow, torch::Tensor lid, torch::Tensor topw, torch::Tensor pw,
                torch::Tensor out);
"""
_VJ_FUNCS = ["vj_init", "vj_route", "vj_repack", "vj_gather_plan", "vj_fused", "vj_combine"]
_VJ_SELF_TEST_TOKENS = 1024
_VJ_SELF_TEST_REL_TOL = 2e-2

_vj_lock = threading.Lock()
_vj_build: Dict[str, concurrent.futures.Future] = {}
_vj_dev: Dict[torch.device, Dict[str, torch.Tensor]] = {}
# ok: None until the first layer's self-test, then True (path on) or False (off: 05 / 06 serve every T).
_vj_state = {"ok": None, "min_tokens": None, "alias_y": True, "layout": None}


def _vj_env(name: str, default):
    try:
        from sglang.srt.environ import envs

        return getattr(envs, name).get()
    except Exception:  # noqa: BLE001 - outside SGLang (unit tests, harness)
        v = os.environ.get(name)
        if v is None:
            return default
        return v not in ("0", "false", "False") if isinstance(default, bool) else int(v)


def vj_enabled() -> bool:
    return bool(_vj_env("SGLANG_ENABLE_MUSE_SPARK_OKC_VJ_MOE", True))


def vj_min_tokens() -> int:
    if _vj_state["min_tokens"] is None:
        _vj_state["min_tokens"] = max(1, int(_vj_env("SGLANG_MUSE_SPARK_OKC_VJ_MOE_MIN_TOKENS", VJ_MIN_TOKENS_DEFAULT)))
    return _vj_state["min_tokens"]


def vj_active(num_tokens: int) -> bool:
    """Whether a call of num_tokens tokens takes this path (depends only on T and load-time state)."""
    return _vj_state["ok"] is True and num_tokens >= vj_min_tokens()


# ----------------------------------------------------------------------------- build


def _vj_source() -> str:
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    return (KERNEL_PATH / "csrc" / "muse_spark_okc" / "moe_vj.cu").read_text()


def _vj_build_dir(name: str) -> Optional[str]:
    from sglang.kernels.jit.utils.compile.cache import cache_root

    d = cache_root() / "muse_spark_okc" / name
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def _vj_do_build(variant: str):
    from torch.utils.cpp_extension import load_inline

    src = _vj_source()
    flags = [*_VJ_FLAGS, *_VJ_BUILDS[variant]]
    tag = hashlib.sha256("\n".join([src, _VJ_CPP_DECL, *flags]).encode()).hexdigest()[:12]
    name = f"muse_okc_moe_vj_{variant}_{tag}"
    ext = load_inline(
        name=name,
        cpp_sources=_VJ_CPP_DECL,
        cuda_sources=src,
        functions=_VJ_FUNCS,
        extra_cuda_cflags=flags,
        build_directory=_vj_build_dir(name),
        verbose=False,
    )
    return ext


def vj_start_build() -> None:
    """Compile the extension in a background thread (idempotent)."""
    if not vj_enabled():
        return
    with _vj_lock:
        if _vj_build:
            return
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=len(_VJ_BUILDS), thread_name_prefix="muse_okc_vj_build")
        for variant in _VJ_BUILDS:
            _vj_build[variant] = pool.submit(_vj_do_build, variant)
        pool.shutdown(wait=False)


def _vj_ext(variant: Optional[str] = None):
    vj_start_build()
    return _vj_build[variant or _vj_state["layout"] or "rp"].result()


def _vj_device_state(device: torch.device, rows13: torch.Tensor, slab13: Optional[torch.Tensor],
                     slab2: Optional[torch.Tensor]) -> Dict[str, torch.Tensor]:
    """The repacked-weight buffers, shared by every layer (each call rewrites what it reads, stream-ordered).
    Inside patch 05's slab when it is big enough, at the end of its GEMM1 half (06's wide scratch uses the start)."""
    if device not in _vj_dev:
        inv13 = torch.empty(rows13.numel(), dtype=torch.int32, device=device)
        inv13[rows13.to(device=device, dtype=torch.long)] = torch.arange(rows13.numel(), dtype=torch.int32, device=device)
        w13r = w2r = None
        shared = False
        if slab13 is not None and slab2 is not None:
            b13, b2 = slab13.view(-1).view(torch.uint8), slab2.view(-1).view(torch.uint8)
            if b13.numel() >= VJ_W13_BYTES and b2.numel() >= VJ_W2_BYTES:
                w13r, w2r, shared = b13[b13.numel() - VJ_W13_BYTES:], b2[:VJ_W2_BYTES], True
        if w13r is None:
            w13r = torch.empty(VJ_W13_BYTES, dtype=torch.uint8, device=device)
            w2r = torch.empty(VJ_W2_BYTES, dtype=torch.uint8, device=device)
        _vj_dev[device] = {
            "w13r": w13r,
            "w2r": w2r,
            "inv13": inv13.contiguous(),
            "nsm": torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 132,
            "shared": shared,
            "empty": torch.empty(0, dtype=torch.int32, device=device),
        }
    return _vj_dev[device]


# ----------------------------------------------------------------------------- forward


def vj_run(
    *,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    okc_w13: torch.Tensor,
    okc_w2: torch.Tensor,
    okc_gs13: torch.Tensor,
    okc_gs2: torch.Tensor,
    okc_norm_weight: torch.Tensor,
    okc_local_start: torch.Tensor,
    _repack: bool = True,
    _layout: Optional[str] = None,
) -> torch.Tensor:
    """Same contract as moe_fused.run: x pre-expert-normed BF16 [T, 4096], global topk_ids [T, 8], fp32 weights;
    returns BF16 [T, 4096]. Shapes depend only on T; no host syncs."""
    num_tokens = x.shape[0]
    dev = x.device
    out = torch.empty((num_tokens, VJ_HIDDEN), dtype=torch.bfloat16, device=dev)
    if num_tokens == 0:
        return out
    layout = _layout or _vj_state["layout"] or "rp"
    ext = _vj_ext(layout)
    st = _vj_dev[dev]
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    # Worst case: all 8 routes of every token local, plus each expert's last tile padded (<= 256 rows).
    maxrows = num_tokens * VJ_TOPK + VJ_LOCAL * 256
    maxtiles = num_tokens * VJ_TOPK // 32 + 64
    lid = torch.empty((num_tokens, VJ_TOPK), dtype=torch.int32, device=dev)
    pos = torch.empty((num_tokens, VJ_TOPK), dtype=torch.int32, device=dev)
    zb = torch.empty((VJ_LOCAL + 1 + maxtiles,), dtype=torch.int32, device=dev)  # counts | work | tile done
    ext.vj_route(ids, okc_local_start, lid, pos, zb)
    cnt = zb[:VJ_LOCAL]
    direct = layout == "l02"
    if _repack and not direct:
        ext.vj_repack(okc_w13, okc_w2, st["inv13"], cnt, st["w13r"], st["w2r"])
    fine = 1 if num_tokens >= VJ_FINE_MIN_T else 0
    xt = torch.empty((maxrows, VJ_HIDDEN), dtype=torch.bfloat16, device=dev)
    rrow = torch.empty((num_tokens, VJ_TOPK), dtype=torch.int32, device=dev)
    offsets = torch.empty((VJ_LOCAL,), dtype=torch.int32, device=dev)
    rows = torch.empty((VJ_LOCAL,), dtype=torch.int32, device=dev)
    tiles = torch.empty((maxtiles, 4), dtype=torch.int32, device=dev)
    ntiles = torch.empty((1,), dtype=torch.int32, device=dev)
    ext.vj_gather_plan(x, lid, pos, cnt, xt, rrow, offsets, tiles, ntiles, rows, VJ_ORDER | (fine << 8))
    inter = torch.empty((maxrows, VJ_HIDDEN), dtype=torch.bfloat16, device=dev)
    # GEMM2 rows of a tile overwrite exactly that tile's xt bytes, which only its GEMM1 items read, and GEMM2 items
    # start after all of the tile's GEMM1 items have published: y can live in xt.
    y = xt if _vj_state["alias_y"] else torch.empty_like(xt)
    w13, w2 = (okc_w13, okc_w2) if direct else (st["w13r"], st["w2r"])
    ext.vj_fused(w13, w2, xt, inter, y, tiles, ntiles, okc_gs13, okc_gs2, st["nsm"], VJ_SMEM, zb,
                 fine << 8, rrow, lid)  # fmt: skip
    ext.vj_combine(y, rrow, lid, tw, okc_norm_weight, out)
    return out


# ----------------------------------------------------------------------------- self-test

_VJ_CODE_POS = ((0, 1, 26, 9), (28, 29, 30, 5), (2, 3, 4, 11), (6, 7, 8, 15),
             (16, 17, 10, 25), (12, 13, 14, 21), (18, 19, 20, 27), (22, 23, 24, 31))  # vjeux's DQ7 bit layout
_VJ_SHIFTS = (3, 7, 1, 5, 2, 6, 0, 4)


def _vj_reference_layout(codes: torch.Tensor, scales: torch.Tensor, gated: bool) -> torch.Tensor:
    """vjeux's own torch repack of one native expert (uint8 codes [N, K/2], E4M3 scales [N, K/16]) -> [N/128, 64, 4608],
    the independent check of the device repack (his _repack, memory-light form)."""
    n = codes.shape[0]
    nt_n = n // 128
    dev = codes.device
    if gated:
        nt = torch.arange(nt_n, device=dev).view(nt_n, 1, 1)
        q = torch.arange(8, device=dev).view(1, 8, 1)
        lr = torch.arange(16, device=dev).view(1, 1, 16)
        perm = torch.where(lr < 8, 64 * nt + 8 * q + lr, 4096 + 64 * nt + 8 * q + lr - 8).reshape(-1)
    else:
        perm = torch.arange(n, device=dev)
    c = codes[perm]
    c = torch.stack((c & 15, c >> 4), dim=-1).flatten(-2)
    c = c.view(nt_n, 2, 4, 2, 8, 64, 4, 2, 4, 2).permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9).reshape(nt_n, 64, 1024, 8)
    words = torch.zeros((nt_n, 64, 1024), dtype=torch.int64, device=dev)
    for s in range(8):
        cs = c[..., s].to(torch.int64)
        for b in range(4):
            words |= ((cs >> b) & 1) << _VJ_CODE_POS[_VJ_SHIFTS[s]][b]
    out = torch.empty((nt_n, 64, VJ_BLK), dtype=torch.uint8, device=dev)
    out[..., :4096] = torch.stack([(words >> (8 * i)) & 0xFF for i in range(4)], -1).to(torch.uint8).view(nt_n, 64, 4096)
    s = scales.view(torch.uint8)[perm].reshape(nt_n, 2, 4, 2, 8, 64, 4).permute(0, 5, 1, 2, 4, 6, 3)
    out[..., 4096:] = s.reshape(nt_n, 64, 512)
    return out


def vj_prepare(*, weights: Dict[str, torch.Tensor], native, norm_weight, local_expert_offset: int, num_experts: int,
               rows13: torch.Tensor, reference, loop_run, slab13: Optional[torch.Tensor] = None,
               slab2: Optional[torch.Tensor] = None) -> bool:
    """Once per process, on the first layer (natives still resident): set up the buffers and gate the path.
    ``reference`` / ``loop_run`` are moe_fused's dequantized torch reference and its loop launcher."""
    if _vj_state["ok"] is not None:
        return _vj_state["ok"]
    if not vj_enabled():
        _vj_state["ok"] = False
        return False
    try:
        dev = native[0].device
        _vj_device_state(dev, rows13, slab13, slab2)
        _vj_state["ok"] = False
        for layout in ("l02", "rp"):  # 07c's direct read first; patch 07's repack path as the fallback
            try:
                _vj_ext(layout).vj_init(VJ_SMEM)
                _vj_state["layout"] = layout
                passed = _vj_self_test(weights=weights, native=native, norm_weight=norm_weight,
                                       lo=local_expert_offset, num_experts=num_experts, reference=reference,
                                       loop_run=loop_run)  # fmt: skip
            except Exception as exc:  # noqa: BLE001 - this layout's build or launch failed: try the next
                logger.warning("Muse OKC vj prefill MoE (%s) unavailable (%s: %s).", layout, type(exc).__name__,
                               str(exc)[:1000])  # fmt: skip
                passed = False
            if passed:
                _vj_state["ok"] = True
                break
            _vj_state["layout"] = None
    except Exception as exc:  # noqa: BLE001 - build, launch or capture failure: 05 / 06 keep every T
        logger.warning("Muse OKC vj prefill MoE unavailable (%s: %s); keeping the 05 / 06 paths.",
                       type(exc).__name__, str(exc)[:2000])  # fmt: skip
        _vj_state["ok"] = False
    if not _vj_state["ok"]:
        _vj_dev.clear()
    return _vj_state["ok"]


def _vj_self_test(*, weights, native, norm_weight, lo, num_experts, reference, loop_run) -> bool:
    w13, w13_s, _, w2, w2_s, _ = native
    device = w13.device
    layout = _vj_state["layout"]
    ext = _vj_ext(layout)
    st = _vj_dev[device]
    # 1. rp: the device repack (all experts) equals vjeux's own repack of the native tensors, bitwise (first and last).
    if layout == "rp":
        ext.vj_repack(weights["okc_w13"], weights["okc_w2"], st["inv13"], st["empty"], st["w13r"], st["w2r"])
    w13r = st["w13r"].view(VJ_LOCAL, 64, 64, VJ_BLK)
    w2r = st["w2r"].view(VJ_LOCAL, 32, 64, VJ_BLK)
    for e in ((0, VJ_LOCAL - 1) if layout == "rp" else ()):
        if not (torch.equal(w13r[e], _vj_reference_layout(w13[e], w13_s[e], True))
                and torch.equal(w2r[e], _vj_reference_layout(w2[e], w2_s[e], False))):
            logger.warning("Muse OKC vj prefill MoE self-test: repack of expert %d not exact; path off.", e)
            return False
    # 2. Against the dequantized reference and moe_fused's loop: expert 0 hot, 1..29 share four slots, 30 and 31
    #    empty, slots 5-7 remote (as patch 05's test). Also y in its own buffer == y aliased into xt, bitwise.
    t = _VJ_SELF_TEST_TOKENS
    gen = torch.Generator(device=device).manual_seed(4321)
    x = torch.randn((t, VJ_HIDDEN), generator=gen, device=device).to(torch.bfloat16)
    tok = torch.arange(t, device=device)
    loc = torch.stack([torch.zeros_like(tok)] + [1 + (tok * 3 + 7 * k) % 29 for k in range(4)], 1)
    remote = lo + VJ_LOCAL + (11 * tok[:, None] + torch.arange(3, device=device)) % (num_experts - VJ_LOCAL)
    ids = torch.cat((lo + loc, remote % num_experts), 1).to(torch.int32)
    tw = torch.rand((t, VJ_TOPK), generator=gen, device=device) + 0.1
    tw = tw / tw.sum(-1, keepdim=True)
    args = dict(x=x, topk_ids=ids, topk_weights=tw, **weights)
    got = vj_run(**args)
    again = vj_run(**args)
    _vj_state["alias_y"] = False
    try:
        sep = vj_run(**args)
    finally:
        _vj_state["alias_y"] = True
    if not (torch.equal(got, again) and torch.equal(got, sep)):
        logger.warning("Muse OKC vj prefill MoE self-test: not deterministic (or alias differs); path off.")
        return False
    ref = reference(x=x, ids=ids, tw=tw, native=native, norm_weight=norm_weight, local_expert_offset=lo)
    err = float((got.float() - ref).norm() / ref.norm().clamp_min(1e-30))
    loop = loop_run(**args).float()
    err_loop = float((got.float() - loop).norm() / loop.norm().clamp_min(1e-30))
    del ref, loop
    if not (err < _VJ_SELF_TEST_REL_TOL and err_loop < _VJ_SELF_TEST_REL_TOL):
        logger.warning("Muse OKC vj prefill MoE self-test failed (rel L2 %.3g vs reference, %.3g vs loop); path off.",
                       err, err_loop)  # fmt: skip
        return False
    # 3. No local route: exact zeros.
    rem = ((lo + VJ_LOCAL + (7 * tok[:64, None] + torch.arange(VJ_TOPK, device=device)) % (num_experts - VJ_LOCAL))
           % num_experts).to(torch.int32)  # fmt: skip
    z = vj_run(**{**args, "x": x[:64], "topk_ids": rem, "topk_weights": tw[:64]})
    if not bool((z == 0).all()):
        logger.warning("Muse OKC vj prefill MoE self-test: nonzero output with no local route; path off.")
        return False
    # 4. CUDA-graph capture and replay (the prefill graphs capture this path) equal eager.
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        vj_run(**args)
    torch.cuda.current_stream(device).wait_stream(s)
    with torch.cuda.graph(graph):
        captured = vj_run(**args)
    graph.replay()
    torch.cuda.synchronize(device)
    ok_graph = torch.equal(captured, got)
    del graph, captured
    if not ok_graph:
        logger.warning("Muse OKC vj prefill MoE self-test: graph replay differs from eager; path off.")
        return False
    logger.info("Muse OKC vj prefill MoE on (%s, T >= %d, buffers %s 05's slab): rel L2 %.3g vs reference, %.3g vs loop",
                "direct read (07c)" if layout == "l02" else "repack (07)", vj_min_tokens(),
                "inside" if st["shared"] else "outside", err, err_loop)  # fmt: skip
    return True
