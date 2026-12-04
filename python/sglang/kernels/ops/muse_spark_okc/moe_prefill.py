"""Large-T (prefill) path for the Muse Spark NVFP4 routed experts on SM90 (team AkshitPareek, Open Kernel Challenge 2026).

``moe_fused.run`` (the persistent OKC kernel) handles at most 2048 tokens per launch (384 without its wide build),
and its jobs are 64 routes of one expert each, so an expert with many routes streams its weights once per 64 of
them. From ``min_tokens()`` tokens up, this module computes the same function with two grouped BF16 GEMMs instead:

  route    per-expert row offsets for every (token, slot) that lands on this rank's 32 experts (no host sync)
  per round of G local experts:
    dequant  the OKC copy (lossless KPERM/WGS NVFP4, moe_fused._wgs_copy) -> BF16 [N, K] in one reused slab;
             E2M1 x E4M3 has at most 6 significant bits, so the BF16 weights are exact
    gather   the pre-expert-normed BF16 rows of the round's routes
    GEMM1    torch._grouped_mm (CUTLASS, FP32 accumulation, BF16 out)
    SwiGLU   bf16(silu(gs * gate) * (gs * up)) in FP32, gs = the GEMM1 global scale (moe_fused's okc_gs13)
    GEMM2    torch._grouped_mm
    combine  sum_k w_k * post_norm(gs2 * y_k), FP32 over rounds, gs2 = moe_fused's okc_gs2

Precision is Marlin's class (W4A16: BF16 activations, exact weights, FP32 accumulation, BF16 GEMM outputs and
SwiGLU intermediate). No weight copy beyond moe_fused's: the BF16 slab holds only G experts and every layer reuses
it. Every shape depends only on T and nothing syncs with the host, so the path captures into the breakable prefill
CUDA graphs. A load-time self-test (bitwise dequant, reference, determinism, graph capture) gates it; on any failure
every launch stays on moe_fused's 384-token loop.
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

PF_HIDDEN = 4096
PF_INTER = 4096
PF_LOCAL = 32
PF_TOPK = 8
# Rows of each expert's group are padded to this (CUTLASS M tiles are 64-128 rows, so this is nearly free).
PF_ALIGN = 16
# Defaults; SGLANG_MUSE_SPARK_OKC_PREFILL_MOE_MIN_TOKENS / _GROUP override them (A/B only).
# Measured on the prefill board vs moe_fused's wide (2048-token) loop (check ba6d2f3d): the loop is faster up to
# ~10K tokens under both skewed and uniform routing; from 12288 this path wins on skewed routing (12-19%) and ties or
# loses ~11% on uniform. G=16 is within ~5% of G=32 at half the slab.
PF_MIN_TOKENS_DEFAULT = 12288
PF_GROUP_DEFAULT = 16
_PF_FLAGS = ("-O3", "-std=c++20", "-gencode=arch=compute_90a,code=sm_90a")
_PF_CPP_DECL = r"""
#include <torch/extension.h>
void pf_route(torch::Tensor ids, torch::Tensor ls, torch::Tensor cnt, torch::Tensor pos, torch::Tensor offs,
              torch::Tensor start, torch::Tensor nrows, torch::Tensor rowmap, torch::Tensor tor, int64_t G,
              int64_t align, int64_t cap);
void pf_gather(torch::Tensor x, torch::Tensor tor, torch::Tensor nrows, int64_t round, torch::Tensor A);
void pf_dequant(torch::Tensor w13, torch::Tensor w2, torch::Tensor rows13, torch::Tensor cnt, int64_t round,
                int64_t G, torch::Tensor slab13, torch::Tensor slab2);
void pf_swiglu(torch::Tensor h, torch::Tensor offs, torch::Tensor nrows, int64_t round, int64_t G,
               torch::Tensor gs13, torch::Tensor out);
void pf_combine(torch::Tensor Y, torch::Tensor ids, torch::Tensor ls, torch::Tensor tw, torch::Tensor rowmap,
                torch::Tensor gs2, torch::Tensor norm_w, int64_t round, int64_t G, int64_t first, int64_t last,
                torch::Tensor acc, torch::Tensor out);
"""
_PF_FUNCS = ["pf_route", "pf_gather", "pf_dequant", "pf_swiglu", "pf_combine"]
_PF_SELF_TEST_TOKENS = 1024
_PF_SELF_TEST_REL_TOL = 2e-2

_pf_lock = threading.Lock()
_pf_build: Dict[str, concurrent.futures.Future] = {}
_pf_dev: Dict[torch.device, Dict[str, torch.Tensor]] = {}
# ok: None until the first layer's self-test, then True (path on) or False (moe_fused's loop everywhere).
_pf_state = {"ok": None, "group": None, "min_tokens": None}


def _pf_env_int(name: str, default: int) -> int:
    try:
        from sglang.srt.environ import envs

        return int(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 - outside SGLang (unit tests, harness)
        return int(os.environ.get(name, default))


def pf_enabled() -> bool:
    try:
        from sglang.srt.environ import envs

        on = bool(envs.SGLANG_ENABLE_MUSE_SPARK_OKC_PREFILL_MOE.get())
    except Exception:  # noqa: BLE001
        on = os.environ.get("SGLANG_ENABLE_MUSE_SPARK_OKC_PREFILL_MOE", "1") not in ("0", "false", "False")
    return on and hasattr(torch, "_grouped_mm")


def pf_group() -> int:
    if _pf_state["group"] is None:
        g = _pf_env_int("SGLANG_MUSE_SPARK_OKC_PREFILL_MOE_GROUP", PF_GROUP_DEFAULT)
        _pf_state["group"] = g if g in (1, 2, 4, 8, 16, 32) else PF_GROUP_DEFAULT
    return _pf_state["group"]


def pf_min_tokens() -> int:
    if _pf_state["min_tokens"] is None:
        _pf_state["min_tokens"] = max(
            1, _pf_env_int("SGLANG_MUSE_SPARK_OKC_PREFILL_MOE_MIN_TOKENS", PF_MIN_TOKENS_DEFAULT)
        )
    return _pf_state["min_tokens"]


def pf_active(num_tokens: int) -> bool:
    """Whether a launch of num_tokens tokens takes this path (depends only on T and load-time state)."""
    return _pf_state["ok"] is True and num_tokens >= pf_min_tokens()


# ----------------------------------------------------------------------------- build


def _pf_source() -> str:
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    return (KERNEL_PATH / "csrc" / "muse_spark_okc" / "moe_prefill.cu").read_text()


def _pf_build_dir(name: str) -> Optional[str]:
    from sglang.kernels.jit.utils.compile.cache import cache_root

    d = cache_root() / "muse_spark_okc" / name
    d.mkdir(parents=True, exist_ok=True)
    return str(d)


def _pf_do_build():
    from torch.utils.cpp_extension import load_inline

    src = _pf_source()
    tag = hashlib.sha256("\n".join([src, _PF_CPP_DECL, *_PF_FLAGS]).encode()).hexdigest()[:12]
    name = f"muse_okc_moe_prefill_{tag}"
    return load_inline(
        name=name,
        cpp_sources=_PF_CPP_DECL,
        cuda_sources=src,
        functions=_PF_FUNCS,
        extra_cuda_cflags=list(_PF_FLAGS),
        build_directory=_pf_build_dir(name),
        verbose=False,
    )


def pf_start_build() -> None:
    """Compile the helper kernels in a background thread (idempotent)."""
    if not pf_enabled():
        return
    with _pf_lock:
        if _pf_build:
            return
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="muse_okc_pf_build")
        _pf_build["ext"] = pool.submit(_pf_do_build)
        pool.shutdown(wait=False)


def _pf_ext():
    pf_start_build()
    return _pf_build["ext"].result()


def _pf_device_state(device: torch.device, rows13: torch.Tensor) -> Dict[str, torch.Tensor]:
    # One BF16 slab of G experts per device, shared by every layer (stream-ordered reuse). Allocated at
    # weight-processing time, so the KV pool is sized after it.
    if device not in _pf_dev:
        g = pf_group()
        _pf_dev[device] = {
            "slab13": torch.empty((g, 2 * PF_INTER, PF_HIDDEN), dtype=torch.bfloat16, device=device),
            "slab2": torch.empty((g, PF_HIDDEN, PF_INTER), dtype=torch.bfloat16, device=device),
            "rows13": rows13.to(device=device, dtype=torch.int32).contiguous(),
            "empty": torch.empty(0, dtype=torch.float32, device=device),
        }
    return _pf_dev[device]


def pf_slab(device: torch.device) -> Optional[torch.Tensor]:
    """The GEMM1 slab (BF16) once the path is on; it holds no state between calls (each round re-dequantizes the
    experts it uses), so another stream-ordered user may share it."""
    if _pf_state["ok"] is not True or device not in _pf_dev:
        return None
    return _pf_dev[device]["slab13"]


def pf_slabs(device: torch.device) -> Dict[str, Optional[torch.Tensor]]:
    """Both slabs (slab13 / slab2) once the path is on, for patch 07's repacked weights (same no-state contract)."""
    if _pf_state["ok"] is not True or device not in _pf_dev:
        return {"slab13": None, "slab2": None}
    return {"slab13": _pf_dev[device]["slab13"], "slab2": _pf_dev[device]["slab2"]}


# ----------------------------------------------------------------------------- forward


def pf_run(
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
) -> torch.Tensor:
    """Same contract as moe_fused.run: x pre-expert-normed BF16 [T, 4096], global topk_ids [T, 8], fp32 weights;
    returns BF16 [T, 4096]. Shapes depend only on T; no host syncs."""
    num_tokens = x.shape[0]
    dev = x.device
    out = torch.empty((num_tokens, PF_HIDDEN), dtype=torch.bfloat16, device=dev)
    if num_tokens == 0:
        return out
    ext = _pf_ext()
    st = _pf_dev[dev]
    g = pf_group()
    rounds = PF_LOCAL // g
    # Each token reaches an expert at most once, so a round of g experts has at most min(g, 8) * T routes.
    cap = min(g, PF_TOPK) * num_tokens + g * PF_ALIGN
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_weights.to(torch.float32).contiguous()
    n = ids.numel()
    cnt = torch.zeros(PF_LOCAL, dtype=torch.int32, device=dev)
    pos = torch.empty(n, dtype=torch.int32, device=dev)
    offs = torch.empty((rounds, g), dtype=torch.int32, device=dev)
    start = torch.empty(PF_LOCAL, dtype=torch.int32, device=dev)
    nrows = torch.empty(rounds, dtype=torch.int32, device=dev)
    rowmap = torch.empty(n, dtype=torch.int32, device=dev)
    tor = torch.zeros((rounds, cap), dtype=torch.int32, device=dev)
    ext.pf_route(ids, okc_local_start, cnt, pos, offs, start, nrows, rowmap, tor, g, PF_ALIGN, cap)
    acc = (
        torch.empty((num_tokens, PF_HIDDEN), dtype=torch.float32, device=dev)
        if rounds > 1
        else st["empty"]
    )
    slab13, slab2 = st["slab13"], st["slab2"]
    w13_t, w2_t = slab13.transpose(1, 2), slab2.transpose(1, 2)
    for r in range(rounds):
        a = torch.empty((cap, PF_HIDDEN), dtype=torch.bfloat16, device=dev)
        ext.pf_gather(x, tor[r], nrows, r, a)
        ext.pf_dequant(okc_w13, okc_w2, st["rows13"], cnt, r, g, slab13, slab2)
        h = torch._grouped_mm(a, w13_t, offs=offs[r])
        ext.pf_swiglu(h, offs, nrows, r, g, okc_gs13, a)
        del h
        y = torch._grouped_mm(a, w2_t, offs=offs[r])
        ext.pf_combine(
            y, ids, okc_local_start, tw, rowmap, okc_gs2, okc_norm_weight, r, g,
            int(r == 0), int(r == rounds - 1), acc, out,
        )  # fmt: skip
        del a, y
    return out


# ----------------------------------------------------------------------------- self-test


def pf_prepare(*, weights: Dict[str, torch.Tensor], native, norm_weight, local_expert_offset: int,
               num_experts: int, rows13: torch.Tensor, reference, loop_run) -> bool:
    """Once per process, on the first layer (natives still resident): allocate the slab and gate the path.
    ``reference`` / ``loop_run`` are moe_fused's dequantized torch reference and its 384-token launcher."""
    if _pf_state["ok"] is not None:
        return _pf_state["ok"]
    if not pf_enabled():
        _pf_state["ok"] = False
        return False
    try:
        _pf_device_state(native[0].device, rows13)
        _pf_state["ok"] = _pf_self_test(
            weights=weights, native=native, norm_weight=norm_weight, lo=local_expert_offset,
            num_experts=num_experts, reference=reference, loop_run=loop_run,
        )  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - build, launch or capture failure: keep the 384-token loop
        logger.warning("Muse OKC prefill MoE unavailable (%s: %s); using the 384-token loop.",
                       type(exc).__name__, str(exc)[:2000])  # fmt: skip
        _pf_state["ok"] = False
    if not _pf_state["ok"]:
        _pf_dev.clear()  # frees the slab
    return _pf_state["ok"]


def _pf_dequant_ref(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    grid = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0),
                        device=codes.device)  # fmt: skip
    r = codes.shape[0]
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(r, -1).long()
    return (grid[nib].view(r, -1, 16) * scales.float().unsqueeze(-1)).reshape(r, -1).to(torch.bfloat16)


def _pf_self_test(*, weights, native, norm_weight, lo, num_experts, reference, loop_run) -> bool:
    w13, w13_s, _, w2, w2_s, _ = native
    device = w13.device
    ext = _pf_ext()
    st = _pf_dev[device]
    g = pf_group()
    # 1. Dequant is bitwise exact (first and last slot of round 0).
    cnt = torch.ones(PF_LOCAL, dtype=torch.int32, device=device)
    ext.pf_dequant(weights["okc_w13"], weights["okc_w2"], st["rows13"], cnt, 0, g, st["slab13"], st["slab2"])
    for slot in sorted({0, g - 1}):
        ok13 = torch.equal(st["slab13"][slot].view(torch.int16),
                           _pf_dequant_ref(w13[slot], w13_s[slot]).view(torch.int16))  # fmt: skip
        ok2 = torch.equal(st["slab2"][slot].view(torch.int16),
                          _pf_dequant_ref(w2[slot], w2_s[slot]).view(torch.int16))  # fmt: skip
        if not (ok13 and ok2):
            logger.warning("Muse OKC prefill MoE self-test: dequant of expert %d not exact; using the loop.", slot)
            return False
    # 2. Against the dequantized reference and the 384-token loop: expert 0 is hot, 1..29 share four slots,
    #    30 and 31 get nothing, slots 5-7 are remote; every round, empty experts and the remote filter are hit.
    t = _PF_SELF_TEST_TOKENS
    gen = torch.Generator(device=device).manual_seed(4321)
    x = torch.randn((t, PF_HIDDEN), generator=gen, device=device).to(torch.bfloat16)
    tok = torch.arange(t, device=device)
    loc = torch.stack([torch.zeros_like(tok)] + [1 + (tok * 3 + 7 * k) % 29 for k in range(4)], 1)
    remote = lo + PF_LOCAL + (11 * tok[:, None] + torch.arange(3, device=device)) % (num_experts - PF_LOCAL)
    ids = torch.cat((lo + loc, remote % num_experts), 1).to(torch.int32)
    tw = torch.rand((t, PF_TOPK), generator=gen, device=device) + 0.1
    tw = tw / tw.sum(-1, keepdim=True)
    args = dict(x=x, topk_ids=ids, topk_weights=tw, **weights)
    got = pf_run(**args)
    again = pf_run(**args)
    if not torch.equal(got, again):
        logger.warning("Muse OKC prefill MoE self-test: not deterministic; using the loop.")
        return False
    ref = reference(x=x, ids=ids, tw=tw, native=native, norm_weight=norm_weight, local_expert_offset=lo)
    err = float((got.float() - ref).norm() / ref.norm().clamp_min(1e-30))
    loop = loop_run(**args).float()
    err_loop = float((got.float() - loop).norm() / loop.norm().clamp_min(1e-30))
    if not (err < _PF_SELF_TEST_REL_TOL and err_loop < _PF_SELF_TEST_REL_TOL):
        logger.warning("Muse OKC prefill MoE self-test failed (rel L2 %.3g vs reference, %.3g vs loop); "
                       "using the loop.", err, err_loop)  # fmt: skip
        return False
    # 3. No local route: exact zeros.
    rem = ((lo + PF_LOCAL + (7 * tok[:64, None] + torch.arange(PF_TOPK, device=device)) % (num_experts - PF_LOCAL))
           % num_experts).to(torch.int32)  # fmt: skip
    z = pf_run(**{**args, "x": x[:64], "topk_ids": rem, "topk_weights": tw[:64]})
    if not bool((z == 0).all()):
        logger.warning("Muse OKC prefill MoE self-test: nonzero output with no local route; using the loop.")
        return False
    # 4. CUDA-graph capture and replay (the prefill graphs capture this path) equal eager.
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream(device)
    s.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(s):
        pf_run(**args)
    torch.cuda.current_stream(device).wait_stream(s)
    with torch.cuda.graph(graph):
        captured = pf_run(**args)
    graph.replay()
    torch.cuda.synchronize(device)
    ok_graph = torch.equal(captured, got)
    del graph, captured
    if not ok_graph:
        logger.warning("Muse OKC prefill MoE self-test: graph replay differs from eager; using the loop.")
        return False
    logger.info("Muse OKC prefill MoE on (T >= %d, %d experts per round): rel L2 %.3g vs reference, %.3g vs loop",
                pf_min_tokens(), g, err, err_loop)  # fmt: skip
    return True
