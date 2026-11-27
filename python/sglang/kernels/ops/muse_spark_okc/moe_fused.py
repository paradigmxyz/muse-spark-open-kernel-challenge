"""Muse Spark NVFP4 routed experts on one fused, persistent CUDA kernel (SM90).

Third-party code, used under the Apache License 2.0 (http://www.apache.org/licenses/LICENSE-2.0):
the kernel (``jit/csrc/muse_spark_okc/moe_fused.cu``) and the weight repack below are adapted from
vjeux's ``okc::moe_fused`` (https://github.com/vjeux/okc-2026, muse_moe_w4a16.py v216x,
Copyright (c) vjeux). KPERM, the lossless K re-layout inside every 256-K stage, is after alygg77
(https://github.com/alygg77/okc-muse-spark-kernels, kernels/muse_moe_w4a16.py, Copyright 2026
alygg77), and so is NOFENCE (no per-thread fence before the split read-back; their
docs/NEGATIVE_RESULTS.md). The DQ8 E2M1 bit layout is after lee101/openkernels
(https://github.com/lee101/openkernels, Apache-2.0). Integration, KPERM host rewrite and serving
glue: team AkshitPareek (Open Kernel Challenge 2026).

One launch computes, for up to 384 tokens (2048 on the wide build), ``sum_k w_k * post_norm(expert_k(x))``
over the routes that land on this rank's 32 local experts (other routes contribute zero), with BF16
activations, FP32 accumulation, the BF16 SwiGLU intermediate, and the weight-first post-expert RMSNorm.
The weights stay NVFP4: one lossless re-layout of the checkpoint codes and E4M3 block scales.
Every launch streams each touched expert's weights once per 64 of its routes, so prefill extends of more than
384 tokens run on the wide build, whose launches carry up to 2048 tokens.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import logging
import os
import threading
import time
import weakref
from typing import Dict, List, Optional

import torch

from sglang.kernels.ops.muse_spark_okc import moe_prefill, moe_vj

logger = logging.getLogger(__name__)

HIDDEN_SIZE = 4096
INTERMEDIATE_SIZE = 4096
NUM_LOCAL_EXPERTS = 32
TOP_K = 8
# Compiled into the kernel (rsqrtf(ss / H + 1e-8f)).
POST_NORM_EPS = 1e-8

# Kernel constants: MMAX tokens per launch, EMAX = MMAX * 8 routes.
_MAX_TOKENS_PER_LAUNCH = 384
_MAX_ROUTES = _MAX_TOKENS_PER_LAUNCH * TOP_K
# The wide build (-DOKC_MMAX): its routing tables live in global scratch. Jobs are 64 routes of one expert, so past
# 64 routes per expert (~2K tokens under uniform routing) a wider launch saves nothing (prefill board, check 3387caa1).
_WIDE_MAX_TOKENS = 2048
# Largest token count run on the 17..32-token build; larger launches use the main build.
_MAIN32_MAX_TOKENS = 32
# Stream-K fixup area after ybuf (WGS_FIXF) and the padded x rows of all jobs (>= WGS_XROWS).
_FIXUP_FLOATS = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
_X_ROWS = _MAX_ROUTES + 8 * (32 + _MAX_ROUTES // 32 + 8)
# PRMT scale decode is exact only for positive normal E4M3 block scales.
_PRMT_SCALE_MIN, _PRMT_SCALE_MAX = 0x08, 0x7E
# Covers main32 (T <= 32), both main instantiations (T < 64, >= 64) and a two-launch split.
_SELF_TEST_TOKENS = (1, 5, 24, 40, 400)
_E2M1_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_VALUES = _E2M1_MAGNITUDES + tuple(-v for v in _E2M1_MAGNITUDES)
_SELF_TEST_REL_TOL = 2e-2

_COMMON_FLAGS = (
    "-O3",
    "-std=c++20",
    "-gencode=arch=compute_90a,code=sm_90a",
    "-DOKC_NS=3",
    "-DOKC_FNST=4",
    "-DOKC_NSF=3",
    "-DOKC_DQ7=1",
    "-DOKC_DQ8=1",
    "-DOKC_NW=16",
    "-DOKC_FAST1=0",
    "-DOKC_EPI4=0",
    "-DOKC_WGS=1",
    "-DOKC_PRMTSC=1",
    "-DOKC_BF=1",
    "-DOKC_SXWR=1",
    "-DOKC_SXW0F=1",
    "-DOKC_KPERM=1",
    # Bit-identical kernel-track additions (production decode layer, judge-checked): no per-thread
    # fence before the WGS split read-back (after alygg77), route rows kept in registers in the final pass.
    "-DOKC_NOFENCE=1",
    "-DOKC_BMFR=1",
    # A launch with no route to this rank's experts (no job) gets empty stage ranges; without it the last CTA
    # took a bogus stage from uninitialized shared memory and could hang (kernel-track check cb523def).
    "-DOKC_HZ0=1",
)
# The kernel-track decode layer's WGS builds; both read only the KPERM copies (w[12], w[13]).
# Its main build also used DK3 scale words, which would need a second weight copy.
_BUILD_FLAGS = {
    "main32": _COMMON_FLAGS + ("-DOKC_WGSREORD=0", "-DOKC_HXTAB=1", "-DOKC_SXWARM=1"),
    "main": _COMMON_FLAGS,
    "wide": _COMMON_FLAGS + (f"-DOKC_MMAX={_WIDE_MAX_TOKENS}",),
}
_CPP_DECL = r"""
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, torch::Tensor lot, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
"""

_lock = threading.Lock()
_builds: Dict[str, concurrent.futures.Future] = {}
_scratch: Dict[torch.device, List[torch.Tensor]] = {}
_wide_scratch: Dict[torch.device, List[torch.Tensor]] = {}
_dummy: Dict[torch.device, torch.Tensor] = {}
_num_sms: Dict[torch.device, int] = {}
# self_test: None until the first layer runs it, then True (passed) or False (path disabled).
# wide: None until its own self-test, then True (launches of 385+ tokens use it) or False (the 384-token loop).
_state = {"self_test": None, "wide": None}
# Per-layer outcomes and startup timing for log_status(); okc_moe = repacked, marlin = repack or self-test
# refused, ineligible = never tried (capability, env default or shape).
_layers = {"okc": 0, "marlin": 0, "ineligible": 0}
_times = {"build_start": None, "self_test_done": None, "why": None}


def supports(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    num_local_experts: int,
    top_k: int,
) -> bool:
    return (
        hidden_size == HIDDEN_SIZE
        and intermediate_size == INTERMEDIATE_SIZE
        and num_local_experts == NUM_LOCAL_EXPERTS
        and num_experts > num_local_experts
        and top_k == TOP_K
    )


def is_disabled() -> bool:
    return _state["self_test"] is False


def note_layer(outcome: str) -> None:
    _layers[outcome] += 1


# Memory diagnostics for log_status (GiB): first/last OKC layer snapshots, per-layer allocated deltas, and
# weakrefs to the first layer's native expert Parameters / storages. Never raises; no-op without CUDA.
_mem: Dict[str, object] = {}


def _mem_now():
    if not torch.cuda.is_available():
        return None
    return torch.cuda.memory_allocated() / 2**30, torch.cuda.memory_reserved() / 2**30


def mem_probe(stage: str, natives=None) -> None:
    """stage "pre" before a layer's repack, "post" after its native params are dropped; natives (first call
    only) are the native Parameters, watched by weakref."""
    try:
        if natives is not None:
            if "wt" not in _mem:
                _mem["wt"] = [weakref.ref(t) for t in natives]
                _mem["ws"] = [weakref.ref(t.untyped_storage()) for t in natives]
            return
        m = _mem_now()
        if m is None:
            return
        if stage == "pre":
            _mem.setdefault("first", m)
            _mem["pre"] = m[0]
            return
        d = m[0] - _mem.get("pre", m[0])
        _mem.setdefault("dL0", d)
        _mem["dLN"], _mem["last"], _mem["n"] = d, m, _mem.get("n", 0) + 1
    except Exception:  # noqa: BLE001 - diagnostics only
        pass


def _gib(ts) -> float:
    return sum(t.numel() * t.element_size() for t in ts if isinstance(t, torch.Tensor)) / 2**30


def _mem_str() -> str:
    try:
        f = lambda k: "%.2f,%.2f" % _mem[k] if k in _mem else "n/a"  # noqa: E731
        pf = [v for d in moe_prefill._pf_dev.values() for k, v in d.items() if k.startswith("slab")]
        vjd = list(moe_vj._vj_dev.values())
        vj = [v for d in vjd for k, v in d.items() if k in ("w13r", "w2r", "inv13")]
        sc = [t for d in (_scratch, _wide_scratch) for ts in d.values() for t in ts]
        s = "mem(GiB): first=%s last=%s n=%s dL0=%.2f dLN=%.2f; slab=%.2f vj=%.2f(%s) scr=%.2f" % (
            f("first"), f("last"), _mem.get("n", 0), _mem.get("dL0", -1), _mem.get("dLN", -1),
            _gib(pf), _gib(vj), "shared" if any(d.get("shared") for d in vjd) else "own", _gib(sc))
        if torch.cuda.is_available():
            st = torch.cuda.memory_stats()
            s += " split=%.2f" % (st.get("inactive_split_bytes.all.current", 0) / 2**30)
        if torch.cuda.is_available():
            fr, tot = torch.cuda.mem_get_info()
            s += "; at_status alloc,res=%.2f,%.2f free=%.2f/%.2f" % (*_mem_now(), fr / 2**30, tot / 2**30)
        if "wt" in _mem:
            alive = lambda k: sum(r() is not None for r in _mem[k])  # noqa: E731
            s += "; natives_alive=%d/%d st=%d/%d" % (alive("wt"), len(_mem["wt"]), alive("ws"), len(_mem["ws"]))
        return s
    except Exception as exc:  # noqa: BLE001 - diagnostics only
        return f"mem: {type(exc).__name__}"


def log_status() -> None:
    """One line per rank; called after CUDA graph capture so it lands in the kept tail of a truncated log."""
    if not any(_layers.values()):
        return
    start, done = _times["build_start"], _times["self_test_done"]
    logger.info(
        "Muse OKC status: layers okc=%d marlin=%d ineligible=%d; self-test=%s wide=%s prefill=%s vj=%s(%s); "
        "build start to self-test end %s s; why=%s; %s",
        _layers["okc"], _layers["marlin"], _layers["ineligible"],
        _state["self_test"], _state["wide"], moe_prefill._pf_state["ok"],
        moe_vj._vj_state["ok"], moe_vj._vj_state["layout"],
        "n/a" if start is None or done is None else f"{done - start:.0f}",
        _times["why"], _mem_str(),
    )  # fmt: skip


# ----------------------------------------------------------------------------- builds


def _source() -> str:
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

    return (KERNEL_PATH / "csrc" / "muse_spark_okc" / "moe_fused.cu").read_text()


def _build(variant: str):
    from torch.utils.cpp_extension import load_inline

    from sglang.kernels.jit.utils.compile.cache import cache_root

    src = _source()
    flags = list(_BUILD_FLAGS[variant])
    tag = hashlib.sha256("\n".join([src, _CPP_DECL, *flags]).encode()).hexdigest()[:12]
    name = f"muse_okc_moe_{variant}_{tag}"
    # TP ranks share this directory; torch's file lock serialises the build.
    build_dir = cache_root() / "muse_spark_okc" / name
    build_dir.mkdir(parents=True, exist_ok=True)
    ext = load_inline(
        name=name,
        cpp_sources=_CPP_DECL,
        cuda_sources=src,
        functions=["okc_run", "okc_set_pdl"],
        extra_cuda_cflags=flags,
        build_directory=str(build_dir),
        verbose=False,
    )
    # Programmatic dependent launch: the kernel waits (griddepcontrol.wait) before reading inputs.
    ext.okc_set_pdl(1)
    return ext


def _wide_enabled() -> bool:
    try:
        from sglang.srt.environ import envs

        return bool(envs.SGLANG_ENABLE_MUSE_SPARK_OKC_WIDE_MOE.get())
    except Exception:  # noqa: BLE001 - outside SGLang (unit tests, harness)
        return os.environ.get("SGLANG_ENABLE_MUSE_SPARK_OKC_WIDE_MOE", "1") not in ("0", "false", "False")


def start_builds() -> None:
    """Compile the kernel variants in background threads (idempotent)."""
    with _lock:
        if _builds:
            return
        _times["build_start"] = time.monotonic()
        variants = [v for v in _BUILD_FLAGS if v != "wide" or _wide_enabled()]
        pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=len(variants), thread_name_prefix="muse_okc_moe_build"
        )
        for variant in variants:
            _builds[variant] = pool.submit(_build, variant)
        pool.shutdown(wait=False)
    moe_prefill.pf_start_build()
    moe_vj.vj_start_build()


def _ext(variant: str):
    start_builds()
    return _builds[variant].result()


def _device_scratch(device: torch.device) -> List[torch.Tensor]:
    # One set per device, shared by every layer: launches run in stream order and the kernel
    # leaves its counters ready for the next launch (generation-alternating copies).
    if device not in _scratch:
        _scratch[device] = [
            torch.zeros(
                8 + 1024 + _MAX_ROUTES + 8192, dtype=torch.int32, device=device
            ),
            torch.zeros(
                _MAX_ROUTES + _MAX_ROUTES * HIDDEN_SIZE + _FIXUP_FLOATS,
                dtype=torch.float32,
                device=device,
            ),
            torch.zeros(
                (_MAX_ROUTES + 2 * _X_ROWS) * HIDDEN_SIZE,
                dtype=torch.bfloat16,
                device=device,
            ),
        ]
        _dummy[device] = torch.zeros(16, dtype=torch.uint8, device=device)
        # Persistent kernel: one CTA per SM.
        _num_sms[device] = torch.cuda.get_device_properties(
            device
        ).multi_processor_count
    return _scratch[device]


def _wide_scratch_numels(grid: int) -> List[int]:
    """int32 / fp32 / bf16 scratch sizes of the wide build (okc_run checks them): moe_fused.cu's layout at EMAX."""
    emax = _WIDE_MAX_TOKENS * TOP_K
    jmax = 32 + emax // 64 + 8
    bf_ints = (16 + 2 * jmax + 3) // 4 * 4 + 2 * emax
    rt_off = (8 + 1024 + emax + bf_ints + 3) // 4 * 4
    # Per-CTA routing tables: ent / pos (16-bit) and eid (8-bit) per route.
    ints = rt_off + grid * emax * 5 // 4
    fixup = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + max(jmax, 136) * 16
    floats = emax + emax * HIDDEN_SIZE + fixup
    x_rows = emax + 8 * jmax
    return [ints, floats, (emax + 2 * x_rows) * HIDDEN_SIZE]


def _device_wide_scratch(device: torch.device) -> List[torch.Tensor]:
    # Separate from the 384-token builds' set: the counter layout depends on EMAX.
    if device not in _wide_scratch:
        dtypes = (torch.int32, torch.float32, torch.bfloat16)
        sizes = _wide_scratch_numels(_num_sms[device])
        _wide_scratch[device] = [
            torch.zeros(n, dtype=dt, device=device) for n, dt in zip(sizes, dtypes)
        ]
    return _wide_scratch[device]


# ----------------------------------------------------------------------------- repack


def _dq8_bit_positions() -> Dict[tuple, int]:
    """(register, up, bit) -> bit of the stored 32-bit word (DQ8 decode table)."""
    pos = {}
    for reg in range(4):
        for up in range(2):
            out_bit = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in out_bit.items():
                d = (0, 22, 19, (30, 25, 25, 20)[b])[reg]
                pos[(reg, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_DQ8_POS = _dq8_bit_positions()


def _pack_codes_nat(codes: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """uint8 [R, K/2] codes (rows picked by ``rows``) -> int32 words in the WGS fragment order."""
    c = codes.index_select(0, rows)
    r = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(r, -1)
    n = nib.view(r // 16, 2, 8, 8, 8, 4, 2, 4, 2).permute(0, 3, 4, 2, 7, 5, 1, 6, 8)
    n = n.to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for reg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word |= ((code >> b) & 1) << _DQ8_POS[(reg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_src(device: torch.device) -> torch.Tensor:
    """Stage position p -> stage column k (KPERM3): lane t's k16 step j reads scale block 4 t + j."""
    p = torch.arange(256, device=device)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    return 16 * (4 * t + j) + 4 * lg + i


def _kperm_codes(codes: torch.Tensor) -> torch.Tensor:
    """uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside each 256-K stage."""
    r, k = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(r, k // 256, 256)
    nib = nib.index_select(2, _kperm_src(codes.device)).reshape(r, k // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _w13_rows(device: torch.device) -> torch.Tensor:
    """Gate/up row order: blocks of 8 gate + 8 up rows, with the phase-A outputs stored in the
    K-permuted order that phase B's down-projection copy reads."""
    i = INTERMEDIATE_SIZE
    rb = torch.arange(i // 8, device=device)
    g = torch.arange(8, device=device)
    rows = torch.stack(
        (8 * rb[:, None] + g[None, :], i + 8 * rb[:, None] + g[None, :]), 1
    )
    r = rows.reshape(-1).view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    p = torch.arange(gate.numel(), device=device)
    cm = (p >> 8) * 256 + _kperm_src(device)[p & 255]
    return torch.stack(
        (gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1
    ).reshape(-1)


def _wgs_copy(
    codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """One expert matrix (uint8 codes [R, K/2], E4M3 scales [R, K/16]) -> uint8 WGS stages:
    per 256 rows and 256-K stage, 4 x (8 KB codes | 1 KB scales [st][q][warp][g][t][j][h])."""
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    r = rows.numel()
    nb, nub = r // 16, r // 256
    w = (
        wn.view(nb, 8, 8, 8, 4, 4)
        .permute(0, 1, 2, 5, 3, 4)
        .contiguous()
        .view(nb, 256, 32)
    )
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = scales.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4).permute(0, 5, 1, 2, 4, 6, 7, 3)
    s = s.contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _repack(
    codes: torch.Tensor, scales: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """All experts [E, R, K/2] / [E, R, K/16] -> one flat uint8 tensor, expert-major."""
    per_expert = codes.shape[1] * codes.shape[2] + scales.shape[1] * scales.shape[2]
    # Repacked sizes differ from Marlin's; release the last layer's freed native blocks first,
    # else this output splits one and leaves a remnant per layer (~13 GiB over 60 layers).
    if codes.is_cuda:
        torch.cuda.empty_cache()
    out = torch.empty(
        codes.shape[0] * per_expert, dtype=torch.uint8, device=codes.device
    )
    for e in range(codes.shape[0]):
        out[e * per_expert : (e + 1) * per_expert] = _wgs_copy(
            codes[e], scales[e], rows
        )
    return out


def _prmt_exact(*scales: torch.Tensor) -> bool:
    for s in scales:
        b = s.contiguous().view(torch.uint8)
        if bool(((b < _PRMT_SCALE_MIN) | (b > _PRMT_SCALE_MAX)).any()):
            return False
    return True


def _norm_weight_for_kernel(norm_weight: torch.Tensor) -> torch.Tensor:
    """The kernel scales by (1 + w); give it w = eff - 1, exact for the usual eff in [0.5, 256)."""
    return (
        (norm_weight.to(torch.bfloat16).float() - 1.0).to(torch.bfloat16).contiguous()
    )


def prepare_weights(
    *,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w13_global_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    w2_global_scale: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    norm_weight_first: bool,
    local_expert_offset: int,
    num_experts: int,
) -> Optional[Dict[str, torch.Tensor]]:
    """Repack one layer's native NVFP4 experts for the kernel, or None to keep stock Marlin.

    ``w13`` uint8 [32, 2I, H/2] (rows: gate then up), ``w13_scale`` E4M3 [32, 2I, H/16],
    ``w13_global_scale`` fp32 [32, 2] (gate, up); ``w2`` / ``w2_scale`` likewise, ``w2_global_scale``
    fp32 [32]. ``norm_weight`` is the post-expert norm's effective (1 + gamma) weight.
    The first call also checks the builds and the kernel against a dequantized reference.
    """
    if is_disabled():
        return None
    if not norm_weight_first or abs(norm_eps - POST_NORM_EPS) > 1e-12:
        logger.warning(
            "Muse OKC MoE: post-expert norm (weight_first=%s, eps=%g) is not the compiled form; "
            "this layer keeps Marlin.",
            norm_weight_first,
            norm_eps,
        )
        return None
    if not _prmt_exact(w13_scale, w2_scale):
        logger.warning(
            "Muse OKC MoE: block scales outside positive normal E4M3; this layer keeps Marlin."
        )
        return None
    start_builds()
    device = w13.device
    _device_scratch(device)
    gs_gate = w13_global_scale[:, 0].float()
    # One global scale per GEMM1: gate's for gate and up; the up/gate ratio moves to GEMM2,
    # so the down-projection output is exact (Marlin instead lets the post-norm cancel it).
    gs_up_ratio = w13_global_scale[:, 1].float() / gs_gate
    weights = {
        "okc_w13": _repack(w13, w13_scale, _w13_rows(device)),
        "okc_w2": _repack(w2, w2_scale, torch.arange(HIDDEN_SIZE, device=device)),
        "okc_gs13": gs_gate.contiguous(),
        "okc_gs2": (w2_global_scale.float() * gs_up_ratio).contiguous(),
        "okc_norm_weight": _norm_weight_for_kernel(norm_weight),
        "okc_local_start": torch.tensor(
            [local_expert_offset], dtype=torch.int32, device=device
        ),
    }
    if _state["self_test"] is None:
        _state["self_test"] = _self_test(
            weights=weights,
            native=(w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale),
            norm_weight=norm_weight,
            local_expert_offset=local_expert_offset,
            num_experts=num_experts,
        )
        _times["self_test_done"] = time.monotonic()
        if not _state["self_test"]:
            return None
        _state["wide"] = _wide_self_test(
            weights=weights,
            native=(w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale),
            norm_weight=norm_weight,
            local_expert_offset=local_expert_offset,
            num_experts=num_experts,
        )
        # Large-T path (patch 05): gated by its own self-test; off means every T stays on the loop below.
        moe_prefill.pf_prepare(
            weights=weights,
            native=(w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale),
            norm_weight=norm_weight,
            local_expert_offset=local_expert_offset,
            num_experts=num_experts,
            rows13=_w13_rows(device),
            reference=_reference,
            loop_run=_run_loop,
        )
        if _state["wide"] is True:
            _share_wide_scratch(device)
        # Large-T path (patch 07): vjeux's fused prefill MoE on a per-call repack of this copy; off keeps 05 / 06.
        moe_vj.vj_prepare(
            weights=weights,
            native=(w13, w13_scale, w13_global_scale, w2, w2_scale, w2_global_scale),
            norm_weight=norm_weight,
            local_expert_offset=local_expert_offset,
            num_experts=num_experts,
            rows13=_w13_rows(device),
            reference=_reference,
            loop_run=_run_loop,
            **moe_prefill.pf_slabs(device),
        )
    return weights


# ----------------------------------------------------------------------------- forward


def run(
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
    """x: pre-expert-normed BF16 [T, 4096]; topk_ids [T, 8] global expert ids; topk_weights [T, 8].
    Returns BF16 [T, 4096]. CUDA-graph capturable: no host syncs, shapes depend only on T."""
    if moe_vj.vj_active(x.shape[0]):
        return moe_vj.vj_run(
            x=x, topk_ids=topk_ids, topk_weights=topk_weights, okc_w13=okc_w13, okc_w2=okc_w2,
            okc_gs13=okc_gs13, okc_gs2=okc_gs2, okc_norm_weight=okc_norm_weight, okc_local_start=okc_local_start,
        )  # fmt: skip
    if moe_prefill.pf_active(x.shape[0]):
        return moe_prefill.pf_run(
            x=x, topk_ids=topk_ids, topk_weights=topk_weights, okc_w13=okc_w13, okc_w2=okc_w2,
            okc_gs13=okc_gs13, okc_gs2=okc_gs2, okc_norm_weight=okc_norm_weight, okc_local_start=okc_local_start,
        )  # fmt: skip
    return _run_loop(
        x=x, topk_ids=topk_ids, topk_weights=topk_weights, okc_w13=okc_w13, okc_w2=okc_w2,
        okc_gs13=okc_gs13, okc_gs2=okc_gs2, okc_norm_weight=okc_norm_weight, okc_local_start=okc_local_start,
    )  # fmt: skip


def _run_loop(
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
    """The persistent kernel: one launch up to 384 tokens, then near-equal launches of <= 2048 tokens on the wide
    build (<= 384 each if the wide build is off)."""
    num_tokens = x.shape[0]
    out = torch.empty((num_tokens, HIDDEN_SIZE), dtype=torch.bfloat16, device=x.device)
    if num_tokens == 0:
        return out
    if x.dtype != torch.bfloat16 or x.shape[1] != HIDDEN_SIZE:
        raise ValueError(
            f"expected BF16 [T, {HIDDEN_SIZE}] activations, got {x.dtype} {x.shape}"
        )
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() % 16:
        ids = ids.clone()
    tw = topk_weights.to(torch.float32).contiguous()
    d = _dummy[x.device]
    # Kernel weight slots; the WGS builds read only 2, 5, 7, 12 and 13.
    w = [d, d, okc_gs13, d, d, okc_gs2, d, okc_norm_weight, d, d, d, d, okc_w13, okc_w2]
    grid = _num_sms[x.device]
    if num_tokens > _MAX_TOKENS_PER_LAUNCH and _state["wide"] is True:
        ext, scratch, cap = _ext("wide"), _wide_scratch[x.device], _WIDE_MAX_TOKENS
    else:
        variant = "main32" if num_tokens <= _MAIN32_MAX_TOKENS else "main"
        ext, scratch, cap = _ext(variant), _scratch[x.device], _MAX_TOKENS_PER_LAUNCH
    n_launch = -(-num_tokens // cap)
    for i in range(n_launch):
        m0 = num_tokens * i // n_launch
        m1 = num_tokens * (i + 1) // n_launch
        ext.okc_run(
            w, scratch, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1],
            okc_local_start, NUM_LOCAL_EXPERTS, grid,
        )  # fmt: skip
    return out


# ----------------------------------------------------------------------------- self-test


def _dequant(codes: torch.Tensor, scales: torch.Tensor, global_scale) -> torch.Tensor:
    grid = torch.tensor(_E2M1_VALUES, device=codes.device)
    r = codes.shape[0]
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(r, -1).long()
    v = grid[nib].view(r, -1, 16) * scales.float().unsqueeze(-1)
    return v.reshape(r, -1) * global_scale


def _reference(*, x, ids, tw, native, norm_weight, local_expert_offset) -> torch.Tensor:
    w13, w13_s, w13_gs, w2, w2_s, w2_gs = native
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    eff = norm_weight.to(torch.bfloat16).float()
    for e in torch.unique(ids).tolist():
        le = e - local_expert_offset
        if not 0 <= le < NUM_LOCAL_EXPERTS:
            continue
        tok, slot = (ids == e).nonzero(as_tuple=True)
        i = INTERMEDIATE_SIZE
        gate = _dequant(w13[le, :i], w13_s[le, :i], w13_gs[le, 0].float())
        up = _dequant(w13[le, i:], w13_s[le, i:], w13_gs[le, 1].float())
        xe = x[tok].float()
        inter = (torch.nn.functional.silu(xe @ gate.T) * (xe @ up.T)).to(torch.bfloat16)
        del gate, up
        y = inter.float() @ _dequant(w2[le], w2_s[le], w2_gs[le].float()).T
        y = y * eff
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + POST_NORM_EPS)
        out.index_add_(0, tok, y * tw[tok, slot].unsqueeze(1))
    return out


def _self_test(
    *, weights, native, norm_weight, local_expert_offset, num_experts
) -> bool:
    """Kernel vs a dequantized torch reference on the first layer; any failure disables the path."""
    try:
        device = native[0].device
        gen = torch.Generator(device=device).manual_seed(1234)
        lo = local_expert_offset
        for t in _SELF_TEST_TOKENS:
            x = torch.randn((t, HIDDEN_SIZE), generator=gen, device=device).to(
                torch.bfloat16
            )
            tok = torch.arange(t, device=device)
            # Slots 0-1 hit 8 local experts; slots 2-7 are non-local and must contribute nothing.
            local = torch.stack((lo + tok % 4, lo + 4 + tok % 4), 1)
            offset = (7 * tok[:, None] + torch.arange(6, device=device)) % (
                num_experts - NUM_LOCAL_EXPERTS
            )
            remote = (lo + NUM_LOCAL_EXPERTS + offset) % num_experts
            ids = torch.cat((local, remote), 1).to(torch.int32)
            tw = torch.rand((t, TOP_K), generator=gen, device=device) + 0.1
            tw = tw / tw.sum(-1, keepdim=True)
            got = run(x=x, topk_ids=ids, topk_weights=tw, **weights).float()
            ref = _reference(
                x=x, ids=ids, tw=tw, native=native, norm_weight=norm_weight,
                local_expert_offset=lo,
            )  # fmt: skip
            err = float((got - ref).norm() / ref.norm().clamp_min(1e-30))
            if not err < _SELF_TEST_REL_TOL:
                logger.warning(
                    "Muse OKC MoE self-test failed at T=%d (rel L2 %.3g); using Marlin.",
                    t,
                    err,
                )
                _times["why"] = f"rel L2 {err:.3g} at T={t}"
                return False
            logger.info("Muse OKC MoE self-test T=%d: rel L2 %.3g", t, err)
        # No route to a local expert (every id remote): the output must be exactly zero (main32 and main builds).
        for t in (8, 40):
            x = torch.randn((t, HIDDEN_SIZE), generator=gen, device=device).to(
                torch.bfloat16
            )
            tok = torch.arange(t, device=device)
            offset = (7 * tok[:, None] + torch.arange(TOP_K, device=device)) % (
                num_experts - NUM_LOCAL_EXPERTS
            )
            ids = ((lo + NUM_LOCAL_EXPERTS + offset) % num_experts).to(torch.int32)
            tw = torch.full((t, TOP_K), 1.0 / TOP_K, device=device)
            got = run(x=x, topk_ids=ids, topk_weights=tw, **weights)
            if not bool((got == 0).all()):
                logger.warning(
                    "Muse OKC MoE self-test failed at T=%d with no local route "
                    "(nonzero output); using Marlin.",
                    t,
                )
                _times["why"] = f"nonzero output with no local route at T={t}"
                return False
        torch.cuda.synchronize(device)
        return True
    except Exception as exc:  # build or launch failure: keep serving on Marlin
        logger.warning(
            "Muse OKC MoE unavailable (%s: %s); using Marlin.",
            type(exc).__name__,
            str(exc)[:2000],
        )
        msg = str(exc)
        lines = msg.splitlines()
        first_error = next((ln for ln in lines if "error:" in ln.lower()), lines[-1] if lines else "")
        _times["why"] = f"{type(exc).__name__}: {msg[:120]!r} first error line: {first_error[:200]!r}"
        return False


def _wide_cases(t: int, kind: str, lo: int, num_experts: int, device: torch.device) -> torch.Tensor:
    """topk ids [t, 8]: "pair" = slots 0-1 on 8 hot local experts (others remote), "four" = 4 local slots spread over
    all 32, "full" = all 8 slots local (EMAX routes: the most jobs), "remote" = no local route."""
    tok = torch.arange(t, device=device)[:, None]
    n_remote = num_experts - NUM_LOCAL_EXPERTS
    nloc = {"pair": 2, "four": 4, "full": 8, "remote": 0}[kind]
    if kind == "pair":
        local = torch.cat((lo + tok % 4, lo + 4 + tok % 4), 1)
    else:
        step = NUM_LOCAL_EXPERTS // max(nloc, 1)
        local = lo + (tok + step * torch.arange(nloc, device=device)) % NUM_LOCAL_EXPERTS
    remote = lo + NUM_LOCAL_EXPERTS + (7 * tok + torch.arange(TOP_K - nloc, device=device)) % n_remote
    return torch.cat((local, remote % num_experts), 1).to(torch.int32).contiguous()


# (tokens, routing): one launch, the EMAX bound, two launches, and an all-remote launch.
_WIDE_SELF_TEST = ((400, "pair"), (1500, "four"), (2048, "full"), (2100, "pair"), (600, "remote"))


def _wide_self_test(*, weights, native, norm_weight, local_expert_offset, num_experts) -> bool:
    """The wide build vs the dequantized reference; any failure keeps the 384-token loop for every T."""
    if not _wide_enabled() or "wide" not in _builds:
        return False
    device = native[0].device
    try:
        _device_wide_scratch(device)
        _state["wide"] = True  # route this test's launches of 385+ tokens to the wide build
        gen = torch.Generator(device=device).manual_seed(4321)
        for t, kind in _WIDE_SELF_TEST:
            x = torch.randn((t, HIDDEN_SIZE), generator=gen, device=device).to(torch.bfloat16)
            ids = _wide_cases(t, kind, local_expert_offset, num_experts, device)
            tw = torch.rand((t, TOP_K), generator=gen, device=device) + 0.1
            tw = tw / tw.sum(-1, keepdim=True)
            got = run(x=x, topk_ids=ids, topk_weights=tw, **weights).float()
            if kind == "remote":
                ok, err = bool((got == 0).all()), 0.0
            else:
                ref = _reference(
                    x=x, ids=ids, tw=tw, native=native, norm_weight=norm_weight,
                    local_expert_offset=local_expert_offset,
                )  # fmt: skip
                err = float((got - ref).norm() / ref.norm().clamp_min(1e-30))
                ok = err < _SELF_TEST_REL_TOL
                del ref
            if not ok:
                logger.warning(
                    "Muse OKC MoE wide self-test failed at T=%d (%s, rel L2 %.3g); prefill keeps the 384-token loop.",
                    t, kind, err,
                )  # fmt: skip
                _drop_wide(device)
                return False
            logger.info("Muse OKC MoE wide self-test T=%d (%s): rel L2 %.3g", t, kind, err)
        torch.cuda.synchronize(device)
        return True
    except Exception as exc:  # build or launch failure: keep the 384-token loop
        logger.warning(
            "Muse OKC MoE wide build unavailable (%s: %s); prefill keeps the 384-token loop.",
            type(exc).__name__,
            str(exc)[:2000],
        )
        _drop_wide(device)
        return False


def _share_wide_scratch(device: torch.device) -> None:
    """Put the wide build's BF16 scratch (inter / xA / xB, 441 MB) inside patch 05's slab when 05 is on: within a
    launch every row is written before it is read (xA / xB pad rows only feed discarded columns), and both run in
    stream order on the forward stream, never in the same MoE call."""
    slab = moe_prefill.pf_slab(device)
    own = _wide_scratch[device][2]
    if slab is None or slab.numel() < own.numel():
        return
    shared = slab.view(-1)[: own.numel()]
    shared.zero_()
    _wide_scratch[device][2] = shared
    logger.info("Muse OKC MoE wide build: BF16 scratch (%d MiB) shares the prefill slab.", own.numel() * 2 >> 20)


def _drop_wide(device: torch.device) -> None:
    _state["wide"] = False
    _wide_scratch.pop(device, None)
