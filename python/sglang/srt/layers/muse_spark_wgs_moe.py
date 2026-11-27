# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
# Derived from alygg77/okc-muse-spark-kernels, kernels/muse_decode_layer.py at commit 6cae49a
# (https://github.com/alygg77/okc-muse-spark-kernels), Copyright 2026 alygg77, Apache License 2.0, whose header reads:
#   Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
#   Submitted by alygg77 under the Apache License 2.0 with this notice retained.
"""NVFP4 routed experts for Muse Spark on SM90: one persistent kernel per launch, one resident weight copy per layer.

The kernel (kernels/jit/csrc/muse_spark/nvfp4_wgs_moe.cuh) runs a layer's local experts on bf16 activations with the
NVFP4 weights dequantized in registers: routing, GEMM1 + SwiGLU, GEMM2 + the weight-first post-expert RMSNorm and the
weighted sum per token, on RS-wgmma with stream-K work splitting. Compared with the upstream kernel this tree keeps the
WGS path only, takes the expert count from the weights, bounds every flag wait with a trap, launches cooperatively and
checks every tensor in the launcher; the launch plan below says which of three builds a launch runs.

The builds go through torch's load_inline with exactly the flags in _cuda_cflags, the flags the kernel's numerics were
checked under (no fast math). SGLang's in-tree load_jit compiles with its own defaults (-std=c++20, -O3,
--expt-relaxed-constexpr, and no fast math unless an op asks for it) and should give the same code; that path is not
validated here, so moving the builds to load_jit is a follow-up for the maintainers. Workspace: main's and big's scratch
are allocated once per device and kept for the process (the sizes follow _scratch and _big_scratch; warmup logs them in MB).
"""

from __future__ import annotations

import hashlib
import logging
import pathlib
import threading
import time

import msgspec
import torch
from torch.utils.cpp_extension import load_inline

logger = logging.getLogger(__name__)

HD = 4096  # the experts' hidden and intermediate size
NORM_EPS = 1e-8  # the post-expert norm's eps (MuseSpark1xConfig.post_norm_eps): supported() reads it off the layer
_NORM_EPS_DEFINE = "-DWGS_NORM_EPSF=1e-8f"
assert float(_NORM_EPS_DEFINE.rsplit("=", 1)[1].rstrip("f")) == NORM_EPS
_KERNEL = pathlib.Path(__file__).resolve().parents[2] / "kernels" / "jit" / "csrc" / "muse_spark" / "nvfp4_wgs_moe.cuh"
_CPP_SRC = """
#include <torch/extension.h>
void wgs_run(torch::Tensor wA, torch::Tensor wB, torch::Tensor gsA, torch::Tensor gsB, torch::Tensor normw,
             std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids, torch::Tensor tw, torch::Tensor out,
             int64_t lo, int64_t nloc, int64_t grid);
"""


class _LaunchPlan(msgspec.Struct, frozen=True):
    """Which build a launch runs and how many tokens it takes.

    Three builds of the kernel differ in compile-time constants only: b4 (a column-parallel final pass for the smallest
    launches), main, and big (its routing tables are split per CTA share, so a launch holds 3072 tokens). The crossovers
    were measured on an H200 (132 SMs): b4 wins up to 32 tokens, main up to 384, big above; main at 384 is faster than
    big at 384. Big assumes a grid of 100 to 159 CTAs, one per SM at about 220 KB of shared memory each (its share
    tables and fix-up slots are sized for it); outside that range T > mmax runs on main in slices of mmax tokens.
    The per-stage cost tables the stream-K split uses live in the kernel file beside their use (WGS_CA, WGS_CB).
    """

    b4_max: int = 32  # tokens up to which a launch runs the b4 build
    mmax: int = 384  # tokens per launch of main (its job table and the first scratch are sized for it)
    big_s: int = 3072  # tokens per launch of big
    bigm: int = 64  # tokens from which a launch runs the fully inlined kernel instance (b4 and main)
    big_grid: tuple[int, int] = (100, 160)  # [lowest, highest + 1) grid the big build runs on


_PLAN = _LaunchPlan()
_JOBS_MIN = 136  # the fix-up area holds done flags for at least this many jobs (the kernel's WGS_FIXF)


def _jmax(emax: int) -> int:
    return 32 + emax // 64 + 8  # the kernel's JMAX: jobs a launch of emax routes can hold


def _xrows(emax: int) -> int:
    return emax + 8 * _jmax(emax)  # the kernel's WGS_XROWS: padded x rows of all jobs


def _fixf(emax: int) -> int:
    return 2 * 160 * 4 * 4096 + 2 * 160 * 4 + max(_jmax(emax), _JOBS_MIN) * 16  # the kernel's WGS_FIXF


class WgsWeights(msgspec.Struct, frozen=True):
    """One layer's local experts as the kernel reads them (build_weights); every field is a registered buffer of the layer."""

    wA: torch.Tensor  # uint8, the gate / up WGS copy: [expert][256-row unit][stage][warpgroup][9216 B]
    wB: torch.Tensor  # uint8, the down WGS copy
    gsA: torch.Tensor  # f32 [E], the gate's global scale per expert
    gsB: torch.Tensor  # f32 [E], the down global scale per expert
    normw: torch.Tensor  # bf16 [HD], the post-expert norm's raw weight (the kernel applies 1 + w); set_norm_weight fills it


_EXTS = {}
_DEVICES = {}
_READY = {}
_READY_LOCK = threading.Lock()
_PLANS = {}


def _cuda_cflags(key: str) -> list[str]:
    """The build's nvcc flags: b4, main or big."""
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", _NORM_EPS_DEFINE, f"-DWGS_BIGM={_PLAN.bigm}"]
    if key == "b4":
        flags.append("-DWGS_B4FIN=1")
    if key == "big":
        flags.append(f"-DWGS_MMAX={_PLAN.big_s}")
    return flags


def _ext(key: str):
    """One build, compiled once per process under SGLang's JIT cache root."""
    if key not in _EXTS:
        from sglang.kernels.jit.utils.compile.cache import cache_root

        src = _KERNEL.read_text(encoding="utf-8")
        flags = _cuda_cflags(key)
        tag = hashlib.sha256((_CPP_SRC + src + repr(flags)).encode()).hexdigest()[:16]
        name = f"muse_spark_wgs_moe_{key}_{tag}"
        build_dir = cache_root() / "muse_spark_wgs_moe" / name
        build_dir.mkdir(parents=True, exist_ok=True)
        _EXTS[key] = load_inline(
            name=name,
            cpp_sources=_CPP_SRC,
            cuda_sources=src,
            functions=["wgs_run"],
            extra_cuda_cflags=flags,
            build_directory=str(build_dir),
            verbose=False,
        )
    return _EXTS[key]


def _build_all() -> None:
    """Every build in its own thread; a failed one is logged and stays out of _EXTS."""

    def one(key):
        try:
            _ext(key)
        except Exception:
            logger.exception("wgs_moe build %s failed", key)

    threads = [threading.Thread(target=one, args=(key,), daemon=True) for key in ("b4", "main", "big")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def _scratch(device, emax: int) -> list[torch.Tensor]:
    """The kernel's three scratch tensors for launches of emax routes: counters and flags, ss and ybuf with the fix-up area, xA and xB."""
    return [
        torch.zeros(8 + 1024 + emax, dtype=torch.int32, device=device),
        torch.zeros(emax + emax * HD + _fixf(emax), dtype=torch.float32, device=device),
        torch.zeros(2 * _xrows(emax) * HD, dtype=torch.bfloat16, device=device),
    ]


def _big_scratch(device, grid: int):
    """Big's scratch, or None (logged) when big stays off: T > mmax then runs on main in slices of mmax tokens."""
    if "big" not in _EXTS:
        logger.error("wgs_moe big off: its build failed")
        return None
    if not _PLAN.big_grid[0] <= grid < _PLAN.big_grid[1]:
        logger.warning("wgs_moe big off: grid %d outside [%d, %d)", grid, *_PLAN.big_grid)
        return None
    try:
        return _scratch(device, _PLAN.big_s * 8)
    except torch.cuda.OutOfMemoryError:
        logger.exception("wgs_moe big off: no memory for its scratch")
        return None


def _device_state(device):
    """(main's scratch, big's or None, the grid) per process and device: every layer shares them, launches run one after another on one stream."""
    key = torch.device(device).index
    if key not in _DEVICES:
        grid = torch.cuda.get_device_properties(device).multi_processor_count
        _DEVICES[key] = (_scratch(device, _PLAN.mmax * 8), _big_scratch(device, grid), grid)
    return _DEVICES[key]


def _megabytes(tensors) -> float:
    return sum(t.numel() * t.element_size() for t in tensors or ()) / 1e6


def _warm(device) -> bool:
    started = time.monotonic()
    _build_all()
    if "b4" not in _EXTS or "main" not in _EXTS:
        logger.error("wgs_moe off: only %s of b4, main, big built", sorted(_EXTS))
        return False
    try:
        # a tensor kept for good and carved out of a free segment holds the rest of that segment back from the KV pool
        torch.cuda.empty_cache()
        scratch, big_scratch, grid = _device_state(device)
    except Exception:
        logger.exception("wgs_moe off: the scratch failed")
        return False
    logger.info(
        "wgs_moe ready on %s: builds %s, big launch size %s, grid %d, scratch %.1f MB, big scratch %.1f MB, %.1f s",
        device, sorted(_EXTS), _PLAN.big_s if big_scratch is not None else "off", grid,
        _megabytes(scratch), _megabytes(big_scratch), time.monotonic() - started,
    )
    return True


def warmup(device) -> bool:
    """Builds and scratch once per process and device, before any weight is repacked or any CUDA graph captured; False leaves the model on Marlin."""
    key = torch.device(device).index
    with _READY_LOCK:
        if key not in _READY:
            _READY[key] = _warm(device)
        return _READY[key]


def supported(layer) -> bool:
    """Whether the layer's experts are what this kernel takes; False leaves the layer on Marlin, logged.

    That is 32 local experts of HD x HD with 8 routes, the weights and scales as create_weights registers them, the
    weight-first post-expert norm at NORM_EPS, SM90, block scales the decode can read with its PRMT trick (every byte
    a positive normal, 0x08..0x7E), and the builds ready.
    """
    reason = _unsupported(layer)
    if reason is None:
        return True
    logger.warning("wgs_moe layer stays on Marlin: %s", reason)
    return False


def _unsupported(layer):
    """The reason the layer stays on Marlin, or None. Read before any weight is repacked: a False costs nothing."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale

    E, H = getattr(layer, "num_local_experts", None), getattr(layer, "hidden_size", None)
    I, K = getattr(layer, "intermediate_size_per_partition", None), getattr(layer, "top_k", None)
    if not (isinstance(E, int) and 1 <= E <= 32) or (H, I, K) != (HD, HD, 8):
        return f"the kernel takes 1 to 32 local experts of {HD} x {HD} with 8 routes, not {E} of {H} x {I} with {K}"
    if not isinstance(getattr(layer, "local_expert_offset", None), int):
        return "local_expert_offset is not an int"
    for name, shapes, dtype in (
        ("gate_up_proj", ((E, 2 * I, H // 2),), torch.uint8),
        ("down_proj", ((E, H, I // 2),), torch.uint8),
        ("gate_up_proj_weight_scale", ((E, 2 * I, H // 16),), torch.float8_e4m3fn),
        ("down_proj_weight_scale", ((E, H, I // 16),), torch.float8_e4m3fn),
        ("gate_up_proj_weight_scale_2", ((E, 2), (E,)), torch.float32),
        ("down_proj_weight_scale_2", ((E,),), torch.float32),
    ):
        t = getattr(layer, name, None)
        if not isinstance(t, torch.Tensor) or tuple(t.shape) not in shapes or t.dtype != dtype:
            got = f"{t.dtype} of {tuple(t.shape)}" if isinstance(t, torch.Tensor) else repr(t)
            return f"{name} is {got}, not {dtype} of {shapes[0]}"
    norm = getattr(layer, "post_expert_norm", None)
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale) or norm.eps != NORM_EPS or norm.hidden_size != HD:
        return f"the post-expert norm is not a MuseSpark1xRMSNormWithInputScale of {HD} at eps {NORM_EPS}"
    w13_sf, w2_sf = layer.gate_up_proj_weight_scale, layer.down_proj_weight_scale
    if torch.cuda.get_device_capability(w13_sf.device)[0] != 9:
        return "the GPU is not SM90"
    if not _scales_prmt_exact(w13_sf, w2_sf):
        return "its block scales fail the PRMT check"
    if not warmup(w13_sf.device):
        return "the builds or the scratch failed"
    return None


def _scales_prmt_exact(*sfs) -> bool:
    """Every E4M3 block-scale byte a positive normal (0x08..0x7E): what the kernel's one-PRMT scale decode is exact for."""
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True


# ---------------------------------------------------------------------------------------------------------------------
# The weight layout. The kernel's dq4 reads a 32-bit word of 8 E2M1 codes into four bf16x2 A-fragment registers, each
# two shifted copies of the word XORed and masked (_dq4_regs mirrors it). dq4 is linear over GF(2) and invertible on
# the 32 bits the masks keep, so _stored_bits gives, for every code bit, the stored-word mask that decodes to that bit
# alone, and a word is the XOR of its set code bits' masks. Inside every 256-K stage the K order is permuted
# (_kperm_src) so that one 8-byte load per stage gives a lane its four scale pairs.
# ---------------------------------------------------------------------------------------------------------------------
_DQ4_MASK = 0x81C081C0
_OUT_BIT = {0: 6, 1: 7, 2: 8, 3: 15}  # E2M1 code bit -> its bit in each bf16 half of a register (plus 16 for the up half)


def _dq4_regs(q):
    """The kernel's dq4 on 32-bit words (Python ints or int64 tensors) -> (r0, r1, r2, r3)."""
    q = q & 0xFFFFFFFF
    s = ((q << 8) | (q >> 24)) & 0xFFFFFFFF
    return q & _DQ4_MASK, (s << 4) & _DQ4_MASK, (s ^ (q << 2)) & _DQ4_MASK, (s ^ (q << 6)) & _DQ4_MASK


def _stored_bits():
    """(register R, up / gate, code bit) -> the stored-word mask whose dq4 is that one output bit and nothing else."""
    keys = [(R, up, b) for R in range(4) for up in range(2) for b in _OUT_BIT]
    # row i: (the output bits stored bit i decodes to, as a vector over keys; the stored word that gives them)
    rows = []
    for i in range(32):
        regs = _dq4_regs(1 << i)
        rows.append([sum(((regs[R] >> (_OUT_BIT[b] + 16 * up)) & 1) << j for j, (R, up, b) in enumerate(keys)), 1 << i])
    for j in range(32):  # Gauss-Jordan over GF(2)
        p = next(i for i in range(j, 32) if rows[i][0] >> j & 1)
        rows[j], rows[p] = rows[p], rows[j]
        for i in range(32):
            if i != j and rows[i][0] >> j & 1:
                rows[i][0] ^= rows[j][0]
                rows[i][1] ^= rows[j][1]
    assert all(rows[j][0] == 1 << j for j in range(32))
    return {k: rows[j][1] for j, k in enumerate(keys)}


_BITS = _stored_bits()


def _kperm_src():
    """Stage position p -> stage column k. p = 16 s + c (k16 step s = 4 lg + j, fragment column c of lane t = (c >> 1) & 3,
    i = (c & 1) | ((c >> 3) << 1)); k = 16 (4 t + j) + 4 lg + i, so lane t's columns of step j in all four load groups
    are exactly scale block 4 t + j."""
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k


def _kperm_codes(codes):
    """codes uint8 [R, K/2] (low nibble first) -> the same codes with K permuted inside every 256-K stage."""
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()


def _pack_codes_nat(codes, rows):
    """Codes of `rows` as the kernel's 32-bit words in the natural mma k order inside each 16-k step:
    word (rb, w, c, g, t, s) holds k = 64c + 16s + 8q + 2t + e of rows g (h=0) / g+8 (h=1)."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)  # [R, K]
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)  # rb, h, g, w, c, s, q, t, e
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)  # rb, w, c, g, t, s, h, q, e
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            code = n[..., h, q, up]
            for b in range(4):
                word ^= ((code >> b) & 1) * _BITS[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _kperm_rows(rowsA):
    """Gate/up row order whose 16-row block r16, lane g holds inter column colmap(P), P = 8 r16 + g, where
    colmap(P) = 256 (P >> 8) + _kperm_src()[P & 255] is the column phase B reads at K position P (the phase-A
    epilogue then stores at its usual position)."""
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack((gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1).reshape(-1)


def _wgs_copy(codes, sf, rows):
    """One expert's WGS copy: [256-row unit][stage (16)][warpgroup q (4)][9216 B]. Warpgroup q owns rows 64q..64q+63 of
    the unit; stage st holds k16 steps st*16 + (0..15): codes [grp (4)][warp (4)][lane (32)][4 words] (word (grp, j) =
    k16 step st*16 + grp*4 + j, natural mma k order), then scales [grp][warp][g][j][h]."""
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)  # rb16, w8, c8, g, t, s
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)  # rb16, k16 step (w8, c8, s), lane (g, t)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)  # ub, q, warp, st, grp, j, lane
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # ub, st, q, grp, warp, lane, j
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)  # [R, 256]: one byte per row per 16 K
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)  # ub, q, warp, h, g, st, t, j (block 16 st + 4 t + j)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)  # ub, st, q, warp, g, t, j, h
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def build_weights(w13, w13_sf, w13_gs, w2, w2_sf, w2_gs) -> WgsWeights:
    """One layer's local experts -> the kernel's weights, with only the WGS copies resident.

    w13 uint8 [E, 2 I, H / 2] (gate rows, then up rows; E2M1 low nibble first), w13_sf fp8 [E, 2 I, H / 16],
    w13_gs f32 [E] (the gate's global scale: the post-expert norm cancels the up scale's constant gain, as on Marlin),
    w2 uint8 [E, H, I / 2], w2_sf fp8 [E, H, I / 16], w2_gs f32 [E]; I = H = 4096, E = 32 (supported() checked them).
    The norm weight is set by set_norm_weight before the first call.
    """
    dev = w13.device
    # wB's 288 MiB fits the previous layer's freed 512 MiB of w13 codes, and the other 224 MiB could then never be
    # returned: KV is sized from free device memory
    torch.cuda.empty_cache()
    E, I = w13.shape[0], w13.shape[1] // 2
    rb, g = torch.arange(I // 8, device=dev), torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(HD, device=dev)
    kA = _kperm_rows(rowsA)
    wA = torch.cat([_wgs_copy(w13[e].view(torch.uint8), w13_sf[e], kA) for e in range(E)])
    wB = torch.cat([_wgs_copy(w2[e].view(torch.uint8), w2_sf[e], rowsB) for e in range(E)])
    normw = torch.zeros(HD, dtype=torch.bfloat16, device=dev)
    logger.info("wgs_moe ready: layer repacked (allocated %.2f GiB, reserved %.2f GiB)",
                torch.cuda.memory_allocated(dev) / 2**30, torch.cuda.memory_reserved(dev) / 2**30)
    return WgsWeights(wA=wA, wB=wB, gsA=w13_gs.float().contiguous(), gsB=w2_gs.float().contiguous(), normw=normw)


def buffers(w: WgsWeights) -> list[tuple[str, torch.Tensor]]:
    """(name, tensor) of every weight, for the layer to register as non-persistent buffers: they move with the layer and stay out of its state_dict."""
    return [("wgs_wA", w.wA), ("wgs_wB", w.wB), ("wgs_gsA", w.gsA), ("wgs_gsB", w.gsB), ("wgs_normw", w.normw)]


def set_norm_weight(w: WgsWeights, norm_weight: torch.Tensor) -> None:
    """The post-expert RMSNorm's raw weight (the kernel applies 1 + w), copied into the layer's wgs_normw buffer as bf16."""
    w.normw.copy_(norm_weight.detach().to(torch.bfloat16))


def _launch_key(M: int) -> str:
    """The build a launch of M tokens runs."""
    return "b4" if M <= _PLAN.b4_max else ("main" if M <= _PLAN.mmax else "big")


def _launches(T: int, big_on: bool) -> list[tuple[int, int, str]]:
    """[(m0, m1, build)] tiling [0, T), on shape only: one launch up to mmax tokens; above, slices of big_s, or of mmax with big off."""
    S = _PLAN.big_s if big_on and T > _PLAN.mmax else _PLAN.mmax
    return [(m0, min(T, m0 + S), _launch_key(min(T, m0 + S) - m0)) for m0 in range(0, T, S)]


def _plan(T: int, big_on: bool) -> list[tuple[int, int, str]]:
    """The launches at T, logged the first time: a captured graph replays what this line says, and Python doesn't run in a replay."""
    if (T, big_on) not in _PLANS:
        _PLANS[T, big_on] = _launches(T, big_on)
        logger.info("wgs_moe T=%d launches %s", T, " ".join(f"{key}:{m1 - m0}" for m0, m1, key in _PLANS[T, big_on]))
    return _PLANS[T, big_on]


def _run_launches(w: WgsWeights, x, lids, tw, out, plan, state, nloc: int) -> None:
    scratch, big_scratch, grid = state
    for m0, m1, key in plan:
        _EXTS[key].wgs_run(w.wA, w.wB, w.gsA, w.gsB, w.normw, big_scratch if key == "big" else scratch,
                           x[m0:m1], lids[m0:m1], tw[m0:m1], out[m0:m1], 0, nloc, grid)


def forward(w: WgsWeights, x, topk_ids, topk_weights, local_start: int) -> torch.Tensor:
    """x bf16 [T, HD] (pre-expert-normed), topk_ids int [T, 8] (global ids), topk_weights f32 [T, 8] (normalised)
    -> bf16 [T, HD]: sum over this rank's routes of weight * rmsnorm((1 + w) * expert(x)), eps NORM_EPS; 0 for a token
    with no local route."""
    T = x.shape[0]
    out = torch.empty((T, HD), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out
    nloc = w.gsA.shape[0]  # this rank's expert count, from the weights (one gate global scale per local expert)
    lids = topk_ids.to(torch.int32) - local_start
    lids = torch.where((lids >= 0) & (lids < nloc), lids, torch.full_like(lids, -1)).contiguous()
    state = _device_state(x.device)
    _run_launches(w=w, x=x.contiguous(), lids=lids, tw=topk_weights.to(torch.float32).contiguous(), out=out,
                  plan=_plan(T=T, big_on=state[1] is not None), state=state, nloc=nloc)
    return out
