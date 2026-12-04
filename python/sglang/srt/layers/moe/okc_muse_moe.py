"""Muse NVFP4 routed experts on the OKC kernel (W4A16, post-expert norm and top-k sum fused).

Replaces the Marlin runner of ``MuseSpark1xFp4Experts`` on Hopper. The expert weights are
repacked ONCE, at ``process_weights_after_loading``, from the checkpoint's NVFP4 tensors into
the kernel's layout (a bit/byte permutation, never a requantization) and the originals are
freed, so a layer holds a single copy. ``forward(hidden_states, topk_ids, topk_weights)``
returns what ``_forward_marlin`` returns after the pre-expert norm: for each token the sum
over its local routes of ``w * rmsnorm(expert(x) * norm_weight)``, BF16 [T, H].

Any token count runs on the kernel (T <= 32: the S32 build, else MAIN, in chunks of 384
tokens). A layer the kernel cannot represent exactly (subnormal block scales, another eps or
norm form, other shapes) keeps the stock Marlin path. SGLANG_ENABLE_MUSE_SPARK_OKC_MOE=0 disables.

Build: the two extensions compile in a background thread started at create_weights, so the
~110 s nvcc time overlaps checkpoint loading. torch's per-extension build lock (FileBaton in
the build dir) lets one rank per node compile; the others wait and import the same .so.

Provenance: the kernel is team vjeux's muse_moe_w4a16 v216x (github.com/vjeux/okc-2026,
Apache License 2.0, https://www.apache.org/licenses/LICENSE-2.0) with team josemiguel's
modifications (moe/work/tour_M1/o1d.py), stripped to the two builds used here.
"""

from __future__ import annotations

import hashlib
import logging
import os
import threading
from typing import Optional

import torch

logger = logging.getLogger(__name__)

_HERE = os.path.dirname(os.path.abspath(__file__))
_CU = os.path.join(_HERE, "okc_muse_moe.cu")

CPP_SRC = r"""
#include <torch/extension.h>
void okc_run(std::vector<torch::Tensor> w, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor ids,
             torch::Tensor tw, torch::Tensor out, int64_t lo, int64_t nloc, int64_t grid);
void okc_set_pdl(int64_t on);
"""

_COMMON = ("-DOKC_NS=3", "-DOKC_FNST=4", "-DOKC_NSF=3", "-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0",
           "-DOKC_WGS=1", "-DOKC_I1FIN=1", "-DOKC_DQ8=1", "-DOKC_S1=1", "-DOKC_M3P=1")
_TAIL = ("-DOKC_PRMTSC=1", "-DOKC_DQ7=1", "-DOKC_DQ8S=1", "-DOKC_WGSKP=1")
BUILDS = {
    "main": _COMMON + ("-DOKC_M18LF=3", "-DOKC_WGSTAB=3", "-DOKC_B1=1") + _TAIL,
    "s32": _COMMON + ("-DOKC_FT_T=32", "-DOKC_WGSREORD=0", "-DOKC_M18LF=3", "-DOKC_M20LA=1") + _TAIL
    + ("-DOKC_WGSKPL=2",),
}
S32_MAX_M = 32
MMAX = 384  # tokens per launch (the kernel's shared-memory routing tables)
EMAX = MMAX * 8
JMAX = 32 + EMAX // 64 + 8
WGS_FIXF = 2 * 160 * 4 * 4096 + 2 * 160 * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)
CTRL_INTS = 8 + 1024 + EMAX + 2 * 160 * 4 + 136 * 16 + 2 * 160
HD = ID = 4096
POST_NORM_EPS = 1e-8

_EXTS = {}
_SCRATCH = {}
_BUILD_LOCK = threading.Lock()
_PREBUILD = {"thread": None, "error": None}


def enabled() -> bool:
    from sglang.srt.environ import envs

    if not envs.SGLANG_ENABLE_MUSE_SPARK_OKC_MOE.get():
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0) and os.path.exists(_CU)


def _ext(build: str):
    with _BUILD_LOCK:
        return _ext_locked(build)


def _ext_locked(build: str):
    if build not in _EXTS:
        from torch.utils.cpp_extension import load_inline

        src = open(_CU).read()
        flags = BUILDS[build]
        tag = hashlib.sha256((src + CPP_SRC + " ".join(flags)).encode()).hexdigest()[:10]
        _EXTS[build] = load_inline(
            name=f"okc_p1_moe_{build}_{tag}",
            cpp_sources=CPP_SRC,
            cuda_sources=src,
            functions=["okc_run", "okc_set_pdl"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", *flags],
            verbose=False,
        )
        _EXTS[build].okc_set_pdl(0)
    return _EXTS[build]


def build_all() -> None:
    t = _PREBUILD["thread"]
    if t is not None:
        t.join()
    for b in BUILDS:
        _ext(b)


def _prebuild_main() -> None:
    try:
        for b in BUILDS:
            _ext(b)
    except Exception as e:  # noqa: BLE001
        _PREBUILD["error"] = e


def prebuild_async() -> None:
    """Start compiling both builds once per process (idempotent); build_all() joins it."""
    if _PREBUILD["thread"] is not None or not enabled():
        return
    t = threading.Thread(target=_prebuild_main, name="okc-moe-build", daemon=True)
    _PREBUILD["thread"] = t
    t.start()


def _scratch(dev: torch.device):
    """Kernel scratch, shared by every layer on the device (layers run one after another on one stream).
    Zero at rest: the control area and the stream-K fixups are restored by each call."""
    key = (dev.type, dev.index)
    if key not in _SCRATCH:
        _SCRATCH[key] = [
            torch.zeros(CTRL_INTS, dtype=torch.int32, device=dev),
            torch.zeros(EMAX + EMAX * HD + WGS_FIXF, dtype=torch.float32, device=dev),
            torch.zeros((EMAX + 2 * WGS_XROWS) * HD, dtype=torch.bfloat16, device=dev),
        ]
    return _SCRATCH[key]


# ----------------------------------------------------------------------------------------- weight layout
_REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]


def _stored_pos8():
    """DQ8 bit layout: source bit of output bit o of register R (r0 o, r1 o-10, r2 o-13, r3 o-3/-3/-8/-14)."""
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                d = (0, -10, -13, (-3, -3, -8, -14)[b])[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_POS8 = _stored_pos8()


def _pack_codes(codes, rows):
    """codes uint8 [R0, K/2] (one expert), rows: row order. int32 words [rb][w][c][g][t][s]."""
    c = codes.index_select(0, rows)
    R = c.shape[0]
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(R, -1)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 4, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
    word = torch.zeros(n.shape[:-2], dtype=torch.int64, device=codes.device)
    for Rg, (h, j0) in enumerate(_REG_HJ):
        for up in range(2):
            code = n[..., h, j0 + up]
            for b in range(4):
                word |= ((code >> b) & 1) << _POS8[(Rg, up, b)]
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)


def _xbc_rows(I, dev):
    """w13 row order: 16-row block r16 holds the gate / up rows of logical columns KPinv(8 r16 + g)."""
    kp = [((kl >> 2) & 3) * 16 + (kl >> 4) * 2 + (kl & 1) + ((kl >> 1) & 1) * 8 for kl in range(64)]
    inv = [0] * 64
    for kl, pp in enumerate(kp):
        inv[pp] = kl
    inv_t = torch.tensor(inv, dtype=torch.long, device=dev)
    pcols = torch.arange(I, device=dev).view(I // 8, 8)
    logical = (pcols & ~63) + inv_t[pcols & 63]
    return torch.stack((logical, I + logical), 1).reshape(-1)


def _wgs_copy(codes, sf, rows):
    """[256-row unit][stage (16)][warpgroup (4)][8 KB codes + 1 KB scales] (the kernel's WGS / KP / DQ8 layout)."""
    wn = _pack_codes(codes, rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4).permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32).permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4).permute(0, 5, 1, 2, 4, 7, 6, 3).contiguous().view(nub, 16, 4, 1024)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)


def _sanitize(codes, sf):
    """Make every block-scale byte a positive normal E4M3 (0x08..0x7E), which the kernel's PRMT scale decode needs,
    without changing any weight value: zero scales -> scale 0x08 and zero codes; negative scales -> positive scale
    and every code's sign flipped. Returns (codes, sf) or None when a subnormal / NaN scale makes it inexact."""
    b = sf.view(torch.uint8)
    mag = b & 0x7F
    if bool(((mag >= 0x01) & (mag <= 0x07)).any()) or bool((mag == 0x7F).any()):
        return None
    zero = mag == 0
    neg = (b & 0x80).bool() & ~zero
    if not bool(zero.any()) and not bool(neg.any()):
        return codes, sf
    rows, kb = sf.shape[-2], sf.shape[-1]
    c = codes.view(rows, kb, 8)
    c = torch.where(zero.unsqueeze(-1), torch.zeros_like(c), c)
    c = torch.where(neg.unsqueeze(-1), c ^ 0x88, c)
    nb = torch.where(zero, torch.full_like(b, 0x08), mag)
    return c.reshape(codes.shape).contiguous(), nb.view(torch.float8_e4m3fn).contiguous()


class OkcMuseMoE:
    """One layer's local experts in the kernel layout. forward() is CUDA-graph capturable."""

    def __init__(self, wA, wB, gsA, gsB, normw, lo, nloc):
        dev = wA.device
        self.lo, self.nloc = int(lo), int(nloc)
        dummy = torch.zeros(16, dtype=torch.int32, device=dev)  # copies the WGS builds never read
        self.w = [dummy, dummy, gsA, dummy, dummy, gsB, dummy, normw, dummy, dummy, dummy, dummy, wA, wB]
        self.grid = torch.cuda.get_device_properties(dev).multi_processor_count
        self.scratch = _scratch(dev)

    @classmethod
    def from_nvfp4(cls, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, norm_weight, lo, *, free_inputs=False):
        """w13 uint8 [n, 2I, H/2] (gate rows then up rows), w13_sf fp8 [n, 2I, H/16], w13_gs fp32 [n] or [n, 2] (the
        gate column is used for both halves, as SGLang's Marlin path does: the post-expert norm cancels the gain),
        w2 / w2_sf / w2_gs likewise, norm_weight bf16 [H] = the effective (1 + w) post-expert norm weight.
        Returns None if the layer cannot run exactly on the kernel. free_inputs=True empties w13/w2 storage as it goes."""
        n, I2, Hh = w13.shape
        if I2 != 2 * ID or Hh * 2 != HD or tuple(w2.shape) != (n, HD, ID // 2) or n > 32:
            return None
        if w13_sf.shape[-1] != HD // 16 or w2_sf.shape[-1] != ID // 16 or w13_sf.dtype != torch.float8_e4m3fn:
            return None
        normw = (norm_weight.float() - 1.0).to(torch.bfloat16)
        if not torch.equal(normw.float() + 1.0, norm_weight.float()):
            return None
        dev = w13.device
        gsA = (w13_gs[:, 0] if w13_gs.dim() == 2 else w13_gs).float().contiguous()
        gsB = w2_gs.reshape(n).float().contiguous()
        rowsA, rowsB = _xbc_rows(ID, dev), torch.arange(HD, device=dev)
        per_a, per_b = 2 * ID * HD * 9 // 16, HD * ID * 9 // 16
        wA = torch.empty(n * per_a, dtype=torch.uint8, device=dev)
        wB = torch.empty(n * per_b, dtype=torch.uint8, device=dev)
        for e in range(n):
            a = _sanitize(w13[e], w13_sf[e])
            b = _sanitize(w2[e], w2_sf[e])
            if a is None or b is None:
                return None
            wA[e * per_a:(e + 1) * per_a] = _wgs_copy(a[0], a[1], rowsA)
            wB[e * per_b:(e + 1) * per_b] = _wgs_copy(b[0], b[1], rowsB)
        return cls(wA, wB, gsA, gsB, normw.contiguous(), lo, n)

    def forward(self, hidden_states, topk_ids, topk_weights, build: Optional[str] = None):
        x = hidden_states.contiguous()
        M = x.shape[0]
        out = torch.empty((M, HD), dtype=torch.bfloat16, device=x.device)
        if M == 0:
            return out
        ids = topk_ids.to(torch.int32).contiguous()
        if ids.data_ptr() & 15:
            ids = ids.clone()
        tw = topk_weights.to(torch.float32).contiguous()
        ext = _ext(build or ("s32" if M <= S32_MAX_M else "main"))
        for m0 in range(0, M, MMAX):
            m1 = min(M, m0 + MMAX)
            ext.okc_run(self.w, self.scratch, x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1], self.lo, self.nloc, self.grid)
        return out


def pack_layer(layer) -> bool:
    """process_weights_after_loading hook for MuseSpark1xFp4Experts under the Marlin backend: repack the native
    NVFP4 parameters into the kernel layout, free them, bind layer._okc_moe. False = keep the stock Marlin path."""
    if not enabled() or getattr(layer, "expert_tp", False):
        return False
    norm = getattr(layer, "post_expert_norm", None)
    try:
        from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(norm, MuseSpark1xRMSNormWithInputScale) or abs(float(norm.eps) - POST_NORM_EPS) > 1e-12:
        return False
    weight = norm._get_effective_weight()
    if weight is None:
        return False
    # The loader keeps the previous layer's native tensors alive until after this hook returns, so they sit
    # in the allocator cache now; release them first or the new buffers split those blocks (0.2 GB lost per layer).
    torch.cuda.empty_cache()
    try:
        moe = OkcMuseMoE.from_nvfp4(
            layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data, layer.gate_up_proj_weight_scale_2.data,
            layer.down_proj.data, layer.down_proj_weight_scale.data, layer.down_proj_weight_scale_2.data,
            weight.detach().to(torch.bfloat16), layer.local_expert_offset)
        if moe is None:
            logger.warning("OKC MoE: layer not representable on the kernel; keeping Marlin")
            return False
        build_all()
    except Exception as e:  # noqa: BLE001
        logger.warning("OKC MoE: falling back to Marlin (%s)", e)
        return False
    for name in ("gate_up_proj", "down_proj", "gate_up_proj_weight_scale", "down_proj_weight_scale"):
        if name in layer._parameters:
            del layer._parameters[name]
    layer._okc_moe = moe
    if not _PREBUILD.get("logged"):
        _PREBUILD["logged"] = True
        logger.info("OKC MoE active (kernel layout bound; Marlin repack skipped).")
    torch.cuda.empty_cache()
    return True
