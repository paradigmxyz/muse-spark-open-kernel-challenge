"""Canonical rot4 NVFP4 experts: BF16 inputs, FP32 accumulation."""

# The rot4 NVFP4 encoding and decode derive from bigboateng's implementation
# (https://github.com/operatorstack/open-kernel-challenge-solutions), MIT License:
#
# Copyright (c) 2026 bigboateng
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import ctypes
import logging
from typing import Any
import struct
from pathlib import Path

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.muse_spark_post_expert_finalize_triton import fused_post_expert_norm_weighted_sum
from sglang.srt.layers.muse_sm90 import ep_balance
from sglang.kernels.jit.utils.nvrtc import TMap, TMapArray, compile_module, launch, ptr, nvrtc_supported
from sglang.srt.layers.muse_sm90.common import stock_path

logger = logging.getLogger(__name__)
_bank_logged = False

TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
RMS_EPS = 1e-5
BN = 64  # v2 tile rows
BK = 256  # v2 tile K


_V2_E5M3 = ((512, 104, 112, 116, 120, 122, 124, 126) + tuple(range(128, 247)) + (255,)
            + (768, 360, 368, 372, 376, 378, 380, 382) + tuple(range(384, 503)) + (255,))
_V2_ROWMASKS = (16777220, 2852126720, 65536, 131072, 262144, 2048, 1, 2, 4, 2818572288, 67174400, 524288, 4096, 8192, 16384, 8,
 268435520, 2684354560, 1048576, 2097152, 4194304, 32768, 16, 32, 64, 2147483648, 1074790400, 8388608, 256, 512,
 1024, 128)
def _v2_tables(device):
    t = torch.tensor(_V2_E5M3, dtype=torch.int32, device=device)
    return t & 0xFF, ((t >> 8) & 1).bool(), ((t >> 9) & 1).bool()


def _v2_parity(x):
    x = x ^ (x >> 16)
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    x = x ^ (x >> 1)
    return x & 1


def _v2_fold(packed, sf):
    """Fold scale signs into code signs; zero-scale groups keep only their sign bits."""
    _, flip, clear = _v2_tables(packed.device)
    b = sf.contiguous().view(torch.uint8).long()
    g = packed.contiguous().view(*packed.shape[:-1], -1, 8)
    mask = torch.where(flip[b], 0x88, 0x00) & 0xFF
    keep = torch.where(clear[b], 0x88, 0xFF)
    g = (g & keep.unsqueeze(-1).to(torch.uint8)) ^ mask.unsqueeze(-1).to(torch.uint8)
    return g.reshape(packed.shape).contiguous()


def _v2_encode_codes(packed, sf):
    """Apply scale folds and the invertible GF(2) code transform."""
    words = _v2_fold(packed, sf).view(torch.int32)
    out = torch.zeros_like(words)
    for i, m in enumerate(_V2_ROWMASKS):
        out |= _v2_parity(words & (m - (1 << 32) if m >= 1 << 31 else m)) << i
    return out.view(torch.uint8).view(packed.shape)


def _v2_encode_scales_tm(sf_tm):
    """Tile-major e4m3 scales [..., BN, 16] -> E5M3 bytes, row r's 4 bytes per q = [g0(r), g1(r), g0(r+8), g1(r+8)]
    and row r + 8's = [g2(r), g3(r), g2(r+8), g3(r+8)]."""
    code, _, _ = _v2_tables(sf_tm.device)
    b = code[sf_tm.contiguous().view(torch.uint8).long()].to(torch.uint8)
    *lead, bn, nb = b.shape
    assert bn % 16 == 0 and nb == 16
    x = b.view(*lead, bn // 16, 2, 8, 4, 4)
    r, r8 = x[..., 0, :, :, :], x[..., 1, :, :, :]
    wa = torch.stack((r[..., 0], r[..., 1], r8[..., 0], r8[..., 1]), dim=-1)
    wb = torch.stack((r[..., 2], r[..., 3], r8[..., 2], r8[..., 3]), dim=-1)
    return torch.stack((wa, wb), dim=-4).reshape(b.shape).contiguous()


def _v2_repack(codes_nat, sf_nat):
    """Build tile-major codes and scales."""
    rows, half_k = codes_nat.shape
    kb = 2 * half_k // BK
    cv = _v2_encode_codes(codes_nat, sf_nat)
    c = cv.view(rows // BN, BN, kb, BK // 2).permute(0, 2, 1, 3).contiguous()
    sm = sf_nat.contiguous().view(torch.uint8).view(rows // BN, BN, kb, BK // 16).permute(0, 2, 1, 3).contiguous()
    return c, _v2_encode_scales_tm(sm)


_CU_NSM = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 132


def _cu_kperm(device=None):
    """K permutation: 32*w+16*b3+8*b2+2*q+b0 -> 64*q+8*w+4*b3+2*b2+b0 within each 256 block."""
    k = torch.arange(256, device=device)
    w, b3, b2, q, b0 = k // 32, (k // 16) % 2, (k // 8) % 2, (k // 2) % 4, k % 2
    return 64 * q + 8 * w + 4 * b3 + 2 * b2 + b0


def _cu_gu_rows(I, device=None):
    """GU row 64*t+16*s+8*g+i -> g*I+256*(L//256)+p(L%256), L=32*t+8*s+i; g=0 gate, 1 up."""
    r = torch.arange(2 * I, device=device)
    t, s, g, i = r // 64, (r % 64) // 16, (r % 16) // 8, r % 8
    L = 32 * t + 8 * s + i
    return g * I + 256 * (L // 256) + _cu_kperm(device)[L % 256]


def _cu_records(c, sm):
    """Interleave codes and scales as [NT/4, KB, 2, 4, 4608] canonical rot4 records."""
    nt, kb = c.shape[:2]
    cw = c.contiguous().view(torch.int32).view(nt, kb, 4, 2, 8, 4, 2, 4)  # [., ., a, hr, i, q, h, jj]
    codes = cw.permute(0, 1, 6, 3, 2, 4, 5, 7).contiguous().view(nt, kb, 2, 1024)  # int32 words
    sw = sm.contiguous().view(torch.int32).view(nt, kb, 4, 2, 8, 4)  # [., ., a, hr, i, q]
    scales = sw.permute(0, 1, 3, 2, 4, 5).contiguous().view(nt, kb, 2, 128)
    rec = torch.cat([codes.view(torch.uint8), scales.view(torch.uint8)], dim=3)  # [NT, KB, 2, 4608]
    return rec.view(nt // 4, 4, kb, 2, 4608).permute(0, 2, 3, 1, 4).contiguous()


CU_NWG = 2  # consumer warpgroups per CTA


CU_MSNB = 2  # N / 8 up to which items run on mma.sync (ldmatrix B, no warpgroup sync) instead of wgmma


CU_BPW = 1  # word pairs decoded per wgmma batch


CU_SMEM_MAX = 227 * 1024


CU_PREGS = 40  # producer warpgroup registers after setmaxnreg.dec


CU_SM_SMEM = 228 * 1024  # shared memory per SM; each resident CTA reserves 1 KB of it


CU_SMALL_ROWS = 256  # routed rows (T x top-k) up to which a launch has under ~3 waves of 4-tile items


def _cu_launch_regs(nwg, cps=1):
    """The launch register count of cps resident CTAs per SM (setmaxnreg then moves registers to the consumers)."""
    return min(255, 65536 // (cps * 128 * (1 + nwg))) // 8 * 8


def cu_config(tpw, nmax, sk, nbs, nwg=CU_NWG, cps=1, pipe=0, wfmt=0):
    """Build geometry with as many pipeline stages as fit in shared memory (per CTA at cps CTAs per SM)."""
    g = nwg * tpw
    limit = CU_SMEM_MAX if cps == 1 else CU_SM_SMEM // cps - 1024
    stage = (sk // 64) * nmax * 128 + g * (8192 * (sk // 64) if wfmt else 4608 * (sk // 128))
    ns = max(2, min(8, (limit - 1024 - 1024 - (32 + 8 * nmax) * 4) // stage))
    smem = ns * stage + 8 * (2 * ns + 16) + (32 + 8 * nmax) * 4 + 16 + 1024 + 32  # + the row warp's ring
    assert smem <= limit, smem
    return {"nwg": nwg, "tpw": tpw, "nmax": nmax, "sk": sk, "ns": ns, "smem": smem, "nbs": nbs,
            "msnb": CU_MSNB, "bpw": CU_BPW, "cps": cps, "pipe": pipe, "wfmt": wfmt}


def _cu_mma_struct(nb, ss=0):
    """MMA<nb>: the m64n(8 nb)k16 BF16 wgmma, A from registers or (ss) both operands from shared memory."""
    n = 8 * nb
    nd = n // 2
    dl = ", ".join(f"%{i}" for i in range(nd))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nd))
    args, ops, ins, last = (("u64 da, u64 db", f"%{nd}, %{nd + 1}", '"l"(da), "l"(db)', 2) if ss else
                            ("u32 a0, u32 a1, u32 a2, u32 a3, u64 desc", f"{{%{nd}, %{nd + 1}, %{nd + 2}, %{nd + 3}}}, %{nd + 4}",
                             '"r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)', 5))
    return f"""template <> struct MMA<{nb}> {{
    __device__ __forceinline__ static void mma(float (&d)[{nd}], {args}, u32 sc) {{
        asm volatile("{{ .reg .pred p; setp.ne.b32 p, %{nd + last}, 0; "
                     "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{dl}}}, {ops}, p, 1, 1, 0{', 0' * ss}; }}"
                     : {outs} : {ins}, "r"(sc) : "memory");
    }}
    __device__ __forceinline__ static void pin(float (&d)[{nd}]) {{ asm volatile("" : {outs} :: "memory"); }}
}};
"""


def _cu_source(cfg):
    """Specialize geometry, MMA fragments and dispatch cases for one compiled configuration."""
    nwg, nmaxr = cfg["nwg"], cfg["nmax"]
    nbs = sorted(set(cfg["nbs"]) | {nmaxr // 8})
    src = _CU_SRC.replace("__MMA_STRUCTS__", "".join(_cu_mma_struct(nb, cfg["wfmt"]) for nb in nbs))
    src = src.replace("__DISPATCH__", "".join(
        f"            case {nb}: consume<{nb}>(p, cs, base, e, r0, nr, tile0, is13, chunk, xt, slot); break;\n" for nb in nbs))
    nbv = "#define NBV(k) (" + "".join(f"(k) <= {nb} ? {nb} : " for nb in nbs[:-1]) + f"{nbs[-1]})\n"
    src = src.replace("template <int NB>\nstruct MMA;", nbv + "template <int NB>\nstruct MMA;")
    launch_regs = _cu_launch_regs(nwg, cfg["cps"])
    cregs = min(232, (launch_regs + (launch_regs - CU_PREGS) // nwg) // 8 * 8)  # what the producer frees, split
    head = (f"#define NWG {nwg}\n#define TPW {cfg['tpw']}\n#define NMAXR {nmaxr}\n#define SK {cfg['sk']}\n"
            f"#define NS {cfg['ns']}\n#define PREGS {CU_PREGS}\n#define CREGS {cregs}\n#define BPW {cfg['bpw']}\n"
            f"#define MSNB {cfg['msnb']}\n" + (f"#define CPS {cfg['cps']}\n" if cfg["cps"] != 1 else "")
            + ("#define W2PIPE 1\n" if cfg["pipe"] else "") + ("#define WFMT 1\n" if cfg["wfmt"] else ""))
    return head + src


_CU_FN = {}


def _cu_function(cfg):
    """The compiled kernel for cfg (once per process). setmaxnreg's budget assumes the exact launch register count."""
    key = tuple(sorted(cfg.items()))
    if key not in _CU_FN:
        want = _cu_launch_regs(cfg["nwg"], cfg["cps"])
        fn = compile_module(_cu_source(cfg), "moe_cuda.cu", [f"--maxrregcount={want}"]).function(
            "moe_cuda", smem=cfg["smem"])
        if fn.num_regs != want:
            raise RuntimeError(f"moe_cuda: {fn.num_regs} registers at launch, expected {want}")
        _CU_FN[key] = fn
    return _CU_FN[key]


class _CuParams:
    def __init__(self, buf):
        self.buf = buf


def _cu_params(nm, xa, xb, ptrs, eps, psq, P, cmax, wm=()):
    """The kernel's Prm struct by value: XMaps xa, xb (nm maps each), the BF16 weight maps wm, 11 pointers, eps, psq,
    P, cmax (C++ layout)."""
    at = 256 * nm + 128 * len(wm)
    size = (at + 8 * len(ptrs) + 16 + 63) // 64 * 64
    buf = (ctypes.c_ubyte * size)()
    ctypes.memmove(ctypes.addressof(buf), xa.buf, 128 * nm)
    ctypes.memmove(ctypes.addressof(buf) + 128 * nm, xb.buf, 128 * nm)
    for i, m in enumerate(wm):
        ctypes.memmove(ctypes.addressof(buf) + 256 * nm + 128 * i, m.buf, 128)
    vals = [t.data_ptr() if isinstance(t, torch.Tensor) else int(t) for t in ptrs]
    struct.pack_into(f"<{len(vals)}Q", buf, at, *vals)
    struct.pack_into("<fiii", buf, at + 8 * len(vals), eps, psq, P, cmax)
    return _CuParams(buf)


@triton.jit
def _cu_pack(x_ptr, sorted_ptr, local_ptr, nw_ptr, xs_ptr, P, eps, K: tl.constexpr, NORM: tl.constexpr = True, USE_PDL: tl.constexpr = False):
    """Pack local sorted token rows in permuted K order, optionally applying RMSNorm in FP32."""
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    i = tl.program_id(0)
    p = tl.load(sorted_ptr + i)
    if p >= 0:
        c = tl.arange(0, K)
        xv = tl.load(x_ptr + (p // 8) * K + c).to(tl.float32)
        if NORM:
            rstd = tl.rsqrt(tl.sum(xv * xv, 0) / K + eps)
            xv = (xv * rstd) * tl.load(nw_ptr + c).to(tl.float32)
        # physical 256 kb + 64 q + 8 w + 4 b3 + 2 b2 + b0 -> logical 256 kb + 32 w + 16 b3 + 8 b2 + 2 q + b0
        v = tl.permute(tl.reshape(xv.to(tl.bfloat16), [K // 256, 4, 8, 2, 2, 2]), (0, 2, 3, 4, 1, 5))
        v = tl.reshape(v, [K // 64, 64])  # logical 64-column chunks, each stored contiguously (chunk-major)
        ch = tl.arange(0, K // 64)
        col = tl.arange(0, 64)
        tl.store(xs_ptr + (ch[:, None] * P + i) * 64 + col[None, :], v)


_CUDA_DIR = Path(__file__).resolve().parent / "cuda"


def CUDA_SOURCE(name):
    return (_CUDA_DIR / name).read_text()


_ROT4_CUH = CUDA_SOURCE("rot4.cuh")
_CU_SRC = CUDA_SOURCE("moe_cuda.cu").replace('#include "rot4.cuh"\n', _ROT4_CUH)
assert '#include "rot4.cuh"' not in _CU_SRC
_CU_ROUTE2_SRC = CUDA_SOURCE("cu_route2.cu")

MUSE_CU_SLICE = 4096  # tokens per moe_cuda call (32,768 pairs: route3's RR 32)


def _route_fn(P, fill=False, place=False):
    """(function, dynamic smem) of the route for P pairs: route2 up to 4096 pairs (RR 2 / 4), route3 above."""
    if P <= 4096:
        return compile_module(_CU_ROUTE2_SRC, "cu_route2.cu", [f"-DCU_PLACE={place:d}"] * bool(place) + (["-DCU_FILL=1"] if fill else []) + ([] if P <= 2048 else ["-DRR=4"])).function("cu_route2_k"), 0
    rr = 8 if P <= 8192 else 16 if P <= 16384 else 24 if P <= 24576 else 32
    smem = 32 * rr * 33 * 4 + 1024 * rr * 2
    return compile_module(_CU_ROUTE2_SRC, "cu_route3.cu", [f"-DCU_PLACE={place:d}"] * bool(place) + ["-DCU_ROUTE3=1", f"-DRR={rr}"]).function("cu_route3_k", smem=smem), smem


def cu_route(topk_ids: torch.Tensor, local_start: torch.Tensor, nmax: int, fill: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(local ids [T, 8], sorted pairs, chunk list, meta) for chunks of at most nmax rows; up to 32,768 pairs."""
    M = topk_ids.shape[0]
    P = M * TOP_K
    dev = topk_ids.device
    cmax = triton.next_power_of_2(triton.cdiv(P, nmax) + LOCAL_EXPERTS)
    assert P <= 32768 and cmax <= 1024, (P, cmax)
    local = torch.empty((M, TOP_K), dtype=torch.int32, device=dev)
    sorted_pairs = torch.empty((P,), dtype=torch.int32, device=dev)
    chunks = torch.empty((cmax, 4), dtype=torch.int32, device=dev)
    meta = torch.empty((2 + 2 * cmax,), dtype=torch.int32, device=dev)
    ids = topk_ids.to(torch.int32).contiguous()
    fn, smem = _route_fn(P, fill, ep_balance.kinds(local_start))
    launch(fn, (1,), (1024,), smem, [ptr(ids), ptr(local_start), ctypes.c_int(P), ctypes.c_int(nmax),
                                     ctypes.c_int(cmax), ptr(local), ptr(sorted_pairs), ptr(chunks), ptr(meta),
                                     ctypes.c_int(1)], pdl=False)  # route must stay stream-ordered after top-k
    return local, sorted_pairs, chunks, meta


def muse_cu_enabled(layer: Any) -> bool:
    """moe_cuda's shapes (its CUDA hard-codes K = 4096 and 32 local experts), no expert TP, and not switched off."""
    return (not stock_path("experts") and nvrtc_supported() and getattr(layer, "num_local_experts", 0) == LOCAL_EXPERTS and layer.hidden_size == 4096
            and layer.intermediate_size_per_partition == D_EXPERT and not getattr(layer, "expert_tp", False)
            and layer.top_k == TOP_K)


_CFGS = {}


def _cfg(T):
    """H200 EP8 geometry: 64-row chunks through T=256, else 128; small grids use one-tile items and 2 CTAs/SM."""
    fast = not stock_path("xsched")
    key = (2 if fast and T * TOP_K <= CU_SMALL_ROWS else 1) if T <= 256 else 0
    if key not in _CFGS:
        geometry = {2: (1, 32, 256, (1, 2, 4), 1, 2), 1: (2, 64, 256, (1, 2, 4, 8), CU_NWG, 1, int(fast)),
                    0: (1, 128, 128, (1, 2, 4, 8, 16))}[key]
        _CFGS[key] = cu_config(*geometry)
    return _CFGS[key]


@torch.no_grad()
def muse_cu_bank(layer: Any) -> dict[str, torch.Tensor]:
    """Build one canonical rot4 bank; the caller frees native parameters and skips Marlin."""
    global _bank_logged
    # Release prior-layer prep blocks before long-lived bank allocations can split them.
    torch.cuda.empty_cache()
    w13, s13 = layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data
    w2, s2 = layer.down_proj.data, layer.down_proj_weight_scale.data
    L, dev = w13.shape[0], w13.device
    I = w13.shape[1] // 2
    gu = _cu_gu_rows(I, dev)
    r13 = torch.empty((L, 2 * I // 256, 16, 2, 4, 4608), dtype=torch.uint8, device=dev)
    r2 = torch.empty((L, w2.shape[1] // 256, 16, 2, 4, 4608), dtype=torch.uint8, device=dev)
    for e in range(L):
        r13[e] = _cu_records(*_v2_repack(w13[e][gu], s13[e][gu]))
        r2[e] = _cu_records(*_v2_repack(w2[e], s2[e]))
    # the global scales as Marlin uses them: the gate column, rounded to BF16 (Marlin casts to the activation dtype)
    bank = {"cu_w13": r13, "cu_w2": r2,
            "cu_gs13": layer.gate_up_proj_weight_scale_2.data[:, 0].to(torch.bfloat16).float().contiguous(),
            "cu_gs2": layer.down_proj_weight_scale_2.data.to(torch.bfloat16).float().contiguous(),
            "local_start": ep_balance.table(int(getattr(layer, "local_expert_offset", 0)), dev),
            "pe_ssq": torch.zeros(32, dtype=torch.float32, device=dev)}
    for T in (32, 256, 4096):  # compile and load before any graph capture
        _cu_function(_cfg(T))
    place = ep_balance.kinds(bank["local_start"])
    for P in (2048, 4096, 8192, 16384, 24576, 32768):
        _route_fn(P, place=place)
    _route_fn(2048, True, place)
    if not _bank_logged:
        logger.info("Muse Spark NVFP4 decode bank enabled")
        _bank_logged = True
    return bank


def muse_cu_expert_outputs(bank: dict[str, torch.Tensor], x: torch.Tensor, topk_ids: torch.Tensor, norm_w: torch.Tensor | None = None, eps: float = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Return BF16 [T, 8, 4096] expert outputs and local IDs; optionally fuse the pre-norm."""
    T = x.shape[0]
    if T > MUSE_CU_SLICE:
        parts = [muse_cu_expert_outputs(bank, x[i:i + MUSE_CU_SLICE], topk_ids[i:i + MUSE_CU_SLICE], norm_w, eps)
                 for i in range(0, T, MUSE_CU_SLICE)]
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
    x = x.to(torch.bfloat16).contiguous()
    H = x.shape[1]
    P = T * TOP_K
    cfg = _cfg(T)
    local, sorted_pairs, chunks, meta = cu_route(topk_ids, bank["local_start"], cfg["nmax"], fill=T <= 256)
    xs = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
    inter = torch.empty((P, D_EXPERT), dtype=torch.bfloat16, device=x.device)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=x.device)
    _cu_pack[(P,)](x, sorted_pairs, local, x if norm_w is None else norm_w, xs, P, float(eps), K=H,
                   NORM=norm_w is not None, USE_PDL=T <= 256, num_warps=4, launch_pdl=T <= 256)
    fn = _cu_function(cfg)
    kch = cfg["sk"] // 64

    def maps(buf):  # chunk-major [64][P][64] viewed as 3-D (64 columns, P rows, 64 chunks)
        return TMapArray([TMap(buf, (64, 8 * k, kch), dims=(64, P, 64), strides=(128, P * 128))
                          for k in range(1, cfg["nmax"] // 8 + 1)])
    launch(fn, (cfg["cps"] * _CU_NSM,), (128 * (1 + cfg["nwg"]),), cfg["smem"],
           [_cu_params(cfg["nmax"] // 8, maps(xs), maps(inter),
                       (bank["cu_w13"], bank["cu_w2"], bank["cu_gs13"], bank["cu_gs2"], chunks, meta, sorted_pairs,
                        bank["pe_ssq"], inter, y, 0), RMS_EPS, 0, P, chunks.shape[0])], pdl=T <= 256)
    return y.view(T, TOP_K, H), local


def _pre_norm_weight(pre_expert_norm):
    """Cache the effective weight for an ordinary MuseSpark1xRMSNorm, otherwise return None."""
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
    if type(pre_expert_norm) is not MuseSpark1xRMSNorm:
        return None
    w = pre_expert_norm._get_effective_weight()
    if w is None:
        return None
    cached = getattr(pre_expert_norm, "_muse_cu_w", (None, None))
    if cached[0] is not w:
        cached = (w, w.contiguous())
        object.__setattr__(pre_expert_norm, "_muse_cu_w", cached)
    return cached[1]


def bank_build(layer):
    return muse_cu_bank(layer) if muse_cu_enabled(layer) else None


def bank_forward(experts, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm):
    """expert_bank reader: the post-normed weighted sum, as _forward_marlin returns it, or None (not this path's)."""
    bank = (getattr(experts, "muse_banks", None) or {}).get("decode")
    if bank is None or hidden_states.shape[0] == 0:
        return None
    if experts._post_expert_norm_weight is None:
        return None
    norm_w = _pre_norm_weight(pre_expert_norm)
    if pre_expert_norm is not None and norm_w is None:
        hidden_states = pre_expert_norm(hidden_states)
    y, local = muse_cu_expert_outputs(bank, hidden_states, topk_ids, norm_w,
                                      getattr(pre_expert_norm, "eps", 0.0))
    return fused_post_expert_norm_weighted_sum(y, topk_scores, norm_weight=experts._post_expert_norm_weight,
                                               eps=experts._post_expert_norm_eps,
                                               weight_first=experts._post_expert_norm_weight_first,
                                               slot_expert_ids=local, out=getattr(experts, "finalize_out", None))
