"""Routed NVFP4 experts for Muse Spark on SM90 (H100/H200), as a faster path beside Marlin.

The checkpoint's experts (E2M1 codes, E4M3 scales per 16 values, one FP32 global scale per
matrix) are repacked once at load into the kernel's 16-row tile order. Each MoE call is then one
launch (``moe_big``) per 512 rows that routes this rank's (token, expert) pairs, runs W13 + SiLU
and W2, applies the weight-first post-expert RMSNorm and sums each token's local experts: the
rank's partial output, which the caller all-reduces as before. From PREFILL_MIN_ROWS rows (prefill
chunks) the experts run as two grouped GEMMs instead (``moe_prefill``) on the same packed layer.

Numerics follow the Marlin path it replaces:
  * global scales rounded to bf16, and W13's up rows take the gate's global scale;
  * block scales decoded as Marlin decodes them (``_repair_tables``), not as true E4M3: a zero or
    subnormal scale contributes 0 and a negative one its magnitude. This is deliberate; the reference
    is the stock path. On a layer with 30% subnormal blocks Marlin is 0.40 relative L2 from a true
    E4M3 dequant, and this path matches Marlin there;
  * the post-expert norm weight is the bf16 effective weight the stock finalize uses.
Within a call the W2 K split of the last experts adds partial sums with float atomics, so the
output can differ run to run in the last bits.
SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE_DETERMINISTIC=1 drops that split (1-3% of the expert time, more at
8 rows) and keeps prefill chunks on moe_big; SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE_PREFILL_GEMM=0 keeps
them there too.

Prefill EP balance (prefill calls of at least SGLANG_MUSE_NVFP4_SM90_MOE_EP_MIN_TOKENS tokens):
every rank holds the same top-k ids, so every rank computes the same plan from them on the device
(ep_balance.cuh). It hands the tail (by token) of a hot expert's pairs from the most loaded rank to
the least loaded one, which reads that expert's packed weights from the owner over NVLink into a
4-expert scratch ring (the W13 launch's first CTAs fetch them; the GEMMs wait on per-slot flags).
Every pair is computed once, by the same code on the same weight bytes; only which rank's partial
sum holds it changes. Peer weights are mapped once after load (CUDA IPC); the ring is the only new
memory (4 x 27 MiB per rank). It turns on only when every rank set it up.

A layer stays on Marlin when the device is not SM90, the shapes are not Muse Spark's (hidden
4096, intermediate 4096, 32 local experts, top 8, no expert TP), the post-expert norm is not the
weight-first form with eps 1e-8, a block's scale cannot be reproduced exactly (NaN with
nonzero codes), the build fails, or SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE=0.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Optional

import torch

logger = logging.getLogger(__name__)

HIDDEN = 4096
INTER = 4096
LOCAL_EXPERTS = 32
TOP_K = 8
GROUP = 16
MAX_ROWS = 512  # moe_big's rows per launch; longer inputs run as row slices when the GEMMs are off
# Past one moe_big launch the prefill grouped GEMMs win (1.15x at 640 rows, 1.8x at 2K, 2.7x at 16K).
PREFILL_MIN_ROWS = MAX_ROWS + 1
POST_NORM_EPS = 1e-8
EP_RANKS = 8
EP_SLOTS = 4  # ep_balance.cuh SLOTS: fetched experts per rank per call
EP_MAX_TOKENS = 32 * 1024  # ep_balance.cuh NBMAX blocks of 1024 tokens

_EXT_NAME = "muse_nvfp4_sm90_moe_v2"  # v2: ep_balance.cuh (a header the JIT's source hash does not see)
_CSRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..",
    "..",
    "jit",
    "csrc",
    "moe",
    "muse_nvfp4_sm90",
)


def _envs():
    from sglang.srt.environ import envs

    return envs


def enabled() -> bool:
    return bool(_envs().SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE.get())


def device_supported() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


# ---------------------------------------------------------------------------------------------
# Build: started once per process when the first expert layer is constructed, so nvcc overlaps
# the weight load; joined before the first repack, so a failed build leaves every layer on Marlin.

_build_lock = threading.Lock()
_build_thread: Optional[threading.Thread] = None
_build_result: object = None
_build_logged = False
_build_seconds = 0.0


def _build():
    from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

    return load_extension_with_recovery(
        name=_EXT_NAME,
        sources=[
            os.path.join(_CSRC, "moe_big.cu"),
            os.path.join(_CSRC, "moe_prefill.cu"),
            os.path.join(_CSRC, "binding.cpp"),
        ],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
    )


def _run_build() -> None:
    global _build_result, _build_seconds
    t0 = time.perf_counter()
    try:
        _build_result = _build()
    except BaseException as exc:  # noqa: BLE001 - any failure means Marlin
        _build_result = exc
    _build_seconds = time.perf_counter() - t0


def start_build() -> None:
    global _build_thread
    if not (enabled() and device_supported()):
        return
    with _build_lock:
        if _build_thread is None:
            _build_thread = threading.Thread(
                target=_run_build, name="muse-nvfp4-sm90-build", daemon=True
            )
            _build_thread.start()


def extension():
    """The built module, or None (logged once) when the build failed or the path is off."""
    global _build_logged
    if not (enabled() and device_supported()):
        return None
    start_build()
    _build_thread.join()
    if isinstance(_build_result, BaseException):
        if not _build_logged:
            logger.warning(
                "Muse NVFP4 SM90 experts: build failed, every layer keeps Marlin: %r",
                _build_result,
            )
            _build_logged = True
        return None
    return _build_result


# ---------------------------------------------------------------------------------------------
# Scale census and repair. Marlin repacks a block scale s to the high byte of
# (half(s) * 2^7).bits << 1 and decodes that byte b' as bf16 bits (b' & 0x80) << 7 | (b' & 0x7F) << 4.
# For a normal E4M3 byte that is |s| * 2^7. For exponent 0 (zero, subnormal) the top bit of b' is
# clear and the scale decodes near 2^-112, whose product with an E2M1 value (times 2^-126) underflows:
# those blocks contribute 0. 0x7F / 0xFF (NaN) decode to a finite value no E4M3 byte gives.
# The kernel decodes a byte b as bf16 bits 0x5000 | (b << 4) & 0x0FF0, exactly the E4M3 value times
# 2^40 for b in 0x08..0x7E. So at repack: negative normal bytes lose the sign, exponent-0 blocks get
# all-zero codes, and a NaN byte is allowed only on a block whose codes are already zero.

_EXACT_LO, _EXACT_HI = 0x08, 0x7E


def _bf16_bits(bits: torch.Tensor) -> torch.Tensor:
    return (bits.to(torch.int32) << 16).view(torch.float32)


def _repair_tables():
    b = torch.arange(256, dtype=torch.int32)
    true = b.to(torch.uint8).view(torch.float8_e4m3fn).float()
    h = true.to(torch.half) * (2**7)
    bp = ((h.view(torch.int16).to(torch.int32) << 1) & 0xFFFF) >> 8
    stock = _bf16_bits(((bp & 0x80) << 7) | ((bp & 0x7F) << 4)) / 2**7
    ours = _bf16_bits(0x5000 | ((b << 4) & 0x0FF0)) / 2.0**40
    zero = stock.abs() < 2.0**-100
    new = b.clone()
    bad = torch.zeros(256, dtype=torch.bool)
    for i in range(256):
        if zero[i]:
            continue
        hit = [c for c in range(_EXACT_LO, _EXACT_HI + 1) if ours[c] == stock[i]]
        if hit:
            new[i] = hit[0]
        else:
            bad[i] = True
    assert torch.equal(new[_EXACT_LO : _EXACT_HI + 1], b[_EXACT_LO : _EXACT_HI + 1])
    return new.to(torch.uint8), zero, bad


_TABLES = None


def _tables(device):
    global _TABLES
    if _TABLES is None:
        _TABLES = _repair_tables()
    return tuple(t.to(device) for t in _TABLES)


def _nonzero_blocks(codes: torch.Tensor) -> torch.Tensor:
    return (
        ((codes & 0x77) != 0).view(*codes.shape[:-1], codes.shape[-1] // 8, 8).any(-1)
    )


def _census(codes: torch.Tensor, scales: torch.Tensor) -> dict:
    new, zero, bad = _tables(codes.device)
    s = scales.view(torch.uint8).long()
    nz = _nonzero_blocks(codes)
    return {
        "rewritten": int((new[s] != s).sum()),
        "zeroed": int((zero[s] & nz).sum()),
        "bad": int((bad[s] & nz).sum()),
    }


@torch.no_grad()
def _repair_(codes: torch.Tensor, scales: torch.Tensor) -> None:
    new, zero, _ = _tables(codes.device)
    b = scales.view(torch.uint8)
    s = b.long()
    z = zero[s]
    if bool(z.any()):
        codes.view(*z.shape, 8).masked_fill_(z.unsqueeze(-1), 0)
    b.copy_(new[s])


# ---------------------------------------------------------------------------------------------
# Repack. A 16-row tile of an expert is 8 pieces per 128 of K, each 1024 bytes of code words and
# 128 bytes of scale words; W13's tile t holds gate rows 8t..8t+7 then up rows 8t..8t+7. The code
# words are in the dequant's XOR layout (``_xor_words``: its four bf16x2 registers come out of a
# word with two ops each), checked bit-exact against the nibbles they hold. Layer layout:
# [expert][16 tiles of 16 rows][K / 128][tile][1152 B], so a pipeline stage is one contiguous copy.


def _xor_regs(w):
    m = 0xFFFFFFFF
    return (
        (w ^ (w << 2)) & m & 0x81C081C0,
        (w ^ (w << 6)) & m & 0x81C081C0,
        (((w << 8) & m) | (w >> 24)) & 0x81C081C0,
        (((w << 12) & m) | (w >> 20)) & 0x81C081C0,
    )


def _xor_masks():
    """The dequant's map of a word's 32 bits to its 8 nibbles is linear over GF(2) and invertible:
    word bit i = parity(nibble bits & mask[i])."""
    tb_pos = (6, 7, 8, 15, 22, 23, 24, 31)
    rows = []
    for tb in range(32):
        k, q = divmod(tb, 8)
        m = 0
        for b in range(32):
            if _xor_regs(1 << b)[k] >> tb_pos[q] & 1:
                m |= 1 << b
        rows.append([m, 1 << tb])
    r = 0
    for b in range(32):
        pv = next(i for i in range(r, 32) if rows[i][0] >> b & 1)
        rows[r], rows[pv] = rows[pv], rows[r]
        for i in range(32):
            if i != r and rows[i][0] >> b & 1:
                rows[i][0] ^= rows[r][0]
                rows[i][1] ^= rows[r][1]
        r += 1
    return [rows[i][1] for i in range(32)]


_XOR = None


def _xor_words(vals: torch.Tensor) -> torch.Tensor:
    """vals int64 [..., 4 registers, 2 halves] of E2M1 nibbles -> int64 code words, checked bit-exact."""
    global _XOR
    if _XOR is None:
        _XOR = _xor_masks()
    d = torch.zeros(vals.shape[:-2], dtype=torch.int64, device=vals.device)
    for jj in range(4):
        for hh in range(2):
            d |= vals[..., jj, hh] << (8 * jj + 4 * hh)
    word = torch.zeros_like(d)
    for i, m in enumerate(_XOR):
        x = d & m
        x ^= x >> 16
        x ^= x >> 8
        x ^= x >> 4
        x ^= x >> 2
        x ^= x >> 1
        word |= (x & 1) << i
    regs = _xor_regs(word)
    for jj in range(4):
        for hh in range(2):
            r = regs[jj] >> (16 * hh)
            nib = (
                ((r >> 6) & 1)
                | (((r >> 7) & 1) << 1)
                | (((r >> 8) & 1) << 2)
                | (((r >> 15) & 1) << 3)
            )
            if not torch.equal(nib, vals[..., jj, hh]):
                raise RuntimeError("Muse NVFP4 SM90 repack is not bit-exact")
    return word


def _pack_expert(codes: torch.Tensor, sf: torch.Tensor, gated: bool) -> torch.Tensor:
    """codes uint8 [R, K/2], sf uint8 [R, K/16] -> uint8 [R/16, K/128, 16 tiles... ] in tile order
    [R/16 tiles, 8 warp slices, 4 pieces, 1152 B]."""
    dev = codes.device
    R = codes.shape[0]
    nib = torch.stack((codes & 15, codes >> 4), -1).view(R, 2 * codes.shape[1])
    if gated:  # tile t = gate rows 8t..8t+7, then up rows 8t..8t+7
        perm = (
            torch.arange(R, device=dev).view(2, R // 16, 8).permute(1, 0, 2).reshape(R)
        )
        nib, sf = nib[perm], sf[perm]
    T = R // 16
    n = nib.view(T, 16, 256, 16).permute(0, 2, 1, 3)  # [t, k-step, row, k in step]
    g = torch.arange(8, device=dev).view(8, 1, 1, 1)
    c = torch.arange(4, device=dev).view(1, 4, 1, 1)
    j = torch.arange(4, device=dev).view(1, 1, 4, 1)
    h = torch.arange(2, device=dev).view(1, 1, 1, 2)
    vals = n[:, :, g + 8 * (j % 2), 2 * c + 8 * (j // 2) + h].to(
        torch.int64
    )  # [T, S, 8, 4, 4, 2]
    word = _xor_words(vals)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    # k-step S = 32w + 4q + i -> [t, w, q, g, c, i]; lane = 4g + c
    word = word.view(T, 8, 8, 4, 8, 4).permute(0, 1, 2, 4, 5, 3).contiguous()
    cb = word.view(torch.uint8).view(T, 8, 4, 1024)
    # scales [row = 8 half + g, S = 32w + 8q + i] -> [t, w, q, g, i, half]
    sb = (
        sf.reshape(T, 2, 8, 8, 4, 8)
        .permute(0, 3, 4, 2, 5, 1)
        .contiguous()
        .view(T, 8, 4, 128)
    )
    return torch.cat((cb, sb), dim=3).view(T, 8, 4608)


def _scale_words_(wb: torch.Tensor) -> None:
    """In place, each piece's 32 scale words [b0 b1 b2 b3] -> b0 << 4 | b2 << 12 | b1 << 20 | rotl(b3, 28)."""
    sw = wb.view(-1, 1152)[:, 1024:]
    b = sw.contiguous().view(-1, 32, 4).to(torch.int64)
    b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    w = (b0 << 4) | (b2 << 12) | (b1 << 20) | ((b3 << 28) & 0xF0000000) | (b3 >> 4)
    out = (
        torch.stack([(w >> (8 * i)) & 0xFF for i in range(4)], dim=-1)
        .to(torch.uint8)
        .view(-1, 128)
    )
    sw.copy_(out)


def _pack_layer(
    codes: torch.Tensor, sf: torch.Tensor, gated: bool, out: torch.Tensor
) -> torch.Tensor:
    E, R = codes.shape[0], codes.shape[1]
    dst = out.view(E, R // 16, 8, 4608)
    for e in range(E):
        p = _pack_expert(codes[e], sf[e].view(torch.uint8), gated)
        dst[e].view(-1, 32, 16, 1152).copy_(
            p.view(-1, 16, 32, 1152).permute(0, 2, 1, 3)
        )
        _scale_words_(dst[e])
    return dst


# ---------------------------------------------------------------------------------------------
# Layer conversion (from process_weights_after_loading) and its eligibility.

_RAW = (
    ("gate_up_proj", torch.uint8, (LOCAL_EXPERTS, 2 * INTER, HIDDEN // 2)),
    ("down_proj", torch.uint8, (LOCAL_EXPERTS, HIDDEN, INTER // 2)),
    (
        "gate_up_proj_weight_scale",
        torch.float8_e4m3fn,
        (LOCAL_EXPERTS, 2 * INTER, HIDDEN // GROUP),
    ),
    (
        "down_proj_weight_scale",
        torch.float8_e4m3fn,
        (LOCAL_EXPERTS, HIDDEN, INTER // GROUP),
    ),
)


def _unsupported(layer) -> Optional[str]:
    if not enabled():
        return "disabled by SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE"
    if not device_supported():
        return "not an SM90 device"
    if (
        layer.num_local_experts,
        layer.hidden_size,
        layer.intermediate_size_per_partition,
        layer.top_k,
    ) != (LOCAL_EXPERTS, HIDDEN, INTER, TOP_K):
        return "shape"
    if layer.quant_config.group_size != GROUP:
        return "group size"
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNormWithInputScale,
    )

    # The kernel's finalize is the weight-first form with eps 1e-8 (moe_big.cu, finish_big).
    norm = layer.post_expert_norm
    if (
        not isinstance(norm, MuseSpark1xRMSNormWithInputScale)
        or float(norm.eps) != POST_NORM_EPS
    ):
        return "post-expert norm is not weight-first with eps 1e-8"
    for name, dtype, shape in _RAW:
        t = layer._parameters.get(name)
        if t is None or t.dtype != dtype or tuple(t.shape) != shape or not t.is_cuda:
            return f"parameter {name}"
    s2 = layer.gate_up_proj_weight_scale_2
    if (
        s2.dim() not in (1, 2)
        or s2.shape[0] != LOCAL_EXPERTS
        or layer.down_proj_weight_scale_2.numel() != LOCAL_EXPERTS
    ):
        return "global scales"
    return None


_census_total = {"layers": 0, "marlin": 0, "rewritten": 0, "zeroed": 0}


@torch.no_grad()
def convert_layer_(layer, native_names) -> bool:
    """Repack one expert layer in place for moe_big. False leaves the layer untouched (Marlin)."""
    reason = _unsupported(layer)
    if reason is None and extension() is None:
        reason = "build failed"
    if reason is None:
        c13 = _census(layer.gate_up_proj, layer.gate_up_proj_weight_scale)
        c2 = _census(layer.down_proj, layer.down_proj_weight_scale)
        if c13["bad"] or c2["bad"]:
            reason = f"scale bytes Marlin decodes to a value the kernel cannot give: {c13['bad'] + c2['bad']} blocks"
    _census_total["layers"] += 1
    if reason is not None:
        _census_total["marlin"] += 1
        if (
            enabled() and device_supported()
        ):  # the switch and the device: once, in log_summary
            logger.info("Muse NVFP4 SM90 experts: layer keeps Marlin (%s)", reason)
        return False
    for k in ("rewritten", "zeroed"):
        _census_total[k] += c13[k] + c2[k]
    try:
        # The repaired bytes give Marlin the same output, so a failure past here can still fall back.
        _repair_(layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data)
        _repair_(layer.down_proj.data, layer.down_proj_weight_scale.data)
        # The packed layer is long-lived and its size matches no block the load frees. Cut from
        # a larger cached block it would strand the remainder for good (packed W2, 288 MiB, in a
        # freed 512 MiB block: 13 GB per rank over Muse Spark's 60 layers). So both matrices take
        # one allocation, made after the cache is released, on a segment of its own.
        torch.cuda.empty_cache()
        # codes plus one scale byte per 8 code bytes
        n13 = layer.gate_up_proj.numel() * 9 // 8
        buf = torch.empty(
            n13 + layer.down_proj.numel() * 9 // 8,
            dtype=torch.uint8,
            device=layer.gate_up_proj.device,
        )
        w13 = _pack_layer(
            layer.gate_up_proj.data,
            layer.gate_up_proj_weight_scale.data,
            gated=True,
            out=buf[:n13],
        )
        w2 = _pack_layer(
            layer.down_proj.data,
            layer.down_proj_weight_scale.data,
            gated=False,
            out=buf[n13:],
        )
    except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
        _census_total["marlin"] += 1
        logger.warning(
            "Muse NVFP4 SM90 experts: repack failed, layer keeps Marlin: %r", exc
        )
        return False
    s2 = layer.gate_up_proj_weight_scale_2.data
    gs13 = (
        s2 if s2.dim() == 1 else s2[:, 0]
    )  # the gate's scale for gate and up rows, as Marlin
    gs13 = gs13.to(torch.bfloat16).float().contiguous()  # rounded to bf16, as Marlin
    gs2 = (
        layer.down_proj_weight_scale_2.data.reshape(-1)
        .to(torch.bfloat16)
        .float()
        .contiguous()
    )
    for native in native_names:  # free the checkpoint layout, as the Marlin path does
        if native in layer._parameters:
            del layer._parameters[native]
        elif hasattr(layer, native):
            delattr(layer, native)
    torch.cuda.empty_cache()  # return the raw layer and the repack temporaries to the device
    layer.register_buffer("sm90_w13", w13, persistent=False)
    layer.register_buffer("sm90_w2", w2, persistent=False)
    layer.register_buffer("sm90_gs13", gs13, persistent=False)
    layer.register_buffer("sm90_gs2", gs2, persistent=False)
    layer.sm90_moe = True
    return True


def census_summary() -> dict:
    return dict(_census_total)


def log_summary() -> None:
    c = _census_total
    if not c["layers"]:
        return
    off = (
        ""
        if enabled() and device_supported()
        else " (switched off)"
        if not enabled()
        else " (not SM90)"
    )
    logger.info(
        "Muse NVFP4 SM90 experts: %d of %d layers on moe_big, %d keep Marlin%s "
        "(%d scale bytes rewritten, %d blocks zeroed; build %.1f s)",
        c["layers"] - c["marlin"],
        c["layers"],
        c["marlin"],
        off,
        c["rewritten"],
        c["zeroed"],
        _build_seconds,
    )


# ---------------------------------------------------------------------------------------------
# The workspace: one per device, shared by every layer (MoE calls are ordered on one stream).
# Allocated before any graph capture; the tensor maps point at it and are never re-encoded.


class _Workspace:
    def __init__(self, device: torch.device):
        ext = extension()
        rows = 8 * MAX_ROWS
        self.xs = torch.zeros((rows, HIDDEN), dtype=torch.bfloat16, device=device)
        self.inter = torch.zeros((rows, INTER), dtype=torch.bfloat16, device=device)
        self.ybuf = torch.zeros((rows, HIDDEN), dtype=torch.float32, device=device)
        self.sync = torch.zeros(
            (768,), dtype=torch.int32, device=device
        )  # call number + two counter banks
        self.tmaps = ext.make_tmaps(self.xs, self.inter)
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        per_sm = min(ext.max_ctas_per_sm(1), ext.max_ctas_per_sm(MAX_ROWS))
        self.grid = sms * max(
            1, per_sm
        )  # every CTA resident: the kernel's counters span the grid
        self.sms = sms
        self.ep: Optional[_EpBalance] = None  # set by register_ep_balance on every rank, or on none
        ext.pf_set_pdl(1)


_workspaces: dict = {}


def workspace(device: torch.device) -> _Workspace:
    key = device.index if device.index is not None else torch.cuda.current_device()
    ws = _workspaces.get(key)
    if ws is None:
        ws = _workspaces[key] = _Workspace(device)
    return ws


def moe_forward(
    layer,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_scores: torch.Tensor,
    norm_weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """x [T, 4096] bf16 after the pre-expert norm, topk_ids [T, 8] global ids, topk_scores [T, 8]
    route weights, norm_weight [4096] bf16 effective post-expert norm weight. Returns this rank's
    [T, 4096] bf16 partial (into ``out`` when given)."""
    T = x.shape[0]
    if out is None:
        out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=x.device)
    if T == 0:
        return out
    ext = extension()
    ws = workspace(x.device)
    det = bool(_envs().SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE_DETERMINISTIC.get())
    x = x.contiguous()
    ids = topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    ids = ids.contiguous()
    tw = topk_scores if topk_scores.dtype == torch.float32 else topk_scores.float()
    tw = tw.contiguous()
    if (
        T >= PREFILL_MIN_ROWS
        and not det
        and _envs().SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE_PREFILL_GEMM.get()
    ):
        return _prefill_forward(layer, x, ids, tw, norm_weight, out, ext, ws)
    for a in range(0, T, MAX_ROWS):
        b = min(T, a + MAX_ROWS)
        ext.moe_big_forward(
            x[a:b],
            ids[a:b],
            tw[a:b],
            layer.sm90_w13,
            layer.sm90_w2,
            layer.sm90_gs13,
            layer.sm90_gs2,
            norm_weight,
            out[a:b],
            ws.inter,
            ws.ybuf,
            ws.sync,
            ws.xs,
            ws.tmaps,
            int(layer.local_expert_offset),
            ws.grid,
            det,
        )
    return out


def _prefill_forward(layer, x, ids, tw, norm_weight, out, ext, ws) -> torch.Tensor:
    """Large T: count and scatter this rank's pairs into expert-sorted rows, the two grouped GEMMs
    on the packed layer, then the post-norm combine. Buffers come from the caching allocator (or the
    graph pool), as Marlin's caches do: 2 GiB at 16K rows against its 3 GiB."""
    T, dev = x.shape[0], x.device
    ep = ws.ep if ws.ep is not None and ws.ep.covers(layer, T) else None
    cnt = torch.zeros(
        (LOCAL_EXPERTS + EP_SLOTS + 4096,), dtype=torch.int32, device=dev
    )  # counts (local experts, then the EP balance slots), then the W13 tiles done per (expert, token tile)
    slot = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    if ep is not None:
        ext.ep_plan(ids, ep.plan, ep.min_tokens, ep.owner_cap)
        ext.pf_count_ep(ids, slot, cnt, ep.plan, ep.rank)
    else:
        ext.pf_count(ids, int(layer.local_expert_offset), slot, cnt)
    xs = torch.empty((T * TOP_K, HIDDEN), dtype=torch.bfloat16, device=dev)
    ext.pf_scatter(x, slot, cnt, xs)
    inter = torch.empty((T * TOP_K, INTER), dtype=torch.bfloat16, device=dev)
    if ep is not None:
        ext.pf_gemm_pair_ep(
            xs,
            inter,
            xs,
            layer.sm90_w13,
            layer.sm90_gs13,
            layer.sm90_w2,
            layer.sm90_gs2,
            cnt,
            ws.sms,
            ep.plan,
            ep.ring13,
            ep.ring2,
            ep.gsf,
            layer.sm90_ep_peers,
            layer.sm90_ep_gs13,
            layer.sm90_ep_gs2,
            ep.rank,
            ep.fetch_ctas,
        )
    else:
        ext.pf_gemm_pair(
            xs,
            inter,
            xs,  # W2's output reuses xs
            layer.sm90_w13,
            layer.sm90_gs13,
            layer.sm90_w2,
            layer.sm90_gs2,
            cnt,
            ws.sms,
        )
    dst = out if out.is_contiguous() else torch.empty_like(x)
    ext.pf_combine(xs, norm_weight.float(), slot, cnt, tw, dst)
    if dst is not out:
        out.copy_(dst)
    return out


# ---------------------------------------------------------------------------------------------
# Prefill EP balance: peer weight mapping and the per-rank scratch ring, set up once after load.


def _ep_config():
    """(min tokens, owner cap, fetch CTAs) from this rank's environment. The plan that splits each
    expert's pairs between ranks depends on them, so register_ep_balance turns balancing on only when
    every rank has the same values."""
    envs = _envs()
    return (
        max(4096, int(envs.SGLANG_MUSE_NVFP4_SM90_MOE_EP_MIN_TOKENS.get())),
        max(0, int(envs.SGLANG_MUSE_NVFP4_SM90_MOE_EP_OWNER_CAP.get())),
        max(1, int(envs.SGLANG_MUSE_NVFP4_SM90_MOE_EP_FETCH_CTAS.get())),
    )


def _sp_active() -> bool:
    from sglang.srt.runtime_context import get_forward

    return bool(get_forward().sp_active)


class _EpBalance:
    def __init__(self, ext, device, rank, eb13, eb2, layers, cfg):
        self.rank = rank
        self.min_tokens, self.owner_cap, self.fetch_ctas = cfg  # the same on every rank
        n32 = (int(ext.ep_plan_bytes()) + 3) // 4
        self.plan = torch.zeros((n32,), dtype=torch.int32, device=device)
        self.ring13 = torch.empty((EP_SLOTS * eb13,), dtype=torch.uint8, device=device)
        self.ring2 = torch.empty((EP_SLOTS * eb2,), dtype=torch.uint8, device=device)
        self.gsf = torch.zeros((2 * EP_SLOTS,), dtype=torch.float32, device=device)
        self.layers = set(id(m) for m in layers)

    def covers(self, layer, T: int) -> bool:
        # SP calls only: their top-k ids are all-gathered, so every rank plans from the same ids.
        # Without SP each rank routes its replicated tokens with its own router call.
        return self.min_tokens <= T <= EP_MAX_TOKENS and id(layer) in self.layers and _sp_active()


def _ep_group():
    from sglang.srt.distributed.parallel_state import get_moe_ep_group

    return get_moe_ep_group()


def register_ep_balance(experts) -> bool:
    """Map every rank's packed experts (CUDA IPC, opened on this rank's device) and allocate the
    scratch ring. Collective over the MoE EP group after load, before graph capture; every rank calls
    it with its expert modules in model order. Only layers converted on every rank are balanced, and
    it turns on only if every rank set it up: all ranks must run the same plan on the same layers."""
    import torch.distributed as dist

    envs = _envs()
    if (
        not envs.SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE_EP_BALANCE.get()
        or not envs.SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE_PREFILL_GEMM.get()
        or envs.SGLANG_ENABLE_MUSE_NVFP4_SM90_MOE_DETERMINISTIC.get()
        or not experts
    ):
        return False
    try:
        group = _ep_group()
    except Exception:  # noqa: BLE001 - no EP group: nothing to balance
        return False
    if group.world_size != EP_RANKS:
        return False
    cpu_group = group.cpu_group
    me = group.rank_in_group

    def gather(obj):
        out = [None] * EP_RANKS
        dist.all_gather_object(out, obj, group=cpu_group)
        return out

    conv = [i for i, m in enumerate(experts) if getattr(m, "sm90_moe", False)]
    cfg = _ep_config()
    got = gather((conv, cfg))
    common = sorted(set.intersection(*(set(c) for c, _ in got)))
    layers = [experts[i] for i in common]
    rec, err = None, ""
    try:
        if any(c != cfg for _, c in got):
            raise RuntimeError(f"ranks differ in (min tokens, owner cap, fetch CTAs): {[c for _, c in got]}")
        if not layers:
            raise RuntimeError("no layer converted on every rank")
        if any(int(m.local_expert_offset) != me * LOCAL_EXPERTS for m in layers):
            raise RuntimeError("local experts are not this rank's EP block")
        ext = extension()
        rec = [
            (
                ext.ep_ipc_export(m.sm90_w13),
                m.sm90_w2.data_ptr() - m.sm90_w13.data_ptr(),
                m.sm90_gs13.cpu(),
                m.sm90_gs2.cpu(),
            )
            for m in layers
        ]
    except Exception as exc:  # noqa: BLE001
        err = repr(exc)
    recs = gather((rec, err))
    ep = None
    if all(r[0] is not None for r in recs):
        try:
            dev = layers[0].sm90_w13.device
            for i, m in enumerate(layers):
                peers = torch.empty((2, EP_RANKS), dtype=torch.int64)
                for r in range(EP_RANKS):
                    if r == me:
                        base = m.sm90_w13.data_ptr()
                    else:
                        base = int(ext.ep_ipc_open(recs[r][0][i][0], dev.index))
                    peers[0, r] = base
                    peers[1, r] = base + int(recs[r][0][i][1])
                m.sm90_ep_peers = peers
                m.sm90_ep_gs13 = torch.cat([recs[r][0][i][2] for r in range(EP_RANKS)]).to(dev)
                m.sm90_ep_gs2 = torch.cat([recs[r][0][i][3] for r in range(EP_RANKS)]).to(dev)
            ep = _EpBalance(
                ext,
                dev,
                me,
                layers[0].sm90_w13.numel() // LOCAL_EXPERTS,
                layers[0].sm90_w2.numel() // LOCAL_EXPERTS,
                layers,
                cfg,
            )
        except Exception as exc:  # noqa: BLE001
            ep, err = None, repr(exc)
    flags = gather((ep is not None, err))
    if all(f[0] for f in flags):
        workspace(ep.ring13.device).ep = ep
        logger.info(
            "Muse NVFP4 SM90 experts: prefill EP balance on (%d of %d layers, calls of %d+ tokens, "
            "owner cap %d, %d fetch CTAs, ring %.0f MiB)",
            len(layers),
            len(experts),
            ep.min_tokens,
            ep.owner_cap,
            ep.fetch_ctas,
            (ep.ring13.numel() + ep.ring2.numel()) / 2**20,
        )
        return True
    errs = [e for _, e in recs if e] + [e for _, e in flags if e]
    logger.warning(
        "Muse NVFP4 SM90 experts: prefill EP balance off (%s)",
        errs[0] if errs else "a rank could not set it up",
    )
    return False


_prefill_warm = False


@torch.no_grad()
def warmup(layer, norm_weight: torch.Tensor) -> None:
    """Run every kernel instance once (module load, smem attributes) before graph capture. The
    grouped GEMMs need it once per process; their buffers go back to the device after."""
    global _prefill_warm
    dev = norm_weight.device
    rows = (1, 200, 300) + (() if _prefill_warm else (PREFILL_MIN_ROWS,))
    for T in rows:  # moe_big's 128-, 256- and 512-row instances, then the GEMMs
        x = torch.zeros((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        ids = torch.arange(T * TOP_K, device=dev, dtype=torch.int32).view(
            T, TOP_K
        ) % LOCAL_EXPERTS + int(layer.local_expert_offset)
        tw = torch.full((T, TOP_K), 1.0 / TOP_K, dtype=torch.float32, device=dev)
        moe_forward(layer, x, ids, tw, norm_weight)
    torch.cuda.synchronize(dev)
    if not _prefill_warm:
        _prefill_warm = True
        torch.cuda.empty_cache()
