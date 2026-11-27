# Copyright 2026 team maxgrev. Licensed under the Apache License, Version 2.0.
# Modified by team maxgrev, Nov 16 2026 (patch REPRT): a build with copies of hot experts (OKC_REP) and its call in forward_layer.
# Modified by team maxgrev, Nov 16 2026 (patch LT753): the light groups run the whole-K WGMMA kernel.
# Modified by team maxgrev, Nov 17 2026 (patch XS2): graph-captured calls hold XS_ROUTES scratch rows, not 8 a token; more runs in slabs.
# Modified by team maxgrev, Nov 19 2026 (part D3Y): the decode kernel runs REPRT's copies (MSOKC_D3Y=0: off).
import logging
import os
from types import SimpleNamespace
import torch
logger = logging.getLogger(__name__)
D3Y = os.environ.get("MSOKC_D3Y", "1") != "0"
D = 4096
NEXP = 32
STAGE_BYTES = 9216
F1_POS = ((15, 8, 7, 6), (12, 5, 4, 3), (13, 11, 10, 9), (14, 2, 1, 0))
PRE_NORM_EPS = 1e-5
POST_NORM_EPS = 1e-8
_CPP = """
#include <pybind11/pybind11.h>
#include <stdint.h>
int moe_init();
int moe_forward(int T, int64_t xin, int64_t normw, int64_t ids, int64_t tw, int64_t local_start, int64_t w1, int64_t w2,
                int64_t gsk1, int64_t gsk2, int64_t gain, int64_t ctl, int64_t loc, int64_t rank, int64_t plan, int64_t xs,
                int64_t inter, int64_t sumsq, int64_t out, int rows, int64_t ovf, int z, int nkst, int64_t stream_);
"""
_FUNCTIONS = ["moe_init", "moe_forward"]
_EXT = {}
_CPP_REP = _CPP.replace("int64_t stream_);", "int64_t stream_, int64_t w1r, int64_t w2r);") + (
    "int moe_assign(int T, int64_t ids, int64_t tab, int64_t hist, int64_t blk, int64_t eff, int64_t stream_);\n")
_FUNCTIONS_REP = ["moe_init", "moe_forward", "moe_assign"]
REP_SLOTS = 2
DECODE_MAX_T = 256
DECODE_B4_T = (1, 32)
_DCPP = """
#include <pybind11/pybind11.h>
#include <stdint.h>
int64_t dmoe_scratch_bytes();
int dmoe_init();
int dmoe_run(int T, int64_t x, int64_t normw, int64_t ids, int64_t tw, int lo, int nloc, int64_t w1, int64_t w2, int64_t gs1,
             int64_t gs2, int64_t gain, int64_t scratch, int64_t out, int64_t stream_, int64_t keep, int64_t tab, int64_t w1r,
             int64_t w2r);
"""
# patch NARB: KEEP[r], rows request r keeps in a verify of 8 rows a request (the worker writes it); VERIFY: a target verify runs
KEEP = None
VERIFY = False
_DFUNCTIONS = ["dmoe_scratch_bytes", "dmoe_init", "dmoe_run"]
_DEC_EXT = {}
_DEC_SCRATCH = {}
_D3Y_SEEN = []
def _extension(w16=False, rep=False):
    key = (w16, rep) if rep else w16
    if key not in _EXT:
        from sglang.srt.layers.muse_spark.muse_spark_jit import load_cuda
        _EXT[key] = load_cuda(
            "muse_spark_grouped_moe_rep" if rep else ("muse_spark_grouped_moe_w16" if w16 else "muse_spark_grouped_moe"),
            "muse_spark_grouped_moe.cu", _CPP_REP if rep else _CPP, _FUNCTIONS_REP if rep else _FUNCTIONS,
            flags=["--ptxas-options=--register-usage-level=10", "-DOKC_W16=%d" % int(w16)] + (["-DOKC_REP=1"] if rep else []),
        )
    return _EXT[key]
def _decode_extension(b4: bool):
    ext = _DEC_EXT.get(b4)
    if ext is None:
        from sglang.srt.layers.muse_spark.muse_spark_jit import load_cuda
        ext = load_cuda(("muse_spark_decode_moe_b4" if b4 else "muse_spark_decode_moe") + "_rep" * D3Y, "muse_spark_decode_moe.cu",
                        _DCPP, _DFUNCTIONS, flags=[f"-DDM_B4={int(b4)}", f"-DDM_REP={int(D3Y)}"])
        if ext.dmoe_init() <= 0:
            raise RuntimeError("Muse decode MoE: no grid of one CTA per SM fits")
        _DEC_EXT[b4] = ext
    return ext
def _decode_scratch(device) -> torch.Tensor:
    index = device.index if device.index is not None else torch.cuda.current_device()
    buf = _DEC_SCRATCH.get(index)
    if buf is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Muse decode MoE scratch must be allocated before CUDA graph capture")
        buf = torch.zeros(_decode_extension(False).dmoe_scratch_bytes(), dtype=torch.uint8, device=device)
        _DEC_SCRATCH[index] = buf
    return buf
def _place(c, pos):
    s_, e1, e0, m = pos
    return (((c >> 3) & 1) << s_) | (((c >> 2) & 1) << e1) | (((c >> 1) & 1) << e0) | ((c & 1) << m)
def _k_perm64(device):
    p = torch.arange(64, device=device)
    js, k16 = p // 16, p % 16
    return 16 * ((k16 % 8) // 2) + 4 * js + 2 * (k16 // 8) + (k16 % 2)
def row_map(mode, nslab, device):
    s = torch.arange(nslab, device=device)[:, None, None]
    u = torch.arange(16, device=device)[None, :, None]
    ri = torch.arange(16, device=device)[None, None, :]
    wg, b, q = u // 8, (u // 4) % 2, u % 4
    if mode == 1:
        feat = 128 * s + 64 * wg + 32 * b + 8 * q + (ri % 8)
        return feat + torch.where(ri < 8, 0, D)
    return 256 * s + 128 * wg + 64 * b + 16 * q + ri
def pack_expert(w, sf, mode, K=D):
    dev = w.device
    nslab = 32 if mode == 1 else 16
    kst = K // 64
    codes = torch.stack((w & 15, w >> 4), dim=-1).reshape(w.shape[0], K)
    rm = row_map(mode, nslab, dev)
    c = codes[rm.reshape(-1)].reshape(nslab, 16, 16, kst, 4, 16).to(torch.int32)
    if mode == 1:
        c = c.reshape(nslab, 16, 16, kst, 64)[..., _k_perm64(dev)].reshape(nslab, 16, 16, kst, 4, 16)
    g = torch.arange(8, device=dev)
    t = torch.arange(4, device=dev)
    def pick(row_off, k_off):
        r = (g[:, None] + row_off).expand(8, 4)
        k = (2 * t[None, :] + k_off).expand(8, 4)
        v = c[:, :, r, :, :, k]
        return v.permute(2, 3, 4, 5, 0, 1).reshape(nslab, 16, kst, 4, 32)
    parts = (((pick(0, 0), pick(0, 1))), ((pick(8, 0), pick(8, 1))), ((pick(0, 8), pick(0, 9))), ((pick(8, 8), pick(8, 9))))
    word = None
    for j, (lo, hi) in enumerate(parts):
        w_j = _place(lo.to(torch.int64), F1_POS[j]) | (_place(hi.to(torch.int64), F1_POS[j]) << 16)
        word = w_j if word is None else (word | w_j)
    word = word.permute(0, 2, 1, 4, 3).contiguous()
    word = torch.where(word >= 2**31, word - 2**32, word)
    wbytes = word.to(torch.int32).contiguous().view(torch.uint8).reshape(nslab, kst, 8192)
    s_all = sf[rm.reshape(-1)].reshape(nslab, 16, 16, kst, 4)
    s_all = s_all.reshape(nslab, 16, 2, 8, kst, 4)
    s_all = s_all.permute(0, 4, 1, 3, 2, 5).contiguous().reshape(nslab, kst, 1024)
    return torch.cat([wbytes, s_all], dim=-1).contiguous()
def pack_experts(w, sf, mode, K=D, experts=None):
    E = w.shape[0] if experts is None else experts
    per_expert = (32 if mode == 1 else 16) * (K // 64) * STAGE_BYTES
    out = torch.empty(E * per_expert, dtype=torch.uint8, device=w.device)
    for e in range(E):
        part = pack_expert(w[e], sf[e].view(torch.uint8), mode, K).reshape(-1)
        if part.numel() != per_expert:
            raise ValueError(f"packed expert size {part.numel()} != {per_expert}")
        out[e * per_expert : (e + 1) * per_expert].copy_(part)
        del part
    return out
_NATIVE_PARAMS = (
    "gate_up_proj",
    "down_proj",
    "gate_up_proj_weight_scale",
    "down_proj_weight_scale",
    "gate_up_proj_weight_scale_2",
    "down_proj_weight_scale_2",
)
def scales_exact(codes, scales) -> bool:
    """True when the kernels decode every block scale of these experts exactly."""
    for e in range(scales.shape[0]):
        b = scales[e].view(torch.uint8)
        if bool(((b >= 0x7F) | ((b >= 0x01) & (b <= 0x07))).any()):
            return False
        zero = b == 0
        if bool(zero.any()):
            magnitude = codes[e].view(torch.uint8).reshape(*b.shape, 8) & 0x77
            if bool((magnitude.ne(0).any(-1) & zero).any()):
                return False
    return True
def enabled(layer) -> bool:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        return False
    shapes_ok = (
        layer.hidden_size == D
        and layer.intermediate_size_per_partition == D
        and layer.num_local_experts == NEXP
        and not getattr(layer, "expert_tp", False)
        and layer.params_dtype == torch.bfloat16
    )
    if not shapes_ok:
        return False
    for w, sf in ((layer.gate_up_proj, layer.gate_up_proj_weight_scale), (layer.down_proj, layer.down_proj_weight_scale)):
        if not scales_exact(w.data, sf.data):
            logger.warning("Muse grouped MoE: a block scale byte is outside the fast decode's exact range; this layer keeps Marlin")
            return False
    return True
@torch.no_grad()
def prepare_layer(layer) -> None:
    ext = _extension()
    sms = ext.moe_init()
    if sms <= 0:
        raise RuntimeError(f"grouped MoE init failed: {sms}")
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    w13, w13_sf = layer.gate_up_proj.data, layer.gate_up_proj_weight_scale.data
    w2, w2_sf = layer.down_proj.data, layer.down_proj_weight_scale.data
    if tuple(w13.shape) != (NEXP, 2 * D, D // 2) or tuple(w2.shape) != (NEXP, D, D // 2):
        raise ValueError(f"unexpected expert shapes {tuple(w13.shape)} {tuple(w2.shape)}")
    gs1 = layer.gate_up_proj_weight_scale_2.data
    gs1 = gs1[:, 0] if gs1.dim() == 2 else gs1
    gs2 = layer.down_proj_weight_scale_2.data
    layer.grouped = SimpleNamespace(
        w1=pack_experts(w13, w13_sf.view(torch.uint8), 1),
        w2=pack_experts(w2, w2_sf.view(torch.uint8), 2),
        # Marlin rounds the global scales to the layer's dtype at load (marlin_utils_fp4,
        # _process_global_scale) and applies them in BF16 after rounding the dot product.
        gsk1=gs1.to(layer.params_dtype).float().contiguous(),
        gsk2=gs2.to(layer.params_dtype).float().contiguous(),
        local_start=torch.tensor([layer.local_expert_offset], dtype=torch.int32, device=w13.device),
        gain=None,
        normw=None,
    )
    for name in _NATIVE_PARAMS:
        if name in layer._parameters:
            del layer._parameters[name]
    for t in (w13, w13_sf, w2, w2_sf):
        try:
            t.untyped_storage().resize_(0)
        except RuntimeError:
            pass
    del w13, w13_sf, w2, w2_sf, gs1, gs2
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
def bind_norms(layer, post_expert_norm, pre_expert_norm) -> None:
    if post_expert_norm is None or pre_expert_norm is None:
        raise ValueError("grouped MoE needs the pre- and post-expert norms")
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("grouped MoE norm weights must be bound before CUDA graph capture")
    if layer._post_expert_norm is not post_expert_norm:
        layer.set_post_expert_norm(post_expert_norm)
    if not layer._post_expert_norm_weight_first or layer._post_expert_norm_eps != POST_NORM_EPS:
        raise ValueError("grouped MoE is built for the weight-first post-expert norm with eps 1e-8")
    if pre_expert_norm.eps != PRE_NORM_EPS:
        raise ValueError("grouped MoE is built for the pre-expert norm with eps 1e-5")
    packed = layer.grouped
    packed.gain = layer._post_expert_norm_weight.float().contiguous()
    if packed.gain.data_ptr() % 16:
        packed.gain = packed.gain.clone()
    packed.normw = pre_expert_norm._get_effective_weight().float().contiguous()
    _decode_extension(False)
    _decode_extension(True)
    _decode_scratch(packed.w1.device)
# XS2: routes a GPU's scratch holds in a captured prefill graph; a call with more routes writes nothing and reruns in slabs of XS_ROUTES // 8 (_run).
XS_ROUTES = 49152
def _small() -> bool:
    if torch.cuda.is_current_stream_capturing():
        return True
    from sglang.srt.runtime_context import get_flags
    return get_flags().dp.capturing_prefill_graph
M4_OUT = []  # part M4: the next call's out
def _buffers(T: int, device) -> dict:
    rows = (max(XS_ROUTES, 2 * T) if 8 * T > XS_ROUTES and _small() else 8 * T) + 256
    return {
        "xs": torch.empty((rows, D), dtype=torch.bfloat16, device=device),
        "inter": torch.empty((rows, D), dtype=torch.bfloat16, device=device),
        "sumsq": torch.empty(rows, dtype=torch.float32, device=device),
        "ctl": torch.empty(64, dtype=torch.int32, device=device),
        "loc": torch.empty(T * 8, dtype=torch.int32, device=device),
        "rank": torch.empty(T * 8, dtype=torch.int32, device=device),
        "plan": torch.empty(4 * (T // 16 + 64), dtype=torch.int32, device=device),
        "out": M4_OUT.pop() if M4_OUT and M4_OUT[0].shape == (T, D) else torch.empty((T, D), dtype=torch.bfloat16, device=device),
        "ovf": torch.empty((), dtype=torch.bool, device=device),
        "rows": rows,
    }
def _run(b, T, call) -> torch.Tensor:
    """XS2: on overflow the first call writes nothing; the slabs then run the same kernels. Each token's slots stay in one call, so its combine sums them in slot order."""
    n = (b["rows"] - 256) // 8
    call(0, T, b["ovf"] if n < T else None, 0)
    if n >= T:
        return b["out"]
    if torch.cuda.is_current_stream_capturing():
        g = torch.cuda.CUDAGraph.get_currently_capturing_graph()
        g.begin_capture_to_if_node(b["ovf"])
        try:
            for t0 in range(0, T, n):
                call(t0, min(n, T - t0), None, 1)
        finally:
            g.end_capture_to_conditional_node()
    elif bool(b["ovf"]):
        for t0 in range(0, T, n):
            call(t0, min(n, T - t0), None, 1)
    return b["out"]
def forward_layer(layer, hidden_states, topk_scores, topk_ids, post_expert_norm, pre_expert_norm) -> torch.Tensor:
    packed = layer.grouped
    if packed.normw is None:
        bind_norms(layer, post_expert_norm, pre_expert_norm)
    T = hidden_states.shape[0]
    if T == 0:
        return hidden_states.new_empty((0, D))
    ids = topk_ids if (topk_ids.dtype == torch.int32 and topk_ids.is_contiguous()) else topk_ids.to(torch.int32).contiguous()
    tw = topk_scores if (topk_scores.dtype == torch.float32 and topk_scores.is_contiguous()) else topk_scores.to(torch.float32).contiguous()
    if T <= DECODE_MAX_T:
        return _forward_decode(layer, packed, hidden_states, tw, ids)
    x = hidden_states.contiguous()
    rep = getattr(packed, "rep", None)
    if rep is not None and T >= rep.min_t:
        return _forward_rep(packed, rep, x, tw, ids, T)
    b = _buffers(T, x.device)
    def call(t0, n, ovf, z):
        rc = _extension().moe_forward(
            n, x[t0:].data_ptr(), packed.normw.data_ptr(), ids[t0:].data_ptr(), tw[t0:].data_ptr(), packed.local_start.data_ptr(),
            packed.w1.data_ptr(), packed.w2.data_ptr(), packed.gsk1.data_ptr(), packed.gsk2.data_ptr(), packed.gain.data_ptr(),
            b["ctl"].data_ptr(), b["loc"].data_ptr(), b["rank"].data_ptr(), b["plan"].data_ptr(), b["xs"].data_ptr(), b["inter"].data_ptr(),
            b["sumsq"].data_ptr(), b["out"][t0:].data_ptr(), b["rows"], 0 if ovf is None else ovf.data_ptr(), z, 64,
            torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"grouped MoE forward failed: {rc}")
    return _run(b, T, call)
def _forward_rep(packed, rep, x, tw, ids, T) -> torch.Tensor:
    b = _buffers(T, x.device)
    dev = x.device
    eff = torch.empty(T * 8, dtype=torch.int32, device=dev)
    hist = torch.empty(256, dtype=torch.int32, device=dev)
    blk = torch.empty(((T + 255) // 256) * 16, dtype=torch.int32, device=dev)
    plan = torch.empty(4 * (T // 16 + 4 * (NEXP + REP_SLOTS)), dtype=torch.int32, device=dev)
    ext = _extension(rep=True)
    rc = ext.moe_assign(T, ids.data_ptr(), rep.tab.data_ptr(), hist.data_ptr(), blk.data_ptr(), eff.data_ptr(), torch.cuda.current_stream().cuda_stream)
    if rc:
        raise RuntimeError(f"REP assign failed: {rc}")
    def call(t0, n, ovf, z):
        rc = ext.moe_forward(
            n, x[t0:].data_ptr(), packed.normw.data_ptr(), eff[t0 * 8:].data_ptr(), tw[t0:].data_ptr(), rep.zero.data_ptr(),
            packed.w1.data_ptr(), packed.w2.data_ptr(), rep.gsk1x.data_ptr(), rep.gsk2x.data_ptr(), packed.gain.data_ptr(),
            b["ctl"].data_ptr(), b["loc"].data_ptr(), b["rank"].data_ptr(), plan.data_ptr(), b["xs"].data_ptr(), b["inter"].data_ptr(),
            b["sumsq"].data_ptr(), b["out"][t0:].data_ptr(), b["rows"], 0 if ovf is None else ovf.data_ptr(), z, 64,
            torch.cuda.current_stream().cuda_stream, rep.w1r.data_ptr(), rep.w2r.data_ptr(),
        )
        if rc:
            raise RuntimeError(f"REP grouped MoE forward failed: {rc}")
    return _run(b, T, call)
# Rows from which the BX kernel is faster than stock's path on the two BF16 layers (a multiple of 64).
BX_MIN_T = 704
def bind_bx(experts, post_expert_norm):
    w1, w2 = getattr(experts, "gate_up_proj", None), getattr(experts, "down_proj", None)
    if not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)
            and (experts.num_local_experts, experts.expert_hidden_size, experts.intermediate_size) == (NEXP, D, D)
            and w1 is not None and w2 is not None and w1.dtype == w2.dtype == torch.bfloat16
            and tuple(w1.shape) == (NEXP, 2 * D, D) and tuple(w2.shape) == (NEXP, D, D) and w1.is_contiguous() and w2.is_contiguous()
            and not getattr(experts._triton_runner_config, "gate_up_interleaved", False) and post_expert_norm is not None):
        return None
    weight, eps, weight_first = experts._finalize_norm_params(post_expert_norm)
    if weight is None or not weight_first or eps != POST_NORM_EPS:
        return None
    if _extension(True).moe_init() <= 0:
        raise RuntimeError("BX: grouped MoE init failed")
    dev = w1.device
    return SimpleNamespace(gain=weight.float().contiguous(), gsk=torch.full((NEXP,), 2.0 ** -8, dtype=torch.float32, device=dev),
                           local_start=torch.tensor([experts.local_expert_offset], dtype=torch.int32, device=dev))
def forward_bx(experts, hidden_states, topk_scores, topk_ids) -> torch.Tensor:
    bx = experts._bx
    T = hidden_states.shape[0]
    x = hidden_states.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tw = topk_scores.to(torch.float32).contiguous()
    b = _buffers(T, x.device)
    w1, w2 = experts.gate_up_proj, experts.down_proj
    def call(t0, n, ovf, z):
        rc = _extension(True).moe_forward(
            n, x[t0:].data_ptr(), 0, ids[t0:].data_ptr(), tw[t0:].data_ptr(), bx.local_start.data_ptr(), w1.data_ptr(), w2.data_ptr(),
            bx.gsk.data_ptr(), bx.gsk.data_ptr(), bx.gain.data_ptr(), b["ctl"].data_ptr(), b["loc"].data_ptr(), b["rank"].data_ptr(),
            b["plan"].data_ptr(), b["xs"].data_ptr(), b["inter"].data_ptr(), b["sumsq"].data_ptr(), b["out"][t0:].data_ptr(), b["rows"],
            0 if ovf is None else ovf.data_ptr(), z, 64, torch.cuda.current_stream().cuda_stream,
        )
        if rc:
            raise RuntimeError(f"BX grouped MoE forward failed: {rc}")
    return _run(b, T, call)
def _forward_decode(layer, packed, hidden_states, tw, ids) -> torch.Tensor:
    T = hidden_states.shape[0]
    x, normw = hidden_states.contiguous(), packed.normw.data_ptr()
    if ids.data_ptr() % 16:
        ids = ids.clone()
    out = torch.empty((T, D), dtype=torch.bfloat16, device=x.device)
    ext = _decode_extension(DECODE_B4_T[0] <= T <= DECODE_B4_T[1])
    rep = getattr(packed, "rep", None) if D3Y else None
    if rep is not None and not _D3Y_SEEN:
        _D3Y_SEEN.append(1)
        logger.warning("Muse D3Y GPU %s: decode expert calls read REPRT's copy table", x.device.index)
    gs1, gs2 = (rep.gsk1x, rep.gsk2x) if rep is not None else (packed.gsk1, packed.gsk2)
    rc = ext.dmoe_run(
        T, x.data_ptr(), normw, ids.data_ptr(), tw.data_ptr(), layer.local_expert_offset, layer.num_local_experts,
        packed.w1.data_ptr(), packed.w2.data_ptr(), gs1.data_ptr(), gs2.data_ptr(), packed.gain.data_ptr(),
        _decode_scratch(x.device).data_ptr(), out.data_ptr(), torch.cuda.current_stream().cuda_stream,
        KEEP.data_ptr() if VERIFY and KEEP is not None and T % 8 == 0 else 0,
        *((rep.tab.data_ptr(), rep.w1r.data_ptr(), rep.w2r.data_ptr()) if rep is not None else (0, 0, 0)),
    )
    if rc:
        raise RuntimeError(f"Muse decode MoE failed: {rc}")
    return out
