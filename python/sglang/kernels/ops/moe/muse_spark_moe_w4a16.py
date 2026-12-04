"""Muse Spark NVFP4 MoE experts (CUDA JIT, sm_90a / Hopper)."""
from __future__ import annotations
from typing import Optional
import torch
from sglang.kernels.jit.utils import load_jit
N_EXPERTS = 256
HIDDEN = 4096
TOP_K = 8
LOCAL_EXPERTS = 32
CHUNK_TOKENS = 384
EMAX = CHUNK_TOKENS * TOP_K
JMAX = 32 + EMAX // 64 + 8
WGS_SLOTS = 160
WGS_FIXW = 4096
WGS_FIXF = 2 * WGS_SLOTS * 4 * WGS_FIXW + 2 * WGS_SLOTS * 4 + 136 * 16
WGS_XROWS = EMAX + 8 * (32 + EMAX // 32 + 8)
_WGS_DEFINES = (
    "-DOKC_NW=16",
    "-DOKC_FAST1=0",
    "-DOKC_EPI4=0",
    "-DOKC_WGS=1",
    "-DOKC_NS=3",
    "-DOKC_NSF=3",
    "-DOKC_DQ7=1",
    "-DOKC_PRMTSC=1",
)
_MODULE = None
_SCRATCH: dict[torch.device, list] = {}
_MD = {"fired": 0, "fb": 0, "why": {}}
def _md(fired: bool, reason: str = "") -> None:
    if fired:
        _MD["fired"] += 1
    else:
        _MD["fb"] += 1
        if reason:
            _MD["why"][reason] = _MD["why"].get(reason, 0) + 1
def muse_moe_diag() -> str:
    w = ",".join(f"{k}:{v}" for k, v in sorted(_MD["why"].items()))
    return f"moe fired={_MD['fired']} fb={_MD['fb']} why[{w}]"
def _is_hopper() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (9, 0)
def _scales_prmt_exact(*sfs) -> bool:
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x08) | (b > 0x7E)).any()):
            return False
    return True
def _sc6_ok(*sfs) -> bool:
    for sf in sfs:
        b = sf.contiguous().view(torch.uint8)
        if bool(((b < 0x40) | (b > 0x7F)).any()):
            return False
    return True
def _stored_pos() -> dict:
    pos = {}
    for R in range(4):
        for up in range(2):
            outb = {0: 6 + 16 * up, 1: 7 + 16 * up, 2: 8 + 16 * up, 3: 15 + 16 * up}
            for b, o in outb.items():
                d = (0, 28, 22, 18 if b == 2 else 26)[R]
                pos[(R, up, b)] = (o + d) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos
_POS = _stored_pos()
def _split_nibbles(codes: torch.Tensor, rows):
    c = codes.index_select(0, rows)
    nib = torch.stack((c & 0xF, c >> 4), -1).reshape(c.shape[0], -1)
    return nib, c.shape[0]
def _scatter_code_bits(word, code, reg, up):
    for b in range(4):
        word |= ((code >> b) & 1) << _POS[(reg, up, b)]
    return word
def _pack_codes_nat(codes: torch.Tensor, rows) -> torch.Tensor:
    nib, R = _split_nibbles(codes, rows)
    nb = R // 16
    n = nib.view(nb, 2, 8, 8, 8, 4, 2, 4, 2)
    n = n.permute(0, 3, 4, 2, 7, 5, 1, 6, 8).to(torch.int64)
    word = torch.zeros(n.shape[:-3], dtype=torch.int64, device=codes.device)
    for Rg, (h, q) in enumerate(((0, 0), (1, 0), (0, 1), (1, 1))):
        for up in range(2):
            word = _scatter_code_bits(word, n[..., h, q, up], Rg, up)
    word = torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)
    return word.contiguous().view(-1)
def _kperm_src() -> torch.Tensor:
    p = torch.arange(256)
    s, c = p >> 4, p & 15
    lg, j, t, i = s >> 2, s & 3, (c >> 1) & 3, (c & 1) | ((c >> 3) << 1)
    k = 16 * (4 * t + j) + 4 * lg + i
    assert sorted(k.tolist()) == list(range(256))
    return k
def _kperm_codes(codes: torch.Tensor) -> torch.Tensor:
    R, K = codes.shape[0], codes.shape[1] * 2
    nib = torch.stack((codes & 0xF, codes >> 4), -1).reshape(R, K // 256, 256)
    nib = nib.index_select(2, _kperm_src().to(codes.device)).reshape(R, K // 2, 2)
    return (nib[..., 0] | (nib[..., 1] << 4)).contiguous()
def _kperm_rows(rowsA: torch.Tensor) -> torch.Tensor:
    r = rowsA.view(-1, 2, 8)
    gate, up = r[:, 0, :].reshape(-1), r[:, 1, :].reshape(-1)
    P = torch.arange(gate.numel(), device=rowsA.device)
    cm = (P >> 8) * 256 + _kperm_src().to(rowsA.device)[P & 255]
    return torch.stack(
        (gate.index_select(0, cm).view(-1, 8), up.index_select(0, cm).view(-1, 8)), 1
    ).reshape(-1)
def _sc6_wgs(s: torch.Tensor) -> torch.Tensor:
    lead = s.shape[:-1]
    v = s.view(*lead, 128, 8).to(torch.int32) - 0x40
    assert int(v.min()) >= 0 and int(v.max()) <= 63
    v6, v7 = v[..., 6], v[..., 7]
    piece = [(v6 >> 0) & 3, (v6 >> 2) & 3, (v6 >> 4) & 3, v7 & 3, (v7 >> 2) & 3, (v7 >> 4) & 3]
    wb = torch.stack([(v[..., n] << 2) | piece[n] for n in range(4)], -1).to(torch.uint8)
    hb = torch.stack([(v[..., 4 + n] << 2) | piece[4 + n] for n in range(2)], -1).to(torch.uint8)
    return torch.cat([wb.reshape(*lead, 512), hb.reshape(*lead, 256)], -1).contiguous()
def _wgs_copy(codes: torch.Tensor, sf: torch.Tensor, rows, sc6: bool) -> torch.Tensor:
    wn = _pack_codes_nat(_kperm_codes(codes), rows)
    R = rows.numel()
    nb, nub = R // 16, R // 256
    w = wn.view(nb, 8, 8, 8, 4, 4)
    w = w.permute(0, 1, 2, 5, 3, 4).contiguous().view(nb, 256, 32)
    w = w.view(nub, 4, 4, 16, 4, 4, 32)
    w = w.permute(0, 3, 1, 4, 2, 6, 5).contiguous()
    cb = w.view(torch.uint8).view(nub, 16, 4, 8192)
    s = sf.view(torch.uint8).index_select(0, rows)
    s = s.view(nub, 4, 4, 2, 8, 16, 4, 4)
    s = s.permute(0, 5, 1, 2, 4, 6, 7, 3).contiguous().view(nub, 16, 4, 1024)
    if sc6:
        s = _sc6_wgs(s)
    return torch.cat([cb, s], dim=3).contiguous().view(-1)
def _lut(device) -> torch.Tensor:
    lut = (
        torch.arange(256, dtype=torch.int32, device=device)
        .to(torch.uint8)
        .view(torch.float8_e4m3fn)
        .float()
        * 2.0**64
    ).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return (lut | (lut << 16)).contiguous()
def _scratch(device) -> list:
    s = _SCRATCH.get(device)
    if s is None:
        s = [
            torch.zeros(8 + 1024 + EMAX + 4096, dtype=torch.int32, device=device),
            torch.zeros(EMAX + EMAX * HIDDEN + WGS_FIXF, dtype=torch.float32, device=device),
            torch.zeros((EMAX + 2 * WGS_XROWS) * HIDDEN, dtype=torch.bfloat16, device=device),
        ]
        _SCRATCH[device] = s
    return s
def _supported_experts(experts, device) -> bool:
    if experts.global_num_experts != N_EXPERTS:
        return False
    if experts.num_local_experts != LOCAL_EXPERTS:
        return False
    if experts.hidden_size != HIDDEN or experts.intermediate_size_per_partition != HIDDEN:
        return False
    if experts.top_k != TOP_K:
        return False
    if not experts.use_marlin:
        return False
    w13 = experts.gate_up_proj
    w2 = experts.down_proj
    if w13.shape != (LOCAL_EXPERTS, 2 * HIDDEN, HIDDEN // 2):
        return False
    if w2.shape != (LOCAL_EXPERTS, HIDDEN, HIDDEN // 2):
        return False
    if experts.gate_up_proj_weight_scale.shape != (LOCAL_EXPERTS, 2 * HIDDEN, HIDDEN // 16):
        return False
    if experts.down_proj_weight_scale.shape != (LOCAL_EXPERTS, HIDDEN, HIDDEN // 16):
        return False
    if experts.gate_up_proj_weight_scale_2.shape != (LOCAL_EXPERTS, 2):
        return False
    if experts.down_proj_weight_scale_2.shape != (LOCAL_EXPERTS,):
        return False
    if experts.post_expert_norm is None or experts.post_expert_norm.weight is None:
        return False
    if experts.post_expert_norm.weight.shape != (HIDDEN,):
        return False
    return True
def _prepare_layer(experts, sc6: bool, device) -> dict:
    dev = device
    I = experts.gate_up_proj.shape[1] // 2
    H = experts.down_proj.shape[1]
    assert I == HIDDEN and H == HIDDEN
    assert experts.gate_up_proj.dtype == torch.uint8
    assert experts.down_proj.dtype == torch.uint8
    assert experts.gate_up_proj_weight_scale.dtype == torch.float8_e4m3fn
    assert experts.down_proj_weight_scale.dtype == torch.float8_e4m3fn
    assert experts.gate_up_proj_weight_scale_2.dtype == torch.float32
    assert experts.down_proj_weight_scale_2.dtype == torch.float32
    assert experts.post_expert_norm.weight.dtype == torch.bfloat16
    rb = torch.arange(I // 8, device=dev)
    g = torch.arange(8, device=dev)
    rowsA = torch.stack((8 * rb[:, None] + g[None, :], I + 8 * rb[:, None] + g[None, :]), 1).reshape(-1)
    rowsB = torch.arange(H, device=dev)
    w13 = experts.gate_up_proj
    w13_sf = experts.gate_up_proj_weight_scale
    w2 = experts.down_proj
    w2_sf = experts.down_proj_weight_scale
    wgs13 = torch.cat([_wgs_copy(w13[e], w13_sf[e], _kperm_rows(rowsA), sc6) for e in range(LOCAL_EXPERTS)])
    wgs2 = torch.cat([_wgs_copy(w2[e], w2_sf[e], rowsB, sc6) for e in range(LOCAL_EXPERTS)])
    # The WGS piece layout is NOT equal-size with the native layout (block
    # scales are carried redundantly per (stage, warpgroup) piece), so the
    # repacked tensors rebind flat; the kernel reads them as raw byte streams
    # (p.wAs/p.wBs) and never uses their shapes.
    experts.gate_up_proj = torch.nn.Parameter(wgs13.view(LOCAL_EXPERTS, -1), requires_grad=False)
    experts.down_proj = torch.nn.Parameter(wgs2.view(LOCAL_EXPERTS, -1), requires_grad=False)
    for name in ("gate_up_proj_weight_scale", "down_proj_weight_scale"):
        if name in experts._parameters:
            del experts._parameters[name]
        elif hasattr(experts, name):
            delattr(experts, name)
    gs13 = experts.gate_up_proj_weight_scale_2[:, 0].contiguous()
    gs2 = experts.down_proj_weight_scale_2.contiguous()
    normw = experts.post_expert_norm.weight.detach().contiguous()
    return {
        "w": [wgs13, wgs13, gs13, wgs2, wgs2, gs2, _lut(dev), normw,
              wgs13, wgs2, wgs13, wgs2, wgs13, wgs2],
        "scratch": _scratch(dev),
        "lo": experts.local_expert_offset,
        "nloc": LOCAL_EXPERTS,
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
def muse_moe_prepare(model) -> bool:
    global _MODULE
    if not _is_hopper() or not getattr(model, "nvfp4_checkpoint", False):
        return False
    layers = [
        layer.mlp
        for layer in model.model.language_model.layers
        if getattr(layer, "is_moe_layer", False)
    ]
    layers = [m for m in layers if type(m).__name__ == "MuseSpark1xMoE" and getattr(m, "nvfp4_checkpoint", False)]
    if not layers:
        return False
    device = next(iter(model.parameters())).device
    ok = True
    for moe in layers:
        experts = getattr(moe, "experts", None)
        if type(experts).__name__ != "MuseSpark1xFp4Experts":
            ok = False
            break
        if not _supported_experts(experts, device):
            ok = False
            break
        if not _scales_prmt_exact(experts.gate_up_proj_weight_scale, experts.down_proj_weight_scale):
            ok = False
            break
    if not ok:
        return False
    sc6 = True
    for moe in layers:
        if not _sc6_ok(moe.experts.gate_up_proj_weight_scale, moe.experts.down_proj_weight_scale):
            sc6 = False
            break
    defines = _WGS_DEFINES + (("-DOKC_SC6W=1",) if sc6 else ())
    _MODULE = load_jit(
        "muse_spark_moe_main",
        cuda_files=["muse_spark/muse_spark_moe_main.cuh"],
        cuda_wrappers=[("okc_run", "okc_run"), ("okc_smem", "okc_smem"), ("okc_maxsm", "okc_maxsm")],
        extra_cuda_cflags=list(defines),
    )
    # Load-time smem guard: if the launcher's dynamic smem exceeds the device's
    # opt-in per-block max, the kernel can never launch. Refuse the in-place WGS
    # rebind (stay on stock Marlin) BEFORE any weight is repacked, so a
    # never-fitting config degrades to stock instead of crashing at first forward.
    try:
        _sm = int(_MODULE.okc_smem())
        _maxsm = int(_MODULE.okc_maxsm(torch.cuda.current_device()))
        if _sm > _maxsm:
            _MD["why"]["smem_over_max"] = _MD["why"].get("smem_over_max", 0) + 1
            return False
    except Exception:
        pass
    for moe in layers:
        experts = moe.experts
        moe._muse_moe = _prepare_layer(experts, sc6, device)
        experts.quant_method._muse_moe_skip = True
    return True
def muse_moe_forward(moe, expert_input, topk_scores, topk_ids) -> Optional[torch.Tensor]:
    state = getattr(moe, "_muse_moe", None)
    if state is None or _MODULE is None:
        _md(False, "nostate")
        return None
    x = expert_input
    M = x.shape[0]
    if M == 0:
        return None
    if x.dtype != torch.bfloat16 or x.dim() != 2 or x.shape[1] != HIDDEN:
        _md(False, "xdtype")
        return None
    if topk_ids.shape != (M, TOP_K) or topk_scores.shape != (M, TOP_K):
        _md(False, "topkshape")
        return None
    x = moe.pre_expert_norm(x.contiguous())
    ids = topk_ids.to(torch.int32).contiguous()
    if ids.data_ptr() & 15:
        ids = ids.clone()
    tw = topk_scores.to(torch.float32).contiguous()
    out = torch.empty((M, HIDDEN), dtype=torch.bfloat16, device=x.device)
    w = state["w"]
    scratch = state["scratch"]
    lo, nloc, grid = state["lo"], state["nloc"], state["grid"]
    # Resolve the device on the caller (scheduler) thread, which owns the CUDA
    # context; pass it to the launcher so it never depends on cudaGetDevice
    # (unset on the breakable-graph prefill-warmup thread that runs capture).
    dev = torch.cuda.current_device()
    for m0 in range(0, M, CHUNK_TOKENS):
        m1 = min(m0 + CHUNK_TOKENS, M)
        _MODULE.okc_run(
            *w,
            *scratch,
            x[m0:m1],
            ids[m0:m1],
            tw[m0:m1],
            out[m0:m1],
            lo,
            nloc,
            grid,
            dev,
        )
    _md(True)
    return out
__all__ = [
    "muse_moe_prepare",
    "muse_moe_forward",
]
