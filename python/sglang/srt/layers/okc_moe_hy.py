"""Routed experts for SGLang on one weight copy, two kernels (Open Kernel Challenge):
okc_moe_pf's layout (vjeux prefill-layer expert GEMM layout, the size of Marlin's copy) serves both
  * okc_moe_wgs built with -DOKC_PFLAYOUT=1 (the RS-wgmma decode kernel; the two layouts hold the same code words and
    scale bytes, only tiled differently: serving/test_layout_match.py) for up to WGS_MAX tokens, and
  * okc_moe_pf's grouped kernel (large token tiles per expert) above,
both with Marlin's rounding points. build() self-tests both paths against a dequantized reference.
SGLANG_OKC_MOE_WGS_MAX (default 384, where WGS still beats pf; launches are split into the kernel's 384-token chunks)
moves the crossover."""
import os

import torch

try:
    from sglang.srt.layers import okc_eplb as _eplb
    from sglang.srt.layers import okc_moe_pf as _pf
    from sglang.srt.layers import okc_moe_wgs as _wgs
except ImportError:  # local tests / board probes: modules side by side
    import okc_eplb as _eplb
    import okc_moe_pf as _pf
    import okc_moe_wgs as _wgs

SERVE_ENABLED = _pf.SERVE_ENABLED
_pf_run = _pf.run  # (selftest below points _pf.run at this module's run for a moment)
WGS_MAX = int(os.environ.get("SGLANG_OKC_MOE_WGS_MAX", "384"))
PAD = os.environ.get("SGLANG_OKC_MOE_WGS_PAD", "0") == "1"  # 1: dummy zero-weight route per launch (the kernel now handles zero routes itself)
_DEFS = tuple(_wgs.MAIN_DEFINES) + ("-DOKC_PRMTSC=1", "-DOKC_PFLAYOUT=1")


def block_start(expert_map, device):
    """This rank's experts as global ids [lo, lo + 32), or None (not Hopper, or not one contiguous block of a
    256-expert map): the kernels take global top-k ids directly, so the layer then keeps stock Marlin."""
    if torch.cuda.get_device_capability(device)[0] != 9:
        return None
    if expert_map is None:
        return 0
    m = expert_map.detach().cpu().to(torch.int64)
    own = (m >= 0).nonzero().flatten()
    if m.numel() != 256 or own.numel() != 32:
        return None
    lo = int(own[0])
    return lo if torch.equal(m[lo:lo + 32], torch.arange(32)) else None


def build(w13, sf13, gs13, w2, sf2, gs2, lo):
    st = _pf.build(w13, sf13, gs13, w2, sf2, gs2, lo)
    dev = w13.device
    st["wgs"] = None
    if WGS_MAX > 0 and _wgs._scales_prmt_exact(sf13, sf2):
        lut = (torch.arange(256, dtype=torch.int32, device=dev).to(torch.uint8).view(torch.float8_e4m3fn).float()
               * 2.0**64).to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        e32 = torch.empty(0, dtype=torch.int32, device=dev)
        e8 = torch.empty(0, dtype=torch.uint8, device=dev)
        w = [e32, e8, st["w13_gs"], e32, e8, st["w2_gs"], (lut | (lut << 16)).to(torch.int32), None,
             e8, e8, e8, e8, st["w13r"].view(-1), st["w2r"].view(-1)]
        st["wgs"] = {"w": w, "lo": int(lo), "cnt": int(w13.shape[0]), "scratch": _wgs._serve_scratch(dev),
                     "grid": torch.cuda.get_device_properties(dev).multi_processor_count, "sfx": ()}
        _wgs._ext(_DEFS)
    return st


def run(st, x, topk_ids, topk_w, norm_w):
    """x [M, 4096] BF16 (pre-expert norm applied), topk_ids [M, 8] global ids, topk_w [M, 8] -> [M, 4096] BF16."""
    ws = st.get("wgs")
    eb = st.get("eplb")  # okc_eplb: count large batches' routes; the kernels see owner * 32 + slot ids
    if eb is not None:
        _eplb.count(st, topk_ids)
    if ws is None or x.shape[0] > WGS_MAX:
        return _pf_run(st, x, topk_ids if eb is None else _eplb.remap(st, topk_ids), topk_w, norm_w)
    w = ws["w"]
    w[7] = norm_w
    M = x.shape[0]
    # The WGS kernel never returns from a launch with zero local routes (H200 probe p7): append one dummy token routed
    # to this rank's first expert with weight 0 (its row is dropped), so every launch has local work.
    if not PAD:  # the kernel itself handles zero local routes (wgs_range fix)
        x = x.contiguous()
        ids = topk_ids.to(torch.int32).contiguous()
        if ids.data_ptr() & 15:
            ids = ids.clone()
        tw = topk_w.to(torch.float32).contiguous()
        out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
        ext = _wgs._ext(_DEFS)
        for m0 in range(0, M, _wgs.CHUNK_TOKENS):  # the kernel's buffers hold CHUNK_TOKENS (= MMAX, 384) tokens
            m1 = min(M, m0 + _wgs.CHUNK_TOKENS)
            ext.okc_run(w, ws["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1], ws["lo"], ws["cnt"], ws["grid"])
        return out
    pad = ws.get("pad")
    if pad is None:
        lo = ws["lo"]
        pad = ws["pad"] = (
            torch.zeros((1, 4096), dtype=torch.bfloat16, device=x.device),
            torch.tensor([[lo] + [(lo + 32 + k) % 256 for k in range(7)]], dtype=torch.int32, device=x.device),
            torch.zeros((1, 8), dtype=torch.float32, device=x.device),
        )
    x = torch.cat((x, pad[0]))
    ids = torch.cat((topk_ids.to(torch.int32), pad[1]))
    tw = torch.cat((topk_w.to(torch.float32), pad[2]))
    out = torch.empty((M + 1, 4096), dtype=torch.bfloat16, device=x.device)
    ext = _wgs._ext(_DEFS)
    for m0 in range(0, M + 1, _wgs.CHUNK_TOKENS):
        m1 = min(M + 1, m0 + _wgs.CHUNK_TOKENS)
        ext.okc_run(w, ws["scratch"], x[m0:m1], ids[m0:m1], tw[m0:m1], out[m0:m1], ws["lo"], ws["cnt"], ws["grid"])
    return out[:M]


def selftest(st, w13, sf13, gs13, w2, sf2, gs2):
    """Worst rel L2 vs the dequantized reference over both kernels: the WGS path (16 tokens) and the pf path."""
    _pf.run = run
    try:
        err = _pf.selftest(st, w13, sf13, gs13, w2, sf2, gs2, n=16)
    finally:
        _pf.run = _pf_run
    return max(err, _pf.selftest(st, w13, sf13, gs13, w2, sf2, gs2, n=16))
