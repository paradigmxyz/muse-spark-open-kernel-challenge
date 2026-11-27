# okc: problem=muse_decode_layer
"""Muse Spark Open decoder layer (decode / verify shapes) on one H200, TP8/EP8. Cleaned build (decode_clean); see README.md.

Pipeline by T = tokens (kernels in launch order; "acc" = FP32 accumulators that the next kernel of the chain re-zeroes):
  qkv        T <= 8 wx (12-bit qkv pack, FP32 out) | 9..32 wk5 | 33..64 wkl | 65..256 skc (BF16 copy, FP32 split-K)
  attention  decode: swin1 / swin1b (sliding), attn_kernel (+ combine) or vd; verify: swin8p / vattn / vf (+ combine)
  T == 1     owx (o + u / v + K-split pooler/router, 12-bit pr pack, no grid barrier) -> b1y (routing + norm + MoE + unpooler
             + boundary)
  T 2..8     ow_uv (o, u / v, no grid barrier) -> wk13y RT 2 (pooler + router on [u; v]) -> otl4r -> MoE -> ubd2 (uv mode)
  T 9..32    ow+bd -> pooler wk5 | side stream: Triton router (+ rt_done) -> otl4r -> MoE -> ubx (unpooler + boundary)
  T 33..256  owl (o + boundary) -> pooler+router GEMM (FP32 out; cuBLAS 33..64, skc 65..256) -> nrl -> MoE
             -> unpooler (cuBLAS 33..64, skc 65..256) -> bdl (final boundary)
Weights are repacked losslessly at the original precision (several layouts of the same BF16 / NVFP4 data).
Every per-call buffer that a kernel protocol depends on (counters, exchange slots) lives in the prepared state and is
passed as a kernel argument: no device globals are set from prepare() (the judge imports this module twice).
"""
import os
import concurrent.futures as _cf

import torch
import triton
import triton.language as tl
from torch.utils.cpp_extension import load_inline
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

HIDDEN = 8192
D_EXPERT = 4096
N_EXPERTS = 256
TOP_K = 8
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
ROUTER_KSPLIT = 16
_NUM_SMS = torch.cuda.get_device_properties(0).multi_processor_count
_EMPTY_F32 = torch.empty(0, dtype=torch.float32, device="cuda")
_EMPTY_I32 = torch.empty(0, dtype=torch.int32, device="cuda")
_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]

# ---- extensions (sources at the end of the file): compiled in parallel at import, resolved on first use ---------------------------------------------
_BUILD = _cf.ThreadPoolExecutor(max_workers=4)


class _LazyExt:
    def __init__(self, fut):
        self._fut = fut

    def __getattr__(self, name):
        return getattr(self._fut.result(), name)


def _load_inline_locked(**kw):
    """load_inline under a per-name lock shared by all copies of this module in the process (no concurrent same-name import)"""
    import threading
    locks = torch.__dict__.setdefault("_muse_decode_ext_locks", {})
    with locks.setdefault(kw["name"], threading.Lock()):
        return load_inline(**kw)


def _ext(name, cpp, cu, functions, flags=_FLAGS):
    return _LazyExt(_BUILD.submit(_load_inline_locked, name=name, cpp_sources=cpp, cuda_sources=cu, functions=functions,
                                  extra_cuda_cflags=flags, verbose=False))




# ---- attention (AT_ext) --------------------------------------------------------------------------------------------
_TILES = {1: 128, 8: 64}
_CTAS_PER_SM = {1: 2, 8: 2}
_ROWS_MAX = {1: 8, 8: 32}     # combine: rows-parallel kernel (mode 3) up to this many splits, else splits-parallel (mode 2)
_FUSE_S = (2, 4, 8, 16)       # decode: split counts whose combine is fused into the main kernel (mode 7)
_WS = {}


def _use_vattn(batch, window, page):   # verify: one KV head per CTA (vattn_kernel)
    return bool(window) or batch < 16 or page != 1


def _splits(batch, nkvp, q_len, window, max_len, page):
    """KV splits per (request, KV-head pair), from shapes only (never from lengths)."""
    span = min(max_len, window + q_len - 1) if window else max_len
    tiles = -(-span // _TILES[q_len])
    ctas = batch * nkvp
    if q_len == 8 and _use_vattn(batch, window, page):   # 2 CTAs per pair
        ctas = batch * nkvp * 2
        target = (2 * _NUM_SMS // ctas) if window else min(_NUM_SMS, 4 * _NUM_SMS // ctas)
        return max(1, min(target, tiles))
    if window:   # short spans are latency-bound: about one CTA per SM
        target = _NUM_SMS // ctas
    else:        # long spans: fill the resident slots in one wave, at most one split per SM
        target = min(_NUM_SMS, _CTAS_PER_SM[q_len] * _NUM_SMS // ctas)
    return max(1, min(target, tiles))


def _workspace(key, n_rows, n_ctr, device):
    ws = _WS.get(key)
    if ws is None:
        ws = (torch.zeros(max(n_rows, 1) * 64, dtype=torch.float32, device=device),
              torch.zeros(max(n_rows, 1) * 2, dtype=torch.float32, device=device),
              torch.zeros(n_ctr, dtype=torch.int32, device=device))
        _WS[key] = ws
    return ws


def _swin_cfg(batch, length, window, hkv):
    """(cluster size, 128-token tiles per CTA, mode) for the one-kernel sliding paths (swin1 / swin8p), or None."""
    if not window:
        return None
    if length == 8:
        if batch * hkv * 8 * 16 > 7 * _NUM_SMS or window > 16 * 128:
            return None
        return 16, 1, 16
    if batch * hkv * 16 > 4 * _NUM_SMS:   # large batches: the split-KV kernel streams better
        return None
    assert window == 16 * 128, window   # swin1 is compiled for one 2048-token tile set per CTA
    return 16, 1, 1


_ROPE_THETA = 500_000.0   # the reference's ROPE_THETA (sliding layers)


def _rope_inv(theta, device):
    """RoPE inverse frequencies with the reference's own expression (config constant only)."""
    return (1.0 / (theta ** (torch.arange(0, 64, 2, device=device).float() / 64))).contiguous()


def AT_attention(qkv, data, cfg, rinv):
    """QK norm + RoPE + FP8 K/V cache store + attention + gate norm; BF16 [T, 1024]."""
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv = cfg["num_q_heads"], cfg["num_kv_heads"]
    device = qkv.device
    page_table = data["page_table"]
    page = cfg["page_size"]
    window = cfg["window"]
    nkvp = hkv // 2
    max_len = page_table.shape[1] * page
    if cfg["rope_theta"] and float(cfg["rope_theta"]) != _ROPE_THETA:   # not in the benchmark: same expression per call
        rinv = _rope_inv(float(cfg["rope_theta"]), device)
    vd = (length == 1 and window == 2048 and page == 1 and hq == 16 and hkv == 2 and cfg["rope_theta"]
          and 24 <= batch and 4 * batch <= _NUM_SMS)
    sw = _swin_cfg(batch, length, window, hkv) if (hq == 8 * hkv and not vd) else None
    if sw is not None:
        if device not in _WS:
            _WS[device] = (torch.empty(64, dtype=torch.float32, device=device), torch.empty(64, dtype=torch.int32, device=device))
        dmy, dmi = _WS[device]
        out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
        AT_ext.run_swin(qkv, data["cache_loc"], data["seq_lens"], page_table, data["k_cache"], data["v_cache"],
                        data["k_scale"], data["v_scale"], out, dmy, dmy, dmi, rinv,
                        batch, length, hq, hkv, page, window, sw[0], sw[2], sw[1],
                        float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]))
        return out.view(batch * length, hq * 64)
    S = _splits(batch, nkvp, length, window, max_len, page)
    mode = 0 if S == 1 else (3 if S <= _ROWS_MAX[length] else 2)
    fc = length == 1 and S in _FUSE_S
    if fc:
        mode = 7
    T_ = batch * length
    if not window and length == 1 and _sw("aS", T_):   # s64: decode full split count
        S = _sw("aS", T_)
        mode = 0 if S == 1 else (3 if S <= _ROWS_MAX[length] else 2)
        fc = S in _FUSE_S
        if fc:
            mode = 7
    dbg = (32 if (length == 8 and _use_vattn(batch, window, page)) else 0) | (8192 if vd else 0)
    if vd and batch <= 32:   # s57 swd: both KV heads per CTA, whole-row gathers, 8-CTA clusters
        a_ = _sw("asl", T_, "swd8")
        dbg = 65536 if a_ == "swd8" else (65536 | 131072) if a_ == "swd16" else 8192
    if length == 8 and not window and (dbg & 32) and _sw("vi", T_):   # s64: attention s44 vi
        dbg |= 1 << 23
    if length == 8 and not window and _sw("fw", T_):   # s64: attn<8> obal first-wave weight
        dbg |= (int(_sw("fw", T_)) - 100) << 24
    if (length == 8 and window == 2048 and page == 1 and hq == 16 and hkv == 2 and cfg["rope_theta"]
            and 14 <= batch <= 32):   # verify sliding, mid batches: vf (fused split + combine via clusters / rows)
        S = max(2, _NUM_SMS // (2 * batch))
        if S == 4 and 2 * batch * 3 <= _NUM_SMS:
            S = 3
        S = _sw("vfs", T_, S)
        tiles = -(-(-(-min(max_len, window + 7) // 64)) // S)
        mj = -(-tiles // 3)
        if (S == 2 and mj <= 6) or (S == 3 and mj <= 4):   # vf<6, 2> / vf<4, 3>
            mode = 3
            dbg = 128 | (mj << 8) | (2048 if S == 2 else 16384) | ((1 << 22) if _sw("vfo", T_) else 0)
    rows = batch * nkvp * S * length * 16 if S > 1 else 0
    ws_o, ws_lse, ctr = _workspace((batch, nkvp, S, length, fc), rows, batch * nkvp * 16 * length, device)
    out = torch.empty((batch, length, hq * 64), dtype=torch.bfloat16, device=device)
    AT_ext.run(qkv, data["cache_loc"], data["seq_lens"], page_table, data["k_cache"], data["v_cache"],
               data["k_scale"], data["v_scale"], out, ws_o, ws_lse, ctr, rinv,
               batch, length, hq, hkv, page, window, S, mode, dbg,
               float(cfg["rope_theta"]), float(cfg["qk_scale_factor"]), float(cfg["sm_scale"]))
    return out.view(batch * length, hq * 64)


# ---- 12-bit lossless weight packs (wx / wk5 / owp / ubd2 / ubx / wkl / b1y) -------------------------------------------
def WK_compress(w):
    """bf16 [N, K] -> (low byte u8, off3 u8, sign u8, ks, base b, exception mask, exact fp32 diff) (lossless).
    Weights are scaled by 2^ks (ks in {0, 1}) so the best 16-exponent window starts at an even exponent 2b;
    in-window weights are exactly [sign | b + off3 | low byte]."""
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    e = (bits >> 7) & 0xFF
    hist = torch.bincount(e.flatten(), minlength=256)
    hist[0] = 0
    c16 = torch.stack([hist[s:s + 16].sum() for s in range(1, 240)])
    lo = int(torch.argmax(c16)) + 1
    ks = (-lo) % 16
    lo += ks
    b = lo >> 1
    assert b % 8 == 0 and lo + 15 < 255
    es = torch.where(e > 0, e + ks, e)
    inw = (e > 0) & (es >= lo) & (es <= lo + 15) & (es < 255)
    sign = (bits >> 15) & 1
    off = torch.where(inw, (es >> 1) - b, torch.zeros_like(es))
    lowb = torch.where(inw, ((es & 1) << 7) | (bits & 0x7F), torch.zeros_like(bits))
    dbits = (sign << 15) | ((b + off) << 8) | lowb
    dec = dbits.to(torch.int16).view(torch.bfloat16).float()
    true = w.float() * (2.0 ** ks)
    diff = torch.where(inw, torch.zeros_like(true), true - dec)
    assert torch.equal(torch.where(inw, dec, true).double(), w.double() * (2.0 ** ks)), "wk: compression not exact"   # s55
    return lowb.to(torch.uint8), off.to(torch.uint8), sign.to(torch.uint8), ks, b, ~inw, diff


def WX_exc(w):
    """exceptions of the 12-bit pack of w (same window as WK_pack): (row, k, exact scaled bf16 bits) lists."""
    lowb, off, sign, ks, b, exc, diff = WK_compress(w)
    del lowb, off, sign, diff
    wsc = (w.float() * (2.0 ** ks)).to(torch.bfloat16)
    r_, k_ = exc.nonzero(as_tuple=True)
    return r_.tolist(), k_.tolist(), (wsc.view(torch.int16).to(torch.int64)[r_, k_] & 0xFFFF).tolist()


def _pl_block(ents):
    """exception list of one CTA (bf16_clean format): 160 u32: [0] = n0 | n1 << 8 | maxrun << 24, pass p at
    [32 + 64p ..] (k | row << 16) and [64 + 64p ..] (v); 2 passes of <= 32 entries split at row boundaries. None if too big."""
    ents = sorted(ents)
    passes, cur, i = [], [], 0
    while i < len(ents):
        j = i
        while j < len(ents) and ents[j][0] == ents[i][0]:
            j += 1
        if len(cur) + (j - i) > 32:
            passes.append(cur)
            cur = []
        if j - i > 32:
            return None
        cur += ents[i:j]
        i = j
    if cur:
        passes.append(cur)
    if len(passes) > 2:
        return None
    maxrun = 1
    for r in set(e[0] for e in ents):
        maxrun = max(maxrun, sum(1 for e in ents if e[0] == r))
    blk = [0] * 160
    blk[0] = (len(passes[0]) if passes else 0) | ((len(passes[1]) if len(passes) > 1 else 0) << 8) | (maxrun << 24)
    for p, lst in enumerate(passes):
        for q, (r, k, v) in enumerate(lst):
            blk[32 + 64 * p + q] = k | (r << 16)
            blk[64 + 64 * p + q] = v
    return blk


def _i32_tensor(words, dev):
    t = torch.tensor(words, dtype=torch.int64)
    return torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32).to(dev)


def WX_plist(exc, dev, G=132, NE=12, NCT=128):
    """wxn exception lists: CTA b, row r < 16 = main row 16b + r; row 16 + r = remainder row 16(G + b // SPL) + r restricted
    to this CTA's remainder chunks. None if a list does not fit (then the tail-mode wx runs)."""
    SPL = G // NE
    lists = [[] for _ in range(G)]
    for r, k, v in zip(*exc):
        g, rr = divmod(r, 16)
        if g < G:
            lists[g].append((rr, k, v))
        else:
            e, c = g - G, k // 64
            for s in range(SPL):
                if NCT * s // SPL <= c < NCT * (s + 1) // SPL:
                    lists[e * SPL + s].append((16 + rr, k, v))
    blocks = [_pl_block(lst) for lst in lists]
    return None if any(b is None for b in blocks) else _i32_tensor([x for b in blocks for x in b], dev)


def W13_fxs(pk):
    """power-of-two fixed-point scale of wk13y's int32 patch corrections (bf16_clean _fx_scale): max |e - d| * 2048 * s < 2^30."""
    import math
    t = pk["wt"].view(torch.int32).view(-1, 8).long() & 0xFFFFFFFF
    cnt = t[:, 0]
    b = int(pk["t0"]) & 0xFF
    m = 0.0
    for i in range(1, 8):
        sel = cnt >= i
        if not bool(sel.any()):
            continue
        v = (t[sel, i] >> 16) & 0xFFFF
        e = (v.to(torch.int32) << 16).view(torch.float32)
        d = ((((v >> 15) << 15) | (b << 8)).to(torch.int32) << 16).view(torch.float32)
        m = max(m, float((e - d).abs().max()))
    m = max(m, 1e-30)
    return float(2.0 ** math.floor(math.log2((2.0 ** 30) / (m * 2048.0))))


def W13_plist(exc, n, k, dev, CL):
    """wk13y exception lists (bf16_clean _w13_plist): [CTA = 64-row block x rank][K slice (4)][64 u32]; None if > 31 per slice."""
    NCT = k // 64
    lists = [[[] for _ in range(4)] for _ in range(n // 64 * CL)]
    for r, kk, v in zip(*exc):
        c = kk // 64
        rank = max(q for q in range(CL) if NCT * q // CL <= c)
        k0, k1 = NCT * rank // CL, NCT * (rank + 1) // CL
        b = max(q for q in range(4) if k0 + (k1 - k0) * q // 4 <= c)
        lists[(r // 64) * CL + rank][b].append((kk, r % 64, v))
    out = []
    for g in lists:
        for lst in g:
            if len(lst) > 31:
                return None
            lst.sort()
            blk = [0] * 64
            blk[0] = len(lst)
            for i, (kk, r, v) in enumerate(lst):
                blk[1 + i] = kk | (r << 16)
                blk[32 + i] = v
            out += blk
    return _i32_tensor(out, dev)


def WK_pack(w):
    """[N, K] bf16 -> per (16-row warp block, 64-col chunk): wp = [low bytes 4x256 | codes 4x128] (1536 B),
    wt = patch tail (32 B: count + up to 7 x (lane | frag<<5 | reg<<9 | half<<11 | bf16<<16) for out-of-window weights)."""
    n, k = w.shape
    nct = k // 64
    nwarp = n // 16
    lowb, off, sign, ks, b, exc, diff = WK_compress(w)
    shp = (nwarp, 2, 8, nct, 4, 2, 4, 2)          # warp rhalf g chunk kk khalf t pair
    perm = (0, 3, 4, 2, 6, 5, 1, 7)               # warp chunk kk g t khalf rhalf pair
    NCH = nwarp * nct
    pb = lowb.reshape(shp).permute(perm).contiguous().view(NCH, 4 * 32 * 8)
    po = off.to(torch.int64).reshape(shp).permute(perm).contiguous().view(NCH, 4 * 32, 8)
    ps = sign.to(torch.int64).reshape(shp).permute(perm).contiguous().view(NCH, 4 * 32, 8)
    dev = w.device
    osh = torch.tensor([0, 8, 16, 24, 4, 12, 20, 28], device=dev)
    ssh = torch.tensor([7, 15, 23, 31, 11, 19, 27, 3], device=dev)
    words = ((po << osh) | (ps << ssh)).sum(-1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    pw = words.view(torch.uint8).view(NCH, 4 * 32 * 4)
    tail = torch.zeros(NCH, 8, dtype=torch.int64, device=dev)
    ex = exc.reshape(shp).permute(perm).contiguous().view(NCH, 4, 32, 8)    # chunk, kk(frag), lane, element
    ch, fr, ln, el = ex.nonzero(as_tuple=True)
    if ch.numel():
        wsc = (w.float() * (2.0 ** ks)).to(torch.bfloat16)
        assert torch.equal(wsc.double(), w.double() * (2.0 ** ks)), "wk: scaled weight not exact"
        vb = (wsc.view(torch.int16).to(torch.int64) & 0xFFFF).reshape(shp).permute(perm).contiguous().view(NCH, 4, 32, 8)
        val = vb[ch, fr, ln, el]
        reg, half = el >> 1, el & 1
        pword = ln | (fr << 5) | (reg << 9) | (half << 11) | (val << 16)
        cnt = torch.bincount(ch, minlength=NCH)
        if int(cnt.max()) > 7:
            raise RuntimeError(f"wk: {int(cnt.max())} patches in one chunk")
        order = torch.argsort(ch)
        ch, pword = ch[order], pword[order]
        start = torch.cumsum(cnt, 0) - cnt
        slot = torch.arange(ch.numel(), device=dev) - start[ch]
        tail[ch, 1 + slot] = pword
        tail[:, 0] = cnt
    tail = torch.where(tail >= 2 ** 31, tail - 2 ** 32, tail).to(torch.int32).view(torch.uint8).view(NCH, 32)
    a = torch.cat([pb, pw, tail], dim=-1).contiguous().view(nwarp, nct, 1568)
    t0 = b * 0x01010101
    t0 = t0 - (1 << 32) if t0 >= (1 << 31) else t0
    return {"wp": a[..., :1536].contiguous().view(-1), "wt": a[..., 1536:].contiguous().view(-1),
            "oscale": 2.0 ** (-ks), "t0": t0, "t1": 0}


def WK_join(pks):
    """one uint8 buffer [wp of each pack | wt of each pack]; the packs' wp / wt become views into it."""
    nwp = sum(pk["wp"].numel() for pk in pks)
    buf = torch.empty(nwp + sum(pk["wt"].numel() for pk in pks), dtype=torch.uint8, device=pks[0]["wp"].device)
    a, b = 0, nwp
    for pk in pks:
        n, m = pk["wp"].numel(), pk["wt"].numel()
        buf[a:a + n].copy_(pk["wp"]); buf[b:b + m].copy_(pk["wt"])
        pk["wp"], pk["wt"] = buf[a:a + n], buf[b:b + m]
        a += n; b += m
    return buf


def WK_join_ilv(pks):
    """one buffer in owp's chunk-pair layout [row block][64][3072 B data | 64 B tails]; each pack's wp / wt become views of it."""
    parts = []
    for pk in pks:
        nb = pk["wp"].numel() // (128 * 1536)
        parts.append(torch.cat([pk["wp"].view(nb, 64, 3072), pk["wt"].view(nb, 64, 64)], -1))
    buf = torch.cat(parts, 0).contiguous().view(-1)
    del parts
    off = 0
    for pk in pks:
        n = pk["wp"].numel() // 1536 * 1568
        pk["wp"] = pk["wt"] = buf[off:off + n]
        pk["ilv"] = 1
        off += n
    return buf


def WK_prepare(weights):
    """12-bit packs: qkv_gate, unpooler, pooler (plain, for wk5 at T 5..32) and pooler | router hi | router lo
    (interleaved, for owp and the T 5..8 router)."""
    st = {}
    for name in ("qkv_gate", "unpooler", "pooler"):
        st[name] = WK_pack(weights[name].contiguous())
        st[name]["buf"] = WK_join([st[name]])
    r = weights["router"].float()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    del r
    pr = [WK_pack(weights["pooler"].contiguous()), WK_pack(hi.contiguous()), WK_pack(lo.contiguous())]   # own 16-binade windows
    del hi, lo
    st["pr_buf"] = WK_join_ilv(pr)
    st["pr"] = pr
    return st


def WK9_gemm(x, state, out):
    """T 9..32 pooler: wk5 (16 warps, ring depth 2, 8 K splits) on the plain 12-bit pack, FP32 sums red.add'ed into a
    zeroed accumulator."""
    pk = state["wk"]["pooler"]
    r = WK9_ext.wk_gemm(pk["wp"], pk["wt"], x, out, pk["oscale"], pk["t0"])
    assert r == 0, ("wk5", r)
    return out


def _acc_view(state, key, T):
    """FP32 accumulators of the T <= 8 paths: pooler [8][4096] | logits [8][256] (zeroed by the o kernel)."""
    off, n = {"pooler": (0, 4096), "logits": (8 * 4096, 256)}[key]
    return state["acc"][off:off + T * n].view(T, n)


# ---- o-proj + boundary + pooler / router (OW_ext, S10_ext) ------------------------------------------------------------
def OW_pack(w):
    """[N, K] -> [N/64][K/64][64 rows][64] contiguous boxes, viewed [N*K/64, 64]."""
    n, k = w.shape
    return w.reshape(n // 64, 64, k // 64, 64).permute(0, 2, 1, 3).contiguous().view(-1, 64)


def _otl(pout, plog, state, T, target):
    """pre-expert RMSNorm + top-8 routing (one PDL kernel); routes only after rt_done reaches target (router programs)."""
    xn = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=pout.device)
    ids = torch.empty((T, TOP_K), dtype=torch.int32, device=pout.device)
    tw = torch.empty((T, TOP_K), dtype=torch.float32, device=pout.device)
    r = OW_ext.otl4r(pout, plog, state["pre_expert_w"], state["router_bias"], xn, ids, tw, RMS_EPS, state["rt_done"], target,
                     state["moe"]["ctrg"], state["moe"]["kflag"][63488:])
    assert r == 0, ("otl4r", r)
    return xn, ids, tw


@triton.jit
def _router_kernel(x_ptr, hi_ptr, lo_ptr, out_ptr, T, ctr_ptr, K: tl.constexpr, NE: tl.constexpr, BT: tl.constexpr,
                   BN: tl.constexpr, BK: tl.constexpr, KSPLIT: tl.constexpr, FLAG: tl.constexpr = False):
    """logits += x @ (hi + lo)^T over this program's K slice (FP32 accumulation of exact BF16 products);
    FLAG: each program then does one release increment of ctr (otl4r acquires count == #programs)."""
    pn = tl.program_id(0)
    pk = tl.program_id(1)
    pt = tl.program_id(2)
    rt = pt * BT + tl.arange(0, BT)
    rn = pn * BN + tl.arange(0, BN)
    tmask = rt < T
    acc = tl.zeros([BT, BN], dtype=tl.float32)
    kbase = pk * (K // KSPLIT)
    for k0 in range(0, K // KSPLIT, BK):
        rk = kbase + k0 + tl.arange(0, BK)
        x = tl.load(x_ptr + rt[:, None] * K + rk[None, :], mask=tmask[:, None], other=0.0)
        h = tl.load(hi_ptr + rn[:, None] * K + rk[None, :])
        lo = tl.load(lo_ptr + rn[:, None] * K + rk[None, :])
        acc = tl.dot(x, tl.trans(h), acc)
        acc = tl.dot(x, tl.trans(lo), acc)
    tl.atomic_add(out_ptr + rt[:, None] * NE + rn[None, :], acc, mask=tmask[:, None], sem="relaxed")
    if FLAG:
        tl.debug_barrier()
        tl.atomic_add(ctr_ptr, 1, sem="release", scope="gpu")


def _router_grid(T):
    BT = _sw("rbt", T, max(16, min(64, triton.next_power_of_2(T))))
    BN = _sw("rbn", T, 32 if T <= 64 else 64)
    return BT, BN, (256 // BN, _sw("rks", T, ROUTER_KSPLIT), triton.cdiv(T, BT))


def _router(x, hi, lo, ctr, out):
    """T 9..32 (side stream): router hi + lo rows, Triton split-K, accumulated into the zeroed logits slice of acc_sk."""
    T, K = x.shape
    BT, BN, grid = _router_grid(T)
    _router_kernel[grid](x, hi, lo, out, T, ctr, K=K, NE=hi.shape[0], BT=BT, BN=BN, BK=_sw("rbk", T, 128), KSPLIT=grid[1], FLAG=True,
                         num_warps=_sw("rnw", T, 4), num_stages=_sw("rst", T, 3))
    return grid[0] * grid[1] * grid[2]


# ---- experts (V8_ext) -------------------------------------------------------------------------------------------------
V8_SCALE_Y = 119          # scale bf16 = sf * 2^V8_SCALE_Y; code bf16 = c * 2^-126
V8_SCALE_CEXP = 230       # bf16 bits = (byte << 4) + (V8_SCALE_CEXP << 7)
V8_EMAX = 32              # local experts supported by the kernel's static tables
# (MT, NT, WR, WK, ST, BPS, H2): tile / pipeline shape and kernel variant (moe_fused_ep; H2 3 lean, 9 / 11 compact)
V8_DEC_CMP = (4, 1, 1, 4, 2, 3, 9)         # M <= 12
V8_MID_CMP = (4, 1, 2, 2, 2, 2, 11)        # M 13..15
V8_MID16 = (2, 2, 4, 1, 2, 2, 3)           # M 16..40: units of up to 16 tokens
V8_VERA = (2, 4, 8, 1, 2, 1, 3)            # M 41..176 (C3 5-bit scales, KSZ 513)
V8_WG = (2, 4, 8, 1, 2, 1, 4)              # M >= 177: moe_verwg geometry (8-bit scales)
V8_CONFIGS = [V8_DEC_CMP, V8_MID_CMP, V8_MID16, V8_VERA]
V8_SC4 = {V8_DEC_CMP, V8_MID_CMP, V8_MID16}   # C4 5-bit scales (KSZ 514, moe_s33); VERA uses C3
V8_SCL0 = tuple(2 if c in V8_SC4 else 1 for c in V8_CONFIGS)   # per config scale layout: 2 C4, 1 C3, 0 8-bit (fallback)
_V8_FORCE = ()   # tests only: encoder names ('c3', 'c4', 'c3x') treated as not fitting
V8_KSPLIT = 0.375
V8_KSV = 0.25
V8_VERWG_MIN = 177
V8_FO = {V8_VERA: 1 << 29}
V8_QSPL = {V8_MID16: (0.25, 0.125, 4)}   # s56: (halves fraction, pieces fraction, pieces) of the grid
_SW = {'qs': {16: (0.45, 0.125, 4), 32: (0.375, 0.125, 4)}, 'rst': {32: 4}, 'moe': {128: 'WG'}, 'skc_unp': {128: (128, 0, 1, 8, 34209792)}, 'fw': {128: 152, 256: 150}}   # s64 superset switches: {knob: {T: value}} (see the s64 notes); {} = decode_s57 xd behaviour


def _sw(name, T, d=None):
    v = _SW.get(name)
    return d if v is None else v.get(T, d)


def V8_pick(M):
    if M <= 12:
        return V8_DEC_CMP
    if M < 16:
        return V8_MID_CMP
    if M <= 40:
        return V8_MID16
    return V8_VERA


def V8_ne(cfg):
    """extra epilogue warps: 4 (bf16 staging, WK == 1) or 1"""
    return min(4, cfg[2]) if cfg[3] == 1 else 1


def V8_smem(cfg, P, sc=None):
    MT, NT, WR, WK, ST, BPS = cfg[:6]
    KS = 512
    TR, TT = 16 * MT * WR, 8 * NT
    if sc is None:
        sc = 0 if cfg == V8_WG else 2 if cfg in V8_SC4 else 1
    sb = ((TR // 16) * 320 + 16 + 127) // 128 * 128 if sc == 2 else TR * KS * 3 // 64 if sc == 1 else TR * KS // 16
    stage = TR * KS // 2 + sb + TT * (KS * 2 + 16)
    if cfg == V8_WG:   # verwg: plain reduce area, no epilogue barriers
        red, extra = (WR * (WK - 1) * MT * NT * 4 * 32 if WK > 1 else 4), 0
    else:
        red, extra = (WR * MT * NT * 4 * 32 // 2 if WK == 1 else 2 * WR * WK * MT * NT * 4 * 32), 4 * 8
    base = ST * stage + red * 4 + 2 * ST * 8 + extra + (ST + 4) * 4
    if WK == 1 and cfg != V8_MID16 and cfg != V8_WG:
        return base + 32                  # routing tables live in global memory (gtp)
    Pp = (P + 7) & ~7
    route_scratch = 2 * ((P + 15) & ~15) + 2 * ((P + 31) // 32) * V8_EMAX + 2 * 32 * V8_EMAX
    assert ST >= 2 and route_scratch <= stage, (cfg, P)   # scratch lives in the last stage slot
    return base + 2 * 2 * Pp + 32


def V8_grid(fn, cfg, P, nsm, nthr, sc=None):
    """Blocks per SM that are really co-resident (smem + registers), capped by cfg's BPS."""
    per_block = V8_smem(cfg, P, sc) + fn[1] + 1024
    by_smem = 233472 // per_block
    by_regs = 65536 // (((fn[0] + 7) // 8 * 8) * nthr)
    by_thr = 2048 // nthr
    return nsm * max(1, min(cfg[5], by_smem, by_regs, by_thr))


_DQ_FORMS = "l2/l6/xr8/w4"


def V8_bit_map():
    """(rh, c, h, b) -> 32-bit mask of packed-word bits that code bit b feeds (XOR), the inverse of dq8 (moe_s31a).
    dq8 register R = rh + 2c is M & f_R(q) with M = 0x81C081C0 (bf16 bits 6, 7, 8, 15 of both halves), f_R a shift /
    rotate of q, optionally XORed with q (_DQ_FORMS). The 32 x 32 GF(2) matrix A (desired bits = A q) is invertible,
    so the packed word is q = A^-1 d (a lossless bijection per word)."""
    P = [6, 7, 8, 15, 22, 23, 24, 31]
    def srcs(f, p):
        x = f.startswith('x'); f = f[1:] if x else f
        op, k = f[0], int(f[1:] or 0)
        s = {'0': p, 'l': p - k if p - k >= 0 else None, 'r': p + k if p + k < 32 else None, 'w': (p + k) % 32}[op]
        out = set() if s is None else {s}
        if x: out ^= {p}
        return out
    rows, keys = [], []
    for R, f in enumerate(_DQ_FORMS.split('/')):
        for i, p in enumerate(P):
            rows.append(sum(1 << s for s in srcs(f, p))); keys.append((R, p))
    n = 32; aug = [(rows[i], 1 << i) for i in range(n)]
    for col in range(n):
        piv = next(i for i in range(col, n) if (aug[i][0] >> col) & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for i in range(n):
            if i != col and (aug[i][0] >> col) & 1: aug[i] = (aug[i][0] ^ aug[col][0], aug[i][1] ^ aug[col][1])
    out = {}
    for rh in range(2):
        for c in range(2):
            for h in range(2):
                R = rh + 2 * c
                for b in range(4):
                    i = keys.index((R, 16 * h + (6, 7, 8, 15)[b]))
                    out[(rh, c, h, b)] = sum(1 << j for j in range(n) if (aug[j][1] >> i) & 1)
    return out


def V8_pack_matrix(w, sf, MAP, KS=512):
    """NVFP4 w uint8 [N, K/2], sf float8_e4m3fn [N, K/16] -> (code words int32, scale bytes uint8); lossless
    (the E4M3 scale is re-encoded as one byte of a BF16 exponent/mantissa window)."""
    N = w.shape[0]
    K = w.shape[1] * 2
    codes = torch.empty((N, K), dtype=torch.int32, device=w.device)
    wi = w.to(torch.int32)
    codes[:, 0::2] = wi & 15
    codes[:, 1::2] = wi >> 4
    sb = sf.view(torch.uint8).to(torch.int32)            # [N, K/16]
    neg = (sb & 0x80) != 0
    sabs = sb & 0x7F
    zero = sabs == 0
    assert not bool((sabs == 0x7F).any()), "NaN scale"
    cb = codes.view(N, K // 16, 16)
    cb ^= (neg.to(torch.int32) * 8).unsqueeze(-1)
    cb.masked_fill_(zero.unsqueeze(-1), 0)
    sval = sabs.to(torch.uint8).view(torch.float8_e4m3fn).float() * (2.0 ** V8_SCALE_Y)
    bits = sval.to(torch.bfloat16).view(torch.int16).to(torch.int32)
    assert bool(((bits & 15) == 0).all())
    byte = (bits - V8_SCALE_CEXP * 128) >> 4
    byte = torch.where(zero, torch.zeros_like(byte), byte)
    assert int(byte.min()) >= 0 and int(byte.max()) <= 255
    t = codes.view(N // 16, 2, 8, K // 128, 2, 4, 4, 2, 2)  # mt rh g kg qd t4 j c h
    t = t.permute(0, 3, 4, 2, 5, 6, 1, 7, 8)                # mt kg qd g t4 j rh c h
    word = torch.zeros(t.shape[:6], dtype=torch.int64, device=w.device)
    for (rh, c, h, b), msk in MAP.items():
        word ^= ((t[..., rh, c, h] >> b) & 1).to(torch.int64) * msk
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    word = word.view(N // 16, K // 128, 2, 8, 2, 2, 4).permute(0, 1, 2, 4, 3, 5, 6).contiguous()   # mt kg qd s g l2 j
    word[:, :, :, 1] = word[:, :, :, 1][:, :, :, [2, 3, 0, 1, 6, 7, 4, 5]].clone()
    word = word.reshape(N // 16, K // KS, 2 * KS).permute(1, 0, 2).contiguous().view(-1)   # [kc][mt][KS*8 B]
    s = byte.view(N // 16, 2, 8, K // 128, 2, 2, 2).permute(0, 3, 5, 2, 6, 4, 1).contiguous().to(torch.uint8)   # mt kg s g l2 qd rh
    s = s.reshape(N // 16, K // KS, KS).permute(1, 0, 2).contiguous().view(-1)           # [kc][mt][KS B]
    return word, s


def _v8_build(scl=None):
    scl = V8_SCL0 if scl is None else tuple(scl)
    cases = " ".join("V8L(%d, %d, %d, %d, %d, %d, %d, %d, %d)" % ((i,) + c + (512 + scl[i],)) for i, c in enumerate(V8_CONFIGS))
    acases = " ".join("V8A(%d, %d, %d, %d, %d, %d, %d, %d, %d)" % ((i,) + c + (512 + scl[i],)) for i, c in enumerate(V8_CONFIGS))
    src = ("#define SCALE_CEXP %d\n#define EMAX %d\n" % (V8_SCALE_CEXP, V8_EMAX) + _V8_CU).replace(
        "V8_LAUNCH_CASES", cases).replace("V8_ATTR_CASES", acases)
    name = "decc_v8c4klbul30f1xorelbsguw2ofoscfp1erttrigmid1wxmnrlkfcx64ud5hwfs42mgfpwpt_s49ca_kf57_q56mqa" + ("" if scl == V8_SCL0 else "_sc" + "".join(str(v) for v in scl))
    return _load_inline_locked(name=name, cpp_sources=_V8_CPP, cuda_sources=src, functions=["run", "attrs", "run_wg", "attrs_wg"],
                               extra_cuda_cflags=_FLAGS + ([] if scl == V8_SCL0 else ["-Xcompiler", "-fno-gnu-unique"]), verbose=False)


_V8_ATTR = {}    # (scale layouts, config index ("wg" for verwg)) -> (registers, static smem)
_V8_GRIDS = {}   # (scale layouts, config index, P) -> grid


def _v8_attr(idx, st=None):
    scl = V8_SCL0 if st is None else st["scl"]
    ext = V8_ext if st is None or st.get("v8x") is None else st["v8x"]
    if (scl, idx) not in _V8_ATTR:
        a = ext.attrs_wg() if idx == "wg" else ext.attrs(idx)
        _V8_ATTR[(scl, idx)] = (int(a[0]), int(a[1]))
    return _V8_ATTR[(scl, idx)]


def V8_tmaps(packs, E):
    """[0..3] bs1 W2 codes / scales as 2-D maps; [4..7] verwg hot half stages (W13 / W2 codes / scales) as 3-D maps.
    CUtensorMaps (uint32 elements) over the one pack, encoded by the wkl extension."""
    def tm(t, dims, strides, box):
        return WKL_ext.tmap_encode(int(t.data_ptr()), dims, strides, box)
    w13q, w13s, w2q, w2s = packs
    R2, R13 = E * 8 * 256, E * 8 * 512
    m = [tm(w2q, [1024, R2], [4096], [64, 64]), tm(w2s, [128, R2], [512], [16, 64]),
         tm(w2q, [1024, R2], [4096], [128, 64]), tm(w2s, [128, R2], [512], [32, 64]),
         tm(w13q, [256, 4, R13], [1024, 4096], [256, 2, 16]), tm(w13s, [32, 4, R13], [128, 512], [32, 2, 16]),
         tm(w2q, [256, 4, R2], [1024, 4096], [256, 2, 16]), tm(w2s, [32, 4, R2], [128, 512], [32, 2, 16])]
    return torch.cat(m).to(packs[0].device)


def V8_c3(packs, E, I, H, dev):
    """C3 5-bit scale layouts (moe_s32): per group (GM m-tiles x GK kgroups: 8 scale pairs of rows g / g+8) 3 words per lane,
    5-bit fields v = byte - BASE0 - b at bits 0/5/10 (row g) and 16/21/26 (row g + 8), slot 8 = group base b. Lossless; zero
    scales are don't-care (their codes are zero). Returns ({GM: (w13 C3, w2 C3)}, c0); every group must fit (asserted)."""
    GMS = sorted({(4 if c[3] == 4 else 2) for c in V8_CONFIGS if c not in V8_SC4})
    groups = []
    for GM in GMS:
        GK = 4 // GM
        for t, nmt in ((packs[1], 2 * I // 16), (packs[3], H // 16)):
            b = t.view(E, 8, nmt // GM, GM, 4 // GK, GK, 32, 2, 2).to(torch.int32)                 # e kc Q m H kgl lp qd rh
            groups.append(b.permute(0, 1, 2, 4, 6, 3, 5, 7, 8).reshape(E, 8, nmt // GM, 4 // GK, 32, 16))
    nz = [g[g > 0] for g in groups]
    base0 = min(int(z.min()) for z in nz if z.numel()) if any(z.numel() for z in nz) else 1
    del nz
    ok, outs = True, []
    for g in groups:
        big = torch.where(g > 0, g, torch.full_like(g, 1 << 20))
        gmin = big.amin(dim=(4, 5), keepdim=True)
        del big
        gmin = torch.where(gmin >= (1 << 20), torch.full_like(gmin, base0), gmin)
        gb = gmin - base0
        v = torch.where(g > 0, g - gmin, torch.zeros_like(g))
        ok = ok and int(gb.max()) <= 31 and int(v.max()) <= 31 and int(gb.min()) >= 0
        v = v.view(*g.shape[:5], 8, 2)
        gbx = gb.expand(*g.shape[:4], 32, 1).reshape(*g.shape[:4], 32, 1, 1).expand(*g.shape[:4], 32, 1, 2)
        v = torch.cat([v, gbx], dim=5).to(torch.int64)
        vs = v.view(*g.shape[:5], 3, 3, 2)
        sh = torch.tensor([0, 5, 10], device=dev, dtype=torch.int64).view(3, 1) + torch.tensor([0, 16], device=dev, dtype=torch.int64).view(1, 2)
        w = (vs << sh).sum(dim=(6, 7))
        del v, vs
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)
        outs.append(w.permute(0, 1, 2, 3, 5, 4).contiguous().view(torch.uint8).view(-1))       # e kc P h c lp
    c0 = (((base0 << 4) + (V8_SCALE_CEXP << 7)) * 0x10001) & 0xFFFFFFFF
    ok = ok and "c3" not in _V8_FORCE
    for g, w in zip(groups, outs):   # s55: decode every group and compare with the scale bytes (nonzero ones: zero scales are don't-care)
        if not ok:
            break
        f = w.view(torch.int32).view(*g.shape[:4], 3, 32).permute(0, 1, 2, 3, 5, 4).to(torch.int64) & 0xFFFFFFFF
        sh = (torch.arange(3, device=f.device) * 5).view(3, 1) + (torch.arange(2, device=f.device) * 16).view(1, 2)
        fl = ((f.unsqueeze(-1).unsqueeze(-1) >> sh) & 31).reshape(*g.shape[:5], 9, 2)          # slot (word c, field s), rh
        dec = fl[..., :8, :].reshape(g.shape) + fl[..., 8:, 0].reshape(*g.shape[:5], 1) + base0
        ok = bool(torch.equal(torch.where(g > 0, dec, torch.zeros_like(dec)), g.to(torch.int64)))
        del f, fl, dec
    del groups
    return {GM: (outs[2 * i], outs[2 * i + 1]) for i, GM in enumerate(GMS)}, c0, ok


def V8_c4(packs, E, I, H, dev):
    """C4 5-bit scale layouts (moe_s33) for V8_SC4, built on the CPU: per unit-stage (NMT m-tiles x 512 k) NMT groups x 320 B
    (lane words w0 / w1: 3 pairs at bits 1/6/11 (+16) and bit 4 of pair 6 / 7 at bit 0 (+16); halfword h: low nibbles of pairs
    6 / 7) then the NMT group base bytes, padded to 128 B. v = byte - group_min (zero scale -> 0). Returns {(NMT, GM): (w13, w2)};
    every group must fit (asserted)."""
    out = {}
    for NMT, GM in sorted({(c[0] * c[2], 4 if c[3] == 4 else 2) for c in V8_SC4}):
        GK = 4 // GM
        arrs = []
        for t, nmt in ((packs[1], 2 * I // 16), (packs[3], H // 16)):
            b = t.cpu().view(E, 8, nmt // GM, GM, 4 // GK, GK, 32, 2, 2).to(torch.int32)        # e kc Q m H kgl lp qd rh
            b = b.permute(0, 1, 2, 4, 6, 3, 5, 7, 8).reshape(E, 8, nmt // NMT, NMT, 32, 8, 2)   # e kc u gi lp slot rh
            big = torch.where(b > 0, b, torch.full_like(b, 1 << 20))
            gmin = big.amin(dim=(4, 5, 6), keepdim=True)
            del big
            gmin = torch.where(gmin >= (1 << 20), torch.zeros_like(gmin), gmin)
            v = torch.where(b > 0, b - gmin, torch.zeros_like(b)).to(torch.int64)
            del b
            if not (int(v.max()) <= 31 and int(gmin.max()) <= 255 and int(v.min()) >= 0) or "c4" in _V8_FORCE:
                return {}, False   # s55: some group does not fit C4: the SC4 configs run with 8-bit scales
            L, U = v[..., 0], v[..., 1]                                                          # e kc u gi lp slot
            w0 = torch.zeros(L.shape[:-1], dtype=torch.int64); w1 = torch.zeros_like(w0)
            for sl in range(3):
                w0 |= (L[..., sl] << (1 + 5 * sl)) | (U[..., sl] << (17 + 5 * sl))
                w1 |= (L[..., 3 + sl] << (1 + 5 * sl)) | (U[..., 3 + sl] << (17 + 5 * sl))
            w0 |= ((L[..., 6] >> 4) & 1) | (((U[..., 6] >> 4) & 1) << 16)
            w1 |= ((L[..., 7] >> 4) & 1) | (((U[..., 7] >> 4) & 1) << 16)
            hh = ((L[..., 6] & 15) << 4) | (L[..., 7] & 15) | ((U[..., 6] & 15) << 12) | ((U[..., 7] & 15) << 8)
            del v, L, U
            w0 = torch.where(w0 >= 2 ** 31, w0 - 2 ** 32, w0).to(torch.int32)
            w1 = torch.where(w1 >= 2 ** 31, w1 - 2 ** 32, w1).to(torch.int32)
            hh = torch.where(hh >= 2 ** 15, hh - 2 ** 16, hh).to(torch.int16)
            nu = nmt // NMT
            gb = gmin.view(E, 8, nu, NMT).to(torch.uint8)
            SB = (NMT * 320 + 16 + 127) // 128 * 128
            side = torch.zeros((E, 8, nu, SB - NMT * 320), dtype=torch.uint8); side[..., :NMT] = gb
            body = torch.cat([w0.view(torch.uint8).view(E, 8, nu, NMT, 128), w1.view(torch.uint8).view(E, 8, nu, NMT, 128),
                              hh.view(torch.uint8).view(E, 8, nu, NMT, 64)], dim=4).view(E, 8, nu, NMT * 320)
            arrs.append(torch.cat([body, side], dim=3).contiguous().view(-1))
            del w0, w1, hh, body, side, gmin, gb
        out[(NMT, GM)] = tuple(a.to(dev) for a in arrs)
        del arrs
        for t, nmt, a in ((packs[1], 2 * I // 16, out[(NMT, GM)][0]), (packs[3], H // 16, out[(NMT, GM)][1])):   # s55: decode + compare
            nu = nmt // NMT
            SB = (NMT * 320 + 16 + 127) // 128 * 128
            b = t.view(E, 8, nmt // GM, GM, 4 // GK, GK, 32, 2, 2).to(torch.int64)
            b = b.permute(0, 1, 2, 4, 6, 3, 5, 7, 8).reshape(E, 8, nu, NMT, 32, 8, 2)
            a = a.view(E, 8, nu, SB)
            body = a[..., :NMT * 320].reshape(E, 8, nu, NMT, 320)
            w0 = body[..., :128].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            w1 = body[..., 128:256].contiguous().view(torch.int32).to(torch.int64) & 0xFFFFFFFF
            hh = body[..., 256:].contiguous().view(torch.int16).to(torch.int64) & 0xFFFF
            L = [(w0 >> (1 + 5 * s)) & 31 for s in range(3)] + [(w1 >> (1 + 5 * s)) & 31 for s in range(3)]
            U = [(w0 >> (17 + 5 * s)) & 31 for s in range(3)] + [(w1 >> (17 + 5 * s)) & 31 for s in range(3)]
            L += [((w0 & 1) << 4) | ((hh >> 4) & 15), ((w1 & 1) << 4) | (hh & 15)]
            U += [(((w0 >> 16) & 1) << 4) | ((hh >> 12) & 15), (((w1 >> 16) & 1) << 4) | ((hh >> 8) & 15)]
            dec = torch.stack([torch.stack(L, -1), torch.stack(U, -1)], -1) + a[..., NMT * 320:NMT * 320 + NMT].to(torch.int64).view(E, 8, nu, NMT, 1, 1, 1)
            if not bool(torch.equal(torch.where(b > 0, dec, torch.zeros_like(dec)), b)):
                return {}, False
            del b, body, w0, w1, hh, L, U, dec
    return out, True


def V8_c3x(packs, E, I, H, dev):
    """C3X 5-bit scale layout for b1y (moe_s32c b1x), built on the CPU: per (expert, kc, m-tile pair P, kgroup pair H) 3 words
    x 32 lanes, 16 single 5-bit fields (6 per word, slot 16 = group base) in the order b1y reads them. fp32 scale bits =
    (field << 20) + (base << 20) + c0b. Returns ((w13, w2), c0b); every group must fit (asserted)."""
    h = torch.arange(32)
    g_, t4 = h >> 2, h & 3
    bsel = torch.stack([2 * (t4 >> 1), 4 + 2 * (t4 >> 1), 2 * (t4 >> 1) + 1, 5 + 2 * (t4 >> 1)], 1)    # [32][4]
    sl = torch.arange(16)
    gi_, m_, j_ = sl >> 3, (sl >> 2) & 1, sl & 3
    pos = m_.view(1, 16) * 256 + gi_.view(1, 16) * 128 + ((t4 & 1) * 64 + g_ * 8).view(32, 1) + bsel[:, j_]   # [32][16]
    outs = []
    for t, nmt in ((packs[1], 2 * I // 16), (packs[3], H // 16)):
        b = t.cpu().view(E, 8, nmt // 2, 2, 2, 2, 128).permute(0, 1, 2, 4, 3, 5, 6).reshape(E, 8, nmt // 2, 2, 512)   # e kc P H (m gi w)
        outs.append(b[..., pos.view(-1)].view(E, 8, nmt // 2, 2, 32, 16).to(torch.int32))
        del b
    nzm = [o[o > 0] for o in outs]
    xb0 = min(int(z.min()) for z in nzm if z.numel()) if any(z.numel() for z in nzm) else 1
    del nzm
    res = []
    for gv in outs:
        big = torch.where(gv > 0, gv, torch.full_like(gv, 1 << 20))
        gmin = big.amin(dim=(4, 5), keepdim=True)
        del big
        gmin = torch.where(gmin >= (1 << 20), torch.full_like(gmin, xb0), gmin)
        gb = gmin - xb0
        v = torch.where(gv > 0, gv - gmin, torch.zeros_like(gv))
        if not (int(gb.max()) <= 31 and int(gb.min()) >= 0 and int(v.max()) <= 31) or "c3x" in _V8_FORCE:
            return None, 0, False   # s55: T == 1 then runs the T 2..8 chain (DEC MoE) instead of b1y
        v = torch.cat([v, gb.expand(*gv.shape[:5], 1), torch.zeros_like(v[..., :1])], dim=5).to(torch.int64)   # 18 slots
        sh = torch.arange(6, dtype=torch.int64) * 5
        w = (v.view(*gv.shape[:5], 3, 6) << sh).sum(-1)                                      # e kc P H lane c
        del v
        w = torch.where(w >= 2 ** 31, w - 2 ** 32, w).to(torch.int32)
        res.append(w.permute(0, 1, 2, 3, 5, 4).contiguous().view(torch.uint8).view(-1))      # e kc P H c lane
        del w, gmin, gb
    for gv, r in zip(outs, res):   # s55: decode + compare (nonzero scale bytes)
        f = r.view(torch.int32).view(*gv.shape[:4], 3, 32).permute(0, 1, 2, 3, 5, 4).to(torch.int64) & 0xFFFFFFFF
        fl = ((f.unsqueeze(-1) >> (torch.arange(6, dtype=torch.int64) * 5)) & 31).reshape(*gv.shape[:5], 18)
        dec = fl[..., :16] + fl[..., 16:17] + xb0
        if not bool(torch.equal(torch.where(gv > 0, dec, torch.zeros_like(dec)), gv.to(torch.int64))):
            return None, 0, False
        del f, fl, dec
    del outs
    c0b = ((xb0 << 20) + ((V8_SCALE_CEXP - 100) << 23)) & 0xFFFFFFFF
    return tuple(r.to(dev) for r in res), c0b, True


def V8_prepare(weights):
    dev = weights["w13"].device
    E, I = 32, 4096
    MAP = V8_bit_map()
    w13q, w13s, w2q, w2s = [], [], [], []
    for e in range(E):
        w = weights["w13"][e]
        sf = weights["w13_sf"][e]
        w = torch.stack([w[:I].view(I // 16, 16, -1), w[I:].view(I // 16, 16, -1)], 1).reshape(2 * I, -1)
        sf = torch.stack([sf[:I].view(I // 16, 16, -1), sf[I:].view(I // 16, 16, -1)], 1).reshape(2 * I, -1)
        a, b = V8_pack_matrix(w, sf, MAP)
        w13q.append(a); w13s.append(b)
        a, b = V8_pack_matrix(weights["w2"][e], weights["w2_sf"][e], MAP)
        w2q.append(a); w2s.append(b)
    packs = (torch.stack(w13q).contiguous(), torch.stack(w13s).contiguous(), torch.stack(w2q).contiguous(), torch.stack(w2s).contiguous())
    del w13q, w13s, w2q, w2s
    return {"w13q": packs[0], "w13s": packs[1], "w2q": packs[2], "w2s": packs[3], "tmaps": V8_tmaps(packs, E),
            "gs13": weights["w13_gs"][:E].float().clone(), "gs2": weights["w2_gs"][:E].float().clone(),
            "nw": (weights["post_expert_norm"].float() + 1.0).contiguous(),
            "ctrg": torch.zeros((2 * 512 + 32,), dtype=torch.int32, device=dev),  # generation-word counter sets
            "kscr": torch.zeros((4 << 20,), dtype=torch.float32, device=dev), "kflag": torch.zeros((1 << 16,), dtype=torch.int32, device=dev),
            "ksn": torch.full(((1 << 21) + (1 << 20),), 0x7FBADBAD, dtype=torch.int32, device=dev).view(torch.float32),  # MID16 sentinel K-split partials
            "E": E, "I": I, "H": 4096, "nsm": torch.cuda.get_device_properties(dev).multi_processor_count}


def V8_moe(x, ids, tw, local_start, st):
    """routed experts (local_start read on the device); x bf16 [M, 4096], ids int32 [M, 8] global ids, tw fp32 [M, 8]."""
    M = x.shape[0]
    E, I, H = st["E"], st["I"], st["H"]
    P = M * TOP_K
    dev = x.device
    inter = torch.empty((I // 512, P, 512 + 8), dtype=torch.bfloat16, device=dev)
    y = torch.empty((P, H), dtype=torch.bfloat16, device=dev)
    ssq = torch.empty((P,), dtype=torch.float32, device=dev)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    gtp_n = 2 * ((P + 7) // 8 * 8)
    ov_ = _sw("moe", M)
    wg_ = (ov_ == "WG") if ov_ else (M >= V8_VERWG_MIN)
    pick_ = {"DEC": V8_DEC_CMP, "MIDC": V8_MID_CMP, "MID16": V8_MID16, "VERA": V8_VERA}.get(ov_) or V8_pick(M)
    if not wg_ and pick_ == V8_VERA:   # VERA: per-CTA private routing tables (moe s50 ptab)
        c_ = V8_VERA; i_ = V8_CONFIGS.index(c_); k_ = (st["scl"], i_, P)
        if k_ not in _V8_GRIDS:
            _V8_GRIDS[k_] = V8_grid(_v8_attr(i_, st), c_, P, st["nsm"], (c_[2] * c_[3] + 1 + V8_ne(c_)) * 32, st["scl"][i_])
        gtp_n *= _V8_GRIDS[k_]
    gtp = torch.empty((gtp_n,), dtype=torch.int16, device=dev)
    x = x.contiguous()
    gmul = 2.0 ** (126 - V8_SCALE_Y)
    if wg_:   # verwg: hot experts' half stages through tensor maps (RS wgmma), geometry of V8_WG
        fw = _v8_attr("wg", st)
        v8 = V8_ext if st.get("v8x") is None else st["v8x"]
        sm = V8_smem(V8_WG, P) + 3 * ((M + 15) & ~15) + 64
        assert sm + fw[1] <= 232448, ("verwg smem", M)
        nthr = (V8_WG[2] * V8_WG[3] + 2) * 32
        key = (st["scl"], "wg", P)
        if key not in _V8_GRIDS:
            _V8_GRIDS[key] = V8_grid(fw, V8_WG, P, st["nsm"], (V8_WG[2] * V8_WG[3] + 1 + V8_ne(V8_WG)) * 32)
        nhc = P // 64 + E // 2 + 1
        xg = torch.empty((nhc * 524288,), dtype=torch.uint8, device=dev)
        ih = torch.empty((nhc * 524288,), dtype=torch.uint8, device=dev)
        tmb = st["tmaps"]
        r = v8.run_wg(_V8_GRIDS[key], nthr, sm, 1, st["w13q"], st["w13s"], st["w2q"], st["w2s"], st["gs13"], st["gs2"], st["nw"],
                          x, ids, tw, inter, y, ssq, st["ctrg"], out, gtp, M, E, local_start, 2, gmul, POST_NORM_EPS,
                          tmb[512:640], tmb[640:768], tmb[768:896], tmb[896:1024], xg, ih, 11,
                          min(int(_sw("ksv", M, V8_KSV) * _V8_GRIDS[key]), st["kscr"].numel() // 8192, st["kflag"].numel() // 8) | (1 << 27),
                          st["kscr"], st["kflag"])
        assert r == 0, ("verwg", r)
        return out
    c = pick_
    idx = V8_CONFIGS.index(c)
    sc = st["scl"][idx]
    fa = _v8_attr(idx, st)
    assert V8_smem(c, P, sc) + fa[1] <= 232448, (c, P)
    nthr = (c[2] * c[3] + 1 + V8_ne(c)) * 32
    key = (st["scl"], idx, P)
    if key not in _V8_GRIDS:
        _V8_GRIDS[key] = V8_grid(fa, c, P, st["nsm"], nthr, sc)
    grid = _V8_GRIDS[key]
    per = c[2] * c[0] * c[1] * 4 * 32   # K-split work items (partial sums in kscr / ksn, flags in kflag)
    if c == V8_MID16:
        xk = min(int(_sw("ks", M, V8_KSPLIT) * grid), (1 << 21) // per)
        cap = (1 << 21) // (3 * per)
        assert grid * per <= st["ksn"].numel() - (1 << 21)   # s57 KF: CTA-private fp32 staging of half 2
    else:
        xk = min(int(_sw("ks", M, V8_KSPLIT) * grid), st["kscr"].numel() // per, st["kflag"].numel() // c[2])
        cap = min(st["kscr"].numel() // (3 * per), 63488 // c[2])
    if c in V8_QSPL:   # s56 QSPL fields: XK bits 0-11, XQ 12-23, log2 pieces 24-25
        qa, qq, qp = _sw("qs", M, V8_QSPL[c])
        xq = min(int(qq * grid), cap, 4095)
        xk = min(int(qa * grid), cap - xq, 4095) | (xq << 12) | ({2: 1, 4: 2}[qp] << 24)
    if sc == 2:
        s13, s2, c0 = st["sc4"][(c[0] * c[2], 4 if c[3] == 4 else 2)] + (st["c04"],)
    elif sc == 1:
        s13, s2, c0 = st["sc"][4 if c[3] == 4 else 2] + (st["c0"],)
    else:   # s55 fallback: plain 8-bit scale bytes of the pack
        s13, s2, c0 = st["w13s"], st["w2s"], 0
    v8 = V8_ext if st.get("v8x") is None else st["v8x"]
    r = v8.run(idx, grid, nthr, V8_smem(c, P, sc), 1, st["w13q"], s13, st["w2q"], s2, st["gs13"], st["gs2"], st["nw"],
                   x, ids, tw, inter, y, ssq, st["ctrg"], out, gtp,
                   M, E, local_start, 2, gmul, POST_NORM_EPS, xk | V8_FO.get(c, 0) | ((1 << 27) if ((5 <= M <= 32 or M >= 33) and _sw("erl", M, 1)) else 0), st["ksn"] if c == V8_MID16 else st["kscr"], st["kflag"], c0)
    assert r == 0, ("moe", r)
    return out


# ---- skc: FP32 split-K GEMM for T 65..256 (BF16 weight copies) --------------------------------------------------------
# (BN, NS, SG, STF, MODE): tile BN x (64 or 128 rows) x SG K splits per tile (asymmetric: split 1 pushes its FP32
# partial to ws + release ticket in cnt, split 0 adds it, rounds once and stores); STF = stages | owner K share << 8;
# MODE bits: 65536 release ticket, 131072 16-byte stores, 262144 asymmetric split, 8388608 FP32 output,
# 33554432 launch_dependents after the mainloop (the next kernel launches while the CTAs drain).
SKC_ROUTES = {
    "qkv": [(65, 128, (72, 0, 2, 34828, 34406400)), (129, 256, (144, 0, 2, 34824, 33882112))],
    "pr": [(65, 128, (72, 0, 1, 12, 42532864)), (129, 192, (144, 1, 2, 34822, 42270720)), (193, 256, (144, 0, 1, 8, 42008576))],   # s73: full-K pr (no split-K exchange) at T 193..256 and T 65..128 (BN72 pack)
    "unp": [(65, 128, (128, 0, 1, 7, 34209792)), (129, 256, (128, 1, 1, 6, 34209792))],
}


def _skc_pack(w, bn):
    """[N, K] bf16 -> per (N tile, 64-col K block) contiguous BN x 64 blocks in the SW128 smem layout (lossless reorder)."""
    n, k = w.shape
    t = w.reshape(n // bn, bn, k // 64, 64).permute(0, 2, 1, 3).contiguous()
    t = t.view(n // bn, k // 64, bn, 8, 8)
    r = torch.arange(bn, device=w.device).view(bn, 1)
    pp = torch.arange(8, device=w.device).view(1, 8)
    t = torch.gather(t, 3, (pp ^ (r & 7)).view(1, 1, bn, 8, 1).expand(t.shape))
    return t.contiguous().view(-1, 64)


def _skc_prepare(state, weights):
    src = {"qkv": weights["qkv_gate"], "pr": state["pool_router"], "unp": weights["unpooler"]}
    packs = {(l, c[0]): None for l, rs in SKC_ROUTES.items() for _, _, c in rs}
    for l, bn in packs:
        packs[(l, bn)] = _skc_pack(src[l].contiguous(), bn)
    state["skc"] = dict(w=packs, n={l: src[l].shape[0] for l in src}, ws=torch.empty(6 << 20, dtype=torch.float32, device=src["qkv"].device),
                        cnt=torch.zeros(1024, dtype=torch.int32, device=src["qkv"].device),
                        racc=torch.zeros(2048, dtype=torch.float32, device=src["qkv"].device))   # s73 bdf row sums (2 generations)


def _skc(x, state, layer):
    sk = state["skc"]
    m = x.shape[0]
    c = _sw("skc_" + layer, m) or next(c for lo, hi, c in SKC_ROUTES[layer] if lo <= m <= hi)
    c = tuple(c)
    n = sk["n"][layer]
    out = torch.empty((m, n), dtype=torch.float32 if c[4] & 8388608 else torch.bfloat16, device=x.device)
    SKC_ext.skc_gemm(sk["w"][(layer, c[0])], x, out, n, c[0], c[1], c[2], c[3], c[4], sk["ws"], sk["cnt"])
    return out


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


def _res_coeffs(gate):
    w = gate.float() / 0.3
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


# ---- prepare / kernel_fn ----------------------------------------------------------------------------------------------
def prepare(weights):
    device = weights["qkv_gate"].device
    assert torch.cuda.get_device_properties(device).multi_processor_count >= 132, "needs an H100/H200-class GPU (132 SMs)"
    f32 = dict(dtype=torch.float32, device=device)
    i32 = dict(dtype=torch.int32, device=device)
    state = {
        "res1": _res_coeffs(weights["attn_residual_gate"]),
        "res2": _res_coeffs(weights["ffn_residual_gate"]),
        "pre_ffn_w": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
        "post_ffn_w": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
        "next_pre_attn_w": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
        "pre_expert_w": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
        "router_bias": weights["router_bias"].float().contiguous(),
        "side_stream": torch.cuda.Stream(device),
        "o_ow": OW_pack(weights["o"].contiguous()),
        "wk": WK_prepare(weights),
        # FP32 accumulators (red.add targets; each chain re-zeroes them for the next call)
        "acc": torch.zeros(8 * (4096 + 256 + 1024), **f32),         # T <= 8 pooler | logits (zeroed by the o kernels)
        "acc_qkv": torch.zeros(32 * 2304, **f32),                   # qkv T <= 32 (zeroed by the pooler kernels)
        "acc_sk": torch.zeros(32 * (4096 + 256 + 8192), **f32),     # T 9..32 pooler | logits (zeroed by ow+bd)
        # grid-barrier counters / partial slots of the fused kernels
        "wx_ws": (torch.zeros(132 * 256, **f32), torch.zeros(16, **i32)),
        "owbd_ws": (torch.zeros(132 * 32 * 4, **f32), torch.zeros(1, **i32)),
        "owl_sums": torch.zeros(140000, **f32),
        "owl_ctr": torch.zeros(1, **i32),
        "ubd2_ws": (torch.zeros(8 * 1024, **f32), torch.zeros(128 * 8 * 4 + 128 * 16, **f32), torch.zeros(1, **i32)),
        "ubx_ws": (torch.zeros(128 * 32 * 4, **f32), torch.zeros(1, **i32)),
        "b1y_ws": (torch.zeros(8 * 4096, dtype=torch.bfloat16, device=device), torch.zeros(8 * 4096, **f32), torch.zeros(64, **i32)),
        "b1x_ws": (torch.zeros(2048, **f32), torch.zeros(132 * 4, **f32), torch.zeros(8 * 4096, **f32)),
        "uv8_ws": (torch.zeros(16, 8192, dtype=torch.bfloat16, device=device), torch.zeros(8 * 8192, **f32), torch.zeros(16 * 8 * 4, **f32)),
        "owx_ws": (torch.zeros(8192 + 1024, **f32), torch.zeros(64, **f32), torch.zeros(4352 * 2, **f32)),   # a | scalars | (U, V) (b1y re-zeroes)
        "wkl_sync": torch.zeros(1, **i32),
        "rinv": _rope_inv(_ROPE_THETA, device),   # s51 it: RoPE inv_freq table (config constant)
        "rt_done": torch.zeros(2, **i32),   # router programs' release counter (otl4r acquires, then resets)
    }
    state["moe"] = V8_prepare(weights)
    mv = state["moe"]
    packs = (mv["w13q"], mv["w13s"], mv["w2q"], mv["w2s"])
    mv["sc"], mv["c0"], ok3 = V8_c3(packs, mv["E"], mv["I"], mv["H"], device)
    mv["c04"] = ((V8_SCALE_CEXP << 7) * 0x10001) & 0xFFFFFFFF
    mv["sc4"], ok4 = V8_c4(packs, mv["E"], mv["I"], mv["H"], device)
    mv["scx"], mv["c0b"], okx = V8_c3x(packs, mv["E"], mv["I"], mv["H"], device)
    del packs
    # s55: a scale layout that does not fit (or does not decode back exactly) is replaced by the 8-bit scale bytes
    mv["scl"] = tuple((2 if ok4 else 0) if c in V8_SC4 else (1 if ok3 else 0) for c in V8_CONFIGS)
    mv["b1ok"] = True   # s66: b1y runs on the 8-bit scale bytes when C3X does not fit
    mv["b1s8"] = not okx
    if not okx:
        mv["scx"], mv["c0b"] = (mv["w13s"], mv["w2s"]), ((V8_SCALE_CEXP - 100) << 23) & 0xFFFFFFFF
    if not ok3:
        mv["sc"] = {}
    v8x_fut = _cf.ThreadPoolExecutor(max_workers=1).submit(_v8_build, mv["scl"]) if mv["scl"] != V8_SCL0 else None   # s66: own thread
    qexc = WX_exc(weights["qkv_gate"].contiguous())
    state["wx_pl"] = WX_plist(qexc, device)
    state["w13_q"] = (W13_fxs(state["wk"]["qkv_gate"]), W13_plist(qexc, 2304, 8192, device, 3))
    assert state["wx_pl"] is not None and state["w13_q"][1] is not None, "qkv patch lists"
    del qexc
    pexc = WX_exc(weights["pooler"].contiguous())
    state["w13_p"] = (W13_fxs(state["wk"]["pooler"]), W13_plist(pexc, 4096, 8192, device, 2))
    assert state["w13_p"][1] is not None, "pooler patch list"
    del pexc
    r32 = weights["router"].float()
    rhi = r32.to(torch.bfloat16)
    rlo = (r32 - rhi.float()).to(torch.bfloat16)
    ph, pl_ = WK_pack(rhi.contiguous()), WK_pack(rlo.contiguous())
    del r32, rhi, rlo
    state["w13_r"] = (torch.cat([ph["wp"], pl_["wp"]]).contiguous(), torch.cat([ph["wt"], pl_["wt"]]).contiguous(),
                      ph["t0"], pl_["t0"], ph["oscale"], pl_["oscale"])
    del ph, pl_
    wk = state["wk"]
    pr = wk["pr"]
    state["owp_w12"] = (wk["pr_buf"], [float(p["oscale"]) for p in pr], [int(p[k]) for p in pr for k in ("t0", "t1")])
    # BF16 copies (same precision) for the T >= 33 GEMMs: unpooler (cuBLAS), [pooler | router hi | router lo]
    # (cuBLAS / skc with FP32 output; its hi / lo rows also feed the Triton router at T 9..32)
    state["b16_unp"] = weights["unpooler"].contiguous()
    r = weights["router"].float()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    state["pool_router"] = torch.cat([weights["pooler"], hi, lo], 0).contiguous()
    del r, hi, lo
    state["router_hi"] = state["pool_router"][4096:4096 + 256]
    state["router_lo"] = state["pool_router"][4096 + 256:4096 + 512]
    _skc_prepare(state, weights)
    mv = state["moe"]
    _up = state["wk"]["unpooler"]["wp"].data_ptr()
    _cx = [(_up & 0xFFFFFFFF), (_up >> 32), 4]
    mv["ctrg"][2 * 512 + 24:2 * 512 + 27].copy_(torch.tensor([v - (1 << 32) if v >= (1 << 31) else v for v in _cx], dtype=torch.int32))
    mv["v8x"] = None if v8x_fut is None else v8x_fut.result()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return state


def _qkv(x, state, T):
    if _sw("qk", T) == "wkl" and T <= 64:
        T_ = 33
    else:
        T_ = T
    if T_ <= 8:      # wx: FP32 plain stores into acc_qkv (zeroed by nothing: no red.add)
        out = state["acc_qkv"][:T * 2304].view(T, 2304)
        pk = state["wk"]["qkv_gate"]
        WX_ext.wx_gemm_l(pk["wp"], state["wx_pl"], x, out, pk["oscale"], pk["t0"], state["wx_ws"][0], state["wx_ws"][1])
        return out
    if T_ <= 32:   # wk13y (cl 3): patch tails at T <= 16, exception list (+ reduce-scatter) at T 17..32
        out = state["acc_qkv"][:T * 2304].view(T, 2304)
        pk = state["wk"]["qkv_gate"]
        fxs, pl = state["w13_q"]
        W13_ext.w13_gemm(pk["wp"], pk["wt"] if T <= 16 else pl, x, out, pk["oscale"], pk["t0"], fxs, T > 16)
        return out
    if T_ <= 64:     # wkl: 12-bit register-A wgmma, FP32 out
        pk = state["wk"]["qkv_gate"]
        out = torch.empty((T, 2304), dtype=torch.float32, device=x.device)
        r = WKL_ext.wkl_gemm(pk["wp"], pk["wt"], x, out, pk["oscale"], pk["t0"], state["wkl_sync"])
        assert r == 0, ("wkl", r)
        return out
    return _skc(x, state, "qkv")


def kernel_fn(data, state):
    cfg = data["config"]
    T = cfg["tokens"]
    assert 1 <= T <= 256 and cfg["q_len"] in (1, 8) and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
    assert cfg["q_len"] == 1 or float(cfg["kv_scale"]) >= 1.0 / 512
    x = data["attn_input"].contiguous()
    qkv = _qkv(x, state, T)
    o = AT_attention(qkv, data, cfg, state['rinv'])
    stream = data["stream"].contiguous()
    a1, b1 = state["res1"]
    dev = x.device
    fr_ = _sw("ffn", T)
    if fr_ == "large" and 9 <= T <= 32 and _sw("qk", T) != "wkl":   # w13 red.adds into acc_qkv; only the T 9..32 pooler re-zeroes it
        state["acc_qkv"][:T * 2304].zero_()
    if fr_ == "uv8" and T <= 8:
        return _uv8(o, data, state, T)
    if T == 1 and fr_ != "large":
        if state["moe"]["b1ok"]:
            return _b1x(o, data, state)
        return _uv8(o, data, state, 1)   # s55: scales do not fit C3X: the T 2..8 chain (8-bit or C4 MoE scales)
    if T <= 8 and fr_ != "large":   # u / v: ow without its grid barrier; the pooler applies r1 / r2 (gen_uv8)
        return _uv8(o, data, state, T)
    if T >= 33 or fr_ == "large":   # owl: o-proj + first boundary in one kernel (128 CTAs, one grid barrier)
        ffn_input = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        new_stream = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
        r = S10_ext.owl(state["o_ow"], o, ffn_input, stream, a1, b1, state["pre_ffn_w"], new_stream,
                        state["owl_sums"], state["owl_ctr"], POST_NORM_EPS, RMS_EPS)
        assert r == 0, ("owl", r)
        return _ffn_large(data, state, ffn_input, new_stream, T)
    # T 9..32: ow + first boundary (zeroes the pooler / logits accumulators of this T range)
    ffn_input = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    new_stream = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    r = OW_ext.ow_gemm_bd(state["o_ow"], o, ffn_input, stream, a1, b1, state["pre_ffn_w"], new_stream,
                          state["owbd_ws"][0], state["owbd_ws"][1], POST_NORM_EPS, RMS_EPS, state["acc_sk"])
    assert r == 0, ("ow_bd", r)
    return _ffn_mid(data, state, ffn_input, new_stream, T)


def _ffn_mid(data, state, ffn_input, stream, T):
    """T 9..32: pooler (wk5) on the main stream, router on the side stream, then otl4r (norm + routing)."""
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    pout = state["acc_sk"][:T * 4096].view(T, 4096)
    plog = state["acc_sk"][32 * 4096:32 * 4096 + T * 256].view(T, 256)
    side_stream.wait_stream(main_stream)
    WK9_gemm(ffn_input, state, pout)
    with torch.cuda.stream(side_stream):
        target = _router(ffn_input, state["router_hi"], state["router_lo"], state["rt_done"], plog)   # Triton hi/lo split-K
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        plog.record_stream(main_stream)
    xn, ids, tw = _otl(pout, plog, state, T, target)
    return _ffn_tail(data, state, xn, ids, tw, stream, T)


def _uv8(o, data, state, T):
    a1, b1 = state["res1"]
    xuv, ab8, sc8 = state["uv8_ws"]
    r = OW_ext.ow_uv(state["o_ow"], o, xuv, data["stream"], a1, b1, state["pre_ffn_w"], ab8, sc8, state["owbd_ws"][1], state["acc"])
    assert r == 0, ("ow_uv", r)
    pout, plog = _acc_view(state, "pooler", T), _acc_view(state, "logits", T)
    pk, rr = state["wk"]["pooler"], state["w13_r"]
    W13_ext.w13_poolr_uv(pk["wp"], state["w13_p"][1], xuv, pout, pk["oscale"], pk["t0"], state["w13_p"][0],
                         rr[0], rr[1], plog, state["rt_done"], rr[2], rr[3], rr[4], rr[5], sc8, T, POST_NORM_EPS, RMS_EPS)
    xn, ids, tw = _otl(pout, plog, state, T, 512)
    return _ffn_tail(data, state, xn, ids, tw, data["stream"], T, uv=[data["stream"], a1, b1, ab8, sc8])


def _ffn_large(data, state, ffn_input, stream, T):
    """T 33..256: [pooler | router hi | router lo] in one GEMM with FP32 output, then nrl (norm + routing)."""
    dev = ffn_input.device
    if T >= 65 and _sw("prk", T) != "mm":
        pr = _skc(ffn_input, state, "pr")
    else:
        pr = torch.mm(ffn_input, state["pool_router"].t(), out_dtype=torch.float32)
    xn = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    tw = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
    r = S10_ext.nrl(pr, pr[:, D_EXPERT:], N_EXPERTS, state["pre_expert_w"], state["router_bias"], xn, ids, tw, RMS_EPS, state["moe"]["ctrg"], state["moe"]["kflag"][63488:])
    assert r == 0, ("nrl", r)
    return _ffn_tail(data, state, xn, ids, tw, stream, T)


def _b1x(o, data, state):
    """T == 1: owp (o + boundary + pooler/router, no routing tail) then b1y (routing + norm + MoE + unpooler + boundary)."""
    a1, b1 = state["res1"]
    pw, osc, tt = state["owp_w12"]
    ab, sc, uv = state["owx_ws"]
    r = OWX_ext.owx(state["o_ow"], o, data["stream"], a1, b1, state["pre_ffn_w"], ab, sc, uv, pw, osc, tt, state["b1y_ws"][2])
    assert r == 0, ("owx", r)
    ids = torch.empty((1, TOP_K), dtype=torch.int32, device=o.device)
    tw = torch.empty((1, TOP_K), dtype=torch.float32, device=o.device)
    mv = state["moe"]
    a2, b2 = state["res2"]
    pu = state["wk"]["unpooler"]
    out = torch.empty((1, HIDDEN), dtype=torch.bfloat16, device=o.device)
    stream2 = torch.empty((1, HIDDEN), dtype=torch.float32, device=o.device)
    bx, yw = state["b1x_ws"], state["b1y_ws"]
    xs13, xs2 = mv["scx"]
    r = B1Y_ext.b1y_run(128, 221184, mv["w13q"], xs13, mv["w2q"], xs2, mv["gs13"], mv["gs2"], mv["nw"],
                        yw[0], yw[1], yw[2], mv["E"], data["local_start"], 2.0 ** (126 - V8_SCALE_Y), POST_NORM_EPS,
                        state["pre_expert_w"], state["router_bias"],
                        RMS_EPS, ids, tw, pu["wp"], pu["wt"], pu["oscale"], pu["t0"], a2, b2, state["post_ffn_w"],
                        state["next_pre_attn_w"], stream2, out, bx[0], bx[1], POST_NORM_EPS, RMS_EPS, mv["c0b"],
                        uv, sc, ab, data["stream"], a1, b1, 1 if mv["b1s8"] else 0)
    assert r == 0, ("b1y", r)
    return out, stream2, ids


def _ffn_tail(data, state, xn, ids, tw, stream, T, uv=None):
    """experts, then unpooler + second boundary (+ the next layer's pre-attention norm)."""
    y = V8_moe(xn, ids, tw, data["local_start"], state["moe"])
    a2, b2 = state["res2"]
    dev = stream.device
    new_stream = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    out = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    pu = state["wk"]["unpooler"]
    unpk = _sw("unpk", T)
    if T <= 8 and uv is not None and unpk != "mm":      # ubd2 (uv mode): sliced unpooler (rows 0..1023: the all-gather's other columns are zero) + boundary
        ws = state["ubd2_ws"]
        r = OW_ext.ubd2(pu["wp"], pu["wt"], pu["oscale"], pu["t0"], y, stream, a2, b2, state["post_ffn_w"], state["next_pre_attn_w"],
                        new_stream, out, ws[0], ws[1], ws[2], POST_NORM_EPS, RMS_EPS, uv)
        assert r == 0, ("ubd2", r)
        return out, new_stream, ids
    if 9 <= T <= 32 and unpk != "mm":     # ubx: full unpooler (12-bit) + boundary in one kernel (clusters of 2, grid barrier)
        ws = state["ubx_ws"]
        r = UBX_ext.ubx(pu["wp"], pu["wt"], pu["oscale"], pu["t0"], y, stream, a2, b2, state["post_ffn_w"],
                        state["next_pre_attn_w"], new_stream, out, ws[0], ws[1], POST_NORM_EPS, RMS_EPS)
        assert r == 0, ("ubx", r)
        return out, new_stream, ids
    if T >= 65 and unpk != "mm" and _sw("bdf", T, T <= 128):   # s73 bdf: unpooler + final boundary in one skc launch
        sk = state["skc"]
        c = tuple(_sw("skc_unp", T) or next(c for lo, hi, c in SKC_ROUTES["unp"] if lo <= T <= hi))
        if c[2] == 1 and c[4] == 34209792 and y.is_contiguous() and stream.is_contiguous():
            r = SKC_ext.skc_bdf(sk["w"][("unp", c[0])], y, out, sk["n"]["unp"], c[0], c[1], c[3] | (4096 if _sw("bdfp", T, False) else 0), c[4] | 67108864, sk["ws"], sk["cnt"],
                                stream, state["post_ffn_w"], a2, b2, state["next_pre_attn_w"], new_stream, sk["racc"], POST_NORM_EPS, RMS_EPS)
            if r >= 0:
                return out, new_stream, ids
    f = _skc(y, state, "unp") if (T >= 65 and unpk != "mm") else _gemm(y, state["b16_unp"])
    r = BDL_ext.bdl(f, stream, state["post_ffn_w"], a2, b2, state["next_pre_attn_w"], out, new_stream, POST_NORM_EPS, RMS_EPS)
    assert r == 0, ("bdl", r)
    return out, new_stream, ids


# ---- CUDA / C++ sources (load_inline) ----------------------------------------------------------------------------
# attention (decc_attn): QK RMSNorm + RoPE + E4M3 query / K / V cache store fused into the attention kernels.
# decode: swin1 / swin1b (sliding window, one kernel per step), attn_kernel<1, P1, V> split-KV over both KV heads of a pair
# (+ combine2 / combine_rows; mode 7 fuses the combine into the last CTA of each row via a counter), vd (sliding, batch 24..33).
# verify: swin8p (sliding, small batch), vattn (one KV head per CTA), vf (sliding, batch 12..32; cluster or row combine),
# attn_kernel<8> + combine (full layer, batch >= 16). P1: page size 1. All launches carry the PDL attribute; kernels
# griddepcontrol.wait before reading qkv / the cache rows of this step.
_AT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
struct Params {
  const int* page_table; const int* seq_lens; int max_pages, kv_rows;
  const void* qkv; uint8_t* k_cache; uint8_t* v_cache; const float* k_scale; const float* v_scale;
  const int64_t* cache_loc; void* out; float* ws_o; float* ws_lse; int* counter; const float* rinv;
  int B, Hq, Hkv, page_size, window, S, mode, dbg;
  float rope_theta, qk_scale, sm_scale;
  int qkv_f32;
};
void launch_attn(Params p, int L, void* stream);
void launch_swin(Params p, int L, int ntl, void* stream);
void run(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_lse, torch::Tensor counter, torch::Tensor rinv,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window, int64_t S,
         int64_t mode, int64_t dbg, double rope_theta, double qk_scale, double sm_scale) {
  TORCH_CHECK(L == 1 || L == 8, "unsupported q_len");
  Params p;
  p.qkv = qkv.data_ptr();
  p.qkv_f32 = qkv.scalar_type() == torch::kFloat32 ? 1 : 0;
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = out.data_ptr();
  p.ws_o = ws_o.data_ptr<float>();
  p.ws_lse = ws_lse.data_ptr<float>();
  p.counter = counter.data_ptr<int>();
  p.rinv = rinv.data_ptr<float>();
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.page_size = page_size; p.max_pages = page_table.size(1);
  p.window = window; p.S = S; p.mode = mode; p.dbg = dbg;
  p.rope_theta = (float)rope_theta; p.qk_scale = (float)qk_scale; p.sm_scale = (float)sm_scale;
  p.kv_rows = (int)(k_cache.numel() / (Hkv * 64));
  launch_attn(p, (int)L, (void*)at::cuda::getCurrentCUDAStream().stream());
}
void run_swin(torch::Tensor qkv, torch::Tensor cache_loc, torch::Tensor seq_lens, torch::Tensor page_table,
         torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor k_scale, torch::Tensor v_scale,
         torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_lse, torch::Tensor counter, torch::Tensor rinv,
         int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t page_size, int64_t window, int64_t S,
         int64_t mode, int64_t ntl, double rope_theta, double qk_scale, double sm_scale) {
    Params p;
  p.qkv = qkv.data_ptr();
  p.qkv_f32 = qkv.scalar_type() == torch::kFloat32 ? 1 : 0;
  p.cache_loc = cache_loc.data_ptr<int64_t>();
  p.seq_lens = seq_lens.data_ptr<int>();
  p.page_table = page_table.data_ptr<int>();
  p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
  p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
  p.k_scale = k_scale.data_ptr<float>();
  p.v_scale = v_scale.data_ptr<float>();
  p.out = out.data_ptr();
  p.ws_o = ws_o.data_ptr<float>();
  p.ws_lse = ws_lse.data_ptr<float>();
  p.counter = counter.data_ptr<int>();
  p.rinv = rinv.data_ptr<float>();
  p.B = B; p.Hq = Hq; p.Hkv = Hkv; p.page_size = page_size; p.max_pages = page_table.size(1);
  p.window = window; p.S = S; p.mode = mode; p.dbg = (int)L;
  p.rope_theta = (float)rope_theta; p.qk_scale = (float)qk_scale; p.sm_scale = (float)sm_scale;
  p.kv_rows = (int)(k_cache.numel() / (Hkv * 64));
  launch_swin(p, (int)L, (int)ntl, (void*)at::cuda::getCurrentCUDAStream().stream());
}
"""
_AT_CU = r"""
#include <cstdlib>
static inline int muse_pdl(int bit) { return ((0x101 >> bit) & 1) ? 0 : 1; }
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DEC_STAGES 3
#define VER_MINB 2
#define V1_MINB 4
#define VER_NPW 4
#define VER_PREG 32
#define VER_CREG 104
#define VER_STAGGER 300
#define VER_STAGES 3
#define PT_PF 16384
struct Params {
  const int* page_table;
  const int* seq_lens;
  int max_pages, kv_rows;
  const __nv_bfloat16* qkv;
  uint8_t* k_cache;
  uint8_t* v_cache;
  const float* k_scale;
  const float* v_scale;
  const int64_t* cache_loc;
  __nv_bfloat16* out;
  float* ws_o;
  float* ws_lse;
  int* counter;
  const float* rinv;
  int B, Hq, Hkv, page_size, window, S, mode, dbg;
  float rope_theta, qk_scale, sm_scale;
  int qkv_f32;
};
// 1 / powf(theta, 2i / 64) bitwise as CUDA (libdevice powf fast path for theta > 0 normal, then __frcp_rn), immediates only
__device__ __forceinline__ float rcp_apx(float x) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
__device__ __forceinline__ float rope_inv_emu(float x, int i) {
  const int xb = __float_as_int(x);
  const int eb = (xb - 0x3f3504f3) & (int)0xff800000;
  const float m = __int_as_float(xb - eb);
  const float fe = __fmaf_rn((float)eb, 1.1920928955078125e-07f, 0.f);
  const float a = __fadd_rn(m, 1.f), b = __fadd_rn(m, -1.f);
  const float b2 = __fadd_rn(b, b);
  const float ra = rcp_apx(a);
  const float q = __fmul_rn(ra, b2);
  const float c = __fadd_rn(b, -q);
  const float q2 = __fmul_rn(q, q);
  const float hi = __fmaf_rn(q, 1.4426950216293334961f, fe);
  const float c2 = __fadd_rn(c, c);
  float p = __fmaf_rn(q2, __int_as_float(0x3a2c32e4), 0.0032181653659790754318f);
  float f2 = __fadd_rn(fe, -hi);
  const float c3 = __fmaf_rn(b, -q, c2);
  p = __fmaf_rn(q2, p, 0.018033718690276145935f);
  f2 = __fmaf_rn(q, 1.4426950216293334961f, f2);
  const float c4 = __fmul_rn(ra, c3);
  p = __fmaf_rn(q2, p, 0.12022458761930465698f);
  f2 = __fmaf_rn(c4, 1.4426950216293334961f, f2);
  p = __fmul_rn(q2, p);
  float lo = __fmaf_rn(q, 1.9251366722983220825e-08f, f2);
  lo = __fmaf_rn(c4, __fmul_rn(p, 3.f), lo);
  lo = __fmaf_rn(q, p, lo);
  const float y = __fmul_rn((float)(2 * i), 0.015625f);
  const float L = __fadd_rn(hi, lo);
  const float yl = __fmul_rn(y, L);
  const float lo1 = __fadd_rn(lo, -__fadd_rn(L, -hi));
  const float jr = rintf(yl);
  const float er = __fmaf_rn(y, L, -yl);
  float f = __fmaf_rn(y, lo1, er);
  const int q8 = __float2int_rn(yl);
  f = __fadd_rn(f, __fadd_rn(yl, -jr));
  const int s9 = jr > 0.f ? 0 : (int)0x83000000;
  float pe = __fmaf_rn(f, __int_as_float(0x391fcb8e), 0.0013391353422775864601f);
  pe = __fmaf_rn(f, pe, 0.0096188392490148544312f);
  pe = __fmaf_rn(f, pe, 0.055503588169813156128f);
  pe = __fmaf_rn(f, pe, 0.24022644758224487305f);
  pe = __fmaf_rn(f, pe, 0.69314718246459960938f);
  pe = __fmaf_rn(f, pe, 1.f);
  const float r = __fmul_rn(__fmul_rn(pe, __int_as_float(s9 + 0x7f000000)), __int_as_float((q8 << 23) - s9));
  const float rr = rcp_apx(r);
  const float e = __fmaf_rn(r, rr, -1.f);
  return __fmaf_rn(rr, -e, rr);
}
__device__ __forceinline__ void rope_sincos(float a, float* sp, float* cp) {   // = libdevice sincosf (ftz)
  // libdevice's |a| < 105615 path, used for every a here (a = fl(pos * inv_freq) < 2^19: the first FMA stays exact and
  // the 3-part pi/2 residual is ~1e-16 absolute; ropechk: bitwise equal to torch up to pos 300K)
  const int q = __float2int_rn(__fmul_rn(a, 0.63661974668502807617f));
  const float j = (float)q;
  float r = __fmaf_rn(j, -1.5707962512969970703f, a);
  r = __fmaf_rn(j, -7.5497894158615963534e-08f, r);
  r = __fmaf_rn(j, -5.3903029534742383927e-15f, r);
  const float x2 = __fmul_rn(r, r);
  float c = __fmaf_rn(x2, __uint_as_float(0x37cbac00u), -0.0013887860113754868507f);
  c = __fmaf_rn(x2, c, 0.041666727513074874878f);
  c = __fmaf_rn(x2, c, -0.4999999701976776123f);
  c = __fmaf_rn(x2, c, 1.f);
  float t = __fmaf_rn(x2, -__uint_as_float(0x394d4153u), 0.0083327032625675201416f);
  t = __fmaf_rn(x2, t, -0.16666662693023681641f);
  const float s = __fmaf_rn(__fmul_rn(x2, r), t, r);
  float sv = (q & 1) ? c : s, cv = (q & 1) ? s : c;
  if (q & 2) sv = -sv;
  if ((q + 1) & 2) cv = -cv;
  *sp = sv; *cp = cv;
}
__device__ __forceinline__ int swz(int r) { return (((r >> 1) & 3) << 1) ^ ((r & 1) << 2); }
template <int L> __device__ __forceinline__ int swzt(int r) { return L == 1 ? swz(r) : (r & 7); }
__device__ __forceinline__ uint64_t make_desc(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(1024 >> 4) << 32;
  d |= (uint64_t)1 << 62;
  return d;
}
#define D32(d) "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),"+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),"+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),"+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
__device__ __forceinline__ void wg_qk(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, %32, %33, p, 1, 1;\n}\n"
    : D32(d) : "l"(da), "l"(db), "r"(acc));
}
#define D36(d) D32(d),"+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
#define H16(d) "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3]),"+r"(d[4]),"+r"(d[5]),"+r"(d[6]),"+r"(d[7]),"+r"(d[8]),"+r"(d[9]),"+r"(d[10]),"+r"(d[11]),"+r"(d[12]),"+r"(d[13]),"+r"(d[14]),"+r"(d[15])
__device__ __forceinline__ void wg_pv(float* d, const uint32_t* a, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 1;\n"
    : D32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void wg_qk8(float* d, uint64_t da, uint64_t db, int acc) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %6, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0,%1,%2,%3}, %4, %5, p, 1, 1;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db), "r"(acc));
}
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
__device__ __forceinline__ void stsm4t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.b32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
// row (64 floats) of rows g / g+8 (h) whose dims 16t..16t+15 sit in o[nd][2h + e] (dim 16t + 2nd + e), scaled by inv
__device__ __forceinline__ void st_row64(float* row, const float (*o)[4], int h, float inv, int t) {
  float f[16];
#pragma unroll
  for (int nd = 0; nd < 8; ++nd) { f[2 * nd] = o[nd][2 * h] * inv; f[2 * nd + 1] = o[nd][2 * h + 1] * inv; }
  const bool odd = t & 1;
  float r[8];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    r[i] = __shfl_xor_sync(0xffffffff, odd ? f[i] : f[4 + i], 1);
    r[4 + i] = __shfl_xor_sync(0xffffffff, odd ? f[8 + i] : f[12 + i], 1);
  }
  float* d = row + 32 * (t >> 1) + (odd ? 4 : 0);
  *reinterpret_cast<float4*>(d) = odd ? make_float4(r[0], r[1], r[2], r[3]) : make_float4(f[0], f[1], f[2], f[3]);
  *reinterpret_cast<float4*>(d + 8) = odd ? make_float4(r[4], r[5], r[6], r[7]) : make_float4(f[8], f[9], f[10], f[11]);
  *reinterpret_cast<float4*>(d + 16) = odd ? make_float4(f[4], f[5], f[6], f[7]) : make_float4(r[0], r[1], r[2], r[3]);
  *reinterpret_cast<float4*>(d + 24) = odd ? make_float4(f[12], f[13], f[14], f[15]) : make_float4(r[4], r[5], r[6], r[7]);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_wait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void fence_async() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }

// 64B-swizzled K-major smem operand (8-row atoms of 512 B)
__device__ __forceinline__ uint64_t desc64(uint32_t saddr) {
  uint64_t d = 0;
  d |= (uint64_t)((saddr & 0x3FFFF) >> 4);
  d |= (uint64_t)1 << 16;
  d |= (uint64_t)(512 >> 4) << 32;
  d |= (uint64_t)2 << 62;
  return d;
}
__device__ __forceinline__ void cp_async16(uint32_t saddr, const void* g, int src_bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(g), "r"(src_bytes));
}
__device__ __forceinline__ uint32_t qkv_bf2(float a, float b) {
  __nv_bfloat162 h = __floats2bfloat162_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ __nv_bfloat162 qkv_pair(const Params& p, size_t e) {
  if (p.qkv_f32) { const float2 v = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(p.qkv) + e); return __floats2bfloat162_rn(v.x, v.y); }
  return *reinterpret_cast<const __nv_bfloat162*>(p.qkv + e);
}
__device__ __forceinline__ uint2 qkv_raw(const Params& p, size_t e) {   // raw bits of one bf16 pair (or its two f32)
  uint2 r;
  if (p.qkv_f32) r = __ldg(reinterpret_cast<const uint2*>(reinterpret_cast<const float*>(p.qkv) + e));
  else { r.x = __ldg(reinterpret_cast<const uint32_t*>(p.qkv + e)); r.y = 0u; }
  return r;
}
__device__ __forceinline__ __nv_bfloat162 qkv_cvt(const Params& p, uint2 r) {   // = qkv_pair; the pin keeps it at the use site
  asm volatile("mov.b32 %0, %0;" : "+r"(r.x)); asm volatile("mov.b32 %0, %0;" : "+r"(r.y));
  if (p.qkv_f32) return __floats2bfloat162_rn(__uint_as_float(r.x), __uint_as_float(r.y));
  return *reinterpret_cast<const __nv_bfloat162*>(&r.x);
}
__device__ __forceinline__ long long pin_ll(long long v) { asm volatile("mov.b64 %0, %0;" : "+l"(v)); return v; }
__device__ __forceinline__ uint2 qkv_ld4(const Params& p, size_t e) {
  if (p.qkv_f32) { const float4 v = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p.qkv) + e); return make_uint2(qkv_bf2(v.x, v.y), qkv_bf2(v.z, v.w)); }
  return *reinterpret_cast<const uint2*>(p.qkv + e);
}
__device__ __forceinline__ uint4 qkv_ld8(const Params& p, size_t e) {
  if (p.qkv_f32) {
    const float4* s = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p.qkv) + e);
    const float4 a = s[0], b = s[1];
    return make_uint4(qkv_bf2(a.x, a.y), qkv_bf2(a.z, a.w), qkv_bf2(b.x, b.y), qkv_bf2(b.z, b.w));
  }
  return *reinterpret_cast<const uint4*>(p.qkv + e);
}
__device__ __forceinline__ void qkv_stage16(const Params& p, uint32_t dst, size_t e) {
  if (p.qkv_f32) {
    const uint4 v = qkv_ld8(p, e);
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
  } else {
    cp_async16(dst, p.qkv + e, 16);
  }
}
__device__ __forceinline__ void cp_async16_l2(uint32_t saddr, const void* g, int src_bytes) {
  asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(g), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_ef(uint32_t saddr, const void* g, uint64_t pol) {
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(g), "l"(pol));
}
__device__ __forceinline__ uint64_t policy_evict_first() {
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol)); return pol;
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
  __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint32_t e4m3x2_to_h2(uint32_t x16) {
  __half2_raw r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(x16 & 0xffff), __NV_E4M3);
  return (uint32_t)r.x | ((uint32_t)r.y << 16);
}
__device__ __forceinline__ uint32_t movtrans(uint32_t x) {
  uint32_t d;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;\n" : "=r"(d) : "r"(x));
  return d;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
__device__ __forceinline__ void v_frags(uint2 va, uint2 vb, uint2 vc, uint2 vd, uint32_t* lo, uint32_t* hi) {
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    uint32_t a = w ? va.y : va.x, b = w ? vb.y : vb.x, c = w ? vc.y : vc.x, d = w ? vd.y : vd.x;
    uint32_t ab01 = prmt(a, b, 0x5140), ab23 = prmt(a, b, 0x7362);
    uint32_t cd01 = prmt(c, d, 0x5140), cd23 = prmt(c, d, 0x7362);
    lo[w * 4 + 0] = e4m3x2_to_h2(ab01);
    lo[w * 4 + 1] = e4m3x2_to_h2(ab01 >> 16);
    lo[w * 4 + 2] = e4m3x2_to_h2(ab23);
    lo[w * 4 + 3] = e4m3x2_to_h2(ab23 >> 16);
    hi[w * 4 + 0] = e4m3x2_to_h2(cd01);
    hi[w * 4 + 1] = e4m3x2_to_h2(cd01 >> 16);
    hi[w * 4 + 2] = e4m3x2_to_h2(cd23);
    hi[w * 4 + 3] = e4m3x2_to_h2(cd23 >> 16);
  }
}
__device__ __forceinline__ uint32_t e4m3x2h_to_h2(uint32_t x) {
  uint32_t r; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\ncvt.rn.f16x2.e4m3x2 %0, b;\n}\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ uint32_t e4m3x2l_to_h2(uint32_t x) {
  uint32_t r; asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %1;\ncvt.rn.f16x2.e4m3x2 %0, a;\n}\n" : "=r"(r) : "r"(x)); return r;
}
__device__ __forceinline__ void v_frags_h(uint2 va, uint2 vb, uint2 vc, uint2 vd, uint32_t* lo, uint32_t* hi) {
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    uint32_t a = w ? va.y : va.x, b = w ? vb.y : vb.x, c = w ? vc.y : vc.x, d = w ? vd.y : vd.x;
    uint32_t ab01 = prmt(a, b, 0x5140), ab23 = prmt(a, b, 0x7362);
    uint32_t cd01 = prmt(c, d, 0x5140), cd23 = prmt(c, d, 0x7362);
    lo[w * 4 + 0] = e4m3x2l_to_h2(ab01);
    lo[w * 4 + 1] = e4m3x2h_to_h2(ab01);
    lo[w * 4 + 2] = e4m3x2l_to_h2(ab23);
    lo[w * 4 + 3] = e4m3x2h_to_h2(ab23);
    hi[w * 4 + 0] = e4m3x2l_to_h2(cd01);
    hi[w * 4 + 1] = e4m3x2h_to_h2(cd01);
    hi[w * 4 + 2] = e4m3x2l_to_h2(cd23);
    hi[w * 4 + 3] = e4m3x2h_to_h2(cd23);
  }
}
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffff, v, o);
  return v;
}
__device__ __forceinline__ uint16_t f2_to_e4m3x2(float lo, float hi) {
  return (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(lo, hi), __NV_SATFINITE, __NV_E4M3);
}
template <int L>
__device__ __forceinline__ void finalize(const Params& p, int b, int kvp, int r, int lane, float a0, float a1, float vscale,
                                         __nv_bfloat162 g2) {
  int j = r >> 4, head = kvp * 16 + (r & 15);
  a0 *= vscale; a1 *= vscale;
  float ss = warp_sum(a0 * a0 + a1 * a1);
  float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  size_t tok = (size_t)(b * L + j);
  float g0 = __bfloat162float(g2.x), g1 = __bfloat162float(g2.y);
  float y0 = a0 * rs / (1.f + __expf(-g0)), y1 = a1 * rs / (1.f + __expf(-g1));
  reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.Hq * 64 + head * 64)[lane] = __floats2bfloat162_rn(y0, y1);
}
__device__ __forceinline__ void own16(const float* lse16, const float* part16, int lane, float& a0, float& a1) {
  float l[16];
#pragma unroll
  for (int i = 0; i < 4; ++i) { const float4 x = reinterpret_cast<const float4*>(lse16)[i]; l[4 * i] = x.x; l[4 * i + 1] = x.y; l[4 * i + 2] = x.z; l[4 * i + 3] = x.w; }
  float2 v[16];
#pragma unroll
  for (int s2 = 0; s2 < 16; ++s2) v[s2] = *reinterpret_cast<const float2*>(&part16[s2 * 64 + 2 * lane]);
  float m8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) m8[i] = fmaxf(l[i], l[i + 8]);
#pragma unroll
  for (int i = 0; i < 4; ++i) m8[i] = fmaxf(m8[i], m8[i + 4]);
  const float M = fmaxf(fmaxf(m8[0], m8[2]), fmaxf(m8[1], m8[3]));
  const float Ms = M == -INFINITY ? 0.f : M;
  float w[16];
#pragma unroll
  for (int i = 0; i < 16; ++i) w[i] = exp2f(l[i] - Ms);
  float x0[4] = {0.f, 0.f, 0.f, 0.f}, x1[4] = {0.f, 0.f, 0.f, 0.f}, ws4[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 16; ++i) { x0[i & 3] = fmaf(w[i], v[i].x, x0[i & 3]); x1[i & 3] = fmaf(w[i], v[i].y, x1[i & 3]); ws4[i & 3] += w[i]; }
  const float inv = 1.f / ((ws4[0] + ws4[1]) + (ws4[2] + ws4[3]));
  a0 = ((x0[0] + x0[1]) + (x0[2] + x0[3])) * inv;
  a1 = ((x1[0] + x1[1]) + (x1[2] + x1[3])) * inv;
}
template <int L>
__device__ __forceinline__ void finalize_sg(const Params& p, int b, int kvp, int r, int lane, float a0, float a1, float vscale, float sg0, float sg1) {
  const int j = r >> 4, head = kvp * 16 + (r & 15);
  a0 *= vscale; a1 *= vscale;
  const float rs = rsqrtf(warp_sum(a0 * a0 + a1 * a1) * (1.f / 64.f) + 1e-5f);
  const size_t tok = (size_t)(b * L + j);
  reinterpret_cast<__nv_bfloat162*>(p.out + tok * p.Hq * 64 + head * 64)[lane] = __floats2bfloat162_rn(a0 * rs * sg0, a1 * rs * sg1);
}

// ---- FA3 numerics for the verify kernels: QK^T accumulated in FP32, softmax in FP32 with exact exp2, P rounded to E4M3 ----
__device__ __forceinline__ void wg_qk64_f(float* d, uint32_t la, uint32_t lb, int acc) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, %34, 0;\nmov.b64 da, {%32, %35};\nmov.b64 db, {%33, %35};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, p, 1, 1;\n}\n"
    : D32(d) : "r"(la), "r"(lb), "r"(acc), "n"(0x80000020));
}
__device__ __forceinline__ void wg_qk_ssf(float* d, uint32_t la, uint32_t lb, int acc) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 da, db;\nsetp.ne.b32 p, %34, 0;\nmov.b64 da, {%32, %35};\nmov.b64 db, {%33, %35};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, p, 1, 1;\n}\n"
    : D32(d) : "r"(la), "r"(lb), "r"(acc), "n"(0x40000040));
}

// ---- FA3's FP8 forward softmax for the verify kernels (flash-attention hopper, Is_FP8: Max_offset = 8) ----
// Per row: m = running max of the raw FP32 scores s; m_r = FA3's max_scaled = m sc - 8 (-inf until the row has a key);
// P = 2^(s sc - m_r) in FP32 (exp2f = ex2.approx under --use_fast_math, as FA3), so P <= 256; on a new max O and the row
// sum are rescaled by 2^(m_r,old - m_r,new); the row sum adds the FP32 P (FA3's row_sum; this thread's columns only,
// quad_l reduces it after the loop); P is rounded to E4M3 (RN, satfinite: FA3's cast) only as the PV wgmma's A operand.
// wgmma m64n64 f32 layout: s[4 nb + 2 q + e] = row g + 8 q, column 8 nb + 2 t + e; o[nd][2 q + e] = O, o[8][2 q] = the row sum.
__device__ __forceinline__ void fa3_rescale(float* m_r, float (*o)[4], int q, float bn) {
  const float alpha = m_r[q] == bn ? 1.f : exp2f(m_r[q] - bn);   // 1: no new max; 0 while the row had no key (m_r = -inf)
  m_r[q] = bn;
#pragma unroll
  for (int nd = 0; nd < 8; ++nd) { o[nd][2 * q] *= alpha; o[nd][2 * q + 1] *= alpha; }
  o[8][2 * q] *= alpha;
}
// this thread's FP32 row maximum of row q over the tile (raw scores), reduced over the quad
__device__ __forceinline__ float fa3_rowmax(const float* s, int q) {
  float mx = fmaxf(s[2 * q], s[2 * q + 1]);
#pragma unroll
  for (int nb = 1; nb < 8; ++nb) mx = fmaxf(mx, fmaxf(s[4 * nb + 2 * q], s[4 * nb + 2 * q + 1]));
  mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
  return fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
}
// P (FP32) of one tile against max_scaled mu0 / mu1, its E4M3 PV fragments, and the tile's FP32 row sums
__device__ __forceinline__ void fa3_p(const float* s, float sc, float mu0, float mu1, uint32_t (*pa)[4], float& ls0, float& ls1) {
  uint32_t e[8][2];
  ls0 = 0.f; ls1 = 0.f;
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    const float p0 = exp2f(fmaf(s[4 * nb + 0], sc, -mu0)), p1 = exp2f(fmaf(s[4 * nb + 1], sc, -mu0));
    const float p2 = exp2f(fmaf(s[4 * nb + 2], sc, -mu1)), p3 = exp2f(fmaf(s[4 * nb + 3], sc, -mu1));
    ls0 += p0; ls0 += p1; ls1 += p2; ls1 += p3;
    e[nb][0] = f2_to_e4m3x2(p0, p1);
    e[nb][1] = f2_to_e4m3x2(p2, p3);
    asm volatile("" : "+f"(ls0), "+f"(ls1));   // keep the sums in step (else ptxas holds all 32 P live: spills in attn<8>)
  }
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    pa[ks][0] = e[4 * ks][0] | (e[4 * ks + 1][0] << 16);
    pa[ks][1] = e[4 * ks][1] | (e[4 * ks + 1][1] << 16);
    pa[ks][2] = e[4 * ks + 2][0] | (e[4 * ks + 3][0] << 16);
    pa[ks][3] = e[4 * ks + 2][1] | (e[4 * ks + 3][1] << 16);
  }
}
// sm_f32 (attn<8>, vattn, vf): FA3's online-softmax step on one 64-token tile: the row max every tile; if any row of the
// warp has a new max, the warp rescales (rows without one get alpha = 1 exactly: m_r unchanged); then P, its E4M3
// fragments and the FP32 row sums. (The warp-uniform branch replaces s34ca's lazy reference max, which FA3 does not have.)
__device__ __forceinline__ void sm_f32(const float* s, float* m_r, float (*o)[4], float sc, uint32_t (*pa)[4]) {
  const float bn0 = fmaf(fa3_rowmax(s, 0), sc, -8.f), bn1 = fmaf(fa3_rowmax(s, 1), sc, -8.f);   // FA3: max * scale - Max_offset
  if (__any_sync(0xffffffff, bn0 > m_r[0] || bn1 > m_r[1])) {
    fa3_rescale(m_r, o, 0, fmaxf(m_r[0], bn0));
    fa3_rescale(m_r, o, 1, fmaxf(m_r[1], bn1));
  }
  float ls0, ls1;
  fa3_p(s, sc, m_r[0] == -INFINITY ? 0.f : m_r[0], m_r[1] == -INFINITY ? 0.f : m_r[1], pa, ls0, ls1);
  o[8][0] += ls0; o[8][2] += ls1;
}
__device__ __forceinline__ void fa3_pn(const float* s, float sc, float nm0, float nm1, uint32_t (*pa)[4], float& ls0, float& ls1) {
  uint32_t e[8][2];
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    const float p0 = exp2f(fmaf(s[4 * nb + 0], sc, nm0)), p1 = exp2f(fmaf(s[4 * nb + 1], sc, nm0));
    const float p2 = exp2f(fmaf(s[4 * nb + 2], sc, nm1)), p3 = exp2f(fmaf(s[4 * nb + 3], sc, nm1));
    ls0 += p0; ls0 += p1; ls1 += p2; ls1 += p3;
    e[nb][0] = f2_to_e4m3x2(p0, p1);
    e[nb][1] = f2_to_e4m3x2(p2, p3);
    asm volatile("" : "+f"(ls0), "+f"(ls1));   // keep the sums in step (else ptxas holds all 32 P live)
  }
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    pa[ks][0] = e[4 * ks][0] | (e[4 * ks + 1][0] << 16);
    pa[ks][1] = e[4 * ks][1] | (e[4 * ks + 1][1] << 16);
    pa[ks][2] = e[4 * ks + 2][0] | (e[4 * ks + 3][0] << 16);
    pa[ks][3] = e[4 * ks + 2][1] | (e[4 * ks + 3][1] << 16);
  }
}
__device__ __forceinline__ float fa3_lmax(const float* s, int q) {   // this thread's max of row q (no shuffles)
  float a[8];
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) a[nb] = fmaxf(s[4 * nb + 2 * q], s[4 * nb + 2 * q + 1]);
  return fmaxf(fmaxf(fmaxf(a[0], a[1]), fmaxf(a[2], a[3])), fmaxf(fmaxf(a[4], a[5]), fmaxf(a[6], a[7])));
}
__device__ __forceinline__ float quad_max(float x) {
  x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, 1));
  return fmaxf(x, __shfl_xor_sync(0xffffffff, x, 2));
}
// sm_f32n (attn<8>; attention s38 r4): sm_f32 with the warp vote on the thread-local maxima BEFORE the quad shuffles (exact:
// fmaf(., sc, -8) is monotone, so max_quad(fmaf(local)) = fmaf(max_quad), and a thread's local max passes m_r iff its quad
// max does), one vote per row set (q = 0 / 1), -max_scaled kept in nmu (changes only on a rescale), the row sums accumulated
// straight into o[8] (FA3's reduce_sum with zero_init = false)
__device__ __forceinline__ void sm_f32n(const float* s, float* m_r, float* nmu, float (*o)[4], float sc, uint32_t (*pa)[4]) {
  const float b0 = fmaf(fa3_lmax(s, 0), sc, -8.f), b1 = fmaf(fa3_lmax(s, 1), sc, -8.f);   // FA3: max * scale - Max_offset
  if (__any_sync(0xffffffff, b0 > m_r[0] || b1 > m_r[1])) {
  if (__any_sync(0xffffffff, b0 > m_r[0])) {
    fa3_rescale(m_r, o, 0, fmaxf(m_r[0], quad_max(b0)));
    nmu[0] = m_r[0] == -INFINITY ? 0.f : -m_r[0];
  }
  if (__any_sync(0xffffffff, b1 > m_r[1])) {
    fa3_rescale(m_r, o, 1, fmaxf(m_r[1], quad_max(b1)));
    nmu[1] = m_r[1] == -INFINITY ? 0.f : -m_r[1];
  }
  }
  fa3_pn(s, sc, nmu[0], nmu[1], pa, o[8][0], o[8][2]);
}
template <int N> struct ICst { static constexpr int value = N; constexpr operator int() const { return N; } };
// FA3's final row-sum reduction: the four threads of a quad hold disjoint columns of rows g / g + 8
__device__ __forceinline__ void quad_l(float (*o)[4]) {
#pragma unroll
  for (int q = 0; q < 4; q += 2) {
    o[8][q] += __shfl_xor_sync(0xffffffff, o[8][q], 1);
    o[8][q] += __shfl_xor_sync(0xffffffff, o[8][q], 2);
  }
}
// O (+)= P V: m64n64k32, A = P (E4M3, registers), B = V^T (E4M3, smem SW64 K-major), FP32 accumulator d[0..31] = o[0..7]
__device__ __forceinline__ void wg_pv64x(float* d, const uint32_t* a, uint32_t lb) {
  asm volatile("{\n.reg .b64 db;\nmov.b64 db, {%36, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, db, 1, 1, 1;\n}\n"
    : D32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lb), "n"(0x80000020));
}
// same, B = V^T in the no-swizzle K-major core-matrix layout (SBO 128 B: 8-dim groups; LBO in the low word)
__device__ __forceinline__ void wg_pv64n(float* d, const uint32_t* a, uint32_t lb) {
  asm volatile("{\n.reg .b64 db;\nmov.b64 db, {%36, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, db, 1, 1, 1;\n}\n"
    : D32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lb), "n"(0x00000008));
}
// same, scale-d as a predicate (acc == 0: D = A B, the accumulator restarts)
__device__ __forceinline__ void wg_pv64p(float* d, const uint32_t* a, uint32_t lb, int acc) {
  asm volatile("{\n.reg .pred p;\n.reg .b64 db;\nsetp.ne.b32 p, %38, 0;\nmov.b64 db, {%36, %37};\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, db, p, 1, 1;\n}\n"
    : D32(d) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lb), "n"(0x80000020), "r"(acc));
}
template <int L>
struct Cfg {
  static constexpr int NW = (L == 1) ? 4 : 12;
  static constexpr int NT = NW * 32;
  static constexpr int TILE = (L == 1) ? 128 : 64;
  static constexpr int STAGES = (L == 1) ? DEC_STAGES : VER_STAGES;
  static constexpr int RING = 2 * STAGES;
  static constexpr int STAGE_BYTES = TILE * 256;
  static constexpr int R = L * 16;
  static constexpr int NSLOT = (L == 1) ? NW : 1;
  static constexpr int TPT = (L == 1) ? TILE * 8 / NT : 1;
  static constexpr size_t OFF_VH = (size_t)STAGES * STAGE_BYTES;
  static constexpr size_t VH_BYTES = (L == 1) ? 0 : 32768;   // V^T double buffered (2 x 2 heads x 8 KB)  // V^T (head h at 8192 h); prologue: staged qkv rows
  static constexpr size_t OFF_QS = OFF_VH + VH_BYTES;
  static constexpr size_t QS_BYTES = (L == 1) ? 0 : 64 * 128;
  static constexpr size_t OFF_RING = OFF_QS + QS_BYTES;
  static constexpr size_t MAIN_END = OFF_RING + (size_t)RING * TILE * 4 * (L == 1 ? 1 : 2);
  static constexpr size_t SMEM_EPI = (size_t)NSLOT * R * 66 * 4;
  static constexpr size_t BIG = MAIN_END > SMEM_EPI ? MAIN_END : SMEM_EPI;
  static constexpr size_t IN_BYTES = (size_t)(R + 4 * L) * 128;
  static constexpr size_t OFF_TAIL = BIG + (size_t)L * 256 + (L == 1 ? (size_t)R * 64 + (size_t)R * 128 : 0);
  static constexpr size_t OFF_IN = (L == 1) ? OFF_TAIL : OFF_VH;
  static_assert(L == 1 || IN_BYTES <= VH_BYTES, "verify stages the qkv rows in the idle V^T buffers");
  static constexpr size_t OFF_QB = (OFF_TAIL + IN_BYTES + 1023) / 1024 * 1024;
  static constexpr size_t SMEM = 1024 + (L == 1 ? OFF_QB + 1024 : OFF_TAIL);
  static_assert(L == 1 || SMEM <= 115712, "2 CTAs / SM");
};
__device__ __forceinline__ void st_ll2u(uint64_t* a, uint32_t x, uint32_t y, uint32_t tag) {
  const uint64_t u = ((uint64_t)tag << 32) | x, v = ((uint64_t)tag << 32) | y;
  asm volatile("st.relaxed.gpu.global.v2.u64 [%0], {%1, %2};" :: "l"(a), "l"(u), "l"(v) : "memory");
}
__device__ __forceinline__ void st_ll1u(uint64_t* a, uint32_t x, uint32_t tag) {
  const uint64_t u = ((uint64_t)tag << 32) | x;
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(a), "l"(u) : "memory");
}
__device__ __forceinline__ void ld_ll1p(uint64_t& v, const uint64_t* a, bool pr) {
  asm volatile("{\n.reg .pred q;\nsetp.ne.b32 q, %2, 0;\n@q ld.relaxed.gpu.global.u64 %0, [%1];\n}\n" : "+l"(v) : "l"(a), "r"((int)pr) : "memory");
}
__device__ __forceinline__ int ld_ep(const int* a) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory"); return v;
}
__device__ __forceinline__ void st_ep(int* a, int v) { asm volatile("st.relaxed.gpu.global.b32 [%0], %1;" :: "l"(a), "r"(v) : "memory"); }
__device__ __forceinline__ uint32_t tag_of(uint64_t w) { return (uint32_t)(w >> 32); }
__device__ __forceinline__ float val_of(uint64_t w) { return __uint_as_float((uint32_t)w); }
__device__ __forceinline__ float2 h2_of(uint64_t w) { const uint32_t x = (uint32_t)w; return __half22float2(*reinterpret_cast<const __half2*>(&x)); }
__device__ __forceinline__ uint32_t tagx(uint32_t acc, uint64_t w, uint32_t e) { return acc | (tag_of(w) ^ e); }
__device__ __forceinline__ uint32_t h2u(float a, float b) { __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h); }
#define FC_SLEEP1 128
template <int L, int S>
__device__ __forceinline__ void fcomb_w(const Params& p, int grp, int b, int kvp, int s, int w, int W, int NM, int hl, float vscale) {
  constexpr int R = L * 16, NRW = (16 / S) < 8 ? (16 / S) : 8;
  const int lane = threadIdx.x & 31;
  int rr[NRW];
  bool vr[NRW];
#pragma unroll
  for (int i = 0; i < NRW; ++i) {
    const int m = s + S * (w + W * i);
    vr[i] = m < NM;
    rr[i] = hl < 0 ? m : ((m >> 3) * 16 + hl * 8 + (m & 7));
  }
  if (!vr[0]) return;
  const uint64_t* wo = reinterpret_cast<const uint64_t*>(p.ws_o) + (size_t)grp * S * R * 32 + lane;
  const uint64_t* wl = reinterpret_cast<const uint64_t*>(p.ws_lse) + (size_t)grp * S * R + lane * R;
  int* ec = p.counter + grp * R;
  const int row_len = (2 * p.Hq + 2 * p.Hkv) * 64, gate_off = (p.Hq + 2 * p.Hkv) * 64;
  uint64_t v[NRW][S], lw[NRW];
  uint32_t e1[NRW];
  __nv_bfloat162 g2[NRW];
#pragma unroll
  for (int i = 0; i < NRW; ++i) {
    e1[i] = vr[i] ? (uint32_t)ld_ep(ec + rr[i]) + 1u : 0u;
    g2[i] = vr[i] ? qkv_pair(p, (size_t)(b * L + (rr[i] >> 4)) * row_len + gate_off + (kvp * 16 + (rr[i] & 15)) * 64 + 2 * lane)
                  : __floats2bfloat162_rn(0.f, 0.f);
    lw[i] = 0;
#pragma unroll
    for (int u = 0; u < S; ++u) v[i][u] = 0;
  }
#pragma unroll 1
  while (true) {
#pragma unroll
    for (int i = 0; i < NRW; ++i) {
#pragma unroll
      for (int u = 0; u < S; ++u) ld_ll1p(v[i][u], wo + ((size_t)u * R + rr[i]) * 32, vr[i]);
      ld_ll1p(lw[i], wl + rr[i], vr[i] && lane < S);
    }
    uint32_t bad = 0;
#pragma unroll
    for (int i = 0; i < NRW; ++i)
      if (vr[i]) {
#pragma unroll
        for (int u = 0; u < S; ++u) bad = tagx(bad, v[i][u], e1[i]);
        if (lane < S) bad = tagx(bad, lw[i], e1[i]);
      }
    if (__all_sync(0xffffffff, bad == 0)) break;
#pragma unroll 1
    while (true) {
      __nanosleep(FC_SLEEP1);
      uint32_t bl = 0;
#pragma unroll
      for (int i = 0; i < NRW; ++i) {
        ld_ll1p(lw[i], wl + rr[i], vr[i] && lane < S);
        if (vr[i] && lane < S) bl = tagx(bl, lw[i], e1[i]);
      }
      if (__all_sync(0xffffffff, bl == 0)) break;
    }
  }
#pragma unroll
  for (int i = 0; i < NRW; ++i) {
    if (!vr[i]) continue;
    const float lse = lane < S ? val_of(lw[i]) : -INFINITY;
    float M = lse;
#pragma unroll
    for (int o = (S >= 16 ? 8 : S / 2); o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o));
    const float wgt = lane < S ? exp2f(lse - (M == -INFINITY ? 0.f : M)) : 0.f;
    float l = wgt;
#pragma unroll
    for (int o = (S >= 16 ? 8 : S / 2); o; o >>= 1) l += __shfl_xor_sync(0xffffffff, l, o);
    const float inv = 1.f / __shfl_sync(0xffffffff, l, 0);
    float a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int u = 0; u < S; ++u) {
      const float wu = __shfl_sync(0xffffffff, wgt, u);
      const float2 x = h2_of(v[i][u]);
      a0 = fmaf(wu, x.x, a0); a1 = fmaf(wu, x.y, a1);
    }
    finalize<L>(p, b, kvp, rr[i], lane, a0 * inv, a1 * inv, vscale, g2[i]);
    if (lane == 0) st_ep(ec + rr[i], (int)e1[i]);
  }
}
template <int L>
__device__ __forceinline__ void fcomb_any(const Params& p, int grp, int b, int kvp, int s, int w, int W, int NM, int hl, float vscale) {
  switch (p.S) {
    case 2: fcomb_w<L, 2>(p, grp, b, kvp, s, w, W, NM, hl, vscale); break;
    case 4: fcomb_w<L, 4>(p, grp, b, kvp, s, w, W, NM, hl, vscale); break;
    case 8: fcomb_w<L, 8>(p, grp, b, kvp, s, w, W, NM, hl, vscale); break;
    default: fcomb_w<L, 16>(p, grp, b, kvp, s, w, W, NM, hl, vscale); break;
  }
}
template <int L, int VS>
__device__ __forceinline__ void fcomb_v(const Params& p, int grp, int b, int kvp, int s, int w, int W, int NM, int hl, float vscale) {
  if constexpr (VS == 2 || VS == 4 || VS == 8 || VS == 16) fcomb_w<L, VS>(p, grp, b, kvp, s, w, W, NM, hl, vscale);
  else fcomb_any<L>(p, grp, b, kvp, s, w, W, NM, hl, vscale);
}
template <int L, bool P1, int V = 0>
__global__ void __launch_bounds__(Cfg<L>::NT, (L == 1) ? 2 : VER_MINB) attn_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  using C = Cfg<L>;
  constexpr int VS = V == 1 ? 4 : V == 2 ? 16 : V == 4 ? 8 : V == 3 ? 132 : 0;
  const int pwin = (V == 2 || V == 3 || V == 4) ? 0 : p.window;
  const int pmode = (V == 1 || V == 2 || V == 4) ? 7 : V == 3 ? 2 : p.mode;
  const int pS = VS ? VS : p.S;
  if (V == 1) __builtin_assume(pwin > 0);
  constexpr int NT = C::NT, R = C::R, TILE = C::TILE, STAGES = C::STAGES, RING = C::RING;
  constexpr int STAGE_BYTES = C::STAGE_BYTES;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  uint8_t* s_tiles = smem;
  int* s_idx = reinterpret_cast<int*>(smem + C::OFF_RING);
  uint8_t* s_knew = smem + C::BIG;
  uint8_t* s_q = s_knew + L * 256;
  uint8_t* s_vnew = s_knew + L * 128;
  __nv_bfloat16* s_gate = reinterpret_cast<__nv_bfloat16*>(s_q + R * 64);
  __nv_bfloat16* s_in = reinterpret_cast<__nv_bfloat16*>(smem + C::OFF_IN);
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  const bool obal = L == 8 && gridDim.y == 1 && (pS & 1) == 0;
  const int ob_lin = blockIdx.x + pS * blockIdx.z, ob_h = pS >> 1, ob_n = ob_h * (int)gridDim.z;
  const int split = !obal ? (int)blockIdx.x : ob_lin < ob_n ? ob_lin % ob_h : ob_h + (ob_lin - ob_n) % ob_h;
  int b = !obal ? (int)blockIdx.z : ob_lin < ob_n ? ob_lin / ob_h : (ob_lin - ob_n) / ob_h;
  int seq_s = 0;
  bool srt = false;
  if constexpr (L == 8) {
    // osort (attn<8>, obal): request block i of wave 1 <- the i-th longest request, of wave 2 <- the i-th shortest;
    // dsort (decode full B 16, attn<1, V 2>): block z < B/2 <- the z-th longest, block B/2 + i <- the i-th shortest
    if (((L == 8 && obal) || L == 1) && gridDim.z <= 32 && (L == 8 || (gridDim.z & 1) == 0)) {
      const int ln = threadIdx.x & 31, nb_ = (int)gridDim.z, bz = (int)blockIdx.z, hb = nb_ >> 1;
      const int sl = ln < nb_ ? p.seq_lens[ln] : -1;
      int rk = 0;
#pragma unroll 1
      for (int j = 0; j < nb_; ++j) { const int sj = __shfl_sync(0xffffffff, sl, j); rk += (sj > sl) || (sj == sl && j < ln); }
      const int r = L == 8 ? (ob_lin < ob_n ? b : nb_ - 1 - b) : (bz < hb ? bz : nb_ - 1 - (bz - hb));
      b = __ffs(__ballot_sync(0xffffffff, ln < nb_ && rk == r)) - 1;
      seq_s = __shfl_sync(0xffffffff, sl, b);
      srt = true;
    }
  }
  const int kvp = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int Hq = p.Hq, Hkv = p.Hkv;
  const int row_len = (2 * Hq + 2 * Hkv) * 64;
  int fc_e[1] = {0};
  if (L == 1 && pmode == 7) fc_e[0] = ld_ep(p.counter + (blockIdx.z * (Hkv / 2) + blockIdx.y) * R + ((tid >> 3) & 15));
  const int seq = srt ? seq_s : p.seq_lens[b];
  if ((pmode == 2 || pmode == 3 || pmode == 7) && split == 0 && tid < R) {
    const int j = tid >> 4, head = kvp * 16 + (tid & 15);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.qkv) + ((size_t)(b * L + j) * row_len + (Hq + 2 * Hkv) * 64 + head * 64) * (p.qkv_f32 ? 4 : 2))); if (p.qkv_f32) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.qkv) + ((size_t)(b * L + j) * row_len + (Hq + 2 * Hkv) * 64 + head * 64) * 4 + 128));
  }
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  constexpr int NROWS = R + 4 * L;
  {
    const uint32_t s_in_base = (uint32_t)__cvta_generic_to_shared(s_in);
#pragma unroll 1
    for (int i = tid; i < NROWS * 8; i += NT) {
      int r = i >> 3, c = i & 7;
      int j, col;
      if (r < R) { j = r >> 4; col = kvp * 16 + (r & 15); }
      else if (r < R + 2 * L) { int rr = r - R; j = rr >> 1; col = Hq + kvp * 2 + (rr & 1); }
      else { int rr = r - R - 2 * L; j = rr >> 1; col = Hq + Hkv + kvp * 2 + (rr & 1); }
      qkv_stage16(p, s_in_base + r * 128 + c * 16, (size_t)(b * L + j) * row_len + col * 64 + c * 8);
    }
    if (L == 1 && pmode < 2) {
      const uint32_t s_gate_base = (uint32_t)__cvta_generic_to_shared(s_gate);
      const int gate_off = (Hq + 2 * Hkv) * 64;
      for (int i = tid; i < R * 8; i += NT) {
        int r = i >> 3, c = i & 7;
        int j = r >> 4, head = kvp * 16 + (r & 15);
        qkv_stage16(p, s_gate_base + r * 128 + c * 16, (size_t)(b * L + j) * row_len + gate_off + head * 64 + c * 8);
      }
    }
  }
  const int cache_stride = Hkv * 64;
  const int ps = p.page_size;
  const int n_split_full = (p.max_pages * ps + TILE - 1) / TILE;
  const int t0_full = (int)((unsigned)(split * n_split_full) / (unsigned)pS);
  int lim_t1 = (int)((unsigned)((split + 1) * n_split_full) / (unsigned)pS), lim_hi = p.max_pages * ps;
  int lo = 0, hi = 0, n_tiles = 0, t0 = t0_full, t1 = 0, nt = 0;
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  const int ld_tok = tid >> 3, ld_chunk = tid & 7;
  const uint32_t s_base = (uint32_t)__cvta_generic_to_shared(s_tiles);
  const uint32_t s_idx_base = (uint32_t)__cvta_generic_to_shared(s_idx);
  const uint8_t* kbase = p.k_cache + kvp * 128 + ld_chunk * 16;
  const uint8_t* vbase = p.v_cache + kvp * 128 + ld_chunk * 16;
  uint32_t ddst[2][4], vdst[2][4];
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int tok = 32 * warp + 16 * i + 4 * (lane >> 3) + j;
      ddst[i][j] = tok * 128 + (((lane & 7) ^ (L == 1 ? (tok & 7) : swzt<L>(tok))) << 4);
      vdst[i][j] = TILE * 128 + tok * 128 + (((lane & 7) ^ swzt<L>(tok)) << 4);
    }
  const int wg = (L == 1) ? 0 : (tid >> 7), wt = (L == 1) ? tid : (tid & 127);
  const int pw = warp - 8;
  constexpr int NPW = VER_NPW, PT = 64 / NPW;
  auto p_idx_issue = [&](int tile) {
    if (lane < PT) {
      int e = lane + PT * pw;
      int a = lo + tile * TILE;
      int pg = P1 ? a + e : a / ps + e;
      int lp = P1 ? min(a + TILE, lim_hi) - 1 : (min(a + TILE, lim_hi) - 1) / ps;
      bool ok = tile < lim_t1 && pg <= lp;
      const int* src = ptab + (ok ? pg : 0);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                   ::"r"(s_idx_base + ((tile % RING) * TILE + e) * 4), "l"(src), "r"(ok ? 4 : 0));
    }
  };
  uint32_t pdst[PT / 16][4];
#pragma unroll
  for (int i = 0; i < PT / 16; ++i)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int tok = PT * pw + 16 * i + 4 * (lane >> 3) + j;
      pdst[i][j] = s_base + tok * 128 + (((lane & 7) ^ (tok & 7)) << 4);
    }
  auto p_data_issue = [&](int tile) {
    if (tile >= t1) return;
    const int stage = tile % STAGES;
    const int* idx = s_idx + (tile % RING) * TILE;
    const int a = lo + tile * TILE, fp = P1 ? a : a / ps;
    const int c = lane & 7;
    if (P1 && a + TILE <= hi) {
      const uint8_t* kb = p.k_cache + kvp * 128 + c * 16;
      const uint8_t* vb = p.v_cache + kvp * 128 + c * 16;
      const uint32_t so = stage * STAGE_BYTES;
      const uint64_t pol = policy_evict_first();
#pragma unroll
      for (int i = 0; i < PT / 16; ++i) {
        const int4 r4 = *reinterpret_cast<const int4*>(idx + PT * pw + 16 * i + 4 * (lane >> 3));
        const int rr[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const size_t off = (size_t)(uint32_t)rr[j] * (uint32_t)cache_stride;
          cp_async16_ef(pdst[i][j] + so, kb + off, pol);
          cp_async16_ef(pdst[i][j] + so + TILE * 128, vb + off, pol);
        }
      }
      return;
    }
#pragma unroll 1
    for (int k = (PT / 4) * pw; k < (PT / 4) * (pw + 1); ++k) {
      int tok = (lane >> 3) + 4 * k;
      int pos = a + tok;
      bool ok = pos < hi;
      size_t off = 0;
      if (ok) {
        long long row = P1 ? (long long)idx[tok] : (long long)idx[pos / ps - fp] * ps + pos % ps;
        off = (size_t)row * cache_stride;
      }
      uint32_t sk = s_base + stage * STAGE_BYTES + tok * 128 + ((c ^ (tok & 7)) << 4);
      cp_async16(sk, p.k_cache + kvp * 128 + c * 16 + off, ok ? 16 : 0);
      cp_async16(sk + TILE * 128, p.v_cache + kvp * 128 + c * 16 + off, ok ? 16 : 0);
    }
  };
  auto idx_issue = [&](int tile) {
    if constexpr (L != 1) { if (warp >= 8 && warp < 8 + NPW) p_idx_issue(tile); return; }
    if (wt < TILE) {
      int a = lo + tile * TILE;
      int pg = P1 ? a + wt : a / ps + wt;
      int lp = P1 ? min(a + TILE, lim_hi) - 1 : (min(a + TILE, lim_hi) - 1) / ps;
      bool ok = tile < lim_t1 && pg <= lp;
      const int* src = ptab + (ok ? pg : 0);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                   ::"r"(s_idx_base + ((wg * RING + tile % RING) * TILE + wt) * 4), "l"(src), "r"(ok ? 4 : 0));
    }
  };
  auto data_issue = [&](int tile) {
    if constexpr (L != 1) { if (warp >= 8 && warp < 8 + NPW) p_data_issue(tile); return; }
    if (tile >= t1) return;
    int stage = tile % STAGES;
    const int* idx = s_idx + (wg * RING + tile % RING) * TILE;
    int a = lo + tile * TILE;
    int fp = P1 ? a : a / ps;
    if constexpr (L != 1) {
      const int chunk = 4 * wg + (wt & 3);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        int tok = (wt >> 2) + 32 * i;
        int pos = a + tok;
        bool ok = pos < hi;
        size_t off = 0;
        if (ok) {
          long long row = P1 ? (long long)idx[tok] : (long long)idx[pos / ps - fp] * ps + pos % ps;
          off = (size_t)row * cache_stride;
        }
        uint32_t sk = s_base + stage * STAGE_BYTES + tok * 128 + ((chunk ^ (tok & 7)) << 4);
        cp_async16(sk, p.k_cache + kvp * 128 + chunk * 16 + off, ok ? 16 : 0);
        cp_async16(sk + TILE * 128, p.v_cache + kvp * 128 + chunk * 16 + off, ok ? 16 : 0);
      }
      return;
    }
    if (P1 && a + TILE <= hi) {
      const uint32_t so = s_base + stage * STAGE_BYTES;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int4 r4 = *reinterpret_cast<const int4*>(idx + 32 * warp + 16 * i + 4 * (lane >> 3));
        const int rr[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const size_t off = (size_t)(uint32_t)rr[j] * (uint32_t)cache_stride;
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(so + ddst[i][j]), "l"(kbase + off));
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(so + vdst[i][j]), "l"(vbase + off));
        }
      }
      return;
    }
#pragma unroll 1
    for (int i = 0; i < C::TPT; ++i) {
      int tok = ld_tok + i * (NT / 8);
      int pos = a + tok;
      bool ok = pos < hi;
      size_t off = 0;
      if (ok) {
        long long row = P1 ? (long long)idx[tok] : (long long)idx[pos / ps - fp] * ps + pos % ps;
        off = (size_t)row * cache_stride;
      }
      int nbytes = ok ? 16 : 0;
      uint32_t sk = s_base + stage * STAGE_BYTES + tok * 128 + ((ld_chunk ^ (L == 1 ? (tok & 7) : swzt<L>(tok))) << 4);
      uint32_t sv = s_base + stage * STAGE_BYTES + TILE * 128 + tok * 128 + ((ld_chunk ^ swzt<L>(tok)) << 4);
      cp_async16(sk, kbase + off, nbytes);
      cp_async16(sv, vbase + off, nbytes);
    }
  };
  const bool even = (V == 2 || V == 4) ? true : V == 3 ? false : (pwin == 0 && (L == 8 || p.B > 1));
  if (pwin == 0 && !even) {
#pragma unroll 1
    for (int s = 0; s < STAGES - 1; ++s) idx_issue(t0_full + s);
  }
  if (pwin) lo = max(0, seq - pwin + 1);
  hi = seq + L;
  n_tiles = (hi - lo + TILE - 1) / TILE;
  t0 = (pwin || even) ? (int)((unsigned)(split * n_tiles) / (unsigned)pS) : t0_full;
  t1 = (pwin || even) ? (int)((unsigned)((split + 1) * n_tiles) / (unsigned)pS) : min(n_tiles, lim_t1);
  if (obal) {
    auto bnd = [&](int j) -> int {
      const unsigned FWd = ((unsigned)p.dbg >> 24) & 255u;   // s64: 0 = xd's weights
      const unsigned FW = FWd ? FWd + 100u : (ob_h >= 8 ? 148u : 144u);
      const unsigned w = j <= ob_h ? (unsigned)j * FW : (unsigned)ob_h * FW + (unsigned)(j - ob_h) * (256u - FW);
      return (int)((unsigned long long)w * (unsigned)n_tiles / (unsigned)(ob_h * 256));
    };
    t0 = bnd(split); t1 = bnd(split + 1);
  }
  nt = max(0, t1 - t0);
  lim_t1 = t1; lim_hi = hi;
  if (pwin || even) {
#pragma unroll 1
    for (int s = 0; s < STAGES - 1; ++s) idx_issue(t0 + s);
  }
  cp_commit();
  cp_wait<0>();
  __syncthreads();
#pragma unroll 1
  for (int s = 0; s < STAGES - 1; ++s) {
    data_issue(t0 + s);
    idx_issue(t0 + s + STAGES - 1);
    cp_commit();
  }
  __syncwarp();
  const bool rope = (V == 2 || V == 3 || V == 4) ? false : p.rope_theta > 0.f;
  const int sl = lane & 7, rsub = lane >> 3;
  float inv_freq[4];
#pragma unroll
  for (int u = 0; u < 4; ++u)
    inv_freq[u] = rope ? __shfl_sync(0xffffffff, rope_inv_emu(p.rope_theta, threadIdx.x & 31), 4 * sl + u) : 0.f;
  constexpr int RPI = C::NW * 4;
  const int nrows = (split == 0 || lo + t1 * TILE > seq) ? NROWS : R;
#pragma unroll 1
  for (int r0 = 0; r0 < nrows; r0 += RPI) {
    if (r0 + warp * 4 >= nrows) continue;
    const int r = r0 + warp * 4 + rsub;
    const uint4 raw = *reinterpret_cast<const uint4*>(s_in + r * 64 + sl * 8);
    float x[8];
    {
      const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        x[2 * u] = __uint_as_float(w[u] << 16);
        x[2 * u + 1] = __uint_as_float(w[u] & 0xffff0000u);
      }
    }
    int j, kind;
    if (r < R) { j = r >> 4; kind = 0; }
    else if (r < R + 2 * L) { j = (r - R) >> 1; kind = 1; }
    else { j = (r - R - 2 * L) >> 1; kind = 2; }
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 8; ++u) ss += x[u] * x[u];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    float mul;
    if (kind < 2) {
      const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
      for (int u = 0; u < 8; ++u) x[u] *= rs;
      if (rope) {
        const float pos = (float)(seq + j);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          float sn, cs;
          rope_sincos(pos * inv_freq[u], &sn, &cs);
          const float y0 = __fsub_rn(__fmul_rn(x[2 * u], cs), __fmul_rn(x[2 * u + 1], sn)), y1 = __fadd_rn(__fmul_rn(x[2 * u], sn), __fmul_rn(x[2 * u + 1], cs));
          x[2 * u] = y0; x[2 * u + 1] = y1;
        }
      }
      mul = kind == 0 ? 1.f : 1.f / kscale;
    } else {
      mul = 1.f / vscale;
    }
    uint2 q8;
    q8.x = (uint32_t)f2_to_e4m3x2(x[0] * mul, x[1] * mul) | ((uint32_t)f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
    q8.y = (uint32_t)f2_to_e4m3x2(x[4] * mul, x[5] * mul) | ((uint32_t)f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
    uint8_t* dst;
    if (kind == 0) {
      if constexpr (L == 1) {
        dst = s_q + r * 64 + sl * 8;
        const int n = r & 7, byte = (r >> 3) * 64 + 8 * sl;
        *reinterpret_cast<uint2*>(smem + C::OFF_QB + n * 128 + (((byte >> 4) ^ n) << 4) + (byte & 15)) = q8;
      } else {
        const int hl = r & 15, m = j * 8 + (hl & 7), byte = (hl >> 3) * 64 + 8 * sl;
        dst = smem + C::OFF_QS + m * 128 + (((byte >> 4) ^ (m & 7)) << 4) + (byte & 15);
      }
    } else {
      const int h = kind == 1 ? ((r - R) & 1) : ((r - R - 2 * L) & 1);
      dst = (kind == 1 ? s_knew : s_vnew) + j * 128 + h * 64 + sl * 8;
    }
    *reinterpret_cast<uint2*>(dst) = q8;
  }
  fence_async();
  __syncthreads();
  static_assert(L * 16 <= NT, "one row chunk per thread");
  if (split == 0 && tid < L * 16) {
    {
      const int i = tid;
      int j = i >> 4, c = i & 15;
      int64_t row = p.cache_loc[b * L + j];
      uint8_t* dst = (c < 8 ? p.k_cache : p.v_cache) + (size_t)row * cache_stride + kvp * 128 + (c & 7) * 16;
      const uint8_t* src = (c < 8 ? s_knew : s_vnew) + j * 128 + (c & 7) * 16;
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
  }
  const float sc = p.sm_scale * p.qk_scale * kscale * 1.4426950408889634f;
  constexpr int NQ = 4;
  float m_r[NQ], l_r[NQ];
  float nmu[2] = {0.f, 0.f};   // verify: -max_scaled (0 while the row has no key)
#pragma unroll
  for (int q = 0; q < NQ; ++q) { m_r[q] = -INFINITY; l_r[q] = 0.f; }
  uint32_t qf[2][4][4];
  int kofs[2], vofs[2][2];
  const int vh = (L == 1) ? 0 : (warp >> 2);
  const int rh = (L == 1) ? 0 : ((warp >> 1) & 1);
  const int tb = (L == 1) ? warp * 32 : (warp & 1) * 32;
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int hk = (L == 1) ? h : vh;
    kofs[h] = g * 128 + (((4 * hk + t) ^ swz(g)) << 4);
    int cb = 4 * hk + (g >> 1), cofs = (g & 1) * 8;
    vofs[h][0] = (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + cofs;
    vofs[h][1] = (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + cofs;
    if constexpr (L == 1) {
      uint4 q = *reinterpret_cast<const uint4*>(s_q + (h * 8 + g) * 64 + t * 16);
      uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        qf[h][kk][0] = e4m3x2l_to_h2(w[kk]);
        qf[h][kk][1] = e4m3x2h_to_h2(w[kk]);
      }
    }
  }
  constexpr int NO = (L == 1) ? 8 : 9;
  float o[NO][4];
#pragma unroll
  for (int x = 0; x < NO; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
  const int wl = warp & 3;
  const uint32_t qs_addr = (uint32_t)__cvta_generic_to_shared(smem + C::OFF_QS) + vh * 64;
  const uint32_t vh_addr = (uint32_t)__cvta_generic_to_shared(smem + C::OFF_VH) + vh * TILE * 128;
  if constexpr (L == 1) {
  auto loop_sync = [&]() {
    if constexpr (L == 1) __syncthreads();
    else asm volatile("bar.sync %0, 128;\n" ::"r"(1 + wg) : "memory");
  };
  for (int it = 0; it < nt; ++it) {
    const int tile = t0 + it;
    cp_wait<STAGES - 2>();
    if constexpr (L == 1) fence_async();
    loop_sync();
    const int tstart = lo + tile * TILE;
    uint8_t* sK = s_tiles + (tile % STAGES) * STAGE_BYTES;
    const uint8_t* sV = sK + TILE * 128;
    if (tstart + TILE > seq) {  // this tile holds some of the block's new tokens: patch them in
      if constexpr (L == 1) {
        for (int i = tid; i < L * 16; i += NT) {
          int j = i >> 4, c = i & 15;
          int tok = seq + j - tstart;
          if (tok >= 0 && tok < TILE) {
            const uint8_t* src = (c < 8 ? s_knew : s_vnew) + j * 128 + (c & 7) * 16;
            uint8_t* dst = sK + (c < 8 ? 0 : TILE * 128) + tok * 128 + (((c & 7) ^ (c < 8 ? (tok & 7) : swzt<L>(tok))) << 4);
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
          }
        }
        fence_async();
      } else {
        for (int i = wt; i < L * 8; i += 128) {
          int j = i >> 3, kv = (i >> 2) & 1, chunk = 4 * wg + (i & 3);
          int tok = seq + j - tstart;
          if (tok >= 0 && tok < TILE) {
            const uint8_t* src = (kv ? s_vnew : s_knew) + j * 128 + chunk * 16;
            uint8_t* dst = sK + kv * TILE * 128 + tok * 128 + ((chunk ^ (tok & 7)) << 4);
            *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
          }
        }
      }
      loop_sync();
    }
    if constexpr (L != 1) {
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        int i = wt + k * 128;
        int tok = i >> 2, c = 4 * wg + (i & 3), h = wg;
        uint4 v = *reinterpret_cast<const uint4*>(sV + tok * 128 + ((c ^ (tok & 7)) << 4));
        uint4 h0 = make_uint4(e4m3x2l_to_h2(v.x), e4m3x2h_to_h2(v.x), e4m3x2l_to_h2(v.y), e4m3x2h_to_h2(v.y));
        uint4 h1 = make_uint4(e4m3x2l_to_h2(v.z), e4m3x2h_to_h2(v.z), e4m3x2l_to_h2(v.w), e4m3x2h_to_h2(v.w));
        uint8_t* row = smem + C::OFF_VH + h * TILE * 128 + tok * 128;
        int c0 = 2 * (c & 3);
        *reinterpret_cast<uint4*>(row + ((c0 ^ (tok & 7)) << 4)) = h0;
        *reinterpret_cast<uint4*>(row + (((c0 + 1) ^ (tok & 7)) << 4)) = h1;
      }
      fence_async();
      loop_sync();
    }
    data_issue(tile + STAGES - 1);
    idx_issue(tile + 2 * (STAGES - 1));
    cp_commit();
    if constexpr (L == 1) {
      const bool full = tstart + TILE <= hi;
      float s[2][2][4];
      {
        const uint32_t kb = s_base + (tile % STAGES) * STAGE_BYTES;
        const uint32_t qb = (uint32_t)__cvta_generic_to_shared(smem + C::OFF_QB);
        wg_fence();
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
          for (int mt = 0; mt < 2; ++mt) {
            wg_qk8(s[h][mt], make_desc(kb + mt * 8192 + h * 64), make_desc(qb + h * 64), 0);
            wg_qk8(s[h][mt], make_desc(kb + mt * 8192 + h * 64 + 32), make_desc(qb + h * 64 + 32), 1);
          }
        wg_commit();
        wg_wait0();
      }
      if (!full) {
#pragma unroll
        for (int gi = 0; gi < 2; ++gi)
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            int pos = tstart + gi * 64 + warp * 16 + g + (c >> 1) * 8;
            if (pos >= hi) { s[0][gi][c] = -INFINITY; s[1][gi][c] = -INFINITY; }
          }
      }
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float mx = fmaxf(fmaxf(s[h][0][e], s[h][0][e + 2]), fmaxf(s[h][1][e], s[h][1][e + 2]));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
          mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
          mx *= sc;
          float mn = fmaxf(m_r[h * 2 + e], mx);
          float msub = mn == -INFINITY ? 0.f : mn;
          float alpha = exp2f(m_r[h * 2 + e] - msub);
          m_r[h * 2 + e] = mn;
          float ls = 0.f;
#pragma unroll
          for (int gi = 0; gi < 2; ++gi) {
            float p0 = exp2f(fmaf(s[h][gi][e], sc, -msub)), p1 = exp2f(fmaf(s[h][gi][e + 2], sc, -msub));
            s[h][gi][e] = p0; s[h][gi][e + 2] = p1;
            ls += p0 + p1;
          }
          l_r[h * 2 + e] = l_r[h * 2 + e] * alpha + ls;
#pragma unroll
          for (int dmt = 0; dmt < 4; ++dmt) { o[h * 4 + dmt][e] *= alpha; o[h * 4 + dmt][e + 2] *= alpha; }
        }
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        const uint8_t* vp = sV + (gi * 64 + warp * 16) * 128;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t b0 = movtrans(pack_h2(s[h][gi][0], s[h][gi][1]));
          uint32_t b1 = movtrans(pack_h2(s[h][gi][2], s[h][gi][3]));
          uint2 va = *reinterpret_cast<const uint2*>(vp + vofs[h][0]);
          uint2 vb = *reinterpret_cast<const uint2*>(vp + vofs[h][1]);
          uint2 vc = *reinterpret_cast<const uint2*>(vp + 8 * 128 + vofs[h][0]);
          uint2 vd = *reinterpret_cast<const uint2*>(vp + 8 * 128 + vofs[h][1]);
          uint32_t vlo[8], vhi[8];
          v_frags_h(va, vb, vc, vd, vlo, vhi);
#pragma unroll
          for (int dmt = 0; dmt < 4; ++dmt)
            mma_f16(o[h * 4 + dmt], vlo[2 * dmt], vlo[2 * dmt + 1], vhi[2 * dmt], vhi[2 * dmt + 1], b0, b1);
        }
      }
    } else {
      float sacc[32];
      {
        const uint32_t kb = s_base + (tile % STAGES) * STAGE_BYTES + vh * 64;
        wg_fence();
        wg_qk(sacc, make_desc(qs_addr), make_desc(kb), 0);
        wg_qk(sacc, make_desc(qs_addr + 32), make_desc(kb + 32), 1);
        wg_commit();
        wg_wait0();
      }
      const bool full = tstart + TILE <= seq + 1 && (pwin == 0 || tstart >= seq + L - pwin);
      if (!full) {
#pragma unroll
        for (int nb = 0; nb < 8; ++nb)
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            int pos = tstart + nb * 8 + 2 * t + (c & 1);
            int pq = seq + 2 * wl + (c >> 1);
            bool ok = pos <= pq && (pwin == 0 || pos > pq - pwin);
            if (!ok) sacc[nb * 4 + c] = -INFINITY;
          }
      }
      float alpha[2];
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        float mx = -INFINITY;
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) mx = fmaxf(mx, fmaxf(sacc[nb * 4 + 2 * q], sacc[nb * 4 + 2 * q + 1]));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 2));
        mx *= sc;
        float mn = fmaxf(m_r[q], mx);
        float msub = mn == -INFINITY ? 0.f : mn;
        alpha[q] = exp2f(m_r[q] - msub);
        m_r[q] = mn;
        float ls = 0.f;
#pragma unroll
        for (int nb = 0; nb < 8; ++nb) {
          float p0 = exp2f(fmaf(sacc[nb * 4 + 2 * q], sc, -msub)), p1 = exp2f(fmaf(sacc[nb * 4 + 2 * q + 1], sc, -msub));
          sacc[nb * 4 + 2 * q] = p0; sacc[nb * 4 + 2 * q + 1] = p1;
          ls += p0 + p1;
        }
        l_r[q] = l_r[q] * alpha[q] + ls;
      }
      if (!__all_sync(0xffffffff, alpha[0] == 1.f && alpha[1] == 1.f)) {
#pragma unroll
        for (int nd = 0; nd < 8; ++nd) {
          o[nd][0] *= alpha[0]; o[nd][1] *= alpha[0];
          o[nd][2] *= alpha[1]; o[nd][3] *= alpha[1];
        }
      }
      uint32_t pa[4][4];
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) {
        pa[ks][0] = pack_h2(sacc[ks * 8 + 0], sacc[ks * 8 + 1]);
        pa[ks][1] = pack_h2(sacc[ks * 8 + 2], sacc[ks * 8 + 3]);
        pa[ks][2] = pack_h2(sacc[ks * 8 + 4], sacc[ks * 8 + 5]);
        pa[ks][3] = pack_h2(sacc[ks * 8 + 6], sacc[ks * 8 + 7]);
      }
      wg_fence();
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) wg_pv(&o[0][0], pa[ks], make_desc(vh_addr + ks * 2048));
      wg_commit();
      wg_wait0();
    }
  }
  } else {
    constexpr int NB = 256 + 32 * NPW;
    auto FULL = [](int tile, int w) { return 1 + 2 * (tile % STAGES) + w; };
    auto EMPTY = [](int tile) { return 1 + 2 * STAGES + tile % STAGES; };
    constexpr int NF = 32 * NPW + 128;
    if (warp >= 8) {
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(VER_PREG));
      if (warp >= 8 + NPW) return;
      int r_iss = (t0 + STAGES - 1) % RING, r_idx = (t0 + 2 * (STAGES - 1)) % RING;
      const uint8_t* kpl = p.k_cache + kvp * 128 + (lane & 7) * 16;
      const uint8_t* vpl = p.v_cache + kvp * 128 + (lane & 7) * 16;
      const uint64_t pol = policy_evict_first();
      const int* idxl = s_idx + PT * pw + 4 * (lane >> 3);
      const int tfast = min(t1, hi >= lo ? (hi - lo) / TILE : 0);   // tl < tfast <=> tl < t1 && lo + (tl + 1) TILE <= hi
      int pg_i = lo + (t0 + 2 * (STAGES - 1)) * TILE + lane + PT * pw, tl_i = t0 + 2 * (STAGES - 1);
      const int* pp_i = ptab + pg_i;
      uint32_t sd_i = s_idx_base + (r_idx * TILE + lane + PT * pw) * 4;
      auto pbody = [&](const int it, auto stc) {
        const int SC_ = stc, SI_ = (SC_ + STAGES - 1) % STAGES;
        const int tile = t0 + it;
        cp_wait<STAGES - 2>();
        const int tstart = lo + tile * TILE;
        uint8_t* sK = s_tiles + SC_ * STAGE_BYTES;
        if (tstart + TILE > seq) {
          for (int i = lane; i < L * 16; i += 32) {
            int j = i >> 4, c = i & 15;
            int tok = seq + j - tstart;
            if (tok >= 0 && tok < TILE && tok / PT == pw) {
              const uint8_t* src = (c < 8 ? s_knew : s_vnew) + j * 128 + (c & 7) * 16;
              uint8_t* dst = sK + (c < 8 ? 0 : TILE * 128) + tok * 128 + (((c & 7) ^ (tok & 7)) << 4);
              *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
            }
          }
          __syncwarp();
        }
        fence_async();
        bar_arrive(1 + 2 * SC_, NF);
        bar_arrive(2 + 2 * SC_, NF);
        if (it >= 1) bar_sync(1 + 2 * STAGES + SI_, NB);   // consumers done with tile-1's stage (= tile+2's)
        {
          const int tl = tile + STAGES - 1;
          const int a = lo + tl * TILE;
          if (P1 && tl < tfast) {
            const int4 r4 = *reinterpret_cast<const int4*>(idxl + r_iss * TILE);
            const uint32_t so = SI_ * STAGE_BYTES;
            const int rr[4] = {r4.x, r4.y, r4.z, r4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const uint32_t off = (uint32_t)rr[j] * (uint32_t)cache_stride;
              cp_async16_ef(pdst[0][j] + so, kpl + off, pol);
              cp_async16_ef(pdst[0][j] + so + TILE * 128, vpl + off, pol);
            }
          } else {
            p_data_issue(tl);
          }
        }
        if (P1) {
          if (lane < PT) {
            const bool ok = tl_i < lim_t1 && pg_i < lim_hi;
            asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(sd_i), "l"(ok ? pp_i : ptab), "r"(ok ? 4 : 0));
          }
          pg_i += TILE; pp_i += TILE; ++tl_i;
          sd_i = r_idx == RING - 1 ? sd_i - (RING - 1) * TILE * 4 : sd_i + TILE * 4;
        } else if (lane < PT) {
          const int tl = tile + 2 * (STAGES - 1);
          const int e = lane + PT * pw;
          const int a = lo + tl * TILE;
          int pg = P1 ? a + e : a / ps + e;
          int lp = P1 ? min(a + TILE, lim_hi) - 1 : (min(a + TILE, lim_hi) - 1) / ps;
          const bool ok = tl < lim_t1 && pg <= lp;
          asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                       ::"r"(s_idx_base + (r_idx * TILE + e) * 4), "l"(ptab + (ok ? pg : 0)), "r"(ok ? 4 : 0));
        }
        cp_commit();
        r_iss = r_iss == RING - 1 ? 0 : r_iss + 1;
        r_idx = r_idx == RING - 1 ? 0 : r_idx + 1;
            };
      if (nt > 0) {
        int it = 0;
        int s0 = t0 % STAGES;
        for (; s0 != 0 && it < nt; ++it, s0 = s0 == STAGES - 1 ? 0 : s0 + 1) pbody(it, s0);
        while (it < nt) {
          pbody(it, ICst<0>()); if (++it >= nt) break;
          pbody(it, ICst<1>()); if (++it >= nt) break;
          pbody(it, ICst<2>()); ++it;
        }
      }
      if (nt > 0) bar_sync(EMPTY(t0 + nt - 1), NB);
      cp_wait<0>();
      return;
    } else {
      asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(VER_CREG));
      uint32_t dq0 = __shfl_sync(0xffffffff, (uint32_t)make_desc(qs_addr), 0);
      uint32_t dk0 = __shfl_sync(0xffffffff, (uint32_t)make_desc(s_base + vh * 64), 0);
      uint8_t* vtp = smem + C::OFF_VH + vh * 8192;
      uint32_t dv0 = __shfl_sync(0xffffffff, ((uint32_t)__cvta_generic_to_shared(vtp) & 0x3FFFF) >> 4 | (1u << 16), 0);
      fence_async();
      // V^T: thread (c = lane >> 2, j = lane & 3) loads dims 16j..16j+15 of tokens T0 = 16 wl + 2 (c >> 1) + 8 (c & 1)
      // and T0 + 1 (k-slots 2c, 2c+1 of this warp's 16-key chunk wl, matching the P fragment order), pairs bytes and
      // stores 8 transposed 8x8 b16 matrices (V^T rows 8G..8G+7, G = 2 i + h <-> dims 16 j' + 4 i + 2 h + e)
      const int smc = (wt & 31) >> 2, smj = wt & 3;
      const int T0 = 16 * wl + 2 * (smc >> 1) + 8 * (smc & 1);
      const uint32_t vsA = (uint32_t)__cvta_generic_to_shared(s_tiles) + TILE * 128 + T0 * 128 + (((4 * vh + smj) ^ (T0 & 7)) << 4);
      const uint32_t vsB = (uint32_t)__cvta_generic_to_shared(s_tiles) + TILE * 128 + (T0 + 1) * 128 + (((4 * vh + smj) ^ ((T0 + 1) & 7)) << 4);
      const int sL = wt & 31, sr = sL & 7;
      const uint32_t vtA = (uint32_t)__cvta_generic_to_shared(vtp) + 512 * (sL >> 3) + 64 * sr + ((wl ^ ((sr >> 1) & 3)) << 4);
      uint32_t qa[2][4];
#pragma unroll
      for (int kk = 0; kk < 2; ++kk)
#pragma unroll
        for (int x = 0; x < 4; ++x) {
          const int m = 16 * wl + g + 8 * (x & 1), byte = vh * 64 + 32 * kk + 16 * (x >> 1) + 4 * t;
          qa[kk][x] = *reinterpret_cast<const uint32_t*>(smem + C::OFF_QS + m * 128 + (((byte >> 4) ^ (m & 7)) << 4) + (byte & 15));
        }
      if (vh == 1 && VER_STAGGER > 0) __nanosleep(VER_STAGGER);
      uint32_t vsAx = vsA, vsBx = vsB, vtAx = vtA;
      static_assert(STAGES == 3, "u3: three bodies");
      const int it_m = (seq + 1 - lo) / TILE - t0;   // first iteration whose tile reaches the block's own tokens (lo <= seq)
      int fbar = __shfl_sync(0xffffffff, 1 + vh, 0), vbar = __shfl_sync(0xffffffff, 1 + 3 * STAGES + vh, 0);
      auto body = [&](const int it, auto stc) {
        const int stage = stc;
        const int tile = t0 + it;
        const int tstart = lo + tile * TILE;
        // keep the loop-invariant addresses in registers (no per-iteration rematerialization)
        asm volatile("" : "+r"(vsAx), "+r"(vsBx), "+r"(vtAx), "+r"(fbar), "+r"(vbar));
        bar_sync(fbar + 2 * stage, NF);
        {
          const uint4 a = lds128(vsAx + stage * STAGE_BYTES), b = lds128(vsBx + stage * STAGE_BYTES);
          stsm4t(vtAx + (it & 1) * 16384u, prmt(a.x, b.x, 0x5140), prmt(a.x, b.x, 0x7362), prmt(a.y, b.y, 0x5140), prmt(a.y, b.y, 0x7362));
          stsm4t(vtAx + (it & 1) * 16384u + 2048, prmt(a.z, b.z, 0x5140), prmt(a.z, b.z, 0x7362), prmt(a.w, b.w, 0x5140), prmt(a.w, b.w, 0x7362));
        }
        float sacc[32];
        const uint32_t dk = dk0 + (uint32_t)((stage * STAGE_BYTES) >> 4);
        wg_fence();
        wg_qk_ssf(sacc, dq0, dk, 0);
        wg_qk_ssf(sacc, dq0 + 2, dk + 2, 1);
        wg_commit();
        wg_wait<0>();
        bar_arrive(1 + 2 * STAGES + stage, NB);
        if (it >= it_m || pwin != 0) {   // causal (+ window) mask: the block's own tokens (tstart + TILE > seq + 1)
#pragma unroll
          for (int nb = 0; nb < 8; ++nb)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              int pos = tstart + nb * 8 + 2 * t + (c & 1);
              int pq = seq + 2 * wl + (c >> 1);
              bool ok = pos <= pq && (pwin == 0 || pos > pq - pwin);
              if (!ok) sacc[nb * 4 + c] = -INFINITY;
            }
        }
        uint32_t pa[2][4];
        sm_f32n(sacc, m_r, nmu, o, sc, pa);
        fence_async();
        bar_sync(vbar, 128);   // this head's V^T tile is complete
        wg_fence();
        wg_pv64x(&o[0][0], pa[0], dv0 + (it & 1) * 1024u);   // o starts at 0 (0 + P V = P V; the first tile's rescale is 0 * 0)
        wg_pv64x(&o[0][0], pa[1], dv0 + (it & 1) * 1024u + 2);
        wg_commit();   // PV(it) stays in flight: landed by the next tile's wait (with its QK) or the one after the loop
      };
      if (nt > 0) {
        int it = 0, s0 = t0 % STAGES;
        for (; s0 != 0 && it < nt; ++it, s0 = s0 == STAGES - 1 ? 0 : s0 + 1) body(it, s0);
        while (it < nt) {
          body(it, ICst<0>()); if (++it >= nt) break;
          body(it, ICst<1>()); if (++it >= nt) break;
          body(it, ICst<2>()); ++it;
        }
      }
      wg_wait<0>();
      quad_l(o);   // FA3: the row sums of the FP32 P, reduced over the quad
      l_r[0] = o[8][0]; l_r[1] = o[8][2];
    }
  }
  if constexpr (L != 1) {
    if (pS > 1) {
      const int NKVP = Hkv / 2;
      const size_t ws_base = ((size_t)(b * NKVP + kvp) * pS) * R;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = (2 * wl) * 16 + vh * 8 + g + 16 * h;
        const float lsum = l_r[h], M = m_r[h];
        const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
        const size_t idx = ws_base + (size_t)split * R + r;
        st_row64(p.ws_o + idx * 64, o, h, inv, t);
        if (t == 0) p.ws_lse[idx] = (lsum > 0.f && M != -INFINITY) ? M + log2f(lsum) : -INFINITY;
      }
      return;
    }
  }
  cp_wait<0>();
  if constexpr (L == 1) __syncthreads(); else bar_sync(15, 256);
  float* e_o = reinterpret_cast<float*>(s_tiles);
  float* e_m = e_o + C::NSLOT * R * 64;
  float* e_l = e_m + C::NSLOT * R;
#pragma unroll
  for (int q = 0; q < NQ; ++q) {
    if constexpr (L == 1) {
      l_r[q] += __shfl_xor_sync(0xffffffff, l_r[q], 4);
      l_r[q] += __shfl_xor_sync(0xffffffff, l_r[q], 8);
      l_r[q] += __shfl_xor_sync(0xffffffff, l_r[q], 16);
    }
  }
  if constexpr (L == 1) {
    if (pmode <= 3 || pmode == 7) {
      constexpr int ST = 64;
      float* fo = e_o;
      float* fm = e_o + C::NSLOT * R * ST;
      float* fl = fm + C::NSLOT * R;
      float* so = fo + warp * R * ST;
#pragma unroll
      for (int hh = 0; hh < 2; ++hh)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int row = hh * 8 + 2 * t + e;
          const int fq = (t & 1) | ((t & 2) << 1);
          *reinterpret_cast<float4*>(so + row * ST + ((2 * g) ^ fq) * 4) = make_float4(o[hh * 4][e], o[hh * 4][e + 2], o[hh * 4 + 1][e], o[hh * 4 + 1][e + 2]);
          *reinterpret_cast<float4*>(so + row * ST + ((2 * g + 1) ^ fq) * 4) = make_float4(o[hh * 4 + 2][e], o[hh * 4 + 2][e + 2], o[hh * 4 + 3][e], o[hh * 4 + 3][e + 2]);
        }
      if (g == 0) {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
          const int row = (q >> 1) * 8 + 2 * t + (q & 1);
          fm[warp * R + row] = m_r[q];
          fl[warp * R + row] = l_r[q];
        }
      }
      __syncthreads();
      const int row = tid >> 3, jq = tid & 7, fr = ((row >> 1) & 1) | (row & 4);
      float M = -INFINITY;
#pragma unroll
      for (int sl = 0; sl < C::NSLOT; ++sl) M = fmaxf(M, fm[sl * R + row]);
      const float Ms = M == -INFINITY ? 0.f : M;
      float lsum = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int sl = 0; sl < C::NSLOT; ++sl) {
        const float w = exp2f(fm[sl * R + row] - Ms);
        lsum += w * fl[sl * R + row];
        const float4 v0 = *reinterpret_cast<const float4*>(fo + (sl * R + row) * ST + (jq ^ fr) * 4);
        const float4 v1 = *reinterpret_cast<const float4*>(fo + (sl * R + row) * ST + ((jq + 8) ^ fr) * 4);
        a[0] += w * v0.x; a[1] += w * v0.y; a[2] += w * v0.z; a[3] += w * v0.w;
        a[4] += w * v1.x; a[5] += w * v1.y; a[6] += w * v1.z; a[7] += w * v1.w;
      }
      const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
#pragma unroll
      for (int u = 0; u < 8; ++u) a[u] *= inv;
      if (pS == 1) {
        float ss = 0.f;
#pragma unroll
        for (int u = 0; u < 8; ++u) { a[u] *= vscale; ss += a[u] * a[u]; }
        ss += __shfl_xor_sync(0xffffffff, ss, 1);
        ss += __shfl_xor_sync(0xffffffff, ss, 2);
        ss += __shfl_xor_sync(0xffffffff, ss, 4);
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const uint2 gra = *reinterpret_cast<const uint2*>(s_gate + row * 64 + 4 * jq);
        const uint2 grb = *reinterpret_cast<const uint2*>(s_gate + row * 64 + 32 + 4 * jq);
        const uint32_t gw[4] = {gra.x, gra.y, grb.x, grb.y};
        uint32_t ow[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float g0 = __uint_as_float(gw[u] << 16), g1 = __uint_as_float(gw[u] & 0xffff0000u);
          const __nv_bfloat162 y = __floats2bfloat162_rn(a[2 * u] * rs / (1.f + __expf(-g0)), a[2 * u + 1] * rs / (1.f + __expf(-g1)));
          ow[u] = *reinterpret_cast<const uint32_t*>(&y);
        }
        const int head = kvp * 16 + row;
        *reinterpret_cast<uint2*>(p.out + (size_t)b * p.Hq * 64 + head * 64 + 4 * jq) = make_uint2(ow[0], ow[1]);
        *reinterpret_cast<uint2*>(p.out + (size_t)b * p.Hq * 64 + head * 64 + 32 + 4 * jq) = make_uint2(ow[2], ow[3]);
      } else {
        const size_t ws_b = ((size_t)(b * (Hkv / 2) + kvp) * pS) * R;
        const size_t idx = ws_b + (size_t)split * R + row;
        if (pmode == 7) {
          const uint32_t tg = (uint32_t)fc_e[0] + 1u;
          uint64_t* dst = reinterpret_cast<uint64_t*>(p.ws_o) + idx * 32 + 2 * jq;
          st_ll2u(dst, h2u(a[0], a[1]), h2u(a[2], a[3]), tg);
          st_ll2u(dst + 16, h2u(a[4], a[5]), h2u(a[6], a[7]), tg);
          if ((tid & 7) == 0) st_ll1u(reinterpret_cast<uint64_t*>(p.ws_lse) + idx, __float_as_uint(lsum > 0.f ? Ms + log2f(lsum) : -INFINITY), tg);
          fcomb_v<L, VS>(p, b * (Hkv / 2) + kvp, b, kvp, split, warp, 4, R, -1, vscale);
        } else {
        *reinterpret_cast<float4*>(p.ws_o + idx * 64 + 4 * jq) = make_float4(a[0], a[1], a[2], a[3]);
        *reinterpret_cast<float4*>(p.ws_o + idx * 64 + 32 + 4 * jq) = make_float4(a[4], a[5], a[6], a[7]);
        if ((tid & 7) == 0) p.ws_lse[idx] = lsum > 0.f ? Ms + log2f(lsum) : -INFINITY;
        }
      }
      return;
    }
    float* so = e_o + warp * R * 64;
#pragma unroll
    for (int x = 0; x < 8; ++x)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        int row = (x >> 2) * 8 + 2 * t + (c & 1);
        int dim = g * 8 + 2 * (x & 3) + (c >> 1);
        so[row * 64 + dim] = o[x][c];
      }
    if (g == 0) {
#pragma unroll
      for (int q = 0; q < NQ; ++q) {
        int row = (q >> 1) * 8 + 2 * t + (q & 1);
        e_m[warp * R + row] = m_r[q];
        e_l[warp * R + row] = l_r[q];
      }
    }
  } else if (warp < 8) {
    const int r0 = (2 * wl) * 16 + vh * 8 + g, r1 = r0 + 16;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      *reinterpret_cast<float2*>(e_o + r0 * 64 + 16 * t + 2 * nd) = make_float2(o[nd][0], o[nd][1]);
      *reinterpret_cast<float2*>(e_o + r1 * 64 + 16 * t + 2 * nd) = make_float2(o[nd][2], o[nd][3]);
    }
    if (t == 0) {
      e_m[r0] = m_r[0]; e_l[r0] = l_r[0];
      e_m[r1] = m_r[1]; e_l[r1] = l_r[1];
    }
  }
  if constexpr (L == 1) __syncthreads(); else bar_sync(15, 256);
  const int NKVP = Hkv / 2;
  auto gate_of = [&](int r) -> __nv_bfloat162 {
    if constexpr (L == 1) return reinterpret_cast<const __nv_bfloat162*>(s_gate + r * 64)[lane];
    const int j = r >> 4, head = kvp * 16 + (r & 15);
    return qkv_pair(p, (size_t)(b * L + j) * row_len + (Hq + 2 * Hkv) * 64 + head * 64 + 2 * lane);
  };
  const size_t ws_base = ((size_t)(b * NKVP + kvp) * pS) * R;
#pragma unroll 1
  for (int r = warp; r < R; r += (L == 1 ? C::NW : 8)) {
    float M = -INFINITY;
#pragma unroll
    for (int sl = 0; sl < C::NSLOT; ++sl) M = fmaxf(M, e_m[sl * R + r]);
    float Ms = M == -INFINITY ? 0.f : M;
    float lsum = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
    for (int sl = 0; sl < C::NSLOT; ++sl) {
      float w = exp2f(e_m[sl * R + r] - Ms);
      lsum += w * e_l[sl * R + r];
      float2 v = reinterpret_cast<const float2*>(e_o + (sl * R + r) * 64)[lane];
      a0 += w * v.x; a1 += w * v.y;
    }
    float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    a0 *= inv; a1 *= inv;
    if (pS == 1) {
      finalize<L>(p, b, kvp, r, lane, a0, a1, vscale, gate_of(r));
    } else {
      size_t idx = ws_base + (size_t)split * R + r;
      reinterpret_cast<float2*>(p.ws_o + idx * 64)[lane] = make_float2(a0, a1);
      if (lane == 0) p.ws_lse[idx] = lsum > 0.f ? Ms + log2f(lsum) : -INFINITY;
    }
  }
}
template <int L, int NP>
__global__ void __launch_bounds__(256) combine2_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  if (0) asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  constexpr int R = L * 16;
  __shared__ float s_w[256];
  __shared__ __align__(16) float s_red[16][64];
  __shared__ float s_inv;
  const int r = blockIdx.x, kvp = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, q = tid & 15, sg = tid >> 4;
  const int S = p.S;
  const size_t ws_base = ((size_t)(b * (p.Hkv / 2) + kvp) * S) * R;
  const float4* wo = reinterpret_cast<const float4*>(p.ws_o + (ws_base + r) * 64) + q;
  __nv_bfloat162 g2;
  {
    const int row_len = (2 * p.Hq + 2 * p.Hkv) * 64, gate_off = (p.Hq + 2 * p.Hkv) * 64;
    const int j = r >> 4, head = kvp * 16 + (r & 15);
    g2 = qkv_pair(p, (size_t)(b * L + j) * row_len + gate_off + head * 64 + 2 * lane);
  }
  const float vscale = *p.v_scale;
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  float4 v[NP];
#pragma unroll
  for (int u = 0; u < NP; ++u) {
    const int sp = sg + 16 * u;
    v[u] = sp < S ? __ldcg(wo + (size_t)sp * R * 16) : make_float4(0.f, 0.f, 0.f, 0.f);
  }
  s_w[tid] = tid < S ? __ldcg(p.ws_lse + ws_base + (size_t)tid * R + r) : -INFINITY;
  __syncthreads();
  if (warp == 0) {
    float x[8], M = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) { x[i] = s_w[lane + 32 * i]; M = fmaxf(M, x[i]); }
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o));
    const float Ms = M == -INFINITY ? 0.f : M;
    float l = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float w = exp2f(x[i] - Ms); s_w[lane + 32 * i] = w; l += w; }
    l = warp_sum(l);
    if (lane == 0) s_inv = l > 0.f ? 1.f / l : 0.f;
  }
  __syncthreads();
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int u = 0; u < NP; ++u) {
    const float w = s_w[(sg + 16 * u) & 255];
    a.x += w * v[u].x; a.y += w * v[u].y; a.z += w * v[u].z; a.w += w * v[u].w;
  }
  *reinterpret_cast<float4*>(&s_red[sg][4 * q]) = a;
  __syncthreads();
  if (warp == 0) {
    float x0 = 0.f, x1 = 0.f;
#pragma unroll 4
    for (int g = 0; g < 16; ++g) { const float2 t2 = *reinterpret_cast<const float2*>(&s_red[g][2 * lane]); x0 += t2.x; x1 += t2.y; }
    finalize<L>(p, b, kvp, r, lane, x0 * s_inv, x1 * s_inv, vscale, g2);
  }
}
template <int L, int NB>
__global__ void __launch_bounds__(256) combine_rows_kernel(Params p) {
  constexpr int R = L * 16;
  const int kvp = blockIdx.y, b = blockIdx.z;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int r0 = blockIdx.x * 16 + warp * 2;
  __nv_bfloat162 g2[2];
  {
    const int row_len = (2 * p.Hq + 2 * p.Hkv) * 64, gate_off = (p.Hq + 2 * p.Hkv) * 64;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      int r = r0 + i, j = r >> 4, head = kvp * 16 + (r & 15);
      g2[i] = qkv_pair(p, (size_t)(b * L + j) * row_len + gate_off + head * 64 + 2 * lane);
    }
  }
  const float vscale = *p.v_scale;
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  const int S = p.S;
  const size_t ws_base = ((size_t)(b * (p.Hkv / 2) + kvp) * S) * R;
  float2 v[2][8];
  auto load_batch = [&](int s0) {
#pragma unroll
    for (int u = 0; u < 8; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i)
        v[i][u] = s0 + u < S ? __ldcg(reinterpret_cast<const float2*>(p.ws_o + (ws_base + (size_t)(s0 + u) * R + r0 + i) * 64) + lane)
                             : make_float2(0.f, 0.f);
  };
  load_batch(0);
  float lse[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) lse[i] = lane < S ? __ldcg(p.ws_lse + ws_base + (size_t)lane * R + r0 + i) : -INFINITY;
  float w[2], inv[2], a0[2] = {0.f, 0.f}, a1[2] = {0.f, 0.f};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    float M = lse[i];
#pragma unroll
    for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o));
    w[i] = lane < S ? exp2f(lse[i] - (M == -INFINITY ? 0.f : M)) : 0.f;
    inv[i] = 1.f / warp_sum(w[i]);
  }
  auto acc_batch = [&](int s0) {
#pragma unroll
    for (int u = 0; u < 8; ++u)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        float wu = __shfl_sync(0xffffffff, w[i], (s0 + u) & 31);
        a0[i] += wu * v[i][u].x; a1[i] += wu * v[i][u].y;
      }
  };
  acc_batch(0);
#pragma unroll
  for (int nb = 1; nb < NB; ++nb) {
    if (nb * 8 < S) { load_batch(nb * 8); acc_batch(nb * 8); }
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) finalize<L>(p, b, kvp, r0 + i, lane, a0[i] * inv[i], a1[i] * inv[i], vscale, g2[i]);
}
struct V1C {
  static constexpr int L = 8, TILE = 64, STAGES = 3, RING = 2 * STAGES, NT = 160;
  static constexpr int KB = TILE * 64;
  static constexpr int STAGE_BYTES = 2 * KB;
  static constexpr int OFF_VH = STAGES * STAGE_BYTES;
  static constexpr int OFF_ONES = OFF_VH + TILE * 128;
  static constexpr int OFF_QS = OFF_ONES + 2048;
  static constexpr int OFF_RING = OFF_QS + 4096;
  static constexpr int OFF_KNEW = OFF_RING + RING * TILE * 4;
  static constexpr int OFF_VNEW = OFF_KNEW + L * 64;
  static constexpr int END = OFF_VNEW + L * 64;
  static constexpr int NROWS = 64 + 2 * L;
  static constexpr int OFF_IN = OFF_VH;
  static constexpr int SMEM = END + 7 * 2048 + 1024;
  static_assert(OFF_IN + NROWS * 128 <= OFF_QS, "staged rows fit in the V^T region");
  static_assert(64 * 64 * 4 + 2 * 64 * 4 <= OFF_VH, "epilogue rows fit in the stages");
};
__device__ __forceinline__ uint32_t desc64_lo(uint32_t saddr) { return (saddr & 0x3FFFF) >> 4 | (1u << 16); }
template <bool P1, bool VI = false>
__global__ void __launch_bounds__(V1C::NT, V1_MINB) vattn_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  using C = V1C;
  constexpr int L = C::L, TILE = C::TILE, STAGES = C::STAGES, RING = C::RING, R = L * 16;
  constexpr int STAGE_BYTES = C::STAGE_BYTES, NROWS = C::NROWS;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  uint8_t* s_tiles = smem;
  int* s_idx = reinterpret_cast<int*>(smem + C::OFF_RING);
  uint8_t* s_knew = smem + C::OFF_KNEW;
  uint8_t* s_vnew = smem + C::OFF_VNEW;
  __nv_bfloat16* s_in = reinterpret_cast<__nv_bfloat16*>(smem + C::OFF_IN);
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  const int split = VI ? (int)(blockIdx.x >> 1) : (int)blockIdx.x, kvh = VI ? (int)(blockIdx.x & 1) : (int)blockIdx.y, b = blockIdx.z;
  const int kvp = kvh >> 1, hl = kvh & 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int Hq = p.Hq, Hkv = p.Hkv;
  const int row_len = (2 * Hq + 2 * Hkv) * 64;
  const int seq = p.seq_lens[b];
  if (p.S > 1 && split == 0 && tid < 64) {
    const int j = tid >> 3, head = kvp * 16 + hl * 8 + (tid & 7);
    asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.qkv) + ((size_t)(b * L + j) * row_len + (Hq + 2 * Hkv) * 64 + head * 64) * (p.qkv_f32 ? 4 : 2))); if (p.qkv_f32) asm volatile("prefetch.global.L2 [%0];" :: "l"(reinterpret_cast<const char*>(p.qkv) + ((size_t)(b * L + j) * row_len + (Hq + 2 * Hkv) * 64 + head * 64) * 4 + 128));
  }
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  {
    const uint32_t base = (uint32_t)__cvta_generic_to_shared(s_in);
    for (int i = tid; i < NROWS * 8; i += 128) {
      if (tid >= 128) break;
      const int r = i >> 3, c = i & 7;
      int j, col;
      if (r < 64) { j = r >> 3; col = kvh * 8 + (r & 7); }
      else if (r < 64 + L) { j = r - 64; col = Hq + kvh; }
      else { j = r - 64 - L; col = Hq + Hkv + kvh; }
      qkv_stage16(p, base + r * 128 + c * 16, (size_t)(b * L + j) * row_len + col * 64 + c * 8);
    }
  }
  const int cache_stride = Hkv * 64;
  const int ps = p.page_size;
  const int n_split_full = (p.max_pages * ps + TILE - 1) / TILE;
  const int t0_full = (int)((unsigned)(split * n_split_full) / (unsigned)p.S);
  int lim_t1 = (int)((unsigned)((split + 1) * n_split_full) / (unsigned)p.S), lim_hi = p.max_pages * ps;
  int lo = 0, hi = 0, n_tiles = 0, t0 = t0_full, t1 = 0, nt = 0;
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  const uint32_t s_base = (uint32_t)__cvta_generic_to_shared(s_tiles);
  const uint32_t s_idx_base = (uint32_t)__cvta_generic_to_shared(s_idx);
  auto idx_issue = [&](int tile) {
    if (warp != 4) return;
#pragma unroll
    for (int h2 = 0; h2 < 2; ++h2) {
      const int e = lane + 32 * h2;
      const int a = lo + tile * TILE;
      const int pg = P1 ? a + e : a / ps + e;
      const int lp = P1 ? min(a + TILE, lim_hi) - 1 : (min(a + TILE, lim_hi) - 1) / ps;
      const bool ok = tile < lim_t1 && pg <= lp;
      const int* src = ptab + (ok ? pg : 0);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                   ::"r"(s_idx_base + ((tile % RING) * TILE + e) * 4), "l"(src), "r"(ok ? 4 : 0));
    }
  };
  const int pc = lane & 3, ptok = lane >> 2;
  auto data_issue = [&](int tile) {
    if (warp != 4 || tile >= t1) return;
    const int stage = tile % STAGES;
    const int* idx = s_idx + (tile % RING) * TILE;
    const int a = lo + tile * TILE, fp = P1 ? a : a / ps;
    const uint8_t* kb = p.k_cache + kvh * 64 + pc * 16;
    const uint8_t* vb = p.v_cache + kvh * 64 + pc * 16;
    const uint32_t sk = s_base + stage * STAGE_BYTES;
    const bool whole = P1 && a + TILE <= hi;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int tok = ptok + 8 * k;
      const int pos = a + tok;
      const bool ok = whole || pos < hi;
      size_t off = 0;
      if (ok) {
        const long long row = P1 ? (long long)idx[tok] : (long long)idx[pos / ps - fp] * ps + pos % ps;
        off = (size_t)row * cache_stride;
      }
      cp_async16_l2(sk + tok * 64 + ((pc ^ ((tok >> 1) & 3)) << 4), kb + off, ok ? 16 : 0);
      cp_async16_l2(sk + C::KB + (tok ^ ((tok >> 1) & 1)) * 64 + pc * 16, vb + off, ok ? 16 : 0);
    }
  };
  if (p.window == 0) {
#pragma unroll 1
    for (int s = 0; s < STAGES - 1; ++s) idx_issue(t0_full + s);
  }
  if (p.window) lo = max(0, seq - p.window + 1);
  hi = seq + L;
  n_tiles = (hi - lo + TILE - 1) / TILE;
  t0 = p.window ? (int)((unsigned)(split * n_tiles) / (unsigned)p.S) : t0_full;
  t1 = p.window ? (int)((unsigned)((split + 1) * n_tiles) / (unsigned)p.S) : min(n_tiles, lim_t1);
  nt = max(0, t1 - t0);
  lim_t1 = t1; lim_hi = hi;
  if (p.window) {
#pragma unroll 1
    for (int s = 0; s < STAGES - 1; ++s) idx_issue(t0 + s);
  }
  cp_commit();
  float2* s_cs = reinterpret_cast<float2*>(smem + C::END);
  if (p.rope_theta > 0.f && tid < 128) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int e = tid + 128 * u, jj = e >> 5, pi = e & 31;
      const float inv_freq = rope_inv_emu(p.rope_theta, threadIdx.x & 31);
      float sn, cs;
      rope_sincos((float)(seq + jj) * inv_freq, &sn, &cs);
      s_cs[e] = make_float2(cs, sn);
    }
  }
  cp_wait<0>();
  if (warp == 4) __syncwarp(); else bar_sync(2 + 2 * STAGES, 128);
#pragma unroll 1
  for (int s = 0; s < STAGES - 1; ++s) {
    data_issue(t0 + s);
    idx_issue(t0 + s + STAGES - 1);
    cp_commit();
  }
  {
    const bool rope = p.rope_theta > 0.f;
    const int sl = lane & 7, rsub = lane >> 3;
    float inv_freq[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) inv_freq[u] = rope ? __shfl_sync(0xffffffff, rope_inv_emu(p.rope_theta, threadIdx.x & 31), 4 * sl + u) : 0.f;
    const int nrows = (split == 0 || lo + t1 * TILE > seq) ? NROWS : 64;
    constexpr int RPI = 4 * 4;
#pragma unroll 1
    for (int r0 = 0; r0 < nrows; r0 += RPI) {
      const int r = r0 + warp * 4 + rsub;
      if (warp == 4 || r0 + warp * 4 >= nrows) continue;
      const uint4 raw = *reinterpret_cast<const uint4*>(s_in + r * 64 + sl * 8);
      float x[8];
      {
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) { x[2 * u] = __uint_as_float(w[u] << 16); x[2 * u + 1] = __uint_as_float(w[u] & 0xffff0000u); }
      }
      int j, kind;
      if (r < 64) { j = r >> 3; kind = 0; }
      else if (r < 64 + L) { j = r - 64; kind = 1; }
      else { j = r - 64 - L; kind = 2; }
      float ss = 0.f;
#pragma unroll
      for (int u = 0; u < 8; ++u) ss += x[u] * x[u];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      ss += __shfl_xor_sync(0xffffffff, ss, 4);
      float mul;
      if (kind < 2) {
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int u = 0; u < 8; ++u) x[u] *= rs;
        if (rope) {
          const float pos = (float)(seq + j);
#pragma unroll
          for (int u = 0; u < 4; ++u) {
            const float2 cs2 = s_cs[j * 32 + 4 * sl + u];
            const float sn = cs2.y, cs = cs2.x;
            const float y0 = __fsub_rn(__fmul_rn(x[2 * u], cs), __fmul_rn(x[2 * u + 1], sn)), y1 = __fadd_rn(__fmul_rn(x[2 * u], sn), __fmul_rn(x[2 * u + 1], cs));
            x[2 * u] = y0; x[2 * u + 1] = y1;
          }
        }
        mul = kind == 0 ? 1.f : 1.f / kscale;
      } else {
        mul = 1.f / vscale;
      }
      uint2 q8;
      q8.x = (uint32_t)f2_to_e4m3x2(x[0] * mul, x[1] * mul) | ((uint32_t)f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
      q8.y = (uint32_t)f2_to_e4m3x2(x[4] * mul, x[5] * mul) | ((uint32_t)f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
      uint8_t* dst;
      if (kind == 0) dst = smem + C::OFF_QS + r * 64 + (((sl >> 1) ^ ((r >> 1) & 3)) << 4) + (sl & 1) * 8;
      else dst = (kind == 1 ? s_knew : s_vnew) + j * 64 + sl * 8;
      *reinterpret_cast<uint2*>(dst) = q8;
    }
  }
  fence_async();
  __syncthreads();
  if (split == 0) {
    for (int i = tid; i < L * 8; i += C::NT) {
      const int j = i >> 3, c = i & 7;
      const int64_t row = p.cache_loc[b * L + j];
      uint8_t* dst = (c < 4 ? p.k_cache : p.v_cache) + (size_t)row * cache_stride + kvh * 64 + (c & 3) * 16;
      const uint8_t* src = (c < 4 ? s_knew : s_vnew) + j * 64 + (c & 3) * 16;
      *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src);
    }
  }
  const float sc = p.sm_scale * p.qk_scale * kscale * 1.4426950408889634f;
  auto FULL = [](int tile) { return 1 + tile % STAGES; };
  auto EMPTY = [](int tile) { return 1 + STAGES + tile % STAGES; };
  constexpr int VHB = 1 + 2 * STAGES, EPI = 2 + 2 * STAGES;
  if (warp == 4) {
    for (int it = 0; it < nt; ++it) {
      const int tile = t0 + it;
      cp_wait<STAGES - 2>();
      const int tstart = lo + tile * TILE;
      uint8_t* sK = s_tiles + (tile % STAGES) * STAGE_BYTES;
      if (tstart + TILE > seq) {
        for (int i = lane; i < L * 8; i += 32) {
          const int j = i >> 3, c = i & 7, tok = seq + j - tstart;
          if (tok >= 0 && tok < TILE) {
            if (c < 4) *reinterpret_cast<uint4*>(sK + tok * 64 + ((c ^ ((tok >> 1) & 3)) << 4)) = *reinterpret_cast<const uint4*>(s_knew + j * 64 + c * 16);
            else *reinterpret_cast<uint4*>(sK + C::KB + (tok ^ ((tok >> 1) & 1)) * 64 + (c - 4) * 16) = *reinterpret_cast<const uint4*>(s_vnew + j * 64 + (c - 4) * 16);
          }
        }
        __syncwarp();
      }
      fence_async();
      bar_arrive(FULL(tile), 160);
      if (it >= 1) bar_sync(EMPTY(tile - 1), 160);
      data_issue(tile + STAGES - 1);
      idx_issue(tile + 2 * (STAGES - 1));
      cp_commit();
    }
    if (nt > 0) bar_sync(EMPTY(t0 + nt - 1), 160);
    cp_wait<0>();
    return;
  }
  const int wl = warp;
  float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
  float o[9][4];
#pragma unroll
  for (int x = 0; x < 9; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
  uint32_t dq0 = desc64_lo((uint32_t)__cvta_generic_to_shared(smem + C::OFF_QS));
  uint32_t dk0 = desc64_lo(s_base);
  const uint32_t vaddr = (uint32_t)__cvta_generic_to_shared(smem + C::OFF_VH);
  uint32_t dv0 = desc64_lo(vaddr);
  fence_async();
  bar_sync(VHB, 128);
  const int tdb = tid & 7, ttq = (tid >> 3) & 3, tG = tid >> 5;
  int vsrc = C::KB + (16 * tG + 2 * ttq + (ttq & 1)) * 64 + 8 * tdb;   // token 2ttq's physical row
  int vsrc2 = vsrc + ((ttq & 1) ? -64 : 64);                            // token 2ttq+1's
  const int kap = 32 * (tG >> 1) + 16 * (tG & 1) + 4 * ttq, kch = kap >> 4;
  int vdst = 8 * tdb * 64 + (kap & 15);
  uint8_t* vtp = smem + C::OFF_VH;
  uint32_t rsel0 = 0, rsel1 = 0;
#pragma unroll
  for (int k = 0; k < 4; ++k) { rsel0 |= (uint32_t)((tdb + k) & 7) << (4 * k); rsel1 |= (uint32_t)((tdb + 4 + k) & 7) << (4 * k); }
  uint32_t sta[8];
#pragma unroll
  for (int w = 0; w < 2; ++w)
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int i = (4 * w + r + tdb) & 7;
      sta[4 * w + r] = (uint32_t)__cvta_generic_to_shared(vtp + vdst + i * 64 + ((kch ^ ((i >> 1) & 3)) << 4));
    }
  const int it_m = (seq + 1 - lo) / TILE - t0;   // s51 vu: window 0: first iteration whose tile reaches the block's own tokens
  for (int it = 0; it < nt; ++it) {
    const int tile = t0 + it;
    const int tstart = lo + tile * TILE;
    const int stage = tile % STAGES;
    asm volatile("" : "+r"(vsrc), "+r"(vsrc2));
    asm volatile("" : "+r"(rsel0), "+r"(rsel1));
    asm volatile("" : "+r"(sta[0]), "+r"(sta[1]), "+r"(sta[2]), "+r"(sta[3]), "+r"(sta[4]), "+r"(sta[5]), "+r"(sta[6]), "+r"(sta[7]));
    asm volatile("" : "+r"(dq0), "+r"(dk0), "+r"(dv0));
    bar_sync(FULL(tile), 160);
    float sacc[32];
    const uint32_t dk = dk0 + (uint32_t)((stage * STAGE_BYTES) >> 4);
    wg_fence();
    wg_qk64_f(sacc, dq0, dk, 0);
    wg_qk64_f(sacc, dq0 + 2, dk + 2, 1);
    wg_commit();
    {
      const uint8_t* sK = s_tiles + stage * STAGE_BYTES + vsrc;
      const uint8_t* sK2 = s_tiles + stage * STAGE_BYTES + vsrc2;
      uint2 tv[4] = {*reinterpret_cast<const uint2*>(sK), *reinterpret_cast<const uint2*>(sK2),
                     *reinterpret_cast<const uint2*>(sK + 512), *reinterpret_cast<const uint2*>(sK2 + 512)};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t x = tv[j].x, y = tv[j].y;
        tv[j].x = prmt(x, y, rsel0);
        tv[j].y = prmt(x, y, rsel1);
      }
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        const uint32_t A = w ? tv[0].y : tv[0].x, B = w ? tv[1].y : tv[1].x, Cc = w ? tv[2].y : tv[2].x, D = w ? tv[3].y : tv[3].x;
        const uint32_t ab01 = prmt(A, B, 0x5140), ab23 = prmt(A, B, 0x7362);
        const uint32_t cd01 = prmt(Cc, D, 0x5140), cd23 = prmt(Cc, D, 0x7362);
        const uint32_t ow[4] = {prmt(ab01, cd01, 0x5410), prmt(ab01, cd01, 0x7632), prmt(ab23, cd23, 0x5410), prmt(ab23, cd23, 0x7632)};
#pragma unroll
        for (int r = 0; r < 4; ++r) asm volatile("st.shared.b32 [%0], %1;" :: "r"(sta[4 * w + r]), "r"(ow[r]) : "memory");
      }
    }
    wg_wait<0>();
    bar_arrive(EMPTY(tile), 160);
    const bool full = p.window == 0 ? it < it_m : tstart + TILE <= seq + 1 && tstart >= seq + L - p.window;
    if (!full) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int pos = tstart + nb * 8 + 2 * t + (c & 1);
          const int pq = seq + 2 * wl + (c >> 1);
          const bool ok = pos <= pq && (p.window == 0 || pos > pq - p.window);
          if (!ok) sacc[nb * 4 + c] = -INFINITY;
        }
    }
    uint32_t pa[2][4];
    sm_f32(sacc, m_r, o, sc, pa);
    fence_async();
    bar_sync(VHB, 128);
    wg_fence();
    wg_pv64x(&o[0][0], pa[0], dv0);
    wg_pv64x(&o[0][0], pa[1], dv0 + 2);
    wg_commit();
    wg_wait<0>();
  }
  quad_l(o);   // FA3: the row sums of the FP32 P, reduced over the quad
  l_r[0] = o[8][0]; l_r[1] = o[8][2];
  cp_wait<0>();
  bar_sync(EPI, 128);
  if (p.S > 1) {
    const int NKVP = Hkv / 2;
    const size_t ws_base = ((size_t)(b * NKVP + kvp) * p.S) * R;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int m = 16 * wl + g + 8 * h;
      const float lsum = l_r[h], M = m_r[h];
      const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
      const int j = m >> 3, r = j * 16 + hl * 8 + (m & 7);
      const size_t idx = ws_base + (size_t)split * R + r;
      float* dst = p.ws_o + idx * 64 + 2 * t;
#pragma unroll
      for (int nd = 0; nd < 8; ++nd) *reinterpret_cast<float2*>(dst + nd * 8) = make_float2(o[nd][2 * h] * inv, o[nd][2 * h + 1] * inv);
      if (t == 0) p.ws_lse[idx] = (lsum > 0.f && M != -INFINITY) ? M + log2f(lsum) : -INFINITY;
    }
    return;
  }
  float* e_o = reinterpret_cast<float*>(s_tiles);
  float* e_m = e_o + 64 * 64;
  float* e_l = e_m + 64;
  {
    const int r0 = 16 * wl + g, r1 = r0 + 8;
#pragma unroll
    for (int nd = 0; nd < 8; ++nd) {
      *reinterpret_cast<float2*>(e_o + r0 * 64 + nd * 8 + 2 * t) = make_float2(o[nd][0], o[nd][1]);
      *reinterpret_cast<float2*>(e_o + r1 * 64 + nd * 8 + 2 * t) = make_float2(o[nd][2], o[nd][3]);
    }
    if (t == 0) { e_m[r0] = m_r[0]; e_l[r0] = l_r[0]; e_m[r1] = m_r[1]; e_l[r1] = l_r[1]; }
  }
  bar_sync(EPI, 128);
  const int NKVP = Hkv / 2;
  const size_t ws_base = ((size_t)(b * NKVP + kvp) * p.S) * R;
#pragma unroll 1
  for (int m = warp; m < 64; m += 4) {
    const float M = e_m[m], lsum = e_l[m];
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    const float2 v = reinterpret_cast<const float2*>(e_o + m * 64)[lane];
    const float a0 = v.x * inv, a1 = v.y * inv;
    const int j = m >> 3, r = j * 16 + hl * 8 + (m & 7);
    if (p.S == 1) {
      const __nv_bfloat162 g2 = qkv_pair(p, (size_t)(b * L + j) * row_len + (Hq + 2 * Hkv) * 64 + (kvp * 16 + (r & 15)) * 64 + 2 * lane);
      finalize<L>(p, b, kvp, r, lane, a0, a1, vscale, g2);
    } else {
      const size_t idx = ws_base + (size_t)split * R + r;
      reinterpret_cast<float2*>(p.ws_o + idx * 64)[lane] = make_float2(a0, a1);
      if (lane == 0) p.ws_lse[idx] = (lsum > 0.f && M != -INFINITY) ? M + log2f(lsum) : -INFINITY;
    }
  }
}
template <typename Kern>
static void pdl_launch(Kern kern, dim3 grid, dim3 block, size_t smem, cudaStream_t st, Params& p) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = muse_pdl(0);
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, kern, p);
}
template <bool P1, bool VI = false>
void launch_vattn(Params& p, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(vattn_kernel<P1, VI>, cudaFuncAttributeMaxDynamicSharedMemorySize, V1C::SMEM);
    attr = true;
  }
  pdl_launch(vattn_kernel<P1, VI>, VI ? dim3(2 * p.S, 1, p.B) : dim3(p.S, p.Hkv, p.B), dim3(V1C::NT), V1C::SMEM, st, p);
}
#define VF_PFENCE 2
__device__ __forceinline__ void vf_mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void vf_mbar_wait0(uint32_t a) {
  asm volatile("{\n.reg .pred P;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0;\n@!P bra WAIT_%=;\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ uint32_t vf_mapa(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void vf_st_async_v4(uint32_t a, float x, float y, float z, float w, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "f"(x), "f"(y), "f"(z), "f"(w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void vf_st_async_f32(uint32_t a, float v, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" :: "r"(a), "r"(__float_as_uint(v)), "r"(mbar) : "memory");
}
__host__ __device__ __forceinline__ int vf_r0(int cs, int r) { return cs == 2 ? 32 * r : (r == 0 ? 0 : (r == 1 ? 24 : 48)); }
__host__ __device__ __forceinline__ int vf_rows(int cs, int r) { return cs == 2 ? 32 : (r == 2 ? 16 : 24); }
__device__ __forceinline__ int vf_owner(int cs, int m) { return cs == 2 ? (m >> 5) : (m < 24 ? 0 : (m < 48 ? 1 : 2)); }
template <int MAXJ, int CS, int WIN>
__global__ void __launch_bounds__(512, 1) vf_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  constexpr int L = 8, TILE = 64, KB = 4096, TB = 8192, R = 128, HQ = 16, HKV = 2, NWG = 3;
  constexpr int ROW = (2 * HQ + 2 * HKV) * 64;
  constexpr int NSLOT = NWG * MAXJ;
  constexpr int OFF_VT = NSLOT * TB;
  constexpr int OFF_QS = OFF_VT + NWG * 5120;
  constexpr int OFF_IN = OFF_QS + 4096;
  constexpr int OFF_GATE = OFF_IN + 80 * 128;
  constexpr int OFF_KNEW = OFF_GATE + (CS != 1 ? 8192 : 0);
  constexpr int OFF_VNEW = OFF_KNEW + 512;
  constexpr int OFF_CS = OFF_VNEW + 512;
  constexpr int OFF_PT = OFF_CS + 2048;             // page-table entries of the CTA's tiles (+ 16-byte alignment slack)
  constexpr int OFF_RX = OFF_PT + NSLOT * 256 + 64; // CS 2: the peer's partial of my rows [32 rows][4 t][16] + lse [32]
  constexpr int OFF_MB = OFF_RX + (CS >= 2 ? (CS - 1) * (32 * 64 * 4 + 32 * 4) : 0);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const int split = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, warp = tid >> 5, wl = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int seq = p.seq_lens[b];
  if (warp >= 12) {   // s57 vfpf: L2 prefetch of the page table's tail (the window usually sits there)
    const int nidx = min(p.max_pages, 16384);
    const char* pbase = reinterpret_cast<const char*>(p.page_table + (size_t)b * p.max_pages + (p.max_pages - nidx));
    const int nlines = (nidx * 4 + 127) / 128, nct = 2 * (int)gridDim.x;
    for (int l = (kvh * (int)gridDim.x + split) * 128 + (tid - 384); l < nlines; l += nct * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(pbase + (size_t)l * 128));
  }
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float rinvf = __ldg(p.rinv + (threadIdx.x & 31));   // s51 it: prepare()'s inv_freq table
  int ep_w = 0;
  if (CS == 4 && tid < 128) ep_w = ld_ep(p.counter + (b * 2 + kvh) * 4 + wl);
  const uint32_t mb0 = sbase + OFF_MB, mbx = mb0 + 8 * NSLOT;
  if (tid < 384) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = tid + 384 * u;
      if (i < 640) {
        const int r = i >> 3, c = i & 7;
        const int j = r < 64 ? r >> 3 : (r < 72 ? r - 64 : r - 72);
        const int col = r < 64 ? kvh * 8 + (r & 7) : (r < 72 ? HQ + kvh : HQ + HKV + kvh);
        qkv_stage16(p, sbase + OFF_IN + r * 128 + c * 16, (size_t)(b * L + j) * ROW + col * 64 + c * 8);
      }
    }
    if (CS != 1) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int i = tid + 384 * u;
        if (i < 512) {
          const int m = i >> 3, c = i & 7;
          qkv_stage16(p, sbase + OFF_GATE + m * 128 + c * 16, (size_t)(b * L + (m >> 3)) * ROW + (HQ + 2 * HKV) * 64 + (kvh * 8 + (m & 7)) * 64 + c * 8);
        }
      }
    }
    cp_commit();
  }
  if (tid == 0) {
#pragma unroll
    for (int k = 0; k < NSLOT; ++k) vf_mbar_init(mb0 + 8 * k, 128);
    if (CS >= 2) {
      vf_mbar_init(mbx, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbx), "r"((CS - 1) * vf_rows(CS, split) * (64 * 4 + 4)) : "memory");
    }
  }
  if (CS >= 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");   // "started" (waited on before DSMEM stores)
  __syncthreads();
  const int lo = WIN ? max(0, seq - WIN + 1) : 0, hi = seq + L;
  const int n_tiles = (hi - lo + TILE - 1) / TILE;
  const unsigned nS = CS >= 2 ? (unsigned)CS : (unsigned)p.S;   // host: grid x = p.S = CS for CS >= 2
  const int t0 = (int)((unsigned)(split * n_tiles) / nS);
  const int t1 = (int)((unsigned)((split + 1) * n_tiles) / nS);
  if (warp >= 12) {
    const int pw = warp - 12;
    const int ntc = t1 - t0, a0 = lo + t0 * TILE;
    const long long e0 = (long long)b * p.max_pages + a0;
    const long long ea = e0 & ~3ll, eend = (long long)p.B * p.max_pages;
    const int nch = (int)((e0 + ntc * TILE - ea + 3) >> 2);
    for (int c = pw * 32 + lane; c < nch; c += 128) {
      const long long e = ea + 4 * c;
      const int bytes = (int)min(16ll, max(0ll, (eend - e) * 4));
      cp_async16(sbase + OFF_PT + c * 16, p.page_table + (bytes > 0 ? e : 0), bytes);
    }
    cp_commit();
    cp_wait<0>();
    bar_sync(5, 128);
    const int* s_pt = reinterpret_cast<const int*>(smem + OFF_PT) + (int)(e0 - ea);
    const int pq = lane & 3, ptk = lane >> 2;
    const uint8_t* kb = p.k_cache + kvh * 64 + pq * 16;
    const uint8_t* vb = p.v_cache + kvh * 64 + pq * 16;
    bool knew_ok = false;
    const int vsm = lane >> 2, vsj = lane & 3, vT0 = 16 * pw + 2 * (vsm >> 1) + 8 * (vsm & 1);
    const uint32_t vrA = KB + (vT0 ^ ((vT0 >> 1) & 1)) * 64 + vsj * 16, vrB = KB + ((vT0 + 1) ^ (((vT0 + 1) >> 1) & 1)) * 64 + vsj * 16;
    const uint32_t vtw = KB + pw * 1024 + 128 * (lane >> 3) + 16 * (lane & 7);
    auto vt_fin = [&](const int kd) {   // s57 pvt: slot of tile kd landed (this thread's part): new tokens, V^T in place, fence, signal
      const int sd = (kd % NWG) * MAXJ + kd / NWG;
      const uint32_t skd = sbase + sd * TB;
      const int ad = a0 + kd * TILE;
      if (ad + TILE > seq) {   // the block's new tokens: from the consumers' normalized rows
        if (!knew_ok) { bar_sync(6, 512); knew_ok = true; }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int tok = 16 * pw + ptk + 8 * i, jn = ad + tok - seq;
          if (jn >= 0 && jn < L) {
            *reinterpret_cast<uint4*>(smem + (skd - sbase) + tok * 64 + ((pq ^ ((tok >> 1) & 3)) << 4)) = *reinterpret_cast<const uint4*>(smem + OFF_KNEW + jn * 64 + pq * 16);
            *reinterpret_cast<uint4*>(smem + (skd - sbase) + KB + (tok ^ ((tok >> 1) & 1)) * 64 + pq * 16) = *reinterpret_cast<const uint4*>(smem + OFF_VNEW + jn * 64 + pq * 16);
          }
        }
      }
      __syncwarp();
      const uint4 va = lds128(skd + vrA), vb = lds128(skd + vrB);
      __syncwarp();
      stsm4t(skd + vtw, prmt(va.x, vb.x, 0x5140), prmt(va.x, vb.x, 0x7362), prmt(va.y, vb.y, 0x5140), prmt(va.y, vb.y, 0x7362));
      stsm4t(skd + vtw + 512, prmt(va.z, vb.z, 0x5140), prmt(va.z, vb.z, 0x7362), prmt(va.w, vb.w, 0x5140), prmt(va.w, vb.w, 0x7362));
      fence_async();
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mb0 + 8 * sd) : "memory");
    };
    int wk = 0, jk = 0;
#pragma unroll 1
    for (int k = 0; k < ntc; ++k) {
      const int slot = wk * MAXJ + jk;
      const uint32_t sk = sbase + slot * TB;
      const int a = a0 + k * TILE;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tok = 16 * pw + ptk + 8 * i;
        const int row = s_pt[k * TILE + tok];
        const bool ok = a + tok < seq && (uint32_t)row < (uint32_t)p.kv_rows;
        const size_t off = ok ? (size_t)(uint32_t)row * (HKV * 64) : 0;
        cp_async16_l2(sk + tok * 64 + ((pq ^ ((tok >> 1) & 3)) << 4), kb + off, ok ? 16 : 0);
        cp_async16_l2(sk + KB + (tok ^ ((tok >> 1) & 1)) * 64 + pq * 16, vb + off, ok ? 16 : 0);
      }
      cp_commit();
      if (k >= VF_PFENCE) {   // tile k - D has landed (this thread's part): patch / V^T, proxy fence, then signal it
        cp_wait<VF_PFENCE>();
        vt_fin(k - VF_PFENCE);
      }
      if (++wk == NWG) { wk = 0; ++jk; }
    }
    cp_wait<0>();
    for (int kd = max(0, ntc - VF_PFENCE); kd < ntc; ++kd) vt_fin(kd);
    if (!knew_ok) bar_sync(6, 512);
    return;
  }
  float2* s_cs = reinterpret_cast<float2*>(smem + OFF_CS);
  if (WIN && tid < 256) {
    const int jj = tid >> 5, pi = tid & 31;
    const float inv_freq = rinvf;
    float sn, cs;
    rope_sincos((float)(seq + jj) * inv_freq, &sn, &cs);
    s_cs[tid] = make_float2(cs, sn);
  }
  cp_wait<0>();
  bar_sync(4, 384);
  const bool newrows = split == 0 || lo + t1 * TILE > seq;
  {
    const int sl = lane & 7;
#pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
      const int r = ps * 48 + warp * 4 + (lane >> 3);
      if (ps == 1 && (!newrows ? r >= 64 : r >= 80)) break;
      const uint4 raw = *reinterpret_cast<const uint4*>(smem + OFF_IN + r * 128 + sl * 16);
      float x[8];
      {
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) { x[2 * u] = __uint_as_float(w[u] << 16); x[2 * u + 1] = __uint_as_float(w[u] & 0xffff0000u); }
      }
      const int kind = r < 64 ? 0 : (r < 72 ? 1 : 2);
      const int j = r < 64 ? r >> 3 : (r < 72 ? r - 64 : r - 72);
      float ss = 0.f;
#pragma unroll
      for (int u = 0; u < 8; ++u) ss += x[u] * x[u];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      ss += __shfl_xor_sync(0xffffffff, ss, 4);
      float mul;
      if (kind < 2) {
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int u = 0; u < 8; ++u) x[u] *= rs;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (!WIN) break;
          const float2 cs2 = s_cs[j * 32 + 4 * sl + u];
          const float sn = cs2.y, cs = cs2.x;
          const float y0 = __fsub_rn(__fmul_rn(x[2 * u], cs), __fmul_rn(x[2 * u + 1], sn)), y1 = __fadd_rn(__fmul_rn(x[2 * u], sn), __fmul_rn(x[2 * u + 1], cs));
          x[2 * u] = y0; x[2 * u + 1] = y1;
        }
        mul = kind == 0 ? 1.f : 1.f / kscale;
      } else {
        mul = 1.f / vscale;
      }
      uint2 q8;
      q8.x = (uint32_t)f2_to_e4m3x2(x[0] * mul, x[1] * mul) | ((uint32_t)f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
      q8.y = (uint32_t)f2_to_e4m3x2(x[4] * mul, x[5] * mul) | ((uint32_t)f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
      uint8_t* dst;
      if (kind == 0) dst = smem + OFF_QS + r * 64 + (((sl >> 1) ^ ((r >> 1) & 3)) << 4) + (sl & 1) * 8;
      else dst = smem + (kind == 1 ? OFF_KNEW : OFF_VNEW) + j * 64 + sl * 8;
      *reinterpret_cast<uint2*>(dst) = q8;
    }
  }
  const int vtoff = OFF_VT + wg * 5120;
  fence_async();
  bar_sync(4, 384);
  bar_arrive(6, 512);   // s57 pvt: KNEW / VNEW ready for the producer
  if (CS >= 2 && wg == 2) {
#pragma unroll 4
    for (int i = wt; i < 64 * 32; i += 128) {
      uint32_t* gp = reinterpret_cast<uint32_t*>(smem + OFF_GATE) + i;
      const uint32_t gw = *gp;
      const float g0 = __uint_as_float(gw << 16), g1 = __uint_as_float(gw & 0xffff0000u);
      *gp = h2u(1.f / (1.f + __expf(-g0)), 1.f / (1.f + __expf(-g1)));
    }
  }
  if (split == 0 && tid < 64) {
    const int j = tid >> 3, c = tid & 7;
    const int64_t row = p.cache_loc[b * L + j];
    uint8_t* dst = (c < 4 ? p.k_cache : p.v_cache) + (size_t)row * (HKV * 64) + kvh * 64 + (c & 3) * 16;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(smem + (c < 4 ? OFF_KNEW : OFF_VNEW) + j * 64 + (c & 3) * 16);
  }
  const float sc = p.sm_scale * p.qk_scale * kscale * 1.4426950408889634f;
  float m_r[2] = {-INFINITY, -INFINITY};
  float o[9][4];
#pragma unroll
  for (int x = 0; x < 9; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
  const uint32_t dq0 = __shfl_sync(0xffffffff, desc64_lo(sbase + OFF_QS), 0);
  const uint32_t dv0 = __shfl_sync(0xffffffff, desc64_lo(sbase + vtoff), 0);
  const int smc = lane >> 2, smj = lane & 3;
  const int T0 = 16 * wl + 2 * (smc >> 1) + 8 * (smc & 1), T1 = T0 + 1;
  uint32_t vsA = KB + (T0 ^ ((T0 >> 1) & 1)) * 64 + smj * 16;
  uint32_t vsB = KB + (T1 ^ ((T1 >> 1) & 1)) * 64 + smj * 16;
  const int sr = lane & 7;
  uint32_t vtA = sbase + vtoff + 512 * (lane >> 3) + 64 * sr + ((wl ^ ((sr >> 1) & 3)) << 4);
  const int bid = 1 + wg;
  const int q4 = wt & 3, tk = wt >> 2;
  uint32_t slot_s = sbase + wg * MAXJ * TB;   // this warpgroup's j-th slot = slot_s + j * TB
  uint32_t mbj = mb0 + 8 * wg * MAXJ;
#pragma unroll 1
  for (int j = 0; j < MAXJ; ++j) {
    const int tile = t0 + wg + NWG * j;
    if (tile >= t1) break;
    const int tstart = lo + tile * TILE;
    uint8_t* sK = smem + (slot_s - sbase);
    vf_mbar_wait0(mbj);
    (void)sK;
    float sacc[32];
    const uint32_t dk = desc64_lo(slot_s);
    wg_fence();
    wg_qk64_f(sacc, dq0, dk, 0);
    wg_qk64_f(sacc, dq0 + 2, dk + 2, 1);
    wg_commit();
    wg_wait<0>();
    const bool full = tstart + TILE <= seq + 1 && (WIN == 0 || tstart >= seq + L - WIN);
    if (!full) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int pos = tstart + nb * 8 + 2 * t + (c & 1);
          const int pq = seq + 2 * wl + (c >> 1);
          const bool ok = pos <= pq && (WIN == 0 || pos > pq - WIN);
          if (!ok) sacc[nb * 4 + c] = -INFINITY;
        }
    }
    uint32_t pa[2][4];
    sm_f32(sacc, m_r, o, sc, pa);
    wg_fence();
    const uint32_t dvt = ((dk & 0xFFFFu) + (KB >> 4)) | (64u << 16);   // V^T of this slot: no swizzle, LBO 1024
    wg_pv64n(&o[0][0], pa[0], dvt);
    wg_pv64n(&o[0][0], pa[1], dvt + 128);
    wg_commit();
    wg_wait<0>();
    slot_s += TB; mbj += 8;
  }
  quad_l(o);   // FA3: the row sums of the FP32 P, reduced over the quad
  {
    float* mg = reinterpret_cast<float*>(smem + wg * MAXJ * TB);
    mg[wt * 39 + 0] = m_r[0]; mg[wt * 39 + 1] = m_r[1];
#pragma unroll
    for (int k = 0; k < 36; ++k) mg[wt * 39 + 2 + k] = o[k >> 2][k & 3];
  }
  bar_sync(4, 384);
  const int rr = tid >> 3, c = tid & 7;
  auto merge_row = [&](int m, float* a, float& lse) {
    const int swl = m >> 4, sg = m & 7, h = (m >> 3) & 1;
    const int wb = swl * 32 + sg * 4;
    float mw[3], lw[3], M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 3; ++w) {
      const float* mg = reinterpret_cast<const float*>(smem + w * MAXJ * TB);
      mw[w] = mg[wb * 39 + h]; lw[w] = mg[wb * 39 + 2 + 32 + 2 * h];
      M = fmaxf(M, mw[w]);
    }
    const float Ms = M == -INFINITY ? 0.f : M;
    float l = 0.f, f[3];
#pragma unroll
    for (int w = 0; w < 3; ++w) { f[w] = exp2f(mw[w] - Ms); l += f[w] * lw[w]; }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int w = 0; w < 3; ++w) f[w] *= inv;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int k = 2 + (4 * (c & 1) + (d >> 1)) * 4 + 2 * h + (d & 1), src = wb + (c >> 1);   // dim 8c + d = 16 t + 2 nd + e
      float x = 0.f;
#pragma unroll
      for (int w = 0; w < 3; ++w) x += f[w] * reinterpret_cast<const float*>(smem + w * MAXJ * TB)[src * 39 + k];
      a[d] = x;
    }
    lse = (l > 0.f && M != -INFINITY) ? M + log2f(l) : -INFINITY;
  };
  static_assert(CS >= 2, "vf: cluster combine");
  {
    const int r0 = vf_r0(CS, split), nown = vf_rows(CS, split), npeer = 64 - nown;
    float a[8], lse;
    int m = 0;
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {   // pass 0: the peers' rows (merge, push); pass 1: my rows (the same merge code, warm)
      const int pr = tid >> 3;
      const bool act = pass == 0 ? pr < npeer : tid < nown * 8;
      m = pass == 0 ? (pr < r0 ? pr : pr + nown) : r0 + rr;
      if (act) merge_row(m, a, lse);
      if (pass == 1) break;
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
      if (act) {
        const int own = vf_owner(CS, m);
        const int srci = split < own ? split : split - 1;
        const int lr = m - vf_r0(CS, own);
        const uint32_t rbar = vf_mapa(mbx, own);
        const uint32_t ra = vf_mapa(sbase + OFF_RX + ((srci * 32 + lr) * 64 + 8 * c) * 4, own);
        vf_st_async_v4(ra, a[0], a[1], a[2], a[3], rbar);
        vf_st_async_v4(ra + 16, a[4], a[5], a[6], a[7], rbar);
        if (c == 0) vf_st_async_f32(vf_mapa(sbase + OFF_RX + (CS - 1) * 32 * 64 * 4 + (srci * 32 + lr) * 4, own), lse, rbar);
      }
    }
    if (tid >= nown * 8) return;
    const int j = m >> 3, head = kvh * 8 + (m & 7);
    vf_mbar_wait0(mbx);
    const float* rx = reinterpret_cast<const float*>(smem + OFF_RX);
    float lp[CS > 1 ? CS - 1 : 1], M = lse;
#pragma unroll
    for (int q = 0; q < CS - 1; ++q) { lp[q] = rx[(CS - 1) * 32 * 64 + q * 32 + rr]; M = fmaxf(M, lp[q]); }
    const float Ms = M == -INFINITY ? 0.f : M;
    float w0 = exp2f(lse - Ms), wsum = w0, wq[CS > 1 ? CS - 1 : 1];
#pragma unroll
    for (int q = 0; q < CS - 1; ++q) { wq[q] = exp2f(lp[q] - Ms); wsum += wq[q]; }
    const float iw = wsum > 0.f ? vscale / wsum : 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) a[d] *= w0;
#pragma unroll
    for (int q = 0; q < CS - 1; ++q) {
      const float4 v0 = *reinterpret_cast<const float4*>(rx + (q * 32 + rr) * 64 + 8 * c), v1 = *reinterpret_cast<const float4*>(rx + (q * 32 + rr) * 64 + 8 * c + 4);
      a[0] += wq[q] * v0.x; a[1] += wq[q] * v0.y; a[2] += wq[q] * v0.z; a[3] += wq[q] * v0.w;
      a[4] += wq[q] * v1.x; a[5] += wq[q] * v1.y; a[6] += wq[q] * v1.z; a[7] += wq[q] * v1.w;
    }
    float ss = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) { a[d] *= iw; ss += a[d] * a[d]; }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint4 sg4 = *reinterpret_cast<const uint4*>(smem + OFF_GATE + m * 128 + c * 16);
    const uint32_t sw[4] = {sg4.x, sg4.y, sg4.z, sg4.w};
    uint32_t ow[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float2 sgm = __half22float2(*reinterpret_cast<const __half2*>(&sw[u]));
      const __nv_bfloat162 y = __floats2bfloat162_rn(a[2 * u] * rs * sgm.x, a[2 * u + 1] * rs * sgm.y);
      ow[u] = *reinterpret_cast<const uint32_t*>(&y);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)(b * L + j) * HQ * 64 + head * 64 + 8 * c) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
}
template <int MAXJ, int CS, int WIN = 2048>
void launch_vf_t(Params& p, cudaStream_t st) {
  constexpr int NSLOT = 3 * MAXJ;
  constexpr int SMEM = NSLOT * 8192 + 3 * 5120 + 4096 + 80 * 128 + (CS != 1 ? 8192 : 0) + 512 + 512 + 2048 + NSLOT * 256 + 64
                       + (CS >= 2 ? (CS - 1) * (32 * 64 * 4 + 32 * 4) : 0) + 8 * NSLOT + 8 + 1024;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(vf_kernel<MAXJ, CS, WIN>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (CS >= 2) cudaFuncSetAttribute(vf_kernel<MAXJ, CS, WIN>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.S, 2, p.B);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = muse_pdl(1);
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  if (CS < 2) at[0] = at[1];
  cfg.attrs = at;
  cfg.numAttrs = CS >= 2 ? 2 : 1;
  cudaLaunchKernelEx(&cfg, vf_kernel<MAXJ, CS, WIN>, p);
}
template <int MAXJ, int CS, int WIN>
__global__ void __launch_bounds__(512, 1) vfo_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  constexpr int L = 8, TILE = 64, KB = 4096, TB = 8192, R = 128, HQ = 16, HKV = 2, NWG = 3;
  constexpr int ROW = (2 * HQ + 2 * HKV) * 64;
  constexpr int NSLOT = NWG * MAXJ;
  constexpr int OFF_VT = NSLOT * TB;
  constexpr int OFF_QS = OFF_VT + NWG * 5120;
  constexpr int OFF_IN = OFF_QS + 4096;
  constexpr int OFF_GATE = OFF_IN + 80 * 128;
  constexpr int OFF_KNEW = OFF_GATE + (CS != 1 ? 8192 : 0);
  constexpr int OFF_VNEW = OFF_KNEW + 512;
  constexpr int OFF_CS = OFF_VNEW + 512;
  constexpr int OFF_PT = OFF_CS + 2048;             // page-table entries of the CTA's tiles (+ 16-byte alignment slack)
  constexpr int OFF_RX = OFF_PT + NSLOT * 256 + 64; // CS 2: the peer's partial of my rows [32 rows][4 t][16] + lse [32]
  constexpr int OFF_MB = OFF_RX + (CS >= 2 ? (CS - 1) * (32 * 64 * 4 + 32 * 4) : 0);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const int split = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, wg = tid >> 7, wt = tid & 127, warp = tid >> 5, wl = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int seq = p.seq_lens[b];
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float rinvf = __ldg(p.rinv + (threadIdx.x & 31));   // s51 it: prepare()'s inv_freq table
  int ep_w = 0;
  if (CS == 4 && tid < 128) ep_w = ld_ep(p.counter + (b * 2 + kvh) * 4 + wl);
  const uint32_t mb0 = sbase + OFF_MB, mbx = mb0 + 8 * NSLOT;
  if (tid < 384) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int i = tid + 384 * u;
      if (i < 640) {
        const int r = i >> 3, c = i & 7;
        const int j = r < 64 ? r >> 3 : (r < 72 ? r - 64 : r - 72);
        const int col = r < 64 ? kvh * 8 + (r & 7) : (r < 72 ? HQ + kvh : HQ + HKV + kvh);
        qkv_stage16(p, sbase + OFF_IN + r * 128 + c * 16, (size_t)(b * L + j) * ROW + col * 64 + c * 8);
      }
    }
    if (CS != 1) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int i = tid + 384 * u;
        if (i < 512) {
          const int m = i >> 3, c = i & 7;
          qkv_stage16(p, sbase + OFF_GATE + m * 128 + c * 16, (size_t)(b * L + (m >> 3)) * ROW + (HQ + 2 * HKV) * 64 + (kvh * 8 + (m & 7)) * 64 + c * 8);
        }
      }
    }
    cp_commit();
  }
  if (tid == 0) {
#pragma unroll
    for (int k = 0; k < NSLOT; ++k) vf_mbar_init(mb0 + 8 * k, 128);
    if (CS >= 2) {
      vf_mbar_init(mbx, 1);
      asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
      asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbx), "r"((CS - 1) * vf_rows(CS, split) * (64 * 4 + 4)) : "memory");
    }
  }
  if (CS >= 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");   // "started" (waited on before DSMEM stores)
  __syncthreads();
  const int lo = WIN ? max(0, seq - WIN + 1) : 0, hi = seq + L;
  const int n_tiles = (hi - lo + TILE - 1) / TILE;
  const unsigned nS = CS >= 2 ? (unsigned)CS : (unsigned)p.S;   // host: grid x = p.S = CS for CS >= 2
  const int t0 = (int)((unsigned)(split * n_tiles) / nS);
  const int t1 = (int)((unsigned)((split + 1) * n_tiles) / nS);
  if (warp >= 12) {
    const int pw = warp - 12;
    const int ntc = t1 - t0, a0 = lo + t0 * TILE;
    const long long e0 = (long long)b * p.max_pages + a0;
    const long long ea = e0 & ~3ll, eend = (long long)p.B * p.max_pages;
    const int nch = (int)((e0 + ntc * TILE - ea + 3) >> 2);
    for (int c = pw * 32 + lane; c < nch; c += 128) {
      const long long e = ea + 4 * c;
      const int bytes = (int)min(16ll, max(0ll, (eend - e) * 4));
      cp_async16(sbase + OFF_PT + c * 16, p.page_table + (bytes > 0 ? e : 0), bytes);
    }
    cp_commit();
    cp_wait<0>();
    bar_sync(5, 128);
    const int* s_pt = reinterpret_cast<const int*>(smem + OFF_PT) + (int)(e0 - ea);
    const int pq = lane & 3, ptk = lane >> 2;
    const uint8_t* kb = p.k_cache + kvh * 64 + pq * 16;
    const uint8_t* vb = p.v_cache + kvh * 64 + pq * 16;
    int wk = 0, jk = 0;
#pragma unroll 1
    for (int k = 0; k < ntc; ++k) {
      const int slot = wk * MAXJ + jk;
      const uint32_t sk = sbase + slot * TB;
      const int a = a0 + k * TILE;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tok = 16 * pw + ptk + 8 * i;
        const int row = s_pt[k * TILE + tok];
        const bool ok = a + tok < seq && (uint32_t)row < (uint32_t)p.kv_rows;
        const size_t off = ok ? (size_t)(uint32_t)row * (HKV * 64) : 0;
        cp_async16_l2(sk + tok * 64 + ((pq ^ ((tok >> 1) & 3)) << 4), kb + off, ok ? 16 : 0);
        cp_async16_l2(sk + KB + (tok ^ ((tok >> 1) & 1)) * 64 + pq * 16, vb + off, ok ? 16 : 0);
      }
      cp_commit();
      if (k >= VF_PFENCE) {   // tile k - D has landed (this thread's part): proxy fence, then signal it
        cp_wait<VF_PFENCE>();
        fence_async();
        const int kd = k - VF_PFENCE;
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mb0 + 8 * ((kd % NWG) * MAXJ + kd / NWG)) : "memory");
      }
      if (++wk == NWG) { wk = 0; ++jk; }
    }
    cp_wait<0>();
    fence_async();
    for (int kd = max(0, ntc - VF_PFENCE); kd < ntc; ++kd)
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mb0 + 8 * ((kd % NWG) * MAXJ + kd / NWG)) : "memory");
    return;
  }
  float2* s_cs = reinterpret_cast<float2*>(smem + OFF_CS);
  if (WIN && tid < 256) {
    const int jj = tid >> 5, pi = tid & 31;
    const float inv_freq = rinvf;
    float sn, cs;
    rope_sincos((float)(seq + jj) * inv_freq, &sn, &cs);
    s_cs[tid] = make_float2(cs, sn);
  }
  cp_wait<0>();
  bar_sync(4, 384);
  const bool newrows = split == 0 || lo + t1 * TILE > seq;
  {
    const int sl = lane & 7;
#pragma unroll
    for (int ps = 0; ps < 2; ++ps) {
      const int r = ps * 48 + warp * 4 + (lane >> 3);
      if (ps == 1 && (!newrows ? r >= 64 : r >= 80)) break;
      const uint4 raw = *reinterpret_cast<const uint4*>(smem + OFF_IN + r * 128 + sl * 16);
      float x[8];
      {
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int u = 0; u < 4; ++u) { x[2 * u] = __uint_as_float(w[u] << 16); x[2 * u + 1] = __uint_as_float(w[u] & 0xffff0000u); }
      }
      const int kind = r < 64 ? 0 : (r < 72 ? 1 : 2);
      const int j = r < 64 ? r >> 3 : (r < 72 ? r - 64 : r - 72);
      float ss = 0.f;
#pragma unroll
      for (int u = 0; u < 8; ++u) ss += x[u] * x[u];
      ss += __shfl_xor_sync(0xffffffff, ss, 1);
      ss += __shfl_xor_sync(0xffffffff, ss, 2);
      ss += __shfl_xor_sync(0xffffffff, ss, 4);
      float mul;
      if (kind < 2) {
        const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
        for (int u = 0; u < 8; ++u) x[u] *= rs;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          if (!WIN) break;
          const float2 cs2 = s_cs[j * 32 + 4 * sl + u];
          const float sn = cs2.y, cs = cs2.x;
          const float y0 = __fsub_rn(__fmul_rn(x[2 * u], cs), __fmul_rn(x[2 * u + 1], sn)), y1 = __fadd_rn(__fmul_rn(x[2 * u], sn), __fmul_rn(x[2 * u + 1], cs));
          x[2 * u] = y0; x[2 * u + 1] = y1;
        }
        mul = kind == 0 ? 1.f : 1.f / kscale;
      } else {
        mul = 1.f / vscale;
      }
      uint2 q8;
      q8.x = (uint32_t)f2_to_e4m3x2(x[0] * mul, x[1] * mul) | ((uint32_t)f2_to_e4m3x2(x[2] * mul, x[3] * mul) << 16);
      q8.y = (uint32_t)f2_to_e4m3x2(x[4] * mul, x[5] * mul) | ((uint32_t)f2_to_e4m3x2(x[6] * mul, x[7] * mul) << 16);
      uint8_t* dst;
      if (kind == 0) dst = smem + OFF_QS + r * 64 + (((sl >> 1) ^ ((r >> 1) & 3)) << 4) + (sl & 1) * 8;
      else dst = smem + (kind == 1 ? OFF_KNEW : OFF_VNEW) + j * 64 + sl * 8;
      *reinterpret_cast<uint2*>(dst) = q8;
    }
  }
  const int vtoff = OFF_VT + wg * 5120;
  fence_async();
  bar_sync(4, 384);
  if (CS >= 2 && wg == 2) {
#pragma unroll 4
    for (int i = wt; i < 64 * 32; i += 128) {
      uint32_t* gp = reinterpret_cast<uint32_t*>(smem + OFF_GATE) + i;
      const uint32_t gw = *gp;
      const float g0 = __uint_as_float(gw << 16), g1 = __uint_as_float(gw & 0xffff0000u);
      *gp = h2u(1.f / (1.f + __expf(-g0)), 1.f / (1.f + __expf(-g1)));
    }
  }
  if (split == 0 && tid < 64) {
    const int j = tid >> 3, c = tid & 7;
    const int64_t row = p.cache_loc[b * L + j];
    uint8_t* dst = (c < 4 ? p.k_cache : p.v_cache) + (size_t)row * (HKV * 64) + kvh * 64 + (c & 3) * 16;
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(smem + (c < 4 ? OFF_KNEW : OFF_VNEW) + j * 64 + (c & 3) * 16);
  }
  const float sc = p.sm_scale * p.qk_scale * kscale * 1.4426950408889634f;
  float m_r[2] = {-INFINITY, -INFINITY};
  float o[9][4];
#pragma unroll
  for (int x = 0; x < 9; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
  const uint32_t dq0 = __shfl_sync(0xffffffff, desc64_lo(sbase + OFF_QS), 0);
  const uint32_t dv0 = __shfl_sync(0xffffffff, desc64_lo(sbase + vtoff), 0);
  const int smc = lane >> 2, smj = lane & 3;
  const int T0 = 16 * wl + 2 * (smc >> 1) + 8 * (smc & 1), T1 = T0 + 1;
  uint32_t vsA = KB + (T0 ^ ((T0 >> 1) & 1)) * 64 + smj * 16;
  uint32_t vsB = KB + (T1 ^ ((T1 >> 1) & 1)) * 64 + smj * 16;
  const int sr = lane & 7;
  uint32_t vtA = sbase + vtoff + 512 * (lane >> 3) + 64 * sr + ((wl ^ ((sr >> 1) & 3)) << 4);
  const int bid = 1 + wg;
  const int q4 = wt & 3, tk = wt >> 2;
  uint32_t slot_s = sbase + wg * MAXJ * TB;   // this warpgroup's j-th slot = slot_s + j * TB
  uint32_t mbj = mb0 + 8 * wg * MAXJ;
#pragma unroll 1
  for (int j = 0; j < MAXJ; ++j) {
    const int tile = t0 + wg + NWG * j;
    if (tile >= t1) break;
    asm volatile("" : "+r"(vsA), "+r"(vsB), "+r"(vtA));
    const int tstart = lo + tile * TILE;
    uint8_t* sK = smem + (slot_s - sbase);
    vf_mbar_wait0(mbj);
    if (tstart + TILE > seq) {   // the block's new tokens: from the normalized rows
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int tok = tk + 32 * u, jn = tstart + tok - seq;
        if (jn >= 0 && jn < L) {
          *reinterpret_cast<uint4*>(sK + tok * 64 + ((q4 ^ ((tok >> 1) & 3)) << 4)) = *reinterpret_cast<const uint4*>(smem + OFF_KNEW + jn * 64 + q4 * 16);
          *reinterpret_cast<uint4*>(sK + KB + (tok ^ ((tok >> 1) & 1)) * 64 + q4 * 16) = *reinterpret_cast<const uint4*>(smem + OFF_VNEW + jn * 64 + q4 * 16);
        }
      }
      fence_async();
      bar_sync(bid, 128);
    } else {
    }
    float sacc[32];
    const uint32_t dk = desc64_lo(slot_s);
    wg_fence();
    wg_qk64_f(sacc, dq0, dk, 0);
    wg_qk64_f(sacc, dq0 + 2, dk + 2, 1);
    wg_commit();
    {
      const uint4 a = lds128(slot_s + vsA), b = lds128(slot_s + vsB);
      stsm4t(vtA, prmt(a.x, b.x, 0x5140), prmt(a.x, b.x, 0x7362), prmt(a.y, b.y, 0x5140), prmt(a.y, b.y, 0x7362));
      stsm4t(vtA + 2048, prmt(a.z, b.z, 0x5140), prmt(a.z, b.z, 0x7362), prmt(a.w, b.w, 0x5140), prmt(a.w, b.w, 0x7362));
    }
    wg_wait<0>();
    const bool full = tstart + TILE <= seq + 1 && (WIN == 0 || tstart >= seq + L - WIN);
    if (!full) {
#pragma unroll
      for (int nb = 0; nb < 8; ++nb)
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          const int pos = tstart + nb * 8 + 2 * t + (c & 1);
          const int pq = seq + 2 * wl + (c >> 1);
          const bool ok = pos <= pq && (WIN == 0 || pos > pq - WIN);
          if (!ok) sacc[nb * 4 + c] = -INFINITY;
        }
    }
    uint32_t pa[2][4];
    sm_f32(sacc, m_r, o, sc, pa);
    fence_async();
    bar_sync(bid, 128);
    wg_fence();
    wg_pv64x(&o[0][0], pa[0], dv0);
    wg_pv64x(&o[0][0], pa[1], dv0 + 2);
    wg_commit();
    wg_wait<0>();
    slot_s += TB; mbj += 8;
  }
  quad_l(o);   // FA3: the row sums of the FP32 P, reduced over the quad
  {
    float* mg = reinterpret_cast<float*>(smem + wg * MAXJ * TB);
    mg[wt * 39 + 0] = m_r[0]; mg[wt * 39 + 1] = m_r[1];
#pragma unroll
    for (int k = 0; k < 36; ++k) mg[wt * 39 + 2 + k] = o[k >> 2][k & 3];
  }
  bar_sync(4, 384);
  const int rr = tid >> 3, c = tid & 7;
  auto merge_row = [&](int m, float* a, float& lse) {
    const int swl = m >> 4, sg = m & 7, h = (m >> 3) & 1;
    const int wb = swl * 32 + sg * 4;
    float mw[3], lw[3], M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 3; ++w) {
      const float* mg = reinterpret_cast<const float*>(smem + w * MAXJ * TB);
      mw[w] = mg[wb * 39 + h]; lw[w] = mg[wb * 39 + 2 + 32 + 2 * h];
      M = fmaxf(M, mw[w]);
    }
    const float Ms = M == -INFINITY ? 0.f : M;
    float l = 0.f, f[3];
#pragma unroll
    for (int w = 0; w < 3; ++w) { f[w] = exp2f(mw[w] - Ms); l += f[w] * lw[w]; }
    const float inv = l > 0.f ? 1.f / l : 0.f;
#pragma unroll
    for (int w = 0; w < 3; ++w) f[w] *= inv;
#pragma unroll
    for (int d = 0; d < 8; ++d) {
      const int k = 2 + (4 * (c & 1) + (d >> 1)) * 4 + 2 * h + (d & 1), src = wb + (c >> 1);   // dim 8c + d = 16 t + 2 nd + e
      float x = 0.f;
#pragma unroll
      for (int w = 0; w < 3; ++w) x += f[w] * reinterpret_cast<const float*>(smem + w * MAXJ * TB)[src * 39 + k];
      a[d] = x;
    }
    lse = (l > 0.f && M != -INFINITY) ? M + log2f(l) : -INFINITY;
  };
  static_assert(CS >= 2, "vf: cluster combine");
  {
    const int r0 = vf_r0(CS, split), nown = vf_rows(CS, split), npeer = 64 - nown;
    {
      const int pr = tid >> 3;
      const bool act = pr < npeer;
      const int m = pr < r0 ? pr : pr + nown;
      float a[8], lse;
      if (act) merge_row(m, a, lse);
      asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
      if (act) {
        const int own = vf_owner(CS, m);
        const int srci = split < own ? split : split - 1;
        const int lr = m - vf_r0(CS, own);
        const uint32_t rbar = vf_mapa(mbx, own);
        const uint32_t ra = vf_mapa(sbase + OFF_RX + ((srci * 32 + lr) * 64 + 8 * c) * 4, own);
        vf_st_async_v4(ra, a[0], a[1], a[2], a[3], rbar);
        vf_st_async_v4(ra + 16, a[4], a[5], a[6], a[7], rbar);
        if (c == 0) vf_st_async_f32(vf_mapa(sbase + OFF_RX + (CS - 1) * 32 * 64 * 4 + (srci * 32 + lr) * 4, own), lse, rbar);
      }
    }
    if (tid >= nown * 8) return;
    const int m = r0 + rr, j = m >> 3, head = kvh * 8 + (m & 7);
    float a[8], lse;
    merge_row(m, a, lse);
    vf_mbar_wait0(mbx);
    const float* rx = reinterpret_cast<const float*>(smem + OFF_RX);
    float lp[CS > 1 ? CS - 1 : 1], M = lse;
#pragma unroll
    for (int q = 0; q < CS - 1; ++q) { lp[q] = rx[(CS - 1) * 32 * 64 + q * 32 + rr]; M = fmaxf(M, lp[q]); }
    const float Ms = M == -INFINITY ? 0.f : M;
    float w0 = exp2f(lse - Ms), wsum = w0, wq[CS > 1 ? CS - 1 : 1];
#pragma unroll
    for (int q = 0; q < CS - 1; ++q) { wq[q] = exp2f(lp[q] - Ms); wsum += wq[q]; }
    const float iw = wsum > 0.f ? vscale / wsum : 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) a[d] *= w0;
#pragma unroll
    for (int q = 0; q < CS - 1; ++q) {
      const float4 v0 = *reinterpret_cast<const float4*>(rx + (q * 32 + rr) * 64 + 8 * c), v1 = *reinterpret_cast<const float4*>(rx + (q * 32 + rr) * 64 + 8 * c + 4);
      a[0] += wq[q] * v0.x; a[1] += wq[q] * v0.y; a[2] += wq[q] * v0.z; a[3] += wq[q] * v0.w;
      a[4] += wq[q] * v1.x; a[5] += wq[q] * v1.y; a[6] += wq[q] * v1.z; a[7] += wq[q] * v1.w;
    }
    float ss = 0.f;
#pragma unroll
    for (int d = 0; d < 8; ++d) { a[d] *= iw; ss += a[d] * a[d]; }
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const uint4 sg4 = *reinterpret_cast<const uint4*>(smem + OFF_GATE + m * 128 + c * 16);
    const uint32_t sw[4] = {sg4.x, sg4.y, sg4.z, sg4.w};
    uint32_t ow[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const float2 sgm = __half22float2(*reinterpret_cast<const __half2*>(&sw[u]));
      const __nv_bfloat162 y = __floats2bfloat162_rn(a[2 * u] * rs * sgm.x, a[2 * u + 1] * rs * sgm.y);
      ow[u] = *reinterpret_cast<const uint32_t*>(&y);
    }
    *reinterpret_cast<uint4*>(p.out + (size_t)(b * L + j) * HQ * 64 + head * 64 + 8 * c) = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
}
template <int MAXJ, int CS, int WIN = 2048>
void launch_vfo_t(Params& p, cudaStream_t st) {
  constexpr int NSLOT = 3 * MAXJ;
  constexpr int SMEM = NSLOT * 8192 + 3 * 5120 + 4096 + 80 * 128 + (CS != 1 ? 8192 : 0) + 512 + 512 + 2048 + NSLOT * 256 + 64
                       + (CS >= 2 ? (CS - 1) * (32 * 64 * 4 + 32 * 4) : 0) + 8 * NSLOT + 8 + 1024;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(vfo_kernel<MAXJ, CS, WIN>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    if (CS >= 2) cudaFuncSetAttribute(vfo_kernel<MAXJ, CS, WIN>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.S, 2, p.B);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = muse_pdl(1);
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  if (CS < 2) at[0] = at[1];
  cfg.attrs = at;
  cfg.numAttrs = CS >= 2 ? 2 : 1;
  cudaLaunchKernelEx(&cfg, vfo_kernel<MAXJ, CS, WIN>, p);
}
void launch_vf(Params& p, cudaStream_t st) {
  if (p.dbg & (1 << 22)) {   // s64: s56 qa vf (no pvt / vfpf / mrg1)
    if (p.dbg & 2048) launch_vfo_t<6, 2>(p, st);
    else launch_vfo_t<4, 3>(p, st);
    return;
  }
  if (p.dbg & 2048) launch_vf_t<6, 2>(p, st);
  else launch_vf_t<4, 3>(p, st);
}
__device__ __forceinline__ int vd_vrow(int tok, int q) { return (tok ^ ((tok >> 1) & 1)) * 64 + ((q ^ (((tok >> 2) & 1) << 1)) << 4); }
__device__ __forceinline__ int vd_v8(int tok, int c8) { return (tok ^ ((tok >> 1) & 1)) * 64 + ((c8 ^ (((tok >> 2) & 1) << 2)) << 3); }
#define VD_PD 2
__device__ __forceinline__ int vd_own(int cs, int r) { return cs == 2 ? (r >> 2) : (r < 3 ? 0 : (r < 6 ? 1 : 2)); }
__device__ __forceinline__ int vd_r0(int cs, int o) { return cs == 2 ? 4 * o : 3 * o; }
__device__ __forceinline__ int vd_nr(int cs, int o) { return cs == 2 ? 4 : (o == 2 ? 2 : 3); }
template <int NT16, int CS>
__global__ void __launch_bounds__(512, 1) vd_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  constexpr int TILE = 64, KB = 4096, TB = 8192, HQ = 16, HKV = 2, WIN = 2048, NCW = 12;
  constexpr int ROW = (2 * HQ + 2 * HKV) * 64;
  constexpr int OFF_EO = NT16 * TB;
  constexpr int OFF_EM = OFF_EO + NCW * 8 * 64 * 4;
  constexpr int OFF_Q = OFF_EM + 2 * NCW * 8 * 4;
  constexpr int OFF_KN = OFF_Q + 512;
  constexpr int OFF_PT = OFF_KN + 128;
  constexpr int OFF_RX = OFF_PT + NT16 * 256 + 64;
  constexpr int OFF_MB = OFF_RX + (CS - 1) * (4 * 64 * 4 + 16);
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  const int split = blockIdx.x, kvh = blockIdx.y, b = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int seq = p.seq_lens[b];
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float rinvf = __ldg(p.rinv + (threadIdx.x & 31));   // s51 it: prepare()'s inv_freq table
  const uint32_t mb0 = sbase + OFF_MB, mbx = mb0 + 8 * NT16;
  const int qr = tid >> 4, d0 = (tid & 15) * 4;
  uint2 qraw = make_uint2(0, 0);
  if (tid < 128) qraw = qkv_ld4(p, (size_t)b * ROW + (kvh * 8 + qr) * 64 + d0);
  __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f), kn2 = g2, vn2 = g2;
  if (warp < 8) g2 = qkv_pair(p, (size_t)b * ROW + (HQ + 2 * HKV) * 64 + (kvh * 8 + warp) * 64 + 2 * lane);
  if (warp == 8) {
    kn2 = qkv_pair(p, (size_t)b * ROW + (HQ + kvh) * 64 + 2 * lane);
    vn2 = qkv_pair(p, (size_t)b * ROW + (HQ + HKV + kvh) * 64 + 2 * lane);
  }
  if (tid == 0) {
#pragma unroll
    for (int k = 0; k < NT16; ++k) vf_mbar_init(mb0 + 8 * k, 128);
    vf_mbar_init(mbx, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(mbx), "r"((CS - 1) * vd_nr(CS, blockIdx.x) * (64 * 4 + 4)) : "memory");
  }
  asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
  __syncthreads();
  const int lo = max(0, seq - WIN + 1), hi = seq + 1;
  const int n_tiles = (hi - lo + TILE - 1) / TILE;
  const int t0 = (int)((unsigned)(split * n_tiles) / (unsigned)CS), t1 = (int)((unsigned)((split + 1) * n_tiles) / (unsigned)CS);
  const int ntc = t1 - t0, a0 = lo + t0 * TILE;
  if (warp >= 12) {
    const int pw = warp - 12;
    const long long e0 = (long long)b * p.max_pages + a0;
    const long long ea = e0 & ~3ll, eend = (long long)p.B * p.max_pages;
    const int nch = (int)((e0 + ntc * TILE - ea + 3) >> 2);
    for (int c = pw * 32 + lane; c < nch; c += 128) {
      const long long e = ea + 4 * c;
      const int bytes = (int)min(16ll, max(0ll, (eend - e) * 4));
      cp_async16(sbase + OFF_PT + c * 16, p.page_table + (bytes > 0 ? e : 0), bytes);
    }
    cp_commit();
    cp_wait<0>();
    bar_sync(5, 128);
    const int* s_pt = reinterpret_cast<const int*>(smem + OFF_PT) + (int)(e0 - ea);
    const int pq = lane & 3, ptk = lane >> 2;
    const uint8_t* kb = p.k_cache + kvh * 64 + pq * 16;
    const uint8_t* vb = p.v_cache + kvh * 64 + pq * 16;
#pragma unroll 1
    for (int k = 0; k < ntc; ++k) {
      const uint32_t sk = sbase + k * TB;
      const int a = a0 + k * TILE;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tok = 16 * pw + ptk + 8 * i;
        const int row = s_pt[k * TILE + tok];
        const bool ok = a + tok < seq && (uint32_t)row < (uint32_t)p.kv_rows;
        const size_t off = ok ? (size_t)(uint32_t)row * (HKV * 64) : 0;
        cp_async16_l2(sk + tok * 64 + pq * 16, kb + off, ok ? 16 : 0);
        cp_async16_l2(sk + KB + vd_vrow(tok, pq), vb + off, ok ? 16 : 0);
      }
      cp_commit();
      if (k >= VD_PD) {
        cp_wait<VD_PD>();
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mb0 + 8 * (k - VD_PD)) : "memory");
      }
    }
    cp_wait<0>();
    for (int kd = max(0, ntc - VD_PD); kd < ntc; ++kd)
      asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(mb0 + 8 * kd) : "memory");
    return;
  }
  if (tid < 128) {
    float x[4] = {__uint_as_float(qraw.x << 16), __uint_as_float(qraw.x & 0xffff0000u),
                  __uint_as_float(qraw.y << 16), __uint_as_float(qraw.y & 0xffff0000u)};
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    ss += __shfl_xor_sync(0xffffffff, ss, 8);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int u = 0; u < 4; ++u) x[u] *= rs;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int pr = (d0 >> 1) + u;
      float rsn, rcs;
      rope_sincos((float)seq * rinvf, &rsn, &rcs);   // pair = lane (one position per warp)
      const float sn = __shfl_sync(0xffffffff, rsn, pr), cs = __shfl_sync(0xffffffff, rcs, pr);
      const float y0 = __fsub_rn(__fmul_rn(x[2 * u], cs), __fmul_rn(x[2 * u + 1], sn)), y1 = __fadd_rn(__fmul_rn(x[2 * u], sn), __fmul_rn(x[2 * u + 1], cs));
      x[2 * u] = y0; x[2 * u + 1] = y1;
    }
    *reinterpret_cast<uint32_t*>(smem + OFF_Q + qr * 64 + d0) = (uint32_t)f2_to_e4m3x2(x[0], x[1]) | ((uint32_t)f2_to_e4m3x2(x[2], x[3]) << 16);
  } else if (warp == 8) {
    float k0 = __bfloat162float(kn2.x), k1 = __bfloat162float(kn2.y);
    const float rs = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + 1e-5f);
    k0 *= rs; k1 *= rs;
    const float inv_freq = rinvf;
    float sn, cs;
    rope_sincos((float)seq * inv_freq, &sn, &cs);
    const float y0 = __fsub_rn(__fmul_rn(k0, cs), __fmul_rn(k1, sn)), y1 = __fadd_rn(__fmul_rn(k0, sn), __fmul_rn(k1, cs));
    const uint16_t k8 = f2_to_e4m3x2(y0 / kscale, y1 / kscale);
    const uint16_t v8 = f2_to_e4m3x2(__bfloat162float(vn2.x) / vscale, __bfloat162float(vn2.y) / vscale);
    *reinterpret_cast<uint16_t*>(smem + OFF_KN + 2 * lane) = k8;
    *reinterpret_cast<uint16_t*>(smem + OFF_KN + 64 + 2 * lane) = v8;
    if (split == 0) {
      const long long crow = p.cache_loc[b];
      *reinterpret_cast<uint16_t*>(p.k_cache + (size_t)crow * (HKV * 64) + kvh * 64 + 2 * lane) = k8;
      *reinterpret_cast<uint16_t*>(p.v_cache + (size_t)crow * (HKV * 64) + kvh * 64 + 2 * lane) = v8;
    }
  }
  bar_sync(4, 384);
  uint32_t qf[4][2];
  {
    const uint4 q = *reinterpret_cast<const uint4*>(smem + OFF_Q + g * 64 + t * 16);
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) { qf[kk][0] = e4m3x2l_to_h2(w[kk]); qf[kk][1] = e4m3x2h_to_h2(w[kk]); }
  }
  const float sc = p.sm_scale * p.qk_scale * kscale * 1.4426950408889634f;
  float m_r[2] = {-INFINITY, -INFINITY}, l_r[2] = {0.f, 0.f};
  float o[4][4];
#pragma unroll
  for (int x = 0; x < 4; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
#pragma unroll 1
  for (int c = warp; c < 2 * ntc; c += NCW) {
    const int k = c >> 1, tb = (c & 1) * 32;
    uint8_t* s_k = smem + k * TB;
    uint8_t* s_v = s_k + KB;
    const int cbase = a0 + k * TILE + tb;   // position of the chunk's first token
    vf_mbar_wait0(mb0 + 8 * k);
    if (seq >= cbase && seq < cbase + 32) {
      const int tok = tb + seq - cbase;
      if (lane < 4) *reinterpret_cast<uint4*>(s_k + tok * 64 + lane * 16) = *reinterpret_cast<const uint4*>(smem + OFF_KN + lane * 16);
      else if (lane < 8) *reinterpret_cast<uint4*>(s_v + vd_vrow(tok, lane - 4)) = *reinterpret_cast<const uint4*>(smem + OFF_KN + 64 + (lane - 4) * 16);
      __syncwarp();
    }
    float s[2][4];
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const uint8_t* kp = s_k + (tb + gi * 16 + g) * 64 + t * 16;
      const uint4 ka = *reinterpret_cast<const uint4*>(kp);
      const uint4 kb2 = *reinterpret_cast<const uint4*>(kp + 8 * 64);
      const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb2.x, kb2.y, kb2.z, kb2.w};
      float* cc = s[gi];
      cc[0] = cc[1] = cc[2] = cc[3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        mma_f16(cc, e4m3x2l_to_h2(wa[kk]), e4m3x2l_to_h2(wb[kk]), e4m3x2h_to_h2(wa[kk]), e4m3x2h_to_h2(wb[kk]), qf[kk][0], qf[kk][1]);
      if (cbase < lo + 0 || cbase + 32 > hi) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int pos = cbase + gi * 16 + g + (e >> 1) * 8;
          if (pos < lo || pos > seq) cc[e] = -INFINITY;
        }
      }
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float mx = fmaxf(fmaxf(s[0][e], s[0][e + 2]), fmaxf(s[1][e], s[1][e + 2]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
      mx *= sc;
      const float mn = fmaxf(m_r[e], mx);
      const float msub = mn == -INFINITY ? 0.f : mn;
      const float alpha = exp2f(m_r[e] - msub);
      m_r[e] = mn;
      l_r[e] *= alpha;
#pragma unroll
      for (int x = 0; x < 4; ++x) { o[x][e] *= alpha; o[x][e + 2] *= alpha; }
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        const float p0 = exp2f(fmaf(s[gi][e], sc, -msub)), p1 = exp2f(fmaf(s[gi][e + 2], sc, -msub));
        s[gi][e] = p0; s[gi][e + 2] = p1;
        l_r[e] += p0 + p1;
      }
    }
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const int tq = tb + gi * 16;
      const uint32_t b0 = movtrans(pack_h2(s[gi][0], s[gi][1]));
      const uint32_t b1 = movtrans(pack_h2(s[gi][2], s[gi][3]));
      const uint2 va = *reinterpret_cast<const uint2*>(s_v + vd_v8(tq + 2 * t, g));
      const uint2 vb = *reinterpret_cast<const uint2*>(s_v + vd_v8(tq + 2 * t + 1, g));
      const uint2 vc = *reinterpret_cast<const uint2*>(s_v + vd_v8(tq + 2 * t + 8, g));
      const uint2 vd = *reinterpret_cast<const uint2*>(s_v + vd_v8(tq + 2 * t + 9, g));
      uint32_t vlo[8], vhi[8];
      v_frags_h(va, vb, vc, vd, vlo, vhi);
#pragma unroll
      for (int dmt = 0; dmt < 4; ++dmt) mma_f16(o[dmt], vlo[2 * dmt], vlo[2 * dmt + 1], vhi[2 * dmt], vhi[2 * dmt + 1], b0, b1);
    }
  }
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    l_r[e] += __shfl_xor_sync(0xffffffff, l_r[e], 4);
    l_r[e] += __shfl_xor_sync(0xffffffff, l_r[e], 8);
    l_r[e] += __shfl_xor_sync(0xffffffff, l_r[e], 16);
  }
  float* e_o = reinterpret_cast<float*>(smem + OFF_EO);
  float* e_m = reinterpret_cast<float*>(smem + OFF_EM);
  float* e_l = e_m + NCW * 8;
  {
    const int fq = (t & 1) | ((t & 2) << 1);
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float* row = e_o + (warp * 8 + 2 * t + e) * 64;
      *reinterpret_cast<float4*>(row + ((2 * g) ^ fq) * 4) = make_float4(o[0][e], o[0][e + 2], o[1][e], o[1][e + 2]);
      *reinterpret_cast<float4*>(row + ((2 * g + 1) ^ fq) * 4) = make_float4(o[2][e], o[2][e + 2], o[3][e], o[3][e + 2]);
    }
    if (g == 0) {
      e_m[warp * 8 + 2 * t] = m_r[0]; e_m[warp * 8 + 2 * t + 1] = m_r[1];
      e_l[warp * 8 + 2 * t] = l_r[0]; e_l[warp * 8 + 2 * t + 1] = l_r[1];
    }
  }
  bar_sync(4, 384);
  if (warp >= 8) return;
  const int r = warp;
  float fa0, fa1, lse;
  {
    const float mw = lane < NCW ? e_m[lane * 8 + r] : -INFINITY;
    float M = mw;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
    const float Ms = M == -INFINITY ? 0.f : M;
    const float wgt = lane < NCW ? exp2f(mw - Ms) : 0.f;
    const float Lw = warp_sum(lane < NCW ? wgt * e_l[lane * 8 + r] : 0.f);
    const int fr = ((r >> 1) & 1) | (r & 4);
    const int off = ((lane >> 1) ^ fr) * 4 + 2 * (lane & 1);
    float x0 = 0.f, x1 = 0.f;
#pragma unroll
    for (int w = 0; w < NCW; ++w) {
      const float ww = __shfl_sync(0xffffffff, wgt, w);
      const float2 v = *reinterpret_cast<const float2*>(e_o + (w * 8 + r) * 64 + off);
      x0 = fmaf(ww, v.x, x0); x1 = fmaf(ww, v.y, x1);
    }
    const float inv = Lw > 0.f ? 1.f / Lw : 0.f;
    fa0 = x0 * inv; fa1 = x1 * inv;
    lse = Lw > 0.f ? Ms + log2f(Lw) : -INFINITY;
  }
  const int own = vd_own(CS, r), lr = r - vd_r0(CS, own);
  if (own != split) {   // push this row's partial to the owner rank
    asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory");
    const int srci = split < own ? split : split - 1;
    const uint32_t rbar = vf_mapa(mbx, own);
    const uint32_t ra = vf_mapa(sbase + OFF_RX + ((srci * 4 + lr) * 64 + 2 * lane) * 4, own);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];\n" :: "r"(ra), "f"(fa0), "f"(fa1), "r"(rbar) : "memory");
    if (lane == 0) vf_st_async_f32(vf_mapa(sbase + OFF_RX + (CS - 1) * 4 * 64 * 4 + (srci * 4 + lr) * 4, own), lse, rbar);
    return;
  }
  vf_mbar_wait0(mbx);
  {
    const float* rx = reinterpret_cast<const float*>(smem + OFF_RX);
    float M = lse, lp[CS - 1];
#pragma unroll
    for (int q = 0; q < CS - 1; ++q) { lp[q] = rx[(CS - 1) * 4 * 64 + q * 4 + lr]; M = fmaxf(M, lp[q]); }
    const float Ms = M == -INFINITY ? 0.f : M;
    const float w0 = exp2f(lse - Ms);
    float ws = w0, x0 = fa0 * w0, x1 = fa1 * w0;
#pragma unroll
    for (int q = 0; q < CS - 1; ++q) {
      const float wq = exp2f(lp[q] - Ms);
      const float2 v = *reinterpret_cast<const float2*>(rx + (q * 4 + lr) * 64 + 2 * lane);
      x0 += wq * v.x; x1 += wq * v.y; ws += wq;
    }
    const float iw = ws > 0.f ? 1.f / ws : 0.f;
    finalize<1>(p, b, kvh >> 1, (kvh & 1) * 8 + r, lane, x0 * iw, x1 * iw, vscale, g2);
  }
}
template <int NT16, int CS>
void launch_vd_t(Params& p, cudaStream_t st) {
  constexpr int SMEM = NT16 * 8192 + 12 * 8 * 64 * 4 + 2 * 12 * 8 * 4 + 512 + 128 + NT16 * 256 + 64 + (CS - 1) * (4 * 64 * 4 + 16) + 8 * NT16 + 8 + 1024;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(vd_kernel<NT16, CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(vd_kernel<NT16, CS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CS, 2, p.B);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = muse_pdl(2);
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, vd_kernel<NT16, CS>, p);
}
void launch_vd(Params& p, cudaStream_t st) { launch_vd_t<16, 2>(p, st); }
template <int CS> void launch_swd(Params& p, cudaStream_t st);
template <int L>
void launch(Params& p, int nkvp, cudaStream_t st) {
  if (L == 1 && (p.dbg & 65536)) { if (p.dbg & 131072) launch_swd<16>(p, st); else launch_swd<8>(p, st); return; }
  if (L == 1 && (p.dbg & 8192)) { launch_vd(p, st); return; }
  using C = Cfg<L>;
  const size_t smem = C::SMEM;
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(attn_kernel<L, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    if constexpr (L == 1) cudaFuncSetAttribute(attn_kernel<L, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    attr = true;
  }
  dim3 grid(p.S, nkvp, p.B);
  if (L == 8 && (p.dbg & 128)) { launch_vf(p, st); return; }
  else if (L == 8 && (p.dbg & 32)) {
    if (p.page_size == 1) { if ((p.dbg & (1 << 23)) && p.Hkv == 2) launch_vattn<true, true>(p, st); else launch_vattn<true>(p, st); } else launch_vattn<false>(p, st);
  } else if (p.page_size == 1) {
    int v = 0;
    if (L == 1) {
      if (!p.window && p.mode == 7 && p.B > 1 && p.S == 16) v = 2;
      else if (!p.window && p.mode == 7 && p.B > 1 && p.S == 8) v = 4;
      else if (!p.window && p.mode == 2 && p.B == 1 && p.S == 132) v = 3;
    }
    if constexpr (L == 1) {
      static bool attrv = false;
      if (!attrv) {
        cudaFuncSetAttribute(attn_kernel<L, true, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncSetAttribute(attn_kernel<L, true, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        cudaFuncSetAttribute(attn_kernel<L, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        attrv = true;
      }
      if (v == 2) pdl_launch(attn_kernel<L, true, 2>, grid, dim3(C::NT), smem, st, p);
      else if (v == 3) pdl_launch(attn_kernel<L, true, 3>, grid, dim3(C::NT), smem, st, p);
      else if (v == 4) pdl_launch(attn_kernel<L, true, 4>, grid, dim3(C::NT), smem, st, p);
      else pdl_launch(attn_kernel<L, true>, grid, dim3(C::NT), smem, st, p);
    } else pdl_launch(attn_kernel<L, true>, grid, dim3(C::NT), smem, st, p);
  }
  else if constexpr (L == 1) pdl_launch(attn_kernel<L, false>, grid, dim3(C::NT), smem, st, p);   // L == 8, page > 1: vattn
  if (p.mode == 2 || p.mode == 3) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = p.mode == 2 ? dim3(C::R, nkvp, p.B) : dim3(C::R / 16, nkvp, p.B);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = muse_pdl(3);
    cfg.attrs = at;
    cfg.numAttrs = 1;
    if (p.mode == 2) {
      const int np = (p.S + 15) / 16;
      if constexpr (L == 1) {
        if (np <= 1) { cudaLaunchKernelEx(&cfg, combine2_kernel<L, 1>, p); return; }
        if (np <= 2) { cudaLaunchKernelEx(&cfg, combine2_kernel<L, 2>, p); return; }
      }
      if (np <= 4) cudaLaunchKernelEx(&cfg, combine2_kernel<L, 4>, p);
      else cudaLaunchKernelEx(&cfg, combine2_kernel<L, 9>, p);   // S <= 132 splits
    }
    else if (L == 1 || p.S <= 8) cudaLaunchKernelEx(&cfg, combine_rows_kernel<L, 1>, p);
    else if constexpr (L == 8) {
      if (p.S <= 16) cudaLaunchKernelEx(&cfg, combine_rows_kernel<L, 2>, p);
      else cudaLaunchKernelEx(&cfg, combine_rows_kernel<L, 4>, p);
    }
  }
}
__device__ __forceinline__ uint32_t mapa_u32(uint32_t a, uint32_t rank) {
  uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void st_async_v4(uint32_t a, float4 v, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];\n"
               :: "r"(a), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(mbar) : "memory");
}
__device__ __forceinline__ void st_async_f32(uint32_t a, float v, uint32_t mbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];\n" :: "r"(a), "r"(__float_as_uint(v)), "r"(mbar) : "memory");
}
__device__ __forceinline__ void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(a), "r"(n) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t a, int bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(a), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait0(uint32_t a) {
  asm volatile("{\n.reg .pred P;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 P, [%0], 0;\n@!P bra WAIT_%=;\n}\n" :: "r"(a) : "memory");
}
__device__ __forceinline__ void fence_mbar_init() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void cluster_wait() { asm volatile("barrier.cluster.wait.aligned;\n" ::: "memory"); }
__device__ __forceinline__ int sw_vrow(int tok, int q) { return (tok ^ ((tok >> 1) & 1)) * 64 + ((q ^ (((tok >> 2) & 1) << 1)) << 4); }
__device__ __forceinline__ int sw_v8(int tok, int c8) { return (tok ^ ((tok >> 1) & 1)) * 64 + ((c8 ^ (((tok >> 2) & 1) << 2)) << 3); }
__device__ __forceinline__ const uint8_t* pin_ptr(const uint8_t* v) { asm volatile("mov.b64 %0, %0;" : "+l"(v)); return v; }
__device__ __forceinline__ void own16s(const float* lse16, const float* part16, int lane, float& a0, float& a1) { own16(lse16, part16, lane, a0, a1); }
// ======================= decode sliding, batched, both KV heads per CTA, full 128-byte rows (swd) =======================
// page 1, Hq 16 / Hkv 2, window 2048, q_len 1, RoPE (host-checked). grid (CS, 1, B), cluster (CS, 1, 1), 128 threads:
// CTA c of request b handles NTOK = 2048 / CS tokens of the window for BOTH KV heads, so every K / V row is gathered as
// one whole 128-byte line (half-row gathers by two head CTAs run ~25 % slower). The tile math is attn_kernel<1>'s
// decode step (128-token tiles, both heads): S^T = K Q^T on FP8 wgmma m64n8k32 (K rows 128B-swizzled, Q^T the 8-row B
// tile), online softmax, O^T = V^T P^T on f16 mma.sync. The 4 warps merge in smem; thread (row, dims) pushes the
// normalized row + lse to the row's owner (query head qh -> rank qh / RO, RO = 16 / CS rows per CTA), which merges the
// CS partials and finalizes (RMSNorm x sigmoid(gate)). No workspace, no second kernel.
__device__ __forceinline__ void cp_wait_dyn(int n) {   // n: compile-time after unrolling
  switch (n) { case 0: cp_wait<0>(); break; case 1: cp_wait<1>(); break; case 2: cp_wait<2>(); break; default: cp_wait<3>(); break; }
}
template <int CS>
__global__ void __cluster_dims__(CS, 1, 1) __launch_bounds__(128) swd_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  constexpr int HQ = 16, HKV = 2, NTOK = 2048 / CS, NBLK = NTOK / 64, RO = HQ / CS;
  constexpr int ROWLEN = (2 * HQ + 2 * HKV) * 64;
  constexpr int OFF_V = NTOK * 128, OFF_QB = 2 * NTOK * 128, OFF_PART = OFF_QB + 1024, OFF_LSE = OFF_PART + RO * CS * 64 * 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023)) & 1023);
  const uint32_t sbase = (uint32_t)__cvta_generic_to_shared(smem);
  __shared__ __align__(8) uint64_t s_mbar;
  float* s_part = reinterpret_cast<float*>(smem + OFF_PART);
  float* s_lse = reinterpret_cast<float*>(smem + OFF_LSE);
  const int c = blockIdx.x, b = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int seq = p.seq_lens[b];
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float rinvf = __ldg(p.rinv + lane);   // s51 it: prepare()'s inv_freq table
  // q rows: row qr = tid >> 3 (query head), dims d0 .. d0 + 7
  const int qr = tid >> 3, d0 = (tid & 7) * 8;
  const uint4 qraw = qkv_ld8(p, (size_t)b * ROWLEN + qr * 64 + d0);   // (FP32 qkv at T <= 32: staged as BF16)
  uint2 g2r;   // owner warps (warp r < RO): gate logits of query head c * RO + r (left undefined elsewhere)
  if (warp < RO) g2r = qkv_raw(p, (size_t)b * ROWLEN + (HQ + 2 * HKV) * 64 + (c * RO + warp) * 64 + 2 * lane);
  const bool last = c == CS - 1;
  __nv_bfloat162 kn2, vn2;
  long long crow;
  if (last && warp < 2) {   // the new token: warp hh does KV head hh
    kn2 = qkv_pair(p, (size_t)b * ROWLEN + (HQ + warp) * 64 + 2 * lane);
    vn2 = qkv_pair(p, (size_t)b * ROWLEN + (HQ + HKV + warp) * 64 + 2 * lane);
    crow = __ldg(p.cache_loc + b);
  }
  {   // L2 prefetch of the page table's tail (a hint: any length stays correct)
    const int nidx = min(p.max_pages, PT_PF);
    const char* pbase = reinterpret_cast<const char*>(p.page_table + (size_t)b * p.max_pages + (p.max_pages - nidx));
    const int nlines = (nidx * 4 + 127) / 128;
    for (int l = c * 128 + tid; l < nlines; l += CS * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(pbase + (size_t)l * 128));
  }
  const uint32_t mbar = (uint32_t)__cvta_generic_to_shared(&s_mbar);
  const int hi = seq + 1, lo = max(0, seq - 2047);
  const int base = hi - (CS - c) * NTOK;
  // ---- gather, per 64-token block (one cp.async group each): warp w takes tokens 64 blk + 16 w .. + 15, whole rows
  // (K chunk ch at ch ^ (tok & 7), V chunk at ch ^ swz(tok)) ----
  {
    const int* ptab = p.page_table + (size_t)b * p.max_pages;
    int prow[(NBLK + 1) / 2];   // lane: block 2 j + (lane >> 4), token 16 warp + (lane & 15)
#pragma unroll
    for (int j = 0; j < (NBLK + 1) / 2; ++j) {
      const int pos = base + (2 * j + (lane >> 4)) * 64 + 16 * warp + (lane & 15);
      prow[j] = -1;                                                   // -1: the new token (patched below)
      if (pos < seq) prow[j] = pos >= lo ? __ldg(ptab + pos) : -2;   // -2: outside the window: zeros
    }
    const int ch = lane & 7;
    const uint8_t* kb = pin_ptr(p.k_cache + (uint32_t)(ch * 16));
    const uint8_t* vb = pin_ptr(p.v_cache + (uint32_t)(ch * 16));
#pragma unroll
    for (int blk = 0; blk < NBLK; ++blk) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int ti = 4 * i + (lane >> 3), tok = blk * 64 + 16 * warp + ti;
        const int row = __shfl_sync(0xffffffff, prow[blk >> 1], ((blk & 1) << 4) + ti);
        if (row != -1) {
          const int r = max(row, 0);
          cp_async16_l2(sbase + tok * 128 + ((ch ^ (tok & 7)) << 4), kb + (size_t)(uint32_t)r * 128u, row >= 0 ? 16 : 0);
          cp_async16_l2(sbase + OFF_V + tok * 128 + ((ch ^ swz(tok)) << 4), vb + (size_t)(uint32_t)r * 128u, row >= 0 ? 16 : 0);
        }
      }
      cp_commit();
    }
  }
  if (tid == 0) {   // owner of RO rows: expects CS partials (O row + lse) of each
    mbar_init(mbar, 1);
    fence_mbar_init();
    mbar_expect_tx(mbar, CS * RO * (64 * 4 + 4));
  }
  cluster_arrive_relaxed();   // "this CTA has started" (waited on before the first DSMEM store)
  // ---- query: RMSNorm, RoPE, E4M3 -> the wgmma B tile [8 rows n][128 B: KV head 0 dims | KV head 1 dims], 128B-swizzled ----
  {
    float x[8];
    {
      const uint32_t w[4] = {qraw.x, qraw.y, qraw.z, qraw.w};
#pragma unroll
      for (int u = 0; u < 4; ++u) { x[2 * u] = __uint_as_float(w[u] << 16); x[2 * u + 1] = __uint_as_float(w[u] & 0xffff0000u); }
    }
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 8; ++u) ss += x[u] * x[u];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int u = 0; u < 8; ++u) x[u] *= rs;
    float rsn, rcs;
    rope_sincos((float)seq * rinvf, &rsn, &rcs);   // pair = lane
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int pr = (d0 >> 1) + u;
      const float sn = __shfl_sync(0xffffffff, rsn, pr), cs = __shfl_sync(0xffffffff, rcs, pr);
      const float y0 = __fsub_rn(__fmul_rn(x[2 * u], cs), __fmul_rn(x[2 * u + 1], sn)), y1 = __fadd_rn(__fmul_rn(x[2 * u], sn), __fmul_rn(x[2 * u + 1], cs));
      x[2 * u] = y0; x[2 * u + 1] = y1;
    }
    uint2 q8;
    q8.x = (uint32_t)f2_to_e4m3x2(x[0], x[1]) | ((uint32_t)f2_to_e4m3x2(x[2], x[3]) << 16);
    q8.y = (uint32_t)f2_to_e4m3x2(x[4], x[5]) | ((uint32_t)f2_to_e4m3x2(x[6], x[7]) << 16);
    const int n = qr & 7, byte = (qr >> 3) * 64 + d0;
    *reinterpret_cast<uint2*>(smem + OFF_QB + n * 128 + (((byte >> 4) ^ n) << 4) + (byte & 15)) = q8;
  }
  // ---- the new token (last CTA, warp hh < 2): K RMSNorm + RoPE, E4M3; into the tiles and the cache ----
  if (last && warp < 2) {
    const int hh = warp;
    float k0 = __bfloat162float(kn2.x), k1 = __bfloat162float(kn2.y);
    const float rs = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + 1e-5f);
    k0 *= rs; k1 *= rs;
    float sn, cs;
    rope_sincos((float)seq * rinvf, &sn, &cs);
    const float y0 = __fsub_rn(__fmul_rn(k0, cs), __fmul_rn(k1, sn)), y1 = __fadd_rn(__fmul_rn(k0, sn), __fmul_rn(k1, cs));
    const float ik = 1.f / kscale, iv = 1.f / vscale;
    const uint16_t k8 = f2_to_e4m3x2(y0 * ik, y1 * ik);
    const uint16_t v8 = f2_to_e4m3x2(__bfloat162float(vn2.x) * iv, __bfloat162float(vn2.y) * iv);
    long long crw;
    asm volatile("mov.b64 %0, %1;" : "=l"(crw) : "l"(crow));
    *reinterpret_cast<uint16_t*>(p.k_cache + (size_t)crw * (HKV * 64) + hh * 64 + 2 * lane) = k8;
    *reinterpret_cast<uint16_t*>(p.v_cache + (size_t)crw * (HKV * 64) + hh * 64 + 2 * lane) = v8;
    const int tok = seq - base, bh = hh * 64 + 2 * lane;
    *reinterpret_cast<uint16_t*>(smem + tok * 128 + (((bh >> 4) ^ (tok & 7)) << 4) + (bh & 15)) = k8;
    *reinterpret_cast<uint16_t*>(smem + OFF_V + tok * 128 + (((bh >> 4) ^ swz(tok)) << 4) + (bh & 15)) = v8;
  }
  int vofs[2][2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int cb = 4 * h + (g >> 1), cofs = (g & 1) * 8;
    vofs[h][0] = (2 * t) * 128 + ((cb ^ swz(2 * t)) << 4) + cofs;
    vofs[h][1] = (2 * t + 1) * 128 + ((cb ^ swz(2 * t + 1)) << 4) + cofs;
  }
  const float sc = p.sm_scale * p.qk_scale * kscale * 1.4426950408889634f;
  float m_r[4], l_r[4], o[8][4];
#pragma unroll
  for (int q = 0; q < 4; ++q) { m_r[q] = -INFINITY; l_r[q] = 0.f; }
#pragma unroll
  for (int x = 0; x < 8; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
  const uint32_t qb = sbase + OFF_QB;
#pragma unroll
  for (int blk = 0; blk < NBLK; ++blk) {
    if (blk == 0) cluster_wait();   // every CTA of the cluster is running (all arrived right after their gathers)   // pipelined: block blk once its gathers (group blk) have landed
    cp_wait_dyn(NBLK - 1 - blk);
    fence_async();     // generic writes (Q tile, patches) and the gathered K -> the async proxy (wgmma)
    __syncthreads();   // (first block: q rows and the new-token patch too)
    const int tstart = base + blk * 64;
    float s[2][4];   // s[h]: c0,c1 = token 64 blk + 16 warp + g, heads 2t, 2t+1; c2,c3 = token + 8
    {
      const uint32_t kb = sbase + blk * 8192;
      wg_fence();
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        wg_qk8(s[h], make_desc(kb + h * 64), make_desc(qb + h * 64), 0);
        wg_qk8(s[h], make_desc(kb + h * 64 + 32), make_desc(qb + h * 64 + 32), 1);
      }
      wg_commit();
      wg_wait0();
    }
    if (tstart < lo || tstart + 64 > hi) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int pos = tstart + warp * 16 + g + (e >> 1) * 8;
        if (pos < lo || pos > seq) { s[0][e] = -INFINITY; s[1][e] = -INFINITY; }
      }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float mx = fmaxf(s[h][e], s[h][e + 2]);
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
        mx *= sc;
        const float mn = fmaxf(m_r[h * 2 + e], mx);
        const float msub = mn == -INFINITY ? 0.f : mn;
        const float p0 = exp2f(fmaf(s[h][e], sc, -msub)), p1 = exp2f(fmaf(s[h][e + 2], sc, -msub));
        s[h][e] = p0; s[h][e + 2] = p1;
        if (blk == 0) {
          l_r[h * 2 + e] = p0 + p1;
        } else {
          const float alpha = exp2f(m_r[h * 2 + e] - msub);
          l_r[h * 2 + e] = l_r[h * 2 + e] * alpha + (p0 + p1);
#pragma unroll
          for (int dmt = 0; dmt < 4; ++dmt) { o[h * 4 + dmt][e] *= alpha; o[h * 4 + dmt][e + 2] *= alpha; }
        }
        m_r[h * 2 + e] = mn;
      }
    {
      const uint8_t* vp = smem + OFF_V + (blk * 64 + warp * 16) * 128;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const uint32_t b0 = movtrans(pack_h2(s[h][0], s[h][1]));
        const uint32_t b1 = movtrans(pack_h2(s[h][2], s[h][3]));
        const uint2 va = *reinterpret_cast<const uint2*>(vp + vofs[h][0]);
        const uint2 vb = *reinterpret_cast<const uint2*>(vp + vofs[h][1]);
        const uint2 vc = *reinterpret_cast<const uint2*>(vp + 8 * 128 + vofs[h][0]);
        const uint2 vd = *reinterpret_cast<const uint2*>(vp + 8 * 128 + vofs[h][1]);
        uint32_t vlo[8], vhi[8];
        v_frags_h(va, vb, vc, vd, vlo, vhi);
#pragma unroll
        for (int dmt = 0; dmt < 4; ++dmt)
          mma_f16(o[h * 4 + dmt], vlo[2 * dmt], vlo[2 * dmt + 1], vhi[2 * dmt], vhi[2 * dmt + 1], b0, b1);
      }
    }
  }
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    l_r[q] += __shfl_xor_sync(0xffffffff, l_r[q], 4);
    l_r[q] += __shfl_xor_sync(0xffffffff, l_r[q], 8);
    l_r[q] += __shfl_xor_sync(0xffffffff, l_r[q], 16);
  }
  // ---- merge the 4 warps (dump over the consumed K / V tiles) ----
  constexpr int ST = 64;   // row stride (floats); 16-byte quads XOR-swizzled by f(row) = ((row >> 1) & 1) | (row & 4)
  float* fo = reinterpret_cast<float*>(smem);   // [4 warps][16 rows][64] over the K tiles (every wgmma has completed)
  float* fm = reinterpret_cast<float*>(smem + OFF_QB);   // [4][16] over the Q tile
  float* fl = fm + 4 * 16;
  static_assert(4 * 16 * 64 * 4 <= NTOK * 128, "dump fits the K tiles");
  {
    float* so = fo + warp * 16 * ST;
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int row = hh * 8 + 2 * t + e;
        const int fq = (t & 1) | ((t & 2) << 1);
        *reinterpret_cast<float4*>(so + row * ST + ((2 * g) ^ fq) * 4) = make_float4(o[hh * 4][e], o[hh * 4][e + 2], o[hh * 4 + 1][e], o[hh * 4 + 1][e + 2]);
        *reinterpret_cast<float4*>(so + row * ST + ((2 * g + 1) ^ fq) * 4) = make_float4(o[hh * 4 + 2][e], o[hh * 4 + 2][e + 2], o[hh * 4 + 3][e], o[hh * 4 + 3][e + 2]);
      }
    if (g == 0) {
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const int row = (q >> 1) * 8 + 2 * t + (q & 1);
        fm[warp * 16 + row] = m_r[q];
        fl[warp * 16 + row] = l_r[q];
      }
    }
  }
  __syncthreads();
  {
    const int row = tid >> 3, jq = tid & 7, fr = ((row >> 1) & 1) | (row & 4);   // dims 4jq .. 4jq+3 and 32+4jq .. 32+4jq+3
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, fm[w * 16 + row]);
    const float Ms = M == -INFINITY ? 0.f : M;
    float lsum = 0.f, a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float wt = exp2f(fm[w * 16 + row] - Ms);
      lsum += wt * fl[w * 16 + row];
      const float4 v0 = *reinterpret_cast<const float4*>(fo + (w * 16 + row) * ST + (jq ^ fr) * 4);
      const float4 v1 = *reinterpret_cast<const float4*>(fo + (w * 16 + row) * ST + ((jq + 8) ^ fr) * 4);
      a[0] += wt * v0.x; a[1] += wt * v0.y; a[2] += wt * v0.z; a[3] += wt * v0.w;
      a[4] += wt * v1.x; a[5] += wt * v1.y; a[6] += wt * v1.z; a[7] += wt * v1.w;
    }
    const float inv = lsum > 0.f ? 1.f / lsum : 0.f;
    const float lse = lsum > 0.f ? Ms + log2f(lsum) : -INFINITY;
    const int own = row / RO, rr = row % RO;
    const uint32_t rbar = mapa_u32(mbar, own);
    const uint32_t ra = mapa_u32(sbase + OFF_PART + ((rr * CS + c) * 64 + 4 * jq) * 4, own);
    st_async_v4(ra, make_float4(a[0] * inv, a[1] * inv, a[2] * inv, a[3] * inv), rbar);
    st_async_v4(ra + 128, make_float4(a[4] * inv, a[5] * inv, a[6] * inv, a[7] * inv), rbar);
    if (jq == 0) st_async_f32(mapa_u32(sbase + OFF_LSE + (rr * CS + c) * 4, own), lse, rbar);
  }
  if (warp >= RO) return;
  mbar_wait0(mbar);
  {
    float a0, a1;
    if constexpr (CS == 16) own16s(s_lse + warp * CS, s_part + warp * CS * 64, lane, a0, a1);
    else {   // 8 partials
      float l[8];
#pragma unroll
      for (int i = 0; i < 2; ++i) { const float4 x = reinterpret_cast<const float4*>(s_lse + warp * CS)[i]; l[4 * i] = x.x; l[4 * i + 1] = x.y; l[4 * i + 2] = x.z; l[4 * i + 3] = x.w; }
      float2 v[8];
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) v[s2] = *reinterpret_cast<const float2*>(s_part + (warp * CS + s2) * 64 + 2 * lane);
      const float M = fmaxf(fmaxf(fmaxf(l[0], l[4]), fmaxf(l[1], l[5])), fmaxf(fmaxf(l[2], l[6]), fmaxf(l[3], l[7])));
      const float Ms = M == -INFINITY ? 0.f : M;
      float ws = 0.f;
      a0 = 0.f; a1 = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float w = exp2f(l[i] - Ms); ws += w; a0 = fmaf(w, v[i].x, a0); a1 = fmaf(w, v[i].y, a1); }
      const float inv = 1.f / ws;
      a0 *= inv; a1 *= inv;
    }
    finalize<1>(p, b, 0, c * RO + warp, lane, a0, a1, vscale, qkv_cvt(p, g2r));
  }
}

template <int CS>
void launch_swd(Params& p, cudaStream_t st) {
  static bool attr = false;
  constexpr int SM = (2048 / CS) * 256 + 1024 + 16 * 64 * 4 + 64 + 1024;
  if (!attr) {
    cudaFuncSetAttribute(swd_kernel<CS>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(swd_kernel<CS>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    cudaFuncSetAttribute(swd_kernel<CS>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(CS, 1, p.B);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = SM;
  cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = muse_pdl(2);
  cfg.attrs = at;
  cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, swd_kernel<CS>, p);
}
template <bool P1, int NTL>
__global__ void __launch_bounds__(128) swin1_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  constexpr int CH = NTL * 128;
  constexpr int R = 8;
  extern __shared__ __align__(16) uint8_t s_dyn[];
  uint8_t* s_k = s_dyn;
  uint8_t* s_v = s_dyn + CH * 64;
  __shared__ __align__(16) uint8_t s_q[8 * 64];
  __shared__ float e_m[4][8], e_l[4][8];
  __shared__ __align__(8) uint64_t s_mbar;
  float* s_part = reinterpret_cast<float*>(s_dyn + CH * 128);
  float* s_lse = s_part + 16 * 64;
  float (*e_o)[8][64] = reinterpret_cast<float (*)[8][64]>(s_dyn + CH * 128 + 16 * 64 * 4 + 64);
  const int L = p.dbg;
  constexpr int CS = 16;
  const int c = blockIdx.x, h = L == 1 ? (int)blockIdx.y : (int)blockIdx.y / L, jq = L == 1 ? 0 : (int)blockIdx.y - h * L, b = blockIdx.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int Hq = p.Hq, Hkv = p.Hkv;
  const int row_len = (2 * Hq + 2 * Hkv) * 64;
  const uint32_t mbar = (uint32_t)__cvta_generic_to_shared(&s_mbar);
  const int seq = p.seq_lens[b];
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float rinvf = __ldg(p.rinv + (threadIdx.x & 31));   // s51 it: prepare()'s inv_freq table
  const int qr = tid >> 4, d0 = (tid & 15) * 4;
  const uint2 qraw = qkv_ld4(p, (size_t)(b * L + jq) * row_len + (h * 8 + qr) * 64 + d0);
  uint2 g2r;   // owner warps only (no merge into a default)
  const int orow = c + warp * CS;
  if (orow < R)
    g2r = qkv_raw(p, (size_t)(b * L + jq) * row_len + (Hq + 2 * Hkv) * 64 + (h * 8 + orow) * 64 + 2 * lane);
  const bool last = c == CS - 1;
  uint2 kr2[2], vr2[2];
  long long crow[2];
  if (last) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int jj = warp + 4 * u;
      if (jj <= jq) {
        kr2[u] = qkv_raw(p, (size_t)(b * L + jj) * row_len + (Hq + h) * 64 + 2 * lane);
        vr2[u] = qkv_raw(p, (size_t)(b * L + jj) * row_len + (Hq + Hkv + h) * 64 + 2 * lane);
        if (jq == L - 1) crow[u] = __ldg(p.cache_loc + b * L + jj);
      }
    }
  }
  if (PT_PF > 0) {
    const int nidx = P1 ? min(p.max_pages, PT_PF) : min(p.max_pages, (PT_PF + p.page_size - 1) / p.page_size);
    const char* pbase = reinterpret_cast<const char*>(p.page_table + (size_t)b * p.max_pages + (p.max_pages - nidx));
    const int nlines = (nidx * 4 + 127) / 128;
    for (int l = c * 128 + tid; l < nlines; l += CS * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(pbase + (size_t)l * 128));
  }
  const int qpos = seq + jq;
  const int hi = qpos + 1;
  const int lo = p.window ? max(0, qpos - p.window + 1) : 0;
  const int base = hi - (CS - c) * CH;
  const int cache_stride = Hkv * 64;
  const uint32_t sk0 = (uint32_t)__cvta_generic_to_shared(s_k), sv0 = (uint32_t)__cvta_generic_to_shared(s_v);
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  {
    const int q = tid & 3;
    int rows[NTL * 4];
    unsigned vm = 0;
#pragma unroll
    for (int i = 0; i < NTL * 4; ++i) {
      const int pos = base + (128 * (i >> 2) + 32 * warp + (lane >> 2) + 8 * (i & 3));
      const bool ok = pos >= lo && pos < seq;
      vm |= (unsigned)ok << i;
      rows[i] = 0;
      if (ok) rows[i] = P1 ? __ldg(ptab + pos) : __ldg(ptab + pos / p.page_size) * p.page_size + pos % p.page_size;
    }
#pragma unroll
    for (int i = 0; i < NTL * 4; ++i) {
      const int tok = (128 * (i >> 2) + 32 * warp + (lane >> 2) + 8 * (i & 3)), pos = base + tok;
      if ((vm >> i) & 1) {
        const size_t off = (size_t)(uint32_t)rows[i] * (uint32_t)cache_stride + (uint32_t)(h * 64 + q * 16);
        cp_async16_l2(sk0 + tok * 64 + q * 16, p.k_cache + off, 16);
        cp_async16_l2(sv0 + sw_vrow(tok, q), p.v_cache + off, 16);
      } else if (pos < seq) {
        *reinterpret_cast<uint4*>(s_k + tok * 64 + q * 16) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(s_v + sw_vrow(tok, q)) = make_uint4(0, 0, 0, 0);
      }
    }
  }
  cp_commit();
  // mbarrier init + cluster arrive after the gathers (the arrive waits on a cold constant)
  if (tid == 0 && c < R) {
    mbar_init(mbar, 1);
    fence_mbar_init();
    mbar_expect_tx(mbar, ((R - 1 - c) / CS + 1) * CS * (64 * 4 + 4));
  }
  cluster_arrive_relaxed();   // phase 1: "this CTA has started" (waited on before the first DSMEM store)
  const bool rope = p.rope_theta > 0.f;
  {
    float x[4] = {__uint_as_float(qraw.x << 16), __uint_as_float(qraw.x & 0xffff0000u),
                  __uint_as_float(qraw.y << 16), __uint_as_float(qraw.y & 0xffff0000u)};
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    ss += __shfl_xor_sync(0xffffffff, ss, 8);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int u = 0; u < 4; ++u) x[u] *= rs;
    if (rope) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int pr = (d0 >> 1) + u;
        float rsn, rcs;
        rope_sincos((float)qpos * rinvf, &rsn, &rcs);   // pair = lane (one position per warp)
        const float sn = __shfl_sync(0xffffffff, rsn, pr), cs = __shfl_sync(0xffffffff, rcs, pr);
        const float y0 = __fsub_rn(__fmul_rn(x[2 * u], cs), __fmul_rn(x[2 * u + 1], sn)), y1 = __fadd_rn(__fmul_rn(x[2 * u], sn), __fmul_rn(x[2 * u + 1], cs));
        x[2 * u] = y0; x[2 * u + 1] = y1;
      }
    }
    *reinterpret_cast<uint32_t*>(s_q + qr * 64 + d0) = (uint32_t)f2_to_e4m3x2(x[0], x[1]) | ((uint32_t)f2_to_e4m3x2(x[2], x[3]) << 16);
  }
  if (last) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int jj = warp + 4 * u;
      if (jj > jq) break;
      const __nv_bfloat162 kq2 = qkv_cvt(p, kr2[u]);
      float k0 = __bfloat162float(kq2.x), k1 = __bfloat162float(kq2.y);
      const float rs = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + 1e-5f);
      k0 *= rs; k1 *= rs;
      if (rope) {
        const float inv_freq = rinvf;
        float sn, cs;
        rope_sincos((float)(seq + jj) * inv_freq, &sn, &cs);
        const float y0 = __fsub_rn(__fmul_rn(k0, cs), __fmul_rn(k1, sn)), y1 = __fadd_rn(__fmul_rn(k0, sn), __fmul_rn(k1, cs));
        k0 = y0; k1 = y1;
      }
      const float ik = 1.f / kscale, iv = 1.f / vscale;
      const uint16_t k8 = f2_to_e4m3x2(k0 * ik, k1 * ik);
      const __nv_bfloat162 vq2 = qkv_cvt(p, vr2[u]);
      const uint16_t v8 = f2_to_e4m3x2(__bfloat162float(vq2.x) * iv, __bfloat162float(vq2.y) * iv);
      if (jq == L - 1) {
        const long long crw = pin_ll(crow[u]);   // address math here, off the gather path
        *reinterpret_cast<uint16_t*>(p.k_cache + (size_t)crw * cache_stride + h * 64 + 2 * lane) = k8;
        *reinterpret_cast<uint16_t*>(p.v_cache + (size_t)crw * cache_stride + h * 64 + 2 * lane) = v8;
      }
      const int tok = seq + jj - base;
      *reinterpret_cast<uint16_t*>(s_k + tok * 64 + 2 * lane) = k8;
      *reinterpret_cast<uint16_t*>(s_v + sw_v8(tok, lane >> 2) + (lane & 3) * 2) = v8;
    }
  }
  __syncthreads();
  cp_wait<0>();
  __syncwarp();      // this warp's own tokens
  uint32_t qf[4][2];
  {
    const uint4 q = *reinterpret_cast<const uint4*>(s_q + g * 64 + t * 16);
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) { qf[kk][0] = e4m3x2l_to_h2(w[kk]); qf[kk][1] = e4m3x2h_to_h2(w[kk]); }
  }
  float s[NTL][2][4];
#pragma unroll
  for (int tl = 0; tl < NTL; ++tl)
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const uint8_t* kp = s_k + (tl * 128 + warp * 32 + gi * 16 + g) * 64 + t * 16;
      const uint4 ka = *reinterpret_cast<const uint4*>(kp);
      const uint4 kb = *reinterpret_cast<const uint4*>(kp + 8 * 64);
      const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
      float* cc = s[tl][gi];
      cc[0] = cc[1] = cc[2] = cc[3] = 0.f;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk)
        mma_f16(cc, e4m3x2l_to_h2(wa[kk]), e4m3x2l_to_h2(wb[kk]), e4m3x2h_to_h2(wa[kk]), e4m3x2h_to_h2(wb[kk]),
                qf[kk][0], qf[kk][1]);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int pos = base + tl * 128 + warp * 32 + gi * 16 + g + (e >> 1) * 8;
        if (pos < lo || pos > qpos) cc[e] = -INFINITY;
      }
    }
  const float sc = p.sm_scale * p.qk_scale * kscale * 1.4426950408889634f;
  float m_r[2], l_r[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    float mx = -INFINITY;
#pragma unroll
    for (int tl = 0; tl < NTL; ++tl)
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) mx = fmaxf(mx, fmaxf(s[tl][gi][e], s[tl][gi][e + 2]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
    mx *= sc;
    const float msub = mx == -INFINITY ? 0.f : mx;
    float ls = 0.f;
#pragma unroll
    for (int tl = 0; tl < NTL; ++tl)
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        const float p0 = exp2f(fmaf(s[tl][gi][e], sc, -msub)), p1 = exp2f(fmaf(s[tl][gi][e + 2], sc, -msub));
        s[tl][gi][e] = p0; s[tl][gi][e + 2] = p1;
        ls += p0 + p1;
      }
    ls += __shfl_xor_sync(0xffffffff, ls, 4);
    ls += __shfl_xor_sync(0xffffffff, ls, 8);
    ls += __shfl_xor_sync(0xffffffff, ls, 16);
    m_r[e] = mx; l_r[e] = ls;
  }
  float o[4][4];
#pragma unroll
  for (int x = 0; x < 4; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
#pragma unroll
  for (int tl = 0; tl < NTL; ++tl)
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const int tb = tl * 128 + warp * 32 + gi * 16;
      const uint32_t b0 = movtrans(pack_h2(s[tl][gi][0], s[tl][gi][1]));
      const uint32_t b1 = movtrans(pack_h2(s[tl][gi][2], s[tl][gi][3]));
      const uint2 va = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t, g));
      const uint2 vb = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t + 1, g));
      const uint2 vc = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t + 8, g));
      const uint2 vd = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t + 9, g));
      uint32_t vlo[8], vhi[8];
      v_frags_h(va, vb, vc, vd, vlo, vhi);
#pragma unroll
      for (int dmt = 0; dmt < 4; ++dmt) mma_f16(o[dmt], vlo[2 * dmt], vlo[2 * dmt + 1], vhi[2 * dmt], vhi[2 * dmt + 1], b0, b1);
    }
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    *reinterpret_cast<float4*>(&e_o[warp][2 * t + e][((2 * g) ^ ((t & 1) | ((t & 2) << 1))) * 4]) = make_float4(o[0][e], o[0][e + 2], o[1][e], o[1][e + 2]);
    *reinterpret_cast<float4*>(&e_o[warp][2 * t + e][((2 * g + 1) ^ ((t & 1) | ((t & 2) << 1))) * 4]) = make_float4(o[2][e], o[2][e + 2], o[3][e], o[3][e + 2]);
  }
  if (g == 0) {
    e_m[warp][2 * t] = m_r[0]; e_m[warp][2 * t + 1] = m_r[1];
    e_l[warp][2 * t] = l_r[0]; e_l[warp][2 * t + 1] = l_r[1];
  }
  __syncthreads();
  {
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, e_m[w][qr]);
    const float Ms = M == -INFINITY ? 0.f : M;
    float L = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float wt = exp2f(e_m[w][qr] - Ms);
      L += wt * e_l[w][qr];
      const float4 v = *reinterpret_cast<const float4*>(&e_o[w][qr][((d0 >> 2) ^ (((qr >> 1) & 1) | (qr & 4))) * 4]);
      a.x += wt * v.x; a.y += wt * v.y; a.z += wt * v.z; a.w += wt * v.w;
    }
    const float inv = L > 0.f ? 1.f / L : 0.f;
    a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
    const int own = qr % CS, k = qr / CS;
    cluster_wait();
    const uint32_t rbar = mapa_u32(mbar, own);
    const uint32_t ra = mapa_u32((uint32_t)__cvta_generic_to_shared(&s_part[(k * CS + c) * 64 + d0]), own);
    st_async_v4(ra, a, rbar);
    if ((tid & 15) == 0) {
      const uint32_t rl = mapa_u32((uint32_t)__cvta_generic_to_shared(&s_lse[k * CS + c]), own);
      st_async_f32(rl, L > 0.f ? Ms + log2f(L) : -INFINITY, rbar);
    }
  }
  if (orow >= R) return;
  mbar_wait0(mbar);
  {
    const int k = orow / CS;
    const float lse = lane < CS ? s_lse[k * CS + lane] : -INFINITY;
    float M = lse;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
    const float Ms = M == -INFINITY ? 0.f : M;
    const float w = lane < CS ? exp2f(lse - Ms) : 0.f;
    const float inv = 1.f / warp_sum(w);
    float a0 = 0.f, a1 = 0.f;
    if (CS == 16) {
      float2 v[16];
#pragma unroll
      for (int s2 = 0; s2 < 16; ++s2) v[s2] = *reinterpret_cast<const float2*>(&s_part[(k * 16 + s2) * 64 + 2 * lane]);
#pragma unroll
      for (int s2 = 0; s2 < 16; ++s2) { const float ws = __shfl_sync(0xffffffff, w, s2); a0 = fmaf(ws, v[s2].x, a0); a1 = fmaf(ws, v[s2].y, a1); }
    } else {
    for (int s2 = 0; s2 < CS; ++s2) {
      const float ws = __shfl_sync(0xffffffff, w, s2);
      const float2 v = *reinterpret_cast<const float2*>(&s_part[(k * CS + s2) * 64 + 2 * lane]);
      a0 += ws * v.x; a1 += ws * v.y;
    }
    }
    const __nv_bfloat162 g2 = qkv_cvt(p, g2r);
    if (L == 8) finalize<8>(p, b, h >> 1, jq * 16 + (h & 1) * 8 + orow, lane, a0 * inv, a1 * inv, vscale, g2);
    else finalize<1>(p, b, h >> 1, (h & 1) * 8 + orow, lane, a0 * inv, a1 * inv, vscale, g2);
  }
}
__global__ void __launch_bounds__(128) swin1b_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  constexpr int CH = 128, R = 8, CS = 16, HQ = 16, HKV = 2, WIN = 2048;
  constexpr int ROW = (2 * HQ + 2 * HKV) * 64;
  extern __shared__ __align__(16) uint8_t s_dyn0[];
  uint8_t* s_dyn = s_dyn0 + ((512 - ((uint32_t)__cvta_generic_to_shared(s_dyn0) & 511)) & 511);   // 64B-swizzle atoms
  uint8_t* s_k = s_dyn;
  uint8_t* s_v = s_dyn + CH * 64;
  __shared__ __align__(1024) uint8_t s_q[8 * 64];   // [head][64 B], 64B swizzle (wgmma B)
  __shared__ float e_m[4][8], e_l[4][8];
  __shared__ __align__(8) uint64_t s_mbar;
  float* s_part = reinterpret_cast<float*>(s_dyn + CH * 128);
  float* s_lse = s_part + 16 * 64;
  float (*e_o)[8][64] = reinterpret_cast<float (*)[8][64]>(s_dyn + CH * 128 + 16 * 64 * 4 + 64);
  const int c = blockIdx.x, h = blockIdx.y;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3, q4 = tid & 3;
  const int seq_g = p.max_pages - 1;
  const bool spec = seq_g >= WIN - 1;
  const int T0 = 32 * warp + (lane >> 2);
  int rows[4];
  {
    const int* pt = p.page_table + (seq_g + 1 - (CS - c) * CH + T0);
#pragma unroll
    for (int i = 0; i < 4; ++i) rows[i] = spec ? __ldg(pt + 8 * i) : 0;
  }
  const int seq = p.seq_lens[0];
  const int qr = tid >> 4, d0 = (tid & 15) * 4;
  const bool last = c == CS - 1;
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float rinvf = __ldg(p.rinv + (threadIdx.x & 31));   // s51 it: prepare()'s inv_freq table
  const uint32_t mbar = (uint32_t)__cvta_generic_to_shared(&s_mbar);
  if (tid == 0 && c < R) {
    mbar_init(mbar, 1);
    fence_mbar_init();
    mbar_expect_tx(mbar, CS * (64 * 4 + 4));
  }
  cluster_arrive_relaxed();   // phase 1: "this CTA has started" (waited on before the first DSMEM store)
  const uint32_t sk0 = (uint32_t)__cvta_generic_to_shared(s_k), sv0 = (uint32_t)__cvta_generic_to_shared(s_v);
  const uint32_t hoff = h * 64 + q4 * 16;
  if (spec && seq == seq_g) {
    const uint32_t skb = sk0 + T0 * 64 + ((q4 ^ ((T0 >> 1) & 3)) << 4), svb = sv0 + sw_vrow(T0, q4);
    const bool newslot = last && T0 == CH - 1 - 24;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      if (i < 3 || !newslot) {
        const bool ok = (uint32_t)rows[i] < (uint32_t)p.kv_rows;
        const size_t off = ok ? (size_t)(uint32_t)rows[i] * (uint32_t)(HKV * 64) + hoff : 0;
        cp_async16_l2(skb + 512 * i, p.k_cache + off, ok ? 16 : 0);
        cp_async16_l2(svb + 512 * i, p.v_cache + off, ok ? 16 : 0);
      }
  }
  cp_commit();
  const int qpos = seq;
  const int lo = max(0, qpos - WIN + 1);
  const int base = qpos + 1 - (CS - c) * CH;
  if (__builtin_expect(!spec || seq != seq_g, 0)) {
    s_k = s_dyn + 29184;   // 512-aligned
    s_v = s_k + CH * 64;
    const uint32_t sk0 = (uint32_t)__cvta_generic_to_shared(s_k), sv0 = (uint32_t)__cvta_generic_to_shared(s_v);
    int rr[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int pos = base + T0 + 8 * i;
      rr[i] = (pos >= lo && pos < seq) ? __ldg(p.page_table + pos) : -1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int tok = T0 + 8 * i, pos = base + tok;
      if (pos >= lo && pos < seq) {
        const size_t off = (size_t)(uint32_t)rr[i] * (uint32_t)(HKV * 64) + hoff;
        cp_async16_l2(sk0 + tok * 64 + ((q4 ^ ((tok >> 1) & 3)) << 4), p.k_cache + off, 16);
        cp_async16_l2(sv0 + sw_vrow(tok, q4), p.v_cache + off, 16);
      } else if (pos < seq) {
        *reinterpret_cast<uint4*>(s_k + tok * 64 + ((q4 ^ ((tok >> 1) & 3)) << 4)) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(s_v + sw_vrow(tok, q4)) = make_uint4(0, 0, 0, 0);
      }
    }
    cp_commit();
  }
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
  const uint2 qraw = qkv_ld4(p, (h * 8 + qr) * 64 + d0);
  uint2 g2r, kr2, vr2;   // warp 0 only, left undefined elsewhere (no merge into a default)
  long long crow;
  if (warp == 0) {
    if (c < R) g2r = qkv_raw(p, (HQ + 2 * HKV) * 64 + (h * 8 + c) * 64 + 2 * lane);
    if (last) {
      kr2 = qkv_raw(p, (HQ + h) * 64 + 2 * lane);
      vr2 = qkv_raw(p, (HQ + HKV + h) * 64 + 2 * lane);
      crow = __ldg(p.cache_loc);
    }
  }
  constexpr bool rope = true;
  {
    float x[4] = {__uint_as_float(qraw.x << 16), __uint_as_float(qraw.x & 0xffff0000u),
                  __uint_as_float(qraw.y << 16), __uint_as_float(qraw.y & 0xffff0000u)};
    float ss = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    ss += __shfl_xor_sync(0xffffffff, ss, 8);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int u = 0; u < 4; ++u) x[u] *= rs;
    if (rope) {
#pragma unroll
      for (int u = 0; u < 2; ++u) {
        const int pr = (d0 >> 1) + u;
        float rsn, rcs;
        rope_sincos((float)qpos * rinvf, &rsn, &rcs);   // pair = lane (one position per warp)
        const float sn = __shfl_sync(0xffffffff, rsn, pr), cs = __shfl_sync(0xffffffff, rcs, pr);
        const float y0 = __fsub_rn(__fmul_rn(x[2 * u], cs), __fmul_rn(x[2 * u + 1], sn)), y1 = __fadd_rn(__fmul_rn(x[2 * u], sn), __fmul_rn(x[2 * u + 1], cs));
        x[2 * u] = y0; x[2 * u + 1] = y1;
      }
    }
    *reinterpret_cast<uint32_t*>(s_q + qr * 64 + (((d0 >> 4) ^ ((qr >> 1) & 3)) << 4) + (d0 & 15)) = (uint32_t)f2_to_e4m3x2(x[0], x[1]) | ((uint32_t)f2_to_e4m3x2(x[2], x[3]) << 16);
  }
  if (last && warp == 0) {
    const __nv_bfloat162 kn2 = qkv_cvt(p, kr2);
    float k0 = __bfloat162float(kn2.x), k1 = __bfloat162float(kn2.y);
    const float rs = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + 1e-5f);
    k0 *= rs; k1 *= rs;
    if (rope) {
      const float inv_freq = rinvf;
      float sn, cs;
      rope_sincos((float)seq * inv_freq, &sn, &cs);
      const float y0 = __fsub_rn(__fmul_rn(k0, cs), __fmul_rn(k1, sn)), y1 = __fadd_rn(__fmul_rn(k0, sn), __fmul_rn(k1, cs));
      k0 = y0; k1 = y1;
    }
    const float ik = 1.f / kscale, iv = 1.f / vscale;
    const uint16_t k8 = f2_to_e4m3x2(k0 * ik, k1 * ik);
    const __nv_bfloat162 vn2 = qkv_cvt(p, vr2);
    const uint16_t v8 = f2_to_e4m3x2(__bfloat162float(vn2.x) * iv, __bfloat162float(vn2.y) * iv);
    const long long crw = pin_ll(crow);
    *reinterpret_cast<uint16_t*>(p.k_cache + (size_t)crw * (HKV * 64) + h * 64 + 2 * lane) = k8;
    *reinterpret_cast<uint16_t*>(p.v_cache + (size_t)crw * (HKV * 64) + h * 64 + 2 * lane) = v8;
    const int tok = seq - base;
    *reinterpret_cast<uint16_t*>(s_k + tok * 64 + (((lane >> 3) ^ ((tok >> 1) & 3)) << 4) + ((2 * lane) & 15)) = k8;
    *reinterpret_cast<uint16_t*>(s_v + sw_v8(tok, lane >> 2) + (lane & 3) * 2) = v8;
  }
  cp_wait<0>();
  fence_async();
  __syncthreads();   // q rows, the new-token patch and every token (the wgmma reads the whole K tile)
  float sacc[2][4];   // m-tile gi: tokens 64 gi + 16 warp + g (+8), heads 2t, 2t+1
  {
    const uint32_t kb = (uint32_t)__cvta_generic_to_shared(s_k), qb = (uint32_t)__cvta_generic_to_shared(s_q);
    wg_fence();
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      wg_qk8(sacc[gi], desc64(kb + gi * 4096), desc64(qb), 0);
      wg_qk8(sacc[gi], desc64(kb + gi * 4096 + 32), desc64(qb + 32), 1);
    }
    wg_commit();
    wg_wait0();
  }
#pragma unroll
  for (int gi = 0; gi < 2; ++gi) {
    float* cc = sacc[gi];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int pos = base + gi * 64 + warp * 16 + g + (e >> 1) * 8;
      if (pos < lo || pos > qpos) cc[e] = -INFINITY;
    }
  }
  const float sc = p.sm_scale * p.qk_scale * kscale * 1.4426950408889634f;
  float m_r[2], l_r[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    float mx = fmaxf(fmaxf(sacc[0][e], sacc[0][e + 2]), fmaxf(sacc[1][e], sacc[1][e + 2]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
    mx *= sc;
    const float msub = mx == -INFINITY ? 0.f : mx;
    float ls = 0.f;
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const float p0 = exp2f(fmaf(sacc[gi][e], sc, -msub)), p1 = exp2f(fmaf(sacc[gi][e + 2], sc, -msub));
      sacc[gi][e] = p0; sacc[gi][e + 2] = p1;
      ls += p0 + p1;
    }
    ls += __shfl_xor_sync(0xffffffff, ls, 4);
    ls += __shfl_xor_sync(0xffffffff, ls, 8);
    ls += __shfl_xor_sync(0xffffffff, ls, 16);
    m_r[e] = mx; l_r[e] = ls;
  }
  float o[4][4];
#pragma unroll
  for (int x = 0; x < 4; ++x) o[x][0] = o[x][1] = o[x][2] = o[x][3] = 0.f;
#pragma unroll
  for (int gi = 0; gi < 2; ++gi) {
    const int tb = gi * 64 + warp * 16;
    const uint32_t b0 = movtrans(pack_h2(sacc[gi][0], sacc[gi][1]));
    const uint32_t b1 = movtrans(pack_h2(sacc[gi][2], sacc[gi][3]));
    const uint2 va = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t, g));
    const uint2 vb = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t + 1, g));
    const uint2 vc = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t + 8, g));
    const uint2 vd = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t + 9, g));
    uint32_t vlo[8], vhi[8];
    v_frags_h(va, vb, vc, vd, vlo, vhi);
#pragma unroll
    for (int dmt = 0; dmt < 4; ++dmt) mma_f16(o[dmt], vlo[2 * dmt], vlo[2 * dmt + 1], vhi[2 * dmt], vhi[2 * dmt + 1], b0, b1);
  }
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    *reinterpret_cast<float4*>(&e_o[warp][2 * t + e][((2 * g) ^ ((t & 1) | ((t & 2) << 1))) * 4]) = make_float4(o[0][e], o[0][e + 2], o[1][e], o[1][e + 2]);
    *reinterpret_cast<float4*>(&e_o[warp][2 * t + e][((2 * g + 1) ^ ((t & 1) | ((t & 2) << 1))) * 4]) = make_float4(o[2][e], o[2][e + 2], o[3][e], o[3][e + 2]);
  }
  if (g == 0) {
    e_m[warp][2 * t] = m_r[0]; e_m[warp][2 * t + 1] = m_r[1];
    e_l[warp][2 * t] = l_r[0]; e_l[warp][2 * t + 1] = l_r[1];
  }
  __syncthreads();
  {
    float M = -INFINITY;
#pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, e_m[w][qr]);
    const float Ms = M == -INFINITY ? 0.f : M;
    float Lsum = 0.f;
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float wt = exp2f(e_m[w][qr] - Ms);
      Lsum += wt * e_l[w][qr];
      const float4 v = *reinterpret_cast<const float4*>(&e_o[w][qr][((d0 >> 2) ^ (((qr >> 1) & 1) | (qr & 4))) * 4]);
      a.x += wt * v.x; a.y += wt * v.y; a.z += wt * v.z; a.w += wt * v.w;
    }
    const float inv = Lsum > 0.f ? 1.f / Lsum : 0.f;
    a.x *= inv; a.y *= inv; a.z *= inv; a.w *= inv;
    cluster_wait();
    const uint32_t rbar = mapa_u32(mbar, qr);
    const uint32_t ra = mapa_u32((uint32_t)__cvta_generic_to_shared(&s_part[c * 64 + d0]), qr);
    st_async_v4(ra, a, rbar);
    if ((tid & 15) == 0) {
      const uint32_t rl = mapa_u32((uint32_t)__cvta_generic_to_shared(&s_lse[c]), qr);
      st_async_f32(rl, Lsum > 0.f ? Ms + log2f(Lsum) : -INFINITY, rbar);
    }
  }
  if (c >= R || warp != 0) return;
  const __nv_bfloat162 g2 = qkv_cvt(p, g2r);
  const float sg0 = 1.f / (1.f + __expf(-__bfloat162float(g2.x))), sg1 = 1.f / (1.f + __expf(-__bfloat162float(g2.y)));
  mbar_wait0(mbar);
  {
    float a0, a1;
    own16(s_lse, s_part, lane, a0, a1);
    finalize_sg<1>(p, 0, h >> 1, (h & 1) * 8 + c, lane, a0, a1, vscale, sg0, sg1);
  }
}
void launch_swin1b(Params& p, cudaStream_t st) {
  static bool attr = false;
  constexpr int SMEM = 29184 + 128 * 128 + 512;   // + the wrong-guess buffer (512-aligned) + alignment pad
  if (!attr) {
    cudaFuncSetAttribute(swin1b_kernel, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(swin1b_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
    cudaFuncSetAttribute(swin1b_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(16, 2, 1);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = SMEM;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = muse_pdl(4);
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 16; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, swin1b_kernel, p);
}
template <bool P1, int NTL>
void launch_swin1(Params& p, cudaStream_t st) {
  static bool attr = false;
  if (!attr) {
    cudaFuncSetAttribute(swin1_kernel<P1, NTL>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(swin1_kernel<P1, NTL>, cudaFuncAttributeMaxDynamicSharedMemorySize, NTL * 128 * 128 + 16 * 64 * 4 + 64 + 8192);
    cudaFuncSetAttribute(swin1_kernel<P1, NTL>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.S, p.Hkv * p.dbg, p.B);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = NTL * 128 * 128 + 16 * 64 * 4 + 64 + 8192;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = muse_pdl(5);
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = p.S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, swin1_kernel<P1, NTL>, p);
}
__device__ __forceinline__ float2 h2f2(uint32_t x) { return __half22float2(*reinterpret_cast<__half2*>(&x)); }
template <bool P1>
__global__ void __launch_bounds__(128) swin8p_kernel(Params p) {
#if __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
#endif
  constexpr int CH = 128, R = 16, L = 8;
  extern __shared__ __align__(16) uint8_t s_dyn[];
  uint8_t* s_k = s_dyn;
  uint8_t* s_v = s_dyn + CH * 64;
  __shared__ __align__(16) uint8_t s_q[16 * 64];
  __shared__ __align__(16) uint8_t s_xk[64], s_xv[64];
  __shared__ float e_m[4][16], e_l[4][16];
  __shared__ __align__(8) uint64_t s_mbar;
  float* s_part = reinterpret_cast<float*>(s_dyn + CH * 128);
  float* s_lse = s_part + 16 * 64;
  float (*e_o)[16][64] = reinterpret_cast<float (*)[16][64]>(s_dyn + CH * 128 + 16 * 64 * 4 + 64);
  constexpr int CS = 16;
  const int c = blockIdx.x, h = blockIdx.y >> 2, jp = blockIdx.y & 3, b = blockIdx.z;
  const int j0 = 2 * jp, j1 = j0 + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int Hq = p.Hq, Hkv = p.Hkv;
  const int row_len = (2 * Hq + 2 * Hkv) * 64;
  const uint32_t mbar = (uint32_t)__cvta_generic_to_shared(&s_mbar);
  if (tid == 0 && c < R) {
    mbar_init(mbar, 1);
    fence_mbar_init();
    mbar_expect_tx(mbar, ((R - 1 - c) / CS + 1) * CS * (64 * 4 + 4));
  }
  cluster_arrive_relaxed();
  if (PT_PF > 0) {
    const int nidx = P1 ? min(p.max_pages, PT_PF) : min(p.max_pages, (PT_PF + p.page_size - 1) / p.page_size);
    const char* pbase = reinterpret_cast<const char*>(p.page_table + (size_t)b * p.max_pages + (p.max_pages - nidx));
    const int nlines = (nidx * 4 + 127) / 128;
    for (int l = c * 128 + tid; l < nlines; l += CS * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(pbase + (size_t)l * 128));
  }
  const int seq = p.seq_lens[b];
  const float kscale = *p.k_scale, vscale = *p.v_scale;
  const float rinvf = __ldg(p.rinv + (threadIdx.x & 31));   // s51 it: prepare()'s inv_freq table
  const int qr = tid >> 3, d0 = (tid & 7) * 8;
  const uint4 qraw = qkv_ld8(p, (size_t)(b * L + j0 + (qr >> 3)) * row_len + (h * 8 + (qr & 7)) * 64 + d0);
  __nv_bfloat162 g2 = __floats2bfloat162_rn(0.f, 0.f);
  const int orow = c + warp * CS;
  if (orow < R)
    g2 = qkv_pair(p, (size_t)(b * L + j0 + (orow >> 3)) * row_len + (Hq + 2 * Hkv) * 64 + (h * 8 + (orow & 7)) * 64 + 2 * lane);
  const bool last = c == CS - 1;
  __nv_bfloat162 kn2[2], vn2[2];
  long long crow[2] = {0, 0};
  if (last) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int jj = warp + 4 * u;
      if (jj <= j1) {
        kn2[u] = qkv_pair(p, (size_t)(b * L + jj) * row_len + (Hq + h) * 64 + 2 * lane);
        vn2[u] = qkv_pair(p, (size_t)(b * L + jj) * row_len + (Hq + Hkv + h) * 64 + 2 * lane);
        if (j1 == L - 1) crow[u] = p.cache_loc[b * L + jj];
      }
    }
  }
  const int qp0 = seq + j0, qp1 = seq + j1;
  const int hi = qp0 + 1;
  const int lo0 = p.window ? max(0, qp0 - p.window + 1) : 0, lo1 = p.window ? max(0, qp1 - p.window + 1) : 0;
  const int base = hi - (CS - c) * CH;
  const int cache_stride = Hkv * 64;
  const uint32_t sk0 = (uint32_t)__cvta_generic_to_shared(s_k), sv0 = (uint32_t)__cvta_generic_to_shared(s_v);
  const int* ptab = p.page_table + (size_t)b * p.max_pages;
  {
    const int q = tid & 3;
    long long rows[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int pos = base + (tid >> 2) + 32 * i;
      rows[i] = -1;
      if (pos >= lo0 && pos < seq)
        rows[i] = P1 ? (long long)__ldg(ptab + pos) : (long long)__ldg(ptab + pos / p.page_size) * p.page_size + pos % p.page_size;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int tok = (tid >> 2) + 32 * i, pos = base + tok;
      if (rows[i] >= 0) {
        const size_t off = (size_t)rows[i] * cache_stride + h * 64 + q * 16;
        cp_async16_l2(sk0 + tok * 64 + q * 16, p.k_cache + off, 16);
        cp_async16_l2(sv0 + sw_vrow(tok, q), p.v_cache + off, 16);
      } else if (pos < seq) {
        *reinterpret_cast<uint4*>(s_k + tok * 64 + q * 16) = make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(s_v + sw_vrow(tok, q)) = make_uint4(0, 0, 0, 0);
      }
    }
  }
  cp_commit();
  const bool rope = p.rope_theta > 0.f;
  {
    const uint32_t w[4] = {qraw.x, qraw.y, qraw.z, qraw.w};
    float x[8];
#pragma unroll
    for (int u = 0; u < 4; ++u) { x[2 * u] = __uint_as_float(w[u] << 16); x[2 * u + 1] = __uint_as_float(w[u] & 0xffff0000u); }
    float ss = 0.f;
#pragma unroll
    for (int u = 0; u < 8; ++u) ss += x[u] * x[u];
    ss += __shfl_xor_sync(0xffffffff, ss, 1);
    ss += __shfl_xor_sync(0xffffffff, ss, 2);
    ss += __shfl_xor_sync(0xffffffff, ss, 4);
    const float rs = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int u = 0; u < 8; ++u) x[u] *= rs;
    if (rope) {
      const float qpos = (float)(seq + j0 + (qr >> 3));
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int pr = (d0 >> 1) + u;
        float rsn, rcs;
        rope_sincos(qpos * rinvf, &rsn, &rcs);   // pair = lane (one position per warp)
        const float sn = __shfl_sync(0xffffffff, rsn, pr), cs = __shfl_sync(0xffffffff, rcs, pr);
        const float y0 = __fsub_rn(__fmul_rn(x[2 * u], cs), __fmul_rn(x[2 * u + 1], sn)), y1 = __fadd_rn(__fmul_rn(x[2 * u], sn), __fmul_rn(x[2 * u + 1], cs));
        x[2 * u] = y0; x[2 * u + 1] = y1;
      }
    }
    uint2 q8;
    q8.x = (uint32_t)f2_to_e4m3x2(x[0], x[1]) | ((uint32_t)f2_to_e4m3x2(x[2], x[3]) << 16);
    q8.y = (uint32_t)f2_to_e4m3x2(x[4], x[5]) | ((uint32_t)f2_to_e4m3x2(x[6], x[7]) << 16);
    *reinterpret_cast<uint2*>(s_q + qr * 64 + d0) = q8;
  }
  if (last) {
#pragma unroll
    for (int u = 0; u < 2; ++u) {
      const int jj = warp + 4 * u;
      if (jj > j1) break;
      float k0 = __bfloat162float(kn2[u].x), k1 = __bfloat162float(kn2[u].y);
      const float rs = rsqrtf(warp_sum(k0 * k0 + k1 * k1) * (1.f / 64.f) + 1e-5f);
      k0 *= rs; k1 *= rs;
      if (rope) {
        const float inv_freq = rinvf;
        float sn, cs;
        rope_sincos((float)(seq + jj) * inv_freq, &sn, &cs);
        const float y0 = __fsub_rn(__fmul_rn(k0, cs), __fmul_rn(k1, sn)), y1 = __fadd_rn(__fmul_rn(k0, sn), __fmul_rn(k1, cs));
        k0 = y0; k1 = y1;
      }
      const float ik = 1.f / kscale, iv = 1.f / vscale;
      const uint16_t k8 = f2_to_e4m3x2(k0 * ik, k1 * ik);
      const uint16_t v8 = f2_to_e4m3x2(__bfloat162float(vn2[u].x) * iv, __bfloat162float(vn2[u].y) * iv);
      if (j1 == L - 1) {
        *reinterpret_cast<uint16_t*>(p.k_cache + (size_t)crow[u] * cache_stride + h * 64 + 2 * lane) = k8;
        *reinterpret_cast<uint16_t*>(p.v_cache + (size_t)crow[u] * cache_stride + h * 64 + 2 * lane) = v8;
      }
      if (jj == j1) {
        *reinterpret_cast<uint16_t*>(s_xk + 2 * lane) = k8;
        *reinterpret_cast<uint16_t*>(s_xv + 2 * lane) = v8;
      } else {
        const int tok = seq + jj - base;
        *reinterpret_cast<uint16_t*>(s_k + tok * 64 + 2 * lane) = k8;
        *reinterpret_cast<uint16_t*>(s_v + sw_v8(tok, lane >> 2) + (lane & 3) * 2) = v8;
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  uint32_t qf[2][4][2];
#pragma unroll
  for (int tk = 0; tk < 2; ++tk) {
    const uint4 q = *reinterpret_cast<const uint4*>(s_q + (tk * 8 + g) * 64 + t * 16);
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) { qf[tk][kk][0] = e4m3x2_to_h2(w[kk]); qf[tk][kk][1] = e4m3x2_to_h2(w[kk] >> 16); }
  }
  float s[2][2][4];
#pragma unroll
  for (int gi = 0; gi < 2; ++gi) {
    const uint8_t* kp = s_k + (warp * 32 + gi * 16 + g) * 64 + t * 16;
    const uint4 ka = *reinterpret_cast<const uint4*>(kp);
    const uint4 kb = *reinterpret_cast<const uint4*>(kp + 8 * 64);
    const uint32_t wa[4] = {ka.x, ka.y, ka.z, ka.w}, wb[4] = {kb.x, kb.y, kb.z, kb.w};
#pragma unroll
    for (int tk = 0; tk < 2; ++tk) { s[gi][tk][0] = s[gi][tk][1] = s[gi][tk][2] = s[gi][tk][3] = 0.f; }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      const uint32_t a0 = e4m3x2_to_h2(wa[kk]), a1 = e4m3x2_to_h2(wb[kk]), a2 = e4m3x2_to_h2(wa[kk] >> 16), a3 = e4m3x2_to_h2(wb[kk] >> 16);
      mma_f16(s[gi][0], a0, a1, a2, a3, qf[0][kk][0], qf[0][kk][1]);
      mma_f16(s[gi][1], a0, a1, a2, a3, qf[1][kk][0], qf[1][kk][1]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int pos = base + warp * 32 + gi * 16 + g + (e >> 1) * 8;
      if (pos < lo0 || pos > qp0) s[gi][0][e] = -INFINITY;
      if (pos < lo1 || pos > qp1) s[gi][1][e] = -INFINITY;
    }
  }
  const float sc = p.sm_scale * p.qk_scale * kscale * 1.4426950408889634f;
  float m_r[2][2], l_r[2][2];
#pragma unroll
  for (int tk = 0; tk < 2; ++tk)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      float mx = fmaxf(fmaxf(s[0][tk][e], s[0][tk][e + 2]), fmaxf(s[1][tk][e], s[1][tk][e + 2]));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 4));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 8));
      mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, 16));
      mx *= sc;
      const float msub = mx == -INFINITY ? 0.f : mx;
      float ls = 0.f;
#pragma unroll
      for (int gi = 0; gi < 2; ++gi) {
        const float p0 = exp2f(fmaf(s[gi][tk][e], sc, -msub)), p1 = exp2f(fmaf(s[gi][tk][e + 2], sc, -msub));
        s[gi][tk][e] = p0; s[gi][tk][e + 2] = p1;
        ls += p0 + p1;
      }
      ls += __shfl_xor_sync(0xffffffff, ls, 4);
      ls += __shfl_xor_sync(0xffffffff, ls, 8);
      ls += __shfl_xor_sync(0xffffffff, ls, 16);
      m_r[tk][e] = mx; l_r[tk][e] = ls;
    }
  float o[2][4][4];
#pragma unroll
  for (int tk = 0; tk < 2; ++tk)
#pragma unroll
    for (int x = 0; x < 4; ++x) o[tk][x][0] = o[tk][x][1] = o[tk][x][2] = o[tk][x][3] = 0.f;
#pragma unroll
  for (int gi = 0; gi < 2; ++gi) {
    const int tb = warp * 32 + gi * 16;
    const uint2 va = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t, g));
    const uint2 vb = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t + 1, g));
    const uint2 vc = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t + 8, g));
    const uint2 vd = *reinterpret_cast<const uint2*>(s_v + sw_v8(tb + 2 * t + 9, g));
    uint32_t vlo[8], vhi[8];
    v_frags(va, vb, vc, vd, vlo, vhi);
#pragma unroll
    for (int tk = 0; tk < 2; ++tk) {
      const uint32_t b0 = movtrans(pack_h2(s[gi][tk][0], s[gi][tk][1]));
      const uint32_t b1 = movtrans(pack_h2(s[gi][tk][2], s[gi][tk][3]));
#pragma unroll
      for (int dmt = 0; dmt < 4; ++dmt) mma_f16(o[tk][dmt], vlo[2 * dmt], vlo[2 * dmt + 1], vhi[2 * dmt], vhi[2 * dmt + 1], b0, b1);
    }
  }
#pragma unroll
  for (int tk = 0; tk < 2; ++tk)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      *reinterpret_cast<float4*>(&e_o[warp][tk * 8 + 2 * t + e][((2 * g) ^ ((t & 1) | ((t & 2) << 1))) * 4]) = make_float4(o[tk][0][e], o[tk][0][e + 2], o[tk][1][e], o[tk][1][e + 2]);
      *reinterpret_cast<float4*>(&e_o[warp][tk * 8 + 2 * t + e][((2 * g + 1) ^ ((t & 1) | ((t & 2) << 1))) * 4]) = make_float4(o[tk][2][e], o[tk][2][e + 2], o[tk][3][e], o[tk][3][e + 2]);
    }
  if (g == 0) {
#pragma unroll
    for (int tk = 0; tk < 2; ++tk) {
      e_m[warp][tk * 8 + 2 * t] = m_r[tk][0]; e_m[warp][tk * 8 + 2 * t + 1] = m_r[tk][1];
      e_l[warp][tk * 8 + 2 * t] = l_r[tk][0]; e_l[warp][tk * 8 + 2 * t + 1] = l_r[tk][1];
    }
  }
  __syncthreads();
  {
    float mx5 = -INFINITY, v5[8];
    if (last && qr >= 8 && qp1 >= lo1) {
      const int da = (tid & 7) * 4;
      const uint32_t qw[2] = {*reinterpret_cast<const uint32_t*>(s_q + qr * 64 + da), *reinterpret_cast<const uint32_t*>(s_q + qr * 64 + 32 + da)};
      const uint32_t kw[2] = {*reinterpret_cast<const uint32_t*>(s_xk + da), *reinterpret_cast<const uint32_t*>(s_xk + 32 + da)};
      const uint32_t vw[2] = {*reinterpret_cast<const uint32_t*>(s_xv + da), *reinterpret_cast<const uint32_t*>(s_xv + 32 + da)};
      float dot = 0.f;
#pragma unroll
      for (int u = 0; u < 2; ++u)
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
          const float2 qf2 = h2f2(e4m3x2_to_h2(qw[u] >> (16 * hh)));
          const float2 kf2 = h2f2(e4m3x2_to_h2(kw[u] >> (16 * hh)));
          const float2 vf2 = h2f2(e4m3x2_to_h2(vw[u] >> (16 * hh)));
          dot += qf2.x * kf2.x + qf2.y * kf2.y;
          v5[4 * u + 2 * hh] = vf2.x; v5[4 * u + 2 * hh + 1] = vf2.y;
        }
      dot += __shfl_xor_sync(0xffffffff, dot, 1);
      dot += __shfl_xor_sync(0xffffffff, dot, 2);
      dot += __shfl_xor_sync(0xffffffff, dot, 4);
      mx5 = dot * sc;
    }
    float M = mx5;
#pragma unroll
    for (int w = 0; w < 4; ++w) M = fmaxf(M, e_m[w][qr]);
    const float Ms = M == -INFINITY ? 0.f : M;
    float Lsum = 0.f, a[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) a[u] = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
      const float wt = exp2f(e_m[w][qr] - Ms);
      Lsum += wt * e_l[w][qr];
      const float4 x0 = *reinterpret_cast<const float4*>(&e_o[w][qr][((tid & 7) ^ (((qr >> 1) & 1) | (qr & 4))) * 4]);
      const float4 x1 = *reinterpret_cast<const float4*>(&e_o[w][qr][(((tid & 7) + 8) ^ (((qr >> 1) & 1) | (qr & 4))) * 4]);
      a[0] += wt * x0.x; a[1] += wt * x0.y; a[2] += wt * x0.z; a[3] += wt * x0.w;
      a[4] += wt * x1.x; a[5] += wt * x1.y; a[6] += wt * x1.z; a[7] += wt * x1.w;
    }
    if (mx5 != -INFINITY) {
      const float wt = exp2f(mx5 - Ms);
      Lsum += wt;
#pragma unroll
      for (int u = 0; u < 8; ++u) a[u] += wt * v5[u];
    }
    const float inv = Lsum > 0.f ? 1.f / Lsum : 0.f;
#pragma unroll
    for (int u = 0; u < 8; ++u) a[u] *= inv;
    const int own = qr % CS, k = qr / CS;
    cluster_wait();
    const uint32_t rbar = mapa_u32(mbar, own);
    const uint32_t ra = mapa_u32((uint32_t)__cvta_generic_to_shared(&s_part[(k * CS + c) * 64 + (tid & 7) * 4]), own);
    st_async_v4(ra, make_float4(a[0], a[1], a[2], a[3]), rbar);
    st_async_v4(ra + 128, make_float4(a[4], a[5], a[6], a[7]), rbar);
    if ((tid & 7) == 0) {
      const uint32_t rl = mapa_u32((uint32_t)__cvta_generic_to_shared(&s_lse[k * CS + c]), own);
      st_async_f32(rl, Lsum > 0.f ? Ms + log2f(Lsum) : -INFINITY, rbar);
    }
  }
  if (orow >= R) return;
  mbar_wait0(mbar);
  {
    const int k = orow / CS;
    const float lse = lane < CS ? s_lse[k * CS + lane] : -INFINITY;
    float M = lse;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffff, M, o2));
    const float Ms = M == -INFINITY ? 0.f : M;
    const float w = lane < CS ? exp2f(lse - Ms) : 0.f;
    const float inv = 1.f / warp_sum(w);
    float a0 = 0.f, a1 = 0.f;
    if (CS == 16) {
      float2 v[16];
#pragma unroll
      for (int s2 = 0; s2 < 16; ++s2) v[s2] = *reinterpret_cast<const float2*>(&s_part[(k * 16 + s2) * 64 + 2 * lane]);
#pragma unroll
      for (int s2 = 0; s2 < 16; ++s2) { const float ws = __shfl_sync(0xffffffff, w, s2); a0 = fmaf(ws, v[s2].x, a0); a1 = fmaf(ws, v[s2].y, a1); }
    } else {
    for (int s2 = 0; s2 < CS; ++s2) {
      const float ws = __shfl_sync(0xffffffff, w, s2);
      const float2 v = *reinterpret_cast<const float2*>(&s_part[(k * CS + s2) * 64 + 2 * lane]);
      a0 += ws * v.x; a1 += ws * v.y;
    }
    }
    finalize<8>(p, b, h >> 1, (j0 + (orow >> 3)) * 16 + (h & 1) * 8 + (orow & 7), lane, a0 * inv, a1 * inv, vscale, g2);
  }
}
template <bool P1>
void launch_swin8p(Params& p, cudaStream_t st) {
  static bool attr = false;
  constexpr int SM = 128 * 128 + 16 * 64 * 4 + 64 + 16384;
  if (!attr) {
    cudaFuncSetAttribute(swin8p_kernel<P1>, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
    cudaFuncSetAttribute(swin8p_kernel<P1>, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
    cudaFuncSetAttribute(swin8p_kernel<P1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    attr = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.S, p.Hkv * 4, p.B);
  cfg.blockDim = dim3(128);
  cfg.dynamicSmemBytes = SM;
  cfg.stream = st;
  cudaLaunchAttribute at[2];
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = muse_pdl(8);
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = p.S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  cudaLaunchKernelEx(&cfg, swin8p_kernel<P1>, p);
}
void launch_swin(Params p, int L, int ntl, void* stream) {
  cudaStream_t st = (cudaStream_t)stream;
  if (L == 8 && p.mode == 16) {
    if (p.page_size == 1) launch_swin8p<true>(p, st); else launch_swin8p<false>(p, st); return; }
  if (p.page_size == 1) {
    if (ntl == 1 && p.B == 1 && p.dbg == 1 && p.Hq == 16 && p.Hkv == 2 && p.window == 2048 && p.S == 16 && p.rope_theta > 0.f) { launch_swin1b(p, st); return; }
    launch_swin1<true, 1>(p, st);
  } else {
    launch_swin1<false, 1>(p, st);
  }
}
void launch_attn(Params p, int L, void* stream) {
  cudaStream_t st = (cudaStream_t)stream;
  if (L == 1) launch<1>(p, p.Hkv / 2, st);
  else launch<8>(p, p.Hkv / 2, st);
}
"""
# o-proj / boundary / small-T pooler-router / routing / sliced unpooler (decc_ow):
# ow_kernel (T 5..32): o-proj + first boundary; W boxes are TMA'd before griddepcontrol.wait, per-token sums red.add'ed into
#   16 replicas with an epoch-parity grid barrier; also zeroes the FP32 pooler / logits accumulators of its T range.
# wk5 (wk_gemm_pr, T 5..8): router hi + lo rows from the interleaved 12-bit pack, red.add into the logits, then each CTA does a
#   release increment of rt_done[0].
# owp_kernel (T <= 4): o-proj + boundary + pooler / router (12-bit pr pack) in one 132-CTA kernel with grid barriers;
#   otl4 tail (routing + pre-expert norm) unless no_tail (T == 1: b1y routes).
# otl4 / otl4e (T 2..32): pre-expert RMSNorm + top-8 routing (one CTA per token); otl4e first acquires rt_done[0] == target
#   (the router programs / CTAs), the last CTA resets the counters.
# ubd2 (T 2..8): sliced unpooler (rows 0..1023, 12-bit) + final boundary, one grid barrier. s68: y rows of a CTA's K half come in by
# cluster-multicast bulk copies (4 CTAs share a half), the K-half sums go one way (st.async + mbarrier), per-CTA norm partials.
_OW_CPP = r"""
int64_t ow_gemm_bd(torch::Tensor wt, torch::Tensor x, torch::Tensor out, torch::Tensor stream,
                   torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w, torch::Tensor new_stream,
                   torch::Tensor accum, torch::Tensor ctr, double eps1, double eps2, torch::Tensor zero);
int64_t ow_uv(torch::Tensor wt, torch::Tensor x, torch::Tensor xuv, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor pre_w, torch::Tensor abuf, torch::Tensor scal, torch::Tensor ctr, torch::Tensor zero);
int64_t otl4r(torch::Tensor pout, torch::Tensor plog, torch::Tensor pe_w, torch::Tensor rbias, torch::Tensor xn,
              torch::Tensor ids, torch::Tensor twt, double peps, torch::Tensor ctr, int64_t target, torch::Tensor ef, torch::Tensor et);
int64_t ubd2(torch::Tensor wp, torch::Tensor wt, double osc, int64_t t0, torch::Tensor y, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
             torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor new_stream, torch::Tensor out, torch::Tensor fbuf,
             torch::Tensor part, torch::Tensor ctr, double eps1, double eps2, std::vector<torch::Tensor> uv);
"""
_OW_CU = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
static int g_x370 = 1;   // s70 x3
typedef unsigned long long u64;
typedef uint32_t u32;
__device__ __forceinline__ u32 ow_smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ow_mbar_init(u64* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(ow_smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void ow_mbar_expect_tx(u64* bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(ow_smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void ow_mbar_wait(u64* bar, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(ow_smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void ow_tma2d(u32 dst, const CUtensorMap* tm, int c0, int c1, u64* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(ow_smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void ow_tma2d_ef(u32 dst, const CUtensorMap* tm, int c0, int c1, u64* bar) {
  unsigned long long pol_; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_));
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(ow_smem_u32(bar)), "l"(pol_) : "memory");
}
__device__ __forceinline__ u64 ow_desc(u32 saddr) {
  u64 d = 0;
  d |= (u64)((saddr & 0x3FFFF) >> 4);
  d |= (u64)1 << 16;
  d |= (u64)(1024 >> 4) << 32;
  d |= (u64)1 << 62;
  return d;
}
template <int NT> struct OwMma;
template <> struct OwMma<8> {
  static __device__ __forceinline__ void mma(float* d, u64 da, u64 db) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "l"(da), "l"(db));
  }
};
template <> struct OwMma<16> {
  static __device__ __forceinline__ void mma(float* d, u64 da, u64 db) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
                 : "l"(da), "l"(db));
  }
};
template <> struct OwMma<32> {
  static __device__ __forceinline__ void mma(float* d, u64 da, u64 db) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
                   "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
                 : "l"(da), "l"(db));
  }
};
struct OwBd {
  const float* stream; const float* alpha; const float* beta; const float* pre_w;
  float* new_stream; float* accum;
  int* ctr; float eps1, eps2;
  float* zp; int zn;   // floats to zero before the grid dependency wait (later GEMMs' FP32 accumulators)
};
#define OW_NCH(nt) ((nt) >= 32 ? 2 : 4)
#define OW_NREP 16
template <int NT, int KB, bool BD>   // BD == true (only names the instance): o-proj + first boundary
__global__ void __launch_bounds__(512, 1)
ow_kernel(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx,
          __nv_bfloat16* __restrict__ out, int M, int N, OwBd bd, const __grid_constant__ CUtensorMap tx3, int x3) {
  constexpr int WB = 64 * 128, XB = NT * 128, NACC = NT / 2, KPW = KB / 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (smem_raw + ((1024u - ((unsigned)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u));
  u64* bars = reinterpret_cast<u64*>(smem);
  const u32 wbase = ow_smem_u32(smem) + 1024, xbase = wbase + KB * WB;
  float* red = reinterpret_cast<float*>(smem + 1024 + KB * WB + KB * XB);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, wg = warp >> 2, wl = warp & 3;
  const int rt = blockIdx.x;
  const int btok = tid >> 4, bcol = rt * 64 + (tid & 15) * 4;
  float4 bs = make_float4(0.f, 0.f, 0.f, 0.f), ba = bs, bb = bs, bw = bs;
  if (btok < M) bs = *reinterpret_cast<const float4*>(bd.stream + (size_t)btok * N + bcol);
  ba = *reinterpret_cast<const float4*>(bd.alpha + bcol);
  bb = *reinterpret_cast<const float4*>(bd.beta + bcol);
  bw = *reinterpret_cast<const float4*>(bd.pre_w + bcol);
  const int epoch = *reinterpret_cast<volatile int*>(bd.ctr) / (int)gridDim.x;
  if (tid == 0) {
    for (int i = 0; i < 4; ++i) ow_mbar_init(&bars[i], 1);
    ow_mbar_init(&bars[4], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    for (int g = 0; g < 4; ++g) {
      ow_mbar_expect_tx(&bars[g], KPW * WB);
      for (int j = 0; j < KPW; ++j) ow_tma2d_ef(wbase + (g * KPW + j) * WB, &tw, 0, (rt * KB + g * KPW + j) * 64, &bars[g]);
    }
  }
  if (bd.zn > 0)
    for (int i = blockIdx.x * 512 + tid; i < bd.zn / 4; i += gridDim.x * 512)
      reinterpret_cast<float4*>(bd.zp)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (BD) {
    float4* nx = reinterpret_cast<float4*>(bd.accum) + ((epoch + 1) & 1) * (OW_NREP * 32);
    for (int i = blockIdx.x * 512 + tid; i < OW_NREP * 32; i += gridDim.x * 512) nx[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  if (tid == 0) {
    ow_mbar_expect_tx(&bars[4], KB * XB);
    if (x3) {   // s70 x3: the whole x tile in one 3-D box {64, NT, KB}
      asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                   :: "r"(xbase), "l"(&tx3), "r"(0), "r"(0), "r"(0), "r"(ow_smem_u32(&bars[4])) : "memory");
    } else {
      for (int j = 0; j < KB; ++j) ow_tma2d(xbase + j * XB, &tx, j * 64, 0, &bars[4]);
    }
  }
  __syncthreads();
  constexpr int NCH = OW_NCH(NT);
  float accs[NCH][NACC];
#pragma unroll
  for (int c = 0; c < NCH; ++c)
#pragma unroll
    for (int q = 0; q < NACC; ++q) accs[c][q] = 0.f;
  ow_mbar_wait(&bars[wg], 0);
  ow_mbar_wait(&bars[4], 0);
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
#pragma unroll
    for (int j = 0; j < KPW; ++j)
      OwMma<NT>::mma(accs[(kk * KPW + j) % NCH], ow_desc(wbase + (wg * KPW + j) * WB + kk * 32), ow_desc(xbase + (wg * KPW + j) * XB + kk * 32));
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  float acc[NACC];
#pragma unroll
  for (int q = 0; q < NACC; ++q) {
    float v = accs[0][q];
#pragma unroll
    for (int c = 1; c < NCH; ++c) v += accs[c][q];
    acc[q] = v;
  }
  const int g = lane >> 2, t4 = lane & 3;
  if (wg > 0) {
    float* r = red + (wg - 1) * 64 * NT;
#pragma unroll
    for (int q = 0; q < NACC; ++q) r[q * 128 + wl * 32 + lane] = acc[q];
  }
  __syncthreads();
  if (wg == 0) {
#pragma unroll
    for (int q = 0; q < NACC; ++q) {
      float v = acc[q];
#pragma unroll
      for (int w2 = 0; w2 < 3; ++w2) v += red[w2 * 64 * NT + q * 128 + wl * 32 + lane];
      acc[q] = v;
    }
  }
  __syncthreads();
  float* at = red;
  if (wg == 0) {
#pragma unroll
    for (int j = 0; j < NT / 8; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int row = wl * 16 + g + ((c & 2) ? 8 : 0), tok = 8 * j + 2 * t4 + (c & 1);
        at[tok * 64 + row] = acc[4 * j + c];
      }
  }
  __syncthreads();
  float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (btok < NT) a4 = *reinterpret_cast<const float4*>(at + btok * 64 + (tid & 15) * 4);
  float p0 = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
  float p1 = ba.x * ba.x * bs.x * bs.x + ba.y * ba.y * bs.y * bs.y + ba.z * ba.z * bs.z * bs.z + ba.w * ba.w * bs.w * bs.w;
  float p2 = ba.x * bb.x * bs.x * a4.x + ba.y * bb.y * bs.y * a4.y + ba.z * bb.z * bs.z * a4.z + ba.w * bb.w * bs.w * a4.w;
  float p3 = bb.x * bb.x * a4.x * a4.x + bb.y * bb.y * a4.y * a4.y + bb.z * bb.z * a4.z * a4.z + bb.w * bb.w * a4.w * a4.w;
#pragma unroll
  for (int o = 8; o; o >>= 1) {
    p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o);
    p2 += __shfl_xor_sync(0xffffffffu, p2, o); p3 += __shfl_xor_sync(0xffffffffu, p3, o);
  }
  if constexpr (!BD) {   // UV: scalar partials (16 replicas), a (fp32) and xuv = [u | v] (bf16); no grid barrier
    if ((tid & 15) == 0 && btok < M)
      asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(bd.accum + ((rt & 15) * 8 + btok) * 4), "f"(p0), "f"(p1), "f"(p2), "f"(p3) : "memory");
    if (btok < M) {
      *reinterpret_cast<float4*>(bd.new_stream + (size_t)btok * N + bcol) = a4;
      __nv_bfloat162 u0 = __floats2bfloat162_rn(bw.x * ba.x * bs.x, bw.y * ba.y * bs.y), u1 = __floats2bfloat162_rn(bw.z * ba.z * bs.z, bw.w * ba.w * bs.w);
      __nv_bfloat162 v0 = __floats2bfloat162_rn(bw.x * bb.x * a4.x, bw.y * bb.y * a4.y), v1 = __floats2bfloat162_rn(bw.z * bb.z * a4.z, bw.w * bb.w * a4.w);
      uint2 uu, vv; uu.x = *reinterpret_cast<u32*>(&u0); uu.y = *reinterpret_cast<u32*>(&u1); vv.x = *reinterpret_cast<u32*>(&v0); vv.y = *reinterpret_cast<u32*>(&v1);
      *reinterpret_cast<uint2*>(out + (size_t)btok * N + bcol) = uu;
      *reinterpret_cast<uint2*>(out + (size_t)(8 + btok) * N + bcol) = vv;
    }
    return;
  }
  float4* reps = reinterpret_cast<float4*>(bd.accum) + (epoch & 1) * (OW_NREP * 32);
  if ((tid & 15) == 0 && btok < M)
    asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(reps + (rt % OW_NREP) * 32 + btok), "f"(p0), "f"(p1), "f"(p2), "f"(p3) : "memory");
  __syncthreads();
  if (tid == 0) {
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(bd.ctr) : "memory");
    const int target = (epoch + 1) * (int)gridDim.x;
    int v;
    do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(bd.ctr) : "memory"); } while (v - target < 0);
  }
  __syncthreads();
  float t0 = 0.f, t1 = 0.f, t2 = 0.f, t3 = 0.f;
  if (btok < M) {
    const float4 v = __ldcg(reps + (tid & 15) * 32 + btok);
    t0 = v.x; t1 = v.y; t2 = v.z; t3 = v.w;
  }
#pragma unroll
  for (int o = 8; o; o >>= 1) {
    t0 += __shfl_xor_sync(0xffffffffu, t0, o); t1 += __shfl_xor_sync(0xffffffffu, t1, o);
    t2 += __shfl_xor_sync(0xffffffffu, t2, o); t3 += __shfl_xor_sync(0xffffffffu, t3, o);
  }
  if (btok < M) {
    const float invH = 1.f / (float)N;
    const float r1 = rsqrtf(t0 * invH + bd.eps1);
    const float ss = fmaxf(t1 + 2.f * r1 * t2 + r1 * r1 * t3, 0.f);
    const float r2 = rsqrtf(ss * invH + bd.eps2);
    float4 ns;
    ns.x = ba.x * bs.x + bb.x * (a4.x * r1); ns.y = ba.y * bs.y + bb.y * (a4.y * r1);
    ns.z = ba.z * bs.z + bb.z * (a4.z * r1); ns.w = ba.w * bs.w + bb.w * (a4.w * r1);
    *reinterpret_cast<float4*>(bd.new_stream + (size_t)btok * N + bcol) = ns;
    __nv_bfloat162 h0 = __floats2bfloat162_rn(ns.x * r2 * bw.x, ns.y * r2 * bw.y);
    __nv_bfloat162 h1 = __floats2bfloat162_rn(ns.z * r2 * bw.z, ns.w * r2 * bw.w);
    uint2 hv; hv.x = *reinterpret_cast<u32*>(&h0); hv.y = *reinterpret_cast<u32*>(&h1);
    *reinterpret_cast<uint2*>(out + (size_t)btok * N + bcol) = hv;
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 g_ow_encode = nullptr;
static void ow_make_map(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_stride_elems, uint32_t box_rows) {
  if (!g_ow_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_ow_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_ow_encode != nullptr, "ow: no cuTensorMapEncodeTiled");
  }
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {row_stride_elems * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_ow_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "ow: tensor map encode failed ", (int)r);
}
template <int NT, int KB, bool BD = true>
static int ow_launch_t(const torch::Tensor& wt, const torch::Tensor& x, torch::Tensor& out, const OwBd& bd) {
  constexpr int N = 8192;
  const int M = x.size(0), K = x.size(1);
  CUtensorMap tw, tx;
  ow_make_map(&tw, wt.data_ptr(), (uint64_t)N * KB, 64, 64, 64);
  ow_make_map(&tx, x.data_ptr(), M, K, x.stride(0), NT);
  CUtensorMap tx3 = tx;
  int x3 = 0;
  if (g_x370 && K == KB * 64 && (x.stride(0) * 2) % 16 == 0) {   // s70 x3
    cuuint64_t dims[3] = {64, (cuuint64_t)M, (cuuint64_t)KB};
    cuuint64_t strides[2] = {(cuuint64_t)x.stride(0) * 2, 128};
    cuuint32_t box[3] = {64, (cuuint32_t)NT, (cuuint32_t)KB};
    cuuint32_t es[3] = {1, 1, 1};
    if (g_ow_encode(&tx3, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(x.data_ptr()), dims, strides, box, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS) x3 = 1;
    else tx3 = tx;
  }
  const int smem = 1024 + 1024 + KB * 64 * 128 + KB * NT * 128 + 3 * 64 * NT * 4;
  auto kern = ow_kernel<NT, KB, BD>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64); cfg.blockDim = dim3(512); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kern, tw, tx, (__nv_bfloat16*)out.data_ptr(), M, N, bd, tx3, x3) == cudaSuccess ? 0 : 4;
}
int64_t ow_uv(torch::Tensor wt, torch::Tensor x, torch::Tensor xuv, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
              torch::Tensor pre_w, torch::Tensor abuf, torch::Tensor scal, torch::Tensor ctr, torch::Tensor zero) {
  const int M = x.size(0);
  if (x.size(1) != 1024 || M > 8 || xuv.size(0) != 16 || xuv.size(1) != 8192 || abuf.numel() < 8 * 8192 || scal.numel() < 16 * 8 * 4) return 1;
  OwBd bd;
  bd.zp = zero.data_ptr<float>(); bd.zn = (int)zero.numel();
  bd.stream = stream.data_ptr<float>(); bd.alpha = alpha.data_ptr<float>(); bd.beta = beta.data_ptr<float>();
  bd.pre_w = pre_w.data_ptr<float>(); bd.new_stream = abuf.data_ptr<float>(); bd.accum = scal.data_ptr<float>();
  bd.ctr = ctr.data_ptr<int>(); bd.eps1 = 0.f; bd.eps2 = 0.f;
  return ow_launch_t<8, 16, false>(wt, x, xuv, bd);
}
int64_t ow_gemm_bd(torch::Tensor wt, torch::Tensor x, torch::Tensor out, torch::Tensor stream,
                   torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w, torch::Tensor new_stream,
                   torch::Tensor accum, torch::Tensor ctr, double eps1, double eps2, torch::Tensor zero) {
  const int M = x.size(0);
  OwBd bd;
  bd.zp = zero.data_ptr<float>(); bd.zn = (int)zero.numel();
  bd.stream = stream.data_ptr<float>(); bd.alpha = alpha.data_ptr<float>(); bd.beta = beta.data_ptr<float>();
  bd.pre_w = pre_w.data_ptr<float>(); bd.new_stream = new_stream.data_ptr<float>(); bd.accum = accum.data_ptr<float>();
  bd.ctr = ctr.data_ptr<int>(); bd.eps1 = (float)eps1; bd.eps2 = (float)eps2;
  if (x.size(1) != 1024) return 1;
  if (M <= 8) return 8;
  if (M <= 16) return ow_launch_t<16, 16>(wt, x, out, bd);
  if (M <= 32) return ow_launch_t<32, 16>(wt, x, out, bd);
  return 9;
}
__device__ __forceinline__ uint4 u_dec8(uint2 L, u32 w, u32 T0) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(T0));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(T0));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    return r;
}
__device__ __forceinline__ void u_dec_chunk(uint4 (&a)[4], u32 cb, u32 tb, u32 T0, int lane) {
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    uint2 L; u32 w;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(L.x), "=r"(L.y) : "r"(cb + kk * 256 + lane * 8));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w) : "r"(cb + 1024 + kk * 128 + lane * 4));
    a[kk] = u_dec8(L, w, T0);
  }
  u32 np;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(np) : "r"(tb));
  for (u32 i = 0; i < np; ++i) {
    u32 pw;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(pw) : "r"(tb + 4 + 4 * i));
    if ((int)(pw & 31) == lane) {
      const u32 f = (pw >> 5) & 15, r = (pw >> 9) & 3, h = (pw >> 11) & 1, v = pw >> 16;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        u32* R = reinterpret_cast<u32*>(&a[kk]);
#pragma unroll
        for (int rr = 0; rr < 4; ++rr)
          if (kk == (int)f && rr == (int)r) R[rr] = h ? ((R[rr] & 0xFFFFu) | (v << 16)) : ((R[rr] & 0xFFFF0000u) | v);
      }
    }
  }
}
__device__ __forceinline__ void u_mma(float* d, const uint4& a, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
struct OtlParams {   // otl4e: pre-expert RMSNorm + top-8 routing after the router programs' release count
  const float* pout; const float* plog; __nv_bfloat16* xn; int* ids; float* tw; const float* pe_w; const float* rbias; float peps;
  int* ctr; int zn; int nmain;
  int* ef; int* et;
};
__global__ void __launch_bounds__(512, 1) otl4e_kernel(OtlParams p) {
  // s42 otp: warps 8..15 route (one expert score per thread, in-warp ranks -> 64 candidates -> top 8), warps 0..7 normalise
  // (each thread = two of the old threads: same per-thread partials, same 16-term warp-sum order -> bit-identical xn)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = blockIdx.x;
  __shared__ float s_red[16];
  __shared__ u32 s_ck[64];
  __shared__ float s_cs[64];
  __shared__ u32 s_sk[8];
  __shared__ float s_ss[8];
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (warp >= 8) {
    const int e = tid - 256;
    const float rb = __ldg(p.rbias + e);
    const int etag = ((*(volatile int*)(p.ef + 1024) + 1) & 0xFFFFFF) << 8;   // ert: MoE generation tag
    int rc = 0;
    if (e == 0) {
      int v;
      while (true) { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p.ctr) : "memory"); if (v >= p.zn) break; __nanosleep(200); }
      rc = atomicAdd(p.ctr + 1, 1);     // read count (after this block's poll); result used at the end
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    const float lg = __ldcg(p.plog + (size_t)t * 256 + e);
    const float sc = 1.f / (1.f + expf(-lg * 0.1767766952966369f));
    const u32 bits = __float_as_uint(sc + rb);
    const u32 ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    const u32 key = (ord & 0xFFFFFF00u) | (u32)(255 - e);
    int cnt = 0;
#pragma unroll
    for (int o = 1; o < 32; ++o) cnt += (__shfl_sync(0xffffffffu, key, (lane + o) & 31) > key) ? 1 : 0;
    if (cnt < 8) { s_ck[(warp - 8) * 8 + cnt] = key; s_cs[(warp - 8) * 8 + cnt] = sc; }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (warp < 10) {
      const int c = e;      // 0..63
      const u32 mk = s_ck[c];
      int r = 0;
#pragma unroll 16
      for (int j = 0; j < 64; ++j) r += (s_ck[j] > mk) ? 1 : 0;
      if (r < 8) { s_sk[r] = mk; s_ss[r] = s_cs[c]; }
      asm volatile("bar.sync 2, 64;" ::: "memory");
      if (warp == 8 && lane < 8) {
        float wsum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) wsum += s_ss[k];
        const int myid = 255 - (int)(s_sk[lane] & 255u);
        const float mysc = s_ss[lane];
        p.ids[t * 8 + lane] = myid; p.tw[t * 8 + lane] = mysc / (wsum + 1e-15f);
        asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(p.et + t * 8 + lane), "r"(etag | myid) : "memory");
      }
      if (e == 0 && rc == (int)gridDim.x - 1) { p.ctr[0] = 0; p.ctr[1] = 0; }   // last reader resets
    }
    return;
  }
  const int fA = tid * 4, fB = 2048 + tid * 4, fC = 1024 + tid * 4, fD = 3072 + tid * 4;
  const float4 pw0 = __ldg(reinterpret_cast<const float4*>(p.pe_w + fA)), pw1 = __ldg(reinterpret_cast<const float4*>(p.pe_w + fB));
  const float4 pw2 = __ldg(reinterpret_cast<const float4*>(p.pe_w + fC)), pw3 = __ldg(reinterpret_cast<const float4*>(p.pe_w + fD));
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  float4 a = __ldcg(reinterpret_cast<const float4*>(p.pout + (size_t)t * p.nmain + fA));
  float4 b = __ldcg(reinterpret_cast<const float4*>(p.pout + (size_t)t * p.nmain + fB));
  float4 c = __ldcg(reinterpret_cast<const float4*>(p.pout + (size_t)t * p.nmain + fC));
  float4 d = __ldcg(reinterpret_cast<const float4*>(p.pout + (size_t)t * p.nmain + fD));
  a.x = __bfloat162float(__float2bfloat16(a.x)); a.y = __bfloat162float(__float2bfloat16(a.y));
  a.z = __bfloat162float(__float2bfloat16(a.z)); a.w = __bfloat162float(__float2bfloat16(a.w));
  b.x = __bfloat162float(__float2bfloat16(b.x)); b.y = __bfloat162float(__float2bfloat16(b.y));
  b.z = __bfloat162float(__float2bfloat16(b.z)); b.w = __bfloat162float(__float2bfloat16(b.w));
  c.x = __bfloat162float(__float2bfloat16(c.x)); c.y = __bfloat162float(__float2bfloat16(c.y));
  c.z = __bfloat162float(__float2bfloat16(c.z)); c.w = __bfloat162float(__float2bfloat16(c.w));
  d.x = __bfloat162float(__float2bfloat16(d.x)); d.y = __bfloat162float(__float2bfloat16(d.y));
  d.z = __bfloat162float(__float2bfloat16(d.z)); d.w = __bfloat162float(__float2bfloat16(d.w));
  float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
  float s2 = c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w + d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); s2 += __shfl_xor_sync(0xffffffffu, s2, o); }
  if (lane == 0) { s_red[warp] = ss; s_red[warp + 8] = s2; }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < 16; ++w) tot += s_red[w];
  const float r = rsqrtf(tot / (float)p.nmain + p.peps);
  __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x * r * pw0.x, a.y * r * pw0.y);
  __nv_bfloat162 h1 = __floats2bfloat162_rn(a.z * r * pw0.z, a.w * r * pw0.w);
  __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x * r * pw1.x, b.y * r * pw1.y);
  __nv_bfloat162 h3 = __floats2bfloat162_rn(b.z * r * pw1.z, b.w * r * pw1.w);
  __nv_bfloat162 h4 = __floats2bfloat162_rn(c.x * r * pw2.x, c.y * r * pw2.y);
  __nv_bfloat162 h5 = __floats2bfloat162_rn(c.z * r * pw2.z, c.w * r * pw2.w);
  __nv_bfloat162 h6 = __floats2bfloat162_rn(d.x * r * pw3.x, d.y * r * pw3.y);
  __nv_bfloat162 h7 = __floats2bfloat162_rn(d.z * r * pw3.z, d.w * r * pw3.w);
  *reinterpret_cast<uint2*>(p.xn + (size_t)t * p.nmain + fA) = make_uint2(*reinterpret_cast<u32*>(&h0), *reinterpret_cast<u32*>(&h1));
  *reinterpret_cast<uint2*>(p.xn + (size_t)t * p.nmain + fB) = make_uint2(*reinterpret_cast<u32*>(&h2), *reinterpret_cast<u32*>(&h3));
  *reinterpret_cast<uint2*>(p.xn + (size_t)t * p.nmain + fC) = make_uint2(*reinterpret_cast<u32*>(&h4), *reinterpret_cast<u32*>(&h5));
  *reinterpret_cast<uint2*>(p.xn + (size_t)t * p.nmain + fD) = make_uint2(*reinterpret_cast<u32*>(&h6), *reinterpret_cast<u32*>(&h7));
}
int64_t otl4r(torch::Tensor pout, torch::Tensor plog, torch::Tensor pe_w, torch::Tensor rbias, torch::Tensor xn,
              torch::Tensor ids, torch::Tensor twt, double peps, torch::Tensor ctr, int64_t target, torch::Tensor ef, torch::Tensor et) {
  const int M = pout.size(0);
  if (pout.size(1) != 4096 || plog.size(1) != 256 || pout.stride(0) != 4096 || plog.stride(0) != 256) return 1;
  OtlParams p = {};
  p.pout = pout.data_ptr<float>(); p.plog = plog.data_ptr<float>(); p.nmain = 4096;
  p.xn = (__nv_bfloat16*)xn.data_ptr(); p.ids = ids.data_ptr<int>(); p.tw = twt.data_ptr<float>();
  p.pe_w = pe_w.data_ptr<float>(); p.rbias = rbias.data_ptr<float>(); p.peps = (float)peps;
  cudaLaunchConfig_t c2 = {};
  c2.gridDim = dim3(M); c2.blockDim = dim3(512); c2.dynamicSmemBytes = 0;
  cudaLaunchAttribute la2[1]; la2[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la2[0].val.programmaticStreamSerializationAllowed = 1;
  c2.stream = at::cuda::getCurrentCUDAStream().stream(); c2.attrs = la2; c2.numAttrs = 1;
  p.ctr = ctr.data_ptr<int>(); p.zn = (int)target; p.ef = ef.data_ptr<int>(); p.et = et.data_ptr<int>();
  return cudaLaunchKernelEx(&c2, otl4e_kernel, p) == cudaSuccess ? 0 : 7;
}
struct Ubd2Params {
  const uint8_t* W; const __nv_bfloat16* Y;
  const uint8_t* WT; float osc; u32 T0;
  const float* stream; const float* alpha; const float* beta; const float* post_w; const float* pre_w;
  float* new_stream; __nv_bfloat16* out; float* fbuf; float* part; int* ctr;
  int T; float eps1, eps2;
  const float* s0; const float* al1; const float* be1; const float* abuf; float* scal; float ueps1, ueps2;
};
__device__ __forceinline__ float ub_r1(const float* scal, int t, float e1) {   // owx-style scalars (16 replicas) -> r1 of token t
  float x = 0.f;
#pragma unroll
  for (int r = 0; r < 16; ++r) x += __ldcg(scal + (r * 8 + t) * 4);
  return rsqrtf(x * (1.f / 8192.f) + e1);
}
__global__ void __launch_bounds__(256, 1) ubd2_kernel(Ubd2Params p) {
  constexpr int H = 8192, K = 4096, CB = 1536, NCH = K / 64;
  extern __shared__ __align__(128) uint8_t smem[];
  u64* bars = reinterpret_cast<u64*>(smem);
  uint8_t* wbuf = smem + 1024;
  uint8_t* tbuf = smem + 1024 + 32 * CB;
  __shared__ __align__(16) float red[8 * 128];
  __shared__ __align__(16) float rv[128];
  __shared__ float sp[4 * 8 * 3];
  __shared__ float4 cpart[8][8];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int c = blockIdx.x, G = gridDim.x, pr = c >> 1, rk = c & 1;
  const int T = p.T;
  if (tid == 0) {
    for (int i = 0; i < 10; ++i) ow_mbar_init(&bars[i], 1);   // s68 ubq: bars[8] = y rows, bars[9] = k half 1 sums (ubq5)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if ((c & 1) == 0) ow_mbar_expect_tx(&bars[9], 512);
    for (int w = 0; w < 8; ++w) {
      ow_mbar_expect_tx(&bars[w], 4 * CB + 4 * 32);
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(ow_smem_u32(wbuf + w * 4 * CB)), "l"(p.W + ((size_t)pr * NCH + rk * 32 + w * 4) * CB), "r"(4 * CB),
                      "r"(ow_smem_u32(&bars[w])) : "memory");
      asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   :: "r"(ow_smem_u32(tbuf + w * 4 * 32)), "l"(p.WT + ((size_t)pr * NCH + rk * 32 + w * 4) * 32), "r"(4 * 32),
                      "r"(ow_smem_u32(&bars[w])) : "memory");
    }
  }
  const int btok = tid >> 5, bcol = c * 64 + lane * 2;
  float2 bs = make_float2(0.f, 0.f);
  if (btok < T) {   // s1 = a1 s0 + b1 r1 a (u / v mode)
    const float r1 = ub_r1(p.scal, btok, p.ueps1);
    const float2 s0 = *reinterpret_cast<const float2*>(p.s0 + (size_t)btok * H + bcol), aa = __ldcg(reinterpret_cast<const float2*>(p.abuf + (size_t)btok * H + bcol));
    const float2 a1 = *reinterpret_cast<const float2*>(p.al1 + bcol), b1 = *reinterpret_cast<const float2*>(p.be1 + bcol);
    bs = make_float2(a1.x * s0.x + b1.x * (aa.x * r1), a1.y * s0.y + b1.y * (aa.y * r1));
  }
  const float2 ba = *reinterpret_cast<const float2*>(p.alpha + bcol);
  const float2 bb = *reinterpret_cast<const float2*>(p.beta + bcol);
  const float2 bw = *reinterpret_cast<const float2*>(p.pre_w + bcol);
  const int frow = tid >> 3, ftok = tid & 7, fcol = pr * 16 + frow;
  float fpw = 0.f, fs = 0.f, fa = 0.f, fb = 0.f;
  if (rk == 0 && tid < 128) {
    fpw = p.post_w[fcol]; fa = p.alpha[fcol]; fb = p.beta[fcol];
    if (ftok < T) fs = p.al1[fcol] * p.s0[(size_t)ftok * H + fcol] + p.be1[fcol] * (__ldcg(p.abuf + (size_t)ftok * H + fcol) * ub_r1(p.scal, ftok, p.ueps1));
  }
  const int epoch = *reinterpret_cast<volatile int*>(p.ctr) / G;
  uint4 wa[4][4];
  __syncthreads();
  {
    ow_mbar_wait(&bars[warp], 0);
    const u32 wb0 = ow_smem_u32(wbuf + warp * 4 * CB), tb0 = ow_smem_u32(tbuf + warp * 4 * 32);
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) u_dec_chunk(wa[ch], wb0 + ch * CB, tb0 + ch * 32, p.T0, lane);
  }
  __syncthreads();
  if (tid == 0) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");   // s68 ubq2: this CTA's weight smem is dead
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (tid == 0) {   // rows t = j (mod 4) of this K half, multicast to the 4 CTAs (ranks rk, rk + 2, rk + 4, rk + 6) of the cluster
    ow_mbar_expect_tx(&bars[8], (u32)T * 4096u);
    const int j = (c & 7) >> 1;
    const unsigned short msk = (unsigned short)(0x55u << rk);
    for (int t = j; t < T; t += 4)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                   :: "r"(ow_smem_u32(wbuf + t * 4112)), "l"(p.Y + (size_t)t * K + rk * 2048), "r"(4096), "r"(ow_smem_u32(&bars[8])), "h"(msk) : "memory");
  }
  {
    const bool xv = g < T;
    ow_mbar_wait(&bars[8], 0);
    const u32 xr = ow_smem_u32(wbuf + (xv ? g : 0) * 4112) + (warp * 256 + 2 * t4) * 2;
    u32 xb[4][8];
#pragma unroll
    for (int ch = 0; ch < 4; ++ch)
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        u32 v0, v1;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v0) : "r"(xr + (ch * 64 + kk * 16) * 2));
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v1) : "r"(xr + (ch * 64 + kk * 16 + 8) * 2));
        xb[ch][2 * kk] = xv ? v0 : 0u;
        xb[ch][2 * kk + 1] = xv ? v1 : 0u;
      }
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) u_mma(acc, wa[ch][kk], xb[ch][2 * kk], xb[ch][2 * kk + 1]);
    }
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[q] *= p.osc;
#pragma unroll
    for (int q = 0; q < 4; ++q) red[warp * 128 + ((q & 2) ? 8 + g : g) * 8 + 2 * t4 + (q & 1)] = acc[q];
  }
  __syncthreads();
  float v = 0.f;
  if (tid < 128) {
#pragma unroll
    for (int w = 0; w < 8; ++w) v += red[w * 128 + tid];
    if (rk == 1) {   // k half 1 -> rank 0's smem (st.async + complete_tx on rank 0's bars[9])
      u32 remote, rbar;
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(ow_smem_u32(&rv[tid])), "r"((int)(c & 6)));
      asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(ow_smem_u32(&bars[9])), "r"((int)(c & 6)));
      asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(remote), "r"(__float_as_uint(v)), "r"(rbar) : "memory");
    }
  }
  if (rk == 0) ow_mbar_wait(&bars[9], 0);
  float P1 = 0.f, P2 = 0.f, P3 = 0.f;
  if (rk == 0 && tid < 128) {
    v += rv[tid];
    float f = 0.f;
    if (ftok < T) {
      f = __bfloat162float(__float2bfloat16(v)) * fpw;
      p.fbuf[ftok * 1024 + fcol] = f;
    }
    P1 = f * f; P2 = fa * fb * fs * f; P3 = fb * fb * f * f;
#pragma unroll
    for (int o = 8; o < 32; o <<= 1) {
      P1 += __shfl_xor_sync(0xffffffffu, P1, o); P2 += __shfl_xor_sync(0xffffffffu, P2, o); P3 += __shfl_xor_sync(0xffffffffu, P3, o);
    }
    if (lane < 8) { sp[(warp * 8 + lane) * 3 + 0] = P1; sp[(warp * 8 + lane) * 3 + 1] = P2; sp[(warp * 8 + lane) * 3 + 2] = P3; }
  }
  float A = ba.x * ba.x * bs.x * bs.x + ba.y * ba.y * bs.y * bs.y;
#pragma unroll
  for (int o = 16; o; o >>= 1) A += __shfl_xor_sync(0xffffffffu, A, o);
  __syncthreads();
  if (lane == 0 && btok < T) {
    float q1 = 0.f, q2 = 0.f, q3 = 0.f;
    if (rk == 0)
#pragma unroll
      for (int w = 0; w < 4; ++w) { q1 += sp[(w * 8 + btok) * 3]; q2 += sp[(w * 8 + btok) * 3 + 1]; q3 += sp[(w * 8 + btok) * 3 + 2]; }
    __stcg(reinterpret_cast<float4*>(p.part) + (size_t)c * 8 + btok, make_float4(A, q1, q2, q3));   // s68 ubq3: per-CTA partials
  }
  __syncthreads();
  if (tid == 0) {
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.ctr) : "memory");
    const int target = (epoch + 1) * G;
    int vv;
    do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(vv) : "l"(p.ctr) : "memory"); } while (vv - target < 0);
  }
  __syncthreads();
  if (c == 0 && tid < 128) reinterpret_cast<float4*>(p.scal)[tid] = make_float4(0.f, 0.f, 0.f, 0.f);   // next call's partials
  if (tid < 8 * 16) {
    const int tk = tid & 7, cl = tid >> 3;
    float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
    if (tk < T && cl < G / 8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float4 y4 = __ldcg(reinterpret_cast<const float4*>(p.part) + (size_t)(cl * 8 + i) * 8 + tk);
        x.x += y4.x; x.y += y4.y; x.z += y4.z; x.w += y4.w;
      }
    }
#pragma unroll
    for (int o = 8; o < 32; o <<= 1) {
      x.x += __shfl_xor_sync(0xffffffffu, x.x, o); x.y += __shfl_xor_sync(0xffffffffu, x.y, o);
      x.z += __shfl_xor_sync(0xffffffffu, x.z, o); x.w += __shfl_xor_sync(0xffffffffu, x.w, o);
    }
    if (lane < 8) reinterpret_cast<float4*>(rv)[warp * 8 + lane] = x;
  }
  __syncthreads();
  if (tid < 8) {
    float4 t = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < 4; ++w) { const float4 x = reinterpret_cast<const float4*>(rv)[w * 8 + tid]; t.x += x.x; t.y += x.y; t.z += x.z; t.w += x.w; }
    reinterpret_cast<float4*>(red)[tid] = t;
  }
  __syncthreads();
  if (btok >= T) return;
  const float4 tot = reinterpret_cast<const float4*>(red)[btok];
  const float invH = 1.f / (float)H;
  const float r1 = rsqrtf(tot.y * invH + p.eps1);
  const float ss = fmaxf(tot.x + 2.f * r1 * tot.z + r1 * r1 * tot.w, 0.f);
  const float r2 = rsqrtf(ss * invH + p.eps2);
  float2 f = make_float2(0.f, 0.f);
  if (bcol < 1024) f = __ldcg(reinterpret_cast<const float2*>(p.fbuf + btok * 1024 + bcol));
  float2 ns;
  ns.x = ba.x * bs.x + bb.x * (f.x * r1); ns.y = ba.y * bs.y + bb.y * (f.y * r1);
  *reinterpret_cast<float2*>(p.new_stream + (size_t)btok * H + bcol) = ns;
  *reinterpret_cast<__nv_bfloat162*>(p.out + (size_t)btok * H + bcol) = __floats2bfloat162_rn(ns.x * r2 * bw.x, ns.y * r2 * bw.y);
}
int64_t ubd2(torch::Tensor wp, torch::Tensor wt, double osc, int64_t t0, torch::Tensor y, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
             torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor new_stream, torch::Tensor out, torch::Tensor fbuf,
             torch::Tensor part, torch::Tensor ctr, double eps1, double eps2, std::vector<torch::Tensor> uv) {
  Ubd2Params p;
  p.ueps1 = (float)eps1; p.ueps2 = (float)eps2;
  if (uv.size() != 5) return 3;
  p.s0 = uv[0].data_ptr<float>(); p.al1 = uv[1].data_ptr<float>(); p.be1 = uv[2].data_ptr<float>(); p.abuf = uv[3].data_ptr<float>(); p.scal = uv[4].data_ptr<float>();
  p.W = (const uint8_t*)wp.data_ptr(); p.Y = (const __nv_bfloat16*)y.data_ptr();
  p.WT = (const uint8_t*)wt.data_ptr(); p.osc = (float)osc; p.T0 = (u32)t0;
  if (wp.numel() < (int64_t)64 * 64 * 1536 || wt.numel() < (int64_t)64 * 64 * 32) return 2;
  p.stream = stream.data_ptr<float>(); p.alpha = alpha.data_ptr<float>(); p.beta = beta.data_ptr<float>();
  p.post_w = post_w.data_ptr<float>(); p.pre_w = pre_w.data_ptr<float>();
  p.new_stream = new_stream.data_ptr<float>(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.fbuf = fbuf.data_ptr<float>(); p.part = part.data_ptr<float>(); p.ctr = ctr.data_ptr<int>();
  p.T = y.size(0); p.eps1 = (float)eps1; p.eps2 = (float)eps2;
  if (p.T > 8 || y.size(1) != 4096 || y.stride(0) != 4096) return 1;
  const int smem = 1024 + 32 * 1536 + 32 * 32;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(ubd2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute at[2];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = 8; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at; cfg.numAttrs = 2;
  return cudaLaunchKernelEx(&cfg, ubd2_kernel, p) == cudaSuccess ? 0 : 4;
}
"""
# wk5 (decc_wk9; host symbols renamed by #define): 12-bit GEMM on the plain packs, FP32 red.add output: qkv T 9..32, pooler T 5..32.
_WK9_CPP = r"""
#define wk_gemm wk_gemm_s9
int64_t wk_gemm(torch::Tensor wp, torch::Tensor wt, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0);
"""
_WK9_CU = r"""
#define wk5 wk5_s9
#define wk_gemm wk_gemm_s9
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
typedef uint32_t u32;
__device__ __forceinline__ u32 wk_smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void wk_mma16816(float* d, const uint4& a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void wk_ldsm_x4(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ uint2 wk_lds64(u32 a) {
    uint2 r; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a)); return r;
}
__device__ __forceinline__ u32 wk_lds32(u32 a) {
    u32 r; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a)); return r;
}
__device__ __forceinline__ void wk_cp_async16(u32 dst, const void* src) {
    unsigned long long pol_; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_)); asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol_) : "memory");
}
__device__ __forceinline__ void wk_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wk_cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 wk_dec8(uint2 L, u32 w, u32 T0) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(T0));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(T0));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    return r;
}
template <int MT, int NW, int D, int NCC, int SC>   // NCC K chunks per CTA, SC K splits (K = NCC * SC * 64)
__global__ void __launch_bounds__((NW + 1) * 32, 1)
wk5(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wp, const uint8_t* __restrict__ wt, float* __restrict__ outp,
    float oscale, u32 T0, int M, float* __restrict__ zp, int zn, int ldo) {
    constexpr int MP = MT * 8;
    constexpr int TN = 16 * NW;
    constexpr int KC = 4, CB = 1536, PPL = CB / 16 / 32;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = (smem_raw + ((1024u - ((unsigned)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u));
    __shared__ uint64_t xbar[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rank = (int)(blockIdx.x % SC), group = (int)(blockIdx.x / SC);
    const int NCT = NCC * SC;
    const int c0 = rank * NCC;
    const int NC = NCC;
    const u32 xs = wk_smem_u32(smem);
    const u32 tails = xs + NC * MP * 128;
    const u32 rings = tails + NW * NC * 32;
    if (threadIdx.x == 0) {
        for (int b = 0; b < NC; b++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(wk_smem_u32(&xbar[b])));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NW) {   // helper warp: zero later GEMMs' accumulators (pre-wait), then issue the x slice after the wait
        if (zn > 0)
            for (int i = blockIdx.x * 32 + lane; i < zn / 4; i += gridDim.x * 32)
                reinterpret_cast<float4*>(zp)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;\n" ::);
        if (lane == 0) {
            for (int b = 0; b < NC; b++) {
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(wk_smem_u32(&xbar[b])), "r"(MP * 128) : "memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(xs + b * MP * 128), "l"(&tx), "r"((c0 + b) * 64), "r"(0), "r"(wk_smem_u32(&xbar[b])) : "memory");
            }
        }
        return;
    }
    const u32 ring = rings + warp * (D * CB);
    const size_t wstream = (size_t)(group * NW + warp) * NCT + c0;
    const uint8_t* wsrc = wp + wstream * CB;
    const u32 mytail = tails + warp * NC * 32;
    for (int p = lane; p < NC * 2; p += 32) wk_cp_async16(mytail + p * 16, wt + wstream * 32 + p * 16);
#pragma unroll
    for (int c = 0; c < D; c++) {
        if (c < NC) {
#pragma unroll
            for (int p = 0; p < PPL; p++) wk_cp_async16(ring + c * CB + (p * 32 + lane) * 16, wsrc + (size_t)c * CB + (p * 32 + lane) * 16);
        }
        wk_cp_commit();
    }
    float acc[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; mt++)
#pragma unroll
        for (int q = 0; q < 4; q++) acc[mt][q] = 0.f;
    const int lq = lane >> 3, lr = lane & 7;
    const int tok4 = (lq >> 1) * 8 + lr, hb = lq & 1;
#pragma unroll 16
    for (int c = 0; c < NC; c++) {
        wk_cp_wait<D - 1>();
        __syncwarp();
        const u32 slot = ring + (c % D) * CB;
        uint4 a[KC];
#pragma unroll
        for (int kk = 0; kk < KC; kk++) a[kk] = wk_dec8(wk_lds64(slot + kk * 256 + lane * 8), wk_lds32(slot + KC * 256 + kk * 128 + lane * 4), T0);
        const u32 npatch = wk_lds32(mytail + c * 32);
        for (u32 i = 0; i < npatch; i++) {
            const u32 pw = wk_lds32(mytail + c * 32 + 4 + 4 * i);
            if ((int)(pw & 31) == lane) {
                const u32 f = (pw >> 5) & 15, r = (pw >> 9) & 3, h = (pw >> 11) & 1, v = pw >> 16;
#pragma unroll
                for (int kk = 0; kk < KC; kk++) {
                    u32* R = reinterpret_cast<u32*>(&a[kk]);
#pragma unroll
                    for (int rr = 0; rr < 4; rr++)
                        if (kk == (int)f && rr == (int)r) R[rr] = h ? ((R[rr] & 0xFFFFu) | (v << 16)) : ((R[rr] & 0xFFFF0000u) | v);
                }
            }
        }
        __syncwarp();
        if (c + D < NC) {
            const uint8_t* src = wsrc + (size_t)(c + D) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) wk_cp_async16(slot + (p * 32 + lane) * 16, src + (p * 32 + lane) * 16);
        }
        wk_cp_commit();
        asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W_%=;\n}" :: "r"(wk_smem_u32(&xbar[c])) : "memory");
        const u32 xbase = xs + c * (MP * 128);
#pragma unroll
        for (int kk = 0; kk < KC; kk++) {
            const int ch = (kk << 1) | hb;
#pragma unroll
            for (int mp = 0; mp < MT / 2; mp++) {
                u32 b[4];
                const int tk = tok4 + mp * 16;
                wk_ldsm_x4(b, xbase + tk * 128 + ((ch ^ (tk & 7)) << 4));
                wk_mma16816(acc[2 * mp], a[kk], b[0], b[1]);
                wk_mma16816(acc[2 * mp + 1], a[kk], b[2], b[3]);
            }
        }
    }
    wk_cp_wait<0>();
    __syncwarp();
    float* tile = reinterpret_cast<float*>(smem + (ring - xs));
    {
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int rl = g + (q >> 1) * 8, tok = mt * 8 + 2 * t4 + (q & 1);
                tile[tok * 16 + rl] = acc[mt][q];
            }
    }
    __syncwarp();
    const int row0 = group * TN + warp * 16;
    for (int e = lane; e < M * 4; e += 32) {
        const int tok = e >> 2, c4 = e & 3;
        const float* src = tile + tok * 16 + c4 * 4;
        float* p = outp + (size_t)tok * ldo + row0 + c4 * 4;
        asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(src[0] * oscale), "f"(src[1] * oscale),
                     "f"(src[2] * oscale), "f"(src[3] * oscale) : "memory");
    }
}
static PFN_cuTensorMapEncodeTiled_v12000 g_wk_encode = nullptr;
static void wk_make_map(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
    if (!g_wk_encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_wk_encode, cudaEnableDefault, &q);
        TORCH_CHECK(g_wk_encode != nullptr, "wk5: no cuTensorMapEncodeTiled");
    }
    cuuint64_t dims[2] = {cols, rows};
    cuuint64_t strides[1] = {cols * 2};
    cuuint32_t box[2] = {64, box_rows};
    cuuint32_t es[2] = {1, 1};
    CUresult r = g_wk_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wk5: tensor map encode failed ", (int)r);
}
template <int MT>
static int wk_launch(const torch::Tensor& wp, const torch::Tensor& wt, const torch::Tensor& x, torch::Tensor& out, double oscale, int64_t t0) {
    constexpr int NW = 16, D = 2, NCC = 16, SC = 8;   // s27 lean pooler: K 8192 = 16 chunks x 8 splits
    const int M = x.size(0), Kx = x.size(1), N = out.size(1);
    constexpr int MP = MT * 8, TN = 16 * NW, CB = 1536, NCT = NCC * SC;
    if (!(Kx == NCT * 64 && N % TN == 0 && M <= MP)) return 1;
    if (wp.numel() != (int64_t)(N / 16) * NCT * CB) return 2;
    static_assert(MP * 16 * 4 <= D * CB, "wk5: epilogue tile");
    constexpr int smem = 1024 + NCC * MP * 128 + NW * NCC * 32 + NW * D * CB;
    static_assert(smem <= 232448 - 1024, "wk5: smem");
    CUtensorMap tx;
    wk_make_map(&tx, x.data_ptr(), M, Kx, MP);
    auto kern = wk5<MT, NW, D, NCC, SC>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    const int G = (N / TN) * SC;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(G); cfg.blockDim = dim3((NW + 1) * 32); cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kern, tx, (const uint8_t*)wp.data_ptr(), (const uint8_t*)wt.data_ptr(), out.data_ptr<float>(),
        (float)oscale, (u32)t0, M, (float*)nullptr, 0, (int)out.stride(0));
    return e == cudaSuccess ? 0 : 5;
}
int64_t wk_gemm(torch::Tensor wp, torch::Tensor wt, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0) {
    const int M = x.size(0);
    if (M <= 8 || M > 32) return 8;
    return M <= 16 ? wk_launch<2>(wp, wt, x, out, oscale, t0) : wk_launch<4>(wp, wt, x, out, oscale, t0);
}
"""
# wx (decc_wx): qkv_gate at T <= 8 from the 12-bit pack; FP32 partials + last-arriver reduction (ws / cnt), plain stores.
_WX_CPP = r"""
void wx_gemm_l(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, torch::Tensor ws, torch::Tensor cnt);
"""
_WX_CU = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
namespace wxl {
typedef uint32_t u32;
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mma16816(float* d, const uint4& a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x2(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ uint2 lds64(u32 a) {
    uint2 r; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a)); return r;
}
__device__ __forceinline__ u32 lds32(u32 a) {
    u32 r; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a)); return r;
}
__device__ __forceinline__ void cp_async16(u32 dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 dec8(uint2 L, u32 w, u32 T0) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(T0));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(T0));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    return r;
}
__device__ __forceinline__ void mbar_wait0(u32 bar) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W_%=;\n}" :: "r"(bar) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 g_encx = nullptr;
static void make_mapx(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t nb) {
    if (!g_encx) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encx, cudaEnableDefault, &q);
        TORCH_CHECK(g_encx != nullptr, "wx: no cuTensorMapEncodeTiled");
    }
    cuuint64_t dims[3] = {64, rows, cols / 64};
    cuuint64_t strides[2] = {cols * 2, 128};
    cuuint32_t box[3] = {64, box_rows, nb};
    cuuint32_t es[3] = {1, 1, 1};
    CUresult r = g_encx(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wx: tensor map encode failed ", (int)r);
}
#define EXC_LIST_PASS(XADDR, PCS)                                                                                       \
    {                                                                                                                   \
        const u32 hdr = plh;                                                                                            \
        const int maxrun = (int)(hdr >> 24);                                                                            \
        _Pragma("unroll") for (int t = 0; t < 8; t++) asm volatile("st.shared.f32 [%0], %1;" :: "r"(PCS(t, lane)), "f"(0.f) : "memory"); \
        __syncwarp();                                                                                                   \
        _Pragma("unroll") for (int p = 0; p < 2; p++) {                                                                 \
            const int n = (int)((hdr >> (8 * p)) & 255u);                                                               \
            if (n == 0) continue;                                                                                       \
            const u32 A = plA[p], V = plV[p];                                                                           \
            const bool valid = lane < n;                                                                                \
            const int k = (int)(A & 0xFFFFu), row = valid ? (int)(A >> 16) : 1000 + lane;                               \
            const float ev = __uint_as_float(V << 16), dv = __uint_as_float((((V >> 15) << 15) | (Bb << 8)) << 16);     \
            float pv[8], ac[8];                                                                                         \
            _Pragma("unroll") for (int t = 0; t < 8; t++) {                                                             \
                pv[t] = 0.f;                                                                                            \
                if (valid && t < M) {                                                                                   \
                    u32 hv; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(hv) : "r"(XADDR(k, t)));                      \
                    const float xv = __uint_as_float(hv << 16);                                                         \
                    const float dx = dv * xv;                                                                           \
                    pv[t] = fmaf(ev, xv, -dx);                                                                          \
                }                                                                                                       \
                ac[t] = pv[t];                                                                                          \
            }                                                                                                           \
            for (int s2 = 1; s2 < maxrun; s2++) {                                                                       \
                const int rs = __shfl_down_sync(0xffffffffu, row, s2);                                                  \
                const bool same = (lane + s2 < 32) && rs == row;                                                        \
                _Pragma("unroll") for (int t = 0; t < 8; t++) { const float q = __shfl_down_sync(0xffffffffu, pv[t], s2); if (same) ac[t] += q; } \
            }                                                                                                           \
            const int ru = __shfl_up_sync(0xffffffffu, row, 1);                                                         \
            if (valid && (lane == 0 || ru != row)) {                                                                    \
                _Pragma("unroll") for (int t = 0; t < 8; t++) if (t < M) asm volatile("st.shared.f32 [%0], %1;" :: "r"(PCS(t, row)), "f"(ac[t]) : "memory"); \
            }                                                                                                           \
        }                                                                                                               \
        __syncwarp();                                                                                                   \
    }


// s26 lean wxn stream (bf16_s30g1 idea): fully unrolled per-warp loop, compile-time ring slots and source offsets, one x
// wait for the main chunks (all in x box `warp`), the remainder chunk (HX) first into its own accumulator.
template <int MT, bool HX, int CPW, int D, int NS, int SLOT, int XB>
__device__ __forceinline__ void wxn_lean(const uint8_t* msrc, const uint8_t* xsrc, u32 ring, u32 xs, int warp, int lane, int xc,
                                         u32 xbar0, u32 xdone, float (*xslot_w)[16], u32 T0, float* acc) {
    constexpr int L = CPW + (HX ? 1 : 0), CB = 1536, KC = 4;
    const int lr = lane & 7, hb = (lane >> 3) & 1, g4 = lane >> 2, t4 = lane & 3;
    u32 xo[KC];
#pragma unroll
    for (int kk = 0; kk < KC; kk++) xo[kk] = xs + lr * 128 + (((((kk << 1) | hb)) ^ lr) << 4);
    const u32 rl = ring + lane * 16;
    float ax[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < L; i++) {
        cp_wait<D - 1>();
        __syncwarp();
        if (i + D < L) {
            const uint8_t* src = (HX && i + D == 0) ? xsrc : msrc + (i + D - (HX ? 1 : 0)) * CB;
            const u32 dst = rl + ((i + D) % NS) * SLOT;
#pragma unroll
            for (int p = 0; p < 3; p++) cp_async16(dst + p * 512, src + p * 512);
        }
        cp_commit();
        const u32 sl = ring + (i % NS) * SLOT;
        uint4 a[KC];
#pragma unroll
        for (int kk = 0; kk < KC; kk++) a[kk] = dec8(lds64(sl + kk * 256 + lane * 8), lds32(sl + KC * 256 + kk * 128 + lane * 4), T0);
        const bool rem = HX && i == 0;
        if (rem) mbar_wait0(xbar0 + (u32)(xc / XB) * 8u);
        if (i == (HX ? 1 : 0)) mbar_wait0(xbar0 + (u32)warp * 8u);
        const int c = rem ? xc : warp * CPW + i - (HX ? 1 : 0);
        float* ac = rem ? ax : acc;
#pragma unroll
        for (int kk = 0; kk < KC; kk++) {
            u32 bb[2];
            if (MT == 8) ldsm_x2(bb, xo[kk] + (u32)c * 1024u);
            else ldsm_x2(bb, xs + (u32)c * 128u + ((((kk << 1) | hb) ^ (c & 7)) << 4));   // M == 1: every lane reads token 0's row
            mma16816(ac, a[kk], bb[0], bb[1]);
        }
        if (rem) {
#pragma unroll
            for (int q = 0; q < 4; q++) xslot_w[2 * t4 + (q & 1)][g4 + (q >> 1) * 8] = ax[q];
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(xdone) : "memory");
        }
    }
}
template <int NW, int D, int NCT, int G, int NE, int MM>   // MM: compile-time token count (1 / 8: lean stream) or 0 (generic, M 2..7)
__global__ void __launch_bounds__((NW + 1) * 32, 1)
wxn(const uint8_t* __restrict__ wp, const uint8_t* __restrict__ pl_, float* __restrict__ outp,
   float oscale, u32 T0, int Mrt, float* __restrict__ wsg, int* __restrict__ cnt, const __grid_constant__ CUtensorMap tx) {   // tensor map last
    const int M = MM ? MM : Mrt;
    constexpr int KC = 4, CB = 1536, PPL = CB / 16 / 32, NS = D + 1;
    constexpr int SLOT = CB;
    constexpr int SPL = G / NE, CPW = NCT / NW, XB = CPW, NXB = NCT / XB, N = (G + NE) * 16;
    static_assert(SPL * NE == G && CPW * NW == NCT, "geometry");
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem_raw) + 1023) & ~(uintptr_t)1023);
    __shared__ uint64_t xbar[NXB];
    __shared__ uint64_t xdone;
    __shared__ float xslot[NW][8][16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int BR = M;
    const int b = blockIdx.x, e = b / SPL, s = b - e * SPL;
    const int xs0 = NCT * s / SPL, nxe = NCT * (s + 1) / SPL - xs0;     // this CTA's remainder chunks
    const u32 xs = smem_u32(smem);                                     // [NCT][BR][128 B] + pad
    const int XBYTES = (NCT * BR * 128 + 1024 + 1023) & ~1023;
    const u32 tails = xs + XBYTES;                                     // [NW][CPW + 1][32 B] (unused space)
    const u32 rings = tails + 1024;                                    // [NW][NS][SLOT]
    float (*pcs)[32] = reinterpret_cast<float (*)[32]>(smem + XBYTES); // [8][32] exception sums
    if (warp < NW) {   // early start: the W prologue goes out before the barrier init
        const bool hx = warp < nxe;
        const u32 ring = rings + warp * (NS * SLOT);
        const size_t mstream = (size_t)b * NCT + warp * CPW, xstream = (size_t)(G + e) * NCT + xs0 + warp;
#pragma unroll
        for (int i = 0; i < D; i++) {
            const uint8_t* src = wp + ((hx && i == 0) ? xstream : mstream + (i - (hx ? 1 : 0))) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) cp_async16(ring + i * SLOT + (p * 32 + lane) * 16, src + (p * 32 + lane) * 16);
            cp_commit();
        }
    }
    if (threadIdx.x == NW * 32) {
        for (int q = 0; q < NXB; q++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(smem_u32(&xbar[q])));
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(&xdone)), "r"(NW));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        // x boxes: the ones holding this CTA's remainder chunks first, then the rest in order
        const int fb = xs0 / XB, lb = (xs0 + nxe - 1) / XB;
        for (int q0 = 0; q0 < NXB + (lb - fb + 1); q0++) {
            const int q = q0 <= lb - fb ? fb + q0 : q0 - (lb - fb + 1);
            if (q0 > lb - fb && q >= fb && q <= lb) continue;
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(&xbar[q])), "r"(BR * XB * 128) : "memory");
            asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                         :: "r"(xs + q * XB * BR * 128), "l"(&tx), "r"(0), "r"(0), "r"(q * XB), "r"(smem_u32(&xbar[q])) : "memory");
        }
    }
    __syncthreads();
    u32 plh = 0, plA[2] = {0u, 0u}, plV[2] = {0u, 0u};
    if (warp == NW) {
        const u32* pl = reinterpret_cast<const u32*>(pl_) + (size_t)b * 160;
        {
            plh = __ldg(pl);
#pragma unroll
            for (int p = 0; p < 2; p++) { plA[p] = __ldg(pl + 32 + 64 * p + lane); plV[p] = __ldg(pl + 64 + 64 * p + lane); }
        }
        {   // this CTA's exceptions -> pcs[t][row]
            const u32 Bb = T0 & 0xFFu;
            for (int q = 0; q < NXB; q++) mbar_wait0(smem_u32(&xbar[q]));
#define XADDR(k, t) (xs + ((k >> 6) * BR + (t)) * 128 + (((((k) & 63) >> 3) ^ ((((k) >> 6) * BR + (t)) & 7)) << 4) + ((k) & 7) * 2)
#define PCS(t, r) smem_u32(&pcs[t][r])
            EXC_LIST_PASS(XADDR, PCS)
#undef XADDR
#undef PCS
        }
        {   // remainder rows: partial -> wsg slot, the last of the SPL CTAs sums the slots in order (fp32) and stores bf16
            mbar_wait0(smem_u32(&xdone));
            const int slotid = e * SPL + s;
            for (int q = lane; q < 16 * M; q += 32) {
                const int r = q & 15, tok = q >> 4;
                float a = 0.f;
                for (int w = 0; w < nxe; w++) a += xslot[w][tok][r];
                a += pcs[tok][16 + r];
                wsg[(size_t)slotid * 256 + tok * 16 + r] = a;
            }
            __syncwarp();
            int last = 0;
            if (lane == 0) { int old; asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(cnt + e) : "memory"); last = old == SPL - 1; }
            last = __shfl_sync(0xffffffffu, last, 0);
            if (last) {
                // 4 rows x M tok per float4; lane handles float4 q = lane, lane + 32 (M <= 16 -> <= 64 float4); all SPL loads in flight
#pragma unroll
                for (int h = 0; h < 2; h++) {
                    const int q = lane + 32 * h;
                    if (q < 4 * M) {
                        const int tok = q >> 2, r4 = (q & 3) * 4;
                        float4 v[SPL];
#pragma unroll
                        for (int t = 0; t < SPL; t++) v[t] = __ldcg(reinterpret_cast<const float4*>(wsg + (size_t)(e * SPL + t) * 256 + tok * 16 + r4));
                        float4 a = v[0];
#pragma unroll
                        for (int t = 1; t < SPL; t++) { a.x += v[t].x; a.y += v[t].y; a.z += v[t].z; a.w += v[t].w; }
                        *reinterpret_cast<float4*>(outp + (size_t)tok * N + (G + e) * 16 + r4) = make_float4(a.x * oscale, a.y * oscale, a.z * oscale, a.w * oscale);
                    }
                }
                __syncwarp();
                if (lane == 0) cnt[e] = 0;
            }
        }
    } else if constexpr (MM != 0) {   // s26 lean stream
        const bool hx = warp < nxe;
        const int mc0 = warp * CPW;
        const u32 ring = rings + warp * (NS * SLOT);
        const uint8_t* msrc = wp + ((size_t)b * NCT + mc0) * CB + lane * 16;
        const uint8_t* xsrc = wp + ((size_t)(G + e) * NCT + xs0 + warp) * CB + lane * 16;
        const int g4 = lane >> 2, t4 = lane & 3;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        const u32 xb0 = smem_u32(&xbar[0]), xdn = smem_u32(&xdone);
        if (!hx) {
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(xdn) : "memory");
        }
        if constexpr (MM == 8) {
            if (hx) wxn_lean<8, true, CPW, D, NS, SLOT, XB>(msrc, xsrc, ring, xs, warp, lane, xs0 + warp, xb0, xdn, xslot[warp], T0, acc);
            else wxn_lean<8, false, CPW, D, NS, SLOT, XB>(msrc, xsrc, ring, xs, warp, lane, 0, xb0, xdn, xslot[warp], T0, acc);
        } else {
            if (hx) wxn_lean<1, true, CPW, D, NS, SLOT, XB>(msrc, xsrc, ring, xs, warp, lane, xs0 + warp, xb0, xdn, xslot[warp], T0, acc);
            else wxn_lean<1, false, CPW, D, NS, SLOT, XB>(msrc, xsrc, ring, xs, warp, lane, 0, xb0, xdn, xslot[warp], T0, acc);
        }
        cp_wait<0>();
        __syncwarp();
        float* tile = reinterpret_cast<float*>(smem + (ring - xs));    // [8 tok][16 rows]
#pragma unroll
        for (int q = 0; q < 4; q++) tile[(2 * t4 + (q & 1)) * 16 + g4 + (q >> 1) * 8] = acc[q];
    } else {   // generic stream (M 2..7)
        const bool hx = warp < nxe;
        const int L = CPW + (hx ? 1 : 0);
        const int mc0 = warp * CPW;
        const u32 ring = rings + warp * (NS * SLOT);
        const size_t mstream = (size_t)b * NCT + mc0;                    // main chunks (contiguous)
        const size_t xstream = (size_t)(G + e) * NCT + xs0 + warp;       // my remainder chunk
        auto kchunk = [&](int i) -> int { return (hx && i == 0) ? xs0 + warp : mc0 + i - (hx ? 1 : 0); };
        auto csrc = [&](int i) -> const uint8_t* { return wp + ((hx && i == 0) ? xstream : mstream + (i - (hx ? 1 : 0))) * CB; };
        float acc[1][4];
#pragma unroll
        for (int q = 0; q < 4; q++) acc[0][q] = 0.f;
        const int lr = lane & 7, hb = (lane >> 3) & 1;
        const int g4 = lane >> 2, t4 = lane & 3;
        u32 xseen = 0;
        if (!hx) {
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&xdone)) : "memory");
        }
        for (int i = 0; i < L; i++) {
            cp_wait<D - 1>();
            __syncwarp();
            const u32 slot = ring + (i % NS) * SLOT;
            if (i + D < L) {
                const uint8_t* src = csrc(i + D);
                const u32 nslot = ring + ((i + D) % NS) * SLOT;
#pragma unroll
                for (int p = 0; p < PPL; p++) cp_async16(nslot + (p * 32 + lane) * 16, src + (p * 32 + lane) * 16);
            }
            cp_commit();
            const int c = kchunk(i);   // K chunk (x column block)
            uint4 a[KC];
#pragma unroll
            for (int kk = 0; kk < KC; kk++) a[kk] = dec8(lds64(slot + kk * 256 + lane * 8), lds32(slot + KC * 256 + kk * 128 + lane * 4), T0);
            const int xb = c / XB;
            if (!(xseen & (1u << xb))) { mbar_wait0(smem_u32(&xbar[xb])); xseen |= 1u << xb; }
#pragma unroll
            for (int kk = 0; kk < KC; kk++) {
                const int ch = (kk << 1) | hb;
                u32 bb[2];
                const int row = c * BR + lr;
                ldsm_x2(bb, xs + row * 128 + ((ch ^ (row & 7)) << 4));
                mma16816(acc[0], a[kk], bb[0], bb[1]);
            }
            if (hx && i == 0) {   // remainder chunk done: park its partial for the helper
#pragma unroll
                for (int q = 0; q < 4; q++) { xslot[warp][2 * t4 + (q & 1)][g4 + (q >> 1) * 8] = acc[0][q]; acc[0][q] = 0.f; }
                __syncwarp();
                if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(&xdone)) : "memory");
            }
        }
        cp_wait<0>();
        __syncwarp();
        float* tile = reinterpret_cast<float*>(smem + (ring - xs));    // [8 tok][16 rows]
#pragma unroll
        for (int q = 0; q < 4; q++) tile[(2 * t4 + (q & 1)) * 16 + g4 + (q >> 1) * 8] = acc[0][q];
    }
    __syncthreads();
    const float* tiles = reinterpret_cast<const float*>(smem + (rings - xs));
    {   // s26: thread = (tok, row pair), same per-output order (warps ascending, then the exception sums)
        for (int q = threadIdx.x; q < M * 8; q += (NW + 1) * 32) {
            const int tok = q >> 3, r2 = (q & 7) * 2;
            float s0 = 0.f, s1 = 0.f;
#pragma unroll
            for (int w = 0; w < NW; w++) {
                const float2 u = *reinterpret_cast<const float2*>(tiles + (size_t)w * (NS * SLOT / 4) + tok * 16 + r2);
                s0 += u.x; s1 += u.y;
            }
            s0 += pcs[tok][r2]; s1 += pcs[tok][r2 + 1];
            *reinterpret_cast<float2*>(outp + (size_t)tok * N + b * 16 + r2) = make_float2(s0 * oscale, s1 * oscale);
        }
    }
}

static void launchl(const torch::Tensor& wp, const torch::Tensor& pl, const torch::Tensor& x, torch::Tensor& out, double oscale, int64_t t0,
                    torch::Tensor& ws, torch::Tensor& cnt) {
    constexpr int NW = 16, D = 2, NCT = 128, G = 132, NE = 12;
    constexpr int CB = 1536, NS = D + 1, CPW = NCT / NW, SLOT = CB, TAILB = 1024;
    const int M = x.size(0), Kx = x.size(1);
    TORCH_CHECK(Kx == NCT * 64 && out.size(1) == (G + NE) * 16 && M >= 1 && M <= 8 && x.stride(0) == Kx, "wxn: shape");
    TORCH_CHECK(wp.numel() == (int64_t)(G + NE) * NCT * CB && ws.numel() >= G * 256 && cnt.numel() >= NE && pl.numel() >= G * 160, "wxn: buffers");
    const int XBYTES = (NCT * M * 128 + 1024 + 1023) & ~1023;
    const int smem = 1024 + XBYTES + TAILB + NW * NS * SLOT;
    TORCH_CHECK(smem <= 232448 - 16 * 1024, "wxn: smem ", smem);
    CUtensorMap tx;
    make_mapx(&tx, x.data_ptr(), M, Kx, M, CPW);
    auto kern = M == 1 ? wxn<NW, D, NCT, G, NE, 1> : M == 8 ? wxn<NW, D, NCT, G, NE, 8> : wxn<NW, D, NCT, G, NE, 0>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(G); cfg.blockDim = dim3((NW + 1) * 32); cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)wp.data_ptr(), (const uint8_t*)pl.data_ptr(),
        out.data_ptr<float>(), (float)oscale, (u32)t0, M, ws.data_ptr<float>(), cnt.data_ptr<int>(), tx);
    TORCH_CHECK(err == cudaSuccess, "wxn launch: ", cudaGetErrorString(err));
}
}
void wx_gemm_l(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, torch::Tensor ws, torch::Tensor cnt) {
    TORCH_CHECK(x.size(0) <= 8 && out.scalar_type() == torch::kFloat32 && out.stride(0) == 2304, "wxn: m > 8 / out");
    wxl::launchl(wp, pl, x, out, oscale, t0, ws, cnt);
}
"""
# w13 (s25b_w13): bf16_clean wk13y for the qkv at T 9..32 (FP32 out, PDL)
_W13_CPP = r"""
void w13_gemm(torch::Tensor wp, torch::Tensor wt, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, double fxs, bool list);
void w13_poolr_uv(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, double fxs,
               torch::Tensor rwp, torch::Tensor rwt, torch::Tensor plog, torch::Tensor rtc, int64_t t0h, int64_t t0l, double osh, double osl,
               torch::Tensor scal, int64_t mr, double e1, double e2);
"""
_W13_CU = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
typedef unsigned long long u64;
typedef uint32_t u32;

// ---- 12-bit pack format (see _pack12 in Python) ---------------------------------------------------------------------
// One chunk = 16 rows x 64 k = 1536 B: [4 fragments][32 lanes][8 low bytes] then [4 fragments][32 lanes][u32 code word].
// Code word: 3-bit exponent offset of element e in nibble e, signs of elements 0..3 at bits 7,15,23,31 and 4..7 at 3,11,19,27.
// The decoded value is bf16(sign | base + off3 | low byte) = the weight times an exact power of two (oscale undoes it).
// Weights outside the 16-binade window are exceptions: per-chunk patch tails (32 B: count + up to 7 patch words
// lane | frag << 5 | reg << 9 | half << 11 | bf16 << 16) or per-CTA exception lists (Python _exc_list / _pl_block).

__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mma16816(float* d, const uint4& a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x2(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ uint2 lds64(u32 a) { uint2 r; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a)); return r; }
__device__ __forceinline__ u32 lds32(u32 a) { u32 r; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a)); return r; }
__device__ __forceinline__ void cp_async16(u32 dst, const void* src) { unsigned long long pol_; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_)); asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol_) : "memory"); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ void mbar_init(u32 bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(u32 bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_wait(u32 bar, u32 parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma3d(u32 dst, const CUtensorMap* tm, int c2, u32 bar) {
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
                 :: "r"(dst), "l"(tm), "r"(0), "r"(0), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ u64 desc_sw128(u32 saddr) {
    u64 d = 0;
    d |= (u64)((saddr & 0x3FFFF) >> 4);
    d |= (u64)1 << 16;
    d |= (u64)(1024 >> 4) << 32;
    d |= (u64)1 << 62;
    return d;
}
// register-A wgmma m64nNk16 (A = decoded weight fragments, B = x tile in smem)
template <int NT> struct Wg;
template <> struct Wg<16> { static __device__ __forceinline__ void mma(float* d, const uint4& a, u64 db, int scale_d) { asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %13, 0;\nwgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(scale_d)); } };
template <> struct Wg<32> { static __device__ __forceinline__ void mma(float* d, const uint4& a, u64 db, int scale_d) { asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\nwgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(scale_d)); } };
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }

// 8 weights: L = low bytes of elements 0..7, w = code word, T0 = base exponent byte replicated (base is a multiple of 8)
__device__ __forceinline__ uint4 dec8(uint2 L, u32 w, u32 T0) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(T0));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(T0));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    return r;
}

static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
// x [rows, cols] bf16 as a 3D map {64, rows, cols / 64}: box = nb chunks of [box_rows tokens][128 B], 128B swizzle
static void make_map3d(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t nb) {
    if (!g_encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
        TORCH_CHECK(g_encode != nullptr, "pack12: no cuTensorMapEncodeTiled");
    }
    cuuint64_t dims[3] = {64, rows, cols / 64};
    cuuint64_t strides[2] = {cols * 2, 128};
    cuuint32_t box[3] = {64, box_rows, nb};
    cuuint32_t es[3] = {1, 1, 1};
    CUresult r = g_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "pack12: tensor map encode failed ", (int)r);
}

// wk13y: m 9..32 (qkv_gate, pooler m >= 8, unpooler). A cluster of CL CTAs owns one 64-row block (4 row groups of 16) x
// full K; rank r takes K chunks [NCT*r/CL, NCT*(r+1)/CL), split again over KS = 4 warpgroups. Each warp streams its 16 rows
// through a private D+1-slot cp.async ring, decodes to register A fragments and runs wgmma m64nNTOKk16 against x, which a
// producer warp streams per K slice through an XR-slot ring of XC-chunk 3D TMA boxes ([XC][NTOK tok][128 B], swizzled).
// 4 patch-helper warps (one per K slice) follow that slice's x boxes and add the exceptions' exact (e - d) * x as two-level
// int32 fixed point (red.shared.add.u32; exact for power-of-two probe rows): LIST = per-(CTA, slice) exception list,
// else the chunks' patch tails. Epilogue: KS partials summed in smem (fp32) + corrections; for CL > 1 a reduce-scatter
// (st.async of fp32 partials into the owning rank's smem), then one bf16 rounding.
template <int NTOK, int CL, int XR, bool LIST, int RT, int NCM, int NCMIN>
__global__ void __launch_bounds__(4 * 128 + 32 + 128, 1)
wk13y(const uint8_t* __restrict__ wp, const uint8_t* __restrict__ wt, float* __restrict__ outp,
     float oscale, u32 T0, u32 T1_unused, int M, int N, int Kx, int NBX, float fxs,
     const uint8_t* __restrict__ rwp, const uint8_t* __restrict__ rwt, float* __restrict__ plog, int* __restrict__ rtc,
     u32 rT0hi, u32 rT0lo, float roshi, float roslo, const float* __restrict__ uvs, float ue1, float ue2,
     const __grid_constant__ CUtensorMap tx) {   // tensor map last
    constexpr int XC = 2, D = 2;
    constexpr int KS = 4;
    constexpr int KC = 4;
    constexpr int CB = KC * 384, PPL = CB / 16 / 32;
    constexpr int NS = D + 1;
    constexpr int XSL = XC * NTOK * 128;
    static_assert(NCMIN >= D && NCMIN >= XC && NCMIN <= NCM, "wk13y: NCMIN");
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = (smem_raw + ((1024u - ((unsigned)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u));
    __shared__ uint64_t xfull[KS][XR], xempty[KS][XR];
    __shared__ uint64_t cbar, pbar, rbar, vbar;
    const int Mr = (int)T1_unused;   // RT == 2: real tokens (x rows 0..7 = u, 8..15 = v)
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int crank = (CL > 1) ? (int)(blockIdx.x % CL) : 0;
    const int group = blockIdx.x / CL;                 // 64-row block
    const int NCT = Kx / 64;
    const int k0 = NCT * crank / CL, k1 = NCT * (crank + 1) / CL;
    const u32 xs = smem_u32(smem);                     // [KS][XR][XSL]
    const u32 tails = xs + KS * XR * XSL;              // [16 warps][NBX][32 B] (tails mode)
    const u32 rings = tails + (LIST ? 0 : 16 * NBX * 32);   // [16 warps][NS][CB]
    const u32 cbuf = rings + 16 * NS * CB;             // [CL-1][8*M items][32 B]
    const u32 corr = (cbuf + (CL - 1) * 8 * M * 32 + 127) & ~127u;   // [2][NTOK tok][64 rows] int32 patch corrections
    const int NE = 8 * M;                              // items of 8 rows x 1 token
    constexpr int RHB = 8 * 1536 + 8 * 32;             // router: per helper 8 weight chunks + their patch tails
    const u32 rbuf = corr + 2 * NTOK * 64 * 4;         // [4 helpers][RHB]
    const u32 s_r12 = rbuf + 4 * RHB, s_v = s_r12 + 64;   // RT == 2: r1 / r2 per token, v-item partials [8 tok][64 rows]
    if (warp < 16) {   // early start: the W prologue goes out before the barrier init
        const int ks = warp >> 2, wl = warp & 3;
        const int c0 = k0 + (k1 - k0) * ks / KS, c1 = k0 + (k1 - k0) * (ks + 1) / KS;
        const u32 ring = rings + warp * (NS * CB);
        const uint8_t* wsrc = wp + ((size_t)(group * 4 + wl) * NCT + c0) * CB;
#pragma unroll
        for (int c = 0; c < D; c++) {
#pragma unroll
            for (int p = 0; p < PPL; p++) cp_async16(ring + c * CB + (p * 32 + lane) * 16, wsrc + (size_t)c * CB + (p * 32 + lane) * 16);
            cp_commit();
        }
    }
    if (threadIdx.x == 512) {   // the x producer thread inits, then issues x round 0 before __syncthreads
        for (int b = 0; b < KS; b++)
            for (int r = 0; r < XR; r++) { mbar_init(smem_u32(&xfull[b][r]), 1); mbar_init(smem_u32(&xempty[b][r]), 5); }
        mbar_init(smem_u32(&cbar), 1);
        mbar_init(smem_u32(&pbar), 4);
        if (RT == 2) {
            mbar_init(smem_u32(&rbar), 8);
            int nv = 0;
            for (int e2 = 64; e2 < 8 * M; e2++) if (e2 % CL == crank) nv++;
            mbar_init(smem_u32(&vbar), nv);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        if (RT) asm volatile("griddepcontrol.launch_dependents;\n" ::);
        for (int b = 0; b < KS; b++) {
            const int cb0 = k0 + (k1 - k0) * b / KS;
            mbar_expect_tx(smem_u32(&xfull[b][0]), XSL);
            tma3d(xs + b * XR * XSL, &tx, cb0, smem_u32(&xfull[b][0]));
        }
    }
    __syncthreads();
    if (CL > 1) {
        asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
        if (threadIdx.x == 0) mbar_expect_tx(smem_u32(&cbar), (CL - 1) * ((NE - crank + CL - 1) / CL) * 32);
    }
    if (warp == 16) {   // x producer
        if (lane == 0) {
            constexpr int nst = (NCM + XC - 1) / XC;
#pragma unroll 1
            for (int j = 1; j < nst; j++) {
                const int r = j % XR;
#pragma unroll
                for (int b = 0; b < KS; b++) {
                    const int cb0 = k0 + (k1 - k0) * b / KS, cb1 = k0 + (k1 - k0) * (b + 1) / KS;
                    if (cb1 - cb0 < NCMIN || cb1 - cb0 > NCM) __builtin_unreachable();
                    if (j * XC >= NCMIN && j * XC >= cb1 - cb0) continue;
                    if (j >= XR) mbar_wait(smem_u32(&xempty[b][r]), ((j / XR) - 1) & 1);
                    mbar_expect_tx(smem_u32(&xfull[b][r]), XSL);
                    tma3d(xs + (b * XR + r) * XSL, &tx, cb0 + j * XC, smem_u32(&xfull[b][r]));
                }
            }
        }
        if (RT == 2 && lane >= 1 && lane <= 8) {   // r1 / r2 of token lane - 1 (owx-style scalars, 16 replicas)
            asm volatile("griddepcontrol.wait;\n" ::: "memory");
            const int t = lane - 1;
            float4 x = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int r = 0; r < 16; ++r) { const float4 v = __ldcg(reinterpret_cast<const float4*>(uvs) + r * 8 + t); x.x += v.x; x.y += v.y; x.z += v.z; x.w += v.w; }
            const float r1 = rsqrtf(x.x * (1.f / 8192.f) + ue1);
            const float ss = fmaxf(x.y + 2.f * r1 * x.z + r1 * r1 * x.w, 0.f);
            const float r2 = rsqrtf(ss * (1.f / 8192.f) + ue2);
            asm volatile("st.shared.v2.f32 [%0], {%1, %2};" :: "r"(s_r12 + t * 8), "f"(r1), "f"(r2) : "memory");
            mbar_arrive(smem_u32(&rbar));
        }
        __syncwarp();
        if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        return;
    }
    if (warp >= 17) {   // patch helper b = warp - 17: follows K slice b's x boxes
        const int b = warp - 17;
        if (LIST) {   // list: [CTA][slice][64 u32]: [0] = n, [1 + i] = k | row << 16 (i < 31), [32 + i] = v; sorted by k
            const int rg = group & 31, rhalf = group >> 5;
            const u32 rb0 = rbuf + b * RHB;
            if (RT) {   // prefetch this helper's router chunks (weights: independent of the predecessor)
                const int cb0 = k0 + (k1 - k0) * b / KS, cb1 = k0 + (k1 - k0) * (b + 1) / KS;
#pragma unroll 1
                for (int jj = 0; jj < 8; jj++) {
                    const int lc = jj * XC + rhalf;
                    if (lc >= cb1 - cb0) break;
                    const size_t ch = (size_t)rg * NCT + cb0 + lc;
#pragma unroll
                    for (int p = 0; p < 3; p++) cp_async16(rb0 + jj * 1536 + (p * 32 + lane) * 16, rwp + ch * 1536 + (p * 32 + lane) * 16);
                    if (lane < 2) cp_async16(rb0 + 8 * 1536 + jj * 32 + lane * 16, rwt + ch * 32 + lane * 16);
                }
                cp_commit();
            }
            const u32* blk = reinterpret_cast<const u32*>(wt) + ((size_t)blockIdx.x * 4 + b) * 64;
            const u32 w0 = __ldg(blk + lane), w1 = __ldg(blk + 32 + lane);
            for (int i = b * 32 + lane; i < 2 * NTOK * 64; i += 128) asm volatile("st.shared.u32 [%0], %1;" :: "r"(corr + i * 4), "r"(0u) : "memory");
            asm volatile("bar.sync 2, 128;" ::: "memory");   // corr zeroed by all helpers
            const int n = __shfl_sync(0xffffffffu, (int)w0, 0);
            const int cb0 = k0 + (k1 - k0) * b / KS, cb1 = k0 + (k1 - k0) * (b + 1) / KS, nc = cb1 - cb0;
            if (nc < NCMIN || nc > NCM) __builtin_unreachable();
            const u32 Bb = T0 & 0xFFu;
            const float fxi = 1.f / fxs, fxl = fxs * 16777216.f;
            const int nst = (nc + XC - 1) / XC;
            int p = 0;
            u32 An = __shfl_sync(0xffffffffu, w0, 1);
            float racc[4] = {0.f, 0.f, 0.f, 0.f}, raccv[4] = {0.f, 0.f, 0.f, 0.f};
            const u32 rT0 = rg < 16 ? rT0hi : rT0lo;
            if (RT) { cp_wait<0>(); __syncwarp(); }
#pragma unroll 1
            for (int j = 0; j < nst; j++) {
                const int r = j % XR;
                mbar_wait(smem_u32(&xfull[b][r]), (j / XR) & 1);
                const u32 sl = xs + (b * XR + r) * XSL;
                while (p < n && ((int)((An & 0xFFFFu) >> 6) - cb0) / XC == j) {
                    const u32 V = __shfl_sync(0xffffffffu, w1, p);
                    if (lane < M) {
                        const int k = (int)(An & 0xFFFFu), row = (int)(An >> 16);
                        const int lc = (k >> 6) - cb0 - j * XC, kc = k & 63;
                        const int rr = lc * NTOK + lane;
                        u32 hv; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(hv) : "r"(sl + rr * 128 + ((((kc >> 3) ^ (rr & 7)) << 4)) + (kc & 7) * 2));
                        const float xv = __uint_as_float(hv << 16);
                        const float e = __uint_as_float(V << 16), d = __uint_as_float((((V >> 15) << 15) | (Bb << 8)) << 16);
                        const float c1 = e * xv, c2 = -d * xv;
                        const float q1 = rintf(c1 * fxs), q2 = rintf(c2 * fxs);
                        const float l1 = rintf(fmaf(-q1, fxi, c1) * fxl), l2 = rintf(fmaf(-q2, fxi, c2) * fxl);
                        asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(corr + (lane * 64 + row) * 4), "r"((u32)((int)q1 + (int)q2)) : "memory");
                        asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(corr + (NTOK * 64 + lane * 64 + row) * 4), "r"((u32)((int)l1 + (int)l2)) : "memory");
                    }
                    p++;
                    An = __shfl_sync(0xffffffffu, w0, (p + 1) & 31);
                }
                if (RT && j * XC + rhalf < nc) {   // router chunk of this box: decode + patch + 4 x mma m16n8k16 (tokens 0..7)
                    const u32 rb = rb0 + j * 1536, tb = rb0 + 8 * 1536 + j * 32;
                    uint4 a[KC];
#pragma unroll
                    for (int kk = 0; kk < KC; kk++) a[kk] = dec8(lds64(rb + kk * 256 + lane * 8), lds32(rb + KC * 256 + kk * 128 + lane * 4), rT0);
                    const u32 npatch = lds32(tb);
                    for (u32 t = 0; t < npatch; t++) {
                        const u32 pw = lds32(tb + 4 + 4 * t);
                        if ((int)(pw & 31) == lane) {
                            const u32 f = (pw >> 5) & 15, rr = (pw >> 9) & 3, h = (pw >> 11) & 1, v = pw >> 16;
#pragma unroll
                            for (int kk = 0; kk < KC; kk++) {
                                u32* R = reinterpret_cast<u32*>(&a[kk]);
#pragma unroll
                                for (int q = 0; q < 4; q++)
                                    if (kk == (int)f && q == (int)rr) R[q] = h ? ((R[q] & 0xFFFFu) | (v << 16)) : ((R[q] & 0xFFFF0000u) | v);
                            }
                        }
                    }
                    const int lr = lane & 7, hb = (lane >> 3) & 1, xr = rhalf * NTOK + lr;
#pragma unroll
                    for (int kk = 0; kk < KC; kk++) {
                        u32 bb[2];
                        ldsm_x2(bb, sl + xr * 128 + (((((kk << 1) | hb)) ^ (xr & 7)) << 4));
                        mma16816(racc, a[kk], bb[0], bb[1]);
                        if (RT == 2) {
                            const int xv2 = xr + 8;
                            ldsm_x2(bb, sl + xv2 * 128 + (((((kk << 1) | hb)) ^ (xv2 & 7)) << 4));
                            mma16816(raccv, a[kk], bb[0], bb[1]);
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(smem_u32(&xempty[b][r]));
            }
            __syncwarp();
            if (RT) {   // router partials -> logits (red.add), then one release count per helper
                const int g4 = lane >> 2, t4 = lane & 3;
                const int rbase = (rg & 15) * 16;
                const float osc = rg < 16 ? roshi : roslo;
                if (RT == 2) mbar_wait(smem_u32(&rbar), 0);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int tok = 2 * t4 + (q & 1), row = g4 + (q >> 1) * 8;
                    if (RT == 2) {
                        if (tok < Mr) {
                            const float r1 = __uint_as_float(lds32(s_r12 + tok * 8)), r2 = __uint_as_float(lds32(s_r12 + tok * 8 + 4));
                            atomicAdd(plog + (size_t)tok * 256 + rbase + row, r2 * fmaf(r1, raccv[q], racc[q]) * osc);
                        }
                    } else if (tok < M) atomicAdd(plog + (size_t)tok * 256 + rbase + row, racc[q] * osc);
                }
                __syncwarp();
                if (lane == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(rtc) : "memory");
            }
        } else {   // tails: the slice's 4 warps' patch tails -> smem, then every patch of every chunk as the x boxes land
            const int cb0 = k0 + (k1 - k0) * b / KS, cb1 = k0 + (k1 - k0) * (b + 1) / KS, nc = cb1 - cb0;
            if (nc < NCMIN || nc > NCM) __builtin_unreachable();
#pragma unroll 1
            for (int wl2 = 0; wl2 < 4; wl2++) {
                const size_t ws0 = (size_t)(group * 4 + wl2) * NCT + cb0;
                for (int p = lane; p < nc * 2; p += 32) cp_async16(tails + (b * 4 + wl2) * NBX * 32 + p * 16, wt + ws0 * 32 + p * 16);
            }
            cp_commit();
            for (int i = b * 32 + lane; i < 2 * NTOK * 64; i += 128) asm volatile("st.shared.u32 [%0], %1;" :: "r"(corr + i * 4), "r"(0u) : "memory");
            asm volatile("bar.sync 2, 128;" ::: "memory");   // corr zeroed by all helpers
            cp_wait<0>();
            __syncwarp();
            const u32 Bb = T0 & 0xFFu;
            const float fxi = 1.f / fxs, fxl = fxs * 16777216.f;
            const int nst = (nc + XC - 1) / XC;
#pragma unroll 1
            for (int j = 0; j < nst; j++) {
                const int r = j % XR;
                const int nch = min(XC, nc - j * XC);
                const int wl2 = lane / XC, cc = lane % XC;
                u32 cnt = 0;
                if (lane < 4 * XC && cc < nch) cnt = lds32(tails + ((b * 4 + wl2) * NBX + j * XC + cc) * 32);
                u32 any = __ballot_sync(0xffffffffu, cnt != 0);
                mbar_wait(smem_u32(&xfull[b][r]), (j / XR) & 1);
                const u32 sl = xs + (b * XR + r) * XSL;
                while (any) {
                    const int L = __ffs(any) - 1; any &= any - 1;
                    const u32 nL = __shfl_sync(0xffffffffu, cnt, L);
                    const int lw = L / XC, lc = L % XC;
                    const u32 tb = tails + ((b * 4 + lw) * NBX + j * XC + lc) * 32;
                    for (u32 i = 0; i < nL; i++) {
                        const u32 pw = lds32(tb + 4 + 4 * i);
                        if (lane < M) {
                            const u32 pl = pw & 31, f = (pw >> 5) & 15, rg2 = (pw >> 9) & 3, h = (pw >> 11) & 1, v = pw >> 16;
                            const int row = lw * 16 + (int)((rg2 & 1) * 8 + (pl >> 2));
                            const int kc = (int)(f * 16 + (rg2 >> 1) * 8 + (pl & 3) * 2 + h);
                            const int rr = lc * NTOK + lane;
                            u32 hv; asm volatile("ld.shared.u16 %0, [%1];" : "=r"(hv) : "r"(sl + rr * 128 + ((((kc >> 3) ^ (rr & 7)) << 4)) + (kc & 7) * 2));
                            const float xv = __uint_as_float(hv << 16);
                            const float e = __uint_as_float(v << 16), d = __uint_as_float((((v >> 15) << 15) | (Bb << 8)) << 16);
                            const float c1 = e * xv, c2 = -d * xv;                    // both exact (bf16 x bf16)
                            const float q1 = rintf(c1 * fxs), q2 = rintf(c2 * fxs);    // coarse parts (2^-S1 units)
                            const float l1 = rintf(fmaf(-q1, fxi, c1) * fxl), l2 = rintf(fmaf(-q2, fxi, c2) * fxl);   // exact remainders, 2^-(S1+24) units
                            asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(corr + (lane * 64 + row) * 4), "r"((u32)((int)q1 + (int)q2)) : "memory");
                            asm volatile("red.shared.add.u32 [%0], %1;" :: "r"(corr + (NTOK * 64 + lane * 64 + row) * 4), "r"((u32)((int)l1 + (int)l2)) : "memory");
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) mbar_arrive(smem_u32(&xempty[b][r]));
            }
            __syncwarp();
        }
        if (lane == 0) mbar_arrive(smem_u32(&pbar));
        if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
        return;
    }
    const int ks = __shfl_sync(0xffffffffu, warp >> 2, 0), wl = warp & 3;
    const int c0 = k0 + (k1 - k0) * ks / KS, c1 = k0 + (k1 - k0) * (ks + 1) / KS;
    const int NC = c1 - c0;
    if (NC < NCMIN || NC > NCM) __builtin_unreachable();
    const u32 ring = rings + warp * (NS * CB);
    const size_t wstream = (size_t)(group * 4 + wl) * NCT + c0;
    const uint8_t* wsrc = wp + wstream * CB;
    const uint8_t* wsl = wsrc + lane * 16;
    const u32 rl = ring + lane * 16;
    float acc[NTOK / 2];
#pragma unroll
    for (int q = 0; q < NTOK / 2; q++) acc[q] = 0.f;
    uint4 a0[KC], a1[KC];
    auto load_dec = [&](int c, uint4 (&dst)[KC]) {
        cp_wait<D - 1>();
        __syncwarp();
        const u32 slot = ring + (c % NS) * CB;
        if (c + D < NCMIN || c + D < NC) {
            const uint8_t* src = wsl + (size_t)(c + D) * CB;
            const u32 nslot = rl + ((c + D) % NS) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) cp_async16(nslot + p * 512, src + p * 512);
        }
        cp_commit();
#pragma unroll
        for (int kk = 0; kk < KC; kk++) dst[kk] = dec8(lds64(slot + kk * 256 + lane * 8), lds32(slot + KC * 256 + kk * 128 + lane * 4), T0);
    };
    const u64 dx0 = desc_sw128(xs + ks * XR * XSL);
    auto step = [&](int c, uint4 (&cur)[KC], uint4 (&nxt)[KC]) {
        const int j = c / XC, cc = c - j * XC, xr = j % XR;
        if (cc == 0) mbar_wait(smem_u32(&xfull[ks][xr]), (j / XR) & 1);
        wg_fence();
#pragma unroll
        for (int kk = 0; kk < KC; kk++) Wg<NTOK>::mma(acc, cur[kk], dx0 + (u64)((xr * XSL + cc * (NTOK * 128) + kk * 32) >> 4), 1);
        wg_commit();
        wg_wait<1>();
        // chunk c-1's wgmma is complete: release its x slot if it closed a box
        if (c >= 1 && (((c - 1) % XC) == XC - 1) && lane == 0) mbar_arrive(smem_u32(&xempty[ks][((c - 1) / XC) % XR]));
        if (c + 1 < NCMIN || c + 1 < NC) load_dec(c + 1, nxt);
    };
    load_dec(0, a0);
#pragma unroll
    for (int c = 0; c < NCM; c += 2) {   // NCMIN <= NC <= NCM (host-checked): guards only above NCMIN
        if (c < NCMIN || c < NC) step(c, a0, a1);
        if (c + 1 < NCMIN || c + 1 < NC) step(c + 1, a1, a0);
    }
    wg_wait<0>();
    cp_wait<0>();
    __syncwarp();
    // per-warp fp32 tile [NTOK tok][16 rows] in this warp's ring; row stride 20 floats + per-warp skew (conflict-free)
    {
        const u32 tl = ring + (u32)((wl & 1) * 16 + (wl >> 1) * 64);
        const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
        for (int j = 0; j < NTOK / 8; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int rl = g + (q >> 1) * 8, tok = 8 * j + 2 * t4 + (q & 1);
                asm volatile("st.shared.f32 [%0], %1;" :: "r"(tl + (u32)(tok * 20 + rl) * 4u), "f"(acc[4 * j + q]) : "memory");
            }
    }
    asm volatile("bar.sync 1, 512;" ::: "memory");
    if (CL > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
    const int e = threadIdx.x;                         // one item (8 rows x 1 token) per thread: NE = 8 * M <= 256 < 512
    if (e >= NE) return;
    const int tok = e >> 3, r8 = e & 7;
    const int wlr = r8 >> 1, h = r8 & 1;
    float s[8];
    {
        const u32 src = rings + (u32)wlr * (NS * CB) + (u32)((wlr & 1) * 16 + (wlr >> 1) * 64) + (u32)(tok * 20 + h * 8) * 4u;
        float4 u, w;
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(src));
        asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(src + 16));
        s[0] = 0.f + u.x; s[1] = 0.f + u.y; s[2] = 0.f + u.z; s[3] = 0.f + u.w; s[4] = 0.f + w.x; s[5] = 0.f + w.y; s[6] = 0.f + w.z; s[7] = 0.f + w.w;
#pragma unroll
        for (int k = 1; k < KS; k++) {
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(src + k * 4 * NS * CB));
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(src + k * 4 * NS * CB + 16));
            s[0] += u.x; s[1] += u.y; s[2] += u.z; s[3] += u.w; s[4] += w.x; s[5] += w.y; s[6] += w.z; s[7] += w.w;
        }
    }
    {   // + exception corrections (coarse + fine int32 fixed point)
        mbar_wait(smem_u32(&pbar), 0);
        int4 u, w, ul, wl4;
        const u32 ca = corr + (u32)(tok * 64 + r8 * 8) * 4u;
        asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(u.x), "=r"(u.y), "=r"(u.z), "=r"(u.w) : "r"(ca));
        asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(w.x), "=r"(w.y), "=r"(w.z), "=r"(w.w) : "r"(ca + 16));
        asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(ul.x), "=r"(ul.y), "=r"(ul.z), "=r"(ul.w) : "r"(ca + NTOK * 64 * 4));
        asm volatile("ld.shared.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(wl4.x), "=r"(wl4.y), "=r"(wl4.z), "=r"(wl4.w) : "r"(ca + NTOK * 64 * 4 + 16));
        const float is = __int_as_float(0x7f000000 - __float_as_int(fxs)), il = is * (1.f / 16777216.f);   // fxs is a power of two
        s[0] = (s[0] + u.x * is) + ul.x * il; s[1] = (s[1] + u.y * is) + ul.y * il; s[2] = (s[2] + u.z * is) + ul.z * il; s[3] = (s[3] + u.w * is) + ul.w * il;
        s[4] = (s[4] + w.x * is) + wl4.x * il; s[5] = (s[5] + w.y * is) + wl4.y * il; s[6] = (s[6] + w.z * is) + wl4.z * il; s[7] = (s[7] + w.w * is) + wl4.w * il;
    }
    if (CL > 1) {   // reduce-scatter: item e is owned by rank e % CL; the others st.async their partial into it
        const int own = e % CL;
        if (own != crank) {
            const int slot = (crank - own - 1 + CL) % CL;
            u32 dst = cbuf + (slot * NE + e) * 32, rdst, rbar;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rdst) : "r"(dst), "r"(own));
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(smem_u32(&cbar)), "r"(own));
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(rdst), "f"(s[0]), "f"(s[1]), "f"(s[2]), "f"(s[3]), "r"(rbar) : "memory");
            asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1,%2,%3,%4}, [%5];" :: "r"(rdst + 16), "f"(s[4]), "f"(s[5]), "f"(s[6]), "f"(s[7]), "r"(rbar) : "memory");
            return;
        }
        mbar_wait(smem_u32(&cbar), 0);
#pragma unroll
        for (int q = 0; q < CL - 1; q++) {
            const u32 src = cbuf + (u32)(q * NE + e) * 32u;
            float4 u, w;
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(u.x), "=f"(u.y), "=f"(u.z), "=f"(u.w) : "r"(src));
            asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(w.x), "=f"(w.y), "=f"(w.z), "=f"(w.w) : "r"(src + 16));
            s[0] += u.x; s[1] += u.y; s[2] += u.z; s[3] += u.w; s[4] += w.x; s[5] += w.y; s[6] += w.z; s[7] += w.w;
        }
    }
    if (RT == 2) {   // v item -> smem; u item: pout = r2 (u + r1 v)
        if (tok >= 8) {
            const u32 dv = s_v + (u32)(((tok - 8) * 64 + r8 * 8) * 4);
            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(dv), "f"(s[0]), "f"(s[1]), "f"(s[2]), "f"(s[3]) : "memory");
            asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" :: "r"(dv + 16), "f"(s[4]), "f"(s[5]), "f"(s[6]), "f"(s[7]) : "memory");
            mbar_arrive(smem_u32(&vbar));
            return;
        }
        mbar_wait(smem_u32(&vbar), 0);
        mbar_wait(smem_u32(&rbar), 0);
        if (tok >= Mr) return;
        const float r1 = __uint_as_float(lds32(s_r12 + tok * 8)), r2 = __uint_as_float(lds32(s_r12 + tok * 8 + 4));
        const u32 dv = s_v + (u32)((tok * 64 + r8 * 8) * 4);
#pragma unroll
        for (int i = 0; i < 8; i++) s[i] = r2 * fmaf(r1, __uint_as_float(lds32(dv + 4 * i)), s[i]);
    }
    float* op = outp + (size_t)tok * N + group * 64 + r8 * 8;
    *reinterpret_cast<float4*>(op) = make_float4(s[0] * oscale, s[1] * oscale, s[2] * oscale, s[3] * oscale);
    *reinterpret_cast<float4*>(op + 4) = make_float4(s[4] * oscale, s[5] * oscale, s[6] * oscale, s[7] * oscale);
}

struct RtArgs { const uint8_t* rwp = nullptr; const uint8_t* rwt = nullptr; float* plog = nullptr; int* rtc = nullptr; u32 t0h = 0, t0l = 0; float osh = 0.f, osl = 0.f;
                const float* uvs = nullptr; float ue1 = 0.f, ue2 = 0.f; u32 mr = 0; };
template <int NTOK, int CL, int XR, bool LIST, int RT, int NCM, int NCMIN>
static void launch13y(const torch::Tensor& wp, const torch::Tensor& wt, const torch::Tensor& x, torch::Tensor& out, double oscale, int64_t t0, int N, double fxs, RtArgs ra = RtArgs()) {
    constexpr int XC = 2, D = 2;
    const int M = x.size(0), Kx = x.size(1);
    constexpr int CB = 4 * 384;
    const int NCT = Kx / 64;
    const int NBX = (NCT + 4 * CL - 1) / (4 * CL) + 1;
    TORCH_CHECK(Kx % 64 == 0 && N % 64 == 0 && M <= NTOK && NCT >= 4 * CL, "wk13y: shape");
    TORCH_CHECK(wp.numel() == (int64_t)(N / 16) * NCT * CB, "wk13y: packed size");
    TORCH_CHECK(!LIST || wt.numel() == (int64_t)(N / 64) * CL * 256, "wk13y: list size");
    TORCH_CHECK(NTOK * 20 * 4 + 96 <= (D + 1) * CB, "wk13y: epilogue tile");
    const int smem = 1024 + 4 * XR * XC * NTOK * 128 + (LIST ? 0 : 16 * NBX * 32) + 16 * (D + 1) * CB + (((CL - 1) * 8 * M * 32 + 127) & ~127) + 2 * NTOK * 256 + (RT ? 4 * (8 * 1536 + 8 * 32) : 0) + (RT == 2 ? 64 + 8 * 64 * 4 : 0);
    TORCH_CHECK(smem <= 232448 - 1024, "wk13y: smem ", smem);
    CUtensorMap tx;
    make_map3d(&tx, x.data_ptr(), M, Kx, NTOK, XC);
    { int mx = 0, mn = 1 << 30; for (int r = 0; r < CL; r++) { const int a_ = NCT * r / CL, b2 = NCT * (r + 1) / CL; for (int s_ = 0; s_ < 4; s_++) { const int n_ = (a_ + (b2 - a_) * (s_ + 1) / 4) - (a_ + (b2 - a_) * s_ / 4); mx = n_ > mx ? n_ : mx; mn = n_ < mn ? n_ : mn; } }
      TORCH_CHECK(mx <= NCM && mn >= NCMIN, "wk13y: NCM / NCMIN"); }
    auto kern = wk13y<NTOK, CL, XR, LIST, RT, NCM, NCMIN>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t lc = {};
    lc.gridDim = dim3(N / 64 * CL); lc.blockDim = dim3(4 * 128 + 32 + 128); lc.dynamicSmemBytes = smem; lc.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = CL; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
    if (CL > 1) { lc.attrs = at; lc.numAttrs = 2; } else { lc.attrs = at + 1; lc.numAttrs = 1; }
    cudaError_t err = cudaLaunchKernelEx(&lc, kern, (const uint8_t*)wp.data_ptr(), (const uint8_t*)wt.data_ptr(), out.data_ptr<float>(),
        (float)oscale, (u32)t0, ra.mr, M, N, Kx, NBX, (float)fxs, ra.rwp, ra.rwt, ra.plog, ra.rtc, ra.t0h, ra.t0l, ra.osh, ra.osl, ra.uvs, ra.ue1, ra.ue2, tx);
    TORCH_CHECK(err == cudaSuccess, "wk13y launch: ", cudaGetErrorString(err));
}


void w13_gemm(torch::Tensor wp, torch::Tensor wt, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, double fxs, bool list) {
    const int M = x.size(0), N = out.size(1);
    TORCH_CHECK(M >= 9 && M <= 32 && out.scalar_type() == torch::kFloat32 && out.stride(0) == N, "w13: M / out");
    if (!list) { TORCH_CHECK(M <= 16, "w13 tails: M"); launch13y<16, 3, 4, false, 0, 11, 10>(wp, wt, x, out, oscale, t0, N, fxs); return; }
    TORCH_CHECK(M > 16, "w13 list: M");
    launch13y<32, 3, 3, true, 0, 11, 10>(wp, wt, x, out, oscale, t0, N, fxs);
}

void w13_poolr_uv(torch::Tensor wp, torch::Tensor pl, torch::Tensor x, torch::Tensor out, double oscale, int64_t t0, double fxs,
               torch::Tensor rwp, torch::Tensor rwt, torch::Tensor plog, torch::Tensor rtc, int64_t t0h, int64_t t0l, double osh, double osl,
               torch::Tensor scal, int64_t mr, double e1, double e2) {
    const int N = out.size(1);
    TORCH_CHECK(x.size(0) == 16 && mr >= 1 && mr <= 8 && N == 4096 && x.size(1) == 8192 && out.scalar_type() == torch::kFloat32 && out.stride(0) == N, "w13r uv: M / out");
    TORCH_CHECK(rwp.numel() == (int64_t)32 * 128 * 1536 && rwt.numel() == (int64_t)32 * 128 * 32 && plog.stride(0) == 256 && plog.size(0) >= mr, "w13r uv: router");
    RtArgs ra;
    ra.rwp = (const uint8_t*)rwp.data_ptr(); ra.rwt = (const uint8_t*)rwt.data_ptr(); ra.plog = plog.data_ptr<float>(); ra.rtc = rtc.data_ptr<int>();
    ra.t0h = (u32)t0h; ra.t0l = (u32)t0l; ra.osh = (float)osh; ra.osl = (float)osl;
    ra.uvs = scal.data_ptr<float>(); ra.ue1 = (float)e1; ra.ue2 = (float)e2; ra.mr = (u32)mr;
    launch13y<16, 2, 3, true, 2, 16, 16>(wp, pl, x, out, oscale, t0, N, fxs, ra);
}
"""
# wkl (decc_wkl): 12-bit register-A wgmma GEMM, qkv at T 33..64; tmap_encode: CUtensorMap encoder used for the MoE packs.
_WKL_CPP = r"""
torch::Tensor tmap_encode(int64_t ptr, std::vector<int64_t> dims, std::vector<int64_t> strides, std::vector<int64_t> box);
int64_t wkl_gemm(torch::Tensor wp, torch::Tensor wt, torch::Tensor x, torch::Tensor out, double osc, int64_t t0, torch::Tensor sync);
"""
_WKL_CU = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
typedef unsigned long long u64;
typedef uint32_t u32;
__device__ __forceinline__ u32 wl_smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void wl_mbar_init(u32 bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
__device__ __forceinline__ void wl_mbar_expect_tx(u32 bar, u32 bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void wl_mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
__device__ __forceinline__ void wl_mbar_wait(u32 bar, u32 parity) {
    asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}" :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ u64 wl_desc_sw128(u32 saddr) {
    u64 d = 0;
    d |= (u64)((saddr & 0x3FFFF) >> 4);
    d |= (u64)1 << 16;
    d |= (u64)(1024 >> 4) << 32;
    d |= (u64)1 << 62;
    return d;
}
template <int NT> struct WlWg;
template <> struct WlWg<64> { static __device__ __forceinline__ void mma(float* d, const uint4& a, u64 db, int scale_d) { asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\nwgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "l"(db), "r"(scale_d)); } };
__device__ __forceinline__ void wl_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wl_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wl_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint2 wl_lds64(u32 a) { uint2 r; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a)); return r; }
__device__ __forceinline__ u32 wl_lds32(u32 a) { u32 r; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a)); return r; }
__device__ __forceinline__ void wl_cp16(u32 dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void wl_cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wl_cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 wl_dec8(uint2 L, u32 w, u32 T0) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(T0));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(T0));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    return r;
}
struct WlSeg { int rend[3]; float osc[3]; u32 t0[3]; int ilv; };
template <int NTOK, int NWG, int XC, int XR, int D>
__global__ void __launch_bounds__(NWG * 128 + 64, 1)
wkl_kernel(const __grid_constant__ CUtensorMap tx, const uint8_t* __restrict__ wp, const uint8_t* __restrict__ wt, float* __restrict__ outp,
           const WlSeg sg, int M, int N, int Kx, int S, int NBX, int* __restrict__ sync) {
    constexpr int NCW = NWG * 4;
    constexpr int TN = 64 * NWG;
    constexpr int KC = 4;
    constexpr int CB = KC * 384, PPL = CB / 16 / 32;
    constexpr int NS = D + 1;
    constexpr int XSL = XC * NTOK * 128;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = (smem_raw + ((1024u - ((unsigned)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u));
    __shared__ uint64_t xfull[XR], xempty[XR];
    __shared__ uint64_t zbar;
    const int lane = threadIdx.x & 31;
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x >> 5, 0);
    const int rank = blockIdx.x % S, group = blockIdx.x / S;
    const int NCT = Kx / 64;
    const int c0 = (int)((long long)NCT * rank / S), c1 = (int)((long long)NCT * (rank + 1) / S);
    const int NC = c1 - c0;
    const u32 xs = wl_smem_u32(smem);
    const u32 tails = xs + XR * XSL;
    const u32 rings = tails + NCW * NBX * 32;
    if (threadIdx.x == 0) {
        for (int r = 0; r < XR; r++) { wl_mbar_init(wl_smem_u32(&xfull[r]), 1); wl_mbar_init(wl_smem_u32(&xempty[r]), NCW); }
        wl_mbar_init(wl_smem_u32(&zbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == NCW) {
        if (lane == 0) {
            u64 pl; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pl));
            const int nst = (NC + XC - 1) / XC;
            for (int j = 0; j < nst; j++) {
                const int r = j % XR;
                if (j >= XR) wl_mbar_wait(wl_smem_u32(&xempty[r]), ((j / XR) - 1) & 1);
                wl_mbar_expect_tx(wl_smem_u32(&xfull[r]), XSL);
                asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
                             :: "r"(xs + r * XSL), "l"(&tx), "r"(0), "r"(0), "r"(c0 + j * XC), "r"(wl_smem_u32(&xfull[r])), "l"(pl) : "memory");
            }
        }
        return;
    }
    if (warp == NCW + 1) {
        const int G = gridDim.x;
        const int E = M * N / 4;
        const int z0 = (int)(((long long)E * blockIdx.x) / G), z1 = (int)(((long long)E * (blockIdx.x + 1)) / G);
        for (int e = z0 + lane; e < z1; e += 32) reinterpret_cast<float4*>(outp)[e] = make_float4(0.f, 0.f, 0.f, 0.f);
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            const int ticket = atomicAdd(sync, 1);
            const int target = (ticket / G + 1) * G;
            int v;
            do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(sync) : "memory"); if (v - target < 0) __nanosleep(64); } while (v - target < 0);
            wl_mbar_arrive(wl_smem_u32(&zbar));
        }
        return;
    }
    if (warp >= NCW) return;
    const int row0 = group * TN + warp * 16;
    const int seg = row0 < sg.rend[0] ? 0 : (row0 < sg.rend[1] ? 1 : 2);
    const float oscale = sg.osc[seg];
    const u32 T0 = sg.t0[seg];
    const u32 ring = rings + warp * (NS * CB);
    const size_t wstream = (size_t)(group * NCW + warp) * NCT + c0;
    const int ilv = sg.ilv;
    auto caddr = [&](int c) -> const uint8_t* {
        const size_t q = wstream + c;
        return ilv ? wp + (q >> 1) * 3136 + (q & 1) * 1536 : wp + q * CB;
    };
    const u32 mytail = tails + warp * NBX * 32;
    for (int p = lane; p < NC * 2; p += 32) {
        const size_t q = wstream + (p >> 1);
        wl_cp16(mytail + p * 16, ilv ? wp + (q >> 1) * 3136 + 3072 + (q & 1) * 32 + (p & 1) * 16 : wt + wstream * 32 + p * 16);
    }
#pragma unroll
    for (int c = 0; c < D; c++) {
        if (c < NC) {
#pragma unroll
            for (int p = 0; p < PPL; p++) wl_cp16(ring + c * CB + (p * 32 + lane) * 16, caddr(c) + (p * 32 + lane) * 16);
        }
        wl_cp_commit();
    }
    float acc[NTOK / 2];
#pragma unroll
    for (int q = 0; q < NTOK / 2; q++) acc[q] = 0.f;
    uint4 a0[KC], a1[KC];
    auto load_dec = [&](int c, uint4 (&dst)[KC]) {
        wl_cp_wait<D - 1>();
        __syncwarp();
        const u32 slot = ring + (c % NS) * CB;
        if (c + D < NC) {
            const uint8_t* src = caddr(c + D);
            const u32 nslot = ring + ((c + D) % NS) * CB;
#pragma unroll
            for (int p = 0; p < PPL; p++) wl_cp16(nslot + (p * 32 + lane) * 16, src + (p * 32 + lane) * 16);
        }
        wl_cp_commit();
#pragma unroll
        for (int kk = 0; kk < KC; kk++) dst[kk] = wl_dec8(wl_lds64(slot + kk * 256 + lane * 8), wl_lds32(slot + KC * 256 + kk * 128 + lane * 4), T0);
        const u32 npatch = wl_lds32(mytail + c * 32);
        if (__builtin_expect(npatch != 0, 0)) for (u32 i = 0; i < npatch; i++) {
            const u32 pw = wl_lds32(mytail + c * 32 + 4 + 4 * i);
            if ((int)(pw & 31) == lane) {
                const u32 f = (pw >> 5) & 15, r = (pw >> 9) & 3, h = (pw >> 11) & 1, v = pw >> 16;
#pragma unroll
                for (int kk = 0; kk < KC; kk++) {
                    u32* R = reinterpret_cast<u32*>(&dst[kk]);
#pragma unroll
                    for (int rr = 0; rr < 4; rr++)
                        if (kk == (int)f && rr == (int)r) R[rr] = h ? ((R[rr] & 0xFFFFu) | (v << 16)) : ((R[rr] & 0xFFFF0000u) | v);
                }
            }
        }
    };
    auto step = [&](int c, uint4 (&cur)[KC], uint4 (&nxt)[KC]) {
        const int j = c / XC, cc = c - j * XC, xr = j % XR;
        if (cc == 0) wl_mbar_wait(wl_smem_u32(&xfull[xr]), (j / XR) & 1);
        const u32 xb = xs + xr * XSL + cc * (NTOK * 128);
        wl_fence();
#pragma unroll
        for (int kk = 0; kk < KC; kk++) WlWg<NTOK>::mma(acc, cur[kk], wl_desc_sw128(xb + kk * 32), 1);
        wl_commit();
        wl_wait<1>();
        if (c >= 1 && (((c - 1) % XC) == XC - 1) && lane == 0) wl_mbar_arrive(wl_smem_u32(&xempty[((c - 1) / XC) % XR]));
        if (c + 1 < NC) load_dec(c + 1, nxt);
    };
    if (NC > 0) load_dec(0, a0);
    for (int c = 0; c < NC; c += 2) {
        step(c, a0, a1);
        if (c + 1 < NC) step(c + 1, a1, a0);
    }
    wl_wait<0>();
    wl_cp_wait<0>();
    __syncwarp();
    float* tile = reinterpret_cast<float*>(smem + (ring - xs));
    if (lane == 0) wl_mbar_wait(wl_smem_u32(&zbar), 0);
    __syncwarp();
    const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
    for (int h = 0; h < NTOK / 64; h++) {
        if (h * 64 >= M) break;
#pragma unroll
        for (int j = 0; j < 8; j++)
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const int rl = g + (q >> 1) * 8, tok = 8 * j + 2 * t4 + (q & 1);
                tile[tok * 16 + (rl ^ ((tok & 3) << 2))] = acc[4 * (h * 8 + j) + q] * oscale;
            }
        __syncwarp();
        const int mh = min(64, M - h * 64);
        for (int e = lane; e < mh * 4; e += 32) {
            const int tok = e >> 2, c4 = e & 3;
            const float4 v = *reinterpret_cast<const float4*>(tile + tok * 16 + ((c4 ^ (tok & 3)) << 2));
            float* p = outp + (size_t)(h * 64 + tok) * N + row0 + c4 * 4;
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
        }
        __syncwarp();
    }
}
static PFN_cuTensorMapEncodeTiled_v12000 g_wl_encode = nullptr;
static void wl_make_map(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows, uint32_t nb) {
    if (!g_wl_encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_wl_encode, cudaEnableDefault, &q);
        TORCH_CHECK(g_wl_encode != nullptr, "wkl: no cuTensorMapEncodeTiled");
    }
    cuuint64_t dims[3] = {64, rows, cols / 64};
    cuuint64_t strides[2] = {cols * 2, 128};
    cuuint32_t box[3] = {64, box_rows, nb};
    cuuint32_t es[3] = {1, 1, 1};
    CUresult r = g_wl_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "wkl: tensor map encode failed ", (int)r);
}
template <int NTOK, int NWG, int XC, int XR, int D>
static int64_t wl_launch(const torch::Tensor& wp, const torch::Tensor& wt, const torch::Tensor& x, torch::Tensor& out, const WlSeg& sg,
                         int N, int S, torch::Tensor& sync) {
    const int M = x.size(0), Kx = x.size(1);
    constexpr int CB = 4 * 384, TN = 64 * NWG;
    const int NCT = Kx / 64;
    const int NBX = (NCT + S - 1) / S;
    if (!(Kx % 64 == 0 && N % TN == 0 && M <= NTOK && S <= NCT && x.stride(0) == Kx && out.stride(0) == N && out.is_contiguous())) return 1;
    if (wp.numel() < (int64_t)(N / 16) * NCT * CB || wt.numel() < (int64_t)(N / 16) * NCT * 32) return 2;
    static_assert(64 * 16 * 4 <= (D + 1) * CB, "wkl: epilogue tile");
    const int smem = 1024 + XR * XC * NTOK * 128 + NWG * 4 * NBX * 32 + NWG * 4 * (D + 1) * CB;
    constexpr int NTH = NWG * 128 + 64;
    if (smem > 232448 - 1024) return 3;
    CUtensorMap tx;
    wl_make_map(&tx, x.data_ptr(), M, Kx, NTOK, XC);
    auto kern = wkl_kernel<NTOK, NWG, XC, XR, D>;
    static bool attr = false;
    if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - 1024); attr = true; }
    const int G = (N / TN) * S;
    if (G > 132) return 6;
    kern<<<G, NTH, smem, at::cuda::getCurrentCUDAStream()>>>(tx, (const uint8_t*)wp.data_ptr(), (const uint8_t*)wt.data_ptr(),
        out.data_ptr<float>(), sg, M, N, Kx, S, NBX, sync.data_ptr<int>());
    return cudaGetLastError() == cudaSuccess ? 0 : 4;
}
int64_t wkl_gemm(torch::Tensor wp, torch::Tensor wt, torch::Tensor x, torch::Tensor out, double osc, int64_t t0, torch::Tensor sync) {
    const int M = x.size(0), N = out.size(1);   // qkv T 33..64 only: one segment (N rows), plain pack, 7 K splits
    if (M < 1 || M > 64) return 8;
    WlSeg sg;
    for (int i = 0; i < 3; i++) { sg.rend[i] = N; sg.osc[i] = (float)osc; sg.t0[i] = (u32)t0; }
    sg.ilv = 0;
    return wl_launch<64, 2, 1, 4, 2>(wp, wt, x, out, sg, N, 7, sync);
}
torch::Tensor tmap_encode(int64_t ptr, std::vector<int64_t> dims, std::vector<int64_t> strides, std::vector<int64_t> box) {
    if (!g_wl_encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_wl_encode, cudaEnableDefault, &q);
        TORCH_CHECK(g_wl_encode != nullptr, "tmap: no cuTensorMapEncodeTiled");
    }
    const int r = (int)dims.size();
    TORCH_CHECK(r >= 1 && r <= 5 && (int)box.size() == r && (int)strides.size() == r - 1, "tmap: rank");
    cuuint64_t gd[5], gs[5]; cuuint32_t bd[5], es[5];
    for (int i = 0; i < r; i++) { gd[i] = (cuuint64_t)dims[i]; bd[i] = (cuuint32_t)box[i]; es[i] = 1; }
    for (int i = 0; i < r - 1; i++) gs[i] = (cuuint64_t)strides[i];
    CUtensorMap tm;
    CUresult rc = g_wl_encode(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT32, r, (void*)ptr, gd, gs, bd, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
                              CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(rc == CUDA_SUCCESS, "tmap: encode failed ", (int)rc);
    auto out = torch::empty({128}, torch::dtype(torch::kUInt8));
    memcpy(out.data_ptr(), &tm, 128);
    return out;
}
"""
# owl / nrl (decc_s10), T 33..256: owl = o-proj + first boundary (128 CTAs; per-token sums red.add'ed into 4 replicas,
# one grid barrier); nrl = pre-expert RMSNorm + top-8 routing from the FP32 [pooler | router hi | router lo] GEMM output.
_S10_CPP = r"""
int64_t owl(torch::Tensor wt, torch::Tensor x, torch::Tensor out, torch::Tensor stream,
            torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w, torch::Tensor new_stream,
            torch::Tensor sums, torch::Tensor ctr, double eps1, double eps2);
int64_t nrl(torch::Tensor pr, torch::Tensor lg, int64_t lo_off, torch::Tensor pe_w, torch::Tensor rbias, torch::Tensor xn, torch::Tensor ids,
            torch::Tensor twt, double peps, torch::Tensor ef, torch::Tensor et);
"""
_S10_CU = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
namespace owl_ns {
typedef unsigned long long u64;
typedef uint32_t u32;
__device__ __forceinline__ u32 su32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u64* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(su32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(su32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* bar, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(su32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma2d(u32 dst, const CUtensorMap* tm, int c0, int c1, u64* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(su32(bar)) : "memory");
}
__device__ __forceinline__ u64 desc(u32 saddr) {
  u64 d = 0;
  d |= (u64)((saddr & 0x3FFFF) >> 4);
  d |= (u64)1 << 16;
  d |= (u64)(1024 >> 4) << 32;
  d |= (u64)1 << 62;
  return d;
}
// m64n128k16 (NT / NWG == 128 in both instances)
__device__ __forceinline__ void mma128(float* d, u64 da, u64 db, int sc) {
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, %66, 0;\n wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(sc));
}
struct OwlP {
  const float* stream; const float* alpha; const float* beta; const float* pre_w;
  float* new_stream; __nv_bfloat16* out; float* sums; int* ctr;
  float eps1, eps2; int M, N;
};
// MODE 2192 in both instances (only names them): W + X ring stages, rotated K start, 4 sum replicas
template <int NT, int NWG, int ST, int MODE>
__global__ void __launch_bounds__(128 * NWG + 32, 1)
owl_kernel(const __grid_constant__ CUtensorMap tw, const __grid_constant__ CUtensorMap tx, OwlP p) {
  constexpr int KB = 16, WB = 64 * 128, XB = NT * 128, NTW = NT / NWG, NACC = NTW / 2;
  constexpr int RT = 128 * NWG, TPP = RT / 16, NP = NT / TPP, LDA = 68;
  constexpr int SST = WB + XB, XOFF = WB;
  const int kofs = (int)(blockIdx.x % KB);
  constexpr int NC = 4;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = (smem_raw + ((1024u - ((unsigned)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u));
  u64* full = reinterpret_cast<u64*>(smem);
  u64* empty = full + 16;
  u64* wbar = full + 32;
  const u32 rbase = su32(smem) + 1024;
  float* at = reinterpret_cast<float*>(smem + 1024);
  const int tid = threadIdx.x, lane = tid & 31;
  const int rt = blockIdx.x, N = p.N, M = p.M;
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NWG); }
    for (int j = 0; j < KB; ++j) mbar_init(&wbar[j], 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
    for (int s = 0; s < ST && s < KB; ++s) { mbar_expect_tx(&full[s], SST); tma2d(rbase + s * SST, &tw, 0, (rt * KB + (s + kofs) % KB) * 64, &full[s]); }
  }
  const int ct = tid;
  const int tl = ct & 15, tb = ct >> 4, col = rt * 64 + tl * 4;
  float4 sv[NP], al4 = make_float4(0.f, 0.f, 0.f, 0.f), be4 = al4, pw4 = al4;
  int epoch = 0;
  if (tid < RT) {
#pragma unroll
    for (int i = 0; i < NP; ++i) {
      const int tok = tb + TPP * i;
      sv[i] = tok < M ? __ldcs(reinterpret_cast<const float4*>(p.stream + (size_t)tok * N + col)) : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    al4 = *reinterpret_cast<const float4*>(p.alpha + col);
    be4 = *reinterpret_cast<const float4*>(p.beta + col);
    pw4 = *reinterpret_cast<const float4*>(p.pre_w + col);
    epoch = *reinterpret_cast<volatile int*>(p.ctr) / (int)gridDim.x;
  }
  __syncthreads();
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  if (tid >= RT) {
    if (tid == RT) {
      for (int kb = 0; kb < KB; ++kb) {
        const int s = kb % ST;
        if (kb >= ST) {
          mbar_wait(&empty[s], ((kb / ST) - 1) & 1);
          mbar_expect_tx(&full[s], SST);
          tma2d(rbase + s * SST, &tw, 0, (rt * KB + (kb + kofs) % KB) * 64, &full[s]);
        }
        tma2d(rbase + s * SST + XOFF, &tx, ((kb + kofs) % KB) * 64, 0, &full[s]);
      }
    }
  } else {
    const int cwarp = ct >> 5, cw = cwarp >> 2, wl = cwarp & 3, g = lane >> 2, t4 = lane & 3;
    float acc[NACC];
#pragma unroll
    for (int q = 0; q < NACC; ++q) acc[q] = 0.f;
#pragma unroll 1
    for (int kb = 0; kb < KB; ++kb) {
      const int s = kb % ST;
      mbar_wait(&full[s], (kb / ST) & 1);
      const u32 wa = rbase + s * SST, xa = rbase + s * SST + XOFF + cw * NTW * 128;
      asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) mma128(acc, desc(wa + kk * 32), desc(xa + kk * 32), (kb | kk) ? 1 : 0);
      asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
      if (kb > 0 && (ct & 127) == 0) mbar_arrive(&empty[(kb - 1) % ST]);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
    asm volatile("bar.sync 1, %0;" :: "n"(RT) : "memory");   // every consumer's wgmma smem reads are done
#pragma unroll
    for (int j = 0; j < NTW / 8; ++j)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int row = wl * 16 + g + ((c & 2) ? 8 : 0), tok = cw * NTW + 8 * j + 2 * t4 + (c & 1);
        at[tok * LDA + row] = acc[4 * j + c];
      }
    asm volatile("bar.sync 1, %0;" :: "n"(RT) : "memory");
    float* sums = p.sums + (epoch & 1) * (NC * 1024);
    float4* pr = reinterpret_cast<float4*>(smem + 1024 + 77824);
#pragma unroll
    for (int i = 0; i < NP; ++i) {
      const int tok = tb + TPP * i;
      const float4 s4 = sv[i], a = *reinterpret_cast<const float4*>(at + tok * LDA + tl * 4);
      float p0 = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
      float q1x = al4.x * s4.x, q1y = al4.y * s4.y, q1z = al4.z * s4.z, q1w = al4.w * s4.w;
      float q3x = be4.x * a.x, q3y = be4.y * a.y, q3z = be4.z * a.z, q3w = be4.w * a.w;
      float p1 = q1x * q1x + q1y * q1y + q1z * q1z + q1w * q1w;
      float p2 = q1x * q3x + q1y * q3y + q1z * q3z + q1w * q3w;
      float p3 = q3x * q3x + q3y * q3y + q3z * q3z + q3w * q3w;
      pr[tok * 16 + (tl ^ (tok & 15))] = make_float4(p0, p1, p2, p3);
    }
    asm volatile("bar.sync 1, %0;" :: "n"(RT) : "memory");
    for (int t = ct; t < M; t += RT) {
      float4 r = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int k = 0; k < 16; ++k) { const float4 u = pr[t * 16 + (k ^ (t & 15))]; r.x += u.x; r.y += u.y; r.z += u.z; r.w += u.w; }
      asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(sums + ((rt % NC) * 256 + t) * 4), "f"(r.x), "f"(r.y), "f"(r.z), "f"(r.w) : "memory");
    }
    asm volatile("bar.sync 1, %0;" :: "n"(RT) : "memory");
    const int G = gridDim.x;
    if (ct == 0) {
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.ctr) : "memory");
      const int target = (epoch + 1) * G;
      int v;
      do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p.ctr) : "memory"); } while (v - target < 0);
    }
    asm volatile("bar.sync 1, %0;" :: "n"(RT) : "memory");
    const float invH = 1.f / (float)N;
    float2* rr = reinterpret_cast<float2*>(smem + 1024 + 147456);
    for (int t = ct; t < M; t += RT) {
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int c = 0; c < NC; ++c) { const float4 u = __ldcg(reinterpret_cast<const float4*>(sums) + c * 256 + t); v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
      const float r1 = rsqrtf(v.x * invH + p.eps1);
      const float ss = fmaxf(v.y + 2.f * r1 * v.z + r1 * r1 * v.w, 0.f);
      rr[t] = make_float2(r1, rsqrtf(ss * invH + p.eps2));
    }
    asm volatile("bar.sync 1, %0;" :: "n"(RT) : "memory");
#pragma unroll
    for (int i = 0; i < NP; ++i) {
      const int tok = tb + TPP * i;
      if (tok < M) {
        const float2 r12 = rr[tok];
        const float r1 = r12.x, r2 = r12.y;
        const float4 s4 = sv[i], a = *reinterpret_cast<const float4*>(at + tok * LDA + tl * 4);
        float4 ns;
        ns.x = al4.x * s4.x + be4.x * (a.x * r1); ns.y = al4.y * s4.y + be4.y * (a.y * r1);
        ns.z = al4.z * s4.z + be4.z * (a.z * r1); ns.w = al4.w * s4.w + be4.w * (a.w * r1);
        *reinterpret_cast<float4*>(p.new_stream + (size_t)tok * N + col) = ns;
        __nv_bfloat162 h0 = __floats2bfloat162_rn(ns.x * r2 * pw4.x, ns.y * r2 * pw4.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(ns.z * r2 * pw4.z, ns.w * r2 * pw4.w);
        uint2 hv; hv.x = *reinterpret_cast<u32*>(&h0); hv.y = *reinterpret_cast<u32*>(&h1);
        *reinterpret_cast<uint2*>(p.out + (size_t)tok * N + col) = hv;
      }
    }
    float4* nx = reinterpret_cast<float4*>(p.sums + ((epoch + 1) & 1) * (NC * 1024));
    for (int i = rt * RT + ct; i < NC * 256; i += gridDim.x * RT) nx[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
}
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;
static void make_map(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_stride_elems, uint32_t box_rows) {
  if (!g_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_encode != nullptr, "owl: no cuTensorMapEncodeTiled");
  }
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {row_stride_elems * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "owl: tensor map encode failed ", (int)r);
}
template <int NT, int NWG, int ST>
static int launch_t(const torch::Tensor& wt, const torch::Tensor& x, const OwlP& p) {
  const int M = x.size(0), K = x.size(1);
  if (K != 1024) return 1;
  CUtensorMap tw, tx;
  make_map(&tw, wt.data_ptr(), (uint64_t)p.N * 16, 64, 64, 64);
  make_map(&tx, x.data_ptr(), M, K, x.stride(0), NT);
  const int smem = 1024 + 1024 + ST * (64 * 128 + NT * 128);
  auto kern = owl_kernel<NT, NWG, ST, 2192>;
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(p.N / 64); cfg.blockDim = dim3(128 * NWG + 32); cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; la[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = la; cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kern, tw, tx, p) == cudaSuccess ? 0 : 4;
}
}
int64_t owl(torch::Tensor wt, torch::Tensor x, torch::Tensor out, torch::Tensor stream,
            torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w, torch::Tensor new_stream,
            torch::Tensor sums, torch::Tensor ctr, double eps1, double eps2) {
  using namespace owl_ns;
  OwlP p;
  p.stream = stream.data_ptr<float>(); p.alpha = alpha.data_ptr<float>(); p.beta = beta.data_ptr<float>();
  p.pre_w = pre_w.data_ptr<float>(); p.new_stream = new_stream.data_ptr<float>();
  p.out = (__nv_bfloat16*)out.data_ptr(); p.sums = sums.data_ptr<float>(); p.ctr = ctr.data_ptr<int>();
  p.eps1 = (float)eps1; p.eps2 = (float)eps2; p.M = x.size(0); p.N = 8192;
  if (p.M <= 128) return launch_t<128, 1, 9>(wt, x, p);
  if (p.M <= 256) return launch_t<256, 2, 5>(wt, x, p);
  return 9;
}
namespace nrl_ns {
typedef uint32_t u32;
__global__ void __launch_bounds__(512) nrl_kernel(const float* __restrict__ pr, int ld, const float* __restrict__ lgp, int ldl, int lo_off, const float* __restrict__ pe_w,
                                                  const float* __restrict__ rbias, __nv_bfloat16* __restrict__ xn, int* __restrict__ ids,
                                                  float* __restrict__ tw, float peps, int* __restrict__ ef, int* __restrict__ et) {
  // s42 nrp: warps 8..15 route (otp's parallel top-8), warps 0..7 normalise (bit-identical reduction order)
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, t = blockIdx.x;
  __shared__ float s_red[16];
  __shared__ u32 s_ck[64];
  __shared__ float s_cs[64];
  __shared__ u32 s_sk[8];
  __shared__ float s_ss[8];
  if (warp >= 8) {
    const int e = tid - 256;
    const int etag = ((*(volatile int*)(ef + 1024) + 1) & 0xFFFFFF) << 8;   // ert: MoE generation tag
    const float rb = __ldg(rbias + e);
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;\n" ::);
    const float lg = __ldcg(lgp + (size_t)t * ldl + e) + (lo_off ? __ldcg(lgp + (size_t)t * ldl + lo_off + e) : 0.f);
    const float sc = 1.f / (1.f + expf(-lg * 0.1767766952966369f));
    const u32 bits = __float_as_uint(sc + rb);
    const u32 ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    const u32 key = (ord & 0xFFFFFF00u) | (u32)(255 - e);
    int cnt = 0;
#pragma unroll
    for (int o = 1; o < 32; ++o) cnt += (__shfl_sync(0xffffffffu, key, (lane + o) & 31) > key) ? 1 : 0;
    if (cnt < 8) { s_ck[(warp - 8) * 8 + cnt] = key; s_cs[(warp - 8) * 8 + cnt] = sc; }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    if (warp < 10) {
      const int c = e;      // 0..63
      const u32 mk = s_ck[c];
      int r = 0;
#pragma unroll 16
      for (int j = 0; j < 64; ++j) r += (s_ck[j] > mk) ? 1 : 0;
      if (r < 8) { s_sk[r] = mk; s_ss[r] = s_cs[c]; }
      asm volatile("bar.sync 2, 64;" ::: "memory");
      if (warp == 8 && lane < 8) {
        float wsum = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) wsum += s_ss[k];
        const int myid = 255 - (int)(s_sk[lane] & 255u);
        const float mysc = s_ss[lane];
        ids[t * 8 + lane] = myid; tw[t * 8 + lane] = mysc / (wsum + 1e-15f);
        asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(et + t * 8 + lane), "r"(etag | myid) : "memory");
      }
    }
    return;
  }
  const int fA = tid * 4, fB = 2048 + tid * 4, fC = 1024 + tid * 4, fD = 3072 + tid * 4;
  const float4 pw0 = __ldg(reinterpret_cast<const float4*>(pe_w + fA)), pw1 = __ldg(reinterpret_cast<const float4*>(pe_w + fB));
  const float4 pw2 = __ldg(reinterpret_cast<const float4*>(pe_w + fC)), pw3 = __ldg(reinterpret_cast<const float4*>(pe_w + fD));
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  const float* row = pr + (size_t)t * ld;
  float4 a = __ldcg(reinterpret_cast<const float4*>(row + fA));
  float4 b = __ldcg(reinterpret_cast<const float4*>(row + fB));
  float4 c = __ldcg(reinterpret_cast<const float4*>(row + fC));
  float4 d = __ldcg(reinterpret_cast<const float4*>(row + fD));
  a.x = __bfloat162float(__float2bfloat16(a.x)); a.y = __bfloat162float(__float2bfloat16(a.y));
  a.z = __bfloat162float(__float2bfloat16(a.z)); a.w = __bfloat162float(__float2bfloat16(a.w));
  b.x = __bfloat162float(__float2bfloat16(b.x)); b.y = __bfloat162float(__float2bfloat16(b.y));
  b.z = __bfloat162float(__float2bfloat16(b.z)); b.w = __bfloat162float(__float2bfloat16(b.w));
  c.x = __bfloat162float(__float2bfloat16(c.x)); c.y = __bfloat162float(__float2bfloat16(c.y));
  c.z = __bfloat162float(__float2bfloat16(c.z)); c.w = __bfloat162float(__float2bfloat16(c.w));
  d.x = __bfloat162float(__float2bfloat16(d.x)); d.y = __bfloat162float(__float2bfloat16(d.y));
  d.z = __bfloat162float(__float2bfloat16(d.z)); d.w = __bfloat162float(__float2bfloat16(d.w));
  float ss = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
  float s2 = c.x * c.x + c.y * c.y + c.z * c.z + c.w * c.w + d.x * d.x + d.y * d.y + d.z * d.z + d.w * d.w;
#pragma unroll
  for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); s2 += __shfl_xor_sync(0xffffffffu, s2, o); }
  if (lane == 0) { s_red[warp] = ss; s_red[warp + 8] = s2; }
  asm volatile("bar.sync 3, 256;" ::: "memory");
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < 16; ++w) tot += s_red[w];
  const float r = rsqrtf(tot / 4096.f + peps);
  __nv_bfloat162 h0 = __floats2bfloat162_rn(a.x * r * pw0.x, a.y * r * pw0.y);
  __nv_bfloat162 h1 = __floats2bfloat162_rn(a.z * r * pw0.z, a.w * r * pw0.w);
  __nv_bfloat162 h2 = __floats2bfloat162_rn(b.x * r * pw1.x, b.y * r * pw1.y);
  __nv_bfloat162 h3 = __floats2bfloat162_rn(b.z * r * pw1.z, b.w * r * pw1.w);
  __nv_bfloat162 h4 = __floats2bfloat162_rn(c.x * r * pw2.x, c.y * r * pw2.y);
  __nv_bfloat162 h5 = __floats2bfloat162_rn(c.z * r * pw2.z, c.w * r * pw2.w);
  __nv_bfloat162 h6 = __floats2bfloat162_rn(d.x * r * pw3.x, d.y * r * pw3.y);
  __nv_bfloat162 h7 = __floats2bfloat162_rn(d.z * r * pw3.z, d.w * r * pw3.w);
  *reinterpret_cast<uint2*>(xn + (size_t)t * 4096 + fA) = make_uint2(*reinterpret_cast<u32*>(&h0), *reinterpret_cast<u32*>(&h1));
  *reinterpret_cast<uint2*>(xn + (size_t)t * 4096 + fB) = make_uint2(*reinterpret_cast<u32*>(&h2), *reinterpret_cast<u32*>(&h3));
  *reinterpret_cast<uint2*>(xn + (size_t)t * 4096 + fC) = make_uint2(*reinterpret_cast<u32*>(&h4), *reinterpret_cast<u32*>(&h5));
  *reinterpret_cast<uint2*>(xn + (size_t)t * 4096 + fD) = make_uint2(*reinterpret_cast<u32*>(&h6), *reinterpret_cast<u32*>(&h7));
}
}
int64_t nrl(torch::Tensor pr, torch::Tensor lg, int64_t lo_off, torch::Tensor pe_w, torch::Tensor rbias, torch::Tensor xn, torch::Tensor ids,
            torch::Tensor twt, double peps, torch::Tensor ef, torch::Tensor et) {
  const int M = pr.size(0);
  if (pr.stride(1) != 1 || pr.size(1) < 4096 || lg.stride(1) != 1 || lg.size(1) < lo_off + 256 || lg.size(0) < M || xn.stride(0) != 4096) return 1;
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(M); c.blockDim = dim3(512); c.dynamicSmemBytes = 0;
  cudaLaunchAttribute la[1]; la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  c.stream = at::cuda::getCurrentCUDAStream().stream(); c.attrs = la; c.numAttrs = 1;
  return cudaLaunchKernelEx(&c, nrl_ns::nrl_kernel, (const float*)pr.data_ptr<float>(), (int)pr.stride(0), (const float*)lg.data_ptr<float>(), (int)lg.stride(0), (int)lo_off,
                            (const float*)pe_w.data_ptr<float>(), (const float*)rbias.data_ptr<float>(), (__nv_bfloat16*)xn.data_ptr(),
                            ids.data_ptr<int>(), twt.data_ptr<float>(), (float)peps, ef.data_ptr<int>(), et.data_ptr<int>()) == cudaSuccess ? 0 : 4;
}
"""
# bdl (decc_bdl), T 33..256: final boundary; reads the residual stream before griddepcontrol.wait.
_BDL_CPP = r"""
int64_t bdl(torch::Tensor branch, torch::Tensor stream, torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta,
            torch::Tensor pre_w, torch::Tensor out, torch::Tensor new_stream, double post_eps, double pre_eps);
"""
_BDL_CU = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
namespace bdl_ns {
template <int NTH, int VPT4, bool BF>   // <512, 4, true> (bf16 branch; BF only names the instance)
__global__ void __launch_bounds__(NTH, 2) bdl_kernel(const void* __restrict__ branch_, const float* __restrict__ stream,
    const float* __restrict__ post_w, const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ pre_w,
    __nv_bfloat16* __restrict__ out, float* __restrict__ new_stream, float post_eps, float pre_eps, int has_post) {
  constexpr int H = 8192, NW = NTH / 32;
  static_assert(NTH * VPT4 * 4 == H, "cover the row");
  __shared__ float s_a[NW], s_b[NW];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const float4* st4 = reinterpret_cast<const float4*>(stream + (size_t)t * H);
  float4 st[VPT4];
#pragma unroll
  for (int j = 0; j < VPT4; ++j) st[j] = __ldcs(st4 + tid + NTH * j);
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  float4 x[VPT4];
  const uint2* br2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(branch_) + (size_t)t * H);
#pragma unroll
  for (int j = 0; j < VPT4; ++j) {
    const uint2 v = __ldcg(br2 + tid + NTH * j);
    x[j] = make_float4(__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xffff0000u), __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xffff0000u));
  }
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < VPT4; ++j) {
    if (has_post) {
      const float4 p = __ldg(reinterpret_cast<const float4*>(post_w) + tid + NTH * j);
      x[j].x *= p.x; x[j].y *= p.y; x[j].z *= p.z; x[j].w *= p.w;
    }
    ss += x[j].x * x[j].x + x[j].y * x[j].y + x[j].z * x[j].z + x[j].w * x[j].w;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) s_a[warp] = ss;
  __syncthreads();
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) tot += s_a[w];
  const float r1 = rsqrtf(tot / H + post_eps);
  float ss2 = 0.f;
  float4* ns4 = reinterpret_cast<float4*>(new_stream + (size_t)t * H);
#pragma unroll
  for (int j = 0; j < VPT4; ++j) {
    const float4 a = __ldg(reinterpret_cast<const float4*>(alpha) + tid + NTH * j);
    const float4 b = __ldg(reinterpret_cast<const float4*>(beta) + tid + NTH * j);
    float4 n;
    n.x = a.x * st[j].x + b.x * (x[j].x * r1); n.y = a.y * st[j].y + b.y * (x[j].y * r1);
    n.z = a.z * st[j].z + b.z * (x[j].z * r1); n.w = a.w * st[j].w + b.w * (x[j].w * r1);
    ns4[tid + NTH * j] = n;
    x[j] = n;
    ss2 += n.x * n.x + n.y * n.y + n.z * n.z + n.w * n.w;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss2 += __shfl_xor_sync(0xffffffffu, ss2, o);
  if (lane == 0) s_b[warp] = ss2;
  __syncthreads();
  float tot2 = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) tot2 += s_b[w];
  const float r2 = rsqrtf(tot2 / H + pre_eps);
  uint2* o2 = reinterpret_cast<uint2*>(out + (size_t)t * H);
#pragma unroll
  for (int j = 0; j < VPT4; ++j) {
    const float4 pw = __ldg(reinterpret_cast<const float4*>(pre_w) + tid + NTH * j);
    __nv_bfloat162 h0 = __floats2bfloat162_rn(x[j].x * r2 * pw.x, x[j].y * r2 * pw.y);
    __nv_bfloat162 h1 = __floats2bfloat162_rn(x[j].z * r2 * pw.z, x[j].w * r2 * pw.w);
    uint2 v; v.x = *reinterpret_cast<uint32_t*>(&h0); v.y = *reinterpret_cast<uint32_t*>(&h1);
    o2[tid + NTH * j] = v;
  }
}
}
int64_t bdl(torch::Tensor branch, torch::Tensor stream, torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta,
            torch::Tensor pre_w, torch::Tensor out, torch::Tensor new_stream, double post_eps, double pre_eps) {
  const int T = branch.size(0);
  if (branch.size(1) != 8192 || branch.stride(0) != 8192 || stream.stride(0) != 8192 || branch.scalar_type() != at::kBFloat16) return 1;
  cudaLaunchConfig_t c = {};
  c.gridDim = dim3(T); c.blockDim = dim3(512); c.dynamicSmemBytes = 0; c.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute la[1]; la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = la; c.numAttrs = 1;
  const cudaError_t e = cudaLaunchKernelEx(&c, bdl_ns::bdl_kernel<512, 4, true>, (const void*)branch.data_ptr(), (const float*)stream.data_ptr<float>(),
      (const float*)post_w.data_ptr<float>(), (const float*)alpha.data_ptr<float>(), (const float*)beta.data_ptr<float>(), (const float*)pre_w.data_ptr<float>(),
      (__nv_bfloat16*)out.data_ptr(), new_stream.data_ptr<float>(), (float)post_eps, (float)pre_eps, 1);
  return e == cudaSuccess ? 0 : 4;
}
"""
# b1y (decc_b1y), T == 1: routing + pre-expert norm + the 8 experts (NVFP4 pack, W2 via tensor maps) + sliced unpooler
# (12-bit) + final boundary in one kernel (ws: y staging, partial sums, counters).
_OWX_CPP = r"""
int64_t owx(torch::Tensor wt, torch::Tensor x, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w,
            torch::Tensor abuf, torch::Tensor scal, torch::Tensor uvacc, torch::Tensor pw,
            std::vector<double> osc, std::vector<int64_t> tt, torch::Tensor rtc);
"""
_OWX_CU = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
typedef unsigned long long u64;
typedef uint32_t u32;
constexpr int OP_KB = 16;
__device__ __forceinline__ u32 op_smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void op_mbar_init(u64* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(op_smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void op_mbar_expect_tx(u64* bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(op_smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void op_mbar_wait(u64* bar, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(op_smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void op_tma2d(u32 dst, const CUtensorMap* tm, int c0, int c1, u64* bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"(tm), "r"(c0), "r"(c1), "r"(op_smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void op_bulk(u32 dst, const void* src, u32 bytes, u64* bar) {
  asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(op_smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void op_mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void op_mbar_arrive(u64* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(op_smem_u32(bar)) : "memory");
}
__device__ __forceinline__ uint4 op_dec8(uint2 L, u32 w, u32 T0) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(T0));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(T0));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    return r;
}
__device__ __forceinline__ void op_mma4(float* d, const uint4& a, u32 b0, u32 b1) { op_mma(d, a.x, a.y, a.z, a.w, b0, b1); }
__device__ __forceinline__ void op_csync() { asm volatile("bar.sync 1, 512;" ::: "memory"); }
static PFN_cuTensorMapEncodeTiled_v12000 g_op_encode = nullptr;
static void op_make_map(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint64_t row_stride_elems, uint32_t box_rows) {
  if (!g_op_encode) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_op_encode, cudaEnableDefault, &q);
    TORCH_CHECK(g_op_encode != nullptr, "owp: no cuTensorMapEncodeTiled");
  }
  cuuint64_t dims[2] = {cols, rows};
  cuuint64_t strides[1] = {row_stride_elems * 2};
  cuuint32_t box[2] = {64, box_rows};
  cuuint32_t es[2] = {1, 1};
  CUresult r = g_op_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "owp: tensor map encode failed ", (int)r);
}
// ---- owx (T == 1): o-proj + K-split pooler/router without grid barriers; co-resident with swin1b ---------------------------
// Pair p (cluster of 2, CTAs 2p / 2p+1) owns h columns [128p, 128p+128): CTA r of the pair computes a = o x on its 64 columns
// (mma.sync, o boxes preloaded in smem), u = w' alpha1 s0 and v = w' beta1 a (bf16, both CTAs of the pair get the pair's 128 via
// DSMEM st.async), so h = r2 (u + r1 v) never needs the global r1 / r2. Each CTA streams 144 of the 288 row blocks of the pair's
// 128-k block (12-bit pr pack chunks) with B = [u | v] and red.adds the (U, V) partials of each 16-row block into uvacc[4352][2]
// (router hi and lo rows of expert e both into row 4096 + e); sum(a^2), sum((a1 s)^2), sum(a1 b1 s a), sum((b1 a)^2) -> scal (red.v4).
// The consumer (b1y) forms pout = r2 (U + r1 V), logits likewise, s1 = a1 s0 + b1 r1 a, and zeroes uvacc / scal for the next call.
constexpr int OX_NW = 16, OX_D = 3, OX_CB = 3136;
constexpr int OX_OFF_R0 = 131072, OX_OFF_BAR = OX_OFF_R0 + OX_NW * OX_CB, OX_NBAR = 8 + 2 * OX_NW * OX_D;
constexpr int OX_OFF_UV = OX_OFF_BAR + OX_NBAR * 8, OX_SMEM = OX_OFF_UV + 512;
struct OwxParams {
  const float* stream; const float* alpha; const float* beta; const float* pre_w;
  float* abuf; float* scal; float* uvacc;
  const __nv_bfloat16* x;
  const uint8_t* PW;
  float osc[3]; u32 t0[3];
  int* rtc;   // b1y ctr[4]: one release increment per CTA once its router row blocks are reduced
};
__device__ __forceinline__ u32 ox_mapa(u32 a, u32 rank) {
  u32 r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r;
}
__device__ __forceinline__ void ox_st_async(u32 raddr, u32 v, u32 rbar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" :: "r"(raddr), "r"(v), "r"(rbar) : "memory");
}
__device__ __forceinline__ int ox_uvidx(int kk) {   // bf16 index of column kk (0..127) in the per-lane fragment layout
  const int q = kk >> 5, j = (kk >> 4) & 1, r = kk & 15;
  const int slot = (r < 8) ? (r & 1) : 2 + (r & 1), t = (r & 7) >> 1;
  return q * 32 + t * 8 + j * 4 + slot;
}
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(576, 1)
owx_kernel(const __grid_constant__ CUtensorMap tw, OwxParams p) {
  extern __shared__ __align__(16) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (op_smem_u32(smem_raw) & 1023u)) & 1023u);   // swizzled o boxes: 1024-aligned
  const u32 sbase = op_smem_u32(smem);
  u64* bars = reinterpret_cast<u64*>(smem + OX_OFF_BAR);
  __nv_bfloat16* uvs = reinterpret_cast<__nv_bfloat16*>(smem + OX_OFF_UV);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rt = blockIdx.x;
  u32 crank; asm volatile("mov.u32 %0, %cluster_ctarank;" : "=r"(crank));
  const int pair = rt >> 1;
  // per-warp chunks: row blocks rb = crank * 144 + warp * 9 + i (i < 9), k block = pair
  auto rb_of = [&](int w, int i) -> int {   // chunk 0: router row block, then 8 pooler row blocks
    return i == 0 ? 256 + (int)crank * 16 + w : (int)crank * 128 + w * 8 + i - 1;
  };
  auto chunk_ptr = [&](int w, int i) -> const uint8_t* {
    return p.PW + ((size_t)rb_of(w, i) * 64 + pair) * OX_CB;
  };
  auto slot_addr_w = [&](int w, int s) -> u32 {
    return s == 0 ? sbase + OX_OFF_R0 + w * OX_CB : sbase + w * ((OX_D - 1) * OX_CB) + (s - 1) * OX_CB;
  };
  float4 bs = make_float4(0.f, 0.f, 0.f, 0.f), ba = bs, bb = bs, bw = bs;
  const int bcol = rt * 64 + (lane & 15) * 4;
  if (warp == 0 && lane < 16) {
    bs = *reinterpret_cast<const float4*>(p.stream + bcol);
    ba = *reinterpret_cast<const float4*>(p.alpha + bcol);
    bb = *reinterpret_cast<const float4*>(p.beta + bcol);
    bw = *reinterpret_cast<const float4*>(p.pre_w + bcol);
  }
  if (tid == 0) {
    for (int i = 0; i < 4; ++i) op_mbar_init(&bars[i], 1);
    op_mbar_init(&bars[4], OX_NW);   // router chunks reduced (all consumer warps)
    op_mbar_init(&bars[5], OX_NW);
    op_mbar_init(&bars[6], 2);   // u/v: local arrive.expect_tx (partner's 256 B) + local writer arrive
    for (int i = 0; i < OX_NW * OX_D; ++i) { op_mbar_init(&bars[8 + i], 1); op_mbar_init(&bars[8 + OX_NW * OX_D + i], 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    op_mbar_expect_tx(&bars[6], 256);
  }
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (warp == OX_NW + 1) {   // signal warp: router row blocks of this CTA reduced -> rtc (release, gpu scope)
    if (lane == 0) {
      op_mbar_wait(&bars[4], 0);
      asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.rtc) : "memory");
    }
    return;
  }
  if (warp == OX_NW) {
    if (lane == 16) {
      for (int g2 = 0; g2 < 4; ++g2) {
        op_mbar_expect_tx(&bars[g2], 4 * 8192);
        for (int j = 0; j < 4; ++j) op_tma2d(sbase + (g2 * 4 + j) * 8192, &tw, 0, (rt * 16 + g2 * 4 + j) * 64, &bars[g2]);
      }
      return;
    }
    if (lane >= OX_NW) return;
    const int w = lane;
    u64* fb = bars + 8 + w * OX_D;
    u64* eb = bars + 8 + OX_NW * OX_D + w * OX_D;
    for (int i = 0; i < 9; ++i) {
      const int sl = i % OX_D, u = i / OX_D;
      if (i == 0) {
        for (int g2 = 0; g2 < 4; ++g2) op_mbar_wait(&bars[g2], 0);
      } else if (u == 0) {
        if (i == 1) { op_mbar_wait(&bars[5], 0); asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
      } else {
        op_mbar_wait(&eb[sl], (u32)((u - 1) & 1));
      }
      if (i >= 2) op_mbar_wait(&fb[(i - 2) % OX_D], (u32)(((i - 2) / OX_D) & 1));
      op_mbar_expect_tx(&fb[sl], OX_CB);
      op_bulk(slot_addr_w(w, sl), chunk_ptr(w, i), OX_CB, &fb[sl]);
    }
    return;
  }
  // ---------------- consumer warps 0..15
  asm volatile("griddepcontrol.wait;\n" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;\n" ::);
  const int g = lane >> 2, t4 = lane & 3;
  // x fragments (token 0 only: lanes g == 0), k = 64 warp + 16 ks + {2 t4, 2 t4 + 1, 8 + 2 t4, 9 + 2 t4}
  u32 xb[4][2];
  {
    const u32* xw = reinterpret_cast<const u32*>(p.x) + warp * 32 + t4;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      xb[ks][0] = g == 0 ? __ldcg(xw + ks * 8) : 0u;
      xb[ks][1] = g == 0 ? __ldcg(xw + ks * 8 + 4) : 0u;
    }
  }
  op_mbar_wait(&bars[warp >> 2], 0);
  float c[4][4];
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int q = 0; q < 4; ++q) c[mt][q] = 0.f;
  const u32 box = sbase + warp * 8192;
#pragma unroll
  for (int mt = 0; mt < 4; ++mt)
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
      const int row = mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, kc = ks * 2 + (lane >> 4);
      const u32 ad = box + row * 128 + ((kc ^ (row & 7)) << 4);
      u32 a0, a1, a2, a3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(ad));
      op_mma(c[mt], a0, a1, a2, a3, xb[ks][0], xb[ks][1]);
    }
  // partials (token 0 = column 0: lanes t4 == 0, c[.][0] row g, c[.][2] row g + 8) into the warp's own (consumed) o box
  float* part = reinterpret_cast<float*>(smem + warp * 8192);
  __syncwarp();
  if (t4 == 0) {
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) { part[mt * 16 + g] = c[mt][0]; part[mt * 16 + g + 8] = c[mt][2]; }
  }
  op_csync();
  if (warp != 0) {
    if (lane == 0) op_mbar_arrive(&bars[5]);
  } else {
    float4 a4 = make_float4(0.f, 0.f, 0.f, 0.f);
    if (lane < 16) {
#pragma unroll
      for (int w = 0; w < OX_NW; ++w) {
        const float4 v = *reinterpret_cast<const float4*>(smem + w * 8192 + lane * 16);
        a4.x += v.x; a4.y += v.y; a4.z += v.z; a4.w += v.w;
      }
    }
    __syncwarp();
    if (lane == 0) op_mbar_arrive(&bars[5]);
    float p0 = a4.x * a4.x + a4.y * a4.y + a4.z * a4.z + a4.w * a4.w;
    float p1 = ba.x * ba.x * bs.x * bs.x + ba.y * ba.y * bs.y * bs.y + ba.z * ba.z * bs.z * bs.z + ba.w * ba.w * bs.w * bs.w;
    float p2 = ba.x * bb.x * bs.x * a4.x + ba.y * bb.y * bs.y * a4.y + ba.z * bb.z * bs.z * a4.z + ba.w * bb.w * bs.w * a4.w;
    float p3 = bb.x * bb.x * a4.x * a4.x + bb.y * bb.y * a4.y * a4.y + bb.z * bb.z * a4.z * a4.z + bb.w * bb.w * a4.w * a4.w;
    // u / v (bf16) of this CTA's 64 columns -> local + partner smem (fragment layout of the pair's 128 columns)
    if (lane < 16) {
      const int kk = (int)crank * 64 + lane * 4;
      const int i0 = ox_uvidx(kk), i1 = ox_uvidx(kk + 2);
      __nv_bfloat162 u01 = __floats2bfloat162_rn(bw.x * ba.x * bs.x, bw.y * ba.y * bs.y);
      __nv_bfloat162 u23 = __floats2bfloat162_rn(bw.z * ba.z * bs.z, bw.w * ba.w * bs.w);
      __nv_bfloat162 v01 = __floats2bfloat162_rn(bw.x * bb.x * a4.x, bw.y * bb.y * a4.y);
      __nv_bfloat162 v23 = __floats2bfloat162_rn(bw.z * bb.z * a4.z, bw.w * bb.w * a4.w);
      const u32 U01 = *reinterpret_cast<u32*>(&u01), U23 = *reinterpret_cast<u32*>(&u23);
      const u32 V01 = *reinterpret_cast<u32*>(&v01), V23 = *reinterpret_cast<u32*>(&v23);
      u32* uw = reinterpret_cast<u32*>(uvs);
      uw[i0 >> 1] = U01; uw[i1 >> 1] = U23; uw[(128 + i0) >> 1] = V01; uw[(128 + i1) >> 1] = V23;
      const u32 peer = crank ^ 1u;
      const u32 ub = ox_mapa(op_smem_u32(uvs), peer), rb = ox_mapa(op_smem_u32(&bars[6]), peer);
      ox_st_async(ub + i0 * 2, U01, rb); ox_st_async(ub + i1 * 2, U23, rb);
      ox_st_async(ub + (128 + i0) * 2, V01, rb); ox_st_async(ub + (128 + i1) * 2, V23, rb);
      *reinterpret_cast<float4*>(p.abuf + bcol) = a4;
    }
#pragma unroll
    for (int o = 8; o; o >>= 1) {
      p0 += __shfl_xor_sync(0xffffffffu, p0, o); p1 += __shfl_xor_sync(0xffffffffu, p1, o);
      p2 += __shfl_xor_sync(0xffffffffu, p2, o); p3 += __shfl_xor_sync(0xffffffffu, p3, o);
    }
    __syncwarp();
    if (lane == 0) {
      op_mbar_arrive(&bars[6]);
      asm volatile("red.global.add.v4.f32 [%0], {%1,%2,%3,%4};" :: "l"(p.scal), "f"(p0), "f"(p1), "f"(p2), "f"(p3) : "memory");
    }
  }
  // ---------------- pooler / router: 9 chunks (row blocks) of the pair's k block per warp
  op_mbar_wait(&bars[6], 0);
  uint4 xa[4];
  {
    const uint8_t* src = reinterpret_cast<const uint8_t*>(uvs) + (g == 1 ? 256 : 0) + t4 * 16;
#pragma unroll
    for (int s = 0; s < 4; ++s) xa[s] = g < 2 ? *reinterpret_cast<const uint4*>(src + s * 64) : make_uint4(0u, 0u, 0u, 0u);
  }
  u64* pbars = bars + 8 + warp * OX_D;
  u64* ebars = bars + 8 + OX_NW * OX_D + warp * OX_D;
  for (int i = 0; i < 9; ++i) {
    const int slot = i % OX_D;
    const int rb = rb_of(warp, i);
    op_mbar_wait(&pbars[slot], (i / OX_D) & 1);
    const u32 cb = slot_addr_w(warp, slot);
    const int reg = rb < 256 ? 0 : (rb < 272 ? 1 : 2);
    const u32 T0 = reg == 0 ? p.t0[0] : (reg == 1 ? p.t0[1] : p.t0[2]);
    float pacc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      uint4 a[4];
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint2 L; u32 wv;
        asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(L.x), "=r"(L.y) : "r"(cb + hf * 1536 + kk * 256 + lane * 8));
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(wv) : "r"(cb + hf * 1536 + 1024 + kk * 128 + lane * 4));
        a[kk] = op_dec8(L, wv, T0);
      }
      u32 npatch;
      asm volatile("ld.shared.u32 %0, [%1];" : "=r"(npatch) : "r"(cb + 3072 + hf * 32));
      for (u32 ip = 0; ip < npatch; ++ip) {
        u32 pw;
        asm volatile("ld.shared.u32 %0, [%1];" : "=r"(pw) : "r"(cb + 3072 + hf * 32 + 4 + 4 * ip));
        if ((int)(pw & 31) == lane) {
          const u32 fr = (pw >> 5) & 15, r = (pw >> 9) & 3, h = (pw >> 11) & 1, v = pw >> 16;
#pragma unroll
          for (int kk = 0; kk < 4; ++kk) {
            u32* R = reinterpret_cast<u32*>(&a[kk]);
#pragma unroll
            for (int rr = 0; rr < 4; ++rr)
              if (kk == (int)fr && rr == (int)r) R[rr] = h ? ((R[rr] & 0xFFFFu) | (v << 16)) : ((R[rr] & 0xFFFF0000u) | v);
          }
        }
      }
      op_mma4(pacc, a[0], xa[hf * 2].x, xa[hf * 2].y);
      op_mma4(pacc, a[1], xa[hf * 2].z, xa[hf * 2].w);
      op_mma4(pacc, a[2], xa[hf * 2 + 1].x, xa[hf * 2 + 1].y);
      op_mma4(pacc, a[3], xa[hf * 2 + 1].z, xa[hf * 2 + 1].w);
    }
    __syncwarp();
    if (lane == 0) op_mbar_arrive(&ebars[slot]);
    if (t4 == 0) {
      const float osc = reg == 0 ? p.osc[0] : (reg == 1 ? p.osc[1] : p.osc[2]);
      int r0 = rb * 16 + g, r1 = r0 + 8;
      if (rb >= 256) { r0 = 4096 + ((r0 - 4096) & 255); r1 = 4096 + ((r1 - 4096) & 255); }
      asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(p.uvacc + 2 * r0), "f"(pacc[0] * osc), "f"(pacc[1] * osc) : "memory");
      asm volatile("red.global.add.v2.f32 [%0], {%1,%2};" :: "l"(p.uvacc + 2 * r1), "f"(pacc[2] * osc), "f"(pacc[3] * osc) : "memory");
    }
    if (i == 0) { __syncwarp(); if (lane == 0) op_mbar_arrive(&bars[4]); }
  }
}
int64_t owx(torch::Tensor wt, torch::Tensor x, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta, torch::Tensor pre_w,
            torch::Tensor abuf, torch::Tensor scal, torch::Tensor uvacc, torch::Tensor pw,
            std::vector<double> osc, std::vector<int64_t> tt, torch::Tensor rtc) {
  constexpr int N = 8192;
  if (x.size(0) != 1 || x.size(1) != 1024 || !x.is_contiguous() || abuf.numel() < N || scal.numel() < 4 || uvacc.numel() < 4352 * 2) return 1;
  if (pw.numel() != (int64_t)(4608 / 16) * (N / 128) * 3136) return 12;
  OwxParams p;
  p.stream = stream.data_ptr<float>(); p.alpha = alpha.data_ptr<float>(); p.beta = beta.data_ptr<float>();
  p.pre_w = pre_w.data_ptr<float>(); p.abuf = abuf.data_ptr<float>(); p.scal = scal.data_ptr<float>(); p.uvacc = uvacc.data_ptr<float>();
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.PW = (const uint8_t*)pw.data_ptr();
  p.rtc = rtc.data_ptr<int>() + 4;
  for (int r = 0; r < 3; ++r) { p.osc[r] = (float)osc[r]; p.t0[r] = (u32)tt[2 * r]; }
  CUtensorMap tw;
  op_make_map(&tw, wt.data_ptr(), (uint64_t)N * OP_KB, 64, 64, 64);
  static bool attr = false;
  if (!attr) { cudaFuncSetAttribute(owx_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, OX_SMEM + 1024); attr = true; }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(N / 64); cfg.blockDim = dim3(576); cfg.dynamicSmemBytes = OX_SMEM + 1024;   // + alignment pad; with swin1b (48 KB) <= 228 KB
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = la; cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, owx_kernel, tw, p) == cudaSuccess ? 0 : 4;
}
"""
_B1Y_CPP = r"""
#include <torch/extension.h>
int64_t b1y_run(int64_t grid, int64_t smem, torch::Tensor w13q, torch::Tensor w13s, torch::Tensor w2q, torch::Tensor w2s,
                torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ctr,
                int64_t E, torch::Tensor lo, double gmul, double eps, torch::Tensor pe_w,
                torch::Tensor rbias, double peps, torch::Tensor ids, torch::Tensor tw, torch::Tensor wp, torch::Tensor wt, double osc,
                int64_t t0, torch::Tensor alpha, torch::Tensor beta, torch::Tensor post_w, torch::Tensor pre_w,
                torch::Tensor new_stream, torch::Tensor out, torch::Tensor fbuf, torch::Tensor part, double eps1, double eps2,
                int64_t c0b, torch::Tensor uvacc, torch::Tensor scal, torch::Tensor abuf, torch::Tensor s0, torch::Tensor al1, torch::Tensor be1,
                int64_t sc8);
"""
_B1Y_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define XST_ 4
#define XCR13 3
#define XCR2 4
#define XNSI 6
#include <cuda_bf16.h>
#include <stdint.h>
typedef unsigned int u32;
typedef unsigned long long u64;
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u64* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* bar, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, u32 bytes, u64* bar, u64 policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}
__device__ __forceinline__ u64 policy_evict_first() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ u64 policy_evict_last() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// SiLU as SGLang's silu_and_mul: g / (1 + e^-g) (ex2-based expf and a fast division: FP32-accurate to a few ulp)
__device__ __forceinline__ float silu_f(float g) { return __fdividef(g, 1.f + __expf(-g)); }
__device__ __forceinline__ void dq8(u32 qw, u32& r0, u32& r1, u32& r2, u32& r3) {
  const u32 M = 0x81C081C0u;   // GF(2)-linear code layout (V8_bit_map): r = M & f(qw)
  r0 = (qw << 2) & M;
  r1 = (qw << 6) & M;
  r2 = (qw ^ (qw >> 8)) & M;
  r3 = __funnelshift_r(qw, qw, 4) & M;
}
struct BxP {
  const float* pe_w; const float* rbias; float peps;
  int* ids_out; float* tw_out;
  const uint8_t* W; const uint8_t* WT; float osc; u32 T0;
  const float* alpha; const float* beta; const float* post_w; const float* pre_w;
  float* new_stream; __nv_bfloat16* out;
  float* fbuf; float* part;
  float eps1, eps2;
  u32 c0b;
  const float* uvacc; const float* scal; const float* abuf; const float* s0; const float* al1; const float* be1; float* uvz; float* s1buf;
};
__device__ __forceinline__ float2 bx_r12(const BxP& bp) {   // owx scalars -> (r1, r2) of the first boundary / pre-FFN norm
  const float4 t = __ldcg(reinterpret_cast<const float4*>(bp.scal));
  const float invH = 1.f / 8192.f;
  const float r1 = rsqrtf(t.x * invH + bp.eps1);
  const float ss = fmaxf(t.y + 2.f * r1 * t.z + r1 * r1 * t.w, 0.f);
  return make_float2(r1, rsqrtf(ss * invH + bp.eps2));
}
__device__ __forceinline__ uint4 bx_dec8(uint2 L, u32 w, u32 T0) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(T0));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(T0));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    return r;
}
__device__ __forceinline__ void bx_dec_chunk(uint4 (&a)[4], u32 cb, u32 tb, u32 T0, int lane) {
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    uint2 L; u32 w;
    asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(L.x), "=r"(L.y) : "r"(cb + kk * 256 + lane * 8));
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(w) : "r"(cb + 1024 + kk * 128 + lane * 4));
    a[kk] = bx_dec8(L, w, T0);
  }
  u32 np;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(np) : "r"(tb));
  np &= 7u;
  for (u32 i = 0; i < np; ++i) {
    u32 pw;
    asm volatile("ld.shared.u32 %0, [%1];" : "=r"(pw) : "r"(tb + 4 + 4 * i));
    if ((int)(pw & 31) == lane) {
      const u32 f = (pw >> 5) & 15, r = (pw >> 9) & 3, h = (pw >> 11) & 1, v = pw >> 16;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        u32* R = reinterpret_cast<u32*>(&a[kk]);
#pragma unroll
        for (int rr = 0; rr < 4; ++rr)
          if (kk == (int)f && rr == (int)r) R[rr] = h ? ((R[rr] & 0xFFFFu) | (v << 16)) : ((R[rr] & 0xFFFF0000u) | v);
      }
    }
  }
}
__device__ __forceinline__ void bx_cas(u32& a, u32& b) { const u32 hi = max(a, b), lo2 = min(a, b); a = hi; b = lo2; }
__device__ __forceinline__ int2 bx_route2(const BxP& bp, float* s_sc, int lo, int E, const float (&rb8)[8], bool live) {
  const int lane = threadIdx.x & 31;
  float lg[8];
  const float2 rr = bx_r12(bp);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float2 uv = __ldcg(reinterpret_cast<const float2*>(bp.uvacc) + 4096 + lane + 32 * j);
    lg[j] = rr.y * fmaf(rr.x, uv.y, uv.x);
  }
  u32 key[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int e = lane + 32 * j;
    const float sc = 1.f / (1.f + expf(-lg[j] * 0.1767766952966369f));
    s_sc[e] = sc;
    const u32 bits = __float_as_uint(sc + rb8[j]);
    const u32 ord = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    key[j] = (ord & 0xFFFFFF00u) | (u32)(255 - e);
  }
  bx_cas(key[0], key[1]); bx_cas(key[2], key[3]); bx_cas(key[4], key[5]); bx_cas(key[6], key[7]);
  bx_cas(key[0], key[2]); bx_cas(key[1], key[3]); bx_cas(key[4], key[6]); bx_cas(key[5], key[7]);
  bx_cas(key[1], key[2]); bx_cas(key[5], key[6]);
  bx_cas(key[0], key[4]); bx_cas(key[1], key[5]); bx_cas(key[2], key[6]); bx_cas(key[3], key[7]);
  bx_cas(key[2], key[4]); bx_cas(key[3], key[5]);
  bx_cas(key[1], key[2]); bx_cas(key[3], key[4]); bx_cas(key[5], key[6]);
  int mye = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const u32 w = __reduce_max_sync(0xffffffffu, key[0]);
    if (lane == k) mye = 255 - (int)(w & 255u);
    if (key[0] == w) {
#pragma unroll
      for (int j = 0; j < 7; ++j) key[j] = key[j + 1];
      key[7] = 0u;
    }
  }
  __syncwarp();
  const float mysc = (lane < 8) ? s_sc[mye] : 0.f;
  float wsum = mysc;
#pragma unroll
  for (int o = 4; o; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
  wsum = __shfl_sync(0xffffffffu, wsum, 0);
  const float mytw = mysc / (wsum + 1e-15f);
  int myid = -1;
  if (lane < 8) { const int a = mye - lo; myid = (a >= 0 && a < E) ? a : -1; }
  if (live && blockIdx.x == 0 && lane < 8) { bp.ids_out[lane] = mye; bp.tw_out[lane] = mytw; }
  return make_int2(myid, __float_as_int(mytw));
}
__device__ __forceinline__ void bx_norm(const BxP& bp, uint8_t* s_x, float* s_red8, const float4 (&pwv)[4]) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  float4 av[4];
  const float2 rr = bx_r12(bp);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float4 q0 = __ldcg(reinterpret_cast<const float4*>(bp.uvacc) + 2 * (tid + 256 * k));
    const float4 q1 = __ldcg(reinterpret_cast<const float4*>(bp.uvacc) + 2 * (tid + 256 * k) + 1);
    float4 a = make_float4(rr.y * fmaf(rr.x, q0.y, q0.x), rr.y * fmaf(rr.x, q0.w, q0.z), rr.y * fmaf(rr.x, q1.y, q1.x), rr.y * fmaf(rr.x, q1.w, q1.z));
    a.x = __bfloat162float(__float2bfloat16(a.x)); a.y = __bfloat162float(__float2bfloat16(a.y));
    a.z = __bfloat162float(__float2bfloat16(a.z)); a.w = __bfloat162float(__float2bfloat16(a.w));
    av[k] = a;
  }
  float ss = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) ss += av[k].x * av[k].x + av[k].y * av[k].y + av[k].z * av[k].z + av[k].w * av[k].w;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) s_red8[warp] = ss;
  for (int i = tid; i < 512; i += 256) *(uint4*)(s_x + 8192 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
  asm volatile("bar.sync 1, %0;" :: "r"(256) : "memory");
  float tot = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w) tot += s_red8[w];
  const float r = rsqrtf(tot * (1.f / 4096.f) + bp.peps);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int i = tid + 256 * k;
    const float4 pw = pwv[k];
    __nv_bfloat162 h0 = __floats2bfloat162_rn(av[k].x * r * pw.x, av[k].y * r * pw.y);
    __nv_bfloat162 h1 = __floats2bfloat162_rn(av[k].z * r * pw.z, av[k].w * r * pw.w);
    uint2 v; v.x = hmul2(*reinterpret_cast<u32*>(&h0), 0x71807180u); v.y = hmul2(*reinterpret_cast<u32*>(&h1), 0x71807180u);
    *(uint2*)(s_x + i * 8) = v;
  }
}
__device__ __forceinline__ void bx_dec_store(u32 cb, u32 tb, u32 dst, u32 T0, int lane) {
  uint4 a[4];
  bx_dec_chunk(a, cb, tb, T0, lane);
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
    asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" :: "r"(dst + kk * 512 + lane * 16), "r"(a[kk].x), "r"(a[kk].y), "r"(a[kk].z), "r"(a[kk].w) : "memory");
}
__device__ __forceinline__ void bx_pf(const BxP& bp, float* s_y, u64* ps) {
  u64& s_pf = *ps;
    const u32 SB = 64u * 64u * 1536u, per = ((SB / gridDim.x + 15u) / 16u) * 16u;
    const u32 b0 = blockIdx.x * per, b1 = min(SB, b0 + per);
    const u32 t0 = blockIdx.x * 16384u, t1 = min(64u * 64u * 32u, t0 + 16384u);
    const u32 tot = (b1 > b0 ? b1 - b0 : 0u) + (t1 > t0 ? t1 - t0 : 0u);
    mbar_expect_tx(&s_pf, tot);
    const u64 pol = policy_evict_last();
    for (u32 o = b0; o < b1; o += 16384u) bulk_g2s(s_y, bp.W + o, min(16384u, b1 - o), &s_pf, pol);
    if (t1 > t0) bulk_g2s(s_y, bp.WT + t0, t1 - t0, &s_pf, pol);
}
#define XNW 8
#define XSTG 36864
__device__ __forceinline__ bool mbar_test(u64* bar, u32 parity) {
  u32 r; asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}"
                      : "=r"(r) : "r"(smem_u32(bar)), "r"(parity) : "memory"); return r != 0u;
}
__device__ __forceinline__ void mma16816zx(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}
template<int ST, bool S8>
__global__ void __launch_bounds__((XNW + 2) * 32, 1)
moe_b1y(const uint8_t* __restrict__ w13q, const uint8_t* __restrict__ w13s,
        const uint8_t* __restrict__ w2q, const uint8_t* __restrict__ w2s,
        const float* __restrict__ gs13, const float* __restrict__ gs2, const float* __restrict__ nw,
        __nv_bfloat16* __restrict__ inter, float* __restrict__ ybuf, int* __restrict__ ctr,
        int E, const int* __restrict__ lo_p, float gmul, float eps, const __grid_constant__ BxP bp)
{
  constexpr int H = 4096, NW = XNW, NT = (XNW + 2) * 32;
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* s_i = smem + ST * XSTG;
  uint8_t* s_x = s_i + XNSI * 8192;
  uint8_t* s_z = s_x + 8192;
  float* stg = (float*)(s_z + 8192);
  __shared__ u64 full[ST], empty[ST], ibar[8], efull[2], eempty[2], s_ub[8], s_pf, s_ba;
  __shared__ int s_rid[8];
  __shared__ float s_g13[8], s_g2[8], s_rtw[8], s_twl[8], s_red8[8], s_sc[256];
  __shared__ float2 s_bs2[32];
  __shared__ int s_n2;
  float* ssq = (float*)(ctr + 8);
  int* ctr13 = ctr + 16;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int G = gridDim.x, b = blockIdx.x;
  constexpr int CB = 1536, NCH = 64, OFF_C = 2048, OFF_D = 53248, OFF_R = 118784, OFF_Y = 135168, OFF_RD = 200704;
  constexpr bool bnd = true;   // grid = 128 CTAs
  const int bcol = b * 64 + lane * 2;
  const int rbk = b >> 1, kh = b & 1;
  const int ep = __ldcg(ctr + 3) & 1;   // stable during the call (written only by the previous call's last CTA)
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], NW); }
    for (int s = 0; s < 8; ++s) { mbar_init(&ibar[s], 1); mbar_init(&s_ub[s], 1); }
    mbar_init(&efull[0], NW); mbar_init(&efull[1], NW); mbar_init(&eempty[0], 1); mbar_init(&eempty[1], 1);
    mbar_init(&s_pf, 1); mbar_init(&s_ba, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    bx_pf(bp, reinterpret_cast<float*>(s_i), &s_pf);
  }
  float4 pwv[4];
  float rb8[8];
  int lo_e = 0;
  if (warp < NW) {
#pragma unroll
    for (int q = 0; q < 4; ++q) pwv[q] = __ldg(reinterpret_cast<const float4*>(bp.pe_w) + tid + 256 * q);
  } else if (warp == NW) {
    lo_e = __ldg(lo_p);   // issued before the block barrier (one round trip less before the early routing)
#pragma unroll
    for (int j = 0; j < 8; ++j) rb8[j] = __ldg(bp.rbias + lane + 32 * j);
  }
  if (b < 4 && warp < 4) asm volatile("prefetch.global.L2 [%0];" :: "l"(nw + (b * 4 + warp) * 256 + lane * 8));
  __syncthreads();
  const int lo = warp == NW ? lo_e : lo_p[0];
  int myid = -1;
  float mytw = 0.f;
  if (warp == NW) {
    int early = 0;   // owx counted all 128 CTAs' router rows (+ scalars) -> route live before the grid dependency wait
    if (lane == 0) {
      u64 t0_, t_; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t0_));
      while (true) {
        if (ld_acquire(ctr + 4) >= 128) { early = 1; break; }
        asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t_));
        if (t_ - t0_ > 20000ull) break;
        __nanosleep(256);
      }
    }
    early = __shfl_sync(0xffffffffu, early, 0);
#pragma unroll 1
    for (int pass = early; pass < 2; ++pass) {
      if (pass && !early) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
      const int2 rr = bx_route2(bp, s_sc, lo, E, rb8, pass != 0); myid = rr.x; mytw = __int_as_float(rr.y);
    }
    if (lane < 8) { s_rid[lane] = myid; s_rtw[lane] = mytw; }
    __syncwarp();
  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    if (warp < NW) bx_norm(bp, s_x, s_red8, pwv);
  }
  if (warp != NW) {
    asm volatile("bar.sync 2, %0;" :: "r"(NT) : "memory");
    myid = (lane < 8) ? s_rid[lane] : -1; mytw = s_rtw[lane & 7];
  }
  const u32 bal = __ballot_sync(0xffffffffu, myid >= 0);
  const int L = __popc(bal);
  const int nun = 2 * L;    // this CTA's units (grid = 128)
  auto pair_e = [&](int l) -> int {
    const bool mine = (myid >= 0) && (__popc(bal & ((1u << lane) - 1u)) == l);
    return __shfl_sync(0xffffffffu, myid, __ffs(__ballot_sync(0xffffffffu, mine)) - 1);
  };
  auto unit_of = [&](int k) -> int {
    return (k < L) ? (k << 16) : ((1 << 24) | ((k - L) << 16));
  };
  if (warp == NW) {
    const u64 pol = policy_evict_first();
    {
      const int p = (lane < L) ? __fns(bal, 0, lane + 1) : 0;
      const int ee = __shfl_sync(0xffffffffu, myid, p);
      const float twp = __shfl_sync(0xffffffffu, mytw, p);
      if (lane < L) s_twl[lane] = twp;
      (void)ee;
    }
    __syncwarp();
    asm volatile("bar.arrive 2, %0;" :: "r"(NT) : "memory");
    int it = 0;
    bool pfw = true;
    auto issue_inter = [&](int l) {
      if (lane == 0) {
        if (pfw) { mbar_wait(&s_pf, 0); pfw = false; }
        const int bi = l % XNSI;
        fence_proxy_async();
        mbar_expect_tx(&ibar[bi], 8192);
        bulk_g2s(s_i + bi * 8192, inter + (size_t)l * 4096, 8192, &ibar[bi], policy_evict_last());
      }
      __syncwarp();
    };
    for (int l = 0; l < (nun >> 1); ++l) {
      const int u = l << 16;
      const int e = pair_e(l);
      {
        for (int s = 0; s < 4; ++s, ++it) {
          const int slot = it % ST;
          if (it >= XCR13) mbar_wait(&empty[(it - XCR13) % ST], ((it - XCR13) / ST) & 1);
          if (lane == 0) {
            mbar_expect_tx(&full[slot], S8 ? XSTG : XSTG - 1024);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
              const size_t mo = (size_t)(e * 8 + s * 2 + c) * 512 + b * 4;
              bulk_g2s(smem + slot * XSTG + c * 16384, w13q + mo * 4096, 16384, &full[slot], pol);
              if constexpr (S8) bulk_g2s(smem + slot * XSTG + 32768 + c * 2048, w13s + mo * 512, 2048, &full[slot], pol);
              else bulk_g2s(smem + slot * XSTG + 32768 + c * 1536, w13s + mo * 384, 1536, &full[slot], pol);
            }
          }
          __syncwarp();
        }
      }
    }
    for (int l = 0; l < (nun >> 1); ++l) {
      const int u = (1 << 24) | (l << 16);
      const int e = pair_e(l);
      {
        bool need = true;
        for (int s = 0; s < 2; ++s, ++it) {
          const int slot = it % ST;
          {
            const int js = (it - XCR2) % ST;
            const u32 par = ((it - XCR2) / ST) & 1;
            while (need) {
              int ok = 0;
              if (lane == 0) ok = mbar_test(&empty[js], par) ? 2 : ((ld_acquire(ctr13 + l) >= 4096) ? 1 : 0);
              ok = __shfl_sync(0xffffffffu, ok, 0);
              if (ok == 1) { issue_inter(l); need = false; }
              if (ok == 2) break;
            }
            mbar_wait(&empty[js], par);
          }
          if (lane == 0) {
            mbar_expect_tx(&full[slot], S8 ? XSTG : XSTG - 1024);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
              const size_t mo = (size_t)(e * 8 + s * 4 + c) * 256 + b * 2;
              bulk_g2s(smem + slot * XSTG + c * 8192, w2q + mo * 4096, 8192, &full[slot], pol);
              if constexpr (S8) bulk_g2s(smem + slot * XSTG + 32768 + c * 1024, w2s + mo * 512, 1024, &full[slot], pol);
              else bulk_g2s(smem + slot * XSTG + 32768 + c * 768, w2s + mo * 384, 768, &full[slot], pol);
            }
          }
          __syncwarp();
        }
        if (need) {
          if (lane == 0) { while (ld_acquire(ctr13 + l) < 4096) __nanosleep(20); }
          __syncwarp();
          issue_inter(l);
        }
      }
    }
    if (pfw && lane == 0) mbar_wait(&s_pf, 0);
    __syncwarp();
  } else if (warp < NW) {
    asm volatile("bar.sync 1, %0;" :: "r"(NW * 32) : "memory");
    const int g = lane >> 2, t4 = lane & 3;
    const int loff16 = ((((t4 >> 1) << 4) + ((g ^ ((t4 >> 1) << 1)) << 1) + (t4 & 1)) << 4);
    int it = 0, nu = 0;
    for (; nu < nun; ++nu) {
      const int u = unit_of(nu);
      const int par = nu & 1;
      const int typ = u >> 24, l = (u >> 16) & 0xff;
      const int npair = typ ? 1 : 2;
      const int wr = warp & (npair - 1), wk = warp / npair;
      const int kcw = wk >> 1, kg0 = (wk & 1) * 2;
      const int cb = typ ? 8192 : 16384;
      const int woff = kcw * cb + (2 * wr * 4 + kg0) * 1024 + loff16;
      const int soff = S8 ? 32768 + kcw * (cb >> 3) + wr * 1024 + kg0 * 128 + (t4 & 1) * 64 + g * 8   // 8-bit pack [mt][kg][s][g][8 B]
                          : 32768 + kcw * ((cb >> 3) * 3 / 4) + (wr * 2 + (wk & 1)) * 384 + lane * 4;
      const int bstride = typ ? 4096 : 2048;
      const int nst = typ ? 2 : 4;
      const uint8_t* bb = typ ? (s_i + (l % XNSI) * 8192) : s_x;
      u32 offA[8];
      #pragma unroll
      for (int bq = 0; bq < 8; ++bq)
        offA[bq] = (u32)((((g == (bq >> 2) * 4 + t4) ? bb : s_z) - smem) + (bq >> 2) * 128 + t4 * 32 + (bq & 3) * 8 + kcw * 1024 + kg0 * 256);
      if (typ) mbar_wait(&ibar[l % XNSI], (l / XNSI) & 1);
      float yA[2][4];
      #pragma unroll
      for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int i = 0; i < 4; ++i) yA[m][i] = 0.f;
      #pragma unroll 1
      for (int s = 0; s < nst; ++s, ++it) {
        const int slot = it % ST;
        mbar_wait(&full[slot], (it / ST) & 1);
        const uint8_t* ws = smem + slot * XSTG;
        uint4 w[2][2][2];
        u32 cw0 = 0, cw1 = 0, cw2 = 0;
        uint2 sb8[2][2];
        if constexpr (S8) {
          #pragma unroll
          for (int gi = 0; gi < 2; ++gi)
            #pragma unroll
            for (int m = 0; m < 2; ++m) sb8[gi][m] = *(const uint2*)(ws + soff + m * 512 + gi * 128);
        } else { cw0 = *(const u32*)(ws + soff); cw1 = *(const u32*)(ws + soff + 128); cw2 = *(const u32*)(ws + soff + 256); }
        #pragma unroll
        for (int gi = 0; gi < 2; ++gi)
          #pragma unroll
          for (int m = 0; m < 2; ++m) {
            w[gi][m][0] = *(const uint4*)(ws + woff + m * 4096 + gi * 1024);
            w[gi][m][1] = *(const uint4*)(ws + woff + m * 4096 + gi * 1024 + 512);
          }
        const uint8_t* bs = smem + s * bstride;
        float c[2][2][4];
        #pragma unroll
        for (int gi = 0; gi < 2; ++gi)
          #pragma unroll
          for (int bq = 0; bq < 8; ++bq) {
            const uint2 bx = *(const uint2*)(bs + offA[bq] + gi * 256);
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
              const uint4 ww = w[gi][m][bq >> 2];
              const u32 qw = ((bq & 3) == 0) ? ww.x : ((bq & 3) == 1) ? ww.y : ((bq & 3) == 2) ? ww.z : ww.w;
              u32 r0, r1, r2, r3;
              dq8(qw, r0, r1, r2, r3);
              if (bq == 0) mma16816zx(c[gi][m], r0, r1, r2, r3, bx.x, bx.y);
              else mma16816(c[gi][m], r0, r1, r2, r3, bx.x, bx.y);
            }
          }
        __syncwarp();
        if (lane == 0) mbar_arrive(&empty[slot]);
        #pragma unroll
        for (int gi = 0; gi < 2; ++gi)
          #pragma unroll
          for (int m = 0; m < 2; ++m) {
            float s0, s1, s2, s3;
            if constexpr (S8) {   // bytes (qd = t4 >> 1): [l2 0 rh 0, l2 0 rh 1, l2 1 rh 0, l2 1 rh 1] -> c[0], c[2], c[1], c[3]
              const u32 pb = __byte_perm(sb8[gi][m].x, sb8[gi][m].y, (t4 >> 1) ? 0x7632u : 0x5410u);
              s0 = __uint_as_float(((pb << 20) & 0x0FF00000u) + bp.c0b);
              s1 = __uint_as_float(((pb << 4) & 0x0FF00000u) + bp.c0b);
              s2 = __uint_as_float(((pb << 12) & 0x0FF00000u) + bp.c0b);
              s3 = __uint_as_float(((pb >> 4) & 0x0FF00000u) + bp.c0b);
            } else {
            const u32 cbs = (cw2 & (0x1Fu << 20)) + bp.c0b;
            float sx[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int sl = (gi * 2 + m) * 4 + j, o = (sl % 6) * 5;
              const u32 wd = (sl / 6 == 0) ? cw0 : (sl / 6 == 1) ? cw1 : cw2;
              const u32 mm = wd & (0x1Fu << o);
              sx[j] = __uint_as_float((o <= 20) ? mm * (1u << (20 - o)) + cbs : __umulhi(mm, 1u << (52 - o)) + cbs);
            }
            s0 = sx[0]; s1 = sx[1]; s2 = sx[2]; s3 = sx[3];
            }
            yA[m][0] = fmaf(s0, c[gi][m][0], yA[m][0]); yA[m][1] = fmaf(s1, c[gi][m][1], yA[m][1]);
            yA[m][2] = fmaf(s2, c[gi][m][2], yA[m][2]); yA[m][3] = fmaf(s3, c[gi][m][3], yA[m][3]);
          }
      }
      float acc[2][2];
      #pragma unroll
      for (int m = 0; m < 2; ++m) {
        float v0 = yA[m][0] + yA[m][1], v1 = yA[m][2] + yA[m][3];
        v0 += __shfl_xor_sync(0xffffffffu, v0, 1); v0 += __shfl_xor_sync(0xffffffffu, v0, 2);
        v1 += __shfl_xor_sync(0xffffffffu, v1, 1); v1 += __shfl_xor_sync(0xffffffffu, v1, 2);
        acc[m][0] = v0; acc[m][1] = v1;
      }
      mbar_wait(&eempty[par], ((nu >> 1) - 1) & 1);
      float* dst = stg + (par * NW + warp) * 128;
      #pragma unroll
      for (int i = 0; i < 4; ++i) dst[i * 32 + lane] = acc[i >> 1][i & 1];
      __syncwarp();
      if (lane == 0) mbar_arrive(&efull[par]);
    }
  } else {
    {
      const int p = (lane < L) ? __fns(bal, 0, lane + 1) : 0;
      const int ee = __shfl_sync(0xffffffffu, myid, p);
      if (lane < L) { s_g13[lane] = __ldg(gs13 + ee) * gmul; s_g2[lane] = __ldg(gs2 + ee) * gmul; }
      __syncwarp();
    }
    if (bnd) {   // s1 of this CTA's 64 columns (needs owx's abuf / scal: this warp did griddepcontrol.wait)
      const float r1o = bx_r12(bp).x;
      const float2 s0 = __ldg(reinterpret_cast<const float2*>(bp.s0 + bcol)), aa = __ldcg(reinterpret_cast<const float2*>(bp.abuf + bcol));
      const float2 a1 = __ldg(reinterpret_cast<const float2*>(bp.al1 + bcol)), b1 = __ldg(reinterpret_cast<const float2*>(bp.be1 + bcol));
      const float2 bs1 = make_float2(a1.x * s0.x + b1.x * (aa.x * r1o), a1.y * s0.y + b1.y * (aa.y * r1o));
      if (bcol < 1024) *reinterpret_cast<float2*>(bp.s1buf + bcol) = bs1;
      s_bs2[lane] = bs1;
    }
    const int g = lane >> 2, q = lane & 3;
    int n2 = 0;
    for (int k = 0; k < nun; ++k) {
      const int par = k & 1;
      mbar_wait(&efull[par], (k >> 1) & 1);
      const int u = unit_of(k);
      const int typ = u >> 24, l = (u >> 16) & 0xff;
      const float* sp = stg + par * NW * 128;
      if (typ == 0) {
        const int wr = q >> 1, h = q & 1;
        float hg = 0.f, hu = 0.f;
        #pragma unroll
        for (int wk = 0; wk < 4; ++wk) { hg += sp[(wr + 2 * wk) * 128 + (0 + h) * 32 + g * 4]; hu += sp[(wr + 2 * wk) * 128 + (2 + h) * 32 + g * 4]; }
        __syncwarp();
        if (lane == 0) mbar_arrive(&eempty[par]);
        const float gsv = s_g13[l];
        const float v = __bfloat162float(__float2bfloat16_rn(silu_f(hg * gsv) * (hu * gsv))) * 1.2676506002282294e30f;
        inter[(size_t)l * 4096 + b * 32 + wr * 16 + g + 8 * h] = __float2bfloat16_rn(v);
        __syncwarp();
        if (lane == 0) red_release(ctr13 + l, 32);
      } else {
        const int m = q >> 1, h = q & 1;
        float a = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) a += sp[w * 128 + (m * 2 + h) * 32 + g * 4];
        __syncwarp();
        if (lane == 0) mbar_arrive(&eempty[par]);
        const int row = b * 32 + m * 16 + g + 8 * h;
        const float yv = __bfloat162float(__float2bfloat16_rn(a * s_g2[l]));
        ybuf[(size_t)l * 4096 + row] = yv;
        const float vn = yv * __ldg(nw + row);
        float ss = vn * vn;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) atomicAdd(ssq + l, ss);
        ++n2;
      }
    }
    if (lane == 0) s_n2 = n2;
  }
  float* fcur = bp.fbuf + ep * 1024;
  __syncthreads();
  float2 bs = make_float2(0.f, 0.f), ba = make_float2(0.f, 0.f), bb = make_float2(0.f, 0.f), bw = make_float2(0.f, 0.f);
  if (bnd && warp == 0) {
    bs = s_bs2[lane];
    ba = __ldg(reinterpret_cast<const float2*>(bp.alpha + bcol));
    bb = __ldg(reinterpret_cast<const float2*>(bp.beta + bcol));
    bw = __ldg(reinterpret_cast<const float2*>(bp.pre_w + bcol));
  }
  float4 nwv[2];
  if (bnd && warp < NW) {
#pragma unroll
    for (int q2 = 0; q2 < 2; ++q2) nwv[q2] = __ldg(reinterpret_cast<const float4*>(nw + kh * 2048 + warp * 256 + lane * 8) + q2);
  }
  if (L == 0) {   // no local expert: y == 0, unpooler output f == 0 exactly -> boundary only (same arithmetic, f = 0 * post_w)
    if (b == G - 1) for (int i = tid; i < 1024; i += NT) bp.fbuf[(ep ^ 1) * 1024 + i] = 0.f;   // next call's accumulator
    float A0 = ba.x * ba.x * bs.x * bs.x + ba.y * ba.y * bs.y * bs.y;
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) A0 += __shfl_xor_sync(0xffffffffu, A0, o2);
    if (tid == 0) __stcg(bp.part + b, A0);
    float* rd0 = reinterpret_cast<float*>(smem + OFF_RD);
    __syncthreads();
    if (tid == 0) {
      red_release(&ctr[2], 1);
      while (ld_acquire(&ctr[2]) < G) __nanosleep(20);
    }
    __syncthreads();
  {
    float4* z = reinterpret_cast<float4*>(bp.uvz);
    for (int i = b * NT + tid; i < 4352 / 2; i += G * NT) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (b == 0 && tid == 0) *reinterpret_cast<float4*>(const_cast<float*>(bp.scal)) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
    int exit0 = 0;
    if (tid == 0) exit0 = atomicAdd(&ctr[1], 1);
    if (bnd) {
      float PA = 0.f;
      if (tid < 256 && tid < G) PA = __ldcg(bp.part + tid);
#pragma unroll
      for (int o2 = 16; o2; o2 >>= 1) PA += __shfl_xor_sync(0xffffffffu, PA, o2);
      if (lane == 0 && warp < NW) rd0[600 + warp * 4] = PA;
      __syncthreads();
      if (warp == 0) {
        float tx = 0.f;
#pragma unroll
        for (int w = 0; w < NW; ++w) tx += rd0[600 + w * 4];
        const float ty = 0.f, tz = 0.f, tw = 0.f;
        const float invH = 1.f / 8192.f;
        const float r1 = rsqrtf(ty * invH + bp.eps1);
        const float ss = fmaxf(tx + 2.f * r1 * tz + r1 * r1 * tw, 0.f);
        const float r2 = rsqrtf(ss * invH + bp.eps2);
        float2 f = make_float2(0.f, 0.f);
        if (bcol < 1024) {
          const float2 pw2 = __ldg(reinterpret_cast<const float2*>(bp.post_w + bcol));
          f.x = 0.f * pw2.x; f.y = 0.f * pw2.y;
        }
        float2 ns;
        ns.x = ba.x * bs.x + bb.x * (f.x * r1); ns.y = ba.y * bs.y + bb.y * (f.y * r1);
        *reinterpret_cast<float2*>(bp.new_stream + bcol) = ns;
        *reinterpret_cast<__nv_bfloat162*>(bp.out + bcol) = __floats2bfloat162_rn(ns.x * r2 * bw.x, ns.y * r2 * bw.y);
      }
    }
    if (tid == 0 && exit0 == G - 1) {
      ctr[0] = 0; ctr[1] = 0; ctr[2] = 0; ctr[3] = ctr[3] + 1; ctr[4] = 0;
#pragma unroll
      for (int l = 0; l < 8; ++l) { ssq[l] = 0.f; ctr13[l] = 0; }
    }
    return;
  }
  if (warp == NW + 1) {
    if (lane == 0) {
      if (s_n2) red_release(ctr, s_n2);
      if (bnd) {
        const u64 pol = policy_evict_first();
        for (int w = 0; w < 8; ++w) {
          const size_t c0 = (size_t)rbk * NCH + kh * 32 + w * 4;
          mbar_expect_tx(&s_ub[w], 4 * CB + 4 * 32);
          bulk_g2s(smem + OFF_C + w * 4 * CB, bp.W + c0 * CB, 4 * CB, &s_ub[w], pol);
          bulk_g2s(smem + w * 4 * 32, bp.WT + c0 * 32, 4 * 32, &s_ub[w], pol);
        }
      }
      while (ld_acquire(ctr) < 128 * L) __nanosleep(32);
      mbar_arrive(&s_ba);
    }
    __syncwarp();
  }
  if (bnd && warp == NW) {
    const u32 rs = smem_u32(smem + OFF_R);
#pragma unroll 1
    for (int i = lane; i < 1024; i += 32) {
      const int q2 = i >> 8, o = (i & 255) * 16;
      const float* src = (q2 == 0) ? bp.post_w : (q2 == 1) ? bp.s1buf : (q2 == 2) ? bp.alpha : bp.beta;
      if (q2 == 1) continue;   // s1 rows (written by CTAs 0..15 before their unit release) are staged after barrier A
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(rs + q2 * 4096 + o), "l"(reinterpret_cast<const char*>(src) + o) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  if (b == G - 1) for (int i = tid; i < 1024; i += NT) bp.fbuf[(ep ^ 1) * 1024 + i] = 0.f;   // next call's accumulator
  float* rd = reinterpret_cast<float*>(smem + OFF_RD);
  __nv_bfloat16* sy = reinterpret_cast<__nv_bfloat16*>(stg);
  if (!(bnd && warp < NW)) mbar_wait(&s_ba, 0);
  if (bnd && warp == NW) {
    const u32 rs = smem_u32(smem + OFF_R);
#pragma unroll 1
    for (int i = lane; i < 256; i += 32)
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(rs + 4096 + i * 16), "l"(reinterpret_cast<const char*>(bp.s1buf) + i * 16) : "memory");
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  if (bnd && warp < NW) {
    const u32 cb0 = smem_u32(smem + OFF_C + warp * 4 * CB), tb0 = smem_u32(smem + warp * 4 * 32);
    const u32 dd0 = smem_u32(smem + OFF_D + warp * 8192);
    bool dec = false;
    while (!mbar_test(&s_ba, 0)) {
      if (!dec && mbar_test(&s_ub[warp], 0)) {
#pragma unroll 1
        for (int ch = 0; ch < 4; ++ch) bx_dec_store(cb0 + ch * CB, tb0 + ch * 32, dd0 + ch * 2048, bp.T0, lane);
        dec = true;
      }
    }
    const int kl0 = warp * 256 + lane * 8, kg0 = kh * 2048 + kl0;
    const u32 ys = smem_u32(smem + OFF_Y) + ((warp * 32 + lane) * 32);
#pragma unroll 1
    for (int l = 0; l < L; ++l) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(ys + l * 8192), "l"(ybuf + (size_t)l * H + kg0) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(ys + l * 8192 + 16), "l"(ybuf + (size_t)l * H + kg0 + 4) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    float cfr = 0.f;
    if (lane < L) cfr = s_twl[lane] * rsqrtf(__ldcg(ssq + lane) * (1.f / H) + eps);
    if (!dec) {
      mbar_wait(&s_ub[warp], 0);
#pragma unroll 1
      for (int ch = 0; ch < 4; ++ch) bx_dec_store(cb0 + ch * CB, tb0 + ch * 32, dd0 + ch * 2048, bp.T0, lane);
    }
    asm volatile("cp.async.wait_all;" ::: "memory");
    float o[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j] = 0.f;
#pragma unroll 1
    for (int l = 0; l < L; ++l) {
      const float c = __shfl_sync(0xffffffffu, cfr, l);
      float v[8];
      asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "r"(ys + l * 8192));
      asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]) : "r"(ys + l * 8192 + 16));
#pragma unroll
      for (int j = 0; j < 8; ++j) o[j] += c * v[j];
    }
    {
      const float nf[8] = {nwv[0].x, nwv[0].y, nwv[0].z, nwv[0].w, nwv[1].x, nwv[1].y, nwv[1].z, nwv[1].w};
      uint4 ov;
      __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
      for (int j = 0; j < 4; ++j) oh[j] = __floats2bfloat162_rn(o[2 * j] * nf[2 * j], o[2 * j + 1] * nf[2 * j + 1]);
      *reinterpret_cast<uint4*>(sy + kl0) = ov;
    }
    __syncwarp();
    const int g = lane >> 2, t4 = lane & 3;
    const u32 db0 = smem_u32(smem + OFF_D + warp * 8192);
    float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
    for (int ch = 0; ch < 4; ++ch) {
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint4 a;
        asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(db0 + ch * 2048 + kk * 512 + lane * 16));
        const int k = warp * 256 + ch * 64 + kk * 16 + 2 * t4;
        const u32 x0 = (g == 0) ? *reinterpret_cast<const u32*>(sy + k) : 0u;
        const u32 x1 = (g == 0) ? *reinterpret_cast<const u32*>(sy + k + 8) : 0u;
        mma16816(acc[kk & 1], a.x, a.y, a.z, a.w, x0, x1);
      }
    }
    if (t4 == 0) { rd[warp * 16 + g] = acc[0][0] + acc[1][0]; rd[warp * 16 + 8 + g] = acc[0][2] + acc[1][2]; }
  }
  __syncthreads();
  if (bnd && tid < 16) {
    float v = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) v += rd[w * 16 + tid];
    atomicAdd(fcur + rbk * 16 + tid, v * bp.osc);
  }
  float A = ba.x * ba.x * bs.x * bs.x + ba.y * ba.y * bs.y * bs.y;
#pragma unroll
  for (int o2 = 16; o2; o2 >>= 1) A += __shfl_xor_sync(0xffffffffu, A, o2);
  if (tid == 0) __stcg(bp.part + b, A);
  __syncthreads();
  if (tid == 0) {
    red_release(&ctr[2], 1);
    while (ld_acquire(&ctr[2]) < G) __nanosleep(20);
  }
  if (bnd && warp == NW) asm volatile("cp.async.wait_all;" ::: "memory");
  __syncthreads();
  {
    float4* z = reinterpret_cast<float4*>(bp.uvz);
    for (int i = b * NT + tid; i < 4352 / 2; i += G * NT) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    if (b == 0 && tid == 0) *reinterpret_cast<float4*>(const_cast<float*>(bp.scal)) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  int exit_old = 0;
  if (tid == 0) exit_old = atomicAdd(&ctr[1], 1);
  if (bnd) {
    const float* rs = reinterpret_cast<const float*>(smem + OFF_R);
    float P1 = 0.f, P2 = 0.f, P3 = 0.f, PA = 0.f;
    if (tid < 256) {
      const float4 vv = __ldcg(reinterpret_cast<const float4*>(fcur) + tid);
      *reinterpret_cast<float4*>(rd + 1024 + 4 * tid) = vv;
      const float va[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int r = tid * 4 + j;
        const float f = __bfloat162float(__float2bfloat16(va[j])) * rs[r];
        const float s1 = rs[1024 + r], a = rs[2048 + r], bt = rs[3072 + r];
        P1 += f * f; P2 += a * bt * s1 * f; P3 += bt * bt * f * f;
      }
      if (tid < G) PA = __ldcg(bp.part + tid);
    }
#pragma unroll
    for (int o2 = 16; o2; o2 >>= 1) {
      P1 += __shfl_xor_sync(0xffffffffu, P1, o2); P2 += __shfl_xor_sync(0xffffffffu, P2, o2);
      P3 += __shfl_xor_sync(0xffffffffu, P3, o2); PA += __shfl_xor_sync(0xffffffffu, PA, o2);
    }
    if (lane == 0 && warp < NW) { rd[600 + warp * 4] = PA; rd[601 + warp * 4] = P1; rd[602 + warp * 4] = P2; rd[603 + warp * 4] = P3; }
    __syncthreads();
    if (warp == 0) {
      float4 tot = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) { tot.x += rd[600 + w * 4]; tot.y += rd[601 + w * 4]; tot.z += rd[602 + w * 4]; tot.w += rd[603 + w * 4]; }
      const float invH = 1.f / 8192.f;
      const float r1 = rsqrtf(tot.y * invH + bp.eps1);
      const float ss = fmaxf(tot.x + 2.f * r1 * tot.z + r1 * r1 * tot.w, 0.f);
      const float r2 = rsqrtf(ss * invH + bp.eps2);
      float2 f = make_float2(0.f, 0.f);
      if (bcol < 1024) {
        const float2 fv = *reinterpret_cast<const float2*>(rd + 1024 + bcol);
        f.x = __bfloat162float(__float2bfloat16(fv.x)) * rs[bcol]; f.y = __bfloat162float(__float2bfloat16(fv.y)) * rs[bcol + 1];
      }
      float2 ns;
      ns.x = ba.x * bs.x + bb.x * (f.x * r1); ns.y = ba.y * bs.y + bb.y * (f.y * r1);
      *reinterpret_cast<float2*>(bp.new_stream + bcol) = ns;
      *reinterpret_cast<__nv_bfloat162*>(bp.out + bcol) = __floats2bfloat162_rn(ns.x * r2 * bw.x, ns.y * r2 * bw.y);
    }
  }
  if (tid == 0) {
    if (exit_old == G - 1) {
      ctr[0] = 0; ctr[1] = 0; ctr[2] = 0; ctr[3] = ctr[3] + 1; ctr[4] = 0;
#pragma unroll
      for (int l = 0; l < 8; ++l) { ssq[l] = 0.f; ctr13[l] = 0; }
    }
  }
}
int64_t b1y_run(int64_t grid, int64_t smem, torch::Tensor w13q, torch::Tensor w13s, torch::Tensor w2q, torch::Tensor w2s,
                torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor inter, torch::Tensor ybuf, torch::Tensor ctr,
                int64_t E, torch::Tensor lo, double gmul, double eps, torch::Tensor pe_w,
                torch::Tensor rbias, double peps, torch::Tensor ids, torch::Tensor tw, torch::Tensor wp, torch::Tensor wt, double osc,
                int64_t t0, torch::Tensor alpha, torch::Tensor beta, torch::Tensor post_w, torch::Tensor pre_w,
                torch::Tensor new_stream, torch::Tensor out, torch::Tensor fbuf, torch::Tensor part, double eps1, double eps2,
                int64_t c0b, torch::Tensor uvacc, torch::Tensor scal, torch::Tensor abuf, torch::Tensor s0, torch::Tensor al1, torch::Tensor be1,
                int64_t sc8) {
  if (uvacc.numel() < 4352 * 2 || scal.numel() < 4 || abuf.numel() < 8192 + 1024) return 5;
  if (grid < 128 || grid > 132 || part.numel() < grid || fbuf.numel() < 2048 || ybuf.numel() < 8 * 4096 || inter.numel() < 8 * 4096 || ctr.numel() < 32) return 3;
  if (wp.numel() < (int64_t)64 * 64 * 1536 || wt.numel() < (int64_t)64 * 64 * 32) return 2;
  BxP p = {};
  p.pe_w = pe_w.data_ptr<float>(); p.rbias = rbias.data_ptr<float>();
  p.peps = (float)peps; p.ids_out = ids.data_ptr<int>(); p.tw_out = tw.data_ptr<float>();
  p.W = (const uint8_t*)wp.data_ptr(); p.WT = (const uint8_t*)wt.data_ptr(); p.osc = (float)osc; p.T0 = (u32)t0;
  p.alpha = alpha.data_ptr<float>(); p.beta = beta.data_ptr<float>();
  p.post_w = post_w.data_ptr<float>(); p.pre_w = pre_w.data_ptr<float>();
  p.new_stream = new_stream.data_ptr<float>(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.fbuf = fbuf.data_ptr<float>(); p.part = part.data_ptr<float>();
  p.eps1 = (float)eps1; p.eps2 = (float)eps2;
  p.c0b = (u32)c0b;   // C3X scale base (V8_c3x); sc8: 8-bit scale bytes, (CEXP - 100) << 23
  p.uvacc = uvacc.data_ptr<float>(); p.uvz = uvacc.data_ptr<float>(); p.scal = scal.data_ptr<float>(); p.abuf = abuf.data_ptr<float>();
  p.s0 = s0.data_ptr<float>(); p.al1 = al1.data_ptr<float>(); p.be1 = be1.data_ptr<float>(); p.s1buf = abuf.data_ptr<float>() + 8192;
  auto kern = sc8 ? moe_b1y<XST_, true> : moe_b1y<XST_, false>;
  static bool attr[2] = {false, false};
  if (!attr[sc8 ? 1 : 0]) {
    cudaFuncAttributes a; cudaFuncGetAttributes(&a, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - (int)a.sharedSizeBytes);
    attr[sc8 ? 1 : 0] = true;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3((XNW + 2) * 32); cfg.dynamicSmemBytes = (int)smem;
  cfg.stream = at::cuda::getCurrentCUDAStream().stream();
  cudaLaunchAttribute at_[1];
  at_[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at_[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at_; cfg.numAttrs = 1;
  return cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w13q.data_ptr(), (const uint8_t*)w13s.data_ptr(), (const uint8_t*)w2q.data_ptr(),
                            (const uint8_t*)w2s.data_ptr(), gs13.data_ptr<float>(), gs2.data_ptr<float>(), nw.data_ptr<float>(),
                            (__nv_bfloat16*)inter.data_ptr(), ybuf.data_ptr<float>(), ctr.data_ptr<int>(), (int)E, lo.data_ptr<int>(),
                            (float)gmul, (float)eps, p) == cudaSuccess ? 0 : 4;
}
"""
# ubx (decc_ubx), T 9..32: full unpooler (12-bit) + final boundary in one kernel; 128 CTAs in clusters of 2 (the two
# K halves), DSMEM push of the accumulators to the finalizing CTA, red.add of the boundary sums + epoch counter grid barrier.
_UBX_CPP = r"""
int64_t ubx(torch::Tensor wp, torch::Tensor wt, double osc, int64_t t0, torch::Tensor y, torch::Tensor stream, torch::Tensor alpha,
            torch::Tensor beta, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor new_stream, torch::Tensor out,
            torch::Tensor part, torch::Tensor ctr, double eps1, double eps2);
"""
_UBX_CU = r"""
// ubx: unpooler (12-bit wk pack, T 9..32, all 8192 rows) + FFN boundary in ONE kernel.
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
typedef unsigned int u32;
typedef unsigned long long u64;
__device__ __forceinline__ u32 ux_smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void ux_mma16816(float* d, const uint4& a, u32 b0, u32 b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ux_ldsm_x4(u32* r, u32 a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ uint2 ux_lds64(u32 a) { uint2 r; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "r"(a)); return r; }
__device__ __forceinline__ u32 ux_lds32(u32 a) { u32 r; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a)); return r; }
__device__ __forceinline__ void ux_cp16(u32 dst, const void* src) { unsigned long long pol_; asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_)); asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "l"(pol_) : "memory"); }
__device__ __forceinline__ void ux_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void ux_cpwait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ uint4 ux_dec8(uint2 L, u32 w, u32 T0) {
    u32 hA, hB, t;
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hA) : "r"(w), "r"(T0));
    asm("shf.r.wrap.b32 %0, %1, %1, 4;" : "=r"(t) : "r"(w));
    asm("lop3.b32 %0, %1, 0x87878787, %2, 0xEA;" : "=r"(hB) : "r"(t), "r"(T0));
    uint4 r;
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.x) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.y) : "r"(L.x), "r"(hA));
    asm("prmt.b32 %0, %1, %2, 0x5140;" : "=r"(r.z) : "r"(L.y), "r"(hB));
    asm("prmt.b32 %0, %1, %2, 0x7362;" : "=r"(r.w) : "r"(L.y), "r"(hB));
    return r;
}
__device__ __forceinline__ void ux_cluster_sync() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
struct UbxParams {
    const uint8_t* wp; const uint8_t* wt; float osc; u32 T0;
    const float* stream; const float* alpha; const float* beta; const float* post_w; const float* pre_w;
    float* new_stream; __nv_bfloat16* out; float* part; int* ctr;
    int T; float eps1, eps2;
};
template <int MT, int D>
__global__ void __launch_bounds__(17 * 32, 1) ubx_kernel(const __grid_constant__ CUtensorMap tx, const UbxParams p) {
    constexpr int NW = 16, MP = MT * 8, TN = 128, KC = 4, CB = 1536, PPL = CB / 16 / 32, NCT = 64, NC = 32, NCW = 16;
    constexpr int H = 8192;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = (smem_raw + ((1024u - ((unsigned)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u));
    __shared__ uint64_t xbar[NC];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, tid = threadIdx.x;
    const int rank = blockIdx.x & 1, group = blockIdx.x >> 1;
    u32 crank; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(crank));
    const int G = gridDim.x, T = p.T;
    const int c0 = rank * NC;
    const u32 xs = ux_smem_u32(smem);
    const u32 tails = xs + NC * MP * 128;
    const u32 rings = tails + NW * NCW * 32;
    const u32 tilo = rings + NW * D * CB;
    if (tid == 0) {
        for (int b = 0; b < NC; b++) asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" :: "r"(ux_smem_u32(&xbar[b])));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const int bt = tid >> 4, bcg = tid & 15;
    const int col = group * TN + rank * 64 + bcg * 4;
    float4 b_al = make_float4(0.f, 0.f, 0.f, 0.f), b_be = b_al, b_po = b_al, b_pw = b_al, b_st = b_al;
    if (warp < NW) {
        b_al = *reinterpret_cast<const float4*>(p.alpha + col); b_be = *reinterpret_cast<const float4*>(p.beta + col);
        b_po = *reinterpret_cast<const float4*>(p.post_w + col); b_pw = *reinterpret_cast<const float4*>(p.pre_w + col);
        if (bt < T) b_st = *reinterpret_cast<const float4*>(p.stream + (size_t)bt * H + col);
    }
    __shared__ uint64_t tbar;   // my 64 rows' tiles complete: 512 arrivals (8 local + 8 partner warps, every lane)
    if (tid == 0) {
        asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(ux_smem_u32(&tbar)), "r"(NW * 32));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    const int epoch = *reinterpret_cast<volatile int*>(p.ctr) / G;
    ux_cluster_sync();
    if (warp == NW) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;\n" ::);
        if (lane == 0) {
            for (int b2 = 0; b2 < NC; b2++) {
                const int b = (b2 >> 1) + (b2 & 1) * NCW;
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(ux_smem_u32(&xbar[b])), "r"(MP * 128) : "memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(xs + b * MP * 128), "l"(&tx), "r"((c0 + b) * 64), "r"(0), "r"(ux_smem_u32(&xbar[b])) : "memory");
            }
        }
    } else {
        const u32 ring = rings + warp * (D * CB);
        const int kh = warp >> 3;                                   // K quarter of the CTA's half
        const size_t wstream = (size_t)(group * 8 + (warp & 7)) * NCT + c0 + kh * NCW;
        const u32 mytail = tails + warp * NCW * 32;
        for (int q = lane; q < NCW * 2; q += 32) ux_cp16(mytail + q * 16, p.wt + wstream * 32 + q * 16);
#pragma unroll
        for (int c = 0; c < D; c++) {
#pragma unroll
            for (int q = 0; q < PPL; q++) ux_cp16(ring + c * CB + (q * 32 + lane) * 16, p.wp + (wstream + c) * CB + (q * 32 + lane) * 16);
            ux_commit();
        }
        float acc[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int q = 0; q < 4; q++) acc[mt][q] = 0.f;
        const int lq = lane >> 3, lr = lane & 7;
        const int tok4 = (lq >> 1) * 8 + lr, hb = lq & 1;
#pragma unroll 1
        for (int c = 0; c < NCW; c++) {
            ux_cpwait<D - 1>();
            __syncwarp();
            const u32 slot = ring + (c % D) * CB;
            uint4 a[KC];
#pragma unroll
            for (int kk = 0; kk < KC; kk++) a[kk] = ux_dec8(ux_lds64(slot + kk * 256 + lane * 8), ux_lds32(slot + KC * 256 + kk * 128 + lane * 4), p.T0);
            const u32 npatch = ux_lds32(mytail + c * 32);
            for (u32 i = 0; i < npatch; i++) {
                const u32 pw = ux_lds32(mytail + c * 32 + 4 + 4 * i);
                if ((int)(pw & 31) == lane) {
                    const u32 f = (pw >> 5) & 15, r = (pw >> 9) & 3, h = (pw >> 11) & 1, v = pw >> 16;
#pragma unroll
                    for (int kk = 0; kk < KC; kk++) {
                        u32* R = reinterpret_cast<u32*>(&a[kk]);
#pragma unroll
                        for (int rr = 0; rr < 4; rr++)
                            if (kk == (int)f && rr == (int)r) R[rr] = h ? ((R[rr] & 0xFFFFu) | (v << 16)) : ((R[rr] & 0xFFFF0000u) | v);
                    }
                }
            }
            __syncwarp();
            if (c + D < NCW) {
#pragma unroll
                for (int q = 0; q < PPL; q++) ux_cp16(slot + (q * 32 + lane) * 16, p.wp + (wstream + c + D) * CB + (q * 32 + lane) * 16);
            }
            ux_commit();
            asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\n @!p bra W_%=;\n}" :: "r"(ux_smem_u32(&xbar[kh * NCW + c])) : "memory");
            const u32 xbase = xs + (kh * NCW + c) * (MP * 128);
#pragma unroll
            for (int kk = 0; kk < KC; kk++) {
                const int ch = (kk << 1) | hb;
#pragma unroll
                for (int mp = 0; mp < MT / 2; mp++) {
                    u32 b[4];
                    const int tk = tok4 + mp * 16;
                    ux_ldsm_x4(b, xbase + tk * 128 + ((ch ^ (tk & 7)) << 4));
                    ux_mma16816(acc[2 * mp], a[kk], b[0], b[1]);
                    ux_mma16816(acc[2 * mp + 1], a[kk], b[2], b[3]);
                }
            }
        }
        ux_cpwait<0>();
        const int own = (warp & 7) >> 2, rb = ((warp & 7) & 3) * 16;
        const u32 tb = tilo + (u32)((rank * 2 + kh) * MP * 64) * 4u;
        const int g = lane >> 2, t4 = lane & 3;
        if (own == rank) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int rl = rb + g + (q >> 1) * 8, tok = mt * 8 + 2 * t4 + (q & 1);
                    asm volatile("st.shared.f32 [%0], %1;" :: "r"(tb + (u32)(tok * 64 + rl) * 4u), "f"(acc[mt][q]) : "memory");
                }
            asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(ux_smem_u32(&tbar)) : "memory");
        } else {
            u32 rt, rbar;
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rt) : "r"(tb), "r"((int)crank ^ 1));
            asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rbar) : "r"(ux_smem_u32(&tbar)), "r"((int)crank ^ 1));
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const int rl = rb + g + (q >> 1) * 8, tok = mt * 8 + 2 * t4 + (q & 1);
                    asm volatile("st.shared::cluster.f32 [%0], %1;" :: "r"(rt + (u32)(tok * 64 + rl) * 4u), "f"(acc[mt][q]) : "memory");
                }
            asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" :: "r"(rbar) : "memory");
        }
    }
    float4 fv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (warp < NW) {
        asm volatile("{\n .reg .pred p;\n WT_%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra WT_%=;\n}"
                     :: "r"(ux_smem_u32(&tbar)) : "memory");
        float4 pt = make_float4(0.f, 0.f, 0.f, 0.f);
        if (bt < T) {
            const float* tf = reinterpret_cast<const float*>(smem + (tilo - xs));
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) {
                const float4 u = *reinterpret_cast<const float4*>(tf + sl * MP * 64 + bt * 64 + bcg * 4);
                v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
            }
            fv.x = __bfloat162float(__float2bfloat16(v.x * p.osc)) * b_po.x;
            fv.y = __bfloat162float(__float2bfloat16(v.y * p.osc)) * b_po.y;
            fv.z = __bfloat162float(__float2bfloat16(v.z * p.osc)) * b_po.z;
            fv.w = __bfloat162float(__float2bfloat16(v.w * p.osc)) * b_po.w;
            const float a0 = b_al.x * b_st.x, a1 = b_al.y * b_st.y, a2 = b_al.z * b_st.z, a3 = b_al.w * b_st.w;
            const float f0 = b_be.x * fv.x, f1 = b_be.y * fv.y, f2 = b_be.z * fv.z, f3 = b_be.w * fv.w;
            pt = make_float4(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3, fv.x * fv.x + fv.y * fv.y + fv.z * fv.z + fv.w * fv.w,
                             a0 * f0 + a1 * f1 + a2 * f2 + a3 * f3, f0 * f0 + f1 * f1 + f2 * f2 + f3 * f3);
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            pt.x += __shfl_xor_sync(0xffffffffu, pt.x, o); pt.y += __shfl_xor_sync(0xffffffffu, pt.y, o);
            pt.z += __shfl_xor_sync(0xffffffffu, pt.z, o); pt.w += __shfl_xor_sync(0xffffffffu, pt.w, o);
        }
        if (bcg == 0 && bt < T) {
            float* d_ = p.part + ((epoch & 1) * 32 + bt) * 4;
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(d_), "f"(pt.x), "f"(pt.y), "f"(pt.z), "f"(pt.w) : "memory");
        }
    }
    __syncthreads();
    if (tid == 0) {
        asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.ctr) : "memory");
        const int target = (epoch + 1) * G;
        int vv;
        do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(vv) : "l"(p.ctr) : "memory"); } while (vv - target < 0);
    }
    __syncthreads();
    if (warp >= NW) return;
    if (blockIdx.x == 0 && tid < 128) p.part[((epoch + 1) & 1) * 128 + tid] = 0.f;   // next call's buffer (unused in this one)
    if (bt >= T) return;
    const float4 tot = __ldcg(reinterpret_cast<const float4*>(p.part) + (epoch & 1) * 32 + bt);
    const float invH = 1.f / (float)H;
    const float r1 = rsqrtf(tot.y * invH + p.eps1);
    const float ss = fmaxf(tot.x + 2.f * r1 * tot.z + r1 * r1 * tot.w, 0.f);
    const float r2 = rsqrtf(ss * invH + p.eps2);
    float4 ns;
    ns.x = b_al.x * b_st.x + b_be.x * (fv.x * r1); ns.y = b_al.y * b_st.y + b_be.y * (fv.y * r1);
    ns.z = b_al.z * b_st.z + b_be.z * (fv.z * r1); ns.w = b_al.w * b_st.w + b_be.w * (fv.w * r1);
    *reinterpret_cast<float4*>(p.new_stream + (size_t)bt * H + col) = ns;
    __nv_bfloat162 o0 = __floats2bfloat162_rn(ns.x * r2 * b_pw.x, ns.y * r2 * b_pw.y);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(ns.z * r2 * b_pw.z, ns.w * r2 * b_pw.w);
    *reinterpret_cast<uint2*>(p.out + (size_t)bt * H + col) = make_uint2(*reinterpret_cast<u32*>(&o0), *reinterpret_cast<u32*>(&o1));
}
static PFN_cuTensorMapEncodeTiled_v12000 g_ux_encode = nullptr;
template <int MT, int D>
static int ubx_launch(const torch::Tensor& y, UbxParams& p) {
    constexpr int MP = MT * 8, NW = 16, NC = 32, NCW = 16, CB = 1536, CS = 2;
    const int smem = 1024 + NC * MP * 128 + NW * NCW * 32 + NW * D * CB + 4 * MP * 64 * 4;
    if (!g_ux_encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_ux_encode, cudaEnableDefault, &q);
        if (!g_ux_encode) return 6;
    }
    CUtensorMap tm;
    cuuint64_t dims[2] = {4096, (cuuint64_t)p.T};
    cuuint64_t strides[1] = {4096 * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)MP};
    cuuint32_t es[2] = {1, 1};
    if (g_ux_encode(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(y.data_ptr()), dims, strides, box, es,
                    CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) return 7;
    auto kern = ubx_kernel<MT, D>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(128); cfg.blockDim = dim3(17 * 32); cfg.dynamicSmemBytes = smem;
    cfg.stream = at::cuda::getCurrentCUDAStream().stream();
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = at; cfg.numAttrs = 2;
    return cudaLaunchKernelEx(&cfg, kern, tm, p) == cudaSuccess ? 0 : 5;
}
int64_t ubx(torch::Tensor wp, torch::Tensor wt, double osc, int64_t t0, torch::Tensor y, torch::Tensor stream, torch::Tensor alpha,
            torch::Tensor beta, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor new_stream, torch::Tensor out,
            torch::Tensor part, torch::Tensor ctr, double eps1, double eps2) {
    UbxParams p;
    p.wp = (const uint8_t*)wp.data_ptr(); p.wt = (const uint8_t*)wt.data_ptr(); p.osc = (float)osc; p.T0 = (u32)t0;
    p.stream = stream.data_ptr<float>(); p.alpha = alpha.data_ptr<float>(); p.beta = beta.data_ptr<float>();
    p.post_w = post_w.data_ptr<float>(); p.pre_w = pre_w.data_ptr<float>();
    p.new_stream = new_stream.data_ptr<float>(); p.out = (__nv_bfloat16*)out.data_ptr();
    p.part = part.data_ptr<float>(); p.ctr = ctr.data_ptr<int>();
    p.T = (int)y.size(0); p.eps1 = (float)eps1; p.eps2 = (float)eps2;
    if (p.T < 9 || p.T > 32 || y.size(1) != 4096 || y.stride(0) != 4096 || stream.stride(0) != 8192) return 1;
    if (wp.numel() != (int64_t)512 * 64 * 1536 || wt.numel() != (int64_t)512 * 64 * 32 || part.numel() < 128 * 32 * 4) return 2;
    if (p.T <= 16) return ubx_launch<2, 5>(y, p);
    return ubx_launch<4, 2>(y, p);
}
"""
# MoE (decc_v8): persistent NVFP4 expert kernels on one lossless repack (E4M3 scales re-encoded as bytes): moe_fused_ep
# (async epilogue; lean H2 3 / compact H2 9, 11 variants, 5-bit C3 / C4 scales), moe_verwg (M >= 177: hot experts' half
# stages through tensor maps, RS wgmma). Work queue + per-expert completion counters (ctrg generation words), K-split
# items in kscr / kflag; local_start read on the device. V8_LAUNCH_CASES / V8_ATTR_CASES are filled from V8_CONFIGS.
_V8_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
int v8_launch(int cfg, int grid, int nthr, int smem, int pdl, void* stream, const void* w13q, const void* w13s,
              const void* w2q, const void* w2s, const void* gs13, const void* gs2, const void* nw, const void* x,
              const void* ids, const void* topw, void* inter, void* y, void* ssq, void* ctr, void* out, void* gtp, int M, int E,
              const void* lo_p, unsigned int mul2, float gmul, float eps, int xk, void* kscr, void* kflag, unsigned int c0);
void v8_attr(int cfg, int* o);
int64_t run(int64_t cfg, int64_t grid, int64_t nthr, int64_t smem, int64_t pdl, torch::Tensor w13q, torch::Tensor w13s,
            torch::Tensor w2q, torch::Tensor w2s, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor x,
            torch::Tensor ids, torch::Tensor topw, torch::Tensor inter, torch::Tensor y, torch::Tensor ssq, torch::Tensor ctr,
            torch::Tensor out, torch::Tensor gtp, int64_t M, int64_t E, torch::Tensor lo, int64_t mul2, double gmul, double eps,
            int64_t xk, torch::Tensor kscr, torch::Tensor kflag, int64_t c0) {
  return v8_launch((int)cfg, (int)grid, (int)nthr, (int)smem, (int)pdl, at::cuda::getCurrentCUDAStream().stream(),
                   w13q.data_ptr(), w13s.data_ptr(), w2q.data_ptr(), w2s.data_ptr(), gs13.data_ptr(), gs2.data_ptr(), nw.data_ptr(),
                   x.data_ptr(), ids.data_ptr(), topw.data_ptr(), inter.data_ptr(), y.data_ptr(), ssq.data_ptr(), ctr.data_ptr(),
                   out.data_ptr(), gtp.data_ptr(), (int)M, (int)E, lo.data_ptr(), (unsigned)mul2, (float)gmul, (float)eps,
                   (int)xk, kscr.data_ptr(), kflag.data_ptr(), (unsigned)c0);
}
std::vector<int64_t> attrs(int64_t cfg) { int o[2]; v8_attr((int)cfg, o); return {o[0], o[1]}; }
int v8wg_launch(int grid, int nthr, int smem, int pdl, void* stream, const void* w13q, const void* w13s,
                const void* w2q, const void* w2s, const void* gs13, const void* gs2, const void* nw, const void* x,
                const void* ids, const void* topw, void* inter, void* y, void* ssq, void* ctr, void* out, void* gtp, int M, int E,
                const void* lo_p, unsigned int mul2, float gmul, float eps,
                const void* w13n, const void* w13ns, const void* w2n, const void* w2ns, void* xg, void* interh,
                int sw26, int xk, void* kscr, void* kflag);
void v8wg_attr(int* o);
int64_t run_wg(int64_t grid, int64_t nthr, int64_t smem, int64_t pdl, torch::Tensor w13q, torch::Tensor w13s,
               torch::Tensor w2q, torch::Tensor w2s, torch::Tensor gs13, torch::Tensor gs2, torch::Tensor nw, torch::Tensor x,
               torch::Tensor ids, torch::Tensor topw, torch::Tensor inter, torch::Tensor y, torch::Tensor ssq, torch::Tensor ctr,
               torch::Tensor out, torch::Tensor gtp, int64_t M, int64_t E, torch::Tensor lo, int64_t mul2, double gmul, double eps,
               torch::Tensor w13n, torch::Tensor w13ns, torch::Tensor w2n, torch::Tensor w2ns, torch::Tensor xg, torch::Tensor interh,
               int64_t sw26, int64_t xk, torch::Tensor kscr, torch::Tensor kflag) {
  return v8wg_launch((int)grid, (int)nthr, (int)smem, (int)pdl, at::cuda::getCurrentCUDAStream().stream(),
                     w13q.data_ptr(), w13s.data_ptr(), w2q.data_ptr(), w2s.data_ptr(), gs13.data_ptr(), gs2.data_ptr(), nw.data_ptr(),
                     x.data_ptr(), ids.data_ptr(), topw.data_ptr(), inter.data_ptr(), y.data_ptr(), ssq.data_ptr(), ctr.data_ptr(),
                     out.data_ptr(), gtp.data_ptr(), (int)M, (int)E, lo.data_ptr(), (unsigned)mul2, (float)gmul, (float)eps,
                     w13n.data_ptr(), w13ns.data_ptr(), w2n.data_ptr(), w2ns.data_ptr(), xg.data_ptr(), interh.data_ptr(),
                     (int)sw26, (int)xk, kscr.data_ptr(), kflag.data_ptr());
}
std::vector<int64_t> attrs_wg() { int o[2]; v8wg_attr(o); return {o[0], o[1]}; }
"""
_V8_CU = r"""
#include <cstdlib>
static inline int muse_pdl(int bit) { return ((0x21 >> bit) & 1) ? 0 : 1; }
#define SETSZ 512
#include <cuda_bf16.h>
#include <stdint.h>
typedef unsigned short u16;
typedef unsigned int u32;
typedef unsigned long long u64;
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u64* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(u64* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait(u64* bar, u32 parity) {
  asm volatile("{\n .reg .pred p;\n WAIT_%=:\n"
               " mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
               " @!p bra WAIT_%=;\n}" :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, u32 bytes, u64* bar, u64 policy) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(policy) : "memory");
}
__device__ __forceinline__ void tma3d(void* dst, const void* tm, int c0, int c1, int c2, u64* bar, u64 pol) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
               :: "r"(smem_u32(dst)), "l"(tm), "r"(c0), "r"(c1), "r"(c2), "r"(smem_u32(bar)), "l"(pol) : "memory");
}
__device__ __forceinline__ u64 policy_evict_first() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ u64 policy_evict_last() {
  u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
__device__ __forceinline__ void red_release(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
__device__ __forceinline__ void fence_proxy_async() { asm volatile("fence.proxy.async.global;" ::: "memory"); }
__device__ __forceinline__ void st_rlx_f32(float* p, float v) { asm volatile("st.relaxed.gpu.global.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
__device__ __forceinline__ float ld_rlx_f32(const float* p) { float v; asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
#define KSENT 0x7FBADBADu
#define KPRIVD (1 << 21)   // s57 KF: ksn slot region (s56: 3 slots per split unit); CTA-private fp32 staging of MID16 half 2 beyond it
#define KNF_(un) (QS ? (un.kp && un.kp < (1 << un.half)) : (un.kp == 1))   // s56 QSPL: non-final K piece
#define KFN_(un) (QS ? (un.kp && un.kp == (1 << un.half)) : (un.kp == 2))   // final K piece
#define KSL_(un) (QS ? ((size_t)un.sj * 3 + un.kp - 1) : (size_t)un.sj)
__device__ __forceinline__ u32 prmt(u32 a, u32 b, u32 s) { u32 d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ u32 hmul2(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ u32 hmul2l(u32 a, u32 s) {
  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d; }
__device__ __forceinline__ u32 hmul2h(u32 a, u32 s) {
  u32 d; asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(s)); return d; }
__device__ __forceinline__ u32 scale_bcast(u32 w, u32 sel, u32 m16) {
  u32 v = prmt(w, 0u, sel);
  u32 d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(v), "r"(m16), "r"(((u32)SCALE_CEXP << 7) * 0x10001u)); return d;
}
// SiLU as SGLang's silu_and_mul: g / (1 + e^-g) (ex2-based expf and a fast division: FP32-accurate to a few ulp)
__device__ __forceinline__ float silu_f(float g) { return __fdividef(g, 1.f + __expf(-g)); }
__device__ __forceinline__ void dq8(u32 qw, u32 mul2, u32& r0, u32& r1, u32& r2, u32& r3) {
  const u32 M = 0x81C081C0u;   // GF(2)-linear code layout (V8_bit_map): r = M & f(qw)
  r0 = (qw << 2) & M;
  r1 = (qw << 6) & M;
  r2 = (qw ^ (qw >> 8)) & M;
  r3 = __funnelshift_r(qw, qw, 4) & M;
}
template<int MT_, int NT_, int WR_, int WK_, int ST_, int KS_ = 512, int SC_ = 0>
struct Cfg {
  static constexpr int MT = MT_, NT = NT_, WR = WR_, WK = WK_, ST = ST_;
  static constexpr int SC = SC_;          // scale layout: 0 8-bit, 1 C3, 2 C4
  static constexpr int GM = (WK_ == 4) ? 4 : 2, GK = 4 / GM;
  static constexpr int KS = KS_;
  static constexpr int NW = WR * WK;
  static constexpr int TR = 16 * MT * WR;
  static constexpr int TT = 8 * NT;
  static constexpr int NMT = TR / 16;
  static constexpr int W_BYTES = TR * KS / 2;
  static constexpr int S_BYTES = (SC == 2) ? (NMT * 320 + 16 + 127) / 128 * 128 : SC ? TR * KS * 3 / 64 : TR * KS / 16;
  static constexpr int SMT = S_BYTES / NMT;
  static constexpr int XSTR = KS * 2 + 16;
  static constexpr int X_BYTES = TT * XSTR;
  static constexpr int STAGE = W_BYTES + S_BYTES + X_BYTES;
  static constexpr int KW = KS / WK;
  static constexpr int ACC = MT * NT * 4;
  static constexpr int RED_FLOATS = (WK > 1) ? WR * (WK - 1) * ACC * 32 : 4;
  static constexpr bool SWZ = !(MT_ == 4 && WR_ == 1 && WK_ == 4);
};
template<class G, int NTU, int RING>
__device__ __forceinline__ void dense_unit_c(float (&acc)[G::MT][G::NT][4], uint8_t* smem, u64* full, u64* empty, int& it,
    int nstages, int lane, int wr, int wk, u32 mul2, u32 c0)
{
  static_assert(G::SC == 1 || G::SC == 2, "dense_unit: 5-bit scales");
  constexpr int MT = G::MT, KS = G::KS, ST = G::ST;
  const int g = lane >> 2, t4 = lane & 3;
  const int loff16 = ((((t4 >> 1) << 4) + ((g ^ ((t4 >> 1) << 1)) << 1) + (t4 & 1)) << 4);
  const int soff4 = ((((t4 >> 1) << 4) + (g << 1) + (t4 & 1)) << 2);
  for (int s = 0; s < nstages; ++s, ++it) {
    const int slot = it % ST;
    mbar_wait(&full[slot], (it / ST) & 1);
    const uint8_t* ws = smem + slot * RING;
    const uint8_t* ss = ws + G::W_BYTES;
    const uint8_t* xs = smem + slot * RING + (G::W_BYTES + G::S_BYTES);
    if constexpr (G::SC == 2) {
    // C4 5-bit scales (moe_s33): group = 2 words + 1 halfword per lane (+ base byte in the side chunk after the NMT bodies)
    constexpr int GM = G::GM, GK = G::GK, NG = MT / GM;
    #pragma unroll 1
    for (int hi = 0; hi < G::KW / (128 * GK); ++hi) {
      const int q0 = wk * (G::KW / 64) + hi * (2 * GK);
      u32 cw0[NG], cw1[NG], r6[NG], r7[NG], cb[NG];
      #pragma unroll
      for (int p = 0; p < NG; ++p) {
        const int gi = (wr * NG + p) * (4 / GK) + (q0 >> 1) / GK;
        const uint8_t* gp = ss + gi * 320;
        cw0[p] = *(const u32*)(gp + soff4); cw1[p] = *(const u32*)(gp + 128 + soff4);
        const u32 hh = *(const unsigned short*)(gp + 256 + (soff4 >> 1));
        cb[p] = (u32)ss[G::NMT * 320 + gi] * 0x00100010u + (((u32)SCALE_CEXP << 7) * 0x10001u);
        r6[p] = __byte_perm(hh, cw0[p], 0x6140);
        r7[p] = __byte_perm(hh, cw1[p], 0x6140);
      }
      #pragma unroll
      for (int u = 0; u < 2 * GK; ++u) {
      const int kq = q0 + u;
      const int kg = kq >> 1, qd = kq & 1;
      uint4 wv[MT]; u32 sg[MT];
      #pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int ml = wr * MT + m;
        wv[m] = *(const uint4*)(ws + ml * (KS * 8) + kg * 1024 + qd * 512 + loff16);
        const int slot = (m % GM) * (2 * GK) + (u >> 1) * 2 + (u & 1);
        const int p = m / GM;
        if (slot < 6) {
          const u32 w = (slot < 3) ? cw0[p] : cw1[p];
          const int o = 1 + (slot % 3) * 5;
          const u32 mm = w & (0x001F001Fu << o);
          sg[m] = (o == 1) ? mm * 8u + cb[p] : __umulhi(mm, 1u << (36 - o)) + cb[p];
        } else if (slot == 6) {
          sg[m] = (r6[p] & 0x01F001F0u) + cb[p];
        } else {
          sg[m] = (r7[p] & 0x000F000Fu) * 16u + ((r7[p] & 0x01000100u) + cb[p]);
        }
      }
      uint4 bx[NTU][2];
      #pragma unroll
      for (int n = 0; n < NTU; ++n) {
        const uint8_t* xp = xs + (n * 8 + g) * G::XSTR + kq * 128 + t4 * 32;
        bx[n][0] = *(const uint4*)(xp);
        bx[n][1] = *(const uint4*)(xp + 16);
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
          const u32 qw = (j == 0) ? wv[m].x : (j == 1) ? wv[m].y : (j == 2) ? wv[m].z : wv[m].w;
          u32 r0, r1, r2, r3;
          dq8(qw, mul2, r0, r1, r2, r3);
          r0 = hmul2l(r0, sg[m]); r2 = hmul2l(r2, sg[m]);
          r1 = hmul2h(r1, sg[m]); r3 = hmul2h(r3, sg[m]);
          #pragma unroll
          for (int n = 0; n < NTU; ++n) {
            const u32 b0 = (j == 0) ? bx[n][0].x : (j == 1) ? bx[n][0].z : (j == 2) ? bx[n][1].x : bx[n][1].z;
            const u32 b1 = (j == 0) ? bx[n][0].y : (j == 1) ? bx[n][0].w : (j == 2) ? bx[n][1].y : bx[n][1].w;
            mma16816(acc[m][n], r0, r1, r2, r3, b0, b1);
          }
        }
      }
      }
    }
    } else {
    // C3 5-bit scales: one group (GM m-tiles x GK kgroups) = 3 words per lane, slot = m1*(2GK) + kgl*2 + qd, slot 8 = base
    constexpr int GM = G::GM, GK = G::GK, NG = MT / GM;
    #pragma unroll 1
    for (int hi = 0; hi < G::KW / (128 * GK); ++hi) {
      const int q0 = wk * (G::KW / 64) + hi * (2 * GK);
      u32 cw[NG][3], cb[NG];
      #pragma unroll
      for (int p = 0; p < NG; ++p) {
        const uint8_t* gp = ss + ((wr * NG + p) * (4 / GK) + (q0 >> 1) / GK) * 384 + soff4;
        cw[p][0] = *(const u32*)(gp); cw[p][1] = *(const u32*)(gp + 128); cw[p][2] = *(const u32*)(gp + 256);
        cb[p] = __umulhi(cw[p][2] & 0x7C007C00u, 1u << 26) + c0;
      }
      #pragma unroll
      for (int u = 0; u < 2 * GK; ++u) {
      const int kq = q0 + u;
      const int kg = kq >> 1, qd = kq & 1;
      uint4 wv[MT]; u32 sg[MT];
      #pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int ml = wr * MT + m;
        wv[m] = *(const uint4*)(ws + ml * (KS * 8) + kg * 1024 + qd * 512 + loff16);
        const int slot = (m % GM) * (2 * GK) + (u >> 1) * 2 + (u & 1);
        const int o = (slot % 3) * 5;
        const u32 mm = cw[m / GM][slot / 3] & (0x001F001Fu << o);
        sg[m] = (o == 0) ? mm * 16u + cb[m / GM] : __umulhi(mm, 1u << (36 - o)) + cb[m / GM];
      }
      uint4 bx[NTU][2];
      #pragma unroll
      for (int n = 0; n < NTU; ++n) {
        const uint8_t* xp = xs + (n * 8 + g) * G::XSTR + kq * 128 + t4 * 32;
        bx[n][0] = *(const uint4*)(xp);
        bx[n][1] = *(const uint4*)(xp + 16);
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
          const u32 qw = (j == 0) ? wv[m].x : (j == 1) ? wv[m].y : (j == 2) ? wv[m].z : wv[m].w;
          u32 r0, r1, r2, r3;
          dq8(qw, mul2, r0, r1, r2, r3);
          r0 = hmul2l(r0, sg[m]); r2 = hmul2l(r2, sg[m]);
          r1 = hmul2h(r1, sg[m]); r3 = hmul2h(r3, sg[m]);
          #pragma unroll
          for (int n = 0; n < NTU; ++n) {
            const u32 b0 = (j == 0) ? bx[n][0].x : (j == 1) ? bx[n][0].z : (j == 2) ? bx[n][1].x : bx[n][1].z;
            const u32 b1 = (j == 0) ? bx[n][0].y : (j == 1) ? bx[n][0].w : (j == 2) ? bx[n][1].y : bx[n][1].w;
            mma16816(acc[m][n], r0, r1, r2, r3, b0, b1);
          }
        }
      }
      }
    }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
}
struct Unit { int mode, e, nt, ch, ntok, pbase, half, kp, sj; };
template<class G, int NTU, int RING>
__device__ __forceinline__ void dense_unit_v(float (&acc)[G::MT][G::NT][4], uint8_t* smem, u64* full, u64* empty, int& it,
    int nstages, int lane, int wr, int wk, u32 mul2)
{
  constexpr int MT = G::MT, KS = G::KS, ST = G::ST;
  const int g = lane >> 2, t4 = lane & 3;
  const int loff16 = ((((t4 >> 1) << 4) + ((g ^ ((t4 >> 1) << 1)) << 1) + (t4 & 1)) << 4);
  const int soff4 = ((((t4 >> 1) << 4) + (g << 1) + (t4 & 1)) << 2);
  for (int s = 0; s < nstages; ++s, ++it) {
    const int slot = it % ST;
    mbar_wait(&full[slot], (it / ST) & 1);
    const uint8_t* ws = smem + slot * RING;
    const uint8_t* ss = ws + G::W_BYTES;
    const uint8_t* xs = smem + slot * RING + (G::W_BYTES + G::S_BYTES);
    #pragma unroll 2
    for (int q = 0; q < G::KW / 64; ++q) {
      const int kq = wk * (G::KW / 64) + q;
      const int kg = kq >> 1, qd = kq & 1;
      uint4 wv[MT]; u32 sg[MT], sg8[MT];
      #pragma unroll
      for (int m = 0; m < MT; ++m) {
        const int ml = wr * MT + m;
        wv[m] = *(const uint4*)(ws + ml * (KS * 8) + kg * 1024 + qd * 512 + loff16);
        const u32 sw = *(const u32*)(ss + ml * KS + kg * 128 + soff4);
        if constexpr (G::SWZ) {
          sg[m] = scale_bcast(sw, 0x4040u | ((qd * 2 + 1) << 8) | (qd * 2), mul2 << 3);
          sg8[m] = 0u;
        } else {
          sg[m] = scale_bcast(sw, 0x4040u | ((qd * 2) << 8) | (qd * 2), mul2 << 3);
          sg8[m] = scale_bcast(sw, 0x4040u | ((qd * 2 + 1) << 8) | (qd * 2 + 1), mul2 << 3);
        }
      }
      uint4 bx[NTU][2];
      #pragma unroll
      for (int n = 0; n < NTU; ++n) {
        const uint8_t* xp = xs + (n * 8 + g) * G::XSTR + kq * 128 + t4 * 32;
        bx[n][0] = *(const uint4*)(xp);
        bx[n][1] = *(const uint4*)(xp + 16);
      }
      #pragma unroll
      for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
          const u32 qw = (j == 0) ? wv[m].x : (j == 1) ? wv[m].y : (j == 2) ? wv[m].z : wv[m].w;
          u32 r0, r1, r2, r3;
          dq8(qw, mul2, r0, r1, r2, r3);
          if constexpr (G::SWZ) {
            r0 = hmul2l(r0, sg[m]); r2 = hmul2l(r2, sg[m]);
            r1 = hmul2h(r1, sg[m]); r3 = hmul2h(r3, sg[m]);
          } else {
            r0 = hmul2(r0, sg[m]); r2 = hmul2(r2, sg[m]);
            r1 = hmul2(r1, sg8[m]); r3 = hmul2(r3, sg8[m]);
          }
          #pragma unroll
          for (int n = 0; n < NTU; ++n) {
            const u32 b0 = (j == 0) ? bx[n][0].x : (j == 1) ? bx[n][0].z : (j == 2) ? bx[n][1].x : bx[n][1].z;
            const u32 b1 = (j == 0) ? bx[n][0].y : (j == 1) ? bx[n][0].w : (j == 2) ? bx[n][1].y : bx[n][1].w;
            mma16816(acc[m][n], r0, r1, r2, r3, b0, b1);
          }
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template<int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ u64 wg_desc(u32 addr) {
  return (u64)((addr & 0x3FFFF) >> 4) | ((u64)(128 >> 4) << 16) | ((u64)(4096 >> 4) << 32);
}
__device__ __forceinline__ void wgmma_n64(float* d, u32 a0, u32 a1, u32 a2, u32 a3, u64 desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc) : "memory");
}
// s55: scale layout dispatch (SC 0 = plain 8-bit scale bytes: the prepare() fallback when C3 / C4 groups do not fit)
template<class G, int NTU, int RING>
__device__ __forceinline__ void dense_unit(float (&acc)[G::MT][G::NT][4], uint8_t* smem, u64* full, u64* empty, int& it,
    int nstages, int lane, int wr, int wk, u32 mul2, u32 c0)
{
  if constexpr (G::SC == 0) dense_unit_v<G, NTU, RING>(acc, smem, full, empty, it, nstages, lane, wr, wk, mul2);
  else dense_unit_c<G, NTU, RING>(acc, smem, full, empty, it, nstages, lane, wr, wk, mul2, c0);
}
template<int ST, int RING>
__device__ __forceinline__ void wg_unit(float (&acc)[2][32], uint8_t* smem, u64* full, u64* empty, int& it, int lane, int wr)
{
  const int g = lane >> 2, t4 = lane & 3;
  const int loff16 = ((((t4 >> 1) << 4) + ((g ^ ((t4 >> 1) << 1)) << 1) + (t4 & 1)) << 4);
  const int soff4 = ((((t4 >> 1) << 4) + (g << 1) + (t4 & 1)) << 2);
  #pragma unroll 1
  for (int s = 0; s < 16; ++s, ++it) {
    const int slot = it % ST;
    mbar_wait(&full[slot], (it / ST) & 1);
    const uint8_t* ws = smem + slot * RING;
    const uint8_t* ss = ws + 32768;
    const u32 xa0 = smem_u32(ws + 40960);
    #pragma unroll 1
    for (int kg = 0; kg < 2; ++kg) {
      uint4 wv[2][2]; u32 sg[2][2];
      #pragma unroll
      for (int m = 0; m < 2; ++m) {
        const int mt = wr * 2 + m;
        const uint8_t* wp = ws + (mt * 2 + kg) * 1024 + loff16;
        wv[m][0] = *(const uint4*)wp; wv[m][1] = *(const uint4*)(wp + 512);
        const u32 sw = *(const u32*)(ss + (mt * 2 + kg) * 128 + soff4);
        sg[m][0] = scale_bcast(sw, 0x4040u | (1u << 8) | 0u, 16u);
        sg[m][1] = scale_bcast(sw, 0x4040u | (3u << 8) | 2u, 16u);
      }
      u32 A[2][2][4];
      #pragma unroll
      for (int s8 = 0; s8 < 8; ++s8) {
        const int b = s8 & 1, qd = s8 >> 2, j = s8 & 3;
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
          const uint4& wq = wv[m][qd];
          const u32 qw = j == 0 ? wq.x : j == 1 ? wq.y : j == 2 ? wq.z : wq.w;
          u32 r0, r1, r2, r3;
          dq8(qw, 0u, r0, r1, r2, r3);
          A[b][m][0] = hmul2l(r0, sg[m][qd]); A[b][m][2] = hmul2l(r2, sg[m][qd]); A[b][m][1] = hmul2h(r1, sg[m][qd]); A[b][m][3] = hmul2h(r3, sg[m][qd]);
        }
        wg_fence();
        const u32 xa = xa0 + (kg * 8 + s8) * 256;
        #pragma unroll
        for (int m = 0; m < 2; ++m) wgmma_n64(acc[m], A[b][m][0], A[b][m][1], A[b][m][2], A[b][m][3], wg_desc(xa));
        wg_commit();
        wg_wait<1>();
      }
    }
    wg_wait<0>();
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[slot]);
  }
}
__device__ __forceinline__ int4 ert_ld4(const int* p, int tag, const int4* fb) {   // tagged ids: retry until all 4 tags match
  int4 v;
  unsigned long long t0 = 0;
  for (int it = 0;; ++it) {
    asm volatile("ld.relaxed.gpu.global.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    if (((v.x ^ tag) >> 8) == 0 && ((v.y ^ tag) >> 8) == 0 && ((v.z ^ tag) >> 8) == 0 && ((v.w ^ tag) >> 8) == 0) break;
    unsigned long long tn;
    asm volatile("mov.u64 %0, %globaltimer;" : "=l"(tn));
    if (it == 0) t0 = tn;
    else if (tn - t0 > 100000ull) {   // 100 us bound: fall back to the PDL wait + the real ids
      asm volatile("griddepcontrol.wait;" ::: "memory");
      return __ldcg(fb);
    }
    __nanosleep(20);
  }
  return make_int4(v.x & 255, v.y & 255, v.z & 255, v.w & 255);
}
template<int MT, int NT, int WR, int WK, int ST, int BPS, int H2, int KSZ>
__global__ void __launch_bounds__((WR * WK + 2) * 32, BPS)
moe_verwg(const uint8_t* __restrict__ w13q, const uint8_t* __restrict__ w13s,
          const uint8_t* __restrict__ w2q, const uint8_t* __restrict__ w2s,
          const float* __restrict__ gs13, const float* __restrict__ gs2, const float* __restrict__ nw,
          const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ topw,
          __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y, float* __restrict__ ssq,
          int* __restrict__ ctr_, __nv_bfloat16* __restrict__ out, short* __restrict__ gtp,
          int M, int E, const int* __restrict__ lo_p, u32 mul2, float gmul, float eps,
          const uint8_t* __restrict__ w13n, const uint8_t* __restrict__ w13ns, const uint8_t* __restrict__ w2n, const uint8_t* __restrict__ w2ns,
          uint8_t* __restrict__ xg, uint8_t* __restrict__ interh, int sw26, int xk, float* __restrict__ kscr, int* __restrict__ kflag)
{
  const bool ERL = (xk >> 27) & 1;
  xk &= ~(1 << 27);
  if (!ERL) asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int etag = ERL ? (((*(volatile int*)(ctr_ + 2 * SETSZ) + 1) & 0xFFFFFF) << 8) : 0;
  const int* etw = kflag + 63488;
  const int lo = lo_p[0];
  typedef Cfg<MT, NT, WR, WK, ST, KSZ> G;
  constexpr int H = 4096, I = 4096, N1 = 2 * I, KS = G::KS;
  constexpr int NST = H / KS;
  constexpr int NT1 = N1 / G::TR, NT2 = H / G::TR;
  extern __shared__ __align__(128) uint8_t smem[];
  float* red = (float*)(smem + ST * G::STAGE);
  u64* full = (u64*)(smem + ST * G::STAGE + G::RED_FLOATS * 4);
  u64* empty = full + ST;
  int* s_unit = (int*)(empty + ST);
  const int P = M * 8;
  short* s_tok = (short*)(s_unit + ST + 4);
  short* s_pos = s_tok + ((P + 7) & ~7);
  __shared__ int s_cnt[EMAX], s_off[EMAX], s_nch[EMAX], s_pu1[EMAX + 1], s_pu2[EMAX + 1];
  __shared__ float s_g1[EMAX], s_g2[EMAX];
  __shared__ int s_ready[EMAX];
  __shared__ int s_nh[EMAX], s_hcb[EMAX], s_ord[32], s_ord2[32], s_xk, s_offr[33], s_done[32], s_rank[32], s_h[33];
  __shared__ int s_ui[ST * 9];
  __shared__ u64 s_rfull[2], s_rfree[2];
  __shared__ int s_rc[2];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nthr = blockDim.x, nwarp = nthr >> 5;
  int first_u = 0;
  __shared__ int s_gsel27;
  int* ctr = ctr_;
  if (warp == G::NW && lane == 0) first_u = atomicAdd(ctr_ + 2 * SETSZ + 12, 1);
  if (warp == G::NW + 1 && lane == 0) s_gsel27 = *(volatile int*)(ctr_ + 2 * SETSZ) & 1;
  if (!ERL && warp == G::NW && lane == 1) {     // s26 pf: pull this CTA's slice of x into L2 before the weight burst
    const unsigned tot = (unsigned)M * 8192u, per = ((tot / gridDim.x) + 255u) & ~255u, a = blockIdx.x * per;
    if (a < tot) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const uint8_t*)x + a), "r"(min(per, tot - a)) : "memory");
  }
  float g1v = 0.f, g2v = 0.f;
  if (tid < E) { g1v = __ldg(gs13 + tid); g2v = __ldg(gs2 + tid); }
  {
    uint8_t* s_e = smem + (ST - 1) * G::STAGE;
    uint8_t* s_rk = s_e + ((P + 15) & ~15);
    short* tab = (short*)(s_rk + ((P + 15) & ~15));
    const int nchk = (P + 31) >> 5;
    #pragma unroll 1
    for (int i = tid; i < nchk * E; i += nthr) tab[i] = 0;
    {
      const int4* ids4 = (const int4*)ids;
      const int n4 = P >> 2;
      #pragma unroll 1
      for (int b = 0; b < n4; b += 4 * nthr) {
        int4 v[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) { const int i = b + r * nthr + tid; if (i < n4) v[r] = ERL ? ert_ld4(etw + 4 * i, etag, ids4 + i) : __ldg(ids4 + i); }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int i = b + r * nthr + tid;
          if (i < n4) {
            const int a0 = v[r].x - lo, a1 = v[r].y - lo, a2 = v[r].z - lo, a3 = v[r].w - lo;
            u32 pk = ((a0 >= 0 && a0 < E) ? (u32)a0 : 255u) | (((a1 >= 0 && a1 < E) ? (u32)a1 : 255u) << 8) |
                     (((a2 >= 0 && a2 < E) ? (u32)a2 : 255u) << 16) | (((a3 >= 0 && a3 < E) ? (u32)a3 : 255u) << 24);
            *(u32*)(s_e + 4 * i) = pk;
          }
        }
      }
    }
    if (tid == 0) {
      for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], G::NW); }
      mbar_init(&s_rfull[0], WR); mbar_init(&s_rfull[1], WR); mbar_init(&s_rfree[0], 1); mbar_init(&s_rfree[1], 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < E) { s_g1[tid] = g1v * gmul; s_g2[tid] = g2v * gmul; s_ready[tid] = 0; }
    __syncthreads();
    #pragma unroll 1
    for (int c = warp; c < nchk; c += nwarp) {
      const int p = c * 32 + lane;
      const int e = (p < P) ? s_e[p] : 255;
      const u32 peers = __match_any_sync(0xffffffffu, e);
      const int rk = __popc(peers & ((1u << lane) - 1u));
      if (p < P) s_rk[p] = (uint8_t)rk;
      if (e != 255 && rk == 0) tab[c * E + e] = (short)__popc(peers);
    }
    __syncthreads();
    short* s_wsum = tab + nchk * E;
    {
      const int per = (nchk + nwarp - 1) / nwarp;
      const int c0 = warp * per, c1 = min(nchk, c0 + per);
      int run = 0;
      if (lane < E)
        _Pragma("unroll 1") for (int c = c0; c < c1; ++c) { const int t = tab[c * E + lane]; tab[c * E + lane] = (short)run; run += t; }
      if (lane < E) s_wsum[warp * E + lane] = (short)run;
    }
    __syncthreads();
    {
      const int per = (nchk + nwarp - 1) / nwarp;
      const int c0 = warp * per, c1 = min(nchk, c0 + per);
      int base = 0;
      if (lane < E) _Pragma("unroll 1") for (int w = 0; w < warp; ++w) base += s_wsum[w * E + lane];
      if (lane < E && base) _Pragma("unroll 1") for (int c = c0; c < c1; ++c) tab[c * E + lane] += (short)base;
    }
    if (warp == 0) {
      int run = 0;
      if (lane < E) _Pragma("unroll 1") for (int w = 0; w < nwarp; ++w) run += s_wsum[w * E + lane];
      const int cnt = (lane < E) ? run : 0;
      int xs = cnt;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, xs, o); if (lane >= o) xs += yv; }
      int nh_ = 0, rem_ = cnt;
      if (cnt > 32) { nh_ = cnt >> 6; rem_ = cnt & 63; if (rem_ > 32) { ++nh_; rem_ = 0; } }
      const int nch = nh_ + ((rem_ + 31) >> 5);
      int hb_ = nh_;
      for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, hb_, o); if (lane >= o) hb_ += yv; }
      if (lane < E) s_hcb[lane] = hb_ - nh_;
      const int u1e = nch * NT1, u2e = nch * NT2;
      int rk_ = lane, rk2_ = lane;
      {   // expert order: early (fits the first wave) < hot (64-token kp units) < the rest
        const u32 lt = (1u << lane) - 1u;
        const bool hot_ = lane < E && nh_ > 0;
        int c1 = (lane < E && !hot_) ? u1e : 0, x1 = c1;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, x1, o); if (lane >= o) x1 += yv; }
        const bool early = lane < E && !hot_ && (x1 - c1) < (int)gridDim.x;
        const u32 hm = __ballot_sync(0xffffffffu, hot_), em = __ballot_sync(0xffffffffu, early);
        const u32 lm = __ballot_sync(0xffffffffu, lane < E) & ~hm & ~em;
        const int lr = __popc(lm & lt);
        if (lane < E) rk_ = early ? __popc(em & lt) : hot_ ? __popc(em) + __popc(hm & lt) : __popc(em) + __popc(hm) + lr;
        rk2_ = rk_;
        if (true) {   // W2 order: the rest by descending token count (ties: index), so the tail holds the shortest units
          u32 gt_ = 0u, eq_ = 0xffffffffu;   // lanes with a larger / equal count (6 bits: rest experts have cnt <= 32)
          #pragma unroll
          for (int bb = 5; bb >= 0; --bb) {
            const u32 bm_ = __ballot_sync(0xffffffffu, (cnt >> bb) & 1);
            if ((cnt >> bb) & 1) eq_ &= bm_; else { gt_ |= eq_ & bm_; eq_ &= ~bm_; }
          }
          if ((lm >> lane) & 1u) rk2_ = __popc(em) + __popc(hm) + __popc(gt_ & lm) + __popc(eq_ & lm & lt);
        }

        if (early) rk2_ = __popc(hm) + __popc(em & lt); else if (hot_) rk2_ = __popc(hm & lt);   // hot W2 units first
      }
      s_ord[rk_] = lane; s_ord2[rk2_] = lane;
      __syncwarp();
      const int eo = s_ord[lane], eo2 = s_ord2[lane];
      const int u1 = __shfl_sync(0xffffffffu, u1e, eo), u2 = __shfl_sync(0xffffffffu, u2e, eo2);
      int a1 = u1, a2 = u2;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int b1 = __shfl_up_sync(0xffffffffu, a1, o), b2 = __shfl_up_sync(0xffffffffu, a2, o);
        if (lane >= o) { a1 += b1; a2 += b2; }
      }
      {
        const int nho = __shfl_sync(0xffffffffu, nh_, eo2), ncho = __shfl_sync(0xffffffffu, nch, eo2);
        int lh = (nho > 0) ? (a2 - u2) + (NT2 - 1) * ncho + nho : 0;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) lh = max(lh, __shfl_xor_sync(0xffffffffu, lh, o));
        const int tot2 = __shfl_sync(0xffffffffu, a2, 31);
        if (lane == 0) s_xk = max(0, min(xk, tot2 - lh));
      }
      {
        const int co = __shfl_sync(0xffffffffu, cnt, eo2);
        int xo = co;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, xo, o); if (lane >= o) xo += yv; }
        s_offr[lane] = xo - co; s_done[lane] = 0; if (lane < E) s_rank[eo2] = lane;
        if (lane == 31) s_offr[32] = xo;
      }
      if (lane < E) { s_cnt[lane] = cnt; s_off[lane] = xs - cnt; s_nch[lane] = nch; s_nh[lane] = nh_; s_pu1[lane] = a1 - u1; s_pu2[lane] = a2 - u2; }
      if (lane == 31) { s_pu1[E] = a1; s_pu2[E] = a2; }
    }
    __syncthreads();
    if (ERL) {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      if (warp == G::NW && lane == 1) {     // s26 pf (after the wait in ERL mode)
        const unsigned tot = (unsigned)M * 8192u, per = ((tot / gridDim.x) + 255u) & ~255u, a = blockIdx.x * per;
        if (a < tot) asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const uint8_t*)x + a), "r"(min(per, tot - a)) : "memory");
      }
    }
    ctr = ctr_ + s_gsel27 * SETSZ;
    if (blockIdx.x == 0) for (int i_ = tid; i_ < SETSZ; i_ += nthr) ctr_[(s_gsel27 ^ 1) * SETSZ + i_] = 0;
    if (warp == 1 && lane == 0) { if (atomicAdd(ctr_ + 2 * SETSZ + 8, 1) == (int)gridDim.x - 1) { ctr_[2 * SETSZ + 8] = 0; atomicAdd(ctr_ + 2 * SETSZ, 1); } }
    if (warp < G::NW) {
      #pragma unroll 1
      for (int p = tid; p < P; p += G::NW * 32) {
        const int e = s_e[p];
        short pos = -1;
        if (e != 255) {
          pos = (short)(s_off[e] + tab[(p >> 5) * E + e] + s_rk[p]);
          s_tok[pos] = (short)(p >> 3);
        }
        s_pos[p] = pos;
      }
      asm volatile("bar.arrive 2, %0;" :: "r"(nthr) : "memory");
    } else if (warp == G::NW + 1) {
      asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory");
      {
        const int nslot = gridDim.x, my = blockIdx.x;
        int tot = 0;
        for (int e = 0; e < E; ++e) {
          const int nh = s_nh[e];
          if (nh == 0) continue;
          const int nr = min(s_cnt[e], nh * 64);
          const int i0 = ((my - tot) % nslot + nslot) % nslot;
          for (int i = i0; i < nr; i += nslot) {
            const int t = s_tok[s_off[e] + i];
            const uint4* src = (const uint4*)(x + (size_t)t * H);
            uint8_t* dst = xg + (size_t)(s_hcb[e] + (i >> 6)) * 524288 + ((i & 63) >> 3) * 4096 + (i & 7) * 16;
            #pragma unroll
            for (int Q = lane; Q < 64; Q += 32) {
              uint4 v[8];
              #pragma unroll
              for (int c = 0; c < 8; ++c) v[c] = __ldg(src + Q * 8 + c);
              uint8_t* d0 = dst + (Q >> 2) * 32768 + (Q & 3) * 1024;
              #pragma unroll
              for (int jc = 0; jc < 8; ++jc) {
                const int h = jc >> 2, cc = jc & 3;
                #define V8C(V) (cc == 0 ? (V).x : cc == 1 ? (V).y : cc == 2 ? (V).z : (V).w)
                *(uint4*)(d0 + jc * 128) = make_uint4(V8C(v[h]), V8C(v[2 + h]), V8C(v[4 + h]), V8C(v[6 + h]));
                #undef V8C
              }
            }
          }
          tot += nr;
        }
      }
      __syncwarp();
      if (lane == 0) { fence_proxy_async(); red_release(&ctr[90], 1); }
      {      // s26 pc: token order for the combine (tokens of early-finishing experts first)
        short* s_ts = s_pos + ((P + 7) & ~7);
        uint8_t* s_key = (uint8_t*)(s_ts + ((M + 15) & ~15));
        for (int i = lane; i < 33; i += 32) s_h[i] = 0;
        __syncwarp();
        for (int t = lane; t < M; t += 32) {
          int k = 0;
          #pragma unroll
          for (int q = 0; q < 8; ++q) {
            const int pp = s_pos[t * 8 + q];
            if (pp >= 0) {
              int l_ = 0, h_ = E - 1;
              while (l_ < h_) { const int md = (l_ + h_ + 1) >> 1; if (s_off[md] <= pp) l_ = md; else h_ = md - 1; }
              k = max(k, 1 + s_rank[l_]);
            }
          }
          s_key[t] = (uint8_t)k; atomicAdd(&s_h[k], 1);
        }
        __syncwarp();
        {
          const int hv = s_h[lane]; int xv = hv;
          #pragma unroll
          for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, xv, o); if (lane >= o) xv += yv; }
          __syncwarp();
          s_h[lane] = xv - hv;
          if (lane == 31) s_h[32] = xv;
        }
        __syncwarp();
        for (int t = lane; t < M; t += 32) { const int k = s_key[t]; s_ts[atomicAdd(&s_h[k], 1)] = (short)t; }
      }
    }
  }
  const int U1 = s_pu1[E], U2F = s_pu2[E];
  const int XK = s_xk;
  const int U2 = U2F + XK, UT = U1 + U2;
  auto decode = [&](int u) -> Unit {
    Unit r;
    r.mode = (u < U1) ? 1 : 2;
    int v = (u < U1) ? u : u - U1;
    int kh = 0, sjk = 0;
    if (r.mode == 2 && v >= U2F - XK) { const int h = v - (U2F - XK), j = h < XK ? h : h - XK; v = (U2F - XK) + j; kh = 1 + (h >= XK); sjk = j; }
    const int* pu = (u < U1) ? s_pu1 : s_pu2;
    int lo_ = 0, hi_ = E - 1;
    while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (pu[mid] <= v) lo_ = mid; else hi_ = mid - 1; }
    r.e = (u < U1) ? s_ord[lo_] : s_ord2[lo_];
    const int rr = v - pu[lo_];
    const int nch = s_nch[r.e];
    r.nt = rr / nch; r.ch = rr - r.nt * nch;
    r.half = kh;
    {
      const int nh = s_nh[r.e];
      if (r.ch < nh) { r.kp = 1; r.ntok = min(64, s_cnt[r.e] - r.ch * 64); r.pbase = s_off[r.e] + r.ch * 64; r.sj = s_hcb[r.e] + r.ch; }
      else { const int c2 = r.ch - nh; r.kp = 0; r.ntok = min(32, s_cnt[r.e] - nh * 64 - c2 * 32); r.pbase = s_off[r.e] + nh * 64 + c2 * 32; }
      if (!r.kp) r.sj = sjk;
    }
    return r;
  };
  if (warp == G::NW) {
    const u64 pol_w = policy_evict_first();
    const u64 pol_x = policy_evict_last();
    int it = 0;
    bool pos_ready = false;
    bool xg_ok = false;
    int u = __shfl_sync(0xffffffffu, first_u, 0);
    for (;;) {
      if (u >= UT) { if (lane == 0 && u == UT + (int)gridDim.x - 1) ctr_[2 * SETSZ + 12] = 0; break; }
      const Unit un = decode(u);
      const int e = un.e;
      if (un.kp) {
        const int nmt_all = (un.mode == 1 ? N1 : H) / 16;
        const uint8_t* wbase = (un.mode == 1 ? w13n : w2n) + ((size_t)e * 8 * nmt_all + (size_t)un.nt * 16) * 4096;
        const uint8_t* sbase = (un.mode == 1 ? w13ns : w2ns) + ((size_t)e * 8 * nmt_all + (size_t)un.nt * 16) * 512;
        for (int s = 0; s < 16; ++s, ++it) {
          const int slot = it % ST;
          mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
          uint8_t* st = smem + slot * G::STAGE;
          if (lane == 0 && s == 0) {
            s_unit[slot] = u;
            int* q_ = s_ui + (slot) * 9; q_[0] = un.mode; q_[1] = un.e; q_[2] = un.nt; q_[3] = un.ch; q_[4] = un.ntok; q_[5] = un.pbase; q_[6] = un.half; q_[7] = un.kp; q_[8] = un.sj;
          }
          if (!pos_ready) { __syncwarp(); asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory"); pos_ready = true; }
          if (un.mode == 2 && !s_ready[e]) {
            const int need = s_nch[e] * NT1 * WR;
            while (ld_acquire(&ctr[8 + e]) < need) __nanosleep(64);
            fence_proxy_async();
            __syncwarp();
            if (lane == 0) s_ready[e] = 1;
          }
          if (un.mode == 1 && !xg_ok) {
            while (ld_acquire(&ctr[90]) < (int)gridDim.x) __nanosleep(64);
            fence_proxy_async();
            xg_ok = true;
          }
          if (lane == 0) mbar_expect_tx(&full[slot], 32768 + 4096 + 32768);
          __syncwarp();
          if (lane == 0) {
            const int row = (e * 8 + (s >> 1)) * nmt_all + un.nt * 16;
            tma3d(st, un.mode == 1 ? w13n : w2n, 0, 2 * (s & 1), row, &full[slot], pol_w);
            tma3d(st + 32768, un.mode == 1 ? w13ns : w2ns, 0, 2 * (s & 1), row, &full[slot], pol_w);
          }
          if (lane == 0)
            bulk_g2s(st + 40960, (un.mode == 1 ? xg : interh) + (size_t)un.sj * 524288 + (size_t)s * 32768, 32768, &full[slot], pol_x);
          __syncwarp();
          if (s == 15) {
            int nu = 0;
            if (lane == 0) nu = atomicAdd(ctr_ + 2 * SETSZ + 12, 1);
            u = __shfl_sync(0xffffffffu, nu, 0);
          }
        }
        continue;
      }
      const uint8_t* wq = (un.mode == 1) ? w13q : w2q;
      const uint8_t* wsc = (un.mode == 1) ? w13s : w2s;
      const int nmt_all = (un.mode == 1 ? N1 : H) / 16;
      const int nmt_u = G::NMT;
      const u32 wbytes = G::W_BYTES;
      const u32 sbytes = G::S_BYTES;
      const uint8_t* wbase = wq + ((size_t)e * NST * nmt_all + (size_t)un.nt * nmt_u) * (KS * 8);
      const uint8_t* sbase = wsc + ((size_t)e * NST * nmt_all + (size_t)un.nt * nmt_u) * KS;
      const __nv_bfloat16* xrow[(G::TT + 31) / 32];
      const int nsub = 1, nst_u = un.half ? NST / 2 : NST;
      const int k0 = un.half ? (un.half - 1) * (NST / 2) : 0;
      const u32 bytes = nsub * (wbytes + sbytes + un.ntok * (un.mode == 1 ? KS * 2 : G::XSTR));
      for (int s = 0; s < nst_u; ++s, ++it) {
        const int slot = it % ST;
        mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
        uint8_t* st = smem + slot * G::STAGE;
        if (un.mode == 2 && !pos_ready) { __syncwarp(); asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory"); pos_ready = true; }   // wfix
        if (lane == 0) {
          if (s == 0) s_unit[slot] = u;
          if (s == 0) { int* q_ = s_ui + (slot) * 9; q_[0] = un.mode; q_[1] = un.e; q_[2] = un.nt; q_[3] = un.ch; q_[4] = un.ntok; q_[5] = un.pbase; q_[6] = un.half; q_[7] = un.kp; q_[8] = un.sj; }
          mbar_expect_tx(&full[slot], bytes);
          for (int sb = 0; sb < nsub; ++sb) {
            const int kc = k0 + s * nsub + sb;
            bulk_g2s(st + sb * (wbytes + sbytes), wbase + (size_t)kc * nmt_all * (KS * 8), wbytes, &full[slot], pol_w);
            bulk_g2s(st + sb * (wbytes + sbytes) + wbytes, sbase + (size_t)kc * nmt_all * KS, sbytes, &full[slot], pol_w);
          }
          if (un.mode == 2) {
            if (!s_ready[e]) {
              const int need = s_nch[e] * NT1 * WR;
              while (ld_acquire(&ctr[8 + e]) < need) __nanosleep(64);
              fence_proxy_async();
              s_ready[e] = 1;
            }
            for (int sb = 0; sb < nsub; ++sb) {
              const int kc = k0 + s * nsub + sb;
              bulk_g2s(st + nsub * (wbytes + sbytes) + sb * un.ntok * G::XSTR, inter + ((size_t)kc * P + un.pbase) * (G::XSTR / 2),
                       un.ntok * G::XSTR, &full[slot], pol_x);
            }
          }
        }
        if (!pos_ready) { __syncwarp(); asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory"); pos_ready = true; }
        if (un.mode == 1 && s == 0) {
          #pragma unroll
          for (int i = 0; i < (G::TT + 31) / 32; ++i) {
            const int ti = lane + 32 * i;
            const int row = (ti < un.ntok) ? s_tok[un.pbase + ti] : 0;
            xrow[i] = x + (size_t)row * H;
          }
        }
        if (un.mode == 1) {
          __syncwarp();
          #pragma unroll
          for (int i = 0; i < (G::TT + 31) / 32; ++i) {
            const int ti = lane + 32 * i;
            if (ti < un.ntok)
              bulk_g2s(st + G::W_BYTES + G::S_BYTES + ti * G::XSTR, xrow[i] + (size_t)s * KS, KS * 2, &full[slot], pol_x);
          }
        }
        __syncwarp();   // keep the producer warp's lanes in the same stage (lanes running ahead hung the ring)
        if (s == nst_u - 1) {
          int nu = 0;
          if (lane == 0) nu = atomicAdd(ctr_ + 2 * SETSZ + 12, 1);
          u = __shfl_sync(0xffffffffu, nu, 0);
        }
      }
    }
    if (!pos_ready) { __syncwarp(); asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory"); }
    {
      const int slot = it % ST;
      mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
      if (lane == 0) { s_unit[slot] = -1; mbar_arrive(&full[slot]); }
      __syncwarp();
    }
  } else if (warp < G::NW) {
    const int wr = warp / WK, wk = warp % WK;
    const int g = lane >> 2, t4 = lane & 3;
    int it = 0, kr = 0;
    for (;;) {
      const int slot0 = it % ST;
      mbar_wait(&full[slot0], (it / ST) & 1);
      const int u = s_unit[slot0];
      if (u < 0) {
        if (wk == 0 && lane == 0) {
          const int rb = kr & 1;
          mbar_wait(&s_rfree[rb], ((kr >> 1) - 1) & 1);
          if (wr == 0) s_rc[rb] = -1;
          mbar_arrive(&s_rfull[rb]);
        }
        break;
      }
      const Unit un = [&]() { Unit r_; const int* q_ = s_ui + (slot0) * 9; r_.mode = q_[0]; r_.e = q_[1]; r_.nt = q_[2]; r_.ch = q_[3]; r_.ntok = q_[4]; r_.pbase = q_[5]; r_.half = q_[6]; r_.kp = q_[7]; r_.sj = q_[8]; return r_; }();
      if (un.kp) {
      float acc[64];
      #pragma unroll
      for (int i = 0; i < 64; ++i) acc[i] = 0.f;
      float (&a3)[MT][8][4] = *reinterpret_cast<float (*)[MT][8][4]>(acc);
      float nwr[MT][2];
      const int mt_u = MT;
      if (un.mode == 2 && wk == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
          const int rb = (un.nt * (mt_u * WR) + wr * mt_u + min(m, mt_u - 1)) * 16 + g;
          nwr[m][0] = __ldg(nw + rb); nwr[m][1] = __ldg(nw + rb + 8);
        }
      }
      const int ntu = (un.ntok + 7) >> 3;
      wg_unit<ST, G::STAGE>(*reinterpret_cast<float (*)[2][32]>(acc), smem, full, empty, it, lane, wr);
      if (WK > 1) {
        if (wk > 0) {
          float* dst = red + ((wr * (WK - 1) + (wk - 1)) * G::ACC) * 32;
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) dst[i * 32 + lane] = acc[i];
        }
        if (wk > 0) asm volatile("bar.arrive %0, %1;" :: "r"(3 + wr), "r"(WK * 32) : "memory");
        else asm volatile("bar.sync %0, %1;" :: "r"(3 + wr), "r"(WK * 32) : "memory");
        if (wk == 0) {
          for (int w = 0; w < WK - 1; ++w) {
            const float* src = red + ((wr * (WK - 1) + w) * G::ACC) * 32;
            #pragma unroll
            for (int i = 0; i < G::ACC; ++i) acc[i] += src[i * 32 + lane];
          }
        }
      }
      if (wk == 0) {
        if (un.mode == 1) {
          const float gs = s_g1[un.e];
          #pragma unroll
          for (int m = 0; m < MT; m += 2) {
            const u32 c16 = (u32)((un.nt * G::NMT + wr * MT + m) >> 1) * 16u;   // 16-aligned column block
            uint8_t* hb = interh + (size_t)un.sj * 524288 + (c16 >> 8) * 32768 + (((c16 >> 6) & 3) * 8 + (g >> 1)) * 128 + (2 * t4) * 16 + (((c16 >> 4) & 3) * 2 + (g & 1)) * 2;
            #pragma unroll
            for (int n = 0; n < 8; ++n)
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                const float hg = acc[(m * 8 + n) * 4 + i] * gs, hu = acc[((m + 1) * 8 + n) * 4 + i] * gs;
                const float v = silu_f(hg) * hu;
                if (ti < un.ntok) *(__nv_bfloat16*)(hb + n * 4096 + (i & 1) * 16 + (i >> 1) * 512) = __float2bfloat16_rn(v);
              }
          }
          if (un.nt == 0 && wr == 0)
            for (int ti = lane; ti < un.ntok; ti += 32) ssq[un.pbase + ti] = 0.f;
        } else {
          const float gs = s_g2[un.e];
          #pragma unroll
          for (int n = 0; n < 8; ++n) {
            float sq0 = 0.f, sq1 = 0.f;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
              if (m >= mt_u) break;
              const int rbase = (un.nt * (mt_u * WR) + wr * mt_u + m) * 16 + g;
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                const int row = rbase + ((i >> 1) << 3);
                const float v = acc[(m * 8 + n) * 4 + i] * gs;
                const __nv_bfloat16 vb = __float2bfloat16_rn(v);
                if (ti < un.ntok) y[(size_t)(un.pbase + ti) * H + row] = vb;
                const float vn = __bfloat162float(vb) * nwr[m][i >> 1];
                if (i & 1) sq1 += vn * vn; else sq0 += vn * vn;
              }
            }
            #pragma unroll
            for (int o = 4; o < 32; o <<= 1) { sq0 += __shfl_xor_sync(0xffffffffu, sq0, o); sq1 += __shfl_xor_sync(0xffffffffu, sq1, o); }
            if (g == 0) {
              const int ti = n * 8 + 2 * t4;
              if (ti < un.ntok) atomicAdd(&ssq[un.pbase + ti], sq0);
              if (ti + 1 < un.ntok) atomicAdd(&ssq[un.pbase + ti + 1], sq1);
            }
          }
        }
      }
      } else {
      float acc[G::ACC];
      #pragma unroll
      for (int i = 0; i < G::ACC; ++i) acc[i] = 0.f;
      float (&a3)[MT][NT][4] = *reinterpret_cast<float (*)[MT][NT][4]>(acc);
      float nwr[MT][2];
      const int mt_u = MT;
      if (un.mode == 2 && wk == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
          const int rb = (un.nt * (mt_u * WR) + wr * mt_u + min(m, mt_u - 1)) * 16 + g;
          nwr[m][0] = __ldg(nw + rb); nwr[m][1] = __ldg(nw + rb + 8);
        }
      }
      const int ntu = (un.ntok + 7) >> 3;
      {
        const int nstg = un.half ? NST / 2 : NST;
        if (NT >= 4 && ntu == 3) dense_unit_v<G, (NT >= 4 ? 3 : 1), G::STAGE>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
        else if (NT >= 3 && ntu > 2) dense_unit_v<G, NT, G::STAGE>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
        else if (NT >= 2 && ntu > 1) dense_unit_v<G, (NT >= 2 ? 2 : 1), G::STAGE>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
        else dense_unit_v<G, 1, G::STAGE>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2);
      }
      if (WK > 1) {
        if (wk > 0) {
          float* dst = red + ((wr * (WK - 1) + (wk - 1)) * G::ACC) * 32;
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) dst[i * 32 + lane] = acc[i];
        }
        if (wk > 0) asm volatile("bar.arrive %0, %1;" :: "r"(3 + wr), "r"(WK * 32) : "memory");
        else asm volatile("bar.sync %0, %1;" :: "r"(3 + wr), "r"(WK * 32) : "memory");
        if (wk == 0) {
          for (int w = 0; w < WK - 1; ++w) {
            const float* src = red + ((wr * (WK - 1) + w) * G::ACC) * 32;
            #pragma unroll
            for (int i = 0; i < G::ACC; ++i) acc[i] += src[i * 32 + lane];
          }
        }
      }
      if (un.half == 1) {
        float* mine = kscr + ((size_t)un.sj * WR + wr) * (G::ACC * 32) + lane;
        #pragma unroll
        for (int i = 0; i < G::ACC; ++i) __stcg(mine + i * 32, acc[i]);
        __syncwarp();
        if (lane == 0) red_release(&kflag[un.sj * WR + wr], 1);
        continue;
      }
      if (un.half == 2) {
        if (lane == 0) { while (ld_acquire(&kflag[un.sj * WR + wr]) == 0) __nanosleep(20); }
        __syncwarp();
        const float* oth = kscr + ((size_t)un.sj * WR + wr) * (G::ACC * 32) + lane;
        #pragma unroll
        for (int i = 0; i < G::ACC; ++i) acc[i] += __ldcg(oth + i * 32);
        if (lane == 0) kflag[un.sj * WR + wr] = 0;
      }
      if (wk == 0) {
        if (un.mode == 1) {
          const float gs = s_g1[un.e];
          #pragma unroll
          for (int m = 0; m < MT; m += 2) {
            const u32 c16 = (u32)((un.nt * G::NMT + wr * MT + m) >> 1) * 16u;   // 16-aligned: one k chunk
            __nv_bfloat16* ib = inter + ((size_t)(c16 / KS) * P + un.pbase + 2 * t4) * (G::XSTR / 2) + (c16 % KS) + g;
            #pragma unroll
            for (int n = 0; n < NT; ++n)
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                const float hg = acc[(m * NT + n) * 4 + i] * gs, hu = acc[((m + 1) * NT + n) * 4 + i] * gs;
                const float v = silu_f(hg) * hu;
                if (ti < un.ntok) ib[(n * 8 + (i & 1)) * (G::XSTR / 2) + ((i >> 1) << 3)] = __float2bfloat16_rn(v);
              }
          }
          if (un.nt == 0 && wr == 0)
            for (int ti = lane; ti < un.ntok; ti += 32) ssq[un.pbase + ti] = 0.f;
        } else {
          const float gs = s_g2[un.e];
          float sq[2 * NT];                  // [n][token column 2t4 / 2t4+1]
          #pragma unroll
          for (int n = 0; n < NT; ++n) {
            float sq0 = 0.f, sq1 = 0.f;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
              if (m >= mt_u) break;
              const int rbase = (un.nt * (mt_u * WR) + wr * mt_u + m) * 16 + g;
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                const int row = rbase + ((i >> 1) << 3);
                const float v = acc[(m * NT + n) * 4 + i] * gs;
                const __nv_bfloat16 vb = __float2bfloat16_rn(v);
                if (ti < un.ntok) y[(size_t)(un.pbase + ti) * H + row] = vb;
                const float vn = __bfloat162float(vb) * nwr[m][i >> 1];
                if (i & 1) sq1 += vn * vn; else sq0 += vn * vn;
              }
            }
            sq[2 * n] = sq0; sq[2 * n + 1] = sq1;
          }
          {
            // reduce-scatter over g (lane bits 4, 3, 2): lane group g ends with value index (g >> (3 - log2 2NT))
            int cnt = 2 * NT, idx = 0;
            #pragma unroll
            for (int o = 16; o >= 4; o >>= 1) {
              const bool hi = (lane & o) != 0;
              if (cnt > 1) {
                const int hf = cnt >> 1;
                #pragma unroll
                for (int j = 0; j < hf; ++j) {
                  const float a_ = sq[j], b_ = sq[j + hf];
                  sq[j] = (hi ? b_ : a_) + __shfl_xor_sync(0xffffffffu, hi ? a_ : b_, o);
                }
                if (hi) idx += hf;
                cnt = hf;
              } else {
                sq[0] += __shfl_xor_sync(0xffffffffu, sq[0], o);
              }
            }
            constexpr int SH = (2 * NT >= 8) ? 0 : (2 * NT == 4) ? 1 : 2;     // lanes sharing one value: low SH bits of g
            const int ti = (idx >> 1) * 8 + 2 * t4 + (idx & 1);
            if ((g & ((1 << SH) - 1)) == 0 && ti < un.ntok) atomicAdd(&ssq[un.pbase + ti], sq[0]);
          }
        }
      }
      }
      if (wk == 0) {
        __syncwarp();
        if (lane == 0) {
          const int rb = kr & 1;
          mbar_wait(&s_rfree[rb], ((kr >> 1) - 1) & 1);
          if (wr == 0) s_rc[rb] = un.mode == 1 ? 8 + un.e : 40 + un.e;
          mbar_arrive(&s_rfull[rb]);
        }
        ++kr;
      }
    }
  } else if (warp == G::NW + 1) {
    for (int kr = 0;; ++kr) {
      const int rb = kr & 1;
      int c = 0;
      if (lane == 0) {
        mbar_wait(&s_rfull[rb], (kr >> 1) & 1);
        c = s_rc[rb];
        if (c >= 0) { fence_proxy_async(); red_release(&ctr[c], WR); }
        mbar_arrive(&s_rfree[rb]);
      }
      if (__shfl_sync(0xffffffffu, c, 0) == -1) break;
    }
  }
  __syncthreads();
  if (tid == 0) { while (ld_acquire(&ctr[90]) < (int)gridDim.x) __nanosleep(64); }
  __syncthreads();
  const short* s_ts = s_pos + ((P + 7) & ~7);
  const int NI = M * (H / 256);
  int b0 = 0;
  if (lane == 0) b0 = atomicAdd(&ctr[3], 1);
  b0 = __shfl_sync(0xffffffffu, b0, 0);
  while (b0 < NI) {
    const int t = s_ts[b0 >> 4], c = b0 & 15;
    const int idx = c * 256 + lane * 8;
    float twv[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) twv[q] = __ldg(topw + t * 8 + q);
    const float4 w0 = __ldg((const float4*)(nw + idx)), w1 = __ldg((const float4*)(nw + idx + 4));
    if (lane < 8) {
      const int p = s_pos[t * 8 + lane];
      if (p >= 0) {
        const int e = __ldg(ids + t * 8 + lane) - lo;
        if (!*(volatile int*)&s_done[e]) {
          const int need = s_nch[e] * NT2 * WR;
          while (ld_acquire(&ctr[40 + e]) < need) __nanosleep(32);
          *(volatile int*)&s_done[e] = 1;
        }
      }
    }
    __syncwarp();
    int bn = 0;
    if (lane == 0) bn = atomicAdd(&ctr[3], 1);
    int pos[8]; uint4 yv[8]; float sq[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      pos[q] = s_pos[t * 8 + q];
      if (pos[q] >= 0) { yv[q] = __ldcg((const uint4*)(y + (size_t)pos[q] * H + idx)); sq[q] = __ldcg(&ssq[pos[q]]); }
    }
    float o[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = 0.f;
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
      if (pos[q] < 0) continue;
      const float cf = twv[q] * rsqrtf(sq[q] * (1.f / H) + eps);
      const __nv_bfloat16* yb = (const __nv_bfloat16*)&yv[q];
      #pragma unroll
      for (int i = 0; i < 8; ++i) o[i] += cf * __bfloat162float(yb[i]);
    }
    o[0] *= w0.x; o[1] *= w0.y; o[2] *= w0.z; o[3] *= w0.w; o[4] *= w1.x; o[5] *= w1.y; o[6] *= w1.z; o[7] *= w1.w;
    uint4 ov; __nv_bfloat16* ob = (__nv_bfloat16*)&ov;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(o[i]);
    *(uint4*)(out + (size_t)t * H + idx) = ov;
    b0 = __shfl_sync(0xffffffffu, bn, 0);
  }
}
template<int MT_, int NT_, int WR_, int WK_, int ST_, int KS_ = 512, int SC_ = 0>
struct CfgE : Cfg<MT_, NT_, WR_, WK_, ST_, KS_, SC_> {
  static constexpr bool BF = (WK_ == 1);
  static constexpr int SB = BF ? 1 : 2;
  static constexpr int NE = BF ? (WR_ >= 4 ? 4 : WR_) : 1;
  static constexpr int RED_FLOATS = BF ? (WR_ * MT_ * NT_ * 4 * 32) / 2 : 2 * WR_ * WK_ * MT_ * NT_ * 4 * 32;
};
template<int MT, int NT, int WR, int WK, int ST, int BPS, int H2, int KSZ>
__global__ void __launch_bounds__((WR * WK + 1 + (WK == 1 ? (WR >= 4 ? 4 : WR) : 1)) * 32, BPS)
moe_fused_ep(const uint8_t* __restrict__ w13q, const uint8_t* __restrict__ w13s,
          const uint8_t* __restrict__ w2q, const uint8_t* __restrict__ w2s,
          const float* __restrict__ gs13, const float* __restrict__ gs2, const float* __restrict__ nw,
          const __nv_bfloat16* __restrict__ x, const int* __restrict__ ids, const float* __restrict__ topw,
          __nv_bfloat16* __restrict__ inter, __nv_bfloat16* __restrict__ y, float* __restrict__ ssq,
          int* __restrict__ ctr_, __nv_bfloat16* __restrict__ out, short* __restrict__ gtp,
          int M, int E, const int* __restrict__ lo_p, u32 mul2, float gmul, float eps, int xk, float* __restrict__ kscr, int* __restrict__ kflag, u32 c0)
{
  constexpr bool ERLV = true;
  const bool ERL = ERLV && ((xk >> 27) & 1);
  xk &= ~(1 << 27);
  if (!ERL) asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int etag = ERL ? (((*(volatile int*)(ctr_ + 2 * SETSZ) + 1) & 0xFFFFFF) << 8) : 0;
  const int* etw = kflag + 63488;
  const int lo = lo_p[0];
  static_assert(H2 == 3 || H2 == 9 || H2 == 11, "moe_fused_ep: lean (3) / compact (9, 11) variants");
  constexpr bool HOTM = true;
  constexpr bool FSCC = H2 >= 8;
  typedef CfgE<MT, NT, WR, WK, ST, (KSZ & ~3), (KSZ & 3)> G;
  constexpr bool KSQ = (WK == 1 || H2 == 9);
  constexpr bool VO = HOTM && MT == 2 && NT == 4 && WR == 8 && WK == 1;
  constexpr bool CBP = (MT == 2 && NT == 2 && WR == 4 && WK == 1);
  constexpr bool CBC = WK > 1;
  constexpr bool WPA = HOTM && ((MT == 2 && NT == 2 && WR == 4 && WK == 1));
  constexpr bool SNK = HOTM && (MT == 2 && NT == 2 && WR == 4 && WK == 1);
  constexpr bool S27_VKC = HOTM && ((MT == 2 && NT == 4 && WR == 8 && WK == 1));
  constexpr bool S27_VPC = HOTM && ((MT == 2 && NT == 4 && WR == 8 && WK == 1));
  constexpr bool S27_WGEN = HOTM && ((MT == 4 && NT == 1 && WR == 1 && WK == 4) || (MT == 4 && NT == 1 && WR == 2 && WK == 2));
  constexpr bool S27_WCP = HOTM && ((MT == 4 && NT == 1 && WR == 1 && WK == 4) || (MT == 4 && NT == 1 && WR == 2 && WK == 2));
  constexpr int H = 4096, I = 4096, N1 = 2 * I, KS = G::KS;
  constexpr int NST = H / KS;
  constexpr int NT1 = N1 / G::TR, NT2 = H / G::TR;
  extern __shared__ __align__(128) uint8_t smem[];
  float* red = (float*)(smem + ST * G::STAGE);
  u64* full = (u64*)(smem + ST * G::STAGE + G::RED_FLOATS * 4);
  u64* empty = full + ST;
  u64* efull = empty + ST;
  int* s_unit = (int*)(efull + 4);
  const int P = M * 8;
  constexpr bool TSM = (MT == 2 && NT == 2 && WR == 4 && WK == 1 && H2 == 3);
  short* s_tok = (G::BF && !TSM) ? gtp + (size_t)blockIdx.x * (2 * ((P + 7) & ~7)) : (short*)(s_unit + ST + 4);
  short* s_pos = s_tok + ((P + 7) & ~7);
  __shared__ int s_cnt[EMAX], s_off[EMAX], s_nch[EMAX], s_pu1[EMAX + 1], s_pu2[EMAX + 1];
  __shared__ int s_ord2[32];
  __shared__ float s_g1[EMAX], s_g2[EMAX];
  __shared__ int s_ready[EMAX];
  __shared__ int s_ui[(ST + 2) * 9];
  constexpr bool PREON = HOTM && (WK > 1);
  constexpr bool FP = HOTM && NT == 2;
  constexpr bool RU1 = (MT == 4 && NT == 1 && WR == 1 && WK == 4) || (MT == 2 && NT == 2 && WR == 4 && WK == 1);   // s54 ru1 (DEC, MID16)
  constexpr bool PRE = PREON || FP;
  constexpr bool QS = KSQ && (SNK);   // s56 QSPL: two-level K-split tail (halves, then 1 << QB pieces)
  __shared__ int s_pre[PRE ? 2 : 1];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int nthr = blockDim.x, nwarp = nthr >> 5;
  const bool SCL = true;
  int first_u = 0;
  __shared__ int s_gsel;
  if (!PRE && warp == G::NW && lane == 0) first_u = SCL ? (int)blockIdx.x : atomicAdd(ctr_ + 2 * SETSZ + 4, 1);
  if (warp == (PRE ? G::NW : G::NW + 1) && lane == 0) s_gsel = *(volatile int*)(ctr_ + 2 * SETSZ) & 1;
  int fu0 = 0;
  if (PRE && warp == (FP ? (G::NW + 1) : 0) && lane == 0) fu0 = SCL ? (int)blockIdx.x : atomicAdd(ctr_ + 2 * SETSZ + 4, 1);
  float g1v = 0.f, g2v = 0.f;
  if (HOTM && tid < E) { g1v = __ldg(gs13 + tid); g2v = __ldg(gs2 + tid); }
  {
    static_assert(!FP || G::RED_FLOATS * 4 >= 1024 + 16 * 64 && (WR * WK + 1 + G::NE) <= 16, "routing scratch in red");
    uint8_t* s_e = (FP && P <= 256) ? (uint8_t*)red : smem + (ST - 1) * G::STAGE;
    uint8_t* s_rk = s_e + ((P + 15) & ~15);
    short* tab = (short*)(s_rk + ((P + 15) & ~15));
    const int nchk = (P + 31) >> 5;
    const bool fpp = FP && P <= 256;
    if (FP && warp == (G::NW + 1)) {
      if (fpp) {
        const int4* ids4_ = (const int4*)ids;
        int4 v0 = make_int4(-1, -1, -1, -1), v1 = v0;
        if (lane * 4 < P) v0 = ERL ? ert_ld4(etw + lane * 4, etag, ids4_ + lane) : __ldg(ids4_ + lane);
        if (128 + lane * 4 < P) v1 = ERL ? ert_ld4(etw + 128 + lane * 4, etag, ids4_ + 32 + lane) : __ldg(ids4_ + 32 + lane);
        if (lane == 0) {
          for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], G::NW); }
          mbar_init(&efull[0], G::NW); mbar_init(&efull[1], G::NW); mbar_init(&efull[2], G::NE); mbar_init(&efull[3], G::NE);
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        }
        int exv[8];
        {
          const int raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
          #pragma unroll
          for (int j = 0; j < 8; ++j) { const int a_ = raw[j] - lo; exv[j] = (raw[j] >= 0 && a_ >= 0 && a_ < E) ? a_ : 255; }
        }
        u32 msk = 0;
        #pragma unroll
        for (int j = 0; j < 8; ++j) if (exv[j] != 255) msk |= 1u << exv[j];
        msk = __reduce_or_sync(0xffffffffu, msk);
        const int fu = __shfl_sync(0xffffffffu, fu0, 0);
        int ub = 0, ob = 0, ef = -1, cf = 0, ncf = 1;
        while (msk) {
          const int ee = __ffs(msk) - 1; msk &= msk - 1;
          int c = 0;
          #pragma unroll
          for (int j = 0; j < 8; ++j) c += __popc(__ballot_sync(0xffffffffu, exv[j] == ee));
          const int nc = (c + G::TT - 1) / G::TT;
          if (fu < ub + nc * NT1) { ef = ee; cf = c; ncf = nc; break; }
          ub += nc * NT1; ob += c;
        }
        if (ef >= 0) {
          const int rr = fu - ub, nt = rr / ncf, ch = rr - nt * ncf;
          const int ntok = min(G::TT, cf - ch * G::TT);
          if (lane == 0) {
            s_unit[0] = fu;
            int* q_ = s_ui; q_[0] = 1; q_[1] = ef; q_[2] = nt; q_[3] = ch; q_[4] = ntok; q_[5] = ob + ch * G::TT; q_[6] = 0; q_[7] = 0; q_[8] = 0;
            const size_t mo = (size_t)ef * NST * (N1 / 16) + (size_t)nt * G::NMT;
            const u64 pw = policy_evict_first();
            #pragma unroll
            for (int s2 = 0; s2 < 1; ++s2) {
              mbar_expect_tx(&full[s2], G::W_BYTES + G::S_BYTES + ntok * KS * 2);
              bulk_g2s(smem + s2 * G::STAGE, w13q + (mo + (size_t)s2 * (N1 / 16)) * (KS * 8), G::W_BYTES, &full[s2], pw);
              bulk_g2s(smem + s2 * G::STAGE + G::W_BYTES, w13s + (mo + (size_t)s2 * (N1 / 16)) * G::SMT, G::S_BYTES, &full[s2], pw);
            }
          }
          __syncwarp();
        }
        if (lane == 0) { s_pre[0] = (ef >= 0) ? 1 : 0; s_pre[1] = fu; }
      } else if (lane == 0) { s_pre[0] = 0; s_pre[1] = fu0; }
    }
    if constexpr (RU1) {
    #pragma unroll 1
    for (int i = tid; i < nchk * E; i += nthr) tab[i] = 0;
    } else {
    for (int i = tid; i < nchk * E; i += nthr) tab[i] = 0;
    }
    {
      const int4* ids4 = (const int4*)ids;
      const int n4 = P >> 2;
      if constexpr (RU1) {
      #pragma unroll 1
      for (int b = 0; b < n4; b += 4 * nthr) {
        int4 v[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) { const int i = b + r * nthr + tid; if (i < n4) v[r] = ERL ? ert_ld4(etw + 4 * i, etag, ids4 + i) : __ldg(ids4 + i); }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int i = b + r * nthr + tid;
          if (i < n4) {
            const int a0 = v[r].x - lo, a1 = v[r].y - lo, a2 = v[r].z - lo, a3 = v[r].w - lo;
            u32 pk = ((a0 >= 0 && a0 < E) ? (u32)a0 : 255u) | (((a1 >= 0 && a1 < E) ? (u32)a1 : 255u) << 8) |
                     (((a2 >= 0 && a2 < E) ? (u32)a2 : 255u) << 16) | (((a3 >= 0 && a3 < E) ? (u32)a3 : 255u) << 24);
            *(u32*)(s_e + 4 * i) = pk;
          }
        }
      }
      } else {
      for (int b = 0; b < n4; b += 4 * nthr) {
        int4 v[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) { const int i = b + r * nthr + tid; if (i < n4) v[r] = ERL ? ert_ld4(etw + 4 * i, etag, ids4 + i) : __ldg(ids4 + i); }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int i = b + r * nthr + tid;
          if (i < n4) {
            const int a0 = v[r].x - lo, a1 = v[r].y - lo, a2 = v[r].z - lo, a3 = v[r].w - lo;
            u32 pk = ((a0 >= 0 && a0 < E) ? (u32)a0 : 255u) | (((a1 >= 0 && a1 < E) ? (u32)a1 : 255u) << 8) |
                     (((a2 >= 0 && a2 < E) ? (u32)a2 : 255u) << 16) | (((a3 >= 0 && a3 < E) ? (u32)a3 : 255u) << 24);
            *(u32*)(s_e + 4 * i) = pk;
          }
        }
      }
      }
    }
    bool fpre = false;
    if constexpr (PREON && !FP) {
      if (warp == 0 && P <= 64) {   // fp1: fast first-unit pre-issue
        __syncwarp();
        const int e0 = (lane < P) ? s_e[lane] : 255, e1 = (lane + 32 < P) ? s_e[lane + 32] : 255;
        const u32 m_ = __reduce_or_sync(0xffffffffu, (e0 != 255 ? 1u << e0 : 0u) | (e1 != 255 ? 1u << e1 : 0u));
        const int fu = __shfl_sync(0xffffffffu, fu0, 0);
        if (lane == 0) {
          for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], G::NW); }
          mbar_init(&efull[0], G::NW); mbar_init(&efull[1], G::NW); mbar_init(&efull[2], G::NE); mbar_init(&efull[3], G::NE);
          asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
          s_pre[0] = 0; s_pre[1] = fu;
        }
        if (fu < __popc(m_) * NT1) {
          const int k = fu / NT1, nt = fu - k * NT1;
          u32 mm = m_;
          for (int q = 0; q < k; ++q) mm &= mm - 1;
          const int e = __ffs(mm) - 1;
          const u32 b0 = __ballot_sync(0xffffffffu, e0 == e), b1 = __ballot_sync(0xffffffffu, e1 == e);
          const int ntok = __popc(b0) + __popc(b1);
          const int oe = __popc(__ballot_sync(0xffffffffu, e0 < e)) + __popc(__ballot_sync(0xffffffffu, e1 < e));
          if (ERL) asm volatile("griddepcontrol.wait;" ::: "memory");
          if (lane == 0) {
            s_unit[0] = fu;
            int* q_ = s_ui; q_[0] = 1; q_[1] = e; q_[2] = nt; q_[3] = 0; q_[4] = ntok; q_[5] = oe; q_[6] = 0; q_[7] = 0; q_[8] = 0;
            const size_t mo = (size_t)e * NST * (N1 / 16) + (size_t)nt * G::NMT;
            const u64 pw = policy_evict_first();
            mbar_expect_tx(&full[0], G::W_BYTES + G::S_BYTES + ntok * KS * 2);
            bulk_g2s(smem, w13q + mo * (KS * 8), G::W_BYTES, &full[0], pw);
            bulk_g2s(smem + G::W_BYTES, w13s + mo * G::SMT, G::S_BYTES, &full[0], pw);
            s_pre[0] = 1;
          }
          __syncwarp();
          const u64 px = policy_evict_last();
          const u32 lt = (1u << lane) - 1u;
          if (e0 == e) bulk_g2s(smem + G::W_BYTES + G::S_BYTES + __popc(b0 & lt) * G::XSTR, x + (size_t)(lane >> 3) * H, KS * 2, &full[0], px);
          if (e1 == e) bulk_g2s(smem + G::W_BYTES + G::S_BYTES + (__popc(b0) + __popc(b1 & lt)) * G::XSTR, x + (size_t)((lane + 32) >> 3) * H, KS * 2, &full[0], px);
        }
        fpre = true;
      }
    }
    if (tid == 0 && !fpp && !fpre) {
      if (PREON && !FP) { s_pre[0] = 0; s_pre[1] = fu0; }
      for (int s = 0; s < ST; ++s) { mbar_init(&full[s], 1); mbar_init(&empty[s], G::NW); }
      mbar_init(&efull[0], G::NW); mbar_init(&efull[1], G::NW); mbar_init(&efull[2], G::NE); mbar_init(&efull[3], G::NE);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    if (tid < E) { s_g1[tid] = g1v * gmul; s_g2[tid] = g2v * gmul; s_ready[tid] = 0; }
    __syncthreads();
    if constexpr (RU1) {
    #pragma unroll 1
    for (int c = warp; c < nchk; c += nwarp) {
      const int p = c * 32 + lane;
      const int e = (p < P) ? s_e[p] : 255;
      const u32 peers = __match_any_sync(0xffffffffu, e);
      const int rk = __popc(peers & ((1u << lane) - 1u));
      if (p < P) s_rk[p] = (uint8_t)rk;
      if (e != 255 && rk == 0) tab[c * E + e] = (short)__popc(peers);
    }
    } else {
    for (int c = warp; c < nchk; c += nwarp) {
      const int p = c * 32 + lane;
      const int e = (p < P) ? s_e[p] : 255;
      const u32 peers = __match_any_sync(0xffffffffu, e);
      const int rk = __popc(peers & ((1u << lane) - 1u));
      if (p < P) s_rk[p] = (uint8_t)rk;
      if (e != 255 && rk == 0) tab[c * E + e] = (short)__popc(peers);
    }
    }
    __syncthreads();
    short* s_wsum = tab + nchk * E;
    const bool fsc = HOTM && (FSCC || (MT == 2 && NT == 2 && WR == 4 && WK == 1) || nchk <= 12);
    if (!fsc) {
      const int per = (nchk + nwarp - 1) / nwarp;
      const int c0 = warp * per, c1 = min(nchk, c0 + per);
      int run = 0;
      if (lane < E)
        for (int c = c0; c < c1; ++c) { const int t = tab[c * E + lane]; tab[c * E + lane] = (short)run; run += t; }
      if (lane < E) s_wsum[warp * E + lane] = (short)run;
    }
    if (!fsc) __syncthreads();
    if (!fsc) {
      const int per = (nchk + nwarp - 1) / nwarp;
      const int c0 = warp * per, c1 = min(nchk, c0 + per);
      int base = 0;
      if (lane < E) for (int w = 0; w < warp; ++w) base += s_wsum[w * E + lane];
      if (lane < E && base) for (int c = c0; c < c1; ++c) tab[c * E + lane] += (short)base;
    }
    if (warp == 0) {
      int run = 0;
      if (fsc) { if (lane < E) for (int c = 0; c < nchk; ++c) { const int t = tab[c * E + lane]; tab[c * E + lane] = (short)run; run += t; } }
      else if (lane < E) for (int w = 0; w < nwarp; ++w) run += s_wsum[w * E + lane];
      const int cnt = (lane < E) ? run : 0;
      int xs = cnt;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int yv = __shfl_up_sync(0xffffffffu, xs, o); if (lane >= o) xs += yv; }
      const int nch = (cnt + G::TT - 1) / G::TT;
      int u1 = nch * NT1, u2 = nch * NT2;
      int a1 = u1, a2 = u2;
      #pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const int b1 = __shfl_up_sync(0xffffffffu, a1, o), b2 = __shfl_up_sync(0xffffffffu, a2, o);
        if (lane >= o) { a1 += b1; a2 += b2; }
      }
      if (VO) s_ord2[lane] = lane;
      if (VO && (xk & (3 << 28))) {   // W2 order twin (fo), VERA only
        const u32 lt = (1u << lane) - 1u, all = __ballot_sync(0xffffffffu, lane < E);
        const int tot2 = __shfl_sync(0xffffffffu, a2, 31);
        const u32 grp = (xk & (1 << 28)) ? all : __ballot_sync(0xffffffffu, lane < E && a2 > tot2 - 2 * (int)gridDim.x);
        u32 gt_ = 0u, eq_ = 0xffffffffu;
        #pragma unroll
        for (int bb = 5; bb >= 0; --bb) {   // key = min(cnt, 63): an order heuristic only
          const int ck_ = min(cnt, 63);
          const u32 bm_ = __ballot_sync(0xffffffffu, (ck_ >> bb) & 1);
          if ((ck_ >> bb) & 1) eq_ &= bm_; else { gt_ |= eq_ & bm_; eq_ &= ~bm_; }
        }
        const int rk = ((grp >> lane) & 1u) ? __popc(all & ~grp) + __popc(gt_ & grp) + __popc(eq_ & grp & lt) : __popc(all & ~grp & lt);
        __syncwarp();
        if (lane < E) s_ord2[rk] = lane;
        __syncwarp();
        const int eo2 = s_ord2[lane];
        u2 = __shfl_sync(0xffffffffu, u2, eo2);
        a2 = u2;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int b2 = __shfl_up_sync(0xffffffffu, a2, o); if (lane >= o) a2 += b2; }
      }
      if constexpr (PREON && !FP) {
        const int fu = __shfl_sync(0xffffffffu, fu0, 0);
        const int tot1 = __shfl_sync(0xffffffffu, a1, 31);
        if (fu < tot1 && nchk <= 12 && !fpre) {
          if (ERL) asm volatile("griddepcontrol.wait;" ::: "memory");
          const int e = __popc(__ballot_sync(0xffffffffu, lane < E && a1 <= fu));
          const int st0 = __shfl_sync(0xffffffffu, a1 - u1, e), nce = __shfl_sync(0xffffffffu, nch, e);
          const int ce = __shfl_sync(0xffffffffu, cnt, e), oe = __shfl_sync(0xffffffffu, xs - cnt, e);
          const int rr = fu - st0, nt = rr / nce, ch = rr - nt * nce;
          const int ntok = min(G::TT, ce - ch * G::TT);
          if (lane == 0) {
            s_unit[0] = fu;
            int* q_ = s_ui; q_[0] = 1; q_[1] = e; q_[2] = nt; q_[3] = ch; q_[4] = ntok; q_[5] = oe + ch * G::TT; q_[6] = 0; q_[7] = 0; q_[8] = 0;
            const size_t mo = (size_t)e * NST * (N1 / 16) + (size_t)nt * G::NMT;
            const u64 pw = policy_evict_first();
            mbar_expect_tx(&full[0], G::W_BYTES + G::S_BYTES + ntok * KS * 2);
            bulk_g2s(smem, w13q + mo * (KS * 8), G::W_BYTES, &full[0], pw);
            bulk_g2s(smem + G::W_BYTES, w13s + mo * G::SMT, G::S_BYTES, &full[0], pw);
            s_pre[0] = 1;
          }
          if (true) {
            __syncwarp();
            const u64 px = policy_evict_last();
            int run = 0;
            for (int c = 0; c < nchk; ++c) {
              const int p = c * 32 + lane;
              const bool mt = p < P && s_e[p] == e;
              const u32 mb = __ballot_sync(0xffffffffu, mt);
              const int idx = run + __popc(mb & ((1u << lane) - 1u)) - ch * G::TT;
              if (mt && idx >= 0 && idx < ntok)
                bulk_g2s(smem + G::W_BYTES + G::S_BYTES + idx * G::XSTR, x + (size_t)(p >> 3) * H, KS * 2, &full[0], px);
              run += __popc(mb);
            }
          }
        }
      }
      if (lane < E) { s_cnt[lane] = cnt; s_off[lane] = xs - cnt; s_nch[lane] = nch; s_pu1[lane] = a1 - u1; s_pu2[lane] = a2 - u2; }
      if (lane == 31) { s_pu1[E] = a1; s_pu2[E] = a2; }
    }
    __syncthreads();
    if (warp < G::NW) {
      if constexpr (RU1) {
      #pragma unroll 1
      for (int p = tid; p < P; p += G::NW * 32) {
        const int e = s_e[p];
        short pos = -1;
        if (e != 255) {
          pos = (short)(s_off[e] + tab[(p >> 5) * E + e] + s_rk[p]);
          s_tok[pos] = (short)(p >> 3);
        }
        s_pos[p] = pos;
      }
      } else {
      for (int p = tid; p < P; p += G::NW * 32) {
        const int e = s_e[p];
        short pos = -1;
        if (e != 255) {
          pos = (short)(s_off[e] + tab[(p >> 5) * E + e] + s_rk[p]);
          s_tok[pos] = (short)(p >> 3);
        }
        s_pos[p] = pos;
      }
      }
      asm volatile("bar.arrive 2, %0;" :: "r"(nthr) : "memory");
    }
  }
  if (ERL) asm volatile("griddepcontrol.wait;" ::: "memory");
  const int U1 = s_pu1[E], U2F = s_pu2[E];
  int* const ctr = ctr_ + s_gsel * SETSZ;
  if (blockIdx.x == 0) for (int i_ = tid; i_ < SETSZ; i_ += nthr) ctr_[(s_gsel ^ 1) * SETSZ + i_] = 0;
  const int QB = QS ? ((xk >> 24) & 3) : 0;
  const int XQ = QS ? min(U2F, (xk >> 12) & 0xFFF) : 0;
  const int XK = KSQ ? (QS ? min(U2F - XQ, xk & 0xFFF) : min(U2F, VO ? (xk & 0xFFFFFF) : xk)) : 0;
  const int U2 = U2F + XK + ((1 << QB) - 1) * XQ, UT = U1 + U2;
  auto decode = [&](int u) -> Unit {
    Unit r;
    r.mode = (u < U1) ? 1 : 2;
    int v = (u < U1) ? u : u - U1;
    r.kp = 0; r.sj = 0;
    if (KSQ && r.mode == 2 && v >= U2F - XK) {
      const int h = v - (U2F - XK);
      const int j = h < XK ? h : h - XK; v = (U2F - XK) + j; r.kp = 1 + (h >= XK); r.sj = j;
    }
    const int* pu = (u < U1) ? s_pu1 : s_pu2;
    int lo_ = 0, hi_ = E - 1;
    while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (pu[mid] <= v) lo_ = mid; else hi_ = mid - 1; }
    r.e = (VO && u >= U1) ? s_ord2[lo_] : lo_;
    const int rr = v - pu[lo_];
    const int nch = s_nch[r.e];
    r.nt = rr / nch; r.ch = rr - r.nt * nch;
    r.half = 0;
    r.ntok = min(G::TT, s_cnt[r.e] - r.ch * G::TT);
    r.pbase = s_off[r.e] + r.ch * G::TT;
    return r;
  };
  if (warp == G::NW) {
    // ---------------- producer (s42 psp) ----------------
    // Claims increase per block (static first claim blockIdx.x, then atomics + grid), so a block sees all its W13 units
    // (u < U1) before its W2 units: two plain loops. A pre-issued first unit (W13) starts its stage loop at npre.
    const u64 pol_w = policy_evict_first();
    const u64 pol_x = policy_evict_last();
    int u = PRE ? s_pre[1] : __shfl_sync(0xffffffffu, first_u, 0);
    const int npre = PRE ? s_pre[0] : 0;
    int it = npre, s0 = npre;
    bool pos_ready = false;
    // a pre-issued first unit: its next stage goes to ring slot 1, which holds the routing scratch (s_e / s_rk / tab, DEC)
    // until the positions are done -> bar.sync 2 first (the generic loop took it in the pre-issued stage's iteration)
    if (npre > 0) { __syncwarp(); asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory"); pos_ready = true; }
    if constexpr (FP) {
      if (npre > 0) {   // s42 mdw: stage 0's activation rows (fpp pre-issued its weights only)
        int lo_ = 0, hi_ = E - 1;
        while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (s_pu1[mid] <= u) lo_ = mid; else hi_ = mid - 1; }
        const int rr = u - s_pu1[lo_], nch = s_nch[lo_];
        const int ch = rr - (rr / nch) * nch;
        const int ntok = min(G::TT, s_cnt[lo_] - ch * G::TT), pbase = s_off[lo_] + ch * G::TT;
        #pragma unroll
        for (int i = 0; i < (G::TT + 31) / 32; ++i) {
          const int ti = lane + 32 * i;
          if (ti < ntok) bulk_g2s(smem + G::W_BYTES + G::S_BYTES + ti * G::XSTR, x + (size_t)s_tok[pbase + ti] * H, KS * 2, &full[0], pol_x);
        }
      }
    }
    for (; u < U1; s0 = 0) {
      // ---- W13 unit ----
      Unit un;
      {
        int lo_ = 0, hi_ = E - 1;
        while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (s_pu1[mid] <= u) lo_ = mid; else hi_ = mid - 1; }
        un.mode = 1; un.e = lo_; un.kp = 0; un.sj = 0; un.half = 0;
        const int rr = u - s_pu1[lo_], nch = s_nch[lo_];
        un.nt = rr / nch; un.ch = rr - un.nt * nch;
        un.ntok = min(G::TT, s_cnt[lo_] - un.ch * G::TT);
        un.pbase = s_off[lo_] + un.ch * G::TT;
      }
      const int e = un.e;
      constexpr int nmt_all = N1 / 16;
      const uint8_t* wbase = w13q + ((size_t)e * NST * nmt_all + (size_t)un.nt * G::NMT) * (KS * 8);
      const uint8_t* sbase = w13s + ((size_t)e * NST * nmt_all + (size_t)un.nt * G::NMT) * G::SMT;
      const __nv_bfloat16* xrow[(G::TT + 31) / 32];
      const u32 bytes = G::W_BYTES + G::S_BYTES + un.ntok * (KS * 2);
      for (int s = s0; s < NST; ++s, ++it) {
        const int slot = it % ST;
        mbar_wait(&empty[slot], ((it / ST) - 1) & 1);      // it < ST: parity 1 of a fresh mbarrier passes at once
        uint8_t* st = smem + slot * G::STAGE;
        if (lane == 0) {
          if (s == 0) s_unit[slot] = u;
          if (s == 0) { int* q_ = s_ui + (slot) * 9; q_[0] = 1; q_[1] = e; q_[2] = un.nt; q_[3] = un.ch; q_[4] = un.ntok; q_[5] = un.pbase; q_[6] = 0; q_[7] = 0; q_[8] = 0; }
          mbar_expect_tx(&full[slot], bytes);
          bulk_g2s(st, wbase + (size_t)s * nmt_all * (KS * 8), G::W_BYTES, &full[slot], pol_w);
          bulk_g2s(st + G::W_BYTES, sbase + (size_t)s * nmt_all * G::SMT, G::S_BYTES, &full[slot], pol_w);
        }
        if (!pos_ready) { __syncwarp(); asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory"); pos_ready = true; }
        if constexpr (NT == 1) {
          if (lane == 0)     // DEC / MID (<= 8 rows): lane 0 issues the activation rows
            for (int ti = 0; ti < un.ntok; ++ti)
              bulk_g2s(st + G::W_BYTES + G::S_BYTES + ti * G::XSTR, x + (size_t)s_tok[un.pbase + ti] * H + (size_t)s * KS, KS * 2, &full[slot], pol_x);
        } else {
          if (s == s0) {
            #pragma unroll
            for (int i = 0; i < (G::TT + 31) / 32; ++i) {
              const int ti = lane + 32 * i;
              const int row = (ti < un.ntok) ? s_tok[un.pbase + ti] : 0;
              xrow[i] = x + (size_t)row * H;
            }
          }
          __syncwarp();
          #pragma unroll
          for (int i = 0; i < (G::TT + 31) / 32; ++i) {
            const int ti = lane + 32 * i;
            if (ti < un.ntok)
              bulk_g2s(st + G::W_BYTES + G::S_BYTES + ti * G::XSTR, xrow[i] + (size_t)s * KS, KS * 2, &full[slot], pol_x);
          }
        }
        __syncwarp();   // keep the producer warp's lanes in the same stage (lanes running ahead hung the ring)
        if (s == NST - 1) {
          int nu = 0;
          if (lane == 0) nu = atomicAdd(ctr_ + 2 * SETSZ + 4, 1) + (SCL ? (int)gridDim.x : 0);
          u = __shfl_sync(0xffffffffu, nu, 0);
        }
      }
    }
    if (!pos_ready) { __syncwarp(); asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory"); pos_ready = true; }
    while (u < UT) {
      // ---- W2 unit; the last XK W2 units appear twice (K halves kp = 1, then kp = 2) ----
      Unit un;
      {
        int v = u - U1;
        un.mode = 2; un.kp = 0; un.sj = 0; un.half = 0;
        if constexpr (QS) {
          const int sA = U2F - XQ - XK;
          if (v >= sA) {
            int h = v - sA;
            if (h < 2 * XK) { const int pc = h >= XK; h -= pc * XK; v = sA + h; un.kp = 1 + pc; un.sj = h; un.half = 1; }
            else { h -= 2 * XK; int pc = 1; while (h >= XQ) { h -= XQ; ++pc; } v = sA + XK + h; un.kp = pc; un.sj = XK + h; un.half = QB; }
          }
        } else if (KSQ && v >= U2F - XK) {
          const int h = v - (U2F - XK);
          const int j = h < XK ? h : h - XK; v = (U2F - XK) + j; un.kp = 1 + (h >= XK); un.sj = j;
        }
        int lo_ = 0, hi_ = E - 1;
        while (lo_ < hi_) { const int mid = (lo_ + hi_ + 1) >> 1; if (s_pu2[mid] <= v) lo_ = mid; else hi_ = mid - 1; }
        un.e = VO ? s_ord2[lo_] : lo_;
        const int rr = v - s_pu2[lo_], nch = s_nch[un.e];
        un.nt = rr / nch; un.ch = rr - un.nt * nch;
        un.ntok = min(G::TT, s_cnt[un.e] - un.ch * G::TT);
        un.pbase = s_off[un.e] + un.ch * G::TT;
      }
      const int e = un.e;
      constexpr int nmt_all = H / 16;
      const uint8_t* wbase = w2q + ((size_t)e * NST * nmt_all + (size_t)un.nt * G::NMT) * (KS * 8);
      const uint8_t* sbase = w2s + ((size_t)e * NST * nmt_all + (size_t)un.nt * G::NMT) * G::SMT;
      const int nst_u = (KSQ && un.kp) ? (QS ? (NST >> un.half) : NST / 2) : NST;
      const int k0 = (KSQ && un.kp) ? (un.kp - 1) * (QS ? (NST >> un.half) : NST / 2) : 0;
      const u32 bytes = G::W_BYTES + G::S_BYTES + un.ntok * G::XSTR;
      for (int s = 0; s < nst_u; ++s, ++it) {
        const int slot = it % ST;
        mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
        uint8_t* st = smem + slot * G::STAGE;
        if (lane == 0) {
          if (s == 0) s_unit[slot] = u;
          if (s == 0) { int* q_ = s_ui + (slot) * 9; q_[0] = 2; q_[1] = e; q_[2] = un.nt; q_[3] = un.ch; q_[4] = un.ntok; q_[5] = un.pbase; q_[6] = un.half; q_[7] = un.kp; q_[8] = un.sj; }
          mbar_expect_tx(&full[slot], bytes);
          const int kc = k0 + s;
          bulk_g2s(st, wbase + (size_t)kc * nmt_all * (KS * 8), G::W_BYTES, &full[slot], pol_w);
          bulk_g2s(st + G::W_BYTES, sbase + (size_t)kc * nmt_all * G::SMT, G::S_BYTES, &full[slot], pol_w);
          if (!((s_ready[e] >> kc) & 1)) {
            const int need = s_nch[e] * (NT1 / NST) * WR;      // W13 units per (token chunk, k chunk) x row groups
            while (ld_acquire(&ctr[96 + e * NST + kc]) < need) __nanosleep(32);
            fence_proxy_async();
            s_ready[e] |= 1 << kc;
          }
          // inter packed [kc][P][520] bf16: ntok consecutive padded rows
          bulk_g2s(st + G::W_BYTES + G::S_BYTES, inter + ((size_t)kc * P + un.pbase) * (G::XSTR / 2), un.ntok * G::XSTR, &full[slot], pol_x);
        }
        if (WPA && s == 0 && nst_u > 1) {
          // after stage 0's copies, one round trip for the remaining W13 completion counters (lane = k chunk)
          __syncwarp();
          const int rdy0 = s_ready[e];
          bool okk = false;
          if (lane > k0 && lane < k0 + nst_u && !((rdy0 >> lane) & 1)) okk = ld_acquire(&ctr[96 + e * NST + lane]) >= s_nch[e] * (NT1 / NST) * WR;
          const u32 bm = __ballot_sync(0xffffffffu, okk);
          if (lane == 0 && bm) { fence_proxy_async(); s_ready[e] |= (int)bm; }
        }
        __syncwarp();   // keep the producer warp's lanes in the same stage (lanes running ahead hung the ring)
        if (s == nst_u - 1) {
          int nu = 0;
          if (lane == 0) nu = atomicAdd(ctr_ + 2 * SETSZ + 4, 1) + (SCL ? (int)gridDim.x : 0);
          u = __shfl_sync(0xffffffffu, nu, 0);
        }
      }
    }
    if (lane == 0 && u == UT + (int)gridDim.x - 1) ctr_[2 * SETSZ + 4] = 0;
    if (!pos_ready) { __syncwarp(); asm volatile("bar.sync 2, %0;" :: "r"(nthr) : "memory"); }
    {
      const int slot = it % ST;
      mbar_wait(&empty[slot], ((it / ST) - 1) & 1);
      if (lane == 0) { s_unit[slot] = -1; mbar_arrive(&full[slot]); }
      __syncwarp();
    }
    if constexpr (MT == 2 && NT == 2 && WR == 4 && WK == 1 && H2 == 3) {   // s27 upf: ubx's first unpooler chunks -> L2
      if (M >= 9 && M <= 32) {
        const int* cx = ctr_ + 2 * SETSZ + 24;
        const unsigned long long pa = ((unsigned long long)(u32)__ldg(cx + 1) << 32) | (u32)__ldg(cx);
        const int npf = __ldg(cx + 2);
        if (pa && npf > 0) {
          const uint8_t* up = reinterpret_cast<const uint8_t*>(pa);
          const int b = blockIdx.x, gd = gridDim.x;
          const int p0 = (b * 2048) / gd, p1 = ((b + 1) * 2048) / gd;
          for (int pp = p0 + lane; pp < p1; pp += 32)
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(up + ((size_t)(pp >> 2) * 64 + (pp & 3) * 16) * 1536), "r"((u32)(npf * 1536)) : "memory");
        }
      }
    }
  } else if (warp < G::NW) {
    const int wr = warp / WK, wk = warp % WK;
    int it = 0, k = 0;
    for (;; ++k) {
      const int slot0 = it % ST;
      mbar_wait(&full[slot0], (it / ST) & 1);
      const int u = s_unit[slot0];
      const int b = k % G::SB;
      if (u < 0) {
        mbar_wait(&efull[2 + b], ((k / G::SB) - 1) & 1);
        if (warp == 0 && lane == 0) s_unit[ST + b] = -1;
        __syncwarp();
        if (lane == 0) mbar_arrive(&efull[b]);
        break;
      }
      const Unit un = [&]() { Unit r_; const int* q_ = s_ui + (slot0) * 9; r_.mode = q_[0]; r_.e = q_[1]; r_.nt = q_[2]; r_.ch = q_[3]; r_.ntok = q_[4]; r_.pbase = q_[5]; r_.half = q_[6]; r_.kp = q_[7]; r_.sj = q_[8]; return r_; }();
      float acc[G::ACC];
      #pragma unroll
      for (int i = 0; i < G::ACC; ++i) acc[i] = 0.f;
      float (&a3)[MT][NT][4] = *reinterpret_cast<float (*)[MT][NT][4]>(acc);
      const int ntu = (un.ntok + 7) >> 3;
      const int nstg = (KSQ && un.kp) ? (QS ? (NST >> un.half) : NST / 2) : NST;
      {
        if (NT >= 4 && ntu == 3) dense_unit<G, (NT >= 4 ? 3 : 1), G::STAGE>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2, c0);
        else if (NT >= 3 && ntu > 2) dense_unit<G, NT, G::STAGE>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2, c0);
        else if (NT >= 2 && ntu > 1) dense_unit<G, (NT >= 2 ? 2 : 1), G::STAGE>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2, c0);
        else dense_unit<G, 1, G::STAGE>(a3, smem, full, empty, it, nstg, lane, wr, wk, mul2, c0);
      }
      if (G::BF && KSQ && KNF_(un)) {   // s57 KF: fp32 partial of half 1 (s56 QSPL: of a non-final piece), stored by the consumer
        const float gsc = s_g2[un.e];
        float* mine = kscr + (KSL_(un) * WR + warp) * (G::ACC * 32) + lane;
        if (SNK) {
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) st_rlx_f32(mine + i * 32, acc[i] * gsc);
        } else {
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) __stcg(mine + i * 32, acc[i] * gsc);   // kflag released by the epilogue warp
        }
      }
      if (S27_VKC && KSQ && un.kp == 2) {
        static_assert(!S27_VKC || (G::BF && WK == 1), "vkc");
        if (lane == 0) { while (ld_acquire(&kflag[un.sj * WR + warp]) == 0) __nanosleep(20); }
        __syncwarp();
        const float* oth = kscr + ((size_t)un.sj * WR + warp) * (G::ACC * 32) + lane;
        float pk[G::ACC];
        #pragma unroll
        for (int i = 0; i < G::ACC; ++i) pk[i] = __ldcg(oth + i * 32);
        if (lane == 0) kflag[un.sj * WR + warp] = 0;
        const float gsc = s_g2[un.e];
        mbar_wait(&efull[2 + b], ((k / G::SB) - 1) & 1);
        if constexpr (VO||(MT == 4 && NT == 1 && WR == 1 && WK == 4)) {
        uint4* dstq = (uint4*)red + (warp * (G::ACC / 8)) * 32 + lane;
        #pragma unroll
        for (int i = 0; i < G::ACC / 8; ++i) {
          u32 pv[4];
          #pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int a_ = 8 * i + 2 * j;
            const __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[a_] * gsc + pk[a_], acc[a_ + 1] * gsc + pk[a_ + 1]);   // s57 KF: FP32 sum, one rounding
            pv[j] = *(const u32*)&h2;
          }
          dstq[i * 32] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
        }
        } else {
        __nv_bfloat16* dstb = (__nv_bfloat16*)red + (warp * G::ACC) * 32 + lane;
        #pragma unroll
        for (int i = 0; i < G::ACC; ++i) dstb[i * 32] = __float2bfloat16_rn(acc[i] * gsc + pk[i]);   // s57 KF
        }
      } else {
      mbar_wait(&efull[2 + b], ((k / G::SB) - 1) & 1);
      if constexpr (VO||(MT == 4 && NT == 1 && WR == 1 && WK == 4)) {
      if (G::BF && KSQ && un.kp == 1) {
      } else if (G::BF) {
        const float gsc = (un.mode == 1) ? s_g1[un.e] : s_g2[un.e];
        uint4* dstq = (uint4*)red + (warp * (G::ACC / 8)) * 32 + lane;
        #pragma unroll
        for (int i = 0; i < G::ACC / 8; ++i) {
          u32 pv[4];
          #pragma unroll
          for (int j = 0; j < 4; ++j) { const __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[8 * i + 2 * j] * gsc, acc[8 * i + 2 * j + 1] * gsc); pv[j] = *(const u32*)&h2; }
          dstq[i * 32] = make_uint4(pv[0], pv[1], pv[2], pv[3]);
        }
      } else {
        float4* dst4 = (float4*)(red + ((b * G::NW + warp) * G::ACC) * 32) + lane;
        #pragma unroll
        for (int i = 0; i < G::ACC / 4; ++i) dst4[i * 32] = make_float4(acc[4 * i], acc[4 * i + 1], acc[4 * i + 2], acc[4 * i + 3]);
      }
      } else {
      if (G::BF && KSQ && un.kp) {         // s57 KF: half 1 stored above; half 2 -> fp32 CTA-private staging
        if (KFN_(un)) {
          const float gsc = s_g2[un.e];
          float* pv = kscr + KPRIVD + ((size_t)blockIdx.x * WR + warp) * (G::ACC * 32) + lane;
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) pv[i * 32] = acc[i] * gsc;
        }
      } else if (G::BF) {
        const float gsc = (un.mode == 1) ? s_g1[un.e] : s_g2[un.e];
        __nv_bfloat16* dstb = (__nv_bfloat16*)red + (warp * G::ACC) * 32 + lane;
        #pragma unroll
        for (int i = 0; i < G::ACC; ++i) dstb[i * 32] = __float2bfloat16_rn(acc[i] * gsc);
      } else {
        float* dst = red + ((b * G::NW + warp) * G::ACC) * 32 + lane;
        #pragma unroll
        for (int i = 0; i < G::ACC; ++i) dst[i * 32] = acc[i];
      }
      }
      }
      if (warp == 0 && lane == 0) { s_unit[ST + b] = u; { int* q_ = s_ui + (ST + b) * 9; q_[0] = un.mode; q_[1] = un.e; q_[2] = un.nt; q_[3] = un.ch; q_[4] = un.ntok; q_[5] = un.pbase; q_[6] = un.half; q_[7] = un.kp; q_[8] = un.sj; } }
      __syncwarp();
      if (lane == 0) mbar_arrive(&efull[b]);
    }
  } else {
    const int ew = warp - G::NW - 1;
    asm volatile("bar.arrive 2, %0;" :: "r"(nthr) : "memory");
    const int g = lane >> 2, t4 = lane & 3;
    if (ew == 0 && lane == 0) { if (atomicAdd(ctr_ + 2 * SETSZ + 8, 1) == (int)gridDim.x - 1) { ctr_[2 * SETSZ + 8] = 0; atomicAdd(ctr_ + 2 * SETSZ, 1); } }
    for (int k = 0;; ++k) {
      const int b = k % G::SB;
      mbar_wait(&efull[b], (k / G::SB) & 1);
      const int u = s_unit[ST + b];
      if (u < 0) break;
      const Unit un = [&]() { Unit r_; const int* q_ = s_ui + (ST + b) * 9; r_.mode = q_[0]; r_.e = q_[1]; r_.nt = q_[2]; r_.ch = q_[3]; r_.ntok = q_[4]; r_.pbase = q_[5]; r_.half = q_[6]; r_.kp = q_[7]; r_.sj = q_[8]; return r_; }();
      const int mt_u = MT;
      int nfin = 0;
      float nwp[MT][2];
      if (CBP && un.mode == 2) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
          const int rb = (un.nt * (mt_u * WR) + ew * mt_u + min(m, mt_u - 1)) * 16 + g;
          nwp[m][0] = __ldg(nw + rb); nwp[m][1] = __ldg(nw + rb + 8);
        }
      }
      for (int wr = ew; wr < WR; wr += G::NE) {
        float acc[G::ACC];
        if (G::BF && KSQ && KNF_(un)) {              // s57 KF: the consumer stored half 1's fp32 partial;
          if (!SNK && lane == 0) red_release(&kflag[un.sj * WR + wr], 1);   // VERA: release it (cumulative over the
          continue;                                    // consumer's stores seen through the efull mbarrier)
        }
      if constexpr (VO||(MT == 4 && NT == 1 && WR == 1 && WK == 4)) {
        if (G::BF) {
          const uint4* srcq = (const uint4*)red + ((wr * WK) * (G::ACC / 8)) * 32 + lane;
          #pragma unroll
          for (int i = 0; i < G::ACC / 8; ++i) {
            const uint4 v = srcq[i * 32];
            const u32 pv[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int j = 0; j < 4; ++j) { acc[8 * i + 2 * j] = __uint_as_float(pv[j] << 16); acc[8 * i + 2 * j + 1] = __uint_as_float(pv[j] & 0xFFFF0000u); }
          }
        } else {
          const float4* src4 = (const float4*)(red + ((b * G::NW + wr * WK) * G::ACC) * 32) + lane;
          #pragma unroll
          for (int i = 0; i < G::ACC / 4; ++i) { const float4 v = src4[i * 32]; acc[4 * i] = v.x; acc[4 * i + 1] = v.y; acc[4 * i + 2] = v.z; acc[4 * i + 3] = v.w; }
          #pragma unroll
          for (int w = 1; w < WK; ++w) {
            #pragma unroll
            for (int i = 0; i < G::ACC / 4; ++i) { const float4 v = src4[(w * (G::ACC / 4) + i) * 32]; acc[4 * i] += v.x; acc[4 * i + 1] += v.y; acc[4 * i + 2] += v.z; acc[4 * i + 3] += v.w; }
          }
        }
      } else {
        if (G::BF && KSQ && KFN_(un) && !S27_VKC) {   // s57 KF: MID16 half 2, fp32 from the CTA-private staging
          const float* pv = kscr + KPRIVD + ((size_t)blockIdx.x * WR + wr) * (G::ACC * 32) + lane;
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) acc[i] = pv[i * 32];
        } else if (G::BF) {
          const __nv_bfloat16* srcb = (const __nv_bfloat16*)red + ((wr * WK) * G::ACC) * 32 + lane;
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) acc[i] = __bfloat162float(srcb[i * 32]);
        } else {
          const float* src = red + ((b * G::NW + wr * WK) * G::ACC) * 32 + lane;
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) acc[i] = src[i * 32];
          #pragma unroll
          for (int w = 1; w < WK; ++w) {
            #pragma unroll
            for (int i = 0; i < G::ACC; ++i) acc[i] += src[(w * G::ACC + i) * 32];
          }
        }
      }
        if (SNK && KSQ && un.kp == 1) {
          float* mine = kscr + ((size_t)un.sj * WR + wr) * (G::ACC * 32) + lane;
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) st_rlx_f32(mine + i * 32, acc[i]);
          continue;
        }
        if (SNK && KSQ && KFN_(un)) {
          for (int p_ = 0; p_ < (QS ? (1 << un.half) - 1 : 1); ++p_) {
          float* oth = kscr + ((QS ? (size_t)un.sj * 3 + p_ : (size_t)un.sj) * WR + wr) * (G::ACC * 32) + lane;
          float pv[G::ACC];
          for (;;) {
            bool ok = true;
            #pragma unroll
            for (int i = 0; i < G::ACC; ++i) { pv[i] = ld_rlx_f32(oth + i * 32); ok = ok && (__float_as_uint(pv[i]) != KSENT); }
            if (__all_sync(0xffffffffu, ok)) break;
            __nanosleep(20);
          }
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) { acc[i] += pv[i]; oth[i * 32] = __uint_as_float(KSENT); }
          }
        }
        if (!SNK && KSQ && KNF_(un)) {
          float* mine = kscr + (KSL_(un) * WR + wr) * (G::ACC * 32) + lane;
          #pragma unroll
          for (int i = 0; i < G::ACC; ++i) __stcg(mine + i * 32, acc[i]);
          __syncwarp();
          if (lane == 0) red_release(&kflag[un.sj * WR + wr], 1);
          continue;
        }
        if (S27_VKC && KSQ && un.kp == 2) {
        } else if (!SNK && KSQ && KFN_(un)) {
          const int npc_ = QS ? (1 << un.half) - 1 : 1;
          if (lane == 0) { while (ld_acquire(&kflag[un.sj * WR + wr]) < npc_) __nanosleep(20); }
          __syncwarp();
          for (int p_ = 0; p_ < npc_; ++p_) {
            const float* oth = kscr + ((QS ? (size_t)un.sj * 3 + p_ : (size_t)un.sj) * WR + wr) * (G::ACC * 32) + lane;
            #pragma unroll
            for (int i = 0; i < G::ACC; ++i) acc[i] += __ldcg(oth + i * 32);
          }
          if (lane == 0) kflag[un.sj * WR + wr] = 0;
        }
        ++nfin;
        float nwr[MT][2];
        if (CBP && un.mode == 2) {
          #pragma unroll
          for (int m = 0; m < MT; ++m) { nwr[m][0] = nwp[m][0]; nwr[m][1] = nwp[m][1]; }
        } else if (un.mode == 2) {
          #pragma unroll
          for (int m = 0; m < MT; ++m) {
            const int rb = (un.nt * (mt_u * WR) + wr * mt_u + min(m, mt_u - 1)) * 16 + g;
            nwr[m][0] = __ldg(nw + rb); nwr[m][1] = __ldg(nw + rb + 8);
          }
        }
        if (un.mode == 1) {
          const float gs = G::BF ? 1.f : s_g1[un.e];
          #pragma unroll
          for (int m = 0; m < MT; m += 2) {
            if constexpr (VO) {
            const u32 c16 = (u32)((un.nt * G::NMT + wr * MT + m) >> 1) * 16u;   // 16-aligned: one k chunk
            __nv_bfloat16* ib = inter + ((size_t)(c16 / KS) * P + un.pbase + 2 * t4) * (G::XSTR / 2) + (c16 % KS) + g;
            #pragma unroll
            for (int n = 0; n < NT; ++n)
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                const float hg = acc[(m * NT + n) * 4 + i] * gs, hu = acc[((m + 1) * NT + n) * 4 + i] * gs;
                const float v = silu_f(hg) * hu;
                if (ti < un.ntok) ib[(n * 8 + (i & 1)) * (G::XSTR / 2) + ((i >> 1) << 3)] = __float2bfloat16_rn(v);
              }
            } else {
            const int cblk = (un.nt * G::NMT + wr * MT + m) >> 1;
            #pragma unroll
            for (int n = 0; n < NT; ++n)
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                if (ti < un.ntok) {
                  const float hg = acc[(m * NT + n) * 4 + i] * gs, hu = acc[((m + 1) * NT + n) * 4 + i] * gs;
                  const float v = silu_f(hg) * hu;
                  const int chn = cblk * 16 + g + ((i >> 1) << 3);
                  inter[((size_t)(chn / KS) * P + un.pbase + ti) * (G::XSTR / 2) + (chn % KS)] = __float2bfloat16_rn(v);
                }
              }
            }
          }
          if (un.nt == 0 && wr == 0)
            for (int ti = lane; ti < un.ntok; ti += 32) ssq[un.pbase + ti] = 0.f;
        } else {
          const float gs = G::BF ? 1.f : s_g2[un.e];
          if constexpr (VO||(MT == 2 && NT == 2 && WR == 4 && WK == 1)) {
          float sq[2 * NT];                  // [n][token column 2t4 / 2t4+1]
          #pragma unroll
          for (int n = 0; n < NT; ++n) {
            float sq0 = 0.f, sq1 = 0.f;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
              if (m >= mt_u) break;
              const int rbase = (un.nt * (mt_u * WR) + wr * mt_u + m) * 16 + g;
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                const int row = rbase + ((i >> 1) << 3);
                const float v = acc[(m * NT + n) * 4 + i] * gs;
                const __nv_bfloat16 vb = __float2bfloat16_rn(v);
                if (ti < un.ntok) y[(size_t)(un.pbase + ti) * H + row] = vb;
                const float vn = __bfloat162float(vb) * nwr[m][i >> 1];
                if (i & 1) sq1 += vn * vn; else sq0 += vn * vn;
              }
            }
            sq[2 * n] = sq0; sq[2 * n + 1] = sq1;
          }
          {
            // reduce-scatter over g (lane bits 4, 3, 2): lane group g ends with value index (g >> (3 - log2 2NT))
            int cnt = 2 * NT, idx = 0;
            #pragma unroll
            for (int o = 16; o >= 4; o >>= 1) {
              const bool hi = (lane & o) != 0;
              if (cnt > 1) {
                const int hf = cnt >> 1;
                #pragma unroll
                for (int j = 0; j < hf; ++j) {
                  const float a_ = sq[j], b_ = sq[j + hf];
                  sq[j] = (hi ? b_ : a_) + __shfl_xor_sync(0xffffffffu, hi ? a_ : b_, o);
                }
                if (hi) idx += hf;
                cnt = hf;
              } else {
                sq[0] += __shfl_xor_sync(0xffffffffu, sq[0], o);
              }
            }
            constexpr int SH = (2 * NT >= 8) ? 0 : (2 * NT == 4) ? 1 : 2;     // lanes sharing one value: low SH bits of g
            const int ti = (idx >> 1) * 8 + 2 * t4 + (idx & 1);
            if ((g & ((1 << SH) - 1)) == 0 && ti < un.ntok) atomicAdd(&ssq[un.pbase + ti], sq[0]);
          }
          } else {
          #pragma unroll
          for (int n = 0; n < NT; ++n) {
            float sq0 = 0.f, sq1 = 0.f;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
              if (m >= mt_u) break;
              const int rbase = (un.nt * (mt_u * WR) + wr * mt_u + m) * 16 + g;
              #pragma unroll
              for (int i = 0; i < 4; ++i) {
                const int ti = n * 8 + 2 * t4 + (i & 1);
                const int row = rbase + ((i >> 1) << 3);
                const float v = acc[(m * NT + n) * 4 + i] * gs;
                const __nv_bfloat16 vb = __float2bfloat16_rn(v);
                if (ti < un.ntok) y[(size_t)(un.pbase + ti) * H + row] = vb;
                const float vn = __bfloat162float(vb) * nwr[m][i >> 1];
                if (i & 1) sq1 += vn * vn; else sq0 += vn * vn;
              }
            }
            #pragma unroll
            for (int o = 4; o < 32; o <<= 1) { sq0 += __shfl_xor_sync(0xffffffffu, sq0, o); sq1 += __shfl_xor_sync(0xffffffffu, sq1, o); }
            if (g == 0) {
              const int ti = n * 8 + 2 * t4;
              if (ti < un.ntok) atomicAdd(&ssq[un.pbase + ti], sq0);
              if (ti + 1 < un.ntok) atomicAdd(&ssq[un.pbase + ti + 1], sq1);
            }
          }
          }
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(&efull[2 + b]);
      if (lane == 0) {
        if (un.mode == 1) fence_proxy_async();      // inter is read by TMA (async proxy); y / ssq / kscr by ld.cg
        if (nfin) red_release(&ctr[un.mode == 1 ? 96 + un.e * NST + (un.nt * (G::TR / 2)) / KS : 40 + un.e], nfin);   // release: orders the warp's y / inter / ssq writes (after __syncwarp)
      }
    }
  }
  {
  int cx_r = 0;
  if constexpr (TSM) {
    __shared__ int s_cxr;
    __syncthreads();
    if (tid == 0) s_cxr = atomicAdd(&ctr[5], 1) - ((int)gridDim.x - min(64, (int)gridDim.x));
    __syncthreads();
    cx_r = s_cxr;
  }
  const int cx_k = min(64, (int)gridDim.x);
  const int c_str = TSM ? cx_k * nwarp : gridDim.x * nwarp, c_n = M * (H / 256);
  auto claim_ = [&]() -> int { int v_ = 0; if (lane == 0) v_ = atomicAdd(&ctr[4], 1); return __shfl_sync(0xffffffffu, v_, 0); };
  int nx_ = 0;
  for (int item = VO ? claim_() : TSM ? (cx_r < 0 ? c_n : warp * cx_k + cx_r) : warp * (int)gridDim.x + blockIdx.x; item < c_n; item = S27_VPC ? __shfl_sync(0xffffffffu, nx_, 0) : VO ? claim_() : item + c_str) {
    const int t = item / (H / 256), c = item % (H / 256);
    const int idx = c * 256 + lane * 8;
    int pos[8]; float twv[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) { pos[s] = s_pos[t * 8 + s]; twv[s] = __ldg(topw + t * 8 + s); }
    const float4 w0 = __ldg((const float4*)(nw + idx)), w1 = __ldg((const float4*)(nw + idx + 4));
    if (lane < 8) {
      const int p = s_pos[t * 8 + lane];
      if (p >= 0) {
        const int e = __ldg(ids + t * 8 + lane) - lo;
        const int need = s_nch[e] * NT2 * WR;
        while (ld_acquire(&ctr[40 + e]) < need) __nanosleep(32);
      }
    }
    __syncwarp();
    if (S27_VPC && lane == 0) nx_ = atomicAdd(&ctr[4], 1);
    uint4 yv[8]; float sq[8];
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (pos[s] >= 0) { yv[s] = __ldcg((const uint4*)(y + (size_t)pos[s] * H + idx)); sq[s] = __ldcg(&ssq[pos[s]]); }
    }
    float o[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) o[i] = 0.f;
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (pos[s] < 0) continue;
      const float cf = twv[s] * rsqrtf(sq[s] * (1.f / H) + eps);
      const __nv_bfloat16* yb = (const __nv_bfloat16*)&yv[s];
      #pragma unroll
      for (int i = 0; i < 8; ++i) o[i] += cf * __bfloat162float(yb[i]);
    }
    o[0] *= w0.x; o[1] *= w0.y; o[2] *= w0.z; o[3] *= w0.w; o[4] *= w1.x; o[5] *= w1.y; o[6] *= w1.z; o[7] *= w1.w;
    uint4 ov; __nv_bfloat16* ob = (__nv_bfloat16*)&ov;
    #pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(o[i]);
    *(uint4*)(out + (size_t)t * H + idx) = ov;
  }
  }
}
#include <cuda_runtime.h>
template <int MT, int NT, int WR, int WK, int ST, int BPS, int H2, int KSZ>
int v8_launch_t(int grid, int nthr, int smem, int pdl, cudaStream_t st, const uint8_t* w13q, const uint8_t* w13s,
                const uint8_t* w2q, const uint8_t* w2s, const float* gs13, const float* gs2, const float* nw,
                const __nv_bfloat16* x, const int* ids, const float* topw, __nv_bfloat16* inter, __nv_bfloat16* y,
                float* ssq, int* ctr, __nv_bfloat16* out, short* gtp, int M, int E, const int* lo_p, u32 mul2, float gmul, float eps, int xk, float* kscr, int* kflag, u32 c0) {
  auto kern = moe_fused_ep<MT, NT, WR, WK, ST, BPS, H2, KSZ>;
  static int attr_smem = -1;
  if (attr_smem < smem) {
    cudaFuncAttributes a; cudaFuncGetAttributes(&a, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - (int)a.sharedSizeBytes);
    attr_smem = smem;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(nthr); cfg.dynamicSmemBytes = smem; cfg.stream = st;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = muse_pdl(16);
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, kern, w13q, w13s, w2q, w2s, gs13, gs2, nw, x, ids, topw, inter, y, ssq, ctr, out, gtp,
                            M, E, lo_p, mul2, gmul, eps, xk, kscr, kflag, c0) == cudaSuccess ? 0 : 1;
}
template <int MT, int NT, int WR, int WK, int ST, int BPS, int H2, int KSZ>
void v8_attr_t(int* o) {
  cudaFuncAttributes a;
  cudaFuncGetAttributes(&a, moe_fused_ep<MT, NT, WR, WK, ST, BPS, H2, KSZ>);
  o[0] = a.numRegs; o[1] = (int)a.sharedSizeBytes;
}
#define V8L(i, MT, NT, WR, WK, ST, BPS, H2, KSZ) case i: return v8_launch_t<MT, NT, WR, WK, ST, BPS, H2, KSZ>(grid, nthr, smem, pdl, st, \
    (const uint8_t*)w13q, (const uint8_t*)w13s, (const uint8_t*)w2q, (const uint8_t*)w2s, (const float*)gs13, (const float*)gs2, \
    (const float*)nw, (const __nv_bfloat16*)x, (const int*)ids, (const float*)topw, (__nv_bfloat16*)inter, (__nv_bfloat16*)y, \
    (float*)ssq, (int*)ctr, (__nv_bfloat16*)out, (short*)gtp, M, E, (const int*)lo_p, mul2, gmul, eps, xk, (float*)kscr, (int*)kflag, (u32)c0);
#define V8A(i, MT, NT, WR, WK, ST, BPS, H2, KSZ) case i: v8_attr_t<MT, NT, WR, WK, ST, BPS, H2, KSZ>(o); return;
int v8_launch(int cfg, int grid, int nthr, int smem, int pdl, void* stream, const void* w13q, const void* w13s,
              const void* w2q, const void* w2s, const void* gs13, const void* gs2, const void* nw, const void* x,
              const void* ids, const void* topw, void* inter, void* y, void* ssq, void* ctr, void* out, void* gtp, int M, int E,
              const void* lo_p, unsigned int mul2, float gmul, float eps, int xk, void* kscr, void* kflag, unsigned int c0) {
  cudaStream_t st = (cudaStream_t)stream;
  switch (cfg) { V8_LAUNCH_CASES }
  return -1;
}
void v8_attr(int cfg, int* o) { switch (cfg) { V8_ATTR_CASES } }
int v8wg_launch(int grid, int nthr, int smem, int pdl, void* stream, const void* w13q, const void* w13s,
                const void* w2q, const void* w2s, const void* gs13, const void* gs2, const void* nw, const void* x,
                const void* ids, const void* topw, void* inter, void* y, void* ssq, void* ctr, void* out, void* gtp, int M, int E,
                const void* lo_p, unsigned int mul2, float gmul, float eps,
                const void* w13n, const void* w13ns, const void* w2n, const void* w2ns, void* xg, void* interh,
                int sw26, int xk, void* kscr, void* kflag) {
  auto kern = moe_verwg<2, 4, 8, 1, 2, 1, 4, 512>;
  static int attr_set = 0;
  if (!attr_set) {
    cudaFuncAttributes a; cudaFuncGetAttributes(&a, kern);
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 232448 - (int)a.sharedSizeBytes);
    attr_set = 1;
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid); cfg.blockDim = dim3(nthr); cfg.dynamicSmemBytes = smem; cfg.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = muse_pdl(16);
  cfg.attrs = at; cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w13q, (const uint8_t*)w13s, (const uint8_t*)w2q, (const uint8_t*)w2s,
                            (const float*)gs13, (const float*)gs2, (const float*)nw, (const __nv_bfloat16*)x, (const int*)ids,
                            (const float*)topw, (__nv_bfloat16*)inter, (__nv_bfloat16*)y, (float*)ssq, (int*)ctr,
                            (__nv_bfloat16*)out, (short*)gtp, M, E, (const int*)lo_p, (u32)mul2, gmul, eps,
                            (const uint8_t*)w13n, (const uint8_t*)w13ns, (const uint8_t*)w2n, (const uint8_t*)w2ns,
                            (uint8_t*)xg, (uint8_t*)interh, sw26, xk, (float*)kscr, (int*)kflag) == cudaSuccess ? 0 : 1;
}
void v8wg_attr(int* o) {
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, moe_verwg<2, 4, 8, 1, 2, 1, 4, 512>);
  o[0] = a.numRegs; o[1] = (int)a.sharedSizeBytes;
}
"""
# skc (decc_skc): FP32 split-K GEMM for T 65..256 on BF16 copies (qkv, [pooler | router hi | router lo] FP32 out, unpooler); see SKC_ROUTES.
_SKC_CPP = r"""
int64_t skc_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N, int64_t BN, int64_t NS, int64_t SG, int64_t ST, int64_t mode, torch::Tensor ws, torch::Tensor cnt);
int64_t skc_bdf(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N, int64_t BN, int64_t NS, int64_t ST, int64_t mode,
                torch::Tensor ws, torch::Tensor cnt, torch::Tensor stream, torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta,
                torch::Tensor pre_w, torch::Tensor new_stream, torch::Tensor racc, double post_eps, double pre_eps);
"""
_SKC_CU = r"""
#include <cuda_bf16.h>
#include <stdint.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
namespace skc_ns {
typedef unsigned long long u64;
typedef uint32_t u32;
__device__ __forceinline__ u32 smem_u32(const void* p) { return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(u64* bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(smem_u32(bar)), "r"(count)); }
__device__ __forceinline__ void mbar_expect_tx(u64* bar, u32 bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(smem_u32(bar)), "r"(bytes) : "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
__device__ __forceinline__ u32 pack_bf16(float a, float b) { __nv_bfloat162 v = __floats2bfloat162_rn(a, b); return *reinterpret_cast<u32*>(&v); }
template <int N> struct Wg;
template <> struct Wg<72> { static __device__ __forceinline__ void mma(float* d, u64 da, u64 db, int scale_d) { asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\nwgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, %36, %37, p, 1, 1, 0, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]) : "l"(da), "l"(db), "r"(scale_d)); } };
template <> struct Wg<128> { static __device__ __forceinline__ void mma(float* d, u64 da, u64 db, int scale_d) { asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\nwgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(da), "l"(db), "r"(scale_d)); } };
template <> struct Wg<144> { static __device__ __forceinline__ void mma(float* d, u64 da, u64 db, int scale_d) { asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %74, 0;\nwgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71}, %72, %73, p, 1, 1, 0, 0;\n}\n" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]) : "l"(da), "l"(db), "r"(scale_d)); } };
// skc: FP32 split-K GEMM out[M, N] = x[M, K] @ W[N, K]^T (bf16 in, FP32 accumulate) for M 65..256.
// CTA = producer warpgroup (W: 1-D bulk copy of a pre-swizzled BN x 64 block; x: 2-D TMA box) + 1 or 2 consumer warpgroups
// (wgmma m64nWNk16). Tile BM x BN with BM = 64 * MT (NS 0: one WG; NS 2: two WGs split the columns) or 128 * MT (NS 1:
// two WGs split the rows). SG == 2 (asymmetric split): split 1 runs K blocks [KO, KB), stores its whole FP32 partial
// (fragment order) to ws and does a release increment of cnt[2 * tile]; split 0 runs [0, KO), acquires the ticket,
// resets it, adds the partial, rounds once and stores the tile. The last M tile's x box is shifted to end at row M - 1
// (out-of-bounds TMA boxes are slow) and its rows below mt * BM are not stored.
// MODE bits: 131072 16-byte BF16 stores (SG 1), 262144 asymmetric split, 8388608 FP32 output,
// 33554432 griddepcontrol.launch_dependents after the mainloop. MT == 1, CL == 1 (lean producer / consumer).
struct BdfP {   // s73 bdf: fused final boundary (MODE bit 67108864)
    const float* stream; const float* post_w; const float* alpha; const float* beta; const float* pre_w;
    float* new_stream; float* racc; float post_eps, pre_eps;
};
template <int H>   // s73 bdf: transposing butterfly over 2H live values (offset H)
__device__ __forceinline__ void bdf_bfly(float* v, int lane) {
    const bool up = (lane & H) != 0;
#pragma unroll
    for (int i = 0; i < H; i++) {
        const float snd = up ? v[i] : v[i + H];
        const float kp = up ? v[i + H] : v[i];
        v[i] = kp + __shfl_xor_sync(0xffffffffu, snd, H);
    }
    if constexpr (H > 1) bdf_bfly<H / 2>(v, lane);
}
template <int BN, int MT, int NS, int CL, int SG, int MODE>
__global__ void __launch_bounds__(NS == 0 ? 256 : 384, 1)
skc(const uint8_t* __restrict__ wp, void* __restrict__ outv, int M, int N, int KB, int STF, int MTL,
    float* __restrict__ ws, int* __restrict__ cnt, const __grid_constant__ CUtensorMap tx, const __grid_constant__ BdfP bp) {
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(outv);
    float* __restrict__ outf = reinterpret_cast<float*>(outv);
    constexpr bool OF32 = (MODE & 8388608) != 0;
    constexpr bool TRIG = (MODE & 33554432) != 0;
    constexpr bool ASYM = (MODE & 262144) != 0;
    constexpr bool L2H = (MODE & 524288) != 0;   // W evict_first, x evict_last, plain FP32 stores
    constexpr bool BDF = (MODE & 67108864) != 0;   // s73 bdf
    static_assert(!BDF || (NS != 2 && SG == 1 && !ASYM && !OF32), "skc: bdf form");
    static_assert(CL == 1 && (SG == 1 || (SG == 2 && ASYM)), "skc: SG 1, or SG 2 asymmetric");
    static_assert(!OF32 || !(MODE & 131072), "skc: OF32 uses the 8-byte store path");
    const int ST = STF & 255, FR = (STF >> 8) & 255;
    constexpr int BM = (NS == 1 ? 128 : 64) * MT;
    constexpr int NC = NS == 0 ? 1 : 2;
    constexpr int NTH = 128 * NC;
    constexpr int WN = NS == 2 ? BN / 2 : BN;
    constexpr int WST = BN * 128, XST = BM * 128, SST = WST + XST;
    constexpr int NACC = WN / 2;
    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint8_t* smem = (smem_raw + ((1024u - ((unsigned)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u));
    u64* full = reinterpret_cast<u64*>(smem);
    u64* empty = full + 16;
    const u32 ring = smem_u32(smem) + 1024;
    const int clu = blockIdx.x;
    const int tile = clu / SG, sg = clu % SG;
    const int ks = sg;
    const u32 rank = 0;
    const int nt = tile / MTL;
    const int mt = tile % MTL;
    const int mb = (M >= BM && mt * BM + BM > M) ? M - BM : mt * BM;   // x row base of this tile
    const int mlo = mt * BM;                                           // first row this tile stores
    const int KO = (KB * FR) >> 8;
    const int kb0 = ASYM ? (sg ? KO : 0) : (KB * ks) / SG, kb1 = ASYM ? (sg ? KB : KO) : (KB * (ks + 1)) / SG, nk = kb1 - kb0;
    const int wg = __shfl_sync(0xffffffffu, threadIdx.x / 128, 0);
    const int warp = __shfl_sync(0xffffffffu, threadIdx.x / 32, 0);
    const int lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        asm volatile("prefetch.tensormap [%0];" :: "l"(&tx) : "memory");
        for (int s = 0; s < ST; s++) { mbar_init(&full[s], 1); mbar_init(&empty[s], NC); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        u64 pw = 0, px = 0;
        if constexpr (L2H) {
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
        }
        for (int i = 0; i < ST && i < nk; i++) {
            const u32 st = ring + i * SST;
            const int kb = kb0 + i;
            mbar_expect_tx(&full[i], SST);
            if constexpr (L2H) {
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                         :: "r"(st), "l"(wp + ((size_t)nt * KB + kb) * WST), "r"(WST), "r"(smem_u32(&full[i])), "l"(pw) : "memory");
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                         :: "r"(st + WST), "l"(&tx), "r"(kb * 64), "r"(mb), "r"(smem_u32(&full[i])), "l"(px) : "memory");
            } else {
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(st), "l"(wp + ((size_t)nt * KB + kb) * WST), "r"(WST), "r"(smem_u32(&full[i])) : "memory");
            asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                         :: "r"(st + WST), "l"(&tx), "r"(kb * 64), "r"(mb), "r"(smem_u32(&full[i])) : "memory");
            }
        }
    }
    __syncthreads();
    if (wg == 0) {
        asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
        if (warp == 0 && lane == 0) {
            const int i0 = min(ST, nk);
            u32 sb = smem_u32(smem); asm volatile("" : "+r"(sb));
            const u32 s0 = (u32)(i0 % ST);
            u32 fb = sb + 8 * s0, st = sb + 1024 + s0 * SST, ph = (i0 == ST) ? 1u : 0u;
            const uint8_t* src = wp + ((size_t)nt * KB + kb0 + i0) * WST;
            int kx = (kb0 + i0) * 64;
            u64 pw = 0, px = 0;
            if constexpr (L2H) {
                asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
                asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
            }
            for (int i = i0; i < nk; i++) {
                if (i >= ST) asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}" :: "r"(fb + 128), "r"(ph ^ 1) : "memory");
                asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb), "n"(SST) : "memory");
                if constexpr (L2H) {
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                             :: "r"(st), "l"(src), "n"(WST), "r"(fb), "l"(pw) : "memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;"
                             :: "r"(st + WST), "l"(&tx), "r"(kx), "r"(mb), "r"(fb), "l"(px) : "memory");
                } else {
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(st), "l"(src), "n"(WST), "r"(fb) : "memory");
                asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                             :: "r"(st + WST), "l"(&tx), "r"(kx), "r"(mb), "r"(fb) : "memory");
                }
                src += WST; kx += 64; fb += 8; st += SST;
                if (fb == sb + 8 * ST) { fb = sb; st = sb + 1024; ph ^= 1; }
            }
        }
        if constexpr (BDF) {   // s73 bdf: warp 1 stages post_w / alpha / beta / pre_w (BN each) and the barrier generation
            if (warp == 1) {
                float* sbdf = reinterpret_cast<float*>(smem + 1024 + ST * SST);
                for (int i = lane; i < 4 * BN; i += 32) {
                    const int arr = i / BN, cc = nt * BN + i % BN;
                    const float* s_ = arr == 0 ? bp.post_w : arr == 1 ? bp.alpha : arr == 2 ? bp.beta : bp.pre_w;
                    sbdf[i] = __ldg(s_ + cc);
                }
                if (lane == 0) {
                    int cv;
                    asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(cv) : "l"(cnt + 1000) : "memory");
                    reinterpret_cast<int*>(sbdf)[4 * BN] = cv;
                }
                __syncwarp();
                asm volatile("bar.arrive 2, %0;" :: "n"(NTH + 32) : "memory");
            }
            if ((warp == 2 || warp == 3) && (STF & 4096)) {   // s73 bdf: pull this CTA's stream tile into L2 during the mainloop
                const int pl = (warp - 2) * 32 + lane;
                u32 acc_ = 0;
                for (int i0 = pl; i0 < BM * 32; i0 += 64 * 8) {
                    u32 r_[8][4];
#pragma unroll
                    for (int u = 0; u < 8; u++) {
                        const int i = min(i0 + u * 64, BM * 32 - 1);
                        const int gr = min(mb + (i >> 5), M - 1);
                        asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r_[u][0]), "=r"(r_[u][1]), "=r"(r_[u][2]), "=r"(r_[u][3])
                                     : "l"(bp.stream + (size_t)gr * N + nt * BN + (i & 31) * 4));
                    }
#pragma unroll
                    for (int u = 0; u < 8; u++) acc_ ^= r_[u][0];
                }
                if (acc_ == 0x9e3779b9u && STF < 0) reinterpret_cast<volatile u32*>(smem)[255] = acc_;
            }
        }
        __syncwarp();
    } else {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
        const int cw = wg - 1;
        const int wl = warp & 3;
        float acc[MT][NACC];
        static_assert(MT == 1, "lean consumer: MT 1");
        {
            u32 sb = smem_u32(smem); asm volatile("" : "+r"(sb));
            const u32 dlo0 = ((sb + 1024) >> 4) | (1u << 16);
            constexpr u32 DHI = (u32)((1024 >> 4) | (1 << 30));
            const u32 xoff = (u32)((WST + (NS == 1 ? cw : 0) * 64 * 128) >> 4);
            const u32 woff = (u32)(((NS == 2 ? cw * WN : 0) * 128) >> 4);
            u32 dlo = dlo0, fb = sb, eb = sb + 128 - 8, ph = 0;
            for (int i = 0; i < nk; i++) {
                asm volatile("{\n .reg .pred p;\n WAIT_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT_%=;\n}" :: "r"(fb), "r"(ph) : "memory");
                wg_fence();
#pragma unroll
                for (int kk = 0; kk < 4; kk++) {
                    const u64 da = ((u64)DHI << 32) | (u64)(dlo + xoff + kk * 2), db = ((u64)DHI << 32) | (u64)(dlo + woff + kk * 2);
                    Wg<WN>::mma(acc[0], da, db, (i == 0 && kk == 0) ? 0 : 1);
                }
                wg_commit();
                wg_wait<1>();
                if (i > 0 && threadIdx.x % 128 == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(eb) : "memory");
                eb = fb + 128;
                fb += 8; dlo += SST >> 4;
                if (fb == sb + 8 * ST) { fb = sb; dlo = dlo0; ph ^= 1; }
            }
        }
        wg_wait<0>();
        if constexpr (TRIG) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
        constexpr int J = WN / 8, JO = J;
        const int tid = threadIdx.x - 128;
        float4 own[MT][JO];
#pragma unroll
        for (int t = 0; t < MT; t++)
#pragma unroll
            for (int jl = 0; jl < JO; jl++) own[t][jl] = make_float4(acc[t][4 * jl], acc[t][4 * jl + 1], acc[t][4 * jl + 2], acc[t][4 * jl + 3]);
        if constexpr (ASYM) {   // split 1 pushes its whole partial (fragment order), split 0 waits, adds (q = 0, 1), stores all
            float4* wsf = reinterpret_cast<float4*>(ws);
            if (sg == 1) {
#pragma unroll
                for (int t = 0; t < MT; t++)
#pragma unroll
                    for (int jl = 0; jl < JO; jl++) __stcg(wsf + (((size_t)tile * MT + t) * JO + jl) * NTH + tid, own[t][jl]);
                asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");
                if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + tile * 2) : "memory");
            } else {
                if (tid == 0) {
                    int v;
                    while (true) { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(cnt + tile * 2) : "memory"); if (v == 1) break; }
                    cnt[tile * 2] = 0;
                }
                asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");
#pragma unroll
                for (int t = 0; t < MT; t++)
#pragma unroll
                    for (int jl = 0; jl < JO; jl++) {
                        const float4 x = __ldcg(wsf + (((size_t)tile * MT + t) * JO + jl) * NTH + tid);
                        float4 a = own[t][jl];
                        a.x += x.x; a.y += x.y; a.z += x.z; a.w += x.w;
                        own[t][jl] = a;
                    }
            }
        }
        if constexpr (BDF) {   // s73 bdf: fused final boundary, one grid barrier
            constexpr int XS = BN + 8;                 // fp32 row stride of the x tile in the (consumed) ring
            constexpr int NWC = NTH / 32;              // consumer warps
            constexpr int RPW = BM / NWC;              // rows per warp in the row-major phases
            static_assert(BN == 128 && BM % NWC == 0, "bdf: BN 128");
            const int g = lane >> 2, t4 = lane & 3;
            const int ctid = (int)threadIdx.x - 128, cwarp = ctid >> 5;
            float* xsm = reinterpret_cast<float*>(smem + 1024);
            const float* sbdf = reinterpret_cast<const float*>(smem + 1024 + ST * SST);
            const int cc = nt * BN + 4 * lane;
            float4 st4[RPW];
#pragma unroll
            for (int k = 0; k < RPW; k++) {
                const int rl = cwarp + k * NWC, gr = min(mb + rl, M - 1);
                st4[k] = __ldcs(reinterpret_cast<const float4*>(bp.stream + (size_t)gr * N + cc));
            }
            asm volatile("bar.sync 2, %0;" :: "n"(NTH + 32) : "memory");   // sbdf + generation staged, every consumer WG done with the ring
            // E1 (fragment layout): x = bf16(y) * post_w into the ring as a row-major fp32 tile
            {
                const int rl = (NS == 1 ? cw : 0) * 64 + wl * 16 + g;
#pragma unroll
                for (int jl = 0; jl < JO; jl++) {
                    const int cl = 8 * jl + 2 * t4;
                    const float pw0 = sbdf[cl], pw1 = sbdf[cl + 1];
                    const float4 v = own[0][jl];
                    *reinterpret_cast<float2*>(xsm + rl * XS + cl) = make_float2(__bfloat162float(__float2bfloat16_rn(v.x)) * pw0, __bfloat162float(__float2bfloat16_rn(v.y)) * pw1);
                    *reinterpret_cast<float2*>(xsm + (rl + 8) * XS + cl) = make_float2(__bfloat162float(__float2bfloat16_rn(v.z)) * pw0, __bfloat162float(__float2bfloat16_rn(v.w)) * pw1);
                }
            }
            const int cv = reinterpret_cast<const int*>(sbdf)[4 * BN];
            const unsigned GG = gridDim.x, gen = (unsigned)cv / GG;
            float* racc = bp.racc + (gen & 1u) * 1024;
            float* rzero = bp.racc + ((gen + 1u) & 1u) * 1024;
            const float4 a4 = *reinterpret_cast<const float4*>(sbdf + BN + 4 * lane);
            const float4 b4 = *reinterpret_cast<const float4*>(sbdf + 2 * BN + 4 * lane);
            // E2 (row-major, one warp per row): stream (coalesced), partials, one red.add per row
            asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");   // x tile complete
            static_assert(RPW % 8 == 0, "bdf: rows per warp");
#pragma unroll
            for (int h = 0; h < RPW / 8; h++) {   // 8 rows x 4 sums per pass: transposing butterfly, 31 shuffles, 1 red per lane
                float v[32];
#pragma unroll
                for (int kk = 0; kk < 8; kk++) {
                    const int k = h * 8 + kk, rl = cwarp + k * NWC;
                    const float4 x = *reinterpret_cast<const float4*>(xsm + rl * XS + 4 * lane), s = st4[k];
                    const float as0 = a4.x * s.x, as1 = a4.y * s.y, as2 = a4.z * s.z, as3 = a4.w * s.w;
                    const float bx0 = b4.x * x.x, bx1 = b4.y * x.y, bx2 = b4.z * x.z, bx3 = b4.w * x.w;
                    v[kk * 4 + 0] = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
                    v[kk * 4 + 1] = as0 * as0 + as1 * as1 + as2 * as2 + as3 * as3;
                    v[kk * 4 + 2] = as0 * bx0 + as1 * bx1 + as2 * bx2 + as3 * bx3;
                    v[kk * 4 + 3] = bx0 * bx0 + bx1 * bx1 + bx2 * bx2 + bx3 * bx3;
                }
                bdf_bfly<16>(v, lane);
                // lane now holds the full sum of value index (b16 16 + b8 8 + b4 4 + b2 2 + b1) = row kk * 4 + j
                const int idx = ((lane >> 4) & 1) * 16 + ((lane >> 3) & 1) * 8 + ((lane >> 2) & 1) * 4 + ((lane >> 1) & 1) * 2 + (lane & 1);
                const int k = h * 8 + (idx >> 2), gr = mb + cwarp + k * NWC;
                if (gr >= mlo && gr < M) atomicAdd(racc + gr * 4 + (idx & 3), v[0]);
            }
            asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");
            if (threadIdx.x == 128) {
                asm volatile("fence.acq_rel.gpu;" ::: "memory");
                asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(cnt + 1000) : "memory");
                const int target = (int)((gen + 1u) * GG);
                int vv;
                do { asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(vv) : "l"(cnt + 1000) : "memory"); } while (vv - target < 0);
            }
            asm volatile("bar.sync 1, %0;" :: "n"(NTH) : "memory");
            if (blockIdx.x == 0)   // the other generation's buffer, all 256 rows, for the next call (any T)
                for (int i = ctid; i < 256; i += NTH) reinterpret_cast<float4*>(rzero)[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            // E3 (row-major): r1 / r2 from the row sums, new_stream (FP32) and out (bf16), coalesced
            const float4 w4 = *reinterpret_cast<const float4*>(sbdf + 3 * BN + 4 * lane);
            const float invH = 1.f / (float)N;   // N = 8192: exact, = bdl's tot / H
            float r1v[RPW], r2v[RPW];
            {
                float4 qv[RPW];
#pragma unroll
                for (int k = 0; k < RPW; k++) qv[k] = __ldcg(reinterpret_cast<const float4*>(racc + min(mb + cwarp + k * NWC, M - 1) * 4));
#pragma unroll
                for (int k = 0; k < RPW; k++) {
                    const float4 q = qv[k];
                    r1v[k] = rsqrtf(q.x * invH + bp.post_eps);
                    r2v[k] = rsqrtf(fmaxf(q.y + 2.f * r1v[k] * q.z + r1v[k] * r1v[k] * q.w, 0.f) * invH + bp.pre_eps);
                }
            }
#pragma unroll
            for (int k = 0; k < RPW; k++) {
                const int rl = cwarp + k * NWC, gr = mb + rl;
                if (gr < mlo || gr >= M) continue;
                const float r1 = r1v[k], r2 = r2v[k];
                const float4 x = *reinterpret_cast<const float4*>(xsm + rl * XS + 4 * lane), s = st4[k];
                float4 n;
                n.x = a4.x * s.x + b4.x * (x.x * r1); n.y = a4.y * s.y + b4.y * (x.y * r1);
                n.z = a4.z * s.z + b4.z * (x.z * r1); n.w = a4.w * s.w + b4.w * (x.w * r1);
                *reinterpret_cast<float4*>(bp.new_stream + (size_t)gr * N + cc) = n;
                *reinterpret_cast<uint2*>(out + (size_t)gr * N + cc) = make_uint2(pack_bf16(n.x * r2 * w4.x, n.y * r2 * w4.y), pack_bf16(n.z * r2 * w4.z, n.w * r2 * w4.w));
            }
        } else
        if (!(ASYM && sg == 1)) {
            const int g = lane >> 2, t4 = lane & 3;
#pragma unroll
            for (int t = 0; t < MT; t++) {
                const int rb = NS == 1 ? cw * MT + t : t;
                const int co = NS == 2 ? cw * WN : 0;
                const int r0 = mb + rb * 64 + wl * 16 + g;
#pragma unroll
                if constexpr ((MODE & 131072) != 0) {   // 16-byte stores: 4-lane transpose over groups of 4 consecutive j
                    constexpr int SGS = ASYM ? 1 : SG;
                    static_assert(SGS == 1 ? (JO % 4 == 0) : (JO % SGS == 0 && (JO / SGS) % 4 == 0), "skc: 16B store needs 4 | owned j");
                    constexpr int JP = SGS > 1 ? JO / SGS : JO;
                    const int sgs = ASYM ? 0 : sg;
#pragma unroll
                    for (int jp0 = 0; jp0 < JP; jp0 += 4) {
                        u32 pa[4], pb[4];
#pragma unroll
                        for (int u = 0; u < 4; u++) {
                            float4 v = own[t][jp0 + u];
#pragma unroll
                            for (int q = 1; q < SGS; q++) if (q == sgs) v = own[t][q * JP + jp0 + u];
                            pa[u] = pack_bf16(v.x, v.y); pb[u] = pack_bf16(v.z, v.w);
                        }
                        u32 va[4], vb[4];
#pragma unroll
                        for (int i2 = 0; i2 < 4; i2++) {
                            const int r = (t4 + i2) & 3, s3 = (t4 - i2) & 3;
                            const u32 xa = __shfl_sync(0xffffffffu, r == 0 ? pa[0] : r == 1 ? pa[1] : r == 2 ? pa[2] : pa[3], (lane & ~3) | s3);
                            const u32 xb = __shfl_sync(0xffffffffu, r == 0 ? pb[0] : r == 1 ? pb[1] : r == 2 ? pb[2] : pb[3], (lane & ~3) | s3);
#pragma unroll
                            for (int q = 0; q < 4; q++) if (q == s3) { va[q] = xa; vb[q] = xb; }
                        }
                        const int jg = (int)rank * JO + sgs * JP + jp0 + t4;
                        const int c = nt * BN + co + 8 * jg;
                        if (r0 >= mlo && r0 < M) asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(out + (size_t)r0 * N + c), "r"(va[0]), "r"(va[1]), "r"(va[2]), "r"(va[3]) : "memory");
                        if (r0 + 8 >= mlo && r0 + 8 < M) asm volatile("st.global.v4.b32 [%0], {%1,%2,%3,%4};" :: "l"(out + (size_t)(r0 + 8) * N + c), "r"(vb[0]), "r"(vb[1]), "r"(vb[2]), "r"(vb[3]) : "memory");
                    }
                } else
                for (int jl = 0; jl < JO; jl++) {
                    const int c = nt * BN + co + 8 * jl + 2 * t4;
                    const float4 v = own[t][jl];
                    if constexpr (OF32) {
                    if constexpr (L2H) {
                    if (r0 >= mlo && r0 < M) *reinterpret_cast<float2*>(outf + (size_t)r0 * N + c) = make_float2(v.x, v.y);
                    if (r0 + 8 >= mlo && r0 + 8 < M) *reinterpret_cast<float2*>(outf + (size_t)(r0 + 8) * N + c) = make_float2(v.z, v.w);
                    } else {
                    if (r0 >= mlo && r0 < M) __stcs(reinterpret_cast<float2*>(outf + (size_t)r0 * N + c), make_float2(v.x, v.y));
                    if (r0 + 8 >= mlo && r0 + 8 < M) __stcs(reinterpret_cast<float2*>(outf + (size_t)(r0 + 8) * N + c), make_float2(v.z, v.w));
                    }
                    } else {
                    if (r0 >= mlo && r0 < M) *reinterpret_cast<u32*>(out + (size_t)r0 * N + c) = pack_bf16(v.x, v.y);
                    if (r0 + 8 >= mlo && r0 + 8 < M) *reinterpret_cast<u32*>(out + (size_t)(r0 + 8) * N + c) = pack_bf16(v.z, v.w);
                    }
                }
            }
        }
    }
}
static PFN_cuTensorMapEncodeTiled_v12000 g_encode = nullptr;   // host-side driver entry point (not device state)
static void make_map(CUtensorMap* tm, const void* ptr, uint64_t rows, uint64_t cols, uint32_t box_rows) {
    if (!g_encode) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&g_encode, cudaEnableDefault, &q);
        TORCH_CHECK(g_encode != nullptr, "skc: no cuTensorMapEncodeTiled");
    }
    cuuint64_t dims[2] = {cols, rows};
    cuuint64_t strides[1] = {cols * 2};
    cuuint32_t box[2] = {64, box_rows};
    cuuint32_t es[2] = {1, 1};
    CUresult r = g_encode(tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dims, strides, box, es,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "skc: tensor map encode failed ", (int)r);
}
template <int BN, int MT, int NS, int CL, int SG, int MODE>
static int launch(const torch::Tensor& w, const torch::Tensor& x, torch::Tensor& out, int N, int STF, torch::Tensor& ws, torch::Tensor& cnt,
                  const BdfP& bp = BdfP()) {
    constexpr int BM = (NS == 1 ? 128 : 64) * MT;
    const int ST = STF & 255;
    TORCH_CHECK(!(MODE & 262144) || (((STF >> 8) & 255) > 0), "skc: asym FR");
    const int M = x.size(0), K = x.size(1);
    TORCH_CHECK(N % BN == 0 && K % 64 == 0 && ST <= 16 && x.is_contiguous(), "skc: shape");
    TORCH_CHECK(out.scalar_type() == (((MODE & 8388608) != 0) ? at::kFloat : at::kBFloat16), "skc: out dtype");
    const int KB = K / 64;
    const int MTL = (M + BM - 1) / BM;
    const int G = (N / BN) * MTL * SG;
    constexpr bool BDF = (MODE & 67108864) != 0;
    const int smem = 2048 + ST * (BN * 128 + BM * 128) + (BDF ? 16 * BN + 16 : 0);
    TORCH_CHECK(smem <= 232448, "skc: smem ", smem);
    auto kern = skc<BN, MT, NS, CL, SG, MODE>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if constexpr (BDF) {   // s73 bdf: the grid barrier needs the whole grid resident and a fixed G for the generation count
        int nb = 0, dev = 0, nsm = 0;
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, kern, NS == 0 ? 256 : 384, smem);
        cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
        if (G != 128 || nb * nsm < G || M > 256 || N != 8192 || cnt.numel() < 1024 || ST * (BN * 128 + BM * 128) < BM * (BN + 8) * 4) return -1;
    }
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(G); cfg.blockDim = dim3(NS == 0 ? 256 : 384); cfg.dynamicSmemBytes = smem; cfg.stream = at::cuda::getCurrentCUDAStream();
    if (SG > 1) {   // the split pair spins on each other: the whole grid must be co-resident
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim.x = 1; attr[0].val.clusterDim.y = 1; attr[0].val.clusterDim.z = 1;
        cfg.attrs = attr; cfg.numAttrs = 1;
        int ncl = 0;
        cudaOccupancyMaxActiveClusters(&ncl, kern, &cfg);
        TORCH_CHECK(ncl >= G, "skc: grid not co-resident ", ncl, " CTAs");
        TORCH_CHECK(ws.numel() >= (int64_t)G * SG * BM * BN + 1 && cnt.numel() >= G, "skc: ws/cnt too small");
        cfg.numAttrs = 0;
    }
    CUtensorMap tx;
    make_map(&tx, x.data_ptr(), M, K, BM);
    cudaError_t err = cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)w.data_ptr(), out.data_ptr(), M, N, KB, STF, MTL, ws.data_ptr<float>(), cnt.data_ptr<int>(), tx, bp);
    TORCH_CHECK(err == cudaSuccess, "skc launch: ", cudaGetErrorString(err));
    return G;
}
}
int64_t skc_gemm(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N, int64_t BN, int64_t NS, int64_t SG, int64_t ST, int64_t mode, torch::Tensor ws, torch::Tensor cnt) {
#define V(BN_, NS_, SG_, MO_) if (BN == BN_ && NS == NS_ && SG == SG_ && mode == MO_) return skc_ns::launch<BN_, 1, NS_, 1, SG_, MO_>(w, x, out, N, ST, ws, cnt);
V(72, 0, 2, 33882112)
V(128, 0, 1, 33685504)
V(128, 1, 1, 33685504)
V(144, 0, 2, 33882112)
V(144, 1, 2, 42270720)
V(144, 2, 2, 42270720)
V(72, 0, 2, 34406400)
V(128, 0, 1, 34209792)
V(128, 1, 1, 34209792)
V(144, 0, 2, 34406400)
V(144, 1, 2, 42795008)
V(144, 2, 2, 42795008)
V(144, 0, 1, 42008576)
V(72, 0, 1, 42532864)
    TORCH_CHECK(false, "skc: no variant");
    return 0;
}
int64_t skc_bdf(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t N, int64_t BN, int64_t NS, int64_t ST, int64_t mode,
                torch::Tensor ws, torch::Tensor cnt, torch::Tensor stream, torch::Tensor post_w, torch::Tensor alpha, torch::Tensor beta,
                torch::Tensor pre_w, torch::Tensor new_stream, torch::Tensor racc, double post_eps, double pre_eps) {
    if (stream.stride(0) != N || new_stream.stride(0) != N || out.stride(0) != N || racc.numel() < 2048 || stream.size(0) != x.size(0)) return -2;
    skc_ns::BdfP bp;
    bp.stream = stream.data_ptr<float>(); bp.post_w = post_w.data_ptr<float>(); bp.alpha = alpha.data_ptr<float>();
    bp.beta = beta.data_ptr<float>(); bp.pre_w = pre_w.data_ptr<float>(); bp.new_stream = new_stream.data_ptr<float>();
    bp.racc = racc.data_ptr<float>(); bp.post_eps = (float)post_eps; bp.pre_eps = (float)pre_eps;
    if (BN == 128 && NS == 0 && mode == 34209792 + 67108864) return skc_ns::launch<128, 1, 0, 1, 1, 34209792 + 67108864>(w, x, out, N, ST, ws, cnt, bp);
    if (BN == 128 && NS == 1 && mode == 34209792 + 67108864) return skc_ns::launch<128, 1, 1, 1, 1, 34209792 + 67108864>(w, x, out, N, ST, ws, cnt, bp);
    return -3;
}
"""


# ---- build the extensions (in parallel; each resolves on first use) -----------------------------------------------------
AT_ext = _ext("decc_attn_s64_sx", _AT_CPP, _AT_CU, ["run", "run_swin"], _FLAGS + ["--use_fast_math"])
OW_ext = _ext("s70a_s68a_decc_owll30f1u1l40erttrigmid1wxmnrlkfcx64ud5ph", _OW_CPP, _OW_CU, ["ow_gemm_bd", "ubd2", "otl4r", "ow_uv"])
WK9_ext = _ext("decc_wk9l16lwl30f1h", _WK9_CPP, _WK9_CU, ["wk_gemm"])
WX_ext = _ext("s25b_wxlll30f1wxs", _WX_CPP, _WX_CU, ["wx_gemm_l"])
W13_ext = _ext("s25b_w13rllwel30f1u1l40wrelw13ah", _W13_CPP, _W13_CU, ["w13_gemm", "w13_poolr_uv"])
WKL_ext = _ext("decc_wkllwl30f1", _WKL_CPP, _WKL_CU, ["wkl_gemm", "tmap_encode"])
S10_ext = _ext("decc_s10lwl30f1ertp", _S10_CPP, _S10_CU, ["owl", "nrl"])
BDL_ext = _ext("decc_bdlll30f1", _BDL_CPP, _BDL_CU, ["bdl"])
OWX_ext = _ext("decc_owxx2k2er2l40", _OWX_CPP, _OWX_CU, ["owx"])
B1Y_ext = _ext("decc_b1yxll30f1x2er2t1t2t3l40b1l_s49ca_s8", _B1Y_CPP, _B1Y_CU, ["b1y_run"])
UBX_ext = _ext("decc_ubxlwl30f1ud5h", _UBX_CPP, _UBX_CU, ["ubx"])
V8_ext = _LazyExt(_BUILD.submit(_v8_build))
SKC_ext = _ext("s73b_decc_skclwklnl30f1h_s49ca", _SKC_CPP, _SKC_CU, ["skc_gemm", "skc_bdf"])
