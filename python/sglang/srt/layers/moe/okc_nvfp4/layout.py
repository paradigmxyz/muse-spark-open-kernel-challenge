"""CPU-side description of the Marlin NVFP4 layout that okc_v4d.cu reads in place, and a torch emulation of its decode.

The kernel needs no repack: SGLang's prepare_moe_nvfp4_layer_for_marlin already leaves, per expert,
  qweight int32 [size_k/16, size_n*2]  (Marlin 16x64 tiles, one int4 per lane and tile)
  scales  fp8 bytes [size_k/16, size_n] (permuted, then "processed": half(s)*128 << 1, high byte)
  global  bf16 scalar = bf16(gs) * 2^119
These helpers invert the transforms exactly and emulate the kernel's per-lane math for the unit tests.
"""
from __future__ import annotations

import torch

# k offset and n offset (within the 16-wide sub-tile) of nibble j of a word; low nibble first.
J_K = (0, 8, 0, 8, 1, 9, 1, 9)
J_N = (0, 0, 8, 8, 0, 0, 8, 8)
SCALE_BIAS = 119  # global-scale compensation of Marlin's bias-free FP4 decode (bf16: 126 - 7)


def pack_marlin_weights(codes: torch.Tensor) -> torch.Tensor:
    """codes uint8 [N, K] (one 4-bit E2M1 code per entry) -> int32 [K/16, N*2], as gptq_marlin_repack (no act-order)."""
    n, k = codes.shape
    assert n % 64 == 0 and k % 16 == 0
    kt, nt = k // 16, n // 64
    out = torch.zeros(kt, nt, 32, 4, dtype=torch.int64)
    c = codes.to(torch.int64)
    for lane in range(32):
        g, t = lane // 4, lane % 4
        for w in range(4):
            for j in range(8):
                kk = 2 * t + J_K[j]
                nn = 16 * w + g + J_N[j]
                # gather codes[nt*64 + nn, kt*16 + kk] for all (kt, nt)
                sel = c.view(nt, 64, kt, 16)[:, nn, :, kk]  # [nt, kt]
                out[:, :, lane, w] |= sel.t() << (4 * j)
    out = torch.where(out >= 2**31, out - 2**32, out).to(torch.int32)
    return out.reshape(kt, nt * 128)


def unpack_marlin_weights(q: torch.Tensor, n: int) -> torch.Tensor:
    """Exact inverse of pack_marlin_weights: int32 [K/16, N*2] -> uint8 codes [N, K]."""
    kt = q.shape[0]
    nt = n // 64
    w = (q.to(torch.int64) & 0xFFFFFFFF).view(kt, nt, 32, 4)
    codes = torch.zeros(nt, 64, kt, 16, dtype=torch.uint8)
    for lane in range(32):
        g, t = lane // 4, lane % 4
        for wd in range(4):
            for j in range(8):
                nib = ((w[:, :, lane, wd] >> (4 * j)) & 0xF).to(torch.uint8)  # [kt, nt]
                codes[:, 16 * wd + g + J_N[j], :, 2 * t + J_K[j]] = nib.t()
    return codes.reshape(n, kt * 16)


def _scale_pos(size_n: int) -> torch.Tensor:
    """pos[n] = byte position (within a row of the processed scale tensor) of the scale of output feature n."""
    n = torch.arange(size_n)
    blk, loc = n // 64, n % 64
    a, b = loc % 8, loc // 8
    p = 8 * a + b                      # marlin_permute_scales: new[8a+b] = old[a+8b]
    sigma = torch.tensor([0, 2, 1, 3])
    return blk * 64 + 4 * (p // 4) + sigma[p % 4]  # nvfp4_marlin_process_scales swaps middle pair of each 4


def process_scales(s: torch.Tensor) -> torch.Tensor:
    """Forward transform of one expert: fp8 e4m3 [N, K/16] -> fp8 bytes [K/16, N] (what stock stores)."""
    size_n = s.shape[0]
    pos = _scale_pos(size_n)
    st = s.t().to(torch.float32)                  # [K/16, N], exact
    out = torch.zeros(st.shape, dtype=torch.float32)
    out[:, pos] = st
    h = (out.to(torch.float16) * 128.0).view(torch.int16)
    h = (h.to(torch.int32) << 1) & 0xFFFF
    return ((h >> 8) & 0xFF).to(torch.uint8)


def unprocess_scales(b: torch.Tensor) -> torch.Tensor:
    """Inverse (lossless for non-negative e4m3 scales): bytes [K/16, N] -> float32 true scales [N, K/16]."""
    size_n = b.shape[1]
    pos = _scale_pos(size_n)
    h = ((b.to(torch.int32) << 8) >> 1) & 0xFFFF
    val = h.to(torch.int16).view(torch.float16).to(torch.float32) / 128.0
    return val[:, pos].t().contiguous()


def kernel_scale_bits(byte: torch.Tensor) -> torch.Tensor:
    """the kernel's scb(): processed byte -> bf16 bits of (scale * 128)."""
    b = byte.to(torch.int32)
    return ((b & 0x80) << 7) | ((b & 0x7F) << 4)


def f4bf(v: torch.Tensor) -> torch.Tensor:
    """the kernel's f4bf() on uint32 held in int64: bf16x2 bits holding nibbles 3 (low half) and 7 (high half)."""
    return (v & 0x80008000) | ((v & 0x70007000) >> 6)


def _bf16_pair(bits: torch.Tensor):
    lo = (bits & 0xFFFF).to(torch.int32).to(torch.int16)
    hi = ((bits >> 16) & 0xFFFF).to(torch.int32).to(torch.int16)
    return lo.view(torch.bfloat16).to(torch.float64), hi.view(torch.bfloat16).to(torch.float64)


def emulate_dense(q: torch.Tensor, sbytes: torch.Tensor, size_n: int) -> torch.Tensor:
    """Dense W[N, K] (float64, global scale excluded) rebuilt exactly as the kernel's lanes would: f4bf decode, scale
    bytes read as the uint2 at g*8 of each tile's 64 scale bytes, bf16 product, A-fragment placement, undo 2^-119."""
    kt = q.shape[0]
    nt = size_n // 64
    words = (q.to(torch.int64) & 0xFFFFFFFF).view(kt, nt, 32, 4)
    sb = sbytes.view(kt, nt, 64).to(torch.int64)
    W = torch.zeros(size_n, kt * 16, dtype=torch.float64)
    for lane in range(32):
        g, t = lane // 4, lane % 4
        s8 = sb[:, :, 8 * g:8 * g + 8]
        for sub in range(4):
            w = words[:, :, lane, sub]
            word = s8[:, :, 0:4] if sub < 2 else s8[:, :, 4:8]
            blo, bhi = word[..., sub & 1], word[..., 2 + (sub & 1)]
            slo, shi = kernel_scale_bits(blo), kernel_scale_bits(bhi)
            sg = _bf16_pair(slo | (slo << 16))[0]
            sg8 = _bf16_pair(shi | (shi << 16))[0]
            # registers a3, a1, a2, a0 come from w, w<<4, w<<8, w<<12; each is a (lo, hi) = (k, k+1) pair
            for reg, shift, srow, row8, k8 in ((0, 12, sg, 0, 0), (1, 4, sg8, 8, 0), (2, 8, sg, 0, 8), (3, 0, sg8, 8, 8)):
                lo, hi = _bf16_pair(f4bf((w << shift) & 0xFFFFFFFF))
                n0 = 64 * torch.arange(nt) + 16 * sub + g + row8
                k0 = 16 * torch.arange(kt) + 2 * t + k8
                for d, v in ((0, lo), (1, hi)):
                    prod = (v * srow).to(torch.float32).to(torch.bfloat16).to(torch.float64)
                    W[n0[None, :].expand(kt, nt), (k0[:, None] + d).expand(kt, nt)] = prod * 2.0 ** SCALE_BIAS
    return W


def dense_dequant(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Direct dequant of raw (pre-Marlin) tensors: codes uint8 [N, K], scales float [N, K/16] -> float64 [N, K]."""
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    mag = grid[(codes & 7).long()]
    val = torch.where((codes & 8) != 0, -mag, mag)
    return val * scales.to(torch.float64).repeat_interleave(16, dim=1)


def reference_moe(x, topk_ids, topk_w, w13, w2, normw, eps, wfirst, lo, nloc, gs13, gs2):
    """BF16-activation top-8 MoE in fp32 accumulation. w13 [E, 2N, K] and w2 [E, K, N] dense float (global scale excluded),
    gs13 / gs2 [E] float global scales; gate = first N rows. Returns float32 [T, K]; norm per expert output, then weighted sum."""
    t, k = x.shape
    n = w2.shape[2]
    out = torch.zeros(t, k, dtype=torch.float32)
    xf = x.float()
    for tok in range(t):
        for s in range(topk_ids.shape[1]):
            e = int(topk_ids[tok, s]) - lo
            if not 0 <= e < nloc:
                continue
            h = (w13[e].float() @ xf[tok]) * gs13[e]
            h = h.to(torch.bfloat16).float()
            inter = (torch.nn.functional.silu(h[:n]) * h[n:]).to(torch.bfloat16).float()
            y = ((w2[e].float() @ inter) * gs2[e]).to(torch.bfloat16).float()
            nw = normw.float()
            if wfirst:
                v = y * nw
                v = v * torch.rsqrt(v.pow(2).mean() + eps)
            else:
                v = y * torch.rsqrt(y.pow(2).mean() + eps) * nw
            out[tok] += v * topk_w[tok, s]
    return out


def dqs_pair(q: torch.Tensor) -> torch.Tensor:
    """the kernel's dqs(): bytes 1 and 3 of a uint32 (held in int64) -> bf16x2 bits of (scale*128) for each, via two LOP3 masks."""
    return ((q & 0x80008000) >> 1) | ((q & 0x7F007F00) >> 4)


def v4d_small(cnts) -> bool:
    """okc_v4d route kernel's pass-size flag: 8-token-pass kernel iff sum(ceil(c/8)) * 4 <= 5 * (active experts)."""
    act = [c for c in cnts if c > 0]
    return 4 * sum((c + 7) // 8 for c in act) <= 5 * len(act)


TILE_TOK = 32  # token capacity of one TT=4 pass


def v4d_route_counts(ids, lo: int, nloc: int):
    """Per-local-expert slot counts of the route kernel (ids outside [lo, lo + nloc) are remote and ignored)."""
    cnt = [0] * 32
    for v in ids.reshape(-1).tolist():
        e = int(v) - lo
        if 0 <= e < nloc:
            cnt[e] += 1
    return cnt


def v4d_skew_meta(cnts, nb_gate: int, nb_down: int) -> dict:
    """route_kernel's hot-split metadata: hot flag, per-stage totals and exclusive unit prefixes in active-expert order."""
    act = [c for c in cnts if c > 0]
    out = {"hot": int(any(c > TILE_TOK for c in cnts)), "nact": len(act)}
    for name, nb in (("1", nb_gate), ("2", nb_down)):
        units = [-(-c // TILE_TOK) * nb for c in act]
        out["pbase" + name] = [sum(units[:i]) for i in range(len(units))]
        out["tot" + name] = sum(units)
    return out


def v4d_unit_map(pbase, nact: int, unit: int, nb: int):
    """gemm_kernel's hot-split decode of a flat unit: (active ordinal, 32-token tile, nb); the same binary search as the kernel."""
    lo, hi = 0, nact - 1
    while lo < hi:
        mid = (lo + hi + 1) >> 1
        if pbase[mid] <= unit:
            lo = mid
        else:
            hi = mid - 1
    return lo, (unit - pbase[lo]) // nb, (unit - pbase[lo]) % nb


def v4d_stage_tiles(cnts, nb: int, stage: str, grid: int) -> list:
    """Every (expert, first token slot, nb) a TT=4 gemm stage processes, over `grid` CTAs with the kernel's strided unit loop.
    With the hot flag: one pass per unit; without it: (expert, nb) units with a serial pass loop. Duplicates are kept."""
    meta = v4d_skew_meta(cnts, nb if stage == "1" else 0, nb if stage == "2" else 0)
    experts = [e for e, c in enumerate(cnts) if c > 0]
    split = meta["hot"] == 1
    nunits = meta["tot" + stage] if split else len(experts) * nb
    done = []
    for cta in range(grid):
        for u in range(cta, nunits, grid):
            if split:
                a, tile, nbi = v4d_unit_map(meta["pbase" + stage], len(experts), u, nb)
                passes = [tile]
            else:
                a, nbi = u // nb, u % nb
                passes = range(-(-cnts[experts[a]] // TILE_TOK))
            for p in passes:
                done.append((experts[a], p * TILE_TOK, nbi))
    return done
