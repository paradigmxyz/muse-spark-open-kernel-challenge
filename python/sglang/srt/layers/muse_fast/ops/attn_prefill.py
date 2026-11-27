
from __future__ import annotations

import collections
from typing import Optional

import msgspec
import numpy as np
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import _triton_config
from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import rms_norm_gate
from sglang.srt.layers.muse_fast.ops._build import load_ext

TOK = 24
BLK = 128
WINDOW = 2048
SCALE = 64**-0.5 * 5.4730064863875
HQ, HKV, D = 16, 2, 64


def _ext():
    return load_ext("attn_prefill", ("attn_prefill.cu",))


@triton.jit
def _e4m3_bits(x):
    u = x.to(tl.float8e4nv).to(tl.uint8, bitcast=True)
    return tl.where(x != x, 0x7F, u)


@triton.jit
def _qk_prep_kernel(
    QKV, Q8, K_CACHE, V_CACHE, POS, COS_SIN, CACHE_LOC, eps, stride_qkv, n_rows,
    NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr, BD: tl.constexpr,
    BLOCK_M: tl.constexpr, HAS_ROPE: tl.constexpr,
):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, BD)
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    token = rows // HEADS
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS

    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    var = tl.sum(tl.where(mask, x * x, 0.0), axis=1) / D
    rstd = tl.rsqrt(var + eps)
    x = x * rstd[:, None]

    if HAS_ROPE:
        x = x.to(QKV.dtype.element_ty).to(tl.float32)
        partner_cols = cols ^ 1
        xp = tl.load(
            QKV + src[:, None] + partner_cols[None, :], mask=mask, other=0.0
        ).to(tl.float32)
        xp = (xp * rstd[:, None]).to(QKV.dtype.element_ty).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cs_mask = row_mask[:, None] & (cols < D)[None, :]
        cos = tl.load(
            COS_SIN + pos[:, None] * D + freq[None, :], mask=cs_mask, other=1.0
        )
        sin = tl.load(
            COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=cs_mask, other=0.0
        )
        is_even = (cols % 2 == 0)[None, :]
        x = tl.where(is_even, x * cos - xp * sin, xp * sin + x * cos)
    x = tl.where(is_v[:, None], raw.to(tl.float32), x)
    u = _e4m3_bits(x.to(QKV.dtype.element_ty).to(tl.float32))
    loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
    kv_mask = mask & (loc != 0)[:, None]
    kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
    kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
    sc = tl.max_contiguous(cols, 8)
    tl.store(K_CACHE + kv_dst[:, None] + sc[None, :], u, mask=kv_mask & is_k[:, None])
    tl.store(V_CACHE + kv_dst[:, None] + sc[None, :], u, mask=kv_mask & is_v[:, None])
    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    tl.store(Q8 + q_dst[:, None] + sc[None, :], u, mask=mask & is_q[:, None])


@triton.jit
def _slot(prow, key, m, PS: tl.constexpr):
    if PS == 1:
        return tl.load(prow + key, mask=m, other=0).to(tl.int64)
    return tl.load(prow + key // PS, mask=m, other=0).to(tl.int64) * PS + key % PS


@triton.jit
def _kv_gather_kernel(KC, VC, PT, pt_stride, REQ, BLKMAP, CNT, KO, VTO, ktot, BK: tl.constexpr, PS: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    i = tl.program_id(0)
    if i < tl.load(CNT + 1):
        b = tl.load(BLKMAP + i)
        kst = tl.load(REQ + b * 8 + 3)
        kvo = tl.load(REQ + b * 8 + 4)
        nk = tl.load(REQ + b * 8 + 5)
        l = tl.arange(0, BK)
        c = tl.arange(0, 128)
        kk = i * BK - kvo + l
        prow = PT + b.to(tl.int64) * pt_stride
        m = kk < nk
        slot = _slot(prow, kst + kk, m, PS)
        kt = tl.load(KC + slot[:, None] * 128 + c[None, :], mask=m[:, None], other=0)
        dst = (i * BK + l).to(tl.int64)[:, None] * 64 + ((c // 64).to(tl.int64) * ktot * 64 + c % 64)[None, :]
        tl.store(KO + dst, kt)
        li = l % 32
        kp = kk - li + 16 * (li // 16) + 2 * ((li % 16) // 4) + (li % 2) + 8 * ((li % 4) // 2)
        mp = kp < nk
        slotp = _slot(prow, kst + kp, mp, PS)
        vv = tl.load(VC + slotp[:, None] * 128 + c[None, :], mask=mp[:, None], other=0)
        tl.store(VTO + c.to(tl.int64)[:, None] * ktot + (i * BK + l)[None, :], tl.trans(vv))


@triton.jit
def _merge_kernel(PO, PML, GATE, ld_gate, OUT, CNT, R, OWN_OFF, own_rpo, own_ld, NS: tl.constexpr, OWN: tl.constexpr):
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    t = tl.program_id(0)
    if t < tl.load(CNT + 2):
        hd = tl.arange(0, 16)
        d = tl.arange(0, 64)
        rows = t.to(tl.int64) * 16 + hd
        mx = tl.full([16], -float("inf"), tl.float32)
        for s in tl.static_range(NS):
            mx = tl.maximum(mx, tl.load(PML + (s * R + rows) * 2))
        acc = tl.zeros([16, 64], tl.float32)
        wsum = tl.zeros([16], tl.float32)
        for s in tl.static_range(NS):
            m = tl.load(PML + (s * R + rows) * 2)
            lsum = tl.load(PML + (s * R + rows) * 2 + 1)
            wgt = lsum * tl.exp2(m - mx)
            acc += tl.load(PO + (s * R + rows)[:, None] * 64 + d[None, :]) * wgt[:, None]
            wsum += wgt
        o = acc / wsum[:, None]
        o = o * tl.rsqrt(tl.sum(o * o, 1) / 64 + 1e-5)[:, None]
        g = tl.load(GATE + t.to(tl.int64) * ld_gate + hd[:, None] * 64 + d[None, :]).to(tl.float32)
        y = o * (1.0 / (1.0 + tl.exp(-g)))
        if OWN:
            ow = t.to(tl.int64) // own_rpo
            row = tl.load(OWN_OFF + ow) + (t.to(tl.int64) - ow * own_rpo) * own_ld
        else:
            row = t.to(tl.int64) * 1024
        tl.store(OUT + row + hd[:, None] * 64 + d[None, :], y.to(tl.bfloat16))


class Plan(msgspec.Struct, frozen=True):

    req: torch.Tensor
    items: torch.Tensor
    blk: torch.Tensor
    counts: torch.Tensor
    window: int
    ns: int
    ktot: int


def plan_sizes(extend_lens, prefix_lens, sliding: bool):
    window = WINDOW if sliding else 0
    ns, cost = choose_splits(extend_lens, prefix_lens, window)
    n_items, ktot = 0, 0
    for L, p in zip(extend_lens, prefix_lens):
        if L > 0:
            kst = max(0, p - window + 1) if window else 0
            n_items += -(-L // TOK) * ns
            ktot += -(-(p + L - kst) // BLK) * BLK
    return ns, n_items, max(ktot, BLK), cost


def make_plan(cu_seqlens_q, cache_seqlens, sliding: bool, ns: int, max_items: int, ktot: int,
              plan: Optional[Plan] = None) -> Plan:
    B = cache_seqlens.shape[0]
    assert ktot % BLK == 0 and ktot > 0
    if plan is None:
        dev = cache_seqlens.device
        plan = Plan(torch.empty((B, 8), dtype=torch.int32, device=dev),
                    torch.empty(max_items, dtype=torch.int32, device=dev),
                    torch.empty(ktot // BLK, dtype=torch.int32, device=dev),
                    torch.empty(3, dtype=torch.int32, device=dev), WINDOW if sliding else 0, ns, ktot)
    _ext().plan(cu_seqlens_q, cache_seqlens, B, plan.window, plan.ns, plan.req, plan.items, plan.blk, plan.counts)
    return plan


_NSM = []


def _lpt_makespan(cost: np.ndarray, nsm: int) -> float:
    loads = np.zeros(nsm)
    for i in range(0, len(cost), nsm):
        loads.sort()
        w = cost[i : i + nsm]
        loads[: len(w)] += w
    return float(loads.max())


def choose_splits(extend_lens, prefix_lens, window: int) -> tuple[int, float]:
    if not _NSM:
        _NSM.append(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)
    nsm = _NSM[0]
    units = []
    tokens = 0
    for L, ctx in zip(extend_lens, prefix_lens):
        if L <= 0:
            continue
        tokens += L
        kst = max(0, ctx - window + 1) if window else 0
        t0 = np.arange(-(-L // TOK)) * TOK
        tlast = np.minimum(L, t0 + TOK) - 1
        lo = np.maximum(0, ctx + t0 - window + 1 - kst) // BLK if window else 0
        units.append((ctx + tlast + 1 - kst + BLK - 1) // BLK - lo)
    if not units:
        return 1, 0.0
    w = np.repeat(np.concatenate(units), 2)[:, None]
    best = None
    for ns in range(1, 9):
        if ns > 1 and len(w) * (ns - 1) > 16 * nsm:
            break
        sp = np.arange(ns)[None, :]
        pieces = (w * (sp + 1) // ns - w * sp // ns).ravel()
        cost = _lpt_makespan(np.sort(2.0 + 1.04 * pieces)[::-1], nsm)
        if ns > 1:
            cost += 6.0 + tokens * (1.2 * ns + 1.0) * 1e-3
        if best is None or cost < best[0]:
            best = (cost, ns)
    return best[1], best[0]


def _qk_prep(qkv, kc, vc, write_loc, positions, cos_sin, norm_rows):
    T = qkv.shape[0]
    q8 = torch.empty((T, HQ, D), dtype=torch.uint8, device=qkv.device)
    block_m, num_warps = _triton_config((T if norm_rows is None else norm_rows) * (HQ + HKV))
    n_rows = T * (HQ + 2 * HKV)
    rope = cos_sin is not None
    _qk_prep_kernel[(triton.cdiv(n_rows, block_m),)](
        qkv, q8, kc, vc, positions if rope else qkv, cos_sin if rope else qkv, write_loc, 1e-5, qkv.stride(0),
        n_rows, HQ, HKV, D, D, block_m, HAS_ROPE=rope, num_warps=num_warps, launch_pdl=True)
    return q8


def _attn_stock(qkv, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, write_loc, positions, sliding,
                cos_sin, max_q, n_tok, out, scale, norm_rows, page_size, q8=None):
    assert out.is_contiguous() and qkv.stride(1) == 1
    fp8 = torch.float8_e4m3fn
    if q8 is None:
        q8 = _qk_prep(qkv, k_cache.view(torch.uint8), v_cache.view(torch.uint8), write_loc, positions, cos_sin,
                      norm_rows)
    kc, vc = (c.view(fp8).view(-1, page_size, HKV, D) for c in (k_cache, v_cache))
    o = flash_attn_with_kvcache(
        q=q8.view(fp8), k_cache=kc, v_cache=vc,
        page_table=page_table, cache_seqlens=cache_seqlens, cu_seqlens_q=cu_seqlens_q, max_seqlen_q=max_q,
        softmax_scale=scale, causal=True, window_size=(WINDOW - 1, 0) if sliding else (-1, -1), ver=3)
    rms_norm_gate(o.view(-1, HQ * D)[:n_tok], qkv[:n_tok, (HQ + 2 * HKV) * D:], None, head_dim=D, eps=1e-5,
                  has_norm=True, out=out[:n_tok])
    return out


def attn_prefill_planned(qkv, k_cache, v_cache, page_table, write_loc, positions, cos_sin, plan: Plan,
                         out: Optional[torch.Tensor] = None, scale: float = SCALE,
                         norm_rows: Optional[int] = None, page_size: int = 1, q8=None, owner=None) -> torch.Tensor:
    T = qkv.shape[0]
    dev = qkv.device
    if out is None:
        out = torch.empty((T, HQ * D), dtype=torch.bfloat16, device=dev)
    assert out.is_contiguous() and qkv.stride(1) == 1 and (owner is not None or out.shape[0] >= T)
    if T == 0:
        return out
    kc, vc = k_cache.view(torch.uint8), v_cache.view(torch.uint8)
    if q8 is None:
        q8 = _qk_prep(qkv, kc, vc, write_loc, positions, cos_sin, norm_rows)
    ktot = plan.ktot
    khm = torch.empty(2 * ktot * 64, dtype=torch.uint8, device=dev)
    vt = torch.empty(128 * ktot, dtype=torch.uint8, device=dev)
    _kv_gather_kernel[(ktot // BLK,)](kc, vc, page_table, page_table.stride(0), plan.req, plan.blk, plan.counts, khm,
                                      vt, ktot, BK=BLK, PS=page_size, num_warps=4, launch_pdl=True)
    ns = plan.ns
    gate = qkv[:, (HQ + 2 * HKV) * D:]
    if ns > 1:
        po = torch.empty((ns, T * HQ, D), dtype=torch.float32, device=dev)
        pml = torch.empty((ns, T * HQ, 2), dtype=torch.float32, device=dev)
    else:
        po = pml = q8
    off, rpo, ld = owner if owner is not None else (None, 1, 1024)
    _ext().attn(q8, khm, vt, gate, out, plan.req, plan.items, plan.counts, po, pml, ktot, plan.window, ns, scale, off,
                rpo, ld)
    if ns > 1:
        _merge_kernel[(T,)](po, pml, gate, gate.stride(0), out, plan.counts, T * HQ, off if off is not None else out, rpo,
                            ld, NS=ns, OWN=off is not None, num_warps=4, launch_pdl=True)
    return out


_PLANS: "collections.OrderedDict[tuple, Optional[Plan]]" = collections.OrderedDict()


def get_plan(cu_seqlens_q, cache_seqlens, sliding: bool, extend_lens, prefix_lens, device) -> Optional[Plan]:
    key = (tuple(extend_lens), tuple(prefix_lens), sliding, device.index)
    if key in _PLANS:
        _PLANS.move_to_end(key)
        return _PLANS[key]
    ns, n_items, ktot, cost = plan_sizes(extend_lens, prefix_lens, sliding)
    stock = 3.0 + 1.9e-4 * ktot > 0.6 * cost
    plan = None if stock else make_plan(cu_seqlens_q, cache_seqlens, sliding, ns, n_items, ktot)
    _PLANS[key] = plan
    if len(_PLANS) > 8:
        _PLANS.popitem(last=False)
    return plan


def attn_prefill(qkv, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, write_loc, positions,
                 sliding: bool, cos_sin, extend_lens, prefix_lens, out: Optional[torch.Tensor] = None,
                 scale: float = SCALE, norm_rows: Optional[int] = None, page_size: int = 1, q8=None) -> torch.Tensor:
    plan = get_plan(cu_seqlens_q, cache_seqlens, sliding, extend_lens, prefix_lens, qkv.device)
    if plan is None:
        if out is None:
            out = torch.empty((qkv.shape[0], HQ * D), dtype=torch.bfloat16, device=qkv.device)
        if sum(extend_lens) == 0:
            return out
        return _attn_stock(qkv, k_cache, v_cache, page_table, cache_seqlens, cu_seqlens_q, write_loc, positions,
                           sliding, cos_sin, max(extend_lens), sum(extend_lens), out, scale, norm_rows,
                           page_size=page_size, q8=q8)
    return attn_prefill_planned(qkv, k_cache, v_cache, page_table, write_loc, positions, cos_sin, plan, out, scale,
                                norm_rows, page_size=page_size, q8=q8)
