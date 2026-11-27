from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
 from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

QUERY_LEN = 8
HEAD_DIM = 64
_TILE_KEYS = 64
_NUM_STAGES = 5
_CTAS_PER_SM = 2.0
_TREE_ROWS = 4096
_CLUSTER_PLAN = {1: (1, 6), 2: (2, 6), 3: (2, 4), 4: (2, 3)}


@triton.jit
def _softmax_step(sc, vt, m, l, acc, sl2):
 mn = tl.maximum(m, tl.max(sc, 1))
 al = tl.math.exp2((m - mn) * sl2)
 p = tl.math.exp2(tl.fma(sc, sl2, -tl.fma(mn, sl2, -8.0)[:, None]))
 l = l * al + tl.sum(p, 1)
 acc = acc * al[:, None] + tl.dot(p.to(tl.float16), vt.to(tl.float16))
 return mn, l, acc


@triton.jit
def _split_range(
 seqlens, b, NS, s, L: tl.constexpr, WINDOW: tl.constexpr, BN: tl.constexpr
):
 seq = tl.load(seqlens + b) - L
 hi = seq + L
 lo = seq * 0
 if WINDOW > 0:
  lo = tl.maximum(seq - WINDOW + 1, 0)
 n = tl.maximum(hi - lo, 0)
 ch = tl.cdiv(tl.cdiv(n, NS), BN) * BN
 start = lo + s * ch
 end = tl.minimum(start + ch, hi)
 end = tl.maximum(end, start)
 return seq, start, end


# fmt: off
@triton.jit
def _verify_tile(
    q0, q1, kc, vc, ptb, kb, end, qpos, d, h0,
    m0, l0, a0, m1, l1, a1, sl2, qd, keep, lo, up, shift,
    ROW: tl.constexpr, WINDOW: tl.constexpr, BN: tl.constexpr, MASK: tl.constexpr, TREE: tl.constexpr,
):
    t = kb + tl.arange(0, BN)
    tv = t < end
    if TREE:
        moved = (t > lo) & (t <= up)
        r = tl.load(ptb + t + tl.where(moved, shift, 0), mask=tv, other=0).to(tl.int64)
    elif MASK:
        r = tl.load(ptb + t, mask=tv, other=0).to(tl.int64)
    else:
        r = tl.load(ptb + t).to(tl.int64)
    kp = r[:, None] * ROW + h0 * 64 + d[None, :]
    if MASK:
        k0 = tl.load(kc + kp, mask=tv[:, None], other=0.0)
        k1 = tl.load(kc + kp + 64, mask=tv[:, None], other=0.0)
        v0 = tl.load(vc + kp, mask=tv[:, None], other=0.0)
        v1 = tl.load(vc + kp + 64, mask=tv[:, None], other=0.0)
        vis = (t[None, :] <= qpos[:, None]) & tv[None, :]
        if TREE:
            vis = vis & keep[:, None]
        if WINDOW > 0:
            vis = vis & (t[None, :] > qd[:, None] - WINDOW)
        s0 = tl.where(vis, tl.dot(q0, tl.trans(k0)), float("-inf"))
        s1 = tl.where(vis, tl.dot(q1, tl.trans(k1)), float("-inf"))
    else:
        k0 = tl.load(kc + kp)
        k1 = tl.load(kc + kp + 64)
        v0 = tl.load(vc + kp)
        v1 = tl.load(vc + kp + 64)
        s0 = tl.dot(q0, tl.trans(k0))
        s1 = tl.dot(q1, tl.trans(k1))
    m0, l0, a0 = _softmax_step(s0, v0, m0, l0, a0, sl2)
    m1, l1, a1 = _softmax_step(s1, v1, m1, l1, a1, sl2)
    return m0, l0, a0, m1, l1, a1


@triton.jit
def _verify_split_kernel(
    q8,
    kc, vc,
    pt, seqlens,
    tree,
    op, mlp,
    sl2, pt_stride, T,
    L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, WINDOW: tl.constexpr, BN: tl.constexpr,
    TREE: tl.constexpr,
):
    BM: tl.constexpr = L * 8
    s = tl.program_id(0)
    bp = tl.program_id(1)
    NP: tl.constexpr = HKV // 2
    ROW: tl.constexpr = HKV * 64
    b = bp // NP
    p = bp % NP
    seq, start, end = _split_range(seqlens, b, tl.num_programs(0), s, L, WINDOW, BN)
    vlo = seq * 0
    if WINDOW > 0:
        vlo = seq + L - WINDOW
    a = tl.minimum(start + tl.cdiv(tl.maximum(vlo - start, 0), BN) * BN, end)
    bnd = a + tl.maximum(tl.minimum(end, seq + 1) - a, 0) // BN * BN
    rows = tl.arange(0, BM)
    j = rows // 8
    g = rows % 8
    qpos = seq + j
    qd = qpos
    every = j >= 0
    branch = j < 0
    shift = seq * 0
    if TREE:
        code = tl.load(tree + b)
        shift = code // 8 - code % 8
        branch = j > code // 8
        qd = qpos - tl.where(branch, shift, 0)
    d = tl.arange(0, 64)
    h0 = 2 * p
    tok = b * L + j
    q0 = tl.load(q8 + ((tok * HQ + h0 * 8 + g)[:, None]).to(tl.int64) * 64 + d[None, :])
    q1 = tl.load(
        q8 + ((tok * HQ + h0 * 8 + 8 + g)[:, None]).to(tl.int64) * 64 + d[None, :]
    )
    m0 = tl.full([BM], -1e30, tl.float32)
    l0 = tl.zeros([BM], tl.float32)
    a0 = tl.zeros([BM, 64], tl.float32)
    m1 = tl.full([BM], -1e30, tl.float32)
    l1 = tl.zeros([BM], tl.float32)
    a1 = tl.zeros([BM, 64], tl.float32)
    ptb = pt + b.to(tl.int64) * pt_stride
    k1 = a
    k3 = end
    if TREE:
        k1 = tl.where(code == 56, a, tl.minimum(start + tl.maximum(seq + 1 - start, 0) // BN * BN, a))
        k3 = tl.where(code == 56, end, tl.minimum(bnd + tl.maximum(seq + 1 - bnd, 0) // BN * BN, end))
    for kb in range(start, k1, BN):
        m0, l0, a0, m1, l1, a1 = _verify_tile(
            q0, q1, kc, vc, ptb, kb, end, qpos, d, h0,
            m0, l0, a0, m1, l1, a1, sl2, qd, every, seq, seq, 0, ROW, WINDOW, BN, True, False,
        )
    for kb in range(a, bnd, BN):
        m0, l0, a0, m1, l1, a1 = _verify_tile(
            q0, q1, kc, vc, ptb, kb, end, qpos, d, h0,
            m0, l0, a0, m1, l1, a1, sl2, qd, every, seq, seq, 0, ROW, WINDOW, BN, False, False,
        )
    for kb in range(bnd, k3, BN):
        m0, l0, a0, m1, l1, a1 = _verify_tile(
            q0, q1, kc, vc, ptb, kb, end, qpos, d, h0,
            m0, l0, a0, m1, l1, a1, sl2, qd, every, seq, seq, 0, ROW, WINDOW, BN, True, False,
        )
    if TREE:
        for ph in tl.static_range(2):
            keep = tl.where(ph == 1, branch, ~branch)
            qc = tl.where(ph == 1, qd, qpos)
            lo = seq + tl.where(ph == 1, code % 8, 0)
            for kb in range(k1, a, BN):
                m0, l0, a0, m1, l1, a1 = _verify_tile(
                    q0, q1, kc, vc, ptb, kb, end, qc, d, h0,
                    m0, l0, a0, m1, l1, a1, sl2, qd, keep, lo, seq + 7 - shift, shift * ph, ROW, WINDOW, BN, True, TREE,
                )
            for kb in range(k3, end, BN):
                m0, l0, a0, m1, l1, a1 = _verify_tile(
                    q0, q1, kc, vc, ptb, kb, end, qc, d, h0,
                    m0, l0, a0, m1, l1, a1, sl2, qd, keep, lo, seq + 7 - shift, shift * ph, ROW, WINDOW, BN, True, TREE,
                )
    rbase = (s * T + tok) * HQ + h0 * 8 + g
    tl.store(op + rbase[:, None].to(tl.int64) * 64 + d[None, :], a0)
    tl.store(op + (rbase + 8)[:, None].to(tl.int64) * 64 + d[None, :], a1)
    lp = mlp + tl.num_programs(0) * T * HQ
    tl.store(mlp + rbase, m0)
    tl.store(mlp + rbase + 8, m1)
    tl.store(lp + rbase, l0)
    tl.store(lp + rbase + 8, l1)


@triton.jit
def _merge_norm_gate_kernel(
    op, mlp,
    qkv,
    out,
    NS, T, QKV_STRIDE, eps, sl2,
    HQ: tl.constexpr, HKV: tl.constexpr, SC: tl.constexpr,
):
    pid = tl.program_id(0)
    t = pid // HQ
    h = pid % HQ
    d = tl.arange(0, 64)
    sv = tl.arange(0, SC)
    mx = tl.max(tl.full([SC], -1e30, tl.float32), 0)
    den = tl.sum(tl.zeros([SC], tl.float32), 0)
    num = tl.zeros([64], tl.float32)
    for c in range(0, NS, SC):
        sidx = c + sv
        sm = sidx < NS
        row = (sidx * T + t) * HQ + h
        ms = tl.load(mlp + row, mask=sm, other=float("-inf"))
        ls = tl.load(mlp + NS * T * HQ + row, mask=sm, other=0.0)
        o = tl.load(
            op + row[:, None].to(tl.int64) * 64 + d[None, :],
            mask=sm[:, None],
            other=0.0,
        )
        mn = tl.maximum(mx, tl.max(ms, 0))
        al = tl.math.exp2((mx - mn) * sl2)
        w = tl.math.exp2((ms - mn) * sl2)
        num = num * al + tl.sum(w[:, None] * o, 0)
        den = den * al + tl.sum(w * ls, 0)
        mx = mn
    o = num / tl.where(den > 0, den, 1.0)
    r = tl.rsqrt(tl.sum(o * o, 0) / 64.0 + eps)
    gate = tl.load(
        qkv + t.to(tl.int64) * QKV_STRIDE + (HQ + 2 * HKV) * 64 + h * 64 + d
    ).to(tl.float32)
    y = o * r * (1.0 / (1.0 + tl.exp(-gate)))
    tl.store(out + t.to(tl.int64) * (HQ * 64) + h * 64 + d, y.to(tl.bfloat16))
# fmt: on


def supported(*, num_heads: int, num_kv_heads: int, head_dim: int) -> bool:
 return (
  head_dim == HEAD_DIM and num_kv_heads % 2 == 0 and num_heads == 8 * num_kv_heads
 )


_tree_codes: Optional[torch.Tensor] = None


def tree_codes() -> Optional[torch.Tensor]:
 return _tree_codes


def arm_tree_codes() -> None:
 global _tree_codes
 _tree_codes = torch.full((_TREE_ROWS,), 56, dtype=torch.int32, device=torch.cuda.current_device())


@cache_once
def _sm_count(device: torch.device) -> int:
 return torch.cuda.get_device_properties(device).multi_processor_count


def num_splits(*, batch: int, num_kv_heads: int, window: int, device) -> int:
 grid_columns = batch * (num_kv_heads // 2)
 splits = max(1, round(_CTAS_PER_SM * _sm_count(device) / grid_columns))
 if window:
  splits = min(splits, triton.cdiv(window + QUERY_LEN - 1, _TILE_KEYS))
 return splits


@cache_once
def _cluster_module() -> Optional[Module]:
 if torch.cuda.get_device_capability() != (9, 0):
  return None
 try:
  return load_jit(
   "muse_spark_cluster_verify_attention",
   cuda_files=["muse_spark/muse_spark_attn_window.cuh"],
   cuda_wrappers=[
    (f"r{tokens}{ctas}", f"MuseSparkAttnWindow<{tokens}, {ctas}>::run")
    for tokens, ctas in sorted(set(_CLUSTER_PLAN.values()))
   ],
   extra_cuda_cflags=["-O3"],
  )
 except Exception as e:
  logger.warning(f"Muse Spark cluster verify attention off: {e!r}")
  return None


def prewarm() -> bool:
 return torch.cuda.is_available() and _cluster_module() is not None


def _cluster_supported(
 q8, qkv, k_buffer, v_buffer, page_table, cache_seqlens, *, num_heads, num_kv_heads
) -> bool:
 batch = cache_seqlens.shape[0]
 return (
  batch in _CLUSTER_PLAN
  and num_heads == 16
  and num_kv_heads == 2
  and q8.dtype == torch.float8_e4m3fn
  and q8.is_contiguous()
  and q8.numel() == QUERY_LEN * 1024 * batch
  and k_buffer.dim() == v_buffer.dim() == 2
  and k_buffer.stride(0) == v_buffer.stride(0) == 128
  and page_table.dtype == cache_seqlens.dtype == torch.int32
  and page_table.stride(1) == 1
  and cache_seqlens.is_contiguous()
  and qkv.shape[0] == QUERY_LEN * batch
  and qkv.shape[1] >= 2304
  and qkv.stride(1) == 1
  and qkv.stride(0) % 2 == 0
  and qkv.data_ptr() % 4 == 0
  and qkv.dtype == torch.bfloat16
  and _cluster_module() is not None
 )


def verify_attention(
 q8: torch.Tensor,
 qkv: torch.Tensor,
 k_buffer: torch.Tensor,
 v_buffer: torch.Tensor,
 page_table: torch.Tensor,
 cache_seqlens: torch.Tensor,
 *,
 num_heads: int,
 num_kv_heads: int,
 window: int,
 scaling: float,
 eps: float,
) -> torch.Tensor:
 tokens = qkv.shape[0]
 batch = cache_seqlens.shape[0]
 device = qkv.device
 sl2 = scaling * math.log2(math.e)
 tree = tree_codes()
 out = torch.empty((tokens, num_heads * 64), dtype=torch.bfloat16, device=device)
 if window > 0 and _cluster_supported(
  q8,
  qkv,
  k_buffer,
  v_buffer,
  page_table,
  cache_seqlens,
  num_heads=num_heads,
  num_kv_heads=num_kv_heads,
 ):
  run = getattr(_cluster_module(), "r%d%d" % _CLUSTER_PLAN[batch])
  run(
   q8,
   k_buffer,
   v_buffer,
   page_table,
   cache_seqlens,
   qkv,
   out,
   window,
   sl2,
   eps,
   0 if tree is None else tree.data_ptr(),
  )
  return out
 splits = num_splits(
  batch=batch, num_kv_heads=num_kv_heads, window=window, device=device
 )
 op = torch.empty(
  (splits, tokens, num_heads, 64), dtype=torch.float32, device=device
 )
 ml = torch.empty((2, splits, tokens, num_heads), dtype=torch.float32, device=device)
 _verify_split_kernel[(splits, batch * (num_kv_heads // 2))](
  q8,
  k_buffer,
  v_buffer,
  page_table,
  cache_seqlens,
  cache_seqlens if tree is None else tree,
  op,
  ml,
  sl2,
  page_table.stride(0),
  tokens,
  L=QUERY_LEN,
  HQ=num_heads,
  HKV=num_kv_heads,
  WINDOW=window,
  BN=_TILE_KEYS,
  TREE=tree is not None,
  num_warps=4,
  num_stages=_NUM_STAGES,
 )
 split_block = min(64, triton.next_power_of_2(splits))
 _merge_norm_gate_kernel[(tokens * num_heads,)](
  op,
  ml,
  qkv,
  out,
  splits,
  tokens,
  qkv.stride(0),
  eps,
  sl2,
  HQ=num_heads,
  HKV=num_kv_heads,
  SC=split_block,
  num_warps=2 if split_block <= 16 else 4,
 )
 return out
