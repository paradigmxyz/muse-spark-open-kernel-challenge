"""Split-KV GQA attention for speculative target verify over a page-size-1 KV cache.

Every request verifies the same number of draft tokens. A program covers one request,
``kv_per_prog`` kv heads and one split of the keys the request's queries see: the
query tokens times the kv head's query heads form one MMA tile, so each K / V row is
read once per kv head. FP8 (e4m3) queries and caches follow FlashAttention-3's FP8
numerics (fp32 scores, probabilities scaled by 2^8 and rounded to e4m3 for P @ V, fp32
row sums). A second kernel merges the splits.
"""

import json
import logging
import re
from typing import Dict, Optional, Tuple

import msgspec
import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# FlashAttention-3's FP8 path: exp2(s * scale - (max * scale - 8)) keeps P in (0, 256].
_FP8_P_OFFSET = 8.0
_LOG2E = 1.4426950408889634


@triton.jit
def _attend_tile(q, k_ptrs, v_ptrs, n_ok, offs_n, pos, need_mask, m_i, l_i, acc,
                 scale_log2, WINDOW_LEFT: tl.constexpr, P_OFFSET: tl.constexpr):
    k = tl.load(k_ptrs, mask=n_ok[:, None], other=0.0)
    v = tl.load(v_ptrs, mask=n_ok[:, None], other=0.0)
    s = tl.dot(q, tl.trans(k))
    if need_mask:
        visible = (offs_n[None, :] <= pos[:, None]) & n_ok[None, :]
        if WINDOW_LEFT >= 0:
            visible = visible & (offs_n[None, :] >= pos[:, None] - WINDOW_LEFT)
        s = tl.where(visible, s, float("-inf"))
    m_new = tl.maximum(m_i, tl.max(s, axis=1))
    m_scaled = tl.where(m_new == float("-inf"), 0.0, m_new * scale_log2 - P_OFFSET)
    m_old = tl.where(m_i == float("-inf"), float("-inf"), m_i * scale_log2 - P_OFFSET)
    alpha = tl.exp2(m_old - m_scaled)
    p = tl.exp2(s * scale_log2 - m_scaled[:, None])
    l_i = l_i * alpha + tl.sum(p, axis=1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _store_partial(o_part, lse_part, b, head0, split, m_i, l_i, acc, scale_log2,
                   num_splits, QLEN: tl.constexpr, GROUP: tl.constexpr,
                   HQ: tl.constexpr, D: tl.constexpr):
    rows = tl.arange(0, QLEN * GROUP)
    t = b * QLEN + rows // GROUP
    h = head0 + rows % GROUP
    # [tokens, q heads, splits, D]: a merge reads one contiguous run per head.
    part = (t * HQ + h) * num_splits + split
    has = l_i > 0
    o = acc / tl.where(has, l_i, 1.0)[:, None]
    lse = tl.where(
        has, m_i * scale_log2 + tl.log2(tl.where(has, l_i, 1.0)), float("-inf")
    )
    tl.store(o_part + part[:, None] * D + tl.arange(0, D)[None, :], o)
    tl.store(lse_part + part, lse)


@triton.jit
def _merge_head(o_part, lse_part, out, stride_ot, stride_oh, t, h, num_splits,
                HQ: tl.constexpr, D: tl.constexpr, SB: tl.constexpr):
    base = (t * HQ + h) * num_splits
    sb = tl.arange(0, SB)
    dims = tl.arange(0, D)
    m = float("-inf")
    acc = tl.zeros([D], tl.float32)
    wsum = 0.0
    # One pass: a block of SB splits rescales what the earlier blocks summed.
    for s0 in range(0, num_splits, SB):
        ok = (s0 + sb) < num_splits
        lse = tl.load(lse_part + base + s0 + sb, mask=ok, other=float("-inf"),
                      cache_modifier=".cg")
        o = tl.load(o_part + (base + s0 + sb)[:, None] * D + dims[None, :],
                    mask=ok[:, None], other=0.0, cache_modifier=".cg")
        m_new = tl.maximum(m, tl.max(lse, axis=0))
        m_ref = tl.where(m_new == float("-inf"), 0.0, m_new)
        alpha = tl.exp2(m - m_ref)
        w = tl.exp2(lse - m_ref)
        acc = acc * alpha + tl.sum(o * w[:, None], axis=0)
        wsum = wsum * alpha + tl.sum(w, axis=0)
        m = m_new
    res = acc / tl.maximum(wsum, 1e-30)
    tl.store(out + t * stride_ot + h * stride_oh + dims, res.to(out.dtype.element_ty))


@triton.jit
def _gqa_verify_split_kernel(
    q, k_cache, v_cache, page_table, seq_lens, o_part, lse_part,
    stride_qt, stride_qh, stride_ks, stride_kh, stride_vs, stride_vh, stride_pt,
    scale_log2, num_splits,
    WINDOW_LEFT: tl.constexpr, QLEN: tl.constexpr, GROUP: tl.constexpr,
    HQ: tl.constexpr, KV_PER_PROG: tl.constexpr, D: tl.constexpr,
    BLOCK_N: tl.constexpr, P_OFFSET: tl.constexpr, USE_PDL: tl.constexpr,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    kv_group = tl.program_id(0)
    b = tl.program_id(1)
    split = tl.program_id(2)
    rows = tl.arange(0, QLEN * GROUP)
    dims = tl.arange(0, D)
    seq_len = tl.load(seq_lens + b)
    # Query t sits at seq_len - QLEN + t and sees keys pos - WINDOW_LEFT .. pos.
    pos = seq_len - QLEN + rows // GROUP
    lo = 0
    if WINDOW_LEFT >= 0:
        lo = tl.maximum(seq_len - QLEN - WINDOW_LEFT, 0)
    blocks = tl.cdiv(tl.maximum(seq_len - lo, 0), BLOCK_N)
    per_split = tl.cdiv(blocks, num_splits) * BLOCK_N
    start = lo + split * per_split
    end = tl.minimum(start + per_split, seq_len)
    kvh0 = kv_group * KV_PER_PROG
    q_rows = q + (b * QLEN + rows // GROUP)[:, None] * stride_qt + dims[None, :]
    q0 = tl.load(q_rows + (kvh0 * GROUP + rows % GROUP)[:, None] * stride_qh)
    m0 = tl.full([QLEN * GROUP], float("-inf"), tl.float32)
    l0 = tl.zeros([QLEN * GROUP], tl.float32)
    a0 = tl.zeros([QLEN * GROUP, D], tl.float32)
    if KV_PER_PROG == 2:
        q1 = tl.load(q_rows + ((kvh0 + 1) * GROUP + rows % GROUP)[:, None] * stride_qh)
        m1 = tl.full([QLEN * GROUP], float("-inf"), tl.float32)
        l1 = tl.zeros([QLEN * GROUP], tl.float32)
        a1 = tl.zeros([QLEN * GROUP, D], tl.float32)
    # Keys every query sees: from the last query's window start to the first query.
    clear_lo = lo
    if WINDOW_LEFT >= 0:
        clear_lo = seq_len - 1 - WINDOW_LEFT
    clear_hi = seq_len - QLEN + 1
    pt_row = page_table + b * stride_pt
    slot_next = tl.load(pt_row + start + tl.arange(0, BLOCK_N),
                        mask=start + tl.arange(0, BLOCK_N) < end, other=0)
    for n0 in range(start, end, BLOCK_N):
        offs_n = n0 + tl.arange(0, BLOCK_N)
        n_ok = offs_n < end
        slot = slot_next.to(tl.int64)
        # The next tile's slot ids load while this tile computes.
        slot_next = tl.load(pt_row + offs_n + BLOCK_N, mask=offs_n + BLOCK_N < end,
                            other=0)
        need_mask = (n0 < clear_lo) | (n0 + BLOCK_N > clear_hi)
        kp = k_cache + slot[:, None] * stride_ks + kvh0 * stride_kh + dims[None, :]
        vp = v_cache + slot[:, None] * stride_vs + kvh0 * stride_vh + dims[None, :]
        m0, l0, a0 = _attend_tile(q0, kp, vp, n_ok, offs_n, pos, need_mask, m0, l0, a0,
                                  scale_log2, WINDOW_LEFT, P_OFFSET)
        if KV_PER_PROG == 2:
            m1, l1, a1 = _attend_tile(q1, kp + stride_kh, vp + stride_vh, n_ok, offs_n,
                                      pos, need_mask, m1, l1, a1, scale_log2,
                                      WINDOW_LEFT, P_OFFSET)
    _store_partial(o_part, lse_part, b, kvh0 * GROUP, split, m0, l0, a0, scale_log2,
                   num_splits, QLEN, GROUP, HQ, D)
    if KV_PER_PROG == 2:
        _store_partial(o_part, lse_part, b, (kvh0 + 1) * GROUP, split, m1, l1, a1,
                       scale_log2, num_splits, QLEN, GROUP, HQ, D)


@triton.jit
def _gqa_verify_merge_kernel(o_part, lse_part, out, stride_ot, stride_oh, num_splits,
                             HQ: tl.constexpr, D: tl.constexpr, SB: tl.constexpr,
                             USE_PDL: tl.constexpr):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    _merge_head(o_part, lse_part, out, stride_ot, stride_oh, tl.program_id(0),
                tl.program_id(1), num_splits, HQ, D, SB)


class GqaVerifyConfig(msgspec.Struct, frozen=True):
    block_n: int
    num_splits: int
    kv_per_prog: int
    num_warps: int
    num_stages: int

    def name(self) -> str:
        return (
            f"n{self.block_n}s{self.num_splits}h{self.kv_per_prog}w{self.num_warps}"
            f"st{self.num_stages}"
        )


_CONFIG_RE = re.compile(r"n(\d+)s(\d+)h(\d+)w(\d+)st(\d+)")


def parse_config(name: str) -> GqaVerifyConfig:
    bn, splits, kvp, warps, stages = _CONFIG_RE.fullmatch(name).groups()
    return GqaVerifyConfig(
        block_n=int(bn),
        num_splits=int(splits),
        kv_per_prog=int(kvp),
        num_warps=int(warps),
        num_stages=int(stages),
    )


# (q heads, kv heads, head dim, query tokens) of one rank -> {(window, batch): config},
# per device; measured with bench/gqa_verify_bench.py. A batch size without an entry
# takes the largest smaller one; shapes and devices without a table stay on FA3.
_BUILTIN: Dict[str, Dict[Tuple[int, int, int, int], Dict[Tuple[bool, int], str]]] = {
    # bench/gqa_verify_bench.py on one GPU of an 8xH200 node; the comment is the
    # speedup over FA3 there.
    "NVIDIA H200": {
        (16, 2, 64, 8): {
            (False, 1): "fa3",  # x1.00
            (False, 2): "fa3",  # x1.00
            (False, 3): "fa3",  # x1.00
            (False, 4): "fa3",  # x1.00
            (False, 6): "fa3",  # x1.00
            (False, 8): "fa3",  # x1.00
            (False, 12): "fa3",  # x1.00
            (False, 16): "fa3",  # x1.00
            (False, 24): "n64s11h1w4st3",  # x1.37
            (False, 26): "fa3",
            (False, 32): "fa3",  # x1.00
            (True, 1): "n64s33h1w4st2",  # x1.98
            (True, 2): "n128s17h1w4st2",  # x1.80
            (True, 3): "n128s17h1w4st4",  # x1.63
            (True, 4): "n128s17h1w4st2",  # x1.34
            (True, 6): "n64s11h1w4st3",  # x1.32
            (True, 8): "n128s16h1w4st4",  # x1.17
            (True, 12): "n64s11h1w4st3",  # x1.07
            # Not measured: 14 and 26-31 stay on FA3, as at the next measured size.
            (True, 14): "fa3",
            (True, 16): "fa3",  # x1.00
            (True, 24): "n64s11h1w4st3",  # x1.19
            (True, 26): "fa3",
            (True, 32): "fa3",  # x1.00
        },
    },
}

def _load_table(path: str):
    """``table`` rows of a gqa_verify_bench.py JSON: shape, window, batch, config."""
    with open(path) as f:
        rows = json.load(f)["table"]
    table: Dict[Tuple[int, int, int, int], Dict[Tuple[bool, int], str]] = {}
    for row in rows:
        shape = (row["q_heads"], row["kv_heads"], row["head_dim"], row["q_len"])
        table.setdefault(shape, {})[(row["window"], row["batch"])] = row["config"]
    return table


class GqaVerifyTable:
    """The configs this device runs the kernel with, keyed like ``_BUILTIN``."""

    def __init__(self, *, device: torch.device):
        self.entries: Dict[Tuple[int, int, int, int], Dict] = {}
        if not envs.SGLANG_OPT_GQA_VERIFY_ATTENTION.get():
            return
        if torch.cuda.get_device_capability(device) != (9, 0):
            return
        path = envs.SGLANG_TEST_GQA_VERIFY_CONFIGS.get()
        if path:
            try:
                self.entries = _load_table(path)
            except (OSError, KeyError, ValueError, TypeError) as e:
                logger.warning("gqa_verify: cannot read %s (%r); no table", path, e)
        else:
            name = torch.cuda.get_device_name(device)
            # A key matches the name or its first words ("NVIDIA H200 NVL").
            keys = [k for k in _BUILTIN if name == k or name.startswith(k + " ")]
            self.entries = _BUILTIN[max(keys, key=len)] if keys else {}
        if self.entries:
            logger.info("gqa_verify configs: %s", self.entries)

    def lookup(
        self, *, shape: Tuple[int, int, int, int], window: bool, batch: int
    ) -> Optional[GqaVerifyConfig]:
        by_batch = self.entries.get(shape)
        if not by_batch:
            return None
        keys = [b for (w, b) in by_batch if w == window and b <= batch]
        if not keys:
            return None
        name = by_batch[(window, max(keys))]
        return None if name == "fa3" else parse_config(name)


def gqa_verify_attention(
    *,
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    seq_lens: torch.Tensor,
    q_len: int,
    sm_scale: float,
    window_left: int,
    config: GqaVerifyConfig,
    out: Optional[torch.Tensor] = None,
    use_pdl: bool = True,
) -> torch.Tensor:
    """Causal attention of ``q_len`` tokens a request over their cached keys.

    ``q`` [batch * q_len, q heads, D]; ``k_cache`` / ``v_cache`` [slots, kv heads, D] of
    q's dtype; ``page_table`` [batch, >= seq len] slot ids; ``seq_lens`` [batch] keys
    including the verified tokens; ``window_left`` -1, or the keys a query sees before
    itself. Returns [batch * q_len, q heads, D] in q's dtype, bf16 for FP8 (or ``out``).
    """
    tokens, hq, d = q.shape
    hkv = k_cache.shape[1]
    batch = seq_lens.shape[0]
    if out is None:
        dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
        out = torch.empty((tokens, hq, d), dtype=dtype, device=q.device)
    splits = config.num_splits
    o_part = torch.empty((tokens, hq, splits, d), dtype=torch.float32, device=q.device)
    lse_part = torch.empty((tokens, hq, splits), dtype=torch.float32, device=q.device)
    pdl = {"launch_pdl": True} if use_pdl else {}
    _gqa_verify_split_kernel[(hkv // config.kv_per_prog, batch, splits)](
        q, k_cache, v_cache, page_table, seq_lens, o_part, lse_part,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1),
        v_cache.stride(0), v_cache.stride(1), page_table.stride(0),
        sm_scale * _LOG2E, splits,
        WINDOW_LEFT=window_left, QLEN=q_len, GROUP=hq // hkv, HQ=hq,
        KV_PER_PROG=config.kv_per_prog, D=d, BLOCK_N=config.block_n,
        P_OFFSET=_FP8_P_OFFSET if k_cache.dtype == torch.float8_e4m3fn else 0.0,
        USE_PDL=use_pdl, num_warps=config.num_warps, num_stages=config.num_stages,
        **pdl,
    )
    # Measured on H20: one block of all splits beats a loop up to 64 splits.
    merge_block = max(16, min(64, triton.next_power_of_2(splits)))
    _gqa_verify_merge_kernel[(tokens, hq)](
        o_part, lse_part, out, out.stride(0), out.stride(1), splits,
        HQ=hq, D=d, SB=merge_block, USE_PDL=use_pdl, num_warps=merge_block // 16,
        num_stages=1, **pdl,
    )
    return out
