"""FA3 split counts that fill whole rounds of the SMs."""

import logging
from types import SimpleNamespace

import torch

from sglang.kernels.ops.attention.fa3_whole_rounds_plan import whole_rounds

logger = logging.getLogger(__name__)
# FA3's E4M3 tiles at a head of 64: rows, keys, an item's fixed time in tiles, most rounds
TILES = ((64, 128, 2, 2), (192, 160, 5, 13))


def split_cap(total_rows, max_rows, q_per_kv, kv_heads, sms):
    """Return (cap, tile rows, tile keys, fixed tiles, most rounds)."""
    m, n, fixed, rounds = TILES[max_rows * q_per_kv > 64]
    work = kv_heads * -(-total_rows * q_per_kv // m)
    return min(128, 2 * rounds * sms // work, 16384 // total_rows), m, n, fixed, rounds


def plan(be, layer, kw):
    """Extra arguments for a paged FA3 call, made once a forward."""
    q, kc, seqlens = kw["q"], kw["k_cache"], kw["cache_seqlens"]
    h, hk, b = layer.tp_q_head_num, layer.tp_k_head_num, seqlens.shape[0]
    if not (
        be.num_splits == 0
        and be.fa_impl_ver == 3
        and be._get_scheduler_metadata
        and not be._disable_scheduler_metadata_precompute
        and kw["causal"]
        and not layer.is_cross_attention
        and layer.head_dim == 64
        and q.dtype == kc.dtype == torch.float8_e4m3fn
    ):
        return {}
    st = be.__dict__.get("_rounds")
    if st is None:
        sms = torch.cuda.get_device_properties(be.device).multi_processor_count
        st = be._rounds = SimpleNamespace(layer=None, plan={}, sms=sms)
        logger.info("FA3 whole rounds on, %d SMs", sms)
    max_q, cu_q = kw["max_seqlen_q"], kw["cu_seqlens_q"]
    cap, m, n, fixed, rounds = split_cap(q.shape[0], max_q, h // hk, hk, st.sms)
    window = tuple(kw["window_size"])
    # one verify request has no unequal lengths and FA3's own count fills the SMs
    written = (
        window == (-1, -1)
        and kw["cu_seqlens_k_new"] is not None
        and cap >= 2
        # at one row FA3 drops causal and its tensor has three sections, not four
        and max_q > 1
        and not (b == 1 and m == 64)
    )
    # FA3's own tensor only where q's rows are requests x the longest request
    if not written and (q.shape[0] != b * max_q or (m != 64 and window == (-1, -1))):
        return {}
    # a forward starts at its lowest layer id; a ride pass calls twice a layer
    if st.layer is None or layer.layer_id < st.layer:
        st.plan = {}
    st.layer = layer.layer_id
    key = (window, seqlens.data_ptr(), b)
    made = st.plan.get(key)
    if made is None:
        span = kw["page_table"].shape[1] * be.page_size
        meta = be._get_scheduler_metadata(
            batch_size=b,
            max_seqlen_q=max_q,
            max_seqlen_k=span,
            num_heads=h,
            num_heads_k=hk,
            headdim=64,
            cache_seqlens=seqlens,
            qkv_dtype=kc.dtype,
            cu_seqlens_q=cu_q,
            page_size=be.page_size,
            causal=True,
            window_size=window,
            has_softcap=layer.logit_cap > 0,
            num_splits=cap if written else 0,
        )
        made = (seqlens, {"scheduler_metadata": meta})
        if written:
            top = -(-span // n)
            meta = made[1]["scheduler_metadata"] = whole_rounds(
                meta, seqlens, cu_q, top, cap, m, n, fixed, h // hk, hk, st.sms, rounds
            )
            eager = not torch.cuda.is_current_stream_capturing()
            if eager and int(meta[:b].max()) < 2:
                made = (seqlens, {"num_splits": 1})
            else:
                made[1]["num_splits"] = cap
        st.plan[key] = made
    return made[1]


def whole_rounds_call(be, layer, fa3):
    return lambda **kw: fa3(**{**kw, **plan(be, layer, kw)})
