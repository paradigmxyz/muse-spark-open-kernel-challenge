import torch


def _setup(dev, hidden, top_k):
    from sglang.srt.layers.muse_spark.hopper.sp import hopper_sp
    from sglang.srt.runtime_context import get_parallel

    g, sp = get_parallel().tp_group, hopper_sp()
    if (st := sp.m1) is not False:
        return st
    if torch.cuda.is_current_stream_capturing():
        return None
    from sglang.srt.layers.muse_spark.hopper.ext_coll import mc_alloc, symm_ok

    st = None
    if symm_ok():
        gn, w = g.device_group.group_name, g.world_size
        rows_per_rank = (sp.max_tokens + w - 1) // w
        rows = rows_per_rank * top_k
        bufs, tabs = [], []
        for _ in range(2):
            s = mc_alloc(gn, dev, rows, hidden, dtype=torch.bfloat16)
            if not (ep := s and mc_alloc(gn, dev, 16, dtype=torch.int32)):
                break
            ep[0].zero_()
            bufs.append((s[0], ep[0], int(ep[1].multicast_ptr)))
            tabs.append(
                torch.tensor(list(s[1].buffer_ptrs), dtype=torch.int64, device=dev)
            )
        if len(bufs) == 2:
            torch.cuda.synchronize()
            torch.distributed.barrier(group=g.cpu_group)
            sms = torch.cuda.get_device_properties(dev).multi_processor_count
            st = (bufs, tabs, w * sms, g.rank_in_group, w, rows)
    sp.m1 = st
    return st


def rs_slot(layer, tokens, dev):
    from sglang.srt.runtime_context import get_forward

    if (
        not getattr(get_forward(), "sp_active", False)
        or getattr(layer, "_post_expert_norm_weight", None) is None
        or (st := _setup(dev, layer.hidden_size, layer.top_k)) is None
    ):
        return None
    bufs, tabs, want, rank, w, rows = st
    n = tokens // w * layer.top_k
    if tokens % w or n > rows:
        return None
    # The next SP gather depends on every peer's m1_recv. Muse layers 1-60 also
    # alternate slots. The last receive CTA clears its slot's epoch (pg.cuh).
    p = getattr(layer, "_hopper_layer_idx", 0) & 1
    s, e, emc = bufs[p]
    return s[:n], tabs[p], e, emc, want, rank


def rs_receive(layer, m, scores, rounds=1):
    from sglang.srt.layers.muse_spark.hopper import cuda_ext

    rows, _, e, _, want, rank = m
    S = rows.shape[0] // layer.top_k
    out = rows.new_empty((S, rows.shape[1]))
    cuda_ext.pg_rs_ext(False).m1_recv(
        rows,
        scores[rank * S : (rank + 1) * S].float().contiguous(),
        layer._post_expert_norm_weight,
        out,
        float(layer._post_expert_norm_eps),
        int(bool(layer._post_expert_norm_weight_first)),
        e.data_ptr(),
        want * rounds,
    )
    layer._hopper_m1rs_shard = True
    return out
