"""Untimed startup qualification of XE; never imported by a graph-captured forward."""

import torch


def _graph_us(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        fn()
    samples = []
    for _ in range(3):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record(stream)
        with torch.cuda.stream(stream):
            for _ in range(16):
                graph.replay()
        end.record(stream)
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 16)
    return sorted(samples)[1]


def qualify(mod, cfg, dev, *, batches=(1, 2, 4, 8, 16, 32), strides=(128, 256, 16384),
            lengths=(0, 1, 37, 2040, 2047, 2048, 2049, 5000)):
    """Compare real stock primitives on short contexts, window edges, shared prefixes, mixed lengths and strided     physical pools."""
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
    from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
    from sglang.kernels.ops.attention.muse_spark_verify import _host as h
    from sglang.kernels.ops.layernorm.muse_spark_norm_gate import FusedRMSNormGate
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
    from sglang.srt.mem_cache.memory_pool import store_cache

    fp8 = torch.float8_e4m3fn
    g = torch.Generator(device=dev).manual_seed(5353)
    norm = FusedQKNorm(head_dim=64, num_q_heads=16, num_kv_heads=2, eps=1e-5)
    gate = FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=1e-5, has_weight=False), True, 64)
    angles = torch.arange(16384, device=dev, dtype=torch.float32)[:, None] / (
        500000.0 ** (torch.arange(0, 64, 2, device=dev, dtype=torch.float32)[None] / 64))
    cs = torch.cat((angles.cos(), angles.sin()), dim=-1).contiguous()
    ones = torch.ones((), dtype=torch.float32, device=dev)
    worst_x = worst_s = 0.0
    kv_diff = 0
    allowed, reports = set(), []
    for B in batches:
        good, ratios, batch_kv = True, [], 0
        try:
            for stride in strides:
                rows, width, T = 8193 + 8 * B, 8192, 8 * B
                raw = torch.zeros((2, rows, stride), dtype=fp8, device=dev)
                kr, vr = raw[0, :, :128].view(rows, 2, 64), raw[1, :, :128].view(rows, 2, 64)
                kr.copy_((torch.randn(kr.shape, generator=g, device=dev) * 0.5).to(fp8))
                vr.copy_(torch.randn(vr.shape, generator=g, device=dev).to(fp8))
                kr[0].zero_(); vr[0].zero_()
                xraw = raw.clone()
                kx, vx = xraw[0, :, :128].view(rows, 2, 64), xraw[1, :, :128].view(rows, 2, 64)
                cu = torch.arange(B + 1, dtype=torch.int32, device=dev) * 8
                for s in lengths:
                    qkv = torch.randn((T, 2304), generator=g, device=dev).to(torch.bfloat16)
                    loc = torch.arange(8193, rows, device=dev, dtype=torch.int64)
                    seq = torch.arange(B, device=dev, dtype=torch.int32 if stride == 128 else torch.int64) % 3 + s
                    if s == 0:
                        seq[-1] = 0; loc[-8:] = 0; qkv[-8:] = 0
                    positions = (seq.long()[:, None] + torch.arange(8, device=dev)).flatten()
                    pt = torch.randint(1, 8193, (B, width), generator=g, device=dev, dtype=torch.int32)
                    pt.masked_fill_(torch.arange(width, device=dev)[None] < (seq - 2047)[:, None], 0)
                    pt.scatter_(1, seq.long()[:, None] + torch.arange(8, device=dev), loc.view(B, 8).int())
                    lens = (seq + 8).int()
                    data = dict(config=dict(cfg, batch=B), qkv=qkv.view(B, 8, 2304), positions=positions,
                                cos_sin_cache=cs, cache_loc=loc, seq_lens=seq, k_cache=kx.view(rows, 1, 2, 64),
                                v_cache=vx.view(rows, 1, 2, 64), k_scale=ones, v_scale=ones, page_table=pt)

                    def stock(ns=0):
                        q, k = norm(qkv, positions, cs)
                        store_cache(k.to(fp8).view(T, 128), qkv[:, 1152:1280].to(fp8), kr.view(rows, 128),
                                    vr.view(rows, 128), loc, row_bytes=128, v_row_bytes=128, size_limit=rows)
                        o = flash_attn_with_kvcache(
                            q=q.to(fp8).view(T, 16, 64), k_cache=kr.view(rows, 1, 2, 64),
                            v_cache=vr.view(rows, 1, 2, 64), page_table=pt, cache_seqlens=lens,
                            cu_seqlens_q=cu, max_seqlen_q=8, softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
                            causal=True, window_size=(cfg["window"] - 1, 0), num_splits=ns, ver=3)
                        return gate((o[0] if isinstance(o, tuple) else o).view(T, 1024), qkv[:, 1280:])

                    ref, ref1 = stock(), stock(1)
                    out = h._xe_kernel_fn(data, mod).view(T, 1024)
                    torch.cuda.synchronize(dev)
                    diff = int((xraw.view(torch.uint8) != raw.view(torch.uint8)).sum())
                    batch_kv += diff
                    ex, es = h._rel_l2(out, ref), h._rel_l2(ref1, ref)
                    worst_x, worst_s, kv_diff = max(worst_x, ex), max(worst_s, es), max(kv_diff, diff)
                    good = good and ex <= max(2e-2, 4 * es) and batch_kv <= 16
                    if s in (37, 5000) and good:
                        ratios.append(_graph_us(stock) / _graph_us(lambda: h._xe_kernel_fn(data, mod)))
            from sglang.srt.utils.muse_stack import allowed as stack_allowed
            if good and ratios and min(ratios) >= (1.02 if stack_allowed("dec") else 1.2):
                allowed.add(B)
            reports.append(f"{B}:{min(ratios, default=0):.2f}{'' if good else '!'}")
        except Exception as e:
            reports.append(f"{B}:{type(e).__name__}")
    mod.batches = frozenset(allowed)
    mod.qualification = "use=" + ",".join(map(str, sorted(allowed))) + " speed=" + ",".join(reports) + f" err={worst_x:.1e}/{worst_s:.1e} kv={kv_diff}"
    return bool(allowed), worst_x, worst_s, kv_diff
