# Muse gen (#6, T3 + T2 per t5_box/GEN_ASSERT_SPEC.md, Nov 18): the boot probe / gate / pack constants derived from the config.
# On the judged config (mrr 32, --cuda-graph-max-bs-prefill 2048) derive() == TODAY exactly; any exception -> TODAY (fail-safe).
TODAY = dict(cap=16, legs=(0, 3, 16), pack=4, rows=753, ab=(779, 999), filt=512, rows_cap=2048)
SPLIT = 512  # the eager / graph split: a later turn above it replays a captured prefill bucket


def derive(mrr, pmax, P, D):
    P = sorted(int(b) for b in P if b <= pmax)
    cap = max(int(d) for d in D if d <= max(1, mrr // 2))  # the largest captured decode batch <= half the running cap
    b0 = min(b for b in P if b >= 3 * SPLIT // 2)  # the probe rows' buckets: the first >= 1.5 x split, and the first >= 4/3 of it
    b1 = next((b for b in P if b >= b0 * 4 / 3), None)
    nxt = P[P.index(b0) + 1]
    return dict(cap=cap, legs=(0, max(1, cap * 3 // 16), cap) if cap >= 2 else (0, cap), pack=max(1, cap // 4),
                rows=b0 - 15, ab=(nxt - 53, b1 - 25 if b1 else nxt - 25), filt=SPLIT, rows_cap=int(pmax))  # pads below buckets


def derive_safe(mrr, pmax, P, D):
    try:
        return derive(mrr, pmax, P, D), "derived"
    except Exception as e:  # noqa: BLE001 - fail-safe: today's constants, never a raise at boot
        return dict(TODAY), f"fallback {type(e).__name__}"


def from_bags():  # the in-effect values from this process's published config bags (no global server_args in this tree)
    try:
        from sglang.srt.arg_groups import cuda_graph_hook as h
        from sglang.srt.runtime_context import get_exec, get_schedule, get_server_args
        cg, mrr = get_exec().graph.cuda_graph_config, int(get_schedule().max_running_requests)
        pmax = int(cg.prefill.max_bs or (max(cg.prefill.bs) if cg.prefill.bs else 2048))  # 2048 = cuda_graph_hook's documented default
        P = list(cg.prefill.bs or h.generate_prefill_cuda_graph_batch_sizes(pmax))
        D = list(cg.decode.bs or h.generate_decode_cuda_graph_batch_sizes(get_server_args(), int(cg.decode.max_bs or mrr)))
    except Exception as e:  # noqa: BLE001 - fail-safe: today's constants
        return dict(TODAY), f"fallback {type(e).__name__}"
    return derive_safe(mrr, pmax, P, D)


def line(G, src):
    j = lambda v: "/".join(map(str, v))  # noqa: E731
    return (f"cap={G['cap']} legs={j(G['legs'])} pack={G['pack']} rows={G['rows']} ab={j(G['ab'])} "
            f"cap_rows={G['rows_cap']} src={src}")
