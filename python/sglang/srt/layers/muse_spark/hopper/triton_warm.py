import logging

import torch
import triton

logger = logging.getLogger(__name__)
_COPY_CALLS = (
    *(((a,) * 3, o) for a in (3, 16) for o in (None, 2)),
    *(
        ((a,) * 3 + (b,) * 2, None)
        for a, b in ((3, 3), (3, 1), (1, 1), (16, 3), (16, 16))
    ),
)
_MOE_KEYS = (24, 48, 96, 1536, 3072, *(1 << i for i in range(13)))


def warm(scheduler) -> None:
    """Warm the kernel variants that Muse uses outside captured graphs before serving."""
    token_map = getattr(
        getattr(scheduler, "req_to_token_pool", None), "req_to_token", None
    )
    if token_map is None or not token_map.is_cuda:
        return
    from sglang.kernels.ops.activation.softcap import gathered_softcap_logits
    from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import (
        _triton_config,
    )
    from sglang.kernels.ops.memory.allocator import get_and_clear_swa_pages_kernel
    from sglang.kernels.ops.memory.common import write_req_to_token_pool_triton
    from sglang.kernels.ops.memory.small_copy import try_small_copy
    from sglang.kernels.ops.moe.muse_spark_routing_jit import _LARGE_BATCH_TOKENS
    from sglang.srt.layers.muse_spark.hopper import ulysses, verify_window, warm_rows
    from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts
    from sglang.srt.mem_cache.allocation import assign_req_to_token_pool
    from sglang.srt.models.muse_spark import MuseSpark1xAttention
    from sglang.srt.speculative.dflash_prompt_lookup import seen_kernel

    device, pool_width = token_map.device, token_map.shape[1]

    def zeros(shape, dtype=torch.int64):
        return torch.zeros(shape, dtype=dtype, device=device)

    request_limit = int(getattr(scheduler, "max_running_requests", 0) or 32)
    max_batch_size = triton.next_power_of_2(max(1, request_limit))
    i32, i64 = zeros(64, torch.int32), zeros(64)
    variants = 0
    try:
        for out in (i64[:32], i64[1:33]):
            for b in range(max_batch_size.bit_length()):
                assign_req_to_token_pool.warmup(
                    i64, i32, i32, i32, out, pool_width, 1 << b, grid=(1,)
                )
                variants += 1
            write_req_to_token_pool_triton.warmup(
                i32,
                i64,
                i64.to(torch.uint64),
                i64,
                i64,
                i64,
                out,
                pool_width,
                grid=(1,),
            )
            variants += 1
        for sz, off in _COPY_CALLS:
            try_small_copy(
                [zeros(k) for k in sz],
                [zeros(k + 1)[1:] if i == off else zeros(k) for i, k in enumerate(sz)],
            )
            variants += 1
        ps = int(getattr(scheduler, "page_size", 1) or 1)
        bo, pg, pr = triton.next_power_of_2(ps), zeros(4), zeros(4, torch.bool)
        for dt in (torch.int32, torch.int64):
            get_and_clear_swa_pages_kernel.warmup(
                zeros(4, dt),
                i64,
                pg,
                pr,
                pr,
                4,
                1,
                ps,
                False,
                max(1, 256 // bo),
                bo,
                grid=(1,),
            )
            variants += 1
        model = scheduler.tp_worker.model_runner.model
        mods = list(model.modules())
        with torch.inference_mode():
            for layer in mods:
                if isinstance(layer, MuseSpark1xBf16Experts) and layer.use_triton:
                    top, w, k = max(_MOE_KEYS), layer.gate_up_proj, layer.top_k
                    wd = w.device
                    ms = {m for c in _MOE_KEYS for m in (c, c + 1) if m <= top}
                    ms = sorted(ms | {top - 1}, reverse=True)
                    x = torch.zeros((top, w.shape[-1]), dtype=w.dtype, device=wd)
                    sc = torch.full((top, k), 1.0 / k, dtype=torch.float32, device=wd)
                    ids = torch.arange(top * k, device=wd, dtype=torch.int32)
                    ids = ids % layer.num_local_experts + layer.local_expert_offset
                    ids = ids.view(top, k)
                    pe = layer.post_expert_norm
                    for m in ms:
                        layer(x[:m], sc[:m], ids[:m].contiguous(), pe)
                    variants += len(ms)
                    break
            cp, mp = scheduler.chunked_prefill_size, scheduler.max_prefill_tokens
            tok = (max(cp or 0, mp or 0) - 1) | 1
            forms, pos = {}, zeros(tok + 1)
            for m in mods:
                if isinstance(m, MuseSpark1xAttention) and m._fused_qk_norm is not None:
                    forms.setdefault((m.rotary_emb is None, m.q_size, m.kv_size), m)
            for m in forms.values():
                w_qkv = m.q_size * (1 + m.use_o_gate) + 2 * m.kv_size
                qkv = zeros((tok, w_qkv), torch.bfloat16)
                for q_fp8 in (False, True):
                    m._split_qk_norm(pos[:tok], qkv, None, q_fp8)
                heads, seen = (m.q_size + m.kv_size) // m.head_dim, set()
                for r in range(1, tok + 1):
                    key = (_triton_config(r * heads), r * heads % 16 == 0)
                    if key not in seen:
                        seen.add(key)
                        m._split_qk_norm(pos[:r], qkv[:r])
            variants += len(forms)
            for q in {m.q_size for m in forms.values()}:
                ulysses.self_copy(
                    zeros((3, 2 * q), torch.bfloat16)[:, :q],
                    zeros((3, q), torch.bfloat16),
                )
                variants += 1
            if moe := next((m for m in mods if hasattr(m, "_routing_op")), None):
                ne = moe.gate.e_score_correction_bias.shape[0]
                logits = zeros((_LARGE_BATCH_TOKENS + 1, ne), torch.float32)
                moe._routing_op()(None, logits, moe.top_k, True, want_packed=True)
                variants += 1
                if moe.gate.weight.dtype == torch.float32:
                    rows = triton.cdiv(tok + 1, scheduler.tp_size)
                    x = zeros((rows, moe.gate.weight.shape[1]), torch.bfloat16)
                    for r in warm_rows(rows):
                        moe.gate.forward_split2(x[:r])
                        variants += 1
            lp = getattr(model, "logits_processor", None)
            head = getattr(model, "lm_head", None)
            if getattr(lp, "final_logit_softcapping", None) and hasattr(head, "weight"):
                w, tp = head.weight, scheduler.tp_size
                h = zeros((max_batch_size, w.shape[1]), w.dtype)
                for r in range(max_batch_size, 0, -1):
                    lp._compute_lm_head(h[:r], head)
                out = zeros((16, min(lp.vocab_size, tp * w.shape[0])), torch.float32)
                for r in (16, 3, 1):
                    g = zeros((tp, r, w.shape[0]), torch.float32)
                    gathered_softcap_logits(g, lp.final_logit_softcapping, out[:r])
                variants += max_batch_size + 3
            dw, vw = getattr(scheduler, "draft_worker", None), verify_window
            if (fkv := getattr(dw, "_fused_kv_helper", None)) is not None:
                w, st = fkv.flat_kv_weight_t, dict(vars(fkv))
                for c in (1, 3, 16):
                    fkv.materialize(
                        zeros((c, w.shape[0]), w.dtype), zeros(c), lambda *a: None
                    )
                vars(fkv).update(st)  # its workspace as it was
                variants += 3
            wl = max(getattr(m, "sliding_window_size", -1) for m in mods)
            if dw is not None and vw.TREE_ON and wl > -1:
                x, f = zeros(64, torch.float8_e4m3fn), zeros(64, torch.float32)
                for kb in (64, 128):
                    s = (wl + vw.TOKENS + kb - 1) // kb  # as _partials
                    for ps in (16, 17):
                        vw._attend.warmup(
                            x,
                            x,
                            x,
                            i32,
                            i32,
                            i32,
                            f,
                            f,
                            ps,
                            1.0,
                            wl,
                            128,
                            S=s,
                            KB=kb,
                            IS_TREE=True,
                            num_warps=4,
                            num_stages=1,
                            launch_pdl=True,
                            grid=(1,),
                        )
                for k in (1, 2):
                    seen_kernel.warmup(
                        i32,
                        i64,
                        i64[k:],
                        i32,
                        WIDTH=pool_width,
                        BITS=1 << 22,
                        grid=(1, 1),
                    )
                variants += 6
            if (wv := getattr(dw, "_wide", None)) is not None and wv.u < wv.w:
                from sglang.kernels.ops.speculative import dflash as fd

                for c in (wv.u, wv.w):
                    b = triton.next_power_of_2(c)
                    fd._dflash_accept_bonus_contig_kernel.warmup(
                        i64,
                        i64,
                        i32,
                        i32,
                        i64,
                        i64,
                        i64,
                        i64,
                        c,
                        c,
                        1,
                        1,
                        1,
                        wv.w,
                        1,
                        1,
                        c,
                        BLOCK_SIZE=b,
                        num_warps=fd._pick_num_warps(b),
                        grid=(1,),
                    )
                variants += 2
        torch.cuda.synchronize(device)
    except Exception as e:
        logger.warning("Triton warm-up stopped after %d variants: %r", variants, e)
        return
    logger.info(
        "Triton warm-up: %d kernel variants compiled (max_bs=%d).",
        variants,
        max_batch_size,
    )
