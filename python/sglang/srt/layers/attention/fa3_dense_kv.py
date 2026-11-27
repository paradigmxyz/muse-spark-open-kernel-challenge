"""Full-layer FA3 calls of long extends on a dense copy of their keys."""

import torch

from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
from sglang.kernels.ops.kvcache.dense_kv_rows import dense_kv_rows
from sglang.srt.model_executor.forward_batch_info import ForwardMode


def _pow2(w: int) -> bool:
    return w & (w - 1) == 0  # dense_kv_rows's tl.arange(0, W) needs a power of two


def warm_dense_kv(device, kv_heads: int, head_dim: int, dtype: torch.dtype) -> None:
    w = kv_heads * head_dim * torch.empty((), dtype=dtype).element_size() // 8
    if _pow2(w):
        buf = torch.zeros((16, w), dtype=torch.int64, device=device)
        slots = torch.arange(16, device=device)
        dense_kv_rows(buf, buf, buf, buf, slots)


def dense_kv_call(be, fb, fa3):
    """Wrap fa3 to read a dense key copy on extends of at most three requests and 8,192 rows."""

    def call(**kw):
        seqlens = kw["cache_seqlens"]
        if not (
            be.fa_impl_ver == 3
            # _rows reads the pool as dense rows; a strided per-layer view would be read wrong
            and kw["k_cache"].is_contiguous()
            and kw["v_cache"].is_contiguous()
            and fb.forward_mode == ForwardMode.EXTEND
            # checked bit-equal to the paged call at up to three requests
            and fb.batch_size <= 3
            and fb.extend_num_tokens >= 8192
            and kw["causal"]
            and tuple(kw["window_size"]) == (-1, -1)
            and kw["cu_seqlens_k_new"] is not None
            and be.forward_metadata is not be.full_cg_prefill_metadata
            and _pow2(kw["k_cache"][0, 0].numel() * kw["k_cache"].element_size() // 8)
        ):
            return fa3(**kw)
        if getattr(be, "_dense", (None,))[0] is not seqlens:
            n = fb.seq_lens_sum
            req = torch.repeat_interleave(
                torch.arange(seqlens.shape[0], device=seqlens.device),
                seqlens,
                output_size=n,
            )
            pos = torch.arange(n, device=seqlens.device) - kw["cu_seqlens_k_new"][req]
            p = be.page_size
            be._dense = (seqlens, kw["page_table"][req, pos // p].long() * p + pos % p)
        slots = be._dense[1]
        kc, vc = kw.pop("k_cache"), kw.pop("v_cache")
        k = kc.new_empty((slots.shape[0], *kc.shape[2:]))
        v = vc.new_empty(k.shape)
        dense_kv_rows(kc, vc, k, v, slots)
        del kw["page_table"], kw["cache_seqlens"]
        if seqlens.shape[0] == 1 and not kw["return_softmax_lse"]:
            # Batch form (Varlen off) on real rows only: its causal diagonal follows q's length.
            n = fb.extend_num_tokens
            q, out = kw.pop("q"), kw.pop("out")
            if out is None:
                fp8 = q.dtype == torch.float8_e4m3fn
                out = q.new_empty(
                    (*q.shape[:2], v.shape[-1]),
                    dtype=torch.bfloat16 if fp8 else q.dtype,
                )
            del kw["cu_seqlens_q"], kw["cu_seqlens_k_new"], kw["max_seqlen_q"]
            flash_attn_varlen_func(
                q=q[:n].unsqueeze(0),
                k=k.unsqueeze(0),
                v=v.unsqueeze(0),
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=n,
                max_seqlen_k=k.shape[0],
                out=out[:n].unsqueeze(0),
                **kw,
            )
            return out
        return flash_attn_varlen_func(
            k=k,
            v=v,
            cu_seqlens_k=kw.pop("cu_seqlens_k_new"),
            max_seqlen_k=be.forward_metadata.max_seq_len_k,
            **kw,
        )

    return call
