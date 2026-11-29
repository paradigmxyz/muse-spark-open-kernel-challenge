"""Muse Spark NVFP4 routed experts (W4A16), re-laid out once into one stage-major bank (moe_kernels) that every path
reads, by token count M:
  M <= 15                 vm    persistent kernel, a tile = 16 stage slices gathered by two 3-D TMA copies
  16 <= M <= 2048         vb    persistent kernel, contiguous stage loads (more builds above 384 and 1024)
  M > 2048                moe_prefill + moe_prefill.cu (the same bank); vb / grouped GEMM kernels when that is off
Numerics: per-expert global scales rounded to BF16 (Marlin parity), stock's post-expert gain tensor, gain-first post
norm. Memory: the bank replaces the native params (one copy)."""

from __future__ import annotations

import torch

H = 4096
I = 4096
_MAX_M = 65535  # the kernels pack token-tile starts in 16 bits


_K = []


def _kern():
    if not _K:
        from sglang.srt.layers.muse_spark_sm90 import moe_kernels as K

        _K.append(K)
    return _K[0]


class W4A16Experts:
    """One layer's local experts (32 at EP8) on the single stage-major bank."""

    def __init__(self, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, local_start: int):
        K = _kern()
        self.nl = int(w13.shape[0])
        self.ls = int(local_start)
        st = K.prepare({
            "w13": w13, "w13_sf": w13_sf, "w13_gs": w13_gs.to(torch.bfloat16).float().contiguous(),
            "w2": w2, "w2_sf": w2_sf, "w2_gs": w2_gs.to(torch.bfloat16).float().contiguous(),
            "post_norm_gain": torch.ones(H, dtype=torch.bfloat16, device=w13.device),
        })
        if not ("vmA" in st and "vbA" in st):
            raise RuntimeError("moe_layer: normalized-scale paths unavailable for this layer (zero/NaN block scales)")
        st["bank_base"] = 0  # the bank holds only this rank's experts; ls stays the routing offset
        self.st = st
        # the bank as eplb (whole-slot exchange, in place) and moe_prefill (prefill) address it: dim 0 = local expert
        self.w13, self.s13, self.w2, self.s2 = st["w13"], st["s13"], st["w2"], st["s2"]
        self.gs13, self.gs2 = st["gs13"], st["gs2"]

    def forward(self, x, topk_weights, topk_ids, norm_w, eps: float, weight_first: bool):
        M = x.shape[0]
        if M == 0:
            return x.new_zeros((0, H))
        if getattr(self, "ws_ok", False):
            from sglang.srt.layers.muse_spark_sm90 import moe_prefill

            if moe_prefill.threshold() and M >= moe_prefill.threshold():
                if M > 32768:
                    return torch.cat([self.forward(x[i:i + 32768], topk_weights[i:i + 32768], topk_ids[i:i + 32768],
                                                   norm_w, eps, weight_first) for i in range(0, M, 32768)])
                return moe_prefill.forward(self, x, topk_weights, topk_ids, norm_w, eps, weight_first)
        if M > _MAX_M:
            return torch.cat([self.forward(x[i:i + _MAX_M], topk_weights[i:i + _MAX_M], topk_ids[i:i + _MAX_M],
                                           norm_w, eps, weight_first) for i in range(0, M, _MAX_M)])
        K = _kern()
        assert weight_first and abs(eps - K.POST_NORM_EPS) < 1e-15, "moe_layer: gain-first post norm, eps 1e-8"
        self.st["pnw"] = norm_w if norm_w.is_contiguous() else norm_w.contiguous()
        data = {"hidden_states": x, "topk_ids": topk_ids, "topk_weights": topk_weights,
                "config": {"local_start": self.ls, "local_count": self.nl}}
        return K.forward(data, self.st)


__all__ = ["W4A16Experts"]
