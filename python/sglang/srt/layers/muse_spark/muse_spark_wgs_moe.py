# Muse Spark Open NVFP4 routed experts on Hopper: SGLang integration of the WGS kernel and the prefill MoE.
#
# Adapted by Patrick White and Claude (Anthropic), 2026-11, from keell0renz/muse-open-kernel-challenge
# kernels/muse_moe_w4a16.py (commit 890809c), Apache-2.0, which builds on alygg77/okc-muse-spark-kernels
# kernels/muse_moe_w4a16.py (commit 6cae49a) and vjeux/okc-2026 (commit f35a41e).
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e),
# licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Licensed under the Apache License 2.0.
"""SGLang integration of Muse Spark Open's Hopper NVFP4 routed experts (SGLang's Marlin path, replaced): the switch,
the static checks, the weight copy and per-device scratch the kernels run on, and the per-call dispatch between the WGS
kernel (decode / verify / small batches) and the persistent grouped MoE (prefill batches) on the SAME weight copy.
The callable kernels live in sglang.kernels.ops.moe.muse_spark_wgs_moe / muse_spark_prefill_moe.

For the local experts of this EP rank (topk_ids are global ids; experts [lo, lo + n) live here) this computes
MuseSpark1xFp4Experts._forward_marlin after the pre-expert norm, before the expert all-reduce. The global scales are
taken as Marlin takes them (w13: the gate column, rounded to BF16; w2 as is, rounded to BF16), so both kernels multiply
by Marlin's effective weights. The WGS kernel rounds where Marlin rounds; the prefill kernel keeps FP32 through the
global scale and rounds once, so its outputs are at least as precise as Marlin's but not bit-identical.
"""

import logging

import torch

from sglang.kernels.ops.moe import muse_spark_prefill_moe as prefill_moe
from sglang.kernels.ops.moe import muse_spark_wgs_moe as wgs_moe

logger = logging.getLogger(__name__)

# From this many tokens the persistent prefill MoE (same weight copy) serves the batch.
PF_MIN_TOKENS = 1024
# The prefill MoE's planner gives each local expert one lane of a warp: its routing tables are 32 wide, and it serves
# layers with exactly that many local experts per rank. Other expert counts use the WGS kernel at every batch size.
PF_LOCAL_EXPERTS = 32

_SCRATCH = {}
_PREFILL_WARM = set()


def _device_key(dev):
    return dev.index if dev.index is not None else torch.cuda.current_device()


def _scratch(dev):
    """One scratch per device, shared by every MoE layer: launches are serialized on the compute stream and each
    launch restores the scratch invariants (counters, inter sentinel) the next one expects."""
    key = _device_key(dev)
    if key not in _SCRATCH:
        _SCRATCH[key] = wgs_moe.make_scratch(dev)
    return _SCRATCH[key]


def post_norm_weight_exact(effective_weight) -> bool:
    """Whether the kernels reproduce this post-expert norm multiplier exactly. They form 1 + w' in FP32 from
    w' = bf16(effective_weight - 1), which equals the BF16 multiplier only where BF16 also holds effective_weight - 1
    exactly (every value in [0.5, 256), not every value outside it)."""
    eff = effective_weight.to(torch.bfloat16).float()
    return torch.equal(1.0 + (eff - 1.0).to(torch.bfloat16).float(), eff)


def enabled():
    from sglang.srt.environ import envs

    return envs.SGLANG_ENABLE_MUSE_SPARK_HOPPER_MOE.get()


def supported(device, hidden, intermediate, num_local, top_k):
    return (
        enabled()
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability(device) == (9, 0)
        and hidden == wgs_moe.HIDDEN
        and intermediate == wgs_moe.HIDDEN
        and 0 < num_local <= 32
        and top_k == wgs_moe.TOP_K
    )


class MuseSparkWgsExperts:
    """The local experts of one MoE layer in the WGS layout, plus the call that runs them."""

    @classmethod
    def create(cls, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, lo):
        """The layer's experts repacked for the kernels, or None when a block scale is outside the range they decode
        exactly (the caller keeps its own path then)."""
        packed = wgs_moe.repack(w13, w13_sf, w2, w2_sf)
        if packed is None:
            return None
        return cls(packed, w13_gs, w2_gs, lo, n=w13.shape[0], dev=w13.device)

    def __init__(self, packed, w13_gs, w2_gs, lo, n, dev):
        self.n, self.lo, self.dev = n, int(lo), dev
        self.w13, self.w2, self.sc6 = packed
        # Global scales as Marlin sees them: rounded to BF16 (nvfp4_marlin_process_global_scale takes the
        # params dtype), w13 already collapsed to its gate column by the caller.
        self.gs13 = w13_gs.to(torch.bfloat16).float().contiguous()
        self.gs2 = w2_gs.to(torch.bfloat16).float().contiguous()
        self.normw = torch.zeros(wgs_moe.HIDDEN, dtype=torch.bfloat16, device=dev)
        self.grid = torch.cuda.get_device_properties(dev).multi_processor_count
        # Build the extension and the shared scratch NOW (eager, at load): a first call inside CUDA-graph capture
        # would only RECORD the scratch zero-fill, and SGLang captures prefill graphs as well as decode/verify.
        wgs_moe.build(self.sc6)
        _scratch(dev)
        # prefill batches: the persistent grouped kernel reads these same WGS blocks (plain or SC6 scales)
        self.pf = self.n == PF_LOCAL_EXPERTS
        if self.pf:
            self._warm_prefill()
            torch.cuda.empty_cache()

    @torch.no_grad()
    def set_post_norm_weight(self, effective_weight):
        """effective_weight: the post-expert norm multiplier (1 + w, in BF16). The kernel forms 1 + w in FP32, so hand
        it w' = bf16(1 + w) - 1; post_norm_weight_exact() (checked before the repack) makes 1 + w' bit-identical to it."""
        if not post_norm_weight_exact(effective_weight):
            raise ValueError(
                "WGS MoE: the post-expert norm weight is not exactly representable; "
                "wgs_post_norm_supported() should have kept Marlin for this layer"
            )
        eff = effective_weight.to(torch.bfloat16).float()
        self.normw.copy_((eff - 1.0).to(torch.bfloat16))

    def _run(self, x, ids, tw):
        return wgs_moe.run(
            x,
            ids,
            tw,
            self.w13,
            self.w2,
            self.gs13,
            self.gs2,
            self.normw,
            _scratch(x.device),
            self.lo,
            self.n,
            self.grid,
            self.sc6,
        )

    def _run_prefill(self, x, ids, tw):
        return prefill_moe.run(
            x,
            ids,
            tw,
            self.w13,
            self.w2,
            self.gs13,
            self.gs2,
            self.normw,
            self.lo,
            self.n,
            self.grid,
            self.sc6,
        )

    def _warm_prefill(self):
        """Build the prefill extension and JIT its combine once per (device, scale layout), eagerly at load (never
        first inside a graph capture)."""
        key = (_device_key(self.dev), self.sc6)
        if key in _PREFILL_WARM:
            return
        T, dev = 1024, self.dev
        t = torch.arange(T, device=dev, dtype=torch.int32)[:, None]
        k = torch.arange(wgs_moe.TOP_K, device=dev, dtype=torch.int32)[None, :]
        ids = (self.lo + (t + 4 * k) % self.n).to(torch.int32).contiguous()
        self._run_prefill(
            torch.zeros((T, wgs_moe.HIDDEN), dtype=torch.bfloat16, device=dev),
            ids,
            torch.full((T, wgs_moe.TOP_K), 0.125, dtype=torch.float32, device=dev),
        )
        torch.cuda.synchronize()
        _PREFILL_WARM.add(key)
        logger.info(
            "Muse Spark persistent prefill MoE armed on %s (scales: %s)",
            dev,
            "sc6" if self.sc6 else "plain",
        )

    def __call__(self, x, topk_ids, topk_weights):
        x = x.contiguous()
        M = x.shape[0]
        ids = topk_ids.to(torch.int32).contiguous()
        if ids.data_ptr() & 15:
            ids = ids.clone()
        tw = topk_weights.to(torch.float32).contiguous()
        if self.pf and M >= PF_MIN_TOKENS:
            return self._run_prefill(x, ids, tw)
        return self._run(x, ids, tw)
