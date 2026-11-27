"""Per-layer state for the H200 FP4 MoE fast path; stock Marlin is the fallback."""

import hashlib
import threading
import weakref

import torch

from sglang.srt.layers.moe.okc_muse.kernel import (
    CFGS, WCFGS, CUDA_SRC, CPP_SRC, FUNCTIONS, SS_SLOTS,
)
from sglang.srt.layers.moe.okc_muse.layout import (
    prepare_native_experts, verify_repack,
)

_EXTENSION = None
_LOCK = threading.Lock()
_BANK_LOCK = threading.Lock()
_RESIDENT_BANKS = 0
# Each bank holds ~0.84 GiB of losslessly repacked NVFP4 weights. The loader
# releases that layer's Marlin copy once the bank validates, so a bank costs
# no extra weight memory and every MoE layer can take one.
_MAX_RESIDENT_BANKS = 64
# Token counts with dedicated scratch and startup validation. 1024 serves
# prefill chunks: each call streams the layer's expert weights once, so
# larger pieces cut weight traffic and give the wgmma path N=32 tiles.
BUCKETS = (8, 32, 128, 256, 1024)
# Routed experts of all layers run serially on the model's main stream, so one
# scratch tuple per device serves every layer (graphs replay serially too).
_SHARED_WORKSPACES = {}


def _claim_bank_slot():
    global _RESIDENT_BANKS
    with _BANK_LOCK:
        if _RESIDENT_BANKS >= _MAX_RESIDENT_BANKS:
            return False
        _RESIDENT_BANKS += 1
        return True


def _release_bank_slot():
    global _RESIDENT_BANKS
    with _BANK_LOCK:
        _RESIDENT_BANKS -= 1


def _extension():
    global _EXTENSION
    with _LOCK:
        if _EXTENSION is None:
            from torch.utils.cpp_extension import load_inline
            tag = hashlib.sha256((CUDA_SRC + CPP_SRC).encode()).hexdigest()[:12]
            _EXTENSION = load_inline(
                f"sglang_muse_moe_{tag}",
                cpp_sources=CPP_SRC,
                cuda_sources=CUDA_SRC,
                functions=FUNCTIONS,
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
                                   "--expt-relaxed-constexpr"],
                extra_cflags=["-O3"],
            )
    return _EXTENSION


class FastMoe:
    def __init__(self, w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, start):
        self.start = start
        self.count = w13.shape[0]
        if self.count != 32 or w13.shape[1:] != (8192, 2048) or w2.shape[1:] != (4096, 2048):
            raise ValueError("unsupported expert partition shape")
        if not torch.cuda.get_device_capability(w13.device) == (9, 0):
            raise ValueError("persistent MoE requires SM90")
        if not _claim_bank_slot():
            raise ValueError("fast MoE bank memory budget exhausted")
        self._slot_finalizer = weakref.finalize(self, _release_bank_slot)
        try:
            self.banks, self.gs13, self.gs2 = prepare_native_experts(
                w13, w13_sf, w13_gs, w2, w2_sf, w2_gs, layouts=(1,),
            )
            verify_repack(self.banks, w13, w13_sf, w2, w2_sf)
            self.module = _extension()
            self.workspaces = {}
            self.norm_weight = None
            self.eps = None
        except BaseException:
            self.release_slot()
            raise

    def release_slot(self):
        # Also called when optional norm validation fails after construction.
        self._slot_finalizer()

    def bind_norm(self, norm):
        # Original kernel multiplies (1 + raw weight) INSIDE RMSNorm. Do not
        # synthesize a BF16 "effective - 1" (it loses the checkpoint bits).
        from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNormWithInputScale
        if (not isinstance(norm, MuseSpark1xRMSNormWithInputScale)
                or not norm.zero_centered_gamma or norm.gain_center != 1.0
                or norm.weight is None):
            raise ValueError("unsupported post-expert norm semantics")
        try:
            eps = float(norm.eps)
        except (TypeError, ValueError, OverflowError) as exc:
            # Normalize conversion failures to the loader's fallback contract.
            raise ValueError("unsupported post-expert norm epsilon") from exc
        if not 0.0 <= eps < float("inf"):
            raise ValueError("unsupported post-expert norm epsilon")
        # The CUDA epilogue reads exactly 4096 BF16 values on the bank GPU.
        # Reject incompatible storage; casting would alter checkpoint precision.
        if (norm.weight.dtype != torch.bfloat16
                or norm.weight.shape != (4096,)
                or norm.weight.device != self.banks[1][0].device):
            raise ValueError("unsupported post-expert norm storage")
        self.norm_weight = norm.weight.contiguous()
        self.eps = eps

    def _workspace(self, m, device):
        # One device-wide buffer shared by every layer and graph shape.
        if not self.workspaces:
            key = str(device)
            with _BANK_LOCK:
                shared = _SHARED_WORKSPACES.get(key)
                if shared is None:
                    p = BUCKETS[-1] * 8
                    slots = 2 * p + 32 * 128
                    shared = (
                        torch.empty((slots, 4096), dtype=torch.bfloat16, device=device),
                        torch.empty((slots, 4096), dtype=torch.bfloat16, device=device),
                        torch.empty((p, 4096), dtype=torch.float32, device=device),
                        torch.empty((p * SS_SLOTS,), dtype=torch.float32, device=device),
                        torch.zeros((32 + p + 5,), dtype=torch.int32, device=device),
                    )
                    _SHARED_WORKSPACES[key] = shared
            self.workspaces = {n: shared for n in BUCKETS}
        return self.workspaces[m]

    def run_padded(self, x, ids, scores):
        """Run any token count through validated buckets.

        Batches above the largest bucket (prefill chunks) are split into
        256-token pieces. Smaller remainders pad to the next bucket: padding
        rows route only to expert -1, which no rank owns, so they add no work
        to real tokens and their output rows are dropped.
        """
        m = x.shape[0]
        if m < 1:
            raise ValueError("fast MoE needs at least one token")
        top = BUCKETS[-1]
        if m > top:
            return torch.cat([self.run_padded(x[i:i + top], ids[i:i + top], scores[i:i + top])
                              for i in range(0, m, top)])
        bucket = next(b for b in BUCKETS if m <= b)
        if bucket == m:
            return self.run(x, ids, scores)
        padded_x = x.new_zeros((bucket, x.shape[1]))
        padded_x[:m] = x
        padded_ids = torch.full((bucket, ids.shape[1]), -1, dtype=torch.int32,
                                device=ids.device)
        padded_ids[:m] = ids
        padded_scores = torch.zeros((bucket, scores.shape[1]), dtype=torch.float32,
                                    device=scores.device)
        padded_scores[:m] = scores
        return self.run(padded_x, padded_ids, padded_scores)[:m]

    def run(self, x, ids, scores):
        m = x.shape[0]
        # Scratch and startup validation cover only these exact token buckets.
        if m not in BUCKETS or self.norm_weight is None:
            raise ValueError("fast MoE is not prepared for this shape")
        # CUDA routing indexes exactly eight experts per token; dtype/layout
        # conversion below cannot repair dimensions or move tensors to x's GPU.
        if (ids.shape != (m, 8) or scores.shape != (m, 8)
                or ids.device != x.device or scores.device != x.device):
            raise ValueError("fast MoE requires colocated [tokens, 8] routing")
        cfg = 111 if m <= 8 else 114 if m <= 64 else 56
        # All serving cfgs use layout 1; layout 0 is never resident.
        w13, w2 = self.banks[1]
        inter, xg, z, ss, cnt = self._workspace(m, x.device)
        # The CUDA epilogue uses flat row-major indexing, even for strided x.
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        self.module.moe_v2(
            x.contiguous(), ids.to(torch.int32).contiguous(),
            scores.to(torch.float32).contiguous(), w13, w2,
            self.gs13, self.gs2, self.norm_weight,
            inter, z, ss, cnt, out, self.start, self.count,
            cfg, cfg == 56, xg, 0, self.eps,
        )
        return out
