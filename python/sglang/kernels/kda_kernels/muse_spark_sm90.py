# SPDX-License-Identifier: Apache-2.0
"""Muse Spark 1x (ModelOpt NVFP4 experts, TP8 / EP8) on Hopper (sm_90a).

Two extensions, JIT-compiled with ``torch.utils.cpp_extension`` on first use:

``moe`` (``csrc/moe/muse_spark_sm90.cu``)
    * ``moe``: decode / target-verify experts for up to 2,056 routed rows per rank. NVFP4 weights are expanded in
      registers and multiplied with WGMMA; sums are FP32 and rounded where Marlin rounds.
    * ``moe_prefill``: prefill experts over 256-row tiles per expert on a persistent grid, same arithmetic.
    * block glue: routing, dispatch / combine pushes between ranks, row sums, the column-sharded decode
      boundaries (``sattn`` / ``sffn``) and the sequence-parallel collectives' row passes.
    * ``strip_rm_*``: BF16 GEMM for 1 to 32 rows against a row-major weight.
``attention`` (``csrc/attention/muse_spark_sm90.cu``)
    * ``attention``: target-verify attention over the paged KV cache.
    * ``attn_prefill_full``: full-attention prefill for one request.

Contract: CUDA capability (9, 0), BF16 activations, hidden 8192, expert width 4096, 256 experts in 8 ranks of 32,
top-8 routing. Inputs outside it keep the stock path (see ``sglang.srt.layers.muse_spark_sm90``).

Validation: each kernel against the stock operator it replaces on the same inputs. Experts against Marlin: identical
at one token; at 8 to 128 tokens under 1% of outputs differ (3e-4 relative), inside the spread Marlin shows across
its own batch sizes, while these kernels are identical across batch sizes. Verify attention against FusedQKNorm +
FA3: new KV entries byte-identical, outputs within 1.4e-2 relative. Then end to end on fixed prompts: the share of
leading tokens matching a stock server lies inside the band two stock servers span against each other.
"""

from __future__ import annotations

from sglang.kernels.kda_kernels import _cuda_source

MOE_FNS = (
    "moe",
    "moe_prefill",
    "strip_rm_plan",
    "strip_rm_run",
    "wait_ranks",
    "dispatch_push",
    "combine_push",
    "bcast_rows",
    "xbar",
    "sum_slots",
    "take_sums",
    "sattn",
    "sffn",
    "attn_boundary",
    "ffn_boundary",
    "routing",
    "routing_decode",
    "combine",
    "dense_kv",
    "pack_slots",
    "silu_mul",
)
ATTENTION_FNS = (
    "attention",
    "max_clusters",
    "attn_prefill_full",
    "attn_prefill_meta_ints",
    "attn_prefill_part_floats",
)

_ext: dict = {}


def load_ext(group: str):
    """Build and cache the extension of one source group ("moe" or "attention")."""
    if group not in _ext:
        from sglang.srt.utils.cpp_extension_loader import load_extension_with_recovery

        _ext[group] = load_extension_with_recovery(
            name=f"kda_muse_spark_sm90_{group}",
            sources=[_cuda_source(f"{group}/muse_spark_sm90.cu")],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            extra_ldflags=["-lcuda"],
        )
    return _ext[group]


def __getattr__(name: str):
    for group, fns in (("moe", MOE_FNS), ("attention", ATTENTION_FNS)):
        if name in fns:
            return getattr(load_ext(group), name)
    raise AttributeError(name)


__all__ = ["ATTENTION_FNS", "MOE_FNS", "load_ext"]
