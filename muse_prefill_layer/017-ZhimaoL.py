# okc: problem=muse_prefill_layer
# [lane C lcp_n72u.py mk] n72g (lcp_n72_mk.py) + warp-uniform fmha7 consumer indices (cw, wiw, lim, dgt via
# __shfl_sync: no S2R on the ping-pong barrier path) on plt_ag_top3_w14.py (84498e94). Attention module only.
# SPDX-License-Identifier: Apache-2.0
# Wave-14 Hopper SM90a CUDA C++ / PTX kernels & orchestration for okc-2026 muse_prefill_layer.
# Credits / prior-art inspiration: vjeux/okc-2026, sgl-project/sglang, NVIDIA/cutlass, NVIDIA/TensorRT-LLM, flashinfer-ai/flashinfer, Dao-AILab/flash-attention.
# [ag-special] plt_ag_mk.py on plt_c5.py (a9702f13): flags=[hook_carveout]
# [prefill] plt_c5 (plt_c5_mk.py): fmha7 exp-mix bits on plt_c4b, nc 3 MUFU 1/8 (OPT 4496294999), nc 4 MUFU 0/8 (OPT 4706010455)
# [prefill-lt] plt layer (plt_mk.py; at the end of this file): the dense GEMMs and the router logits GEMM by cuBLASLt
# with pinned configs from our own exhaustive search (muse_prefill_layer/plt_search.py, adapted from our
# muse_bf16_proj/lv_lt_search.py), each routed only over the token range where it measured faster than the bank's route.
# [prefill-def] pd_mk.py lensfold on pn_b5_ovl_rkt_lt.py
# pgs_w (prefill-kernel Mission 2b, pgs_mk_wcand.py): turn-1 pg token widths 64/128/192/256 (192 = n128 + guarded n64).
# v18p_hk = prefill_v18p + prefill-gemm's tiny-expert hook (experts with <= 16 routes leave pg for rdm's register-direct kernels; pg_mk_hook.py).
# v18p = prefill_v18o + align_live_small3 (per-warp counters, two barriers, live codes from the counts).
# v18o = prefill_v18n + one-CTA align + pg live list for <= 32768 routes (sk_route.align_live).
# v18n = prefill_v18k with sk_pgbf16c (pg v11 in BF16 at cfg 350: never split, pg7t1's configuration).
# v18k = prefill_v18j with nv4m (8..31 tokens) and Marlin (< 8) kept for tiny prefills, where pg is 13-21% slower.
# v18j = prefill_v18i + sk_pgbf16b (prefill-gemm's v11, BF16) on every token count (turn 1 off nv4m).
# v18i = prefill_v18h + BF16 activations on the pg MoE path (sk_pgbf16.py: bf16 images / intermediate, bf16 scale pairs; audit H1).
# v18h = prefill_v18g + ws FMHA from 32 (full) / 1 (sliding) tokens + sk_nr with the BF16 pgn mode.
# prefill_v18g: prefill_v18f.py with the embedded pg module = pg_kernel4t.py (prefill-gemm lane, wave-12)
# v18f = prefill_v18c + nv4m maps kernel forked beside the token gather (turn 1).
# v18c = prefill_v18b + sk_qkf (qkv epilogue: q / k norm + RoPE + fp8 q / cache as one CUDA kernel).
# v18b = prefill_v16w + large sliding prefills on the fmha4 path (nc 4, fused norm-gate).
# v16w = prefill_v16t + the pre-expert RMS norm inside the pg gather (sk_nr.pgn_gather, cp.async double-buffered rows).
# v16t = prefill_v16s + pg_wsattn6m2 (prefill-gemm's fmha4 kernels: 3 / 4 consumer warpgroups, MUFU share, picked per shape).
# v16s = prefill_v16r + sk_nr.post_expert on the pg path (post-expert norm + weighted sum).
# v16r = prefill_v16q + sk_wsattn5 re-embedded with --sl (sliding-window k0 / lens in one kernel instead of three torch ops).
# v16q = prefill_v16m + nv4m turn-1 glue: gather2n early exit, act3, finalize6 (selectable).
# v16m = prefill_v16l with pg_kernel.py md5 dcce12b6 and turn 4 on pg (prefill-gemm's pg_mk_v16gpg.py applied to v16l).
# v16l = prefill_v16k + sk_lt (prepare-timed cuBLASLt algos for the first-turn dense GEMMs).
# v16k = prefill_v16j + o_norm_gate fused into the attention epilogue (sk_wsattn5 --ng).
# v16j = prefill_v16i + pre-expert RMS norm folded into the nv4m row gather (turn 1 / 4).
# v16i = prefill_v16h2 + sk_nr (layer boundaries without the intermediate fp32 stream).
# v16h2 = prefill_v16g + sk_wsattn5 attention (fmha7<599>: fmha4's pipeline with hoisted smem descriptors, mask-free emulated exp, relu-folded clamp, MUFU share 2/8).
# v16g = prefill_v16f6 + prefill-gemm's pg_kernel v2 (md5 f3d476af): warp-specialized persistent first-turn MoE GEMMs.
# v16f6 = prefill_v16f4 + sk_route (warp-per-token top-8, local-expert moe_align) on the side stream.
# v16f4 = prefill_v16f2 + per-block wgmma width (256/128/64 over the valid-token prefix) in the first-turn MoE GEMMs (wg_moe gg1n, wg12 gg2n).
# v16f2 = prefill_v16n3 + sk_wsattn4 attention (fmha4: producer warpgroup + 3 consumer warpgroups, FA3 order, pingpong, tensor-core row sums; fmha2 with pipelined wgmmas on large sliding).
# v16n = prefill_v16m + nv4m: per-expert token-tile classes in one persistent launch per GEMM (turn 1 / turn 4 MoE).
# v16m = prefill_v16x with wg / wg12 / ws CUDA modules built as one extension
# v16x = prefill_v16w + router hi|lo as one N=512 GEMM + Triton pre-expert RMSNorm.
# v16w = v16g + ws FMHA on sliding layers too (window-masked, tokens >= 753).
# v16g = v16t + grid-stride nv4 MoE glue (gather / act / finalize: no dead CTAs, one block
# reduction per token in finalize; bit-identical outputs).
# v16 = v15 + sk_wsattn (v11-certified warp-specialized fp8 FMHA, re-grafted;
# split-KV variant for under-filled grids) on full layers, tokens >= 753.
# v12 = v10s2 + wg12 persistent gg2 (HYBRID: gg1 keeps the certified v10
# kernel; gg2 = 256-thread persistent items + tid0 cross-item staging cursor
# + merged W|sf single-bulk stages, cfg NST5; bench_wg12 r2/r3: gg2 +6-9%).
"""prefill v10 = v9 with the BF16-bank grouped GEMM replaced by a warp-group (wgmma)
W4A16 pipeline that reads PACKED NVFP4 directly (wg_kernel.py, hand CUDA via
load_inline, sm_90a). Kills BOTH v8/v9 bank costs at once: the per-call bank
dequant (~380-580us masked) AND the BF16 bank traffic in the GEMMs.

v10 changes over v9 (court 1.2131x certified):
  - prepare(): NO BF16 banks at all. The experts stay packed NVFP4; wg_kernel.pack_wg
    permutes the e2m1 nibbles + e4m3 scale bytes into the wgmma A-fragment order
    (pure reordering, same legal class as the baseline's own Marlin repack).
  - MoE grouped path: _xg_gather_tiled stages x (bf16->fp16, exact) into per-(block,
    k-tile) smem images; ext.gg1 computes silu(g*gs13*2^14)*u*2^-6 -> inter (fp16,
    tiled for gg2); ext.gg2 scatters y (bf16, x 2^20) by sorted_ids. Decode =
    muse_moe_w4a16's proven dq8 (value*2^-14 exact) + hw e4m3 cvt + one HMUL2:
    b = true*sf*2^-14 exact in fp16 (products are multiples of 2^-24).
    At tile sizes the decode amortizes over 128/256 tokens: ~2 INT-ops per value
    against 256-512 FLOP per value (the muse_moe_w4a16 GEMV wall was 2 INT-ops
    per 2 FLOP - that wall does not bind here; mb_dq unit rates in wg_kernel.py).
  - MASKED_DQ / dq streams / expert bitmap: deleted (nothing to dequantize).
  - block_m: 256 for tokens >= WG_T256 (default 4096; XN256 wgmma tiles halve the
    per-FLOP smem traffic), 128 below. Marlin stays for tokens <= MARLIN_MAX_TOKENS.

v9 text follows.
"""
"""prefill v9 = v8 + custom FP8 full-attention prefill kernel + Marlin at turn-4 tokens.

v9 changes over v8 (box-measured court 1.1319x, all checks OK):
  - _attn_fp8_full (new Triton kernel) replaces FA3 on FULL layers (window == 0): flash2
    split-q tiling, scores = tl.dot(q_fp8, k_fp8^T) on Hopper fp8 tensor cores (2x MMA
    throughput vs FA3's measured ~65%-of-BF16-peak fp8 path at hdim64), online softmax in
    fp32 with exp2, then the PV dot ALSO in fp8 (p rounded to e4m3 - exactly FA3's own fp8
    recipe, so the check tolerance band accommodates it; FP8_PV=0 falls back to a BF16 PV).
    k_scale folds into the softmax scale, v_scale multiplies the final output; causal by
    key_pos <= ctx + i. Feeds from the SAME contiguized scratch as the FA3 path (K layout
    unchanged [B, CAP, HKV, D]; V written TRANSPOSED [B, HKV, D, CAP] by the new
    _kv_gather_full so the PV dot's B operand is K-major for wgmma). Sliding layers keep
    the certified FA3 path verbatim.
  - MARLIN_MAX_TOKENS 1535 -> 3012: turn-4 (3012 tokens) reads packed NVFP4 via Marlin
    directly instead of paying the ~1ms bank dequant that put C/D at 0.976/0.991 in v8.
  - The Marlin path now REUSES the side-stream moe_align (same block_size_m candidates
    computed on host) instead of re-running moe_align on the main stream.
  - MASKED_DQ=1 (env, default 0): bank dequant moves after the router and skips experts
    this call doesn't route to (16K shapes touch 17-19 of 32) - saves ~40% of the rewrite
    at the cost of the attention-phase overlap window. Court-gated separately.

v8 text follows.
"""
"""prefill v8 = v7 made WEIGHTS-RULE COMPLIANT. v7 stored dequantized BF16 expert banks
in prepare() (w13_bf16/w13il/w2_bf16), which violates the official rule: "Repack them in
prepare()... but don't store them at a different precision: NVFP4 weights stay NVFP4...
Dequantizing inside your kernels is fine."

v8 changes over v7 (court 1.3921x, NOT submittable):
  - prepare() keeps the weights ONLY as packed NVFP4 (e2m1 uint8 + fp8 e4m3 block scales
    + fp32 global scales, plus the baseline's own Marlin NVFP4 repack) and allocates the
    BF16 banks EMPTY (torch.empty: workspaces, no weight values at non-NVFP4 precision).
  - _bank_dequant (new Triton kernel): per call, INSIDE the timed kernel_fn, decodes the
    packed e2m1 + sf into the exact bank layout v7's unchanged GEMMs read (w13 interleaved
    rows 2n=gate/2n+1=up for block_m>=128, plain gate-then-up otherwise, w2 plain).
    Decode = the muse_moe_w4a16 lane's proven bit trick (_dq8: mag bits to fp16 bits 9-11,
    sign to 15 => value*2^-14 exact), then f32 (c * (sf*2^14)) -> bf16. value*sf has <=6
    significand bits so the result is BIT-IDENTICAL to v7's prepare()-time _dequant_bank.
    Global scales stay out of the bank (gs13 on the fp32 accumulator in gg1, gs2 dropped),
    exactly as v7. ~3.2GB written per call; launched on a dedicated stream at the top of
    kernel_fn so it overlaps the attention+pooler phase, joined before the grouped GEMMs.
  - MARLIN_MAX_TOKENS = 1535 (v7's own court toggle): at tokens <= 1535 the MoE runs the
    baseline's Marlin W4A16 chain, which reads the packed NVFP4 DIRECTLY - no BF16 weight
    values exist at all on those calls, so no dequant tax on the small-token shapes where
    a ~1ms bank rewrite would eat the whole budget. Grouped shapes (tokens >= 1536)
    re-materialize the bank values every call. Set MARLIN_MAX_TOKENS = 0 to force the
    literal dequant-every-call behavior on all shapes instead.
  - Graph-safe: fixed grids from weight shapes, banks allocated in prepare(), no host
    sync; dequant ordering via stream wait edges (captured as graph dependencies).

Everything else is byte-identical to v7. v7 text follows.
"""
"""prefill v7 = the per-bucket best of v2 and v6 (court-measured, not isolated):
  - tokens >= 1536 (block_m 128): v6's INTERLEAVED gg1 (gate/up rows interleaved in
    prepare, one TMA load chain + one accumulator, split free before the SiLU,
    bit-exact) with BN=256 s4 - best C/D/E/F/G/H of any run.
  - tokens < 1536 (block_m 64): v2's dual-chain gg1 exactly as certified - the il
    variant regressed A/B in context (court run 8) despite winning isolated.

v2 text follows.
"""
"""prefill v2 = v1 + TMA grouped GEMMs + moe_align on the side stream.

v2 changes over v1 (court 1.3477x):
  - moe_align_block_size runs on the baseline's side stream right after the top-8 kernel,
    hidden under the pooler GEMM (~150us at 16K shapes).
  - The grouped GEMMs load through TMA tensor descriptors (the muse_moe_w4a16 lane's
    recipe): a small gather kernel first packs x rows into sorted-dense order (zeros in
    block padding), so gg1's A, B and inter store and gg2's A and B are all dense TMA;
    only gg2's y store scatters (by flat route id, masked). Plain-load v1 kernels kept
    behind USE_TMA=False.

v1 text follows.
"""
"""prefill v1: the decode-layer v1 skeleton (fusions A/B/C) plus prefill's two big levers.

  LEVER 1  Marlin's grouped W4A16 GEMM replaced by a BF16 grouped GEMM pair:
           v8: the 32 local experts' NVFP4 is decoded to BF16 workspaces PER CALL inside
           kernel_fn (e2m1 x e4m3 block scale is EXACT in BF16; the per-expert fp32 global
           scales stay separate: gs13 is applied on the fp32 accumulator before SiLU, gs2
           is dropped because the post-expert RMSNorm is scale-invariant). Per call:
           moe_align (baseline's), then _gg1_silu (gate+up GEMM with fused SiLU*mul
           epilogue) and _gg2 (down GEMM), then the baseline's
           fused_post_expert_norm_weighted_sum. Marlin runs e2m1 dequant per tile at ~40%
           BF16 peak at prefill M; plain BF16 wgmma tiles do not.
  LEVER 2  Attention contiguize-then-dense: after FUSION A stores the new KV, one gather
           kernel pulls each request's window [K0, cache_seqlen) of K/V rows (page_size
           pages, scattered) into a contiguous [B, CAP, HKV, D] FP8 buffer, and FA3 runs
           on that with page_table=None (verified bit-identical to the paged call).
           K0 = max(0, seq_len - window + 1) on sliding layers, 0 on full.
  FUSION A qknorm + interleaved RoPE + k,v -> FP8 cache + q -> FP8, one kernel
           (token-blocked for prefill T).
  FUSION B baseline's cuBLAS hi/lo router logits + one kernel for sigmoid/bias/top-8/
           renorm/local-id map, on the baseline's side stream.
  FUSION C sliced unpooler writing into a zeroed buffer at T<=8 (neighborhood decode only).

Numerics follow the baseline: FP8 queries with qk_scale_factor folded into the softmax
scale, k/v divided by the cache scales before quantization, fp32 routing scores from the
baseline's own hi/lo BF16 split, fp32 GEMM accumulators with SiLU in fp32.
"""

from typing import TypedDict

import os
import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sgl_kernel.scalar_type import scalar_types
from torch import nn

from sglang.kernels.ops.activation.activation import silu_and_mul
from sglang.kernels.ops.moe.moe_wna16_marlin import moe_wna16_marlin_gemm
from sglang.kernels.ops.muse_spark_v12.fused_norm_gate import FusedRMSNormGate
from sglang.kernels.ops.muse_spark_v12.fused_norm_residual import FusedPostNormResidualPreNorm
from sglang.kernels.ops.muse_spark_v12.fused_post_expert_norm_weighted_sum_triton import (
    fused_post_expert_norm_weighted_sum,
)
from sglang.srt.layers.moe.fused_moe_triton import moe_align_block_size
from sglang.srt.layers.muse_spark_layers import (
    MuseSpark1xNormPreservingResidualConnection,
    MuseSpark1xRMSNorm,
    MuseSpark1xRMSNormWithInputScale,
)
from sglang.srt.layers.quantization.marlin_utils import marlin_make_workspace
from sglang.srt.layers.quantization.marlin_utils_fp4 import prepare_moe_nvfp4_layer_for_marlin
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

import types as _types
_wg_ns = {}
exec(compile('''# okc: shared module for muse_prefill_layer v10
"""wgmma W4A16 grouped GEMM: reads PACKED NVFP4 (e2m1 nibbles + e4m3 block scales)
directly and runs the math on Hopper warpgroup MMA (wgmma.mma_async m64n128k16
f32.f16.f16) with the A operand (the decoded weights) fed FROM REGISTERS - no
decoded bytes ever touch smem or HBM. This kills both costs of the v8/v9 bank
architecture at once: the 3.2GB per-call BF16 bank rewrite AND the bank-read
traffic in the GEMMs.

Why the muse_moe_w4a16 INT-pipe wall does NOT bind here (measured basis):
  - The MoE lane's GEMV wall: e2m1 shifted-mask decode = ~16 INT-pipe ops per u32
    (8 values), i.e. ~2 int-ops per value, vs 2 FLOP per value at M=1 -> decode
    saturates the 64/cy INT pipe at ~3.8TB/s ideal (measured plateau 2.2-3.4TB/s;
    mb_dq unit rates: lop3 21.0 Tops/s, shf 16.1, prmt 16.0, cvt-e4m3x2 12.1,
    hfma2 16.0 - every legal decode sequence saturates the same ~16Tops/s units).
  - Here each decoded value feeds BM=128 token rows: per k-tile (128 w-rows x 64 k)
    the CTA decodes 1024 u32 (~16K INT ops = ~256cy at 64/cy) while the two
    warpgroups issue 8 wgmma m64n128k16 = 4.19 MFLOP (~790cy at 989TF/132SM).
    INT:MMA = ~32% and the pipes are disjoint (wgmma is async) -> decode hides
    under the MMA shadow instead of serializing in front of it. At M=1 the same
    ratio is 2 int-ops per 2 FLOP = 3200%: that is the wall this kernel escapes.

Mapping (swap A/B vs the Triton kernels): wgmma A (m64, registers) = 64 weight
ROWS, wgmma B (n128, smem descriptor) = 128 routed TOKEN rows. Per CTA tile:
128 weight rows x 128 tokens x K, 2 consumer warpgroups (WG0 rows 0-63, WG1
64-127), BK=64 per stage, 5 cp.async stages (X fp16 + packed W + sf), prefetch
distance 3, one stage of cooling for the in-flight wgmma group.

Decode (proven in muse_moe_w4a16 v11-v14, court-certified): e2m1 nibble -> fp16
with mag bits at 9-11 / sign at 15 => value * 2^-14 EXACT; block scale e4m3 ->
fp16 via hw cvt (exact); b = c * sf (one HMUL2) = true*sf*2^-14, exact in fp16
incl. the denormal tail (min 0.5*2^-9*2^-14 = 2^-24 = fp16 min denormal; all
such products are integer multiples of 2^-24 because true=t/2 and sf is a 4-bit
significand times a power of two). The 2^14 rides the epilogue: gg1 multiplies
the fp32 accumulator by gs13[e]*2^14 before SiLU (exactly v9's gs13 handling),
gg2 by 2^14 (gs2 stays dropped: post-expert RMSNorm is scale-invariant, and
unlike a 2^-14-scaled output, the TRUE-scaled output keeps mean(y^2) far above
the norm's 1e-8 eps). inter is stored fp16 scaled by 2^-6 (range headroom vs
65504) and gg2's epilogue carries the compensating 2^6.

Weights-rule compliance: prepare() stores ONLY permuted e2m1 nibbles (uint8) and
permuted e4m3 scale bytes - a pure reordering of the NVFP4 encoding into the
wgmma A-fragment order (same legal class as the baseline's own Marlin repack).
Nothing is ever materialized at a different precision outside the kernel.
"""

import os
import torch

_EXT = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define DINL __device__ __forceinline__

// ------------------------------------------------------------------ cp.async
DINL void cpa16(void* smem, const void* gmem) {
    unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(gmem));
}
DINL void cpa4(void* smem, const void* gmem) {
    unsigned sm = (unsigned)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(sm), "l"(gmem));
}
// "memory" clobbers: these are COMPILER barriers. Without them ptxas may hoist
// the next iteration's LDS/decode (and the register defs that will reuse the
// in-flight wgmma group's A-fragment physical registers) above the wait -
// measured as run-to-run nondeterministic ~1e-2 errors that vanish under
// compute-sanitizer. CUTLASS's warpgroup intrinsics carry the same clobbers.
DINL void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DINL void cpa_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }

// ------------------------------------------------------------------ wgmma plumbing
DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
// No "memory" clobber on the wait: the next iteration's LDS is already anchored
// by its __syncthreads (BAR.SYNC is not reorderable), and the clobber was measured
// to serialize the decode of iter kt+1 behind group kt-1's completion.
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }
// cp.async writes are generic-proxy; wgmma reads smem through the async proxy.
DINL void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }

// ------------------------------------------------------------------ mbarriers
DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
// arrive once ALL of this thread's prior cp.asyncs have landed. .noinc: the
// completion-arrive counts against the init count (the default form increments
// the expected count first and nets zero -> the phase never completes).
DINL void mbar_arrive_cpa(unsigned bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
}
// 1D TMA bulk copy global->smem, completion via mbarrier transaction bytes.
DINL void bulk_g2s(void* smem_dst, const void* gsrc, unsigned bytes, unsigned bar) {
    unsigned sd = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\\n.reg .pred p;\\nWAIT_%=:\\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\\n"
        "@!p bra WAIT_%=;\\n}\\n" :: "r"(bar), "r"(phase) : "memory");
}

// Register-lifetime fences (CUTLASS warpgroup_fence_operand): wgmma.mma_async
// reads its register operands ASYNCHRONOUSLY until the group completes, but the
// compiler's model frees an "r" input at issue - without these empty asms it
// reuses A-fragment/accumulator registers inside the async window (measured:
// ~5% NaN outputs at full speed, clean under compute-sanitizer).
DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_bank(unsigned* b) {
#pragma unroll
    for (int i = 0; i < 16; i++) fence_u(b[i]);
}
DINL void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < 64; i++) asm volatile("" : "+f"(d[i]));
}

// B-matrix shared memory descriptor (PTX 9.7.14 matrix descriptor format).
DINL unsigned long long make_desc(unsigned saddr, unsigned lbo, unsigned sbo) {
    return (unsigned long long)((saddr >> 4) & 0x3FFF)
         | ((unsigned long long)((lbo >> 4) & 0x3FFF) << 16)
         | ((unsigned long long)((sbo >> 4) & 0x3FFF) << 32);
    // swizzle bits 62-63 = 0 (core matrices stored contiguous, no swizzle needed)
}

// wgmma.mma_async m64n128k16 f32 += f16(A regs) x f16(B desc).
// A-fragment regs are "+r": the hardware reads them ASYNCHRONOUSLY until the
// group completes, so their live ranges must extend past the issue point - a
// plain "r" input lets ptxas reuse the registers inside the async window.
template <int TRN>
DINL void wgmma128(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\\n.reg .pred p;\\nsetp.ne.b32 p, %70, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16\\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        "{%64,%65,%66,%67}, %68, p, 1, 1, %69;\\n}\\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(TRN), "r"(accum));
}


// wgmma.mma_async m64n256k16 f32 += f16(A regs) x f16(B desc).
template <int TRN>
DINL void wgmma256(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\\n.reg .pred p;\\nsetp.ne.b32 p, %134, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16\\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},"
        "{%128,%129,%130,%131}, %132, p, 1, 1, %133;\\n}\\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(TRN), "r"(accum));
}

// wgmma.mma_async m64n64k16 f32 += f16(A regs) x f16(B desc) (narrow blocks: prefix of the n256 layout).
template <int TRN>
DINL void wgmma64(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\\n.reg .pred p;\\nsetp.ne.b32 p, %38, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16\\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1, %37;\\n}\\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(TRN), "r"(accum));
}

// wgmma n covering a 256-token block's valid prefix (moe_align pads each expert's range at its end).
DINL int block_nv(const int* sid, int numel) {
    return (sid[128] < numel) ? 256 : (sid[64] < numel) ? 128 : 64;
}

// ------------------------------------------------------------------ e2m1 decode
DINL __half2 u32h2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DINL unsigned h2u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }

// 8 e2m1 values -> 4 half2, each = true_value * 2^-14 exactly (nibble order set
// by the offline packer so d[0..3] are wgmma A-fragment regs a0..a3 directly).
// Multiplies (= shifts mod 2^32) so ptxas can place them on the FMA pipe (IMAD).
DINL void dq8(unsigned t, __half2 d[4]) {
    unsigned o0 = ((t * 512u)  & 0x0E000E00u) | ((t * 4096u) & 0x80008000u);
    unsigned o1 = ((t * 32u)   & 0x0E000E00u) | ((t * 256u)  & 0x80008000u);
    unsigned o2 = ((t * 2u)    & 0x0E000E00u) | ((t * 16u)   & 0x80008000u);
    unsigned o3 = ((t >> 3)    & 0x0E000E00u) | ( t          & 0x80008000u);
    d[0] = u32h2(o0); d[1] = u32h2(o1); d[2] = u32h2(o2); d[3] = u32h2(o3);
}

DINL __half2 sfh2(unsigned short v) {   // 2 x e4m3 -> 2 x fp16 (exact, hw op)
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return u32h2(r);
}

// ------------------------------------------------------------------ main kernel
// Tile: 128 weight rows (A, decoded in registers) x 128 tokens (B, fp16 smem) x K.
// GATED=1: w13 gate/up pairs (gate at wgmma row r, up at r+8, same thread),
//          epilogue silu(g*gs)*u*gs -> inter fp16 (x 2^-6).
// GATED=0: w2, plain epilogue -> y bf16 scattered by sorted_ids (x 2^20).
constexpr int BK = 64;                  // k per stage (= 4 wgmma k16 = 4 sf groups)
// XNT = tokens per tile (= moe block_m, wgmma n): 128, or 256 for the big-T
// shapes (halves the per-FLOP smem B re-reads AND the staged bytes - the
// measured walls at XN=128: ~836cy of smem port traffic vs 790cy of MMA).
// MJ = m64 tiles per warpgroup (WM = MJ*128 weight rows per CTA).
constexpr int XBf(int xnt) { return xnt * BK * 2; }
constexpr int WBf(int mj) { return mj * 4096; }   // packed-W stage bytes
constexpr int FBf(int mj) { return mj * 512; }    // sf stage bytes
constexpr int SBf(int mj, int xnt) {              // 1KB-aligned stage stride
    return (XBf(xnt) + WBf(mj) + FBf(mj) + 1023) / 1024 * 1024;
}
constexpr int XN = 128;                 // probe_cpa uses the 128-token MJ=1 image
constexpr int XB = XBf(128);
constexpr int WB = WBf(1);
constexpr int SB = SBf(1, 128);

struct StageSrc {
    const char* x;          // tile-image base for this block: xg_t + pid_m*NKT*XB
    const uint4*  w;        // wm  base for (e, wt)
    const unsigned* s;      // sfp base for (e, wt)
};

// X arrives PRE-TILED (xg_t): the gather kernel materializes, per (block, kt),
// the exact 16KB smem stage image ([kc][t] 16B chunks). Staging is then linear
// 16B chunks on BOTH sides. Probe (10-23, this box): row-strided src + [kc][t]
// dst = 2.7 TB/s; linear src + linear dst = 9.7 TB/s aggregate.
// X/W/sf arrive as CONTIGUOUS blocks (tile images), so one elected thread
// issues three 1D TMA bulk copies per stage: replaces ~1536 cp.asyncs per stage
// (their issue+wait pressure was the measured pipeline bubble) and the data
// lands via the async proxy, which wgmma reads natively.
template <int MJ, int XNT, int NV = XNT>
DINL void stage_in(char* smem, int sl, int kt, int tid, const StageSrc& g, unsigned full_bar) {
    if (tid == 0) {
        char* st = smem + sl * SBf(MJ, XNT);
        constexpr unsigned XBv = XBf(XNT);
        mbar_expect_tx(full_bar, (NV == XNT ? XBv : 8u * NV * 16u) + MJ * 4096 + MJ * 512);
        if (NV == XNT) {
            bulk_g2s(st, g.x + (size_t)kt * XBv, XBv, full_bar);
        } else {   // the first NV tokens of each of the 8 k-core slabs ([kc][t] 16B chunks)
#pragma unroll
            for (int kc = 0; kc < 8; kc++)
                bulk_g2s(st + kc * (XNT * 16), g.x + (size_t)kt * XBv + kc * (XNT * 16), NV * 16, full_bar);
        }
        bulk_g2s(st + XBv, g.w + (size_t)kt * (MJ * 256), MJ * 4096, full_bar);
        bulk_g2s(st + XBv + WBf(MJ), g.s + (size_t)kt * (128 * MJ), MJ * 512, full_bar);
    }
}

// Rolling mbarrier pipeline state (no block-wide barriers in the mainloop:
// warps wait per-stage mbarriers and run decoupled - the __syncthreads version
// measured 46% tensor-core idle with every warp lockstepped on the barrier).
struct Pipe {
    int sl, cph;        // consume slot + full-phase parity
    int psl, pround;    // produce slot + its round (empty-wait parity = round-1)
    int rsl;            // release slot = (kt - WD) mod NST
    unsigned mb;        // smem addr of full[0]; empty[i] at mb + NST*8
};

template <int NST>
DINL void pipe_adv(Pipe& p) {
    p.sl++;  if (p.sl == NST)  { p.sl = 0; p.cph ^= 1; }
    p.psl++; if (p.psl == NST) { p.psl = 0; p.pround++; }
    p.rsl++; if (p.rsl == NST) p.rsl = 0;
}

template <int GATED, int TRN, int MODE, int NST, int MJ, int WD, int XNT, int NV = XNT>
DINL void iter_body(char* smem, int kt, int tid, const StageSrc& src,
                    int r0l, int r1l, float* acc, unsigned (&ab)[16 * MJ],
                    unsigned sbase, unsigned long long dhi, int NKT, Pipe& p) {
    constexpr int PF = NST - 1 - WD;   // prefetch distance (slot released at kt-1)
    const int P = kt + PF;
    if (P < NKT) {
        if (p.pround > 0 && tid == 0) mbar_wait(p.mb + NST * 8 + p.psl * 8, (p.pround - 1) & 1);
        stage_in<MJ, XNT, NV>(smem, p.psl, P, tid, src, p.mb + p.psl * 8);
    }
    mbar_wait(p.mb + p.sl * 8, p.cph);

    if (MODE == 0 || MODE == 2 || MODE == 4) {
        const char* st = smem + p.sl * SBf(MJ, XNT);
#pragma unroll
        for (int jj = 0; jj < MJ; jj++) {
            uint4 w = *reinterpret_cast<const uint4*>(st + XBf(XNT) + (jj * 256 + tid) * 16);
            unsigned sfr0 = *reinterpret_cast<const unsigned*>(st + XBf(XNT) + WBf(MJ) + (r0l + jj * 64) * 4);
            unsigned sfr1 = *reinterpret_cast<const unsigned*>(st + XBf(XNT) + WBf(MJ) + (r1l + jj * 64) * 4);
            const unsigned* wq = reinterpret_cast<const unsigned*>(&w);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                __half2 d[4];
                dq8(wq[q], d);
                __half2 sf2 = sfh2((unsigned short)__byte_perm(sfr0, sfr1, 0x0040 + 0x11 * q));
                __half2 s0 = __half2half2(__low2half(sf2));
                __half2 s1 = __half2half2(__high2half(sf2));
                ab[jj * 16 + 4 * q + 0] = h2u32(__hmul2(d[0], s0));
                ab[jj * 16 + 4 * q + 1] = h2u32(__hmul2(d[1], s1));
                ab[jj * 16 + 4 * q + 2] = h2u32(__hmul2(d[2], s0));
                ab[jj * 16 + 4 * q + 3] = h2u32(__hmul2(d[3], s1));
            }
        }
    }
    if (MODE == 0 || MODE == 1 || MODE == 4) {
        unsigned xaddr = sbase + p.sl * SBf(MJ, XNT);
        wgmma_fence();
#pragma unroll
        for (int q = 0; q < 4; q++) {
            unsigned long long db = dhi | ((xaddr + q * (XNT * 32)) >> 4 & 0x3FFF);
#pragma unroll
            for (int jj = 0; jj < MJ; jj++) {
                if (NV == 256)
                    wgmma256<TRN>(acc + jj * (XNT / 2), ab + jj * 16 + 4 * q, db,
                                  (kt > 0 || q > 0) ? 1 : 0);
                else if (NV == 128)
                    wgmma128<TRN>(acc + jj * (XNT / 2), ab + jj * 16 + 4 * q, db,
                                  (kt > 0 || q > 0) ? 1 : 0);
                else
                    wgmma64<TRN>(acc + jj * (XNT / 2), ab + jj * 16 + 4 * q, db,
                                 (kt > 0 || q > 0) ? 1 : 0);
            }
        }
        wgmma_commit();
        if (MODE == 4) wgmma_wait<0>(); else wgmma_wait<WD>();
    } else {
#pragma unroll
        for (int jj = 0; jj < MJ; jj++)
            fence_bank(ab + jj * 16);      // keep the decode alive in MODE 2
    }
    if (kt >= WD) mbar_arrive(p.mb + NST * 8 + p.rsl * 8);
    pipe_adv<NST>(p);
}

// MODE: 0 = full; 1 = no-decode probe (constant A regs); 2 = no-mma probe;
//       3 = copy-only probe (staging + syncs + epilogue); 4 = wait<0> per iter.
// NST: cp.async stages. OCC: min CTAs/SM for launch bounds.
// MJ:  m64 tiles per warpgroup. D: deep MMA pipeline (wait<2>, 4 banks).
// XNT: tokens per tile (wgmma n; = moe block_m).
// NW: per-block wgmma n (block_nv) - the mainloop and epilogue run specialized on it.
template <int GATED, int TRN, int MODE, int NST, int OCC, int MJ, int D, int XNT, int NW = 0>
__global__ void __launch_bounds__(256, OCC) wg_moe(
    const __half* __restrict__ xg,       // tiled stage images [cap/XNT, NKT, XNT*8, 16B]
    const uint4* __restrict__ wm,        // [E, NWT, NKT, MJ*256] uint4 packed nibbles
    const unsigned* __restrict__ sfp,    // [E, NWT, NKT, MJ*128] u32 of 4 sf bytes
    const float* __restrict__ gs,        // [E] global scales (GATED only)
    void* __restrict__ out,              // GATED: inter tiled images; else bf16 y [numel, NWT*MJ*128]
    const int* __restrict__ sorted_ids,  // flat route ids (GATED=0 scatter)
    const int* __restrict__ block_experts,
    const int* __restrict__ n_padded,
    int num_pid_m, int NWT, int NKT, int numel,
    unsigned lbo, unsigned sbo, int gsz)
{
    // Rasterization: groups of gsz blocks sweep all w-tiles together, pid_m fastest
    // inside the group -> the group's X tiles AND the expert's W slabs stay
    // L2-resident instead of re-streaming W from HBM per block. gsz=1: wt fastest.
    const int grp = blockIdx.x / (gsz * NWT);
    const int rem = blockIdx.x % (gsz * NWT);
    const int first = grp * gsz;
    const int size = min(num_pid_m - first, gsz);
    const int pid_m = first + rem % size;
    const int wt    = rem / size;
    if (pid_m * XNT >= *n_padded) return;
    const int e = block_experts[pid_m];
    if (e < 0 || e >= 32) return;

    extern __shared__ __align__(1024) char smem[];
    const int tid = threadIdx.x;
    const int wg = tid >> 7;              // warpgroup 0/1

  auto body = [&](auto nvc) {
    constexpr int NV = decltype(nvc)::value;
    StageSrc src;
    src.x = reinterpret_cast<const char*>(xg) + (size_t)pid_m * NKT * XBf(XNT);
    src.w = wm + ((size_t)e * NWT + wt) * NKT * (MJ * 256);
    src.s = sfp + ((size_t)e * NWT + wt) * NKT * (MJ * 128);

    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SBf(MJ, XNT);
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);                  // full[s]: expect_tx arrival
        mbar_init(mb + NST * 8 + tid * 8, 256);      // empty[s]: all consumers
    }
    __syncthreads();

    constexpr int WDv = D ? 2 : 1;
    constexpr int PF = NST - 1 - WDv;
    // prologue: stages 0..PF-1
    for (int kt = 0; kt < PF; kt++)
        stage_in<MJ, XNT, NV>(smem, kt, kt, tid, src, mb + kt * 8);

    // thread coords within the warpgroup (PTX wgmma A-fragment layout)
    const int lw = (tid >> 5) & 3;        // warp in wg: rows 16*lw + ...
    const int lane = tid & 31;
    const int r0l = wg * (64 * MJ) + lw * 16 + (lane >> 2);   // sf row, tile j adds 64j
    const int r1l = r0l + 8;

    constexpr int ACC = (XNT / 2) * MJ;   // f32 acc regs per thread
    float acc[ACC];
    unsigned bA[16 * MJ], bB[16 * MJ];
    // B-desc strides are layout constants: k-core slab stride = XNT*16B,
    // n-core (8-token) stride = 128B. (lbo/sbo args kept as an override: 0 = use these.)
    const unsigned lboe = lbo ? lbo : XNT * 16;
    const unsigned sboe = sbo ? sbo : 128;
    const unsigned long long dhi =
        ((unsigned long long)((lboe >> 4) & 0x3FFF) << 16) |
        ((unsigned long long)((sboe >> 4) & 0x3FFF) << 32);

    unsigned bC[D ? 16 * MJ : 16], bD[D ? 16 * MJ : 16];
    if (MODE == 1) {   // constant 1.0 A-fragments: pipeline-without-decode probe
#pragma unroll
        for (int i = 0; i < 16 * MJ; i++) { bA[i] = 0x3C003C00u; bB[i] = 0x3C003C00u; }
        if constexpr (D) {
#pragma unroll
            for (int i = 0; i < 16 * MJ; i++) { bC[i] = 0x3C003C00u; bD[i] = 0x3C003C00u; }
        }
    }
    // Banks bA..bD are COMPILE-TIME selected: a runtime abank[kt&1] demotes the
    // fragments to local memory and the async wgmma then reads reused temp regs.
    Pipe p;
    p.sl = 0; p.cph = 0;
    p.psl = PF % NST; p.pround = PF / NST;
    p.rsl = NST - WDv;
    p.mb = mb;
    if constexpr (D) {
        for (int kt = 0; kt < NKT; kt += 4) {
            iter_body<GATED, TRN, MODE, NST, MJ, 2, XNT, NV>(smem, kt, tid, src, r0l, r1l, acc, bA, sbase, dhi, NKT, p);
            iter_body<GATED, TRN, MODE, NST, MJ, 2, XNT, NV>(smem, kt + 1, tid, src, r0l, r1l, acc, bB, sbase, dhi, NKT, p);
            iter_body<GATED, TRN, MODE, NST, MJ, 2, XNT, NV>(smem, kt + 2, tid, src, r0l, r1l, acc, bC, sbase, dhi, NKT, p);
            iter_body<GATED, TRN, MODE, NST, MJ, 2, XNT, NV>(smem, kt + 3, tid, src, r0l, r1l, acc, bD, sbase, dhi, NKT, p);
        }
    } else {
        for (int kt = 0; kt < NKT; kt += 2) {
            iter_body<GATED, TRN, MODE, NST, MJ, 1, XNT, NV>(smem, kt, tid, src, r0l, r1l, acc, bA, sbase, dhi, NKT, p);
            iter_body<GATED, TRN, MODE, NST, MJ, 1, XNT, NV>(smem, kt + 1, tid, src, r0l, r1l, acc, bB, sbase, dhi, NKT, p);
        }
    }
    wgmma_wait<0>();
#pragma unroll
    for (int jj = 0; jj < MJ; jj++) {
        fence_bank(bA + jj * 16);
        fence_bank(bB + jj * 16);
    }
#pragma unroll
    for (int a0 = 0; a0 < ACC; a0 += 64) fence_acc(acc + a0);
    if constexpr (D) {
#pragma unroll
        for (int jj = 0; jj < MJ; jj++) { fence_bank(bC + jj * 16); fence_bank(bD + jj * 16); }
    }
    __syncthreads();

    const int t4 = (lane & 3) * 2;        // acc cols 8j + t4 (+1)
    constexpr int NJ = NV / 8;            // n8 blocks per m64 tile (computed columns)
    if (GATED) {
        // rows: r0 = gate feature f, r1 = up of the SAME f (offline row pairing)
        const float gsc = gs[e] * 16384.0f;          // 2^14 decode comp + global scale
        __half* ism = reinterpret_cast<__half*>(smem);   // [XNT tok][MJ*64 feat]
#pragma unroll
        for (int jj = 0; jj < MJ; jj++) {
            const int fl = wg * (MJ * 32) + jj * 32 + lw * 8 + (lane >> 2);
            const float* ac = acc + jj * (XNT / 2);
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                float g0 = ac[4 * j] * gsc, g1 = ac[4 * j + 1] * gsc;
                float u0 = ac[4 * j + 2] * gsc, u1 = ac[4 * j + 3] * gsc;
                float i0 = g0 / (1.f + __expf(-g0)) * u0 * 0.015625f;   // x 2^-6
                float i1 = g1 / (1.f + __expf(-g1)) * u1 * 0.015625f;
                int tok = 8 * j + t4;
                ism[tok * (MJ * 64) + fl] = __float2half_rn(i0);
                ism[(tok + 1) * (MJ * 64) + fl] = __float2half_rn(i1);
            }
        }
        __syncthreads();
        // inter is written PRE-TILED for gg2: MJ tile images (64 features each).
        char* op = reinterpret_cast<char*>(out) + ((size_t)pid_m * (NWT * MJ) + wt * MJ) * XBf(XNT);
#pragma unroll
        for (int m = 0; m < MJ; m++)
#pragma unroll
            for (int i = 0; i < XNT / 32; i++) {
                int c = i * 256 + tid;                   // c = kc*XNT + t
                int t = c & (XNT - 1), kc = c / XNT;
                if (NV == XNT || t < NV)
                *reinterpret_cast<uint4*>(op + m * XBf(XNT) + c * 16) =
                    *reinterpret_cast<const uint4*>(ism + t * (MJ * 64) + m * 64 + kc * 8);
            }
    } else {
        const float sc2 = 1048576.0f;                // 2^14 decode comp * 2^6 inter comp
        __nv_bfloat16* ysm = reinterpret_cast<__nv_bfloat16*>(smem);  // [XNT tok][MJ*128 feat]
#pragma unroll
        for (int jj = 0; jj < MJ; jj++) {
            const int f0 = wg * (MJ * 64) + jj * 64 + lw * 16 + (lane >> 2);
            const float* ac = acc + jj * (XNT / 2);
#pragma unroll
            for (int j = 0; j < NJ; j++) {
                int tok = 8 * j + t4;
                ysm[tok * (MJ * 128) + f0] = __float2bfloat16_rn(ac[4 * j] * sc2);
                ysm[(tok + 1) * (MJ * 128) + f0] = __float2bfloat16_rn(ac[4 * j + 1] * sc2);
                ysm[tok * (MJ * 128) + f0 + 8] = __float2bfloat16_rn(ac[4 * j + 2] * sc2);
                ysm[(tok + 1) * (MJ * 128) + f0 + 8] = __float2bfloat16_rn(ac[4 * j + 3] * sc2);
            }
        }
        __syncthreads();
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
        for (int i = 0; i < 8 * MJ * (XNT / 128); i++) {
            int c = tid * (8 * MJ * (XNT / 128)) + i;    // (tok, ch) over [XNT][16*MJ]
            int tok = c / (16 * MJ), ch = c % (16 * MJ);
            int rid = sorted_ids[pid_m * XNT + tok];
            if (rid < numel)
                *reinterpret_cast<uint4*>(yp + (size_t)rid * (NWT * MJ * 128) + wt * (MJ * 128) + ch * 8) =
                    *reinterpret_cast<const uint4*>(ysm + tok * (MJ * 128) + ch * 8);
        }
    }
  };
    if constexpr (NW && XNT == 256) {
        const int nv = block_nv(sorted_ids + (size_t)pid_m * XNT, numel);
        if (nv == 256) body(std::integral_constant<int, 256>{});
        else if (nv == 128) body(std::integral_constant<int, 128>{});
        else body(std::integral_constant<int, 64>{});
    } else {
        body(std::integral_constant<int, XNT>{});
    }
}

// ------------------------------------------------------------------ x gather
// bf16 x rows -> fp16 tile images ([kc][t] 16B chunks per (block, kt)), via an
// smem bounce: row-coalesced loads, linear 32KB stores. (Triton versions of this
// transpose measured 527-741us at 16K tokens; floor is ~95us.)
template <int BM>
__global__ void __launch_bounds__(256) xg_gather(
    const __nv_bfloat16* __restrict__ x, __half* __restrict__ xt,
    const int* __restrict__ sorted_ids, const int* __restrict__ block_experts,
    const int* __restrict__ n_padded, int numel, int topk, int K) {
    extern __shared__ __align__(16) char sm[];           // [8 kc][BM][16B]
    const int pid = blockIdx.y, kt = blockIdx.x;   // kt fastest: full x rows per wave
    // moe_align's worst-case grid covers all 256 experts' blocks: only LOCAL
    // routed blocks are ever read by the GEMMs (without this guard the gather
    // did 5.6x the work at the 16K shapes: 640us vs 115us)
    if (pid * BM >= *n_padded) return;
    const int e = block_experts[pid];
    if (e < 0 || e >= 32) return;
    const int tid = threadIdx.x;
    constexpr int NC = BM * 8;
    constexpr int NI = NC / 256;          // 4 (BM=128) or 8 (BM=256)
    const size_t obase = ((size_t)pid * gridDim.x + kt) * (size_t)(BM * 64);
    // batch the loads: rid -> x-row is a 2-deep dependent miss chain; issuing
    // all NI chains independently keeps NI loads in flight per thread
    // (the serial version measured 519us at 16K tokens; floor ~95us).
    int rids[NI];
#pragma unroll
    for (int i = 0; i < NI; i++) rids[i] = sorted_ids[pid * BM + ((i * 256 + tid) >> 3)];
    uint4 raw[NI];
#pragma unroll
    for (int i = 0; i < NI; i++) {
        int c = i * 256 + tid;
        if (rids[i] < numel)   // topk == 8 (host-asserted): shift, not IDIV
            raw[i] = *reinterpret_cast<const uint4*>(
                x + (size_t)(rids[i] >> 3) * K + kt * 64 + (c & 7) * 8);
        else
            raw[i] = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < NI; i++) {
        int c = i * 256 + tid;
        int r = c >> 3, kc = c & 7;
        __half2 h[4];
        if (rids[i] < numel) {
            const __nv_bfloat162* s = reinterpret_cast<const __nv_bfloat162*>(&raw[i]);
#pragma unroll
            for (int j = 0; j < 4; j++) h[j] = __float22half2_rn(__bfloat1622float2(s[j]));
        } else {
#pragma unroll
            for (int j = 0; j < 4; j++) h[j] = __float2half2_rn(0.f);
        }
        *reinterpret_cast<uint4*>(sm + ((size_t)kc * BM + r) * 16) = *reinterpret_cast<const uint4*>(h);
    }
    __syncthreads();
    const uint4* s4 = reinterpret_cast<const uint4*>(sm);
    uint4* d4 = reinterpret_cast<uint4*>(xt + obase);
#pragma unroll
    for (int i = 0; i < NI; i++) { int c = i * 256 + tid; d4[c] = s4[c]; }
}

void gather(torch::Tensor x, torch::Tensor xt, torch::Tensor sorted_ids, torch::Tensor block_experts,
            torch::Tensor n_padded, int64_t num_pid_m, int64_t numel, int64_t topk, int64_t bm) {
    const int K = x.size(1);
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(xg_gather<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
        cudaFuncSetAttribute(xg_gather<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
        set = true;
    }
    dim3 grid(K / 64, num_pid_m);
    auto fn = (bm == 128) ? xg_gather<128> : xg_gather<256>;
    fn<<<grid, 256, bm * 8 * 16, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__half*>(xt.data_ptr()),
        sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(), n_padded.data_ptr<int>(),
        numel, topk, K);
}

// ------------------------------------------------------------ staging microbench
// Isolates the cp.async staging rate of the exact X+W+sf pattern.
// variant bit0: 1 = linear global source (contiguous per CTA) instead of X rows
// variant bit1: 1 = linear smem dst (no [kc][t] layout)
// variant bit2: 1 = sync per iter (wait<NST-3> + barrier) else wait-at-end only
__global__ void __launch_bounds__(256, 1) probe_cpa(
    const __half* __restrict__ xg, const uint4* __restrict__ wm,
    const unsigned* __restrict__ sfp, float* __restrict__ sink,
    int niter, int variant, int K) {
    extern __shared__ __align__(1024) char smem[];
    const int tid = threadIdx.x;
    const size_t xbase = (size_t)(blockIdx.x % 188) * XN * K;
    const uint4* wsrc = wm + (size_t)(blockIdx.x % 2048) * 256;
    const unsigned* ssrc = sfp + (size_t)(blockIdx.x % 2048) * 128;
    int sl = 0;
    for (int kt = 0; kt < niter; kt++) {
        char* st = smem + sl * SB;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            int c = i * 256 + tid;
            if (variant & 1) {
                cpa16(st + c * 16, xg + xbase + (size_t)(kt % 8) * (XN * BK) + c * 8);
            } else {
                int kc = c & 7, t = c >> 3;
                char* dst = (variant & 2) ? st + c * 16 : st + kc * (XN * 16) + t * 16;
                cpa16(dst, xg + xbase + (size_t)t * K + (kt % 64) * BK + kc * 8);
            }
        }
        cpa16(st + XB + tid * 16, wsrc + (size_t)(kt % 64) * 256 + tid);
        if (tid < 128) cpa4(st + XB + WB + tid * 4, ssrc + (size_t)(kt % 64) * 128 + tid);
        cpa_commit();
        if (variant & 4) {
            cpa_wait<5>();
            __syncthreads();
        }
        sl++; if (sl == 8) sl = 0;
    }
    cpa_wait<0>();
    __syncthreads();
    if (tid == 0) sink[blockIdx.x] = *reinterpret_cast<float*>(smem);
}

void probe_copy(torch::Tensor xg, torch::Tensor wm, torch::Tensor sfp, torch::Tensor sink,
                int64_t grid, int64_t niter, int64_t variant, int64_t K) {
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(probe_cpa, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * SB);
        set = true;
    }
    probe_cpa<<<grid, 256, 8 * SB, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(xg.data_ptr()),
        reinterpret_cast<const uint4*>(wm.data_ptr()),
        reinterpret_cast<const unsigned*>(sfp.data_ptr()),
        sink.data_ptr<float>(), niter, variant, K);
}

// ------------------------------------------------------------------ launchers
template <int GATED, int MODE, int NST, int OCC, int MJ, int D = 0, int XNT = 128, int NW = 0>
static void launch(const torch::Tensor& xg, const torch::Tensor& wm, const torch::Tensor& sfp,
                   const float* gs, void* out, const int* sorted_ids,
                   const torch::Tensor& block_experts, const torch::Tensor& n_padded,
                   int num_pid_m, int numel, unsigned lbo, unsigned sbo, int gsz = 8) {
    const int NWT = wm.size(1), NKT = wm.size(2);
    static bool attr_set = false;
    auto fn = wg_moe<GATED, 0, MODE, NST, OCC, MJ, D, XNT, NW>;
    if (!attr_set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, NST * SBf(MJ, XNT) + 256);
        attr_set = true;
    }
    fn<<<num_pid_m * NWT, 256, NST * SBf(MJ, XNT) + 256, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(xg.data_ptr()),
        reinterpret_cast<const uint4*>(wm.data_ptr()),
        reinterpret_cast<const unsigned*>(sfp.data_ptr()),
        gs, out, sorted_ids,
        block_experts.data_ptr<int>(), n_padded.data_ptr<int>(),
        num_pid_m, NWT, NKT, numel, lbo, sbo, gsz);
}

// cfg codes: 4 = XN128/MJ1/NST4/2 CTAs-per-SM; 8 = XN128/MJ1/NST8;
// 25 = XN128/MJ2/NST5; 50 = XN256/MJ1/NST4; 51 = XN256/MJ1/NST5.
#define GG_DISPATCH(G, OUTP, SIDS, NUMEL) \\
    if (cfg == 52) \\
        launch<G, 0, 6, 1, 1, 0, 256>(xg, wm, sfp, gsp, OUTP, SIDS, block_experts, \\
                                      n_padded, num_pid_m, NUMEL, lbo, sbo, (int)gsz); \\
    else \\
        TORCH_CHECK(false, "wg: cfg trimmed (v16t): ", cfg);

void gg1(torch::Tensor xg, torch::Tensor wm, torch::Tensor sfp, torch::Tensor gs,
         torch::Tensor inter, torch::Tensor block_experts, torch::Tensor n_padded,
         int64_t num_pid_m, int64_t cfg, int64_t lbo, int64_t sbo, int64_t gsz) {
    const float* gsp = gs.data_ptr<float>();
    GG_DISPATCH(1, inter.data_ptr(), nullptr, 0)
}

// gg1 at cfg 52 (XN256/NST6) with the per-block wgmma width (needs sorted_ids for the valid prefix).
void gg1n(torch::Tensor xg, torch::Tensor wm, torch::Tensor sfp, torch::Tensor gs,
          torch::Tensor inter, torch::Tensor sorted_ids, torch::Tensor block_experts, torch::Tensor n_padded,
          int64_t num_pid_m, int64_t numel, int64_t gsz) {
    launch<1, 0, 6, 1, 1, 0, 256, 1>(xg, wm, sfp, gs.data_ptr<float>(), inter.data_ptr(), sorted_ids.data_ptr<int>(),
                                     block_experts, n_padded, (int)num_pid_m, (int)numel, 0u, 0u, (int)gsz);
}

void gg1p(torch::Tensor xg, torch::Tensor wm, torch::Tensor sfp, torch::Tensor gs,
          torch::Tensor inter, torch::Tensor block_experts, torch::Tensor n_padded,
          int64_t num_pid_m, int64_t mode, int64_t lbo, int64_t sbo) {
    TORCH_CHECK(false, "wg: gg1p trimmed (v16t)");
}

void gg2(torch::Tensor xg, torch::Tensor wm, torch::Tensor sfp,
         torch::Tensor y, torch::Tensor sorted_ids, torch::Tensor block_experts,
         torch::Tensor n_padded, int64_t num_pid_m, int64_t numel,
         int64_t cfg, int64_t lbo, int64_t sbo, int64_t gsz) {
    TORCH_CHECK(false, "wg: gg2 trimmed (v16t)");
}
"""


def get_ext():
    global _EXT
    if _EXT is None:
        # wgmma requires the sm_90a feature target; torch otherwise emits compute_90
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="wg_moe_v10x_t16",
            cpp_sources="void gg1(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t);\\n"
                        "void gg1p(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);\\n"
                        "void gg2(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);\\n"
                        "void probe_copy(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);\\n"
                        "void gather(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);",
            cuda_sources=_CUDA_SRC, functions=["gg1", "gg1p", "gg2", "probe_copy", "gather"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "--ptxas-options=-v",
                               "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=os.environ.get("WG_VERBOSE", "0") == "1")
    return _EXT


# Locked by the box descriptor sweep (bench_wg.py --sweep, 10-23): B tile stored
# as [kc 0..7][tok 0..127] 16B chunks => trans-b=0, k-core stride (LBO) 2048B,
# n-core stride (SBO) 128B; rel 6.5e-5 vs f32 reference of the exact math.
LBO = int(os.environ.get("WG_LBO", "0"))   # 0 = derive from XNT in-kernel
SBO = int(os.environ.get("WG_SBO", "0"))
CFG1 = int(os.environ.get("WG_CFG1", "52"))
CFG2 = int(os.environ.get("WG_CFG2", "52"))
GSZ = int(os.environ.get("WG_GSZ", "1"))      # rasterization group (blocks per w-tile sweep)


# ------------------------------------------------------------------ tile helpers

def tile_x(x2d: torch.Tensor, xn: int = 128) -> torch.Tensor:
    """[rows, K] fp16 (rows mult of xn, K mult of 64) -> per-(block, kt) stage
    images: [rows/xn, K/64, 8 kc, xn t, 8 el] contiguous."""
    R, K = x2d.shape
    return x2d.view(R // xn, xn, K // 64, 8, 8).permute(0, 2, 3, 1, 4).contiguous()


def untile_x(xt: torch.Tensor) -> torch.Tensor:
    """inverse of tile_x: [B, NK, 8, 128, 8] -> [B*128, NK*64]."""
    B, NK, KC, T, E = xt.shape
    return xt.permute(0, 3, 1, 2, 4).reshape(B * T, NK * KC * E)


# ------------------------------------------------------------------ offline packers

def pack_wg(w_u8: torch.Tensor, sf_u8: torch.Tensor, gated: bool, mj: int = 1):
    """Permute packed NVFP4 into the wgmma A-fragment order (pure nibble/byte
    reordering - the NVFP4 encoding is unchanged).

    w_u8 [E, R, K/2] uint8 (lo nibble = even k), sf_u8 [E, R, K/16] uint8 (e4m3).
    Returns wm [E, NWT, NKT, mj*256, 16] uint8, sfp [E, NWT, NKT, mj*128, 4] uint8.

    Thread tid (0..255): wg=tid>>7, warp lw=(tid>>5)&3, lane l=tid&31, g=l>>2,
    t=l&3; m64 tile j (0..mj-1). Per (kt, q): u32 nibbles n0..n7 =
    (R0,kb),(R1,kb),(R0,kb+8),(R1,kb+8),(R0,kb+1),(R1,kb+1),(R0,kb+9),(R1,kb+9),
    kb = kt*64+q*16+2t, so dq8 emits the m64k16 A fragment a0..a3 directly
    (warp lw owns rows 16lw..16lw+15 of tile j; R0 row 16lw+g, R1 row +8).
    gated: wgmma row r = gate feature f, row r+8 = up of the SAME f:
      f = wt*(64*mj) + (wg*mj+j)*32 + 8*lw + g; R0 = f, R1 = R/2 + f.
    plain: R0 = wt*(128*mj) + (wg*mj+j)*64 + 16*lw + g, R1 = R0 + 8.
    sfp[(wt,kt)][lr][b] = sf(srcrow(lr), kt*4+b), lr = wg*(64*mj)+j*64+16lw+g(+8)."""
    E, R, KB = w_u8.shape
    K = 2 * KB
    dev = w_u8.device
    NWT, NKT = R // (128 * mj), K // 64
    half = R // 2

    tid = torch.arange(256, device=dev)
    wg, lw, l = tid >> 7, (tid >> 5) & 3, tid & 31
    g, t = l >> 2, l & 3
    j_i = torch.arange(mj, device=dev).view(mj, 1)
    if gated:
        f = (wg * mj).view(1, 256) * 32 + j_i * 32 + (8 * lw + g).view(1, 256)   # [mj, 256]
        r0_base, r1_base, f_mult = f, half + f, 64 * mj
    else:
        r0 = (wg * mj).view(1, 256) * 64 + j_i * 64 + (16 * lw + g).view(1, 256)
        r0_base, r1_base, f_mult = r0, r0 + 8, 128 * mj
    kt_i = torch.arange(NKT, device=dev).view(NKT, 1, 1, 1)
    q_i = torch.arange(4, device=dev).view(1, 1, 1, 4)
    kb = kt_i * 64 + q_i * 16 + 2 * t.view(1, 1, 256, 1)            # [NKT, 1, 256, 4]
    kb = kb.expand(NKT, mj, 256, 4)
    r0e = r0_base.view(1, mj, 256, 1).expand(NKT, mj, 256, 4)
    r1e = r1_base.view(1, mj, 256, 1).expand(NKT, mj, 256, 4)
    rows = torch.stack([r0e, r1e, r0e, r1e, r0e, r1e, r0e, r1e], dim=-1)
    ks = torch.stack([kb, kb, kb + 8, kb + 8, kb + 1, kb + 1, kb + 9, kb + 9], dim=-1)
    wt_i = torch.arange(NWT, device=dev).view(NWT, 1, 1, 1, 1, 1)
    rows = rows.view(1, NKT, mj, 256, 4, 8) + wt_i * f_mult          # [NWT, NKT, mj, 256, 4, 8]
    ks = ks.view(1, NKT, mj, 256, 4, 8).expand(NWT, NKT, mj, 256, 4, 8)
    bidx = rows.long() * KB + (ks >> 1)
    shift = ((ks & 1) * 4).to(torch.uint8)
    bidx = bidx.reshape(-1, 8)
    shift = shift.reshape(-1, 8)

    wm = torch.empty((E, NWT, NKT, mj * 256, 16), dtype=torch.uint8, device=dev)
    for e in range(E):
        nib = (w_u8[e].reshape(-1)[bidx] >> shift) & 0xF
        u32 = torch.zeros(bidx.shape[0], dtype=torch.int32, device=dev)
        for s in range(8):
            u32 |= nib[:, s].to(torch.int32) << (4 * s)
        # row order of bidx = (wt, kt, j, tid, q); LE bytes -> [NWT, NKT, mj*256, 16]
        wm[e] = u32.view(torch.uint8).view(NWT, NKT, mj * 256, 16)
    del bidx, shift

    # sf rows: local row lr -> source row
    lr = torch.arange(128 * mj, device=dev)
    wgr, rem = lr // (64 * mj), lr % (64 * mj)
    jr, m = rem >> 6, rem & 63
    lwr, gm = m >> 4, m & 15
    gr, hr = gm & 7, gm >> 3
    wt_r = torch.arange(NWT, device=dev).view(NWT, 1)
    if gated:
        fr = (wgr * mj + jr) * 32 + 8 * lwr + gr                      # [128*mj]
        src_r = torch.where(hr.bool(), half + fr, fr).view(1, -1) + wt_r * (64 * mj)
    else:
        rr = (wgr * mj + jr) * 64 + 16 * lwr + gr + 8 * hr
        src_r = rr.view(1, -1) + wt_r * (128 * mj)
    sfp = sf_u8[:, src_r.reshape(-1), :].view(E, NWT, 128 * mj, NKT, 4).permute(0, 1, 3, 2, 4).contiguous()
    return wm, sfp


# ------------------------------------------------------------------ host wrappers

def run_gg1(ext, xg_t, wm, sfp, gs, block_experts, n_padded, num_pid_m, cfg=None):
    nkt2 = wm.shape[1] * (2 if wm.shape[3] == 512 else 1)   # inter k-tiles = features/64
    inter_t = torch.empty((num_pid_m, nkt2, 8, 128, 8), dtype=torch.float16, device=xg_t.device)
    ext.gg1(xg_t, wm, sfp, gs, inter_t, block_experts, n_padded, num_pid_m,
            CFG1 if cfg is None else cfg, LBO, SBO, GSZ)
    return inter_t


def run_gg2(ext, inter_t, wm, sfp, y, sorted_ids, block_experts, n_padded, num_pid_m, numel, cfg=None):
    ext.gg2(inter_t, wm, sfp, y, sorted_ids, block_experts, n_padded, num_pid_m, numel,
            CFG2 if cfg is None else cfg, LBO, SBO, GSZ)
    return y
''', 'wg_kernel_inline', 'exec'), _wg_ns)
wg_kernel = _types.SimpleNamespace(**_wg_ns)

_wg12_ns = {}
exec(compile(r'''# okc: GEMM-lane module for muse_prefill_layer v12 (wg_kernel.py successor)
"""wgmma W4A16 grouped GEMM, persistent producer/consumer rewrite of wg_kernel.py.

What changed vs wg_kernel.py (v10, court-certified 1.2555-1.2602 raw) and WHY
(every item from the measured record in LOG.md):
  1. PERSISTENT ITEMS. v10 launched num_pid_m*NWT CTAs (6144 at F): each paid
     pipeline fill (4-5 stage latencies) + drain + epilogue serially = measured
     ~6-8%/CTA, plus 46.5-wave quantization tails. Here grid=132 CTAs iterate
     items (pid_m, wt) with the SAME rolling mbarrier ring across item
     boundaries (the wgm.py pattern, court-proven on muse_moe_w4a16): fill is
     paid once per CTA, the producer prefetches the NEXT item's k-tiles while
     consumers run the current item's epilogue.
  2. tid0 staging cursor, persistent ACROSS items (prefetch distance NST-1-WD
     crosses item boundaries). A dedicated 288-thread producer-warp variant was
     built first and REJECTED by measurement (10-23): 3 warpgroup slots divide
     the 64K-reg file by 384 -> ptxas caps at 168 regs, acc[128] spills
     (REG:167 STACK:16), decode exposure +553us at F. 256 threads keep 215/0.
  3. MERGED W|sf PACK: one contiguous 4608B block per (wt, kt) -> 2 TMA bulk
     ops per k-tile instead of 3 (wgm's measured "ops*c1 + bytes/c2" law; the
     512B sf op was pure op-count overhead).
  4. Separate 16KB EPILOGUE smem region (epilogue in token-range passes), so
     in-flight stages are never aliased by the epilogue bounce. Cost: NST 6->5
     (ring 189KB + EPI 16KB + barriers <= 227KB smem). The producer's cross-item
     prefetch more than covers the lost static depth at item boundaries.
Unchanged (proven): dq8 e2m1 decode in the wgmma shadow, hw e4m3 sf cvt,
m64n256k16 wgmma with A in registers, [kc][t] 16B-chunk B images (contiguous
128B core matrices -> conflict-free descriptor fetch WITHOUT swizzle: an 8x8
fp16 core = 128B linear in this layout, so XOR swizzle has nothing to fix),
compile-time bank selection, fence discipline, gsz rasterization option.

Weights-rule compliance: identical class to v10 - prepare() stores only
permuted e2m1 nibbles + permuted e4m3 scale bytes (pure reordering).
"""

import os
import torch

_EXT = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define DINL __device__ __forceinline__

DINL void cpa_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
// No "memory" clobber on the wait (measured: the clobber serializes decode of
// iter kt+1 behind group kt-1; the next LDS is anchored by the mbarrier wait).
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }

DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
}
DINL void bulk_g2s(void* smem_dst, const void* gsrc, unsigned bytes, unsigned bar) {
    unsigned sd = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_bank(unsigned* b) {
#pragma unroll
    for (int i = 0; i < 16; i++) fence_u(b[i]);
}
DINL void fence_acc(float* d) {
#pragma unroll
    for (int i = 0; i < 64; i++) asm volatile("" : "+f"(d[i]));
}

DINL __half2 u32h2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DINL unsigned h2u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }

DINL void dq8(unsigned t, __half2 d[4]) {
    unsigned o0 = ((t * 512u)  & 0x0E000E00u) | ((t * 4096u) & 0x80008000u);
    unsigned o1 = ((t * 32u)   & 0x0E000E00u) | ((t * 256u)  & 0x80008000u);
    unsigned o2 = ((t * 2u)    & 0x0E000E00u) | ((t * 16u)   & 0x80008000u);
    unsigned o3 = ((t >> 3)    & 0x0E000E00u) | ( t          & 0x80008000u);
    d[0] = u32h2(o0); d[1] = u32h2(o1); d[2] = u32h2(o2); d[3] = u32h2(o3);
}

DINL __half2 sfh2(unsigned short v) {
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return u32h2(r);
}

// wgmma.mma_async m64n256k16 f32 += f16(A regs) x f16(B desc).
DINL void wgmma256(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %134, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},"
        "{%128,%129,%130,%131}, %132, p, 1, 1, %133;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(0), "r"(accum));
}


// narrow-block wgmmas (prefixes of the n256 accumulator / smem layouts)
DINL void wgmma128(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %70, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.f16.f16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        "{%64,%65,%66,%67}, %68, p, 1, 1, %69;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]),
          "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]),
          "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]),
          "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(0), "r"(accum));
}
DINL void wgmma64(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %38, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1, %37;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(0), "r"(accum));
}

// wgmma n covering a 256-token block's valid prefix (moe_align pads each expert's range at its end).
DINL int block_nv(const int* sid, int numel) {
    return (sid[128] < numel) ? 256 : (sid[64] < numel) ? 128 : 64;
}

// ------------------------------------------------------------- geometry
constexpr int XNT = 256;                 // tokens per tile (wgmma n)
constexpr int BK  = 64;                  // k per stage (= 4 wgmma k16)
constexpr int XB  = XNT * BK * 2;        // 32768 X bytes per (block, kt)
constexpr int WSB = 4608;                // merged W(4096)+sf(512) per (wt, kt)
constexpr int SB  = XB + WSB;            // 37376 stage stride (16B-aligned)
constexpr int EPIB = 4096;               // epilogue bounce (after 96B barriers)
// smem = NST*SB + 96 (mbarriers) + EPIB; NST=6 -> 228448 <= 232448 sm_90 cap
constexpr int WD  = 1;                   // wgmma cooling depth


// MODE: 0 full | 1 no-decode (constant A) | 2 no-mma | 3 copy-only.
// NST: ring slots. 256 threads (2 consumer WGs); tid0 owns the staging cursor.
// (A 288-thread producer-warp variant was measured 10-23 and REJECTED: 288
// threads occupy 3 warpgroup slots -> the 64K register file divides by 384 ->
// ptxas caps at 168 regs and the acc[128]+banks spill to stack (REG:167
// STACK:16 vs this shape's 215/0); decode exposure went +553us at F.)
// NW: per-block wgmma n (block_nv); the producer stages only the n needed columns of each k-core slab.
template <int GATED, int MODE, int NST, int NW = 0>
__global__ void __launch_bounds__(256, 1) wg12(
    const __half* __restrict__ xg,       // tiled stage images [num_pid_m, NKT, 8, XNT, 8]
    const char* __restrict__ wsf,        // [E, NWT, NKT, 4608] merged W|sf
    const float* __restrict__ gs,        // [E] global scales (GATED)
    void* __restrict__ out,              // GATED: inter images; else bf16 y
    const int* __restrict__ sorted_ids,
    const int* __restrict__ block_experts,
    const int* __restrict__ n_padded,
    int num_pid_m, int NWT, int NKT, int numel, int gsz)
{
    extern __shared__ __align__(1024) char smem[];
    const int tid = threadIdx.x;
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SB;        // 2*NST*8 <= 96 bytes
    const int n_items = num_pid_m * NWT;
    const int npadded = *n_padded;
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);                  // full[s]: producer expect_tx
        mbar_init(mb + NST * 8 + tid * 8, 256);      // empty[s]: 256 consumers
    }
    __syncthreads();

    // item -> (pid_m, wt): same rasterization math as v10's grid decode.
    // gsz=1: wt fastest within one block (X image of ~2 blocks stays L2-hot
    // across the 132 CTAs' concurrent window).
#define ITEM_DECODE(item, pid_m, wt)                        \
    int pid_m, wt;                                          \
    {                                                       \
        const int grp = (item) / (gsz * NWT);               \
        const int rem = (item) % (gsz * NWT);               \
        const int first = grp * gsz;                        \
        const int size = min(num_pid_m - first, gsz);       \
        pid_m = first + rem % size;                         \
        wt = rem / size;                                    \
    }

    // --------- tid0 staging cursor (persistent across items, distance PF) ----
    // State lives in tid0's registers; one stage_step per consumed k-tile keeps
    // the ring NST-1-WD ahead, crossing item boundaries (incl. dead-item skips).
    constexpr int WDv = WD;
    constexpr int PF = NST - 1 - WDv;
    int p_item = (int)blockIdx.x - (int)gridDim.x;
    int p_kt = NKT - 1, psl = 0, pround = 0, p_done = 0, p_nv = XNT;
    const char* p_xsrc = nullptr;
    const char* p_wsrc = nullptr;
    auto stage_step = [&]() {            // tid0 only
        if (p_done) return;
        p_kt++;
        if (p_kt == NKT) {
            p_kt = 0;
            int e = -1;
            do {
                p_item += gridDim.x;
                if (p_item >= n_items) break;
                ITEM_DECODE(p_item, pm, wt_)
                e = (pm * XNT < npadded) ? block_experts[pm] : -1;
                if (e >= 0 && e < 32) {
                    p_xsrc = reinterpret_cast<const char*>(xg) + (size_t)pm * NKT * XB;
                    p_wsrc = wsf + ((size_t)e * NWT + wt_) * (size_t)NKT * WSB;
                    if (NW) p_nv = block_nv(sorted_ids + (size_t)pm * XNT, numel);
                }
            } while (e < 0 || e >= 32);
            if (p_item >= n_items) { p_done = 1; return; }
        }
        if (pround > 0) mbar_wait(mb + NST * 8 + psl * 8, (pround - 1) & 1);
        char* st = smem + psl * SB;
        mbar_expect_tx(mb + psl * 8, (p_nv == XNT ? XB : 8 * p_nv * 16) + WSB);
        if (p_nv == XNT) {
            bulk_g2s(st, p_xsrc + (size_t)p_kt * XB, XB, mb + psl * 8);
        } else {   // the first p_nv tokens of each of the 8 k-core slabs
            for (int kc = 0; kc < 8; kc++)
                bulk_g2s(st + kc * (XNT * 16), p_xsrc + (size_t)p_kt * XB + kc * (XNT * 16), p_nv * 16,
                         mb + psl * 8);
        }
        bulk_g2s(st + XB, p_wsrc + (size_t)p_kt * WSB, WSB, mb + psl * 8);
        psl++; if (psl == NST) { psl = 0; pround++; }
    };
    if (tid == 0)
        for (int i = 0; i < PF; i++) stage_step();

    // --------------------------------------------------- 2 consumer warpgroups
    const int wg = tid >> 7;
    const int lw = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int r0l = wg * 64 + lw * 16 + (lane >> 2);
    const int r1l = r0l + 8;
    const int t4 = (lane & 3) * 2;
    int sl = 0, cph = 0;                 // consume cursor
    int rsl = 0;                         // release cursor = slot of (gk - WD)
    int gk = 0;                          // global k-tile counter across items
    const unsigned long long dhi =
        ((unsigned long long)(((unsigned)(XNT * 16) >> 4) & 0x3FFF) << 16) |
        ((unsigned long long)((128 >> 4) & 0x3FFF) << 32);

    for (int item = blockIdx.x; item < n_items; item += gridDim.x) {
        ITEM_DECODE(item, pid_m, wt)
        if (pid_m * XNT >= npadded) continue;
        const int e = block_experts[pid_m];
        if (e < 0 || e >= 32) continue;

        float acc[128];
        unsigned bA[16], bB[16];
        if (MODE == 1) {
#pragma unroll
            for (int i = 0; i < 16; i++) { bA[i] = 0x3C003C00u; bB[i] = 0x3C003C00u; }
        }
      auto run = [&](auto nvc) {
        constexpr int NV = decltype(nvc)::value;
        // banks compile-time selected (runtime index demotes to local = async UB)
        auto kstep = [&](int kt, unsigned (&ab)[16]) {
            if (tid == 0) stage_step();
            mbar_wait(mb + sl * 8, cph);
            if (MODE == 0 || MODE == 2) {
                const char* st = smem + sl * SB;
                uint4 w = *reinterpret_cast<const uint4*>(st + XB + tid * 16);
                unsigned sfr0 = *reinterpret_cast<const unsigned*>(st + XB + 4096 + r0l * 4);
                unsigned sfr1 = *reinterpret_cast<const unsigned*>(st + XB + 4096 + r1l * 4);
                const unsigned* wq = reinterpret_cast<const unsigned*>(&w);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    __half2 d[4];
                    dq8(wq[q], d);
                    __half2 sf2 = sfh2((unsigned short)__byte_perm(sfr0, sfr1, 0x0040 + 0x11 * q));
                    __half2 s0 = __half2half2(__low2half(sf2));
                    __half2 s1 = __half2half2(__high2half(sf2));
                    ab[4 * q + 0] = h2u32(__hmul2(d[0], s0));
                    ab[4 * q + 1] = h2u32(__hmul2(d[1], s1));
                    ab[4 * q + 2] = h2u32(__hmul2(d[2], s0));
                    ab[4 * q + 3] = h2u32(__hmul2(d[3], s1));
                }
            }
            if (MODE == 0 || MODE == 1) {
                unsigned xaddr = sbase + sl * SB;
                wgmma_fence();
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    unsigned long long db = dhi | ((xaddr + q * (XNT * 32)) >> 4 & 0x3FFF);
                    if constexpr (NV == 256) wgmma256(acc, ab + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
                    else if constexpr (NV == 128) wgmma128(acc, ab + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
                    else wgmma64(acc, ab + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
                }
                wgmma_commit();
                wgmma_wait<WD>();
            } else {
                fence_bank(ab);
            }
            // rolling release: slot of k-tile (gk - WD) is no longer read by any
            // in-flight group once wait<WD> passed. NEVER release at item end
            // (the next item's ksteps release the cooling slots - releasing
            // twice would corrupt the mbarrier count).
            if (gk >= WD) {
                mbar_arrive(mb + NST * 8 + rsl * 8);
                rsl++; if (rsl == NST) rsl = 0;
            }
            gk++;
            sl++; if (sl == NST) { sl = 0; cph ^= 1; }
        };
        for (int kt = 0; kt < NKT; kt += 2) {
            kstep(kt, bA);
            kstep(kt + 1, bB);
        }
        wgmma_wait<0>();
        fence_bank(bA); fence_bank(bB);
        fence_acc(acc); fence_acc(acc + 64);
        __syncthreads();

        char* eb = smem + NST * SB + 96; // 4KB epilogue bounce
        if (GATED) {
            const float gsc = gs[e] * 16384.0f;
            __half* ism = reinterpret_cast<__half*>(eb);    // [32 tok][64 feat] per pass
            const int fl = wg * 32 + lw * 8 + (lane >> 2);
            char* op = reinterpret_cast<char*>(out) + ((size_t)pid_m * NWT + wt) * XB;
#pragma unroll
            for (int p = 0; p < NV / 32; p++) {             // token eighths (computed columns)
#pragma unroll
                for (int j = 0; j < 4; j++) {
                    const int jg = p * 4 + j;
                    float g0 = acc[4 * jg] * gsc, g1 = acc[4 * jg + 1] * gsc;
                    float u0 = acc[4 * jg + 2] * gsc, u1 = acc[4 * jg + 3] * gsc;
                    float i0 = g0 / (1.f + __expf(-g0)) * u0 * 0.015625f;   // x 2^-6
                    float i1 = g1 / (1.f + __expf(-g1)) * u1 * 0.015625f;
                    int tl = 8 * j + t4;
                    ism[tl * 64 + fl] = __float2half_rn(i0);
                    ism[(tl + 1) * 64 + fl] = __float2half_rn(i1);
                }
                __syncthreads();
                {
                    int c = tid;                            // (kc, tl) over [8][32]
                    int kc = c >> 5, tl = c & 31;
                    *reinterpret_cast<uint4*>(op + ((size_t)kc * XNT + p * 32 + tl) * 16) =
                        *reinterpret_cast<const uint4*>(ism + tl * 64 + kc * 8);
                }
                __syncthreads();
            }
        } else {
            const float sc2 = 1048576.0f;                   // 2^14 * 2^6
            __nv_bfloat16* ysm = reinterpret_cast<__nv_bfloat16*>(eb);  // [16 tok][128 f] per pass
            const int f0 = wg * 64 + lw * 16 + (lane >> 2);
            __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(out);
#pragma unroll
            for (int p = 0; p < NV / 16; p++) {             // 16-token passes (computed columns)
#pragma unroll
                for (int j = 0; j < 2; j++) {
                    const int jg = p * 2 + j;
                    int tl = 8 * j + t4;
                    ysm[tl * 128 + f0]       = __float2bfloat16_rn(acc[4 * jg] * sc2);
                    ysm[(tl + 1) * 128 + f0] = __float2bfloat16_rn(acc[4 * jg + 1] * sc2);
                    ysm[tl * 128 + f0 + 8]       = __float2bfloat16_rn(acc[4 * jg + 2] * sc2);
                    ysm[(tl + 1) * 128 + f0 + 8] = __float2bfloat16_rn(acc[4 * jg + 3] * sc2);
                }
                __syncthreads();
                {
                    int c = tid;                            // (tl, ch) over [16][16]
                    int tl = c >> 4, ch = c & 15;
                    int rid = sorted_ids[pid_m * XNT + p * 16 + tl];
                    if (rid < numel)
                        *reinterpret_cast<uint4*>(yp + (size_t)rid * (NWT * 128) + wt * 128 + ch * 8) =
                            *reinterpret_cast<const uint4*>(ysm + tl * 128 + ch * 8);
                }
                __syncthreads();
            }
        }
      };
        if constexpr (NW) {
            const int nv = block_nv(sorted_ids + (size_t)pid_m * XNT, numel);
            if (nv == 256) run(std::integral_constant<int, 256>{});
            else if (nv == 128) run(std::integral_constant<int, 128>{});
            else run(std::integral_constant<int, 64>{});
        } else {
            run(std::integral_constant<int, 256>{});
        }
    }
}

// ------------------------------------------------------------------ x gather
// verbatim from wg_kernel.py (proven): bf16 rows -> fp16 [kc][t] tile images.
template <int BM>
__global__ void __launch_bounds__(256) xg_gather(
    const __nv_bfloat16* __restrict__ x, __half* __restrict__ xt,
    const int* __restrict__ sorted_ids, const int* __restrict__ block_experts,
    const int* __restrict__ n_padded, int numel, int topk, int K) {
    extern __shared__ __align__(16) char sm[];
    const int pid = blockIdx.y, kt = blockIdx.x;
    if (pid * BM >= *n_padded) return;
    const int e = block_experts[pid];
    if (e < 0 || e >= 32) return;
    const int tid = threadIdx.x;
    constexpr int NC = BM * 8;
    constexpr int NI = NC / 256;
    const size_t obase = ((size_t)pid * gridDim.x + kt) * (size_t)(BM * 64);
    int rids[NI];
#pragma unroll
    for (int i = 0; i < NI; i++) rids[i] = sorted_ids[pid * BM + ((i * 256 + tid) >> 3)];
    uint4 raw[NI];
#pragma unroll
    for (int i = 0; i < NI; i++) {
        int c = i * 256 + tid;
        if (rids[i] < numel)
            raw[i] = *reinterpret_cast<const uint4*>(
                x + (size_t)(rids[i] >> 3) * K + kt * 64 + (c & 7) * 8);
        else
            raw[i] = make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int i = 0; i < NI; i++) {
        int c = i * 256 + tid;
        int r = c >> 3, kc = c & 7;
        __half2 h[4];
        if (rids[i] < numel) {
            const __nv_bfloat162* s = reinterpret_cast<const __nv_bfloat162*>(&raw[i]);
#pragma unroll
            for (int j = 0; j < 4; j++) h[j] = __float22half2_rn(__bfloat1622float2(s[j]));
        } else {
#pragma unroll
            for (int j = 0; j < 4; j++) h[j] = __float2half2_rn(0.f);
        }
        *reinterpret_cast<uint4*>(sm + ((size_t)kc * BM + r) * 16) = *reinterpret_cast<const uint4*>(h);
    }
    __syncthreads();
    const uint4* s4 = reinterpret_cast<const uint4*>(sm);
    uint4* d4 = reinterpret_cast<uint4*>(xt + obase);
#pragma unroll
    for (int i = 0; i < NI; i++) { int c = i * 256 + tid; d4[c] = s4[c]; }
}

void gather(torch::Tensor x, torch::Tensor xt, torch::Tensor sorted_ids, torch::Tensor block_experts,
            torch::Tensor n_padded, int64_t num_pid_m, int64_t numel, int64_t topk, int64_t bm) {
    const int K = x.size(1);
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(xg_gather<128>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
        cudaFuncSetAttribute(xg_gather<256>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024);
        set = true;
    }
    dim3 grid(K / 64, num_pid_m);
    auto fn = (bm == 128) ? xg_gather<128> : xg_gather<256>;
    fn<<<grid, 256, bm * 8 * 16, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),
        reinterpret_cast<__half*>(xt.data_ptr()),
        sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(), n_padded.data_ptr<int>(),
        numel, topk, K);
}

// ------------------------------------------------------------------ launchers
template <int GATED, int MODE, int NST, int NW = 0>
static void launch(const torch::Tensor& xg, const torch::Tensor& wsf,
                   const float* gs, void* out, const int* sorted_ids,
                   const torch::Tensor& block_experts, const torch::Tensor& n_padded,
                   int num_pid_m, int numel, int gsz) {
    const int NWT = wsf.size(1), NKT = wsf.size(2);
    auto fn = wg12<GATED, MODE, NST, NW>;
    static int smem_set = 0;
    const int smem = NST * SB + 96 + EPIB;
    if (smem_set != smem) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        smem_set = smem;
    }
    fn<<<132, 256, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(xg.data_ptr()),
        reinterpret_cast<const char*>(wsf.data_ptr()),
        gs, out, sorted_ids,
        block_experts.data_ptr<int>(), n_padded.data_ptr<int>(),
        num_pid_m, NWT, NKT, numel, gsz);
}

// cfg = NST*10 + MODE: 50 full/NST5, 51 no-decode/NST5, 53 copy-only/NST5,
//                      40 full/NST4, 30 full/NST3.
#define WG12_DISPATCH(G, OUTP, SIDS, NUMEL) \
    if (cfg == 50) launch<G, 0, 5>(xg, wsf, gsp, OUTP, SIDS, block_experts, n_padded, num_pid_m, NUMEL, (int)gsz); \
    else TORCH_CHECK(false, "wg12: cfg trimmed (v16t): ", cfg);

void gg1(torch::Tensor xg, torch::Tensor wsf, torch::Tensor gs,
         torch::Tensor inter, torch::Tensor block_experts, torch::Tensor n_padded,
         int64_t num_pid_m, int64_t cfg, int64_t gsz) {
    TORCH_CHECK(false, "wg12: gg1 trimmed (v16t)");
}

// gg2 at cfg 50 with the per-block wgmma width.
void gg2n(torch::Tensor xg, torch::Tensor wsf,
          torch::Tensor y, torch::Tensor sorted_ids, torch::Tensor block_experts,
          torch::Tensor n_padded, int64_t num_pid_m, int64_t numel, int64_t gsz) {
    launch<0, 0, 5, 1>(xg, wsf, nullptr, y.data_ptr(), sorted_ids.data_ptr<int>(), block_experts, n_padded,
                       (int)num_pid_m, (int)numel, (int)gsz);
}

void gg2(torch::Tensor xg, torch::Tensor wsf,
         torch::Tensor y, torch::Tensor sorted_ids, torch::Tensor block_experts,
         torch::Tensor n_padded, int64_t num_pid_m, int64_t numel,
         int64_t cfg, int64_t gsz) {
    const float* gsp = nullptr;
    WG12_DISPATCH(0, y.data_ptr(), sorted_ids.data_ptr<int>(), numel)
}
"""


def get_ext():
    global _EXT
    if _EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="wg12_moe_t16",
            cpp_sources="void gg1(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);\n"
                        "void gg2(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);\n"
                        "void gather(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);",
            cuda_sources=_CUDA_SRC, functions=["gg1", "gg2", "gather"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "--ptxas-options=-v",
                               "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=os.environ.get("WG_VERBOSE", "0") == "1")
    return _EXT


CFG1 = int(os.environ.get("WG12_CFG1", "60"))
CFG2 = int(os.environ.get("WG12_CFG2", "60"))
GSZ = int(os.environ.get("WG12_GSZ", "1"))


# ------------------------------------------------------------------ tile helpers

def tile_x(x2d: torch.Tensor, xn: int = 256) -> torch.Tensor:
    R, K = x2d.shape
    return x2d.view(R // xn, xn, K // 64, 8, 8).permute(0, 2, 3, 1, 4).contiguous()


def untile_x(xt: torch.Tensor) -> torch.Tensor:
    B, NK, KC, T, E = xt.shape
    return xt.permute(0, 3, 1, 2, 4).reshape(B * T, NK * KC * E)


# ------------------------------------------------------------------ offline packer

def pack_wg(w_u8: torch.Tensor, sf_u8: torch.Tensor, gated: bool):
    """Same A-fragment permutation as wg_kernel.pack_wg (mj=1), MERGED layout:
    per (wt, kt) one contiguous 4608B block = W 4096 | sf 512 (one TMA bulk).
    Returns wsf [E, NWT, NKT, 4608] uint8."""
    E, R, KB = w_u8.shape
    K = 2 * KB
    dev = w_u8.device
    NWT, NKT = R // 128, K // 64
    half = R // 2

    tid = torch.arange(256, device=dev)
    wg_, lw, l = tid >> 7, (tid >> 5) & 3, tid & 31
    g, t = l >> 2, l & 3
    if gated:
        f = wg_ * 32 + 8 * lw + g
        r0_base, r1_base, f_mult = f, half + f, 64
    else:
        r0 = wg_ * 64 + 16 * lw + g
        r0_base, r1_base, f_mult = r0, r0 + 8, 128
    kt_i = torch.arange(NKT, device=dev).view(NKT, 1, 1)
    q_i = torch.arange(4, device=dev).view(1, 1, 4)
    kb = kt_i * 64 + q_i * 16 + 2 * t.view(1, 256, 1)
    r0e = r0_base.view(1, 256, 1).expand(NKT, 256, 4)
    r1e = r1_base.view(1, 256, 1).expand(NKT, 256, 4)
    rows = torch.stack([r0e, r1e, r0e, r1e, r0e, r1e, r0e, r1e], dim=-1)
    ks = torch.stack([kb, kb, kb + 8, kb + 8, kb + 1, kb + 1, kb + 9, kb + 9], dim=-1)
    wt_i = torch.arange(NWT, device=dev).view(NWT, 1, 1, 1, 1)
    rows = rows.view(1, NKT, 256, 4, 8) + wt_i * f_mult
    ks = ks.view(1, NKT, 256, 4, 8).expand(NWT, NKT, 256, 4, 8)
    bidx = (rows.long() * KB + (ks >> 1)).reshape(-1, 8)
    shift = ((ks & 1) * 4).to(torch.uint8).reshape(-1, 8)

    wm = torch.empty((E, NWT, NKT, 256, 16), dtype=torch.uint8, device=dev)
    for e in range(E):
        nib = (w_u8[e].reshape(-1)[bidx] >> shift) & 0xF
        u32 = torch.zeros(bidx.shape[0], dtype=torch.int32, device=dev)
        for s in range(8):
            u32 |= nib[:, s].to(torch.int32) << (4 * s)
        wm[e] = u32.view(torch.uint8).view(NWT, NKT, 256, 16)
    del bidx, shift

    lr = torch.arange(128, device=dev)
    wgr, m = lr // 64, lr % 64
    lwr, gm = m >> 4, m & 15
    gr, hr = gm & 7, gm >> 3
    wt_r = torch.arange(NWT, device=dev).view(NWT, 1)
    if gated:
        fr = wgr * 32 + 8 * lwr + gr
        src_r = torch.where(hr.bool(), half + fr, fr).view(1, -1) + wt_r * 64
    else:
        rr = wgr * 64 + 16 * lwr + gr + 8 * hr
        src_r = rr.view(1, -1) + wt_r * 128
    sfp = (sf_u8[:, src_r.reshape(-1), :].view(E, NWT, 128, NKT, 4)
           .permute(0, 1, 3, 2, 4).contiguous())
    wsf = torch.cat([wm.view(E, NWT, NKT, 4096), sfp.reshape(E, NWT, NKT, 512)],
                    dim=-1).contiguous()
    return wsf


# ------------------------------------------------------------------ host wrappers

def run_gg1(ext, xg_t, wsf, gs, block_experts, n_padded, num_pid_m, cfg=None, gsz=None):
    inter_t = torch.empty((num_pid_m, 64, 8, 256, 8), dtype=torch.float16, device=xg_t.device)
    ext.gg1(xg_t, wsf, gs, inter_t, block_experts, n_padded, num_pid_m,
            CFG1 if cfg is None else cfg, GSZ if gsz is None else gsz)
    return inter_t


def run_gg2(ext, inter_t, wsf, y, sorted_ids, block_experts, n_padded, num_pid_m, numel, cfg=None, gsz=None):
    ext.gg2(inter_t, wsf, y, sorted_ids, block_experts, n_padded, num_pid_m, numel,
            CFG2 if cfg is None else cfg, GSZ if gsz is None else gsz)
    return y
''', 'wg12_kernel_inline', 'exec'), _wg12_ns)
wg12_kernel = _types.SimpleNamespace(**_wg12_ns)

_skw_ns = {}
exec(compile(r'''# okc: shared module for muse_prefill_layer v16h (prefill owner, wave-12); pg_wsattn6: fmha4 path on
# pg_fmha (prefill-gemm, pg_mk_wsattn6.py: nc 3 opt 4429185623, nc 4 opt 4571791959)
"""Prefill FP8 attention (sk_wsattn lineage): gather of paged K/V into 16 KB stage images, then
  - fmha4: 1 CTA/SM, warpgroup 0 = TMA producer (setmaxnreg 24), warpgroups 1..3 = consumers (160), 24
    tokens x 8 heads per CTA; per key block: QK(kt) and PV(kt-1) issued back to back, the mask/max/exp of
    block kt run under PV(kt-1), nothing pending across a loop back edge (ptxas keeps the batches async);
  - fmha2: 2 CTAs/SM certified kernel (PV retired inside the iteration) for large sliding prefills;
  - fmha4 consumers issue their GEMM batches round-robin (named barriers) and take the softmax row sums
    from the tensor core (P x e4m3 ones, m64n8k32, fresh accumulator per key block added to an fp32 l)
  - split-KV partials (f16 o, fp32 m, l) merged by `combine` when the grid under-fills the GPU.
Softmax numerics are the certified lazy-max hybrid exp (ws_attn EXPM 5) in every kernel.
fmha4_split / fmha4ng_split run pg_fmha (pg_fmha_kernel.py, 3 consumer warpgroups): fmha7's pipeline
with the hybrid exp at MUFU 2 of 8 registers and the MUFU path matched to the emulated exp's mean;
fmha4n_split / fmha4ngn_split add the 4-consumer-warpgroup kernel (attn picks nc and the split).
"""

import os
import torch

_EXT = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define DINL __device__ __forceinline__

static int g_pd_pdl = 0;   // [prefill-def] PDL launch mask: 2 = the gather (gatherp) after qkf

// [prefill-def] launch helper: PDL attribute when `pdl`
template <typename... KA, typename... AA>
static inline void pd_launch(bool pdl, void (*fn)(KA...), dim3 grid, dim3 block, size_t smem, cudaStream_t st,
                             AA... a) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = grid;
    lc.blockDim = block;
    lc.dynamicSmemBytes = smem;
    lc.stream = st;
    cudaLaunchAttribute la[1];
    la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    la[0].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = la;
    lc.numAttrs = pdl ? 1 : 0;
    cudaLaunchKernelEx(&lc, fn, a...);
}

namespace skw {

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }

DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
}
DINL void bulk_g2s(void* smem_dst, const void* gsrc, unsigned bytes, unsigned bar) {
    unsigned sd = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}

DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_f(float& x)    { asm volatile("" : "+f"(x)); }
template <int N> DINL void fence_ubank(unsigned (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_u(b[i]);
}
template <int N> DINL void fence_fbank(float (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_f(b[i]);
}

DINL unsigned long long make_desc(unsigned saddr, unsigned lbo, unsigned sbo) {
    return (unsigned long long)((saddr >> 4) & 0x3FFF)
         | ((unsigned long long)((lbo >> 4) & 0x3FFF) << 16)
         | ((unsigned long long)((sbo >> 4) & 0x3FFF) << 32);
}

template <int ACC>
DINL void wgmma_qk(unsigned* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(ACC));
}

DINL void wgmma_pv(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(1));
}

DINL __half2 u32h2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DINL unsigned h2u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
DINL unsigned ex2_f16x2(unsigned x) {
    unsigned r;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
DINL unsigned short cvt_e4m3x2(unsigned h2) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
    return r;
}
DINL int pi_lane(int lam) {
    return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16);
}

constexpr int SB = 16384;
constexpr unsigned NEG = 0xFC00;
#define M_INIT (-30000.0f)

// certified lazy-max hybrid softmax (ws_attn EXPM 5), verbatim
template <int WIN = 0>
DINL void softmax_lz(unsigned (&s)[32], unsigned (&pk)[16], float (&m)[2], float (&al)[2],
                     __half2 (&nmc)[2], float (&acc)[32], float qk2f, __half2 qk2h2,
                     int diag, int j0, int lim0, int t, int lowm = 0, int lo0 = 0) {
    if (WIN && lowm) {   // sliding window: key k visible to row r iff k >= lim_r - (win - 1)
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 < lo0)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0)     s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 < lo0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 > lim0)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > lim0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    __half2 t0v[8], t1v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
        t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
    }
#pragma unroll
    for (int st = 4; st > 0; st >>= 1)
#pragma unroll
        for (int j = 0; j < 8; j++) if (j < st) {
            t0v[j] = __hmax2(t0v[j], t0v[j + st]);
            t1v[j] = __hmax2(t1v[j], t1v[j + st]);
        }
    const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
    const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
    al[0] = 1.0f; al[1] = 1.0f;
    const bool ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
    if (!__all_sync(0xFFFFFFFFu, ok)) {
        float r0 = f0, r1 = f1;
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
        const float mn0 = fmaxf(m[0], r0 * qk2f);
        const float mn1 = fmaxf(m[1], r1 * qk2f);
        al[0] = exp2f(m[0] - mn0);
        al[1] = exp2f(m[1] - mn1);
        m[0] = mn0; m[1] = mn1;
        nmc[0] = __float2half2_rn(7.0f - mn0);
        nmc[1] = __float2half2_rn(7.0f - mn1);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            acc[4 * j]     *= al[0]; acc[4 * j + 1] *= al[0];
            acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
        }
    }
    const __half2 hsc   = __float2half2_rn(1024.0f);
    const __half2 hmag  = __float2half2_rn(50176.0f);
    const __half2 hclmp = __float2half2_rn(35840.0f);
#pragma unroll
    for (int j = 0; j < 32; j++) {
        if ((j & 2) == 0) {
            s[j] = ex2_f16x2(h2u32(__hfma2(u32h2(s[j]), qk2h2, nmc[j & 1])));
        } else {
            __half2 y  = __hfma2(u32h2(s[j]), qk2h2, nmc[j & 1]);
            __half2 xb = __hmax2(__hfma2(y, hsc, hmag), hclmp);
            s[j] = (h2u32(xb) & 0x03FF03FFu) * 32u - 0x083B083Bu;
        }
    }
#pragma unroll
    for (int js = 0; js < 4; js++) {
        pk[4 * js]     = (unsigned)cvt_e4m3x2(s[8 * js])     | ((unsigned)cvt_e4m3x2(s[8 * js + 2]) << 16);
        pk[4 * js + 1] = (unsigned)cvt_e4m3x2(s[8 * js + 1]) | ((unsigned)cvt_e4m3x2(s[8 * js + 3]) << 16);
        pk[4 * js + 2] = (unsigned)cvt_e4m3x2(s[8 * js + 4]) | ((unsigned)cvt_e4m3x2(s[8 * js + 6]) << 16);
        pk[4 * js + 3] = (unsigned)cvt_e4m3x2(s[8 * js + 5]) | ((unsigned)cvt_e4m3x2(s[8 * js + 7]) << 16);
    }
}

DINL void softmax_p2(unsigned (&s)[32], float (&l)[2], const float (&al)[2]) {
    __half2 t0v[8], t1v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        t0v[j] = __hadd2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
        t1v[j] = __hadd2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
    }
#pragma unroll
    for (int st = 4; st > 0; st >>= 1)
#pragma unroll
        for (int j = 0; j < 8; j++) if (j < st) {
            t0v[j] = __hadd2(t0v[j], t0v[j + st]);
            t1v[j] = __hadd2(t1v[j], t1v[j + st]);
        }
    __half2 hs = __halves2half2(__hadd(__low2half(t0v[0]), __high2half(t0v[0])),
                                __hadd(__low2half(t1v[0]), __high2half(t1v[0])));
    hs = __hadd2(hs, u32h2(__shfl_xor_sync(0xFFFFFFFFu, h2u32(hs), 1)));
    hs = __hadd2(hs, u32h2(__shfl_xor_sync(0xFFFFFFFFu, h2u32(hs), 2)));
    l[0] = l[0] * al[0] + __half2float(__low2half(hs));
    l[1] = l[1] * al[1] + __half2float(__high2half(hs));
}

// 2 CTAs/SM FMHA (certified ws_fmha2<NST, 5>). Grid (cdiv(L,16), B*2, S).
// SPLIT 0: S must be 1, writes bf16 out. SPLIT 1: CTA z processes key blocks
// [NTF*z/S, NTF*(z+1)/S) of its unit and writes the partial (o_s f16, m_s, l_s).
template <int NST, int SPLIT, int WIN = 0, int PVW = 0>
__global__ void __launch_bounds__(256, 2) fmha2(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
    __nv_bfloat16* __restrict__ out, __half* __restrict__ po, float2* __restrict__ pml,
    const int* __restrict__ lens,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    float smqk_log2e, int B, int L, int capblks, int win)
{
    constexpr int PF = NST - 2;
    const int tid = threadIdx.x;
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int qs = (gridDim.x - 1 - blockIdx.x) * 16;
    const int len = lens[b];
    const int ctx = len - L;
    const int NTF = min(capblks, (min(ctx + qs + 16, len) + 127) >> 7);
    // sliding window: the CTA's first visible key is ctx + qs - (win - 1) (its first token's lower bound)
    const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
    int kb0 = KLO, kb1 = NTF;
    if (SPLIT) {
        kb0 = KLO + (int)(((long long)(NTF - KLO) * blockIdx.z) / gridDim.z);
        kb1 = KLO + (int)(((long long)(NTF - KLO) * (blockIdx.z + 1)) / gridDim.z);
    }
    const int NT = kb1 - kb0;
    const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + kb0) * SB;

    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SB;
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 256);
    }
    __syncthreads();
    if (tid == 0) {
        const int n0 = min(PF, NT);
        for (int kt = 0; kt < n0; kt++) {
            mbar_expect_tx(mb + kt * 8, SB);
            bulk_g2s(smem + kt * SB, src + (size_t)kt * SB, SB, mb + kt * 8);
        }
    }

    const int wg = tid >> 7;
    const int wiw = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;

    const float qk2f = k_scale[0] * smqk_log2e;
    const __half2 qk2h2 = __float2half2_rn(qk2f);
    const float vs = v_scale[0];

    unsigned qf[8];
    const int tok0 = qs + 8 * wg + 2 * wiw;
#pragma unroll
    for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            const unsigned char* qp = q + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64
                                    + sl2 * 32 + 4 * t;
            qf[4 * sl2 + rr]     = (tok < L) ? *reinterpret_cast<const unsigned*>(qp) : 0u;
            qf[4 * sl2 + rr + 2] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp + 16) : 0u;
        }

    float m[2] = {M_INIT, M_INIT}, l[2] = {0.f, 0.f}, al[2];
    __half2 nmc[2] = {__float2half2_rn(7.0f - M_INIT), __float2half2_rn(7.0f - M_INIT)};
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.f;
    unsigned s[32] = {}, pk[16] = {};
    const int lim = ctx + qs + 8 * wg + 2 * wiw;
    const int dgt = ctx + qs + 8 * wg;

    int sl = 0, cph = 0, prev = -1;
    for (int kt = 0; kt < NT; kt++) {
        if (tid == 0 && kt + PF < NT) {
            const int ps = (kt + PF) % NST;
            const int pr = (kt + PF) / NST;
            if (pr > 0) mbar_wait(mb + NST * 8 + ps * 8, (pr - 1) & 1);
            mbar_expect_tx(mb + ps * 8, SB);
            bulk_g2s(smem + ps * SB, src + (size_t)(kt + PF) * SB, SB, mb + ps * 8);
        }
        mbar_wait(mb + sl * 8, cph);
        const unsigned st = sbase + sl * SB;
        const unsigned long long dK0 = make_desc(st, 2048, 128);
        const unsigned long long dK1 = make_desc(st + 4096, 2048, 128);
        unsigned long long dV[4];
#pragma unroll
        for (int js = 0; js < 4; js++) dV[js] = make_desc(st + 8192 + js * 256, 128, 1024);
        const int j0 = (kb0 + kt) << 7;
        const int dg = (j0 + 127 > dgt);
        // rows of this WG: tokens dgt-ctx+.. ; the last row's lower bound decides whether to mask
        const int lw = WIN ? (j0 < dgt + 7 - (win - 1)) : 0;

        wgmma_fence();
        wgmma_qk<0>(s, qf,     dK0);
        wgmma_qk<1>(s, qf + 4, dK1);
        wgmma_commit();
        wgmma_wait<0>();
        if (prev >= 0) mbar_arrive(mb + NST * 8 + prev * 8);

        softmax_lz<WIN>(s, pk, m, al, nmc, acc, qk2f, qk2h2, dg, j0, lim, t, lw, lim - (win - 1));
        wgmma_fence();
#pragma unroll
        for (int js = 0; js < 4; js++) wgmma_pv(acc, pk + 4 * js, dV[js]);
        wgmma_commit();
        softmax_p2(s, l, al);
        if (PVW) {   // retire PV inside the iteration: no wgmma pending across the back edge (else ptxas C7515)
            wgmma_wait<0>();
            fence_fbank(acc);
            fence_ubank(pk);
        }

        prev = sl;
        sl++; if (sl == NST) { sl = 0; cph ^= 1; }
    }
    wgmma_wait<0>();
    fence_ubank(pk);
    fence_fbank(acc);

    const float inv0 = vs / fmaxf(l[0], 1e-37f);
    const float inv1 = vs / fmaxf(l[1], 1e-37f);
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
        const int tok = tok0 + rr;
        if (tok >= L) continue;
        const float inv = rr ? inv1 : inv0;
        if (!SPLIT) {
            __nv_bfloat16* op = out + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                          acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
            }
        } else {
            const size_t row = ((size_t)blockIdx.z * B * L + (size_t)b * L + tok) * 16 + kvh * 8 + h;
            __half* op = po + row * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __half2 o2 = __floats2half2_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<__half2*>(op + 8 * j) = o2;
            }
            if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
        }
    }
}


DINL void reg_dealloc_24() { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
DINL void reg_alloc_160() { asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory"); }

// fmha4: producer warpgroup + 3 consumer warpgroups (24 tokens per CTA, 1 CTA/SM) with FA3's
// intra-warpgroup order, and no wgmma pending across a loop back edge or a branch merge (ptxas otherwise serializes
// every wgmma, C7515): iteration kt issues QK(kt) into a fresh S, then PV(kt-1); wait<1> retires QK(kt); mask /
// max / exp run in place while PV(kt-1) executes; wait<0> retires PV(kt-1), then the stage release, the lazy acc
// rescale and the P conversion for PV(kt). Numerics are the fmha2 softmax split in two, unchanged.
template <int WIN = 0>
DINL int softmax_a(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&nmc)[2], float qk2f, __half2 qk2h2,
                   int diag, int j0, int lim0, int t, int lowm = 0, int lo0 = 0) {
    if (WIN && lowm) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 < lo0)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0)     s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 < lo0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 > lim0)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > lim0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    __half2 t0v[8], t1v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
        t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
    }
#pragma unroll
    for (int st = 4; st > 0; st >>= 1)
#pragma unroll
        for (int j = 0; j < 8; j++) if (j < st) {
            t0v[j] = __hmax2(t0v[j], t0v[j + st]);
            t1v[j] = __hmax2(t1v[j], t1v[j + st]);
        }
    const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
    const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
    al[0] = 1.0f; al[1] = 1.0f;
    const bool ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
    const int resc = !__all_sync(0xFFFFFFFFu, ok);
    if (resc) {
        float r0 = f0, r1 = f1;
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
        const float mn0 = fmaxf(m[0], r0 * qk2f);
        const float mn1 = fmaxf(m[1], r1 * qk2f);
        al[0] = exp2f(m[0] - mn0);
        al[1] = exp2f(m[1] - mn1);
        m[0] = mn0; m[1] = mn1;
        nmc[0] = __float2half2_rn(7.0f - mn0);
        nmc[1] = __float2half2_rn(7.0f - mn1);
    }
    const __half2 hsc   = __float2half2_rn(1024.0f);
    const __half2 hmag  = __float2half2_rn(50176.0f);
    const __half2 hclmp = __float2half2_rn(35840.0f);
#pragma unroll
    for (int j = 0; j < 32; j++) {
        if ((j & 2) == 0) {
            s[j] = ex2_f16x2(h2u32(__hfma2(u32h2(s[j]), qk2h2, nmc[j & 1])));
        } else {
            __half2 y  = __hfma2(u32h2(s[j]), qk2h2, nmc[j & 1]);
            __half2 xb = __hmax2(__hfma2(y, hsc, hmag), hclmp);
            s[j] = (h2u32(xb) & 0x03FF03FFu) * 32u - 0x083B083Bu;
        }
    }
    return resc;
}

// softmax_a with (a) the lazy-max check in f16 against a per-row threshold thr = (m + 0.75) / qk2f (the f32
// conversions move into the rare rescale branch) and (b) the emulated-exp half folded into one HFMA2:
// s * (qk2 * 1024) + ((7 - m) * 1024 + 50176), same 1/32 log2 resolution as the two-step form, single rounding.
template <int WIN = 0, int FOLD = 1>
DINL int softmax_ax(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&nmc)[2], __half2 (&cx)[2],
                    __half2 (&thr)[2], float qk2f, __half2 qk2h2, __half2 qkx2,
                    int diag, int j0, int lim0, int t, int lowm = 0, int lo0 = 0) {
    if (WIN && lowm) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 < lo0)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0)     s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 < lo0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 > lim0)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > lim0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    __half2 t0v[8], t1v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
        t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
    }
#pragma unroll
    for (int st = 4; st > 0; st >>= 1)
#pragma unroll
        for (int j = 0; j < 8; j++) if (j < st) {
            t0v[j] = __hmax2(t0v[j], t0v[j + st]);
            t1v[j] = __hmax2(t1v[j], t1v[j + st]);
        }
    al[0] = 1.0f; al[1] = 1.0f;
    const bool ok = __hble2(t0v[0], thr[0]) & __hble2(t1v[0], thr[1]);
    const int resc = !__all_sync(0xFFFFFFFFu, ok);
    if (resc) {
        const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
        const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
        float r0 = f0, r1 = f1;
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
        // (rounding m up to a multiple of 1/32 to make the folded constant exact measured WORSE: worst rel L2 0.0260
        // vs 0.0205 unrounded vs 0.0189 without the fold; the row max no longer lands on P = 128 exactly)
        const float mn0 = fmaxf(m[0], r0 * qk2f);
        const float mn1 = fmaxf(m[1], r1 * qk2f);
        al[0] = exp2f(m[0] - mn0);
        al[1] = exp2f(m[1] - mn1);
        m[0] = mn0; m[1] = mn1;
        nmc[0] = __float2half2_rn(7.0f - mn0);
        nmc[1] = __float2half2_rn(7.0f - mn1);
        cx[0] = __float2half2_rn(fminf((7.0f - mn0) * 1024.0f + 50176.0f, 65000.0f));
        cx[1] = __float2half2_rn(fminf((7.0f - mn1) * 1024.0f + 50176.0f, 65000.0f));
        thr[0] = __float2half2_rn((mn0 + 0.75f) / qk2f);
        thr[1] = __float2half2_rn((mn1 + 0.75f) / qk2f);
    }
    const __half2 hclmp = __float2half2_rn(35840.0f);
#pragma unroll
    for (int j = 0; j < 32; j++) {
        if ((j & 2) == 0) {
            s[j] = ex2_f16x2(h2u32(__hfma2(u32h2(s[j]), qk2h2, nmc[j & 1])));
        } else {
            __half2 xb;
            if (FOLD) {
                xb = __hmax2(__hfma2(u32h2(s[j]), qkx2, cx[j & 1]), hclmp);
            } else {
                const __half2 y = __hfma2(u32h2(s[j]), qk2h2, nmc[j & 1]);
                xb = __hmax2(__hfma2(y, __float2half2_rn(1024.0f), __float2half2_rn(50176.0f)), hclmp);
            }
            s[j] = (h2u32(xb) & 0x03FF03FFu) * 32u - 0x083B083Bu;
        }
    }
    return resc;
}


DINL void softmax_cvt(const unsigned (&s)[32], unsigned (&pk)[16]) {
#pragma unroll
    for (int js = 0; js < 4; js++) {
        pk[4 * js]     = (unsigned)cvt_e4m3x2(s[8 * js])     | ((unsigned)cvt_e4m3x2(s[8 * js + 2]) << 16);
        pk[4 * js + 1] = (unsigned)cvt_e4m3x2(s[8 * js + 1]) | ((unsigned)cvt_e4m3x2(s[8 * js + 3]) << 16);
        pk[4 * js + 2] = (unsigned)cvt_e4m3x2(s[8 * js + 4]) | ((unsigned)cvt_e4m3x2(s[8 * js + 6]) << 16);
        pk[4 * js + 3] = (unsigned)cvt_e4m3x2(s[8 * js + 5]) | ((unsigned)cvt_e4m3x2(s[8 * js + 7]) << 16);
    }
}

DINL void rescale_acc(float (&acc)[32], const float (&al)[2]) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
        acc[4 * j]     *= al[0]; acc[4 * j + 1] *= al[0];
        acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
    }
}

DINL void issue_qk(unsigned (&s)[32], unsigned* qf, unsigned st) {
    const unsigned long long dK0 = make_desc(st, 2048, 128);
    const unsigned long long dK1 = make_desc(st + 4096, 2048, 128);
    wgmma_fence();
    wgmma_qk<0>(s, qf, dK0);
    wgmma_qk<1>(s, qf + 4, dK1);
    wgmma_commit();
}

DINL void issue_pv(float (&acc)[32], unsigned (&pk)[16], unsigned st) {
    fence_fbank(acc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) wgmma_pv(acc, pk + 4 * js, make_desc(st + 8192 + js * 256, 128, 1024));
    wgmma_commit();
}

// block row sums on the tensor core: P (the same fp8 A fragment as PV) x a 256-byte smem tile of e4m3 ones, n8,
// into a FRESH accumulator per block (ACC 0 on the first k-step). Accumulating l across blocks on the tensor core
// drifts low at long context (FP8 wgmma accumulates with ~14 mantissa bits, truncating: rel L2 0.26 at 80K keys),
// so each block's sums are added to the fp32 l on the CUDA cores.
template <int ACC>
DINL void wgmma_l(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(ACC));
}

DINL void issue_pvl(float (&acc)[32], float (&lblk)[4], unsigned (&pk)[16], unsigned st, unsigned long long dones) {
    fence_fbank(acc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) {
        wgmma_pv(acc, pk + 4 * js, make_desc(st + 8192 + js * 256, 128, 1024));
        if (js == 0) wgmma_l<0>(lblk, pk, dones);
        else wgmma_l<1>(lblk, pk + 4 * js, dones);
    }
    wgmma_commit();
}

DINL void reg_alloc_112() { asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory"); }

// NC consumer warpgroups (3: setmaxnreg 160, 4: 112); MODE 0 = real, 1 = softmax stubbed (MMA + pipeline bound),
// 2 = MMAs stubbed (softmax bound). MODE != 0 outputs are garbage (bound measurements only).
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

// PP 1: consumer warpgroups issue their GEMM batches round-robin (named barriers 1..NC: warpgroup c waits on
// barrier 1+c, issues QK(kt) + PV(kt-1), then arrives on the next warpgroup's barrier), so each warpgroup's GEMMs
// run under the other warpgroups' softmax instead of queueing together.
// LS 1: row sums l on the tensor core (wgmma_l in the PV batch; l = sum of the fp8-rounded P the numerator uses)
// instead of the f16 shuffle-tree row sums (softmax_p2).
// FX 1: softmax_ax (f16 lazy-max check, folded emulated exp); FX 2: the f16 lazy-max check only.
template <int NST, int SPLIT, int WIN = 0, int NC = 3, int MODE = 0, int PP = 0, int LS = 0, int FX = 0>
__global__ void __launch_bounds__(128 * (NC + 1), 1) fmha4(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
    __nv_bfloat16* __restrict__ out, __half* __restrict__ po, float2* __restrict__ pml,
    const int* __restrict__ lens,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    float smqk_log2e, int B, int L, int capblks, int win)
{
    constexpr int QB = 8 * NC;
    const int tid = threadIdx.x;
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int qs = (gridDim.x - 1 - blockIdx.x) * QB;
    const int len = lens[b];
    const int ctx = len - L;
    const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
    const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
    int kb0 = KLO, kb1 = NTF;
    if (SPLIT) {
        kb0 = KLO + (int)(((long long)(NTF - KLO) * blockIdx.z) / gridDim.z);
        kb1 = KLO + (int)(((long long)(NTF - KLO) * (blockIdx.z + 1)) / gridDim.z);
    }
    const int NT = kb1 - kb0;
    const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + kb0) * SB;

    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SB;
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 128 * NC);
    }
    if (LS && tid >= 64 && tid < 128) {
        reinterpret_cast<unsigned*>(smem + NST * SB + 256)[tid - 64] = 0x38383838u;   // e4m3 1.0
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    const int wg = tid >> 7;
    if (wg == 0) {
        reg_dealloc_24();
        if (tid == 0) {
            for (int kt = 0; kt < NT; kt++) {
                const int ps = kt % NST, pr = kt / NST;
                if (pr > 0) mbar_wait(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                mbar_expect_tx(mb + ps * 8, SB);
                bulk_g2s(smem + ps * SB, src + (size_t)kt * SB, SB, mb + ps * 8);
            }
        }
        return;
    }
    if (NC == 3) reg_alloc_160(); else reg_alloc_112();
    const int cw = wg - 1;
    const int wiw = (tid >> 5) & 3;
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;

    const float qk2f = k_scale[0] * smqk_log2e;
    const __half2 qk2h2 = __float2half2_rn(qk2f);
    const float vs = v_scale[0];

    unsigned qf[8];
    const int tok0 = qs + 8 * cw + 2 * wiw;
#pragma unroll
    for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            const unsigned char* qp = q + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64
                                    + sl2 * 32 + 4 * t;
            qf[4 * sl2 + rr]     = (tok < L) ? *reinterpret_cast<const unsigned*>(qp) : 0u;
            qf[4 * sl2 + rr + 2] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp + 16) : 0u;
        }

    float m[2] = {M_INIT, M_INIT}, l[2] = {0.f, 0.f}, al[2];
    __half2 nmc[2] = {__float2half2_rn(7.0f - M_INIT), __float2half2_rn(7.0f - M_INIT)};
    __half2 cx[2] = {__float2half2_rn(65000.0f), __float2half2_rn(65000.0f)};
    __half2 thr[2] = {__float2half2_rn((M_INIT + 0.75f) / qk2f), __float2half2_rn((M_INIT + 0.75f) / qk2f)};
    const __half2 qkx2 = __float2half2_rn(qk2f * 1024.0f);
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = 0.f;
    unsigned pk[16];
    const unsigned long long dones = make_desc(sbase + NST * SB + 256, 128, 128);
    const int lim = ctx + qs + 8 * cw + 2 * wiw;
    const int dgt = ctx + qs + 8 * cw;

    if (NT > 0) {
        {
            unsigned s[32];
            mbar_wait(mb, 0);
            if (MODE == 2) {
#pragma unroll
                for (int i = 0; i < 32; i++) s[i] = ((qf[i & 7] + i) & 0x03FF03FFu) | 0x34003400u;
            } else {
                issue_qk(s, qf, sbase);
            }
            wgmma_wait<0>();
            fence_ubank(s);
            const int j0 = kb0 << 7;
            if (MODE == 1) {
#pragma unroll
                for (int i = 0; i < 16; i++) pk[i] = s[2 * i] ^ s[2 * i + 1];
            } else {
                if (FX)
                    softmax_ax<WIN, (FX == 1)>(s, m, al, nmc, cx, thr, qk2f, qk2h2, qkx2, (j0 + 127 > dgt), j0, lim, t,
                                    WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
                else
                    softmax_a<WIN>(s, m, al, nmc, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                                   WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
                softmax_cvt(s, pk);
                if (!LS) softmax_p2(s, l, al);
            }
        }
        if (PP && NT > 1 && cw == NC - 1) named_bar_arrive(1, 256);
        for (int kt = 1; kt < NT; kt++) {
            unsigned s[32];
            float lblk[4];
            const int sl = kt % NST;
            const int slp = (kt - 1) % NST;
            mbar_wait(mb + sl * 8, (kt / NST) & 1);
            if (MODE == 2) {
#pragma unroll
                for (int i = 0; i < 32; i++) s[i] = ((qf[i & 7] + i + kt) & 0x03FF03FFu) | 0x34003400u;
            } else {
                if (PP) named_bar_sync(1 + cw, 256);
                issue_qk(s, qf, sbase + sl * SB);
                if (LS) issue_pvl(acc, lblk, pk, sbase + slp * SB, dones);
                else issue_pv(acc, pk, sbase + slp * SB);
                if (PP) named_bar_arrive(1 + (cw + 1) % NC, 256);
            }
            wgmma_wait<1>();
            fence_ubank(s);
            const int j0 = (kb0 + kt) << 7;
            int resc = 0;
            if (MODE != 1 && FX)
                resc = softmax_ax<WIN, (FX == 1)>(s, m, al, nmc, cx, thr, qk2f, qk2h2, qkx2, (j0 + 127 > dgt), j0, lim, t,
                                       WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
            else if (MODE != 1)
                resc = softmax_a<WIN>(s, m, al, nmc, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                                      WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
            wgmma_wait<0>();
            fence_fbank(acc);
            if (LS) fence_fbank(lblk);
            fence_ubank(pk);
            mbar_arrive(mb + NST * 8 + slp * 8);
            if (MODE == 1) {
#pragma unroll
                for (int i = 0; i < 16; i++) pk[i] = s[2 * i] ^ s[2 * i + 1];
            } else {
                if (resc) rescale_acc(acc, al);
                if (LS) {   // block kt-1's sums join l before block kt's max change rescales it
                    l[0] = (l[0] + lblk[0]) * al[0];
                    l[1] = (l[1] + lblk[2]) * al[1];
                }
                softmax_cvt(s, pk);
                if (!LS) softmax_p2(s, l, al);
            }
            if (MODE == 2) acc[0] += __uint_as_float(pk[0] ^ pk[15]);
        }
        if (PP && NT > 1 && cw == 0) named_bar_sync(1, 256);
        float lblk[4];
        if (MODE != 2) {
            if (LS) issue_pvl(acc, lblk, pk, sbase + ((NT - 1) % NST) * SB, dones);
            else issue_pv(acc, pk, sbase + ((NT - 1) % NST) * SB);
        }
        wgmma_wait<0>();
        fence_fbank(acc);
        if (LS) {
            fence_fbank(lblk);
            l[0] += lblk[0];
            l[1] += lblk[2];
        }
    }

    const float inv0 = vs / fmaxf(l[0], 1e-37f);
    const float inv1 = vs / fmaxf(l[1], 1e-37f);
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
        const int tok = tok0 + rr;
        if (tok >= L) continue;
        const float inv = rr ? inv1 : inv0;
        if (!SPLIT) {
            __nv_bfloat16* op = out + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                          acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
            }
        } else {
            const size_t row = ((size_t)blockIdx.z * B * L + (size_t)b * L + tok) * 16 + kvh * 8 + h;
            __half* op = po + row * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __half2 o2 = __floats2half2_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<__half2*>(op + 8 * j) = o2;
            }
            if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
        }
    }
}

template <int NST, int SPLIT, int WIN, int NC = 3, int MODE = 0, int PP = 0, int LS = 0, int FX = 0>
static void launch_fmha4(dim3 grid, cudaStream_t stream,
                         const unsigned char* qp, const unsigned char* kp, __nv_bfloat16* op,
                         __half* pop, float2* pmp,
                         const int* lens, const float* ks, const float* vs,
                         float smqk, int B, int L, int capblks, int win) {
    auto fn = fmha4<NST, SPLIT, WIN, NC, MODE, PP, LS, FX>;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, NST * SB + 512);
        set = true;
    }
    fn<<<grid, 128 * (NC + 1), NST * SB + 512, stream>>>(qp, kp, op, pop, pmp, lens, ks, vs, smqk, B, L, capblks, win);
}

// merge S partials: 8 threads per (token, head) row, 8 dims each.
__global__ void __launch_bounds__(256) combine(
    const __half* __restrict__ po, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int rows, int S)
{
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int row = gid >> 3, c = gid & 7;
    if (row >= rows) return;
    float M = M_INIT;
    for (int s = 0; s < S; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wsum = 0.f;
    for (int s = 0; s < S; s++) {
        const float2 ml = pml[(size_t)s * rows + row];
        const float w = ml.y * exp2f(ml.x - M);
        wsum += w;
        const uint4 v = *reinterpret_cast<const uint4*>(po + ((size_t)s * rows + row) * 64 + c * 8);
        const unsigned vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __half22float2(u32h2(vv[i]));
            a[2 * i] += w * f.x;
            a[2 * i + 1] += w * f.y;
        }
    }
    const float inv = 1.0f / fmaxf(wsum, 1e-37f);
    unsigned o[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a[2 * i] * inv, a[2 * i + 1] * inv);
        o[i] = *reinterpret_cast<unsigned*>(&b2);
    }
    *reinterpret_cast<uint4*>(out + (size_t)row * 64 + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

// paged fp8 cache -> stage images (verbatim ws_gather)
__global__ void __launch_bounds__(256) gather_k(
    const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    unsigned char* __restrict__ kvt,
    const int* __restrict__ pt, const int* __restrict__ lens, const int* __restrict__ k0s,
    int pt_stride, int pagelog, int capblks, int L, int part)
{
    __shared__ __align__(16) unsigned char sv[128 * 68];
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int blk = blockIdx.x;
    const int len = lens[b];
    const int kst = k0s ? k0s[b] : 0;
    // part 1: only blocks entirely before this call's first new token (len - L), which the qkv kernel never
    // writes, so they can be gathered on a side stream during the qkv GEMM; part 2: the remaining blocks
    if (part && ((part == 1) != (kst + (blk << 7) + 127 < len - L))) return;
    const int tid = threadIdx.x;
    unsigned char* tile = kvt + ((size_t)(b * 2 + kvh) * capblks + blk) * SB;

    long rowb[2]; bool val[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2;
        const int pos = kst + (blk << 7) + key;
        val[i] = pos < len;
        if (val[i]) {
            const int page = pt[b * pt_stride + (pos >> pagelog)];
            rowb[i] = ((long)page << pagelog) + (pos & ((1 << pagelog) - 1));
        } else rowb[i] = 0;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2, kc4 = c & 3;
        const long off = rowb[i] * 128 + kvh * 64 + kc4 * 16;
        uint4 kw = val[i] ? *reinterpret_cast<const uint4*>(kc + off) : make_uint4(0, 0, 0, 0);
        uint4 vw = val[i] ? *reinterpret_cast<const uint4*>(vc + off) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(tile + kc4 * 2048 + key * 16) = kw;
        unsigned* sp = reinterpret_cast<unsigned*>(sv + key * 68 + kc4 * 16);
        sp[0] = vw.x; sp[1] = vw.y; sp[2] = vw.z; sp[3] = vw.w;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int kcv = c >> 6, d = c & 63;
        unsigned w[4];
#pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            unsigned r = 0;
#pragma unroll
            for (int bb = 0; bb < 4; bb++) {
                const int lam = kcv * 16 + ww * 4 + bb;
                const int kk = (lam & ~31) | pi_lane(lam & 31);
                r |= (unsigned)sv[kk * 68 + d] << (8 * bb);
            }
            w[ww] = r;
        }
        uint4* dp = reinterpret_cast<uint4*>(tile + 8192 + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16);   // [lcp ngm] V^T N-group-major
        *dp = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

// [prefill-def] gather_k with PDL after qkf and the window lens folded in: k0 = max(0, seq - (win - 1)) from seq_lens
// (an input) when seq != nullptr (sliding), else 0. The page-table rows (inputs) are looked up first; key blocks
// entirely before the first new token (qkf never writes them) are copied before griddepcontrol.wait, the others after
// it; lens_out[b] = len - k0 (fmha7's lens, written by block 0).
__global__ void __launch_bounds__(256) gather_kp(
    const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    unsigned char* __restrict__ kvt,
    const int* __restrict__ pt, const int* __restrict__ lens, const int* __restrict__ seq,
    int* __restrict__ lens_out, int pt_stride, int pagelog, int capblks, int L, int win)
{
    __shared__ __align__(16) unsigned char sv[128 * 68];
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int blk = blockIdx.x;
    const int len = lens[b];
    const int kst = seq ? max(seq[b] - (win - 1), 0) : 0;
    const bool old_blk = kst + (blk << 7) + 127 < len - L;
    const int tid = threadIdx.x;
    if (lens_out && blk == 0 && kvh == 0 && tid == 0) lens_out[b] = len - kst;
    if (kst + (blk << 7) >= len) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
        return;
    }
    unsigned char* tile = kvt + ((size_t)(b * 2 + kvh) * capblks + blk) * SB;

    long rowb[2]; bool val[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2;
        const int pos = kst + (blk << 7) + key;
        val[i] = pos < len;
        if (val[i]) {
            const int page = pt[b * pt_stride + (pos >> pagelog)];
            rowb[i] = ((long)page << pagelog) + (pos & ((1 << pagelog) - 1));
        } else rowb[i] = 0;
    }
    if (!old_blk) asm volatile("griddepcontrol.wait;" ::: "memory");   // the new tokens' cache rows come from qkf
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2, kc4 = c & 3;
        const long off = rowb[i] * 128 + kvh * 64 + kc4 * 16;
        uint4 kw = val[i] ? *reinterpret_cast<const uint4*>(kc + off) : make_uint4(0, 0, 0, 0);
        uint4 vw = val[i] ? *reinterpret_cast<const uint4*>(vc + off) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(tile + kc4 * 2048 + key * 16) = kw;
        unsigned* sp = reinterpret_cast<unsigned*>(sv + key * 68 + kc4 * 16);
        sp[0] = vw.x; sp[1] = vw.y; sp[2] = vw.z; sp[3] = vw.w;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int kcv = c >> 6, d = c & 63;
        unsigned w[4];
#pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            unsigned r = 0;
#pragma unroll
            for (int bb = 0; bb < 4; bb++) {
                const int lam = kcv * 16 + ww * 4 + bb;
                const int kk = (lam & ~31) | pi_lane(lam & 31);
                r |= (unsigned)sv[kk * 68 + d] << (8 * bb);
            }
            w[ww] = r;
        }
        uint4* dp = reinterpret_cast<uint4*>(tile + 8192 + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16);   // [lcp ngm] V^T N-group-major
        *dp = make_uint4(w[0], w[1], w[2], w[3]);
    }
    if (old_blk) asm volatile("griddepcontrol.wait;" ::: "memory");   // our completion must imply qkf's
}

template <int NST, int SPLIT, int WIN, int PVW = 0>
static void launch_fmha2(dim3 grid, cudaStream_t stream,
                         const unsigned char* qp, const unsigned char* kp, __nv_bfloat16* op,
                         __half* pop, float2* pmp,
                         const int* lens, const float* ks, const float* vs,
                         float smqk, int B, int L, int capblks, int win) {
    auto fn = fmha2<NST, SPLIT, WIN, PVW>;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, NST * SB + 512);
        set = true;
    }
    fn<<<grid, 256, NST * SB + 512, stream>>>(qp, kp, op, pop, pmp, lens, ks, vs, smqk, B, L, capblks, win);
}

}  // namespace skw

#ifndef PG_NOWIN
#define PG_NOWIN 0
#endif
#ifndef PG_DBG
#define PG_DBG 0
#endif

namespace pgfa {

constexpr int TRK = 48;
__device__ unsigned long long* g_trace = nullptr;

DINL unsigned long long clk() { unsigned long long t; asm volatile("mov.u64 %0, %%clock64;" : "=l"(t)); return t; }

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }

DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(bar), "r"(bytes) : "memory");
}
DINL void bulk_g2s(void* smem_dst, const void* gsrc, unsigned bytes, unsigned bar) {
    unsigned sd = (unsigned)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void bulk_g2s_u(unsigned sd, const void* gsrc, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sd), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void mbar_wait(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
}
DINL void mbar_wait_sleep(unsigned bar, unsigned phase) {
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n"
        "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase), "r"(0x989680) : "memory");
}

DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_f(float& x)    { asm volatile("" : "+f"(x)); }
template <int N> DINL void fence_ubank(unsigned (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_u(b[i]);
}
template <int N> DINL void fence_fbank(float (&b)[N]) {
#pragma unroll
    for (int i = 0; i < N; i++) fence_f(b[i]);
}

DINL unsigned long long make_desc(unsigned saddr, unsigned lbo, unsigned sbo) {
    return (unsigned long long)((saddr >> 4) & 0x3FFF)
         | ((unsigned long long)((lbo >> 4) & 0x3FFF) << 16)
         | ((unsigned long long)((sbo >> 4) & 0x3FFF) << 32);
}
DINL unsigned long long desc_lo(unsigned lo) { return (unsigned long long)lo | (8ull << 32); }
DINL unsigned long long desc_lo_s(unsigned lo) { return (unsigned long long)lo | (64ull << 32); }   // [lcp ngm] SBO 1024 B

template <int ACC>
DINL void wgmma_qk(unsigned* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(ACC));
}

template <int ACC>
DINL void wgmma_qk_ss(unsigned* d, unsigned long long da, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        " %32, %33, p, 1, 1;\n}\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]),
          "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15]),
          "+r"(d[16]), "+r"(d[17]), "+r"(d[18]), "+r"(d[19]), "+r"(d[20]), "+r"(d[21]), "+r"(d[22]), "+r"(d[23]),
          "+r"(d[24]), "+r"(d[25]), "+r"(d[26]), "+r"(d[27]), "+r"(d[28]), "+r"(d[29]), "+r"(d[30]), "+r"(d[31])
        : "l"(da), "l"(db), "n"(ACC));
}

DINL void wgmma_pv(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(1));
}

template <int ACC>
DINL void wgmma_l(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %9, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db), "n"(ACC));
}

DINL __half2 u32h2(unsigned v) { return *reinterpret_cast<__half2*>(&v); }
DINL unsigned h2u32(__half2 v) { return *reinterpret_cast<unsigned*>(&v); }
DINL unsigned ex2_f16x2(unsigned x) {
    unsigned r;
    asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
    return r;
}
DINL unsigned short cvt_e4m3x2(unsigned h2) {
    unsigned short r;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
    return r;
}
DINL int pi_lane(int lam) {
    return (lam & 1) | (((lam >> 2) & 3) << 1) | (((lam >> 1) & 1) << 3) | (lam & 16);
}

constexpr int SB = 16384;
constexpr int SBS = 17408;   // [lcp ngm] smem slot: K | V^T image + 1 KB ones group
// slot s (s < 8) offsets without a multiply: 17408 s = 16384 s | 1024 s, 1088 s = 1024 s | 64 s (no carries)
#define LCP_SS(s) ((((unsigned)(s)) << 14) | (((unsigned)(s)) << 10))
#define LCP_SL(s) ((((unsigned)(s)) << 10) | (((unsigned)(s)) << 6))
constexpr unsigned NEG = 0xFC00;
#define M_INIT (-30000.0f)

DINL void reg_dealloc_24() { asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory"); }
DINL void reg_alloc_160() { asm volatile("setmaxnreg.inc.sync.aligned.u32 160;\n" ::: "memory"); }
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DINL void named_bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }

template <long long OPT> struct Cfg {
    static constexpr bool HOIST = (OPT & 2) != 0;
    static constexpr int EMU = (OPT & 4) ? 1 : 0;
    static constexpr bool DBP = (OPT & 8) != 0;
    static constexpr int RELU = (OPT & 16) ? 1 : 0;
    static constexpr int F16C = (OPT & 32) ? 1 : 0;
    static constexpr int MUC = (OPT >> 8) & 7;
    static constexpr int MU = MUC == 1 ? 3 : MUC == 2 ? 2 : MUC == 3 ? 5 : MUC == 4 ? 1 : MUC == 5 ? 0 :
                              MUC == 6 ? 6 : MUC == 7 ? 8 : 4;
    static constexpr bool PP = (OPT & 2048) == 0;
    static constexpr bool PEEL = (OPT & 4096) != 0;
    static constexpr bool PIN = (OPT & 8192) != 0;
    static constexpr int ABL = (OPT >> 16) & 31;
    static constexpr bool TRACE = ((OPT >> 21) & 1) != 0;
    static constexpr bool PIPE = ((OPT >> 22) & 1) != 0;
    static constexpr bool QSM = ((OPT >> 23) & 1) != 0;
    static constexpr bool DUI = ((OPT >> 24) & 1) != 0;   // dual: second phase = first PWL's bits + 512 per half
    static constexpr bool SPEC = ((OPT >> 25) & 1) != 0;
    static constexpr bool IMADX = ((OPT >> 26) & 1) != 0;
    static constexpr bool PREF = ((OPT >> 27) & 1) != 0;
    static constexpr int NC = ((OPT >> 28) & 1) ? 4 : 3;   // consumer warpgroups (8 tokens x 8 heads each)
    // NC 4: producer warpgroup at 24 registers, consumers at 112 (launch 96: 128*24 + 512*112 <= 640*96 + 128*72);
    // a lone producer warp caps the block at 96 registers, and bulk copies issued by a consumer thread stall
    // that warpgroup ~1000 clk per block
    static constexpr bool INL = false;
    static constexpr bool PW = false;
    static constexpr int THREADS = 128 * (NC + 1);
    // dual-phase emulated exp: registers per 8 (bits 29-30: 0, 2, 3, 4; bit 15 adds 4) computed as
    // PWL(y) + 2^-0.5 PWL(y + 0.5)
    // (the two Schraudolph PWL errors are half a period apart: ratio spread 0.947..1.037 -> 0.975..1.021);
    // with DU > 0 every exp path produces 2^(x + 8) (P <= 2^8.75 < 448) so the classes share one scale
    static constexpr int DUC = (OPT >> 29) & 3;
    static constexpr int DU = (DUC == 1 ? 2 : DUC == 2 ? 3 : DUC == 3 ? 4 : 0) + ((OPT & 32768) ? 4 : 0);
    static constexpr bool DUD = (OPT & 16384) != 0;   // dither: second phase at y + 0.5 + 1/64 (own relu)
    static constexpr float EOFF = DU > 0 ? 8.0f : 7.0f;
    // bit 32: MUFU path shifted by MB = log2(1.0113 / 0.9992) to match the PWL's mean ratio after e4m3
    // bit 33: nmr derived from the rounded nmc (nmr = nmc + 14 - (EOFF - 7)) so both classes share one rounding
    static constexpr float MB = ((OPT >> 32) & 1) ? 0.01737f : 0.0f;
    static constexpr bool NMX = ((OPT >> 33) & 1) != 0;
    static constexpr unsigned PWLC = DU > 0 ? 0xF7B5F7C5u + 0x04000400u : 0xF7B5F7C5u;
};

struct Prod { int nxt; int NT; const char* src; };

// non-blocking mbarrier phase test (1 if the phase with this parity has completed)
DINL unsigned mbar_test(unsigned bar, unsigned phase) {
    unsigned r;
    asm volatile("{\n.reg .pred p;\nmbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(r) : "r"(bar), "r"(phase) : "memory");
    return r;
}

// fmha4's softmax_a (mask, lazy max, hybrid exp in place)
template <int WIN, long long OPT>
DINL int softmax7(unsigned (&s)[32], float (&m)[2], float (&al)[2], __half2 (&nmc)[2], __half2 (&nmr)[2],
                  __half2 (&thr)[2], float qk2f, __half2 qk2h2,
                  int diag, int j0, int lim0, int t, int lowm = 0, int lo0 = 0, unsigned k32 = 32u) {
    using C = Cfg<OPT>;
    if (WIN && lowm) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 < lo0)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0)     s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 < lo0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 > lim0)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > lim0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    al[0] = 1.0f; al[1] = 1.0f;
    int resc = 0;
    if (!(C::ABL & 2)) {
        __half2 t0v[8], t1v[8];
#pragma unroll
        for (int j = 0; j < 8; j++) {
            t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
            t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
        }
#pragma unroll
        for (int st = 4; st > 0; st >>= 1)
#pragma unroll
            for (int j = 0; j < 8; j++) if (j < st) {
                t0v[j] = __hmax2(t0v[j], t0v[j + st]);
                t1v[j] = __hmax2(t1v[j], t1v[j + st]);
            }
        bool ok;
        if (C::F16C) {
            ok = __hble2(t0v[0], thr[0]) & __hble2(t1v[0], thr[1]);
        } else {
            const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
            const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
            ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
        }
        resc = !__all_sync(0xFFFFFFFFu, ok);
        if (resc) {
            const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
            const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
            float r0 = f0, r1 = f1;
            r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
            r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
            r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
            r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
            const float mn0 = fmaxf(m[0], r0 * qk2f);
            const float mn1 = fmaxf(m[1], r1 * qk2f);
            al[0] = exp2f(m[0] - mn0);
            al[1] = exp2f(m[1] - mn1);
            m[0] = mn0; m[1] = mn1;
            nmc[0] = __float2half2_rn(C::EOFF + C::MB - mn0);
            nmc[1] = __float2half2_rn(C::EOFF + C::MB - mn1);
            if (C::RELU) {
                if (C::NMX) {
                    const __half2 d = __float2half2_rn(21.0f - C::EOFF - C::MB);
                    nmr[0] = __hadd2(nmc[0], d);
                    nmr[1] = __hadd2(nmc[1], d);
                } else {
                    nmr[0] = __float2half2_rn(21.0f - mn0);
                    nmr[1] = __float2half2_rn(21.0f - mn1);
                }
            }
            if (C::F16C) {
                thr[0] = __float2half2_rn((mn0 + 0.75f) / qk2f);
                thr[1] = __float2half2_rn((mn1 + 0.75f) / qk2f);
            }
        }
    }
    if (!(C::ABL & 1)) {
        const __half2 hsc   = __float2half2_rn(1024.0f);
        const __half2 hmag  = __float2half2_rn(50176.0f);
        const __half2 hclmp = __float2half2_rn(35840.0f);
        const __half2 hclmp2 = __float2half2_rn(36352.0f);
        const __half2 hcd = __float2half2_rn(C::DUD ? 0.6994198f : 0.70710678f);   // 2^-(0.5 + 1/64) / 2^-0.5
        const __half2 hdd = __float2half2_rn(0.515625f);
        constexpr int MU = C::MU;
        constexpr int DU = C::DU;
#pragma unroll
        for (int j = 0; j < 32; j++) {
            const int rk = (((j >> 1) & 7) * 2 + (j & 1)) % 16;
            const bool mufu = (MU == 4 && DU == 0) ? ((j & 2) == 0) : (rk < 2 * MU);
            const bool dual = DU > 0 && !mufu && rk < 2 * (MU + DU);
            if (mufu) {
                s[j] = ex2_f16x2(h2u32(__hfma2(u32h2(s[j]), qk2h2, nmc[j & 1])));
            } else if (dual) {
                const __half2 yp = __hfma2_relu(u32h2(s[j]), qk2h2, nmr[j & 1]);
                const unsigned e1 = h2u32(__hfma2(yp, hsc, hclmp)) * 32u + 0xF7B5F7C5u;
                unsigned e2;
                if (C::DUI && !C::DUD) {
                    e2 = e1 + 0x02000200u;
                } else if (C::DUD) {
                    const __half2 yp2 = __hadd2(yp, hdd);
                    e2 = h2u32(__hfma2(yp2, hsc, hclmp)) * (C::IMADX ? k32 : 32u) + 0xF7B5F7C5u;
                } else {
                    e2 = h2u32(__hfma2(yp, hsc, hclmp2)) * (C::IMADX ? k32 : 32u) + 0xF7B5F7C5u;
                }
                s[j] = h2u32(__hfma2(u32h2(e2), hcd, u32h2(e1)));
            } else if (C::RELU) {
                const __half2 yp = __hfma2_relu(u32h2(s[j]), qk2h2, nmr[j & 1]);
                if (C::IMADX) s[j] = h2u32(__hfma2(yp, hsc, hclmp)) * k32 + C::PWLC;
                else s[j] = h2u32(__hfma2(yp, hsc, hclmp)) * 32u + C::PWLC;
            } else {
                __half2 y  = __hfma2(u32h2(s[j]), qk2h2, nmc[j & 1]);
                __half2 xb = __hmax2(__hfma2(y, hsc, hmag), hclmp);
                if (C::EMU) s[j] = h2u32(xb) * 32u - 0x084A083Bu;
                else s[j] = (h2u32(xb) & 0x03FF03FFu) * 32u - 0x083B083Bu;
            }
        }
    }
    return resc;
}

// hybrid exp of 32 registers (softmax7's exp loop, out of place)
template <long long OPT>
DINL void exp_regs(const unsigned (&s)[32], unsigned (&e)[32], const __half2 (&nmc)[2], const __half2 (&nmr)[2],
                   __half2 qk2h2) {
    using C = Cfg<OPT>;
    const __half2 hsc   = __float2half2_rn(1024.0f);
    const __half2 hmag  = __float2half2_rn(50176.0f);
    const __half2 hclmp = __float2half2_rn(35840.0f);
    constexpr int MU = C::MU;
#pragma unroll
    for (int j = 0; j < 32; j++) {
        const bool mufu = (MU == 4) ? ((j & 2) == 0) : ((((j >> 1) & 7) * 2 + (j & 1)) % 16 < 2 * MU);
        if (mufu) {
            e[j] = ex2_f16x2(h2u32(__hfma2(u32h2(s[j]), qk2h2, nmc[j & 1])));
        } else if (C::RELU) {
            const __half2 yp = __hfma2_relu(u32h2(s[j]), qk2h2, nmr[j & 1]);
            e[j] = h2u32(__hfma2(yp, hsc, hclmp)) * 32u - 0x084A083Bu;
        } else {
            __half2 y  = __hfma2(u32h2(s[j]), qk2h2, nmc[j & 1]);
            __half2 xb = __hmax2(__hfma2(y, hsc, hmag), hclmp);
            if (C::EMU) e[j] = h2u32(xb) * 32u - 0x084A083Bu;
            else e[j] = (h2u32(xb) & 0x03FF03FFu) * 32u - 0x083B083Bu;
        }
    }
}

// SPEC: the exp runs with the running max before the lazy-max vote (off the max tree's dependency chain) into e;
// a failed vote (some score above m + 0.75) recomputes it from s with the new max
template <int WIN, long long OPT>
DINL int softmax_spec(unsigned (&s)[32], unsigned (&e)[32], float (&m)[2], float (&al)[2], __half2 (&nmc)[2],
                      __half2 (&nmr)[2], __half2 (&thr)[2], float qk2f, __half2 qk2h2,
                      int diag, int j0, int lim0, int t, int lowm = 0, int lo0 = 0) {
    using C = Cfg<OPT>;
    if (WIN && lowm) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 < lo0)         s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0)     s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 < lo0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 < lo0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    if (diag) {
#pragma unroll
        for (int j = 0; j < 16; j++) {
            int k0 = j0 + 2 * t + 8 * j;
            if (k0 > lim0)     s[2 * j]     = (s[2 * j]     & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0) s[2 * j]     = (s[2 * j]     & 0x0000FFFFu) | (NEG << 16);
            if (k0 > lim0 + 1)     s[2 * j + 1] = (s[2 * j + 1] & 0xFFFF0000u) | NEG;
            if (k0 + 1 > lim0 + 1) s[2 * j + 1] = (s[2 * j + 1] & 0x0000FFFFu) | (NEG << 16);
        }
    }
    exp_regs<OPT>(s, e, nmc, nmr, qk2h2);
    al[0] = 1.0f; al[1] = 1.0f;
    __half2 t0v[8], t1v[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        t0v[j] = __hmax2(u32h2(s[4 * j]), u32h2(s[4 * j + 2]));
        t1v[j] = __hmax2(u32h2(s[4 * j + 1]), u32h2(s[4 * j + 3]));
    }
#pragma unroll
    for (int st = 4; st > 0; st >>= 1)
#pragma unroll
        for (int j = 0; j < 8; j++) if (j < st) {
            t0v[j] = __hmax2(t0v[j], t0v[j + st]);
            t1v[j] = __hmax2(t1v[j], t1v[j + st]);
        }
    bool ok;
    if (C::F16C) {
        ok = __hble2(t0v[0], thr[0]) & __hble2(t1v[0], thr[1]);
    } else {
        const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
        const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
        ok = (f0 * qk2f <= m[0] + 0.75f) & (f1 * qk2f <= m[1] + 0.75f);
    }
    const int resc = !__all_sync(0xFFFFFFFFu, ok);
    if (resc) {
        const float f0 = fmaxf(__half2float(__low2half(t0v[0])), __half2float(__high2half(t0v[0])));
        const float f1 = fmaxf(__half2float(__low2half(t1v[0])), __half2float(__high2half(t1v[0])));
        float r0 = f0, r1 = f1;
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 1));
        r0 = fmaxf(r0, __shfl_xor_sync(0xFFFFFFFFu, r0, 2));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 1));
        r1 = fmaxf(r1, __shfl_xor_sync(0xFFFFFFFFu, r1, 2));
        const float mn0 = fmaxf(m[0], r0 * qk2f);
        const float mn1 = fmaxf(m[1], r1 * qk2f);
        al[0] = exp2f(m[0] - mn0);
        al[1] = exp2f(m[1] - mn1);
        m[0] = mn0; m[1] = mn1;
        nmc[0] = __float2half2_rn(7.0f - mn0);
        nmc[1] = __float2half2_rn(7.0f - mn1);
        if (C::RELU) {
            nmr[0] = __float2half2_rn(21.0f - mn0);
            nmr[1] = __float2half2_rn(21.0f - mn1);
        }
        if (C::F16C) {
            thr[0] = __float2half2_rn((mn0 + 0.75f) / qk2f);
            thr[1] = __float2half2_rn((mn1 + 0.75f) / qk2f);
        }
        exp_regs<OPT>(s, e, nmc, nmr, qk2h2);
    }
    return resc;
}

template <long long OPT>
DINL void softmax_cvt(const unsigned (&s)[32], unsigned (&pk)[16]) {
    if (Cfg<OPT>::ABL & 8) {
#pragma unroll
        for (int i = 0; i < 16; i++) pk[i] = s[2 * i] ^ s[2 * i + 1];
        return;
    }
#pragma unroll
    for (int js = 0; js < 4; js++) {
        pk[4 * js]     = (unsigned)cvt_e4m3x2(s[8 * js])     | ((unsigned)cvt_e4m3x2(s[8 * js + 2]) << 16);
        pk[4 * js + 1] = (unsigned)cvt_e4m3x2(s[8 * js + 1]) | ((unsigned)cvt_e4m3x2(s[8 * js + 3]) << 16);
        pk[4 * js + 2] = (unsigned)cvt_e4m3x2(s[8 * js + 4]) | ((unsigned)cvt_e4m3x2(s[8 * js + 6]) << 16);
        pk[4 * js + 3] = (unsigned)cvt_e4m3x2(s[8 * js + 5]) | ((unsigned)cvt_e4m3x2(s[8 * js + 7]) << 16);
    }
}

DINL void rescale_acc(float (&acc)[32], const float (&al)[2]) {
#pragma unroll
    for (int j = 0; j < 8; j++) {
        acc[4 * j]     *= al[0]; acc[4 * j + 1] *= al[0];
        acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
    }
}

DINL void issue_qk(unsigned (&s)[32], unsigned* qf, unsigned st) {
    const unsigned long long dK0 = make_desc(st, 2048, 128);
    const unsigned long long dK1 = make_desc(st + 4096, 2048, 128);
    wgmma_fence();
    wgmma_qk<0>(s, qf, dK0);
    wgmma_qk<1>(s, qf + 4, dK1);
    wgmma_commit();
}

template <long long OPT>
DINL void issue_pvl(float (&acc)[32], float (&lblk)[4], unsigned (&pk)[16], unsigned st, unsigned long long dones) {
    fence_fbank(acc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) {
        wgmma_pv(acc, pk + 4 * js, make_desc(st + 8192 + js * 256, 128, 1024));
        if (!(Cfg<OPT>::ABL & 4)) {
            if (js == 0) wgmma_l<0>(lblk, pk, dones);
            else wgmma_l<1>(lblk, pk + 4 * js, dones);
        }
    }
    wgmma_commit();
}

DINL void issue_qk_h(unsigned (&s)[32], unsigned* qf, unsigned dlo) {
    wgmma_fence();
    wgmma_qk<0>(s, qf, desc_lo(dlo));
    wgmma_qk<1>(s, qf + 4, desc_lo(dlo + 256));
    wgmma_commit();
}

template <long long OPT>
DINL void issue_pvl_h(float (&acc)[32], float (&lblk)[4], unsigned (&pk)[16], unsigned dlo,
                      unsigned long long dones) {
    fence_fbank(acc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) {
        wgmma_pv(acc, pk + 4 * js, desc_lo_s(dlo + js * 16));
        if (!(Cfg<OPT>::ABL & 4)) {
            if (js == 0) wgmma_l<0>(lblk, pk, dones);
            else wgmma_l<1>(lblk, pk + 4 * js, dones);
        }
    }
    wgmma_commit();
}

DINL void wgmma_pv72(float* d, unsigned* a, unsigned long long db) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %41, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35},"
        "{%36,%37,%38,%39}, %40, p, 1, 1;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
          "+r"(a[0]), "+r"(a[1]), "+r"(a[2]), "+r"(a[3])
        : "l"(db), "n"(1));
}
template <long long OPT>
DINL void issue_pvl72_h(float (&acc)[36], unsigned (&pk)[16], unsigned dlo) {
    fence_fbank(acc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) wgmma_pv72(acc, pk + 4 * js, desc_lo_s(dlo + js * 16));
    wgmma_commit();
}
DINL void rescale_acc72(float (&acc)[36], const float (&al)[2]) {   // the 32 PV entries only
#pragma unroll
    for (int j = 0; j < 8; j++) {
        acc[4 * j] *= al[0]; acc[4 * j + 1] *= al[0];
        acc[4 * j + 2] *= al[1]; acc[4 * j + 3] *= al[1];
    }
}
// [lcp n72] l lives in fp32 registers, never in the wgmma accumulator: the FP8 wgmma accumulator drops the low bits
// of small addends against a grown accumulator (lcp1f: l rel error 0.17 / 0.70 on flat B). The l columns acc[32..35]
// hold ONE block's row sums (zeroed after each fold) = the bank's lblk, folded with the bank's own arithmetic.
template <long long OPT>
DINL void fold_l72(float (&acc)[36], float (&l)[2], const float (&al)[2], int resc) {
    if (OPT & 64) {
        if (resc) {
            rescale_acc72(acc, al);
            l[0] = (l[0] + acc[32]) * al[0];
            l[1] = (l[1] + acc[34]) * al[1];
        } else {
            l[0] += acc[32];
            l[1] += acc[34];
        }
    } else {
        if (resc) rescale_acc72(acc, al);
        l[0] = (l[0] + acc[32]) * al[0];
        l[1] = (l[1] + acc[34]) * al[1];
    }
    // restart the l columns IN PLACE (x * an opaque +0): a plain "= 0.f" (or x -= x) makes ptxas serialize every
    // wgmma (C7511, insufficient register resources); l columns are finite and >= 0, so x * +0 = +0 exactly
    float z0;
    asm("mov.b32 %0, 0;" : "=f"(z0));
    acc[32] *= z0; acc[33] *= z0; acc[34] *= z0; acc[35] *= z0;
}
DINL void issue_qk_s(unsigned (&s)[32], unsigned dqa, unsigned dlo) {
    wgmma_fence();
    wgmma_qk_ss<0>(s, desc_lo(dqa), desc_lo(dlo));
    wgmma_qk_ss<1>(s, desc_lo(dqa + 128), desc_lo(dlo + 256));
    wgmma_commit();
}

template <long long OPT>
DINL void issue_qk_x(unsigned (&s)[32], unsigned (&qf)[8], unsigned dqa, unsigned dlo) {
    if (Cfg<OPT>::QSM) issue_qk_s(s, dqa, dlo);
    else issue_qk_h(s, qf, dlo);
}

// PIPE form of issue_pvl_h: the row sums accumulate across blocks in lacc (rescaled with acc)
template <long long OPT>
DINL void issue_pvl_acc(float (&acc)[32], float (&lacc)[4], unsigned (&pk)[16], unsigned dlo,
                        unsigned long long dones) {
    fence_fbank(acc);
    fence_fbank(lacc);
    fence_ubank(pk);
    wgmma_fence();
#pragma unroll
    for (int js = 0; js < 4; js++) {
        wgmma_pv(acc, pk + 4 * js, desc_lo_s(dlo + js * 16));
        if (!(Cfg<OPT>::ABL & 4) && !(PG_DBG & 16)) wgmma_l<1>(lacc, pk + 4 * js, dones);
    }
    wgmma_commit();
}

#define STAMP(i) do { if (C::TRACE && tr != nullptr && kt < TRK) tr[kt * 8 + (i)] = clk(); } while (0)

// PIPE block kt >= 1 (nothing in flight on entry): sx holds S(kt) (QK issued and retired one block earlier), py
// holds P(kt-1); sy and px are free. Issues QK(kt+1) -> sy (unless LAST) and PV(kt-1) from py, runs the softmax of
// S(kt) into px under them, then retires both at the end of the block: no wgmma is in flight across a loop back
// edge (ptxas serializes every wgmma (C7514/C7515) when one is and its registers are touched later in the loop).
template <int NST, int WIN, long long OPT, bool LAST>
DINL void blockP(int kt, unsigned (&sx)[32], unsigned (&sy)[32], unsigned (&px)[16], unsigned (&py)[16],
                 float (&acc)[32], float (&lacc)[4], float (&m)[2], float (&al)[2], __half2 (&nmc)[2],
                 __half2 (&nmr)[2], __half2 (&thr)[2], unsigned (&qf)[8], unsigned dqa, unsigned mb, int cw,
                 unsigned dqk, unsigned dpv, unsigned long long dones, int kb0, int dgt, int lim, int t, int win,
                 float qk2f, __half2 qk2h2, unsigned long long* tr) {
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr bool PP = C::PP;
    const unsigned sl1 = (unsigned)(kt + 1) & (NST - 1);
    const unsigned slp = (unsigned)(kt - 1) & (NST - 1);
    STAMP(0);
    if (!LAST) mbar_wait(mb + sl1 * 8, ((unsigned)(kt + 1) / NST) & 1);
    STAMP(1);
    if (PP) named_bar_sync(1 + cw, 256);
    STAMP(2);
    if (!LAST) issue_qk_x<OPT>(sy, qf, dqa, dqk + LCP_SL(sl1));
    issue_pvl_acc<OPT>(acc, lacc, py, dpv + LCP_SL(slp), dones);
    if (PP) named_bar_arrive(1 + (cw + 1) % NC, 256);
    STAMP(3);
    const int j0 = (kb0 + kt) << 7;
    const int resc = softmax7<WIN, OPT>(sx, m, al, nmc, nmr, thr, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                                        WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
    STAMP(4);
    if (resc) {
        wgmma_wait<0>();
        fence_fbank(acc);
        fence_fbank(lacc);
        rescale_acc(acc, al);
#pragma unroll
        for (int i = 0; i < 4; i++) lacc[i] *= al[i >> 1];
    }
    STAMP(5);
    softmax_cvt<OPT>(sx, px);
    STAMP(6);
    wgmma_wait<0>();
    fence_ubank(sy);
    fence_ubank(px);
    fence_ubank(py);
    fence_fbank(acc);
    fence_fbank(lacc);
    mbar_arrive(mb + NST * 8 + slp * 8);
    STAMP(7);
}

// one key block kt >= 1 of a consumer warpgroup: QK(kt) + PV(kt-1) (P from pkc); P(kt) into pkn
template <int NST, int WIN, long long OPT, int MASK = 1>
DINL void block7(int kt, unsigned (&pkc)[16], unsigned (&pkn)[16], float (&acc)[36], float (&l)[2], float (&m)[2],
                 float (&al)[2], __half2 (&nmc)[2], __half2 (&nmr)[2], __half2 (&thr)[2], unsigned (&qf)[8],
                 unsigned mb, int cw, unsigned sbase,
                 unsigned dqk, unsigned dpv, unsigned long long dones, int kb0, int dgt, int lim, int t, int win,
                 float qk2f, __half2 qk2h2, unsigned long long* tr, unsigned k32, unsigned& rdy, Prod& pd,
                 bool pthr, unsigned dqa) {
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr bool HOIST = C::HOIST;
    constexpr bool PP = C::PP;
    unsigned s[32];
    float lblk[4];
    const unsigned sl = HOIST ? ((unsigned)kt & (NST - 1)) : (unsigned)(kt % NST);
    const unsigned slp = HOIST ? ((unsigned)(kt - 1) & (NST - 1)) : (unsigned)((kt - 1) % NST);
    STAMP(0);
    if (!C::PREF || !rdy) mbar_wait(mb + sl * 8, HOIST ? (((unsigned)kt / NST) & 1) : ((kt / NST) & 1));
    STAMP(1);
    if (PP) named_bar_sync(1 + cw, 256);
    STAMP(2);
    if (C::ABL & 16) {
#pragma unroll
        for (int j = 0; j < 32; j++) s[j] = qf[j & 7] + (unsigned)kt * 0x00010001u;
        fence_ubank(pkc);
#pragma unroll
    } else if (HOIST) {
        issue_qk_x<OPT>(s, qf, dqa, dqk + LCP_SL(sl));
        issue_pvl72_h<OPT>(acc, pkc, dpv + LCP_SL(slp));
    } else {
        issue_qk(s, qf, sbase + LCP_SS(sl));
        issue_pvl72_h<OPT>(acc, pkc, dpv + LCP_SL(slp));
    }
    if (PP) named_bar_arrive(1 + (cw + 1) % NC, 256);
    // the next stage's full barrier, tested now so the test latency hides under the QK wait
    if (C::PREF) rdy = mbar_test(mb + ((unsigned)(kt + 1) & (NST - 1)) * 8, ((unsigned)(kt + 1) / NST) & 1);
    STAMP(3);
    wgmma_wait<1>();
    fence_ubank(s);
    STAMP(4);
    const int j0 = (kb0 + kt) << 7;
    unsigned e[32];
    int resc;
    if (C::SPEC)
        resc = softmax_spec<WIN && MASK, OPT>(s, e, m, al, nmc, nmr, thr, qk2f, qk2h2,
                                             MASK ? (j0 + 127 > dgt) : 0, j0, lim, t,
                                             (WIN && MASK) ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
    else
        resc = softmax7<WIN && MASK, OPT>(s, m, al, nmc, nmr, thr, qk2f, qk2h2,
                                         MASK ? (j0 + 127 > dgt) : 0, j0, lim, t,
                                         (WIN && MASK) ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1), k32);
    STAMP(5);
    if (C::DBP) softmax_cvt<OPT>(s, pkn);
    wgmma_wait<0>();
    fence_fbank(acc);
    fence_ubank(pkc);
    mbar_arrive(mb + NST * 8 + slp * 8);
    if (C::INL && pthr) {
        while (pd.nxt < pd.NT && pd.nxt < kt + NST) {
            const unsigned ps = (unsigned)pd.nxt & (NST - 1), pr = (unsigned)pd.nxt / NST;
            if (!mbar_test(mb + NST * 8 + ps * 8, (pr - 1) & 1)) break;
            mbar_expect_tx(mb + ps * 8, SB);
            bulk_g2s_u(sbase + LCP_SS(ps), pd.src + (size_t)pd.nxt * SB, SB, mb + ps * 8);
            pd.nxt++;
        }
    }
    STAMP(6);
    fold_l72<OPT>(acc, l, al, resc);   // [lcp n72] the bank's l arithmetic on this block's l columns
    if (!C::DBP) {
        if (C::SPEC) softmax_cvt<OPT>(e, pkn);
        else softmax_cvt<OPT>(s, pkn);
    }
    fence_ubank(pkn);
    STAMP(7);
}

template <int NST, int SPLIT, int WIN, long long OPT>
__global__ void __launch_bounds__(Cfg<OPT>::THREADS, 1) fmha7(
    const unsigned char* __restrict__ q, const unsigned char* __restrict__ kvt,
    __nv_bfloat16* __restrict__ out, __half* __restrict__ po, float2* __restrict__ pml,
    const int* __restrict__ lens,
    const float* __restrict__ k_scale, const float* __restrict__ v_scale,
    float smqk_log2e, int B, int L, int capblks, int win,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps)
{
    using C = Cfg<OPT>;
    constexpr int NC = C::NC;
    constexpr int QB = 8 * NC;
    constexpr bool HOIST = C::HOIST;
    const int tid = threadIdx.x;
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int qs = (gridDim.x - 1 - blockIdx.x) * QB;
    const int len = lens[b];
    const int ctx = len - L;
    const int NTF = min(capblks, (min(ctx + qs + QB, len) + 127) >> 7);
    const int KLO = WIN ? (max(0, ctx + qs - (win - 1)) >> 7) : 0;
    int kb0 = KLO, kb1 = NTF;
    if (SPLIT) {
        kb0 = KLO + (int)(((long long)(NTF - KLO) * blockIdx.z) / gridDim.z);
        kb1 = KLO + (int)(((long long)(NTF - KLO) * (blockIdx.z + 1)) / gridDim.z);
    }
    const int NT = kb1 - kb0;
    const char* src = reinterpret_cast<const char*>(kvt) + ((size_t)(b * 2 + kvh) * capblks + kb0) * SB;

    extern __shared__ __align__(1024) char smem[];
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(smem);
    const unsigned mb = sbase + NST * SBS;
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 128 * NC);
    }
    if (tid >= 64 && tid < 128)
        reinterpret_cast<unsigned*>(smem + NST * SBS + 256)[tid - 64] = 0x38383838u;   // e4m3 1.0
    for (int i = tid; i < NST * 256; i += blockDim.x)   // [lcp ngm] each slot's 1 KB ones group (N72's 9th N group)
        reinterpret_cast<unsigned*>(smem + (i >> 8) * SBS + 16384)[i & 255] = 0x38383838u;
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncthreads();
    const int wg = tid >> 7;
    Prod pd{0, NT, src};
    if (C::INL) {
        if (tid == 0) {
            for (; pd.nxt < min(NT, NST); pd.nxt++) {
                mbar_expect_tx(mb + pd.nxt * 8, SB);
                bulk_g2s(smem + LCP_SS(pd.nxt), src + (size_t)pd.nxt * SB, SB, mb + pd.nxt * 8);
            }
        }
    } else if (C::PW ? (tid >= 128 * NC) : (wg == 0)) {
        if (!C::PW) reg_dealloc_24();
        if (tid == (C::PW ? 128 * NC : 0)) {
            for (int kt = 0; kt < NT; kt++) {
                const int ps = kt % NST, pr = kt / NST;
                if (pr > 0) {
                    if (OPT & 1) mbar_wait_sleep(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                    else mbar_wait(mb + NST * 8 + ps * 8, (pr - 1) & 1);
                }
                mbar_expect_tx(mb + ps * 8, SB);
                bulk_g2s(smem + LCP_SS(ps), src + (size_t)kt * SB, SB, mb + ps * 8);
            }
        }
        return;
    }
    if (NC == 4) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\n" ::: "memory");
    else if (!C::INL && !C::PW) reg_alloc_160();
    const int cw = __shfl_sync(0xFFFFFFFFu, (C::INL || C::PW) ? wg : wg - 1, 0);   // [lcp u] warp-uniform -> UR
    const bool pthr = C::INL && tid == 0;
    const int wiw = __shfl_sync(0xFFFFFFFFu, (tid >> 5) & 3, 0);   // [lcp u]
    const int lane = tid & 31;
    const int t = lane & 3;
    const int h = lane >> 2;
    unsigned long long* tr = nullptr;
    if (C::TRACE && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0 && (tid & 127) == 0)
        tr = g_trace + cw * TRK * 8;

    const float qk2f = k_scale[0] * smqk_log2e;
    const __half2 qk2h2 = __float2half2_rn(qk2f);
    const float vs = v_scale[0];

    unsigned qf[8];
    const int tok0 = qs + 8 * cw + 2 * wiw;
#pragma unroll
    for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
        for (int rr = 0; rr < 2; rr++) {
            const int tok = tok0 + rr;
            const unsigned char* qp = q + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64
                                    + sl2 * 32 + 4 * t;
            qf[4 * sl2 + rr]     = (tok < L) ? *reinterpret_cast<const unsigned*>(qp) : 0u;
            qf[4 * sl2 + rr + 2] = (tok < L) ? *reinterpret_cast<const unsigned*>(qp + 16) : 0u;
        }

    float m[2] = {M_INIT, M_INIT}, l[2] = {0.f, 0.f}, al[2];
    __half2 nmc[2] = {__float2half2_rn(C::EOFF + C::MB - M_INIT), __float2half2_rn(C::EOFF + C::MB - M_INIT)};
    __half2 nmr[2] = {__float2half2_rn(21.0f - M_INIT), __float2half2_rn(21.0f - M_INIT)};
    __half2 thr[2] = {__float2half2_rn((M_INIT + 0.75f) / qk2f), __float2half2_rn((M_INIT + 0.75f) / qk2f)};
    constexpr bool PP = C::PP;
    float acc[36];
#pragma unroll
    for (int i = 0; i < 36; i++) acc[i] = 0.f;
    unsigned pk[16], pk2[16];
    unsigned long long dones = make_desc(sbase + NST * SBS + 256, 128, 128);
    unsigned dqk = ((sbase >> 4) & 0x3FFF) | (128u << 16);
    unsigned dpv = (((sbase + 8192) >> 4) & 0x3FFF) | (8u << 16);   // [lcp ngm] LBO 128 B
    if (C::PIN) {
        dqk = __shfl_sync(0xFFFFFFFFu, dqk, 0);
        dpv = __shfl_sync(0xFFFFFFFFu, dpv, 0);
        dones = desc_lo(__shfl_sync(0xFFFFFFFFu, (unsigned)dones, 0));
    }
    const unsigned qsm = sbase + NST * SBS + 512 + cw * 4096;
    const unsigned dqa = ((qsm >> 4) & 0x3FFF) | (64u << 16);
    if (C::QSM) {
#pragma unroll
        for (int sl2 = 0; sl2 < 2; sl2++)
#pragma unroll
            for (int rr = 0; rr < 2; rr++)
#pragma unroll
                for (int hk = 0; hk < 2; hk++) {
                    const unsigned a = qsm + (2 * sl2 + hk) * 1024 + (wiw * 2 + rr) * 128 + h * 16 + 4 * t;
                    asm volatile("st.shared.u32 [%0], %1;" :: "r"(a), "r"(qf[4 * sl2 + rr + 2 * hk]) : "memory");
                }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        named_bar_sync(8 + cw, 128);
    }
    const int lim = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw + 2 * wiw, 0);   // [lcp u] lens[b] is a load
    const int dgt = __shfl_sync(0xFFFFFFFFu, ctx + qs + 8 * cw, 0);
    const unsigned k32 = 32u + (unsigned)(__float_as_uint(qk2f) == 0x7FC00001u);
    unsigned rdy = 0;
#define BLOCK7(KT, PKC, PKN) block7<NST, WIN, OPT, 1>(KT, PKC, PKN, acc, l, m, al, nmc, nmr, thr, qf, mb, cw, sbase, \
                                                     dqk, dpv, dones, kb0, dgt, lim, t, win, qk2f, qk2h2, tr, k32, rdy, \
                                                     pd, pthr, dqa)
#define BLOCK7U(KT, PKC, PKN) block7<NST, WIN, OPT, 0>(KT, PKC, PKN, acc, l, m, al, nmc, nmr, thr, qf, mb, cw, sbase, \
                                                     dqk, dpv, dones, kb0, dgt, lim, t, win, qk2f, qk2h2, tr, k32, rdy, \
                                                     pd, pthr, dqa)

    if constexpr (C::PIPE) { if (NT > 0) {
        unsigned sA[32], sB[32], pB[16];
        float lacc[4] = {0.f, 0.f, 0.f, 0.f};
        mbar_wait(mb, 0);
        if (NT > 1) mbar_wait(mb + 8, 0);
        issue_qk_x<OPT>(sA, qf, dqa, dqk);
        if (NT > 1) issue_qk_x<OPT>(sB, qf, dqa, dqk + 1088u);
        wgmma_wait<0>();
        fence_ubank(sA);
        fence_ubank(sB);
        {
            const int j0 = kb0 << 7;
            softmax7<WIN, OPT>(sA, m, al, nmc, nmr, thr, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                               WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
            softmax_cvt<OPT>(sA, pk);
        }
        if (PP && NT > 1 && cw == NC - 1) named_bar_arrive(1, 256);
#define BLOCKP(LST, KT, SX, SY, PX, PY) blockP<NST, WIN, OPT, LST>(KT, SX, SY, PX, PY, acc, lacc, m, al, nmc, nmr, \
                                        thr, qf, dqa, mb, cw, dqk, dpv, dones, kb0, dgt, lim, t, win, qk2f, qk2h2, tr)
        int kt = 1;
        for (; kt + 2 < NT; kt += 2) {
            BLOCKP(false, kt, sB, sA, pB, pk);
            BLOCKP(false, kt + 1, sA, sB, pk, pB);
        }
        // kt == NT - 2 (one full block, then the last) or kt == NT - 1 (the last) or kt == NT (none)
        bool lastB;   // the last P sits in pB
        if (kt + 1 < NT) {
            BLOCKP(false, kt, sB, sA, pB, pk);
            BLOCKP(true, kt + 1, sA, sB, pk, pB);
            lastB = false;
        } else if (kt < NT) {
            BLOCKP(true, kt, sB, sA, pB, pk);
            lastB = true;
        } else {
            lastB = false;
        }
#undef BLOCKP
        if (PP && NT > 1 && cw == 0) named_bar_sync(1, 256);
        const unsigned sll = (unsigned)(NT - 1) & (NST - 1);
        if (lastB) issue_pvl_acc<OPT>(acc, lacc, pB, dpv + LCP_SL(sll), dones);
        else issue_pvl_acc<OPT>(acc, lacc, pk, dpv + LCP_SL(sll), dones);
        wgmma_wait<0>();
        fence_fbank(acc);
        fence_fbank(lacc);
        l[0] = lacc[0];
        l[1] = lacc[2];
    } } else if (NT > 0) {
        {
            unsigned s[32];
            mbar_wait(mb, 0);
            if (C::ABL & 16) {
#pragma unroll
                for (int j = 0; j < 32; j++) s[j] = qf[j & 7];
            } else {
                if (HOIST) issue_qk_x<OPT>(s, qf, dqa, dqk);
                else issue_qk(s, qf, sbase);
                wgmma_wait<0>();
            }
            fence_ubank(s);
            const int j0 = kb0 << 7;
            softmax7<WIN, OPT>(s, m, al, nmc, nmr, thr, qk2f, qk2h2, (j0 + 127 > dgt), j0, lim, t,
                               WIN ? (j0 < dgt + 7 - (win - 1)) : 0, lim - (win - 1));
            softmax_cvt<OPT>(s, pk);
        }
        if (PP && NT > 1 && cw == NC - 1) named_bar_arrive(1, 256);
        if (C::DBP) {
            int kt = 1;
            for (; kt + 1 < NT; kt += 2) {
                BLOCK7(kt, pk, pk2);
                BLOCK7(kt + 1, pk2, pk);
            }
            if (kt < NT) {
                BLOCK7(kt, pk, pk2);
#pragma unroll
                for (int i = 0; i < 16; i++) pk[i] = pk2[i];
            }
        } else {
            if (C::PEEL) {
                const int klo = WIN ? max(1, min(NT, ((dgt + 8 - win + 127) >> 7) - kb0)) : 1;
                const int kdg = max(klo, min(NT, ((dgt - 127) >> 7) + 1 - kb0));
                int kt = 1;
                for (; kt < klo; kt++) BLOCK7(kt, pk, pk);
                for (; kt < kdg; kt++) BLOCK7U(kt, pk, pk);
                for (; kt < NT; kt++) BLOCK7(kt, pk, pk);
            } else {
                for (int kt = 1; kt < NT; kt++) BLOCK7(kt, pk, pk);
            }
        }
#undef BLOCK7
#undef BLOCK7U
        if (PP && NT > 1 && cw == 0) named_bar_sync(1, 256);
        const unsigned sll = HOIST ? ((unsigned)(NT - 1) & (NST - 1)) : (unsigned)((NT - 1) % NST);
        if (!(C::ABL & 16)) {
            issue_pvl72_h<OPT>(acc, pk, dpv + LCP_SL(sll));
            wgmma_wait<0>();
        }
        fence_fbank(acc);
        l[0] += acc[32];
        l[1] += acc[34];
    }

    const float inv0 = vs / fmaxf(l[0], 1e-37f);
    const float inv1 = vs / fmaxf(l[1], 1e-37f);
#pragma unroll
    for (int rr = 0; rr < 2; rr++) {
        const int tok = tok0 + rr;
        if (tok >= L) continue;
        const float inv = rr ? inv1 : inv0;
        if (!SPLIT && gate != nullptr) {
            // fused o_norm_gate (sk_fa7's epilogue): y = bf16(x * rsqrt(mean(x^2) + eps) * sigmoid(g)) over the
            // head's 64 dims, x = the bf16 attention output; the row is spread over the 4 lanes with this h
            const size_t r = (size_t)(b * L + tok) * 16 + kvh * 8 + h;
            float xv[16];
            float ss = 0.f;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 x2 = __bfloat1622float2(__floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                                           acc[4 * j + 2 * rr + 1] * inv));
                xv[2 * j] = x2.x;
                xv[2 * j + 1] = x2.y;
                ss = fmaf(x2.x, x2.x, ss);
                ss = fmaf(x2.y, x2.y, ss);
            }
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
            ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
            const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, ng_eps));
            const __nv_bfloat16* gp = gate + (size_t)(b * L + tok) * gstride + (kvh * 8 + h) * 64 + 2 * t;
            __nv_bfloat16* op = out + r * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gp + 8 * j));
                const float y0 = xv[2 * j] * rstd * (1.0f / (1.0f + __expf(-g2.x)));
                const float y1 = xv[2 * j + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y)));
                __nv_bfloat162 o2 = __floats2bfloat162_rn(y0, y1);
                *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
            }
        } else if (!SPLIT) {
            __nv_bfloat16* op = out + ((size_t)(b * L + tok) * 16 + kvh * 8 + h) * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __nv_bfloat162 o2 = __floats2bfloat162_rn(acc[4 * j + 2 * rr] * inv,
                                                          acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<unsigned*>(op + 8 * j) = *reinterpret_cast<unsigned*>(&o2);
            }
        } else {
            const size_t row = ((size_t)blockIdx.z * B * L + (size_t)b * L + tok) * 16 + kvh * 8 + h;
            __half* op = po + row * 64 + 2 * t;
#pragma unroll
            for (int j = 0; j < 8; j++) {
                __half2 o2 = __floats2half2_rn(acc[4 * j + 2 * rr] * inv, acc[4 * j + 2 * rr + 1] * inv);
                *reinterpret_cast<__half2*>(op + 8 * j) = o2;
            }
            if (t == 0) pml[row] = make_float2(m[rr], l[rr]);
        }
    }
}

template <int NST, int SPLIT, int WIN, long long OPT>
static void launch_fmha7(dim3 grid, cudaStream_t stream,
                         const unsigned char* qp, const unsigned char* kp, __nv_bfloat16* op,
                         __half* pop, float2* pmp,
                         const int* lens, const float* ks, const float* vs,
                         float smqk, int B, int L, int capblks, int win,
                         const __nv_bfloat16* gate, int gstride, float ng_eps) {
    auto fn = fmha7<NST, SPLIT, WIN, OPT>;
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, NST * SBS + 512 + 4 * 4096);
        set = true;
    }
    fn<<<grid, Cfg<OPT>::THREADS, NST * SBS + 512 + (Cfg<OPT>::QSM ? 4 * 4096 : 0), stream>>>(qp, kp, op, pop, pmp, lens, ks, vs, smqk, B, L, capblks, win,
                                                                                           gate, gstride, ng_eps);
}

template <long long OPT>
static void run_fmha7(dim3 grid, cudaStream_t st, const unsigned char* qp, const unsigned char* kp,
                      __nv_bfloat16* op, __half* pop, float2* pmp, const int* lp, const float* ks,
                      const float* vsp, float smqk, int B, int L, int capblks, int S, int win,
                      const __nv_bfloat16* gate = nullptr, int gstride = 0, float ng_eps = 0.f) {
    if (S <= 1) {
#if !PG_NOWIN
        if (win > 0) launch_fmha7<8, 0, 1, OPT>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, win, gate, gstride, ng_eps);
        else
#endif
        launch_fmha7<8, 0, 0, OPT>(grid, st, qp, kp, op, nullptr, nullptr, lp, ks, vsp, smqk, B, L, capblks, 0, gate, gstride, ng_eps);
    } else {
#if !PG_NOWIN
        if (win > 0) launch_fmha7<8, 1, 1, OPT>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, win, nullptr, 0, 0.f);
        else
#endif
        launch_fmha7<8, 1, 0, OPT>(grid, st, qp, kp, nullptr, pop, pmp, lp, ks, vsp, smqk, B, L, capblks, 0, nullptr, 0, 0.f);
    }
}

__global__ void __launch_bounds__(256) combine(
    const __half* __restrict__ po, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int rows, int S)
{
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int row = gid >> 3, c = gid & 7;
    if (row >= rows) return;
    float M = M_INIT;
    for (int s = 0; s < S; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wsum = 0.f;
    for (int s = 0; s < S; s++) {
        const float2 ml = pml[(size_t)s * rows + row];
        const float w = ml.y * exp2f(ml.x - M);
        wsum += w;
        const uint4 v = *reinterpret_cast<const uint4*>(po + ((size_t)s * rows + row) * 64 + c * 8);
        const unsigned vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const float2 f = __half22float2(u32h2(vv[i]));
            a[2 * i] += w * f.x;
            a[2 * i + 1] += w * f.y;
        }
    }
    const float inv = 1.0f / fmaxf(wsum, 1e-37f);
    unsigned o[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a[2 * i] * inv, a[2 * i + 1] * inv);
        o[i] = *reinterpret_cast<unsigned*>(&b2);
    }
    *reinterpret_cast<uint4*>(out + (size_t)row * 64 + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

// split-KV merge with the fused o_norm_gate (sk_fa7's combine_ng): 8 threads per (token, head) row, 8 dims each
__global__ void __launch_bounds__(256) combine_ng(
    const __half* __restrict__ po, const float2* __restrict__ pml,
    __nv_bfloat16* __restrict__ out, int rows, int S,
    const __nv_bfloat16* __restrict__ gate, int gstride, float ng_eps)
{
    const int gid = blockIdx.x * 256 + threadIdx.x;
    const int row = gid >> 3, c = gid & 7;
    const bool live = row < rows;
    float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float wsum = 0.f;
    uint4 gv = make_uint4(0, 0, 0, 0);
    if (live) {
        unsigned long long epol = 0;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(epol));
        const int tok = row >> 4, head = row & 15;
        gv = __ldg(reinterpret_cast<const uint4*>(gate + (size_t)tok * gstride + head * 64 + c * 8));
        if (S == 2) {
            const float2 ml0 = __ldg(pml + (size_t)row);
            const float2 ml1 = __ldg(pml + (size_t)rows + row);
            uint4 v0, v1;
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                         : "=r"(v0.x), "=r"(v0.y), "=r"(v0.z), "=r"(v0.w)
                         : "l"(po + (size_t)row * 64 + c * 8), "l"(epol));
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                         : "=r"(v1.x), "=r"(v1.y), "=r"(v1.z), "=r"(v1.w)
                         : "l"(po + ((size_t)rows + row) * 64 + c * 8), "l"(epol));
            float M = fmaxf(M_INIT, ml0.x);
            M = fmaxf(M, ml1.x);
            const float w0 = ml0.y * exp2f(ml0.x - M);
            wsum += w0;
            const unsigned vv0[4] = {v0.x, v0.y, v0.z, v0.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __half22float2(u32h2(vv0[i]));
                a[2 * i] += w0 * f.x;
                a[2 * i + 1] += w0 * f.y;
            }
            const float w1 = ml1.y * exp2f(ml1.x - M);
            wsum += w1;
            const unsigned vv1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
            for (int i = 0; i < 4; i++) {
                const float2 f = __half22float2(u32h2(vv1[i]));
                a[2 * i] += w1 * f.x;
                a[2 * i + 1] += w1 * f.y;
            }
        } else {
            float M = M_INIT;
            for (int s = 0; s < S; s++) M = fmaxf(M, pml[(size_t)s * rows + row].x);
            for (int s = 0; s < S; s++) {
                const float2 ml = pml[(size_t)s * rows + row];
                const float w = ml.y * exp2f(ml.x - M);
                wsum += w;
                uint4 v;
                asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                             : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                             : "l"(po + ((size_t)s * rows + row) * 64 + c * 8), "l"(epol));
                const unsigned vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float2 f = __half22float2(u32h2(vv[i]));
                    a[2 * i] += w * f.x;
                    a[2 * i + 1] += w * f.y;
                }
            }
        }
    }
    const float inv = 1.0f / fmaxf(wsum, 1e-37f);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float2 x2 = __bfloat1622float2(__floats2bfloat162_rn(a[i] * inv, a[i + 1] * inv));
        a[i] = x2.x;
        a[i + 1] = x2.y;
        ss = fmaf(x2.x, x2.x, ss);
        ss = fmaf(x2.y, x2.y, ss);
    }
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
    ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
    if (!live) return;
    const float rstd = rsqrtf(fmaf(ss, 1.0f / 64.0f, ng_eps));
    const unsigned gg[4] = {gv.x, gv.y, gv.z, gv.w};
    unsigned o[4];
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gg[i]));
        __nv_bfloat162 b2 = __floats2bfloat162_rn(a[2 * i] * rstd * (1.0f / (1.0f + __expf(-g2.x))),
                                                  a[2 * i + 1] * rstd * (1.0f / (1.0f + __expf(-g2.y))));
        o[i] = *reinterpret_cast<unsigned*>(&b2);
    }
    *reinterpret_cast<uint4*>(out + (size_t)row * 64 + c * 8) = make_uint4(o[0], o[1], o[2], o[3]);
}

__global__ void __launch_bounds__(256) gather_k(
    const unsigned char* __restrict__ kc, const unsigned char* __restrict__ vc,
    unsigned char* __restrict__ kvt,
    const int* __restrict__ pt, const int* __restrict__ lens, const int* __restrict__ k0s,
    int pt_stride, int pagelog, int capblks)
{
    __shared__ __align__(16) unsigned char sv[128 * 68];
    const int b = blockIdx.y >> 1, kvh = blockIdx.y & 1;
    const int blk = blockIdx.x;
    const int len = lens[b];
    const int kst = k0s ? k0s[b] : 0;
    const int tid = threadIdx.x;
    unsigned char* tile = kvt + ((size_t)(b * 2 + kvh) * capblks + blk) * SB;

    long rowb[2]; bool val[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2;
        const int pos = kst + (blk << 7) + key;
        val[i] = pos < len;
        if (val[i]) {
            const int page = pt[b * pt_stride + (pos >> pagelog)];
            rowb[i] = ((long)page << pagelog) + (pos & ((1 << pagelog) - 1));
        } else rowb[i] = 0;
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int key = c >> 2, kc4 = c & 3;
        const long off = rowb[i] * 128 + kvh * 64 + kc4 * 16;
        uint4 kw = val[i] ? *reinterpret_cast<const uint4*>(kc + off) : make_uint4(0, 0, 0, 0);
        uint4 vw = val[i] ? *reinterpret_cast<const uint4*>(vc + off) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(tile + kc4 * 2048 + key * 16) = kw;
        unsigned* sp = reinterpret_cast<unsigned*>(sv + key * 68 + kc4 * 16);
        sp[0] = vw.x; sp[1] = vw.y; sp[2] = vw.z; sp[3] = vw.w;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 2; i++) {
        const int c = i * 256 + tid;
        const int kcv = c >> 6, d = c & 63;
        unsigned w[4];
#pragma unroll
        for (int ww = 0; ww < 4; ww++) {
            unsigned r = 0;
#pragma unroll
            for (int bb = 0; bb < 4; bb++) {
                const int lam = kcv * 16 + ww * 4 + bb;
                const int kk = (lam & ~31) | pi_lane(lam & 31);
                r |= (unsigned)sv[kk * 68 + d] << (8 * bb);
            }
            w[ww] = r;
        }
        uint4* dp = reinterpret_cast<uint4*>(tile + 8192 + (d >> 3) * 1024 + kcv * 128 + (d & 7) * 16);   // [lcp ngm] V^T N-group-major
        *dp = make_uint4(w[0], w[1], w[2], w[3]);
    }
}

}  // namespace pgfa

void fmha(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor lens,
          torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
          int64_t B, int64_t L, int64_t capblks, int64_t win) {
    dim3 grid((L + 15) / 16, B * 2, 1);
    auto st = at::cuda::getCurrentCUDAStream();
    auto qp = reinterpret_cast<const unsigned char*>(q.data_ptr());
    auto kp = reinterpret_cast<const unsigned char*>(kvt.data_ptr());
    auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    if (win > 0)
        skw::launch_fmha2<4, 0, 1, 1>(grid, st, qp, kp, op, nullptr, nullptr, lens.data_ptr<int>(),
            k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (float)smqk_log2e, (int)B, (int)L,
            (int)capblks, (int)win);
    else
        skw::launch_fmha2<4, 0, 0, 1>(grid, st, qp, kp, op, nullptr, nullptr, lens.data_ptr<int>(),
            k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (float)smqk_log2e, (int)B, (int)L,
            (int)capblks, 0);
}

void fmha_split(torch::Tensor q, torch::Tensor kvt, torch::Tensor po, torch::Tensor pml,
                torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win) {
    dim3 grid((L + 15) / 16, B * 2, S);
    auto st = at::cuda::getCurrentCUDAStream();
    auto qp = reinterpret_cast<const unsigned char*>(q.data_ptr());
    auto kp = reinterpret_cast<const unsigned char*>(kvt.data_ptr());
    auto pop = reinterpret_cast<__half*>(po.data_ptr());
    auto pmp = reinterpret_cast<float2*>(pml.data_ptr());
    if (win > 0)
        skw::launch_fmha2<4, 1, 1, 1>(grid, st, qp, kp, nullptr, pop, pmp, lens.data_ptr<int>(),
            k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (float)smqk_log2e, (int)B, (int)L,
            (int)capblks, (int)win);
    else
        skw::launch_fmha2<4, 1, 0, 1>(grid, st, qp, kp, nullptr, pop, pmp, lens.data_ptr<int>(),
            k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (float)smqk_log2e, (int)B, (int)L,
            (int)capblks, 0);
}

void combine(torch::Tensor po, torch::Tensor pml, torch::Tensor out, int64_t rows, int64_t S) {
    const int blocks = (int)((rows * 8 + 255) / 256);
    skw::combine<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)rows, (int)S);
}


static void pg_fmha4(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                     torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                     int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win, int64_t nc,
                     const __nv_bfloat16* gate, int64_t gstride, double ng_eps) {
    dim3 grid3((L + 23) / 24, B * 2, S), grid4((L + 31) / 32, B * 2, S);
    auto st = at::cuda::getCurrentCUDAStream();
    auto qp = reinterpret_cast<const unsigned char*>(q.data_ptr());
    auto kp = reinterpret_cast<const unsigned char*>(kvt.data_ptr());
    auto op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
    auto pop = reinterpret_cast<__half*>(po.data_ptr());
    auto pmp = reinterpret_cast<float2*>(pml.data_ptr());
    const int* lp = lens.data_ptr<int>();
    const float *ks = k_scale.data_ptr<float>(), *vsp = v_scale.data_ptr<float>();
    if (nc == 4)
        pgfa::run_fmha7<4706010455LL>(grid4, st, qp, kp, op, pop, pmp, lp, ks, vsp, (float)smqk_log2e, (int)B, (int)L,
                                  (int)capblks, (int)S, (int)win, gate, (int)gstride, (float)ng_eps);
    else
        pgfa::run_fmha7<4496294999LL>(grid3, st, qp, kp, op, pop, pmp, lp, ks, vsp, (float)smqk_log2e, (int)B, (int)L,
                                  (int)capblks, (int)S, (int)win, gate, (int)gstride, (float)ng_eps);
}

void fmha4_split(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                  torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                  int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win) {
    pg_fmha4(q, kvt, out, po, pml, lens, k_scale, v_scale, smqk_log2e, B, L, capblks, S, win, 3, nullptr, 0, 0.0);
}

void fmha4n_split(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor po, torch::Tensor pml,
                  torch::Tensor lens, torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e,
                  int64_t B, int64_t L, int64_t capblks, int64_t S, int64_t win, int64_t nc) {
    pg_fmha4(q, kvt, out, po, pml, lens, k_scale, v_scale, smqk_log2e, B, L, capblks, S, win, nc, nullptr, 0, 0.0);
}

void fmha4ng_split(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor lens,
                    torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e, int64_t B, int64_t L,
                    int64_t capblks, int64_t win, torch::Tensor gate, int64_t gstride, double ng_eps) {
    pg_fmha4(q, kvt, out, out, out, lens, k_scale, v_scale, smqk_log2e, B, L, capblks, 1, win, 3,
             reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), gstride, ng_eps);
}

void fmha4ngn_split(torch::Tensor q, torch::Tensor kvt, torch::Tensor out, torch::Tensor lens,
                     torch::Tensor k_scale, torch::Tensor v_scale, double smqk_log2e, int64_t B, int64_t L,
                     int64_t capblks, int64_t win, torch::Tensor gate, int64_t gstride, double ng_eps, int64_t nc) {
    pg_fmha4(q, kvt, out, out, out, lens, k_scale, v_scale, smqk_log2e, B, L, capblks, 1, win, nc,
             reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), gstride, ng_eps);
}

void combine_ng(torch::Tensor po, torch::Tensor pml, torch::Tensor out, int64_t rows, int64_t S, torch::Tensor gate,
                int64_t gstride, double ng_eps) {
    const int blocks = (int)((rows * 8 + 255) / 256);
    pgfa::combine_ng<<<blocks, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __half*>(po.data_ptr()), reinterpret_cast<const float2*>(pml.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)rows, (int)S,
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), (int)gstride, (float)ng_eps);
}

__global__ void sliding_lens_k(const int* __restrict__ seq, const int* __restrict__ cache, int* __restrict__ k0,
                               int* __restrict__ lens, int B, int win) {
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b < B) {
        const int k = max(seq[b] - (win - 1), 0);
        k0[b] = k;
        lens[b] = cache[b] - k;
    }
}

void sliding_lens(torch::Tensor seq_lens, torch::Tensor cache_seqlens, torch::Tensor k0, torch::Tensor lens,
                  int64_t window) {
    const int B = (int)seq_lens.numel();
    sliding_lens_k<<<(B + 127) / 128, 128, 0, at::cuda::getCurrentCUDAStream()>>>(
        seq_lens.data_ptr<int>(), cache_seqlens.data_ptr<int>(), k0.data_ptr<int>(), lens.data_ptr<int>(), B,
        (int)window);
}

void set_pdl(int64_t mask) { g_pd_pdl = (int)mask; }

void gatherp(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt, torch::Tensor page_table,
             torch::Tensor lens, torch::Tensor seq, torch::Tensor lens_out, int64_t pt_stride, int64_t pagelog,
             int64_t capblks, int64_t B, int64_t L, int64_t win) {
    pd_launch((g_pd_pdl & 2) != 0, skw::gather_kp, dim3((unsigned)capblks, (unsigned)(B * 2)), dim3(256), (size_t)0,
              at::cuda::getCurrentCUDAStream(),
              reinterpret_cast<const unsigned char*>(k_cache.data_ptr()),
              reinterpret_cast<const unsigned char*>(v_cache.data_ptr()),
              reinterpret_cast<unsigned char*>(kvt.data_ptr()),
              (const int*)page_table.data_ptr<int>(), (const int*)lens.data_ptr<int>(),
              seq.numel() ? (const int*)seq.data_ptr<int>() : (const int*)nullptr,
              lens_out.numel() ? lens_out.data_ptr<int>() : (int*)nullptr,
              (int)pt_stride, (int)pagelog, (int)capblks, (int)L, (int)win);
}

void gather(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt,
            torch::Tensor page_table, torch::Tensor lens, torch::Tensor k0s,
            int64_t pt_stride, int64_t pagelog, int64_t capblks, int64_t B) {
    dim3 grid(capblks, B * 2);
    skw::gather_k<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned char*>(k_cache.data_ptr()),
        reinterpret_cast<const unsigned char*>(v_cache.data_ptr()),
        reinterpret_cast<unsigned char*>(kvt.data_ptr()),
        page_table.data_ptr<int>(), lens.data_ptr<int>(),
        k0s.numel() ? k0s.data_ptr<int>() : nullptr,
        (int)pt_stride, (int)pagelog, (int)capblks, 0, 0);
}

void gather_part(torch::Tensor k_cache, torch::Tensor v_cache, torch::Tensor kvt,
                 torch::Tensor page_table, torch::Tensor lens, torch::Tensor k0s,
                 int64_t pt_stride, int64_t pagelog, int64_t capblks, int64_t B, int64_t L, int64_t part) {
    dim3 grid(capblks, B * 2);
    skw::gather_k<<<grid, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const unsigned char*>(k_cache.data_ptr()),
        reinterpret_cast<const unsigned char*>(v_cache.data_ptr()),
        reinterpret_cast<unsigned char*>(kvt.data_ptr()),
        page_table.data_ptr<int>(), lens.data_ptr<int>(),
        k0s.numel() ? k0s.data_ptr<int>() : nullptr,
        (int)pt_stride, (int)pagelog, (int)capblks, (int)L, (int)part);
}
"""


def get_ext():
    global _EXT
    if _EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="pg_wsattn6m2_" + __import__("hashlib").md5(_CUDA_SRC.encode()).hexdigest()[:8],
            cpp_sources="void fmha(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, int64_t, int64_t, int64_t);\n"
                        "void fmha_split(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, int64_t, int64_t, int64_t, int64_t);\n"
                        "void combine(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);\n"
                        "void gather(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);\n"
                        "void fmha4_split(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, int64_t, int64_t, int64_t, int64_t);\n"
                        "void gather_part(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);\n"
                        "void fmha4ng_split(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t, double);\n"
                        "void combine_ng(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor, int64_t, double);\n"
                        "void fmha4n_split(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);\n"
                        "void fmha4ngn_split(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t, double, int64_t);\n"
                        "void sliding_lens(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t);",
            cuda_sources=_CUDA_SRC, functions=["fmha", "fmha_split", "combine", "gather", "fmha4_split", "gather_part",
                                               "fmha4ng_split", "combine_ng", "sliding_lens",
                                               "fmha4n_split", "fmha4ngn_split"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "--ptxas-options=-v",
                               "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=os.environ.get("WS_VERBOSE", "0") == "1")
    return _EXT


LOG2E = 1.4426950408889634
SLOTS = 264  # fmha2: 132 SMs x 2 CTAs/SM
SLOTS4 = 132  # fmha4: 1 CTA/SM
IT_US = 1.41  # measured us per 128-key iteration per CTA at 2 CTAs/SM (H: 6324 us)
# sliding layers with more query tokens than this stay on fmha2. v18b: none at the court shapes - first-turn
# sliding (16384 tokens, window 2048) runs 4 consumer warpgroups, split 1, with the fused norm-gate: 217.8 us vs
# fmha2 + norm-gate 255.0 (the old fmha4pl was 0.93x of fmha2 there)
FMHA4_SLIDING_MAX_TOKENS = 1048576
USE_FMHA4 = os.environ.get("USE_FMHA4", "1") == "1"


def pick_split(B, L, ntf):
    """fmha2 splits per (q-block, kv-head) unit: minimize modelled waves x (blocks/split + 2) iterations plus
    the partials' HBM round trip (f16 o + fp32 m,l per row, ~3 TB/s)."""
    units = ((L + 15) // 16) * B * 2
    rows = B * L * 16
    best = (float("inf"), 1)
    for s in range(1, 17):
        waves = -(-units * s // SLOTS)
        cost = waves * (ntf / s + 2.0) * IT_US
        if s > 1:
            cost += s * rows * 136 * 2 / 3e12 * 1e6 + 3.0
        if cost < best[0] - 1e-9:
            best = (cost, s)
    return best[1]


def pick_split4(B, L, ntf):
    """fmha4: same model on 24-token units and 132 slots; at 1 CTA/SM each CTA's prologue (first stage, Q) and
    epilogue are exposed, ~20 iterations' worth (fits the measured-best split on all 8 court shapes:
    B S2, D S1, E S1, G S1, H S2, A S2, C S1)."""
    units = ((L + 23) // 24) * B * 2
    rows = B * L * 16
    best = (float("inf"), 1)
    for s in range(1, 17):
        waves = -(-units * s // SLOTS4)
        cost = waves * (ntf / s + 20.0) * IT_US * 0.75
        if s > 1:
            cost += s * rows * 136 * 2 / 3e12 * 1e6 + 3.0
        if cost < best[0] - 1e-9:
            best = (cost, s)
    return best[1]


EFF4 = 0.97  # H200-calibrated per-token cost of nc=4 vs nc=3 (selects single-pass nc=3,split=1 on Case D)
PD_GATHERP = os.environ.get("PD_GATHERP", "1") == "1"   # [prefill-def] PDL gather after qkf + folded window lens


def pick_cfg4(B, L, ntf):
    """(consumer warpgroups, split) for the fmha4 path: pick_split4's model on 24- (nc 3) or 32-token (nc 4)
    units, the 4-warpgroup kernel ~10% cheaper per token (measured: nc 3 for the 753-token court shapes A/B/C,
    nc 4 split 2 for D, nc 4 split 1 for E/G/H)."""
    rows = B * L * 16
    best = (float("inf"), 3, 1)
    for nc in (3, 4):
        units = ((L + 8 * nc - 1) // (8 * nc)) * B * 2
        for s in range(1, 17):
            waves = -(-units * s // SLOTS4)
            cost = waves * (ntf / s + 20.0) * IT_US * 0.75 * (nc / 3) * (EFF4 if nc == 4 else 1.0)
            if s > 1:
                cost += s * rows * 136 * 2 / 3e12 * 1e6 + 3.0
            if cost < best[0] - 1e-9:
                best = (cost, nc, s)
    return best[1], best[2]


def attn_prefetch(ext, k_cache, v_cache, page_table, cache_seqlens, batch, length, cap, page,
                  window=0, seq_lens=None):
    """Gather the key blocks that lie entirely before this call's new tokens (the qkv kernel never writes them)
    on the current stream, e.g. a side stream running under the qkv GEMM; attn(..., pre=<this>) gathers the
    rest. Returns (kvt, k0, lens)."""
    capblks = cap // 128
    kvt = torch.empty((batch * 2 * capblks, 16384), dtype=torch.uint8, device=k_cache.device)
    if window:
        k0 = (seq_lens - (window - 1)).clamp_(min=0)
        lens = cache_seqlens - k0
    else:
        k0 = cache_seqlens[:0]
        lens = cache_seqlens
    ext.gather_part(k_cache.view(torch.uint8), v_cache.view(torch.uint8), kvt,
                    page_table, cache_seqlens, k0, page_table.stride(0),
                    page.bit_length() - 1, capblks, batch, length, 1)
    return kvt, k0, lens


def attn(ext, q_fp8, k_cache, v_cache, page_table, cache_seqlens, k_scale, v_scale,
         sm_scale_qkf, batch, length, cap, page, out, split=None, window=0, seq_lens=None, pre=None,
         gate=None, gstride=0, ng_eps=0.0):
    """Prefill attention: gather + fmha4 (or fmha2 for large sliding prefills), split-KV + combine when the
    grid under-fills the GPU. Full layers (window 0): keys [0, cache_seqlens). Sliding layers: keys
    [k0, cache_seqlens) with k0 = max(0, seq_lens - (window - 1)) gathered from position k0 (cap = the windowed
    capacity). q_fp8 [tokens,16,64]; caches flat fp8 rows; out bf16 [tokens,16,64]. cap % 256 == 0.
    Graph-safe: fixed grids from shapes, lengths read on device."""
    capblks = cap // 128
    device = q_fp8.device
    if pre is not None:   # attn_prefetch gathered the old-context blocks; the caller joined its stream
        kvt, k0, lens = pre
        ext.gather_part(k_cache.view(torch.uint8), v_cache.view(torch.uint8), kvt,
                        page_table, cache_seqlens, k0, page_table.stride(0),
                        page.bit_length() - 1, capblks, batch, length, 2)
    elif (PD_GATHERP and hasattr(ext, "gatherp") and cache_seqlens.dtype == torch.int32
          and (not window or seq_lens.dtype == torch.int32)):
        # [prefill-def] PDL gather after qkf with the window lens folded in (no sliding_lens kernel)
        kvt = torch.empty((batch * 2 * capblks, 16384), dtype=torch.uint8, device=device)
        lens = torch.empty_like(cache_seqlens) if window else cache_seqlens
        ext.gatherp(k_cache.view(torch.uint8), v_cache.view(torch.uint8), kvt, page_table, cache_seqlens,
                    seq_lens if window else cache_seqlens[:0], lens if window else cache_seqlens[:0],
                    page_table.stride(0), page.bit_length() - 1, capblks, batch, length, window)
    else:
        kvt = torch.empty((batch * 2 * capblks, 16384), dtype=torch.uint8, device=device)
        if window and seq_lens.dtype == torch.int32 and cache_seqlens.dtype == torch.int32:
            k0 = torch.empty_like(seq_lens)
            lens = torch.empty_like(cache_seqlens)
            ext.sliding_lens(seq_lens, cache_seqlens, k0, lens, window)
        elif window:
            k0 = (seq_lens - (window - 1)).clamp_(min=0)
            lens = cache_seqlens - k0
        else:
            k0 = cache_seqlens[:0]
            lens = cache_seqlens
        ext.gather(k_cache.view(torch.uint8), v_cache.view(torch.uint8), kvt,
                   page_table, cache_seqlens, k0, page_table.stride(0),
                   page.bit_length() - 1, capblks, batch)
    smqk = sm_scale_qkf * LOG2E
    rows = batch * length * 16
    if USE_FMHA4 and not (window and batch * length > FMHA4_SLIDING_MAX_TOKENS):
        nc = 3
        if split is None:
            nc, split = pick_cfg4(batch, length, min(capblks, (window + 23) // 128 + 2) if window else capblks)
        if gate is not None:   # out receives o_norm_gate(attention): returns True
            if split <= 1:
                ext.fmha4ngn_split(q_fp8.view(torch.uint8), kvt, out, lens, k_scale, v_scale, smqk, batch, length,
                                   capblks, window, gate, gstride, ng_eps, nc)
                return True
            po = torch.empty((split, rows, 64), dtype=torch.float16, device=device)
            pml = torch.empty((split, rows, 2), dtype=torch.float32, device=device)
            ext.fmha4n_split(q_fp8.view(torch.uint8), kvt, out, po, pml, lens, k_scale, v_scale,
                             smqk, batch, length, capblks, split, window, nc)
            ext.combine_ng(po, pml, out, rows, split, gate, gstride, ng_eps)
            return True
        if split <= 1:
            ext.fmha4n_split(q_fp8.view(torch.uint8), kvt, out, out, out, lens, k_scale, v_scale,
                             smqk, batch, length, capblks, 1, window, nc)
            return out
        po = torch.empty((split, rows, 64), dtype=torch.float16, device=device)
        pml = torch.empty((split, rows, 2), dtype=torch.float32, device=device)
        ext.fmha4n_split(q_fp8.view(torch.uint8), kvt, out, po, pml, lens, k_scale, v_scale,
                         smqk, batch, length, capblks, split, window, nc)
        ext.combine(po, pml, out, rows, split)
        return out
    if split is None:
        split = pick_split(batch, length, min(capblks, (window + 15) // 128 + 2) if window else capblks)
    if split <= 1:
        ext.fmha(q_fp8.view(torch.uint8), kvt, out, lens, k_scale, v_scale,
                 smqk, batch, length, capblks, window)
        return out
    po = torch.empty((split, rows, 64), dtype=torch.float16, device=device)
    pml = torch.empty((split, rows, 2), dtype=torch.float32, device=device)
    ext.fmha_split(q_fp8.view(torch.uint8), kvt, po, pml, lens, k_scale, v_scale,
                   smqk, batch, length, capblks, split, window)
    ext.combine(po, pml, out, rows, split)
    return out
''', 'sk_wsattn_inline', 'exec'), _skw_ns)
sk_wsattn = _types.SimpleNamespace(**_skw_ns)

_skr_ns = {}
exec(compile(r'''# okc: shared module for muse_prefill_layer v16f6 (prefill owner, wave-11)
"""Side-stream routing, rewritten for the critical path it shares SMs with (the pooler GEMM runs concurrently on
the main stream; stubbing these kernels measured +131..147 us per first-turn layer and +18..41 us at turns 1 / 4):

  top8   : one warp per token (8 experts per lane), replacing the Triton _router_top8_kernel (8 sequential tile
           argmaxes per 8-token program: 50 us standalone at 16384 tokens). Scores use the Triton kernel's exact
           instruction sequence (x * -mult, * log2e, ex2.approx.f32, 1 + e, div.full.f32), so the biased scores
           and the left-most-tie argmax pick the same experts; the 8 weights normalize with div.full.f32 (only the
           order of their 8-term sum may differ from Triton's tl.sum).
  align_live: small calls (<= 32768 routes) - align plus pg's live-block list in one 1024-thread CTA.
  align  : moe_align for the LOCAL experts only (local_ids in [0, 32) or -1): count -> one-CTA scan (padding to
           block_m, block -> expert map, n_padded) -> CTA-aggregated scatter. Replaces sglang's count_and_sort +
           moe_align (118 us standalone at 131K routes). The order of routes inside an expert's range is free
           (every route's GEMM rows are independent), padding sits at the end of each range as before, and the
           arrays are sized for 32 experts (544 vs 767 blocks at first turn: fewer empty CTAs downstream).
"""

import torch

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace skr {

__device__ __forceinline__ float ex2_approx(float x) {
    float r;
    asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}
__device__ __forceinline__ float div_full(float a, float b) {
    float r;
    asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

// one warp per token; lane holds experts lane + 32 j, j = 0..7 (NE = 256)
__global__ void __launch_bounds__(256) top8_kernel(
    const float* __restrict__ part, const float* __restrict__ bias, const int* __restrict__ ls_ptr,
    int* __restrict__ ids_out, float* __restrict__ w_out, int* __restrict__ lids_out,
    int T, float nmult, float eps, int slab, int rowst, int SK, int LOCAL)
{
    const int tok = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (tok >= T) return;
    const float* row = part + (size_t)tok * rowst;
    float sc[8], bs[8];
#pragma unroll
    for (int j = 0; j < 8; j++) {
        const int e = lane + 32 * j;
        float lg = row[e];
        if (SK > 1) lg = lg + row[slab + e];
        const float t = lg * nmult;                       // -(logits * mult)
        const float s = div_full(1.0f, 1.0f + ex2_approx(t * 1.4426950216293335f));
        sc[j] = s;
        bs[j] = s + bias[e];
    }
    int sel[8];
    float pk[8];
#pragma unroll
    for (int k = 0; k < 8; k++) {
        float bv = bs[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 8; j++)
            if (bs[j] > bv) { bv = bs[j]; bj = j; }
        int be = lane + 32 * bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, o);
            const int oe = __shfl_xor_sync(0xFFFFFFFFu, be, o);
            if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
        }
        const int owner = be & 31, oj = be >> 5;
        float scv = 0.f;
#pragma unroll
        for (int j = 0; j < 8; j++)
            if (j == oj) scv = sc[j];
        pk[k] = __shfl_sync(0xFFFFFFFFu, scv, owner);
        sel[k] = be;
        if (lane == owner) {
#pragma unroll
            for (int j = 0; j < 8; j++)
                if (j == oj) bs[j] = -1e30f;
        }
    }
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) sum += pk[k];
    const float den = sum + eps;
    const int ls = *ls_ptr;
#pragma unroll
    for (int k = 0; k < 8; k++) {
        if (lane == k) {
            int lid = (sel[k] - ls + 256) % 256;
            lid = lid < LOCAL ? lid : -1;
            const size_t o = (size_t)tok * 8 + k;
            ids_out[o] = sel[k];
            w_out[o] = div_full(pk[k], den);
            lids_out[o] = lid;
        }
    }
}

constexpr int NL = 32;                                    // local experts

__global__ void __launch_bounds__(256) align_count(const int* __restrict__ lids, int numel, int* __restrict__ cnt) {
    __shared__ int h[NL];
    if (threadIdx.x < NL) h[threadIdx.x] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += gridDim.x * blockDim.x) {
        const int e = lids[i];
        if (e >= 0) atomicAdd(&h[e], 1);
    }
    __syncthreads();
    if (threadIdx.x < NL && h[threadIdx.x]) atomicAdd(&cnt[threadIdx.x], h[threadIdx.x]);
}

// one CTA: per-expert offsets (ranges padded to BM), n_padded, block -> expert map, padding sentinels
__global__ void __launch_bounds__(256) align_scan(const int* __restrict__ cnt, int* __restrict__ off,
                                                  int* __restrict__ cur, int* __restrict__ sorted_ids,
                                                  int* __restrict__ block_experts, int* __restrict__ n_padded,
                                                  int numel, int nblocks, int BM) {
    __shared__ int so[NL + 1], sc[NL];
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int e = 0; e < NL; e++) {
            const int c = cnt[e];
            sc[e] = c;
            so[e] = acc;
            acc += (c + BM - 1) / BM * BM;
        }
        so[NL] = acc;
        *n_padded = acc;
    }
    __syncthreads();
    for (int b = threadIdx.x; b < nblocks; b += blockDim.x) {
        const int pos = b * BM;
        int ex = -1;
        for (int e = 0; e < NL; e++)
            if (pos >= so[e] && pos < so[e + 1]) ex = e;
        block_experts[b] = ex;
    }
    for (int e = 0; e < NL; e++)
        for (int p = so[e] + sc[e] + threadIdx.x; p < so[e + 1]; p += blockDim.x) sorted_ids[p] = numel;
    if (threadIdx.x < NL) {
        off[threadIdx.x] = so[threadIdx.x];
        cur[threadIdx.x] = 0;
    }
}

// each CTA reserves its per-expert ranges with one global atomic per expert, then places its routes
__global__ void __launch_bounds__(256) align_scatter(const int* __restrict__ lids, int numel,
                                                     const int* __restrict__ off, int* __restrict__ cur,
                                                     int* __restrict__ sorted_ids, int chunk) {
    __shared__ int h[NL], base[NL];
    if (threadIdx.x < NL) h[threadIdx.x] = 0;
    __syncthreads();
    const int lo = blockIdx.x * chunk, hi = min(numel, lo + chunk);
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const int e = lids[i];
        if (e >= 0) atomicAdd(&h[e], 1);
    }
    __syncthreads();
    if (threadIdx.x < NL) {
        base[threadIdx.x] = h[threadIdx.x] ? off[threadIdx.x] + atomicAdd(&cur[threadIdx.x], h[threadIdx.x]) : 0;
        h[threadIdx.x] = 0;
    }
    __syncthreads();
    for (int i = lo + threadIdx.x; i < hi; i += blockDim.x) {
        const int e = lids[i];
        if (e >= 0) sorted_ids[base[e] + atomicAdd(&h[e], 1)] = i;
    }
}

// Small calls (numel <= 32768): the whole align AND pg's live-block list (pg_tiles) in ONE 1024-thread CTA - counts
// and cursors in shared memory, no global atomics, no count / scan / scatter / tiles launches (at 753 tokens those
// four plus a fill were 23.5 us of serial small kernels between the router's top-8 and the MoE gather).
// live[0] = #live blocks, live[1 + i] = pid_m | wcode << 20 (wcode: smallest allowed width 64 (wmask bit0) / 128
// (bit1) / 192 (bit2) covering the block's valid prefix, else 256), widest class first, pid_m ascending - pg_tiles'
// format and order.
__global__ void __launch_bounds__(1024) align_live_small(const int* __restrict__ lids, int numel,
                                                         int* __restrict__ sorted_ids, int* __restrict__ block_experts,
                                                         int* __restrict__ n_padded, int nblocks, int BM, int wmask,
                                                         int* __restrict__ live) {
    __shared__ int h[NL], cur[NL], so[NL + 1];
    __shared__ int wsum[32];
    __shared__ int base_s;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (tid < NL) { h[tid] = 0; cur[tid] = 0; }
    if (tid == 0) base_s = 0;
    __syncthreads();
    for (int i = tid; i < numel; i += 1024) {
        const int e = lids[i];
        if (e >= 0) atomicAdd(&h[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int e = 0; e < NL; e++) {
            so[e] = acc;
            acc += (h[e] + BM - 1) / BM * BM;
        }
        so[NL] = acc;
        *n_padded = acc;
    }
    __syncthreads();
    for (int b = tid; b < nblocks; b += 1024) {
        const int pos = b * BM;
        int ex = -1;
        for (int e = 0; e < NL; e++)
            if (pos >= so[e] && pos < so[e + 1]) ex = e;
        block_experts[b] = ex;
    }
    for (int e = 0; e < NL; e++)
        for (int p = so[e] + h[e] + tid; p < so[e + 1]; p += 1024) sorted_ids[p] = numel;
    for (int i = tid; i < numel; i += 1024) {
        const int e = lids[i];
        if (e >= 0) sorted_ids[so[e] + atomicAdd(&cur[e], 1)] = i;
    }
    __syncthreads();
    const int npm = so[NL] / BM;                      // every block below n_padded belongs to a local expert
    int code = 3;
    if (tid < npm && BM == 256) {
        const int* sid = sorted_ids + (size_t)tid * 256;
        if ((wmask & 4) && sid[192] >= numel) code = 2;
        if ((wmask & 2) && sid[128] >= numel) code = 1;
        if ((wmask & 1) && sid[64] >= numel) code = 0;
    }
    for (int cls = 3; cls >= 0; cls--) {
        const bool ok = tid < npm && code == cls;
        const unsigned bal = __ballot_sync(0xFFFFFFFFu, ok);
        if (lane == 0) wsum[w] = __popc(bal);
        __syncthreads();
        int off = base_s;
        for (int j = 0; j < w; j++) off += wsum[j];
        if (ok) live[1 + off + __popc(bal & ((1u << lane) - 1u))] = tid | (code << 20);
        __syncthreads();
        if (tid == 0) { int t = 0; for (int j = 0; j < 32; j++) t += wsum[j]; base_s += t; }
        __syncthreads();
    }
    if (tid == 0) live[0] = npm;
}

// align_live_small2 (v18p): align_live_small's outputs without its two contended phases. Each thread loads its
// routes once into registers; they are counted with __match_any_sync into the warp's own 32 counters (the old
// kernel's shared atomics serialized on the hot experts: 400+ routes on one counter, 11.8 us at 753 tokens and
// 19.3 us at 3012); warp e scans expert e's counts over the 32 warps, warp 0 scans the experts; each warp then
// writes its routes at fixed positions (deterministic order: warp, register slot, lane), and the live list's width
// codes come from the counts (an expert's routes fill its range from the start, so block b holds
// min(BM, h[e] - (b - first block of e) * BM) routes) instead of re-reading sorted_ids after a barrier. Same
// n_padded / block_experts / live (order included) and, per expert, the same set of routes in sorted_ids.
constexpr int AL_MAXP = 32;                               // 32768 routes / 1024 threads
__global__ void __launch_bounds__(1024, 1) align_live_small2(const int* __restrict__ lids, int numel,
                                                            int* __restrict__ sorted_ids,
                                                            int* __restrict__ block_experts,
                                                            int* __restrict__ n_padded, int nblocks, int BM,
                                                            int wmask, int* __restrict__ live) {
    __shared__ int hw[32][NL + 1];                        // [warp][expert]: counts, then the warp's next slot
    __shared__ int h[NL], so[NL + 1], bo[NL + 1];
    __shared__ unsigned char code_s[1024];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const unsigned lt = (1u << lane) - 1u;
    hw[w][lane] = 0;
    int ev[AL_MAXP];
#pragma unroll
    for (int j = 0; j < AL_MAXP; j++) {
        const int i = j * 1024 + tid;
        ev[j] = i < numel ? lids[i] : -1;
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < AL_MAXP; j++) {
        if (j * 1024 >= numel) break;
        const int e = ev[j];
        const unsigned m = __match_any_sync(0xFFFFFFFFu, e);
        if (e >= 0 && (m & lt) == 0) hw[w][e] += __popc(m);
        __syncwarp();
    }
    __syncthreads();
    {                                                     // warp w: expert w's exclusive prefix over the warps
        const int c = hw[lane][w];
        int incl = c;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, incl, o);
            if (lane >= o) incl += v;
        }
        hw[lane][w] = incl - c;
        if (lane == 31) h[w] = incl;
    }
    __syncthreads();
    if (w == 0) {                                         // experts' ranges padded to BM
        const int nb = (h[lane] + BM - 1) / BM;
        int incl = nb;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFu, incl, o);
            if (lane >= o) incl += v;
        }
        bo[lane] = incl - nb;
        so[lane] = (incl - nb) * BM;
        if (lane == 31) {
            bo[NL] = incl;
            so[NL] = incl * BM;
            *n_padded = incl * BM;
        }
    }
    __syncthreads();
    const int npm = bo[NL];                               // every block below n_padded belongs to a local expert
    for (int b = tid; b < nblocks; b += 1024) {
        int ex = -1;
        for (int e = 0; e < NL; e++)
            if (b >= bo[e] && b < bo[e + 1]) ex = e;
        block_experts[b] = ex;
        if (b < npm) {
            const int valid = min(BM, h[ex] - (b - bo[ex]) * BM);
            int code = 3;
            if (BM == 256) {
                if ((wmask & 4) && valid <= 192) code = 2;
                if ((wmask & 2) && valid <= 128) code = 1;
                if ((wmask & 1) && valid <= 64) code = 0;
            }
            code_s[b] = (unsigned char)code;
        }
    }
    for (int p = so[w] + h[w] + lane; p < so[w + 1]; p += 32) sorted_ids[p] = numel;   // warp w: expert w's padding
#pragma unroll
    for (int j = 0; j < AL_MAXP; j++) {
        if (j * 1024 >= numel) break;
        const int e = ev[j];
        const unsigned m = __match_any_sync(0xFFFFFFFFu, e);
        if (e >= 0) sorted_ids[so[e] + hw[w][e] + __popc(m & lt)] = j * 1024 + tid;
        __syncwarp();
        if (e >= 0 && (m & lt) == 0) hw[w][e] += __popc(m);
        __syncwarp();
    }
    __syncthreads();
    if (w == 0) {                                         // live list: widest class first, pid_m ascending
        int off = 0;
        for (int cls = 3; cls >= 0; cls--)
            for (int c0 = 0; c0 < npm; c0 += 32) {
                const int b = c0 + lane;
                const bool ok = b < npm && code_s[b] == cls;
                const unsigned bal = __ballot_sync(0xFFFFFFFFu, ok);
                if (ok) live[1 + off + __popc(bal & lt)] = b | (cls << 20);
                off += __popc(bal);
            }
        if (lane == 0) live[0] = npm;
    }
}

// align_live_small3 (v18p): v2's per-warp counters with plain shared atomics instead of __match_any_sync (a warp's
// 32 lanes hold 4 tokens' 8 distinct experts, so one atomic instruction repeats an address at most 4 times) and
// two barriers in all: after the counts, every warp derives the experts' totals, its own offset inside each
// expert's range and the padded ranges in registers (lane e = expert e), so the scatter, the padding sentinels and
// the block -> expert map need no further barrier; the last barrier only gathers the width codes for warp 0's
// live-list compaction. Same outputs as align_live_small up to the order of routes inside an expert's range.
__global__ void __launch_bounds__(1024, 1) align_live_small3(const int* __restrict__ lids, int numel,
                                                            int* __restrict__ sorted_ids,
                                                            int* __restrict__ block_experts,
                                                            int* __restrict__ n_padded, int nblocks, int BM,
                                                            int wmask, int* __restrict__ live) {
    __shared__ int hw[32][NL + 1];                        // [warp][expert] route counts
    __shared__ int cur[32][NL + 1];                       // [warp][expert] the warp's next slot
    __shared__ unsigned char code_s[1024];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    hw[w][lane] = 0;
    int ev[AL_MAXP];
#pragma unroll
    for (int j = 0; j < AL_MAXP; j++) {
        const int i = j * 1024 + tid;
        ev[j] = i < numel ? __ldg(lids + i) : -1;
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < AL_MAXP; j++) {
        if (j * 1024 >= numel) break;
        if (ev[j] >= 0) atomicAdd(&hw[w][ev[j]], 1);
    }
    __syncthreads();
    int before = 0, total = 0;                            // lane e: expert e's routes in warps < w, in all warps
#pragma unroll
    for (int v = 0; v < 32; v++) {
        const int c = hw[v][lane];
        total += c;
        before += v < w ? c : 0;
    }
    const int nb = (total + BM - 1) / BM;                 // expert lane's blocks
    int incl = nb;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_up_sync(0xFFFFFFFFu, incl, o);
        if (lane >= o) incl += x;
    }
    const int b0 = incl - nb;                             // expert lane's first block
    const int npm = __shfl_sync(0xFFFFFFFFu, incl, 31);  // every block below n_padded belongs to a local expert
    cur[w][lane] = b0 * BM + before;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < AL_MAXP; j++) {
        if (j * 1024 >= numel) break;
        const int e = ev[j];
        if (e >= 0) sorted_ids[atomicAdd(&cur[w][e], 1)] = j * 1024 + tid;
    }
    {                                                     // warp w: expert w's padding sentinels
        const int s0 = __shfl_sync(0xFFFFFFFFu, b0, w) * BM;
        const int s1 = s0 + __shfl_sync(0xFFFFFFFFu, nb, w) * BM;
        for (int p = s0 + __shfl_sync(0xFFFFFFFFu, total, w) + lane; p < s1; p += 32) sorted_ids[p] = numel;
    }
    if (tid == 0) *n_padded = npm * BM;
    for (int bb = w * 32; bb < nblocks; bb += 1024) {     // block -> expert map and the live width codes
        const int b = bb + lane;
        int ex = -1, valid = 0;
#pragma unroll
        for (int e = 0; e < NL; e++) {
            const int eb0 = __shfl_sync(0xFFFFFFFFu, b0, e), enb = __shfl_sync(0xFFFFFFFFu, nb, e);
            const int et = __shfl_sync(0xFFFFFFFFu, total, e);
            if (b >= eb0 && b < eb0 + enb) {
                ex = e;
                valid = min(BM, et - (b - eb0) * BM);
            }
        }
        if (b < nblocks) block_experts[b] = ex;
        if (b < npm) {
            int code = 3;
            if (BM == 256) {
                if ((wmask & 4) && valid <= 192) code = 2;
                if ((wmask & 2) && valid <= 128) code = 1;
                if ((wmask & 1) && valid <= 64) code = 0;
            }
            code_s[b] = (unsigned char)code;
        }
    }
    __syncthreads();
    if (w == 0) {                                         // live list: widest class first, pid_m ascending
        const unsigned lt = (1u << lane) - 1u;
        int off = 0;
        for (int cls = 3; cls >= 0; cls--)
            for (int c0 = 0; c0 < npm; c0 += 32) {
                const int b = c0 + lane;
                const bool ok = b < npm && code_s[b] == cls;
                const unsigned bal = __ballot_sync(0xFFFFFFFFu, ok);
                if (ok) live[1 + off + __popc(bal & lt)] = b | (cls << 20);
                off += __popc(bal);
            }
        if (lane == 0) live[0] = npm;
    }
}

}  // namespace skr

template <typename... KA, typename... AA>
static inline void skr_carve_launch(int carve, void (*fn)(KA...), dim3 grid, dim3 block, cudaStream_t st, AA&&... a) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = grid;
    lc.blockDim = block;
    lc.dynamicSmemBytes = 0;
    lc.stream = st;
    cudaLaunchAttribute la[1];
    la[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    la[0].val.sharedMemCarveout = carve;
    lc.attrs = la;
    lc.numAttrs = 1;
    cudaLaunchKernelEx(&lc, fn, static_cast<KA>(a)...);
}

void top8(torch::Tensor part, torch::Tensor bias, torch::Tensor ls, torch::Tensor ids, torch::Tensor w,
          torch::Tensor lids, int64_t T, double mult, double eps, int64_t slab, int64_t rowst, int64_t SK,
          int64_t LOCAL) {
    const int blocks = (int)((T * 32 + 255) / 256);
    skr_carve_launch(0, skr::top8_kernel, dim3(blocks), dim3(256), at::cuda::getCurrentCUDAStream(),
        part.data_ptr<float>(), bias.data_ptr<float>(), ls.data_ptr<int>(),
        ids.data_ptr<int>(), w.data_ptr<float>(), lids.data_ptr<int>(), (int)T, (float)(-mult), (float)eps,
        (int)slab, (int)rowst, (int)SK, (int)LOCAL);
}

void align(torch::Tensor lids, torch::Tensor cnt, torch::Tensor off, torch::Tensor cur, torch::Tensor sorted_ids,
           torch::Tensor block_experts, torch::Tensor n_padded, int64_t numel, int64_t BM) {
    auto st = at::cuda::getCurrentCUDAStream();
    const int nblocks = (int)block_experts.numel();
    const int chunk = 4096;
    const int nscat = (int)((numel + chunk - 1) / chunk);
    skr::align_count<<<nscat, 256, 0, st>>>(lids.data_ptr<int>(), (int)numel, cnt.data_ptr<int>());
    skr::align_scan<<<1, 256, 0, st>>>(cnt.data_ptr<int>(), off.data_ptr<int>(), cur.data_ptr<int>(),
                                      sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(),
                                      n_padded.data_ptr<int>(), (int)numel, nblocks, (int)BM);
    skr::align_scatter<<<nscat, 256, 0, st>>>(lids.data_ptr<int>(), (int)numel, off.data_ptr<int>(),
                                             cur.data_ptr<int>(), sorted_ids.data_ptr<int>(), chunk);
}

void align_live(torch::Tensor lids, torch::Tensor sorted_ids, torch::Tensor block_experts, torch::Tensor n_padded,
                torch::Tensor live, int64_t numel, int64_t BM, int64_t wmask, int64_t version) {
    TORCH_CHECK(numel <= 32768 && live.numel() == block_experts.numel() + 1, "align_live: small calls only");
    auto st = at::cuda::getCurrentCUDAStream();
    if (version == 1)
        skr::align_live_small<<<1, 1024, 0, st>>>(
            lids.data_ptr<int>(), (int)numel, sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(),
            n_padded.data_ptr<int>(), (int)block_experts.numel(), (int)BM, (int)wmask, live.data_ptr<int>());
    else if (version == 2)
        skr::align_live_small2<<<1, 1024, 0, st>>>(
            lids.data_ptr<int>(), (int)numel, sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(),
            n_padded.data_ptr<int>(), (int)block_experts.numel(), (int)BM, (int)wmask, live.data_ptr<int>());
    else
        skr::align_live_small3<<<1, 1024, 0, st>>>(
            lids.data_ptr<int>(), (int)numel, sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(),
            n_padded.data_ptr<int>(), (int)block_experts.numel(), (int)BM, (int)wmask, live.data_ptr<int>());
}
"""


def top8(ext, logits, bias, ls, ids, w, lids, T, mult, eps, slab, rowst, sk, local):
    ext.top8(logits, bias, ls, ids, w, lids, T, mult, eps, slab, rowst, sk, local)


def align(ext, local_ids, block_m):
    """(sorted_ids, block_experts, n_padded) over the local experts, sglang moe_align layout."""
    numel = local_ids.numel()
    device = local_ids.device
    max_pad = numel + 32 * (block_m - 1)
    nblocks = (max_pad + block_m - 1) // block_m
    sorted_ids = torch.empty((nblocks * block_m,), dtype=torch.int32, device=device)
    block_experts = torch.empty((nblocks,), dtype=torch.int32, device=device)
    n_padded = torch.empty((1,), dtype=torch.int32, device=device)
    cnt = torch.zeros((32,), dtype=torch.int32, device=device)
    off = torch.empty((32,), dtype=torch.int32, device=device)
    cur = torch.empty((32,), dtype=torch.int32, device=device)
    ext.align(local_ids.view(-1), cnt, off, cur, sorted_ids, block_experts, n_padded, numel, block_m)
    return sorted_ids, block_experts, n_padded


def align_counts(ext, local_ids, block_m):
    numel = local_ids.numel()
    device = local_ids.device
    max_pad = numel + 32 * (block_m - 1)
    nblocks = (max_pad + block_m - 1) // block_m
    sorted_ids = torch.empty((nblocks * block_m,), dtype=torch.int32, device=device)
    block_experts = torch.empty((nblocks,), dtype=torch.int32, device=device)
    n_padded = torch.empty((1,), dtype=torch.int32, device=device)
    cnt = torch.zeros((32,), dtype=torch.int32, device=device)
    off = torch.empty((32,), dtype=torch.int32, device=device)
    cur = torch.empty((32,), dtype=torch.int32, device=device)
    ext.align(local_ids.view(-1), cnt, off, cur, sorted_ids, block_experts, n_padded, numel, block_m)
    return sorted_ids, block_experts, n_padded, cnt, off


ALIGN_LIVE_MAX = 32768   # routes (tokens * 8) up to which align_live runs (one CTA)


def align_live(ext, local_ids, block_m, wmask, version=3):
    """align() plus pg's live-block list in one launch for small calls: (sorted_ids, block_experts, n_padded, live)."""
    numel = local_ids.numel()
    device = local_ids.device
    max_pad = numel + 32 * (block_m - 1)
    nblocks = (max_pad + block_m - 1) // block_m
    sorted_ids = torch.empty((nblocks * block_m,), dtype=torch.int32, device=device)
    block_experts = torch.empty((nblocks,), dtype=torch.int32, device=device)
    n_padded = torch.empty((1,), dtype=torch.int32, device=device)
    live = torch.empty((nblocks + 1,), dtype=torch.int32, device=device)
    ext.align_live(local_ids.view(-1), sorted_ids, block_experts, n_padded, live, numel, block_m, wmask, version)
    return sorted_ids, block_experts, n_padded, live
''', 'sk_route_inline', 'exec'), _skr_ns)
sk_route = _types.SimpleNamespace(**_skr_ns)

_nr_ns = {}
exec(compile(r'''# okc: shared module for muse_prefill_layer (prefill owner, wave-12)
"""Fused layer boundaries without the intermediate residual stream (H = 8192, bf16 branches, fp32 stream).

The baseline runs FusedPostNormResidualPreNorm twice: after attention it writes stream1 (fp32) and ffn_input;
after the MoE it reads stream1 back, writes stream2 and next_attn_input. Here
  nr_attn: stream1 = a1 * stream0 + b1 * bf16(rms(attn_out)) stays in registers; writes ffn_input only
  nr_ffn:  recomputes stream1 with the same code, then stream2 = a2 * stream1 + b2 * bf16(rms(bf16(w2 * ffn_out)))
           (post norm with input scale), writes stream2 and next_attn_input = bf16(rms(stream2) * w_next)
so stream1 is never written nor read (-2 x 4 B, +4 B (stream0 again) +2 B (attn_out again) per element).
Math follows the baseline Triton kernel (_fused_norm_residual_triton_kernel): fp32 sums of squares, rsqrt(ss / H +
eps), bf16 round trips of the normed branch, effective weights cast to bf16, channel-wise alpha / beta in fp32.
One 512-thread CTA per row; thread t owns elements k * 2048 + 4 t + [0, 4), k = 0..3.
"""

import os

import torch

_EXT = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace nrk {

constexpr int H = 8192;
constexpr int NT = 512;

__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

__device__ __forceinline__ uint2 ld_u2(const __nv_bfloat16* p) { return __ldg(reinterpret_cast<const uint2*>(p)); }
// streaming row data: do not allocate in L1, so the per-element weights (alpha / beta / norm weights, read by every
// row) stay L1-resident
__device__ __forceinline__ uint2 ld_u2_na(const __nv_bfloat16* p) {
    unsigned long long epol = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(epol));
    uint2 r;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(r.x), "=r"(r.y) : "l"(p), "l"(epol));
    return r;
}
__device__ __forceinline__ void ld_f4_na(const float* p, float* v) {
    unsigned long long epol = 0;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(epol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.f32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "l"(p), "l"(epol));
}
__device__ __forceinline__ float2 unpk(unsigned u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}
__device__ __forceinline__ unsigned pk(float a, float b) {
    const __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const unsigned*>(&h);
}
__device__ __forceinline__ void ld_f4(const float* p, float* v, bool stream) {
    const float4 f = stream ? __ldcs(reinterpret_cast<const float4*>(p)) : __ldg(reinterpret_cast<const float4*>(p));
    v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
}

// block-wide sums of NV values (NV <= 2): warp xor tree, then every thread adds the 16 warp partials in order
template <int NV>
__device__ __forceinline__ void block_sum(float (&v)[NV], float (*red)[16]) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
#pragma unroll
    for (int i = 0; i < NV; i++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) v[i] += __shfl_xor_sync(0xFFFFFFFFu, v[i], o);
        if (lane == 0) red[i][wid] = v[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < NV; i++) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 16; w++) s += red[i][w];
        v[i] = s;
    }
}

// stream1 = a1 * stream0 + b1 * bf16(attn * rstd1) for this thread's 16 elements (s holds stream0 on entry);
// bp holds the attention branch as packed bf16 pairs
__device__ __forceinline__ void stream1_of(float (&s)[16], const unsigned (&bp)[8], float rstd1,
                                           const float* __restrict__ a1, const float* __restrict__ b1, int tid) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
        float al[4], be[4];
        ld_f4(a1 + k * 2048 + 4 * tid, al, false);
        ld_f4(b1 + k * 2048 + 4 * tid, be, false);
#pragma unroll
        for (int h = 0; h < 2; h++) {
            const float2 x = unpk(bp[2 * k + h]);
            const int i = 4 * k + 2 * h;
            s[i] = __fmaf_rn(al[2 * h], s[i], __fmul_rn(be[2 * h], bf16r(__fmul_rn(x.x, rstd1))));
            s[i + 1] = __fmaf_rn(al[2 * h + 1], s[i + 1], __fmul_rn(be[2 * h + 1], bf16r(__fmul_rn(x.y, rstd1))));
        }
    }
}

struct RowData {
    unsigned bp[8], fp[8];   // attention / ffn branch, packed bf16 pairs
    float s[16];             // stream0
};

template <int MODE>
__device__ __forceinline__ void load_row(RowData& d, const __nv_bfloat16* __restrict__ attn,
                                         const float* __restrict__ s0, const __nv_bfloat16* __restrict__ ffn,
                                         size_t base, int tid) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const uint2 u = ld_u2_na(attn + base + k * 2048 + 4 * tid);
        d.bp[2 * k] = u.x; d.bp[2 * k + 1] = u.y;
        ld_f4_na(s0 + base + k * 2048 + 4 * tid, d.s + 4 * k);
        if (MODE == 1) {
            const uint2 v = ld_u2_na(ffn + base + k * 2048 + 4 * tid);
            d.fp[2 * k] = v.x; d.fp[2 * k + 1] = v.y;
        }
    }
}

// MODE 0: attention boundary (writes out = ffn_input). MODE 1: ffn boundary (recomputes stream1, writes s2out and
// out = next_attn_input).
template <int MODE>
__device__ __forceinline__ void compute_row(RowData& d, __nv_bfloat16* __restrict__ out, float* __restrict__ s2out,
    const float* __restrict__ a1, const float* __restrict__ b1, const __nv_bfloat16* __restrict__ wpre1,
    const __nv_bfloat16* __restrict__ wpost2, const float* __restrict__ a2, const float* __restrict__ b2,
    const __nv_bfloat16* __restrict__ wpre2, float eps_post1, float eps_pre1, float eps_post2, float eps_pre2,
    size_t base, int tid, float (*red)[2][16])
{
    float r1[2] = {0.f, 0.f};
#pragma unroll
    for (int q = 0; q < 8; q++) {
        const float2 x = unpk(d.bp[q]);
        r1[0] = __fmaf_rn(x.x, x.x, r1[0]);
        r1[0] = __fmaf_rn(x.y, x.y, r1[0]);
    }
    if (MODE == 1) {
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const uint2 wu = ld_u2(wpost2 + k * 2048 + 4 * tid);
            const unsigned ww[2] = {wu.x, wu.y};
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float2 x = unpk(d.fp[2 * k + h]), w = unpk(ww[h]);
                d.fp[2 * k + h] = pk(__fmul_rn(x.x, w.x), __fmul_rn(x.y, w.y));   // bf16(ffn * w_post): input scale
                const float2 y = unpk(d.fp[2 * k + h]);
                r1[1] = __fmaf_rn(y.x, y.x, r1[1]);
                r1[1] = __fmaf_rn(y.y, y.y, r1[1]);
            }
        }
        block_sum<2>(r1, red[0]);
    } else {
        float r[1] = {r1[0]};
        block_sum<1>(r, red[0]);
        r1[0] = r[0];
    }
    const float rstd1 = rsqrtf(__fmaf_rn(r1[0], 1.0f / H, eps_post1));
    stream1_of(d.s, d.bp, rstd1, a1, b1, tid);
    const __nv_bfloat16* wpre = wpre1;
    float eps_pre = eps_pre1;
    if (MODE == 1) {
        const float rstd3 = rsqrtf(__fmaf_rn(r1[1], 1.0f / H, eps_post2));
#pragma unroll
        for (int k = 0; k < 4; k++) {
            float al[4], be[4];
            ld_f4(a2 + k * 2048 + 4 * tid, al, false);
            ld_f4(b2 + k * 2048 + 4 * tid, be, false);
#pragma unroll
            for (int h = 0; h < 2; h++) {
                const float2 y = unpk(d.fp[2 * k + h]);
                const int i = 4 * k + 2 * h;
                d.s[i] = __fmaf_rn(al[2 * h], d.s[i], __fmul_rn(be[2 * h], bf16r(__fmul_rn(y.x, rstd3))));
                d.s[i + 1] = __fmaf_rn(al[2 * h + 1], d.s[i + 1], __fmul_rn(be[2 * h + 1], bf16r(__fmul_rn(y.y, rstd3))));
            }
            __stcs(reinterpret_cast<float4*>(s2out + base + k * 2048 + 4 * tid),
                   make_float4(d.s[4 * k], d.s[4 * k + 1], d.s[4 * k + 2], d.s[4 * k + 3]));
        }
        wpre = wpre2;
        eps_pre = eps_pre2;
    }
    uint2 wu[4];
#pragma unroll
    for (int k = 0; k < 4; k++) wu[k] = ld_u2(wpre + k * 2048 + 4 * tid);
    float r2[1] = {0.f};
#pragma unroll
    for (int i = 0; i < 16; i++) r2[0] = __fmaf_rn(d.s[i], d.s[i], r2[0]);
    block_sum<1>(r2, red[1]);
    const float rstd2 = rsqrtf(__fmaf_rn(r2[0], 1.0f / H, eps_pre));
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float2 w0 = unpk(wu[k].x), w1 = unpk(wu[k].y);
        uint2 o;
        o.x = pk(__fmul_rn(__fmul_rn(d.s[4 * k], rstd2), w0.x), __fmul_rn(__fmul_rn(d.s[4 * k + 1], rstd2), w0.y));
        o.y = pk(__fmul_rn(__fmul_rn(d.s[4 * k + 2], rstd2), w1.x), __fmul_rn(__fmul_rn(d.s[4 * k + 3], rstd2), w1.y));
        *reinterpret_cast<uint2*>(out + base + k * 2048 + 4 * tid) = o;
    }
}

// PERSIST 0: one row per CTA (2 CTAs / SM). PERSIST 1: grid-stride over rows, the next row's loads issued before the
// current row's reductions (1 CTA / SM, up to 128 registers).
template <int MODE, int PERSIST>
__global__ void __launch_bounds__(NT, PERSIST ? 1 : 2) nr_kernel(
    const __nv_bfloat16* __restrict__ attn, const float* __restrict__ s0, const __nv_bfloat16* __restrict__ ffn,
    __nv_bfloat16* __restrict__ out, float* __restrict__ s2out,
    const float* __restrict__ a1, const float* __restrict__ b1, const __nv_bfloat16* __restrict__ wpre1,
    const __nv_bfloat16* __restrict__ wpost2, const float* __restrict__ a2, const float* __restrict__ b2,
    const __nv_bfloat16* __restrict__ wpre2, float eps_post1, float eps_pre1, float eps_post2, float eps_pre2,
    int rows)
{
    __shared__ float red[2][2][16];
    const int tid = threadIdx.x;
    if (!PERSIST) {
        RowData d;
        const size_t base = (size_t)blockIdx.x * H;
        load_row<MODE>(d, attn, s0, ffn, base, tid);
        compute_row<MODE>(d, out, s2out, a1, b1, wpre1, wpost2, a2, b2, wpre2, eps_post1, eps_pre1, eps_post2,
                          eps_pre2, base, tid, red);
        return;
    }
    RowData cur, nxt;
    int row = blockIdx.x;
    if (row < rows) load_row<MODE>(cur, attn, s0, ffn, (size_t)row * H, tid);
    for (; row < rows; row += gridDim.x) {
        const int nrow = row + gridDim.x;
        if (nrow < rows) load_row<MODE>(nxt, attn, s0, ffn, (size_t)nrow * H, tid);
        compute_row<MODE>(cur, out, s2out, a1, b1, wpre1, wpost2, a2, b2, wpre2, eps_post1, eps_pre1, eps_post2,
                          eps_pre2, (size_t)row * H, tid, red);
        cur = nxt;
    }
}

__device__ __forceinline__ void mb_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
__device__ __forceinline__ void mb_expect(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned bar, unsigned phase) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 :: "r"(bar), "r"(phase) : "memory");
}
__device__ __forceinline__ void bulk_g2s(unsigned dst, const void* src, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}

// TMA-streamed rows: one persistent 512-thread CTA per SM and two smem stages of one row each (stream0 fp32, the
// attention branch and, MODE 1, the ffn branch); thread 0 bulk-copies row r + 2 * grid into a stage as soon as every
// thread has copied it to registers, so HBM reads stay in flight through the reductions and the stores
template <int MODE>
__global__ void __launch_bounds__(NT, 1) nr_tma_kernel(
    const __nv_bfloat16* __restrict__ attn, const float* __restrict__ s0, const __nv_bfloat16* __restrict__ ffn,
    __nv_bfloat16* __restrict__ out, float* __restrict__ s2out,
    const float* __restrict__ a1, const float* __restrict__ b1, const __nv_bfloat16* __restrict__ wpre1,
    const __nv_bfloat16* __restrict__ wpost2, const float* __restrict__ a2, const float* __restrict__ b2,
    const __nv_bfloat16* __restrict__ wpre2, float eps_post1, float eps_pre1, float eps_post2, float eps_pre2,
    int rows)
{
    constexpr unsigned SB0 = H * 4, SBA = H * 2, SBF = MODE == 1 ? H * 2 : 0, STG = SB0 + SBA + SBF;
    extern __shared__ __align__(128) char sm[];
    __shared__ float red[2][2][16];
    __shared__ __align__(8) unsigned long long bar[2];
    const int tid = threadIdx.x;
    const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
    const unsigned b0 = (unsigned)__cvta_generic_to_shared(&bar[0]);
    if (tid == 0) {
        mb_init(b0, 1);
        mb_init(b0 + 8, 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    auto issue = [&](int r, int st) {
        const unsigned bar_s = b0 + 8 * st, dst = sbase + st * STG;
        mb_expect(bar_s, STG);
        bulk_g2s(dst, s0 + (size_t)r * H, SB0, bar_s);
        bulk_g2s(dst + SB0, attn + (size_t)r * H, SBA, bar_s);
        if (MODE == 1) bulk_g2s(dst + SB0 + SBA, ffn + (size_t)r * H, SBF, bar_s);
    };
    int row = blockIdx.x;
    if (tid == 0) {
        if (row < rows) issue(row, 0);
        if (row + (int)gridDim.x < rows) issue(row + gridDim.x, 1);
    }
    int st = 0;
    unsigned ph0 = 0, ph1 = 0;
    for (; row < rows; row += gridDim.x) {
        mb_wait(b0 + 8 * st, st ? ph1 : ph0);
        if (st) ph1 ^= 1; else ph0 ^= 1;
        RowData d;
        const char* stg = sm + st * STG;
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float4 f = *reinterpret_cast<const float4*>(stg + (size_t)(k * 2048 + 4 * tid) * 4);
            d.s[4 * k] = f.x; d.s[4 * k + 1] = f.y; d.s[4 * k + 2] = f.z; d.s[4 * k + 3] = f.w;
            const uint2 u = *reinterpret_cast<const uint2*>(stg + SB0 + (size_t)(k * 2048 + 4 * tid) * 2);
            d.bp[2 * k] = u.x; d.bp[2 * k + 1] = u.y;
            if (MODE == 1) {
                const uint2 v = *reinterpret_cast<const uint2*>(stg + SB0 + SBA + (size_t)(k * 2048 + 4 * tid) * 2);
                d.fp[2 * k] = v.x; d.fp[2 * k + 1] = v.y;
            }
        }
        __syncthreads();   // every thread has its copy of the stage
        if (tid == 0 && row + 2 * (int)gridDim.x < rows) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(row + 2 * gridDim.x, st);
        }
        compute_row<MODE>(d, out, s2out, a1, b1, wpre1, wpost2, a2, b2, wpre2, eps_post1, eps_pre1, eps_post2,
                          eps_pre2, (size_t)row * H, tid, red);
        st ^= 1;
    }
}

int sm_count() {
    static int n = 0;
    if (!n) {
        int dev;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    }
    return n;
}

// post-expert norm + weighted sum over the 8 slots (fused_post_expert_norm_weighted_sum, weight_first): out[t] =
// sum_k s[t,k] * (y[t*8+k] * w) * rsqrt(mean((y*w)^2) + eps) over slots with ids >= 0. One 256-thread CTA per token,
// 16 elements per thread (2 x 8 bf16 chunks: c = tid, tid + 256), one block reduction per local slot.
__global__ void __launch_bounds__(256) pexp_kernel(const __nv_bfloat16* __restrict__ y, const float* __restrict__ s,
                                                   const int* __restrict__ ids, const __nv_bfloat16* __restrict__ w,
                                                   __nv_bfloat16* __restrict__ out, float eps) {
    __shared__ float red[2][8];
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; i++) acc[i] = 0.f;
    int par = 0;
#pragma unroll 1
    for (int j = 0; j < 8; j++) {
        if (ids[t * 8 + j] < 0) continue;   // uniform across the CTA
        const __nv_bfloat16* row = y + ((size_t)t * 8 + j) * 4096;
        uint4 r[2], wr[2];
#pragma unroll
        for (int k = 0; k < 2; k++) {
            asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                         : "=r"(r[k].x), "=r"(r[k].y), "=r"(r[k].z), "=r"(r[k].w)
                         : "l"(row + 8 * (tid + 256 * k)));
            wr[k] = __ldg(reinterpret_cast<const uint4*>(w + 8 * (tid + 256 * k)));
        }
        float v[16];
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 2; k++) {
            const unsigned* ru = reinterpret_cast<const unsigned*>(&r[k]);
            const unsigned* wu = reinterpret_cast<const unsigned*>(&wr[k]);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float2 f = unpk(ru[q]), g = unpk(wu[q]);
                const float a = f.x * g.x, b = f.y * g.y;
                v[8 * k + 2 * q] = a;
                v[8 * k + 2 * q + 1] = b;
                ss = fmaf(a, a, ss);
                ss = fmaf(b, b, ss);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
        if (lane == 0) red[par][wid] = ss;
        __syncthreads();
        ss = 0.f;
#pragma unroll
        for (int q = 0; q < 8; q++) ss += red[par][q];
        par ^= 1;
        const float rs = rsqrtf(ss / 4096.f + eps);
        const float sc = s[t * 8 + j];
#pragma unroll
        for (int i = 0; i < 16; i++) acc[i] += (v[i] * rs) * sc;
    }
#pragma unroll
    for (int k = 0; k < 2; k++) {
        uint4 o;
        o.x = pk(acc[8 * k], acc[8 * k + 1]);
        o.y = pk(acc[8 * k + 2], acc[8 * k + 3]);
        o.z = pk(acc[8 * k + 4], acc[8 * k + 5]);
        o.w = pk(acc[8 * k + 6], acc[8 * k + 7]);
        *reinterpret_cast<uint4*>(out + (size_t)t * 4096 + 8 * (tid + 256 * k)) = o;
    }
}

// pg_gather (prefill-gemm's pg_kernel, pg_gather<3, 8>) with the pre-expert RMS norm folded in. One warp per gathered
// row (token slot t of live block li): the token's 4096 bf16 values are read once, squares summed in fp32 (warp xor
// tree), and bf16((x * rstd) * w) - the Triton norm's bf16 output; as fp16 of that value when BF16OUT is false, the
// way pg_gather converts it for fp16 token images - written to the 128B-swizzled k-tile images: chunk q = 32 i + lane (k-tile q >> 3, chunk q & 7) of slot t goes to
// xg + (pm * 64 + (q >> 3)) * 32768 + t * 128 + (((q & 7) ^ (t & 7)) << 4). Slots below the block's wgmma width whose
// route is padding are zero-filled; other slots are never read.
// Persistent warps (3 CTAs of 4 warps per SM) stride over the live blocks' slots, each double-buffering whole rows in
// shared memory with cp.async (2 x 8 KB per warp), so the next row's loads stay in flight while the current row is
// reduced and stored. (Holding the row in registers instead took 239 registers, one CTA per SM: 1.4x slower at 16K.)
__device__ __forceinline__ int eff_nv3(int ent) {   // pg's eff_nv<3>
    const int wc = ent >> 20;
    if (wc & 8) return (wc & 7) ? 32 * ((wc & 7) + 1) : 16;   // pgs: fine width codes 8 | (n / 32 - 1); 8 = 16 tokens
    return wc == 0 ? 64 : (wc == 1 ? 128 : 256);
}

__device__ __forceinline__ void cp16(unsigned dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
}

template <bool BF16OUT>
__global__ void __launch_bounds__(128) pgn_cp_kernel(const __nv_bfloat16* __restrict__ x,
                                                     const float* __restrict__ w, char* __restrict__ xg,
                                                     const int* __restrict__ sorted_ids,
                                                     const int* __restrict__ live, int numel, float eps) {
    extern __shared__ __align__(16) char pgn_sm[];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const char* buf = pgn_sm + wid * 16384;
    const unsigned sbuf = (unsigned)__cvta_generic_to_shared(buf);
    const int items = live[0] * 256, stride = gridDim.x * 4;
    auto next_valid = [&](int it) {
        for (; it < items; it += stride)
            if ((it & 255) < eff_nv3(live[1 + (it >> 8)])) return it;
        return items;
    };
    // each lane copies and later reads only its own 16 B chunks (q = 32 i + lane): no cross-lane hazard on the buffers
    auto issue = [&](int it, int b) {
        const int pm = live[1 + (it >> 8)] & 0xFFFFF;
        const int rid = sorted_ids[pm * 256 + (it & 255)];
        if (rid < numel) {
            const __nv_bfloat16* row = x + (size_t)(rid >> 3) * 4096;   // topk == 8 (host-checked)
#pragma unroll
            for (int i = 0; i < 16; i++) cp16(sbuf + b * 8192 + 16 * (32 * i + lane), row + 8 * (32 * i + lane));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        return rid;
    };
    int it = next_valid(blockIdx.x * 4 + wid);
    if (it >= items) return;
    int b = 0;
    int rid = issue(it, 0);
    while (true) {
        const int nit = next_valid(it + stride);
        int nrid = numel;
        if (nit < items) {
            nrid = issue(nit, b ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        const int t = it & 255, sw = t & 7;
        char* dst = xg + (size_t)(live[1 + (it >> 8)] & 0xFFFFF) * 64 * 32768 + t * 128;
        if (rid >= numel) {
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const int q = 32 * i + lane;
                *reinterpret_cast<uint4*>(dst + (size_t)(q >> 3) * 32768 + (((q & 7) ^ sw) << 4)) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const char* src = buf + b * 8192;
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const uint4 v = *reinterpret_cast<const uint4*>(src + 16 * (32 * i + lane));
                const unsigned* u = reinterpret_cast<const unsigned*>(&v);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float2 f = unpk(u[q]);
                    ss = fmaf(f.x, f.x, ss);
                    ss = fmaf(f.y, f.y, ss);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
            const float rstd = rsqrtf(ss / 4096.f + eps);
#pragma unroll 4
            for (int i = 0; i < 16; i++) {
                const int q = 32 * i + lane;
                const uint4 v = *reinterpret_cast<const uint4*>(src + 16 * q);
                const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + 8 * q));
                const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + 8 * q + 4));
                const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const unsigned* u = reinterpret_cast<const unsigned*>(&v);
                uint4 o;
                unsigned* ou = reinterpret_cast<unsigned*>(&o);
#pragma unroll
                for (int p = 0; p < 4; p++) {
                    const float2 f = unpk(u[p]);
                    const float a = __fmul_rn(__fmul_rn(f.x, rstd), wv[2 * p]);
                    const float c = __fmul_rn(__fmul_rn(f.y, rstd), wv[2 * p + 1]);
                    if (BF16OUT) {
                        const __nv_bfloat162 h = __floats2bfloat162_rn(a, c);
                        ou[p] = *reinterpret_cast<const unsigned*>(&h);
                    } else {
                        const __half2 h = __float22half2_rn(make_float2(bf16r(a), bf16r(c)));
                        ou[p] = *reinterpret_cast<const unsigned*>(&h);
                    }
                }
                *reinterpret_cast<uint4*>(dst + (size_t)(q >> 3) * 32768 + (((q & 7) ^ sw) << 4)) = o;
            }
        }
        if (nit >= items) break;
        it = nit;
        rid = nrid;
        b ^= 1;
    }
}

template <bool BF16OUT>
__global__ void __launch_bounds__(384, 1) pgn_cp12_kernel(const __nv_bfloat16* __restrict__ x,
                                                          const float* __restrict__ w, char* __restrict__ xg,
                                                          const int* __restrict__ sorted_ids,
                                                          const int* __restrict__ live, int numel, float eps) {
    extern __shared__ __align__(16) char pgn_sm[];
    float4 (*ws4)[32] = reinterpret_cast<float4 (*)[32]>(pgn_sm + 12 * 16384);
    for (int idx = threadIdx.x; idx < 512; idx += 384) {
        const int ii = idx >> 5, ll = idx & 31;
        ws4[2 * ii][ll] = __ldg(reinterpret_cast<const float4*>(w + 8 * idx));
        ws4[2 * ii + 1][ll] = __ldg(reinterpret_cast<const float4*>(w + 8 * idx + 4));
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const char* buf = pgn_sm + wid * 16384;
    const unsigned sbuf = (unsigned)__cvta_generic_to_shared(buf);
    const int items = live[0] * 256, stride = gridDim.x * 12;
    auto next_valid = [&](int it) {
        for (; it < items; it += stride)
            if ((it & 255) < eff_nv3(live[1 + (it >> 8)])) return it;
        return items;
    };
    auto issue = [&](int it, int b) {
        const int pm = live[1 + (it >> 8)] & 0xFFFFF;
        const int rid = sorted_ids[pm * 256 + (it & 255)];
        if (rid < numel) {
            const __nv_bfloat16* row = x + (size_t)(rid >> 3) * 4096;
#pragma unroll
            for (int i = 0; i < 16; i++) cp16(sbuf + b * 8192 + 16 * (32 * i + lane), row + 8 * (32 * i + lane));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        return rid;
    };
    int it = next_valid(blockIdx.x * 12 + wid);
    if (it >= items) return;
    int b = 0;
    int rid = issue(it, 0);
    while (true) {
        const int nit = next_valid(it + stride);
        int nrid = numel;
        if (nit < items) {
            nrid = issue(nit, b ^ 1);
            asm volatile("cp.async.wait_group 1;" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }
        const int t = it & 255, sw = t & 7;
        char* dst = xg + (size_t)(live[1 + (it >> 8)] & 0xFFFFF) * 64 * 32768 + t * 128;
        if (rid >= numel) {
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const int q = 32 * i + lane;
                *reinterpret_cast<uint4*>(dst + (size_t)(q >> 3) * 32768 + (((q & 7) ^ sw) << 4)) =
                    make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const char* src = buf + b * 8192;
            float ss = 0.f;
#pragma unroll
            for (int i = 0; i < 16; i++) {
                const uint4 v = *reinterpret_cast<const uint4*>(src + 16 * (32 * i + lane));
                const unsigned* u = reinterpret_cast<const unsigned*>(&v);
#pragma unroll
                for (int q = 0; q < 4; q++) {
                    const float2 f = unpk(u[q]);
                    ss = fmaf(f.x, f.x, ss);
                    ss = fmaf(f.y, f.y, ss);
                }
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
            const float rstd = rsqrtf(ss / 4096.f + eps);
#pragma unroll 8
            for (int i = 0; i < 16; i++) {
                const int q = 32 * i + lane;
                const uint4 v = *reinterpret_cast<const uint4*>(src + 16 * q);
                const float4 w0 = ws4[2 * i][lane];
                const float4 w1 = ws4[2 * i + 1][lane];
                const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
                const unsigned* u = reinterpret_cast<const unsigned*>(&v);
                uint4 o;
                unsigned* ou = reinterpret_cast<unsigned*>(&o);
#pragma unroll
                for (int p = 0; p < 4; p++) {
                    const float2 f = unpk(u[p]);
                    const float a = __fmul_rn(__fmul_rn(f.x, rstd), wv[2 * p]);
                    const float c = __fmul_rn(__fmul_rn(f.y, rstd), wv[2 * p + 1]);
                    if (BF16OUT) {
                        const __nv_bfloat162 h = __floats2bfloat162_rn(a, c);
                        ou[p] = *reinterpret_cast<const unsigned*>(&h);
                    } else {
                        const __half2 h = __float22half2_rn(make_float2(bf16r(a), bf16r(c)));
                        ou[p] = *reinterpret_cast<const unsigned*>(&h);
                    }
                }
                *reinterpret_cast<uint4*>(dst + (size_t)(q >> 3) * 32768 + (((q & 7) ^ sw) << 4)) = o;
            }
        }
        if (nit >= items) break;
        it = nit;
        rid = nrid;
        b ^= 1;
    }
}

}  // namespace nrk

void nr_attn(torch::Tensor attn, torch::Tensor s0, torch::Tensor out, torch::Tensor a1, torch::Tensor b1,
             torch::Tensor wpre1, double eps_post1, double eps_pre1, int64_t persist) {
    TORCH_CHECK(attn.size(1) == nrk::H && s0.size(1) == nrk::H);
    const int rows = (int)attn.size(0);
    auto st = at::cuda::getCurrentCUDAStream();
#define NR_ATTN_ARGS reinterpret_cast<const __nv_bfloat16*>(attn.data_ptr()), s0.data_ptr<float>(), nullptr, \
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), nullptr, a1.data_ptr<float>(), b1.data_ptr<float>(), \
        reinterpret_cast<const __nv_bfloat16*>(wpre1.data_ptr()), nullptr, nullptr, nullptr, nullptr, \
        (float)eps_post1, (float)eps_pre1, 0.f, 0.f, rows
    if (persist == 2) {
        static bool set = false;
        if (!set) {
            cudaFuncSetAttribute(nrk::nr_tma_kernel<0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 6 * nrk::H);
            set = true;
        }
        nrk::nr_tma_kernel<0><<<std::min(rows, nrk::sm_count()), nrk::NT, 2 * 6 * nrk::H, st>>>(NR_ATTN_ARGS);
    } else if (persist) nrk::nr_kernel<0, 1><<<std::min(rows, (int)persist * nrk::sm_count()), nrk::NT, 0, st>>>(NR_ATTN_ARGS);
    else nrk::nr_kernel<0, 0><<<rows, nrk::NT, 0, st>>>(NR_ATTN_ARGS);
#undef NR_ATTN_ARGS
}

void nr_ffn(torch::Tensor attn, torch::Tensor s0, torch::Tensor ffn, torch::Tensor out, torch::Tensor s2,
            torch::Tensor a1, torch::Tensor b1, torch::Tensor wpost2, torch::Tensor a2, torch::Tensor b2,
            torch::Tensor wpre2, double eps_post1, double eps_post2, double eps_pre2, int64_t persist) {
    TORCH_CHECK(attn.size(1) == nrk::H && s0.size(1) == nrk::H && ffn.size(1) == nrk::H);
    const int rows = (int)attn.size(0);
    auto st = at::cuda::getCurrentCUDAStream();
#define NR_FFN_ARGS reinterpret_cast<const __nv_bfloat16*>(attn.data_ptr()), s0.data_ptr<float>(), \
        reinterpret_cast<const __nv_bfloat16*>(ffn.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), \
        s2.data_ptr<float>(), a1.data_ptr<float>(), b1.data_ptr<float>(), nullptr, \
        reinterpret_cast<const __nv_bfloat16*>(wpost2.data_ptr()), a2.data_ptr<float>(), b2.data_ptr<float>(), \
        reinterpret_cast<const __nv_bfloat16*>(wpre2.data_ptr()), (float)eps_post1, 0.f, (float)eps_post2, \
        (float)eps_pre2, rows
    if (persist == 2) {
        static bool set = false;
        if (!set) {
            cudaFuncSetAttribute(nrk::nr_tma_kernel<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * 8 * nrk::H);
            set = true;
        }
        nrk::nr_tma_kernel<1><<<std::min(rows, nrk::sm_count()), nrk::NT, 2 * 8 * nrk::H, st>>>(NR_FFN_ARGS);
    } else if (persist) nrk::nr_kernel<1, 1><<<std::min(rows, (int)persist * nrk::sm_count()), nrk::NT, 0, st>>>(NR_FFN_ARGS);
    else nrk::nr_kernel<1, 0><<<rows, nrk::NT, 0, st>>>(NR_FFN_ARGS);
#undef NR_FFN_ARGS
}

void post_expert_ws(torch::Tensor y, torch::Tensor s, torch::Tensor ids, torch::Tensor w, torch::Tensor out,
                    double eps) {
    TORCH_CHECK(y.size(-1) == 4096 && out.size(1) == 4096 && w.numel() == 4096);
    const int T = (int)out.size(0);
    nrk::pexp_kernel<<<T, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), s.data_ptr<float>(), ids.data_ptr<int>(),
        reinterpret_cast<const __nv_bfloat16*>(w.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        (float)eps);
}

void pgn_gather(torch::Tensor x, torch::Tensor w, torch::Tensor xg, torch::Tensor sorted_ids, torch::Tensor live,
                int64_t numel, double eps, int64_t bf16_out) {
    TORCH_CHECK(x.size(1) == 4096 && numel == x.size(0) * 8 && w.numel() == 4096 && w.scalar_type() == at::kFloat,
                "pgn gather: K 4096, topk 8, fp32 norm weight");
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(nrk::pgn_cp_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(nrk::pgn_cp_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        cudaFuncSetAttribute(nrk::pgn_cp12_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, 212992);
        cudaFuncSetAttribute(nrk::pgn_cp12_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, 212992);
        set = true;
    }
    auto st = at::cuda::getCurrentCUDAStream();
    const int T = (int)x.size(0);
#define PGN_ARGS reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w.data_ptr<float>(), \
        reinterpret_cast<char*>(xg.data_ptr()), sorted_ids.data_ptr<int>(), live.data_ptr<int>(), (int)numel, (float)eps
    if (T <= 2048 || T > 4096) {
        if (bf16_out) nrk::pgn_cp12_kernel<true><<<nrk::sm_count(), 384, 212992, st>>>(PGN_ARGS);
        else nrk::pgn_cp12_kernel<false><<<nrk::sm_count(), 384, 212992, st>>>(PGN_ARGS);
    } else {
        if (bf16_out) nrk::pgn_cp_kernel<true><<<3 * nrk::sm_count(), 128, 65536, st>>>(PGN_ARGS);
        else nrk::pgn_cp_kernel<false><<<3 * nrk::sm_count(), 128, 65536, st>>>(PGN_ARGS);
    }
#undef PGN_ARGS
}
"""


def get_ext():
    global _EXT
    if _EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="sk_nr_pgsw_" + __import__("hashlib").md5(_CUDA_SRC.encode()).hexdigest()[:8],
            cpp_sources="void nr_attn(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, int64_t);\n"
                        "void nr_ffn(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double, double, double, int64_t);\n"
                        "void post_expert_ws(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, double);\n"
                        "void pgn_gather(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, double, int64_t);",
            cuda_sources=_CUDA_SRC, functions=["nr_attn", "nr_ffn", "post_expert_ws", "pgn_gather"],
            extra_cuda_cflags=["-O3", "--ptxas-options=-v", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=os.environ.get("WS_VERBOSE", "0") == "1")
    return _EXT


def params(attn_boundary, ffn_boundary):
    """Kernel operands from the two FusedPostNormResidualPreNorm modules (their cached bf16 effective weights and
    fp32 channel-wise alpha / beta); None when the configuration is not the one these kernels implement."""
    ab, fb = attn_boundary, ffn_boundary
    ab._ensure_cached_weights(torch.bfloat16)
    fb._ensure_cached_weights(torch.bfloat16)
    ok = (not ab._post_norm_is_input_scale and not ab._post_norm.has_weight and ab._use_residual_gate
          and ab._pre_norm.has_weight and fb._post_norm_is_input_scale and fb._post_norm.has_weight
          and fb._use_residual_gate and fb._pre_norm.has_weight and ab._hidden_size == 8192
          and ab._cc_alpha.numel() == 8192 and fb._cc_alpha.numel() == 8192)
    if not ok:
        return None
    return {"a1": ab._cc_alpha, "b1": ab._cc_beta, "wpre1": ab._cc_pre_weight,
            "eps_post1": float(ab._post_norm.eps), "eps_pre1": float(ab._pre_norm.eps),
            "wpost2": fb._cc_post_weight, "a2": fb._cc_alpha, "b2": fb._cc_beta, "wpre2": fb._cc_pre_weight,
            "eps_post2": float(fb._post_norm.eps), "eps_pre2": float(fb._pre_norm.eps)}


PERSIST_ATTN = int(os.environ.get("NR_PERSIST_ATTN", "0"))   # 0 = one row per CTA; n = n persistent CTAs per SM
PERSIST_FFN = int(os.environ.get("NR_PERSIST_FFN", "0"))


def attn_boundary(ext, p, s0, attn, persist=None):
    out = torch.empty_like(attn)
    ext.nr_attn(attn, s0, out, p["a1"], p["b1"], p["wpre1"], p["eps_post1"], p["eps_pre1"],
                PERSIST_ATTN if persist is None else persist)
    return out


def ffn_boundary(ext, p, s0, attn, ffn, persist=None):
    out = torch.empty_like(ffn)
    s2 = torch.empty_like(s0)
    ext.nr_ffn(attn, s0, ffn, out, s2, p["a1"], p["b1"], p["wpost2"], p["a2"], p["b2"], p["wpre2"],
               p["eps_post1"], p["eps_post2"], p["eps_pre2"], PERSIST_FFN if persist is None else persist)
    return out, s2


def post_expert(ext, y, s, ids, w, eps):
    """fused_post_expert_norm_weighted_sum(y.view(T, 8, 4096), s, norm_weight=w, eps, weight_first=True,
    slot_expert_ids=ids) for T tokens: y bf16 [T * 8, 4096] (rows of non-local slots never read)."""
    T = s.shape[0]
    out = torch.empty((T, 4096), dtype=torch.bfloat16, device=y.device)
    ext.post_expert_ws(y, s, ids, w, out, eps)
    return out


def pg_moe_norm(ext, pg, ext_pg, x, w32, eps, aligned, wsf13, gs13, wsf2, bf16=False, live=None, cfg=None):
    """pg.grouped_moe(ext_pg, rms_norm(x) * w, aligned, ...) with the norm applied inside the gather (pgn_gather):
    x is the raw bf16 [T, 4096] pooler output, w32 the fp32 effective norm weight; pg is the pg_kernel module;
    bf16: the module's token images are bf16 (else fp16)."""
    sorted_ids, block_experts, n_padded, block_m = aligned
    assert block_m == 256
    numel = x.shape[0] * 8
    npm = block_experts.shape[0]
    if live is None:   # else precomputed with the align (sk_route.align_live)
        live = pg.live_tiles(ext_pg, block_experts, n_padded, sorted_ids, numel)
    xg_t = torch.empty((npm * 64 * 256 * 64,), dtype=torch.bfloat16 if bf16 else torch.float16, device=x.device)
    ext.pgn_gather(x, w32, xg_t, sorted_ids, live, numel, eps, 1 if bf16 else 0)
    inter_t = pg.run_gg1(ext_pg, xg_t, wsf13, gs13, block_experts, live, npm, numel, cfg=cfg)
    y = torch.empty((numel, 4096), dtype=torch.bfloat16, device=x.device)
    return pg.run_gg2(ext_pg, inter_t, wsf2, y, sorted_ids, block_experts, live, numel, cfg=cfg)
''', 'sk_nr_inline', 'exec'), _nr_ns)
sk_nr = _types.SimpleNamespace(**_nr_ns)

_qkf_ns = {}
exec(compile(r'''# okc: shared module for muse_prefill_layer (prefill owner, wave-12)
"""qkv epilogue in one CUDA kernel (replaces the Triton _qkv_fuse_kernel: per-head RMS norm of q / k, interleaved
RoPE on q / k, q -> fp8, k / v divided by their scales -> fp8 into the paged cache rows).

One warp per token (4 per CTA), the token's 5 x 16 B per lane loaded up front; each of the 5 steps covers four heads
(8 lanes per head, 4 rotary pairs per lane) of the 16 q + 2 k + 2 v; head sums of squares reduce over the 8 lanes.
The token's 32 RoPE angles pos * inv_freq are formed in fp32 as the Triton kernel does, their cos / sin taken in
double precision (the extension builds with --use_fast_math, whose cosf / sinf are the short-range approximations;
the angles reach ~1e5 rad) and shuffled to the lanes that use them. Divisions by the k / v scales are IEEE
(__fdiv_rn); fp8 conversion is cvt.rn.satfinite e4m3 (Triton's). The Triton kernel ran one program per (8 tokens,
head): 47.5 us at 16K tokens for ~62 MB of traffic.
"""

import os

import torch

_EXT = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace qkf {

__device__ __forceinline__ unsigned short f2e4m3x2(float lo, float hi) {
    unsigned short r;
    asm("{\n.reg .b16 t;\ncvt.rn.satfinite.e4m3x2.f32 t, %2, %1;\nmov.b16 %0, t;\n}" : "=h"(r) : "f"(lo), "f"(hi));
    return r;
}

// Branchless 164-bit 3-term FP64 Cody-Waite sincos -> 0-ULP FP32 for |x| <= 1e8, 0 local-memory spills (STL=0, LDL=0)
__device__ __forceinline__ void sincos_fast_d(double x, float& sn, float& cs) {
    constexpr double INV_PIO2 = 0x1.45f306dc9c883p-1;
    constexpr double MAGIC    = 0x1.8p+52;
    constexpr double PIO2_HI  = 0x1.921fb54442d18p+0;
    constexpr double PIO2_MI  = 0x1.1a62633145c07p-54;
    constexpr double PIO2_LO  = -0x1.f1976b7ed8fbcp-110;
    const double t = __fma_rn(x, INV_PIO2, MAGIC);
    const int q = __double2loint(t) & 3;
    const double k = __dsub_rn(t, MAGIC);
    double r = __fma_rn(-k, PIO2_HI, x);
    const double p1 = __dmul_rn(k, PIO2_MI);
    const double e1 = __fma_rn(-k, PIO2_MI, p1);
    const double r1 = __dsub_rn(r, p1);
    const double c1 = __dsub_rn(__dsub_rn(r, r1), p1);
    r = __fma_rn(-k, PIO2_LO, __dadd_rn(r1, __dadd_rn(c1, e1)));
    const double r2 = __dmul_rn(r, r);
    const double sr = __fma_rn(__dmul_rn(r, r2),
        __fma_rn(r2, __fma_rn(r2, __fma_rn(r2, __fma_rn(r2, __fma_rn(r2,
            1.0 / 6227020800.0, -1.0 / 39916800.0), 1.0 / 362880.0),
            -1.0 / 5040.0), 1.0 / 120.0), -1.0 / 6.0), r);
    const double cr = __fma_rn(r2,
        __fma_rn(r2, __fma_rn(r2, __fma_rn(r2, __fma_rn(r2, __fma_rn(r2,
            __fma_rn(r2, -1.0 / 87178291200.0, 1.0 / 479001600.0),
            -1.0 / 3628800.0), 1.0 / 40320.0), -1.0 / 720.0), 1.0 / 24.0), -0.5), 1.0);
    const double s_abs = (q & 1) ? cr : sr;
    const double c_abs = (q & 1) ? sr : cr;
    sn = __double2float_rn((q & 2) ? -s_abs : s_abs);
    cs = __double2float_rn(((q + 1) & 2) ? -c_abs : c_abs);
}

// hq 16, hkv 2, d 64: qkv row = q (1024) | k (128) | v (128) | gate (1024, untouched)
template <bool ROPE>
__global__ void __launch_bounds__(128) qkf_kernel(const __nv_bfloat16* __restrict__ qkv, int64_t stride,
                                                  unsigned char* __restrict__ q_out,
                                                  unsigned char* __restrict__ k_cache,
                                                  unsigned char* __restrict__ v_cache,
                                                  const int64_t* __restrict__ pos, const int64_t* __restrict__ loc,
                                                  const float* __restrict__ k_scale, const float* __restrict__ v_scale,
                                                  const float* __restrict__ inv_freq, int T, float eps) {
    asm volatile("griddepcontrol.launch_dependents;");   // [prefill-def] the PDL gather may launch now
    const int lane = threadIdx.x & 31;
    const int tok = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (tok >= T) return;
    const int sub = lane & 7;
    const __nv_bfloat16* row = qkv + (size_t)tok * stride;
    uint4 u[5];
    if (T > 4096) {
        unsigned long long epol = 0;
        asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(epol));
#pragma unroll
        for (int st = 0; st < 5; st++) {
            asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                         : "=r"(u[st].x), "=r"(u[st].y), "=r"(u[st].z), "=r"(u[st].w)
                         : "l"(row + (4 * st + (lane >> 3)) * 64 + 8 * sub), "l"(epol));
        }
    } else {
#pragma unroll
        for (int st = 0; st < 5; st++)
            u[st] = __ldg(reinterpret_cast<const uint4*>(row + (4 * st + (lane >> 3)) * 64 + 8 * sub));
    }
    const int64_t lrow = loc[tok];
    const float ksc = *k_scale, vsc = *v_scale;
    float c4[4] = {1.f, 1.f, 1.f, 1.f}, s4[4] = {0.f, 0.f, 0.f, 0.f};
    if (ROPE) {
        const float ang = __fmul_rn((float)pos[tok], inv_freq[lane]);
        float sn = 0.f, cs = 1.f;
        sincos_fast_d((double)ang, sn, cs);
#pragma unroll
        for (int k = 0; k < 4; k++) {
            c4[k] = __shfl_sync(0xFFFFFFFFu, cs, 4 * sub + k);
            s4[k] = __shfl_sync(0xFFFFFFFFu, sn, 4 * sub + k);
        }
    }
#pragma unroll
    for (int st = 0; st < 5; st++) {
        const int hh = 4 * st + (lane >> 3);                       // 0..15 q, 16..17 k, 18..19 v
        const unsigned uw[4] = {u[st].x, u[st].y, u[st].z, u[st].w};
        float xe[4], xo[4];
#pragma unroll
        for (int k = 0; k < 4; k++) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[k]));
            xe[k] = f.x;
            xo[k] = f.y;
        }
        float ss = 0.f;
#pragma unroll
        for (int k = 0; k < 4; k++) ss = __fmaf_rn(xo[k], xo[k], __fmaf_rn(xe[k], xe[k], ss));
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 1);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 2);
        ss += __shfl_xor_sync(0xFFFFFFFFu, ss, 4);
        if (st < 4 || lane < 16) {                                  // q / k: RMS norm (no weight), RoPE
            const float r = rsqrtf(__fadd_rn(__fmul_rn(ss, 1.f / 64.f), eps));
#pragma unroll
            for (int k = 0; k < 4; k++) {
                const float a = __fmul_rn(xe[k], r), b = __fmul_rn(xo[k], r);
                if (ROPE) {
                    xe[k] = __fsub_rn(__fmul_rn(a, c4[k]), __fmul_rn(b, s4[k]));
                    xo[k] = __fadd_rn(__fmul_rn(a, s4[k]), __fmul_rn(b, c4[k]));
                } else {
                    xe[k] = a;
                    xo[k] = b;
                }
            }
        }
        uint2 o;
        if (st < 4) {                                               // q
            const unsigned short h0 = f2e4m3x2(xe[0], xo[0]), h1 = f2e4m3x2(xe[1], xo[1]);
            const unsigned short h2 = f2e4m3x2(xe[2], xo[2]), h3 = f2e4m3x2(xe[3], xo[3]);
            o.x = (unsigned)h0 | ((unsigned)h1 << 16);
            o.y = (unsigned)h2 | ((unsigned)h3 << 16);
            *reinterpret_cast<uint2*>(q_out + (size_t)tok * 1024 + hh * 64 + 8 * sub) = o;
        } else {                                                    // k (lanes 0-15) / v (lanes 16-31)
            const float sc = lane < 16 ? ksc : vsc;
            const unsigned short h0 = f2e4m3x2(__fdiv_rn(xe[0], sc), __fdiv_rn(xo[0], sc));
            const unsigned short h1 = f2e4m3x2(__fdiv_rn(xe[1], sc), __fdiv_rn(xo[1], sc));
            const unsigned short h2 = f2e4m3x2(__fdiv_rn(xe[2], sc), __fdiv_rn(xo[2], sc));
            const unsigned short h3 = f2e4m3x2(__fdiv_rn(xe[3], sc), __fdiv_rn(xo[3], sc));
            o.x = (unsigned)h0 | ((unsigned)h1 << 16);
            o.y = (unsigned)h2 | ((unsigned)h3 << 16);
            unsigned char* dst = (lane < 16 ? k_cache : v_cache) + (size_t)lrow * 128 + (hh & 1) * 64 + 8 * sub;
            *reinterpret_cast<uint2*>(dst) = o;
        }
    }
}

}  // namespace qkf

void qkv_fuse(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor k_cache, torch::Tensor v_cache,
              torch::Tensor pos, torch::Tensor loc, torch::Tensor k_scale, torch::Tensor v_scale,
              torch::Tensor inv_freq, int64_t rope, double eps) {
    const int T = (int)qkv.size(0);
    TORCH_CHECK(qkv.stride(1) == 1 && qkv.size(1) >= 1280 && q_out.numel() == (int64_t)T * 1024 &&
                pos.scalar_type() == at::kLong && loc.scalar_type() == at::kLong && inv_freq.numel() == 32,
                "qkv_fuse: hq 16, hkv 2, d 64");
    if (T == 0) return;
    auto st = at::cuda::getCurrentCUDAStream();
#define QKF_ARGS reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), qkv.stride(0), \
        reinterpret_cast<unsigned char*>(q_out.data_ptr()), reinterpret_cast<unsigned char*>(k_cache.data_ptr()), \
        reinterpret_cast<unsigned char*>(v_cache.data_ptr()), pos.data_ptr<int64_t>(), loc.data_ptr<int64_t>(), \
        k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), inv_freq.data_ptr<float>(), T, (float)eps
    if (rope) qkf::qkf_kernel<true><<<(T + 3) / 4, 128, 0, st>>>(QKF_ARGS);
    else qkf::qkf_kernel<false><<<(T + 3) / 4, 128, 0, st>>>(QKF_ARGS);
#undef QKF_ARGS
}
"""


def get_ext():
    global _EXT
    if _EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="sk_qkf_dev",
            cpp_sources="void qkv_fuse(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
                        "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, double);",
            cuda_sources=_CUDA_SRC, functions=["qkv_fuse"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "--ptxas-options=-v", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=os.environ.get("WS_VERBOSE", "0") == "1")
    return _EXT


def qkv_fuse(ext, qkv, q_fp8, k_cache, v_cache, positions, cache_loc, k_scale, v_scale, inv_freq, rope, eps):
    """_qkv_fuse_kernel's work for hq 16, hkv 2, d 64: q_fp8 [T, 16, 64] fp8, k / v cache rows at cache_loc."""
    ext.qkv_fuse(qkv, q_fp8.view(torch.uint8), k_cache.view(torch.uint8), v_cache.view(torch.uint8), positions,
                 cache_loc, k_scale, v_scale, inv_freq, 1 if rope else 0, eps)
''', 'sk_qkf_inline', 'exec'), _qkf_ns)
sk_qkf = _types.SimpleNamespace(**_qkf_ns)

_lt_ns = {}
exec(compile(r'''# okc: shared module for muse_prefill_layer (prefill owner, wave-12)
"""cuBLASLt algorithm choice for the dense bf16 projections (y = x @ W^T, fp32 accumulate, bf16 out).

torch's default dispatch picks one cuBLAS heuristic; at the first-turn token count some other heuristic candidates
are faster on H200 (interleaved medians at M = 16384: o-proj 419 -> 361 us, pooler 1615 -> 1570 us, outputs
bit-identical; qkv / unpooler and M = 753 / 3012 no gain). tune() times the candidates against the real weight
inside prepare() (graph-free, a few ms) and keeps one only if it beats the default by >= 3% with an output equal
to the default's within 1e-3 rel L2. Weights are untouched (same tensor, same precision).
"""

import os
import statistics

import torch

_EXT = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublasLt.h>

namespace ltk {
constexpr int MAXP = 32, MAXA = 32;
struct Plan {
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t a, b, c;
    int n;
    cublasLtMatmulHeuristicResult_t r[MAXA];
};
static Plan g_plan[MAXP];
static int g_np = 0;
static cublasLtHandle_t g_h = nullptr;
}  // namespace ltk

// row-major y[M,N] = x[M,K] @ w[N,K]^T == column-major y'[N,M] = op_T(w'[K,N]) x'[K,M]. info (CPU int64 [2]) <-
// (plan id or -1, number of heuristic candidates)
void lt_plan(int64_t M, int64_t N, int64_t K, int64_t ws_bytes, torch::Tensor info) {
    auto* o = info.data_ptr<int64_t>();
    o[0] = -1;
    o[1] = 0;
    if (!ltk::g_h && cublasLtCreate(&ltk::g_h) != CUBLAS_STATUS_SUCCESS) return;
    if (ltk::g_np >= ltk::MAXP) return;
    ltk::Plan& p = ltk::g_plan[ltk::g_np];
    if (cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return;
    cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta));
    cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb));
    cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, K, N, K);
    cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&p.c, CUDA_R_16BF, N, M, N);
    cublasLtMatmulPreference_t pref;
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws = (size_t)ws_bytes;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws));
    int got = 0;
    cublasLtMatmulAlgoGetHeuristic(ltk::g_h, p.op, p.a, p.b, p.c, p.c, pref, ltk::MAXA, p.r, &got);
    cublasLtMatmulPreferenceDestroy(pref);
    p.n = got;
    o[0] = ltk::g_np++;
    o[1] = got;
}

void lt_run(int64_t plan, int64_t ai, torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ws) {
    ltk::Plan& p = ltk::g_plan[plan];
    const float one = 1.f, zero = 0.f;
    const auto& al = p.r[ai];
    TORCH_CHECK(al.workspaceSize <= (size_t)ws.numel(), "lt: workspace");
    TORCH_CHECK(cublasLtMatmul(ltk::g_h, p.op, &one, w.data_ptr(), p.a, x.data_ptr(), p.b, &zero, y.data_ptr(), p.c,
                               y.data_ptr(), p.c, &al.algo, ws.data_ptr(), al.workspaceSize,
                               at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS, "lt: matmul");
}
"""


def get_ext():
    global _EXT
    if _EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="sk_lt_dev",
            cpp_sources="void lt_plan(int64_t, int64_t, int64_t, int64_t, torch::Tensor);\n"
                        "void lt_run(int64_t, int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor);",
            cuda_sources=_CUDA_SRC, functions=["lt_plan", "lt_run"], extra_ldflags=["-lcublasLt"],
            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=os.environ.get("WS_VERBOSE", "0") == "1")
    return _EXT


def tune(ext, ws, w, M, default_gemm, min_gain=1.03, rounds=4, reps=4):
    return None


def gemm(ext, ws, choice, x, w):
    y = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    ext.lt_run(choice[0], choice[1], x, w, y, ws)
    return y
''', 'sk_lt_inline', 'exec'), _lt_ns)
sk_lt = _types.SimpleNamespace(**_lt_ns)

_pg_ns = {}
exec(compile(r'''# okc: prefill-gemm (wave-12) module for muse_prefill_layer; BF16-activation conversion by the prefill owner (sk_mk_pgbf16b.py, base pg_kernel11.py)
"""Warp-specialized persistent W4A16 grouped GEMM for the first-turn MoE (gg1 gate/up + SiLU, gg2 down + scatter),
plus its token gather. Chain: live_tiles -> gather -> gg1 -> gg2 (grouped_moe), then the post-expert norm.

v4t (pg_kernel4t.py) = v3 (pg_kernel.py md5 dcce12b6) with gg1's SiLU as (g u 2^-7)(1 + tanh(g / 2)): one MUFU
per output instead of ex2 + rcp (inter rel L2 3.1e-5 vs v3); weight images / packer / gg2 unchanged (bit-identical).
v7 (pg_kernel7.py) = v4t with ~21 fewer instructions per k-tile per consumer thread in the weight decode (the
steady state is power-capped and the decode's per-instruction energy shows in the clock: moving 21 of its shifts to
IMAD cost the 256-token items 7-10%), outputs bit-identical to v4t:
  * pack_wsf places each 32-bit word's 8 e2m1 codes (still 4 bits each, same values) so that the four fp16x2
    A-fragment registers take 11 ALU ops instead of 15 (dq8r; one in place, one shift, two with two shifts);
  * the e4m3 scales of a thread's two rows (r, r + 8) sit next to each other per k16 step: one 8-byte load and
    no byte permutes (4 PRMT + 1 LDS fewer);
  * each wgmma's smem descriptor = the k-tile's base descriptor + a compile-time offset (6 uniform ops per wgmma
    before).
The W|sf images are NOT interchangeable with v3 / v4t / wg12's: both W13 and W2 must be packed by this module's
pack_wsf.
v10 probe (pg_kernel10.py) = v7 + pg_n4 (pg_kernel9.py's 64-token kernel on four consumer warpgroups, 256-row
items) on the v7 decode: gg1n4 / gg2n4 take every live block as a 64-token block.
v11 (pg_kernel11.py) = v10 with the split decided on the device: for calls of <= set_split_max_t tokens (default
4096) gg1 / gg2 launch the main kernel on the live blocks before the first 64-wide one (the list is stored widest
class first; each CTA's thread 0 binary-searches it) and pg_n4 on the rest. cfg 12350 = that rule, 350 =
never split (the default: the split MEASURED SLOWER, gg1 + gg2 A 0.918x, B 0.896x, C 0.968x, D 0.994x;
pg_t1_test.py), 11350 = always split.

Same math as the shipped wg gg1n / wg12 gg2n (v16f4+): packed NVFP4 weights decoded in registers (dq8 e2m1 -> fp16
x 2^-14, hw e4m3 scale cvt, one HMUL2) as the wgmma A operand, BF16->FP16 token rows as the smem B operand, wgmma
m64nNk16 (N = 256 / 128 / 64 by the block's valid-token prefix, fp32 accumulators, same k order), identical epilogue
arithmetic -> valid outputs bit-identical to the shipped kernels. What changes is the organisation:

  * 384 threads: warpgroup 0 = TMA producer (one thread issues each stage's bulk copies, setmaxnreg.dec PREGS),
    warpgroups 1-2 = consumers (setmaxnreg.inc CREGS). setmaxnreg moves registers inside the CTA's LAUNCH allocation
    (384 x 168 under __launch_bounds__(384, 1)): 128 * PREGS + 256 * CREGS <= 64512 (static_assert). After the role
    split nothing uses barrier 0: the producer warps exit, consumers only use named barriers with explicit counts.
  * Persistent: grid = #SMs, items (live block, 128-row w-tile) static round-robin; pg_tiles lists the live blocks
    (local expert, inside n_padded) widest width class first, so every CTA ends on cheap narrow items. The producer
    runs ahead across items and publishes each item's metadata (block, width, expert global scale; gg2 also its 256
    route ids by TMA) with the item's first stage, so consumers never wait on a global load.
  * Token images use the 128B-swizzled K-major layout (one 128 B row per token per k-tile, 16 B chunk c of row t
    at c ^ (t & 7)) and gg1's output (gg2's input) two 64B-swizzled half-tiles per k-tile (32 features = 64 B per
    token, chunk c at c ^ ((t >> 1) & 3)), one per gg1 warpgroup: any n-token prefix is one contiguous TMA copy per
    image / half, the gather writes its layout directly (coalesced, no transpose), and each gg1 warpgroup stores its
    half with its own barrier and bulk copy (a tile shared by both warpgroups cost +55..80 us per gg1: the two
    warpgroups could no longer overlap one's epilogue with the other's MMAs).
  * Consumer k-loop = wg12's structure (shared acc[128] + two A banks for every width specialization, compile-time
    bank selection, unconditional wait<1>, every consumer thread releases the previous stage). ptxas serializes the
    pipeline (C7512/C7513) for: per-width accumulator arrays, a peeled first k-tile with one releasing thread,
    4-bank wait<2> loops, and n192 together with 64 / 128 - check every build with pg_sass.py.

cfg 350 = shipped (widths 64/128/256, 5 stages); probe cfgs (no-decode / copy-only / no-epilogue / 256-only /
4 stages) only with PG_PROBES=1. Measured and closed: gg2 epilogue offloaded to the producer warps, streaming /
evict-first output stores (both neutral), dynamic item scheduling, multi-lane TMA issue (both slower). Weights:
pack_wsf (== wg12_kernel.pack_wg: merged W|sf 4608 B per (expert, w-tile, k-tile); gated W13, plain W2).
"""

import os
import torch

_EXT = None


def _wgmma_asm(n):
    """m64nNk16 f32 += f16(A regs, '+r') x f16(B desc) with a runtime scale-d predicate."""
    nacc = n // 2
    dlist = ",".join(f"%{i}" for i in range(nacc))
    alist = ",".join(f"%{nacc + i}" for i in range(4))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nacc))
    return (
        f"DINL void wgmma_n{n}(float* d, unsigned* a, unsigned long long db, int accum) {{\n"
        f"    asm volatile(\n"
        f"        \"{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nacc + 5}, 0;\\n\"\n"
        f"        \"wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16\\n\"\n"
        f"        \"{{{dlist}}},\"\n"
        f"        \"{{{alist}}}, %{nacc + 4}, p, 1, 1, 0;\\n}}\\n\"\n"
        f"        : {outs},\n"
        f"          \"+r\"(a[0]), \"+r\"(a[1]), \"+r\"(a[2]), \"+r\"(a[3])\n"
        f"        : \"l\"(db), \"r\"(accum));\n"
        f"}}\n")


_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace pgk {
#define DINL __device__ __forceinline__

DINL unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
// Plain shared::cluster arrive on peer CTA's mbarrier (.release.cluster serializes consumers: +6 us / 16 stages)
DINL void mbar_arrive_remote(unsigned cbar) {
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(cbar) : "memory");
}
DINL unsigned mapa_u32(unsigned a, unsigned r) {
    unsigned o;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r));
    return o;
}
DINL unsigned crank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
DINL void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
template <int MCAST = 0>
DINL void mbar_wait(unsigned bar, unsigned phase) {
    if constexpr (MCAST) {
        asm volatile(
            "{\n.reg .pred p;\nWAIT_%=:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
            "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
    } else {
        asm volatile(
            "{\n.reg .pred p;\nWAIT_%=:\n"
            "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
            "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
    }
}
DINL void bulk_g2s(unsigned sdst, const void* gsrc, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sdst), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void bulk_g2s_mcast(unsigned sdst, const void* gsrc, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                 :: "r"(sdst), "l"(gsrc), "r"(bytes), "r"(bar), "h"((unsigned short)3u) : "memory");
}
DINL void bulk_s2g(void* gdst, unsigned ssrc, unsigned bytes) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                 :: "l"(gdst), "r"(ssrc), "r"(bytes) : "memory");
}
DINL void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DINL void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DINL void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DINL void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int N> DINL void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DINL void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }

DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_bank(unsigned* b) {
#pragma unroll
    for (int i = 0; i < 16; i++) fence_u(b[i]);
}
DINL void fence_acc(float* d, int n) {
#pragma unroll
    for (int i = 0; i < n; i++) asm volatile("" : "+f"(d[i]));
}

DINL __nv_bfloat162 u32b2(unsigned v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
DINL unsigned b2u32(__nv_bfloat162 v) { return *reinterpret_cast<unsigned*>(&v); }

// bf16 weight word (pack_wsf): codes c0..c7 (A-fragment order: c0 / c4 -> register 0 lo / hi, c1 / c5 -> 1, c2 / c6
// -> 2, c3 / c7 -> 3) with magnitude bits at m and sign bit at s:
//   c0 m 6-8   s 15 | c4 m 22-24 s 31 -> o0 = t & 0x81C081C0                                  (in place)
//   c1 m 0-2   s 9  | c5 m 16-18 s 25 -> o1 = (t << 6) & 0x81C081C0
//   c2 m 3-5   s 10 | c6 m 19-21 s 26 -> o2 = ((t << 3) & 0x01C001C0) | ((t << 5) & 0x80008000)
//   c3 m 11-13 s 14 | c7 m 27-29 s 30 -> o3 = ((t >> 5) & 0x01C001C0) | ((t << 1) & 0x80008000)
// = e2m1 x 2^-126 as bf16 (magnitude to bf16 bits 6-8, sign to 15; e = 0, m = 1 is the subnormal 2^-127): 11 ops.
template <int B3 = 0>
DINL void dq8r(unsigned t, __nv_bfloat162 d[4], unsigned mc = 0x1084u) {
    if constexpr (B3) {
        d[0] = u32b2(t & 0x81C081C0u);
        d[1] = u32b2(__funnelshift_l(t, t, 10) & 0x81C081C0u);
        d[2] = u32b2(__funnelshift_l(t, t, 13) & 0x81C081C0u);
        d[3] = u32b2(((t & 0x001B001Bu) * mc) & 0x81C081C0u);
    } else {
        d[0] = u32b2(t & 0x81C081C0u);
        d[1] = u32b2((t << 6) & 0x81C081C0u);
        d[2] = u32b2(((t << 3) & 0x01C001C0u) | ((t << 5) & 0x80008000u));
        d[3] = u32b2(((t >> 5) & 0x01C001C0u) | ((t << 1) & 0x80008000u));
    }
}

DINL void stsm_x4_trans(unsigned addr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

@@WGMMA@@

// ------------------------------------------------------------------ geometry
constexpr int XNT = 256;                 // tokens per tile (wgmma n)
constexpr int BK  = 64;                  // k per stage
constexpr int NKT = 64;                  // k-tiles (K = 4096 for both GEMMs)
constexpr int XB  = XNT * BK * 2;        // 32768: one k-tile token image [256 t][128 B], 128B-swizzled K-major
constexpr int WSB = 5120;                // merged W(4096) + bf16 scale pairs (1024) per (wt, kt)
constexpr int SB  = 37888;               // stage stride: X 32768 + W|sf 5120 (a whole number of 1024 B atoms)
constexpr int PREGS = 40, CREGS = 232;   // setmaxnreg targets
static_assert(128 * PREGS + 256 * CREGS <= 384 * 168, "setmaxnreg budget exceeds the launch allocation");
constexpr int EPI1 = XB / 2;             // gg1 epilogue per WG: its half of the inter tile [256 t][64 B] (SW64)
constexpr int EPI2_PITCH = 144;          // gg2 epilogue row pitch (64 bf16 + 16 B pad: conflict-free stmatrix)
constexpr int EPI2 = 64 * EPI2_PITCH;    // gg2 epilogue buffer per consumer WG: 64 tokens per pass
constexpr int BAR_BYTES = 256;              // full/empty[NST] mbarriers + 2 item-metadata slots
constexpr int RIDB = 2 * XNT * 4;           // gg2: route ids of the 2 most recent items (TMA'd with the item)
template <int GATED, int MODE> constexpr int smem_bytes(int nst) {
    return nst * SB + BAR_BYTES + (MODE == 4 ? 0 : 2 * (GATED ? EPI1 : EPI2)) + (GATED ? 0 : RIDB);
}

// ------------------------------------------------------------------ live tile list
// live[0] = number of live blocks (local expert, inside n_padded); live[1 + i] = pid_m | (wcode << 20).
// wcode = n/64 - 1 for the block's wgmma width n = the smallest allowed width (wmask bit0: 64, bit1: 128,
// bit2: 192; 256 always) covering its valid-token prefix (moe_align pads each expert's range at its end).
// Order: widest class first, pid_m ascending inside a class (round-robin CTAs then end on cheap narrow items).
__global__ void __launch_bounds__(1024) pg_tiles(const int* __restrict__ block_experts,
                                                 const int* __restrict__ n_padded,
                                                 const int* __restrict__ sorted_ids, int numel,
                                                 int num_pid_m, int bm, int wmask, int* __restrict__ live) {
    __shared__ int wsum[32];
    __shared__ int total_s;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int npm = min(num_pid_m, *n_padded / bm);
    if (tid == 0) total_s = 0;
    __syncthreads();
    for (int cls = 3; cls >= 0; cls--) {
        for (int base = 0; base < npm; base += 1024) {
            const int pm = base + tid;
            const bool live_blk = pm < npm && (unsigned)block_experts[pm] < 32u;
            int code = 3;
            if (live_blk && bm == 256) {
                const int* sid = sorted_ids + (size_t)pm * 256;
                if ((wmask & 4) && sid[192] >= numel) code = 2;
                if ((wmask & 2) && sid[128] >= numel) code = 1;
                if ((wmask & 1) && sid[64] >= numel) code = 0;
            }
            const bool ok = live_blk && code == cls;
            const unsigned bal = __ballot_sync(0xFFFFFFFFu, ok);
            if (lane == 0) wsum[w] = __popc(bal);
            __syncthreads();
            int off = total_s;
            for (int j = 0; j < w; j++) off += wsum[j];
            if (ok) live[1 + off + __popc(bal & ((1u << lane) - 1u))] = pm | (code << 20);
            __syncthreads();
            if (tid == 0) { int t = 0; for (int j = 0; j < 32; j++) t += wsum[j]; total_s += t; }
            __syncthreads();
        }
    }
    if (tid == 0) live[0] = total_s;
}

// effective wgmma width of a block: the smallest COMPILED width (WSET bit0 64, bit1 128, bit2 192; 256 always)
// covering the width code from pg_tiles. Producer and consumers must agree (the producer stages nv columns).
template <int WSET> DINL int eff_nv(int wcode) {
    if ((WSET & 1) && wcode == 0) return 64;
    if ((WSET & 2) && wcode <= 1) return 128;
    if ((WSET & 4) && wcode <= 2) return 192;
    return 256;
}

// item of CTA b in round j: round-robin, or snake (odd rounds reversed) over the widest-first item list, which
// balances CTAs that get few items of uneven cost (turn 1 / turn 4: +4% at turn 1) without changing the concurrent
// item window; with ~50 mostly wide items per CTA (first turn) round-robin is as good or better (gg1 0.97-1.00x).
template <int MCAST = 0>
DINL int sched_item(int j, int b, int G, int snake) {
    if constexpr (MCAST) {
        const int p = b >> 1, cr = b & 1, H = G >> 1;
        const int pe = (snake && (j & 1)) ? (H - 1 - p) : p;
        return j * G + (pe << 1) + cr;
    } else {
        return j * G + ((snake && (j & 1)) ? G - 1 - b : b);
    }
}

template <int NV> DINL void wgmma_nv(float* d, unsigned* a, unsigned long long db, int accum) {
    if constexpr (NV == 256) wgmma_n256(d, a, db, accum);
    else if constexpr (NV == 192) wgmma_n192(d, a, db, accum);
    else if constexpr (NV == 128) wgmma_n128(d, a, db, accum);
    else wgmma_n64(d, a, db, accum);
}

// ------------------------------------------------------------------ consumer pieces (force-inlined)
// Consumer cursor + per-thread constants. Passed by reference into force-inlined templates (the wg_kernel iter_body
// pattern): a generic lambda per width let nvcc out-line the k-step, which put the accumulators on the stack
// (912 B frame, C7512 serialization).
struct Ctx {
    char* smem;
    unsigned sbase, mb, epi, mc;
    unsigned long long dhi;
    int ctid, wtid, lw, lane, r0l, r1l, cw, sfo;
    int bar, hf, woff;          // named barrier, row half of the 128-row w-tile (output offsets), W|sf slot offset
    int sl, cph, rsl;
};

template <int NST, int MCAST = 0>
DINL void release_slot(Ctx& c) {
    if constexpr (MCAST) {
        __syncwarp();
        if (c.lane == 0) {
            const unsigned lb = c.mb + NST * 8 + c.rsl * 8;
            mbar_arrive(lb);
            mbar_arrive_remote(mapa_u32(lb, crank() ^ 1u));
        }
    } else {
        mbar_arrive(c.mb + NST * 8 + c.rsl * 8);
    }
}

// LAG = wgmma groups kept in flight (wait<LAG>; 1 - a 4-bank LAG 2 loop serializes); stage kt-LAG is released
// after the wait, the item's last LAG stages after its final wait<0> (release_rest).
// PAIR = 1 (64-token items): k-tiles 2s and 2s+1 share ring slot s (X at SUB * 8 KB, W|sf at 16 KB + SUB * 4608):
// the k-tile with SUB 0 waits for the slot and releases slot s-1 (its last group retired by this wait<1>), SUB 1
// advances. Twice the k-tiles in flight for the same ring: 64-token items are bound by ring depth / TMA latency.
template <int GATED, int NV, int NST, int MODE, int LAG, int PAIR = 0, int SUB = 0, int N4 = 0, int B3 = 0, int MCAST = 0>
DINL void kstep(Ctx& c, int kt, float* acc, unsigned (&ab)[16]) {
    constexpr unsigned XOFF = PAIR ? SUB * 8192 : 0;
    constexpr unsigned WOFF = PAIR ? 16384 + SUB * WSB : XB;
    if (!PAIR || SUB == 0) mbar_wait<MCAST>(c.mb + c.sl * 8, c.cph);
    if (MODE == 0) {
        const char* stp = c.smem + c.sl * SB + (N4 ? c.woff : 0);
        const uint4 w = *reinterpret_cast<const uint4*>(stp + WOFF + c.ctid * 16);
        const uint4 sfp = *reinterpret_cast<const uint4*>(stp + WOFF + 4096 + c.sfo);   // bf16 (r0, r1) x 4
        const unsigned* sfq = reinterpret_cast<const unsigned*>(&sfp);
        const unsigned* wq = reinterpret_cast<const unsigned*>(&w);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            __nv_bfloat162 d[4];
            dq8r<B3>(wq[q], d, c.mc);
            const __nv_bfloat162 sf2 = u32b2(sfq[q]);
            __nv_bfloat162 s0, s1;
            if constexpr (B3) {
                s0 = __low2bfloat162(sf2);
                s1 = __high2bfloat162(sf2);
            } else {
                s0 = __bfloat162bfloat162(__low2bfloat16(sf2));
                s1 = __bfloat162bfloat162(__high2bfloat16(sf2));
            }
            ab[4 * q + 0] = b2u32(__hmul2(d[0], s0));
            ab[4 * q + 1] = b2u32(__hmul2(d[1], s1));
            ab[4 * q + 2] = b2u32(__hmul2(d[2], s0));
            ab[4 * q + 3] = b2u32(__hmul2(d[3], s1));
        }
    }
    if (MODE != 3) {
        const unsigned xaddr = c.sbase + c.sl * SB + XOFF;
        constexpr unsigned HS = PAIR ? 4096 : XB / 2;     // gg2: stride of the two SW64 half-tiles in the slot
        // the descriptor's start-address field is (addr >> 4) < 2^14 for every smem address (16 B aligned), below
        // the LBO bits of dhi's low word: base + compile-time k16 offset needs no mask and no carry handling
        const unsigned dlo0 = (unsigned)c.dhi + (xaddr >> 4);
        const unsigned dhi1 = (unsigned)(c.dhi >> 32);
        wgmma_fence();
#pragma unroll
        for (int q = 0; q < 4; q++) {
            // gg1: k16 step q = +32 B inside the 128 B SW128 token row; gg2: steps 0-1 / 2-3 live in the two
            // 64 B SW64 half-tiles (features 0-31 / 32-63 of the k-tile, one per gg1 warpgroup)
            const unsigned qo = GATED ? q * 2 : ((q >> 1) * HS + (q & 1) * 32) >> 4;
            const unsigned long long db = ((unsigned long long)dhi1 << 32) | (unsigned long long)(dlo0 + qo);
            wgmma_nv<NV>(acc, ab + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
        }
        wgmma_commit();
        wgmma_wait<LAG>();
    } else {
        fence_bank(ab);
    }
    if (PAIR ? (SUB == 0 && kt >= 2) : (kt >= LAG)) {
        release_slot<NST, MCAST>(c);
        if (++c.rsl == NST) c.rsl = 0;
    }
    if (!PAIR || SUB == 1) {
        if (++c.sl == NST) { c.sl = 0; c.cph ^= 1; }
    }
}

template <int NST, int MCAST = 0>
DINL void release_rest(Ctx& c, int n) {
    for (int i = 0; i < n; i++) {
        release_slot<NST, MCAST>(c);
        if (++c.rsl == NST) c.rsl = 0;
    }
}

// One item (block pm x w-tile wt) of width NV: mainloop + this warpgroup's epilogue. Same consumer structure as
// wg12 (ptxas keeps the two A banks in distinct registers): item-scoped banks/accumulators, compile-time bank
// selection, unconditional wait<1>, every consumer thread releases the stage of k-tile kt-1 (and the item's
// last stage after its final wait<0>).
// acc / bA / bB are ONE set shared by all width specializations (each width uses a prefix of acc): with
// per-width arrays ptxas kept every width's accumulators apart and ran out of the 232 registers (C7512, spills).
// gsv = the expert's global scale (gg1), rids = the item's 256 route ids in smem (gg2): both staged by the
// producer with the item's first stage, so no consumer ever waits on a global load.
template <int GATED, int NST, int MODE, int NV, int PAIR64, int ACC = 128, int N4 = 0, int B3 = 0, int MCAST = 0>
DINL void item_body(Ctx& c, float (&acc)[ACC], unsigned (&bA)[16], unsigned (&bB)[16], int pm, int wt, float gsv,
                    const int* rids, void* __restrict__ out, int NWT, int numel) {
    constexpr int PR = (PAIR64 && NV == 64) ? 1 : 0;
    for (int kt = 0; kt < NKT; kt += 2) {
        kstep<GATED, NV, NST, MODE, 1, PR, 0, N4, B3, MCAST>(c, kt, acc, bA);
        kstep<GATED, NV, NST, MODE, 1, PR, 1, N4, B3, MCAST>(c, kt + 1, acc, bB);
    }
    wgmma_wait<0>();
    release_rest<NST, MCAST>(c, 1);
    fence_bank(bA); fence_bank(bB);
    fence_acc(acc, NV / 2);
    if (MODE == 4) {                                     // probe: no epilogue (acc kept live, never stored)
        if (numel == -12345) {
            float* o = reinterpret_cast<float*>(out) + (size_t)c.ctid * 128;
#pragma unroll
            for (int i = 0; i < NV / 2; i++) o[i] = acc[i];
        }
        return;
    }
    const int lw = c.lw, lane = c.lane, wtid = c.wtid, cw = c.hf, bar = c.bar;
    const unsigned epi = c.epi;
    if (GATED) {
        const float gsc = gsv * 256.0f;                  // 2^8 decode compensation x global scale
        const float hgs = 0.5f * gsc, gus = gsc * gsc * 0.5f;
        if (wtid == 0) bulk_wait_read0();                // previous item's bulk store finished reading epi
        named_bar_sync(bar, 128);
        // this warpgroup's 32 features = one 64 B row per token (SW64 half-tile, independent of the other WG):
        // stmatrix.trans matrix m of an x4 = i-block 4s+m (tokens 8i..8i+7); lane 8m+j -> token t = 8i+j gets this
        // warp's 8 features = chunk lw of the row, stored at chunk lw ^ ((t >> 1) & 3) (64B swizzle; t & 7 = lane & 7)
        const unsigned lanebase = epi + ((lane >> 3) * 8 + (lane & 7)) * 64 + ((lw ^ (((lane & 7) >> 1) & 3)) << 4);
#pragma unroll
        for (int s = 0; s < NV / 32; s++) {
            unsigned r[4];
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const int i = 4 * s + m;
                // silu(g) u 2^-6 = (g u 2^-7)(1 + tanh(g / 2)), g / u = acc * gsc
                float t0, t1;
                asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(acc[4 * i] * hgs));
                asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(acc[4 * i + 1] * hgs));
                const float p0 = acc[4 * i] * acc[4 * i + 2] * gus, p1 = acc[4 * i + 1] * acc[4 * i + 3] * gus;
                r[m] = b2u32(__floats2bfloat162_rn(fmaf(p0, t0, p0), fmaf(p1, t1, p1)));
            }
            stsm_x4_trans(lanebase + s * 32 * 64, r[0], r[1], r[2], r[3]);
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (wtid == 0) {                                 // the half-tile's first NV token rows are contiguous
            bulk_s2g(reinterpret_cast<char*>(out) + ((size_t)pm * NWT + wt) * XB + cw * (XB / 2), epi, NV * 64);
            bulk_commit();
        }
    } else {
        const float sc2 = 256.0f;                        // 2^8 decode comp (bf16 intermediate: no headroom)
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(out);
        const char* epp = c.smem + (epi - c.sbase);
#pragma unroll
        for (int p = 0; p < NV / 64; p++) {              // 64-token passes
            named_bar_sync(bar, 128);                 // previous pass's readers are done
#pragma unroll
            for (int s = 0; s < 4; s++) {                // 4 x4-groups = 16 matrices (8 i-blocks x 2 row halves)
                unsigned r[4];
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const int mm = 4 * s + m;            // matrix: i-block 8p + (mm >> 1), row half mm & 1
                    const int i = 8 * p + (mm >> 1), h = mm & 1;
                    __nv_bfloat162 v = __floats2bfloat162_rn(acc[4 * i + 2 * h] * sc2, acc[4 * i + 2 * h + 1] * sc2);
                    r[m] = *reinterpret_cast<unsigned*>(&v);
                }
                // lane 8m+j: row j of matrix (4s+m) -> token 8*il + j of the pass, feature cols lw*16 + 8h
                const int mm = 4 * s + (lane >> 3);
                const int il = mm >> 1, h = mm & 1;
                const unsigned a = epi + (8 * il + (lane & 7)) * EPI2_PITCH + (lw * 16 + 8 * h) * 2;
                stsm_x4_trans(a, r[0], r[1], r[2], r[3]);
            }
            named_bar_sync(bar, 128);
#pragma unroll
            for (int cc = 0; cc < 4; cc++) {
                const int idx = cc * 128 + wtid;
                const int row = idx >> 3, ch = idx & 7;
                const int rid = rids[64 * p + row];
                if (rid < numel)
                    *reinterpret_cast<uint4*>(yp + (size_t)rid * (NWT * 128) + wt * 128 + cw * 64 + ch * 8) =
                        *reinterpret_cast<const uint4*>(epp + row * EPI2_PITCH + ch * 16);
            }
        }
    }
}

// ------------------------------------------------------------------ token gather
// bf16 x rows -> fp16 k-tile token images in the 128B-swizzled K-major layout the GEMMs' B descriptors read:
// image (pm, kt) at xg + (pm*NKT + kt)*XB, token t's 64 k-values = row t (128 B), 16 B chunk c stored at chunk
// c ^ (t & 7). Live blocks only, tokens t < the block's wgmma width (padded routes zero-filled); everything else
// is never read. One thread per (token, chunk), KTB k-tiles each: coalesced 16 B loads and stores, no transpose.
template <int WSET, int KTB>
__global__ void __launch_bounds__(256) pg_gather(const __nv_bfloat16* __restrict__ x, char* __restrict__ xg,
                                                 const int* __restrict__ sorted_ids, const int* __restrict__ live,
                                                 int numel) {
    const int li = blockIdx.y;
    if (li >= live[0]) return;
    const int ent = live[1 + li];
    const int pm = ent & 0xFFFFF;
    const int nv = eff_nv<WSET>(ent >> 20);
    const int kt0 = blockIdx.x * KTB;
    const int cc = threadIdx.x & 7;
    for (int t = threadIdx.x >> 3; t < nv; t += 32) {
        const int rid = sorted_ids[pm * XNT + t];
        const bool ok = rid < numel;                    // topk == 8 (host-checked): token row = rid >> 3
        const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)(ok ? (rid >> 3) : 0) * (NKT * 64) + kt0 * 64 + cc * 8);
        char* dst = xg + ((size_t)pm * NKT + kt0) * XB + t * 128 + ((cc ^ (t & 7)) << 4);
        uint4 v[KTB];
#pragma unroll
        for (int k = 0; k < KTB; k++) v[k] = ok ? src[k * 8] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int k = 0; k < KTB; k++) *reinterpret_cast<uint4*>(dst + (size_t)k * XB) = v[k];   // bf16 images
    }
}

// number of live entries before the first 64-wide one (pg_tiles stores the classes widest first)
DINL int n_wide_entries(const int* __restrict__ live) {
    int lo = 0, hi = live[0];
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (((live[1 + mid] >> 20) & 0xF) == 0) hi = mid; else lo = mid + 1;
    }
    return lo;
}

// ------------------------------------------------------------------ the GEMM
// Static round-robin items (block, w-tile), w-tile fastest; pg_tiles orders the blocks widest-class first, so every
// CTA ends on its cheap narrow items (balanced tail, measured faster than a dynamic atomic scheduler).
// WSET: width specializations compiled in (bit0 64, bit1 128, bit2 192; 256 always); a block whose width is not
// compiled in runs the next wider one. Default 3 = v16f4's rule (64 / 128 / 256). n192 together with 64 and 128
// compiles to a serialized pipeline (32 HGMMA / 32 ARRIVE / 32 DEPBAR) - keep it off.
// PAIR64: 64-token items stage two k-tiles per ring slot (see kstep).
template <int GATED, int NST, int MODE, int WSET = 3, int PAIR64 = 1, int SPL = 0, int B3 = 0, int MCAST = 0>
__global__ void __launch_bounds__(384, 1) pg_gemm(
    const char* __restrict__ xg,         // token images [num_pid_m, NKT, 256 t, 128 B] fp16, 128B-swizzled
    const char* __restrict__ wsf,        // [E, NWT, NKT, 4608] merged W|sf
    const float* __restrict__ gs,        // [E] global scales (GATED)
    void* __restrict__ out,              // GATED: inter images (same layout as xg, NWT k-tiles); else y bf16 [numel, NWT*128]
    const int* __restrict__ sorted_ids,
    const int* __restrict__ block_experts,
    const int* __restrict__ live,
    int NWT, int numel, int snake, unsigned mc = 0x1084u)
{
    extern __shared__ __align__(1024) char smem[];
    const int tid = threadIdx.x;
    const unsigned sbase = smem_u32(smem);
    if (sbase & 1023) __trap();                         // the 128B swizzle atoms need 1024 B aligned stages
    const unsigned mb = sbase + NST * SB;               // full[NST] | empty[NST] | meta[2][4]
    int* meta = reinterpret_cast<int*>(smem + NST * SB + 2 * NST * 8);
    const unsigned ebase = mb + BAR_BYTES;              // 2 consumer epilogue buffers
    const unsigned rbase = ebase + (MODE == 4 ? 0 : 2 * (GATED ? EPI1 : EPI2));   // gg2 route-id slots
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);                     // full: producer expect_tx arrival + tx bytes
        mbar_init(mb + NST * 8 + tid * 8, MCAST ? 16 : 256);
    }
    if (SPL && tid == 0) meta[8] = n_wide_entries(live);   // SPL: the 64-wide blocks are pg_n4's
    if constexpr (MCAST) {
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        __syncthreads();
        cluster_sync_all();
    } else {
        __syncthreads();                                // the last CTA-wide barrier
    }
    const int n_items = (SPL ? meta[8] : live[0]) * NWT;
    const int wg = tid >> 7;

    if (wg == 0) {
        // ------------------------------------------------ producer warpgroup
        reg_dec<MCAST ? 48 : PREGS>();
        if (tid == 0) {
            // one thread issues every bulk copy (issuing a stage's copies from 9 lanes in one instruction was
            // measured slower: the TMA unit's per-request cost dominates, not the issuing thread)
            int sl = 0, rnd = 0;
            const unsigned cr = MCAST ? crank() : 0u;
            int item = sched_item<MCAST>(0, blockIdx.x, gridDim.x, snake);
            // item metadata is fetched one item ahead (live entry, expert, global scale): the loads overlap the
            // current item's 64 stages instead of stalling the ring at the item boundary
            int ent_n = item < n_items ? live[1 + item / NWT] : 0;
            int e_n = item < n_items ? block_experts[ent_n & 0xFFFFF] : 0;
            float g_n = (GATED && item < n_items) ? gs[e_n] : 0.f;
            for (int j = 0; item < n_items; j++) {
                const int wt = item % NWT;
                const int ent = ent_n, e = e_n;
                const float gsv = g_n;
                const int pm = ent & 0xFFFFF, wcode = ent >> 20;
                const int nv = eff_nv<WSET>(wcode);
                const int nxt = sched_item<MCAST>(j + 1, blockIdx.x, gridDim.x, snake);
                if (nxt < n_items) ent_n = live[1 + nxt / NWT];
                int* mt = meta + (j & 1) * 4;           // published before this item's first stage arrives
                mt[0] = pm; mt[1] = wt; mt[2] = wcode; mt[3] = __float_as_int(gsv);
                const char* xs = xg + (size_t)pm * NKT * XB;
                const char* ws = wsf + ((size_t)e * NWT + wt) * (size_t)NKT * WSB;
                const bool pr = PAIR64 && nv == 64;     // two k-tiles per slot (see kstep)
                const int nslot = pr ? NKT / 2 : NKT;
                for (int ks = 0; ks < nslot; ks++) {
                    if (rnd > 0) mbar_wait<MCAST>(mb + NST * 8 + sl * 8, (rnd - 1) & 1);
                    const unsigned st = sbase + sl * SB;
                    const bool rid_tma = !GATED && MODE != 4 && ks == 0;
                    const unsigned ridb = rid_tma ? XNT * 4 : 0;
                    if (rid_tma) {
                        if constexpr (MCAST)
                            bulk_g2s_mcast(rbase + (j & 1) * (XNT * 4) + cr * (XNT * 2),
                                           sorted_ids + (size_t)pm * XNT + cr * (XNT / 2), XNT * 2, mb + sl * 8);
                        else
                            bulk_g2s(rbase + (j & 1) * (XNT * 4), sorted_ids + (size_t)pm * XNT, XNT * 4, mb + sl * 8);
                    }
                    if (!pr) {
                        const int kt = ks;
                        mbar_expect_tx(mb + sl * 8, nv * 128 + WSB + ridb);
                        if constexpr (MCAST) {
                            const unsigned xh = (unsigned)nv * 64;
                            if (GATED) {
                                bulk_g2s_mcast(st + cr * xh, xs + (size_t)kt * XB + cr * xh, xh, mb + sl * 8);
                            } else {
                                bulk_g2s_mcast(st + cr * (XB / 2), xs + (size_t)kt * XB + cr * (XB / 2), xh, mb + sl * 8);
                            }
                        } else {
                            if (GATED) {
                                bulk_g2s(st, xs + (size_t)kt * XB, nv * 128, mb + sl * 8);
                            } else {
                                bulk_g2s(st, xs + (size_t)kt * XB, nv * 64, mb + sl * 8);
                                bulk_g2s(st + XB / 2, xs + (size_t)kt * XB + XB / 2, nv * 64, mb + sl * 8);
                            }
                        }
                        bulk_g2s(st + XB, ws + (size_t)kt * WSB, WSB, mb + sl * 8);
                    } else {
                        const int kt = 2 * ks;
                        mbar_expect_tx(mb + sl * 8, 2 * nv * 128 + 2 * WSB + ridb);
                        if constexpr (MCAST) {
                            const char* xk = xs + (size_t)(kt + (int)cr) * XB;
                            if (GATED) {
                                bulk_g2s_mcast(st + cr * 8192, xk, (unsigned)nv * 128, mb + sl * 8);
                            } else {
                                bulk_g2s_mcast(st + cr * 8192, xk, (unsigned)nv * 64, mb + sl * 8);
                                bulk_g2s_mcast(st + cr * 8192 + 4096, xk + XB / 2, (unsigned)nv * 64, mb + sl * 8);
                            }
                        } else {
#pragma unroll
                            for (int sub = 0; sub < 2; sub++) {
                                const char* xk = xs + (size_t)(kt + sub) * XB;
                                if (GATED) {
                                    bulk_g2s(st + sub * 8192, xk, nv * 128, mb + sl * 8);
                                } else {
                                    bulk_g2s(st + sub * 8192, xk, nv * 64, mb + sl * 8);
                                    bulk_g2s(st + sub * 8192 + 4096, xk + XB / 2, nv * 64, mb + sl * 8);
                                }
                            }
                        }
                        bulk_g2s(st + 16384, ws + (size_t)kt * WSB, 2 * WSB, mb + sl * 8);   // W|sf kt, kt+1
                    }
                    if (++sl == NST) { sl = 0; rnd++; }
                    if (ks == 8 && nxt < n_items) e_n = block_experts[ent_n & 0xFFFFF];
                    if (GATED && ks == 16 && nxt < n_items) g_n = gs[e_n];
                }
                item = nxt;
            }
        }
        if constexpr (MCAST) {
            __syncwarp();
            cluster_sync_all();
        }
        return;
    }

    // ---------------------------------------------------- consumer warpgroups
    reg_inc<MCAST ? 224 : CREGS>();
    Ctx c;
    c.smem = smem;
    c.sbase = sbase;
    c.mb = mb;
    c.mc = mc;
    c.cw = wg - 1;                          // consumer warpgroup 0/1 = weight rows 64*cw .. +63 of the tile
    c.bar = 1 + c.cw; c.hf = c.cw; c.woff = 0;
    c.ctid = tid - 128;                     // 0..255: index into the packed W stage
    c.wtid = tid & 127;
    c.lw = (tid >> 5) & 3;
    c.lane = tid & 31;
    c.r0l = c.cw * 64 + c.lw * 16 + (c.lane >> 2);
    c.r1l = c.r0l + 8;
    c.sfo = 16 * (c.cw * 32 + c.lw * 8 + (c.lane >> 2));   // this thread's (r0, r1) bf16 scale pairs, 16 B per k-tile
    // B descriptor, K-major, LBO unused (1): gg1 = SW128 token rows (SBO 1024 B per 8-row atom, mode 1);
    // gg2 = SW64 half-tiles (SBO 512 B, mode 2)
    c.dhi = GATED ? ((1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) | (1ull << 62))
                  : ((1ull << 16) | ((unsigned long long)(512 >> 4) << 32) | (2ull << 62));
    c.epi = ebase + c.cw * (GATED ? EPI1 : EPI2);
    c.sl = 0; c.cph = 0;                    // consume cursor
    c.rsl = 0;                              // release cursor = oldest consumed, unreleased stage
    const int wtid = c.wtid;
    const int* rid_s = reinterpret_cast<const int*>(smem + (rbase - sbase));

    for (int j = 0, item = sched_item<MCAST>(0, blockIdx.x, gridDim.x, snake); item < n_items;
         j++, item = sched_item<MCAST>(j, blockIdx.x, gridDim.x, snake)) {
        mbar_wait<MCAST>(c.mb + c.sl * 8, c.cph);  // the item's first stage (and its metadata) has landed
        const volatile int* mt = meta + (j & 1) * 4;
        const int pm = mt[0], wt = mt[1], wcode = mt[2];
        const float gsv = __int_as_float(mt[3]);
        const int* rids = rid_s + (j & 1) * XNT;
        float acc[128];
        unsigned bA[16], bB[16];
        if (MODE != 0) {
#pragma unroll
            for (int i = 0; i < 16; i++) { bA[i] = 0x3F803F80u; bB[i] = 0x3F803F80u; }
        }
        const int nv = eff_nv<WSET>(wcode);
        if ((WSET & 1) && nv == 64)
            item_body<GATED, NST, MODE, 64, PAIR64, 128, 0, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else if ((WSET & 2) && nv == 128)
            item_body<GATED, NST, MODE, 128, PAIR64, 128, 0, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else if ((WSET & 4) && nv == 192)
            item_body<GATED, NST, MODE, 192, PAIR64, 128, 0, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else
            item_body<GATED, NST, MODE, 256, PAIR64, 128, 0, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
    }
    if (GATED && wtid == 0) bulk_wait0();               // stores complete before the CTA retires its smem
    if constexpr (MCAST) {
        __syncwarp();
        cluster_sync_all();
    }
}

// ------------------------------------------------------------------ 64-token items, four consumer warpgroups (probe)
// Items (live block, 256-row w-tile pair wp) static round-robin, every live block taken as a 64-token block.
// Consumer warpgroup cw4 computes rows 64 (cw4 & 1) .. +63 of w-tile 2 wp + (cw4 >> 1): the same k-step and
// epilogues as pg_gemm with the row half, barrier id and W|sf slot offset from Ctx. PAIR slots: token k-tiles kt /
// kt + 1 at 0 / 8 KB, W|sf (kt, kt + 1) of w-tile 2 wp at 16 KB, of w-tile 2 wp + 1 at 16 KB + 2 * 4608.
constexpr int N4_PREGS = 24, N4_CREGS = 112;
static_assert(128 * N4_PREGS + 512 * N4_CREGS <= 640 * 96, "n4 setmaxnreg budget exceeds the launch allocation");
constexpr int N4_EPI1 = 64 * 64;                // gg1: 64 token rows x 64 B per consumer warpgroup
template <int GATED, int MODE> constexpr int n4_smem_bytes(int nst) {
    return nst * SB + BAR_BYTES + (MODE == 4 ? 0 : 4 * (GATED ? N4_EPI1 : EPI2)) + (GATED ? 0 : RIDB);
}
static_assert(16384 + 4 * WSB <= SB, "n4 slot");

template <int GATED, int NST, int MODE, int SPL = 0>
__global__ void __launch_bounds__(640, 1) pg_n4(
    const char* __restrict__ xg, const char* __restrict__ wsf, const float* __restrict__ gs,
    void* __restrict__ out, const int* __restrict__ sorted_ids, const int* __restrict__ block_experts,
    const int* __restrict__ live, int NWT, int numel, int snake)
{
    extern __shared__ __align__(1024) char smem[];
    const int tid = threadIdx.x;
    const unsigned sbase = smem_u32(smem);
    if (sbase & 1023) __trap();
    const unsigned mb = sbase + NST * SB;               // full[NST] | empty[NST] | meta[2][4]
    int* meta = reinterpret_cast<int*>(smem + NST * SB + 2 * NST * 8);
    const unsigned ebase = mb + BAR_BYTES;              // 4 consumer epilogue buffers
    const unsigned rbase = ebase + (MODE == 4 ? 0 : 4 * (GATED ? N4_EPI1 : EPI2));
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 512);         // empty: every consumer thread arrives
    }
    if (SPL && tid == 0) meta[8] = n_wide_entries(live);   // SPL: only the 64-wide blocks
    __syncthreads();
    const int NWP = NWT / 2;
    const int base = SPL ? meta[8] : 0;
    const int n_items = (live[0] - base) * NWP;
    const int wg = tid >> 7;

    if (wg == 0) {
        reg_dec<N4_PREGS>();
        if (tid == 0) {
            int sl = 0, rnd = 0;
            int item = sched_item(0, blockIdx.x, gridDim.x, snake);
            int ent_n = item < n_items ? live[1 + base + item / NWP] : 0;
            int e_n = item < n_items ? block_experts[ent_n & 0xFFFFF] : 0;
            float g_n = (GATED && item < n_items) ? gs[e_n] : 0.f;
            for (int j = 0; item < n_items; j++) {
                const int wp = item % NWP;
                const int ent = ent_n, e = e_n;
                const float gsv = g_n;
                const int pm = ent & 0xFFFFF;
                const int nxt = sched_item(j + 1, blockIdx.x, gridDim.x, snake);
                if (nxt < n_items) ent_n = live[1 + base + nxt / NWP];
                int* mt = meta + (j & 1) * 4;
                mt[0] = pm; mt[1] = wp; mt[2] = 0; mt[3] = __float_as_int(gsv);
                const char* xs = xg + (size_t)pm * NKT * XB;
                const char* ws0 = wsf + ((size_t)e * NWT + 2 * wp) * (size_t)NKT * WSB;
                const char* ws1 = ws0 + (size_t)NKT * WSB;
                for (int ks = 0; ks < NKT / 2; ks++) {
                    if (rnd > 0) mbar_wait(mb + NST * 8 + sl * 8, (rnd - 1) & 1);
                    const unsigned st = sbase + sl * SB;
                    const bool rid_tma = !GATED && MODE != 4 && ks == 0;
                    const unsigned ridb = rid_tma ? XNT * 4 : 0;
                    if (rid_tma)
                        bulk_g2s(rbase + (j & 1) * (XNT * 4), sorted_ids + (size_t)pm * XNT, XNT * 4, mb + sl * 8);
                    const int kt = 2 * ks;
                    mbar_expect_tx(mb + sl * 8, 2 * 8192 + 4 * WSB + ridb);
#pragma unroll
                    for (int sub = 0; sub < 2; sub++) {
                        const char* xk = xs + (size_t)(kt + sub) * XB;
                        if (GATED) {
                            bulk_g2s(st + sub * 8192, xk, 8192, mb + sl * 8);
                        } else {
                            bulk_g2s(st + sub * 8192, xk, 4096, mb + sl * 8);
                            bulk_g2s(st + sub * 8192 + 4096, xk + XB / 2, 4096, mb + sl * 8);
                        }
                    }
                    bulk_g2s(st + 16384, ws0 + (size_t)kt * WSB, 2 * WSB, mb + sl * 8);
                    bulk_g2s(st + 16384 + 2 * WSB, ws1 + (size_t)kt * WSB, 2 * WSB, mb + sl * 8);
                    if (++sl == NST) { sl = 0; rnd++; }
                    if (ks == 8 && nxt < n_items) e_n = block_experts[ent_n & 0xFFFFF];
                    if (GATED && ks == 16 && nxt < n_items) g_n = gs[e_n];
                }
                item = nxt;
            }
        }
        return;
    }

    reg_inc<N4_CREGS>();
    const int cw4 = wg - 1;
    Ctx c;
    c.smem = smem;
    c.sbase = sbase;
    c.mb = mb;
    c.mc = 0x1084u;
    c.cw = cw4 & 1;                         // row half of the w-tile (A fragments, scales)
    c.bar = 1 + cw4; c.hf = cw4 & 1; c.woff = (cw4 >> 1) * 2 * WSB;
    c.ctid = c.cw * 128 + (tid & 127);
    c.wtid = tid & 127;
    c.lw = (tid >> 5) & 3;
    c.lane = tid & 31;
    c.r0l = c.cw * 64 + c.lw * 16 + (c.lane >> 2);
    c.r1l = c.r0l + 8;
    c.sfo = 16 * (c.cw * 32 + c.lw * 8 + (c.lane >> 2));
    c.dhi = GATED ? ((1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) | (1ull << 62))
                  : ((1ull << 16) | ((unsigned long long)(512 >> 4) << 32) | (2ull << 62));
    c.epi = ebase + cw4 * (GATED ? N4_EPI1 : EPI2);
    c.sl = 0; c.cph = 0;
    c.rsl = 0;
    const int wtid = c.wtid;
    const int* rid_s = reinterpret_cast<const int*>(smem + (rbase - sbase));
    for (int j = 0, item = sched_item(0, blockIdx.x, gridDim.x, snake); item < n_items;
         j++, item = sched_item(j, blockIdx.x, gridDim.x, snake)) {
        mbar_wait(c.mb + c.sl * 8, c.cph);
        const volatile int* mt = meta + (j & 1) * 4;
        const int pm = mt[0], wt = 2 * mt[1] + (cw4 >> 1);
        const float gsv = __int_as_float(mt[3]);
        const int* rids = rid_s + (j & 1) * XNT;
        float acc[32];
        unsigned bA[16], bB[16];
        if (MODE != 0) {
#pragma unroll
            for (int i = 0; i < 16; i++) { bA[i] = 0x3F803F80u; bB[i] = 0x3F803F80u; }
        }
        item_body<GATED, NST, MODE, 64, 1, 32, 1>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
    }
    if (GATED && wtid == 0) bulk_wait0();
}

}  // namespace pgk

namespace pgkw {

DINL unsigned smem_u32(const void* p) { return (unsigned)__cvta_generic_to_shared(p); }

DINL void mbar_init(unsigned bar, unsigned count) {
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count));
}
DINL void mbar_arrive(unsigned bar) {
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory");
}
DINL void mbar_expect_tx(unsigned bar, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
// Plain shared::cluster arrive on peer CTA's mbarrier (.release.cluster serializes consumers: +6 us / 16 stages)
DINL void mbar_arrive_remote(unsigned cbar) {
    asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" :: "r"(cbar) : "memory");
}
DINL unsigned mapa_u32(unsigned a, unsigned r) {
    unsigned o;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(o) : "r"(a), "r"(r));
    return o;
}
DINL unsigned crank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
    return r;
}
DINL void cluster_sync_all() {
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
template <int MCAST = 0>
DINL void mbar_wait(unsigned bar, unsigned phase) {
    if constexpr (MCAST) {
        asm volatile(
            "{\n.reg .pred p;\nWAIT_%=:\n"
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
            "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
    } else {
        asm volatile(
            "{\n.reg .pred p;\nWAIT_%=:\n"
            "mbarrier.try_wait.parity.shared.b64 p, [%0], %1;\n"
            "@!p bra WAIT_%=;\n}\n" :: "r"(bar), "r"(phase) : "memory");
    }
}
DINL void bulk_g2s(unsigned sdst, const void* gsrc, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(sdst), "l"(gsrc), "r"(bytes), "r"(bar) : "memory");
}
DINL void bulk_g2s_mcast(unsigned sdst, const void* gsrc, unsigned bytes, unsigned bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;"
                 :: "r"(sdst), "l"(gsrc), "r"(bytes), "r"(bar), "h"((unsigned short)3u) : "memory");
}
DINL void bulk_s2g(void* gdst, unsigned ssrc, unsigned bytes) {
    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                 :: "l"(gdst), "r"(ssrc), "r"(bytes) : "memory");
}
DINL void bulk_commit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
DINL void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory"); }
DINL void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;" ::: "memory"); }
DINL void fence_proxy_async() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DINL void named_bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
template <int N> DINL void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(N)); }
template <int N> DINL void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(N)); }

DINL void wgmma_fence()  { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DINL void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DINL void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N)); }

DINL void fence_u(unsigned& x) { asm volatile("" : "+r"(x)); }
DINL void fence_bank(unsigned* b) {
#pragma unroll
    for (int i = 0; i < 16; i++) fence_u(b[i]);
}
DINL void fence_acc(float* d, int n) {
#pragma unroll
    for (int i = 0; i < n; i++) asm volatile("" : "+f"(d[i]));
}

DINL __nv_bfloat162 u32b2(unsigned v) { return *reinterpret_cast<__nv_bfloat162*>(&v); }
DINL unsigned b2u32(__nv_bfloat162 v) { return *reinterpret_cast<unsigned*>(&v); }

// bf16 weight word (pack_wsf): codes c0..c7 (A-fragment order: c0 / c4 -> register 0 lo / hi, c1 / c5 -> 1, c2 / c6
// -> 2, c3 / c7 -> 3) with magnitude bits at m and sign bit at s:
//   c0 m 6-8   s 15 | c4 m 22-24 s 31 -> o0 = t & 0x81C081C0                                  (in place)
//   c1 m 0-2   s 9  | c5 m 16-18 s 25 -> o1 = (t << 6) & 0x81C081C0
//   c2 m 3-5   s 10 | c6 m 19-21 s 26 -> o2 = ((t << 3) & 0x01C001C0) | ((t << 5) & 0x80008000)
//   c3 m 11-13 s 14 | c7 m 27-29 s 30 -> o3 = ((t >> 5) & 0x01C001C0) | ((t << 1) & 0x80008000)
// = e2m1 x 2^-126 as bf16 (magnitude to bf16 bits 6-8, sign to 15; e = 0, m = 1 is the subnormal 2^-127): 11 ops.
template <int B3 = 0>
DINL void dq8r(unsigned t, __nv_bfloat162 d[4], unsigned mc = 0x1084u) {
    if constexpr (B3) {
        d[0] = u32b2(t & 0x81C081C0u);
        d[1] = u32b2(__funnelshift_l(t, t, 10) & 0x81C081C0u);
        d[2] = u32b2(__funnelshift_l(t, t, 13) & 0x81C081C0u);
        d[3] = u32b2(((t & 0x001B001Bu) * mc) & 0x81C081C0u);
    } else {
        d[0] = u32b2(t & 0x81C081C0u);
        d[1] = u32b2((t << 6) & 0x81C081C0u);
        d[2] = u32b2(((t << 3) & 0x01C001C0u) | ((t << 5) & 0x80008000u));
        d[3] = u32b2(((t >> 5) & 0x01C001C0u) | ((t << 1) & 0x80008000u));
    }
}

DINL void stsm_x4_trans(unsigned addr, unsigned r0, unsigned r1, unsigned r2, unsigned r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                 :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

DINL void wgmma_n256(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %133, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},"
        "{%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(db), "r"(accum));
}
DINL void wgmma_n192(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %101, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95},"
        "{%96,%97,%98,%99}, %100, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(db), "r"(accum));
}
DINL void wgmma_n128(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %69, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        "{%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(db), "r"(accum));
}
DINL void wgmma_n64(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(db), "r"(accum));
}
DINL void wgmma_n32(float* d, unsigned* a, unsigned long long db, int accum) {
    asm volatile(
        "{\n.reg .pred p;\nsetp.ne.b32 p, %21, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
        "{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(db), "r"(accum));
}
DINL void wgmma_g256(float* d, unsigned* a, unsigned long long db, int accum, int guard) {
    asm volatile(
        "{\n.reg .pred p, g;\nsetp.ne.b32 p, %133, 0;\nsetp.ne.b32 g, %134, 0;\n"
        "@g wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,%127},"
        "{%128,%129,%130,%131}, %132, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(db), "r"(accum), "r"(guard));
}
DINL void wgmma_g128(float* d, unsigned* a, unsigned long long db, int accum, int guard) {
    asm volatile(
        "{\n.reg .pred p, g;\nsetp.ne.b32 p, %69, 0;\nsetp.ne.b32 g, %70, 0;\n"
        "@g wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63},"
        "{%64,%65,%66,%67}, %68, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(db), "r"(accum), "r"(guard));
}
DINL void wgmma_g64(float* d, unsigned* a, unsigned long long db, int accum, int guard) {
    asm volatile(
        "{\n.reg .pred p, g;\nsetp.ne.b32 p, %37, 0;\nsetp.ne.b32 g, %38, 0;\n"
        "@g wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31},"
        "{%32,%33,%34,%35}, %36, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(db), "r"(accum), "r"(guard));
}
DINL void wgmma_g32(float* d, unsigned* a, unsigned long long db, int accum, int guard) {
    asm volatile(
        "{\n.reg .pred p, g;\nsetp.ne.b32 p, %21, 0;\nsetp.ne.b32 g, %22, 0;\n"
        "@g wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16\n"
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15},"
        "{%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(db), "r"(accum), "r"(guard));
}


// ------------------------------------------------------------------ geometry
constexpr int XNT = 256;                 // tokens per tile (wgmma n)
constexpr int BK  = 64;                  // k per stage
constexpr int NKT = 64;                  // k-tiles (K = 4096 for both GEMMs)
constexpr int XB  = XNT * BK * 2;        // 32768: one k-tile token image [256 t][128 B], 128B-swizzled K-major
constexpr int WSB = 5120;                // merged W(4096) + bf16 scale pairs (1024) per (wt, kt)
constexpr int SB  = 37888;               // stage stride: X 32768 + W|sf 5120 (a whole number of 1024 B atoms)
constexpr int PREGS = 40, CREGS = 232;   // setmaxnreg targets
static_assert(128 * PREGS + 256 * CREGS <= 384 * 168, "setmaxnreg budget exceeds the launch allocation");
constexpr int EPI1 = XB / 2;             // gg1 epilogue per WG: its half of the inter tile [256 t][64 B] (SW64)
constexpr int EPI2_PITCH = 144;          // gg2 epilogue row pitch (64 bf16 + 16 B pad: conflict-free stmatrix)
constexpr int EPI2 = 64 * EPI2_PITCH;    // gg2 epilogue buffer per consumer WG: 64 tokens per pass
constexpr int BAR_BYTES = 256;              // full/empty[NST] mbarriers + 2 item-metadata slots
constexpr int RIDB = 2 * XNT * 4;           // gg2: route ids of the 2 most recent items (TMA'd with the item)
template <int GATED, int MODE> constexpr int smem_bytes(int nst) {
    return nst * SB + BAR_BYTES + (MODE == 4 ? 0 : 2 * (GATED ? EPI1 : EPI2)) + (GATED ? 0 : RIDB);
}

// ------------------------------------------------------------------ live tile list
// live[0] = number of live blocks (local expert, inside n_padded); live[1 + i] = pid_m | (wcode << 20).
// wcode = n/64 - 1 for the block's wgmma width n = the smallest allowed width (wmask bit0: 64, bit1: 128,
// bit2: 192; 256 always) covering its valid-token prefix (moe_align pads each expert's range at its end).
// Order: widest class first, pid_m ascending inside a class (round-robin CTAs then end on cheap narrow items).
__global__ void __launch_bounds__(1024) pg_tiles(const int* __restrict__ block_experts,
                                                 const int* __restrict__ n_padded,
                                                 const int* __restrict__ sorted_ids, int numel,
                                                 int num_pid_m, int bm, int wmask, int* __restrict__ live) {
    __shared__ int wsum[32];
    __shared__ int total_s;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int npm = min(num_pid_m, *n_padded / bm);
    if (tid == 0) total_s = 0;
    __syncthreads();
    for (int cls = 3; cls >= 0; cls--) {
        for (int base = 0; base < npm; base += 1024) {
            const int pm = base + tid;
            const bool live_blk = pm < npm && (unsigned)block_experts[pm] < 32u;
            int code = 3;
            if (live_blk && bm == 256) {
                const int* sid = sorted_ids + (size_t)pm * 256;
                if ((wmask & 4) && sid[192] >= numel) code = 2;
                if ((wmask & 2) && sid[128] >= numel) code = 1;
                if ((wmask & 1) && sid[64] >= numel) code = 0;
            }
            const bool ok = live_blk && code == cls;
            const unsigned bal = __ballot_sync(0xFFFFFFFFu, ok);
            if (lane == 0) wsum[w] = __popc(bal);
            __syncthreads();
            int off = total_s;
            for (int j = 0; j < w; j++) off += wsum[j];
            if (ok) live[1 + off + __popc(bal & ((1u << lane) - 1u))] = pm | (code << 20);
            __syncthreads();
            if (tid == 0) { int t = 0; for (int j = 0; j < 32; j++) t += wsum[j]; total_s += t; }
            __syncthreads();
        }
    }
    if (tid == 0) live[0] = total_s;
}

// effective wgmma width of a block: the smallest COMPILED width (WSET bit0 64, bit1 128, bit2 192; 256 always)
// covering the width code from pg_tiles. Producer and consumers must agree (the producer stages nv columns).
// Q family: one unguarded path per width, every path a union of the same accumulator blocks (n128 at 0 + fixed
// pieces above 64): Q1 = {n128@0, n64@64, n64@96} widths 64/128/192/256 | Q2 = {n128@0, n32@64, n32@80, n64@96}
// widths 32 (n32@64, epilogue at acc[64..79]) / 64 / 128 / 160 / 192 / 256
constexpr bool pgs_t(int w) { return w == 134217731; }
constexpr bool pgs_q(int w) { return w == 33554435 || w == 67108867; }
constexpr bool pgs_gf(int w) { return w == 511 || w == 524291 || w == 65539 || w == 131075 || w == 262147 || w == 1048579 || w == 2097155 || w == 4194307 || w == 8388611 || w == 16777219 || pgs_q(w) || pgs_t(w); }
template <int WSET> DINL int eff_nv(int wcode) {
    if (pgs_t(WSET) && (wcode & 0xF) == 8) return 16;     // pgs P2T: tiny blocks (mma.sync path)
    if (WSET == 255 || WSET == 127 || WSET == 63 || pgs_gf(WSET)) return 32 * ((wcode & 7) + 1);   // pgs fine widths: n / 32 - 1
    if (WSET == 15 || WSET == 23 || WSET == 31) return 64 * ((wcode & 3) + 1);      // pgs 64-step widths
    if ((WSET & 1) && wcode == 0) return 64;
    if ((WSET & 2) && wcode <= 1) return 128;
    if ((WSET & 4) && wcode <= 2) return 192;
    return 256;
}

// item of CTA b in round j: round-robin, or snake (odd rounds reversed) over the widest-first item list, which
// balances CTAs that get few items of uneven cost (turn 1 / turn 4: +4% at turn 1) without changing the concurrent
// item window; with ~50 mostly wide items per CTA (first turn) round-robin is as good or better (gg1 0.97-1.00x).
template <int MCAST = 0>
DINL int sched_item(int j, int b, int G, int snake) {
    if constexpr (MCAST) {
        const int p = b >> 1, cr = b & 1, H = G >> 1;
        const int pe = (snake && (j & 1)) ? (H - 1 - p) : p;
        return j * G + (pe << 1) + cr;
    } else {
        return j * G + ((snake && (j & 1)) ? G - 1 - b : b);
    }
}
// pgs: explicit item table [G][smaxj] (nullptr = sched_item); ids >= n_items end a CTA's list
template <int MCAST = 0>
DINL int sched_tab(int j, int b, int G, int snake, const int* __restrict__ stab, int smaxj) {
    if (stab != nullptr) return j < smaxj ? __ldg(stab + (size_t)b * smaxj + j) : 0x3FFFFFFF;
    return sched_item<MCAST>(j, b, G, snake);
}
constexpr int PGS_TMAXJ = 64;
__device__ unsigned long long* pgs_trc = nullptr;   // [grid][PGS_TMAXJ][3]: item, start, end (globaltimer ns)
DINL unsigned long long pgs_gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }

template <int NV> DINL void wgmma_nv(float* d, unsigned* a, unsigned long long db, int accum) {
    if constexpr (NV == 256) wgmma_n256(d, a, db, accum);
    else if constexpr (NV == 192) wgmma_n192(d, a, db, accum);
    else if constexpr (NV == 128) wgmma_n128(d, a, db, accum);
    else wgmma_n64(d, a, db, accum);
}

// pgs: width NV from shapes that share the A registers; T32 = descriptor start-address units per 32 token rows
// (gg1: SW128 rows of 128 B -> 4096 B; gg2: SW64 half-tile rows of 64 B -> 2048 B)
// basis by WSET: 7 = 192 as 128+64 | 15 = 192 as 3 x 64 | 23 = every width from n64 | 31 = 256 as 2 x 128, 192 as 128+64
// | 255 fine from n128/n64/n32 (+ n256) | 127 fine from n64 + n32 | 63 fine from n32 only
template <int NV, int GATED, int WSET> DINL void wgmma_cw(float* d, unsigned* a, unsigned long long db, int accum) {
    constexpr unsigned long long T32 = GATED ? (4096 >> 4) : (2048 >> 4);
    if constexpr (WSET == 4099 && NV == 256) {     // isolation: 256 = n128 + n64 + n64
        wgmma_n128(d, a, db, accum); wgmma_n64(d + 64, a, db + 4 * T32, accum); wgmma_n64(d + 96, a, db + 6 * T32, accum);
    } else if constexpr (WSET == 8195 && NV == 256) {   // isolation: 256 = n128 + n32 x 4
        wgmma_n128(d, a, db, accum);
#pragma unroll
        for (int i = 0; i < 4; i++) wgmma_n32(d + 64 + 16 * i, a, db + (4 + i) * T32, accum);
    } else if constexpr (WSET == 16387 && NV == 128) {  // isolation: 128 = n64 + n64, 64-path = n32 + n32
        wgmma_n64(d, a, db, accum); wgmma_n64(d + 32, a, db + 2 * T32, accum);
    } else if constexpr (WSET == 16387 && NV == 64) {
        wgmma_n32(d, a, db, accum); wgmma_n32(d + 16, a, db + T32, accum);
    } else if constexpr (WSET == 32771 && NV == 256) {  // isolation: 256 = n128 + n128 (2nd guarded-off never)
        wgmma_n128(d, a, db, accum); wgmma_g32(d + 64, a, db + 4 * T32, accum, 1); wgmma_n64(d + 80, a, db + 5 * T32, accum); wgmma_n32(d + 112, a, db + 7 * T32, accum);
    } else if constexpr (WSET == 1027 && NV == 256) {     // isolation probe: 3 paths, 256 = 2 x n128
        wgmma_n128(d, a, db, accum); wgmma_n128(d + 64, a, db + 4 * T32, accum);
    } else if constexpr (WSET == 2051 && NV == 128) {   // isolation probe: 3 paths, 128 = 2 x n64
        wgmma_n64(d, a, db, accum); wgmma_n64(d + 32, a, db + 2 * T32, accum);
    } else if constexpr (WSET == 63) {
#pragma unroll
        for (int i = 0; i < NV / 32; i++) wgmma_n32(d + 16 * i, a, db + i * T32, accum);
    } else if constexpr (WSET == 23 || WSET == 127) {
#pragma unroll
        for (int i = 0; i < NV / 64; i++) wgmma_n64(d + 32 * i, a, db + 2 * i * T32, accum);
        if constexpr (NV % 64 == 32) wgmma_n32(d + 32 * (NV / 64), a, db + 2 * (NV / 64) * T32, accum);
    } else if constexpr (WSET == 15 && NV == 192) {
        wgmma_n64(d, a, db, accum); wgmma_n64(d + 32, a, db + 2 * T32, accum); wgmma_n64(d + 64, a, db + 4 * T32, accum);
    } else if constexpr (WSET == 31 && NV == 256) {
        wgmma_n128(d, a, db, accum); wgmma_n128(d + 64, a, db + 4 * T32, accum);
    } else if constexpr (NV == 32) wgmma_n32(d, a, db, accum);
    else if constexpr (NV == 96) { wgmma_n64(d, a, db, accum); wgmma_n32(d + 32, a, db + 2 * T32, accum); }
    else if constexpr (NV == 160) { wgmma_n128(d, a, db, accum); wgmma_n32(d + 64, a, db + 4 * T32, accum); }
    else if constexpr (NV == 192) { wgmma_n128(d, a, db, accum); wgmma_n64(d + 64, a, db + 4 * T32, accum); }
    else if constexpr (NV == 224) {
        wgmma_n128(d, a, db, accum); wgmma_n64(d + 64, a, db + 4 * T32, accum); wgmma_n32(d + 96, a, db + 6 * T32, accum);
    } else wgmma_nv<NV>(d, a, db, accum);
}

// guarded family (GF): 511 = every path composite (serializes) | 524291 "P" = 64 / 128 native, 256-path = n128 + 4 guarded
// n32 (widths 160 / 192 / 224 / 256) | 65539 "P+" = P with a guarded native n256 for full blocks | 131075 = 64-path
// n32 + g32 only | 262147 = 128-path n64 + 2 g32 only | 1048579 "P32" = P + 64-path n32 + g32
template <int NV, int GATED, int WSET> DINL void wgmma_gd(float* d, unsigned* a, unsigned long long db, int accum, int nvr) {
    constexpr unsigned long long T32 = GATED ? (4096 >> 4) : (2048 >> 4);
    if constexpr (pgs_q(WSET)) {
        if constexpr (NV == 32) wgmma_n32(d + 64, a, db, accum);
        else if constexpr (NV == 64) wgmma_n64(d, a, db, accum);
        else if constexpr (NV == 128) wgmma_n128(d, a, db, accum);
        else if constexpr (WSET == 33554435) {
            wgmma_n128(d, a, db, accum); wgmma_n64(d + 64, a, db + 4 * T32, accum);
            if constexpr (NV == 256) wgmma_n64(d + 96, a, db + 6 * T32, accum);
        } else {
            wgmma_n128(d, a, db, accum); wgmma_n32(d + 64, a, db + 4 * T32, accum);
            if constexpr (NV >= 192) wgmma_n32(d + 80, a, db + 5 * T32, accum);
            if constexpr (NV == 256) wgmma_n64(d + 96, a, db + 6 * T32, accum);
        }
    } else if constexpr ((WSET == 8388611 || WSET == 16777219) && NV == 64) {   // P3 / P3n narrow path: acc[64..95]
        wgmma_n32(d + 64, a, db, accum); wgmma_g32(d + 80, a, db + T32, accum, nvr > 32);
    } else if constexpr (WSET == 16777219) {
        wgmma_nv<NV>(d, a, db, accum);
    } else if constexpr (WSET == 2097155 || WSET == 134217731 || WSET == 4194307 || WSET == 8388611) {   // P2: n128 + g64 + g64 | P2b / P3: n128 + g32 + g32 + g64
        if constexpr (NV == 256) {
            wgmma_n128(d, a, db, accum);
            if constexpr (WSET == 2097155 || WSET == 134217731) {
                wgmma_g64(d + 64, a, db + 4 * T32, accum, nvr > 128); wgmma_g64(d + 96, a, db + 6 * T32, accum, nvr > 192);
            } else {
                wgmma_g32(d + 64, a, db + 4 * T32, accum, nvr > 128); wgmma_g32(d + 80, a, db + 5 * T32, accum, nvr > 160);
                wgmma_g64(d + 96, a, db + 6 * T32, accum, nvr > 192);
            }
        } else wgmma_nv<NV>(d, a, db, accum);
    } else if constexpr (WSET == 524291 || WSET == 1048579 || WSET == 65539) {
        if constexpr (NV == 256) {
            if constexpr (WSET == 65539) {
                wgmma_g256(d, a, db, accum, nvr == 256);
                wgmma_g128(d, a, db, accum, nvr < 256);
#pragma unroll
                for (int i = 0; i < 4; i++) wgmma_g32(d + 64 + 16 * i, a, db + (4 + i) * T32, accum, nvr < 256 && nvr > 128 + 32 * i);
            } else {
                wgmma_n128(d, a, db, accum);
#pragma unroll
                for (int i = 0; i < 4; i++) wgmma_g32(d + 64 + 16 * i, a, db + (4 + i) * T32, accum, nvr > 128 + 32 * i);
            }
        } else if constexpr (NV == 64 && WSET == 1048579) {
            wgmma_n32(d, a, db, accum); wgmma_g32(d + 16, a, db + T32, accum, nvr > 32);
        } else wgmma_nv<NV>(d, a, db, accum);
    } else if constexpr (WSET == 131075) {
        if constexpr (NV == 64) { wgmma_n32(d, a, db, accum); wgmma_g32(d + 16, a, db + T32, accum, nvr > 32); }
        else wgmma_nv<NV>(d, a, db, accum);
    } else if constexpr (WSET == 262147) {
        if constexpr (NV == 128) {
            wgmma_n64(d, a, db, accum);
            wgmma_g32(d + 32, a, db + 2 * T32, accum, nvr > 64); wgmma_g32(d + 48, a, db + 3 * T32, accum, nvr > 96);
        } else wgmma_nv<NV>(d, a, db, accum);
    } else if constexpr (NV == 64) {
        wgmma_n32(d, a, db, accum); wgmma_g32(d + 16, a, db + T32, accum, nvr > 32);
    } else if constexpr (NV == 128) {
        wgmma_n64(d, a, db, accum);
        wgmma_g32(d + 32, a, db + 2 * T32, accum, nvr > 64); wgmma_g32(d + 48, a, db + 3 * T32, accum, nvr > 96);
    } else {
        wgmma_n128(d, a, db, accum);
#pragma unroll
        for (int i = 0; i < 4; i++) wgmma_g32(d + 64 + 16 * i, a, db + (4 + i) * T32, accum, nvr > 128 + 32 * i);
    }
}

DINL void mma16816(float* d, const unsigned* a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DINL void ldsm_x4(unsigned addr, unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

// ------------------------------------------------------------------ consumer pieces (force-inlined)
// Consumer cursor + per-thread constants. Passed by reference into force-inlined templates (the wg_kernel iter_body
// pattern): a generic lambda per width let nvcc out-line the k-step, which put the accumulators on the stack
// (912 B frame, C7512 serialization).
struct Ctx {
    char* smem;
    unsigned sbase, mb, epi, mc;
    unsigned long long dhi;
    int ctid, wtid, lw, lane, r0l, r1l, cw, sfo;
    int bar, hf, woff;          // named barrier, row half of the 128-row w-tile (output offsets), W|sf slot offset
    int sl, cph, rsl;
};

template <int NST, int MCAST = 0>
DINL void release_slot(Ctx& c) {
    if constexpr (MCAST) {
        __syncwarp();
        if (c.lane == 0) {
            const unsigned lb = c.mb + NST * 8 + c.rsl * 8;
            mbar_arrive(lb);
            mbar_arrive_remote(mapa_u32(lb, crank() ^ 1u));
        }
    } else {
        mbar_arrive(c.mb + NST * 8 + c.rsl * 8);
    }
}

// LAG = wgmma groups kept in flight (wait<LAG>; 1 - a 4-bank LAG 2 loop serializes); stage kt-LAG is released
// after the wait, the item's last LAG stages after its final wait<0> (release_rest).
// PAIR = 1 (64-token items): k-tiles 2s and 2s+1 share ring slot s (X at SUB * 8 KB, W|sf at 16 KB + SUB * 4608):
// the k-tile with SUB 0 waits for the slot and releases slot s-1 (its last group retired by this wait<1>), SUB 1
// advances. Twice the k-tiles in flight for the same ring: 64-token items are bound by ring depth / TMA latency.
template <int GATED, int NV, int NST, int MODE, int LAG, int PAIR = 0, int SUB = 0, int N4 = 0, int WSET_ = 3, int B3 = 0, int MCAST = 0>
DINL void kstep(Ctx& c, int kt, float* acc, unsigned (&ab)[16], int nvr = 0) {
    constexpr unsigned XOFF = PAIR ? SUB * 8192 : 0;
    constexpr unsigned WOFF = PAIR ? 16384 + SUB * WSB : XB;
    if (!PAIR || SUB == 0) mbar_wait<MCAST>(c.mb + c.sl * 8, c.cph);
    if (MODE == 0) {
        const char* stp = c.smem + c.sl * SB + (N4 ? c.woff : 0);
        const uint4 w = *reinterpret_cast<const uint4*>(stp + WOFF + c.ctid * 16);
        const uint4 sfp = *reinterpret_cast<const uint4*>(stp + WOFF + 4096 + c.sfo);   // bf16 (r0, r1) x 4
        const unsigned* sfq = reinterpret_cast<const unsigned*>(&sfp);
        const unsigned* wq = reinterpret_cast<const unsigned*>(&w);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            __nv_bfloat162 d[4];
            dq8r<B3>(wq[q], d, c.mc);
            const __nv_bfloat162 sf2 = u32b2(sfq[q]);
            __nv_bfloat162 s0, s1;
            if constexpr (B3) {
                s0 = __low2bfloat162(sf2);
                s1 = __high2bfloat162(sf2);
            } else {
                s0 = __bfloat162bfloat162(__low2bfloat16(sf2));
                s1 = __bfloat162bfloat162(__high2bfloat16(sf2));
            }
            ab[4 * q + 0] = b2u32(__hmul2(d[0], s0));
            ab[4 * q + 1] = b2u32(__hmul2(d[1], s1));
            ab[4 * q + 2] = b2u32(__hmul2(d[2], s0));
            ab[4 * q + 3] = b2u32(__hmul2(d[3], s1));
        }
    }
    if constexpr (pgs_t(WSET_) && NV == 16) {
        // pgs P2T tiny path: tokens 0-15 = two n8 blocks; ldmatrix.x4 lane l -> matrix m = l >> 3 (n-block m >> 1,
        // k-half m & 1), row = token (m >> 1) * 8 + (l & 7) of the swizzled K-major token tile
        const unsigned xaddr = c.sbase + c.sl * SB + XOFF;
        constexpr unsigned HS = PAIR ? 4096 : XB / 2;
        if (kt == 0) {
#pragma unroll
            for (int i = 0; i < 8; i++) acc[i] = 0.f;
        }
        const int lane = c.lane, m = lane >> 3, t = (m >> 1) * 8 + (lane & 7), h = m & 1;
#pragma unroll
        for (int q = 0; q < 4; q++) {
            unsigned addr;
            if (GATED) {
                addr = xaddr + t * 128 + (((2 * q + h) ^ (t & 7)) << 4);
            } else {
                addr = xaddr + (q >> 1) * HS + t * 64 + (((2 * (q & 1) + h) ^ ((t >> 1) & 3)) << 4);
            }
            unsigned b0, b1, b2, b3;
            ldsm_x4(addr, b0, b1, b2, b3);
            mma16816(acc, ab + 4 * q, b0, b1);
            mma16816(acc + 4, ab + 4 * q, b2, b3);
        }
    } else if (MODE != 3) {
        const unsigned xaddr = c.sbase + c.sl * SB + XOFF;
        constexpr unsigned HS = PAIR ? 4096 : XB / 2;     // gg2: stride of the two SW64 half-tiles in the slot
        // the descriptor's start-address field is (addr >> 4) < 2^14 for every smem address (16 B aligned), below
        // the LBO bits of dhi's low word: base + compile-time k16 offset needs no mask and no carry handling
        const unsigned dlo0 = (unsigned)c.dhi + (xaddr >> 4);
        const unsigned dhi1 = (unsigned)(c.dhi >> 32);
        wgmma_fence();
#pragma unroll
        for (int q = 0; q < 4; q++) {
            // gg1: k16 step q = +32 B inside the 128 B SW128 token row; gg2: steps 0-1 / 2-3 live in the two
            // 64 B SW64 half-tiles (features 0-31 / 32-63 of the k-tile, one per gg1 warpgroup)
            const unsigned qo = GATED ? q * 2 : ((q >> 1) * HS + (q & 1) * 32) >> 4;
            const unsigned long long db = ((unsigned long long)dhi1 << 32) | (unsigned long long)(dlo0 + qo);
            if constexpr (pgs_gf(WSET_)) wgmma_gd<NV, GATED, WSET_>(acc, ab + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0, nvr);
            else wgmma_cw<NV, GATED, WSET_>(acc, ab + 4 * q, db, (kt > 0 || q > 0) ? 1 : 0);
        }
        wgmma_commit();
        wgmma_wait<LAG>();
    } else {
        fence_bank(ab);
    }
    if (PAIR ? (SUB == 0 && kt >= 2) : (kt >= LAG)) {
        release_slot<NST, MCAST>(c);
        if (++c.rsl == NST) c.rsl = 0;
    }
    if (!PAIR || SUB == 1) {
        if (++c.sl == NST) { c.sl = 0; c.cph ^= 1; }
    }
}

template <int NST, int MCAST = 0>
DINL void release_rest(Ctx& c, int n) {
    for (int i = 0; i < n; i++) {
        release_slot<NST, MCAST>(c);
        if (++c.rsl == NST) c.rsl = 0;
    }
}

// One item (block pm x w-tile wt) of width NV: mainloop + this warpgroup's epilogue. Same consumer structure as
// wg12 (ptxas keeps the two A banks in distinct registers): item-scoped banks/accumulators, compile-time bank
// selection, unconditional wait<1>, every consumer thread releases the stage of k-tile kt-1 (and the item's
// last stage after its final wait<0>).
// acc / bA / bB are ONE set shared by all width specializations (each width uses a prefix of acc): with
// per-width arrays ptxas kept every width's accumulators apart and ran out of the 232 registers (C7512, spills).
// gsv = the expert's global scale (gg1), rids = the item's 256 route ids in smem (gg2): both staged by the
// producer with the item's first stage, so no consumer ever waits on a global load.
template <int GATED, int NST, int MODE, int NV, int PAIR64, int ACC = 128, int N4 = 0, int WSET_ = 3, int B3 = 0, int MCAST = 0>
DINL void item_body(Ctx& c, float (&acc)[ACC], unsigned (&bA)[16], unsigned (&bB)[16], int pm, int wt, float gsv,
                    const int* rids, void* __restrict__ out, int NWT, int numel, int nvr = NV) {
    constexpr int PR = (PAIR64 && NV <= 64) ? 1 : 0;
    const int nve = pgs_gf(WSET_) ? nvr : NV;             // the item's real width (GF: a multiple of 32 <= NV)
    constexpr int AOFF = (((WSET_ == 8388611 || WSET_ == 16777219) && NV == 64) || (pgs_q(WSET_) && NV == 32)) ? 64 : 0;
    for (int kt = 0; kt < NKT; kt += 2) {
        kstep<GATED, NV, NST, MODE, 1, PR, 0, N4, WSET_, B3, MCAST>(c, kt, acc, bA, nvr);
        kstep<GATED, NV, NST, MODE, 1, PR, 1, N4, WSET_, B3, MCAST>(c, kt + 1, acc, bB, nvr);
    }
    wgmma_wait<0>();
    release_rest<NST, MCAST>(c, 1);
    fence_bank(bA); fence_bank(bB);
    fence_acc(acc + AOFF, NV / 2);
    if (MODE == 4) {                                     // probe: no epilogue (acc kept live, never stored)
        if (numel == -12345) {
            float* o = reinterpret_cast<float*>(out) + (size_t)c.ctid * 128;
#pragma unroll
            for (int i = 0; i < NV / 2; i++) o[i] = acc[i];
        }
        return;
    }
    const int lw = c.lw, lane = c.lane, wtid = c.wtid, cw = c.hf, bar = c.bar;
    const unsigned epi = c.epi;
    if (GATED) {
        const float gsc = gsv * 256.0f;                  // 2^8 decode compensation x global scale
        const float hgs = 0.5f * gsc, gus = gsc * gsc * 0.5f;
        if (wtid == 0) bulk_wait_read0();                // previous item's bulk store finished reading epi
        named_bar_sync(bar, 128);
        // this warpgroup's 32 features = one 64 B row per token (SW64 half-tile, independent of the other WG):
        // stmatrix.trans matrix m of an x4 = i-block 4s+m (tokens 8i..8i+7); lane 8m+j -> token t = 8i+j gets this
        // warp's 8 features = chunk lw of the row, stored at chunk lw ^ ((t >> 1) & 3) (64B swizzle; t & 7 = lane & 7)
        const unsigned lanebase = epi + ((lane >> 3) * 8 + (lane & 7)) * 64 + ((lw ^ (((lane & 7) >> 1) & 3)) << 4);
#pragma unroll
        for (int s = 0; s < (NV + 31) / 32; s++) {
            if (32 * s >= nve) break;
            unsigned r[4];
#pragma unroll
            for (int m = 0; m < 4; m++) {
                const int i = 4 * s + m;
                if (NV == 16 && i >= 2) { r[m] = 0u; continue; }   // pgs P2T: tokens 16-31 of the group are not stored
                // silu(g) u 2^-6 = (g u 2^-7)(1 + tanh(g / 2)), g / u = acc * gsc
                float t0, t1;
                asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(acc[AOFF + 4 * i] * hgs));
                asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(acc[AOFF + 4 * i + 1] * hgs));
                const float p0 = acc[AOFF + 4 * i] * acc[AOFF + 4 * i + 2] * gus, p1 = acc[AOFF + 4 * i + 1] * acc[AOFF + 4 * i + 3] * gus;
                r[m] = b2u32(__floats2bfloat162_rn(fmaf(p0, t0, p0), fmaf(p1, t1, p1)));
            }
            stsm_x4_trans(lanebase + s * 32 * 64, r[0], r[1], r[2], r[3]);
        }
        fence_proxy_async();
        named_bar_sync(bar, 128);
        if (wtid == 0) {                                 // the half-tile's first NV token rows are contiguous
            bulk_s2g(reinterpret_cast<char*>(out) + ((size_t)pm * NWT + wt) * XB + cw * (XB / 2), epi, nve * 64);
            bulk_commit();
        }
    } else {
        const float sc2 = 256.0f;                        // 2^8 decode comp (bf16 intermediate: no headroom)
        __nv_bfloat16* yp = reinterpret_cast<__nv_bfloat16*>(out);
        const char* epp = c.smem + (epi - c.sbase);
#pragma unroll
        for (int p = 0; p < (NV + 63) / 64; p++) {       // 64-token passes (pgs: the last may be a 32-token pass)
            if (64 * p >= nve) break;
            const bool hp = (nve - 64 * p) == 32;
            named_bar_sync(bar, 128);                 // previous pass's readers are done
#pragma unroll
            for (int s = 0; s < 4; s++) {                // 4 x4-groups = 16 matrices (8 i-blocks x 2 row halves)
                if (hp && s >= 2) break;
                if (NV == 16 && s >= 1) break;                   // pgs P2T: i-blocks 0-1 only
                unsigned r[4];
#pragma unroll
                for (int m = 0; m < 4; m++) {
                    const int mm = 4 * s + m;            // matrix: i-block 8p + (mm >> 1), row half mm & 1
                    const int i = 8 * p + (mm >> 1), h = mm & 1;
                    __nv_bfloat162 v = __floats2bfloat162_rn(acc[AOFF + 4 * i + 2 * h] * sc2, acc[AOFF + 4 * i + 2 * h + 1] * sc2);
                    r[m] = *reinterpret_cast<unsigned*>(&v);
                }
                // lane 8m+j: row j of matrix (4s+m) -> token 8*il + j of the pass, feature cols lw*16 + 8h
                const int mm = 4 * s + (lane >> 3);
                const int il = mm >> 1, h = mm & 1;
                const unsigned a = epi + (8 * il + (lane & 7)) * EPI2_PITCH + (lw * 16 + 8 * h) * 2;
                stsm_x4_trans(a, r[0], r[1], r[2], r[3]);
            }
            named_bar_sync(bar, 128);
#pragma unroll
            for (int cc = 0; cc < 4; cc++) {
                if (hp && cc >= 2) break;
                if (NV == 16 && cc >= 1) break;                  // pgs P2T: rows 0-15 only
                const int idx = cc * 128 + wtid;
                const int row = idx >> 3, ch = idx & 7;
                const int rid = rids[64 * p + row];
                if (rid < numel)
                    *reinterpret_cast<uint4*>(yp + (size_t)rid * (NWT * 128) + wt * 128 + cw * 64 + ch * 8) =
                        *reinterpret_cast<const uint4*>(epp + row * EPI2_PITCH + ch * 16);
            }
        }
    }
}

// ------------------------------------------------------------------ token gather
// bf16 x rows -> fp16 k-tile token images in the 128B-swizzled K-major layout the GEMMs' B descriptors read:
// image (pm, kt) at xg + (pm*NKT + kt)*XB, token t's 64 k-values = row t (128 B), 16 B chunk c stored at chunk
// c ^ (t & 7). Live blocks only, tokens t < the block's wgmma width (padded routes zero-filled); everything else
// is never read. One thread per (token, chunk), KTB k-tiles each: coalesced 16 B loads and stores, no transpose.
template <int WSET, int KTB>
__global__ void __launch_bounds__(256) pg_gather(const __nv_bfloat16* __restrict__ x, char* __restrict__ xg,
                                                 const int* __restrict__ sorted_ids, const int* __restrict__ live,
                                                 int numel) {
    const int li = blockIdx.y;
    if (li >= live[0]) return;
    const int ent = live[1 + li];
    const int pm = ent & 0xFFFFF;
    const int nv = eff_nv<WSET>(ent >> 20);
    const int kt0 = blockIdx.x * KTB;
    const int cc = threadIdx.x & 7;
    for (int t = threadIdx.x >> 3; t < nv; t += 32) {
        const int rid = sorted_ids[pm * XNT + t];
        const bool ok = rid < numel;                    // topk == 8 (host-checked): token row = rid >> 3
        const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)(ok ? (rid >> 3) : 0) * (NKT * 64) + kt0 * 64 + cc * 8);
        char* dst = xg + ((size_t)pm * NKT + kt0) * XB + t * 128 + ((cc ^ (t & 7)) << 4);
        uint4 v[KTB];
#pragma unroll
        for (int k = 0; k < KTB; k++) v[k] = ok ? src[k * 8] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int k = 0; k < KTB; k++) *reinterpret_cast<uint4*>(dst + (size_t)k * XB) = v[k];   // bf16 images
    }
}

// number of live entries before the first 64-wide one (pg_tiles stores the classes widest first)
DINL int n_wide_entries(const int* __restrict__ live) {
    int lo = 0, hi = live[0];
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (((live[1 + mid] >> 20) & 0xF) == 0) hi = mid; else lo = mid + 1;
    }
    return lo;
}

// ------------------------------------------------------------------ the GEMM
// Static round-robin items (block, w-tile), w-tile fastest; pg_tiles orders the blocks widest-class first, so every
// CTA ends on its cheap narrow items (balanced tail, measured faster than a dynamic atomic scheduler).
// WSET: width specializations compiled in (bit0 64, bit1 128, bit2 192; 256 always); a block whose width is not
// compiled in runs the next wider one. Default 3 = v16f4's rule (64 / 128 / 256). n192 together with 64 and 128
// compiles to a serialized pipeline (32 HGMMA / 32 ARRIVE / 32 DEPBAR) - keep it off.
// PAIR64: 64-token items stage two k-tiles per ring slot (see kstep).
template <int GATED, int NST, int MODE, int WSET = 3, int PAIR64 = 1, int SPL = 0, int B3 = 0, int MCAST = 0>
__global__ void __launch_bounds__(384, 1) pg_gemm(
    const char* __restrict__ xg,         // token images [num_pid_m, NKT, 256 t, 128 B] fp16, 128B-swizzled
    const char* __restrict__ wsf,        // [E, NWT, NKT, 4608] merged W|sf
    const float* __restrict__ gs,        // [E] global scales (GATED)
    void* __restrict__ out,              // GATED: inter images (same layout as xg, NWT k-tiles); else y bf16 [numel, NWT*128]
    const int* __restrict__ sorted_ids,
    const int* __restrict__ block_experts,
    const int* __restrict__ live,
    int NWT, int numel, int snake, const int* __restrict__ stab, int smaxj, unsigned mc = 0x1084u)
{
    extern __shared__ __align__(1024) char smem[];
    const int tid = threadIdx.x;
    const unsigned sbase = smem_u32(smem);
    if (sbase & 1023) __trap();                         // the 128B swizzle atoms need 1024 B aligned stages
    const unsigned mb = sbase + NST * SB;               // full[NST] | empty[NST] | meta[2][4]
    int* meta = reinterpret_cast<int*>(smem + NST * SB + 2 * NST * 8);
    const unsigned ebase = mb + BAR_BYTES;              // 2 consumer epilogue buffers
    const unsigned rbase = ebase + (MODE == 4 ? 0 : 2 * (GATED ? EPI1 : EPI2));   // gg2 route-id slots
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);                     // full: producer expect_tx arrival + tx bytes
        mbar_init(mb + NST * 8 + tid * 8, MCAST ? 16 : 256);
    }
    if (SPL && tid == 0) meta[8] = n_wide_entries(live);   // SPL: the 64-wide blocks are pg_n4's
    if constexpr (MCAST) {
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        __syncthreads();
        cluster_sync_all();
    } else {
        __syncthreads();                                // the last CTA-wide barrier
    }
    const int n_items = (SPL ? meta[8] : live[0]) * NWT;
    const int wg = tid >> 7;

    if (wg == 0) {
        // ------------------------------------------------ producer warpgroup
        reg_dec<MCAST ? 48 : PREGS>();
        if (tid == 0) {
            // one thread issues every bulk copy (issuing a stage's copies from 9 lanes in one instruction was
            // measured slower: the TMA unit's per-request cost dominates, not the issuing thread)
            int sl = 0, rnd = 0;
            const unsigned cr = MCAST ? crank() : 0u;
            int item = sched_tab<MCAST>(0, blockIdx.x, gridDim.x, snake, stab, smaxj);
            // item metadata is fetched one item ahead (live entry, expert, global scale): the loads overlap the
            // current item's 64 stages instead of stalling the ring at the item boundary
            int ent_n = item < n_items ? live[1 + item / NWT] : 0;
            int e_n = item < n_items ? block_experts[ent_n & 0xFFFFF] : 0;
            float g_n = (GATED && item < n_items) ? gs[e_n] : 0.f;
            for (int j = 0; item < n_items; j++) {
                const int wt = item % NWT;
                const int ent = ent_n, e = e_n;
                const float gsv = g_n;
                const int pm = ent & 0xFFFFF, wcode = ent >> 20;
                const int nv = eff_nv<WSET>(wcode);
                const int nxt = sched_tab<MCAST>(j + 1, blockIdx.x, gridDim.x, snake, stab, smaxj);
                if (nxt < n_items) ent_n = live[1 + nxt / NWT];
                int* mt = meta + (j & 1) * 4;           // published before this item's first stage arrives
                mt[0] = pm; mt[1] = wt; mt[2] = wcode; mt[3] = __float_as_int(gsv);
                const char* xs = xg + (size_t)pm * NKT * XB;
                const char* ws = wsf + ((size_t)e * NWT + wt) * (size_t)NKT * WSB;
                const bool pr = PAIR64 && nv <= 64;     // two k-tiles per slot (see kstep)
                const int nslot = pr ? NKT / 2 : NKT;
                for (int ks = 0; ks < nslot; ks++) {
                    if (rnd > 0) mbar_wait<MCAST>(mb + NST * 8 + sl * 8, (rnd - 1) & 1);
                    const unsigned st = sbase + sl * SB;
                    const bool rid_tma = !GATED && MODE != 4 && ks == 0;
                    const unsigned ridb = rid_tma ? XNT * 4 : 0;
                    if (rid_tma) {
                        if constexpr (MCAST)
                            bulk_g2s_mcast(rbase + (j & 1) * (XNT * 4) + cr * (XNT * 2),
                                           sorted_ids + (size_t)pm * XNT + cr * (XNT / 2), XNT * 2, mb + sl * 8);
                        else
                            bulk_g2s(rbase + (j & 1) * (XNT * 4), sorted_ids + (size_t)pm * XNT, XNT * 4, mb + sl * 8);
                    }
                    if (!pr) {
                        const int kt = ks;
                        mbar_expect_tx(mb + sl * 8, nv * 128 + WSB + ridb);
                        if constexpr (MCAST) {
                            const unsigned xh = (unsigned)nv * 64;
                            if (GATED) {
                                bulk_g2s_mcast(st + cr * xh, xs + (size_t)kt * XB + cr * xh, xh, mb + sl * 8);
                            } else {
                                bulk_g2s_mcast(st + cr * (XB / 2), xs + (size_t)kt * XB + cr * (XB / 2), xh, mb + sl * 8);
                            }
                        } else {
                            if (GATED) {
                                bulk_g2s(st, xs + (size_t)kt * XB, nv * 128, mb + sl * 8);
                            } else {
                                bulk_g2s(st, xs + (size_t)kt * XB, nv * 64, mb + sl * 8);
                                bulk_g2s(st + XB / 2, xs + (size_t)kt * XB + XB / 2, nv * 64, mb + sl * 8);
                            }
                        }
                        bulk_g2s(st + XB, ws + (size_t)kt * WSB, WSB, mb + sl * 8);
                    } else {
                        const int kt = 2 * ks;
                        mbar_expect_tx(mb + sl * 8, 2 * nv * 128 + 2 * WSB + ridb);
                        if constexpr (MCAST) {
                            const char* xk = xs + (size_t)(kt + (int)cr) * XB;
                            if (GATED) {
                                bulk_g2s_mcast(st + cr * 8192, xk, (unsigned)nv * 128, mb + sl * 8);
                            } else {
                                bulk_g2s_mcast(st + cr * 8192, xk, (unsigned)nv * 64, mb + sl * 8);
                                bulk_g2s_mcast(st + cr * 8192 + 4096, xk + XB / 2, (unsigned)nv * 64, mb + sl * 8);
                            }
                        } else {
#pragma unroll
                            for (int sub = 0; sub < 2; sub++) {
                                const char* xk = xs + (size_t)(kt + sub) * XB;
                                if (GATED) {
                                    bulk_g2s(st + sub * 8192, xk, nv * 128, mb + sl * 8);
                                } else {
                                    bulk_g2s(st + sub * 8192, xk, nv * 64, mb + sl * 8);
                                    bulk_g2s(st + sub * 8192 + 4096, xk + XB / 2, nv * 64, mb + sl * 8);
                                }
                            }
                        }
                        bulk_g2s(st + 16384, ws + (size_t)kt * WSB, 2 * WSB, mb + sl * 8);   // W|sf kt, kt+1
                    }
                    if (++sl == NST) { sl = 0; rnd++; }
                    if (ks == 8 && nxt < n_items) e_n = block_experts[ent_n & 0xFFFFF];
                    if (GATED && ks == 16 && nxt < n_items) g_n = gs[e_n];
                }
                item = nxt;
            }
        }
        if constexpr (MCAST) {
            __syncwarp();
            cluster_sync_all();
        }
        return;
    }

    // ---------------------------------------------------- consumer warpgroups
    reg_inc<MCAST ? 224 : CREGS>();
    Ctx c;
    c.smem = smem;
    c.sbase = sbase;
    c.mb = mb;
    c.mc = mc;
    c.cw = wg - 1;                          // consumer warpgroup 0/1 = weight rows 64*cw .. +63 of the tile
    c.bar = 1 + c.cw; c.hf = c.cw; c.woff = 0;
    c.ctid = tid - 128;                     // 0..255: index into the packed W stage
    c.wtid = tid & 127;
    c.lw = (tid >> 5) & 3;
    c.lane = tid & 31;
    c.r0l = c.cw * 64 + c.lw * 16 + (c.lane >> 2);
    c.r1l = c.r0l + 8;
    c.sfo = 16 * (c.cw * 32 + c.lw * 8 + (c.lane >> 2));   // this thread's (r0, r1) bf16 scale pairs, 16 B per k-tile
    // B descriptor, K-major, LBO unused (1): gg1 = SW128 token rows (SBO 1024 B per 8-row atom, mode 1);
    // gg2 = SW64 half-tiles (SBO 512 B, mode 2)
    c.dhi = GATED ? ((1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) | (1ull << 62))
                  : ((1ull << 16) | ((unsigned long long)(512 >> 4) << 32) | (2ull << 62));
    c.epi = ebase + c.cw * (GATED ? EPI1 : EPI2);
    c.sl = 0; c.cph = 0;                    // consume cursor
    c.rsl = 0;                              // release cursor = oldest consumed, unreleased stage
    const int wtid = c.wtid;
    const int* rid_s = reinterpret_cast<const int*>(smem + (rbase - sbase));

    for (int j = 0, item = sched_tab<MCAST>(0, blockIdx.x, gridDim.x, snake, stab, smaxj); item < n_items;
         j++, item = sched_tab<MCAST>(j, blockIdx.x, gridDim.x, snake, stab, smaxj)) {
        mbar_wait<MCAST>(c.mb + c.sl * 8, c.cph);  // the item's first stage (and its metadata) has landed
        unsigned long long* trc = pgs_trc;
        const unsigned long long t_s = (trc != nullptr && tid == 128) ? pgs_gt() : 0ull;
        const volatile int* mt = meta + (j & 1) * 4;
        const int pm = mt[0], wt = mt[1], wcode = mt[2];
        const float gsv = __int_as_float(mt[3]);
        const int* rids = rid_s + (j & 1) * XNT;
        float acc[128];
        unsigned bA[16], bB[16];
        if (MODE != 0) {
#pragma unroll
            for (int i = 0; i < 16; i++) { bA[i] = 0x3F803F80u; bB[i] = 0x3F803F80u; }
        }
        const int nv = eff_nv<WSET>(wcode);
        constexpr bool FINE = (WSET == 255 || WSET == 127 || WSET == 63);
        if (pgs_q(WSET)) {
            if (WSET == 67108867 && nv == 32) item_body<GATED, NST, MODE, 32, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
            else if (nv == 64) item_body<GATED, NST, MODE, 64, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
            else if (nv == 128) item_body<GATED, NST, MODE, 128, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
            else if (WSET == 67108867 && nv == 160) item_body<GATED, NST, MODE, 160, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
            else if (nv == 192) item_body<GATED, NST, MODE, 192, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
            else item_body<GATED, NST, MODE, 256, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
        } else if (pgs_gf(WSET)) {
            if (pgs_t(WSET) && nv == 16) item_body<GATED, NST, MODE, 16, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
            else if (nv <= 64) item_body<GATED, NST, MODE, 64, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
            else if (nv <= 128) item_body<GATED, NST, MODE, 128, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
            else item_body<GATED, NST, MODE, 256, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel, nv);
        } else if (FINE && nv == 32)
            item_body<GATED, NST, MODE, 32, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else if (FINE && nv == 96)
            item_body<GATED, NST, MODE, 96, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else if (FINE && nv == 160)
            item_body<GATED, NST, MODE, 160, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else if (FINE && nv == 224)
            item_body<GATED, NST, MODE, 224, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else if ((WSET & 1) && nv == 64)
            item_body<GATED, NST, MODE, 64, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else if ((WSET & 2) && nv == 128)
            item_body<GATED, NST, MODE, 128, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else if ((WSET & 4) && nv == 192)
            item_body<GATED, NST, MODE, 192, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        else
            item_body<GATED, NST, MODE, 256, PAIR64, 128, 0, WSET, B3, MCAST>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
        if (trc != nullptr && tid == 128 && j < PGS_TMAXJ) {
            unsigned long long* q = trc + ((size_t)blockIdx.x * PGS_TMAXJ + j) * 3;
            q[0] = (unsigned long long)item; q[1] = t_s; q[2] = pgs_gt();
        }
    }
    if (GATED && wtid == 0) bulk_wait0();               // stores complete before the CTA retires its smem
    if constexpr (MCAST) {
        __syncwarp();
        cluster_sync_all();
    }
}

// ------------------------------------------------------------------ 64-token items, four consumer warpgroups (probe)
// Items (live block, 256-row w-tile pair wp) static round-robin, every live block taken as a 64-token block.
// Consumer warpgroup cw4 computes rows 64 (cw4 & 1) .. +63 of w-tile 2 wp + (cw4 >> 1): the same k-step and
// epilogues as pg_gemm with the row half, barrier id and W|sf slot offset from Ctx. PAIR slots: token k-tiles kt /
// kt + 1 at 0 / 8 KB, W|sf (kt, kt + 1) of w-tile 2 wp at 16 KB, of w-tile 2 wp + 1 at 16 KB + 2 * 4608.
constexpr int N4_PREGS = 24, N4_CREGS = 112;
static_assert(128 * N4_PREGS + 512 * N4_CREGS <= 640 * 96, "n4 setmaxnreg budget exceeds the launch allocation");
constexpr int N4_EPI1 = 64 * 64;                // gg1: 64 token rows x 64 B per consumer warpgroup
template <int GATED, int MODE> constexpr int n4_smem_bytes(int nst) {
    return nst * SB + BAR_BYTES + (MODE == 4 ? 0 : 4 * (GATED ? N4_EPI1 : EPI2)) + (GATED ? 0 : RIDB);
}
static_assert(16384 + 4 * WSB <= SB, "n4 slot");

template <int GATED, int NST, int MODE, int SPL = 0>
__global__ void __launch_bounds__(640, 1) pg_n4(
    const char* __restrict__ xg, const char* __restrict__ wsf, const float* __restrict__ gs,
    void* __restrict__ out, const int* __restrict__ sorted_ids, const int* __restrict__ block_experts,
    const int* __restrict__ live, int NWT, int numel, int snake)
{
    extern __shared__ __align__(1024) char smem[];
    const int tid = threadIdx.x;
    const unsigned sbase = smem_u32(smem);
    if (sbase & 1023) __trap();
    const unsigned mb = sbase + NST * SB;               // full[NST] | empty[NST] | meta[2][4]
    int* meta = reinterpret_cast<int*>(smem + NST * SB + 2 * NST * 8);
    const unsigned ebase = mb + BAR_BYTES;              // 4 consumer epilogue buffers
    const unsigned rbase = ebase + (MODE == 4 ? 0 : 4 * (GATED ? N4_EPI1 : EPI2));
    if (tid < NST) {
        mbar_init(mb + tid * 8, 1);
        mbar_init(mb + NST * 8 + tid * 8, 512);         // empty: every consumer thread arrives
    }
    if (SPL && tid == 0) meta[8] = n_wide_entries(live);   // SPL: only the 64-wide blocks
    __syncthreads();
    const int NWP = NWT / 2;
    const int base = SPL ? meta[8] : 0;
    const int n_items = (live[0] - base) * NWP;
    const int wg = tid >> 7;

    if (wg == 0) {
        reg_dec<N4_PREGS>();
        if (tid == 0) {
            int sl = 0, rnd = 0;
            int item = sched_item(0, blockIdx.x, gridDim.x, snake);
            int ent_n = item < n_items ? live[1 + base + item / NWP] : 0;
            int e_n = item < n_items ? block_experts[ent_n & 0xFFFFF] : 0;
            float g_n = (GATED && item < n_items) ? gs[e_n] : 0.f;
            for (int j = 0; item < n_items; j++) {
                const int wp = item % NWP;
                const int ent = ent_n, e = e_n;
                const float gsv = g_n;
                const int pm = ent & 0xFFFFF;
                const int nxt = sched_item(j + 1, blockIdx.x, gridDim.x, snake);
                if (nxt < n_items) ent_n = live[1 + base + nxt / NWP];
                int* mt = meta + (j & 1) * 4;
                mt[0] = pm; mt[1] = wp; mt[2] = 0; mt[3] = __float_as_int(gsv);
                const char* xs = xg + (size_t)pm * NKT * XB;
                const char* ws0 = wsf + ((size_t)e * NWT + 2 * wp) * (size_t)NKT * WSB;
                const char* ws1 = ws0 + (size_t)NKT * WSB;
                for (int ks = 0; ks < NKT / 2; ks++) {
                    if (rnd > 0) mbar_wait(mb + NST * 8 + sl * 8, (rnd - 1) & 1);
                    const unsigned st = sbase + sl * SB;
                    const bool rid_tma = !GATED && MODE != 4 && ks == 0;
                    const unsigned ridb = rid_tma ? XNT * 4 : 0;
                    if (rid_tma)
                        bulk_g2s(rbase + (j & 1) * (XNT * 4), sorted_ids + (size_t)pm * XNT, XNT * 4, mb + sl * 8);
                    const int kt = 2 * ks;
                    mbar_expect_tx(mb + sl * 8, 2 * 8192 + 4 * WSB + ridb);
#pragma unroll
                    for (int sub = 0; sub < 2; sub++) {
                        const char* xk = xs + (size_t)(kt + sub) * XB;
                        if (GATED) {
                            bulk_g2s(st + sub * 8192, xk, 8192, mb + sl * 8);
                        } else {
                            bulk_g2s(st + sub * 8192, xk, 4096, mb + sl * 8);
                            bulk_g2s(st + sub * 8192 + 4096, xk + XB / 2, 4096, mb + sl * 8);
                        }
                    }
                    bulk_g2s(st + 16384, ws0 + (size_t)kt * WSB, 2 * WSB, mb + sl * 8);
                    bulk_g2s(st + 16384 + 2 * WSB, ws1 + (size_t)kt * WSB, 2 * WSB, mb + sl * 8);
                    if (++sl == NST) { sl = 0; rnd++; }
                    if (ks == 8 && nxt < n_items) e_n = block_experts[ent_n & 0xFFFFF];
                    if (GATED && ks == 16 && nxt < n_items) g_n = gs[e_n];
                }
                item = nxt;
            }
        }
        return;
    }

    reg_inc<N4_CREGS>();
    const int cw4 = wg - 1;
    Ctx c;
    c.smem = smem;
    c.sbase = sbase;
    c.mb = mb;
    c.mc = 0x1084u;
    c.cw = cw4 & 1;                         // row half of the w-tile (A fragments, scales)
    c.bar = 1 + cw4; c.hf = cw4 & 1; c.woff = (cw4 >> 1) * 2 * WSB;
    c.ctid = c.cw * 128 + (tid & 127);
    c.wtid = tid & 127;
    c.lw = (tid >> 5) & 3;
    c.lane = tid & 31;
    c.r0l = c.cw * 64 + c.lw * 16 + (c.lane >> 2);
    c.r1l = c.r0l + 8;
    c.sfo = 16 * (c.cw * 32 + c.lw * 8 + (c.lane >> 2));
    c.dhi = GATED ? ((1ull << 16) | ((unsigned long long)(1024 >> 4) << 32) | (1ull << 62))
                  : ((1ull << 16) | ((unsigned long long)(512 >> 4) << 32) | (2ull << 62));
    c.epi = ebase + cw4 * (GATED ? N4_EPI1 : EPI2);
    c.sl = 0; c.cph = 0;
    c.rsl = 0;
    const int wtid = c.wtid;
    const int* rid_s = reinterpret_cast<const int*>(smem + (rbase - sbase));
    for (int j = 0, item = sched_item(0, blockIdx.x, gridDim.x, snake); item < n_items;
         j++, item = sched_item(j, blockIdx.x, gridDim.x, snake)) {
        mbar_wait(c.mb + c.sl * 8, c.cph);
        const volatile int* mt = meta + (j & 1) * 4;
        const int pm = mt[0], wt = 2 * mt[1] + (cw4 >> 1);
        const float gsv = __int_as_float(mt[3]);
        const int* rids = rid_s + (j & 1) * XNT;
        float acc[32];
        unsigned bA[16], bB[16];
        if (MODE != 0) {
#pragma unroll
            for (int i = 0; i < 16; i++) { bA[i] = 0x3F803F80u; bB[i] = 0x3F803F80u; }
        }
        item_body<GATED, NST, MODE, 64, 1, 32, 1>(c, acc, bA, bB, pm, wt, gsv, rids, out, NWT, numel);
    }
    if (GATED && wtid == 0) bulk_wait0();
}

}  // namespace pgkw

// ------------------------------------------------------------------ host
static int pg_num_sms() {
    static int n = 0;
    if (!n) n = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    return n;
}

void tiles(torch::Tensor block_experts, torch::Tensor n_padded, torch::Tensor sorted_ids, torch::Tensor live,
           int64_t num_pid_m, int64_t bm, int64_t numel, int64_t wmask) {
    pgk::pg_tiles<<<1, 1024, 0, at::cuda::getCurrentCUDAStream()>>>(
        block_experts.data_ptr<int>(), n_padded.data_ptr<int>(), sorted_ids.data_ptr<int>(), (int)numel,
        (int)num_pid_m, (int)bm, (int)wmask, live.data_ptr<int>());
}

void gather(torch::Tensor x, torch::Tensor xg, torch::Tensor sorted_ids, torch::Tensor live, int64_t numel) {
    TORCH_CHECK(x.size(1) == pgk::NKT * 64 && numel == x.size(0) * 8, "pg gather: K 4096, topk 8");
    const int npm = live.size(0) - 1;
    pgk::pg_gather<3, 8><<<dim3(pgk::NKT / 8, npm), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<char*>(xg.data_ptr()),
        sorted_ids.data_ptr<int>(), live.data_ptr<int>(), (int)numel);
}

static int pg_mc2_max_ctas(const void* fn_mc2, int smem) {
    cudaLaunchConfig_t lcfg = {};
    lcfg.gridDim = dim3((unsigned)(pg_num_sms() & ~1), 1, 1);
    lcfg.blockDim = dim3(384, 1, 1);
    lcfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute lattr[1];
    lattr[0].id = cudaLaunchAttributeClusterDimension;
    lattr[0].val.clusterDim.x = 2;
    lattr[0].val.clusterDim.y = 1;
    lattr[0].val.clusterDim.z = 1;
    lcfg.attrs = lattr;
    lcfg.numAttrs = 1;
    int max_cl = 0;
    if (cudaOccupancyMaxActiveClusters(&max_cl, fn_mc2, &lcfg) == cudaSuccess && max_cl > 0)
        return 2 * max_cl;
    cudaGetLastError();
    return 0;
}

template <int GATED, int NST, int MODE, int WSET, int PAIR64 = 1, int SPL = 0, int B3 = 0, int MCAST = 0>
static void launch(const torch::Tensor& xg, const torch::Tensor& wsf, const float* gs, void* out,
                   const int* sorted_ids, const torch::Tensor& block_experts, const torch::Tensor& live,
                   int numel, int grid, int snake) {
    auto fn = pgk::pg_gemm<GATED, NST, MODE, WSET, PAIR64, SPL, B3, MCAST>;
    constexpr int smem = pgk::smem_bytes<GATED, MODE>(NST);
    static bool set = false;
    static int mc2_ctas = 0;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if constexpr (MCAST) mc2_ctas = pg_mc2_max_ctas((const void*)fn, smem);
        set = true;
    }
    const int NWT = wsf.size(1);
    TORCH_CHECK(wsf.size(2) == pgk::NKT && wsf.size(3) == pgk::WSB, "pg: wsf layout");
    if constexpr (MCAST) {
        TORCH_CHECK((NWT & 1) == 0, "pg mcast: even NWT required");
        const int g = (grid > 0) ? (grid & ~1) : (mc2_ctas > 0 ? mc2_ctas : (pg_num_sms() & ~1));
        cudaLaunchConfig_t lcfg = {};
        lcfg.gridDim = dim3((unsigned)g, 1, 1);
        lcfg.blockDim = dim3(384, 1, 1);
        lcfg.dynamicSmemBytes = (size_t)smem;
        lcfg.stream = at::cuda::getCurrentCUDAStream();
        cudaLaunchAttribute lattr[1];
        lattr[0].id = cudaLaunchAttributeClusterDimension;
        lattr[0].val.clusterDim.x = 2;
        lattr[0].val.clusterDim.y = 1;
        lattr[0].val.clusterDim.z = 1;
        lcfg.attrs = lattr;
        lcfg.numAttrs = 1;
        const cudaError_t err = cudaLaunchKernelEx(&lcfg, fn,
            reinterpret_cast<const char*>(xg.data_ptr()), reinterpret_cast<const char*>(wsf.data_ptr()),
            gs, out, sorted_ids, block_experts.data_ptr<int>(), live.data_ptr<int>(), NWT, numel, snake, 0x1084u);
        TORCH_CHECK(err == cudaSuccess, "pg mcast launch failed: ", cudaGetErrorString(err));
    } else {
        fn<<<grid > 0 ? grid : pg_num_sms(), 384, smem, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const char*>(xg.data_ptr()), reinterpret_cast<const char*>(wsf.data_ptr()),
            gs, out, sorted_ids, block_experts.data_ptr<int>(), live.data_ptr<int>(), NWT, numel, snake, 0x1084u);
    }
}


// pgs (prefill-kernel): the P2 kernel (turn-1 token widths 64 / 128 / 192 / 256), namespace pgkw, no item table
template <int GATED, int NST, int MODE, int WSET, int PAIR64 = 1, int B3 = 0, int MCAST = 0>
static void launch_w(const torch::Tensor& xg, const torch::Tensor& wsf, const float* gs, void* out,
                     const int* sorted_ids, const torch::Tensor& block_experts, const torch::Tensor& live,
                     int numel, int grid, int snake) {
    auto fn = pgkw::pg_gemm<GATED, NST, MODE, WSET, PAIR64, 0, B3, MCAST>;
    constexpr int smem = pgkw::smem_bytes<GATED, MODE>(NST);
    static bool set = false;
    static int mc2_ctas = 0;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        if constexpr (MCAST) mc2_ctas = pg_mc2_max_ctas((const void*)fn, smem);
        set = true;
    }
    const int NWT = wsf.size(1);
    TORCH_CHECK(wsf.size(2) == pgk::NKT && wsf.size(3) == pgk::WSB, "pg: wsf layout");
    if constexpr (MCAST) {
        TORCH_CHECK((NWT & 1) == 0, "pgkw mcast: even NWT required");
        const int g = (grid > 0) ? (grid & ~1) : (mc2_ctas > 0 ? mc2_ctas : (pg_num_sms() & ~1));
        cudaLaunchConfig_t lcfg = {};
        lcfg.gridDim = dim3((unsigned)g, 1, 1);
        lcfg.blockDim = dim3(384, 1, 1);
        lcfg.dynamicSmemBytes = (size_t)smem;
        lcfg.stream = at::cuda::getCurrentCUDAStream();
        cudaLaunchAttribute lattr[1];
        lattr[0].id = cudaLaunchAttributeClusterDimension;
        lattr[0].val.clusterDim.x = 2;
        lattr[0].val.clusterDim.y = 1;
        lattr[0].val.clusterDim.z = 1;
        lcfg.attrs = lattr;
        lcfg.numAttrs = 1;
        const cudaError_t err = cudaLaunchKernelEx(&lcfg, fn,
            reinterpret_cast<const char*>(xg.data_ptr()), reinterpret_cast<const char*>(wsf.data_ptr()),
            gs, out, sorted_ids, block_experts.data_ptr<int>(), live.data_ptr<int>(),
            NWT, numel, snake, (const int*)nullptr, 0, 0x1084u);
        TORCH_CHECK(err == cudaSuccess, "pgkw mcast launch failed: ", cudaGetErrorString(err));
    } else {
        fn<<<grid > 0 ? grid : pg_num_sms(), 384, smem, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const char*>(xg.data_ptr()), reinterpret_cast<const char*>(wsf.data_ptr()),
            gs, out, sorted_ids, block_experts.data_ptr<int>(), live.data_ptr<int>(), NWT, numel, snake, nullptr, 0, 0x1084u);
    }
}

// cfg = WSET*100 + NST*10 + MODE: 350 = the shipped configuration (widths 64/128/256, 5 stages). The probe
// configurations (MODE 1 no-decode, 3 copy-only, 4 no-epilogue; 50 = 256-wide only; 340 / 344 = 4 stages) are
// compiled only with -DPG_PROBES (env PG_PROBES=1): the production build carries two GEMM instantiations.
#ifdef PG_PROBES
#define PG_PROBE_CASES(G, GS, OUTP, SIDS, NUMEL)                                                         \
        case 351: launch<G, 5, 1, 3>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 353: launch<G, 5, 3, 3>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 354: launch<G, 5, 4, 3>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 50:  launch<G, 5, 0, 0>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 340: launch<G, 4, 0, 3>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 344: launch<G, 4, 4, 3>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 1350: launch<G, 5, 0, 3, 0>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 2350: launch<G, 5, 0, 3, 1>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, 1); break;
#else
#define PG_PROBE_CASES(G, GS, OUTP, SIDS, NUMEL)
#endif
#define PG_DISPATCH(G, GS, OUTP, SIDS, NUMEL)                                                            \
    switch (cfg) {                                                                                       \
        case 350: launch<G, 5, 0, 3, 1, 0, 0, 0>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 3500: launch<G, 5, 0, 3, 1, 0, 1, 0>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 3502: launch<G, 5, 0, 3, 1, 0, 1, 1>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        case 21071550: launch_w<G, 5, 0, 2097155, 1, 1, 0>(xg, wsf, GS, OUTP, SIDS, block_experts, live, NUMEL, grid, snake); break;  \
        PG_PROBE_CASES(G, GS, OUTP, SIDS, NUMEL)                                                         \
        default: TORCH_CHECK(false, "pg: unknown cfg ", cfg, " (probe cfgs need PG_PROBES=1)");          \
    }

template <int GATED, int NST, int MODE, int SPL = 0>
static void launch_n4(const torch::Tensor& xg, const torch::Tensor& wsf, const float* gs, void* out,
                      const int* sorted_ids, const torch::Tensor& block_experts, const torch::Tensor& live,
                      int numel, int grid, int snake) {
    auto fn = pgk::pg_n4<GATED, NST, MODE, SPL>;
    constexpr int smem = pgk::n4_smem_bytes<GATED, MODE>(NST);
    static bool set = false;
    if (!set) {
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        set = true;
    }
    const int NWT = wsf.size(1);
    TORCH_CHECK(wsf.size(2) == pgk::NKT && wsf.size(3) == pgk::WSB && NWT % 2 == 0, "pg n4: wsf layout");
    fn<<<grid > 0 ? grid : pg_num_sms(), 640, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const char*>(xg.data_ptr()), reinterpret_cast<const char*>(wsf.data_ptr()),
        gs, out, sorted_ids, block_experts.data_ptr<int>(), live.data_ptr<int>(), NWT, numel, snake);
}

// snake item order for small calls (few items per CTA): tokens = numel / 8 <= pgk_snake_max_t
static int pgk_snake_max_t = 4096;
void set_snake_max_t(int64_t t) { pgk_snake_max_t = (int)t; }
// split (main kernel on the wider blocks + pg_n4 on the 64-wide ones) for calls of <= pgk_split_max_t tokens (cfg 12350)
static int pgk_split_max_t = 4096;
void set_split_max_t(int64_t t) { pgk_split_max_t = (int)t; }

void gg1(torch::Tensor xg, torch::Tensor wsf, torch::Tensor gs, torch::Tensor inter,
         torch::Tensor block_experts, torch::Tensor live, int64_t numel, int64_t cfg, int64_t grid) {
    const int snake = (numel / 8 <= pgk_snake_max_t) ? 1 : 0;
    if (cfg == 11350 || (cfg == 12350 && numel / 8 <= pgk_split_max_t)) {
        launch<1, 5, 0, 3, 1, 1>(xg, wsf, gs.data_ptr<float>(), inter.data_ptr(), nullptr, block_experts, live, 0, grid, snake);
        launch_n4<1, 5, 0, 1>(xg, wsf, gs.data_ptr<float>(), inter.data_ptr(), nullptr, block_experts, live, 0, grid, snake);
        return;
    }
    if (cfg == 12350) cfg = 350;
    PG_DISPATCH(1, gs.data_ptr<float>(), inter.data_ptr(), nullptr, 0)
}

void gg2(torch::Tensor xg, torch::Tensor wsf, torch::Tensor y, torch::Tensor sorted_ids,
         torch::Tensor block_experts, torch::Tensor live, int64_t numel, int64_t cfg, int64_t grid) {
    const int snake = (numel / 8 <= pgk_snake_max_t) ? 1 : 0;
    if (cfg == 11350 || (cfg == 12350 && numel / 8 <= pgk_split_max_t)) {
        launch<0, 5, 0, 3, 1, 1>(xg, wsf, nullptr, y.data_ptr(), sorted_ids.data_ptr<int>(), block_experts, live, (int)numel, grid, snake);
        launch_n4<0, 5, 0, 1>(xg, wsf, nullptr, y.data_ptr(), sorted_ids.data_ptr<int>(), block_experts, live, (int)numel, grid, snake);
        return;
    }
    if (cfg == 12350) cfg = 350;
    PG_DISPATCH(0, nullptr, y.data_ptr(), sorted_ids.data_ptr<int>(), (int)numel)
}

// probe: every live block as a 64-token block, 256-row items on four consumer warpgroups (mode 0 full, 1 no decode)
void gg1n4(torch::Tensor xg, torch::Tensor wsf, torch::Tensor gs, torch::Tensor inter,
           torch::Tensor block_experts, torch::Tensor live, int64_t numel, int64_t mode, int64_t grid) {
    const int snake = (numel / 8 <= pgk_snake_max_t) ? 1 : 0;
    if (mode == 1) launch_n4<1, 5, 1>(xg, wsf, gs.data_ptr<float>(), inter.data_ptr(), nullptr, block_experts, live, 0, grid, snake);
    else launch_n4<1, 5, 0>(xg, wsf, gs.data_ptr<float>(), inter.data_ptr(), nullptr, block_experts, live, 0, grid, snake);
}

void gg2n4(torch::Tensor xg, torch::Tensor wsf, torch::Tensor y, torch::Tensor sorted_ids,
           torch::Tensor block_experts, torch::Tensor live, int64_t numel, int64_t mode, int64_t grid) {
    const int snake = (numel / 8 <= pgk_snake_max_t) ? 1 : 0;
    if (mode == 1) launch_n4<0, 5, 1>(xg, wsf, nullptr, y.data_ptr(), sorted_ids.data_ptr<int>(), block_experts, live, (int)numel, grid, snake);
    else launch_n4<0, 5, 0>(xg, wsf, nullptr, y.data_ptr(), sorted_ids.data_ptr<int>(), block_experts, live, (int)numel, grid, snake);
}
"""

_CUDA_SRC = _CUDA_SRC.replace("@@WGMMA@@", "".join(_wgmma_asm(n) for n in (256, 192, 128, 64)))

_CPP_DECL = (
    "void tiles(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t);\n"
    "void gg1(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);\n"
    "void set_snake_max_t(int64_t);\n"
    "void set_split_max_t(int64_t);\n"
    "void gg2(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);\n"
    "void gather(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t);\n"
    "void gg1n4(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);\n"
    "void gg2n4(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t);\n")


def get_ext():
    global _EXT
    if _EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        _EXT = load_inline(
            name="pgs_wc_pg2_b3_mct4_" + __import__("hashlib").md5(_CUDA_SRC.encode()).hexdigest()[:8] + ("p" if os.environ.get("PG_PROBES", "0") == "1" else ""),
            cpp_sources=_CPP_DECL, cuda_sources=_CUDA_SRC, functions=["tiles", "gg1", "gg2", "gather", "set_snake_max_t", "set_split_max_t", "gg1n4", "gg2n4"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "--ptxas-options=-v",
                               "-gencode=arch=compute_90a,code=sm_90a"]
                              + (["-DPG_PROBES"] if os.environ.get("PG_PROBES", "0") == "1" else []),
            verbose=os.environ.get("PG_VERBOSE", "0") == "1")
    return _EXT


IMG_BF16 = True   # token images and the intermediate are bf16 (callers: sk_nr.pg_moe_norm(..., bf16=True))
CFG1 = int(os.environ.get("PG_CFG1", "350"))
CFG2 = int(os.environ.get("PG_CFG2", "350"))


WMASK = int(os.environ.get("PG_WMASK", "3"))   # width codes emitted by pg_tiles: bit0 64, bit1 128, bit2 192


def live_tiles(ext, block_experts, n_padded, sorted_ids, numel, block_m=256, wmask=None):
    """[num_pid_m + 1] int32: live[0] = #live blocks (local expert, inside n_padded), live[1 + i] = pid_m | wcode << 20
    (block wgmma width n = 64 * (wcode + 1), the smallest allowed width covering the block's valid prefix; widest
    class first)."""
    live = torch.empty((block_experts.shape[0] + 1,), dtype=torch.int32, device=block_experts.device)
    ext.tiles(block_experts, n_padded, sorted_ids, live, block_experts.shape[0], block_m, numel,
              WMASK if wmask is None else wmask)
    return live


def run_gg1(ext, xg_t, wsf13, gs13, block_experts, live, num_pid_m, numel, cfg=None, grid=0):
    inter_t = torch.empty((num_pid_m * 64 * 256 * 64,), dtype=torch.bfloat16, device=xg_t.device)
    ext.gg1(xg_t, wsf13, gs13, inter_t, block_experts, live, numel, CFG1 if cfg is None else cfg, grid)
    return inter_t


def run_gg2(ext, inter_t, wsf2, y, sorted_ids, block_experts, live, numel, cfg=None, grid=0):
    ext.gg2(inter_t, wsf2, y, sorted_ids, block_experts, live, numel, CFG2 if cfg is None else cfg, grid)
    return y


def grouped_moe(ext_pg, x, aligned, wsf13, gs13, wsf2):
    """First-turn grouped MoE up to the post-expert norm: y bf16 [T*8, 4096] (rows of non-local routes unwritten).
    aligned = moe_align_block_size(local_ids, 256, n_experts) + (256,). Token images / inter are pg's own
    128B-swizzled layout (pg gather), so the shipped xg_gather is not used."""
    sorted_ids, block_experts, n_padded, block_m = aligned
    assert block_m == 256
    T = x.shape[0]
    numel = T * 8
    npm = block_experts.shape[0]
    live = live_tiles(ext_pg, block_experts, n_padded, sorted_ids, numel)
    xg_t = torch.empty((npm * 64 * 256 * 64,), dtype=torch.bfloat16, device=x.device)
    ext_pg.gather(x, xg_t, sorted_ids, live, numel)
    inter_t = run_gg1(ext_pg, xg_t, wsf13, gs13, block_experts, live, npm, numel)
    y = torch.empty((numel, 4096), dtype=torch.bfloat16, device=x.device)
    return run_gg2(ext_pg, inter_t, wsf2, y, sorted_ids, block_experts, live, numel)


def unswizzle(img, npm):
    """pg token images [npm*64*256*64] fp16 (SW128 rows) -> [npm, 64 kt, 8 kc, 256 t, 8] (wg layout)."""
    v = img.view(npm, 64, 256, 8, 8)                      # [pm, kt, t, physical chunk, 8]
    t = torch.arange(256, device=img.device).view(256, 1)
    phys = torch.arange(8, device=img.device).view(1, 8) ^ (t & 7)   # logical chunk kc of row t sits at kc ^ (t & 7)
    return v[:, :, t, phys].permute(0, 1, 3, 2, 4)        # [pm, kt, kc, t, 8]


def unswizzle_inter(img, npm):
    """pg inter images [npm*64*256*64] fp16 (2 SW64 half-tiles per k-tile) -> [npm, 64 kt, 8 kc, 256 t, 8]."""
    v = img.view(npm, 64, 2, 256, 4, 8)                   # [pm, kt, half, t, physical chunk, 8]
    t = torch.arange(256, device=img.device).view(256, 1)
    phys = torch.arange(4, device=img.device).view(1, 4) ^ ((t >> 1) & 3)
    u = v[:, :, :, t, phys]                               # [pm, kt, half, t, chunk, 8]
    return u.permute(0, 1, 2, 4, 3, 5).reshape(npm, 64, 8, 256, 8)


# ------------------------------------------------------------------ offline packer (prepare-time, pure reordering)

# v7 placement of the 8 codes of a weight word (see dq8r): magnitude bits at MAG[s] .. MAG[s] + 2, sign at SGN[s]
_MAG = (6, 0, 3, 11, 22, 16, 19, 27)    # bf16 placement (see dq8r)
_SGN = (15, 9, 10, 14, 31, 25, 26, 30)
_B3_BITS = (
    (6, 7, 8, 15),
    (28, 29, 30, 5),
    (25, 26, 27, 2),
    (4, 0, 1, 3),
    (22, 23, 24, 31),
    (12, 13, 14, 21),
    (9, 10, 11, 18),
    (20, 16, 17, 19),
)


def pack_wsf(w_u8: torch.Tensor, sf_u8: torch.Tensor, gated: bool, b3: bool = False):
    """e2m1 codes permuted into the wgmma m64k16 A-fragment order of the 256 consumer threads (gated: row r = gate
    feature f, row r+8 = up of the same f; the v3 / wg12 order) with each 32-bit word's 8 codes at the v7 bit
    positions (_MAG / _SGN: 4 bits per weight, same values), merged with the e4m3 scale bytes into one contiguous
    4608 B block per (expert, w-tile, k-tile); the scales are stored as (row r, row r + 8) pairs per k16 step in the
    order the consumer threads read them (8 B per thread pair of rows).
    w_u8 [E, R, K/2] uint8, sf_u8 [E, R, K/16] uint8 -> [E, R/128, K/64, 4608] uint8."""
    E, R, KB = w_u8.shape
    K = 2 * KB
    dev = w_u8.device
    NWT, NKT = R // 128, K // 64
    half = R // 2
    tid = torch.arange(256, device=dev)
    wg_, lw, l = tid >> 7, (tid >> 5) & 3, tid & 31
    g, t = l >> 2, l & 3
    if gated:
        f = wg_ * 32 + 8 * lw + g
        r0_base, r1_base, f_mult = f, half + f, 64
    else:
        r0 = wg_ * 64 + 16 * lw + g
        r0_base, r1_base, f_mult = r0, r0 + 8, 128
    kt_i = torch.arange(NKT, device=dev).view(NKT, 1, 1)
    q_i = torch.arange(4, device=dev).view(1, 1, 4)
    kb = kt_i * 64 + q_i * 16 + 2 * t.view(1, 256, 1)
    r0e = r0_base.view(1, 256, 1).expand(NKT, 256, 4)
    r1e = r1_base.view(1, 256, 1).expand(NKT, 256, 4)
    rows = torch.stack([r0e, r1e, r0e, r1e, r0e, r1e, r0e, r1e], dim=-1)
    ks = torch.stack([kb, kb, kb + 8, kb + 8, kb + 1, kb + 1, kb + 9, kb + 9], dim=-1)
    wt_i = torch.arange(NWT, device=dev).view(NWT, 1, 1, 1, 1)
    rows = rows.view(1, NKT, 256, 4, 8) + wt_i * f_mult
    ks = ks.view(1, NKT, 256, 4, 8).expand(NWT, NKT, 256, 4, 8)
    bidx = (rows.long() * KB + (ks >> 1)).reshape(-1, 8)
    shift = ((ks & 1) * 4).to(torch.uint8).reshape(-1, 8)
    wm = torch.empty((E, NWT, NKT, 256, 16), dtype=torch.uint8, device=dev)
    for e in range(E):
        nib = (w_u8[e].reshape(-1)[bidx] >> shift) & 0xF
        u32 = torch.zeros(bidx.shape[0], dtype=torch.int32, device=dev)
        if b3:
            for s, (b0, b1, b2, b3_) in enumerate(_B3_BITS):
                c = nib[:, s].to(torch.int32)
                u32 |= ((c & 1) << b0) | (((c >> 1) & 1) << b1) | (((c >> 2) & 1) << b2) | (((c >> 3) & 1) << b3_)
        else:
            for s in range(8):
                c = nib[:, s].to(torch.int32)
                u32 |= ((c & 7) << _MAG[s]) | ((c >> 3) << _SGN[s])
        wm[e] = u32.view(torch.uint8).view(NWT, NKT, 256, 16)
    del bidx, shift
    lr = torch.arange(128, device=dev)
    wgr, m = lr // 64, lr % 64
    lwr, gm = m >> 4, m & 15
    gr, hr = gm & 7, gm >> 3
    wt_r = torch.arange(NWT, device=dev).view(NWT, 1)
    if gated:
        fr = wgr * 32 + 8 * lwr + gr
        src_r = torch.where(hr.bool(), half + fr, fr).view(1, -1) + wt_r * 64
    else:
        rr = wgr * 64 + 16 * lwr + gr + 8 * hr
        src_r = rr.view(1, -1) + wt_r * 128
    sfp = (sf_u8[:, src_r.reshape(-1), :].view(E, NWT, 128, NKT, 4)
           .permute(0, 1, 3, 2, 4).contiguous())                     # [E, NWT, NKT, local row, q]
    # local row = 64 wg + 16 lw + 8 h + g (h = 0: the thread's row r0, 1: r0 + 8) -> pair (32 wg + 8 lw + g), value
    # 2q + h, stored as bf16 * 2^118 (exact: e4m3 needs 4 significant bits; 448 * 2^118 < bf16 max)
    sfp = (sfp.view(E, NWT, NKT, 2, 4, 2, 8, 4).permute(0, 1, 2, 3, 4, 6, 7, 5).contiguous())
    sbf = (sfp.view(torch.float8_e4m3fn).float() * 2.0 ** 118).to(torch.bfloat16)
    return torch.cat([wm.view(E, NWT, NKT, 4096), sbf.view(torch.uint8).reshape(E, NWT, NKT, 1024)],
                     dim=-1).contiguous()
''', 'pg_kernel_inline', 'exec'), _pg_ns)
pg_kernel = _types.SimpleNamespace(**_pg_ns)


# ---------------------------------------------------------------- prefill-gemm: tiny-expert hook (pg_rdm + pg_hook)
_pgrdm_ns = {}
exec(compile(r'''"""prefill-gemm (wave-12): rdm kernels of v18_rd9c_single.py (md5 29b48685), lines 165-2193, verbatim (pg_mk_rdm.py)."""
import torch

# ===================== rdm: register-direct NVFP4 MoE path (rdm_kernel.py) =====================
# W streamed by ld.global.nc straight into mma.sync m16n8k16 A-fragment registers (no smem
# staging), e2m1 decoded in registers by a prepare-time bit shuffle (bf16 path: 5 LOP3 +
# 2 SHF + 1 IMAD per 8 values, bf16 = value*2^-126 exact; the block scale as an exact
# E5M3 code, one per lane per k64 chunk thanks to a k-permuted packing that also lets the
# MMA read activations as natural bf16 rows; activations stay bf16 end to end),
# stream-K balanced warps with self-cleaning
# fp32 partial buffers. See LOG.md '## rdm register-direct family'.
NKC = 64

RDM_COMMON = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

#define DINL __device__ __forceinline__
constexpr int NKC = 64;

DINL uint4 ldw(const uint4* p) {          // streaming weight load: no L1 allocation
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DINL uint4 ldw_ef(const uint4* p, unsigned long long pol) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
    return v;
}
DINL uint4 ldb(const uint4* p) {          // activation fragments: L1-cached
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DINL void red4(float* p, const float v[4]) {     // vector fp32 reduction (sm_90)
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]) : "memory");
}
DINL void l2pf(const void* p, unsigned bytes) {   // bulk L2 prefetch (sm_90), no destination
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p), "r"(bytes) : "memory");
}
DINL uint2 ldb64(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
template <int BSRC>
DINL uint4 ldbx(const uint4* p) {        // B fragments: smem image (BSRC 1) or L1-cached global
    if (BSRC == 1) return *p;
    return ldb(p);
}
DINL unsigned u4c(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

struct Mul { unsigned m1, m4, m5, m8, m9, m12, mc, md; };


// one u32 of packed codes -> the 4 m16n8k16 A registers (fp16x2 = value * 2^-14, unscaled):
// reg0 (R0,k0..k0+1)  reg1 (R1,k0..)  reg2 (R0,k0+8..)  reg3 (R1,k0+8..)
// DQ: 0 v15 nibble order + constant shifts | 1 v15 order + opaque IMAD multipliers |
//     2 bit-shuffled layout, 6 LOP3 + 3 IMAD
template <int DQ>
DINL void dqA(unsigned t, unsigned r[4], const Mul& m) {
    if (DQ == 3) {
    // bf16 (em -> bits 6..8 / 22..24, sign -> 15 / 31 => bf16 = value * 2^-126, exact): reg0 in place,
    // reg1 / reg2 = rotations by 10 / 13, reg3 = three disjoint shifted copies (2, 7, 12) of the
    // masked bits placed by one IMAD (m.mc = 0x1084): 5 LOP3 + 2 SHF + 1 IMAD
    r[0] = t & 0x81C081C0u;
    r[1] = __funnelshift_l(t, t, 10) & 0x81C081C0u;
    r[2] = __funnelshift_l(t, t, 13) & 0x81C081C0u;
    r[3] = ((t & 0x001B001Bu) * m.mc) & 0x81C081C0u;
    } else if (DQ == 2) {
    // bit-shuffled layout: reg0 bits in place, reg1 = <<3, reg2/reg3 = two disjoint shifted
    // copies placed by one IMAD each (no carry reaches a kept bit)
    r[0] = t & 0x8E008E00u;
    r[1] = (t * m.m8) & 0x8E008E00u;
    r[2] = ((t & 0x20072007u) * m.mc) & 0x8E008E00u;
    r[3] = ((t & 0x40384038u) * m.md) & 0x8E008E00u;
    } else {
        unsigned d0, d1, d2;
        if (DQ == 0) {
            d0 = ((t << 9) & 0x0E000E00u) | ((t << 12) & 0x80008000u);
            d1 = ((t << 5) & 0x0E000E00u) | ((t << 8)  & 0x80008000u);
            d2 = ((t << 1) & 0x0E000E00u) | ((t << 4)  & 0x80008000u);
        } else {
            d0 = ((t * m.m9) & 0x0E000E00u) | ((t * m.m12) & 0x80008000u);
            d1 = ((t * m.m5) & 0x0E000E00u) | ((t * m.m8)  & 0x80008000u);
            d2 = ((t * m.m1) & 0x0E000E00u) | ((t * m.m4)  & 0x80008000u);
        }
        r[0] = d0; r[1] = d2; r[2] = d1;
        r[3] = ((t >> 3) & 0x0E000E00u) | (t & 0x80008000u);
    }
}

DINL unsigned sfcvt(unsigned short v) {   // 2 x e4m3 -> fp16x2 (exact)
    unsigned r;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(r) : "h"(v));
    return r;
}
DINL unsigned hmul2u(unsigned a, unsigned b) {
    __half2 r = __hmul2(*reinterpret_cast<__half2*>(&a), *reinterpret_cast<__half2*>(&b));
    return *reinterpret_cast<unsigned*>(&r);
}
DINL unsigned hlo2(unsigned s) {          // (lo, lo): folds into the HMUL2 operand swizzle
    __half2 h = __low2half2(*reinterpret_cast<__half2*>(&s));
    return *reinterpret_cast<unsigned*>(&h);
}
DINL unsigned hhi2(unsigned s) {
    __half2 h = __high2half2(*reinterpret_cast<__half2*>(&s));
    return *reinterpret_cast<unsigned*>(&h);
}

DINL void mma16816(float c[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                   unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DINL void mma16816bf(float c[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                     unsigned b0, unsigned b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
DINL unsigned bmul2u(unsigned a, unsigned b) {
    __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), *reinterpret_cast<__nv_bfloat162*>(&b));
    return *reinterpret_cast<unsigned*>(&r);
}
DINL unsigned blo2(unsigned s) {
    __nv_bfloat162 h = __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s));
    return *reinterpret_cast<unsigned*>(&h);
}
DINL unsigned bhi2(unsigned s) {
    __nv_bfloat162 h = __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&s));
    return *reinterpret_cast<unsigned*>(&h);
}
// E5M3 scale codes -> bf16x2 (s * 2^119): the even pair sits at bits 4..11 / 20..27, the odd pair
// rotated right by 8
DINL unsigned sfbf(unsigned w, int odd) {
    const unsigned v = odd ? __funnelshift_l(w, w, 8) : w;
    return (v & 0x0FF00FF0u) | 0x70007000u;
}
DINL int ld_acq(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
DINL unsigned ldw32(const unsigned* p) {
    unsigned v;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}
DINL unsigned ldw32_ef(const unsigned* p, unsigned long long pol) {
    unsigned v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(p), "l"(pol));
    return v;
}

"""

_EM2 = ((9, 25), (6, 22), (0, 16), (3, 19))

_SG2 = ((15, 31), (12, 28), (13, 29), (14, 30))

def rd_pack_codes(w_u8, MT, dq=2):
    """w_u8 [E, R, 2048] uint8 (lo nibble = even k) -> [E, R/(16 MT), 64, MT, 32, 16] uint8."""
    E, R, KB = w_u8.shape
    assert KB == 2048 and R % (16 * MT) == 0
    TGS = R // (16 * MT)
    out = torch.empty((E, TGS, NKC, MT, 32, 16), dtype=torch.uint8, device=w_u8.device)
    for e in range(E):
        w = w_u8[e]
        nib = torch.stack((w & 0xF, w >> 4), dim=-1).view(R, 4096)
        # rows: [TGS, MT, h, g]; k: [kc, b, q, c, l]
        v = nib.view(TGS, MT, 2, 8, NKC, 4, 2, 4, 2)
        if dq == 2:
            # -> [TGS, kc, MT, g, c, b, q, h, l]: reg r = q*2 + h, half l
            v = v.permute(0, 4, 1, 3, 7, 5, 6, 2, 8).reshape(TGS, NKC, MT, 32, 4, 4, 2).to(torch.int32)
            u = torch.zeros((TGS, NKC, MT, 32, 4), dtype=torch.int32, device=w_u8.device)
            for r in range(4):
                for l in range(2):
                    n = v[..., r, l]
                    u |= (n & 7) << _EM2[r][l]
                    u |= ((n >> 3) & 1) << _SG2[r][l]
            out[e] = u.view(torch.uint8).view(TGS, NKC, MT, 32, 16)
        else:
            # -> [TGS, kc, MT, g, c, b, l, h, q]  (nibble j = l*4 + h*2 + q)
            v = v.permute(0, 4, 1, 3, 7, 5, 8, 2, 6).reshape(TGS, NKC, MT, 32, 4, 4, 2)
            out[e] = (v[..., 0] | (v[..., 1] << 4)).reshape(TGS, NKC, MT, 32, 16)
    return out

def rd_pack_sf(sf_u8, MT):
    """sf_u8 [E, R, 256] uint8 -> [E, TGS, 32, MT, 8, 16] uint8 ([chunk c][step b][R0/R1])."""
    E, R, KG = sf_u8.shape
    assert KG == 256
    TGS = R // (16 * MT)
    v = sf_u8.view(E, TGS, MT, 2, 8, 32, 2, 4)          # e, tg, mt, h, g, kc2, c, b
    return v.permute(0, 1, 5, 2, 4, 6, 7, 3).contiguous()

_B3 = (((6, 7, 8, 15), (22, 23, 24, 31)),
       ((28, 29, 30, 5), (12, 13, 14, 21)),
       ((25, 26, 27, 2), (9, 10, 11, 18)),
       ((4, 0, 1, 3), (20, 16, 17, 19)))

def _bitpack(v, dq):
    """v [..., 4 r, 2 l] int32 nibbles -> [...] int32 fragment words (DQ=2 or DQ=3 bit layout)."""
    u = torch.zeros(v.shape[:-2], dtype=torch.int32, device=v.device)
    for r in range(4):
        for l in range(2):
            n = v[..., r, l]
            if dq == 3:
                for i, pos in enumerate(_B3[r][l]):
                    u |= ((n >> i) & 1) << pos
            else:
                u |= (n & 7) << _EM2[r][l]
                u |= ((n >> 3) & 1) << _SG2[r][l]
    return u

def rd_pack_codes_k(w_u8, MT, dq=3):
    """k-permuted packing: chunk kc, lane (g, c), step b, reg r = q*2 + h, half l holds
    W[tile*16 + h*8 + g][kc*64 + 16c + 4b + 2q + l] -> [E, R/(16 MT), 64, MT, 32, 16] uint8."""
    E, R, KB = w_u8.shape
    assert KB == 2048 and R % (16 * MT) == 0
    TGS = R // (16 * MT)
    out = torch.empty((E, TGS, NKC, MT, 32, 16), dtype=torch.uint8, device=w_u8.device)
    for e in range(E):
        w = w_u8[e]
        nib = torch.stack((w & 0xF, w >> 4), dim=-1).view(R, 4096)
        v = nib.view(TGS, MT, 2, 8, NKC, 4, 4, 2, 2)              # tg, mt, h, g, kc, c, b, q, l
        v = v.permute(0, 4, 1, 3, 5, 6, 7, 2, 8).reshape(TGS, NKC, MT, 32, 4, 4, 2).to(torch.int32)
        out[e] = _bitpack(v, dq).view(torch.uint8).view(TGS, NKC, MT, 32, 16)
    return out

def _e5m3(sf_u8):
    """positive e4m3 bytes -> E5M3 codes ((e + 22) << 3) | f for s = 2^e * (1 + f/8) (bf16 = s * 2^119)."""
    s = sf_u8.view(torch.float8_e4m3fn).float()
    m, ex = torch.frexp(s)
    f = ((m * 2 - 1) * 8).round().to(torch.int32)
    return ((ex.to(torch.int32) + 21) << 3) | f

def rd_pack_sf_k(sf_u8, MT, dq=3):
    """k-permuted scales -> [E, TGS, 32 kc2, MT, 32 lanes] x 4 B: lane (g, c) holds the (R0, R1)
    scales of block c for chunks 2j and 2j+1. dq 2: e4m3 bytes [R0 e, R1 e, R0 o, R1 o] (uint8);
    dq 3: E5M3 codes, even pair at bits 4..11 / 20..27, odd pair rotated right by 8 (int32)."""
    E, R, KG = sf_u8.shape
    assert KG == 256
    TGS = R // (16 * MT)
    v = sf_u8.view(E, TGS, MT, 2, 8, 32, 2, 4)                  # e, tg, mt, h, g, kc2, par, c
    v = v.permute(0, 1, 5, 2, 4, 7, 6, 3).contiguous()         # e, tg, kc2, mt, g, c, par, h
    if dq != 3:
        return v.view(E, TGS, 32, MT, 32, 4)
    cd = _e5m3(v)
    a = (cd[..., 0, 0] << 4) | (cd[..., 0, 1] << 20)
    b = (cd[..., 1, 0] << 4) | (cd[..., 1, 1] << 20)
    b = ((b >> 8) & 0x00FFFFFF) | (b << 24)
    return (a | b).view(E, TGS, 32, MT, 32)

RDM_PIPE_SRC = RDM_COMMON + r"""
#include <cuda_bf16.h>
#include <type_traits>

constexpr int HD = 4096;
constexpr int ELMAX = 32;        // local experts per GPU
constexpr int ACTMAX = 192;      // act entries: an expert's routes are split in passes of <= TPP tokens
// meta: n_act | act_e | act_cnt | act_off | act_cw (stream-K unit cost) | act_cpw (cost prefix, n_act+1)
constexpr int META_N = 2 + 5 * ACTMAX;
// hot class (rk0 hot_min > 0): experts with >= hot_min routes get no act entries but one hot row:
// meta[META_N] = n_hot | hot_e[HMAX] | hot_cnt[HMAX] | hot_off[HMAX] (first slot)
constexpr int HMAX = ELMAX;
constexpr int META_H = META_N + 1 + 3 * HMAX;
// fused kernel readiness counters: meta[META_H + a] = finished gate/up items of act entry a
constexpr int META_T = META_H + ACTMAX;


// Routing tables of one call, computed by one CTA of NTHR threads into shared memory: sm[0..META_H) (act
// entries + stream-K cost prefix + hot rows, layout as in global meta) and stos[slot] = token. Slots are
// assigned deterministically (route order within each expert: warp match + per-warp counts), so every
// CTA of every kernel that recomputes the tables gets identical ones. sor (optional, global) receives
// slot_of_route. Ends with a __syncthreads.
template <int NTHR>
DINL void route_cta(const int* __restrict__ ids, int n_routes, int TK, int ls, int lc, int tpp, int cwp,
                    int hot_min, int* sm, int* stos, int* sor) {
    constexpr int NWR = NTHR / 32;
    __shared__ int rcnt[ELMAX], roff[ELMAX], rbase[ELMAX];
    __shared__ int wcnt[NWR][ELMAX];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    if (tid < ELMAX) rcnt[tid] = 0;
    __syncthreads();
    for (int r = tid; r < n_routes; r += NTHR) {
        const int e = ids[r] - ls;
        if (e >= 0 && e < lc) atomicAdd(&rcnt[e], 1);
    }
    __syncthreads();
    if (tid < 32) {                        // warp 0, lane = local expert: scans, no serial loop
        const int e = tid;
        const int ce = (e < lc) ? rcnt[e] : 0;
        const bool hot = hot_min > 0 && ce >= hot_min;
        const int np = hot ? 0 : (ce + tpp - 1) / tpp;
        int wsum = 0;
        for (int p = 0; p < np; p++) {
            const int nt = (min(tpp, ce - p * tpp) + 7) >> 3;
            wsum += (cwp >> ((nt <= 1) ? 0 : (nt == 2) ? 10 : 20)) & 1023;
        }
        int cs = ce, ns = np, ws = wsum, hs = hot ? 1 : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int a1 = __shfl_up_sync(0xffffffffu, cs, o);
            const int a2 = __shfl_up_sync(0xffffffffu, ns, o);
            const int a3 = __shfl_up_sync(0xffffffffu, ws, o);
            const int a4 = __shfl_up_sync(0xffffffffu, hs, o);
            if (tid >= o) { cs += a1; ns += a2; ws += a3; hs += a4; }
        }
        roff[e] = cs - ce;
        rbase[e] = cs - ce;
        if (hot) {
            sm[META_N + 1 + (hs - 1)] = ls + e;
            sm[META_N + 1 + HMAX + (hs - 1)] = ce;
            sm[META_N + 1 + 2 * HMAX + (hs - 1)] = cs - ce;
        }
        const int nh = __shfl_sync(0xffffffffu, hs, 31);
        if (tid == 0) sm[META_N] = nh;
        int a = ns - np, wrun = ws - wsum;
        for (int p = 0; p < np && a < ACTMAX; p++, a++) {
            const int cp_ = min(tpp, ce - p * tpp);
            const int ntp = (cp_ + 7) >> 3;
            const int w = (cwp >> ((ntp <= 1) ? 0 : (ntp == 2) ? 10 : 20)) & 1023;
            sm[1 + a] = ls + e;
            sm[1 + ACTMAX + a] = cp_;
            sm[1 + 2 * ACTMAX + a] = cs - ce + p * tpp;
            sm[1 + 3 * ACTMAX + a] = w;
            sm[1 + 4 * ACTMAX + a] = wrun;
            wrun += w;
        }
        const int na = min(__shfl_sync(0xffffffffu, ns, 31), ACTMAX);
        const int wt = __shfl_sync(0xffffffffu, ws, 31);
        if (tid == 0) { sm[0] = na; sm[1 + 4 * ACTMAX + na] = wt; }
    }
    __syncthreads();
    for (int r0 = 0; r0 < n_routes; r0 += NTHR) {
        const int r = r0 + tid;
        int e = -1;
        if (r < n_routes) {
            const int v = ids[r] - ls;
            if (v >= 0 && v < lc) e = v;
        }
        const unsigned m = __match_any_sync(0xffffffffu, e);
        const int lr = __popc(m & ((1u << lane) - 1u));
        for (int i = tid; i < NWR * ELMAX; i += NTHR) (&wcnt[0][0])[i] = 0;
        __syncthreads();
        if (e >= 0 && lr == 0) wcnt[wid][e] = __popc(m);
        __syncthreads();
        int slot = -1;
        if (e >= 0) {
            int pre = rbase[e] + lr;
            for (int w = 0; w < wid; w++) pre += wcnt[w][e];
            slot = pre;
            stos[slot] = r / TK;
        }
        if (sor != nullptr && r < n_routes) sor[r] = slot;
        __syncthreads();
        if (tid < ELMAX) {
            int t = 0;
            for (int w = 0; w < NWR; w++) t += wcnt[w][tid];
            rbase[tid] += t;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) rk0_kernel(
    const int* __restrict__ ids, const __nv_bfloat16* __restrict__ x, __half* __restrict__ xbt,
    int* __restrict__ meta, int* __restrict__ tok_of_slot, int* __restrict__ slot_of_route,
    float* __restrict__ ssq, int n_routes, int TK, int ls, int lc, int M, int tpp, int cwp, int hot_min) {
    const int tid = threadIdx.x;
    asm volatile("griddepcontrol.launch_dependents;");   // rg<1> may launch now; it waits for us
    if (blockIdx.x == 0) {
        __shared__ int cnt[ELMAX], off[ELMAX], fill[ELMAX];
        for (int i = tid; i < ACTMAX; i += 256) meta[META_H + i] = 0;
        if (tid < ELMAX) { cnt[tid] = 0; fill[tid] = 0; }
        __syncthreads();
        for (int r = tid; r < n_routes; r += 256) {
            const int e = ids[r] - ls;
            if (e >= 0 && e < lc) atomicAdd(&cnt[e], 1);
        }
        __syncthreads();
        if (tid < 32) {                    // warp 0, lane = local expert: scans, no serial loop
            const int e = tid;
            const int ce = (e < lc) ? cnt[e] : 0;
            const bool hot = hot_min > 0 && ce >= hot_min;
            const int np = hot ? 0 : (ce + tpp - 1) / tpp;
            int wsum = 0;                  // this expert's stream-K cost (sum over its passes)
            for (int p = 0; p < np; p++) {
                const int nt = (min(tpp, ce - p * tpp) + 7) >> 3;
                wsum += (cwp >> ((nt <= 1) ? 0 : (nt == 2) ? 10 : 20)) & 1023;
            }
            int cs = ce, ns = np, ws = wsum, hs = hot ? 1 : 0;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int a1 = __shfl_up_sync(0xffffffffu, cs, o);
                const int a2 = __shfl_up_sync(0xffffffffu, ns, o);
                const int a3 = __shfl_up_sync(0xffffffffu, ws, o);
                const int a4 = __shfl_up_sync(0xffffffffu, hs, o);
                if (tid >= o) { cs += a1; ns += a2; ws += a3; hs += a4; }
            }
            if (e < ELMAX) off[e] = cs - ce;
            if (hot) {
                meta[META_N + 1 + (hs - 1)] = ls + e;
                meta[META_N + 1 + HMAX + (hs - 1)] = ce;
                meta[META_N + 1 + 2 * HMAX + (hs - 1)] = cs - ce;
            }
            const int nh = __shfl_sync(0xffffffffu, hs, 31);
            if (tid == 0) meta[META_N] = nh;
            int a = ns - np, wrun = ws - wsum;
            for (int p = 0; p < np && a < ACTMAX; p++, a++) {
                const int cp_ = min(tpp, ce - p * tpp);
                const int ntp = (cp_ + 7) >> 3;
                const int w = (cwp >> ((ntp <= 1) ? 0 : (ntp == 2) ? 10 : 20)) & 1023;
                meta[1 + a] = ls + e;
                meta[1 + ACTMAX + a] = cp_;
                meta[1 + 2 * ACTMAX + a] = cs - ce + p * tpp;
                meta[1 + 3 * ACTMAX + a] = w;
                meta[1 + 4 * ACTMAX + a] = wrun;
                wrun += w;
            }
            const int na = min(__shfl_sync(0xffffffffu, ns, 31), ACTMAX);
            const int wt = __shfl_sync(0xffffffffu, ws, 31);
            if (tid == 0) { meta[0] = na; meta[1 + 4 * ACTMAX + na] = wt; }
        }
        __syncthreads();
        for (int r = tid; r < n_routes; r += 256) {
            const int e = ids[r] - ls;
            int slot = -1;
            if (e >= 0 && e < lc) {
                slot = off[e] + atomicAdd(&fill[e], 1);
                tok_of_slot[slot] = r / TK;
            }
            slot_of_route[r] = slot;
        }
        for (int s = tid; s < n_routes; s += 256) ssq[s] = 0.f;
    } else {
        // x row -> B-fragment row: [kc 64][c 4][b 4][r 2][l 2] fp16, k = kc*64+b*16+r*8+c*2+l
        const int i = (blockIdx.x - 1) * 256 + tid;     // (token, kc, c, bh)
        if (i < M * 512) {
            const int token = i >> 9, kc = (i >> 3) & 63, c = (i >> 1) & 3, bh = i & 1;
            const __nv_bfloat16* xr = x + (size_t)token * HD + kc * 64 + c * 2;
            __align__(16) __half2 o[4];
#pragma unroll
            for (int bb = 0; bb < 2; bb++)
#pragma unroll
                for (int r = 0; r < 2; r++) {
                    const __nv_bfloat162 v =
                        *reinterpret_cast<const __nv_bfloat162*>(xr + (2 * bh + bb) * 16 + r * 8);
                    o[bb * 2 + r] = __float22half2_rn(__bfloat1622float2(v));
                }
            *reinterpret_cast<uint4*>(xbt + (size_t)token * HD + kc * 64 + c * 16 + bh * 8) =
                *reinterpret_cast<uint4*>(o);
        }
    }
}

// KIND 1: gate/up GEMM (W13 tiles = 8 gate + 8 up rows), B = xbt rows by token, epilogue
//         silu(g)*u -> dst (GEMM2 B rows by slot). KIND 2: down GEMM, B = dst1 rows by slot,
//         epilogue z = y*gs*(1+w) -> dst (z rows by slot, fp16) + per-slot sum of squares.
// rg_body: one GEMM phase after the meta table is in shared memory (sm). FUSE: 0 standalone kernel |
// 1 gate/up phase of the fused kernel (publishes its CTA item range in sci) | 2 down phase of the fused
// kernel (before an act entry's first B row: waits until done[a] counts all of its gate/up items).
template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int FUSE,
          int BPF, int WD = 0>
DINL void rg_body(
    const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ tok_of_slot,
    const __half* __restrict__ bsrc, __half* __restrict__ dst, float* __restrict__ part,
    int* __restrict__ tcnt, float* __restrict__ ssq, const Mul& mul, int cwp,
    const __half* __restrict__ zrow, const int* sm, float* skp, int* su0, int* su1, int* sci,
    const int* done, __nv_bfloat16* zf2_s = nullptr) {
    // cwp: stream-K unit cost by n8-tile count, packed (1 tile) | (2 tiles) << 10 | (3-4 tiles) << 20
    constexpr int TG = (KIND == 1 ? 512 : 256) / MT;   // tile groups per expert (power of 2)
    constexpr int CSTR = MT * 32, SSTR = MT * 8;
    constexpr int ISTR_C = NKC * CSTR, ISTR_S = (NKC / 2) * SSTR;
    // BF: bf16 path (k-permuted DQ=3 codes, one E5M3 scale word per lane per chunk pair,
    // natural bf16 B rows, mma.bf16, products = w * 2^-7)
    constexpr int SSTR32 = MT * 32, ISTR_S32 = (NKC / 2) * SSTR32;
    constexpr float GSF = BF ? 128.f : 16384.f;
    const unsigned* sfs32 = reinterpret_cast<const unsigned*>(sfs);
    constexpr int GPE = TG * (NKC / PD);               // PD-groups per expert
    static_assert(PD % 2 == 0 && NKC % PD == 0, "PD");
    const int n_act = sm[0];
    const int* cw = sm + 1 + 3 * ACTMAX;      // stream-K unit cost per act entry (from rk0)
    const int* cpw = sm + 1 + 4 * ACTMAX;     // its prefix (n_act + 1 entries)
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    const long long nwt = (long long)gridDim.x * NW;
    const long long gw = (long long)blockIdx.x * NW + wid;
    // cost-weighted stream-K over PD-groups: warp w owns cost [C*w/nwt, C*(w+1)/nwt);
    // a cost point x maps to group a*GPE + ceil((x - cpw[a]*GPE) / cw[a]) (a = entry holding x)
    const long long C = (long long)cpw[n_act] * GPE;
    auto grp_of_cost = [&](long long x) -> int {
        if (x >= C) return n_act * GPE;
        int lo = 0, hi = n_act - 1;
        while (lo < hi) {
            const int mid = (lo + hi + 1) >> 1;
            if ((long long)cpw[mid] * GPE <= x) lo = mid; else hi = mid - 1;
        }
        return lo * GPE + (int)((x - (long long)cpw[lo] * GPE + cw[lo] - 1) / cw[lo]);
    };
    int u0, u1;
    // POOL (WD >= 100, permille): the last POOL/1000 of the cost is a dynamic pool of whole items that CTAs
    // grab after their static range (all warps split one item, partials summed in shared memory), so CTAs
    // that stream faster absorb the slower ones' tail.
    constexpr int POOL = (WD >= 100) ? WD : 0;
    int pool_p = 0;
    // SKC: CTA ranges end on item boundaries (cost-weighted, rounded to the nearest item), warps split
    // their CTA's range by cost; items split between warps are summed in shared memory after one
    // __syncthreads (no global partials, fences or arrival atomics).
    constexpr int SKP = SKC ? MT * NTMAX * 128 : 1;
    if constexpr (SKC && POOL >= 1000 && FUSE == 0) {
        u0 = 0; u1 = 0;
    } else if (SKC) {
        auto item_of_cost = [&](long long x) -> int {       // nearest item boundary
            if (x >= C) return n_act * TG;
            int lo = 0, hi = n_act - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if ((long long)cpw[mid] * GPE <= x) lo = mid; else hi = mid - 1;
            }
            const long long ic = (long long)cw[lo] * (NKC / PD);
            const long long w = (x - (long long)cpw[lo] * GPE + ic / 2) / ic;
            return lo * TG + (int)min(w, (long long)TG);
        };
        auto cost_of_item = [&](int it) -> long long {
            if (it >= n_act * TG) return C;
            const int a = it / TG;
            return (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
        };
        pool_p = POOL ? item_of_cost(C * (1000 - POOL) / 1000) : n_act * TG;
        const long long CS = POOL ? cost_of_item(pool_p) : C;
        // WD (permille): the first gridDim/2 CTAs (first resident on each SM, scheduled ahead of their SM partner)
        // take (1000 + WD) shares of the cost, the second half (1000 - WD)
        auto cut = [&](int b) -> long long {
            if (WD <= 1 || POOL) return CS * b / gridDim.x;
            const int h = gridDim.x / 2;
            const long long ws = (b <= h) ? (long long)b * (1000 + WD)
                                          : (long long)h * (1000 + WD) + (long long)(b - h) * (1000 - WD);
            const long long wt = (long long)h * (1000 + WD) + (long long)(gridDim.x - h) * (1000 - WD);
            return C * ws / wt;
        };
        // WD == 1: CTA b streams range (b * 97) mod grid (97 is coprime to the grids used), so CTAs that share an
        // SM / GPC stream far-apart address ranges
        const int bp = (WD == 1) ? (int)(((long long)blockIdx.x * 97) % gridDim.x) : (int)blockIdx.x;
        const int i0 = item_of_cost(cut(bp));
        const int i1 = item_of_cost(cut(bp + 1));
        if (FUSE == 1 && threadIdx.x == 0) { sci[0] = i0; sci[1] = i1; }
        const long long x0 = cost_of_item(i0), x1 = cost_of_item(i1);
        u0 = (wid == 0) ? i0 * 64 : grp_of_cost(x0 + (x1 - x0) * wid / NW) * PD;
        u1 = (wid == NW - 1) ? i1 * 64 : grp_of_cost(x0 + (x1 - x0) * (wid + 1) / NW) * PD;
        u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
        if (lane == 0) { su0[wid] = u0; su1[wid] = u1; }
    } else {
        u0 = grp_of_cost(C * gw / nwt) * PD; u1 = grp_of_cost(C * (gw + 1) / nwt) * PD;
        if constexpr (PDL != 2) { if (u0 >= u1) return; }
    }
    auto cbase = [&](int item) {
        return codes + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_C + lane;
    };
    auto sbase = [&](int item) {
        return sfs + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_S + g;
    };
    auto sbase32 = [&](int item) {
        return sfs32 + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_S32 + lane;
    };
    unsigned long long pol_w;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_w));
    uint4 wq[PD][MT];
    uint4 sq[PD / 2][MT];
    unsigned sq32[PD / 2][MT];
    auto ring_fill = [&](int ua) {
        const uint4* cb = cbase(ua >> 6) + (ua & 63) * CSTR;
#pragma unroll
        for (int p = 0; p < PD; p++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw_ef(cb + p * CSTR + mt * 32, pol_w);
        if (BF) {
            const unsigned* sb = sbase32(ua >> 6) + ((ua & 63) >> 1) * SSTR32;
#pragma unroll
            for (int p = 0; p < PD / 2; p++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) sq32[p][mt] = ldw32_ef(sb + p * SSTR32 + mt * 32, pol_w);
        } else {
            const uint4* sb = sbase(ua >> 6) + ((ua & 63) >> 1) * SSTR;
#pragma unroll
            for (int p = 0; p < PD / 2; p++)
#pragma unroll
                for (int mt = 0; mt < MT; mt++) sq[p][mt] = ldw_ef(sb + p * SSTR + mt * 8, pol_w);
        }
    };
    if (u0 < u1) {
        ring_fill(u0);
    }
    int dyn_it = 0;
    if constexpr (SKC && POOL >= 1000 && FUSE == 0) {
        constexpr int GWARPS = (POOL >= 2000) ? 4 : NW;
        static_assert(NW % GWARPS == 0 && NKC % GWARPS == 0 && (NKC / GWARPS) % PD == 0, "dyn pool");
        constexpr int UPW = NKC / GWARPS;
        const int grp = wid / GWARPS, lwid = wid % GWARPS;
        int* gsci = (grp == 0) ? sci : su0;
        if ((threadIdx.x & (GWARPS * 32 - 1)) == 0) gsci[0] = atomicAdd(const_cast<int*>(done), 1);
        asm volatile("bar.sync %0, %1;" :: "r"(1 + grp), "r"(GWARPS * 32) : "memory");
        dyn_it = gsci[0];
        if (dyn_it < n_act * TG) ring_fill(dyn_it * 64 + lwid * UPW);
    }
    // PDL (programmatic dependent launch): everything above reads only rk0's routing
    // and the weights; the B rows (previous kernel's output) are read only after this wait.
    if constexpr (PDL == 2) {
        if (FUSE == 0) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
            if (KIND == 1) asm volatile("griddepcontrol.launch_dependents;");
        }
        if (!SKC && u0 >= u1) return;
    } else {
        if (PDL && KIND == 2 && FUSE == 0) asm volatile("griddepcontrol.wait;" ::: "memory");
    }
    int pf_item = -1;
    int ready_a = -1;                         // FUSE 2: last act entry whose gate/up output is known complete
    const uint4* pf_c = codes;
    const uint4* pf_s = sfs;
    const unsigned* pf_s32 = sfs32;
    float acc[MT][NTMAX][4];
    const uint4* brow[NTMAX];                 // per-lane B row (token/slot row, or the zero row)
    int cur_item = -1, cnt = 0, off = 0, NT = 1;
    float gsc = 0.f;
    const uint4* bs4 = reinterpret_cast<const uint4*>(bsrc);
    const uint4* zr4 = reinterpret_cast<const uint4*>(zrow) + c * 2;

    auto body = [&](auto ntc, int u) {
        constexpr int NTc = decltype(ntc)::value;
        constexpr bool STEPB = (NTc > 2);         // 4 n8 tiles: B per k16 step (8 B/tile) to save registers
        const int kc0 = u & 63;
        const uint4* bb[NTc];                      // chunk-group bases: per-chunk offsets are immediates
#pragma unroll
        for (int nt = 0; nt < NTc; nt++) bb[nt] = brow[nt] + kc0 * 8;
        const bool rf = (u + PD < u1);             // next group exists (u1 is a multiple of PD)
        const uint4* wbase = pf_c + ((u + PD) & 63) * CSTR;
        const uint4* sbase_ = pf_s + (((u + PD) & 63) >> 1) * SSTR;
        const unsigned* sbase32_ = pf_s32 + (((u + PD) & 63) >> 1) * SSTR32;
        constexpr int NCH = STEPB ? 1 : NTc;
        uint4 bnx[NCH][2];                         // BPF: B fragments of the next unit (one ahead)
#pragma unroll
        for (int p = 0; p < PD; p++) {
            uint4 bq[NCH][2];
            if (!STEPB) {
                if (BPF) {
                    if (p == 0) {
#pragma unroll
                        for (int nt = 0; nt < NCH; nt++) {
                            bnx[nt][0] = ldb(bb[nt]);
                            bnx[nt][1] = ldb(bb[nt] + 1);
                        }
                    }
#pragma unroll
                    for (int nt = 0; nt < NCH; nt++) { bq[nt][0] = bnx[nt][0]; bq[nt][1] = bnx[nt][1]; }
                    if (p + 1 < PD) {
#pragma unroll
                        for (int nt = 0; nt < NCH; nt++) {
                            bnx[nt][0] = ldb(bb[nt] + (p + 1) * 8);
                            bnx[nt][1] = ldb(bb[nt] + (p + 1) * 8 + 1);
                        }
                    }
                } else {
#pragma unroll
                for (int nt = 0; nt < NCH; nt++) {
                    bq[nt][0] = ldb(bb[nt] + p * 8);
                    bq[nt][1] = ldb(bb[nt] + p * 8 + 1);
                }
                }
            }
            unsigned bsl[BF ? MT : 1], bsh[BF ? MT : 1];
            if (BF) {
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const unsigned S = sfbf(sq32[p >> 1][mt], p & 1);
                    bsl[mt] = blo2(S); bsh[mt] = bhi2(S);
                }
            }
#pragma unroll
            for (int b = 0; b < 4; b++) {
                uint2 bs[STEPB ? NTc : 1];
                if (STEPB) {
#pragma unroll
                    for (int nt = 0; nt < NTc; nt++)
                        bs[nt] = ldb64(reinterpret_cast<const uint2*>(bb[nt] + p * 8) + b);
                }
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const unsigned t = u4c(wq[p][mt], b);
                    unsigned a0, a1, a2, a3;
                    if (BF) {
                        unsigned d[4];
                        dqA<3>(t, d, mul);
                        a0 = bmul2u(d[0], bsl[BF ? mt : 0]); a1 = bmul2u(d[1], bsh[BF ? mt : 0]);
                        a2 = bmul2u(d[2], bsl[BF ? mt : 0]); a3 = bmul2u(d[3], bsh[BF ? mt : 0]);
                    } else {
                    const unsigned s16 = u4c(sq[p >> 1][mt], (p & 1) * 2 + (b >> 1));
                    unsigned d[4];
                    dqA<2>(t, d, mul);
                    const unsigned s2 = sfcvt((unsigned short)(s16 >> ((b & 1) * 16)));
                    const unsigned sl = hlo2(s2), sh = hhi2(s2);
                    a0 = hmul2u(d[0], sl); a1 = hmul2u(d[1], sh);
                    a2 = hmul2u(d[2], sl); a3 = hmul2u(d[3], sh);
                    }
#pragma unroll
                    for (int nt = 0; nt < NTc; nt++) {
                        unsigned b0, b1;
                        if (STEPB) {
                            b0 = bs[STEPB ? nt : 0].x;
                            b1 = bs[STEPB ? nt : 0].y;
                        } else {
                            const uint4& bv = bq[STEPB ? 0 : nt][b >> 1];
                            b0 = (b & 1) ? bv.z : bv.x;
                            b1 = (b & 1) ? bv.w : bv.y;
                        }
                        if (BF) mma16816bf(acc[mt][nt], a0, a1, a2, a3, b0, b1);
                        else mma16816(acc[mt][nt], a0, a1, a2, a3, b0, b1);
                    }
                }
            }
            if (rf) {                              // refill slot p with unit u + PD + p
#pragma unroll
                for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw_ef(wbase + p * CSTR + mt * 32, pol_w);
                if (p & 1) {
                    if (BF) {
#pragma unroll
                        for (int mt = 0; mt < MT; mt++)
                            sq32[p >> 1][mt] = ldw32_ef(sbase32_ + (p >> 1) * SSTR32 + mt * 32, pol_w);
                    } else {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
                        sq[p >> 1][mt] = ldw_ef(sbase_ + (p >> 1) * SSTR + mt * 8, pol_w);
                    }
                }
            }
        }
    };

    if constexpr (SKC && POOL >= 1000 && FUSE == 0) {
        constexpr int GWARPS = (POOL >= 2000) ? 4 : NW;
        constexpr int UPW = NKC / GWARPS;
        const int grp = wid / GWARPS, lwid = wid % GWARPS;
        int* gsci = (grp == 0) ? sci : su0;
        int* qc = const_cast<int*>(done);
        const int NI = n_act * TG;
        int it = dyn_it, cur_s = 0;
        for (;;) {
            if (it >= NI) break;
            if ((threadIdx.x & (GWARPS * 32 - 1)) == 0) gsci[cur_s ^ 1] = atomicAdd(qc, 1);
            u0 = it * 64 + lwid * UPW;
            u1 = u0 + UPW;
            const int a = it / TG, tg_e = it % TG;
            cnt = sm[1 + ACTMAX + a];
            off = sm[1 + 2 * ACTMAX + a];
            NT = (cnt + 7) >> 3;
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++) {
                const int pos = nt * 8 + g;
                brow[nt] = (pos < cnt)
                    ? bs4 + (size_t)(KIND == 1 ? tok_of_slot[off + pos] : off + pos) * (HD / 8) + c * 2
                    : zr4;
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
            pf_c = cbase(it);
            if (BF) pf_s32 = sbase32(it); else pf_s = sbase(it);
#pragma unroll 1
            for (int u = u0; u < u1; u += PD) {
                if (NTMAX == 1 || NT == 1) body(std::integral_constant<int, 1>{}, u);
                else if (NTMAX == 2 || NT == 2) body(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, u);
                else body(std::integral_constant<int, (NTMAX > 2 ? 4 : 1)>{}, u);
            }
            float* q = skp + (wid * 2 + cur_s) * SKP + lane * 4;
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < NT)
                        *reinterpret_cast<float4*>(q + (mt * NTMAX + nt) * 128) =
                            make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
            asm volatile("bar.sync %0, %1;" :: "r"(1 + grp), "r"(GWARPS * 32) : "memory");
            const int nit = gsci[cur_s ^ 1];
            if (nit < NI) ring_fill(nit * 64 + lwid * UPW);
            const float gs_e = gs[sm[1 + a]] * GSF;
            for (int t_idx = lwid; t_idx < MT * NT; t_idx += GWARPS) {
                const int mt = t_idx / NT, nt = t_idx % NT;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int w = 0; w < GWARPS; w++) {
                    const float4 x4 = *reinterpret_cast<const float4*>(
                        skp + ((grp * GWARPS + w) * 2 + cur_s) * SKP + lane * 4 + (mt * NTMAX + nt) * 128);
                    v.x += x4.x; v.y += x4.y; v.z += x4.z; v.w += x4.w;
                }
                if (KIND == 1) {
                    const int T = tg_e * MT + mt;
                    const int nb = (T >> 3) * 64 + (g >> 1) * 16 + ((T >> 1) & 3) * 4 + (T & 1) * 2 + (g & 1);
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        const int pos = nt * 8 + 2 * c + l;
                        if (pos < cnt) {
                            const float hg = (l == 0 ? v.x : v.y) * gs_e;
                            const float hu = (l == 0 ? v.z : v.w) * gs_e;
                            const float val = hg / (1.f + __expf(-hg)) * hu;
                            if (BF)
                                reinterpret_cast<__nv_bfloat16*>(dst)[(size_t)(off + pos) * HD + T * 8 + g] =
                                    __float2bfloat16_rn(val);
                            else
                                dst[(size_t)(off + pos) * HD + nb] = __float2half_rn(val);
                        }
                    }
                } else if constexpr (ZF == 2 && BF) {
                    __nv_bfloat16* sb_g = zf2_s + grp * (NTMAX * 8 * MT * 16);
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        const int pos = nt * 8 + 2 * c + l;
                        if (pos < cnt) {
                            sb_g[pos * (MT * 16) + mt * 16 + g] = __float2bfloat16_rn((l == 0 ? v.x : v.y) * gs_e);
                            sb_g[pos * (MT * 16) + mt * 16 + 8 + g] = __float2bfloat16_rn((l == 0 ? v.z : v.w) * gs_e);
                        }
                    }
                } else {
                    const int R0 = (tg_e * MT + mt) * 16 + g, R1 = R0 + 8;
                    const float p0 = pw[R0] * gs_e, p1 = pw[R1] * gs_e;
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        const int pos = nt * 8 + 2 * c + l;
                        const float z0 = (l == 0 ? v.x : v.y) * p0;
                        const float z1 = (l == 0 ? v.z : v.w) * p1;
                        if (pos < cnt) {
                            if (BF) {
                                __nv_bfloat16* db = reinterpret_cast<__nv_bfloat16*>(dst);
                                const size_t yr = (ZF == 2)
                                    ? (size_t)reinterpret_cast<const int*>(ssq)[tok_of_slot[off + pos]]
                                    : (size_t)(off + pos);
                                db[yr * HD + R0] = __float2bfloat16_rn(z0);
                                db[yr * HD + R1] = __float2bfloat16_rn(z1);
                            } else {
                                dst[(size_t)(off + pos) * HD + R0] = __float2half_rn(z0);
                                dst[(size_t)(off + pos) * HD + R1] = __float2half_rn(z1);
                            }
                        }
                        float sv = z0 * z0 + z1 * z1;
                        sv += __shfl_xor_sync(0xffffffffu, sv, 4);
                        sv += __shfl_xor_sync(0xffffffffu, sv, 8);
                        sv += __shfl_xor_sync(0xffffffffu, sv, 16);
                        if (ZF != 2 && g == 0 && pos < cnt) atomicAdd(ssq + off + pos, sv);
                    }
                }
            }
            if constexpr (KIND != 1 && ZF == 2 && BF) {
                asm volatile("bar.sync %0, %1;" :: "r"(1 + grp), "r"(GWARPS * 32) : "memory");
                constexpr int U4_ROW = (MT * 16) / 8;
                uint4* db4 = reinterpret_cast<uint4*>(dst);
                const uint4* sb4 = reinterpret_cast<const uint4*>(zf2_s + grp * (NTMAX * 8 * MT * 16));
                const int* rids_ = reinterpret_cast<const int*>(ssq);
                for (int idx = lwid * 32 + lane; idx < cnt * U4_ROW; idx += GWARPS * 32) {
                    const int pos = idx / U4_ROW, col4 = idx % U4_ROW;
                    const size_t yr = (size_t)rids_[tok_of_slot[off + pos]];
                    db4[yr * (HD / 8) + tg_e * U4_ROW + col4] = sb4[pos * U4_ROW + col4];
                }
            }
            it = nit;
            cur_s ^= 1;
        }
        return;
    }
    int pend0 = -1, pend1 = -1, pov0 = 0, pov1 = 0;
    // epilogue for a completed item (acc holds its full K sums)
    auto epi = [&](int item) {
        const int a = item / TG, tg = item % TG;
        const int cnt_e = sm[1 + ACTMAX + a], off_e = sm[1 + 2 * ACTMAX + a];
        const int nte = (cnt_e + 7) >> 3;
        const float gs_e = gs[sm[1 + a]] * GSF;
        if (KIND == 1) {
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const int T = tg * MT + mt;
                const int nb = (T >> 3) * 64 + (g >> 1) * 16 + ((T >> 1) & 3) * 4 + (T & 1) * 2 + (g & 1);
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < nte) {
#pragma unroll
                        for (int l = 0; l < 2; l++) {
                            const int pos = nt * 8 + 2 * c + l;
                            if (pos < cnt_e) {
                                const float hg = acc[mt][nt][l] * gs_e, hu = acc[mt][nt][2 + l] * gs_e;
                                const float v = hg / (1.f + __expf(-hg)) * hu;
                                if (BF)
                                    reinterpret_cast<__nv_bfloat16*>(dst)[(size_t)(off_e + pos) * HD + T * 8 + g] =
                                        __float2bfloat16_rn(v);
                                else
                                dst[(size_t)(off_e + pos) * HD + nb] = __float2half_rn(v);
                            }
                        }
                    }
            }
        } else if constexpr (ZF == 2 && BF && PDL == 2 && SKC) {
            __nv_bfloat16* sb_w = zf2_s + wid * (NTMAX * 8 * MT * 16);
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < nte) {
#pragma unroll
                        for (int l = 0; l < 2; l++) {
                            const int pos = nt * 8 + 2 * c + l;
                            if (pos < cnt_e) {
                                sb_w[pos * (MT * 16) + mt * 16 + g] = __float2bfloat16_rn(acc[mt][nt][l] * gs_e);
                                sb_w[pos * (MT * 16) + mt * 16 + 8 + g] = __float2bfloat16_rn(acc[mt][nt][2 + l] * gs_e);
                            }
                        }
                    }
            }
            __syncwarp();
            constexpr int U4_ROW = (MT * 16) / 8;
            uint4* db4 = reinterpret_cast<uint4*>(dst);
            const uint4* sb4 = reinterpret_cast<const uint4*>(sb_w);
            const int* rids_ = reinterpret_cast<const int*>(ssq);
            for (int idx = lane; idx < cnt_e * U4_ROW; idx += 32) {
                const int pos = idx / U4_ROW, col4 = idx % U4_ROW;
                const size_t yr = (size_t)rids_[tok_of_slot[off_e + pos]];
                db4[yr * (HD / 8) + tg * U4_ROW + col4] = sb4[pos * U4_ROW + col4];
            }
            __syncwarp();
        } else {
            float ssl[NTMAX][2];
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++) { ssl[nt][0] = 0.f; ssl[nt][1] = 0.f; }
#pragma unroll
            for (int mt = 0; mt < MT; mt++) {
                const int R0 = (tg * MT + mt) * 16 + g, R1 = R0 + 8;
                const float p0 = pw[R0] * gs_e, p1 = pw[R1] * gs_e;
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < nte) {
#pragma unroll
                        for (int l = 0; l < 2; l++) {
                            const int pos = nt * 8 + 2 * c + l;
                            const float z0 = acc[mt][nt][l] * p0, z1 = acc[mt][nt][2 + l] * p1;
                            if (pos < cnt_e) {
                                if (BF) {
                                    __nv_bfloat16* db = reinterpret_cast<__nv_bfloat16*>(dst);
                                    // ZF 2 (prefill-owner, hook): dst = y, ssq = route ids -> row y[rid[token of slot]]
                                    const size_t yr = (ZF == 2)
                                        ? (size_t)reinterpret_cast<const int*>(ssq)[tok_of_slot[off_e + pos]]
                                        : (size_t)(off_e + pos);
                                    db[yr * HD + R0] = __float2bfloat16_rn(z0);
                                    db[yr * HD + R1] = __float2bfloat16_rn(z1);
                                } else {
                                dst[(size_t)(off_e + pos) * HD + R0] = __float2half_rn(z0);
                                dst[(size_t)(off_e + pos) * HD + R1] = __float2half_rn(z1);
                                }
                            }
                            ssl[nt][l] += z0 * z0 + z1 * z1;
                        }
                    }
            }
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < nte) {
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        float v = ssl[nt][l];
                        v += __shfl_xor_sync(0xffffffffu, v, 4);
                        v += __shfl_xor_sync(0xffffffffu, v, 8);
                        v += __shfl_xor_sync(0xffffffffu, v, 16);
                        const int pos = nt * 8 + 2 * c + l;
                        if (ZF != 2 && g == 0 && pos < cnt_e) atomicAdd(ssq + off_e + pos, v);
                    }
                }
        }
    };

    // ZF (down GEMM only): z += acc * gs * (1+w) by fp32 vector reductions into a zeroed z buffer (dst as
    // float rows by slot); z is linear in the K partial sums, so split items need no fixup and the per-slot
    // sum of squares moves to rk3z. A 4x4 lane transpose (lanes 4 apart) turns each lane's (R0, R1) x
    // (2 tokens) values into 4 consecutive rows of one token -> one red.add.v4 per (mt, nt).
    auto epiZ = [&](int item) {
        const int a = item / TG, tg = item % TG;
        const int cnt_e = sm[1 + ACTMAX + a], off_e = sm[1 + 2 * ACTMAX + a];
        const int nte = (cnt_e + 7) >> 3;
        const float gs_e = gs[sm[1 + a]] * GSF;
        const int k = g & 3;
        float* zf = reinterpret_cast<float*>(dst);
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int R0 = (tg * MT + mt) * 16 + g;
            const float p0 = pw[R0] * gs_e, p1 = pw[R0 + 8] * gs_e;
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < nte) {
                    float a0 = acc[mt][nt][0] * p0, a1 = acc[mt][nt][1] * p0;
                    float a2 = acc[mt][nt][2] * p1, a3 = acc[mt][nt][3] * p1;
                    {
                        const float s0 = (k & 2) ? a0 : a2, s1 = (k & 2) ? a1 : a3;
                        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 8);
                        const float r1 = __shfl_xor_sync(0xffffffffu, s1, 8);
                        if (k & 2) { a0 = r0; a1 = r1; } else { a2 = r0; a3 = r1; }
                    }
                    {
                        const float s0 = (k & 1) ? a0 : a1, s1 = (k & 1) ? a2 : a3;
                        const float r0 = __shfl_xor_sync(0xffffffffu, s0, 4);
                        const float r1 = __shfl_xor_sync(0xffffffffu, s1, 4);
                        if (k & 1) { a0 = r0; a2 = r1; } else { a1 = r0; a3 = r1; }
                    }
                    const int pos = nt * 8 + 2 * c + (k & 1);
                    if (pos < cnt_e) {
                        const float v[4] = {a0, a1, a2, a3};
                        red4(zf + (size_t)(off_e + pos) * HD + (tg * MT + mt) * 16 + (k >> 1) * 8 + (g & 4), v);
                    }
                }
        }
    };

#pragma unroll 1
    for (int u = u0; u < u1; u += PD) {
        const int item = u >> 6;
        if (item != cur_item) {
            cur_item = item;
            const int a = item / TG;
            if (FUSE == 2 && a != ready_a) {               // gate/up rows of this entry complete?
                while (ld_acq(done + a) < 512 / MT) __nanosleep(32);
                ready_a = a;
            }
            cnt = sm[1 + ACTMAX + a];
            off = sm[1 + 2 * ACTMAX + a];
            NT = (cnt + 7) >> 3;
            gsc = gs[sm[1 + a]] * GSF;
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++) {
                const int pos = nt * 8 + g;
                brow[nt] = (pos < cnt)
                    ? bs4 + (size_t)(KIND == 1 ? tok_of_slot[off + pos] : off + pos) * (HD / 8) + c * 2
                    : zr4;
            }
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
        }
        if (L2P > 0 && lane == 0 && u + L2P < u1) {     // DRAM run-ahead into L2
            const int up = u + L2P, ip = up >> 6;
            l2pf(cbase(ip) - lane + (up & 63) * CSTR, PD * CSTR * 16);
            l2pf(sbase(ip) - g + ((up & 63) >> 1) * SSTR, (PD / 2) * SSTR * 16);
        }
        const int un = u + PD;
        if (un < u1 && (un >> 6) != pf_item) {
            pf_item = un >> 6;
            pf_c = cbase(pf_item);
            if (BF) pf_s32 = sbase32(pf_item);
            else pf_s = sbase(pf_item);
        }
        if (NTMAX == 1 || NT == 1) body(std::integral_constant<int, 1>{}, u);
        else if (NTMAX == 2 || NT == 2) body(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, u);
        else body(std::integral_constant<int, (NTMAX > 2 ? 4 : 1)>{}, u);

        if (((u + PD) & 63) != 0 && u + PD < u1) continue;
        // ---- item done (or range end)
        if (ZF == 1 && KIND == 2) {
            epiZ(item);
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
            continue;
        }
        const int istart = item << 6;
        if (istart >= u0 && istart + 64 <= u1) {           // whole item in this warp: direct
            epi(item);
            continue;
        }
        if (SKC) {                                         // shared item: park the partial in smem
            float* q = skp + ((SKC ? wid : 0) * 2 + (istart < u0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < NT)
                        *reinterpret_cast<float4*>(q + (mt * NTMAX + nt) * 128) =
                            make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
            continue;
        }
        // split item: fire-and-forget fp32 partials now; the fence + arrival count are
        // deferred to after the stream loop so they never drain the in-flight weight ring
        float* pp = part + ((size_t)item * (MT * NTMAX * 32) + lane) * 4;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < NT) red4(pp + (mt * NTMAX + nt) * 128, acc[mt][nt]);
        const int ov = min(u1, istart + 64) - max(u0, istart);
        if (istart < u0) { pend0 = item; pov0 = ov; } else { pend1 = item; pov1 = ov; }
    }
    if (SKC) {
        // the owner of a shared item = the warp holding its last unit; it is that warp's FIRST item
        __syncthreads();
        if (u0 < u1 && (u0 & 63) != 0 && ((u0 >> 6) << 6) + 64 <= u1) {
            const int item = u0 >> 6, istart = item << 6;
            const int ntk = (sm[1 + ACTMAX + item / TG] + 7) >> 3;
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                    for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
            for (int w = wid; w >= 0; w--) {
                const int a0 = su0[w], a1 = su1[w];
                if (a0 >= a1) continue;
                if (a1 <= istart) break;
                const float* q = skp + ((SKC ? w : 0) * 2 + (istart < a0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++)
                        if (nt < ntk) {
                            const float4 v = *reinterpret_cast<const float4*>(q + (mt * NTMAX + nt) * 128);
                            acc[mt][nt][0] += v.x; acc[mt][nt][1] += v.y; acc[mt][nt][2] += v.z; acc[mt][nt][3] += v.w;
                        }
            }
            epi(item);
        }
        if (POOL) {
            constexpr int UPW = NKC / NW;                  // units per warp of a pool item
            static_assert(!POOL || UPW % PD == 0, "pool split");
            int* qc = const_cast<int*>(done);
            const int NI = n_act * TG;
            for (;;) {
                __syncthreads();                           // parked partials of the previous item consumed
                if (threadIdx.x == 0) sci[0] = pool_p + atomicAdd(qc, 1);
                __syncthreads();
                const int it = sci[0];
                if (it >= NI) break;
                u0 = it * 64 + wid * UPW;
                u1 = u0 + UPW;
                ring_fill(u0);
                {
                    const int a = it / TG;
                    cnt = sm[1 + ACTMAX + a];
                    off = sm[1 + 2 * ACTMAX + a];
                    NT = (cnt + 7) >> 3;
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++) {
                        const int pos = nt * 8 + g;
                        brow[nt] = (pos < cnt)
                            ? bs4 + (size_t)(KIND == 1 ? tok_of_slot[off + pos] : off + pos) * (HD / 8) + c * 2
                            : zr4;
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                            for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
                    pf_c = cbase(it);
                    if (BF) pf_s32 = sbase32(it); else pf_s = sbase(it);
                }
#pragma unroll 1
                for (int u = u0; u < u1; u += PD) {
                    if (NTMAX == 1 || NT == 1) body(std::integral_constant<int, 1>{}, u);
                    else if (NTMAX == 2 || NT == 2) body(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, u);
                    else body(std::integral_constant<int, (NTMAX > 2 ? 4 : 1)>{}, u);
                }
                float* q = skp + (wid * 2) * SKP + lane * 4;
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++)
                        if (nt < NT)
                            *reinterpret_cast<float4*>(q + (mt * NTMAX + nt) * 128) =
                                make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                __syncthreads();
                if (wid == 0) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int nt = 0; nt < NTMAX; nt++)
                            if (nt < NT) {
                                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                                for (int w = 0; w < NW; w++) {
                                    const float4 x4 = *reinterpret_cast<const float4*>(
                                        skp + (w * 2) * SKP + lane * 4 + (mt * NTMAX + nt) * 128);
                                    v.x += x4.x; v.y += x4.y; v.z += x4.z; v.w += x4.w;
                                }
                                acc[mt][nt][0] = v.x; acc[mt][nt][1] = v.y; acc[mt][nt][2] = v.z; acc[mt][nt][3] = v.w;
                            }
                    epi(it);
                }
            }
        }
        return;
    }
    // ---- stream-K fixup: each contributor adds its unit overlap; whoever completes 64 is last.
    // One fence, then both arrival atomics back to back so their round trips overlap.
    if (pend0 < 0 && pend1 < 0) return;
    __threadfence();
    __syncwarp();
    int old0 = 0, old1 = 0;
    if (lane == 0) {
        if (pend0 >= 0) old0 = atomicAdd(tcnt + pend0, pov0);
        if (pend1 >= 0) old1 = atomicAdd(tcnt + pend1, pov1);
    }
    old0 = __shfl_sync(0xffffffffu, old0, 0);
    old1 = __shfl_sync(0xffffffffu, old1, 0);
    const bool last0 = pend0 >= 0 && old0 + pov0 == 64, last1 = pend1 >= 0 && old1 + pov1 == 64;
    if (!last0 && !last1) return;
    __threadfence();
#pragma unroll
    for (int k = 0; k < 2; k++) {
        if (!(k ? last1 : last0)) continue;
        const int item = k ? pend1 : pend0;
        const int a = item / TG;
        const int ntk = (sm[1 + ACTMAX + a] + 7) >> 3;
        float* pp = part + ((size_t)item * (MT * NTMAX * 32) + lane) * 4;
#pragma unroll
        for (int mt = 0; mt < MT; mt++)
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < ntk) {
                    float* q = pp + (mt * NTMAX + nt) * 128;
#pragma unroll
                    for (int j = 0; j < 4; j++) {
                        acc[mt][nt][j] = __ldcg(q + j);
                        __stcg(q + j, 0.f);
                    }
                }
        if (lane == 0) tcnt[item] = 0;
        epi(item);
    }
}

template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
          int WD>
__global__ void __launch_bounds__(NW * 32, OCC) rg_kernel(
    const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ meta, const int* __restrict__ tok_of_slot,
    const __half* __restrict__ bsrc, __half* __restrict__ dst, float* __restrict__ part,
    int* __restrict__ tcnt, float* __restrict__ ssq, Mul mul, int cwp,
    const __half* __restrict__ zrow) {
    constexpr int SKP = SKC ? MT * NTMAX * 128 : 1;
    __shared__ int sm[META_N];
    __shared__ __align__(16) float skp[SKC ? NW : 1][2][SKP];
    __shared__ int su0[SKC ? NW : 1], su1[SKC ? NW : 1];
    __shared__ int sgrab[2];
    constexpr int NZF_GRP = (WD >= 3000) ? (NW / 2) : ((WD >= 2000) ? (NW / 4) : ((WD >= 1000) ? 1 : NW));
    __shared__ __align__(16) __nv_bfloat16 zf2_s[(ZF == 2 && BF) ? (NZF_GRP * NTMAX * 8 * MT * 16) : 8];
    // PDL: rg<1> depends on rk0 for everything (routing, x rows) -> wait first; only then let
    // our own dependent (rg<2>, which reads rk0's meta in its prologue) launch.
    if constexpr (PDL == 2) {
        if (KIND != 1) asm volatile("griddepcontrol.launch_dependents;");
        for (int i = threadIdx.x; i < META_N; i += NW * 32) sm[i] = meta[i];
        __syncthreads();
        if (sm[0] == 0) {
            asm volatile("griddepcontrol.wait;" ::: "memory");
            if (KIND == 1) asm volatile("griddepcontrol.launch_dependents;");
            return;
        }
    } else {
        if (PDL && KIND == 1) asm volatile("griddepcontrol.wait;" ::: "memory");
        asm volatile("griddepcontrol.launch_dependents;");
        for (int i = threadIdx.x; i < META_N; i += NW * 32) sm[i] = meta[i];
        __syncthreads();
        if (sm[0] == 0) return;
    }
    rg_body<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, 0, BPF, WD>(
        codes, sfs, gs, pw, tok_of_slot, bsrc, dst, part, tcnt, ssq, mul, cwp, zrow, sm, &skp[0][0][0],
        su0, su1, sgrab, meta + META_H + KIND - 1, zf2_s);
}

// fused gate/up + down (SKC, bf16): each CTA runs its gate/up range, publishes its finished item
// range per act entry (done[a] += items; all writers fenced before the CTA barrier), then runs its
// down range; a warp starts an entry's down items only once done[a] counts all its gate/up items.
// All CTAs must be co-resident (launch_rgf checks occupancy) since down-phase warps spin.
template <int NW, int OCC, int MT, int PD, int L2P, int NTMAX>
__global__ void __launch_bounds__(NW * 32, OCC) rgf_kernel(
    const uint4* __restrict__ c13, const uint4* __restrict__ s13, const uint4* __restrict__ c2,
    const uint4* __restrict__ s2, const float* __restrict__ gs13, const float* __restrict__ gs2,
    const float* __restrict__ pw, const int* __restrict__ meta, const int* __restrict__ tok_of_slot,
    const __half* __restrict__ x, __half* __restrict__ interb, __half* __restrict__ zb,
    float* __restrict__ ssq, int* __restrict__ done, Mul mul, int cwp, const __half* __restrict__ zrow) {
    constexpr int SKP = MT * NTMAX * 128;
    __shared__ int sm[META_N];
    __shared__ __align__(16) float skp[NW][2][SKP];
    __shared__ int su0[NW], su1[NW];
    __shared__ int sci[2];
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;");
    for (int i = threadIdx.x; i < META_N; i += NW * 32) sm[i] = meta[i];
    __syncthreads();
    const int n_act = sm[0];
    if (n_act == 0) return;
    rg_body<1, NW, OCC, MT, PD, L2P, 1, NTMAX, 1, 0, 1, 1, 1>(
        c13, s13, gs13, pw, tok_of_slot, x, interb, nullptr, nullptr, ssq, mul, cwp, zrow, sm, &skp[0][0][0],
        su0, su1, sci, nullptr);
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        constexpr int TG1 = 512 / MT;
        int it = sci[0];
        const int i1 = sci[1];
        while (it < i1) {
            const int a = it / TG1, e = min(i1, (a + 1) * TG1);
            atomicAdd(done + a, e - it);
            it = e;
        }
    }
    rg_body<2, NW, OCC, MT, PD, L2P, 1, NTMAX, 1, 0, 1, 2, 1>(
        c2, s2, gs2, pw, tok_of_slot, interb, zb, nullptr, nullptr, ssq, mul, cwp, zrow, sm, &skp[0][0][0],
        su0, su1, nullptr, done);
}

// RTE: GEMM kernel that recomputes the routing tables itself (no rk0 launch). KIND 1: CTA 0 also writes
// slot_of_route (for rk3), zeroes the per-slot sum of squares (for KIND 2) and publishes meta (hot rows
// for the hot mainloop). KIND 2 needs nothing from KIND 1 until its B rows: its prologue (routing, weight
// ring) overlaps KIND 1's tail under PDL.
template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int NTMAX, int BPF>
__global__ void __launch_bounds__(NW * 32, OCC) rgr_kernel(
    const uint4* __restrict__ codes, const uint4* __restrict__ sfs, const float* __restrict__ gs,
    const float* __restrict__ pw, const int* __restrict__ ids, int* __restrict__ meta_out,
    int* __restrict__ sor_out, const __half* __restrict__ bsrc, __half* __restrict__ dst,
    float* __restrict__ ssq, Mul mul, int cwp, const __half* __restrict__ zrow,
    int n_routes, int TK, int ls, int lc, int tpp, int hot_min) {
    constexpr int SKP = MT * NTMAX * 128;
    __shared__ int sm[META_H];
    __shared__ int stos[KIND == 1 ? 2048 : 1];
    __shared__ __align__(16) float skp[NW][2][SKP];
    __shared__ int su0[NW], su1[NW];
    asm volatile("griddepcontrol.launch_dependents;");
    route_cta<NW * 32>(ids, n_routes, TK, ls, lc, tpp, cwp, hot_min, sm, stos,
                       (KIND == 1 && blockIdx.x == 0) ? sor_out : nullptr);
    if (KIND == 1 && blockIdx.x == 0) {
        for (int i = threadIdx.x; i < META_H; i += NW * 32) meta_out[i] = sm[i];
        for (int i = threadIdx.x; i < ACTMAX; i += NW * 32) meta_out[META_H + i] = 0;
        for (int i = threadIdx.x; i < n_routes; i += NW * 32) ssq[i] = 0.f;
    }
    if (sm[0] == 0) return;
    rg_body<KIND, NW, OCC, MT, PD, L2P, 1, NTMAX, 1, 0, 1, 0, BPF>(
        codes, sfs, gs, pw, KIND == 1 ? stos : nullptr, bsrc, dst, nullptr, nullptr, ssq, mul, cwp, zrow, sm,
        &skp[0][0][0], su0, su1, nullptr, nullptr);
}

// ---------------------------------------------------------------------------------------------------------
// PERSISTENT pipeline (one launch per call, bf16, CTA-aligned stream-K): every CTA builds the routing tables in
// shared memory (route_cta, deterministic), streams its gate/up range, issues its down-phase weight ring BEFORE
// its gate/up tail, meets the grid at one barrier (the intermediate rows complete), streams its down range
// (z rows bf16, no sum-of-squares atomics), meets the grid again, and CTA b finalizes token b
// (per-slot sum of squares from the z rows, rsqrt norm, routing-weighted sum -> out). All CTAs co-resident.
DINL void grid_sync(int* gbar, int nblk) {       // gbar[0] arrivals (self-resetting), gbar[1] generation
    __syncthreads();
    if (threadIdx.x == 0) {
        const int gen = ld_acq(gbar + 1);
        __threadfence();
        if (atomicAdd(gbar, 1) == nblk - 1) {
            atomicExch(gbar, 0);
            __threadfence();
            atomicAdd(gbar + 1, 1);
        } else {
            while (ld_acq(gbar + 1) == gen) __nanosleep(20);
        }
        __threadfence();
    }
    __syncthreads();
}

DINL unsigned long long gtime() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

template <int NW, int OCC, int MT, int PD, int NTMAX>
__global__ void __launch_bounds__(NW * 32, OCC) rgp_kernel(
    const uint4* __restrict__ c13, const unsigned* __restrict__ s13, const uint4* __restrict__ c2,
    const unsigned* __restrict__ s2, const float* __restrict__ gs13, const float* __restrict__ gs2,
    const float* __restrict__ pw, const int* __restrict__ ids, const float* __restrict__ tw,
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ interb, __nv_bfloat16* __restrict__ zb,
    __nv_bfloat16* __restrict__ out, int* __restrict__ gbar, Mul mul, int cwp, const __half* __restrict__ zrow,
    int n_routes, int rcap, int TK, int ls, int lc, int tpp, int M, unsigned long long* __restrict__ tsb) {
    extern __shared__ __align__(16) unsigned char dsm[];
    // tsb (optional): per-CTA globaltimer stamps [start, routed, loop1, prologue2, tail1, sync1, loop2, tail2,
    // sync2, end] written by thread 0
    auto stamp = [&](int i) { if (tsb != nullptr && threadIdx.x == 0) tsb[blockIdx.x * 10 + i] = gtime(); };
    stamp(0);
    constexpr int SKP = MT * NTMAX * 128;
    constexpr int CSTR = MT * 32, SSTR = MT * 32;
    constexpr int ISTR_C = NKC * CSTR, ISTR_S = (NKC / 2) * SSTR;
    static_assert(PD % 2 == 0 && NKC % PD == 0, "PD");
    float* skp = reinterpret_cast<float*>(dsm);                    // [NW][2][SKP] parked split partials
    int* sm = reinterpret_cast<int*>(skp + NW * 2 * SKP);          // [META_H] routing table
    int* stos = sm + META_H;                                       // [rcap] token of slot
    int* ssor = stos + rcap;                                       // [rcap] slot of route
    int* su = ssor + rcap;                                         // [2 phases][2][NW] warp ranges
    float* red = reinterpret_cast<float*>(su + 4 * NW);           // [NW][16] finalize reduction
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    const int g = lane >> 2, c = lane & 3;
    route_cta<NW * 32>(ids, n_routes, TK, ls, lc, tpp, cwp, 0, sm, stos, ssor);
    stamp(1);
    const int n_act = sm[0];
    const int* cw = sm + 1 + 3 * ACTMAX;
    const int* cpw = sm + 1 + 4 * ACTMAX;
    uint4 wq[PD][MT];
    unsigned sq[PD / 2][MT];
    float acc[MT][NTMAX][4];
    const uint4* zr4 = reinterpret_cast<const uint4*>(zrow) + c * 2;

    // CTA-aligned stream-K range of this warp in phase K (sets su for the owner pass)
    auto range = [&](auto kc, int& u0, int& u1) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        constexpr int GPE = TG * (NKC / PD);
        const long long C = (long long)cpw[n_act] * GPE;
        auto grp_of_cost = [&](long long xc) -> int {
            if (xc >= C) return n_act * GPE;
            int lo = 0, hi = n_act - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if ((long long)cpw[mid] * GPE <= xc) lo = mid; else hi = mid - 1;
            }
            return lo * GPE + (int)((xc - (long long)cpw[lo] * GPE + cw[lo] - 1) / cw[lo]);
        };
        auto item_of_cost = [&](long long xc) -> int {
            if (xc >= C) return n_act * TG;
            int lo = 0, hi = n_act - 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if ((long long)cpw[mid] * GPE <= xc) lo = mid; else hi = mid - 1;
            }
            const long long ic = (long long)cw[lo] * (NKC / PD);
            const long long w = (xc - (long long)cpw[lo] * GPE + ic / 2) / ic;
            return lo * TG + (int)min(w, (long long)TG);
        };
        auto cost_of_item = [&](int it) -> long long {
            if (it >= n_act * TG) return C;
            const int a = it / TG;
            return (long long)cpw[a] * GPE + (long long)(it % TG) * cw[a] * (NKC / PD);
        };
        const int i0 = item_of_cost(C * blockIdx.x / gridDim.x);
        const int i1 = item_of_cost(C * (blockIdx.x + 1) / gridDim.x);
        const long long x0 = cost_of_item(i0), x1 = cost_of_item(i1);
        u0 = (wid == 0) ? i0 * 64 : grp_of_cost(x0 + (x1 - x0) * wid / NW) * PD;
        u1 = (wid == NW - 1) ? i1 * 64 : grp_of_cost(x0 + (x1 - x0) * (wid + 1) / NW) * PD;
        u0 = max(u0, i0 * 64); u1 = min(max(u1, u0), i1 * 64);
        if (lane == 0) { su[(K - 1) * 2 * NW + wid] = u0; su[(K - 1) * 2 * NW + NW + wid] = u1; }
    };
    auto cbase = [&](auto kc, int item) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        return (K == 1 ? c13 : c2) + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_C + lane;
    };
    auto sbase = [&](auto kc, int item) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        return (K == 1 ? s13 : s2) + ((size_t)sm[1 + item / TG] * TG + (item % TG)) * ISTR_S + lane;
    };
    auto prologue = [&](auto kc, int u0, int u1) {
        if (u0 >= u1) return;
        const uint4* cb = cbase(kc, u0 >> 6) + (u0 & 63) * CSTR;
        const unsigned* sb = sbase(kc, u0 >> 6) + ((u0 & 63) >> 1) * SSTR;
#pragma unroll
        for (int p = 0; p < PD; p++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(cb + p * CSTR + mt * 32);
#pragma unroll
        for (int p = 0; p < PD / 2; p++)
#pragma unroll
            for (int mt = 0; mt < MT; mt++) sq[p][mt] = ldw32(sb + p * SSTR + mt * 32);
    };
    // epilogue of a completed item (acc holds its full K sums)
    auto epi = [&](auto kc, int item) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        const int a = item / TG, tg = item % TG;
        const int cnt_e = sm[1 + ACTMAX + a], off_e = sm[1 + 2 * ACTMAX + a];
        const int nte = (cnt_e + 7) >> 3;
        const float gs_e = (K == 1 ? gs13 : gs2)[sm[1 + a]] * 128.f;
#pragma unroll
        for (int mt = 0; mt < MT; mt++) {
            const int T = tg * MT + mt;
            const int R0 = T * 16 + g;
            const float p0 = (K == 1) ? gs_e : pw[R0] * gs_e, p1 = (K == 1) ? gs_e : pw[R0 + 8] * gs_e;
#pragma unroll
            for (int nt = 0; nt < NTMAX; nt++)
                if (nt < nte) {
#pragma unroll
                    for (int l = 0; l < 2; l++) {
                        const int pos = nt * 8 + 2 * c + l;
                        if (pos < cnt_e) {
                            const float h0 = acc[mt][nt][l] * p0, h1 = acc[mt][nt][2 + l] * p1;
                            if (K == 1) {
                                interb[(size_t)(off_e + pos) * HD + T * 8 + g] =
                                    __float2bfloat16_rn(h0 / (1.f + __expf(-h0)) * h1);
                            } else {
                                zb[(size_t)(off_e + pos) * HD + R0] = __float2bfloat16_rn(h0);
                                zb[(size_t)(off_e + pos) * HD + R0 + 8] = __float2bfloat16_rn(h1);
                            }
                        }
                    }
                }
        }
    };
    auto loop = [&](auto kc, int u0, int u1) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        const uint4* bs4 = reinterpret_cast<const uint4*>(K == 1 ? x : interb);
        int cur_item = -1, NT = 1, pf_item = -1;
        const uint4* pf_c = c13;
        const unsigned* pf_s = s13;
        const uint4* brow[NTMAX];
        auto body = [&](auto ntc, int u) {
            constexpr int NTc = decltype(ntc)::value;
            const int kc0 = u & 63;
            const uint4* bb[NTc];
#pragma unroll
            for (int nt = 0; nt < NTc; nt++) bb[nt] = brow[nt] + kc0 * 8;
            const bool rf = (u + PD < u1);
            const uint4* wbase = pf_c + ((u + PD) & 63) * CSTR;
            const unsigned* sbase_ = pf_s + (((u + PD) & 63) >> 1) * SSTR;
#pragma unroll
            for (int p = 0; p < PD; p++) {
                uint4 bq[NTc][2];
#pragma unroll
                for (int nt = 0; nt < NTc; nt++) {
                    bq[nt][0] = ldb(bb[nt] + p * 8);
                    bq[nt][1] = ldb(bb[nt] + p * 8 + 1);
                }
                unsigned bsl[MT], bsh[MT];
#pragma unroll
                for (int mt = 0; mt < MT; mt++) {
                    const unsigned S = sfbf(sq[p >> 1][mt], p & 1);
                    bsl[mt] = blo2(S); bsh[mt] = bhi2(S);
                }
#pragma unroll
                for (int b = 0; b < 4; b++) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        unsigned d[4];
                        dqA<3>(u4c(wq[p][mt], b), d, mul);
                        const unsigned a0 = bmul2u(d[0], bsl[mt]), a1 = bmul2u(d[1], bsh[mt]);
                        const unsigned a2 = bmul2u(d[2], bsl[mt]), a3 = bmul2u(d[3], bsh[mt]);
#pragma unroll
                        for (int nt = 0; nt < NTc; nt++) {
                            const uint4& bv = bq[nt][b >> 1];
                            mma16816bf(acc[mt][nt], a0, a1, a2, a3, (b & 1) ? bv.z : bv.x, (b & 1) ? bv.w : bv.y);
                        }
                    }
                }
                if (rf) {
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) wq[p][mt] = ldw(wbase + p * CSTR + mt * 32);
                    if (p & 1) {
#pragma unroll
                        for (int mt = 0; mt < MT; mt++) sq[p >> 1][mt] = ldw32(sbase_ + (p >> 1) * SSTR + mt * 32);
                    }
                }
            }
        };
#pragma unroll 1
        for (int u = u0; u < u1; u += PD) {
            const int item = u >> 6;
            if (item != cur_item) {
                cur_item = item;
                const int a = item / TG;
                const int cnt = sm[1 + ACTMAX + a], off = sm[1 + 2 * ACTMAX + a];
                NT = (cnt + 7) >> 3;
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++) {
                    const int pos = nt * 8 + g;
                    brow[nt] = (pos < cnt) ? bs4 + (size_t)(K == 1 ? stos[off + pos] : off + pos) * (HD / 8) + c * 2
                                           : zr4;
                }
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                        for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
            }
            const int un = u + PD;
            if (un < u1 && (un >> 6) != pf_item) {
                pf_item = un >> 6;
                pf_c = cbase(kc, pf_item);
                pf_s = sbase(kc, pf_item);
            }
            if (NTMAX == 1 || NT == 1) body(std::integral_constant<int, 1>{}, u);
            else body(std::integral_constant<int, (NTMAX > 1 ? 2 : 1)>{}, u);
            if (((u + PD) & 63) != 0 && u + PD < u1) continue;
            const int istart = item << 6;
            if (istart >= u0 && istart + 64 <= u1) { epi(kc, item); continue; }
            float* q = skp + (wid * 2 + (istart < u0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
            for (int mt = 0; mt < MT; mt++)
#pragma unroll
                for (int nt = 0; nt < NTMAX; nt++)
                    if (nt < NT)
                        *reinterpret_cast<float4*>(q + (mt * NTMAX + nt) * 128) =
                            make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
        }
    };
    // owners: the warp holding a shared item's last unit sums the parked partials (its FIRST item)
    auto tail = [&](auto kc, int u0, int u1) {
        constexpr int K = decltype(kc)::value;
        constexpr int TG = (K == 1 ? 512 : 256) / MT;
        __syncthreads();
        if (u0 < u1 && (u0 & 63) != 0) {
            const int item = u0 >> 6, istart = item << 6;
            if (istart + 64 <= u1) {
                const int ntk = (sm[1 + ACTMAX + item / TG] + 7) >> 3;
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
#pragma unroll
                    for (int nt = 0; nt < NTMAX; nt++)
#pragma unroll
                        for (int j = 0; j < 4; j++) acc[mt][nt][j] = 0.f;
                for (int w = wid; w >= 0; w--) {
                    const int a0 = su[(K - 1) * 2 * NW + w], a1 = su[(K - 1) * 2 * NW + NW + w];
                    if (a0 >= a1) continue;
                    if (a1 <= istart) break;
                    const float* q = skp + (w * 2 + (istart < a0 ? 0 : 1)) * SKP + lane * 4;
#pragma unroll
                    for (int mt = 0; mt < MT; mt++)
#pragma unroll
                        for (int nt = 0; nt < NTMAX; nt++)
                            if (nt < ntk) {
                                const float4 v = *reinterpret_cast<const float4*>(q + (mt * NTMAX + nt) * 128);
                                acc[mt][nt][0] += v.x; acc[mt][nt][1] += v.y;
                                acc[mt][nt][2] += v.z; acc[mt][nt][3] += v.w;
                            }
                }
                epi(kc, item);
            }
        }
    };
    if (n_act > 0) {
        using I1 = std::integral_constant<int, 1>;
        using I2 = std::integral_constant<int, 2>;
        int u0a, u1a, u0b, u1b;
        range(I1{}, u0a, u1a);
        prologue(I1{}, u0a, u1a);
        loop(I1{}, u0a, u1a);
        stamp(2);
        range(I2{}, u0b, u1b);
        prologue(I2{}, u0b, u1b);          // down-phase weights stream in under the gate/up tail + barrier
        stamp(3);
        tail(I1{}, u0a, u1a);
        stamp(4);
        grid_sync(gbar, gridDim.x);        // every intermediate row complete
        stamp(5);
        loop(I2{}, u0b, u1b);
        stamp(6);
        tail(I2{}, u0b, u1b);
        stamp(7);
        grid_sync(gbar, gridDim.x);        // every z row complete
        stamp(8);
    }
    // finalize: CTA b -> tokens b, b + grid, ...; thread -> 16 columns
    const int c0 = threadIdx.x * 16;
    for (int t = blockIdx.x; t < M; t += gridDim.x) {
        float o[16];
#pragma unroll
        for (int i = 0; i < 16; i++) o[i] = 0.f;
        for (int j = 0; j < TK; j++) {
            const int s = ssor[t * TK + j];
            float ss = 0.f;
            if (s >= 0) {
                const uint4* zp = reinterpret_cast<const uint4*>(zb + (size_t)s * HD + c0);
#pragma unroll
                for (int q = 0; q < 2; q++) {
                    const uint4 v = zp[q];
                    const unsigned w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int i = 0; i < 4; i++) {
                        const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[i]));
                        ss += f.x * f.x + f.y * f.y;
                    }
                }
            }
#pragma unroll
            for (int ofs = 16; ofs > 0; ofs >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, ofs);
            if (lane == 0) red[wid * 16 + j] = ss;
        }
        __syncthreads();
        for (int j = 0; j < TK; j++) {
            const int s = ssor[t * TK + j];
            if (s < 0) continue;
            float ss = 0.f;
#pragma unroll
            for (int w = 0; w < NW; w++) ss += red[w * 16 + j];
            const float cf = tw[t * TK + j] * rsqrtf(ss * (1.f / HD) + 1e-8f);
            const uint4* zp = reinterpret_cast<const uint4*>(zb + (size_t)s * HD + c0);
#pragma unroll
            for (int q = 0; q < 2; q++) {
                const uint4 v = zp[q];
                const unsigned w4[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w4[i]));
                    o[q * 8 + i * 2] += cf * f.x;
                    o[q * 8 + i * 2 + 1] += cf * f.y;
                }
            }
        }
        __align__(16) __nv_bfloat162 ob[8];
#pragma unroll
        for (int i = 0; i < 8; i++) ob[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
        uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * HD + c0);
        op[0] = *reinterpret_cast<uint4*>(&ob[0]);
        op[1] = *reinterpret_cast<uint4*>(&ob[4]);
        __syncthreads();
    }
    stamp(9);
}

template <int BF>
__global__ void __launch_bounds__(256) rk3_kernel(
    const int* __restrict__ slot_of_route, const float* __restrict__ tw,
    const float* __restrict__ ssq, const __half* __restrict__ zb,
    __nv_bfloat16* __restrict__ out, int TK, int pdl) {
    // all of a thread's z loads and the per-route sum-of-squares loads go out together after the PDL wait
    // (one L2 round trip instead of one per route)
    const int t = blockIdx.x, cb = blockIdx.y, tid = threadIdx.x;
    __shared__ float coef[16];
    __shared__ int sl[16];
    int s = -1;
    float twv = 0.f;
    if (tid < TK) { s = slot_of_route[t * TK + tid]; twv = tw[t * TK + tid]; sl[tid] = s; }
    __syncthreads();
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");   // ssq / zb come from rg<2>
    const int c0 = cb * 1024 + tid * 4;
    uint2 v[16];
#pragma unroll
    for (int j = 0; j < 16; j++) {
        v[j] = make_uint2(0u, 0u);
        if (j < TK) {
            const int sj = sl[j];
            if (sj >= 0) v[j] = *reinterpret_cast<const uint2*>(zb + (size_t)sj * HD + c0);
        }
    }
    if (tid < TK) coef[tid] = (s >= 0) ? twv * rsqrtf(ssq[s] * (1.f / HD) + 1e-8f) : 0.f;
    __syncthreads();
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int j = 0; j < 16; j++) {
        if (j < TK && sl[j] >= 0) {
            const float cf = coef[j];
            const float2 f0 = BF ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[j].x))
                                 : __half22float2(*reinterpret_cast<const __half2*>(&v[j].x));
            const float2 f1 = BF ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v[j].y))
                                 : __half22float2(*reinterpret_cast<const __half2*>(&v[j].y));
            a0 += cf * f0.x; a1 += cf * f0.y; a2 += cf * f1.x; a3 += cf * f1.y;
        }
    }
    __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(out + (size_t)t * HD + c0);
    op[0] = __floats2bfloat162_rn(a0, a1);
    op[1] = __floats2bfloat162_rn(a2, a3);
}

// ZF finalize: one CTA per token, 256 threads x 16 columns. Pass 1: per-route sum of squares of the complete
// fp32 z rows (block reduce); pass 2: out = sum_j tw_j * rsqrt(ssq_j / HD + eps) * z_j (L1-resident re-read),
// then the z rows are re-zeroed (self-cleaning for the next call / graph replay).
__global__ void __launch_bounds__(256) rk3z_kernel(
    const int* __restrict__ slot_of_route, const float* __restrict__ tw, float* __restrict__ zf,
    __nv_bfloat16* __restrict__ out, int TK, int pdl) {
    const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __shared__ int sl[16];
    __shared__ float twv[16], coef[16];
    __shared__ float red[8][16];
    if (tid < TK) { sl[tid] = slot_of_route[t * TK + tid]; twv[tid] = tw[t * TK + tid]; }
    if (pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
    __syncthreads();
    const int c0 = tid * 16;
    for (int j = 0; j < TK; j++) {
        const int s = sl[j];
        float ss = 0.f;
        if (s >= 0) {
            const float4* zp = reinterpret_cast<const float4*>(zf + (size_t)s * HD + c0);
#pragma unroll
            for (int q = 0; q < 4; q++) {
                const float4 v = zp[q];
                ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) red[wid][j] = ss;
    }
    __syncthreads();
    if (tid < TK) {
        float ss = 0.f;
#pragma unroll
        for (int w = 0; w < 8; w++) ss += red[w][tid];
        coef[tid] = (sl[tid] >= 0) ? twv[tid] * rsqrtf(ss * (1.f / HD) + 1e-8f) : 0.f;
    }
    __syncthreads();
    float o[16];
#pragma unroll
    for (int i = 0; i < 16; i++) o[i] = 0.f;
    for (int j = 0; j < TK; j++) {
        const int s = sl[j];
        if (s < 0) continue;
        const float cf = coef[j];
        float4* zp = reinterpret_cast<float4*>(zf + (size_t)s * HD + c0);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float4 v = zp[q];
            o[4 * q] += cf * v.x; o[4 * q + 1] += cf * v.y; o[4 * q + 2] += cf * v.z; o[4 * q + 3] += cf * v.w;
            __stcg(zp + q, make_float4(0.f, 0.f, 0.f, 0.f));
        }
    }
    __align__(16) __nv_bfloat162 ob[8];
#pragma unroll
    for (int i = 0; i < 8; i++) ob[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
    uint4* op = reinterpret_cast<uint4*>(out + (size_t)t * HD + c0);
    op[0] = *reinterpret_cast<uint4*>(&ob[0]);
    op[1] = *reinterpret_cast<uint4*>(&ob[4]);
}

static Mul mk_mul(int bf = 0) { return Mul{2u, 16u, 32u, 8u, 512u, 4096u, bf ? 0x1084u : 0x204u, 0x42u}; }

void rk0(torch::Tensor ids, torch::Tensor x, torch::Tensor xbt, torch::Tensor meta,
         torch::Tensor tok_of_slot, torch::Tensor slot_of_route, torch::Tensor ssq,
         int64_t TK, int64_t ls, int64_t lc, int64_t tpp, int64_t cwp, int64_t xconv, int64_t hot_min) {
    const int M = (int)x.size(0);
    const int n_routes = M * (int)TK;
    const unsigned nb = xconv ? 1u + (unsigned)((M * 512 + 255) / 256) : 1u;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(nb);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    attr[0].val.sharedMemCarveout = 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    cudaLaunchKernelEx(&cfg, rk0_kernel,
        (const int*)ids.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        reinterpret_cast<__half*>(xbt.data_ptr()), meta.data_ptr<int>(),
        tok_of_slot.data_ptr<int>(), slot_of_route.data_ptr<int>(), ssq.data_ptr<float>(),
        n_routes, (int)TK, (int)ls, (int)lc, M, (int)tpp, (int)cwp, (int)hot_min);
}

template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int PDL, int NTMAX, int BF, int ZF, int SKC, int BPF,
          int WD>
void launch_rg(torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw,
               torch::Tensor meta, torch::Tensor tok_of_slot, torch::Tensor bsrc, torch::Tensor dst,
               torch::Tensor part, torch::Tensor tcnt, torch::Tensor ssq, int nblk, int cwp,
               torch::Tensor zrow) {
    const __half* zr = reinterpret_cast<const __half*>(zrow.data_ptr());
    const uint4* c = reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>());
    const uint4* s = reinterpret_cast<const uint4*>(sfs.data_ptr());
    const __half* b = reinterpret_cast<const __half*>(bsrc.data_ptr());
    __half* d = reinterpret_cast<__half*>(dst.data_ptr());
    auto kern = rg_kernel<KIND, NW, OCC, MT, PD, L2P, PDL, NTMAX, BF, ZF, SKC, BPF, WD>;
    // 2 CTAs/SM * 38 KB = 76 KB/SM <= 100 KB SMEM tier (carveout 42%), giving 156 KB L1 instead of 28 KB
    constexpr int kRgCarve = (OCC * 38 <= 30) ? 14 : (OCC * 38 <= 62) ? 28 : (OCC * 38 <= 98) ? 42 : 57;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[2];
    attr[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    attr[0].val.sharedMemCarveout = kRgCarve;
    attr[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[1].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = PDL ? 2 : 1;
    cudaLaunchKernelEx(&cfg, kern, c, s, (const float*)gs.data_ptr<float>(),
                       (const float*)pw.data_ptr<float>(), (const int*)meta.data_ptr<int>(),
                       (const int*)tok_of_slot.data_ptr<int>(), b, d, part.data_ptr<float>(),
                       tcnt.data_ptr<int>(), ssq.data_ptr<float>(), mk_mul(BF), cwp, zr);
}

template <int NW, int OCC, int MT, int PD, int L2P, int NTMAX>
void launch_rgf(torch::Tensor c13, torch::Tensor s13, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs13,
                torch::Tensor gs2, torch::Tensor pw, torch::Tensor meta, torch::Tensor tok_of_slot,
                torch::Tensor x, torch::Tensor interb, torch::Tensor zb, torch::Tensor ssq, int nblk, int cwp,
                torch::Tensor zrow) {
    auto kern = rgf_kernel<NW, OCC, MT, PD, L2P, NTMAX>;
    int per_sm = 0, nsm = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NW * 32, 0);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    TORCH_CHECK(nblk <= per_sm * nsm, "rgf: grid ", nblk, " not co-resident (", per_sm, " x ", nsm, ")");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    int* mp = meta.data_ptr<int>();
    cudaLaunchKernelEx(&cfg, kern,
        reinterpret_cast<const uint4*>(c13.data_ptr<uint8_t>()), reinterpret_cast<const uint4*>(s13.data_ptr()),
        reinterpret_cast<const uint4*>(c2.data_ptr<uint8_t>()), reinterpret_cast<const uint4*>(s2.data_ptr()),
        (const float*)gs13.data_ptr<float>(), (const float*)gs2.data_ptr<float>(), (const float*)pw.data_ptr<float>(),
        (const int*)mp, (const int*)tok_of_slot.data_ptr<int>(),
        reinterpret_cast<const __half*>(x.data_ptr()), reinterpret_cast<__half*>(interb.data_ptr()),
        reinterpret_cast<__half*>(zb.data_ptr()), ssq.data_ptr<float>(), mp + META_H, mk_mul(1), cwp,
        reinterpret_cast<const __half*>(zrow.data_ptr()));
}

template <int KIND, int NW, int OCC, int MT, int PD, int L2P, int NTMAX, int BPF>
void launch_rgr(torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw, torch::Tensor ids,
                torch::Tensor meta, torch::Tensor sor, torch::Tensor bsrc, torch::Tensor dst, torch::Tensor ssq,
                int nblk, int cwp, torch::Tensor zrow, int TK, int ls, int lc, int tpp, int hot_min) {
    auto kern = rgr_kernel<KIND, NW, OCC, MT, PD, L2P, NTMAX, BPF>;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)nblk);
    cfg.blockDim = dim3(NW * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = (KIND == 2) ? 1 : 0;      // KIND 1 is the call's first kernel: plain stream order
    const int n_routes = (int)ids.numel();
    cudaLaunchKernelEx(&cfg, kern,
        reinterpret_cast<const uint4*>(codes.data_ptr<uint8_t>()), reinterpret_cast<const uint4*>(sfs.data_ptr()),
        (const float*)gs.data_ptr<float>(), (const float*)pw.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
        meta.data_ptr<int>(), sor.data_ptr<int>(), reinterpret_cast<const __half*>(bsrc.data_ptr()),
        reinterpret_cast<__half*>(dst.data_ptr()), ssq.data_ptr<float>(), mk_mul(1), cwp,
        reinterpret_cast<const __half*>(zrow.data_ptr()), n_routes, TK, ls, lc, tpp, hot_min);
}

template <int NW, int OCC, int MT, int PD, int NTMAX>
void launch_rgp(torch::Tensor c13, torch::Tensor s13, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs13,
                torch::Tensor gs2, torch::Tensor pw, torch::Tensor ids, torch::Tensor tw, torch::Tensor x,
                torch::Tensor interb, torch::Tensor zb, torch::Tensor out, torch::Tensor gbar, int nblk, int cwp,
                torch::Tensor zrow, int TK, int ls, int lc, int tpp, torch::Tensor tsb) {
    auto kern = rgp_kernel<NW, OCC, MT, PD, NTMAX>;
    const int n_routes = (int)ids.numel();
    const int rcap = (n_routes + 31) & ~31;
    const int M = (int)out.size(0);
    const size_t smem = (size_t)NW * 2 * MT * NTMAX * 128 * 4 + (size_t)(META_H + 2 * rcap + 4 * NW) * 4 + NW * 16 * 4;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
    int per_sm = 0, nsm = 0, dev = 0;
    cudaGetDevice(&dev);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kern, NW * 32, smem);
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
    TORCH_CHECK(nblk <= per_sm * nsm, "rgp: grid ", nblk, " not co-resident (", per_sm, " x ", nsm, ")");
    kern<<<(unsigned)nblk, NW * 32, smem, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(c13.data_ptr<uint8_t>()), reinterpret_cast<const unsigned*>(s13.data_ptr()),
        reinterpret_cast<const uint4*>(c2.data_ptr<uint8_t>()), reinterpret_cast<const unsigned*>(s2.data_ptr()),
        (const float*)gs13.data_ptr<float>(), (const float*)gs2.data_ptr<float>(), (const float*)pw.data_ptr<float>(),
        (const int*)ids.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(interb.data_ptr()),
        reinterpret_cast<__nv_bfloat16*>(zb.data_ptr()), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        gbar.data_ptr<int>(), mk_mul(1), cwp, reinterpret_cast<const __half*>(zrow.data_ptr()),
        n_routes, rcap, TK, ls, lc, tpp, M,
        tsb.numel() >= (int64_t)nblk * 10 ? reinterpret_cast<unsigned long long*>(tsb.data_ptr<int64_t>()) : nullptr);
}

void rgp(int64_t vid, torch::Tensor c13, torch::Tensor s13, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs13,
         torch::Tensor gs2, torch::Tensor pw, torch::Tensor ids, torch::Tensor tw, torch::Tensor x, torch::Tensor interb,
         torch::Tensor zb, torch::Tensor out, torch::Tensor gbar, int64_t nblk, int64_t cwp, torch::Tensor zrow,
         int64_t TK, int64_t ls, int64_t lc, int64_t tpp, torch::Tensor tsb) {
    switch (vid) {
//@@RGPSWITCH@@
        default: TORCH_CHECK(false, "bad rgp variant");
    }
}

void rgr(int64_t vid, torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw, torch::Tensor ids,
         torch::Tensor meta, torch::Tensor sor, torch::Tensor bsrc, torch::Tensor dst, torch::Tensor ssq, int64_t nblk,
         int64_t cwp, torch::Tensor zrow, int64_t TK, int64_t ls, int64_t lc, int64_t tpp, int64_t hot_min) {
    switch (vid) {
//@@RGRSWITCH@@
        default: TORCH_CHECK(false, "bad rgr variant");
    }
}

void rgf(int64_t vid, torch::Tensor c13, torch::Tensor s13, torch::Tensor c2, torch::Tensor s2, torch::Tensor gs13,
         torch::Tensor gs2, torch::Tensor pw, torch::Tensor meta, torch::Tensor tok_of_slot, torch::Tensor x,
         torch::Tensor interb, torch::Tensor zb, torch::Tensor ssq, int64_t nblk, int64_t cwp, torch::Tensor zrow) {
    switch (vid) {
//@@RGFSWITCH@@
        default: TORCH_CHECK(false, "bad rgf variant");
    }
}

void rg(int64_t vid, torch::Tensor codes, torch::Tensor sfs, torch::Tensor gs, torch::Tensor pw,
        torch::Tensor meta, torch::Tensor tok_of_slot, torch::Tensor bsrc, torch::Tensor dst,
        torch::Tensor part, torch::Tensor tcnt, torch::Tensor ssq, int64_t nblk, int64_t cwp,
        torch::Tensor zrow) {
    switch (vid) {
//@@RGSWITCH@@
        default: TORCH_CHECK(false, "bad rg variant");
    }
}

void rk3z(torch::Tensor slot_of_route, torch::Tensor tw, torch::Tensor zf, torch::Tensor out, int64_t TK,
          int64_t pdl) {
    const int M = (int)out.size(0);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)M);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    cudaLaunchKernelEx(&cfg, rk3z_kernel, (const int*)slot_of_route.data_ptr<int>(),
                       (const float*)tw.data_ptr<float>(), zf.data_ptr<float>(),
                       reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()), (int)TK, (int)pdl);
}

void rk3(torch::Tensor slot_of_route, torch::Tensor tw, torch::Tensor ssq, torch::Tensor zb,
         torch::Tensor out, int64_t TK, int64_t pdl, int64_t bf) {
    const int M = (int)out.size(0);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3((unsigned)M, 4);
    cfg.blockDim = dim3(256);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = pdl ? 1 : 0;
    const __half* zp = reinterpret_cast<const __half*>(zb.data_ptr());
    __nv_bfloat16* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
    if (bf)
        cudaLaunchKernelEx(&cfg, rk3_kernel<1>, (const int*)slot_of_route.data_ptr<int>(),
                           (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
                           (int)TK, (int)pdl);
    else
        cudaLaunchKernelEx(&cfg, rk3_kernel<0>, (const int*)slot_of_route.data_ptr<int>(),
                           (const float*)tw.data_ptr<float>(), (const float*)ssq.data_ptr<float>(), zp, op,
                           (int)TK, (int)pdl);
}
"""

PIPE_CPP = (
    "void rk0(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);\n"
    "void rg(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, "
    "torch::Tensor);\n"
    "void rk3(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, "
    "int64_t);\n"
    "void rk3z(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t);\n"
    "void rgf(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "int64_t, int64_t, torch::Tensor);\n"
    "void rgr(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, torch::Tensor, int64_t, int64_t, "
    "int64_t, int64_t, int64_t);\n"
    "void rgp(int64_t, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "torch::Tensor, int64_t, int64_t, torch::Tensor, int64_t, int64_t, int64_t, int64_t, torch::Tensor);")

RG_KEYS = ("KIND", "NW", "OCC", "MT", "PD", "L2P", "PDL", "NTM", "BF", "ZF", "SKC", "BPF", "WD")

def pipe_source(rg_variants, rgf_variants=(), rgr_variants=(), rgp_variants=()):
    sw = []
    for i, d in enumerate(rg_variants):
        targs = ", ".join(str(d.get(k, 0)) for k in RG_KEYS)
        sw.append(f"        case {i}: launch_rg<{targs}>(codes, sfs, gs, pw, meta, tok_of_slot, bsrc, "
                  f"dst, part, tcnt, ssq, (int)nblk, (int)cwp, zrow); break;")
    swf = []
    for i, d in enumerate(rgf_variants):
        targs = ", ".join(str(d.get(k, 0)) for k in RGF_KEYS)
        swf.append(f"        case {i}: launch_rgf<{targs}>(c13, s13, c2, s2, gs13, gs2, pw, meta, tok_of_slot, x, "
                   f"interb, zb, ssq, (int)nblk, (int)cwp, zrow); break;")
    swr = []
    for i, d in enumerate(rgr_variants):
        targs = ", ".join(str(d.get(k, 0)) for k in RGR_KEYS)
        swr.append(f"        case {i}: launch_rgr<{targs}>(codes, sfs, gs, pw, ids, meta, sor, bsrc, dst, ssq, "
                   f"(int)nblk, (int)cwp, zrow, (int)TK, (int)ls, (int)lc, (int)tpp, (int)hot_min); break;")
    swp = []
    for i, d in enumerate(rgp_variants):
        targs = ", ".join(str(d.get(k, 0)) for k in RGP_KEYS)
        swp.append(f"        case {i}: launch_rgp<{targs}>(c13, s13, c2, s2, gs13, gs2, pw, ids, tw, x, interb, zb, out, "
                   f"gbar, (int)nblk, (int)cwp, zrow, (int)TK, (int)ls, (int)lc, (int)tpp, tsb); break;")
    return (RDM_PIPE_SRC.replace("//@@RGSWITCH@@", "\n".join(sw)).replace("//@@RGFSWITCH@@", "\n".join(swf))
            .replace("//@@RGRSWITCH@@", "\n".join(swr)).replace("//@@RGPSWITCH@@", "\n".join(swp)))

def w13_tile_perm(t, I=4096):
    """[E, 2I, X] rows (gate 0..I-1, up I..2I-1) -> m16 tiles [gate 8T..8T+7 | up 8T..8T+7]."""
    E, R2, X = t.shape
    v = t.view(E, 2, I // 8, 8, X)            # e, (gate|up), T, g, X
    return v.permute(0, 2, 1, 3, 4).reshape(E, R2, X).contiguous()

def _fold_scales(w_u8, sf_u8):
    """bf16 path, exact: a zero-scale block gets zero codes, a negative scale moves its sign into
    the block's 16 codes (same dequantized values), so every scale is positive for E5M3.
    w_u8 [E, R, 2048], sf_u8 [E, R, 256] uint8 -> (w, sf)."""
    neg = (sf_u8 & 0x80) != 0
    zero = (sf_u8 & 0x7F) == 0
    w = w_u8.reshape(*w_u8.shape[:-1], 256, 8)
    w = torch.where(neg.unsqueeze(-1), w ^ 0x88, w)
    w = torch.where(zero.unsqueeze(-1), torch.zeros_like(w), w)
    sf = torch.where(zero, torch.full_like(sf_u8, 0x38), sf_u8 & 0x7F)
    return w.reshape(w_u8.shape).contiguous(), sf.contiguous()

def rd_prepare(weights, mts=(1,), bf=0):
    """Pack W13/W2 (all experts) once per MT in mts (keys rd_*_m<MT>); allocate the shared
    self-cleaning stream-K buffers (sized for any MT: items * MT is constant).
    bf: bf16 path (k-permuted DQ=3 codes + E5M3 scale words)."""
    w13 = weights["w13"].view(torch.uint8)
    sf13 = weights["w13_sf"].view(torch.uint8)
    w2 = weights["w2"].view(torch.uint8)
    sf2 = weights["w2_sf"].view(torch.uint8)
    dev = w13.device
    st = {}
    w13p, sf13p = w13_tile_perm(w13), w13_tile_perm(sf13)
    if bf:
        w13p, sf13p = _fold_scales(w13p, sf13p)
        w2b, sf2b = _fold_scales(w2.contiguous(), sf2.contiguous())
    for mt in sorted(set(mts)):
        if bf:
            st[f"rd_c13_m{mt}"] = rd_pack_codes_k(w13p, mt, dq=3)
            st[f"rd_s13_m{mt}"] = rd_pack_sf_k(sf13p, mt, dq=3)
            st[f"rd_c2_m{mt}"] = rd_pack_codes_k(w2b, mt, dq=3)
            st[f"rd_s2_m{mt}"] = rd_pack_sf_k(sf2b, mt, dq=3)
        else:
            st[f"rd_c13_m{mt}"] = rd_pack_codes(w13p, mt, dq=2)
            st[f"rd_s13_m{mt}"] = rd_pack_sf(sf13p, mt)
            st[f"rd_c2_m{mt}"] = rd_pack_codes(w2.contiguous(), mt, dq=2)
            st[f"rd_s2_m{mt}"] = rd_pack_sf(sf2.contiguous(), mt)
    del w13p, sf13p
    if bf:
        del w2b, sf2b
    st["rd_gs13"] = weights["w13_gs"].float().contiguous()
    st["rd_gs2"] = weights["w2_gs"].float().contiguous()
    st["rd_pw"] = (1.0 + weights["post_norm_w"].float()).contiguous()
    A, RM = RD_ACTMAX, RD_RMAX
    st["rd_part1"] = torch.zeros(A * 512 * 4 * 128, dtype=torch.float32, device=dev)
    st["rd_tcnt1"] = torch.zeros(A * 512, dtype=torch.int32, device=dev)
    st["rd_part2"] = torch.zeros(A * 256 * 4 * 128, dtype=torch.float32, device=dev)
    st["rd_tcnt2"] = torch.zeros(A * 256, dtype=torch.int32, device=dev)
    st["rd_meta"] = torch.zeros(2 + 5 * A + 1 + 3 * 32 + A, dtype=torch.int32, device=dev)   # META_T
    st["rd_tos"] = torch.zeros(RM, dtype=torch.int32, device=dev)
    st["rd_sor"] = torch.zeros(RM, dtype=torch.int32, device=dev)
    st["rd_ssq"] = torch.zeros(RM, dtype=torch.float32, device=dev)
    st["rd_zero"] = torch.zeros(4096, dtype=torch.float16, device=dev)   # B row of absent tokens
    st["rd_gbar"] = torch.zeros(2, dtype=torch.int32, device=dev)   # persistent kernel grid barrier
    return st

RD_CW = 8 | (12 << 10) | (14 << 20)

RD_ACTMAX = 192

RD_RMAX = 2048

def rd_forward(ext, st, x, ids, tw, ls, lc, TK, v1, v2, nblk1, nblk2, cwp=RD_CW, pdl3=0, ntm=2,
               mt1=1, mt2=1, bf=0, hot_min=0, hmt=1, hblk=132, zf=0, fuse=-1, rte=-1, hvar=0, persist=-1, tsb=None,
               **_):
    """x [M,4096] bf16, ids [M,TK] int32, tw [M,TK] fp32 -> out [M,4096] bf16 (M*TK <= RD_RMAX).
    bf: bf16 activations end to end (x read in place, bf16 intermediate and z rows).
    hot_min > 0: experts with >= hot_min routes run in the hot mainloop (ext.rgh, kinds 3/4)."""
    if hot_min > 0 and not hasattr(ext, "rgh"):
        raise RuntimeError("hot_min > 0 needs the hot mainloop (rgh) in the extension")
    M = x.shape[0]
    dev = x.device
    R = M * TK
    adt = torch.bfloat16 if bf else torch.float16
    xbt = st["rd_zero"] if bf else torch.empty((M, 4096), dtype=torch.float16, device=dev)
    interb = torch.empty((R, 4096), dtype=adt, device=dev)
    if zf and "rd_zf" not in st:
        st["rd_zf"] = torch.zeros((RD_RMAX, 4096), dtype=torch.float32, device=dev)
    zb = st["rd_zf"] if zf else torch.empty((R, 4096), dtype=adt, device=dev)
    out = torch.empty((M, 4096), dtype=torch.bfloat16, device=dev)
    if persist >= 0:                      # one persistent launch: routing, both GEMMs, finalize (bf16, SKC)
        ext.rgp(persist, st[f"rd_c13_m{mt1}"], st[f"rd_s13_m{mt1}"], st[f"rd_c2_m{mt1}"], st[f"rd_s2_m{mt1}"],
                st["rd_gs13"], st["rd_gs2"], st["rd_pw"], ids, tw, x, interb, zb, out, st["rd_gbar"], nblk1, cwp,
                st["rd_zero"], TK, ls, lc, 8 * ntm, tsb if tsb is not None else st["rd_tos"][:0].long())
        return out
    if rte >= 0:                          # self-routing GEMMs (bf16, SKC): rgr variants rte (gate/up), rte + 1
        ext.rgr(rte, st[f"rd_c13_m{mt1}"], st[f"rd_s13_m{mt1}"], st["rd_gs13"], st["rd_pw"], ids, st["rd_meta"],
                st["rd_sor"], x, interb, st["rd_ssq"], nblk1, cwp, st["rd_zero"], TK, ls, lc, 8 * ntm, hot_min)
        if hot_min > 0:
            ext.rgh(3 + 16 * hvar, st[f"rd_c13_m{hmt}"], st[f"rd_s13_m{hmt}"], st["rd_gs13"], st["rd_pw"],
                    st["rd_meta"], st["rd_tos"], x, interb, st["rd_ssq"], hblk, st["rd_part1"], st["rd_tcnt1"])
        ext.rgr(rte + 1, st[f"rd_c2_m{mt2}"], st[f"rd_s2_m{mt2}"], st["rd_gs2"], st["rd_pw"], ids, st["rd_meta"],
                st["rd_sor"], interb, zb, st["rd_ssq"], nblk2, cwp, st["rd_zero"], TK, ls, lc, 8 * ntm, hot_min)
        if hot_min > 0:
            ext.rgh(4 + 16 * hvar, st[f"rd_c2_m{hmt}"], st[f"rd_s2_m{hmt}"], st["rd_gs2"], st["rd_pw"],
                    st["rd_meta"], st["rd_tos"], interb, zb, st["rd_ssq"], hblk, st["rd_part2"], st["rd_tcnt2"])
        ext.rk3(st["rd_sor"], tw, st["rd_ssq"], zb, out, TK, pdl3, bf)
        return out
    ext.rk0(ids, x, xbt, st["rd_meta"], st["rd_tos"], st["rd_sor"], st["rd_ssq"], TK, ls, lc, 8 * ntm, cwp,
            0 if bf else 1, hot_min)
    if fuse >= 0:                         # fused gate/up + down (bf16, SKC): rgf variant index = fuse
        ext.rgf(fuse, st[f"rd_c13_m{mt1}"], st[f"rd_s13_m{mt1}"], st[f"rd_c2_m{mt1}"], st[f"rd_s2_m{mt1}"],
                st["rd_gs13"], st["rd_gs2"], st["rd_pw"], st["rd_meta"], st["rd_tos"], x, interb, zb,
                st["rd_ssq"], nblk1, cwp, st["rd_zero"])
        ext.rk3(st["rd_sor"], tw, st["rd_ssq"], zb, out, TK, pdl3, bf)
        return out
    ext.rg(v1, st[f"rd_c13_m{mt1}"], st[f"rd_s13_m{mt1}"], st["rd_gs13"], st["rd_pw"], st["rd_meta"], st["rd_tos"],
           x if bf else xbt, interb, st["rd_part1"], st["rd_tcnt1"], st["rd_ssq"], nblk1, cwp, st["rd_zero"])
    if hot_min > 0:
        ext.rgh(3 + 16 * hvar, st[f"rd_c13_m{hmt}"], st[f"rd_s13_m{hmt}"], st["rd_gs13"], st["rd_pw"], st["rd_meta"],
                st["rd_tos"], x, interb, st["rd_ssq"], hblk, st["rd_part1"], st["rd_tcnt1"])
    ext.rg(v2, st[f"rd_c2_m{mt2}"], st[f"rd_s2_m{mt2}"], st["rd_gs2"], st["rd_pw"], st["rd_meta"], st["rd_tos"],
           interb, zb, st["rd_part2"], st["rd_tcnt2"], st["rd_ssq"], nblk2, cwp, st["rd_zero"])
    if hot_min > 0:
        ext.rgh(4 + 16 * hvar, st[f"rd_c2_m{hmt}"], st[f"rd_s2_m{hmt}"], st["rd_gs2"], st["rd_pw"], st["rd_meta"],
                st["rd_tos"], interb, zb, st["rd_ssq"], hblk, st["rd_part2"], st["rd_tcnt2"])
    if zf:
        ext.rk3z(st["rd_sor"], tw, zb, out, TK, pdl3)
    else:
        ext.rk3(st["rd_sor"], tw, st["rd_ssq"], zb, out, TK, pdl3, bf)
    return out
''', 'pg_rdm_inline', 'exec'), _pgrdm_ns)
pg_rdm = _types.SimpleNamespace(**_pgrdm_ns)
_pghk_ns = {'rdm': pg_rdm}
exec(compile(r'''"""prefill-gemm (wave-12): tiny-expert hook for the prefill pg MoE path.

Experts with 1..LIM routes (PG_HOOK_LIM, default 16) leave pg's live list and run on a decode engine as one compact
problem: one virtual token per tiny route (its pre-expert-normalized x row, its expert as the only choice), MCAP rows
(PG_HOOK_MCAP) with ids -1 as padding, so the launches are graph-safe for any routing. The engine writes plain
expert-output rows by slot, which are scattered into pg's y rows (t * 8 + k): post_expert is unchanged, every
activation stays bf16 (H1). First engine (stand-in): rd9c's rdm register-direct NVFP4 kernels (pg_rdm.py, verbatim
from the moe lane) with (1 + w) = 1 in the down epilogue; moe-wide's decode-once kernel consumes the same rk0 tables.

  align_live_tiny : sk_route.align_live v3 (one CTA: count / scan / padding / scatter / pg live list) + the split:
                    the tiny experts' blocks are left out of the live list and their routes form the compact list
                    cl = m | ids[MCAP] (expert, -1 = padding) | rid[MCAP] (route id t * 8 + k)
  route           : rdm rk0 on the compact ids (side stream, right after the align)
  forward         : tiny norm-gather (pgn_gather's bf16 math, row-major) -> rdm gate/up -> rdm down -> scatter into y
"""
import hashlib
import os

import torch

if "rdm" not in globals():   # embedded in a candidate, the generator passes the pg_rdm namespace as rdm
    import pg_rdm as rdm

HOOK_LIM = int(os.environ.get("PG_HOOK_LIM", "16"))
HOOK_MCAP = int(os.environ.get("PG_HOOK_MCAP", "512"))
HOOK_V = int(os.environ.get("PG_HOOK_V", "0"))   # rdm variant pair: gate/up = HOOK_RG[V], down = HOOK_RG[V + 1]
_RG_T4 = dict(KIND=1, NW=8, OCC=2, MT=2, PD=4, L2P=0, PDL=2, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=250)
_RG_T1 = dict(KIND=1, NW=8, OCC=2, MT=2, PD=4, L2P=0, PDL=2, NTM=2, BF=1, ZF=0, SKC=1, BPF=0, WD=2000)
HOOK_RG = (
    _RG_T1, dict(_RG_T1, KIND=2), dict(_RG_T1, KIND=2, ZF=2),
)
HOOK_SCAT = os.environ.get("PG_HOOK_SCAT", "1") == "1"   # prefill-owner (hs): use variant V + 2 (no scatter launch)

HOOK_SRC = r"""
namespace pgh {

constexpr int NL = 32;                                    // local experts

// sk_route's align_live_small3 (v18p: per-warp counters, two barriers, live codes from the counts) plus the tiny
// split: lane e of every warp also derives expert e's compact offset (exclusive prefix of the tiny experts' counts;
// -1 = stays on pg), the scatter writes a tiny route's expert / route id at that offset + its position inside the
// expert's range, and the tiny experts' blocks get no live entry. One CTA of 1024 threads; the host guarantees
// mcap >= 32 * lim, so every tiny expert fits.
constexpr int AL_MAXP = 32;                               // 32768 routes / 1024 threads
__global__ void __launch_bounds__(1024, 1) align_live_tiny_kernel(
        const int* __restrict__ lids, int numel, int* __restrict__ sorted_ids, int* __restrict__ block_experts,
        int* __restrict__ n_padded, int nblocks, int BM, int wmask, int* __restrict__ live, int lim, int mcap,
        int* __restrict__ cl, int fine, int* __restrict__ meta, int tpp, int cwp) {
    __shared__ int hw[32][NL + 1];                        // [warp][expert] route counts
    __shared__ int cur[32][NL + 1];                       // [warp][expert] the warp's next slot
    __shared__ unsigned char code_s[1024];
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    hw[w][lane] = 0;
    int ev[AL_MAXP];
#pragma unroll
    for (int j = 0; j < AL_MAXP; j++) {
        const int i = j * 1024 + tid;
        ev[j] = i < numel ? __ldg(lids + i) : -1;
    }
    __syncwarp();
#pragma unroll
    for (int j = 0; j < AL_MAXP; j++) {
        if (j * 1024 >= numel) break;
        if (ev[j] >= 0) atomicAdd(&hw[w][ev[j]], 1);
    }
    __syncthreads();
    int before = 0, total = 0;                            // lane e: expert e's routes in warps < w, in all warps
#pragma unroll
    for (int v = 0; v < 32; v++) {
        const int c = hw[v][lane];
        total += c;
        before += v < w ? c : 0;
    }
    const int nb = (total + BM - 1) / BM;                 // expert lane's blocks
    const int tc = (total > 0 && total <= lim) ? total : 0;   // expert lane's routes in the compact list
    int incl = nb, tincl = tc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_up_sync(0xFFFFFFFFu, incl, o);
        const int y = __shfl_up_sync(0xFFFFFFFFu, tincl, o);
        if (lane >= o) { incl += x; tincl += y; }
    }
    const int b0 = incl - nb;                             // expert lane's first block
    const int toff = tc > 0 ? tincl - tc : -1;            // expert lane's compact offset (-1: stays on pg)
    const int npm = __shfl_sync(0xFFFFFFFFu, incl, 31);  // every block below n_padded belongs to a local expert
    const int m = __shfl_sync(0xFFFFFFFFu, tincl, 31);   // compact routes
    if (w == 1 && meta != nullptr) meta[META_H + 32 + lane] = tc;
    cur[w][lane] = b0 * BM + before;
    __syncwarp();
#pragma unroll
    for (int j = 0; j < AL_MAXP; j++) {
        if (j * 1024 >= numel) break;
        const int e = ev[j];
        const int te = __shfl_sync(0xFFFFFFFFu, toff, e < 0 ? 0 : e);
        const int be = __shfl_sync(0xFFFFFFFFu, b0, e < 0 ? 0 : e);
        if (e >= 0) {
            const int p = atomicAdd(&cur[w][e], 1);
            sorted_ids[p] = j * 1024 + tid;
            if (te >= 0) {
                const int r = te + p - be * BM;
                cl[1 + r] = e;
                cl[1 + mcap + r] = j * 1024 + tid;
            }
        }
    }
    {                                                     // warp w: expert w's padding sentinels
        const int s0 = __shfl_sync(0xFFFFFFFFu, b0, w) * BM;
        const int s1 = s0 + __shfl_sync(0xFFFFFFFFu, nb, w) * BM;
        for (int p = s0 + __shfl_sync(0xFFFFFFFFu, total, w) + lane; p < s1; p += 32) sorted_ids[p] = numel;
    }
    for (int r = m + tid; r < mcap; r += 1024) cl[1 + r] = -1;   // compact padding: rk0 skips id -1
    if (tid == 0) { *n_padded = npm * BM; cl[0] = m; }
    for (int bb = w * 32; bb < nblocks; bb += 1024) {     // block -> expert map and the live width codes
        const int b = bb + lane;
        int ex = -1, valid = 0;
        bool tiny = false;
#pragma unroll
        for (int e = 0; e < NL; e++) {
            const int eb0 = __shfl_sync(0xFFFFFFFFu, b0, e), enb = __shfl_sync(0xFFFFFFFFu, nb, e);
            const int et = __shfl_sync(0xFFFFFFFFu, total, e), eto = __shfl_sync(0xFFFFFFFFu, toff, e);
            if (b >= eb0 && b < eb0 + enb) {
                ex = e;
                valid = min(BM, et - (b - eb0) * BM);
                tiny = eto >= 0;
            }
        }
        if (b < nblocks) block_experts[b] = ex;
        if (b < npm) {
            int code = 3;
            if (BM == 256) {
                if ((wmask & 4) && valid <= 192) code = 2;
                if ((wmask & 2) && valid <= 128) code = 1;
                if ((wmask & 1) && valid <= 64) code = 0;
            }
            if (fine) code = (fine == 2 && valid <= 16) ? 8 : 8 | (valid <= 64 ? 1 : valid <= 128 ? 3 : valid <= 192 ? 5 : 7);   // pgs: widths (16)/64/128/192/256
            code_s[b] = tiny ? (unsigned char)0xFF : (unsigned char)code;   // tiny experts' blocks: no live entry
        }
    }
    __syncthreads();
    if (w == 0) {                                         // live list: widest class first, pid_m ascending
        const unsigned lt = (1u << lane) - 1u;
        int off = 0;
        for (int ci = 0; ci < (fine == 2 ? 5 : 4); ci++)   // pgs: classes widest first (fine 15 / 13 / 11 / 9 (/ 8))
            for (int c0 = 0, cls = fine ? (ci < 4 ? 15 - 2 * ci : 8) : 3 - ci; c0 < npm; c0 += 32) {
                const int b = c0 + lane;
                const bool ok = b < npm && code_s[b] == cls;
                const unsigned bal = __ballot_sync(0xFFFFFFFFu, ok);
                if (ok) live[1 + off + __popc(bal & lt)] = b | (cls << 20);
                off += __popc(bal);
            }
        if (lane == 0) live[0] = off;
    }
}

__device__ __forceinline__ float2 unpk(unsigned u) {
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));
}

// xc[r] = bf16((x[rid >> 3] * rstd) * w), one warp per compact route; the sum of squares and the products in
// pgn_cp_kernel's exact order (lane q = 32 i + lane chunks, fmaf chain, xor tree), so the engine sees the same
// normalized row pg's gather would write.
template <int PDL = 0>
__global__ void __launch_bounds__(128, 4) tiny_norm_gather_kernel(
        const __nv_bfloat16* __restrict__ x, const float* __restrict__ w, const int* __restrict__ cl, int mcap,
        __nv_bfloat16* __restrict__ xc, float eps) {
    __shared__ __align__(16) uint4 sm_v[4][512];
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, r = blockIdx.x * 4 + wid;
    if constexpr (PDL) asm volatile("griddepcontrol.launch_dependents;");
    if (r >= cl[0]) return;
    const int rid = cl[1 + mcap + r];
    const uint4* row = reinterpret_cast<const uint4*>(x + (size_t)(rid >> 3) * 4096);
    float ss = 0.f;
    for (int i = 0; i < 16; i++) {
        const uint4 vi = row[32 * i + lane];
        sm_v[wid][32 * i + lane] = vi;
        const unsigned* u = reinterpret_cast<const unsigned*>(&vi);
#pragma unroll
        for (int q = 0; q < 4; q++) {
            const float2 f = unpk(u[q]);
            ss = fmaf(f.x, f.x, ss);
            ss = fmaf(f.y, f.y, ss);
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xFFFFFFFFu, ss, o);
    const float rstd = rsqrtf(ss / 4096.f + eps);
    uint4* orow = reinterpret_cast<uint4*>(xc + (size_t)r * 4096);
    for (int i = 0; i < 16; i++) {
        const int q = 32 * i + lane;
        const float4 w0 = __ldg(reinterpret_cast<const float4*>(w + 8 * q));
        const float4 w1 = __ldg(reinterpret_cast<const float4*>(w + 8 * q + 4));
        const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const uint4 vi = sm_v[wid][q];
        const unsigned* u = reinterpret_cast<const unsigned*>(&vi);
        uint4 o;
        unsigned* ou = reinterpret_cast<unsigned*>(&o);
#pragma unroll
        for (int p = 0; p < 4; p++) {
            const float2 f = unpk(u[p]);
            const __nv_bfloat162 hh = __floats2bfloat162_rn(__fmul_rn(__fmul_rn(f.x, rstd), wv[2 * p]),
                                                            __fmul_rn(__fmul_rn(f.y, rstd), wv[2 * p + 1]));
            ou[p] = *reinterpret_cast<const unsigned*>(&hh);
        }
        orow[q] = o;
    }
}

// y[rid[r]] = zb[slot_of_route[r]] (bf16 rows), one warp per compact route
__global__ void __launch_bounds__(128) tiny_scatter_kernel(
        const int* __restrict__ cl, int mcap, const int* __restrict__ sor, const uint4* __restrict__ zb,
        uint4* __restrict__ y) {
    const int lane = threadIdx.x & 31, r = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (r >= cl[0]) return;
    const uint4* src = zb + (size_t)sor[r] * 512;
    uint4* dst = y + (size_t)cl[1 + mcap + r] * 512;
    uint4 v[16];
#pragma unroll
    for (int i = 0; i < 16; i++) v[i] = src[32 * i + lane];
#pragma unroll
    for (int i = 0; i < 16; i++) dst[32 * i + lane] = v[i];
}

__global__ void __launch_bounds__(1024, 1) tiles_tiny_kernel(
        const int* __restrict__ block_experts, const int* __restrict__ n_padded,
        const int* __restrict__ sorted_ids, const int* __restrict__ cnt, const int* __restrict__ eoff,
        int numel, int num_pid_m, int bm, int wmask, int* __restrict__ live,
        int lim, int mcap, int* __restrict__ cl, int* __restrict__ meta, int tpp, int cwp) {
    __shared__ int wsum[32];
    __shared__ int total_s;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int total = cnt[lane];
    const int tc = (total > 0 && total <= lim) ? total : 0;
    int tincl = tc;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, tincl, o);
        if (lane >= o) tincl += y;
    }
    const int m = __shfl_sync(0xFFFFFFFFu, tincl, 31);
    if (w == 1 && meta != nullptr) meta[META_H + 32 + lane] = tc;
    const int cw = __shfl_sync(0xFFFFFFFFu, tc, w);
    if (cw > 0) {
        const int tw_off = __shfl_sync(0xFFFFFFFFu, tincl - tc, w);
        const int src_off = eoff[w];
        for (int k = lane; k < cw; k += 32) {
            cl[1 + tw_off + k] = w;
            cl[1 + mcap + tw_off + k] = sorted_ids[src_off + k];
        }
    }
    for (int r = m + tid; r < mcap; r += 1024) cl[1 + r] = -1;
    if (tid == 0) { cl[0] = m; total_s = 0; }
    __syncthreads();
    const int npm = min(num_pid_m, *n_padded / bm);
    for (int cls = 3; cls >= 0; cls--) {
        for (int base = 0; base < npm; base += 1024) {
            const int pm = base + tid;
            const int be = pm < npm ? block_experts[pm] : -1;
            const bool live_blk = (unsigned)be < 32u && cnt[be] > lim;
            int code = 3;
            if (live_blk && bm == 256) {
                const int* sid = sorted_ids + (size_t)pm * 256;
                if ((wmask & 4) && sid[192] >= numel) code = 2;
                if ((wmask & 2) && sid[128] >= numel) code = 1;
                if ((wmask & 1) && sid[64] >= numel) code = 0;
            }
            const bool ok = live_blk && code == cls;
            const unsigned bal = __ballot_sync(0xFFFFFFFFu, ok);
            if (lane == 0) wsum[w] = __popc(bal);
            __syncthreads();
            int off = total_s;
            for (int j = 0; j < w; j++) off += wsum[j];
            if (ok) live[1 + off + __popc(bal & ((1u << lane) - 1u))] = pm | (code << 20);
            __syncthreads();
            if (tid == 0) { int t = 0; for (int j = 0; j < 32; j++) t += wsum[j]; total_s += t; }
            __syncthreads();
        }
    }
    if (tid == 0) live[0] = total_s;
}


__global__ void __launch_bounds__(32, 32) build_rd_meta_kernel(
        int* __restrict__ meta, int lim, int tpp, int cwp) {
    const int lane = threadIdx.x & 31;
    const int ce = meta[META_H + 32 + lane];
    int tincl = ce;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, tincl, o);
        if (lane >= o) tincl += y;
    }
    const int cs0 = tincl - ce;
    int a_base = 0, w_base = 0;
    if (lim <= tpp) {
#pragma unroll 1
        for (int pass = 0; pass < 2; pass++) {
            const bool take = (pass == 0) ? (ce > 8) : (ce > 0 && ce <= 8);
            const int nt = (ce + 7) >> 3;
            const int wv = take ? ((cwp >> ((nt <= 1) ? 0 : (nt == 2) ? 10 : 20)) & 1023) : 0;
            int ns = take ? 1 : 0, ws = wv;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int a2 = __shfl_up_sync(0xFFFFFFFFu, ns, o);
                const int a3 = __shfl_up_sync(0xFFFFFFFFu, ws, o);
                if (lane >= o) { ns += a2; ws += a3; }
            }
            const int a = a_base + ns - (take ? 1 : 0), wrun = w_base + ws - wv;
            if (take && a < ACTMAX) {
                meta[1 + a] = lane;
                meta[1 + ACTMAX + a] = ce;
                meta[1 + 2 * ACTMAX + a] = cs0;
                meta[1 + 3 * ACTMAX + a] = wv;
                meta[1 + 4 * ACTMAX + a] = wrun;
            }
            a_base += __shfl_sync(0xFFFFFFFFu, ns, 31);
            w_base += __shfl_sync(0xFFFFFFFFu, ws, 31);
        }
    } else {
#pragma unroll 1
        for (int pass = 0; pass < 2; pass++) {
            const bool take = (pass == 0) ? (ce > 8) : (ce > 0 && ce <= 8);
            const int np = take ? (ce + tpp - 1) / tpp : 0;
            int wsum = 0;
#pragma unroll 1
            for (int p = 0; p < np; p++) {
                const int nt = (min(tpp, ce - p * tpp) + 7) >> 3;
                wsum += (cwp >> ((nt <= 1) ? 0 : (nt == 2) ? 10 : 20)) & 1023;
            }
            int ns = np, ws = wsum;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int a2 = __shfl_up_sync(0xFFFFFFFFu, ns, o);
                const int a3 = __shfl_up_sync(0xFFFFFFFFu, ws, o);
                if (lane >= o) { ns += a2; ws += a3; }
            }
            int a = a_base + ns - np, wrun = w_base + ws - wsum;
#pragma unroll 1
            for (int p = 0; p < np && a < ACTMAX; p++, a++) {
                const int cp_ = min(tpp, ce - p * tpp);
                const int ntp = (cp_ + 7) >> 3;
                const int wv = (cwp >> ((ntp <= 1) ? 0 : (ntp == 2) ? 10 : 20)) & 1023;
                meta[1 + a] = lane;
                meta[1 + ACTMAX + a] = cp_;
                meta[1 + 2 * ACTMAX + a] = cs0 + p * tpp;
                meta[1 + 3 * ACTMAX + a] = wv;
                meta[1 + 4 * ACTMAX + a] = wrun;
                wrun += wv;
            }
            a_base += __shfl_sync(0xFFFFFFFFu, ns, 31);
            w_base += __shfl_sync(0xFFFFFFFFu, ws, 31);
        }
    }
    const int na = min(a_base, ACTMAX);
    if (lane == 0) {
        meta[0] = na;
        meta[1 + 4 * ACTMAX + na] = w_base;
        meta[META_N] = 0;
        meta[META_H] = 0;
        meta[META_H + 1] = 0;
    }
}

}  // namespace pgh

template <typename... KA, typename... AA>
static inline void pgh_carve_launch(int carve, void (*fn)(KA...), dim3 grid, dim3 block, cudaStream_t st, AA&&... a) {
    cudaLaunchConfig_t lc = {};
    lc.gridDim = grid;
    lc.blockDim = block;
    lc.dynamicSmemBytes = 0;
    lc.stream = st;
    cudaLaunchAttribute la[1];
    la[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
    la[0].val.sharedMemCarveout = carve;
    lc.attrs = la;
    lc.numAttrs = (carve >= 0) ? 1 : 0;
    cudaLaunchKernelEx(&lc, fn, static_cast<KA>(a)...);
}

void align_live_tiny(torch::Tensor lids, torch::Tensor sorted_ids, torch::Tensor block_experts,
                     torch::Tensor n_padded, torch::Tensor live, torch::Tensor cl, int64_t numel, int64_t BM,
                     int64_t wmask, int64_t lim, int64_t mcap, int64_t fine,
                     torch::Tensor meta, int64_t tpp, int64_t cwp) {
    TORCH_CHECK(numel <= 32768 && live.numel() == block_experts.numel() + 1 && cl.numel() >= 1 + 2 * mcap
                && mcap >= 32 * lim && block_experts.numel() <= 1024, "align_live_tiny: small calls only");
    pgh_carve_launch(0, pgh::align_live_tiny_kernel, dim3(1), dim3(1024), at::cuda::getCurrentCUDAStream(),
        (const int*)lids.data_ptr<int>(), (int)numel, sorted_ids.data_ptr<int>(), block_experts.data_ptr<int>(),
        n_padded.data_ptr<int>(), (int)block_experts.numel(), (int)BM, (int)wmask, live.data_ptr<int>(), (int)lim,
        (int)mcap, cl.data_ptr<int>(), (int)fine, meta.data_ptr<int>(), (int)tpp, (int)cwp);
}

void tiny_norm_gather(torch::Tensor x, torch::Tensor w, torch::Tensor cl, torch::Tensor xc, int64_t mcap,
                      double eps, int64_t pdl) {
    auto fn = pdl ? pgh::tiny_norm_gather_kernel<1> : pgh::tiny_norm_gather_kernel<0>;
    pgh_carve_launch(100, fn, dim3((unsigned)((mcap + 3) / 4)), dim3(128),
        at::cuda::getCurrentCUDAStream(),
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()), (const float*)w.data_ptr<float>(),
        (const int*)cl.data_ptr<int>(), (int)mcap, reinterpret_cast<__nv_bfloat16*>(xc.data_ptr<at::BFloat16>()), (float)eps);
}

void tiny_scatter(torch::Tensor cl, torch::Tensor sor, torch::Tensor zb, torch::Tensor y, int64_t mcap) {
    pgh_carve_launch(0, pgh::tiny_scatter_kernel, dim3((unsigned)((mcap + 3) / 4)), dim3(128),
        at::cuda::getCurrentCUDAStream(),
        (const int*)cl.data_ptr<int>(), (int)mcap, (const int*)sor.data_ptr<int>(), reinterpret_cast<const uint4*>(zb.data_ptr()),
        reinterpret_cast<uint4*>(y.data_ptr()));
}

void tiles_tiny(torch::Tensor block_experts, torch::Tensor n_padded, torch::Tensor sorted_ids,
                torch::Tensor cnt, torch::Tensor eoff, torch::Tensor live, torch::Tensor cl,
                int64_t numel, int64_t bm, int64_t wmask, int64_t lim, int64_t mcap,
                torch::Tensor meta, int64_t tpp, int64_t cwp) {
    TORCH_CHECK(live.numel() == block_experts.numel() + 1 && cl.numel() >= 1 + 2 * mcap && mcap >= 32 * lim,
                "tiles_tiny: buffer check");
    pgh_carve_launch(0, pgh::tiles_tiny_kernel, dim3(1), dim3(1024), at::cuda::getCurrentCUDAStream(),
        (const int*)block_experts.data_ptr<int>(), (const int*)n_padded.data_ptr<int>(),
        (const int*)sorted_ids.data_ptr<int>(), (const int*)cnt.data_ptr<int>(), (const int*)eoff.data_ptr<int>(),
        (int)numel, (int)block_experts.numel(), (int)bm, (int)wmask, live.data_ptr<int>(),
        (int)lim, (int)mcap, cl.data_ptr<int>(), meta.data_ptr<int>(), (int)tpp, (int)cwp);
}

void build_rd_meta(torch::Tensor meta, int64_t lim, int64_t tpp, int64_t cwp) {
    pgh_carve_launch(100, pgh::build_rd_meta_kernel, dim3(1), dim3(32), at::cuda::getCurrentCUDAStream(),
        meta.data_ptr<int>(), (int)lim, (int)tpp, (int)cwp);
}
"""

HOOK_CPP = (
    "void align_live_tiny(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, "
    "int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t, int64_t);\n"
    "void tiny_norm_gather(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, double, int64_t);\n"
    "void tiny_scatter(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t);\n"
    "void tiles_tiny(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, torch::Tensor, int64_t, int64_t);\n"
    "void build_rd_meta(torch::Tensor, int64_t, int64_t, int64_t);\n")

_EXT = None


def get_ext():
    """One extension: rdm's pipe (variants HOOK_RG: rk0, rg) + the hook kernels."""
    global _EXT
    if _EXT is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        tag = "_".join(str(d.get(k, 0)) for d in HOOK_RG for k in rdm.RG_KEYS)
        _EXT = load_inline(
            name="pg_hook_" + hashlib.md5((tag + HOOK_SRC + rdm.PIPE_CPP + rdm.pipe_source(list(HOOK_RG))).encode()).hexdigest()[:10],
            cpp_sources=rdm.PIPE_CPP + "\n" + HOOK_CPP,
            cuda_sources=rdm.pipe_source(list(HOOK_RG)) + HOOK_SRC,
            functions=["rk0", "rg", "align_live_tiny", "tiny_norm_gather", "tiny_scatter", "tiles_tiny", "build_rd_meta"],
            extra_cuda_cflags=["-O3", "--use_fast_math", "-gencode=arch=compute_90a,code=sm_90a"],
            verbose=os.environ.get("PG_VERBOSE", "0") == "1")
    return _EXT


def prepare(weights, lim=None, mcap=None, v=None):
    """rdm's weight images (MT 1, bf16 path) with (1 + w) = 1 in the down epilogue, and the hook's fixed buffers."""
    dev = weights["w13"].device
    st = rdm.rd_prepare({"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w2": weights["w2"],
                         "w2_sf": weights["w2_sf"], "w13_gs": weights["w13_gs"], "w2_gs": weights["w2_gs"],
                         "post_norm_w": torch.zeros((4096,), dtype=torch.float32, device=dev)}, mts=(2,), bf=1)
    M = HOOK_MCAP if mcap is None else mcap
    v = HOOK_V if v is None else v
    lim = HOOK_LIM if lim is None else lim
    assert M >= 32 * lim, "every tiny expert must fit the compact list"
    st["rd_tos"] = torch.arange(rdm.RD_RMAX, dtype=torch.int32, device=dev)
    st["rd_sor"] = torch.arange(rdm.RD_RMAX, dtype=torch.int32, device=dev)
    return {"st": st, "lim": lim, "mcap": M, "v": v, "v_t1": 0, "ntm": HOOK_RG[v]["NTM"],
            "nblk1": 132 * HOOK_RG[v]["OCC"], "nblk2": 132 * HOOK_RG[v + 1]["OCC"],
            "cl": torch.full((1 + 2 * M,), -1, dtype=torch.int32, device=dev),
            "xc": torch.zeros((M, 4096), dtype=torch.bfloat16, device=dev),
            "interb": torch.zeros((M, 4096), dtype=torch.bfloat16, device=dev),
            "zb": torch.zeros((M, 4096), dtype=torch.bfloat16, device=dev)}


def align_live_tiny(ext, local_ids, block_m, wmask, hk, fine=0):
    """sk_route.align_live + the tiny split: (sorted_ids, block_experts, n_padded, live without the tiny experts'
    blocks); the compact list goes to hk["cl"]."""
    numel = local_ids.numel()
    device = local_ids.device
    max_pad = numel + 32 * (block_m - 1)
    nblocks = (max_pad + block_m - 1) // block_m
    sorted_ids = torch.empty((nblocks * block_m,), dtype=torch.int32, device=device)
    block_experts = torch.empty((nblocks,), dtype=torch.int32, device=device)
    n_padded = torch.empty((1,), dtype=torch.int32, device=device)
    live = torch.empty((nblocks + 1,), dtype=torch.int32, device=device)
    ext.align_live_tiny(local_ids.view(-1), sorted_ids, block_experts, n_padded, live, hk["cl"], numel, block_m,
                        wmask, hk["lim"], hk["mcap"], fine, hk["st"]["rd_meta"], 8 * hk["ntm"], rdm.RD_CW)
    return sorted_ids, block_experts, n_padded, live


def tiles_tiny(ext, block_experts, n_padded, sorted_ids, cnt, eoff, numel, block_m, wmask, hk):
    live = torch.empty((block_experts.shape[0] + 1,), dtype=torch.int32, device=block_experts.device)
    ext.tiles_tiny(block_experts, n_padded, sorted_ids, cnt, eoff, live, hk["cl"], numel, block_m, wmask,
                   hk["lim"], hk["mcap"], hk["st"]["rd_meta"], 8 * hk["ntm"], rdm.RD_CW)
    return live


def route(ext, hk):
    return None


def forward(ext, hk, x, w32, eps, y, fast_t1=False):
    """Tiny routes' y rows: norm-gather of the raw expert input x (bf16 [T, 4096]) -> rdm gate/up -> rdm down ->
    scatter into y (bf16 [T * 8, 4096], pg's rows)."""
    st, M = hk["st"], hk["mcap"]
    v = hk["v_t1"] if fast_t1 else hk["v"]
    c13, s13 = st["rd_c13_m2"], st["rd_s13_m2"]
    c2, s2 = st["rd_c2_m2"], st["rd_s2_m2"]
    ext.build_rd_meta(st["rd_meta"], hk["lim"], 8 * hk["ntm"], rdm.RD_CW)
    ext.tiny_norm_gather(x, w32, hk["cl"], hk["xc"], M, eps, 1)
    ext.rg(v, c13, s13, st["rd_gs13"], st["rd_pw"], st["rd_meta"], st["rd_tos"], hk["xc"],
           hk["interb"], st["rd_part1"], st["rd_tcnt1"], st["rd_ssq"], hk["nblk1"], rdm.RD_CW, st["rd_zero"])
    if HOOK_SCAT and len(HOOK_RG) > v + 2 and HOOK_RG[v + 2].get("ZF") == 2:
        ext.rg(v + 2, c2, s2, st["rd_gs2"], st["rd_pw"], st["rd_meta"], st["rd_tos"],
               hk["interb"], y, st["rd_part2"], st["rd_tcnt2"], hk["cl"][1 + M:1 + 2 * M].view(torch.float32),
               hk["nblk2"], rdm.RD_CW, st["rd_zero"])
    else:
        ext.rg(v + 1, c2, s2, st["rd_gs2"], st["rd_pw"], st["rd_meta"], st["rd_tos"],
               hk["interb"], hk["zb"], st["rd_part2"], st["rd_tcnt2"], st["rd_ssq"], hk["nblk2"], rdm.RD_CW,
               st["rd_zero"])
        ext.tiny_scatter(hk["cl"], st["rd_sor"], hk["zb"], y, M)
    return y
''', 'pg_hook_inline', 'exec'), _pghk_ns)
pg_hook = _types.SimpleNamespace(**_pghk_ns)


# ---------------------------------------------------------------- v16m: one build for the small CUDA modules
_SMALL_EXTS = None
_SMALL_HEAD = ("#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n"
               "#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n")


PD_PDL = int(os.environ.get("PD_PDL", "2"))   # [prefill-def] PDL mask: 2 = gatherp after qkf (0 = plain launch)


def pd_set_pdl(sm, mask):
    """[prefill-def] set the PDL launch mask of the attention module (read at launch / graph capture)."""
    f = getattr(sm["ws"], "set_pdl", None)
    if f is not None:
        f(int(mask))


def _small_exts():
    """{'wg', 'wg12', 'ws'} -> namespaces exposing each module's original functions, from ONE extension."""
    global _SMALL_EXTS
    if _SMALL_EXTS is None:
        import re
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        from torch.utils.cpp_extension import load_inline
        parts = (("wg", wg_kernel._CUDA_SRC), ("wg12", wg12_kernel._CUDA_SRC), ("ws", sk_wsattn._CUDA_SRC),
                 ("rt", sk_route._CUDA_SRC), ("pg", pg_kernel._CUDA_SRC), ("nr", sk_nr._CUDA_SRC),
                 ("lt", sk_lt._CUDA_SRC), ("qk", sk_qkf._CUDA_SRC))
        body, decls, names = [_SMALL_HEAD + "#include <cublasLt.h>\n"], [], []
        for p, src in parts:
            src = src.lstrip("\n")
            assert src.startswith(_SMALL_HEAD), p
            rest = src[len(_SMALL_HEAD):]
            body.append(f"namespace pf_{p} {{\n{rest}\n}}  // namespace pf_{p}\n")
            for fn, params in re.findall(r"^void (\w+)\(([^)]*)\)\s*\{", rest, re.M):
                assert "=" not in params, (p, fn)
                sig = " ".join(params.split())
                args = ", ".join(a.strip().split()[-1] for a in params.split(","))
                body.append(f"void {p}_{fn}({sig}) {{ pf_{p}::{fn}({args}); }}\n")
                decls.append(f"void {p}_{fn}({sig});")
                names.append(f"{p}_{fn}")
        mod = load_inline(
            name="pf_small_ag_" + __import__("hashlib").md5("".join(body).encode()).hexdigest()[:10], cpp_sources="\n".join(decls), cuda_sources="".join(body), functions=names,
            extra_cuda_cflags=["-O3", "--use_fast_math", "--ptxas-options=-v",
                               "-gencode=arch=compute_90a,code=sm_90a"],
            extra_ldflags=["-lcublasLt"], verbose=False)
        _SMALL_EXTS = {p: _types.SimpleNamespace(**{n[len(p) + 1:]: getattr(mod, n) for n in names
                                                    if n.startswith(p + "_")}) for p, _ in parts}
    return _SMALL_EXTS


HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_MULT = 0.1767766952966369
ROUTE_EPS = 1e-15
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
BLOCK_SIZE_M_CANDIDATES = (8, 16, 32, 48, 64)
ROPE_THETA = 500_000.0
ROUTER_FP32_MAX_TOKENS = 8

# Levers (court toggles). MARLIN_MAX_TOKENS: use the baseline Marlin chain at or below
# this many tokens (0 = never; the grouped BF16 chain covers everything).
# v8: 1535 so the small-token bucket reads packed NVFP4 directly (no bank, no per-call
# dequant tax); >= 1536 pays one bank dequant inside the timed region. 0 = dequant on
# every call (literal mode; costs ~1ms on the A/B shapes, which are themselves ~1ms).
USE_CTG_ATTN = True
USE_TMA = True
MARLIN_MAX_TOKENS = int(os.environ.get("MARLIN_MAX_TOKENS", "7"))   # v18k: Marlin below 8 tokens
# Custom fp8 attention: measured 10-23 on box-2 at 0.78-0.88x of FA3 on the 16K shapes
# (Triton flash2 plateaus at ~565 TF vs FA3-fp8-hdim64's 645; softmax-chain latency-bound,
# f16-softmax/f16-acc/exp2-f16x2 variants all slower or equal) - so OFF by default, kept
# behind the toggle for the record. Sliding layers always keep the FA3 path.
USE_FP8_ATTN = os.environ.get("USE_FP8_ATTN", "0") == "1"
FP8_PV = os.environ.get("FP8_PV", "1") == "1"               # 0 = BF16 PV fallback
# v16: ws FMHA on full layers (sk_wsattn); split 0 = auto, 1 = unsplit, >1 = forced
USE_WS_FMHA = os.environ.get("USE_WS_FMHA", "1") == "1"
NG_FUSE = os.environ.get("NG_FUSE", "1") == "1"   # v16k: o_norm_gate fused into the fmha7 epilogue / combine
WS_MIN_TOKENS = int(os.environ.get("WS_MIN_TOKENS", "32"))
WS_SPLIT = int(os.environ.get("WS_SPLIT", "0"))
WS_MIN_TOKENS_SLIDING = int(os.environ.get("WS_MIN_TOKENS_SLIDING", "1"))
# Routed-expert-masked bank dequant (court 10-23: C 0.976->1.170, D 0.991->1.109,
# E 1.447->1.533, F 1.530->1.607 vs v8's full-bank rewrite; court shapes route to only
# 10-18 of 32 local experts and the dequant runs at the HBM roofline, so skipped bytes
# convert 1:1 into wall time). Experts absent from THIS call keep stale bank rows, but
# the GEMMs only ever read block_experts = this call's routed experts, each of which was
# re-dequantized from packed NVFP4 within the call.
WG_T256 = int(os.environ.get("WG_T256", "1536"))      # tokens >= this: 256-token tiles
WG_CFG_BIG = int(os.environ.get("WG_CFG_BIG", "52"))   # XN256/NST6 (court-swept best)
WG_CFG_SMALL = int(os.environ.get("WG_CFG_SMALL", "4"))  # XN128/NST4/2 CTAs-per-SM
WG12_CFG2 = int(os.environ.get("WG12_CFG2", "50"))  # persistent gg2 (bench_wg12 r2/r3)
WG_GSZ = int(os.environ.get("WG_GSZ", "1"))           # rasterization group size
USE_LT = os.environ.get("USE_LT", "1") == "1"  # v16l: timed cuBLASLt algos for the dense projections
LT_M = int(os.environ.get("LT_M", "16384"))
USE_QKF = os.environ.get("USE_QKF", "1") == "1"  # v18a: CUDA qkv epilogue (sk_qkf)
PGS_FINE = os.environ.get("PGS_FINE", "1") == "1"   # pgs (prefill-kernel): turn-1 token widths 64/128/192/256
PGS_FINE_MAX_T = int(os.environ.get("PGS_FINE_MAX_T", "1024"))   # ... for calls of up to this many tokens
PGS_TINY = False   # + the 16-token mma.sync path (experts with <= 16 routes)
PGS_FINE_CFG = 21071550   # pg cfg of the fine kernel (pgkw: 192 = n128 + guarded n64 pieces (+ tiny path))
USE_ALIGN_LIVE = os.environ.get("USE_ALIGN_LIVE", "1") == "1"  # v18m: one-CTA align + pg live list
USE_PG_HOOK = os.environ.get("PG_HOOK", "1") == "1"   # prefill-gemm: experts with <= PG_HOOK_LIM routes on rdm
USE_PGN = os.environ.get("USE_PGN", "1") == "1"  # v16u: pre-expert norm inside the pg gather
USE_PEXP = os.environ.get("USE_PEXP", "1") == "1"  # v16s: sk_nr post-expert norm + weighted sum (pg path)
USE_NR = os.environ.get("USE_NR", "1") == "1"  # v16i: layer boundaries without the intermediate stream
USE_PG = os.environ.get("USE_PG", "1") == "1"  # v16g: prefill-gemm's first-turn MoE GEMMs
PG_TURN4 = os.environ.get("PG_TURN4", "1") == "1"   # v16gpg: turn 4 also on pg (nv4m keeps tokens <= PG_NV4_MAX)
PG_NV4_MAX = int(os.environ.get("PG_NV4_MAX", "0"))   # prefill-owner (m0): nv4 unit skipped, pg from 8 tokens   # v18k: pg from 32 tokens (turn 1 included); nv4m 8..31
ROUTE_FAST = os.environ.get("ROUTE_FAST", "1") == "1"  # v16f6: sk_route top-8 + local-expert align
WG_NARROW = os.environ.get("WG_NARROW", "1") == "1"    # v16f4: per-block wgmma width in gg1 / gg2
# tokens -> moe block_size_m; config-driven, graph-safe. Swept 10-23 on box-2:
# BM128 wins from T~1.5K up (wgmma efficiency beats block padding), BM64 below.
def _moe_block_m(tokens: int) -> int:
    return 256


# ---------------------------------------------------------------- FUSION A (token-blocked)


@triton.jit
def _qkv_fuse_kernel(
    qkv_ptr,              # bf16 [T, stride_qkv]: q | k | v | gate
    q_out_ptr,            # fp8 [T, HQ * D]
    k_cache_ptr,          # fp8 flat [rows, HKV * D]
    v_cache_ptr,          # fp8 flat [rows, HKV * D]
    pos_ptr,              # int64 [T]
    loc_ptr,              # int64 [T]
    k_scale_ptr,          # fp32 []
    v_scale_ptr,          # fp32 []
    inv_freq_ptr,         # fp32 [D // 2]
    stride_qkv, T,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    ROPE: tl.constexpr, EPS: tl.constexpr, BT: tl.constexpr,
):
    pid = tl.program_id(0)
    h = tl.program_id(1)  # 0..HQ-1 q head | HQ..HQ+HKV-1 k head | then v head
    rows = pid * BT + tl.arange(0, BT)
    tmask = rows < T
    i = tl.arange(0, D // 2)
    base = qkv_ptr + rows[:, None].to(tl.int64) * stride_qkv + h * D
    xe = tl.load(base + 2 * i[None, :], mask=tmask[:, None], other=0.0).to(tl.float32)
    xo = tl.load(base + 2 * i[None, :] + 1, mask=tmask[:, None], other=0.0).to(tl.float32)
    if h < HQ + HKV:  # q or k: per-head RMSNorm, then RoPE on sliding layers
        ssq = (tl.sum(xe * xe, 1) + tl.sum(xo * xo, 1)) / D
        r = tl.math.rsqrt(ssq + EPS)
        xe = xe * r[:, None]
        xo = xo * r[:, None]
        if ROPE:
            pos = tl.load(pos_ptr + rows, mask=tmask, other=0).to(tl.float32)
            ang = pos[:, None] * tl.load(inv_freq_ptr + i)[None, :]
            cos = tl.cos(ang)
            sin = tl.sin(ang)
            re = xe * cos - xo * sin
            xo = xe * sin + xo * cos
            xe = re
    if h < HQ:  # q: straight to FP8 (qk_scale_factor lives in the softmax scale)
        out = q_out_ptr + rows[:, None].to(tl.int64) * (HQ * D) + h * D
        tl.store(out + 2 * i[None, :], xe.to(q_out_ptr.dtype.element_ty), mask=tmask[:, None])
        tl.store(out + 2 * i[None, :] + 1, xo.to(q_out_ptr.dtype.element_ty), mask=tmask[:, None])
    else:
        loc = tl.load(loc_ptr + rows, mask=tmask, other=0).to(tl.int64)
        if h < HQ + HKV:  # k: scale and store to the cache row
            scale = tl.load(k_scale_ptr)
            out = k_cache_ptr + loc[:, None] * (HKV * D) + (h - HQ) * D
        else:             # v: scale and store (no norm, no RoPE)
            scale = tl.load(v_scale_ptr)
            out = v_cache_ptr + loc[:, None] * (HKV * D) + (h - HQ - HKV) * D
        xe = xe / scale
        xo = xo / scale
        tl.store(out + 2 * i[None, :], xe.to(k_cache_ptr.dtype.element_ty), mask=tmask[:, None])
        tl.store(out + 2 * i[None, :] + 1, xo.to(k_cache_ptr.dtype.element_ty), mask=tmask[:, None])


# ---------------------------------------------------------------- LEVER 2: KV gather


@triton.jit
def _kv_gather_kernel(
    k_src_ptr, v_src_ptr,    # int32 flat [pool_rows * W] (fp8 rows viewed as 32 words)
    k_dst_ptr, v_dst_ptr,    # int32 flat [B * CAP * W]
    pt_ptr,                  # int32 [B, PT_STRIDE] page table
    k0_ptr,                  # int32 [B] first position gathered
    len_ptr,                 # int32 [B] rows gathered
    PT_STRIDE, CAP,
    PAGE: tl.constexpr, W: tl.constexpr, BT: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    i = blk * BT + tl.arange(0, BT)
    n = tl.load(len_ptr + b)
    mask = i < n
    inb = i < CAP  # rows past n are zero-filled: FA3 tiles must never see NaN FP8 bytes
    pos = tl.load(k0_ptr + b) + i
    page = tl.load(pt_ptr + b * PT_STRIDE + pos // PAGE, mask=mask, other=0)
    row = (page.to(tl.int64) * PAGE + pos % PAGE) * W
    w = tl.arange(0, W)
    src = row[:, None] + w[None, :]
    dst = (b * CAP + i[:, None].to(tl.int64)) * W + w[None, :]
    tl.store(k_dst_ptr + dst, tl.load(k_src_ptr + src, mask=mask[:, None], other=0), mask=inb[:, None])
    tl.store(v_dst_ptr + dst, tl.load(v_src_ptr + src, mask=mask[:, None], other=0), mask=inb[:, None])


# ------------------------------------------- LEVER 2b (v9): custom FP8 full attention


@triton.jit
def _kv_gather_full(
    k_src_ptr, v_src_ptr,    # int32 flat [pool_rows * W] (fp8 rows viewed as 32 words)
    v_src8_ptr,              # uint8 flat view of v cache [pool_rows * HKV * D]
    k_dst_ptr,               # int32 flat [B * CAP * W]  (k_ctg, FA3 layout)
    vt_dst_ptr,              # uint8 flat [B * HKV * D * CAP]  (v transposed per head)
    pt_ptr,                  # int32 [B, PT_STRIDE] page table
    len_ptr,                 # int32 [B] rows gathered (= cache_seqlens on full layers)
    PT_STRIDE, CAP,
    PAGE: tl.constexpr, W: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BT: tl.constexpr,
):
    b = tl.program_id(0)
    blk = tl.program_id(1)
    i = blk * BT + tl.arange(0, BT)
    n = tl.load(len_ptr + b)
    mask = i < n
    page = tl.load(pt_ptr + b * PT_STRIDE + i // PAGE, mask=mask, other=0)
    row = page.to(tl.int64) * PAGE + i % PAGE
    # k: copy the 128B row (both kv heads) into the FA3-layout scratch, zero-filled
    w = tl.arange(0, W)
    src = row[:, None] * W + w[None, :]
    dst = (b * CAP + i[:, None].to(tl.int64)) * W + w[None, :]
    tl.store(k_dst_ptr + dst, tl.load(k_src_ptr + src, mask=mask[:, None], other=0))
    # v: per head, transpose [BT, D] -> [D, BT] so the PV dot's B operand is K-major
    d = tl.arange(0, D)
    for h in tl.static_range(HKV):
        vsrc = row[:, None] * (HKV * D) + h * D + d[None, :]
        v = tl.load(v_src8_ptr + vsrc, mask=mask[:, None], other=0)
        vt = tl.trans(v)
        vdst = ((b * HKV + h) * D + d[:, None]).to(tl.int64) * CAP + blk * BT + tl.arange(0, BT)[None, :]
        tl.store(vt_dst_ptr + vdst, vt)


@triton.jit
def _attn_fp8_full(
    q_ptr,                # fp8 [T, HQ * D] (qknorm'd, qk_scale_factor in the softmax scale)
    k_ptr,                # fp8 k_ctg [B, CAP, HKV, D]
    vt_ptr,               # fp8 v_td [B, HKV, D, CAP]
    o_ptr,                # bf16 [T, HQ * D]
    lens_ptr,             # int32 [B]: ctx + L per request
    k_scale_ptr, v_scale_ptr,   # fp32 []
    sm_scale,             # float: cfg sm_scale * qk_scale_factor
    L, CAP,
    HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, PV8: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    b = pid_bh // HQ
    h = pid_bh % HQ
    kvh = h // (HQ // HKV)
    qs = (tl.num_programs(0) - 1 - pid_m) * BM  # heavy (late) q tiles launch first
    length = tl.load(lens_ptr + b)
    ctx = length - L
    rows = qs + tl.arange(0, BM)
    qmask = rows < L
    d = tl.arange(0, D)
    jn = tl.arange(0, BN)
    q = tl.load(q_ptr + (b * L + rows)[:, None] * (HQ * D) + h * D + d[None, :],
                mask=qmask[:, None], other=0.0)
    qk_scale = tl.load(k_scale_ptr) * sm_scale * 1.4426950408889634
    v_scale = tl.load(v_scale_ptr)
    m_i = tl.full((BM,), float("-inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D), tl.float32)
    kbase = k_ptr + b * CAP * (HKV * D) + kvh * D
    vbase = vt_ptr + (b * HKV + kvh) * D * CAP
    full_end = ((ctx + qs) // BN) * BN  # keys below this are visible to every row
    hi = tl.minimum(length, ctx + qs + BM)
    for j0 in range(0, full_end, BN):
        kt = tl.load(kbase + d[:, None] + (j0 + jn)[None, :] * (HKV * D))
        s = tl.dot(q, kt)
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s * qk_scale - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(vbase + d[None, :] * CAP + j0 + jn[:, None])
        if PV8:
            acc = tl.dot(p.to(k_ptr.dtype.element_ty), v, acc)
        else:
            acc = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16), acc)
        m_i = m_new
    for j0 in range(full_end, hi, BN):  # diagonal band: causal mask by position
        kt = tl.load(kbase + d[:, None] + (j0 + jn)[None, :] * (HKV * D))
        s = tl.dot(q, kt)
        s = tl.where((ctx + rows)[:, None] >= (j0 + jn)[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1) * qk_scale)
        alpha = tl.math.exp2(m_i - m_new)
        p = tl.math.exp2(s * qk_scale - m_new[:, None])
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        v = tl.load(vbase + d[None, :] * CAP + j0 + jn[:, None])
        if PV8:
            acc = tl.dot(p.to(k_ptr.dtype.element_ty), v, acc)
        else:
            acc = tl.dot(p.to(tl.bfloat16), v.to(tl.bfloat16), acc)
        m_i = m_new
    o = acc / l_i[:, None] * v_scale
    tl.store(o_ptr + (b * L + rows)[:, None] * (HQ * D) + h * D + d[None, :],
             o.to(tl.bfloat16), mask=qmask[:, None])


def _attn_full_fp8(q_fp8, data, cfg, cap, out):
    """Custom fp8 prefill attention on a full layer: gather K (FA3 layout) + V (transposed)
    into contiguous scratch, then the flash2-style fp8 kernel. Graph-safe: fixed grids from
    shape config, lengths read from tensors on device."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    device = q_fp8.device
    k_ctg = torch.empty((batch, cap, hkv, d), dtype=FP8, device=device)
    v_td = torch.empty((batch, hkv, d, cap), dtype=FP8, device=device)
    w32 = hkv * d // 4
    _kv_gather_full[(batch, cap // 128)](
        data["k_cache"].view(torch.int32), data["v_cache"].view(torch.int32),
        data["v_cache"].view(torch.uint8),
        k_ctg.view(torch.int32), v_td.view(torch.uint8),
        data["page_table"], data["cache_seqlens"],
        data["page_table"].stride(0), cap,
        PAGE=cfg["page_size"], W=w32, HKV=hkv, D=d, BT=128,
        num_warps=4,
    )
    BM, BN = 64, 128  # swept 10-23: best at every court shape (more CTAs/SM than BM128)
    _attn_fp8_full[(triton.cdiv(length, BM), batch * hq)](
        q_fp8, k_ctg, v_td, out,
        data["cache_seqlens"], data["k_scale"], data["v_scale"],
        cfg["sm_scale"] * cfg["qk_scale_factor"],
        length, cap,
        HQ=hq, HKV=hkv, D=d, BM=BM, BN=BN, PV8=FP8_PV,
        num_warps=4, num_stages=4,
    )
    return out


# ---------------------------------------------------------------- FUSION B


@triton.jit
def _router_top8_kernel(
    part_ptr,             # fp32 SK slabs: slab s, row t at part_ptr + s*slab + t*rowst
    bias_ptr,             # fp32 [NE]
    ls_ptr,               # int32 [1]: local_start
    ids_ptr, w_ptr, lids_ptr,  # int32 / fp32 / int32, each [T, TOPK]
    T, mult, eps, slab, rowst,
    NE: tl.constexpr, SK: tl.constexpr, TOPK: tl.constexpr,
    LOCAL: tl.constexpr, BT: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BT + tl.arange(0, BT)
    cols = tl.arange(0, NE)
    mask_r = rows < T
    logits = tl.zeros((BT, NE), dtype=tl.float32)
    for s in range(SK):
        logits += tl.load(part_ptr + s * slab + rows[:, None] * rowst + cols[None, :],
                          mask=mask_r[:, None], other=0.0)
    scores = tl.sigmoid(logits * mult)
    biased = scores + tl.load(bias_ptr + cols)[None, :]
    ls = tl.load(ls_ptr).to(tl.int32)
    slot = tl.arange(0, TOPK)
    ids = tl.zeros((BT, TOPK), dtype=tl.int32)
    picked = tl.zeros((BT, TOPK), dtype=tl.float32)
    for j in tl.static_range(TOPK):
        arg = tl.argmax(biased, axis=1).to(tl.int32)
        sc = tl.sum(tl.where(cols[None, :] == arg[:, None], scores, 0.0), axis=1)
        ids = tl.where(slot[None, :] == j, arg[:, None], ids)
        picked = tl.where(slot[None, :] == j, sc[:, None], picked)
        biased = tl.where(cols[None, :] == arg[:, None], -1e30, biased)
    weights = picked / (tl.sum(picked, axis=1)[:, None] + eps)
    lid = (ids - ls + NE) % NE
    lid = tl.where(lid < LOCAL, lid, -1)
    off = rows[:, None] * TOPK + slot[None, :]
    tl.store(ids_ptr + off, ids, mask=mask_r[:, None])
    tl.store(w_ptr + off, weights, mask=mask_r[:, None])
    tl.store(lids_ptr + off, lid, mask=mask_r[:, None])


# --------------------------------------------- LEVER 1 (v10): wgmma W4A16 grouped GEMM


PG_HOOK_OVL = os.environ.get("PG_HOOK_OVL", "1") == "1"   # prefill-next (hp f1H): run the hook in pg's GEMM tails


def _pg_chain_hook_ovl(x, state, aligned, live, hook, cfg):
    """sk_nr.pg_moe_norm + pg_hook.forward with the hook off the critical path (prefill-owner's hp f1H on b5). The pg
    chain (pgn gather -> gg1 -> gg2, cfg = the P2 kernel or None) runs on state["moe_hi"] (highest stream priority),
    the hook on state["hook_lo"] (lowest), forked after the gather: its kernels are pending while gg1 / gg2 hold
    every SM (1 CTA per SM), so the block scheduler gives their CTAs the SMs gg1 / gg2 leave idle in their tails,
    and gg2's CTAs (higher priority) are dispatched ahead of still-pending hook CTAs. The hook writes only the tiny
    routes' y rows (pg's live list excludes their blocks) and reads x / its own buffers. Both streams join the
    caller's stream before post_expert. Same kernels and arguments as the serial order -> bit-identical."""
    sorted_ids, block_experts, n_padded, block_m = aligned
    assert block_m == 256
    numel = x.shape[0] * 8
    npm = block_experts.shape[0]
    cs = torch.cuda.current_stream()
    s_hi, s_lo = state["moe_hi"], state["hook_lo"]
    y = torch.empty((numel, 4096), dtype=torch.bfloat16, device=x.device)
    _fast_hk = x.shape[0] <= 2048
    ev = torch.cuda.Event() if torch.cuda.is_current_stream_capturing() else (state.get("_pgn_ev") or torch.cuda.Event())
    s_hi.wait_stream(cs)
    with torch.cuda.stream(s_hi):
        xg_t = torch.empty((npm * 64 * 256 * 64,), dtype=torch.bfloat16, device=x.device)
        state["nr_ext"].pgn_gather(x, state["pre_w32"], xg_t, sorted_ids, live, numel, RMS_EPS, 1)
        if ev is not None:
            ev.record(s_hi)
        _b3 = x.shape[0] <= 4096 and state.get("wsf13_b3") is not None
        _cfg = ((3502 if x.shape[0] > 2048 else 3500) if cfg is None else cfg) if _b3 else cfg
        inter_t = pg_kernel.run_gg1(state["pg_ext"], xg_t, state["wsf13_b3"] if _b3 else state["wsf13"], state["gs13"],
                                    block_experts, live, npm, numel, cfg=_cfg)
        pg_kernel.run_gg2(state["pg_ext"], inter_t, state["wsf2_b3"] if _b3 else state["wsf2"], y, sorted_ids,
                          block_experts, live, numel, cfg=_cfg)
    if ev is not None:
        s_lo.wait_event(ev)
    with torch.cuda.stream(s_lo):
        if not _fast_hk:
            pg_hook.route(state["hk_ext"], hook)   # prefill-next (rkt): rk0 off the critical path
        pg_hook.forward(state["hk_ext"], hook, x, state["pre_w32"], RMS_EPS, y, fast_t1=_fast_hk)
    cs.wait_stream(s_hi)
    cs.wait_stream(s_lo)
    if not torch.cuda.is_current_stream_capturing():
        for t in (x, y, sorted_ids, block_experts, live):   # caller-stream tensors used on the two streams
            t.record_stream(s_hi)
        for t in (x, y):
            t.record_stream(s_lo)
    return y


def _experts_grouped_wg(x, topk_weights, local_ids, state, aligned, norm=False, live=None, hook=None):
    """wgmma W4A16 grouped chain reading packed NVFP4 directly (lever 1, v10)."""
    num_tokens, size_k = x.shape
    top_k = local_ids.shape[1]
    numel = num_tokens * top_k
    sorted_ids, block_experts, n_padded, block_m = aligned
    num_pid_m = block_experts.shape[0]
    ext = state["wg_ext"]
    cfg = WG_CFG_BIG
    assert block_m == 256  # v12 grouped path is XN256-only
    device = x.device
    nkt = size_k // 64
    assert top_k == 8
    if USE_PG and state.get("wsf13") is not None:   # v16g: prefill-gemm's warp-specialized chain
        if norm:   # v16u: x is the raw pooler output; the gather applies the pre-expert norm
            fine = PGS_FINE and hook is not None and live is not None and num_tokens <= PGS_FINE_MAX_T
            if hook is not None and PG_HOOK_OVL and "moe_hi" in state:   # prefill-next (hp f1H): hook in pg's tails
                y = _pg_chain_hook_ovl(x, state, aligned, live, hook, PGS_FINE_CFG if fine else None)
            else:
                _b3 = num_tokens <= 4096 and state.get("wsf13_b3") is not None
                y = sk_nr.pg_moe_norm(state["nr_ext"], pg_kernel, state["pg_ext"], x, state["pre_w32"], RMS_EPS,
                                      aligned, state["wsf13_b3"] if _b3 else state["wsf13"], state["gs13"],
                                      state["wsf2_b3"] if _b3 else state["wsf2"], bf16=True, live=live,
                                      cfg=PGS_FINE_CFG if fine else ((3502 if num_tokens > 2048 else 3500) if _b3 else None))
                if hook is not None:   # prefill-gemm: the tiny experts' rows (left out of the live list) from the engine
                    pg_hook.forward(state["hk_ext"], hook, x, state["pre_w32"], RMS_EPS, y, fast_t1=(num_tokens <= 2048))
        else:
            y = pg_kernel.grouped_moe(state["pg_ext"], x, aligned, state["wsf13"], state["gs13"], state["wsf2"])
        if (USE_PEXP and size_k == 4096 and num_tokens >= 32 and topk_weights.dtype == torch.float32
                and local_ids.dtype == torch.int32 and topk_weights.is_contiguous() and local_ids.is_contiguous()):
            return sk_nr.post_expert(state["nr_ext"], y, topk_weights, local_ids, state["post_expert_w"],
                                     POST_NORM_EPS)
        return fused_post_expert_norm_weighted_sum(
            y.view(num_tokens, top_k, size_k), topk_weights, norm_weight=state["post_expert_w"],
            eps=POST_NORM_EPS, weight_first=True, slot_expert_ids=local_ids)
    xg_t = torch.empty((num_pid_m * nkt * block_m * 64,), dtype=torch.float16, device=device)
    ext.gather(x, xg_t, sorted_ids, block_experts, n_padded, num_pid_m, numel, top_k, block_m)
    n_inter = 4096
    inter_t = torch.empty((num_pid_m * (n_inter // 64) * block_m * 64,), dtype=torch.float16, device=device)
    if WG_NARROW and cfg == 52:   # v16f4: per-block wgmma width (tail experts skip the padding)
        ext.gg1n(xg_t, state["wm13"], state["sfp13"], state["gs13"], inter_t, sorted_ids,
                 block_experts, n_padded, num_pid_m, numel, WG_GSZ)
    else:
        ext.gg1(xg_t, state["wm13"], state["sfp13"], state["gs13"], inter_t,
                block_experts, n_padded, num_pid_m, cfg, 0, 0, WG_GSZ)
    y = torch.empty((numel, size_k), dtype=torch.bfloat16, device=device)
    if WG_NARROW and WG12_CFG2 == 50:
        state["wg12_ext"].gg2n(inter_t, state["wsf2"], y, sorted_ids,
                               block_experts, n_padded, num_pid_m, numel, WG_GSZ)
    else:
        state["wg12_ext"].gg2(inter_t, state["wsf2"], y, sorted_ids,
                              block_experts, n_padded, num_pid_m, numel, WG12_CFG2, WG_GSZ)
    return fused_post_expert_norm_weighted_sum(
        y.view(num_tokens, top_k, size_k), topk_weights, norm_weight=state["post_expert_w"],
        eps=POST_NORM_EPS, weight_first=True, slot_expert_ids=local_ids)


# ---------------------------------------------------------------- FUSION C


@triton.jit
def _unpool_slice_kernel(
    x_ptr, w_ptr, out_ptr,
    T, K, stride_out,
    BT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_n = tl.program_id(0)
    rows = tl.arange(0, BT)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BT, BN), dtype=tl.float32)
    for kk in range(0, K, BK):
        ko = kk + tl.arange(0, BK)
        a = tl.load(x_ptr + rows[:, None] * K + ko[None, :], mask=rows[:, None] < T, other=0.0)
        b = tl.load(w_ptr + cols[:, None] * K + ko[None, :])
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(out_ptr + rows[:, None] * stride_out + cols[None, :],
             acc.to(out_ptr.dtype.element_ty), mask=rows[:, None] < T)


# ---------------------------------------------------------------- prepare


def _gemm(x, w):
    return _bf16_gemm_dispatch_impl(x, w, None)


PN_LT_FIX = os.environ.get("PN_LT_FIX", "1") == "1"   # prefill-next (ltfix): fixed first-turn LT picks
PN_LT_PICK = {'o': 6, 'pooler': 5, 'unpooler': 7}   # lt_plan heuristic index per GEMM at M = LT_M; absent = cuBLAS's default
_PN_LT_PLANS = {}


def _pn_lt_pick(state, name):
    """(plan, algo) of the fixed pick for `name` at M = LT_M if it exists and reproduces _gemm (rel L2 <= 1e-3), else None
    (cuBLAS's default). One lt_plan per (M, N, K) per module (the extension holds at most 32 plans)."""
    ai = PN_LT_PICK.get(name)
    if ai is None or ai < 0:
        return None
    w = state["dense"][name]
    N, K = w.shape
    key = (LT_M, N, K)
    if key not in _PN_LT_PLANS:
        info = torch.zeros(2, dtype=torch.int64)
        state["lt_ext"].lt_plan(LT_M, N, K, state["lt_ws"].numel(), info)
        _PN_LT_PLANS[key] = (int(info[0]), int(info[1]))
    plan, cnt = _PN_LT_PLANS[key]
    if plan < 0 or ai >= cnt:
        return None
    g = torch.Generator(device=w.device).manual_seed(1234)
    x = (torch.randn((LT_M, K), device=w.device, generator=g) * 0.5).to(torch.bfloat16)
    ref = _gemm(x, w).float()
    y = torch.empty((LT_M, N), dtype=torch.bfloat16, device=w.device)
    try:
        state["lt_ext"].lt_run(plan, ai, x, w, y, state["lt_ws"])
        torch.cuda.synchronize()
    except RuntimeError:
        return None
    if float((y.float() - ref).norm() / ref.norm().clamp(min=1e-30)) > 1e-3:
        return None
    return plan, ai


def _gemm_lt(state, name, x, w):
    ch = state["lt"].get(name) if "lt" in state else None
    if ch is not None and x.shape[0] == LT_M and x.dtype == torch.bfloat16 and x.is_contiguous():
        return sk_lt.gemm(state["lt_ext"], state["lt_ws"], ch, x, w)
    return _gemm(x, w)


def _param(w):
    return nn.Parameter(w.contiguous(), requires_grad=False)


def _norm(cls, w, size, eps, **kw):
    norm = cls(size, eps=eps, has_weight=w is not None, zero_centered_gamma=True, **kw)
    if w is not None:
        norm.weight = _param(w)
        norm.precompute_effective_weight()
    return norm


def _residual(w):
    gate = MuseSpark1xNormPreservingResidualConnection(HIDDEN, temperature=0.3)
    gate.gate = _param(w)
    gate.precompute_coefficients()
    return gate


_E2M1_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _dequant_bank(packed, sf):
    """REFERENCE SEMANTICS ONLY (kept for the bit-identity test; NOT called in prepare -
    v8 materializes bank values per call in _bank_dequant). NVFP4 [E, N, K/2] + block
    scales [E, N, K/16] -> BF16 [E, N, K], global scale NOT applied. e2m1 * e4m3 has at
    most 6 significand bits: exact in BF16."""
    E, N, Kh = packed.shape
    K = Kh * 2
    grid = torch.tensor(_E2M1_GRID, dtype=torch.float32, device=packed.device)
    out = torch.empty((E, N, K), dtype=torch.bfloat16, device=packed.device)
    for e in range(E):
        p = packed[e]
        codes = torch.stack((p & 0x0F, p >> 4), dim=-1).flatten(-2)
        mag = grid[(codes & 0x7).long()]
        vals = torch.where((codes & 0x8) != 0, -mag, mag)
        out[e] = (vals.view(N, K // 16, 16) * sf[e].float().unsqueeze(-1)).view(N, K).to(torch.bfloat16)
        del p, codes, mag, vals
    return out


def _marlin_bank(weights):
    device = weights["w13"].device
    layer = types.SimpleNamespace(
        quant_config=types.SimpleNamespace(group_size=16),
        moe_runner_config=types.SimpleNamespace(is_gated=True),
        intermediate_size_per_partition=weights["w13"].shape[1] // 2,
        params_dtype=torch.bfloat16,
        w13_weight=weights["w13"].contiguous(),
        w2_weight=weights["w2"].contiguous(),
        w13_weight_scale=weights["w13_sf"].contiguous(),
        w2_weight_scale=weights["w2_sf"].contiguous(),
        w13_weight_scale_2=weights["w13_gs"].contiguous(),
        w2_weight_scale_2=weights["w2_gs"].contiguous(),
    )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    return {
        "w13": layer.w13_weight.data, "w13_s": layer.w13_weight_scale.data, "w13_gs": layer.w13_weight_scale_2.data,
        "w2": layer.w2_weight.data, "w2_s": layer.w2_weight_scale.data, "w2_gs": layer.w2_weight_scale_2.data,
        "size_n": layer.intermediate_size_per_partition,
        "workspace": marlin_make_workspace(device, max_blocks_per_sm=4),
    }


def _inv_freq_for(state, theta, dim, device):
    key = (float(theta), int(dim))
    t = state["rope_cache"].get(key)
    if t is None:
        t = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
        state["rope_cache"][key] = t.contiguous()
        t = state["rope_cache"][key]
    return t



# ============================ wave-10: NVFP4 production-family grouped GEMM ============================
# TRT-LLM SM90 mixed-input grouped GEMM (in-image flashinfer csrc + cutlass 4.5) ported at source
# level to NVFP4: e2m1 weights (re-interleaved in prepare, a pure permutation), e4m3 g16 scales
# (folded layout, a pure permutation), fp32 per-expert global scale in the epilogue alpha.
# Pre-MMA scaling: decoded bf16 = e2m1 * s * 2^-7 EXACTLY (PRMT+IMAD scale multiplier folded into
# the decode's HMUL2); see muse_moe_w4a16/LOG.md "wave-10".
_NV4_SRC = r'''// okc wave-10: NVFP4 MoE (W4A16) for SM90 built on TRT-LLM's grouped mixed-input GEMM family.
// Kernels: route (1 CTA) -> gather (x rows, expert-contiguous) -> GEMM1 (grouped, alpha=gs13*2^7)
// -> silu*mul -> GEMM2 (grouped, alpha=gs2*2^7) -> finalize (post-norm + weighted sum).
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/extension.h>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass_extensions/epilogue/collective/sm90_epilogue_array_tma_warpspecialized_mixed_input.hpp"
#include "cutlass_extensions/gemm/kernel/sm90_gemm_array_tma_warpspecialized_cooperative_precomputed.hpp"
#include "cutlass_extensions/gemm/kernel/sm90_tile_scheduler_group_precomputed.hpp"
// okc wave-10: NVFP4 (e2m1 weights, e4m3 group-16 scales) x BF16 grouped mixed-input
// mainloop for SM90, adapted at source level from TRT-LLM's
// CollectiveMmaArrayMixedInput<MainloopSm90ArrayTmaGmmaWarpSpecializedMixedInput> (folded
// weight-scale storage, TMA + bulk-copy producer, LDSM + in-register decode + RS wgmma).
//
// Changes vs the production MXFP4 mainloop:
//  * ScalingGroupSize 32 -> 16, ElementScale ue8m0 -> e4m3 (folded smem layout re-derived:
//    64x128 fold block = 512 B, 32 folded-M rows x 16 B, [m-slice(2)][group(8)] per row).
//  * PRE-MMA scaling: the e4m3 scale is folded into the multiplier of the bf16 bit-placement
//    decode (TRT-LLM's "triton" fp4->bf16 converter multiplies by a constant 2^126 bias; we
//    multiply by s*2^119 instead, built with 1 PRMT + 1 IMAD from the raw e4m3 byte), so the
//    decoded bf16 = e2m1 * s * 2^-7 EXACTLY (6 significant bits <= 8).  No intermediate
//    accumulators, no per-group wgmma waits; the global scale (and the 2^7) go to the
//    epilogue alpha.  Assumes non-negative, non-subnormal e4m3 scales (checked in prepare()).

#include "cute/algorithm/functional.hpp"
#include "cute/algorithm/gemm.hpp"
#include "cute/arch/cluster_sm90.hpp"
#include "cute/arch/copy_sm90.hpp"
#include "cute/atom/mma_atom.hpp"
#include "cute/numeric/arithmetic_tuple.hpp"
#include "cutlass/cuda_host_adapter.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/collective/mixed_input_utils.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/numeric_types.h"
#include "cutlass/pipeline/pipeline.hpp"
#include "cutlass/trace.h"

namespace cutlass::gemm::collective {
using namespace cute;

template <int Stages_, class ClusterShape_>
struct MainloopSm90Nv4PreScale {
  constexpr static int Stages = Stages_;
  using ClusterShape = ClusterShape_;
  using ArchTag = arch::Sm90;
  using Schedule = KernelPtrArrayTmaWarpSpecializedCooperative;
};

// bf16x2 multiplier (s*2^119, s*2^119) from an e4m3 byte b (b < 0x80, exponent field != 0 or b==0):
// bits = (b << 4) + (239 << 7) per 16-bit lane.  'w' holds 4 scale bytes; J selects one.
template <int J>
CUTLASS_DEVICE uint32_t nv4_scale_mult(uint32_t w) {
  uint32_t t;
  constexpr uint32_t sel = 0x4040u | (uint32_t(J) << 8) | uint32_t(J);
  asm volatile("prmt.b32 %0, %1, %2, %3;\n" : "=r"(t) : "r"(w), "r"(0u), "n"(sel));
  return t * 16u + 0x77807780u;
}

CUTLASS_DEVICE uint32_t nv4_hmul2_bf16(uint32_t a, uint32_t b) {
  uint32_t d;
  asm volatile("mul.rn.bf16x2 %0, %1, %2;\n" : "=r"(d) : "r"(a), "r"(b));
  return d;
}

// TRT-LLM interleaved fp4x8 -> 4 bf16x2 (registers r0..r3 = A-fragment regs (row g, k0..1),
// (row g+8, k0..1), (row g, k8..9), (row g+8, k8..9)), scaled by mg (row g) / mg8 (row g+8).
CUTLASS_DEVICE void nv4_decode(uint32_t src, uint32_t mg, uint32_t mg8, uint32_t* out) {
#if defined(W10_NODEC) && W10_NODEC
  // diagnostics: skeleton without the decode ALU work (wrong numbers by design)
  out[0] = src;
  out[1] = src;
  out[2] = src;
  out[3] = src;
  return;
#endif
  uint32_t first = src & 0x81C081C0u;
  uint32_t second = (src << 3) & 0x81C081C0u;
  uint32_t third = (src << 6) & 0x81C081C0u;
  uint32_t fourth_s = (src << 1) & 0x80008000u;
  uint32_t fourth_e = src >> 3;
  constexpr uint32_t immLut = (0xf0 & 0xcc) | 0xaa;
  asm volatile("lop3.b32 %0, %0, %1, %2, %3;\n"
               : "+r"(fourth_e)
               : "n"(0x01800180u), "r"(fourth_s), "n"(immLut));
  uint32_t fourth_m = src >> 7;
  uint32_t fourth;
  asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n"
               : "=r"(fourth)
               : "r"(fourth_m), "n"(0x00400040u), "r"(fourth_e), "n"(immLut));
  out[0] = nv4_hmul2_bf16(first, mg);
  out[1] = nv4_hmul2_bf16(second, mg8);
  out[2] = nv4_hmul2_bf16(third, mg);
  out[3] = nv4_hmul2_bf16(fourth, mg8);
}

template <class DispatchPolicy_, class TileShape_, class TiledMma_, class GmemTiledCopyA_,
          class SmemLayoutAtomA_, class GmemTiledCopyB_, class SmemLayoutAtomB_>
struct Nv4Mainloop {
  using DispatchPolicy = DispatchPolicy_;
  using TileShape = TileShape_;
  using KernelSchedule = typename DispatchPolicy::Schedule;
  using ClusterShape = typename DispatchPolicy::ClusterShape;
  static constexpr int Stages = DispatchPolicy::Stages;

  // A = weights (transformed, K-major), B = activations (bf16, K-major)
  using ElementA = cutlass::float_e2m1_t;
  using ElementB = cutlass::bfloat16_t;
  using ElementScale = cutlass::float_e4m3_t;
  using StrideA = cute::Stride<int64_t, cute::Int<1>, cute::Int<0>>*;
  using InternalStrideA = cute::remove_pointer_t<StrideA>;
  using StrideB = cute::Stride<int64_t, cute::Int<1>, cute::Int<0>>*;
  using InternalStrideB = cute::remove_pointer_t<StrideB>;
  using StrideScale = cute::Stride<cute::Int<1>, int64_t, int64_t>;
  using NonVoidStrideScale = StrideScale;
  using NonVoidElementScale = ElementScale;

  static constexpr int ScalingGroupSize = 16;

  using TiledMma = TiledMma_;
  using ElementAccumulator = typename TiledMma::ValTypeC;
  using GmemTiledCopyA = GmemTiledCopyA_;
  using GmemTiledCopyB = GmemTiledCopyB_;
  using SmemLayoutAtomA = SmemLayoutAtomA_;
  using SmemLayoutAtomB = SmemLayoutAtomB_;
  using ArchTag = typename DispatchPolicy::ArchTag;

  // Same as the production mainloop with IsATransformed (no swap inside the collective)
  using SwappedStrideA = StrideA;
  using SwappedStrideB = StrideB;
  using InternalSwappedStrideA = InternalStrideA;
  using InternalSwappedStrideB = InternalStrideB;
  using SwappedSmemLayoutAtomA = SmemLayoutAtomA;
  using SwappedSmemLayoutAtomB = SmemLayoutAtomB;
  using RealSwappedElementA = ElementA;
  using RealSwappedElementB = ElementB;
  using SwappedElementA = uint_bit_t<4>;
  using SwappedElementB = uint_bit_t<16>;
  using TmaElementA = uint8_t;

  using MainloopPipeline = cutlass::PipelineTmaAsync<Stages>;
  using PipelineState = cutlass::PipelineState<Stages>;
  using PipelineParams = typename MainloopPipeline::Params;
  static constexpr int NumProducerThreadEvents = 1;

  using SmemLayoutA = decltype(detail::get_smem_layout<Stages>(
      SmemLayoutAtomA{}, select<0, 2>(TileShape{}), InternalStrideA{}));
  using SmemLayoutB = decltype(detail::get_smem_layout<Stages>(
      SmemLayoutAtomB{}, select<1, 2>(TileShape{}), InternalStrideB{}));

  // Folded weight-scale storage (one 16B line per folded-M row of a 64x128 fold block)
  static constexpr int WSLogicalM = 64;
  static constexpr int WSLogicalK = 128;
  static constexpr int WSPhysCols = 16;                               // 16 e4m3 per 16B
  static constexpr int WSGroupsPerFold = WSLogicalK / ScalingGroupSize;  // 8
  static constexpr int WSMSlices = WSPhysCols / WSGroupsPerFold;         // 2
  static constexpr int WSFoldedM = WSLogicalM / WSMSlices;               // 32
  static constexpr int WSMBlocks = size<0>(TileShape{}) / WSLogicalM;
  static constexpr int WSKBlocks = size<2>(TileShape{}) / WSLogicalK;
  static constexpr int WSFoldBytes = WSLogicalM * WSLogicalK / ScalingGroupSize;  // 512
  static constexpr int WSBytesPerStage = WSFoldBytes * WSMBlocks * WSKBlocks;
  static constexpr uint32_t WeightScaleBulkCopyBytes = WSFoldBytes * WSKBlocks;
  static_assert(size<0>(TileShape{}) % WSLogicalM == 0, "TileM multiple of 64");
  static_assert(size<2>(TileShape{}) % WSLogicalK == 0, "TileK multiple of 128");
  static_assert(WeightScaleBulkCopyBytes % 16 == 0);

  static constexpr size_t SmemAlignmentA = cutlass::detail::alignment_for_swizzle(SmemLayoutA{});
  static constexpr size_t SmemAlignmentB = cutlass::detail::alignment_for_swizzle(SmemLayoutB{});
  static_assert(SmemAlignmentA >= 128 and SmemAlignmentB >= 128, "Require at least 128B alignment");

  struct SharedStorage {
    struct TensorStorage {
      CUTE_ALIGNAS(SmemAlignmentA)
      cute::ArrayEngine<RealSwappedElementA, cute::cosize_v<SmemLayoutA>> smem_A;
      CUTE_ALIGNAS(SmemAlignmentB)
      cute::ArrayEngine<typename TiledMma::ValTypeB, cute::cosize_v<SmemLayoutB>> smem_B;
      CUTE_ALIGNAS(16) cute::array<uint8_t, WSBytesPerStage * Stages> smem_scale;
    } tensors;
    struct TensorMapStorage {};
    using PipelineStorage = typename MainloopPipeline::SharedStorage;
    PipelineStorage pipeline;
  };
  using TensorStorage = typename SharedStorage::TensorStorage;
  using TensorMapStorage = typename SharedStorage::TensorMapStorage;
  using PipelineStorage = typename SharedStorage::PipelineStorage;

  static constexpr bool IsGroupedGemmKernel = true;
  static constexpr bool RequiresTensormapUpdateOnBatchChange = false;
  static constexpr bool RequiresPrebuiltTensormapAcquireOnBatchChange = true;

  struct Arguments {
    ElementA const** ptr_A;
    StrideA dA;
    ElementB const** ptr_B;
    StrideB dB;
    ElementScale const** ptr_S = nullptr;
    NonVoidStrideScale const* dS{};
    int chunk_size = 0;
    cute::TmaDescriptor const* ptr_A_prebuilt_tma_desc = nullptr;
    cute::TmaDescriptor const* ptr_B_prebuilt_tma_descs = nullptr;
  };

  struct Params {
    using TmaStrideA = decltype(cute::make_stride(cute::get<0>(InternalSwappedStrideA{}),
                                                  cute::get<1>(InternalSwappedStrideA{}),
                                                  cute::Int<32>{}));
    using LayoutA =
        decltype(detail::get_gmem_layout(repeat_like(TmaStrideA{}, int32_t(0)), TmaStrideA{}));
    using LayoutB = decltype(detail::get_gmem_layout(
        repeat_like(InternalSwappedStrideB{}, int32_t(0)), InternalSwappedStrideB{}));
    using TMA_A = decltype(make_tma_copy<TmaElementA>(
        GmemTiledCopyA{},
        make_tensor(detail::get_logical_ptr(static_cast<SwappedElementA const*>(nullptr)),
                    LayoutA{}),
        SmemLayoutA{}(_, _, cute::Int<0>{}), make_shape(shape<0>(TileShape{}), shape<2>(TileShape{})),
        size<1>(ClusterShape{})));
    using TMA_B = decltype(make_tma_copy(
        GmemTiledCopyB{},
        make_tensor(detail::get_logical_ptr(static_cast<SwappedElementB const*>(nullptr)),
                    LayoutB{}),
        SmemLayoutB{}(_, _, cute::Int<0>{}), make_shape(shape<1>(TileShape{}), shape<2>(TileShape{})),
        size<0>(ClusterShape{})));
    TMA_A tma_load_a;
    TMA_B tma_load_b;
    uint32_t tma_transaction_bytes = TmaTransactionBytes;
    cute::TmaDescriptor const* ptr_A_prebuilt_tma_desc;
    cute::TmaDescriptor const* ptr_B_prebuilt_tma_descs;
    SwappedElementA const** ptr_A;
    SwappedStrideA ptr_dA;
    SwappedElementB const** ptr_B;
    SwappedStrideB ptr_dB;
    NonVoidElementScale const** ptr_S;
    NonVoidStrideScale const* dS;
    int chunk_size;
    InternalSwappedStrideA dA;
    InternalSwappedStrideB dB;
    int num_groups;
  };

  static constexpr uint32_t TmaTransactionBytesMK = cutlass::bits_to_bytes(
      size<0>(SmemLayoutA{}) * size<1>(SmemLayoutA{}) * static_cast<uint32_t>(4));
  static constexpr uint32_t TmaTransactionBytesNK = cutlass::bits_to_bytes(
      size<0>(SmemLayoutB{}) * size<1>(SmemLayoutB{}) * static_cast<uint32_t>(16));
  static constexpr uint32_t TmaTransactionBytes =
      TmaTransactionBytesMK + TmaTransactionBytesNK + WSBytesPerStage;

  template <class ProblemShape>
  static constexpr Params to_underlying_arguments(ProblemShape problem_shapes,
                                                  Arguments const& args, void* workspace) {
    auto init_shape = repeat_like(typename ProblemShape::UnderlyingProblemShape{}, int32_t(1));
    auto init_M = get<0>(init_shape);
    auto init_N = get<1>(init_shape);
    auto init_K = get<2>(init_shape);
    const uint32_t mock_L = 1;
    SwappedElementA const* ptr_A_first_batch = reinterpret_cast<SwappedElementA const*>(args.ptr_A);
    SwappedElementB const* ptr_B_first_batch = reinterpret_cast<SwappedElementB const*>(args.ptr_B);
    SwappedStrideA ptr_dA = args.dA;
    SwappedStrideB ptr_dB = args.dB;
    InternalSwappedStrideA dA = InternalSwappedStrideA{};
    InternalSwappedStrideB dB = InternalSwappedStrideB{};
    typename Params::TmaStrideA tma_dA;
    Tensor tensor_a = make_tensor(
        ptr_A_first_batch, detail::get_gmem_layout(make_shape(init_M, init_K, mock_L), tma_dA));
    Tensor tensor_b = make_tensor(ptr_B_first_batch,
                                  detail::get_gmem_layout(make_shape(init_N, init_K, mock_L), dB));
    typename Params::TMA_A tma_load_a = make_tma_copy<TmaElementA>(
        GmemTiledCopyA{}, tensor_a, SmemLayoutA{}(_, _, cute::Int<0>{}),
        make_shape(shape<0>(TileShape{}), shape<2>(TileShape{})), size<1>(ClusterShape{}));
    typename Params::TMA_B tma_load_b =
        make_tma_copy(GmemTiledCopyB{}, tensor_b, SmemLayoutB{}(_, _, cute::Int<0>{}),
                      make_shape(shape<1>(TileShape{}), shape<2>(TileShape{})),
                      size<0>(ClusterShape{}));
    int num_groups_val = problem_shapes.groups();
    return {tma_load_a,
            tma_load_b,
            TmaTransactionBytes,
            args.ptr_A_prebuilt_tma_desc,
            args.ptr_B_prebuilt_tma_descs,
            reinterpret_cast<SwappedElementA const**>(args.ptr_A),
            ptr_dA,
            reinterpret_cast<SwappedElementB const**>(args.ptr_B),
            ptr_dB,
            reinterpret_cast<NonVoidElementScale const**>(args.ptr_S),
            args.dS,
            args.chunk_size,
            dA,
            dB,
            num_groups_val};
  }

  template <class ProblemShape>
  static size_t get_workspace_size(ProblemShape const&, Arguments const&, int) {
    return 0;
  }

  template <class ProblemShape>
  static cutlass::Status initialize_workspace(ProblemShape const&, Arguments const&, void*,
                                              cudaStream_t, CudaHostAdapter* = nullptr) {
    return cutlass::Status::kSuccess;
  }

  template <class ProblemShape>
  CUTLASS_HOST_DEVICE static bool can_implement(ProblemShape, Arguments const& args) {
    bool ok = args.ptr_S != nullptr && args.chunk_size == ScalingGroupSize &&
              args.ptr_A_prebuilt_tma_desc != nullptr && args.ptr_B_prebuilt_tma_descs != nullptr;
    return ok;
  }

  static constexpr int K_PIPE_MAX = Stages;
  static constexpr int K_PIPE_MMAS = 1;

  int current_group_idx_ = 0;
  cute::TmaDescriptor const* current_tma_desc_b_ = nullptr;

  template <class ProblemShape_MNKL>
  CUTLASS_DEVICE auto load_init(ProblemShape_MNKL const& problem_shape_MNKL,
                                Params const& mainloop_params) const {
    using X = Underscore;
    auto [M, N, K, L] = problem_shape_MNKL;
    const int32_t mock_L = 1;
    auto A_L = mainloop_params.num_groups;
    auto B_L = mock_L;
    Tensor mA_mkl = mainloop_params.tma_load_a.get_tma_tensor(
        shape(detail::get_gmem_layout(make_shape(M, K, A_L), mainloop_params.dA)));
    Tensor mB_nkl = mainloop_params.tma_load_b.get_tma_tensor(
        shape(detail::get_gmem_layout(make_shape(N, K, B_L), mainloop_params.dB)));
    Tensor gA_mkl = local_tile(mA_mkl, TileShape{}, make_coord(_, _, _), Step<_1, X, _1>{});
    Tensor gB_nkl = local_tile(mB_nkl, TileShape{}, make_coord(_, _, _), Step<X, _1, _1>{});
    int const scale_total_k128_blocks = int(K) / WSLogicalK;
    return cute::make_tuple(gA_mkl, gB_nkl, static_cast<NonVoidElementScale const*>(nullptr),
                            int64_t(0), scale_total_k128_blocks);
  }

  template <class... Ts, class... TMs, class KTileIterator, class BlockCoord>
  CUTLASS_DEVICE void load(Params const& mainloop_params, MainloopPipeline pipeline,
                           PipelineState smem_pipe_write, cute::tuple<Ts...> const& load_inputs,
                           cute::tuple<TMs...> const& input_tensormaps, BlockCoord const& blk_coord,
                           KTileIterator k_tile_iter, int k_tile_count, int thread_idx,
                           uint32_t block_rank_in_cluster, TensorStorage& shared_tensors) {
    Tensor sA_ = make_tensor(make_smem_ptr(shared_tensors.smem_A.begin()), SmemLayoutA{});
    Tensor sB_ = make_tensor(make_smem_ptr(shared_tensors.smem_B.begin()), SmemLayoutB{});
    Tensor sA = as_position_independent_swizzle_tensor(sA_);
    Tensor sB = as_position_independent_swizzle_tensor(sB_);
    constexpr uint32_t cluster_shape_x = get<0>(ClusterShape());
    uint2 cluster_local_block_id = {block_rank_in_cluster % cluster_shape_x,
                                    block_rank_in_cluster / cluster_shape_x};
    Tensor gA_mkl = get<0>(load_inputs);
    Tensor gB_nkl = get<1>(load_inputs);
    auto block_tma_a = mainloop_params.tma_load_a.get_slice(cluster_local_block_id.y);
    auto block_tma_b = mainloop_params.tma_load_b.get_slice(cluster_local_block_id.x);
    auto [m_coord, n_coord, k_coord, l_coord] = blk_coord;
    auto a_l_coord = current_group_idx_;
    auto b_l_coord = cute::Int<0>{};
    Tensor gA = gA_mkl(_, _, m_coord, _, a_l_coord);
    Tensor gB = gB_nkl(_, _, n_coord, _, b_l_coord);
    Tensor tAgA = block_tma_a.partition_S(gA);
    Tensor tAsA = block_tma_a.partition_D(sA);
    Tensor tBgB = block_tma_b.partition_S(gB);
    Tensor tBsB = block_tma_b.partition_D(sB);
    uint16_t mcast_mask_a = 0;
    uint16_t mcast_mask_b = 0;
    if constexpr (cute::is_same_v<GmemTiledCopyA, SM90_TMA_LOAD_MULTICAST>) {
      auto block_layout = Layout<ClusterShape>{};
      for (int n = 0; n < size<1>(block_layout); ++n) {
        mcast_mask_a |= (uint16_t(1) << block_layout(cluster_local_block_id.x, n, Int<0>{}));
      }
    }
    if constexpr (cute::is_same_v<GmemTiledCopyB, SM90_TMA_LOAD_MULTICAST>) {
      auto block_layout = Layout<ClusterShape>{};
      for (int m = 0; m < size<0>(block_layout); ++m) {
        mcast_mask_b |= (uint16_t(1) << block_layout(m, cluster_local_block_id.y, Int<0>{}));
      }
    }
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 0; --k_tile_count) {
      pipeline.producer_acquire(smem_pipe_write);
      using BarrierType = typename MainloopPipeline::ProducerBarrierType;
      BarrierType* tma_barrier = pipeline.producer_get_barrier(smem_pipe_write);
      int write_stage = smem_pipe_write.index();
      if (cute::elect_one_sync()) {
#if defined(W10_L2ONLY) && W10_L2ONLY
        // diagnostics: always re-load k-tile 0 of this row tile (L2-resident) -> consumer ceiling
        copy(mainloop_params.tma_load_a.with(mainloop_params.ptr_A_prebuilt_tma_desc, *tma_barrier,
                                             mcast_mask_a),
             tAgA(_, _, _, 0), tAsA(_, _, _, write_stage));
#else
        copy(mainloop_params.tma_load_a.with(mainloop_params.ptr_A_prebuilt_tma_desc, *tma_barrier,
                                             mcast_mask_a),
             tAgA(_, _, _, *k_tile_iter), tAsA(_, _, _, write_stage));
#endif
        copy(mainloop_params.tma_load_b.with(current_tma_desc_b_, *tma_barrier, mcast_mask_b),
             tBgB(_, _, _, *k_tile_iter), tBsB(_, _, _, write_stage));
        auto scale_ptr = get<2>(load_inputs);
#if defined(W10_L2ONLY) && W10_L2ONLY
        int const scale_k_tile = 0;
#else
        int const scale_k_tile = *k_tile_iter;
#endif
        int const scale_total_k128_blocks = get<4>(load_inputs);
        int const scale_k128_offset = scale_k_tile * WSKBlocks;
        int const scale_m64_offset = int(m_coord) * int(size<0>(TileShape{})) / WSLogicalM;
        auto* scale_base = reinterpret_cast<uint8_t const*>(scale_ptr);
        CUTLASS_PRAGMA_UNROLL
        for (int lm = 0; lm < WSMBlocks; ++lm) {
          int const m64_block = scale_m64_offset + lm;
          int64_t const fold = int64_t(m64_block) * int64_t(scale_total_k128_blocks) +
                               int64_t(scale_k128_offset);
          auto* g = reinterpret_cast<void const*>(scale_base + fold * int64_t(WSFoldBytes));
          auto* s = static_cast<void*>(shared_tensors.smem_scale.data() +
                                       write_stage * WSBytesPerStage + lm * WSFoldBytes * WSKBlocks);
          cute::SM90_BULK_COPY_G2S::copy(g, reinterpret_cast<uint64_t*>(tma_barrier), s,
                                         WeightScaleBulkCopyBytes);
        }
      }
      ++k_tile_iter;
      ++smem_pipe_write;
    }
  }

  CUTLASS_DEVICE void load_tail(MainloopPipeline pipeline, PipelineState smem_pipe_write) {
    int lane_predicate = cute::elect_one_sync();
    if (lane_predicate) {
      pipeline.producer_tail(smem_pipe_write);
    }
  }

  // ---- consumer -------------------------------------------------------------------------
  template <class FrgTensorC>
  CUTLASS_DEVICE void mma(MainloopPipeline pipeline, PipelineState smem_pipe_read,
                          FrgTensorC& accum, int k_tile_count, int thread_idx,
                          TensorStorage& shared_tensors, Params const& mainloop_params) {
    static_assert(is_rmem<FrgTensorC>::value, "C tensor must be rmem resident.");
    Tensor sA_ = make_tensor(make_smem_ptr(shared_tensors.smem_A.begin()), SmemLayoutA{});
    Tensor sA = as_position_independent_swizzle_tensor(sA_);
    Tensor sB = make_tensor(make_smem_ptr(shared_tensors.smem_B.begin()), SmemLayoutB{});

    constexpr int MmaWarpGroups = size(TiledMma{}) / NumThreadsPerWarpGroup;
    Layout warp_group_thread_layout =
        make_layout(Int<MmaWarpGroups>{}, Int<NumThreadsPerWarpGroup>{});
    int warp_group_idx = __shfl_sync(0xFFFFFFFF, thread_idx / NumThreadsPerWarpGroup, 0);

    TiledMma tiled_mma;
    auto mma_thread_slice = tiled_mma.get_thread_slice(thread_idx);
    auto mma_warpgroup_slice = tiled_mma.get_slice(warp_group_thread_layout(warp_group_idx));
    Tensor tCrA_mma = mma_thread_slice.partition_fragment_A(sA(_, _, Int<0>{}));  // (MMA,MMA_M,MMA_K)
    Tensor tCsB = mma_warpgroup_slice.partition_B(sB);
    Tensor tCrB = mma_warpgroup_slice.make_fragment_B(tCsB);

    using SmemCopyAtomA_LDSM = Copy_Atom<SM75_U32x4_LDSM_N, ElementB>;
    auto smem_tiled_copy_A_LDSM = make_tiled_copy_A(SmemCopyAtomA_LDSM{}, tiled_mma);
    auto smem_thr_copy_A_LDSM = smem_tiled_copy_A_LDSM.get_thread_slice(thread_idx);
    Tensor sA_LDSM = recast<ElementB>(sA);
    auto tCsA_LDSM = smem_thr_copy_A_LDSM.partition_S(sA_LDSM);
    using ABBitWidthRatio = Int<16 / 4>;
    auto tCrA_load_LDSM_shape =
        replace<2>(tCrA_mma.shape(), size(get<2>(tCrA_mma.shape())) / ABBitWidthRatio{});
    Tensor tCrA_load_LDSM = make_fragment_like<ElementB>(tCrA_load_LDSM_shape);
    Tensor tCrA_copy_view_LDSM = smem_thr_copy_A_LDSM.retile_D(tCrA_load_LDSM);

    constexpr int K_BLOCK_MAX = size<2>(tCrA_mma);
    constexpr int K_LDSM_MAX = size<2>(tCsA_LDSM);
    static_assert(K_BLOCK_MAX == size<2>(TileShape{}) / 16, "one k16 per k-block");
    static_assert(K_LDSM_MAX * 4 == K_BLOCK_MAX);
    static_assert(size<1>(tCrA_mma) == 1, "64 rows per warpgroup");
    static_assert(cosize(tCrA_mma(_, _, 0).layout()) == 8 || true);

    // raw fp4 registers: LDSM k-block L holds 4 consecutive u32 = mma k-blocks 4L..4L+3
    uint32_t* raw = reinterpret_cast<uint32_t*>(raw_pointer_cast(tCrA_load_LDSM.data()));
    uint32_t* areg = reinterpret_cast<uint32_t*>(raw_pointer_cast(tCrA_mma.data()));
    // per-thread scale addresses inside one stage (rows g, g+8 of this warpgroup's 64-row block)
    int const wg_tid = thread_idx % NumThreadsPerWarpGroup;
    int const g = (wg_tid / 32) * 16 + (wg_tid % 32) / 4;
    int const g8 = g + 8;
    int const off_g = (g % 32) * 16 + (g / 32) * 8 + warp_group_idx * WSFoldBytes * WSKBlocks;
    int const off_g8 = (g8 % 32) * 16 + (g8 / 32) * 8 + warp_group_idx * WSFoldBytes * WSKBlocks;
    uint8_t const* sbase = shared_tensors.smem_scale.data();
    uint32_t sc_g[2 * WSKBlocks];
    uint32_t sc_g8[2 * WSKBlocks];

    auto load_scales = [&](int stage) {
      uint8_t const* p = sbase + stage * WSBytesPerStage;
      CUTLASS_PRAGMA_UNROLL
      for (int f = 0; f < WSKBlocks; ++f) {
        uint2 a = *reinterpret_cast<uint2 const*>(p + off_g + f * WSFoldBytes);
        uint2 b = *reinterpret_cast<uint2 const*>(p + off_g8 + f * WSFoldBytes);
        sc_g[2 * f] = a.x;
        sc_g[2 * f + 1] = a.y;
        sc_g8[2 * f] = b.x;
        sc_g8[2 * f + 1] = b.y;
      }
    };
    auto ldsm = [&](int kl, int stage) {
      if (kl < K_LDSM_MAX) {
        copy(smem_tiled_copy_A_LDSM, tCsA_LDSM(_, _, kl, stage), tCrA_copy_view_LDSM(_, _, kl));
      }
    };
    auto convert = [&](auto kb_c) {
      constexpr int kb = decltype(kb_c)::value;
      constexpr int word = kb / 4;          // which u32 of the 8 scale bytes / 4
      constexpr int byte = kb % 4;
      uint32_t mg = nv4_scale_mult<byte>(sc_g[word]);
      uint32_t mg8 = nv4_scale_mult<byte>(sc_g8[word]);
      nv4_decode(raw[kb], mg, mg8, areg + 4 * kb);
    };

    // --- first k-tile prologue
    pipeline.consumer_wait(smem_pipe_read);
    int read_stage = smem_pipe_read.index();
    ldsm(0, read_stage);
    ldsm(1, read_stage);
    load_scales(read_stage);
    convert(Int<0>{});
    tiled_mma.accumulate_ = GMMA::ScaleOut::Zero;
    PipelineState smem_pipe_release = smem_pipe_read;

#if defined(W10_PIPE) && W10_PIPE == 1
    // Rolling half-split: commit the k-tile as two wgmma groups (H1 = k-blocks [0,KB/2),
    // H2 = [KB/2,KB)); wait<1> instead of wait<0> so the tensor pipe never drains at the
    // k-tile boundary.  Register reuse: next tile's H1 regs are rewritten only after this
    // tile's H1 retired (wait<1> with H2 pending); H2 regs after previous H2 retired.
    constexpr int KH = K_BLOCK_MAX / 2;
    bool have_prev = false;
    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 0; --k_tile_count) {
      read_stage = smem_pipe_read.index();
      warpgroup_fence_operand(accum);
      cute::for_each(cute::make_seq<KH>{}, [&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value;
        warpgroup_arrive();
        cute::gemm(tiled_mma, tCrA_mma(_, _, Int<kb>{}), tCrB(_, _, Int<kb>{}, read_stage), accum);
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        if constexpr (kb + 2 < K_LDSM_MAX) {
          ldsm(kb + 2, read_stage);
        }
        if constexpr (kb + 1 < KH) {
          convert(Int<kb + 1>{});
        }
      });
      warpgroup_commit_batch();
      // previous tile's H2 must retire before its stage is released / H2 regs rewritten
      warpgroup_wait<1>();
      if (have_prev) {
        pipeline.consumer_release(smem_pipe_release);
        ++smem_pipe_release;
      }
      have_prev = true;
      convert(Int<KH>{});
      cute::for_each(cute::make_seq<KH>{}, [&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value + KH;
        warpgroup_arrive();
        cute::gemm(tiled_mma, tCrA_mma(_, _, Int<kb>{}), tCrB(_, _, Int<kb>{}, read_stage), accum);
        if constexpr (kb + 1 < K_BLOCK_MAX) {
          convert(Int<kb + 1>{});
        }
      });
      warpgroup_commit_batch();
      ++smem_pipe_read;
      if (k_tile_count > 1) {
        pipeline.consumer_wait(smem_pipe_read);
        int next_stage = smem_pipe_read.index();
        ldsm(0, next_stage);
        ldsm(1, next_stage);
        load_scales(next_stage);
        warpgroup_wait<1>();  // this tile's H1 retired -> its regs (k-blocks 0..KH-1) free
        convert(Int<0>{});
      }
    }
    warpgroup_wait<0>();
    warpgroup_fence_operand(accum);
    if (have_prev) {
      // stages of tiles 0..T-2 released above except the one of tile T-2 (released at the
      // last tile's mid-point) -> nothing left here; mma_tail releases tile T-1.
    }
    return;
#endif

    CUTLASS_PRAGMA_NO_UNROLL
    for (; k_tile_count > 0; --k_tile_count) {
      read_stage = smem_pipe_read.index();
      warpgroup_fence_operand(accum);
      cute::for_each(cute::make_seq<K_BLOCK_MAX>{}, [&](auto kb_c) {
        constexpr int kb = decltype(kb_c)::value;
#if defined(W10_NOMMA) && W10_NOMMA
        // diagnostics: no tensor-core work; keep the A registers live with a cheap asm sink
        asm volatile("" ::"r"(areg[4 * kb]), "r"(areg[4 * kb + 1]), "r"(areg[4 * kb + 2]),
                     "r"(areg[4 * kb + 3]));
#else
        warpgroup_arrive();
        cute::gemm(tiled_mma, tCrA_mma(_, _, Int<kb>{}), tCrB(_, _, Int<kb>{}, read_stage), accum);
#endif
        tiled_mma.accumulate_ = GMMA::ScaleOut::One;
        if constexpr (kb + 2 < K_LDSM_MAX) {
          ldsm(kb + 2, read_stage);
        }
        if constexpr (kb + 1 < K_BLOCK_MAX) {
          convert(Int<kb + 1>{});
        }
      });
      warpgroup_commit_batch();
      ++smem_pipe_read;
      if (k_tile_count > 1) {
        pipeline.consumer_wait(smem_pipe_read);
        int next_stage = smem_pipe_read.index();
        ldsm(0, next_stage);
        ldsm(1, next_stage);
        warpgroup_wait<0>();
        warpgroup_fence_operand(accum);
        pipeline.consumer_release(smem_pipe_release);
        ++smem_pipe_release;
        load_scales(next_stage);
        convert(Int<0>{});
      }
    }
    warpgroup_wait<0>();
    warpgroup_fence_operand(accum);
  }

  CUTLASS_DEVICE void mma_tail(MainloopPipeline pipeline, PipelineState smem_pipe_release,
                               int k_tile_count) {
    smem_pipe_release.advance(k_tile_count - 1);
    pipeline.consumer_release(smem_pipe_release);
  }

  CUTLASS_DEVICE auto tensormaps_init(Params const& mainloop_params, TensorMapStorage&, int32_t,
                                      int32_t) {
    return cute::make_tuple(mainloop_params.ptr_A_prebuilt_tma_desc,
                            mainloop_params.ptr_B_prebuilt_tma_descs);
  }
  template <class... TMs>
  CUTLASS_DEVICE void tensormaps_cp_fence_release(TensorMapStorage&, cute::tuple<TMs...> const&) {}
  template <class... TMs>
  CUTLASS_DEVICE void tensormaps_fence_acquire(cute::tuple<TMs...> const& input_tensormaps) {
    cute::tma_descriptor_fence_acquire(get<0>(input_tensormaps));
    cute::tma_descriptor_fence_acquire(current_tma_desc_b_);
  }
  template <class InputTensors, class ProblemShape_MNKL>
  CUTLASS_DEVICE InputTensors tensors_perform_update(InputTensors const& input_tensors,
                                                     Params const& mainloop_params,
                                                     ProblemShape_MNKL, int32_t next_batch) {
    current_group_idx_ = next_batch;
    current_tma_desc_b_ = mainloop_params.ptr_B_prebuilt_tma_descs + next_batch;
    return cute::make_tuple(get<0>(input_tensors), get<1>(input_tensors),
                            mainloop_params.ptr_S[next_batch], get<3>(input_tensors),
                            get<4>(input_tensors));
  }
  template <class... TMs, class ProblemShape_MNKL>
  CUTLASS_DEVICE void tensormaps_perform_update(TensorMapStorage&, Params const&,
                                                cute::tuple<TMs...> const&, ProblemShape_MNKL,
                                                int32_t) {}
};

}  // namespace cutlass::gemm::collective


using namespace cute;

namespace w10 {

constexpr int kE = 32;  // local experts (ep8)

// ------------------------------------------------------------------ GEMM type assembly
template <int TM, int TN, int TK, int CM>
struct Nv4Gemm {
  using TileShape = Shape<Int<TM>, Int<TN>, Int<TK>>;
  using ClusterShape = Shape<Int<CM>, _1, _1>;
  using ElementAct = cutlass::bfloat16_t;
  using ElementOut = cutlass::bfloat16_t;
  using KernelSchedule = cutlass::gemm::KernelPtrArrayTmaWarpSpecializedCooperative;
  using EpilogueSchedule = cutlass::epilogue::PtrArrayTmaWarpSpecializedCooperative;

  using TiledMma = decltype(cute::make_tiled_mma(
      cute::GMMA::rs_op_selector<cutlass::bfloat16_t, cutlass::bfloat16_t, float, TileShape,
                                 GMMA::Major::K, GMMA::Major::K>(),
      Layout<Shape<_2, _1, _1>>{}));
  using GmemTiledCopyA =
      decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<1>(ClusterShape{})));
  using GmemTiledCopyB =
      decltype(cutlass::gemm::collective::detail::sm90_cluster_shape_to_tma_atom(shape<0>(ClusterShape{})));
  using SmemLayoutAtomA = decltype(cutlass::gemm::collective::detail::rs_smem_selector<
                                   GMMA::Major::K, cutlass::float_e2m1_t, Int<TM>, Int<TK>, false>());
  using SmemLayoutAtomB = decltype(cutlass::gemm::collective::detail::rs_smem_selector<
                                   GMMA::Major::K, cutlass::bfloat16_t, Int<TN>, Int<TK>, false>());

  using FusionOperation =
      cutlass::epilogue::fusion::LinearCombination<ElementOut, float, ElementOut, float>;
  using LayoutD_T = cutlass::layout::ColumnMajor;  // D^T of the swapped (W x X^T) product
  using CollectiveEpilogue =
      typename tensorrt_llm::cutlass_extensions::epilogue::collective::MixedInputSm90TmaEpilogueBuilder<
          cutlass::arch::Sm90, cutlass::arch::OpClassTensorOp, TileShape, ClusterShape,
          cutlass::epilogue::collective::EpilogueTileAuto, float, float, ElementOut, LayoutD_T*,
          8, ElementOut, LayoutD_T*, 8, EpilogueSchedule, FusionOperation>::CollectiveOp;

  static constexpr int kStageBytes = TM * TK / 2 + TN * TK * 2 + (TM / 64) * (TK / 128) * 512;
  static constexpr int kCarve = int(sizeof(typename CollectiveEpilogue::SharedStorage)) + 2048;
  static constexpr int kStages0 = (232448 - kCarve) / (kStageBytes + 64);
  static constexpr int kStages = kStages0 > 8 ? 8 : kStages0;

  using Mainloop = cutlass::gemm::collective::Nv4Mainloop<
      cutlass::gemm::collective::MainloopSm90Nv4PreScale<kStages, ClusterShape>, TileShape, TiledMma,
      GmemTiledCopyA, SmemLayoutAtomA, GmemTiledCopyB, SmemLayoutAtomB>;
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using GemmKernel =
      cutlass::gemm::kernel::GemmUniversalPrecomputedScheduler<ProblemShape, Mainloop, CollectiveEpilogue>;
  using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
  using StrideD = typename GemmKernel::InternalStrideD;
};

// ------------------------------------------------------------------ precomputed work map
// (copied from TRT-LLM moe_gemm_tma_ws_mixed_input_prebuild.h; TLLM checks -> TORCH_CHECK)
using PrecomputedWorkTileCodec = cutlass::gemm::kernel::detail::PrecomputedGroupWorkTile;
static constexpr int kSchedThreads = 128;
static constexpr int kMaxSwizzle = 2;

CUTLASS_HOST_DEVICE uint64_t div_up(uint64_t v, uint64_t d) { return (v + d - 1) / d; }
CUTLASS_HOST_DEVICE uint64_t round_up_mult(uint64_t v, uint64_t m) { return div_up(v, m) * m; }
inline size_t align_bytes(size_t v, size_t a) { return ((v + a - 1) / a) * a; }
inline int log_swizzle_size(uint64_t bm, uint64_t bn, int maxsw) {
  int const mn = static_cast<int>(bm < bn ? bm : bn);
  if (maxsw >= 8 && mn >= 6) return 3;
  if (maxsw >= 4 && mn >= 3) return 2;
  if (maxsw >= 2 && mn >= 2) return 1;
  return 0;
}
template <int TM, int TN, int CM, int CN>
inline uint64_t max_work_tiles(int num_experts, int64_t total_tokens, int64_t channels) {
  if (num_experts <= 0 || total_tokens <= 0 || channels <= 0) return 0;
  int const swl = log_swizzle_size(static_cast<uint64_t>(total_tokens), 1, kMaxSwizzle);
  uint64_t const sw = uint64_t(1) << swl;
  uint64_t const ch_mult = sw * uint64_t(CM);
  uint64_t const tok_group = sw * uint64_t(CN);
  uint64_t const tok_per_group = uint64_t(TN) * tok_group;
  uint64_t const ch_tiles = div_up(uint64_t(channels), uint64_t(TM));
  uint64_t const pch = round_up_mult(ch_tiles, ch_mult);
  uint64_t const tt = uint64_t(total_tokens);
  uint64_t const ne = tt < uint64_t(num_experts) ? tt : uint64_t(num_experts);
  uint64_t const extra = tt - ne;
  return pch * (tok_group * (ne + extra / tok_per_group));
}

struct WorkspaceParts {
  uint64_t* work_tiles = nullptr;
  cute::TmaDescriptor* desc_A = nullptr;
  cute::TmaDescriptor* desc_B = nullptr;
  size_t required = 0;
  dim3 grid = dim3(1, 1, 1);
};

template <int TM, int TN, int CM, int CN>
WorkspaceParts partition_ws(uint8_t* base, size_t cap, int num_experts, int64_t total_tokens,
                            int64_t channels, int sm_count) {
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using Scheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90GroupPrecomputed<
      ProblemShape, 8, false>;
  using SP = typename Scheduler::Params;
  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count;
  cutlass::gemm::GemmCoord cs(CM, CN, 1);
  dim3 const pb = SP::get_tiled_cta_shape_mnl(cs, static_cast<uint32_t>(sm_count), 1);
  dim3 const grid = SP::get_grid_shape(pb, cs, hw, kMaxSwizzle, SP::RasterOrderOptions::AlongM, true);
  uint64_t const mwt = max_work_tiles<TM, TN, CM, CN>(num_experts, total_tokens, channels);
  uint64_t const sentinels = uint64_t(grid.x) * grid.y * grid.z;
  TORCH_CHECK(grid.z == 1, "2D grid expected");
  size_t const wt_bytes = align_bytes(size_t(mwt + sentinels) * sizeof(uint64_t), 128);
  size_t const a_bytes = align_bytes(sizeof(cute::TmaDescriptor), 128);
  size_t const b_bytes = align_bytes(size_t(num_experts) * sizeof(cute::TmaDescriptor), 128);
  WorkspaceParts w;
  w.required = wt_bytes + a_bytes + b_bytes;
  TORCH_CHECK(w.required <= cap, "precomputed scheduler workspace too small: ", w.required, " > ", cap);
  w.work_tiles = reinterpret_cast<uint64_t*>(base);
  w.desc_A = reinterpret_cast<cute::TmaDescriptor*>(base + wt_bytes);
  w.desc_B = reinterpret_cast<cute::TmaDescriptor*>(base + wt_bytes + a_bytes);
  w.grid = grid;
  return w;
}

template <int CM, int CN>
__device__ __forceinline__ uint64_t make_work_tile(uint64_t global_linear_idx, uint64_t local_linear_idx,
                                                   int group_idx, uint64_t problem_blocks_m,
                                                   int swizzle_log, int gx, int gy) {
  uint64_t const total = uint64_t(gx) * uint64_t(gy);
  uint64_t const worker_id = total == 0 ? 0 : global_linear_idx % total;
  uint64_t const cminor_off = worker_id % uint64_t(gy);
  uint64_t const blk = local_linear_idx / uint64_t(CN);
  uint64_t const cluster_id = blk / uint64_t(CM);
  uint64_t const cmajor_off = blk % uint64_t(CM);
  uint64_t const sw = uint64_t(1) << swizzle_log;
  uint64_t const offset = cluster_id & (sw - 1);
  uint64_t const extra = cluster_id >> swizzle_log;
  uint64_t const gm = problem_blocks_m / uint64_t(CM);
  uint64_t const minor_div = extra / gm;
  uint64_t const cmaj = extra % gm;
  uint64_t const cmin = minor_div * sw + offset;
  uint64_t const minor = cmin * uint64_t(CN) + cminor_off;
  uint64_t const major = cmaj * uint64_t(CM) + cmajor_off;
  return PrecomputedWorkTileCodec::pack(major, minor, uint64_t(group_idx));
}

template <int TM, int TN, int CM, int CN, class Problem>
__device__ __forceinline__ void group_info(Problem const& p, int swl, uint64_t& pbm, uint64_t& tiles) {
  uint64_t const am = (uint64_t(cute::get<0>(p)) + TM - 1) / TM;
  uint64_t const an = (uint64_t(cute::get<1>(p)) + TN - 1) / TN;
  uint64_t const sw = uint64_t(1) << swl;
  pbm = round_up_mult(am, sw * CM);
  uint64_t const pbn = round_up_mult(an, sw * CN);
  tiles = pbm * pbn;
}

static constexpr int kDescScratch = 2 * sizeof(cute::TmaDescriptor);

CUTE_DEVICE void publish_desc(cute::TmaDescriptor const* gmem_desc_ptr, cute::TmaDescriptor& smem_desc,
                              int publisher_warp) {
  if ((threadIdx.x >> 5) == publisher_warp) {
    __syncwarp();
    if (cute::elect_one_sync()) {
      cute::tma_desc_commit_group();
      cute::tma_desc_wait_group();
    }
    cute::tma_descriptor_cp_fence_release(gmem_desc_ptr, smem_desc);
    __syncwarp();
  }
}

template <class MainloopParams, class Problem>
__device__ __forceinline__ void build_descs(MainloopParams const& mp, Problem const& problem, int group,
                                            cute::TmaDescriptor* smem_desc, cute::TmaDescriptor* dA,
                                            cute::TmaDescriptor* dB) {
  if (group == 0) {
    cute::TmaDescriptor& sd = smem_desc[0];
    if (threadIdx.x == 0) {
      cute::array<uint32_t, 5> shp = {1, 1, 1, 1, 1};
      cute::array<uint64_t, 5> str = {0, 0, 0, 0, 0};
      using PtrA = std::remove_reference_t<decltype(mp.ptr_A[group])>;
      PtrA ptr_A = nullptr;
      uint32_t const M = static_cast<uint32_t>(cute::get<0>(problem));
      uint32_t const K = static_cast<uint32_t>(cute::get<2>(problem));
      auto dAg = mp.ptr_dA[group];
      auto sm = cute::get<0>(dAg);
      auto sk = cute::get<1>(dAg);
      int64_t const tm = static_cast<int64_t>(M) * static_cast<int64_t>(sm);
      int64_t const tk = static_cast<int64_t>(K) * static_cast<int64_t>(sk);
      int64_t const sl = tm > tk ? tm : tk;
      auto full = make_layout(make_shape(M, K, static_cast<uint32_t>(mp.num_groups)), cute::make_stride(sm, sk, sl));
      Tensor ta = make_tensor(ptr_A, full);
      sd = *mp.tma_load_a.get_tma_descriptor();
      cute::tma_descriptor_replace_addr_in_shared_mem(sd, mp.ptr_A[0]);
      cute::detail::fill_tma_gmem_shape_stride(mp.tma_load_a, ta, shp, str);
      using EA = std::remove_cv_t<std::remove_pointer_t<PtrA>>;
      for (uint64_t& s : str) s = (s * cutlass::sizeof_bits<EA>::value) / 8;
      cute::tma_descriptor_replace_dims_strides_in_shared_mem(sd, shp, str);
    }
    publish_desc(&dA[0], sd, 0);
  }
  if (cute::get<1>(problem) == 0) return;
  {
    cute::TmaDescriptor& sd = smem_desc[1];
    if (threadIdx.x == 32) {
      cute::array<uint32_t, 5> shp = {1, 1, 1, 1, 1};
      cute::array<uint64_t, 5> str = {0, 0, 0, 0, 0};
      using PtrB = std::remove_reference_t<decltype(mp.ptr_B[group])>;
      PtrB ptr_B = nullptr;
      uint32_t const N = static_cast<uint32_t>(cute::get<1>(problem));
      uint32_t const K = static_cast<uint32_t>(cute::get<2>(problem));
      auto dBg = mp.ptr_dB[group];
      auto full = make_layout(make_shape(N, K, uint32_t(1)), cute::make_stride(cute::get<0>(dBg), cute::get<1>(dBg), int64_t(0)));
      Tensor tb = make_tensor(ptr_B, full);
      sd = *mp.tma_load_b.get_tma_descriptor();
      cute::tma_descriptor_replace_addr_in_shared_mem(sd, mp.ptr_B[group]);
      cute::detail::fill_tma_gmem_shape_stride(mp.tma_load_b, tb, shp, str);
      using EB = std::remove_cv_t<std::remove_pointer_t<PtrB>>;
      for (uint64_t& s : str) s = (s * cutlass::sizeof_bits<EB>::value) / 8;
      cute::tma_descriptor_replace_dims_strides_in_shared_mem(sd, shp, str);
    }
    publish_desc(&dB[group], sd, 1);
  }
}

template <int TM, int TN, int CM, int CN, class Problem, class MainloopParams>
__global__ void build_map_kernel(Problem const* problems, int groups, int swl, int gx, int gy,
                                 uint64_t* work_tiles, MainloopParams mp, cute::TmaDescriptor* dA,
                                 cute::TmaDescriptor* dB) {
  int const tid = threadIdx.x;
  uint64_t const total_grid = uint64_t(gx) * uint64_t(gy);
  int const group = int(blockIdx.x);
  if (group >= groups) return;
  extern __shared__ __align__(64) unsigned char smem[];
  cute::TmaDescriptor* sdesc = reinterpret_cast<cute::TmaDescriptor*>(smem);
  unsigned long long* pref = reinterpret_cast<unsigned long long*>(smem + kDescScratch);
  unsigned long long* ginfo = pref + blockDim.x;
  if (tid == 0) {
    uint64_t pbm, tiles;
    group_info<TM, TN, CM, CN>(problems[group], swl, pbm, tiles);
    ginfo[0] = pbm;
    ginfo[1] = tiles;
  }
  build_descs(mp, problems[group], group, sdesc, dA, dB);
  uint64_t prefix = 0;
  for (int pg = tid; pg < group; pg += blockDim.x) {
    uint64_t pbm, tiles;
    group_info<TM, TN, CM, CN>(problems[pg], swl, pbm, tiles);
    prefix += tiles;
  }
  pref[tid] = prefix;
  __syncthreads();
  for (int o = blockDim.x >> 1; o > 0; o >>= 1) {
    if (tid < o) pref[tid] += pref[tid + o];
    __syncthreads();
  }
  uint64_t const gstart = pref[0];
  uint64_t const pbm = ginfo[0];
  uint64_t const gtiles = ginfo[1];
  for (uint64_t lt = uint64_t(tid); lt < gtiles; lt += uint64_t(blockDim.x)) {
    uint64_t const gt = gstart + lt;
    work_tiles[gt] = make_work_tile<CM, CN>(gt, lt, group, pbm, swl, gx, gy);
  }
  if (group == groups - 1) {
    uint64_t const s0 = gstart + gtiles;
    for (uint64_t i = uint64_t(tid); i < total_grid; i += uint64_t(blockDim.x)) {
      work_tiles[s0 + i] = PrecomputedWorkTileCodec::Invalid;
    }
  }
}

// ------------------------------------------------------------------ GEMM launcher
struct GemmIO {
  // device arrays (one entry per local expert)
  void* problem_shapes;  // Shape<int,int,int>[E]
  void* ptr_w;           // const fp4*[E]
  void* stride_w;        // Stride<int64,_1,_0>[E]
  void* ptr_x;           // const bf16*[E]
  void* stride_x;
  void* ptr_s;           // const e4m3*[E]
  void* ptr_d;           // bf16*[E]
  void* stride_d;        // Stride<_1,int64,_0>[E]
  float const* alpha;    // [E]
  uint8_t* sched_ws;
  size_t sched_ws_size;
  uint8_t* gemm_ws;
  size_t gemm_ws_size;
  int64_t total_tokens;  // host upper bound
  int64_t channels;      // gemm "M" (weight rows)
  int groups;            // experts x split-K factor
};

template <class G>
void run_gemm(GemmIO const& io, cudaStream_t stream, int sm_count) {
  using Gemm = typename G::Gemm;
  using GemmKernel = typename G::GemmKernel;
  using Mainloop = typename G::Mainloop;
  using StrideD = typename GemmKernel::InternalStrideD;
  using StrideC = typename GemmKernel::InternalStrideC;
  using ElementD = cutlass::bfloat16_t;
  constexpr int TM = cute::size<0>(typename G::TileShape{});
  constexpr int TN = cute::size<1>(typename G::TileShape{});
  constexpr int CM = cute::size<0>(typename G::ClusterShape{});
  constexpr int CN = 1;

  typename Gemm::Arguments args;
  decltype(args.epilogue.thread) fusion_args;
  fusion_args.alpha = 0.f;
  fusion_args.beta = 0.f;
  fusion_args.alpha_ptr = io.alpha;
  fusion_args.beta_ptr = nullptr;
  fusion_args.alpha_ptr_array = nullptr;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dAlpha = {cute::_0{}, cute::_0{}, 1};
  fusion_args.dBeta = {cute::_0{}, cute::_0{}, 0};

  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count;

  using PS = typename G::ProblemShape;
  args = typename Gemm::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {io.groups, reinterpret_cast<typename PS::UnderlyingProblemShape*>(io.problem_shapes), nullptr},
      {reinterpret_cast<cutlass::float_e2m1_t const**>(io.ptr_w),
       reinterpret_cast<typename Mainloop::StrideA>(io.stride_w),
       reinterpret_cast<cutlass::bfloat16_t const**>(io.ptr_x),
       reinterpret_cast<typename Mainloop::StrideB>(io.stride_x),
       reinterpret_cast<cutlass::float_e4m3_t const**>(io.ptr_s), nullptr, 16},
      {fusion_args, nullptr, nullptr, reinterpret_cast<ElementD**>(io.ptr_d),
       reinterpret_cast<StrideD*>(io.stride_d)},
      hw};
  args.scheduler.max_swizzle_size = kMaxSwizzle;
  args.scheduler.raster_order =
      cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90Params::RasterOrderOptions::AlongM;

  auto ws = partition_ws<TM, TN, CM, CN>(io.sched_ws, io.sched_ws_size, io.groups, io.total_tokens,
                                         io.channels, sm_count);
  args.scheduler.precomputed_work_tiles = ws.work_tiles;
  args.mainloop.ptr_A_prebuilt_tma_desc = ws.desc_A;
  args.mainloop.ptr_B_prebuilt_tma_descs = ws.desc_B;

  Gemm gemm;
  size_t need = gemm.get_workspace_size(args);
  TORCH_CHECK(need <= io.gemm_ws_size, "gemm workspace too small ", need);
  auto st = gemm.can_implement(args);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm cannot implement: ",
              cutlass::cutlassGetStatusString(st));
  st = gemm.initialize(args, io.gemm_ws, stream);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm init failed: ",
              cutlass::cutlassGetStatusString(st));

  // work-tile map (device problem shapes) + prebuilt TMA descriptors
  uint64_t const mwt = max_work_tiles<TM, TN, CM, CN>(io.groups, io.total_tokens, io.channels);
  int const swl = log_swizzle_size(mwt, 1, kMaxSwizzle);
  size_t const smem = kDescScratch + size_t(kSchedThreads + 2) * sizeof(unsigned long long);
  build_map_kernel<TM, TN, CM, CN, typename PS::UnderlyingProblemShape,
                   typename Mainloop::Params>
      <<<io.groups, kSchedThreads, smem, stream>>>(
          reinterpret_cast<typename PS::UnderlyingProblemShape const*>(io.problem_shapes), io.groups, swl,
          ws.grid.x, ws.grid.y, ws.work_tiles, gemm.params().mainloop, ws.desc_A, ws.desc_B);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  st = gemm.run(stream);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm run failed: ",
              cutlass::cutlassGetStatusString(st));
}

template <class G>
size_t sched_ws_bytes(int64_t total_tokens, int64_t channels, int sm_count, int groups) {
  constexpr int TM = cute::size<0>(typename G::TileShape{});
  constexpr int TN = cute::size<1>(typename G::TileShape{});
  constexpr int CM = cute::size<0>(typename G::ClusterShape{});
  using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
  using Scheduler = cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90GroupPrecomputed<ProblemShape, 8, false>;
  using SP = typename Scheduler::Params;
  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count;
  cutlass::gemm::GemmCoord cs(CM, 1, 1);
  dim3 const pb = SP::get_tiled_cta_shape_mnl(cs, static_cast<uint32_t>(sm_count), 1);
  dim3 const grid = SP::get_grid_shape(pb, cs, hw, kMaxSwizzle, SP::RasterOrderOptions::AlongM, true);
  uint64_t const mwt = max_work_tiles<TM, TN, CM, 1>(groups, total_tokens, channels);
  uint64_t const sentinels = uint64_t(grid.x) * grid.y * grid.z;
  return align_bytes(size_t(mwt + sentinels) * 8, 128) + align_bytes(sizeof(cute::TmaDescriptor), 128) +
         align_bytes(size_t(groups) * sizeof(cute::TmaDescriptor), 128);
}

// ------------------------------------------------------------------ glue kernels
// meta layout (int32): [0..E) counts, [E..2E] offsets (E+1), [3E] total routes
// route kernel: one CTA, blockDim 1024.  pos[t*8+j] = expert-contiguous row or -1.
__global__ void route_kernel(int const* __restrict__ ids, int M, int local_start, int* __restrict__ pos,
                             int* __restrict__ rowtok, int* __restrict__ meta,
                             // per-GEMM device arrays
                             int* ps1, int* ps2, int64_t* px1, int64_t* pd1, int64_t* px2, int64_t* pd2,
                             int64_t x1_base, int64_t h1_base, int64_t a2_base, int64_t y_base, int H,
                             int I, int SK1, int SK2, int RB) {
  __shared__ int cnt[kE];
  __shared__ int off[kE + 1];
  __shared__ int cur[kE];
  int const tid = threadIdx.x;
  if (tid < kE) {
    cnt[tid] = 0;
    cur[tid] = 0;
  }
  __syncthreads();
  int const R = M * 8;
  for (int r = tid; r < R; r += blockDim.x) {
    int e = ids[r] - local_start;
    if (e >= 0 && e < kE) atomicAdd(&cnt[e], 1);
  }
  __syncthreads();
  if (tid == 0) {
    int s = 0;
    for (int e = 0; e < kE; ++e) {
      off[e] = s;
      s += cnt[e];
    }
    off[kE] = s;
  }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    int e = ids[r] - local_start;
    int p = -1;
    if (e >= 0 && e < kE) {
      p = off[e] + atomicAdd(&cur[e], 1);
      rowtok[p] = r >> 3;
    }
    pos[r] = p;
  }
  if (tid < kE) {
    int e = tid;
    meta[e] = cnt[e];
    meta[kE + e] = off[e];
  }
  // group g = e*SK + h : K-slice h of expert e (split-K as extra groups; partials summed later)
  for (int g = tid; g < kE * SK1; g += blockDim.x) {
    int e = g / SK1, h = g % SK1;
    int c = cnt[e], o = off[e];
    int K1 = H / SK1;
    ps1[3 * g + 0] = 2 * I;
    ps1[3 * g + 1] = c;
    ps1[3 * g + 2] = K1;
    px1[g] = x1_base + (int64_t(o) * H + int64_t(h) * K1) * 2;
    pd1[g] = h1_base + (int64_t(h) * RB * 2 * I + int64_t(o) * 2 * I) * 2;
  }
  for (int g = tid; g < kE * SK2; g += blockDim.x) {
    int e = g / SK2, h = g % SK2;
    int c = cnt[e], o = off[e];
    int K2 = I / SK2;
    ps2[3 * g + 0] = H;
    ps2[3 * g + 1] = c;
    ps2[3 * g + 2] = K2;
    px2[g] = a2_base + (int64_t(o) * I + int64_t(h) * K2) * 2;
    pd2[g] = y_base + (int64_t(h) * RB * H + int64_t(o) * H) * 2;
  }
  if (tid == 0) {
    meta[2 * kE] = off[kE];
    meta[3 * kE] = off[kE];
  }
}

// gather x rows into expert-contiguous X1 (bf16); grid = max rows, 256 threads (H=4096 -> 16 B/thr)
__global__ void gather_kernel(__nv_bfloat16 const* __restrict__ x, int const* __restrict__ rowtok,
                              int const* __restrict__ meta, __nv_bfloat16* __restrict__ X1, int H) {
  int const row = blockIdx.x;
  if (row >= meta[3 * kE]) return;
  int const t = rowtok[row];
  uint4 const* src = reinterpret_cast<uint4 const*>(x + int64_t(t) * H);
  uint4* dst = reinterpret_cast<uint4*>(X1 + int64_t(row) * H);
  for (int i = threadIdx.x; i < H / 8; i += blockDim.x) dst[i] = src[i];
}

// inter[r, i] = silu(h[r, i]) * h[r, I + i]   (h already scaled by gs13 via alpha)
__global__ void act_kernel(__nv_bfloat16 const* __restrict__ h, int const* __restrict__ meta,
                           __nv_bfloat16* __restrict__ inter, int I, int SK1, int R) {
  int const row = blockIdx.x;
  if (row >= meta[3 * kE]) return;
  __nv_bfloat162 const* g = reinterpret_cast<__nv_bfloat162 const*>(h + int64_t(row) * 2 * I);
  __nv_bfloat162 const* u = reinterpret_cast<__nv_bfloat162 const*>(h + int64_t(row) * 2 * I + I);
  __nv_bfloat162* o = reinterpret_cast<__nv_bfloat162*>(inter + int64_t(row) * I);
  int64_t const hs = int64_t(R) * I;  // split stride in bf16x2 units (R*2I bf16)
  for (int i = threadIdx.x; i < I / 2; i += blockDim.x) {
    float2 gg = __bfloat1622float2(g[i]);
    float2 uu = __bfloat1622float2(u[i]);
    for (int k = 1; k < SK1; ++k) {
      float2 g2 = __bfloat1622float2(g[i + k * hs]);
      float2 u2 = __bfloat1622float2(u[i + k * hs]);
      gg.x += g2.x; gg.y += g2.y; uu.x += u2.x; uu.y += u2.y;
    }
    float a = gg.x / (1.f + __expf(-gg.x)) * uu.x;
    float b = gg.y / (1.f + __expf(-gg.y)) * uu.y;
    o[i] = __floats2bfloat162_rn(a, b);
  }
}

// out[t] = sum_j tw[t,j] * rmsnorm(y[pos] * (1 + w));  one CTA per token, 512 threads (8 el/thr)
__global__ void finalize_kernel(__nv_bfloat16 const* __restrict__ Y, int const* __restrict__ pos,
                                float const* __restrict__ tw, float const* __restrict__ w1p,
                                __nv_bfloat16* __restrict__ out, int H, float eps, int SK2, int R) {
  int const t = blockIdx.x;
  int const tid = threadIdx.x;
  __shared__ float red[32];
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
  float wv[8];
  {
    float4 const* wp = reinterpret_cast<float4 const*>(w1p + tid * 8);
    float4 a = wp[0], b = wp[1];
    wv[0] = a.x; wv[1] = a.y; wv[2] = a.z; wv[3] = a.w;
    wv[4] = b.x; wv[5] = b.y; wv[6] = b.z; wv[7] = b.w;
  }
  for (int j = 0; j < 8; ++j) {
    int p = pos[t * 8 + j];
    if (p < 0) continue;  // uniform across the CTA
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = 0.f;
    for (int k = 0; k < SK2; ++k) {
      uint4 raw = reinterpret_cast<uint4 const*>(Y + int64_t(k) * R * H + int64_t(p) * H)[tid];
      __nv_bfloat162 const* bp = reinterpret_cast<__nv_bfloat162 const*>(&raw);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float2 f = __bfloat1622float2(bp[i]);
        v[2 * i] += f.x;
        v[2 * i + 1] += f.y;
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] *= wv[i];
      ss += v[i] * v[i];
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    float tot = 0.f;
    if (tid < 32) {
      tot = (tid < (int)(blockDim.x >> 5)) ? red[tid] : 0.f;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
      if (tid == 0) red[0] = tot;
    }
    __syncthreads();
    float scale = rsqrtf(red[0] / float(H) + eps) * tw[t * 8 + j];
    __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] += v[i] * scale;
  }
  __nv_bfloat162 o4[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) o4[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  reinterpret_cast<uint4*>(out + int64_t(t) * H)[tid] = *reinterpret_cast<uint4*>(o4);
}


// ------------------------------------------------------------------ v16g glue (grid-stride, no dead CTAs)
// gather2 / act2: one warp per row (H = I = 4096), rows = meta[3*kE] read on device, fixed grid.
__global__ void __launch_bounds__(256) gather2_kernel(__nv_bfloat16 const* __restrict__ x,
                                                       int const* __restrict__ rowtok,
                                                       int const* __restrict__ meta,
                                                       __nv_bfloat16* __restrict__ X1) {
  int const rows = meta[3 * kE];
  int const lane = threadIdx.x & 31;
  int const nw = (gridDim.x * blockDim.x) >> 5;
  for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < rows; row += nw) {
    int const t = rowtok[row];
    uint4 const* src = reinterpret_cast<uint4 const*>(x + int64_t(t) * 4096);
    uint4* dst = reinterpret_cast<uint4*>(X1 + int64_t(row) * 4096);
    uint4 v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = src[lane + 32 * i];
#pragma unroll
    for (int i = 0; i < 16; ++i) dst[lane + 32 * i] = v[i];
  }
}

// gather2 + the pre-expert RMS norm of each gathered token row (fp32 math as _pre_expert_rms_kernel:
// y = bf16((x * rsqrt(mean(x^2) + eps)) * w)); one warp per row, w (4096 fp32) staged in shared memory
__global__ void __launch_bounds__(256) gather2n_kernel(__nv_bfloat16 const* __restrict__ x,
                                                        int const* __restrict__ rowtok,
                                                        int const* __restrict__ meta,
                                                        __nv_bfloat16* __restrict__ X1,
                                                        float const* __restrict__ w, float eps) {
  __shared__ float4 ws[1024];
  int const rows = meta[3 * kE];
  if (int(blockIdx.x) * int(blockDim.x >> 5) >= rows) return;   // no grid-stride row for this CTA
  for (int i = threadIdx.x; i < 1024; i += blockDim.x) ws[i] = reinterpret_cast<float4 const*>(w)[i];
  __syncthreads();
  int const lane = threadIdx.x & 31;
  int const nw = (gridDim.x * blockDim.x) >> 5;
  for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < rows; row += nw) {
    int const t = rowtok[row];
    uint4 const* src = reinterpret_cast<uint4 const*>(x + int64_t(t) * 4096);
    uint4* dst = reinterpret_cast<uint4*>(X1 + int64_t(row) * 4096);
    uint4 v[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) v[i] = src[lane + 32 * i];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      unsigned const* u = reinterpret_cast<unsigned const*>(&v[i]);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float2 const f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&u[q]));
        ss = fmaf(f.x, f.x, ss);
        ss = fmaf(f.y, f.y, ss);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    float const rstd = rsqrtf(fmaf(ss, 1.0f / 4096.0f, eps));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      int const c = lane + 32 * i;
      float4 const w0 = ws[2 * c], w1 = ws[2 * c + 1];
      float const wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
      unsigned* u = reinterpret_cast<unsigned*>(&v[i]);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float2 const f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&u[q]));
        __nv_bfloat162 const r = __floats2bfloat162_rn((f.x * rstd) * wv[2 * q], (f.y * rstd) * wv[2 * q + 1]);
        u[q] = *reinterpret_cast<unsigned const*>(&r);
      }
      dst[c] = v[i];
    }
  }
}

__device__ __forceinline__ unsigned silu_mul_bf2(unsigned g, unsigned u) {
  float2 gg = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&g));
  float2 uu = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162*>(&u));
  float a = gg.x / (1.f + __expf(-gg.x)) * uu.x;
  float b = gg.y / (1.f + __expf(-gg.y)) * uu.y;
  __nv_bfloat162 r = __floats2bfloat162_rn(a, b);
  return *reinterpret_cast<unsigned*>(&r);
}

__global__ void __launch_bounds__(256) act2_kernel(__nv_bfloat16 const* __restrict__ h,
                                                    int const* __restrict__ meta,
                                                    __nv_bfloat16* __restrict__ inter) {
  int const rows = meta[3 * kE];
  int const lane = threadIdx.x & 31;
  int const nw = (gridDim.x * blockDim.x) >> 5;
  for (int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5; row < rows; row += nw) {
    uint4 const* g = reinterpret_cast<uint4 const*>(h + int64_t(row) * 8192);
    uint4 const* u = g + 512;
    uint4* o = reinterpret_cast<uint4*>(inter + int64_t(row) * 4096);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      uint4 gv[8], uv[8];
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        gv[i] = g[lane + 32 * (8 * c + i)];
        uv[i] = u[lane + 32 * (8 * c + i)];
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        uint4 r;
        r.x = silu_mul_bf2(gv[i].x, uv[i].x);
        r.y = silu_mul_bf2(gv[i].y, uv[i].y);
        r.z = silu_mul_bf2(gv[i].z, uv[i].z);
        r.w = silu_mul_bf2(gv[i].w, uv[i].w);
        o[lane + 32 * (8 * c + i)] = r;
      }
    }
  }
}


// act3: persistent grid-stride SiLU(gate) * up over 16-byte chunks, sized by the device-side row count
__global__ void __launch_bounds__(256) act3_kernel(__nv_bfloat16 const* __restrict__ h, int const* __restrict__ meta,
                                                   __nv_bfloat16* __restrict__ inter) {
  int64_t const total = int64_t(meta[3 * kE]) * 512;      // rows x 512 output uint4 (4096 bf16)
  int64_t const stride = int64_t(gridDim.x) * blockDim.x;
  uint4 const* H = reinterpret_cast<uint4 const*>(h);       // row: 512 gate uint4 then 512 up uint4
  uint4* O = reinterpret_cast<uint4*>(inter);
  for (int64_t base = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; base < total; base += 4 * stride) {
    uint4 gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int64_t const c = base + j * stride;
      if (c < total) {
        int64_t const row = c >> 9, col = c & 511;
        gv[j] = H[row * 1024 + col];
        uv[j] = H[row * 1024 + 512 + col];
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int64_t const c = base + j * stride;
      if (c < total) {
        uint4 r;
        r.x = silu_mul_bf2(gv[j].x, uv[j].x);
        r.y = silu_mul_bf2(gv[j].y, uv[j].y);
        r.z = silu_mul_bf2(gv[j].z, uv[j].z);
        r.w = silu_mul_bf2(gv[j].w, uv[j].w);
        O[c] = r;
      }
    }
  }
}

// gather2n4: gather2n with 4 warps per row (each lane 4 uint4 of the 4096-wide row; sum of squares over the 4
// warps through shared memory), weights read through L1 instead of a per-CTA smem stage
__global__ void __launch_bounds__(256) gather2n4_kernel(__nv_bfloat16 const* __restrict__ x,
                                                         int const* __restrict__ rowtok,
                                                         int const* __restrict__ meta,
                                                         __nv_bfloat16* __restrict__ X1,
                                                         float const* __restrict__ w, float eps) {
  __shared__ float red[2][8];
  int const rows = meta[3 * kE];
  int const lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
  int const slot = wid >> 2, part = wid & 3;          // 2 rows per CTA iteration, 4 warps per row
  int const rstride = gridDim.x * 2;
  int par = 0;
  for (int r0 = blockIdx.x * 2; r0 < rows; r0 += rstride) {
    int const row = r0 + slot;
    bool const live = row < rows;
    uint4 v[4];
    float ss = 0.f;
    if (live) {
      int const t = rowtok[row];
      uint4 const* src = reinterpret_cast<uint4 const*>(x + int64_t(t) * 4096);
#pragma unroll
      for (int i = 0; i < 4; ++i) v[i] = src[part * 128 + lane + 32 * i];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        unsigned const* u = reinterpret_cast<unsigned const*>(&v[i]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float2 const f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&u[q]));
          ss = fmaf(f.x, f.x, ss);
          ss = fmaf(f.y, f.y, ss);
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[par][wid] = ss;
    __syncthreads();
    ss = red[par][4 * slot] + red[par][4 * slot + 1] + red[par][4 * slot + 2] + red[par][4 * slot + 3];
    par ^= 1;
    if (live) {
      float const rstd = rsqrtf(fmaf(ss, 1.0f / 4096.0f, eps));
      uint4* dst = reinterpret_cast<uint4*>(X1 + int64_t(row) * 4096);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int const c = part * 128 + lane + 32 * i;
        float4 const w0 = __ldg(reinterpret_cast<float4 const*>(w) + 2 * c);
        float4 const w1 = __ldg(reinterpret_cast<float4 const*>(w) + 2 * c + 1);
        float const wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        unsigned* u = reinterpret_cast<unsigned*>(&v[i]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          float2 const f = __bfloat1622float2(*reinterpret_cast<__nv_bfloat162 const*>(&u[q]));
          __nv_bfloat162 const r = __floats2bfloat162_rn((f.x * rstd) * wv[2 * q], (f.y * rstd) * wv[2 * q + 1]);
          u[q] = *reinterpret_cast<unsigned const*>(&r);
        }
        dst[c] = v[i];
      }
    }
  }
}

// finalize6: one 128-thread CTA per token; thread i owns chunks c = i + 128 k (k < 4, 8 bf16 each). Each local route
// (pos >= 0, CTA-uniform) loads its row slice once, reduces sum((y * w)^2) over the block (double-buffered partials,
// one barrier per route) and accumulates (y * w) * rsqrt(ss / 4096 + eps) * tw in route order. Tokens without a
// local route store zeros.
__global__ void __launch_bounds__(128) finalize6_kernel(__nv_bfloat16 const* __restrict__ Y,
                                                         int const* __restrict__ pos,
                                                         float const* __restrict__ tw,
                                                         float const* __restrict__ w1p,
                                                         __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float red[2][4];
  int const t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  int par = 0;
#pragma unroll 1
  for (int j = 0; j < 8; ++j) {
    int const p = pos[t * 8 + j];
    if (p < 0) continue;  // uniform across the CTA
    uint4 const* row = reinterpret_cast<uint4 const*>(Y + int64_t(p) * 4096);
    uint4 r[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) r[k] = row[tid + 128 * k];
    float v[32];
    float s = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float4 const wa = reinterpret_cast<float4 const*>(w1p)[2 * (tid + 128 * k)];
      float4 const wb = reinterpret_cast<float4 const*>(w1p)[2 * (tid + 128 * k) + 1];
      float const w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
      __nv_bfloat162 const* bp = reinterpret_cast<__nv_bfloat162 const*>(&r[k]);
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        float2 const f = __bfloat1622float2(bp[q]);
        float const a = f.x * w8[2 * q];
        float const b = f.y * w8[2 * q + 1];
        v[8 * k + 2 * q] = a;
        v[8 * k + 2 * q + 1] = b;
        s += a * a;
        s += b * b;
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) red[par][wid] = s;
    __syncthreads();
    s = red[par][0] + red[par][1] + red[par][2] + red[par][3];
    par ^= 1;
    float const sc = rsqrtf(s / 4096.f + eps) * tw[t * 8 + j];
#pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] += v[i] * sc;
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    __nv_bfloat162 o4[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) o4[q] = __floats2bfloat162_rn(acc[8 * k + 2 * q], acc[8 * k + 2 * q + 1]);
    reinterpret_cast<uint4*>(out + int64_t(t) * 4096)[tid + 128 * k] = *reinterpret_cast<uint4*>(o4);
  }
}

// finalize4: one CTA (256 threads) per token. Phase 1: warp j streams route j's row (16 x 16 B per lane in
// flight) and reduces its sum of squares inside the warp - no block barrier per route. Phase 2: each thread
// accumulates its 16 output elements over the 8 routes in the original order, re-reading the rows from L2.
// Only the sum-of-squares association differs from finalize_kernel (fp32 rounding-level differences).
__global__ void __launch_bounds__(256) finalize4_kernel(__nv_bfloat16 const* __restrict__ Y,
                                                         int const* __restrict__ pos,
                                                         float const* __restrict__ tw,
                                                         float const* __restrict__ w1p,
                                                         __nv_bfloat16* __restrict__ out, float eps) {
  __shared__ float scl[8];
  int const t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
  {
    int const p = pos[t * 8 + wid];
    float s = 0.f;
    if (p >= 0) {
      uint4 const* row = reinterpret_cast<uint4 const*>(Y + int64_t(p) * 4096);
      float4 const* wp4 = reinterpret_cast<float4 const*>(w1p);
#pragma unroll 4
      for (int i = 0; i < 16; ++i) {
        int const c = lane + 32 * i;
        uint4 raw = row[c];
        float4 const wa = wp4[2 * c], wb = wp4[2 * c + 1];
        float const w8[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
        __nv_bfloat162 const* bp = reinterpret_cast<__nv_bfloat162 const*>(&raw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 f = __bfloat1622float2(bp[k]);
          float const a = f.x * w8[2 * k];
          float const b = f.y * w8[2 * k + 1];
          s += a * a;
          s += b * b;
        }
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) scl[wid] = (p >= 0) ? rsqrtf(s / 4096.f + eps) * tw[t * 8 + wid] : 0.f;
  }
  __syncthreads();
  float wv[16], acc[16];
  {
    float4 const* wp = reinterpret_cast<float4 const*>(w1p + tid * 16);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float4 const v = wp[q];
      wv[4 * q] = v.x; wv[4 * q + 1] = v.y; wv[4 * q + 2] = v.z; wv[4 * q + 3] = v.w;
    }
  }
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int const p = pos[t * 8 + j];
    if (p < 0) continue;  // uniform across the CTA
    float const sc = scl[j];
    uint4 const* row = reinterpret_cast<uint4 const*>(Y + int64_t(p) * 4096);
    uint4 const r2[2] = {row[2 * tid], row[2 * tid + 1]};
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      __nv_bfloat162 const* bp = reinterpret_cast<__nv_bfloat162 const*>(&r2[h]);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(bp[k]);
        acc[8 * h + 2 * k] += (f.x * wv[8 * h + 2 * k]) * sc;
        acc[8 * h + 2 * k + 1] += (f.y * wv[8 * h + 2 * k + 1]) * sc;
      }
    }
  }
  __nv_bfloat162 o8[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) o8[i] = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
  uint4* op = reinterpret_cast<uint4*>(out + int64_t(t) * 4096) + 2 * tid;
  op[0] = *reinterpret_cast<uint4*>(&o8[0]);
  op[1] = *reinterpret_cast<uint4*>(&o8[4]);
}

// ------------------------------------------------------------------ fused prologue (1 launch)
// Deterministic routing recomputed redundantly by every CTA (stable by route index, so all CTAs
// agree), then: CTA 0 writes pos/rowtok/meta + per-group problem shapes/pointers for both GEMMs;
// CTA g < kE builds GEMM1 group g's work tiles + prebuilt TMA descriptors; CTA kE+g the same for
// GEMM2; every CTA gathers its share of x rows.  Replaces route + gather + 2x build_map.
constexpr int kRMax = 2048;  // M <= 256
struct ProArgs {
  int const* ids;
  int M;
  int local_start;
  __nv_bfloat16 const* x;
  __nv_bfloat16* X1;
  int H, I;
  int* pos;
  int* rowtok;
  int* meta;
  int* ps1;
  int* ps2;
  int64_t* px1;
  int64_t* pd1;
  int64_t* px2;
  int64_t* pd2;
  int64_t x1_base, h1_base, a2_base, y_base;
  uint64_t* wt1;
  cute::TmaDescriptor* dA1;
  cute::TmaDescriptor* dB1;
  int swl1, gx1, gy1;
  uint64_t* wt2;
  cute::TmaDescriptor* dA2;
  cute::TmaDescriptor* dB2;
  int swl2, gx2, gy2;
};

template <class MainloopParams>
__device__ __forceinline__ void build_desc_A(MainloopParams const& mp, uint32_t M, uint32_t K,
                                             cute::TmaDescriptor& sd, cute::TmaDescriptor* dA) {
  if (threadIdx.x == 0) {
    cute::array<uint32_t, 5> shp = {1, 1, 1, 1, 1};
    cute::array<uint64_t, 5> str = {0, 0, 0, 0, 0};
    using PtrA = std::remove_reference_t<decltype(mp.ptr_A[0])>;
    PtrA ptr_A = nullptr;
    auto dAg = mp.ptr_dA[0];
    auto sm = cute::get<0>(dAg);
    auto sk = cute::get<1>(dAg);
    int64_t const tm = static_cast<int64_t>(M) * static_cast<int64_t>(sm);
    int64_t const tk = static_cast<int64_t>(K) * static_cast<int64_t>(sk);
    int64_t const sl = tm > tk ? tm : tk;
    auto full = make_layout(make_shape(M, K, static_cast<uint32_t>(mp.num_groups)), cute::make_stride(sm, sk, sl));
    Tensor ta = make_tensor(ptr_A, full);
    sd = *mp.tma_load_a.get_tma_descriptor();
    cute::tma_descriptor_replace_addr_in_shared_mem(sd, mp.ptr_A[0]);
    cute::detail::fill_tma_gmem_shape_stride(mp.tma_load_a, ta, shp, str);
    using EA = std::remove_cv_t<std::remove_pointer_t<PtrA>>;
    for (uint64_t& s : str) s = (s * cutlass::sizeof_bits<EA>::value) / 8;
    cute::tma_descriptor_replace_dims_strides_in_shared_mem(sd, shp, str);
  }
  publish_desc(&dA[0], sd, 0);
}

template <class MainloopParams>
__device__ __forceinline__ void build_desc_B(MainloopParams const& mp, void const* ptr, uint32_t N,
                                             uint32_t K, int64_t ld, cute::TmaDescriptor& sd,
                                             cute::TmaDescriptor* dst) {
  if (threadIdx.x == 32) {
    cute::array<uint32_t, 5> shp = {1, 1, 1, 1, 1};
    cute::array<uint64_t, 5> str = {0, 0, 0, 0, 0};
    using PtrB = std::remove_reference_t<decltype(mp.ptr_B[0])>;
    PtrB ptr_B = nullptr;
    auto full = make_layout(make_shape(N, K, uint32_t(1)), cute::make_stride(ld, cute::Int<1>{}, int64_t(0)));
    Tensor tb = make_tensor(ptr_B, full);
    sd = *mp.tma_load_b.get_tma_descriptor();
    cute::tma_descriptor_replace_addr_in_shared_mem(sd, ptr);
    cute::detail::fill_tma_gmem_shape_stride(mp.tma_load_b, tb, shp, str);
    using EB = std::remove_cv_t<std::remove_pointer_t<PtrB>>;
    for (uint64_t& s : str) s = (s * cutlass::sizeof_bits<EB>::value) / 8;
    cute::tma_descriptor_replace_dims_strides_in_shared_mem(sd, shp, str);
  }
  publish_desc(dst, sd, 1);
}

template <int TM, int TN, int CM>
__device__ __forceinline__ void map_group(int g, int const* cnt, int N_w, int swl, int gx, int gy,
                                          uint64_t* wt, int ngroups) {
  constexpr int CN = 1;
  auto tiles_of = [&](int gg, uint64_t& pbm) {
    uint64_t const am = (uint64_t(N_w) + TM - 1) / TM;
    uint64_t const an = (uint64_t(cnt[gg]) + TN - 1) / TN;
    uint64_t const sw = uint64_t(1) << swl;
    pbm = round_up_mult(am, sw * CM);
    uint64_t const pbn = round_up_mult(an, sw * CN);
    return pbm * pbn;
  };
  uint64_t pbm = 0;
  uint64_t start = 0;
  for (int gg = 0; gg < g; ++gg) {
    uint64_t t;
    start += tiles_of(gg, t);
  }
  uint64_t const gt = tiles_of(g, pbm);
  for (uint64_t lt = uint64_t(threadIdx.x); lt < gt; lt += uint64_t(blockDim.x)) {
    uint64_t const gtile = start + lt;
    wt[gtile] = make_work_tile<CM, CN>(gtile, lt, g, pbm, swl, gx, gy);
  }
  if (g == ngroups - 1) {
    uint64_t const total_grid = uint64_t(gx) * uint64_t(gy);
    for (uint64_t i = uint64_t(threadIdx.x); i < total_grid; i += uint64_t(blockDim.x)) {
      wt[start + gt + i] = PrecomputedWorkTileCodec::Invalid;
    }
  }
}

template <int TM1, int TN1, int CM1, int TM2, int TN2, int CM2, class MP1, class MP2>
__global__ void __launch_bounds__(512) pro_kernel(ProArgs a, MP1 mp1, MP2 mp2) {
  __shared__ int e_of[kRMax];
  __shared__ int pos_s[kRMax];
  __shared__ int inv[kRMax];
  __shared__ int chunk[kRMax / 32][kE];
  __shared__ int cnt[kE];
  __shared__ int off[kE + 1];
  __shared__ alignas(128) cute::TmaDescriptor sdesc[2];
  int const tid = threadIdx.x;
  int const lane = tid & 31, warp = tid >> 5;
  int const R = a.M * 8;
  int const nch = (R + 31) / 32;
  for (int r = tid; r < kRMax; r += blockDim.x) {
    int e = -1;
    if (r < R) {
      e = a.ids[r] - a.local_start;
      if (e < 0 || e >= kE) e = -1;
    }
    e_of[r] = e;
  }
  for (int i = tid; i < (kRMax / 32) * kE; i += blockDim.x) (&chunk[0][0])[i] = 0;
  __syncthreads();
  for (int c = warp; c < nch; c += (blockDim.x >> 5)) {
    int const r = c * 32 + lane;
    int const e = e_of[r];
    unsigned const peers = __match_any_sync(0xffffffffu, e);
    int const rk = __popc(peers & ((1u << lane) - 1u));
    if (e >= 0 && (__ffs(peers) - 1) == lane) chunk[c][e] = __popc(peers);
    pos_s[r] = rk;
  }
  __syncthreads();
  if (tid < kE) {
    int run = 0;
    for (int c = 0; c < nch; ++c) {
      int t = chunk[c][tid];
      chunk[c][tid] = run;
      run += t;
    }
    cnt[tid] = run;
  }
  __syncthreads();
  if (warp == 0) {
    int v = cnt[lane];
    int incl = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int y = __shfl_up_sync(0xffffffffu, incl, o);
      if (lane >= o) incl += y;
    }
    off[lane] = incl - v;
    if (lane == 31) off[kE] = incl;
  }
  __syncthreads();
  for (int r = tid; r < R; r += blockDim.x) {
    int const e = e_of[r];
    if (e >= 0) {
      int const p = off[e] + chunk[r >> 5][e] + pos_s[r];
      pos_s[r] = p;
      inv[p] = r;
    } else {
      pos_s[r] = -1;
    }
  }
  __syncthreads();
  int const total = off[kE];
  int const H = a.H, I = a.I;
  if (blockIdx.x == 0) {
    for (int r = tid; r < R; r += blockDim.x) a.pos[r] = pos_s[r];
    for (int p = tid; p < total; p += blockDim.x) a.rowtok[p] = inv[p] >> 3;
    if (tid < kE) {
      int e = tid, c = cnt[e], o = off[e];
      a.meta[e] = c;
      a.meta[kE + e] = o;
      a.ps1[3 * e + 0] = 2 * I;
      a.ps1[3 * e + 1] = c;
      a.ps1[3 * e + 2] = H;
      a.ps2[3 * e + 0] = H;
      a.ps2[3 * e + 1] = c;
      a.ps2[3 * e + 2] = I;
      a.px1[e] = a.x1_base + int64_t(o) * H * 2;
      a.pd1[e] = a.h1_base + int64_t(o) * 2 * I * 2;
      a.px2[e] = a.a2_base + int64_t(o) * I * 2;
      a.pd2[e] = a.y_base + int64_t(o) * H * 2;
    }
    if (tid == 0) {
      a.meta[2 * kE] = total;
      a.meta[3 * kE] = total;
    }
  }
  int const b = blockIdx.x;
  if (b < kE) {
    if (b == 0) build_desc_A(mp1, uint32_t(2 * I), uint32_t(H), sdesc[0], a.dA1);
    if (cnt[b] > 0)
      build_desc_B(mp1, reinterpret_cast<void const*>(a.x1_base + int64_t(off[b]) * H * 2), uint32_t(cnt[b]),
                   uint32_t(H), int64_t(H), sdesc[1], a.dB1 + b);
    map_group<TM1, TN1, CM1>(b, cnt, 2 * I, a.swl1, a.gx1, a.gy1, a.wt1, kE);
  } else if (b < 2 * kE) {
    int const g = b - kE;
    if (g == 0) build_desc_A(mp2, uint32_t(H), uint32_t(I), sdesc[0], a.dA2);
    if (cnt[g] > 0)
      build_desc_B(mp2, reinterpret_cast<void const*>(a.a2_base + int64_t(off[g]) * I * 2), uint32_t(cnt[g]),
                   uint32_t(I), int64_t(I), sdesc[1], a.dB2 + g);
    map_group<TM2, TN2, CM2>(g, cnt, H, a.swl2, a.gx2, a.gy2, a.wt2, kE);
  }
  // gather x rows (bf16, H elements) into expert-contiguous X1
  for (int p = b; p < total; p += gridDim.x) {
    int const t = inv[p] >> 3;
    uint2 const* src = reinterpret_cast<uint2 const*>(a.x + int64_t(t) * H);
    uint2* dst = reinterpret_cast<uint2*>(a.X1 + int64_t(p) * H);
    for (int i = tid; i < H / 4; i += blockDim.x) dst[i] = src[i];
  }
}

template <class G>
struct GemmSetup {
  typename G::Gemm gemm;
  WorkspaceParts ws;
  int swl;
};

template <class G>
void setup_gemm(GemmSetup<G>& S, GemmIO const& io, cudaStream_t stream, int sm_count) {
  using Gemm = typename G::Gemm;
  using GemmKernel = typename G::GemmKernel;
  using Mainloop = typename G::Mainloop;
  using StrideD = typename GemmKernel::InternalStrideD;
  using ElementD = cutlass::bfloat16_t;
  constexpr int TM = cute::size<0>(typename G::TileShape{});
  constexpr int TN = cute::size<1>(typename G::TileShape{});
  constexpr int CM = cute::size<0>(typename G::ClusterShape{});
  typename Gemm::Arguments args;
  decltype(args.epilogue.thread) fusion_args;
  fusion_args.alpha = 0.f;
  fusion_args.beta = 0.f;
  fusion_args.alpha_ptr = io.alpha;
  fusion_args.beta_ptr = nullptr;
  fusion_args.alpha_ptr_array = nullptr;
  fusion_args.beta_ptr_array = nullptr;
  fusion_args.dAlpha = {cute::_0{}, cute::_0{}, 1};
  fusion_args.dBeta = {cute::_0{}, cute::_0{}, 0};
  cutlass::KernelHardwareInfo hw;
  hw.device_id = 0;
  hw.sm_count = sm_count;
  using PS = typename G::ProblemShape;
  args = typename Gemm::Arguments{
      cutlass::gemm::GemmUniversalMode::kGrouped,
      {io.groups, reinterpret_cast<typename PS::UnderlyingProblemShape*>(io.problem_shapes), nullptr},
      {reinterpret_cast<cutlass::float_e2m1_t const**>(io.ptr_w),
       reinterpret_cast<typename Mainloop::StrideA>(io.stride_w),
       reinterpret_cast<cutlass::bfloat16_t const**>(io.ptr_x),
       reinterpret_cast<typename Mainloop::StrideB>(io.stride_x),
       reinterpret_cast<cutlass::float_e4m3_t const**>(io.ptr_s), nullptr, 16},
      {fusion_args, nullptr, nullptr, reinterpret_cast<ElementD**>(io.ptr_d),
       reinterpret_cast<StrideD*>(io.stride_d)},
      hw};
  args.scheduler.max_swizzle_size = kMaxSwizzle;
  args.scheduler.raster_order =
      cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90Params::RasterOrderOptions::AlongM;
  S.ws = partition_ws<TM, TN, CM, 1>(io.sched_ws, io.sched_ws_size, io.groups, io.total_tokens,
                                      io.channels, sm_count);
  args.scheduler.precomputed_work_tiles = S.ws.work_tiles;
  args.mainloop.ptr_A_prebuilt_tma_desc = S.ws.desc_A;
  args.mainloop.ptr_B_prebuilt_tma_descs = S.ws.desc_B;
  size_t need = S.gemm.get_workspace_size(args);
  TORCH_CHECK(need <= io.gemm_ws_size, "gemm workspace too small ", need);
  auto st = S.gemm.can_implement(args);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm cannot implement");
  st = S.gemm.initialize(args, io.gemm_ws, stream);
  TORCH_CHECK(st == cutlass::Status::kSuccess, "nv4 gemm init failed");
  uint64_t const mwt = max_work_tiles<TM, TN, CM, 1>(io.groups, io.total_tokens, io.channels);
  S.swl = log_swizzle_size(mwt, 1, kMaxSwizzle);
}

// TRT-LLM interleave_fp4_weights_for_sm90_mixed_gemm_kernel (verbatim logic)
__global__ void interleave_fp4_kernel(uint8_t const* w, uint8_t* wi, int rows, int cols) {
  for (int block_id = blockIdx.x; block_id < rows / 2; block_id += gridDim.x) {
    for (int partition_id = threadIdx.y; partition_id < cols / 64; partition_id += blockDim.y) {
      int lane_id = threadIdx.x;
      int row_id = block_id / 8 * 16 + block_id % 8;
      int mma_id = lane_id / 4;
      int dst_row_id = row_id + (mma_id % 2) * 8;
      int interleaved_lane_id = lane_id / 8 * 16 + (lane_id % 4) * 4;
      int col_id = partition_id * 32 + mma_id * 8 + lane_id % 4;
      int dst_col_id = partition_id * 32 + interleaved_lane_id;
      int first = row_id * cols / 2 + col_id;
      int second = (row_id + 8) * cols / 2 + col_id;
      uint32_t raw = 0;
      uint8_t* r8 = reinterpret_cast<uint8_t*>(&raw);
      r8[0] = w[first];
      r8[1] = w[second];
      r8[2] = w[first + 4];
      r8[3] = w[second + 4];
      uint32_t o = 0;
      o |= (raw & 0x00000080u) << 24;
      o |= (raw & 0x00000070u) << 18;
      o |= (raw & 0x00000008u) << 12;
      o |= (raw & 0x00000007u) << 6;
      o |= (raw & 0x00008000u) << 13;
      o |= (raw & 0x00007000u) << 7;
      o |= (raw & 0x00000800u) << 1;
      o |= (raw & 0x00000700u) >> 5;
      o |= (raw & 0x00800000u) << 2;
      o |= (raw & 0x00700000u) >> 4;
      o |= (raw & 0x00080000u) >> 10;
      o |= (raw & 0x00070000u) >> 16;
      o |= (raw & 0x80000000u) >> 1;
      o |= (raw & 0x10000000u) << 1;
      o |= (raw & 0x60000000u) >> 3;
      o |= (raw & 0x08000000u) >> 13;
      o |= (raw & 0x01000000u) >> 11;
      o |= (raw & 0x06000000u) >> 15;
      int dst = dst_row_id * cols / 2 + dst_col_id;
      uint8_t* o8 = reinterpret_cast<uint8_t*>(&o);
      wi[dst] = o8[0];
      wi[dst + 1] = o8[1];
      wi[dst + 2] = o8[2];
      wi[dst + 3] = o8[3];
    }
  }
}

}  // namespace w10

// ------------------------------------------------------------------ bindings
// config ids: 16 -> 128x16x256, 32 -> 128x32x256, 216/232 -> same with a 2x1 cluster
// (activation multicast), 64 -> 128x64x256, 1128 -> 128x16x128, 1512 -> 128x16x512.
#ifndef W10_CFG_MASK
#define W10_CFG_MASK 3
#endif
using G16 = w10::Nv4Gemm<128, 16, 256, 1>;
using G32 = w10::Nv4Gemm<128, 32, 256, 1>;
using G16c2 = w10::Nv4Gemm<128, 16, 256, 2>;
using G32c2 = w10::Nv4Gemm<128, 32, 256, 2>;
using G64 = w10::Nv4Gemm<128, 64, 256, 1>;
using G16k128 = w10::Nv4Gemm<128, 16, 128, 1>;
using G16k512 = w10::Nv4Gemm<128, 16, 512, 1>;
// w10x (prefill turn1/turn4 exploration): wider token tiles at TileK=128 (smem: B tile = TN*TK*2 bytes)
using G64k128 = w10::Nv4Gemm<128, 64, 128, 1>;
using G96k128 = w10::Nv4Gemm<128, 96, 128, 1>;
using G128k128 = w10::Nv4Gemm<128, 128, 128, 1>;
// w10x: the same wide tiles on a 2x1 cluster (the two CTAs own adjacent 128-row weight blocks of one token tile; the
// activation tile is TMA-multicast to both -> half the L2->SM activation traffic, the prefill tiles' dominant bytes)
using G64c2k128 = w10::Nv4Gemm<128, 64, 128, 2>;
using G96c2k128 = w10::Nv4Gemm<128, 96, 128, 2>;
using G128c2k128 = w10::Nv4Gemm<128, 128, 128, 2>;
// w10x: 256-token tiles (first-turn class experts with thousands of tokens: weights decoded once per 256 tokens, like
// v12's XN256 wg kernel); stage = 8KB W + 64KB X + 0.5KB scales -> ~3 stages
using G256k128 = w10::Nv4Gemm<128, 256, 128, 1>;
using G256c2k128 = w10::Nv4Gemm<128, 256, 128, 2>;

template <class F>
bool with_cfg(int64_t cfg, F&& f) {
  if constexpr ((W10_CFG_MASK & 1) != 0) { if (cfg == 16) { f.template operator()<G16>(); return true; } }
  if constexpr ((W10_CFG_MASK & 2) != 0) { if (cfg == 32) { f.template operator()<G32>(); return true; } }
  if constexpr ((W10_CFG_MASK & 4) != 0) { if (cfg == 216) { f.template operator()<G16c2>(); return true; } }
  if constexpr ((W10_CFG_MASK & 8) != 0) { if (cfg == 232) { f.template operator()<G32c2>(); return true; } }
  if constexpr ((W10_CFG_MASK & 16) != 0) { if (cfg == 64) { f.template operator()<G64>(); return true; } }
  if constexpr ((W10_CFG_MASK & 32) != 0) { if (cfg == 1128) { f.template operator()<G16k128>(); return true; } }
  if constexpr ((W10_CFG_MASK & 64) != 0) { if (cfg == 1512) { f.template operator()<G16k512>(); return true; } }
  if constexpr ((W10_CFG_MASK & 128) != 0) { if (cfg == 6464) { f.template operator()<G64k128>(); return true; } }
  if constexpr ((W10_CFG_MASK & 256) != 0) { if (cfg == 96) { f.template operator()<G96k128>(); return true; } }
  if constexpr ((W10_CFG_MASK & 512) != 0) { if (cfg == 128) { f.template operator()<G128k128>(); return true; } }
  if constexpr ((W10_CFG_MASK & 1024) != 0) { if (cfg == 2064) { f.template operator()<G64c2k128>(); return true; } }
  if constexpr ((W10_CFG_MASK & 2048) != 0) { if (cfg == 2096) { f.template operator()<G96c2k128>(); return true; } }
  if constexpr ((W10_CFG_MASK & 4096) != 0) { if (cfg == 2128) { f.template operator()<G128c2k128>(); return true; } }
  if constexpr ((W10_CFG_MASK & 8192) != 0) { if (cfg == 256) { f.template operator()<G256k128>(); return true; } }
  if constexpr ((W10_CFG_MASK & 16384) != 0) { if (cfg == 2256) { f.template operator()<G256c2k128>(); return true; } }
  TORCH_CHECK(false, "nv4: config not compiled: ", cfg);
  return false;
}

static int g_sm_count = 0;
static int sm_count() {
  if (g_sm_count == 0) {
    int dev;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&g_sm_count, cudaDevAttrMultiProcessorCount, dev);
  }
  return g_sm_count;
}

void interleave_fp4(torch::Tensor w, torch::Tensor wi) {
  TORCH_CHECK(w.dim() == 3 && w.dtype() == torch::kUInt8 && w.is_contiguous());
  int E = w.size(0), rows = w.size(1), cols = w.size(2) * 2;
  auto stream = at::cuda::getCurrentCUDAStream();
  for (int e = 0; e < E; ++e) {
    w10::interleave_fp4_kernel<<<1024, dim3(16, 32), 0, stream>>>(
        w.data_ptr<uint8_t>() + int64_t(e) * rows * cols / 2,
        wi.data_ptr<uint8_t>() + int64_t(e) * rows * cols / 2, rows, cols);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

int64_t sched_ws_size(int64_t cfg, int64_t total_tokens, int64_t channels, int64_t groups) {
  int64_t r = 0;
  with_cfg(cfg, [&]<class G>() { r = (int64_t)w10::sched_ws_bytes<G>(total_tokens, channels, sm_count(), (int)groups); });
  return r;
}

std::vector<int64_t> info(int64_t cfg) {
  std::vector<int64_t> r;
  with_cfg(cfg, [&]<class G>() {
    r = {G::kStages, (int64_t)sizeof(typename G::GemmKernel::SharedStorage), G::kStageBytes,
         (int64_t)sizeof(typename G::StrideD)};
  });
  return r;
}

void route(torch::Tensor ids, int64_t local_start, torch::Tensor pos, torch::Tensor rowtok,
           torch::Tensor meta, torch::Tensor ps1, torch::Tensor ps2, torch::Tensor px1, torch::Tensor pd1,
           torch::Tensor px2, torch::Tensor pd2, torch::Tensor X1, torch::Tensor H1, torch::Tensor A2,
           torch::Tensor Y, int64_t H, int64_t I, int64_t SK1, int64_t SK2, int64_t R) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int M = ids.size(0);
  w10::route_kernel<<<1, 1024, 0, stream>>>(
      ids.data_ptr<int>(), M, (int)local_start, pos.data_ptr<int>(), rowtok.data_ptr<int>(),
      meta.data_ptr<int>(), ps1.data_ptr<int>(), ps2.data_ptr<int>(), px1.data_ptr<int64_t>(),
      pd1.data_ptr<int64_t>(), px2.data_ptr<int64_t>(), pd2.data_ptr<int64_t>(),
      (int64_t)X1.data_ptr(), (int64_t)H1.data_ptr(), (int64_t)A2.data_ptr(), (int64_t)Y.data_ptr(),
      (int)H, (int)I, (int)SK1, (int)SK2, (int)R);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gather(torch::Tensor x, torch::Tensor rowtok, torch::Tensor meta, torch::Tensor X1, int64_t max_rows) {
  auto stream = at::cuda::getCurrentCUDAStream();
  if (x.size(1) == 4096)
    w10::gather2_kernel<<<1056, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()), rowtok.data_ptr<int>(), meta.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(X1.data_ptr()));
  else
    w10::gather_kernel<<<(int)max_rows, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()), rowtok.data_ptr<int>(), meta.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(X1.data_ptr()), (int)x.size(1));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void act(torch::Tensor H1, torch::Tensor meta, torch::Tensor A2, int64_t max_rows, int64_t I, int64_t SK1,
         int64_t R) {
  auto stream = at::cuda::getCurrentCUDAStream();
  if (I == 4096 && SK1 == 1 && max_rows >= 12288)
    w10::act2_kernel<<<1056, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(H1.data_ptr()), meta.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(A2.data_ptr()));
  else
    w10::act_kernel<<<(int)max_rows, 512, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(H1.data_ptr()), meta.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(A2.data_ptr()), (int)I, (int)SK1, (int)R);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void finalize(torch::Tensor Y, torch::Tensor pos, torch::Tensor tw, torch::Tensor w1p, torch::Tensor out,
              double eps, int64_t SK2, int64_t R) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int M = out.size(0), H = out.size(1);
  TORCH_CHECK(H == 4096);
  if (SK2 == 1)
    w10::finalize4_kernel<<<M, 256, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(Y.data_ptr()), pos.data_ptr<int>(), tw.data_ptr<float>(),
        w1p.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps);
  else
    w10::finalize_kernel<<<M, 512, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(Y.data_ptr()), pos.data_ptr<int>(), tw.data_ptr<float>(),
        w1p.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, (float)eps, (int)SK2,
        (int)R);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void nv4_gemm(int64_t cfg, torch::Tensor problem_shapes, torch::Tensor ptr_w, torch::Tensor stride_w,
          torch::Tensor ptr_x, torch::Tensor stride_x, torch::Tensor ptr_s, torch::Tensor ptr_d,
          torch::Tensor stride_d, torch::Tensor alpha, torch::Tensor sched_ws, torch::Tensor gemm_ws,
          int64_t total_tokens, int64_t channels, int64_t groups) {
  w10::GemmIO io;
  io.problem_shapes = problem_shapes.data_ptr();
  io.ptr_w = ptr_w.data_ptr();
  io.stride_w = stride_w.data_ptr();
  io.ptr_x = ptr_x.data_ptr();
  io.stride_x = stride_x.data_ptr();
  io.ptr_s = ptr_s.data_ptr();
  io.ptr_d = ptr_d.data_ptr();
  io.stride_d = stride_d.data_ptr();
  io.alpha = alpha.data_ptr<float>();
  io.sched_ws = reinterpret_cast<uint8_t*>(sched_ws.data_ptr());
  io.sched_ws_size = sched_ws.numel();
  io.gemm_ws = reinterpret_cast<uint8_t*>(gemm_ws.data_ptr());
  io.gemm_ws_size = gemm_ws.numel();
  io.total_tokens = total_tokens;
  io.channels = channels;
  io.groups = (int)groups;
  auto stream = at::cuda::getCurrentCUDAStream();
  with_cfg(cfg, [&]<class G>() { w10::run_gemm<G>(io, stream, sm_count()); });
}


// fused-prologue forward: pro_kernel -> G1 -> act -> G2 -> finalize (5 launches)
void nv4_forward(int64_t cfg, torch::Tensor ids, torch::Tensor x, torch::Tensor tw, torch::Tensor out,
                 torch::Tensor pos, torch::Tensor rowtok, torch::Tensor meta, torch::Tensor ps1,
                 torch::Tensor ps2, torch::Tensor px1, torch::Tensor pd1, torch::Tensor px2, torch::Tensor pd2,
                 torch::Tensor X1, torch::Tensor H1, torch::Tensor A2, torch::Tensor Y,
                 torch::Tensor pw1, torch::Tensor sw1, torch::Tensor sx1, torch::Tensor pss1, torch::Tensor sd1,
                 torch::Tensor alpha1, torch::Tensor sws1,
                 torch::Tensor pw2, torch::Tensor sw2, torch::Tensor sx2, torch::Tensor pss2, torch::Tensor sd2,
                 torch::Tensor alpha2, torch::Tensor sws2, torch::Tensor gws1, torch::Tensor gws2,
                 torch::Tensor w1p, int64_t RB) {
  auto stream = at::cuda::getCurrentCUDAStream();
  int const M = ids.size(0);
  TORCH_CHECK(M * 8 <= w10::kRMax, "nv4_forward: M too large");
  int const H = x.size(1), I = A2.size(1);
  int const R = M * 8;
  auto mkio = [&](torch::Tensor ps, torch::Tensor pw, torch::Tensor sw, torch::Tensor px, torch::Tensor sx,
                  torch::Tensor pss, torch::Tensor pd, torch::Tensor sd, torch::Tensor al, torch::Tensor sws,
                  torch::Tensor gws, int64_t ch) {
    w10::GemmIO io;
    io.problem_shapes = ps.data_ptr();
    io.ptr_w = pw.data_ptr();
    io.stride_w = sw.data_ptr();
    io.ptr_x = px.data_ptr();
    io.stride_x = sx.data_ptr();
    io.ptr_s = pss.data_ptr();
    io.ptr_d = pd.data_ptr();
    io.stride_d = sd.data_ptr();
    io.alpha = al.data_ptr<float>();
    io.sched_ws = reinterpret_cast<uint8_t*>(sws.data_ptr());
    io.sched_ws_size = sws.numel();
    io.gemm_ws = reinterpret_cast<uint8_t*>(gws.data_ptr());
    io.gemm_ws_size = gws.numel();
    io.total_tokens = R;
    io.channels = ch;
    io.groups = w10::kE;
    return io;
  };
  w10::GemmIO io1 = mkio(ps1, pw1, sw1, px1, sx1, pss1, pd1, sd1, alpha1, sws1, gws1, 2 * I);
  w10::GemmIO io2 = mkio(ps2, pw2, sw2, px2, sx2, pss2, pd2, sd2, alpha2, sws2, gws2, H);
  with_cfg(cfg, [&]<class G>() {
    constexpr int TM = cute::size<0>(typename G::TileShape{});
    constexpr int TN = cute::size<1>(typename G::TileShape{});
    constexpr int CM = cute::size<0>(typename G::ClusterShape{});
    w10::GemmSetup<G> S1, S2;
    w10::setup_gemm<G>(S1, io1, stream, sm_count());
    w10::setup_gemm<G>(S2, io2, stream, sm_count());
    w10::ProArgs a;
    a.ids = ids.data_ptr<int>();
    a.M = M;
    a.local_start = 0;
    a.x = reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr());
    a.X1 = reinterpret_cast<__nv_bfloat16*>(X1.data_ptr());
    a.H = H;
    a.I = I;
    a.pos = pos.data_ptr<int>();
    a.rowtok = rowtok.data_ptr<int>();
    a.meta = meta.data_ptr<int>();
    a.ps1 = ps1.data_ptr<int>();
    a.ps2 = ps2.data_ptr<int>();
    a.px1 = px1.data_ptr<int64_t>();
    a.pd1 = pd1.data_ptr<int64_t>();
    a.px2 = px2.data_ptr<int64_t>();
    a.pd2 = pd2.data_ptr<int64_t>();
    a.x1_base = (int64_t)X1.data_ptr();
    a.h1_base = (int64_t)H1.data_ptr();
    a.a2_base = (int64_t)A2.data_ptr();
    a.y_base = (int64_t)Y.data_ptr();
    a.wt1 = S1.ws.work_tiles;
    a.dA1 = S1.ws.desc_A;
    a.dB1 = S1.ws.desc_B;
    a.swl1 = S1.swl;
    a.gx1 = S1.ws.grid.x;
    a.gy1 = S1.ws.grid.y;
    a.wt2 = S2.ws.work_tiles;
    a.dA2 = S2.ws.desc_A;
    a.dB2 = S2.ws.desc_B;
    a.swl2 = S2.swl;
    a.gx2 = S2.ws.grid.x;
    a.gy2 = S2.ws.grid.y;
    int nb = R > 2 * w10::kE ? R : 2 * w10::kE;
    if (nb > 264) nb = 264;
    using MP = typename G::Mainloop::Params;
    w10::pro_kernel<TM, TN, CM, TM, TN, CM, MP, MP><<<nb, 512, 0, stream>>>(a, S1.gemm.params().mainloop,
                                                                             S2.gemm.params().mainloop);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(S1.gemm.run(stream) == cutlass::Status::kSuccess, "nv4 gemm1 run failed");
    w10::act_kernel<<<R, 512, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(H1.data_ptr()), meta.data_ptr<int>(),
        reinterpret_cast<__nv_bfloat16*>(A2.data_ptr()), I, 1, (int)RB);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    TORCH_CHECK(S2.gemm.run(stream) == cutlass::Status::kSuccess, "nv4 gemm2 run failed");
    w10::finalize_kernel<<<M, 512, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 const*>(Y.data_ptr()), pos.data_ptr<int>(), tw.data_ptr<float>(),
        w1p.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), H, 1e-8f, 1, (int)RB);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
  });
}



// ---------------------------------------------------------------------------------------------------------
// nv4m (prefill owner, wave-11): per-expert token-tile classes in ONE persistent launch per GEMM.
//
// Measured (single launches, sk_tilecost): an expert's token tile costs ~12.7 / 15.6 / 18.0 / 20.6 us
// (GEMM1+GEMM2, all 64+32 row tiles) at TN = 32 / 64 / 96 / 128, so the best width depends on the
// expert's route count; a second launch per class costs ~15 us per GEMM pair, which ate the gain.
// Here every expert gets argmin_c ceil(n / TN_c) * cost_c; a "maps" prepass writes one masked problem-
// shape array, one set of TMA descriptors and one precomputed work list per class and GEMM, and each GEMM
// is ONE launch whose CTAs run the four CUTLASS kernels' persistent loops back to back (widest class
// first). Phases are separated by a CTA barrier; each phase re-initializes its own pipelines and passes
// its own cluster barrier, so no smem state leaks across phases.
// ---------------------------------------------------------------------------------------------------------
namespace w10m {
using namespace w10;

using GA = G128c2k128;   // class 0: TN 128
using GB = G96c2k128;    // class 1: TN 96
using GC = G64c2k128;    // class 2: TN 64
using GD = G32c2;        // class 3: TN 32 (TileK 256)
constexpr int kCls = 4;
// token-tile width and cost (x10 us per token tile, GEMM1+GEMM2, sk_tilecost turn-1 regime) per class
__host__ __device__ constexpr int tn_of(int c) { return c == 0 ? 128 : c == 1 ? 96 : c == 2 ? 64 : 32; }
__host__ __device__ constexpr int cost_of(int c) { return c == 0 ? 206 : c == 1 ? 180 : c == 2 ? 156 : 127; }

// Split plan for an expert with n routes: q full tiles of class m (rows [0, q*TN_m)) plus the remainder rows in
// class rc (rows [q*TN_m, n)); m == rc means the whole expert in one class. Minimizes sum of tile costs.
__device__ __forceinline__ void plan_of(int n, int const* cost, int& m, int& q, int& rc) {
  int bc = 0x7fffffff;
  m = -1; q = 0; rc = -1;
  if (n <= 0) return;
#pragma unroll
  for (int a = 0; a < kCls; ++a) {
    if (cost[a] >= (1 << 20)) continue;
    int const qa = n / tn_of(a), ra = n - qa * tn_of(a);
#pragma unroll
    for (int b = 0; b < kCls; ++b) {
      if (cost[b] >= (1 << 20)) continue;
      int const cc = qa * cost[a] + (ra > 0 ? ((ra + tn_of(b) - 1) / tn_of(b)) * cost[b] : 0);
      if (cc < bc || (cc == bc && a == b && m != rc)) { bc = cc; m = a; q = qa; rc = ra > 0 ? b : a; }
    }
  }
}

__device__ __forceinline__ int class_of(int n, int const* cost) {
  int best = -1, bc = 0x7fffffff;
#pragma unroll
  for (int c = 0; c < kCls; ++c) {          // ties go to the wider tile (listed first)
    int const cc = ((n + tn_of(c) - 1) / tn_of(c)) * cost[c];
    if (cost[c] < (1 << 20) && cc < bc) { bc = cc; best = c; }
  }
  return n > 0 ? best : -1;
}

// Work-list writer for one group of one class. Full rounds keep their positions; the class's partial last
// round is rotated to start at worker 'rot' (a multiple of the cluster size: every group's tile count is a
// multiple of CM), so the four phases' partial rounds land on different CTAs; the other slots of that row and
// the whole next row are Invalid sentinels (written by the last group's block).
template <int CM>
__device__ __forceinline__ void map_group_rot(int g, uint64_t gt, uint64_t start, uint64_t pbm, int swl, int gx,
                                              int gy, uint64_t* wt, int ngroups, uint64_t total, uint64_t rot) {
  constexpr int CN = 1;
  uint64_t const G = uint64_t(gx) * uint64_t(gy);
  uint64_t const full = (total / G) * G;
  uint64_t const rem = total - full;
  for (uint64_t lt = uint64_t(threadIdx.x); lt < gt; lt += uint64_t(blockDim.x)) {
    uint64_t const j = start + lt;
    uint64_t const posn = j < full ? j : full + ((rot + (j - full)) % G);
    wt[posn] = make_work_tile<CM, CN>(posn, lt, g, pbm, swl, gx, gy);
  }
  if (g == ngroups - 1) {
    for (uint64_t w = uint64_t(threadIdx.x); w < G; w += uint64_t(blockDim.x)) {
      uint64_t const k = (w + G - rot) % G;
      if (k >= rem) wt[full + w] = PrecomputedWorkTileCodec::Invalid;
      wt[full + G + w] = PrecomputedWorkTileCodec::Invalid;
    }
  }
}

// row-tile blocks (rounded to the cluster) and the group's tile count at token width TN
__device__ __forceinline__ uint64_t pbm_of(int Nw, int swl) {
  return round_up_mult((uint64_t(Nw) + 127) / 128, (uint64_t(1) << swl) * 2);
}
__device__ __forceinline__ uint64_t tiles_for(int n, int Nw, int TN, int swl) {
  return pbm_of(Nw, swl) * round_up_mult((uint64_t(n) + TN - 1) / TN, uint64_t(1) << swl);
}

template <class G>
struct MapArgs {
  typename G::Mainloop::Params mp;   // TMA descriptor templates for this class / GEMM
  int* ps;                           // [kE * 3] masked problem shapes written here
  uint64_t* wt;
  cute::TmaDescriptor* dA;
  cute::TmaDescriptor* dB;
  int64_t* px;                       // [kE] this class's B row pointers (slice start) - written here
  int64_t* pd;                       // [kE] this class's D row pointers
  int swl, gx, gy;
};

struct MapCommon {
  int const* meta;                   // route_kernel: [0, kE) counts, [kE, 2kE] offsets
  int64_t x1_base, a2_base, h1_base, y_base;
  int H, I;
  int cost[kCls];                    // per-class token-tile cost (x10 us); >= 1<<20 disables the class
};

template <class G>
__device__ __forceinline__ void map_one(MapArgs<G> const& ma, uint64_t rot, uint64_t start, uint64_t total, int cls,
                                        int gemm, int e, MapCommon const& mc, int mine, int rstart, int const* off,
                                        cute::TmaDescriptor* sdesc) {
  constexpr int TN = cute::size<1>(typename G::TileShape{});
  constexpr int CM = cute::size<0>(typename G::ClusterShape{});
  int const Nw = gemm == 0 ? 2 * mc.I : mc.H;
  int const K = gemm == 0 ? mc.H : mc.I;
  int64_t const row = int64_t(off[e]) + rstart;
  int64_t const bx = (gemm == 0 ? mc.x1_base : mc.a2_base) + row * K * 2;
  if (threadIdx.x == 0) {
    ma.ps[3 * e + 0] = Nw;
    ma.ps[3 * e + 1] = mine;
    ma.ps[3 * e + 2] = K;
    ma.px[e] = bx;
    ma.pd[e] = (gemm == 0 ? mc.h1_base : mc.y_base) + row * Nw * 2;
  }
  if (e == 0) build_desc_A(ma.mp, uint32_t(Nw), uint32_t(K), sdesc[0], ma.dA);
  if (mine > 0)
    build_desc_B(ma.mp, reinterpret_cast<void const*>(bx), uint32_t(mine), uint32_t(K), int64_t(K), sdesc[1],
                 ma.dB + e);
  uint64_t const gt = mine > 0 ? tiles_for(mine, Nw, TN, ma.swl) : 0;
  map_group_rot<CM>(e, gt, start, pbm_of(Nw, ma.swl), ma.swl, ma.gx, ma.gy, ma.wt, kE, total, rot);
}

// grid (kE, 2 GEMMs, kCls classes), 128 threads. Warp 0 (lane = expert) classifies every expert and scans
// each class's tile counts, so every block knows its group's start, its class's total and the rotation.
__global__ void __launch_bounds__(128) maps_kernel(MapCommon mc, MapArgs<GA> a0, MapArgs<GA> a1, MapArgs<GB> b0,
                                                  MapArgs<GB> b1, MapArgs<GC> c0, MapArgs<GC> c1, MapArgs<GD> d0,
                                                  MapArgs<GD> d1) {
  __shared__ int off[kE], mine_s[kE], rst_s[kE];
  __shared__ uint64_t start_s[kE], total_s[kCls];
  __shared__ alignas(128) cute::TmaDescriptor sdesc[2];
  int const e = blockIdx.x, gemm = blockIdx.y, cls = blockIdx.z;
  int const Nw = gemm == 0 ? 2 * mc.I : mc.H;
  if (threadIdx.x < 32) {
    int const lane = threadIdx.x;
    int const n = mc.meta[lane];
    int m, q, rc;
    plan_of(n, mc.cost, m, q, rc);
    off[lane] = mc.meta[kE + lane];
    int const swls[kCls] = {gemm ? a1.swl : a0.swl, gemm ? b1.swl : b0.swl, gemm ? c1.swl : c0.swl,
                            gemm ? d1.swl : d0.swl};
#pragma unroll
    for (int c = 0; c < kCls; ++c) {
      int const head = (m == c) ? (m == rc ? n : q * tn_of(m)) : 0;   // rows [0, head) in class m
      int const tail = (rc == c && m != rc) ? n - q * tn_of(m) : 0;   // rows [q*TN_m, n) in class rc
      int const cntc = head + tail;
      if (c == cls) {
        mine_s[lane] = cntc;
        rst_s[lane] = tail > 0 ? q * tn_of(m) : 0;
      }
      uint64_t const t = cntc > 0 ? tiles_for(cntc, Nw, tn_of(c), swls[c]) : 0;
      uint64_t incl = t;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        uint64_t const y = __shfl_up_sync(0xffffffffu, incl, o);
        if (lane >= o) incl += y;
      }
      if (c == cls) start_s[lane] = incl - t;
      if (lane == 31) total_s[c] = incl;
    }
  }
  __syncthreads();
  uint64_t const G = uint64_t(a0.gx) * a0.gy;
  uint64_t rot = 0;
  for (int c = 0; c < cls; ++c) rot += total_s[c] % G;
  rot %= G;
  uint64_t const st = start_s[e], tot = total_s[cls];
  int const mine = mine_s[e], rs = rst_s[e];
  if (cls == 0) map_one(gemm ? a1 : a0, rot, st, tot, 0, gemm, e, mc, mine, rs, off, sdesc);
  else if (cls == 1) map_one(gemm ? b1 : b0, rot, st, tot, 1, gemm, e, mc, mine, rs, off, sdesc);
  else if (cls == 2) map_one(gemm ? c1 : c0, rot, st, tot, 2, gemm, e, mc, mine, rs, off, sdesc);
  else map_one(gemm ? d1 : d0, rot, st, tot, 3, gemm, e, mc, mine, rs, off, sdesc);
}

constexpr int kSmem = cute::max(cute::max(GA::GemmKernel::SharedStorageSize, GB::GemmKernel::SharedStorageSize),
                                cute::max(GC::GemmKernel::SharedStorageSize, GD::GemmKernel::SharedStorageSize));

// one persistent launch: each CTA runs the four classes' persistent loops back to back. order 1: clusters of
// odd index run the classes narrowest-first, so memory-bound narrow tiles and tensor-bound wide tiles are in
// flight on different SMs at the same time (both CTAs of a cluster always share an order).
__global__ void __launch_bounds__(384, 1) multi_gemm_kernel(CUTLASS_GRID_CONSTANT typename GA::GemmKernel::Params const pa,
                                                            CUTLASS_GRID_CONSTANT typename GB::GemmKernel::Params const pb,
                                                            CUTLASS_GRID_CONSTANT typename GC::GemmKernel::Params const pc,
                                                            CUTLASS_GRID_CONSTANT typename GD::GemmKernel::Params const pd,
                                                            int order) {
  extern __shared__ char smem[];
  if (order == 1 && ((blockIdx.x >> 1) & 1)) {
    { typename GD::GemmKernel op; op(pd, smem); }
    __syncthreads();
    { typename GC::GemmKernel op; op(pc, smem); }
    __syncthreads();
    { typename GB::GemmKernel op; op(pb, smem); }
    __syncthreads();
    { typename GA::GemmKernel op; op(pa, smem); }
    return;
  }
  { typename GA::GemmKernel op; op(pa, smem); }
  __syncthreads();
  { typename GB::GemmKernel op; op(pb, smem); }
  __syncthreads();
  { typename GC::GemmKernel op; op(pc, smem); }
  __syncthreads();
  { typename GD::GemmKernel op; op(pd, smem); }
}

template <class G>
MapArgs<G> map_args(GemmSetup<G>& S, int* ps, int64_t* px, int64_t* pd) {
  MapArgs<G> m;
  m.mp = S.gemm.params().mainloop;
  m.ps = ps;
  m.px = px;
  m.pd = pd;
  m.wt = S.ws.work_tiles;
  m.dA = S.ws.desc_A;
  m.dB = S.ws.desc_B;
  m.swl = S.swl;
  m.gx = S.ws.grid.x;
  m.gy = S.ws.grid.y;
  return m;
}

}  // namespace w10m

// state pointers per GEMM: [0] W ptrs, [1] W strides, [2] X ptrs, [3] X strides, [4] scale ptrs, [5] D ptrs,
// [6] D strides; sws: [kCls * 2] scheduler workspaces; gws: [kCls * 2] CUTLASS workspaces; ps: [kCls, 2, kE*3]
void nv4m_forward(torch::Tensor ids, torch::Tensor x, torch::Tensor tw, torch::Tensor out, torch::Tensor pos,
                  torch::Tensor rowtok, torch::Tensor meta, torch::Tensor ps1, torch::Tensor ps2, torch::Tensor px1,
                  torch::Tensor pd1, torch::Tensor px2, torch::Tensor pd2, torch::Tensor X1, torch::Tensor H1,
                  torch::Tensor A2, torch::Tensor Y, torch::Tensor pw1, torch::Tensor sw1, torch::Tensor sx1,
                  torch::Tensor pss1, torch::Tensor sd1, torch::Tensor alpha1, torch::Tensor pw2, torch::Tensor sw2,
                  torch::Tensor sx2, torch::Tensor pss2, torch::Tensor sd2, torch::Tensor alpha2,
                  std::vector<torch::Tensor> sws, std::vector<torch::Tensor> gws, torch::Tensor ps_cls,
                  torch::Tensor ptr_cls, torch::Tensor w1p, int64_t RB, std::vector<int64_t> costs,
                  torch::Tensor pre_w, double pre_eps) {
  using namespace w10m;
  auto stream = at::cuda::getCurrentCUDAStream();
  int const M = ids.size(0);
  int const H = x.size(1), I = A2.size(1);
  int const R = M * 8;
  TORCH_CHECK(H == 4096 && I == 4096 && (int)sws.size() == 2 * kCls && (int)gws.size() == 2 * kCls);
  int* psc = ps_cls.data_ptr<int>();
  int64_t* ptc = ptr_cls.data_ptr<int64_t>();
  auto PX = [&](int c, int g) { return ptc + ((c * 2 + g) * 2 + 0) * w10::kE; };
  auto PD = [&](int c, int g) { return ptc + ((c * 2 + g) * 2 + 1) * w10::kE; };
  auto mkio = [&](int c, int g) {
    w10::GemmIO io;
    io.problem_shapes = psc + (c * 2 + g) * w10::kE * 3;
    io.ptr_w = (g ? pw2 : pw1).data_ptr();
    io.stride_w = (g ? sw2 : sw1).data_ptr();
    io.ptr_x = PX(c, g);
    io.stride_x = (g ? sx2 : sx1).data_ptr();
    io.ptr_s = (g ? pss2 : pss1).data_ptr();
    io.ptr_d = PD(c, g);
    io.stride_d = (g ? sd2 : sd1).data_ptr();
    io.alpha = (g ? alpha2 : alpha1).data_ptr<float>();
    io.sched_ws = reinterpret_cast<uint8_t*>(sws[c * 2 + g].data_ptr());
    io.sched_ws_size = sws[c * 2 + g].numel();
    io.gemm_ws = reinterpret_cast<uint8_t*>(gws[c * 2 + g].data_ptr());
    io.gemm_ws_size = gws[c * 2 + g].numel();
    io.total_tokens = R;
    io.channels = g ? H : 2 * I;
    io.groups = w10::kE;
    return io;
  };
  int const sms = sm_count();
  w10::GemmSetup<GA> qa0, qa1;
  w10::GemmSetup<GB> qb0, qb1;
  w10::GemmSetup<GC> qc0, qc1;
  w10::GemmSetup<GD> qd0, qd1;
  w10::setup_gemm<GA>(qa0, mkio(0, 0), stream, sms);
  w10::setup_gemm<GA>(qa1, mkio(0, 1), stream, sms);
  w10::setup_gemm<GB>(qb0, mkio(1, 0), stream, sms);
  w10::setup_gemm<GB>(qb1, mkio(1, 1), stream, sms);
  w10::setup_gemm<GC>(qc0, mkio(2, 0), stream, sms);
  w10::setup_gemm<GC>(qc1, mkio(2, 1), stream, sms);
  w10::setup_gemm<GD>(qd0, mkio(3, 0), stream, sms);
  w10::setup_gemm<GD>(qd1, mkio(3, 1), stream, sms);

  // 1. route (counts, offsets, row map, per-expert pointers)
  w10::route_kernel<<<1, 1024, 0, stream>>>(
      ids.data_ptr<int>(), M, 0, pos.data_ptr<int>(), rowtok.data_ptr<int>(), meta.data_ptr<int>(),
      ps1.data_ptr<int>(), ps2.data_ptr<int>(), px1.data_ptr<int64_t>(), pd1.data_ptr<int64_t>(),
      px2.data_ptr<int64_t>(), pd2.data_ptr<int64_t>(), (int64_t)X1.data_ptr(), (int64_t)H1.data_ptr(),
      (int64_t)A2.data_ptr(), (int64_t)Y.data_ptr(), H, I, 1, 1, (int)RB);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  // 2. per-class masked problem shapes + TMA descriptors + work lists, both GEMMs (one launch)
  TORCH_CHECK((int)costs.size() >= kCls && (int)costs.size() <= kCls + 4, "nv4m: 4 class costs (+ order, fin, act, gather)");
  int const fin = (int)costs.size() > kCls + 1 ? (int)costs[kCls + 1] : 4;
  int const actv = (int)costs.size() > kCls + 2 ? (int)costs[kCls + 2] : 0;
  int const gat = (int)costs.size() > kCls + 3 ? (int)costs[kCls + 3] : 0;
  int const order = (int)costs.size() > kCls ? (int)costs[kCls] : 0;
  MapCommon mc{meta.data_ptr<int>(), (int64_t)X1.data_ptr(), (int64_t)A2.data_ptr(), (int64_t)H1.data_ptr(),
               (int64_t)Y.data_ptr(), H, I,
               {(int)costs[0], (int)costs[1], (int)costs[2], (int)costs[3]}};
  auto P = [&](int c, int g) { return psc + (c * 2 + g) * w10::kE * 3; };
  size_t const msmem = 0;
  // maps (depends on route only) runs on a side stream beside the gather; GEMM1 joins both
  static cudaEvent_t ev_route = nullptr, ev_maps = nullptr;
  static cudaStream_t mstream = nullptr;
  if (!ev_route) {
    cudaEventCreateWithFlags(&ev_route, cudaEventDisableTiming);
    cudaEventCreateWithFlags(&ev_maps, cudaEventDisableTiming);
    mstream = at::cuda::getStreamFromPool(true).stream();
  }
  TORCH_CHECK(cudaEventRecord(ev_route, stream) == cudaSuccess && cudaStreamWaitEvent(mstream, ev_route, 0) ==
              cudaSuccess, "nv4m: maps fork");
  maps_kernel<<<dim3(w10::kE, 2, kCls), 128, msmem, mstream>>>(
      mc, map_args(qa0, P(0, 0), PX(0, 0), PD(0, 0)), map_args(qa1, P(0, 1), PX(0, 1), PD(0, 1)),
      map_args(qb0, P(1, 0), PX(1, 0), PD(1, 0)), map_args(qb1, P(1, 1), PX(1, 1), PD(1, 1)),
      map_args(qc0, P(2, 0), PX(2, 0), PD(2, 0)), map_args(qc1, P(2, 1), PX(2, 1), PD(2, 1)),
      map_args(qd0, P(3, 0), PX(3, 0), PD(3, 0)), map_args(qd1, P(3, 1), PX(3, 1), PD(3, 1)));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(cudaEventRecord(ev_maps, mstream) == cudaSuccess, "nv4m: maps record");
  // 3. gather x rows (expert-contiguous)
  if (pre_w.numel() == 4096 && gat == 4)
    w10::gather2n4_kernel<<<1056, 256, 0, stream>>>(reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
                                                     rowtok.data_ptr<int>(), meta.data_ptr<int>(),
                                                     reinterpret_cast<__nv_bfloat16*>(X1.data_ptr()),
                                                     pre_w.data_ptr<float>(), (float)pre_eps);
  else if (pre_w.numel() == 4096)
    w10::gather2n_kernel<<<1056, 256, 0, stream>>>(reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
                                                    rowtok.data_ptr<int>(), meta.data_ptr<int>(),
                                                    reinterpret_cast<__nv_bfloat16*>(X1.data_ptr()),
                                                    pre_w.data_ptr<float>(), (float)pre_eps);
  else
    w10::gather2_kernel<<<1056, 256, 0, stream>>>(reinterpret_cast<__nv_bfloat16 const*>(x.data_ptr()),
                                                   rowtok.data_ptr<int>(), meta.data_ptr<int>(),
                                                   reinterpret_cast<__nv_bfloat16*>(X1.data_ptr()));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(cudaStreamWaitEvent(stream, ev_maps, 0) == cudaSuccess, "nv4m: maps join");
  // 4. GEMM1 / act / GEMM2 / finalize
  static bool attr = false;
  if (!attr) {
    TORCH_CHECK(cudaFuncSetAttribute(multi_gemm_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) ==
                cudaSuccess, "nv4m smem attribute");
    attr = true;
  }
  auto launch = [&](auto& A, auto& B, auto& C, auto& D) {
    dim3 const grid = GA::GemmKernel::get_grid_shape(A.gemm.params());
    TORCH_CHECK(grid.x == GD::GemmKernel::get_grid_shape(D.gemm.params()).x, "nv4m: class grids differ");
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = dim3(GA::GemmKernel::MaxThreadsPerBlock, 1, 1);
    cfg.dynamicSmemBytes = kSmem;
    cfg.stream = stream;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 2;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    TORCH_CHECK(cudaLaunchKernelEx(&cfg, multi_gemm_kernel, A.gemm.params(), B.gemm.params(), C.gemm.params(),
                                   D.gemm.params(), order) == cudaSuccess, "nv4m launch");
  };
  launch(qa0, qb0, qc0, qd0);
  if (actv == 3)
    w10::act3_kernel<<<sm_count() * 4, 256, 0, stream>>>(reinterpret_cast<__nv_bfloat16 const*>(H1.data_ptr()),
                                                         meta.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(A2.data_ptr()));
  else if (R >= 12288)
    w10::act2_kernel<<<1056, 256, 0, stream>>>(reinterpret_cast<__nv_bfloat16 const*>(H1.data_ptr()),
                                               meta.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(A2.data_ptr()));
  else
    w10::act_kernel<<<R, 512, 0, stream>>>(reinterpret_cast<__nv_bfloat16 const*>(H1.data_ptr()),
                                           meta.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(A2.data_ptr()),
                                           I, 1, (int)RB);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  launch(qa1, qb1, qc1, qd1);
  if (fin == 6)
    w10::finalize6_kernel<<<M, 128, 0, stream>>>(reinterpret_cast<__nv_bfloat16 const*>(Y.data_ptr()),
                                                 pos.data_ptr<int>(), tw.data_ptr<float>(), w1p.data_ptr<float>(),
                                                 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f);
  else
    w10::finalize4_kernel<<<M, 256, 0, stream>>>(reinterpret_cast<__nv_bfloat16 const*>(Y.data_ptr()),
                                                 pos.data_ptr<int>(), tw.data_ptr<float>(), w1p.data_ptr<float>(),
                                                 reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), 1e-8f);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

std::vector<int64_t> nv4m_ws_sizes(int64_t total_tokens) {
  using namespace w10m;
  std::vector<int64_t> r;
  int const sms = sm_count();
  int64_t const extra = 2 * int64_t(sms) * 8 + 128;   // the rotated layout's second sentinel row
  r.push_back(extra + (int64_t)w10::sched_ws_bytes<GA>(total_tokens, 8192, sms, w10::kE));
  r.push_back(extra + (int64_t)w10::sched_ws_bytes<GA>(total_tokens, 4096, sms, w10::kE));
  r.push_back(extra + (int64_t)w10::sched_ws_bytes<GB>(total_tokens, 8192, sms, w10::kE));
  r.push_back(extra + (int64_t)w10::sched_ws_bytes<GB>(total_tokens, 4096, sms, w10::kE));
  r.push_back(extra + (int64_t)w10::sched_ws_bytes<GC>(total_tokens, 8192, sms, w10::kE));
  r.push_back(extra + (int64_t)w10::sched_ws_bytes<GC>(total_tokens, 4096, sms, w10::kE));
  r.push_back(extra + (int64_t)w10::sched_ws_bytes<GD>(total_tokens, 8192, sms, w10::kE));
  r.push_back(extra + (int64_t)w10::sched_ws_bytes<GD>(total_tokens, 4096, sms, w10::kE));
  r.push_back((int64_t)kSmem);
  {  // the persistent grid every class uses (gx, gy)
    using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
    using SP = typename cutlass::gemm::kernel::detail::PersistentTileSchedulerSm90GroupPrecomputed<ProblemShape, 8,
                                                                                                    false>::Params;
    cutlass::KernelHardwareInfo hw;
    hw.device_id = 0;
    hw.sm_count = sms;
    cutlass::gemm::GemmCoord cs(2, 1, 1);
    dim3 const pb = SP::get_tiled_cta_shape_mnl(cs, static_cast<uint32_t>(sms), 1);
    dim3 const grid = SP::get_grid_shape(pb, cs, hw, w10::kMaxSwizzle, SP::RasterOrderOptions::AlongM, true);
    r.push_back(grid.x);
    r.push_back(grid.y);
  }
  return r;
}
'''
_NV4_DECL = r'''
void nv4m_forward(torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, std::vector<torch::Tensor>, std::vector<torch::Tensor>, torch::Tensor, torch::Tensor, torch::Tensor, int64_t, std::vector<int64_t>, torch::Tensor, double);
std::vector<int64_t> nv4m_ws_sizes(int64_t);
void interleave_fp4(torch::Tensor w, torch::Tensor wi);
int64_t sched_ws_size(int64_t cfg, int64_t total_tokens, int64_t channels, int64_t groups);
std::vector<int64_t> info(int64_t cfg);
void route(torch::Tensor ids, int64_t local_start, torch::Tensor pos, torch::Tensor rowtok,
           torch::Tensor meta, torch::Tensor ps1, torch::Tensor ps2, torch::Tensor px1, torch::Tensor pd1,
           torch::Tensor px2, torch::Tensor pd2, torch::Tensor X1, torch::Tensor H1, torch::Tensor A2,
           torch::Tensor Y, int64_t H, int64_t I, int64_t SK1, int64_t SK2, int64_t R);
void gather(torch::Tensor x, torch::Tensor rowtok, torch::Tensor meta, torch::Tensor X1, int64_t max_rows);
void act(torch::Tensor H1, torch::Tensor meta, torch::Tensor A2, int64_t max_rows, int64_t I, int64_t SK1,
         int64_t R);
void finalize(torch::Tensor Y, torch::Tensor pos, torch::Tensor tw, torch::Tensor w1p, torch::Tensor out,
              double eps, int64_t SK2, int64_t R);
void nv4_gemm(int64_t cfg, torch::Tensor problem_shapes, torch::Tensor ptr_w, torch::Tensor stride_w,
              torch::Tensor ptr_x, torch::Tensor stride_x, torch::Tensor ptr_s, torch::Tensor ptr_d,
              torch::Tensor stride_d, torch::Tensor alpha, torch::Tensor sched_ws, torch::Tensor gemm_ws,
              int64_t total_tokens, int64_t channels, int64_t groups);
void nv4_forward(int64_t cfg, torch::Tensor ids, torch::Tensor x, torch::Tensor tw, torch::Tensor out,
                 torch::Tensor pos, torch::Tensor rowtok, torch::Tensor meta, torch::Tensor ps1,
                 torch::Tensor ps2, torch::Tensor px1, torch::Tensor pd1, torch::Tensor px2, torch::Tensor pd2,
                 torch::Tensor X1, torch::Tensor H1, torch::Tensor A2, torch::Tensor Y,
                 torch::Tensor pw1, torch::Tensor sw1, torch::Tensor sx1, torch::Tensor pss1, torch::Tensor sd1,
                 torch::Tensor alpha1, torch::Tensor sws1,
                 torch::Tensor pw2, torch::Tensor sw2, torch::Tensor sx2, torch::Tensor pss2, torch::Tensor sd2,
                 torch::Tensor alpha2, torch::Tensor sws2, torch::Tensor gws1, torch::Tensor gws2,
                 torch::Tensor w1p, int64_t RB);
'''
_NV4_EXT = None
_NV4_MIN = 8
_NV4_T16_MAX = 32
_NV4_MAX = 1535
_NV4_SKIP = ''
_NV4_FUSED = 0
NV4M_ON = os.environ.get("NV4M_ON", "1") == "1"
NV4_GNORM = os.environ.get("NV4_GNORM", "1") == "1"   # v16j: pre-expert norm inside the nv4m gather
# token-tile cost per class (t128 / t96 / t64 / t32, x10 us; sk_tilecost, turn-1 regime)
NV4M_COSTS = [206, 180, 156, 127, 0, int(os.environ.get("NV4M_FIN", "6")), int(os.environ.get("NV4M_ACT", "3")),
              int(os.environ.get("NV4M_GAT", "4"))]


def _nv4_skip(M):
    for rg in [r for r in _NV4_SKIP.split(",") if r]:
        lo, hi = (int(v) for v in rg.split("-"))
        if lo <= M <= hi:
            return True
    return False


def _nv4_ext():
    global _NV4_EXT
    if _NV4_EXT is None:
        import importlib.util
        from torch.utils.cpp_extension import load_inline
        fi = importlib.util.find_spec("flashinfer").submodule_search_locations[0] + "/data"
        _NV4_EXT = load_inline(
            name="prefill_nv4_v16n_m7176",
            cpp_sources=_NV4_DECL,
            cuda_sources=_NV4_SRC,
            functions=["interleave_fp4", "sched_ws_size", "info", "route", "gather", "act",
                       "finalize", "nv4_gemm", "nv4_forward", "nv4m_forward", "nv4m_ws_sizes"],
            extra_include_paths=[fi + "/cutlass/include", fi + "/cutlass/tools/util/include",
                                 fi + "/csrc/nv_internal/tensorrt_llm/cutlass_extensions/include"],
            extra_cuda_cflags=["-O3", "-std=c++20", "--expt-relaxed-constexpr", "-DNDEBUG",
                               "-gencode=arch=compute_90a,code=sm_90a", "-DW10_PIPE=0", "-DW10_CFG_MASK=7176",
                               "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                               "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"],
            extra_cflags=["-O3", "-std=c++20"],
            verbose=False,
        )
    return _NV4_EXT


def _nv4_fold_scales(sf):
    e, rows, kg = sf.shape
    return (sf.reshape(e, rows // 64, 2, 32, kg // 8, 8).permute(0, 1, 4, 3, 2, 5).contiguous()
            .reshape(e, rows // 64, kg // 8, 32, 16))


class _Nv4State:
    """Persistent NVFP4-family state for local experts [0, 32), H = I = 4096."""

    def __init__(self, weights, max_m=256):
        ext = _nv4_ext()
        dev = weights["w13"].device
        E, H, I = 32, 4096, 4096
        u8, i64 = torch.uint8, torch.int64
        w13 = weights["w13"][:E].contiguous()
        w2 = weights["w2"][:E].contiguous()
        self.w13 = torch.empty_like(w13)
        self.w2 = torch.empty_like(w2)
        ext.interleave_fp4(w13, self.w13)
        ext.interleave_fp4(w2, self.w2)
        s13 = weights["w13_sf"][:E].contiguous().view(u8)
        s2 = weights["w2_sf"][:E].contiguous().view(u8)
        self.ok = True
        for s in (s13, s2):   # PRMT+IMAD multiplier needs sign 0 and a non-subnormal exponent
            if not bool((s < 0x80).all()) or not bool((((s & 0x78) != 0) | (s == 0)).all()):
                self.ok = False
        self.s13 = _nv4_fold_scales(s13)
        self.s2 = _nv4_fold_scales(s2)
        self.alpha1 = (weights["w13_gs"][:E].float() * 128.0).contiguous()
        self.alpha2 = (weights["w2_gs"][:E].float() * 128.0).contiguous()
        self.pw1 = torch.tensor([self.w13.data_ptr() + e * 2 * I * H // 2 for e in range(E)], dtype=i64, device=dev)
        self.pw2 = torch.tensor([self.w2.data_ptr() + e * H * I // 2 for e in range(E)], dtype=i64, device=dev)
        self.ps1 = torch.tensor([self.s13.data_ptr() + e * 2 * I * H // 16 for e in range(E)], dtype=i64, device=dev)
        self.ps2 = torch.tensor([self.s2.data_ptr() + e * H * I // 16 for e in range(E)], dtype=i64, device=dev)
        self.sw1 = torch.full((E,), H, dtype=i64, device=dev)
        self.sx1 = torch.full((E,), H, dtype=i64, device=dev)
        self.sd1 = torch.full((E,), 2 * I, dtype=i64, device=dev)
        self.sw2 = torch.full((E,), I, dtype=i64, device=dev)
        self.sx2 = torch.full((E,), I, dtype=i64, device=dev)
        self.sd2 = torch.full((E,), H, dtype=i64, device=dev)
        R = max_m * 8
        bf = torch.bfloat16
        self.X1 = torch.empty((R, H), dtype=bf, device=dev)
        self.H1 = torch.empty((R, 2 * I), dtype=bf, device=dev)
        self.A2 = torch.empty((R, I), dtype=bf, device=dev)
        self.Y = torch.empty((R, H), dtype=bf, device=dev)
        self.pos = torch.empty((R,), dtype=torch.int32, device=dev)
        self.rowtok = torch.empty((R,), dtype=torch.int32, device=dev)
        self.meta = torch.zeros((128,), dtype=torch.int32, device=dev)
        self.pshape1 = torch.zeros((E * 3,), dtype=torch.int32, device=dev)
        self.pshape2 = torch.zeros((E * 3,), dtype=torch.int32, device=dev)
        self.px1 = torch.zeros((E,), dtype=i64, device=dev)
        self.pd1 = torch.zeros((E,), dtype=i64, device=dev)
        self.px2 = torch.zeros((E,), dtype=i64, device=dev)
        self.pd2 = torch.zeros((E,), dtype=i64, device=dev)
        ws = 0
        for cfg in (2096, 2128):
            for ch in (2 * I, H):
                ws = max(ws, int(ext.sched_ws_size(cfg, R, ch, E)))
        self.sws1 = torch.empty((ws,), dtype=u8, device=dev)
        self.sws2 = torch.empty((ws,), dtype=u8, device=dev)
        self.gws = torch.empty((1 << 20,), dtype=u8, device=dev)
        self.gws2 = torch.empty((1 << 20,), dtype=u8, device=dev)
        self.w1p = (weights["post_expert_norm"].float() + 1.0).contiguous()
        self.max_m = max_m
        self.no_w = torch.empty((0,), dtype=torch.float32, device=dev)
        self.pre_w = self.no_w   # v16j: set by prepare(); fp32 pre-expert norm weight for the fused gather
        # nv4m: per-class (4) x per-GEMM (2) scheduler + CUTLASS workspaces, masked problem shapes
        szs = [int(v) for v in ext.nv4m_ws_sizes(R)]
        self.msws = [torch.empty((v,), dtype=u8, device=dev) for v in szs[:8]]
        self.mgws = [torch.empty((1 << 20,), dtype=u8, device=dev) for _ in range(8)]
        self.ps_cls = torch.zeros((4 * 2 * E * 3,), dtype=torch.int32, device=dev)
        self.ptr_cls = torch.zeros((4 * 2 * 2 * E,), dtype=i64, device=dev)
        # warm both configs once (cudaFuncSetAttribute etc. outside any graph capture)
        for m, cfg in ((300, 2096), (300, 2128), (300, 0), (2000, 0)):
            x = torch.zeros((m, H), dtype=bf, device=dev)
            ids = (torch.arange(m * 8, device=dev, dtype=torch.int32) % E).view(m, 8)
            tw = torch.full((m, 8), 0.125, dtype=torch.float32, device=dev)
            self.run(x, ids, tw, cfg)
        torch.cuda.synchronize()

    def run(self, x, ids, tw, cfg, norm=False):
        ext = _nv4_ext()
        M = x.shape[0]
        if NV4M_ON or cfg == 0:
            out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
            ext.nv4m_forward(ids, x, tw, out, self.pos, self.rowtok, self.meta, self.pshape1,
                             self.pshape2, self.px1, self.pd1, self.px2, self.pd2, self.X1, self.H1,
                             self.A2, self.Y, self.pw1, self.sw1, self.sx1, self.ps1, self.sd1,
                             self.alpha1, self.pw2, self.sw2, self.sx2, self.ps2, self.sd2,
                             self.alpha2, self.msws, self.mgws, self.ps_cls, self.ptr_cls, self.w1p,
                             self.max_m * 8,
                             NV4M_COSTS, self.pre_w if norm else self.no_w, RMS_EPS)
            return out
        if _NV4_FUSED and M * 8 <= 2048:
            out = torch.empty((M, 4096), dtype=torch.bfloat16, device=x.device)
            ext.nv4_forward(cfg, ids, x, tw, out, self.pos, self.rowtok, self.meta, self.pshape1,
                            self.pshape2, self.px1, self.pd1, self.px2, self.pd2, self.X1, self.H1,
                            self.A2, self.Y, self.pw1, self.sw1, self.sx1, self.ps1, self.sd1,
                            self.alpha1, self.sws1, self.pw2, self.sw2, self.sx2, self.ps2, self.sd2,
                            self.alpha2, self.sws2, self.gws, self.gws2, self.w1p, self.max_m * 8)
            return out
        H, I = 4096, 4096
        R = M * 8
        out = torch.empty((M, H), dtype=torch.bfloat16, device=x.device)
        RB = self.max_m * 8
        ext.route(ids, 0, self.pos, self.rowtok, self.meta, self.pshape1, self.pshape2, self.px1,
                  self.pd1, self.px2, self.pd2, self.X1, self.H1, self.A2, self.Y, H, I, 1, 1, RB)
        ext.gather(x, self.rowtok, self.meta, self.X1, R)
        ext.nv4_gemm(cfg, self.pshape1, self.pw1, self.sw1, self.px1, self.sx1, self.ps1, self.pd1,
                     self.sd1, self.alpha1, self.sws1, self.gws, R, 2 * I, 32)
        ext.act(self.H1, self.meta, self.A2, R, I, 1, RB)
        ext.nv4_gemm(cfg, self.pshape2, self.pw2, self.sw2, self.px2, self.sx2, self.ps2, self.pd2,
                     self.sd2, self.alpha2, self.sws2, self.gws, R, H, 32)
        ext.finalize(self.Y, self.pos, tw, self.w1p, out, 1e-8, 1, RB)
        return out


@triton.jit
def _pre_expert_rms_kernel(x_ptr, w_ptr, y_ptr, eps, N: tl.constexpr, ROWS: tl.constexpr):
    """y = bf16((x * rsqrt(mean(x^2) + eps)) * w), fp32 math (F.rms_norm's), ROWS rows per program."""
    pid = tl.program_id(0)
    cols = tl.arange(0, N)
    w = tl.load(w_ptr + cols).to(tl.float32)
    for r in tl.static_range(ROWS):
        row = pid * ROWS + r
        x = tl.load(x_ptr + row * N + cols).to(tl.float32)
        rstd = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
        tl.store(y_ptr + row * N + cols, ((x * rstd) * w).to(tl.bfloat16))


def _pre_expert_norm(state, x):
    T, N = x.shape
    if N != 4096 or not x.is_contiguous():
        return state["pre_expert_norm"](x)
    y = torch.empty_like(x)
    rows = 2 if T % 2 == 0 else 1
    _pre_expert_rms_kernel[(T // rows,)](x, state["pre_expert_w"], y, RMS_EPS, N=4096, ROWS=rows, num_warps=8)
    return y


def _nv4_path(x, ids, tw, M, weights, norm=False):
    st = weights["nv4"]
    cfg = 2096 if M <= 1535 else 2128
    return st.run(x, ids, tw, cfg, norm)


def prepare(weights):
    device = weights["qkv_gate"].device
    router = weights["router"]
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    pre_ffn = _norm(MuseSpark1xRMSNorm, weights["pre_ffn_norm"], HIDDEN, RMS_EPS)
    next_pre_attn = _norm(MuseSpark1xRMSNorm, weights["next_pre_attn_norm"], HIDDEN, RMS_EPS)
    post_attn = _norm(MuseSpark1xRMSNorm, None, HIDDEN, POST_NORM_EPS, is_post_norm=True,
                      post_norm_gain_center_type="one", residual_id=1)
    post_ffn = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_ffn_norm"], HIDDEN, POST_NORM_EPS,
                     is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    post_expert = _norm(MuseSpark1xRMSNormWithInputScale, weights["post_expert_norm"], D_EXPERT, POST_NORM_EPS,
                        is_post_norm=True, post_norm_gain_center_type="one", residual_id=2)
    # v10 WEIGHTS RULE: experts stay packed NVFP4. wg_kernel.pack_wg permutes the
    # e2m1 nibbles and e4m3 scale bytes into the wgmma A-fragment order (pure
    # reordering of the NVFP4 encoding, same legal class as the Marlin repack).
    w13_pk = weights["w13"].contiguous()
    w2_pk = weights["w2"].contiguous()
    w13_sf = weights["w13_sf"].contiguous()
    w2_sf = weights["w2_sf"].contiguous()
    e13, r13, kh13 = w13_pk.shape          # r13 = 2N rows: gate rows then up rows
    e2, r2, kh2 = w2_pk.shape
    _sm = _small_exts()
    wg_ext = _sm["wg"]
    wg12_ext = _sm["wg12"]
    if USE_PG:   # v16g: pg's merged W|sf images for W13 (c6b layout for M>4096 + _B3 layout for M<=4096)
        wsf13 = pg_kernel.pack_wsf(w13_pk, w13_sf.view(torch.uint8), gated=True, b3=False)
        wsf13_b3 = pg_kernel.pack_wsf(w13_pk, w13_sf.view(torch.uint8), gated=True, b3=True)
        wm13 = sfp13 = None
    else:
        wsf13 = wsf13_b3 = None
        wm13, sfp13 = wg_kernel.pack_wg(w13_pk, w13_sf.view(torch.uint8), gated=True)
    # v18i: pg's W|sf image (bf16 scale pairs) for W2 too; the wg12 path keeps its own layout
    wsf2 = (pg_kernel.pack_wsf if USE_PG else wg12_kernel.pack_wg)(w2_pk, w2_sf.view(torch.uint8), gated=False)
    wsf2_b3 = pg_kernel.pack_wsf(w2_pk, w2_sf.view(torch.uint8), gated=False, b3=True) if USE_PG else None
    state = {
        "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "pooler", "unpooler")},
        "router": router.contiguous(),
        "router_hi_t": hi.t().contiguous(),
        "router_lo_t": lo.t().contiguous(),
        "router_hilo_t": torch.cat([hi.t(), lo.t()], dim=1).contiguous(),   # [8192, 512]
        "router_bias": weights["router_bias"].float().contiguous(),
        "unpool_slice": weights["unpooler"][:UNPOOL_SLICE].contiguous(),
        "o_norm_gate": FusedRMSNormGate(MuseSpark1xRMSNorm(64, eps=RMS_EPS, has_weight=False), True, 64),
        "attn_boundary": FusedPostNormResidualPreNorm(post_attn, _residual(weights["attn_residual_gate"]), pre_ffn),
        "ffn_boundary": FusedPostNormResidualPreNorm(post_ffn, _residual(weights["ffn_residual_gate"]), next_pre_attn),
        "pre_expert_norm": _norm(MuseSpark1xRMSNorm, weights["pre_expert_norm"], D_EXPERT, RMS_EPS),
        "pre_expert_w": None,
        "post_expert_w": post_expert._get_effective_weight().detach().to(torch.bfloat16),
        # wgmma W4A16 path: packed NVFP4 in A-fragment order (v10)
        "wg_ext": wg_ext,
        "wm13": wm13, "sfp13": sfp13,
        "wg12_ext": wg12_ext, "wsf2": wsf2,
        "ws_ext": _sm["ws"] if USE_WS_FMHA else None,
        "rt_ext": _sm["rt"],
        "pg_ext": _sm["pg"], "wsf13": wsf13, "wsf13_b3": wsf13_b3, "wsf2_b3": wsf2_b3,
        "gs13": weights["w13_gs"].float().contiguous(),
        "bank": _marlin_bank(weights) if MARLIN_MAX_TOKENS > 0 else None,
        "side_stream": torch.cuda.Stream(device),
        "moe_hi": torch.cuda.Stream(device, priority=-5),   # prefill-next (hp f1H): pg chain, highest priority (clamped)
        "hook_lo": torch.cuda.Stream(device, priority=0),   # prefill-next (hp f1H): tiny-expert hook, lowest priority
        "rope_cache": {},
        "ffn_buf": {},
        "_modules": (pre_ffn, next_pre_attn, post_attn, post_ffn, post_expert),
    }
    _inv_freq_for(state, ROPE_THETA, 64, device)
    state["nr_ext"] = _sm["nr"]
    state["qk_ext"] = _sm["qk"]
    _f = getattr(_sm["ws"], "set_pdl", None)   # [prefill-def] PDL launch mask (env PD_PDL, default 2 = gather)
    if _f is not None:
        _f(PD_PDL)
    state["nr_p"] = sk_nr.params(state["attn_boundary"], state["ffn_boundary"]) if USE_NR else None
    state["lt_ext"] = _sm["lt"]
    state["lt_ws"] = torch.empty((32 << 20,), dtype=torch.uint8, device=device)
    state["lt"] = {}
    if USE_LT:
        for _name in ("qkv_gate", "o", "pooler", "unpooler"):
            _ch = _pn_lt_pick(state, _name)
            if _ch is not None:
                state["lt"][_name] = _ch
        torch.cuda.synchronize()
    state["pre_expert_w"] = state["pre_expert_norm"]._get_effective_weight().detach().contiguous()
    state["pre_w32"] = state["pre_expert_w"].float().contiguous()
    torch.cuda.synchronize()
    if ((not USE_PG or PG_NV4_MAX > 0) and weights["w13"].shape[-1] == 2048 and weights["w2"].shape[-1] == 2048
            and weights["w13"].shape[1] == 8192 and weights["w13"].shape[0] == 32):
        _st = _Nv4State(weights, max_m=3100)
        _st.pre_w = state["pre_expert_w"].float().contiguous()
        if _st.ok:
            state["nv4"] = _st
    if (USE_PG_HOOK and USE_PG and USE_ALIGN_LIVE and USE_PGN and state.get("wsf13") is not None
            and tuple(weights["w13"].shape) == (32, 8192, 2048) and tuple(weights["w2"].shape) == (32, 4096, 2048)):
        state["hk_ext"] = pg_hook.get_ext()   # prefill-gemm: tiny-expert hook (rdm weight images + fixed buffers)
        state["hk_pool"] = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(state["hk_pool"]):
            state["hk"] = pg_hook.prepare(weights)
        state["_pgn_ev"] = torch.cuda.Event()
        torch.cuda.synchronize()
    return state


# ---------------------------------------------------------------- MoE paths


def _experts_marlin(x, topk_weights, local_ids, state, aligned):
    """Baseline's Marlin chain (small-T path: reads packed NVFP4 directly, no BF16 bank).
    v9: the moe_align already ran on the side stream with Marlin's block size - reuse it."""
    bank = state["bank"]
    num_tokens, size_k = x.shape
    size_n = bank["size_n"]
    gemm1_n = 2 * size_n
    top_k = local_ids.shape[1]
    sorted_ids, block_experts, n_padded, block_size_m = aligned
    cache2 = torch.empty((num_tokens * top_k, size_n), device=x.device, dtype=x.dtype)
    cache13 = torch.empty((num_tokens * top_k * max(gemm1_n, size_k),), device=x.device, dtype=x.dtype)
    cache1 = cache13[: num_tokens * top_k * gemm1_n].view(-1, gemm1_n)
    cache3 = cache13[: num_tokens * top_k * size_k].view(-1, size_k)
    common = dict(moe_block_size=block_size_m, mul_topk_weights=False, is_ep=True,
                  b_q_type=scalar_types.float4_e2m1f, is_k_full=True, use_atomic_add=False,
                  use_fp32_reduce=True, is_zp_float=False)
    ws = bank["workspace"]
    cache1 = moe_wna16_marlin_gemm(
        x, cache1, bank["w13"], None, bank["w13_s"], bank["w13_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=top_k,
        size_m=num_tokens, size_n=gemm1_n, size_k=size_k, **common)
    silu_and_mul(cache1.view(-1, gemm1_n), cache2, expert_ids=local_ids.view(-1), expert_step=1)
    y = moe_wna16_marlin_gemm(
        cache2, cache3, bank["w2"], None, bank["w2_s"], bank["w2_gs"], None, None, None, ws,
        sorted_ids, block_experts, n_padded, topk_weights, top_k=1,
        size_m=num_tokens * top_k, size_n=size_k, size_k=size_n, **common).view(num_tokens, top_k, size_k)
    return fused_post_expert_norm_weighted_sum(
        y, topk_weights, norm_weight=state["post_expert_w"], eps=POST_NORM_EPS, weight_first=True,
        slot_expert_ids=local_ids)


# ---------------------------------------------------------------- forward


def kernel_fn(data, state):
    cfg = data["config"]
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    hidden = cfg["hidden"]
    page = cfg["page_size"]
    device = data["attn_input"].device
    dense = state["dense"]

    # v10: the MoE grouped path reads packed NVFP4 directly (wgmma kernels) - no
    # banks, no per-call dequant. Marlin keeps the small-token bucket.
    use_marlin = state["bank"] is not None and tokens <= MARLIN_MAX_TOKENS

    # Attention: qkv GEMM, FUSION A, then contiguize + dense FA3 (lever 2).
    qkv = _gemm_lt(state, "qkv_gate", data["attn_input"], dense["qkv_gate"])
    q_fp8 = torch.empty((tokens, hq, d), dtype=FP8, device=device)
    rope = bool(cfg["rope_theta"])
    inv_freq = _inv_freq_for(state, cfg["rope_theta"] or ROPE_THETA, d, device)
    if (USE_QKF and state.get("qk_ext") is not None and hq == 16 and hkv == 2 and d == 64 and qkv.stride(1) == 1
            and data["positions"].dtype == torch.int64 and data["cache_loc"].dtype == torch.int64
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32):
        sk_qkf.qkv_fuse(state["qk_ext"], qkv, q_fp8, data["k_cache"], data["v_cache"], data["positions"],
                        data["cache_loc"], data["k_scale"], data["v_scale"], inv_freq, rope, RMS_EPS)
    else:
        _qkv_fuse_kernel[(triton.cdiv(tokens, 8), hq + 2 * hkv)](
            qkv, q_fp8, data["k_cache"], data["v_cache"],
            data["positions"], data["cache_loc"], data["k_scale"], data["v_scale"], inv_freq,
            qkv.stride(0), tokens,
            HQ=hq, HKV=hkv, D=d, ROPE=rope, EPS=RMS_EPS, BT=8,
            num_warps=2,
        )
    window = cfg["window"]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    fused_ng = False
    descale = {}
    if cfg["kv_scale"] != 1.0:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    if (USE_WS_FMHA and state.get("ws_ext") is not None
            and tokens >= (WS_MIN_TOKENS_SLIDING if window else WS_MIN_TOKENS)
            and page & (page - 1) == 0 and hq == 16 and hkv == 2 and d == 64):
        # v16: certified ws FMHA (split-KV when the grid under-fills the GPU);
        # graph-safe: fixed grids from shapes, lengths read on device
        max_len = data["page_table"].shape[1] * page
        cap = (min(window - 1 + length, max_len) if window else max_len) + 255 & ~255
        out = torch.empty((tokens, hq, d), dtype=torch.bfloat16, device=device)
        fused_ng = sk_wsattn.attn(state["ws_ext"], q_fp8, data["k_cache"], data["v_cache"],
                       data["page_table"], data["cache_seqlens"], data["k_scale"],
                       data["v_scale"], cfg["sm_scale"] * cfg["qk_scale_factor"],
                       batch, length, cap, page, out, split=WS_SPLIT or None,
                       window=window, seq_lens=data["seq_lens"],
                       gate=gate if (NG_FUSE and gate.stride(1) == 1 and gate.shape[1] == hq * d) else None,
                       gstride=qkv.stride(0), ng_eps=RMS_EPS) is True
    elif USE_FP8_ATTN and USE_CTG_ATTN and not window:
        # v9: custom fp8 flash kernel on full layers (both GEMMs on fp8 tensor cores)
        cap = (data["page_table"].shape[1] * page + 255) & ~255
        out = torch.empty((tokens, hq, d), dtype=torch.bfloat16, device=device)
        _attn_full_fp8(q_fp8, data, cfg, cap, out)
    elif USE_CTG_ATTN:
        max_len = data["page_table"].shape[1] * page  # room for longest + new block
        cap = min(window - 1 + length, max_len) if window else max_len
        cap = (cap + 255) & ~255
        seq_lens = data["seq_lens"]
        if window:
            k0 = (seq_lens - (window - 1)).clamp_(min=0)
        else:
            k0 = torch.zeros_like(seq_lens)
        ctg_seqlens = data["cache_seqlens"] - k0
        k_ctg = torch.empty((batch, cap, hkv, d), dtype=FP8, device=device)
        v_ctg = torch.empty((batch, cap, hkv, d), dtype=FP8, device=device)
        w32 = hkv * d // 4
        _kv_gather_kernel[(batch, triton.cdiv(cap, 128))](
            data["k_cache"].view(torch.int32), data["v_cache"].view(torch.int32),
            k_ctg.view(torch.int32), v_ctg.view(torch.int32),
            data["page_table"], k0, ctg_seqlens,
            data["page_table"].stride(0), cap,
            PAGE=page, W=w32, BT=128,
            num_warps=4,
        )
        out = flash_attn_with_kvcache(
            q=q_fp8,
            k_cache=k_ctg,
            v_cache=v_ctg,
            cache_seqlens=ctg_seqlens,
            cu_seqlens_q=data["cu_seqlens_q"],
            max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
            causal=True,
            window_size=(window - 1, 0) if window else (-1, -1),
            scheduler_metadata=None,
            **descale,
        )
    else:
        out = flash_attn_with_kvcache(
            q=q_fp8,
            k_cache=data["k_cache"],
            v_cache=data["v_cache"],
            page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"],
            cu_seqlens_q=data["cu_seqlens_q"],
            max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
            causal=True,
            window_size=(window - 1, 0) if window else (-1, -1),
            scheduler_metadata=data["scheduler_metadata"],
            **descale,
        )
    if isinstance(out, tuple):
        out = out[0]
    if fused_ng:   # v16k: fmha7 / combine_ng already applied the per-head RMS norm and the sigmoid gate
        o = out.reshape(tokens, hq * d)
    else:
        o = state["o_norm_gate"](out.reshape(tokens, hq * d).to(torch.bfloat16), gate)
    attn_output = _gemm_lt(state, "o", o, dense["o"])  # all-reduce: identity

    # Post-attention boundary, router + FUSION B on the side stream, pooler on main.
    split_router = tokens > ROUTER_FP32_MAX_TOKENS
    use_nr = (state.get("nr_p") is not None and split_router and hidden == 8192
              and data["stream"].dtype == torch.float32 and data["stream"].is_contiguous()
              and attn_output.dtype == torch.bfloat16 and attn_output.is_contiguous())
    if use_nr:   # v16i: stream1 stays in registers; the ffn boundary recomputes it
        ffn_input = sk_nr.attn_boundary(state["nr_ext"], state["nr_p"], data["stream"], attn_output)
        stream = router_input = None
    else:
        ffn_input, stream, router_input = state["attn_boundary"](
            data["stream"], attn_output, branch_dtype=torch.bfloat16,
            router_dtype=None if split_router else torch.float32)
    ne, top_k, local = cfg["n_experts"], cfg["top_k"], cfg["local_experts"]
    nv4_max = state["nv4"].max_m if "nv4" in state else 0
    if USE_PG and PG_TURN4 and state.get("wsf13") is not None:
        nv4_max = min(nv4_max, PG_NV4_MAX)
    nv4_on = ("nv4" in state and 8 <= tokens <= nv4_max and top_k == 8
              and dense["pooler"].shape[0] == 4096)
    topk_ids = torch.empty((tokens, top_k), dtype=torch.int32, device=device)
    topk_weights = torch.empty((tokens, top_k), dtype=torch.float32, device=device)
    local_ids = torch.empty((tokens, top_k), dtype=torch.int32, device=device)
    main_stream, side_stream = torch.cuda.current_stream(), state["side_stream"]
    pg_live = None
    hk_live = False
    side_stream.wait_stream(main_stream)
    if use_marlin:  # v9: Marlin's own block size, so the side-stream align is the one it needs
        for block_m in BLOCK_SIZE_M_CANDIDATES:
            if tokens * top_k / local / block_m < 0.9:
                break
    else:
        block_m = _moe_block_m(tokens)
    with torch.cuda.stream(side_stream):
        if split_router:  # the baseline's cuBLAS logits paths, kept verbatim
            logits = _plt_router(state, ffn_input)   # [prefill-lt] pinned cuBLASLt config, else this same torch.mm
            r_sk, r_slab, r_row = 2, ne, 2 * ne
        else:
            logits = F.linear(router_input, state["router"])
            r_sk, r_slab, r_row = 1, tokens * ne, ne
        if ROUTE_FAST and ne == 256 and top_k == 8:
            sk_route.top8(state["rt_ext"], logits, state["router_bias"], data["local_start"],
                          topk_ids, topk_weights, local_ids, tokens, ROUTER_MULT, ROUTE_EPS, r_slab, r_row,
                          r_sk, local)
        else:
            _router_top8_kernel[(triton.cdiv(tokens, 8),)](
                logits, state["router_bias"], data["local_start"],
                topk_ids, topk_weights, local_ids,
                tokens, ROUTER_MULT, ROUTE_EPS, r_slab, r_row,
                NE=ne, SK=r_sk, TOPK=top_k, LOCAL=local, BT=8,
                num_warps=4,
            )
        # moe_align hides under the pooler GEMM on the main stream.
        if nv4_on:  # v15: only the Marlin / wg paths read the alignment
            sorted_ids = block_experts = n_padded = local_ids
        elif ROUTE_FAST and not use_marlin and block_m == 256 and local == 32:
            if (USE_ALIGN_LIVE and USE_PG and state.get("wsf13") is not None
                    and tokens * top_k <= sk_route.ALIGN_LIVE_MAX):   # v18m: align + pg live list, one CTA
                if state.get("hk") is not None:   # prefill-gemm: + the tiny-expert split and the engine's routing
                    sorted_ids, block_experts, n_padded, pg_live = pg_hook.align_live_tiny(
                        state["hk_ext"], local_ids, block_m, pg_kernel.WMASK, state["hk"],
                        (2 if PGS_TINY else 1) if (PGS_FINE and tokens <= PGS_FINE_MAX_T) else 0)
                    if tokens <= 2048 or not (PG_HOOK_OVL and "moe_hi" in state):
                        pg_hook.route(state["hk_ext"], state["hk"])
                    hk_live = True
                else:
                    sorted_ids, block_experts, n_padded, pg_live = sk_route.align_live(state["rt_ext"], local_ids,
                                                                                       block_m, pg_kernel.WMASK)
            else:
                if USE_PG and USE_PGN and state.get("wsf13") is not None and top_k == 8 and state.get("hk") is not None:
                    sorted_ids, block_experts, n_padded, _cnt, _eoff = sk_route.align_counts(
                        state["rt_ext"], local_ids, block_m)
                    pg_live = pg_hook.tiles_tiny(state["hk_ext"], block_experts, n_padded, sorted_ids, _cnt, _eoff,
                                                 tokens * top_k, block_m, pg_kernel.WMASK, state["hk"])
                    hk_live = True
                else:
                    sorted_ids, block_experts, n_padded = sk_route.align(state["rt_ext"], local_ids, block_m)
                    if USE_PG and USE_PGN and state.get("wsf13") is not None and top_k == 8:
                        pg_live = pg_kernel.live_tiles(state["pg_ext"], block_experts, n_padded, sorted_ids,
                                                       tokens * top_k)
        else:
            sorted_ids, block_experts, n_padded = moe_align_block_size(local_ids, block_m, ne)
    expert_input = _gemm_lt(state, "pooler", ffn_input, dense["pooler"])
    nv4_norm = (nv4_on and NV4M_ON and NV4_GNORM and expert_input.shape[1] == 4096
                and expert_input.dtype == torch.bfloat16 and expert_input.is_contiguous())
    pg_norm = (USE_PGN and not nv4_on and not use_marlin and USE_PG and state.get("wsf13") is not None
               and state.get("pre_w32") is not None and block_m == 256 and top_k == 8
               and expert_input.shape[1] == 4096 and expert_input.dtype == torch.bfloat16
               and expert_input.is_contiguous())
    # v16j: nv4m gathers + normalizes; v16u: so does the pg gather
    x = expert_input if (nv4_norm or pg_norm) else _pre_expert_norm(state, expert_input)
    main_stream.wait_stream(side_stream)
    if not torch.cuda.is_current_stream_capturing():
        ffn_input.record_stream(side_stream)  # main-allocated, consumed on side
        for t in (logits, topk_ids, topk_weights, local_ids,
                  sorted_ids, block_experts, n_padded) + ((pg_live,) if pg_live is not None else ()):
            t.record_stream(main_stream)      # side-allocated, consumed on main
    aligned = (sorted_ids, block_experts, n_padded, block_m)

    # MoE: wgmma W4A16 grouped chain (lever 1, v10), Marlin below the toggle.
    if nv4_on:
        expert_output = _nv4_path(x.contiguous(), local_ids.contiguous(),
                                  topk_weights.float().contiguous(), tokens, state, nv4_norm)
    elif use_marlin:
        expert_output = _experts_marlin(x, topk_weights, local_ids, state, aligned)
    else:
        expert_output = _experts_grouped_wg(x, topk_weights, local_ids, state, aligned, pg_norm,
                                            pg_live if pg_norm else None,
                                            state["hk"] if (pg_norm and hk_live) else None)
    if tokens <= SLICED_UNPOOL_MAX_TOKENS:
        buf = state["ffn_buf"].get(tokens)
        if buf is None:
            buf = torch.zeros((tokens, hidden), dtype=torch.bfloat16, device=device)
            state["ffn_buf"][tokens] = buf
        _unpool_slice_kernel[(UNPOOL_SLICE // 16,)](
            expert_output, state["unpool_slice"], buf,
            tokens, expert_output.shape[1], buf.stride(0),
            BT=16, BN=16, BK=512,
            num_warps=4, num_stages=5,
        )
        ffn_output = buf
    else:
        ffn_output = _gemm_lt(state, "unpooler", expert_output, dense["unpooler"])

    if use_nr and ffn_output.dtype == torch.bfloat16 and ffn_output.is_contiguous():
        next_attn_input, stream = sk_nr.ffn_boundary(state["nr_ext"], state["nr_p"], data["stream"], attn_output,
                                                     ffn_output)
    else:
        if stream is None:
            ffn_in2, stream, _ = state["attn_boundary"](data["stream"], attn_output, branch_dtype=torch.bfloat16)
        next_attn_input, stream, _ = state["ffn_boundary"](stream, ffn_output, branch_dtype=torch.bfloat16)
    return next_attn_input, stream, topk_ids


# ===================================================================================================
# [prefill-lt] plt layer (plt_mk.py; LOG "[prefill-lt]" 2026-10-27): the dense GEMMs qkv_gate / o / pooler / unpooler and
# the router's hi|lo logits GEMM by cuBLASLt with pinned configs, each over the token range where it was measured faster than
# the bank's route: out[m, n] = x @ W^T, BF16 operands, fp32 accumulation (bf16 out; fp32 out for the router logits).
#   What: a config is a fixed (algorithm, tile, stages, split-K, custom option, cluster shape, operand layout) for one GEMM.
#   The configs come from our own exhaustive search of every such combination cuBLASLt accepts (cublasLtMatmulAlgoCheck) under
#   the judge's protocol (muse_prefill_layer/plt_search.py: 256 MB read flush + 300 us gate per call, CUDA graphs, paired
#   against the bank's route; the harness is adapted from our muse_bf16_proj/lv_lt_search.py). Layout bit 1 multiplies by a
#   lossless transposed copy of W (Wt [k][n] bf16, the same values, made once in prepare); bit 0 = row-order descriptors.
#   Guards: prepare requires cuBLASLt 130101 (cuBLAS 13.1.1, the build the configs were searched on = the judge image's),
#   runs cublasLtMatmulAlgoCheck for every routed (GEMM, m), and checks each pinned route's output against the bank's own route
#   on one random input (relative L2 <= 1e-3; the split-K 1 configs reproduce it bit for bit). On any failure that route keeps
#   the bank's path. No prepare-time timing (no tuning lottery). The router GEMM, which runs on the side stream beside the
#   pooler, has its own workspace.
import types as _plt_types

_plt_prev = _plt_types.SimpleNamespace(prepare=prepare, gemm_lt=_gemm_lt)
_PLT_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#include <vector>

#define PLTC(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "plt: cublasLt failed: ", #x)

static cublasLtHandle_t plt_handle() {
  static cublasLtHandle_t h = nullptr;
  if (!h) PLTC(cublasLtCreate(&h));
  return h;
}

struct PltDesc { cublasLtMatmulDesc_t op = nullptr; cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr; };

// out[m][n] = x[m][k] @ W[n][k]^T. layout bit 0: row-order descriptors (A = x, B = W); bit 1: W given as Wt [k][n] (no
// transpose op). f32: fp32 output (the router logits), else bf16.
static PltDesc& plt_desc(int m, int n, int k, int layout, int f32) {
  static std::map<std::tuple<int, int, int, int, int>, PltDesc> cache;
  auto key = std::make_tuple(m, n, k, layout, f32);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  PltDesc d;
  const cudaDataType_t dt = f32 ? CUDA_R_32F : CUDA_R_16BF;
  PLTC(cublasLtMatmulDescCreate(&d.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  const bool row = layout & 1, tw = layout & 2;
  cublasOperation_t ta, tb;
  if (row) {
    ta = CUBLAS_OP_N;
    tb = tw ? CUBLAS_OP_N : CUBLAS_OP_T;
    PLTC(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, m, k, k));
    PLTC(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, tw ? k : n, tw ? n : k, tw ? n : k));
    PLTC(cublasLtMatrixLayoutCreate(&d.d, dt, m, n, n));
    cublasLtOrder_t o = CUBLASLT_ORDER_ROW;
    for (auto l : {d.a, d.b, d.d}) PLTC(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &o, sizeof(o)));
  } else {
    ta = tw ? CUBLAS_OP_N : CUBLAS_OP_T;
    tb = CUBLAS_OP_N;
    PLTC(cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, tw ? n : k, tw ? k : n, tw ? n : k));
    PLTC(cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k));
    PLTC(cublasLtMatrixLayoutCreate(&d.d, dt, n, m, n));
  }
  PLTC(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  PLTC(cublasLtMatmulDescSetAttribute(d.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  return cache.emplace(key, d).first->second;
}

// cfg = {algo id, tile, split-K, reduction, swizzle, custom option, stages, inner shape, cluster shape}
static bool plt_algo(const std::vector<int64_t>& c, int f32, cublasLtMatmulAlgo_t* a) {
  const cudaDataType_t dt = f32 ? CUDA_R_32F : CUDA_R_16BF;
  if (cublasLtMatmulAlgoInit(plt_handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, dt, dt, (int)c[0], a) !=
      CUBLAS_STATUS_SUCCESS)
    return false;
  for (int i = 1; i < 9; i++) {
    auto at = (cublasLtMatmulAlgoConfigAttributes_t)i;
    cublasStatus_t s;
    if (i >= 7) { uint16_t v = (uint16_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(a, at, &v, sizeof(v)); }
    else { uint32_t v = (uint32_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(a, at, &v, sizeof(v)); }
    if (s != CUBLAS_STATUS_SUCCESS) return false;
  }
  return true;
}

int64_t plt_version() { return (int64_t)cublasLtGetVersion(); }

// workspace bytes the pinned config needs, or -1 when cuBLASLt rejects it for this problem
int64_t plt_check(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t f32, std::vector<int64_t> cfg) {
  auto& d = plt_desc((int)m, (int)n, (int)k, (int)layout, (int)f32);
  cublasLtMatmulAlgo_t a;
  if (!plt_algo(cfg, (int)f32, &a)) return -1;
  cublasLtMatmulHeuristicResult_t res = {};
  if (cublasLtMatmulAlgoCheck(plt_handle(), d.op, d.a, d.b, d.d, d.d, &a, &res) != CUBLAS_STATUS_SUCCESS) return -1;
  if (res.state != CUBLAS_STATUS_SUCCESS) return -1;
  return (int64_t)res.workspaceSize;
}

std::vector<int64_t> plt_check_range(int64_t mlo, int64_t mhi, int64_t n, int64_t k, int64_t layout, int64_t f32,
                                     std::vector<int64_t> cfg) {
  std::vector<int64_t> out;
  cublasLtMatmulAlgo_t algo;
  if (!plt_algo(cfg, (int)f32, &algo)) return out;
  const cudaDataType_t dt = f32 ? CUDA_R_32F : CUDA_R_16BF;
  const bool row = layout & 1, tw = layout & 2;
  const cublasOperation_t ta = row ? CUBLAS_OP_N : (tw ? CUBLAS_OP_N : CUBLAS_OP_T);
  const cublasOperation_t tb = row ? (tw ? CUBLAS_OP_N : CUBLAS_OP_T) : CUBLAS_OP_N;
  cublasLtOrder_t ord = CUBLASLT_ORDER_ROW;
  cublasLtMatmulDesc_t op = nullptr;
  cublasLtMatrixLayout_t lw = nullptr;
  PLTC(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
  PLTC(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
  PLTC(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
  if (row) {
    PLTC(cublasLtMatrixLayoutCreate(&lw, CUDA_R_16BF, tw ? k : n, tw ? n : k, tw ? n : k));
    PLTC(cublasLtMatrixLayoutSetAttribute(lw, CUBLASLT_MATRIX_LAYOUT_ORDER, &ord, sizeof(ord)));
  } else {
    PLTC(cublasLtMatrixLayoutCreate(&lw, CUDA_R_16BF, tw ? n : k, tw ? k : n, tw ? n : k));
  }
  int64_t max_ws = 0;
  for (int64_t m = mlo; m <= mhi; m++) {
    cublasLtMatrixLayout_t lx = nullptr, ld = nullptr;
    if (row) {
      PLTC(cublasLtMatrixLayoutCreate(&lx, CUDA_R_16BF, m, k, k));
      PLTC(cublasLtMatrixLayoutCreate(&ld, dt, m, n, n));
      PLTC(cublasLtMatrixLayoutSetAttribute(lx, CUBLASLT_MATRIX_LAYOUT_ORDER, &ord, sizeof(ord)));
      PLTC(cublasLtMatrixLayoutSetAttribute(ld, CUBLASLT_MATRIX_LAYOUT_ORDER, &ord, sizeof(ord)));
    } else {
      PLTC(cublasLtMatrixLayoutCreate(&lx, CUDA_R_16BF, k, m, k));
      PLTC(cublasLtMatrixLayoutCreate(&ld, dt, n, m, n));
    }
    cublasLtMatrixLayout_t la = row ? lx : lw;
    cublasLtMatrixLayout_t lb = row ? lw : lx;
    cublasLtMatmulHeuristicResult_t res = {};
    if (cublasLtMatmulAlgoCheck(plt_handle(), op, la, lb, ld, ld, &algo, &res) == CUBLAS_STATUS_SUCCESS &&
        res.state == CUBLAS_STATUS_SUCCESS) {
      out.push_back(m);
      if ((int64_t)res.workspaceSize > max_ws) max_ws = (int64_t)res.workspaceSize;
    }
    cublasLtMatrixLayoutDestroy(lx);
    cublasLtMatrixLayoutDestroy(ld);
  }
  cublasLtMatrixLayoutDestroy(lw);
  cublasLtMatmulDescDestroy(op);
  if (!out.empty()) out.push_back(max_ws);
  return out;
}

void plt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t layout, std::vector<int64_t> cfg, torch::Tensor ws) {
  const int m = (int)x.size(0), k = (int)x.size(1), n = (int)out.size(1);
  const int f32 = out.scalar_type() == at::kFloat;
  auto& d = plt_desc(m, n, k, (int)layout, f32);
  cublasLtMatmulAlgo_t a;
  TORCH_CHECK(plt_algo(cfg, f32, &a), "plt: config");
  const float alpha = 1.f, beta = 0.f;
  const void* A = (layout & 1) ? x.data_ptr() : w.data_ptr();
  const void* B = (layout & 1) ? w.data_ptr() : x.data_ptr();
  PLTC(cublasLtMatmul(plt_handle(), d.op, &alpha, A, d.a, B, d.b, &beta, out.data_ptr(), d.d, out.data_ptr(), d.d, &a,
                      ws.data_ptr(), (size_t)ws.numel(), at::cuda::getCurrentCUDAStream()));
}
"""
_PLT_VERSION = 130101   # cuBLAS 13.1.1: the build the configs were searched on (the judge image's)
# layer -> [(m lo, m hi, layout, cfg), ...]; measured on box-1 (LOG "[prefill-lt]" 2026-10-27)
_PLT_ROUTES = {'o': [(672, 768, 3, (66, 32, 1, 0, 0, 5, 35, 0, 2)), (2816, 3200, 1, (66, 408, 1, 0, 0, 3, 35, 0, 5)), (15872, 16896, 3, (66, 29, 1, 0, 0, 1, 35, 0, 3))], 'pooler': [(672, 768, 2, (66, 32, 1, 0, 0, 5, 35, 0, 2)), (2880, 3072, 2, (66, 24, 1, 0, 0, 7, 35, 0, 5)), (15872, 16896, 0, (66, 29, 1, 0, 0, 1, 35, 0, 3))], 'qkv_gate': [(704, 768, 0, (66, 455, 1, 0, 0, 1, 35, 0, 2)), (2848, 3016, 2, (66, 496, 1, 0, 0, 5, 35, 0, 2)), (16320, 16704, 0, (66, 24, 1, 0, 0, 7, 35, 0, 5))], 'unpooler': [(672, 768, 2, (66, 31, 1, 0, 0, 4, 35, 0, 2)), (2976, 3072, 0, (66, 166, 1, 0, 0, 0, 35, 0, 3)), (15872, 16896, 3, (66, 29, 1, 0, 0, 1, 35, 0, 3))], 'router': [(736, 768, 3, (66, 15, 1, 0, 0, 1, 35, 0, 9)), (15872, 16896, 0, (66, 24, 1, 0, 0, 7, 35, 0, 5))]}
_plt_ext = None


def _plt_get_ext():
    global _plt_ext
    if _plt_ext is None:
        from torch.utils.cpp_extension import load_inline
        _plt_ext = load_inline(name="okc_plt_pin_w14_000110003_" + __import__("hashlib").md5(_PLT_CPP.encode()).hexdigest()[:8], cpp_sources=[_PLT_CPP],
                               functions=["plt_version", "plt_check", "plt_check_range", "plt_run"], with_cuda=True, extra_cflags=["-O3"],
                               extra_ldflags=["-lcublasLt"], verbose=False)
    return _plt_ext


_plt_get_ext()


def _plt_bank_route(state, name, x):
    if name == "router":
        return torch.mm(x, state["router_hilo_t"], out_dtype=torch.float32)
    return _plt_prev.gemm_lt(state, name, x, state["dense"][name])


def prepare(weights):
    state = _plt_prev.prepare(weights)
    routes, need = {}, 1 << 20
    try:
        ext = _plt_get_ext()
        if ext.plt_version() == _PLT_VERSION:
            g = torch.Generator(device=state["router_hilo_t"].device).manual_seed(4321)
            for name, lst in _PLT_ROUTES.items():
                if name == "router":
                    wt = state["router_hilo_t"]                      # [k][n] = the bank's own copy
                    n, k, f32 = int(wt.shape[1]), int(wt.shape[0]), 1
                    w_nk = None
                else:
                    w_nk = state["dense"][name]                      # [n][k]
                    n, k, f32 = int(w_nk.shape[0]), int(w_nk.shape[1]), 0
                    wt = None
                for mlo, mhi, lay, cfg in lst:
                    chk = ext.plt_check_range(mlo, mhi, n, k, lay, f32, list(cfg))
                    if not chk:
                        continue
                    need = max(need, int(chk[-1]))
                    ms = set(int(v) for v in chk[:-1])
                    if not ms:
                        continue
                    if lay & 2:
                        if wt is None:
                            wt = w_nk.t().contiguous()                # lossless: the same BF16 values
                        wl = wt
                    else:
                        if w_nk is None:
                            w_nk = wt.t().contiguous()
                        wl = w_nk
                    # one check per route against the bank's own route (random x at the range's middle m)
                    mc = sorted(ms)[len(ms) // 2]
                    x = (torch.randn((mc, k), device=wl.device, generator=g) * 0.5).to(torch.bfloat16)
                    y = torch.empty((mc, n), dtype=torch.float32 if f32 else torch.bfloat16, device=wl.device)
                    wsb = torch.empty(max(need, 1 << 20), dtype=torch.uint8, device=wl.device)
                    ext.plt_run(x, wl, y, lay, list(cfg), wsb)
                    yb = _plt_bank_route(state, name, x).float()
                    torch.cuda.synchronize()
                    if float((y.float() - yb).norm() / yb.norm().clamp(min=1e-30)) > 1e-3:
                        continue
                    for m in ms:
                        routes[(name, m)] = (lay, list(cfg), wl, n, k)
    except Exception:   # any cuBLASLt problem: keep every bank route
        routes = {}
    if routes:
        state["plt"] = {"routes": routes,
                        "ws": torch.empty(need, dtype=torch.uint8, device=weights["qkv_gate"].device),
                        "ws_side": torch.empty(need, dtype=torch.uint8, device=weights["qkv_gate"].device)}   # router (side stream)
    torch.cuda.synchronize()
    return state


def _gemm_lt(state, name, x, w):
    p = state.get("plt")
    if p is not None:
        r = p["routes"].get((name, x.shape[0]))
        if (r is not None and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous() and x.shape[1] == r[4]
                and w.shape[0] == r[3] and x.data_ptr() % 256 == 0):
            out = torch.empty((x.shape[0], r[3]), dtype=torch.bfloat16, device=x.device)
            _plt_ext.plt_run(x, r[2], out, r[0], r[1], p["ws"])
            return out
    return _plt_prev.gemm_lt(state, name, x, w)


def _plt_router(state, x):
    """the router's hi|lo logits [T, 512] fp32 (side stream): pinned config when routed, else the bank's torch.mm"""
    p = state.get("plt")
    if p is not None:
        r = p["routes"].get(("router", x.shape[0]))
        if (r is not None and x.dtype == torch.bfloat16 and x.dim() == 2 and x.is_contiguous() and x.shape[1] == r[4]
                and x.data_ptr() % 256 == 0):
            out = torch.empty((x.shape[0], r[3]), dtype=torch.float32, device=x.device)
            _plt_ext.plt_run(x, r[2], out, r[0], r[1], p["ws_side"])
            return out
    return torch.mm(x, state["router_hilo_t"], out_dtype=torch.float32)
