# okc: problem=muse_decode_layer
# Native source below: a "// name" line opens each part, a section label of this one file, not a file to open.
"""muse_decode_layer: kernel_fn picks one of three paths by shape (T = batch x q_len; decode q_len 1, verify q_len 8):
the sliding-layer kernel (T = 1, window 2048: the whole layer in one launch), the chain (every other T <= 32: one PDL
launch per stage) and the wide path (T > 32).

Scored shapes (s sliding, f full):
                     T    qkv       attention                                o, boundary 1         pooler + router  MoE            unpooler, boundary 2
    decode 1 s       1    the whole layer in one launch: the sliding-layer kernel (SlidingDecodeLayerKernel)
    decode 1 f       1    skinny    split-KV MODE 11                         skinny, cluster       fused, split     StaticOneTile  skinny slice, cluster
    verify 1 s / f   8    skinny    self-gather verify / code-space MODE 11  skinny, cluster       fused, split     StaticOneTile  skinny slice, cluster
    decode 16 s / f  16   skinny    self-gather decode / split-KV flat       skinny, cluster       fused            StaticOneTile  skinny, cluster
    decode 32 s / f  32   skinny    self-gather decode / split-KV flat       skinny, cluster       fused            StaticTwoTile  skinny, cluster
    verify 16 s / f  128  split-K   code-space MODE 3 / flat                 12-bit, epilogue      token-slice      wgmma-stream   12-bit, one CTA per token
    verify 32 s / f  256  cuBLASLt  code-space MODE 3 / flat                 token-pair, epilogue  token-slice      wgmma-stream   token-pair, epilogue

Terms, by column:
- boundary 1 / 2: the residual updates, after o (s1, h) and after the unpooler (s2, the next attention input). cluster:
  boundary kernels reducing over st.async. epilogue: the boundary runs inside the GEMM's end. one CTA per token: a plain
  boundary kernel.
- self-gather: attention whose every warp gathers the K/V rows it computes on, launched ahead of the qkv's end on its early
  PDL trigger; decode is q_len 1, verify q_len 8. split-KV: each output split by keys over CTAs, partials merged in FP32.
  flat: one persistent grid over equal shares of all requests' keys (full layers, several requests). MODE: a per-request
  grid's merge: 1 the last CTA finalizes, 3 every CTA finalizes a slice of the rows; + 8 takes a speculative length (one
  request, page size 1: "our reading" below). code-space: see the note below.
- skinny: GEMM on lossless 12-bit weights, T <= 32, a programmatic-dependent launch (PDL). fused: pooler + router in one
  launch; split: on the exact 3-way split of the FP32 input (T <= 8). split-K: the T = 128 qkv, 3 CTAs of a cluster per
  block of rows, each over its own K range. 12-bit, token-pair, token-slice: wide-path wgmma GEMMs. cuBLASLt: a pinned
  algorithm, torch.mm if it fails its check.
- StaticOneTile (T <= 16), StaticTwoTile (17..32), stream (33..63), wgmma-stream (64 and up): the NVFP4 MoE kernels.

Only these shapes have kernels and settings of their own. Every other shape is correct on more general, slower paths:
- Every other T <= 32 runs the chain (also T = 1 without a window of 2048): skinny token rows round up to 8, 16 or 32, and attention
  without a self-gather plan or the code-space gate takes split-KV's other builds; q_len other than 1 or 8 runs in blocks of 8 and 1.
- T > 32 other than 128 and 256: torch.mm for qkv, o, pooler + router and unpooler, one-CTA-per-token boundaries, the stream MoE
  below 64 tokens and wgmma-stream from 64 up. T above 1024 raises an error (WIDE_MAX_TOKENS).
Weights a fast layout refuses fall back at prepare() to a slower exact path (torch.mm, StaticTwoTile, the stream MoE).

Where things are: kernel_fn, near the end, dispatches to _chain_kernel_fn, _wide_kernel_fn or the sliding-layer launch. The
C++ sits in string constants, built into the extensions of _EXT: attention _SELF_GATHER_SOURCE, _SPLIT_KV_ATTENTION_SOURCE; MoE
_EXPERT_STREAM_SOURCE, _EXPERT_WGMMA_SOURCE, _EXPERT_STATIC_SOURCE; GEMMs _SKINNY_GEMM_SOURCE, _WIDE_GEMM_SOURCE, _CUBLASLT_SOURCE;
boundaries _BOUNDARY_SOURCE; the whole layer _SLIDING_LAYER_SOURCE. A `// name` line opening a text is that section's label."""

# Accuracy and determinism: the approximations this file makes that affect either,
# and which kernels make them (attention kernels by shape: the table above). In short,
# against SGLang: attention's P is E4M3 or FP16 from a fast exp2, some queries and
# QK^T are held lower, and keys far below a row's max can read P = 0 but are still
# multiplied; the FP32 residual s1 is held in FP16 between the boundaries, except in
# the sliding-layer kernel; the router runs as a BF16 pair, except in that kernel; merge
# orders vary between runs. Weights are otherwise repacked losslessly.
#
# Code-space P gate: q_len 8, page size 1, batch 16 or 32, or batch 1 full. "Code-space
# P": P written directly as E4M3 codes, the score mapped linearly onto the code. Other
# q_len 8 shapes without a self-gather plan run plain q_len 8 split-KV.
#
# Allowed by the published rules:
# - "attention's queries can be rounded to FP8 E4M3": self-gather verify,
#   code-space-P split-KV and the plain q_len 8 split-KV. Every other path holds
#   them in FP16.
# - "attention can accumulate QK^T and P V in FP16": QK^T on code-space-P split-KV
#   only. Every other QK^T, and every P V, accumulates in FP32 from FP16 or E4M3
#   operands.
# - "P in attention can be stored in FP8 E4M3, at any power-of-two scale, and its
#   exp2 can be approximated": code-space-P split-KV, by bit-level exp2 from the FP16
#   score. P is linear between powers of two, +0..6.1% over 2^z, with the code rounded
#   to the nearest step (1/8 of its power of two: up to about 6%), and linear to 0
#   below 2^-6, in the PV numerator and the row sums alike. The slope is rounded to
#   FP16, up to 2^-11 relative. The scale is relative to a max taken per CTA share (in
#   a flat kernel per request segment of a share): the largest score of the row among
#   the share's first 64-key tile, rounded up to a multiple of 1/8 log2 unit so the
#   FP16 bias is exact. So one score can differ by up to about 6% between shares, inside
#   the bound above. CODE_HEADROOM (-2) places that max at 2^8, where FA3 places the row
#   max. A later tile raises the offset and rescales when a code passes 126, 0.75 log2
#   units above it; keeping the max this high makes most later tiles of a share
#   rescale. "Our reading" below has what falls below the floor.
#   The plain q_len 8 split-KV stores ex2.approx in E4M3, with a floor of its own (also
#   below). Every other path rounds ex2.approx to FP16, with the row sums adding the
#   FP32 value and the numerator the rounded one, and FP16 P reads 0 below about 2^-25
#   of the max.
# - "You can use approximate math as long as it's accurate to BF16 precision": fast
#   exp, rsqrt, divide, exp2, sin and cos for sigmoid, SwiGLU, norms, softmax and
#   RoPE, every kernel.
# - "Partial sums (split-K, split-KV) can be held in BF16 or FP16 before they're
#   combined": BF16, self-gather verify only (its row sums stay FP32). Every other
#   split-K and split-KV partial is FP32.
# - "Activations stay in BF16 or FP32 wherever SGLang's kernel keeps them in BF16":
#   FP32 kept for the attention output before its norm, in every attention kernel. In
#   every MoE kernel, GEMM1's gate and up rows. In the sliding-layer kernel also
#   q/k/v + gate, a and pooled. On the wide path pooled, and at T = 256 also a and f.
# - The router "can run as a BF16 hi + lo pair with FP32 accumulation at any batch
#   size": about 16 significant bits, chain and wide path, at every T. Its input is the
#   FP32 activation at T <= 8 (as an exact BF16 split) and BF16 h above. The
#   sliding-layer kernel uses the FP32 weights as given, on FP32 h.
# - "You can repack the weights and compress them losslessly": 12-bit "packed12" BF16
#   with escape tables, mma tile and k-major orders, NVFP4 as units of its own codes
#   and scale bytes.
#
# Rest on answers from the organizers, quoted, not on a published rule alone:
# - Answered in #muse-open-kernel-challenge on Slack, Nov 4, to "1. In the decode layer
#   the residual stream is FP32 (in SGLang and in TASK.md from okc init). Is it OK to
#   hold it in FP16 between two fused steps inside the layer, with outputs within
#   tolerance? Or must it stay FP32 the whole way?" and two other questions: "Yes, yes,
#   and yes for the kernels challenges". Here: residual s1 on the chain and the wide
#   path, in FP16 from boundary 1 to boundary 2, across the pooler, MoE and unpooler
#   launches between them. The task declares the stream FP32. h comes from the FP32
#   value; the rounding reaches s2 and the next attention input. It is there for speed:
#   0.8% at verify 32 sliding, 0.4-0.5% at verify 32 full and decode 32 sliding, the
#   update error on those cases unchanged to 3 digits. Elements of 65520 or more become
#   Inf and nothing clamps them; below 2^-14 they lose relative precision, and below
#   about 2^-25 they become 0. The sliding-layer kernel keeps s1 in FP32.
# - Answered in #muse-open-kernel-challenge on Slack, Nov 4, in the same reply, to "3. ...
#   may prepare keep several lossless layouts of the same weights at once, each used for
#   different shapes (e.g. one for small batches, one for large)?": prepare() keeps the
#   skinny, wide-path and sliding-layer copies of each dense weight, and the MoE layouts.
# - Answered in #muse-open-kernel-challenge on Slack, Nov 3, to "for attention P, within
#   the error bounds, may we compute it with a cheaper exp2 approximation (polynomial or
#   bit-level, from an FP16-rounded score) and store it in E4M3 at a different
#   power-of-two scale than FA3, with QK, PV and all partials staying FP32?": "yes for
#   the kernels challenge". Here: code-space P, whose PV stays FP32 but whose QK is FP16;
#   the published rule on partial sums and FP16 accumulation covers that, and the BF16
#   partials of self-gather verify.
# - Answered in #muse-open-kernel-challenge on Slack, Nov 4, to "May a kernel call
#   libcublasLt from the image directly (through ctypes, with fixed algorithm configs for
#   the large projections)?" and "SGLang rounds the expert output y to BF16 and then
#   multiplies by the BF16 norm weight (1+w) in FP32. May a kernel keep y in FP32 and
#   round y*(1+w) to BF16 instead? The path has the same number of BF16 roundings, and
#   outputs stay within tolerance, but that value is FP32 in SGLang.": "Yes to 1 and 2".
#   Here: the T = 256 qkv calls the library; every MoE kernel rounds y (1 + w) once,
#   after the weighted sum.
# - Answered in #muse-open-kernel-challenge on Slack, Nov 3: "run-to-run nondeterminism
#   as fine as long as calls are within the tolerances": differences from merge order,
#   including an occasional near-tie route flip. Unordered FP32 atomic adds in the
#   sliding-layer kernel, split-KV, self-gather decode and the T = 128 / 256 boundary
#   moments; wgmma-stream's shares of a unit split between CTAs (differs only with 3 or
#   more shares); the stream MoE's sums of squares.
#
# Our reading of the rules:
# - Keys below the floor, code-space P: with the max above at 2^8, a key about 15 log2
#   units below it gets P = 0, 15 or more below the share's true max depending on how
#   far later tiles rise. It is still multiplied, so we do not read it as skipping by
#   attention weight, but it adds nothing to the numerator or the row sum. So a share of
#   N keys loses at most N x 2^-14.8 of its kept mass: about 1% at T = 8 full and T =
#   128 sliding (320 keys), 2% at T = 256 sliding (576 keys), and 17% and 34% at T = 128
#   and 256 flat (4,850 and 9,700 keys), there only if every key sits just under the
#   floor. Code-space scored cases, emulated on CPU (16 inputs each, one router): 43-75%
#   of keys at P = 0, 0.03-0.37% of softmax mass lost, at most 0.89% in a row. E4M3 at
#   FA3's scale, one whole-row frame with the max at 2^8 and zero 18 log2 units below
#   it, on the same scores: 52-82% and 0.03-0.39%. Measured on these kernels: update
#   error at most 0.47 of the bound on scored cases across 3 routers, and 0.51 on flat
#   scores (sigma 2.5-3.5 log2) with a coherent tail of 30-70K keys.
# - Keys below the floor, plain q_len 8 split-KV (no scored shape runs it; batch 15 or
#   17 verify do): P is exp2 of the score over an offset, rounded to E4M3, which reads 0
#   below 2^-10. The offset is the share's first-tile max, and it rises only past offset
#   + 8, to the new max. So the floor is 10 to 18 log2 units below the share's max,
#   coarser than code-space's 15 until the max has risen 5 above the offset. Still
#   multiplied. N x 2^-10 is no useful bound here: a full-layer share at batch 15 holds
#   about 5,000 keys.
#   From batch 43 a request takes 8 CTAs instead of 5 or fewer, on the MODE 1 merge.
#   Measured at 80K keys, normal, soft and outlier keys and flat scores (sigma 0.25-2
#   log2) with and without a coherent tail: at most 0.67 of the bound up to batch 31,
#   0.85 at batches 33 to 42, and 0.74 at batches 43 to 128, the largest a layer takes.
#   Full layers, per request; sliding windows read at most 0.49 at batches 15 to 33.
#   With 5 CTAs per request batch 44 went just past the bound (1.003), and with 2 so did
#   batches 96 and 128 (1.09 and 1.55). 8 CTAs run 0.93 to 0.99x as fast as 5 at batches 43
#   to 50, about equal at 51 to 53, and 1.11 to 1.18x faster at batches 64 to 128.
# - The offset is a multiple of 1/8 log2 unit, so the scale is 2^(k/8): we read that
#   as covered by "any power-of-two scale". The merge undoes it exactly (the absolute
#   frame), so it only places the codes.
# - The top-8 key truncates the biased score to 16 significant bits (the low 8 bits
#   of its FP32 form are dropped), finer than BF16 precision, so the expert id can ride
#   in the low byte through one reduce_max, breaking ties in the truncated score
#   regardless of which experts are loaded. Every path.
# - Split-KV MODE 11 (decode 1 full, verify 1 full) takes seq from the page table's
#   width, a shape, and checks it against the real length before any write. It pays off
#   when the table is exactly seq + q_len wide, as the task's inputs are at batch 1. A
#   wider table is slower but still correct: the miss re-runs the segment.
# - An escape more than 16 binades below a packed12 window: the table holds its exact
#   bits, and the chain's and the sliding-layer q/k/v's correction, w_true - w_decoded
#   in FP32, rounds by at most half an FP32 ulp of w_decoded. The sliding-layer pooler
#   decodes an escape to the window base with low byte 0, so its limit is about 17
#   binades below and 23 above. Its table sums back to the weight exactly, with a second
#   entry for the rest of the difference, but that entry is under half an FP32 ulp of
#   the larger of w_true and w_decoded, times h[k], so its add rounds away unless all
#   else in the row has cancelled below its size. Measured with injected weights: a
#   row's output is the same with and without it, within the run-to-run spread. We read
#   all this as FP32 accumulation rounding, not as a changed weight. The packed12 wgmma
#   GEMMs do not form this difference.
# - On weights whose scale bytes the wgmma-stream copy cannot hold in its order (about 1
#   weight set in 120 of the task's generator), or StaticOneTile's packed units cannot
#   (about 1 in 34), that copy moves some SwiGLU intermediate units of an expert: W13's
#   gate and up rows with W2's columns, the same numbers. y is the same function of x; only
#   FP32 summation orders change. We read that as lossless repacking.
#
# Dry passes: the sliding-layer kernel and self-gather verify run part of their own code
# early, with global stores and waits branched around, to warm the instruction caches of
# the warps that run it live. They run inside the timed launch and compute nothing the
# output uses. They help when the code is not cached: each timed replay starts from a cold
# L2, and in serving any launch does after other work has evicted the code. With the code
# still cached they gain nothing. Numbers: the sliding-layer kernel's operating model.
#
# Failure paths (a lost CTA or a protocol bug), and what the output then is:
# - Wrong output, nothing reported: the sliding-layer kernel's bounded spins and the
#   stream and static MoEs' go on with what they read; nothing reads the flag where
#   they set one.
#   Self-gather verify's finalize stops polling after 2^20 passes with no flag and sums
#   what it has, which can be the previous call's words.
# - Hang until the caller's timeout: wgmma-stream's spins, ring mbarrier waits, the
#   stream MoE's LoadTag and the sliding-layer kernel's unbounded waits.
# - Trap: split-KV's grid barriers and the wide path's boundary epilogue.
# wgmma-stream, StaticOneTile and StaticTwoTile also rely on an otherwise idle GPU: they
# need every CTA co-resident and do not request it, so another job holding an SM takes
# them down these same paths. The sliding-layer kernel requests a cooperative launch.
#
# The sliding-layer kernel's counter signals (AddRelease) rely on this ptxas lowering
# fence.proxy.async + a relaxed add to the MEMBAR.ALL.GPU a release uses, ahead of the
# add. PTX does not promise that order, so another ptxas could break them silently. A
# signal comes from one warp but also publishes the CTA's other warps' red.adds and plain
# stores, so they rely as well on that barrier covering the SM's earlier writes. s1_unpooled
# is the plainest case: no sentinel, plain stores, and the only global barrier behind them
# is the KV warp's CounterPooler signal. A bad read there would use an older s1, with
# nothing reported. Repeated calls on this ptxas: relaxed adds with no barrier at all fail
# the checks on each of 3 routers (worst difference 0.5-0.875); this form passes 5000 calls
# per router (about 2e-3), and 3000 per delay injected at 16 sites.
#
# Code that never runs on a working launch, kept for where it places later code in the
# cache lines: the sliding-layer kernel's CounterError stores and its producer's test on
# SMEM_QUIET == 2. Their comments give what removing them measured.

import torch

# Extension building.
import concurrent.futures as _extension_futures

from torch.utils.cpp_extension import load_inline as _extension_load_inline

_extension_SM90A = "-gencode=arch=compute_90a,code=sm_90a"
# Host symbols of CUDA translation units stay private to their .so: an extern template's function-local static is
# STB_GNU_UNIQUE otherwise, one copy for every extension in the process, and a second module that builds the same
# launcher skips its once-only setup. Host-only flag: device code is unaffected.
_extension_HIDDEN = "-Xcompiler=-fvisibility=hidden"
# load_inline keywords of a translation unit that includes no torch header (raw-pointer entry points)
_extension_TORCH_FREE = {"no_implicit_headers": True, "with_pytorch_error_handling": False}
# load_inline keywords of a host-only cuBLASLt binding (g++, linked against cuBLASLt)
_extension_CUBLASLT = {
    "extra_cflags": ["-O3", "-std=c++20"],
    "extra_ldflags": ["-lcublasLt"],
    "with_cuda": True,
    **_extension_TORCH_FREE,
}


def _extension_build(name, cpp, cuda=None, functions=None, nvcc=("-O3", _extension_SM90A), **kw):
    """One extension. `cpp` holds the declarations / bindings (g++), `cuda` the device code (nvcc with `nvcc` flags,
    which decide the generated code and so stay the caller's choice); any other load_inline keyword passes through.
    """
    if cuda:
        kw["cuda_sources"] = cuda
        kw["extra_cuda_cflags"] = [*nvcc, _extension_HIDDEN]

    # The g++ binding TUs include the same shared headers (inline launchers with function-local statics), so they are
    # hidden too; pybind11's module entry point is explicitly exported and stays visible.
    kw["extra_cflags"] = [*kw.get("extra_cflags", ()), "-fvisibility=hidden"]

    return _extension_load_inline(name=name, cpp_sources=cpp, functions=functions, verbose=False, **kw)


def _extension_build_all(problem, jobs):
    """{key: build callable taking the extension name} -> {key: module}, all built concurrently (each nvcc / g++ is
    its own process, so threads overlap them); called once at import, so no extension compiles later. The extension of
    `key` is named f"{problem}_{key}"."""
    with _extension_futures.ThreadPoolExecutor(max_workers=len(jobs)) as pool:
        futures = {key: pool.submit(job, f"{problem}_{key}") for key, job in jobs.items()}
        return {key: future.result() for key, future in futures.items()}


_layer_ROPE_THETA = 500_000.0
_layer_HEAD_DIM = 64


def _layer_residual(gate):
    """Residual gate [H] -> fp32 (alpha, beta): beta = sigmoid(gate / 0.3), alpha = sqrt(max(sigmoid(-gate / 0.3) *
    (1 + beta), 1e-3))."""
    scaled_gate = gate.float() / 0.3
    beta = torch.sigmoid(scaled_gate)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-scaled_gate) * (1.0 + beta), min=1e-3))
    return alpha.contiguous(), beta.contiguous()


def _layer_router_hilo(router):
    """fp32 router [E, H] -> BF16 (hi, lo), hi + lo = router to about 16 significant bits, the split SGLang uses above
    8 tokens (a GEMM on both halves with fp32 accumulation gives the logits to that precision)."""
    exact = router.float()
    hi = exact.to(torch.bfloat16)
    lo = (exact - hi.float()).to(torch.bfloat16)
    return hi, lo


def _layer_inv_freq(dev):
    """RoPE inverse frequencies fp32 [HEAD_DIM / 2]."""
    exponents = torch.arange(0, _layer_HEAD_DIM, 2, device=dev).float() / _layer_HEAD_DIM
    return (1.0 / (_layer_ROPE_THETA**exponents)).contiguous()

# Self-gather attention: its sources, host code and the plans the layer runs.
_ATTENTION_ATTENTION_CALL_TENSORS_H = r'''// attention/attention_call_tensors.h
// The tensors of an attention call, as every torch binding hands them to its kernel's parameters.

#include <cuda_bf16.h>
#include <type_traits>

namespace attention
{
	template<class Params>
	void SetCallTensors(Params& params, const torch::Tensor& qkv, const torch::Tensor& seq_lens, const torch::Tensor& cache_loc,
		const torch::Tensor& k_cache, const torch::Tensor& v_cache, const torch::Tensor& page_table, const torch::Tensor& k_scale,
		const torch::Tensor& v_scale, const torch::Tensor& out)
	{
		using Qkv = std::remove_cv_t<std::remove_pointer_t<decltype(params.qkv)>>;
		params.qkv = reinterpret_cast<const Qkv*>(qkv.data_ptr());
		params.seq_lens = seq_lens.data_ptr<int>();
		params.cache_loc = cache_loc.data_ptr<int64_t>();
		params.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
		params.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
		params.page_table = page_table.data_ptr<int>();
		params.k_scale = k_scale.data_ptr<float>();
		params.v_scale = v_scale.data_ptr<float>();
		params.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
		params.max_pages = static_cast<int>(page_table.size(1));
	}
}

'''
_CORE_TYPES_H = r'''// core/types.h
// Integer aliases for host and device code, standalone: no project or
// third-party includes.

#include <cstdint>

using u8 = std::uint8_t;
using i8 = std::int8_t;
using u16 = std::uint16_t;
using i16 = std::int16_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

using f32 = float;
using f64 = double;

static_assert(sizeof(u64) == 8 && sizeof(i64) == 8 && sizeof(u32) == 4 && sizeof(u16) == 2);

'''
_CORE_CONVERT_CUH = r'''// core/convert.cuh
// Register-only conversions and bit manipulation, sm_90a. Plain asm (ptxas schedules, merges or drops it like ordinary
// arithmetic).

namespace okc::ptx
{
	// {lo, hi} -> one register, lo in the low half (round to nearest).
	__device__ __forceinline__ u32 PackBf16(f32 lo, f32 hi)
	{
		u32 packed;
		asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
		return packed;
	}

	__device__ __forceinline__ u32 PackF16(f32 lo, f32 hi)
	{
		u32 packed;
		asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
		return packed;
	}

	// Two floats -> two saturated e4m3 bytes, lo in the low byte.
	__device__ __forceinline__ u16 PackE4m3x2(f32 lo, f32 hi)
	{
		u16 packed;
		asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(lo), "f"(hi));
		return packed;
	}

	// Four floats -> four saturated e4m3 bytes in memory order a b c d.
	__device__ __forceinline__ u32 PackE4m3x4(f32 a, f32 b, f32 c, f32 d)
	{
		u32 packed;
		asm("{\n.reg .b16 lo, hi;\ncvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\ncvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
			"mov.b32 %0, {lo, hi};\n}"
			: "=r"(packed)
			: "f"(a), "f"(b), "f"(c), "f"(d));
		return packed;
	}

	// Four e4m3 bytes -> two f16x2 (bytes 0, 1 -> lo; 2, 3 -> hi).
	__device__ __forceinline__ void E4m3x4ToF16(u32 word, u32& lo, u32& hi)
	{
		asm("{\n.reg .b16 a, b;\nmov.b32 {a, b}, %2;\ncvt.rn.f16x2.e4m3x2 %0, a;\ncvt.rn.f16x2.e4m3x2 %1, b;\n}"
			: "=r"(lo), "=r"(hi)
			: "r"(word));
	}

	// The two e4m3 bytes of the low / high half of x -> f16x2 (ptxas folds the half select into the operand of F2FP, the
	// SASS instruction of this cvt).
	__device__ __forceinline__ u32 E4m3x2LowToF16(u32 x)
	{
		u32 halves;
		asm("{\n.reg .b16 t;\nmov.b32 {t, _}, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(halves) : "r"(x));
		return halves;
	}

	__device__ __forceinline__ u32 E4m3x2HighToF16(u32 x)
	{
		u32 halves;
		asm("{\n.reg .b16 t;\nmov.b32 {_, t}, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(halves) : "r"(x));
		return halves;
	}

	// prmt with one source (bytes of a selected by selector).
	__device__ __forceinline__ u32 Permute(u32 a, u32 selector)
	{
		u32 result;
		asm("prmt.b32 %0, %1, %1, %2;" : "=r"(result) : "r"(a), "r"(selector));
		return result;
	}

	// prmt with two sources.
	__device__ __forceinline__ u32 Permute(u32 a, u32 b, u32 selector)
	{
		u32 result;
		asm("prmt.b32 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(selector));
		return result;
	}

	// Three-input logic op, truth table LUT over (a, b, c) = (0xF0, 0xCC, 0xAA).
	template<u32 LUT>
	__device__ __forceinline__ u32 Lop3(u32 a, u32 b, u32 c)
	{
		u32 result;
		asm("lop3.b32 %0, %1, %2, %3, %4;" : "=r"(result) : "r"(a), "r"(b), "r"(c), "n"(LUT));
		return result;
	}

	__device__ __forceinline__ f32 Ex2(f32 x)
	{
		f32 y;
		asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
		return y;
	}

	__device__ __forceinline__ u32 MulBf16x2(u32 a, u32 b)
	{
		u32 result;
		asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
		return result;
	}

	// a * (b.lo, b.lo) / a * (b.hi, b.hi): one HMUL2 with a .H0_H0 / .H1_H1 operand.
	__device__ __forceinline__ u32 MulBf16x2Low(u32 a, u32 b)
	{
		__nv_bfloat162 product =
			__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
		return *reinterpret_cast<u32*>(&product);
	}

	__device__ __forceinline__ u32 MulBf16x2High(u32 a, u32 b)
	{
		__nv_bfloat162 product =
			__hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
		return *reinterpret_cast<u32*>(&product);
	}

	// E2M1 code word decode (DQ7 is this code layout's name): one word of 8 E2M1 codes, at the
	// bit positions the weight repack chose so a few shifts and masks recover them, into the
	// 4 bf16x2 A-fragment registers. Values e2m1 * 2^-126, exact; the caller's scales undo
	// the bias. The x16 / x64 shifts are multiplies on purpose: IMAD.SHL issues on the FMA pipe.
	// ptx::ScalePair's 2^64 and 2^62 on the global scale undo it, or the caller's own pair.
	__device__ __forceinline__ void DecodeE2m1(
		u32 word, u32 multiplier16, u32 multiplier64, u32& frag0, u32& frag1, u32& frag2, u32& frag3)
	{
		constexpr u32 MASK = 0x81C081C0u;
		frag0 = word & MASK;
		frag1 = (word * multiplier16) & MASK;
		frag2 = __funnelshift_l(word, word, 10) & MASK;
		frag3 = ((word * multiplier64) & 0x80C080C0u) | (__funnelshift_l(word, word, 14) & 0x01000100u);
	}

	__device__ __forceinline__ void DecodeE2m1(u32 word, u32& frag0, u32& frag1, u32& frag2, u32& frag3)
	{
		DecodeE2m1(word, 16u, 64u, frag0, frag1, frag2, frag3);
	}

	// E4M3 scale bytes byte_index, byte_index + 1 of word -> bf16x2 {scale_lo, scale_hi} * 2^64.
	// !EXACT: one PRMT + one IMAD, exact for positive normal E4M3 bytes 0x08..0x7E only; multiplier must be 16 (pass
	// it opaque, e.g. 16 + a zero parameter, so it stays an IMAD). EXACT: any finite E4M3 byte (subnormals, sign).
	template<bool EXACT>
	__device__ __forceinline__ u32 ScalePair(u32 word, u32 byte_index, u32 multiplier)
	{
		const u32 pair = __byte_perm(word, 0u, 0x4040u | byte_index | ((byte_index + 1u) << 8));
		if constexpr (!EXACT)
		{
			return pair * multiplier + 0x5C005C00u;
		}
		else
		{
			const u32 bits = ((pair << 4) & 0x07F007F0u) | ((pair << 8) & 0x80008000u);
			return MulBf16x2(MulBf16x2(bits, 0x7F007F00u), 0x5C005C00u);
		}
	}
}

'''
_CORE_COPY_CUH = r'''// core/copy.cuh
// Asynchronous copies and L2 cache hints, sm_90a. Shared addresses are u32; completion of the mbarrier forms is
// counted in bytes on the barrier.
// cp.async carries the memory clobber unless named Unfenced (no clobber: ptxas may move ordinary loads / stores across
// the copy).

namespace okc::ptx
{
	// cp.async: src_bytes < 16 zero-fills the rest of the 16 bytes (0: no global read).
	__device__ __forceinline__ void CpAsync16(u32 dst, const void* src, u32 src_bytes)
	{
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(src_bytes) : "memory");
	}

	// 16 zero bytes through the cp.async path (no global read; any_src must be a valid global address).
	__device__ __forceinline__ void CpAsync16ZeroUnfenced(u32 dst, const void* any_src)
	{
		asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;" ::"r"(dst), "l"(any_src));
	}

	// With an L2 cache policy (a createpolicy value).
	__device__ __forceinline__ void CpAsync16Hint(u32 dst, const void* src, u32 src_bytes, u64 policy)
	{
		asm volatile(
			"cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;" ::"r"(dst), "l"(src), "r"(src_bytes), "l"(policy)
			: "memory");
	}

	__device__ __forceinline__ void CpAsync4Unfenced(u32 dst, const void* src)
	{
		asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src));
	}

	__device__ __forceinline__ void CpAsync8Unfenced(u32 dst, const void* src)
	{
		asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" ::"r"(dst), "l"(src));
	}

	__device__ __forceinline__ void CpAsyncCommit()
	{
		asm volatile("cp.async.commit_group;" ::: "memory");
	}

	// Waits until at most PENDING of this thread's committed groups are still in flight.
	template<i32 PENDING>
	__device__ __forceinline__ void CpAsyncWait()
	{
		asm volatile("cp.async.wait_group %0;" ::"n"(PENDING) : "memory");
	}

	// Bulk copies (contiguous, 16-byte aligned, size a multiple of 16).
	__device__ __forceinline__ void BulkLoad(u32 dst, const void* src, u32 bytes, u32 barrier)
	{
		asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src),
			"r"(bytes), "r"(barrier)
			: "memory");
	}

	__device__ __forceinline__ void BulkLoadHint(u32 dst, const void* src, u32 bytes, u32 barrier, u64 policy)
	{
		asm volatile(
			"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst),
			"l"(src), "r"(bytes), "r"(barrier), "l"(policy)
			: "memory");
	}

	// shared -> global, tracked per thread with bulk groups.

	__device__ __forceinline__ void BulkReduceAddF32(f32* dst, u32 src, u32 bytes)
	{
		asm volatile("cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes)
			: "memory");
	}

	__device__ __forceinline__ void BulkCommitWaitAll()
	{
		asm volatile("cp.async.bulk.commit_group;\ncp.async.bulk.wait_group 0;" ::: "memory");
	}

	// Fire-and-forget L2 prefetch of a global range.
	__device__ __forceinline__ void BulkPrefetchL2(const void* src, u32 bytes)
	{
		asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(src), "r"(bytes) : "memory");
	}

	// TMA tensor copies; coordinates innermost first, map is a __grid_constant__ CUtensorMap.
	__device__ __forceinline__ void TmaLoad2d(u32 dst, const CUtensorMap* map, u32 barrier, i32 coord0, i32 coord1)
	{
		asm volatile(
			"cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(dst),
			"l"(map), "r"(coord0), "r"(coord1), "r"(barrier)
			: "memory");
	}

	__device__ __forceinline__ void TmaLoad2dHint(u32 dst, const CUtensorMap* map, u32 barrier, i32 coord0, i32 coord1, u64 policy)
	{
		asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
					 "%3}], [%4], %5;" ::"r"(dst),
			"l"(map), "r"(coord0), "r"(coord1), "r"(barrier), "l"(policy)
			: "memory");
	}

	// Multicast to the CTAs of `mask` (same shared offset and barrier offset in each), with an L2 cache policy.
	__device__ __forceinline__ void TmaLoad2dMulticastHint(
		u32 dst, const CUtensorMap* map, u32 barrier, i32 coord0, i32 coord1, u16 mask, u64 policy)
	{
		asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint"
					 " [%0], [%1, {%2, %3}], [%4], %5, %6;" ::"r"(dst),
			"l"(map), "r"(coord0), "r"(coord1), "r"(barrier), "h"(mask), "l"(policy)
			: "memory");
	}

	__device__ __forceinline__ void TmaLoad3d(u32 dst, const CUtensorMap* map, u32 barrier, i32 coord0, i32 coord1, i32 coord2)
	{
		asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], "
					 "[%2];" ::"r"(dst),
			"l"(map), "r"(barrier), "r"(coord0), "r"(coord1), "r"(coord2)
			: "memory");
	}

	__device__ __forceinline__ void TmaLoad3dHint(u32 dst, const CUtensorMap* map, u32 barrier, i32 coord0, i32 coord1, i32 coord2, u64 policy)
	{
		asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, "
					 "%3, %4}], [%5], %6;" ::"r"(dst),
			"l"(map), "r"(coord0), "r"(coord1), "r"(coord2), "r"(barrier), "l"(policy)
			: "memory");
	}

	__device__ __forceinline__ void PrefetchTensorMapFenced(const CUtensorMap* map)
	{
		asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
	}

	// What createpolicy.fractional gives for L2 evict-first and evict-last at 1.0, as constants: no instruction to issue.
	constexpr u64 L2_POLICY_EVICT_FIRST = 0x12F0000000000000ull, L2_POLICY_EVICT_LAST = 0x14F0000000000000ull;

	// Two f32 in one global store with an L2 cache policy.
	__device__ __forceinline__ void StoreHintF32x2(f32* address, f32 a, f32 b, u64 policy)
	{
		asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1, %2}, %3;" ::"l"(address), "f"(a), "f"(b), "l"(policy) : "memory");
	}

	// L2 cache policies for the *Hint forms. Volatile: ptxas keeps one per call site (Pure: it may CSE / hoist).
	__device__ __forceinline__ u64 EvictFirstPolicy()
	{
		u64 policy;
		asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
		return policy;
	}

	__device__ __forceinline__ u64 EvictFirstPolicyPure()
	{
		u64 policy;
		asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
		return policy;
	}

	__device__ __forceinline__ u64 EvictLastPolicy()
	{
		u64 policy;
		asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(policy));
		return policy;
	}

	// Remote shared-memory stores that complete bytes on the receiving CTA's mbarrier (both addresses from MapShared).
	__device__ __forceinline__ void StAsync(u32 cluster_dst, u32 value, u32 cluster_barrier)
	{
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(cluster_dst), "r"(value),
			"r"(cluster_barrier)
			: "memory");
	}

	__device__ __forceinline__ void StAsync(u32 cluster_dst, uint2 value, u32 cluster_barrier)
	{
		asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];" ::"r"(cluster_dst),
			"r"(value.x), "r"(value.y), "r"(cluster_barrier)
			: "memory");
	}

	__device__ __forceinline__ void StAsync(u32 cluster_dst, float4 value, u32 cluster_barrier)
	{
		asm volatile(
			"st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(cluster_dst),
			"f"(value.x), "f"(value.y), "f"(value.z), "f"(value.w), "r"(cluster_barrier)
			: "memory");
	}

	// Line prefetches (hints: no ordering).
	__device__ __forceinline__ void PrefetchL2(const void* address)
	{
		asm volatile("prefetch.global.L2 [%0];" ::"l"(address));
	}

	// Global stores with an L2 cache policy (for example evict-last, for data the next kernel reads).
	__device__ __forceinline__ void StoreHint(u16* address, u16 value, u64 policy)
	{
		asm volatile("st.global.L2::cache_hint.b16 [%0], %1, %2;" ::"l"(address), "h"(value), "l"(policy) : "memory");
	}

	__device__ __forceinline__ void StoreHint(f32* address, f32 value, u64 policy)
	{
		asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;" ::"l"(address), "f"(value), "l"(policy) : "memory");
	}
}

'''
_CORE_MEMORY_CUH = r'''// core/memory.cuh
// Global-memory loads / stores with explicit cache or ordering semantics, and other single instructions on memory order,
// launch order and special registers, sm_90a.
// The .s32 / .u32 / .b32 spellings of one access are the same instruction; overloads pick the type.

namespace okc::ptx
{
	// Non-coherent (read-only path) loads, volatile: kept in program order relative to each other.

	__device__ __forceinline__ uint4 LoadNcUnfenced(const uint4* address)
	{
		uint4 value;
		asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
			: "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
			: "l"(address));
		return value;
	}

	__device__ __forceinline__ i32 LoadNcUnfenced(const i32* address)
	{
		i32 value;
		asm volatile("ld.global.nc.b32 %0, [%1];" : "=r"(value) : "l"(address));
		return value;
	}

	// GPU-scope acquire loads.
	__device__ __forceinline__ i32 LoadAcquire(const i32* address)
	{
		i32 value;
		asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ u32 LoadAcquire(const u32* address)
	{
		u32 value;
		asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	// GPU-scope relaxed loads / stores (atomic, no ordering).
	__device__ __forceinline__ i32 LoadRelaxed(const i32* address)
	{
		i32 value;
		asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ u32 LoadRelaxed(const u32* address)
	{
		u32 value;
		asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ u64 LoadRelaxed(const u64* address)
	{
		u64 value;
		asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(value) : "l"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ uint4 LoadRelaxed(const uint4* address)
	{
		uint4 value;
		asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];"
			: "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
			: "l"(address)
			: "memory");
		return value;
	}

	// Two consecutive u64 words in one relaxed access (16-B aligned).
	__device__ __forceinline__ ulonglong2 LoadRelaxedV2(const u64* address)
	{
		ulonglong2 value;
		asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(value.x), "=l"(value.y) : "l"(address) : "memory");
		return value;
	}

	// Two consecutive u64 words in one relaxed store (16-B aligned).
	__device__ __forceinline__ void StoreRelaxedV2(u64* address, u64 a, u64 b)
	{
		asm volatile("st.relaxed.gpu.global.v2.b64 [%0], {%1, %2};" ::"l"(address), "l"(a), "l"(b) : "memory");
	}

	// LoadRelaxed(const u32*) with an untyped address operand: NVVM types the asm operand by its pointer type, and
	// that alone can change the surrounding schedule, so the polling loops that use this form keep it.
	__device__ __forceinline__ u32 LoadRelaxedUntyped(const void* address)
	{
		u32 value;
		asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ void StoreRelaxed(u32* address, u32 value)
	{
		asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
	}

	__device__ __forceinline__ void StoreRelaxed(u64* address, u64 value)
	{
		asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(address), "l"(value) : "memory");
	}

	// A relaxed u64 store with an L2 cache-policy hint (createpolicy encodings).
	__device__ __forceinline__ void StoreRelaxedHint(u64* address, u64 value, u64 policy)
	{
		asm volatile("st.relaxed.gpu.global.L2::cache_hint.b64 [%0], %1, %2;" ::"l"(address), "l"(value), "l"(policy) : "memory");
	}

	__device__ __forceinline__ void StoreRelease(u32* address, u32 value)
	{
		asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
	}

	// Atomics returning the old value; the template forms take the addend as an immediate.
	__device__ __forceinline__ i32 AtomicAddAcqRel(i32* address, i32 value)
	{
		i32 old;
		asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(address), "r"(value) : "memory");
		return old;
	}

	template<u32 VALUE>
	__device__ __forceinline__ u32 AtomicAddAcqRel(u32* address)
	{
		u32 old;
		asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(address), "n"(VALUE) : "memory");
		return old;
	}

	template<i32 VALUE>
	__device__ __forceinline__ i32 AtomicAddRelease(i32* address)
	{
		i32 old;
		asm volatile("atom.release.gpu.global.add.s32 %0, [%1], %2;" : "=r"(old) : "l"(address), "n"(VALUE) : "memory");
		return old;
	}

	// Reductions (no return value).
	__device__ __forceinline__ void RedAddRelease(i32* address, i32 value)
	{
		asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(address), "r"(value) : "memory");
	}

	__device__ __forceinline__ void RedAdd(f32* address, f32 value)
	{
		asm volatile("red.global.add.f32 [%0], %1;" ::"l"(address), "f"(value) : "memory");
	}

	__device__ __forceinline__ void RedAdd(f32* address, f32 x, f32 y)
	{
		asm volatile("red.global.add.v2.f32 [%0], {%1, %2};" ::"l"(address), "f"(x), "f"(y) : "memory");
	}

	__device__ __forceinline__ void RedAdd(f32* address, float4 value)
	{
		asm volatile(
			"red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(address), "f"(value.x), "f"(value.y), "f"(value.z), "f"(value.w)
			: "memory");
	}

	// The v4 form from four scalars: a float4 argument built for the call (make_float4) is not always free, it
	// can change the code NVVM generates around the call.
	__device__ __forceinline__ void RedAdd(f32* address, f32 x, f32 y, f32 z, f32 w)
	{
		asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(address), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
	}

	// Fences.
	__device__ __forceinline__ void FenceAcqRelGpu()
	{
		asm volatile("fence.acq_rel.gpu;" ::: "memory");
	}

	__device__ __forceinline__ void MembarCta()
	{
		asm volatile("membar.cta;" ::: "memory");
	}

	// Orders generic-proxy shared accesses before later async-proxy (TMA / bulk / wgmma) accesses.
	__device__ __forceinline__ void FenceProxyAsync()
	{
		asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
	}

	__device__ __forceinline__ void FenceProxyAsyncGlobal()
	{
		asm volatile("fence.proxy.async.global;" ::: "memory");
	}

	// PDL: wait for the predecessor grid (no-op without the launch attribute) / let the successor launch.
	__device__ __forceinline__ void PdlWait()
	{
		asm volatile("griddepcontrol.wait;" ::: "memory");
	}

	__device__ __forceinline__ void PdlLaunchDependents()
	{
		asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
	}

	// Special registers.
	__device__ __forceinline__ u64 GlobalTimer()
	{
		u64 time;
		asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(time));
		return time;
	}

	// threadIdx.x through asm: an opaque value ptxas cannot reason about (no range / uniformity assumptions).
	__device__ __forceinline__ u32 ThreadIdX()
	{
		u32 id;
		asm volatile("mov.u32 %0, %%tid.x;" : "=r"(id));
		return id;
	}
}

'''
_CORE_MMA_CUH = r'''// core/mma.cuh
// Warp-level matrix primitives, sm_90a.
// mma.sync (m16n8k16) updates FP32 accumulators in place and is register-only: plain asm (ptxas schedules it freely).

namespace okc::ptx
{
	__device__ __forceinline__ void LdMatrixX4(u32* fragments, u32 address)
	{
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
			: "=r"(fragments[0]), "=r"(fragments[1]), "=r"(fragments[2]), "=r"(fragments[3])
			: "r"(address)
			: "memory");
	}

	__device__ __forceinline__ void LdMatrixX4Trans(u32* fragments, u32 address)
	{
		asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
			: "=r"(fragments[0]), "=r"(fragments[1]), "=r"(fragments[2]), "=r"(fragments[3])
			: "r"(address)
			: "memory");
	}

	__device__ __forceinline__ void StMatrixX4(u32 address, u32 r0, u32 r1, u32 r2, u32 r3)
	{
		asm volatile(
			"stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(address), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
			: "memory");
	}

	__device__ __forceinline__ void StMatrixX2Trans(u32 address, u32 r0, u32 r1)
	{
		asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(address), "r"(r0), "r"(r1) : "memory");
	}

	// D (4 x f32) += A (4 x bf16x2, row) * B (2 x bf16x2, col).
	__device__ __forceinline__ void MmaBf16(f32* acc, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
	{
		asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
	}

	__device__ __forceinline__ void MmaF16(f32* acc, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1)
	{
		asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
			: "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
			: "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
	}
}

'''
_CORE_SMEM_CUH = r'''// core/smem.cuh
// Shared memory and barrier primitives, sm_90a.
// Addresses are 32-bit shared-window addresses (SharedAddress).
// Cluster addresses come from MapShared.
// Memory wrappers here are asm volatile with a memory clobber; Unfenced means no clobber.

namespace okc::ptx
{
	__device__ __forceinline__ u32 SharedAddress(const void* ptr)
	{
		return static_cast<u32>(__cvta_generic_to_shared(ptr));
	}

	// Named barriers: id 0..15 (0 is __syncthreads), thread count a multiple of 32.
	// The template forms put the id and / or the count into the instruction as immediates.
	__device__ __forceinline__ void NamedBarrierSync(u32 id, u32 threads)
	{
		asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
	}

	template<u32 THREADS>
	__device__ __forceinline__ void NamedBarrierSync(u32 id)
	{
		asm volatile("bar.sync %0, %1;" ::"r"(id), "n"(THREADS) : "memory");
	}

	template<u32 ID, u32 THREADS>
	__device__ __forceinline__ void NamedBarrierSync()
	{
		asm volatile("bar.sync %0, %1;" ::"n"(ID), "n"(THREADS) : "memory");
	}

	__device__ __forceinline__ void NamedBarrierArrive(u32 id, u32 threads)
	{
		asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
	}

	template<u32 ID, u32 THREADS>
	__device__ __forceinline__ void NamedBarrierArrive()
	{
		asm volatile("bar.arrive %0, %1;" ::"n"(ID), "n"(THREADS) : "memory");
	}

	// Cluster identity and address mapping.
	__device__ __forceinline__ u32 ClusterRank()
	{
		u32 rank;
		asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
		return rank;
	}

	__device__ __forceinline__ u32 MapShared(u32 address, u32 rank)
	{
		u32 mapped;
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mapped) : "r"(address), "r"(rank));
		return mapped;
	}

	// Cluster barrier halves and the combined forms.
	__device__ __forceinline__ void ClusterArriveRelaxed()
	{
		asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void ClusterArriveRelease()
	{
		asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void ClusterWait()
	{
		asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void ClusterWaitAcquire()
	{
		asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
	}

	// Local shared memory through asm: keeps the access in program order (volatile) where a plain C++ access
	// would be scheduled freely.
	__device__ __forceinline__ void StoreSharedF32(u32 address, f32 value)
	{
		asm volatile("st.shared.f32 [%0], %1;" ::"r"(address), "f"(value) : "memory");
	}

	__device__ __forceinline__ uint2 LoadSharedV2Unfenced(u32 address)
	{
		uint2 value;
		asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(value.x), "=r"(value.y) : "r"(address));
		return value;
	}

	__device__ __forceinline__ uint4 LoadSharedV4Unfenced(u32 address)
	{
		uint4 value;
		asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
			: "=r"(value.x), "=r"(value.y), "=r"(value.z), "=r"(value.w)
			: "r"(address));
		return value;
	}

	// The same load into four consecutive elements of a register array (e.g. one half of an 8-word fragment).
	__device__ __forceinline__ void LoadSharedV4Unfenced(u32* values, u32 address)
	{
		asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];"
			: "=r"(values[0]), "=r"(values[1]), "=r"(values[2]), "=r"(values[3])
			: "r"(address));
	}

	// ld / st .volatile: re-read on every poll (tag handshakes between warps of one CTA).
	__device__ __forceinline__ u64 LoadVolatileShared(u32 address)
	{
		u64 value;
		asm volatile("ld.volatile.shared.u64 %0, [%1];" : "=l"(value) : "r"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ void StoreVolatileShared(u32 address, u64 value)
	{
		asm volatile("st.volatile.shared.u64 [%0], %1;" ::"r"(address), "l"(value) : "memory");
	}
}

'''
_CORE_WARP_CUH = r'''// core/warp.cuh
// Warp-level reductions and warpgroup register reconfiguration, sm_90a.

namespace okc::ptx
{
	// Reductions over the 4 lanes of an aligned quad / the 8 lanes of an aligned octet (mma.sync row groups).
	__device__ __forceinline__ f32 QuadMax(f32 v)
	{
		v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
		v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
		return v;
	}

	__device__ __forceinline__ f32 QuadSum(f32 v)
	{
		v += __shfl_xor_sync(0xffffffffu, v, 1);
		v += __shfl_xor_sync(0xffffffffu, v, 2);
		return v;
	}

	__device__ __forceinline__ f32 OctSum(f32 v)
	{
		v += __shfl_xor_sync(0xffffffffu, v, 1);
		v += __shfl_xor_sync(0xffffffffu, v, 2);
		v += __shfl_xor_sync(0xffffffffu, v, 4);
		return v;
	}

	// Sum over the whole warp (every lane gets it).
	__device__ __forceinline__ f32 WarpSum(f32 v)
	{
#pragma unroll
		for (i32 offset = 16; offset > 0; offset >>= 1)
		{
			v += __shfl_xor_sync(0xffffffffu, v, offset);
		}
		return v;
	}

	// Running sum over the warp's lanes: lane l gets the sum of lanes 0 .. l.
	__device__ __forceinline__ i32 LanePrefixSum(i32 v, i32 lane)
	{
#pragma unroll
		for (i32 offset = 1; offset < 32; offset <<= 1)
		{
			const i32 lower = __shfl_up_sync(0xffffffffu, v, offset);
			if (lane >= offset)
			{
				v += lower;
			}
		}
		return v;
	}

	// setmaxnreg: the warpgroup's per-thread register budget (multiple of 8, 24..256). Warp-specialized kernels
	// shrink producers and grow consumers.
	template<u32 REGISTERS>
	__device__ __forceinline__ void SetMaxNRegInc()
	{
		asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(REGISTERS));
	}

	template<u32 REGISTERS>
	__device__ __forceinline__ void SetMaxNRegDec()
	{
		asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(REGISTERS));
	}

	// 32 x 32 bit transpose over the lanes of a warp (bit j of lane i <-> bit i of lane j) by recursive off-diagonal block
	// swaps: 5 shuffle rounds instead of 32 ballots, for one-shot code from a cold instruction cache.
	__device__ __forceinline__ u32 WarpBitTranspose(u32 value, i32 lane)
	{
		u32 low_mask = 0x0000FFFFu;
#pragma unroll
		for (i32 j = 16; j > 0; j >>= 1, low_mask ^= low_mask << j)
		{
			const u32 other = __shfl_xor_sync(0xffffffffu, value, j);
			value = (lane & j) ? ((value & ~low_mask) | ((other >> j) & low_mask)) : ((value & low_mask) | ((other << j) & ~low_mask));
		}
		return value;
	}
}

'''
_CORE_TRACE_HANDLE_CUH = r'''// core/trace_handle.cuh
// The kernels' and launchers' trace parameters: empty types, nothing is recorded and no code reads them.

namespace okc
{
	template<i32 LANES>
	struct TraceHandle
	{
		static constexpr u32 num_lanes = static_cast<u32>(LANES);
	};

	struct TraceNone
	{
	};

	template<i32 LANES>
	using TraceRef = TraceNone;
}

#define OKC_TRACE_REF() okc::TraceNone{}

'''
_ATTENTION_ATTENTION_COMMON_CUH = r'''// attention/attention_common.cuh
// The fused per-token steps shared by the attention kernels (decode / verify attention on mma.sync, wgmma, 16 q / 2 kv
// heads, head dim 64): the qkv row layout and its loads, q / new-key rmsnorm + RoPE, the new token's e4m3 cache write,
// the KV gather, code-space P and the rmsnorm * sigmoid(gate) finalize.
//
// Terms used by all the attention kernels:
//   tile:   64 consecutive keys, the unit of a gather and of one QK / PV step. K and V tiles in shared memory have
//           128-B rows (both KV heads of a key); 16-B chunk c of row r sits at c ^ (r & 7), the 128-B swizzle.
//   o, l:   a row's softmax numerator (sum of P V) and denominator (sum of P). The output is o / l.
//   g:      in fragment comments, the thread's quad (lane >> 2): it holds accumulator rows g and g + 8.
//   online softmax: P is computed tile by tile relative to a running row max in log2 units; when the max rises, o and l
//           are rescaled.
//   absolute frame: o * 2^m, l * 2^m with m the row's max in log2 units, or in a code-space kernel its offset (clamped
//           to 126). QK-norm bounds the logits, so partials of different keys merge by plain addition, without
//           exchanging their maxima.
//   code-space P: P written straight as FP8 E4M3 codes, without exp2. With z = s * scale - offset in log2 units,
//           code = 56 + 8 z is the e4m3 code of 2^z at integer z >= -6 and linear in between (mantissa = 8 frac(z), so
//           +0..6.1% over 2^z, the same for o and for l within a share). Below code 8 the codes are subnormal, linear to
//           code 0 at z = -7. One HFMA2 per two f16 scores computes
//           v = s * (8 scale) + (1080 - 8 offset): values in [1024, 2048) are the integers 1024 + code (ulp 1), so the
//           HFMA2's own rounding rounds the code and the low byte of v is the code. Scores below code 0 clamp to it
//           (P = 0); codes above 126 raise the offset. The offset is a multiple of 1/8, so the f16 bias is exact.
//   ones rows: 8 extra V^T rows of e4m3 1.0 in the PV wgmma: its columns 64..71 are the row sums of the codes, so l
//           matches exactly what was multiplied.
//
// Hardware names in these comments:
//   HFMA2:  the SM's paired FP16 fused multiply-add, one instruction on a pair of halves. F2FP: packs two values into
//           a pair of narrower ones.
//   MUFU:   the SM's multi-function unit, a slow shared path that serves exp2, rcp and sqrt.
//   IMAD.HI: the high 32 bits of an integer multiply, one instruction.
//   TMA:    the tensor memory accelerator, the hardware behind bulk cp.async copies and mbarrier arrivals.
//   USETMAXREG.TRY_ALLOC: what setmaxnreg.inc spins on until the warpgroup's registers are free.
//   issue-bound: the code's speed is limited by the rate the SM issues instructions, not by memory.

namespace attention
{
	namespace ptx = okc::ptx;

	// qkv row of one token: q 16x64 | k 2x64 | v 2x64 | gate 16x64
	constexpr i32 QKV_ROW = 36 * 64;
	constexpr i32 QKV_K = 1024;
	constexpr i32 QKV_V = 1152;
	constexpr i32 QKV_GATE = 1280;
	constexpr f32 MAX_INIT = -1e30f;
	constexpr f32 LOG2_E = 1.4426950408889634f;
	// Four e4m3 bytes of 1.0: the ones rows of V^T, whose PV columns give the row sums of P.
	constexpr u32 E4M3_ONES = 0x38383838u;
	// lazy online softmax: the running max is only raised when a score passes it by more than this (log2 units)
	constexpr f32 LAZY_MAX_SLACK = 6.f;

	// 8 / 2 consecutive qkv values as bf16 (uint4 / u32). A bf16 row is never written by these kernels: read-only
	// (non-coherent) loads.
	// An fp32 row (a preceding kernel writes a projection's sums) is read through L2 and rounded to bf16 here, as
	// SGLang's bf16 qkv output.
	__device__ __forceinline__ uint4 LoadQkv8(const __nv_bfloat16* address)
	{
		return __ldg(reinterpret_cast<const uint4*>(address));
	}

	__device__ __forceinline__ uint4 LoadQkv8(const f32* address)
	{
		const float4 lo = __ldcg(reinterpret_cast<const float4*>(address));
		const float4 hi = __ldcg(reinterpret_cast<const float4*>(address) + 1);
		return make_uint4(ptx::PackBf16(lo.x, lo.y), ptx::PackBf16(lo.z, lo.w), ptx::PackBf16(hi.x, hi.y), ptx::PackBf16(hi.z, hi.w));
	}

	__device__ __forceinline__ u32 LoadQkv2(const __nv_bfloat16* address)
	{
		return __ldg(reinterpret_cast<const unsigned int*>(address));
	}

	__device__ __forceinline__ u32 LoadQkv2(const f32* address)
	{
		const float2 pair = __ldcg(reinterpret_cast<const float2*>(address));
		return ptx::PackBf16(pair.x, pair.y);
	}

	// Bytes from a shared-window address up to the next 1024-B boundary, the 128-B swizzle's pattern: a kernel's layout base
	// (the layouts' ALLOC holds the 1024 B of slack).
	__device__ __forceinline__ u32 PadTo1024(u32 shared_address)
	{
		return (1024u - (shared_address & 1023u)) & 1023u;
	}

	// KV gather; EVICT_FIRST tags the lines L2 evict_first, so a burst of consumed (clean) cache rows is replaced
	// before the L2's other, possibly dirty, lines: fewer write-backs when the L2 is full of dirty data.
	template<bool EVICT_FIRST>
	__device__ __forceinline__ void CpAsync16Gather(u32 dst, const void* src, u32 src_bytes)
	{
		if constexpr (EVICT_FIRST)
		{
			ptx::CpAsync16Hint(dst, src, src_bytes, ptx::EvictFirstPolicyPure());
		}
		else
		{
			ptx::CpAsync16(dst, src, src_bytes);
		}
	}

	// cp.async.wait_group whose pending count folds to a constant in an unrolled loop.
	template<i32 MAX_PENDING>
	__device__ __forceinline__ void CpAsyncWaitPending(i32 pending)
	{
		if constexpr (MAX_PENDING == 0)
		{
			ptx::CpAsyncWait<0>();
		}
		else if (pending == MAX_PENDING)
		{
			ptx::CpAsyncWait<MAX_PENDING>();
		}
		else
		{
			CpAsyncWaitPending<MAX_PENDING - 1>(pending);
		}
	}

	// A branch on every index value: ptxas must issue all index loads before the gathers that follow (it reorders
	// independent loads freely and interleaved them otherwise, adding dependent round trips).
	template<i32 OUTER, i32 INNER>
	__device__ __forceinline__ void IndexBarrier(const i32 (&values)[OUTER][INNER])
	{
		i32 any = 0;
#pragma unroll
		for (i32 i = 0; i < OUTER; ++i)
		{
#pragma unroll
			for (i32 k = 0; k < INNER; ++k)
			{
				any |= values[i][k];
			}
		}

		if (any == 0x7fffffff)
		{
			ptx::MembarCta();
		}
	}

	// Code-space P helpers (see the terms above): QK^T accumulates in f16, scores map to codes.
	__device__ __forceinline__ __half2 AsHalf2(u32 bits)
	{
		return *reinterpret_cast<const __half2*>(&bits);
	}

	__device__ __forceinline__ u32 AsU32(__half2 pair)
	{
		return *reinterpret_cast<const u32*>(&pair);
	}

	// Code-space offset for a max m (log2 units) of the caller's first tile, per CTA share, not the row's: a multiple of
	// 1/8 mapping m to 2^(6 - CODE_HEADROOM) = 2^8 (code 120), FA3's place for the row max. A later tile may pass m by 0.75
	// log2 units before code 126 (the largest finite e4m3) raises the offset, and keys about 15 log2 units below m get
	// code 0. An all-masked tile (-inf) gets 0: its codes are all 0 and its absolute-frame factor 1.
	constexpr f32 CODE_HEADROOM = -2.f; // the max sits near the top of the range: the floor stays far below it, and later tiles rescale more often
	__device__ __forceinline__ f32 CodeOffset(f32 row_max)
	{
		return (row_max == -INFINITY) ? 0.f : ceilf(8.f * (row_max - 6.f)) * 0.125f + CODE_HEADROOM;
	}

	// f16 -inf in the score halves selected by mask.
	__device__ __forceinline__ u32 MaskScoreF16(u32 score, u32 mask)
	{
		return (score & ~mask) | (0xfc00fc00u & mask);
	}

	// Row maxima (log2 units, quad-reduced) of rows g and g + 8 of an m64n64 tile's f16 scores (wgmma fragment).
	__device__ __forceinline__ void RowMax(const u32 (&score)[16], f32 scale_log2, f32& max_lo, f32& max_hi)
	{
		__half2 lo_pair = AsHalf2(score[0]);
		__half2 hi_pair = AsHalf2(score[1]);
#pragma unroll
		for (i32 n_tile = 1; n_tile < 8; ++n_tile)
		{
			lo_pair = __hmax2(lo_pair, AsHalf2(score[2 * n_tile]));
			hi_pair = __hmax2(hi_pair, AsHalf2(score[2 * n_tile + 1]));
		}
		const f32 lane_lo = fmaxf(__low2float(lo_pair), __high2float(lo_pair));
		const f32 lane_hi = fmaxf(__low2float(hi_pair), __high2float(hi_pair));
		max_lo = ptx::QuadMax(lane_lo) * scale_log2;
		max_hi = ptx::QuadMax(lane_hi) * scale_log2;
	}

	// The scores' f16 code-space values (low byte = e4m3 code of P) for row offsets offset_lo / offset_hi.
	__device__ __forceinline__ void Codes(const u32 (&score)[16], __half2 slope, f32 offset_lo, f32 offset_hi, u32 (&codes)[16])
	{
		const __half2 bias_lo = __float2half2_rn(1080.f - 8.f * offset_lo);
		const __half2 bias_hi = __float2half2_rn(1080.f - 8.f * offset_hi);
		const __half2 floor1024 = AsHalf2(0x64006400u);
#pragma unroll
		for (i32 n_tile = 0; n_tile < 8; ++n_tile)
		{
			codes[2 * n_tile] = AsU32(__hmax2(__hfma2(AsHalf2(score[2 * n_tile]), slope, bias_lo), floor1024));
			codes[2 * n_tile + 1] = AsU32(__hmax2(__hfma2(AsHalf2(score[2 * n_tile + 1]), slope, bias_hi), floor1024));
		}
	}

	// Any code of the warp's tile above 126 (v > 1150 = 0x647e, code 127 is NaN; v >= 1024 > 0, so the f16 bits order as integers): the
	// row offsets must rise (and the state be rescaled) before the codes are used. Warp-uniform.
	__device__ __forceinline__ bool CodesOverflow(const u32 (&codes)[16])
	{
		__half2 top = AsHalf2(codes[0]);
#pragma unroll
		for (i32 i = 1; i < 16; ++i)
		{
			top = __hmax2(top, AsHalf2(codes[i]));
		}
		const u32 top_bits = AsU32(top);
		return __any_sync(0xffffffffu, ((top_bits & 0xffffu) > 0x647eu) || ((top_bits >> 16) > 0x647eu));
	}

	// Score mask of a warp's tile: keys tile_base + 8 n_tile + 2 quad_lane + {0, 1} outside token_keys(token_lo + half) = (first, last)
	// (token token_lo + half on score[2 n_tile + half]) become f16 -inf.
	template<class TokenKeys>
	__device__ __forceinline__ void MaskKeysOutside(u32 (&score)[16], i32 tile_base, i32 quad_lane, i32 token_lo, TokenKeys token_keys)
	{
#pragma unroll
		for (i32 half = 0; half < 2; ++half)
		{
			const int2 keys = token_keys(token_lo + half);
#pragma unroll
			for (i32 n_tile = 0; n_tile < 8; ++n_tile)
			{
				const i32 pos = tile_base + 8 * n_tile + 2 * quad_lane;
				const u32 mask = ((pos < keys.x || pos > keys.y) ? 0x0000ffffu : 0u)
					| ((pos + 1 < keys.x || pos + 1 > keys.y) ? 0xffff0000u : 0u);
				score[2 * n_tile + half] = MaskScoreF16(score[2 * n_tile + half], mask);
			}
		}
	}

	// A fragments of the two 32-key k-steps of an FP8 RS wgmma: the f16 low bytes (codes) of keys 2 quad_lane, 2 quad_lane + 1 of two
	// n-tiles per register.
	__device__ __forceinline__ void CodeFragments(const u32 (&codes)[16], u32 (&fragments)[2][4])
	{
#pragma unroll
		for (i32 k = 0; k < 2; ++k)
		{
			fragments[k][0] = ptx::Permute(codes[8 * k + 0], codes[8 * k + 2], 0x6420u);
			fragments[k][1] = ptx::Permute(codes[8 * k + 1], codes[8 * k + 3], 0x6420u);
			fragments[k][2] = ptx::Permute(codes[8 * k + 4], codes[8 * k + 6], 0x6420u);
			fragments[k][3] = ptx::Permute(codes[8 * k + 5], codes[8 * k + 7], 0x6420u);
		}
	}

	__device__ __forceinline__ void Bf16x8ToF32(const uint4& word, f32* dims)
	{
		const __nv_bfloat162* halves = reinterpret_cast<const __nv_bfloat162*>(&word);
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float2 pair = __bfloat1622float2(halves[i]);
			dims[2 * i] = pair.x;
			dims[2 * i + 1] = pair.y;
		}
	}

	// (cos, sin) of the FP32 RoPE angle pos * inv_freq, reduced mod 2 pi by Cody-Waite (3-part 2 pi,
	// exact products for |k| < 2^19), then the hardware sin / cos on [-pi, pi].
	__device__ __forceinline__ float2 RopeCosSin(f32 pos, f32 inv_freq)
	{
		const f32 angle = __fmul_rn(pos, inv_freq);
		const f32 turns = rintf(angle * 0.15915493667125702f);
		f32 reduced = fmaf(-turns, 6.25f, angle);
		reduced = fmaf(-turns, 0.03318530693650246f, reduced);
		reduced = fmaf(-turns, 2.430837753308879e-10f, reduced);
		f32 sine;
		f32 cosine;
		__sincosf(reduced, &sine, &cosine);
		return make_float2(cosine, sine);
	}

	// RoPE on 8 dims (4 pairs) from their (cos, sin).
	__device__ __forceinline__ void RopeFromTable(f32* dims, const float2* table)
	{
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float2 cos_sin = table[i];
			const f32 even = dims[2 * i];
			const f32 odd = dims[2 * i + 1];
			dims[2 * i] = even * cos_sin.x - odd * cos_sin.y;
			dims[2 * i + 1] = even * cos_sin.y + odd * cos_sin.x;
		}
	}

	// RoPE on dims 8 p .. 8 p + 7 (pairs 4 p + i) at position pos.
	__device__ __forceinline__ void Rope8(f32* dims, f32 pos, const f32* inv_freq)
	{
		float2 table[4];
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			table[i] = RopeCosSin(pos, inv_freq[i]);
		}
		RopeFromTable(dims, table);
	}

	__device__ __forceinline__ f32 Sigmoid(f32 logit)
	{
		return __fdividef(1.f, 1.f + __expf(-logit));
	}

	// rmsnorm factor of a 64-dim head spread over 8 consecutive lanes (8 dims each). Every lane of the warp calls it
	// (shuffles).
	__device__ __forceinline__ f32 RmsScale8(const f32* dims)
	{
		f32 sum_squares = 0.f;
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			sum_squares += dims[i] * dims[i];
		}
		sum_squares = ptx::OctSum(sum_squares);
		return rsqrtf(sum_squares * (1.f / 64.f) + 1e-5f);
	}

	// A lane's 8 q (or new-key) dims: bf16 -> rmsnorm -> RoPE (`rope(x)`, a no-op on full layers), in place.
	template<class Rope>
	__device__ __forceinline__ void NormRope8(const uint4& raw, f32* dims, Rope rope)
	{
		Bf16x8ToF32(raw, dims);
		const f32 rms_scale = RmsScale8(dims);
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			dims[i] *= rms_scale;
		}
		rope(dims);
	}

	__device__ __forceinline__ uint2 PackE4m3x8(const f32* dims)
	{
		return make_uint2(ptx::PackE4m3x4(dims[0], dims[1], dims[2], dims[3]), ptx::PackE4m3x4(dims[4], dims[5], dims[6], dims[7]));
	}

	// The new token's 8 dims of k (is_key: rmsnorm + RoPE) or v as the cache's e4m3 (x / scale). Every lane of the warp
	// calls it (the rmsnorm shuffles); is_key is uniform over each 8-lane group. x * (1 / scale) rounds like x / scale
	// for power-of-two cache scales; for any other scale it may differ by one f32 ulp before the e4m3 rounding.
	template<class Rope>
	__device__ __forceinline__ uint2 NewKvE4m3x8(const uint4& raw, bool is_key, f32 scale, Rope rope)
	{
		f32 dims[8];
		Bf16x8ToF32(raw, dims);
		const f32 rms_scale = RmsScale8(dims);
		if (is_key)
		{
#pragma unroll
			for (i32 i = 0; i < 8; ++i)
			{
				dims[i] *= rms_scale;
			}
			rope(dims);
		}
		const f32 inv_scale = __frcp_rn(scale);
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			dims[i] *= inv_scale;
		}
		return PackE4m3x8(dims);
	}

	// The new token's 8 e4m3 bytes (kv head kv_head, dims 8 part ..) to its cache row and to row tile_row of a K or V
	// tile in shared memory (128-B rows, 16-B chunk c at c ^ (row & 7)), so the tile needs no gather of that row.
	__device__ __forceinline__ void StoreNewKv(uint2 packed, u8* cache, i64 cache_row, i32 kv_head, i32 part, u8* tile, i32 tile_row)
	{
		*reinterpret_cast<uint2*>(cache + cache_row * 128 + kv_head * 64 + part * 8) = packed;
		const i32 chunk = kv_head * 4 + (part >> 1);
		*reinterpret_cast<uint2*>(tile + tile_row * 128 + ((chunk ^ (tile_row & 7)) << 4) + (part & 1) * 8) = packed;
	}

	// Finalize of one head row spread over a warp (lane: dims 2 lane, 2 lane + 1): y * normalizer (the softmax normalization),
	// rmsnorm, * sigmoid(gate); returns the lane's two outputs as bf16x2.
	__device__ __forceinline__ u32 GatedRmsNorm2(f32 out_even, f32 out_odd, f32 normalizer, u32 gate_word)
	{
		out_even *= normalizer;
		out_odd *= normalizer;
		f32 sum_squares = out_even * out_even + out_odd * out_odd;
#pragma unroll
		for (i32 offset = 1; offset < 32; offset <<= 1)
		{
			sum_squares += __shfl_xor_sync(0xffffffffu, sum_squares, offset);
		}
		const f32 rms_scale = rsqrtf(sum_squares * (1.f / 64.f) + 1e-5f);
		const float2 gate = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gate_word));
		return ptx::PackBf16(out_even * rms_scale * Sigmoid(gate.x), out_odd * rms_scale * Sigmoid(gate.y));
	}

	// Decode (q_len 1) on mma.sync m16n8k16, block diagonal over the two KV heads (self-gather and cluster decode):

	// q of head thread >> 3, dims 8 (thread & 7) ..: rmsnorm (+ RoPE) -> f16 [16 heads][64] at q_smem.
	template<class Rope>
	__device__ __forceinline__ void StageQF16(u8* q_smem, i32 thread, const uint4& raw, Rope rope)
	{
		f32 dims[8];
		NormRope8(raw, dims, rope);
		const uint4 packed =
			make_uint4(ptx::PackF16(dims[0], dims[1]), ptx::PackF16(dims[2], dims[3]), ptx::PackF16(dims[4], dims[5]), ptx::PackF16(dims[6], dims[7]));
		*reinterpret_cast<uint4*>(q_smem + (thread >> 3) * 128 + (thread & 7) * 16) = packed;
	}

	// Q A-fragments (block diagonal): logical k (2q, 2q + 1) <-> dims (4q, 4q + 1), (8 + 2q, 9 + 2q) <-> (4q + 2, 4q + 3);
	// q_lo: rows g = heads 0-7 (KV head 0's dims), q_hi: rows g + 8 = heads 8-15 (KV head 1's), per 16-dim chunk.
	__device__ __forceinline__ void LoadQFragments(const u8* q_smem, i32 quad, i32 quad_lane, u32 (&q_lo)[4][2], u32 (&q_hi)[4][2])
	{
#pragma unroll
		for (i32 chunk = 0; chunk < 4; ++chunk)
		{
			const uint2 words_lo = *reinterpret_cast<const uint2*>(q_smem + quad * 128 + (16 * chunk + 4 * quad_lane) * 2);
			const uint2 words_hi = *reinterpret_cast<const uint2*>(q_smem + (8 + quad) * 128 + (16 * chunk + 4 * quad_lane) * 2);
			q_lo[chunk][0] = words_lo.x;
			q_lo[chunk][1] = words_lo.y;
			q_hi[chunk][0] = words_hi.x;
			q_hi[chunk][1] = words_hi.y;
		}
	}

	// O += P V over a warp's 16 keys (rows first_row .. first_row + 15 of the e4m3 V tile at v_tile, 128-B rows, swizzled):
	// P rows g x KV head 0 dims (p_lo0, p_lo2: keys 2 quad_lane.., 8 + 2 quad_lane..), rows g + 8 x KV head 1 dims (p_hi1, p_hi3); V e4m3 ->
	// f16 after ldmatrix.trans + prmt. The thread holds dims 16 j + 4 quad_lane + {0..3} of rows g (o[8j], o[8j+4], o[8j+1],
	// o[8j+5]) and g + 8 (o[8j+2], o[8j+6], o[8j+3], o[8j+7]).
	__device__ __forceinline__ void PvMmaF16(f32* acc, u32 v_tile, i32 first_row, i32 lane, u32 p_lo0, u32 p_lo2, u32 p_hi1, u32 p_hi3)
	{
#pragma unroll
		for (i32 j = 0; j < 4; ++j)
		{
			u32 words[4];
			const i32 matrix = lane >> 3;
			const i32 row = first_row + 8 * (matrix & 1) + (lane & 7);
			const i32 chunk = j + 4 * (matrix >> 1);
			ptx::LdMatrixX4Trans(words, v_tile + row * 128 + ((chunk ^ (row & 7)) << 4));
			u32 even[4];
			u32 odd[4];
#pragma unroll
			for (i32 k = 0; k < 4; ++k)
			{
				ptx::E4m3x4ToF16(ptx::Permute(words[k], 0x3120), even[k], odd[k]);
			}
			ptx::MmaF16(acc + 8 * j, p_lo0, 0u, p_lo2, 0u, even[0], even[1]);
			ptx::MmaF16(acc + 8 * j, 0u, p_hi1, 0u, p_hi3, even[2], even[3]);
			ptx::MmaF16(acc + 8 * j + 4, p_lo0, 0u, p_lo2, 0u, odd[0], odd[1]);
			ptx::MmaF16(acc + 8 * j + 4, 0u, p_hi1, 0u, p_hi3, odd[2], odd[3]);
		}
	}
}

'''
_CORE_MBARRIER_CUH = r'''// core/mbarrier.cuh
// mbarrier primitives, sm_90a: init, arrivals, try_wait probes and the wait loops built from them. Barrier arguments are
// shared-window addresses (u32).
//
// Wait forms (not interchangeable: ptxas schedules each differently, so a kernel's code depends on the form it uses):
//   MbarWait                     unbounded, the whole retry loop inside one asm block (branch in PTX, no C++ loop)
//   MbarWaitCluster              the same with acquire.cluster semantics
//   MbarTryWait*                 one probe returning bool; callers write their own loop, bounded or not
//   MbarWaitSuspend              unbounded C++ loop over the suspend-hinted probe (warps off the critical path)
//   MbarWaitSpin                 unbounded C++ loop over the plain probe (consumers on the critical path)
// The *Cluster forms use acquire.cluster semantics (data written by another CTA of the cluster).

namespace okc::ptx
{
	__device__ __forceinline__ void MbarInit(u32 barrier, u32 count)
	{
		asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(barrier), "r"(count) : "memory");
	}

	// Makes barrier initializations visible to the async proxy and to the other CTAs of the cluster.
	__device__ __forceinline__ void FenceMbarrierInit()
	{
		asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
	}

	__device__ __forceinline__ void MbarArrive(u32 barrier)
	{
		asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(barrier) : "memory");
	}

	// The same with the default release.cta semantics (orders only this CTA's accesses before the arrival).
	__device__ __forceinline__ void MbarArriveRemoteCta(u32 cluster_barrier)
	{
		asm volatile("mbarrier.arrive.shared::cluster.b64 _, [%0];" ::"r"(cluster_barrier) : "memory");
	}

	__device__ __forceinline__ void MbarArriveExpectTx(u32 barrier, u32 bytes)
	{
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier), "r"(bytes) : "memory");
	}

	// One arrival once all of this thread's earlier cp.async copies have landed (noinc: counted in the init count).
	__device__ __forceinline__ void CpAsyncMbarArrive(u32 barrier)
	{
		asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(barrier) : "memory");
	}

	__device__ __forceinline__ bool MbarTryWait(u32 barrier, u32 parity)
	{
		u32 done;
		asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}"
			: "=r"(done)
			: "r"(barrier), "r"(parity)
			: "memory");
		return done != 0;
	}

	// suspend_ns: time hint; the warp sleeps in hardware (frees issue slots) until the phase completes or the hint
	// expires.
	__device__ __forceinline__ bool MbarTryWaitSuspend(u32 barrier, u32 parity, u32 suspend_ns)
	{
		u32 done;
		asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\nselp.u32 %0, 1, 0, p;\n}"
			: "=r"(done)
			: "r"(barrier), "r"(parity), "r"(suspend_ns)
			: "memory");
		return done != 0;
	}

	// Unbounded: the retry branch lives inside the asm block. Only for hand-offs whose producer always arrives.
	__device__ __forceinline__ void MbarWait(u32 barrier, u32 parity)
	{
		asm volatile(
			"{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}" ::"r"(barrier),
			"r"(parity)
			: "memory");
	}

	__device__ __forceinline__ void MbarWaitCluster(u32 barrier, u32 parity)
	{
		asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
					 "@!p bra WAIT_%=;\n}" ::"r"(barrier),
			"r"(parity)
			: "memory");
	}

	__device__ __forceinline__ void MbarWaitSuspend(u32 barrier, u32 parity, u32 suspend_ns)
	{
		while (!MbarTryWaitSuspend(barrier, parity, suspend_ns))
		{
		}
	}

	// Unbounded C++ loop over the plain probe (no suspend hint): for consumers on the critical path that must see a
	// completed phase at once.
	__device__ __forceinline__ void MbarWaitSpin(u32 barrier, u32 parity)
	{
		while (!MbarTryWait(barrier, parity))
		{
		}
	}

	// Generic-pointer overloads: they convert.
	__device__ __forceinline__ void MbarInit(u64* barrier, u32 count)
	{
		MbarInit(SharedAddress(barrier), count);
	}

	__device__ __forceinline__ void MbarArrive(u64* barrier)
	{
		MbarArrive(SharedAddress(barrier));
	}

	__device__ __forceinline__ void MbarArriveExpectTx(u64* barrier, u32 bytes)
	{
		MbarArriveExpectTx(SharedAddress(barrier), bytes);
	}

	__device__ __forceinline__ bool MbarTryWait(u64* barrier, u32 parity)
	{
		return MbarTryWait(SharedAddress(barrier), parity);
	}

	__device__ __forceinline__ void MbarWait(u64* barrier, u32 parity)
	{
		MbarWait(SharedAddress(barrier), parity);
	}
}

'''
_CORE_FATAL_H = r'''// core/fatal.h
// Host fatal-error macros: they abort the process.
// OKC_FATAL prints its arguments as source text (error paths only, a formatter isn't worth its code).

#include <cstdio>
#include <cstdlib>

#define OKC_FATAL(...)                                                                                                 \
	do                                                                                                                 \
	{                                                                                                                  \
		std::fprintf(stderr, "fatal: %s at %s:%d\n", #__VA_ARGS__, __FILE__, __LINE__);                                 \
		std::abort();                                                                                                  \
	} while (0)

#define OKC_CUDA_CHECK(call)                                                                                           \
	do                                                                                                                 \
	{                                                                                                                  \
		const cudaError_t okc_status_ = (call);                                                                        \
		if (okc_status_ != cudaSuccess)                                                                                \
		{                                                                                                              \
			std::fprintf(stderr, "fatal: %s: %s at %s:%d\n", #call, cudaGetErrorString(okc_status_), __FILE__, __LINE__); \
			std::abort();                                                                                              \
		}                                                                                                              \
	} while (0)

'''
_CORE_LAUNCH_H = r'''// core/launch.h
// Host-side kernel launches through cudaLaunchKernelEx, plus the once-per-kernel function attributes. One place for the
// launch attributes, so every kernel launches the same way.
//   okc::Launch(Kernel, okc::LaunchSpec{ grid, block, smem, stream, true }, args...);
//   okc::Launch<Kernel>(okc::LaunchSpec{ ... }, args...);   // also sets the kernel's function attributes

namespace okc
{
	struct LaunchSpec
	{
		dim3 grid;
		dim3 block;
		u64 smem = 0;
		cudaStream_t stream = nullptr;
		bool pdl = false;           // cudaLaunchAttributeProgrammaticStreamSerialization: the kernel orders itself with
									// griddepcontrol.wait
		dim3 cluster = { 1, 1, 1 }; // CTAs per cluster (attribute only when more than 1; a u32 is a cluster along x)
		bool cooperative = false;   // cudaLaunchAttributeCooperative: the whole grid is co-resident (grid barriers)
	};

	// The arguments convert to the kernel's parameter types (e.g. non-const buffers into const pointer parameters).
	template<class... Params, class... Args>
	cudaError_t Launch(void (*kernel)(Params...), const LaunchSpec& spec, Args... args)
	{
		cudaLaunchConfig_t config = {};
		config.gridDim = spec.grid;
		config.blockDim = spec.block;
		config.dynamicSmemBytes = spec.smem;
		config.stream = spec.stream;
		cudaLaunchAttribute attributes[3];
		u32 count = 0;
		if (spec.pdl)
		{
			attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
			attributes[count].val.programmaticStreamSerializationAllowed = 1;
			++count;
		}

		if (spec.cluster.x * spec.cluster.y * spec.cluster.z > 1)
		{
			attributes[count].id = cudaLaunchAttributeClusterDimension;
			attributes[count].val.clusterDim.x = spec.cluster.x;
			attributes[count].val.clusterDim.y = spec.cluster.y;
			attributes[count].val.clusterDim.z = spec.cluster.z;
			++count;
		}

		if (spec.cooperative)
		{
			attributes[count].id = cudaLaunchAttributeCooperative;
			attributes[count].val.cooperative = 1;
			++count;
		}

		config.attrs = attributes;
		config.numAttrs = count;
		return cudaLaunchKernelEx(&config, kernel, static_cast<Params>(args)...);
	}

	// cudaFuncAttributeMaxDynamicSharedMemorySize, set only when a launch needs more than any earlier one of this
	// kernel (one host thread launches; the setting is per device and one device is used). 48 KB is the limit without
	// the attribute.
	// Internal linkage on purpose: an extern template's function-local static is STB_GNU_UNIQUE, i.e. one copy for
	// every extension .so in the process, so a second module building the same kernel would skip its attribute call
	// and fail its launch with "invalid argument".
	template<auto KERNEL>
	static void ReserveDynamicSmem(u64 bytes)
	{
		static u64 reserved = 48 * 1024;
		if (bytes > reserved)
		{
			OKC_CUDA_CHECK(cudaFuncSetAttribute(KERNEL, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<i32>(bytes)));
			reserved = bytes;
		}
	}

	// cudaFuncAttributeNonPortableClusterSizeAllowed, set once (clusters of more than 8 CTAs; same linkage rule).
	template<auto KERNEL>
	static void AllowNonPortableCluster()
	{
		static bool allowed = false;
		if (!allowed)
		{
			OKC_CUDA_CHECK(cudaFuncSetAttribute(KERNEL, cudaFuncAttributeNonPortableClusterSizeAllowed, 1));
			allowed = true;
		}
	}

	template<auto KERNEL, class... Args>
	cudaError_t Launch(const LaunchSpec& spec, Args... args)
	{
		ReserveDynamicSmem<KERNEL>(spec.smem);
		if (spec.cluster.x * spec.cluster.y * spec.cluster.z > 8)
		{
			AllowNonPortableCluster<KERNEL>();
		}
		return Launch(KERNEL, spec, args...);
	}
}

'''
_CORE_WGMMA_CUH = r'''// core/wgmma.cuh
// wgmma group control and shared-memory matrix descriptors, sm_90a. The mma_async wrappers themselves are in
// wgmma_ops.cuh.
//
// Register pins are empty asm statements that bind registers as in/out operands: with the memory clobber (base
// name) they also order against memory operations; volatile keeps them in program order, so ptxas cannot move a
// use of the bound registers across an asynchronous wgmma boundary (fence / commit / wait) or rematerialize them
// elsewhere.

namespace okc::ptx
{
	__device__ __forceinline__ void WgmmaFence()
	{
		asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
	}

	__device__ __forceinline__ void WgmmaCommit()
	{
		asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
	}

	// Waits until at most PENDING committed wgmma groups of this warpgroup are in flight.
	template<i32 PENDING>
	__device__ __forceinline__ void WgmmaWait()
	{
		asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(PENDING) : "memory");
	}

	enum class Swizzle : u32
	{
		None = 0,
		B128 = 1,
		B64 = 2,
		B32 = 3
	};

	// Shared-memory matrix descriptor: start address, leading / stride byte offsets (bytes, multiples of 16) and the
	// swizzle mode. K-major swizzled tiles ignore the leading byte offset (pass 0, or 16 for an encoded 1).
	template<Swizzle SWIZZLE>
	__device__ __forceinline__ u64 SmemDescriptor(u32 address, u32 leading_bytes, u32 stride_bytes)
	{
		return static_cast<u64>((address & 0x3FFFF) >> 4) | (static_cast<u64>((leading_bytes & 0x3FFFF) >> 4) << 16)
			| (static_cast<u64>((stride_bytes & 0x3FFFF) >> 4) << 32) | (static_cast<u64>(SWIZZLE) << 62);
	}

	// The descriptor fields computed shift-then-mask, not mask-then-shift: equal values, but for a run-time address
	// ptxas emits a different instruction sequence, so the callers that use this form keep it.
	template<Swizzle SWIZZLE>
	__device__ __forceinline__ u64 SmemDescriptorShiftMask(u32 address, u32 leading_bytes, u32 stride_bytes)
	{
		return static_cast<u64>((address >> 4) & 0x3FFF) | (static_cast<u64>((leading_bytes >> 4) & 0x3FFF) << 16)
			| (static_cast<u64>((stride_bytes >> 4) & 0x3FFF) << 32) | (static_cast<u64>(SWIZZLE) << 62);
	}

	__device__ __forceinline__ void PinF32(f32& x)
	{
		asm volatile("" : "+f"(x)::"memory");
	}

	template<i32 COUNT>
	__device__ __forceinline__ void PinF32(f32* x)
	{
#pragma unroll
		for (i32 i = 0; i < COUNT; ++i)
		{
			PinF32(x[i]);
		}
	}

	__device__ __forceinline__ void PinU32(u32& x)
	{
		asm volatile("" : "+r"(x)::"memory");
	}

	// Two int values computed at this point (volatile asm keeps program order: e.g. divisions kept above a spin-wait).
	__device__ __forceinline__ void PinI32Unfenced(i32& x, i32& y)
	{
		asm volatile("" : "+r"(x), "+r"(y));
	}

	// 16 registers in one statement (f16 accumulators of an m64n64 tile).
	__device__ __forceinline__ void PinU32x16Unfenced(u32* x)
	{
		asm volatile(""
			: "+r"(x[0]), "+r"(x[1]), "+r"(x[2]), "+r"(x[3]), "+r"(x[4]), "+r"(x[5]), "+r"(x[6]), "+r"(x[7]), "+r"(x[8]),
			"+r"(x[9]), "+r"(x[10]), "+r"(x[11]), "+r"(x[12]), "+r"(x[13]), "+r"(x[14]), "+r"(x[15]));
	}

	// Zeros ptxas cannot constant-fold: an accumulator initialized from these stays a register (no specialized
	// first wgmma, no hoisted zeroing).
	__device__ __forceinline__ f32 OpaqueZeroF32()
	{
		f32 x;
		asm volatile("mov.b32 %0, 0;" : "=f"(x));
		return x;
	}
}

'''
_CORE_WGMMA_OPS_CUH = r'''// core/wgmma_ops.cuh
// wgmma.mma_async wrappers, sm_90a: D[64 x N] (+)= A[64 x K] * B[K x N], one wrapper per (family, N). Every
// accumulator element is bound as its own asm operand, so the register allocator keeps the whole tile in registers
// across the asynchronous group.
//
// Families (Rs: A from registers; B always a descriptor):
//   (Ss: A from a shared-memory descriptor)
//   WgmmaBf16Rs<N>          bf16, D += A * B (scale-d immediate 1)
//   WgmmaBf16RsOverwrite<N> bf16, D = A * B (immediate 0, "=f": the old accumulator values are dead)
//   WgmmaBf16Ss<N>          bf16, both operands in shared memory, D += A * B
//   WgmmaE4m3Rs72Split      the same at N = 72, accumulators in two arrays
//   WgmmaE4m3SsScaled<N>    e4m3, both in shared memory, scale_d at run time
//   WgmmaE4m3SsF16Scaled<N> e4m3, both in shared memory, f16 accumulators (N / 4 packed f16x2 registers)
//   WgmmaF16RsTransB<N>     f16, B MN-major (transposed), D += A * B
// B operands are K-major unless noted. Accumulator layout: the PTX wgmma fragment order.
// One instantiation per OKC_WGMMA_* line below.

// Operand-string and operand-list tables: OKC_WG_L<n> = "%0, ..., %n-1", OKC_WG_OPS<n>(C, X) = C(X[0]), ...

#define OKC_WG_S0 "%0, %1, %2, %3"
#define OKC_WG_S4 "%4, %5, %6, %7"
#define OKC_WG_S8 "%8, %9, %10, %11"
#define OKC_WG_S12 "%12, %13, %14, %15"
#define OKC_WG_S16 "%16, %17, %18, %19"
#define OKC_WG_S20 "%20, %21, %22, %23"
#define OKC_WG_S24 "%24, %25, %26, %27"
#define OKC_WG_S28 "%28, %29, %30, %31"
#define OKC_WG_S32 "%32, %33, %34, %35"
#define OKC_WG_S36 "%36, %37, %38, %39"
#define OKC_WG_S40 "%40, %41, %42, %43"
#define OKC_WG_S44 "%44, %45, %46, %47"
#define OKC_WG_S48 "%48, %49, %50, %51"
#define OKC_WG_S52 "%52, %53, %54, %55"
#define OKC_WG_S56 "%56, %57, %58, %59"
#define OKC_WG_S60 "%60, %61, %62, %63"
#define OKC_WG_O4(C, X, I) C(X[I]), C(X[I + 1]), C(X[I + 2]), C(X[I + 3])
#define OKC_WG_L4 OKC_WG_S0
#define OKC_WG_OPS4(C, X) OKC_WG_O4(C, X, 0)
#define OKC_WG_L8 OKC_WG_L4 ", " OKC_WG_S4
#define OKC_WG_OPS8(C, X) OKC_WG_OPS4(C, X), OKC_WG_O4(C, X, 4)
#define OKC_WG_L12 OKC_WG_L8 ", " OKC_WG_S8
#define OKC_WG_OPS12(C, X) OKC_WG_OPS8(C, X), OKC_WG_O4(C, X, 8)
#define OKC_WG_L16 OKC_WG_L12 ", " OKC_WG_S12
#define OKC_WG_OPS16(C, X) OKC_WG_OPS12(C, X), OKC_WG_O4(C, X, 12)
#define OKC_WG_L20 OKC_WG_L16 ", " OKC_WG_S16
#define OKC_WG_OPS20(C, X) OKC_WG_OPS16(C, X), OKC_WG_O4(C, X, 16)
#define OKC_WG_L24 OKC_WG_L20 ", " OKC_WG_S20
#define OKC_WG_OPS24(C, X) OKC_WG_OPS20(C, X), OKC_WG_O4(C, X, 20)
#define OKC_WG_L28 OKC_WG_L24 ", " OKC_WG_S24
#define OKC_WG_OPS28(C, X) OKC_WG_OPS24(C, X), OKC_WG_O4(C, X, 24)
#define OKC_WG_L32 OKC_WG_L28 ", " OKC_WG_S28
#define OKC_WG_OPS32(C, X) OKC_WG_OPS28(C, X), OKC_WG_O4(C, X, 28)
#define OKC_WG_L36 OKC_WG_L32 ", " OKC_WG_S32
#define OKC_WG_OPS36(C, X) OKC_WG_OPS32(C, X), OKC_WG_O4(C, X, 32)
#define OKC_WG_L64 \
	OKC_WG_L36 ", " OKC_WG_S36 ", " OKC_WG_S40 ", " OKC_WG_S44 ", " OKC_WG_S48 ", " OKC_WG_S52 \
	", " OKC_WG_S56 ", " OKC_WG_S60
#define OKC_WG_OPS64(C, X) OKC_WG_OPS36(C, X), OKC_WG_O4(C, X, 36), OKC_WG_O4(C, X, 40), OKC_WG_O4(C, X, 44), \
	OKC_WG_O4(C, X, 48), OKC_WG_O4(C, X, 52), OKC_WG_O4(C, X, 56), OKC_WG_O4(C, X, 60)

namespace okc::ptx
{
	template<i32 N>
	__device__ __forceinline__ void WgmmaBf16Rs(f32* acc, const u32* a, u64 desc_b);

#define OKC_WGMMA_BF16_RS(N, COUNT, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaBf16Rs<N>(f32* acc, const u32* a, u64 desc_b) \
	{ \
		asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" OKC_WG_L##COUNT "}, " TAIL ";" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)); \
	}
	OKC_WGMMA_BF16_RS(8, 4, "{%4, %5, %6, %7}, %8, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(16, 8, "{%8, %9, %10, %11}, %12, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(24, 12, "{%12, %13, %14, %15}, %16, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(32, 16, "{%16, %17, %18, %19}, %20, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(40, 20, "{%20, %21, %22, %23}, %24, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(48, 24, "{%24, %25, %26, %27}, %28, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(56, 28, "{%28, %29, %30, %31}, %32, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(64, 32, "{%32, %33, %34, %35}, %36, 1, 1, 1, 0")
	OKC_WGMMA_BF16_RS(128, 64, "{%64, %65, %66, %67}, %68, 1, 1, 1, 0")

	template<i32 N>
	__device__ __forceinline__ void WgmmaBf16RsOverwrite(f32* acc, const u32* a, u64 desc_b);

#define OKC_WGMMA_BF16_RS_OVERWRITE(N, COUNT, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaBf16RsOverwrite<N>(f32* acc, const u32* a, u64 desc_b) \
	{ \
		asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" OKC_WG_L##COUNT "}, " TAIL ";" \
			: OKC_WG_OPS##COUNT("=f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)); \
	}
	OKC_WGMMA_BF16_RS_OVERWRITE(8, 4, "{%4, %5, %6, %7}, %8, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(16, 8, "{%8, %9, %10, %11}, %12, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(24, 12, "{%12, %13, %14, %15}, %16, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(32, 16, "{%16, %17, %18, %19}, %20, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(40, 20, "{%20, %21, %22, %23}, %24, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(48, 24, "{%24, %25, %26, %27}, %28, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(56, 28, "{%28, %29, %30, %31}, %32, 0, 1, 1, 0")
	OKC_WGMMA_BF16_RS_OVERWRITE(64, 32, "{%32, %33, %34, %35}, %36, 0, 1, 1, 0")

	template<i32 N>
	__device__ __forceinline__ void WgmmaBf16Ss(f32* acc, u64 desc_a, u64 desc_b);

#define OKC_WGMMA_BF16_SS(N, COUNT, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaBf16Ss<N>(f32* acc, u64 desc_a, u64 desc_b) \
	{ \
		asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" OKC_WG_L##COUNT "}, " TAIL ";" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "l"(desc_a), "l"(desc_b)); \
	}
	OKC_WGMMA_BF16_SS(72, 36, "%36, %37, 1, 1, 1, 0, 0")
	OKC_WGMMA_BF16_SS(128, 64, "%64, %65, 1, 1, 1, 0, 0")

	template<i32 N>
	__device__ __forceinline__ void WgmmaE4m3SsScaled(f32* acc, u64 desc_a, u64 desc_b, i32 scale_d);

#define OKC_WGMMA_E4M3_SS_SCALED(N, COUNT, SCALE, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaE4m3SsScaled<N>(f32* acc, u64 desc_a, u64 desc_b, i32 scale_d) \
	{ \
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
			"wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" OKC_WG_L##COUNT "}, " TAIL ";\n}" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "l"(desc_a), "l"(desc_b), "r"(scale_d)); \
	}
	OKC_WGMMA_E4M3_SS_SCALED(64, 32, "%34", "%32, %33, p, 1, 1")

	template<i32 N>
	__device__ __forceinline__ void WgmmaE4m3SsF16Scaled(u32* acc, u64 desc_a, u64 desc_b, i32 scale_d);

#define OKC_WGMMA_E4M3_SS_F16_SCALED(N, COUNT, SCALE, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaE4m3SsF16Scaled<N>(u32* acc, u64 desc_a, u64 desc_b, i32 scale_d) \
	{ \
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
			"wgmma.mma_async.sync.aligned.m64n" #N "k32.f16.e4m3.e4m3 {" OKC_WG_L##COUNT "}, " TAIL ";\n}" \
			: OKC_WG_OPS##COUNT("+r", acc) \
			: "l"(desc_a), "l"(desc_b), "r"(scale_d)); \
	}
	OKC_WGMMA_E4M3_SS_F16_SCALED(64, 16, "%18", "%16, %17, p, 1, 1")

	template<i32 N>
	__device__ __forceinline__ void WgmmaF16RsTransB(f32* acc, const u32* a, u64 desc_b);

#define OKC_WGMMA_F16_RS_TRANS_B(N, COUNT, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaF16RsTransB<N>(f32* acc, const u32* a, u64 desc_b) \
	{ \
		asm volatile("wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.f16.f16 {" OKC_WG_L##COUNT "}, " TAIL ";" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b)); \
	}
	OKC_WGMMA_F16_RS_TRANS_B(64, 32, "{%32, %33, %34, %35}, %36, 1, 1, 1, 1")

	// The e4m3 wgmma at N = 72 with the accumulators in two arrays: acc[32] (columns 0..63) and extra[4] (columns 64..71, e.g.
	// the row sums of a ones column).
	__device__ __forceinline__ void WgmmaE4m3Rs72Split(f32* acc, f32* extra, const u32* a, u64 desc_b)
	{
		asm volatile("wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {" OKC_WG_L36 "}, {%36, %37, %38, %39}, %40, 1, 1, 1;"
			: OKC_WG_OPS32("+f", acc), OKC_WG_O4("+f", extra, 0)
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b));
	}
}

'''
_SELF_GATHER_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
'''
    + _ATTENTION_ATTENTION_CALL_TENSORS_H
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_SMEM_CUH
    + _CORE_WARP_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''#include <cuda_fp16.h>
#include <cuda_runtime.h>
'''
    + _ATTENTION_ATTENTION_COMMON_CUH
    + r'''// attention/self_gather_attention_common.cuh
// The self-gather kernels (split-KV without producer warps: each CTA gathers its own tiles and computes on them):
// parameters, workspace layouts and the decode merge / finalize helpers. Qkv = the qkv row's element type.
//
// Fixed layout: 16 query heads, 2 KV heads (one pair), head dim 64, page size 1, FP8 E4M3 cache rows of 128 bytes
// (both KV heads of one token). Keys are counted in tiles of 64 from the NEWEST: tile t covers positions
// [E - 64 (t + 1), E - 64 t) with E = seq + q_len, so the block's new tokens are always the last rows of tile 0.
// Partials are kept in the absolute frame (see attention_common.cuh), so splits merge by plain addition.

namespace attention::self_gather
{
	constexpr i32 MERGE_ROW = 72; // f32 workspace row: o[64] | l | 7 pad (288 B, 16-B multiple)

	template<i32 TRACE_LANES, class Qkv = __nv_bfloat16>
	struct Params
	{
		const Qkv* qkv;
		const i32* seq_lens;
		const i64* cache_loc;
		u8* k_cache;
		u8* v_cache;
		const i32* page_table;
		const f32* k_scale;
		const f32* v_scale;
		const f32* inv_freq;
		__nv_bfloat16* out;
		f32* workspace;   // decode: merge rows, zero between calls (the finalizing CTA zeroes what it read)
		f32* partials; // verify: per-split partials [batch * splits][128 rows][64] bf16, then [batch * splits][128] f32 l
		i32* counters;  // decode tickets / verify epochs and arrival counters (zero at allocation)
		// No code reads this. It stays because it puts the scalars at offset 112 instead of 104: at 104 the compiler builds
		// the sliding verify kernel's masks per thread (about 720 more instructions) and gives decode 1 full 4 more
		// registers. One pad here or before counters is enough.
		const void* pad;
		i32 batch;
		i32 max_pages; // page_table row width
		i32 splits;    // decode: CTAs per request (verify: a compile-time count)
		i32 window;    // 0 on full layers
		f32 qk_scale;  // sm_scale * qk_scale_factor
	};

	// Last CTA of a decode request: sum the COPIES workspace copies of row `row` (dims 8 part .. 8 part + 7), normalize,
	// rmsnorm * sigmoid(gate), store, zero the copies and reset the request's ticket for the next launch. Out of line:
	// once-per-launch code, kept off the main loop's instruction footprint.
	template<i32 COPIES>
	__device__ __noinline__ void DecodeFinalize(
		f32* workspace, __nv_bfloat16* out, i32* counters, i32 request, i32 row, i32 part, uint4 gate_raw, f32 v_scale)
	{
		float4 dims_lo[COPIES];
		float4 dims_hi[COPIES];
		f32 row_sums[COPIES];
#pragma unroll
		for (i32 copy = 0; copy < COPIES; ++copy)
		{
			const f32* src = workspace + static_cast<u64>(request * COPIES + copy) * (16 * MERGE_ROW) + row * MERGE_ROW;
			dims_lo[copy] = __ldcg(reinterpret_cast<const float4*>(src + part * 8));
			dims_hi[copy] = __ldcg(reinterpret_cast<const float4*>(src + part * 8 + 4));
			row_sums[copy] = __ldcg(src + 64);
		}

		f32 output[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
		f32 row_sum = 0.f;
#pragma unroll
		for (i32 copy = 0; copy < COPIES; ++copy)
		{
			output[0] += dims_lo[copy].x;
			output[1] += dims_lo[copy].y;
			output[2] += dims_lo[copy].z;
			output[3] += dims_lo[copy].w;
			output[4] += dims_hi[copy].x;
			output[5] += dims_hi[copy].y;
			output[6] += dims_hi[copy].z;
			output[7] += dims_hi[copy].w;
			row_sum += row_sums[copy];
			f32* dst = workspace + static_cast<u64>(request * COPIES + copy) * (16 * MERGE_ROW) + row * MERGE_ROW;
			*reinterpret_cast<float4*>(dst + part * 8) = make_float4(0.f, 0.f, 0.f, 0.f);
			*reinterpret_cast<float4*>(dst + part * 8 + 4) = make_float4(0.f, 0.f, 0.f, 0.f);
			if (part == 0)
			{
				dst[64] = 0.f;
			}
		}

		const f32 normalizer = __fdividef(v_scale, row_sum);
		f32 sum_squares = 0.f;
#pragma unroll
		for (i32 k = 0; k < 8; ++k)
		{
			output[k] *= normalizer;
			sum_squares += output[k] * output[k];
		}
		sum_squares = ptx::OctSum(sum_squares);
		const f32 rms_scale = rsqrtf(sum_squares * (1.f / 64.f) + 1e-5f);
		f32 gate[8];
		Bf16x8ToF32(gate_raw, gate);
		uint4 packed;
		packed.x = ptx::PackBf16(output[0] * rms_scale * Sigmoid(gate[0]), output[1] * rms_scale * Sigmoid(gate[1]));
		packed.y = ptx::PackBf16(output[2] * rms_scale * Sigmoid(gate[2]), output[3] * rms_scale * Sigmoid(gate[3]));
		packed.z = ptx::PackBf16(output[4] * rms_scale * Sigmoid(gate[4]), output[5] * rms_scale * Sigmoid(gate[5]));
		packed.w = ptx::PackBf16(output[6] * rms_scale * Sigmoid(gate[6]), output[7] * rms_scale * Sigmoid(gate[7]));
		*reinterpret_cast<uint4*>(out + static_cast<u64>(request) * 1024 + row * 64 + part * 8) = packed;
		if (threadIdx.x == 0)
		{
			counters[request] = 0;
		}
	}
}

'''
    + _CORE_MBARRIER_CUH
    + r'''// attention/decode_attention.cuh
// Decode attention (q_len 1) on the self-gather kernel: one template, one Config per shape (see the Config structs below):
// decode 16 / 32 sliding fused into a layer (fp32 qkv, PDL).
//
// Operating model (one launch, grid = batch x splits CTAs of THREADS = 128, no clusters, no grid barrier):
//   * CTA (b, s) owns the contiguous tiles [first_tile, first_tile + tile_count) of request b (64-key tiles counted from the newest, see
//     self_gather_attention_common.cuh; tile_count <= TILES): first_tile = s T / splits with T = ceil((E - window_start) / 64), window_start = max(0, E - window) on
//     sliding layers, 0 on full ones;
//   * all four warps play the same role: warp w gathers AND computes rows 16 w .. 16 w + 15 of every tile, so a tile
//     slice is ready after the warp's own cp.async wait plus __syncwarp (no CTA barrier in the main loop). The 8 lanes
//     of a row group copy one 128-byte K row and one V row (16 bytes each), rows swizzled chunk ^ (row & 7);
//   * gather issue: every tile of the CTA is issued at kernel start (one commit group per tile);
//   * PDL (fused layer, fp32 qkv; the qkv kernel releases this grid before its end, so most CTAs start while it
//     streams): everything but the qkv row before griddepcontrol.wait (seq, page indices, K/V gathers); after it the
//     request's qkv row (q, new k / v, gate) by ONE bulk copy into shared memory (plain loads would queue behind this
//     CTA's gathers), then launch_dependents (a trigger before the wait lets the o projection's weight
//     stream start under the qkv); the merge buffers reuse the tile slots, so at decode 16 (75 KB) one CTA fits beside
//     each qkv CTA and every CTA starts early;
//   * page indices are loaded first, as volatile asm, so all of them leave before the first gather; INDEX_BARRIER
//     adds a branch on every index value (ptxas must then issue every index load before any gather);
//   * the new token (position seq) is row 63 of tile 0: its owner's warp 3 normalizes / ropes / quantizes it, writes
//     it to the cache (cache_loc) and straight into the tile slot (the gather skips that row);
//   * math per warp and tile: S = Q K^T on f16 mma.sync m16n8k16, block diagonal over the two KV heads (A rows g:
//     q heads 0-7 against KV head 0 dims, rows g + 8: heads 8-15 against KV head 1); K / V e4m3 -> f16 in registers
//     (ldmatrix, ldmatrix.trans + prmt); lazy online softmax in log2 units (max raised only when a score passes it by
//     LAZY_MAX_SLACK); O += P V on mma.sync;
//   * merge: the four warps' absolute-frame partials are summed in shared memory into [16 rows][72] f32 and added to
//     the request's workspace copy (s % COPIES) by ONE bulk reduction (cp.reduce.async.bulk .add.f32); then thread 0
//     takes an acq_rel ticket; the CTA drawing splits - 1 is the last of its request and runs DecodeFinalize (sum of
//     the copies, rmsnorm * sigmoid(gate), store, zero the copies, reset the ticket);
// Invariants: workspace rows are zero at entry and the last CTA re-zeroes them; the bulk
// reduction completes (wait_group 0) before the ticket; the finalize reads the copies with ld.global.cg (L2).

namespace attention::self_gather
{
	constexpr i32 DECODE_THREADS = 128;
	constexpr i32 DECODE_WARPS = 4;
	constexpr i32 DECODE_TRACE_LANES = DECODE_WARPS;

	inline constexpr i32 LATE_NEVER = 1 << 30; // DecodeAttentionKernel's LATE_FROM: no late CTAs

	// Shared memory: tile slots (K at slot * 16384, V at + 8192, 64 rows of 128 B, swizzled), f16 q, the warps' merge
	// partials, the bulk-reduction source rows
	// , the qkv row (PDL: QKV_BYTES). PDL: the merge partials and the reduction
	// rows reuse the tile slots after the tile loop (75 KB at 4 slots: one CTA fits beside each qkv CTA at decode 16).
	template<i32 SLOTS, i32 QKV_BYTES = 0>
	struct DecodeSmem
	{
		static constexpr bool REUSE_SLOTS = QKV_BYTES > 0;
		static constexpr i32 KV = 0;
		static constexpr i32 Q_TILE = SLOTS * 16384;                            // f16 q [16 heads][64]
		static constexpr i32 MERGE = REUSE_SLOTS ? KV : Q_TILE + 2048;                // [4 warps][16 rows][64] f32
		static constexpr i32 MERGE_SUMS = MERGE + DECODE_WARPS * 16 * 64 * 4; // [4 warps][16] l
		static constexpr i32 LAST_FLAG = REUSE_SLOTS ? Q_TILE + 2048 : MERGE_SUMS + DECODE_WARPS * 64;
		// bulk-reduction source [16][MERGE_ROW] f32
		static constexpr i32 REDUCE_ROWS = REUSE_SLOTS ? MERGE_SUMS + DECODE_WARPS * 64 : LAST_FLAG + 256;
		static constexpr i32 QKV = REUSE_SLOTS ? LAST_FLAG + 256 : REDUCE_ROWS + 16 * MERGE_ROW * 4;
		static constexpr i32 TOTAL = QKV + QKV_BYTES;
		static_assert(!REUSE_SLOTS || REDUCE_ROWS + 16 * MERGE_ROW * 4 <= Q_TILE, "the merge rows inside the tile slots");
	};

	// 8 fp32 values in shared memory -> bf16x8 (as LoadQkv8 on fp32 sums).
	__device__ __forceinline__ uint4 SharedF32x8ToBf16(const f32* values)
	{
		const float4 lo = *reinterpret_cast<const float4*>(values);
		const float4 hi = *reinterpret_cast<const float4*>(values + 4);
		return make_uint4(ptx::PackBf16(lo.x, lo.y), ptx::PackBf16(lo.z, lo.w), ptx::PackBf16(hi.x, hi.y), ptx::PackBf16(hi.z, hi.w));
	}

	// Compile-time choices of a DecodeAttentionKernel instantiation (the operating model above says what each one does).
	struct DecodeConfigDefaults
	{
		using Qkv = __nv_bfloat16;
		static constexpr bool ROPE = false;
		static constexpr i32 COPIES = 1;
		static constexpr bool INDEX_BARRIER = false;
		static constexpr bool EVICT_FIRST = false;
		static constexpr bool PDL = false;
		static constexpr i32 LATE_FROM = LATE_NEVER;
	};

	// fused layer, decode 16 sliding: fp32 qkv, PDL
	struct LayerDecode16SlidingConfig : DecodeConfigDefaults
	{
		using Qkv = f32;
		static constexpr i32 TILES = 4;
		static constexpr bool ROPE = true;
		static constexpr bool INDEX_BARRIER = true;
		static constexpr bool EVICT_FIRST = true;
		static constexpr bool PDL = true;
	};

	// fused layer, decode 32 sliding: CTAs >= 104 launch behind the qkv
	struct LayerDecode32SlidingConfig : LayerDecode16SlidingConfig
	{
		static constexpr i32 LATE_FROM = 104;
	};

	template<class Config>
	using DecodeSmemFor = DecodeSmem<Config::TILES, (Config::PDL ? QKV_ROW * 4 : 0)>;

	template<class Config>
	__global__ __launch_bounds__(DECODE_THREADS) void DecodeAttentionKernel(const Params<DECODE_TRACE_LANES, typename Config::Qkv> params)
	{
		using Qkv = typename Config::Qkv;
		constexpr i32 TILES = Config::TILES;
		constexpr bool ROPE = Config::ROPE;
		constexpr i32 COPIES = Config::COPIES;
		constexpr bool INDEX_BARRIER = Config::INDEX_BARRIER;
		constexpr bool EVICT_FIRST = Config::EVICT_FIRST;
		constexpr bool PDL = Config::PDL;
		constexpr i32 LATE_FROM = Config::LATE_FROM;
		static_assert(!PDL || sizeof(Qkv) == 4, "PDL: the fp32 qkv row");
		constexpr i32 PREISSUED = TILES;
		using Smem = DecodeSmemFor<Config>;
		extern __shared__ __align__(1024) u8 smem[];
		const i32 thread = threadIdx.x;
		const i32 lane = thread & 31;
		const i32 warp = thread >> 5;
		const i32 quad = lane >> 2;
		const i32 quad_lane = lane & 3;
		const i32 request = blockIdx.x / params.splits;
		const i32 split = blockIdx.x - request * params.splits;
		const Qkv* qkv_row = params.qkv + static_cast<u64>(request) * QKV_ROW;

		// Independent loads, all issued up front.
		// (PDL: the qkv row only after the wait.)
		const i32 seq_real = __ldg(params.seq_lens + request);
		// (thread & 127: the explicit range lets ptxas fold the row / part address arithmetic)
		const i32 q_thread = thread & 127;
		uint4 q_raw = make_uint4(0, 0, 0, 0);
		uint4 gate_raw = make_uint4(0, 0, 0, 0);
		if constexpr (!PDL)
		{
			q_raw = LoadQkv8(qkv_row + (q_thread >> 3) * 64 + (q_thread & 7) * 8);
			gate_raw = LoadQkv8(qkv_row + QKV_GATE + (q_thread >> 3) * 64 + (q_thread & 7) * 8);
		}
		const f32 k_scale = __ldg(params.k_scale);
		const f32 v_scale = __ldg(params.v_scale);
		// tile 0 belongs to split 0 unless there are fewer tiles than splits: split 0's warp 3 loads the new k / v
		// rows up front, another owner of tile 0 (tiny contexts only) loads them late
		uint4 new_raw = make_uint4(0, 0, 0, 0);
		i64 new_row = 0;
		const Qkv* new_src = qkv_row + QKV_K + (lane >> 4) * 128 + ((lane >> 3) & 1) * 64 + (lane & 7) * 8;
		if (warp == 3 && split == 0)
		{
			if constexpr (!PDL)
			{
				new_raw = LoadQkv8(new_src);
			}
			new_row = __ldg(params.cache_loc + request);
		}
		f32 inv_freq[4] = { 0.f, 0.f, 0.f, 0.f };
		if constexpr (ROPE)
		{
			const float4 freq = __ldg(reinterpret_cast<const float4*>(params.inv_freq) + (thread & 7));
			inv_freq[0] = freq.x;
			inv_freq[1] = freq.y;
			inv_freq[2] = freq.z;
			inv_freq[3] = freq.w;
		}
		const i32* page_row = params.page_table + static_cast<u64>(request) * params.max_pages;
		const u32 smem_base = ptx::SharedAddress(smem);
		const i32 chunk = lane & 7;
		const i32 gather_row = 16 * warp + (lane >> 3); // + 4 k, k < 4

		// PDL, CTAs from LATE_FROM on launch only behind the qkv (they don't fit beside it): griddepcontrol.wait returns at
		// once, so their qkv row goes out first (its bulk copy would land behind all of the CTA's gathers)
		const bool late_cta = LATE_FROM != LATE_NEVER && static_cast<i32>(blockIdx.x) >= LATE_FROM;
		if constexpr (PDL)
		{
			const u32 qkv_barrier = smem_base + Smem::LAST_FLAG + 8;
			if (thread == 0)
			{
				ptx::MbarInit(qkv_barrier, 1);
				ptx::FenceMbarrierInit();
			}
			if (late_cta)
			{
				__syncthreads();
				ptx::PdlWait();
				if (thread == 0)
				{
					ptx::MbarArriveExpectTx(qkv_barrier, QKV_ROW * 4);
					ptx::BulkLoad(smem_base + Smem::QKV, qkv_row, QKV_ROW * 4, qkv_barrier);
				}
			}
		}

		const i32 seq = seq_real;
		i32 end;
		i32 window_start;
		i32 first_tile;
		i32 tile_count;
		i32 index[TILES][4];
		// tile i's K / V gathers of this thread into its slot (rows before window_start zero-filled, the new token's row skipped)
		const auto issue_tile = [&](i32 i, i32 slot)
		{
#pragma unroll
			for (i32 k = 0; k < 4; ++k)
			{
				const i32 row = gather_row + 4 * k;
				const i32 pos = end - 64 * (first_tile + i + 1) + row;
				if (pos != seq)
				{
					const u32 dst = smem_base + Smem::KV + slot * 16384 + row * 128 + ((chunk ^ (row & 7)) << 4);
					const u64 src = static_cast<u64>(index[i][k]) * 128 + chunk * 16;
					const i32 bytes = (pos >= window_start) ? 16 : 0;
					CpAsync16Gather<EVICT_FIRST>(dst, params.k_cache + src, bytes);
					CpAsync16Gather<EVICT_FIRST>(dst + 8192, params.v_cache + src, bytes);
				}
			}
		};
		{
			end = seq + 1;
			window_start = params.window ? max(0, end - params.window) : 0;
			const i32 tiles = (end - window_start + 63) >> 6;
			first_tile = static_cast<i32>((static_cast<i64>(split) * tiles) / params.splits);
			tile_count = static_cast<i32>((static_cast<i64>(split + 1) * tiles) / params.splits) - first_tile;
			// page indices of this thread's rows (the 8 lanes of a row share one broadcast load)
#pragma unroll
			for (i32 i = 0; i < TILES; ++i)
			{
#pragma unroll
				for (i32 k = 0; k < 4; ++k)
				{
					const i32 pos = end - 64 * (first_tile + i + 1) + gather_row + 4 * k;
					index[i][k] = (i < tile_count && pos >= window_start && pos < seq) ? ptx::LoadNcUnfenced(page_row + pos) : 0;
				}
			}

			if constexpr (INDEX_BARRIER)
			{
				IndexBarrier(index);
			}

			// K/V gathers, one commit group per tile
#pragma unroll
			for (i32 i = 0; i < PREISSUED; ++i)
			{
				if (i < tile_count)
				{
					issue_tile(i, i);
				}
				ptx::CpAsyncCommit();
			}
		}
		if constexpr (PDL)
		{
			const u32 qkv_barrier = smem_base + Smem::LAST_FLAG + 8;
			if (!late_cta)
			{
				if constexpr (LATE_FROM == LATE_NEVER)
				{
					ptx::
						PdlLaunchDependents(); // every CTA early (decode 16): the o projection's prologue with the K/V gathers issued
				}
				__syncthreads();
				ptx::PdlWait(); // the qkv projection complete and visible
				if (thread == 0)
				{
					ptx::MbarArriveExpectTx(qkv_barrier, QKV_ROW * 4);
					ptx::BulkLoad(smem_base + Smem::QKV, qkv_row, QKV_ROW * 4, qkv_barrier);
				}
			}
			ptx::MbarWait(qkv_barrier, 0);
			const f32* staged_qkv = reinterpret_cast<const f32*>(smem + Smem::QKV);
			q_raw = SharedF32x8ToBf16(staged_qkv + (q_thread >> 3) * 64 + (q_thread & 7) * 8);
			gate_raw = SharedF32x8ToBf16(staged_qkv + QKV_GATE + (q_thread >> 3) * 64 + (q_thread & 7) * 8);
			if (warp == 3 && split == 0)
			{
				new_raw = SharedF32x8ToBf16(staged_qkv + QKV_K + (lane >> 4) * 128 + ((lane >> 3) & 1) * 64 + (lane & 7) * 8);
			}
			// late CTAs in the grid (decode 32): the dependent launch (o projection) only now, its pre-wait weight stream queues behind
			// our K/V gathers
			if constexpr (LATE_FROM != LATE_NEVER)
			{
				ptx::PdlLaunchDependents();
			}
		}

		// q: rmsnorm (+ RoPE) -> f16 [16 heads][64] in shared memory
		const auto rope = [&](f32* dims)
		{
			if constexpr (ROPE)
			{
				Rope8(dims, static_cast<f32>(seq), inv_freq);
			}
		};
		StageQF16(smem + Smem::Q_TILE, thread, q_raw, rope);

		// the new token (owner of tile 0, warp 3): k = rmsnorm (+ RoPE) / k_scale, v / v_scale -> e4m3; to the cache
		// and to row 63 of tile 0
		if (warp == 3 && first_tile == 0 && tile_count > 0)
		{
			if (split != 0)
			{
				new_raw = LoadQkv8(new_src);
				new_row = __ldg(params.cache_loc + request);
			}
			const i32 kind = lane >> 4;
			const uint2 packed = NewKvE4m3x8(new_raw, kind == 0, kind ? v_scale : k_scale, rope);
			StoreNewKv(packed, kind ? params.v_cache : params.k_cache, new_row, (lane >> 3) & 1, lane & 7, smem + Smem::KV + kind * 8192, 63);
		}
		__syncthreads(); // q visible to every warp

		u32 q_lo[4][2];
		u32 q_hi[4][2];
		LoadQFragments(smem + Smem::Q_TILE, quad, quad_lane, q_lo, q_hi);
		const f32 scale_log2 = params.qk_scale * k_scale * LOG2_E;
		f32 acc[32];
#pragma unroll
		for (i32 i = 0; i < 32; ++i)
		{
			acc[i] = 0.f;
		}
		f32 max_lo = MAX_INIT;
		f32 max_hi = MAX_INIT;
		f32 row_sum_lo = 0.f;
		f32 row_sum_hi = 0.f;
		const i32 warp_row = 16 * warp;
#pragma unroll
		for (i32 i = 0; i < TILES; ++i)
		{
			if (i >= tile_count)
			{
				break;
			}

			{
				CpAsyncWaitPending<TILES - 1>(TILES - 1 - i);
			}
			__syncwarp();
			const u32 k_tile = smem_base + Smem::KV + i * 16384;
			const u32 v_tile = k_tile + 8192;
			const i32 tile_base = end - 64 * (first_tile + i + 1); // position of row 0

			// S = Q K^T: 16 heads x 16 keys (two n-tiles of 8 keys)
			f32 score[2][4];
#pragma unroll
			for (i32 n_tile = 0; n_tile < 2; ++n_tile)
			{
				score[n_tile][0] = score[n_tile][1] = score[n_tile][2] = score[n_tile][3] = 0.f;
				u32 k_frag[8];
				const i32 row = warp_row + 8 * n_tile + (lane & 7);
				const i32 matrix = lane >> 3;
				ptx::LdMatrixX4(k_frag, k_tile + row * 128 + ((matrix ^ (row & 7)) << 4));
				ptx::LdMatrixX4(k_frag + 4, k_tile + row * 128 + (((4 + matrix) ^ (row & 7)) << 4));
#pragma unroll
				for (i32 fragment = 0; fragment < 8; ++fragment)
				{
					u32 b0;
					u32 b1;
					ptx::E4m3x4ToF16(k_frag[fragment], b0, b1);
					if (fragment < 4)
					{
						ptx::MmaF16(score[n_tile], q_lo[fragment][0], 0u, q_lo[fragment][1], 0u, b0, b1);
					}
					else
					{
						ptx::MmaF16(score[n_tile], 0u, q_hi[fragment - 4][0], 0u, q_hi[fragment - 4][1], b0, b1);
					}
				}
			}

			// keys before the window / context start (only in the oldest tile)
			if (tile_base + warp_row < window_start)
			{
#pragma unroll
				for (i32 n_tile = 0; n_tile < 2; ++n_tile)
				{
#pragma unroll
					for (i32 element = 0; element < 4; ++element)
					{
						if (tile_base + warp_row + 8 * n_tile + 2 * quad_lane + (element & 1) < window_start)
						{
							score[n_tile][element] = -INFINITY;
						}
					}
				}
			}

			// online softmax in log2 units (rows g: head g, g + 8: head 8 + g); lazy max after the first tile
			f32 tile_max_lo = fmaxf(fmaxf(score[0][0], score[0][1]), fmaxf(score[1][0], score[1][1])) * scale_log2;
			f32 tile_max_hi = fmaxf(fmaxf(score[0][2], score[0][3]), fmaxf(score[1][2], score[1][3])) * scale_log2;
			if (i == 0 || __any_sync(0xffffffffu, (tile_max_lo > max_lo + LAZY_MAX_SLACK) || (tile_max_hi > max_hi + LAZY_MAX_SLACK)))
			{
				tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xffffffffu, tile_max_lo, 1));
				tile_max_lo = fmaxf(tile_max_lo, __shfl_xor_sync(0xffffffffu, tile_max_lo, 2));
				tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xffffffffu, tile_max_hi, 1));
				tile_max_hi = fmaxf(tile_max_hi, __shfl_xor_sync(0xffffffffu, tile_max_hi, 2));
				const f32 new_lo = fmaxf(max_lo, tile_max_lo);
				const f32 new_hi = fmaxf(max_hi, tile_max_hi);
				if (i > 0)
				{
					const f32 rescale_lo = ptx::Ex2(max_lo - new_lo);
					const f32 rescale_hi = ptx::Ex2(max_hi - new_hi);
#pragma unroll
					for (i32 k = 0; k < 32; k += 4)
					{
						acc[k] *= rescale_lo;
						acc[k + 1] *= rescale_lo;
						acc[k + 2] *= rescale_hi;
						acc[k + 3] *= rescale_hi;
					}
					row_sum_lo *= rescale_lo;
					row_sum_hi *= rescale_hi;
				}
				max_lo = new_lo;
				max_hi = new_hi;
			}
			f32 p_values[2][4];
#pragma unroll
			for (i32 n_tile = 0; n_tile < 2; ++n_tile)
			{
				p_values[n_tile][0] = ptx::Ex2(fmaf(score[n_tile][0], scale_log2, -max_lo));
				p_values[n_tile][1] = ptx::Ex2(fmaf(score[n_tile][1], scale_log2, -max_lo));
				p_values[n_tile][2] = ptx::Ex2(fmaf(score[n_tile][2], scale_log2, -max_hi));
				p_values[n_tile][3] = ptx::Ex2(fmaf(score[n_tile][3], scale_log2, -max_hi));
			}
			row_sum_lo += (p_values[0][0] + p_values[0][1]) + (p_values[1][0] + p_values[1][1]);
			row_sum_hi += (p_values[0][2] + p_values[0][3]) + (p_values[1][2] + p_values[1][3]);
			const u32 p_lo0 = ptx::PackF16(p_values[0][0], p_values[0][1]);
			const u32 p_lo2 = ptx::PackF16(p_values[1][0], p_values[1][1]);
			const u32 p_hi1 = ptx::PackF16(p_values[0][2], p_values[0][3]);
			const u32 p_hi3 = ptx::PackF16(p_values[1][2], p_values[1][3]);

			// O += P V (block diagonal: rows g x KV head 0 dims, rows g + 8 x KV head 1 dims)
			PvMmaF16(acc, v_tile, warp_row, lane, p_lo0, p_lo2, p_hi1, p_hi3);
		}
		if constexpr (PDL)
		{
			__syncthreads(); // the merge partials overwrite the other warps' tile rows (DecodeSmem)
		}

		// CTA merge in the absolute frame: the thread holds dims 16 j + 4 quad_lane + {0..3} of rows g (o[8j], o[8j+4],
		// o[8j+1], o[8j+5]) and g + 8 (o[8j+2], o[8j+6], o[8j+3], o[8j+7])
		row_sum_lo += __shfl_xor_sync(0xffffffffu, row_sum_lo, 1);
		row_sum_lo += __shfl_xor_sync(0xffffffffu, row_sum_lo, 2);
		row_sum_hi += __shfl_xor_sync(0xffffffffu, row_sum_hi, 1);
		row_sum_hi += __shfl_xor_sync(0xffffffffu, row_sum_hi, 2);
		{
			const f32 abs_lo = ptx::Ex2(fminf(max_lo, 126.f));
			const f32 abs_hi = ptx::Ex2(fminf(max_hi, 126.f));
			f32* merge = reinterpret_cast<f32*>(smem + Smem::MERGE) + warp * 1024;
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				*reinterpret_cast<float4*>(merge + quad * 64 + 16 * j + 4 * quad_lane) =
					make_float4(acc[8 * j] * abs_lo, acc[8 * j + 4] * abs_lo, acc[8 * j + 1] * abs_lo, acc[8 * j + 5] * abs_lo);
				*reinterpret_cast<float4*>(merge + (8 + quad) * 64 + 16 * j + 4 * quad_lane) =
					make_float4(acc[8 * j + 2] * abs_hi, acc[8 * j + 6] * abs_hi, acc[8 * j + 3] * abs_hi, acc[8 * j + 7] * abs_hi);
			}
			if (quad_lane == 0)
			{
				f32* merge_sums = reinterpret_cast<f32*>(smem + Smem::MERGE_SUMS) + warp * 16;
				merge_sums[quad] = row_sum_lo * abs_lo;
				merge_sums[8 + quad] = row_sum_hi * abs_hi;
			}
		}
		__syncthreads();
		const i32 row = thread >> 3;
		const i32 part = thread & 7;
		const i32 copy = (COPIES > 1) ? (split % COPIES) : 0;
		f32* workspace_rows = params.workspace + static_cast<u64>(request * COPIES + copy) * (16 * MERGE_ROW);
		{
			const f32* merge = reinterpret_cast<const f32*>(smem + Smem::MERGE);
			float4 merged_lo = *reinterpret_cast<const float4*>(merge + row * 64 + part * 8);
			float4 merged_hi = *reinterpret_cast<const float4*>(merge + row * 64 + part * 8 + 4);
#pragma unroll
			for (i32 src_warp = 1; src_warp < DECODE_WARPS; ++src_warp)
			{
				const float4 warp_lo = *reinterpret_cast<const float4*>(merge + src_warp * 1024 + row * 64 + part * 8);
				const float4 warp_hi = *reinterpret_cast<const float4*>(merge + src_warp * 1024 + row * 64 + part * 8 + 4);
				merged_lo.x += warp_lo.x;
				merged_lo.y += warp_lo.y;
				merged_lo.z += warp_lo.z;
				merged_lo.w += warp_lo.w;
				merged_hi.x += warp_hi.x;
				merged_hi.y += warp_hi.y;
				merged_hi.z += warp_hi.z;
				merged_hi.w += warp_hi.w;
			}
			f32* rows = reinterpret_cast<f32*>(smem + Smem::REDUCE_ROWS); // [16][MERGE_ROW]
			*reinterpret_cast<float4*>(rows + row * MERGE_ROW + part * 8) = merged_lo;
			*reinterpret_cast<float4*>(rows + row * MERGE_ROW + part * 8 + 4) = merged_hi;
			if (part == 0)
			{
				const f32* merge_sums = reinterpret_cast<const f32*>(smem + Smem::MERGE_SUMS);
				*reinterpret_cast<float4*>(rows + row * MERGE_ROW + 64) =
					make_float4(merge_sums[row] + merge_sums[16 + row] + merge_sums[32 + row] + merge_sums[48 + row], 0.f, 0.f, 0.f);
				*reinterpret_cast<float4*>(rows + row * MERGE_ROW + 68) = make_float4(0.f, 0.f, 0.f, 0.f);
			}
			ptx::FenceProxyAsync(); // the rows are read by the async (bulk) proxy
		}
		__syncthreads();
		i32* last_flag = reinterpret_cast<i32*>(smem + Smem::LAST_FLAG);
		if (thread == 0)
		{
			ptx::BulkReduceAddF32(workspace_rows, ptx::SharedAddress(smem + Smem::REDUCE_ROWS), 16 * MERGE_ROW * 4);
			ptx::BulkCommitWaitAll(); // the reduction performed (visible to this thread) before the ticket
			*last_flag = (ptx::AtomicAddAcqRel(params.counters + request, 1) == params.splits - 1);
		}
		__syncthreads();
		if (!*last_flag)
		{
			return;
		}

		// last CTA of the request: sum the copies, normalize, rmsnorm * sigmoid(gate), store, reset
		DecodeFinalize<COPIES>(params.workspace, params.out, params.counters, request, row, part, gate_raw, v_scale);
	}
}

'''
    + _CORE_FATAL_H
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_LAUNCH_H
    + r'''// attention/self_gather_attention_launch.cuh
// Host side of the self-gather kernels for the torch extensions: parameters from tensors and LaunchDecode. Fixed
// layout: 16 / 2 heads, dim 64, page size 1 (the Python plans check it).
// PDL launches set programmatic stream serialization; the kernels wait (griddepcontrol.wait) before the first
// read of the previous kernel's output.

namespace attention::self_gather
{
	// Every field but splits / window (set by the caller or the launcher); batch = seq_lens.size(0).
	template<class ParamsType>
	ParamsType MakeParams(const torch::Tensor& qkv, const torch::Tensor& seq_lens, const torch::Tensor& cache_loc,
		const torch::Tensor& k_cache, const torch::Tensor& v_cache, const torch::Tensor& page_table, const torch::Tensor& k_scale,
		const torch::Tensor& v_scale, const torch::Tensor& inv_freq, const torch::Tensor& out, const torch::Tensor& workspace,
		const torch::Tensor& partial, const torch::Tensor& counters, f64 qk_scale)
	{
		ParamsType params{};
		SetCallTensors(params, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, out);
		params.inv_freq = inv_freq.data_ptr<f32>();
		params.workspace = workspace.data_ptr<f32>();
		params.partials = partial.data_ptr<f32>();
		params.counters = counters.data_ptr<i32>();
		params.batch = static_cast<i32>(seq_lens.size(0));
		params.qk_scale = static_cast<f32>(qk_scale);
		return params;
	}

	// batch x splits CTAs (params.splits set by the caller).
	template<class Config>
	void LaunchDecode(const Params<DECODE_TRACE_LANES, typename Config::Qkv>& params)
	{
		constexpr void (*kernel)(Params<DECODE_TRACE_LANES, typename Config::Qkv>) = DecodeAttentionKernel<Config>;
		const okc::LaunchSpec spec{ dim3(params.batch * params.splits), dim3(DECODE_THREADS), DecodeSmemFor<Config>::TOTAL,
			at::cuda::getCurrentCUDAStream(),
			Config::PDL
		};
		OKC_CUDA_CHECK(okc::Launch<kernel>(spec, params));
	}
}

'''
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + r'''// pdl_sliding_verify_attention.cuh
// Sliding-window verify attention for the decode layer (batch 1, q_len 8,
// window 2048, 16 q / 2 KV heads, head dim 64, FP8 cache, fp32 qkv sums), built
// around the qkv projection's early PDL trigger (skinny GEMM TRIGGER_AT_ENTRY):
// its 34 CTAs sit on the SMs the qkv leaves free ~8.5 us before
// griddepcontrol.wait returns, so all input-independent work goes there.
//
// Operating model (one launch, grid = 2 KV heads x SPLITS CTAs of 256 threads;
// CTA (h, r) owns the 64-key tiles 2 r and 2 r + 1 of head h, counted from the
// newest (E = seq + 8), warpgroup w takes tile 2 r + w; tile math: Q and K in
// FP8 on wgmma with FP32 accumulators, softmax in FP32, P rounded to FP16, P V
// on FP16 wgmma with FP32 accumulators):
//   * before the wait: seq, page indices, the tiles' K / V half rows of head h (cp.async, landed), V -> f16, the RoPE
//     table, the new tokens' cache rows, and a DRY PASS of the post-wait code (Q prep on zero q, new-token prep, QK /
//     softmax / PV, merge, finalize polls; every global store predicated off), so the live pass runs on warm code. It
//     runs inside the timed launch and helps when this code is not in the instruction caches: each timed replay starts
//     from a cold L2, and in serving any launch does after other work has evicted the code. Still cached, it gains nothing;
//   * after the wait (live pass): q of head group h (64 rows), the gates, the new k / v of head h (L2), Q prep, the
//     new tokens to the cache and rows 56..63 of tile 0 (CTA (h, 0)), one tile per warpgroup;
//   * merge: absolute-frame partials (o 2^m, l 2^m, m clamped to 126: QK-norm bounds the logits, so partials add);
//     the two warpgroups exchange halves of their dims through smem and add them in f32, stmatrix stages the CTA's
//     bf16 rows, and all threads store them as tagged words (full 512-B runs) into the tagged region of `workspace`:
//     one 64-bit store of {value, epoch + 1}, so a reader that sees the tag sees the value. The CTA partials are thus
//     rounded to BF16 before they are combined; the row sums stay FP32. CTA (h, r < 16) finalizes 4 of head h's 64 rows
//     (warp per row): it polls the SPLITS words of its row
//     until all carry the tag or 2^20 passes end (then it goes on, no flag: the sum can hold the previous call's words)
//     (no counters: one L2 trip after the last store), sums them in split order, rmsnorm *
//     sigmoid(gate); CTA (0, 0) also waits for head 1's l words, then publishes epoch + 1 (every CTA read the epoch
//     before its words carry it).
// Workspace invariants: the tagged region (workspace + TAGGED_OFFSET floats,
// ~1.1 MB) and counters[EPOCH] start zero (prepare) and are only written here;
// stale tags are <= epoch, so a reader never takes one as current.
// The dry pass must stay identical code to the live one (the `live` predicate
// only gates the wait, the qkv loads and global stores).

namespace attention::self_gather::pdl_sliding_verify
{
	constexpr i32 THREADS = 256;
	constexpr i32 TRACE_LANES = THREADS / 32; // sizes the kernel's empty trace parameter
	constexpr i32 WINDOW = 2048;
	constexpr i32 SPLITS = 17;                // CTAs per KV head, 2 tiles each: 34 tiles >= the window's 33
	constexpr i32 FINAL_ROWS = 4;                   // finalize rows per CTA (of its head's 64; CTA r < 16)
	constexpr i32 EPOCH = 2048;               // counters[EPOCH]: the launch epoch (zero at allocation)
	constexpr i64 TAGGED_OFFSET = i64{ 1 } << 19; // workspace floats: o [2 x SPLITS][64 rows][32 words] u64, l [2 x SPLITS][64]

	struct Smem
	{
		static constexpr i32 KV = 0;         // tile of warpgroup w: K [64 keys][128 B] at 16384 w, V at + 8192
		static constexpr i32 Q_TILE = 32768;      // e4m3 Q [64 rows][128 B] (head h's half), 128-B swizzle; then the staging
		static constexpr i32 V_F16 = Q_TILE + 8192; // f16 V of tile w [64 keys][64 dims] at + 8192 w, 128-B swizzle
		static constexpr i32 ROPE_TABLE = V_F16 + 16384;
		static constexpr i32 MERGE = ROPE_TABLE + 2048; // hand-over halves [2][4][128] float4, l [128] float2, staged l [64]
		static constexpr i32 TOTAL = MERGE + 16384 + 1024 + 256;
		static constexpr i32 ALLOC = TOTAL + 1024;
	};

	__global__ __launch_bounds__(THREADS, 1) void PdlSlidingVerifyAttentionKernel(const Params<TRACE_LANES, f32> params)
	{
		extern __shared__ u8 smem_raw[];
		u8* smem = smem_raw + PadTo1024(ptx::SharedAddress(smem_raw));
		const i32 thread = threadIdx.x;
		const i32 lane = thread & 31;
		const i32 warp = thread >> 5;
		const i32 warpgroup = warp >> 2;
		const i32 wg_warp = warp & 3;
		const i32 quad = lane >> 2;
		const i32 quad_lane = lane & 3;
		const i32 wg_thread = thread & 127;
		const i32 kv_head = blockIdx.x / SPLITS;
		const i32 split = blockIdx.x - kv_head * SPLITS;
		const u32 smem_base = ptx::SharedAddress(smem);

		// before the wait: graph inputs and state only (never the qkv)
		const i32 seq = __ldg(params.seq_lens);
		const i32 epoch = __ldcg(params.counters + EPOCH);
		const i32 end = seq + 8;
		const i32 window_start = max(0, seq + 1 - WINDOW);
		const i32 tiles = (end - window_start + 63) >> 6;
		const i32 tile = 2 * split + warpgroup;        // this warpgroup's tile
		const bool has_tile = tile < tiles; // (else: all rows zero, all keys masked)
		const bool owner = split == 0;       // tile 0 (warpgroup 0) holds the 8 new tokens (rows 56..63)
		const i32 tile_base = end - 64 * (tile + 1);
		const u32 kv_slot = Smem::KV + warpgroup * 16384;
		{
			const i32 chunk = wg_thread & 3;
			i32 index[1][2];
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 pos = tile_base + (wg_thread >> 2) + 32 * k;
				index[0][k] = (has_tile && pos >= window_start && pos < seq) ? ptx::LoadNcUnfenced(params.page_table + pos) : 0;
			}
			IndexBarrier(index);
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 row = (wg_thread >> 2) + 32 * k;
				const i32 pos = tile_base + row;
				const u32 dst = smem_base + kv_slot + row * 128 + (((4 * kv_head + chunk) ^ (row & 7)) << 4);
				const u64 src = static_cast<u64>(index[0][k]) * 128 + kv_head * 64 + chunk * 16;
				const u32 bytes = (has_tile && pos >= window_start && pos < seq) ? 16 : 0; // zero rows: outside, new tokens
				CpAsync16Gather<false>(dst, params.k_cache + src, bytes);
				CpAsync16Gather<false>(dst + 8192, params.v_cache + src, bytes);
			}
			ptx::CpAsyncCommit();
		}
		const f32 k_scale = __ldg(params.k_scale);
		const f32 v_scale = __ldg(params.v_scale);
		const f32 inv_freq = __ldg(params.inv_freq + (thread & 31));
		// new tokens (owner, threads < 128): kind (k / v) = thread >> 6, token (thread >> 3) & 7, dims 8 (thread & 7) of head h
		const i32 new_kind = thread >> 6;
		const i32 new_token = (thread >> 3) & 7;
		const i32 new_part = thread & 7;
		const f32* new_src = params.qkv + new_token * QKV_ROW + (new_kind ? QKV_V : QKV_K) + kv_head * 64 + new_part * 8;
		const bool new_thread = owner && thread < 128;
		const i64 new_row = new_thread ? __ldg(params.cache_loc + new_token) : 0;
		float2* rope_table = reinterpret_cast<float2*>(smem + Smem::ROPE_TABLE);
		rope_table[thread] = RopeCosSin(static_cast<f32>(seq + (thread >> 5)), inv_freq);
		ptx::CpAsyncWait<0>();
		ptx::NamedBarrierSync(1 + warpgroup, 128); // this warpgroup's tile landed
		{
			// V (e4m3, head h) -> f16 [64 keys][64 dims] of this warpgroup's tile
			u8* v_f16 = smem + Smem::V_F16 + warpgroup * 8192;
			const i32 key = wg_thread >> 1;
			const i32 half = wg_thread & 1;
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 chunk = 4 * kv_head + 2 * half + k;
				const uint4 v_words = *reinterpret_cast<const uint4*>(smem + kv_slot + 8192 + key * 128 + ((chunk ^ (key & 7)) << 4));
				uint4 f16_lo;
				uint4 f16_hi;
				ptx::E4m3x4ToF16(v_words.x, f16_lo.x, f16_lo.y);
				ptx::E4m3x4ToF16(v_words.y, f16_lo.z, f16_lo.w);
				ptx::E4m3x4ToF16(v_words.z, f16_hi.x, f16_hi.y);
				ptx::E4m3x4ToF16(v_words.w, f16_hi.z, f16_hi.w);
				const i32 f16_chunk = 4 * half + 2 * k;
				*reinterpret_cast<uint4*>(v_f16 + key * 128 + ((f16_chunk ^ (key & 7)) << 4)) = f16_lo;
				*reinterpret_cast<uint4*>(v_f16 + key * 128 + (((f16_chunk + 1) ^ (key & 7)) << 4)) = f16_hi;
			}
		}
		__syncthreads(); // the RoPE table

		const f32 scale_log2 = params.qk_scale * k_scale * LOG2_E;
		const u32 q_address = smem_base + Smem::Q_TILE;
		const i32 token_lo = 2 * wg_warp; // tokens of accumulator rows g and g + 8
		const i32 token_hi = 2 * wg_warp + 1;
		const i32 row_lo = 8 * token_lo + quad; // the CTA's partial rows (token j, head 8 h + g: 8 j + g)
		const i32 row_hi = 8 * token_hi + quad;
		u64* output_words = reinterpret_cast<u64*>(params.workspace + TAGGED_OFFSET);
		u64* row_sum_words = output_words + 2 * SPLITS * 64 * 32;
		const i32 final_row = FINAL_ROWS * split + warp; // finalize row (of head h's 64) of this warp
		const bool finalizer = warp < FINAL_ROWS && final_row < 64;

#pragma unroll 1
		for (i32 pass = 0; pass < 2; ++pass)
		{
			const bool live = pass != 0;
			uint4 q_raw[2];
			uint4 new_raw = make_uint4(0, 0, 0, 0);
			u32 gate_raw = 0;
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				q_raw[k] = make_uint4(0, 0, 0, 0);
			}
			if (live)
			{
				ptx::
					PdlLaunchDependents(); // the o projection's CTAs may start their weight prologue, ahead of the q loads
				ptx::PdlWait();            // the qkv projection complete and visible
#pragma unroll
				for (i32 k = 0; k < 2; ++k)
				{
					const i32 row = (k * 256 + thread) >> 3; // 8 j + head (of group h)
					q_raw[k] = LoadQkv8(params.qkv + (row >> 3) * QKV_ROW + (8 * kv_head + (row & 7)) * 64 + (thread & 7) * 8);
				}
				if (finalizer)
				{
					gate_raw = LoadQkv2(params.qkv + (final_row >> 3) * QKV_ROW + QKV_GATE + (8 * kv_head + (final_row & 7)) * 64 + 2 * lane);
				}
				if (new_thread)
				{
					new_raw = LoadQkv8(new_src);
				}
			}

			// Q: rmsnorm + RoPE at seq + j -> e4m3 A tile: row 16 (j >> 1) + 8 (j & 1) + head, chunk 4 h + part / 2
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				const i32 row = (k * 256 + thread) >> 3;
				const i32 part = thread & 7;
				const i32 j = row >> 3;
				f32 dims[8];
				NormRope8(q_raw[k], dims,
					[&](f32* rope_dims)
					{
						RopeFromTable(rope_dims, rope_table + j * 32 + 4 * part);
					});
				const uint2 packed = PackE4m3x8(dims);
				const i32 q_row = 16 * (j >> 1) + 8 * (j & 1) + (row & 7);
				const i32 q_chunk = 4 * kv_head + (part >> 1);
				*reinterpret_cast<uint2*>(smem + Smem::Q_TILE + q_row * 128 + ((q_chunk ^ (q_row & 7)) << 4) + (part & 1) * 8) = packed;
			}

			// the 8 new tokens of head h (CTA (h, 0)): k = rmsnorm + RoPE / k_scale, v / v_scale -> e4m3; to the cache
			// (live pass), K to row 56 + j of tile 0, V as f16 to its V_F16 row
			if (new_thread)
			{
				const uint2 packed = NewKvE4m3x8(new_raw, new_kind == 0, new_kind ? v_scale : k_scale,
					[&](f32* rope_dims)
					{
						RopeFromTable(rope_dims, rope_table + new_token * 32 + 4 * new_part);
					});
				if (live)
				{
					*reinterpret_cast<uint2*>((new_kind ? params.v_cache : params.k_cache) + new_row * 128 + kv_head * 64 + new_part * 8) = packed;
				}
				const i32 row = 56 + new_token;
				if (new_kind == 0)
				{
					const i32 chunk = 4 * kv_head + (new_part >> 1);
					*reinterpret_cast<uint2*>(smem + Smem::KV + row * 128 + ((chunk ^ (row & 7)) << 4) + (new_part & 1) * 8) = packed;
				}
				else
				{
					uint4 new_f16;
					ptx::E4m3x4ToF16(packed.x, new_f16.x, new_f16.y);
					ptx::E4m3x4ToF16(packed.y, new_f16.z, new_f16.w);
					*reinterpret_cast<uint4*>(smem + Smem::V_F16 + row * 128 + ((new_part ^ (row & 7)) << 4)) = new_f16;
				}
			}
			ptx::FenceProxyAsync();
			__syncthreads();

			f32 acc[32];
#pragma unroll
			for (i32 k = 0; k < 32; ++k)
			{
				acc[k] = 0.f;
			}
			f32 max_lo = MAX_INIT;
			f32 max_hi = MAX_INIT;
			f32 row_sum_lo = 0.f;
			f32 row_sum_hi = 0.f;
			{
				// (a tile past the window's start is all zero rows, all masked: o, l = 0)
				f32 score[32];
#pragma unroll
				for (i32 k = 0; k < 32; ++k)
				{
					score[k] = 0.f;
				}
				ptx::WgmmaFence();
#pragma unroll
				for (i32 k_step = 0; k_step < 2; ++k_step)
				{
					ptx::WgmmaE4m3SsScaled<64>(score, ptx::SmemDescriptor<ptx::Swizzle::B128>(q_address + 64 * kv_head + 32 * k_step, 16, 1024),
						ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + kv_slot + 64 * kv_head + 32 * k_step, 16, 1024), k_step);
				}
				ptx::WgmmaCommit();
				ptx::WgmmaWait<0>();
#pragma unroll
				for (i32 k = 0; k < 32; ++k)
				{
					ptx::PinF32(score[k]);
				}

				// masks: key tile_base + 8 (k >> 2) + 2 quad_lane + (k & 1), token token_lo (k & 2 == 0) or token_hi; valid keys of token j:
				// [max(window_start, seq + j - W + 1), seq + j], as unsigned offsets from tile_base + 2 quad_lane
				const bool interior = tile_base >= window_start && tile_base + 63 <= seq && tile_base >= seq + 7 - WINDOW + 1;
				if (!interior)
				{
					const i32 mask_base = tile_base + 2 * quad_lane;
					const i32 start_lo = max(window_start, seq + token_lo - WINDOW + 1) - mask_base;
					const i32 start_hi = max(window_start, seq + token_hi - WINDOW + 1) - mask_base;
					const u32 span_lo = static_cast<u32>(seq + token_lo - mask_base - start_lo);
					const u32 span_hi = static_cast<u32>(seq + token_hi - mask_base - start_hi);
#pragma unroll
					for (i32 k = 0; k < 32; ++k)
					{
						const i32 key_offset = 8 * (k >> 2) + (k & 1);
						if ((k & 2) ? (static_cast<u32>(key_offset - start_hi) > span_hi) : (static_cast<u32>(key_offset - start_lo) > span_lo))
						{
							score[k] = -INFINITY;
						}
					}
				}

				f32 tile_max_lo = score[0];
				f32 tile_max_hi = score[2];
#pragma unroll
				for (i32 n_tile = 0; n_tile < 8; ++n_tile)
				{
					tile_max_lo = fmaxf(tile_max_lo, fmaxf(score[4 * n_tile], score[4 * n_tile + 1]));
					tile_max_hi = fmaxf(tile_max_hi, fmaxf(score[4 * n_tile + 2], score[4 * n_tile + 3]));
				}
				max_lo = fmaxf(max_lo, ptx::QuadMax(tile_max_lo * scale_log2));
				max_hi = fmaxf(max_hi, ptx::QuadMax(tile_max_hi * scale_log2));
				u32 p_frag[4][4];
#pragma unroll
				for (i32 n_tile = 0; n_tile < 8; ++n_tile)
				{
					const f32 p_lo_even = ptx::Ex2(fmaf(score[4 * n_tile], scale_log2, -max_lo));
					const f32 p_lo_odd = ptx::Ex2(fmaf(score[4 * n_tile + 1], scale_log2, -max_lo));
					const f32 p_hi_even = ptx::Ex2(fmaf(score[4 * n_tile + 2], scale_log2, -max_hi));
					const f32 p_hi_odd = ptx::Ex2(fmaf(score[4 * n_tile + 3], scale_log2, -max_hi));
					row_sum_lo += p_lo_even + p_lo_odd;
					row_sum_hi += p_hi_even + p_hi_odd;
					p_frag[n_tile >> 1][(n_tile & 1) * 2] = ptx::PackF16(p_lo_even, p_lo_odd);
					p_frag[n_tile >> 1][(n_tile & 1) * 2 + 1] = ptx::PackF16(p_hi_even, p_hi_odd);
				}
#pragma unroll
				for (i32 k = 0; k < 32; ++k)
				{
					ptx::PinF32(acc[k]);
				}
				ptx::WgmmaFence();
#pragma unroll
				for (i32 k_step = 0; k_step < 4; ++k_step)
				{
					ptx::WgmmaF16RsTransB<64>(acc, p_frag[k_step],
						ptx::SmemDescriptor<ptx::Swizzle::B128>(smem_base + Smem::V_F16 + warpgroup * 8192 + k_step * 2048, 16, 1024));
				}
				ptx::WgmmaCommit();
				ptx::WgmmaWait<0>();
#pragma unroll
				for (i32 k = 0; k < 32; ++k)
				{
					ptx::PinF32(acc[k]);
				}
			}

			// the CTA's absolute-frame partial: each warpgroup hands the other
			// one half of its dims (f32, fragment order) through smem, adds the
			// other's half of its own dims, stmatrix-stages bf16 rows; then all
			// threads store full lines of tagged words {value, tag}
			{
				row_sum_lo = ptx::QuadSum(row_sum_lo);
				row_sum_hi = ptx::QuadSum(row_sum_hi);
				const f32 abs_lo = ptx::Ex2(fminf(max_lo, 126.f));
				const f32 abs_hi = ptx::Ex2(fminf(max_hi, 126.f));
#pragma unroll
				for (i32 n_tile = 0; n_tile < 8; ++n_tile)
				{
					acc[4 * n_tile] *= abs_lo;
					acc[4 * n_tile + 1] *= abs_lo;
					acc[4 * n_tile + 2] *= abs_hi;
					acc[4 * n_tile + 3] *= abs_hi;
				}
				row_sum_lo *= abs_lo;
				row_sum_hi *= abs_hi;
				// warpgroup w keeps dims blocks n = 4 w .. 4 w + 3 and hands over the other four
				float4* hand_off = reinterpret_cast<float4*>(smem + Smem::MERGE) + (1 - warpgroup) * 512;
				// (compile-time register indices on both sides of each select: o must stay in registers)
				const bool upper = warpgroup != 0;
#pragma unroll
				for (i32 k = 0; k < 4; ++k)
				{
					const i32 low_dim = 4 * k;      // n = k
					const i32 high_dim = 16 + 4 * k; // n = 4 + k
					hand_off[k * 128 + wg_thread] = upper ? make_float4(acc[low_dim], acc[low_dim + 1], acc[low_dim + 2], acc[low_dim + 3])
											   : make_float4(acc[high_dim], acc[high_dim + 1], acc[high_dim + 2], acc[high_dim + 3]);
				}
				if (warpgroup == 1)
				{
					reinterpret_cast<float2*>(smem + Smem::MERGE + 16384)[wg_thread] = make_float2(row_sum_lo, row_sum_hi);
				}
				__syncthreads();
				const float4* mine = reinterpret_cast<const float4*>(smem + Smem::MERGE) + warpgroup * 512;
				const u32 stage = smem_base + Smem::Q_TILE; // [64 rows][128 B] bf16, 16-B chunks ^ (row & 7)
				const i32 merge_row = 16 * wg_warp + 8 * ((lane >> 3) & 1) + (lane & 7);
#pragma unroll
				for (i32 k = 0; k < 4; k += 2)
				{
					const float4 handed_lo = mine[k * 128 + wg_thread];
					const float4 handed_hi = mine[(k + 1) * 128 + wg_thread];
					f32 own_dims[8];
#pragma unroll
					for (i32 i = 0; i < 8; ++i)
					{
						own_dims[i] = upper ? acc[16 + 4 * k + i] : acc[4 * k + i];
					}
					const i32 stage_chunk = 4 * warpgroup + k + (lane >> 4);
					ptx::StMatrixX4(stage + merge_row * 128 + ((stage_chunk ^ (merge_row & 7)) << 4), ptx::PackBf16(own_dims[0] + handed_lo.x, own_dims[1] + handed_lo.y),
						ptx::PackBf16(own_dims[2] + handed_lo.z, own_dims[3] + handed_lo.w), ptx::PackBf16(own_dims[4] + handed_hi.x, own_dims[5] + handed_hi.y),
						ptx::PackBf16(own_dims[6] + handed_hi.z, own_dims[7] + handed_hi.w));
				}
				f32* staged_sums = reinterpret_cast<f32*>(smem + Smem::MERGE + 16384 + 1024);
				if (warpgroup == 0 && quad_lane == 0)
				{
					const float2 handed_sums = reinterpret_cast<const float2*>(smem + Smem::MERGE + 16384)[wg_thread];
					staged_sums[row_lo] = row_sum_lo + handed_sums.x;
					staged_sums[row_hi] = row_sum_hi + handed_sums.y;
				}
				__syncthreads();
				const u64 tag = static_cast<u64>(static_cast<u32>(epoch + 1)) << 32;
				u64* partial_words = output_words + (kv_head * SPLITS + split) * 64 * 32;
#pragma unroll
				for (i32 k = 0; k < 4; ++k)
				{
					const i32 item = k * 256 + thread; // words 2 (e & 15), + 1 of row e >> 4: each warp stores 512 B in a row
					const i32 row = item >> 4;
					const uint2 staged_pair = *reinterpret_cast<const uint2*>(
						smem + Smem::Q_TILE + row * 128 + ((((item & 15) >> 1) ^ (row & 7)) << 4) + (item & 1) * 8);
					if (live)
					{
						ptx::StoreRelaxedV2(partial_words + row * 32 + 2 * (item & 15), tag | staged_pair.x, tag | staged_pair.y);
					}
				}
				if (live && thread < 64)
				{
					ptx::StoreRelaxed(row_sum_words + (kv_head * SPLITS + split) * 64 + thread, tag | __float_as_uint(staged_sums[thread]));
				}
			}

			// finalize (warp per row, lane = dims 2 lane, 2 lane + 1): poll the SPLITS words until all carry this
			// launch's tag (the dry pass takes whatever it reads), sum in split order, rmsnorm * sigmoid(gate)
			if (finalizer)
			{
				constexpr i32 HEAD_SPLITS = SPLITS; // splits of head h
				const u32 want = static_cast<u32>(epoch + 1);
				const bool sentinel = blockIdx.x == 0 && warp == 0; // + head 1's l words (row 0)
				u64 words[HEAD_SPLITS];
				u64 sum_words[2];
				u64 other_sums[2];
#pragma unroll 1
				for (i32 attempt = 0; attempt < (1 << 20); ++attempt)
				{
#pragma unroll
					for (i32 src_split = 0; src_split < HEAD_SPLITS; ++src_split)
					{
						words[src_split] = ptx::LoadRelaxed(output_words + ((kv_head * HEAD_SPLITS + src_split) * 64 + final_row) * 32 + lane);
					}
					bool all_tagged = true;
#pragma unroll
					for (i32 k = 0; k < 2; ++k)
					{
						const i32 src_split = lane + 32 * k;
						sum_words[k] = src_split < HEAD_SPLITS ? ptx::LoadRelaxed(row_sum_words + (kv_head * HEAD_SPLITS + src_split) * 64 + final_row) : 0;
						other_sums[k] = sentinel && src_split < HEAD_SPLITS ? ptx::LoadRelaxed(row_sum_words + (HEAD_SPLITS + src_split) * 64) : 0;
						all_tagged &= src_split >= HEAD_SPLITS || static_cast<u32>(sum_words[k] >> 32) == want;
						all_tagged &= !sentinel || src_split >= HEAD_SPLITS || static_cast<u32>(other_sums[k] >> 32) == want;
					}
#pragma unroll
					for (i32 src_split = 0; src_split < HEAD_SPLITS; ++src_split)
					{
						all_tagged &= static_cast<u32>(words[src_split] >> 32) == want;
					}
					if (__all_sync(0xffffffffu, all_tagged || !live))
					{
						break;
					}
				}
				f32 out_even = 0.f;
				f32 out_odd = 0.f;
#pragma unroll
				for (i32 src_split = 0; src_split < HEAD_SPLITS; ++src_split)
				{
					const u32 word = static_cast<u32>(words[src_split]);
					out_even += __uint_as_float(word << 16);
					out_odd += __uint_as_float(word & 0xFFFF0000u);
				}
				f32 row_sum = 0.f;
#pragma unroll
				for (i32 k = 0; k < 2; ++k)
				{
					row_sum += lane + 32 * k < HEAD_SPLITS ? __uint_as_float(static_cast<u32>(sum_words[k])) : 0.f;
				}
#pragma unroll
				for (i32 offset = 1; offset < 32; offset <<= 1)
				{
					row_sum += __shfl_xor_sync(0xffffffffu, row_sum, offset);
				}
				const u32 packed = GatedRmsNorm2(out_even, out_odd, __fdividef(v_scale, row_sum), gate_raw);
				if (live)
				{
					*reinterpret_cast<u32*>(params.out + (final_row >> 3) * 1024 + (8 * kv_head + (final_row & 7)) * 64 + 2 * lane) = packed;
				}
			}
			__syncthreads(); // the staging and merge buffers are free for the next pass
		}
		if (blockIdx.x == 0 && thread == 0)
		{
			params.counters[EPOCH] = epoch + 1; // every CTA read the epoch: its partial words carry it
		}
	}

	inline void Launch(Params<TRACE_LANES, f32> params)
	{
		OKC_CUDA_CHECK(okc::Launch<PdlSlidingVerifyAttentionKernel>(
			okc::LaunchSpec{ dim3(2 * SPLITS), dim3(THREADS), Smem::ALLOC, at::cuda::getCurrentCUDAStream(), true }, params));
	}
}

// self_gather_attention_binding.cu
// The decode layer's self-gather attention: the self-gather kernels on the fp32
// qkv projection sums (rounded to bf16 at load), PDL launches. Plans
// (_SELF_GATHER_PLANS): 262 = batch 16 and 32 sliding, q_len 1
// (DecodeAttentionKernel, 4 tiles per CTA, 8 splits, RoPE, index barrier,
// evict_first gathers, one workspace copy; launched while the qkv streams, K/V
// gathers before the wait, the qkv row by one bulk copy after it); 11 = batch 1
// sliding, q_len 8 (PdlSlidingVerifyAttentionKernel: 34 CTAs launched at the
// qkv's entry, everything input-independent before griddepcontrol.wait,
// tagged-word merge in `workspace`, FP16 P). Neither uses a separate partials
// buffer: `workspace` is passed for it.

void decode_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor workspace, torch::Tensor counters, int64_t splits, int64_t window, double qk_scale, int64_t variant)
{
	using attention::self_gather::LaunchDecode;
	using Decode = attention::self_gather::Params<attention::self_gather::DECODE_TRACE_LANES, f32>;
	using Verify = attention::self_gather::Params<attention::self_gather::pdl_sliding_verify::TRACE_LANES, f32>;
	switch (variant)
	{
	case 11:
	{
		Verify params = attention::self_gather::MakeParams<Verify>(
			qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, inv_freq, out, workspace, workspace, counters, qk_scale);
		params.window = static_cast<i32>(window);
		attention::self_gather::pdl_sliding_verify::Launch(params);
		break;
	}
	case 262:
	{
		Decode params = attention::self_gather::MakeParams<Decode>(
			qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, inv_freq, out, workspace, workspace, counters, qk_scale);
		params.splits = static_cast<i32>(splits);
		params.window = static_cast<i32>(window);
		if (params.batch == 16)
		{
			LaunchDecode<attention::self_gather::LayerDecode16SlidingConfig>(params);
		}
		else
		{
			LaunchDecode<attention::self_gather::LayerDecode32SlidingConfig>(params);
		}
		break;
	}
	default:
		OKC_FATAL("decode_attention_run: unknown variant {}", variant);
	}
}

'''
)
_SELF_GATHER_DECLARATIONS = r'''// self_gather_attention_declarations.cpp
#include <torch/extension.h>
void decode_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor ws, torch::Tensor cnt, int64_t nsplit, int64_t window, double qk_scale, int64_t variant);

'''


# Variant: the kernel decode_attention_run launches (the text of
# self_gather_attention_binding.cu above). Every other shape runs the split-KV
# kernel, or at decode 1 sliding the sliding-layer kernel.


# Host side of the self-gather kernels: plan check and workspace. The plan table maps
#   (batch, q_len, sliding) -> (variant, CTAs per request, tiles per CTA (the kernel's compile-time bound)).
#
# Workspace: ws = decode's merge rows (FP32), cnt = tickets and counters (int32); both zero
# at creation. The merge rows and tickets are zero again after every launch (the finalizing
# CTA resets what it used). A verify kernel's epochs persist.
# Its l words sit in ws, tagged with the epoch, and persist too.

_self_gather_WORKSPACE_FLOATS = 1 << 20
_self_gather_COUNTERS = 4096
_self_gather_TILE_KEYS = 64


def _self_gather_plan(data, plans):
    """The plan of this call in `plans`, or None: the self-gather kernels take 16 q / 2 kv heads, head dim 64, page size 1, RoPE
    exactly on sliding layers, and a CTA's share of the longest window / context within the plan's tiles per CTA.
    """
    cfg = data["config"]
    window = cfg["window"]
    if (
        cfg["num_q_heads"] != 16
        or cfg["num_kv_heads"] != 2
        or cfg["head_dim"] != 64
        or cfg["page_size"] != 1
        or bool(window) != bool(cfg["rope_theta"])
    ):
        return None
    q_len = cfg["q_len"]
    plan = plans.get((cfg["batch"], q_len, bool(window)))
    if plan is None:
        return None
    max_pages = data["page_table"].shape[1]
    tiles = -(-(min(window + q_len - 1, max_pages) if window else max_pages) // _self_gather_TILE_KEYS)
    return None if -(-tiles // plan[1]) > plan[2] else plan


def _self_gather_workspace(device):
    """(ws, cnt): the FP32 workspace and int32 counters every self-gather kernel of a module shares, zero at creation."""
    return (
        torch.zeros(_self_gather_WORKSPACE_FLOATS, dtype=torch.float32, device=device),
        torch.zeros(_self_gather_COUNTERS, dtype=torch.int32, device=device),
    )


# (16, 1) as batch 32. (32, 1): bulk merge, index barrier, evict_first. (1, 8):
# PdlSlidingVerifyAttentionKernel, 17 CTAs per KV head of 2 tiles each, tagged-word merge in workspace.
_SELF_GATHER_DECODE_SLIDING = 262
_SELF_GATHER_VERIFY_SLIDING = 11
_SELF_GATHER_PLANS = {
    (16, 1, True): (_SELF_GATHER_DECODE_SLIDING, 8, 4),
    (32, 1, True): (_SELF_GATHER_DECODE_SLIDING, 8, 4),
    (1, 8, True): (_SELF_GATHER_VERIFY_SLIDING, 17, 2),
}


# NVFP4 MoE: _expert_layout_ packs every layout. The stream
# kernel is the mma.sync one (T 33..63, and whatever weights the fast kernels
# refuse), on the stream unit layout (also the sliding-layer kernel's and
# StaticTwoTile's).


# Weight layouts and scratch of the NVFP4 MoE kernels, every name prefixed _expert_layout_.
#
# Each kernel multiplies in its own K and row order, so the layouts reorder codes and scale bytes to match it: stream
# units for the mma.sync kernels, the wgmma-stream copy for the wgmma kernel, one code word format for both.
#
# NVFP4 stays NVFP4: E2M1 codes and E4M3 block scale bytes, reordered; the FP32 global scales and the BF16 post-norm
# weight are used as given. Two things go beyond a reorder, both lossless. A packed copy stores a slice's scale bytes as
# a base byte + 5-bit offsets (byte = base + offset). Where one base cannot hold a slice, it may move an expert's SwiGLU
# intermediate units (W13's gate and up rows with W2's columns, the same y: _expert_layout_fit_scale_units).
# Expert e of a weights dict is local expert e of the kernels; every packer covers experts 0..31 of the dict it gets.
#
# Code words (every kernel): one int32 holds the 8 E2M1 codes one lane needs for one m16n8k16 step, placed for DQ7, the
# name of the decode ptx::DecodeE2m1 (7 ALU ops + 2 IMAD.SHL). The stream units and the wgmma-stream copy share the same
# words (_expert_layout_code_words). Word (w, c, g, t, s) of 16-row block rb:
#   rows    16 rb + g in registers R = 0, 2; 16 rb + g + 8 in R = 1, 3
#   K       512 w + 64 c + 16 t + 4 s + j, with j = 2 (R >> 1) + upper bf16 half
#   lane    (g, t), which thus owns 16-K scale block 4 (8 w + c) + t for a whole 64-K group
# _expert_layout_DQ7_POSITIONS[(R, upper half, code bit)] is the bit of a code in the word: DecodeE2m1 reads R0 = word,
# R1 = word << 4, R2 = rotl(word, 10), R3 = word << 6 (rotl 14 for the e1 bits), masking output bits 6, 7, 8, 15 (+16).
# The activations follow this K order (registers for mma.sync, the B tile for wgmma). Layouts:
#   stream units   [expert][16-row unit][16 stages][2048 B words (c4, lane, s) + 256 B scales (lane, c4, row g / g + 8)]
#                  W13 units are 8 gate + the matching 8 up rows (_expert_layout_gate_up_rows), W2 units 16 consecutive rows; read by
#                  the stream kernel, StaticOneTile and StaticTwoTile
#   StaticOneTile packed   _expert_layout_static_packed_units: the stream units with each warp slice's scale bytes as 5-bit
#                  offsets; a slice too wide for its one base byte moves that expert's intermediate units
#                  (_expert_layout_static_moved_expert)
#   wgmma-stream   [256-row unit][16 stages][4 warpgroups][8 KB words (grp, warp, lane, s) + 1 KB scales (grp, warp, g, t, h)],
#                  then _expert_layout_wgmma_pack_scales: each warp slice's scale bytes as 5-bit offsets, 8864 B per
#                  warpgroup, one 35,456 B bulk copy per stage. A slice too wide for one base byte gets one per half of its
#                  rows; a half still too wide moves that expert's intermediate units (_expert_layout_fit_scale_units)

_expert_layout_HIDDEN = 4096  # d_hidden = d_expert (the kernels are specialized for it)
_expert_layout_LOCAL_EXPERTS = 32  # local experts (the kernels' route bitmasks)
_expert_layout_STREAM_MAX_TOKENS = 512  # stream kernel: tokens per launch (its MAX_TOKENS; sizes its scratch)
_expert_layout_WGMMA_MIN_TOKENS = 64  # wgmma-stream kernel: okc::MIN_TOKENS <= M <= okc::MAX_TOKENS
_expert_layout_WGMMA_MAX_TOKENS = 384  # sizes its tables and scratch; a larger batch runs in chunks
_expert_layout_WGMMA_FIXUP_SLOTS = 160  # okc::FIXUP_SLOTS per phase: the kernel needs >= grid + 1
_expert_layout_STATIC_MAX_TOKENS = 32  # StaticOneTile and StaticTwoTile: the tokens their scratch holds
_expert_layout_SCALE_SPAN = 31  # the widest span of scale bytes a packed copy's 5-bit offsets hold


def _expert_layout_dq7_positions():
    pos = {}
    for register in range(4):
        for upper_half in range(2):
            for code_bit, output_bit in enumerate((6, 7, 8, 15)):
                rotation = (0, 28, 22, 18 if code_bit == 2 else 26)[register]
                pos[(register, upper_half, code_bit)] = (output_bit + 16 * upper_half + rotation) % 32
    assert sorted(pos.values()) == list(range(32))
    return pos


_expert_layout_DQ7_POSITIONS = _expert_layout_dq7_positions()


def _expert_layout_words_from_codes(code):
    """int32 words from code(register, upper_half) -> int64 tensor of E2M1 codes (one per word), each placed at _expert_layout_DQ7_POSITIONS."""
    word = None
    for register in range(4):
        for upper_half in range(2):
            codes = code(register, upper_half)
            if word is None:
                word = torch.zeros(codes.shape, dtype=torch.int64, device=codes.device)
            for code_bit in range(4):
                word |= ((codes >> code_bit) & 1) << _expert_layout_DQ7_POSITIONS[
                    (register, upper_half, code_bit)
                ]
    return torch.where(word >= 2**31, word - 2**32, word).to(torch.int32)


def _expert_layout_code_words(codes, rows):
    """codes uint8 [R0, K/2] of one expert (two codes per byte, low first), rows: row order (R rows) -> int32
    [R/16, 8 (w), 8 (c), 8 (g), 4 (t), 4 (s)], the shared code words of the header comment."""
    row_codes = codes.index_select(0, rows)
    nibbles = torch.stack((row_codes & 0xF, row_codes >> 4), -1).reshape(row_codes.shape[0], -1)
    ordered = (
        nibbles.view(-1, 2, 8, 8, 8, 4, 4, 4).permute(0, 3, 4, 2, 5, 6, 1, 7).to(torch.int64)
    )  # rb, w, c, g, t, s, h, j
    return _expert_layout_words_from_codes(
        lambda register, upper_half: ordered[..., register & 1, 2 * (register >> 1) + upper_half]
    ).contiguous()


def _expert_layout_gate_up_rows(dev):
    """W13 row order of every layout: per 16-row block 8 gate rows then the matching 8 up rows."""
    row_block = torch.arange(_expert_layout_HIDDEN // 8, device=dev)
    row_in_block = torch.arange(8, device=dev)
    return torch.stack(
        (
            8 * row_block[:, None] + row_in_block[None, :],
            _expert_layout_HIDDEN + 8 * row_block[:, None] + row_in_block[None, :],
        ),
        1,
    ).reshape(-1)


def _expert_layout_scales_prmt_exact(*scale_tensors):
    """The PRMT scale build of a kernel's fast path (one byte permute + one IMAD from an E4M3 byte to a BF16 value) is
    exact only when every block-scale byte is a positive normal E4M3 value (0x08..0x7E); otherwise the weights need an
    exact scale decode."""
    for scale in scale_tensors:
        scale_bytes = scale.contiguous().view(torch.uint8)
        if bool(((scale_bytes < 0x08) | (scale_bytes > 0x7E)).any()):
            return False
    return True


def _expert_layout_pack_stream_units(codes, scales, rows):
    """One expert's matrix -> stream units uint8 [R/16, 36864]."""
    n_units = rows.numel() // 16
    code_bytes = _expert_layout_code_words(codes, rows).view(torch.uint8).view(n_units, 16, 2048)
    row_scales = scales.view(torch.uint8).index_select(0, rows)
    scale_bytes = (
        row_scales.reshape(n_units, 2, 8, 16, 4, 4)
        .permute(0, 3, 2, 5, 4, 1)
        .contiguous()
        .view(n_units, 16, 256)
    )  # U, st, g, t, c4, rho
    return torch.cat((code_bytes, scale_bytes), dim=2).contiguous().view(n_units, 36864)


def _expert_layout_pack_wgmma_units(codes, scales, rows):
    """One expert's matrix -> wgmma-stream copy uint8 [R/256 * 16 * 4 * 9216]: warpgroup q owns rows 64 q..64 q + 63 of a
    256-row unit; stage st holds k16 steps 16 st + 4 grp + s (lane (g, t) multiplies by one 16-K scale block in all 4
    steps of a 64-K group)."""
    n_rows = rows.numel()
    n_blocks, n_wgmma_units = n_rows // 16, n_rows // 256
    words = _expert_layout_code_words(codes, rows).view(n_blocks, 8, 8, 8, 4, 4)  # rb16, w8, c8, g, t, s
    words = (
        words.permute(0, 1, 2, 5, 3, 4).contiguous().view(n_blocks, 256, 32)
    )  # rb16, k16 step (w8, c8, s), lane (g, t)
    words = words.view(n_wgmma_units, 4, 4, 16, 4, 4, 32)  # ub, q, warp, st, grp, s, lane
    words = words.permute(0, 3, 1, 4, 2, 6, 5).contiguous()  # ub, st, q, grp, warp, lane, s
    code_bytes = words.view(torch.uint8).view(n_wgmma_units, 16, 4, 8192)
    scale_bytes = scales.view(torch.uint8).index_select(0, rows)  # [R, 256]: one byte per row per 16 K
    scale_bytes = scale_bytes.view(n_wgmma_units, 4, 4, 2, 8, 16, 4, 4)  # ub, q, warp, h, g, st, grp, t
    scale_bytes = (
        scale_bytes.permute(0, 5, 1, 6, 2, 4, 7, 3).contiguous().view(n_wgmma_units, 16, 4, 1024)
    )  # ub, st, q, grp, warp, g, t, h
    return torch.cat([code_bytes, scale_bytes], dim=3).contiguous().view(-1)


def _expert_layout_stream_state(weights, exact, max_tokens=_expert_layout_STREAM_MAX_TOKENS):
    """The stream kernel's state for local experts 0..31: units w13 [32, 512, 36864] / w2 [32, 256, 36864], global
    scales and norm weight as given (indexed by local id), scratch, all valid for a first call. exact: the weights fail
    _expert_layout_scales_prmt_exact (launch the exact build). max_tokens: the caller's largest launch (<= the kernel's MAX_TOKENS);
    inter / expert_rows are only touched at route rows < 8 M and sized by it, the counters and sums of squares by MAX_TOKENS.
    """
    assert 0 < max_tokens <= _expert_layout_STREAM_MAX_TOKENS
    dev = weights["w13"].device
    rows13 = _expert_layout_gate_up_rows(dev)
    rows2 = torch.arange(_expert_layout_HIDDEN, device=dev)
    max_routes = _expert_layout_STREAM_MAX_TOKENS * 8
    max_contexts = 32 + max_routes // 16
    return {
        "w13": torch.stack(
            [
                _expert_layout_pack_stream_units(weights["w13"][e], weights["w13_sf"][e], rows13)
                for e in range(_expert_layout_LOCAL_EXPERTS)
            ]
        ),
        "w2": torch.stack(
            [
                _expert_layout_pack_stream_units(weights["w2"][e], weights["w2_sf"][e], rows2)
                for e in range(_expert_layout_LOCAL_EXPERTS)
            ]
        ),
        "w13_gs": weights["w13_gs"].float().contiguous(),
        "w2_gs": weights["w2_gs"].float().contiguous(),
        "norm_weight": weights["post_norm_w"].contiguous(),
        # NaN sentinel (0xFFFF): GEMM2 consumers poll for GEMM1 results; the kernel restores it after use
        "inter": torch.full((8 * max_tokens, _expert_layout_HIDDEN), -1, dtype=torch.int16, device=dev).view(
            torch.bfloat16
        ),
        "expert_rows": torch.empty((8 * max_tokens, _expert_layout_HIDDEN), dtype=torch.float32, device=dev),
        "sum_squares": torch.zeros(
            (2 * max_routes,), dtype=torch.float32, device=dev
        ),  # one copy per launch parity
        # [0] CTAs started, [1] launch parity, then from 128 two sets (one per launch parity) of done2[32] | ctr[2][max_contexts]
        "counters": torch.zeros((128 + 2 * (32 + 2 * max_contexts),), dtype=torch.int32, device=dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        "exact": int(exact),
    }


def _expert_layout_stream_gemm1_loads(m):
    """Weight loads in flight per CTA in the stream kernel's GEMM1 at m tokens (a shape-only choice): at large m (compute-bound,
    many contexts) one load in flight is faster."""
    return 1 if m >= 128 else 2


def _expert_layout_fit_scale_units(row_low, row_high, w2_ranges):
    """One expert's scale bytes as int32 -> (units [4096], blocks [256]): the order of the SwiGLU's intermediate units and of
    W2's 16-column scale blocks after which every range of bytes that shares a base byte in a packed copy spans at most
    _expert_layout_SCALE_SPAN; None if no such order is found. A packed copy's slices hold 256 / n_slices scale blocks.
    row_low, row_high [ranges per warp, unit, n_slices]: each unit's smallest and largest byte of W13 in a range and slice.
    w2_ranges [range, row, block]: W2's bytes, rows grouped by the range that holds them.

    y = W2 (silu(gate) * up) does not care about the units' order: unit u moved to position p, in W13's gate and up rows and
    in W2's columns, gives the same y in other FP32 summation orders, from the same numbers. W2's 16 columns of a block share
    a scale, so a unit stays in its block. A slice of W13 changes when two units of a block change warps (W2's scale bytes
    do not move); a slice of W2 changes when two blocks change slices (W13's slices move whole). So the two searches do
    not disturb each other. Left without a fit: extremes in one unit's rows of a W13 range and slice, or in one W2 block
    and range."""
    dev = row_low.device
    n_slices = row_low.shape[2]
    slice_blocks = 256 // n_slices
    units = torch.arange(_expert_layout_HIDDEN, device=dev)
    warp_low = row_low.view(-1, 512, 8, n_slices).amin(2)
    warp_high = row_high.view(-1, 512, 8, n_slices).amax(2)
    wide_warps = (warp_high - warp_low > _expert_layout_SCALE_SPAN).any(dim=(0, 2)).nonzero().view(-1)
    for block in (wide_warps // 2).unique().tolist():
        first_unit = 16 * block
        low, high = row_low[:, first_unit : first_unit + 16], row_high[:, first_unit : first_unit + 16]
        clash = (high[:, :, None] - low[:, None, :] > _expert_layout_SCALE_SPAN).any(dim=(0, 3))
        clash = (clash | clash.T).tolist()
        for mask in range(65536):  # the first split of the block's 16 units into two warps of 8 with no clash
            warp0 = [u for u in range(16) if mask >> u & 1]
            warp1 = [u for u in range(16) if not mask >> u & 1]
            if len(warp0) == 8 and not any(
                clash[a][b] for warp in (warp0, warp1) for a in warp for b in warp
            ):
                units[first_unit : first_unit + 16] = first_unit + torch.tensor(warp0 + warp1, device=dev)
                break
        else:
            return None
    low, high = w2_ranges.amin(1), w2_ranges.amax(1)  # range, block

    def fits(members):
        return bool((high[:, members].amax(1) - low[:, members].amin(1) <= _expert_layout_SCALE_SPAN).all())

    def slice_members(index):
        return blocks[slice_blocks * index : slice_blocks * (index + 1)]

    blocks = torch.arange(256, device=dev)
    wide_slices = [index for index in range(n_slices) if not fits(slice_members(index))]
    while wide_slices:
        index = wide_slices.pop()
        members = slice_members(index).clone()
        swap = None
        # move one block of this slice out, in exchange for one of a slice it leaves fitting
        for i in range(slice_blocks):
            rest = torch.cat((members[:i], members[i + 1 :]))
            if not fits(rest):
                continue
            for other in range(256):
                if other // slice_blocks == index or not fits(torch.cat((rest, blocks[other : other + 1]))):
                    continue
                there = slice_members(other // slice_blocks).clone()
                there[other % slice_blocks] = members[i]
                if fits(there):
                    swap = slice_blocks * index + i, other
                    break
            if swap is not None:
                break
        if swap is None:
            return None
        blocks[list(swap)] = blocks[list(swap[::-1])]
        wide_slices = [other for other in wide_slices if other != swap[1] // slice_blocks]
    return units.view(256, 16)[blocks].view(-1), blocks


def _expert_layout_move_units(codes13, sf13, codes2, sf2, units, blocks):
    """One expert's W13 and W2 codes and scale bytes (uint8) in the order of _expert_layout_fit_scale_units."""
    rows = torch.cat((units, _expert_layout_HIDDEN + units))
    codes = torch.stack((codes2 & 0xF, codes2 >> 4), -1).flatten(1).index_select(1, units)
    return (
        codes13.index_select(0, rows),
        sf13.index_select(0, rows),
        codes[:, ::2] | (codes[:, 1::2] << 4),
        sf2.index_select(1, blocks),
    )


def _expert_layout_wgmma_expert(codes13, sf13, codes2, sf2):
    """One expert's W13 and W2 codes and scale bytes for the wgmma-stream copy: as given unless a half of a warp slice spans
    more than _expert_layout_SCALE_SPAN (and then in the order of _expert_layout_fit_scale_units, if it finds one). Slices:
    8 gate + 8 up rows of W13 and 16 rows of W2 x the 16 scale blocks of a stage, with one base per half of those rows.

    Weights with widely varying block scales get here. With no order found the expert stays as given, the packed copy
    then refuses (None) and the host runs the stream kernel: exact, slower."""
    sf13, sf2 = sf13.view(torch.uint8), sf2.view(torch.uint8)
    halves13 = sf13.int().view(2, 512, 8, 16, 16)
    halves2 = sf2.int().view(512, 8, 16, 16)
    if (halves13.amax(dim=(2, 4)) - halves13.amin(dim=(2, 4))).max() <= _expert_layout_SCALE_SPAN and (
        halves2.amax(dim=(1, 3)) - halves2.amin(dim=(1, 3))
    ).max() <= _expert_layout_SCALE_SPAN:
        return codes13, sf13, codes2, sf2
    row_scales = sf13.int().view(2, _expert_layout_HIDDEN, 16, 16)  # gate / up, unit, stage, block
    order = _expert_layout_fit_scale_units(
        row_scales.amin(3), row_scales.amax(3), sf2.int().view(512, 8, 256)
    )
    if order is None:
        return codes13, sf13, codes2, sf2
    return _expert_layout_move_units(codes13, sf13, codes2, sf2, *order)


def _expert_layout_wgmma_weights(weights):
    """The wgmma-stream copies of W13 / W2 for local experts 0..31 (both flat uint8)."""
    dev = weights["w13"].device
    rows13 = _expert_layout_gate_up_rows(dev)
    rows2 = torch.arange(_expert_layout_HIDDEN, device=dev)
    w13, w2 = [], []
    for e in range(_expert_layout_LOCAL_EXPERTS):
        codes13, sf13, codes2, sf2 = _expert_layout_wgmma_expert(
            weights["w13"][e], weights["w13_sf"][e], weights["w2"][e], weights["w2_sf"][e]
        )
        w13.append(_expert_layout_pack_wgmma_units(codes13, sf13, rows13))
        w2.append(_expert_layout_pack_wgmma_units(codes2, sf2, rows2))
    return torch.cat(w13), torch.cat(w2)


def _expert_layout_wgmma_pack_scales(w):
    """A flat wgmma-stream copy (pieces of 8192 B codes + 1024 B scales [grp][warp][g][t][h]) -> the kernel's copy (pieces of 8864 B),
    or None if a half (h) of a warp slice spans more than 31. Per warp slice: low words [lane] u32 (offsets of groups 0..2:
    h = 0 at bit 5 grp, h = 1 at bit 16 + 5 grp; bits 3, 4 of group 3's h = 1 offset at bits 15, 31), high bytes [lane] (group 3:
    h = 0 in bits 0..4, bits 0..2 of h = 1 in bits 5..7), then u32 {bf16x2(base byte -> scale * 2^64)}, 4 B pad. The base byte
    is the slice's smallest, or each half's smallest (low half of the u32: h = 0) if the slice spans more than 31. Lossless:
    byte = base + offset."""
    pieces = w.reshape(-1, 9216)
    n = pieces.shape[0]
    scale_bytes = (
        pieces[:, 8192:]
        .reshape(n, 4, 4, 8, 4, 2)
        .permute(0, 2, 3, 4, 1, 5)
        .reshape(n, 4, 32, 4, 2)
        .to(torch.int32)
    )  # warp, lane, grp, h
    base = scale_bytes.amin(dim=(2, 3, 4), keepdim=True)
    wide = scale_bytes.amax(dim=(2, 3, 4), keepdim=True) - base > _expert_layout_SCALE_SPAN
    base = torch.where(wide, scale_bytes.amin(dim=(2, 3), keepdim=True), base)
    offsets = (scale_bytes - base).to(torch.int64)
    if int(offsets.max()) > _expert_layout_SCALE_SPAN:
        return None
    low = ((offsets[..., 3, 1] >> 3 & 1) << 15) | ((offsets[..., 3, 1] >> 4 & 1) << 31)
    for grp in range(3):
        low |= (offsets[..., grp, 0] << (5 * grp)) | (offsets[..., grp, 1] << (16 + 5 * grp))
    low = torch.stack([(low >> (8 * i)) & 255 for i in range(4)], -1).to(torch.uint8).reshape(n, 4, 128)
    high = (offsets[..., 3, 0] | ((offsets[..., 3, 1] & 7) << 5)).to(torch.uint8)
    # a normal E4M3 byte b is the BF16 value scale * 2^64 with bits b * 16 + 0x5C00
    scale_base = base.view(n, 4, 2).to(torch.int64) * 16 + 0x5C00
    base0, base1 = scale_base[..., 0], scale_base[..., 1]
    zeros = torch.zeros_like(base0)
    tail = torch.stack([base0 & 255, base0 >> 8, base1 & 255, base1 >> 8, zeros, zeros, zeros, zeros], -1).to(
        torch.uint8
    )
    return torch.cat((pieces[:, :8192], torch.cat((low, high, tail), -1).reshape(n, 672)), 1).reshape(-1)


def _expert_layout_wgmma_scratch(dev):
    """The wgmma-stream kernel's scratch (okc::SCRATCH_INTS / FLOATS / BF16), zero: a valid first-call state. [0] int32 counters,
    gathered_rows; [1] fp32 route_out, stream-K fixups (_expert_layout_WGMMA_FIXUP_SLOTS per phase), gemm1_done; [2] bf16 gathered_x and inter (the SwiGLU
    output), wgmma B layout."""
    max_routes = _expert_layout_WGMMA_MAX_TOKENS * 8
    jobs = 32 + max_routes // 64 + 8  # okc::MAX_JOBS (jobs of okc::MAX_JOB_TOKENS = 64)
    fixup_floats = (
        2 * _expert_layout_WGMMA_FIXUP_SLOTS * 4 * 4096 + 2 * _expert_layout_WGMMA_FIXUP_SLOTS * 4 + jobs * 16
    )
    activation_rows = max_routes + 8 * jobs  # okc::MAX_PADDED_ROWS
    return [
        torch.zeros(8 + jobs, dtype=torch.int32, device=dev),
        torch.zeros(max_routes * _expert_layout_HIDDEN + fixup_floats, dtype=torch.float32, device=dev),
        torch.zeros(2 * activation_rows * _expert_layout_HIDDEN, dtype=torch.bfloat16, device=dev),
    ]


def _expert_layout_static_packed_units(units):
    """Stream units uint8 [..., 36864] of one matrix -> packed units uint8 [..., 35456], or None if a warp slice's
    scale bytes span more than 31. Warp w (K slice of stage chunks 2 w, 2 w + 1) at w * 4432: 4096 B codes [c8][lane][4 words],
    256 B low [lane] u64 + 64 B high [lane] u16: its 16 scale bytes (i = 2 c + rho) as 5-bit offsets at bit 5 i, 16 B
    {bf16x2(smallest byte -> scale * 2^64), 0, 0, 0}. Lossless: byte = smallest + offset."""
    shape = units.shape[:-1]
    unit_stages = units.reshape(-1, 16, 2304)
    n = unit_stages.shape[0]
    codes = unit_stages[:, :, :2048].reshape(n, 8, 4096)
    scale_bytes = (
        unit_stages[:, :, 2048:]
        .reshape(n, 8, 2, 32, 8)
        .permute(0, 1, 3, 2, 4)
        .reshape(n, 8, 32, 16)
        .to(torch.int64)
    )
    base = scale_bytes.amin(dim=(2, 3))
    offsets = scale_bytes - base[:, :, None, None]
    if int(offsets.max()) > _expert_layout_SCALE_SPAN:
        return None
    packed_words = torch.zeros((n, 8, 32, 3), dtype=torch.int64, device=units.device)
    for i in range(16):
        word, shift = (5 * i) // 32, (5 * i) % 32
        packed_words[..., word] |= (offsets[..., i] << shift) & 0xFFFFFFFF
        if shift > 27:
            packed_words[..., word + 1] |= offsets[..., i] >> (32 - shift)
    low = (
        torch.stack([(packed_words[..., j // 4] >> (8 * (j % 4))) & 255 for j in range(8)], -1)
        .to(torch.uint8)
        .reshape(n, 8, 256)
    )
    high = (
        torch.stack(((packed_words[..., 2] & 255), (packed_words[..., 2] >> 8)), -1)
        .to(torch.uint8)
        .reshape(n, 8, 64)
    )
    scale_base = base * 16 + 0x5C00  # BF16 bits of scale * 2^64, see _expert_layout_wgmma_pack_scales
    tail = torch.zeros((n, 8, 16), dtype=torch.uint8, device=units.device)
    tail[..., 0] = tail[..., 2] = (scale_base & 255).to(torch.uint8)
    tail[..., 1] = tail[..., 3] = (scale_base >> 8).to(torch.uint8)
    return torch.cat((codes, low, high, tail), -1).reshape(*shape, 35456)


def _expert_layout_static_moved_expert(codes13, sf13, codes2, sf2):
    """An expert with a warp slice (8 gate + 8 up rows of W13, 16 rows of W2 x 32 scale blocks) too wide for its one base byte ->
    its packed units (W13, W2) in the order of _expert_layout_fit_scale_units, (None, None) if that finds no order:
    extremes in one unit's gate and up rows and one warp, or in one W2 block and slice. The host then runs StaticTwoTile:
    exact, slower."""
    sf13, sf2 = sf13.view(torch.uint8), sf2.view(torch.uint8)
    row_scales = sf13.int().view(2, _expert_layout_HIDDEN, 8, 32)  # gate / up, unit, warp, block
    order = _expert_layout_fit_scale_units(
        row_scales.amin(dim=(0, 3))[None], row_scales.amax(dim=(0, 3))[None], sf2.int().view(256, 16, 256)
    )
    if order is None:
        return None, None
    codes13, sf13, codes2, sf2 = _expert_layout_move_units(codes13, sf13, codes2, sf2, *order)
    rows13 = _expert_layout_gate_up_rows(sf13.device)
    rows2 = torch.arange(_expert_layout_HIDDEN, device=sf2.device)
    return (
        _expert_layout_static_packed_units(_expert_layout_pack_stream_units(codes13, sf13, rows13)),
        _expert_layout_static_packed_units(_expert_layout_pack_stream_units(codes2, sf2, rows2)),
    )


def _expert_layout_static_scratch(dev):
    """StaticOneTile's and StaticTwoTile's scratch, zero (clean counters, no valid tags: a valid first call; the kernel re-zeroes what it needs
    between launches): [0] int32 8 counters + 2 x MAX_CTX (64) done counters; [1] 64-bit (value, launch tag) words in an
    fp32 tensor: per-unit sums of squares (rows x 256 GEMM2 units), then the GEMM2 rows (rows x 4096); [2] bf16 inter
    (rows x 4096); rows = 8 x the largest launch."""
    rows = _expert_layout_STATIC_MAX_TOKENS * 8
    return [
        torch.zeros(8 + 2 * 64, dtype=torch.int32, device=dev),
        torch.zeros(2 * rows * (256 + _expert_layout_HIDDEN), dtype=torch.float32, device=dev),
        torch.zeros(rows * _expert_layout_HIDDEN, dtype=torch.bfloat16, device=dev),
    ]


_MOE_NVFP4_EXPERT_EPILOGUE_CUH = r'''// moe/nvfp4_expert_epilogue.cuh
// Epilogue arithmetic of every MoE kernel.

namespace okc
{
	// The bias still in a GEMM's FP32 accumulators: codes decode as e2m1 * 2^-126
	// and the scale pair multiplies by block scale * 2^64, which keeps every product
	// in BF16's range. The epilogue undoes it with the global scale.
	constexpr f32 TWO62 = 4.611686018427388e18f;

	// value summed over the warp's 8 row groups (lane = 4 row + t): one t's total
	// for a whole 16-row unit.
	__device__ __forceinline__ f32 SumOverRowGroups(f32 value)
	{
		value += __shfl_xor_sync(0xffffffffu, value, 4);
		value += __shfl_xor_sync(0xffffffffu, value, 8);
		value += __shfl_xor_sync(0xffffffffu, value, 16);
		return value;
	}

	// SwiGLU of one (gate, up) pair: silu(gate) * up, by the fast built-in divide
	// and exp, accurate to BF16 precision. Every caller rounds the result to BF16.
	__device__ __forceinline__ f32 SwiGlu(f32 gate, f32 up)
	{
		return __fdividef(gate, 1.f + __expf(-gate)) * up;
	}
}

'''
_MOE_NVFP4_EXPERT_UNIT_CUH = r'''// moe/nvfp4_expert_unit.cuh
// The stream-unit engine of the stream kernel and StaticTwoTile: the unit layout,
// the per-warp unit MMA, the GEMM epilogue stores, the slot-tag and item-info
// protocol and the bounded counter spin. Everything is __forceinline__ in an
// anonymous namespace: each kernel's translation unit gets its own copy, exactly as
// if it were written inline.
//
// An n-tile is the 8 activation rows (tokens) one m16n8k16 mma.sync step multiplies.

namespace
{
	namespace ptx = okc::ptx;

	constexpr i32 HIDDEN_DIM = 4096;           // d_hidden = d_expert
	constexpr i32 UNIT_BYTES = 36864;  // one unit: 16 rows x K 4096, codes + scales
	constexpr i32 W13_UNITS = 512, W2_UNITS = 256; // units per expert: W13 (8 gate + 8 up rows each), W2 (16 rows each)
	constexpr i32 MAX_TILES = 2;             // max n-tiles per context
	constexpr i32 CONTEXT_TOKENS = 8 * MAX_TILES;     // tokens per context

	// The stream unit layout (_expert_layout_pack_stream_units)
	// A 16-row block (W13: 8 gate rows + the matching 8 up rows; W2: 16 consecutive rows) over the full K = 4096 is one
	// 36,864 B unit, stored as 16 stage chunks of 256 K x 2304 B: 2048 B of code words [c4 (64-K chunk)][lane][4 words s]
	// then 256 B of raw E4M3 scale bytes [lane][c4][rho (row g / g + 8)]. Lane (g, t) of chunk c4 owns the 16-K block
	// c4 * 4 + t: word s holds rows g and g + 8 at K = 16 t + 4 s + {0, 1} (MMA k 2t, 2t+1) and + {2, 3} (MMA k 2t+8, 2t+9),
	// i.e. a fixed permutation of K inside each 64-K chunk that the activations follow (registers for mma.sync, the smem B
	// tile for wgmma). Code bits are placed for the DQ7 decode, 7 ALU ops + 2 IMAD.SHL per word: the fewest for a
	// shift, rotate and mask decode.
	constexpr i32 CHUNK_BYTES = 2304; // one 256-K stage chunk of a unit
	// Fragments: ptx::DecodeE2m1 (DQ7 decode, values e2m1 * 2^-126, exact; 0.5 is a bf16 subnormal that mul.bf16x2
	// keeps) and ptx::ScalePair<EXACT> (scale bytes of rows g, g + 8 -> bf16x2 scale * 2^64; the fast build is exact
	// for positive normal E4M3 bytes 0x08..0x7E only, EXACT for any finite byte).

	// One 16-row unit, this warp's 512-wide K slice (stage chunks 2 consumer_warp, 2 consumer_warp + 1), TILES n-tiles of tokens.
	template<i32 TILES, bool EXACT>
	__device__ __forceinline__ void ComputeUnit(
		const u8* slot, i32 consumer_warp, i32 lane, u32 k16, const u32 (&B)[MAX_TILES][8][8], f32 (&acc)[MAX_TILES][4])
	{
		f32 ac[TILES][4][4]; // independent accumulator chain per MMA step j
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				ac[tile][j][0] = ac[tile][j][1] = ac[tile][j][2] = ac[tile][j][3] = 0.f;
			}
		const u8* code_base = slot + 2 * consumer_warp * CHUNK_BYTES + lane * 16;
		const uint2 scales0 = *reinterpret_cast<const uint2*>(slot + 2 * consumer_warp * CHUNK_BYTES + 2048 + lane * 8);
		const uint2 scales1 = *reinterpret_cast<const uint2*>(slot + (2 * consumer_warp + 1) * CHUNK_BYTES + 2048 + lane * 8);
		uint4 next_codes = *reinterpret_cast<const uint4*>(code_base);
#pragma unroll
		for (i32 c = 0; c < 8; ++c)
		{
			const uint4 codes = next_codes;
			if (c < 7)
			{
				next_codes = *reinterpret_cast<const uint4*>(code_base + ((c + 1) >> 2) * CHUNK_BYTES + ((c + 1) & 3) * 512);
			}
			const u32 scale_word = c < 2 ? scales0.x : c < 4 ? scales0.y : c < 6 ? scales1.x : scales1.y;
			const u32 scale_pair = ptx::ScalePair<EXACT>(scale_word, (u32)(c & 1) * 2u, k16);
			const u32 code_words[4] = { codes.x, codes.y, codes.z, codes.w };
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				u32 r0, r1, r2, r3;
				ptx::DecodeE2m1(code_words[j], r0, r1, r2, r3);
				const u32 a0 = ptx::MulBf16x2Low(r0, scale_pair), a1 = ptx::MulBf16x2High(r1, scale_pair), a2 = ptx::MulBf16x2Low(r2, scale_pair),
						  a3 = ptx::MulBf16x2High(r3, scale_pair);
#pragma unroll
				for (i32 tile = 0; tile < TILES; ++tile)
				{
					ptx::MmaBf16(ac[tile][j], a0, a1, a2, a3, B[tile][c][2 * j], B[tile][c][2 * j + 1]);
				}
			}
		}
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				acc[tile][i] = (ac[tile][0][i] + ac[tile][1][i]) + (ac[tile][2][i] + ac[tile][3][i]);
			}
	}

	// Item info word: [31] end-of-stream sentinel (negative), [30] phase, [27:19] context, [15:0] unit. A run of items
	// with equal info >> 16 (phase, context) shares its activations.
	__device__ __forceinline__ i32 MakeInfo(i32 phase, i32 ctx, i32 unit)
	{
		return (phase << 30) | (ctx << 19) | unit;
	}

	__device__ __forceinline__ i32 InfoPhase(i32 info)
	{
		return (info >> 30) & 1;
	}

	__device__ __forceinline__ i32 InfoContext(i32 info)
	{
		return (info >> 19) & 511;
	}

	__device__ __forceinline__ i32 InfoUnit(i32 info)
	{
		return info & 0xFFFF;
	}

	// Slot tags: the producer publishes (item index k + 1) << 32 | info before the slot's bulk copy; consumers spin on it.
	__device__ __forceinline__ void StoreTag(u64* tag, i32 k, i32 info)
	{
		ptx::StoreVolatileShared(ptx::SharedAddress(tag), ((u64)(u32)(k + 1) << 32) | (u32)info);
	}

	__device__ __forceinline__ i32 LoadTag(const u64* tag, i32 k) // unbounded
	{
		u64 tag_word;
		do
		{
			tag_word = ptx::LoadVolatileShared(ptx::SharedAddress(tag));
		} while ((u32)(tag_word >> 32) != (u32)(k + 1));
		return (i32)(u32)tag_word;
	}

	// Acquire-poll a global counter until it reaches target; bounded (~0.5 s): on a bug it gives up and the result is
	// wrong, with no signal. This wait does not hang; LoadTag and the mbarrier waits can.
	__device__ __forceinline__ void SpinUntilCounterReaches(const u32* counter, u32 target)
	{
		const u64 start_time = ptx::GlobalTimer();
		while (ptx::LoadAcquire(counter) < target)
		{
			__nanosleep(64);
			if (ptx::GlobalTimer() - start_time > 500000000ull)
			{
				break;
			}
		}
	}

	// Sentinel handoff: the GEMM1 output buffer `inter` is pre-filled with a NaN sentinel (0xFFFF, never produced by
	// SwiGLU of finite values); GEMM2 consumers poll their own K-slice of it instead of waiting for counters (no fence on
	// the critical path), and the final pass restores the sentinel for the next call.

	// Epilogue math + stores for one 16-row unit and `rows` route rows from first_row. partials[tile] holds (row g, token 2 t),
	// (row g, 2 t + 1), (row g + 8, 2 t), (row g + 8, 2 t + 1). Phase 0: SwiGLU into inter. Phase 1: (1 + w) x global-scaled rows
	// into route_out, plus their sums of squares, added with FP32 atomics in completion order: a run-to-run difference in the
	// last bits of a route's norm.
	template<i32 TILE_CAPACITY>
	__device__ __forceinline__ void EpilogueStore(__nv_bfloat16* inter, f32* route_out, i32 phase, i32 unit, i32 rows, i32 first_row,
		const float4 (&partials)[TILE_CAPACITY], i32 tiles, i32 lane, f32 scale, f32 norm_low, f32 norm_high, f32* squares)
	{
		const i32 lane_row = lane >> 2, block = lane & 3;
		if (phase == 0)
		{
			const i32 column = 8 * unit + lane_row;
#pragma unroll
			for (i32 tile = 0; tile < TILE_CAPACITY; ++tile)
			{
				if (tile < tiles)
				{
					const i32 token0 = tile * 8 + 2 * block;
					const f32 gate0 = partials[tile].x * scale, gate1 = partials[tile].y * scale, up0 = partials[tile].z * scale, up1 = partials[tile].w * scale;
					const f32 swiglu0 = okc::SwiGlu(gate0, up0);
					const f32 swiglu1 = okc::SwiGlu(gate1, up1);
					if (token0 < rows)
					{
						inter[(size_t)(first_row + token0) * HIDDEN_DIM + column] = __float2bfloat16_rn(swiglu0);
					}
					if (token0 + 1 < rows)
					{
						inter[(size_t)(first_row + token0 + 1) * HIDDEN_DIM + column] = __float2bfloat16_rn(swiglu1);
					}
				}
			}
		}
		else
		{
			const i32 column_low = 16 * unit + lane_row, column_high = column_low + 8;
#pragma unroll
			for (i32 tile = 0; tile < TILE_CAPACITY; ++tile)
			{
				if (tile < tiles)
				{
					const i32 token0 = tile * 8 + 2 * block;
					const f32 z00 = partials[tile].x * scale * norm_low, z01 = partials[tile].y * scale * norm_low;
					const f32 z10 = partials[tile].z * scale * norm_high, z11 = partials[tile].w * scale * norm_high;
					f32 squares0 = z00 * z00 + z10 * z10, squares1 = z01 * z01 + z11 * z11;
					if (token0 < rows)
					{
						f32* out_row = route_out + (size_t)(first_row + token0) * HIDDEN_DIM;
						out_row[column_low] = z00;
						out_row[column_high] = z10;
					}
					if (token0 + 1 < rows)
					{
						f32* out_row = route_out + (size_t)(first_row + token0 + 1) * HIDDEN_DIM;
						out_row[column_low] = z01;
						out_row[column_high] = z11;
					}
					squares0 = okc::SumOverRowGroups(squares0);
					squares1 = okc::SumOverRowGroups(squares1);
					if (lane_row == 0)
					{
						if (token0 < rows)
						{
							atomicAdd(squares + first_row + token0, squares0);
						}
						if (token0 + 1 < rows)
						{
							atomicAdd(squares + first_row + token0 + 1, squares1);
						}
					}
				}
			}
		}
	}
} // namespace

'''
_EXPERT_STREAM_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_WARP_CUH
    + _MOE_NVFP4_EXPERT_EPILOGUE_CUH
    + _MOE_NVFP4_EXPERT_UNIT_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''// moe/nvfp4_expert_stream.cuh
// The stream MoE kernel: 32 local experts, NVFP4 weights, BF16 activations, SwiGLU,
// post-expert RMSNorm and weighted sum, any M <= MAX_TOKENS in one launch, on the
// stream units of _expert_layout_stream_state. It runs 33..63 tokens, a batch's tail
// of fewer than 64, and every M whose scale bytes rule out the PRMT scale build
// (EXACT), which the other kernels need. The unit engine (layout, unit MMA, epilogue
// stores, slot tags) is moe/nvfp4_expert_unit.cuh.
//
// Operating model
// - Shape: grid = SM count, one CTA per SM, 12 warps, 3 per SMSP. Warp 0 produces,
//   warps 1..3 are the epilogue (56 registers each during the stream), warps 4..11
//   the consumers (224 registers). All return to 168 registers for the final pass.
// - Routing: every CTA builds the same per-expert route lists (expert, then token
//   order), since the claim counters index the same context table everywhere.
//   Experts with > 16 tokens split into contexts of 16 full tokens first.
// - Producer, lane 0: dynamic claiming only, UNITS_PER_CLAIM units per atomic from a
//   home context chosen by cost (a two-tile context's unit weighs 1.5), then migration
//   to the context with the most unclaimed units; at most gemm1_loads (GEMM1) or 1
//   (GEMM2) weight loads in flight. Each unit is one 36,864 B bulk copy into a
//   SLOTS-slot ring, its slot tag published first.
// - Consumers: each its 512-wide K slice of every unit, activations in registers
//   while consecutive items share a context; partials go to the epilogue warps round
//   robin through RED_SLOTS shared-memory buffers.
// - Epilogue: cross-warp sum, then SwiGLU into inter (GEMM1), or y * (1 + w) rows into z
//   plus sums of squares (GEMM2); the final pass normalizes them.
// - GEMM1 -> GEMM2 handoff: inter is pre-filled with a NaN sentinel and GEMM2 consumers
//   poll their own K slice of it; the first attempt goes through L1, retries through
//   L2. No fence or counter on this path.
// - End: per-expert done2 counters, published once per CTA after a fence; only CTAs
//   < 32 run the final pass (each lane of a warp waits for its expert's done2), restore
//   the inter sentinel and re-arm the other parity's counters and sums.
// - Launch parity: the last CTA to start flips it, selecting the other counter and sum
//   set for the next launch. Barriers, parity and the epilogue constants come before
//   griddepcontrol.wait, launch_dependents right after it.
// - Invariants: the slot tag before its bulk copy; fence.proxy.async before a
//   slot is released (the next copy overwrites what the consumers read); the sentinel
//   restored only after every GEMM2 read and output store; identical routing tables in
//   every CTA.

namespace
{
	constexpr i32 CONSUMERS = 8;  // consumer warps (warpgroups 1, 2)
	constexpr i32 EPILOGUE_WARPS = 3; // epilogue warps (warpgroup 0, with the producer)
	constexpr i32 WARPS = 4 + CONSUMERS;
	constexpr i32 THREADS = WARPS * 32;
	constexpr i32 SLOTS = 4; // weight-unit ring slots
	constexpr i32 MAX_INFLIGHT = 2;  // max weight units in flight per CTA (limits HBM queueing latency)
	// claim depth (claimed but not yet consumed units) for phase-0 home, phase-1 home, and after migration
	constexpr i32 CLAIM_DEPTH_GEMM1 = 5, CLAIM_DEPTH_GEMM2 = 6, CLAIM_DEPTH_MIGRATED = 4;
	constexpr u32 MIN_MIGRATE_UNITS = 1;  // migrate only into contexts with at least this many unclaimed units
	constexpr i32 UNITS_PER_CLAIM = 2; // units claimed per atomic
	constexpr i32 RED_SLOTS = EPILOGUE_WARPS;
	constexpr i32 MAX_TOKENS = 512;
	constexpr i32 MAX_ROWS = MAX_TOKENS * 8;
	constexpr i32 MAX_TOKEN_WORDS = MAX_TOKENS / 32;
	constexpr i32 MAX_CTX = 32 + MAX_ROWS / CONTEXT_TOKENS;
	constexpr i32 PARITY_COUNTERS = 32 + 2 * MAX_CTX; // counters per launch parity: done2[32], claim_counters[2][MAX_CTX]

	struct Params
	{
		const u8* w13;
		const u8* w2;
		const f32* scale_w13;
		const f32* scale_w2;
		const __nv_bfloat16* norm_weight;
		const __nv_bfloat16* x;
		const i32* topk_ids;
		const f32* topk_w;
		__nv_bfloat16* inter;
		f32* z;
		f32* route_squares;
		u32* done2; // the two parities' counter sets start here
		u32* started_ctas;  // CTAs started in this launch (the last starter resets it and flips *launch_parity)
		u32* launch_parity;  // launch parity: selects one of two counter / sum-of-squares sets
		u32* claim_counters;
		__nv_bfloat16* out;
		i32 tokens;
		i32 gemm1_loads; // GEMM1 weight loads in flight per CTA, 1..MAX_INFLIGHT (GEMM2: 1, so that the handoff's reads do not queue)
		u32 zero;        // always 0 (opaque to the compiler)
	};

	struct __align__(128) Smem
	{
		u8 ring[SLOTS][UNIT_BYTES];
		float4 partials[RED_SLOTS][CONSUMERS][MAX_TILES][32];
		u64 slot_full[SLOTS], slot_empty[SLOTS], red_full[RED_SLOTS], red_empty[RED_SLOTS];
		u32 expert_tokens[32][MAX_TOKEN_WORDS];
		u16 tokens_before[32][MAX_TOKEN_WORDS];
		u32 masks[MAX_TOKENS];
		u16 row_to_token[MAX_ROWS];
		i32 expert_first_row[32], expert_ctx[32];
		i16 ctx_expert[MAX_CTX], ctx_rows[MAX_CTX], ctx_first_row[MAX_CTX];
		i32 num_ctx, num_route_rows, parity;
		u64 slot_tag[SLOTS]; // (item index + 1) << 32 | info, published before the slot's bulk copy
		i32 red_info[RED_SLOTS];
		__align__(16)
			__nv_bfloat16 norm_weight[HIDDEN_DIM]; // uint4-filled; epilogue constants: post-expert norm weight and the per-expert global scales
		f32 scales[2][32];
		i32 gemm2_units[32]; // GEMM2 units completed per expert (published to done2 once, at the end)
	};

	template<bool EXACT>
	__global__ void __launch_bounds__(THREADS, 1) ExpertStreamKernel(const Params params)
	{
		extern __shared__ __align__(128) u8 smem_raw[];
		Smem& smem = *reinterpret_cast<Smem*>(smem_raw);
		const i32 tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
		const i32 grid = gridDim.x, cta = blockIdx.x;
		const i32 tokens = params.tokens;
		const i32 num_words = (tokens + 31) >> 5;

		if (tid == 0)
		{
			for (i32 slot = 0; slot < SLOTS; ++slot)
			{
				ptx::MbarInit(ptx::SharedAddress(&smem.slot_full[slot]), 1);
				ptx::MbarInit(ptx::SharedAddress(&smem.slot_empty[slot]), CONSUMERS);
			}
			for (i32 red_slot = 0; red_slot < RED_SLOTS; ++red_slot)
			{
				ptx::MbarInit(ptx::SharedAddress(&smem.red_full[red_slot]), CONSUMERS);
				ptx::MbarInit(ptx::SharedAddress(&smem.red_empty[red_slot]), 1);
			}
			for (i32 expert = 0; expert < 32; ++expert)
			{
				smem.gemm2_units[expert] = 0;
			}
			for (i32 slot = 0; slot < SLOTS; ++slot)
			{
				smem.slot_tag[slot] = 0ull;
			}
			ptx::FenceMbarrierInit();
		}
		// Launch parity (no exit ticket): read the parity word, then count this CTA in; the last CTA to start resets the
		// count and flips the parity for the next launch (acq_rel orders every CTA's read before the flip).
		if (warp == 3 && lane == 0)
		{
			const u32 parity = *reinterpret_cast<volatile const u32*>(params.launch_parity) & 1u;
			const u32 old = ptx::AtomicAddAcqRel<1u>(params.started_ctas);
			if (old == (u32)grid - 1u)
			{
				*reinterpret_cast<volatile u32*>(params.started_ctas) = 0u;
				ptx::StoreRelease(params.launch_parity, parity ^ 1u);
			}
			smem.parity = (i32)parity;
		}
		// Everything above touches only this kernel's own state; the inputs (x, topk ids / weights) and the output are
		// touched only after griddepcontrol.wait below. With no programmatic dependency that wait returns at once.
		if (warp >= 1 && warp < 4)
		{ // epilogue constants (weights, not predecessor outputs) into shared memory before the dependency wait
			// (every load in flight before the first store: one DRAM round trip instead of one per iteration)
			const i32 epilogue_id = tid - 32;
			constexpr i32 LOADS_PER_THREAD = (HIDDEN_DIM / 8 + 32 * EPILOGUE_WARPS - 1) / (32 * EPILOGUE_WARPS);
			uint4 words[LOADS_PER_THREAD];
#pragma unroll
			for (i32 k = 0; k < LOADS_PER_THREAD; ++k)
			{
				const i32 i = epilogue_id + 32 * EPILOGUE_WARPS * k;
				words[k] = i < HIDDEN_DIM / 8 ? __ldg(reinterpret_cast<const uint4*>(params.norm_weight) + i) : make_uint4(0u, 0u, 0u, 0u);
			}
			const f32 scale = epilogue_id < 64 ? __ldg((epilogue_id < 32 ? params.scale_w13 : params.scale_w2) + (epilogue_id & 31)) : 0.f;
#pragma unroll
			for (i32 k = 0; k < LOADS_PER_THREAD; ++k)
			{
				const i32 i = epilogue_id + 32 * EPILOGUE_WARPS * k;
				if (i < HIDDEN_DIM / 8)
				{
					reinterpret_cast<uint4*>(smem.norm_weight)[i] = words[k];
				}
			}
			if (epilogue_id < 64)
			{
				smem.scales[epilogue_id >> 5][epilogue_id & 31] = scale;
			}
		}
		ptx::PdlWait();
		ptx::PdlLaunchDependents();
		// pull every token's activation row into L2 now (the consumers' first B loads then hit L2)
		if (warp == 1 && lane == 0)
		{
			for (i32 token = cta; token < tokens; token += grid)
			{
				ptx::BulkPrefetchL2(params.x + (size_t)token * HIDDEN_DIM, 8192);
			}
		}
		// routing: per-token local-expert masks, transposed into per-expert token bitmaps
		for (i32 word = (warp + WARPS - 4) % WARPS; word < num_words; word += WARPS)
		{ // consumer warps first
			const i32 token = word * 32 + lane;
			u32 mask = 0;
			if (token < tokens)
			{
				const int4* ids_ptr = reinterpret_cast<const int4*>(params.topk_ids + (size_t)token * 8);
				const int4 ids_low = __ldg(ids_ptr), ids_high = __ldg(ids_ptr + 1);
				const i32 route_ids[8] = { ids_low.x, ids_low.y, ids_low.z, ids_low.w, ids_high.x, ids_high.y, ids_high.z, ids_high.w };
#pragma unroll
				for (i32 route = 0; route < 8; ++route)
				{
					const i32 expert = route_ids[route];
					if ((u32)expert < 32u)
					{
						mask |= 1u << expert;
					}
				}
				smem.masks[token] = mask;
			}
			// lane t's expert mask -> lane e's token bitmap
			const u32 mine = ptx::WarpBitTranspose(mask, lane);
			smem.expert_tokens[lane][word] = mine;
		}
		__syncthreads();
		if (tid < 32)
		{
			i32 rows = 0;
			for (i32 word = 0; word < num_words; ++word)
			{
				smem.tokens_before[tid][word] = (u16)rows;
				rows += __popc(smem.expert_tokens[tid][word]);
			}
			const i32 expert_ctx = (rows + CONTEXT_TOKENS - 1) / CONTEXT_TOKENS;
			smem.expert_ctx[tid] = expert_ctx;
			const i32 rows_end = ptx::LanePrefixSum(rows, lane);
			smem.expert_first_row[tid] = rows_end - rows;
			if (tid == 31)
			{
				smem.num_route_rows = rows_end;
			}
			// contexts: expert tid gets expert_ctx consecutive entries of <= CONTEXT_TOKENS tokens
			const i32 ctx_end = ptx::LanePrefixSum(expert_ctx, lane);
			const i32 first_ctx = ctx_end - expert_ctx;
			for (i32 part = 0; part < expert_ctx; ++part)
			{
				// full groups first: an expert with 17-24 tokens runs as a two-tile + a cheaper one-tile context instead
				// of two balanced two-tile ones
				smem.ctx_expert[first_ctx + part] = (i16)tid;
				smem.ctx_rows[first_ctx + part] = (i16)(part < expert_ctx - 1 ? CONTEXT_TOKENS : rows - CONTEXT_TOKENS * (expert_ctx - 1));
				smem.ctx_first_row[first_ctx + part] = (i16)(rows_end - rows + part * CONTEXT_TOKENS);
			}
			if (tid == 31)
			{
				smem.num_ctx = ctx_end;
			}
		}
		__syncthreads();
		for (i32 token = tid; token < tokens; token += THREADS)
		{
			u32 mask = smem.masks[token];
			const i32 word = token >> 5;
			const u32 tokens_below = (1u << (token & 31)) - 1u;
			while (mask)
			{
				const i32 expert = __ffs(mask) - 1;
				mask &= mask - 1;
				const i32 route_row = smem.expert_first_row[expert] + smem.tokens_before[expert][word] + __popc(smem.expert_tokens[expert][word] & tokens_below);
				smem.row_to_token[route_row] = (u16)token;
			}
		}
		__syncthreads();

		const i32 num_ctx = smem.num_ctx;

		if (warp < 4)
		{
			ptx::SetMaxNRegDec<56>();
			if (warp == 0)
			{
				// producer: dynamic claiming (home context, then migrate to the busiest)
				const u64 policy = ptx::EvictFirstPolicy();
				i32 k = 0; // slots issued (meaningful in lane 0)
				// Items <= k-1-SLOTS are already consumed (issuing item k-1 required it), and waiting on their parity would
				// target a later phase of the slot barrier (deadlock), so only recent items are waited for.
				auto wait_consumed = [&](i32 j)
				{
					if (j >= 0 && j > k - 1 - SLOTS)
					{
						const u32 empty_bar = ptx::SharedAddress(&smem.slot_empty[j % SLOTS]), empty_parity = (u32)((j / SLOTS) & 1);
						ptx::MbarWaitSpin(empty_bar, empty_parity);
					}
				};
				i32 load_items[MAX_INFLIGHT]; // slot items of the last MAX_INFLIGHT weight loads (HBM streams)
				i32 num_loads = 0;
				auto prepare_slot = [&](i32 info) -> i32
				{
					if (k >= SLOTS)
					{
						wait_consumed(k - SLOTS);
					}
					const i32 load_limit = InfoPhase(info) ? 1 : params.gemm1_loads;
					if (num_loads >= load_limit)
					{ // at most load_limit weight loads in flight
						const i32 oldest_item = load_items[(num_loads - load_limit) % MAX_INFLIGHT];
						const u32 full_bar = ptx::SharedAddress(&smem.slot_full[oldest_item % SLOTS]), full_parity = (u32)((oldest_item / SLOTS) & 1);
						ptx::MbarWaitSpin(full_bar, full_parity);
					}
					load_items[num_loads % MAX_INFLIGHT] = k;
					++num_loads;
					const i32 ring_slot = k % SLOTS;
					StoreTag(&smem.slot_tag[ring_slot], k, info);
					ptx::MbarArriveExpectTx(ptx::SharedAddress(&smem.slot_full[ring_slot]), UNIT_BYTES);
					return ring_slot;
				};
				// home context: CTAs spread over the contexts by cost (a two-tile context's unit weighs 1.5 of a one-tile
				// unit's), so the slower two-tile contexts run out with the others instead of last (end skew)
				i32 home = -1;
				{
					i32 total_cost = 0;
					for (i32 ctx = 0; ctx < num_ctx; ++ctx)
					{
						total_cost += smem.ctx_rows[ctx] > 8 ? 3 : 2;
					}
					const i32 target = (2 * cta + 1) * total_cost; // the CTA's midpoint, in units of 1 / (2 G) of the total
					for (i32 ctx = 0, cost_sum = 0; ctx < num_ctx; ++ctx)
					{
						cost_sum += smem.ctx_rows[ctx] > 8 ? 3 : 2;
						if (cost_sum * 2 * grid > target)
						{
							home = ctx;
							break;
						}
					}
				}
				for (i32 phase = 0; phase < 2; ++phase)
				{
					u32* claims = params.claim_counters + smem.parity * PARITY_COUNTERS + phase * MAX_CTX;
					i32 ctx = home;
					i32 depth = phase == 0 ? CLAIM_DEPTH_GEMM1 : CLAIM_DEPTH_GEMM2;
					u32 pending = 0;
					const u32 phase_units = phase == 0 ? W13_UNITS : W2_UNITS;
					if (ctx >= 0 && lane == 0)
					{
						wait_consumed(k - depth);
						pending = atomicAdd(claims + ctx, (u32)UNITS_PER_CLAIM);
					}
					while (ctx >= 0)
					{
						const u32 claimed_unit = __shfl_sync(0xffffffffu, pending, 0);
						if (claimed_unit >= phase_units)
						{
							u32 best_left = 0;
							i32 best_ctx = 0x7fffffff;
							for (i32 candidate = lane; candidate < num_ctx; candidate += 32)
							{
								const u32 claimed = ptx::LoadRelaxed(claims + candidate);
								const u32 left = claimed < phase_units ? phase_units - claimed : 0u;
								if (left > best_left)
								{
									best_left = left;
									best_ctx = candidate;
								}
							}
#pragma unroll
							for (i32 distance = 16; distance; distance >>= 1)
							{
								const u32 peer_rem = __shfl_xor_sync(0xffffffffu, best_left, distance);
								const i32 peer_ctx = __shfl_xor_sync(0xffffffffu, best_ctx, distance);
								if (peer_rem > best_left || (peer_rem == best_left && peer_ctx < best_ctx))
								{
									best_left = peer_rem;
									best_ctx = peer_ctx;
								}
							}
							ctx = best_left >= MIN_MIGRATE_UNITS ? best_ctx : -1;
							depth = CLAIM_DEPTH_MIGRATED;
							if (ctx >= 0 && lane == 0)
							{
								wait_consumed(k - depth);
								pending = atomicAdd(claims + ctx, (u32)UNITS_PER_CLAIM);
							}
							continue;
						}
						if (lane == 0)
						{
							// next claim goes out first: its round trip (1-2 us under load) overlaps this chunk's issue
							wait_consumed(k + UNITS_PER_CLAIM - depth);
							const u32 next_claim = atomicAdd(claims + ctx, (u32)UNITS_PER_CLAIM);
							const i32 expert = smem.ctx_expert[ctx];
							for (i32 j = 0; j < UNITS_PER_CLAIM; ++j)
							{
								const u32 unit = claimed_unit + j;
								if (unit >= phase_units)
								{
									break;
								}
								const u8* src = phase == 0 ? params.w13 + ((size_t)expert * W13_UNITS + unit) * UNIT_BYTES
														   : params.w2 + ((size_t)expert * W2_UNITS + unit) * UNIT_BYTES;
								const i32 ring_slot = prepare_slot(MakeInfo(phase, ctx, (i32)unit));
								ptx::BulkLoadHint(
									ptx::SharedAddress(smem.ring[ring_slot]), src, UNIT_BYTES, ptx::SharedAddress(&smem.slot_full[ring_slot]), policy);
								++k;
							}
							pending = next_claim;
						}
						__syncwarp();
					}
				}
				if (lane == 0)
				{ // end-of-stream sentinel
					if (k >= SLOTS)
					{
						wait_consumed(k - SLOTS);
					}
					StoreTag(&smem.slot_tag[k % SLOTS], k, -1);
					ptx::MbarArrive(ptx::SharedAddress(&smem.slot_full[k % SLOTS]));
				}
				__syncwarp();
			}
			else
			{
				// epilogue (epilogue warp n owns reduction buffer n; items arrive round-robin)
				const i32 epilogue_warp = warp - 1;
				const i32 red_slot = epilogue_warp;
				u32 parity = 0;
				const i32 lane_row = lane >> 2;
				while (true)
				{
					ptx::MbarWaitSpin(ptx::SharedAddress(&smem.red_full[red_slot]), parity);
					const i32 info = smem.red_info[red_slot];
					if (info < 0)
					{
						break;
					}
					const i32 phase = InfoPhase(info), ctx = InfoContext(info), unit = InfoUnit(info);
					const i32 expert = smem.ctx_expert[ctx];
					const i32 rows = smem.ctx_rows[ctx], first_row = smem.ctx_first_row[ctx];
					const i32 tiles = (rows + 7) >> 3;
					f32 scale, norm_low = 0.f, norm_high = 0.f;
					scale = smem.scales[phase][expert] * okc::TWO62;
					if (phase == 1)
					{
						norm_low = 1.f + __bfloat162float(smem.norm_weight[16 * unit + lane_row]);
						norm_high = 1.f + __bfloat162float(smem.norm_weight[16 * unit + lane_row + 8]);
					}
					float4 partials[MAX_TILES];
#pragma unroll
					for (i32 tile = 0; tile < MAX_TILES; ++tile)
					{
						partials[tile] = make_float4(0.f, 0.f, 0.f, 0.f);
						if (tile < tiles)
						{
#pragma unroll
							for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
							{
								const float4 partial = smem.partials[red_slot][src_warp][tile][lane];
								partials[tile].x += partial.x;
								partials[tile].y += partial.y;
								partials[tile].z += partial.z;
								partials[tile].w += partial.w;
							}
						}
					}
					__syncwarp();
					if (lane == 0)
					{
						ptx::MbarArrive(ptx::SharedAddress(&smem.red_empty[red_slot]));
					}
					parity ^= 1;
					EpilogueStore<MAX_TILES>(params.inter, params.z, phase, unit, rows, first_row, partials, tiles, lane, scale, norm_low, norm_high, params.route_squares + smem.parity * MAX_ROWS);
					if (phase == 1)
					{
						if (lane == 0)
						{
							atomicAdd(&smem.gemm2_units[expert], 1);
						}
					}
				}
				// publish GEMM2 progress once: all 3 epilogue warps fence their stores, then warp 1 adds the per-expert counts
				__threadfence();
				ptx::NamedBarrierSync(1, 32 * EPILOGUE_WARPS);
				if (epilogue_warp == 0 && smem.gemm2_units[lane] > 0)
				{
					atomicAdd(params.done2 + smem.parity * PARITY_COUNTERS + lane, (u32)smem.gemm2_units[lane]);
				}
			}
			__syncwarp();
			ptx::SetMaxNRegInc<168>();
		}
		else
		{
			ptx::SetMaxNRegInc<224>();
			// consumers
			const i32 consumer_warp = warp - 4;
			const i32 lane_row = lane >> 2, block = lane & 3;
			const u32 k16 = 16u + params.zero; // opaque 16: the scale build's multiply stays an IMAD (FMA pipe)
			i32 k = 0, red_slot = 0, num_pushes = 0;
			u32 parity = 0;
			f32 acc[MAX_TILES][4];
			// reduction buffer handoff to the epilogue warps (one per item)
			auto push_reduction = [&](i32 info, i32 rows)
			{
				if (num_pushes >= RED_SLOTS)
				{
					ptx::MbarWaitSpin(ptx::SharedAddress(&smem.red_empty[red_slot]), parity ^ 1);
				}
				smem.partials[red_slot][consumer_warp][0][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
				if (rows > 8)
				{
					smem.partials[red_slot][consumer_warp][1][lane] = make_float4(acc[1][0], acc[1][1], acc[1][2], acc[1][3]);
				}
				if (consumer_warp == 0 && lane == 0)
				{
					smem.red_info[red_slot] = info;
				}
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(ptx::SharedAddress(&smem.red_full[red_slot]));
				}
				if (++red_slot == RED_SLOTS)
				{
					red_slot = 0;
					parity ^= 1;
				}
				++num_pushes;
			};
			while (true)
			{
				i32 info = LoadTag(&smem.slot_tag[k % SLOTS], k);
				if (info < 0)
				{
					break;
				}
				const i32 phase = InfoPhase(info), ctx = InfoContext(info);
				const i32 first_row = smem.ctx_first_row[ctx], rows = smem.ctx_rows[ctx];
				// regular run: consecutive units of one context share the activations in registers
				u32 B[MAX_TILES][8][8];
				{
					const u64 poll_start = ptx::GlobalTimer();
					bool missing, first = true;
					do
					{
						missing = false;
#pragma unroll
						for (i32 tile = 0; tile < MAX_TILES; ++tile)
						{
							const i32 context_row = tile * 8 + lane_row;
							const bool valid = context_row < rows;
							const __nv_bfloat16* row = nullptr;
							if (valid)
							{
								row = phase == 0 ? params.x + (size_t)smem.row_to_token[first_row + context_row] * HIDDEN_DIM : params.inter + (size_t)(first_row + context_row) * HIDDEN_DIM;
							}
#pragma unroll
							for (i32 c = 0; c < 8; ++c)
							{
								uint4 words0 = make_uint4(0, 0, 0, 0), words1 = words0;
								if (valid)
								{
									const uint4* src = reinterpret_cast<const uint4*>(row + consumer_warp * 512 + c * 64 + block * 16);
									// the first attempt through L1 (the two 16-B halves of each 32-B sector: one L2
									// request); a GEMM2 retry after a missing GEMM1 result (sentinel) must bypass it
									if (phase == 0 || first)
									{
										words0 = __ldca(src);
										words1 = __ldca(src + 1);
									}
									else
									{
										words0 = __ldcg(src);
										words1 = __ldcg(src + 1);
									}
								}
								B[tile][c][0] = words0.x;
								B[tile][c][1] = words0.y;
								B[tile][c][2] = words0.z;
								B[tile][c][3] = words0.w;
								B[tile][c][4] = words1.x;
								B[tile][c][5] = words1.y;
								B[tile][c][6] = words1.z;
								B[tile][c][7] = words1.w;
							}
						}
						if (phase == 1)
						{ // GEMM1 results still missing in this warp's K slice? (NaN sentinel: a 0xFFFF half)
							// a half equal to 0xFFFF is a zero half of ~w: (-(w + 0x10002)) & w & 0x80008000 is the exact
							// any-zero-half test, one IADD3 + one LOP3 per word
							u32 zero_halves = 0;
#pragma unroll
							for (i32 tile = 0; tile < MAX_TILES; ++tile)
#pragma unroll
								for (i32 c = 0; c < 8; ++c)
#pragma unroll
									for (i32 i = 0; i < 8; ++i)
									{
										const u32 word = B[tile][c][i];
										zero_halves |= (0u - (word + 0x10002u)) & word;
									}
							missing = __any_sync(0xffffffffu, (zero_halves & 0x80008000u) != 0u);
							first = false;
							if (missing)
							{
								__nanosleep(128);
								if (ptx::GlobalTimer() - poll_start > 500000000ull)
								{
									missing = false; // bounded: wrong result with no signal, no hang here
								}
							}
						}
					} while (missing);
				}
				const i32 key = info >> 16; // phase and context
				while (true)
				{
					const i32 slot = k % SLOTS;
					ptx::MbarWaitSpin(ptx::SharedAddress(&smem.slot_full[slot]), (u32)((k / SLOTS) & 1));
					if (rows <= 8)
					{
						ComputeUnit<1, EXACT>(smem.ring[slot], consumer_warp, lane, k16, B, acc);
					}
					else
					{
						ComputeUnit<2, EXACT>(smem.ring[slot], consumer_warp, lane, k16, B, acc);
					}
					ptx::FenceProxyAsync(); // write-after-read vs the next bulk copy into this slot
					__syncwarp();
					if (lane == 0)
					{
						ptx::MbarArrive(ptx::SharedAddress(&smem.slot_empty[slot]));
					}
					++k;
					push_reduction(info, rows);
					const i32 next_info = LoadTag(&smem.slot_tag[k % SLOTS], k); // next item: same context -> keep the activations
					if (next_info < 0 || (next_info >> 16) != key)
					{
						break;
					}
					info = next_info;
				}
			}
			// one end-of-stream sentinel per epilogue warp
			for (i32 i = 0; i < RED_SLOTS; ++i)
			{
				if (num_pushes >= RED_SLOTS)
				{
					ptx::MbarWaitSpin(ptx::SharedAddress(&smem.red_empty[red_slot]), parity ^ 1);
				}
				if (consumer_warp == 0 && lane == 0)
				{
					smem.red_info[red_slot] = -1;
				}
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(ptx::SharedAddress(&smem.red_full[red_slot]));
				}
				if (++red_slot == RED_SLOTS)
				{
					red_slot = 0;
					parity ^= 1;
				}
				++num_pushes;
			}
			ptx::SetMaxNRegDec<168>();
		}
		__syncthreads();
		if (cta >= 32)
		{
			return; // only CTAs < 32 run the final pass
		}

		// final pass: out[t] = sum_r weight_r * rmsnorm(z_r), an item being 1 / 16 of a token's row
		{
			constexpr i32 ITEMS_PER_TOKEN = 16, ITEM_VECS = 2, ITEM_COLUMNS = HIDDEN_DIM / ITEMS_PER_TOKEN;
			const i32 num_items = tokens * ITEMS_PER_TOKEN;
			i32 item = cta + 32 * warp;
			// prefetch this warp's first item's routing (input data, no dependency)
			i32 next_id = -1;
			f32 next_weight = 0.f;
			if (item < num_items && lane < 8)
			{
				next_id = __ldg(params.topk_ids + (size_t)(item / ITEMS_PER_TOKEN) * 8 + lane);
				next_weight = __ldg(params.topk_w + (size_t)(item / ITEMS_PER_TOKEN) * 8 + lane);
			}
			{ // one wait for all GEMM2 work (lane e polls expert e)
				if (smem.expert_ctx[lane] > 0)
				{
					SpinUntilCounterReaches(params.done2 + smem.parity * PARITY_COUNTERS + lane, (u32)(W2_UNITS * smem.expert_ctx[lane]));
				}
				__syncwarp();
			}
			for (; item < num_items; item += 32 * WARPS)
			{
				const i32 token = item / ITEMS_PER_TOKEN, first_column = (item % ITEMS_PER_TOKEN) * ITEM_COLUMNS;
				const i32 route_id = next_id;
				const f32 route_weight = next_weight;
				const i32 next_item = item + 32 * WARPS;
				if (next_item < num_items && lane < 8)
				{
					next_id = __ldg(params.topk_ids + (size_t)(next_item / ITEMS_PER_TOKEN) * 8 + lane);
					next_weight = __ldg(params.topk_w + (size_t)(next_item / ITEMS_PER_TOKEN) * 8 + lane);
				}
				const i32 word = token >> 5;
				const u32 tokens_below = (1u << (token & 31)) - 1u;
				i32 route_row = 0;
				bool is_local = false;
				const i32 expert = route_id;
				if (lane < 8 && (u32)expert < 32u)
				{
					is_local = true;
					route_row = smem.expert_first_row[expert] + smem.tokens_before[expert][word] + __popc(smem.expert_tokens[expert][word] & tokens_below);
				}
				const f32 squares = is_local ? __ldcg(params.route_squares + smem.parity * MAX_ROWS + route_row) : 0.f;
				const u32 local_lanes = __ballot_sync(0xffffffffu, is_local);
				float4 route_values[8][ITEM_VECS]; // all routes' loads issued together (one L2 round trip); absent routes read as 0
#pragma unroll
				for (i32 route = 0; route < 8; ++route)
				{
					const i32 peer_row = __shfl_sync(0xffffffffu, route_row, route);
					const float4* row_ptr = reinterpret_cast<const float4*>(params.z + (size_t)peer_row * HIDDEN_DIM + first_column + lane * 4 * ITEM_VECS);
#pragma unroll
					for (i32 vec = 0; vec < ITEM_VECS; ++vec)
					{
						route_values[route][vec] = make_float4(0.f, 0.f, 0.f, 0.f);
						if ((local_lanes >> route) & 1u)
						{
							route_values[route][vec] = __ldcg(row_ptr + vec);
						}
					}
				}
				const f32 coefficient = is_local ? route_weight * rsqrtf(squares * (1.f / 4096.f) + 1e-8f) : 0.f;
				f32 sums[4 * ITEM_VECS];
#pragma unroll
				for (i32 vec = 0; vec < 4 * ITEM_VECS; ++vec)
				{
					sums[vec] = 0.f;
				}
#pragma unroll
				for (i32 route = 0; route < 8; ++route)
				{
					const f32 peer_coef = __shfl_sync(0xffffffffu, coefficient, route); // 0 for absent routes (their v is 0 too)
#pragma unroll
					for (i32 vec = 0; vec < ITEM_VECS; ++vec)
					{
						sums[4 * vec] += peer_coef * route_values[route][vec].x;
						sums[4 * vec + 1] += peer_coef * route_values[route][vec].y;
						sums[4 * vec + 2] += peer_coef * route_values[route][vec].z;
						sums[4 * vec + 3] += peer_coef * route_values[route][vec].w;
					}
				}
				u32 packed[2 * ITEM_VECS];
#pragma unroll
				for (i32 vec = 0; vec < 2 * ITEM_VECS; ++vec)
				{
					__nv_bfloat162 pair = __floats2bfloat162_rn(sums[2 * vec], sums[2 * vec + 1]);
					packed[vec] = *reinterpret_cast<u32*>(&pair);
				}
				__nv_bfloat16* out_ptr = params.out + (size_t)token * HIDDEN_DIM + first_column + lane * 4 * ITEM_VECS;
#pragma unroll
				for (i32 vec = 0; vec < ITEM_VECS / 2; ++vec)
				{
					reinterpret_cast<uint4*>(out_ptr)[vec] = make_uint4(packed[4 * vec], packed[4 * vec + 1], packed[4 * vec + 2], packed[4 * vec + 3]);
				}
			}
		}

		{ // after the outputs: restore the inter sentinel for the next call (all GEMM2 reads are done)
			const uint4 ones = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
			for (i32 route_row = cta + 32 * warp; route_row < smem.num_route_rows; route_row += 32 * WARPS)
			{
				uint4* row = reinterpret_cast<uint4*>(params.inter + (size_t)route_row * HIDDEN_DIM);
#pragma unroll 4
				for (i32 i = lane; i < HIDDEN_DIM / 8; i += 32)
				{
					row[i] = ones;
				}
			}
		}

		// exit: re-arm the other parity's counters and sums (this CTA's share), then just leave
		{
			const i32 other_parity = smem.parity ^ 1;
			for (i32 i = cta * THREADS + tid; i < PARITY_COUNTERS; i += 32 * THREADS)
			{
				params.done2[other_parity * PARITY_COUNTERS + i] = 0u; // done2|claim_counters
			}
			for (i32 i = cta * THREADS + tid; i < MAX_ROWS; i += 32 * THREADS)
			{
				params.route_squares[other_parity * MAX_ROWS + i] = 0.f;
			}
		}
	}
} // namespace

// moe/nvfp4_expert_stream_binding.cu
// Torch binding of the stream kernel: expert_stream_run, one launch for
// M = x.size(0) <= MAX_TOKENS tokens. Host side: _expert_layout_stream_state,
// _expert_layout_stream_gemm1_loads.

// counters: [0] CTAs started, [1] launch parity, then from word 128 two sets of done2 and claim counters. pdl: programmatic
// dependent launch, the kernel may start while its predecessor runs (griddepcontrol.wait orders the input reads).
void expert_stream_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor scale_w13, torch::Tensor scale_w2, torch::Tensor norm_weight, torch::Tensor x,
	torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor inter, torch::Tensor z, torch::Tensor squares, torch::Tensor counters,
	torch::Tensor out, int64_t grid, bool exact, int64_t gemm1_loads, bool pdl)
{
	const int64_t tokens = x.size(0);
	TORCH_CHECK(
		tokens <= MAX_TOKENS && inter.size(0) >= 8 * tokens && z.size(0) >= 8 * tokens, "expert_stream_run: M <= ", MAX_TOKENS, ", inter / z rows >= 8 M");
	Params params;
	params.gemm1_loads = (i32)gemm1_loads;
	params.zero = 0;
	params.w13 = w13.data_ptr<u8>();
	params.w2 = w2.data_ptr<u8>();
	params.scale_w13 = scale_w13.data_ptr<f32>();
	params.scale_w2 = scale_w2.data_ptr<f32>();
	params.norm_weight = reinterpret_cast<const __nv_bfloat16*>(norm_weight.data_ptr());
	params.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
	params.topk_ids = topk_ids.data_ptr<i32>();
	params.topk_w = topk_w.data_ptr<f32>();
	params.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
	params.z = z.data_ptr<f32>();
	params.route_squares = squares.data_ptr<f32>();
	u32* counter_base = reinterpret_cast<u32*>(counters.data_ptr<i32>());
	params.started_ctas = counter_base;
	params.launch_parity = counter_base + 1;
	params.done2 = counter_base + 128;
	params.claim_counters = counter_base + 128 + 32;
	params.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
	params.tokens = (i32)tokens;
	const okc::LaunchSpec spec{ dim3((u32)grid), dim3(THREADS), sizeof(Smem), at::cuda::getCurrentCUDAStream(), pdl };
	OKC_CUDA_CHECK(exact ? okc::Launch<ExpertStreamKernel<true>>(spec, params) : okc::Launch<ExpertStreamKernel<false>>(spec, params));
}

'''
)


# The RS-wgmma stream-K kernel at T >= 64 (_expert_layout_WGMMA_MIN_TOKENS), on
# its own K-permuted copies of the weights.
_EXPERT_WGMMA_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <type_traits>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_WARP_CUH
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + _MOE_NVFP4_EXPERT_EPILOGUE_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''// moe/nvfp4_expert_wgmma_stream.cuh
// The wgmma-stream MoE kernel: 64..384 tokens, 32 local experts, NVFP4 weights, BF16
// activations, one launch per call (okc::ExpertWgmmaStreamKernel, launched by
// LaunchExpertWgmma at the end of this file). Host side:
// _expert_layout_wgmma_weights, _expert_layout_wgmma_pack_scales,
// _expert_layout_wgmma_scratch. Weights whose scale bytes fail
// _expert_layout_scales_prmt_exact or do not fit the packed copy run a stream kernel.
//
// Operating model
// - Shape: grid = SM count, one CTA per SM (co-residency is relied on, on an otherwise
//   idle GPU, not requested: its cross-CTA waits are unbounded), 640 threads = 20 warps,
//   5 per SMSP. Warps
//   0..15 are the consumers on 112 registers, 4 warpgroups of 128 threads. Warp 16
//   streams weights; warp 17 computes this CTA's stage ranges, then streams activations
//   (32 registers each). Warps 18 and 19 only give their registers back.
// - Terms. Job: up to MAX_JOB_TOKENS of one expert's tokens. An expert's jobs are chunks
//   of its sorted route entries; experts with > SMALL_JOB tokens come first, the small
//   ones (one job each) last. Unit: (job, 256 weight rows), 32 per job in phase A (W13,
//   then SwiGLU into inter), 16 in phase B (W2). Stage: 256 K of a unit, 16 per unit.
//   N-tile: 8 of a job's tokens.
// - Math: "RS-wgmma" = wgmma with A in registers (register source). Warpgroup q owns 64
//   of a unit's rows and accumulates them over K with wgmma m64nNk16, A dequantized from
//   the K-permuted weight copy, B from a shared-memory ring, N = 8 x n-tiles. It runs its
//   own epilogue; nothing passes between warpgroups.
// - Setup, in every CTA: x into L2, then BuildRoutes (same tables everywhere), then this
//   CTA's share of x rows gathered into gathered_x in wgmma B layout, finished before
//   the producers start so these reads do not queue behind every CTA's first weight
//   stages. Named barrier 7 hands the routing tables to warp 17, barrier 2 joins consumers
//   and producers.
// - Stream: each CTA runs a contiguous cost-weighted stage range of phase A, then of
//   phase B. Weight ring: 3 slots, one bulk copy per stage, a slot freed once the stage's
//   codes and scales are in registers. Activation ring: 3 slots, one bulk copy per stage
//   from gathered_x (A) or inter (B), a slot freed when the stage's last wgmma retired.
// - Stream-K: a unit cut between CTAs adds each share's partial sums to a fixup slot in
//   global memory, in FP32; one share then runs the epilogue. Phase A: the share whose
//   atomic count reaches 16 stages, the CTA running a range's trailing partial unit first
//   so that it completes early. Phase B: the designated finisher, the share holding stage
//   0, which waits for the others' counts.
// - Cross-CTA dependencies, both waited on by warp 17 alone: gathered_rows (a job's x rows
//   are all gathered), gemm1_done (both phase-A units behind a phase-B stage's columns are
//   done, 8 = 2 units x 4 warpgroups).
// - End: a grid barrier on counters[4 + generation parity], then the final pass: each CTA
//   writes the tokens with token mod grid = its index, y to RMSNorm, route weights and sum
//   over routes, then zeroes its share of the per-launch flags. The kernel issues
//   griddepcontrol.wait at entry and launch_dependents after phase B.
// - Invariants: no call and no merge of the consumer and helper paths (ptxas
//   would serialize every wgmma or spill: see RunPhase, CONSUMER_REGS); no zeroing of
//   the accumulators (RunSegment); weights and x slots released at the points above.

#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)

namespace okc
{
	constexpr i32 MIN_TOKENS = 64; // smallest M the kernel runs (the stream kernel measured faster below it)
	constexpr i32 LOCAL_EXPERTS = 32;  // local experts: route ids in [local_start, local_start + LOCAL_EXPERTS)

	// L2 policies (the SM90 cache-hint encodings): weights stream through once (evict first); inter and route_out are re-read
	// later in the same call (evict last). Hints only: results are unchanged.
	constexpr u64 L2_EVICT_FIRST = ptx::L2_POLICY_EVICT_FIRST;
	constexpr u64 L2_EVICT_LAST = ptx::L2_POLICY_EVICT_LAST;

	constexpr i32 HIDDEN_DIM = 4096;
	constexpr i32 CONSUMERS = 16, CONSUMER_THREADS = CONSUMERS * 32; // compute warps (4 consumer warpgroups)
	constexpr i32 THREADS = CONSUMER_THREADS + 64;         // CONSUMER_THREADS compute threads + the two producer warps (LAUNCH_THREADS adds two warps that only give registers back)
// CTA barrier over the CONSUMER_THREADS compute threads only (the producer warps sync with them through mbarriers and barrier 2)
#define CTA_SYNC() ptx::NamedBarrierSync<1, CONSUMER_THREADS>()
#define WS_JOIN() ptx::NamedBarrierSync<2, CONSUMER_THREADS + 64>()
	// (decode's chain builds with 40: there, single-n-tile jobs at either end of the order are slow)
#ifndef EXPERT_WGMMA_SMALL_EXPERT_TOKENS
#define EXPERT_WGMMA_SMALL_EXPERT_TOKENS 8
#endif
	constexpr i32 SMALL_JOB = EXPERT_WGMMA_SMALL_EXPERT_TOKENS; // jobs of experts with at most SMALL_JOB tokens go last
	constexpr i32 MAX_JOB_TOKENS = 64;      // max tokens of a fat job (longer jobs are split into chunks)
	constexpr i32 MAX_TOKENS = 384, MAX_ROWS = MAX_TOKENS * 8, MAX_JOBS = 32 + MAX_ROWS / MAX_JOB_TOKENS + 8;

	constexpr i32 TRACE_LANES = (THREADS + 64) / 32; // (it sizes okc::TraceRef, an empty type here)

	struct Params
	{
		const f32* scale_w13;
		const f32* scale_w2;
		const __nv_bfloat16* norm_weight; // post_norm_w as given (bf16); 1 + w is formed in FP32 here
		const u8* w13;
		const u8* w2; // the packed K-permuted copies: [256-row unit][stage][warpgroup][8864 B]
		__nv_bfloat16* gathered_x;
		__nv_bfloat16* inter; // gathered_x and inter: per job, per stage, wgmma B layout [stage][n8][k8][8][8]
		i32* gathered_rows;       // per job, rows of gathered_x written
		i32* gemm1_done;       // per (job, phase-B stage), phase-A warpgroup epilogues done (8 = ready)
		u32 zero;          // always 0 (opaque to the compiler)
		const __nv_bfloat16* x;
		const i32* topk_ids;
		const f32* topk_w;
		i32 tokens, local_start;
		i32* counters;  // [8]: 3 launch generation, 4 / 5 grid barrier counters (by generation parity)
		f32* route_out; // [MAX_ROWS, HIDDEN_DIM]
		__nv_bfloat16* out;
	};

	struct Smem
	{
		u64 barriers[24];       // indexed by BAR_WEIGHTS_FULL, BAR_WEIGHTS_EMPTY, BAR_X_FULL, BAR_X_EMPTY
		i32 warpgroup_last[4];      // this warpgroup completed a split unit
		i32 cost_prefix_a[MAX_JOBS + 1];  // phase-A cost prefix per job
		i32 cost_prefix_b[MAX_JOBS + 1]; // phase-B cost prefix per job
		i32 job_first_row[MAX_JOBS + 1]; // first padded row of each job in gathered_x / inter (rows padded to 8 per job)
		u32 total_cost_a;           // phase-A total cost
		u32 total_cost_b;          // phase-B total cost
		i32 ranges[4];         // this CTA's phase A and phase B stage ranges
		i32 warp_rows[CONSUMERS][32];
		i32 job_expert[MAX_JOBS], job_first_entry[MAX_JOBS], job_tokens[MAX_JOBS]; // per job: expert, first sorted entry, tokens
		i32 fat_jobs, small_jobs;                     // jobs of experts with > SMALL_JOB / <= SMALL_JOB tokens
		i32 generation;  // the grid barrier's generation at launch start (+1 per launch): picks this launch's barrier counter
		i8 route_expert[MAX_ROWS];
		i16 row_to_route[MAX_ROWS]; // route row -> route (token * 8 + slot), sorted by expert
		i16 route_to_row[MAX_ROWS]; // route -> route row, -1 if not local
	};

	// floor(value * factor / grid) without an integer divide (per-launch code runs from a cold instruction cache, where the
	// divide subroutines cost ~1 us): value * factor < 2^24, inv_grid ~ 1 / grid, then an exact +-1 fix-up
	__device__ __forceinline__ i32 MulDivGrid(i32 value, i32 factor, i32 grid, f32 inv_grid)
	{
		const i32 product = value * factor;
		i32 quotient = __float2int_rz((f32)product * inv_grid);
		if (quotient * grid > product)
		{
			--quotient;
		}
		else if ((quotient + 1) * grid <= product)
		{
			++quotient;
		}
		return quotient;
	}
	extern __shared__ __align__(16) u8 smem_raw[];
	// routing prologue (every CTA, identical result)
	__device__ void BuildRoutes(const Params& params, Smem& smem)
	{
		const i32 tid = threadIdx.x, lane = tid & 31, warp = WARP_IDX(tid);
		const i32 num_routes = params.tokens * 8;
		const i32 warp_routes = ((num_routes + CONSUMERS * 32 - 1) / (CONSUMERS * 32)) * 32;
		const i32 first_route = warp * warp_routes, end_route = min(num_routes, first_route + warp_routes);
		if (tid < CONSUMERS * 32)
		{
			smem.warp_rows[tid >> 5][tid & 31] = 0;
		}
		{ // 16 B loads (the caller guarantees the alignment): one or two per thread, all issued before the stores
			constexpr i32 LOADS_PER_THREAD = (MAX_ROWS / 4 + CONSUMER_THREADS - 1) / CONSUMER_THREADS;
			int4 id_vectors[LOADS_PER_THREAD];
			const i32 num_vectors = num_routes >> 2;
#pragma unroll
			for (i32 k = 0; k < LOADS_PER_THREAD; ++k)
			{
				const i32 vector = tid + k * CONSUMER_THREADS;
				id_vectors[k] = vector < num_vectors ? __ldg(reinterpret_cast<const int4*>(params.topk_ids) + vector) : make_int4(0, 0, 0, 0);
			}
#pragma unroll
			for (i32 k = 0; k < LOADS_PER_THREAD; ++k)
			{
				const i32 vector = tid + k * CONSUMER_THREADS;
				if (vector < num_vectors)
				{
					const i32 ids[4] = { id_vectors[k].x - params.local_start, id_vectors[k].y - params.local_start, id_vectors[k].z - params.local_start, id_vectors[k].w - params.local_start };
					char4 local_ids;
					local_ids.x = (i8)((ids[0] >= 0 && ids[0] < LOCAL_EXPERTS) ? ids[0] : -1);
					local_ids.y = (i8)((ids[1] >= 0 && ids[1] < LOCAL_EXPERTS) ? ids[1] : -1);
					local_ids.z = (i8)((ids[2] >= 0 && ids[2] < LOCAL_EXPERTS) ? ids[2] : -1);
					local_ids.w = (i8)((ids[3] >= 0 && ids[3] < LOCAL_EXPERTS) ? ids[3] : -1);
					*reinterpret_cast<char4*>(&smem.route_expert[vector * 4]) = local_ids;
				}
			}
		}
		CTA_SYNC();
		for (i32 base = first_route; base < end_route; base += 32)
		{
			const i32 i = base + lane;
			const i32 expert = (i < end_route) ? (i32)smem.route_expert[i] : -1;
			const u32 peers = __match_any_sync(0xffffffffu, expert);
			if (expert >= 0 && lane == __ffs(peers) - 1)
			{
				smem.warp_rows[warp][expert] += __popc(peers);
			}
		}
		CTA_SYNC();
		if (warp == 0)
		{
			i32 warp_rows[CONSUMERS];
			i32 rows = 0;
#pragma unroll
			for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
			{
				warp_rows[src_warp] = (lane < LOCAL_EXPERTS) ? smem.warp_rows[src_warp][lane] : 0;
				rows += warp_rows[src_warp];
			}
			const i32 first_row = ptx::LanePrefixSum(rows, lane) - rows;
			i32 next_row = first_row;
#pragma unroll
			for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
			{
				smem.warp_rows[src_warp][lane] = next_row;
				next_row += warp_rows[src_warp];
			}
			// jobs: experts with > SMALL_JOB rows (chunks of MAX_JOB_TOKENS) first, then those with <= SMALL_JOB (one job); expert order within each
			const i32 fat_jobs = rows > SMALL_JOB ? (rows + MAX_JOB_TOKENS - 1) / MAX_JOB_TOKENS : 0;
			const i32 small_jobs = (rows > 0 && rows <= SMALL_JOB) ? 1 : 0;
			i32 fat_end = fat_jobs, small_end = small_jobs;
#pragma unroll
			for (i32 distance = 1; distance < 32; distance <<= 1)
			{
				i32 peer_fat = __shfl_up_sync(0xffffffffu, fat_end, distance), peer_small = __shfl_up_sync(0xffffffffu, small_end, distance);
				if (lane >= distance)
				{
					fat_end += peer_fat;
					small_end += peer_small;
				}
			}
			const i32 total_fat = __shfl_sync(0xffffffffu, fat_end, 31), total_small = __shfl_sync(0xffffffffu, small_end, 31);
			i32 first_fat = fat_end - fat_jobs, first_small = total_fat + small_end - small_jobs;
			for (i32 chunk = 0; chunk < fat_jobs; ++chunk)
			{
				smem.job_expert[first_fat + chunk] = lane;
				smem.job_first_entry[first_fat + chunk] = first_row + chunk * MAX_JOB_TOKENS;
				smem.job_tokens[first_fat + chunk] = min(MAX_JOB_TOKENS, rows - chunk * MAX_JOB_TOKENS);
			}
			if (small_jobs)
			{
				smem.job_expert[first_small] = lane;
				smem.job_first_entry[first_small] = first_row;
				smem.job_tokens[first_small] = rows;
			}
			if (lane == 0)
			{
				smem.fat_jobs = total_fat;
				smem.small_jobs = total_small;
			}
			__syncwarp();
		}
		CTA_SYNC();
		for (i32 base = first_route; base < end_route; base += 32)
		{
			const i32 i = base + lane;
			const i32 expert = (i < end_route) ? (i32)smem.route_expert[i] : -1;
			const u32 peers = __match_any_sync(0xffffffffu, expert);
			if (expert >= 0)
			{
				const i32 route_row = smem.warp_rows[warp][expert] + __popc(peers & ((1u << lane) - 1u));
				smem.row_to_route[route_row] = (i16)i;
				smem.route_to_row[i] = (i16)route_row;
			}
			else if (i < end_route)
			{
				smem.route_to_row[i] = -1;
			}
			__syncwarp();
			if (expert >= 0 && lane == __ffs(peers) - 1)
			{
				smem.warp_rows[warp][expert] += __popc(peers);
			}
			__syncwarp();
		}
		CTA_SYNC();
	}

	// the packed copy (_expert_layout_wgmma_pack_scales): per warp slice of a stage 128 B low words [lane], 32 B high bytes
	// [lane], 4 B {bf16x2 base} + 4 B pad (stages stay 128 B aligned: without the pad it costs 1%): the slice's 256 scale
	// bytes as 5-bit offsets from its smallest byte, or each half's (rows g, rows g + 8), 3.82% fewer bytes per stage
	constexpr i32 SCALE_BYTES_PER_WARP = 168;
	constexpr i32 STAGE_BYTES = 4 * (8192 + 4 * SCALE_BYTES_PER_WARP);

	// A stage's weights, for each warpgroup q its 64 rows: 8 KB codes [grp][warp][lane][4 words] (natural mma k order) + 672 B
	// packed scales. The stage's x slice (the job's token rows, rounded up to 8, x 256 K as wgmma B core matrices
	// [n8][32 k8][8 rows][16 B]) sits in its own ring. In phase A, rows g / g + 8 of a warp's 16-row tile are gate / up.
	constexpr i32 WEIGHT_SLOTS = 3;                 // weight ring slots (35,456 B; freed as soon as the codes are in registers)
	constexpr i32 X_SLOTS = 3;                 // x ring slots (freed when the stage's last wgmma retired)
	constexpr i32 MAX_TILES = MAX_JOB_TOKENS / 8;          // max n-tiles of a job
	constexpr i32 PIECE_BYTES = STAGE_BYTES / 4; // one warpgroup's weights in a stage
	constexpr i32 WARPGROUPS = 4;                // consumer warpgroups = 64-row pieces per unit
	constexpr i32 ROW_TILES_PER_UNIT = 4 * WARPGROUPS;      // 16-row tiles per unit
	constexpr i32 X_SLOT_BYTES = MAX_TILES * 4096;     // an x slot: up to MAX_JOB_TOKENS rows x 256 K
	constexpr i32 BAR_WEIGHTS_FULL = 0, BAR_WEIGHTS_EMPTY = WEIGHT_SLOTS, BAR_X_FULL = 2 * WEIGHT_SLOTS,
				  BAR_X_EMPTY = BAR_X_FULL + X_SLOTS; // barrier indices (weights full / empty, x full / empty)
	static_assert(BAR_X_EMPTY + X_SLOTS <= 24, "expert wgmma barriers");
	constexpr i32 FIXUP_SLOTS = 160;         // fixup slots per phase (>= grid + 1, checked by the binding)
	constexpr i32 FIXUP_FLOATS = MAX_TILES * 512; // floats per (slot, warpgroup): [n-tile][128 threads][4]
	constexpr size_t FIXUP_TOTAL_FLOATS = (size_t)2 * FIXUP_SLOTS * WARPGROUPS * FIXUP_FLOATS + 2 * FIXUP_SLOTS * WARPGROUPS + MAX_JOBS * 16; // + gemm1_done
	__device__ __forceinline__ f32* FixupPartials(const Params& params, i32 phase)
	{
		return params.route_out + (size_t)MAX_ROWS * HIDDEN_DIM + (size_t)phase * FIXUP_SLOTS * WARPGROUPS * FIXUP_FLOATS;
	}
	__device__ __forceinline__ i32* FixupCounters(const Params& params, i32 phase)
	{
		return reinterpret_cast<i32*>(params.route_out + (size_t)MAX_ROWS * HIDDEN_DIM + (size_t)2 * FIXUP_SLOTS * WARPGROUPS * FIXUP_FLOATS)
			+ phase * FIXUP_SLOTS * WARPGROUPS;
	}
	// per-stage cost by n-tiles (1..8), phase A and phase B: cuts each phase into per-CTA stage ranges of equal cost
	// (relative units, <= 255; fitted to measured per-CTA phase times)
	constexpr u64 PackCosts(const i32 (&costs)[8])
	{
		u64 packed = 0;
		for (i32 i = 0; i < 8; ++i)
		{
			packed |= (u64)(costs[i] & 255) << (8 * i);
		}
		return packed;
	}
	constexpr i32 COST_A[8] = { 112, 135, 140, 158, 173, 185, 200, 207 };
	constexpr i32 COST_B[8] = { 100, 104, 115, 123, 132, 144, 156, 174 };
	constexpr u64 PACKED_COST_A = PackCosts(COST_A), PACKED_COST_B = PackCosts(COST_B);
	static_assert(COST_A[0] > 0 && COST_A[7] < 256 && COST_B[0] > 0 && COST_B[7] < 256, "expert wgmma cost tables: 1..255");
	__device__ __forceinline__ i32 StageCost(i32 phase, i32 tokens)
	{
		return (i32)(((phase ? PACKED_COST_B : PACKED_COST_A) >> (8 * (((tokens + 7) >> 3) - 1))) & 255ull);
	}
	// K-permuted layout. Inside every 64-K group of a stage, the weight copy gives lane (g, t) the same 16-K scale block t
	// in all four k16 steps of the group, so a lane builds its scale pair once per group instead of once per step (a scale
	// build per step would be about 2 of the loop's 16 instructions). In step js of group grp, A register
	// R = 2 q + h of lane (g, t) holds row g + 8 h at K = 64 grp + 16 t + 4 js + 2 q + e, where wgmma reads it as mma
	// column 8 q + 2 t + e. The B tiles (x in gathered_x, the SwiGLU output in inter) are permuted to match: stage column c lives in
	// core matrix KpermK8(c) at element KpermElement(c) of the per-stage layout [n8][k8 (32)][8 rows][8 bf16]. The
	// products and the descriptor stride per step are unchanged; only the order of K inside the FP32 accumulation changes.

	__device__ __forceinline__ i32 KpermK8(i32 column)
	{
		return 8 * (column >> 6) + 2 * ((column >> 2) & 3) + ((column >> 1) & 1);
	}

	__device__ __forceinline__ i32 KpermElement(i32 column)
	{
		return 2 * ((column >> 4) & 3) + (column & 1);
	}

	// The gather's 16-B chunk q of a stage (columns 8 q .. 8 q + 7, one chunk per lane) splits into four 4-B words that
	// all land in element pair t = (q >> 1) & 3 of the four core matrices 8 (q >> 3) + 4 (q & 1) + i, i = 0..3. The four
	// lanes sharing (q >> 3, q & 1) differ only in t (lane bits 1 and 2), so a 4 x 4 word transpose across them hands
	// lane t the whole 16-B row of core matrix 8 (q >> 3) + 4 (q & 1) + t: one 16-B store per lane instead of four 4-B
	// stores. Returns word t of lane i's input as word i. Every lane of the warp must call it (full-mask shuffles).
	__device__ __forceinline__ i32 KpermGatherK8(i32 chunk)
	{
		return 8 * (chunk >> 3) + 4 * (chunk & 1) + ((chunk >> 1) & 3);
	}

	__device__ __forceinline__ uint4 KpermGatherTranspose(const uint4& in, i32 chunk)
	{
		const i32 block = (chunk >> 1) & 3;
		const bool odd = (block & 1) != 0;
		const bool high = (block & 2) != 0;

		// round 1, with lane t ^ 1: keep own words t & 1 and 2 + (t & 1), receive the partner's same two words
		const u32 keep_lo = odd ? in.y : in.x;
		const u32 keep_hi = odd ? in.w : in.z;
		const u32 recv_lo = __shfl_xor_sync(0xffffffffu, odd ? in.x : in.y, 2);
		const u32 recv_hi = __shfl_xor_sync(0xffffffffu, odd ? in.z : in.w, 2);

		// round 2, with lane t ^ 2: keep word t of lanes t and t ^ 1, receive word t of lanes t ^ 2 and t ^ 3
		const u32 own = high ? keep_hi : keep_lo;
		const u32 pair = high ? recv_hi : recv_lo;
		const u32 far = __shfl_xor_sync(0xffffffffu, high ? keep_lo : keep_hi, 4);
		const u32 far_pair = __shfl_xor_sync(0xffffffffu, high ? recv_lo : recv_hi, 4);

		// word i comes from lane i = {own, pair, far, far_pair}[i ^ t]
		const u32 near_even = odd ? pair : own;
		const u32 near_odd = odd ? own : pair;
		const u32 far_even = odd ? far_pair : far;
		const u32 far_odd = odd ? far : far_pair;
		return uint4{ high ? far_even : near_even, high ? far_odd : near_odd, high ? near_even : far_even,
			high ? near_odd : far_odd };
	}

	// global-memory spin with a 32 ns backoff, UNBOUNDED: a protocol bug hangs here until the caller's timeout.
	template<class Ready>
	__device__ __forceinline__ void SpinUntilReady(Ready ready)
	{
		while (!ready())
		{
			__nanosleep(32);
		}
	}
	__device__ __forceinline__ i32 RangeSplitStage(i32 phase, i32 range0, i32 range1)
	{
		const i32 last_unit = ((range1 - 1) >> 4) << 4; // first stage of the unit holding the range's last stage
		return (phase == 0 && (range1 & 15) != 0 && last_unit > range0) ? last_unit : range0;
	}
	__device__ void BuildJobRanges(const Params& params, Smem& smem, i32 jobs); // below (needs the cost search)
	__device__ void WeightProducer(const Params& params, Smem& smem, u8* ring, okc::TraceRef<TRACE_LANES> trace)
	{
		WS_JOIN(); // routing tables and this CTA's stage ranges are ready
		if ((threadIdx.x & 31) != 0)
		{
			return;
		}
		{
			i32 w_slot = 0, stages = 0;
			u32 parity = 0;
#pragma unroll 1
			for (i32 phase = 0; phase < 2; ++phase)
			{
				const i32 range0 = smem.ranges[2 * phase], range1 = smem.ranges[2 * phase + 1], split_stage = RangeSplitStage(phase, range0, range1);
				const i32 units_log2 = (phase ? 4 : 5); // log2 of units per job
				const u8* base = phase ? params.w2 : params.w13;
#pragma unroll 1
				for (i32 i = 0, stage = split_stage; i < range1 - range0; ++i, ++stage, ++stages)
				{
					if (stage == range1)
					{
						stage = range0; // [split_stage, range1) done: then [range0, split_stage)
					}
					const i32 unit = stage >> 4, unit_stage = stage & 15;
					const i32 j = unit >> units_log2, job_unit = unit & ((1 << units_log2) - 1);
					if (stages >= WEIGHT_SLOTS)
					{
						ptx::MbarWait(smem.barriers + BAR_WEIGHTS_EMPTY + w_slot, parity ^ 1);
					}
					u64* barrier = smem.barriers + BAR_WEIGHTS_FULL + w_slot;
					const u8* src = base + ((size_t)(((smem.job_expert[j] << units_log2) + job_unit) * 16 + unit_stage)) * (size_t)STAGE_BYTES;
					ptx::MbarArriveExpectTx(barrier, STAGE_BYTES);
					ptx::BulkLoadHint(
						ptx::SharedAddress(ring + w_slot * STAGE_BYTES), src, STAGE_BYTES, ptx::SharedAddress(barrier), L2_EVICT_FIRST);
					if (++w_slot == WEIGHT_SLOTS)
					{
						w_slot = 0;
						parity ^= 1;
					}
				}
			}
		}
	}
	// x producer: one bulk copy per stage (lane 0): the job's x slice for the stage is contiguous in gathered_x (phase A, written
	// by every CTA's gather pass at the start) or inter (phase B, written by the phase-A epilogues), padded rows x 512 B
	constexpr i32 MAX_PADDED_ROWS = MAX_ROWS + 8 * MAX_JOBS; // padded rows of all jobs, upper bound
	__device__ void XProducer(const Params& params, Smem& smem, u8* ring, okc::TraceRef<TRACE_LANES> trace)
	{
		// the routing tables are ready (the consumers arrive on barrier 7 right after routing): this idle warp computes the
		// stage ranges while the consumers gather phase A's x
		ptx::NamedBarrierSync<7, CONSUMER_THREADS + 32>();
		BuildJobRanges(params, smem, smem.fat_jobs + smem.small_jobs); // (the whole warp)
		WS_JOIN(); // routing tables and this CTA's stage ranges are ready
		if ((threadIdx.x & 31) != 0)
		{
			return;
		}
		{
			u8* x_ring = ring + WEIGHT_SLOTS * STAGE_BYTES;
			i32 x_slot = 0, stages = 0;
			u32 parity = 0;
#pragma unroll 1
			for (i32 phase = 0; phase < 2; ++phase)
			{
				const i32 range0 = smem.ranges[2 * phase], range1 = smem.ranges[2 * phase + 1], split_stage = RangeSplitStage(phase, range0, range1);
				const i32 units_log2 = (phase ? 4 : 5);
				const __nv_bfloat16* x_source = phase ? params.inter : params.gathered_x;
				i32 current_job = -1, padded_rows = 8;
				const __nv_bfloat16* job_base = x_source;
#pragma unroll 1
				for (i32 i = 0, stage = split_stage; i < range1 - range0; ++i, ++stage, ++stages)
				{
					if (stage == range1)
					{
						stage = range0; // [split_stage, range1) done: then [range0, split_stage)
					}
					const i32 unit = stage >> 4, unit_stage = stage & 15;
					const i32 j = unit >> units_log2;
					if (stages >= X_SLOTS)
					{
						ptx::MbarWait(smem.barriers + BAR_X_EMPTY + x_slot, parity ^ 1);
					}
					if (j != current_job)
					{
						current_job = j;
						padded_rows = ((smem.job_tokens[j] + 7) >> 3) << 3;
						job_base = x_source + (size_t)smem.job_first_row[j] * HIDDEN_DIM;
						if (!phase)
						{
							SpinUntilReady(
								[&]
								{
									return ptx::LoadAcquire(params.gathered_rows + j) >= padded_rows;
								}); // every row gathered
						}
					}
					// phase B stage unit_stage reads inter columns 256 unit_stage .. +255: the 2 phase-A units (x 4 warpgroups) that wrote them
					if (phase)
					{
						SpinUntilReady(
							[&]
							{
								return ptx::LoadAcquire(params.gemm1_done + j * 16 + unit_stage) >= 8;
							});
					}
					u64* barrier = smem.barriers + BAR_X_FULL + x_slot;
					const u32 bytes = (u32)padded_rows * 512u;
					ptx::MbarArriveExpectTx(barrier, bytes);
					ptx::BulkLoad(
						ptx::SharedAddress(x_ring + x_slot * X_SLOT_BYTES), job_base + (size_t)unit_stage * padded_rows * 256, bytes, ptx::SharedAddress(barrier));
					if (++x_slot == X_SLOTS)
					{
						x_slot = 0;
						parity ^= 1;
					}
				}
			}
		}
	}
	// phase A's x gather (all consumer threads of every CTA, once, at the start): this CTA's share of the jobs' padded rows
	// copied into gathered_x's per-stage wgmma layout, then counted into gathered_rows (padding rows are counted, not written)
	__device__ void GatherX(const Params& params, Smem& smem)
	{
		const i32 tid = threadIdx.x, jobs = smem.fat_jobs + smem.small_jobs;
		const i32 padded_rows = smem.job_first_row[jobs]; // padded_rows * grid < 2^24: exact float muldiv, no divide routine
		const f32 inv_grid = __fdividef(1.f, (f32)gridDim.x);
		const i32 first_row = MulDivGrid(padded_rows, blockIdx.x, gridDim.x, inv_grid), end_row = MulDivGrid(padded_rows, blockIdx.x + 1, gridDim.x, inv_grid);
		i32 j = 0;
		// all of a batch's row loads first, then the stores: one x row at a time is one dependent HBM round trip per row
		// (the next row's load cannot move above the previous row's store: they may alias)
		static_assert(CONSUMER_THREADS * 8 == HIDDEN_DIM, "one 16 B chunk per thread per row");
		constexpr i32 GATHER_BATCH = 8; // x rows gathered per batch (loads first, then stores)
		for (i32 batch = first_row; batch < end_row; batch += GATHER_BATCH)
		{
			uint4 words[GATHER_BATCH];
			uint4* dests[GATHER_BATCH];
#pragma unroll
			for (i32 k = 0; k < GATHER_BATCH; ++k)
			{
				const i32 row = batch + k;
				dests[k] = nullptr;
				if (row < end_row)
				{
					while (smem.job_first_row[j + 1] <= row)
					{
						++j;
					}
					const i32 job_row = row - smem.job_first_row[j], tokens = smem.job_tokens[j];
					if (job_row < tokens)
					{
						const i32 tiles = (tokens + 7) >> 3;
						// row r of the stage's core matrices (the k8 index is added at the store, see KpermGatherK8)
						dests[k] = reinterpret_cast<uint4*>(params.gathered_x + (size_t)smem.job_first_row[j] * HIDDEN_DIM) + ((tid >> 5) * tiles + (job_row >> 3)) * 32 * 8
							+ (job_row & 7);
						words[k] = __ldg(reinterpret_cast<const uint4*>(params.x + (size_t)(smem.row_to_route[smem.job_first_entry[j] + job_row] >> 3) * HIDDEN_DIM) + tid);
					}
				}
			}
#pragma unroll
			for (i32 k = 0; k < GATHER_BATCH; ++k)
			{
				if (dests[k])
				{ // uniform over the CTA (rows are per CTA, chunks per thread): full warps reach the shuffles
					const i32 chunk = tid & 31;
					dests[k][KpermGatherK8(chunk) * 8] = KpermGatherTranspose(words[k], chunk);
				}
			}
		}
		CTA_SYNC();
		if (tid == 0)
		{ // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)
			i32 job = 0;
			for (i32 row = first_row; row < end_row;)
			{
				while (smem.job_first_row[job + 1] <= row)
				{
					++job;
				}
				const i32 run_end = min(end_row, smem.job_first_row[job + 1]);
				ptx::RedAddRelease(params.gathered_rows + job, run_end - row);
				row = run_end;
			}
		}
	}
	// Work left from the previous segment, done after the next segment's first wgmma group (so the stores and atomics it
	// waits for have long completed): kind 1 = release gemm1_done for the job (phase A), kind 2 = add the stage count of a
	// split unit's share and, if that completes the unit, read the summed partials back and run its epilogue, kind 3 = the
	// designated finisher's wait and epilogue (phase B).
	struct PendingSegmentWork
	{
		i32 kind, unit, slot, num_stages;
	};
	template<bool PHASE_B>
	__device__ __forceinline__ void EpilogueTile(const Params& params, const Smem& smem, i32 j, i32 row_tile, i32 tile, const f32* partial)
	{
		const i32 lane = threadIdx.x & 31, lane_row = lane >> 2, block = lane & 3;
		const i32 tokens = smem.job_tokens[j], first_entry = smem.job_first_entry[j], expert = smem.job_expert[j];
		if (!PHASE_B)
		{
			// SwiGLU straight into inter, in phase B's per-stage, K-permuted wgmma B layout
			const i32 column = row_tile * 8 + lane_row, tiles = (tokens + 7) >> 3;
			const i32 col_k8 = KpermK8(column & 255), col_element = KpermElement(column & 255);
			const f32 scale = params.scale_w13[expert] * TWO62;
			__nv_bfloat16* inter_base = params.inter + (size_t)smem.job_first_row[j] * HIDDEN_DIM + col_element;
#pragma unroll
			for (i32 h = 0; h < 2; ++h)
			{
				const i32 token = tile * 8 + 2 * block + h;
				if (token < tokens)
				{
					const f32 gate = partial[h] * scale, up = partial[2 + h] * scale;
					const f32 swiglu = SwiGlu(gate, up);
					ptx::StoreHint(
						reinterpret_cast<u16*>(inter_base) + (size_t)((((column >> 8) * tiles + (token >> 3)) * 32 + col_k8) * 64 + (token & 7) * 8),
						__bfloat16_as_ushort(__float2bfloat16(swiglu)), L2_EVICT_LAST);
				}
			}
		}
		else
		{
			// y rows only: the per-route sum of squares is formed by the final pass from these rows (no shuffles / atomics)
			const i32 column = row_tile * 16 + lane_row, first_token = tile * 8 + 2 * block;
			const f32 scale = params.scale_w2[expert] * TWO62;
			const f32 norm_low = (1.f + __bfloat162float(__ldg(params.norm_weight + column))) * scale,
					  norm_high = (1.f + __bfloat162float(__ldg(params.norm_weight + column + 8))) * scale;
#pragma unroll
			for (i32 h = 0; h < 2; ++h)
			{
				const i32 token = first_token + h;
				if (token < tokens)
				{
					ptx::StoreHint(params.route_out + ((size_t)(first_entry + token) * HIDDEN_DIM + column), partial[h] * norm_low, L2_EVICT_LAST);
					ptx::StoreHint(params.route_out + ((size_t)(first_entry + token) * HIDDEN_DIM + column + 8), partial[2 + h] * norm_high, L2_EVICT_LAST);
				}
			}
		}
	}
	template<bool PHASE_B>
	__device__ __forceinline__ void FlushPending(const Params& params, Smem& smem, PendingSegmentWork& pending)
	{
		if (pending.kind == 0)
		{
			return;
		}
		const i32 tid = threadIdx.x, warp = WARP_IDX(tid), group = warp >> 2, group_warp = warp & 3, group_thread = tid & 127;
		constexpr i32 UNITS_LOG2 = (PHASE_B ? 4 : 5);
		const i32 j = pending.unit >> UNITS_LOG2, job_unit = pending.unit & ((1 << UNITS_LOG2) - 1);
		ptx::NamedBarrierSync<128>(3 + group);
		if (pending.kind == 1)
		{
			// release (cumulative over the warpgroup's epilogue stores ordered by the barrier); pairs with the producer's
			// acquire. Unit job_unit wrote inter columns job_unit*128 .. +127: half of phase B stage job_unit / 2
			if (group_thread == 0)
			{
				ptx::RedAddRelease(params.gemm1_done + j * 16 + (job_unit >> 1), 1);
			}
			pending.kind = 0;
			return;
		}
		i32* fix_counter = FixupCounters(params, PHASE_B) + pending.slot * WARPGROUPS + group;
		if constexpr (PHASE_B) // designated finisher (phase B only)
		{
			// designated finisher (kind 3): the share holding stage 0, at its CTA's end, processed last in time by
			// construction. The others just count with a fire-and-forget release (no atomic round trip, no drain wait); the finisher waits for their counts
			if (pending.kind == 2)
			{
				if (group_thread == 0)
				{
					ptx::RedAddRelease(fix_counter, pending.num_stages);
				}
				pending.kind = 0;
				return;
			}
			if (group_thread == 0)
			{
				SpinUntilReady(
					[&]
					{
						return ptx::LoadAcquire(fix_counter) >= 16 - pending.num_stages;
					});
			}
			ptx::NamedBarrierSync<128>(3 + group);
			pending.kind = 0;
		}
		else
		{
			if (group_thread == 0)
			{
				smem.warpgroup_last[group] = ptx::AtomicAddAcqRel(fix_counter, pending.num_stages) + pending.num_stages == 16;
			}
			ptx::NamedBarrierSync<128>(3 + group);
			const bool last = smem.warpgroup_last[group];
			pending.kind = 0;
			if (!last)
			{
				return;
			}
		}
		ptx::FenceAcqRelGpu();
		f32* fix_base = FixupPartials(params, PHASE_B) + (size_t)(pending.slot * WARPGROUPS + group) * FIXUP_FLOATS + group_thread * 4;
		const i32 tiles = (smem.job_tokens[j] + 7) >> 3, row_tile = job_unit * ROW_TILES_PER_UNIT + group * 4 + group_warp;
		// two n-tiles' loads in flight before their zeroing stores and epilogues: one at a time, each load waits behind the
		// previous tile's stores (they may alias), a serialized L2 round trip per tile under full HBM load
		for (i32 first_tile = 0; first_tile < tiles; first_tile += 2)
		{
			float4 partials[2];
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				if (first_tile + k < tiles)
				{
					partials[k] = __ldcg(reinterpret_cast<const float4*>(fix_base + (first_tile + k) * 512));
				}
			}
#pragma unroll
			for (i32 k = 0; k < 2; ++k)
			{
				if (first_tile + k < tiles)
				{
					*reinterpret_cast<float4*>(fix_base + (first_tile + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
					const f32 partial[4] = { partials[k].x, partials[k].y, partials[k].z, partials[k].w };
					EpilogueTile<PHASE_B>(params, smem, j, row_tile, first_tile + k, partial);
				}
			}
		}
		if (group_thread == 0)
		{
			*fix_counter = 0;
		}
		if (!PHASE_B)
		{
			ptx::NamedBarrierSync<128>(3 + group);
			if (group_thread == 0)
			{
				ptx::RedAddRelease(params.gemm1_done + j * 16 + (job_unit >> 1), 1);
			}
		}
	}
	// one segment (stages [begin, end) of a unit) on TILES n-tiles: accumulate, then finish (whole unit) or hand off (split)
	template<bool PHASE_B, i32 TILES>
	__device__ __forceinline__ void RunSegment(const Params& params, Smem& smem, u8* ring, i32 unit, i32 begin, i32 end, i32 slot, i32& seq,
		PendingSegmentWork& pending, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 tid = threadIdx.x, lane = tid & 31;
		const i32 warp = WARP_IDX(tid);
		const i32 group = warp >> 2, group_warp = warp & 3, group_thread = tid & 127;
		constexpr i32 UNITS_LOG2 = (PHASE_B ? 4 : 5);
		const u32 k16c = 16u + params.zero; // opaque 16: the scale decode's multiply stays an IMAD (FMA pipe)
		const u32 x_ring_addr = ptx::SharedAddress(ring + WEIGHT_SLOTS * STAGE_BYTES);
		// (C75xx below: ptxas's warnings that it serialized every wgmma of the kernel. C7510: a call. C7512: a pipeline that does
		// not fit the register budget. C7513: an accumulator written by anything but a wgmma.)
		f32 acc[MAX_TILES][4]; // written first by a scale-d = 0 wgmma (no zeroing: ptxas would serialize the wgmmas, C7513)
		// k16 steps per commit group: the whole function shares one register budget (CONSUMER_REGS = 112) and ptxas
		// serializes every wgmma if any pipeline does not fit (C7512), so the wide-N variants commit 2 steps at a time
		constexpr i32 COMMIT_STEPS = 2; // k16 steps per wgmma commit group
		constexpr i32 FRAGMENT_BUFS = 2; // A-fragment buffers: FRAGMENT_BUFS - 1 wgmma groups stay in flight (wait_group depth FRAGMENT_BUFS - 1)
		u32 fragments[FRAGMENT_BUFS][COMMIT_STEPS][4];
		i32 prev_x_slot = -1; // x slot the last committed group may still read
		// slot-0 descriptor and code pointer, once per segment: a stage adds its slot's offset (the address field cannot
		// carry: shared addresses >> 4 stay below 2^14) instead of rebuilding the descriptor (~8 uniform ops per stage)
		const u64 x_desc0 = ptx::SmemDescriptorShiftMask<ptx::Swizzle::None>(x_ring_addr, 128, 4096);
		const u8* piece_base = ring + group * PIECE_BYTES;
		auto stage = [&](auto first)
		{
			constexpr bool FIRST = decltype(first)::value;
			const i32 w_slot = seq % WEIGHT_SLOTS, x_slot = seq % X_SLOTS;
			ptx::MbarWait(smem.barriers + BAR_WEIGHTS_FULL + w_slot, (u32)(seq / WEIGHT_SLOTS) & 1u);
			const u8* piece = piece_base + w_slot * STAGE_BYTES;
			ptx::MbarWait(smem.barriers + BAR_X_FULL + x_slot, (u32)(seq / X_SLOTS) & 1u);
			const u64 x_desc = x_desc0 + (u64)(u32)(x_slot * (X_SLOT_BYTES >> 4));
			// codes and scales one 4-step group at a time (fewer live registers)
			uint4 next_codes = *reinterpret_cast<const uint4*>(piece + (group_warp * 32 + lane) * 16);
			const u8* scales = piece + 8192 + group_warp * SCALE_BYTES_PER_WARP;
			const u32 scale_low = *reinterpret_cast<const u32*>(scales + lane * 4), scale_high = *reinterpret_cast<const u8*>(scales + 128 + lane);
			const u32 scale_base = *reinterpret_cast<const u32*>(scales + 160);
#pragma unroll
			for (i32 load_group = 0; load_group < 4; ++load_group)
			{
				const uint4 codes = next_codes;
				if (load_group < 3)
				{
					next_codes = *reinterpret_cast<const uint4*>(piece + (((load_group + 1) * 4 + group_warp) * 32 + lane) * 16);
				}
				else if (lane == 0)
				{
					ptx::MbarArrive(smem.barriers + BAR_WEIGHTS_EMPTY + w_slot); // every code and scale of this stage is in registers: weights slot free
				}
				// K-permuted copy: lane (g, t) multiplies by scale block t in all 4 steps of the group, so its scale pair is
				// built once per group: one IMAD turns both rows' 5-bit offsets (rows g, g + 8) into one bf16x2, and the
				// multiplies broadcast its halves (HMUL2 .H0_H0 / .H1_H1).
				// Groups 0..2: fields in the low word's halves; group 3: the high byte + the word's two spare bits
				const u32 scale_fields = load_group < 3 ? (scale_low >> (5 * load_group)) & 0x001F001Fu
										: (scale_high & 31u) | (((scale_high >> 5) | ((scale_low >> 12) & 8u) | ((scale_low >> 27) & 16u)) << 16);
				const u32 scale_pair = scale_fields * k16c + scale_base;
#pragma unroll
				for (i32 commit = 0; commit < 4 / COMMIT_STEPS; ++commit)
				{
					const i32 commit_id = load_group * (4 / COMMIT_STEPS) + commit; // commit group index in the stage
#pragma unroll
					for (i32 step = 0; step < COMMIT_STEPS; ++step)
					{
						const i32 load_step = commit * COMMIT_STEPS + step; // k16 step within the 4-step load group
						const u32 code_word = load_step == 0 ? codes.x : load_step == 1 ? codes.y : load_step == 2 ? codes.z : codes.w;
						u32 r0, r1, r2, r3;
						ptx::DecodeE2m1(code_word, r0, r1, r2, r3);
						fragments[commit_id % FRAGMENT_BUFS][step][0] = ptx::MulBf16x2Low(r0, scale_pair);
						fragments[commit_id % FRAGMENT_BUFS][step][1] = ptx::MulBf16x2High(r1, scale_pair);
						fragments[commit_id % FRAGMENT_BUFS][step][2] = ptx::MulBf16x2Low(r2, scale_pair);
						fragments[commit_id % FRAGMENT_BUFS][step][3] = ptx::MulBf16x2High(r3, scale_pair);
					}
					ptx::WgmmaFence();
#pragma unroll
					for (i32 step = 0; step < COMMIT_STEPS; ++step)
					{
						if (FIRST && commit_id == 0 && step == 0)
							ptx::WgmmaBf16RsOverwrite<8 * TILES>(&acc[0][0], fragments[0][0], x_desc);
						else
							ptx::WgmmaBf16Rs<8 * TILES>(&acc[0][0], fragments[commit_id % FRAGMENT_BUFS][step], x_desc + (u64)((load_group * 4 + commit * COMMIT_STEPS + step) * 16));
					}
					ptx::WgmmaCommit();
					ptx::WgmmaWait<FRAGMENT_BUFS - 1>();
					if (commit_id == FRAGMENT_BUFS - 2)
					{ // the previous stage's last group has retired: its x slot is free
						if (prev_x_slot >= 0)
						{
							if (lane == 0)
								ptx::MbarArrive(smem.barriers + BAR_X_EMPTY + prev_x_slot);
							prev_x_slot = -1;
						}
					}
					// the previous segment's deferred work, behind commit group 3 of the first stage: this warpgroup's own
					// red.adds and epilogue stores drain a little longer before the count and release atomics
					if (FIRST && commit_id == 3 && pending.kind)
					{
						FlushPending<PHASE_B>(params, smem, pending);
					}
				}
			}
			prev_x_slot = x_slot;
			++seq;
		};
		stage(std::true_type{});
#pragma unroll 1
		for (i32 stage_index = begin + 1; stage_index < end; ++stage_index)
		{
			stage(std::false_type{});
		}
		ptx::WgmmaWait<0>();
		if (lane == 0)
		{
			ptx::MbarArrive(smem.barriers + BAR_X_EMPTY + prev_x_slot);
		}
		if (slot >= 0)
		{ // a share of a unit split between CTAs: add it now, count it later (deferred)
			f32* fix_base = FixupPartials(params, PHASE_B) + (size_t)(slot * WARPGROUPS + group) * FIXUP_FLOATS + group_thread * 4;
#pragma unroll
			for (i32 tile = 0; tile < TILES; ++tile)
			{
				ptx::RedAdd(fix_base + tile * 512, make_float4(acc[tile][0], acc[tile][1], acc[tile][2], acc[tile][3]));
			}
			// kind 3: this share finishes the unit (designated finisher, phase B only: the share holding stage 0, the
			// previous CTA's last piece); phase A counts with an atomic and the last share finishes
			pending = PendingSegmentWork{ (PHASE_B && begin == 0) ? 3 : 2, unit, slot, end - begin };
			return;
		}
		const i32 j = unit >> UNITS_LOG2, row_tile = (unit & ((1 << UNITS_LOG2) - 1)) * ROW_TILES_PER_UNIT + group * 4 + group_warp;
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
		{
			EpilogueTile<PHASE_B>(params, smem, j, row_tile, tile, acc[tile]);
		}
		if (!PHASE_B)
		{
			pending = PendingSegmentWork{ 1, unit, -1, 0 }; // the gemm1_done release waits until the stores are done: deferred
		}
	}
	template<bool PHASE_B>
	__device__ __forceinline__ void RunPhase(
		const Params& params, Smem& smem, u8* ring, i32 range0, i32 range1, i32& seq, okc::TraceRef<TRACE_LANES> trace)
	{
		// (__forceinline__: outlined by NVVM when it grows, a CALL that makes ptxas serialize every wgmma, C7510)
		constexpr i32 UNITS_LOG2 = (PHASE_B ? 4 : 5);
		PendingSegmentWork pending{ 0, 0, 0, 0 };
#pragma unroll 1
		for (i32 stage = RangeSplitStage(PHASE_B, range0, range1), stage_end = range1;;)
		{
			if (stage >= stage_end)
			{ // [split_stage, range1) done: then [range0, split_stage); the bounds come back from smem (no extra live state)
				const i32 phase_begin = smem.ranges[2 * PHASE_B], phase_end = smem.ranges[2 * PHASE_B + 1], split_stage = RangeSplitStage(PHASE_B, phase_begin, phase_end);
				if (stage_end == phase_end && split_stage > phase_begin)
				{
					stage = phase_begin;
					stage_end = split_stage;
				}
				else
				{
					break;
				}
			}
			const i32 unit = stage >> 4, begin = stage & 15, end = min(16, begin + (stage_end - stage));
			// a unit split between CTAs: its fixup slot is the CTA holding its first stage
			const i32 slot = (end - begin == 16) ? -1 : (begin == 0 ? (i32)blockIdx.x : CtaOfStage(smem, PHASE_B, unit << 4, gridDim.x));
			const i32 tiles = (smem.job_tokens[unit >> UNITS_LOG2] + 7) >> 3;
			switch (tiles)
			{
			case 1:
				RunSegment<PHASE_B, 1>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 2:
				RunSegment<PHASE_B, 2>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 3:
				RunSegment<PHASE_B, 3>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 4:
				RunSegment<PHASE_B, 4>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 5:
				RunSegment<PHASE_B, 5>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 6:
				RunSegment<PHASE_B, 6>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			case 7:
				RunSegment<PHASE_B, 7>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			default:
				RunSegment<PHASE_B, 8>(params, smem, ring, unit, begin, end, slot, seq, pending, trace);
				break;
			}
			stage += end - begin;
		}
		FlushPending<PHASE_B>(params, smem, pending);
	}
	// the stage of a phase whose cost interval holds position cost
	__device__ __forceinline__ i32 StageAtCost(const Smem& smem, i32 jobs, i32 phase, u32 cost)
	{
		const i32* cost_prefix = phase ? smem.cost_prefix_b : smem.cost_prefix_a;
		i32 lo = 0, hi = jobs; // job: last j with prefix(j) <= cost
		while (hi - lo > 1)
		{
			const i32 mid = (lo + hi) >> 1;
			if ((u32)cost_prefix[mid] <= cost)
			{
				lo = mid;
			}
			else
			{
				hi = mid;
			}
		}
		const u32 stage_cost = (u32)StageCost(phase, smem.job_tokens[lo]);
		return (lo << (9 - phase)) + (i32)((cost - (u32)cost_prefix[lo]) / stage_cost);
	}
	// this CTA's cost-weighted stage ranges (stream-K over 256-row units x 16 stages; the producers stream the same), by
	// one warp (the x producer): the cost prefixes by a warp scan over the jobs, then lanes 0..3 search the four range
	// bounds (phase A start / end, phase B start / end) at once. One thread doing all of it is slower than the consumers'
	// gather beside it and holds up the producers' join.
	__device__ __noinline__ void BuildJobRanges(const Params& params, Smem& smem, i32 jobs)
	{
		const i32 lane = threadIdx.x & 31;
		u32 carry = 0, carry_b = 0;
		for (i32 job_block = 0; job_block < jobs; job_block += 32)
		{
			const i32 j = job_block + lane;
			const u32 cost_a = j < jobs ? (u32)StageCost(0, smem.job_tokens[j]) << 9 : 0u;
			const u32 cost_b = j < jobs ? (u32)StageCost(1, smem.job_tokens[j]) << 8 : 0u;
			u32 incl_a = cost_a, incl_b = cost_b;
#pragma unroll
			for (i32 distance = 1; distance < 32; distance <<= 1)
			{
				const u32 peer_a = __shfl_up_sync(0xffffffffu, incl_a, distance), peer_b = __shfl_up_sync(0xffffffffu, incl_b, distance);
				if (lane >= distance)
				{
					incl_a += peer_a;
					incl_b += peer_b;
				}
			}
			if (j < jobs)
			{
				smem.cost_prefix_a[j] = (i32)(carry + incl_a - cost_a);
				smem.cost_prefix_b[j] = (i32)(carry_b + incl_b - cost_b);
			}
			carry += __shfl_sync(0xffffffffu, incl_a, 31);
			carry_b += __shfl_sync(0xffffffffu, incl_b, 31);
		}
		if (lane == 0)
		{
			smem.cost_prefix_a[jobs] = (i32)carry;
			smem.cost_prefix_b[jobs] = (i32)carry_b;
			smem.total_cost_a = carry;
			smem.total_cost_b = carry_b;
		}
		__syncwarp();
		if (lane < 4)
		{ // smem.ranges[lane]: lane = 2 phase + (0 start | 1 end). All 32-bit (total * cta < 2^32): no 64-bit divide subroutine
			const i32 phase = lane >> 1, cta = (i32)blockIdx.x + (lane & 1), grid = (i32)gridDim.x;
			const u32 total = phase ? carry_b : carry;
			// (jobs == 0, no local route: job_tokens[0] is stale, its cost may be 0, and a stage range out of a divide by it hangs the kernel)
			smem.ranges[lane] = (cta == grid || jobs == 0) ? (jobs << (9 - phase)) : StageAtCost(smem, jobs, phase, total * (u32)cta / (u32)grid);
		}
		__syncwarp();
	}
	// padded-row base of every job in gathered_x / inter (one warp: lanes = jobs)
	__device__ __forceinline__ void BuildJobRows(Smem& smem)
	{
		const i32 tid = threadIdx.x;
		const i32 jobs = smem.fat_jobs + smem.small_jobs;
		i32 carry = 0;
		for (i32 job_block = 0; job_block < jobs; job_block += 32)
		{
			const i32 j = job_block + tid;
			const i32 padded_rows = j < jobs ? (((smem.job_tokens[j] + 7) >> 3) << 3) : 0;
			const i32 rows_end = ptx::LanePrefixSum(padded_rows, tid);
			if (j < jobs)
			{
				smem.job_first_row[j] = carry + rows_end - padded_rows;
			}
			carry += __shfl_sync(0xffffffffu, rows_end, 31);
		}
		if (tid == 0)
		{
			smem.job_first_row[jobs] = carry;
		}
	}
	// the CTA whose range holds a stage (the fixup slot of a split unit is the CTA holding its first stage)
	__device__ __forceinline__ i32 CtaOfStage(const Smem& smem, i32 phase, i32 stage, i32 grid)
	{
		const u32 total = phase ? smem.total_cost_b : smem.total_cost_a;
		const i32 j = stage >> (9 - phase);
		const u32 end_cost = (u32)(phase ? smem.cost_prefix_b : smem.cost_prefix_a)[j] + (u32)((stage & ((1 << (9 - phase)) - 1)) + 1) * (u32)StageCost(phase, smem.job_tokens[j]);
		// largest cta with floor(total * cta / grid) < end_cost
		i32 cta = (i32)(((end_cost - 1) * (u64)grid) / total);
		if (cta > grid - 1)
		{
			cta = grid - 1;
		}
		while (cta + 1 < grid && total * (u32)(cta + 1) / (u32)grid < end_cost)
		{
			++cta;
		}
		while (cta > 0 && total * (u32)cta / (u32)grid >= end_cost)
		{
			--cta;
		}
		return cta;
	}

	// Consumers on 112 registers: no register-starved schedule. An SMSP's budget is its warp
	// slots x the launch's per-warp registers, and an empty slot keeps its share (setmaxnreg.inc then hangs, an SMSP has no warp
	// to give it back): 5 slots x 96 = 480, so 20 warps: 4 consumers + 1 helper per SMSP, two of the helpers idle.
	constexpr i32 CONSUMER_REGS = 112;
	constexpr i32 LAUNCH_THREADS = THREADS + 64;
	__global__ void __launch_bounds__(LAUNCH_THREADS, 1) ExpertWgmmaStreamKernel(Params params)
	{
		Smem& smem = *reinterpret_cast<Smem*>(smem_raw);
		__nv_bfloat16* dynamic_smem = reinterpret_cast<__nv_bfloat16*>(smem_raw + ((sizeof(Smem) + 127) / 128) * 128);
		const i32 tid = threadIdx.x;
		// griddepcontrol.wait returns at once without the launch attribute.
		// Behind a predecessor, everything below reads its outputs (routing, x) or writes scratch, so it waits here.
		ptx::PdlWait();
		if (tid >= CONSUMER_THREADS)
		{
			ptx::SetMaxNRegDec<480 - 4 * CONSUMER_REGS>(); // (the two paths never merge)
			if (tid >= THREADS)
			{
				return;
			}
			if (tid < CONSUMER_THREADS + 32)
			{
				WeightProducer(params, smem, reinterpret_cast<u8*>(dynamic_smem), OKC_TRACE_REF());
			}
			else
			{
				XProducer(params, smem, reinterpret_cast<u8*>(dynamic_smem), OKC_TRACE_REF());
			}
			return;
		}
		ptx::SetMaxNRegInc<CONSUMER_REGS>();
		// pull every token row of x into L2 now (one 128 B line per thread-iteration); the gather reads them next
		for (i32 line = blockIdx.x * CONSUMER_THREADS + tid; line < params.tokens * (HIDDEN_DIM * 2 / 128); line += gridDim.x * CONSUMER_THREADS)
		{
			ptx::PrefetchL2(reinterpret_cast<const char*>(params.x) + (size_t)line * 128);
		}
		if (tid == 0)
		{
			// full slots (bulk-copy bytes on one arrival), empty slots (one arrival per consumer warp), for both rings
			for (i32 k = 0; k < BAR_X_EMPTY + X_SLOTS; ++k)
			{
				ptx::MbarInit(ptx::SharedAddress(smem.barriers + k), k < BAR_WEIGHTS_EMPTY ? 1 : k < BAR_X_FULL ? CONSUMERS : k < BAR_X_EMPTY ? 1 : CONSUMERS);
			}
			ptx::FenceMbarrierInit();
			// the generation can only change at this launch's grid barrier, which every CTA reaches after this point
			const i32 generation = *reinterpret_cast<volatile const i32*>(params.counters + 3); // launch generation (bumped at the barrier)
			smem.generation = generation;
		}
		BuildRoutes(params, smem);
		__threadfence_block();
		ptx::NamedBarrierArrive<7, CONSUMER_THREADS + 32>(); // the x producer computes the stage ranges
		// the previous launch's barrier counter is the next launch's
		if (blockIdx.x == 0 && tid == 0)
		{
			params.counters[4 + ((smem.generation + 1) & 1)] = 0;
		}
		if (tid < 32)
		{
			BuildJobRows(smem);
		}
		CTA_SYNC();
		// phase A's x into gathered_x (this CTA's share of the rows), before the producers start: its x reads do not queue behind
		// every CTA's first weight stages
		GatherX(params, smem);
		WS_JOIN();
		{
			u8* ring = reinterpret_cast<u8*>(dynamic_smem);
			i32 seq = 0;
			RunPhase<false>(params, smem, ring, smem.ranges[0], smem.ranges[1], seq, OKC_TRACE_REF());
			RunPhase<true>(params, smem, ring, smem.ranges[2], smem.ranges[3], seq, OKC_TRACE_REF());
		}
		// the next kernel may start its own prologue now (its griddepcontrol.wait still waits for this whole grid to finish
		// and its writes to be visible)
		ptx::PdlLaunchDependents();
		// grid barrier on this launch's counter (two, by generation: the other one was zeroed by this launch for the next);
		// the last arriver bumps the generation, which no CTA of this launch reads again
		CTA_SYNC();
		if (tid == 0)
		{
			i32* barrier_ctr = params.counters + 4 + (smem.generation & 1);
			__threadfence();
			const i32 old = atomicAdd(barrier_ctr, 1);
			if (old == (i32)gridDim.x - 1)
			{
				atomicAdd(params.counters + 3, 1);
			}
			while (ptx::LoadAcquire(barrier_ctr) < (i32)gridDim.x)
			{
				__nanosleep(64);
			}
		}
		CTA_SYNC();
		// final: out[t] = sum_s w_s * rsqrt(squares_s / HIDDEN_DIM + eps) * route_out[route_to_row[s]]
		// item = one token's whole row (thread = 8 columns).
		// The token's first two local routes stay in registers from
		// the sum-of-squares pass to the weighted sum (one L2 round trip); further routes (rare) are re-read. Each
		// route's y^2 sums over the row through warp shuffles, then the 16 warps' partials through smem (the ring is
		// free now). One-shot code from a cold instruction cache: kept compact (predicated, rolled rare paths).
		{
			static_assert(HIDDEN_DIM % (CONSUMER_THREADS * 8) == 0, "whole float4 pairs per thread");
			f32* partials = reinterpret_cast<f32*>(dynamic_smem);
			const i32 lane = tid & 31, warp = WARP_IDX(tid);
			const float4 zero_vec = make_float4(0.f, 0.f, 0.f, 0.f);
			auto row = [&](i32 row_id)
			{
				return reinterpret_cast<const float4*>(params.route_out + (size_t)row_id * HIDDEN_DIM) + tid * 2;
			};
			auto sum_squares = [](float4 a, float4 b)
			{
				return a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w + b.x * b.x + b.y * b.y + b.z * b.z + b.w * b.w;
			};
			for (i32 token = blockIdx.x; token < params.tokens; token += gridDim.x)
			{
				const i16* route_rows = smem.route_to_row + token * 8;
				u32 local_slots = 0; // local route slots (uniform over the CTA)
#pragma unroll
				for (i32 slot = 0; slot < 8; ++slot)
				{
					local_slots |= (route_rows[slot] >= 0 ? 1u : 0u) << slot;
				}
				const i32 slot0 = __ffs(local_slots) - 1, slot1 = __ffs(local_slots & (local_slots - 1)) - 1;
				const bool has0 = slot0 >= 0, has1 = slot1 >= 0;
				const float4* row0 = row(has0 ? route_rows[slot0] : 0);
				const float4* row1 = row(has1 ? route_rows[slot1] : 0);
				const float4 a0 = has0 ? __ldcg(row0) : zero_vec, b0 = has0 ? __ldcg(row0 + 1) : zero_vec;
				const float4 a1 = has1 ? __ldcg(row1) : zero_vec, b1 = has1 ? __ldcg(row1 + 1) : zero_vec;
				const f32 weight0 = has0 ? params.topk_w[token * 8 + (has0 ? slot0 : 0)] : 0.f, weight1 = has1 ? params.topk_w[token * 8 + (has1 ? slot1 : 0)] : 0.f;
				const f32 squares0 = ptx::WarpSum(sum_squares(a0, b0)), squares1 = ptx::WarpSum(sum_squares(a1, b1));
				if (lane == 0)
				{
					partials[warp * 8] = squares0;
					partials[warp * 8 + 1] = squares1;
				}
				const u32 extra_slots = local_slots & (local_slots - 1) & ((local_slots & (local_slots - 1)) - 1); // routes beyond the first two
#pragma unroll 1
				for (u32 left = extra_slots, route = 2; left; left &= left - 1, ++route)
				{
					const float4* row_ptr = row(route_rows[__ffs(left) - 1]);
					const f32 squares = ptx::WarpSum(sum_squares(__ldcg(row_ptr), __ldcg(row_ptr + 1)));
					if (lane == 0)
					{
						partials[warp * 8 + route] = squares;
					}
				}
				CTA_SYNC();
				if (tid < 8)
				{
					f32 total = 0.f;
					for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
					{
						total += partials[src_warp * 8 + tid];
					}
					partials[CONSUMERS * 8 + tid] = total;
				}
				CTA_SYNC();
				f32 acc[8];
#pragma unroll
				for (i32 i = 0; i < 8; ++i)
				{
					acc[i] = 0.f;
				}
				auto add_route = [&](f32 weight, f32 squares, float4 a, float4 b)
				{
					const f32 coef = weight * rsqrtf(squares * (1.f / HIDDEN_DIM) + 1e-8f);
					acc[0] += coef * a.x;
					acc[1] += coef * a.y;
					acc[2] += coef * a.z;
					acc[3] += coef * a.w;
					acc[4] += coef * b.x;
					acc[5] += coef * b.y;
					acc[6] += coef * b.z;
					acc[7] += coef * b.w;
				};
				if (has0)
				{
					add_route(weight0, partials[CONSUMERS * 8], a0, b0);
				}
				if (has1)
				{
					add_route(weight1, partials[CONSUMERS * 8 + 1], a1, b1);
				}
#pragma unroll 1
				for (u32 left = extra_slots, route = 2; left; left &= left - 1, ++route)
				{
					const i32 slot = __ffs(left) - 1;
					const float4* row_ptr = row(route_rows[slot]);
					add_route(params.topk_w[token * 8 + slot], partials[CONSUMERS * 8 + route], __ldcg(row_ptr), __ldcg(row_ptr + 1));
				}
				uint4 packed;
				u32* packed_words = reinterpret_cast<u32*>(&packed);
#pragma unroll
				for (i32 i = 0; i < 4; ++i)
				{
					__nv_bfloat162 pair = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
					packed_words[i] = *reinterpret_cast<u32*>(&pair);
				}
				*reinterpret_cast<uint4*>(params.out + (size_t)token * HIDDEN_DIM + tid * 8) = packed;
			}
		}
		// phases A and B are over everywhere (grid barrier above): zero the per-launch flags for the next launch (this
		// CTA's share), after the outputs
		{
			const i32 grid = gridDim.x, first_index = blockIdx.x * CONSUMER_THREADS + tid;
#pragma unroll 1
			for (i32 i = first_index; i < MAX_JOBS; i += grid * CONSUMER_THREADS)
			{
				params.gathered_rows[i] = 0;
			}
#pragma unroll 1
			for (i32 i = first_index; i < MAX_JOBS * 16; i += grid * CONSUMER_THREADS)
			{
				params.gemm1_done[i] = 0;
			}
		}
	}

	// dynamic shared memory of one launch: the Smem struct (128-B aligned) + the weight ring + the x ring
	inline size_t SmemBytes()
	{
		const size_t base = ((sizeof(Smem) + 127) / 128) * 128;
		return base + (size_t)WEIGHT_SLOTS * STAGE_BYTES + (size_t)X_SLOTS * X_SLOT_BYTES;
	}

	// Scratch pointers from prepare()'s three scratch tensors: ints = int32 [8 + MAX_JOBS] (counters, gathered_rows), floats = fp32
	// [MAX_ROWS * HIDDEN_DIM + FIXUP_TOTAL_FLOATS] (route_out, stream-K fixups, gemm1_done), bf16 = [2 * MAX_PADDED_ROWS * HIDDEN_DIM] (gathered_x, then inter).
	constexpr size_t SCRATCH_INTS = 8 + MAX_JOBS;
	constexpr size_t SCRATCH_FLOATS = (size_t)MAX_ROWS * HIDDEN_DIM + FIXUP_TOTAL_FLOATS;
	constexpr size_t SCRATCH_BF16 = 2 * (size_t)MAX_PADDED_ROWS * HIDDEN_DIM;
	inline void BindScratch(Params& params, i32* ints, f32* floats, __nv_bfloat16* bf16)
	{
		params.counters = ints;
		params.route_out = floats;
		params.gathered_x = bf16;
		params.inter = params.gathered_x + (size_t)MAX_PADDED_ROWS * HIDDEN_DIM;
		params.gathered_rows = ints + 8;
		params.gemm1_done = reinterpret_cast<i32*>(params.route_out + (size_t)MAX_ROWS * HIDDEN_DIM + (size_t)2 * FIXUP_SLOTS * 4 * FIXUP_FLOATS) + 2 * FIXUP_SLOTS * 4;
	}

	// One launch of ExpertWgmmaStreamKernel on grid SMs (MIN_TOKENS <= M <= MAX_TOKENS). pdl: programmatic dependent launch (the kernel
	// waits at entry: griddepcontrol.wait is its first statement; it lets dependents launch after its two phases).
	// Returns the launch status.
	static cudaError_t LaunchExpertWgmma(const Params& params, i64 grid, bool pdl, cudaStream_t stream)
	{
		return Launch<ExpertWgmmaStreamKernel>(LaunchSpec{ dim3((u32)grid), dim3(LAUNCH_THREADS), SmemBytes(), stream, pdl }, params);
	}
}

// moe/nvfp4_expert_wgmma_stream_binding.cu
// Torch binding of the wgmma-stream kernel: expert_wgmma_run, one launch of
// okc::ExpertWgmmaStreamKernel for MIN_TOKENS <= M <= MAX_TOKENS tokens. Host side:
// _expert_layout_wgmma_weights, _expert_layout_wgmma_pack_scales,
// _expert_layout_wgmma_scratch.

// w13 / w2: the K-permuted packed copies of W13 / W2, scale_w13 / scale_w2 / norm_weight: global scales and the post-norm
// weight as given, scratch: the three tensors of _expert_layout_wgmma_scratch (okc::BindScratch). Routes whose id is outside
// [local_start, local_start + 32) belong to other ranks.
void expert_wgmma_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor scale_w13, torch::Tensor scale_w2, torch::Tensor norm_weight,
	std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor out,
	int64_t local_start, int64_t grid, bool pdl)
{
	TORCH_CHECK(x.size(0) >= okc::MIN_TOKENS && x.size(0) <= okc::MAX_TOKENS, "expert_wgmma_run: ", okc::MIN_TOKENS, " <= M <= ", okc::MAX_TOKENS);
	TORCH_CHECK(grid + 1 <= okc::FIXUP_SLOTS, "expert_wgmma_run: grid + 1 <= ", okc::FIXUP_SLOTS);
	TORCH_CHECK((size_t)scratch[0].numel() >= okc::SCRATCH_INTS && (size_t)scratch[1].numel() >= okc::SCRATCH_FLOATS
			&& (size_t)scratch[2].numel() >= okc::SCRATCH_BF16,
		"expert_wgmma_run: scratch too small");
	okc::Params params{};
	params.scale_w13 = (const f32*)scale_w13.data_ptr();
	params.scale_w2 = (const f32*)scale_w2.data_ptr();
	params.norm_weight = (const __nv_bfloat16*)norm_weight.data_ptr();
	params.w13 = (const u8*)w13.data_ptr();
	params.w2 = (const u8*)w2.data_ptr();
	params.zero = 0;
	params.x = (const __nv_bfloat16*)x.data_ptr();
	params.topk_ids = (const i32*)topk_ids.data_ptr(); // (16 B aligned, as the routing loads it: the caller's contract)
	params.topk_w = (const f32*)topk_w.data_ptr();
	params.tokens = (i32)x.size(0);
	params.local_start = (i32)local_start;
	okc::BindScratch(params, (i32*)scratch[0].data_ptr(), (f32*)scratch[1].data_ptr(), (__nv_bfloat16*)scratch[2].data_ptr());
	params.out = (__nv_bfloat16*)out.data_ptr();
	const cudaError_t status = okc::LaunchExpertWgmma(params, grid, pdl, at::cuda::getCurrentCUDAStream());
	TORCH_CHECK(status == cudaSuccess, "expert_wgmma_run failed: ", cudaGetErrorString(status));
}

'''
)
_EXPERT_DECLARATIONS = r'''// moe/nvfp4_expert_declarations.cpp
// Prototypes of the MoE torch bindings, the cpp_sources of each MoE extension. Each
// extension defines and exports its own: expert_stream_run, expert_wgmma_run,
// expert_static_run and expert_static_two_tile_run.

#include <torch/extension.h>

void expert_stream_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor scale_w13, torch::Tensor scale_w2, torch::Tensor norm_weight, torch::Tensor x,
	torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor inter, torch::Tensor z, torch::Tensor squares, torch::Tensor counters,
	torch::Tensor out, int64_t grid, bool exact, int64_t gemm1_loads, bool pdl);
void expert_wgmma_run(torch::Tensor w13, torch::Tensor w2, torch::Tensor scale_w13, torch::Tensor scale_w2, torch::Tensor norm_weight,
	std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor out,
	int64_t local_start, int64_t grid, bool pdl);
void expert_static_two_tile_run(std::vector<torch::Tensor> weights, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids,
	torch::Tensor topk_w, torch::Tensor out, int64_t grid);
void expert_static_run(std::vector<torch::Tensor> weights, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids,
	torch::Tensor topk_w, torch::Tensor out, int64_t grid);

'''


# Split-KV attention: every attention shape without a self-gather plan;
# _uses_code_space_verify's q_len 8 shapes (full at batch 1 / 16 / 32, sliding
# at batch 16 / 32) on the code-space-P build (SPLIT_KV_ATTENTION_CODE_SPACE_P).
# Per-request split-KV (MODE 1 / 3 + speculative variants) or, on full layers
# with several requests, the flat persistent kernel. The kernel zeroes the
# workspace.


# Host side of the split-KV attention kernels: launch plan, workspace, launch.
#
# Workspace contract: ws_acc [rows][64] / ws_l [rows] are FP32 partial sums in the
# absolute frame (o * 2^m, l * 2^m, m a row's softmax max) and ws_cnt the per-(request,
# pair) tickets and cooperative counters / epochs; all zero at creation. The partial sums and tickets are zero again after
# every launch (whoever finalizes a row resets them); the epochs persist and count launches, and each launch's last arrival
# zeroes the next launch's counter. Every split-KV build of a module can thus share one workspace per device.

_split_kv_attention_HEAD_DIM = 64  # head_dim of the supported layout
_split_kv_attention_Q_HEADS_PER_PAIR = 16  # query heads per KV-head pair (the kernel's unit of work)
_split_kv_attention_MAX_FLAT_BATCH = (
    64  # flat partition: requests per call (the kernels' MAX_SEGMENTS: a CTA keeps <= 64 segments)
)
_split_kv_attention_TILE_KEYS = 64  # keys per pipeline tile
_split_kv_attention_WORKSPACE_MIN_ROWS = (
    1 << 15
)  # _split_kv_attention_workspace grows to at least this many rows
_split_kv_attention_LOG2E = 1.4426950408889634  # log2(e), to full double precision
# the per-request grids of one long request run below the CTA target by this ratio: 2 x 132 SMs gives 252 CTAs
_split_kv_attention_HEADROOM_NUM = 21
_split_kv_attention_HEADROOM_DEN = 22

_split_kv_attention_INV_FREQ = {}
_split_kv_attention_WORKSPACES = {}
_split_kv_attention_NUM_SMS = {}


def _split_kv_attention_cached(cache, key, make):
    """Memoized builder for device properties and small derived tensors."""
    value = cache.get(key)
    if value is None:
        value = make()
        cache[key] = value
    return value


def _split_kv_attention_inv_freq(theta, device):
    """RoPE inverse frequencies, 1 / theta^(2i / head_dim), one per pair (zeros without RoPE)."""

    def make():
        if theta:
            inv_freq = 1.0 / (
                theta
                ** (
                    torch.arange(0, _split_kv_attention_HEAD_DIM, 2, device=device).float()
                    / _split_kv_attention_HEAD_DIM
                )
            )
        else:
            inv_freq = torch.zeros(_split_kv_attention_HEAD_DIM // 2, device=device)
        return inv_freq.float().contiguous()

    return _split_kv_attention_cached(_split_kv_attention_INV_FREQ, (float(theta), str(device)), make)


def _split_kv_attention_workspace(n_rows, device):
    """Persistent FP32 accumulators and int32 counters (see the contract above)."""
    key = str(device)
    workspace = _split_kv_attention_WORKSPACES.get(key)
    if workspace is None or workspace[0].numel() < n_rows * _split_kv_attention_HEAD_DIM:
        n = max(n_rows, _split_kv_attention_WORKSPACE_MIN_ROWS)
        workspace = (
            torch.zeros(n * _split_kv_attention_HEAD_DIM, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.float32, device=device),
            torch.zeros(n, dtype=torch.int32, device=device),
        )
        _split_kv_attention_WORKSPACES[key] = workspace
    return workspace


def _split_kv_attention_num_sms(device):
    return _split_kv_attention_cached(
        _split_kv_attention_NUM_SMS,
        str(device),
        lambda: torch.cuda.get_device_properties(device).multi_processor_count,
    )


def _split_kv_attention_splits(tiles, quota):
    """Splits per (request, KV pair): at least 1, at most one per tile."""
    return max(1, min(tiles, quota))


def _split_kv_attention_copies(n, cap):
    """Workspace copies: at least 1, at most cap."""
    return max(1, min(n, cap))


def _split_kv_attention_tiles(q_len, window, max_pages, page_size):
    """64-key tiles of the longest request the page table allows (sliding: the window plus the block)."""
    keys = max_pages * page_size
    keys_max = min(window + q_len - 1, keys) if window else keys
    return max(1, (keys_max + _split_kv_attention_TILE_KEYS - 1) // _split_kv_attention_TILE_KEYS)


def _split_kv_attention_plan(batch, pairs, q_len, window, max_pages, page_size, device, has_flat_verify=True):
    """Launch plan: n_splits CTAs per (request, KV pair) or, flat, per KV pair over all requests; workspace_copies of the workspace;
    cooperative_finalize = the cooperative finalize (Launch drops it when the grid is not resident). has_flat_verify: the module has the flat
    q_len 8 kernel (else full q_len 8 layers run per request)."""
    num_sms = _split_kv_attention_num_sms(device)
    target = 2 * num_sms
    if not window and 1 < batch <= _split_kv_attention_MAX_FLAT_BATCH and (q_len == 1 or has_flat_verify):
        # Full layer, several requests: equal shares of all requests' keys, about 2 CTAs per SM; q_len 8
        # finalizes grid-wide after all segments.
        return dict(
            n_splits=max(1, target // pairs), flat=1, workspace_copies=1, cooperative_finalize=int(q_len == 8)
        )
    tiles = _split_kv_attention_tiles(q_len, window, max_pages, page_size)
    request_pairs = batch * pairs
    if not window:
        # Long requests: split-KV over 2 CTAs per SM with headroom. Cooperative finalize for q_len 8 and for the long
        # grids (>= 64 splits), whose last-CTA finalize would read and zero tens of KB from one SM.
        n = _split_kv_attention_splits(
            tiles,
            (target * _split_kv_attention_HEADROOM_NUM) // _split_kv_attention_HEADROOM_DEN // request_pairs,
        )
        if q_len == 8 and not has_flat_verify and n <= 5:
            # P rounded to E4M3 (no code space): the error grows as a request's keys sit on fewer shares, and at 5 splits it
            # reaches the bound. 8 splits of these batches no longer fit resident, so they run MODE 1.
            n = _split_kv_attention_splits(tiles, 8)
        return dict(
            n_splits=n,
            flat=0,
            workspace_copies=_split_kv_attention_copies(n, 8),
            cooperative_finalize=int(q_len == 8 or n >= 64),
        )
    if q_len == 8:
        # Sliding, q_len 8: about one CTA per SM, plain split-KV plus the cooperative finalize (every CTA normalizes a
        # slice of the rows).
        return dict(
            n_splits=_split_kv_attention_splits(tiles, num_sms // request_pairs),
            flat=0,
            workspace_copies=1,
            cooperative_finalize=1,
        )
    # Sliding, q_len 1: plain split-KV, a single workspace copy.
    return dict(
        n_splits=_split_kv_attention_splits(tiles, target // request_pairs),
        flat=0,
        workspace_copies=1,
        cooperative_finalize=0,
    )


def _split_kv_attention_run(
    data, extension, n_splits, flat, workspace_copies, cooperative_finalize, pdl=False
):
    """One split_kv_attention_run() of a split-KV build (`extension`); Launch drops cooperative_finalize when the grid is not resident. None when `extension` lacks the
    instantiation the plan implies (nothing enqueued)."""
    cfg = data["config"]
    batch, q_len = cfg["batch"], cfg["q_len"]
    query_heads, kv_heads, head_dim, page_size = (
        cfg["num_q_heads"],
        cfg["num_kv_heads"],
        cfg["head_dim"],
        cfg["page_size"],
    )
    qkv = data["qkv"]
    device = qkv.device
    out = torch.empty((batch, q_len, query_heads * head_dim), dtype=torch.bfloat16, device=device)
    ws_acc, ws_l, ws_cnt = _split_kv_attention_workspace(
        batch * (kv_heads // 2) * workspace_copies * q_len * _split_kv_attention_Q_HEADS_PER_PAIR, device
    )
    scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * _split_kv_attention_LOG2E
    ok = extension.split_kv_attention_run(
        qkv,
        data["seq_lens"],
        data["cache_loc"],
        data["k_cache"],
        data["v_cache"],
        data["page_table"],
        data["k_scale"],
        data["v_scale"],
        _split_kv_attention_inv_freq(cfg["rope_theta"], device),
        out,
        ws_acc,
        ws_l,
        ws_cnt,
        batch,
        q_len,
        query_heads,
        kv_heads,
        page_size,
        cfg["window"],
        1 if cfg["rope_theta"] else 0,
        n_splits,
        flat,
        workspace_copies,
        scale_log2,
        bool(cooperative_finalize),
        bool(pdl),
    )
    return out if ok else None


def _split_kv_attention_launch(data, extension, has_flat_verify=True, pdl=False):
    """_split_kv_attention_plan for the shape, then split_kv_attention_run()."""
    cfg = data["config"]
    plan = _split_kv_attention_plan(
        cfg["batch"],
        cfg["num_kv_heads"] // 2,
        cfg["q_len"],
        cfg["window"],
        data["page_table"].shape[1],
        cfg["page_size"],
        data["qkv"].device,
        has_flat_verify,
    )
    return _split_kv_attention_run(
        data,
        extension,
        plan["n_splits"],
        plan["flat"],
        plan["workspace_copies"],
        plan["cooperative_finalize"],
        pdl,
    )


_SPLIT_KV_ATTENTION_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
'''
    + _ATTENTION_ATTENTION_CALL_TENSORS_H
    + r'''#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <algorithm>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_WARP_CUH
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + r'''#include <cuda_fp16.h>
#include <cuda_runtime.h>
'''
    + _ATTENTION_ATTENTION_COMMON_CUH
    + r'''// attention/split_kv_attention.cuh
// Split-KV attention: one source, several builds. SplitKvAttentionKernel<L, FLAT, MODE>, q_len L = 1 (decode) or
// 8 (verify), any power-of-two number of KV head pairs, head dim 64, 16 query heads per pair, FP8 cache of any
// power-of-two page size. Each output is split by keys: CTAs process tiles independently and merge absolute-frame partials
// (attention_common.cuh) in FP32 in a global workspace.
//
// Operating model:
//   FLAT:     one persistent grid over equal shares of all requests' keys laid end to end (full layers, several
//             requests). About 2 CTAs per SM. A CTA's share is cut into segments, one per request it touches.
//             Warp-specialized: 128 producer threads issue every K/V copy (cp.async) into a ring of STAGES 64-key stages,
//             so the consumers never stall on issue; each stage is handed over with mbarriers (stage_full: copies
//             landed; stage_empty: one arrival per consumer warp).
//   per-request: grid (n_splits, batch, pairs), consumers only: each warp issues its own copies, STAGES = 3. MODE picks
//             the merge: 1 plain (red.add, then a ticket; the last CTA finalizes), 3 cooperative (every CTA resident,
//             an arrival counter, each CTA finalizes a slice of the rows).
//             +8 speculative length (one request, page size 1: seq from the page table's width, checked before any
//             write; a miss re-runs the segment: any other width is correct, only slower).
//             Each build's flags name the modes and macros it uses; others are not built.
//   math:     q_len 1: warp = (KV head, key half), f16 mma.sync, online softmax. q_len 8: warpgroup = KV head, QK on
//             FP8 wgmma, V -> V^T by each warp, PV on FP8 wgmma with the ones rows. With
//             -DSPLIT_KV_ATTENTION_CODE_SPACE_P, QK accumulates in f16 and P is code-space; without it (per-request
//             only: a static_assert stops a flat build) P is exp2 rounded to e4m3 with the share's first-tile max at 2^0:
//             keys more than 10 log2 units below the offset round to 0, which is up to 18 below a later max, as the offset
//             rises only past 2^8.
//   barriers: named barrier per warpgroup (3 + wg), consumers (1), producers (2); the stage mbarriers; a CTA barrier at
//             the end of each segment, because the next segment reuses shared memory.
// Invariants: workspace rows and tickets zero between launches (whoever finalizes resets them); the
// cooperative modes only when the whole grid is resident (Launch drops them otherwise); stage.shared writes read by a
// wgmma fenced to the async proxy; no non-wgmma definition of wgmma accumulators (ptxas C7515 serializes every wgmma).
//
// Build macros: SPLIT_KV_ATTENTION_DECODE_MODES / SPLIT_KV_ATTENTION_VERIFY_MODES pick the instantiations per q_len (bit
// 16 flat, bit m per-request MODE m).
// SPLIT_KV_ATTENTION_PRE_WAIT_KV: the speculative kernels issue everything that reads
// only graph inputs (page indices, constants, the first K/V tiles) before griddepcontrol.wait.
// SPLIT_KV_ATTENTION_TWO_CTAS_PER_SM: per-request q_len 1 grids at most 2 CTAs per SM (Launch pads their shared memory).
// SPLIT_KV_ATTENTION_FLAT_EARLY_O_PROJECTION: flat q_len 1 launches the dependent kernel before its tiles.
// Launch<L> launches the mode the host plan implies;
// a speculative-length mode (+8) that is not built falls back to its plain mode, and
// a mode not built returns false before anything is enqueued.
//
// Everything stays in one anonymous namespace: internal linkage changes what the inliner does, and the kernels'
// instruction sequences depend on it.

namespace
{
	namespace ptx = okc::ptx;

	__device__ __noinline__ void SpinFail()
	{
		__trap();
	} // (out of line: keeps the trap off the polling loop's code)
	template<int Q_LEN, bool FLAT>
	struct Config
	{
		static constexpr int CONSUMERS = (Q_LEN == 1) ? 128 : 256; // consumer threads per CTA
		// flat kernel on sm_90: one extra producer warp issues every K/V copy (warp specialization), so the
		// consumers never stall in cp.async issue; the stages are handed over with mbarriers
		static constexpr bool WARP_SPEC = FLAT;
		static constexpr int PRODUCERS = WARP_SPEC ? 128 : 0; // producer threads
		static constexpr int CTA_THREADS = CONSUMERS + PRODUCERS;     // threads per CTA
		static constexpr int MIN_CTAS_PER_SM = 2;          // CTAs per SM the registers must allow
		// setmaxnreg split of the CTA's registers (launch: 65536 / (MIN_CTAS_PER_SM * CTA_THREADS), rounded down to 8)
		static constexpr int BASE_REGISTERS = (65536 / (MIN_CTAS_PER_SM * CTA_THREADS)) / 8 * 8 > 255 ? 248 : (65536 / (MIN_CTAS_PER_SM * CTA_THREADS)) / 8 * 8;
		// the producers only issue copies, so they need few registers; setmaxnreg gives the rest to the consumers
		static constexpr int PRODUCER_REGS = (Q_LEN == 1) ? 56 : 32;
		static constexpr int CONSUMER_REGS = ((BASE_REGISTERS * CTA_THREADS - PRODUCER_REGS * PRODUCERS) / (CONSUMERS > 0 ? CONSUMERS : 1)) / 8 * 8 > 248
			? 248
			: ((BASE_REGISTERS * CTA_THREADS - PRODUCER_REGS * PRODUCERS) / (CONSUMERS > 0 ? CONSUMERS : 1)) / 8 * 8;
		// cp.async pipeline depth (64-key tiles): deep for the long flat runs, shallow (smaller shared memory,
		// more CTAs per SM) for the per-request grids of sliding windows / one request
		static constexpr int STAGES = FLAT ? ((Q_LEN == 1) ? 3 : 4) : 3;
		// producer passes: PRODUCERS/8 rows each must tile the 64-row tile exactly (else rows go missing and the consumers wait
		// forever on the stage barrier)
		static_assert(!WARP_SPEC || (PRODUCERS % 8 == 0 && PRODUCERS >= 8 && 64 % (PRODUCERS >= 8 ? PRODUCERS / 8 : 1) == 0),
			"producer threads must cover a tile in whole passes");
	};
#ifdef SPLIT_KV_ATTENTION_PRE_WAIT_KV
	constexpr bool PRE_WAIT_BUILD = true;
#else
	constexpr bool PRE_WAIT_BUILD = false;
#endif
	constexpr int TILE = 64;
	constexpr int TILE_ROW_BYTES = 128;                // bytes per tile row: 2 KV heads x 64
	constexpr int STAGE_BYTES = TILE * TILE_ROW_BYTES; // 8 KB per stage for K (same for V)
	constexpr int MAX_REQUESTS = 512;                // flat partition: the prefix-sum array's size (the host launches at most 64 requests)
	constexpr int MAX_SEGMENTS = 64;               // flat partition: segments per CTA

	struct Params
	{
		const __nv_bfloat16* qkv;
		const int* seq_lens;
		const int64_t* cache_loc;
		uint8_t* k_cache;
		uint8_t* v_cache;
		const int* page_table;
		const float* k_scale;
		const float* v_scale;
		const float* inv_freq;
		__nv_bfloat16* out;
		float* workspace;
		float* row_sums;
		int* counters;
		int batch, query_heads, kv_heads, page_size, max_pages, window, rope, n_splits, flat, copies;
		int qkv_stride, row_bytes;
		float scale_log2;  // sm_scale * qk_scale_factor * log2(e)
		int cooperative;          // per-request grids that are all resident: every CTA finalizes a slice of the rows
		int log2_page;            // log2(page size)
		int log2_row;           // log2(row bytes of a cache row: kv_heads * 64)
		int offsets_32bit;         // both caches below 4 GB (32-bit cache offsets); else the 64-bit path
		unsigned split_reciprocal; // ceil(2^32 / n_splits) (0: n_splits == 1)
	};

	// named barriers: warpgroup wg's own (id 3 + wg) and the consumer warps' (id 1, CONSUMERS threads)
	__device__ __forceinline__ void WarpgroupSync(int wg)
	{
		ptx::NamedBarrierSync<128>(3 + wg);
	}
	template<bool WARP_SPEC, int CONSUMERS>
	__device__ __forceinline__ void ConsumerSync()
	{
		if constexpr (WARP_SPEC)
		{
			ptx::NamedBarrierSync<1, CONSUMERS>();
		}
		else
		{
			__syncthreads();
		}
	}

	__device__ __forceinline__ uint8_t ToE4m3(float value)
	{
		return (uint8_t)__nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
	}

	// V B-fragments for 16 keys from first_key (rows first_key + 2 quad_lane, +1, +8, +9), head kv_head, dims 8 quad ...
	__device__ __forceinline__ void LoadVFragments(const uint8_t* v_tile, int first_key, int kv_head, int quad, int quad_lane, uint32_t* b0, uint32_t* b1)
	{
		const int row_chunk = kv_head * 4 + (quad >> 1), offset = (quad & 1) * 8;
		const int key = first_key + 2 * quad_lane;
		const uint2 v0 = *reinterpret_cast<const uint2*>(v_tile + key * TILE_ROW_BYTES + ((row_chunk ^ (key & 7)) << 4) + offset);
		const uint2 v1 = *reinterpret_cast<const uint2*>(v_tile + (key + 1) * TILE_ROW_BYTES + ((row_chunk ^ ((key + 1) & 7)) << 4) + offset);
		const uint2 v2 = *reinterpret_cast<const uint2*>(v_tile + (key + 8) * TILE_ROW_BYTES + ((row_chunk ^ ((key + 8) & 7)) << 4) + offset);
		const uint2 v3 = *reinterpret_cast<const uint2*>(v_tile + (key + 9) * TILE_ROW_BYTES + ((row_chunk ^ ((key + 9) & 7)) << 4) + offset);
		uint32_t word;
		word = ptx::Permute(v0.x, v1.x, 0x5140);
		b0[0] = ptx::E4m3x2LowToF16(word);
		b0[1] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v0.x, v1.x, 0x7362);
		b0[2] = ptx::E4m3x2LowToF16(word);
		b0[3] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v0.y, v1.y, 0x5140);
		b0[4] = ptx::E4m3x2LowToF16(word);
		b0[5] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v0.y, v1.y, 0x7362);
		b0[6] = ptx::E4m3x2LowToF16(word);
		b0[7] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v2.x, v3.x, 0x5140);
		b1[0] = ptx::E4m3x2LowToF16(word);
		b1[1] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v2.x, v3.x, 0x7362);
		b1[2] = ptx::E4m3x2LowToF16(word);
		b1[3] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v2.y, v3.y, 0x5140);
		b1[4] = ptx::E4m3x2LowToF16(word);
		b1[5] = ptx::E4m3x2HighToF16(word);
		word = ptx::Permute(v2.y, v3.y, 0x7362);
		b1[6] = ptx::E4m3x2LowToF16(word);
		b1[7] = ptx::E4m3x2HighToF16(word);
	}

	// K-major operand with 64-byte rows, 64B swizzle (8-row atoms of 512 bytes)
	__device__ __forceinline__ uint64_t Swizzle64Descriptor(uint32_t addr)
	{
		return ptx::SmemDescriptor<ptx::Swizzle::B64>(addr, 16, 512);
	}
#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
	// Code-space P of one q_len 8 tile (attention_common.cuh). The offsets come from the first tile's row maxima and
	// rise only when a later tile would overflow code 126 (o and the row sums rescaled; the previous tile's PV has
	// finished). p_frags: the PV wgmma's e4m3 A fragments.
	__device__ __forceinline__ void CodeTile(const uint32_t (&scores)[16], float scale, __half2 code_slope, bool& first_tile, float (&offsets)[2],
		float (&acc)[8][4], float (&sum_acc)[4], uint32_t (&p_frags)[2][4])
	{
		if (first_tile)
		{
			float max_lo, max_hi;
			attention::RowMax(scores, scale, max_lo, max_hi);
			offsets[0] = attention::CodeOffset(max_lo);
			offsets[1] = attention::CodeOffset(max_hi);
			first_tile = false;
		}
		uint32_t codes[16];
		attention::Codes(scores, code_slope, offsets[0], offsets[1], codes);
		if (attention::CodesOverflow(codes))
		{
			float max_lo, max_hi;
			attention::RowMax(scores, scale, max_lo, max_hi);
			const float new_lo = fmaxf(offsets[0], attention::CodeOffset(max_lo)), new_hi = fmaxf(offsets[1], attention::CodeOffset(max_hi));
			const float scale_lo = ptx::Ex2(offsets[0] - new_lo), scale_hi = ptx::Ex2(offsets[1] - new_hi);
#pragma unroll
			for (int t8 = 0; t8 < 8; ++t8)
			{
				acc[t8][0] *= scale_lo;
				acc[t8][1] *= scale_lo;
				acc[t8][2] *= scale_hi;
				acc[t8][3] *= scale_hi;
			}
			sum_acc[0] *= scale_lo;
			sum_acc[1] *= scale_lo;
			sum_acc[2] *= scale_hi;
			sum_acc[3] *= scale_hi;
			offsets[0] = new_lo;
			offsets[1] = new_hi;
			attention::Codes(scores, code_slope, offsets[0], offsets[1], codes);
		}
		attention::CodeFragments(codes, p_frags);
	}
#endif
	// Keep the tile state live across a wgmma wait: the accumulators and row sums, and the P fragments of the in-flight PV.
	__device__ __forceinline__ void PinAccumulators(float* acc_ptr, float (&sum_acc)[4])
	{
#pragma unroll
		for (int k = 0; k < 32; ++k)
		{
			ptx::PinF32(acc_ptr[k]);
		}
#pragma unroll
		for (int k = 0; k < 4; ++k)
		{
			ptx::PinF32(sum_acc[k]);
		}
	}
	__device__ __forceinline__ void PinFragments(uint32_t (&p_frags)[2][4])
	{
#pragma unroll
		for (int k = 0; k < 8; ++k)
		{
			ptx::PinU32(p_frags[k >> 2][k & 3]);
		}
	}

#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
	// QK^T of a SPLIT_KV_ATTENTION_CODE_SPACE_P tile on f16 accumulators: Q tile descriptor query_desc (low word query_desc_lo), K stage low word k_desc_lo.
	__device__ __forceinline__ void IssueQkF16(uint32_t (&scores)[16], uint64_t query_desc, uint32_t query_desc_lo, uint32_t k_desc_lo)
	{
		ptx::WgmmaFence();
		const uint64_t k_desc = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | k_desc_lo;
		const uint64_t k_desc2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (k_desc_lo + 2u);
		const uint64_t query_desc2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (query_desc_lo + 2u);
		ptx::WgmmaE4m3SsF16Scaled<64>(scores, query_desc, k_desc, 0);
		ptx::WgmmaE4m3SsF16Scaled<64>(scores, query_desc2, k_desc2, 1);
		ptx::WgmmaCommit();
	}

	// Window / causal / range edges of a SPLIT_KV_ATTENTION_CODE_SPACE_P tile: f16 -inf (0xfc00) in the masked halves of the warp's scores
	// (scores[2 n_tile + half]: token first_token + half, keys tile_start + 8 n_tile + 2 quad_lane + {0, 1}).
	__device__ __forceinline__ void MaskScoresF16(uint32_t (&scores)[16], int window, int first_token, int start, int end, int tile_start, int quad_lane)
	{
		attention::MaskKeysOutside(scores, tile_start, quad_lane, first_token,
			[&](int token_pos)
			{
				return make_int2(window ? max(start, token_pos - window + 1) : start, min(end - 1, token_pos));
			});
	}
#endif
	// floor(x / d) for 0 <= x < 2^24 and 1 <= d < 2^24 through the float reciprocal (one correction step):
	// ~8 instructions instead of the ~20 of an integer division, which matters in once-per-launch (cold) code
	__device__ __forceinline__ int DivideViaFloat(int dividend, int divisor)
	{
		// approximate reciprocal (MUFU.RCP, no IEEE slow-path call: the correction below absorbs its error)
		const float reciprocal = __fdividef(1.f, __int2float_rn(divisor));
		int quotient = __float2int_rz(__int2float_rn(dividend) * reciprocal);
		const int remainder = dividend - quotient * divisor;
		quotient += (remainder >= divisor) - (remainder < 0);
		return quotient;
	}
	// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes): no 64-bit multiplies
	// in the once-per-launch address math
	typedef int Offset32;
	__device__ __forceinline__ const uint8_t* CacheRow(const uint8_t* base, const Params& params, int64_t row, int col_bytes)
	{
		if (params.offsets_32bit)
		{
			return base + (((uint32_t)row << params.log2_row) + (uint32_t)col_bytes);
		}
		return base + row * params.row_bytes + col_bytes;
	}
	// `for (e = tid; e < N; e += NTH)` with a compile-time trip count: fully unrolled, the tail predicated (the
	// once-executed prologue loops otherwise keep 3-4 branches each; a taken branch costs 60-100 cycles cold)
	template<int TRIP_COUNT, int STRIDE, class Body>
	__device__ __forceinline__ void UnrolledThreadFor(int tid, Body&& body)
	{
#pragma unroll
		for (int base = 0; base < TRIP_COUNT; base += STRIDE)
		{
			const int k = base + tid;
			if ((TRIP_COUNT % STRIDE) == 0 || k < TRIP_COUNT)
			{
				body(k);
			}
		}
	}
	// four floats -> four e4m3 bytes (x0 in the low byte), saturating
	__device__ __forceinline__ uint32_t PackF32ToE4m3x4(float x0, float x1, float x2, float x3)
	{
		return (uint32_t)ptx::PackE4m3x2(x0, x1) | ((uint32_t)ptx::PackE4m3x2(x2, x3) << 16);
	}
	// four f16 (two f16x2 words, low first) -> four e4m3 bytes (low byte first)
	__device__ __forceinline__ uint32_t PackF16ToE4m3x4(uint32_t word0, uint32_t word1)
	{
		__half2_raw raw_lo, raw_hi;
		raw_lo.x = (unsigned short)(word0 & 0xffffu);
		raw_lo.y = (unsigned short)(word0 >> 16);
		raw_hi.x = (unsigned short)(word1 & 0xffffu);
		raw_hi.y = (unsigned short)(word1 >> 16);
		const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(raw_lo, __NV_SATFINITE, __NV_E4M3);
		const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(raw_hi, __NV_SATFINITE, __NV_E4M3);
		return (lo & 0xffffu) | (hi << 16);
	}

	template<int Q_LEN, bool FLAT>
	struct Smem
	{
		uint8_t k_stages[Config<Q_LEN, FLAT>::STAGES * STAGE_BYTES];
		uint8_t v_stages[Config<Q_LEN, FLAT>::STAGES * STAGE_BYTES];
		// (no code reads the gaps. They hold the members around them at fixed shared-memory offsets: removing one moves
		// the stages' barriers and page windows, which changes the kernels' immediates and which lines they share)
		uint64_t layout_gap_a[8];
		uint64_t page_barriers[4]; // flat kernels' producers (WARP_SPEC): page-index slots landed (TMA)
		int layout_gap_b[2];
		alignas(128) int page_windows[4][80]; // WARP_SPEC: page indices of upcoming tiles (16-byte aligned window)
		uint64_t stage_full[8];             // WARP_SPEC: stage landed (32 producer lanes arrive as their copies complete)
		uint64_t stage_empty[8];            // WARP_SPEC: stage consumed (one arrival per consumer warp)
		uint64_t layout_gap_c[10];
		int page_indices[2 * Config<Q_LEN, FLAT>::STAGES * TILE];
		// raw q rows of the block (bf16, prologue only). q_len 8: then, per tile (double buffer) and KV head, V^T as 72
		// rows (64 dims + 8 ones rows) x 64 keys (permuted to the P register order), K-major with 64B swizzle: 4 x 4608 bytes
		alignas(1024) uint8_t query_vt[(Q_LEN == 1) ? Q_LEN * 16 * 64 * 2 : 18432];
		// q_len 8: the block's e4m3 queries per KV head (64 rows x 64 dims, K-major, 64B swizzle)
		alignas(1024) uint8_t query_e4m3[(Q_LEN == 8) ? 8192 : 16];
		__device__ __forceinline__ __nv_bfloat16* QueryStaging() { return reinterpret_cast<__nv_bfloat16*>(query_vt); }
		__nv_bfloat16 new_kv_staging[Q_LEN * 4 * 64]; // raw k (2 heads) then v (2 heads) rows per token
		uint8_t new_keys[Q_LEN * TILE_ROW_BYTES];           // new keys of the block, [j][2 heads x 64] e4m3
		uint8_t new_values[Q_LEN * TILE_ROW_BYTES];
		float rope_cos[Q_LEN * 32];
		float rope_sin[Q_LEN * 32];
		float inv_freq[32];   // RoPE inverse frequencies (staged with cp.async)
		float kv_scales[4];      // k_scale, v_scale
		long long cache_rows[Q_LEN]; // cache rows of the block's tokens
		int is_last_cta;
		int epoch_copy; // the cooperative barrier's flag, read early (prologue) with the constants
		int key_sums[FLAT ? MAX_REQUESTS + 1 : 1];
		int segments[FLAT ? MAX_SEGMENTS : 1][3];
		int num_segments;
		int cta_key_start, cta_key_end; // this CTA's key range (warp 0 -> everyone)
		int layout_gap_d[(FLAT ? MAX_SEGMENTS : 1) * 3 + 2 + (FLAT ? 16 : 1) * 4];
		uint64_t layout_gap_e[(FLAT ? 16 : 1) * 2];
	};

	// RoPE on PAIRS consecutive (dim, dim + 1) pairs from pair first_pair of token j, from the table in shared memory.
	template<int PAIRS, class Layout>
	__device__ __forceinline__ void RopeFromCosSin(const Layout& smem, float* dims, int j, int first_pair)
	{
#pragma unroll
		for (int k = 0; k < PAIRS; ++k)
		{
			const int i = first_pair + k;
			const float cosine = smem.rope_cos[j * 32 + i], sine = smem.rope_sin[j * 32 + i];
			const float a0 = dims[2 * k], a1 = dims[2 * k + 1];
			dims[2 * k] = a0 * cosine - a1 * sine;
			dims[2 * k + 1] = a0 * sine + a1 * cosine;
		}
	}

	// Rows 64..71 of warpgroup kv_head's two V^T buffers: e4m3 ones (0x38), so the PV wgmma also produces the row sums (written
	// after the first barrier: the q staging shares this space).
	template<int Q_LEN, bool FLAT>
	__device__ __forceinline__ void WriteOnesRows(Smem<Q_LEN, FLAT>& smem, int tid, int kv_head)
	{
		const int group_thread = tid & 127;
		*reinterpret_cast<uint2*>(smem.query_vt + ((group_thread >> 6) * 2 + kv_head) * 4608 + 4096 + (group_thread & 63) * 8) =
			make_uint2(attention::E4M3_ONES, attention::E4M3_ONES);
	}

	// counters slots (int32, zero at creation; tickets zero again after every launch, epochs persist): [0, 4096) the
	// per-(request, KV pair) tickets; per-request cooperative finalize: key counters COOP_COUNTER_EVEN / _ODD + request_pair (alternating with the epoch's
	// parity), epoch COOP_EPOCH + request_pair; flat cooperative finalize: grid counters FLAT_COUNTER + parity, epoch FLAT_EPOCH
	// (past the per-pair ranges: 24576 + 4096 per-pair epochs end at 28672).
	constexpr int COOP_COUNTER_EVEN = 8192;
	constexpr int COOP_COUNTER_ODD = 12288;
	constexpr int COOP_EPOCH = 24576;
	constexpr int FLAT_COUNTER = 30020;
	constexpr int FLAT_EPOCH = 30022;

	// Cooperative-finalize arrival (thread 0, after a CTA barrier: the acq_rel add releases the CTA's atomic adds and acquires
	// the others'): `add` to this launch's counter (`epoch`'s parity); the arrival that completes `target` zeroes the
	// other parity's counter (unused until the next launch) and publishes epoch + 1, so no departure counter is needed
	// at the end of the kernel; every other arrival spins (bounded) until the counter reaches target.
	__device__ __forceinline__ void CooperativeArrive(int* counter, int* other_counter, int* epoch_slot, int epoch, int add, int target)
	{
		const int old = ptx::AtomicAddAcqRel(counter, add);
		if (old + add == target)
		{
			*other_counter = 0;
			*epoch_slot = epoch + 1;
		}
		else
		{
			// bounded by an iteration count (2^24 polls: seconds; a %globaltimer read per poll slowed the barriers ~1%)
			unsigned spins = 0;
			for (;;)
			{
				if (ptx::LoadAcquire(counter) >= target)
				{
					break;
				}
				if (++spins > (1u << 24))
				{
					SpinFail();
				}
				__nanosleep(64);
			}
		}
	}

	// Finalize epilogue of one (row, 8-dim part): y (the summed partials) * inverse, rmsnorm over the row's 8 lanes
	// (shuffles: every lane of the warp calls it), * sigmoid(gate) (bf16x8), packed to bf16x8.
	__device__ __forceinline__ uint4 GatedOutput8(float (&sums)[8], const float inverse, const uint4& gate)
	{
		float sum_sq = 0.f;
#pragma unroll
		for (int k = 0; k < 8; ++k)
		{
			sums[k] = sums[k] * inverse;
			sum_sq += sums[k] * sums[k];
		}
		sum_sq = ptx::OctSum(sum_sq);
		const float rms = rsqrtf(sum_sq * (1.f / 64.f) + 1e-5f);
		const __nv_bfloat162* gate_pairs = reinterpret_cast<const __nv_bfloat162*>(&gate);
		uint4 out_word;
		uint32_t* out_words = reinterpret_cast<uint32_t*>(&out_word);
#pragma unroll
		for (int k = 0; k < 4; ++k)
		{
			const float2 gate_pair = __bfloat1622float2(gate_pairs[k]);
			const float sigmoid0 = attention::Sigmoid(gate_pair.x), sigmoid1 = attention::Sigmoid(gate_pair.y);
			__nv_bfloat162 packed = __floats2bfloat162_rn(sums[2 * k] * rms * sigmoid0, sums[2 * k + 1] * rms * sigmoid1);
			out_words[k] = *reinterpret_cast<uint32_t*>(&packed);
		}
		return out_word;
	}

	// Gate / output 16-byte words of (request b, token j, head 16 pair + query_head, dims 8 part ..).
	template<int Q_LEN>
	__device__ __forceinline__ const uint4* GateWord(const Params& params, int request, int j, int pair, int query_head, int part)
	{
		return reinterpret_cast<const uint4*>(
			params.qkv + (Offset32)(request * Q_LEN + j) * params.qkv_stride + (params.query_heads + 2 * params.kv_heads) * 64 + (16 * pair + query_head) * 64 + part * 8);
	}
	template<int Q_LEN>
	__device__ __forceinline__ uint4* OutWord(const Params& params, int request, int j, int pair, int query_head, int part)
	{
		return reinterpret_cast<uint4*>(params.out + (Offset32)(request * Q_LEN + j) * (params.query_heads * 64) + (16 * pair + query_head) * 64 + part * 8);
	}

	// Sum the copies workspace copies of one (row, 8-dim part) of request-pair request_pair, token j, head query_head, and zero them. Copies in
	// groups of 4 (loads of a group in flight together): one compact loop body, since this runs once per launch from a
	// cold instruction cache (8-way unrolling would about double the instructions).
	template<int Q_LEN>
	__device__ __forceinline__ void SumCopies(
		const Params& params, const int request_pair, const int j, const int query_head, const int part, const bool active, float (&sums)[8], float& row_sum)
	{
		if (params.copies == 1)
		{ // one copy (the common case): no copy loop, no per-copy branches
			if (active)
			{
				float* row_ptr = params.workspace + ((Offset32)(request_pair * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
				const float4 lo = __ldcg(reinterpret_cast<const float4*>(row_ptr));
				const float4 hi = __ldcg(reinterpret_cast<const float4*>(row_ptr) + 1);
				const float copy_sum = __ldcg(params.row_sums + (request_pair * Q_LEN + j) * 16 + query_head);
				sums[0] += lo.x;
				sums[1] += lo.y;
				sums[2] += lo.z;
				sums[3] += lo.w;
				sums[4] += hi.x;
				sums[5] += hi.y;
				sums[6] += hi.z;
				sums[7] += hi.w;
				row_sum += copy_sum;
				*reinterpret_cast<float4*>(row_ptr) = make_float4(0.f, 0.f, 0.f, 0.f);
				*(reinterpret_cast<float4*>(row_ptr) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (part == 0)
				{
					params.row_sums[(request_pair * Q_LEN + j) * 16 + query_head] = 0.f;
				}
			}
			return;
		}
		if (params.copies == 8)
		{ // eight copies (the one-request q_len 8 plan): every copy's loads in one round trip
			if (active)
			{ // (written out: the rolled 4-copy loop below takes two dependent L2 round trips)
				float4 lo[8], hi[8];
				float copy_sum[8];
#pragma unroll
				for (int copy = 0; copy < 8; ++copy)
				{
					const float* row_ptr = params.workspace + ((Offset32)((request_pair * 8 + copy) * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
					lo[copy] = __ldcg(reinterpret_cast<const float4*>(row_ptr));
					hi[copy] = __ldcg(reinterpret_cast<const float4*>(row_ptr) + 1);
					copy_sum[copy] = __ldcg(params.row_sums + ((request_pair * 8 + copy) * Q_LEN + j) * 16 + query_head);
				}
#pragma unroll
				for (int copy = 0; copy < 8; ++copy)
				{
					sums[0] += lo[copy].x;
					sums[1] += lo[copy].y;
					sums[2] += lo[copy].z;
					sums[3] += lo[copy].w;
					sums[4] += hi[copy].x;
					sums[5] += hi[copy].y;
					sums[6] += hi[copy].z;
					sums[7] += hi[copy].w;
					row_sum += copy_sum[copy];
					float* row_ptr = params.workspace + ((Offset32)((request_pair * 8 + copy) * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
					*reinterpret_cast<float4*>(row_ptr) = make_float4(0.f, 0.f, 0.f, 0.f);
					*(reinterpret_cast<float4*>(row_ptr) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
					if (part == 0)
					{
						params.row_sums[((request_pair * 8 + copy) * Q_LEN + j) * 16 + query_head] = 0.f;
					}
				}
			}
			return;
		}
#pragma unroll 1
		for (int first_copy = 0; first_copy < params.copies; first_copy += 4)
		{
			float4 lo[4], hi[4];
			float copy_sum[4];
#pragma unroll
			for (int i = 0; i < 4; ++i)
			{
				const int copy = first_copy + i;
				lo[i] = make_float4(0.f, 0.f, 0.f, 0.f);
				hi[i] = make_float4(0.f, 0.f, 0.f, 0.f);
				copy_sum[i] = 0.f;
				if (active && copy < params.copies)
				{
					const float* row_ptr = params.workspace + ((Offset32)((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
					lo[i] = __ldcg(reinterpret_cast<const float4*>(row_ptr));
					hi[i] = __ldcg(reinterpret_cast<const float4*>(row_ptr) + 1);
					copy_sum[i] = __ldcg(params.row_sums + ((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head);
				}
			}
#pragma unroll
			for (int i = 0; i < 4; ++i)
			{
				const int copy = first_copy + i;
				if (active && copy < params.copies)
				{
					sums[0] += lo[i].x;
					sums[1] += lo[i].y;
					sums[2] += lo[i].z;
					sums[3] += lo[i].w;
					sums[4] += hi[i].x;
					sums[5] += hi[i].y;
					sums[6] += hi[i].z;
					sums[7] += hi[i].w;
					row_sum += copy_sum[i];
					float* row_ptr = params.workspace + ((Offset32)((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
					*reinterpret_cast<float4*>(row_ptr) = make_float4(0.f, 0.f, 0.f, 0.f);
					*(reinterpret_cast<float4*>(row_ptr) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
					if (part == 0)
					{
						params.row_sums[((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head] = 0.f;
					}
				}
			}
		}
	}

	// Last-CTA finalize of a request with one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store,
	// reset the workspace. Runs once per launch, from a cold instruction cache.
	template<int Q_LEN, int CONSUMERS>
	__device__ __forceinline__ void FinalizeOneCopy(const Params& params, const int request, const int pair, const int request_pair, const float v_scale)
	{
		const int tid = threadIdx.x;
		// loads of a group of passes first (one L2 round trip per group), then math and stores; groups of 2 passes in a
		// rolled loop (this runs once per launch from a cold instruction cache: q_len 8 has 4 passes)
		constexpr int PASSES = Q_LEN * 16 / (CONSUMERS / 8);
		constexpr int GROUP_PASSES = PASSES >= 2 ? 2 : 1;
		const int part = tid & 7;
#pragma unroll 1
		for (int first_pass = 0; first_pass < PASSES; first_pass += GROUP_PASSES)
		{
			float4 lo[GROUP_PASSES], hi[GROUP_PASSES];
			float copy_sum[GROUP_PASSES];
			uint4 gate_raw[GROUP_PASSES];
#pragma unroll
			for (int i = 0; i < GROUP_PASSES; ++i)
			{
				const int head_row = (first_pass + i) * (CONSUMERS / 8) + (tid >> 3);
				const int j = head_row >> 4, query_head = head_row & 15;
				const float* row_ptr = params.workspace + ((Offset32)(request_pair * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
				lo[i] = __ldcg(reinterpret_cast<const float4*>(row_ptr));
				hi[i] = __ldcg(reinterpret_cast<const float4*>(row_ptr) + 1);
				copy_sum[i] = __ldcg(params.row_sums + (request_pair * Q_LEN + j) * 16 + query_head);
				gate_raw[i] = *GateWord<Q_LEN>(params, request, j, pair, query_head, part);
			}
#pragma unroll
			for (int i = 0; i < GROUP_PASSES; ++i)
			{
				const int head_row = (first_pass + i) * (CONSUMERS / 8) + (tid >> 3);
				const int j = head_row >> 4, query_head = head_row & 15;
				float* row_ptr = params.workspace + ((Offset32)(request_pair * Q_LEN + j) * 16 + query_head) * 64 + part * 8;
				*reinterpret_cast<float4*>(row_ptr) = make_float4(0.f, 0.f, 0.f, 0.f);
				*(reinterpret_cast<float4*>(row_ptr) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
				if (part == 0)
				{
					params.row_sums[(request_pair * Q_LEN + j) * 16 + query_head] = 0.f;
				}
				const float inverse = copy_sum[i] > 0.f ? __fdividef(v_scale, copy_sum[i]) : 0.f;
				float sums[8] = { lo[i].x, lo[i].y, lo[i].z, lo[i].w, hi[i].x, hi[i].y, hi[i].z, hi[i].w };
				*OutWord<Q_LEN>(params, request, j, pair, query_head, part) = GatedOutput8(sums, inverse, gate_raw[i]);
			}
		}
	}

	// The block's new rows of tile i (stage) from smem.new_keys / new_values; true when the tile holds any (same for every consumer
	// thread).
	template<int Q_LEN, int CONSUMERS, class Layout>
	__device__ __forceinline__ bool PatchRows(Layout& smem, int i, int stage, int start, int seq, int end, int tid)
	{
		const int tile_start = start + i * TILE;
		const int lo = max(tile_start, seq), hi = min(tile_start + TILE, end);
		if (lo < hi)
		{
			for (int k = tid; k < (hi - lo) * 8; k += CONSUMERS)
			{
				const int pos = lo + (k >> 3), chunk = k & 7, tile_row = pos - tile_start;
				const int swizzle = ((chunk ^ (tile_row & 7)) << 4);
				*reinterpret_cast<uint4*>(smem.k_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle) =
					*reinterpret_cast<const uint4*>(smem.new_keys + (pos - seq) * TILE_ROW_BYTES + chunk * 16);
				*reinterpret_cast<uint4*>(smem.v_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle) =
					*reinterpret_cast<const uint4*>(smem.new_values + (pos - seq) * TILE_ROW_BYTES + chunk * 16);
			}
			if (Q_LEN == 8)
			{
				ptx::FenceProxyAsync();
			}
		}
		return lo < hi;
	}

	// the q_len 8 flat loop's rare new-row patch as a call, so ptxas cannot hoist its bounds math into the
	// common path of every tile
	template<int Q_LEN, int CONSUMERS, class Layout>
	__device__ __noinline__ bool PatchNewRows(Layout* smem_ptr, int i, int stage, int start, int seq, int end, int tid)
	{
		return PatchRows<Q_LEN, CONSUMERS>(*smem_ptr, i, stage, start, seq, end, tid);
	}

	__device__ __forceinline__ int BroadcastLane0(int value)
	{
		return __shfl_sync(0xffffffffu, value, 0);
	}

	template<int Q_LEN, bool FLAT, int ROLE, int MODE = 0>
	__device__ __forceinline__ bool Segment(
		const Params& params, Smem<Q_LEN, FLAT>& smem, const int request_arg, const int pair_arg, const bool first_split, const int start_arg, const int end_arg,
		const int seq_arg, const int keys_arg, const int copy_arg, const int chunk_arg, const int real_seq = 0, const bool skip_init = false
	)
	{
		// (returns false only in the speculative builds, when the length missed: nothing global was written yet and
		// the caller re-runs the segment with the real length)
		// per-segment values as lane-0 broadcasts : provably warp-uniform, so ptxas keeps the address math
		// derived from them in uniform registers (they come from shared memory or per-CTA math, uniform but unproven)
		const int request = BroadcastLane0(request_arg), pair = BroadcastLane0(pair_arg), start = BroadcastLane0(start_arg), end = BroadcastLane0(end_arg), seq = BroadcastLane0(seq_arg);
		const int n_keys = BroadcastLane0(keys_arg), copy = BroadcastLane0(copy_arg), chunk = BroadcastLane0(chunk_arg);
		// MODE: the per-request (non-flat) kernel is built once per launch mode, so each build carries only its own
		// epilogue (once-per-launch code runs from a cold instruction cache): 1 plain split-KV, 3 cooperative;
		// flat kernels (MODE 0) decide cooperative at run time
		static_assert(FLAT ? MODE == 0 : (MODE & 1) != 0, "per-request modes: 1 plain, 3 cooperative (+8)");
		const bool cooperative = FLAT ? params.cooperative != 0 : (MODE & 3) == 3;
		// PRE_WAIT_KV (speculative per-request kernels of a build that asks for it): everything that reads only graph inputs (page indices,
		// constants, the first STAGES-1 K/V tiles) is issued before griddepcontrol.wait
		constexpr bool PRE_WAIT_KV = PRE_WAIT_BUILD && !FLAT && (MODE & 8) != 0;
		constexpr int CONSUMERS = Config<Q_LEN, FLAT>::CONSUMERS;
		constexpr int STAGES = Config<Q_LEN, FLAT>::STAGES;
		constexpr int INDEX_SLOTS = 2 * STAGES;
		constexpr bool WARP_SPEC = Config<Q_LEN, FLAT>::WARP_SPEC;
		// (the warp index as a lane-0 broadcast, so ptxas can prove it warp-uniform and keep the addresses
		// derived from it (KV head, descriptors, buffers) in uniform registers)
		const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
		const int quad = lane >> 2, quad_lane = lane & 3;
		const int split = first_split ? 0 : 1;
		const int pairs = params.kv_heads >> 1;
		const int request_pair = request * pairs + pair;
		const int num_tiles = (end - start + TILE - 1) / TILE;

		if constexpr (WARP_SPEC)
		{
			constexpr int PRODUCERS = Config<Q_LEN, FLAT>::PRODUCERS;
			constexpr int PASS_ROWS = PRODUCERS / 8;    // rows per producer pass
			constexpr int TILE_PASSES = TILE / PASS_ROWS; // passes per tile
			if (!skip_init)
			{ // (the first segment's barriers were set up at kernel start)
				if (ROLE == 2 && tid == 0)
				{ // fresh phases for this segment (the previous one ended with every stage consumed)
					for (int stage = 0; stage < STAGES; ++stage)
					{
						ptx::MbarInit(&smem.stage_full[stage], PRODUCERS);
						ptx::MbarInit(&smem.stage_empty[stage], CONSUMERS);
					}

					ptx::FenceMbarrierInit();
				}
				__syncthreads();
			}
			if constexpr (ROLE == 1)
			{
				// producer threads: 16-byte chunk (q & 7) of rows (q >> 3) + PASS_ROWS*k; the cache rows of every tile,
				// zeros past the range; the block's own new keys are patched in by the consumers
				const int thread = tid - CONSUMERS;
				const int row_chunk = thread & 7, first_row = thread >> 3;
				const int* page_row = params.page_table + (Offset32)request * params.max_pages;
				const int cache_end = min(end, seq);
				int pages[TILE_PASSES];
				static_assert(PASS_ROWS % 8 == 0, "the swizzle chunk is the same for all of a thread's rows");
				const bool fast_path = params.offsets_32bit && params.log2_page == 0;
				const uint32_t column = (uint32_t)(pair * 128 + row_chunk * 16);
				const uint32_t first_offset = first_row * TILE_ROW_BYTES + ((row_chunk ^ (first_row & 7)) << 4);
				// page indices by bulk copy (q_len 1 flat only: faster there; the q_len 8 flat kernel loses)
				constexpr bool TMA_PAGES = (Q_LEN == 1);
				// page indices by bulk copy: one 64-entry box per tile, TILES_AHEAD tiles ahead, PAGE_SLOTS slots, producer barrier per tile
				constexpr int PAGE_SLOTS = 4, TILES_AHEAD = 3;
				if constexpr (TMA_PAGES)
				{
					if (thread == 0)
					{
						for (int slot = 0; slot < PAGE_SLOTS; ++slot)
						{
							ptx::MbarInit(&smem.page_barriers[slot], 1);
						}
						ptx::FenceMbarrierInit();
					}
					ptx::NamedBarrierSync<2, PRODUCERS>();
				}
				// the 16-byte aligned window holding the tile's page indices; reads stay inside the table's allocation
				// (CUDA allocations are 256-byte aligned and sized in larger multiples than 16 bytes)
				const long long table_size = (long long)params.batch * params.max_pages;
				const long long table_limit = (table_size + 3) & -4;
				auto fetch_pages = [&](int x)
				{
					if (thread == 0 && x < num_tiles)
					{
						const int slot = x % PAGE_SLOTS;
						const long long first_entry = (long long)request * params.max_pages + ((start + x * TILE) >> params.log2_page);
						const long long window_start = first_entry & -4;
						const long long window_end = min(table_limit, (first_entry + 64 + 3) & -4);
						const int bytes = (int)(window_end - window_start) * 4;
						ptx::MbarArriveExpectTx(&smem.page_barriers[slot], bytes);
						ptx::BulkLoad(
							ptx::SharedAddress(&smem.page_windows[slot][0]), params.page_table + window_start, bytes, ptx::SharedAddress(&smem.page_barriers[slot]));
					}
				};
				if constexpr (TMA_PAGES)
				{
					for (int x = 0; x < TILES_AHEAD; ++x)
					{
						fetch_pages(x);
					}
				}
				auto load_pages_tma = [&](int x, int* dst)
				{
					const int slot = x % PAGE_SLOTS;
					ptx::MbarWait(&smem.page_barriers[slot], (x / PAGE_SLOTS) & 1);
					const int first_page = (start + x * TILE) >> params.log2_page;
					const int page_offset = (int)(((long long)request * params.max_pages + first_page) & 3); // window offset of the first page
#pragma unroll
					for (int k = 0; k < TILE_PASSES; ++k)
					{
						const int pos = start + x * TILE + first_row + PASS_ROWS * k;
						dst[k] = (pos < cache_end) ? smem.page_windows[slot][(pos >> params.log2_page) - first_page + page_offset] : 0;
					}
				};
				auto load_pages = [&](int x, int* dst)
				{
#pragma unroll
					for (int k = 0; k < TILE_PASSES; ++k)
					{
						const int pos = start + x * TILE + first_row + PASS_ROWS * k;
						dst[k] = (x < num_tiles && pos < cache_end) ? __ldg(page_row + (pos >> params.log2_page)) : 0;
					}
				};
				if constexpr (!TMA_PAGES)
				{
					load_pages(0, pages);
				}

				for (int x = 0; x < num_tiles; ++x)
				{
					const int stage = x % STAGES;
					int next_pages[TILE_PASSES];
					if constexpr (TMA_PAGES)
					{
						fetch_pages(x + TILES_AHEAD);
						load_pages_tma(x, pages);
					}
					else
					{
						load_pages(x + 1, next_pages); // in flight while this tile's copies issue
					}
					if (x >= STAGES)
					{
						ptx::MbarWait(&smem.stage_empty[stage], ((x / STAGES) - 1) & 1);
					}
					const uint32_t k_stage = ptx::SharedAddress(smem.k_stages + stage * STAGE_BYTES), v_stage = ptx::SharedAddress(smem.v_stages + stage * STAGE_BYTES);
					// common tiles (every row cached, page size 1, caches below 4 GB): one shift-add per row, no per-row
					// branches (the producer's instructions take issue slots from the consumers on the same SMSPs)
					if (fast_path && start + x * TILE + TILE <= cache_end)
					{
#pragma unroll
						for (int k = 0; k < TILE_PASSES; ++k)
						{
							const uint32_t offset = ((uint32_t)pages[k] << params.log2_row) + column;
							ptx::CpAsync16(k_stage + first_offset + k * (PASS_ROWS * TILE_ROW_BYTES), params.k_cache + offset, 16);
							ptx::CpAsync16(v_stage + first_offset + k * (PASS_ROWS * TILE_ROW_BYTES), params.v_cache + offset, 16);
						}
					}
					else
#pragma unroll
						for (int k = 0; k < TILE_PASSES; ++k)
						{
							const int tile_row = first_row + PASS_ROWS * k;
							const int pos = start + x * TILE + tile_row;
							const uint32_t stage_offset = tile_row * TILE_ROW_BYTES + ((row_chunk ^ (tile_row & 7)) << 4);
							if (pos < cache_end)
							{
								if (params.offsets_32bit)
								{ // caches below 4 GB: 32-bit offsets (uniform branch)
									const uint32_t offset = ((((uint32_t)pages[k] << params.log2_page) + (uint32_t)(pos & (params.page_size - 1))) << params.log2_row)
										+ (uint32_t)(pair * 128 + row_chunk * 16);
									ptx::CpAsync16(k_stage + stage_offset, params.k_cache + offset, 16);
									ptx::CpAsync16(v_stage + stage_offset, params.v_cache + offset, 16);
								}
								else
								{
									const int64_t offset =
										(((int64_t)pages[k] << params.log2_page) + (pos & (params.page_size - 1))) * params.row_bytes + pair * 128 + row_chunk * 16;
									ptx::CpAsync16(k_stage + stage_offset, params.k_cache + offset, 16);
									ptx::CpAsync16(v_stage + stage_offset, params.v_cache + offset, 16);
								}
							}
							else if (pos >= end)
							{
								ptx::CpAsync16ZeroUnfenced(k_stage + stage_offset, params.k_cache);
								ptx::CpAsync16ZeroUnfenced(v_stage + stage_offset, params.v_cache);
							}
						}
					ptx::CpAsyncMbarArrive(ptx::SharedAddress(&smem.stage_full[stage]));

					if constexpr (TMA_PAGES)
					{
						ptx::NamedBarrierSync<2, PRODUCERS>(); // slot x % PAGE_SLOTS is free for tile x + PAGE_SLOTS
					}
					else
					{
#pragma unroll
						for (int k = 0; k < TILE_PASSES; ++k)
						{
							pages[k] = next_pages[k];
						}
					}
				}

				ptx::CpAsyncWait<0>();
				__syncthreads(); // matches the consumers' end-of-segment barrier
				return true;
			}
		}
		if constexpr (ROLE != 1)
		{
			const int index_row = tid >> 1, index_half = tid & 1;
			const int* page_row = params.page_table + (Offset32)request * params.max_pages;
			const int part = tid & 7;

			// copy issue helpers (per-request kernels: the consumers issue their own copies)
			// K/V: thread -> 16-byte chunk (tid & 7) of rows (tid >> 3) + 16*k: a warp copies 4 whole 128-byte rows.
			// New-token rows come from smem.new_keys / new_values; rows past the range are zeroed.
			const int thread_chunk = tid & 7, thread_row = tid >> 3;
			constexpr int PASS_ROWS = CONSUMERS / 8; // rows per pass
			auto issue_kv = [&](int x, bool with_new)
			{
				const int stage = x % STAGES;
				const int* indices = &smem.page_indices[(x % INDEX_SLOTS) * TILE];
				bool stored_new = false; // stage.shared into a K stage: the wgmma (async proxy) needs a proxy fence
				// every row of the tile cached (pos < min(end, seq)), page size 1, caches below 4 GB: one shift-add
				// per row, no per-row branches (the per-request issue runs from a cold instruction cache, mostly once)
				if (with_new && params.offsets_32bit && params.log2_page == 0 && start + x * TILE + TILE <= min(end, seq))
				{ // (in-loop issues only: the prologue's cold copy of the tile-0 issue stays the plain one, which is faster)
					const uint32_t k_stage = ptx::SharedAddress(smem.k_stages + stage * STAGE_BYTES),
								   v_stage = ptx::SharedAddress(smem.v_stages + stage * STAGE_BYTES);
					const uint32_t column = (uint32_t)(pair * 128 + thread_chunk * 16);
#pragma unroll
					for (int k = 0; k < TILE / PASS_ROWS; ++k)
					{
						const int tile_row = thread_row + PASS_ROWS * k;
						const uint32_t stage_offset = tile_row * TILE_ROW_BYTES + ((thread_chunk ^ (tile_row & 7)) << 4);
						const uint32_t offset = ((uint32_t)indices[tile_row] << params.log2_row) + column;
						ptx::CpAsync16(k_stage + stage_offset, params.k_cache + offset, 16);
						ptx::CpAsync16(v_stage + stage_offset, params.v_cache + offset, 16);
					}
					return;
				}
#pragma unroll
				for (int k = 0; k < TILE / PASS_ROWS; ++k)
				{
					const int tile_row = thread_row + PASS_ROWS * k;
					const int pos = start + x * TILE + tile_row;
					const int swizzle = ((thread_chunk ^ (tile_row & 7)) << 4);
					uint8_t* k_dst = smem.k_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle;
					uint8_t* v_dst = smem.v_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle;
					if (pos < end && pos < seq)
					{
						if (params.offsets_32bit)
						{ // caches below 4 GB: 32-bit offsets (uniform branch)
							const uint32_t offset = ((((uint32_t)indices[tile_row] << params.log2_page) + (uint32_t)(pos & (params.page_size - 1))) << params.log2_row)
								+ (uint32_t)(pair * 128 + thread_chunk * 16);
							ptx::CpAsync16(ptx::SharedAddress(k_dst), params.k_cache + offset, 16);
							ptx::CpAsync16(ptx::SharedAddress(v_dst), params.v_cache + offset, 16);
						}
						else
						{
							const int64_t row = ((int64_t)indices[tile_row] << params.log2_page) + (pos & (params.page_size - 1));
							const int64_t offset = row * params.row_bytes + pair * 128 + thread_chunk * 16;
							ptx::CpAsync16(ptx::SharedAddress(k_dst), params.k_cache + offset, 16);
							ptx::CpAsync16(ptx::SharedAddress(v_dst), params.v_cache + offset, 16);
						}
					}
					else if (pos < end)
					{
						if (with_new)
						{
							*reinterpret_cast<uint4*>(k_dst) =
								*reinterpret_cast<const uint4*>(smem.new_keys + (pos - seq) * TILE_ROW_BYTES + thread_chunk * 16);
							*reinterpret_cast<uint4*>(v_dst) =
								*reinterpret_cast<const uint4*>(smem.new_values + (pos - seq) * TILE_ROW_BYTES + thread_chunk * 16);
							stored_new = true;
						}
					}
					else
					{ // past the range: masked out of S; V must be finite (P = 0 times V)
						*reinterpret_cast<uint4*>(k_dst) = make_uint4(0, 0, 0, 0);
						*reinterpret_cast<uint4*>(v_dst) = make_uint4(0, 0, 0, 0);
					}
				}
				if (Q_LEN == 8 && stored_new)
					ptx::FenceProxyAsync();
			};
			auto issue_index = [&](int y)
			{
				if (index_half == 0 && index_row < TILE && y < num_tiles)
				{
					const int pos = start + y * TILE + index_row;
					if (pos < end && pos < seq)
					{
						ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.page_indices[(y % INDEX_SLOTS) * TILE + index_row]), page_row + (pos >> params.log2_page));
					}
				}
			};
			// WARP_SPEC: wait for stage `stage` (tile i) and write the block's own new keys / values into it
			auto acquire_stage = [&](int i, int stage)
			{
				ptx::MbarWait(&smem.stage_full[stage], (i / STAGES) & 1);
				return PatchRows<Q_LEN, CONSUMERS>(smem, i, stage, start, seq, end, tid);
			};

			// 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers
			int late_tid = tid, late_part = part;       // (re-read after the page-index copies are issued)
			constexpr int QUERY_PASSES = Q_LEN * 16 / PASS_ROWS; // L*16 rows, PASS_ROWS rows per pass
			const bool has_new = end > seq;
			constexpr int NEW_KV_PASSES = (Q_LEN * 4 + PASS_ROWS - 1) / PASS_ROWS; // L*4 rows (k, v of 2 heads), PASS_ROWS rows per pass
			constexpr bool QUERY_DIRECT = Q_LEN == 8 && !WARP_SPEC;
			constexpr bool INDICES_FIRST = !WARP_SPEC;
			{
				if constexpr (!WARP_SPEC)
				{
#pragma unroll
					for (int y = 0; y < STAGES - 1; ++y)
					{
						issue_index(y);
					}
				}
				// the q / new k,v rows (after griddepcontrol.wait, which returns at once on a launch that is not PDL) and
				// the per-call constants (graph inputs)
				// PRE_WAIT_KV: the constants ride with the page indices and the q group goes out after the first K/V tiles,
				// so all input-only work precedes the wait
				auto load_qkv = [&]()
				{
					ptx::PdlWait(); // on a PDL launch qkv (q, new k / v, gate) is the preceding kernel's output; nothing above reads or writes it
					// raw q rows: L*16 rows x 128 B = 8 chunks of 16 B per row
					// (straight-line: no loop branches on the once-path)
					UnrolledThreadFor<Q_LEN * 16 * 8, CONSUMERS>(late_tid,
						[&](int k)
						{
							const int head_row = k >> 3, row_chunk = k & 7;
							const int j = head_row >> 4, query_head = head_row & 15;
							ptx::CpAsync16(ptx::SharedAddress(&smem.QueryStaging()[head_row * 64 + row_chunk * 8]),
								params.qkv + (Offset32)(request * Q_LEN + j) * params.qkv_stride + (16 * pair + query_head) * 64 + row_chunk * 8, 16);
						});
					if (has_new)
					{
						UnrolledThreadFor<Q_LEN * 4 * 8, CONSUMERS>(late_tid,
							[&](int k)
							{
								const int kv_row = k >> 3, row_chunk = k & 7;
								const int kind = kv_row / (2 * Q_LEN), token = (kv_row % (2 * Q_LEN)) >> 1, pair_head = kv_row & 1;
								const int column = (kind == 0 ? params.query_heads : params.query_heads + params.kv_heads) * 64 + (2 * pair + pair_head) * 64 + row_chunk * 8;
								ptx::CpAsync16(
									ptx::SharedAddress(&smem.new_kv_staging[kv_row * 64 + row_chunk * 8]), params.qkv + (Offset32)(request * Q_LEN + token) * params.qkv_stride + column, 16);
							});
					}
				};
				auto load_constants = [&]()
				{
					// small per-call constants: staged with the same group instead of cold loads in the middle of the prologue
					if (late_tid < 8)
					{
						ptx::CpAsync16(ptx::SharedAddress(&smem.inv_freq[late_tid * 4]), params.inv_freq + late_tid * 4, 16);
					}
					else if (late_tid == 8)
					{
						ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.kv_scales[0]), params.k_scale);
					}
					else if (late_tid == 9)
					{
						ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.kv_scales[1]), params.v_scale);
					}
					else if (!FLAT && cooperative && late_tid == 10) // the cooperative barrier's flag / epoch, early
					{
						ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.epoch_copy), params.counters + COOP_EPOCH + request_pair);
					}
					else if (late_tid >= 16 && late_tid < 16 + Q_LEN)
					{
						const int token = late_tid - 16;
						ptx::CpAsync8Unfenced(ptx::SharedAddress(&smem.cache_rows[token]), params.cache_loc + request * Q_LEN + token);
					}
				};
				auto prefetch_gate = [&]()
				{
					if (split == 0)
					{ // warm L2 with the gate rows for whichever CTA finishes last
						UnrolledThreadFor<Q_LEN * 16, CONSUMERS>(late_tid,
							[&](int k)
							{
								const __nv_bfloat16* gate_row = params.qkv + (Offset32)(request * Q_LEN + (k >> 4)) * params.qkv_stride + (params.query_heads + 2 * params.kv_heads) * 64
									+ (16 * pair + (k & 15)) * 64;
								ptx::PrefetchL2(gate_row);
							});
					}
				};
				if constexpr (PRE_WAIT_KV)
				{
					load_constants();
				}
				ptx::CpAsyncCommit();
				if (!WARP_SPEC && (MODE & 8))
				{ // (speculative builds only) a late copy of tid: the q / new-row / table math below cannot be hoisted
					// above the page-index
					// copies (or out of the speculative retry loop to the kernel top)
					late_tid = ptx::ThreadIdX();
					late_part = late_tid & 7;
				}

				if constexpr (!PRE_WAIT_KV)
				{
					load_qkv();
					load_constants();
					ptx::CpAsyncCommit();
					prefetch_gate();
				}

				// 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land
				// (per-request kernels): wait for the page-index group only (committed first, 256 B); the q / new
				// k,v / constants group (up to 16 KB) may still be in flight while the K/V copies go out
				ptx::CpAsyncWait<INDICES_FIRST && !PRE_WAIT_KV ? 1 : 0>();
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				if constexpr (!FLAT && (MODE & 8) != 0)
				{
					// this CTA's ranges and page indices came from the speculated length; the real seq_lens value has
					// landed by now (it was loaded alongside the indices). On a miss nothing global has been written:
					// drain the copies and let the caller redo the segment with the real length
					if (real_seq != seq)
					{
						ptx::CpAsyncWait<0>();
						__syncthreads();
						return false;
					}
				}
				if constexpr (!WARP_SPEC)
				{
					constexpr int PRE_ISSUED = STAGES - 1; // one cp.async group per tile, the loop issues pairs
#pragma unroll
					for (int k = 0; k < STAGES - 1; ++k)
					{ // (unrolled: no loop branches; rolled: one copy of the issue code)
						if (k < PRE_ISSUED && k < num_tiles)
						{
							issue_kv(k, false);
						}
						issue_index(k + STAGES - 1);
						if (k < PRE_ISSUED - 1 || k == STAGES - 2)
						{
							ptx::CpAsyncCommit();
						}
					}
				}
				if constexpr (PRE_WAIT_KV)
				{
					load_qkv();
					ptx::CpAsyncCommit();
					prefetch_gate();
				}
			}

			if constexpr (INDICES_FIRST)
			{ // the q group (all but the STAGES-1 K/V groups just committed), visible to every thread
				ptx::CpAsyncWait<PRE_WAIT_KV ? 0 : STAGES - 1>(); // (PRE_WAIT_KV: the q group was committed last)
				ConsumerSync<WARP_SPEC, CONSUMERS>();
			}
			// 3. while they load: RoPE table, queries, the block's new keys / values
			if (params.rope)
			{
				UnrolledThreadFor<Q_LEN * 32, CONSUMERS>(late_tid,
					[&](int k)
					{
						const int j = k >> 5, i = k & 31;
						const float2 cos_sin = attention::RopeCosSin((float)(seq + j), smem.inv_freq[i]);
						smem.rope_cos[k] = cos_sin.x;
						smem.rope_sin[k] = cos_sin.y;
					});
			}
			ConsumerSync<WARP_SPEC, CONSUMERS>();

			const float k_scale = smem.kv_scales[0], v_scale = smem.kv_scales[1];
			const float log2_scale = params.scale_log2 * k_scale;

			if constexpr (QUERY_DIRECT)
			{
				// (q_len 8, QUERY_DIRECT): four threads per query row, 16 dims each (half the passes of the 8-thread
				// layout, two shuffle levels instead of three, one 16-byte e4m3 store); same math per element
				constexpr int DIRECT_ROWS = CONSUMERS / 4; // rows per pass
				constexpr int DIRECT_PASSES = Q_LEN * 16 / DIRECT_ROWS;
				const int dim_block = late_tid & 3;
#pragma unroll
				for (int pass = 0; pass < DIRECT_PASSES; ++pass)
				{
					const int head_row = pass * DIRECT_ROWS + (late_tid >> 2);
					const int j = head_row >> 4, query_head = head_row & 15;
					const uint4 raw_lo = *reinterpret_cast<const uint4*>(&smem.QueryStaging()[head_row * 64 + dim_block * 16]);
					const uint4 raw_hi = *reinterpret_cast<const uint4*>(&smem.QueryStaging()[head_row * 64 + dim_block * 16 + 8]);
					const __nv_bfloat162* bf16_lo = reinterpret_cast<const __nv_bfloat162*>(&raw_lo);
					const __nv_bfloat162* bf16_hi = reinterpret_cast<const __nv_bfloat162*>(&raw_hi);
					float dims[16];
#pragma unroll
					for (int k = 0; k < 4; ++k)
					{
						const float2 floats_lo = __bfloat1622float2(bf16_lo[k]);
						const float2 floats_hi = __bfloat1622float2(bf16_hi[k]);
						dims[2 * k] = floats_lo.x;
						dims[2 * k + 1] = floats_lo.y;
						dims[8 + 2 * k] = floats_hi.x;
						dims[8 + 2 * k + 1] = floats_hi.y;
					}
					float sum_sq = 0.f;
#pragma unroll
					for (int k = 0; k < 16; ++k)
					{
						sum_sq += dims[k] * dims[k];
					}
					sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 1);
					sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 2);
					const float rms = rsqrtf(sum_sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
					for (int k = 0; k < 16; ++k)
					{
						dims[k] *= rms;
					}
					if (params.rope)
					{
						RopeFromCosSin<8>(smem, dims, j, dim_block * 8);
					}
					const int kv_head = query_head >> 3, group_head = query_head & 7;
					const int tile_row = j * 8 + group_head, dim_base = dim_block * 16;
					*reinterpret_cast<uint4*>(smem.query_e4m3 + kv_head * 4096 + tile_row * 64 + (((dim_base >> 4) ^ ((tile_row >> 1) & 3)) << 4)) =
						make_uint4(PackF32ToE4m3x4(dims[0], dims[1], dims[2], dims[3]), PackF32ToE4m3x4(dims[4], dims[5], dims[6], dims[7]),
							PackF32ToE4m3x4(dims[8], dims[9], dims[10], dims[11]), PackF32ToE4m3x4(dims[12], dims[13], dims[14], dims[15]));
				}
			}
			else
#pragma unroll
				for (int pass = 0; pass < QUERY_PASSES; ++pass)
				{
					const int head_row = pass * PASS_ROWS + (late_tid >> 3);
					const int j = head_row >> 4, query_head = head_row & 15;
					const uint4 raw_query = *reinterpret_cast<const uint4*>(&smem.QueryStaging()[head_row * 64 + late_part * 8]);
					float dims[8];
					attention::Bf16x8ToF32(raw_query, dims);
					const float rms = attention::RmsScale8(dims);
#pragma unroll
					for (int k = 0; k < 8; ++k)
					{
						dims[k] *= rms;
					}
					if (params.rope)
					{
						RopeFromCosSin<4>(smem, dims, j, late_part * 4);
					}
					// f16 query pre-scaled to log2 units, staged in the (still free) last pipeline stage
					uint4 query_word;
					uint32_t* query_words = reinterpret_cast<uint32_t*>(&query_word);
					// (q_len 8 on sm_90 rounds the query to e4m3: keep it unit-RMS like SGLang does -- pre-scaling it by the
					// kv scale would push it into e4m3's subnormals -- and scale the scores instead)
					const float query_scale = (Q_LEN == 8) ? 1.f : log2_scale;
					const int kv_head = query_head >> 3, group_head = query_head & 7;
#pragma unroll
					for (int k = 0; k < 4; ++k)
					{
						query_words[k] = ptx::PackF16(dims[2 * k] * query_scale, dims[2 * k + 1] * query_scale);
					}
					if constexpr (Q_LEN == 1)
					{
						const uint32_t swap = query_words[1];
						query_words[1] = query_words[2];
						query_words[2] = swap;
					} // (quad order 0, 2, 1, 3)
					if constexpr (WARP_SPEC)
					{ // in place over the raw row (same thread, same 16 bytes)
						*reinterpret_cast<uint4*>(smem.query_vt + head_row * 128 + late_part * 16) = query_word;
					}
					else
					{
						uint8_t* query_stage = (kv_head ? smem.v_stages : smem.k_stages) + (STAGES - 1) * STAGE_BYTES;
						*reinterpret_cast<uint4*>(query_stage + (j * 8 + group_head) * 128 + late_part * 16) = query_word;
					}
				}
			if constexpr (QUERY_DIRECT)
			{
				ptx::FenceProxyAsync(); // the e4m3 q tile (stage.shared) is read by the wgmma after the loop's first barrier
			}

			if (has_new)
			{
#pragma unroll
				for (int pass = 0; pass < NEW_KV_PASSES; ++pass)
				{
					const int kv_row = pass * PASS_ROWS + (late_tid >> 3);
					const bool live = kv_row < Q_LEN * 4;
					const int kind = kv_row / (2 * Q_LEN);
					const int token = (kv_row % (2 * Q_LEN)) >> 1, pair_head = kv_row & 1;
					float dims[8];
					const uint4 raw_kv = live ? *reinterpret_cast<const uint4*>(&smem.new_kv_staging[kv_row * 64 + late_part * 8]) : make_uint4(0, 0, 0, 0);
					attention::Bf16x8ToF32(raw_kv, dims);
					float sum_sq = 0.f;
#pragma unroll
					for (int k = 0; k < 8; ++k)
					{
						sum_sq += dims[k] * dims[k];
					}
					sum_sq = ptx::OctSum(sum_sq); // every lane of the warp (rows of both kinds share warps)
					float inv_scale;
					if (kind == 0)
					{
						const float rms = rsqrtf(sum_sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
						for (int k = 0; k < 8; ++k)
						{
							dims[k] *= rms;
						}
						if (params.rope && live)
						{
							RopeFromCosSin<4>(smem, dims, token, late_part * 4);
						}
						// (MUFU.RCP: no IEEE slow-path call and its branches on the once-path; exact for the power-of-two scales)
						inv_scale = __fdividef(1.f, k_scale);
					}
					else
					{
						inv_scale = __fdividef(1.f, v_scale);
					}
					if (live)
					{
						uint32_t word0 = 0, word1 = 0;
#pragma unroll
						for (int k = 0; k < 4; ++k)
						{
							word0 |= (uint32_t)ToE4m3(dims[k] * inv_scale) << (8 * k);
							word1 |= (uint32_t)ToE4m3(dims[4 + k] * inv_scale) << (8 * k);
						}
						uint8_t* dst = (kind == 0 ? smem.new_keys : smem.new_values) + token * TILE_ROW_BYTES + pair_head * 64 + late_part * 8;
						*reinterpret_cast<uint2*>(dst) = make_uint2(word0, word1);
						const int pos = seq + token;
						if (pos >= start && pos < end)
						{
							const int64_t row = smem.cache_rows[token];
							uint8_t* cache_ptr = const_cast<uint8_t*>(
								CacheRow(kind == 0 ? params.k_cache : params.v_cache, params, row, (2 * pair + pair_head) * 64 + late_part * 8));
							*reinterpret_cast<uint2*>(cache_ptr) = make_uint2(word0, word1);
						}
					}
				}
			}
			ConsumerSync<WARP_SPEC, CONSUMERS>();
			if (!WARP_SPEC && has_new)
			{
				// new-token rows of the tiles already issued (their cached rows are in flight with cp.async)
				for (int x = 0; x < (STAGES - 1) && x < num_tiles; ++x)
				{
					const int stage = x % STAGES;
#pragma unroll
					for (int k = 0; k < TILE / PASS_ROWS; ++k)
					{
						const int tile_row = thread_row + PASS_ROWS * k;
						const int pos = start + x * TILE + tile_row;
						if (pos >= seq && pos < end)
						{
							const int swizzle = ((thread_chunk ^ (tile_row & 7)) << 4);
							*reinterpret_cast<uint4*>(smem.k_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle) =
								*reinterpret_cast<const uint4*>(smem.new_keys + (pos - seq) * TILE_ROW_BYTES + thread_chunk * 16);
							*reinterpret_cast<uint4*>(smem.v_stages + stage * STAGE_BYTES + tile_row * TILE_ROW_BYTES + swizzle) =
								*reinterpret_cast<const uint4*>(smem.new_values + (pos - seq) * TILE_ROW_BYTES + thread_chunk * 16);
						}
					}
				}
				if (Q_LEN == 8)
				{
					ptx::FenceProxyAsync(); // new keys written with stage.shared, read by the QK wgmma
				}
			}

			// consumer state
			constexpr int ROWS_PER_THREAD = (Q_LEN == 1) ? 1 : 2; // rows per thread
			// (lane-0 broadcasts, so ptxas keeps them in uniform registers instead of re-deriving them every tile)
			const int kv_head = __shfl_sync(0xffffffffu, (Q_LEN == 1) ? (warp & 1) : ((warp & 7) >> 2), 0); // L==8: warpgroup = KV head
			const int subtile = __shfl_sync(
				0xffffffffu, (Q_LEN == 1) ? (warp >> 1) : (warp & 3), 0); // L==1: key half; L==8: m-tile (tokens 2*subtile, 2*subtile+1)
			const int warpgroup = kv_head;                                       // named barrier of this warpgroup
			float acc[8][4];
#pragma unroll
			for (int t = 0; t < 8; ++t)
#pragma unroll
				for (int k = 0; k < 4; ++k)
				{
					acc[t][k] = 0.f;
				}
			float row_maxes[ROWS_PER_THREAD], row_sums[ROWS_PER_THREAD];
#pragma unroll
			for (int row = 0; row < ROWS_PER_THREAD; ++row)
			{
				row_maxes[row] = -INFINITY;
				row_sums[row] = 0.f;
			}
			// tiles with no window / causal / range edge skip the per-element mask
			const int interior_lo = (Q_LEN == 1 || !params.window) ? start : max(start, seq + (Q_LEN - 1) - params.window + 1);
			const int interior_hi = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);

			if constexpr (Q_LEN == 1)
			{
				// Q A-fragments (f16, pre-scaled to log2 units) for 4 k-steps of 16 dims: thread holds dims
				// 16*quad_lane + 4*k_step + {0,1} (a0) and + {2,3} (a2); the K B-fragments use the same dims.
				uint32_t q_frags[4][2];
				{
					const uint8_t* query_stage = WARP_SPEC ? smem.query_vt + kv_head * 8 * 128 : (kv_head ? smem.v_stages : smem.k_stages) + (STAGES - 1) * STAGE_BYTES;
					const uint4 chunk_lo = *reinterpret_cast<const uint4*>(query_stage + quad * 128 + 32 * quad_lane);
					const uint4 chunk_hi = *reinterpret_cast<const uint4*>(query_stage + quad * 128 + 32 * quad_lane + 16);
					// (chunk words stored (0, 2, 1, 3): chunk_lo = {ks0 a0, ks1 a0, ks0 a2, ks1 a2}, chunk_hi the same for k_step 2, 3)
					q_frags[0][0] = chunk_lo.x;
					q_frags[0][1] = chunk_lo.y;
					q_frags[1][0] = chunk_lo.z;
					q_frags[1][1] = chunk_lo.w;
					q_frags[2][0] = chunk_hi.x;
					q_frags[2][1] = chunk_hi.y;
					q_frags[3][0] = chunk_hi.z;
					q_frags[3][1] = chunk_hi.w;
				}

#ifdef SPLIT_KV_ATTENTION_FLAT_EARLY_O_PROJECTION
				if constexpr (FLAT)
				{
					ptx::PdlLaunchDependents(); // the o projection's weight prologue during the tiles
				}
#endif
				for (int i = 0; i < num_tiles; ++i)
				{
					if constexpr (WARP_SPEC)
					{
						if (acquire_stage(i, i % STAGES))
						{
							ConsumerSync<WARP_SPEC, CONSUMERS>();
						}
					}
					else
					{
						ptx::CpAsyncWait<STAGES - 2>();
						__syncthreads();
						if (i + STAGES - 1 < num_tiles)
						{
							issue_kv(i + STAGES - 1, true);
						}
						issue_index(i + 2 * STAGES - 2);
						ptx::CpAsyncCommit();
					}

					const uint8_t* k_tile = smem.k_stages + (i % STAGES) * STAGE_BYTES;
					const uint8_t* v_tile = smem.v_stages + (i % STAGES) * STAGE_BYTES;
					const int tile_start = start + i * TILE;
					const bool interior = (tile_start >= interior_lo) && (tile_start + TILE - 1 <= interior_hi);
					// warp: kv head kv_head, keys [32*subtile, 32*subtile+32) of the tile
					float s[4][4];
					uint32_t key_words[4][4];
#pragma unroll
					for (int n_tile = 0; n_tile < 4; ++n_tile)
					{
						const int key = 32 * subtile + 8 * n_tile + quad;
						const uint4 key_chunk = *reinterpret_cast<const uint4*>(k_tile + key * TILE_ROW_BYTES + (((kv_head * 4 + quad_lane) ^ (key & 7)) << 4));
						key_words[n_tile][0] = key_chunk.x;
						key_words[n_tile][1] = key_chunk.y;
						key_words[n_tile][2] = key_chunk.z;
						key_words[n_tile][3] = key_chunk.w;
					}
#pragma unroll
					for (int n_tile = 0; n_tile < 4; ++n_tile)
					{ // (unpadded quads; even k-steps -> rows g of se, odd -> rows g+8 of so)
						float scores_even[4] = { 0.f, 0.f, 0.f, 0.f }, scores_odd[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
						for (int j = 0; j < 2; ++j)
						{
							ptx::MmaF16(scores_even, q_frags[2 * j][0], q_frags[2 * j][1], q_frags[2 * j + 1][0], q_frags[2 * j + 1][1],
								ptx::E4m3x2LowToF16(key_words[n_tile][2 * j]), ptx::E4m3x2HighToF16(key_words[n_tile][2 * j]));
							ptx::MmaF16(scores_odd, q_frags[2 * j][0], q_frags[2 * j][1], q_frags[2 * j + 1][0], q_frags[2 * j + 1][1],
								ptx::E4m3x2LowToF16(key_words[n_tile][2 * j + 1]), ptx::E4m3x2HighToF16(key_words[n_tile][2 * j + 1]));
						}
						s[n_tile][0] = scores_even[0] + scores_odd[2];
						s[n_tile][1] = scores_even[1] + scores_odd[3];
						s[n_tile][2] = 0.f;
						s[n_tile][3] = 0.f;
					}
					if (!interior)
					{
#pragma unroll
						for (int n_tile = 0; n_tile < 4; ++n_tile)
#pragma unroll
							for (int k = 0; k < 2; ++k)
							{
								const int pos = tile_start + 32 * subtile + 8 * n_tile + 2 * quad_lane + k;
								if (pos >= end)
								{
									s[n_tile][k] = -INFINITY;
								}
							}
					}
					float tile_max = -INFINITY;
#pragma unroll
					for (int n_tile = 0; n_tile < 4; ++n_tile)
					{
						tile_max = fmaxf(tile_max, fmaxf(s[n_tile][0], s[n_tile][1]));
					}
					tile_max = ptx::QuadMax(tile_max);
					const float new_max = fmaxf(row_maxes[0], tile_max);
					if (new_max != -INFINITY)
					{
						const float alpha = ptx::Ex2(row_maxes[0] - new_max);
						row_maxes[0] = new_max;
						float tile_sum = 0.f;
#pragma unroll
						for (int n_tile = 0; n_tile < 4; ++n_tile)
#pragma unroll
							for (int k = 0; k < 2; ++k)
							{
								const float p_value = ptx::Ex2(s[n_tile][k] - new_max);
								s[n_tile][k] = p_value;
								tile_sum += p_value;
							}
						row_sums[0] = row_sums[0] * alpha + tile_sum;
#pragma unroll
						for (int t = 0; t < 8; ++t)
						{
							acc[t][0] *= alpha;
							acc[t][1] *= alpha;
						}
#pragma unroll
						for (int k_step = 0; k_step < 2; ++k_step)
						{
							uint32_t b0[8], b1[8];
							LoadVFragments(v_tile, 32 * subtile + 16 * k_step, kv_head, quad, quad_lane, b0, b1);
							const uint32_t a0 = ptx::PackF16(s[2 * k_step][0], s[2 * k_step][1]);
							const uint32_t a2 = ptx::PackF16(s[2 * k_step + 1][0], s[2 * k_step + 1][1]);
#pragma unroll
							for (int t = 0; t < 8; ++t)
							{
								ptx::MmaF16(acc[t], a0, 0u, a2, 0u, b0[t], b1[t]);
							}
						}
					}
					if constexpr (WARP_SPEC)
					{ // this warp is done with the stage
						__syncwarp();
						ptx::MbarArrive(&smem.stage_empty[i % STAGES]);
					}
				}
				ptx::PdlLaunchDependents();
			}
			else
			{
				// L == 8 on sm_90: QK^T with FP8 wgmma straight from the FP8 K tile in shared memory (warpgroup =
				// KV head, 64 rows = 8 tokens x 8 heads, K-major 128B-swizzled B operand), PV on FP8 wgmma from V^T.
				// Softmax with a lazily updated per-row offset; row sums from the ones rows.
				uint32_t q_frags[2][4]; // e4m3 A fragments, k-steps of 32 dims
				if constexpr (!QUERY_DIRECT)
				{
					const int row0 = 16 * subtile + quad, row1 = row0 + 8;
					// (the flat kernel: f16 q staged in place in smem.query_vt, row j*16 + kv_head*8 + g)
					const uint8_t* query0 = smem.query_vt + ((row0 >> 3) * 16 + kv_head * 8 + (row0 & 7)) * 128;
					const uint8_t* query1 = smem.query_vt + ((row1 >> 3) * 16 + kv_head * 8 + (row1 & 7)) * 128;
#pragma unroll
					for (int k_step = 0; k_step < 2; ++k_step)
					{
#pragma unroll
						for (int dim_half = 0; dim_half < 2; ++dim_half)
						{ // dims 32*k_step + 16*dim_half + 4*quad_lane .. +3
							const int dim_offset = (32 * k_step + 16 * dim_half + 4 * quad_lane) * 2;
							const uint2 lo = *reinterpret_cast<const uint2*>(query0 + dim_offset);
							const uint2 hi = *reinterpret_cast<const uint2*>(query1 + dim_offset);
							q_frags[k_step][2 * dim_half] = PackF16ToE4m3x4(lo.x, lo.y);
							q_frags[k_step][2 * dim_half + 1] = PackF16ToE4m3x4(hi.x, hi.y);
						}
					}
					// the A tile for the SS QK^T wgmma
#pragma unroll
					for (int k_step = 0; k_step < 2; ++k_step)
#pragma unroll
						for (int dim_half = 0; dim_half < 2; ++dim_half)
						{
							const int dim_base = 32 * k_step + 16 * dim_half + 4 * quad_lane;
							*reinterpret_cast<uint32_t*>(
								smem.query_e4m3 + kv_head * 4096 + row0 * 64 + (((dim_base >> 4) ^ ((row0 >> 1) & 3)) << 4) + (dim_base & 15)) = q_frags[k_step][2 * dim_half];
							*reinterpret_cast<uint32_t*>(smem.query_e4m3 + kv_head * 4096 + row1 * 64 + (((dim_base >> 4) ^ ((row1 >> 1) & 3)) << 4)
								+ (dim_base & 15)) = q_frags[k_step][2 * dim_half + 1];
						}
					ptx::FenceProxyAsync(); // read by the wgmma after the loop's first barrier
				}
				float offsets[2] = { 0.f, 0.f }; // per-row offsets (log2 units), rows g and g+8
				const float scale = log2_scale;      // raw score -> log2 units
				float sum_acc[4] = { 0.f, 0.f, 0.f, 0.f };
				bool first_tile = true;
				// the zero init stays before the loop: ptxas otherwise sinks these moves into the first QK^T
				float* acc_init = &acc[0][0]; // wgmma's pipeline stage (warning C7515: every wgmma of the kernel serialized)
				PinAccumulators(acc_init, sum_acc);

				// transpose roles (warpgroup = head): warp key_block takes keys 16 key_block .. 16 key_block + 15, lane = (q, w) of the ldmatrix fragments
				const int key_block = warp & 3, frag_row = lane >> 2; // (warp: uniform)
				const uint32_t select0 = (frag_row >= 4) ? 0x7531u : 0x6420u, select1 = (frag_row >= 4) ? 0x6420u : 0x7531u;
#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
				const int frag_lane = lane & 3;
				const int half_swap = (frag_row >= 4) ? 1 : 0; // rows d + half_swap then d + 1 - half_swap (bank spread)
				// hoisted addressing of the flat kernel's per-thread V^T stores (registers are tight there): V^T row
				// n = 16*d + 2*frag_row + r has swizzle chunk key_block ^ (frag_row & 3) for every d, so the 8 stores per tile are one
				// per-thread base plus immediates
				const uint32_t vt_offset0 = 128 * frag_row + ((key_block ^ (frag_row & 3)) << 4) + 4 * frag_lane + 64 * half_swap;
				const uint32_t vt_offset1 = 128 * frag_row + ((key_block ^ (frag_row & 3)) << 4) + 4 * frag_lane + 64 * (1 - half_swap);
#endif
				// the two ldmatrix rows are key = 16*key_block + 8*(mat & 1) + (lane & 7) with chunk (4*kv_head + 2u + (mat >> 1))
				// ^ (lane & 7)
				const int frag_key = 16 * key_block + 8 * ((lane >> 3) & 1) + (lane & 7);
				const uint32_t v_load_offset = frag_key * TILE_ROW_BYTES + (((4 * kv_head + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
				// the V^T stores as two stmatrix.x4 per thread (instead of eight 4-byte stores). For ldmatrix group u,
				// matrix m = 2*g2 + ab holds, in row j, the 16 key bytes of V^T row 16(2u+g2) + 2j + (ab ^ (j >= 4)) (the same
				// rows and the same half swap for bank spread as the per-thread stores: thread (q, w) supplies row j = w)
				const int store_row = lane & 7, store_matrix = lane >> 3;
				const uint32_t store_offset = 1024 * (store_matrix >> 1) + 128 * store_row + 64 * ((store_matrix & 1) ^ (store_row >> 2)) + ((key_block ^ (store_row & 3)) << 4);
				// (stmatrix in the per-request kernels, faster there; the flat kernel keeps the per-thread stores, where
				// stmatrix is slower)
				// P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait, so the compiler cannot
				// hand their registers to anything the next tile writes before that
				uint32_t p_frags[2][4] = {
					{ 0u, 0u, 0u, 0u },
					{ 0u, 0u, 0u, 0u }
				};
				// per-tile addressing as loop-carried values instead of re-derived from i every tile: stage and
				// stage_full-barrier phase counters, wgmma descriptors as base + stage offset (the 14-bit address field takes it without
				// a carry: shared memory < 256 KB), the V^T buffer and its descriptor toggled, new-row tiles found once
				int stage_index = 0;
				uint32_t phase = 0u;
				// descriptor low words broadcast from lane 0: a shuffle result is uniform and is not rematerialized, so the
				// bases stay in uniform registers (the high words are constants); +stage*512 / +2 never carry out of the low word
				const uint32_t query_desc_lo =
					__shfl_sync(0xffffffffu, (uint32_t)((ptx::SharedAddress(smem.query_e4m3) + kv_head * 4096) >> 4) | 0x10000u, 0);
				const uint32_t k_desc_base = __shfl_sync(0xffffffffu, (uint32_t)((ptx::SharedAddress(smem.k_stages) + kv_head * 64) >> 4) | 0x10000u, 0);
				const uint64_t query_desc = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | query_desc_lo;
				const uint32_t v_stage_base = ptx::SharedAddress(smem.v_stages);
				uint8_t* vt_current = smem.query_vt + kv_head * 4608;
				const uintptr_t vt_toggle = uintptr_t(smem.query_vt + kv_head * 4608) ^ uintptr_t(smem.query_vt + (2 + kv_head) * 4608);
				uint64_t vt_desc = Swizzle64Descriptor(ptx::SharedAddress(smem.query_vt + kv_head * 4608));
				const uint64_t vt_desc_toggle = vt_desc ^ Swizzle64Descriptor(ptx::SharedAddress(smem.query_vt + (2 + kv_head) * 4608));
				const int first_new = seq > start ? (seq - start) / TILE : 0; // first tile that can hold the block's new rows
				// this head's V tile (stage) -> V^T (FP8, 72 x 64, keys in P-register order: k = 4q + 2h + b for
				// key = 8h + 2q + b within each 16-key block), two ldmatrix.trans (b16 pairs) + byte permutes per thread
				auto transpose_v = [&](int stage, uint8_t* vt_buffer)
				{
					const uint32_t v_stage = v_stage_base + stage * STAGE_BYTES;
#pragma unroll
					for (int frag_group = 0; frag_group < 2; ++frag_group)
					{
						uint32_t frags[4];
						ptx::LdMatrixX4Trans(frags, v_stage + (frag_group ? (v_load_offset ^ 32u) : v_load_offset)); // (group 1 sits 32 B from group 0)
						// r[0], r[1]: dims group 2u (h = 0 / 1), r[2], r[3]: dims group 2u+1
						ptx::StMatrixX4(ptx::SharedAddress(vt_buffer) + store_offset + 2048 * frag_group, ptx::Permute(frags[0], frags[1], select0),
							ptx::Permute(frags[0], frags[1], select1), ptx::Permute(frags[2], frags[3], select0), ptx::Permute(frags[2], frags[3], select1));
					}
				};

				// (WARP_SPEC): the common tiles -- no mask, no new rows (every key before the block's first new
				// position seq) -- are i in [common_first, common_first + common_span], found once; the per-tile test is then one compare, and tile_start, the
				// exact mask test and the new-row patch run only on the rare tiles
				uint32_t common_first = 0x7fffffffu, common_span = 0u;
				if constexpr (WARP_SPEC)
				{
					const int last_cached = min(end - 1, seq - 1);
					const int first_common = (interior_lo - start + TILE - 1) / TILE;
					const int last_start = last_cached - (TILE - 1) - start;
					const int last_common = last_start >= 0 ? last_start / TILE : -1;
					common_first = __shfl_sync(0xffffffffu, last_common >= first_common ? (uint32_t)first_common : 0x7fffffffu, 0);
					common_span = __shfl_sync(0xffffffffu, last_common >= first_common ? (uint32_t)(last_common - first_common) : 0u, 0);
				}
#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
				const __half2 code_slope = __float2half2_rn(8.f * scale); // code slope (f16)
#endif
				constexpr int TILE_UNROLL = WARP_SPEC ? 2 : 1; // (pragma arguments are not macro-expanded;
				// plain split-KV with many tiles per CTA gains from the unroll, 1-tile cooperative grids lose)
#pragma unroll(TILE_UNROLL)
				for (int i = 0; i < num_tiles; ++i)
				{
					if constexpr (WARP_SPEC)
					{
						// tile i landed (+ new rows); previous tile's PV of this warpgroup done (its V^T half is free). The two
						// warpgroups (one per KV head) only meet when both must: tile 0 (q staging) and tiles with new rows.
						bool patched;

						ptx::MbarWait(&smem.stage_full[stage_index], phase);
						patched =
							((uint32_t)i - common_first > common_span) && (i >= first_new) && PatchNewRows<Q_LEN, CONSUMERS>(&smem, i, stage_index, start, seq, end, tid);

						if (patched || i == 0)
						{
							ConsumerSync<WARP_SPEC, CONSUMERS>();
						}
						// (FP8 PV: V^T is double-buffered and each warp's wgmma wait already covers the PV that read this tile's
						// buffer, so the tile needs no warpgroup barrier before its transpose)
					}
					else
					{
						ptx::CpAsyncWait<STAGES - 2>();
						__syncthreads(); // tile i landed; previous tile's PV done (V^T free)
					}

					const int stage = stage_index;

#ifdef SPLIT_KV_ATTENTION_CODE_SPACE_P
					if constexpr (WARP_SPEC)
					// SPLIT_KV_ATTENTION_CODE_SPACE_P, WARP_SPEC: QK^T with f16 accumulators, P straight as e4m3 codes (CodeTile), no MUFU
					{
						uint32_t scores[16]; // f16 scores: scores[2 n_tile] = row g, keys 8 n_tile + 2 quad_lane + {0, 1}; scores[2 n_tile + 1] = row g + 8
						IssueQkF16(scores, query_desc, query_desc_lo, k_desc_base + (uint32_t)(stage * (STAGE_BYTES >> 4)));
						// the previous tile's PV is done (it ran across the loop edge): P registers free for the transpose
						ptx::WgmmaWait<1>();
						PinFragments(p_frags);
						{
							float* acc_ptr = &acc[0][0];
							PinAccumulators(acc_ptr, sum_acc);
						}
						uint8_t* vt_buffer = vt_current;
						if (i == 0)
						{
							WriteOnesRows(smem, tid, kv_head);
						}
						{
							const uint32_t v_stage = v_stage_base + stage * STAGE_BYTES;
#pragma unroll
							for (int frag_group = 0; frag_group < 2; ++frag_group)
							{
								uint32_t frags[4];
								ptx::LdMatrixX4Trans(frags, v_stage + (frag_group ? (v_load_offset ^ 32u) : v_load_offset));
#pragma unroll
								for (int dims_group = 0; dims_group < 2; ++dims_group)
								{
									const uint32_t frag_a = frags[2 * dims_group], frag_b = frags[2 * dims_group + 1];
									const uint32_t word0 = ptx::Permute(frag_a, frag_b, select0), word1 = ptx::Permute(frag_a, frag_b, select1);
									*reinterpret_cast<uint32_t*>(vt_buffer + vt_offset0 + 1024 * (2 * frag_group + dims_group)) = word0;
									*reinterpret_cast<uint32_t*>(vt_buffer + vt_offset1 + 1024 * (2 * frag_group + dims_group)) = word1;
								}
							}
						}
						ptx::WgmmaWait<0>();
						ptx::PinU32x16Unfenced(scores);
						PinFragments(p_frags);
						ptx::MbarArrive(&smem.stage_empty[stage]); // K (wgmma) and V (transpose) of the stage are consumed

						const bool common_tile = ((uint32_t)i - common_first <= common_span);
						const int tile_start = start + i * TILE;
						const bool interior = common_tile || ((tile_start >= interior_lo) && (tile_start + TILE - 1 <= interior_hi));
						if (!interior)
						{ // rare: window / causal / range edges -> -inf (f16 0xfc00) in the masked halves
							MaskScoresF16(scores, params.window, seq + 2 * subtile, start, end, tile_start, quad_lane);
						}
						CodeTile(scores, scale, code_slope, first_tile, offsets, acc, sum_acc, p_frags);
						float* acc_ptr = &acc[0][0];
						PinAccumulators(acc_ptr, sum_acc);
						PinFragments(p_frags);
						ptx::FenceProxyAsync(); // every warp's V^T for this tile written (and visible to the async proxy)
						WarpgroupSync(warpgroup);
						ptx::WgmmaFence();
						ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[0], vt_desc);
						ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[1], vt_desc + 2);
						ptx::WgmmaCommit();
					}
					else if constexpr (!FLAT)
					// SPLIT_KV_ATTENTION_CODE_SPACE_P, per-request kernels: the flat block's math, with the consumers' own copy
					// issue between QK and V^T
					{
						const int stage = stage_index;
						uint32_t scores[16]; // f16 scores: scores[2 n_tile] = row g, keys 8 n_tile + 2 quad_lane + {0, 1}; scores[2 n_tile + 1] = row g + 8
						IssueQkF16(scores, query_desc, query_desc_lo, k_desc_base + (uint32_t)(stage * (STAGE_BYTES >> 4)));
						if (i + STAGES - 1 < num_tiles)
						{
							issue_kv(i + STAGES - 1, true); // the copies for tile i + STAGES - 1
						}
						issue_index(i + 2 * STAGES - 2);
						ptx::CpAsyncCommit();
						uint8_t* vt_buffer = vt_current;
						if (i == 0)
						{
							WriteOnesRows(smem, tid, kv_head);
						}
						transpose_v(stage, vt_buffer);
						ptx::WgmmaWait<0>();
						ptx::PinU32x16Unfenced(scores);
						PinFragments(p_frags);
						{
							float* acc_ptr = &acc[0][0];
							PinAccumulators(acc_ptr, sum_acc);
						}

						const int tile_start = start + i * TILE;
						const bool interior = (tile_start >= interior_lo) && (tile_start + TILE - 1 <= interior_hi);
						if (!interior)
						{ // rare: window / causal / range edges -> -inf (f16 0xfc00) in the masked halves
							MaskScoresF16(scores, params.window, seq + 2 * subtile, start, end, tile_start, quad_lane);
						}
						CodeTile(scores, scale, code_slope, first_tile, offsets, acc, sum_acc, p_frags);
						float* acc_ptr = &acc[0][0];
						PinAccumulators(acc_ptr, sum_acc);
						PinFragments(p_frags);
						ptx::FenceProxyAsync(); // every warp's V^T for this tile written (and visible to the async proxy)
						WarpgroupSync(warpgroup);
						ptx::WgmmaFence();
						ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[0], vt_desc);
						ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[1], vt_desc + 2);
						ptx::WgmmaCommit();
					}
					else
#endif
					{
						float s[32];
						ptx::WgmmaFence();

						const uint32_t k_desc_lo = k_desc_base + (uint32_t)(stage * (STAGE_BYTES >> 4));
						const uint64_t k_desc = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | k_desc_lo;
						const uint64_t k_desc2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (k_desc_lo + 2u);
						const uint64_t query_desc2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (query_desc_lo + 2u);

						ptx::WgmmaE4m3SsScaled<64>(s, query_desc, k_desc, 0);
						ptx::WgmmaE4m3SsScaled<64>(s, query_desc2, k_desc2, 1);

						ptx::WgmmaCommit();
						if (i + STAGES - 1 < num_tiles)
						{
							issue_kv(i + STAGES - 1, true); // the copies for tile i + STAGES - 1
						}
						issue_index(i + 2 * STAGES - 2);
						ptx::CpAsyncCommit();
						// this head's V^T for this tile (PV reads it asynchronously: a double buffer, this tile and the next)
						uint8_t* vt_buffer = vt_current;

						if (i == 0)
						{
							WriteOnesRows(smem, tid, kv_head);
						}

						transpose_v(stage, vt_buffer);
						// (V^T fence + warpgroup barrier just before the first PV wgmma)
						// V^T ready
						ptx::WgmmaWait<0>();
#pragma unroll
						for (int k = 0; k < 32; ++k)
						{
							ptx::PinF32(s[k]);
						}

						PinFragments(p_frags);

						const int tile_start = start + i * TILE;
						const bool interior = (tile_start >= interior_lo) && (tile_start + TILE - 1 <= interior_hi);
						if (!interior)
						{
#pragma unroll
							for (int token_offset = 0; token_offset < 2; ++token_offset)
							{
								const int token_pos = seq + 2 * subtile + token_offset;
								const int visible_lo = params.window ? max(start, token_pos - params.window + 1) : start;
								const int visible_hi = min(end - 1, token_pos);
#pragma unroll
								for (int n_tile = 0; n_tile < 8; ++n_tile)
#pragma unroll
									for (int k = 0; k < 2; ++k)
									{
										const int pos = tile_start + 8 * n_tile + 2 * quad_lane + k;
										if (pos < visible_lo || pos > visible_hi)
										{
											s[4 * n_tile + 2 * token_offset + k] = -INFINITY;
										}
									}
							}
						}
						// (only the per-request kernels run this float-P path: no build has the float-P flat q_len 8 kernel)
						static_assert(!WARP_SPEC && !FLAT, "the q_len 8 float path is per-request only");
						float max_lo = -INFINITY, max_hi = -INFINITY;
#pragma unroll
						for (int n_tile = 0; n_tile < 8; ++n_tile)
						{
							max_lo = fmaxf(max_lo, fmaxf(s[4 * n_tile], s[4 * n_tile + 1]));
							max_hi = fmaxf(max_hi, fmaxf(s[4 * n_tile + 2], s[4 * n_tile + 3]));
						}
						// the threshold check needs no row reduction: any element past the offset + 8 shows in its own thread's
						// partial max; only the (rare) offset move and the first tile reduce over the row's quad
						max_lo *= scale; // scores -> log2 units (scale > 0)
						max_hi *= scale;
						float offset_lo, offset_hi;
						if (first_tile)
						{
							max_lo = ptx::QuadMax(max_lo);
							max_hi = ptx::QuadMax(max_hi);

							offset_lo = (max_lo == -INFINITY) ? 0.f : max_lo;
							offset_hi = (max_hi == -INFINITY) ? 0.f : max_hi;
							offsets[0] = offset_lo;
							offsets[1] = offset_hi;

							first_tile = false;
						}
						else
						{
							offset_lo = offsets[0];
							offset_hi = offsets[1];
							if (__any_sync(0xffffffffu, (max_lo > offsets[0] + 8.f || max_hi > offsets[1] + 8.f)))
							{
								// rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
								max_lo = ptx::QuadMax(max_lo);
								max_hi = ptx::QuadMax(max_hi); // (warp-uniform branch: full-mask shuffles)

								const float new_lo = fmaxf(max_lo, offsets[0]), new_hi = fmaxf(max_hi, offsets[1]);
								const float scale_lo = ptx::Ex2(offsets[0] - new_lo), scale_hi = ptx::Ex2(offsets[1] - new_hi);
								// (the previous tile's PV wgmma completed at this tile's wgmma wait)
#pragma unroll
								for (int t = 0; t < 8; ++t)
								{
									acc[t][0] *= scale_lo;
									acc[t][1] *= scale_lo;
									acc[t][2] *= scale_hi;
									acc[t][3] *= scale_hi;
								}
								sum_acc[0] *= scale_lo;
								sum_acc[1] *= scale_lo;
								sum_acc[2] *= scale_hi;
								sum_acc[3] *= scale_hi; // (FP8 PV: the row sums live here too)
								offsets[0] = new_lo;
								offsets[1] = new_hi;
								offset_lo = new_lo;
								offset_hi = new_hi;
							}
						}
						// P (e4m3, registers, k-steps of 32 permuted keys) x V^T (e4m3, K-major, 72 columns: 64 dims + 8 copies of
						// the row sum) as an asynchronous wgmma; the next tile's wgmma wait covers it before P, o or V^T are reused
#pragma unroll
						for (int k_step = 0; k_step < 2; ++k_step)
						{
							const float* k_scores = s + 16 * k_step;
							p_frags[k_step][0] = PackF32ToE4m3x4(ptx::Ex2(fmaf(k_scores[0], scale, -offset_lo)), ptx::Ex2(fmaf(k_scores[1], scale, -offset_lo)),
								ptx::Ex2(fmaf(k_scores[4], scale, -offset_lo)), ptx::Ex2(fmaf(k_scores[5], scale, -offset_lo)));
							p_frags[k_step][1] = PackF32ToE4m3x4(ptx::Ex2(fmaf(k_scores[2], scale, -offset_hi)), ptx::Ex2(fmaf(k_scores[3], scale, -offset_hi)),
								ptx::Ex2(fmaf(k_scores[6], scale, -offset_hi)), ptx::Ex2(fmaf(k_scores[7], scale, -offset_hi)));
							p_frags[k_step][2] = PackF32ToE4m3x4(ptx::Ex2(fmaf(k_scores[8], scale, -offset_lo)), ptx::Ex2(fmaf(k_scores[9], scale, -offset_lo)),
								ptx::Ex2(fmaf(k_scores[12], scale, -offset_lo)), ptx::Ex2(fmaf(k_scores[13], scale, -offset_lo)));
							p_frags[k_step][3] = PackF32ToE4m3x4(ptx::Ex2(fmaf(k_scores[10], scale, -offset_hi)), ptx::Ex2(fmaf(k_scores[11], scale, -offset_hi)),
								ptx::Ex2(fmaf(k_scores[14], scale, -offset_hi)), ptx::Ex2(fmaf(k_scores[15], scale, -offset_hi)));
							// each half of P goes to the tensor cores as soon as it is packed
							float* acc_ptr = &acc[0][0];
							if (k_step == 0)
							{ // every warp's V^T for this tile written (and visible to the async proxy)
								ptx::FenceProxyAsync();
								WarpgroupSync(warpgroup);
							}
							if (k_step == 0)
							{
								PinAccumulators(acc_ptr, sum_acc);
							}
#pragma unroll
							for (int k = 0; k < 4; ++k)
							{
								ptx::PinU32(p_frags[k_step][k]);
							}
							ptx::WgmmaFence();
							ptx::WgmmaE4m3Rs72Split(acc_ptr, sum_acc, p_frags[k_step], vt_desc + 2 * k_step);

							ptx::WgmmaCommit();
						}
					}

					{
						float* acc_ptr = &acc[0][0];

						// done before the next tile (no wgmma in flight across the loop edge)
						ptx::WgmmaWait<0>();
						PinAccumulators(acc_ptr, sum_acc);
						PinFragments(p_frags);
					}

					if (++stage_index == STAGES)
					{
						stage_index = 0;
						phase ^= 1u;
					}
					vt_current = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vt_current) ^ vt_toggle);
					vt_desc ^= vt_desc_toggle;
				}
				ptx::PdlLaunchDependents();

				ptx::WgmmaWait<0>();

				PinFragments(p_frags);

				{
					float* acc_ptr = &acc[0][0];
					PinAccumulators(acc_ptr, sum_acc);
				}

				row_maxes[0] = first_tile ? -INFINITY : offsets[0];
				row_maxes[1] = first_tile ? -INFINITY : offsets[1];
				row_sums[0] = 0.25f * sum_acc[0]; // every lane of the quad holds the full row sum; the epilogue quad-sums
				row_sums[1] = 0.25f * sum_acc[2];
			}

			// merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics
			bool do_merge = true;
			// warps 2, 3 (second key half) merge their state into warps 0, 1
			if (Q_LEN == 1)
			{
				// they hand it over through shared memory (same heads)
				ptx::CpAsyncWait<0>();
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				float* handoff = reinterpret_cast<float*>(smem.k_stages) + ((warp & 1) * 32 + lane) * 18;
				if (subtile == 1)
				{
					handoff[0] = row_maxes[0];
					handoff[1] = row_sums[0];
#pragma unroll
					for (int t = 0; t < 8; ++t)
					{
						handoff[2 + 2 * t] = acc[t][0];
						handoff[3 + 2 * t] = acc[t][1];
					}
				}
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				if (subtile == 0)
				{
					const float other_max = handoff[0], other_sum = handoff[1];
					const float merged_max = fmaxf(row_maxes[0], other_max);
					const float own_factor = (row_maxes[0] == -INFINITY) ? 0.f : ptx::Ex2(row_maxes[0] - merged_max);
					const float other_factor = (other_max == -INFINITY) ? 0.f : ptx::Ex2(other_max - merged_max);
					row_maxes[0] = merged_max;
					row_sums[0] = row_sums[0] * own_factor + other_sum * other_factor;
#pragma unroll
					for (int t = 0; t < 8; ++t)
					{
						acc[t][0] = acc[t][0] * own_factor + handoff[2 + 2 * t] * other_factor;
						acc[t][1] = acc[t][1] * own_factor + handoff[3 + 2 * t] * other_factor;
					}
				}
				else
				{
					do_merge = false;
				}
			}
			if (do_merge)
			{ // (one branch, not one per row: the post-loop merge runs straight-line from a cold cache)
#pragma unroll
				for (int row = 0; row < ROWS_PER_THREAD; ++row)
				{
					const int token_offset = row & 1;
					const int j = (Q_LEN == 1) ? 0 : 2 * subtile + token_offset;
					const int query_head = kv_head * 8 + quad;
					const float row_sum = ptx::QuadSum(row_sums[row]);
					const float factor = (row_maxes[row] == -INFINITY) ? 0.f : ptx::Ex2(fminf(row_maxes[row], 126.f));
					float* row_ptr = params.workspace + ((Offset32)((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head) * 64;
					if constexpr (Q_LEN == 1)
					{
#pragma unroll
						for (int dim_pair = 0; dim_pair < 2; ++dim_pair)
#pragma unroll
							for (int t4 = 0; t4 < 8; t4 += 4)
							{
								ptx::RedAdd(row_ptr + 16 * quad_lane + 8 * dim_pair + t4, acc[t4][2 * token_offset + dim_pair] * factor, acc[t4 + 1][2 * token_offset + dim_pair] * factor,
									acc[t4 + 2][2 * token_offset + dim_pair] * factor, acc[t4 + 3][2 * token_offset + dim_pair] * factor);
							}
					}
					else
					{
						// 16-byte atomics (half the L2 atomic operations of 8-byte ones): lane pairs (quad_lane, quad_lane ^ 1) swap halves so
						// each lane holds 4 consecutive dims: even quad_lane keeps t even, odd quad_lane keeps t odd (dims 8t +
						// 4(quad_lane >> 1) + 0..3)
						const bool odd = quad_lane & 1;
#pragma unroll
						for (int t = 0; t < 8; t += 2)
						{
							// mine: (t, 2 quad_lane .. + 1) and (t+1, same); partner's: same t's at 2(quad_lane^1)..
							const float a0 = acc[t][2 * token_offset] * factor, a1 = acc[t][2 * token_offset + 1] * factor;
							const float b0 = acc[t + 1][2 * token_offset] * factor, b1 = acc[t + 1][2 * token_offset + 1] * factor;
							// even lane sends its t+1 pair, odd lane sends its t pair
							const float send0 = odd ? a0 : b0, send1 = odd ? a1 : b1;
							const float recv0 = __shfl_xor_sync(0xffffffffu, send0, 1), recv1 = __shfl_xor_sync(0xffffffffu, send1, 1);
							// even lane: t (dims 2 quad_lane, + 1, then the partner's); odd lane: t+1 (the partner's, then
							// mine) -- selects,
							// one atomic, no branch
							ptx::RedAdd(row_ptr + 8 * (t + (odd ? 1 : 0)) + 4 * (quad_lane >> 1), odd ? recv0 : a0, odd ? recv1 : a1, odd ? b0 : recv0,
								odd ? b1 : recv1);
						}
					}
					if (quad_lane == 0)
					{
						ptx::RedAdd(params.row_sums + ((request_pair * params.copies + copy) * Q_LEN + j) * 16 + query_head, row_sum * factor);
					}
				}
			}
			// (last-CTA finalizes): no per-thread fences; one acq_rel atomic by thread 0 after the CTA barrier
			// releases every thread's atomic adds (cumulativity through bar.sync) and acquires the
			// others' for the last CTA's reads; the same for the cooperative grids (the barrier's arrive is an acq_rel
			// atomic after a CTA barrier)
			ConsumerSync<WARP_SPEC, CONSUMERS>();
			if ((FLAT && (Q_LEN == 8)) && cooperative)
			{
				// flat cooperative mode: every request is finalized after all CTAs have merged all their segments
			}
			else if (!FLAT && cooperative)
			{
				// all splits of this (request, kv pair) are resident: wait for every split's merge, then each
				// CTA finalizes its own slice of the rows (instead of one CTA doing all of them)
				// (the slice arithmetic first: it does not depend on the merge, so its divisions leave the barrier's chain)
				const int split_idx = (int)blockIdx.x;
				int live_splits = DivideViaFloat(n_keys + chunk - 1, chunk); // splits with keys
				int rows_per_cta = DivideViaFloat(Q_LEN * 16 + live_splits - 1, live_splits);      // rows per CTA
				// keep both divisions above the barrier wait (ptxas otherwise sinks them below the spin, where
				// they are first used, after the poll); volatile asm keeps program order
				ptx::PinI32Unfenced(live_splits, rows_per_cta);
				if (tid == 0)
				{
					const int epoch = smem.epoch_copy; // (read in the prologue)
					CooperativeArrive(params.counters + ((epoch & 1) ? COOP_COUNTER_ODD : COOP_COUNTER_EVEN) + request_pair,
						params.counters + ((epoch & 1) ? COOP_COUNTER_EVEN : COOP_COUNTER_ODD) + request_pair, params.counters + COOP_EPOCH + request_pair, epoch,
						end - start, n_keys);
				}
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				const int slice_start = split_idx * rows_per_cta, slice_end = min(Q_LEN * 16, slice_start + rows_per_cta);
				const int part = tid & 7;
				for (int pass_row = slice_start; pass_row < slice_end; pass_row += CONSUMERS / 8)
				{ // warp-uniform trip count (shuffles below)
					const int head_row = pass_row + (tid >> 3);
					const bool active = head_row < slice_end;
					const int j = active ? head_row >> 4 : 0, query_head = active ? head_row & 15 : 0;
					const uint4 gate_raw = active ? *GateWord<Q_LEN>(params, request, j, pair, query_head, part) : make_uint4(0, 0, 0, 0);
					float sums[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
					float row_sum = 0.f;
					SumCopies<Q_LEN>(params, request_pair, j, query_head, part, active, sums, row_sum);
					const uint4 out_word = GatedOutput8(sums, row_sum > 0.f ? __fdividef(v_scale, row_sum) : 0.f, gate_raw);
					if (active)
					{
						*OutWord<Q_LEN>(params, request, j, pair, query_head, part) = out_word;
					}
				}
			}
			else
			{
				if (tid == 0)
				{
					const int own_keys = end - start;
					const int old = ptx::AtomicAddAcqRel(params.counters + request_pair, own_keys);

					smem.is_last_cta = (old + own_keys == n_keys);
				}
				ConsumerSync<WARP_SPEC, CONSUMERS>();
				if (smem.is_last_cta)
				{
					// last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; reset the workspace
					if (params.copies == 1)
					{
						FinalizeOneCopy<Q_LEN, CONSUMERS>(params, request, pair, request_pair, v_scale);
					}
					else
					{
						const int part = tid & 7;
						for (int head_row = tid >> 3; head_row < Q_LEN * 16; head_row += CONSUMERS / 8)
						{
							const int j = head_row >> 4, query_head = head_row & 15;
							float sums[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
							float row_sum = 0.f;
							// gate row in flight with the copies (one L2 round trip per row instead of two)
							const uint4 gate_raw = *GateWord<Q_LEN>(params, request, j, pair, query_head, part);
							SumCopies<Q_LEN>(params, request_pair, j, query_head, part, true, sums, row_sum);
							*OutWord<Q_LEN>(params, request, j, pair, query_head, part) =
								GatedOutput8(sums, row_sum > 0.f ? __fdividef(v_scale, row_sum) : 0.f, gate_raw);
						}
					}
					if (tid == 0)
					{
						params.counters[request_pair] = 0;
					}
				}
			}
			__syncthreads(); // shared memory is reused by the next segment
		}
		return true;
	}

	// Flat grids whose CTAs are all resident: once every CTA has merged all its segments (grid-wide count),
	// each CTA finalizes its own slice of all requests' rows (sum the copies, normalize, rmsnorm * gate, store,
	// zero the workspace). Runs on the CONSUMERS consumer threads; the last arrival zeroes the other parity's counter.
	template<int Q_LEN, int CONSUMERS>
	__device__ __forceinline__ void FlatFinalize(const Params& params, const int* epoch_copy)
	{
		const int tid = threadIdx.x;
		ptx::PdlWait(); // on a PDL launch, a CTA without segments has not waited yet (the gate rows are qkv)
		const int grid_size = gridDim.x * gridDim.y * gridDim.z;
		const int cta = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
		// (thread 0's acq_rel arrive releases the CTA's atomic adds)
		ConsumerSync<true, CONSUMERS>();
		if (tid == 0)
		{
			ptx::CpAsyncWait<0>(); // the epoch (copied at kernel start)
			const int epoch = *reinterpret_cast<const volatile int*>(epoch_copy);
			CooperativeArrive(
				params.counters + FLAT_COUNTER + (epoch & 1), params.counters + FLAT_COUNTER + ((epoch & 1) ^ 1), params.counters + FLAT_EPOCH, epoch, 1, grid_size);
		}
		ConsumerSync<true, CONSUMERS>();
		const int pairs = params.kv_heads >> 1;
		const int rows = params.batch * pairs * Q_LEN * 16;
		const int rows_per_cta = DivideViaFloat(rows + grid_size - 1, grid_size);
		const int slice_start = cta * rows_per_cta, slice_end = min(rows, slice_start + rows_per_cta);
		const float v_scale = __ldg(params.v_scale);
		const int part = tid & 7;
		for (int pass_row = slice_start; pass_row < slice_end; pass_row += CONSUMERS / 8)
		{ // warp-uniform trip count (shuffles below)
			const int global_row = pass_row + (tid >> 3);
			const bool active = global_row < slice_end;
			const int request_pair = active ? global_row / (Q_LEN * 16) : 0, head_row = active ? global_row % (Q_LEN * 16) : 0;
			const int j = head_row >> 4, query_head = head_row & 15;
			const int request = (pairs == 1) ? request_pair : DivideViaFloat(request_pair, pairs), pair = request_pair - request * pairs;
			const uint4 gate_raw = active ? *GateWord<Q_LEN>(params, request, j, pair, query_head, part) : make_uint4(0, 0, 0, 0);
			float sums[8] = { 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f };
			float row_sum = 0.f;
			SumCopies<Q_LEN>(params, request_pair, j, query_head, part, active, sums, row_sum);
			const uint4 out_word = GatedOutput8(sums, row_sum > 0.f ? __fdividef(v_scale, row_sum) : 0.f, gate_raw);
			if (active)
			{
				*OutWord<Q_LEN>(params, request, j, pair, query_head, part) = out_word;
			}
		}
	}

	// Flat partition: the CTA's segments of real key range [key_start, key_end), one per request, into smem.segments / num_segments.
	template<class Layout>
	__device__ __forceinline__ void BuildSegmentList(Layout& smem, int batch, int key_start, int key_end)
	{
		int request = 0, count = 0;
		while (smem.key_sums[request + 1] <= key_start)
		{
			++request;
		}
		for (; request < batch && smem.key_sums[request] < key_end && count < MAX_SEGMENTS; ++request)
		{
			smem.segments[count][0] = request;
			smem.segments[count][1] = max(key_start, smem.key_sums[request]) - smem.key_sums[request];
			smem.segments[count][2] = min(key_end, smem.key_sums[request + 1]) - smem.key_sums[request];
			++count;
		}
		smem.num_segments = count;
	}

	template<int Q_LEN, bool FLAT, int MODE = 0>
	__global__ void __launch_bounds__(Config<Q_LEN, FLAT>::CTA_THREADS, Config<Q_LEN, FLAT>::MIN_CTAS_PER_SM) SplitKvAttentionKernel(const __grid_constant__ Params params)
	{
		extern __shared__ __align__(1024) uint8_t smem_raw[];
		// 1024-byte aligned base: the 128B-swizzled tiles must start on swizzle-pattern boundaries (wgmma)
		Smem<Q_LEN, FLAT>& smem = *reinterpret_cast<Smem<Q_LEN, FLAT>*>(smem_raw + attention::PadTo1024(ptx::SharedAddress(smem_raw)));
		const int pair = blockIdx.z;
		if constexpr (!FLAT)
		{
			// grid (n_splits, B): request b, split s of its window / context
			const int split = blockIdx.x, request = blockIdx.y;
			// (MODE | 8 builds, chosen by the host for one request with page size 1): the page table's width is a shape, and
			// with one request SGLang's row is exactly seq_len + q_len entries wide: speculate seq = width - q_len and
			// issue the window's page indices in the same trip as seq_lens. The real length is checked (segment) before
			// the indices are used for any K/V address or any softmax work; a miss re-runs everything with the real one
			const int real_seq = __ldg(params.seq_lens + request);
			constexpr bool SPECULATIVE = (MODE & 8) != 0;
			int seq = SPECULATIVE ? params.max_pages - Q_LEN : real_seq;
			for (;;)
			{
				const int first_key = params.window ? max(0, seq + 1 - params.window) : 0;
				const int n_keys = seq + Q_LEN - first_key;
				// whole tiles per split (the per-CTA tile count is what costs); trailing splits may get no keys: they skip
				// the workspace merge (the merge counts keys, the cooperative finalize counts the splits with keys).
				// ceil(2^32 / n_splits) from the host (exact for ceil_tiles < 2^20, n_splits <= 1024): one IMAD.HI instead of the
				// ~20-instruction division on the once-path
				const int ceil_tiles = ((n_keys + 63) >> 6) + params.n_splits - 1;
				const int chunk = (params.split_reciprocal ? (int)__umulhi((unsigned)ceil_tiles, params.split_reciprocal) : ceil_tiles) << 6;
				int start = first_key + split * chunk;
				int end = min(seq + Q_LEN, start + chunk);
				if (start >= end)
				{
					if (SPECULATIVE && seq != real_seq)
					{
						seq = real_seq;
						continue;
					} // (an empty split only on the real length)
					return;
				}
				if (Segment<Q_LEN, FLAT, 0, MODE>(params, smem, request, pair, split == 0, start, end, seq, n_keys, split - DivideViaFloat(split, params.copies) * params.copies,
						chunk,
						SPECULATIVE ? real_seq : seq,
						false
						))
				{
					return;
				}
				seq = real_seq; // (miss: again with the real length)
			}
		}
		else
		{
			// flat kernels (the per-request loop above never falls through)
			if constexpr (Q_LEN == 8)
			{
				if (params.cooperative && threadIdx.x == 0)
				{ // the grid barrier's epoch, long before it is needed
					ptx::CpAsync4Unfenced(ptx::SharedAddress(&smem.epoch_copy), params.counters + FLAT_EPOCH);
					ptx::CpAsyncCommit();
				}
			}
			// grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all requests' keys laid end to end (equal work)
			// warp 0 computes the key range and the segment list right after its prefix sums (one request per lane)
			constexpr bool WARP_PARTITION = Q_LEN == 1; // (compile time: no run-time branch in the main flow)
			// every request boundary costs a CTA that crosses it a whole extra segment (q staging, pipeline refill,
			// merge), so the shares are cut in a virtual key space with GAP_KEYS keys inserted before each
			// request after the first, then mapped back (a CTA crossing a boundary gets GAP_KEYS fewer real keys)
			constexpr int GAP_KEYS = (Q_LEN == 8) ? 600 : 400; // what an extra segment costs, counted in keys
			// virtual -> real key position: the last request whose virtual start is <= v
			auto to_real_key = [&](int virtual_key) -> int
			{
				int low = 0, high = params.batch - 1;
				while (low < high)
				{
					const int mid = (low + high + 1) >> 1;
					if (smem.key_sums[mid] + mid * GAP_KEYS <= virtual_key)
					{
						low = mid;
					}
					else
					{
						high = mid - 1;
					}
				}
				return min(virtual_key - low * GAP_KEYS, smem.key_sums[low + 1]);
			};
			if constexpr (Q_LEN == 1)
			{
				if (threadIdx.x == 32)
				{ // the first segment's stage barriers (segment skips its init for that segment)
					for (int stage = 0; stage < Config<Q_LEN, FLAT>::STAGES; ++stage)
					{
						ptx::MbarInit(&smem.stage_full[stage], Config<Q_LEN, FLAT>::PRODUCERS);
						ptx::MbarInit(&smem.stage_empty[stage], Config<Q_LEN, FLAT>::CONSUMERS);
					}
					ptx::FenceMbarrierInit();
				}
			}
			if (threadIdx.x < 32)
			{
				int running_keys = 0;
				int last_sum = 0, last_keys = 0, last_seq = 0;
				for (int pass_start = 0; pass_start < params.batch; pass_start += 32)
				{
					const int request = pass_start + (int)threadIdx.x;
					int num_keys = 0;
					if (request < params.batch)
					{
						const int seq = __ldg(params.seq_lens + request);
						const int first_key = params.window ? max(0, seq + 1 - params.window) : 0;
						num_keys = seq + Q_LEN - first_key;
						last_seq = seq;
					}
					int inclusive = num_keys;
#pragma unroll
					for (int shift = 1; shift < 32; shift <<= 1)
					{
						const int shifted = __shfl_up_sync(0xffffffffu, inclusive, shift);
						if ((int)threadIdx.x >= shift)
						{
							inclusive += shifted;
						}
					}
					if (request < params.batch)
					{
						smem.key_sums[request + 1] = running_keys + inclusive;
					}
					running_keys += __shfl_sync(0xffffffffu, inclusive, 31);
					last_sum = inclusive;
					last_keys = num_keys;
				}
				if (threadIdx.x == 0)
				{
					smem.key_sums[0] = 0;
				}
				if (WARP_PARTITION && params.batch > 32)
				{ // many requests: the generic partition by lane 0 (after the whole prefix sum)
					__syncwarp();
					if (threadIdx.x == 0)
					{
						const int64_t virtual_keys = (int64_t)smem.key_sums[params.batch] + (int64_t)(params.batch - 1) * GAP_KEYS;
						int key_start = (int)((int64_t)blockIdx.x * virtual_keys / gridDim.x),
							key_end = (int)((int64_t)(blockIdx.x + 1) * virtual_keys / gridDim.x);
						key_start = to_real_key(key_start);
						key_end = to_real_key(key_end);
						BuildSegmentList(smem, params.batch, key_start, key_end);
						smem.cta_key_start = key_start;
						smem.cta_key_end = key_end;
					}
				}
				else if (WARP_PARTITION)
				{ // (one iteration above: lane b holds key_sums[b + 1] = last_sum, key_sums[b] = last_sum - last_keys; lanes >= B: n = 0)
					const unsigned all_lanes = 0xffffffffu;
					const int lane = (int)threadIdx.x;
					const int exclusive = last_sum - last_keys;
					const int64_t virtual_keys = (int64_t)__shfl_sync(all_lanes, last_sum, 31) + (int64_t)(params.batch - 1) * GAP_KEYS;
					const int cta = blockIdx.x, grid_size = gridDim.x;
					int key_start = (int)((int64_t)cta * virtual_keys / grid_size), key_end = (int)((int64_t)(cta + 1) * virtual_keys / grid_size);
					// virtual -> real: the last request whose virtual start (key_sums[b] + b * GAP_KEYS) is <= v
					const int virtual_start = exclusive + lane * GAP_KEYS;
					const unsigned start_mask = __ballot_sync(all_lanes, lane < params.batch && virtual_start <= key_start);
					const unsigned end_mask = __ballot_sync(all_lanes, lane < params.batch && virtual_start <= key_end);
					const int start_request = 31 - __clz(start_mask), end_request = 31 - __clz(end_mask); // (lane 0 always qualifies: virtual start 0)
					const int start_limit = __shfl_sync(all_lanes, last_sum, start_request), end_limit = __shfl_sync(all_lanes, last_sum, end_request);
					key_start = min(key_start - start_request * GAP_KEYS, start_limit);
					key_end = min(key_end - end_request * GAP_KEYS, end_limit);
					// segment list: the requests with key_sums[b + 1] > key_start and key_sums[b] < key_end (a contiguous run of lanes)
					const bool in_range = lane < params.batch && last_sum > key_start && exclusive < key_end;
					const unsigned range_mask = __ballot_sync(all_lanes, in_range);
					const int rank = __popc(range_mask & ((1u << lane) - 1u));
					if (in_range && rank < MAX_SEGMENTS)
					{
						smem.segments[rank][0] = lane;
						smem.segments[rank][1] = max(key_start, exclusive) - exclusive;
						smem.segments[rank][2] = min(key_end, last_sum) - exclusive;
					}
					if (lane == 0)
					{
						smem.num_segments = min(__popc(range_mask), MAX_SEGMENTS);
						smem.cta_key_start = key_start;
						smem.cta_key_end = key_end;
					}
					if (range_mask != 0u && key_start < key_end)
					{ // the first segment's first STAGES tiles of page indices toward L2
						const int first_request = __ffs(range_mask) - 1;
						const int first_seq = __shfl_sync(all_lanes, last_seq, first_request), first_excl = __shfl_sync(all_lanes, exclusive, first_request),
								  first_incl = __shfl_sync(all_lanes, last_sum, first_request);
						const int first_key = params.window ? max(0, first_seq + 1 - params.window) : 0;
						const int range_start = max(key_start, first_excl) - first_excl + first_key, range_end = min(key_end, first_incl) - first_excl + first_key;
						const int cached_end = min(min(range_end, first_seq), range_start + Config<Q_LEN, FLAT>::STAGES * TILE);
						if (cached_end > range_start)
						{
							const long long first_entry = (long long)first_request * params.max_pages + (range_start >> params.log2_page);
							const long long last_entry = (long long)first_request * params.max_pages + ((cached_end - 1) >> params.log2_page);
							const long long first_line = first_entry >> 5, last_line = last_entry >> 5; // 128-byte lines of int32 page indices
							if (first_line + lane <= last_line)
							{
								ptx::PrefetchL2(params.page_table + ((first_line + lane) << 5));
							}
						}
					}
				}
			}
			__syncthreads();
			const int64_t total_keys = smem.key_sums[params.batch];
			const int64_t virtual_keys = total_keys + (int64_t)(params.batch - 1) * GAP_KEYS;
			const int cta = blockIdx.x, grid_size = gridDim.x;
			int key_start, key_end;
			if constexpr (WARP_PARTITION)
			{ // (computed by warp 0)
				key_start = smem.cta_key_start;
				key_end = smem.cta_key_end;
			}
			else
			{
				key_start = (int)((int64_t)cta * virtual_keys / grid_size);
				key_end = (int)((int64_t)(cta + 1) * virtual_keys / grid_size);
			} // (a float estimate plus correction, without the 64-bit division call, is slower)

			if (!WARP_PARTITION)
			{ // virtual -> real key positions
				key_start = to_real_key(key_start);
				key_end = to_real_key(key_end);
			}
			if (key_start >= key_end)
			{
				if constexpr (Q_LEN == 8)
				{
					if (params.cooperative)
					{ // still part of the grid-wide finalize
						if (threadIdx.x < Config<Q_LEN, FLAT>::CONSUMERS)
						{
							FlatFinalize<Q_LEN, Config<Q_LEN, FLAT>::CONSUMERS>(params, &smem.epoch_copy);
						}
					}
				}
				return;
			}

			// segment list in shared memory (keeps the per-segment loop state out of registers)
			if (threadIdx.x == 0 && !WARP_PARTITION)
			{
				BuildSegmentList(smem, params.batch, key_start, key_end);
			}
			if (!WARP_PARTITION)
			{
				__syncthreads(); // (warp 0 wrote the list before the barrier above)
			}
			const int num_segments = smem.num_segments;
			auto run_segments = [&](auto role)
			{
				constexpr int ROLE = decltype(role)::value;
#pragma unroll 1
				for (int k = 0; k < num_segments; ++k)
				{
					const int request = smem.segments[k][0];
					const int seq = __ldg(params.seq_lens + request);
					const int first_key = params.window ? max(0, seq + 1 - params.window) : 0;
					const int n_keys = seq + Q_LEN - first_key;
					const int range_start = smem.segments[k][1] + first_key, range_end = smem.segments[k][2] + first_key;

					if (range_start < range_end)
					{
						Segment<Q_LEN, FLAT, ROLE>(
							params, smem, request, pair, range_start == first_key, range_start, range_end, seq, n_keys, cta - DivideViaFloat(cta, params.copies) * params.copies, 0, 0, Q_LEN == 1 && k == 0
						);
					}
				}
				// the producer leaves with its copies landed
			};
			// separate code for the two roles, so the producer warpgroup can hand its registers to the consumers
			if (threadIdx.x >= Config<Q_LEN, FLAT>::CONSUMERS)
			{
				ptx::SetMaxNRegDec<Config<Q_LEN, FLAT>::PRODUCER_REGS>();
				run_segments(std::integral_constant<int, 1>());
			}
			else
			{
				ptx::SetMaxNRegInc<Config<Q_LEN, FLAT>::CONSUMER_REGS>();
				run_segments(std::integral_constant<int, 2>());
				if constexpr (Q_LEN == 8)
				{
					if (params.cooperative)
					{
						FlatFinalize<Q_LEN, Config<Q_LEN, FLAT>::CONSUMERS>(params, &smem.epoch_copy);
					}
				}
			}
		}
	}
} // namespace

// Only the dispatched instantiations are built: SPLIT_KV_ATTENTION_DECODE_MODES / SPLIT_KV_ATTENTION_VERIFY_MODES select them per q_len, bit m (odd m < 16) = the
// per-request SplitKvAttentionKernel<L, false, m>, bit 16 = the flat SplitKvAttentionKernel<L, true>. Modes: plain 1 / cooperative
// 3.
// +8 speculative length.
// A mode that is not built makes Launch return false (see the file header).
#ifndef SPLIT_KV_ATTENTION_DECODE_MODES
#define SPLIT_KV_ATTENTION_DECODE_MODES 0u
#endif
#ifndef SPLIT_KV_ATTENTION_VERIFY_MODES
#define SPLIT_KV_ATTENTION_VERIFY_MODES 0u
#endif
typedef void (*KernelFn)(const Params);
template<int Q_LEN, bool FLAT, int MODE>
KernelFn BuiltKernel()
{
	constexpr unsigned MASK = Q_LEN == 1 ? (unsigned)(SPLIT_KV_ATTENTION_DECODE_MODES) : (unsigned)(SPLIT_KV_ATTENTION_VERIFY_MODES);
	if constexpr (((MASK >> (FLAT ? 16 : MODE)) & 1u) != 0u)
	{
		return SplitKvAttentionKernel<Q_LEN, FLAT, MODE>;
	}
	else
	{
		return nullptr;
	}
}

template<int Q_LEN>
bool Launch(const Params& params, dim3 grid, cudaStream_t stream, bool pdl)
{
	static bool init = false;
	const int flat_smem = (int)sizeof(Smem<Q_LEN, true>) + 1024;
	static int request_smem = 0;
	static KernelFn kernels[16] = {};
	static KernelFn flat_kernel = nullptr;
	static int occupancy[16], flat_occupancy = 0, sm_count = 0;
	if (!init)
	{
		int device;
		cudaGetDevice(&device);
		cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device);
		request_smem = (int)sizeof(Smem<Q_LEN, false>) + 1024;
#ifdef SPLIT_KV_ATTENTION_TWO_CTAS_PER_SM
		if constexpr (Q_LEN == 1)
		{
			// per-request q_len 1 grids at most 2 CTAs per SM: a third must not fit. A PDL grid lands
			// while the previous kernel's CTAs still hold most SMs, and 3 per SM on the free ones would leave a third of the GPU empty
			int smem_per_sm = 0, reserved = 0;
			cudaDeviceGetAttribute(&smem_per_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, device);
			cudaDeviceGetAttribute(&reserved, cudaDevAttrReservedSharedMemoryPerBlock, device);
			request_smem = std::max(request_smem, smem_per_sm / 3 - reserved + 1024);
		}
#endif
		kernels[1] = BuiltKernel<Q_LEN, false, 1>();
		kernels[3] = BuiltKernel<Q_LEN, false, 3>();
		kernels[9] = BuiltKernel<Q_LEN, false, 9>();
		kernels[11] = BuiltKernel<Q_LEN, false, 11>();
		flat_kernel = BuiltKernel<Q_LEN, true, 0>();
		for (const int mode : { 1, 3, 9, 11 })
		{
			if (kernels[mode])
			{
				cudaFuncSetAttribute(kernels[mode], cudaFuncAttributeMaxDynamicSharedMemorySize, request_smem);
				cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy[mode], kernels[mode], Config<Q_LEN, false>::CTA_THREADS, request_smem);
			}
		}
		if (flat_kernel)
		{
			cudaFuncSetAttribute(flat_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, flat_smem);
			cudaOccupancyMaxActiveBlocksPerMultiprocessor(&flat_occupancy, flat_kernel, Config<Q_LEN, true>::CTA_THREADS, flat_smem);
		}
		init = true;
	}
	const int smem_bytes = params.flat ? flat_smem : request_smem;
	Params launch_params = params;
	const long long num_ctas = (long long)grid.x * grid.y * grid.z;
	KernelFn kernel;
	if (params.flat)
	{
		// the cooperative finalize waits for every CTA: only when the whole grid is resident
		if (launch_params.cooperative && num_ctas > (long long)flat_occupancy * sm_count)
		{
			launch_params.cooperative = 0;
		}
		kernel = flat_kernel;
	}
	else
	{
		int mode = launch_params.cooperative ? 3 : 1;
		// the longest request's keys (sliding windows: window + L - 1)
		const long long max_keys = params.window ? std::min<long long>((long long)params.window + Q_LEN - 1, (long long)params.max_pages * params.page_size)
										: (long long)params.max_pages * params.page_size;
		// one request, page size 1, more keys than one tile per split: the speculative-length build if there is one (the
		// kernel verifies and falls back); else the plain mode, which covers every shape
		if ((long long)params.n_splits * 64 < max_keys && params.batch == 1 && params.page_size == 1 && params.max_pages >= Q_LEN && kernels[mode + 8])
		{
			mode += 8;
		}
		// the instance actually launched must hold the whole grid, else its cooperative wait would run to the trap at 2^24 polls
		if (launch_params.cooperative && (!kernels[mode] || num_ctas > (long long)occupancy[mode] * sm_count))
		{
			launch_params.cooperative = 0;
			mode &= ~2;
		}
		kernel = kernels[mode];
	}
	if (kernel == nullptr)
	{
		return false; // launch mode not built in this extension (nothing enqueued)
	}
	// pdl: programmatic stream serialization, this grid may start while the preceding kernel finishes; the kernel waits
	// with griddepcontrol.wait before reading qkv (the wait returns at once when pdl is false)
	OKC_CUDA_CHECK(okc::Launch(
		kernel, okc::LaunchSpec{ grid, dim3(params.flat ? Config<Q_LEN, true>::CTA_THREADS : Config<Q_LEN, false>::CTA_THREADS), static_cast<u64>(smem_bytes), stream, pdl }, launch_params));
	return true;
}

// attention/split_kv_attention_binding.cu
// Torch binding of the split-KV kernels: split_kv_attention_run() derives the kernel parameters from the tensors, then
// Launch<L> picks and launches the mode. It returns false when this build lacks that mode; nothing was enqueued then.
// Compiled once per build, each with its own SPLIT_KV_ATTENTION_DECODE_MODES / SPLIT_KV_ATTENTION_VERIFY_MODES.

bool split_kv_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor workspace, torch::Tensor row_sums, torch::Tensor counters, int64_t batch, int64_t q_len, int64_t query_heads, int64_t kv_heads, int64_t page_size,
	int64_t window, int64_t rope, int64_t n_splits, int64_t flat, int64_t copies, double scale_log2, bool cooperative, bool pdl)
{
	Params params;
	attention::SetCallTensors(params, qkv, seq_lens, cache_loc, k_cache, v_cache, page_table, k_scale, v_scale, out);
	params.inv_freq = inv_freq.data_ptr<float>();
	params.workspace = workspace.data_ptr<float>();
	params.row_sums = row_sums.data_ptr<float>();
	params.counters = counters.data_ptr<int>();
	params.batch = (int)batch;
	params.query_heads = (int)query_heads;
	params.kv_heads = (int)kv_heads;
	params.page_size = (int)page_size;
	params.log2_page = 0;
	while ((1 << params.log2_page) < page_size)
	{
		++params.log2_page;
	}
	params.window = (int)window;
	params.rope = (int)rope;
	params.n_splits = (int)n_splits;
	params.flat = (int)flat;
	params.copies = (int)copies;
	params.split_reciprocal = n_splits >= 2 ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
	params.qkv_stride = (int)qkv.size(-1);
	params.row_bytes = (int)(kv_heads * 64);
	params.log2_row = 0;
	while ((1 << params.log2_row) < params.row_bytes)
	{
		++params.log2_row;
	}
	params.offsets_32bit = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0; // larger caches: 64-bit offsets
	params.scale_log2 = (float)scale_log2;
	dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)batch, (unsigned)(kv_heads / 2));
	cudaStream_t stream = at::cuda::getCurrentCUDAStream();
	params.cooperative = cooperative ? 1 : 0;
	return q_len == 1 ? Launch<1>(params, grid, stream, pdl) : Launch<8>(params, grid, stream, pdl);
}

'''
)
_SPLIT_KV_ATTENTION_DECLARATIONS = r'''// attention/split_kv_attention_declarations.cpp
bool split_kv_attention_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache, torch::Tensor v_cache,
	torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale, torch::Tensor inv_freq, torch::Tensor out,
	torch::Tensor workspace, torch::Tensor row_sums, torch::Tensor counters, int64_t batch, int64_t q_len, int64_t query_heads, int64_t kv_heads, int64_t page_size,
	int64_t window, int64_t rope, int64_t n_splits, int64_t flat, int64_t copies, double scale_log2, bool cooperative, bool pdl);

'''


# StaticOneTile (T <= 16, one PDL launch on 132 co-resident CTAs whose GEMM2
# units wait for other CTAs' GEMM1 units, so it needs >= 132 SMs): scales
# decoded with PRMT + IMAD (exact only when every block-scale byte is a positive
# normal e4m3 value: prepare() checks), on the stream MoE's units.
_EXPERT_STATIC_GRID = 132
# (measured against the stream kernel: 1-2.5% faster at T = 16, 1-3% slower at T = 32)
_EXPERT_STATIC_MAX_TOKENS = 16
# StaticTwoTile (T 17..32) has StaticOneTile's requirements and shares its
# scratch (same counters and launch tags)
_EXPERT_STATIC_TWO_TILE_MAX_TOKENS = 32

_EXPERT_STATIC_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <torch/extension.h>
#include <cuda_runtime.h>
'''
    + _CORE_TYPES_H
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + r'''#include <cuda_bf16.h>
#include <stdint.h>
'''
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_WARP_CUH
    + _MOE_NVFP4_EXPERT_EPILOGUE_CUH
    + r'''// moe/nvfp4_expert_tagged_output.cuh
// What StaticOneTile and StaticTwoTile share: the warp roles, slot counts and
// scratch layout (they may alternate on one state), launch generations, and the
// final pass.
//
// Tagged words: each GEMM2 result is a 64-bit store of (fp32 value, launch tag).
// A reader that sees this launch's tag also sees the value, so no fence, flag or
// barrier is needed between the last GEMM2 unit and the final pass, which polls
// the words until all of them carry the tag.
//
// Everything is __forceinline__: both kernels have paths that must not contain a
// call.

namespace okc::expert_tagged
{
	namespace ptx = okc::ptx;

	constexpr i32 GRID = 132;
	constexpr i32 CONSUMERS = 8;
	// warp roles: producer, epilogue, activation stager, StaticTwoTile's second epilogue
	// (in StaticOneTile's two-tile build the last warp only gives its registers back)
	constexpr i32 PRODUCER_WARP = CONSUMERS, EPILOGUE_WARP = CONSUMERS + 1, STAGER_WARP = CONSUMERS + 2, EPILOGUE_WARP2 = CONSUMERS + 3;
	constexpr i32 CONSUMER_THREADS = CONSUMERS * 32;
	constexpr i32 SLOTS = 3;      // weight ring slots
	constexpr i32 RED_SLOTS = 3;     // reduction buffers (2 or 4 gained nothing)
	constexpr i32 X_ROW_BYTES = 8192; // staged activation row (bf16 [4096]: source and destination of its bulk copy agree modulo 128 B for an x allocated on its own)
	constexpr i32 X_STAGE_BYTES = 8 * X_ROW_BYTES;
	constexpr i32 HIDDEN_DIM = 4096;
	constexpr i32 A_UNITS = 512, B_UNITS = 256; // units per expert: W13 (8 gate + 8 up rows each), W2 (16 rows each)
	constexpr i32 MAX_RUNS = 16;
	constexpr i32 MAX_TOKENS = 32;   // tokens the scratch's tables hold
	constexpr i32 MAX_CTX = 64; // done counter words per generation parity
	constexpr u32 SPIN_LIMIT = 1u << 26; // polls before a spin gives up: at least 2 s at SpinUntilCounterReaches's 32 ns backoff
	constexpr i32 ERROR_WORD = 7; // counters word set to 1 by a timed-out spin (sticky); nothing reads it, kernel or host: the bound only stops the spin

	// Run = consecutive units of one context in one phase: unit0 .. unit0 + units - 1
	struct Run
	{
		i16 phase, ctx, unit0, units;
	};

	__device__ __forceinline__ u32 Addr(const void* address)
	{
		return ptx::SharedAddress(address);
	}

	// one tagged word: fp32 value + launch tag in one 64-bit store
	__device__ __forceinline__ void StoreTagged(u64* address, f32 value, u32 tag)
	{
		ptx::StoreRelaxedHint(address, ((u64)tag << 32) | __float_as_uint(value), ptx::L2_POLICY_EVICT_LAST);
	}

	__device__ __forceinline__ bool IsTagged(ulonglong2 words, u32 tag)
	{
		return (u32)(words.x >> 32) == tag && (u32)(words.y >> 32) == tag;
	}

	__device__ __forceinline__ void SpinUntilCounterReaches(const i32* counter, i32 target, i32* error)
	{
		u32 spins = 0;
		while (ptx::LoadAcquire(counter) < target)
		{
			if (++spins == SPIN_LIMIT)
			{
				*error = 1;
				break;
			}
			__nanosleep(32);
		}
	}

	// one unit's bulk copy into its ring slot
	template<i32 UNIT_SIZE, class Shared>
	__device__ __forceinline__ void IssueUnit(u8* ring, Shared& smem, i32 seq, const u8* src)
	{
		const i32 ring_slot = seq % SLOTS;
		ptx::MbarArriveExpectTx(Addr(smem.slot_full + ring_slot), UNIT_SIZE);
		ptx::BulkLoadHint(Addr(ring + ring_slot * UNIT_SIZE), src, UNIT_SIZE, Addr(smem.slot_full + ring_slot), ptx::L2_POLICY_EVICT_FIRST);
	}

	// the ring and reduction barriers; the caller adds its own and fences
	template<class Shared>
	__device__ __forceinline__ void InitUnitBarriers(Shared& smem)
	{
		for (i32 slot = 0; slot < SLOTS; ++slot)
		{
			ptx::MbarInit(Addr(smem.slot_full + slot), 1);
			ptx::MbarInit(Addr(smem.slot_empty + slot), CONSUMERS);
		}
		for (i32 slot = 0; slot < RED_SLOTS; ++slot)
		{
			ptx::MbarInit(Addr(smem.red_full + slot), CONSUMERS);
			ptx::MbarInit(Addr(smem.red_empty + slot), 1);
		}
		ptx::MbarInit(Addr(&smem.x_full), 1);
		ptx::MbarInit(Addr(&smem.x_empty), CONSUMERS);
	}

	// the epilogue constants into shared memory (one warp): post-expert norm weight, per-expert global scales. Every load in
	// flight before the first store: one DRAM round trip. In groups of 4, the later groups queued behind the CTA's first-unit
	// burst and held barrier 1 past the producer.
	template<class Params, class Shared>
	__device__ __forceinline__ void LoadConstants(const Params& params, Shared& smem, i32 lane)
	{
		const uint4* src = reinterpret_cast<const uint4*>(params.norm_weight);
		uint4* dst = reinterpret_cast<uint4*>(smem.norm_weight);
		uint4 words[HIDDEN_DIM / 8 / 32];
#pragma unroll
		for (i32 k = 0; k < HIDDEN_DIM / 8 / 32; ++k)
		{
			words[k] = __ldg(src + lane + 32 * k);
		}
		const f32 scale_w13 = __ldg(params.scale_w13 + lane), scale_w2 = __ldg(params.scale_w2 + lane);
#pragma unroll
		for (i32 k = 0; k < HIDDEN_DIM / 8 / 32; ++k)
		{
			dst[lane + 32 * k] = words[k];
		}
		smem.scale_w13[lane] = scale_w13;
		smem.scale_w2[lane] = scale_w2;
	}

	// out[t, 1024-column segment] = sum_s w_s rsqrt(squares_s / HIDDEN_DIM + eps) y_s (thread = 4 columns) by the consumer warps
	// of the output CTA once their units are done: every value is polled until it carries this launch's tag; warp s
	// also sums route s's 256 unit partials (8 per lane, fixed order, so the sum is the same in every run). route_rows: route
	// s's route row (-1: not local), route_weights: its weight; pending: bits 0..15 = (route s, half h) of the y values,
	// 16..19 = the sum-of-squares partials. partials and y_words start zero. Y_HALVES: ulonglong2 y loads per route, 2 for
	// FP32 y values.
	template<i32 Y_HALVES, class Shared>
	__device__ __forceinline__ void PollAndStoreOutput(const u64* unit_squares, const u64* route_out, __nv_bfloat16* out, i32* error, Shared& smem,
		const i32 (&route_rows)[8], const f32 (&route_weights)[8], i32 warp_route, u32 pending, ulonglong2 (&partials)[4], ulonglong2 (&y_words)[8][Y_HALVES],
		i32 lane, i32 warp, i32 token, i32 column, u32 tag)
	{
		u32 spins = 0;
		while (pending != 0u)
		{
			if (++spins == SPIN_LIMIT)
			{
				*error = 1;
				break;
			}
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				if (pending & (0x10000u << i))
				{
					partials[i] = ptx::LoadRelaxedV2(unit_squares + (size_t)warp_route * B_UNITS + lane * 8 + 2 * i);
				}
			}
#pragma unroll
			for (i32 route = 0; route < 8; ++route)
			{
#pragma unroll
				for (i32 h = 0; h < Y_HALVES; ++h)
				{
					if (pending & (1u << (Y_HALVES * route + h)))
					{
						y_words[route][h] = ptx::LoadRelaxedV2(
										  route_out + (size_t)route_rows[route] * HIDDEN_DIM + column + 2 * h);
					}
				}
			}
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				pending &= IsTagged(partials[i], tag) ? ~(0x10000u << i) : ~0u;
			}
#pragma unroll
			for (i32 route = 0; route < 8; ++route)
			{
#pragma unroll
				for (i32 h = 0; h < Y_HALVES; ++h)
				{
					pending &= IsTagged(y_words[route][h], tag) ? ~(1u << (Y_HALVES * route + h)) : ~0u;
				}
			}
		}
		f32 squares = 0.f;
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			squares += __uint_as_float((u32)partials[i].x) + __uint_as_float((u32)partials[i].y);
		}
		squares = ptx::WarpSum(squares);
		if (lane == 0)
		{
			smem.route_squares[warp] = squares;
		}
		ptx::NamedBarrierSync(2, CONSUMER_THREADS);
		float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			if (route_rows[route] >= 0)
			{
				const f32 coef = route_weights[route] * rsqrtf(smem.route_squares[route] * (1.f / HIDDEN_DIM) + 1e-8f);
				{
					acc.x += coef * __uint_as_float((u32)y_words[route][0].x);
					acc.y += coef * __uint_as_float((u32)y_words[route][0].y);
					acc.z += coef * __uint_as_float((u32)y_words[route][1].x);
					acc.w += coef * __uint_as_float((u32)y_words[route][1].y);
				}
			}
		}
		__nv_bfloat162 packed0 = __floats2bfloat162_rn(acc.x, acc.y), packed1 = __floats2bfloat162_rn(acc.z, acc.w);
		{
			uint2 packed;
			packed.x = *reinterpret_cast<u32*>(&packed0);
			packed.y = *reinterpret_cast<u32*>(&packed1);
			*reinterpret_cast<uint2*>(out + (size_t)token * HIDDEN_DIM + column) = packed;
		}
	}
}

'''
    + _MOE_NVFP4_EXPERT_UNIT_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''// moe/nvfp4_expert_static_two_tile.cuh
// StaticTwoTile, the MoE at T 17..32 tokens (PRMT-exact scales, >= 132 SMs; anything
// else runs a stream kernel): one launch on the stream units of
// _expert_layout_stream_state and StaticOneTile's scratch (tagged GEMM2 words,
// moe/nvfp4_expert_tagged_output.cuh).
// It runs in a PDL (programmatic dependent launch) chain.
//
// Operating model
// - Grid: 132 CTAs, one per SM. GEMM2 units wait for other CTAs' GEMM1 units, so all must
//   be co-resident: not requested (no cooperative attribute), relied on with 132 CTAs on
//   >= 132 SMs of an otherwise idle GPU. 384 threads: warps 0..7 consumers (224 registers), warp 8 producer,
//   warps 9 and 11 epilogue (units round-robin: the load of one epilogue warp slows its
//   SMSP's two consumer warps, and each unit waits for its slowest warp), warp 10
//   activation stager (56 registers each). The consumers' and the helpers' paths never
//   merge after the setmaxnreg: ptxas holds code behind a merge to the smaller budget
//   (spills, 2x slower). Same for function calls in this kernel: everything is inlined.
// - Unit = 16 weight rows x K 4096 of one expert; A units (W13, 8 gate + 8 up rows -> 8
//   inter columns), B units (W2, 16 rows). Each expert's route rows are cut into
//   contexts of <= 16 rows, so one decoded unit feeds up to two n-tiles of 8 rows each
//   (ComputeUnit): the rows of a context share one read of the weights.
// - Routing runs in the producer warp alone, before anyone else needs it: lane = token,
//   5 shuffle rounds transpose the local-expert masks into per-expert token bitmaps
//   (expert_tokens), from which everything else follows (a route's row =
//   expert_first_row[e] + tokens of e below it). This is one-shot code from a cold
//   instruction cache on the critical path: every instruction counts.
// - Schedule, static and identical in every CTA: contexts in table order, G2 = the last 1 / 8 (one-tile contexts, see the
//   producer) and G1 = the rest; four segments A(G1), A(G2), B(G1), B(G2), each cut into contiguous per-CTA ranges of equal
//   COST (a two-tile unit weighs W_TWO / 8 of a one-tile one). B(G1) needs all of A(G1), which every CTA finished one
//   whole segment earlier; B(G2) likewise trails A(G2) by the B(G1) segment.
// - Run table: the producer builds segment A(G1) before the first bulk copies (named barrier 1 publishes it), the stager
//   warp the other segments behind them (cold code behind the first DRAM burst takes ~4 us: on the producer it held
//   everyone's start). Nobody reads past run 0 before the table mbarrier (NextRun).
// - Per unit: consumers wait on slot_full[slot], compute, release slot_empty[slot], hand their partials to the epilogue warps through
//   RED_SLOTS smem buffers (no CTA barrier in the unit loop).
// - Activations: the stager's lane 0 bulk-copies a context's rows into one 8-row smem buffer, per n-tile (a two-tile
//   context takes two rounds), behind x_full / x_empty; consumers load them into registers. The GEMM1 -> GEMM2 wait (per
//   context done counter) lives in the stager, off the consumers' path.
// - Epilogue: cross-warp sum, then SwiGLU into inter (A) or (1 + w) x global-scaled rows
//   into route_out plus the per-route sum of squares partial into unit_squares (B), both
//   as tagged words.
// - End: the consumer warps of CTAs 0 .. 4T - 1 poll their token's route_out words and route sums until every one carries this
//   launch's tag or the spin gives up (nvfp4_expert_tagged_output.cuh: SPIN_LIMIT, wrong result, no signal), then write 1024
//   columns of out[token]; every other CTA exits when its units are done.
// - Launch generations: counters[0] counts launches (bumped by the last CTA arriving on counters[1 + parity]; tag = counters[0] + 1); the
//   arrival and done counters come in two copies by generation parity, each launch zeroes the other copy for the next one.
//   Same scratch and protocol as StaticOneTile, so the two may alternate on one state.
//
// Contexts stop at two n-tiles: a third from one read of the weights (17..24 rows)
// measured slower.

namespace expert_static_two_tile
{
	namespace expert_tagged = okc::expert_tagged;
	constexpr i32 TRACE_LANES = 12; // (sizes the trace parameter, empty here)
	using expert_tagged::ERROR_WORD, expert_tagged::EPILOGUE_WARP, expert_tagged::EPILOGUE_WARP2, expert_tagged::GRID, expert_tagged::InitUnitBarriers, expert_tagged::IssueUnit;
	using expert_tagged::LoadConstants, expert_tagged::MAX_RUNS, expert_tagged::MAX_CTX, expert_tagged::MAX_TOKENS, expert_tagged::CONSUMERS, expert_tagged::RED_SLOTS,
		expert_tagged::SLOTS;
	using expert_tagged::PollAndStoreOutput, expert_tagged::PRODUCER_WARP, expert_tagged::Run, expert_tagged::Addr, expert_tagged::SpinUntilCounterReaches,
		expert_tagged::StoreTagged;
	using expert_tagged::A_UNITS, expert_tagged::B_UNITS, expert_tagged::X_ROW_BYTES, expert_tagged::X_STAGE_BYTES, expert_tagged::STAGER_WARP;
	using okc::TWO62;
	// a two-tile unit's cost per phase, eighths of a one-tile unit's (fitted: the neighbouring pairs tried ran slower)
	constexpr i32 TWO_TILE_COST_A = 12, TWO_TILE_COST_B = 10;
	constexpr i32 G1_NUM = 7, G1_DEN = 8; // G1's share of the contexts
	constexpr i32 EPILOGUE_WARPS = 2; // epilogue warps (units round-robin), on SMSPs 1 and 3 (their load slows that SMSP's consumer warps)
	constexpr i32 THREADS = (CONSUMERS + 4) * 32;
	constexpr i32 Y_HALVES = 2; // ulonglong2 y loads per route: four words, 4 FP32 values

	struct Params
	{
		const f32* scale_w13;
		const f32* scale_w2;
		const __nv_bfloat16* norm_weight;
		const u8* w13;
		const u8* w2;
		const __nv_bfloat16* x;
		const i32* topk_ids;
		const f32* topk_w;
		i32 tokens;
		u32 zero;
		i32* counters; // [0] launch generation, [1 + parity] grid barrier, [ERROR_WORD], [8 + MAX_CTX parity + j] done counters
		u64* unit_squares; // [route row][B unit] tagged partial sums of squares
		__nv_bfloat16* inter;
		u64* route_out; // [route row][HIDDEN_DIM] tagged GEMM2 outputs
		__nv_bfloat16* out;
	};

	struct Smem
	{
		float4 partials[RED_SLOTS][CONSUMERS][MAX_TILES][32];
		u64 slot_full[SLOTS], slot_empty[SLOTS], red_full[RED_SLOTS], red_empty[RED_SLOTS], x_full, x_empty, table;
		__align__(16) __nv_bfloat16 norm_weight[HIDDEN_DIM];
		f32 scale_w13[32], scale_w2[32];
		Run runs[MAX_RUNS];
		i32 num_runs, preissued, num_ctx;
		i32 ctx_expert[MAX_CTX], ctx_rows[MAX_CTX], ctx_first_row[MAX_CTX]; // per context: local expert, route rows (<= 16), first route row
		u32 expert_tokens[32];                                // per local expert: its tokens (a route's row: expert_first_row + tokens below it)
		i32 expert_first_row[32];                                // per local expert: first route row
		f32 route_squares[CONSUMERS];
	};

	extern __shared__ __align__(128) u8 smem_raw[];

	__device__ __forceinline__ i32 G1Ctx(i32 num_ctx)
	{
		return num_ctx <= 1 ? num_ctx : max(1, (G1_NUM * num_ctx) / G1_DEN);
	}

	// CTA c's unit sequence as runs: unit u of context j belongs to CTA c iff ceil(c C / G) <= its cost position
	// < ceil((c + 1) C / G) in its segment's cost axis, so the CTAs partition every segment exactly. One thread.
	__device__ __forceinline__ i32 BuildRuns(i32 num_ctx, i32 cta, Run* runs, const i32* ctx_rows, i32 first_segment, i32 end_segment, i32 num_runs)
	{
		const i32 k = G1Ctx(num_ctx);
#pragma unroll 1
		for (i32 segment = first_segment; segment < end_segment; ++segment)
		{
			const i32 phase = segment >> 1;
			const i32 first_ctx = (segment & 1) ? k : 0, end_ctx = (segment & 1) ? num_ctx : k;
			const i32 units_log2 = phase ? 8 : 9; // log2 of the units per context
			const i32 tile_cost = phase ? TWO_TILE_COST_B : TWO_TILE_COST_A;
			i32 total = 0;
#pragma unroll 1
			for (i32 j = first_ctx; j < end_ctx; ++j)
			{
				total += (ctx_rows[j] > 8 ? tile_cost : 8) << units_log2;
			}
			const i32 lo = (cta * total + GRID - 1) / GRID, hi = ((cta + 1) * total + GRID - 1) / GRID;
			i32 cost_sum = 0;
#pragma unroll 1
			for (i32 j = first_ctx; j < end_ctx; ++j)
			{
				const bool two = ctx_rows[j] > 8;
				const i32 context_cost = two ? tile_cost : 8, cost = context_cost << units_log2, end = cost_sum + cost;
				if (cost_sum < hi && end > lo)
				{
					const i32 cut_begin = max(lo - cost_sum, 0), cut_end = min(hi - cost_sum, cost);
					const i32 unit0 = two ? (cut_begin + tile_cost - 1) / tile_cost : (cut_begin + 7) >> 3;
					const i32 end_unit = two ? (cut_end + tile_cost - 1) / tile_cost : (cut_end + 7) >> 3;
					if (end_unit > unit0)
					{
						runs[num_runs] = Run{ (i16)phase, (i16)j, (i16)unit0, (i16)(end_unit - unit0) };
						++num_runs;
					}
				}
				cost_sum = end;
			}
		}
		return num_runs;
	}

	// run r of this CTA, false past the last one. Named barrier 1 publishes only segment A(G1)'s runs; the stager warp
	// finishes the table behind the first units (cold code behind the first DRAM burst: ~4 us), which nobody may wait
	// for before the end of run 0.
	__device__ __forceinline__ bool NextRun(Smem& smem, i32 run_id)
	{
		if (run_id == 1)
		{
			ptx::MbarWaitSpin(Addr(&smem.table), 0u);
		}
		return run_id < *reinterpret_cast<volatile i32*>(&smem.num_runs);
	}

	// one run on TILES n-tiles: a loop per TILES, nothing of the second n-tile is live in the one-tile loop (with one loop and
	// a branch per unit, ptxas's allocation for the two-tile path slows every one-tile unit)
	template<i32 TILES>
	__device__ __forceinline__ void RunTiles(
		Smem& smem, const Run run, i32 rows, u8* ring, const u8* x_stage, u32 k16, i32& seq, i32& x_round, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		const i32 lane_row = lane >> 2, block = lane & 3;
		u32 B[MAX_TILES][8][8];
		f32 acc[MAX_TILES][4];
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
		{
			ptx::MbarWaitSpin(Addr(&smem.x_full), (u32)(x_round & 1));
			const bool valid = tile * 8 + lane_row < rows;
			const u8* x_row = x_stage + lane_row * X_ROW_BYTES + (warp * 512 + 16 * block) * 2;
#pragma unroll
			for (i32 c = 0; c < 8; ++c)
			{
				uint4 words0 = make_uint4(0u, 0u, 0u, 0u), words1 = words0;
				if (valid)
				{
					words0 = *reinterpret_cast<const uint4*>(x_row + c * 128);
					words1 = *reinterpret_cast<const uint4*>(x_row + c * 128 + 16);
				}
				B[tile][c][0] = words0.x;
				B[tile][c][1] = words0.y;
				B[tile][c][2] = words0.z;
				B[tile][c][3] = words0.w;
				B[tile][c][4] = words1.x;
				B[tile][c][5] = words1.y;
				B[tile][c][6] = words1.z;
				B[tile][c][7] = words1.w;
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(&smem.x_empty));
			}
			++x_round;
		}
#pragma unroll 1
		for (i32 i = 0; i < run.units; ++i, ++seq)
		{
			const i32 ring_slot = seq % SLOTS;
			ptx::MbarWaitSpin(Addr(smem.slot_full + ring_slot), (u32)((seq / SLOTS) & 1));
			ComputeUnit<TILES, false>(ring + ring_slot * UNIT_BYTES, warp, lane, k16, B, acc);
			ptx::FenceProxyAsync(); // write-after-read vs the next bulk copy into this slot
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(smem.slot_empty + ring_slot));
			}
			const i32 red_slot = seq % RED_SLOTS;
			if (seq >= RED_SLOTS)
			{
				ptx::MbarWaitSpin(Addr(smem.red_empty + red_slot), (u32)(((seq / RED_SLOTS) - 1) & 1));
			}
			smem.partials[red_slot][warp][0][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
			if constexpr (TILES > 1)
			{
				smem.partials[red_slot][warp][1][lane] = make_float4(acc[TILES - 1][0], acc[TILES - 1][1], acc[TILES - 1][2], acc[TILES - 1][3]);
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(smem.red_full + red_slot));
			}
		}
	}

	__device__ __forceinline__ void Consumers(
		const Params& params, Smem& smem, u8* ring, const u8* x_stage, okc::TraceRef<TRACE_LANES> trace)
	{
		const u32 k16 = 16u + params.zero;
		i32 seq = 0, x_round = 0;
#pragma unroll 1
		for (i32 run_id = 0; NextRun(smem, run_id); ++run_id)
		{
			const Run run = smem.runs[run_id];
			const i32 rows = smem.ctx_rows[run.ctx];
			if (rows > 8)
			{
				RunTiles<2>(smem, run, rows, ring, x_stage, k16, seq, x_round, OKC_TRACE_REF());
			}
			else
			{
				RunTiles<1>(smem, run, rows, ring, x_stage, k16, seq, x_round, OKC_TRACE_REF());
			}
		}
	}

	// the producer warp: routing -> the context table -> this CTA's runs -> the first n-tile of run 0's rows and the
	// first SLOTS units at once (rows first: the SM's bulk copies land in issue order, and the consumers need both) ->
	// named barrier 1 publishes the tables -> lane 0 streams the rest of the units
	__device__ __forceinline__ void Producer(
		const Params& params, Smem& smem, u8* ring, u8* x_stage, i32 cta, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31;
		// routing: lane = token: its local-expert mask, transposed into per-expert token bitmaps (lane = expert) by
		// recursive off-diagonal block swaps: 5 shuffle rounds, the cold prologue is the cost here
		u32 mask = 0;
		if (lane < params.tokens)
		{
			const int4* ids_ptr = reinterpret_cast<const int4*>(params.topk_ids + (size_t)lane * 8);
			const int4 ids_low = __ldg(ids_ptr), ids_high = __ldg(ids_ptr + 1);
			const i32 route_ids[8] = { ids_low.x, ids_low.y, ids_low.z, ids_low.w, ids_high.x, ids_high.y, ids_high.z, ids_high.w };
#pragma unroll
			for (i32 k = 0; k < 8; ++k)
			{
				if ((u32)route_ids[k] < 32u)
				{
					mask |= 1u << route_ids[k];
				}
			}
		}
		const u32 mine = ptx::WarpBitTranspose(mask, lane);
		smem.expert_tokens[lane] = mine;
		// the context table: expert = lane owns contexts [first_ctx, first_ctx + lane_ctx) over its route rows [first_row, first_row + ctx_rows), 16
		// rows per context. Experts ascending, except that the last G2 size one-tile experts go behind everything: every
		// CTA reloads G2's rows for very few units, two rounds at a two-tile context. One packed scan: contexts (front,
		// back), rows. (T <= 32: lane_ctx <= 2.)
		const i32 rows = __popc(mine);
		const i32 lane_ctx = (rows + 15) >> 4;
		const u32 present = __ballot_sync(0xffffffffu, rows > 0), small = __ballot_sync(0xffffffffu, rows > 0 && rows <= 8);
		const i32 num_ctx = __popc(present) + __popc(__ballot_sync(0xffffffffu, rows > 16)); // contexts
		u32 back = small;
#pragma unroll 1
		for (i32 i = __popc(small) - (num_ctx - G1Ctx(num_ctx)); i > 0; --i)
		{
			back &= back - 1u; // keep the G2 size highest one-tile experts
		}
		const bool is_back = (back >> lane) & 1u;
		const i32 scan = ptx::LanePrefixSum((is_back ? lane_ctx << 8 : lane_ctx) | (rows << 16), lane);
		const i32 front_total = __shfl_sync(0xffffffffu, scan, 31) & 255;
		const i32 first_ctx = (is_back ? front_total + ((scan >> 8) & 255) : scan & 255) - lane_ctx, first_row = (scan >> 16) - rows;
		smem.expert_first_row[lane] = first_row;
#pragma unroll 1
		for (i32 part = 0; part < lane_ctx; ++part)
		{
			smem.ctx_expert[first_ctx + part] = lane;
			smem.ctx_rows[first_ctx + part] = min(16, rows - 16 * part);
			smem.ctx_first_row[first_ctx + part] = first_row + 16 * part;
		}
		__syncwarp();
		if (lane == 0)
		{ // segment A(G1) only: the rest of the table overlaps the first units' DRAM trip
			smem.num_runs = BuildRuns(num_ctx, cta, smem.runs, smem.ctx_rows, 0, 1, 0);
		}
		__syncwarp();
		const i32 run0_ctx = num_ctx ? smem.runs[0].ctx : 0;
		const i32 run0_expert = num_ctx ? smem.ctx_expert[run0_ctx] : -2;
		const i32 run0_part = num_ctx ? run0_ctx - __shfl_sync(0xffffffffu, first_ctx, run0_expert & 31) : 0;
		u32 run0_tokens = __shfl_sync(0xffffffffu, mine, run0_expert & 31); // tokens routed to run0_expert
		if (lane == 0)
		{
			smem.preissued = 0;
			if (num_ctx)
			{
#pragma unroll 1
				for (i32 i = 0; i < 16 * run0_part; ++i)
				{
					run0_tokens &= run0_tokens - 1u;
				}
				u32 left = run0_tokens, keep = 0;
#pragma unroll 1
				for (i32 row = 0; row < 8 && left; ++row, left &= left - 1u)
				{
					keep |= left & (0u - left);
				}
				ptx::MbarArriveExpectTx(Addr(&smem.x_full), (u32)__popc(keep) * 8192u);
#pragma unroll 1
				for (i32 row = 0; keep; ++row, keep &= keep - 1)
				{
					ptx::BulkLoad(Addr(x_stage + row * X_ROW_BYTES), params.x + (size_t)(__ffs(keep) - 1) * HIDDEN_DIM, 8192u, Addr(&smem.x_full));
				}
				const Run run0 = smem.runs[0];
				const i32 preissued = min((i32)run0.units, SLOTS);
				for (i32 i = 0; i < preissued; ++i)
				{
					IssueUnit<UNIT_BYTES>(ring, smem, i, params.w13 + ((size_t)smem.ctx_expert[run0.ctx] * A_UNITS + run0.unit0 + i) * UNIT_BYTES);
				}
				smem.preissued = preissued;
				smem.num_ctx = num_ctx;
			}
		}
		__syncwarp();
		ptx::NamedBarrierArrive(1, THREADS);
		if (lane != 0)
		{
			return;
		}
		const i32 preissued = smem.preissued;
		i32 seq = 0;
#pragma unroll 1
		for (i32 run_id = 0; NextRun(smem, run_id); ++run_id)
		{
			const Run run = smem.runs[run_id];
			const u8* src =
				(run.phase ? params.w2 + (size_t)smem.ctx_expert[run.ctx] * B_UNITS * UNIT_BYTES : params.w13 + (size_t)smem.ctx_expert[run.ctx] * A_UNITS * UNIT_BYTES)
				+ (size_t)run.unit0 * UNIT_BYTES;
#pragma unroll 1
			for (i32 i = 0; i < run.units; ++i, ++seq, src += UNIT_BYTES)
			{
				if (seq < preissued)
				{
					continue;
				}
				if (seq >= SLOTS)
				{
					ptx::MbarWaitSpin(Addr(smem.slot_empty + seq % SLOTS), (u32)(((seq / SLOTS) - 1) & 1));
				}
				IssueUnit<UNIT_BYTES>(ring, smem, seq, src);
			}
		}
	}

	// activation stager (lane 0): every n-tile round of every run but the first (the producer stages it), once every
	// consumer warp copied the previous round into registers: the round's rows (A: x rows; B: inter rows, once the
	// context's GEMM1 is complete) by 8 KB bulk copies into the one staging buffer.
	__device__ __forceinline__ void Stager(const Params& params, Smem& smem, u8* x_stage, i32 parity, i32 cta, okc::TraceRef<TRACE_LANES> trace)
	{
		if (smem.num_runs > 0)
		{
			const i32 num_runs = BuildRuns(smem.num_ctx, cta, smem.runs, smem.ctx_rows, 1, 4, smem.num_runs);
			*reinterpret_cast<volatile i32*>(&smem.num_runs) = num_runs;
		}
		__threadfence_block();
		ptx::MbarArrive(Addr(&smem.table));
		i32 x_round = 0;
#pragma unroll 1
		for (i32 run_id = 0; NextRun(smem, run_id); ++run_id)
		{
			const Run run = smem.runs[run_id];
			const i32 rows = smem.ctx_rows[run.ctx], first_row = smem.ctx_first_row[run.ctx], expert = smem.ctx_expert[run.ctx];
#pragma unroll 1
			for (i32 tile = 0; tile * 8 < rows; ++tile, ++x_round)
			{
				if (x_round == 0)
				{
					continue;
				}
				ptx::MbarWaitSpin(Addr(&smem.x_empty), (u32)((x_round - 1) & 1));
				if (run.phase && tile == 0)
				{
					SpinUntilCounterReaches(params.counters + 8 + MAX_CTX * parity + run.ctx, A_UNITS, params.counters + ERROR_WORD);
					ptx::FenceProxyAsyncGlobal();
				}
				const i32 round_rows = min(8, rows - 8 * tile);
				ptx::MbarArriveExpectTx(Addr(&smem.x_full), (u32)round_rows * 8192u);
				u32 left = smem.expert_tokens[expert];
				if (!run.phase)
				{
#pragma unroll 1
					for (i32 i = first_row - smem.expert_first_row[expert] + tile * 8; i > 0; --i)
					{
						left &= left - 1u;
					}
				}
#pragma unroll 1
				for (i32 stage_row = 0; stage_row < round_rows; ++stage_row, left &= left - 1u)
				{
					const __nv_bfloat16* src =
						run.phase ? params.inter + (size_t)(first_row + tile * 8 + stage_row) * HIDDEN_DIM : params.x + (size_t)(__ffs(left) - 1) * HIDDEN_DIM;
					ptx::BulkLoad(Addr(x_stage + stage_row * X_ROW_BYTES), src, 8192u, Addr(&smem.x_full));
				}
			}
		}
	}

	__device__ __forceinline__ void Epilogue(
		const Params& params, Smem& smem, u32 tag, i32 parity, i32 epilogue_warp, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31, lane_row = lane >> 2, block = lane & 3;
		i32 seq = 0;
#pragma unroll 1
		for (i32 run_id = 0; NextRun(smem, run_id); ++run_id)
		{
			const Run run = smem.runs[run_id];
			const i32 expert = smem.ctx_expert[run.ctx], rows = smem.ctx_rows[run.ctx], first_row = smem.ctx_first_row[run.ctx];
			const i32 tiles = (rows + 7) >> 3;
			const f32 scale = (run.phase ? smem.scale_w2[expert] : smem.scale_w13[expert]) * TWO62;
			i32 mine = 0;
#pragma unroll 1
			for (i32 i = 0; i < run.units; ++i, ++seq)
			{
				if (seq % EPILOGUE_WARPS != epilogue_warp)
				{
					continue;
				}
				++mine;
				const i32 unit = run.unit0 + i;
				const i32 red_slot = seq % RED_SLOTS;
				ptx::MbarWaitSpin(Addr(smem.red_full + red_slot), (u32)((seq / RED_SLOTS) & 1));
				float4 sums[MAX_TILES];
#pragma unroll
				for (i32 tile = 0; tile < MAX_TILES; ++tile)
				{
					sums[tile] = make_float4(0.f, 0.f, 0.f, 0.f);
					if (tile < tiles)
					{
#pragma unroll
						for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
						{
							const float4 partial = smem.partials[red_slot][src_warp][tile][lane];
							sums[tile].x += partial.x;
							sums[tile].y += partial.y;
							sums[tile].z += partial.z;
							sums[tile].w += partial.w;
						}
					}
				}
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(Addr(smem.red_empty + red_slot));
				}
				// sums[n]: (row g, token 8 n + 2t), (row g, 8 n + 2t + 1), (row g + 8, 8 n + 2t), (row g + 8, 8 n + 2t + 1)
				if (!run.phase)
				{
#pragma unroll
					for (i32 tile = 0; tile < MAX_TILES; ++tile)
					{
						if (tile < tiles)
						{
#pragma unroll
							for (i32 h = 0; h < 2; ++h)
							{
								const i32 token = 8 * tile + 2 * block + h;
								if (token < rows)
								{
									const f32 gate = (h ? sums[tile].y : sums[tile].x) * scale, up = (h ? sums[tile].w : sums[tile].z) * scale;
									const __nv_bfloat16 swiglu = __float2bfloat16(okc::SwiGlu(gate, up));
									ptx::StoreHint(reinterpret_cast<u16*>(params.inter + (size_t)(first_row + token) * HIDDEN_DIM + unit * 8 + lane_row),
										*reinterpret_cast<const u16*>(&swiglu), ptx::L2_POLICY_EVICT_LAST);
								}
							}
						}
					}
				}
				else
				{
					const i32 column = unit * 16 + lane_row;
					const f32 norm_low = 1.f + __bfloat162float(smem.norm_weight[column]), norm_high = 1.f + __bfloat162float(smem.norm_weight[column + 8]);
#pragma unroll
					for (i32 tile = 0; tile < MAX_TILES; ++tile)
					{
						if (tile < tiles)
						{
#pragma unroll
							for (i32 h = 0; h < 2; ++h)
							{
								const i32 token = 8 * tile + 2 * block + h;
								const f32 value0 = (h ? sums[tile].y : sums[tile].x) * scale * norm_low, value1 = (h ? sums[tile].w : sums[tile].z) * scale * norm_high;
								f32 squares = value0 * value0 + value1 * value1;
								if (token < rows)
								{
									StoreTagged(params.route_out + (size_t)(first_row + token) * HIDDEN_DIM + column, value0, tag);
									StoreTagged(params.route_out + (size_t)(first_row + token) * HIDDEN_DIM + column + 8, value1, tag);
								}
								squares = okc::SumOverRowGroups(squares);
								if (lane_row == 0 && token < rows)
								{
									StoreTagged(params.unit_squares + (size_t)(first_row + token) * B_UNITS + unit, squares, tag);
								}
							}
						}
					}
				}
			}
			if (!run.phase)
			{ // this run's inter columns are stored: credit them to the context's done counter
				__threadfence();
				__syncwarp();
				if (lane == 0 && mine > 0)
				{
					atomicAdd(params.counters + 8 + MAX_CTX * parity + run.ctx, mine);
				}
			}
		}
		if (epilogue_warp == 0 && lane == 0)
		{ // the launch generation advances once every CTA arrived (all of them read it at entry)
			const i32 old = atomicAdd(params.counters + 1 + parity, 1);
			if (old == GRID - 1)
			{
				atomicAdd(params.counters, 1);
			}
		}
	}

	// the final pass of the output CTA c
	__device__ __forceinline__ void WriteOutputs(
		const u64* unit_squares, const u64* route_out, const i32* topk_ids, const f32* topk_w, __nv_bfloat16* out, i32* error, Smem& smem, i32 cta, u32 tag)
	{
		const i32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
		const i32 token = cta >> 2, column = (cta & 3) * 1024 + tid * 4;
		i32 route_rows[8];
		f32 route_weights[8];
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			route_rows[route] = __ldcg(topk_ids + token * 8 + route);
			route_weights[route] = __ldcg(topk_w + token * 8 + route);
		}
		const u32 below = (1u << token) - 1u;
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			const i32 expert = route_rows[route];
			route_rows[route] = (u32)expert < 32u ? smem.expert_first_row[expert & 31] + __popc(smem.expert_tokens[expert & 31] & below) : -1;
		}
		const i32 warp_route = route_rows[warp];
		ulonglong2 partials[4], y_words[8][Y_HALVES];
		// pending items: bits 0..15 = (route s, half h) of the y values, 16..19 = the sum-of-squares partials
		u32 pending = warp_route >= 0 ? 0xF0000u : 0u;
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			pending |= route_rows[route] >= 0 ? ((1u << Y_HALVES) - 1u) << (Y_HALVES * route) : 0u;
#pragma unroll
			for (i32 h = 0; h < Y_HALVES; ++h)
			{
				y_words[route][h] = ulonglong2{ 0ull, 0ull };
			}
		}
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			partials[i] = ulonglong2{ 0ull, 0ull };
		}
		PollAndStoreOutput<Y_HALVES>(unit_squares, route_out, out, error, smem, route_rows, route_weights, warp_route, pending, partials, y_words, lane, warp, token, column, tag);
	}

	// The epilogue constants run before griddepcontrol.wait, under the predecessor.
	__global__ void __launch_bounds__(THREADS, 1) ExpertStaticTwoTileKernel(const __grid_constant__ Params params)
	{
		Smem& smem = *reinterpret_cast<Smem*>(smem_raw + SLOTS * UNIT_BYTES + X_STAGE_BYTES);
		u8* ring = smem_raw;
		u8* x_stage = smem_raw + SLOTS * UNIT_BYTES;
		const i32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
		// before griddepcontrol.wait: barriers, the generation, the next launch's counters
		const i32 generation = *reinterpret_cast<volatile const i32*>(params.counters);
		const i32 parity = generation & 1;
		const u32 tag = (u32)generation + 1u;
		if (tid == 0)
		{
			InitUnitBarriers(smem);
			ptx::MbarInit(Addr(&smem.table), 1);
			ptx::FenceMbarrierInit();
		}
		if (cta == 0 && warp == 1)
		{
			params.counters[8 + MAX_CTX * (parity ^ 1) + lane] = 0;
			params.counters[8 + MAX_CTX * (parity ^ 1) + 32 + lane] = 0;
			if (lane == 0)
			{
				params.counters[1 + (parity ^ 1)] = 0;
			}
		}
		if (warp == EPILOGUE_WARP)
		{
			LoadConstants(params, smem, lane);
		}
		__syncthreads();
		// the consumers' and the helpers' paths never merge: ptxas would hold the code behind a merge to the smaller
		// register budget (spills, 2x slower)
		if (warp < PRODUCER_WARP)
		{
			ptx::SetMaxNRegInc<224>();
			ptx::PdlWait();
			ptx::PdlLaunchDependents();
			ptx::NamedBarrierSync(1, THREADS);
			Consumers(params, smem, ring, x_stage, OKC_TRACE_REF());
			if (cta >= params.tokens * 4)
			{
				return;
			}
			WriteOutputs(params.unit_squares, params.route_out, params.topk_ids, params.topk_w, params.out, params.counters + ERROR_WORD, smem, cta, tag);
			return;
		}
		ptx::SetMaxNRegDec<56>();
		ptx::PdlWait();
		ptx::PdlLaunchDependents();
		if (warp == PRODUCER_WARP)
		{
			Producer(params, smem, ring, x_stage, cta, OKC_TRACE_REF());
			return;
		}
		if (warp == EPILOGUE_WARP)
		{
			ptx::NamedBarrierSync(1, THREADS);
			Epilogue(params, smem, tag, parity, 0, OKC_TRACE_REF());
			return;
		}
		ptx::NamedBarrierSync(1, THREADS);
		if (warp == EPILOGUE_WARP2)
		{
			Epilogue(params, smem, tag, parity, 1, OKC_TRACE_REF());
			return;
		}
		if (lane == 0)
		{
			Stager(params, smem, x_stage, parity, cta, OKC_TRACE_REF());
		}
	}

	constexpr size_t SMEM_BYTES = SLOTS * (size_t)UNIT_BYTES + X_STAGE_BYTES + sizeof(Smem);
} // namespace expert_static_two_tile

// moe/nvfp4_expert_static_one_tile.cuh
// StaticOneTile, the MoE at T <= 16 tokens (top-8 of 256 experts, 32 local, NVFP4
// weights, BF16 activations, SwiGLU, post-expert RMSNorm and weighted sum): one
// launch on the stream units of _expert_layout_stream_state and the scratch of
// _expert_layout_static_scratch.
// It runs in a PDL (programmatic dependent launch) chain.
// T 17..32 run StaticTwoTile on the same units and scratch.
//
// Operating model
// - Grid: 132 CTAs, one per SM. GEMM2 units wait for other CTAs' GEMM1 units, so all
//   must be co-resident: not requested (no cooperative attribute), relied on with 132
//   CTAs on >= 132 SMs of an otherwise idle GPU. 352 threads: 8 consumer warps, 1 producer warp (lane 0 issues
//   one 36,864 B bulk copy per unit into an SLOTS-slot ring), 1 epilogue warp, 1
//   activation stager warp.
// - Unit = 16 weight rows x K 4096 of one expert (16 stage chunks of 256 K: 2048 B
//   codes + 256 B E4M3 scales). A units: W13 (8 gate + the matching 8 up rows -> 8
//   inter columns), 512 per expert. B units: W2 (16 output rows), 256 per expert.
// - Context: at most 8 of an expert's route rows (an expert with 9..16 tokens runs
//   its units once per context), so a unit is one n-tile, the 8 activation rows of an
//   m16n8k16 mma.sync step. Consumer warp w multiplies its 512-K slice (stage chunks
//   2 w and 2 w + 1) with the context's activations held in registers (x rows for A,
//   inter rows for B; reloaded on a context switch).
// - Schedule, static and identical in every CTA: contexts in table order (experts
//   ascending), split into G1 = the first 2 / 3 (G1Ctx) and G2 = the rest; four
//   segments A(G1), A(G2), B(G1), B(G2), each split over all CTAs in contiguous ranges
//   (the +1 remainders rotate over the CTAs from segment to segment, so every CTA's
//   total is within one unit of the mean). B(G1) needs all of A(G1), which every CTA
//   finished one whole segment earlier; B(G2) likewise trails A(G2) by the B(G1)
//   segment: the GEMM1 -> GEMM2 dependency (per-context done counters) is normally met
//   before it is checked.
// - Per unit: consumers wait on slot_full[slot], compute, release slot_empty[slot]
//   (fence.proxy.async first: the next bulk copy overwrites what they read), hand
//   their partials to the epilogue warp through RED_SLOTS shared-memory buffers
//   (red_full: one arrival per consumer warp; red_empty: the epilogue warp's release).
//   No CTA-wide barrier in the unit loop.
// - Activations: the stager's lane 0 bulk-copies each run's rows into one 8-row
//   buffer behind x_full / x_empty, off the consumers' path; the producer stages run 0.
// - Epilogue warp: cross-warp sum (warp order 0..7), then SwiGLU into inter (A) or
//   (1 + w) x global-scaled rows into route_out plus the unit's per-route sum of squares
//   into unit_squares (B), both as tagged words (moe/nvfp4_expert_tagged_output.cuh).
//   After the last A unit of a run it publishes the run's units on the context's done
//   counter.
// - End: the consumer warps of CTAs 0 .. 4T - 1 poll their token's route_out words and
//   route sums until every one carries this launch's tag, then write out[token,
//   1024-column segment]; every other CTA exits when its units are done.
// - Bounded spins (the stager's done-counter wait, the final's tag polls) set
//   counters[ERROR_WORD] on timeout and go on: the result is then wrong, and nothing
//   reads the word, so nothing reports it. The mbarrier waits are unbounded.
// - Launch generations: counters[0] counts launches (bumped by the last CTA arriving
//   on counters[1 + parity]; the tag is counters[0] + 1); the arrival and done counters
//   come in two copies by generation parity, and each launch zeroes the other copy for
//   the next one. Every earlier launch on this scratch is complete when this one
//   starts, so the counters may be read and zeroed before griddepcontrol.wait.
// - Scales use the PRMT scale build, one byte permute + one IMAD from an E4M3 byte to a
//   BF16 value: exact only for positive normal E4M3 bytes (the host checks; otherwise
//   the caller runs the stream kernel).
// - Packed scales (_expert_layout_static_packed_units): each warp's 16 scale bytes per lane are 5-bit
//   offsets from the warp slice's smallest byte, 3.8% fewer bytes per unit. The bulk
//   copies are what bound this kernel (at 8 tokens, consumers doing no math at all save
//   2.3 of 97 us, a unit 5.6% smaller saves 1.9 us) and the extra op per scale costs nothing.
// - Two-tile contexts: at T 9..16 an expert is
//   one context of <= 16 route rows, one read of the weights feeds up to two n-tiles
//   (RunTiles<2>), a stage of rows per n-tile through the staging buffer. Per-CTA ranges
//   are cut by cost (BuildRunsByCost), the +1 remainders rotating as in Share. Builds
//   for T <= 8 keep the one-tile code.

namespace expert_static_one_tile
{
	namespace ptx = okc::ptx;

	constexpr i32 TRACE_LANES = 12; // (one per warp; it sizes okc::TraceRef, an empty type here)
	using namespace okc::expert_tagged;
	using okc::TWO62;
	using okc::expert_tagged::HIDDEN_DIM; // (hides the stream unit engine's, when StaticTwoTile shares the translation unit)
	constexpr i32 THREADS = (CONSUMERS + 3) * 32;
	constexpr i32 UNIT_BYTES = 35456, WARP_SLICE_BYTES = 4432; // packed unit: per warp 4096 B codes, 256 B + 64 B packed scales, 16 B base
	// each expert's route rows (token order) are cut into contexts of <= 8 rows, so every unit is one m16n8k16 n-tile (an
	// expert with 9..16 tokens runs its units once per context). MAX_TOKENS: the capacity of the tables and of the scratch
	// shared with StaticTwoTile; launches run at most 16 tokens.
	constexpr i32 MAX_ROWS = MAX_TOKENS * 8; // route rows
	// T 9..16 (ROUTES 4): every expert is one context of <= 16 route rows, one read of the weights feeds up to two n-tiles
	template<i32 ROUTES>
	inline constexpr i32 BUILD_TILES = ROUTES == 4 ? 2 : 1;
	constexpr i32 TWO_TILE_COST_A = 12, TWO_TILE_COST_B = 10; // a two-tile unit's cost per phase, eighths of a one-tile unit's
	// two-tile builds: consumers on 224 registers, helpers on 56, 12 warps. An SMSP's register budget is its warp slots x the
	// launch's per-warp registers and an empty slot keeps its share (with 11 warps setmaxnreg.inc hangs: SMSP 3 has no helper
	// to give registers back), so the 12th warp only gives its registers back.
	template<i32 ROUTES>
	inline constexpr bool SPLIT = BUILD_TILES<ROUTES> == 2;
	template<i32 ROUTES>
	inline constexpr i32 LAUNCH_THREADS = SPLIT<ROUTES> ? THREADS + 32 : THREADS;
	constexpr i32 PARTIALS2_BYTES = RED_SLOTS * CONSUMERS * 32 * 16; // the second n-tile's partials, behind Smem

	struct Params
	{
		const f32* scale_w13;
		const f32* scale_w2;
		const __nv_bfloat16* norm_weight;
		const u8* w13;
		const u8* w2;
		const __nv_bfloat16* x;
		const i32* topk_ids;
		const f32* topk_w;
		i32 tokens;
		i32 plain_launch; // no PDL predecessor: the stager warp loads the epilogue constants beside the routing (PDL: the epilogue warp, before the wait)
		u32 zero;
		i32* counters; // [0] launch generation, [1 + parity] grid barrier, [ERROR_WORD], [8 + MAX_CTX parity + j] done counters
		u64* unit_squares; // [route row][B unit] tagged partial sums of squares
		__nv_bfloat16* inter;
		u64* route_out; // [route row][HIDDEN_DIM] tagged GEMM2 outputs
		__nv_bfloat16* out;
	};

	struct Smem
	{
		float4 partials[RED_SLOTS][CONSUMERS][32];
		u64 slot_full[SLOTS], slot_empty[SLOTS], red_full[RED_SLOTS], red_empty[RED_SLOTS], x_full, x_empty;
		__nv_bfloat16 norm_weight[HIDDEN_DIM];
		f32 scale_w13[32], scale_w2[32];
		Run runs[MAX_RUNS];
		i32 num_runs, preissued;
		i32 ctx_expert[MAX_CTX], ctx_rows[MAX_CTX], ctx_first_row[MAX_CTX]; // per context: local expert, route rows (<= 8), first route row
		i16 row_to_token[MAX_ROWS];                            // route row -> token
		i16 route_to_row[MAX_ROWS];                            // route (token * 8 + slot) -> route row (-1: not local)
		i32 route_counts[2][32];                             // per-expert route counters (producer, epilogue warp)
		f32 route_squares[CONSUMERS];
	};

	extern __shared__ __align__(128) u8 smem_raw[];

	// scale i of the lane's 80-bit field (word[3] = 0): 5-bit offset -> bf16x2(scale * 2^64); base: that of offset 0 (a warp
	// slice's smallest byte), m16 = 0x00100010 opaque (IMAD, FMA pipe)
	__device__ __forceinline__ u32 PackedScale(const u32 (&word)[4], i32 i, u32 m16, u32 base)
	{
		const i32 bit = 5 * i;
		return (__funnelshift_r(word[bit >> 5], word[(bit >> 5) + 1], bit & 31) & 31u) * m16 + base;
	}

	// the lane's routes lane + 32 k (k < ROUTES: token (lane + 32 k) / 8) as local ids (-1: absent / not local: ids >= 32 or
	// negative are not on this rank), all loads in flight before the first use, and the warp's local expert mask
	template<i32 ROUTES>
	__device__ __forceinline__ void LoadRoutes(const Params& params, i32 lane, i32 (&experts)[ROUTES], u32& mask)
	{
		const i32 num_routes = params.tokens * 8;
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			experts[k] = lane + 32 * k < num_routes ? __ldcg(params.topk_ids + lane + 32 * k) : -1;
		}
		u32 local_mask = 0;
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			experts[k] = (u32)experts[k] < 32u ? experts[k] : -1;
			local_mask |= experts[k] >= 0 ? 1u << experts[k] : 0u;
		}
		mask = __reduce_or_sync(0xffffffffu, local_mask);
	}

	// the warp's routes per local expert (match groups: one shared add per group per k) -> returned for expert = lane
	template<i32 ROUTES>
	__device__ __forceinline__ i32 CountRoutes(const i32 (&experts)[ROUTES], i32 lane, i32* route_counts)
	{
		route_counts[lane] = 0;
		__syncwarp();
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			const u32 peers = __match_any_sync(0xffffffffu, experts[k]);
			if (experts[k] >= 0 && lane == __ffs(peers) - 1)
			{
				route_counts[experts[k]] += __popc(peers);
			}
			__syncwarp();
		}
		return route_counts[lane];
	}

	// cta's contiguous share of a segment: base_share + 1 units for the `extra` CTAs of the cyclic window
	// [rotation, rotation + extra) mod GRID, after which the window moves on
	__device__ __forceinline__ void Share(i32 units, i32 cta, i32& rotation, i32& start, i32& count)
	{
		const i32 base_share = units / GRID, extra = units - base_share * GRID;
		i32 before;
		if (rotation + extra <= GRID)
		{
			before = min(max(cta - rotation, 0), extra);
		}
		else
		{
			before = min(cta, rotation + extra - GRID) + max(cta - rotation, 0);
		}
		const i32 has_extra = (cta - rotation + GRID) % GRID < extra ? 1 : 0;
		start = cta * base_share + before;
		count = base_share + has_extra;
		rotation = (rotation + extra) % GRID;
	}

	// G1 = the first 2 / 3 of the contexts: their B segment then trails A(G2), and B(G2) trails B(G1)
	__device__ __forceinline__ i32 G1Ctx(i32 num_ctx)
	{
		return num_ctx <= 1 ? num_ctx : max(1, (2 * num_ctx) / 3);
	}

	// this CTA's unit sequence as runs (one thread)
	__device__ __noinline__ i32 BuildRuns(i32 num_ctx, i32 cta, Run* runs)
	{
		const i32 k = G1Ctx(num_ctx);
		i32 rotation = 0, num_runs = 0;
#pragma unroll 1
		for (i32 segment = 0; segment < 4; ++segment)
		{
			const i32 phase = segment >> 1;
			const i32 first_ctx = (segment & 1) ? k : 0, seg_ctx = (segment & 1) ? num_ctx - k : k;
			const i32 units_log2 = phase ? 8 : 9; // log2 of the units per expert
			i32 start, count;
			Share(seg_ctx << units_log2, cta, rotation, start, count);
#pragma unroll 1
			while (count > 0)
			{
				const i32 j = start >> units_log2, unit = start & ((1 << units_log2) - 1);
				const i32 run_units = min(count, (1 << units_log2) - unit);
				runs[num_runs] = Run{ (i16)phase, (i16)(first_ctx + j), (i16)unit, (i16)run_units };
				++num_runs;
				start += run_units;
				count -= run_units;
			}
		}
		return num_runs;
	}

	// two-tile builds: segments first_segment .. end_segment - 1 of this CTA's unit sequence, cut into contiguous per-CTA ranges
	// of equal COST (in one-tile units, the +1 remainders rotating as in Share, so a CTA's total stays within about one unit of
	// the mean); a unit belongs to a CTA iff its cost position falls in that CTA's range. One thread.
	__device__ __forceinline__ i32 BuildRunsByCost(i32 num_ctx, i32 cta, Run* runs, const i32* ctx_rows, i32 first_segment, i32 end_segment, i32 num_runs, i32& rotation)
	{
		const i32 k = G1Ctx(num_ctx);
#pragma unroll 1
		for (i32 segment = first_segment; segment < end_segment; ++segment)
		{
			const i32 phase = segment >> 1;
			const i32 first_ctx = (segment & 1) ? k : 0, end_ctx = (segment & 1) ? num_ctx : k;
			const i32 units_log2 = phase ? 8 : 9; // log2 of the units per context
			const i32 tile_cost = phase ? TWO_TILE_COST_B : TWO_TILE_COST_A;
			i32 total = 0;
#pragma unroll 1
			for (i32 j = first_ctx; j < end_ctx; ++j)
			{
				total += (ctx_rows[j] > 8 ? tile_cost : 8) << units_log2;
			}
			i32 start, count;
			Share(total >> 3, cta, rotation, start, count);
			const i32 lo = start << 3, hi = (start + count) << 3;
			i32 cost_sum = 0;
#pragma unroll 1
			for (i32 j = first_ctx; j < end_ctx; ++j)
			{
				const bool two = ctx_rows[j] > 8;
				const i32 context_cost = two ? tile_cost : 8, cost = context_cost << units_log2, end = cost_sum + cost;
				if (cost_sum < hi && end > lo)
				{
					const i32 cut_begin = max(lo - cost_sum, 0), cut_end = min(hi - cost_sum, cost);
					const i32 unit0 = two ? (cut_begin + tile_cost - 1) / tile_cost : (cut_begin + 7) >> 3;
					const i32 end_unit = two ? (cut_end + tile_cost - 1) / tile_cost : (cut_end + 7) >> 3;
					if (end_unit > unit0)
					{
						runs[num_runs] = Run{ (i16)phase, (i16)j, (i16)unit0, (i16)(end_unit - unit0) };
						++num_runs;
					}
				}
				cost_sum = end;
			}
		}
		return num_runs;
	}

	__device__ __forceinline__ void Consumers(const Params& params, Smem& smem, u8* ring, const u8* x_stage, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		const u32 m16 = 0x00100010u + params.zero;
		uint4 x[16]; // this run's activations
		i32 seq = 0;
		const i32 num_runs = smem.num_runs;
#pragma unroll 1
		for (i32 run_id = 0; run_id < num_runs; ++run_id)
		{
			const Run run = smem.runs[run_id];
// this run's rows from the stager (rows g >= ctx_rows are zero), then the buffer goes back to it
			ptx::MbarWaitSpin(Addr(&smem.x_full), (u32)(run_id & 1));
			{
				const i32 lane_row = lane >> 2, block = lane & 3;
				if (lane_row < smem.ctx_rows[run.ctx])
				{
					const u8* x_base = x_stage + lane_row * X_ROW_BYTES + (warp * 512 + 16 * block) * 2;
#pragma unroll
					for (i32 c = 0; c < 8; ++c)
					{
						x[2 * c] = *reinterpret_cast<const uint4*>(x_base + c * 128);
						x[2 * c + 1] = *reinterpret_cast<const uint4*>(x_base + c * 128 + 16);
					}
				}
				else
				{
#pragma unroll
					for (i32 c = 0; c < 16; ++c)
					{
						x[c] = make_uint4(0u, 0u, 0u, 0u);
					}
				}
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(&smem.x_empty));
			}
#pragma unroll 1
			for (i32 i = 0; i < run.units; ++i, ++seq)
			{
				const i32 ring_slot = seq % SLOTS;
				ptx::MbarWaitSpin(Addr(smem.slot_full + ring_slot), (u32)((seq / SLOTS) & 1));
				const u8* slot = ring + ring_slot * UNIT_BYTES;
				const u8* warp_slice = slot + warp * WARP_SLICE_BYTES;
				const uint2 low_scales = *reinterpret_cast<const uint2*>(warp_slice + 4096 + lane * 8);
				const u32 scale_fields[4] = { low_scales.x, low_scales.y, *reinterpret_cast<const u16*>(warp_slice + 4352 + lane * 2), 0u };
				const u32 scale_base = *reinterpret_cast<const u32*>(warp_slice + 4416);
				f32 acc[4] = { 0.f, 0.f, 0.f, 0.f }, acc2[4] = { 0.f, 0.f, 0.f, 0.f };
				f32 acc3[4] = { 0.f, 0.f, 0.f, 0.f }, acc4[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
				for (i32 c = 0; c < 8; ++c)
				{
					const uint4 codes = *reinterpret_cast<const uint4*>(warp_slice + c * 512 + lane * 16);
					const u32 scale_low = PackedScale(scale_fields, 2 * c, m16, scale_base), scale_high = PackedScale(scale_fields, 2 * c + 1, m16, scale_base);
					const u32 code_words[4] = { codes.x, codes.y, codes.z, codes.w };
					const u32 b[8] = { x[2 * c].x, x[2 * c].y, x[2 * c].z, x[2 * c].w, x[2 * c + 1].x, x[2 * c + 1].y,
						x[2 * c + 1].z, x[2 * c + 1].w };
#pragma unroll
					for (i32 step = 0; step < 4; ++step)
					{
						u32 r0, r1, r2, r3;
						ptx::DecodeE2m1(code_words[step], r0, r1, r2, r3);
						ptx::MmaBf16(step == 0 ? acc
								: step == 1    ? acc2
								: step == 2    ? acc3
											 : acc4,
							ptx::MulBf16x2(r0, scale_low), ptx::MulBf16x2(r1, scale_high), ptx::MulBf16x2(r2, scale_low), ptx::MulBf16x2(r3, scale_high),
							b[2 * step], b[2 * step + 1]);
					}
				}
#pragma unroll
				for (i32 k = 0; k < 4; ++k)
				{
					acc[k] += acc2[k] + acc3[k] + acc4[k];
				}
				ptx::FenceProxyAsync();
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(Addr(smem.slot_empty + ring_slot));
				}
				const i32 red_slot = seq % RED_SLOTS;
				if (seq >= RED_SLOTS)
				{
					ptx::MbarWaitSpin(Addr(smem.red_empty + red_slot), (u32)(((seq / RED_SLOTS) - 1) & 1));
				}
				smem.partials[red_slot][warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(Addr(smem.red_full + red_slot));
				}
			}
		}
	}

	// one unit, this warp's 512-K slice, TILES n-tiles: acc[n] = (row g, token 2 t), (row g, 2 t + 1), (row g + 8, 2 t), (row g + 8, 2 t + 1)
	template<i32 TILES, i32 TILE_CAPACITY>
	__device__ __forceinline__ void UnitMma(
		const u8* slot, i32 warp, i32 lane, u32 scale_k, const uint4 (&x)[TILE_CAPACITY][16], f32 (&acc)[TILE_CAPACITY][4])
	{
		const u32 m16 = scale_k;
		const u8* warp_slice = slot + warp * WARP_SLICE_BYTES;
		const uint2 low_scales = *reinterpret_cast<const uint2*>(warp_slice + 4096 + lane * 8);
		const u32 scale_fields[4] = { low_scales.x, low_scales.y, *reinterpret_cast<const u16*>(warp_slice + 4352 + lane * 2), 0u };
		const u32 scale_base = *reinterpret_cast<const u32*>(warp_slice + 4416);
		f32 ac[TILES][4][4];
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
		{
#pragma unroll
			for (i32 step = 0; step < 4; ++step)
			{
				ac[tile][step][0] = ac[tile][step][1] = ac[tile][step][2] = ac[tile][step][3] = 0.f;
			}
		}
#pragma unroll
		for (i32 c = 0; c < 8; ++c)
		{
			const uint4 codes = *reinterpret_cast<const uint4*>(warp_slice + c * 512 + lane * 16);
			const u32 scale_low = PackedScale(scale_fields, 2 * c, m16, scale_base), scale_high = PackedScale(scale_fields, 2 * c + 1, m16, scale_base);
			const u32 code_words[4] = { codes.x, codes.y, codes.z, codes.w };
#pragma unroll
			for (i32 step = 0; step < 4; ++step)
			{
				u32 r0, r1, r2, r3;
				ptx::DecodeE2m1(code_words[step], r0, r1, r2, r3);
				const u32 a0 = ptx::MulBf16x2(r0, scale_low), a1 = ptx::MulBf16x2(r1, scale_high), a2 = ptx::MulBf16x2(r2, scale_low),
						  a3 = ptx::MulBf16x2(r3, scale_high);
#pragma unroll
				for (i32 tile = 0; tile < TILES; ++tile)
				{
					const u32 b0 =
						step < 2 ? (step == 0 ? x[tile][2 * c].x : x[tile][2 * c].z) : (step == 2 ? x[tile][2 * c + 1].x : x[tile][2 * c + 1].z);
					const u32 b1 =
						step < 2 ? (step == 0 ? x[tile][2 * c].y : x[tile][2 * c].w) : (step == 2 ? x[tile][2 * c + 1].y : x[tile][2 * c + 1].w);
					ptx::MmaBf16(ac[tile][step], a0, a1, a2, a3, b0, b1);
				}
			}
		}
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
		{
#pragma unroll
			for (i32 k = 0; k < 4; ++k)
			{
				acc[tile][k] = ac[tile][0][k] + ac[tile][1][k] + ac[tile][2][k] + ac[tile][3][k];
			}
		}
	}

	// one run on TILES n-tiles: its rows from the stager, one n-tile per round (rows g >= ctx_rows are zero), then the buffer goes back
	// to it, then its units. A loop per TILES: nothing of a second n-tile is live in the one-tile loop (with one loop and a branch
	// per unit, ptxas's allocation for the two-tile path slows every one-tile unit)
	template<i32 TILES>
	__device__ __forceinline__ void RunTiles(
		Smem& smem, const Run run, i32 rows, u8* ring, const u8* x_stage, u32 scale_k, i32& seq, i32& x_round, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		uint4 x[TILES][16]; // this run's activations, per n-tile
		f32 acc[TILES][4];
#pragma unroll
		for (i32 tile = 0; tile < TILES; ++tile)
		{
			ptx::MbarWaitSpin(Addr(&smem.x_full), (u32)(x_round & 1));
			{
				const i32 lane_row = lane >> 2, block = lane & 3;
				if (tile * 8 + lane_row < rows)
				{
					const u8* x_row = x_stage + lane_row * X_ROW_BYTES + (warp * 512 + 16 * block) * 2;
#pragma unroll
					for (i32 c = 0; c < 8; ++c)
					{
						x[tile][2 * c] = *reinterpret_cast<const uint4*>(x_row + c * 128);
						x[tile][2 * c + 1] = *reinterpret_cast<const uint4*>(x_row + c * 128 + 16);
					}
				}
				else
				{
#pragma unroll
					for (i32 c = 0; c < 16; ++c)
					{
						x[tile][c] = make_uint4(0u, 0u, 0u, 0u);
					}
				}
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(&smem.x_empty));
			}
			++x_round;
		}
#pragma unroll 1
		for (i32 i = 0; i < run.units; ++i, ++seq)
		{
			const i32 ring_slot = seq % SLOTS;
			ptx::MbarWaitSpin(Addr(smem.slot_full + ring_slot), (u32)((seq / SLOTS) & 1));
			UnitMma<TILES, TILES>(ring + ring_slot * UNIT_BYTES, warp, lane, scale_k, x, acc);
			ptx::FenceProxyAsync();
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(smem.slot_empty + ring_slot));
			}
			const i32 red_slot = seq % RED_SLOTS;
			if (seq >= RED_SLOTS)
			{
				ptx::MbarWaitSpin(Addr(smem.red_empty + red_slot), (u32)(((seq / RED_SLOTS) - 1) & 1));
			}
			smem.partials[red_slot][warp][lane] = make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]);
			if constexpr (TILES == 2)
			{
				float4* const partials2 = reinterpret_cast<float4*>(&smem + 1);
				partials2[(red_slot * CONSUMERS + warp) * 32 + lane] = make_float4(acc[TILES - 1][0], acc[TILES - 1][1], acc[TILES - 1][2], acc[TILES - 1][3]);
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(smem.red_full + red_slot));
			}
		}
	}

	__device__ __forceinline__ void ConsumersTwo(const Params& params, Smem& smem, u8* ring, const u8* x_stage, okc::TraceRef<TRACE_LANES> trace)
	{
		const u32 scale_k = 0x00100010u + params.zero;
		i32 seq = 0, x_round = 0;
		const i32 num_runs = smem.num_runs;
#pragma unroll 1
		for (i32 run_id = 0; run_id < num_runs; ++run_id)
		{
			const Run run = smem.runs[run_id];
			const i32 rows = smem.ctx_rows[run.ctx];
			if (rows > 8)
			{
				RunTiles<2>(smem, run, rows, ring, x_stage, scale_k, seq, x_round, OKC_TRACE_REF());
			}
			else
			{
				RunTiles<1>(smem, run, rows, ring, x_stage, scale_k, seq, x_round, OKC_TRACE_REF());
			}
		}
	}

	// the producer warp: routing mask -> the activation rows of the CTA's first run, then its first SLOTS units of segment
	// A(G1), issued at once straight from the mask (rows first: the SM's bulk copies land in issue order, and the
	// consumers need both) -> this CTA's runs (published on named barrier 1) -> lane 0 streams the rest of the units
	template<i32 ROUTES>
	__device__ __forceinline__ void Producer(const Params& params, Smem& smem, u8* ring, u8* x_stage, i32 cta, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31;
		i32 experts[ROUTES];
		u32 mask;
		LoadRoutes(params, lane, experts, mask);
		// the context table: expert = lane (ascending) owns contexts [first_ctx, first_ctx + lane_ctx) over its route rows
		// [first_row, first_row + ctx_rows), 8 rows per context (the epilogue warp assigns the same rows: experts ascending, token order)
		i32 num_ctx, first_ctx;
		if constexpr (ROUTES == 2)
		{ // T <= 8: every expert is one context; the epilogue warp writes its rows (ctx_rows, off) off this path
			const bool mine = (mask >> lane) & 1u;
			first_ctx = __popc(mask & ((1u << lane) - 1u));
			num_ctx = __popc(mask);
			if (mine)
			{
				smem.ctx_expert[first_ctx] = lane;
			}
		}
		else
		{
			const i32 rows = CountRoutes(experts, lane, smem.route_counts[0]);
			constexpr i32 CONTEXT_ROWS = 8 * BUILD_TILES<ROUTES>; // route rows per context
			const i32 lane_ctx = BUILD_TILES<ROUTES> == 2 ? (rows + 15) >> 4 : (rows + 7) >> 3;
			const i32 ctx_end = ptx::LanePrefixSum(lane_ctx, lane), rows_end = ptx::LanePrefixSum(rows, lane);
			first_ctx = ctx_end - lane_ctx;
			const i32 first_row = rows_end - rows;
			num_ctx = __shfl_sync(0xffffffffu, ctx_end, 31); // contexts
#pragma unroll 1
			for (i32 part = 0; part < lane_ctx; ++part)
			{
				smem.ctx_expert[first_ctx + part] = lane;
				smem.ctx_rows[first_ctx + part] = min(CONTEXT_ROWS, rows - CONTEXT_ROWS * part);
				smem.ctx_first_row[first_ctx + part] = first_row + CONTEXT_ROWS * part;
			}
		}
		__syncwarp();
		i32 rotation = 0, start = 0, count = 0;
		if constexpr (BUILD_TILES<ROUTES> == 2)
		{ // segment A(G1)'s runs: the first unit and the first units' count follow from the cost cut
			if (lane == 0)
			{
				smem.num_runs = num_ctx ? BuildRunsByCost(num_ctx, cta, smem.runs, smem.ctx_rows, 0, 1, 0, rotation) : 0;
			}
			__syncwarp();
			if (smem.num_runs > 0)
			{
				start = (i32)smem.runs[0].ctx * A_UNITS + smem.runs[0].unit0;
				count = smem.runs[0].units;
			}
		}
		else
		{
			Share(G1Ctx(num_ctx) * A_UNITS, cta, rotation, start, count);
		}
		// run 0 = the first unit's context (expert run0_expert, its chunk run0_part): the x rows of its tokens (ascending, as the
		// stager would stage them)
		const i32 run0_ctx = num_ctx ? start >> 9 : 0;
		const bool any =
			BUILD_TILES<ROUTES> == 2 ? count > 0 : num_ctx != 0; // (two-tile builds: a CTA may hold no unit of A(G1): then run 0 is later)
		const i32 run0_expert = any ? smem.ctx_expert[run0_ctx] : -2;
		const i32 run0_part = any ? run0_ctx - __shfl_sync(0xffffffffu, first_ctx, run0_expert & 31) : 0;
		u32 run0_tokens = 0; // tokens routed to run0_expert (token = lane / 8 + 4 k)
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			const u32 matches = __ballot_sync(0xffffffffu, experts[k] == run0_expert);
#pragma unroll
			for (i32 token_group = 0; token_group < 4; ++token_group)
			{
				run0_tokens |= ((matches >> 8 * token_group) & 0xFFu) ? 1u << (4 * k + token_group) : 0u;
			}
		}
		if (lane == 0)
		{
			if (num_ctx)
			{
#pragma unroll 1
				for (i32 i = 0; i < 8 * run0_part; ++i)
				{
					run0_tokens &= run0_tokens - 1u;
				}
				u32 left = run0_tokens, keep = 0;
#pragma unroll 1
				for (i32 row = 0; row < 8 && left; ++row, left &= left - 1u)
				{
					keep |= left & (0u - left);
				}
				ptx::MbarArriveExpectTx(Addr(&smem.x_full), (u32)__popc(keep) * 8192u);
#pragma unroll 1
				for (i32 row = 0; keep; ++row, keep &= keep - 1)
				{
					ptx::BulkLoad(Addr(x_stage + row * X_ROW_BYTES), params.x + (size_t)(__ffs(keep) - 1) * HIDDEN_DIM, 8192u, Addr(&smem.x_full));
				}
			}
			const i32 preissued = min(count, SLOTS);
			for (i32 i = 0; i < preissued; ++i)
			{
				const i32 position = start + i;
				IssueUnit<UNIT_BYTES>(ring, smem, i, params.w13 + ((size_t)smem.ctx_expert[position >> 9] * A_UNITS + (position & (A_UNITS - 1))) * UNIT_BYTES);
			}
			// (the run table comes after the first bulk copies: before them it delays the burst, which costs more than its
			// code waiting behind that burst from a cold instruction cache)
			if constexpr (BUILD_TILES<ROUTES> == 2)
			{
				smem.num_runs = num_ctx ? BuildRunsByCost(num_ctx, cta, smem.runs, smem.ctx_rows, 1, 4, smem.num_runs, rotation) : 0;
			}
			else
			{
				smem.num_runs = BuildRuns(num_ctx, cta, smem.runs);
			}
			smem.preissued = preissued;
		}
		__syncwarp();
		ptx::NamedBarrierArrive(1, LAUNCH_THREADS<ROUTES>);
		if (lane != 0)
		{
			return;
		}
		const i32 num_runs = smem.num_runs, preissued = smem.preissued;
		i32 seq = 0;
#pragma unroll 1
		for (i32 run_id = 0; run_id < num_runs; ++run_id)
		{
			const Run run = smem.runs[run_id];
			const u8* src = (run.phase ? params.w2 + (size_t)smem.ctx_expert[run.ctx] * B_UNITS * UNIT_BYTES : params.w13 + (size_t)smem.ctx_expert[run.ctx] * A_UNITS * UNIT_BYTES)
				+ (size_t)run.unit0 * UNIT_BYTES;
#pragma unroll 1
			for (i32 i = 0; i < run.units; ++i, ++seq, src += UNIT_BYTES)
			{
				if (seq < preissued)
				{
					continue;
				}
				if (seq >= SLOTS)
				{
					ptx::MbarWaitSpin(Addr(smem.slot_empty + seq % SLOTS), (u32)(((seq / SLOTS) - 1) & 1));
				}
				IssueUnit<UNIT_BYTES>(ring, smem, seq, src);
			}
		}
	}

	// activation stager (lane 0): per run from run 1 on (the producer stages run 0), once every consumer warp copied the
	// previous run's rows into registers, the rows of this run's tokens (A: x rows; B: inter rows, once the expert's
	// GEMM1 is complete) by 8 KB bulk copies into the one staging buffer. Off the consumers' path: the done-counter poll
	// and the L2 latency of the next context overlap the current run's units.
	template<i32 ROUTES>
	__device__ __forceinline__ void Stager(const Params& params, Smem& smem, u8* x_stage, i32 parity, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 num_runs = smem.num_runs;
		if constexpr (BUILD_TILES<ROUTES> == 2)
		{ // one round per n-tile (a two-tile context's rows do not fit the staging buffer at once)
			i32 x_round = 0;
#pragma unroll 1
			for (i32 run_id = 0; run_id < num_runs; ++run_id)
			{
				const Run run = smem.runs[run_id];
				const i32 rows = smem.ctx_rows[run.ctx], first_row = smem.ctx_first_row[run.ctx];
#pragma unroll 1
				for (i32 tile = 0; tile * 8 < rows; ++tile, ++x_round)
				{
					if (x_round == 0)
					{
						continue; // the producer staged it
					}
					ptx::MbarWaitSpin(Addr(&smem.x_empty), (u32)((x_round - 1) & 1));
					if (run.phase && tile == 0)
					{
						SpinUntilCounterReaches(params.counters + 8 + MAX_CTX * parity + run.ctx, A_UNITS, params.counters + ERROR_WORD);
						ptx::FenceProxyAsyncGlobal();
					}
					const i32 round_rows = min(8, rows - 8 * tile);
					ptx::MbarArriveExpectTx(Addr(&smem.x_full), (u32)round_rows * 8192u);
#pragma unroll 1
					for (i32 stage_row = 0; stage_row < round_rows; ++stage_row)
					{
						const i32 row = first_row + 8 * tile + stage_row;
						const __nv_bfloat16* src = run.phase ? params.inter + (size_t)row * HIDDEN_DIM : params.x + (size_t)smem.row_to_token[row] * HIDDEN_DIM;
						ptx::BulkLoad(Addr(x_stage + stage_row * X_ROW_BYTES), src, 8192u, Addr(&smem.x_full));
					}
				}
			}
			return;
		}
#pragma unroll 1
		for (i32 run_id = 1; run_id < num_runs; ++run_id)
		{
			const Run run = smem.runs[run_id];
			ptx::MbarWaitSpin(Addr(&smem.x_empty), (u32)((run_id - 1) & 1));
			if (run.phase)
			{
				SpinUntilCounterReaches(params.counters + 8 + MAX_CTX * parity + run.ctx, A_UNITS, params.counters + ERROR_WORD);
				ptx::FenceProxyAsyncGlobal();
			}
			const i32 rows = smem.ctx_rows[run.ctx], first_row = smem.ctx_first_row[run.ctx];
			ptx::MbarArriveExpectTx(Addr(&smem.x_full), (u32)rows * 8192u);
#pragma unroll 1
			for (i32 stage_row = 0; stage_row < rows; ++stage_row)
			{
				const __nv_bfloat16* src = run.phase ? params.inter + (size_t)(first_row + stage_row) * HIDDEN_DIM : params.x + (size_t)smem.row_to_token[first_row + stage_row] * HIDDEN_DIM;
				ptx::BulkLoad(Addr(x_stage + stage_row * X_ROW_BYTES), src, 8192u, Addr(&smem.x_full));
			}
		}
	}

	// one run's units on TILES n-tiles: a loop per TILES, as in RunTiles
	template<i32 TILES>
	__device__ __forceinline__ void EpilogueRun(
		const Params& params, Smem& smem, const Run run, i32 rows, i32 first_row, f32 scale, u32 tag, i32& seq, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31, lane_row = lane >> 2, block = lane & 3;
		const float4* const partials2 = reinterpret_cast<const float4*>(&smem + 1);
#pragma unroll 1
		for (i32 i = 0; i < run.units; ++i, ++seq)
		{
			const i32 unit = run.unit0 + i;
			const i32 red_slot = seq % RED_SLOTS;
			ptx::MbarWaitSpin(Addr(smem.red_full + red_slot), (u32)((seq / RED_SLOTS) & 1));
			float4 sums[TILES];
#pragma unroll
			for (i32 tile = 0; tile < TILES; ++tile)
			{
				sums[tile] = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
				for (i32 src_warp = 0; src_warp < CONSUMERS; ++src_warp)
				{
					const float4 partial = tile == 0 ? smem.partials[red_slot][src_warp][lane] : partials2[(red_slot * CONSUMERS + src_warp) * 32 + lane];
					sums[tile].x += partial.x;
					sums[tile].y += partial.y;
					sums[tile].z += partial.z;
					sums[tile].w += partial.w;
				}
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(Addr(smem.red_empty + red_slot));
			}
			// sums[n]: (row g, token 8 n + 2t), (row g, 8 n + 2t + 1), (row g + 8, 8 n + 2t), (row g + 8, 8 n + 2t + 1)
			if (!run.phase)
			{
#pragma unroll
				for (i32 tile = 0; tile < TILES; ++tile)
				{
#pragma unroll
					for (i32 h = 0; h < 2; ++h)
					{
						const i32 token = 8 * tile + 2 * block + h;
						if (token < rows)
						{
							const f32 gate = (h ? sums[tile].y : sums[tile].x) * scale, up = (h ? sums[tile].w : sums[tile].z) * scale;
							const __nv_bfloat16 swiglu = __float2bfloat16(okc::SwiGlu(gate, up));
							ptx::StoreHint(reinterpret_cast<u16*>(params.inter + (size_t)(first_row + token) * HIDDEN_DIM + unit * 8 + lane_row),
								*reinterpret_cast<const u16*>(&swiglu), ptx::L2_POLICY_EVICT_LAST);
						}
					}
				}
			}
			else
			{
				const i32 column = unit * 16 + lane_row;
				const f32 norm_low = 1.f + __bfloat162float(smem.norm_weight[column]), norm_high = 1.f + __bfloat162float(smem.norm_weight[column + 8]);
#pragma unroll
				for (i32 tile = 0; tile < TILES; ++tile)
				{
#pragma unroll
					for (i32 h = 0; h < 2; ++h)
					{
						const i32 token = 8 * tile + 2 * block + h;
						const f32 value0 = (h ? sums[tile].y : sums[tile].x) * scale * norm_low, value1 = (h ? sums[tile].w : sums[tile].z) * scale * norm_high;
						f32 squares = value0 * value0 + value1 * value1;
						if (token < rows)
						{
							StoreTagged(params.route_out + (size_t)(first_row + token) * HIDDEN_DIM + column, value0, tag);
							StoreTagged(params.route_out + (size_t)(first_row + token) * HIDDEN_DIM + column + 8, value1, tag);
						}
						squares = okc::SumOverRowGroups(squares);
						if (lane_row == 0 && token < rows)
						{
							StoreTagged(params.unit_squares + (size_t)(first_row + token) * B_UNITS + unit, squares, tag);
						}
					}
				}
			}
		}
	}

	template<i32 ROUTES>
	__device__ __forceinline__ void Epilogue(const Params& params, Smem& smem, u32 tag, i32 parity, okc::TraceRef<TRACE_LANES> trace)
	{
		const i32 lane = threadIdx.x & 31;
		i32 seq = 0;
		const i32 num_runs = smem.num_runs;
#pragma unroll 1
		for (i32 run_id = 0; run_id < num_runs; ++run_id)
		{
			const Run run = smem.runs[run_id];
			const i32 expert = smem.ctx_expert[run.ctx], rows = smem.ctx_rows[run.ctx], first_row = smem.ctx_first_row[run.ctx];
			const f32 scale = (run.phase ? smem.scale_w2[expert] : smem.scale_w13[expert]) * TWO62;
			if constexpr (BUILD_TILES<ROUTES> == 2)
			{
				if (rows > 8)
				{
					EpilogueRun<2>(params, smem, run, rows, first_row, scale, tag, seq, OKC_TRACE_REF());
				}
				else
				{
					EpilogueRun<1>(params, smem, run, rows, first_row, scale, tag, seq, OKC_TRACE_REF());
				}
			}
			else
			{
				EpilogueRun<1>(params, smem, run, rows, first_row, scale, tag, seq, OKC_TRACE_REF());
			}
			if (!run.phase)
			{ // this run's inter columns are stored: credit them to the expert's done counter
				__threadfence();
				__syncwarp();
				if (lane == 0)
				{
					atomicAdd(params.counters + 8 + MAX_CTX * parity + run.ctx, (i32)run.units);
				}
			}
		}
		if (lane == 0)
		{ // the launch generation advances once every CTA arrived (all of them read it at entry)
			const i32 old = atomicAdd(params.counters + 1 + parity, 1);
			if (old == GRID - 1)
			{
				atomicAdd(params.counters, 1);
			}
		}
	}

	// the final pass of the output CTA c. A call in the one-tile kernels (WriteOutputs): inlined, its registers would enter ptxas's schedule of the unit loop.
	__device__ __forceinline__ void WriteOutputsBody(
		const u64* unit_squares, const u64* route_out, const f32* topk_w, __nv_bfloat16* out, i32* error, Smem& smem, i32 cta, u32 tag)
	{
		const i32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
		const i32 token = cta >> 2, column = (cta & 3) * 1024 + tid * 4;
		i32 route_rows[8];
		f32 route_weights[8];
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			route_rows[route] = smem.route_to_row[token * 8 + route];
			route_weights[route] = route_rows[route] >= 0 ? __ldcg(topk_w + token * 8 + route) : 0.f;
		}
		const i32 warp_route = smem.route_to_row[token * 8 + warp];
		ulonglong2 partials[4], y_words[8][2];
		// pending items: bits 0..15 = (route s, half h) of the y values, 16..19 = the sum-of-squares partials
		u32 pending = warp_route >= 0 ? 0xF0000u : 0u;
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			pending |= route_rows[route] >= 0 ? 3u << (2 * route) : 0u;
			y_words[route][0] = y_words[route][1] = ulonglong2{ 0ull, 0ull };
		}
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			partials[i] = ulonglong2{ 0ull, 0ull };
		}
		PollAndStoreOutput<2>(unit_squares, route_out, out, error, smem, route_rows, route_weights, warp_route, pending, partials, y_words, lane, warp, token, column, tag);
	}

	__device__ __noinline__ void WriteOutputs(
		const u64* unit_squares, const u64* route_out, const f32* topk_w, __nv_bfloat16* out, i32* error, Smem& smem, i32 cta, u32 tag)
	{
		WriteOutputsBody(unit_squares, route_out, topk_w, out, error, smem, cta, tag);
	}

	// the epilogue warp's routing tables: route row -> token (experts ascending, tokens ascending), route -> route row
	template<i32 ROUTES>
	__device__ __forceinline__ void RoutingTables(const Params& params, Smem& smem)
	{
		const i32 lane = threadIdx.x & 31;
		i32 experts[ROUTES];
		u32 mask;
		LoadRoutes(params, lane, experts, mask);
		const i32 rows = CountRoutes(experts, lane, smem.route_counts[1]);
		const i32 first_row = ptx::LanePrefixSum(rows, lane) - rows;
		smem.route_counts[1][lane] = first_row; // expert lane's next route row
		if (ROUTES == 2 && ((mask >> lane) & 1u))
		{ // T <= 8: context = expert (the producer wrote only ctx_expert)
			const i32 j = __popc(mask & ((1u << lane) - 1u));
			smem.ctx_rows[j] = rows;
			smem.ctx_first_row[j] = first_row;
		}
		__syncwarp();
		const u32 lanes_below = (1u << lane) - 1u;
#pragma unroll
		for (i32 k = 0; k < ROUTES; ++k)
		{
			const u32 peers = __match_any_sync(0xffffffffu, experts[k]);
			const i32 i = lane + 32 * k;
			i32 route_row = -1;
			if (experts[k] >= 0)
			{
				route_row = smem.route_counts[1][experts[k]] + __popc(peers & lanes_below);
				smem.row_to_token[route_row] = (i16)(i >> 3);
			}
			smem.route_to_row[i] = (i16)route_row;
			__syncwarp();
			if (experts[k] >= 0 && lane == __ffs(peers) - 1)
			{
				smem.route_counts[1][experts[k]] += __popc(peers);
			}
			__syncwarp();
		}
	}

	// ROUTES: routing ids per lane, T <= 4 ROUTES (builds 2 / 4: the routing code is cold, so a small T runs only its rounds)
	template<i32 ROUTES>
	__global__ void __launch_bounds__(LAUNCH_THREADS<ROUTES>, 1) ExpertStaticOneTileKernel(const __grid_constant__ Params params)
	{
		Smem& smem = *reinterpret_cast<Smem*>(smem_raw + SLOTS * UNIT_BYTES + X_STAGE_BYTES);
		u8* ring = smem_raw;
		u8* x_stage = smem_raw + SLOTS * UNIT_BYTES;
		const i32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, cta = blockIdx.x;
		// before griddepcontrol.wait: barriers, the generation, the next launch's counters
		const i32 generation = *reinterpret_cast<volatile const i32*>(params.counters);
		const i32 parity = generation & 1;
		const u32 tag = (u32)generation + 1u;
		if (tid == 0)
		{
			InitUnitBarriers(smem);
			ptx::FenceMbarrierInit();
		}
		if (cta == 0 && warp == 1)
		{
			params.counters[8 + MAX_CTX * (parity ^ 1) + lane] = 0;
			params.counters[8 + MAX_CTX * (parity ^ 1) + 32 + lane] = 0;
			if (lane == 0)
			{
				params.counters[1 + (parity ^ 1)] = 0;
			}
		}
		if (!params.plain_launch && warp == EPILOGUE_WARP)
		{ // PDL: before the wait (under the predecessor kernel)
			LoadConstants(params, smem, lane);
		}
		__syncthreads();
		if constexpr (SPLIT<ROUTES>)
		{
			// consumers 224 registers, helpers 56 (a warp's budget from here on; the two paths never merge: ptxas would hold
			// the code behind a merge to the smaller budget, and everything is inlined for the same reason)
			if (warp == PRODUCER_WARP)
			{
				ptx::SetMaxNRegDec<56>();
				ptx::PdlWait();
				ptx::PdlLaunchDependents();
				Producer<ROUTES>(params, smem, ring, x_stage, cta, OKC_TRACE_REF());
				return;
			}
			if (warp == EPILOGUE_WARP2)
			{
				ptx::SetMaxNRegDec<56>();
				ptx::PdlWait();
				ptx::PdlLaunchDependents();
				ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
				return;
			}
			if (warp == EPILOGUE_WARP)
			{
				ptx::SetMaxNRegDec<56>();
				ptx::PdlWait();
				ptx::PdlLaunchDependents();
				RoutingTables<ROUTES>(params, smem);
				ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
				Epilogue<ROUTES>(params, smem, tag, parity, OKC_TRACE_REF());
				return;
			}
			if (warp == STAGER_WARP)
			{
				ptx::SetMaxNRegDec<56>();
				ptx::PdlWait();
				ptx::PdlLaunchDependents();
				// plain launch: the epilogue constants by the stager warp (idle until barrier 1), off the CTA barrier above,
				// which would otherwise hold the routing behind this 8 KB DRAM read
				// (under PDL the epilogue warp loads them before the wait instead, under the predecessor kernel)
				if (params.plain_launch)
				{
					LoadConstants(params, smem, lane);
				}
				ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
				if (lane == 0)
				{
					Stager<ROUTES>(params, smem, x_stage, parity, OKC_TRACE_REF());
				}
				return;
			}
			ptx::SetMaxNRegInc<224>();
			ptx::PdlWait();
			ptx::PdlLaunchDependents();
			ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
			ConsumersTwo(params, smem, ring, x_stage, OKC_TRACE_REF());
			ptx::SetMaxNRegDec<168>();
			if (cta >= params.tokens * 4)
			{
				return;
			}
			WriteOutputsBody(params.unit_squares, params.route_out, params.topk_w, params.out, params.counters + ERROR_WORD, smem, cta, tag);
			return;
		}
		if constexpr (!SPLIT<ROUTES>)
		{
			ptx::PdlWait();
			ptx::PdlLaunchDependents();
			if (warp == PRODUCER_WARP)
			{
				Producer<ROUTES>(params, smem, ring, x_stage, cta, OKC_TRACE_REF());
				return;
			}
			if (warp == EPILOGUE_WARP)
			{
				RoutingTables<ROUTES>(params, smem);
				ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
				Epilogue<ROUTES>(params, smem, tag, parity, OKC_TRACE_REF());
				return;
			}
			if (warp == STAGER_WARP)
			{
				// plain launch: the epilogue constants by the stager warp (idle until barrier 1), off the CTA barrier above,
				// which would otherwise hold the routing behind this 8 KB DRAM read
				// (under PDL the epilogue warp loads them before the wait instead, under the predecessor kernel)
				if (params.plain_launch)
				{
					LoadConstants(params, smem, lane);
				}
				ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
				if (lane == 0)
				{
					Stager<ROUTES>(params, smem, x_stage, parity, OKC_TRACE_REF());
				}
				return;
			}
			ptx::NamedBarrierSync(1, LAUNCH_THREADS<ROUTES>);
			Consumers(params, smem, ring, x_stage, OKC_TRACE_REF());
			const i32 items = params.tokens * 4;
			if (cta >= items)
			{
				return;
			}
			WriteOutputs(params.unit_squares, params.route_out, params.topk_w, params.out, params.counters + ERROR_WORD, smem, cta, tag);
		}
	}

	constexpr size_t SMEM_BYTES = SLOTS * (size_t)UNIT_BYTES + X_STAGE_BYTES + sizeof(Smem);

	// One launch of the routing build for params.tokens tokens. pdl: programmatic dependent launch (params.plain_launch = 0);
	// otherwise a plain launch (params.plain_launch = 1).
	inline cudaError_t LaunchExpertStatic(const Params& params, cudaStream_t stream, bool pdl)
	{
		const okc::LaunchSpec spec{ dim3(GRID), dim3(LAUNCH_THREADS<2>), SMEM_BYTES, stream, pdl };
		const okc::LaunchSpec spec4{ dim3(GRID), dim3(LAUNCH_THREADS<4>), SMEM_BYTES + PARTIALS2_BYTES, stream, pdl };
		return params.tokens <= 8 ? okc::Launch<ExpertStaticOneTileKernel<2>>(spec, params) : okc::Launch<ExpertStaticOneTileKernel<4>>(spec4, params);
	}
} // namespace expert_static_one_tile

// moe/nvfp4_expert_static_one_tile_binding.cu
// Torch bindings of StaticOneTile and StaticTwoTile; the host's dispatch picks the token counts.
// Programmatic dependent launches behind a previous kernel.
//
// weights: {gs13, gs2, norm_weight, w13, w2} (w13, w2 of _expert_layout_static_packed_units).
// scratch: _expert_layout_static_scratch, {int32 counters [8] | done [2 x MAX_CTX],
// 64-bit words in an fp32 tensor: unit_squares [rows x 256] | route_out [rows x 4096],
// bf16 inter [rows x 4096]} (zero-filled once; rows = the route-row capacity, >= 8 T).
// x [T, 4096] bf16, ids [T, 8] local ids (>= 32: not on this rank), topk_w [T, 8]
// fp32, out [T, 4096] bf16. Always 132 CTAs: the GEMM1 -> GEMM2 waits need every CTA
// resident, so the host passes grid = the SM count, checked here to be >= 132.

static constexpr bool PDL_LAUNCH = true;

void expert_static_run(std::vector<torch::Tensor> weights, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids,
	torch::Tensor topk_w, torch::Tensor out, int64_t grid)
{
	using namespace expert_static_one_tile;
	const int64_t rows = scratch[2].numel() / expert_static_one_tile::HIDDEN_DIM; // route-row capacity
	TORCH_CHECK(grid >= GRID && x.size(0) <= 16 && x.size(0) * 8 <= rows, "expert_static: T <= 16, 8 T <= scratch rows, >= 132 SMs");
	Params params = {};
	params.scale_w13 = (const f32*)weights[0].data_ptr();
	params.scale_w2 = (const f32*)weights[1].data_ptr();
	params.norm_weight = (const __nv_bfloat16*)weights[2].data_ptr();
	params.w13 = (const u8*)weights[3].data_ptr();
	params.w2 = (const u8*)weights[4].data_ptr();
	params.x = (const __nv_bfloat16*)x.data_ptr();
	params.topk_ids = (const i32*)topk_ids.data_ptr();
	params.topk_w = (const f32*)topk_w.data_ptr();
	params.tokens = (i32)x.size(0);
	params.plain_launch = PDL_LAUNCH ? 0 : 1;
	TORCH_CHECK(scratch[0].numel() >= 8 + 2 * MAX_CTX && scratch[1].numel() >= 2 * rows * (B_UNITS + expert_static_one_tile::HIDDEN_DIM), "expert_static: scratch");
	params.counters = (i32*)scratch[0].data_ptr();
	params.unit_squares = (u64*)scratch[1].data_ptr();
	params.route_out = params.unit_squares + rows * B_UNITS;
	params.inter = (__nv_bfloat16*)scratch[2].data_ptr();
	params.out = (__nv_bfloat16*)out.data_ptr();
	OKC_CUDA_CHECK(LaunchExpertStatic(params, at::cuda::getCurrentCUDAStream(), PDL_LAUNCH));
}

void expert_static_two_tile_run(std::vector<torch::Tensor> weights, std::vector<torch::Tensor> scratch, torch::Tensor x, torch::Tensor topk_ids,
	torch::Tensor topk_w, torch::Tensor out, int64_t grid)
{
	using namespace expert_static_two_tile;
	const int64_t rows = scratch[2].numel() / HIDDEN_DIM;
	const int64_t tokens = x.size(0);
	TORCH_CHECK(grid >= GRID && tokens <= MAX_TOKENS && tokens * 8 <= rows, "expert_static_two_tile: T <= 32, 8 T <= scratch rows, >= 132 SMs");
	TORCH_CHECK(scratch[0].numel() >= 8 + 2 * MAX_CTX && scratch[1].numel() >= 2 * rows * (W2_UNITS + HIDDEN_DIM), "expert_static_two_tile: scratch");
	Params params = {};
	params.scale_w13 = (const f32*)weights[0].data_ptr();
	params.scale_w2 = (const f32*)weights[1].data_ptr();
	params.norm_weight = (const __nv_bfloat16*)weights[2].data_ptr();
	params.w13 = (const u8*)weights[3].data_ptr();
	params.w2 = (const u8*)weights[4].data_ptr();
	params.x = (const __nv_bfloat16*)x.data_ptr();
	params.topk_ids = (const i32*)topk_ids.data_ptr();
	params.topk_w = (const f32*)topk_w.data_ptr();
	params.tokens = (i32)tokens;
	params.counters = (i32*)scratch[0].data_ptr();
	params.unit_squares = (u64*)scratch[1].data_ptr();
	params.route_out = params.unit_squares + rows * W2_UNITS;
	params.inter = (__nv_bfloat16*)scratch[2].data_ptr();
	params.out = (__nv_bfloat16*)out.data_ptr();
	const okc::LaunchSpec spec{ dim3(GRID), dim3(THREADS), SMEM_BYTES, at::cuda::getCurrentCUDAStream(), PDL_LAUNCH };
	OKC_CUDA_CHECK(okc::Launch<ExpertStaticTwoTileKernel>(spec, params));
}

'''
)


def _expert_static_prepare(weights, stream_state):
    """weights: the MoE weights dict; stream_state: their stream state (_expert_layout_stream_state: StaticOneTile reads its units, global scales
    and norm weight), built with PRMT-exact scale bytes (the caller checks)."""
    dev = weights["w13"].device
    w13 = [_expert_layout_static_packed_units(u) for u in stream_state["w13"]]
    w2 = [_expert_layout_static_packed_units(u) for u in stream_state["w2"]]
    for e in range(_expert_layout_LOCAL_EXPERTS):
        if w13[e] is None or w2[e] is None:
            w13[e], w2[e] = _expert_layout_static_moved_expert(
                weights["w13"][e], weights["w13_sf"][e], weights["w2"][e], weights["w2_sf"][e]
            )
    head = [stream_state["w13_gs"], stream_state["w2_gs"], stream_state["norm_weight"]]
    # a scale span the packed units cannot hold, in any order of the units: packed_units None, T <= 16 runs StaticTwoTile;
    # wgmma-stream MoE is unaffected
    packed_units = None if any(u is None for u in w13 + w2) else head + [torch.stack(w13), torch.stack(w2)]
    return {
        "packed_units": packed_units,
        "stream_units": head + [stream_state["w13"], stream_state["w2"]],
        "scratch": _expert_layout_static_scratch(dev),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }


# The skinny GEMMs at T <= 32 (12-bit lossless weights): qkv / o / unpooler and
# the fused pooler + router (the FP32 router as BF16 hi + lo pairs).


# packed12: lossless 12-bit packing of BF16 weights for the dense kernels.
#
# The format: a BF16 weight keeps its sign and low byte (the exponent's lowest bit and
# the mantissa). Its other 7 exponent bits become a 3-bit offset into the matrix's best
# window of 8 values, the one that covers the most weights; sign + offset is a 4-bit
# code. A weight outside the window is an "escape": it decodes to a wrong value with
# the exponent clamped into the window (a packer may store offset 0 instead), and
# every kernel corrects it from a side table its packer builds. _packed12_fields is the
# field split and window search of every 12-bit packer. The side table holds the weight
# exactly; _packed12_correctable says what a kernel's FP32 correction does with it.
#
# Skinny GEMM layout (gemm/skinny_gemm_combined_ring.cuh and its separate-ring form):
# mma.m16n8k16 B-fragment tile-units (8 rows x 64 k: 512 B low bytes, lane-major, then
# 256 B of 4-bit codes), stage-major per launch geometry, and a per-CTA escape table
# int2 [table_rows] (entry 0 = (count, row-map offset); entries ((row_local << 16) | k,
# the original BF16 bits); the kernel forms the correction w - decode(w) itself).
# The steps are _skinny_gemm_compress, _skinny_gemm_table and _skinny_gemm_stream.

_packed12_WINDOW = 8  # exponents per window (3-bit offsets)
_packed12_EXPONENT_VALUES = 128  # distinct values of BF16 exponent bits 7..1
# skinny GEMM and GEMV packers: a matrix with more than 1 / 200 escapes is not packed (the caller falls back); the small-m
# GEMV and packed12 wgmma GEMM packers refuse at their own escape capacity instead
_packed12_MAX_ESCAPE_DENOMINATOR = 200
_packed12_BASE4_REPLICATE = 0x01010101  # the window base replicated into 4 bytes (the kernels' byte-wise add)


def _packed12_fields(w):
    """BF16 w (any shape) -> (bits, sign, low, base, offset, code, is_escape): the int32 bits (0..0xFFFF), sign bit, low byte,
    the matrix's window base (the first _packed12_WINDOW-wide window of exponent bits 7..1 covering the most weights, so the
    fewest become escapes), the exponent's offset into the window (clamped to 0..7 for escapes), the 4-bit code
    (sign << 3) | offset, and the escape mask (exponent outside the window)."""
    bits = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    high_byte = bits >> 8
    exponent_bits = high_byte & 0x7F
    sign = high_byte >> 7
    hist = torch.bincount(exponent_bits.flatten(), minlength=_packed12_EXPONENT_VALUES)
    base = int(hist.unfold(0, _packed12_WINDOW, 1).sum(1).argmax())
    offset = (exponent_bits - base).clamp(0, _packed12_WINDOW - 1)
    return (
        bits,
        sign,
        bits & 0xFF,
        base,
        offset,
        (sign << 3) | offset,
        (exponent_bits < base) | (exponent_bits > base + _packed12_WINDOW - 1),
    )


def _packed12_decoded(sign, low, base, offset):
    """The FP32 value a 12-bit weight decodes to (an escape's is wrong: the kernels correct it)."""
    return ((((sign << 7) | (base + offset)) << 8) | low).to(torch.int16).view(torch.bfloat16).float()


def _packed12_correctable(decoded, exact):
    """Whether the kernels' FP32 correction exact - decoded can stand for these escapes. The difference is exact while the
    exponents are at most 16 apart. Further apart it rounds by half an FP32 ulp of the larger of the two, a limit of the
    difference's own ulp that no second table entry gets past. Above the window it still sums back to the weight. Below the
    window it may not: about 25 binades down the difference is exactly -decoded and the weight contributes nothing. Anything
    else that does not sum back (a NaN weight) refuses the packing."""
    return bool((((decoded + (exact - decoded)) == exact) | (exact.abs() < decoded.abs())).all())


def _skinny_gemm_tileunits(w):
    """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
    n, k = w.shape
    t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2)  # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
    return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)


def _skinny_gemm_compress(w):
    """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] + escapes (row, k, original
    BF16 bits). None if W has too many escapes or one _packed12_correctable refuses."""
    n, k = w.shape
    tile_units = _skinny_gemm_tileunits(w)
    bits, sign, low, base, offset, code, is_escape = _packed12_fields(tile_units)
    if int(is_escape.sum()) > n * k // _packed12_MAX_ESCAPE_DENOMINATOR:
        return None
    tiles, units = n // 8, k // 64
    code_bytes = code.to(torch.uint8)
    first_half = code_bytes[..., 0:4] | (code_bytes[..., 4:8] << 4)
    second_half = code_bytes[..., 8:12] | (code_bytes[..., 12:16] << 4)
    codes = torch.cat([first_half, second_half], dim=-1)  # [tiles, units, 32, 8]
    packed = torch.cat(
        [low.to(torch.uint8).reshape(tiles, units, 512), codes.reshape(tiles, units, 256)], dim=-1
    ).contiguous()
    idx = is_escape.nonzero()  # [E, 4]: tile, unit, lane, value
    decoded = _packed12_decoded(sign[is_escape], low[is_escape], base, offset[is_escape])
    if not _packed12_correctable(decoded, tile_units[is_escape].float()):
        return None
    lane, value = idx[:, 2], idx[:, 3]
    rows = idx[:, 0] * 8 + (lane >> 2)
    cols = idx[:, 1] * 64 + 16 * (value >> 2) + 8 * ((value >> 1) & 1) + 2 * (lane & 3) + (value & 1)
    return {
        "packed": packed,
        "base_bytes": base * _packed12_BASE4_REPLICATE,
        "rows": rows,
        "cols": cols,
        "escape_bits": bits[is_escape],
    }


def _skinny_gemm_stream(tile_unit_bytes, n_rows, rows_per_cta, n_tiles, row_warps, k_warps, units_per_warp):
    """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_rows rows."""
    dev = tile_unit_bytes.device
    units = tile_unit_bytes.shape[1]
    units_per_stage = k_warps * units_per_warp
    index_range = lambda v: torch.arange(v, device=dev)
    stage = index_range(units // units_per_stage).view(-1, 1, 1, 1, 1)
    cta = index_range(n_rows // rows_per_cta).view(1, -1, 1, 1, 1)
    warp = index_range(row_warps * k_warps).view(1, 1, -1, 1, 1)
    warp_unit = index_range(units_per_warp).view(1, 1, 1, -1, 1)
    tile_in_warp = index_range(n_tiles).view(1, 1, 1, 1, -1)
    tile = cta * (rows_per_cta // 8) + (warp // k_warps) * n_tiles + tile_in_warp
    unit = stage * units_per_stage + (warp % k_warps) * units_per_warp + warp_unit
    return tile_unit_bytes[tile, unit].contiguous()


def _skinny_gemm_table(compressed, n_rows, rows_per_cta):
    """Per-CTA escape table int2 [n_ctas][table_rows]: entry 0 = (count, 0); entries ((row_local << 16) | k, the escaped
    weight's original BF16 bits), per CTA in k order (the kernel walks K once)."""
    dev = compressed["rows"].device
    rows, cols, escape_bits = compressed["rows"], compressed["cols"], compressed["escape_bits"]
    keep = rows < n_rows
    rows, cols, escape_bits = rows[keep], cols[keep], escape_bits[keep]
    n_ctas = n_rows // rows_per_cta
    cta = rows // rows_per_cta
    counts = torch.bincount(cta, minlength=n_ctas)
    table_rows = int(counts.max().item()) + 1 if rows.numel() else 1
    table_rows += table_rows % 2
    order = torch.argsort(cta.long() * 65536 + cols.long())
    cta, rows, cols, escape_bits = cta[order], rows[order], cols[order], escape_bits[order]
    start = torch.zeros(n_ctas + 1, dtype=torch.long, device=dev)
    start[1:] = torch.cumsum(counts, 0)
    slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
    table = torch.zeros(n_ctas, table_rows, 2, dtype=torch.int32, device=dev)
    table[:, 0, 0] = counts.to(torch.int32)
    table[cta, slot, 0] = (((rows % rows_per_cta) << 16) | cols).to(torch.int32)
    table[cta, slot, 1] = escape_bits.to(torch.int32)
    return table.contiguous(), table_rows


_CORE_TENSOR_MAP_H = r'''// core/tensor_map.h
// Host-side TMA descriptor (CUtensorMap) encoding without linking libcuda: the driver entry point is resolved once
// through the runtime. Maps go to kernels by value as __grid_constant__ parameters; a map over a captured static
// buffer stays valid across CUDA graph replays.

namespace okc
{
	// Row-major BF16, 128B swizzle, L2 256B promotion. dims / box are innermost-first; strides are the byte strides of
	// dims 1..rank-1; element strides are all 1.
	inline CUtensorMap EncodeBf16Tiled(
		const void* base, u32 rank, const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box)
	{
		static PFN_cuTensorMapEncodeTiled_v12000 encode = nullptr;
		if (encode == nullptr)
		{
			cudaDriverEntryPointQueryResult query{};
			void* entry = nullptr;
			OKC_CUDA_CHECK(cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &entry, cudaEnableDefault, &query));
			encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
		}

		CUtensorMap map{};
		const cuuint32_t element_strides[3] = { 1, 1, 1 };
		const CUresult result = encode(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, rank, const_cast<void*>(base), dims, strides, box,
			element_strides, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
			CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
		if (result != CUDA_SUCCESS)
		{
			OKC_FATAL("cuTensorMapEncodeTiled (rank {}) failed: {}", rank, static_cast<i32>(result));
		}
		return map;
	}

	// Row-major [rows][k] BF16 as 2-D {k, rows}: box {64 (128 B), box_rows}.
	inline CUtensorMap EncodeBf16Sw128(const void* base, u64 rows, u64 k_size, u32 box_rows)
	{
		const cuuint64_t dims[2] = { k_size, rows };
		const cuuint64_t strides[1] = { k_size * 2 };
		const cuuint32_t box[2] = { 64, box_rows };
		return EncodeBf16Tiled(base, 2, dims, strides, box);
	}

	// The same matrix as 3-D {64 k in a unit, rows, k / 64 units}: one box brings `units` consecutive 64-k units of
	// box_rows rows, each [box_rows x 128 B] with the 128B swizzle (16-byte chunk c of row r lands at chunk c ^ (r & 7)).
	inline CUtensorMap EncodeBf16Sw128Units(const void* base, u64 rows, u64 k_size, u32 box_rows, u32 units)
	{
		const cuuint64_t dims[3] = { 64, rows, k_size / 64 };
		const cuuint64_t strides[2] = { k_size * 2, 128 };
		const cuuint32_t box[3] = { 64, box_rows, units };
		return EncodeBf16Tiled(base, 3, dims, strides, box);
	}
}

'''
_GEMM_PACKED12_MMA_COMMON_CUH = r'''// gemm/packed12_mma_common.cuh
// Pieces shared by the TMA-ring skinny GEMMs on 12-bit weights ("packed12":
// gemm/skinny_gemm_combined_ring.cuh, one ring of combined x + weight stages; its
// separate-ring form, weight and x rings with their own producers). Other 12-bit
// kernels may use EscapeDelta. The GEMMs compute
// out[m][n] = x[m][k] . W[n][k]^T for m <= 32 with swapped operands ("swap-AB"): the
// x tile is the MMA A operand (16 tokens x 16 k, ldmatrix from the TMA-loaded,
// 128B-swizzled tile) and the weights are the B operand (8 rows x 16 k), decoded
// from a lossless 12-bit stream built by the host's _skinny_gemm_compress and _skinny_gemm_stream.
//
// 12-bit weight format (one "tile unit" = 8 rows x 64 k = 768 B, lane-major so one lane holds its B fragments):
//   bytes 0..511:   the low byte of each weight, 16 per lane (lane l: k-steps 0..3, 4 weights each)
//   bytes 512..767: one 4-bit code per weight, 8 bytes per lane: code = sign << 3 | exponent offset (0..7) from a
//                   per-tensor base exponent; low nibble of byte b -> weight b, high nibble -> weight b + 4
// Weights whose exponent falls outside [base, base + 7] ("escapes") are stored with
// the clamped exponent (sign and low byte exact); a per-CTA escape table lists them in
// k order as (row_local << 16 | k, original BF16 bits) and dedicated escape warps add
// x * (w_true - w_decoded) in FP32. The difference of two BF16 values with the same
// sign and low byte is exact in FP32 while their exponents are at most 16 apart. Further
// apart the table still holds the exact bits but the difference rounds, by half an FP32
// ulp of the larger of the two: a weight about 25 binades (powers of two) or more below
// the window then contributes nothing (_packed12_correctable).
//
// The ring waits are C++ loops: MbarWaitSpin for the consumers, MbarWaitSuspend for the producers / escape warps (a
// separate-ring instance with SPIN_PRODUCERS spins its producers too).

namespace okc::packed12_mma
{
	constexpr i32 TILE_UNIT_BYTES = 768;     // 8 rows x 64 k at 12 bits
	constexpr i32 CODE_OFFSET = 512;         // codes follow the 512 low bytes of a tile unit
	// try_wait suspend hint, 10 ms: the warp sleeps in hardware instead of polling. A cap on one sleep, not a delay: the
	// barrier's completion wakes it
	constexpr u32 SLEEP_HINT_NS = 0x989680u;

	// 8 weights -> 4 BF16x2 B-fragment registers (w0,w1) (w2,w3) (w4,w5) (w6,w7). low0 / low1 hold the low bytes of
	// weights 0..3 / 4..7, codes the eight 4-bit codes. The high byte is built in place: the 3 offset bits go to the
	// low bits of the byte, the sign to bit 7, and one add of exponent_base_bytes (the base exponent replicated in all 4 bytes)
	// completes the exponent; two PRMTs per pair then interleave low and high bytes. 12 ALU ops for 8 weights as written.
	__device__ __forceinline__ void Decode8(u32 low0, u32 low1, u32 codes, u32 exponent_base_bytes, u32* fragments)
	{
		const u32 high0 = ptx::Lop3<0xD8>(codes & 0x07070707u, codes << 4, 0x80808080u) + exponent_base_bytes;
		const u32 high1 = ptx::Lop3<0xD8>((codes >> 4) & 0x07070707u, codes, 0x80808080u) + exponent_base_bytes;
		fragments[0] = ptx::Permute(low0, high0, 0x5140);
		fragments[1] = ptx::Permute(low0, high0, 0x7362);
		fragments[2] = ptx::Permute(low1, high1, 0x5140);
		fragments[3] = ptx::Permute(low1, high1, 0x7362);
	}

	// w_true - w_decoded for an escaped weight, from its original BF16 bits: the decode kept sign and low byte and
	// clamped the exponent to exponent_base (below the window) or exponent_base + 7 (above it). The difference may round:
	// see the format above.
	__device__ __forceinline__ f32 EscapeDelta(u32 bits, u32 exponent_base)
	{
		const u32 high = (bits >> 8) & 0xFFu, exponent = high & 0x7Fu;
		const u32 decoded_high = (high & 0x80u) | (exponent < exponent_base ? exponent_base : exponent_base + 7u);
		return __uint_as_float(bits << 16) - __uint_as_float(((decoded_high << 8) | (bits & 0xFFu)) << 16);
	}

	// One 64-k unit of a consumer warp in the order the ring relies on: every shared load first (weights of N_TILES tiles, then
	// the caller's ldmatrix of the x fragments), then the decode, then 4 x TOKEN_TILES x N_TILES mma.m16n8k16.
	template<i32 N_TILES>
	__device__ __forceinline__ void LoadUnitWeights(uint4 (&low)[N_TILES], uint2 (&codes)[N_TILES], u32 weight_tile, i32 lane)
	{
#pragma unroll
		for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
		{
			low[n_tile] = ptx::LoadSharedV4Unfenced(weight_tile + n_tile * TILE_UNIT_BYTES + lane * 16);
			codes[n_tile] = ptx::LoadSharedV2Unfenced(weight_tile + n_tile * TILE_UNIT_BYTES + CODE_OFFSET + lane * 8);
		}
	}

	template<i32 N_TILES>
	__device__ __forceinline__ void DecodeUnit(u32 (&weight_fragments)[N_TILES][8], const uint4 (&low)[N_TILES], const uint2 (&codes)[N_TILES], u32 exponent_base_bytes)
	{
#pragma unroll
		for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
		{
			Decode8(low[n_tile].x, low[n_tile].y, codes[n_tile].x, exponent_base_bytes, &weight_fragments[n_tile][0]);
			Decode8(low[n_tile].z, low[n_tile].w, codes[n_tile].y, exponent_base_bytes, &weight_fragments[n_tile][4]);
		}
	}

	// Independent accumulator sets per k step keep the MMA dependency chains short.
	template<i32 ACCUMULATORS, i32 TOKEN_TILES, i32 N_TILES>
	__device__ __forceinline__ void MultiplyUnit(
		f32 (&acc)[ACCUMULATORS][TOKEN_TILES][N_TILES][4], const u32 (&x_fragments)[4][TOKEN_TILES][4], const u32 (&weight_fragments)[N_TILES][8], i32 unit_in_warp)
	{
#pragma unroll
		for (i32 j = 0; j < 4; ++j)
		{
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
#pragma unroll
				for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
				{
					ptx::MmaBf16(acc[(unit_in_warp * 4 + j) % ACCUMULATORS][token_tile][n_tile], x_fragments[j][token_tile][0], x_fragments[j][token_tile][1], x_fragments[j][token_tile][2], x_fragments[j][token_tile][3],
						weight_fragments[n_tile][2 * j], weight_fragments[n_tile][2 * j + 1]);
				}
			}
		}
	}

	// Bulk / TMA loads with the config's L2 hints (the policies are 0 and unused without L2_HINTS).
	template<class KernelConfig>
	__device__ __forceinline__ void BulkLoadL2(u32 destination, const void* source, u32 bytes, u32 bar, u64 policy)
	{
		if constexpr (KernelConfig::L2_HINTS)
		{
			ptx::BulkLoadHint(destination, source, bytes, bar, policy);
		}
		else
		{
			ptx::BulkLoad(destination, source, bytes, bar);
		}
	}

	template<class KernelConfig>
	__device__ __forceinline__ void TmaLoadL2(u32 destination, const CUtensorMap* map, u32 bar, i32 unit, u64 policy)
	{
		if constexpr (KernelConfig::L2_HINTS)
		{
			ptx::TmaLoad3dHint(destination, map, bar, 0, 0, unit, policy);
		}
		else
		{
			ptx::TmaLoad3d(destination, map, bar, 0, 0, unit);
		}
	}

	// Hand a ring slot back: the slot's shared loads must complete before the async-proxy refill the arrive allows.
	__device__ __forceinline__ void ReleaseSlot(u32 empty_bar, i32 lane)
	{
		ptx::FenceProxyAsync();
		__syncwarp();
		if (lane == 0)
		{
			ptx::MbarArrive(empty_bar);
		}
	}

	// Partial sums of one consumer warp to shared memory, [k warp][token][ROW_PITCH] with
	// rows fastest: each lane holds rows 2 row_pair, 2 row_pair + 1 of tokens lane_token
	// and lane_token + 8 per (token tile, n tile), stored as two float2. ROW_PITCH = 8
	// (mod 32) makes the 64-bit stores conflict free; the final pass reads float4 per
	// 4 rows.
	template<i32 TOKEN_TILES, i32 N_TILES, i32 ACCUMULATORS, i32 TOKENS, i32 ROW_PITCH
		>
	__device__ __forceinline__ void StorePartials(
		f32* partials, const f32 (&acc)[ACCUMULATORS][TOKEN_TILES][N_TILES][4], i32 row_warp, i32 k_warp, i32 lane_token, i32 row_pair)
	{
#pragma unroll
		for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
		{
#pragma unroll
			for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
			{
				const i32 row = (row_warp * N_TILES + n_tile) * 8 + 2 * row_pair;
				const i32 token = token_tile * 16 + lane_token;
				f32* destination = partials + (k_warp * TOKENS + token) * ROW_PITCH + row;
				f32 partial_sums[4];
#pragma unroll
				for (i32 element = 0; element < 4; ++element)
				{
					partial_sums[element] = acc[0][token_tile][n_tile][element];
#pragma unroll
					for (i32 accumulator_set = 1; accumulator_set < ACCUMULATORS; ++accumulator_set)
					{
						partial_sums[element] += acc[accumulator_set][token_tile][n_tile][element];
					}
				}

				{
					*reinterpret_cast<float2*>(destination) = make_float2(partial_sums[0], partial_sums[1]);
					*reinterpret_cast<float2*>(destination + 8 * ROW_PITCH) = make_float2(partial_sums[2], partial_sums[3]);
				}
			}
		}
	}

	// One escape warp's serial pass over a stage it owns: adds corrections[lane][row] += (w_true - w_dec) * x[lane][k]
	// for the table entries with k in [k_begin, k_end) (lane = token < m), advancing `entry` past them. x_byte(k_local)
	// is the stage's swizzled byte offset of token `lane`'s x[k_begin + k_local] (the ring layouts differ).
	template<i32 CORRECTION_PITCH, class XByteOffset>
	__device__ __forceinline__ void AddStageEscapes(const int2* table, i32 count, i32& entry, i32 k_begin, i32 k_end, i32 lane,
		i32 tokens, u32 exponent_base, f32* corrections, const u8* x_stage, const XByteOffset& x_byte)
	{
		while (entry <= count)
		{
			const int2 escape = table[entry];
			const i32 k_index = escape.x & 0xFFFF;
			if (k_index >= k_end)
			{
				break;
			}

			if (lane < tokens && k_index >= k_begin)
			{
				const __nv_bfloat16 x_value = *reinterpret_cast<const __nv_bfloat16*>(x_stage + x_byte(k_index - k_begin));
				corrections[lane * CORRECTION_PITCH + (escape.x >> 16)] +=
					EscapeDelta(static_cast<u32>(escape.y), exponent_base) * __bfloat162float(x_value);
			}
			++entry;
		}
	}

	// Output rows row..row + 3 of `token`: the ESCAPE_WARPS correction copies ([c][token][CORRECTION_PITCH]) and the K_WARPS partials
	// ([w][token][ROW_PITCH], StorePartials) summed in that order.
	template<i32 ESCAPE_WARPS, i32 K_WARPS, i32 CORRECTION_FLOATS, i32 CORRECTION_PITCH, i32 TOKENS, i32 ROW_PITCH
		>
	__device__ __forceinline__ float4 SumRows4(const f32* corrections, const f32* partials, i32 token, i32 row)
	{
		float4 row_sums = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (i32 escape_warp = 0; escape_warp < ESCAPE_WARPS; ++escape_warp)
		{
			row_sums.x += corrections[escape_warp * CORRECTION_FLOATS + token * CORRECTION_PITCH + row];
			row_sums.y += corrections[escape_warp * CORRECTION_FLOATS + token * CORRECTION_PITCH + row + 1];
			row_sums.z += corrections[escape_warp * CORRECTION_FLOATS + token * CORRECTION_PITCH + row + 2];
			row_sums.w += corrections[escape_warp * CORRECTION_FLOATS + token * CORRECTION_PITCH + row + 3];
		}

#pragma unroll
		for (i32 k_warp = 0; k_warp < K_WARPS; ++k_warp)
		{
			{
				const float4 partial = *reinterpret_cast<const float4*>(partials + (k_warp * TOKENS + token) * ROW_PITCH + row);
				row_sums.x += partial.x;
				row_sums.y += partial.y;
				row_sums.z += partial.z;
				row_sums.w += partial.w;
			}
		}
		return row_sums;
	}

	// Four FP32 sums -> four BF16 (round to nearest) in one 8-byte store.
	__device__ __forceinline__ void StoreBf16x4(__nv_bfloat16* destination, const float4& row_sums)
	{
		__nv_bfloat162 low_pair = __floats2bfloat162_rn(row_sums.x, row_sums.y), high_pair = __floats2bfloat162_rn(row_sums.z, row_sums.w);
		uint2 packed;
		packed.x = *reinterpret_cast<u32*>(&low_pair);
		packed.y = *reinterpret_cast<u32*>(&high_pair);
		*reinterpret_cast<uint2*>(destination) = packed;
	}
}

'''
_SKINNY_GEMM_SOURCE = (
    r'''#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <vector>
#include <cuda.h>
#include <cudaTypedefs.h>
'''
    + _CORE_TYPES_H
    + _CORE_FATAL_H
    + _CORE_TENSOR_MAP_H
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_CONVERT_CUH
    + _GEMM_PACKED12_MMA_COMMON_CUH
    + r'''// gemm/skinny_gemm_fused_router.cuh
// The fused router of gemm/skinny_gemm_combined_ring.cuh: a pooler + the router in one
// launch (that file's "fused router" has the operating model): the Fuse
// kinds and their arguments, the producer side of a router stage, the consumers' piece
// and the merge warp. KernelConfig is the kernel's Config.

namespace okc::skinny_gemm
{
	enum class Fuse
	{
		None,
		Router,       // + the hi | lo router on the pooler's x (4 stages of 8 units)
		RouterSplit3, // + the hi | lo router on a 3-way split FP32 x (4 half stages of 4 units, m <= 8)
		RouterRows,   // + router rows 2 cta, + 1 over the whole K on the pooler stages' own x (W rides in every slot)
	};

	// The fused router's arguments (empty without FUSE).
	template<Fuse FUSE>
	struct FuseArgs
	{
	};

	template<>
	struct FuseArgs<Fuse::Router>
	{
		const u8* weights; // stage-major hi | lo router stream
		f32* out;          // [m][256] FP32 logits
		f32* partials;     // [32 tiles][4 quarters][32 tokens][8 rows] scratch
		i32* counters;     // arrivals, Router [0, 32), RouterSplit3 [32, 48) (monotonic: the last of every 4 / 8 sums)
	};

	// RouterRows takes its W from the pooler's stream and has no scratch.
	template<>
	struct FuseArgs<Fuse::RouterRows>
	{
		f32* out; // [m][256] FP32 logits
	};

	template<>
	struct FuseArgs<Fuse::RouterSplit3> : FuseArgs<Fuse::Router>
	{
		CUtensorMap x_maps[3]; // hi / mid / lo router input, 4-unit boxes of m rows
	};

	// Producer side of router stage r (0 .. ROUTER_STAGES - 1) of this CTA's piece (tile cta / 4, quarter cta % 4).
	template<class KernelConfig>
	__device__ __forceinline__ void IssueRouterStage(const CUtensorMap* x_map, const FuseArgs<KernelConfig::FUSE>& fuse, i32 cta, i32 router_stage,
		u32 slot_address, u32 full_bar, u32 x_unit_bytes, u64 policy_first, u64 policy_last)
	{
		constexpr i32 ROUTER_TILE_BYTES = KernelConfig::CONSUMERS * 2048; // one tile's hi | lo stage
		if constexpr (KernelConfig::FUSE == Fuse::Router)
		{
			const u8* router_weights = fuse.weights + static_cast<u64>(cta >> 2) * ROUTER_TILE_BYTES;
			const i32 stage = (cta & 3) * 4 + router_stage;
			ptx::MbarArriveExpectTx(full_bar, KernelConfig::UNITS * x_unit_bytes + ROUTER_TILE_BYTES);
			packed12_mma::BulkLoadL2<KernelConfig>(slot_address + KernelConfig::X_BYTES, router_weights + static_cast<u64>(stage) * (32 * ROUTER_TILE_BYTES), ROUTER_TILE_BYTES,
				full_bar, policy_first);
			packed12_mma::TmaLoadL2<KernelConfig>(slot_address, x_map, full_bar, stage * KernelConfig::UNITS, policy_last);
		}
		else
		{
			// tiles 2 (cta >> 3), + 1 (16 rows) over K eighth cta & 7: 2 half stages of each of two stream stages
			const i32 stage = (cta & 7) * 2 + (router_stage >> 1), half = router_stage & 1;
			ptx::MbarArriveExpectTx(full_bar, 3 * 4 * x_unit_bytes + 16384);
#pragma unroll
			for (i32 x_part = 0; x_part < 3; ++x_part)
			{
				packed12_mma::TmaLoadL2<KernelConfig>(slot_address + x_part * 4096, &fuse.x_maps[x_part], full_bar, stage * 8 + half * 4, policy_last);
			}
			const u8* router_weights = fuse.weights + static_cast<u64>(stage) * (32 * ROUTER_TILE_BYTES)
				+ static_cast<u64>(cta >> 3) * (2 * ROUTER_TILE_BYTES) + half * 8192;
#pragma unroll
			for (i32 tile = 0; tile < 2; ++tile)
			{
				packed12_mma::BulkLoadL2<KernelConfig>(
					slot_address + 12288 + tile * 8192, router_weights + tile * ROUTER_TILE_BYTES, 8192, full_bar, policy_first);
			}
		}
	}

	// Consumer side of the fused router: its stages (ring positions at .. at + ROUTER_STAGES - 1) and each warp's
	// partial into the merge scratch (MergeRouterPartials finishes in the merge warp).
	template<class KernelConfig>
	__device__ __forceinline__ void ConsumeRouterStages(i32 first_stage, u32 ring, f32* router_reduce, u32 full_bar0, u32 empty_bar0, u32 merge_bar, u32 x_unit_bytes,
		i32 x_rows, const i32 (&token_row)[KernelConfig::TOKEN_TILES])
	{
		constexpr i32 TOKEN_TILES = KernelConfig::TOKEN_TILES, TOKENS = KernelConfig::TOKENS, K_WARPS = KernelConfig::K_WARPS, STAGES = KernelConfig::STAGES;
		// Router: W_hi, W_lo products; RouterSplit3: x part (W_hi * hi in part 0 of warps 0-3) x router tile
		constexpr i32 ACCUMULATOR_SETS = KernelConfig::FUSE == Fuse::Router ? 2 : 6;
		const i32 thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
		const i32 k_warp = warp % K_WARPS, lane_token = lane >> 2, row_pair = lane & 3, k_half = lane >> 4;
		f32 acc[ACCUMULATOR_SETS][TOKEN_TILES][4];
#pragma unroll
		for (i32 accumulator_set = 0; accumulator_set < ACCUMULATOR_SETS; ++accumulator_set)
		{
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
				acc[accumulator_set][token_tile][0] = acc[accumulator_set][token_tile][1] = acc[accumulator_set][token_tile][2] = acc[accumulator_set][token_tile][3] = 0.f;
			}
		}

		for (i32 ring_stage = first_stage; ring_stage < first_stage + KernelConfig::ROUTER_STAGES; ++ring_stage)
		{
			const i32 slot = ring_stage % STAGES;
			ptx::MbarWaitSpin(full_bar0 + 8 * slot, (ring_stage / STAGES) & 1);
			const u32 slot_address = ring + slot * KernelConfig::SLOT_BYTES;
			if constexpr (KernelConfig::FUSE == Fuse::Router)
			{
				const u32 x_tile = slot_address + k_warp * x_unit_bytes;
				const u32 weight_tile = slot_address + KernelConfig::X_BYTES + warp * 2048 + lane * 32;
				u32 high[8], low[8];
				ptx::LoadSharedV4Unfenced(&high[0], weight_tile);
				ptx::LoadSharedV4Unfenced(&high[4], weight_tile + 16);
				ptx::LoadSharedV4Unfenced(&low[0], weight_tile + 1024);
				ptx::LoadSharedV4Unfenced(&low[4], weight_tile + 1040);
				u32 x_fragments[4][TOKEN_TILES][4];
#pragma unroll
				for (i32 j = 0; j < 4; ++j)
				{
#pragma unroll
					for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
					{
						ptx::LdMatrixX4(&x_fragments[j][token_tile][0],
							x_tile + token_row[token_tile] * 128 + (((2 * j + k_half) ^ ((k_warp * x_rows + token_row[token_tile]) & 7)) << 4));
					}
				}
				packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane);
#pragma unroll
				for (i32 j = 0; j < 4; ++j)
				{
#pragma unroll
					for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
					{
						ptx::MmaBf16(acc[0][token_tile], x_fragments[j][token_tile][0], x_fragments[j][token_tile][1], x_fragments[j][token_tile][2], x_fragments[j][token_tile][3], high[2 * j], high[2 * j + 1]);
						ptx::MmaBf16(acc[1][token_tile], x_fragments[j][token_tile][0], x_fragments[j][token_tile][1], x_fragments[j][token_tile][2], x_fragments[j][token_tile][3], low[2 * j], low[2 * j + 1]);
					}
				}
			}
			else
			{
				const i32 unit = k_warp & 3, part = k_warp >> 2; // unit of the half stage; weight part (0: W_hi, 1: W_lo)
				const u32 weight_tile = slot_address + 12288 + unit * 2048 + part * 1024 + lane * 32;
				u32 weight_fragments[2][8]; // the two router tiles
#pragma unroll
				for (i32 tile = 0; tile < 2; ++tile)
				{
					ptx::LoadSharedV4Unfenced(&weight_fragments[tile][0], weight_tile + tile * 8192);
					ptx::LoadSharedV4Unfenced(&weight_fragments[tile][4], weight_tile + tile * 8192 + 16);
				}
				u32 x_fragments[3][4][TOKEN_TILES][4];
#pragma unroll
				for (i32 x_part = 0; x_part < 3; ++x_part)
				{
#pragma unroll
					for (i32 j = 0; j < 4; ++j)
					{
#pragma unroll
						for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
						{
							ptx::LdMatrixX4(&x_fragments[x_part][j][token_tile][0],
								slot_address + x_part * 4096 + unit * x_unit_bytes + token_row[token_tile] * 128
									+ (((2 * j + k_half) ^ ((unit * x_rows + token_row[token_tile]) & 7)) << 4));
						}
					}
				}
				packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane);
#pragma unroll
				for (i32 j = 0; j < 4; ++j)
				{
#pragma unroll
					for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
					{
#pragma unroll
						for (i32 x_part = 0; x_part < 3; ++x_part)
						{
#pragma unroll
							for (i32 tile = 0; tile < 2; ++tile)
							{
								ptx::MmaBf16(acc[2 * x_part + tile][token_tile], x_fragments[x_part][j][token_tile][0], x_fragments[x_part][j][token_tile][1], x_fragments[x_part][j][token_tile][2],
									x_fragments[x_part][j][token_tile][3], weight_fragments[tile][2 * j], weight_fragments[tile][2 * j + 1]);
							}
						}
					}
				}
			}
		}

		// this warp's K-warp partial to the scratch: Router [K_WARPS][TOKENS][8 rows], RouterSplit3 [K_WARPS][8 tokens][16
		// rows] (tokens >= 8 are not rows of the packed tile); the merge warp takes over
		if constexpr (ACCUMULATOR_SETS == 2)
		{
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
				const i32 row = 2 * row_pair, token = token_tile * 16 + lane_token;
				router_reduce[(k_warp * TOKENS + token) * 8 + row] = acc[0][token_tile][0] + acc[1][token_tile][0];
				router_reduce[(k_warp * TOKENS + token) * 8 + row + 1] = acc[0][token_tile][1] + acc[1][token_tile][1];
				router_reduce[(k_warp * TOKENS + token + 8) * 8 + row] = acc[0][token_tile][2] + acc[1][token_tile][2];
				router_reduce[(k_warp * TOKENS + token + 8) * 8 + row + 1] = acc[0][token_tile][3] + acc[1][token_tile][3];
			}
		}
		else
		{
#pragma unroll
			for (i32 tile = 0; tile < 2; ++tile)
			{
#pragma unroll
				for (i32 element = 0; element < 2; ++element)
				{
					router_reduce[(k_warp * 8 + lane_token) * 16 + tile * 8 + 2 * row_pair + element] =
						(acc[2 + tile][0][element] + acc[4 + tile][0][element]) + acc[tile][0][element]; // the W_hi * hi term last
				}
			}
		}
		__syncwarp();
		if (lane == 0)
		{
			ptx::MbarArrive(merge_bar);
		}
	}

	// The fused router's merge warp (off the consumers' path): once every consumer warp's partial is in the scratch,
	// this CTA's quarter partial -> partials[tile][quarter][TOKENS][8]; the last of the 4 quarters adds them in quarter
	// order (deterministic) and writes the logits.
	template<class KernelConfig>
	__device__ __forceinline__ void MergeRouterPartials(const FuseArgs<KernelConfig::FUSE>& fuse, i32 tokens, i32 cta, const f32* router_reduce, u32 merge_bar)
	{
		constexpr i32 TOKENS = KernelConfig::TOKENS, K_WARPS = KernelConfig::K_WARPS;
		const i32 lane = threadIdx.x & 31;
		ptx::MbarWaitSuspend(merge_bar, 0, packed12_mma::SLEEP_HINT_NS);
		// Router: tile cta / 4 (8 rows) x quarter cta % 4, partials [32 tiles][4][32 tokens][8 rows], counters [0, 32);
		// RouterSplit3: rows 16 (cta / 8) .. + 15 x eighth cta % 8, partials [16][8][8 tokens][16 rows], counters 32 + cta / 8
		constexpr bool SPLIT3 = KernelConfig::FUSE == Fuse::RouterSplit3;
		constexpr i32 K_PARTS = SPLIT3 ? 8 : 4, PIECE_ROWS = SPLIT3 ? 16 : 8, PIECE_FLOATS = SPLIT3 ? 8 * 16 : 32 * 8;
		const i32 tile = SPLIT3 ? cta >> 3 : cta >> 2;
		f32* own_partial = fuse.partials + (static_cast<u64>(tile) * K_PARTS + (cta & (K_PARTS - 1))) * PIECE_FLOATS;
		for (i32 i = lane; i < TOKENS * 8; i += 32)
		{
			f32 sum = 0.f;
#pragma unroll
			for (i32 k_warp = 0; k_warp < K_WARPS; ++k_warp)
			{
				sum += router_reduce[k_warp * TOKENS * 8 + i];
			}
			__stcg(own_partial + i, sum);
		}
		__syncwarp();
		i32 last = 0;
		if (lane == 0)
		{
			last = (ptx::AtomicAddRelease<1>(fuse.counters + (SPLIT3 ? 32 : 0) + tile) & (K_PARTS - 1)) == K_PARTS - 1;
			if (last)
			{
				ptx::FenceAcqRelGpu();
			}
		}
		__syncwarp();
		if (__shfl_sync(0xffffffffu, last, 0))
		{
			const f32* pieces = fuse.partials + static_cast<u64>(tile) * K_PARTS * PIECE_FLOATS;
			for (i32 i = lane; i < tokens * PIECE_ROWS; i += 32)
			{
				f32 sum = 0.f;
#pragma unroll
				for (i32 k_part = 0; k_part < K_PARTS; ++k_part)
				{
					sum += __ldcg(pieces + k_part * PIECE_FLOATS + i);
				}
				fuse.out[static_cast<u64>(i / PIECE_ROWS) * 256 + tile * PIECE_ROWS + (i % PIECE_ROWS)] = sum;
			}
		}
	}
}

'''
    + _CORE_TRACE_HANDLE_CUH
    + r'''// gemm/skinny_gemm_combined_ring.cuh
// Skinny GEMM for m <= 32 with ONE ring of combined stages: out[m][n] = x[m][k] . W^T
// (BF16 or FP32 out)
// on 12-bit weights (packed12_mma_common.cuh).
//
// An n8 tile is the 8 output rows of one mma.m16n8k16.
// Operating model (Config below holds every constant; the problem's instances set them):
//   grid:      n / R CTAs, one per row block of R = ROW_WARPS * N_TILES * 8 rows, each over the WHOLE of K; 1 CTA per
//              SM (__launch_bounds__ min 1, ~70-220 KB shared memory)
//   warps:     CONSUMERS = ROW_WARPS * K_WARPS MMA warps (warp w: row warp w / K_WARPS owns N_TILES n8 tiles, k warp
//              w % K_WARPS owns UNITS_PER_WARP of the stage's 64-k units), then 1 producer warp, then ESCAPE_WARPS
//              escape warps (min(STAGES, 4))
//              then the fused router's merge warp
//   stage:     UNITS = K_WARPS * UNITS_PER_WARP 64-k units: the x tile [UNITS][rows x 128 B] (3-D TMA, 128B swizzle;
//              rows = TOKEN_ROWS, or exactly m when TOKEN_ROWS = 8: the packed small-m layout moves no zero rows)
//              followed by this CTA's weights for those units [CONSUMERS][UNITS_PER_WARP][N_TILES][tile] (one bulk
//              copy); weights are stored stage-major ([stage][row block][...]) so at any moment the whole grid streams
//              one contiguous region of HBM. L2_HINTS (an instance's choice, off by default): weights and escape tables
//              evict_first (read once per call), x evict_last (every CTA re-reads it); slower on the pooler at m 32, which
//              leaves them off
//   pipeline:  STAGES-deep ring; thread 0 issues the first stage(s) (weights first: their latency is the kernel's ramp)
//              and the escape table before initializing the remaining barriers; the producer's lane 0 refills slot s
//              when its empty barrier (CONSUMERS arrivals + the stage's escape warp, or all ESCAPE_WARPS: escapes)
//              completes. Consumers wait on full by busy poll, producer and escape warps with a suspend hint
//   PDL:       programmatic dependent launch, PDL_STAGES > 0: the weights of the first min(PDL_STAGES, STAGES) stages,
//              the escape table and the remaining barriers' setup go out before griddepcontrol.wait (so the producer
//              starts right after it), x (the previous kernel's output) only after it; the consumers trigger the
//              dependent launch after their main loop (TRIGGER > 0: when that many ring stages are left; TRIGGER_AT_ENTRY:
//              at entry)
//   math:      per unit, every shared load first (weights of all n tiles, x fragments of all 4 k steps), then the
//              12-bit decode, then N_TILES x TOKEN_TILES x 4 mma.m16n8k16 into ACCUMULATORS
//              independent accumulator sets (k step j uses set (unit * 4 + j) % ACCUMULATORS: short MMA chains)
//   release:   fence.proxy.async.shared::cta, then lane 0 arrives (ptxas schedules the arrive before the last MMAs, so
//              without the fence it could precede outstanding ldmatrix / LDS reads of the slot; the fence waits for the
//              thread's shared loads while the MMAs stay in flight); right after the shared loads when
//              UNITS_PER_WARP = 1, else after the stage's units
//   escapes:   escape warp e owns the ring positions s with s % ESCAPE_WARPS == e and adds corr[t][row] += delta * x
//              for their table entries in table (k) order, lane t = token, in its own copy (no atomics). Two forms,
//              same sums:
//              OWNER_ESCAPES (one token tile): the owner is the only escape warp on its stages'
//              empty barriers. Before its stage lands it skips the other warps' entries (one ballot per 32) and
//              fetches its own (a 32-entry window) with their x offsets; once the stage lands it copies their x values
//              to registers (lane = entry x token, up to 4 shared loads), releases the slot, and only then adds them.
//              Its waits stay unaliased because it first waits for the slot's previous stage's release (it saw its
//              previous own stage land: ESCAPE_WARPS <= STAGES).
//              Otherwise (two token tiles) every escape warp waits for every stage (the producer never refills a slot
//              before each has seen it, so no parity wait aliases); the owner adds its entries serially before its
//              release, the others skip them serially, so every refill waits on the serial work
//   epilogue:  consumers wait for the escape warps, reduce their K_WARPS partials through the free ring (named
//              barrier 1 over the consumers, twice), then every consumer thread sums 4 rows x 1 token of partials +
//              escape corrections and stores 4 outputs; a nonzero table header y means the rows were permuted for
//              escape balance and the table carries the output row map
//   fused router (a pooler + the router in one launch, FUSE != None; without FUSE none of it compiles). Three forms, all
//              FP32 logits from the router's hi | lo weights:
//              Router (m 9..16): every CTA streams one router piece through the same ring, right after the pooler stages
//              of the PDL prologue (ring positions ROUTER_FIRST_STAGE ..): 4 stages of 8 units on the pooler's x, 8 router
//              rows (tile cta / 4) over one quarter of K (cta % 4) from the router's stage-major hi | lo stream [16
//              stages][32 tiles][8 warps][2048 B] into its own accumulators. Each consumer warp leaves its partial in a
//              scratch and goes on with the pooler stages; the MERGE warp sums them, stores the quarter partial to global
//              scratch and, in the last of the 4 CTAs of a tile (release / acquire counter), adds the quarters in order and
//              writes the logits.
//              RouterSplit3 (m <= 8): the router input is the FP32 activation as an exact 3-way BF16 split (hi = the
//              pooler's x, mid, lo: three x maps); the piece is 16 rows (tiles 2 (cta / 8), + 1) over one eighth of K
//              (cta % 8; the last of 8 CTAs sums, counters 32 + cta / 8), 4 half stages of 4 units: x hi / mid / lo at
//              slot + 0 / 4096 / 8192 and the two tiles' 8 KB of hi | lo weights at slot + 12288 / 20480; warps 0-3 multiply
//              unit (warp & 3) by W_hi, warps 4-7 by W_lo, all six products in FP32, one accumulator per x part and tile,
//              summed with the W_hi * hi term last.
//              RouterRows (m 17..32 on the pooler's own geometry, n / R = 128 CTAs, ROW_WARPS = UNITS_PER_WARP): no router
//              stages; every CTA computes router rows 2 cta, + 1 over the whole K from its pooler stages' x. Its weight
//              copy per stage carries ROUTER_WEIGHT_BYTES more (the pooler stream with each CTA's router W appended: one B
//              tile per unit with n = row 2 cta hi, lo, row 2 cta + 1 hi, lo, lanes 0-15 only); warp (row r, k w)
//              multiplies unit r of its units into two accumulator sets, and the epilogue sums the warps' partials in
//              warp order and stores the logits (no merge warp, no counters).
//              Why three: with the merge on the consumers the router costs more at 1, 8 and 16 tokens, so a merge warp does
//              it; a ring turn costs beyond its bytes, and RouterSplit3 has half the turns of 8 rows over a quarter; at 32
//              tokens a router stage in the ring costs more (every CTA re-reads the same x from L2), and the 8-unit Router
//              layout's 3-stage ring runs behind RouterRows' geometry
// Invariants: m <= TOKEN_ROWS (non-packed: rows m..TOKEN_ROWS - 1 of the x box are TMA zero fill; packed: the
// ldmatrix rows >= m read other data, which only reaches output rows >= m, never stored);
// K / (UNITS * 64) >= STAGES (the PDL prologue issues up to STAGES stages unchecked);
// slots 1024-aligned for the 128B swizzle; ESCAPE_WARPS <= STAGES; the reduction buffer reuses the ring only after every
// stage is consumed and the escape warps are done reading x. M, N, K stay runtime arguments (the stage count is
// K / (UNITS * 64) at run time).

namespace okc::skinny_gemm
{
	// Config TRIGGER: the dependent launch at entry (its CTAs then run their input-independent prologue on the SMs
	// this grid leaves free)
	constexpr i32 TRIGGER_AT_ENTRY = -1;

	// What an instance leaves at its default. An instance derives from this and sets TOKEN_ROWS (x rows per unit in shared
	// memory: 8 = packed, m rows; 16 or 32), N_TILES (n8 weight tiles per consumer warp), ROW_WARPS, K_WARPS,
	// UNITS_PER_WARP, STAGES and ACCUMULATORS; the kernel takes it as Config<Instance>.
	struct ConfigDefaults
	{
		using Out = __nv_bfloat16;              // __nv_bfloat16 or f32
		static constexpr bool L2_HINTS = false; // weights / tables evict_first, x evict_last
		static constexpr i32 PDL_STAGES = 0;    // > 0: a programmatic dependent launch (see PDL above)
		static constexpr Fuse FUSE = Fuse::None;
		// PDL trigger: 0 = after the main loop, > 0 = when this many ring stages are left (the dependent's CTAs then
		// start on the free SMs while the last stages stream), TRIGGER_AT_ENTRY = at entry
		static constexpr i32 TRIGGER = 0;
		static constexpr bool MAX_SHARED_CARVEOUT = false; // cudaSharedmemCarveoutMaxShared: the whole L1 as shared memory
	};

	template<class Instance>
	struct Config : Instance
	{
		using Instance::ACCUMULATORS;
		using Instance::FUSE;
		using Instance::PDL_STAGES;
		using Instance::K_WARPS;
		using Instance::N_TILES;
		using Instance::ROW_WARPS;
		using Instance::STAGES;
		using Instance::TOKEN_ROWS;
		using Instance::UNITS_PER_WARP;
		static constexpr i32 TOKEN_TILES = (TOKEN_ROWS + 15) / 16; // 16-token MMA tiles
		static constexpr bool PACKED_X = TOKEN_ROWS < 16;
		static constexpr i32 CONSUMERS = ROW_WARPS * K_WARPS;
		static constexpr i32 CONSUMER_THREADS = CONSUMERS * 32;
		static constexpr i32 ROWS = ROW_WARPS * N_TILES * 8; // R: rows per CTA
		static constexpr i32 UNITS = K_WARPS * UNITS_PER_WARP;
		static constexpr i32 TILE_BYTES = packed12_mma::TILE_UNIT_BYTES; // 8 rows x 64 k
		static constexpr i32 WEIGHT_BYTES = CONSUMERS * UNITS_PER_WARP * N_TILES * TILE_BYTES;
		static constexpr i32 X_UNIT_BYTES = TOKEN_ROWS * 128;
		static constexpr i32 X_BYTES = UNITS * X_UNIT_BYTES;
		// RouterRows: the stage's router W after the pooler's, per unit [16 lanes][4 k steps][4 BF16] (n = row 2 cta hi,
		// lo, row 2 cta + 1 hi, lo: B-fragment lanes 0-15; lanes 16-31 are the zero columns 4-7)
		static constexpr i32 ROUTER_WEIGHT_BYTES = FUSE == Fuse::RouterRows ? UNITS * 512 : 0;
		static constexpr i32 SLOT_BYTES = (X_BYTES + WEIGHT_BYTES
			+ ROUTER_WEIGHT_BYTES
			+ 1023) & ~1023;
		static constexpr i32 TOKENS = 16 * TOKEN_TILES;
		static constexpr i32 ROW_PITCH = ROWS + ((40 - (ROWS % 32)) % 32); // ROW_PITCH: >= R, = 8 (mod 32)
		static constexpr i32 CORRECTION_PITCH = ROWS + 1;                        // odd: conflict-free per-token updates
		static constexpr i32 CORRECTION_FLOATS = (TOKENS * CORRECTION_PITCH + 3) & ~3;
		static constexpr i32 ESCAPE_WARPS = STAGES >= 4 ? 4 : STAGES;
		// escape warps: only a stage's owner on its empty barrier at one 16-token tile (faster on qkv at m 16), else all of
		// them on every stage (at two tiles the owner-only form is slower on o at m 32; see escapes above)
		static constexpr bool OWNER_ESCAPES = TOKEN_TILES == 1;
		static constexpr i32 ROUTER_STAGES = FUSE == Fuse::Router || FUSE == Fuse::RouterSplit3 ? 4 : 0;
		// ring position of the router stages: right after the pooler stages issued before griddepcontrol.wait
		static constexpr i32 ROUTER_FIRST_STAGE = PDL_STAGES > 1 ? PDL_STAGES : 1;
		static constexpr i32 ROUTER_FLOATS = ROUTER_STAGES > 0 ? K_WARPS * TOKENS * 8
			: FUSE == Fuse::RouterRows                         ? CONSUMERS * TOKENS * 2
															   : 0; // router K-warp / warp reduction
		static constexpr i32 MERGE_WARP = CONSUMERS + 1 + ESCAPE_WARPS; // fused router only
		static constexpr i32 PRODUCER_WARP = CONSUMERS;
		static constexpr i32 FIRST_ESCAPE_WARP = CONSUMERS + 1;
		static constexpr i32 WARPS = CONSUMERS + 1 + ESCAPE_WARPS
			+ (ROUTER_STAGES > 0 ? 1 : 0)
			;
		static constexpr i32 THREADS = WARPS * 32;
		static constexpr i32 TRACE_LANES = WARPS;
		static_assert(ESCAPE_WARPS <= STAGES, "escape warps need ESCAPE_WARPS <= STAGES");
		static_assert(TOKEN_ROWS == 8 || TOKEN_ROWS == 16 || TOKEN_ROWS == 32, "x rows: packed (8) or the MMA tokens");
		static_assert(FUSE == Fuse::None || (FUSE == Fuse::RouterRows && ROW_WARPS == UNITS_PER_WARP)
				|| (UNITS_PER_WARP == 1 && UNITS == 8 && CONSUMERS == 8 && 16384 <= WEIGHT_BYTES
					&& (FUSE == Fuse::Router || TOKEN_ROWS == 8)),
			"fused router: the pooler-like configs only");

		static u64 SharedBytes(i32 table_rows)
		{
			return 1024 + static_cast<u64>(STAGES) * SLOT_BYTES + 16 * STAGES + 32
				+ static_cast<u64>(ESCAPE_WARPS) * CORRECTION_FLOATS * 4
				+ static_cast<u64>(ROUTER_FLOATS) * 4
				+ static_cast<u64>(table_rows) * 8;
		}
	};

	template<class KernelConfig>
	__global__ __launch_bounds__(KernelConfig::THREADS, 1) void SkinnyGemmCombinedRingKernel(const __grid_constant__ CUtensorMap x_map,
		const u8* __restrict__ weights, typename KernelConfig::Out* __restrict__ out, const int2* __restrict__ escape_table, i32 table_rows,
		u32 exponent_base_bytes, i32 tokens, i32 output_rows, i32 k,
		const __grid_constant__ FuseArgs<KernelConfig::FUSE> fuse,
		okc::TraceHandle<KernelConfig::TRACE_LANES> trace)
	{
		constexpr i32 TOKEN_TILES = KernelConfig::TOKEN_TILES, N_TILES = KernelConfig::N_TILES, ACCUMULATORS = KernelConfig::ACCUMULATORS, STAGES = KernelConfig::STAGES;
		constexpr i32 UNITS_PER_WARP = KernelConfig::UNITS_PER_WARP, UNITS = KernelConfig::UNITS, CONSUMERS = KernelConfig::CONSUMERS;
		constexpr i32 ROWS = KernelConfig::ROWS, ROW_PITCH = KernelConfig::ROW_PITCH, CORRECTION_PITCH = KernelConfig::CORRECTION_PITCH, CORRECTION_FLOATS = KernelConfig::CORRECTION_FLOATS, TOKENS = KernelConfig::TOKENS;
		constexpr i32 ESCAPE_WARPS = KernelConfig::ESCAPE_WARPS, SLOT_BYTES = KernelConfig::SLOT_BYTES, WEIGHT_BYTES = KernelConfig::WEIGHT_BYTES;
		constexpr i32 X_BYTES = KernelConfig::X_BYTES, TOKEN_ROWS = KernelConfig::TOKEN_ROWS, TILE_BYTES = KernelConfig::TILE_BYTES;
		constexpr bool PDL = KernelConfig::PDL_STAGES > 0;
		// stages issued by thread 0: 1, or under PDL up to PDL_STAGES
		constexpr i32 PROLOGUE_STAGES =
			PDL ? (KernelConfig::PDL_STAGES < STAGES ? KernelConfig::PDL_STAGES : STAGES) :
			1;
		if constexpr (KernelConfig::TRIGGER == TRIGGER_AT_ENTRY)
		{
			ptx::PdlLaunchDependents();
		}

		extern __shared__ __align__(1024) u8 smem_raw[];
		const u32 smem_raw_address = ptx::SharedAddress(smem_raw);
		const u32 ring = (smem_raw_address + 1023u) & ~1023u; // 128B swizzle needs 1024-aligned slots
		u8* ring_generic = smem_raw + (ring - smem_raw_address);
		const u32 bars = ring + STAGES * SLOT_BYTES;
		const u32 full_bar0 = bars, empty_bar0 = bars + 8 * STAGES, table_bar = bars + 16 * STAGES;
		const u32 escape_done_bar = table_bar + 8;
		const u32 merge_bar = table_bar + 16;
		f32* corrections =
			reinterpret_cast<f32*>(ring_generic + STAGES * SLOT_BYTES + 16 * STAGES + 32); // [ESCAPE_WARPS][TOKENS][CORRECTION_PITCH]
		f32* router_reduce = corrections + ESCAPE_WARPS * CORRECTION_FLOATS;                             // [ROUTER_FLOATS]
		// [table_rows]: header + escapes
		int2* table = reinterpret_cast<int2*>(corrections + ESCAPE_WARPS * CORRECTION_FLOATS
			+ KernelConfig::ROUTER_FLOATS
		);
		f32* partials = reinterpret_cast<f32*>(ring_generic);                              // reuses the drained ring

		const i32 thread = threadIdx.x, warp = thread >> 5, lane = thread & 31;
		const i32 cta = static_cast<i32>(blockIdx.x);
		const i32 x_rows = KernelConfig::PACKED_X ? tokens : TOKEN_ROWS; // x rows per 64-k unit in a slot
		const u32 x_unit_bytes = static_cast<u32>(x_rows) * 128u;
		const u32 stage_bytes = UNITS * x_unit_bytes + WEIGHT_BYTES
			+ KernelConfig::ROUTER_WEIGHT_BYTES
			;
		const i32 stages = k / (UNITS * 64);
		const i32 ring_stages = stages
			+ KernelConfig::ROUTER_STAGES
			;
		// router stages at ring positions [router_at, router_at + ROUTER_STAGES), weight stage `stage` at stage or stage + ROUTER_STAGES
		const i32 router_at = KernelConfig::ROUTER_STAGES > 0 ? (KernelConfig::ROUTER_FIRST_STAGE < stages ? KernelConfig::ROUTER_FIRST_STAGE : stages) : ring_stages;
		// RouterRows' weight copy of a stage is followed by its router W in the same stream
		// one copy per stage: the CTA's weights
		constexpr i32 WEIGHT_COPY_BYTES = WEIGHT_BYTES
			+ KernelConfig::ROUTER_WEIGHT_BYTES
			;
		const u8* weight_source = weights + static_cast<u64>(cta) * WEIGHT_COPY_BYTES;
		const u64 weight_stride = static_cast<u64>(gridDim.x) * WEIGHT_COPY_BYTES;

		if (thread == 0)
		{
			// stage 0 first of all: the first bytes' latency is the ramp of the whole kernel. A weight copy needs only
			// its own barrier; the tensor-map prefetch goes out before it so the x box follows right behind.
			const u64 policy_first = KernelConfig::L2_HINTS ? ptx::EvictFirstPolicy() : 0,
					  policy_last = KernelConfig::L2_HINTS ? ptx::EvictLastPolicy() : 0;
			ptx::PrefetchTensorMapFenced(&x_map);
#pragma unroll 1
			for (i32 i = 0; i < PROLOGUE_STAGES; ++i)
			{
				ptx::MbarInit(full_bar0 + 8 * i, 1);
			}

			ptx::FenceMbarrierInit();
#pragma unroll 1
			for (i32 ring_stage = 0; ring_stage < PROLOGUE_STAGES; ++ring_stage)
			{
				// weights never depend on the previous kernel: under PDL they stream while it finishes; x (its output)
				// only after griddepcontrol.wait
				ptx::MbarArriveExpectTx(full_bar0 + 8 * ring_stage, stage_bytes);
				packed12_mma::BulkLoadL2<KernelConfig>(ring + ring_stage * SLOT_BYTES + X_BYTES, weight_source + static_cast<u64>(ring_stage) * weight_stride, WEIGHT_COPY_BYTES,
					full_bar0 + 8 * ring_stage, policy_first);
			}

			// the escape table is weight data: under PDL it streams before the wait too
			const auto issue_table = [&]
			{
				ptx::MbarInit(table_bar, 1);
				ptx::FenceMbarrierInit();
				ptx::MbarArriveExpectTx(table_bar, table_rows * 8);
				packed12_mma::BulkLoadL2<KernelConfig>(ptx::SharedAddress(table), escape_table + static_cast<u64>(cta) * table_rows, table_rows * 8,
					table_bar, policy_first);
				ptx::MbarInit(escape_done_bar, 32 * ESCAPE_WARPS);
			};
			// the remaining barriers
			const auto init_ring = [&]
			{
#pragma unroll 1
				for (i32 i = 0; i < STAGES; ++i)
				{
					if (i >= PROLOGUE_STAGES)
					{
						ptx::MbarInit(full_bar0 + 8 * i, 1);
					}
					ptx::MbarInit(empty_bar0 + 8 * i, CONSUMERS + (KernelConfig::OWNER_ESCAPES ? 1 : ESCAPE_WARPS));
				}
				if constexpr (KernelConfig::ROUTER_STAGES > 0)
				{
					ptx::MbarInit(merge_bar, CONSUMERS);
				}
				ptx::FenceMbarrierInit();
			};
			// under PDL the barrier setup runs before griddepcontrol.wait (less time between the wait's return and the
			// producer's first refill); without PDL it follows stage 0's x
			if constexpr (PDL)
			{
				issue_table();
				init_ring();
				ptx::PdlWait();
			}

#pragma unroll 1
			for (i32 ring_stage = 0; ring_stage < PROLOGUE_STAGES; ++ring_stage)
			{
				packed12_mma::TmaLoadL2<KernelConfig>(ring + ring_stage * SLOT_BYTES, &x_map, full_bar0 + 8 * ring_stage, ring_stage * UNITS, policy_last);
			}

			if constexpr (!PDL)
			{
				issue_table();
				init_ring();
			}
		}
		__syncthreads();
		if constexpr (PDL)
		{
			ptx::PdlWait(); // every thread: x and the outputs are ours from here
		}

		if (warp == KernelConfig::PRODUCER_WARP)
		{
			if (lane == 0)
			{
				const u64 policy_first = KernelConfig::L2_HINTS ? ptx::EvictFirstPolicy() : 0,
						  policy_last = KernelConfig::L2_HINTS ? ptx::EvictLastPolicy() : 0;
				for (i32 ring_stage = PROLOGUE_STAGES; ring_stage < ring_stages; ++ring_stage)
				{
					const i32 slot = ring_stage % STAGES;
					if (ring_stage >= STAGES)
					{
						ptx::MbarWaitSuspend(empty_bar0 + 8 * slot, ((ring_stage / STAGES) - 1) & 1, packed12_mma::SLEEP_HINT_NS);
					}

					const u32 slot_address = ring + slot * SLOT_BYTES;
					i32 stage = ring_stage;
					if constexpr (KernelConfig::ROUTER_STAGES > 0)
					{
						if (ring_stage >= router_at && ring_stage < router_at + KernelConfig::ROUTER_STAGES)
						{
							IssueRouterStage<KernelConfig>(&x_map, fuse, cta, ring_stage - router_at, slot_address, full_bar0 + 8 * slot, x_unit_bytes,
								policy_first, policy_last);
							continue;
						}
						stage = ring_stage < router_at ? ring_stage : ring_stage - KernelConfig::ROUTER_STAGES;
					}

					ptx::MbarArriveExpectTx(full_bar0 + 8 * slot, stage_bytes);
					packed12_mma::BulkLoadL2<KernelConfig>(slot_address + X_BYTES, weight_source + static_cast<u64>(stage) * weight_stride, WEIGHT_COPY_BYTES,
						full_bar0 + 8 * slot, policy_first);
					packed12_mma::TmaLoadL2<KernelConfig>(slot_address, &x_map, full_bar0 + 8 * slot, stage * UNITS, policy_last);
				}
			}
			__syncwarp();
			return;
		}

		if constexpr (KernelConfig::ROUTER_STAGES > 0)
		{
			if (warp == KernelConfig::MERGE_WARP)
			{
				MergeRouterPartials<KernelConfig>(fuse, tokens, cta, router_reduce, merge_bar);
				return;
			}
		}

		if (warp >= KernelConfig::FIRST_ESCAPE_WARP)
		{
			const i32 escape_warp = warp - KernelConfig::FIRST_ESCAPE_WARP;
			f32* my_corrections = corrections + escape_warp * CORRECTION_FLOATS;
			for (i32 i = lane; i < TOKENS * CORRECTION_PITCH; i += 32)
			{
				my_corrections[i] = 0.f;
			}

			ptx::MbarWaitSuspend(table_bar, 0, packed12_mma::SLEEP_HINT_NS);
			__syncwarp(); // the zeroed copy before any lane's updates
			const i32 count = table[0].x;
			constexpr i32 STAGE_K = UNITS * 64;
			const u32 exponent_base = exponent_base_bytes & 0xFFu;
			if constexpr (KernelConfig::OWNER_ESCAPES)
			{
				// x gather: lane = (entry load_entry, token) with m padded to a power of two (load_entries entries per
				// shared load); a chunk is GATHER_LOADS loads per lane (at most 32 entries: one table window)
				constexpr i32 GATHER_LOADS = 4;
				const i32 tokens_pow2 = 1 << (32 - __clz(tokens - 1)), load_entries = 32 / tokens_pow2;
				const i32 chunk_max = tokens_pow2 >= GATHER_LOADS ? GATHER_LOADS * load_entries : 32;
				const i32 token = lane & (tokens_pow2 - 1), load_entry = lane / tokens_pow2;
				i32 entry = 1; // first table entry not below the current stage (the table is in k order)
				for (i32 ring_stage = escape_warp; ring_stage < ring_stages; ring_stage += ESCAPE_WARPS)
				{
					// ring position s -> weight stage `stage` (router stages: no escapes, the owner only releases them;
					// ROUTER_STAGES = 4 = ESCAPE_WARPS keeps a weight stage's owner at stage % ESCAPE_WARPS)
					i32 stage = ring_stage;
					bool is_router_stage = false;
					if constexpr (KernelConfig::ROUTER_STAGES > 0)
					{
						is_router_stage = ring_stage >= router_at && ring_stage < router_at + KernelConfig::ROUTER_STAGES;
						stage = ring_stage < router_at ? ring_stage : ring_stage - KernelConfig::ROUTER_STAGES;
					}
					const i32 k_begin = stage * STAGE_K, k_end =
						is_router_stage ? k_begin :
						k_begin + STAGE_K;
					const i32 slot = ring_stage % STAGES;
					// before the stage lands: skip the other warps' entries (32 per ballot)
					u32 below_mask;
					do
					{
						const i32 index = entry + lane;
						below_mask = __ballot_sync(0xFFFFFFFFu, index <= count && (table[index].x & 0xFFFF) < k_begin);
						entry += __popc(below_mask);
					} while (below_mask == 0xFFFFFFFFu);

					const u8* x_stage = ring_generic + slot * SLOT_BYTES;
					for (bool landed = false;;)
					{
						// a chunk: the window (32 entries from `entry`, the first n of them in this stage), this lane's x
						// offsets, once the stage has landed its x values to registers (GATHER_LOADS shared loads), the slot
						// released after the last chunk, then the updates in table (k) order with lane = token
						const int2 window = entry + lane <= count ? table[entry + lane] : make_int2(0, 0);
						const i32 stage_entries = __popc(__ballot_sync(0xFFFFFFFFu, entry + lane <= count && (window.x & 0xFFFF) < k_end));
						const i32 chunk = stage_entries < chunk_max ? stage_entries : chunk_max;
						i32 offsets[GATHER_LOADS];
#pragma unroll
						for (i32 load_round = 0; load_round < GATHER_LOADS; ++load_round)
						{
							const i32 k_local = (__shfl_sync(0xFFFFFFFFu, window.x, load_round * load_entries + load_entry) & 0xFFFF) - k_begin;
							const i32 unit = k_local >> 6, column = k_local & 63;
							offsets[load_round] = unit * static_cast<i32>(x_unit_bytes) + token * 128
								+ (((column >> 3) ^ ((unit * x_rows + token) & 7)) << 4) + (column & 7) * 2;
						}

						if (!landed)
						{
							// the slot's previous stage must have been released before this stage's full parity can
							// be waited on (only a stage's owner gates its refill); this stage's release needs this
							// warp, so the empty barrier can't be a phase ahead
							if (ring_stage >= STAGES)
							{
								ptx::MbarWaitSuspend(empty_bar0 + 8 * slot, ((ring_stage / STAGES) - 1) & 1, packed12_mma::SLEEP_HINT_NS);
							}
							ptx::MbarWaitSuspend(full_bar0 + 8 * slot, (ring_stage / STAGES) & 1, packed12_mma::SLEEP_HINT_NS);
							landed = true;
						}

						f32 values[GATHER_LOADS];
#pragma unroll
						for (i32 load_round = 0; load_round < GATHER_LOADS; ++load_round)
						{
							values[load_round] = load_round * load_entries + load_entry < chunk && token < tokens
								? __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(x_stage + offsets[load_round]))
								: 0.f;
						}

						const bool last = stage_entries <= chunk_max && stage_entries < 32;
						if (last)
						{
							packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane);
						}

#pragma unroll 1
						for (i32 j = 0; j < chunk; ++j)
						{
							const i32 row_and_k = __shfl_sync(0xFFFFFFFFu, window.x, j);
							const i32 bits = __shfl_sync(0xFFFFFFFFu, window.y, j);
							// the load round j / load_entries is uniform: select it before the shuffle
							f32 value = values[0];
#pragma unroll
							for (i32 load_round = 1; load_round < GATHER_LOADS; ++load_round)
							{
								value = j >= load_round * load_entries ? values[load_round] : value;
							}
							value = __shfl_sync(0xFFFFFFFFu, value, (j & (load_entries - 1)) * tokens_pow2 + lane);
							if (lane < tokens)
							{
								my_corrections[lane * CORRECTION_PITCH + (row_and_k >> 16)] += packed12_mma::EscapeDelta(static_cast<u32>(bits), exponent_base) * value;
							}
						}

						entry += chunk;
						if (last)
						{
							break;
						}
					}
				}
			}
			else
			{
				// every escape warp waits for every stage; the owner (s % ESCAPE_WARPS) adds its entries
				// serially before its release, the others skip them
				static_assert(KernelConfig::ROUTER_STAGES == 0, "a fused router's stages have no escape warp of their own: one token tile");
				i32 entry = 1;
				for (i32 ring_stage = 0; ring_stage < ring_stages; ++ring_stage)
				{
					const i32 k_begin = ring_stage * STAGE_K, k_end = k_begin + STAGE_K;
					const i32 slot = ring_stage % STAGES;
					ptx::MbarWaitSuspend(full_bar0 + 8 * slot, (ring_stage / STAGES) & 1, packed12_mma::SLEEP_HINT_NS);
					if ((ring_stage % ESCAPE_WARPS) != escape_warp)
					{
						// another warp's stage: skip its entries (the table is in k order) and hand the slot back
						while (entry <= count && (table[entry].x & 0xFFFF) < k_end)
						{
							++entry;
						}

						__syncwarp();
						if (lane == 0)
						{
							ptx::MbarArrive(empty_bar0 + 8 * slot);
						}

						continue;
					}

					packed12_mma::AddStageEscapes<CORRECTION_PITCH>(table, count, entry, k_begin, k_end, lane, tokens, exponent_base, my_corrections,
						ring_generic + slot * SLOT_BYTES,
						[&](i32 k_local)
						{
							const i32 unit = k_local >> 6, column = k_local & 63;
							return unit * x_unit_bytes + lane * 128 + (((column >> 3) ^ ((unit * x_rows + lane) & 7)) << 4)
								+ (column & 7) * 2;
						});

					packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane);
				}
			}

			ptx::MbarArrive(escape_done_bar);
			__syncwarp();
			return;
		}

		// consumers
		const i32 row_warp = warp / KernelConfig::K_WARPS, k_warp = warp % KernelConfig::K_WARPS;
		const i32 lane_token = lane >> 2, row_pair = lane & 3;
		const i32 octet = lane >> 3;
		const i32 k_half = octet >> 1;
		// ldmatrix x4 row addresses: lanes 0-7 / 8-15 / 16-23 / 24-31 address the 8x8 matrices (tokens 0-7, k 0-7),
		// (tokens 8-15, k 0-7), (tokens 0-7, k 8-15), (tokens 8-15, k 8-15) of the 16 x 16 A tile (packed x: tokens
		// 8-15 repeat 0-7)
		i32 token_row[TOKEN_TILES];
#pragma unroll
		for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
		{
			token_row[token_tile] = KernelConfig::PACKED_X ? (lane & 7) : token_tile * 16 + (lane & 7) + 8 * (octet & 1);
		}

		f32 acc[ACCUMULATORS][TOKEN_TILES][N_TILES][4];
		// RouterRows: two accumulator sets (k step parity) of the router's 8-column tile (columns 4-7 stay 0)
		constexpr bool ROUTER_ROWS_FUSED = KernelConfig::FUSE == Fuse::RouterRows;
		f32 router_acc[ROUTER_ROWS_FUSED ? 2 : 1][TOKEN_TILES][4];
#pragma unroll
		for (i32 accumulator_set = 0; accumulator_set < (ROUTER_ROWS_FUSED ? 2 : 1); ++accumulator_set)
		{
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
				router_acc[accumulator_set][token_tile][0] = router_acc[accumulator_set][token_tile][1] = router_acc[accumulator_set][token_tile][2] = router_acc[accumulator_set][token_tile][3] = 0.f;
			}
		}
#pragma unroll
		for (i32 accumulator_set = 0; accumulator_set < ACCUMULATORS; ++accumulator_set)
		{
#pragma unroll
			for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
			{
#pragma unroll
				for (i32 n_tile = 0; n_tile < N_TILES; ++n_tile)
				{
					acc[accumulator_set][token_tile][n_tile][0] = acc[accumulator_set][token_tile][n_tile][1] = acc[accumulator_set][token_tile][n_tile][2] = acc[accumulator_set][token_tile][n_tile][3] = 0.f;
				}
			}
		}

		for (i32 ring_stage = 0; ring_stage < ring_stages; ++ring_stage)
		{
			if constexpr (KernelConfig::ROUTER_STAGES > 0)
			{
				if (ring_stage == router_at)
				{
					ConsumeRouterStages<KernelConfig>(router_at, ring, router_reduce, full_bar0, empty_bar0, merge_bar, x_unit_bytes, x_rows, token_row);
					ring_stage += KernelConfig::ROUTER_STAGES - 1;
					continue;
				}
			}
			const i32 slot = ring_stage % STAGES;
			ptx::MbarWaitSpin(full_bar0 + 8 * slot, (ring_stage / STAGES) & 1);
			if constexpr (PDL && KernelConfig::TRIGGER > 0)
			{
				if (ring_stage == ring_stages - KernelConfig::TRIGGER)
				{
					ptx::PdlLaunchDependents();
				}
			}
			const u32 slot_address = ring + slot * SLOT_BYTES;
#pragma unroll
			for (i32 warp_unit = 0; warp_unit < UNITS_PER_WARP; ++warp_unit)
			{
				const i32 unit = k_warp * UNITS_PER_WARP + warp_unit;
				const u32 x_tile = slot_address + unit * x_unit_bytes;
				const u32 weight_tile = slot_address + X_BYTES + (warp * UNITS_PER_WARP + warp_unit) * N_TILES * TILE_BYTES;
				// every shared load of the unit first (weights of all tiles, x fragments of all 4 k steps)
				uint4 low[N_TILES];
				uint2 codes[N_TILES];
				u32 weight_fragments[N_TILES][8];
				// RouterRows: the row warps of a unit share it out: warp (row r, k w) multiplies unit u = r of its units
				const bool router_unit = ROUTER_ROWS_FUSED && warp_unit == row_warp;
				uint4 router_words[ROUTER_ROWS_FUSED ? 2 : 1] = {};
				if constexpr (ROUTER_ROWS_FUSED)
				{
					if (router_unit && lane < 16)
					{
						const u32 router_tile = slot_address + X_BYTES + WEIGHT_BYTES + unit * 512 + lane * 32;
						router_words[0] = ptx::LoadSharedV4Unfenced(router_tile);
						router_words[1] = ptx::LoadSharedV4Unfenced(router_tile + 16);
					}
				}
				packed12_mma::LoadUnitWeights<N_TILES>(low, codes, weight_tile, lane);
				u32 x_fragments[4][TOKEN_TILES][4];
#pragma unroll
				for (i32 j = 0; j < 4; ++j)
				{
#pragma unroll
					for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
					{
						const u32 x_address =
							x_tile + token_row[token_tile] * 128 + (((2 * j + k_half) ^ ((unit * x_rows + token_row[token_tile]) & 7)) << 4);

						ptx::LdMatrixX4(x_fragments[j][token_tile], x_address);
					}
				}

				if constexpr (UNITS_PER_WARP == 1)
				{
					packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane); // the stage is in registers: release before the math
				}

				packed12_mma::DecodeUnit<N_TILES>(weight_fragments, low, codes, exponent_base_bytes);
				packed12_mma::MultiplyUnit<ACCUMULATORS, TOKEN_TILES, N_TILES>(acc, x_fragments, weight_fragments, warp_unit);

				if (router_unit)
				{
					const u32* router_fragments = reinterpret_cast<const u32*>(router_words);
#pragma unroll
					for (i32 j = 0; j < 4; ++j)
					{
#pragma unroll
						for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
						{
							ptx::MmaBf16(router_acc[j & 1][token_tile], x_fragments[j][token_tile][0], x_fragments[j][token_tile][1], x_fragments[j][token_tile][2], x_fragments[j][token_tile][3], router_fragments[2 * j],
								router_fragments[2 * j + 1]);
						}
					}
				}
			}

			if constexpr (UNITS_PER_WARP > 1)
			{
				packed12_mma::ReleaseSlot(empty_bar0 + 8 * slot, lane);
			}
		}
		if constexpr (PDL && KernelConfig::TRIGGER == 0)
		{
			ptx::PdlLaunchDependents(); // the next kernel may start its prologue
		}

		// epilogue: K warps reduce through the drained ring
		ptx::MbarWaitSpin(escape_done_bar, 0); // escape warps read the ring's x tiles until they are done
		if constexpr (ROUTER_ROWS_FUSED)
		{
			// this warp's router partial (columns 2 row_pair, + 1 = row 2 cta + row_pair hi, lo) -> [CONSUMERS][TOKENS][2 rows]
			if (row_pair < 2)
			{
#pragma unroll
				for (i32 token_tile = 0; token_tile < TOKEN_TILES; ++token_tile)
				{
					const i32 token = token_tile * 16 + lane_token;
					router_reduce[(warp * TOKENS + token) * 2 + row_pair] =
						(router_acc[0][token_tile][0] + router_acc[0][token_tile][1]) + (router_acc[1][token_tile][0] + router_acc[1][token_tile][1]);
					router_reduce[(warp * TOKENS + token + 8) * 2 + row_pair] =
						(router_acc[0][token_tile][2] + router_acc[0][token_tile][3]) + (router_acc[1][token_tile][2] + router_acc[1][token_tile][3]);
				}
			}
		}

		ptx::NamedBarrierSync(1, KernelConfig::CONSUMER_THREADS);
		packed12_mma::StorePartials<TOKEN_TILES, N_TILES, ACCUMULATORS, TOKENS, ROW_PITCH>(partials, acc, row_warp, k_warp, lane_token, row_pair);
		ptx::NamedBarrierSync(1, KernelConfig::CONSUMER_THREADS);

		if constexpr (ROUTER_ROWS_FUSED)
		{
			// FP32 logits of router rows 2 cta, + 1 (the warps' K shares summed in warp order)
			for (i32 index = thread; index < 2 * tokens; index += KernelConfig::CONSUMER_THREADS)
			{
				f32 sum = 0.f;
#pragma unroll
				for (i32 consumer_warp = 0; consumer_warp < CONSUMERS; ++consumer_warp)
				{
					sum += router_reduce[consumer_warp * TOKENS * 2 + index];
				}
				fuse.out[static_cast<u64>(index >> 1) * 256 + 2 * cta + (index & 1)] = sum;
			}
		}

		constexpr i32 ROW_QUADS = ROWS / 4;
#pragma unroll 1
		for (i32 index = thread; index < ROW_QUADS * tokens; index += KernelConfig::CONSUMER_THREADS)
		{
			const i32 token = index / ROW_QUADS, row = (index - token * ROW_QUADS) * 4;
			const float4 row_sums = packed12_mma::SumRows4<ESCAPE_WARPS, KernelConfig::K_WARPS, CORRECTION_FLOATS, CORRECTION_PITCH, TOKENS, ROW_PITCH>(corrections, partials, token, row);

			typename KernelConfig::Out* destination = out + static_cast<u64>(token) * output_rows + cta * ROWS + row;
			// escape-balanced row order: 4-row groups were moved whole, so a group stays contiguous in the output
			if (table[0].y != 0)
			{
				destination = out + static_cast<u64>(token) * output_rows + reinterpret_cast<const i32*>(table + table[0].y)[row];
			}

			if constexpr (sizeof(typename KernelConfig::Out) == 4)
			{
				*reinterpret_cast<float4*>(destination) = row_sums;
			}
			else
			{
				packed12_mma::StoreBf16x4(destination, row_sums);
			}
		}
	}

	// x: [m][k] BF16 (m <= TOKEN_ROWS); out: [m][n]; escape_table: [n / R][table_rows]. Returns the launch's status.
	template<class KernelConfig>
	cudaError_t TryLaunch(const u8* weights, const __nv_bfloat16* x, typename KernelConfig::Out* out, const int2* escape_table, i32 table_rows,
		u32 exponent_base_bytes, i32 tokens, i32 output_rows, i32 k, okc::TraceHandle<KernelConfig::TRACE_LANES> trace, cudaStream_t stream
		, const FuseArgs<KernelConfig::FUSE>& fuse = {}
		)
	{
		// x as 3-D 64-k units: the 128B swizzle puts the ldmatrix reads of 8 consecutive token rows in 8 bank groups
		if constexpr (KernelConfig::MAX_SHARED_CARVEOUT)
		{
			static const bool carveout = []
			{
				OKC_CUDA_CHECK(cudaFuncSetAttribute(
					SkinnyGemmCombinedRingKernel<KernelConfig>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared));
				return true;
			}();
			(void)carveout;
		}

		const CUtensorMap x_map = okc::EncodeBf16Sw128Units(
			x, static_cast<u64>(tokens), static_cast<u64>(k), static_cast<u32>(KernelConfig::PACKED_X ? tokens : KernelConfig::TOKEN_ROWS), KernelConfig::UNITS);
		return okc::Launch<SkinnyGemmCombinedRingKernel<KernelConfig>>(
			okc::LaunchSpec{ dim3(output_rows / KernelConfig::ROWS), dim3(KernelConfig::THREADS), KernelConfig::SharedBytes(table_rows), stream
				, KernelConfig::PDL_STAGES > 0
			},
			x_map, weights, out, escape_table, table_rows, exponent_base_bytes, tokens, output_rows, k,
			fuse,
			trace);
	}

	// TryLaunch for a caller without a status path: a launch error ends the process.
	template<class KernelConfig>
	void Launch(const u8* weights, const __nv_bfloat16* x, typename KernelConfig::Out* out, const int2* escape_table, i32 table_rows,
		u32 exponent_base_bytes, i32 tokens, i32 output_rows, i32 k, okc::TraceHandle<KernelConfig::TRACE_LANES> trace, cudaStream_t stream,
		const FuseArgs<KernelConfig::FUSE>& fuse = {})
	{
		OKC_CUDA_CHECK(TryLaunch<KernelConfig>(weights, x, out, escape_table, table_rows, exponent_base_bytes, tokens, output_rows, k, trace, stream, fuse));
	}

	// Whether a launch with this escape table fits the opt-in shared memory (prepare() falls back otherwise).
	template<class KernelConfig>
	bool Fits(i32 table_rows)
	{
		i32 device = 0, optin_bytes = 0;
		cudaFuncAttributes attributes{};
		OKC_CUDA_CHECK(cudaGetDevice(&device));
		OKC_CUDA_CHECK(cudaDeviceGetAttribute(&optin_bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
		OKC_CUDA_CHECK(cudaFuncGetAttributes(&attributes, SkinnyGemmCombinedRingKernel<KernelConfig>));
		return KernelConfig::SharedBytes(table_rows) + attributes.sharedSizeBytes <= static_cast<u64>(optin_bytes);
	}

	// The packing geometry of an instance, the one source for prepare(): rows per CTA, n8 tiles per warp, row warps, K
	// warps, units per warp (_skinny_gemm_stream's rows_per_cta .. units_per_warp).
	template<class KernelConfig>
	std::vector<int64_t> PackingGeometry()
	{
		return { KernelConfig::ROWS, KernelConfig::N_TILES, KernelConfig::ROW_WARPS, KernelConfig::K_WARPS, KernelConfig::UNITS_PER_WARP };
	}
}

// skinny_gemm_instances.cu
// The T <= 32 chain's skinny GEMMs (12-bit qkv / o / unpooler, the fused pooler
// + hi | lo FP32 router). Entry points take raw pointers (int64) and the CUDA
// stream; `index` is the instance's position in INSTANCES below = the index
// column of _SKINNY_GEMM_INSTANCES in the host code (change both together;
// skinny_gemm_geometry gives the host each instance's packing geometry).

namespace
{
	namespace skinny_gemm = okc::skinny_gemm;
	using Bf16 = __nv_bfloat16;

	// Every launch of these instances is a programmatic dependent launch (2
	// weight stages before griddepcontrol.wait; the unpooler behind the MoE at
	// 9..16 tokens: 3 of its 5, because all 5 runs about 0.5% slower) with L2
	// hints. Stages, pre-wait stages and triggers are set per shape for speed;
	// none of them changes a value
	struct ChainDefaults : skinny_gemm::ConfigDefaults
	{
		static constexpr i32 PDL_STAGES = 2;
		static constexpr bool L2_HINTS = true;
	};

	struct QkvLayout : ChainDefaults
	{
		static constexpr i32 N_TILES = 3;
		static constexpr i32 ROW_WARPS = 1;
		static constexpr i32 K_WARPS = 4;
		static constexpr i32 UNITS_PER_WARP = 2;
		static constexpr i32 ACCUMULATORS = 1;
	};

	struct QkvTokens8 : QkvLayout
	{
		static constexpr i32 TOKEN_ROWS = 8;
		static constexpr i32 STAGES = 6;
		static constexpr i32 TRIGGER = 8;
	};

	struct QkvTokens16 : QkvLayout
	{
		static constexpr i32 TOKEN_ROWS = 16;
		static constexpr i32 STAGES = 5;
		static constexpr i32 TRIGGER = 4;
	};

	struct QkvTokens32 : QkvLayout
	{
		static constexpr i32 TOKEN_ROWS = 32;
		static constexpr i32 STAGES = 4;
		static constexpr i32 PDL_STAGES = 1;
		static constexpr i32 TRIGGER = 4;
	};

	// the qkv triggering its dependents early, so the attention CTAs run their
	// input-only prologue on the SMs this grid leaves free: bf16 at m = 1 (the
	// split-KV attention of a full layer) with 14 of 16 stages left, fp32 at m
	// <= 8 (batch 1 verify's self-gather window attention) at entry
	struct QkvTokens8EarlyBf16 : QkvTokens8
	{
		static constexpr i32 TRIGGER = 14;
	};

	struct QkvTokens8EarlyF32 : QkvTokens8
	{
		using Out = f32;
		static constexpr i32 TRIGGER = skinny_gemm::TRIGGER_AT_ENTRY;
	};

	// fp32 qkv at m 16 / 32 (sliding decode, self-gather
	// DecodeAttentionKernel): the attention launches with 10 of 16 stages left,
	// so its CTAs issue their K/V gathers before the qkv ends; m 16: a 4-slot
	// ring (144 KB) and the whole 228 KB as shared memory, so one 75 KB
	// attention CTA fits beside each qkv CTA and all 128 start early
	struct QkvTokens16F32 : QkvTokens16
	{
		using Out = f32;
		static constexpr i32 STAGES = 4;
		static constexpr i32 PDL_STAGES = 1;
		static constexpr i32 TRIGGER = 10;
		static constexpr bool MAX_SHARED_CARVEOUT = true;
	};

	struct QkvTokens32F32 : QkvTokens32
	{
		using Out = f32;
		static constexpr i32 TRIGGER = 10;
	};

	struct OLayout : ChainDefaults
	{
		static constexpr i32 N_TILES = 4;
		static constexpr i32 ROW_WARPS = 1;
		static constexpr i32 K_WARPS = 4;
		static constexpr i32 UNITS_PER_WARP = 1;
		static constexpr i32 STAGES = 4;
		static constexpr i32 ACCUMULATORS = 2;
		static constexpr i32 TRIGGER = 2;
	};

	struct OProjectionTokens8 : OLayout
	{
		static constexpr i32 TOKEN_ROWS = 8;
	};

	struct OProjectionTokens16 : OLayout
	{
		static constexpr i32 TOKEN_ROWS = 16;
	};

	// the pooler's layout at T 17..32 too (PoolerRouterTokens32): 4 KB x units at 32 rows make 8-unit stages too big for a deep ring
	struct TwoByTwoLayout : ChainDefaults
	{
		static constexpr i32 TOKEN_ROWS = 32;
		static constexpr i32 N_TILES = 2;
		static constexpr i32 ROW_WARPS = 2;
		static constexpr i32 K_WARPS = 2;
		static constexpr i32 UNITS_PER_WARP = 2;
		static constexpr i32 ACCUMULATORS = 1;
	};

	struct OProjectionTokens32 : TwoByTwoLayout
	{
		static constexpr i32 STAGES = 3;
		static constexpr i32 TRIGGER = skinny_gemm::TRIGGER_AT_ENTRY;
	};

	// the 1024-row slice of T <= 8
	struct UnpoolerSliceTokens8 : ChainDefaults
	{
		static constexpr i32 TOKEN_ROWS = 8;
		static constexpr i32 N_TILES = 1;
		static constexpr i32 ROW_WARPS = 1;
		static constexpr i32 K_WARPS = 8;
		static constexpr i32 UNITS_PER_WARP = 2;
		static constexpr i32 STAGES = 4;
		static constexpr i32 ACCUMULATORS = 2;
		static constexpr i32 TRIGGER = 3;
	};

	struct UnpoolerTokens16 : ChainDefaults
	{
		static constexpr i32 TOKEN_ROWS = 16;
		static constexpr i32 N_TILES = 4;
		static constexpr i32 ROW_WARPS = 1;
		static constexpr i32 K_WARPS = 4;
		static constexpr i32 UNITS_PER_WARP = 1;
		static constexpr i32 STAGES = 5;
		static constexpr i32 ACCUMULATORS = 2;
		static constexpr i32 PDL_STAGES = 3;
		static constexpr i32 TRIGGER = 1;
	};

	struct UnpoolerTokens32 : ChainDefaults
	{
		static constexpr i32 TOKEN_ROWS = 32;
		static constexpr i32 N_TILES = 4;
		static constexpr i32 ROW_WARPS = 2;
		static constexpr i32 K_WARPS = 2;
		static constexpr i32 UNITS_PER_WARP = 2;
		static constexpr i32 STAGES = 3;
		static constexpr i32 ACCUMULATORS = 1;
	};

	struct PoolRouteLayout : ChainDefaults
	{
		static constexpr i32 N_TILES = 4;
		static constexpr i32 ROW_WARPS = 1;
		static constexpr i32 K_WARPS = 8;
		static constexpr i32 UNITS_PER_WARP = 1;
		static constexpr i32 ACCUMULATORS = 2;
		static constexpr i32 PDL_STAGES = 3;
		static constexpr i32 TRIGGER = 2;
	};

	struct PoolerRouterTokens16 : PoolRouteLayout
	{
		static constexpr i32 TOKEN_ROWS = 16;
		static constexpr i32 STAGES = 5;
		static constexpr skinny_gemm::Fuse FUSE = skinny_gemm::Fuse::Router;
	};

	struct PoolerRouterTokens8 : PoolRouteLayout
	{
		static constexpr i32 TOKEN_ROWS = 8;
		static constexpr i32 STAGES = 6;
		static constexpr skinny_gemm::Fuse FUSE = skinny_gemm::Fuse::RouterSplit3;
	};

	// T 17..32: each CTA also computes router rows 2 cta, + 1 over the whole K from the x its pooler stages hold
	struct PoolerRouterTokens32 : TwoByTwoLayout
	{
		static constexpr i32 STAGES = 5;
		static constexpr skinny_gemm::Fuse FUSE = skinny_gemm::Fuse::RouterRows;
	};

	struct Args
	{
		const u8* weights;
		const Bf16* x;
		void* out;
		const int2* table;
		i32 table_rows;
		u32 base4;
		i32 token_rows, out_columns, k_columns;
		cudaStream_t stream;
		skinny_gemm::FuseArgs<skinny_gemm::Fuse::Router> router; // pooler + router only
		const Bf16* x_split;                     // RouterSplit3: the mid / lo parts of the router input, [2][8][8192]
	};

	template<class Config>
	void Run(const Args& args)
	{
		skinny_gemm::FuseArgs<Config::FUSE> fuse{};
		if constexpr (Config::FUSE == skinny_gemm::Fuse::RouterRows)
		{
			fuse.out = args.router.out;
		}
		else if constexpr (Config::FUSE != skinny_gemm::Fuse::None)
		{
			static_cast<skinny_gemm::FuseArgs<skinny_gemm::Fuse::Router>&>(fuse) = args.router;
		}

		if constexpr (Config::FUSE == skinny_gemm::Fuse::RouterSplit3)
		{
			const Bf16* parts[3] = { args.x, args.x_split, args.x_split + 8 * 8192 };
			for (i32 i = 0; i < 3; ++i)
			{
				fuse.x_maps[i] = okc::EncodeBf16Sw128Units(parts[i], static_cast<u64>(args.token_rows), 8192, static_cast<u32>(args.token_rows), 4);
			}
		}

		skinny_gemm::Launch<Config>(args.weights, args.x, static_cast<typename Config::Out*>(args.out), args.table, args.table_rows, args.base4, args.token_rows, args.out_columns, args.k_columns, {},
			args.stream, fuse);
	}

	struct Instance
	{
		void (*run)(const Args&);
		bool (*fits)(i32 table_rows);
		std::vector<int64_t> (*geometry)();
	};

	template<class Layout>
	constexpr Instance Make()
	{
		using Config = skinny_gemm::Config<Layout>;
		return Instance{ &Run<Config>, &skinny_gemm::Fits<Config>, &skinny_gemm::PackingGeometry<Config> };
	}

	// LayoutM1 at m = 1, else Layout (same geometry, so one packed stream and
	// one fits test)
	template<class Layout, class LayoutM1>
	void RunM1(const Args& args)
	{
		if (args.token_rows == 1)
		{
			Run<skinny_gemm::Config<LayoutM1>>(args);
		}
		else
		{
			Run<skinny_gemm::Config<Layout>>(args);
		}
	}

	template<class Layout, class LayoutM1>
	constexpr Instance MakeM1()
	{
		using Config = skinny_gemm::Config<Layout>;
		return Instance{ &RunM1<Layout, LayoutM1>, &skinny_gemm::Fits<Config>, &skinny_gemm::PackingGeometry<Config> };
	}

	constexpr Instance INSTANCES[] = {
		Make<OProjectionTokens8>(),
		Make<OProjectionTokens16>(),
		Make<OProjectionTokens32>(),
		Make<UnpoolerSliceTokens8>(),
		Make<UnpoolerTokens16>(),
		Make<UnpoolerTokens32>(),
		MakeM1<QkvTokens8, QkvTokens8EarlyBf16>(),
		Make<QkvTokens16>(),
		Make<QkvTokens32>(),
		Make<QkvTokens8EarlyF32>(),
		Make<QkvTokens16F32>(),
		Make<QkvTokens32F32>(),
		Make<PoolerRouterTokens16>(),
		Make<PoolerRouterTokens8>(),
		Make<PoolerRouterTokens32>(),
	};
}

// out [m][n] = x [m][k] . W^T for one instance
void skinny_gemm_run(int64_t index, int64_t weights, int64_t x, int64_t out, int64_t table, int64_t table_rows, int64_t base4, int64_t token_rows,
	int64_t out_columns, int64_t k_columns, int64_t stream)
{
	INSTANCES[index].run(Args{ reinterpret_cast<const u8*>(weights), reinterpret_cast<const Bf16*>(x), reinterpret_cast<void*>(out),
		reinterpret_cast<const int2*>(table), static_cast<i32>(table_rows), static_cast<u32>(base4), static_cast<i32>(token_rows),
		static_cast<i32>(out_columns), static_cast<i32>(k_columns), reinterpret_cast<cudaStream_t>(stream), {}, nullptr });
}

// pooler bf16 [m][4096] and router logits fp32 [m][256] in one launch (PoolRoute instances; x_split only for m <= 8; the
// m 17..32 instance takes its router W from its own stream and ignores router_weights / partials / counters)
void skinny_gemm_pooler_router_run(int64_t index, int64_t weights, int64_t router_weights, int64_t x, int64_t x_split, int64_t out,
	int64_t router_out, int64_t table, int64_t table_rows, int64_t base4, int64_t partials, int64_t counters, int64_t token_rows,
	int64_t stream)
{
	const skinny_gemm::FuseArgs<skinny_gemm::Fuse::Router> router{ reinterpret_cast<const u8*>(router_weights), reinterpret_cast<f32*>(router_out),
		reinterpret_cast<f32*>(partials), reinterpret_cast<i32*>(counters) };
	INSTANCES[index].run(Args{ reinterpret_cast<const u8*>(weights), reinterpret_cast<const Bf16*>(x), reinterpret_cast<void*>(out),
		reinterpret_cast<const int2*>(table), static_cast<i32>(table_rows), static_cast<u32>(base4), static_cast<i32>(token_rows), 4096,
		8192, reinterpret_cast<cudaStream_t>(stream), router, reinterpret_cast<const Bf16*>(x_split) });
}

// whether instance `index` fits the opt-in shared memory with an escape table of table_rows entries
bool skinny_gemm_fits(int64_t index, int64_t table_rows)
{
	return INSTANCES[index].fits(static_cast<i32>(table_rows));
}

// the packing geometry of instance `index`: rows per CTA, n8 tiles per warp, row warps, K warps, units per warp
std::vector<int64_t> skinny_gemm_geometry(int64_t index)
{
	return INSTANCES[index].geometry();
}

'''
)
_SKINNY_GEMM_DECLARATIONS = r'''// skinny_gemm_declarations.cpp
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <stdint.h>

#include <vector>

void skinny_gemm_run(int64_t index, int64_t weights, int64_t x, int64_t out, int64_t table, int64_t table_rows, int64_t base4, int64_t m,
	int64_t n, int64_t k, int64_t stream);
void skinny_gemm_pooler_router_run(int64_t index, int64_t weights, int64_t router_weights, int64_t x, int64_t x_split, int64_t out,
	int64_t router_out, int64_t table, int64_t table_rows, int64_t base4, int64_t partials, int64_t counters, int64_t m,
	int64_t stream);
bool skinny_gemm_fits(int64_t index, int64_t table_rows);
std::vector<int64_t> skinny_gemm_geometry(int64_t index);

'''

# (layer, token rows) -> (instance index in the skinny GEMM source's INSTANCES, rows);
# the instance's packing geometry comes from skinny_gemm_geometry. qkv_f32: the qkv
# with an FP32 output (the self-gather attention reads FP32); pool_route: the
# pooler + router in one launch (m <= 8: on the exact 3-way split of the FP32
# router input; m 17..32: router rows in the pooler's stream, see
# _skinny_gemm_router_rows); router: no instance of its own, the hi | lo stream
# the m <= 16 pool_route reads; unpooler at 8 tokens: SGLang's 1024-row slice.
_SKINNY_GEMM_INSTANCES = {
    ("o", 8): (0, 8192),
    ("o", 16): (1, 8192),
    ("o", 32): (2, 8192),
    ("router", 32): (None, 256),
    ("unpooler", 8): (3, 1024),
    ("unpooler", 16): (4, 8192),
    ("unpooler", 32): (5, 8192),
    ("qkv_gate", 8): (6, 2304),
    ("qkv_gate", 16): (7, 2304),
    ("qkv_gate", 32): (8, 2304),
    ("qkv_f32", 8): (9, 2304),
    ("qkv_f32", 16): (10, 2304),
    ("qkv_f32", 32): (11, 2304),
    ("pool_route", 16): (12, 4096),
    ("pool_route", 8): (13, 4096),
    ("pool_route", 32): (14, 4096),
}
# skinny_gemm_geometry's fields for the hi | lo stream: rows per CTA, n8 tiles per warp, row warps, K warps, units per warp
_SKINNY_GEMM_ROUTER_GEOMETRY = (8, 1, 1, 8, 1)
_SKINNY_GEMM_WEIGHT = {"qkv_f32": "qkv_gate", "pool_route": "pooler"}


def _skinny_gemm_token_rows(m):
    return 8 if m <= 8 else 16 if m <= 16 else 32


def _skinny_gemm_router_rows(stream, hi, lo):
    """The T = 32 pooler stream [32 stages][128 CTAs][12 KB] with each CTA's router W appended per stage: router rows
    2c, 2c + 1 of CTA c as one 8-column B tile (W_hi, W_lo of row 2c, then of 2c + 1, 4 zero columns), lanes 0-15 of
    its tile-units: [4 units][16 lanes][16 BF16] = 2 KB (the kernel's Fuse::RouterRows)."""
    pair = torch.zeros((128, 8, hi.shape[1]), dtype=torch.bfloat16, device=hi.device)
    pair[:, 0], pair[:, 1], pair[:, 2], pair[:, 3] = hi[0::2], lo[0::2], hi[1::2], lo[1::2]
    rows = (
        _skinny_gemm_tileunits(pair.view(1024, -1))[:, :, :16].reshape(128, 32, 4 * 16 * 16).transpose(0, 1)
    )
    return torch.cat(
        [stream.view(32, 128, -1), rows.contiguous().view(torch.uint8).view(32, 128, -1)], dim=2
    ).contiguous()


def _skinny_gemm_prepare(weights, hi, lo):
    """weights: qkv_gate / o / pooler / unpooler (bf16 [N, K]); hi, lo: the router's BF16 pair. Returns
    {(layer, token rows): (instance index, stream, escape table, table rows, base_bytes)} plus the fused router's partials /
    counters, or None if a weight does not pack (a qkv instance is only left out: the qkv falls back to torch.mm).
    """
    extension = _EXT["skinny_gemm"]
    dev = weights["o"].device
    st, compressed_layers, packs = {}, {}, {}
    for key, (index, rows) in _SKINNY_GEMM_INSTANCES.items():
        layer = _SKINNY_GEMM_WEIGHT.get(key[0], key[0])
        geometry = (
            rows,
            *(_SKINNY_GEMM_ROUTER_GEOMETRY if index is None else extension.skinny_gemm_geometry(index)),
        )
        geometry_key = (layer, *geometry)
        if geometry_key not in packs:
            if layer == "router":  # hi | lo tile-units side by side (BF16 as they are, no escapes)
                tile_unit_bytes = torch.cat(
                    [
                        _skinny_gemm_tileunits(t).contiguous().view(torch.uint8).reshape(32, 128, 1024)
                        for t in (hi, lo)
                    ],
                    dim=-1,
                )
                packs[geometry_key] = (
                    _skinny_gemm_stream(tile_unit_bytes, *geometry),
                    torch.zeros(1, dtype=torch.int32, device=dev),
                    0,
                    0,
                )
            else:
                if layer not in compressed_layers:
                    compressed_layers[layer] = _skinny_gemm_compress(weights[layer].contiguous())
                compressed = compressed_layers[layer]
                packs[geometry_key] = (
                    None
                    if compressed is None
                    else (
                        _skinny_gemm_stream(compressed["packed"], *geometry),
                        *_skinny_gemm_table(compressed, *geometry[:2]),
                        compressed["base_bytes"],
                    )
                )
        pack = packs[geometry_key]
        if key == ("pool_route", 32) and pack is not None:
            pack = (_skinny_gemm_router_rows(pack[0], hi, lo), *pack[1:])
        # (or escapes beyond its shared memory)
        if pack is None or (index is not None and not extension.skinny_gemm_fits(index, pack[2])):
            if layer == "qkv_gate":
                continue
            return None
        st[key] = (index, *pack)
    st["fused_router_partials"] = torch.empty(32 * 4 * 32 * 8, dtype=torch.float32, device=dev)
    # monotonic arrival counters: [0, 32) the T = 16 router (+4 per tile and launch), [32, 48) the split T <= 8 router (+8)
    st["fused_router_counters"] = torch.zeros(48, dtype=torch.int32, device=dev)
    return st


def _skinny_gemm_run(st, x, layer, out):
    """out [m, n] = x [m, k] . W^T (bf16 out; fp32 for qkv_f32), m <= 32 (a PDL launch: skinny_gemm_instances.cu)."""
    m, k = x.shape
    index, w, table, rows, base_bytes = st[(layer, _skinny_gemm_token_rows(m))]
    _EXT["skinny_gemm"].skinny_gemm_run(
        index,
        w.data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        table.data_ptr(),
        rows,
        base_bytes,
        m,
        out.shape[1],
        k,
        torch.cuda.current_stream().cuda_stream,
    )


def _skinny_gemm_run_pooler_router(st, x, x_split, out, logits):
    """pooler bf16 [m, 4096] and router logits fp32 [m, 256] (W_hi + W_lo summed) in ONE launch, m <= 32; m <= 8: the
    router input is x + x_split (mid, lo) [2, 8, 8192], the exact split of the FP32 activation."""
    m = x.shape[0]
    index, w, table, rows, base_bytes = st[("pool_route", _skinny_gemm_token_rows(m))]
    _EXT["skinny_gemm"].skinny_gemm_pooler_router_run(
        index,
        w.data_ptr(),
        st[("router", 32)][1].data_ptr(),
        x.data_ptr(),
        x_split.data_ptr(),
        out.data_ptr(),
        logits.data_ptr(),
        table.data_ptr(),
        rows,
        base_bytes,
        st["fused_router_partials"].data_ptr(),
        st["fused_router_counters"].data_ptr(),
        m,
        torch.cuda.current_stream().cuda_stream,
    )


# The decoder layer: the chain, then the wide path.
HIDDEN = 8192
D_EXPERT = 4096
TOP_K = 8
MMA_TILE_K = 256
CHAIN_MAX_TOKENS = 32  # T > 32: the wide path

# The state's activation buffers and the stream kernel's largest launch here (sizes its intermediate and output rows).
MAX_TOKENS = 256
# Above MAX_TOKENS _wide_kernel_fn allocates those buffers per call; up to here the shared split-KV workspace never has to grow.
WIDE_MAX_TOKENS = 1024


_BOUNDARY_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/extension.h>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + r'''// layer_boundaries.cu
// The layer's boundary kernels: the two residual boundaries and the top-8
// routing + pre-expert norm, between the GEMMs of the chain and the wide path.
// Every kernel works on one token row of 8192 hidden columns (4096 pooled):
//   boundary 1:  s1 = alpha1 stream + beta1 rx a,        h = bf16(rs s1 w_pre_ffn)
//   final:       s2 = alpha2 s1 + beta2 rf (f w_post_ffn),       hidden = bf16(rs2 s2 w_next)
//   pre-expert:  x = bf16(rms(pooled) w_pre_expert); top-8 of sigmoid(logit / sqrt(32)) + bias, weights normalized
// rx / rf = rsqrt(mean(v^2) + 1e-8) of the GEMM output, rs = rsqrt(mean(s^2) +
// 1e-5) of the new residual stream, from four per-token moments A = sum v^2, B
// = sum (alpha s)^2, C = sum alpha beta s v, D = sum (beta v)^2 (sum s'^2 = B +
// 2 r C + r^2 D), so one reduction serves both norms. s1 is held in FP16
// between the two boundaries, in the first half of its FP32-sized buffer. h
// comes from the FP32 value, so the router and pooler do not see the rounding;
// s2 and the next attention input do. Elements of 65520 or more become Inf and
// nothing clamps them: alpha^2 + beta^2 = 1 preserves the stream's rms, not
// each element. Below 2^-14 they lose relative precision, and below about 2^-25
// they become 0.
//
// This math, by path: the cluster kernels and BoundaryTokenKernel here,
// boundary_epilogue.cuh, the sliding-layer kernel's stages (its U, C2, D2,
// moment_b are A, C, D, B of the FFN boundary).
//
// The chain (T <= 32, PDL): cluster kernels, 128 threads x 8 columns per CTA,
// one cluster per token (8 CTAs for the 8192-wide boundaries, 4 for the
// 4096-wide pre-expert norm). Each CTA reduces its partial moments in shared
// memory, then the cluster all-reduce: thread r < CLUSTER_CTAS pushes the CTA's
// partial into slot [rank] of CTA r with st.async, which completes tx bytes on
// CTA r's mbarrier; each CTA waits for its CLUSTER_CTAS partials and sums them
// in rank order (the same sum in every CTA). The mbarrier is initialized at
// kernel entry with its whole byte count expected (one arrival) and a relaxed
// cluster arrive publishes it; ClusterWait before the push guarantees every
// peer's barrier exists. Each barrier is used once per launch (phase 0). The
// kernels trigger their PDL dependents early (before / right after
// griddepcontrol.wait); the per-column vectors load before the wait.
//
// The wide path (T > 32): most boundaries at T = 128 / 256 run inside a GEMM's
// epilogue (boundary_epilogue.cuh). What's left runs here: one CTA per token,
// 1024 threads x 8 columns, plain launches behind cuBLAS (ffn_boundary_token:
// PDL behind the T = 128 packed12 unpooler); the top-8 kernel runs 256 threads
// when it is a PDL launch or above 132 tokens (two waves of 1024-thread CTAs
// cost more).

namespace decode_layer
{
	namespace ptx = okc::ptx;

	constexpr i32 HIDDEN_DIM = 8192;
	constexpr i32 POOLED_DIM = 4096;
	constexpr i32 FUSED_COLUMNS = 4608; // the wide path's fused GEMM row: pooled [4096] | router hi [256] | router lo [256]

	__device__ __forceinline__ f32 WarpSum(f32 value)
	{
#pragma unroll
		for (i32 offset = 16; offset; offset >>= 1)
		{
			value += __shfl_xor_sync(0xffffffffu, value, offset);
		}

		return value;
	}

	// sum over the CTA's WARPS warps (every thread gets it); warp_sums: WARPS floats
	template<i32 WARPS>
	__device__ __forceinline__ f32 BlockSum(f32 value, f32* warp_sums)
	{
		value = WarpSum(value);
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		__syncthreads();
		if (lane == 0)
		{
			warp_sums[warp] = value;
		}

		__syncthreads();
		f32 sum = 0.f;
#pragma unroll
		for (i32 i = 0; i < WARPS; ++i)
		{
			sum += warp_sums[i];
		}

		return sum;
	}

	// four sums in one block reduction (one shared-memory round trip instead of four); warp_sums: WARPS float4
	template<i32 WARPS>
	__device__ __forceinline__ float4 BlockSum4(f32 a, f32 b, f32 c, f32 d, float4* warp_sums)
	{
		a = WarpSum(a);
		b = WarpSum(b);
		c = WarpSum(c);
		d = WarpSum(d);
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		if (lane == 0)
		{
			warp_sums[warp] = make_float4(a, b, c, d);
		}

		__syncthreads();
		float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (i32 i = 0; i < WARPS; ++i)
		{
			const float4 warp_total = warp_sums[i];
			sum.x += warp_total.x;
			sum.y += warp_total.y;
			sum.z += warp_total.z;
			sum.w += warp_total.w;
		}

		return sum;
	}

	// the cluster kernels' form: v[4] in place, warp_sums: 4 WARPS floats
	template<i32 WARPS>
	__device__ __forceinline__ void BlockSum4(f32 (&values)[4], f32* warp_sums)
	{
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			values[i] = WarpSum(values[i]);
		}

		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		if (lane == 0)
		{
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				warp_sums[warp * 4 + i] = values[i];
			}
		}

		__syncthreads();
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			f32 sum = 0.f;
#pragma unroll
			for (i32 k = 0; k < WARPS; ++k)
			{
				sum += warp_sums[k * 4 + i];
			}

			values[i] = sum;
		}
	}

	// rx = rsqrt(mean(v^2) + 1e-8), rs = rsqrt(mean(s'^2) + 1e-5) from the four token moments (file header)
	__device__ __forceinline__ void ResidualNorms(f32 a, f32 b, f32 c, f32 d, f32& rx, f32& rs)
	{
		rx = rsqrtf(a * (1.f / HIDDEN_DIM) + 1e-8f);
		rs = rsqrtf(fmaxf(b + 2.f * rx * c + rx * rx * d, 0.f) * (1.f / HIDDEN_DIM) + 1e-5f);
	}

	__device__ __forceinline__ void Load8(const f32* source, f32* values)
	{
		const float4 low = *reinterpret_cast<const float4*>(source), high = *reinterpret_cast<const float4*>(source + 4);
		values[0] = low.x;
		values[1] = low.y;
		values[2] = low.z;
		values[3] = low.w;
		values[4] = high.x;
		values[5] = high.y;
		values[6] = high.z;
		values[7] = high.w;
	}

	__device__ __forceinline__ void Unpack8(uint4 packed, f32* values)
	{
		const u32 words[4] = { packed.x, packed.y, packed.z, packed.w };
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float2 pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
			values[2 * i] = pair.x;
			values[2 * i + 1] = pair.y;
		}
	}

	__device__ __forceinline__ void Load8(const __nv_bfloat16* source, f32* values)
	{
		Unpack8(*reinterpret_cast<const uint4*>(source), values);
	}

	// a value the previous kernel of the chain wrote (L2, not the non-coherent path)
	__device__ __forceinline__ void Load8Cg(const __nv_bfloat16* source, f32* values)
	{
		Unpack8(__ldcg(reinterpret_cast<const uint4*>(source)), values);
	}

	__device__ __forceinline__ void Store8(f32* dest, const f32* values)
	{
		*reinterpret_cast<float4*>(dest) = make_float4(values[0], values[1], values[2], values[3]);
		*reinterpret_cast<float4*>(dest + 4) = make_float4(values[4], values[5], values[6], values[7]);
	}

	__device__ __forceinline__ void Store8(__nv_bfloat16* dest, const f32* values)
	{
		u32 words[4];
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			words[i] = ptx::PackBf16(values[2 * i], values[2 * i + 1]);
		}

		*reinterpret_cast<uint4*>(dest) = make_uint4(words[0], words[1], words[2], words[3]);
	}

	// Top-8 of 256 experts by one warp, lane l holding experts 8l..8l+7: score = sigmoid(logit / sqrt(32)), selection
	// key = score + bias as an order-preserving u32 with the low byte replaced by 255 - expert (ties -> lower id), 8
	// rounds of a warp max; weights = selected scores / their sum. Lane r < 8 writes route r of token t.
	__device__ __forceinline__ void TopK8(const f32 (&logit)[8], const f32 (&bias)[8], i32 lane, i32 token, const i32* local_start,
		i32* topk_ids, f32* topk_weights, i32* local_ids)
	{
		u32 key[8];
		f32 scores[8];
#pragma unroll
		for (i32 j = 0; j < 8; ++j)
		{
			const i32 expert = lane * 8 + j;
			const f32 score = __fdividef(1.f, 1.f + __expf(-logit[j] * 0.1767766952966369f));
			scores[j] = score;
			u32 key_bits = __float_as_uint(score + bias[j]);
			key_bits = (key_bits & 0x80000000u) ? ~key_bits : (key_bits | 0x80000000u);
			// The key truncates the score to 16 significant bits, finer than
			// BF16 precision, so the expert id rides in the low byte through
			// one reduce_max. It only breaks ties of the truncated score,
			// towards the lower expert.
			key[j] = (key_bits & 0xFFFFFF00u) | static_cast<u32>(255 - expert);
		}

		f32 score_sum = 0.f;
		i32 my_id = 0;
		f32 my_score = 0.f;
#pragma unroll
		for (i32 route = 0; route < 8; ++route)
		{
			u32 lane_max = 0;
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				lane_max = max(lane_max, key[j]);
			}

			const u32 warp_max = __reduce_max_sync(0xffffffffu, lane_max);
			const i32 expert = 255 - static_cast<i32>(warp_max & 0xFF);
			f32 score = 0.f;
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				if (key[j] == warp_max)
				{
					score = scores[j];
					key[j] = 0;
				}
			}

			score = __shfl_sync(0xffffffffu, score, expert >> 3);
			score_sum += score;
			if (lane == route)
			{
				my_id = expert;
				my_score = score;
			}
		}

		if (lane < 8)
		{
			topk_ids[token * 8 + lane] = my_id;
			topk_weights[token * 8 + lane] = __fdividef(my_score, score_sum + 1e-15f);
			local_ids[token * 8 + lane] = (my_id - *local_start + 256) & 255;
		}
	}

	// Wide path

	// A residual boundary, one CTA per token: grid T, 1024 threads x 8 columns,
	// every load but out_scale issued up front (256 threads leave the SM
	// latency-bound). SCALE_GEMM_OUT = the FFN boundary (T = 128 behind the
	// packed12 unpooler or cuBLAS; any T): f * gemm_scale, stream_in = s1, read
	// from a launch several full dependencies earlier; else boundary 1 (behind
	// the cuBLAS o GEMM, any T), stream_in = the layer input, gemm_scale
	// unused.
	template<bool SCALE_GEMM_OUT>
	__global__ void __launch_bounds__(1024) BoundaryTokenKernel(const __nv_bfloat16* __restrict__ gemm_out,
		const f32* __restrict__ stream_in, const f32* gemm_scale, const f32* alpha, const f32* beta, const f32* out_scale,
		f32* stream_out, __nv_bfloat16* out)
	{
		__shared__ float4 warp_moments[32];
		const i32 token = blockIdx.x, col = 8 * threadIdx.x;
		f32 stream8[8], alpha8[8], beta8[8], scale8[8], gemm8[8];
		if constexpr (SCALE_GEMM_OUT)
		{ // s1 between the boundaries: [T][8192] fp16, packed
			const uint4 packed = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(stream_in) + static_cast<u64>(token) * HIDDEN_DIM + col);
			const u32 words[4] = { packed.x, packed.y, packed.z, packed.w };
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&words[i]));
				stream8[2 * i] = pair.x;
				stream8[2 * i + 1] = pair.y;
			}
		}
		else
		{
			Load8(stream_in + static_cast<u64>(token) * HIDDEN_DIM + col, stream8);
		}
		Load8(alpha + col, alpha8);
		Load8(beta + col, beta8);
		if constexpr (SCALE_GEMM_OUT)
		{
			Load8(gemm_scale + col, scale8);
		}

		ptx::PdlWait();
		ptx::PdlLaunchDependents();
		Load8(gemm_out + static_cast<u64>(token) * HIDDEN_DIM + col, gemm8);
		f32 A = 0, B = 0, C = 0, D = 0;
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			if constexpr (SCALE_GEMM_OUT)
			{
				gemm8[i] *= scale8[i];
			}

			A += gemm8[i] * gemm8[i];
			B += (alpha8[i] * stream8[i]) * (alpha8[i] * stream8[i]);
			C += alpha8[i] * beta8[i] * stream8[i] * gemm8[i];
			D += (beta8[i] * gemm8[i]) * (beta8[i] * gemm8[i]);
		}

		{
			const float4 sums = BlockSum4<32>(A, B, C, D, warp_moments);
			A = sums.x;
			B = sums.y;
			C = sums.z;
			D = sums.w;
		}

		f32 rf, rs;
		ResidualNorms(A, B, C, D, rf, rs);
		f32 out_scale8[8], s_new[8], h8[8];
		Load8(out_scale + col, out_scale8);
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			s_new[i] = alpha8[i] * stream8[i] + beta8[i] * rf * gemm8[i];
			h8[i] = rs * s_new[i] * out_scale8[i];
		}

		if constexpr (SCALE_GEMM_OUT)
		{
			Store8(stream_out + static_cast<u64>(token) * HIDDEN_DIM + col, s_new);
		}
		else
		{
			*reinterpret_cast<uint4*>(reinterpret_cast<__half*>(stream_out) + static_cast<u64>(token) * HIDDEN_DIM + col) =
				make_uint4(ptx::PackF16(s_new[0], s_new[1]), ptx::PackF16(s_new[2], s_new[3]), ptx::PackF16(s_new[4], s_new[5]), ptx::PackF16(s_new[6], s_new[7]));
		}
		Store8(out + static_cast<u64>(token) * HIDDEN_DIM + col, h8);
	}

	// Top-8 + pre-expert norm from the fused GEMM rows [T][4608] (logit = hi +
	// lo), a PDL launch or T > 132: 256 threads x 16 pooled columns; warp 0
	// picks the top 8 before the norm
	__global__ void __launch_bounds__(256) SelectTopExpertsKernel(const f32* __restrict__ pooled_router, const f32* bias, const f32* w_pre_expert,
		__nv_bfloat16* x, i32* topk_ids, f32* topk_weights, const i32* local_start, i32* local_ids)
	{
		__shared__ f32 warp_sums[8];
		const i32 token = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		// what does not depend on the predecessor is read ahead of the wait
		f32 bias8[8];
		float4 w_quads[4];
#pragma unroll
		for (i32 j = 0; j < 4; ++j)
		{
			w_quads[j] = *reinterpret_cast<const float4*>(w_pre_expert + 4 * threadIdx.x + 1024 * j);
		}
		if (warp == 0)
		{
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				bias8[j] = bias[lane * 8 + j];
			}
		}
		ptx::PdlWait();
		ptx::PdlLaunchDependents();
		const f32* row = pooled_router + static_cast<u64>(token) * FUSED_COLUMNS;
		f32 pooled[16];
		f32 sum_sq = 0;
#pragma unroll
		for (i32 j = 0; j < 4; ++j)
		{
			const float4 a = __ldcg(reinterpret_cast<const float4*>(row + 4 * threadIdx.x + 1024 * j));
			pooled[4 * j] = a.x;
			pooled[4 * j + 1] = a.y;
			pooled[4 * j + 2] = a.z;
			pooled[4 * j + 3] = a.w;
			sum_sq += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
		}

		if (warp == 0)
		{
			f32 logits8[8];
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				const i32 expert = lane * 8 + j;
				logits8[j] = __ldcg(row + POOLED_DIM + expert) + __ldcg(row + POOLED_DIM + 256 + expert);
			}

			TopK8(logits8, bias8, lane, token, local_start, topk_ids, topk_weights, local_ids);
		}

		const f32 inv_rms = rsqrtf(BlockSum<8>(sum_sq, warp_sums) * (1.f / POOLED_DIM) + 1e-5f);
#pragma unroll
		for (i32 j = 0; j < 4; ++j)
		{
			const i32 col = 4 * threadIdx.x + 1024 * j;
			const float4 w4 = w_quads[j];
			*reinterpret_cast<uint2*>(x + static_cast<u64>(token) * POOLED_DIM + col) =
				make_uint2(ptx::PackBf16(pooled[4 * j] * inv_rms * w4.x, pooled[4 * j + 1] * inv_rms * w4.y),
					ptx::PackBf16(pooled[4 * j + 2] * inv_rms * w4.z, pooled[4 * j + 3] * inv_rms * w4.w));
		}
	}

	// ("wide": 1024 threads, not the wide path.) As SelectTopExpertsKernel for a
	// plain launch at T <= 132, 1024 threads x
	// 4 pooled columns: the norm first (every warp), then warp 0 picks the
	// top 8 while the others write their x slices
	__global__ void __launch_bounds__(1024) SelectTopExpertsWideKernel(const f32* __restrict__ pooled_router, const f32* bias, const f32* w_pre_expert,
		__nv_bfloat16* x, i32* topk_ids, f32* topk_weights, const i32* local_start, i32* local_ids)
	{
		__shared__ f32 warp_sums[32];
		const i32 token = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		const float4 w4 = *reinterpret_cast<const float4*>(w_pre_expert + 4 * threadIdx.x);
		f32 bias8[8];
		if (warp == 0)
		{
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				bias8[j] = bias[lane * 8 + j];
			}
		}
		ptx::PdlWait();
		ptx::PdlLaunchDependents();
		const f32* row = pooled_router + static_cast<u64>(token) * FUSED_COLUMNS;
		const float4 a = __ldcg(reinterpret_cast<const float4*>(row + 4 * threadIdx.x));
		f32 logits8[8];
		if (warp == 0)
		{
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				logits8[j] = __ldcg(row + POOLED_DIM + lane * 8 + j) + __ldcg(row + POOLED_DIM + 256 + lane * 8 + j);
			}
		}

		const f32 inv_rms = rsqrtf(BlockSum<32>(a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w, warp_sums) * (1.f / POOLED_DIM) + 1e-5f);
		*reinterpret_cast<uint2*>(x + static_cast<u64>(token) * POOLED_DIM + 4 * threadIdx.x) =
			make_uint2(ptx::PackBf16(a.x * inv_rms * w4.x, a.y * inv_rms * w4.y), ptx::PackBf16(a.z * inv_rms * w4.z, a.w * inv_rms * w4.w));
		if (warp == 0)
		{
			TopK8(logits8, bias8, lane, token, local_start, topk_ids, topk_weights, local_ids);
		}
	}

	// Cluster kernels (T <= 32)

	// this CTA's handshake barrier: the push of CLUSTER_CTAS partials (bytes) expected, one arrival (this thread)
	__device__ __forceinline__ void ClusterEntry(u64* bar, u32 bytes)
	{
		if (threadIdx.x == 0)
		{
			ptx::MbarInit(ptx::SharedAddress(bar), 1);
			ptx::FenceMbarrierInit();
			ptx::MbarArriveExpectTx(bar, bytes);
		}

		ptx::ClusterArriveRelaxed();
	}

	// The cluster all-reduce of one partial (T = float4 or f32; thread 0's `mine` is the CTA's): partials = CLUSTER_CTAS slots in
	// shared memory, bar = the entry barrier, rank = this CTA's rank. Every thread gets the rank-ordered sum.
	template<i32 CLUSTER_CTAS, class T>
	__device__ __forceinline__ void ClusterPush(const T& mine, T* partials, u64* bar, i32 rank)
	{
		ptx::ClusterWait(); // every rank's mbarrier is initialized (arrived at entry)
		if (threadIdx.x < CLUSTER_CTAS)
		{
			if constexpr (sizeof(T) == 16)
			{
				ptx::StAsync(ptx::MapShared(ptx::SharedAddress(&partials[rank]), threadIdx.x), mine,
					ptx::MapShared(ptx::SharedAddress(bar), threadIdx.x));
			}
			else
			{
				ptx::StAsync(ptx::MapShared(ptx::SharedAddress(&partials[rank]), threadIdx.x), __float_as_uint(mine),
					ptx::MapShared(ptx::SharedAddress(bar), threadIdx.x));
			}
		}

		ptx::MbarWaitCluster(ptx::SharedAddress(bar), 0);
	}

	template<i32 CLUSTER_CTAS>
	__device__ __forceinline__ float4 ClusterSum4(float4 mine, float4* partials, u64* bar, i32 rank)
	{
		ClusterPush<CLUSTER_CTAS>(mine, partials, bar, rank);
		float4 total = make_float4(0, 0, 0, 0);
#pragma unroll
		for (i32 k = 0; k < CLUSTER_CTAS; ++k)
		{
			const float4 peer = partials[k];
			total.x += peer.x;
			total.y += peer.y;
			total.z += peer.z;
			total.w += peer.w;
		}

		return total;
	}

	template<i32 CLUSTER_CTAS>
	__device__ __forceinline__ f32 ClusterSum1(f32 mine, f32* partials, u64* bar, i32 rank)
	{
		ClusterPush<CLUSTER_CTAS>(mine, partials, bar, rank);
		f32 total = 0.f;
#pragma unroll
		for (i32 k = 0; k < CLUSTER_CTAS; ++k)
		{
			total += partials[k];
		}

		return total;
	}

	// exact 3-way split v = hi + mid + lo (all bf16, round-to-nearest), hi = bf16(v): returns mid, lo
	__device__ __forceinline__ void Split3Tail(f32 value, __nv_bfloat16& mid, __nv_bfloat16& lo)
	{
		const f32 hi = __bfloat162float(__float2bfloat16_rn(value));
		const f32 residual1 = value - hi;
		mid = __float2bfloat16_rn(residual1);
		const f32 residual2 = residual1 - __bfloat162float(mid);
		lo = __float2bfloat16_rn(residual2);
	}

	// Boundary 1: grid T x 8 (cluster 8), 128 threads x 8 columns, rank r owns
	// columns [1024 r, 1024 r + 1024). h_split (T <= 8, else null): mid / lo
	// rows [2][8][HIDDEN_DIM] of the exact 3-way BF16 split of the FP32 router
	// input (hi = h), read by the fused pooler + router.
	__global__ void __launch_bounds__(128) AttentionBoundaryClusterKernel(const __nv_bfloat16* __restrict__ o_out,
		const f32* __restrict__ stream, const f32* alpha1, const f32* beta1, const f32* w_pre_ffn, f32* s1, __nv_bfloat16* h_out,
		__nv_bfloat16* h_split)
	{
		__shared__ f32 warp_moments[16];
		__shared__ __align__(16) float4 partials[8];
		__shared__ __align__(8) u64 bar;
		const i32 token = blockIdx.x >> 3, rank = blockIdx.x & 7;
		ClusterEntry(&bar, 8 * 16);
		const i32 col0 = 1024 * rank + 8 * threadIdx.x;
		f32 stream8[8], alpha8[8], beta8[8], w8[8];
		Load8(stream + static_cast<u64>(token) * HIDDEN_DIM + col0, stream8);
		Load8(alpha1 + col0, alpha8);
		Load8(beta1 + col0, beta8);
		Load8(w_pre_ffn + col0, w8);

		ptx::PdlLaunchDependents();
		ptx::PdlWait();
		f32 o8[8];
		Load8Cg(o_out + static_cast<u64>(token) * HIDDEN_DIM + col0, o8);
		f32 moments[4] = { 0, 0, 0, 0 };
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			moments[0] += o8[i] * o8[i];
			moments[1] += (alpha8[i] * stream8[i]) * (alpha8[i] * stream8[i]);
			moments[2] += alpha8[i] * beta8[i] * stream8[i] * o8[i];
			moments[3] += (beta8[i] * o8[i]) * (beta8[i] * o8[i]);
		}

		BlockSum4<4>(moments, warp_moments);
		const float4 total = ClusterSum4<8>(make_float4(moments[0], moments[1], moments[2], moments[3]), partials, &bar, rank);
		f32 ra, rs;
		ResidualNorms(total.x, total.y, total.z, total.w, ra, rs);
		f32 s_new[8], h8[8];
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			s_new[i] = alpha8[i] * stream8[i] + beta8[i] * ra * o8[i];
			h8[i] = rs * s_new[i] * w8[i];
		}

		*reinterpret_cast<uint4*>(reinterpret_cast<__half*>(s1) + static_cast<u64>(token) * HIDDEN_DIM + col0) =
			make_uint4(ptx::PackF16(s_new[0], s_new[1]), ptx::PackF16(s_new[2], s_new[3]), ptx::PackF16(s_new[4], s_new[5]), ptx::PackF16(s_new[6], s_new[7]));
		Store8(h_out + static_cast<u64>(token) * HIDDEN_DIM + col0, h8);
		if (h_split)
		{
			__nv_bfloat16 mid[8], lo[8];
#pragma unroll
			for (i32 i = 0; i < 8; ++i)
			{
				Split3Tail(h8[i], mid[i], lo[i]);
			}

			*reinterpret_cast<uint4*>(h_split + static_cast<u64>(token) * HIDDEN_DIM + col0) = *reinterpret_cast<const uint4*>(mid);
			*reinterpret_cast<uint4*>(h_split + static_cast<u64>(8 + token) * HIDDEN_DIM + col0) = *reinterpret_cast<const uint4*>(lo);
		}
	}

	// Top-8 + pre-expert norm: grid T x 4 (cluster 4), 128 threads x 8 pooled columns; rank 0's warp 0 also picks the
	// top 8 from the router logits [T][256]
	__global__ void __launch_bounds__(128) RoutePreExpertNormClusterKernel(const __nv_bfloat16* __restrict__ pooled, const f32* __restrict__ logits,
		const f32* bias, const f32* w_pre_expert, __nv_bfloat16* x, i32* topk_ids, f32* topk_weights, const i32* local_start, i32* local_ids)
	{
		__shared__ f32 warp_sum_squares[16];
		__shared__ __align__(16) f32 partials[4];
		__shared__ __align__(8) u64 bar;
		const i32 token = blockIdx.x >> 2, rank = blockIdx.x & 3, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		ClusterEntry(&bar, 4 * 4);
		const i32 col0 = 1024 * rank + 8 * threadIdx.x;
		const float4 w_low = *reinterpret_cast<const float4*>(w_pre_expert + col0), w_high = *reinterpret_cast<const float4*>(w_pre_expert + col0 + 4);
		f32 bias8[8];
		if (rank == 0 && warp == 0)
		{
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				bias8[j] = bias[lane * 8 + j];
			}
		}

		ptx::PdlLaunchDependents();
		ptx::PdlWait();
		f32 pooled8[8];
		Load8Cg(pooled + static_cast<u64>(token) * POOLED_DIM + col0, pooled8);
		if (rank == 0 && warp == 0)
		{
			const f32* logit_row = logits + static_cast<u64>(token) * 256 + lane * 8;
			const float4 logits0 = __ldcg(reinterpret_cast<const float4*>(logit_row)), logits1 = __ldcg(reinterpret_cast<const float4*>(logit_row + 4));
			const f32 logits8[8] = { logits0.x, logits0.y, logits0.z, logits0.w, logits1.x, logits1.y, logits1.z, logits1.w };
			TopK8(logits8, bias8, lane, token, local_start, topk_ids, topk_weights, local_ids);
		}

		f32 sum_sq = pooled8[0] * pooled8[0] + pooled8[1] * pooled8[1] + pooled8[2] * pooled8[2] + pooled8[3] * pooled8[3] + pooled8[4] * pooled8[4] + pooled8[5] * pooled8[5] + pooled8[6] * pooled8[6]
			+ pooled8[7] * pooled8[7];

		sum_sq = WarpSum(sum_sq);
		if (lane == 0)
		{
			warp_sum_squares[warp] = sum_sq;
		}

		__syncthreads();
		const f32 total = ClusterSum1<4>(warp_sum_squares[0] + warp_sum_squares[1] + warp_sum_squares[2] + warp_sum_squares[3], partials, &bar, rank);
		const f32 inv_rms = rsqrtf(total * (1.f / POOLED_DIM) + 1e-5f);
		const f32 w8[8] = { w_low.x, w_low.y, w_low.z, w_low.w, w_high.x, w_high.y, w_high.z, w_high.w };
		f32 x8[8];
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			x8[i] = pooled8[i] * inv_rms * w8[i];
		}

		Store8(x + static_cast<u64>(token) * POOLED_DIM + col0, x8);
	}

	// FFN boundary: grid T x 8 (cluster 8), 128 threads x 8 columns; f has column_count columns (T <= 8: SGLang's 1024-column
	// unpooler slice, the rest of the row is 0)
	__global__ void __launch_bounds__(128) FfnBoundaryClusterKernel(const __nv_bfloat16* __restrict__ unpooler_out, i32 column_count,
		const f32* __restrict__ s1, const f32* w_post_ffn, const f32* alpha2, const f32* beta2, const f32* w_next, f32* s2_out,
		__nv_bfloat16* out)
	{
		__shared__ f32 warp_moments[16];
		__shared__ __align__(16) float4 partials[8];
		__shared__ __align__(8) u64 bar;
		const i32 token = blockIdx.x >> 3, rank = blockIdx.x & 7;
		ClusterEntry(&bar, 8 * 16);
		const i32 col0 = 1024 * rank + 8 * threadIdx.x;
		float4 w_post8[2], alpha8[2], beta8[2], w_next8[2];
#pragma unroll
		for (i32 i = 0; i < 2; ++i)
		{
			w_post8[i] = *reinterpret_cast<const float4*>(w_post_ffn + col0 + 4 * i);
			alpha8[i] = *reinterpret_cast<const float4*>(alpha2 + col0 + 4 * i);
			beta8[i] = *reinterpret_cast<const float4*>(beta2 + col0 + 4 * i);
			w_next8[i] = *reinterpret_cast<const float4*>(w_next + col0 + 4 * i);
		}

		ptx::PdlWait();
		ptx::PdlLaunchDependents();
		f32 ffn8[8], stream8[8];
		f32 moments[4] = { 0, 0, 0, 0 };
		f32 unpooler8[8] = { 0, 0, 0, 0, 0, 0, 0, 0 };
		if (col0 < column_count)
		{
			Load8Cg(unpooler_out + static_cast<u64>(token) * column_count + col0, unpooler8);
		}

		const uint4 s1_words = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(s1) + static_cast<u64>(token) * HIDDEN_DIM + col0));
		const u32 s1_halves[4] = { s1_words.x, s1_words.y, s1_words.z, s1_words.w };
#pragma unroll
		for (i32 i = 0; i < 2; ++i)
		{
			const float2 s1_pair0 = __half22float2(*reinterpret_cast<const __half2*>(&s1_halves[2 * i]));
			const float2 s1_pair1 = __half22float2(*reinterpret_cast<const __half2*>(&s1_halves[2 * i + 1]));
			const float4 s1_quad = make_float4(s1_pair0.x, s1_pair0.y, s1_pair1.x, s1_pair1.y);
			const f32 unpooler4[4] = { unpooler8[4 * i], unpooler8[4 * i + 1], unpooler8[4 * i + 2], unpooler8[4 * i + 3] }, stream4[4] = { s1_quad.x, s1_quad.y, s1_quad.z, s1_quad.w };
			const f32 w4[4] = { w_post8[i].x, w_post8[i].y, w_post8[i].z, w_post8[i].w }, alpha4[4] = { alpha8[i].x, alpha8[i].y, alpha8[i].z, alpha8[i].w };
			const f32 beta4[4] = { beta8[i].x, beta8[i].y, beta8[i].z, beta8[i].w };
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				const f32 ffn_val = unpooler4[j] * w4[j];
				ffn8[4 * i + j] = ffn_val;
				stream8[4 * i + j] = stream4[j];
				moments[0] += ffn_val * ffn_val;
				moments[1] += (alpha4[j] * stream4[j]) * (alpha4[j] * stream4[j]);
				moments[2] += alpha4[j] * beta4[j] * stream4[j] * ffn_val;
				moments[3] += (beta4[j] * ffn_val) * (beta4[j] * ffn_val);
			}
		}

		BlockSum4<4>(moments, warp_moments);
		const float4 total = ClusterSum4<8>(make_float4(moments[0], moments[1], moments[2], moments[3]), partials, &bar, rank);
		f32 rf, rs;
		ResidualNorms(total.x, total.y, total.z, total.w, rf, rs);
#pragma unroll
		for (i32 i = 0; i < 2; ++i)
		{
			const f32 alpha4[4] = { alpha8[i].x, alpha8[i].y, alpha8[i].z, alpha8[i].w }, beta4[4] = { beta8[i].x, beta8[i].y, beta8[i].z, beta8[i].w };
			const f32 w_next4[4] = { w_next8[i].x, w_next8[i].y, w_next8[i].z, w_next8[i].w };
			f32 s_new[4];
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				s_new[j] = alpha4[j] * stream8[4 * i + j] + beta4[j] * rf * ffn8[4 * i + j];
			}

			*reinterpret_cast<float4*>(s2_out + static_cast<u64>(token) * HIDDEN_DIM + col0 + 4 * i) = make_float4(s_new[0], s_new[1], s_new[2], s_new[3]);
			*reinterpret_cast<uint2*>(out + static_cast<u64>(token) * HIDDEN_DIM + col0 + 4 * i) = make_uint2(
				ptx::PackBf16(rs * s_new[0] * w_next4[0], rs * s_new[1] * w_next4[1]), ptx::PackBf16(rs * s_new[2] * w_next4[2], rs * s_new[3] * w_next4[3]));
		}
	}

	cudaStream_t Stream()
	{
		return at::cuda::getCurrentCUDAStream();
	}

	template<class T>
	T* Ptr(const torch::Tensor& tensor)
	{
		return reinterpret_cast<T*>(tensor.data_ptr());
	}

	// Python entry points (the bf16 inputs as torch.bfloat16)

	void LaunchAttentionBoundaryToken(torch::Tensor o_out, torch::Tensor stream, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor w_pre_ffn,
		torch::Tensor s1, torch::Tensor h_out, int64_t tokens)
	{
		OKC_CUDA_CHECK(
			okc::Launch(BoundaryTokenKernel<false>, okc::LaunchSpec{ dim3(static_cast<u32>(tokens)), dim3(1024), 0, Stream() },
				Ptr<const __nv_bfloat16>(o_out), Ptr<const f32>(stream), nullptr, Ptr<const f32>(alpha1), Ptr<const f32>(beta1),
				Ptr<const f32>(w_pre_ffn), Ptr<f32>(s1), Ptr<__nv_bfloat16>(h_out)));
	}

	// pdl: a programmatic dependent launch (only behind a kernel of ours that triggers, never behind cuBLAS)
	void LaunchFfnBoundaryToken(torch::Tensor gemm_out, torch::Tensor s1, torch::Tensor w_post_ffn, torch::Tensor alpha2, torch::Tensor beta2,
		torch::Tensor w_next, torch::Tensor s2, torch::Tensor out, int64_t tokens, bool pdl)
	{
		OKC_CUDA_CHECK(
			okc::Launch(BoundaryTokenKernel<true>, okc::LaunchSpec{ dim3(static_cast<u32>(tokens)), dim3(1024), 0, Stream(), pdl },
				Ptr<const __nv_bfloat16>(gemm_out), Ptr<const f32>(s1), Ptr<const f32>(w_post_ffn), Ptr<const f32>(alpha2), Ptr<const f32>(beta2),
				Ptr<const f32>(w_next), Ptr<f32>(s2), Ptr<__nv_bfloat16>(out)));
	}

	void LaunchSelectTopExperts(torch::Tensor pooled_router, torch::Tensor bias, torch::Tensor w_pre_expert, torch::Tensor x, torch::Tensor topk_ids, torch::Tensor topk_weights,
		torch::Tensor local_start, torch::Tensor local_ids, int64_t tokens, bool pdl)
	{
		const bool wide = tokens <= 132 && !pdl; // a PDL launch rides on a trigger: the 256-thread kernel is co-resident with it
		OKC_CUDA_CHECK(okc::Launch(wide ? SelectTopExpertsWideKernel : SelectTopExpertsKernel,
			okc::LaunchSpec{ dim3(static_cast<u32>(tokens)), dim3(wide ? 1024 : 256), 0, Stream(), pdl }, Ptr<const f32>(pooled_router),
			Ptr<const f32>(bias), Ptr<const f32>(w_pre_expert), Ptr<__nv_bfloat16>(x), Ptr<i32>(topk_ids), Ptr<f32>(topk_weights),
			Ptr<const i32>(local_start), Ptr<i32>(local_ids)));
	}

	// the cluster kernels: PDL launches of T x CLUSTER_CTAS CTAs
	template<class... Params, class... Args>
	void LaunchCluster(void (*kernel)(Params...), int64_t tokens, u32 cluster, Args... args)
	{
		OKC_CUDA_CHECK(okc::Launch(
			kernel, okc::LaunchSpec{ dim3(static_cast<u32>(tokens) * cluster), dim3(128), 0, Stream(), true, cluster }, args...));
	}

	// h_split: x_split [2][8][HIDDEN_DIM] bf16, written at T <= 8 only
	void LaunchAttentionBoundaryCluster(torch::Tensor o_out, torch::Tensor stream, torch::Tensor alpha1, torch::Tensor beta1, torch::Tensor w_pre_ffn,
		torch::Tensor s1, torch::Tensor h_out, torch::Tensor h_split, int64_t tokens)
	{
		LaunchCluster(AttentionBoundaryClusterKernel, tokens, 8, Ptr<const __nv_bfloat16>(o_out), Ptr<const f32>(stream),
			Ptr<const f32>(alpha1), Ptr<const f32>(beta1), Ptr<const f32>(w_pre_ffn), Ptr<f32>(s1), Ptr<__nv_bfloat16>(h_out),
			tokens <= 8 ? Ptr<__nv_bfloat16>(h_split) : nullptr);
	}

	void LaunchRoutePreExpertNormCluster(torch::Tensor pooled, torch::Tensor logits, torch::Tensor bias, torch::Tensor w_pre_expert, torch::Tensor x,
		torch::Tensor topk_ids, torch::Tensor topk_weights, int64_t tokens, torch::Tensor local_start, torch::Tensor local_ids)
	{
		LaunchCluster(RoutePreExpertNormClusterKernel, tokens, 4, Ptr<const __nv_bfloat16>(pooled), Ptr<const f32>(logits), Ptr<const f32>(bias),
			Ptr<const f32>(w_pre_expert), Ptr<__nv_bfloat16>(x), Ptr<i32>(topk_ids), Ptr<f32>(topk_weights), Ptr<const i32>(local_start),
			Ptr<i32>(local_ids));
	}

	void LaunchFfnBoundaryCluster(torch::Tensor unpooler_out, int64_t column_count, torch::Tensor s1, torch::Tensor w_post_ffn, torch::Tensor alpha2,
		torch::Tensor beta2, torch::Tensor w_next, torch::Tensor s2, torch::Tensor out, int64_t tokens)
	{
		LaunchCluster(FfnBoundaryClusterKernel, tokens, 8, Ptr<const __nv_bfloat16>(unpooler_out), static_cast<i32>(column_count), Ptr<const f32>(s1),
			Ptr<const f32>(w_post_ffn), Ptr<const f32>(alpha2), Ptr<const f32>(beta2), Ptr<const f32>(w_next), Ptr<f32>(s2),
			Ptr<__nv_bfloat16>(out));
	}
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
	m.def("attention_boundary_token", &decode_layer::LaunchAttentionBoundaryToken);
	m.def("ffn_boundary_token", &decode_layer::LaunchFfnBoundaryToken);
	m.def("select_top_experts", &decode_layer::LaunchSelectTopExperts);
	m.def("attention_boundary_cluster", &decode_layer::LaunchAttentionBoundaryCluster);
	m.def("route_pre_expert_norm_cluster", &decode_layer::LaunchRoutePreExpertNormCluster);
	m.def("ffn_boundary_cluster", &decode_layer::LaunchFfnBoundaryCluster);
}

'''
)


def _pack_mma_tiles(w):
    """[N, K] bf16 -> [N/64, K/256] tiles of 64x256 in mma A-fragment order, as uint8."""
    n, k = w.shape
    assert n % 64 == 0 and k % MMA_TILE_K == 0
    t = (
        w.contiguous()
        .view(n // 64, 4, 2, 8, k // MMA_TILE_K, MMA_TILE_K // 16, 2, 4, 2)
        .permute(0, 4, 1, 5, 3, 7, 6, 2, 8)
    )
    return t.contiguous().view(-1).view(torch.uint8)


def _layer_prepare(weights):
    """The state of the chain and of the wide path: both share it, and the sliding-layer kernel reads parts of it."""
    boundary = _EXT["boundary"]
    dev = weights["qkv_gate"].device
    st = {"boundary": boundary}
    # the sliding-layer kernel's packed 64x256 tiles
    st["o_mma_tiles"] = _pack_mma_tiles(weights["o"])
    st["unpooler_mma_tiles"] = _pack_mma_tiles(weights["unpooler"])
    hi, lo = _layer_router_hilo(weights["router"])
    st["bias"] = weights["router_bias"].float().contiguous()
    # natural layouts for the wide-T (T > 32) GEMMs
    st["qkv_weight"] = weights["qkv_gate"].contiguous()
    st["o_weight"] = weights["o"].contiguous()
    st["unpooler_weight"] = weights["unpooler"].contiguous()
    # [4608, 8192]: one GEMM at T > 32
    st["pooler_router_weight"] = torch.cat([weights["pooler"], hi, lo], dim=0).contiguous()
    st["alpha1"], st["beta1"] = _layer_residual(weights["attn_residual_gate"])
    st["alpha2"], st["beta2"] = _layer_residual(weights["ffn_residual_gate"])
    st["pre_ffn_norm"] = (1.0 + weights["pre_ffn_norm"].float()).contiguous()
    st["pre_expert_norm"] = (1.0 + weights["pre_expert_norm"].float()).contiguous()
    st["post_ffn_norm"] = (1.0 + weights["post_ffn_norm"].float()).contiguous()
    st["next_pre_attn_norm"] = (1.0 + weights["next_pre_attn_norm"].float()).contiguous()
    st["inv_freq"] = _layer_inv_freq(dev)
    st["zero_freq"] = torch.zeros(32, dtype=torch.float32, device=dev)
    # zero between calls (its last CTA resets it)
    _split_kv_attention_workspace(_split_kv_attention_WORKSPACE_MIN_ROWS, dev)
    # attention workspaces (zero at creation; the kernels zero what they used, so they are zero at every call)
    st["self_gather_workspace"], st["self_gather_counters"] = _self_gather_workspace(dev)
    st["attention_output"] = torch.empty((MAX_TOKENS, 1024), dtype=torch.bfloat16, device=dev)
    # s1, packed FP16 in the first half of this FP32-sized buffer
    st["stream1"] = torch.empty((MAX_TOKENS, HIDDEN), dtype=torch.float32, device=dev)
    st["h"] = torch.empty((MAX_TOKENS, HIDDEN), dtype=torch.bfloat16, device=dev)
    st["expert_input"] = torch.empty((MAX_TOKENS, D_EXPERT), dtype=torch.bfloat16, device=dev)
    expert_weights = {k: weights[k] for k in ("w13", "w13_sf", "w13_gs", "w2", "w2_sf", "w2_gs")} | {
        "post_norm_w": weights["post_expert_norm"]
    }
    st["expert_stream"] = _expert_layout_stream_state(
        expert_weights,
        not _expert_layout_scales_prmt_exact(expert_weights["w13_sf"], expert_weights["w2_sf"]),
        MAX_TOKENS,
    )
    fast = not st["expert_stream"]["exact"]
    # the skinny GEMMs (qkv / o / pooler / router / unpooler at T <= 32)
    st["skinny_gemm"] = _skinny_gemm_prepare(
        {k: weights[k] for k in ("qkv_gate", "o", "pooler", "unpooler")}, hi, lo
    )
    if st["skinny_gemm"] is None:  # (too many escapes for 12 bits: the chain's GEMMs run on torch.mm)
        st["router_weight"] = weights["router"].float().contiguous()
    # T <= 8: mid / lo of the FP32 router input's exact BF16 split (hi =
    # bf16(h), mid = bf16(h - hi), lo = bf16(h - hi - mid), which sums back to h
    # exactly), written by attention_boundary_cluster, read by the fused pooler
    # + router
    st["x_split"] = torch.zeros((2, 8, HIDDEN), dtype=torch.bfloat16, device=dev)
    # StaticOneTile and StaticTwoTile, T <= 32 (PRMT-exact scale bytes only; the
    # wgmma-stream state below too); None keeps the stream kernel at every T
    st["expert_static"] = _expert_static_prepare(expert_weights, st["expert_stream"]) if fast else None
    if fast:
        w13, w2 = _expert_layout_wgmma_weights(expert_weights)
        # (a scale span the packed copy cannot hold, in any order of the units: no "expert_wgmma", T >= 64 runs the stream kernel)
        w13, w2 = _expert_layout_wgmma_pack_scales(w13), _expert_layout_wgmma_pack_scales(w2)
        if w13 is not None and w2 is not None:
            st["expert_wgmma"] = {"w13": w13, "w2": w2, "scratch": _expert_layout_wgmma_scratch(dev)}
    st["expert_output"] = torch.empty((MAX_TOKENS, D_EXPERT), dtype=torch.bfloat16, device=dev)
    st["unpooler_packed12"] = _packed12_wgmma_pack(st["unpooler_weight"])
    # wide boundaries fused into GEMM epilogues: T = 128 o projection on 12-bit
    # pages, T = 256 o / unpooler on the token-pair GEMM; FP32 moment totals
    # [kernel][launch parity][T][128 B line] and monotonic grid-barrier counters
    # (one 128-byte line per kernel), zero at start
    st["o_packed12"] = _packed12_wgmma_pack(st["o_weight"])
    _pin_cublaslt_gemms(st, dev)
    st["boundary_totals"] = torch.zeros(
        (len(_BOUNDARY_EPILOGUE_SLOT), 2 * MAX_TOKENS * 32), dtype=torch.float32, device=dev
    )
    st["boundary_counters"] = torch.zeros((32 * len(_BOUNDARY_EPILOGUE_SLOT),), dtype=torch.int32, device=dev)
    return st


def _attention_plan(data):
    """The self-gather plan of this call, or None: the split-KV kernel (bf16 qkv in, its own FP8 cache write / output), on its SPLIT_KV_ATTENTION_CODE_SPACE_P
    build for _uses_code_space_verify's q_len 8 shapes. The self-gather plans are batch 16 and 32 decode sliding and batch 1 verify sliding; no plan has T > 32.
    """
    return None if _uses_code_space_verify(data) else _self_gather_plan(data, _SELF_GATHER_PLANS)


def _flat_pages(data):
    """A page size that is not a power of two (the split-KV kernels shift page numbers) as page size 1: the caches are flat rows
    either way, so the table only has to name each token's row. Unused pages (-1) stay negative and are never read.
    """
    cfg = data["config"]
    page_size, table = cfg["page_size"], data["page_table"]
    rows = table[:, :, None] * page_size + torch.arange(page_size, dtype=torch.int32, device=table.device)
    return {**data, "config": {**cfg, "page_size": 1}, "page_table": rows.view(cfg["batch"], -1)}


def _attention_blocks(data, T, qkv):
    """q_len other than 1 / 8 (the split-KV kernels exist for those two lengths only): consecutive launches of 8 and then 1
    tokens. Each launch writes its rows' k / v to the FP8 cache before the next reads them, as cached keys below its
    advanced seq_lens, which is the causal mask inside the block."""
    cfg = data["config"]
    batch, q_len = cfg["batch"], cfg["q_len"]
    cache_loc = data["cache_loc"].view(batch, q_len)
    rows = qkv.view(batch, q_len, -1)
    parts, start = [], 0
    while start < q_len:
        n = 8 if q_len - start >= 8 else 1
        call_data = {
            "qkv": rows[:, start : start + n].contiguous().view(batch * n, -1),
            "config": {**cfg, "q_len": n},
            "seq_lens": data["seq_lens"] + start,
            "cache_loc": cache_loc[:, start : start + n].contiguous().view(-1),
            "k_cache": data["k_cache"],
            "v_cache": data["v_cache"],
            "page_table": data["page_table"],
            "k_scale": data["k_scale"],
            "v_scale": data["v_scale"],
        }
        parts.append(
            _split_kv_attention_launch(call_data, _EXT["split_kv_decode"], has_flat_verify=False, pdl=False)
        )
        start += n
    return torch.cat(parts, 1).view(T, -1)


def _attention(data, state, T, qkv, plan):
    """Fused QK-norm + RoPE + FP8 cache write + split-KV attention + gated head norm: self-gather on its plan (fp32 qkv sums in,
    rounded to bf16 at load, early PDL trigger), else split-KV (bf16 qkv): qkv [T, 2304] -> o [T, 1024]."""
    cfg = data["config"]
    window = cfg["window"]
    inv_freq = state["inv_freq"] if cfg["rope_theta"] else state["zero_freq"]
    scale = cfg["sm_scale"] * cfg["qk_scale_factor"]
    if plan is None and cfg["page_size"] & (cfg["page_size"] - 1):
        data = _flat_pages(data)
        cfg = data["config"]
    if plan is None and cfg["q_len"] not in (1, 8):
        return _attention_blocks(data, T, qkv)
    if plan is None:
        # the split-KV kernel: PDL behind the skinny GEMM qkv and (full layers) the T = 128 split qkv: it waits before reading qkv; plain
        # after cuBLAS
        code_space_verify = _uses_code_space_verify(data)
        call_data = {
            "qkv": qkv,
            "config": cfg,
            "seq_lens": data["seq_lens"],
            "cache_loc": data["cache_loc"],
            "k_cache": data["k_cache"],
            "v_cache": data["v_cache"],
            "page_table": data["page_table"],
            "k_scale": data["k_scale"],
            "v_scale": data["v_scale"],
        }
        # (the split-KV build has no flat q_len 8 kernel: its q_len 8 full layers run per request, cooperative finalize while
        # the grid fits resident, MODE 1 past that)
        extension = _EXT["split_kv_verify"] if code_space_verify else _EXT["split_kv_decode"]
        pdl = T <= CHAIN_MAX_TOKENS or (T == 128 and cfg["q_len"] == 8 and not cfg["window"])
        return _split_kv_attention_launch(
            call_data, extension, has_flat_verify=code_space_verify, pdl=pdl
        ).view(T, -1)
    o = state["attention_output"][:T]
    variant, n_splits, _ = plan
    _EXT["self_gather"].decode_attention_run(
        qkv,
        data["seq_lens"],
        data["cache_loc"],
        data["k_cache"],
        data["v_cache"],
        data["page_table"],
        data["k_scale"],
        data["v_scale"],
        inv_freq,
        o,
        state["self_gather_workspace"],
        state["self_gather_counters"],
        n_splits,
        window,
        scale,
        variant,
    )
    return o


def _expert_wgmma_launch(state, x, local_ids, topk_weights, expert_out, pdl):
    """The wgmma-stream MoE on x (local ids, local_start 0)."""
    stream_state, wgmma_state = state["expert_stream"], state["expert_wgmma"]
    _EXT["expert_wgmma"].expert_wgmma_run(
        wgmma_state["w13"],
        wgmma_state["w2"],
        stream_state["w13_gs"],
        stream_state["w2_gs"],
        stream_state["norm_weight"],
        wgmma_state["scratch"],
        x,
        local_ids,
        topk_weights,
        expert_out,
        0,
        stream_state["grid"],
        pdl,
    )


def _expert_stream_launch(state, x, local_ids, topk_weights, expert_out, pdl):
    """The stream MoE on x."""
    stream_state = state["expert_stream"]
    _EXT["expert_stream"].expert_stream_run(
        stream_state["w13"],
        stream_state["w2"],
        stream_state["w13_gs"],
        stream_state["w2_gs"],
        stream_state["norm_weight"],
        x,
        local_ids,
        topk_weights,
        stream_state["inter"],
        stream_state["expert_rows"],
        stream_state["sum_squares"],
        stream_state["counters"],
        expert_out,
        stream_state["grid"],
        bool(stream_state["exact"]),
        _expert_layout_stream_gemm1_loads(x.shape[0]),
        pdl,
    )


def _experts_split(state, T, chunk_tokens, topk_weights, local_ids, expert_out):
    """T above what one launch of wgmma-stream MoE or the stream kernel takes (chunk_tokens tokens): nearly equal token ranges, each between chunk_tokens
    / 2 and chunk_tokens, so wgmma-stream MoE's lower bound holds too. Only the first launch is PDL: the kernels share one scratch and their
    prologues count launches in it, so a later one must not start while its predecessor runs."""
    launch = _expert_wgmma_launch if "expert_wgmma" in state else _expert_stream_launch
    parts = -(-T // chunk_tokens)
    for i in range(parts):
        chunk_start, chunk_end = T * i // parts, T * (i + 1) // parts
        launch(
            state,
            state["expert_input"][chunk_start:chunk_end],
            local_ids[chunk_start:chunk_end],
            topk_weights[chunk_start:chunk_end],
            expert_out[chunk_start:chunk_end],
            i == 0,
        )
    return expert_out


def _experts(state, T, topk_weights, local_ids):
    expert_out = state["expert_output"][:T]
    static_state = state["expert_static"]
    chunk_tokens = _expert_layout_WGMMA_MAX_TOKENS if "expert_wgmma" in state else MAX_TOKENS
    if T > chunk_tokens:
        return _experts_split(state, T, chunk_tokens, topk_weights, local_ids, expert_out)
    x = state["expert_input"][:T]
    if "expert_wgmma" in state and T >= _expert_layout_WGMMA_MIN_TOKENS:
        _expert_wgmma_launch(state, x, local_ids, topk_weights, expert_out, True)  # one launch, PDL
        return expert_out
    if (
        static_state is not None
        and static_state["packed_units"] is not None
        and T <= _EXPERT_STATIC_MAX_TOKENS
        and static_state["grid"] >= _EXPERT_STATIC_GRID
    ):
        _EXT["expert_static"].expert_static_run(
            static_state["packed_units"],
            static_state["scratch"],
            x,
            local_ids,
            topk_weights,
            expert_out,
            static_state["grid"],
        )
        return expert_out
    # (T <= 16 reaches StaticTwoTile when StaticOneTile's packing refused the weights: stream_units always exists)
    if (
        static_state is not None
        and T <= _EXPERT_STATIC_TWO_TILE_MAX_TOKENS
        and static_state["grid"] >= _EXPERT_STATIC_GRID
    ):
        _EXT["expert_static"].expert_static_two_tile_run(
            static_state["stream_units"],
            static_state["scratch"],
            x,
            local_ids,
            topk_weights,
            expert_out,
            static_state["grid"],
        )
        return expert_out
    # the stream kernel at 33..63, and whenever the scales are not PRMT-exact (one launch)
    _expert_stream_launch(state, x, local_ids, topk_weights, expert_out, True)
    return expert_out


def _qkv_skinny_gemm(state, x, T, bf16_out):
    """qkv [T, 2304] at T <= 32 on the 12-bit skinny GEMM: fp32 out for the self-gather attention (rounded to bf16 at its load), bf16
    for the split-KV kernel."""
    layer = "qkv_gate" if bf16_out else "qkv_f32"
    if state["skinny_gemm"] is not None and (layer, _skinny_gemm_token_rows(T)) in state["skinny_gemm"]:
        qkv = torch.empty((T, 2304), dtype=torch.bfloat16 if bf16_out else torch.float32, device=x.device)
        _skinny_gemm_run(state["skinny_gemm"], x, layer, qkv)
        return qkv
    # (weights whose escapes do not fit the skinny GEMM kernel: torch.mm)
    return (
        torch.mm(x, state["qkv_weight"].t())
        if bf16_out
        else torch.mm(x, state["qkv_weight"].t(), out_dtype=torch.float32)
    )


def _chain_kernel_fn(data, state):
    """T <= 32: skinny GEMM qkv -> attention (self-gather / split-KV) -> skinny GEMM o -> cluster boundary -> pooler + router (one fused launch at
    every T, on the exact split FP32 input at T <= 8) -> top-8 + pre-expert norm -> MoE (StaticOneTile at T <= 16,
    StaticTwoTile at 17..32) -> skinny GEMM unpooler -> final boundary. All PDL, except attention's q_len other than 1 and 8 and
    what falls back to torch.mm or the stream kernel."""
    cfg = data["config"]
    T = cfg["tokens"]
    boundary = state["boundary"]
    dev = data["stream"].device
    skinny_state = state["skinny_gemm"]
    plan = _attention_plan(data)
    qkv = _qkv_skinny_gemm(state, data["attn_input"], T, plan is None)
    o_rows = _attention(data, state, T, qkv, plan)
    if skinny_state is None:
        o_projected = torch.mm(o_rows, state["o_weight"].t())
    else:
        o_projected = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
        _skinny_gemm_run(skinny_state, o_rows, "o", o_projected)
    topk_ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    topk_weights = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
    local_ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    pooled = torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev)
    router_logits = torch.empty((T, 256), dtype=torch.float32, device=dev)
    h = state["h"][:T]
    # boundary 1 (+ at T <= 8 the exact 3-way split of the FP32 router input into x_split)
    boundary.attention_boundary_cluster(
        o_projected,
        data["stream"],
        state["alpha1"],
        state["beta1"],
        state["pre_ffn_norm"],
        state["stream1"],
        state["h"],
        state["x_split"],
        T,
    )
    if skinny_state is None:
        pooled = torch.mm(h, state["pooler_router_weight"][:D_EXPERT].t())
        # the router reads the FP32 activation at T <= 8 (its exact split: h + mid + lo), the BF16 one above
        router_input = (
            h.float() + state["x_split"][0, :T].float() + state["x_split"][1, :T].float()
            if T <= 8
            else h.float()
        )
        router_logits = torch.mm(router_input, state["router_weight"].t())
    else:
        _skinny_gemm_run_pooler_router(skinny_state, h, state["x_split"], pooled, router_logits)
    boundary.route_pre_expert_norm_cluster(
        pooled,
        router_logits,
        state["bias"],
        state["pre_expert_norm"],
        state["expert_input"],
        topk_ids,
        topk_weights,
        T,
        data["local_start"],
        local_ids,
    )
    expert_out = _experts(state, T, topk_weights, local_ids)
    # T <= 8: SGLang's unpooler slice [y @ unpooler[:1024].T, 0, ...]
    unpooler_columns = 1024 if T <= 8 else HIDDEN
    if skinny_state is None:
        unpooled = torch.mm(expert_out, state["unpooler_weight"][:unpooler_columns].t())
    else:
        unpooled = torch.empty((T, unpooler_columns), dtype=torch.bfloat16, device=dev)
        _skinny_gemm_run(skinny_state, expert_out, "unpooler", unpooled)
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    stream2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    boundary.ffn_boundary_cluster(
        unpooled,
        unpooler_columns,
        state["stream1"],
        state["post_ffn_norm"],
        state["alpha2"],
        state["beta2"],
        state["next_pre_attn_norm"],
        stream2,
        hidden,
        T,
    )
    return hidden, stream2, topk_ids


# The qkv's cuBLASLt algorithm pinned at T = 256, for that shape only (the fastest
# of what AlgoCheck accepts: nvjet algo 66, no split-K). Algo words are
# cuBLAS-build-specific: _cublaslt_pick uses the words below if
# cublasLtMatmulAlgoCheck accepts them (FP32 accumulation, no TF32, no
# workspace), else rebuilds the algorithm from its CONFIG, and keeps it only if
# its output on a synthetic product is within 2% (max norm) of torch.mm's. That
# catches a wrong kernel or layout, not a small precision loss. Every other (T,
# GEMM) on cuBLAS is torch.mm.
_CUBLASLT_GEMMS = {
    "qkv": ("qkv_weight", 2304, False),
    "o": ("o_weight", 8192, False),
    "pooler_router": ("pooler_router_weight", 4608, True),
    "unpooler": ("unpooler_weight", 8192, False),
}  # weight key, N, fp32 out
_CUBLASLT_PICKS = {  # (T, GEMM): (layout, algo id, [tile, splitK, reduction, swizzle, custom, stages, inner, cluster],
    #              the 8 algo words of the image's cuBLAS)
    (256, "qkv"): (
        1,
        66,
        [124, 1, 0, 0, 0, 35, 0, 2],
        [532575944770, 4294967331, 0, 562949953421312, 558779540176897, 60129542158, 292058693646, 0],
    ),
}
_CUBLASLT_SOURCE = (
    r'''#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cstdint>
#include <vector>
#include <cublasLt.h>
#include <cuda_runtime.h>
'''
    + _CORE_TYPES_H
    + r'''// gemm/cublaslt_pinned.h
// cuBLASLt with an explicitly chosen algorithm for the dense BF16 GEMMs:
// out [m][n] (row-major, BF16 or FP32) = x [m][k] (BF16) . W^T, FP32 compute and
// accumulation. Host code only, no torch: raw device pointers, the caller's
// stream, algorithms as their 8 raw words.
//
// Operating model: the library kernel (nvjet) is a function of (descriptors, algorithm words) alone, so a pin made
// once (prepare time) gives the same kernel, grid and cluster on every call: no heuristic query runs per call.
// Descriptors are cheap (host structs) and are built per call by Run's callers; under a CUDA graph capture only the
// matmul is recorded.
//
// Layout (bit 0 = formulation, bit 1 = which copy of the weight):
//   bit 0 = 0: column-major D^T [n, m] = op(A) [n, k] . x^T [k, m]; A is the weight (op T on W [n][k] as given, op N on
//              the K-major copy Wt [k][n]), B is x (k x m, ld k)
//   bit 0 = 1: row-major (CUBLASLT_ORDER_ROW) D [m, n] = x [m, k] . op(B) [k, n]; A is x, B the weight (op T on W, op N
//              on Wt)
// The operation descriptor carries only TRANSA / TRANSB (FAST_ACCUM 0 and the default epilogue are the library's
// defaults); the preference of a heuristic query only MAX_WORKSPACE_BYTES.
//
// Where an algorithm comes from:
//   CheckAlgorithm       8 raw words (valid on the cuBLAS build they came from; words are build-specific)
//   AlgorithmFromConfig  algorithm id + the 8 CUBLASLT_ALGO_CONFIG_* fields (portable across builds), then CheckAlgorithm
// CheckAlgorithm requires an FP32 accumulator, no TF32 input rounding and acceptance by cublasLtMatmulAlgoCheck for these
// descriptors within a workspace limit.
// Precision: BF16 storage and FP32 compute are fixed by the descriptors; a pinned algorithm with split-K > 1 must use
// the FP32 (compute type) reduction to keep FP32 partial sums (the caller's pin decides).

namespace okc::cublaslt
{
	constexpr i32 ROW = 1;           // layout bit 0: row-major formulation
	constexpr i32 K_MAJOR = 2;       // layout bit 1: the weight operand is the K-major copy Wt [k][n]
	constexpr i32 CONFIG_FIELDS = 9; // CUBLASLT_ALGO_CONFIG_ID, then attributes 1..8 (7 and 8 are 16-bit fields)

	// One handle per module (internal linkage on purpose: never shared with another extension of the process).
	static inline cublasLtHandle_t Handle()
	{
		static cublasLtHandle_t handle = nullptr;
		if (handle == nullptr)
		{
			cublasLtCreate(&handle);
		}
		return handle;
	}

	class Descriptors
	{
	public:
		Descriptors(i32 layout, i64 tokens, i64 output_rows, i64 k, bool f32_out)
			: _layout(layout)
			, _out_type(f32_out ? CUDA_R_32F : CUDA_R_16BF)
		{
			const bool row_major = (layout & ROW) != 0, k_major = (layout & K_MAJOR) != 0;
			_ok = cublasLtMatmulDescCreate(&_operation, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS;
			if (!_ok)
			{
				_operation = nullptr;
				return;
			}

			// the weight operand is transposed only when it is W [n][k] as given
			const cublasOperation_t transpose_a = !row_major && !k_major ? CUBLAS_OP_T : CUBLAS_OP_N;
			const cublasOperation_t transpose_b = row_major && !k_major ? CUBLAS_OP_T : CUBLAS_OP_N;
			Check(cublasLtMatmulDescSetAttribute(_operation, CUBLASLT_MATMUL_DESC_TRANSA, &transpose_a, sizeof(transpose_a)));
			Check(cublasLtMatmulDescSetAttribute(_operation, CUBLASLT_MATMUL_DESC_TRANSB, &transpose_b, sizeof(transpose_b)));
			if (row_major)
			{
				Check(cublasLtMatrixLayoutCreate(&_a_layout, CUDA_R_16BF, tokens, k, k));
				Check(k_major ? cublasLtMatrixLayoutCreate(&_b_layout, CUDA_R_16BF, k, output_rows, output_rows)
							  : cublasLtMatrixLayoutCreate(&_b_layout, CUDA_R_16BF, output_rows, k, k));
				Check(cublasLtMatrixLayoutCreate(&_c_layout, _out_type, tokens, output_rows, output_rows));
				const cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
				for (cublasLtMatrixLayout_t matrix_layout : { _a_layout, _b_layout, _c_layout })
				{
					Check(cublasLtMatrixLayoutSetAttribute(matrix_layout, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
				}
			}
			else
			{
				Check(k_major ? cublasLtMatrixLayoutCreate(&_a_layout, CUDA_R_16BF, output_rows, k, output_rows)
							  : cublasLtMatrixLayoutCreate(&_a_layout, CUDA_R_16BF, k, output_rows, k));
				Check(cublasLtMatrixLayoutCreate(&_b_layout, CUDA_R_16BF, k, tokens, k));
				Check(cublasLtMatrixLayoutCreate(&_c_layout, _out_type, output_rows, tokens, output_rows));
			}
		}

		~Descriptors()
		{
			if (_c_layout != nullptr)
			{
				cublasLtMatrixLayoutDestroy(_c_layout);
			}

			if (_b_layout != nullptr)
			{
				cublasLtMatrixLayoutDestroy(_b_layout);
			}

			if (_a_layout != nullptr)
			{
				cublasLtMatrixLayoutDestroy(_a_layout);
			}

			if (_operation != nullptr)
			{
				cublasLtMatmulDescDestroy(_operation);
			}
		}

		Descriptors(const Descriptors&) = delete;
		Descriptors& operator=(const Descriptors&) = delete;

		bool Ok() const { return _ok && Handle() != nullptr; }
		i32 Layout() const { return _layout; }
		cudaDataType_t OutType() const { return _out_type; }
		cublasLtMatmulDesc_t Operation() const { return _operation; }
		cublasLtMatrixLayout_t ALayout() const { return _a_layout; }
		cublasLtMatrixLayout_t BLayout() const { return _b_layout; }
		cublasLtMatrixLayout_t CLayout() const { return _c_layout; }

	private:
		void Check(cublasStatus_t status) { _ok = _ok && status == CUBLAS_STATUS_SUCCESS; }

		i32 _layout;
		cudaDataType_t _out_type;
		bool _ok = false;
		cublasLtMatmulDesc_t _operation = nullptr;
		cublasLtMatrixLayout_t _a_layout = nullptr;
		cublasLtMatrixLayout_t _b_layout = nullptr;
		cublasLtMatrixLayout_t _c_layout = nullptr;
	};

	// The 8 raw words of an algorithm (cublasLtMatmulAlgo_t is 8 x u64), as signed int64 for Python.
	static inline void ToWords(const cublasLtMatmulAlgo_t& algorithm, i64* words)
	{
		for (i32 i = 0; i < 8; ++i)
		{
			words[i] = static_cast<i64>(algorithm.data[i]);
		}
	}

	static inline cublasLtMatmulAlgo_t FromWords(const i64* words)
	{
		cublasLtMatmulAlgo_t algorithm{};
		for (i32 i = 0; i < 8; ++i)
		{
			algorithm.data[i] = static_cast<u64>(words[i]);
		}
		return algorithm;
	}

	// FP32 accumulator, no TF32 inputs, and cublasLtMatmulAlgoCheck accepts the algorithm for these descriptors with at
	// most workspace_max bytes of workspace (*workspace = what it needs).
	static inline bool CheckAlgorithm(const Descriptors& descriptors, const cublasLtMatmulAlgo_t& algorithm, u64 workspace_max, u64* workspace)
	{
		u64 flags = 0;
		u64 written = 0;
		if (!descriptors.Ok()
			|| cublasLtMatmulAlgoCapGetAttribute(&algorithm, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &flags, sizeof(flags), &written)
				!= CUBLAS_STATUS_SUCCESS
			|| (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_TYPE_MASK) != CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F
			|| (flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_TF32) != 0)
		{
			return false;
		}

		cublasLtMatmulHeuristicResult_t result{};
		if (cublasLtMatmulAlgoCheck(Handle(), descriptors.Operation(), descriptors.ALayout(), descriptors.BLayout(), descriptors.CLayout(), descriptors.CLayout(), &algorithm, &result)
				!= CUBLAS_STATUS_SUCCESS
			|| result.state != CUBLAS_STATUS_SUCCESS || result.workspaceSize > workspace_max)
		{
			return false;
		}

		*workspace = result.workspaceSize;
		return true;
	}

	// Algorithm `id` with config[0..7] = CUBLASLT_ALGO_CONFIG_* attributes 1..8 (a field the algorithm does not expose
	// may fail to set only when its requested value is the default 0), then CheckAlgorithm.
	static inline bool AlgorithmFromConfig(
		const Descriptors& descriptors, i32 algorithm_id, const i64* config, u64 workspace_max, cublasLtMatmulAlgo_t* algorithm, u64* workspace)
	{
		if (!descriptors.Ok())
		{
			return false;
		}

		const cudaDataType_t out_type = descriptors.OutType();
		if (cublasLtMatmulAlgoInit(Handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, out_type, out_type, algorithm_id, algorithm)
			!= CUBLAS_STATUS_SUCCESS)
		{
			return false;
		}

		for (i32 attribute = 1; attribute < CONFIG_FIELDS; ++attribute)
		{
			const cublasLtMatmulAlgoConfigAttributes_t attribute_id = static_cast<cublasLtMatmulAlgoConfigAttributes_t>(attribute);
			const i64 value = config[attribute - 1];
			cublasStatus_t status;
			if (attribute >= 7)
			{
				const u16 narrow = static_cast<u16>(value);
				status = cublasLtMatmulAlgoConfigSetAttribute(algorithm, attribute_id, &narrow, sizeof(narrow));
			}
			else
			{
				const u32 wide = static_cast<u32>(value);
				status = cublasLtMatmulAlgoConfigSetAttribute(algorithm, attribute_id, &wide, sizeof(wide));
			}

			if (status != CUBLAS_STATUS_SUCCESS && value != 0)
			{
				return false;
			}
		}

		return CheckAlgorithm(descriptors, *algorithm, workspace_max, workspace);
	}

	// Enqueues out = x . W^T; weight is W [n][k] or Wt [k][n] according to the layout's bit 1. The workspace must hold
	// what the check or the heuristic's entry reported for this algorithm (null / 0 when it needs none).
	static inline cublasStatus_t Run(const Descriptors& descriptors, const cublasLtMatmulAlgo_t& algorithm, const void* x, const void* weight,
		void* out, void* workspace, u64 workspace_bytes, cudaStream_t stream)
	{
		if (!descriptors.Ok())
		{
			return CUBLAS_STATUS_NOT_INITIALIZED;
		}

		const f32 alpha = 1.f, beta = 0.f;
		const bool row_major = (descriptors.Layout() & ROW) != 0;
		return cublasLtMatmul(Handle(), descriptors.Operation(), &alpha, row_major ? x : weight, descriptors.ALayout(), row_major ? weight : x, descriptors.BLayout(), &beta, out,
			descriptors.CLayout(), out, descriptors.CLayout(), &algorithm, workspace, workspace_bytes, stream);
	}
}

// gemm/cublaslt_pinned_binding.cpp
// Torch-free Python entry points over gemm/cublaslt_pinned.h, for an extension
// built from C++ sources only (g++, no torch headers, linked with -lcublasLt).
// Device pointers and the stream are ints; an algorithm is its 8 raw words
// as a list of signed int64.
//   cublaslt_config(layout, m, n, k, f32, id, config[8], workspace_max) -> [8 words, workspace bytes], or [] if the
//       algorithm id + CONFIG fields are not available / do not pass the checks (cublaslt_pinned.h AlgorithmFromConfig)
//   cublaslt_check(layout, m, n, k, f32, words[8], workspace_max) -> workspace bytes, or -1 (cublaslt_pinned.h CheckAlgorithm)
//   cublaslt_run(layout, m, n, k, f32, words[8], x, w, out, workspace, workspace_bytes, stream) -> cublasStatus_t (0 = ok)

std::vector<int64_t> cublaslt_config(int64_t layout, int64_t tokens, int64_t output_rows, int64_t k, bool f32_out, int64_t algorithm_id,
	const std::vector<int64_t>& config, int64_t workspace_max)
{
	const okc::cublaslt::Descriptors descriptors{ static_cast<i32>(layout), tokens, output_rows, k, f32_out };
	cublasLtMatmulAlgo_t algorithm{};
	u64 workspace = 0;
	if (!okc::cublaslt::AlgorithmFromConfig(descriptors, static_cast<i32>(algorithm_id), config.data(), static_cast<u64>(workspace_max), &algorithm, &workspace))
	{
		return {};
	}

	std::vector<int64_t> row(9);
	okc::cublaslt::ToWords(algorithm, row.data());
	row[8] = static_cast<int64_t>(workspace);
	return row;
}

int64_t cublaslt_check(
	int64_t layout, int64_t tokens, int64_t output_rows, int64_t k, bool f32_out, const std::vector<int64_t>& words, int64_t workspace_max)
{
	const okc::cublaslt::Descriptors descriptors{ static_cast<i32>(layout), tokens, output_rows, k, f32_out };
	u64 workspace = 0;
	if (!okc::cublaslt::CheckAlgorithm(descriptors, okc::cublaslt::FromWords(words.data()), static_cast<u64>(workspace_max), &workspace))
	{
		return -1;
	}

	return static_cast<int64_t>(workspace);
}

int64_t cublaslt_run(int64_t layout, int64_t tokens, int64_t output_rows, int64_t k, bool f32_out, const std::vector<int64_t>& words, int64_t x, int64_t weights,
	int64_t out, int64_t workspace, int64_t workspace_bytes, int64_t stream)
{
	const okc::cublaslt::Descriptors descriptors{ static_cast<i32>(layout), tokens, output_rows, k, f32_out };
	return static_cast<int64_t>(okc::cublaslt::Run(descriptors, okc::cublaslt::FromWords(words.data()), reinterpret_cast<const void*>(x),
		reinterpret_cast<const void*>(weights), reinterpret_cast<void*>(out), reinterpret_cast<void*>(workspace),
		static_cast<u64>(workspace_bytes), reinterpret_cast<cudaStream_t>(stream)));
}

'''
)


# Host side of the pinned cuBLASLt GEMMs (gemm/cublaslt_pinned.h, through its binding).
#
# out [m, n] = x [m, k] . W^T with W [n, k] BF16 and FP32 accumulation; layout bit 0
# = row-major formulation, bit 1 = the kernel reads the K-major copy W^T [k, n].
# An algorithm is its 8 cublasLtMatmulAlgo_t words; a pick is used
# only after it passed _cublaslt_valid, a coarse test against torch.mm, else the caller keeps torch.mm.


def _cublaslt_run(
    extension,
    layout,
    words,
    x,
    w,
    out,
):
    """out = x . W^T on algorithm `words` (w: W [n, k], or W^T [k, n] when layout & 2; FP32 out when out is FP32) on the
    current stream. Returns the cuBLAS status (0: launched).
    """
    return extension.cublaslt_run(
        layout,
        x.shape[0],
        out.shape[1],
        x.shape[1],
        out.dtype == torch.float32,
        words,
        x.data_ptr(),
        w.data_ptr(),
        out.data_ptr(),
        0,
        0,
        torch.cuda.current_stream().cuda_stream,
    )


def _cublaslt_valid(
    extension,
    layout,
    words,
    w,
    operand,
    m,
    f32,
    generator,
):
    """True when algorithm `words` on operand (w, or its K-major copy) launches and lands near torch.mm on a synthetic
    x [m, k] drawn from generator: max |out - ref| <= 2e-2 max |ref| + 1e-3. That catches a wrong layout or kernel, not a
    precision loss."""
    x = torch.randn((m, w.shape[1]), generator=generator, device=w.device, dtype=torch.float32).to(
        torch.bfloat16
    )
    out = torch.empty((m, w.shape[0]), dtype=torch.float32 if f32 else torch.bfloat16, device=w.device)
    if _cublaslt_run(
        extension,
        layout,
        words,
        x,
        operand,
        out,
    ):
        return False
    ref = torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else torch.mm(x, w.t())
    return float((out.float() - ref.float()).abs().max()) <= 2e-2 * float(ref.float().abs().max()) + 1e-3


def _cublaslt_pick(
    extension,
    layout,
    m,
    w,
    operand,
    f32,
    algo_id,
    algo_config,
    generator,
    words=None,
):
    """The validated algorithm for x [m, k] . W^T (w: W [n, k]; operand: the one layout `layout` reads), or None:
    `words` (from one cuBLAS build; needs the extension's cublaslt_check) when this cuBLAS's cublasLtMatmulAlgoCheck
    accepts them as is, else
    the algorithm built from algorithm id `algo_id` and its 8 config values `algo_config` (tile, split-K, reduction,
    swizzle, custom, stages, inner, cluster)."""
    n, k = w.shape
    try:
        algo = None
        if words is not None and extension.cublaslt_check(layout, m, n, k, f32, list(words), 0) >= 0:
            algo = list(words)
        if algo is None:
            row = extension.cublaslt_config(layout, m, n, k, f32, algo_id, algo_config, 0)
            if not row:
                return None
            algo = row[:8]
        return algo if _cublaslt_valid(extension, layout, algo, w, operand, m, f32, generator) else None
    # cuBLASLt without this algorithm / configuration; any other error here also ends as None
    except Exception:
        return None


def _pin_cublaslt_gemms(st, dev):
    """st["cublaslt"] = {(T, GEMM): (layout, the 8 algo words)} for the picks that pass their checks."""
    st["cublaslt"] = {}
    # (seeds the synthetic check input only)
    generator = torch.Generator(device=dev)
    generator.manual_seed(1234)
    for (T, key), (layout, algo_id, algo_config, words) in _CUBLASLT_PICKS.items():
        weight_key, _, f32 = _CUBLASLT_GEMMS[key]
        w = st[weight_key]
        algo = _cublaslt_pick(_EXT["cublaslt"], layout, T, w, w, f32, algo_id, algo_config, generator, words)
        if algo is not None:
            st["cublaslt"][(T, key)] = (layout, algo)


def _wide_gemm(state, T, key, x):
    """x [T, K] bf16 @ W^T -> [T, N] (fp32 for "pooler_router", else bf16): the pinned cuBLASLt algorithm for (T, key) when it passed
    its checks, else torch.mm."""
    weight_key, n, f32 = _CUBLASLT_GEMMS[key]
    pick = state["cublaslt"].get((T, key))
    if pick is not None:
        layout, algo = pick
        out = torch.empty((T, n), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
        status = _cublaslt_run(_EXT["cublaslt"], layout, algo, x, state[weight_key], out)
        assert status == 0, f"cublasLtMatmul: status {status}"
        return out
    if f32:
        return torch.mm(x, state[weight_key].t(), out_dtype=torch.float32)
    return torch.mm(x, state[weight_key].t())


# The wide path's own GEMMs: the m = 128 qkv (split-K over clusters of 3 CTAs, wgmma
# on shared-memory operands, bf16 out), the 12-bit wgmma GEMM, the token-pair and
# token-slice GEMMs.
_WIDE_GEMM_SOURCE = (
    r'''#include <cstdio>
#include <cstdlib>
'''
    + _CORE_TYPES_H
    + r'''#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_FATAL_H
    + r'''#include <cuda_runtime.h>
'''
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + r'''#include <cuda.h>
#include <cudaTypedefs.h>
'''
    + _CORE_TENSOR_MAP_H
    + _CORE_WARP_CUH
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + r'''// gemm/token_pair_wgmma_gemm.cuh
// token-pair GEMM: Hopper BF16 GEMM for the dense projections at T = 256 tokens (the decode layer's o / unpooler at 32
// requests x 8 tokens):
// out[256, N] = x[256, K] . W^T, W [N, K] BF16 as given, x [256, K] BF16, FP32 accumulation, output through an
// epilogue functor over the CTA's staged tile.
//
// Operating model (TokenPairWgmmaGemmKernel):
//   swap-AB:  the weight is the wgmma A operand (64 rows per instruction, from shared memory) and the tokens are the
//             wgmma N, so the instruction stays wide at small token counts; operands are K-major 128-byte-swizzled TMA
//             tiles of 64 k per stage
//   cluster:  2 CTAs = one 128-row tile; CTA rank r owns tokens [128 r, +128) over the whole K (no reduction). Each
//             CTA loads half of the W stage (rows [64 r, +64)) multicast to both, and its own x half. A W slot of a
//             CTA is written by both CTAs' copies, so a slot is free only when both CTAs' consumers released it: every
//             consumer warp arrives on its own and the peer's empty barrier (count 16)
//   threads:  384 = producer warpgroup 0 (setmaxnreg 40; one lane issues the TMA copies) + consumer warpgroups 1, 2
//             (setmaxnreg 232; warpgroup g owns rows [64 g, +64), m64n128). One CTA per SM (~200 KB smem), grid
//             N / 64 <= 132: every CTA co-resident, so an epilogue functor may synchronize the whole grid
//   PDL:      stage 0's W copy is issued before griddepcontrol.wait (weights never depend on the predecessor), every
//             other copy after it in stage order (an x copy queued behind a burst of W copies in the per-SM TMA FIFO
//             delayed first data by ~1 us); consumers wait again before the epilogue; launch_dependents is left to
//             the functor
//   epilogue: the CTA's finished FP32 tile is staged in the drained ring as [token - t0][STAGE_STRIDE] (row stride
//             132 floats: conflict-free fragment stores, 16-byte aligned rows) and all 256 consumer threads call
//             Epilogue::Run(tile, row0, t0, thread, preload_state); Epilogue::Preload(preload_state, row0, t0, thread) runs 2 k blocks before the
//             end of the main loop (loads issued there land under the last stages). Named barrier 1 (256 threads) is
//             free for the functor
//   exit:     the cluster barrier is arrived right after start-up and waited on before exit, which does NOT wait for
//             the peer's consumers: a lagging peer may still arrive on this CTA's empty barriers (MbarArriveRemoteCta)
//             after this CTA's main loop. The functor must therefore synchronize the cluster or the grid after the
//             main loop before the CTA exits (decode's TokenPairBoundaryEpilogue does: its grid barrier is reached only after every
//             CTA's main loop)
// Limits measured: DSMEM 17-20 B/clk/SM (ld.shared::cluster v4, bulk copies, st.shared::cluster alike),
// so no cluster reduction of a 32-64 KB partial is cheaper than ~1 us; each SM's stream is bound by its ring (~170 KB in
// flight) over the ~2.4 us loaded DRAM latency (4.2-4.4 TB/s in the loop); x through cp.async or a separate TMA ring
// (W running ahead) was slower (the per-SM TMA FIFO queues x behind W); per-tile K rotation slower.

namespace okc::token_pair
{
	constexpr i32 THREADS = 384;
	constexpr i32 CONSUMER_THREADS = 256;
	constexpr i32 TILE_ROWS = 128;
	constexpr i32 STAGE_K = 64;
	constexpr i32 CONSUMER_WARPS = 8;
	constexpr i32 STAGE_STRIDE = 132; // floats per staged token row (128 rows + 4)

	template<i32 STAGES_>
	struct TokenPairConfig
	{
		static constexpr i32 TOKENS = 128; // tokens per CTA
		static constexpr i32 STAGES = STAGES_;
		static constexpr i32 ACCUMULATORS = TOKENS / 2;
		static constexpr i32 COLUMN_GROUPS = TOKENS / 8;
		static constexpr i32 WEIGHT_BYTES = TILE_ROWS * STAGE_K * 2;
		static constexpr i32 X_BYTES = TOKENS * STAGE_K * 2;
		static constexpr i32 STAGE_BYTES = WEIGHT_BYTES + X_BYTES;
		static constexpr i32 BARS = STAGES * STAGE_BYTES;
		static constexpr i32 SMEM_BYTES = BARS + 16 * STAGES;
		static_assert(SMEM_BYTES <= 227 * 1024, "shared memory");
	};

	template<class KernelConfig, class Epilogue>
	__global__ __launch_bounds__(THREADS, 1) void TokenPairWgmmaGemmKernel(const __grid_constant__ CUtensorMap weight_half_map,
		const __grid_constant__ CUtensorMap x_map, const i32 k_blocks, const Epilogue epilogue)
	{
		extern __shared__ __align__(1024) u8 smem[];
		const i32 thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
		const u32 base = ptx::SharedAddress(smem);
		const u32 full_bar0 = base + KernelConfig::BARS, empty_bar0 = full_bar0 + 8 * KernelConfig::STAGES;
		const i32 rank = static_cast<i32>(ptx::ClusterRank()), tile = blockIdx.x / 2;
		if (thread == 0)
		{
			for (i32 i = 0; i < KernelConfig::STAGES; ++i)
			{
				ptx::MbarInit(full_bar0 + 8 * i, 1);
				ptx::MbarInit(empty_bar0 + 8 * i, 2 * CONSUMER_WARPS);
			}
			ptx::FenceMbarrierInit();
		}
		__syncthreads();
		// the peer's barriers are initialized before any multicast copy or remote arrive targets them
		ptx::ClusterArriveRelease();
		ptx::ClusterWaitAcquire();
		ptx::ClusterArriveRelaxed();

		if (warp < 4)
		{
			ptx::SetMaxNRegDec<40>();
			if (thread == 0)
			{
				const u64 weight_policy = ptx::EvictFirstPolicy(), x_policy = ptx::EvictLastPolicy();
				i32 slot = 0;
				u32 phase = 0;
#pragma unroll 1
				for (i32 k = 0; k < k_blocks; ++k)
				{
					if (k >= KernelConfig::STAGES)
					{
						ptx::MbarWait(empty_bar0 + 8 * slot, phase ^ 1);
					}
					ptx::MbarArriveExpectTx(full_bar0 + 8 * slot, KernelConfig::STAGE_BYTES);
					const u32 slot_address = base + slot * KernelConfig::STAGE_BYTES;
					ptx::TmaLoad2dMulticastHint(slot_address + rank * (KernelConfig::WEIGHT_BYTES / 2), &weight_half_map, full_bar0 + 8 * slot, k * STAGE_K,
						tile * TILE_ROWS + 64 * rank, static_cast<u16>(3), weight_policy);
					if (k == 0)
					{
						ptx::PdlWait();
					}
					ptx::TmaLoad2dHint(slot_address + KernelConfig::WEIGHT_BYTES, &x_map, full_bar0 + 8 * slot, k * STAGE_K, KernelConfig::TOKENS * rank, x_policy);
					if (++slot == KernelConfig::STAGES)
					{
						slot = 0;
						phase ^= 1;
					}
				}
			}
			ptx::ClusterWait();
			return;
		}

		ptx::SetMaxNRegInc<232>();
		const i32 warpgroup = warp / 4 - 1, warpgroup_thread = thread - 128 * (warpgroup + 1), consumer_thread = thread - 128;
		const u32 peer_empty_bar0 = ptx::MapShared(empty_bar0, static_cast<u32>(rank ^ 1));
		f32 acc[KernelConfig::ACCUMULATORS];
#pragma unroll
		for (i32 j = 0; j < KernelConfig::ACCUMULATORS; ++j)
		{
			acc[j] = ptx::OpaqueZeroF32();
		}
		typename Epilogue::PreloadState preload_state;
		i32 slot = 0, previous_slot = -1;
		u32 phase = 0;
#pragma unroll 1
		for (i32 k = 0; k < k_blocks; ++k)
		{
			if (k == (k_blocks > 2 ? k_blocks - 2 : 0))
			{
				epilogue.Preload(preload_state, tile * TILE_ROWS, KernelConfig::TOKENS * rank, consumer_thread);
			}
			ptx::MbarWait(full_bar0 + 8 * slot, phase);
			ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);
			ptx::WgmmaFence();
			const u32 slot_address = base + slot * KernelConfig::STAGE_BYTES;
#pragma unroll
			for (i32 k_step = 0; k_step < 4; ++k_step)
			{
				// K-major operands in the 128-byte swizzle: rows of 128 B (64 k), 8-row core groups 1024 B apart; +32 B = +16 k
				const u64 weight_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(slot_address + warpgroup * (KernelConfig::WEIGHT_BYTES / 2) + 32 * k_step, 0, 1024);
				const u64 x_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(slot_address + KernelConfig::WEIGHT_BYTES + 32 * k_step, 0, 1024);
				ptx::WgmmaBf16Ss<KernelConfig::TOKENS>(acc, weight_descriptor, x_descriptor);
			}
			ptx::WgmmaCommit();
			ptx::WgmmaWait<1>();
			ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);
			if (previous_slot >= 0 && lane == 0)
			{
				ptx::MbarArrive(empty_bar0 + 8 * previous_slot);
				ptx::MbarArriveRemoteCta(peer_empty_bar0 + 8 * previous_slot);
			}
			previous_slot = slot;
			if (++slot == KernelConfig::STAGES)
			{
				slot = 0;
				phase ^= 1;
			}
		}
		ptx::WgmmaWait<0>();
		ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);
		// the last slot's release is never needed (no copy follows); the ring is drained: stage at its start once both
		// warpgroups are past their main loop (the peer may still multicast into OUR ring only for stages we have not
		// consumed, and we consumed all of them)
		ptx::NamedBarrierSync(1, CONSUMER_THREADS);
		const i32 row = 64 * warpgroup + 16 * (warpgroup_thread / 32) + lane / 4, token = 2 * (lane % 4);
#pragma unroll
		for (i32 j = 0; j < KernelConfig::COLUMN_GROUPS; ++j)
		{
			const u32 token_address = base + 4 * ((8 * j + token) * STAGE_STRIDE + row);
			ptx::StoreSharedF32(token_address, acc[4 * j]);
			ptx::StoreSharedF32(token_address + 4 * STAGE_STRIDE, acc[4 * j + 1]);
			ptx::StoreSharedF32(token_address + 32, acc[4 * j + 2]);
			ptx::StoreSharedF32(token_address + 4 * STAGE_STRIDE + 32, acc[4 * j + 3]);
		}
		ptx::PdlWait();
		ptx::NamedBarrierSync(1, CONSUMER_THREADS);
		epilogue.Run(reinterpret_cast<const f32*>(smem), tile * TILE_ROWS, KernelConfig::TOKENS * rank, consumer_thread, preload_state);
		ptx::ClusterWait();
	}

	template<class KernelConfig, class Epilogue>
	static cudaError_t LaunchTokenPair(
		const CUtensorMap& weight_half_map, const CUtensorMap& x_map, i32 output_rows, i32 k, const Epilogue& epilogue, cudaStream_t stream, bool pdl)
	{
		return okc::Launch<TokenPairWgmmaGemmKernel<KernelConfig, Epilogue>>(
			okc::LaunchSpec{ dim3(static_cast<u32>(output_rows / TILE_ROWS * 2)), dim3(THREADS), KernelConfig::SMEM_BYTES, stream, pdl, dim3(2) }, weight_half_map,
			x_map, k / STAGE_K, epilogue);
	}
}

// gemm/token_slice_wgmma_gemm.cuh
// token-slice GEMM: Hopper BF16 GEMM with a 64-token slice as the wgmma M, for the decode layer's fused pooler + router rows at T = 128 /
// 256: out[T, N] FP32 = x[T, K] . W^T, x and W BF16 as given, FP32 accumulation in k order per output element (the sums of a
// sequential GEMM: the outputs are bit-identical to cuBLAS's on these shapes). It exists because cuBLAS's kernel never
// triggers its dependents.
//
// Operating model:
//   grid:     T / 64 token slices x N / ROWS row tiles, one CTA per SM. A CTA owns tokens [64 s, +64) and rows [ROWS t, +ROWS).
//   warps:    warpgroup 0 is the producer (setmaxnreg 40, one lane issues the TMA copies); each consumer warpgroup owns a share
//             of the tile's rows (ROWS0, ROWS1; ROWS1 = 0: one consumer warpgroup) and runs m64 n(share) k16 on the same x slice.
//   ring:     STAGES slots of [64 tokens x 64 k] x + [ROWS x 64 k] W in the 128-byte swizzle; full[slot] count 1, empty[slot]
//             one arrive per consumer warp.
//   L2:       x and the output evict_last; W on the default policy on purpose: evict_first makes this kernel 1.6 us shorter at
//             T = 256 and the MoE behind it ends 2.2 us later.
//   PDL:      stage 0's W copy is issued before griddepcontrol.wait (weights never depend on the predecessor), everything else
//             after it; the consumers trigger the dependents after their main loop, before the stores.
//   epilogue: every consumer thread stores its accumulators straight to global memory (a lane fragment holds 2 consecutive
//             columns of 2 tokens; a TMA store of the staged tile is not faster).
// Invariants: only weight data moves before griddepcontrol.wait; slot 0's expect_tx covers its W and x
// copies together; a slot is released only after the wgmma group that reads it retired (wait_group 1 retires the previous stage).

namespace okc::token_slice
{
	constexpr i32 SLICE_TOKENS = 64;
	constexpr i32 STAGE_K = 64;

	template<i32 ROWS0_, i32 ROWS1_, i32 STAGES_>
	struct Config
	{
		static constexpr i32 ROWS0 = ROWS0_;
		static constexpr i32 ROWS1 = ROWS1_;
		static constexpr i32 ROWS = ROWS0 + ROWS1;
		static constexpr i32 STAGES = STAGES_;
		static constexpr i32 THREADS = ROWS1 == 0 ? 256 : 384;
		static constexpr i32 CONSUMER_WARPS = ROWS1 == 0 ? 4 : 8;
		static constexpr i32 X_BYTES = SLICE_TOKENS * STAGE_K * 2;
		static constexpr i32 WEIGHT_BYTES = ROWS * STAGE_K * 2;
		static constexpr i32 STAGE_BYTES = X_BYTES + WEIGHT_BYTES;
		static constexpr i32 BARS = STAGES * STAGE_BYTES;
		static constexpr i32 SMEM_BYTES = BARS + 16 * STAGES;
		static_assert(SMEM_BYTES <= 227 * 1024, "shared memory");
		static_assert(ROWS0 % 8 == 0 && ROWS1 % 8 == 0, "n8 column groups");
	};

	// The main loop of a consumer warpgroup with GROUP_ROWS rows at W row offset weight_offset of the slot, then its stores.
	template<class KernelConfig, i32 GROUP_ROWS>
	__device__ __forceinline__ void Consumer(const u32 base, const u32 full_bar0, const u32 empty_bar0, const i32 weight_offset, const i32 row0, const i32 token0,
		const i32 warp_in_group, const i32 lane, f32* __restrict__ out, const i32 output_rows, const i32 k_blocks)
	{
		f32 acc[GROUP_ROWS / 2];
#pragma unroll
		for (i32 j = 0; j < GROUP_ROWS / 2; ++j)
		{
			acc[j] = ptx::OpaqueZeroF32();
		}
		i32 slot = 0, previous_slot = -1;
		u32 phase = 0;
#pragma unroll 1
		for (i32 k = 0; k < k_blocks; ++k)
		{
			ptx::MbarWait(full_bar0 + 8 * slot, phase);
			ptx::PinF32<GROUP_ROWS / 2>(acc);
			ptx::WgmmaFence();
			const u32 slot_address = base + slot * KernelConfig::STAGE_BYTES;
#pragma unroll
			for (i32 k_step = 0; k_step < 4; ++k_step)
			{
				const u64 x_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(slot_address + 32 * k_step, 0, 1024);
				const u64 weight_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(slot_address + KernelConfig::X_BYTES + weight_offset + 32 * k_step, 0, 1024);
				ptx::WgmmaBf16Ss<GROUP_ROWS>(acc, x_descriptor, weight_descriptor);
			}
			ptx::WgmmaCommit();
			ptx::WgmmaWait<1>();
			ptx::PinF32<GROUP_ROWS / 2>(acc);
			if (previous_slot >= 0 && lane == 0)
			{
				ptx::MbarArrive(empty_bar0 + 8 * previous_slot);
			}
			previous_slot = slot;
			if (++slot == KernelConfig::STAGES)
			{
				slot = 0;
				phase ^= 1;
			}
		}
		ptx::WgmmaWait<0>();
		ptx::PinF32<GROUP_ROWS / 2>(acc);
		ptx::PdlLaunchDependents();
		// acc[4 j + 2 h + p] = (token 16 warp + 8 h + lane / 4, column 8 j + 2 (lane % 4) + p)
		const i32 token = token0 + 16 * warp_in_group + lane / 4;
		const i32 column = row0 + 2 * (lane % 4);
		const u64 policy = ptx::EvictLastPolicy();
#pragma unroll
		for (i32 j = 0; j < GROUP_ROWS / 8; ++j)
		{
			f32* destination = out + static_cast<u64>(token) * output_rows + column + 8 * j;
			ptx::StoreHintF32x2(destination, acc[4 * j], acc[4 * j + 1], policy);
			ptx::StoreHintF32x2(destination + static_cast<u64>(8) * output_rows, acc[4 * j + 2], acc[4 * j + 3], policy);
		}
	}

	template<class KernelConfig>
	__global__ __launch_bounds__(KernelConfig::THREADS, 1) void TokenSliceWgmmaGemmKernel(const __grid_constant__ CUtensorMap weight_map,
		const __grid_constant__ CUtensorMap x_map, f32* out, const i32 output_rows, const i32 k_blocks, const i32 slices)
	{
		extern __shared__ __align__(1024) u8 smem[];
		const i32 thread = threadIdx.x, warp = thread / 32, lane = thread % 32;
		const u32 base = ptx::SharedAddress(smem);
		const u32 full_bar0 = base + KernelConfig::BARS, empty_bar0 = full_bar0 + 8 * KernelConfig::STAGES;
		const i32 tile = blockIdx.x / slices, slice = blockIdx.x % slices;
		if (thread == 0)
		{
			for (i32 i = 0; i < KernelConfig::STAGES; ++i)
			{
				ptx::MbarInit(full_bar0 + 8 * i, 1);
				ptx::MbarInit(empty_bar0 + 8 * i, KernelConfig::CONSUMER_WARPS);
			}
			ptx::FenceMbarrierInit();
		}
		__syncthreads();
		if (warp < 4)
		{
			ptx::SetMaxNRegDec<40>();
			if (thread == 0)
			{
				const u64 x_policy = ptx::EvictLastPolicy();
				ptx::MbarArriveExpectTx(full_bar0, KernelConfig::STAGE_BYTES);
				ptx::TmaLoad2d(base + KernelConfig::X_BYTES, &weight_map, full_bar0, 0, tile * KernelConfig::ROWS);
				ptx::PdlWait();
				i32 slot = 0;
				u32 phase = 0;
#pragma unroll 1
				for (i32 k = 0; k < k_blocks; ++k)
				{
					const u32 slot_address = base + slot * KernelConfig::STAGE_BYTES;
					if (k >= KernelConfig::STAGES)
					{
						ptx::MbarWait(empty_bar0 + 8 * slot, phase ^ 1);
					}
					if (k > 0)
					{
						ptx::MbarArriveExpectTx(full_bar0 + 8 * slot, KernelConfig::STAGE_BYTES);
					}
					ptx::TmaLoad2dHint(slot_address, &x_map, full_bar0 + 8 * slot, k * STAGE_K, slice * SLICE_TOKENS, x_policy);
					if (k > 0)
					{
						ptx::TmaLoad2d(slot_address + KernelConfig::X_BYTES, &weight_map, full_bar0 + 8 * slot, k * STAGE_K, tile * KernelConfig::ROWS);
					}
					if (++slot == KernelConfig::STAGES)
					{
						slot = 0;
						phase ^= 1;
					}
				}
			}
			return;
		}
		ptx::SetMaxNRegInc<232>();
		const i32 warpgroup = warp / 4 - 1, warp_in_group = warp & 3;
		if (warpgroup == 0)
		{
			Consumer<KernelConfig, KernelConfig::ROWS0>(base, full_bar0, empty_bar0, 0, tile * KernelConfig::ROWS, slice * SLICE_TOKENS, warp_in_group, lane, out, output_rows, k_blocks);
		}
		else if constexpr (KernelConfig::ROWS1 > 0)
		{
			Consumer<KernelConfig, KernelConfig::ROWS1>(base, full_bar0, empty_bar0, KernelConfig::ROWS0 * 128, tile * KernelConfig::ROWS + KernelConfig::ROWS0, slice * SLICE_TOKENS, warp_in_group, lane, out, output_rows, k_blocks);
		}
	}

	template<class KernelConfig>
	static cudaError_t Launch(const void* weights, const void* x, f32* out, i32 tokens, i32 output_rows, i32 k, cudaStream_t stream, bool pdl)
	{
		const CUtensorMap weight_map = okc::EncodeBf16Sw128(weights, static_cast<u64>(output_rows), static_cast<u64>(k), KernelConfig::ROWS);
		const CUtensorMap x_map = okc::EncodeBf16Sw128(x, static_cast<u64>(tokens), static_cast<u64>(k), SLICE_TOKENS);
		const i32 slices = tokens / SLICE_TOKENS;
		return okc::Launch<TokenSliceWgmmaGemmKernel<KernelConfig>>(
			okc::LaunchSpec{ dim3(static_cast<u32>(output_rows / KernelConfig::ROWS * slices)), dim3(KernelConfig::THREADS), KernelConfig::SMEM_BYTES, stream, pdl }, weight_map, x_map, out, output_rows,
			k / STAGE_K, slices);
	}
}

#include <type_traits>
'''
    + _CORE_CONVERT_CUH
    + _CORE_MMA_CUH
    + _GEMM_PACKED12_MMA_COMMON_CUH
    + _CORE_TRACE_HANDLE_CUH
    + r'''// gemm/packed12_wgmma_gemm.cuh
// packed12 wgmma GEMM: out[TOKENS, N] (BF16) = x[TOKENS, K] (BF16) @ W[N, K]^T with W
// stored as lossless 12-bit codes and decoded straight into the A registers of RS wgmma
// (A in registers, B in shared memory; swap-AB: 64 weight rows = wgmma M, tokens =
// wgmma N).
//
// Operating model (everything is a compile-time constant of Config):
//   grid:     ROW_TILES CTAs, one per SM (288 threads). CTA b owns row tile b (64 rows), and streams all STAGES stages of
//             128 k each.
//   warps:    0-3 consumer warpgroup 0, 4-7 consumer warpgroup 1, 8 producer warp.
//   ring:     SLOTS slots, each = one 12 KB W page (64 rows x 128 k x 12 bit; one bulk copy by producer lane 0,
//             evict_first) + the x tile [2 k-slices][TOKENS][64 k] BF16 in the 128 B swizzle (one 3-D TMA box,
//             evict_last). full[slot]: count 1. empty[slot]: count 4, one arrive per warp of the consuming warpgroup
//             after its wgmma.wait_group 0.
//   consume:  local stage i goes to warpgroup i & 1, which owns an FP32 accumulator (64 x TOKENS); while one
//             warpgroup's MMAs run, the other waits / loads / decodes. Per stage and thread: 6 conflict-free LDS.128
//             (its 96 B of the page), 8 x Decode8 into 32 A registers, wgmma.fence, 8 x wgmma m64nTOKENSk16 RS,
//             commit, wait 0, release.
//   escapes:  weights whose exponent lies outside the 8-exponent window decode to a wrong value w_dec (sign and low
//             byte exact, exponent clamped). The consuming warpgroup copies, for every escape of its stage, the x column
//             x[:, k] out of the slot into Xg [G][TOKENS] between its wgmma issue and its wait (the MMAs run meanwhile),
//             and after the exchange each consumer adds x[:, k] * w_true - x[:, k] * w_dec (two FP32 FMAs) to its half's
//             sums, one escape per row quad and round. That is exact for a token whose x has one nonzero entry.
//             The CTA's escape tables ride on stage 0's barrier (bulk copy outside the ring). Other places cost
//             more: a per-stage register patch (every hit delays its warpgroup's MMA issue), the same copy in the producer
//             warp (refill delay).
//   epilogue: the two warpgroups exchange token halves through the idle ring (fragment-order float4), each adds its
//             half and its escape corrections.
//             SPLIT 1: BF16 conversion, stmatrix.trans into a swizzled token-major staging tile, 16 B stores (128 B per
//             token row).
// Invariants:
//   - escape tables, Xg and the receive buffer never alias a ring slot (the ring may be written until the end);
//   - a stage's escape columns are gathered before its warpgroup releases the slot, and Xg is read only after the
//     epilogue's consumer barrier;
//   - slot 0 is refilled only after all of warpgroup 1 passed its one wait on full_bars[0] parity 0 (first_bar): warpgroup 0's
//     release of stage 0 does not prove that, and a refill flips the phase back under a late warp (lost wakeup, deadlock);
//   - the producer issues exactly the rank's stage count; consumers consume all of them before the epilogue reuses
//     the ring (the first named barrier of the epilogue orders the last wgmma reads before any reuse).
// Fused epilogue (Config Epi = a functor type, SPLIT 1 only; NoEpilogue = the BF16 stores above): the functor rides in
// the kernel parameters (FusedParams) and provides `PreloadState` (per-thread state), `Preload(PreloadState&, row0, thread)` (called by
// every consumer thread at kernel start, before griddepcontrol.wait: it may only read data complete before the launch)
// and `Run(staged, row0, thread, preload_state)` (every consumer thread, once the BF16 tile is staged as [TOKENS][64] with 16 B
// chunk c of token t at chunk c ^ (t & 7); named barrier 1 over the 256 consumer threads is free), instead of the stores.

namespace okc::packed12_wgmma
{
	constexpr i32 ROWS = 64;
	constexpr i32 STAGE_K = 128;
	constexpr i32 PAGE_BYTES = ROWS * STAGE_K * 3 / 2;
	constexpr i32 CONSUMER_THREADS = 256;
	constexpr i32 THREADS = CONSUMER_THREADS + 32;
	constexpr i32 PRODUCER_WARP = CONSUMER_THREADS / 32;
	// the size of the empty trace parameter: one per warp, 8 consumers then the producer
	constexpr i32 TRACE_LANES = THREADS / 32;
	constexpr i32 SMEM_LIMIT = 232448 - 1024; // this GPU's opt-in shared memory per CTA (227 KB), less 1 KB of margin
	// escape capacity per CTA (Xg columns) and per weight row (correction rounds); prepare() falls back beyond it
	constexpr i32 GATHER_MAX = 96;
	constexpr i32 ROUNDS_MAX = 8;
	// escape table words: gather[GATHER_MAX] (local stage << 8 | k in stage, sorted, 0xFFFFFFFF = none),
	// rounds[4] (correction rounds per 16-row block), fix[64 rows][ROUNDS_MAX] (Xg column or 0xFFFFFFFF),
	// minus_decoded[64 rows][ROUNDS_MAX] (-w_dec, FP32 bits), true[64 rows][ROUNDS_MAX] (w_true, FP32 bits)
	constexpr i32 TABLE_GATHER = 0;
	// gather[GATHER_MAX + 4]: warpgroup 0's entries (even local stages), then warpgroup 1's, then sentinels
	constexpr i32 TABLE_ROUNDS = GATHER_MAX + 4;
	// rounds[4], then the index of warpgroup 1's first gather entry
	constexpr i32 TABLE_WARPGROUP1 = TABLE_ROUNDS + 4;
	constexpr i32 TABLE_FIX = TABLE_ROUNDS + 8;
	constexpr i32 TABLE_MINUS_DECODED = TABLE_FIX + ROWS * ROUNDS_MAX;
	constexpr i32 TABLE_TRUE = TABLE_MINUS_DECODED + ROWS * ROUNDS_MAX;
	constexpr i32 TABLE_WORDS = (TABLE_TRUE + ROWS * ROUNDS_MAX + 3) & ~3;
	constexpr i32 TABLE_BYTES = TABLE_WORDS * 4;

	struct NoEpilogue
	{
		struct PreloadState
		{
		};
	};

	// What an instance leaves at its default. An instance derives from this and sets TOKENS, N, K and SPLIT (1 or 2); the
	// kernel takes it as Config<Instance>.
	struct ConfigDefaults
	{
		// SLOTS is even: at odd SLOTS the two warpgroups share each slot and a refill's arrive faults (Warp Illegal
		// Instruction, 3 slots in every arrive ordering; none at 2 or 4)
		static constexpr i32 SLOTS = 4;
		static constexpr bool PDL = false; // a programmatic dependent launch
		using Epi = NoEpilogue;
		// PDL: the first PRE_WAIT_PAGES W pages (+ escape tables) stream before griddepcontrol.wait, x (the previous
		// kernel's output) only after it, each remaining W page behind its x box: x queued behind a burst of W pages in
		// the per-SM TMA FIFO delays first data. A slot without a pre-wait page takes its expect_tx arrive after the wait,
		// next to its copies. The consumers trigger the dependent launch after their main loop
		static constexpr i32 PRE_WAIT_PAGES = 0;
	};

	template<class Instance>
	struct Config : Instance
	{
		using Instance::K;
		using Instance::OUTPUT_ROWS;
		using Instance::SLOTS;
		using Instance::SPLIT;
		using Instance::TOKENS;
		using Instance::PDL;
		static constexpr bool FUSED = !std::is_same_v<typename Instance::Epi, NoEpilogue>;
		static constexpr i32 ROW_TILES = OUTPUT_ROWS / ROWS;
		static constexpr i32 CTAS = ROW_TILES * SPLIT;
		static constexpr i32 STAGES = K / STAGE_K;
		static constexpr i32 X_BYTES = TOKENS * STAGE_K * 2;
		static constexpr i32 SLOT_BYTES = PAGE_BYTES + X_BYTES;
		static constexpr i32 ACCUMULATORS = TOKENS / 2;
		static constexpr i32 RING_BYTES = SLOTS * SLOT_BYTES;
		// epilogue scratch inside the idle ring: exchange halves (FP32) (+ SPLIT 2: the shipped half) + staging (BF16)
		static constexpr i32 EXCHANGE_BYTES = ACCUMULATORS * 128 * 4;
		static constexpr i32 STAGING_BYTES = TOKENS * ROWS * 2;
		// outside the ring: receive buffer, escape table, Xg
		static constexpr i32 RECEIVE_BYTES =
			0;
		static constexpr i32 RECEIVE_OFFSET = RING_BYTES;
		static constexpr i32 TABLE_OFFSET = RECEIVE_OFFSET + RECEIVE_BYTES;
		static constexpr i32 X_GATHER_OFFSET = TABLE_OFFSET + TABLE_BYTES;
		static constexpr i32 X_GATHER_BYTES = GATHER_MAX * TOKENS * 2;
		static constexpr i32 SMEM_BYTES = X_GATHER_OFFSET + X_GATHER_BYTES + 1024;

		static_assert(OUTPUT_ROWS % ROWS == 0 && K % STAGE_K == 0, "64-row tiles and 128-k stages");
		static_assert(TOKENS % 16 == 0 && TOKENS <= 256, "token count: multiple of 16 (two halves of n8 blocks)");
		static_assert(EXCHANGE_BYTES + (SPLIT == 2 ? EXCHANGE_BYTES / 2 + 1024 : 0) + STAGING_BYTES <= RING_BYTES,
			"epilogue scratch fits the ring");
		static_assert(SMEM_BYTES <= SMEM_LIMIT, "shared memory");
		static_assert(STAGES / SPLIT >= 2, "both warpgroups get stages");
		// odd: a slot's stages alternate between the warpgroups, so one can poll a slot two phases ahead, where the parity
		// wait (current or preceding phase only) passes on the old phase: stale data, then an over-arrival on the refill
		static_assert(SLOTS % 2 == 0, "each slot belongs to one warpgroup");
		static_assert(SPLIT == 1 || SPLIT == 2, "no split or a pair split");
		static_assert(!PDL || SPLIT == 1, "PDL: no cluster");
		static_assert(!FUSED || SPLIT == 1, "fused epilogue: SPLIT 1");
	};

	struct Params
	{
		const u8* weights = nullptr; // [STAGES][ROW_TILES][PAGE_BYTES] stage-major 12-bit pages
		const u32* tables = nullptr; // [CTAS][TABLE_WORDS] escape tables
		const __nv_bfloat16* x = nullptr;
		__nv_bfloat16* out = nullptr;          // [TOKENS][N]
		u32 exponent_base_bytes = 0;                         // exponent window base replicated in 4 bytes
		okc::TraceHandle<TRACE_LANES> trace{}; // an empty type here
	};

	template<class Epilogue>
	struct FusedParams : Params
	{
		Epilogue epilogue;
	};

	template<class KernelConfig>
	using KernelParams =
		std::conditional_t<KernelConfig::FUSED, FusedParams<typename KernelConfig::Epi>,
		Params
		>
		;

	// Producer lane 0's copies: a W page, then the x box of a stage. The caller has armed the slot's full barrier.
	template<class KernelConfig>
	__device__ __forceinline__ void IssuePage(
		const Params& params, u32 slot_address, u32 full_bar, i32 stage, i32 tile, u64 weight_policy)
	{
		ptx::BulkLoadHint(slot_address, params.weights + (static_cast<u64>(stage) * KernelConfig::ROW_TILES + tile) * PAGE_BYTES, PAGE_BYTES,
			full_bar, weight_policy);
	}

	__device__ __forceinline__ void IssueX(const CUtensorMap* x_map, u32 slot_address, u32 full_bar, i32 stage, u64 x_policy)
	{
		ptx::TmaLoad3dHint(slot_address + PAGE_BYTES, x_map, full_bar, 0, 0, 2 * stage, x_policy);
	}

	// Producer warp, lane 0: refills every slot as soon as its stage is released.
	template<class KernelConfig>
	__device__ __forceinline__ void Produce(const Params& params, const CUtensorMap* x_map, u32 base, u64* full_bars, u64* empty_bars,
		u64* first_bar, i32 stage_begin, i32 count, i32 tile, okc::TraceRef<TRACE_LANES> trace)
	{
		const u64 weight_policy = ptx::EvictFirstPolicy();
		const u64 x_policy = ptx::EvictLastPolicy();
		i32 slot = 0;
		i32 phase = 0;
#pragma unroll 1
		for (i32 i = KernelConfig::SLOTS; i < count; ++i)
		{
			if (i == KernelConfig::SLOTS)
			{
				ptx::MbarWait(ptx::SharedAddress(first_bar), 0); // see Packed12WgmmaGemmKernel, the wait on full_bars[0]
			}
			ptx::MbarWait(ptx::SharedAddress(&empty_bars[slot]), phase);
			const u32 full_bar = ptx::SharedAddress(&full_bars[slot]), slot_address = base + slot * KernelConfig::SLOT_BYTES;
			ptx::MbarArriveExpectTx(full_bar, PAGE_BYTES + KernelConfig::X_BYTES);
			IssuePage<KernelConfig>(params, slot_address, full_bar, stage_begin + i, tile, weight_policy);
			IssueX(x_map, slot_address, full_bar, stage_begin + i, x_policy);
			if (++slot == KernelConfig::SLOTS)
			{
				slot = 0;
				phase ^= 1;
			}
		}
	}

	// Copies the x columns of this stage's escapes out of the slot into Xg (consumer warpgroup, between its wgmma
	// issue and its wait: off the per-stage chain). The CTA's gather list is sorted by local stage; each warpgroup
	// walks it with its own cursor and skips the other warpgroup's stages.
	template<class KernelConfig>
	__device__ __forceinline__ void GatherEscapes(const u8* shared, u32 x_offset, i32 stage, i32 thread, i32& cursor, u32& word)
	{
		const u32* table = reinterpret_cast<const u32*>(shared + KernelConfig::TABLE_OFFSET);
		__nv_bfloat16* x_gather = reinterpret_cast<__nv_bfloat16*>(const_cast<u8*>(shared) + KernelConfig::X_GATHER_OFFSET);
#pragma unroll 1
		while ((word >> 8) == static_cast<u32>(stage))
		{
			// the list is padded with sentinels: the next word is always readable, and fetched before the copy
			const u32 next_word = table[TABLE_GATHER + cursor + 1];
			const i32 k = static_cast<i32>(word & 127u);
			const i32 column = k & 63;
#pragma unroll
			for (i32 token = thread; token < KernelConfig::TOKENS; token += 128)
			{
				const i32 offset = (k >> 6) * (KernelConfig::TOKENS * 128) + token * 128 + (((column >> 3) ^ (token & 7)) << 4) + (column & 7) * 2;
				x_gather[cursor * KernelConfig::TOKENS + token] = *reinterpret_cast<const __nv_bfloat16*>(shared + x_offset + offset);
			}
			++cursor;
			word = next_word;
		}
	}

	// Adds the escape corrections x[:, k] * (w_true - w_dec) to this warp's rows of its token half (v = the kept
	// half after the exchange: v[4 token_block + 2 h + p] = (row 16 w + 8 h + g, token token_base + 8 token_block + 2 t + p)).
	template<class KernelConfig>
	__device__ __forceinline__ void CorrectEscapes(
		f32 (&half_sums)[KernelConfig::ACCUMULATORS / 2], const u8* shared, i32 lane, i32 warp_in_group, i32 token_base)
	{
		constexpr i32 HALF_BLOCKS = KernelConfig::TOKENS / 16;
		const u32* table = reinterpret_cast<const u32*>(shared + KernelConfig::TABLE_OFFSET);
		const __nv_bfloat16* x_gather = reinterpret_cast<const __nv_bfloat16*>(shared + KernelConfig::X_GATHER_OFFSET) + token_base + 2 * (lane & 3);
		const i32 rounds = static_cast<i32>(table[TABLE_ROUNDS + warp_in_group]);
		const i32 row0 = 16 * warp_in_group + (lane >> 2);
		// rolled: prefetching all rounds' table words in a fully unrolled form is slower (larger tail code)
#pragma unroll 1
		for (i32 correction_round = 0; correction_round < rounds; ++correction_round)
		{
#pragma unroll
			for (i32 row_half = 0; row_half < 2; ++row_half)
			{
				const i32 entry = (row0 + 8 * row_half) * ROUNDS_MAX + correction_round;
				const u32 column = table[TABLE_FIX + entry];
				if (column != 0xFFFFFFFFu)
				{
					const f32 minus_decoded = __uint_as_float(table[TABLE_MINUS_DECODED + entry]);
					const f32 true_weight = __uint_as_float(table[TABLE_TRUE + entry]);
					const __nv_bfloat16* x_column = x_gather + column * KernelConfig::TOKENS;
#pragma unroll
					for (i32 token_block = 0; token_block < HALF_BLOCKS; ++token_block)
					{
						const float2 values = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(x_column + 8 * token_block));
						// first remove x * w_dec, then add x * true_weight: see escapes in the header
						half_sums[4 * token_block + 2 * row_half] = fmaf(true_weight, values.x, fmaf(minus_decoded, values.x, half_sums[4 * token_block + 2 * row_half]));
						half_sums[4 * token_block + 2 * row_half + 1] = fmaf(true_weight, values.y, fmaf(minus_decoded, values.y, half_sums[4 * token_block + 2 * row_half + 1]));
					}
				}
			}
		}
	}

	// This warp's half tile, rounded to BF16, into the staging tile [TOKENS][64 rows] at `staging` (128 B per token, 16 B chunk
	// c of token t at chunk c ^ (t & 7)); v[4 token_block + 2 h + p] is (row 16 warp + 8 h + g, token token0 + 8 token_block + 2 t + p).
	template<i32 HALF_BLOCKS>
	__device__ __forceinline__ void StageHalfTile(const f32* half_sums, u32 staging, i32 chunk, i32 token0)
	{
#pragma unroll
		for (i32 token_block = 0; token_block < HALF_BLOCKS; ++token_block)
		{
			const i32 token = token0 + 8 * token_block;
			ptx::StMatrixX2Trans(staging + token * 128 + ((chunk ^ (token & 7)) << 4), ptx::PackBf16(half_sums[4 * token_block], half_sums[4 * token_block + 1]),
				ptx::PackBf16(half_sums[4 * token_block + 2], half_sums[4 * token_block + 3]));
		}
	}

	// A partial's four floats as the epilogue passes them on
	template<class KernelConfig>
	using PartialSlot =
		float4
		;

	template<class KernelConfig>
	__device__ __forceinline__ PartialSlot<KernelConfig> PackPartial(f32 value0, f32 value1, f32 value2, f32 value3)
	{
		{
			return make_float4(value0, value1, value2, value3);
		}
	}

	__device__ __forceinline__ float4 UnpackPartial(const float4& slot)
	{
		return slot;
	}

	// Epilogue, one code path for both warpgroups (it runs once per CTA from a cold instruction cache: every KB of
	// one-shot SASS costs time, so nothing here is instantiated per warpgroup). Accumulator fragment: acc[4 j + 2 h
	// + p] = (row 16 w + 8 h + g, token 8 j + 2 t + p), g = lane / 4, t = lane % 4. Warpgroup `warpgroup` finishes token
	// half `warpgroup`: it gives the other half to its partner through the idle ring (fragment-order float4), adds the
	// partner's share of its own half (selected into v without runtime array indexing), adds the escape corrections,
	// then stores (SPLIT 1) or reduces across the cluster (SPLIT 2).
	template<class KernelConfig>
	__device__ __forceinline__ void RunEpilogue(f32 (&acc)[KernelConfig::ACCUMULATORS], u8* shared, u32 base, u32 receive_bar, i32 rank, i32 warpgroup, i32 lane,
		i32 warp_in_group, i32 thread, i32 tile, const KernelParams<KernelConfig>& params,
		typename KernelConfig::Epi::PreloadState& preload_state,
		okc::TraceRef<TRACE_LANES> trace)
	{
		constexpr i32 HALF_ACCUMULATORS = KernelConfig::ACCUMULATORS / 2;
		constexpr i32 HALF_BLOCKS = KernelConfig::TOKENS / 16;
		const bool upper = warpgroup != 0;
		const i32 token_base = warpgroup * (KernelConfig::TOKENS / 2);
		using Slot = PartialSlot<KernelConfig>;
		Slot* exchange = reinterpret_cast<Slot*>(shared);
		ptx::NamedBarrierSync(1, CONSUMER_THREADS);
#pragma unroll
		for (i32 block = 0; block < HALF_ACCUMULATORS / 4; ++block)
		{
			const i32 j = 4 * block;
			// no runtime index into acc: it would go to the stack
			exchange[((warpgroup ^ 1) * (HALF_ACCUMULATORS / 4) + block) * 128 + thread] = upper
				? PackPartial<KernelConfig>(acc[j], acc[j + 1], acc[j + 2], acc[j + 3])
				: PackPartial<KernelConfig>(acc[HALF_ACCUMULATORS + j], acc[HALF_ACCUMULATORS + j + 1], acc[HALF_ACCUMULATORS + j + 2], acc[HALF_ACCUMULATORS + j + 3]);
		}
		// also orders both warpgroups' escape gathers before Xg is read
		ptx::NamedBarrierSync(1, CONSUMER_THREADS);
		f32 half_sums[HALF_ACCUMULATORS];
#pragma unroll
		for (i32 block = 0; block < HALF_ACCUMULATORS / 4; ++block)
		{
			const i32 j = 4 * block;
			const float4 other = UnpackPartial(exchange[(warpgroup * (HALF_ACCUMULATORS / 4) + block) * 128 + thread]);
			half_sums[j] = (upper ? acc[HALF_ACCUMULATORS + j] : acc[j]) + other.x;
			half_sums[j + 1] = (upper ? acc[HALF_ACCUMULATORS + j + 1] : acc[j + 1]) + other.y;
			half_sums[j + 2] = (upper ? acc[HALF_ACCUMULATORS + j + 2] : acc[j + 2]) + other.z;
			half_sums[j + 3] = (upper ? acc[HALF_ACCUMULATORS + j + 3] : acc[j + 3]) + other.w;
		}
		CorrectEscapes<KernelConfig>(half_sums, shared, lane, warp_in_group, token_base);
		{
			const u32 staging = base + KernelConfig::EXCHANGE_BYTES;
			StageHalfTile<HALF_BLOCKS>(half_sums, staging, 2 * warp_in_group + ((lane >> 3) & 1), token_base + (lane & 7));
			ptx::NamedBarrierSync(1, CONSUMER_THREADS);
			const uint4* staged = reinterpret_cast<const uint4*>(shared + KernelConfig::EXCHANGE_BYTES);
			if constexpr (KernelConfig::FUSED)
			{
				params.epilogue.Run(staged, tile * ROWS, warpgroup * 128 + thread, preload_state);
			}
			else
			{
#pragma unroll
				for (i32 index = warpgroup * 128 + thread; index < KernelConfig::TOKENS * 8; index += CONSUMER_THREADS)
				{
					const i32 token = index >> 3;
					const i32 row_chunk = index & 7;
					*reinterpret_cast<uint4*>(params.out + static_cast<u64>(token) * KernelConfig::OUTPUT_ROWS + tile * ROWS + row_chunk * 8) =
						staged[token * 8 + (row_chunk ^ (token & 7))];
				}
			}
		}
	}

	template<class KernelConfig>
	__global__ void __launch_bounds__(THREADS, 1) Packed12WgmmaGemmKernel(
		const __grid_constant__ CUtensorMap x_map, const KernelParams<KernelConfig> params)
	{
		extern __shared__ __align__(1024) u8 shared_raw[];
		__shared__ __align__(8) u64 full_bars[KernelConfig::SLOTS];
		__shared__ __align__(8) u64 empty_bars[KernelConfig::SLOTS];
		__shared__ __align__(8) u64 receive_bar;
		__shared__ __align__(8) u64 first_bar;
		const u32 raw_address = ptx::SharedAddress(shared_raw);
		const u32 base = (raw_address + 1023u) & ~1023u;
		u8* shared = shared_raw + (base - raw_address);
		const i32 warp = static_cast<i32>(threadIdx.x) >> 5;
		const i32 lane = static_cast<i32>(threadIdx.x) & 31;
		const i32 rank = KernelConfig::SPLIT > 1 ? static_cast<i32>(blockIdx.x) % KernelConfig::SPLIT : 0;
		const i32 tile = static_cast<i32>(blockIdx.x) / KernelConfig::SPLIT;
		const i32 stage_begin = rank * KernelConfig::STAGES / KernelConfig::SPLIT;
		const i32 count = (rank + 1) * KernelConfig::STAGES / KernelConfig::SPLIT - stage_begin;

		if (warp == PRODUCER_WARP)
		{
			if (lane == 0)
			{
				for (i32 slot = 0; slot < KernelConfig::SLOTS; ++slot)
				{
					ptx::MbarInit(ptx::SharedAddress(&full_bars[slot]), 1);
					ptx::MbarInit(ptx::SharedAddress(&empty_bars[slot]), 4);
				}
				ptx::MbarInit(ptx::SharedAddress(&first_bar), 4);
				ptx::FenceMbarrierInit();

				const u64 weight_policy = ptx::EvictFirstPolicy();
				const u64 x_policy = ptx::EvictLastPolicy();
#pragma unroll 1
				for (i32 i = 0; i < KernelConfig::SLOTS && i < count; ++i)
				{
					const u32 full_bar = ptx::SharedAddress(&full_bars[i]), slot_address = base + i * KernelConfig::SLOT_BYTES;
					// under PDL the x boxes, and the pages past PRE_WAIT_PAGES, go out after griddepcontrol.wait
					if (!KernelConfig::PDL || i < KernelConfig::PRE_WAIT_PAGES)
					{
						// the barrier expects the x box too; stage 0 carries the escape table
						ptx::MbarArriveExpectTx(full_bar, PAGE_BYTES + (i == 0 ? TABLE_BYTES : 0) + KernelConfig::X_BYTES);
						IssuePage<KernelConfig>(params, slot_address, full_bar, stage_begin + i, tile, weight_policy);
					}
					if (i == 0)
					{
						ptx::BulkLoadHint(base + KernelConfig::TABLE_OFFSET, params.tables + static_cast<u64>(blockIdx.x) * TABLE_WORDS,
							TABLE_BYTES, full_bar, weight_policy);
					}
					if (!KernelConfig::PDL)
					{
						IssueX(&x_map, slot_address, full_bar, stage_begin + i, x_policy);
					}
				}
			}
		}
		__syncthreads();
		[[maybe_unused]]
		typename KernelConfig::Epi::PreloadState preload_state;
		if constexpr (KernelConfig::FUSED)
		{
			if (warp < PRODUCER_WARP)
			{
				params.epilogue.Preload(preload_state, tile * ROWS, static_cast<i32>(threadIdx.x));
			}
		}
		if constexpr (KernelConfig::PDL)
		{
			ptx::PdlWait(); // every thread: x and out are ours from here
			if (warp == PRODUCER_WARP && lane == 0)
			{
				const u64 x_policy = ptx::EvictLastPolicy();
#pragma unroll 1
				for (i32 i = 0; i < KernelConfig::SLOTS && i < count; ++i)
				{
					const u32 full_bar = ptx::SharedAddress(&full_bars[i]), slot_address = base + i * KernelConfig::SLOT_BYTES;
					if (i >= KernelConfig::PRE_WAIT_PAGES)
					{
						ptx::MbarArriveExpectTx(full_bar, PAGE_BYTES + KernelConfig::X_BYTES); // PRE_WAIT_PAGES >= 1: not stage 0
					}
					IssueX(&x_map, slot_address, full_bar, stage_begin + i, x_policy);
					if (i >= KernelConfig::PRE_WAIT_PAGES)
					{
						IssuePage<KernelConfig>(params, slot_address, full_bar, stage_begin + i, tile, ptx::EvictFirstPolicy());
					}
				}
			}
		}
		if (warp == PRODUCER_WARP)
		{
			if (lane == 0)
			{
				Produce<KernelConfig>(params, &x_map, base, full_bars, empty_bars, &first_bar, stage_begin, count, tile, OKC_TRACE_REF());
			}
			return;
		}

		const i32 warpgroup = warp >> 2;
		const i32 warp_in_group = warp & 3;
		const i32 thread = static_cast<i32>(threadIdx.x) & 127;
		const u32 exponent_base_bytes = params.exponent_base_bytes;
		f32 acc[KernelConfig::ACCUMULATORS];
#pragma unroll
		for (i32 j = 0; j < KernelConfig::ACCUMULATORS; ++j)
		{
			acc[j] = 0.0f;
		}
		// stage 0 carries the escape table; warpgroup 1 starts at stage 1, so it polls a slot it does not own: the producer
		// must not refill slot 0 before first_bar says all of it passed, or this one-shot parity 0 wait can miss phase 1
		ptx::MbarWait(ptx::SharedAddress(&full_bars[0]), 0);
		if (warpgroup != 0)
		{
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(ptx::SharedAddress(&first_bar));
			}
		}
		// each warpgroup walks only its own (stage-parity) part of the gather list
		const u32* table = reinterpret_cast<const u32*>(shared + KernelConfig::TABLE_OFFSET);
		i32 cursor = warpgroup == 0 ? 0 : static_cast<i32>(table[TABLE_WARPGROUP1]);
		u32 word = table[TABLE_GATHER + cursor];
		i32 slot = warpgroup;
		i32 phase = 0;
#pragma unroll 1
		for (i32 i = warpgroup; i < count; i += 2)
		{
			ptx::MbarWait(ptx::SharedAddress(&full_bars[slot]), phase);
			{
				const uint4* page = reinterpret_cast<const uint4*>(shared + slot * KernelConfig::SLOT_BYTES) + thread;
				u32 weight_fragments[32];
#pragma unroll
				for (i32 half = 0; half < 2; ++half)
				{
					const uint4 low_bytes0 = page[(3 * half) * 128];
					const uint4 low_bytes1 = page[(3 * half + 1) * 128];
					const uint4 codes = page[(3 * half + 2) * 128];
					// 8 weights of one k16 step -> the A fragment registers a0..a3 of one m64k16 step
					packed12_mma::Decode8(low_bytes0.x, low_bytes0.y, codes.x, exponent_base_bytes, weight_fragments + 16 * half + 0);
					packed12_mma::Decode8(low_bytes0.z, low_bytes0.w, codes.y, exponent_base_bytes, weight_fragments + 16 * half + 4);
					packed12_mma::Decode8(low_bytes1.x, low_bytes1.y, codes.z, exponent_base_bytes, weight_fragments + 16 * half + 8);
					packed12_mma::Decode8(low_bytes1.z, low_bytes1.w, codes.w, exponent_base_bytes, weight_fragments + 16 * half + 12);
				}
				const u32 x_address = base + slot * KernelConfig::SLOT_BYTES + PAGE_BYTES;
				ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);
				ptx::WgmmaFence();
#pragma unroll
				for (i32 k_step = 0; k_step < 8; ++k_step)
				{
					ptx::WgmmaBf16Rs<KernelConfig::TOKENS>(acc, weight_fragments + 4 * k_step,
						ptx::SmemDescriptor<ptx::Swizzle::B128>(
							x_address + (k_step >> 2) * (KernelConfig::TOKENS * 128) + (k_step & 3) * 32, 0, 1024));
				}
				ptx::WgmmaCommit();
				GatherEscapes<KernelConfig>(shared, slot * KernelConfig::SLOT_BYTES + PAGE_BYTES, i, thread, cursor, word);
				ptx::WgmmaWait<0>();
				ptx::PinF32<KernelConfig::ACCUMULATORS>(acc);
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(ptx::SharedAddress(&empty_bars[slot]));
			}
			slot += 2;
			if (slot >= KernelConfig::SLOTS)
			{
				slot -= KernelConfig::SLOTS;
				phase ^= 1;
			}
		}

		if constexpr (KernelConfig::PDL)
		{
			ptx::PdlLaunchDependents(); // the next kernel may start its prologue
		}
		RunEpilogue<KernelConfig>(acc, shared, base, ptx::SharedAddress(&receive_bar), rank, warpgroup, lane, warp_in_group, thread, tile, params,
			preload_state,
			OKC_TRACE_REF());
	}

	// Enqueues one call. params.x must be set; the tensor map is encoded here (host, every call): x [x_rows][K] as 64-k
	// slices, one box = 2 slices = one 128-k stage. x_rows < TOKENS: the box rows past x are TMA zero fill, and out still
	// takes the whole [TOKENS][N] tile.
	template<class KernelConfig>
	static cudaError_t Launch(const KernelParams<KernelConfig>& params, cudaStream_t stream, i32 x_rows = KernelConfig::TOKENS)
	{
		const CUtensorMap x_map = EncodeBf16Sw128Units(params.x, static_cast<u64>(x_rows), KernelConfig::K, KernelConfig::TOKENS, 2);
		return okc::Launch<Packed12WgmmaGemmKernel<KernelConfig>>(
			okc::LaunchSpec{ dim3(KernelConfig::CTAS), dim3(THREADS), KernelConfig::SMEM_BYTES, stream, KernelConfig::PDL, dim3(KernelConfig::SPLIT) }, x_map, params);
	}

	// The instances: m 128 unpooler (64-row tiles, 128 CTAs, no split)
	struct UnpoolerTokens128Instance : ConfigDefaults
	{
		static constexpr i32 TOKENS = 128;
		static constexpr i32 OUTPUT_ROWS = 8192;
		static constexpr i32 K = 4096;
		static constexpr i32 SPLIT = 1;
	};

	// a programmatic dependent launch: starts behind the previous kernel and releases the next
	struct UnpoolerTokens128PdlInstance : UnpoolerTokens128Instance
	{
		static constexpr bool PDL = true;
		static constexpr i32 PRE_WAIT_PAGES = 1;
	};

	using UnpoolerTokens128Pdl = Config<UnpoolerTokens128PdlInstance>;

	// Raw-pointer entry for the extension boundary: out [TOKENS][N] BF16 = x [x_rows][K] BF16 . W^T with W as the packer's
	// stage pages + escape tables (_packed12_wgmma_pack). Returns the cudaError_t of the launch.
	template<class KernelConfig>
	static i64 Run(i64 weights, i64 tables, i64 x, i64 out, i64 exponent_base_bytes, i64 stream, i32 x_rows = KernelConfig::TOKENS)
	{
		Params params;
		params.weights = reinterpret_cast<const u8*>(weights);
		params.tables = reinterpret_cast<const u32*>(tables);
		params.x = reinterpret_cast<const __nv_bfloat16*>(x);
		params.out = reinterpret_cast<__nv_bfloat16*>(out);
		params.exponent_base_bytes = static_cast<u32>(exponent_base_bytes);
		return static_cast<i64>(Launch<KernelConfig>(params, reinterpret_cast<cudaStream_t>(stream), x_rows));
	}
}

#include <cuda_fp16.h>
// core/spin.cuh
// Bounded spin-waits (a trap rather than a hung stream), sm_90a.
//
// SpinFail is an out-of-line trap, so a polling loop's code stays a compare and a branch. ptxas lays out the __noinline__
// functions of a module by mangled name, so a kernel's generated code can depend on what else is in its module.

namespace okc::ptx
{
	__device__ __noinline__ void SpinFail()
	{
		__trap();
	}

	// Counted bound: past 2^24 polls trap, far past any normal wait. No timer read per poll: a %globaltimer read is
	// about 8 cycles, on a barrier that every CTA polls.
	__device__ __forceinline__ void SpinCheck(u32& polls)
	{
		if (++polls > (1u << 24))
		{
			SpinFail();
		}
	}
}

// boundary_epilogue.cuh
// Residual boundary fused into a GEMM epilogue (the decode layer's wide path, T
// = 128 / 256). The GEMM CTA owns COLUMNS output columns [col0, +COLUMNS) x
// TOKENS tokens [token0, +TOKENS); its THREADS consumer threads read the CTA's
// output tile through a source functor that returns 8 consecutive columns of
// one token (packed12 wgmma GEMM: BF16, token-pair GEMM: FP32, not rounded
// first). Per column vectors:
//   BOUNDARY 1 (attention boundary):  x = v;        s_out = alpha s_in + beta rx x;  h_out = bf16(rs s_out w_out)
//   BOUNDARY 2 (FFN boundary):        x = v * w_post_ffn;  the same with s_in = s1, s_out = s2, h_out = hidden
// rx = rsqrt(mean(x^2) + 1e-8), rs = rsqrt(mean(s_out^2) + 1e-5) over the full
// 8192-wide row, from four per-token moments (A = sum x^2, B = sum (alpha s)^2,
// C = sum alpha beta s x, D = sum (beta x)^2: sum s_out^2 = B + 2 rx C + rx^2
// D, the algebra of BoundaryTokenKernel). BOUNDARY 1 stores s1 as packed FP16,
// BOUNDARY 2 reads it back; layer_boundaries.cu's header says what that costs.
//
// Cross-CTA reduction: each CTA adds its per-token
// FP32 partials into totals, one red.add.v4.f32 per token, each token's total
// on its own 128 B line (the sum's order varies per run: a relative ~1e-7 in
// the norms). One grid barrier (monotonic counter), then every CTA finalizes
// its columns. Totals are double-buffered by launch generation (counter / grid
// read by each CTA before it arrives: the same for every CTA of a launch, since
// the counter only reaches the next multiple of the grid after every CTA has
// arrived); a launch zeroes the other buffer for the next one. Needs every CTA
// of the grid co-resident (one per SM, grid <= 132) and no PDL dependent able
// to hold an SM before every CTA is resident (a dependent launches only after
// all CTAs triggered or exited).
//
// PreloadBoundaryInputs (the thread's s_in
// values and column vectors into registers) runs through the GEMM's preload
// hook: packed12 wgmma GEMM at kernel start, token-pair GEMM 2 k blocks before
// the end of its main loop (the latency hides under the main loop).

namespace okc::boundary_epilogue
{
	struct BoundaryEpilogueArgs
	{
		const f32* s_in = nullptr;  // [T][8192] fp32 (BOUNDARY 2: s1, packed fp16)
		const f32* alpha = nullptr; // [8192]
		const f32* beta = nullptr;  // [8192]
		const f32* w_post_ffn = nullptr;   // BOUNDARY 2: 1 + post_ffn_norm
		const f32* w_out = nullptr;  // BOUNDARY 1: 1 + pre_ffn_norm, BOUNDARY 2: 1 + next_pre_attn_norm
		f32* s_out = nullptr;       // BOUNDARY 1: s1, packed fp16
		__nv_bfloat16* h_out = nullptr;
		void* totals = nullptr;    // [2][T][128 B] moment totals (zero at prepare), owned by this kernel and T
		i32* counter = nullptr; // monotonic grid-barrier counter, owned by this kernel and T
		i32 tokens = 0;         // T
	};

	constexpr i32 HIDDEN_DIM = 8192;
	constexpr i32 TOTAL_BYTES = 128; // float4 per token total, one line each

	__device__ __forceinline__ void LoadColumns8(const f32* source, f32* values)
	{
		const uint4 low = ptx::LoadNcUnfenced(reinterpret_cast<const uint4*>(source));
		const uint4 high = ptx::LoadNcUnfenced(reinterpret_cast<const uint4*>(source) + 1);
		values[0] = __uint_as_float(low.x);
		values[1] = __uint_as_float(low.y);
		values[2] = __uint_as_float(low.z);
		values[3] = __uint_as_float(low.w);
		values[4] = __uint_as_float(high.x);
		values[5] = __uint_as_float(high.y);
		values[6] = __uint_as_float(high.z);
		values[7] = __uint_as_float(high.w);
	}

	// s1 between the two boundaries: [T][8192] fp16, packed
	__device__ __forceinline__ void LoadColumns8F16(const f32* s1, u64 element, f32* values)
	{
		const uint4 packed = ptx::LoadNcUnfenced(reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(s1) + element));
		const u32 words[4] = { packed.x, packed.y, packed.z, packed.w };
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float2 pair = __half22float2(*reinterpret_cast<const __half2*>(&words[i]));
			values[2 * i] = pair.x;
			values[2 * i + 1] = pair.y;
		}
	}

	// thread tid's items: tokens token0 + tid / CHUNKS + TOKEN_STEP j, columns col0 + 8 (tid % CHUNKS) .. +8
	template<i32 TOKENS, i32 COLUMNS, i32 THREADS>
	struct BoundaryEpiloguePreload
	{
		static constexpr i32 CHUNKS = COLUMNS / 8;              // 8-column chunks per token row
		static constexpr i32 ITEMS = TOKENS * CHUNKS / THREADS; // items per thread
		static constexpr i32 TOKEN_STEP = THREADS / CHUNKS;       // token stride between a thread's items
		static_assert(THREADS % CHUNKS == 0 && (TOKENS * CHUNKS) % THREADS == 0 && CHUNKS <= 32 && 32 % CHUNKS == 0, "item mapping");
		f32 stream8[ITEMS][8];
		f32 alpha8[8], beta8[8], w_post8[8], w_out8[8]; // w_post8: BOUNDARY 2 only
		i32 generation;
	};

	template<i32 TOKENS, i32 COLUMNS, i32 THREADS, i32 BOUNDARY>
	__device__ __forceinline__ void PreloadBoundaryInputs(BoundaryEpiloguePreload<TOKENS, COLUMNS, THREADS>& pre, const BoundaryEpilogueArgs& args, i32 col0, i32 token0, i32 tid)
	{
		using Pre = BoundaryEpiloguePreload<TOKENS, COLUMNS, THREADS>;
		const i32 col = col0 + (tid % Pre::CHUNKS) * 8, thread_token = tid / Pre::CHUNKS;
		LoadColumns8(args.alpha + col, pre.alpha8);
		LoadColumns8(args.beta + col, pre.beta8);
		if constexpr (BOUNDARY == 2)
		{
			LoadColumns8(args.w_post_ffn + col, pre.w_post8);
		}

		LoadColumns8(args.w_out + col, pre.w_out8);
#pragma unroll
		for (i32 j = 0; j < Pre::ITEMS; ++j)
		{
			if constexpr (BOUNDARY == 2)
			{
				LoadColumns8F16(args.s_in, static_cast<u64>(token0 + thread_token + Pre::TOKEN_STEP * j) * HIDDEN_DIM + col, pre.stream8[j]);
			}
			else
			{
				LoadColumns8(args.s_in + static_cast<u64>(token0 + thread_token + Pre::TOKEN_STEP * j) * HIDDEN_DIM + col, pre.stream8[j]);
			}
		}
		pre.generation = ptx::LoadRelaxed(reinterpret_cast<const i32*>(args.counter)) / static_cast<i32>(gridDim.x);
	}

	// source(t_local, chunk, v[8]): the GEMM output of token token0 + t_local, columns col0 + 8 chunk .. +8
	template<i32 TOKENS, i32 COLUMNS, i32 THREADS, i32 BOUNDARY, class Source>
	__device__ __forceinline__ void RunBoundaryEpilogue(
		const Source& source, const BoundaryEpiloguePreload<TOKENS, COLUMNS, THREADS>& pre, i32 col0, i32 token0, i32 tid, const BoundaryEpilogueArgs& args)
	{
		using Pre = BoundaryEpiloguePreload<TOKENS, COLUMNS, THREADS>;
		constexpr i32 ITEMS = Pre::ITEMS, TOKEN_STEP = Pre::TOKEN_STEP, CHUNKS = Pre::CHUNKS;
		const i32 chunk = tid % CHUNKS, thread_token = tid / CHUNKS;
		const i32 col = col0 + chunk * 8;
		const auto total = [&](i32 generation, i32 token)
		{
			return reinterpret_cast<float4*>(
				static_cast<char*>(args.totals) + (generation & 1) * args.tokens * TOTAL_BYTES + token * TOTAL_BYTES);
		};
		// the next launch's buffer: zero this CTA's share now
		for (i32 i = static_cast<i32>(blockIdx.x) * THREADS + tid; i < args.tokens; i += static_cast<i32>(gridDim.x) * THREADS)
		{
			*total(pre.generation + 1, i) = make_float4(0.f, 0.f, 0.f, 0.f);
		}

		// alpha s and beta x stay in registers for the finalize (the epilogue is FP-issue bound: ~0.28 us per item)
		f32 alpha_stream[ITEMS][8], beta_out[ITEMS][8];
#pragma unroll
		for (i32 j = 0; j < ITEMS; ++j)
		{
			const i32 local_token = thread_token + TOKEN_STEP * j;
			f32 out8[8];
			source(local_token, chunk, out8);
			f32 A = 0.f, B = 0.f, C = 0.f, D = 0.f;
#pragma unroll
			for (i32 i = 0; i < 8; ++i)
			{
				if constexpr (BOUNDARY == 2)
				{
					out8[i] *= pre.w_post8[i];
				}
				alpha_stream[j][i] = pre.alpha8[i] * pre.stream8[j][i];
				beta_out[j][i] = pre.beta8[i] * out8[i];
				A += out8[i] * out8[i];
				B += alpha_stream[j][i] * alpha_stream[j][i];
				C += alpha_stream[j][i] * beta_out[j][i];
				D += beta_out[j][i] * beta_out[j][i];
			}
			// reduce-scatter over the token's CHUNKS lanes: after the xor-1 and xor-2 rounds lane bits (0, 1) select the
			// moment 2 b0 + b1 (A, B, C, D), the remaining rounds sum it over the rest of the lanes
			const bool bit0 = (chunk & 1) != 0, bit1 = (chunk & 2) != 0;
			const f32 pair0 = (bit0 ? C : A) + __shfl_xor_sync(0xffffffffu, bit0 ? A : C, 1);
			const f32 pair1 = (bit0 ? D : B) + __shfl_xor_sync(0xffffffffu, bit0 ? B : D, 1);
			f32 moment = (bit1 ? pair1 : pair0) + __shfl_xor_sync(0xffffffffu, bit1 ? pair0 : pair1, 2);
#pragma unroll
			for (i32 offset = 4; offset < CHUNKS; offset <<= 1)
			{
				moment += __shfl_xor_sync(0xffffffffu, moment, offset);
			}
			// lanes c = 0, 2, 1, 3 hold A, B, C, D
			const f32 from1 = __shfl_down_sync(0xffffffffu, moment, 1);
			const f32 from2 = __shfl_down_sync(0xffffffffu, moment, 2);
			const f32 from3 = __shfl_down_sync(0xffffffffu, moment, 3);
			if (chunk == 0)
			{
				ptx::RedAdd(reinterpret_cast<f32*>(total(pre.generation, token0 + local_token)), moment, from2, from1, from3);
			}
		}
		ptx::NamedBarrierSync(1, THREADS);
		if (tid == 0)
		{
			ptx::FenceAcqRelGpu();
			const i32 grid = static_cast<i32>(gridDim.x);
			const i32 old = atomicAdd(args.counter, 1);
			const i32 target = (old / grid + 1) * grid;
			u32 polls = 0;
			while (ptx::LoadAcquire(args.counter) - target < 0)
			{
				__nanosleep(32);
				ptx::SpinCheck(polls); // a lost CTA traps instead of hanging the stream
			}
		}
		ptx::NamedBarrierSync(1, THREADS);
#pragma unroll
		for (i32 j = 0; j < ITEMS; ++j)
		{
			const i32 token = token0 + thread_token + TOKEN_STEP * j;
			const float4 totals = __ldcg(total(pre.generation, token));
			const f32 A = totals.x, B = totals.y, C = totals.z, D = totals.w;
			const f32 rx = rsqrtf(A * (1.f / HIDDEN_DIM) + 1e-8f);
			const f32 rs = rsqrtf(fmaxf(B + 2.f * rx * C + rx * rx * D, 0.f) * (1.f / HIDDEN_DIM) + 1e-5f);
			f32 s_new[8];
			u32 h_words[4];
#pragma unroll
			for (i32 i = 0; i < 8; ++i)
			{
				s_new[i] = alpha_stream[j][i] + rx * beta_out[j][i];
			}
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				h_words[i] = ptx::PackBf16(rs * s_new[2 * i] * pre.w_out8[2 * i], rs * s_new[2 * i + 1] * pre.w_out8[2 * i + 1]);
			}
			if constexpr (BOUNDARY == 1)
			{
				*reinterpret_cast<uint4*>(reinterpret_cast<__half*>(args.s_out) + static_cast<u64>(token) * HIDDEN_DIM + col) =
					make_uint4(ptx::PackF16(s_new[0], s_new[1]), ptx::PackF16(s_new[2], s_new[3]), ptx::PackF16(s_new[4], s_new[5]), ptx::PackF16(s_new[6], s_new[7]));
			}
			else
			{
				float4* stream_dest = reinterpret_cast<float4*>(args.s_out + static_cast<u64>(token) * HIDDEN_DIM + col);
				stream_dest[0] = make_float4(s_new[0], s_new[1], s_new[2], s_new[3]);
				stream_dest[1] = make_float4(s_new[4], s_new[5], s_new[6], s_new[7]);
			}
			*reinterpret_cast<uint4*>(args.h_out + static_cast<u64>(token) * HIDDEN_DIM + col) = make_uint4(h_words[0], h_words[1], h_words[2], h_words[3]);
		}
	}

	// packed12 wgmma GEMM's staged BF16 tile [128 tokens][64 columns], 16 B chunk c of token t at chunk c ^ (t & 7)
	struct StagedBf16Source
	{
		const uint4* staged;

		__device__ __forceinline__ void operator()(i32 token, i32 chunk, f32* values) const
		{
			const uint4 packed = staged[token * 8 + (chunk ^ (token & 7))];
			const u32 words[4] = { packed.x, packed.y, packed.z, packed.w };
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				const float2 pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&words[i]));
				values[2 * i] = pair.x;
				values[2 * i + 1] = pair.y;
			}
		}
	};

	// token-pair GEMM's staged FP32 tile [token - token0][STRIDE] (rows = output columns), kept in FP32
	template<i32 STRIDE>
	struct StagedF32Source
	{
		const f32* tile;

		__device__ __forceinline__ void operator()(i32 token, i32 chunk, f32* values) const
		{
			const float4 low = *reinterpret_cast<const float4*>(tile + token * STRIDE + 8 * chunk);
			const float4 high = *reinterpret_cast<const float4*>(tile + token * STRIDE + 8 * chunk + 4);
			values[0] = low.x;
			values[1] = low.y;
			values[2] = low.z;
			values[3] = low.w;
			values[4] = high.x;
			values[5] = high.y;
			values[6] = high.z;
			values[7] = high.w;
		}
	};

	// the packed12 wgmma GEMM's fused epilogue: 64 columns x 128 tokens per
	// CTA, the staged BF16 tile
	template<i32 BOUNDARY>
	struct Packed12BoundaryEpilogue
	{
		using PreloadState = BoundaryEpiloguePreload<128, 64, 256>;
		BoundaryEpilogueArgs args;

		__device__ __forceinline__ void Preload(PreloadState& pre, i32 row0, i32 thread) const
		{
			PreloadBoundaryInputs<128, 64, 256, BOUNDARY>(pre, args, row0, 0, thread);
		}

		__device__ __forceinline__ void Run(const uint4* staged, i32 row0, i32 thread, const PreloadState& pre) const
		{
			RunBoundaryEpilogue<128, 64, 256, BOUNDARY>(StagedBf16Source{ staged }, pre, row0, 0, thread, args);
		}
	};

	// the token-pair GEMM's epilogue: 128 columns x 128 tokens per CTA, the
	// staged FP32 tile
	template<i32 BOUNDARY, i32 STRIDE>
	struct TokenPairBoundaryEpilogue
	{
		using PreloadState = BoundaryEpiloguePreload<128, 128, 256>;
		BoundaryEpilogueArgs args;

		__device__ __forceinline__ void Preload(PreloadState& pre, i32 row0, i32 token0, i32 thread) const
		{
			PreloadBoundaryInputs<128, 128, 256, BOUNDARY>(pre, args, row0, token0, thread);
		}

		__device__ __forceinline__ void Run(const f32* tile, i32 row0, i32 token0, i32 thread, const PreloadState& pre) const
		{
			RunBoundaryEpilogue<128, 128, 256, BOUNDARY>(StagedF32Source<STRIDE>{ tile }, pre, row0, token0, thread, args);
		}
	};
}

// wide_gemm_binding.cu
// The wide path's GEMMs at T = 128 / 256, behind raw-pointer entry points: the
// packed12 unpooler, the GEMMs with a boundary in their epilogue, the fused
// pooler + router, the m 128 qkv. Built with -fvisibility=hidden: the inline
// launchers' function-local statics must not be shared with another extension
// that carries the same code (STB_GNU_UNIQUE).

// Python entry points of the wide-path kernels (raw device pointers and the caller's stream, no torch headers):
//   packed12_wgmma_run: out[128][8192] bf16 = x[128][4096] bf16 . W^T with W in lossless 12-bit pages + escape tables
//     (a programmatic dependent launch: W pages stream before griddepcontrol.wait; it triggers its dependents).
//     Returns the cudaError_t of the launch (0 = enqueued).
i32 packed12_wgmma_run(int64_t weights, int64_t tables, int64_t x, int64_t out, int64_t base4, int64_t stream)
{
	return static_cast<i32>(okc::packed12_wgmma::Run<okc::packed12_wgmma::UnpoolerTokens128Pdl>(weights, tables, x, out, base4, stream));
}

namespace
{
	// the T = 128 o projection on 12-bit pages with the attention boundary in
	// its epilogue (s1, h)
	struct OProjectionBoundaryInstance : okc::packed12_wgmma::ConfigDefaults
	{
		using Epi = okc::boundary_epilogue::Packed12BoundaryEpilogue<1>;
		static constexpr i32 TOKENS = 128;
		static constexpr i32 OUTPUT_ROWS = 8192;
		static constexpr i32 K = 1024;
		static constexpr i32 SPLIT = 1;
		static constexpr bool PDL = true;
		static constexpr i32 PRE_WAIT_PAGES = 1;
	};

	using OProjectionBoundaryConfig = okc::packed12_wgmma::Config<OProjectionBoundaryInstance>;
	// T = 256 token-pair GEMM rings: o projection 6 stages (fewer delays first data), unpooler 7 (the deepest that fits)
	using TokenPairOProjectionConfig = okc::token_pair::TokenPairConfig<6>;
	using TokenPairUnpoolerConfig = okc::token_pair::TokenPairConfig<7>;

	okc::boundary_epilogue::BoundaryEpilogueArgs MakeBoundaryEpilogueArgs(int64_t s_in, int64_t alpha, int64_t beta, int64_t w_post_ffn, int64_t w_out, int64_t s_out,
		int64_t h_out, int64_t totals, int64_t counter, i32 tokens)
	{
		okc::boundary_epilogue::BoundaryEpilogueArgs args;
		args.s_in = reinterpret_cast<const f32*>(s_in);
		args.alpha = reinterpret_cast<const f32*>(alpha);
		args.beta = reinterpret_cast<const f32*>(beta);
		args.w_post_ffn = reinterpret_cast<const f32*>(w_post_ffn);
		args.w_out = reinterpret_cast<const f32*>(w_out);
		args.s_out = reinterpret_cast<f32*>(s_out);
		args.h_out = reinterpret_cast<__nv_bfloat16*>(h_out);
		args.totals = reinterpret_cast<void*>(totals);
		args.counter = reinterpret_cast<i32*>(counter);
		args.tokens = tokens;
		return args;
	}
}

//   o_projection_boundary_run: the T = 128 o projection (x = attention rows [128][1024] bf16, W_o as packed12 wgmma GEMM pages) + attention boundary
//     (s_in = stream, w_out = 1 + pre_ffn_norm -> s1, h) in one PDL launch. Returns the cudaError_t.
i32 o_projection_boundary_run(int64_t weights, int64_t tables, int64_t x, int64_t base4, int64_t s_in, int64_t alpha, int64_t beta, int64_t w_out,
	int64_t s_out, int64_t h_out, int64_t totals, int64_t counter, int64_t stream)
{
	okc::packed12_wgmma::FusedParams<okc::boundary_epilogue::Packed12BoundaryEpilogue<1>> params;
	params.weights = reinterpret_cast<const u8*>(weights);
	params.tables = reinterpret_cast<const u32*>(tables);
	params.x = reinterpret_cast<const __nv_bfloat16*>(x);
	params.exponent_base_bytes = static_cast<u32>(base4);
	params.epilogue = okc::boundary_epilogue::Packed12BoundaryEpilogue<1>{ MakeBoundaryEpilogueArgs(s_in, alpha, beta, w_out, w_out, s_out, h_out, totals, counter, 128) };
	return static_cast<i32>(okc::packed12_wgmma::Launch<OProjectionBoundaryConfig>(params, reinterpret_cast<cudaStream_t>(stream)));
}

//   token_pair_boundary_run: T = 256 on the token-pair GEMM (W [8192][k] bf16 as given, x [256][k] bf16) with a boundary in its
//     epilogue: boundary 1 = o projection (k 1024) + attention boundary (-> s1, h), boundary 2 = unpooler (k 4096) + FFN boundary
//     (s_in = s1, w_post_ffn = 1 + post_ffn_norm, w_out = 1 + next_pre_attn_norm -> s2, hidden). PDL launch.
i32 token_pair_boundary_run(int64_t boundary, int64_t weights, int64_t x, int64_t k_columns, int64_t s_in, int64_t alpha, int64_t beta, int64_t w_post_ffn,
	int64_t w_out, int64_t s_out, int64_t h_out, int64_t totals, int64_t counter, int64_t stream)
{
	const okc::boundary_epilogue::BoundaryEpilogueArgs args = MakeBoundaryEpilogueArgs(s_in, alpha, beta, w_post_ffn, w_out, s_out, h_out, totals, counter, 256);
	const CUtensorMap w_map = okc::EncodeBf16Sw128(reinterpret_cast<const void*>(weights), 8192, static_cast<u64>(k_columns), 64);
	const CUtensorMap x_map = okc::EncodeBf16Sw128(reinterpret_cast<const void*>(x), 256, static_cast<u64>(k_columns), 128);
	const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
	using AttentionBoundary = okc::boundary_epilogue::TokenPairBoundaryEpilogue<1, okc::token_pair::STAGE_STRIDE>;
	using FfnBoundary = okc::boundary_epilogue::TokenPairBoundaryEpilogue<2, okc::token_pair::STAGE_STRIDE>;
	const cudaError_t status = boundary == 1
		? okc::token_pair::LaunchTokenPair<TokenPairOProjectionConfig, AttentionBoundary>(w_map, x_map, 8192, static_cast<i32>(k_columns), AttentionBoundary{ args }, cuda_stream, true)
		: okc::token_pair::LaunchTokenPair<TokenPairUnpoolerConfig, FfnBoundary>(w_map, x_map, 8192, static_cast<i32>(k_columns), FfnBoundary{ args }, cuda_stream, true);
	return static_cast<i32>(status);
}

//   token_slice_run: out[T][4608] fp32 = x[T][8192] bf16 . W^T (the fused pooler + router weight [4608][8192] bf16 as given) at T = 128
//     (plain launch) / 256 (PDL behind the token-pair GEMM). The consumers trigger the dependents. Returns the cudaError_t.
i32 token_slice_run(int64_t weights, int64_t x, int64_t out, int64_t tokens, int64_t stream)
{
	using PoolerRouterTokens128 = okc::token_slice::Config<72, 0, 12>;
	using PoolerRouterTokens256 = okc::token_slice::Config<72, 72, 8>;
	const auto w_ptr = reinterpret_cast<const void*>(weights);
	const auto x_ptr = reinterpret_cast<const void*>(x);
	const auto out_ptr = reinterpret_cast<f32*>(out);
	const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
	return static_cast<i32>(tokens == 128 ? okc::token_slice::Launch<PoolerRouterTokens128>(w_ptr, x_ptr, out_ptr, 128, 4608, 8192, cuda_stream, false)
										  : okc::token_slice::Launch<PoolerRouterTokens256>(w_ptr, x_ptr, out_ptr, 256, 4608, 8192, cuda_stream, true));
}

// gemm/qkv_gate_split_k_gemm.cuh
// qkv_gate projection for m <= 128: out[m, 2304] = x[m, 8192] @ W^T as a cluster split-K
// wgmma GEMM with a push reduction (one instance: ROWS 64, ROW_GROUPS 36, TOKENS 128, SPLIT 3,
// STAGES 8, WAIT_DEPTH 2). Pushed partials are BF16 where BF16_PARTIALS is set, else FP32.
// BF16_PARTIALS stays false here: this file's partials are FP32.
//
// Operating model:
//   shape:    W [2304, 8192] BF16 as given (TMA straight from the original weight), x [m, 8192] BF16, out BF16
//   grid:     (ROW_GROUPS * SPLIT, ceil(m / TOKENS)) = (108, 1), clusters of SPLIT = 3 CTAs along x; CTA (group, rank)
//             owns weight rows [64 group, +64) (the wgmma M) x TOKENS tokens (the wgmma N) over the K range
//             [k_block0, k_block0 + k_blocks) of rank, in 64-wide K blocks: rank 0 gets 42 blocks, ranks 1 and 2 get 43
//   threads:  160 = one consumer warpgroup (warps 0-3) + one producer warp (thread 128 issues all copies)
//   ring:     STAGES slots of [64 rows x 64 k] W (8 KB, 2-D TMA box, evict_first) + [TOKENS x 64 k] x (16 KB, 2-D
//             TMA box, evict_last), 128-byte swizzle; full mbarrier per slot (count 1), empty mbarrier per slot
//             (count 4: lane 0 of each consumer warp). Per item: wait full -> 4 x wgmma m64n128k16 (A = W, B = x)
//             -> commit -> wait_group<WAIT_DEPTH> (two groups stay in flight) -> release item i - WAIT_DEPTH
//   reduce:   the 64 x 128 FP32 partial tile is 16 column groups of 8 tokens (one float4 per thread each); group j
//             is owned by rank j % SPLIT. After wait_group<0> and the cluster barrier (every CTA has armed its receive
//             mbarrier with expect_tx of (SPLIT - 1) x owned_slots x PART_BYTES bytes), each CTA pushes the groups it does not own
//             to their owner's receive buffer with st.async, FP32 or (BF16_PARTIALS, the owner's own partial stays FP32)
//             rounded to BF16 at half the bytes (complete_tx on the owner's mbarrier), waits for its own
//             receive mbarrier, adds the SPLIT partials in rank order (deterministic), rounds to BF16, stages the
//             owned groups token-major through stmatrix.trans in ring slot 0 and stores 16-byte rows
//   barriers: CTA barrier after the ring init + prologue, a second one after arming the receive barrier; the cluster
//             barrier is arrived (relaxed) right after that and waited on by the consumers only after their main
//             loop, so no CTA waits for its peers before it has streamed its K range
// Invariants: the receive buffer lies past the ring and the bars, so pushes can land while the
// owner is still in its main loop; the staging tile reuses ring slot 0 only after wait_group<0> (all TMA writes and
// wgmma reads of the ring are complete) and the producer has issued its last copy; the producer warp must
// still take part in the cluster barrier wait before exiting (a CTA's shared memory must stay alive until every peer
// has pushed into it: the peers' pushes come after their own cluster wait, which needs this CTA's arrive, and this
// CTA only exits after its receive barrier completed).

namespace okc::qkv_gate_split_k
{
	constexpr i32 OUTPUT_ROWS = 2304;
	constexpr i32 K = 8192;
	constexpr i32 THREADS = 160;
	constexpr i32 PRODUCER_THREAD = 128;
	constexpr i32 CONSUMER_WARPS = 4;
	constexpr i32 TRACE_LANES = THREADS / 32;
	constexpr i32 ROWS = 64;         // weight rows per CTA (the wgmma M)
	constexpr i32 ROW_GROUPS = OUTPUT_ROWS / ROWS; // 36 row groups
	constexpr i32 TOKENS = 128;      // tokens per CTA (the wgmma N)
	constexpr i32 SPLIT = 3;         // cluster K split
	constexpr i32 STAGES = 8;        // ring slots
	constexpr i32 WAIT_DEPTH = 2;    // wgmma groups left in flight per item
	constexpr i32 K_BLOCKS = K / 64;
	constexpr i32 WEIGHT_BYTES = ROWS * 128;
	constexpr i32 X_BYTES = TOKENS * 128;
	constexpr i32 STAGE_BYTES = WEIGHT_BYTES + X_BYTES;
	constexpr i32 ACCUMULATORS = ROWS * TOKENS / 128; // per thread of the consumer warpgroup (m64n128)
	constexpr i32 TILE_FLOAT4 = ROWS * TOKENS / 4;    // float4 slots of the partial tile
	constexpr i32 COLUMN_GROUPS = TOKENS / 8;         // 8-token groups, one float4 per thread each
	// receive slots per peer: the largest owned share, whole 128-thread groups
	constexpr i32 OWNED_SLOTS_MAX = ((TILE_FLOAT4 / 128 + SPLIT - 1) / SPLIT) * 128;
	constexpr i32 RECEIVE_BAR_OFFSET = STAGES * STAGE_BYTES + STAGES * 16;
	constexpr i32 RECEIVE_OFFSET = RECEIVE_BAR_OFFSET + 16;
	template<bool BF16_PARTIALS>
	constexpr i32 PART_BYTES = BF16_PARTIALS ? 8 : 16; // receive buffer bytes per float4 slot
	template<bool BF16_PARTIALS>
	constexpr i32 SMEM_BYTES = STAGES * STAGE_BYTES + STAGES * 16 + 16 + (SPLIT - 1) * OWNED_SLOTS_MAX * PART_BYTES<BF16_PARTIALS>;
	constexpr i32 STAGING_STRIDE = 72; // BF16 per staged token row: 64 columns + 8 pad

	struct Params
	{
		__nv_bfloat16* out;
		i32 tokens;
		okc::TraceHandle<TRACE_LANES> trace;
	};

	template<bool BF16_PARTIALS>
	__global__ __launch_bounds__(THREADS) void QkvGateSplitKGemmKernel(
		const __grid_constant__ CUtensorMap weight_map, const __grid_constant__ CUtensorMap x_map, const Params params)
	{
		extern __shared__ __align__(1024) u8 smem[];
		const i32 thread = threadIdx.x, lane = thread & 31;
		const i32 rank = blockIdx.x % SPLIT, row_group = blockIdx.x / SPLIT;
		const i32 token0 = blockIdx.y * TOKENS, row0 = row_group * OUTPUT_ROWS / ROW_GROUPS;
		const i32 k_block0 = K_BLOCKS * rank / SPLIT;
		const i32 k_blocks = K_BLOCKS * (rank + 1) / SPLIT - k_block0;
		const i32 owned_slots = ((TILE_FLOAT4 / 128 + SPLIT - 1 - rank) / SPLIT) * 128;
		const u32 base = ptx::SharedAddress(smem);
		const u32 full_bar0 = base + STAGES * STAGE_BYTES;
		const u32 empty_bar0 = full_bar0 + STAGES * 8;
		const u32 receive_bar = base + RECEIVE_BAR_OFFSET;

		const u64 weight_policy = ptx::EvictFirstPolicy();
		const u64 x_policy = ptx::EvictLastPolicy();
		const auto issue_stage = [&](i32 item)
		{
			const i32 slot = item % STAGES;
			ptx::MbarArriveExpectTx(full_bar0 + slot * 8, STAGE_BYTES);
			ptx::TmaLoad2dHint(
				base + slot * STAGE_BYTES, &weight_map, full_bar0 + slot * 8, (k_block0 + item) * 64, row_group * ROWS, weight_policy);
			ptx::TmaLoad2dHint(
				base + slot * STAGE_BYTES + WEIGHT_BYTES, &x_map, full_bar0 + slot * 8, (k_block0 + item) * 64, token0, x_policy);
		};

		if (thread == PRODUCER_THREAD)
		{
#pragma unroll
			for (i32 i = 0; i < STAGES; ++i)
			{
				ptx::MbarInit(full_bar0 + i * 8, 1);
				ptx::MbarInit(empty_bar0 + i * 8, CONSUMER_WARPS);
			}
			ptx::MbarInit(receive_bar, 1);
			ptx::FenceProxyAsync();
#pragma unroll
			for (i32 i = 0; i < STAGES; ++i)
			{
				issue_stage(i);
			}
		}
		__syncthreads();

		// arm the receive barrier only once its init is visible to the whole CTA, then publish it cluster-wide
		if (thread == PRODUCER_THREAD)
		{
			ptx::MbarArriveExpectTx(receive_bar, (SPLIT - 1) * owned_slots * PART_BYTES<BF16_PARTIALS>);
			ptx::FenceMbarrierInit();
		}
		__syncthreads();
		ptx::ClusterArriveRelaxed();

		if (thread >= PRODUCER_THREAD)
		{
			if (thread == PRODUCER_THREAD)
			{
				for (i32 i = STAGES; i < k_blocks; ++i)
				{
					ptx::MbarWaitCluster(empty_bar0 + (i % STAGES) * 8, ((i / STAGES) - 1) & 1);
					issue_stage(i);
				}
			}

			ptx::ClusterWaitAcquire();
			return;
		}

		f32 acc[ACCUMULATORS];
#pragma unroll
		for (i32 j = 0; j < ACCUMULATORS; ++j)
		{
			acc[j] = ptx::OpaqueZeroF32();
		}

#pragma unroll 1
		for (i32 i = 0; i < k_blocks; ++i)
		{
			const i32 slot = i % STAGES;
			ptx::MbarWaitCluster(full_bar0 + slot * 8, (i / STAGES) & 1);
			ptx::PinF32<ACCUMULATORS>(acc);
			ptx::WgmmaFence();
#pragma unroll
			for (i32 k = 0; k < 4; ++k)
			{
				// both operands K-major in the 128-byte swizzle (8-row core groups 1024 B apart); +32 B = +16 in K
				const u64 x_descriptor =
					ptx::SmemDescriptor<ptx::Swizzle::B128>(base + slot * STAGE_BYTES + WEIGHT_BYTES + k * 32, 0, 1024);
				const u64 weight_descriptor = ptx::SmemDescriptor<ptx::Swizzle::B128>(base + slot * STAGE_BYTES + k * 32, 0, 1024);
				ptx::WgmmaBf16Ss<TOKENS>(acc, weight_descriptor, x_descriptor);
			}
			ptx::WgmmaCommit();
			ptx::WgmmaWait<WAIT_DEPTH>();
			ptx::PinF32<ACCUMULATORS>(acc);

			// WAIT_DEPTH groups are still in flight: item i - WAIT_DEPTH is the newest whose smem reads are done
			const i32 done = i - WAIT_DEPTH;
			if (done >= 0 && done + STAGES < k_blocks)
			{
				if (lane == 0)
				{
					ptx::MbarArrive(empty_bar0 + (done % STAGES) * 8);
				}
			}
		}
		// lets a following programmatic dependent launch start; no effect when none follows
		ptx::PdlLaunchDependents();

		ptx::WgmmaWait<0>();

		ptx::ClusterWaitAcquire();

		// group j of 8 tokens goes to rank j % SPLIT; a peer's slot index skips the owner itself
#pragma unroll
		for (i32 j = 0; j < COLUMN_GROUPS; ++j)
		{
			const i32 owner = j % SPLIT, local_slot = (j / SPLIT) * 128 + thread, peer_slot = rank - (rank > owner);
			if (owner != rank)
			{
				const u32 remote_address = ptx::MapShared(base + RECEIVE_OFFSET + (peer_slot * OWNED_SLOTS_MAX + local_slot) * PART_BYTES<BF16_PARTIALS>, owner);
				{
					ptx::StAsync(remote_address, make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]),
						ptx::MapShared(receive_bar, owner));
				}
			}
		}

		ptx::MbarWaitCluster(receive_bar, 0);

#pragma unroll
		for (i32 j = 0; j < COLUMN_GROUPS; ++j)
		{
			if (j % SPLIT == rank)
			{
				float4 sum = make_float4(0, 0, 0, 0);
#pragma unroll
				for (i32 source_rank = 0; source_rank < SPLIT; ++source_rank)
				{
					const u8* received =
						smem + RECEIVE_OFFSET + ((source_rank - (source_rank > rank)) * OWNED_SLOTS_MAX + (j / SPLIT) * 128 + thread) * PART_BYTES<BF16_PARTIALS>;
					float4 peer;
					{
						peer = *reinterpret_cast<const float4*>(received);
					}

					const float4 part = source_rank == rank ? make_float4(acc[4 * j], acc[4 * j + 1], acc[4 * j + 2], acc[4 * j + 3]) : peer;
					sum.x += part.x;
					sum.y += part.y;
					sum.z += part.z;
					sum.w += part.w;
				}
				acc[4 * j] = sum.x;
				acc[4 * j + 1] = sum.y;
				acc[4 * j + 2] = sum.z;
				acc[4 * j + 3] = sum.w;
			}
		}

		ptx::NamedBarrierSync<1, 128>();
#pragma unroll
		for (i32 j = 0; j < COLUMN_GROUPS; ++j)
		{
			if (j % SPLIT == rank)
			{
				const __nv_bfloat162 low = __floats2bfloat162_rn(acc[4 * j], acc[4 * j + 1]);
				const __nv_bfloat162 high = __floats2bfloat162_rn(acc[4 * j + 2], acc[4 * j + 3]);
				const i32 row_base = (thread / 32) * 16 + ((thread % 16) / 8) * 8;
				const i32 token = 8 * j + thread % 8;
				ptx::StMatrixX2Trans(base + 2 * (token * STAGING_STRIDE + row_base), *reinterpret_cast<const u32*>(&low),
					*reinterpret_cast<const u32*>(&high));
			}
		}
		ptx::NamedBarrierSync<1, 128>();

		for (i32 store_index = thread; store_index < (owned_slots / 128) * 64; store_index += 128)
		{
			const i32 token = (rank + (store_index / 64) * SPLIT) * 8 + (store_index / 8) % 8, row = (store_index % 8) * 8;
			if (token0 + token < params.tokens)
			{
				*reinterpret_cast<uint4*>(params.out + (token0 + token) * OUTPUT_ROWS + row0 + row) =
					*reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(smem) + token * STAGING_STRIDE + row);
			}
		}
	}

	// Weights [N][K] and x [tokens][K] as 2-D 64 x rows boxes. Returns the cudaError_t of the launch.
	template<bool BF16_PARTIALS = false>
	static cudaError_t Launch(const __nv_bfloat16* weights, const __nv_bfloat16* x, const Params& params, cudaStream_t stream)
	{
		const CUtensorMap weight_map = EncodeBf16Sw128(weights, OUTPUT_ROWS, K, ROWS);
		const CUtensorMap x_map = EncodeBf16Sw128(x, static_cast<u64>(params.tokens), K, TOKENS);
		const dim3 grid{ static_cast<u32>(ROW_GROUPS * SPLIT), static_cast<u32>((params.tokens + TOKENS - 1) / TOKENS) };
		return okc::Launch<QkvGateSplitKGemmKernel<BF16_PARTIALS>>(
			okc::LaunchSpec{ grid, dim3(THREADS), SMEM_BYTES<BF16_PARTIALS>, stream, false, dim3(SPLIT) }, weight_map, x_map,
			params);
	}

	// Raw-pointer entry for the extension boundary (qkv_gate m 128): out [m][2304] BF16 = x [m][8192] BF16 . W^T with W
	// [2304][8192] BF16 as given (any m, in tiles of 128 tokens; rows >= m are TMA zero fill and never stored). Returns
	// the cudaError_t of the launch.
	template<bool BF16_PARTIALS = false>
	static inline i64 RunTokens128(i64 weights, i64 x, i64 out, i64 tokens, i64 stream)
	{
		const Params params{ reinterpret_cast<__nv_bfloat16*>(out), static_cast<i32>(tokens), {} };
		return static_cast<i64>(Launch<BF16_PARTIALS>(reinterpret_cast<const __nv_bfloat16*>(weights),
			reinterpret_cast<const __nv_bfloat16*>(x), params, reinterpret_cast<cudaStream_t>(stream)));
	}
}

// wide_gemm_binding.cu
// qkv_gate_split_k_run: the qkv_gate weight [2304][8192] BF16 as given, x [m][8192] BF16, out [m][2304] BF16
int64_t qkv_gate_split_k_run(int64_t weights, int64_t x, int64_t out, int64_t token_rows, int64_t stream)
{
	return okc::qkv_gate_split_k::RunTokens128(weights, x, out, token_rows, stream);
}

'''
)
_WIDE_GEMM_DECLARATIONS = r'''// wide_gemm_declarations.cpp
#include <pybind11/pybind11.h>
#include <stdint.h>
int64_t qkv_gate_split_k_run(int64_t, int64_t, int64_t, int64_t, int64_t);
int packed12_wgmma_run(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
int o_projection_boundary_run(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
int token_pair_boundary_run(
	int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t);
int token_slice_run(int64_t, int64_t, int64_t, int64_t, int64_t);

'''


def _qkv_gate_split_k_run(x, w):
    """x [128, 8192] bf16 @ W^T on the plain row-major qkv weight (G = 36 divides 2304: it is the kernel's layout)."""
    out = torch.empty((x.shape[0], 2304), dtype=torch.bfloat16, device=x.device)
    status = _EXT["wide_gemm"].qkv_gate_split_k_run(
        w.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0], torch.cuda.current_stream().cuda_stream
    )
    assert status == 0, f"split-K qkv: launch error {status}"
    return out


# The T = 128 unpooler on 12-bit RS-wgmma weights; where the packing refuses it,
# it stays on torch.mm.


# The weight packing of gemm/packed12_wgmma_gemm.cuh, on the field split of _packed12_fields.
#
# Lossless 12-bit stage pages (64 rows x 128 k per page: low bytes in RS-wgmma A-fragment
# order, then 4-bit codes = sign + offset into the matrix's 8-exponent window) plus
# per-CTA escape tables (the layout the kernel's TABLE_* constants describe).
# _packed12_wgmma_pack returns None beyond the escape capacity (GATHER_MAX per CTA,
# ROUNDS_MAX per row): the caller keeps its fallback. split = the Config's SPLIT (K
# ranges per row tile).

_packed12_wgmma_ROWS = 64
_packed12_wgmma_STAGE_K = 128
_packed12_wgmma_PAGE_BYTES = _packed12_wgmma_ROWS * _packed12_wgmma_STAGE_K * 3 // 2
_packed12_wgmma_GATHER_MAX = 96
_packed12_wgmma_ROUNDS_MAX = 8
_packed12_wgmma_TABLE_GATHER = 0
_packed12_wgmma_TABLE_ROUNDS = _packed12_wgmma_GATHER_MAX + 4
_packed12_wgmma_TABLE_WARPGROUP1 = _packed12_wgmma_TABLE_ROUNDS + 4
_packed12_wgmma_TABLE_FIX = _packed12_wgmma_TABLE_ROUNDS + 8
_packed12_wgmma_TABLE_MINUS_DECODED = (
    _packed12_wgmma_TABLE_FIX + _packed12_wgmma_ROWS * _packed12_wgmma_ROUNDS_MAX
)
_packed12_wgmma_TABLE_TRUE = (
    _packed12_wgmma_TABLE_MINUS_DECODED + _packed12_wgmma_ROWS * _packed12_wgmma_ROUNDS_MAX
)
_packed12_wgmma_TABLE_WORDS = (
    _packed12_wgmma_TABLE_TRUE + _packed12_wgmma_ROWS * _packed12_wgmma_ROUNDS_MAX + 3
) & ~3


def _packed12_wgmma_pack(w, split=1):
    """w: BF16 [N, K] (CUDA) -> {"weights": stage pages, "tables": escape tables, "base_bytes"} or None (escape capacity)."""
    n, k = w.shape
    assert n % _packed12_wgmma_ROWS == 0 and k % _packed12_wgmma_STAGE_K == 0
    row_tiles, stages = n // _packed12_wgmma_ROWS, k // _packed12_wgmma_STAGE_K
    _, sign, low, base, offset, code, is_escape = _packed12_fields(w)

    def view(t):  # [row_tiles, w, gh, g, s, h, kl, kh, tt, p]
        return t.view(row_tiles, 4, 2, 8, stages, 2, 4, 2, 4, 2)

    # [stage, row_tiles, h, w, g, tt, kl, kh, gh, p]
    low_bytes = view(low.to(torch.uint8)).permute(4, 0, 5, 1, 3, 8, 6, 7, 2, 9)
    # [stage, row_tiles, h, q, t, 16]
    low_bytes = low_bytes.reshape(stages, row_tiles, 2, 128, 2, 16).permute(0, 1, 2, 4, 3, 5)
    # [stage, row_tiles, h, w, g, tt, kl, gh, p, kh]
    codes = view(code.to(torch.uint8)).permute(4, 0, 5, 1, 3, 8, 6, 2, 9, 7)
    codes = codes.reshape(stages, row_tiles, 2, 128, 16, 2)
    codes = (codes[..., 0] | (codes[..., 1] << 4)).unsqueeze(3)  # [stage, row_tiles, h, 1, t, 16]
    pages = torch.cat([low_bytes, codes], dim=3).contiguous().view(-1)
    assert pages.numel() == stages * row_tiles * _packed12_wgmma_PAGE_BYTES
    tables = _packed12_wgmma_escape_tables(w, sign, low, base, offset, is_escape, row_tiles, stages, split)
    if tables is None:
        return None
    return {"weights": pages, "tables": tables, "base_bytes": base * _packed12_BASE4_REPLICATE}


def _packed12_wgmma_escape_tables(w, sign, low, base, offset, is_escape, row_tiles, stages, split):
    """Per-CTA escape tables, int32 [CTAS * TABLE_WORDS], or None beyond capacity."""
    dev = w.device
    row, k = is_escape.nonzero(as_tuple=True)
    exact = w[row, k].float()
    decoded = _packed12_decoded(sign[row, k], low[row, k], base, offset[row, k])
    tile, row_local = row // _packed12_wgmma_ROWS, row % _packed12_wgmma_ROWS
    stage, k_in_stage = k // _packed12_wgmma_STAGE_K, k % _packed12_wgmma_STAGE_K
    begins = torch.tensor([r * stages // split for r in range(split + 1)], device=dev)
    rank = torch.bucketize(stage, begins[1:], right=True)
    local = stage - begins[rank]
    cta = tile * split + rank
    ctas = row_tiles * split
    table = torch.zeros((ctas, _packed12_wgmma_TABLE_WORDS), dtype=torch.int64, device=dev)
    table[:, _packed12_wgmma_TABLE_GATHER : _packed12_wgmma_TABLE_GATHER + _packed12_wgmma_GATHER_MAX + 4] = (
        0xFFFFFFFF
    )
    table[
        :,
        _packed12_wgmma_TABLE_FIX : _packed12_wgmma_TABLE_FIX
        + _packed12_wgmma_ROWS * _packed12_wgmma_ROUNDS_MAX,
    ] = 0xFFFFFFFF
    if row.numel():
        # gather columns: per CTA warpgroup 0's stages (even local) first, then warpgroup 1's, each in (stage, k) order
        order = torch.argsort(
            cta * (1 << 21) + (local % 2) * (1 << 20) + local * _packed12_wgmma_STAGE_K + k_in_stage
        )
        sorted_cta = cta[order]
        counts = torch.bincount(sorted_cta, minlength=ctas)
        if int(counts.max()) > _packed12_wgmma_GATHER_MAX:
            return None
        start = torch.cumsum(counts, 0) - counts
        column = torch.empty_like(order)
        column[order] = torch.arange(order.numel(), device=dev) - start[sorted_cta]
        table[cta, _packed12_wgmma_TABLE_GATHER + column] = (local << 8) | k_in_stage
        table[:, _packed12_wgmma_TABLE_WARPGROUP1] = torch.bincount(cta[local % 2 == 0], minlength=ctas)
        # corrections: per (CTA, row) up to ROUNDS_MAX entries
        key = cta * _packed12_wgmma_ROWS + row_local
        order = torch.argsort(key * 1024 + column)
        sorted_key = key[order]
        counts = torch.bincount(sorted_key, minlength=ctas * _packed12_wgmma_ROWS)
        if int(counts.max()) > _packed12_wgmma_ROUNDS_MAX:
            return None
        start = torch.cumsum(counts, 0) - counts
        correction_round = torch.empty_like(order)
        correction_round[order] = torch.arange(order.numel(), device=dev) - start[sorted_key]
        table[cta, _packed12_wgmma_TABLE_FIX + row_local * _packed12_wgmma_ROUNDS_MAX + correction_round] = (
            column
        )
        table[
            cta,
            _packed12_wgmma_TABLE_MINUS_DECODED + row_local * _packed12_wgmma_ROUNDS_MAX + correction_round,
        ] = (-decoded).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        table[cta, _packed12_wgmma_TABLE_TRUE + row_local * _packed12_wgmma_ROUNDS_MAX + correction_round] = (
            exact.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
        )
        rounds = counts.view(ctas, 4, 16).amax(dim=2)
        table[:, _packed12_wgmma_TABLE_ROUNDS : _packed12_wgmma_TABLE_ROUNDS + 4] = rounds
    return table.to(torch.int32).view(-1).contiguous()  # wraps entries >= 2^31 to the same bits


def _unpooler_packed12_wgmma(state, x):
    """[128, 4096] bf16 -> [128, 8192] bf16 on the 12-bit pages, or None (no packing / launch refused)."""
    packed = state.get("unpooler_packed12")
    if packed is None:
        return None
    out = torch.empty((128, 8192), dtype=torch.bfloat16, device=x.device)
    err = _EXT["wide_gemm"].packed12_wgmma_run(
        packed["weights"].data_ptr(),
        packed["tables"].data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        packed["base_bytes"],
        torch.cuda.current_stream().cuda_stream,
    )
    return None if err else out


# The code-space-P split-KV build (SPLIT_KV_ATTENTION_CODE_SPACE_P): the q_len 8
# full layers at T = 8 (MODE 11) and T = 128 / 256 (flat), the sliding ones at T
# = 128 / 256 (MODE 3). Batch 1 sliding stays on the self-gather verify kernel,
# where code-space P is no faster.
def _uses_code_space_verify(data):
    cfg = data["config"]
    batch = cfg["batch"]
    return (
        cfg["q_len"] == 8
        and cfg["page_size"] == 1
        and (batch in (16, 32) or (batch == 1 and not cfg["window"]))
    )


# (T, epilogue) -> the kernel's own boundary_totals row and boundary_counters line: the parity stride (T x 128 B) and the launch count differ
# per kernel, so two kernels sharing a slot would start on each other's stale totals when T alternates on one state
_BOUNDARY_EPILOGUE_SLOT = {(128, 1): 0, (256, 1): 1, (256, 2): 2}


def _gemm_with_boundary_epilogue(
    state, epilogue, T, x, stream_in, alpha, beta, post_ffn_norm, output_norm, stream_out, hidden_out
):
    """A GEMM with a residual boundary in its epilogue: epilogue 1 = o projection + attention boundary
    (-> stream1, h; T = 128 on 12-bit pages, T = 256 on the token-pair GEMM), epilogue 2 = unpooler + FFN boundary (-> stream2, hidden; T = 256 on
    the token-pair GEMM). False (nothing launched) outside those shapes: the caller runs the cuBLAS GEMM + boundary kernel.
    """
    slot = _BOUNDARY_EPILOGUE_SLOT.get((T, epilogue))
    if slot is None:
        return False
    totals = state["boundary_totals"][slot].data_ptr()
    counters = state["boundary_counters"][32 * slot :].data_ptr()
    stream = torch.cuda.current_stream().cuda_stream
    if T == 256:
        w = state["o_weight" if epilogue == 1 else "unpooler_weight"]
        k = 1024 if epilogue == 1 else 4096
        status = _EXT["wide_gemm"].token_pair_boundary_run(
            epilogue,
            w.data_ptr(),
            x.data_ptr(),
            k,
            stream_in.data_ptr(),
            alpha.data_ptr(),
            beta.data_ptr(),
            post_ffn_norm.data_ptr(),
            output_norm.data_ptr(),
            stream_out.data_ptr(),
            hidden_out.data_ptr(),
            totals,
            counters,
            stream,
        )
    else:
        packed = state["o_packed12"]
        if packed is None:
            return False
        status = _EXT["wide_gemm"].o_projection_boundary_run(
            packed["weights"].data_ptr(),
            packed["tables"].data_ptr(),
            x.data_ptr(),
            packed["base_bytes"],
            stream_in.data_ptr(),
            alpha.data_ptr(),
            beta.data_ptr(),
            output_norm.data_ptr(),
            stream_out.data_ptr(),
            hidden_out.data_ptr(),
            totals,
            counters,
            stream,
        )
    assert status == 0, f"wide boundary GEMM: launch error {status}"
    return True


def _pooler_router_rows(state, T, h):
    """(h @ pooler_router_weight^T, fp32 [T, 4096 + 2 * 256], whether it triggers its dependents): on the token-slice GEMM at T = 128 / 256,
    else the cuBLAS / torch.mm path."""
    if T not in (128, 256):
        return _wide_gemm(state, T, "pooler_router", h), False
    out = torch.empty((T, 4608), dtype=torch.float32, device=h.device)
    status = _EXT["wide_gemm"].token_slice_run(
        state["pooler_router_weight"].data_ptr(),
        h.data_ptr(),
        out.data_ptr(),
        T,
        torch.cuda.current_stream().cuda_stream,
    )
    assert status == 0, f"token slice: launch error {status}"
    return out, True


def _wide_kernel_fn(data, state):
    """T > 32: qkv -> split-KV attention -> o + boundary 1 -> pooler + router -> top-8 + pre-expert norm -> MoE -> unpooler + boundary 2.
    The fused GEMMs exist at T = 128 / 256; anything else takes _wide_gemm and the one-CTA-per-token boundaries.
    """
    boundary = state["boundary"]
    cfg = data["config"]
    T = cfg["tokens"]
    assert T <= WIDE_MAX_TOKENS, "decode layer: more tokens than the split-KV workspace's bound"
    dev = data["stream"].device
    if T > MAX_TOKENS:  # (these hold nothing between calls)
        state = {
            **state,
            "stream1": torch.empty((T, HIDDEN), dtype=torch.float32, device=dev),
            "h": torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev),
            "expert_input": torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev),
            "expert_output": torch.empty((T, D_EXPERT), dtype=torch.bfloat16, device=dev),
        }
    x = data["attn_input"]
    # bf16 qkv (SGLang's activation dtype) for the split-KV kernel (no self-gather plan has T > 32)
    qkv = _qkv_gate_split_k_run(x, state["qkv_weight"]) if T == 128 else _wide_gemm(state, T, "qkv", x)
    o = _attention(data, state, T, qkv, None)
    if not _gemm_with_boundary_epilogue(
        state,
        1,
        T,
        o,
        data["stream"],
        state["alpha1"],
        state["beta1"],
        state["pre_ffn_norm"],
        state["pre_ffn_norm"],
        state["stream1"],
        state["h"],
    ):
        o_projected = _wide_gemm(state, T, "o", o)  # bf16 output (as SGLang)
        # one CTA per token: faster than the cluster kernels at T = 128 / 256 (fallback only)
        boundary.attention_boundary_token(
            o_projected,
            data["stream"],
            state["alpha1"],
            state["beta1"],
            state["pre_ffn_norm"],
            state["stream1"],
            state["h"],
            T,
        )
    h = state["h"][:T]
    pooled_and_logits, triggers = _pooler_router_rows(state, T, h)
    topk_ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    topk_weights = torch.empty((T, TOP_K), dtype=torch.float32, device=dev)
    local_ids = torch.empty((T, TOP_K), dtype=torch.int32, device=dev)
    boundary.select_top_experts(
        pooled_and_logits,
        state["bias"],
        state["pre_expert_norm"],
        state["expert_input"],
        topk_ids,
        topk_weights,
        data["local_start"],
        local_ids,
        T,
        triggers,
    )
    expert_out = _experts(state, T, topk_weights, local_ids)
    hidden = torch.empty((T, HIDDEN), dtype=torch.bfloat16, device=dev)
    stream2 = torch.empty((T, HIDDEN), dtype=torch.float32, device=dev)
    if _gemm_with_boundary_epilogue(
        state,
        2,
        T,
        expert_out,
        state["stream1"],
        state["alpha2"],
        state["beta2"],
        state["post_ffn_norm"],
        state["next_pre_attn_norm"],
        stream2,
        hidden,
    ):
        return hidden, stream2, topk_ids
    # T = 128: the 12-bit wgmma unpooler (PDL behind the MoE; it triggers, so
    # the final boundary is PDL too), else _wide_gemm: torch.mm
    unpooled = _unpooler_packed12_wgmma(state, expert_out) if T == 128 else None
    pdl = unpooled is not None
    if unpooled is None:
        unpooled = _wide_gemm(state, T, "unpooler", expert_out)  # bf16 output (as SGLang)
    boundary.ffn_boundary_token(
        unpooled,
        state["stream1"],
        state["post_ffn_norm"],
        state["alpha2"],
        state["beta2"],
        state["next_pre_attn_norm"],
        stream2,
        hidden,
        T,
        pdl,
    )
    return hidden, stream2, topk_ids


# The sliding-layer kernel: the whole layer as one persistent 132-CTA kernel for
# T = 1 sliding (_sliding_layer_applies); every other shape runs the chain or
# the wide path above. It streams the chain's 12-bit qkv stream, its own packed
# 64x256 mma-fragment tiles for o / unpooler, its 12-bit pooler copy and an fp32
# k-major router, and shares the MoE units and the norm vectors with the chain's
# state.
_SLIDING_LAYER_SOURCE = (
    r'''#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + _CORE_SMEM_CUH
    + _CORE_WARP_CUH
    + _ATTENTION_ATTENTION_COMMON_CUH
    + _CORE_MBARRIER_CUH
    + r'''#include <cuda.h>
#include <cudaTypedefs.h>
'''
    + _CORE_FATAL_H
    + _CORE_TENSOR_MAP_H
    + _GEMM_PACKED12_MMA_COMMON_CUH
    + r'''// sliding_decode_layer_layout.cuh
// The sliding-layer kernel: the whole decoder layer as one persistent
// cooperative launch, for T = 1 on a 2048-key sliding window. Every other shape
// runs a chain of separate kernels (kernel_fn below).
//
// Grid: 132 CTAs, one per SM, all co-resident (the kernel waits across the
// grid), 352 threads each, 11 warps. The warp roles take warp w to run on SMSP
// w % 4 (the SM's scheduling partition, with an instruction cache of its own).
// That placement is not documented hardware behaviour: it is what the warm-ups
// below measured.
//
// Warp roles:
//   0-7  Consumers: every matrix product, in ring order, and the per-CTA
//        boundary and norm arithmetic. Warps 1, 2, 5, 6 of CTAs 0..31 also run
//        the attention tile.
//   8    Producer: one TMA ring of 4 slots that streams every stage's weights
//        back to back. MakeItemSeq gives each CTA's items in ring order.
//   9    Helper: q/k/v escape corrections, re-arming this CTA's share of the
//        other parity's workspace, then ConsumerReleaseSignallerLoop, which
//        turns consumer signals into counter adds so that no consumer warp
//        stalls while the CTA's earlier red.adds drain.
//   10   KV warp, later the epilogue warp: attention K/V gather, the
//        post-expert norm weight, pooler escape corrections, then the pooler's
//        and the experts' epilogues. An epilogue warp sums the consumer warps'
//        partials of a unit out of shared memory and does what follows the
//        product (one red.v4 per 4 rows, SwiGLU, the post-expert norm), so the
//        consumers go straight on to the next ring item.
//   Dry passes: on CTAs 0..31 warps 9 and 10 also run the attention tile dry at
//   kernel start, while the memory system is still idle, to warm the instruction
//   caches of SMSPs 1 and 2, where the tile warps run. The KV warp runs the expert
//   unit dry the same way, on its own SMSP. A dry pass is the live code with the
//   waits, global loads, stores and barriers branched around; its shared-memory
//   reads still run and their values are dropped. Dry passes run inside the timed
//   launch. They help when this code is not in the instruction caches: each timed
//   replay starts from a cold L2, and in serving any launch does after other work
//   has evicted the code. Cold, the tile's math took 2.75 us against 0.82-0.94 us
//   warm. With the code still cached they gain nothing and only use those two
//   warps' time ahead of their next jobs.
//
// Pipeline (the stage numbers below). "Red-all": every CTA adds its partial
// into one shared workspace row with red.add.
//   1  q/k/v: x @ W_qkv, 12-bit items, red-all into qkv (FP32).
//   2  Attention: CTAs 0..31 take one 64-key tile each, newest first; 32 tiles
//      cover the window. CTA 0 writes the new k and v to the FP8 cache. Each
//      tile reduces in shared memory, then red-all into o_acc and l_acc in the
//      absolute frame (each partial x 2^row max), so the tiles just add.
//      Gate rows stream on the other 100 CTAs meanwhile.
//   3  o projection: owner c < 128 computes o_in = rms(o / l) * sigmoid(gate)
//      and its row block a[64], keeps a in shared memory, publishes a and
//      {sum a^2, sum (alpha s)^2, sum alpha beta s a, sum (beta a)^2}.
//   4  Boundary 1: every CTA reads the moments, forms the two norms and computes
//      h for its router + pooler K range (ColumnRange; h stays local). Owners
//      keep s1 of their columns in FP32.
//   5  Router: FP32 weights, k-major items, h in FP32; logits red-all. The last
//      CTA picks the top 8 and writes the route words (CounterRoute).
//   6  Pooler: 12-bit items, h in BF16. Partials go to the epilogue warp.
//   7  Experts: x_e = rms(pooled) * (1 + w_pre_expert), then GEMM1 and GEMM2
//      units of the routed experts. The epilogue writes SwiGLU results into
//      intermediate (BF16), y * (1 + w) into expert_out (FP32), and sums of squares.
//   8  Unpooler: each CTA polls the y columns it needs, forms the normalized,
//      weighted sum in BF16 and multiplies its items of unpooler rows < 1024.
//   9  Final boundary: owners write s2 and the next attention input.
//
// Ownership: CTA c < 128 owns hidden columns 64c..64c+63 end to end (o row
// block, s1, final outputs). CTA 131 owns the top 8 and has no pooler items.
//
// Weights, each in the layout its stage reads: q/k/v + gate on the chain's 12-bit
// stream, o and unpooler as 64x256 mma-fragment tiles, pooler in 12-bit items
// ("packed12", lossless in its table: sign + 3-bit exponent window offset + low byte,
// with the few weights outside the window corrected from a table of FP32 differences,
// whose adds round as FP32 accumulation does: _sliding_layer_pack_pooler),
// router k-major FP32, expert weights as NVFP4 units.
//
// Synchronization:
//   - Inside a CTA: ring mbarriers per slot (full: the TMA's bytes; empty: one
//     arrival per consumer warp), named barrier 1 over the 256 consumer threads,
//     named barrier 2 over the 128 tile threads.
//   - Across CTAs, stage done: per-stage u32 counters. A consumer signals through
//     the helper warp's AddRelease; thread 0 of a waiting CTA spins with ld.acquire
//     and named barrier 1 releases the others. The consumers do not fence their own
//     red.adds and stores globally: the helper's barrier is what orders them, which
//     rests on this ptxas's lowering (AddRelease, sliding_decode_layer_sync.cuh).
//   - Across CTAs, values with many readers (a, moments, intermediate, y, unit
//     squares): no counter. Their words are armed with a sentinel (all ones, a
//     NaN) and readers poll each word they need until it changes. s1_unpooled
//     has neither, and is published by another warp's barrier: see
//     StageFinalBoundary.
//   - Between launches: two workspace sets, picked by launch parity (epoch word,
//     workspace[0]), so the host resets nothing: each launch re-arms the other
//     set for the next one; prepare() arms both for the first. s1_unpooled and
//     the route words are not re-armed: the first is only ordered, the second
//     waits for CounterRoute.
//   - The consumers' counter and sentinel spins and the producer's wait for the
//     route are bounded. One that hits its bound writes CounterError and goes on
//     with what it read: a wrong result. Nothing reads that counter, neither the
//     kernel nor the host. Those stores never run on a working launch. They stay
//     because they set where the code after them lands in the cache lines:
//     without them decode 1 sliding measured 0.3% slower, close to that
//     measurement's noise.
//   - Every other wait has no bound: ring and signal mbarriers, shared-memory
//     flags, the KV warp's poll of CounterRoute, the producer's ring loop. A lost
//     CTA can hang the launch.
//
// Invariants:
//   - One order for each CTA's ring items in the producer and the consumers.
//   - The whole grid co-resident: 132 SMs, and a launch that waits for them.
//   - The dry passes run the same code as the live ones, branching around their
//     waits, global loads, stores and barriers.
//   - In-flight limits <= RING_SLOTS (more aliases the barrier parity and hangs).
//   - Both parity sets armed before the first call. The epoch store comes after
//     this CTA's last barrier and only one CTA makes it.
//   - The first items leave the producer before its cold code runs, and one-shot
//     code stays short: this kernel runs from a cold instruction cache, so where
//     its code lands in the cache lines sets how many of them each stage fetches.
//
// This file: the constants, shared memory and workspace layout, parameters.

namespace sliding_decode_layer
{
	constexpr i32 GRID_CTAS = 132;
	constexpr i32 CONSUMER_WARPS = 8;
	constexpr i32 CONSUMER_THREADS = CONSUMER_WARPS * 32;
	constexpr i32 PRODUCER_WARP = CONSUMER_WARPS, HELPER_WARP = CONSUMER_WARPS + 1, KV_WARP = CONSUMER_WARPS + 2; // producer, helper (re-arm + signals), KV gather
	constexpr i32 CTA_THREADS = (CONSUMER_WARPS + 3) * 32;
	constexpr i32 MAX_INFLIGHT = 2;  // max TMA ring loads in flight; 1 while the consumers are outside an item loop (SMEM_CRITICAL)
	constexpr i32 MAX_INFLIGHT_QKV = 3; // ... of the 18 KB q/k/v + gate items
	constexpr i32 RING_SLOTS = 4;    // ring slots
	constexpr i32 BURST = 2; // q/k/v items issued right after the CTA barrier, before the producer's cold code and x
	constexpr i32 SLOT_BYTES = 36864;
	constexpr i32 DENSE_ITEM_BYTES = 32768;
	constexpr i32 POOLER_ITEM_BYTES = 24576; // 12-bit pooler item (16 K weights)
	// q/k/v + gate: the skinny GEMM qkv stream [16 stages][96 blocks][4 warps][2 units][3 tiles][768 B] (2304 rows; skinny_gemm_geometry for
	// QkvLayout: 24 rows per CTA, 3 n8 tiles per warp, 1 row warp, 4 K warps, 2 units per warp); an item is one (block, stage) chunk: 24 rows
	// x 512 k. Blocks < QKV_BLOCKS are q/k/v (block 53 also
	// holds gate rows 1280..1295), the rest gate rows.
	constexpr i32 QKV_ITEM_BYTES = 18432, QKV_GATE_BLOCKS = 96, QKV_BLOCKS = 54, QKV_STAGES = 16;
	constexpr i32 HIDDEN_DIM = 8192, EXPERT_DIM = 4096;
	constexpr i32 ATTENTION_CTAS = 32;    // attention tasks (64-key tiles, newest first)
	constexpr i32 OWNER_CTAS = 128; // column owners

	// smem layout (bytes)
	constexpr i32 SMEM_RING = 0;
	constexpr i32 SMEM_KV_TILE = RING_SLOTS * SLOT_BYTES;         // 32 KB scratch: KV tile or staged pooled (16 KB), then h32 or w_pre_expert (16 KB)
	constexpr i32 SMEM_STAGED_X = SMEM_KV_TILE + 32768;    // 8 KB: q/k/v's x (bf16 [8192], with SMEM_ACTIVATIONS), later the GEMM1 units' x_e, bf16 [4096]
	constexpr i32 SMEM_ACTIVATIONS = SMEM_STAGED_X + 8192;  // 8 KB: per-item activation slices of the current dense stage
	constexpr i32 SMEM_O_INPUT = SMEM_ACTIVATIONS + 8192; // 2 KB: o_in bf16 [1024]
	constexpr i32 SMEM_ATTENTION_Q = SMEM_O_INPUT + 2048;   // 2 KB: attention q f16 [16][64]
	constexpr i32 SMEM_MERGE = SMEM_ATTENTION_Q + 2048;    // 16.25 KB: attention merge [4][16][64] f32 + [4][16] l, then w_post_expert (8 KB)
	// 8 KB: boundary s_weighted[1024] + b_weighted[1024] f32, or pooler
	// partials [PARTIAL_BUFS][8 warps][32] f32, or MoE partials
	// [PARTIAL_BUFS][8 warps][8] float2
	constexpr i32 SMEM_PARTIALS = SMEM_MERGE + 16640;
	constexpr i32 SMEM_MISC = SMEM_PARTIALS + 8192;
	constexpr i32 SMEM_BARRIERS = SMEM_MISC;         // ring full[RING_SLOTS], empty[RING_SLOTS], KV tile, expert full / empty and pooler full / empty[PARTIAL_BUFS]
	constexpr i32 SMEM_SCRATCH = SMEM_BARRIERS + 256;    // 64 floats
	constexpr i32 SMEM_COLUMNS = SMEM_SCRATCH + 256;    // the owned block, 64 floats each: a, s1, alpha1 s, beta1, alpha2
	constexpr i32 SMEM_ROUTE_INFO = SMEM_COLUMNS + 1280;    // route info: 32 ints
	constexpr i32 SMEM_SIGNAL_RING = SMEM_ROUTE_INFO + 384;    // 8 x u64 counter pointers + 8 mbarriers (256 B reserve before)
	constexpr i32 SMEM_FLAGS = SMEM_SIGNAL_RING + 128; // per-CTA u32 flags below (+0, +20, +28 free)
	constexpr i32 SMEM_CRITICAL = SMEM_FLAGS + 4;   // u32: consumers are outside an item loop (latency-critical work)
	constexpr i32 SMEM_QKV_ESCAPED = SMEM_FLAGS + 8;   // u32: attention CTAs: the helper's q/k/v escape corrections are complete
	constexpr i32 SMEM_MERGE_FREE = SMEM_FLAGS + 12;  // u32: the attention's merge space is free (attention CTAs: tile done)
	constexpr i32 SMEM_POOLER_DONE = SMEM_FLAGS + 24; // u32: this CTA's CounterPooler release is out: the expert units may start
	constexpr i32 SMEM_H_READY = SMEM_FLAGS + 16;  // u32: col_begin + 1 once this CTA's h16 slice is in smem (boundary 1)
	constexpr i32 SMEM_RESERVE = SMEM_FLAGS + 32;   // 512 B reserve (its first word: SMEM_QUIET)
	constexpr i32 SMEM_BYTES = SMEM_RESERVE + 512;
	constexpr i32 SMEM_QUIET = SMEM_RESERVE; // u32: 1 holds the producer around the CTA's CounterQkv release, so no new ring load competes with its barrier
	static_assert(SMEM_BYTES <= 232448, "smem"); // the most shared memory a CTA can get

	// workspace words per parity; every region starts on a 128-byte line (a region sharing or straddling lines doubles
	// the L2 transactions of its warp-wide red.adds and sentinel polls)
	constexpr i32 WS_COUNTERS = 0;
	constexpr i32 WS_QKV = 64;             // 2304 f32 (red-all)
	constexpr i32 WS_O_ACC = WS_QKV + 2304;  // 1024 (attention merge, absolute frame)
	constexpr i32 WS_L_ACC = WS_O_ACC + 1024; // 16
	constexpr i32 WS_LOGITS = WS_L_ACC + 32;  // 256 (of WS_L_ACC's 32 words, 16 are read)
	constexpr i32 WS_POOLER_ACC = WS_LOGITS + 256; // 4096
	constexpr i32 WS_UNPOOLER_ACC = WS_POOLER_ACC + 4096; // 1024
	constexpr i32 WS_ZEROED_END = WS_UNPOOLER_ACC + 1024; // [0, WS_ZEROED_END) re-armed to 0
	// Every CTA polls all owners' moments, so they sit right behind a, contiguous, not
	// striding over the activation rows.
	constexpr i32 WS_OWNER_SLOTS = WS_ZEROED_END;          // a[128][64], then moments[128][4] (sentinel NaN)
	constexpr i32 WS_MOMENT_B = WS_OWNER_SLOTS + 128 * 68; // 128 owners: sum (alpha2 s1)^2
	constexpr i32 WS_INTERMEDIATE = WS_MOMENT_B + 128;      // 8 x 2048 words (bf16 [8][4096])
	constexpr i32 WS_EXPERT_OUT = WS_INTERMEDIATE + 8 * 2048;  // 8 x 4096 f32
	constexpr i32 WS_UNIT_SQUARES = WS_EXPERT_OUT + 8 * 4096;    // 8 x 256 per-unit sums of squares
	constexpr i32 WS_SENTINEL_END = WS_UNIT_SQUARES + 8 * 256;  // [WS_ZEROED_END, WS_SENTINEL_END) re-armed to 0xFFFFFFFF
	constexpr i32 WS_ROUTE_INFO = WS_SENTINEL_END;          // 32
	constexpr i32 WS_S1_UNPOOLED = WS_ROUTE_INFO + 32;      // 1024 f32: s1 of columns < 1024 (owners 0..15, for the unpool owners)
	constexpr i32 WS_PARITY_WORDS = WS_S1_UNPOOLED + 1024;
	constexpr i32 WS_EPOCH_PAD = 32;
	static_assert(WS_LOGITS % 32 == 0 && WS_OWNER_SLOTS % 32 == 0 && WS_INTERMEDIATE % 32 == 0 && WS_PARITY_WORDS % 32 == 0, "ws line alignment");

	// readiness counters (words of WS_COUNTERS, zero at launch). CounterError
	// takes the code of a spin that hit its bound (1 counter, 2 sentinel, 3
	// intermediate). Nothing reads it, see the operating model above. Words 2, 3, 7,
	// 9, 10 are free.
	enum
	{
		CounterQkv = 0,
		CounterAttention = 1,
		CounterRouter = 4,
		CounterRoute = 5,
		CounterPooler = 6,
		CounterUnpooler = 8,
		CounterQkvGate = 11,
		CounterError = 63
	};

	struct Params
	{
		const u8* weights_qkv;   // skinny GEMM qkv stream (12-bit)
		const int2* qkv_escapes; // skinny GEMM qkv escape table [QKV_GATE_BLOCKS][qkv_pitch]: (count, 0), ((row_local << 16) | k, BF16 bits)
		i32 qkv_pitch;
		u32 qkv_base4; // base exponent x 0x01010101
		const u8* weights_o;
		const f32* weights_router;
		const u8* weights_unpooler;
		const u8* weights_pooler;
		u32 pooler_base4; // 12-bit pooler, 2 tiles of 16 rows: 768 B per (32-row block, k-step); base exponent x 0x01010101
		const int4* pooler_escapes;
		const i32* pooler_esc_offsets; // pooler escape corrections per CTA: {row, k, f32 bits of w_true - w_dec, 0}
		const u8* expert_w13;
		const u8* expert_w2;
		const f32* scale_w13;
		const f32* scale_w2;
		const __nv_bfloat16* w_post_expert;
		const f32* w_pre_expert; // post-expert norm raw bf16 (1 + w in-kernel); pre-expert (1 + w) fp32
		const f32* alpha1;
		const f32* beta1;
		const f32* alpha2;
		const f32* beta2;
		const f32* w_pre_ffn;
		const f32* w_post_ffn;
		const f32* w_next;
		const f32* router_bias;
		const f32* inv_freq;
		const f32* stream;
		const __nv_bfloat16* x;
		u8* k_cache;
		u8* v_cache;
		const int64_t* cache_loc;
		const i32* page_table;
		const i32* seq_lens;
		const f32* k_scale;
		const f32* v_scale;
		const i32* local_start;
		__nv_bfloat16* out_x;
		f32* out_stream;
		i32* out_ids;
		u32* workspace;
		i32 window, rope, page_size, runtime_zero; // runtime_zero: always 0, a value the compiler can't fold
		f32 sm_scale, qk_factor;
	};

	extern __shared__ __align__(1024) u8 smem[];

	namespace ptx = okc::ptx;
	namespace packed12_mma = okc::packed12_mma;
} // namespace sliding_decode_layer

// sliding_decode_layer_sync.cuh
// The sliding-layer kernel's synchronization: ring and partial-buffer
// mbarriers, counters and the signal ring, sentinel polls,
// reductions over the consumer warps.

namespace sliding_decode_layer
{
	__device__ __forceinline__ uint64_t* RingFullBar(i32 slot)
	{
		return reinterpret_cast<uint64_t*>(smem + SMEM_BARRIERS) + slot;
	}
	__device__ __forceinline__ uint64_t* RingEmptyBar(i32 slot)
	{
		return reinterpret_cast<uint64_t*>(smem + SMEM_BARRIERS) + RING_SLOTS + slot;
	}
	__device__ __forceinline__ uint64_t* KvTileBar()
	{
		return reinterpret_cast<uint64_t*>(smem + SMEM_BARRIERS) + 2 * RING_SLOTS;
	}
	constexpr i32 PARTIAL_BUFS = 4; // pooler and expert partial buffers (consumers -> epilogue warp)
	__device__ __forceinline__ uint64_t* ExpertFullBar(i32 buffer)
	{
		return reinterpret_cast<uint64_t*>(smem + SMEM_BARRIERS) + 2 * RING_SLOTS + 1 + buffer;
	}
	__device__ __forceinline__ uint64_t* ExpertEmptyBar(i32 buffer)
	{
		return reinterpret_cast<uint64_t*>(smem + SMEM_BARRIERS) + 2 * RING_SLOTS + 1 + PARTIAL_BUFS + buffer;
	}
	__device__ __forceinline__ u8* RingSlot(i32 i)
	{
		return smem + SMEM_RING + (i % RING_SLOTS) * SLOT_BYTES;
	}
	__device__ __forceinline__ uint64_t* PoolerFullBar(i32 buffer)
	{
		return reinterpret_cast<uint64_t*>(smem + SMEM_BARRIERS) + 2 * RING_SLOTS + 1 + 2 * PARTIAL_BUFS + buffer;
	}
	__device__ __forceinline__ uint64_t* PoolerEmptyBar(i32 buffer)
	{
		return reinterpret_cast<uint64_t*>(smem + SMEM_BARRIERS) + 2 * RING_SLOTS + 1 + 3 * PARTIAL_BUFS + buffer;
	}
	// the consumers' release of ring item ring_pos: its smem reads are ordered before the producer's next load into the slot
	__device__ __forceinline__ void ReleaseSlot(i32 ring_pos, i32 lane)
	{
		ptx::FenceProxyAsync();
		__syncwarp();
		if (lane == 0)
		{
			ptx::MbarArrive(RingEmptyBar(ring_pos % RING_SLOTS));
		}
	}
	__device__ __forceinline__ void MbarWait(uint64_t* barrier, u32 phase)
	{
		ptx::MbarWaitSpin(ptx::SharedAddress(barrier), phase);
	}
	__device__ __forceinline__ void WaitSlotFull(i32 ring_pos)
	{
		MbarWait(RingFullBar(ring_pos % RING_SLOTS), (ring_pos / RING_SLOTS) & 1);
	}
	__device__ __forceinline__ void SetCritical(u32 critical)
	{
		if (threadIdx.x == 0)
		{
			*reinterpret_cast<volatile u32*>(smem + SMEM_CRITICAL) = critical;
		}
	}
	// generic-pointer forms of the core wrappers (shared operands converted
	// here, global words of any type)
	__device__ __forceinline__ void BulkLoad(void* dst, const void* src, u32 bytes, uint64_t* barrier, uint64_t policy)
	{
		ptx::BulkLoadHint(ptx::SharedAddress(dst), src, bytes, ptx::SharedAddress(barrier), policy);
	}
	__device__ __forceinline__ void CpAsync16(void* dst, const void* src, i32 bytes = 16)
	{
		ptx::CpAsync16(ptx::SharedAddress(dst), src, bytes);
	}
	// relaxed (strong) loads / stores, for sentinel polling
	__device__ __forceinline__ uint4 LoadRelaxedV4(const void* address)
	{
		return ptx::LoadRelaxed(static_cast<const uint4*>(address));
	}
	__device__ __forceinline__ void StoreWord(void* address, u32 value)
	{
		ptx::StoreRelaxed(static_cast<u32*>(address), value);
	}
	constexpr u32 SENTINEL = 0xFFFFFFFFu;
	// A signal: fence.proxy.async + a relaxed add. It has the same memory
	// barrier as a release, without ptxas's error barriers. ptxas lowers
	// red.release.gpu to MEMBAR.ALL.GPU; ERRBAR; CGAERRBAR; REDG.STRONG.GPU and
	// this form to MEMBAR.ALL.GPU; FENCE.VIEW.ASYNC.S; REDG.STRONG.GPU. The
	// error barriers only make a fault visible at that point, and under the
	// weight stream take about as long again as the rest.
	//
	// PTX does not promise this order and does not define a proxy fence as a
	// release: the form relies on this ptxas's lowering, and another ptxas could
	// break it silently. The helper warp's signal also has to publish other warps'
	// earlier red.adds and plain stores, with only an mbarrier or a shared-memory
	// flag between them and it, so it relies on that MEMBAR covering the SM's
	// earlier writes, not only its own warp's. PTX does not promise that either.
	// Checked on this ptxas: relaxed adds with no barrier at all fail the
	// correctness checks on each of 3 routers, with a worst difference of 0.5-0.875
	// over repeated calls. This form passes 5000 repeated calls per router, at about
	// 2e-3, and 3000 calls per delay injected at 16 sites.
	__device__ __forceinline__ void AddRelease(u32* counter)
	{
		asm volatile("fence.proxy.async;\n\tred.relaxed.gpu.global.add.u32 [%0], %1;" ::"l"(counter), "r"(1u) : "memory");
	}
	// AddRelease's barrier alone: the warp's red.adds before it are ordered
	// before its next signal
	__device__ __forceinline__ void WriteBarrier()
	{
		asm volatile("fence.proxy.async;" ::: "memory");
	}
	__device__ __forceinline__ f32 WarpSum(f32 value)
	{
#pragma unroll
		for (i32 offset = 16; offset; offset >>= 1)
		{
			value += __shfl_xor_sync(0xffffffffu, value, offset);
		}
		return value;
	}
	__device__ __forceinline__ void MmaBf16(f32 (&acc)[4], const uint4& a, u32 b0, u32 b1)
	{
		ptx::MmaBf16(acc, a.x, a.y, a.z, a.w, b0, b1);
	}
	__device__ __forceinline__ void StageRange(i32 count, i32 cta, i32& begin, i32& end)
	{
		begin = (count * cta) / GRID_CTAS;
		end = (count * (cta + 1)) / GRID_CTAS;
	}
	// expert unit k of this CTA's range from first -> (expert slot, unit)
	__device__ __forceinline__ void MapExpertUnit(i32 first, i32 k, i32 units_log2, i32& expert, i32& unit)
	{
		const i32 j = first + k;
		expert = j >> units_log2;
		unit = j & ((1 << units_log2) - 1);
	}

	// These spins are bounded: one past its bound writes *err (never read, see
	// the operating model) and goes on with what it has, a wrong result with
	// nothing reported. They do not stop a hang: other waits have no bound (same
	// place), so a lost CTA can still hang the launch.
	//
	// batched sentinel polls: COUNT independent loads in flight,
	// re-load only the ones still unwritten
	template<i32 COUNT>
	__device__ __forceinline__ void PollSentinels(f32 (&values)[COUNT], const f32* const (&pointers)[COUNT], const bool (&active)[COUNT], u32* err)
	{
		u32 words[COUNT];
#pragma unroll
		for (i32 i = 0; i < COUNT; ++i)
		{
			words[i] = active[i] ? ptx::LoadRelaxedUntyped(pointers[i]) : 0u;
		}
		u32 polls = 0;
		for (;;)
		{
			bool pending = false;
#pragma unroll
			for (i32 i = 0; i < COUNT; ++i)
			{
				pending |= (words[i] == SENTINEL);
			}
			if (!pending)
			{
				break;
			}
			if (++polls > (1u << 22))
			{
				atomicExch(err, 2u);
				break;
			}
#pragma unroll
			for (i32 i = 0; i < COUNT; ++i)
			{
				if (words[i] == SENTINEL)
				{
					words[i] = ptx::LoadRelaxedUntyped(pointers[i]);
				}
			}
		}
#pragma unroll
		for (i32 i = 0; i < COUNT; ++i)
		{
			values[i] = __uint_as_float(words[i]);
		}
	}
	// poll a sentinel-armed f32 until written
	__device__ __forceinline__ f32 PollSentinel(const f32* address, u32* err)
	{
		u32 polls = 0, word;
		while ((word = ptx::LoadRelaxedUntyped(address)) == SENTINEL)
		{
			if (++polls > (1u << 22))
			{
				atomicExch(err, 2u);
				break;
			}
		}
		return __uint_as_float(word);
	}
	__device__ __forceinline__ void SpinCounterInline(const u32* counter, u32 target, u32* err)
	{
		u32 polls = 0;
		while (ptx::LoadAcquire(counter) < target)
		{
			if (++polls > (1u << 23))
			{
				atomicExch(err, 1u);
				break;
			}
			if (polls > 256)
			{ // back off once the wait is no longer short
				__nanosleep(20);
			}
		}
	}
	__device__ __noinline__ void SpinUntilCounterReaches(const u32* counter, u32 target, u32* err)
	{
		SpinCounterInline(counter, target, err);
	}
	__device__ __forceinline__ void ConsumersWait(const u32* counter, u32 target, u32* err)
	{
		if (threadIdx.x == 0)
		{
			SpinCounterInline(counter, target, err);
		}
		ptx::NamedBarrierSync<1, 256>();
	}
	// consumers hand each release to the helper warp through a ring of 8 mbarriers (one arrival per consumer warp),
	// so no consumer warp stalls while the CTA's prior writes drain.
	__device__ __forceinline__ uint64_t* SignalBar(i32 j)
	{
		return reinterpret_cast<uint64_t*>(smem + SMEM_SIGNAL_RING + 64) + (j & 7);
	}
	__device__ __forceinline__ void SignalCounter(u32* counter, i32& signal)
	{
		if (threadIdx.x == 0)
		{
			reinterpret_cast<unsigned long long*>(smem + SMEM_SIGNAL_RING)[signal & 7] = (unsigned long long)counter;
		}
		__syncwarp();
		if ((threadIdx.x & 31) == 0)
		{
			ptx::MbarArrive(SignalBar(signal));
		}
		++signal;
	}
	// helper warp: drain the signal ring until the end marker (null pointer)
	__device__ __noinline__ void ConsumerReleaseSignallerLoop()
	{
		const i32 lane = threadIdx.x & 31;
#pragma unroll 1
		for (i32 j = 0;; ++j)
		{
			MbarWait(SignalBar(j), (j >> 3) & 1);
			u32* counter = reinterpret_cast<u32*>(reinterpret_cast<volatile unsigned long long*>(smem + SMEM_SIGNAL_RING)[j & 7]);
			if (!counter)
			{
				break;
			}
			if (lane == 0)
			{
				AddRelease(counter);
				*reinterpret_cast<volatile u32*>(smem + SMEM_QUIET) = 0u;
			}
			__syncwarp();
		}
	}
	// sum of value over the 256 consumer threads (all must call)
	__device__ __forceinline__ f32 ConsumerSum(f32 value)
	{
		f32* scratch = reinterpret_cast<f32*>(smem + SMEM_SCRATCH);
		value = WarpSum(value);
		ptx::NamedBarrierSync<1, 256>();
		if ((threadIdx.x & 31) == 0)
		{
			scratch[threadIdx.x >> 5] = value;
		}
		ptx::NamedBarrierSync<1, 256>();
		f32 sum = 0.f;
#pragma unroll
		for (i32 i = 0; i < CONSUMER_WARPS; ++i)
		{
			sum += scratch[i];
		}
		return sum;
	}
	// sum of values over warps < WARPS (the rest pass anything): every consumer
	// thread gets it, one CTA barrier for four values. No barrier after the
	// reads: the next reduction must not store over slots a late warp still
	// reads, hence FIRST.
	template<i32 WARPS, i32 FIRST = 0>
	__device__ __forceinline__ float4 ConsumerSum4(float4 values)
	{
		float4* scratch = reinterpret_cast<float4*>(smem + SMEM_SCRATCH);
		if (threadIdx.x < WARPS * 32)
		{
			values.x = WarpSum(values.x);
			values.y = WarpSum(values.y);
			values.z = WarpSum(values.z);
			values.w = WarpSum(values.w);
			if ((threadIdx.x & 31) == 0)
			{
				scratch[FIRST + (threadIdx.x >> 5)] = values;
			}
		}
		ptx::NamedBarrierSync<1, 256>();
		float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
		for (i32 i = 0; i < WARPS; ++i)
		{
			const float4 warp_values = scratch[FIRST + i];
			sum.x += warp_values.x;
			sum.y += warp_values.y;
			sum.z += warp_values.z;
			sum.w += warp_values.w;
		}
		return sum;
	}
} // namespace sliding_decode_layer

// sliding_decode_layer_attention_tile.cuh
// The sliding-layer kernel's attention: one 64-key tile per attention CTA, and
// its K/V gather. S = Q K^T and O = P V on mma.sync from FP16 operands (K and V
// widened from E4M3 in registers), FP32 accumulators, block diagonal over the 2
// KV heads.

namespace sliding_decode_layer
{
	// Attention
	__device__ __forceinline__ void Rope8(f32* x, f32 pos, const f32* inv_freq)
	{
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float2 cs = attention::RopeCosSin(pos, inv_freq[i]);
			const f32 x0 = x[2 * i], x1 = x[2 * i + 1];
			x[2 * i] = x0 * cs.x - x1 * cs.y;
			x[2 * i + 1] = x0 * cs.y + x1 * cs.x;
		}
	}
	// One 64-key tile (newest first: tile t covers positions E-64(t+1) ..
	// E-64t-1), all 16 q heads, run by consumer warps 1, 2, 5, 6 (tile warps
	// 0-3): they sit on SMSPs 1 and 2, whose instruction caches the helper and
	// KV warps warmed with a dry pass at kernel start (a cold tile's math runs
	// about 3x slower). K/V rows were gathered into SMEM_KV_TILE
	// by the KV warp.
	//
	// every scalar / pointer the sliding tile needs, loaded by the caller
	// before the CounterQkv wait and passed by value: a `const Params&` field
	// read inside a noinline function is a generic LD into param space, and
	// each dependent chase (params.k_scale -> *k_scale, params.inv_freq ->
	// values, params.cache_loc -> row -> store) is a serialized L2/DRAM round
	// trip on the critical path
	struct TileConstants
	{
		f32 k_scale, v_scale, softmax_scale;
		float4 inv_freq;
		u8* k_dest;
		u8* v_dest;
		i32 rope;
	};
	__device__ __forceinline__ void TileSync()
	{
		ptx::NamedBarrierSync<2, 128>();
	}
	__device__ __noinline__ void AttentionTile(const TileConstants consts, const f32* qkv, f32* o_acc, f32* l_acc, i32 seq_len, i32 window_lo, bool dry)
	{ // dry: the same code, branching around its waits, global loads, stores and barriers (i-cache warm-up)
		const i32 consumer_warp = threadIdx.x >> 5;
		const i32 tile_tid = dry ? (threadIdx.x & 127) : ((((consumer_warp >> 2) << 1) | ((consumer_warp & 3) - 1)) << 5) + (threadIdx.x & 31);
		const i32 lane = tile_tid & 31, tile_warp = tile_tid >> 5, group = lane >> 2, quad = lane & 3;
		const i32 tile = blockIdx.x;
		const i32 end_pos = seq_len + 1;
		const f32 k_scale = consts.k_scale, v_scale = consts.v_scale;
		{
			// q: rmsnorm (+ RoPE) -> f16 [16][64]
			f32 x[8];
			const float4 zero4 = make_float4(0.f, 0.f, 0.f, 0.f);
			const float4 q_part0 = dry ? zero4 : __ldcg(reinterpret_cast<const float4*>(qkv + (tile_tid >> 3) * 64 + (tile_tid & 7) * 8));
			const float4 q_part1 = dry ? zero4 : __ldcg(reinterpret_cast<const float4*>(qkv + (tile_tid >> 3) * 64 + (tile_tid & 7) * 8 + 4));
			x[0] = q_part0.x;
			x[1] = q_part0.y;
			x[2] = q_part0.z;
			x[3] = q_part0.w;
			x[4] = q_part1.x;
			x[5] = q_part1.y;
			x[6] = q_part1.z;
			x[7] = q_part1.w;
			const f32 q_inv_rms = attention::RmsScale8(x);
#pragma unroll
			for (i32 i = 0; i < 8; ++i)
			{
				x[i] *= q_inv_rms;
			}
			f32 inv_freq[4];
			if (consts.rope)
			{
				inv_freq[0] = consts.inv_freq.x;
				inv_freq[1] = consts.inv_freq.y;
				inv_freq[2] = consts.inv_freq.z;
				inv_freq[3] = consts.inv_freq.w;
				Rope8(x, (f32)seq_len, inv_freq);
			}
			uint4 packed_q;
			packed_q.x = ptx::PackF16(x[0], x[1]);
			packed_q.y = ptx::PackF16(x[2], x[3]);
			packed_q.z = ptx::PackF16(x[4], x[5]);
			packed_q.w = ptx::PackF16(x[6], x[7]);
			if (!dry)
			{
				*reinterpret_cast<uint4*>(smem + SMEM_ATTENTION_Q + (tile_tid >> 3) * 128 + (tile_tid & 7) * 16) = packed_q;
			}
			// the new token (tile 0, tile_warp 3): k = rmsnorm (+ RoPE) / k_scale, v / v_scale -> e4m3; cache + smem row 63
			if ((tile == 0 || dry) && tile_warp == (dry ? 2 : 3))
			{
				const i32 kind = lane >> 4, head = (lane >> 3) & 1, part = lane & 7;
				const f32* src = qkv + 1024 + kind * 128 + head * 64 + part * 8;
				const float4 kv_part0 = dry ? make_float4(0.f, 0.f, 0.f, 0.f) : __ldcg(reinterpret_cast<const float4*>(src));
				const float4 kv_part1 = dry ? make_float4(0.f, 0.f, 0.f, 0.f) : __ldcg(reinterpret_cast<const float4*>(src + 4));
				x[0] = kv_part0.x;
				x[1] = kv_part0.y;
				x[2] = kv_part0.z;
				x[3] = kv_part0.w;
				x[4] = kv_part1.x;
				x[5] = kv_part1.y;
				x[6] = kv_part1.z;
				x[7] = kv_part1.w;
				f32 sum_sq = 0.f;
#pragma unroll
				for (i32 i = 0; i < 8; ++i)
				{
					sum_sq += x[i] * x[i];
				}
				sum_sq = ptx::OctSum(sum_sq);
				f32 divisor = v_scale;
				if (kind == 0)
				{
					const f32 kv_inv_rms = rsqrtf(sum_sq * (1.f / 64.f) + 1e-5f);
#pragma unroll
					for (i32 i = 0; i < 8; ++i)
					{
						x[i] *= kv_inv_rms;
					}
					if (consts.rope)
					{
						Rope8(x, (f32)seq_len, inv_freq);
					}
					divisor = k_scale;
				}
#pragma unroll
				for (i32 i = 0; i < 8; ++i)
				{
					x[i] = __fdiv_rn(x[i], divisor);
				}
				const uint2 packed_kv = attention::PackE4m3x8(x);
				if (!dry)
				{
					attention::StoreNewKv(packed_kv, kind ? consts.v_dest : consts.k_dest, 0, head, part, smem + SMEM_KV_TILE + kind * 8192, 63);
				}
			}
		}
		if (tile_tid == 0 && !dry)
		{
			MbarWait(KvTileBar(), 0);
		}
		if (!dry)
		{
			TileSync();
		}
		f32 output[32];
		{
			u32 q_low[4][2], q_high[4][2];
			attention::LoadQFragments(smem + SMEM_ATTENTION_Q, group, quad, q_low, q_high);
			const f32 softmax_scale = consts.softmax_scale;
#pragma unroll
			for (i32 i = 0; i < 32; ++i)
			{
				output[i] = 0.f;
			}
			const i32 warp_row = 16 * tile_warp;
			const u32 k_tile = ptx::SharedAddress(smem + SMEM_KV_TILE), v_tile = k_tile + 8192;
			const i32 tile_base = end_pos - 64 * (tile + 1);
			f32 scores[2][4];
#pragma unroll
			for (i32 i = 0; i < 2; ++i)
			{
				scores[i][0] = scores[i][1] = scores[i][2] = scores[i][3] = 0.f;
				u32 k_frags[8];
				const i32 row = warp_row + 8 * i + (lane & 7), matrix = lane >> 3;
				ptx::LdMatrixX4(k_frags, k_tile + row * 128 + ((matrix ^ (row & 7)) << 4));
				ptx::LdMatrixX4(k_frags + 4, k_tile + row * 128 + (((4 + matrix) ^ (row & 7)) << 4));
#pragma unroll
				for (i32 k_chunk = 0; k_chunk < 8; ++k_chunk)
				{
					u32 b0, b1;
					ptx::E4m3x4ToF16(k_frags[k_chunk], b0, b1);
					if (k_chunk < 4)
					{
						ptx::MmaF16(scores[i], q_low[k_chunk][0], 0u, q_low[k_chunk][1], 0u, b0, b1);
					}
					else
					{
						ptx::MmaF16(scores[i], 0u, q_high[k_chunk - 4][0], 0u, q_high[k_chunk - 4][1], b0, b1);
					}
				}
			}
			if (tile_base + warp_row < window_lo)
			{
#pragma unroll
				for (i32 i = 0; i < 2; ++i)
#pragma unroll
					for (i32 j = 0; j < 4; ++j)
					{
						if (tile_base + warp_row + 8 * i + 2 * quad + (j & 1) < window_lo)
						{
							scores[i][j] = -INFINITY;
						}
					}
			}
			f32 warp_max0 = fmaxf(fmaxf(scores[0][0], scores[0][1]), fmaxf(scores[1][0], scores[1][1])) * softmax_scale;
			f32 warp_max1 = fmaxf(fmaxf(scores[0][2], scores[0][3]), fmaxf(scores[1][2], scores[1][3])) * softmax_scale;
			warp_max0 = fmaxf(warp_max0, __shfl_xor_sync(0xffffffffu, warp_max0, 1));
			warp_max0 = fmaxf(warp_max0, __shfl_xor_sync(0xffffffffu, warp_max0, 2));
			warp_max1 = fmaxf(warp_max1, __shfl_xor_sync(0xffffffffu, warp_max1, 1));
			warp_max1 = fmaxf(warp_max1, __shfl_xor_sync(0xffffffffu, warp_max1, 2));
			const f32 max0 = fmaxf(-1e30f, warp_max0), max1 = fmaxf(-1e30f, warp_max1);
			f32 probs[2][4];
#pragma unroll
			for (i32 i = 0; i < 2; ++i)
			{
				probs[i][0] = ptx::Ex2(fmaf(scores[i][0], softmax_scale, -max0));
				probs[i][1] = ptx::Ex2(fmaf(scores[i][1], softmax_scale, -max0));
				probs[i][2] = ptx::Ex2(fmaf(scores[i][2], softmax_scale, -max1));
				probs[i][3] = ptx::Ex2(fmaf(scores[i][3], softmax_scale, -max1));
			}
			f32 sum0 = (probs[0][0] + probs[0][1]) + (probs[1][0] + probs[1][1]);
			f32 sum1 = (probs[0][2] + probs[0][3]) + (probs[1][2] + probs[1][3]);
			const u32 pa0 = ptx::PackF16(probs[0][0], probs[0][1]), pa2 = ptx::PackF16(probs[1][0], probs[1][1]);
			const u32 pb1 = ptx::PackF16(probs[0][2], probs[0][3]), pb3 = ptx::PackF16(probs[1][2], probs[1][3]);
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				u32 v_words[4];
				const i32 matrix = lane >> 3;
				const i32 row = warp_row + 8 * (matrix & 1) + (lane & 7), v_chunk = j + 4 * (matrix >> 1);
				ptx::LdMatrixX4Trans(v_words, v_tile + row * 128 + ((v_chunk ^ (row & 7)) << 4));
				const u32 permuted0 = ptx::Permute(v_words[0], 0x3120), permuted1 = ptx::Permute(v_words[1], 0x3120), permuted2 = ptx::Permute(v_words[2], 0x3120),
						  permuted3 = ptx::Permute(v_words[3], 0x3120);
				u32 e0b0, o0b0, e0b1, o0b1, e1b0, o1b0, e1b1, o1b1;
				ptx::E4m3x4ToF16(permuted0, e0b0, o0b0);
				ptx::E4m3x4ToF16(permuted1, e0b1, o0b1);
				ptx::E4m3x4ToF16(permuted2, e1b0, o1b0);
				ptx::E4m3x4ToF16(permuted3, e1b1, o1b1);
				ptx::MmaF16(output + 8 * j, pa0, 0u, pa2, 0u, e0b0, e0b1);
				ptx::MmaF16(output + 8 * j, 0u, pb1, 0u, pb3, e1b0, e1b1);
				ptx::MmaF16(output + 8 * j + 4, pa0, 0u, pa2, 0u, o0b0, o0b1);
				ptx::MmaF16(output + 8 * j + 4, 0u, pb1, 0u, pb3, o1b0, o1b1);
			}
			// CTA merge in the absolute frame (x 2^max, max clamped to 126:
			// QK-norm bounds the logits)
			sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
			sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
			sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
			sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
			const f32 frame0 = ptx::Ex2(fminf(max0, 126.f)), frame1 = ptx::Ex2(fminf(max1, 126.f));
			f32* merge = reinterpret_cast<f32*>(smem + SMEM_MERGE) + tile_warp * 1024;
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				if (dry)
				{
					break;
				}
				*reinterpret_cast<float4*>(merge + group * 64 + 16 * j + 4 * quad) =
					make_float4(output[8 * j] * frame0, output[8 * j + 4] * frame0, output[8 * j + 1] * frame0, output[8 * j + 5] * frame0);
				*reinterpret_cast<float4*>(merge + (8 + group) * 64 + 16 * j + 4 * quad) =
					make_float4(output[8 * j + 2] * frame1, output[8 * j + 6] * frame1, output[8 * j + 3] * frame1, output[8 * j + 7] * frame1);
			}
			if (quad == 0 && !dry)
			{
				f32* l_sums = reinterpret_cast<f32*>(smem + SMEM_MERGE) + 4096 + tile_warp * 16;
				l_sums[group] = sum0 * frame0;
				l_sums[8 + group] = sum1 * frame1;
			}
		}
		if (!dry)
		{
			TileSync();
		}
		{
			const i32 row = tile_tid >> 3, part = tile_tid & 7;
			const f32* merge = reinterpret_cast<const f32*>(smem + SMEM_MERGE);
			float4 merged0 = *reinterpret_cast<const float4*>(merge + row * 64 + part * 8);
			float4 merged1 = *reinterpret_cast<const float4*>(merge + row * 64 + part * 8 + 4);
#pragma unroll
			for (i32 peer_warp = 1; peer_warp < 4; ++peer_warp)
			{
				const float4 peer0 = *reinterpret_cast<const float4*>(merge + peer_warp * 1024 + row * 64 + part * 8);
				const float4 peer1 = *reinterpret_cast<const float4*>(merge + peer_warp * 1024 + row * 64 + part * 8 + 4);
				merged0.x += peer0.x;
				merged0.y += peer0.y;
				merged0.z += peer0.z;
				merged0.w += peer0.w;
				merged1.x += peer1.x;
				merged1.y += peer1.y;
				merged1.z += peer1.z;
				merged1.w += peer1.w;
			}
			f32* o_dest = o_acc + row * 64 + part * 8;
			if (!dry)
			{
				ptx::RedAdd(o_dest, make_float4(merged0.x, merged0.y, merged0.z, merged0.w));
				ptx::RedAdd(o_dest + 4, make_float4(merged1.x, merged1.y, merged1.z, merged1.w));
			}
			if (part == 0 && !dry)
			{
				const f32* l_sums = merge + 4096;
				ptx::RedAdd(l_acc + row, l_sums[row] + l_sums[16 + row] + l_sums[32 + row] + l_sums[48 + row]);
			}
		}
	}

	// KV warp: gather this CTA's 64-key tile (rows before the window start
	// zero-filled, the new token skipped)
	__device__ __forceinline__ void GatherKvTile(const Params& params, i32 seq_len, i32 window_lo)
	{
		const i32 lane = threadIdx.x & 31;
		const i32 tile = blockIdx.x;
		const i32 end_pos = seq_len + 1;
		const i32 tile_base = end_pos - 64 * (tile + 1);
#pragma unroll 1
		for (i32 i = 0; i < 2; ++i)
		{
			const i32 tile_row = lane + 32 * i;
			const i32 pos = tile_base + tile_row;
			if (pos == seq_len)
			{
				continue;
			}
			const bool in_window = pos >= window_lo && pos < seq_len;
			const long long cache_row = in_window ? (long long)params.page_table[pos / params.page_size] * params.page_size + pos % params.page_size : 0;
			const u8* k_source = params.k_cache + cache_row * 128;
			const u8* v_source = params.v_cache + cache_row * 128;
#pragma unroll
			for (i32 chunk = 0; chunk < 8; ++chunk)
			{
				u8* dst = smem + SMEM_KV_TILE + tile_row * 128 + ((chunk ^ (tile_row & 7)) << 4);
				CpAsync16(dst, k_source + chunk * 16, in_window ? 16 : 0);
				CpAsync16(dst + 8192, v_source + chunk * 16, in_window ? 16 : 0);
			}
		}
		ptx::CpAsyncCommit();
	}
} // namespace sliding_decode_layer

#include <cuda_runtime.h>
'''
    + _CORE_LAUNCH_H
    + r'''// sliding_decode_layer_ring_consumers.cuh
// The sliding-layer kernel's weight stream: the consumers' item loops per
// stage, the epilogue warp's partial reductions, the producer warp and its item
// sequence.

namespace sliding_decode_layer
{
	// NVFP4 units: 16 rows x 4096 K = 36,864 B as 16 stage chunks of 256 K x
	// 2304 B (2048 B code words, the bit layout ptx::DecodeE2m1 reads, + 256 B
	// raw E4M3 block scales). The E2M1 codes decode to BF16 in registers and
	// multiply by their block scale, then mma.sync. ptx::ScalePair's fast path
	// is exact for scale bytes 0x08..0x7E only: prepare() checks that every
	// byte is in that range, else this kernel does not run.
	constexpr i32 EXPERT_CHUNK_BYTES = 2304;
	// one unit, warp cw's 512-wide K slice (stage chunks 2cw, 2cw+1), one n-tile; B fragments from smem b_source (bf16 [4096])
	__device__ __forceinline__ void ComputeExpertUnit(const u8* slot, const u8* b_source, i32 cw, i32 lane, u32 scale_mul, f32 (&acc)[4])
	{
		f32 frag_acc[4][4];
#pragma unroll
		for (i32 j = 0; j < 4; ++j)
		{
			frag_acc[j][0] = frag_acc[j][1] = frag_acc[j][2] = frag_acc[j][3] = 0.f;
		}
		const u8* code_bytes = slot + 2 * cw * EXPERT_CHUNK_BYTES + lane * 16;
		const uint2 scale0 = *reinterpret_cast<const uint2*>(slot + 2 * cw * EXPERT_CHUNK_BYTES + 2048 + lane * 8);
		const uint2 scale1 = *reinterpret_cast<const uint2*>(slot + (2 * cw + 1) * EXPERT_CHUNK_BYTES + 2048 + lane * 8);
		const u8* b_values = b_source + (cw * 512 + (lane & 3) * 16) * 2;
		uint4 next_codes = *reinterpret_cast<const uint4*>(code_bytes);
#pragma unroll
		for (i32 chunk = 0; chunk < 8; ++chunk)
		{
			const uint4 codes = next_codes;
			if (chunk < 7)
			{
				next_codes = *reinterpret_cast<const uint4*>(code_bytes + ((chunk + 1) >> 2) * EXPERT_CHUNK_BYTES + ((chunk + 1) & 3) * 512);
			}
			const uint4 b0 = *reinterpret_cast<const uint4*>(b_values + chunk * 128);
			const uint4 b1 = *reinterpret_cast<const uint4*>(b_values + chunk * 128 + 16);
			const u32 b_words[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
			const u32 scale_word = chunk < 2 ? scale0.x : chunk < 4 ? scale0.y : chunk < 6 ? scale1.x : scale1.y;
			const u32 scale_pair = ptx::ScalePair<false>(scale_word, (u32)(chunk & 1) * 2u, scale_mul);
			const u32 code_words[4] = { codes.x, codes.y, codes.z, codes.w };
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				u32 r0, r1, r2, r3;
				ptx::DecodeE2m1(code_words[j], r0, r1, r2, r3);
				ptx::MmaBf16(frag_acc[j], ptx::MulBf16x2Low(r0, scale_pair), ptx::MulBf16x2High(r1, scale_pair), ptx::MulBf16x2Low(r2, scale_pair),
					ptx::MulBf16x2High(r3, scale_pair), b_words[2 * j], b_words[2 * j + 1]);
			}
		}
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			acc[i] = (frag_acc[0][i] + frag_acc[1][i]) + (frag_acc[2][i] + frag_acc[3][i]);
		}
	}

	// The stage loop of dense 64 x 256 bf16 items [begin, end), row-block-major
	// over k_steps k-steps, T = 1 (the unpooler); item j's activation slice at
	// SMEM_ACTIVATIONS + j * 256 (bf16 elements); red-all of every row-block
	// segment into out. Returns the next ring index.
	__device__ __noinline__ i32 ConsumeDenseGemmUnits(i32 ring_pos, i32 k_steps, i32 begin, i32 end, f32* out)
	{
		SetCritical(0u);
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		const i32 group = lane >> 2, quad = lane & 3;
		f32 acc[4] = { 0.f, 0.f, 0.f, 0.f };
		const i32 k_half = (warp >> 2) * 8;
		// incremental (row_block, k_step): no runtime division in the loop
		i32 row_block = begin / k_steps, k_step = begin - (begin / k_steps) * k_steps;
		u32 act_offset = SMEM_ACTIVATIONS;
#pragma unroll 1
		for (i32 item = begin; item < end; ++item, ++ring_pos)
		{
			WaitSlotFull(ring_pos);
			const u8* weights = RingSlot(ring_pos) + (warp & 3) * 8192 + lane * 16;
			const __nv_bfloat16* activation = reinterpret_cast<const __nv_bfloat16*>(smem + act_offset) + 2 * quad;
#pragma unroll
			for (i32 k_frag = 0; k_frag < 8; ++k_frag)
			{
				const uint4 a = *reinterpret_cast<const uint4*>(weights + (k_half + k_frag) * 512);
				const u32 b0 = *reinterpret_cast<const u32*>(activation + (k_half + k_frag) * 16);
				const u32 b1 = *reinterpret_cast<const u32*>(activation + (k_half + k_frag) * 16 + 8);
				MmaBf16(acc, a, b0, b1);
			}
			ReleaseSlot(ring_pos, lane);
			if (item + 1 == end || k_step + 1 == k_steps)
			{
				if (quad == 0)
				{
					f32* row_out = out + row_block * 64 + (warp & 3) * 16 + group;
					ptx::RedAdd(row_out, acc[0]);
					ptx::RedAdd(row_out + 8, acc[2]);
				}
				acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
			}
			// advance (row_block, k_step) and the activation pointer
			if (++k_step == k_steps)
			{
				k_step = 0;
				++row_block;
			}
			act_offset += 512u;
		}
		SetCritical(1u);
		return ring_pos;
	}
	// q/k/v + gate, 12-bit (T = 1): items [begin, end) block-major (item =
	// block * QKV_STAGES + stage: rows 24 block.., K 512 stage..); x (bf16
	// [8192]) in SMEM_STAGED_X. Warp w takes 64-k unit w of the item: 3
	// tile-units (8 rows each) as mma B operands, x replicated in all 16 A
	// rows, so lane (group, quad) holds rows 2 quad, 2 quad + 1 of every tile.
	// One tile's code three times, not unrolled: the first pass runs from a
	// cold i-cache (each 128 B line fetched holds the DRAM idle behind it), and
	// with the accumulators rotated it is no slower warm. One red.v2 per (tile,
	// row pair) per block segment (groups < 3: tile = group).
	__device__ __noinline__ i32 ConsumePackedQkvStages(i32 ring_pos, i32 begin, i32 end, f32* out, u32 base4)
	{
		SetCritical(0u);
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		const i32 group = lane >> 2, quad = lane & 3;
		const __nv_bfloat16* x_warp = reinterpret_cast<const __nv_bfloat16*>(smem + SMEM_STAGED_X) + warp * 64 + 2 * quad;
		// acc: the tile being accumulated (words 2, 3 repeat 0, 1 and are never read); b, c: the other two
		f32 acc[4] = { 0.f, 0.f, 0.f, 0.f };
		f32 b0 = 0.f, b1 = 0.f, c0 = 0.f, c1 = 0.f;
#pragma unroll 1
		for (i32 item = begin; item < end; ++item, ++ring_pos)
		{
			if (ring_pos == 0)
			{ // x's wait here, not ahead of the call: this function's first lines are fetched while x lands
				ptx::CpAsyncWait<0>();
				ptx::NamedBarrierSync<1, 256>();
			}
			WaitSlotFull(ring_pos);
			const u8* slot = RingSlot(ring_pos) + warp * 2304;
			const __nv_bfloat16* x_stage = x_warp + (item % QKV_STAGES) * 512;
			u32 x_frag_a[4], x_frag_b[4];
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				x_frag_a[j] = *reinterpret_cast<const u32*>(x_stage + 16 * j);
				x_frag_b[j] = *reinterpret_cast<const u32*>(x_stage + 16 * j + 8);
			}
#pragma unroll 1
			for (i32 tile = 0; tile < 3; ++tile)
			{
				const uint4 low_bytes = *reinterpret_cast<const uint4*>(slot + tile * 768 + lane * 16);
				const uint2 codes = *reinterpret_cast<const uint2*>(slot + tile * 768 + packed12_mma::CODE_OFFSET + lane * 8);
				u32 frags[8];
				packed12_mma::Decode8(low_bytes.x, low_bytes.y, codes.x, base4, frags);
				packed12_mma::Decode8(low_bytes.z, low_bytes.w, codes.y, base4, frags + 4);
#pragma unroll
				for (i32 j = 0; j < 4; ++j)
				{
					ptx::MmaBf16(acc, x_frag_a[j], x_frag_a[j], x_frag_b[j], x_frag_b[j], frags[2 * j], frags[2 * j + 1]);
				}
				const f32 saved0 = acc[0], saved1 = acc[1];
				acc[0] = b0;
				acc[1] = b1;
				b0 = c0;
				b1 = c1;
				c0 = saved0;
				c1 = saved1;
			}
			ReleaseSlot(ring_pos, lane);
			if (item + 1 == end || (item + 1) % QKV_STAGES == 0)
			{
				if (group < 3)
				{
					// three rotations later: acc = tile 0, b = tile 1, c = tile 2
					const f32 row_sum0 = group == 0 ? acc[0] : group == 1 ? b0 : c0;
					const f32 row_sum1 = group == 0 ? acc[1] : group == 1 ? b1 : c1;
					ptx::RedAdd(out + 24 * (item / QKV_STAGES) + 8 * group + 2 * quad, row_sum0, row_sum1);
				}
				acc[0] = acc[1] = acc[2] = acc[3] = 0.f;
				b0 = b1 = c0 = c1 = 0.f;
			}
		}
		SetCritical(1u);
		return ring_pos;
	}
	// o-proj for an owner CTA: 4 items = its row block, full K; result a[64]
	// into smem columns[0..63] (no red-all). The producer stays throttled
	// (SMEM_CRITICAL): 2 items in flight here slow the boundary that follows.
	__device__ __forceinline__ i32 ConsumeOProjItems(i32 ring_pos, i32 item_count)
	{
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		const i32 group = lane >> 2, quad = lane & 3;
		const __nv_bfloat16* o_input = reinterpret_cast<const __nv_bfloat16*>(smem + SMEM_O_INPUT);
		f32* columns = reinterpret_cast<f32*>(smem + SMEM_COLUMNS);
		f32 acc[4] = { 0.f, 0.f, 0.f, 0.f };
		const i32 k_half = (warp >> 2) * 8;
#pragma unroll 1
		for (i32 item = 0; item < item_count; ++item, ++ring_pos)
		{ // a loop, not unrolled: the first item runs from a cold i-cache under the stream, the others do not (owners: 4)
			WaitSlotFull(ring_pos);
			const u8* weights = RingSlot(ring_pos) + (warp & 3) * 8192 + lane * 16;
			const __nv_bfloat16* activation = o_input + item * 256 + 2 * quad;
#pragma unroll
			for (i32 k_frag = 0; k_frag < 8; ++k_frag)
			{
				const uint4 a = *reinterpret_cast<const uint4*>(weights + (k_half + k_frag) * 512);
				const u32 b0 = *reinterpret_cast<const u32*>(activation + (k_half + k_frag) * 16);
				const u32 b1 = *reinterpret_cast<const u32*>(activation + (k_half + k_frag) * 16 + 8);
				MmaBf16(acc, a, b0, b1);
			}
			ReleaseSlot(ring_pos, lane);
		}
		const i32 row = (warp & 3) * 16 + group;
		if (warp >= 4 && quad == 0)
		{
			columns[64 + row] = acc[0];
			columns[64 + row + 8] = acc[2];
		}
		ptx::NamedBarrierSync<1, 256>();
		if (warp < 4 && quad == 0)
		{
			columns[row] = acc[0] + columns[64 + row];
			columns[row + 8] = acc[2] + columns[64 + row + 8];
		}
		ptx::NamedBarrierSync<1, 256>();
		return ring_pos;
	}
	// 12-bit decode of one 8-weight A fragment: 8 low bytes (exponent bit 0 | 7
	// mantissa bits) + code word (byte j = code of weight j | code of weight j
	// + 4 << 4, code = sign << 3 | (exponent >> 1) - window base) -> bf16x2
	// registers. 12 ops as written: 8, then 4 PRMT.
	__device__ __forceinline__ void DecodePacked12(uint2 low_bytes, u32 codes, u32 base4, u32 (&frags)[4])
	{
		const u32 high_a = ptx::Lop3<0xEA>(codes << 4, 0x80808080u, (codes & 0x07070707u) + base4);   // e0..e3: s << 7 | e >> 1
		const u32 high_b = ptx::Lop3<0xEA>(codes, 0x80808080u, ((codes >> 4) & 0x07070707u) + base4); // e4..e7
		frags[0] = __byte_perm(low_bytes.x, high_a, 0x5140);
		frags[1] = __byte_perm(low_bytes.x, high_a, 0x7362);
		frags[2] = __byte_perm(low_bytes.y, high_b, 0x5140);
		frags[3] = __byte_perm(low_bytes.y, high_b, 0x7362);
	}
	// pooler, 12-bit (T = 1): items [begin, end) k-major (item = k_chunk * 128
	// + block: rows 32 block.., K 512 k_chunk..); warp w takes k-steps 4w..4w+3
	// of the item for both 16-row tiles; partials go to the epilogue warp,
	// which red.adds into out[row] (red-all); h16 slice in smem from k_offset
	__device__ __noinline__ i32 ConsumePackedPoolerUnits(i32 ring_pos, i32 begin, i32 end, const __nv_bfloat16* h16, i32 k_offset, u32 base4)
	{
		SetCritical(0u);
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
		const i32 quad = lane & 3;
#pragma unroll 1
		for (i32 item = begin; item < end; ++item, ++ring_pos)
		{
			const i32 k_chunk = item >> 7;
			WaitSlotFull(ring_pos);
			const u8* slot = RingSlot(ring_pos) + (4 * warp) * 768;
			const __nv_bfloat16* activation = h16 + (512 * k_chunk + 64 * warp - k_offset) + 2 * quad;
			f32 acc0[4] = { 0.f, 0.f, 0.f, 0.f }, acc1[4] = { 0.f, 0.f, 0.f, 0.f };
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				const uint4 low_bytes = *reinterpret_cast<const uint4*>(slot + j * 768 + lane * 16);
				const uint2 codes = *reinterpret_cast<const uint2*>(slot + j * 768 + 512 + lane * 8);
				const u32 b0 = *reinterpret_cast<const u32*>(activation + 16 * j);
				const u32 b1 = *reinterpret_cast<const u32*>(activation + 16 * j + 8);
				u32 frags0[4], frags1[4];
				DecodePacked12(make_uint2(low_bytes.x, low_bytes.y), codes.x, base4, frags0);
				DecodePacked12(make_uint2(low_bytes.z, low_bytes.w), codes.y, base4, frags1);
				MmaBf16(acc0, *reinterpret_cast<const uint4*>(frags0), b0, b1);
				MmaBf16(acc1, *reinterpret_cast<const uint4*>(frags1), b0, b1);
			}
			ReleaseSlot(ring_pos, lane);
			// every lane holds the 4 row sums of its group (all 8 mma columns
			// are equal at T = 1); lane (group, quad) offers row (quad >> 1) *
			// 16 + (quad & 1) * 8 + group
			const f32 partial = quad == 0 ? acc0[0] : quad == 1 ? acc0[2] : quad == 2 ? acc1[0] : acc1[2];
			// to the epilogue warp, which issues one red.v4 per 4 rows: 8 per
			// item, not 64 with the warp shuffles they would take here (the
			// stage would be consumer-bound)
			const i32 item_no = item - begin, buffer = item_no & (PARTIAL_BUFS - 1);
			if (item_no >= PARTIAL_BUFS)
			{
				MbarWait(PoolerEmptyBar(buffer), ((item_no / PARTIAL_BUFS) - 1) & 1);
			}
			reinterpret_cast<f32*>(smem + SMEM_PARTIALS)[(buffer * CONSUMER_WARPS + warp) * 32 + (quad >> 1) * 16 + (quad & 1) * 8 + (lane >> 2)] = partial;
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(PoolerFullBar(buffer));
			}
		}
		SetCritical(1u);
		return ring_pos;
	}
	// epilogue warp of the pooler: the 8 consumer warps' partials of items [begin, end) -> one red.v4 per 4 rows
	__device__ __noinline__ void EpiloguePoolerStage(i32 begin, i32 end, f32* out)
	{
		const i32 lane = threadIdx.x & 31;
		const float4* partials = reinterpret_cast<const float4*>(smem + SMEM_PARTIALS);
#pragma unroll 1
		for (i32 item = begin; item < end; ++item)
		{
			const i32 item_no = item - begin, buffer = item_no & (PARTIAL_BUFS - 1);
			MbarWait(PoolerFullBar(buffer), (item_no / PARTIAL_BUFS) & 1);
			if (lane < 8)
			{
				float4 row_sums = partials[(buffer * CONSUMER_WARPS) * 8 + lane];
#pragma unroll
				for (i32 warp = 1; warp < CONSUMER_WARPS; ++warp)
				{
					const float4 partial = partials[(buffer * CONSUMER_WARPS + warp) * 8 + lane];
					row_sums.x += partial.x;
					row_sums.y += partial.y;
					row_sums.z += partial.z;
					row_sums.w += partial.w;
				}
				ptx::RedAdd(out + (item & 127) * 32 + 4 * lane, row_sums);
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(PoolerEmptyBar(buffer));
			}
		}
	}
	// router (T = 1, fp32 FMA, no mma): items [begin, end) of [16 k-steps][16
	// row blocks] x [16 rows][512 K]; h32 slices from k_offset (smem f32)
	__device__ __forceinline__ i32 ConsumeRouterItems(i32 ring_pos, i32 begin, i32 end, f32* logits, const f32* h32, i32 k_offset)
	{
		SetCritical(0u);
		const i32 lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll 1
		for (i32 item = begin; item < end; ++item, ++ring_pos)
		{
			WaitSlotFull(ring_pos);
			const f32* weights = reinterpret_cast<const f32*>(RingSlot(ring_pos));
			const f32* h_slice = h32 + (item / 16) * 512 - k_offset;
			f32 logit0 = 0.f, logit1 = 0.f;
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				const i32 k = 128 * j + 4 * lane;
				const float4 h4 = *reinterpret_cast<const float4*>(h_slice + k);
				const float4 weights0 = *reinterpret_cast<const float4*>(weights + (2 * warp) * 512 + k);
				const float4 weights1 = *reinterpret_cast<const float4*>(weights + (2 * warp + 1) * 512 + k);
				logit0 += weights0.x * h4.x + weights0.y * h4.y + weights0.z * h4.z + weights0.w * h4.w;
				logit1 += weights1.x * h4.x + weights1.y * h4.y + weights1.z * h4.z + weights1.w * h4.w;
			}
			ReleaseSlot(ring_pos, lane);
			logit0 = WarpSum(logit0);
			logit1 = WarpSum(logit1);
			if (lane == 0)
			{
				ptx::RedAdd(logits + (item % 16) * 16 + 2 * warp, logit0);
				ptx::RedAdd(logits + (item % 16) * 16 + 2 * warp + 1, logit1);
			}
		}
		SetCritical(1u);
		return ring_pos;
	}
	struct ExpertEpilogueContext
	{
		f32* expert_out;
		f32* unit_squares;
		__nv_bfloat16* intermediate;
		const f32* scale_w13;
		const f32* scale_w2;
	};

	// expert units [begin, end): phase 0 = expert_w13 (512 per expert, B = x_e
	// in SMEM_STAGED_X), phase 1 = expert_w2 (256 per expert, B =
	// intermediate[expert]: each warp stages its own 512-K slice into
	// SMEM_ACTIVATIONS). Unit item_no's partials (rows g, g + 8 per warp) go to
	// the epilogue warp through partial buffer item_no % PARTIAL_BUFS
	// (ExpertFullBar: one arrival per consumer warp; ExpertEmptyBar: the
	// epilogue warp's release).
	__device__ __noinline__ i32 ConsumeExpertUnit(
		u32 scale_mul, i32 ring_pos, i32 phase, i32 begin, i32 end, i32 item_no, const __nv_bfloat16* intermediate, u32* err, bool dry)
	{ // dry: i-cache warm-up (one warp, no waits / global accesses)
		SetCritical(0u);
		const i32 lane = threadIdx.x & 31, warp = dry ? 0 : threadIdx.x >> 5;
		const i32 group = lane >> 2, quad = lane & 3;
		float2* partials = reinterpret_cast<float2*>(smem + SMEM_PARTIALS);
		const u8* b_source = smem + (phase ? SMEM_ACTIVATIONS : SMEM_STAGED_X);
		const i32 units_log2 = phase ? 8 : 9;
		i32 cur_expert = -1;
#pragma unroll 1
		for (i32 j = begin; j < end; ++j, ++ring_pos, ++item_no)
		{
			const i32 expert = j >> units_log2;
			if (phase && expert != cur_expert && !dry)
			{ // this warp's slice of intermediate[expert] (1 KB): poll until GEMM1 wrote it (NaN sentinel)
				cur_expert = expert;
				const uint4* src = reinterpret_cast<const uint4*>(intermediate + expert * EXPERT_DIM + warp * 512);
				uint4* dst = reinterpret_cast<uint4*>(smem + SMEM_ACTIVATIONS + warp * 1024);
				uint4 slice0 = LoadRelaxedV4(src + lane), slice1 = LoadRelaxedV4(src + lane + 32);
				auto has_sentinel = [](const uint4& words)
				{
					bool found = false;
					const u32 half_words[4] = { words.x, words.y, words.z, words.w };
#pragma unroll
					for (i32 i = 0; i < 4; ++i)
						found |= ((half_words[i] & 0xFFFFu) == 0xFFFFu) || ((half_words[i] >> 16) == 0xFFFFu);
					return found;
				};
				u32 polls = 0;
				while (has_sentinel(slice0) || has_sentinel(slice1))
				{
					if (++polls > (1u << 22))
					{
						atomicExch(err, 3u);
						break;
					}
					if (has_sentinel(slice0))
					{
						slice0 = LoadRelaxedV4(src + lane);
					}
					if (has_sentinel(slice1))
					{
						slice1 = LoadRelaxedV4(src + lane + 32);
					}
				}
				dst[lane] = slice0;
				dst[lane + 32] = slice1;
				__syncwarp();
			}
			if (!dry)
			{
				WaitSlotFull(ring_pos);
			}
			f32 acc[4];
			ComputeExpertUnit(RingSlot(ring_pos), b_source, warp, lane, scale_mul, acc);
			ptx::FenceProxyAsync();
			__syncwarp();
			if (!dry)
			{
				if (lane == 0)
				{
					ptx::MbarArrive(RingEmptyBar(ring_pos % RING_SLOTS));
				}
				const i32 buffer = item_no & (PARTIAL_BUFS - 1);
				if (item_no >= PARTIAL_BUFS)
				{
					MbarWait(ExpertEmptyBar(buffer), ((item_no / PARTIAL_BUFS) - 1) & 1);
				}
				if (quad == 0)
				{
					partials[(buffer * CONSUMER_WARPS + warp) * 8 + group] = make_float2(acc[0], acc[2]);
				}
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(ExpertFullBar(buffer));
				}
			}
		}
		SetCritical(1u);
		return ring_pos;
	}
	// epilogue warp: reduce unit item_no's partials, SwiGLU into intermediate
	// (expert_w13) or y * (1 + w) into expert_out and sums of squares into
	// unit_squares (expert_w2), all with the expert's FP32 global scale; lane g
	// < 8 owns rows g, g + 8
	__device__ __noinline__ void EpilogueExpertUnit(i32 phase, i32 begin, i32 end, i32 item_no, ExpertEpilogueContext ctx)
	{
		const i32 lane = threadIdx.x & 31, group = lane & 7;
		const i32* route_info = reinterpret_cast<const i32*>(smem + SMEM_ROUTE_INFO);
		const float2* partials = reinterpret_cast<const float2*>(smem + SMEM_PARTIALS);
		const i32 units_log2 = phase ? 8 : 9;
		const i32 local_experts = route_info[0];
		// per-expert global scale (lane e holds local expert e's)
		const __nv_bfloat16* w_post_expert = reinterpret_cast<const __nv_bfloat16*>(smem + SMEM_MERGE);
		const f32 global_scale = lane < local_experts ? __ldg((phase ? ctx.scale_w2 : ctx.scale_w13) + route_info[1 + lane]) * 4.611686018427387904e18f : 0.f; // 2^62 undoes the decode's 2^-126 and the scale pair's 2^64
#pragma unroll 1
		for (i32 j = begin; j < end; ++j, ++item_no)
		{
			const i32 expert = j >> units_log2, unit = j & ((1 << units_log2) - 1);
			const f32 expert_scale = __shfl_sync(0xffffffffu, global_scale, expert);
			const i32 buffer = item_no & (PARTIAL_BUFS - 1);
			MbarWait(ExpertFullBar(buffer), (item_no / PARTIAL_BUFS) & 1);
			float2 row_sums = partials[(buffer * CONSUMER_WARPS) * 8 + group];
#pragma unroll
			for (i32 warp = 1; warp < CONSUMER_WARPS; ++warp)
			{
				const float2 partial = partials[(buffer * CONSUMER_WARPS + warp) * 8 + group];
				row_sums.x += partial.x;
				row_sums.y += partial.y;
			}
			__syncwarp();
			if (lane == 0)
			{
				ptx::MbarArrive(ExpertEmptyBar(buffer));
			}
			if (phase == 0)
			{
				if (lane < 8)
				{
					const f32 gate = row_sums.x * expert_scale, up = row_sums.y * expert_scale;
					ctx.intermediate[expert * EXPERT_DIM + 8 * unit + group] = __float2bfloat16_rn(__fdividef(gate, 1.f + __expf(-gate)) * up);
				}
			}
			else
			{
				f32 sum_sq = 0.f;
				if (lane < 8)
				{
					const i32 col = 16 * unit + group;
					const f32 out0 = row_sums.x * expert_scale * (1.f + __bfloat162float(w_post_expert[col]));
					const f32 out1 = row_sums.y * expert_scale * (1.f + __bfloat162float(w_post_expert[col + 8]));
					ctx.expert_out[expert * EXPERT_DIM + col] = out0;
					ctx.expert_out[expert * EXPERT_DIM + col + 8] = out1;
					sum_sq = out0 * out0 + out1 * out1;
				}
				sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 4);
				sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 2);
				sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 1);
				if (lane == 0)
				{
					StoreWord(ctx.unit_squares + expert * 256 + unit, __float_as_uint(sum_sq));
				}
			}
		}
	}

	// Producer
	struct ItemSeq
	{ // per-CTA item counts / first items, in ring order
		i32 qkv_first, qkv_count, gate_first, gate_count, o_first, o_count, router_first, router_count, pooler_first, pooler_count, w13_first, w13_count, w2_first, w2_count, unpooler_first, unpooler_count;
	};
	__device__ __forceinline__ void MakeItemSeq(ItemSeq& seq, i32 cta, i32 routes)
	{
		i32 begin, end;
		StageRange(QKV_BLOCKS * QKV_STAGES, cta, begin, end);
		seq.qkv_first = begin;
		seq.qkv_count = end - begin; // q, k, v blocks 0..QKV_BLOCKS - 1
		// the gate balances q/k/v + gate per CTA; every CTA signals CounterQkvGate after its last gate chunk, attention CTAs with none
		constexpr i32 ATTENTION_QKV_ITEMS = (QKV_BLOCKS * QKV_STAGES * ATTENTION_CTAS) / GRID_CTAS, OTHER_CTA_ITEMS = (QKV_GATE_BLOCKS - QKV_BLOCKS) * QKV_STAGES + QKV_BLOCKS * QKV_STAGES - ATTENTION_QKV_ITEMS;
		if (cta >= ATTENTION_CTAS)
		{
			begin = (OTHER_CTA_ITEMS * (cta - ATTENTION_CTAS)) / (GRID_CTAS - ATTENTION_CTAS) - (seq.qkv_first - ATTENTION_QKV_ITEMS);
			end = (OTHER_CTA_ITEMS * (cta - ATTENTION_CTAS + 1)) / (GRID_CTAS - ATTENTION_CTAS) - (seq.qkv_first + seq.qkv_count - ATTENTION_QKV_ITEMS);
		}
		else
		{
			begin = end = 0;
		}
		seq.gate_first = QKV_BLOCKS * QKV_STAGES + begin;
		seq.gate_count = end - begin; // gate blocks QKV_BLOCKS.., not on attention CTAs
		seq.o_first = cta < OWNER_CTAS ? 4 * cta : 0;
		seq.o_count = cta < OWNER_CTAS ? 4 : 0;
		StageRange(256, cta, begin, end);
		seq.router_first = begin;
		seq.router_count = end - begin;
		if (cta < GRID_CTAS - 1)
		{
			begin = (2048 * cta) / (GRID_CTAS - 1);
			end = (2048 * (cta + 1)) / (GRID_CTAS - 1);
		}
		else
		{
			begin = end = 0;
		}
		seq.pooler_first = begin;
		seq.pooler_count = end - begin; // pooler, k-major; the top-8 CTA (the last) has none
		StageRange(512 * routes, cta, begin, end);
		seq.w13_first = begin;
		seq.w13_count = end - begin;
		StageRange(256 * routes, cta, begin, end);
		seq.w2_first = begin;
		seq.w2_count = end - begin;
		StageRange(16 * 16, cta, begin, end);
		seq.unpooler_first = begin;
		seq.unpooler_count = end - begin;
	}
	// address of ring item k (expert items need the route info in smem)
	__device__ __forceinline__ const u8* ItemSource(const Params& params, const ItemSeq& seq, i32 k, u32& bytes)
	{
		const i32* route_info = reinterpret_cast<const i32*>(smem + SMEM_ROUTE_INFO);
		bytes = DENSE_ITEM_BYTES;
		if (k < seq.qkv_count + seq.gate_count)
		{ // 12-bit q/k/v + gate: item = block * QKV_STAGES + stage -> chunk (stage, block) of the chain's qkv stream
			const i32 item = k < seq.qkv_count ? seq.qkv_first + k : seq.gate_first + k - seq.qkv_count;
			bytes = QKV_ITEM_BYTES;
			return params.weights_qkv + ((size_t)(item % QKV_STAGES) * QKV_GATE_BLOCKS + item / QKV_STAGES) * QKV_ITEM_BYTES;
		}
		k -= seq.qkv_count + seq.gate_count;
		if (k < seq.o_count)
		{
			return params.weights_o + (size_t)(seq.o_first + k) * DENSE_ITEM_BYTES;
		}
		k -= seq.o_count;
		if (k < seq.router_count)
		{
			return reinterpret_cast<const u8*>(params.weights_router) + (size_t)(seq.router_first + k) * DENSE_ITEM_BYTES;
		}
		k -= seq.router_count;
		if (k < seq.pooler_count)
		{ // 12-bit: item = k_chunk * 128 + block -> 32 k-steps of the block from k-step 32 k_chunk (24 KB contiguous)
			const i32 item = seq.pooler_first + k, k_chunk = item >> 7, block = item & 127;
			bytes = POOLER_ITEM_BYTES;
			return params.weights_pooler + ((size_t)block * 512 + (size_t)k_chunk * 32) * 768;
		}
		k -= seq.pooler_count;
		bytes = SLOT_BYTES;
		if (k < seq.w13_count)
		{
			i32 expert, unit;
			MapExpertUnit(seq.w13_first, k, 9, expert, unit);
			return params.expert_w13 + ((size_t)route_info[1 + expert] * 512 + unit) * SLOT_BYTES;
		}
		k -= seq.w13_count;
		if (k < seq.w2_count)
		{
			i32 expert, unit;
			MapExpertUnit(seq.w2_first, k, 8, expert, unit);
			return params.expert_w2 + ((size_t)route_info[1 + expert] * 256 + unit) * SLOT_BYTES;
		}
		k -= seq.w2_count;
		bytes = DENSE_ITEM_BYTES;
		return params.weights_unpooler + (size_t)(seq.unpooler_first + k) * DENSE_ITEM_BYTES;
	}

	// The first items leave right after the CTA barrier, before any other producer code runs: everything below is cold,
	// and the DRAM is idle until they leave.
	__device__ __forceinline__ void ProducerLoop(const Params& params)
	{
		const i32 lane = threadIdx.x & 31;
		const i32 cta = blockIdx.x;
		const uint64_t policy = ptx::EvictFirstPolicy();
		if (lane == 0)
		{
			const i32 first_item = (QKV_BLOCKS * QKV_STAGES * cta) / GRID_CTAS; // every CTA has at least RING_SLOTS q/k/v items
#pragma unroll 1
			for (i32 k = 0; k < BURST; ++k)
			{
				const i32 item = first_item + k;
				ptx::MbarArriveExpectTx(RingFullBar(k), QKV_ITEM_BYTES);
				BulkLoad(RingSlot(k), params.weights_qkv + ((size_t)(item % QKV_STAGES) * QKV_GATE_BLOCKS + item / QKV_STAGES) * QKV_ITEM_BYTES, QKV_ITEM_BYTES, RingFullBar(k), policy);
			}
		}
		__syncwarp();
		ItemSeq seq;
		MakeItemSeq(seq, cta, 0);
		const i32 pre_route = seq.qkv_count + seq.gate_count + seq.o_count + seq.router_count + seq.pooler_count;
		i32 total = pre_route;
		bool routed = false;
		for (i32 k = BURST;; ++k)
		{
			if (k == pre_route && !routed)
			{
				// the items after the pooler's depend on the routing: wait for it
				if (lane == 0)
				{
					u32* counters = params.workspace + WS_EPOCH_PAD + (*(volatile const u32*)params.workspace & 1) * WS_PARITY_WORDS + WS_COUNTERS;
					u32* route_words = counters + WS_ROUTE_INFO;
					SpinUntilCounterReaches(counters + CounterRoute, 1, counters + CounterError);
					i32* route_info = reinterpret_cast<i32*>(smem + SMEM_ROUTE_INFO); // the consumers fill the same values; harmless
					for (i32 i = 0; i < 17; ++i)
					{
						route_info[i] = (i32)__ldcg(route_words + i);
					}
				}
				__syncwarp();
				const i32 routes = reinterpret_cast<volatile i32*>(smem + SMEM_ROUTE_INFO)[0];
				MakeItemSeq(seq, cta, routes);
				total = pre_route + seq.w13_count + seq.w2_count + seq.unpooler_count;
				routed = true;
				// no bytes in flight behind this CTA's CounterPooler release
				// (the ring is still ahead when x_e is ready)
				while (*reinterpret_cast<volatile u32*>(smem + SMEM_POOLER_DONE) == 0u)
				{
				}
			}
			if (k >= total)
			{
				break;
			}
			const i32 slot = k % RING_SLOTS;
			for (;;)
			{
				bool ready = k < RING_SLOTS || ptx::MbarTryWait(RingEmptyBar(slot), ((k / RING_SLOTS) - 1) & 1);
				const bool critical = *reinterpret_cast<volatile u32*>(smem + SMEM_CRITICAL) != 0u;
				constexpr i32 MAX_INFLIGHT_POOLER = 3; // 12-bit pooler items are 24 KB: more of them in flight for the same bytes
				const i32 pooler_begin = seq.qkv_count + seq.gate_count + seq.o_count + seq.router_count, pooler_end = pooler_begin + seq.pooler_count;
				const i32 inflight = critical ? 1
									  : (k < seq.qkv_count + seq.gate_count                    ? MAX_INFLIGHT_QKV
												: k < seq.qkv_count + seq.gate_count + seq.o_count    ? 1 // o-proj items: one at a time
												: (k >= pooler_begin && k < pooler_end) ? MAX_INFLIGHT_POOLER
																			: MAX_INFLIGHT);
				if (ready && k >= inflight)
				{
					ready = ptx::MbarTryWait(RingFullBar((k - inflight) % RING_SLOTS), ((k - inflight) / RING_SLOTS) & 1);
				}
				// quiet: 1 holds everything (around the CounterQkv release).
				// Nothing writes 2, so the test on 2 never fires. It does nothing
				// but set where the code after it lands in the cache lines:
				// without it decode 1 sliding measured the same, within noise.
				const u32 quiet = *reinterpret_cast<volatile u32*>(smem + SMEM_QUIET);
				if (quiet == 1u || (quiet == 2u && k >= seq.qkv_count + seq.gate_count + seq.o_count))
				{
					ready = false;
				}
				if (ready)
				{
					break;
				}
			}
			u32 item_bytes;
			const u8* source = ItemSource(params, seq, k, item_bytes);
			if (lane == 0)
			{
				ptx::MbarArriveExpectTx(RingFullBar(slot), item_bytes);
				BulkLoad(RingSlot(k), source, item_bytes, RingFullBar(slot), policy);
			}
			__syncwarp();
		}
	}
} // namespace sliding_decode_layer

// sliding_decode_layer.cu
// The sliding-layer kernel's stages, warp roles, launch and module. Its operating
// model opens this kernel's source, at "// sliding_decode_layer_layout.cuh".

namespace sliding_decode_layer
{
	// Columns [col_begin, col_end) of this CTA's router + pooler K range (k-major items), at most 1024: every thread takes 4.
	__device__ __forceinline__ void ColumnRange(i32 cta, i32& col_begin, i32& col_end)
	{
		i32 router_begin, router_end, pooler_begin, pooler_end;
		StageRange(256, cta, router_begin, router_end);
		pooler_begin = cta < GRID_CTAS - 1 ? (2048 * cta) / (GRID_CTAS - 1) : 0;
		pooler_end = cta < GRID_CTAS - 1 ? (2048 * (cta + 1)) / (GRID_CTAS - 1) : 0;
		col_begin = min(router_end > router_begin ? (router_begin / 16) * 512 : 1 << 20, pooler_end > pooler_begin ? (pooler_begin / 128) * 512 : 1 << 20);
		col_end = max(router_end > router_begin ? ((router_end - 1) / 16 + 1) * 512 : 0, pooler_end > pooler_begin ? ((pooler_end - 1) / 128 + 1) * 512 : 0);
	}
	// The boundary's static inputs, ahead of the grid-wide waits: h = rs
	// (s_weighted + b_weighted ra a) over [col_begin, col_end) and the owned
	// block's factors. Every load is a cold L2 miss under the weight stream, which
	// on the path of the boundary would delay it. thread is this thread's index
	// among `threads`.
	__device__ __noinline__ void BoundaryInputs(
		const f32* stream, const f32* alpha1, const f32* beta1, const f32* alpha2, const f32* w_pre_ffn, i32 thread, i32 threads)
	{
		const i32 cta = blockIdx.x;
		i32 col_begin, col_end;
		ColumnRange(cta, col_begin, col_end);
		f32* s_weighted = reinterpret_cast<f32*>(smem + SMEM_PARTIALS);
		f32* b_weighted = s_weighted + 1024;
		f32* columns = reinterpret_cast<f32*>(smem + SMEM_COLUMNS);
#pragma unroll 1
		for (i32 k = thread; k < (col_end - col_begin) / 4; k += threads)
		{
			const i32 col = col_begin + 4 * k;
			const float4 w4 = __ldg(reinterpret_cast<const float4*>(w_pre_ffn + col));
			const float4 stream4 = __ldg(reinterpret_cast<const float4*>(stream + col));
			const float4 alpha4 = __ldg(reinterpret_cast<const float4*>(alpha1 + col));
			const float4 beta4 = __ldg(reinterpret_cast<const float4*>(beta1 + col));
			*reinterpret_cast<float4*>(s_weighted + 4 * k) =
				make_float4(stream4.x * alpha4.x * w4.x, stream4.y * alpha4.y * w4.y, stream4.z * alpha4.z * w4.z, stream4.w * alpha4.w * w4.w);
			*reinterpret_cast<float4*>(b_weighted + 4 * k) = make_float4(beta4.x * w4.x, beta4.y * w4.y, beta4.z * w4.z, beta4.w * w4.w);
		}
		if (cta < OWNER_CTAS)
		{
#pragma unroll 1
			for (i32 k = thread; k < 64; k += threads)
			{
				const i32 col = 64 * cta + k;
				columns[128 + k] = __ldg(alpha1 + col) * __ldg(stream + col);
				columns[192 + k] = __ldg(beta1 + col);
				columns[256 + k] = __ldg(alpha2 + col);
			}
		}
	}

	// One thread's ids and this call's workspace pointers (of the launch's
	// parity), for the warp roles and stages below: forceinline functions, so
	// the struct never reaches memory.
	struct LayerCall
	{
		i32 tid, lane, warp, cta;
		u32* other_set;
		u32* counters;
		u32* err;
		f32* qkv;
		f32* o_acc;
		f32* l_acc;
		f32* moment_b;
		f32* unit_squares;
		f32* logits;
		f32* pooler_acc;
		f32* unpooler_acc;
		f32* s1_unpooled;
		u32* route_words;
		f32* expert_out;
		i32 seq_len, window_lo;
	};

	__device__ __forceinline__ void InitSharedMemory()
	{
		*reinterpret_cast<volatile u32*>(smem + SMEM_CRITICAL) = 0u;
		*reinterpret_cast<volatile u32*>(smem + SMEM_QUIET) = 0u;
		*reinterpret_cast<volatile u32*>(smem + SMEM_H_READY) = 0u;
		*reinterpret_cast<volatile u32*>(smem + SMEM_QKV_ESCAPED) = 0u;
		*reinterpret_cast<volatile u32*>(smem + SMEM_MERGE_FREE) = 0u;
		*reinterpret_cast<volatile u32*>(smem + SMEM_POOLER_DONE) = 0u;
		for (i32 slot = 0; slot < RING_SLOTS; ++slot)
		{
			ptx::MbarInit(RingFullBar(slot), 1);
			ptx::MbarInit(RingEmptyBar(slot), CONSUMER_WARPS);
		}
		ptx::MbarInit(KvTileBar(), 1);
		for (i32 buffer = 0; buffer < PARTIAL_BUFS; ++buffer)
		{
			ptx::MbarInit(ExpertFullBar(buffer), CONSUMER_WARPS);
			ptx::MbarInit(ExpertEmptyBar(buffer), 1);
			ptx::MbarInit(PoolerFullBar(buffer), CONSUMER_WARPS);
			ptx::MbarInit(PoolerEmptyBar(buffer), 1);
		}
		for (i32 j = 0; j < 8; ++j)
		{
			ptx::MbarInit(SignalBar(j), CONSUMER_WARPS);
		}
		ptx::FenceMbarrierInit();
	}

	// attention constants (sliding tile): built from the kernel parameters (constant bank, not generic param loads)
	__device__ __forceinline__ TileConstants MakeTileConstants(const Params& params, const LayerCall& call, bool real)
	{
		TileConstants consts;
		consts.rope = params.rope;
		if (real)
		{
			consts.k_scale = *params.k_scale;
			consts.v_scale = *params.v_scale;
			consts.softmax_scale = params.sm_scale * params.qk_factor * consts.k_scale * 1.4426950408889634f; // log2(e)
			consts.inv_freq =
				params.rope ? __ldg(reinterpret_cast<const float4*>(params.inv_freq + (call.tid & 7) * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
			const long long row = (call.cta == 0 && call.warp == 6) ? params.cache_loc[0] : 0; // tile warp 3 stores the new token
			consts.k_dest = params.k_cache + row * 128;
			consts.v_dest = params.v_cache + row * 128;
		}
		else
		{ // dry passes: values unused, nothing is stored
			consts.k_scale = consts.v_scale = consts.softmax_scale = 1.f;
			consts.inv_freq = make_float4(0.f, 0.f, 0.f, 0.f);
			consts.k_dest = params.k_cache;
			consts.v_dest = params.v_cache;
		}
		return consts;
	}

	// KV warp: this CTA's K/V tile into smem, then the tile warps may start
	__device__ __forceinline__ void GatherTileAndRelease(const Params& params, const LayerCall& call)
	{
		const i32 lane = call.lane;
		GatherKvTile(params, call.seq_len, call.window_lo);
		ptx::CpAsyncWait<0>();
		__syncwarp();
		if (lane == 0)
		{
			ptx::MbarArrive(KvTileBar());
		}
	}
	// KV warp, ahead of the grid-wide waits, so it is free for the pooler's
	// partials: w_post_expert (8 KB) into the merge space once the attention
	// left it (per-unit loads ahead of the epilogue would be L2 misses under
	// the expert stream)
	__device__ __forceinline__ void LoadPostExpertNorm(const Params& params, const LayerCall& call)
	{
		const i32 lane = call.lane, cta = call.cta;
		if (cta < ATTENTION_CTAS)
		{
			while (*reinterpret_cast<volatile u32*>(smem + SMEM_MERGE_FREE) == 0u)
			{ // a wait of whole stages: a long back-off, here and below
				__nanosleep(200);
			}
			__threadfence_block();
		}
#pragma unroll 1
		for (i32 k = lane; k < 512; k += 32)
		{
			CpAsync16(smem + SMEM_MERGE + k * 16, params.w_post_expert + k * 8);
		}
		ptx::CpAsyncCommit();
		ptx::CpAsyncWait<0>();
	}
	// KV warp: pooler escape corrections: sum (w_true - w_dec) h[k] into pooler_acc once h16 is in smem (static weights only)
	__device__ __forceinline__ void CorrectPoolerEscapes(const Params& params, const LayerCall& call)
	{
		const i32 lane = call.lane, cta = call.cta;
		u32 h_ready;
		while ((h_ready = *reinterpret_cast<volatile u32*>(smem + SMEM_H_READY)) == 0u)
		{
			__nanosleep(200);
		}
		__threadfence_block();
		const i32 escape_begin = params.pooler_esc_offsets[cta], escape_end = params.pooler_esc_offsets[cta + 1];
		if (escape_end > escape_begin)
		{
			const i32 col_begin = (i32)h_ready - 1;
			const __nv_bfloat16* h16_slice = reinterpret_cast<const __nv_bfloat16*>(smem + SMEM_ACTIVATIONS);
#pragma unroll 1
			for (i32 entry = escape_begin + lane; entry < escape_end; entry += 32)
			{
				const int4 escape = __ldg(params.pooler_escapes + entry);
				ptx::RedAdd(call.pooler_acc + escape.x, __int_as_float(escape.z) * __bfloat162float(h16_slice[escape.y - col_begin]));
			}
			WriteBarrier();
		}
		__syncwarp();
	}
	__device__ __forceinline__ void ReleasePoolerCounter(const LayerCall& call)
	{
		const i32 lane = call.lane;
		__syncwarp();
		if (lane == 0)
		{
			AddRelease(call.counters + CounterPooler); // this CTA's corrections and partials
			*reinterpret_cast<volatile u32*>(smem + SMEM_POOLER_DONE) = 1u;
		}
	}
	// KV warp: the routing, then it turns into the expert epilogue warp
	__device__ __forceinline__ void WaitRouteInfo(const LayerCall& call)
	{
		const i32 lane = call.lane;
		while (ptx::LoadRelaxedUntyped(call.counters + CounterRoute) < 1u)
		{
			__nanosleep(200);
		}
		ptx::LoadAcquire(call.counters + CounterRoute);
		if (lane < 17)
		{
			reinterpret_cast<i32*>(smem + SMEM_ROUTE_INFO)[lane] = (i32)__ldcg(call.route_words + lane); // the consumers store the same values
		}
		__syncwarp();
	}
	// Helper warp: q/k/v + gate escape corrections of block cta: (w_true - w_dec) x[k] into qkv, issued before this warp's
	// first signal (CounterQkv) releases them
	__device__ __forceinline__ void CorrectQkvEscapes(const Params& params, const LayerCall& call)
	{
		const i32 lane = call.lane, cta = call.cta;
		if (cta < QKV_GATE_BLOCKS)
		{
			const int2* table = params.qkv_escapes + cta * params.qkv_pitch;
			const i32 count = __ldg(&table->x);
#pragma unroll 1
			for (i32 entry = 1 + lane; entry <= count; entry += 32)
			{
				const int2 escape = __ldg(table + entry);
				ptx::RedAdd(call.qkv + 24 * cta + (escape.x >> 16),
					packed12_mma::EscapeDelta((u32)escape.y, params.qkv_base4 & 0xFFu) * __bfloat162float(params.x[escape.x & 0xFFFF]));
			}
			WriteBarrier();
			__syncwarp();
		}
	}
	// Helper warp: this CTA's share of the other parity's workspace, for the next call
	__device__ __forceinline__ void RearmOtherParity(const LayerCall& call)
	{
		const i32 lane = call.lane, cta = call.cta;
		const i32 rearm_begin = (WS_SENTINEL_END * cta) / GRID_CTAS, rearm_end = (WS_SENTINEL_END * (cta + 1)) / GRID_CTAS;
#pragma unroll 1
		for (i32 k = rearm_begin + lane; k < rearm_end; k += 32)
		{
			call.other_set[k] = k < WS_ZEROED_END ? 0u : SENTINEL;
		}
	}
	// Consumers, q/k/v items done: the producer holds around the CounterQkv release
	__device__ __forceinline__ void SignalQkvDone(const LayerCall& call, i32& signal)
	{
		const i32 tid = call.tid, cta = call.cta;
		if (tid == 0)
		{
			*reinterpret_cast<volatile u32*>(smem + SMEM_QUIET) = 1u;
		}
		if (cta >= ATTENTION_CTAS)
		{
			SignalCounter(call.counters + CounterQkv, signal);
		}
	}
	// Stage 2. attention: one 64-key tile per CTA 0..31
	__device__ __forceinline__ void StageAttention(const Params& params, const LayerCall& call, i32& signal)
	{
		const i32 tid = call.tid, lane = call.lane, warp = call.warp, cta = call.cta;
		if (cta < ATTENTION_CTAS)
		{
			const TileConstants consts = MakeTileConstants(params, call, true);
			// The attention CTAs signal CounterQkv themselves: their helper warp may still be warming the tile code, and warp
			// 0 has nothing else to do here (AddRelease's barrier stalls its warp until the CTA's earlier red.adds are done).
			ptx::NamedBarrierSync<1, 256>();
			if (tid == 0)
			{
				while (*reinterpret_cast<volatile u32*>(smem + SMEM_QKV_ESCAPED) == 0u)
				{
				}
				__threadfence_block();
				AddRelease(call.counters + CounterQkv);
				*reinterpret_cast<volatile u32*>(smem + SMEM_QUIET) = 0u;
			}
			if ((u32)((warp & 3) - 1) >= 2u)
			{ // warps on SMSPs 0 and 3 run no tile: they arrive on CounterAttention's signal barrier now
				if (lane == 0)
				{
					ptx::MbarArrive(SignalBar(signal));
				}
			}
			else
			{ // tile warps (thread 32 writes the counter slot before its warp's arrival)
				if (tid == 32)
				{
					SpinCounterInline(call.counters + CounterQkv, GRID_CTAS, call.err);
				}
				TileSync();
				AttentionTile(consts, call.qkv, call.o_acc, call.l_acc, call.seq_len, call.window_lo, false);
				TileSync(); // every tile warp has read the merge space before SMEM_MERGE_FREE frees it
				if (tid == 32)
				{
					*reinterpret_cast<volatile u32*>(smem + SMEM_MERGE_FREE) = 1u;
					reinterpret_cast<unsigned long long*>(smem + SMEM_SIGNAL_RING)[signal & 7] = (unsigned long long)(call.counters + CounterAttention);
				}
				__syncwarp();
				if (lane == 0)
				{
					ptx::MbarArrive(SignalBar(signal));
				}
			}
			++signal;
		}
	}
	// Stage 3, one thread: o_in = rms(o / l) * sigmoid(gate)
	__device__ __forceinline__ void OutputProjectionInput(
		const f32* o_chunk, const f32* l_sum, const f32* gate_chunk, __nv_bfloat16* o_input, f32 v_scale)
	{
		const float4 o_values = __ldcg(reinterpret_cast<const float4*>(o_chunk));
		const f32 l_total = __ldcg(l_sum);
		const f32 l_scale = v_scale / l_total;
		f32 o0 = o_values.x * l_scale, o1 = o_values.y * l_scale, o2 = o_values.z * l_scale, o3 = o_values.w * l_scale;
		f32 sum_sq = o0 * o0 + o1 * o1 + o2 * o2 + o3 * o3;
#pragma unroll
		for (i32 offset = 1; offset < 16; offset <<= 1)
		{
			sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, offset);
		}
		const f32 inv_rms = rsqrtf(sum_sq * (1.f / 64.f) + 1e-5f);
		const float4 gate_values = __ldcg(reinterpret_cast<const float4*>(gate_chunk));
		f32 g0 = gate_values.x, g1 = gate_values.y, g2 = gate_values.z, g3 = gate_values.w;
#pragma unroll 1
		for (i32 i = 0; i < 4; ++i)
		{ // one sigmoid's code, four times: this runs once per call from a cold i-cache
			o_input[i] = __float2bfloat16_rn(o0 * inv_rms * attention::Sigmoid(g0));
			o0 = o1;
			o1 = o2;
			o2 = o3;
			g0 = g1;
			g1 = g2;
			g2 = g3;
		}
	}
	// Stage 4, owners: s1 of the owned columns (for the final) and sum (alpha2 s1)^2
	__device__ __forceinline__ void ColumnOwnerResidual(const LayerCall& call, f32 ra)
	{
		const i32 tid = call.tid, cta = call.cta;
		f32* columns = reinterpret_cast<f32*>(smem + SMEM_COLUMNS);
		f32 moment_b = 0.f;
		if (tid < 64)
		{
			const f32 s1 = columns[128 + tid] + columns[192 + tid] * ra * columns[tid];
			columns[64 + tid] = s1;
			if (cta < 16)
			{
				call.s1_unpooled[64 * cta + tid] = s1; // for the unpool owners of columns < 1024
			}
			const f32 alpha2_s1 = columns[256 + tid] * s1;
			moment_b = alpha2_s1 * alpha2_s1;
		}
		moment_b = ConsumerSum(moment_b);
		if (tid == 0)
		{
			StoreWord(call.moment_b + cta, __float_as_uint(moment_b));
		}
	}
	// Stage 5, last CTA: the top 8 of the router logits, into the out ids and the route info
	__device__ __forceinline__ void RouteTopExperts(const Params& params, const LayerCall& call)
	{
		const i32 lane = call.lane, warp = call.warp;
		f32 bias_values[8];
#pragma unroll
		for (i32 j = 0; j < 8; ++j)
		{
			bias_values[j] = __ldg(params.router_bias + lane * 8 + j);
		}
		ConsumersWait(call.counters + CounterRouter, GRID_CTAS, call.err);
		i32* scratch = reinterpret_cast<i32*>(smem + SMEM_SCRATCH) + 32;
		if (warp == 0)
		{
			u32 key[8];
			f32 scores[8];
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				const i32 expert = lane * 8 + j;
				scores[j] = attention::Sigmoid(__ldcg(call.logits + expert) * 0.1767766952966369f); // 1 / sqrt(32)
				u32 key_bits = __float_as_uint(scores[j] + bias_values[j]);
				key_bits ^= (key_bits & 0x80000000u) ? 0xffffffffu : 0x80000000u;
				// The key truncates the score to 16 significant bits, finer than
				// BF16 precision, so the expert id rides in the low byte through
				// one reduce_max. It only breaks ties of the truncated score,
				// towards the lower expert.
				key[j] = (key_bits & ~0xFFu) | (255u - (u32)expert);
			}
			f32 score_sum = 0.f;
			i32 routes = 0;
			const i32 local_start = *params.local_start;
#pragma unroll 1
			for (i32 k = 0; k < 8; ++k)
			{
				u32 lane_max = key[0];
#pragma unroll
				for (i32 j = 1; j < 8; ++j)
				{
					lane_max = max(lane_max, key[j]);
				}
				const u32 warp_max = __reduce_max_sync(0xffffffffu, lane_max);
				f32 score = 0.f;
#pragma unroll
				for (i32 j = 0; j < 8; ++j)
				{
					if (key[j] == warp_max)
					{
						key[j] = 0u;
						score = scores[j];
					}
				}
				const i32 expert = 255 - (i32)(warp_max & 0xFF);
				score = __shfl_sync(0xffffffffu, score, expert >> 3);
				score_sum += score;
				const i32 local_expert = (expert - local_start) & 255;
				if (lane == 0)
				{
					params.out_ids[k] = expert;
					if (local_expert < 32)
					{
						scratch[1 + routes] = local_expert;
						reinterpret_cast<f32*>(scratch)[9 + routes] = score;
					}
				}
				routes += (local_expert < 32);
			}
			if (lane == 0)
			{
				const f32 inv_sum = 1.f / (score_sum + 1e-15f);
				call.route_words[0] = (u32)routes;
				for (i32 k = 0; k < routes; ++k)
				{
					call.route_words[1 + k] = (u32)scratch[1 + k];
					call.route_words[9 + k] = __float_as_uint(reinterpret_cast<f32*>(scratch)[9 + k] * inv_sum);
				}
			}
		}
	}
	// Stage 7: the routing, and the whole pooler; (1 + w_pre_expert) fp32 (16 KB) staged while the pooler drains
	__device__ __forceinline__ void WaitRouteAndPooler(const Params& params, const LayerCall& call)
	{
		const i32 tid = call.tid;
		i32* route_info = reinterpret_cast<i32*>(smem + SMEM_ROUTE_INFO);
		ConsumersWait(call.counters + CounterRoute, 1, call.err);
		if (tid < 17)
		{
			route_info[tid] = (i32)__ldcg(call.route_words + tid);
		}
#pragma unroll 1
		for (i32 k = tid; k < 1024; k += CONSUMER_THREADS)
		{
			CpAsync16(smem + SMEM_KV_TILE + 16384 + k * 16, params.w_pre_expert + k * 4);
		}
		ptx::CpAsyncCommit();
		ConsumersWait(call.counters + CounterPooler, GRID_CTAS, call.err);
	}
	// Stage 7: x_e = rms(pooled) * (1 + w_pre_expert)
	__device__ __forceinline__ void StagePreExpertNorm(const LayerCall& call)
	{
		const i32 tid = call.tid;
		f32* pooled = reinterpret_cast<f32*>(smem + SMEM_KV_TILE);
		const f32* w_pre_expert = reinterpret_cast<const f32*>(smem + SMEM_KV_TILE + 16384);
#pragma unroll 1
		for (i32 k = tid; k < 1024; k += CONSUMER_THREADS)
		{
			CpAsync16(pooled + k * 4, call.pooler_acc + k * 4);
		}
		ptx::CpAsyncCommit();
		ptx::CpAsyncWait<0>();
		ptx::NamedBarrierSync<1, 256>();
		const float4* pooled_ptr = reinterpret_cast<const float4*>(pooled);
		const float4* w_ptr = reinterpret_cast<const float4*>(w_pre_expert);
		f32 sum_sq = 0.f;
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float4 pooled4 = pooled_ptr[tid + CONSUMER_THREADS * i];
			sum_sq += pooled4.x * pooled4.x + pooled4.y * pooled4.y + pooled4.z * pooled4.z + pooled4.w * pooled4.w;
		}
		const f32 pooled_norm = rsqrtf(ConsumerSum(sum_sq) * (1.f / EXPERT_DIM) + 1e-5f);
		__nv_bfloat162* x_expert = reinterpret_cast<__nv_bfloat162*>(smem + SMEM_STAGED_X);
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const i32 k = tid + CONSUMER_THREADS * i;
			const float4 pooled4 = pooled_ptr[k], w4 = w_ptr[k];
			x_expert[2 * k] = __floats2bfloat162_rn(pooled4.x * pooled_norm * w4.x, pooled4.y * pooled_norm * w4.y);
			x_expert[2 * k + 1] = __floats2bfloat162_rn(pooled4.z * pooled_norm * w4.z, pooled4.w * pooled_norm * w4.w);
		}
		ptx::NamedBarrierSync<1, 256>();
	}
	// Stage 8. unpooler slice: the MoE output for this CTA's items, from
	// sentinel-armed expert_out / unit_squares
	__device__ __forceinline__ void StageUnpoolerInput(const LayerCall& call, const ItemSeq& seq, i32 routes)
	{
		const i32 tid = call.tid, lane = call.lane, warp = call.warp;
		__nv_bfloat16* activations = reinterpret_cast<__nv_bfloat16*>(smem + SMEM_ACTIVATIONS);
		i32* route_info = reinterpret_cast<i32*>(smem + SMEM_ROUTE_INFO);
		f32* route_scales = reinterpret_cast<f32*>(smem + SMEM_SCRATCH) + 16; // per-route scale
		f32 polled[24]; // [16]: this thread's y values (unpool columns tid, tid + 256 of every route); then 8 sums of squares
		const f32* pointers[24];
		bool active[24];
#pragma unroll
		for (i32 i = 0; i < 16; ++i)
		{
			const i32 k = tid + 256 * (i & 1), route = i >> 1;
			const i32 j = k >> 8, col = ((seq.unpooler_first + j) % 16) * 256 + (k & 255);
			active[i] = (k < seq.unpooler_count * 256) && (route < routes);
			pointers[i] = call.expert_out + (active[i] ? route * EXPERT_DIM + col : 0);
		}
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			active[16 + i] = warp < routes;
			pointers[16 + i] = call.unit_squares + (warp < routes ? warp * 256 + lane + 32 * i : 0);
		}
		PollSentinels<24>(polled, pointers, active, call.err);
		if (warp < routes)
		{
			f32 sum_sq = 0.f;
#pragma unroll
			for (i32 i = 0; i < 8; ++i)
			{
				sum_sq += polled[16 + i];
			}
			sum_sq = WarpSum(sum_sq);
			if (lane == 0)
			{
				route_scales[warp] = __uint_as_float((u32)route_info[9 + warp]) * rsqrtf(sum_sq * (1.f / EXPERT_DIM) + 1e-8f);
			}
		}
		ptx::NamedBarrierSync<1, 256>();
		{ // <= 2 items x 256 columns: thread -> columns tid, tid + 256; all routes' loads in flight
#pragma unroll
			for (i32 i = 0; i < 2; ++i)
			{
				const i32 k = tid + 256 * i;
				f32 combined = 0.f;
#pragma unroll
				for (i32 route = 0; route < 8; ++route)
				{
					if (route < routes)
					{
						combined += route_scales[route] * polled[2 * route + i];
					}
				}
				if (k < seq.unpooler_count * 256)
				{
					activations[k] = __float2bfloat16_rn(combined);
				}
			}
		}
		ptx::NamedBarrierSync<1, 256>();
	}
	// Stage 9. final boundary (owners)
	__device__ __forceinline__ void StageFinalBoundary(const Params& params, const LayerCall& call)
	{
		const i32 tid = call.tid, cta = call.cta;
		f32* columns = reinterpret_cast<f32*>(smem + SMEM_COLUMNS);
		if (cta < OWNER_CTAS)
		{
			// weights / s1 of the 1024 unpooled columns first (independent of the wait), then unpooler_acc after CounterUnpooler
			const i32 column4 = 4 * tid;
			const float4 w4 = __ldg(reinterpret_cast<const float4*>(params.w_post_ffn + column4));
			const float4 beta4 = __ldg(reinterpret_cast<const float4*>(params.beta2 + column4));
			const float4 alpha4 = __ldg(reinterpret_cast<const float4*>(params.alpha2 + column4));
			// s1_unpooled has no sentinel and no barrier of its own. Warps 0-1 of owners
			// 0..15 store it plain, then pass named barrier 1 ahead of SMEM_H_READY; the
			// KV warp reads that flag, and its later AddRelease of CounterPooler, which
			// every reader waited for in WaitRouteAndPooler, is the first global barrier
			// behind the stores. So this order is another warp's barrier covering plain
			// stores, the reliance AddRelease states, and PTX gives no synchronizes-with
			// chain for it. A read that still raced would take this parity's previous
			// value (the region is not re-armed), with nothing reported.
			const float4 s1_quad = __ldcg(reinterpret_cast<const float4*>(call.s1_unpooled + column4));
			const f32 moment_b = tid < OWNER_CTAS ? PollSentinel(call.moment_b + tid, call.err) : 0.f;
			f32 w_next0 = 0.f, beta0 = 0.f, w_ffn0 = 0.f;
			if (tid < 64)
			{
				const i32 col = 64 * cta + tid;
				w_next0 = __ldg(params.w_next + col);
				if (col < 1024)
				{
					beta0 = __ldg(params.beta2 + col);
					w_ffn0 = __ldg(params.w_post_ffn + col);
				}
			}
			ConsumersWait(call.counters + CounterUnpooler, GRID_CTAS, call.err);
			f32 unpooler0 = 0.f;
			if (tid < 64 && 64 * cta + tid < 1024)
			{
				unpooler0 = __ldcg(call.unpooler_acc + 64 * cta + tid);
			}
			const float4 unpooler4 = __ldcg(reinterpret_cast<const float4*>(call.unpooler_acc + column4));
			const f32 u0 = unpooler4.x * w4.x, u1 = unpooler4.y * w4.y, u2 = unpooler4.z * w4.z, u3 = unpooler4.w * w4.w;
			const f32 bu0 = beta4.x * u0, bu1 = beta4.y * u1, bu2 = beta4.z * u2, bu3 = beta4.w * u3;
			const f32 U = u0 * u0 + u1 * u1 + u2 * u2 + u3 * u3;
			const f32 C2 = alpha4.x * s1_quad.x * bu0 + alpha4.y * s1_quad.y * bu1 + alpha4.z * s1_quad.z * bu2 + alpha4.w * s1_quad.w * bu3;
			const f32 D2 = bu0 * bu0 + bu1 * bu1 + bu2 * bu2 + bu3 * bu3;
			const float4 moments = ConsumerSum4<CONSUMER_WARPS>(make_float4(U, C2, D2, moment_b));
			const f32 rf = rsqrtf(moments.x * (1.f / HIDDEN_DIM) + 1e-8f);
			const f32 r2 = rsqrtf((moments.w + 2.f * rf * moments.y + rf * rf * moments.z) * (1.f / HIDDEN_DIM) + 1e-5f);
			if (tid < 64)
			{
				const i32 col = 64 * cta + tid;
				f32 s2 = columns[256 + tid] * columns[64 + tid];
				if (col < 1024)
				{
					s2 += beta0 * rf * unpooler0 * w_ffn0;
				}
				params.out_stream[col] = s2;
				params.out_x[col] = __float2bfloat16_rn(r2 * s2 * w_next0);
			}
		}
	}
	__global__ void __launch_bounds__(CTA_THREADS, 1) SlidingDecodeLayerKernel(const __grid_constant__ Params params)
	{
		const i32 tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
		const i32 cta = blockIdx.x;
		if (tid == 0)
		{
			InitSharedMemory();
		}
		__syncthreads();
		if (warp == PRODUCER_WARP)
		{
			ProducerLoop(params);
			return;
		}
		const u32 epoch = *(volatile const u32*)params.workspace;
		const i32 parity = epoch & 1;
		u32* this_set = params.workspace + WS_EPOCH_PAD + parity * WS_PARITY_WORDS;
		u32* other_set = params.workspace + WS_EPOCH_PAD + (parity ^ 1) * WS_PARITY_WORDS;
		u32* counters = this_set + WS_COUNTERS;
		u32* err = counters + CounterError;
		f32* qkv = reinterpret_cast<f32*>(this_set + WS_QKV);
		f32* o_acc = reinterpret_cast<f32*>(this_set + WS_O_ACC);
		f32* l_acc = reinterpret_cast<f32*>(this_set + WS_L_ACC);
		f32* owner_slots = reinterpret_cast<f32*>(this_set + WS_OWNER_SLOTS);
		f32* moment_b = reinterpret_cast<f32*>(this_set + WS_MOMENT_B);
		f32* unit_squares = reinterpret_cast<f32*>(this_set + WS_UNIT_SQUARES);
		f32* logits = reinterpret_cast<f32*>(this_set + WS_LOGITS);
		f32* pooler_acc = reinterpret_cast<f32*>(this_set + WS_POOLER_ACC);
		f32* unpooler_acc = reinterpret_cast<f32*>(this_set + WS_UNPOOLER_ACC);
		f32* s1_unpooled = reinterpret_cast<f32*>(this_set + WS_S1_UNPOOLED);
		u32* route_words = this_set + WS_ROUTE_INFO;
		__nv_bfloat16* intermediate = reinterpret_cast<__nv_bfloat16*>(this_set + WS_INTERMEDIATE);
		f32* expert_out = reinterpret_cast<f32*>(this_set + WS_EXPERT_OUT);
		const u32 scale_mul = 16u + (u32)params.runtime_zero; // runtime_zero is always 0: ptx::ScalePair needs 16 opaque, to stay an IMAD
		const i32 seq_len = params.seq_lens[0];
		const i32 window_lo = params.window ? max(0, seq_len + 1 - params.window) : 0;

		const LayerCall call{ tid, lane, warp, cta, other_set, counters, err, qkv, o_acc, l_acc, moment_b, unit_squares, logits, pooler_acc, unpooler_acc,
			s1_unpooled, route_words, expert_out, seq_len, window_lo };
		if (warp == KV_WARP)
		{
			if (cta < ATTENTION_CTAS)
			{
				// warm SMSP 2's instruction cache with the attention code (a dry pass) while the memory system is still
				// idle; the tile warps run it later, under the weight stream, when a cold line costs more
				GatherTileAndRelease(params, call);
				AttentionTile(MakeTileConstants(params, call, false), qkv, o_acc, l_acc, seq_len, window_lo, true);
			}
			LoadPostExpertNorm(params, call);
			// warm-up of the expert-unit code, on this warp's SMSP; for the other SMSPs' warps it brings the lines only as
			// far as the cache levels they share (first units otherwise run from a cold i-cache under the stream)
			ConsumeExpertUnit(scale_mul, 0, 0, 0, 1, 0, intermediate, err, true);
			ConsumeExpertUnit(scale_mul, 0, 1, 0, 1, 0, intermediate, err, true);
			CorrectPoolerEscapes(params, call);
			ItemSeq pooler_seq;
			MakeItemSeq(pooler_seq, cta, 0);
			EpiloguePoolerStage(pooler_seq.pooler_first, pooler_seq.pooler_first + pooler_seq.pooler_count, pooler_acc);
			ReleasePoolerCounter(call);
			WaitRouteInfo(call);
			ItemSeq seq;
			MakeItemSeq(seq, cta, reinterpret_cast<volatile i32*>(smem + SMEM_ROUTE_INFO)[0]);
			const ExpertEpilogueContext expert_ctx{ expert_out, unit_squares, intermediate, params.scale_w13, params.scale_w2 };
			EpilogueExpertUnit(0, seq.w13_first, seq.w13_first + seq.w13_count, 0, expert_ctx);
			EpilogueExpertUnit(1, seq.w2_first, seq.w2_first + seq.w2_count, seq.w13_count, expert_ctx);
			return;
		}
		if (warp == HELPER_WARP)
		{
			CorrectQkvEscapes(params, call);
			if (cta < ATTENTION_CTAS)
			{ // ... which CounterQkv waits for; then the i-cache warm-up of the attention tile on SMSP 1
				if (lane == 0)
				{
					*reinterpret_cast<volatile u32*>(smem + SMEM_QKV_ESCAPED) = 1u;
				}
				AttentionTile(MakeTileConstants(params, call, false), qkv, o_acc, l_acc, seq_len, window_lo, true);
			}
			RearmOtherParity(call);
			ConsumerReleaseSignallerLoop();
			return;
		}

		// Consumers
		// Stage 1. qkv (12-bit: all of x, bf16 [8192], in SMEM_STAGED_X..SMEM_ACTIVATIONS)
#pragma unroll
		for (i32 k = tid; k < HIDDEN_DIM / 8; k += CONSUMER_THREADS)
		{
			CpAsync16(smem + SMEM_STAGED_X + k * 16, params.x + k * 8);
		}
		ptx::CpAsyncCommit();
		ItemSeq seq;
		MakeItemSeq(seq, cta, 0);
		i32 ring_pos = 0, signal = 0;
		__nv_bfloat16* activations = reinterpret_cast<__nv_bfloat16*>(smem + SMEM_ACTIVATIONS);
		f32* columns = reinterpret_cast<f32*>(smem + SMEM_COLUMNS);
		ring_pos = ConsumePackedQkvStages(ring_pos, seq.qkv_first, seq.qkv_first + seq.qkv_count, qkv, params.qkv_base4);
		SignalQkvDone(call, signal);
		StageAttention(params, call, signal);
		ring_pos = ConsumePackedQkvStages(ring_pos, seq.gate_first, seq.gate_first + seq.gate_count, qkv, params.qkv_base4);
		SignalCounter(counters + CounterQkvGate, signal);

		i32 col_begin, col_end;
		ColumnRange(cta, col_begin, col_end);
		f32* s_weighted = reinterpret_cast<f32*>(smem + SMEM_PARTIALS);
		f32* b_weighted = s_weighted + 1024;
		f32* h32 = reinterpret_cast<f32*>(smem + SMEM_KV_TILE + 16384);                // 4 KB
		__nv_bfloat16* h16 = reinterpret_cast<__nv_bfloat16*>(smem + SMEM_ACTIVATIONS); // 2 KB
		BoundaryInputs(params.stream, params.alpha1, params.beta1, params.alpha2, params.w_pre_ffn, tid, CONSUMER_THREADS);
		// Stage 3. o-proj (owners): o_in = rms(o / l) * sigmoid(gate); publish {a[64], A, B, C, D}
		if (cta < OWNER_CTAS)
		{
			const f32 v_scale = __ldg(params.v_scale);
			ConsumersWait(counters + CounterAttention, ATTENTION_CTAS, err);
			ConsumersWait(counters + CounterQkvGate, GRID_CTAS, err);
			const i32 head = tid >> 4, head_column = (tid & 15) * 4;
			OutputProjectionInput(o_acc + head * 64 + head_column, l_acc + head, qkv + 1280 + head * 64 + head_column,
				reinterpret_cast<__nv_bfloat16*>(smem + SMEM_O_INPUT) + head * 64 + head_column, v_scale);
			ptx::NamedBarrierSync<1, 256>();
			ring_pos = ConsumeOProjItems(ring_pos, seq.o_count);
			float4 moments = make_float4(0.f, 0.f, 0.f, 0.f);
			if (tid < 64)
			{
				const f32 o_value = columns[tid], alpha_s = columns[128 + tid], beta_o = columns[192 + tid] * o_value;
				moments = make_float4(o_value * o_value, alpha_s * alpha_s, alpha_s * beta_o, beta_o * beta_o);
				StoreWord(owner_slots + cta * 64 + tid, __float_as_uint(o_value));
			}
			// slots 12, 13 (+192 B): the boundary's reduction stores slots 0..3
			// right behind this one, with no barrier in between, so a delayed
			// warp 0 could read warp 1's next sum, the wrong moments, if they
			// shared slots. Owners only: the top-8's scratch (+128 .. +196 B)
			// is on CTA 131; route_scales (+64 B) comes later.
			moments = ConsumerSum4<2, 12>(moments);
			if (tid == 0)
			{
				// The vector store is not an atomic four-word publication.
				// Readers still check each word for its sentinel.
				asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};" ::"l"(owner_slots + OWNER_CTAS * 64 + cta * 4),
					"r"(__float_as_uint(moments.x)), "r"(__float_as_uint(moments.y)), "r"(__float_as_uint(moments.z)),
					"r"(__float_as_uint(moments.w))
					: "memory");
			}
		}
		// Stage 4. boundary 1, computed locally: h for this CTA's router + pooler K range
		{
			// Poll only the owners' moments (128 threads x 16 B): 12 more
			// polled words per thread make ~1.6 MB per pass of sentinel reads
			// under the stream. An owner publishes its moments after its a
			// values, so the a values below are nearly always there on the first
			// read.
			float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
			if (tid < OWNER_CTAS)
			{
				uint4 moment_words = LoadRelaxedV4(owner_slots + OWNER_CTAS * 64 + tid * 4);
				u32 polls = 0;
				while (moment_words.x == SENTINEL || moment_words.y == SENTINEL || moment_words.z == SENTINEL || moment_words.w == SENTINEL)
				{
					if (++polls > (1u << 22))
					{
						atomicExch(err, 2u);
						break;
					}
					moment_words = LoadRelaxedV4(owner_slots + OWNER_CTAS * 64 + tid * 4);
				}
				sum = make_float4(__uint_as_float(moment_words.x), __uint_as_float(moment_words.y), __uint_as_float(moment_words.z), __uint_as_float(moment_words.w));
			}
			sum = ConsumerSum4<OWNER_CTAS / 32>(sum);
			const f32 ra = rsqrtf(sum.x * (1.f / HIDDEN_DIM) + 1e-8f);
			const f32 rs = rsqrtf((sum.y + 2.f * ra * sum.z + ra * ra * sum.w) * (1.f / HIDDEN_DIM) + 1e-5f);
			const i32 col = col_begin + 4 * tid, local_column = 4 * tid;
			if (col < col_end)
			{
				uint4 words = LoadRelaxedV4(owner_slots + col);
				u32 polls = 0;
				while (words.x == SENTINEL || words.y == SENTINEL || words.z == SENTINEL || words.w == SENTINEL)
				{
					if (++polls > (1u << 22))
					{
						atomicExch(err, 2u);
						break;
					}
					words = LoadRelaxedV4(owner_slots + col);
				}
				const float4 stream4 = *reinterpret_cast<const float4*>(s_weighted + local_column);
				const float4 beta4 = *reinterpret_cast<const float4*>(b_weighted + local_column);
				const float4 h4 =
					make_float4(rs * (stream4.x + beta4.x * ra * __uint_as_float(words.x)), rs * (stream4.y + beta4.y * ra * __uint_as_float(words.y)),
						rs * (stream4.z + beta4.z * ra * __uint_as_float(words.z)), rs * (stream4.w + beta4.w * ra * __uint_as_float(words.w)));
				*reinterpret_cast<float4*>(h32 + local_column) = h4;
				*reinterpret_cast<uint2*>(h16 + local_column) = make_uint2(ptx::PackBf16(h4.x, h4.y), ptx::PackBf16(h4.z, h4.w));
			}
			if (cta < OWNER_CTAS)
			{
				ColumnOwnerResidual(call, ra);
			}
			ptx::NamedBarrierSync<1, 256>();
		}
		if (tid == 0)
		{
			__threadfence_block();
			*reinterpret_cast<volatile u32*>(smem + SMEM_H_READY) = (u32)col_begin + 1u;
		}
		// Stage 5. router (fp32, k-major items) -> logits (red-all) ; top-8 on the last CTA
		ring_pos = ConsumeRouterItems(ring_pos, seq.router_first, seq.router_first + seq.router_count, logits, h32, col_begin);
		SignalCounter(counters + CounterRouter, signal);
		if (cta == GRID_CTAS - 1)
		{
			RouteTopExperts(params, call);
			SignalCounter(counters + CounterRoute, signal);
		}
		// Stage 6. pooler (k-major items, h16 local)
		ring_pos = ConsumePackedPoolerUnits(ring_pos, seq.pooler_first, seq.pooler_first + seq.pooler_count, h16, col_begin, params.pooler_base4);

		// Stage 7. experts
		i32* route_info = reinterpret_cast<i32*>(smem + SMEM_ROUTE_INFO);
		WaitRouteAndPooler(params, call);
		const i32 routes = route_info[0];
		MakeItemSeq(seq, cta, routes);
		StagePreExpertNorm(call);
		ring_pos = ConsumeExpertUnit(scale_mul, ring_pos, 0, seq.w13_first, seq.w13_first + seq.w13_count, 0, intermediate, err, false);
		ring_pos = ConsumeExpertUnit(scale_mul, ring_pos, 1, seq.w2_first, seq.w2_first + seq.w2_count, seq.w13_count, intermediate, err, false);

		StageUnpoolerInput(call, seq, routes);
		ring_pos = ConsumeDenseGemmUnits(ring_pos, 16, seq.unpooler_first, seq.unpooler_first + seq.unpooler_count, unpooler_acc);
		SignalCounter(counters + CounterUnpooler, signal);

		StageFinalBoundary(params, call);
		if (tid == 0)
		{
			reinterpret_cast<unsigned long long*>(smem + SMEM_SIGNAL_RING)[signal & 7] = 0ull;
		}
		__syncwarp();
		if (lane == 0)
		{
			ptx::MbarArrive(SignalBar(signal));
		}
		ptx::NamedBarrierSync<1, 256>();
		// the launch's epoch: one CTA's relaxed store (the next call's launch
		// starts after this one's completion)
		if (tid == 0 && cta == 0)
		{
			ptx::StoreRelaxed(params.workspace, epoch + 1);
		}
	}
} // namespace sliding_decode_layer

// Host
void LaunchSlidingDecodeLayer(std::vector<torch::Tensor> weights, std::vector<torch::Tensor> inputs, std::vector<torch::Tensor> outputs, torch::Tensor workspace,
	std::vector<double> config)
{
	sliding_decode_layer::Params params;
	params.weights_qkv = (const u8*)weights[0].data_ptr();
	params.qkv_escapes = (const int2*)weights[1].data_ptr();
	params.qkv_pitch = (i32)config[7];
	params.qkv_base4 = (u32)(int64_t)config[6];
	params.weights_o = (const u8*)weights[2].data_ptr();
	params.weights_router = (const f32*)weights[3].data_ptr();
	params.weights_unpooler = (const u8*)weights[4].data_ptr();
	params.weights_pooler = (const u8*)weights[5].data_ptr();
	params.pooler_base4 = (u32)(int64_t)config[5];
	params.pooler_escapes = (const int4*)weights[6].data_ptr();
	params.pooler_esc_offsets = (const i32*)weights[7].data_ptr();
	params.expert_w13 = (const u8*)weights[8].data_ptr();
	params.expert_w2 = (const u8*)weights[9].data_ptr();
	params.scale_w13 = (const f32*)weights[10].data_ptr();
	params.scale_w2 = (const f32*)weights[11].data_ptr();
	params.w_post_expert = (const __nv_bfloat16*)weights[12].data_ptr();
	params.w_pre_expert = (const f32*)weights[13].data_ptr();
	params.alpha1 = (const f32*)weights[14].data_ptr();
	params.beta1 = (const f32*)weights[15].data_ptr();
	params.alpha2 = (const f32*)weights[16].data_ptr();
	params.beta2 = (const f32*)weights[17].data_ptr();
	params.w_pre_ffn = (const f32*)weights[18].data_ptr();
	params.w_post_ffn = (const f32*)weights[19].data_ptr();
	params.w_next = (const f32*)weights[20].data_ptr();
	params.router_bias = (const f32*)weights[21].data_ptr();
	params.inv_freq = (const f32*)weights[22].data_ptr();
	params.stream = (const f32*)inputs[0].data_ptr();
	params.x = (const __nv_bfloat16*)inputs[1].data_ptr();
	params.k_cache = (u8*)inputs[2].data_ptr();
	params.v_cache = (u8*)inputs[3].data_ptr();
	params.cache_loc = (const int64_t*)inputs[4].data_ptr();
	params.page_table = (const i32*)inputs[5].data_ptr();
	params.seq_lens = (const i32*)inputs[6].data_ptr();
	params.k_scale = (const f32*)inputs[7].data_ptr();
	params.v_scale = (const f32*)inputs[8].data_ptr();
	params.local_start = (const i32*)inputs[9].data_ptr();
	params.out_x = (__nv_bfloat16*)outputs[0].data_ptr();
	params.out_stream = (f32*)outputs[1].data_ptr();
	params.out_ids = (i32*)outputs[2].data_ptr();
	params.workspace = (u32*)workspace.data_ptr();
	params.window = (i32)config[0];
	params.rope = (i32)config[1];
	params.page_size = (i32)config[2];
	params.sm_scale = (f32)config[3];
	params.qk_factor = (f32)config[4];
	params.runtime_zero = 0;
	auto stream = at::cuda::getCurrentCUDAStream();
	// cooperative: the whole grid is co-resident (the kernel's grid barriers); InitSlidingDecodeLayer set the dynamic smem limit
	const okc::LaunchSpec spec{ dim3(sliding_decode_layer::GRID_CTAS), dim3(sliding_decode_layer::CTA_THREADS), sliding_decode_layer::SMEM_BYTES, stream, false, dim3(1), true };
	const cudaError_t status = okc::Launch(sliding_decode_layer::SlidingDecodeLayerKernel, spec, params);
	TORCH_CHECK(status == cudaSuccess, "sliding decode layer launch: ", cudaGetErrorString(status));
}

int64_t InitSlidingDecodeLayer()
{
	cudaFuncSetAttribute(sliding_decode_layer::SlidingDecodeLayerKernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sliding_decode_layer::SMEM_BYTES);
	return sliding_decode_layer::SMEM_BYTES;
}
int64_t WorkspaceWords()
{
	return sliding_decode_layer::WS_EPOCH_PAD + 2 * sliding_decode_layer::WS_PARITY_WORDS;
}
// [epoch pad, words per parity set, first sentinel word, end of sentinel words] (per set): prepare() must arm
// [WS_ZEROED_END, WS_SENTINEL_END) of BOTH sets with 0xFFFFFFFF (the kernel only re-arms the other parity's set)
std::vector<int64_t> WorkspaceLayout()
{
	return { sliding_decode_layer::WS_EPOCH_PAD, sliding_decode_layer::WS_PARITY_WORDS, sliding_decode_layer::WS_ZEROED_END, sliding_decode_layer::WS_SENTINEL_END };
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
	m.def("launch", &LaunchSlidingDecodeLayer);
	m.def("init", &InitSlidingDecodeLayer);
	m.def("workspace_words", &WorkspaceWords);
	m.def("workspace_layout", &WorkspaceLayout);
}

'''
)


def _sliding_layer_workspace(extension, dev):
    """Workspace: zeros, with the sentinel words of BOTH parity sets armed (0xFFFFFFFF). The kernel re-arms only the
    other parity's set, so without this the very first call reads zeros as published data."""
    workspace = torch.zeros((extension.workspace_words(),), dtype=torch.int32, device=dev)
    pad, set_words, first_sentinel, end_sentinel = [int(v) for v in extension.workspace_layout()]
    for parity in (0, 1):
        workspace[pad + parity * set_words + first_sentinel : pad + parity * set_words + end_sentinel] = -1
    return workspace


def _sliding_layer_pack_pooler(w, dev):
    """The pooler [4096, 8192] in the sliding-layer kernel's 12-bit items, or None with too many escapes. For 32-row block b, k-step j,
    in mma m16n8k16 A-fragment order:
        [32 lanes][2 tiles x 8 low bytes]
        [32 lanes][2 tiles x 4 code bytes]: byte j of a fragment = code(e=j) | code(e=j+4) << 4, code = (sign << 3) | (exp>>1 - exponent_base)
    An escape packs as code 0, low byte 0, so it decodes to the window base, and is corrected by an entry {row, k, f32 bits of
    w_true - w_dec, 0}. An escape more than about 17 exponents below the base or 23 above it does not fit one FP32 difference: it
    gets a second entry with the rest, so the table sums back to the weight. The kernel's own adds are FP32 in arrival order, so
    that rest, under half an FP32 ulp of the larger of w_true and w_dec times |h[k]|, rounds away in nearly every order and
    the row is off by up to that much per entry. Returns (bytes, the entries grouped by the CTA that owns item (k // 512) * 128 + row // 32, their per-CTA offsets, the window
    base replicated in 4 bytes)."""
    n_blocks, k_steps = 128, 512
    frags = w.view(n_blocks, 2, 2, 8, k_steps, 2, 4, 2).permute(0, 4, 1, 3, 6, 5, 2, 7).contiguous().view(-1)
    bits, _, low, exponent_base, _, code, is_escape = _packed12_fields(frags)
    n_escapes = int(is_escape.sum())
    if n_escapes > bits.numel() // _packed12_MAX_ESCAPE_DENOMINATOR:
        return None
    code_nibbles = torch.where(is_escape, 0, code).view(n_blocks, k_steps, 2, 32, 2, 4)
    low = (
        torch.where(is_escape, 0, low)
        .view(n_blocks, k_steps, 2, 32, 8)
        .permute(0, 1, 3, 2, 4)
        .to(torch.uint8)
    )
    code = (
        (code_nibbles[:, :, :, :, 0] | (code_nibbles[:, :, :, :, 1] << 4))
        .permute(0, 1, 3, 2, 4)
        .to(torch.uint8)
    )
    packed = (
        torch.cat([low.reshape(n_blocks, k_steps, -1), code.reshape(n_blocks, k_steps, -1)], dim=2)
        .contiguous()
        .view(-1)
    )
    base_bytes = exponent_base * _packed12_BASE4_REPLICATE
    n_ctas = 132  # the kernel's GRID_CTAS
    escape_offsets = torch.zeros(n_ctas + 1, dtype=torch.int32, device=dev)
    if n_escapes == 0:
        return packed, torch.zeros((1, 4), dtype=torch.int32, device=dev), escape_offsets, base_bytes
    idx = is_escape.nonzero().flatten()
    element, lane, tile = idx % 8, (idx // 8) % 32, (idx // 256) % 2
    k_step, block = (idx // 512) % k_steps, idx // (512 * k_steps)
    row = block * 32 + tile * 16 + lane // 4 + 8 * ((element // 2) % 2)
    k = k_step * 16 + 8 * (element // 4) + 2 * (lane % 4) + element % 2
    exact = bits[idx].to(torch.int16).view(torch.bfloat16).float()  # exact (bf16 -> fp32)
    decoded = (
        torch.tensor([exponent_base << 8], dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
        .float()
        .item()
    )
    delta = (exact - decoded).contiguous()
    rest = exact.double() - (decoded + delta.double())  # (in this order, exact in FP64)
    rounded = rest != 0  # (the same (row, k) twice: the kernel adds every entry)
    if rounded.any():
        row, k, block = (
            torch.cat([row, row[rounded]]),
            torch.cat([k, k[rounded]]),
            torch.cat([block, block[rounded]]),
        )
        delta = torch.cat([delta, rest[rounded].float()])
    item = (k // 512) * 128 + block
    # CTA c < 131
    bounds = torch.tensor([(2048 * c) // (n_ctas - 1) for c in range(n_ctas)], dtype=torch.int64, device=dev)
    cta = torch.searchsorted(bounds, item, right=True) - 1
    order = torch.argsort(cta, stable=True)
    escape_entries = torch.stack(
        [
            row[order].int(),
            k[order].int(),
            delta[order].view(torch.int32),
            torch.zeros_like(row[order]).int(),
        ],
        1,
    ).contiguous()
    escape_offsets[1:] = torch.cumsum(torch.bincount(cta, minlength=n_ctas), 0).int()
    return packed, escape_entries, escape_offsets, base_bytes


def _sliding_layer_prepare(weights, st):
    """None when the qkv has no 12-bit stream or the pooler no 12-bit copy (this kernel streams both) or the expert scales are
    not PRMT-exact: T = 1 sliding then runs the chain."""
    qkv_packed = None if st["skinny_gemm"] is None else st["skinny_gemm"].get(("qkv_gate", 8))
    pooler = _sliding_layer_pack_pooler(weights["pooler"].contiguous(), weights["pooler"].device)
    expert_stream = st["expert_stream"]
    if qkv_packed is None or pooler is None or expert_stream["exact"]:
        return None
    extension = _EXT["sliding_decode_layer"]
    extension.init()
    dev = weights["qkv_gate"].device
    router_kmajor = (
        weights["router"].float().contiguous().view(16, 16, 16, 512).permute(2, 0, 1, 3).contiguous().view(-1)
    )
    pooler_packed, pooler_escapes, pooler_escape_offsets, pooler_base_bytes = pooler
    return {
        "pooler_base_bytes": pooler_base_bytes,
        # q/k/v + gate: the chain's 12-bit qkv stream and escape table; qkv_packed = (index, stream, table, table rows, base_bytes)
        "qkv_base_bytes": qkv_packed[4],
        "qkv_table_pitch": qkv_packed[3],
        # in the order of the kernel's Params
        "tensors": [
            qkv_packed[1],
            qkv_packed[2],
            st["o_mma_tiles"],
            router_kmajor,
            st["unpooler_mma_tiles"],
            pooler_packed,
            pooler_escapes,
            pooler_escape_offsets,
            expert_stream["w13"],
            expert_stream["w2"],
            expert_stream["w13_gs"],
            expert_stream["w2_gs"],
            expert_stream["norm_weight"],
            st["pre_expert_norm"],
            st["alpha1"],
            st["beta1"],
            st["alpha2"],
            st["beta2"],
            st["pre_ffn_norm"],
            st["post_ffn_norm"],
            st["next_pre_attn_norm"],
            st["bias"],
            st["inv_freq"],
        ],
        "workspace": _sliding_layer_workspace(extension, dev),
    }


def _sliding_layer_applies(cfg):
    # decode 1 sliding only (full layers run the chain, faster there)
    return cfg["tokens"] == 1 and cfg["window"] == 2048


def prepare(weights):
    """Repacks the weights for every path and arms the workspaces; no kernel runs on them except the pinned GEMM's synthetic check."""
    st = _layer_prepare(weights)
    st["sliding_decode_layer"] = _sliding_layer_prepare(weights, st)
    torch.cuda.synchronize()
    return st


def kernel_fn(data, state):
    cfg = data["config"]
    sliding_state = state["sliding_decode_layer"]
    if sliding_state is None or not _sliding_layer_applies(cfg):
        return (
            _wide_kernel_fn(data, state)
            if cfg["tokens"] > CHAIN_MAX_TOKENS
            else _chain_kernel_fn(data, state)
        )
    dev = data["stream"].device
    out_hidden = torch.empty((1, 8192), dtype=torch.bfloat16, device=dev)
    out_stream = torch.empty((1, 8192), dtype=torch.float32, device=dev)
    topk_ids = torch.empty((1, 8), dtype=torch.int32, device=dev)
    inputs = [
        data["stream"],
        data["attn_input"],
        data["k_cache"],
        data["v_cache"],
        data["cache_loc"],
        data["page_table"],
        data["seq_lens"],
        data["k_scale"],
        data["v_scale"],
        data["local_start"],
    ]
    config_values = [
        float(cfg["window"]),
        1.0 if cfg["rope_theta"] else 0.0,
        float(cfg["page_size"]),
        float(cfg["sm_scale"]),
        float(cfg["qk_scale_factor"]),
        float(sliding_state["pooler_base_bytes"]),
        float(sliding_state["qkv_base_bytes"]),
        float(sliding_state["qkv_table_pitch"]),
    ]
    _EXT["sliding_decode_layer"].launch(
        sliding_state["tensors"],
        inputs,
        [out_hidden, out_stream, topk_ids],
        sliding_state["workspace"],
        config_values,
    )
    return out_hidden, out_stream, topk_ids


# Every native extension, built at import and concurrently (one nvcc / g++
# process each), so prepare() never compiles and the cold build costs the
# slowest extension.
_EXT = _extension_build_all(
    "muse_decode_layer",
    {
        "boundary": lambda name: _extension_build(name, "", _BOUNDARY_SOURCE),
        "self_gather": lambda name: _extension_build(
            name, _SELF_GATHER_DECLARATIONS, _SELF_GATHER_SOURCE, ["decode_attention_run"]
        ),
        "expert_stream": lambda name: _extension_build(
            name, _EXPERT_DECLARATIONS, _EXPERT_STREAM_SOURCE, ["expert_stream_run"]
        ),
        "sliding_decode_layer": lambda name: _extension_build(name, "", _SLIDING_LAYER_SOURCE),
        # What decode 16 and 32 full (q_len 1 flat) and decode 1 full (MODE 11) run, plus the plain
        # modes every other shape falls back to (q_len 1 MODE 1, q_len 8 MODE 1 and 3).
        # Mode masks: bit 16 is flat, bit m is MODE m.
        "split_kv_decode": lambda name: _extension_build(
            name,
            _SPLIT_KV_ATTENTION_DECLARATIONS,
            _SPLIT_KV_ATTENTION_SOURCE,
            ["split_kv_attention_run"],
            nvcc=(
                "-O3",
                _extension_SM90A,
                "--expt-relaxed-constexpr",
                "-DSPLIT_KV_ATTENTION_DECODE_MODES=0x10802u",
                "-DSPLIT_KV_ATTENTION_VERIFY_MODES=0xau",
                "-DSPLIT_KV_ATTENTION_PRE_WAIT_KV",
                "-DSPLIT_KV_ATTENTION_TWO_CTAS_PER_SM",
                "-DSPLIT_KV_ATTENTION_FLAT_EARLY_O_PROJECTION",
            ),
        ),
        # The code-space P build: q_len 8 flat for full layers at T = 128 and 256, MODE 11 for
        # T = 8 full, MODE 3 for T = 128 and 256 sliding.
        "split_kv_verify": lambda name: _extension_build(
            name,
            _SPLIT_KV_ATTENTION_DECLARATIONS,
            _SPLIT_KV_ATTENTION_SOURCE,
            ["split_kv_attention_run"],
            nvcc=(
                "-O3",
                _extension_SM90A,
                "--expt-relaxed-constexpr",
                "-DSPLIT_KV_ATTENTION_CODE_SPACE_P",
                "-DSPLIT_KV_ATTENTION_VERIFY_MODES=0x10808u",
            ),
        ),
        # --threads is nvcc's parallel device compile: it affects build time only.
        "expert_static": lambda name: _extension_build(
            name,
            _EXPERT_DECLARATIONS,
            _EXPERT_STATIC_SOURCE,
            ["expert_static_run", "expert_static_two_tile_run"],
            nvcc=(
                "-O3",
                _extension_SM90A,
                "--threads=4",
            ),
        ),
        "expert_wgmma": lambda name: _extension_build(
            name,
            _EXPERT_DECLARATIONS,
            _EXPERT_WGMMA_SOURCE,
            ["expert_wgmma_run"],
            nvcc=("-O3", _extension_SM90A, "-DEXPERT_WGMMA_SMALL_EXPERT_TOKENS=40"),
        ),
        "skinny_gemm": lambda name: _extension_build(
            name,
            _SKINNY_GEMM_DECLARATIONS,
            _SKINNY_GEMM_SOURCE,
            ["skinny_gemm_run", "skinny_gemm_pooler_router_run", "skinny_gemm_fits", "skinny_gemm_geometry"],
            nvcc=("-O3", "-std=c++20", _extension_SM90A),
            **_extension_TORCH_FREE,
        ),
        "cublaslt": lambda name: _extension_build(
            name,
            _CUBLASLT_SOURCE,
            functions=["cublaslt_config", "cublaslt_check", "cublaslt_run"],
            **_extension_CUBLASLT,
        ),
        "wide_gemm": lambda name: _extension_build(
            name,
            _WIDE_GEMM_DECLARATIONS,
            _WIDE_GEMM_SOURCE,
            [
                "qkv_gate_split_k_run",
                "packed12_wgmma_run",
                "o_projection_boundary_run",
                "token_pair_boundary_run",
                "token_slice_run",
            ],
            nvcc=("-O3", "-std=c++20", _extension_SM90A),
            **_extension_TORCH_FREE,
        ),
    },
)
##########