# okc: problem=muse_prefill_layer
# Native source below: a "// name" line opens each part, a section label of this one file, not a file to open.
"""Muse Spark prefill decoder layer (H200, sm_90a).

Pipeline per call (one CUDA graph; the native kernels chain by programmatic
dependent launch, PDL, so a kernel can start before its predecessor finishes):
qkv GEMM (torch.mm) -> qk_prep (QK-norm, RoPE, FP8 q, FP8 K/V cache stores) ->
attention (K/V staging + FP8 attention with the RMSNorm * sigmoid(gate) epilogue
fused) -> o GEMM -> boundary 1 (also zeroes the MoE counters) -> router GEMM +
top-8 on a side stream || pooler GEMM -> gather + plan -> fused persistent NVFP4
expert kernel (both GEMMs) -> Triton combine -> unpooler GEMM -> boundary 2.

Attention: f16 QK^T accumulators; P as e4m3 codes from one fma.rn.f16x2 per two
scores ("code-space P": a piecewise-linear exp2 computed directly as the e4m3 bit
pattern; the softmax denominator sums the same e4m3 P). P.V(t-1) runs on the
tensor cores during softmax(t), and on full layers QK(t+1) does too. Sliding
layers run a persistent kernel; at batch 1 and q_len up to 754 each item's keys
split over a 2-CTA cluster, merged through distributed shared memory. Full layers
run one causal kernel with key splits from a wave model (_attention_plan; a wave
is one round of CTAs over the SMs).
The o / unpooler GEMMs at exactly T = 753 / 3012 are TMA + wgmma kernels
(_WGMMA_GEMM_SOURCE); the others, and those two at any other T, are torch.mm or a
cuBLASLt algorithm pinned for one exact T.
All CUDA / C++ is compiled at import, concurrently; the Triton combine on its first
launch.
"""

# Accuracy and determinism: the approximations this file makes, by kernel.
#
# Allowed by the published rules (Restrictions):
# - q rounded to FP8 E4M3, as SGLang's FA3 kernel: QkPrepKernel.
# - QK^T accumulated in FP16: AttentionSlidingKernel, AttentionCausalKernel. P.V
#   accumulates in FP32.
# - P in FP8 E4M3, "at any power-of-two scale", exp2 by "bit manipulation", from the
#   FP16 score, same two kernels: the code byte is round(8 (z + 7)) for P = 2^z, with
#   8c itself rounded to FP16 (c = sm_scale x qk_scale_factor x log2 e x k scale). So P is linear
#   between powers of two; below 2^-6 the codes are E4M3 subnormals, linear down to
#   code 0 at z = -7. The scale: q = floor(8 m c) / 8, m the row's running maximum in
#   its key split, and z = c s - (q - 8). AttentionSlidingKernel moves q with m, so m
#   maps to 2^8 to 2^8.125; AttentionCausalKernel moves q lazily, so up to about 2^8.5.
#   Keys about 15 log2 units below q get P = 0 and are still multiplied. The softmax
#   denominator is the sum of these same E4M3 values.
# - Fast exp, tanh, rsqrt and the like, accurate to BF16 precision (--use_fast_math):
#   sigmoid in StoreGatedRows, AttentionMergeKernel and ExpertRouteKernel; SiLU as
#   0.5 x (1 + tanh(x / 2)) in ExpertKernel; rsqrt in every RMSNorm, the Triton combine
#   included; divide in O / l and in sigmoid; exp2 of the O rescale and merge factors.
#   RoPE's sin and cos in QkPrepKernel are not among these: double, rounded to FP32. Top-8
#   compares the router's sigmoid plus bias in full FP32: its key rounds nothing.
# - Expert input, SwiGLU product and y in BF16, as SGLang (baseline.py):
#   ExpertGatherKernel, ExpertKernel.
# - Values kept in FP32 where SGLang rounds to BF16 ("BF16 or FP32"): O before its
#   RMSNorm and gate (forward kernels, AttentionMergeKernel); gate and up rows before
#   SwiGLU (ExpertKernel); the post-expert 1 + w (Triton combine).
# - Router weights as a BF16 hi + lo pair with FP32 accumulation, at every token
#   count: router GEMM, ExpertRouteKernel.
# - NVFP4 expert weights repacked losslessly into one layout: _repack_experts. Dense
#   BF16 weights are used as given. ExpertKernel<true> runs when prepare() found every
#   scale byte positive normal, ExpertKernel<false> otherwise: both decode the scales
#   exactly.
#
# Not bitwise repeatable between runs. Organizer, answered in #muse-open-kernel-challenge on
# Slack (Nov 3): "run-to-run nondeterminism as fine as long as calls are within the tolerances".
# torch.mm and cuBLASLt may sum split-K partials in any order; a route's row follows block arrival
# order in ExpertRouteKernel, and narrow tiles group a row's FP32 accumulation
# differently from full ones. A last-bit change can flip a near-tie route.
# AttentionMergeKernel and the 2-CTA sliding merge run in a fixed order.
#
# Failure: the attention and expert waits are unbounded, so a protocol bug hangs until
# the caller's timeout (prefill_device.cuh); the wgmma GEMMs trap. Neither returns a
# wrong result.

import torch
import triton
import triton.language as tl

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


# NVFP4 code words and the scale-byte test of the expert packing, every name prefixed _expert_layout_.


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


def _expert_layout_scales_prmt_exact(*scale_tensors):
    """The PRMT scale build of a kernel's fast path (one byte permute + one IMAD from an E4M3 byte to a BF16 value) is
    exact only when every block-scale byte is a positive normal E4M3 value (0x08..0x7E); otherwise the weights need an
    exact scale decode."""
    for scale in scale_tensors:
        scale_bytes = scale.contiguous().view(torch.uint8)
        if bool(((scale_bytes < 0x08) | (scale_bytes > 0x7E)).any()):
            return False
    return True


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
    workspace=None,
):
    """out = x . W^T on algorithm `words` (w: W [n, k], or W^T [k, n] when layout & 2; FP32 out when out is FP32) on the
    current stream. Returns the cuBLAS status (0: launched).
    The uint8 workspace is optional.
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
        0 if workspace is None else workspace.data_ptr(),
        0 if workspace is None else workspace.numel(),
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
    workspace=None,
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
        workspace,
    ):
        return False
    ref = torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else torch.mm(x, w.t())
    return float((out.float() - ref.float()).abs().max()) <= 2e-2 * float(ref.float().abs().max()) + 1e-3


# Model geometry.
_HIDDEN = 8192
_D_EXPERT = 4096
_TOP_K = 8
_LOCAL_EXPERTS = 32
_QUERY_HEADS, _HEAD_DIM = 16, 64
_Q_SIZE = _QUERY_HEADS * _HEAD_DIM
_LOG2E = 1.4426950408889634
_UNPOOL_SLICE, _SLICED_MAX_T = 1024, 8  # up to this T, this GPU computes only this many unpooler rows
# NVFP4 expert weights: K stages of 64; (n-tile, k-stage) block = 4096 code + 512 scale bytes
_K_STAGES, _WEIGHT_BLOCK = 64, 4608

# Layout constants: 256 is hard-wired on the device too (PlanWarp, ExpertGatherKernel), so these two are not free.
_FULL_TILE_ROWS = 256  # an expert's routes fill tiles of this many rows, then one remainder tile
_MAX_PADDED_ROWS_PER_EXPERT = 256  # per-expert row allowance in the padded row buffer
# from this T the second boundary rebuilds the fp32 stream from the first's RMS factor
_BOUNDARY_RECOMPUTE_MIN_TOKENS = 8192

# Attention. Key tiles of 128; 24 query tokens x 8 heads per CTA (3 consumer warpgroups).
_ATTENTION_KEY_TILE = 128
_ATTENTION_QUERY_BLOCK = 24
_ATTENTION_MAX_SPLITS = 16
_ATTENTION_SPLIT_PENALTY = 0.02  # flat cost of splitting at all in the wave model (the merge pass)
# Forward kernels of a launch, each with a count (_attention_plan, AttentionKind in
# prefill_attention_binding.cu). Sliding layers at batch 1 and q_len up to
# _ATTENTION_SLIDING_SPLIT_MAX_Q_LEN run AttentionSlidingKernel<2>: each item's keys
# split over a 2-CTA cluster, merged through distributed shared memory. Measured 0.7 to
# 3.5% faster at q_len 25..754 with ctx >= 1000, level at ctx 0. The limit is where that
# measurement ends, not a property of the kernel: q_len 755 and up keeps
# AttentionSlidingKernel<1> unmeasured, and the split's grid stays within 132 SMs up to q_len 792.
# Other sliding cases run AttentionSlidingKernel<1> on min(#SMs, items) CTAs, full layers
# the causal kernel (key splits + AttentionMergeKernel when the wave model picks more than one).
_ATTENTION_CAUSAL, _ATTENTION_SLIDING, _ATTENTION_SLIDING_SPLIT = 0, 1, 2
_ATTENTION_SLIDING_SPLIT_MAX_Q_LEN = 754

# Dense GEMMs (cuBLASLt): name -> (state weight [N, K], fp32 output). The router GEMM returns both halves (hi | lo).
_CUBLASLT_GEMMS = {
    "qkv": ("qkv_gate", False),
    "o": ("o", False),
    "router": ("router_hilo", True),
    "pooler": ("pooler", False),
    "unpooler": ("unpooler", False),
}
# TMA + wgmma kernels (_WGMMA_GEMM_SOURCE, one hard-coded configuration per shape) for these GEMMs at exactly these token
# counts. Any other T, 752 or 754 included, runs torch.mm: at these T the kernels are worth 0.6 to 0.9% of the layer.
_WGMMA_GEMMS = {"o": 0, "unpooler": 1}
_WGMMA_TOKENS = (753, 3012)
# (T, gemm) -> cuBLASLt heuristic signature (tile id, split-K, reduction, custom option) of the algorithm to run: the
# entry of the heuristic's own list that timed fastest at that exact T. Every other GEMM not in _WGMMA_GEMMS, every
# other T, and a pin the heuristic does not offer, run torch.mm.
_CUBLASLT_PINS = {
    (753, "router"): (33, 4, 2, 3),
    (16384, "o"): (201, 1, 0, 2),
    (16384, "pooler"): (29, 1, 0, 1),
    (16384, "unpooler"): (201, 1, 0, 2),
}
# workspace limit of the heuristic queries; each stream's buffer fits its picks
_CUBLASLT_WORKSPACE_MAX = 64 << 20

_SIDE_STREAM = None  # router GEMM + top-8 run here (created in prepare)


# Triton combine: out[t] = sum over t's local routes of rms(y[row] * (1 + pw)) * w (y already carries the global scale;
# the gather wrote row -1 for a non-local route).
@triton.jit
def _combine_kernel(y_ptr, route_row_ptr, topk_weight_ptr, post_norm_ptr, out_ptr, H: tl.constexpr):
    offsets = tl.arange(0, H)
    t = tl.program_id(0)
    post_norm = 1.0 + tl.load(post_norm_ptr + offsets).to(tl.float32)  # BF16 weight, applied as 1 + w
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(8):  # top 8 (a literal: Triton does not capture plain-int module globals)
        row = tl.load(route_row_ptr + t * 8 + k)
        if row >= 0:
            y = tl.load(y_ptr + row.to(tl.int64) * H + offsets).to(tl.float32) * post_norm
            rms_factor = tl.rsqrt(tl.sum(y * y, 0) / H + 1e-8)  # the post-expert norm's eps
            acc += y * (rms_factor * tl.load(topk_weight_ptr + t * 8 + k))
    tl.store(out_ptr + t.to(tl.int64) * H + offsets, acc.to(tl.bfloat16))


# prepare: repacked weights, GEMM picks, the side stream.
def prepare(weights):
    global _SIDE_STREAM
    dev = weights["qkv_gate"].device
    st = {}
    for name in ("qkv_gate", "o", "pooler", "unpooler"):
        st[name] = weights[name].contiguous()
    # [512, 8192]: hi | lo logits
    st["router_hilo"] = torch.cat(_layer_router_hilo(weights["router"]), 0).contiguous()
    st["router_bias"] = weights["router_bias"].float().contiguous()
    st["alpha1"], st["beta1"] = _layer_residual(weights["attn_residual_gate"])
    st["alpha2"], st["beta2"] = _layer_residual(weights["ffn_residual_gate"])
    # Norm weights stay BF16 exactly as given (applied as 1 + w): the kernels form 1 + w in fp32 when they load them.
    for name in (
        "pre_ffn_norm",
        "pre_expert_norm",
        "post_expert_norm",
        "post_ffn_norm",
        "next_pre_attn_norm",
    ):
        st["weight_" + name] = weights[name].contiguous()
    st["inv_freq"] = _layer_inv_freq(dev)
    # the expert kernel's fast block-scale decode, else its exact one
    st["fast_scale_decode"] = _expert_layout_scales_prmt_exact(weights["w13_sf"], weights["w2_sf"])
    st["w13_repacked"] = _repack_experts(weights["w13"], weights["w13_sf"], True)
    st["w2_repacked"] = _repack_experts(weights["w2"], weights["w2_sf"], False)
    st["w13_gs"] = weights["w13_gs"].float().contiguous()
    st["w2_gs"] = weights["w2_gs"].float().contiguous()
    st["num_sms"] = torch.cuda.get_device_properties(dev).multi_processor_count
    if _SIDE_STREAM is None:
        _SIDE_STREAM = torch.cuda.Stream(device=dev)
    _pick_cublaslt(st, dev)
    torch.cuda.synchronize()
    return st


# Dense GEMMs: torch.mm, or the pinned cuBLASLt algorithm (same library, different kernel choice).
def _pick_cublaslt(st, dev):
    """Fills the state's cuBLASLt picks.

    st["cublaslt_choice"]: {(T, gemm): the 8 algorithm words of the first heuristic entry whose (tile id, split-K,
    reduction, custom option) is the pin}. The heuristic runs on the column-major formulation on W as given, with a
    workspace up to _CUBLASLT_WORKSPACE_MAX and up to 32 entries. A pin it doesn't offer, or that fails _cublaslt_valid
    against torch.mm (a layout check, max error <= 2e-2 max |ref| + 1e-3), stays out.

    st["cublaslt_workspace"], st["cublaslt_side_workspace"]: per stream (side: the router's) the largest workspace of
    its picks.
    """
    picks = {}
    workspace_bytes = {False: 0, True: 0}
    for (T, name), pin in _CUBLASLT_PINS.items():
        weight_key, f32 = _CUBLASLT_GEMMS[name]
        N, K = st[weight_key].shape
        for row in _EXT["cublaslt_wgmma_gemm"].cublaslt_heuristic(
            0, T, N, K, f32, _CUBLASLT_WORKSPACE_MAX, 32
        ):
            # algorithm id, tile, split-K, reduction, swizzle, custom, stages, inner, cluster
            config = row[9:]
            if (config[1], config[2], config[3], config[5]) == pin:
                picks[(T, name)] = row[:8]
                side = name == "router"
                workspace_bytes[side] = max(workspace_bytes[side], row[8])
                break
    st["cublaslt_choice"] = {}
    generator = torch.Generator(device=dev)
    generator.manual_seed(1234)
    for (T, name), words in picks.items():
        weight_key, f32 = _CUBLASLT_GEMMS[name]
        scratch = torch.empty(workspace_bytes[name == "router"], dtype=torch.uint8, device=dev)
        if _cublaslt_valid(
            _EXT["cublaslt_wgmma_gemm"], 0, words, st[weight_key], st[weight_key], T, f32, generator, scratch
        ):
            st["cublaslt_choice"][(T, name)] = words
    st["cublaslt_workspace"] = torch.empty(workspace_bytes[False], dtype=torch.uint8, device=dev)
    st["cublaslt_side_workspace"] = torch.empty(workspace_bytes[True], dtype=torch.uint8, device=dev)


def _device_address(tensor):
    return 0 if tensor is None else tensor.data_ptr()


def _gemm(st, x, name):
    """x [T, K] @ W[N, K]^T: the wgmma GEMM for the o / unpooler shapes at T = 753 / 3012, else the picked cuBLASLt
    algorithm for this shape, else torch.mm."""
    T = x.shape[0]
    weight_key, f32 = _CUBLASLT_GEMMS[name]
    w = st[weight_key]
    stream = torch.cuda.current_stream().cuda_stream
    if name in _WGMMA_GEMMS and T in _WGMMA_TOKENS:
        out = torch.empty((T, w.shape[0]), dtype=torch.bfloat16, device=x.device)
        _EXT["cublaslt_wgmma_gemm"].wgmma_gemm(
            x.data_ptr(), w.data_ptr(), out.data_ptr(), T, _WGMMA_GEMMS[name], stream
        )
        return out
    choice = st["cublaslt_choice"].get((T, name))
    if choice is None:
        return torch.mm(x, w.t(), out_dtype=torch.float32) if f32 else torch.mm(x, w.t())
    out = torch.empty((T, w.shape[0]), dtype=torch.float32 if f32 else torch.bfloat16, device=x.device)
    status = _cublaslt_run(
        _EXT["cublaslt_wgmma_gemm"],
        0,
        choice,
        x,
        w,
        out,
        st["cublaslt_side_workspace"] if name == "router" else st["cublaslt_workspace"],
    )
    if status:
        raise RuntimeError(f"cublasLtMatmul failed: {status}")
    return out


# Weight repack: NVFP4 expert weights into the fused kernel's layout (lossless bit/byte permutation).
def _repack_experts(w, scales, gated):
    """w: uint8 [E, N, 2048]; scales: e4m3 [E, N, 256] -> uint8 [E, N/128, _K_STAGES, _WEIGHT_BLOCK]."""
    E, N, _ = w.shape
    n_tiles = N // 128
    dev = w.device
    if gated:
        tile = torch.arange(n_tiles, device=dev).view(n_tiles, 1, 1)
        row_group = torch.arange(8, device=dev).view(1, 8, 1)
        row_in_group = torch.arange(16, device=dev).view(1, 1, 16)
        perm = torch.where(
            row_in_group < 8,
            64 * tile + 8 * row_group + row_in_group,
            4096 + 64 * tile + 8 * row_group + row_in_group - 8,
        ).reshape(-1)
    else:
        perm = torch.arange(N, device=dev)
    out = torch.empty((E, n_tiles, _K_STAGES, _WEIGHT_BLOCK), dtype=torch.uint8, device=dev)
    scale_bytes = scales.view(torch.uint8)
    for e in range(E):
        rows = w[e][perm]
        codes = torch.stack((rows & 15, rows >> 4), -1).to(torch.int64)  # [N, 2048, 2]: code k = 2 i + b
        # rows: [nt, wg, w, half, g]; k: [ks, j, hk, t, b] -> [nt, ks, wg, w, g, t, j, half, hk, b]
        codes = codes.view(n_tiles, 2, 4, 2, 8, _K_STAGES, 4, 2, 4, 2).permute(0, 5, 1, 2, 4, 8, 6, 3, 7, 9)
        # one DQ7 word (ptx::DecodeE2m1) per (nt, ks, wg, w, g, t, j): register R = half + 2 hk, upper half = b
        words = _expert_layout_words_from_codes(
            lambda register, upper_half: codes[..., register & 1, register >> 1, upper_half]
        )
        out[e, :, :, :4096] = words.view(torch.uint8).view(n_tiles, _K_STAGES, 4096)
        # rows [nt, wg, w, half, g]; cols [ks, j]
        scale_rows = scale_bytes[e][perm].view(n_tiles, 2, 4, 2, 8, _K_STAGES, 4)
        # [nt, ks, wg, w, g, j, half]
        scale_rows = scale_rows.permute(0, 5, 1, 2, 4, 6, 3).reshape(n_tiles, _K_STAGES, 512)
        out[e, :, :, 4096:] = scale_rows
    return out


# Attention: K/V staging + AttentionCausalKernel (full layers) / AttentionSlidingKernel (sliding), output gated.
def _attention_plan(cfg, data, num_sms):
    """Launch for this shape, (kind, count): sliding layers run a persistent kernel on min(#SMs, items) CTAs or one CTA
    per (item, key half), full layers count key splits (wave model: small batches fill the GPU, each split keeps >= 8 key
    tiles)."""
    batch, q_len, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    width = data["page_table"].shape[1] * page
    # CTAs (= persistent items) of one split
    base_ctas = (q_len + _ATTENTION_QUERY_BLOCK - 1) // _ATTENTION_QUERY_BLOCK * 2 * batch
    if window:
        if batch == 1 and q_len <= _ATTENTION_SLIDING_SPLIT_MAX_Q_LEN:
            return _ATTENTION_SLIDING_SPLIT, 2 * base_ctas
        return _ATTENTION_SLIDING, min(num_sms, base_ctas)
    if base_ctas >= 2 * num_sms:
        return _ATTENTION_CAUSAL, 1
    max_splits = max(1, min(_ATTENTION_MAX_SPLITS, (width // _ATTENTION_KEY_TILE) // 8))
    best = None
    for n_splits in range(1, max_splits + 1):
        # waves of all splits' CTAs, each 1 / n_splits as long (its share of the keys), plus the merge
        cost = -(-base_ctas * n_splits // num_sms) / n_splits + (
            _ATTENTION_SPLIT_PENALTY if n_splits > 1 else 0.0
        )
        if best is None or cost < best[0] - 1e-9:
            best = (cost, n_splits)
    return _ATTENTION_CAUSAL, best[1]


def _attention(st, data, q_e4m3, qkv, cfg):
    """FP8 attention + rms(o) * sigmoid(gate) -> gated_output [T, 1024] bf16."""
    batch, q_len, window, page = cfg["batch"], cfg["q_len"], cfg["window"], cfg["page_size"]
    dev = q_e4m3.device
    T = batch * q_len
    max_keys = (window - 1 + q_len) if window else data["page_table"].shape[1] * page
    key_tiles = (max_keys + _ATTENTION_KEY_TILE - 1) // _ATTENTION_KEY_TILE
    k_tiles = torch.empty(
        (batch, 2, key_tiles, _ATTENTION_KEY_TILE * _HEAD_DIM), dtype=torch.uint8, device=dev
    )
    v_tiles = torch.empty((batch, 2, key_tiles, 72 * _ATTENTION_KEY_TILE), dtype=torch.uint8, device=dev)
    out = torch.empty((T, _Q_SIZE), dtype=torch.bfloat16, device=dev)
    kind, count = _attention_plan(cfg, data, st["num_sms"])
    partials = None
    if kind == _ATTENTION_CAUSAL and count > 1:  # split partials (O, m, l) for the merge
        partials = torch.empty((count, T, _QUERY_HEADS, _HEAD_DIM + 2), dtype=torch.float32, device=dev)
    # c of the note; cfg["kv_scale"] holds the value of data["k_scale"] and data["v_scale"], which QkPrepKernel reads
    log2_scale = cfg["sm_scale"] * cfg["qk_scale_factor"] * cfg["kv_scale"] * _LOG2E
    _EXT["attention"].attention(
        data["k_cache"].data_ptr(),
        data["v_cache"].data_ptr(),
        data["page_table"].data_ptr(),
        data["page_table"].shape[1],
        page,
        data["seq_lens"].data_ptr(),
        batch,
        q_e4m3.data_ptr(),
        qkv.data_ptr(),
        k_tiles.data_ptr(),
        v_tiles.data_ptr(),
        out.data_ptr(),
        _device_address(partials),
        q_len,
        window,
        key_tiles,
        log2_scale,
        cfg["kv_scale"],
        kind,
        count,
        torch.cuda.current_stream().cuda_stream,
    )
    return out


# MoE: gather + plan, fused persistent expert kernel (both GEMMs).
def _experts_forward(
    st, extension, pooled, local_ids, route_rows, route_counts, T, max_tiles, expert_counters
):
    """Routed experts on the pooler output pooled [T, 4096]: per-route expert_rows [rows, 4096] (bf16) and route_row [T, 8]."""
    dev = pooled.device
    max_rows = T * _TOP_K + _LOCAL_EXPERTS * _MAX_PADDED_ROWS_PER_EXPERT
    tiles = torch.empty((max_tiles, 4), dtype=torch.int32, device=dev)
    n_tiles = torch.empty((1,), dtype=torch.int32, device=dev)
    expert_input = torch.empty((max_rows, _D_EXPERT), dtype=torch.bfloat16, device=dev)
    route_row = torch.empty((T, _TOP_K), dtype=torch.int32, device=dev)
    stream = torch.cuda.current_stream().cuda_stream
    extension.expert_gather_plan(
        pooled.data_ptr(),
        st["weight_pre_expert_norm"].data_ptr(),
        local_ids.data_ptr(),
        route_rows.data_ptr(),
        route_counts.data_ptr(),
        expert_input.data_ptr(),
        route_row.data_ptr(),
        tiles.data_ptr(),
        n_tiles.data_ptr(),
        T,
        stream,
    )
    inter = torch.empty((max_rows, _D_EXPERT), dtype=torch.bfloat16, device=dev)
    expert_rows = torch.empty((max_rows, _D_EXPERT), dtype=torch.bfloat16, device=dev)
    # expert_counters = [work counter | per-tile GEMM1 completion], zeroed by the first boundary kernel
    extension.expert_run(
        st["w13_repacked"].data_ptr(),
        st["w2_repacked"].data_ptr(),
        expert_input.data_ptr(),
        inter.data_ptr(),
        expert_rows.data_ptr(),
        tiles.data_ptr(),
        n_tiles.data_ptr(),
        st["w13_gs"].data_ptr(),
        st["w2_gs"].data_ptr(),
        st["num_sms"],
        expert_counters[0:1].data_ptr(),
        expert_counters[1 : 1 + max_tiles].data_ptr(),
        st["fast_scale_decode"],
        stream,
    )
    return expert_rows, route_row


# kernel_fn: one prefill layer step.
def kernel_fn(data, state):
    st = state
    cfg = data["config"]
    T = cfg["tokens"]
    dev = data["attn_input"].device
    extension = _EXT["experts"]
    # attention
    qkv = _gemm(st, data["attn_input"], "qkv")
    q_e4m3 = torch.empty((T, _Q_SIZE), dtype=torch.uint8, device=dev)
    _EXT["attention"].qk_prep(
        qkv.data_ptr(),
        data["positions"].data_ptr(),
        data["cache_loc"].data_ptr(),
        st["inv_freq"].data_ptr(),
        q_e4m3.data_ptr(),
        data["k_cache"].data_ptr(),
        data["v_cache"].data_ptr(),
        data["k_scale"].data_ptr(),
        data["v_scale"].data_ptr(),
        T,
        bool(cfg["rope_theta"]),
        cfg["kv_scale"] != 1.0,
        torch.cuda.current_stream().cuda_stream,
    )
    gated_output = _attention(st, data, q_e4m3, qkv, cfg)
    o_projected = _gemm(st, gated_output, "o")
    # first boundary (also zeroes expert_counters: per-expert counts | work counter | tile done)
    h = torch.empty((T, _HIDDEN), dtype=torch.bfloat16, device=dev)
    # the plan's tile count: full tiles + one remainder per expert
    max_tiles = T * _TOP_K // _FULL_TILE_ROWS + _LOCAL_EXPERTS
    expert_counters = torch.empty((_LOCAL_EXPERTS + 1 + max_tiles,), dtype=torch.int32, device=dev)
    # recompute: the first boundary keeps only the branch's rms factor r1 (no fp32 stream1); the second rebuilds stream1
    # from it (branch1 = o_projected, alpha1, beta1)
    recompute = T >= _BOUNDARY_RECOMPUTE_MIN_TOKENS
    if recompute:
        rms1 = torch.empty((T,), dtype=torch.float32, device=dev)
        stream1, recompute_args = None, (
            o_projected.data_ptr(),
            rms1.data_ptr(),
            st["alpha1"].data_ptr(),
            st["beta1"].data_ptr(),
        )
    else:
        stream1, recompute_args = torch.empty((T, _HIDDEN), dtype=torch.float32, device=dev), (0, 0, 0, 0)
    main = torch.cuda.current_stream()
    extension.boundary(
        o_projected.data_ptr(),
        data["stream"].data_ptr(),
        0,
        st["alpha1"].data_ptr(),
        st["beta1"].data_ptr(),
        st["weight_pre_ffn_norm"].data_ptr(),
        _device_address(stream1),
        h.data_ptr(),
        T,
        False,
        recompute,
        expert_counters.data_ptr(),
        expert_counters.numel(),
        *recompute_args,
        main.cuda_stream,
    )
    # router + top-8 on the side stream, concurrent with the pooler GEMM
    side = _SIDE_STREAM
    side.wait_stream(main)
    with torch.cuda.stream(side):
        logits = _gemm(st, h, "router")  # [T, 512] fp32: hi | lo partial logits
        topk_ids = torch.empty((T, _TOP_K), dtype=torch.int32, device=dev)
        topk_weights = torch.empty((T, _TOP_K), dtype=torch.float32, device=dev)
        local_ids = torch.empty((T, _TOP_K), dtype=torch.int32, device=dev)
        route_rows = torch.empty((T, _TOP_K), dtype=torch.int32, device=dev)
        route_counts = expert_counters[:_LOCAL_EXPERTS]
        # one warp per token
        extension.expert_route(
            logits.data_ptr(),
            st["router_bias"].data_ptr(),
            data["local_start"].data_ptr(),
            topk_ids.data_ptr(),
            topk_weights.data_ptr(),
            local_ids.data_ptr(),
            route_rows.data_ptr(),
            route_counts.data_ptr(),
            T,
            side.cuda_stream,
        )
    # experts
    pooled = _gemm(st, h, "pooler")
    main.wait_stream(side)
    expert_out = torch.empty((T, _D_EXPERT), dtype=torch.bfloat16, device=dev)
    expert_rows, route_row = _experts_forward(
        st,
        extension,
        pooled,
        local_ids,
        route_rows,
        route_counts,
        T,
        max_tiles,
        expert_counters[_LOCAL_EXPERTS:],
    )
    _combine_kernel[(T,)](
        expert_rows,
        route_row,
        topk_weights,
        st["weight_post_expert_norm"],
        expert_out,
        H=_D_EXPERT,
        num_warps=8,
    )
    if T <= _SLICED_MAX_T:
        unpooled = torch.mm(expert_out, st["unpooler"][:_UNPOOL_SLICE].t())
        unpooled = torch.nn.functional.pad(unpooled, (0, _HIDDEN - _UNPOOL_SLICE))  # the all-gather: identity
    else:
        unpooled = _gemm(st, expert_out, "unpooler")
    stream2 = torch.empty((T, _HIDDEN), dtype=torch.float32, device=dev)
    hidden = torch.empty((T, _HIDDEN), dtype=torch.bfloat16, device=dev)
    extension.boundary(
        unpooled.data_ptr(),
        (data["stream"] if recompute else stream1).data_ptr(),
        st["weight_post_ffn_norm"].data_ptr(),
        st["alpha2"].data_ptr(),
        st["beta2"].data_ptr(),
        st["weight_next_pre_attn_norm"].data_ptr(),
        stream2.data_ptr(),
        hidden.data_ptr(),
        T,
        True,
        recompute,
        0,
        0,
        *recompute_args,
        main.cuda_stream,
    )
    return hidden, stream2, topk_ids


# Native sources. _EXPERTS_SOURCE + _EXPERTS_BINDING: the boundary, route, gather and expert kernels.
# _ATTENTION_SOURCE + _ATTENTION_BINDING: the q/k prep and the attention.
# _WGMMA_GEMM_SOURCE + _CUBLASLT_SOURCE: the o / unpooler GEMMs and the cuBLASLt boundary.
_CORE_TYPES_H = r'''// core/types.h
// Integer aliases for host and device code, standalone: no project or
// third-party includes.

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using i32 = std::int32_t;
using u64 = std::uint64_t;
using i64 = std::int64_t;

using f32 = float;
using f64 = double;

static_assert(sizeof(u64) == 8 && sizeof(i64) == 8 && sizeof(u32) == 4 && sizeof(u16) == 2);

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
}

'''
_CORE_MEMORY_CUH = r'''// core/memory.cuh
// Global-memory loads / stores with explicit cache or ordering semantics, and other single instructions on memory order,
// launch order and special registers, sm_90a.
// The .s32 / .u32 / .b32 spellings of one access are the same instruction; overloads pick the type.

namespace okc::ptx
{
	// GPU-scope acquire loads.
	__device__ __forceinline__ i32 LoadAcquire(const i32* address)
	{
		i32 value;
		asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(value) : "l"(address) : "memory");
		return value;
	}

	// Fences.
	__device__ __forceinline__ void FenceAcqRelGpu()
	{
		asm volatile("fence.acq_rel.gpu;" ::: "memory");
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

	template<i32 COUNT>
	__device__ __forceinline__ void PinU32(u32* x)
	{
#pragma unroll
		for (i32 i = 0; i < COUNT; ++i)
		{
			PinU32(x[i]);
		}
	}

	// Descriptors computed at this point (keeps ptxas from hoisting them out of a loop and spilling).
	__device__ __forceinline__ void PinU64Unfenced(u64& x)
	{
		asm volatile("" : "+l"(x));
	}

	__device__ __forceinline__ void PinU64Unfenced(u64& x, u64& y)
	{
		asm volatile("" : "+l"(x), "+l"(y));
	}

	__device__ __forceinline__ void PinU64Unfenced(u64& x, u64& y, u64& z, u64& w)
	{
		asm volatile("" : "+l"(x), "+l"(y), "+l"(z), "+l"(w));
	}

	// Zeros ptxas cannot constant-fold: an accumulator initialized from these stays a register (no specialized
	// first wgmma, no hoisted zeroing).

	__device__ __forceinline__ u32 OpaqueZeroU32()
	{
		u32 x;
		asm volatile("mov.u32 %0, 0;" : "=r"(x));
		return x;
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
}

'''
_PREFILL_DEVICE_CUH = r'''// prefill_device.cuh
// Prefill-layer device helpers on top of core/ (okc::ptx, aliased as prefill::ptx): the PDL prologue and the 1 + w
// norm weights. Every primitive comes from core/.
//
// The attention and expert waits are unbounded, so a protocol bug hangs until the caller's timeout: ptx::MbarWait and the
// hand-written spins in WaitStagingFree, a GEMM2 item's wait on gemm1_done, the publisher's poll of SMEM_PUBLISHED and
// the 2-CTA sliding merge's cluster try-wait. A bound adds a counter and a branch to every retry path, so the hot
// pipelines have none; the two spins with a __nanosleep between polls (gemm1_done, SMEM_PUBLISHED) are off that path
// and have none either. Every wait has a producer that always arrives (no data-dependent skips): items are claimed in order, so
// every GEMM1 item is held by a running CTA before any GEMM2 wait begins; GEMM1 items wait on no other CTA; an empty
// key split skips both its producer and its consumers.

namespace prefill
{
	namespace ptx = okc::ptx;

	// The usual prologue of a PDL-chained kernel: release the successor first, then wait for the predecessor.
	__device__ __forceinline__ void PdlEnter()
	{
		ptx::PdlLaunchDependents();
		ptx::PdlWait();
	}

	// wgmma descriptors of K-major tiles: 128-byte rows with the 128B swizzle (8-row atoms of 1024 bytes) and 64-byte
	// rows with the 64B swizzle (atoms of 512 bytes); the leading byte offset is unused for both (encoded 1).
	__device__ __forceinline__ u64 DescSwizzle128(u32 shared_address)
	{
		return ptx::SmemDescriptor<ptx::Swizzle::B128>(shared_address, 16, 1024);
	}

	__device__ __forceinline__ u64 DescSwizzle64(u32 shared_address)
	{
		return ptx::SmemDescriptor<ptx::Swizzle::B64>(shared_address, 16, 512);
	}

	// Norm weights stay BF16 exactly as given and are applied as 1 + w: four consecutive weights (8-byte aligned)
	// -> 1 + w in fp32 (the same values an fp32 table of 1 + w would hold).
	__device__ __forceinline__ float4 OnePlusWeight4(const __nv_bfloat16* weight)
	{
		const uint2 bits = __ldg(reinterpret_cast<const uint2*>(weight));
		const float2 low = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.x));
		const float2 high = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&bits.y));
		return make_float4(1.f + low.x, 1.f + low.y, 1.f + high.x, 1.f + high.y);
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

	// Two floats -> two saturated e4m3 bytes, lo in the low byte.
	__device__ __forceinline__ u16 PackE4m3x2(f32 lo, f32 hi)
	{
		u16 packed;
		asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(packed) : "f"(lo), "f"(hi));
		return packed;
	}

	// Two e4m3 bytes in the low 16 bits of a 32-bit value (upper bits ignored) -> f16x2.
	__device__ __forceinline__ u32 E4m3x2ToF16(u32 pair)
	{
		u32 halves;
		asm("{\n.reg .b16 t;\ncvt.u16.u32 t, %1;\ncvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(halves) : "r"(pair));
		return halves;
	}

	__device__ __forceinline__ u32 F16x2Broadcast(f32 x)
	{
		u32 halves;
		asm("{\n.reg .f16 h;\ncvt.rn.f16.f32 h, %1;\nmov.b32 %0, {h, h};\n}" : "=r"(halves) : "f"(x));
		return halves;
	}

	__device__ __forceinline__ f32 F16Low(u32 halves)
	{
		f32 x;
		asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, l;\n}" : "=f"(x) : "r"(halves));
		return x;
	}

	__device__ __forceinline__ f32 F16High(u32 halves)
	{
		f32 x;
		asm("{\n.reg .f16 l, h;\nmov.b32 {l, h}, %1;\ncvt.f32.f16 %0, h;\n}" : "=f"(x) : "r"(halves));
		return x;
	}

	__device__ __forceinline__ f32 TanhApprox(f32 x)
	{
		f32 y;
		asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
		return y;
	}

	__device__ __forceinline__ u32 MaxF16x2(u32 a, u32 b)
	{
		u32 result;
		asm("max.f16x2 %0, %1, %2;" : "=r"(result) : "r"(a), "r"(b));
		return result;
	}

	__device__ __forceinline__ u32 FmaF16x2(u32 a, u32 b, u32 c)
	{
		u32 result;
		asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(result) : "r"(a), "r"(b), "r"(c));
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
	__device__ __forceinline__ void DecodeE2m1(
		u32 word, u32 multiplier16, u32 multiplier64, u32& frag0, u32& frag1, u32& frag2, u32& frag3)
	{
		constexpr u32 MASK = 0x81C081C0u;
		frag0 = word & MASK;
		frag1 = (word * multiplier16) & MASK;
		frag2 = __funnelshift_l(word, word, 10) & MASK;
		frag3 = ((word * multiplier64) & 0x80C080C0u) | (__funnelshift_l(word, word, 14) & 0x01000100u);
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

	// shared -> global, tracked per thread with bulk groups.
	__device__ __forceinline__ void BulkStore(void* dst, u32 src, u32 bytes)
	{
		asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;" ::"l"(dst), "r"(src), "r"(bytes) : "memory");
	}

	__device__ __forceinline__ void BulkCommit()
	{
		asm volatile("cp.async.bulk.commit_group;" ::: "memory");
	}

	// Waits until at most PENDING bulk groups are in flight (writes complete).
	template<i32 PENDING>
	__device__ __forceinline__ void BulkWait()
	{
		asm volatile("cp.async.bulk.wait_group %0;" ::"n"(PENDING) : "memory");
	}

	// Waits until at most PENDING bulk groups still read their shared source (the source may be reused).
	template<i32 PENDING>
	__device__ __forceinline__ void BulkWaitRead()
	{
		asm volatile("cp.async.bulk.wait_group.read %0;" ::"n"(PENDING) : "memory");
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

	__device__ __forceinline__ void TmaStore2d(const CUtensorMap* map, u32 src, i32 coord0, i32 coord1)
	{
		asm volatile(
			"cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];" ::"l"(map), "r"(coord0), "r"(coord1), "r"(src)
			: "memory");
	}

	__device__ __forceinline__ void PrefetchTensorMapFenced(const CUtensorMap* map)
	{
		asm volatile("prefetch.tensormap [%0];" ::"l"(map) : "memory");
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

	// Bytes from a shared-window address up to the next 1024-byte boundary (the base of a kernel's aligned layout).
	__device__ __forceinline__ u32 PadTo1024(u32 shared_address)
	{
		return ((shared_address + 1023) & ~1023u) - shared_address;
	}

	// Named barriers: id 0..15 (0 is __syncthreads), thread count a multiple of 32.
	__device__ __forceinline__ void NamedBarrierSync(u32 id, u32 threads)
	{
		asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(threads) : "memory");
	}

	// Cluster identity and address mapping.

	__device__ __forceinline__ u32 MapShared(u32 address, u32 rank)
	{
		u32 mapped;
		asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(mapped) : "r"(address), "r"(rank));
		return mapped;
	}

	// Cluster barrier halves and the combined forms.

	__device__ __forceinline__ void ClusterSync()
	{
		asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
	}

	// Distributed shared memory (address from MapShared).
	__device__ __forceinline__ void StoreCluster(u32 address, f32 value)
	{
		asm volatile("st.shared::cluster.f32 [%0], %1;" ::"r"(address), "f"(value) : "memory");
	}

	// Local shared memory through asm: keeps the access in program order (volatile) where a plain C++ access
	// would be scheduled freely.

	// CTA-scope acquire / release on a shared-memory flag.
	__device__ __forceinline__ u32 LoadAcquireShared(u32 address)
	{
		u32 value;
		asm volatile("ld.acquire.cta.shared.b32 %0, [%1];" : "=r"(value) : "r"(address) : "memory");
		return value;
	}

	__device__ __forceinline__ void StoreReleaseShared(u32 address, u32 value)
	{
		asm volatile("st.release.cta.shared.b32 [%0], %1;" ::"r"(address), "r"(value) : "memory");
	}
}

'''
_CORE_MBARRIER_CUH = r'''// core/mbarrier.cuh
// mbarrier primitives, sm_90a: init, arrivals, try_wait probes and the wait loops built from them. Barrier arguments are
// shared-window addresses (u32).
//
// Wait forms (not interchangeable: ptxas schedules each differently, so a kernel's code depends on the form it uses):
//   MbarWait                     unbounded, the whole retry loop inside one asm block (branch in PTX, no C++ loop)
//   MbarTryWait*                 one probe returning bool; callers write their own loop, bounded or not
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

	// Arrival on a barrier of another CTA of the cluster (address from MapShared).
	__device__ __forceinline__ void MbarArriveRemote(u32 cluster_barrier)
	{
		asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(cluster_barrier) : "memory");
	}

	__device__ __forceinline__ void MbarArriveExpectTx(u32 barrier, u32 bytes)
	{
		asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(barrier), "r"(bytes) : "memory");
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

	__device__ __forceinline__ bool MbarTryWaitCluster(u32 barrier, u32 parity)
	{
		u32 done;
		asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
					 "selp.u32 %0, 1, 0, p;\n}"
			: "=r"(done)
			: "r"(barrier), "r"(parity)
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
}

'''
_CORE_MMA_CUH = r'''// core/mma.cuh
// Warp-level matrix primitives, sm_90a.

namespace okc::ptx
{
	__device__ __forceinline__ void StMatrixX4Trans(u32 address, u32 r0, u32 r1, u32 r2, u32 r3)
	{
		asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};" ::"r"(address), "r"(r0), "r"(r1),
			"r"(r2), "r"(r3)
			: "memory");
	}

	__device__ __forceinline__ void StMatrixX2Trans(u32 address, u32 r0, u32 r1)
	{
		asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1, %2};" ::"r"(address), "r"(r0), "r"(r1) : "memory");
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
//   WgmmaBf16RsScaled<N>    bf16, scale_d at run time (0 overwrites; an opaque zero keeps one code path)
//   WgmmaBf16SsScaled<N>    bf16, both in shared memory, scale_d at run time
//   WgmmaE4m3RsScaled<N>    e4m3, scale_d at run time
//   WgmmaE4m3SsF16Scaled<N> e4m3, both in shared memory, f16 accumulators (N / 4 packed f16x2 registers)
//   WgmmaE4m3RsF16Scaled<N> e4m3, A from registers, f16 accumulators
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
#define OKC_WG_S64 "%64, %65, %66, %67"
#define OKC_WG_S68 "%68, %69, %70, %71"
#define OKC_WG_S72 "%72, %73, %74, %75"
#define OKC_WG_S76 "%76, %77, %78, %79"
#define OKC_WG_S80 "%80, %81, %82, %83"
#define OKC_WG_S84 "%84, %85, %86, %87"
#define OKC_WG_S88 "%88, %89, %90, %91"
#define OKC_WG_S92 "%92, %93, %94, %95"
#define OKC_WG_S96 "%96, %97, %98, %99"
#define OKC_WG_S100 "%100, %101, %102, %103"
#define OKC_WG_S104 "%104, %105, %106, %107"
#define OKC_WG_S108 "%108, %109, %110, %111"
#define OKC_WG_S112 "%112, %113, %114, %115"
#define OKC_WG_S116 "%116, %117, %118, %119"
#define OKC_WG_S120 "%120, %121, %122, %123"
#define OKC_WG_S124 "%124, %125, %126, %127"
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
#define OKC_WG_L80 OKC_WG_L64 ", " OKC_WG_S64 ", " OKC_WG_S68 ", " OKC_WG_S72 ", " OKC_WG_S76
#define OKC_WG_OPS80(C, X) OKC_WG_OPS64(C, X), OKC_WG_O4(C, X, 64), OKC_WG_O4(C, X, 68), OKC_WG_O4(C, X, 72), \
	OKC_WG_O4(C, X, 76)
#define OKC_WG_L84 OKC_WG_L80 ", " OKC_WG_S80
#define OKC_WG_OPS84(C, X) OKC_WG_OPS80(C, X), OKC_WG_O4(C, X, 80)
#define OKC_WG_L96 OKC_WG_L84 ", " OKC_WG_S84 ", " OKC_WG_S88 ", " OKC_WG_S92
#define OKC_WG_OPS96(C, X) OKC_WG_OPS84(C, X), OKC_WG_O4(C, X, 84), OKC_WG_O4(C, X, 88), OKC_WG_O4(C, X, 92)
#define OKC_WG_L128 \
	OKC_WG_L96 ", " OKC_WG_S96 ", " OKC_WG_S100 ", " OKC_WG_S104 ", " OKC_WG_S108 ", " OKC_WG_S112 \
	", " OKC_WG_S116 ", " OKC_WG_S120 ", " OKC_WG_S124
#define OKC_WG_OPS128(C, X) OKC_WG_OPS96(C, X), OKC_WG_O4(C, X, 96), OKC_WG_O4(C, X, 100), OKC_WG_O4(C, X, 104), \
	OKC_WG_O4(C, X, 108), OKC_WG_O4(C, X, 112), OKC_WG_O4(C, X, 116), OKC_WG_O4(C, X, 120), \
	OKC_WG_O4(C, X, 124)

namespace okc::ptx
{
	template<i32 N>
	__device__ __forceinline__ void WgmmaBf16RsScaled(f32* acc, const u32* a, u64 desc_b, i32 scale_d);

#define OKC_WGMMA_BF16_RS_SCALED(N, COUNT, SCALE, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaBf16RsScaled<N>(f32* acc, const u32* a, u64 desc_b, i32 scale_d) \
	{ \
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
			"wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" OKC_WG_L##COUNT "}, " TAIL ";\n}" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d)); \
	}
	OKC_WGMMA_BF16_RS_SCALED(32, 16, "%21", "{%16, %17, %18, %19}, %20, p, 1, 1, 0")
	OKC_WGMMA_BF16_RS_SCALED(64, 32, "%37", "{%32, %33, %34, %35}, %36, p, 1, 1, 0")
	OKC_WGMMA_BF16_RS_SCALED(128, 64, "%69", "{%64, %65, %66, %67}, %68, p, 1, 1, 0")
	OKC_WGMMA_BF16_RS_SCALED(160, 80, "%85", "{%80, %81, %82, %83}, %84, p, 1, 1, 0")
	OKC_WGMMA_BF16_RS_SCALED(192, 96, "%101", "{%96, %97, %98, %99}, %100, p, 1, 1, 0")
	OKC_WGMMA_BF16_RS_SCALED(256, 128, "%133", "{%128, %129, %130, %131}, %132, p, 1, 1, 0")

	template<i32 N>
	__device__ __forceinline__ void WgmmaBf16SsScaled(f32* acc, u64 desc_a, u64 desc_b, i32 scale_d);

#define OKC_WGMMA_BF16_SS_SCALED(N, COUNT, SCALE, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaBf16SsScaled<N>(f32* acc, u64 desc_a, u64 desc_b, i32 scale_d) \
	{ \
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
			"wgmma.mma_async.sync.aligned.m64n" #N "k16.f32.bf16.bf16 {" OKC_WG_L##COUNT "}, " TAIL ";\n}" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "l"(desc_a), "l"(desc_b), "r"(scale_d)); \
	}
	OKC_WGMMA_BF16_SS_SCALED(168, 84, "%86", "%84, %85, p, 1, 1, 0, 0")
	OKC_WGMMA_BF16_SS_SCALED(192, 96, "%98", "%96, %97, p, 1, 1, 0, 0")

	template<i32 N>
	__device__ __forceinline__ void WgmmaE4m3RsScaled(f32* acc, const u32* a, u64 desc_b, i32 scale_d);

#define OKC_WGMMA_E4M3_RS_SCALED(N, COUNT, SCALE, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaE4m3RsScaled<N>(f32* acc, const u32* a, u64 desc_b, i32 scale_d) \
	{ \
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
			"wgmma.mma_async.sync.aligned.m64n" #N "k32.f32.e4m3.e4m3 {" OKC_WG_L##COUNT "}, " TAIL ";\n}" \
			: OKC_WG_OPS##COUNT("+f", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d)); \
	}
	OKC_WGMMA_E4M3_RS_SCALED(72, 36, "%41", "{%36, %37, %38, %39}, %40, p, 1, 1")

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
	OKC_WGMMA_E4M3_SS_F16_SCALED(128, 32, "%34", "%32, %33, p, 1, 1")

	template<i32 N>
	__device__ __forceinline__ void WgmmaE4m3RsF16Scaled(u32* acc, const u32* a, u64 desc_b, i32 scale_d);

#define OKC_WGMMA_E4M3_RS_F16_SCALED(N, COUNT, SCALE, TAIL) \
	template<> \
	__device__ __forceinline__ void WgmmaE4m3RsF16Scaled<N>(u32* acc, const u32* a, u64 desc_b, i32 scale_d) \
	{ \
		asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, " SCALE ", 0;\n" \
			"wgmma.mma_async.sync.aligned.m64n" #N "k32.f16.e4m3.e4m3 {" OKC_WG_L##COUNT "}, " TAIL ";\n}" \
			: OKC_WG_OPS##COUNT("+r", acc) \
			: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc_b), "r"(scale_d)); \
	}
	OKC_WGMMA_E4M3_RS_F16_SCALED(128, 32, "%37", "{%32, %33, %34, %35}, %36, p, 1, 1")
}

'''
_EXPERTS_SOURCE = (
    r'''#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
'''
    + _CORE_TYPES_H
    + _CORE_WARP_CUH
    + _CORE_MEMORY_CUH
    + _CORE_WGMMA_CUH
    + _CORE_TRACE_HANDLE_CUH
    + _PREFILL_DEVICE_CUH
    + r'''// prefill_boundary.cuh
// The residual boundaries around the MoE:
//   BoundaryKernel  per token: the residual update stream' = alpha * stream + beta * rms(branch [* (1 + w)]) and the
//                   next RMSNorm(stream') * (1 + w) in bf16; the first boundary also zeroes the MoE counters

namespace prefill
{
	constexpr i32 HIDDEN = 8192;

	// residual boundary
	constexpr i32 BOUNDARY_THREADS = 512;
	constexpr i32 BOUNDARY_TRACE_LANES = 1;
	using BoundaryTrace = okc::TraceHandle<BOUNDARY_TRACE_LANES>;

	// grid T, BOUNDARY_THREADS threads, 8 consecutive elements per thread and chunk (2 chunks per row).
	// MODE 0: stream' = alpha * stream + beta * rms(branch [* gpost]) written as fp32, and rms(stream') * gpre.
	// MODE 1 (first boundary, T >= 8192): the same without writing stream'; the branch's RMS factor goes to
	//   rms1[row] instead (4 bytes a row instead of 32 KB).
	// MODE 2 (second boundary, T >= 8192): `stream` is the layer input; the first boundary's stream' is rebuilt
	//   as fma(alpha1, stream, beta1 * (branch1 * rms1[row])), the same fp32 expression MODE 1 used (16 KB of bf16
	//   branch read instead of 32 KB of fp32 written and read back).
	template<bool POST_NORM, i32 MODE>
	__global__ __launch_bounds__(BOUNDARY_THREADS, 2) void BoundaryKernel(const __nv_bfloat16* __restrict__ branch,
		const f32* __restrict__ stream, const __nv_bfloat16* __restrict__ post_norm, const f32* __restrict__ alpha,
		const f32* __restrict__ beta, const __nv_bfloat16* __restrict__ pre_norm, f32* __restrict__ stream_out,
		__nv_bfloat16* __restrict__ normed_out, i32* __restrict__ counters, i32 counter_count, const __nv_bfloat16* __restrict__ branch1,
		f32* __restrict__ rms1, const f32* __restrict__ alpha1, const f32* __restrict__ beta1, BoundaryTrace trace)
	{
		PdlEnter();
		// block 0 also zeroes the MoE's per-call counters (expert counts | work counter | tile done): no fill kernel
		if (counter_count > 0 && blockIdx.x == 0)
		{
			for (i32 i = threadIdx.x; i < counter_count; i += BOUNDARY_THREADS)
			{
				counters[i] = 0;
			}
		}
		constexpr i32 HIDDEN_DIM = HIDDEN;
		constexpr i32 CHUNKS = HIDDEN_DIM / (BOUNDARY_THREADS * 8);
		constexpr i32 WARPS = BOUNDARY_THREADS / 32;
		const u64 row = blockIdx.x;
		const i32 thread = threadIdx.x;
		__shared__ f32 partial[2][WARPS];
		f32 branch_vals[CHUNKS * 8];
		f32 stream_vals[CHUNKS * 8];
		const __nv_bfloat16* branch_row = branch + row * HIDDEN_DIM;
		const f32* stream_row = stream + row * HIDDEN_DIM;
#pragma unroll
		for (i32 chunk = 0; chunk < CHUNKS; ++chunk)
		{
			const i32 offset = chunk * BOUNDARY_THREADS * 8 + thread * 8;
			const uint4 branch_words = *reinterpret_cast<const uint4*>(branch_row + offset);
			const float4 stream_lo = *reinterpret_cast<const float4*>(stream_row + offset);
			const float4 stream_hi = *reinterpret_cast<const float4*>(stream_row + offset + 4);
			const __nv_bfloat162* branch_pairs = reinterpret_cast<const __nv_bfloat162*>(&branch_words);
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				const float2 pair = __bfloat1622float2(branch_pairs[i]);
				branch_vals[chunk * 8 + 2 * i] = pair.x;
				branch_vals[chunk * 8 + 2 * i + 1] = pair.y;
			}
			stream_vals[chunk * 8 + 0] = stream_lo.x;
			stream_vals[chunk * 8 + 1] = stream_lo.y;
			stream_vals[chunk * 8 + 2] = stream_lo.z;
			stream_vals[chunk * 8 + 3] = stream_lo.w;
			stream_vals[chunk * 8 + 4] = stream_hi.x;
			stream_vals[chunk * 8 + 5] = stream_hi.y;
			stream_vals[chunk * 8 + 6] = stream_hi.z;
			stream_vals[chunk * 8 + 7] = stream_hi.w;
			if constexpr (MODE == 2)
			{
				const uint4 branch1_words = *reinterpret_cast<const uint4*>(branch1 + row * HIDDEN_DIM + offset);
				const __nv_bfloat162* branch1_pairs = reinterpret_cast<const __nv_bfloat162*>(&branch1_words);
				const f32 first_rms = rms1[row];
				const float4 alpha_lo = __ldg(reinterpret_cast<const float4*>(alpha1 + offset));
				const float4 alpha_hi = __ldg(reinterpret_cast<const float4*>(alpha1 + offset + 4));
				const float4 beta_lo = __ldg(reinterpret_cast<const float4*>(beta1 + offset));
				const float4 beta_hi = __ldg(reinterpret_cast<const float4*>(beta1 + offset + 4));
				const f32 alphas[8] = { alpha_lo.x, alpha_lo.y, alpha_lo.z, alpha_lo.w, alpha_hi.x, alpha_hi.y, alpha_hi.z, alpha_hi.w };
				const f32 betas[8] = { beta_lo.x, beta_lo.y, beta_lo.z, beta_lo.w, beta_hi.x, beta_hi.y, beta_hi.z, beta_hi.w };
#pragma unroll
				for (i32 i = 0; i < 4; ++i)
				{
					const float2 pair = __bfloat1622float2(branch1_pairs[i]);
					stream_vals[chunk * 8 + 2 * i] = __fmaf_rn(alphas[2 * i], stream_vals[chunk * 8 + 2 * i], betas[2 * i] * (pair.x * first_rms));
					stream_vals[chunk * 8 + 2 * i + 1] = __fmaf_rn(alphas[2 * i + 1], stream_vals[chunk * 8 + 2 * i + 1], betas[2 * i + 1] * (pair.y * first_rms));
				}
			}
		}
		f32 sum_squares = 0.f;
#pragma unroll
		for (i32 chunk = 0; chunk < CHUNKS; ++chunk)
		{
			const i32 offset = chunk * BOUNDARY_THREADS * 8 + thread * 8;
			if constexpr (POST_NORM)
			{
				const float4 post_lo = OnePlusWeight4(post_norm + offset);
				const float4 post_hi = OnePlusWeight4(post_norm + offset + 4);
				branch_vals[chunk * 8 + 0] *= post_lo.x;
				branch_vals[chunk * 8 + 1] *= post_lo.y;
				branch_vals[chunk * 8 + 2] *= post_lo.z;
				branch_vals[chunk * 8 + 3] *= post_lo.w;
				branch_vals[chunk * 8 + 4] *= post_hi.x;
				branch_vals[chunk * 8 + 5] *= post_hi.y;
				branch_vals[chunk * 8 + 6] *= post_hi.z;
				branch_vals[chunk * 8 + 7] *= post_hi.w;
			}
#pragma unroll
			for (i32 i = 0; i < 8; ++i)
			{
				sum_squares += branch_vals[chunk * 8 + i] * branch_vals[chunk * 8 + i];
			}
		}
		sum_squares = ptx::WarpSum(sum_squares);
		if ((thread & 31) == 0)
		{
			partial[0][thread >> 5] = sum_squares;
		}
		__syncthreads();
		f32 total = 0.f;
#pragma unroll
		for (i32 i = 0; i < WARPS; ++i)
		{
			total += partial[0][i];
		}
		const f32 branch_rms = rsqrtf(total / HIDDEN_DIM + 1e-8f); // eps as the reference: 1e-8 on the branch, 1e-5 on the stream
		if constexpr (MODE == 1)
		{
			if (thread == 0)
			{
				rms1[row] = branch_rms;
			}
		}
		f32 stream_squares = 0.f;
		f32* stream_out_row = stream_out + row * HIDDEN_DIM;
#pragma unroll
		for (i32 chunk = 0; chunk < CHUNKS; ++chunk)
		{
			const i32 offset = chunk * BOUNDARY_THREADS * 8 + thread * 8;
			const float4 alpha_lo = __ldg(reinterpret_cast<const float4*>(alpha + offset));
			const float4 alpha_hi = __ldg(reinterpret_cast<const float4*>(alpha + offset + 4));
			const float4 beta_lo = __ldg(reinterpret_cast<const float4*>(beta + offset));
			const float4 beta_hi = __ldg(reinterpret_cast<const float4*>(beta + offset + 4));
			const f32 alphas[8] = { alpha_lo.x, alpha_lo.y, alpha_lo.z, alpha_lo.w, alpha_hi.x, alpha_hi.y, alpha_hi.z, alpha_hi.w };
			const f32 betas[8] = { beta_lo.x, beta_lo.y, beta_lo.z, beta_lo.w, beta_hi.x, beta_hi.y, beta_hi.z, beta_hi.w };
#pragma unroll
			for (i32 i = 0; i < 8; ++i)
			{
				// MODE 2 rebuilds exactly this value from MODE 1's factor
				stream_vals[chunk * 8 + i] = __fmaf_rn(alphas[i], stream_vals[chunk * 8 + i], betas[i] * (branch_vals[chunk * 8 + i] * branch_rms));
				stream_squares += stream_vals[chunk * 8 + i] * stream_vals[chunk * 8 + i];
			}
			if constexpr (MODE != 1)
			{
				const float4 out_lo = make_float4(stream_vals[chunk * 8 + 0], stream_vals[chunk * 8 + 1], stream_vals[chunk * 8 + 2], stream_vals[chunk * 8 + 3]);
				const float4 out_hi = make_float4(stream_vals[chunk * 8 + 4], stream_vals[chunk * 8 + 5], stream_vals[chunk * 8 + 6], stream_vals[chunk * 8 + 7]);
				*reinterpret_cast<float4*>(stream_out_row + offset) = out_lo;
				*reinterpret_cast<float4*>(stream_out_row + offset + 4) = out_hi;
			}
		}
		stream_squares = ptx::WarpSum(stream_squares);
		if ((thread & 31) == 0)
		{
			partial[1][thread >> 5] = stream_squares;
		}
		__syncthreads();
		f32 stream_total = 0.f;
#pragma unroll
		for (i32 i = 0; i < WARPS; ++i)
		{
			stream_total += partial[1][i];
		}
		const f32 stream_rms = rsqrtf(stream_total / HIDDEN_DIM + 1e-5f);
		__nv_bfloat16* normed_row = normed_out + row * HIDDEN_DIM;
#pragma unroll
		for (i32 chunk = 0; chunk < CHUNKS; ++chunk)
		{
			const i32 offset = chunk * BOUNDARY_THREADS * 8 + thread * 8;
			const float4 pre_lo = OnePlusWeight4(pre_norm + offset);
			const float4 pre_hi = OnePlusWeight4(pre_norm + offset + 4);
			const f32 pre_weights[8] = { pre_lo.x, pre_lo.y, pre_lo.z, pre_lo.w, pre_hi.x, pre_hi.y, pre_hi.z, pre_hi.w };
			uint4 out_words;
			__nv_bfloat162* out_pairs = reinterpret_cast<__nv_bfloat162*>(&out_words);
#pragma unroll
			for (i32 i = 0; i < 4; ++i)
			{
				out_pairs[i] = __floats2bfloat162_rn(stream_vals[chunk * 8 + 2 * i] * stream_rms * pre_weights[2 * i], stream_vals[chunk * 8 + 2 * i + 1] * stream_rms * pre_weights[2 * i + 1]);
			}
			*reinterpret_cast<uint4*>(normed_row + offset) = out_words;
		}
	}
}

'''
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + r'''// prefill_experts.cuh
// Routed experts of the prefill layer (one H200 = 32 local experts of 256, top 8, D = 4096, NVFP4 weights):
//
//   ExpertRouteKernel    top-8 of sigmoid(router logits / sqrt(32)) + bias per token (one warp per token), local routes
//                  get a row position from per-expert counters (block-local first, one global atomic per expert
//                  and block)
//   ExpertGatherKernel   per token: RMSNorm(pooler output) * (1 + w) scattered into the token-tile layout of every local
//                  route; block 0 also writes the tile plan; T + 256 blocks, the extra ones zero the pad rows
//   ExpertKernel   both expert GEMMs (gate/up + SwiGLU, then down) in ONE persistent launch, see its operating model
//   (the combine, per token the sum over its local routes of RMSNorm(y * (1 + w)) * routing weight, is the Triton
//   kernel _combine_kernel)
//
// Token-tile layout (expert input, inter): a tile of n rows starting at row r0 occupies bytes [r0 * 8192, (r0 + n) * 8192):
// 64 k-stage blocks of n rows x 128 bytes (64 bf16 of K), each row's 16-byte chunks XOR-swizzled by (row & 7), so a
// k-stage block is a ready wgmma B operand (K-major, 128B swizzle) for a bulk copy. Experts' rows are contiguous in
// tile-row order: full 256-row tiles, then the remainder tile.
//
// Expert weights (prepared once): [expert][n-tile of 128 rows][k-stage of 64][4608 bytes] = 4096 code bytes, one
// 16-byte word per thread of the two consumer warpgroups (8 codes per k16 step x 4 steps, see Dequantize8), then 512
// E4M3 block-scale bytes. GEMM1 rows are interleaved (8 gate rows, 8 up rows) so SwiGLU pairs sit in one thread.

namespace prefill::experts
{
	constexpr i32 K_STAGES = 64;       // k-stages of 64 elements (K = 4096)
	constexpr i32 WEIGHT_BLOCK_BYTES = 4608; // one (n-tile, k-stage) block: 4096 code bytes + 512 scale bytes
	constexpr i32 SLOT_BYTES = 43008;  // ring slot (1024-aligned): SLOT_STAGES k-stages of any tile width
	constexpr i32 SLOTS = 4;
	constexpr i32 STAGING_BYTES = 45056; // epilogue staging buffer, above its largest use (GEMM2: 128 rows x 272-byte pitch = 34816)
	constexpr i32 THREADS = 384;         // producer warpgroup (128) + 2 consumer warpgroups (256)
	constexpr i32 CONSUMER_BASE = 128;   // first consumer thread
	constexpr i32 CONSUMER_THREADS = 256;
	constexpr i32 GEMM1_N_TILES = 64; // 8192 interleaved gate/up rows / 128
	constexpr i32 GEMM2_N_TILES = 32; // 4096 rows / 128
	constexpr i32 PAD_FILL_PARTS = 8; // pad-fill blocks per expert
	constexpr i32 ROUTE_WARPS = 16;   // tokens per route block

	// shared memory map of ExpertKernel (offsets from the 1024-aligned base)
	constexpr i32 SMEM_FULL_BARRIER = 0;                     // ring full barriers [SLOTS]
	constexpr i32 SMEM_EMPTY_BARRIER = 8 * SLOTS;            // ring empty barriers [SLOTS]
	constexpr i32 SMEM_ITEM_FULL = 16 * SLOTS;       // item handoff full barriers [2]
	constexpr i32 SMEM_ITEM_EMPTY = 16 * SLOTS + 16; // item handoff empty barriers [2]
	constexpr i32 SMEM_PUBLISHED = 240;              // copy-out jobs published (st.release; -(count + 1) once the consumers exit)
	constexpr i32 SMEM_ENQUEUED = 244;               // consumer thread 0's own job count
	constexpr i32 SMEM_STAGING_FREE = 248;           // jobs whose staging reads the publisher has finished
	constexpr i32 SMEM_QUEUE = 256;                  // 8 copy-out job entries of 32 bytes {dst, done, kind, amount}
	constexpr i32 SMEM_ITEMS = 512;                  // item handoff ring: 2 item indices
	constexpr i32 SMEM_RING = 1024;
	constexpr i32 SMEM_STAGING = SMEM_RING + SLOTS * SLOT_BYTES;
	constexpr i32 SMEM_BYTES = 227 * 1024; // requested dynamic shared memory (>= SMEM_STAGING + STAGING_BYTES + 1023)
	static_assert(SMEM_STAGING + STAGING_BYTES + 1023 <= SMEM_BYTES, "expert kernel shared memory");

	// k-stages per ring slot by token-tile width: one bulk copy pair per slot; small tiles take several k-stages so a
	// slot still carries enough bytes
	constexpr i32 SLOT_STAGES_32 = 4;
	constexpr i32 SLOT_STAGES_64 = 2;
	constexpr i32 SLOT_STAGES_128 = 2;

	__host__ __device__ constexpr i32 StagesPerSlot(i32 tile_rows)
	{
		return tile_rows >= 160 ? 1 : (tile_rows <= 32 ? SLOT_STAGES_32 : (tile_rows <= 64 ? SLOT_STAGES_64 : SLOT_STAGES_128));
	}

	static_assert(SLOT_STAGES_32 * (32 * 128 + WEIGHT_BLOCK_BYTES) <= SLOT_BYTES && 64 % SLOT_STAGES_32 == 0, "32-token slot");
	static_assert(SLOT_STAGES_64 * (64 * 128 + WEIGHT_BLOCK_BYTES) <= SLOT_BYTES && 64 % SLOT_STAGES_64 == 0, "64-token slot");
	static_assert(SLOT_STAGES_128 * (128 * 128 + WEIGHT_BLOCK_BYTES) <= SLOT_BYTES && 64 % SLOT_STAGES_128 == 0, "128-token slot");
	static_assert(256 * 128 + WEIGHT_BLOCK_BYTES <= SLOT_BYTES, "256-row slot");

	// trace parameter sizes
	constexpr i32 EXPERT_TRACE_LANES = 10; // producer, publisher, 8 consumer warps

	using ExpertTrace = okc::TraceHandle<EXPERT_TRACE_LANES>;

	// NVFP4 dequantization
	// Two E4M3 block scales of one k16 step (low byte: row g, high byte: row g + 8) -> bf16x2 of scale * 2^119.
	// FAST (prepare() checked that every scale byte is a positive normal, 0x08..0x7E): the bf16 bits of value * 2^119
	// are exactly (b << 4) + 0x7780 (exponent rebias 120 + 119, mantissa moved up 4 bits): one byte permute and one IMAD
	// for the pair. `multiplier16` is 16 from the host for small tiles, or 16 plus an opaque zero, so the shift stays an
	// IMAD on the FMA pipe (ptxas turns a plain constant into a shift). Otherwise the decode through f16: exact for every
	// finite scale, negative and zero included.
	template<bool FAST>
	__device__ __forceinline__ u32 ScalePair(u32 word, i32 high, u32 multiplier16)
	{
		if constexpr (FAST)
		{
			return __byte_perm(word, 0u, high ? 0x4342 : 0x4140) * multiplier16 + 0x77807780u;
		}
		else
		{
			const u32 halves = ptx::E4m3x2ToF16((word >> (16 * high)) & 0xFFFF);
			// f16 (exact for every e4m3 value) -> bf16 with the exponent rebiased by 112 + 119; a zero stays zero, the sign stays
			const u32 magnitude = (halves >> 3) & 0x0FFF0FFFu;
			const u32 lower = (magnitude & 0xFFFFu) != 0 ? (magnitude & 0xFFFFu) + 0x7380u : 0u;
			const u32 upper = (magnitude >> 16) != 0 ? (magnitude >> 16) + 0x7380u : 0u;
			return (halves & 0x80008000u) | lower | (upper << 16);
		}
	}

	// 8 E2M1 codes (one 32-bit word, bit positions placed by the repack) -> the 4 bf16x2 registers of one thread's
	// wgmma A fragment, scaled. A register half holds (sign << 15 | magnitude << 6), which as bf16 bits is exactly
	// e2m1 * 2^-126 (subnormal for magnitude 1); times scale * 2^119 gives the weight * 2^-7 (the epilogue's global
	// scale carries the 2^7). Code bit positions (m0, m1, m2, sign):
	//   a0 (row g):     code A (6, 7, 8, 15),   code B (22, 23, 24, 31)   q & M
	//   a1 (row g + 8): code A (2, 3, 4, 11),   code B (18, 19, 20, 27)   (q * 16) & M
	//   a2 (row g):     code A (28, 29, 30, 5), code B (12, 13, 14, 21)   rotl(q, 10) & M
	//   a3 (row g + 8): code A (0, 1, 26, 9),   code B (16, 17, 10, 25)   (q * 64) & 0x80C080C0 | rotl(q, 14) & 0x01000100
	// 7 integer-pipe ops and 2 IMAD multiplies (opaque 16 / 64: FMA pipe) per 8 weights.
	__device__ __forceinline__ void Dequantize8(u32 codes, u32 scales, u32 (&fragment)[4], u32 multiplier16, u32 multiplier64)
	{
		u32 raw0;
		u32 raw1;
		u32 raw2;
		u32 raw3;
		ptx::DecodeE2m1(codes, multiplier16, multiplier64, raw0, raw1, raw2, raw3);
		fragment[0] = ptx::MulBf16x2Low(raw0, scales);
		fragment[1] = ptx::MulBf16x2High(raw1, scales);
		fragment[2] = ptx::MulBf16x2Low(raw2, scales);
		fragment[3] = ptx::MulBf16x2High(raw3, scales);
	}

	// SwiGLU's x * sigmoid(x) as 0.5 x (1 + tanh(x / 2)): one MUFU op instead of exp + reciprocal (the GEMM1
	// epilogue is MUFU-bound while the tensor cores idle).
	__device__ __forceinline__ f32 SiluTanh(f32 x)
	{
		return 0.5f * x * (1.f + ptx::TanhApprox(0.5f * x));
	}

	// expert kernel
	// One GEMM's operands. GEMM1: weights w13 (64 n-tiles), x = the gathered tokens, out = inter in tile layout.
	// GEMM2: weights w2 (32 n-tiles), x = inter, out = y row-major [rows, 4096] bf16.
	struct GemmArgs
	{
		const u8* weights;       // [32][n_tiles][64][4608]
		const u8* x;             // tile layout (byte base; a tile starting at row r0 is at r0 * 8192)
		const f32* global_scale; // [32]
		u8* out;
		i32 n_tiles;
		u32 multiplier16; // 16 and 64 from the host: see ScalePair / Dequantize8
		u32 multiplier64;
	};

	struct ExpertArgs
	{
		GemmArgs gemm1;
		GemmArgs gemm2;
		const int4* tiles;      // (expert, first row, width, real rows)
		const i32* tile_count;  // device scalar
		i32* counter;           // work-queue counter, zeroed by the first boundary kernel
		i32* gemm1_done; // [max tiles] GEMM1 n-tiles written per token tile (zeroed by the first boundary)
		ExpertTrace trace;
	};

	// Copy-out job queue in shared memory (consumer thread 0 -> publisher warp) at `queue` = base + SMEM_QUEUE: 8 entries
	// of 32 bytes {dst, done counter, kind (0: GEMM1 tile block, 1: GEMM2 token rows), bytes or tokens}; the counters sit
	// just below it (SMEM_PUBLISHED, SMEM_ENQUEUED, SMEM_STAGING_FREE).
	__device__ __forceinline__ void EnqueueCopyOut(
		volatile i64* queue, void* dst, i32* done, i32 kind, i32 amount)
	{
		volatile i32* enqueued = reinterpret_cast<volatile i32*>(queue) + (SMEM_ENQUEUED - SMEM_QUEUE) / 4;
		const i32 count = *enqueued;
		volatile i64* entry = queue + 4 * (count & 7);
		entry[0] = reinterpret_cast<i64>(dst);
		entry[1] = reinterpret_cast<i64>(done);
		reinterpret_cast<volatile i32*>(entry)[4] = kind;
		reinterpret_cast<volatile i32*>(entry)[5] = amount;
		*enqueued = count + 1;
		ptx::StoreReleaseShared(ptx::SharedAddress(const_cast<const i64*>(queue) + (SMEM_PUBLISHED - SMEM_QUEUE) / 8), count + 1);
	}

	// consumer thread 0: wait until the publisher has read every queued staging buffer
	__device__ __forceinline__ void WaitStagingFree(volatile i64* queue)
	{
		const i32 count = *(reinterpret_cast<volatile i32*>(queue) + (SMEM_ENQUEUED - SMEM_QUEUE) / 4);
		const u32 address =
			ptx::SharedAddress(reinterpret_cast<const i32*>(const_cast<const i64*>(queue)) + (SMEM_STAGING_FREE - SMEM_QUEUE) / 4);
		while (true)
		{
			const i32 freed = static_cast<i32>(ptx::LoadAcquireShared(address));
			if (freed >= count)
			{
				break;
			}
		}
	}

	// One work item on the consumer warpgroups: an (n-tile of 128 weight rows) x (token tile of N rows) block of
	// GEMM1 (gated: SwiGLU epilogue into inter, tile layout) or GEMM2 (y rows). The k loop walks the ring: per slot
	// SLOT_STAGES k-stages of [X block | weight blocks]; per k16 step each thread dequantizes 8 codes into its A fragment
	// (weights are the register A operand, M = 64 rows per warpgroup) and the warpgroup issues wgmma m64nNk16 against
	// the token tile in shared memory.
	// Small tiles (N <= 128, STAGE_GROUP): a whole k-stage (4 x k16) is one commit group and the next stage's conversion
	// overlaps it (double-buffered A fragments, one group in flight). A short group is shorter than the wgmma latency,
	// so consecutive groups accumulate into independent register sets (ACC_SETS = 2, and 4 for N = 32 where the k16 steps
	// of a group alternate too), summed before the epilogue. Wide tiles (N >= 160): one wgmma per commit group.
	// A ring slot is released once the first wait of the next slot proves its MMAs complete (every lane arrives:
	// each lane's shared loads are ordered before its own arrive).
	// Epilogue: the publisher warp copies the staged block out (the consumers go on with the next item).
	template<i32 TILE_ROWS, bool FAST>
	__device__ __forceinline__ void ConsumeItem(const GemmArgs& gemm, u8* ring, u8* staging, u32 barriers, i32& slot, u32& phase,
		i32 expert, i32 first_row, i32 n_tile, i32* done, volatile i64* queue)
	{
		// small tiles: multipliers ptxas cannot see (host values), so the shifts run as IMAD on the FMA-heavy pipe; the
		// opaque zero keeps the wide tiles' constants out of the compiler's reach the same way
		const u32 opaque_zero = TILE_ROWS <= 64 ? ptx::OpaqueZeroU32() : 0u;
		const u32 multiplier16 = TILE_ROWS <= 64 ? gemm.multiplier16 : 16u + opaque_zero;
		const u32 multiplier64 = TILE_ROWS <= 64 ? gemm.multiplier64 : 64u + opaque_zero;
		constexpr i32 SLOT_STAGES = StagesPerSlot(TILE_ROWS);
		constexpr i32 X_BYTES = TILE_ROWS * 128; // token-tile bytes per k-stage
		constexpr bool STAGE_GROUP = TILE_ROWS <= 128;
		constexpr i32 ACC_SETS = STAGE_GROUP ? (TILE_ROWS <= 32 ? 4 : 2) : 1;
		const i32 consumer_id = threadIdx.x - CONSUMER_BASE;
		const i32 warpgroup = consumer_id >> 7;
		const i32 warp = (consumer_id >> 5) & 3;
		const i32 lane = consumer_id & 31;
		const i32 row_group = lane >> 2;
		f32 acc[128];
		f32 acc2[128]; // ACC_SETS >= 2: only the first N / 2 are live
		f32 acc3[128]; // ACC_SETS == 4 only
		f32 acc4[128];
#pragma unroll
		for (i32 i = 0; i < TILE_ROWS / 2; ++i)
		{
			acc[i] = 0.f;
		}
#pragma unroll
		for (i32 i = 0; i < (ACC_SETS > 1 ? TILE_ROWS / 2 : 0); ++i)
		{
			acc2[i] = 0.f;
		}
#pragma unroll
		for (i32 i = 0; i < (ACC_SETS > 2 ? TILE_ROWS / 2 : 0); ++i)
		{
			acc3[i] = 0.f;
		}
#pragma unroll
		for (i32 i = 0; i < (ACC_SETS > 3 ? TILE_ROWS / 2 : 0); ++i)
		{
			acc4[i] = 0.f;
		}
		u32 a_fragments[STAGE_GROUP ? 8 : 2][4];
		i32 prev_slot = -1;
		const i32 code_offset = ((warpgroup * 4 + warp) * 32 + lane) * 16;
		const i32 scale_offset = 4096 + ((warpgroup * 4 + warp) * 8 + row_group) * 8;
		// codes and scales are loaded one k-stage ahead, across slot boundaries too
		ptx::MbarWait(barriers + SMEM_FULL_BARRIER + 8 * slot, phase);
		uint4 next_codes = *reinterpret_cast<const uint4*>(ring + slot * SLOT_BYTES + SLOT_STAGES * X_BYTES + code_offset);
		uint2 next_scales = *reinterpret_cast<const uint2*>(ring + slot * SLOT_BYTES + SLOT_STAGES * X_BYTES + scale_offset);
		for (i32 slot_step = 0; slot_step < K_STAGES / SLOT_STAGES; ++slot_step)
		{
			u8* slot_data = ring + slot * SLOT_BYTES;
			const u8* code_base = slot_data + SLOT_STAGES * X_BYTES + code_offset;
			const u8* scale_base = slot_data + SLOT_STAGES * X_BYTES + scale_offset;
			const u64 desc_base = DescSwizzle128(ptx::SharedAddress(slot_data));
			if (slot_step > 0)
			{
				ptx::MbarWait(barriers + SMEM_FULL_BARRIER + 8 * slot, phase);
				next_codes = *reinterpret_cast<const uint4*>(code_base);
				next_scales = *reinterpret_cast<const uint2*>(scale_base);
			}
#pragma unroll
			for (i32 slot_stage = 0; slot_stage < SLOT_STAGES; ++slot_stage)
			{
				const uint4 codes = next_codes;
				const uint2 scales = next_scales;
				if (slot_stage + 1 < SLOT_STAGES)
				{
					next_codes = *reinterpret_cast<const uint4*>(code_base + (slot_stage + 1) * WEIGHT_BLOCK_BYTES);
					next_scales = *reinterpret_cast<const uint2*>(scale_base + (slot_stage + 1) * WEIGHT_BLOCK_BYTES);
				}
				// the k-stage's token block sits slot_stage * X_BYTES into the slot
				const u64 desc = desc_base + static_cast<u64>((slot_stage * X_BYTES) >> 4);
				if constexpr (STAGE_GROUP)
				{
#pragma unroll
					for (i32 j = 0; j < 4; ++j)
					{
						const u32 code_word = j == 0 ? codes.x : j == 1 ? codes.y : j == 2 ? codes.z : codes.w;
						const u32 scale_word = j < 2 ? scales.x : scales.y; // k16 steps (j & ~1, j | 1): bytes 0,1 / 2,3
						Dequantize8(code_word, ScalePair<FAST>(scale_word, j & 1, multiplier16), a_fragments[(slot_stage & 1) * 4 + j], multiplier16,
							multiplier64);
					}
					ptx::WgmmaFence();
#pragma unroll
					for (i32 j = 0; j < 4; ++j)
					{
						ptx::WgmmaBf16RsScaled<TILE_ROWS>(ACC_SETS > 2 ? ((slot_stage & 1) ? ((j & 1) ? acc4 : acc2) : ((j & 1) ? acc3 : acc))
														   : ((ACC_SETS > 1 && (slot_stage & 1)) ? acc2 : acc),
							a_fragments[(slot_stage & 1) * 4 + j], desc + 2 * j, 1);
					}
					ptx::WgmmaCommit();
					ptx::WgmmaWait<1>();
					// the previous slot's MMAs completed with this stage's first wait: hand the slot back early
					if (slot_stage == 0 && prev_slot >= 0)
					{
						ptx::MbarArrive(barriers + SMEM_EMPTY_BARRIER + 8 * prev_slot);
					}
				}
				else
				{
#pragma unroll
					for (i32 j = 0; j < 4; ++j)
					{
						const u32 code_word = j == 0 ? codes.x : j == 1 ? codes.y : j == 2 ? codes.z : codes.w;
						const u32 scale_word = j < 2 ? scales.x : scales.y;
						Dequantize8(code_word, ScalePair<FAST>(scale_word, j & 1, multiplier16), a_fragments[j & 1], multiplier16, multiplier64);
						ptx::WgmmaFence();
						ptx::WgmmaBf16RsScaled<TILE_ROWS>(acc, a_fragments[j & 1], desc + 2 * j, 1);
						ptx::WgmmaCommit();
						ptx::WgmmaWait<1>();
						if (slot_stage == 0 && j == 0 && prev_slot >= 0)
						{
							ptx::MbarArrive(barriers + SMEM_EMPTY_BARRIER + 8 * prev_slot);
						}
					}
				}
			}
			prev_slot = slot;
			if (++slot == SLOTS)
			{
				slot = 0;
				phase ^= 1;
			}
		}
		ptx::WgmmaWait<0>();
		ptx::MbarArrive(barriers + SMEM_EMPTY_BARRIER + 8 * prev_slot);
		if constexpr (ACC_SETS > 3)
		{
#pragma unroll
			for (i32 i = 0; i < TILE_ROWS / 2; ++i)
			{
				acc[i] = (acc[i] + acc3[i]) + (acc2[i] + acc4[i]);
			}
		}
		else if constexpr (ACC_SETS > 1)
		{
#pragma unroll
			for (i32 i = 0; i < TILE_ROWS / 2; ++i)
			{
				acc[i] += acc2[i];
			}
		}

		// epilogue through the staging buffer; the publisher warp copies it out while the next item's loop runs
		const f32 out_scale = gemm.global_scale[expert] * 128.f;
		if (consumer_id == 0)
		{
			WaitStagingFree(queue);
		}
		ptx::NamedBarrierSync(1, CONSUMER_THREADS); // the previous item's copy-out is done reading the staging buffer
		if (done)
		{
			const i32 warp_id = warpgroup * 4 + warp;
			// stmatrix.trans: the accumulator fragment of an 8-token group is an 8 x 8 matrix [row g][token]; stored
			// transposed, each token's 8 rows (16 bytes) land in its tile-layout chunk, one instruction per 4 groups
#pragma unroll
			for (i32 group_quad = 0; group_quad < TILE_ROWS / 32; ++group_quad)
			{
				u32 matrix[4];
#pragma unroll
				for (i32 quad_group = 0; quad_group < 4; ++quad_group)
				{
					const i32 group = 4 * group_quad + quad_group;
					const f32 gated0 = SiluTanh(acc[4 * group] * out_scale) * (acc[4 * group + 2] * out_scale);
					const f32 gated1 = SiluTanh(acc[4 * group + 1] * out_scale) * (acc[4 * group + 3] * out_scale);
					matrix[quad_group] = ptx::PackBf16(gated0, gated1);
				}
				const i32 octet_row = lane & 7;
				const i32 token_row = 8 * (4 * group_quad + (lane >> 3)) + octet_row;
				const u32 address = ptx::SharedAddress(staging + token_row * 128 + ((warp_id ^ octet_row) << 4));
				ptx::StMatrixX4Trans(address, matrix[0], matrix[1], matrix[2], matrix[3]);
			}
			// the publisher copies the staged block out with one bulk copy, then publishes `done`
			ptx::FenceProxyAsync();
			ptx::NamedBarrierSync(1, CONSUMER_THREADS);
			if (consumer_id == 0)
			{
				EnqueueCopyOut(queue, gemm.out + static_cast<u64>(first_row) * 8192 + static_cast<u64>(n_tile) * TILE_ROWS * 128, done, 0, TILE_ROWS * 128);
			}
		}
		else
		{
			// halves of up to 128 tokens through the 128-row staging buffer (272-byte pitch): half 1 (tiles over 128
			// rows) holds N - 128 rows. The last half goes to the publisher (its copy overlaps the next item); a first
			// half is copied by the consumers, since the second half needs the staging buffer right away.
			auto store_half = [&]<i32 HALF, i32 TOKEN_GROUPS>()
			{
				if (HALF)
				{
					ptx::NamedBarrierSync(1, CONSUMER_THREADS);
				}
				// stmatrix.trans per 8-token group: two 8 x 8 matrices (this warp's columns 16w..16w+7, 16w+8..16w+15)
#pragma unroll
				for (i32 group_pair = 0; group_pair < TOKEN_GROUPS / 2; ++group_pair)
				{
					u32 matrix[4];
#pragma unroll
					for (i32 pair_group = 0; pair_group < 2; ++pair_group)
					{
						const i32 acc_index = 4 * (2 * group_pair + pair_group + HALF * 16);
						matrix[2 * pair_group] = ptx::PackBf16(acc[acc_index] * out_scale, acc[acc_index + 1] * out_scale);
						matrix[2 * pair_group + 1] = ptx::PackBf16(acc[acc_index + 2] * out_scale, acc[acc_index + 3] * out_scale);
					}
					const i32 octet = lane >> 3;
					const i32 octet_row = lane & 7;
					const i32 token = 8 * (2 * group_pair + (octet >> 1)) + octet_row;
					const u32 address = ptx::SharedAddress(staging + token * 272 + ((warpgroup * 4 + warp) * 16 + 8 * (octet & 1)) * 2);
					ptx::StMatrixX4Trans(address, matrix[0], matrix[1], matrix[2], matrix[3]);
				}
				constexpr i32 TOKENS = 8 * TOKEN_GROUPS;
				if (HALF == (TILE_ROWS > 128 ? 1 : 0))
				{
					ptx::NamedBarrierSync(1, CONSUMER_THREADS);
					if (consumer_id == 0)
					{
						EnqueueCopyOut(queue, gemm.out + (static_cast<u64>(first_row + HALF * 128) * 4096 + n_tile * 128) * 2, done, 1, TOKENS);
					}
				}
				else
				{
					ptx::NamedBarrierSync(1, CONSUMER_THREADS);
					for (i32 i = consumer_id; i < TOKENS * 16; i += CONSUMER_THREADS)
					{
						const i32 token = i >> 4;
						const i32 chunk = i & 15;
						*reinterpret_cast<uint4*>(gemm.out + (static_cast<u64>(first_row + HALF * 128 + token) * 4096 + n_tile * 128) * 2
							+ chunk * 16) = *reinterpret_cast<const uint4*>(staging + token * 272 + chunk * 16);
					}
				}
			};
			store_half.template operator()<0, (TILE_ROWS > 128 ? 16 : TILE_ROWS / 8)>();
			if constexpr (TILE_ROWS > 128)
			{
				store_half.template operator()<1, (TILE_ROWS - 128) / 8>();
			}
		}
	}

	// Both expert GEMMs in one persistent launch: GRID = #SMs CTAs of THREADS.
	//   work queue: one global counter hands out items in order: every GEMM1 item (token tile x 64 n-tiles of the
	//     interleaved gate/up rows), then every GEMM2 item (token tile x 32 n-tiles); the plan lists the tiles
	//     biggest first. A GEMM2 item's loads wait until all 64 GEMM1 n-tiles of its token tile have been written
	//     (per-tile done counters, acquire); GEMM1 items never wait.
	//   warp roles: thread 0 = producer (claims items, hands each one to the consumers through a 2-entry shared ring,
	//     streams its k-stages into the 4-slot ring with two bulk copies per slot, one L2 prefetch a slot ahead);
	//     warp 1 = publisher (copies staged epilogue blocks out: GEMM1 with one bulk store, then waits for it, fences
	//     (async proxy, then acq_rel at gpu scope) and bumps the tile's done counter; GEMM2 rows with plain stores);
	//     warps 4..11 = two consumer warpgroups (ConsumeItem); the producer warpgroup gives registers up (setmaxnreg
	//     40 / 232).
	//   barriers: ring full (count 1 + tx bytes) / empty (count 256: every consumer lane arrives), item full (1) /
	//     empty (256), named barrier 1 over the 256 consumer threads (item handoff, staging reuse).
	//   exit: the producer claims an index >= item count and hands it on; consumer thread 0 publishes -(jobs + 1) so
	//     the publisher drains the queue and stops.
	// Invariants: the done counters and the work counter are zeroed earlier in the same graph (boundary 1); a GEMM1
	// tile block is visible to other CTAs' bulk loads only after the publisher's bulk-store wait + proxy fence +
	// release; the staging buffer is reused only after the publisher acknowledged the previous job (SMEM_STAGING_FREE).
	template<bool FAST>
	__global__ __launch_bounds__(THREADS, 1) void ExpertKernel(ExpertArgs args)
	{
		PdlEnter();
		extern __shared__ __align__(1024) u8 smem_raw[];
		u8* base = smem_raw + ptx::PadTo1024(ptx::SharedAddress(smem_raw));
		const u32 barriers = ptx::SharedAddress(base);
		volatile i32* item_ring = reinterpret_cast<volatile i32*>(base + SMEM_ITEMS);
		u8* ring = base + SMEM_RING;
		u8* staging = base + SMEM_STAGING;
		volatile i64* queue = reinterpret_cast<volatile i64*>(base + SMEM_QUEUE);
		const i32 warp_index = threadIdx.x >> 5;
		if (threadIdx.x == 0)
		{
			*reinterpret_cast<volatile i32*>(base + SMEM_PUBLISHED) = 0;
			*reinterpret_cast<volatile i32*>(base + SMEM_ENQUEUED) = 0;
			*reinterpret_cast<volatile i32*>(base + SMEM_STAGING_FREE) = 0;
			for (i32 ring_slot = 0; ring_slot < SLOTS; ++ring_slot)
			{
				ptx::MbarInit(barriers + SMEM_FULL_BARRIER + 8 * ring_slot, 1);
				ptx::MbarInit(barriers + SMEM_EMPTY_BARRIER + 8 * ring_slot, 8 * 32);
			}
			for (i32 k = 0; k < 2; ++k)
			{
				ptx::MbarInit(barriers + SMEM_ITEM_FULL + 8 * k, 1);
				ptx::MbarInit(barriers + SMEM_ITEM_EMPTY + 8 * k, CONSUMER_THREADS);
			}
			ptx::FenceMbarrierInit();
		}
		__syncthreads();
		const i32 tile_count = *args.tile_count;
		const i32 gemm1_items = tile_count * args.gemm1.n_tiles;
		const i32 items = gemm1_items + tile_count * args.gemm2.n_tiles;
		i32 slot = 0;
		u32 phase = 0;
		if (threadIdx.x < CONSUMER_BASE)
		{
			ptx::SetMaxNRegDec<40>();
			if (threadIdx.x == 0)
			{
				i32 k = 0;
				u32 item_phase = 0;
				while (true)
				{
					ptx::MbarWait(barriers + SMEM_ITEM_EMPTY + 8 * k, item_phase ^ 1);
					const i32 item = atomicAdd(args.counter, 1);
					item_ring[k] = item;
					ptx::MbarArrive(barriers + SMEM_ITEM_FULL + 8 * k);
					if (item >= items)
					{
						break;
					}
					const bool is_gemm2 = item >= gemm1_items;
					const GemmArgs& gemm = is_gemm2 ? args.gemm2 : args.gemm1;
					const i32 local_item = is_gemm2 ? item - gemm1_items : item;
					const i32 tile = local_item / gemm.n_tiles;
					const i32 n_tile = local_item - tile * gemm.n_tiles;
					const int4 tile_info = args.tiles[tile];
					const i32 expert = tile_info.x;
					const i32 first_row = tile_info.y;
					const i32 tile_rows = tile_info.z;
					if (is_gemm2)
					{
						const i32 needed = args.gemm1.n_tiles;
						while (true)
						{
							const i32 done = ptx::LoadAcquire(args.gemm1_done + tile);
							if (done >= needed)
							{
								break;
							}
							__nanosleep(64);
						}
						// the inter tile was written by other CTAs' bulk stores: order it before this CTA's bulk loads
						ptx::FenceProxyAsyncGlobal();
					}
					const i32 slots = K_STAGES / StagesPerSlot(tile_rows);
					const u32 x_chunk = StagesPerSlot(tile_rows) * tile_rows * 128;
					const u32 weight_chunk = StagesPerSlot(tile_rows) * WEIGHT_BLOCK_BYTES;
					const u8* weight_src = gemm.weights + (static_cast<u64>(expert * gemm.n_tiles + n_tile) * K_STAGES) * WEIGHT_BLOCK_BYTES;
					const u8* x_src = gemm.x + static_cast<u64>(first_row) * 8192;
					// the item's first slot: a head start while the previous item's last slots are consumed
					ptx::BulkPrefetchL2(weight_src, weight_chunk);
					for (i32 slot_step = 0; slot_step < slots; ++slot_step)
					{
						if (slot_step + 1 < slots)
						{
							ptx::BulkPrefetchL2(weight_src + weight_chunk, weight_chunk);
						}
						{
							ptx::MbarWait(barriers + SMEM_EMPTY_BARRIER + 8 * slot, phase ^ 1);
						}
						const u32 full_barrier = barriers + SMEM_FULL_BARRIER + 8 * slot;
						ptx::MbarArriveExpectTx(full_barrier, x_chunk + weight_chunk);
						const u32 dst = ptx::SharedAddress(ring + slot * SLOT_BYTES);
						ptx::BulkLoad(dst, x_src, x_chunk, full_barrier);
						ptx::BulkLoad(dst + x_chunk, weight_src, weight_chunk, full_barrier);
						x_src += x_chunk;
						weight_src += weight_chunk;
						if (++slot == SLOTS)
						{
							slot = 0;
							phase ^= 1;
						}
					}
					k ^= 1;
					if (k == 0)
					{
						item_phase ^= 1;
					}
				}
			}
			else if (threadIdx.x >= 32 && threadIdx.x < 64)
			{
				// publisher warp: copies each staged epilogue block out (the consumers go on with their next item),
				// frees the staging buffer once read, and for GEMM1 blocks waits for the bulk store, then releases at
				// gpu scope and bumps the tile's done counter (acquired by other CTAs' producers)
				const i32 lane = threadIdx.x - 32;
				const u32 staging_address = ptx::SharedAddress(staging);
				i32 seen = 0;
				while (true)
				{
					i32 published = static_cast<i32>(ptx::LoadAcquireShared(ptx::SharedAddress(base + SMEM_PUBLISHED)));
					published = __shfl_sync(0xffffffffu, published, 0); // one value for the whole warp
					const i32 available = published < 0 ? -published - 1 : published;
					while (seen < available)
					{
						volatile i64* entry = queue + 4 * (seen & 7);
						u8* dst = reinterpret_cast<u8*>(entry[0]);
						i32* done = reinterpret_cast<i32*>(entry[1]);
						const i32 kind = reinterpret_cast<volatile i32*>(entry)[4];
						const i32 amount = reinterpret_cast<volatile i32*>(entry)[5];
						if (kind == 0)
						{
							// one contiguous tile-layout block: a single bulk copy
							if (lane == 0)
							{
								ptx::BulkStore(dst, staging_address, amount);
								ptx::BulkCommit();
								ptx::BulkWaitRead<0>();
							}
						}
						else
						{
							// token rows of 256 bytes (272-byte staging pitch), 16 bytes per lane
							for (i32 i = lane; i < amount * 16; i += 32)
							{
								const i32 token = i >> 4;
								const i32 chunk = i & 15;
								*reinterpret_cast<uint4*>(dst + static_cast<u64>(token) * 8192 + chunk * 16) =
									*reinterpret_cast<const uint4*>(staging + token * 272 + chunk * 16);
							}
						}
						__syncwarp(); // after lane 0's bulk-copy read of the staging buffer completed
						ptx::StoreReleaseShared(ptx::SharedAddress(base + SMEM_STAGING_FREE), seen + 1);
						if (lane == 0 && kind == 0)
						{
							// a bulk (async-proxy) store: wait for its writes first
							ptx::BulkWait<0>();
							ptx::FenceProxyAsyncGlobal();
							ptx::FenceAcqRelGpu();
							atomicAdd(done, 1);
						}
						++seen;
					}
					if (published < 0)
					{
						break;
					}
					__nanosleep(64);
				}
				ptx::BulkWait<0>();
			}
		}
		else
		{
			ptx::SetMaxNRegInc<232>();
			i32 k = 0;
			u32 item_phase = 0;
			while (true)
			{
				ptx::MbarWait(barriers + SMEM_ITEM_FULL + 8 * k, item_phase);
				const i32 item = item_ring[k];
				ptx::NamedBarrierSync(1, CONSUMER_THREADS);
				ptx::MbarArrive(barriers + SMEM_ITEM_EMPTY + 8 * k); // every thread: each reader orders its own read
				if (item >= items)
				{
					if (threadIdx.x == CONSUMER_BASE)
					{
						// the publisher drains the queue and exits
						const i32 enqueued = *reinterpret_cast<volatile i32*>(base + SMEM_ENQUEUED);
						ptx::StoreReleaseShared(ptx::SharedAddress(base + SMEM_PUBLISHED), -(enqueued + 1));
					}
					break;
				}
				k ^= 1;
				if (k == 0)
				{
					item_phase ^= 1;
				}
				const bool is_gemm1 = item < gemm1_items;
				const GemmArgs& gemm = is_gemm1 ? args.gemm1 : args.gemm2;
				const i32 local_item = is_gemm1 ? item : item - gemm1_items;
				const i32 tile = local_item / gemm.n_tiles;
				const i32 n_tile = local_item - tile * gemm.n_tiles;
				const int4 tile_info = args.tiles[tile];
				i32* done = is_gemm1 ? args.gemm1_done + tile : nullptr;
				switch (tile_info.z)
				{
				case 32:
					ConsumeItem<32, FAST>(gemm, ring, staging, barriers, slot, phase, tile_info.x, tile_info.y, n_tile, done, queue);
					break;
				case 64:
					ConsumeItem<64, FAST>(gemm, ring, staging, barriers, slot, phase, tile_info.x, tile_info.y, n_tile, done, queue);
					break;
				case 128:
					ConsumeItem<128, FAST>(gemm, ring, staging, barriers, slot, phase, tile_info.x, tile_info.y, n_tile, done, queue);
					break;
				case 160:
					ConsumeItem<160, FAST>(gemm, ring, staging, barriers, slot, phase, tile_info.x, tile_info.y, n_tile, done, queue);
					break;
				case 192:
					ConsumeItem<192, FAST>(gemm, ring, staging, barriers, slot, phase, tile_info.x, tile_info.y, n_tile, done, queue);
					break;
				default:
					ConsumeItem<256, FAST>(gemm, ring, staging, barriers, slot, phase, tile_info.x, tile_info.y, n_tile, done, queue);
					break;
				}
			}
		}
	}

	// plan
	// An expert's last (remainder) tile: its rows rounded up to 32, 64, 128, 160, 192 or 256 (0: no remainder).
	__device__ __forceinline__ i32 RemainderTile(i32 rows)
	{
		if (rows == 0)
		{
			return 0;
		}
		if (rows <= 32)
		{
			return 32;
		}
		if (rows <= 64)
		{
			return 64;
		}
		if (rows <= 128)
		{
			return 128;
		}
		if (rows <= 160)
		{
			return 160;
		}
		if (rows <= 192)
		{
			return 192;
		}
		return 256;
	}

	// One warp, lane e = expert e: the tile list, biggest first (all 256-row tiles, then 192, 160, 128, 64, 32). Each
	// expert's rows stay contiguous in tile-row order: full 256-row tiles, then its remainder tile.
	__device__ __forceinline__ void PlanWarp(
		const i32* __restrict__ counts, int4* __restrict__ tiles, i32* __restrict__ tile_count, i32 expert)
	{
		constexpr i32 CLASSES = 6;
		constexpr i32 WIDTH[CLASSES] = { 256, 192, 160, 128, 64, 32 };
		const i32 count = counts[expert];
		const i32 full_tiles = count >> 8;
		const i32 remainder = count & 255;
		const i32 last_width = RemainderTile(remainder);
		// tile_counts: [0] rows, [1 + k] tiles of width class k
		i32 tile_counts[1 + CLASSES];
		tile_counts[0] = full_tiles * 256 + last_width;
#pragma unroll
		for (i32 k = 0; k < CLASSES; ++k)
		{
			tile_counts[1 + k] = (k == 0 ? full_tiles : 0) + (last_width == WIDTH[k]);
		}
		i32 inclusive[1 + CLASSES];
#pragma unroll
		for (i32 k = 0; k < 1 + CLASSES; ++k)
		{
			inclusive[k] = ptx::LanePrefixSum(tile_counts[k], expert);
		}
		const i32 first_row = inclusive[0] - tile_counts[0];
		// class k's tiles start after every wider class's; this expert's tiles of the class after the lower lanes'
		i32 base = 0;
#pragma unroll
		for (i32 k = 0; k < CLASSES; ++k)
		{
			const i32 first_tile = base + inclusive[1 + k] - tile_counts[1 + k];
			if (k == 0)
			{
				for (i32 i = 0; i < full_tiles; ++i)
				{
					tiles[first_tile + i] = make_int4(expert, first_row + 256 * i, 256, 256);
				}
			}
			if (last_width == WIDTH[k])
			{
				tiles[first_tile + (k == 0 ? full_tiles : 0)] = make_int4(expert, first_row + 256 * full_tiles, last_width, remainder);
			}
			base += __shfl_sync(0xffffffffu, inclusive[1 + k], 31);
		}
		if (expert == 31)
		{
			*tile_count = base;
		}
	}

	// gather
	constexpr i32 GATHER_TRACE_LANES = 1;
	using GatherTrace = okc::TraceHandle<GATHER_TRACE_LANES>;

	// grid T + 32 * PAD_FILL_PARTS, 256 threads. Token blocks: RMSNorm (eps 1e-5) * (1 + w) of the pooler row in
	// bf16, written into every local route's tile slot (32 bytes per thread per route); 8 threads work out the routes'
	// rows while the row load is in flight. Every block scans the 32 expert counts itself (no separate plan launch);
	// block 0 also writes the plan. Pad blocks zero their part of each expert's remainder-tile pad rows, so the tile's
	// bulk loads read defined values.
	__global__ __launch_bounds__(256, 1) void ExpertGatherKernel(const __nv_bfloat16* __restrict__ pooled,
		const __nv_bfloat16* __restrict__ norm_weights, const i32* __restrict__ local_id, const i32* __restrict__ position,
		const i32* __restrict__ counts, u8* __restrict__ token_tiles, i32* __restrict__ route_row, i32 tokens, int4* __restrict__ tiles,
		i32* __restrict__ tile_count, GatherTrace trace)
	{
		PdlEnter();
		const i32 token = blockIdx.x;
		const i32 thread = threadIdx.x;
		__shared__ f32 partial[8];
		__shared__ i32 offsets[32];
		if (thread < 32)
		{
			const i32 count = counts[thread];
			const i32 rows = (count >> 8) * 256 + RemainderTile(count & 255);
			offsets[thread] = ptx::LanePrefixSum(rows, thread) - rows;
			if (blockIdx.x == 0)
			{
				PlanWarp(counts, tiles, tile_count, thread);
			}
		}
		if (token >= tokens)
		{
			__syncthreads();
			// pad-row zero fill: block T + e * PARTS + part zeroes part of expert e's pad rows
			const i32 pad_block = token - tokens;
			const i32 expert = pad_block / PAD_FILL_PARTS;
			const i32 part = pad_block % PAD_FILL_PARTS;
			const i32 count = counts[expert];
			const i32 remainder = count & 255;
			const i32 width = RemainderTile(remainder);
			const i32 first_row = offsets[expert] + 256 * (count >> 8);
			for (i32 pad_row = remainder + part; pad_row < width; pad_row += PAD_FILL_PARTS)
			{
				for (i32 i = thread; i < 64 * 8; i += 256)
				{
					const i32 stage = i >> 3;
					const i32 chunk = i & 7;
					*reinterpret_cast<uint4*>(token_tiles + static_cast<u64>(first_row) * 8192 + static_cast<u64>(stage) * width * 128 + pad_row * 128
						+ chunk * 16) = make_uint4(0, 0, 0, 0);
				}
			}
			return;
		}
		// thread tid handles elements [16 tid, 16 tid + 16): k-stage tid / 4, chunks 2 (tid % 4) and 2 (tid % 4) + 1
		const uint4* src = reinterpret_cast<const uint4*>(pooled + static_cast<u64>(token) * 4096 + thread * 16);
		const uint4 words0 = src[0];
		const uint4 words1 = src[1];
		__shared__ i64 route_base[8];
		__shared__ i32 route_width[8];
		__shared__ i32 route_row_in_tile[8];
		__syncwarp();
		if (thread < 8)
		{
			const i32 k = thread;
			const i32 local_expert = local_id[token * 8 + k];
			if (local_expert < 0)
			{
				route_row[token * 8 + k] = -1;
				route_width[k] = 0;
			}
			else
			{
				const i32 route_position = position[token * 8 + k];
				const i32 count = counts[local_expert];
				const i32 tile = route_position >> 8;
				const i32 first_row = offsets[local_expert] + 256 * tile;
				const i32 row_in_tile = route_position & 255;
				const i32 width = tile < (count >> 8) ? 256 : RemainderTile(count & 255);
				route_row[token * 8 + k] = first_row + row_in_tile;
				route_base[k] = static_cast<i64>(first_row) * 8192 + row_in_tile * 128;
				route_width[k] = width;
				route_row_in_tile[k] = row_in_tile;
			}
		}
		f32 values[16];
		const __nv_bfloat162* pairs0 = reinterpret_cast<const __nv_bfloat162*>(&words0);
		const __nv_bfloat162* pairs1 = reinterpret_cast<const __nv_bfloat162*>(&words1);
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float2 pair0 = __bfloat1622float2(pairs0[i]);
			const float2 pair1 = __bfloat1622float2(pairs1[i]);
			values[2 * i] = pair0.x;
			values[2 * i + 1] = pair0.y;
			values[8 + 2 * i] = pair1.x;
			values[8 + 2 * i + 1] = pair1.y;
		}
		f32 sum_squares = 0.f;
#pragma unroll
		for (i32 i = 0; i < 16; ++i)
		{
			sum_squares += values[i] * values[i];
		}
		sum_squares = ptx::WarpSum(sum_squares);
		if ((thread & 31) == 0)
		{
			partial[thread >> 5] = sum_squares;
		}
		__syncthreads();
		f32 total = 0.f;
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			total += partial[i];
		}
		const f32 rms = rsqrtf(total / 4096.f + 1e-5f);
		u32 words[8];
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float4 norm_quad = OnePlusWeight4(norm_weights + thread * 16 + 4 * i);
			words[2 * i] = ptx::PackBf16(values[4 * i] * rms * norm_quad.x, values[4 * i + 1] * rms * norm_quad.y);
			words[2 * i + 1] = ptx::PackBf16(values[4 * i + 2] * rms * norm_quad.z, values[4 * i + 3] * rms * norm_quad.w);
		}
		const i32 stage = thread >> 2;
		const i32 first_chunk = 2 * (thread & 3);
#pragma unroll
		for (i32 k = 0; k < 8; ++k)
		{
			const i32 width = route_width[k]; // written before the reduction's __syncthreads
			if (width == 0)
			{
				continue;
			}
			const i32 tile_row = route_row_in_tile[k];
			u8* row = token_tiles + route_base[k] + static_cast<u64>(stage) * width * 128;
			const i32 swizzle = tile_row & 7;
			*reinterpret_cast<uint4*>(row + ((first_chunk ^ swizzle) << 4)) = make_uint4(words[0], words[1], words[2], words[3]);
			*reinterpret_cast<uint4*>(row + (((first_chunk + 1) ^ swizzle) << 4)) = make_uint4(words[4], words[5], words[6], words[7]);
		}
	}

	// route
	constexpr i32 ROUTE_TRACE_LANES = 1;
	using RouteTrace = okc::TraceHandle<ROUTE_TRACE_LANES>;

	// grid ceil(T / 16), 512 threads, one warp per token: lane l holds experts 8 l + j; 8 rounds of a warp arg-max on the
	// biased score as an order-preserving u32. The key is the score's exact FP32 order: nothing is rounded, ties go to
	// the vote's lowest lane, so the lowest expert, and no choice depends on which experts are loaded. Weights =
	// selected sigmoid scores / their sum. Local routes take a position from block-local shared counters, then each block
	// reserves its range with one global atomic per expert (hot experts take thousands of routes).
	__global__ __launch_bounds__(ROUTE_WARPS * 32) void ExpertRouteKernel(const f32* __restrict__ logits, const f32* __restrict__ bias,
		const i32* __restrict__ local_start, i32* __restrict__ ids, f32* __restrict__ weights, i32* __restrict__ local_id,
		i32* __restrict__ position, i32* __restrict__ counts, i32 tokens, RouteTrace trace)
	{
		PdlEnter();
		__shared__ i32 block_count[32];
		__shared__ i32 block_base[32];
		const i32 token = blockIdx.x * ROUTE_WARPS + (threadIdx.x >> 5);
		const i32 lane = threadIdx.x & 31;
		if (threadIdx.x < 32)
		{
			block_count[threadIdx.x] = 0;
		}
		__syncthreads();
		i32 my_expert = 0;
		i32 my_local = 0;
		i32 my_position = 0;
		bool is_local = false;
		f32 my_weight = 0.f;
		if (token < tokens)
		{
			const f32* row = logits + static_cast<u64>(token) * 512;
			// lane l: experts 8 l .. 8 l + 7, 32-byte contiguous reads of both logit halves and the bias
			const float4 hi0 = reinterpret_cast<const float4*>(row + 8 * lane)[0];
			const float4 hi1 = reinterpret_cast<const float4*>(row + 8 * lane)[1];
			const float4 lo0 = reinterpret_cast<const float4*>(row + 256 + 8 * lane)[0];
			const float4 lo1 = reinterpret_cast<const float4*>(row + 256 + 8 * lane)[1];
			const float4 bias0 = reinterpret_cast<const float4*>(bias + 8 * lane)[0];
			const float4 bias1 = reinterpret_cast<const float4*>(bias + 8 * lane)[1];
			const f32 logit[8] = { hi0.x + lo0.x, hi0.y + lo0.y, hi0.z + lo0.z, hi0.w + lo0.w, hi1.x + lo1.x, hi1.y + lo1.y,
				hi1.z + lo1.z, hi1.w + lo1.w };
			const f32 biases[8] = { bias0.x, bias0.y, bias0.z, bias0.w, bias1.x, bias1.y, bias1.z, bias1.w };
			f32 score[8];
			u32 key[8];
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				const f32 scaled = logit[j] * 0.1767766952966369f; // 1 / sqrt(32)
				score[j] = 1.f / (1.f + expf(-scaled));
				const u32 bits = __float_as_uint(score[j] + biases[j]);
				const u32 ordered = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u); // unsigned order == float order
				key[j] = ordered;
			}
			i32 selected[8];
			f32 selected_score[8];
#pragma unroll
			for (i32 k = 0; k < 8; ++k)
			{
				u32 local_max = 0;
#pragma unroll
				for (i32 j = 0; j < 8; ++j)
				{
					local_max = max(local_max, key[j]);
				}
				const u32 max_key = __reduce_max_sync(0xffffffffu, local_max);
				// ties: the lowest lane, then its lowest j, i.e. the lowest expert
				const i32 best_lane = __ffs(__ballot_sync(0xffffffffu, local_max == max_key)) - 1;
				f32 best_score = 0.f;
				i32 best_j = 0;
				if (lane == best_lane)
				{
#pragma unroll
					for (i32 j = 7; j >= 0; --j)
					{
						if (key[j] == max_key)
						{
							best_j = j;
							best_score = score[j];
						}
					}
					// no runtime index into key: it would go to the stack
#pragma unroll
					for (i32 j = 0; j < 8; ++j)
					{
						if (j == best_j)
						{
							key[j] = 0;
						}
					}
				}
				selected_score[k] = __shfl_sync(0xffffffffu, best_score, best_lane);
				selected[k] = 8 * best_lane + __shfl_sync(0xffffffffu, best_j, best_lane);
			}
			f32 sum = 0.f;
#pragma unroll
			for (i32 k = 0; k < 8; ++k)
			{
				sum += selected_score[k];
			}
			my_expert = selected[0];
			f32 my_score = selected_score[0];
#pragma unroll
			for (i32 k = 1; k < 8; ++k)
			{
				if (lane == k)
				{
					my_expert = selected[k];
					my_score = selected_score[k];
				}
			}
			my_weight = my_score / (sum + 1e-15f);
			my_local = (my_expert - *local_start + 256) % 256;
			is_local = lane < 8 && my_local < 32;
			if (is_local)
			{
				my_position = atomicAdd(&block_count[my_local], 1);
			}
		}
		__syncthreads();
		if (threadIdx.x < 32)
		{
			const i32 count = block_count[threadIdx.x];
			block_base[threadIdx.x] = count ? atomicAdd(counts + threadIdx.x, count) : 0;
		}
		__syncthreads();
		if (token < tokens && lane < 8)
		{
			ids[token * 8 + lane] = my_expert;
			weights[token * 8 + lane] = my_weight;
			local_id[token * 8 + lane] = is_local ? my_local : -1;
			position[token * 8 + lane] = is_local ? block_base[my_local] + my_position : 0;
		}
	}
}

// prefill_experts_binding.cu
// CUDA side of the submission's MoE extension: Python entry points for the residual boundaries and the routed experts
// (route, gather + plan, the fused expert kernel with the fast or the exact E4M3 block-scale decode). Device pointers and
// the stream are ints; prefill_experts_binding.cpp declares the functions for the binding.

template<class T>
static T* DevicePointer(int64_t address)
{
	return reinterpret_cast<T*>(address);
}

// grid ceil(T / ROUTE_WARPS) x ROUTE_WARPS warps, one warp per token
void expert_route(int64_t logits, int64_t bias, int64_t local_start, int64_t ids, int64_t weights, int64_t local_id, int64_t position,
	int64_t counts, int64_t tokens, int64_t stream)
{
	using namespace prefill::experts;
	const i32 token_count = static_cast<i32>(tokens);
	OKC_CUDA_CHECK(okc::Launch(ExpertRouteKernel,
		okc::LaunchSpec{ dim3((token_count + ROUTE_WARPS - 1) / ROUTE_WARPS), dim3(ROUTE_WARPS * 32), 0,
			reinterpret_cast<cudaStream_t>(stream), true },
		DevicePointer<const f32>(logits), DevicePointer<const f32>(bias), DevicePointer<const i32>(local_start),
		DevicePointer<i32>(ids), DevicePointer<f32>(weights), DevicePointer<i32>(local_id), DevicePointer<i32>(position),
		DevicePointer<i32>(counts), token_count, RouteTrace{}));
}

// grid T + 32 * PAD_FILL_PARTS (token blocks, then the pad-fill blocks), 256 threads
void expert_gather_plan(int64_t pooled, int64_t norm_weights, int64_t local_id, int64_t position, int64_t counts, int64_t token_tiles,
	int64_t route_row, int64_t tiles, int64_t tile_count, int64_t tokens, int64_t stream)
{
	using namespace prefill::experts;
	const i32 token_count = static_cast<i32>(tokens);
	OKC_CUDA_CHECK(okc::Launch(ExpertGatherKernel,
		okc::LaunchSpec{ dim3(token_count + 32 * PAD_FILL_PARTS), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream), true },
		DevicePointer<const __nv_bfloat16>(pooled), DevicePointer<const __nv_bfloat16>(norm_weights), DevicePointer<const i32>(local_id),
		DevicePointer<const i32>(position), DevicePointer<const i32>(counts), DevicePointer<u8>(token_tiles), DevicePointer<i32>(route_row),
		token_count, DevicePointer<int4>(tiles), DevicePointer<i32>(tile_count), GatherTrace{}));
}

// One residual boundary (prefill_boundary.cuh): second = the boundary after the MoE (with the post-norm weight); recompute = the
// T >= 8192 scheme (MODE 1 / 2), launched without PDL, else MODE 0 with PDL. counters / counter_count: the MoE counters the first
// boundary clears (0 / 0 for the second). Operands a mode does not use are 0.
void boundary(int64_t branch, int64_t stream_in, int64_t post_norm, int64_t alpha, int64_t beta, int64_t pre_norm,
	int64_t stream_out, int64_t normed_out, int64_t tokens, bool second, bool recompute, int64_t counters, int64_t counter_count,
	int64_t branch1, int64_t rms1, int64_t alpha1, int64_t beta1, int64_t stream)
{
	using namespace prefill;
	void (*kernel)(const __nv_bfloat16*, const f32*, const __nv_bfloat16*, const f32*, const f32*, const __nv_bfloat16*, f32*,
		__nv_bfloat16*, i32*, i32, const __nv_bfloat16*, f32*, const f32*, const f32*, BoundaryTrace) = second
		? (recompute ? BoundaryKernel<true, 2> : BoundaryKernel<true, 0>)
		: (recompute ? BoundaryKernel<false, 1> : BoundaryKernel<false, 0>);
	OKC_CUDA_CHECK(okc::Launch(kernel,
		okc::LaunchSpec{
			dim3(static_cast<i32>(tokens)), dim3(BOUNDARY_THREADS), 0, reinterpret_cast<cudaStream_t>(stream), !recompute },
		DevicePointer<const __nv_bfloat16>(branch), DevicePointer<const f32>(stream_in),
		DevicePointer<const __nv_bfloat16>(post_norm), DevicePointer<const f32>(alpha), DevicePointer<const f32>(beta),
		DevicePointer<const __nv_bfloat16>(pre_norm), DevicePointer<f32>(stream_out), DevicePointer<__nv_bfloat16>(normed_out),
		DevicePointer<i32>(counters), static_cast<i32>(counter_count), DevicePointer<const __nv_bfloat16>(branch1),
		DevicePointer<f32>(rms1), DevicePointer<const f32>(alpha1), DevicePointer<const f32>(beta1), BoundaryTrace{}));
}

// The fused expert kernel on `ctas` persistent CTAs. counter / gemm1_done were zeroed by the first boundary; fast: the fast
// block-scale decode (prepare() checked the scales).
void expert_run(int64_t gemm1_weights, int64_t gemm2_weights, int64_t token_tiles, int64_t inter, int64_t expert_out, int64_t tiles, int64_t tile_count, int64_t gemm1_scale,
	int64_t gemm2_scale, int64_t ctas, int64_t counter, int64_t gemm1_done, bool fast, int64_t stream)
{
	using namespace prefill::experts;
	ExpertArgs args{};
	args.gemm1 = GemmArgs{ DevicePointer<const u8>(gemm1_weights), DevicePointer<const u8>(token_tiles), DevicePointer<const f32>(gemm1_scale),
		DevicePointer<u8>(inter), GEMM1_N_TILES, 16u, 64u };
	args.gemm2 = GemmArgs{ DevicePointer<const u8>(gemm2_weights), DevicePointer<const u8>(inter), DevicePointer<const f32>(gemm2_scale),
		DevicePointer<u8>(expert_out), GEMM2_N_TILES, 16u, 64u };
	args.tiles = DevicePointer<const int4>(tiles);
	args.tile_count = DevicePointer<const i32>(tile_count);
	args.counter = DevicePointer<i32>(counter);
	args.gemm1_done = DevicePointer<i32>(gemm1_done);
	const okc::LaunchSpec spec{ dim3(static_cast<i32>(ctas)), dim3(THREADS), SMEM_BYTES, reinterpret_cast<cudaStream_t>(stream),
		true };
	if (fast)
	{
		OKC_CUDA_CHECK(okc::Launch<ExpertKernel<true>>(spec, args));
	}
	else
	{
		OKC_CUDA_CHECK(okc::Launch<ExpertKernel<false>>(spec, args));
	}
}

'''
)
_EXPERTS_BINDING = r'''// prefill_experts_binding.cpp
// Python bindings of the MoE extension: the entry points of prefill_experts_binding.cu. Device pointers and the stream are ints.

#include <pybind11/pybind11.h>

#include <cstdint>

void expert_route(int64_t logits, int64_t bias, int64_t local_start, int64_t ids, int64_t weights, int64_t local_id, int64_t position,
	int64_t counts, int64_t tokens, int64_t stream);
void expert_gather_plan(int64_t pooled, int64_t norm_weights, int64_t local_id, int64_t position, int64_t counts, int64_t token_tiles,
	int64_t route_row, int64_t tiles, int64_t tile_count, int64_t tokens, int64_t stream);
void boundary(int64_t branch, int64_t stream_in, int64_t post_norm, int64_t alpha, int64_t beta, int64_t pre_norm,
	int64_t stream_out, int64_t normed_out, int64_t tokens, bool second, bool recompute, int64_t counters, int64_t counter_count,
	int64_t branch1, int64_t rms1, int64_t alpha1, int64_t beta1, int64_t stream);
void expert_run(int64_t gemm1_weights, int64_t gemm2_weights, int64_t token_tiles, int64_t inter, int64_t expert_out, int64_t tiles, int64_t tile_count, int64_t gemm1_scale,
	int64_t gemm2_scale, int64_t ctas, int64_t counter, int64_t gemm1_done, bool fast, int64_t stream);

'''
_ATTENTION_SOURCE = (
    r'''#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
'''
    + _CORE_TYPES_H
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_WARP_CUH
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + _CORE_TRACE_HANDLE_CUH
    + _PREFILL_DEVICE_CUH
    + r'''// prefill_attention.cuh
// FP8 prefill attention (head dim 64, 16 query heads over 2 KV heads, 8 query heads
// per KV head) with the output RMSNorm * sigmoid(gate) fused. All kernels chain by
// programmatic dependent launch (PDL): a kernel may start before its predecessor
// finishes, and orders itself where it reads the predecessor's results.
//
// QkPrepKernel (per token, before staging): per-head RMSNorm of q (16 heads) and k
// (2 heads), RoPE on sliding layers, e4m3 q rows and e4m3 k/v rows written straight
// into the paged cache.
//
// Staging (KvStageTileKernel / KvStageHalfTileKernel): each request's attended
// keys and values are gathered from the paged FP8 cache into blocks per (request,
// KV head, tile of 128 keys). K tiles: 64B-swizzled K-major (wgmma B operand of
// QK^T). V tiles: transposed (72 rows x 128 keys, 128B swizzle) with the keys
// permuted inside each 32-key chunk so the QK^T accumulator registers are directly
// the e4m3 A operand of P.V, plus a row of ones (row 64): the tensor core also sums
// P, i.e. the softmax denominator is exactly the sum of the e4m3-rounded P that
// multiplies V.
//
// Softmax, "code-space P" (every forward kernel): S = Q K^T with f16 accumulators;
// the row max by max.f16x2 trees; P as e4m3 codes from one fma.rn.f16x2 per two
// scores: v = 8c s + (1144 - 8q) lands in [1024, 1152) where the f16 ulp is 1, so
// v's low byte is the code round(8 (z + 7)) of P = 2^z, z = c s - (q - 8),
// q = floor(8 m c) / 8 (m: running row max, c = sm_scale * qk_scale_factor * log2 e * k scale).
// Clamped below by max.f16x2(v, 1024) (code 0); one PRMT packs 4 codes. The online
// rescale and the split partials use the same quantized q (exact softmax algebra
// over the e4m3 P). Rows whose offset constant leaves the exact f16 integer range
// (q outside (-113, 143], or no visible key yet) take an exact two-step path.
//
// Forward kernels: 512 threads, a producer warpgroup (setmaxnreg 24, thread 0 streams
// K/V tiles) + 3 consumer warpgroups (setmaxnreg 160) of 8 query tokens x the 8 query
// heads of one KV head, i.e. 64 rows each. A CTA covers 24 tokens, a query block; an
// item is (query block, request, KV head).
//   AttentionSlidingKernel  sliding layers, persistent: CTA x loops over items
//                     x, x + G, ...; the K/V ring runs on across items, each warpgroup
//                     restages its Q rows one item ahead (cp.async) and the gate slice
//                     at item start; SPLITS 2: each item's keys halved over a 2-CTA
//                     cluster, merged through distributed shared memory
//   AttentionCausalKernel  full layers, grid (query blocks, 2 KV heads x splits, batch),
//                     heaviest (latest) query block first, (batch, q_len, splits) at
//                     run time: QK(t + 1) and P.V(t - 1) run on the tensor cores during
//                     softmax(t) (two S register sets), the tile loop unrolled by the
//                     ring depth (stage, S set and descriptors are compile-time), Q
//                     fragments in registers (RS wgmma), a dummy last K/V load so every
//                     step issues QK(t + 1), masking only on the diagonal tiles, lazy
//                     re-referencing of the row offset (only when a row max passes
//                     q + 0.5); splits > 1 write partials merged by AttentionMergeKernel
// Ring: 4 stages of (K tile 8 KB | V tile 9 KB); full barriers (1 + tx bytes), empty
// barriers (count 12: lane 0 of every consumer warp after a __syncwarp). The producer
// waits for the staged tiles (PDL) only in its own thread, so barrier setup and the Q
// loads overlap the staging kernel.
//
// Invariants: a ring stage is released only after the P.V reading it retired; O is
// rescaled and P overwritten only after that wait (they are wgmma operands until
// then); P's codes, O's rescale and the merges all use one quantized q per row (the
// split partials carry it as q / c, so AttentionMergeKernel's q holds to FP32 rounding);
// the cluster barrier orders every remote arrive after the peer's init.

namespace prefill
{
	// one token's qkv row: q (16 x 64), k (2 x 64), v (2 x 64), gate (16 x 64)
	constexpr i32 QKV_WIDTH = 2304;
	constexpr i32 QKV_K_OFFSET = 1024;
	constexpr i32 QKV_V_OFFSET = 1152;
	constexpr i32 QKV_GATE_OFFSET = 1280;

	// q/k prep
	constexpr i32 QK_PREP_TRACE_LANES = 1;
	using QkPrepTrace = okc::TraceHandle<QK_PREP_TRACE_LANES>;

	__device__ __forceinline__ uint2 PackE4m3x8(const f32 (&values)[8])
	{
		return make_uint2(u32{ ptx::PackE4m3x2(values[0], values[1]) } | (u32{ ptx::PackE4m3x2(values[2], values[3]) } << 16),
			u32{ ptx::PackE4m3x2(values[4], values[5]) } | (u32{ ptx::PackE4m3x2(values[6], values[7]) } << 16));
	}

	__device__ __forceinline__ void LoadBf16x8(const __nv_bfloat16* src, f32 (&values)[8])
	{
		const uint4 words = *reinterpret_cast<const uint4*>(src);
		const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&words);
#pragma unroll
		for (i32 i = 0; i < 4; ++i)
		{
			const float2 pair = __bfloat1622float2(pairs[i]);
			values[2 * i] = pair.x;
			values[2 * i + 1] = pair.y;
		}
	}

	// RMSNorm (eps 1e-5) of one 64-dim head held by 8 consecutive lanes (8 dims each), then RoPE on the interleaved
	// (even, odd) pairs
	template<bool ROPE>
	__device__ __forceinline__ void HeadNormRope8(f32 (&values)[8], const f32* cos_table, const f32* sin_table, i32 first_dim)
	{
		f32 sum_squares = 0.f;
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			sum_squares += values[i] * values[i];
		}
		sum_squares = ptx::OctSum(sum_squares);
		const f32 rms = rsqrtf(sum_squares / 64.f + 1e-5f);
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			values[i] *= rms;
		}
		if constexpr (ROPE)
		{
#pragma unroll
			for (i32 j = 0; j < 4; ++j)
			{
				const f32 cosine = cos_table[first_dim / 2 + j];
				const f32 sine = sin_table[first_dim / 2 + j];
				const f32 even = values[2 * j];
				const f32 odd = values[2 * j + 1];
				values[2 * j] = even * cosine - odd * sine;
				values[2 * j + 1] = even * sine + odd * cosine;
			}
		}
	}

	// grid T, 128 threads. Thread layout: q head tid / 8, dims 8 (tid % 8) .. + 7; threads 0..15 also do the k heads,
	// threads 16..31 the v row (no norm). The RoPE angle pos * inv_freq is rounded to fp32, then cos/sin are evaluated
	// in double and rounded (the fp32 angle SGLang's cos/sin table uses). SCALED divides k / v by their scales.
	// Positions and cache rows are inputs, not the predecessor's results: loaded before the PDL wait.
	template<bool ROPE, bool SCALED>
	__global__ __launch_bounds__(128) void QkPrepKernel(const __nv_bfloat16* __restrict__ qkv, const i64* __restrict__ positions,
		const i64* __restrict__ cache_rows, const f32* __restrict__ inv_freq, u8* __restrict__ q_rows, u8* __restrict__ k_cache,
		u8* __restrict__ v_cache, const f32* __restrict__ k_scale, const f32* __restrict__ v_scale, QkPrepTrace trace)
	{
		__shared__ f32 cos_table[32];
		__shared__ f32 sin_table[32];
		const i32 token = blockIdx.x;
		const i32 thread = threadIdx.x;
		f32 position = 0.f;
		if (ROPE && thread < 32)
		{
			position = static_cast<f32>(positions[token]);
		}
		const i64 cache_row = thread < 32 ? cache_rows[token] : 0;
		PdlEnter();
		if constexpr (ROPE)
		{
			if (thread < 32)
			{
				const f32 angle = __fmul_rn(position, inv_freq[thread]);
				f64 sine;
				f64 cosine;
				sincos(static_cast<f64>(angle), &sine, &cosine);
				cos_table[thread] = static_cast<f32>(cosine);
				sin_table[thread] = static_cast<f32>(sine);
			}
			__syncthreads();
		}
		const __nv_bfloat16* row = qkv + static_cast<u64>(token) * QKV_WIDTH;
		const i32 first_dim = (thread & 7) * 8;
		{
			f32 values[8];
			LoadBf16x8(row + (thread >> 3) * 64 + first_dim, values);
			HeadNormRope8<ROPE>(values, cos_table, sin_table, first_dim);
			*reinterpret_cast<uint2*>(q_rows + static_cast<u64>(token) * 1024 + (thread >> 3) * 64 + first_dim) = PackE4m3x8(values);
		}
		if (thread < 16)
		{
			// k heads 0, 1 (the 8-lane groups of the reduction stay within one head)
			f32 values[8];
			LoadBf16x8(row + QKV_K_OFFSET + (thread >> 3) * 64 + first_dim, values);
			HeadNormRope8<ROPE>(values, cos_table, sin_table, first_dim);
			if constexpr (SCALED)
			{
				const f32 k_scale_value = *k_scale;
#pragma unroll
				for (i32 i = 0; i < 8; ++i)
				{
					values[i] = __fdiv_rn(values[i], k_scale_value);
				}
			}
			*reinterpret_cast<uint2*>(k_cache + cache_row * 128 + (thread >> 3) * 64 + first_dim) = PackE4m3x8(values);
		}
		else if (thread < 32)
		{
			f32 values[8];
			const i32 v_offset = (thread - 16) * 8;
			LoadBf16x8(row + QKV_V_OFFSET + v_offset, values);
			if constexpr (SCALED)
			{
				const f32 v_scale_value = *v_scale;
#pragma unroll
				for (i32 i = 0; i < 8; ++i)
				{
					values[i] = __fdiv_rn(values[i], v_scale_value);
				}
			}
			*reinterpret_cast<uint2*>(v_cache + cache_row * 128 + v_offset) = PackE4m3x8(values);
		}
	}
}

namespace prefill::attention
{
	constexpr i32 TILE_KEYS = 128;
	constexpr i32 TILE_K_BYTES = TILE_KEYS * 64;              // 8 KB
	constexpr i32 V_ROWS = 72;                               // 64 head dims + the ones row + 7 zero rows
	constexpr i32 TILE_V_BYTES = V_ROWS * TILE_KEYS;          // 9 KB
	constexpr i32 STAGE_BYTES = TILE_K_BYTES + TILE_V_BYTES; // 17 KB (1024-aligned)
	constexpr i32 STAGES = 4;
	constexpr i32 THREADS = 512;
	constexpr i32 CONSUMER_WARPGROUPS = 3;
	constexpr i32 QUERY_BLOCK_TOKENS = 8 * CONSUMER_WARPGROUPS; // tokens per CTA
	constexpr i32 SMEM_FULL = 1024 + 1024 + STAGES * STAGE_BYTES;
	constexpr i32 SMEM_SLIDING = 1024 + 1024 + STAGES * STAGE_BYTES + 2 * 3 * 4096 + 3 * 8192;
	constexpr i32 MERGE_ROWS = 2; // (token, head) rows per warp in the split merge

	// trace parameter sizes
	constexpr i32 STAGE_TRACE_LANES = 1;
	constexpr i32 FORWARD_TRACE_LANES = 4; // producer, consumer warpgroups 0..2 (warp 0 of each; a warpgroup's warps
									   // move in lockstep through its wgmma groups)
	constexpr i32 MERGE_TRACE_LANES = 1;
	using StageTrace = okc::TraceHandle<STAGE_TRACE_LANES>;
	using ForwardTrace = okc::TraceHandle<FORWARD_TRACE_LANES>;
	using MergeTrace = okc::TraceHandle<MERGE_TRACE_LANES>;

	// K/V staging

	// Cache row of key position `position` through the page table.
	__device__ __forceinline__ i64 CacheRow(const i32* page_table, i32 max_pages, i32 page_size, i32 request, i32 position)
	{
		return static_cast<i64>(page_table[static_cast<i64>(request) * max_pages + position / page_size]) * page_size + position % page_size;
	}

	// PDL in the staging kernels: wait for qk_prep (it wrote the new keys), then release the forward kernel, so that
	// kernel's blocks can only start after Q is complete.
	__device__ __forceinline__ void StagePdlEnter()
	{
		ptx::PdlWait();
		ptx::PdlLaunchDependents();
	}

	// V^T of 4 dims x 16 keys by 4x4 byte transposes in registers: for each of the chunk's 4 words q, the 4 keys'
	// 4-dim words (keys 2q, 2q + 1, 2q + 8, 2q + 9 of the chunk's 16: the P register layout) are transposed with 8 PRMTs
	// into 4 dims' words of 4 keys
	template<i32 PITCH>
	__device__ __forceinline__ void TransposeV4x16(const u8* rows, i32 key_base, i32 first_dim, u32 (&words)[4][4])
	{
#pragma unroll
		for (i32 word = 0; word < 4; ++word)
		{
			const u32* key_row = reinterpret_cast<const u32*>(rows + (key_base + 2 * word) * PITCH + first_dim);
			const u32 a0 = key_row[0];
			const u32 a1 = key_row[PITCH / 4];
			const u32 a2 = key_row[8 * PITCH / 4];
			const u32 a3 = key_row[9 * PITCH / 4];
			const u32 t0 = __byte_perm(a0, a1, 0x5140);
			const u32 t1 = __byte_perm(a2, a3, 0x5140);
			const u32 t2 = __byte_perm(a0, a1, 0x7362);
			const u32 t3 = __byte_perm(a2, a3, 0x7362);
			words[0][word] = __byte_perm(t0, t1, 0x5410);
			words[1][word] = __byte_perm(t0, t1, 0x7632);
			words[2][word] = __byte_perm(t2, t3, 0x5410);
			words[3][word] = __byte_perm(t2, t3, 0x7632);
		}
	}

	// grid (key_tiles * 2, 2, B), 256 threads: one head and half a tile per block (short windows: more blocks in
	// flight). V rows go through shared memory at a 68-byte pitch (17 words: the transposing 4-byte reads of 4 keys hit
	// different banks).
	__global__ __launch_bounds__(256) void KvStageHalfTileKernel(const u8* __restrict__ k_cache, const u8* __restrict__ v_cache,
		const i32* __restrict__ page_table, i32 max_pages, i32 page_size, const i32* __restrict__ seq_lens, i32 q_len, i32 window,
		i32 key_tiles, u8* __restrict__ k_tiles, u8* __restrict__ v_tiles, StageTrace trace)
	{
		StagePdlEnter();
		constexpr i32 HALVES = 2;
		const i32 tile = blockIdx.x / HALVES;
		const i32 half = blockIdx.x % HALVES;
		const i32 kv_head = blockIdx.y;
		const i32 request = blockIdx.z;
		constexpr i32 KEYS = TILE_KEYS / HALVES; // keys staged by this block
		const i32 seq_len = seq_lens[request];
		const i32 first_key = window ? max(0, seq_len - window + 1) : 0;
		const i32 key_count = seq_len + q_len - first_key;
		if (tile * TILE_KEYS >= key_count)
		{
			return;
		}
		constexpr i32 PITCH = 68;
		__shared__ __align__(16) u8 v_rows[TILE_KEYS * PITCH];
		const u64 tile_index = static_cast<u64>(request * 2 + kv_head) * key_tiles + tile;
		u8* k_out = k_tiles + tile_index * TILE_K_BYTES;
		u8* v_out = v_tiles + tile_index * TILE_V_BYTES;
		for (i32 i = threadIdx.x; i < KEYS * 4; i += 256)
		{
			const i32 key_row = half * KEYS + (i >> 2);
			const i32 chunk = i & 3;
			const i32 key = tile * TILE_KEYS + key_row;
			uint4 k_chunk = make_uint4(0, 0, 0, 0);
			uint4 v_chunk = make_uint4(0, 0, 0, 0);
			if (key < key_count)
			{
				const i64 cache_row = CacheRow(page_table, max_pages, page_size, request, first_key + key);
				k_chunk = *reinterpret_cast<const uint4*>(k_cache + cache_row * 128 + kv_head * 64 + chunk * 16);
				v_chunk = *reinterpret_cast<const uint4*>(v_cache + cache_row * 128 + kv_head * 64 + chunk * 16);
			}
			*reinterpret_cast<uint4*>(k_out + key_row * 64 + ((chunk ^ ((key_row >> 1) & 3)) << 4)) = k_chunk;
			u32* v_words = reinterpret_cast<u32*>(v_rows + key_row * PITCH + chunk * 16);
			v_words[0] = v_chunk.x;
			v_words[1] = v_chunk.y;
			v_words[2] = v_chunk.z;
			v_words[3] = v_chunk.w;
		}
		__syncthreads();
		// this block's chunks of the 16 dim groups, then the ones and zero rows
		for (i32 i = threadIdx.x; i < 16 * (8 / HALVES); i += 256)
		{
			const i32 dim_group = i / (8 / HALVES);
			const i32 chunk = half * (8 / HALVES) + i % (8 / HALVES);
			const i32 first_dim = 4 * dim_group;
			const i32 key_base = (chunk >> 1) * 32 + (chunk & 1) * 16;
			u32 words[4][4];
			TransposeV4x16<PITCH>(v_rows, key_base, first_dim, words);
#pragma unroll
			for (i32 dim_offset = 0; dim_offset < 4; ++dim_offset)
			{
				const i32 dim = first_dim + dim_offset;
				*reinterpret_cast<uint4*>(v_out + dim * 128 + ((chunk ^ (dim & 7)) << 4)) =
					make_uint4(words[dim_offset][0], words[dim_offset][1], words[dim_offset][2], words[dim_offset][3]);
			}
		}
		for (i32 i = threadIdx.x; i < 8 * (8 / HALVES); i += 256)
		{
			const i32 dim = 64 + i / (8 / HALVES);
			const i32 chunk = half * (8 / HALVES) + i % (8 / HALVES);
			const u32 fill_word = dim == 64 ? 0x38383838u : 0u; // e4m3 1.0
			*reinterpret_cast<uint4*>(v_out + dim * 128 + ((chunk ^ (dim & 7)) << 4)) = make_uint4(fill_word, fill_word, fill_word, fill_word);
		}
	}

	// grid (key_tiles, 1, B), 256 threads: both heads of a 128-key tile per block (full 128-byte cache rows, one
	// page-table read per key)
	__global__ __launch_bounds__(256) void KvStageTileKernel(const u8* __restrict__ k_cache, const u8* __restrict__ v_cache,
		const i32* __restrict__ page_table, i32 max_pages, i32 page_size, const i32* __restrict__ seq_lens, i32 q_len, i32 window,
		i32 key_tiles, u8* __restrict__ k_tiles, u8* __restrict__ v_tiles, StageTrace trace)
	{
		StagePdlEnter();
		const i32 tile = blockIdx.x;
		const i32 request = blockIdx.z;
		const i32 seq_len = seq_lens[request];
		const i32 first_key = window ? max(0, seq_len - window + 1) : 0;
		const i32 key_count = seq_len + q_len - first_key;
		if (tile * TILE_KEYS >= key_count)
		{
			return;
		}
		constexpr i32 PITCH = 68;
		__shared__ __align__(16) u8 v_rows[2][TILE_KEYS * PITCH];
		// 128 keys x 8 chunks of 16 bytes (chunks 0-3: head 0, 4-7: head 1)
		for (i32 i = threadIdx.x; i < TILE_KEYS * 8; i += 256)
		{
			const i32 key_row = i >> 3;
			const i32 row_chunk = i & 7;
			const i32 kv_head = row_chunk >> 2;
			const i32 head_chunk = row_chunk & 3;
			const i32 key = tile * TILE_KEYS + key_row;
			uint4 k_chunk = make_uint4(0, 0, 0, 0);
			uint4 v_chunk = make_uint4(0, 0, 0, 0);
			if (key < key_count)
			{
				const i64 cache_row = CacheRow(page_table, max_pages, page_size, request, first_key + key);
				k_chunk = *reinterpret_cast<const uint4*>(k_cache + cache_row * 128 + row_chunk * 16);
				v_chunk = *reinterpret_cast<const uint4*>(v_cache + cache_row * 128 + row_chunk * 16);
			}
			u8* k_out = k_tiles + (static_cast<u64>(request * 2 + kv_head) * key_tiles + tile) * TILE_K_BYTES;
			*reinterpret_cast<uint4*>(k_out + key_row * 64 + ((head_chunk ^ ((key_row >> 1) & 3)) << 4)) = k_chunk;
			u32* v_words = reinterpret_cast<u32*>(v_rows[kv_head] + key_row * PITCH + head_chunk * 16); // 4-byte aligned (68 = 17 words)
			v_words[0] = v_chunk.x;
			v_words[1] = v_chunk.y;
			v_words[2] = v_chunk.z;
			v_words[3] = v_chunk.w;
		}
		__syncthreads();
		{
			// thread (kv_head, dims 4 dim_group .. + 3, chunk)
			const i32 kv_head = threadIdx.x >> 7;
			const i32 dim_group = (threadIdx.x >> 3) & 15;
			const i32 chunk = threadIdx.x & 7;
			const i32 first_dim = 4 * dim_group;
			const i32 key_base = (chunk >> 1) * 32 + (chunk & 1) * 16;
			u32 words[4][4]; // [dim_offset][word]
			TransposeV4x16<PITCH>(v_rows[kv_head], key_base, first_dim, words);
			u8* v_out = v_tiles + (static_cast<u64>(request * 2 + kv_head) * key_tiles + tile) * TILE_V_BYTES;
#pragma unroll
			for (i32 dim_offset = 0; dim_offset < 4; ++dim_offset)
			{
				const i32 dim = first_dim + dim_offset;
				*reinterpret_cast<uint4*>(v_out + dim * 128 + ((chunk ^ (dim & 7)) << 4)) =
					make_uint4(words[dim_offset][0], words[dim_offset][1], words[dim_offset][2], words[dim_offset][3]);
			}
			// the ones row (dim 64) and 7 zero rows: 2 heads x 8 rows x 8 chunks = 128 stores
			if (threadIdx.x < 128)
			{
				const i32 fill_head = threadIdx.x >> 6;
				const i32 fill_dim = 64 + ((threadIdx.x >> 3) & 7);
				const i32 fill_chunk = threadIdx.x & 7;
				const u32 fill_word = fill_dim == 64 ? 0x38383838u : 0u; // e4m3 1.0
				u8* fill_out = v_tiles + (static_cast<u64>(request * 2 + fill_head) * key_tiles + tile) * TILE_V_BYTES;
				*reinterpret_cast<uint4*>(fill_out + fill_dim * 128 + ((fill_chunk ^ (fill_dim & 7)) << 4)) = make_uint4(fill_word, fill_word, fill_word, fill_word);
			}
		}
	}

	// forward kernels: shared pieces
	struct AttentionArgs
	{
		const u8* q_rows; // [T, 16, 64] e4m3
		const u8* k_tiles;
		const u8* v_tiles;
		const i32* seq_lens;
		const __nv_bfloat16* qkv; // [T, QKV_WIDTH]: gate at QKV_GATE_OFFSET + head * 64
		__nv_bfloat16* out;       // [T, 1024]
		i32 q_len;
		i32 window;
		i32 key_tiles;
		i32 query_blocks;
		f32 log2_scale; // c: sm_scale * qk_scale_factor * k scale * log2(e)
		f32 v_scale;
		i32 splits;    // key-range splits (grid.y = 2 * splits); > 1 writes partials
		f32* partials; // [splits, T, 16, 66] fp32: O (64, unnormalized), m_eff, l
		i32 zero;      // always 0: the first QK k-step's scale-d, opaque to the compiler
		i32 batch;
		ForwardTrace trace;
	};

	// the quantized offset floor(8 m c) / 8 of a row maximum
	__device__ __forceinline__ f32 QuantizedOffset(f32 row_max, f32 log2_scale)
	{
		return floorf(row_max * log2_scale * 8.f) * 0.125f;
	}

	// Row maxima of one S tile (32 f16x2 registers: register r is row (r & 1) ? B : A, keys 8 (r >> 1) + 2 quad_lane + {0, 1})
	// by a max.f16x2 tree; returns the thread's partial maxima of rows A and B
	__device__ __forceinline__ void TileRowMax(const u32 (&scores)[32], f32& max_a, f32& max_b)
	{
		u32 tree_a[8];
		u32 tree_b[8];
#pragma unroll
		for (i32 j = 0; j < 8; ++j)
		{
			tree_a[j] = ptx::MaxF16x2(scores[4 * j], scores[4 * j + 2]);
			tree_b[j] = ptx::MaxF16x2(scores[4 * j + 1], scores[4 * j + 3]);
		}
#pragma unroll
		for (i32 j = 0; j < 4; ++j)
		{
			tree_a[j] = ptx::MaxF16x2(tree_a[j], tree_a[j + 4]);
			tree_b[j] = ptx::MaxF16x2(tree_b[j], tree_b[j + 4]);
		}
		tree_a[0] = ptx::MaxF16x2(ptx::MaxF16x2(tree_a[0], tree_a[2]), ptx::MaxF16x2(tree_a[1], tree_a[3]));
		tree_b[0] = ptx::MaxF16x2(ptx::MaxF16x2(tree_b[0], tree_b[2]), ptx::MaxF16x2(tree_b[1], tree_b[3]));
		max_a = fmaxf(ptx::F16Low(tree_a[0]), ptx::F16High(tree_a[0]));
		max_b = fmaxf(ptx::F16Low(tree_b[0]), ptx::F16High(tree_b[0]));
	}

	// Online-softmax row state of one thread's two rows (A: row g, B: row g + 8 of its warp's 16).
	struct RowState
	{
		f32 o_acc[36]; // columns 0..63: O; column 64: the softmax denominator (ones row of V)
		f32 max_a; // running row maxima (logits)
		f32 max_b;
		f32 offset_a; // quantized offsets floor(8 m c) / 8 of the running maxima
		f32 offset_b;
		u32 code_a; // f16x2 code constants 1144 - 8q (valid when fast)
		u32 code_b;
		i32 fast; // both constants exact f16 integers for every row of the warp
	};

	__device__ __forceinline__ void InitRowState(RowState& state)
	{
#pragma unroll
		for (i32 i = 0; i < 36; ++i)
		{
			state.o_acc[i] = 0.f;
		}
		state.max_a = -1e30f;
		state.max_b = -1e30f;
		state.offset_a = state.offset_b = -1e30f;
		state.code_a = state.code_b = 0u;
		state.fast = 0;
	}

	// P(t) codes from the (masked) f16 scores: v = max(fma(s, 8c, K), 1024), low bytes packed 4 per register
	__device__ __forceinline__ void ScoresToCodes(f32 log2_scale, const RowState& state, const u32 (&scores)[32], u32 (&p_codes)[4][4])
	{
		const u32 code_scale = ptx::F16x2Broadcast(8.f * log2_scale);
		const u32 floor_code = 0x64006400u; // 1024
		if (state.fast)
		{
			const u32 code_a = state.code_a;
			const u32 code_b = state.code_b;
#pragma unroll
			for (i32 chunk = 0; chunk < 4; ++chunk)
			{
				u32 codes[8];
#pragma unroll
				for (i32 reg = 0; reg < 8; ++reg)
				{
					codes[reg] = ptx::MaxF16x2(ptx::FmaF16x2(scores[8 * chunk + reg], code_scale, (reg & 1) ? code_b : code_a), floor_code);
				}
				p_codes[chunk][0] = __byte_perm(codes[0], codes[2], 0x6420);
				p_codes[chunk][1] = __byte_perm(codes[1], codes[3], 0x6420);
				p_codes[chunk][2] = __byte_perm(codes[4], codes[6], 0x6420);
				p_codes[chunk][3] = __byte_perm(codes[5], codes[7], 0x6420);
			}
		}
		else
		{
			// offset constant outside the exact f16 integer range: subtract 8q in two exact parts (a multiple of 64,
			// then the rest folded into 1144). A row with no visible key yet (m = -1e30) has only -inf scores: q = 0.
			const f32 offset_a = state.max_a < -1e29f ? 0.f : state.offset_a;
			const f32 offset_b = state.max_b < -1e29f ? 0.f : state.offset_b;
			const f32 coarse_a = floorf(offset_a * 0.125f) * 64.f;
			const f32 coarse_b = floorf(offset_b * 0.125f) * 64.f;
			const u32 f16_one = 0x3C003C00u;
			const u32 neg_coarse_a = ptx::F16x2Broadcast(-coarse_a);
			const u32 neg_coarse_b = ptx::F16x2Broadcast(-coarse_b);
			const u32 code_a = ptx::F16x2Broadcast(1144.f - (8.f * offset_a - coarse_a));
			const u32 code_b = ptx::F16x2Broadcast(1144.f - (8.f * offset_b - coarse_b));
#pragma unroll
			for (i32 chunk = 0; chunk < 4; ++chunk)
			{
				u32 codes[8];
#pragma unroll
				for (i32 reg = 0; reg < 8; ++reg)
				{
					codes[reg] = ptx::MaxF16x2(
						ptx::FmaF16x2(ptx::FmaF16x2(scores[8 * chunk + reg], code_scale, (reg & 1) ? neg_coarse_b : neg_coarse_a), f16_one, (reg & 1) ? code_b : code_a),
						floor_code);
				}
				p_codes[chunk][0] = __byte_perm(codes[0], codes[2], 0x6420);
				p_codes[chunk][1] = __byte_perm(codes[1], codes[3], 0x6420);
				p_codes[chunk][2] = __byte_perm(codes[4], codes[6], 0x6420);
				p_codes[chunk][3] = __byte_perm(codes[5], codes[7], 0x6420);
			}
		}
	}

	// New quantized offsets after a row max grew: the O rescale factors and the code constants
	__device__ __forceinline__ void Rereference(RowState& state, f32 offset_a, f32 offset_b, f32& scale_a, f32& scale_b)
	{
		scale_a = exp2f(state.offset_a - offset_a);
		scale_b = exp2f(state.offset_b - offset_b);
		state.offset_a = offset_a;
		state.offset_b = offset_b;
		const f32 code_a = 1144.f - 8.f * offset_a; // 1024 + 8 * (7 - (q - 8))
		const f32 code_b = 1144.f - 8.f * offset_b;
		state.fast = __all_sync(0xffffffffu, code_a >= 0.f && code_a < 2048.f && code_b >= 0.f && code_b < 2048.f);
		state.code_a = ptx::F16x2Broadcast(code_a);
		state.code_b = ptx::F16x2Broadcast(code_b);
	}

	__device__ __forceinline__ void RescaleOutput(f32* o_acc, f32 scale_a, f32 scale_b)
	{
#pragma unroll
		for (i32 j = 0; j < 9; ++j)
		{
			o_acc[4 * j] *= scale_a;
			o_acc[4 * j + 1] *= scale_a;
			o_acc[4 * j + 2] *= scale_b;
			o_acc[4 * j + 3] *= scale_b;
		}
	}

	// The softmax denominators l of one thread's two rows (column 64 sits in the quad_lane == 0 lane of each quad)
	__device__ __forceinline__ void RowDenominators(const f32* o_acc, i32 lane, f32& denom_a, f32& denom_b)
	{
		denom_a = __shfl_sync(0xffffffffu, o_acc[32], lane & ~3);
		denom_b = __shfl_sync(0xffffffffu, o_acc[34], lane & ~3);
	}

	// Epilogue, part 1: O / l (times the V scale) of one thread's two rows and their per-head RMS factors (eps 1e-5)
	__device__ __forceinline__ void NormalizeRows(f32* o_acc, f32 denom_a, f32 denom_b, f32 v_scale, f32& rms_a, f32& rms_b)
	{
		const f32 out_scale_a = v_scale / denom_a;
		const f32 out_scale_b = v_scale / denom_b;
		f32 sum_squares_a = 0.f;
		f32 sum_squares_b = 0.f;
#pragma unroll
		for (i32 j = 0; j < 8; ++j)
		{
			o_acc[4 * j] *= out_scale_a;
			o_acc[4 * j + 1] *= out_scale_a;
			o_acc[4 * j + 2] *= out_scale_b;
			o_acc[4 * j + 3] *= out_scale_b;
			sum_squares_a += o_acc[4 * j] * o_acc[4 * j] + o_acc[4 * j + 1] * o_acc[4 * j + 1];
			sum_squares_b += o_acc[4 * j + 2] * o_acc[4 * j + 2] + o_acc[4 * j + 3] * o_acc[4 * j + 3];
		}
		sum_squares_a = ptx::QuadSum(sum_squares_a);
		sum_squares_b = ptx::QuadSum(sum_squares_b);
		rms_a = rsqrtf(sum_squares_a / 64.f + 1e-5f);
		rms_b = rsqrtf(sum_squares_b / 64.f + 1e-5f);
	}

	// Epilogue, part 2: normalized rows * RMS factor * sigmoid(gate) -> bf16 attention output
	template<class GateAt>
	__device__ __forceinline__ void StoreGatedRows(const f32* o_acc, i32 quad_lane, i32 token_a, i32 token_b, i32 q_len, i32 request, i32 query_head,
		f32 rms_a, f32 rms_b, __nv_bfloat16* out, GateAt gate_at)
	{
#pragma unroll
		for (i32 half = 0; half < 2; ++half)
		{
			const i32 token = half ? token_b : token_a;
			if (token >= q_len)
			{
				continue;
			}
			const u64 token_row = static_cast<u64>(request) * q_len + token;
			const f32 rms = half ? rms_b : rms_a;
			const __nv_bfloat16* gate = gate_at(half, token_row);
			__nv_bfloat16* dst = out + token_row * 1024 + query_head * 64;
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				const i32 dim = 8 * j + 2 * quad_lane;
				const float2 gate_pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + dim));
				const f32 normed0 = o_acc[4 * j + 2 * half] * rms;
				const f32 normed1 = o_acc[4 * j + 2 * half + 1] * rms;
				*reinterpret_cast<__nv_bfloat162*>(dst + dim) =
					__floats2bfloat162_rn(normed0 / (1.f + __expf(-gate_pair.x)), normed1 / (1.f + __expf(-gate_pair.y)));
			}
		}
	}

	// Split partials of one thread's two rows: unnormalized O, m_eff = the quantized offset the codes were taken
	// against (in logit units), l
	__device__ __forceinline__ void StorePartials(const f32* o_acc, i32 lane, i32 quad_lane, i32 token_a, i32 token_b, i32 q_len, i32 request,
		i32 query_head, i32 split, u64 tokens, f32 eff_max_a, f32 eff_max_b, f32* partials)
	{
		f32 denom_a;
		f32 denom_b;
		RowDenominators(o_acc, lane, denom_a, denom_b);
#pragma unroll
		for (i32 half = 0; half < 2; ++half)
		{
			const i32 token = half ? token_b : token_a;
			if (token >= q_len)
			{
				continue;
			}
			const u64 token_row = static_cast<u64>(request) * q_len + token;
			f32* partial_row = partials + (static_cast<u64>(split) * tokens * 16 + token_row * 16 + query_head) * 66;
#pragma unroll
			for (i32 j = 0; j < 8; ++j)
			{
				*reinterpret_cast<float2*>(partial_row + 8 * j + 2 * quad_lane) = make_float2(o_acc[4 * j + 2 * half], o_acc[4 * j + 2 * half + 1]);
			}
			if (quad_lane == 0)
			{
				partial_row[64] = half ? eff_max_b : eff_max_a;
				partial_row[65] = half ? denom_b : denom_a;
			}
		}
	}

	// pipelined tile loop (sliding kernel)
	struct SlidingContext
	{
		const AttentionArgs& args;
		u32 barriers;
		i32 lane;
		i32 quad_lane;
		i32 key_max_a;
		i32 key_max_b;
		i32 key_min_a;
		i32 key_min_b;
		i32 key_count;
		i32 q_len;
		i32 q_first;
		i32 q_last;
		i32 t_begin;
		i32 t_end;
		u64 desc_q;
		u64 desc_k0; // stage 0's K tile
		u64 desc_v0; // stage 0's V tile
		i32 ring_base_tile;  // the tile that sits in ring position 0
	};

	// unsigned (t >= ring_base_tile always): no signed-division fixups
	__device__ __forceinline__ i32 StageOf(const SlidingContext& context, i32 tile)
	{
		return static_cast<i32>(static_cast<u32>(tile - context.ring_base_tile) % static_cast<u32>(STAGES));
	}

	__device__ __forceinline__ u32 PhaseOf(const SlidingContext& context, i32 tile)
	{
		return (static_cast<u32>(tile - context.ring_base_tile) / static_cast<u32>(STAGES)) & 1u;
	}

	template<class Context>
	__device__ __forceinline__ void ReleaseStage(const Context& context, i32 stage)
	{
		__syncwarp();
		if (context.lane == 0)
		{
			ptx::MbarArrive(context.barriers + 8 * STAGES + 8 * stage);
		}
	}

	// QK^T into scores (f16) for ring stage `stage`; the pin keeps ptxas from hoisting the descriptors (hoisted, they
	// serialize the wgmma pipeline: ptxas info C7512)
	__device__ __forceinline__ void IssueQk(const SlidingContext& context, u32* scores, i32 stage)
	{
		u64 desc_q0 = context.desc_q;
		u64 desc_k0 = context.desc_k0 + static_cast<u64>(stage * (STAGE_BYTES >> 4));
		u64 desc_q1 = desc_q0 + 2;
		u64 desc_k1 = desc_k0 + 2;
		ptx::PinU64Unfenced(desc_q0, desc_k0, desc_q1, desc_k1);
		ptx::PinU32<32>(scores);
		ptx::WgmmaFence();
		ptx::WgmmaE4m3SsF16Scaled<128>(scores, desc_q0, desc_k0, context.args.zero);
		ptx::WgmmaE4m3SsF16Scaled<128>(scores, desc_q1, desc_k1, 1);
		ptx::WgmmaCommit();
		ptx::PinU32<32>(scores);
	}

	__device__ __forceinline__ void IssuePv(const SlidingContext& context, f32* o_acc, u32 (&p_codes)[4][4], i32 stage)
	{
		const u64 desc_v = context.desc_v0 + static_cast<u64>(stage * (STAGE_BYTES >> 4));
		ptx::PinU32<16>(&p_codes[0][0]);
		ptx::PinF32<36>(o_acc);
		ptx::WgmmaFence();
#pragma unroll
		for (i32 chunk = 0; chunk < 4; ++chunk)
		{
			ptx::WgmmaE4m3RsScaled<72>(o_acc, p_codes[chunk], desc_v + 2 * chunk, 1);
		}
		ptx::WgmmaCommit();
		ptx::PinF32<36>(o_acc);
	}

	// Softmax of tile S (f16): mask, row max (a warp vote skips the shuffles and the rescale when no row max of the
	// warp grew), new offsets; PV_PENDING: P.V(t-1) (reading p_codes) is still in flight on entry: it is waited for after
	// the row max, then ring stage `prev_stage` is released, O rescaled and p_codes overwritten with P(t).
	template<bool MASK, bool PV_PENDING>
	__device__ __forceinline__ void Softmax(
		const SlidingContext& context, RowState& state, const u32* raw_scores, i32 first_key, u32 (&p_codes)[4][4], i32 prev_stage)
	{
		const f32 log2_scale = context.args.log2_scale;
		u32 scores[32];
#pragma unroll
		for (i32 reg = 0; reg < 32; ++reg)
		{
			scores[reg] = raw_scores[reg];
		}
		if constexpr (MASK)
		{
			// key first_key + 8 j + 2 quad_lane + e is visible iff (unsigned)(8 j + e - low) <= span, low / span relative to first_key + 2 quad_lane
			const i32 base = first_key + 2 * context.quad_lane;
			const i32 low_a = max(context.key_min_a, 0) - base;
			const i32 low_b = max(context.key_min_b, 0) - base;
			const u32 span_a = static_cast<u32>(context.key_max_a - max(context.key_min_a, 0));
			const u32 span_b = static_cast<u32>(context.key_max_b - max(context.key_min_b, 0));
#pragma unroll
			for (i32 reg = 0; reg < 32; ++reg)
			{
				const i32 key_offset = 8 * (reg >> 1);
				const i32 low = (reg & 1) ? low_b : low_a;
				const u32 span = (reg & 1) ? span_b : span_a;
				const bool visible0 = static_cast<u32>(key_offset - low) <= span;
				const bool visible1 = static_cast<u32>(key_offset + 1 - low) <= span;
				const u32 keep = (visible0 ? 0x0000FFFFu : 0u) | (visible1 ? 0xFFFF0000u : 0u);
				scores[reg] = (scores[reg] & keep) | (0xFC00FC00u & ~keep);
			}
		}
		f32 tile_max_a;
		f32 tile_max_b;
		TileRowMax(scores, tile_max_a, tile_max_b);
		f32 scale_a = 1.f;
		f32 scale_b = 1.f;
		if (__any_sync(0xffffffffu, (tile_max_a > state.max_a) || (tile_max_b > state.max_b)))
		{
			tile_max_a = ptx::QuadMax(tile_max_a);
			tile_max_b = ptx::QuadMax(tile_max_b);
			state.max_a = fmaxf(state.max_a, tile_max_a);
			state.max_b = fmaxf(state.max_b, tile_max_b);
			Rereference(state, QuantizedOffset(state.max_a, log2_scale), QuantizedOffset(state.max_b, log2_scale), scale_a, scale_b);
		}
		if constexpr (PV_PENDING)
		{
			ptx::WgmmaWait<0>();
			ptx::PinU32<16>(&p_codes[0][0]);
			ptx::PinF32<36>(state.o_acc);
			ReleaseStage(context, prev_stage);
			if (!__all_sync(0xffffffffu, scale_a == 1.f && scale_b == 1.f))
			{
				RescaleOutput(state.o_acc, scale_a, scale_b);
			}
		}
		ScoresToCodes(log2_scale, state, scores, p_codes);
	}

	template<bool PV_PENDING>
	__device__ __forceinline__ void SoftmaxTile(
		const SlidingContext& context, RowState& state, const u32* scores, i32 tile, u32 (&p_codes)[4][4], i32 prev_stage)
	{
		const AttentionArgs& args = context.args;
		const i32 first_key = tile * TILE_KEYS;
		const i32 q_len = context.q_len;
		const i32 key_count = context.key_count;
		const bool need_mask =
			(first_key + TILE_KEYS - 1 > key_count - q_len + context.q_first) || (args.window && first_key < key_count - q_len + context.q_last - args.window + 1);
		if (need_mask)
		{
			Softmax<true, PV_PENDING>(context, state, scores, first_key, p_codes, prev_stage);
		}
		else
		{
			Softmax<false, PV_PENDING>(context, state, scores, first_key, p_codes, prev_stage);
		}
	}

	__device__ __forceinline__ void FinishSliding(const SlidingContext& context, RowState& state, u32 (&p_codes)[4][4])
	{
		const i32 last_stage = StageOf(context, context.t_end);
		IssuePv(context, state.o_acc, p_codes, last_stage);
		ptx::WgmmaWait<0>();
		ptx::PinU32<16>(&p_codes[0][0]);
		ptx::PinF32<36>(state.o_acc);
		ReleaseStage(context, last_stage);
	}

	// One S set (sliding kernel): per tile issue QK(t) then P.V(t-1), wait QK(t), row max, wait P.V(t-1), codes.
	__device__ __forceinline__ void SlidingStep(const SlidingContext& context, RowState& state, i32 tile, u32* scores, u32 (&p_codes)[4][4])
	{
		const i32 stage = StageOf(context, tile);
		const i32 prev_stage = StageOf(context, tile - 1);
		ptx::MbarWait(context.barriers + 8 * stage, PhaseOf(context, tile));
		IssueQk(context, scores, stage);
		IssuePv(context, state.o_acc, p_codes, prev_stage);
		ptx::WgmmaWait<1>(); // QK(t) is done
		ptx::PinU32<32>(scores);
		SoftmaxTile<true>(context, state, scores, tile, p_codes, prev_stage); // waits for P.V(t-1) after the row max
	}

	__device__ __forceinline__ void SlidingTileLoop(const SlidingContext& context, RowState& state, u32* scores)
	{
		const i32 first_tile = context.t_begin;
		const i32 last_tile = context.t_end;
		if (first_tile > last_tile)
		{
			return;
		}
		u32 p_codes[4][4];
		{
			const i32 stage = StageOf(context, first_tile);
			ptx::MbarWait(context.barriers + 8 * stage, PhaseOf(context, first_tile));
			IssueQk(context, scores, stage);
			ptx::WgmmaWait<0>();
			ptx::PinU32<32>(scores);
			SoftmaxTile<false>(context, state, scores, first_tile, p_codes, 0);
		}
		for (i32 tile = first_tile + 1; tile <= last_tile; ++tile)
		{
			SlidingStep(context, state, tile, scores, p_codes);
		}
		FinishSliding(context, state, p_codes);
	}

	// sliding layers
	// items = (query block, request, KV head), heaviest (latest) query blocks first
	__device__ __forceinline__ void ItemCoords(const AttentionArgs& args, i32 item, i32& request, i32& q_block, i32& kv_head)
	{
		const i32 per = 2 * args.batch; // items per query block
		q_block = args.query_blocks - 1 - item / per;
		const i32 block_item = item - (item / per) * per;
		request = block_item >> 1;
		kv_head = block_item & 1;
	}

	__device__ __forceinline__ void ItemTileRange(const AttentionArgs& args, i32 request, i32 q_block, i32& first_tile, i32& last_tile, i32& key_count)
	{
		const i32 q_len = args.q_len;
		const i32 seq_len = args.seq_lens[request];
		const i32 first_key = args.window ? max(0, seq_len - args.window + 1) : 0;
		key_count = seq_len + q_len - first_key;
		const i32 q_first = q_block * QUERY_BLOCK_TOKENS;
		const i32 q_last = min(q_first + QUERY_BLOCK_TOKENS - 1, q_len - 1);
		const i32 first_key_min = args.window ? max(0, key_count - q_len + q_first - args.window + 1) : 0;
		first_tile = first_key_min / TILE_KEYS;
		last_tile = (key_count - q_len + q_last) / TILE_KEYS;
	}

	// this warpgroup's 64 Q rows of item (request, q_block, kv_head) -> 64B-swizzled shared memory (cp.async, zero-filled past q_len)
	__device__ __forceinline__ void StageQAsync(const AttentionArgs& args, u8* group_q, i32 request, i32 q_block, i32 kv_head, i32 warpgroup, i32 group_thread)
	{
#pragma unroll
		for (i32 k = 0; k < 2; ++k)
		{
			const i32 i = group_thread + 128 * k;
			const i32 row = i >> 2;
			const i32 chunk = i & 3;
			const i32 token = q_block * QUERY_BLOCK_TOKENS + 8 * warpgroup + (row >> 3);
			u8* dst = group_q + row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4);
			if (token < args.q_len)
			{
				ptx::CpAsync16(ptx::SharedAddress(dst),
					args.q_rows + ((static_cast<u64>(request) * args.q_len + token) * 16 + 8 * kv_head + (row & 7)) * 64 + chunk * 16, 16);
			}
			else
			{
				*reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
			}
		}
	}

	// this warpgroup's gate slice: 8 tokens x 8 heads x 64 bf16 = 8 KB (512 chunks of 16 bytes)
	__device__ __forceinline__ void StageGateAsync(const AttentionArgs& args, u8* group_gate, i32 request, i32 q_block, i32 kv_head, i32 warpgroup, i32 group_thread)
	{
#pragma unroll
		for (i32 k = 0; k < 4; ++k)
		{
			const i32 i = group_thread + 128 * k; // chunk: token i >> 6, 16-byte piece i & 63 of the 8 heads' 1 KB
			const i32 token = q_block * QUERY_BLOCK_TOKENS + 8 * warpgroup + (i >> 6);
			if (token < args.q_len)
			{
				ptx::CpAsync16(ptx::SharedAddress(group_gate + i * 16),
					reinterpret_cast<const u8*>(args.qkv + (static_cast<u64>(request) * args.q_len + token) * QKV_WIDTH + QKV_GATE_OFFSET + 8 * kv_head * 64)
						+ (i & 63) * 16,
					16);
			}
		}
	}

	constexpr i32 TRANSFER_BARRIERS = 8 * 2 * STAGES;                   // AttentionSlidingKernel<2>: 3 transfer barriers
	constexpr i32 TRANSFER_OFFSET = SMEM_SLIDING - 1024;              // after the gate slices (offset from the aligned base)
	constexpr i32 SMEM_SLIDING_SPLIT = SMEM_SLIDING + 38 * 384 * 4; // + split 1's fragments [38][384] fp32

	// Persistent: grid G CTAs, 512 threads; CTA x takes units x, x + G, ... (SPLITS 1: unit = item, G <= #SMs,
	// SMEM_SLIDING bytes).
	// SPLITS 2 (SMEM_SLIDING_SPLIT bytes): units = (item, split): each item's key-tile range [first_tile, last_tile] is split in two
	// halves, unit u = item u / 2 (heaviest first), split u % 2. Grid = units = 2 x items in clusters of 2 CTAs (one
	// unit per CTA: the transfer buffer and barriers are used once per launch, so no state crosses calls). After its
	// tile loop, each warpgroup of split 1 stores its raw register fragment (O / l in 36 floats + the two rows'
	// quantized offsets, [38][384 threads]) into split 0's shared memory (st.shared::cluster) and arrives on split 0's
	// transfer barrier of that warpgroup (release.cluster); split 0's warpgroup waits on it (acquire.cluster), merges
	// (O and l scaled by 2^(q_split - q_max)), normalizes, applies the RMS factor and the gate (prefetched in shared
	// memory) and stores the bf16 rows. Same algebra as AttentionMergeKernel (fp32, scale factors by fast exp2f). The cluster barrier after the
	// barrier setup orders every remote arrive after the peer's mbarrier.init.
	template<i32 SPLITS>
	__global__ __launch_bounds__(THREADS, 1) void AttentionSlidingKernel(AttentionArgs args)
	{
		ptx::PdlLaunchDependents();
		extern __shared__ __align__(1024) u8 smem_raw[];
		u8* base = smem_raw + ptx::PadTo1024(ptx::SharedAddress(smem_raw));
		const u32 barriers = ptx::SharedAddress(base);
		u8* ring = base + 1024;                           // STAGES x 17 KB (1024-aligned stages)
		u8* q_smem = ring + STAGES * STAGE_BYTES;         // 2 x (3 x 4 KB) Q buffers
		u8* gate_smem = q_smem + 2 * 4096 * CONSUMER_WARPGROUPS; // 3 x 8 KB gate slices
		const i32 items = args.batch * args.query_blocks * 2;
		const i32 units = SPLITS * items;
		const i32 grid = gridDim.x;
		if (threadIdx.x == 0)
		{
			for (i32 stage = 0; stage < STAGES; ++stage)
			{
				ptx::MbarInit(barriers + 8 * stage, 1);
				ptx::MbarInit(barriers + 8 * STAGES + 8 * stage, 4 * CONSUMER_WARPGROUPS);
			}
			if constexpr (SPLITS == 2)
			{
				for (i32 warpgroup = 0; warpgroup < CONSUMER_WARPGROUPS; ++warpgroup)
				{
					ptx::MbarInit(barriers + TRANSFER_BARRIERS + 8 * warpgroup, 128); // split 1's warpgroup w: one remote arrive per thread
				}
			}
			ptx::FenceMbarrierInit();
		}
		__syncthreads();
		if constexpr (SPLITS == 2)
		{
			// the peer's barriers are initialized before any remote arrive
			ptx::ClusterSync();
		}
		auto unit_range = [&](i32 unit, i32& request, i32& q_block, i32& kv_head, i32& first_tile, i32& last_tile, i32& key_count)
		{
			ItemCoords(args, unit >> (SPLITS - 1), request, q_block, kv_head);
			ItemTileRange(args, request, q_block, first_tile, last_tile, key_count);
			if constexpr (SPLITS == 2)
			{
				const i32 first_half = (last_tile - first_tile + 2) >> 1;
				if (unit & 1)
				{
					first_tile += first_half;
				}
				else
				{
					last_tile = first_tile + first_half - 1;
				}
			}
		};
		if (threadIdx.x < 128)
		{
			ptx::SetMaxNRegDec<24>();
			if (threadIdx.x == 0)
			{
				ptx::PdlWait();
				i32 slot = 0;
				u32 phase = 0;
				for (i32 unit = blockIdx.x; unit < units; unit += grid)
				{
					i32 request;
					i32 q_block;
					i32 kv_head;
					i32 first_tile;
					i32 last_tile;
					i32 key_count;
					unit_range(unit, request, q_block, kv_head, first_tile, last_tile, key_count);
					const u64 tile_base = static_cast<u64>(request * 2 + kv_head) * args.key_tiles;
					for (i32 tile = first_tile; tile <= last_tile; ++tile)
					{
						ptx::MbarWait(barriers + 8 * STAGES + 8 * slot, phase ^ 1);
						const u32 full_barrier = barriers + 8 * slot;
						ptx::MbarArriveExpectTx(full_barrier, STAGE_BYTES);
						const u32 dst = ptx::SharedAddress(ring + slot * STAGE_BYTES);
						ptx::BulkLoad(dst, args.k_tiles + (tile_base + tile) * TILE_K_BYTES, TILE_K_BYTES, full_barrier);
						ptx::BulkLoad(dst + TILE_K_BYTES, args.v_tiles + (tile_base + tile) * TILE_V_BYTES, TILE_V_BYTES, full_barrier);
						if (++slot == STAGES)
						{
							slot = 0;
							phase ^= 1;
						}
					}
				}
			}
			return;
		}
		ptx::SetMaxNRegInc<160>();
		const i32 consumer_id = threadIdx.x - 128;
		const i32 warpgroup = consumer_id >> 7;
		const i32 warp = (consumer_id >> 5) & 3;
		const i32 lane = consumer_id & 31;
		const i32 row_group = lane >> 2;
		const i32 quad_lane = lane & 3;
		const i32 group_thread = consumer_id & 127;
		u8* group_gate = gate_smem + warpgroup * 8192;
		const f32* transfer = reinterpret_cast<const f32*>(base + TRANSFER_OFFSET);
		i32 ring_tiles = 0; // tiles consumed so far: the ring position of the next unit's first tile
		const i32 q_len = args.q_len;
		if (blockIdx.x < units)
		{
			i32 request;
			i32 q_block;
			i32 kv_head;
			// Q of the first unit (q_rows is complete before this kernel starts: see StagePdlEnter)
			ItemCoords(args, blockIdx.x >> (SPLITS - 1), request, q_block, kv_head);
			StageQAsync(args, q_smem + warpgroup * 4096, request, q_block, kv_head, warpgroup, group_thread);
		}
		ptx::CpAsyncCommit();
		i32 k = 0;
		for (i32 unit = blockIdx.x; unit < units; unit += grid, ++k)
		{
			i32 request;
			i32 q_block;
			i32 kv_head;
			i32 first_tile;
			i32 last_tile;
			i32 key_count;
			unit_range(unit, request, q_block, kv_head, first_tile, last_tile, key_count);
			u8* q_item = q_smem + (k & 1) * 4096 * CONSUMER_WARPGROUPS;
			ptx::CpAsyncWait<0>(); // Q(k) (and the previous gate) landed
			ptx::FenceProxyAsync();
			ptx::NamedBarrierSync(2 + warpgroup, 128); // also: everyone is done reading the previous gate slice and Q(k-1)
			StageGateAsync(args, group_gate, request, q_block, kv_head, warpgroup, group_thread);
			ptx::CpAsyncCommit();
			if (unit + grid < units)
			{
				i32 next_request;
				i32 next_q_block;
				i32 next_kv_head;
				ItemCoords(args, (unit + grid) >> (SPLITS - 1), next_request, next_q_block, next_kv_head);
				StageQAsync(args, q_smem + ((k + 1) & 1) * 4096 * CONSUMER_WARPGROUPS + warpgroup * 4096, next_request, next_q_block, next_kv_head, warpgroup, group_thread);
			}
			ptx::CpAsyncCommit();
			const i32 q_first = q_block * QUERY_BLOCK_TOKENS;
			const i32 q_last = min(q_first + QUERY_BLOCK_TOKENS - 1, q_len - 1);
			const i32 token_a = q_first + 8 * warpgroup + 2 * warp;
			const i32 token_b = token_a + 1;
			const i32 key_max_a = key_count - q_len + token_a;
			const i32 key_max_b = key_count - q_len + token_b;
			const i32 key_min_a = args.window ? key_max_a - args.window + 1 : -1;
			const i32 key_min_b = args.window ? key_max_b - args.window + 1 : -1;
			RowState state;
			InitRowState(state);
			const SlidingContext context{ args, barriers, lane, quad_lane, key_max_a, key_max_b, key_min_a, key_min_b, key_count, q_len, q_first, q_last, first_tile, last_tile,
				DescSwizzle64(ptx::SharedAddress(q_item + warpgroup * 64 * 64)), DescSwizzle64(ptx::SharedAddress(ring)),
				DescSwizzle128(ptx::SharedAddress(ring + TILE_K_BYTES)), first_tile - ring_tiles
			};
			{
				u32 scores[32];
				SlidingTileLoop(context, state, scores);
				if constexpr (SPLITS == 2)
				{
					ring_tiles += last_tile >= first_tile ? last_tile - first_tile + 1 : 0; // a split may have no tile
				}
				else
				{
					ring_tiles += last_tile - first_tile + 1;
				}
			}
			// normalize, RMS factor and gate (prefetched in shared memory), bf16 rows
			auto store_rows = [&]()
			{
				const i32 query_head = 8 * kv_head + row_group;
				f32 rms_a;
				f32 rms_b;
				f32 denom_a;
				f32 denom_b;
				RowDenominators(state.o_acc, lane, denom_a, denom_b);
				NormalizeRows(state.o_acc, denom_a, denom_b, args.v_scale, rms_a, rms_b);
				ptx::CpAsyncWait<1>(); // the gate slice landed (Q(k+1) may still be in flight)
				ptx::NamedBarrierSync(2 + warpgroup, 128);
				StoreGatedRows(state.o_acc, quad_lane, token_a, token_b, q_len, request, query_head, rms_a, rms_b, args.out,
					[&](i32 half, u64)
					{
						return reinterpret_cast<const __nv_bfloat16*>(group_gate) + (2 * warp + half) * 512 + row_group * 64;
					});
			};
			if constexpr (SPLITS == 2)
			{
				if (unit & 1)
				{
					// split 1: its fragment into split 0's shared memory (DSMEM), then one remote arrive per thread
					const u32 remote = ptx::MapShared(ptx::SharedAddress(transfer), 0);
#pragma unroll
					for (i32 i = 0; i < 36; ++i)
					{
						ptx::StoreCluster(remote + (i * 384 + consumer_id) * 4, state.o_acc[i]);
					}
					ptx::StoreCluster(remote + (36 * 384 + consumer_id) * 4, state.offset_a);
					ptx::StoreCluster(remote + (37 * 384 + consumer_id) * 4, state.offset_b);
					ptx::MbarArriveRemote(ptx::MapShared(barriers + TRANSFER_BARRIERS + 8 * warpgroup, 0));
				}
				else
				{
					// split 0: wait for split 1's warpgroup, merge (O and l scaled by 2^(q_split - q_max)), gate, store
					while (!ptx::MbarTryWaitCluster(barriers + TRANSFER_BARRIERS + 8 * warpgroup, 0))
					{
					}
					const f32 peer_offset_a = transfer[36 * 384 + consumer_id];
					const f32 peer_offset_b = transfer[37 * 384 + consumer_id];
					const f32 max_offset_a = fmaxf(state.offset_a, peer_offset_a);
					const f32 max_offset_b = fmaxf(state.offset_b, peer_offset_b);
					const f32 own_scale_a = exp2f(state.offset_a - max_offset_a);
					const f32 own_scale_b = exp2f(state.offset_b - max_offset_b);
					const f32 peer_scale_a = exp2f(peer_offset_a - max_offset_a);
					const f32 peer_scale_b = exp2f(peer_offset_b - max_offset_b);
#pragma unroll
					for (i32 j = 0; j < 9; ++j)
					{
						const i32 i = 4 * j;
						state.o_acc[i] = state.o_acc[i] * own_scale_a + transfer[i * 384 + consumer_id] * peer_scale_a;
						state.o_acc[i + 1] = state.o_acc[i + 1] * own_scale_a + transfer[(i + 1) * 384 + consumer_id] * peer_scale_a;
						state.o_acc[i + 2] = state.o_acc[i + 2] * own_scale_b + transfer[(i + 2) * 384 + consumer_id] * peer_scale_b;
						state.o_acc[i + 3] = state.o_acc[i + 3] * own_scale_b + transfer[(i + 3) * 384 + consumer_id] * peer_scale_b;
					}
					store_rows();
				}
			}
			else
			{
				store_rows();
			}
		}
		ptx::CpAsyncWait<0>();
	}

	// split merge

	// grid ceil(T * 16 / R / 8), 256 threads: R = MERGE_ROWS adjacent (token, head) rows per warp, lane l owns dims
	// 2l, 2l + 1
	__global__ __launch_bounds__(256) void AttentionMergeKernel(const f32* __restrict__ partials, i32 splits, i32 tokens,
		const __nv_bfloat16* __restrict__ qkv, __nv_bfloat16* __restrict__ out, f32 log2_scale, f32 v_scale, MergeTrace trace)
	{
		PdlEnter();
		constexpr i32 ROWS = MERGE_ROWS;
		const i32 warp_id = blockIdx.x * 8 + (threadIdx.x >> 5);
		const i32 lane = threadIdx.x & 31;
		if (warp_id >= tokens * (16 / ROWS))
		{
			return;
		}
		const i32 first_row = ROWS * warp_id; // rows first_row .. first_row + ROWS - 1: token first_row >> 4, heads (first_row & 15) ..
		const i32 token = first_row >> 4;
		const i32 query_head = first_row & 15;
		f32 merged_max[ROWS];
		f32 out0[ROWS];
		f32 out1[ROWS];
		f32 denom[ROWS];
#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
			merged_max[row] = -1e30f;
			out0[row] = 0.f;
			out1[row] = 0.f;
			denom[row] = 0.f;
		}
		for (i32 split = 0; split < splits; ++split)
		{
			const f32* partial_row = partials + (static_cast<u64>(split) * tokens * 16 + first_row) * 66;
#pragma unroll
			for (i32 row = 0; row < ROWS; ++row)
			{
				merged_max[row] = fmaxf(merged_max[row], partial_row[66 * row + 64]);
			}
		}
		for (i32 split = 0; split < splits; ++split)
		{
			const f32* partial_row = partials + (static_cast<u64>(split) * tokens * 16 + first_row) * 66;
			f32 split_denom[ROWS];
			f32 split_max[ROWS];
			float2 split_out[ROWS];
#pragma unroll
			for (i32 row = 0; row < ROWS; ++row)
			{
				split_denom[row] = partial_row[66 * row + 65];
				split_max[row] = partial_row[66 * row + 64];
				split_out[row] = *reinterpret_cast<const float2*>(partial_row + 66 * row + 2 * lane);
			}
#pragma unroll
			for (i32 row = 0; row < ROWS; ++row)
			{
				if (split_denom[row] != 0.f)
				{
					// an empty split contributes nothing
					const f32 scale = exp2f((split_max[row] - merged_max[row]) * log2_scale);
					out0[row] += scale * split_out[row].x;
					out1[row] += scale * split_out[row].y;
					denom[row] += scale * split_denom[row];
				}
			}
		}
		f32 sum_squares[ROWS];
#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
			const f32 out_scale = v_scale / denom[row];
			out0[row] *= out_scale;
			out1[row] *= out_scale;
			sum_squares[row] = out0[row] * out0[row] + out1[row] * out1[row];
		}
#pragma unroll
		for (i32 offset = 16; offset > 0; offset >>= 1)
		{
#pragma unroll
			for (i32 row = 0; row < ROWS; ++row)
			{
				sum_squares[row] += __shfl_xor_sync(0xffffffffu, sum_squares[row], offset);
			}
		}
		const __nv_bfloat16* gate = qkv + static_cast<u64>(token) * QKV_WIDTH + QKV_GATE_OFFSET + query_head * 64 + 2 * lane;
		__nv_bfloat16* dst = out + static_cast<u64>(token) * 1024 + query_head * 64 + 2 * lane;
#pragma unroll
		for (i32 row = 0; row < ROWS; ++row)
		{
			const f32 rms = rsqrtf(sum_squares[row] / 64.f + 1e-5f);
			const float2 gate_pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + 64 * row));
			*reinterpret_cast<__nv_bfloat162*>(dst + 64 * row) =
				__floats2bfloat162_rn(out0[row] * rms / (1.f + __expf(-gate_pair.x)), out1[row] * rms / (1.f + __expf(-gate_pair.y)));
		}
	}

	// full (causal) layers
	// Ring stages are visited in a fixed order from stage 0 (t_begin), so step J of a round (J = (t - t_begin) % 4)
	// knows its stages at compile time: tile t + D sits in stage (J + D) mod 4, and the ring phase flips once per round.
	struct CausalContext
	{
		const AttentionArgs& args;
		u32 barriers;
		i32 lane;
		i32 quad_lane;
		i32 key_max_a;
		i32 key_max_b;
		u64 desc_k0;
		u64 desc_v0;
		const u32* q_frag; // this thread's Q fragments [2 k32 steps][4] (the QK A operand from registers)
	};

	struct CausalRowState
	{
		RowState row;
		f32 threshold_a; // lazy re-referencing: a row's offset moves only once its tile max reaches (q + 0.5) / c
		f32 threshold_b;
	};

	constexpr f32 LAZY_HEADROOM = 0.5f; // log2 units above the reference: codes stay about 8 (15 + 0.5) = 124 at most (largest finite: 126)

	__device__ __forceinline__ void CausalIssueQk(const CausalContext& context, u32* scores, i32 stage)
	{
		u64 desc_k0 = context.desc_k0 + static_cast<u64>(stage * (STAGE_BYTES >> 4));
		u64 desc_k1 = desc_k0 + 2;
		ptx::PinU64Unfenced(desc_k0, desc_k1);
		ptx::PinU32<32>(scores);
		ptx::WgmmaFence();
		ptx::WgmmaE4m3RsF16Scaled<128>(scores, context.q_frag, desc_k0, context.args.zero);
		ptx::WgmmaE4m3RsF16Scaled<128>(scores, context.q_frag + 4, desc_k1, 1);
		ptx::WgmmaCommit();
		ptx::PinU32<32>(scores);
	}

	__device__ __forceinline__ void CausalIssuePv(const CausalContext& context, f32* o_acc, u32 (&p_codes)[4][4], i32 stage)
	{
		u64 desc_v = context.desc_v0 + static_cast<u64>(stage * (STAGE_BYTES >> 4));
		ptx::PinU64Unfenced(desc_v); // computed here: STAGES x 4 hoisted descriptors would spill
		ptx::PinU32<16>(&p_codes[0][0]);
		ptx::PinF32<36>(o_acc);
		ptx::WgmmaFence();
#pragma unroll
		for (i32 chunk = 0; chunk < 4; ++chunk)
		{
			ptx::WgmmaE4m3RsScaled<72>(o_acc, p_codes[chunk], desc_v + 2 * chunk, 1);
		}
		ptx::WgmmaCommit();
		ptx::PinF32<36>(o_acc);
	}

	// Row max of tile S (masked in place on the diagonal tiles), lazy running-max update; returns true (warp-uniform)
	// when some row of the warp was re-referenced (scale_a / scale_b are then the O rescale factors)
	template<bool MASK>
	__device__ __forceinline__ bool CausalRowMax(
		const CausalContext& context, CausalRowState& state, u32 (&scores)[32], i32 first_key, f32& scale_a, f32& scale_b)
	{
		const f32 log2_scale = context.args.log2_scale;
		if constexpr (MASK)
		{
			// causal: key first_key + 8 j + 2 quad_lane + e is visible iff it is <= the row's key_max
			const i32 base = first_key + 2 * context.quad_lane;
			const i32 key_limit_a = context.key_max_a - base;
			const i32 key_limit_b = context.key_max_b - base;
#pragma unroll
			for (i32 reg = 0; reg < 32; ++reg)
			{
				const i32 key_offset = 8 * (reg >> 1);
				const i32 key_limit = (reg & 1) ? key_limit_b : key_limit_a;
				const bool visible0 = key_offset <= key_limit;
				const bool visible1 = key_offset + 1 <= key_limit;
				const u32 keep = (visible0 ? 0x0000FFFFu : 0u) | (visible1 ? 0xFFFF0000u : 0u);
				scores[reg] = (scores[reg] & keep) | (0xFC00FC00u & ~keep);
			}
		}
		f32 tile_max_a;
		f32 tile_max_b;
		TileRowMax(scores, tile_max_a, tile_max_b);
		if (__any_sync(0xffffffffu, (tile_max_a >= state.threshold_a) || (tile_max_b >= state.threshold_b)))
		{
			tile_max_a = ptx::QuadMax(tile_max_a);
			tile_max_b = ptx::QuadMax(tile_max_b);
			state.row.max_a = fmaxf(state.row.max_a, tile_max_a);
			state.row.max_b = fmaxf(state.row.max_b, tile_max_b);
			// the reference q only moves when a row max passed q + LAZY_HEADROOM (P at the max stays below about 2^8.5)
			const f32 offset_a = (tile_max_a >= state.threshold_a) ? QuantizedOffset(state.row.max_a, log2_scale) : state.row.offset_a;
			const f32 offset_b = (tile_max_b >= state.threshold_b) ? QuantizedOffset(state.row.max_b, log2_scale) : state.row.offset_b;
			const f32 inv_scale = 1.f / log2_scale;
			state.threshold_a = (offset_a + LAZY_HEADROOM) * inv_scale;
			state.threshold_b = (offset_b + LAZY_HEADROOM) * inv_scale;
			Rereference(state.row, offset_a, offset_b, scale_a, scale_b);
			return true;
		}
		return false;
	}

	// One step for tile t, J = (t - t_begin) % STAGES. Entry: QK(t) in flight into S[J & 1], P(t-1) in P, only QK(t)
	// pending. Exit: QK(t+1) in flight into S[(J + 1) & 1], P(t) in P, only QK(t+1) pending.
	template<i32 STEP>
	__device__ __forceinline__ void CausalStep(
		const CausalContext& context, CausalRowState& state, i32 tile, i32 first_masked, u32 phase, u32 (&score_sets)[2][32], u32 (&p_codes)[4][4])
	{
		constexpr i32 PREV_STAGE = (STEP + STAGES - 1) % STAGES;
		constexpr i32 NEXT_STAGE = (STEP + 1) % STAGES;
		constexpr i32 CURRENT_SET = STEP & 1;
		constexpr i32 NEXT_SET = (STEP + 1) & 1;
		CausalIssuePv(context, state.row.o_acc, p_codes, PREV_STAGE);
		// tile t + 1 is in the next round's phase when it wraps to stage 0
		ptx::MbarWait(context.barriers + 8 * NEXT_STAGE, phase ^ (STEP == STAGES - 1 ? 1u : 0u));
		CausalIssueQk(context, score_sets[NEXT_SET], NEXT_STAGE);
		ptx::WgmmaWait<2>(); // QK(t) is done
		ptx::PinU32<32>(score_sets[CURRENT_SET]);
		f32 scale_a = 1.f;
		f32 scale_b = 1.f;
		bool grew;
		if (tile >= first_masked)
		{
			grew = CausalRowMax<true>(context, state, score_sets[CURRENT_SET], tile * TILE_KEYS, scale_a, scale_b);
		}
		else
		{
			grew = CausalRowMax<false>(context, state, score_sets[CURRENT_SET], tile * TILE_KEYS, scale_a, scale_b);
		}
		ptx::WgmmaWait<1>(); // P.V(t-1) is done (QK(t+1) still runs)
		ptx::PinU32<16>(&p_codes[0][0]);
		ptx::PinF32<36>(state.row.o_acc);
		ReleaseStage(context, PREV_STAGE);
		if (grew && !__all_sync(0xffffffffu, scale_a == 1.f && scale_b == 1.f))
		{
			RescaleOutput(state.row.o_acc, scale_a, scale_b);
		}
		ScoresToCodes(context.args.log2_scale, state.row, score_sets[CURRENT_SET], p_codes);
	}

	// drain at t = t_end + 1 (step J): P.V(t_end) from P on stage J - 1, retire the dummy QK(t_end + 1) into S[J & 1]
	template<i32 STEP>
	__device__ __forceinline__ void CausalDrain(const CausalContext& context, CausalRowState& state, u32 (&score_sets)[2][32], u32 (&p_codes)[4][4])
	{
		CausalIssuePv(context, state.row.o_acc, p_codes, (STEP + STAGES - 1) % STAGES);
		ptx::WgmmaWait<0>();
		ptx::PinF32<36>(state.row.o_acc);
		ptx::PinU32<32>(score_sets[STEP & 1]);
		ptx::PinU32<16>(&p_codes[0][0]);
	}

	// steps J .. STAGES - 1 of a round; false once the range ended (and was drained)
	template<i32 STEP>
	__device__ __forceinline__ bool CausalRound(
		const CausalContext& context, CausalRowState& state, i32& tile, i32 t_end, i32 first_masked, u32& phase, u32 (&score_sets)[2][32], u32 (&p_codes)[4][4])
	{
		if (tile > t_end)
		{
			CausalDrain<STEP>(context, state, score_sets, p_codes);
			return false;
		}
		CausalStep<STEP>(context, state, tile, first_masked, phase, score_sets, p_codes);
		++tile;
		if constexpr (STEP == STAGES - 1)
		{
			phase ^= 1u;
			return true;
		}
		else
		{
			return CausalRound<STEP + 1>(context, state, tile, t_end, first_masked, phase, score_sets, p_codes);
		}
	}

	// grid (query blocks, 2 * splits, batch), 512 threads, SMEM_FULL bytes; batch, q_len and splits at run time.
	__global__ __launch_bounds__(THREADS, 1) void AttentionCausalKernel(AttentionArgs args)
	{
		ptx::PdlLaunchDependents();
		const i32 q_len = args.q_len;
		const i32 query_blocks = args.query_blocks;
		const bool has_partials = args.splits > 1;
		extern __shared__ __align__(1024) u8 smem_raw[];
		u8* base = smem_raw + ptx::PadTo1024(ptx::SharedAddress(smem_raw));
		const u32 barriers = ptx::SharedAddress(base); // full[STAGES], empty[STAGES]
		u8* ring = base + 1024;
		const i32 q_block = query_blocks - 1 - blockIdx.x; // heaviest first
		const i32 kv_head = blockIdx.y & 1;
		const i32 split = blockIdx.y >> 1;
		const i32 request = blockIdx.z;
		const i32 seq_len = args.seq_lens[request];
		const i32 key_count = seq_len + q_len;
		const i32 q_first = q_block * QUERY_BLOCK_TOKENS;
		const i32 q_last = min(q_first + QUERY_BLOCK_TOKENS - 1, q_len - 1);
		i32 t_begin = 0;
		i32 t_end = (key_count - q_len + q_last) / TILE_KEYS;
		if (has_partials)
		{
			const i32 split_tiles = (t_end + args.splits) / args.splits; // ceil((t_end + 1) / splits)
			t_begin = split * split_tiles;                         // may exceed t_end: an empty split (l = 0, skipped by the merge)
			t_end = min(t_end, t_begin + split_tiles - 1);
		}
		const u64 tile_base = static_cast<u64>(request * 2 + kv_head) * args.key_tiles;
		if (threadIdx.x == 0)
		{
			for (i32 stage = 0; stage < STAGES; ++stage)
			{
				ptx::MbarInit(barriers + 8 * stage, 1);
				ptx::MbarInit(barriers + 8 * STAGES + 8 * stage, 4 * CONSUMER_WARPGROUPS);
			}
			ptx::FenceMbarrierInit();
		}
		__syncthreads();
		if (threadIdx.x < 128)
		{
			ptx::SetMaxNRegDec<24>();
			if (threadIdx.x == 0 && t_begin <= t_end)
			{
				ptx::PdlWait(); // the staged K/V tiles
				i32 slot = 0;
				u32 phase = 0;
				for (i32 tile = t_begin; tile <= t_end + 1; ++tile)
				{
					// + 1: the dummy load (tile t_end again)
					ptx::MbarWait(barriers + 8 * STAGES + 8 * slot, phase ^ 1);
					const u32 full_barrier = barriers + 8 * slot;
					ptx::MbarArriveExpectTx(full_barrier, STAGE_BYTES);
					const u32 dst = ptx::SharedAddress(ring + slot * STAGE_BYTES);
					const i32 load_tile = min(tile, t_end);
					ptx::BulkLoad(dst, args.k_tiles + (tile_base + load_tile) * TILE_K_BYTES, TILE_K_BYTES, full_barrier);
					ptx::BulkLoad(dst + TILE_K_BYTES, args.v_tiles + (tile_base + load_tile) * TILE_V_BYTES, TILE_V_BYTES, full_barrier);
					if (++slot == STAGES)
					{
						slot = 0;
						phase ^= 1;
					}
				}
			}
			return;
		}
		ptx::SetMaxNRegInc<160>();
		const i32 consumer_id = threadIdx.x - 128;
		const i32 warpgroup = consumer_id >> 7;
		const i32 warp = (consumer_id >> 5) & 3;
		const i32 lane = consumer_id & 31;
		const i32 row_group = lane >> 2;
		const i32 quad_lane = lane & 3;
		const i32 token_a = q_first + 8 * warpgroup + 2 * warp;
		const i32 token_b = token_a + 1;
		CausalRowState state;
#pragma unroll
		for (i32 i = 0; i < 36; ++i)
		{
			state.row.o_acc[i] = 0.f;
		}
		ptx::PinF32<36>(state.row.o_acc); // opaque zeros: the first P.V keeps its accumulator form
		state.row.max_a = state.row.max_b = -1e30f;
		state.row.offset_a = state.row.offset_b = -1e30f;
		state.threshold_a = state.threshold_b = -1e30f;
		state.row.code_a = state.row.code_b = 0u;
		state.row.fast = 0;
		// Q fragments: [i] = (token A or B by i & 1, k = 32 (i >> 2) + 16 ((i >> 1) & 1) + 4 quad_lane .. + 3), head 8 kv_head + row_group
		u32 q_frag[8];
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			q_frag[i] = 0u;
		}
#pragma unroll
		for (i32 i = 0; i < 8; ++i)
		{
			const i32 token = (i & 1) ? token_b : token_a;
			const i32 k = 32 * (i >> 2) + 16 * ((i >> 1) & 1) + 4 * quad_lane;
			if (token < q_len)
			{
				q_frag[i] = *reinterpret_cast<const u32*>(args.q_rows + ((static_cast<u64>(request) * q_len + token) * 16 + 8 * kv_head + row_group) * 64 + k);
			}
		}
		const CausalContext context{ args, barriers, lane, quad_lane, key_count - q_len + token_a, key_count - q_len + token_b, DescSwizzle64(ptx::SharedAddress(ring)),
			DescSwizzle128(ptx::SharedAddress(ring + TILE_K_BYTES)), q_frag
		};
		const i32 first_tile = t_begin;
		const i32 last_tile = t_end;
		const i32 first_masked = (key_count - q_len + q_first + 1) / TILE_KEYS; // first tile with a key past the first row's causal limit
		if (first_tile <= last_tile)
		{
			u32 score_sets[2][32];
			u32 p_codes[4][4];
			{
				ptx::MbarWait(barriers, 0);
				CausalIssueQk(context, score_sets[0], 0);
				ptx::MbarWait(barriers + 8, 0);
				CausalIssueQk(context, score_sets[1], 1);
				ptx::WgmmaWait<1>();
				ptx::PinU32<32>(score_sets[0]);
				f32 scale_a;
				f32 scale_b;
				if (first_tile >= first_masked)
				{
					CausalRowMax<true>(context, state, score_sets[0], first_tile * TILE_KEYS, scale_a, scale_b);
				}
				else
				{
					CausalRowMax<false>(context, state, score_sets[0], first_tile * TILE_KEYS, scale_a, scale_b);
				}
				ScoresToCodes(args.log2_scale, state.row, score_sets[0], p_codes); // O is zero: no rescale
			}
			i32 tile = first_tile + 1;
			u32 phase = 0;
			if (CausalRound<1>(context, state, tile, last_tile, first_masked, phase, score_sets, p_codes))
			{
				while (CausalRound<0>(context, state, tile, last_tile, first_masked, phase, score_sets, p_codes))
				{
				}
			}
		}
		const i32 query_head = 8 * kv_head + row_group;
		if (has_partials)
		{
			const u64 tokens = static_cast<u64>(args.batch) * q_len;
			StorePartials(state.row.o_acc, lane, quad_lane, token_a, token_b, q_len, request, query_head, split, tokens, state.row.offset_a / args.log2_scale,
				state.row.offset_b / args.log2_scale, args.partials);
		}
		else
		{
			f32 rms_a;
			f32 rms_b;
			f32 denom_a;
			f32 denom_b;
			RowDenominators(state.row.o_acc, lane, denom_a, denom_b);
			NormalizeRows(state.row.o_acc, denom_a, denom_b, args.v_scale, rms_a, rms_b);
			StoreGatedRows(state.row.o_acc, quad_lane, token_a, token_b, q_len, request, query_head, rms_a, rms_b, args.out,
				[&](i32, u64 token_row)
				{
					return args.qkv + token_row * QKV_WIDTH + QKV_GATE_OFFSET + query_head * 64;
				});
		}
	}
}

'''
    + _CORE_FATAL_H
    + _CORE_LAUNCH_H
    + r'''// prefill_attention_binding.cu
// CUDA side of the submission's attention extension: Python entry points for the q/k prep and for K/V staging, the forward
// kernel of the launch and the split merge, chained by PDL. Device pointers and the stream are ints; prefill_attention_binding.cpp declares
// the functions for the binding. The kernels' operating models are in prefill_attention.cuh.

template<class T>
static T* DevicePointer(int64_t address)
{
	return reinterpret_cast<T*>(address);
}

// Forward kernels of a launch, each with a count (_attention_plan and its constants, in the Python above).
enum class AttentionKind : i32
{
	Causal = 0,     // AttentionCausalKernel, count = key splits (+ the merge when count > 1)
	Sliding = 1,      // AttentionSlidingKernel<1>, count = persistent CTAs
	SlidingSplit = 2, // AttentionSlidingKernel<2>, count = units in 2-CTA clusters
};

// grid T x 128: q/k RMSNorm (+ RoPE on sliding layers: rope), e4m3 q and k/v cache rows (k / v divided by their scales when
// kv_scale != 1: scaled). positions / cache_rows: int64 [T].
void qk_prep(int64_t qkv, int64_t positions, int64_t cache_rows, int64_t inv_freq, int64_t q_rows, int64_t k_cache, int64_t v_cache,
	int64_t k_scale, int64_t v_scale, int64_t tokens, bool rope, bool scaled, int64_t stream)
{
	using namespace prefill;
	void (*kernel)(const __nv_bfloat16*, const i64*, const i64*, const f32*, u8*, u8*, u8*, const f32*, const f32*, QkPrepTrace) =
		rope ? (scaled ? QkPrepKernel<true, true> : QkPrepKernel<true, false>)
			 : (scaled ? QkPrepKernel<false, true> : QkPrepKernel<false, false>);
	OKC_CUDA_CHECK(okc::Launch(kernel,
		okc::LaunchSpec{ dim3(static_cast<i32>(tokens)), dim3(128), 0, reinterpret_cast<cudaStream_t>(stream), true },
		DevicePointer<const __nv_bfloat16>(qkv), DevicePointer<const i64>(positions), DevicePointer<const i64>(cache_rows),
		DevicePointer<const f32>(inv_freq), DevicePointer<u8>(q_rows), DevicePointer<u8>(k_cache), DevicePointer<u8>(v_cache),
		DevicePointer<const f32>(k_scale), DevicePointer<const f32>(v_scale), QkPrepTrace{}));
}

// K/V staging (into k_tiles / v_tiles), then the forward kernel [+ merge], all chained by PDL on `stream`. partials: [splits,
// batch * q_len, 16, 66] fp32 for the launches with a merge (0 otherwise).
void attention(int64_t k_cache, int64_t v_cache, int64_t page_table, int64_t max_pages, int64_t page_size, int64_t seq_lens,
	int64_t batch, int64_t q_rows, int64_t qkv, int64_t k_tiles, int64_t v_tiles, int64_t out, int64_t partials, int64_t q_len,
	int64_t window, int64_t key_tiles, double log2_scale, double v_scale, int64_t kind, int64_t count, int64_t stream)
{
	using namespace prefill::attention;
	const cudaStream_t launch_stream = reinterpret_cast<cudaStream_t>(stream);
	const i32 batch_size = static_cast<i32>(batch);
	const i32 query_len = static_cast<i32>(q_len);
	const i32 tiles = static_cast<i32>(key_tiles);
	const i32 launch_count = static_cast<i32>(count);
	const f32 softmax_scale = static_cast<f32>(log2_scale);
	const f32 value_scale = static_cast<f32>(v_scale);
	const __nv_bfloat16* gate_source = DevicePointer<const __nv_bfloat16>(qkv);
	__nv_bfloat16* output = DevicePointer<__nv_bfloat16>(out);
	f32* split_partials = DevicePointer<f32>(partials);
	const u8* key_cache = DevicePointer<const u8>(k_cache);
	const u8* value_cache = DevicePointer<const u8>(v_cache);
	const i32* pages = DevicePointer<const i32>(page_table);
	const i32* lengths = DevicePointer<const i32>(seq_lens);
	u8* key_tile_data = DevicePointer<u8>(k_tiles);
	u8* value_tile_data = DevicePointer<u8>(v_tiles);

	// long contexts: both heads of a whole tile per block (full cache rows, one page-table read per key); few
	// tiles (short sliding windows): one head and half a tile per block. 264 is twice the H200's 132 SMs.
	if (tiles * batch_size >= 264)
	{
		OKC_CUDA_CHECK(
			okc::Launch(KvStageTileKernel, okc::LaunchSpec{ dim3(tiles, 1, batch_size), dim3(256), 0, launch_stream, true },
				key_cache, value_cache, pages, static_cast<i32>(max_pages), static_cast<i32>(page_size), lengths, query_len,
				static_cast<i32>(window), tiles, key_tile_data, value_tile_data, StageTrace{}));
	}
	else
	{
		OKC_CUDA_CHECK(
			okc::Launch(KvStageHalfTileKernel, okc::LaunchSpec{ dim3(2 * tiles, 2, batch_size), dim3(256), 0, launch_stream, true },
				key_cache, value_cache, pages, static_cast<i32>(max_pages), static_cast<i32>(page_size), lengths, query_len,
				static_cast<i32>(window), tiles, key_tile_data, value_tile_data, StageTrace{}));
	}

	const i32 query_blocks = (query_len + QUERY_BLOCK_TOKENS - 1) / QUERY_BLOCK_TOKENS;
	const i32 tokens = batch_size * query_len;
	AttentionArgs args{ DevicePointer<const u8>(q_rows), key_tile_data, value_tile_data, lengths, gate_source, output, query_len,
		static_cast<i32>(window), tiles, query_blocks, softmax_scale, value_scale, 1, nullptr, 0, batch_size, ForwardTrace{} };
	const AttentionKind attention_kind = static_cast<AttentionKind>(kind);
	if (attention_kind == AttentionKind::SlidingSplit)
	{
		// one unit (item, key half) per CTA: 2 x (query blocks x batch x 2 kv heads)
		OKC_CUDA_CHECK(okc::Launch<AttentionSlidingKernel<2>>(
			okc::LaunchSpec{ dim3(launch_count), dim3(THREADS), SMEM_SLIDING_SPLIT, launch_stream, true, 2 }, args));
	}
	else if (attention_kind == AttentionKind::Sliding)
	{
		OKC_CUDA_CHECK(okc::Launch<AttentionSlidingKernel<1>>(
			okc::LaunchSpec{ dim3(launch_count), dim3(THREADS), SMEM_SLIDING, launch_stream, true }, args));
	}
	else
	{
		args.splits = launch_count;
		args.partials = launch_count > 1 ? split_partials : nullptr;
		OKC_CUDA_CHECK(okc::Launch<AttentionCausalKernel>(
			okc::LaunchSpec{ dim3(query_blocks, 2 * launch_count, batch_size), dim3(THREADS), SMEM_FULL, launch_stream, true },
			args));
		if (launch_count > 1)
		{
			OKC_CUDA_CHECK(okc::Launch(AttentionMergeKernel,
				okc::LaunchSpec{ dim3((tokens * (16 / MERGE_ROWS) + 7) / 8), dim3(256), 0, launch_stream, true },
				static_cast<const f32*>(split_partials), launch_count, tokens, gate_source, output, softmax_scale, value_scale,
				MergeTrace{}));
		}
	}
}

'''
)
_ATTENTION_BINDING = r'''// prefill_attention_binding.cpp
// Python bindings of the attention extension: the entry points of prefill_attention_binding.cu. Device pointers and the stream are ints.

#include <pybind11/pybind11.h>

#include <cstdint>

void qk_prep(int64_t qkv, int64_t positions, int64_t cache_rows, int64_t inv_freq, int64_t q_rows, int64_t k_cache, int64_t v_cache,
	int64_t k_scale, int64_t v_scale, int64_t tokens, bool rope, bool scaled, int64_t stream);
void attention(int64_t k_cache, int64_t v_cache, int64_t page_table, int64_t max_pages, int64_t page_size, int64_t seq_lens,
	int64_t batch, int64_t q_rows, int64_t qkv, int64_t k_tiles, int64_t v_tiles, int64_t out, int64_t partials, int64_t q_len,
	int64_t window, int64_t key_tiles, double log2_scale, double v_scale, int64_t kind, int64_t count, int64_t stream);

'''
_WGMMA_GEMM_SOURCE = (
    r'''#include <cstdint>
#include <cuda_runtime.h>
'''
    + _CORE_TYPES_H
    + _CORE_FATAL_H
    + r'''#include <cuda.h>
#include <cuda_bf16.h>
'''
    + _CORE_CONVERT_CUH
    + r'''#include <cuda.h>
'''
    + _CORE_COPY_CUH
    + _CORE_LAUNCH_H
    + _CORE_SMEM_CUH
    + _CORE_MBARRIER_CUH
    + _CORE_MEMORY_CUH
    + _CORE_MMA_CUH
    + r'''// core/spin.cuh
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

	// Ring wait that traps instead of hanging the stream.
	__device__ __forceinline__ void MbarWaitOrTrap(u32 barrier, u32 parity)
	{
		u32 polls = 0;
		while (!MbarTryWait(barrier, parity))
		{
			SpinCheck(polls);
		}
	}
}

#include <cudaTypedefs.h>
// core/tensor_map.h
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
}

'''
    + _CORE_WARP_CUH
    + _CORE_WGMMA_CUH
    + _CORE_WGMMA_OPS_CUH
    + _CORE_TRACE_HANDLE_CUH
    + _PREFILL_DEVICE_CUH
    + r'''// prefill_wgmma_gemm.cuh
// prefill::wgmma_gemm: the o / unpooler GEMMs at exactly T = 753 / 3012 (any other T
// runs torch.mm or a pinned cuBLASLt algorithm), dense BF16 GEMMs hard-coded per shape,
// on TMA + SS wgmma (both operands in shared memory) with a bf16 TMA-store epilogue
// and PDL (programmatic dependent launch).
//
//   out[t][f] = sum_k x[t][k] * W[f][k]      x [TOKENS][K] bf16 (activations), W [FEATURES][K] bf16 (weights)
//
// Operating model of PrefillWgmmaGemmKernel<Config> (every number is a compile-time constant of the Config):
//   * swapped operands: the weight rows are the wgmma M side (A, 64 rows per warpgroup) and the tokens the N side
//     (B, TILE_TOKENS tokens per tile), both K-major in shared memory with the 128-byte swizzle. A tile is 128 features x TILE_TOKENS
//     tokens; a Config's TOKENS is covered with TILE_TOKENS a multiple of 8 (TMA zero-fills the rows past TOKENS on load and
//     clips them on store), so wave quantization (rounds of GRID tiles) is chosen per shape through TILE_TOKENS and the grid.
//   * grid GRID persistent CTAs, 384 threads: warpgroups 0 and 1 consume (each owns 64 of the tile's 128 feature rows,
//     ACC_COUNT = TILE_TOKENS / 2 fp32 accumulators per thread, setmaxnreg 232), warpgroup 2 produces (one lane of warp 8 issues
//     the TMA loads, setmaxnreg 40; the other producer warps exit at once).
//   * work split: TILES = FEATURE_TILES x TOKEN_TILES tiles dealt round-robin to the GRID CTAs (CTA c: tiles c,
//     c + GRID, ...) in banded raster order (Config::TileCoords); every tile runs its whole K in one CTA, so tiles
//     never exchange partials.
//   * ring: STAGES slots of (A 16 KB + B TILE_TOKENS x 128 B). full[s]: count 1 + expect_tx; empty[s]: count 8 (lane 0 of
//     each consumer warp arrives after wgmma.wait_group has retired the block). Per k-block a consumer warpgroup
//     issues 4 wgmma (k16 steps: +32 B on both descriptors), commits, waits until 1 group is pending and releases the
//     PREVIOUS block's slot (its wgmmas are retired); the last block of a segment is released after wait_group 0.
//   * PDL: the producer issues the weight boxes of its first min(STAGES, K_BLOCKS) blocks BEFORE griddepcontrol.wait
//     (weights never depend on the predecessor), then waits, then issues their x boxes and continues. The kernel never
//     triggers its successor early (it launches at completion): an early trigger let a many-CTA row kernel after the
//     GEMM take the SMs the next GEMM needed, and the layer ran slower.
//   * epilogue (StoreBf16): per consumer warpgroup, a private staging region of STAGING_BYTES (1024-aligned) and the
//     warpgroup's named barrier (id 1 + warpgroup); the bf16 transpose goes through it (stmatrix.trans,
//     conflict-free) and one TMA store per warpgroup follows; the next tile's epilogue first waits for that store's
//     smem reads, so the store overlaps the next tile's main loop.
// Invariants: ring slots are released only after the wgmmas reading them retired; the staging
// regions are outside the ring; every mbarrier wait is bounded (ptx::SpinCheck: a trap after 2^24 failed probes,
// never a hang).

namespace prefill::wgmma_gemm
{
	// trace parameter size
	constexpr i32 TRACE_LANES = 3; // producer (warp 8 lane 0), consumer warpgroups 0 and 1 (warp 0 lane 0 of each)
	using GemmTrace = okc::TraceHandle<TRACE_LANES>;

	constexpr i32 TILE_FEATURES = 128; // features per tile (2 consumer warpgroups x 64 rows)
	constexpr i32 BLOCK_K = 64;      // k per block: one 128-byte swizzle row of bf16
	constexpr i32 THREADS = 384;
	constexpr i32 PRODUCER_WARP = 8;
	constexpr i32 A_BYTES = TILE_FEATURES * BLOCK_K * 2;
	constexpr i32 HALF_A_BYTES = A_BYTES / 2;

	// Where the accumulator values of one consumer thread sit (m64nNk16 fp32 fragment): register 4 j + h (h < 2) is
	// feature row 16 warp + lane / 4, token 8 j + 2 (lane % 4) + h; registers 4 j + 2 + h are feature row + 8.
	struct Fragment
	{
		i32 warp; // warp in the warpgroup
		i32 lane;
	};

	// bf16 transpose of a warpgroup's 64 x TILE_TOKENS accumulators into [TILE_TOKENS tokens][64 features] (128-byte rows, 128B
	// swizzle: chunk c of row r at c ^ (r % 8)), stmatrix.trans: conflict-free.
	template<i32 TILE_TOKENS>
	__device__ __forceinline__ void StageBf16(f32 (&acc)[TILE_TOKENS / 2], Fragment fragment, u32 staging)
	{
		const i32 octet = fragment.lane >> 3;
		const i32 octet_row = fragment.lane & 7;
#pragma unroll
		for (i32 j = 0; j + 1 < TILE_TOKENS / 8; j += 2)
		{
			const i32 row = 8 * (j + (octet >> 1)) + octet_row;
			const i32 chunk = 2 * fragment.warp + (octet & 1);
			const u32 address = staging + row * 128 + ((chunk ^ octet_row) << 4);
			ptx::StMatrixX4Trans(address, ptx::PackBf16(acc[4 * j], acc[4 * j + 1]), ptx::PackBf16(acc[4 * j + 2], acc[4 * j + 3]),
				ptx::PackBf16(acc[4 * j + 4], acc[4 * j + 5]), ptx::PackBf16(acc[4 * j + 6], acc[4 * j + 7]));
		}
		if constexpr ((TILE_TOKENS / 8) % 2 == 1)
		{
			constexpr i32 LAST_GROUP = TILE_TOKENS / 8 - 1;
			const i32 row = 8 * LAST_GROUP + octet_row;
			const i32 chunk = 2 * fragment.warp + (octet & 1);
			const u32 address = staging + row * 128 + ((chunk ^ octet_row) << 4);
			ptx::StMatrixX2Trans(address, ptx::PackBf16(acc[4 * LAST_GROUP], acc[4 * LAST_GROUP + 1]), ptx::PackBf16(acc[4 * LAST_GROUP + 2], acc[4 * LAST_GROUP + 3]));
		}
	}

	// Epilogue, per consumer warpgroup: bf16 transpose through its private staging region (1024-aligned shared address,
	// named barrier `barrier` over its 128 threads), then one TMA store of the 64 features x TILE_TOKENS tokens box at (first_feature,
	// first_token) through out_map ({64 features, TILE_TOKENS tokens}, 128B swizzle). The previous tile's store must have read the
	// staging region first, so each store overlaps the next tile's main loop.
	template<i32 TILE_TOKENS>
	__device__ __forceinline__ void StoreBf16(
		const CUtensorMap* out_map, f32 (&acc)[TILE_TOKENS / 2], Fragment fragment, i32 first_feature, i32 first_token, u32 staging, i32 barrier)
	{
		const bool leader = fragment.warp == 0 && fragment.lane == 0;
		if (leader)
		{
			ptx::BulkWaitRead<0>();
		}
		ptx::NamedBarrierSync(barrier, 128);
		StageBf16<TILE_TOKENS>(acc, fragment, staging);
		ptx::FenceProxyAsync();
		ptx::NamedBarrierSync(barrier, 128);
		if (leader)
		{
			ptx::TmaStore2d(out_map, staging, first_feature, first_token);
			ptx::BulkCommit();
		}
	}

	// Configuration of one hard-coded GEMM: TILES = FEATURE_TILES x TOKEN_TILES tiles of 128 features x TILE_TOKENS tokens,
	// dealt round-robin to GRID persistent CTAs (CTA c: tiles c, c + GRID, ...). Tile order (rasterization): bands of
	// BAND token tiles; inside a band, token tiles fastest, then feature tiles. A wave of GRID tiles then touches about
	// GRID / BAND weight tiles and BAND x tiles, which bounds the DRAM re-reads of both operands when they do not fit
	// in L2; BAND = TOKEN_TILES (the default) is plain token-fastest order.
	template<i32 TOKEN_COUNT, i32 FEATURE_COUNT, i32 K_COUNT, i32 TILE_TOKEN_COUNT, i32 STAGE_COUNT, i32 CTA_COUNT, i32 BAND_TILES = 0>
	struct Config
	{
		static constexpr i32 TOKENS = TOKEN_COUNT;
		static constexpr i32 FEATURES = FEATURE_COUNT;
		static constexpr i32 K = K_COUNT;
		static constexpr i32 TILE_TOKENS = TILE_TOKEN_COUNT;
		static constexpr i32 STAGES = STAGE_COUNT;
		static constexpr i32 GRID = CTA_COUNT;

		static constexpr i32 K_BLOCKS = K / BLOCK_K;
		static constexpr i32 FEATURE_TILES = FEATURES / TILE_FEATURES;
		static constexpr i32 TOKEN_TILES = (TOKENS + TILE_TOKENS - 1) / TILE_TOKENS;
		static constexpr i32 TILES = FEATURE_TILES * TOKEN_TILES;
		static constexpr i32 BAND = BAND_TILES > 0 && BAND_TILES < TOKEN_TILES ? BAND_TILES : TOKEN_TILES;
		static constexpr i32 ACC_COUNT = TILE_TOKENS / 2;
		static constexpr i32 B_BYTES = TILE_TOKENS * BLOCK_K * 2;
		static constexpr i32 STAGE_BYTES = A_BYTES + B_BYTES;
		static constexpr i32 STAGING_BYTES = (TILE_TOKENS * 128 + 1023) / 1024 * 1024; // bf16 [TILE_TOKENS tokens][64 features]
		static constexpr i32 STAGING_OFFSET = STAGES * STAGE_BYTES;
		static constexpr i32 BARRIER_OFFSET = STAGING_OFFSET + 2 * STAGING_BYTES;
		static constexpr i32 SMEM_BYTES = BARRIER_OFFSET + 2 * STAGES * 8 + 1024; // + 1024: runtime alignment of the base

		static_assert(K % BLOCK_K == 0, "K must be whole 64-k blocks");
		static_assert(FEATURES % TILE_FEATURES == 0, "FEATURES must be whole 128-row tiles");
		static_assert(TILE_TOKENS % 8 == 0 && TILE_TOKENS >= 16 && TILE_TOKENS <= 256, "TILE_TOKENS: multiple of 8 in [16, 256]");
		static_assert(SMEM_BYTES <= 232448, "shared memory");
		static_assert(GRID <= 132 && GRID <= TILES, "one CTA per SM, each with at least one tile");

		// tile index -> (feature tile, token tile)
		__device__ __forceinline__ static void TileCoords(i32 tile, i32& feature_tile, i32& token_tile)
		{
			const i32 band = tile / (FEATURE_TILES * BAND);
			const i32 local = tile - band * (FEATURE_TILES * BAND);
			const i32 width = TOKEN_TILES - band * BAND < BAND ? TOKEN_TILES - band * BAND : BAND;
			feature_tile = local / width;
			token_tile = band * BAND + (local - feature_tile * width);
		}
	};

	struct Params
	{
		CUtensorMap weights_map;   // W [FEATURES][K] bf16, box {64, 128}, 128B swizzle
		CUtensorMap x_map;   // x [TOKENS][K] bf16, box {64, TILE_TOKENS}, 128B swizzle
		CUtensorMap out_map; // out [TOKENS][FEATURES] bf16, box {64, TILE_TOKENS}, 128B swizzle
	};

	template<class Shape>
	__global__ __launch_bounds__(THREADS, 1) void PrefillWgmmaGemmKernel(const __grid_constant__ Params params, GemmTrace trace)
	{
		extern __shared__ u8 smem_raw[];
		const u32 smem_base = (ptx::SharedAddress(smem_raw) + 1023) & ~1023u;
		const u32 ring = smem_base;
		const u32 full_barriers = smem_base + Shape::BARRIER_OFFSET;
		const u32 empty_barriers = full_barriers + Shape::STAGES * 8;
		const i32 thread = threadIdx.x;
		const i32 warp = thread >> 5;
		const i32 lane = thread & 31;
		// work list: tiles blockIdx.x, + GRID, ...
		const i32 first_tile = static_cast<i32>(blockIdx.x);

		if (thread == 0)
		{
			for (i32 stage = 0; stage < Shape::STAGES; ++stage)
			{
				ptx::MbarInit(full_barriers + 8 * stage, 1);
				ptx::MbarInit(empty_barriers + 8 * stage, 8);
			}
			ptx::FenceMbarrierInit();
		}
		if (warp == PRODUCER_WARP && lane == 0)
		{
			ptx::PrefetchTensorMapFenced(&params.weights_map);
			ptx::PrefetchTensorMapFenced(&params.x_map);
		}
		__syncthreads();

		if (warp >= PRODUCER_WARP)
		{
			ptx::SetMaxNRegDec<40>();
			if (warp != PRODUCER_WARP || lane != 0)
			{
				return;
			}
			// producer: one lane walks the CTA's tiles and k-blocks; the weight boxes of the first tile's first
			// min(STAGES, K_BLOCKS) blocks go out before the PDL wait (weights never depend on the predecessor)
			i32 first_feature_tile;
			i32 first_token_tile;
			Shape::TileCoords(first_tile, first_feature_tile, first_token_tile);
			constexpr i32 EARLY_STAGES = Shape::K_BLOCKS < Shape::STAGES ? Shape::K_BLOCKS : Shape::STAGES;
#pragma unroll 1
			for (i32 stage = 0; stage < EARLY_STAGES; ++stage)
			{
				ptx::MbarArriveExpectTx(full_barriers + 8 * stage, Shape::STAGE_BYTES);
				ptx::TmaLoad2d(ring + stage * Shape::STAGE_BYTES, &params.weights_map, full_barriers + 8 * stage, stage * BLOCK_K, first_feature_tile * TILE_FEATURES);
			}
			ptx::PdlWait();
#pragma unroll 1
			for (i32 stage = 0; stage < EARLY_STAGES; ++stage)
			{
				ptx::TmaLoad2d(ring + stage * Shape::STAGE_BYTES + A_BYTES, &params.x_map, full_barriers + 8 * stage, stage * BLOCK_K, first_token_tile * Shape::TILE_TOKENS);
			}
			i32 slot = EARLY_STAGES % Shape::STAGES;
			u32 parity = 0; // of the empty barrier's phase being waited for in the current round of slot reuse
			i32 skip = EARLY_STAGES;
#pragma unroll 1
			for (i32 tile = first_tile; tile < Shape::TILES; tile += Shape::GRID)
			{
				i32 feature_tile;
				i32 token_tile;
				Shape::TileCoords(tile, feature_tile, token_tile);
#pragma unroll 1
				for (i32 k_block = skip; k_block < Shape::K_BLOCKS; ++k_block)
				{
					ptx::MbarWaitOrTrap(empty_barriers + 8 * slot, parity);
					const u32 stage = ring + slot * Shape::STAGE_BYTES;
					ptx::MbarArriveExpectTx(full_barriers + 8 * slot, Shape::STAGE_BYTES);
					ptx::TmaLoad2d(stage, &params.weights_map, full_barriers + 8 * slot, k_block * BLOCK_K, feature_tile * TILE_FEATURES);
					ptx::TmaLoad2d(stage + A_BYTES, &params.x_map, full_barriers + 8 * slot, k_block * BLOCK_K, token_tile * Shape::TILE_TOKENS);
					if (++slot == Shape::STAGES)
					{
						slot = 0;
						parity ^= 1;
					}
				}
				skip = 0;
			}
			return;
		}

		// consumers
		ptx::SetMaxNRegInc<232>();
		const i32 warpgroup = warp >> 2;
		const Fragment fragment{ warp & 3, lane };
		const i32 group_thread = thread & 127;
		const u32 staging = smem_base + Shape::STAGING_OFFSET + warpgroup * Shape::STAGING_BYTES;
		f32 acc[Shape::ACC_COUNT];
		i32 slot = 0;
		u32 parity = 0;
#pragma unroll 1
		for (i32 tile = first_tile; tile < Shape::TILES; tile += Shape::GRID)
		{
			i32 feature_tile;
			i32 token_tile;
			Shape::TileCoords(tile, feature_tile, token_tile);
			i32 previous = 0;
#pragma unroll 1
			for (i32 k_block = 0; k_block < Shape::K_BLOCKS; ++k_block)
			{
				ptx::MbarWaitOrTrap(full_barriers + 8 * slot, parity);
				const u32 stage = ring + slot * Shape::STAGE_BYTES;
				const u64 desc_a = DescSwizzle128(stage + warpgroup * HALF_A_BYTES);
				const u64 desc_b = DescSwizzle128(stage + A_BYTES);
				ptx::WgmmaFence();
#pragma unroll
				for (i32 k = 0; k < BLOCK_K / 16; ++k)
				{
					ptx::WgmmaBf16SsScaled<Shape::TILE_TOKENS>(acc, desc_a + 2 * k, desc_b + 2 * k, (k_block | k) != 0);
				}
				ptx::WgmmaCommit();
				ptx::WgmmaWait<1>();
				if (k_block > 0 && lane == 0)
				{
					ptx::MbarArrive(empty_barriers + 8 * previous);
				}
				previous = slot;
				if (++slot == Shape::STAGES)
				{
					slot = 0;
					parity ^= 1;
				}
			}
			ptx::WgmmaWait<0>();
			if (lane == 0)
			{
				ptx::MbarArrive(empty_barriers + 8 * previous);
			}
			StoreBf16<Shape::TILE_TOKENS>(&params.out_map, acc, fragment, feature_tile * TILE_FEATURES + 64 * warpgroup, token_tile * Shape::TILE_TOKENS, staging, 1 + warpgroup);
		}
		if (group_thread == 0)
		{
			ptx::BulkWait<0>();
		}
	}

	// Host side: enqueues one GEMM. The three tensor maps (row-major bf16 [rows][cols], 128B swizzle: weights
	// [FEATURES][K], x [TOKENS][K], out [TOKENS][FEATURES]) are encoded here for these buffers (inside a capture they
	// become kernel parameters of the graph node); PDL launch, the kernel waits for its predecessor before its first x
	// load.
	template<class Shape>
	cudaError_t Run(const void* weights, const void* x, void* out, cudaStream_t stream, GemmTrace trace = {})
	{
		const Params params{ okc::EncodeBf16Sw128(weights, Shape::FEATURES, Shape::K, TILE_FEATURES), okc::EncodeBf16Sw128(x, Shape::TOKENS, Shape::K, Shape::TILE_TOKENS),
			okc::EncodeBf16Sw128(out, Shape::TOKENS, Shape::FEATURES, Shape::TILE_TOKENS) };
		return okc::Launch<PrefillWgmmaGemmKernel<Shape>>(
			okc::LaunchSpec{ dim3(Shape::GRID), dim3(THREADS), Shape::SMEM_BYTES, stream, true }, params, trace);
	}
}

namespace prefill::wgmma_gemm
{
	// The prefill layer's o-projection [T, 1024] x [8192, 1024]^T and unpooler [T, 4096] x [8192, 4096]^T (bf16 out)
	// at T = 753 / 3012. TILE_TOKENS is picked by timing at each shape. The one constraint is no fractional last wave:
	// 192 at T = 753 is 4 x 64 tiles, 2 waves of 128; at T = 3012, 192 is 16 x 64 tiles, 8 waves, and 168 is 18 x 64
	// tiles, 9 waves. Small TILE_TOKENS is limited by shared-memory operand reads.
	template<i32 TOKENS>
	struct Shapes;

	template<>
	struct Shapes<753>
	{
		using OProjection = Config<753, 8192, 1024, 192, 4, 128>;
		using Unpooler = Config<753, 8192, 4096, 192, 4, 128>;
	};

	template<>
	struct Shapes<3012>
	{
		using OProjection = Config<3012, 8192, 1024, 168, 4, 128>;
		using Unpooler = Config<3012, 8192, 4096, 192, 4, 128, 8>;
	};
}

// prefill_wgmma_gemm_binding.cu
// Torch-free entry point of the dense-GEMM extension: the TMA + wgmma o / unpooler
// GEMMs at T = 753 / 3012 (prefill_wgmma_gemm.cuh). Everything else runs on cuBLASLt
// (gemm/cublaslt_pinned_binding.cpp) or torch.mm. Device pointers and the stream are
// ints; prefill_wgmma_gemm_declarations.cpp declares the function for the binding.

// x [T, K] @ w[8192, K]^T -> out [T, 8192] bf16 with the per-shape configuration: which 0 = o (K 1024), 1 = unpooler
// (K 4096); T = 753 or 3012 only (the caller checks the shapes and otherwise uses cuBLASLt or torch.mm).
void wgmma_gemm(int64_t x, int64_t weights, int64_t out, int64_t tokens, int64_t which, int64_t stream)
{
	using namespace prefill::wgmma_gemm;
	const void* x_ptr = reinterpret_cast<const void*>(x);
	const void* weights_ptr = reinterpret_cast<const void*>(weights);
	void* out_ptr = reinterpret_cast<void*>(out);
	cudaStream_t launch_stream = reinterpret_cast<cudaStream_t>(stream);
	if (tokens == 753)
	{
		OKC_CUDA_CHECK(
			which == 0 ? Run<Shapes<753>::OProjection>(weights_ptr, x_ptr, out_ptr, launch_stream) : Run<Shapes<753>::Unpooler>(weights_ptr, x_ptr, out_ptr, launch_stream));
	}
	else
	{
		OKC_CUDA_CHECK(
			which == 0 ? Run<Shapes<3012>::OProjection>(weights_ptr, x_ptr, out_ptr, launch_stream) : Run<Shapes<3012>::Unpooler>(weights_ptr, x_ptr, out_ptr, launch_stream));
	}
}

'''
)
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
// (this file only runs layout 0)
// The operation descriptor carries only TRANSA / TRANSB (FAST_ACCUM 0 and the default epilogue are the library's
// defaults); the preference of a heuristic query only MAX_WORKSPACE_BYTES.
//
// Where an algorithm comes from:
//   Heuristic            cublasLtMatmulAlgoGetHeuristic's list, for a caller that picks an entry by its ConfigOf fields
//                        (no cublasLtMatmulAlgoCheck runs on it here)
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

	// The configuration of an algorithm: fields[0] = algorithm id, fields[1..8] = CUBLASLT_ALGO_CONFIG_* attributes
	// 1..8 {tile, split-K, reduction scheme, CTA swizzle, custom option, stages, inner shape, cluster shape}.
	static inline void ConfigOf(const cublasLtMatmulAlgo_t& algorithm, i64* fields)
	{
		for (i32 attribute = 0; attribute < CONFIG_FIELDS; ++attribute)
		{
			u64 written = 0;
			const cublasLtMatmulAlgoConfigAttributes_t attribute_id = static_cast<cublasLtMatmulAlgoConfigAttributes_t>(attribute);
			if (attribute >= 7)
			{
				u16 value = 0;
				cublasLtMatmulAlgoConfigGetAttribute(&algorithm, attribute_id, &value, sizeof(value), &written);
				fields[attribute] = value;
			}
			else
			{
				u32 value = 0;
				cublasLtMatmulAlgoConfigGetAttribute(&algorithm, attribute_id, &value, sizeof(value), &written);
				fields[attribute] = value;
			}
		}
	}

	// cublasLtMatmulAlgoGetHeuristic's list (at most max_algos entries) for these descriptors with a workspace of
	// workspace_bytes; returns the entry count (0 on failure).
	static inline i32 Heuristic(
		const Descriptors& descriptors, u64 workspace_bytes, i32 max_algos, cublasLtMatmulHeuristicResult_t* results)
	{
		cublasLtMatmulPreference_t preference = nullptr;
		if (!descriptors.Ok() || cublasLtMatmulPreferenceCreate(&preference) != CUBLAS_STATUS_SUCCESS)
		{
			return 0;
		}

		i32 count = 0;
		if (cublasLtMatmulPreferenceSetAttribute(
				preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace_bytes, sizeof(workspace_bytes))
				!= CUBLAS_STATUS_SUCCESS
			|| cublasLtMatmulAlgoGetHeuristic(
				   Handle(), descriptors.Operation(), descriptors.ALayout(), descriptors.BLayout(), descriptors.CLayout(), descriptors.CLayout(), preference, max_algos, results, &count)
				!= CUBLAS_STATUS_SUCCESS)
		{
			count = 0;
		}

		cublasLtMatmulPreferenceDestroy(preference);
		return count;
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
//   cublaslt_heuristic(layout, m, n, k, f32, workspace_bytes, max_algos) -> per heuristic entry [8 words, workspace bytes,
//       algorithm id, tile, split-K, reduction, swizzle, custom, stages, inner shape, cluster shape]
//   cublaslt_run(layout, m, n, k, f32, words[8], x, w, out, workspace, workspace_bytes, stream) -> cublasStatus_t (0 = ok)

std::vector<std::vector<int64_t>> cublaslt_heuristic(
	int64_t layout, int64_t tokens, int64_t output_rows, int64_t k, bool f32_out, int64_t workspace_bytes, int64_t max_algos)
{
	const okc::cublaslt::Descriptors descriptors{ static_cast<i32>(layout), tokens, output_rows, k, f32_out };
	std::vector<cublasLtMatmulHeuristicResult_t> results(static_cast<size_t>(max_algos));
	const i32 count = okc::cublaslt::Heuristic(descriptors, static_cast<u64>(workspace_bytes), static_cast<i32>(max_algos), results.data());
	std::vector<std::vector<int64_t>> rows;
	for (i32 i = 0; i < count; ++i)
	{
		std::vector<int64_t> row(9 + okc::cublaslt::CONFIG_FIELDS);
		okc::cublaslt::ToWords(results[i].algo, row.data());
		row[8] = static_cast<int64_t>(results[i].workspaceSize);
		okc::cublaslt::ConfigOf(results[i].algo, row.data() + 9);
		rows.push_back(row);
	}

	return rows;
}

int64_t cublaslt_run(int64_t layout, int64_t tokens, int64_t output_rows, int64_t k, bool f32_out, const std::vector<int64_t>& words, int64_t x, int64_t weights,
	int64_t out, int64_t workspace, int64_t workspace_bytes, int64_t stream)
{
	const okc::cublaslt::Descriptors descriptors{ static_cast<i32>(layout), tokens, output_rows, k, f32_out };
	return static_cast<int64_t>(okc::cublaslt::Run(descriptors, okc::cublaslt::FromWords(words.data()), reinterpret_cast<const void*>(x),
		reinterpret_cast<const void*>(weights), reinterpret_cast<void*>(out), reinterpret_cast<void*>(workspace),
		static_cast<u64>(workspace_bytes), reinterpret_cast<cudaStream_t>(stream)));
}

// prefill_wgmma_gemm_declarations.cpp
// Host side of the dense-GEMM extension, after gemm/cublaslt_pinned_binding.cpp (the cuBLASLt entry points
// cublaslt_heuristic / cublaslt_run): the o / unpooler GEMMs' entry point (prefill_wgmma_gemm_binding.cu) for the binding.

void wgmma_gemm(int64_t x, int64_t weights, int64_t out, int64_t tokens, int64_t which, int64_t stream);

'''
)


# Builds: every extension at import, concurrently, so prepare() never compiles.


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


_NVCC = ("-O3", _extension_SM90A, "-std=c++20", "--use_fast_math")


_EXT = _extension_build_all(
    "muse_prefill_layer",
    {
        "experts": lambda name: _extension_build(
            name,
            _EXPERTS_BINDING,
            _EXPERTS_SOURCE,
            ["expert_route", "expert_gather_plan", "expert_run", "boundary"],
            _NVCC,
            **_extension_TORCH_FREE,
        ),
        "attention": lambda name: _extension_build(
            name,
            _ATTENTION_BINDING,
            _ATTENTION_SOURCE,
            ["qk_prep", "attention"],
            _NVCC,
            **_extension_TORCH_FREE,
        ),
        # dense GEMMs: the cuBLASLt boundary (host code linked against cuBLASLt) + the o / unpooler GEMMs; no
        # torch headers in either translation unit
        "cublaslt_wgmma_gemm": lambda name: _extension_build(
            name,
            _CUBLASLT_SOURCE,
            _WGMMA_GEMM_SOURCE,
            ["cublaslt_heuristic", "cublaslt_run", "wgmma_gemm"],
            _NVCC,
            **_extension_CUBLASLT,
        ),
    },
)
#