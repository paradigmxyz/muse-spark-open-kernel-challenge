# okc: problem=muse_decode_layer
# CREDITS (outside sources; everything else in this file is this team's own code)
# - vjeux, https://github.com/vjeux/okc-2026 at commit f35a41e (f35a41ee1c13e316dabbf772830d47b23b453393), Apache License 2.0
#   (no NOTICE file in the repository). Used under Apache-2.0, adapted (modified):
#   * the one-kernel decode/verify attention "VJA" (section "VJA: the one-kernel attention", _VJ_CUDA_SRC / _VJ__plan /
#     _vja_attention), from muse_attention_decode.py: FP32 qkv rows, pre-wait K/V loads, PDL, plan rules and guards changed;
#   * the swapped-operand skinny GEMM sk2 with its lossless 12-bit tile-unit weight form (section "DK", _dk_SK2_SRC,
#     _dk_sk2_compress / _dk_sk2_stream / _dk_sk2_table), from muse_decode_layer.py (its bf16_proj part): FP32 output,
#     early PDL trigger option, our dispatch.
# - keell0renz, https://github.com/keell0renz/muse-open-kernel-challenge at commit 890809c
#   (890809cee421500b00126d084e81b338ef9181ab), Apache License 2.0 (its NOTICE: "Copyright 2026 team keell0renz
#   (Bohdan Agarkov)"). Used under Apache-2.0: the 8-token qkv configuration of sk2 in kernels/muse_decode_layer.py
#   ('qkv8_r176': 96 CTAs x 288 threads, 24 rows per CTA over the whole K, 6-stage ring), as the QSK instance in
#   section "DK" (configuration only; the sk2 kernel is vjeux's, above).
# - chenwainuo, https://github.com/chenwainuo/okc at commit 3d418e1 (muse_bf16_proj/submission.py), Apache License 2.0,
#   as ported in eat_proj v27 (internal; /data/shicao/okc/eat_proj commit ecb16bb). Used under Apache-2.0, adapted
#   (modified): the "rq" 12-bit RS-wgmma GEMM in section "RQX" (_RQX_SRC, _rqx_pack / _rqx_c12 / _rqx_unc12 /
#   _rqx_pack_nat, the escape cursor form of _rqx_cursors): one variant kept, stream-K grid, per-block exponent
#   window, FP32 reduce-add (BF16 reduce-add instances for VJA's qkv rows), PDL.
# - eat_proj v27 (internal; ecb16bb) "sx" engine (its skinny-GEMM role, new code there; its K-split zeroing /
#   counter / BF16 reduce-add scheme follows chenwainuo's rq above): adapted in section "SXQ" (one geometry,
#   PDL added) for the qkv projection above 128 tokens.
# - eat_gdecode (internal; /data/shicao/okc/eat_gdecode, a sibling team on this problem forked from this file's v131;
#   its v134, commit 98d7842): taken whole as the base of the v138 union: the lossless file compaction (its mk_shrink.py),
#   the 33..64-token px / rflag routing fix and moe_finalize_cl's warp-0 wait, pren_opt, bws_cm2, fin4_2t, sx2s (sx_k
#   pre-barrier weight stages, swizzled stmatrix epilogue), p8_nolids2, rq_mid, swd_fast3 (FP32 Cody-Waite RoPE, swd
#   shift / preload paths), q1_fastprol, flat8_clean_iso, rq_s16_unp / rq_s16_qo, rq_pool_re (router-early
#   cross-stage rqx with H3 rows) and vja_flat_tq_stsm; from its iteration 15 (work files, harvested before its own
#   promotion) and its v135: moe2_il2 (interleaved codes + scales at 1-2 tokens), pool_re_t2 (router-early pooler from 2
#   tokens), d1_w2_sk (stream-K w2 at 1-2 tokens), rqx_st5 (rqx 192/256-token instances with the epilogue staged over the
#   ring; unpooler / qkv / o dispatch) and wgmma16 (RS wgmma for the 16-route expert tiles); from its iteration 16:
#   pren_r3_sms (pre_expert_norm sub-CTAs scaled to the SM count at 3..8 tokens), and its v136: rqx_pool_hyb (BF16 pooler /
#   FP32 router columns at 65..192 tokens), rtn_v16 and vja_wsr_n8 (not its moe4_bf16y: intermittent check failures here).
# - eat_gdecode (internal) v137, as copied by the operator to ref_sibling/gdecode_v137_stack.py (Nov 2): vja_wsr1_full (few-sequence full-layer q_len-1 plans on a warp-specialized q_len-1 build) and d16_sk2_o_sw (o at 9..16 tokens on sk2 beside multi-wave swd / swa).
# - eat_gdecode (internal) v141, as copied by the operator to submitted/gdecode_v141_stack.py (Nov 3): its moe_bws producer
#   claim loop (both phases claim the next tile in the current tile's last ring round, no pre-loop claim or pre-decode).
# - eat_gdecode (internal) v139, as copied by the operator to ref_best/kernel_v139_stack.py (Nov 2; built on this file's
#   v168): rqx_hyb_st4 / rqx_k_st4 (4-stage rings with 16 KB BF16 reduce staging for the 192/256-token rqx instances),
#   m4_nospill_clean (moe4's consolidated shared control block), bws_u168_safe (moe_bws accumulators and counters sized
#   by the widest item), bnd_tpb2, dg5_tma (dg5's BF16 TMA-store epilogue) and xf_ep2 (the XF epilogue of moe_gemm's 2..8-token
#   items: the four K-warp partial sums reduced by two warps, one per 16-row m tile).
# - Nathen Fernandes, https://github.com/NathenFernandes/muse-bf16-proj (MIT), as used in eat_proj v27 (internal;
#   ecb16bb): idea and the cuBLASLt AlgoInit / AlgoConfigSetAttribute / AlgoCheck sequence of section "LT".
# - SGLang (https://github.com/sgl-project/sglang, Apache-2.0) and sgl-kernel's FA3 flash_attn_with_kvcache, and torch /
#   cuBLAS: called as installed libraries, not copied.
# - Ideas only (no code copied): DeepGEMM's sm90_bf16_gemm.cuh (deepseek-ai, MIT; as installed, sgl-deep-gemm 0.2.1) for
#   section UX's GEMM layout (TMA producer warp + consumer warpgroups, per-stage mbarriers, 128B-swizzled TMA-store
#   epilogue); CUTLASS's semaphore release/acquire idiom and canonical_warp_idx_sync (BSD-3-Clause),
#   FlashAttention-3's FP8 P rounding and intra-warpgroup QK / PV overlap, Marlin-style fragment-ordered weight
#   repacking.
"""One Muse Spark Open decoder layer (decode and speculative-verify steps) on one H200 under TP8/EP8.

Pipeline per call (own CUDA kernels built with load_inline, cuBLAS / FA3 where they are faster):
  qkv projection       up to 8 tokens, and beside swd / swa outside 17..32 tokens: weight-streaming stream-K GEMM
                       (dense.cu; FP32 out into the step's persistent FP32 buffer, zero at entry and restored by the
                       FFN boundary (FZ); without FZ this launch zeroes it), the >= 32 MB
                       weights in a lossless 12-bit form (exponent codes + escapes); otherwise up to 128 tokens
                       rqx (12-bit RS-wgmma stream-K; the FP32 K-split partials are summed by TMA reduce-add into an
                       FP32 output zeroed in-kernel, rounded to BF16 once by the consumer; lean instances at 9..32
                       tokens so the attention's PDL-early CTAs stay resident; BF16 rows for VJA at 96..128);
                       129..256 tokens sx (SXQ, or rqx up to 256 when sx underfills SMs); more tokens: cuBLASLt nvjet kernels with a cost-model tile ("LT";
                       not below a half-full last 64-token tile), else cuBLAS
  qkv_post             per-head QK RMSNorm, interleaved RoPE (sliding layers), FP8 query, FP8 K/V cache rows
  attention            single-token sliding decode steps with <= 15 MB of window KV: swd.cu (qkv_post + attention +
                       DSMEM cluster merge + gated norm in one kernel, one cluster per sequence, each CTA holding a
                       key range of both KV heads, the window's rows gathered before the PDL wait); other sliding
                       decode steps with <= 4.5 MB of window KV (q_len 2, or single-token where swd's clusters do not
                       fit) and sliding verify blocks above 128 tokens (qkv on sx / rqx / cuBLAS) that VJA does not take: swa.cu
                       (the same one-kernel form, one cluster per (sequence, KV head));
                       other decode (q_len <= 2) and verify blocks with <= 1.5 MB of KV: split-KV FP8 paged attention
                       (attn.cu: fp8 mma for QK^T, exact
                       f16 V for P.V) + split merge fused with the gated per-head output norm; of those, decode steps with
                       many keys per SM (_use_dec) on attn_dec (one persistent CTA per SM, a loader ring of gathers);
                       VJA (one kernel: QK norm, RoPE, FP8 query and cache rows, split-KV FP8 wgmma attention,
                       in-kernel merge, gated norm) for single-token sliding decode beyond swd's bound (a per-sequence
                       grid), full-layer single-token decode up to 512 sequences (one flat grid over all sequences' keys
                       beyond the few-sequence per-sequence grids below) and q_len-8
                       steps from 9 tokens (a per-request grid on sliding layers; on full layers one flat grid over all sequences'
                       keys from 96 tokens or from VJA_FLAT_MIN_KEYS cached keys, few long sequences per-request
                       from VJA_Q8_FEW_MIN_KEYS keys each), q_len 3..7 steps as one padded 8-token block (QS, from
                       VJA_QS_MIN_KEYS_* keys per sequence), and where few sequences span every SM (per-sequence
                       grids; full layers up to 2 x SMs / 64 (sequence, KV pair) units while each split chain stays
                       <= VJA_PSQ_TILES tiles, see _vja_perseq_full and _vja_use);
                       other verify blocks with many cache bytes: attn_vfy.cu (persistent wgmma FP8 attention + merge
                       fused with the gated norm); q_len 9..64: VJA in 8-token blocks (QB; on the per-sequence grids
                       of few sequences all blocks in one launch behind qkv_post's cache rows, QBC); other steps (and
                       KV pages that are not powers of two): FA3 (sgl_kernel) + norm_gate
                       attn_vfy precision (FA3's FP8 path): Q and K stay FP8 E4M3 (Q rounded once, as FA3);
                       S = Q K^T is accumulated in FP32 by the e4m3 wgmma; the online softmax runs in FP32
                       (x = s * k_scale * sm_scale * log2(e) - m), P = ex2.approx.f32(x) rounded to E4M3 by
                       cvt.rn.satfinite (as FA3 rounds P for its FP8 P.V); the row sums l are sums of the same
                       P bytes (ones row in the PV wgmma), so O / l is the exact weighted mean under those weights
  o projection         up to 8 tokens the stream-K GEMM, 9..16 (sk2 beside swd grids above 1.5 CTAs per SM) and 33..96 / 129..192 tokens rqx, 17..32 sk2; 97..128 and 193..256
                       tokens dg5 (wgmma, cluster K-split reduced through DSMEM, 128-token blocks or one 256-token
                       tile); else cuBLAS; residual_boundary
                       (post-norm, gated residual, pre-FFN norm; from 96 tokens bnd_rc, the post-attention stream kept
                       implicit)
  pooler + router      one GEMM with FP32 out (the router's FP32 weight as BF16 hi + lo rows): 1 token the
                       stream-K GEMM with the router rows first; 2..64 tokens rqx with the 4 router stages first in
                       every CTA and a release count after them (router-early: route_align starts during the pooler's
                       tail); 65..256 tokens rqx_kh (BF16 pooler + FP32 router); above LT / cuBLAS
  route_align          sigmoid, biased top 8, renormalized weights, each local route's slot, the expert work list;
                       at 3..8 tokens its launch also runs the pre-expert norm (extra CTAs per token, no
                       pre_expert_norm launch) (9..64 tokens: two tokens per CTA, started by the pooler's router-early
                       count; route_align_cl only above 16 tokens without that count; from 65 tokens route_norm_cap:
                       routing and the pre-expert norm in one kernel, capacity positions per expert)
  experts              NVFP4 W4A16 grouped GEMMs, weights repacked losslessly: 1 token moe_gemm_1t (both expert GEMMs in
                       one launch, one CTA per SM with three lane groups of 2-stage weight rings, w2 units waiting on
                       per-quarter w13 counts of their item,
                       the pre-expert norm folded into the w13 units, FP32 y for the folded finalize; moe2.cu's two
                       launches when a block scale is not normal or not a 6-bit code); 2 tokens moe_gemm_2t (the same one-launch lane-group
                       kernel, x rows = route_align's pre-expert-norm rows; moe2.cu (mma.sync, fragment-ordered
                       weights, TMA-bulk producer warp, silu fused) when a block scale is not normal or not a 6-bit code); 3..8 tokens moe_gemm_r3 and 9..64 tokens moe_bws (both expert GEMMs in one
                       launch, w2 units waiting on per-item w13 counters; pre_expert_norm kernel at 9..64
                       tokens and on the 2-token moe2.cu path); above moe4 (w13 and w2 in
                       one persistent wgmma launch at 2 CTAs per SM, W / mid tiles claimed by CTAs on SMs below a cost-model count and by CTA 0, narrow tiles by all,
                       each CTA in width-class order; its W build
                       adds 65..96-token items from 160 tokens; moe3 beyond its 256-item list); post-expert norm and
                       weighted sum in moe_finalize
  unpooler             up to 8 tokens this GPU's 1024-column slice on the stream-K GEMM (at 1..2 tokens folded with the
                       expert finalize: FX); 9..16 and 33..256 tokens rqx; 17..32 sk2; above 256 tokens with token tiles
                       >= 7/8 full UX (own SS-wgmma GEMM, cluster multicast, PDL), else LT / cuBLAS
  residual_boundary    post-FFN norm, gated residual, next layer's pre-attention norm
Dispatch depends only on shapes (token count, q_len, context bound from the page table, SM count) and on the
weights' statistics measured in prepare (the 12-bit form only where it is lossless within its escape budget; block scales as 6-bit codes in
the <= 16-token expert banks only where every E4M3 scale is a positive normal code 64..126, else every
1..64-token expert path takes its 8-bit-scale form). All
own kernels use programmatic dependent launch (loads of step inputs and of data written two or more kernels earlier
are issued before griddepcontrol.wait). All-reduces are the identity; the all-gather is the zero columns."""
from typing import TypedDict
import torch
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from torch.utils.cpp_extension import load_inline
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl

class Weights(TypedDict):
 qkv_gate: torch.Tensor # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
 o: torch.Tensor # bfloat16 [8192, 1024]
 attn_residual_gate: torch.Tensor # bfloat16 [8192], the post-attention residual gate's weight
 pre_ffn_norm: torch.Tensor # bfloat16 [8192] (applied as 1 + w)
 router: torch.Tensor # float32 [256, 8192]
 router_bias: torch.Tensor # float32 [256], added to the scores only to choose experts
 pooler: torch.Tensor # bfloat16 [4096, 8192]
 pre_expert_norm: torch.Tensor # bfloat16 [4096] (applied as 1 + w)
 w13: torch.Tensor # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
 w13_sf: torch.Tensor # float8_e4m3fn [32, 8192, 256]
 w13_gs: torch.Tensor # float32 [32]
 w2: torch.Tensor # uint8 [32, 4096, 2048]
 w2_sf: torch.Tensor # float8_e4m3fn [32, 4096, 256]
 w2_gs: torch.Tensor # float32 [32]
 post_expert_norm: torch.Tensor # bfloat16 [4096] (applied as 1 + w, before normalizing)
 unpooler: torch.Tensor # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
 post_ffn_norm: torch.Tensor # bfloat16 [8192] (applied as 1 + w, before normalizing)
 ffn_residual_gate: torch.Tensor # bfloat16 [8192]
 next_pre_attn_norm: torch.Tensor # bfloat16 [8192], the next layer's input norm (applied as 1 + w)

class Config(TypedDict):
 batch: int # B sequences
 q_len: int # L: 1 for decode, 8 for a verify block (causal inside it); 200-16384 on muse_prefill_layer
 tokens: int # T = B * L, sequence-major
 hidden: int # 8192
 num_q_heads: int # 16 per GPU under TP8
 num_kv_heads: int # 2
 head_dim: int # 64
 page_size: int # 1 in the scored cases (as SGLang serves Muse on H200), 64 in some tests
 window: int # 2048 on sliding-window layers (a token and the 2,047 before it); 0 = all
 rope_theta: float # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
 qk_scale_factor: float
 sm_scale: float # 1/8
 kv_scale: float # the cache scales' value: 1 in the scored cases (SGLang leaves them unset)
 n_experts: int # 256
 top_k: int # 8
 local_experts: int # 32: this GPU computes experts local_start .. local_start + 31

class Inputs(TypedDict):
 stream: torch.Tensor # float32 [T, 8192], the residual stream
 attn_input: torch.Tensor # bfloat16 [T, 8192], the normalized stream (the previous layer's boundary wrote it)
 k_cache: torch.Tensor # float8_e4m3fn [pages, page_size, 2, 64], written in place
 v_cache: torch.Tensor # float8_e4m3fn [pages, page_size, 2, 64], written in place
 positions: torch.Tensor # int64 [T], each new token's position
 cache_loc: torch.Tensor # int64 [T], each new token's flat cache row
 cache_seqlens: torch.Tensor # int32 [B], seq_lens + L
 cu_seqlens_q: torch.Tensor # int32 [B+1], 0, L, 2L, ...
 scheduler_metadata: torch.Tensor | None # int32, FA3's tile schedule on full-attention decode steps
 k_scale: torch.Tensor # float32 [], key = e4m3 * k_scale
 v_scale: torch.Tensor # float32 []
 page_table: torch.Tensor # int32 [B, max_pages], physical page of each logical page (-1 unused)
 seq_lens: torch.Tensor # int32 [B], cached tokens per sequence; the block starts at this position
 local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
 config: Config
HIDDEN = 8192
RMS_EPS = 1e-5
POST_NORM_EPS = 1e-8
FP8 = torch.float8_e4m3fn
N_EXPERTS = 256
TOP_K = 8
LOCAL_EXPERTS = 32
D_EXPERT = 4096
ROUTER_MULTIPLIER = 0.1767766952966369
ROUTER_FP32_MAX_TOKENS = 8
ROUTE_EPS = 1e-15
# Up to this many tokens the unpooler runs on this GPU's slice and is all-gathered.
SLICED_UNPOOL_MAX_TOKENS = 8
UNPOOL_SLICE = HIDDEN // 8
SLICE_FREE_SMS = 16 # US: SMs left free by the T <= 8 unpooler-slice GEMM (see kernel_fn and _slice_free)
SLICE_CTAS_PER_SM = 4 # the raw NT-1 dgemm_tma's residency (2 x 20-KB stages + reduce staging, 160 threads)

def _slice_free(state, n):
 """SMs the slice unpooler leaves free: <= SLICE_FREE_SMS, and few enough that its grid has a CTA per 32 x 256 slab."""
 need = -(-(n // 32) * (D_EXPERT // 256) // SLICE_CTAS_PER_SM)
 return max(0, min(SLICE_FREE_SMS, state["num_sms"] - need))
ROPE_POSITIONS = 1 << 21
ROPE_THETA = 500_000.0
_CUDA_SRC = r"""#include <cuda.h>
#define ROPE_NPOS (1 << 21)
// NVFP4 (W4A16) local-expert MoE for the decode layer: align, GEMM1 (+silu*mul), GEMM2, finalize.
// Weights are repacked in prepare() into mma.m16n8k16 A-fragment order (see pack_* in python);
// activations are stored with K permuted inside 64-chunks so a thread's B fragments are contiguous.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
// Programmatic dependent launch: every kernel of ours waits for its predecessor before touching data the
// predecessor (or anything earlier in the step) writes, then lets its own dependents start launching. Reads of
// static weights, and of the expert work list written two or more kernels earlier, may precede the wait: a
// kernel's dependents launch only after all of its CTAs passed their own wait.
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// Loads meant to be issued before pdl_wait(): ptxas hoists griddepcontrol.wait above ld.global.nc (read-only path)
// loads, so these use plain (coherent) loads in volatile asm, which stay ordered before the wait.
__device__ __forceinline__ float4 ld_pre4(const float* p) {
 float4 v;
 asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
 return v;
}
__device__ __forceinline__ float4 ld_cg4(const float* p) { // (e4: after the wait, never hoisted above it)
 float4 v;
 asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p) : "memory");
 return v;
}
__device__ __forceinline__ int ld_cgi(const int* p) {
 int v;
 asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
 return v;
}
__device__ __forceinline__ uint4 ld_pre4u(const void* p) {
 uint4 v;
 asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
 return v;
}
__device__ __forceinline__ int ld_pre(const int* p) {
 int v;
 asm volatile("ld.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
 return v;
}
__device__ __forceinline__ float ld_pref(const float* p) {
 float v;
 asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
 return v;
}
// RoPE table entry j (0-31 cos, 32-63 sin) of position pos; positions past the table's ROPE_NPOS rows are computed from
// inv_freq (row ROPE_NPOS) as the reference does: fp32 angle pos * inv_freq, then cos / sin after a Cody-Waite reduction
// mod 2 pi (3-part constant, exact products) by __sincosf on |r| <= pi (abs error <= 2^-21.4).
__device__ __forceinline__ float rope_cs(const float* tab, long long pos, int j) {
 if (pos < ROPE_NPOS) return ld_pref(tab + (size_t)pos * 64 + j);
 const float ang = __fmul_rn((float)pos, ld_pref(tab + (size_t)ROPE_NPOS * 64 + (j & 31)));
 const float kq = rintf(ang * 0.15915493667125702f);
 float rr = fmaf(-kq, 6.25f, ang);
 rr = fmaf(-kq, 0.03318530693650246f, rr);
 rr = fmaf(-kq, 2.430837753308879e-10f, rr);
 float sv, cv;
 __sincosf(rr, &sv, &cv);
 return j < 32 ? cv : sv;
}
__device__ __forceinline__ long long ld_pre64(const int64_t* p) {
 long long v;
 asm volatile("ld.global.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
 return v;
}
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = grid;
 cfg.blockDim = block;
 cfg.dynamicSmemBytes = smem;
 cfg.stream = st;
 cudaLaunchAttribute attr[1];
 attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr[0].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = attr;
 cfg.numAttrs = 1;
 cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}
// launch_pdl with a thread block cluster of `cluster` CTAs along x (1: none)
template <typename... KArgs, typename... Args>
static void launch_pdl_cluster(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, int cluster,
               Args... args) {
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = grid;
 cfg.blockDim = block;
 cfg.dynamicSmemBytes = smem;
 cfg.stream = st;
 cudaLaunchAttribute attr[2];
 attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr[0].val.programmaticStreamSerializationAllowed = 1;
 attr[1].id = cudaLaunchAttributeClusterDimension;
 attr[1].val.clusterDim.x = cluster;
 attr[1].val.clusterDim.y = 1;
 attr[1].val.clusterDim.z = 1;
 cfg.attrs = attr;
 cfg.numAttrs = cluster > 1 ? 2 : 1;
 cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}
#define MOE_KPS2 2
#define MOE_REL_J 1
#define MOE4_WMAX 96
#define MOE4_ACCN (MOE4_WMAX / 2)
#define MOE_EARLY_RELEASE 1
namespace moe2 {
constexpr int KDIM = 4096;
constexpr int NKC = KDIM / 64; // k64 chunks
__device__ __forceinline__ uint32_t rotr(uint32_t x, int s) {
 uint32_t r;
 asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(x), "r"(s));
 return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
 uint32_t r;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
 return r;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                    uint32_t b0, uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
   "{%0,%1,%2,%3};"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
 return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// arrive once `dep` (a value computed from every smem load of the stage) is available, i.e. the loads completed: the
// arrive's ADDRESS depends on dep (masked by an opaque zero), so ptxas cannot issue it before those loads return (a mov of
// dep into a dead register, the earlier form, is removed by ptxas: the arrive then overtook in-flight LDS in the SASS)
__device__ __forceinline__ void mbar_arrive_after(uint64_t* bar, uint32_t dep) {
 uint32_t z; // 0 (the dynamic smem size is < 2^31), opaque to ptxas (threadIdx-based zeros fold under launch bounds)
 asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(z));
 z >>= 31;
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar) + (dep & z)) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
 asm volatile(
   "{\n .reg .pred p;\n WAIT%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT%=;\n }\n" ::"r"(
     smem_u32(bar)),
   "r"(parity)
   : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
         smem_u32(dst)),
       "l"(src), "r"(bytes), "r"(smem_u32(bar))
       : "memory");
}
__device__ __forceinline__ void bulk_g2s_ef(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
     smem_u32(dst)),
   "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
   : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
 uint64_t p;
 asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
 return p;
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
// Fragment layout of activations by routed position (pos padded to multiples of 8 per expert):
// element (pos, k) at ((pos/8 * NKC + k/64) * 32 + (pos%8)*4 + t) * 16 + j*4 + i, where w = k%64, j = w/16,
// v = w%16, t = (v%8)/2, i = (v&1) + 2*(v/8). One (n-tile, k64 chunk) is 1 KB contiguous.
// X1 layout (the 1-token config, one routed row per work item): position-major, k permuted inside each 64-chunk as row 0 of
// the frag layout: element (pos, k) at pos * 4096 + (k / 64) * 64 + t * 16 + j * 4 + i. A stage copies 128 B per chunk instead
// of the 8-row 1 KB block whose 7 pad rows are never written (their sectors miss L2 and come from DRAM).
__device__ __forceinline__ size_t x1_off(int pos, int k) {
 const int kc = k >> 6, wv = k & 63, j = wv >> 4, v = wv & 15;
 const int t = (v & 7) >> 1, i = (v & 1) + ((v >> 3) << 1);
 return (size_t)pos * KDIM + kc * 64 + t * 16 + j * 4 + i;
}
// XR layout (the 32-row units at 2-8 tokens): per 8-position group and slab of 8 k64 chunks one 8 KB block of 8 rows x 1 KB
// (row r at r * 1024, chunk c at c * 128, inside it X1's k order), so an item's cnt rows of a slab are cnt KB contiguous
// (one copy of only the routed rows: no pad rows, unlike the frag layout's 1 KB per 8 rows and chunk); the 16 B slots of odd
// rows are swapped pairwise (slot ^ 1) so the consumers' 8 rows x 4 lanes read 4 wavefronts instead of 8
__device__ __forceinline__ size_t xr_off(int pos, int k) {
 const int kc = k >> 6, wv = k & 63, j = wv >> 4, v = wv & 15;
 const int t = (v & 7) >> 1, i = (v & 1) + ((v >> 3) << 1), r = pos & 7;
 const int slot = (2 * t + (j >> 1)) ^ (r & 1);
 return ((size_t)((pos >> 3) * 8 + (kc >> 3)) * 8192 + r * 1024 + (kc & 7) * 128 + slot * 16 + (j & 1) * 8 + i * 2) >> 1;
}
__device__ __forceinline__ size_t frag_off(int pos, int k) {
 const int kc = k >> 6, wv = k & 63, j = wv >> 4, v = wv & 15;
 const int t = (v & 7) >> 1, i = (v & 1) + ((v >> 3) << 1);
 return ((size_t)((pos >> 3) * NKC + kc) * 32 + (pos & 7) * 4 + t) * 16 + j * 4 + i;
}
// Work list built by fused::route_align.
struct Work {
 int* pos_of_route; // [T*8] padded sorted position, -1 if not local
 int4* pairs; // [P] expert, start (multiple of 8), count, 0
 int* npairs; // [1]
 int pairs_cap;
 int cap = 0; // RTN: > 0: positions e * cap + slot, the list from the per-expert counts ecnt
 const int* ecnt = nullptr;
};
// RTN: the finalize re-zeroes the per-expert counts (set once in prepare)
// GEMM over experts. MODE 1: X = expert input by position (frag layout), W = w13 packed; output inter (frag
// layout) = silu(gate) * up. MODE 2: X = inter, W = w2 packed; output y[pos][4096] bf16 natural layout.
// Unit = one pair x MT m16 tiles x full K, done by one CTA: a producer warp streams stages of 4 k64 chunks
// (weights, scales, activations) with bulk copies; consumer warp kq takes chunk kq of each stage.
// KS > 1 (w2 only): an FP32 output (rows zeroed by pre_expert_norm); when the units fit the grid KS times over (few
// tokens: the w2 units alone cannot fill it), each unit is split into KS k-ranges done by different CTAs, which add
// their partial products atomically.
// TS (w13, NTMAX 1, with PE): tail split. The units beyond the last full round of CTA slots are split into ts_ks k-parts (the
// largest power of 2 with all parts in one more round), so that round spreads over every CTA instead of leaving most
// idle; a part adds its partial sums into a per-unit FP32 workspace (ws, zero at rest) and counts itself in tcnt; the
// last part reads the sum, resets both and runs the silu epilogue.
// PE: parallel epilogue: every consumer warp leaves its partial sums in smem ([KW][NACC][32]) and warp kq finishes the
// m16 tiles m = kq, kq + KW, ... (the reduction, scale, silu and stores were warp 0's alone, the others idle meanwhile)
// MINB: launch bounds min blocks: 3 caps the registers at 128 (three 160-thread CTAs per SM, the register file being per
// SM sub-partition); 0 leaves ptxas free (the TS w13 then takes 129: two CTAs per SM, measured faster with few experts)
// XF: the 32-row units (MT 2) with their activations in the XR layout (several tokens) instead of X1 (one token)
template <int MODE, int MT, int NTMAX, int S, bool EXACT, int KS = 1, bool SK = false, bool TS = false, bool PE = false,
     int MINB = 3, bool XF = false, bool PF = false>
__global__ void __launch_bounds__(160, MINB) moe_gemm(const uint8_t* __restrict__ wq, const uint8_t* __restrict__ wsf,
                        const float* __restrict__ gs, const __nv_bfloat16* __restrict__ x,
                        Work w, __nv_bfloat16* __restrict__ out, float* ws, int* tcnt,
                        const float* __restrict__ w1p, float eps, float* __restrict__ yz) {
 constexpr int KW = 4;
 // KPS: k64 chunks per consumer warp per stage (2 for the 32-row units: half the copies and barrier round trips per byte)
 constexpr int KPS = MT == 2 ? MOE_KPS2 : 1;
 constexpr int NSLAB = NKC / (KW * KPS);
 constexpr int ROWS = MODE == 1 ? 8192 : 4096;
 constexpr int UPP = ROWS / (16 * MT); // units per pair
 constexpr int NACC = MT * NTMAX * 4;
 // X1: the 1-token config's activations in the X1 layout (128 B per chunk and item)
 constexpr bool X1 = MT == 2 && !XF;
 constexpr bool XR = MT == 2 && XF;
 // W2X (1-token w2): a piece's x once into a double-buffered resident row (xw2), not 1 KB per stage
 constexpr bool W2X = MODE == 2 && X1 && !PF;
 constexpr int XB1 = KW * KPS * 128;
 // PF (one token, w13): the pre-expert norm folded in. x is the pooler's FP32 output row; after the dependency wait
 // the consumers build bf16(bf16(x) * (1 + w)) once per CTA in shared memory (X1 order) with the row's
 // rsqrt(mean square + eps), applied in the epilogue (the GEMM is linear in x); the stages carry only weights; the
 // epilogue also zeroes the unit's slice of the item's FP32 w2 output row (yz; the w2 k-parts add into it)
 static_assert(!PF || (MODE == 1 && X1 && NTMAX == 1), "PF: the 1-token w13 GEMM");
 static_assert(!XR || (KW * KPS == 8 && NTMAX == 1), "XR: slabs of 8 chunks, items of <= 8 rows");
 constexpr int WB = KW * KPS * MT * 512, SB = KW * KPS * MT * 64, XB = (PF || W2X) ? 0 : KW * KPS * (X1 ? 128 : 1024); // per stage (PF: no activations)
 constexpr int STAGE = WB + SB + NTMAX * XB;
 // weight stages issued before the dependency wait: the whole ring, except the deep rings (S > 3: the 1-token config's
 // 32-row units, 6 stages) issue only 2: all CTAs' pre-wait copies queue in HBM ahead of the predecessor's (pre_expert_norm's)
 // own traffic and delay it (measured, abtime2 at 1 token, sliding / full x 4 seeds: pre-wait 6 / 4 / 3 / 2 / 1 stages: 0 / -1.3 / -1.6 /
 // -2.3 / -2.1 us); the 2-stage rings keep both (1: +0.3..+1.0 us at 8-32 tokens)
 // (the 1-token config now runs KPS = 2 stages of 8 chunks x 3: one pre-wait stage = the 2 x 4 chunks measured best)
 constexpr int PRE = XR ? 3 : S > 3 ? 2 : KPS > 1 ? (MODE == 2 ? 2 : 1) : S; // W2P2: the 1-token w2 issues 2
 // IL (the MT = 8 packing): each k64 chunk's codes (MT * 512 B) and scales (MT * 64 B) are contiguous in wq, so a
 // stage of KW chunks is one copy; else codes (wq) and scales (wsf) are separate arrays
 constexpr bool IL = true;
 constexpr int CH = MT * 576; // interleaved chunk bytes
 constexpr int OCW = 0, OCS = IL ? MT * 512 : WB, CSTR = IL ? CH : MT * 512, SSTR = IL ? CH : MT * 64;
 extern __shared__ __align__(128) uint8_t smem[];
 uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * STAGE);
 uint64_t* empty = full + S;
 float* red = reinterpret_cast<float*>(empty + S); // [KW-1][NACC][32]
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 // PF: the pre-expert norm weight w (BF16; w1p then points at it), one bulk copy into shared memory before the wait
 __shared__ __align__(128) __nv_bfloat16 wsm[PF ? KDIM : 8];
 __shared__ __align__(8) uint64_t wbar;
 __shared__ __align__(128) uint8_t xw2[W2X ? 2 * KDIM * 2 : 16];
 __shared__ __align__(8) uint64_t xfull[2], xempty[2];
 if (threadIdx.x == 0) {
  if (PF) mbar_init(&wbar, 1);
  if (W2X) {
   mbar_init(&xfull[0], 1);
   mbar_init(&xfull[1], 1);
   mbar_init(&xempty[0], KW);
   mbar_init(&xempty[1], KW);
  }
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], KW);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 // PF: route_align (the immediately preceding kernel) wrote the work list before its trigger: L2 loads, not L1
 const int np = PF ? __ldcg(w.npairs) : *w.npairs;
 // k-split: the parts per unit (a power of 2 up to KS) minimizing the busiest CTA's share of a unit,
 // ceil(ks * units / grid) / ks (ties: fewer parts; e.g. 128 units: 4, 256: 2, 384: 4 = 3 quarter-units per busy CTA)
 int ks = 1;
 if (KS > 1) {
  const int U = np * UPP, G = (int)gridDim.x;
  int best = (U + G - 1) / G * KS; // in units of 1 / KS
  for (int k = 2; k <= KS; k <<= 1) {
   const int c = (k * U + G - 1) / G * (KS / k);
   if (c < best) {
    best = c;
    ks = k;
   }
  }
 }
 const int total = np * UPP * ks;
 const int NSL = NSLAB / ks; // slabs per unit part
 // SK (stream-K, w2 only): the np * UPP * NSLAB slabs of all units in order, an equal contiguous range per CTA; a unit
 // cut between CTAs is summed atomically in the FP32 output (rows zeroed by pre_expert_norm)
 const int sk_per = SK ? (np * UPP * NSLAB + (int)gridDim.x - 1) / (int)gridDim.x : 0;
 const int sk0 = SK ? min(np * UPP * NSLAB, (int)blockIdx.x * sk_per) : 0;
 const int sk1 = SK ? min(np * UPP * NSLAB, sk0 + sk_per) : 0;
 // TS: items [0, ts_full) full units, then ts_ks parts of each of the remaining units
 int ts_full = 0, ts_ks = 1, ts_total = 0;
 if constexpr (TS) {
  const int U = np * UPP, G = (int)gridDim.x;
  ts_full = (U / G) * G;
  const int r = U - ts_full;
  if (r > 0)
   while (ts_ks * 2 <= NSLAB && r * ts_ks * 2 <= G) ts_ks *= 2;
  ts_total = ts_full + r * ts_ks;
 }
 // segment iterator: unit ub, slabs [slb, sle) of it; non-SK: unit parts u = blockIdx.x + i * gridDim.x
 auto next_seg = [&](int& cur, int& ub, int& slb, int& sle) -> bool {
  if constexpr (TS) {
   if (cur >= ts_total) return false;
   if (cur < ts_full) {
    ub = cur;
    slb = 0;
    sle = NSLAB;
   } else {
    const int j = cur - ts_full, kh = j % ts_ks;
    ub = ts_full + j / ts_ks;
    slb = kh * (NSLAB / ts_ks);
    sle = slb + NSLAB / ts_ks;
   }
   cur += gridDim.x;
   return true;
  }
  if constexpr (SK) {
   if (cur >= sk1) return false;
   ub = cur / NSLAB;
   slb = cur - ub * NSLAB;
   sle = min(sk1 - ub * NSLAB, NSLAB);
   cur = ub * NSLAB + sle;
  } else {
   if (cur >= total) return false;
   ub = cur / ks;
   const int kh = cur - ub * ks;
   slb = kh * NSL;
   sle = slb + NSL;
   cur += gridDim.x;
  }
  return true;
 };
 const int cur0 = SK ? sk0 : (int)blockIdx.x;
 if (warp == KW) { // producer
  if (lane == 0) {
   const uint64_t pol = policy_evict_first();
   if (PF) {
    mbar_expect_tx(&wbar, KDIM * 2);
    bulk_g2s(wsm, w1p, KDIM * 2, &wbar);
   }
   // weights and scales of the first S slabs before the dependency wait (static data; the work list is from
   // route_align, complete by now), activations after it
   int it = 0;
   int cur = cur0, ub, slb, sle;
   while (it < PRE && next_seg(cur, ub, slb, sle)) {
    const int tile = ub / np, pi = ub - tile * np;
    const int4 pr = PF ? __ldcg(w.pairs + pi) : w.pairs[pi];
    const int nt = (pr.z + 7) >> 3;
    const uint8_t* wsrc = wq + (((size_t)pr.x * UPP + tile) * NKC) * (IL ? CH : MT * 512);
    const uint8_t* ssrc = wsf + (((size_t)pr.x * UPP + tile) * NKC) * (MT * 64);
    for (int sl = slb; sl < sle && it < PRE; ++sl, ++it) {
     uint8_t* st = smem + it * STAGE;
     mbar_expect_tx(&full[it], WB + SB + nt * (XR ? (uint32_t)pr.z * 1024 : (uint32_t)XB)); // XR: the item's rows
     if (IL) {
      bulk_g2s_ef(st, wsrc + (size_t)sl * (WB + SB), WB + SB, &full[it], pol);
     } else {
      bulk_g2s_ef(st, wsrc + (size_t)sl * WB, WB, &full[it], pol);
      bulk_g2s_ef(st + WB, ssrc + (size_t)sl * SB, SB, &full[it], pol);
     }
    }
   }
   pdl_wait();
   it = 0;
   cur = cur0;
   int js = 0; // W2X: pieces issued
   while (next_seg(cur, ub, slb, sle)) {
    const int tile = ub / np, pi = ub - tile * np;
    const int4 pr = w.pairs[pi];
    const int nt = (pr.z + 7) >> 3;
    const uint8_t* wsrc = wq + (((size_t)pr.x * UPP + tile) * NKC) * (IL ? CH : MT * 512);
    const uint8_t* ssrc = wsf + (((size_t)pr.x * UPP + tile) * NKC) * (MT * 64);
    const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(x) + (PF ? 0 : X1 ? (size_t)pr.y * KDIM * 2 : (size_t)(pr.y >> 3) * NKC * 1024);
    const uint32_t xbytes = XR ? (uint32_t)pr.z * 1024 : (uint32_t)XB; // XR: only the item's rows
    if constexpr (W2X) { // the piece's K range of the item's row, once (buffer js & 1, freed by the consumers)
     const int b = js & 1;
     if (js >= 2) mbar_wait(&xempty[b], ((js >> 1) - 1) & 1);
     mbar_expect_tx(&xfull[b], (uint32_t)(sle - slb) * XB1);
     bulk_g2s(xw2 + b * (KDIM * 2) + slb * XB1, xsrc + (size_t)slb * XB1, (uint32_t)(sle - slb) * XB1, &xfull[b]);
     ++js;
    }
#pragma unroll 1
    for (int sl = slb; sl < sle; ++sl, ++it) {
     const int s = it % S;
     uint8_t* st = smem + s * STAGE;
     if (it >= PRE) {
      if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
      mbar_expect_tx(&full[s], WB + SB + nt * xbytes);
      if (IL) {
       bulk_g2s_ef(st, wsrc + (size_t)sl * (WB + SB), WB + SB, &full[s], pol);
      } else {
       bulk_g2s_ef(st, wsrc + (size_t)sl * WB, WB, &full[s], pol);
       bulk_g2s_ef(st + WB, ssrc + (size_t)sl * SB, SB, &full[s], pol);
      }
     }
     if constexpr (!PF && !W2X) // (PF / W2X: resident activation rows)
     for (int n = 0; n < nt; ++n)
      bulk_g2s(st + WB + SB + n * XB, xsrc + (X1 || XR ? (size_t)sl * XB : ((size_t)n * NKC + sl * KW * KPS) * 1024), xbytes,
          &full[s]);
    }
   }
  }
  return;
 }
 pdl_wait();
 pdl_trigger();
 // PF: the token's activation row, normalized once per CTA into shared memory (X1 order; the norm's scale xrn is
 // applied in the epilogue), while the producer's first weight stages land
 __shared__ __align__(16) __nv_bfloat16 xres[PF ? KDIM : 8];
 __shared__ float xrn[PF ? 1 + KW : 1];
 if constexpr (PF) {
  const float* xf = reinterpret_cast<const float*>(x);
  float ss = 0.f;
  float4 xv[KDIM / (KW * 32 * 4)];
#pragma unroll
  for (int q = 0; q < KDIM / (KW * 32 * 4); ++q) xv[q] = __ldcg(reinterpret_cast<const float4*>(xf + (q * KW * 32 + threadIdx.x) * 4));
  mbar_wait(&wbar, 0);
#pragma unroll
  for (int q = 0; q < KDIM / (KW * 32 * 4); ++q) {
   const int k = (q * KW * 32 + threadIdx.x) * 4;
   const float4 v = xv[q];
   const uint2 wr = *reinterpret_cast<const uint2*>(wsm + k);
   const float4 wv = make_float4(1.f + __uint_as_float(wr.x << 16), 1.f + __uint_as_float(wr.x & 0xFFFF0000u),
                  1.f + __uint_as_float(wr.y << 16), 1.f + __uint_as_float(wr.y & 0xFFFF0000u));
   const float f[4] = {__bfloat162float(__float2bfloat16(v.x)), __bfloat162float(__float2bfloat16(v.y)),
             __bfloat162float(__float2bfloat16(v.z)), __bfloat162float(__float2bfloat16(v.w))};
   const float wf[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
   for (int i = 0; i < 4; ++i) {
    ss += f[i] * f[i];
    xres[x1_off(0, k + i)] = __float2bfloat16(f[i] * wf[i]);
   }
  }
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if (lane == 0) xrn[1 + warp] = ss;
  bar_sync(1, KW * 32);
  if (threadIdx.x == 0) {
   float tot = 0.f;
#pragma unroll
   for (int i = 0; i < KW; ++i) tot += xrn[1 + i];
   xrn[0] = rsqrtf(tot / KDIM + eps);
  }
  bar_sync(1, KW * 32);
 }
 // consumers
 const uint32_t k16 = 16u + (threadIdx.x >> 10); // 16 (threadIdx.x < 1024), opaque to ptxas
 const int kq = warp;
 const int g = lane >> 2, t = lane & 3;
 int it = 0;
 int jc = 0; // W2X: pieces consumed
 int cur = cur0, ub, slb, sle;
 while (next_seg(cur, ub, slb, sle)) {
  const int tile = ub / np, pi = ub - tile * np;
  const int4 pr = w.pairs[pi];
  const int e = pr.x, start = pr.y, cnt = pr.z;
  const int xbuf = jc & 1;
  if constexpr (W2X) mbar_wait(&xfull[xbuf], (jc >> 1) & 1);
  const int nt = (cnt + 7) >> 3;
  float acc[MT][NTMAX][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
   for (int n = 0; n < NTMAX; ++n)
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[m][n][q] = 0.f;
#pragma unroll 1
  for (int sl = slb; sl < sle; ++sl, ++it) {
   const int s = it % S;
   mbar_wait(&full[s], (it / S) & 1);
   const uint8_t* st = smem + s * STAGE;
   uint4 cw[KPS][MT];
   uint2 cs[KPS][MT];
   uint4 cx[KPS][NTMAX][2];
#pragma unroll
   for (int kp = 0; kp < KPS; ++kp) {
   const int c = kp * KW + kq; // chunk of the stage
#pragma unroll
   for (int m = 0; m < MT; ++m) {
    cw[kp][m] = *reinterpret_cast<const uint4*>(st + OCW + c * CSTR + m * 512 + lane * 16);
    cs[kp][m] = *reinterpret_cast<const uint2*>(st + OCS + c * SSTR + m * 64 + g * 8);
   }
#pragma unroll
   for (int n = 0; n < NTMAX; ++n) {
    if (NTMAX == 1 || n < nt) {
     if constexpr (XR) { // row g of the item (rows >= cnt: stale bytes, which only feed their own unused columns)
      const uint8_t* xp = st + WB + SB + g * 1024 + c * 128;
      cx[kp][n][0] = *reinterpret_cast<const uint4*>(xp + (((2 * t) ^ (g & 1)) << 4));
      cx[kp][n][1] = *reinterpret_cast<const uint4*>(xp + (((2 * t + 1) ^ (g & 1)) << 4));
     } else if constexpr (W2X) { // the piece's resident row (X1 order), chunk sl * 8 + c
      const uint8_t* xp = xw2 + xbuf * (KDIM * 2) + (sl * KW * KPS + c) * 128 + t * 32;
      cx[kp][n][0] = *reinterpret_cast<const uint4*>(xp);
      cx[kp][n][1] = *reinterpret_cast<const uint4*>(xp + 16);
     } else if constexpr (PF) { // the resident row (X1 order), chunk sl * 8 + c
      const uint8_t* xp = reinterpret_cast<const uint8_t*>(xres) + (sl * KW * KPS + c) * 128 + t * 32;
      cx[kp][n][0] = *reinterpret_cast<const uint4*>(xp);
      cx[kp][n][1] = *reinterpret_cast<const uint4*>(xp + 16);
     } else {
     const uint8_t* xp = st + WB + SB + n * XB + (X1 ? c * 128 + t * 32 : c * 1024 + lane * 32); // X1: every g reads row 0
     cx[kp][n][0] = *reinterpret_cast<const uint4*>(xp);
     cx[kp][n][1] = *reinterpret_cast<const uint4*>(xp + 16);
     }
    }
   }
   }
   uint32_t dep = 0;
   if (MOE_EARLY_RELEASE) {
#pragma unroll
    for (int m = 0; m < MT; ++m) dep ^= cw[0][m].x ^ cs[0][m].x; // (KPS 1: the [0] and [KPS - 1] terms would cancel)
#pragma unroll
    for (int m = 0; m < MT; ++m)
     if (KPS > 1) dep ^= cw[KPS - 1][m].x ^ cs[KPS - 1][m].x;
#pragma unroll
    for (int n = 0; n < NTMAX; ++n)
     if (NTMAX == 1 || n < nt) {
      if constexpr (!PF && !W2X) { // (PF / W2X: the activations are not ring data)
      dep ^= cx[0][n][0].x ^ cx[0][n][1].x;
      if (KPS > 1) dep ^= cx[KPS - 1][n][0].x ^ cx[KPS - 1][n][1].x;
      }
     }
   }
#pragma unroll
   for (int kp = 0; kp < KPS; ++kp)
#pragma unroll
   for (int j = 0; j < 4; ++j) {
    // the stage goes back to the producer after the first k16 step's math (dep: one register of every load of the
    // stage, so the arrive waits for all of them; by then they have returned anyway, no stall)
    if (MOE_EARLY_RELEASE && kp == 0 && j == MOE_REL_J) {
     __syncwarp(); // (one warp-wide LDS per value: lane 0's results complete with every lane's)
     if (lane == 0) mbar_arrive_after(&empty[s], dep);
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
     const uint32_t q = j == 0 ? cw[kp][m].x : j == 1 ? cw[kp][m].y : j == 2 ? cw[kp][m].z : cw[kp][m].w;
     constexpr uint32_t P = 0x81C081C0u;
     uint32_t a0 = q & P;
     uint32_t a1 = rotr(q, 3) & P;
     uint32_t a2 = rotr(q, 6) & P;
     uint32_t a3 = ((q & 0x001B001Bu) * 0x1084u) & P;
     // bytes (b_g[j], 0, b_g8[j], 0) via sign-replicated zero bytes -> bf16x2 (s_g, s_g8) * 2^113
     // k16 == 16 opaque to ptxas: the shift-add stays an IMAD (FMA pipe), not a LEA on the ALU pipe that bounds the dequant
     const uint32_t sx = prmt(cs[kp][m].x, cs[kp][m].y, 0x8000u | (uint32_t)j | ((4u + j) << 8) | ((8u | j) << 4) | ((12u + j) << 12)) * k16 + 0x74807480u;
     const __nv_bfloat162 sp = *reinterpret_cast<const __nv_bfloat162*>(&sx);
     const __nv_bfloat162 slo = __low2bfloat162(sp), shi = __high2bfloat162(sp);
     {
      __nv_bfloat162 t0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a0), slo);
      __nv_bfloat162 t2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a2), slo);
      __nv_bfloat162 t1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a1), shi);
      __nv_bfloat162 t3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a3), shi);
      a0 = *reinterpret_cast<uint32_t*>(&t0); a1 = *reinterpret_cast<uint32_t*>(&t1);
      a2 = *reinterpret_cast<uint32_t*>(&t2); a3 = *reinterpret_cast<uint32_t*>(&t3);
     }
#pragma unroll
     for (int n = 0; n < NTMAX; ++n) {
      if (NTMAX == 1 || n < nt) {
       const uint32_t b0 = j < 2 ? (j == 0 ? cx[kp][n][0].x : cx[kp][n][0].z) : (j == 2 ? cx[kp][n][1].x : cx[kp][n][1].z);
       const uint32_t b1 = j < 2 ? (j == 0 ? cx[kp][n][0].y : cx[kp][n][0].w) : (j == 2 ? cx[kp][n][1].y : cx[kp][n][1].w);
       mma_bf16(acc[m][n], a0, a1, a2, a3, b0, b1);
      }
     }
    }
   }
   if (!MOE_EARLY_RELEASE) {
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[s]);
   }
  }
  if constexpr (PE) {
#pragma unroll
   for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < NTMAX; ++n)
#pragma unroll
     for (int q = 0; q < 4; ++q) red[(kq * NACC + (m * NTMAX + n) * 4 + q) * 32 + lane] = acc[m][n][q];
   bar_sync(1, KW * 32);
   const float sc = gs[e] * 8192.f; // 2^13
   // TS part: each warp adds its m tiles' sums into the unit's workspace, one count per CTA; the last part finishes
   bool part = false;
   float* wsu = nullptr;
   if constexpr (TS) {
    part = sle - slb < NSLAB;
    if (part) {
     wsu = ws + (size_t)(ub - ts_full) * (MT * 4 * 32);
#pragma unroll
     for (int mm = 0; mm < MT / KW; ++mm) {
      const int m = mm * KW + kq;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
       float v = 0.f;
#pragma unroll
       for (int r = 0; r < KW; ++r) v += red[(r * NACC + m * 4 + q) * 32 + lane];
       atomicAdd(wsu + (m * 4 + q) * 32 + lane, v);
      }
     }
     __threadfence();
     bar_sync(1, KW * 32);
     if (threadIdx.x == 0) {
      const int old = atomicAdd(tcnt + (ub - ts_full), 1);
      reinterpret_cast<volatile int*>(red)[KW * NACC * 32] = old == ts_ks - 1;
      if (old == ts_ks - 1) tcnt[ub - ts_full] = 0;
     }
     bar_sync(1, KW * 32);
     const bool lastp = reinterpret_cast<volatile int*>(red)[KW * NACC * 32] != 0;
     __threadfence();
     if (!lastp) {
      bar_sync(1, KW * 32);
      continue;
     }
    }
   }
#pragma unroll
   for (int mm = 0; mm < MT / KW; ++mm) {
    const int m = mm * KW + kq;
    float a[NTMAX][4];
#pragma unroll
    for (int n = 0; n < NTMAX; ++n)
#pragma unroll
     for (int q = 0; q < 4; ++q) {
      float v = 0.f;
      if (part) {
       v = __ldcg(wsu + (m * 4 + q) * 32 + lane);
       __stcg(wsu + (m * 4 + q) * 32 + lane, 0.f);
      } else {
#pragma unroll
       for (int r = 0; r < KW; ++r) v += red[(r * NACC + (m * NTMAX + n) * 4 + q) * 32 + lane];
      }
      a[n][q] = v * sc;
     }
    if constexpr (MODE == 1) {
     const int f = tile * (8 * MT) + m * 8 + g;
#pragma unroll
     for (int n = 0; n < NTMAX; ++n)
      if (n < nt)
#pragma unroll
       for (int h = 0; h < 2; ++h) {
        const int i = n * 8 + 2 * t + h;
        if (i < cnt) {
         const float gb = __bfloat162float(__float2bfloat16(a[n][h]));
         const float ubv = __bfloat162float(__float2bfloat16(a[n][2 + h]));
         out[frag_off(start + i, f)] = __float2bfloat16(gb / (1.f + __expf(-gb)) * ubv);
        }
       }
    } else {
     const int f = tile * (16 * MT) + m * 16 + g;
#pragma unroll
     for (int n = 0; n < NTMAX; ++n)
      if (n < nt)
#pragma unroll
       for (int h = 0; h < 2; ++h) {
        const int i = n * 8 + 2 * t + h;
        if (i < cnt) {
         if constexpr (KS > 1 || SK) {
          float* o32 = reinterpret_cast<float*>(out);
          if (SK || ks > 1) {
           atomicAdd(o32 + (size_t)(start + i) * KDIM + f, a[n][h]);
           atomicAdd(o32 + (size_t)(start + i) * KDIM + f + 8, a[n][2 + h]);
          } else {
           o32[(size_t)(start + i) * KDIM + f] = a[n][h];
           o32[(size_t)(start + i) * KDIM + f + 8] = a[n][2 + h];
          }
         } else {
          out[(size_t)(start + i) * KDIM + f] = __float2bfloat16(a[n][h]);
          out[(size_t)(start + i) * KDIM + f + 8] = __float2bfloat16(a[n][2 + h]);
         }
        }
       }
    }
   }
   bar_sync(1, KW * 32);
   continue;
  }
  if constexpr (W2X) { // this warp is done with the piece's row
   __syncwarp();
   if (lane == 0) mbar_arrive(&xempty[xbuf]);
  }
  ++jc;
  if constexpr (MT == 2 && KW == 4 && XF) {
#pragma unroll
   for (int m = 0; m < 2; ++m) {
    if (kq != m) {
     const int sl = kq < m ? kq : kq - 1;
#pragma unroll
     for (int n = 0; n < NTMAX; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q)
       red[((m * 3 + sl) * NTMAX + n) * 128 + q * 32 + lane] = acc[m][n][q];
    }
   }
   bar_sync(1, KW * 32);
   if (kq < 2) {
    const int m = kq;
    float a[NTMAX][4];
#pragma unroll
    for (int n = 0; n < NTMAX; ++n)
#pragma unroll
     for (int q = 0; q < 4; ++q) {
      const float r0 = red[((m * 3 + 0) * NTMAX + n) * 128 + q * 32 + lane];
      const float r1 = red[((m * 3 + 1) * NTMAX + n) * 128 + q * 32 + lane];
      const float r2 = red[((m * 3 + 2) * NTMAX + n) * 128 + q * 32 + lane];
      a[n][q] = ((m == 0 ? acc[0][n][q] + r0 : r0 + acc[1][n][q]) + r1) + r2;
     }
    const float sc = gs[e] * 8192.f; // 2^13
    if constexpr (MODE == 1) {
     const int f = tile * 16 + m * 8 + g;
#pragma unroll
     for (int n = 0; n < NTMAX; ++n) {
      if (n < nt) {
#pragma unroll
       for (int h = 0; h < 2; ++h) {
        const int i = n * 8 + 2 * t + h;
        if (i < cnt) {
         const float gt = a[n][h] * sc, up = a[n][2 + h] * sc;
         const float gb = __bfloat162float(__float2bfloat16(gt));
         const float ub = __bfloat162float(__float2bfloat16(up));
         const float v2 = gb / (1.f + __expf(-gb)) * ub;
         out[X1 ? x1_off(start + i, f) : XR ? xr_off(start + i, f) : frag_off(start + i, f)] = __float2bfloat16(v2);
        }
       }
      }
     }
    } else {
     const int f = tile * 32 + m * 16 + g;
#pragma unroll
     for (int n = 0; n < NTMAX; ++n) {
      if (n < nt) {
#pragma unroll
       for (int h = 0; h < 2; ++h) {
        const int i = n * 8 + 2 * t + h;
        if (i < cnt) {
         if constexpr (KS > 1 || SK) {
          float* o32 = reinterpret_cast<float*>(out);
          if ((SK && (sle - slb < NSLAB)) || ks > 1) {
           atomicAdd(o32 + (size_t)(start + i) * KDIM + f, a[n][h] * sc);
           atomicAdd(o32 + (size_t)(start + i) * KDIM + f + 8, a[n][2 + h] * sc);
          } else {
           o32[(size_t)(start + i) * KDIM + f] = a[n][h] * sc;
           o32[(size_t)(start + i) * KDIM + f + 8] = a[n][2 + h] * sc;
          }
         } else {
          out[(size_t)(start + i) * KDIM + f] = __float2bfloat16(a[n][h] * sc);
          out[(size_t)(start + i) * KDIM + f + 8] = __float2bfloat16(a[n][2 + h] * sc);
         }
        }
       }
      }
     }
    }
   }
  } else {
  // reduce partial sums over the KW consumer warps
   if (kq > 0) {
#pragma unroll
   for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < NTMAX; ++n)
#pragma unroll
     for (int q = 0; q < 4; ++q) red[((kq - 1) * NACC + (m * NTMAX + n) * 4 + q) * 32 + lane] = acc[m][n][q];
  }
  bar_sync(1, KW * 32);
  if (kq == 0) {
#pragma unroll
   for (int r = 0; r < KW - 1; ++r)
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
     for (int n = 0; n < NTMAX; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) acc[m][n][q] += red[(r * NACC + (m * NTMAX + n) * 4 + q) * 32 + lane];
   float sc = gs[e] * 8192.f; // 2^13
   if constexpr (PF) {
    sc *= xrn[0];
    if (lane < 16) yz[(size_t)start * KDIM + tile * 16 + lane] = 0.f; // (UPP = 256 units of 16 w2 columns)
   }
   if constexpr (MODE == 1) {
    {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
     const int f = tile * (8 * MT) + m * 8 + g;
#pragma unroll
     for (int n = 0; n < NTMAX; ++n) {
      if (n < nt) {
#pragma unroll
       for (int h = 0; h < 2; ++h) {
        const int i = n * 8 + 2 * t + h;
        if (i < cnt) {
         const float gt = acc[m][n][h] * sc, up = acc[m][n][2 + h] * sc;
         const float gb = __bfloat162float(__float2bfloat16(gt));
         const float ub = __bfloat162float(__float2bfloat16(up));
         const float v2 = gb / (1.f + __expf(-gb)) * ub;
         out[X1 ? x1_off(start + i, f) : XR ? xr_off(start + i, f) : frag_off(start + i, f)] = __float2bfloat16(v2);
        }
       }
      }
     }
    }
    }
   } else {
#pragma unroll
    for (int m = 0; m < MT; ++m) {
     const int f = tile * (16 * MT) + m * 16 + g;
#pragma unroll
     for (int n = 0; n < NTMAX; ++n) {
      if (n < nt) {
#pragma unroll
       for (int h = 0; h < 2; ++h) {
        const int i = n * 8 + 2 * t + h;
        if (i < cnt) {
         if constexpr (KS > 1 || SK) {
          float* o32 = reinterpret_cast<float*>(out);
          if ((SK && (sle - slb < NSLAB)) || ks > 1) {
           atomicAdd(o32 + (size_t)(start + i) * KDIM + f, acc[m][n][h] * sc);
           atomicAdd(o32 + (size_t)(start + i) * KDIM + f + 8, acc[m][n][2 + h] * sc);
          } else {
           o32[(size_t)(start + i) * KDIM + f] = acc[m][n][h] * sc;
           o32[(size_t)(start + i) * KDIM + f + 8] = acc[m][n][2 + h] * sc;
          }
         } else {
          out[(size_t)(start + i) * KDIM + f] = __float2bfloat16(acc[m][n][h] * sc);
          out[(size_t)(start + i) * KDIM + f + 8] = __float2bfloat16(acc[m][n][2 + h] * sc);
         }
        }
       }
      }
     }
    }
   }
  }
  }
  bar_sync(1, KW * 32);
 }
}
__device__ __forceinline__ int ld_acquire(const int* p) {
 int v;
 asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
 return v;
}
// Core-matrix layout of activations for wgmma (K-major B, no swizzle), k128-interleaved: element (pos, k) at byte
// ((k/128) * rp8 + pos/8) * 2048 + ((k%128)/64) * 1024 + ((k%64)/8) * 128 + (pos%8) * 16 + (k%8) * 2. A pair's
// positions (multiples of 8, contiguous) for one k128 step (two k64 chunks) are one contiguous block (one copy);
// within it a k64 chunk's 8-position groups are 2048 B apart (the wgmma SBO).
__device__ __forceinline__ size_t cm_off(int pos, int k, int rp8) {
 return ((size_t)((k >> 7) * rp8 + (pos >> 3)) * 2048 + ((k >> 6) & 1) * 1024 + ((k & 63) >> 3) * 128 + (pos & 7) * 16 +
     (k & 7) * 2) >> 1;
}
// moe3's K-permuted variant (see moe3.cu dequant): stored index kperm(k % 64) inside each k64 chunk
__device__ __forceinline__ int kperm(int p) { // physical column within a k64 chunk -> stored (logical) index
 return ((p >> 2) & 3) * 16 + ((p >> 1) & 1) * 8 + (p >> 4) * 2 + (p & 1);
}
__device__ __forceinline__ size_t cm_off3(int pos, int k, int rp8) {
 const int sk = kperm(k & 63);
 return ((size_t)((k >> 7) * rp8 + (pos >> 3)) * 2048 + ((k >> 6) & 1) * 1024 + (sk >> 3) * 128 + (pos & 7) * 16 +
     (sk & 7) * 2) >> 1;
}
// out[t] = sum over local slots of topk_w * rmsnorm(y[pos] * pw) (eps), bf16 [T][4096]. One CTA (512 thr) per token.
#define FIN4 1
template <typename YT>
__global__ void __launch_bounds__(512) moe_finalize(const YT* y, const float* __restrict__ topk_w,
                          const int* __restrict__ pos_of_route,
                          const __nv_bfloat16* __restrict__ pw, float eps,
                          __nv_bfloat16* __restrict__ out, int ntok, int* __restrict__ zc) {
 const int tid = threadIdx.x;
 __shared__ float red[8][16];
 __shared__ float coef[8];
 for (int tok = blockIdx.x; tok < ntok; tok += gridDim.x) { // FIN2: one wave above the SM count
 const bool first = tok == (int)blockIdx.x;
 int pos[8];
 float wpw[8];
 // each thread handles 8 contiguous features; the routing (route_align, three or more kernels earlier) and the
 // weights are read before the wait, only the expert outputs after it
 // FP32 y: a thread's 8 features are columns 4t..4t+3 and KDIM / 2 + 4t..+3, so every warp-wide float4 access covers whole
 // 32 B sectors (8 consecutive columns made each access half of 32 sectors: twice the L2 transactions); bf16 y: 8t..8t+7
 {
  __nv_bfloat16 pwb[8];
  if constexpr (sizeof(YT) == 4) {
   const long long h0 = ld_pre64(reinterpret_cast<const int64_t*>(pw + 4 * tid));
   const long long h1 = ld_pre64(reinterpret_cast<const int64_t*>(pw + KDIM / 2 + 4 * tid));
   memcpy(pwb, &h0, 8);
   memcpy(pwb + 4, &h1, 8);
  } else {
   const uint4 pwv = ld_pre4u(pw + tid * 8);
   memcpy(pwb, &pwv, 16);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) wpw[i] = __bfloat162float(pwb[i]);
 }
 {
  const uint4 p0 = ld_pre4u(pos_of_route + tok * 8), p1 = ld_pre4u(pos_of_route + tok * 8 + 4);
  pos[0] = (int)p0.x; pos[1] = (int)p0.y; pos[2] = (int)p0.z; pos[3] = (int)p0.w;
  pos[4] = (int)p1.x; pos[5] = (int)p1.y; pos[6] = (int)p1.z; pos[7] = (int)p1.w;
 }
 const float tw = tid < 8 ? ld_pref(topk_w + tok * 8 + tid) : 0.f;
 const bool tvalid = tid < 8 && pos[tid & 7] >= 0;
 // before the wait: warm the L2 lines / address translations of the token's local y rows and its out row (the peer
 // team's v7h finding); prefetch only, the data is read after the wait
 if constexpr (sizeof(YT) == 4) {
  if ((tid & 7) == 0) {
#pragma unroll
   for (int s = 0; s < 8; ++s)
    if (pos[s] >= 0) {
     asm volatile("prefetch.global.L2 [%0];" ::"l"(y + (size_t)pos[s] * KDIM + tid * 4));
     asm volatile("prefetch.global.L2 [%0];" ::"l"(y + (size_t)pos[s] * KDIM + KDIM / 2 + tid * 4));
    }
  }
  if ((tid & 15) == 0) {
   asm volatile("prefetch.global.L2 [%0];" ::"l"(out + (size_t)tok * KDIM + 4 * tid));
   asm volatile("prefetch.global.L2 [%0];" ::"l"(out + (size_t)tok * KDIM + KDIM / 2 + 4 * tid));
  }
 }
 if (first) {
  pdl_wait();
  pdl_trigger();
  if (blockIdx.x == 0 && tid < 32 && zc != nullptr) zc[tid] = 0; // RTN counts: zero at rest
 }
 // every local route's y row is loaded before any reduction (one L2 round trip; the shuffles of slot s used to precede
 // the loads of slot s + 1 in the SASS, one round trip per local route)
 float vals[8][8];
#pragma unroll
 for (int s = 0; s < 8; ++s) {
  if (pos[s] >= 0) {
   if constexpr (sizeof(YT) == 4) { // FP32 (split-K w2)
    const float4 v0 = __ldcg(reinterpret_cast<const float4*>(y + (size_t)pos[s] * KDIM + tid * 4));
    const float4 v1 = __ldcg(reinterpret_cast<const float4*>(y + (size_t)pos[s] * KDIM + KDIM / 2 + tid * 4));
    vals[s][0] = v0.x; vals[s][1] = v0.y; vals[s][2] = v0.z; vals[s][3] = v0.w;
    vals[s][4] = v1.x; vals[s][5] = v1.y; vals[s][6] = v1.z; vals[s][7] = v1.w;
   } else {
    const uint4 v = *reinterpret_cast<const uint4*>(y + (size_t)pos[s] * KDIM + tid * 8);
    const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[s][i] = __bfloat162float(vb[i]);
   }
  } else {
#pragma unroll
   for (int i = 0; i < 8; ++i) vals[s][i] = 0.f;
  }
 }
#pragma unroll
 for (int s = 0; s < 8; ++s) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   const float a = vals[s][i] * wpw[i];
   vals[s][i] = a;
   ss += a * a;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[s][tid >> 5] = ss;
 }
 __syncthreads();
 if (tid < 8) {
  float ss = 0.f;
  for (int i = 0; i < 16; ++i) ss += red[tid][i];
  coef[tid] = tvalid ? tw * rsqrtf(ss / KDIM + eps) : 0.f;
 }
 __syncthreads();
 float o[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
 for (int s = 0; s < 8; ++s) {
  const float c = coef[s];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] += c * vals[s][i];
 }
 if constexpr (sizeof(YT) == 4) {
  __nv_bfloat162 h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
  *reinterpret_cast<uint2*>(out + (size_t)tok * KDIM + 4 * tid) = *reinterpret_cast<const uint2*>(&h[0]);
  *reinterpret_cast<uint2*>(out + (size_t)tok * KDIM + KDIM / 2 + 4 * tid) = *reinterpret_cast<const uint2*>(&h[2]);
 } else {
  uint4 ov;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
  for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * KDIM + tid * 8) = ov;
 }
 __syncthreads(); // red / coef are reused by the next token
 }
}
// FIN4 (see mk_fin4.py): one token per CTA, its local slots only, groups of 4
template <typename YT>
__global__ void __launch_bounds__(512, 2) moe_finalize4(const YT* y, const float* __restrict__ topk_w,
                            const int* __restrict__ pos_of_route,
                            const __nv_bfloat16* __restrict__ pw, float eps,
                            __nv_bfloat16* __restrict__ out, int ntok, int* __restrict__ zc) {
 const int tid = threadIdx.x, tok = blockIdx.x;
 __shared__ float red[4][16];
 __shared__ float coef[4];
 __shared__ int slist[8], spos[8], snl;
 __shared__ float stw[8];
 float wpw[8];
 {
  __nv_bfloat16 pwb[8];
  if constexpr (sizeof(YT) == 4) {
   const long long h0 = ld_pre64(reinterpret_cast<const int64_t*>(pw + 4 * tid));
   const long long h1 = ld_pre64(reinterpret_cast<const int64_t*>(pw + KDIM / 2 + 4 * tid));
   memcpy(pwb, &h0, 8);
   memcpy(pwb + 4, &h1, 8);
  } else {
   const uint4 pwv = ld_pre4u(pw + tid * 8);
   memcpy(pwb, &pwv, 16);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) wpw[i] = __bfloat162float(pwb[i]);
 }
 if (tid < 32) { // the routing (three or more kernels earlier): before the wait; lanes 0-7 = slots
  const int p = tid < 8 ? ld_pre(pos_of_route + tok * 8 + tid) : -1;
  const float tw = tid < 8 ? ld_pref(topk_w + tok * 8 + tid) : 0.f;
  const unsigned m = __ballot_sync(0xffffffffu, p >= 0);
  if (p >= 0) {
   const int j = __popc(m & ((1u << tid) - 1));
   slist[j] = tid;
   spos[j] = p;
   stw[j] = tw;
  }
  if (tid == 0) snl = __popc(m);
 }
 __syncthreads();
 const int nl = snl;
 pdl_wait();
 pdl_trigger();
 if (blockIdx.x == 0 && tid < 32 && zc != nullptr) zc[tid] = 0; // RTN counts: zero at rest
 float o[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) o[i] = 0.f;
 for (int g = 0; g < nl; g += 4) {
  float vals[4][8];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
   if (g + j < nl) {
    const int p = spos[g + j];
    if constexpr (sizeof(YT) == 4) {
     const float4 v0 = __ldcg(reinterpret_cast<const float4*>(y + (size_t)p * KDIM + tid * 4));
     const float4 v1 = __ldcg(reinterpret_cast<const float4*>(y + (size_t)p * KDIM + KDIM / 2 + tid * 4));
     vals[j][0] = v0.x; vals[j][1] = v0.y; vals[j][2] = v0.z; vals[j][3] = v0.w;
     vals[j][4] = v1.x; vals[j][5] = v1.y; vals[j][6] = v1.z; vals[j][7] = v1.w;
    } else {
     const uint4 v = *reinterpret_cast<const uint4*>(y + (size_t)p * KDIM + tid * 8);
     const __nv_bfloat16* vb = reinterpret_cast<const __nv_bfloat16*>(&v);
#pragma unroll
     for (int i = 0; i < 8; ++i) vals[j][i] = __bfloat162float(vb[i]);
    }
   } else {
#pragma unroll
    for (int i = 0; i < 8; ++i) vals[j][i] = 0.f;
   }
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
   float ss = 0.f;
#pragma unroll
   for (int i = 0; i < 8; ++i) {
    const float a = vals[j][i] * wpw[i];
    vals[j][i] = a;
    ss += a * a;
   }
#pragma unroll
   for (int q = 16; q; q >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, q);
   if ((tid & 31) == 0) red[j][tid >> 5] = ss;
  }
  __syncthreads();
  if (tid < 4) {
   float ss = 0.f;
   for (int i = 0; i < 16; ++i) ss += red[tid][i];
   coef[tid] = g + tid < nl ? stw[g + tid] * rsqrtf(ss / KDIM + eps) : 0.f;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
   const float c = coef[j];
#pragma unroll
   for (int i = 0; i < 8; ++i) o[i] += c * vals[j][i];
  }
  __syncthreads(); // red / coef reused by the next group
 }
 if constexpr (sizeof(YT) == 4) {
  __nv_bfloat162 h[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(o[2 * i], o[2 * i + 1]);
  *reinterpret_cast<uint2*>(out + (size_t)tok * KDIM + 4 * tid) = *reinterpret_cast<const uint2*>(&h[0]);
  *reinterpret_cast<uint2*>(out + (size_t)tok * KDIM + KDIM / 2 + 4 * tid) = *reinterpret_cast<const uint2*>(&h[2]);
 } else {
  uint4 ov;
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
  for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(o[i]);
  *reinterpret_cast<uint4*>(out + (size_t)tok * KDIM + tid * 8) = ov;
 }
}
// nsub CTAs per token (gridDim.x = T * nsub), each writing the token's normalized row at its 8 / nsub route slots (the norm
// is recomputed per CTA: 16 KB read from L2), so few tokens still spread their writes (and the w2 rows' zeroing) over SMs
template <bool NOLIDS = false, typename TX = float>
__global__ void __launch_bounds__(512) pre_expert_norm(const TX* __restrict__ x, int ld, const float* __restrict__ w1p,
                           float eps, int* __restrict__ pos_of_route,
                           __nv_bfloat16* __restrict__ out, int rp8,
                           const int* __restrict__ eoff, float* __restrict__ yz, int nsub, int et) {
 // x is the pooler GEMM's output, written before route_align (the previous kernel): the norm is computed before
 // the wait, only the routed positions are read after it
 const int tok = blockIdx.x / nsub, sub = blockIdx.x - tok * nsub, spc = 8 / nsub, s0 = sub * spc;
 const int tid = threadIdx.x;
 if (rp8 == -3 && sub > 0) {
  if (et) {
   pdl_trigger();
   pdl_wait();
  } else {
   pdl_wait();
   pdl_trigger();
  }
  return;
 }
 __shared__ float red[16];
 float4 wp0, wp1;
 if (et) { // (et: the predecessor route_align triggered before the pooler finished: x only after the wait)
  pdl_trigger();
  wp0 = ld_pre4(w1p + tid * 8);
  wp1 = ld_pre4(w1p + tid * 8 + 4);
  pdl_wait();
 }
 __shared__ int soff[32];
 int v = -1;
 if (et) { // (e6) the routing loads beside the x loads: one round trip after the wait
  if constexpr (!NOLIDS) {
   if (rp8 == -3) {
    if (tid < 8) v = ld_cgi(pos_of_route + tok * 8 + tid);
   } else {
    if (tid < spc) v = ld_cgi(pos_of_route + tok * 8 + s0 + tid);
    else if (tid >= 32 && tid < 64) soff[tid - 32] = ld_cgi(eoff + tid - 32);
   }
  }
 } else {
  wp0 = ld_pre4(w1p + tid * 8);
  wp1 = ld_pre4(w1p + tid * 8 + 4);
 }
 const float wp[8] = {wp0.x, wp0.y, wp0.z, wp0.w, wp1.x, wp1.y, wp1.z, wp1.w};
 float f[8], ss = 0.f;
 if constexpr (sizeof(TX) == 2) {
  const uint4 vb = __ldcg(reinterpret_cast<const uint4*>(x + (size_t)tok * ld + tid * 8));
  const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&vb);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
   f[2 * i] = __low2float(bp[i]);
   f[2 * i + 1] = __high2float(bp[i]);
   ss += f[2 * i] * f[2 * i] + f[2 * i + 1] * f[2 * i + 1];
  }
 } else {
  const float4 v0 = ld_cg4(reinterpret_cast<const float*>(x) + (size_t)tok * ld + tid * 8);
  const float4 v1 = ld_cg4(reinterpret_cast<const float*>(x) + (size_t)tok * ld + tid * 8 + 4);
  const float raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   f[i] = __bfloat162float(__float2bfloat16(raw[i]));
   ss += f[i] * f[i];
  }
 }
#pragma unroll
 for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
 if ((tid & 31) == 0) red[tid >> 5] = ss;
 __syncthreads();
 float tot = 0.f;
#pragma unroll
 for (int i = 0; i < 16; ++i) tot += red[i];
 const float r = rsqrtf(tot / KDIM + eps);
 __align__(16) __nv_bfloat16 o[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) o[i] = __float2bfloat16(f[i] * r * wp[i]);
 if (!et) {
  pdl_wait();
  pdl_trigger();
 }
 if constexpr (NOLIDS) {
  *reinterpret_cast<uint4*>(out + (size_t)tok * KDIM + tid * 8) = *reinterpret_cast<const uint4*>(o);
  return;
 }
 if (rp8 == -3) { // row-major rows for the one-launch path; yz: the local expert id per route (255: not local)
  if (!et && tid < 8) v = __ldcg(pos_of_route + tok * 8 + tid);
  *reinterpret_cast<uint4*>(out + (size_t)tok * KDIM + tid * 8) = *reinterpret_cast<const uint4*>(o);
  if (tid < 8) reinterpret_cast<int*>(yz)[tok * 8 + tid] = v < 0 ? 255 : (v >> 16);
  return;
 }
 // route_align left e << 16 | slot (or -1): the position is the expert's segment start + slot
 // (the slots and all 32 segment starts are loaded side by side: one round trip); each CTA converts its own slots
 __shared__ int spos[8];
 if (!et) {
  if (tid < spc) v = __ldcg(pos_of_route + tok * 8 + s0 + tid);
  else if (tid >= 32 && tid < 64) soff[tid - 32] = __ldcg(eoff + tid - 32);
 }
 __syncthreads();
 if (tid < spc) {
  const int p = v < 0 ? -1 : soff[v >> 16] + (v & 0xFFFF);
  spos[tid] = p;
  pos_of_route[tok * 8 + s0 + tid] = p;
 }
 __syncthreads();
 for (int s = 0; s < spc; ++s) {
  const int p = spos[s];
  if (p < 0) continue;
  if (yz != nullptr) { // the split-K w2 output row of this position starts at zero
   reinterpret_cast<float4*>(yz + (size_t)p * KDIM + tid * 8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
   reinterpret_cast<float4*>(yz + (size_t)p * KDIM + tid * 8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  if (rp8 == -2) { // XR layout (the 32-row units at 2-8 tokens)
#pragma unroll
   for (int i = 0; i < 8; i += 2)
    *reinterpret_cast<__nv_bfloat162*>(out + xr_off(p, tid * 8 + i)) = __halves2bfloat162(o[i], o[i + 1]);
  } else if (rp8 < 0) { // X1 layout (the 1-token config)
#pragma unroll
   for (int i = 0; i < 8; i += 2)
    *reinterpret_cast<__nv_bfloat162*>(out + x1_off(p, tid * 8 + i)) = __halves2bfloat162(o[i], o[i + 1]);
  } else if (rp8 > 0) {
#pragma unroll
   for (int i = 0; i < 8; i += 2) // moe3's K-permuted core-matrix layout: features k, k + 1 (k even) adjacent
    *reinterpret_cast<__nv_bfloat162*>(out + cm_off3(p, tid * 8 + i, rp8)) = __halves2bfloat162(o[i], o[i + 1]);
  } else {
#pragma unroll
   for (int i = 0; i < 8; i += 2) // features k, k + 1 (k even) are adjacent in the frag layout
    *reinterpret_cast<__nv_bfloat162*>(out + frag_off(p, tid * 8 + i)) = __halves2bfloat162(o[i], o[i + 1]);
  }
 }
}
} // namespace moe2
// wgmma.m64nNk16.f32.bf16.bf16 with A from registers (generated by work_moe/tools/gen_wgrs.py)
namespace wgr {
__device__ __forceinline__ void fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
// low descriptor word of a K-major no-swizzle operand at shared address saddr: core matrices 128 B apart along K
__device__ __forceinline__ uint32_t desc_lo(uint32_t saddr) { return ((saddr >> 4) & 0x3FFF) | (8u << 16); }
template <int N, int SBO = 1024> __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t dlo);
template <int SBO> struct M8 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %9;\n"
   "mov.b64 dsc, {%8, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M16 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %13;\n"
   "mov.b64 dsc, {%12, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M24 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %17;\n"
   "mov.b64 dsc, {%16, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M32 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %21;\n"
   "mov.b64 dsc, {%20, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M48 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %29;\n"
   "mov.b64 dsc, {%28, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M64 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %37;\n"
   "mov.b64 dsc, {%36, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M96 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %53;\n"
   "mov.b64 dsc, {%52, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M128 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %69;\n"
   "mov.b64 dsc, {%68, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M40 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %25;\n"
   "mov.b64 dsc, {%24, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M56 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %33;\n"
   "mov.b64 dsc, {%32, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M72 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %41;\n"
   "mov.b64 dsc, {%40, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n72k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M80 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %45;\n"
   "mov.b64 dsc, {%44, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct M88 { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\n.reg .b32 dhi;\nsetp.eq.u32 p, 1, 1;\nmov.b32 dhi, %49;\n"
   "mov.b64 dsc, {%48, dhi};\n"
   "wgmma.mma_async.sync.aligned.m64n88k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43}, {%44, %45, %46, %47}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int N, int SBO> __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t dlo) {
 if constexpr (false) {}
 else if constexpr (N == 72) M72<SBO>::run(d, a, dlo);
 else if constexpr (N == 80) M80<SBO>::run(d, a, dlo);
 else if constexpr (N == 88) M88<SBO>::run(d, a, dlo);
 else if constexpr (N == 8) M8<SBO>::run(d, a, dlo);
 else if constexpr (N == 16) M16<SBO>::run(d, a, dlo);
 else if constexpr (N == 24) M24<SBO>::run(d, a, dlo);
 else if constexpr (N == 32) M32<SBO>::run(d, a, dlo);
 else if constexpr (N == 40) M40<SBO>::run(d, a, dlo);
 else if constexpr (N == 48) M48<SBO>::run(d, a, dlo);
 else if constexpr (N == 56) M56<SBO>::run(d, a, dlo);
 else if constexpr (N == 64) M64<SBO>::run(d, a, dlo);
 else if constexpr (N == 96) M96<SBO>::run(d, a, dlo);
 else if constexpr (N == 128) M128<SBO>::run(d, a, dlo);
}
} // namespace wgr
// moe3: both NVFP4 expert GEMMs in one persistent launch with wgmma. A CTA tile is one (expert pair, 128 packed
// weight rows) over the full K and over ALL of the pair's tokens (N <= NMAX), so each weight is dequantized once per
// pair (moe2 re-dequantizes it for every 8/16-token item). Two consumer warpgroups (64 rows each; warp = one m16
// tile, dequantized into the wgmma A registers in the same fragment order as mma.m16n8k16) run m64nNk16 wgmmas
// with N picked per tile from the pair's token count; the activations (core-matrix layout, K-major) are the B
// operand in shared memory. A producer warp streams stages of two k64 chunks (weights, scales, activations) with
// bulk copies. w2 tiles wait for their pair's w13 tiles (per-pair counters zeroed by route_align).
namespace moe3 {
// silu(x) = x / (1 + exp(-x)), the same formula as SGLang's silu_and_mul and this file's other expert paths (a
// tanh.approx form measured no faster at 128 / 256 tokens: 0.998-1.001)
__device__ __forceinline__ float silu_t(float x) { return x / (1.f + __expf(-x)); }
using namespace moe2;
struct Args {
 const uint8_t* w13; // MT=8 interleaved K-permuted packing (prepare: _pack_moe3): per (128-row unit, k64 chunk) 4096 B codes then 512 B scales
 const float* gs13;
 const uint8_t* w2;
 const float* gs2;
 const __nv_bfloat16* x; // expert input, core-matrix layout (cm_off)
 __nv_bfloat16* inter; // silu(gate) * up, core-matrix layout
 __nv_bfloat16* y; // w2 output [pos][4096]
 int rp8; // position groups of 8 (cm_off stride)
 int k16 = 16; // moe4's dequant scale shift (a parameter: opaque to ptxas, read from the constant bank)
};
constexpr int UPP1 = 8192 / 128, UPP2 = 4096 / 128; // 128-row tiles per pair
constexpr int WB = 8 * 512, SB = 8 * 64; // weights / scales of a 128-row tile per k64 chunk
constexpr int CH = WB + SB; // interleaved chunk
constexpr int KCS = 4; // k64 chunks per stage (4 x 4.6 KB weights: fewer barrier round trips per byte than 2; 8 is worse)
constexpr int KB = KCS / 2; // k128 activation blocks per stage
constexpr int NST = NKC / KCS; // stages per tile
constexpr int CWARPS = 8; // consumer warps
constexpr int HB = 8; // w13 publication barrier slots
template <int NMAX>
struct Lay {
 static constexpr int XB = NMAX * 128; // activations of one k64 chunk
 static constexpr int OX = KCS * CH; // stage: KCS interleaved weight chunks, then the activations (KB k128 blocks)
 static constexpr int XBLK = 2 * XB; // one k128 block of NMAX positions
 static constexpr int STAGE = OX + KCS * XB;
};
constexpr int XSBO = 2 * 1024; // activations: 8-position groups of one k64 chunk are 2 KB apart (cm_off k128 blocks)
// The packing permutes K inside each k64 chunk (prepare): k16 step j, k half kh, lane t, element e of the mma fragment is
// physical column 16 t + 4 j + 2 kh + e, so a lane's 16 values of a row are exactly one NVFP4 scale block (block t): its
// two block scales (rows g, g + 8) are decoded once per chunk instead of once per k16 step (-6 integer ops per chunk;
// measured: -3..-4 us per step at 128 / 256 tokens). The activations use the same permutation (cm_off3).
// A fragments (4 k16 steps) of one m16 tile for one k64 chunk from its codes (16 B per lane) and the block scales of
// rows g (byte 0) and g + 8 (byte 1).
__device__ __forceinline__ void dequant(const uint4 cw, const uint32_t cs, uint32_t (&a)[4][4], const uint32_t k16) {
 // k16 == 16, opaque to ptxas: the shift-add stays an IMAD (FMA pipe), off the ALU pipe that bounds the dequant
 const uint32_t lo = prmt(cs, 0u, 0x4040u) * k16 + 0x74807480u; // row g's scale in both halves
 const uint32_t hi = prmt(cs, 0u, 0x4141u) * k16 + 0x74807480u; // row g + 8's
 const __nv_bfloat162 slo = *reinterpret_cast<const __nv_bfloat162*>(&lo), shi = *reinterpret_cast<const __nv_bfloat162*>(&hi);
#pragma unroll
 for (int j = 0; j < 4; ++j) {
  const uint32_t q = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
  constexpr uint32_t P = 0x81C081C0u;
  uint32_t a0 = q & P;
  uint32_t a1 = rotr(q, 3) & P;
  uint32_t a2 = rotr(q, 6) & P;
  uint32_t a3 = ((q & 0x001B001Bu) * 0x1084u) & P;
  __nv_bfloat162 t0 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a0), slo);
  __nv_bfloat162 t2 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a2), slo);
  __nv_bfloat162 t1 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a1), shi);
  __nv_bfloat162 t3 = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a3), shi);
  a[j][0] = *reinterpret_cast<uint32_t*>(&t0);
  a[j][1] = *reinterpret_cast<uint32_t*>(&t1);
  a[j][2] = *reinterpret_cast<uint32_t*>(&t2);
  a[j][3] = *reinterpret_cast<uint32_t*>(&t3);
 }
}
// Arrive on a barrier only after `dep` is available: dep (computed from registers fed by every smem load of the stage)
// is stored to a scratch word in the same asm block, so ptxas cannot hoist the arrive above the loads' consumers (a bare
// dependency operand is dropped as dead; an arrive between an LDSM and its HMMA let the next copy overwrite the stage)
__device__ __forceinline__ void mbar_arrive_dep(uint64_t* bar, unsigned* scratch, uint32_t dep) {
 asm volatile("st.shared.b32 [%1], %2;\n\tmbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)),
       "r"(smem_u32(scratch)), "r"(dep)
       : "memory");
}
__shared__ unsigned arv_scratch[8]; // per consumer warp (m), written by mbar_arrive_dep, never read
__device__ __forceinline__ void red_release_add(int* p, int v) {
 asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
// One tile (consumer side): the K loop over NST stages, then the epilogue. N: wgmma width (>= the pair's count).
// S divides NST with NST / S even, so every tile starts at ring slot 0 with parity 0: the S stages of a ring round are
// unrolled and their slot addresses, barriers and wgmma descriptors are compile-time offsets.
template <int N, int NMAX, int S>
__device__ __forceinline__ void tile_mma(const uint8_t* smem, uint64_t* full, uint64_t* empty, int m, int lane,
                    bool m1, int tile, int pi, int e, int start, int cnt, const Args& A,
                    unsigned* wloc, const unsigned* wpub, uint64_t* hbar,
                    float (&acc)[NMAX / 2]) {
 constexpr int XB = Lay<NMAX>::XB, STAGE = Lay<NMAX>::STAGE;
 static_assert(NST % S == 0 && (NST / S) % 2 == 0, "ring rounds per tile must be even");
#pragma unroll
 for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
 uint32_t a[2][4][4];
 const uint32_t k16 = 16u + (threadIdx.x >> 10); // 16 (threadIdx.x < 1024)
 const uint8_t* wp = smem + m * 512 + lane * 16; // this lane's codes in slot 0
 const uint8_t* sp = smem + WB + m * 64 + lane * 2; // its rows' block scales (rows g, g + 8)
 const uint32_t d0 = wgr::desc_lo(smem_u32(smem + Lay<NMAX>::OX));
 if constexpr (N == 16) {
  // N = 16 the same way: two n8 groups (XSBO apart), one ldmatrix.x4 per k16 step, one mma per group (two chains).
  // Measured after the K-permuted copy: -1.3 us per step at 128 / 256 tokens (neutral before it); even / odd chains: no gain
  const uint32_t xb = smem_u32(smem + Lay<NMAX>::OX) + ((lane >> 3) & 1) * 128 + (lane >> 4) * XSBO + (lane & 7) * 16;
#pragma unroll 1
  for (int rd = 0; rd < NST / S; ++rd) {
   const uint32_t ph = rd & 1;
#pragma unroll
   for (int s = 0; s < S; ++s) {
    mbar_wait(&full[s], ph);
    uint4 cw[KCS];
    uint32_t cs[KCS];
#pragma unroll
    for (int c = 0; c < KCS; ++c) {
     cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * CH);
     cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * CH);
    }
#pragma unroll
    for (int c = 0; c < KCS; ++c) {
     uint32_t b[4][4];
#pragma unroll
     for (int j = 0; j < 4; ++j) {
      const uint32_t ad = xb + s * STAGE + (c >> 1) * Lay<NMAX>::XBLK + (c & 1) * 1024 + j * 256;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(b[j][0]), "=r"(b[j][1]), "=r"(b[j][2]), "=r"(b[j][3]) : "r"(ad));
     }
     dequant(cw[c], cs[c], a[0], k16);
#pragma unroll
     for (int j = 0; j < 4; ++j) {
      mma_bf16(*reinterpret_cast<float (*)[4]>(acc), a[0][j][0], a[0][j][1], a[0][j][2], a[0][j][3], b[j][0], b[j][1]);
      mma_bf16(*reinterpret_cast<float (*)[4]>(acc + 4), a[0][j][0], a[0][j][1], a[0][j][2], a[0][j][3], b[j][2], b[j][3]);
     }
    }
    // release the stage only once its last mma has its operands: the arrive depends on the accumulators (ptxas
    // otherwise schedules it between the ldmatrix and the mma that consumes it: the next copy could overwrite the
    // activations first - WAR found by dense_engineer's SASS scan)
    __syncwarp();
    if (lane == 0) mbar_arrive_dep(&empty[s], &arv_scratch[m], __float_as_uint(acc[0]) ^ __float_as_uint(acc[7]));
   }
  }
 } else if constexpr (N == 8) {
  // N <= 8 tokens: per-warp mma.sync m16n8k16 instead of the warpgroup m64n8k16 wgmma (whose ~13-16 clock minimum per
  // instruction and fence / commit / wait chain cost more than the 4 x 8 clocks of mma.sync per k64 chunk). B fragments
  // by ldmatrix.x4 from the same core-matrix activations (two k16 steps per load); even / odd k16 steps accumulate
  // separately (shorter dependency chains). Measured in-layer: -1.5 us per step at 128 / 256 tokens; N = 16 / 32 this way: no gain /
  // +5 us.
  float acc2[4] = {0.f, 0.f, 0.f, 0.f};
  const uint32_t xb = smem_u32(smem + Lay<NMAX>::OX) + (lane >> 3) * 128 + (lane & 7) * 16; // matrix lane/8, row lane%8
#pragma unroll 1
  for (int rd = 0; rd < NST / S; ++rd) {
   const uint32_t ph = rd & 1;
#pragma unroll
   for (int s = 0; s < S; ++s) {
    mbar_wait(&full[s], ph);
    uint4 cw[KCS];
    uint32_t cs[KCS];
#pragma unroll
    for (int c = 0; c < KCS; ++c) {
     cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * CH);
     cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * CH);
    }
#pragma unroll
    for (int c = 0; c < KCS; ++c) {
     uint32_t b[2][4];
#pragma unroll
     for (int h = 0; h < 2; ++h) { // k16 steps 2h, 2h + 1: matrices (k 0-7, k 8-15) of each
      const uint32_t ad = xb + s * STAGE + (c >> 1) * Lay<NMAX>::XBLK + (c & 1) * 1024 + h * 512;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
            : "=r"(b[h][0]), "=r"(b[h][1]), "=r"(b[h][2]), "=r"(b[h][3]) : "r"(ad));
     }
     dequant(cw[c], cs[c], a[0], k16);
#pragma unroll
     for (int j = 0; j < 4; ++j) {
      float (&d)[4] = (j & 1) ? acc2 : *reinterpret_cast<float (*)[4]>(acc);
      mma_bf16(d, a[0][j][0], a[0][j][1], a[0][j][2], a[0][j][3], b[j >> 1][(j & 1) * 2], b[j >> 1][(j & 1) * 2 + 1]);
     }
    }
    __syncwarp(); // as above: the arrive waits for the last mma's operands (accumulator dependency)
    if (lane == 0) mbar_arrive_dep(&empty[s], &arv_scratch[m], __float_as_uint(acc[0]) ^ __float_as_uint(acc2[3]));
   }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) acc[i] += acc2[i];
 } else {
#pragma unroll 1
 for (int rd = 0; rd < NST / S; ++rd) {
  const uint32_t ph = rd & 1;
#pragma unroll
  for (int s = 0; s < S; ++s) {
   mbar_wait(&full[s], ph);
   uint4 cw[KCS];
   uint32_t cs[KCS];
#pragma unroll
   for (int c = 0; c < KCS; ++c) { // all chunks' fragments up front (one smem latency per stage)
    cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * CH);
    cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * CH);
   }
#pragma unroll
   for (int c = 0; c < KCS; ++c) {
    dequant(cw[c], cs[c], a[c & 1], k16);
    wgr::fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgr::mma<N, XSBO>(acc, a[c & 1][j], d0 + ((s * STAGE + (c >> 1) * Lay<NMAX>::XBLK + (c & 1) * 1024 + j * 256) >> 4));
    wgr::commit();
    wgr::wait<1>(); // the previous chunk's group is done: its A registers (and at c == 0 its stage) are free
    if (c == 0 && (s > 0 || rd > 0)) {
     __syncwarp();
     if (lane == 0) mbar_arrive(&empty[s > 0 ? s - 1 : S - 1]);
    }
   }
  }
 }
 wgr::wait<0>();
 __syncwarp();
 if (lane == 0) mbar_arrive(&empty[S - 1]);
 }
 const int g = lane >> 2, t = lane & 3;
 if (m1) {
  const float sc = A.gs13[e] * 8192.f; // 2^13 (the dequant's 2^113 bias, see moe2)
  const int f = tile * 64 + m * 8 + g;
  // lanes g, g ^ 1 swap one value: the even lane stores (k, k + 1) of position 2t, the odd one of 2t + 1, so one
  // 4-byte store per lane covers a whole 128-byte core matrix per instruction (was 2 x 2-byte half-sector stores)
  const bool odd = g & 1;
#pragma unroll
  for (int jb = 0; jb < N / 8; ++jb) {
   float v[2];
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const float gb = __bfloat162float(__float2bfloat16(acc[4 * jb + h] * sc));
    const float ub = __bfloat162float(__float2bfloat16(acc[4 * jb + 2 + h] * sc));
    v[h] = silu_t(gb) * ub;
   }
   const float r = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
   const int col = jb * 8 + 2 * t + odd;
   if (col < cnt)
    *reinterpret_cast<__nv_bfloat162*>(A.inter + cm_off(start + col, f & ~1, A.rp8)) =
      odd ? __floats2bfloat162_rn(r, v[1]) : __floats2bfloat162_rn(v[0], r);
  }
  // publish through the release warp: arrive (release.cta) on the slot of this warp's k-th w13 tile; the release warp
  // does the gpu-scope release for all 8 warps. A gpu-scope release here made the warp wait for its scattered stores
  // to be acknowledged (~1.5 us per w13 tile under the weight streams, per-tile trace).
  __syncwarp();
  if (lane == 0) {
   const unsigned k = (*wloc)++;
   if (k >= HB) // the slot's previous use (tile k - HB) must be published (practically never waits)
    while (*reinterpret_cast<const volatile unsigned*>(wpub) + HB <= k) __nanosleep(64);
   mbar_arrive(hbar + (k % HB));
  }
 } else {
  const float sc = A.gs2[e] * 8192.f;
  const int f = tile * 128 + m * 16 + g;
#pragma unroll
  for (int jb = 0; jb < N / 8; ++jb) {
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int col = jb * 8 + 2 * t + h;
    if (col < cnt) {
     A.y[(size_t)(start + col) * KDIM + f] = __float2bfloat16(acc[4 * jb + h] * sc);
     A.y[(size_t)(start + col) * KDIM + f + 8] = __float2bfloat16(acc[4 * jb + 2 + h] * sc);
    }
   }
  }
 }
}
// Tiles 0 .. np*UPP1-1: w13 (pair-major), then np*UPP2 w2 tiles. Grid = co-resident CTAs; every CTA takes its w13
// tiles before its w2 tiles, so the w2 producers' waits always resolve.
template <int NMAX, int S>
__global__ void __launch_bounds__(384, 1) moe3_fused(Args A, Work w, int* __restrict__ done) {
 constexpr int STAGE = Lay<NMAX>::STAGE;
 extern __shared__ __align__(128) uint8_t smem[];
 uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * STAGE);
 uint64_t* empty = full + S;
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x == 0) {
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], CWARPS);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 // w13 publication: consumer warp m arrives on hbar[k % HB] after the stores of its k-th w13 tile (mbarrier arrive =
 // release at CTA scope); the release warp waits for the slot's phase, then adds CWARPS to the pair's counter with one
 // gpu-scope release, which is cumulative over the stores it observed through the barrier (the CUTLASS semaphore
 // pattern: CTA barrier, then one thread's red.release.gpu), and counts the tile in w13pub (frees the slot).
 __shared__ __align__(8) uint64_t hbar[HB];
 __shared__ unsigned w13loc[CWARPS]; // consumer warp m's w13 tiles so far
 __shared__ unsigned w13pub; // w13 tiles published by the release warp
 if (threadIdx.x == 0) {
  for (int i = 0; i < HB; ++i) mbar_init(&hbar[i], CWARPS);
  w13pub = 0;
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 if (threadIdx.x < CWARPS) w13loc[threadIdx.x] = 0;
 __syncthreads();
 const int np = *w.npairs; // route_align's work list (two kernels back: complete before this launch)
 const int total1 = np * UPP1, total = total1 + np * UPP2;
 // Tiles run in the pairs' descending token count (stable; every CTA computes the same order): the wide, slower
 // tiles go in the early rounds and the last rounds hold the narrowest w2 tiles, so the CTAs finish closer together.
 __shared__ int ord[128];
 const bool sorted = np <= 128;
 if (sorted) {
  for (int i = threadIdx.x; i < np; i += blockDim.x) {
   const int ci = w.pairs[i].z;
   int r = 0;
   for (int j = 0; j < np; ++j) {
    const int cj = w.pairs[j].z;
    r += cj > ci || (cj == ci && j < i);
   }
   ord[r] = i;
  }
  __syncthreads();
 }
 if (warp >= CWARPS) { // producer warpgroup (one thread works)
  asm volatile("setmaxnreg.dec.sync.aligned.u32 40;");
  if (warp == CWARPS && lane == 0) {
   const uint64_t pol = policy_evict_first();
   int it = 0;
   // weights and scales of the first S stages before the dependency wait (static data)
   for (int u = blockIdx.x; u < total && it < S; u += gridDim.x) {
    const bool m1 = u < total1;
    const int uu = m1 ? u : u - total1, upp = m1 ? UPP1 : UPP2;
    const int pr0 = uu / upp, tile = uu - pr0 * upp;
    const int pi = sorted ? ord[pr0] : pr0;
    const int4 pr = w.pairs[pi];
    const int n8 = (pr.z + 7) >> 3;
    const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + ((size_t)pr.x * upp + tile) * NKC * CH;
    for (int sl = 0; sl < NST && it < S; ++sl, ++it) {
     uint8_t* st = smem + it * STAGE;
     mbar_expect_tx(&full[it], KCS * (CH + n8 * 1024));
     bulk_g2s_ef(st, wsrc + (size_t)sl * KCS * CH, KCS * CH, &full[it], pol);
    }
   }
   pdl_wait();
   it = 0;
   for (int u = blockIdx.x; u < total; u += gridDim.x) {
    const bool m1 = u < total1;
    const int uu = m1 ? u : u - total1, upp = m1 ? UPP1 : UPP2;
    const int pr0 = uu / upp, tile = uu - pr0 * upp;
    const int pi = sorted ? ord[pr0] : pr0;
    const int4 pr = w.pairs[pi];
    const int n8 = (pr.z + 7) >> 3;
    const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + ((size_t)pr.x * upp + tile) * NKC * CH;
    const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(m1 ? A.x : A.inter) + (size_t)(pr.y >> 3) * 2048;
    bool ready = m1;
    for (int sl = 0; sl < NST; ++sl, ++it) {
     const int s = it % S;
     uint8_t* st = smem + s * STAGE;
     if (it >= S) {
      mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
      mbar_expect_tx(&full[s], KCS * (CH + n8 * 1024));
      bulk_g2s_ef(st, wsrc + (size_t)sl * KCS * CH, KCS * CH, &full[s], pol);
     }
     if (!ready) { // w2 tile: its activations are this pair's w13 output
      while (ld_acquire(done + pi) < UPP1 * CWARPS) __nanosleep(100);
      asm volatile("fence.proxy.async.global;" ::: "memory");
      ready = true;
     }
     // this k128 step of the pair's activations: one block (cm_off)
#pragma unroll
     for (int b = 0; b < KB; ++b)
      bulk_g2s(st + Lay<NMAX>::OX + b * Lay<NMAX>::XBLK, xsrc + (size_t)(sl * KB + b) * A.rp8 * 2048, n8 * 2048, &full[s]);
    }
   }
  } else if (warp == CWARPS + 1 && lane == 0) { // release warp: the CTA's w13 tiles in its static order
   unsigned k = 0;
   for (int u = blockIdx.x; u < total1; u += gridDim.x, ++k) {
    const int pr0 = u / UPP1;
    const int pi = sorted ? ord[pr0] : pr0;
    mbar_wait(&hbar[k % HB], (k / HB) & 1);
    red_release_add(done + pi, CWARPS); // the w2 producers wait for UPP1 * CWARPS
    *reinterpret_cast<volatile unsigned*>(&w13pub) = k + 1;
   }
  }
  return;
 }
 asm volatile("setmaxnreg.inc.sync.aligned.u32 232;");
 pdl_wait();
 pdl_trigger();
 float acc[NMAX / 2]; // shared by every width (each inlined width with its own array costs registers)
 const int m = warp; // m16 tile of the 128-row tile: warpgroup warp >> 2 owns rows 64*(warp>>2) ..
 for (int u = blockIdx.x; u < total; u += gridDim.x) {
  const bool m1 = u < total1;
  const int uu = m1 ? u : u - total1, upp = m1 ? UPP1 : UPP2;
  const int pr0 = uu / upp, tile = uu - pr0 * upp;
  const int pi = sorted ? ord[pr0] : pr0;
  const int4 pr = w.pairs[pi];
  const int n = pr.z;
#define MOE3_T(NN) tile_mma<(NN < NMAX ? NN : NMAX), NMAX, S>(smem, full, empty, m, lane, m1, tile, pi, pr.x, pr.y, n, A, &w13loc[m], &w13pub, hbar, acc)
  // wgmma width: tensor time ~ max(N, 26) / 2 cycles per m64nNk16, so pick the smallest width that covers n
  // (tensor time ~ max(16, N/2) clk per m64nNk16 but a wider tile costs dequant-overlap too: measured, N=8 tiles run
  // ~11% faster than at N=16; a separate N=48 path cost more in code size than it saved)
  if (n <= 8) MOE3_T(8);
  else if (n <= 16) MOE3_T(16);
  else if (n <= 32) MOE3_T(32);
  else if (NMAX <= 64 || n <= 64) MOE3_T(64);
  else if (n <= 96) MOE3_T(96);
  else MOE3_T(128);
#undef MOE3_T
 }
}
} // namespace moe3
// moe4: moe3's GEMMs (both NVFP4 expert GEMMs in one persistent launch, a work item's weights dequantized once for all
// its tokens) at TWO CTAs per SM (320 threads, 96 registers: twice the resident consumer warps to hide the dequant
// chains) with stages of two k64 chunks in 4-deep rings, and a dynamic schedule:
// - an expert's items are re-split evenly (ceil(c / 64) items of ~c / nk tokens instead of 64 + remainder);
// - per GEMM the 128-row tiles are claimed from a global counter in width-class order (widest first), the next claim
//   issued while the current tile streams, so the CTAs end together; consumers run one loop per (GEMM, width class)
//   (a loop whose back-edge joins two wgmma widths makes ptxas serialize them);
// - the narrowest class's w2 tiles are claimed as K halves (the last few items as K quarters), added into an FP32 y
//   that the item's w13 epilogue zeroes.
// The schedule follows the peer MoE team's moe_wg (eat_moe v7e); tiles, packing and layouts are moe3's.
#define B2_PRE 2
namespace moe4 {
// moe4 (W = false) and moe4w (W = true: moe4 plus the wide-item path, see MOE4W in kernel_fn) share this source;
// `if constexpr (W)` marks where moe4w differs.
using namespace moe2;
using moe3::Args;
using moe3::CH;
using moe3::WB;
using moe3::XSBO;
using moe3::UPP1;
using moe3::UPP2;
constexpr int KCS = 2; // k64 chunks per stage
constexpr int KB = KCS / 2; // k128 x blocks per stage
constexpr int NST = NKC / KCS; // stages per tile
constexpr int CWARPS = 8; // consumer warps
// + a producer warp + a release warp (publishes w13 tiles at gpu scope, off the consumers' path)
constexpr int NTHREADS = 320;
constexpr int HB = 8; // w13 publication slots
struct SmemCtrl { // consolidated static shared control block (single base pointer + nh for STACK:0)
 uint64_t hbar[HB];
 uint64_t qfull[2], qempty[2];
 int hitem[HB];
 unsigned wloc[CWARPS];
 volatile unsigned wpub;
 int q[2];
 int nh;
};
// width classes of 8; moe4: class 0 = 64; moe4w: first the W classes 65..WMAX (one k64 chunk per stage), then 64 .. 8
constexpr int CSZ = 8;
constexpr int WMAX = MOE4_WMAX;
template <bool W> constexpr int NCW = W && WMAX > 64 ? (WMAX - 64) / CSZ : 0;
template <bool W> constexpr int NC = NCW<W> + 64 / CSZ;
template <bool W> constexpr int FS = NC<W> - 1; // the narrowest class: w2 as K pieces; moe4w (N2T): 256-row double tiles
__host__ __device__ constexpr int cls_width(int c) { return c < NCW<true> ? WMAX - CSZ * c : CSZ * (NC<true> - c); }
__device__ __forceinline__ int width_cls(int w) { return w > 64 ? (WMAX - w) / CSZ : NC<true> - 1 - min((w - 1) / CSZ, 64 / CSZ - 1); }
__host__ __device__ constexpr int w_box(int c) { return (cls_width(c) / 8) * 1024; } // W class activation box bytes
constexpr int UPP1D = UPP1 / 2, UPP2D = UPP2 / 2; // N2T: double tiles per item, two narrowest classes
constexpr int ND = NC<true> - 2; // N2T16: first double-tile class
constexpr int MAXI = 256; // items in smem
// one bf16x2 scale register for rows g, g + 8 (lo / hi half)
__device__ __forceinline__ uint32_t hmul2_h0(uint32_t a, uint32_t s) {
 uint32_t r;
 asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {l, l};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
 return r;
}
__device__ __forceinline__ uint32_t hmul2_h1(uint32_t a, uint32_t s) {
 uint32_t r;
 asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {h, h};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
 return r;
}
// moe3::dequant with both rows' scales in one register
__device__ __forceinline__ void dequant(const uint4 cw, const uint32_t cs, uint32_t (&a)[4][4], const uint32_t k16) {
 const uint32_t sb = prmt(cs, 0u, 0x4140u) * k16 + 0x74807480u; // (row g, row g + 8 scales)
#pragma unroll
 for (int j = 0; j < 4; ++j) {
  const uint32_t q = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
  constexpr uint32_t P = 0x81C081C0u;
  a[j][0] = hmul2_h0(q & P, sb);
  a[j][1] = hmul2_h1(rotr(q, 3) & P, sb);
  a[j][2] = hmul2_h0(rotr(q, 6) & P, sb);
  a[j][3] = hmul2_h1(((q & 0x001B001Bu) * 0x1084u) & P, sb);
 }
}
#define DEQ dequant
// lane 0 of a converged warp arrives on bar (predicated: no branch, no __syncwarp)
__device__ __forceinline__ void arrive_l0(uint64_t* bar, int lane) {
 asm volatile("{\n .reg .pred p;\n setp.eq.u32 p, %1, 0;\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\n}" ::"r"(smem_u32(bar)), "r"(lane) : "memory");
}
template <int NMAX>
struct Lay {
 static constexpr int OX = KCS * CH; // stage: KCS weight chunks, then activations
 static constexpr int XBLK = (NMAX / 8) * 2048; // k128 block of NMAX positions
 static constexpr int STAGE = OX + KB * XBLK;
};
// One tile piece (consumer): nst stages (even ring rounds from slot 0), then the epilogue.
template <int N, int NMAX, int S, bool W>
__device__ __forceinline__ void tile_mma(const uint8_t* smem, uint64_t* full, uint64_t* empty, int m, int lane, bool m1,
                    int tile, int ii, int e, int start, int cnt, const Args& A, float* yf,
                    int nst, bool split, float (&acc)[W ? MOE4_ACCN : NMAX / 2], SmemCtrl& sc_ctrl) {
 constexpr int STAGE = Lay<NMAX>::STAGE, OX = Lay<NMAX>::OX;
 constexpr bool DBL = W && (N == 8 || N == 16); // moe4w N2T double tile (tiles 2 tile, 2 tile + 1; x at 2 OX)
 constexpr int NA = DBL ? N : N / 2; // accumulators per chain
#pragma unroll
 for (int i = 0; i < NA; ++i) acc[i] = 0.f;
 const uint32_t k16 = (uint32_t)A.k16; // 16 (16 + (tid >> 10) was rematerialized at every chunk: S2R + LEA.HI)
 const uint8_t* wp = smem + m * 512 + lane * 16;
 const uint8_t* sp = smem + WB + m * 64 + lane * 2;
 if constexpr (N > 64) {
  // W class: one k64 chunk per stage (weights at the stage start; activations at OX, 12 position groups x 1 KB,
  // SBO 1 KB): one pass over the expert's weights for all its (<= WMAX) routes. One A register set (48 accumulators
  // leave no room for two without serializing every wgmma), so each stage's group completes before the next dequant.
  uint32_t a[4][4];
  const uint32_t d0 = wgr::desc_lo(smem_u32(smem + OX));
#pragma unroll 1
  for (int rd = 0; rd < nst / S; ++rd) {
   const uint32_t ph = rd & 1;
#pragma unroll
   for (int s = 0; s < S; ++s) {
    mbar_wait(&full[s], ph);
    const uint4 cw = *reinterpret_cast<const uint4*>(wp + s * STAGE);
    const uint32_t cs = *reinterpret_cast<const uint16_t*>(sp + s * STAGE);
    DEQ(cw, cs, a, k16);
    wgr::fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgr::mma<N, 1024>(acc, a[j], d0 + ((s * STAGE + j * 256) >> 4));
    wgr::commit();
    wgr::wait<0>();
    arrive_l0(&empty[s], lane); // (the wgmma read the stage)
   }
  }
 } else if constexpr (N <= 8) {
  // mma.sync per warp; a stage is released once its loads are in registers
  float acc2[NA]; // odd k16 steps: second chain
#pragma unroll
  for (int i = 0; i < NA; ++i) acc2[i] = 0.f;
  const uint32_t xb = N == 16 ? smem_u32(smem + (DBL ? 2 * OX : OX)) + ((lane >> 3) & 1) * 128 + (lane >> 4) * XSBO + (lane & 7) * 16
                : smem_u32(smem + (DBL ? 2 * OX : OX)) + (lane >> 3) * 128 + (lane & 7) * 16;
#pragma unroll 1
  for (int rd = 0; rd < nst / S; ++rd) {
   const uint32_t ph = rd & 1;
#pragma unroll
   for (int s = 0; s < S; ++s) {
    mbar_wait(&full[s], ph);
    uint4 cw[KCS];
    uint32_t cs[KCS];
#pragma unroll
    for (int c = 0; c < KCS; ++c) {
     cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * CH);
     cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * CH);
    }
    uint4 cwb[KCS];
    uint32_t csb[KCS];
    if constexpr (DBL) { // second tile's codes + scales (at OX)
#pragma unroll
     for (int c = 0; c < KCS; ++c) {
      cwb[c] = *reinterpret_cast<const uint4*>(wp + OX + s * STAGE + c * CH);
      csb[c] = *reinterpret_cast<const uint16_t*>(sp + OX + s * STAGE + c * CH);
     }
    }
    
#pragma unroll
    for (int c = 0; c < KCS; ++c) {
     uint32_t b[4][4];
     if constexpr (N == 16) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
       const uint32_t ad = xb + s * STAGE + (c >> 1) * Lay<NMAX>::XBLK + (c & 1) * 1024 + j * 256;
       asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[j][0]), "=r"(b[j][1]), "=r"(b[j][2]), "=r"(b[j][3]) : "r"(ad));
      }
     } else {
#pragma unroll
      for (int h = 0; h < 2; ++h) {
       const uint32_t ad = xb + s * STAGE + (c >> 1) * Lay<NMAX>::XBLK + (c & 1) * 1024 + h * 512;
       asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(b[h][0]), "=r"(b[h][1]), "=r"(b[h][2]), "=r"(b[h][3]) : "r"(ad));
      }
     }
     
     uint32_t a[4][4];
     DEQ(cw[c], cs[c], a, k16);
#pragma unroll
     for (int j = 0; j < 4; ++j) {
      float(&d0)[4] = *reinterpret_cast<float(*)[4]>((j & 1) ? acc2 : acc);
      if constexpr (N == 16) {
       float(&d1)[4] = *reinterpret_cast<float(*)[4]>(((j & 1) ? acc2 : acc) + 4);
       mma_bf16(d0, a[j][0], a[j][1], a[j][2], a[j][3], b[j][0], b[j][1]);
       mma_bf16(d1, a[j][0], a[j][1], a[j][2], a[j][3], b[j][2], b[j][3]);
      } else {
       mma_bf16(d0, a[j][0], a[j][1], a[j][2], a[j][3], b[j >> 1][(j & 1) * 2], b[j >> 1][(j & 1) * 2 + 1]);
      }
     }
     if constexpr (DBL) { // second tile, same activation fragments
      uint32_t ab[4][4];
      DEQ(cwb[c], csb[c], ab, k16);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
       float(&d1)[4] = *reinterpret_cast<float(*)[4]>(((j & 1) ? acc2 : acc) + N / 2);
       if constexpr (N == 16) {
        float(&d2)[4] = *reinterpret_cast<float(*)[4]>(((j & 1) ? acc2 : acc) + N / 2 + 4);
        mma_bf16(d1, ab[j][0], ab[j][1], ab[j][2], ab[j][3], b[j][0], b[j][1]);
        mma_bf16(d2, ab[j][0], ab[j][1], ab[j][2], ab[j][3], b[j][2], b[j][3]);
       } else {
        mma_bf16(d1, ab[j][0], ab[j][1], ab[j][2], ab[j][3], b[j >> 1][(j & 1) * 2], b[j >> 1][(j & 1) * 2 + 1]);
       }
      }
     }
    }
    arrive_l0(&empty[s], lane); // the stage goes back after its last mma (which read its operands at issue)
   }
  }
#pragma unroll
  for (int i = 0; i < NA; ++i) acc[i] += acc2[i];
 } else {
  uint32_t a[2][4][4];
  const uint32_t d0 = wgr::desc_lo(smem_u32(smem + (DBL ? 2 * OX : OX)));
#pragma unroll 1
  for (int rd = 0; rd < nst / S; ++rd) {
   const uint32_t ph = rd & 1;
#pragma unroll
   for (int s = 0; s < S; ++s) {
    mbar_wait(&full[s], ph);
    uint4 cw[KCS], cwb[DBL ? KCS : 1];
    uint32_t cs[KCS], csb[DBL ? KCS : 1];
#pragma unroll
    for (int c = 0; c < KCS; ++c) {
     cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * CH);
     cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * CH);
     if constexpr (DBL) {
      cwb[c] = *reinterpret_cast<const uint4*>(wp + OX + s * STAGE + c * CH);
      csb[c] = *reinterpret_cast<const uint16_t*>(sp + OX + s * STAGE + c * CH);
     }
    }
#pragma unroll
    for (int c = 0; c < KCS; ++c) {
     const uint32_t dx = d0 + ((s * STAGE + (c >> 1) * Lay<NMAX>::XBLK + (c & 1) * 1024) >> 4);
     DEQ(cw[c], cs[c], a[DBL ? 0 : (c & 1)], k16);
     wgr::fence();
#pragma unroll
     for (int j = 0; j < 4; ++j) wgr::mma<N, XSBO>(acc, a[DBL ? 0 : (c & 1)][j], dx + (j << 4));
     wgr::commit();
     wgr::wait<1>(); // previous group done: its registers (c == 0: previous stage) free
     if (c == 0 && (s > 0 || rd > 0)) arrive_l0(&empty[s > 0 ? s - 1 : S - 1], lane); // (its groups are done)
     if constexpr (DBL) {
      DEQ(cwb[c], csb[c], a[1], k16);
      wgr::fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgr::mma<N, XSBO>(acc + N / 2, a[1][j], dx + (j << 4));
      wgr::commit();
      wgr::wait<1>();
     }
    }
   }
  }
  wgr::wait<0>();
  arrive_l0(&empty[S - 1], lane);
 }
 const int g = lane >> 2, t = lane & 3;
 constexpr int NT = DBL ? 2 : 1; // tiles in this unit (moe4w N2T: a double tile)
 if (m1) {
  const float sc = A.gs13[e] * 8192.f; // 2^13 (dequant's 2^113 bias, see moe2)
#pragma unroll
  for (int tt = 0; tt < NT; ++tt) {
   const int f = (DBL ? 2 * tile + tt : tile) * 64 + m * 8 + g;
   const bool odd = g & 1; // lanes g, g ^ 1 swap one value: one 4-byte store per lane per core matrix
   const float* ac = acc + (N / 2) * tt;
#pragma unroll
   for (int jb = 0; jb < N / 8; ++jb) {
    float v[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const float gb = __bfloat162float(__float2bfloat16(ac[4 * jb + h] * sc));
     const float ub = __bfloat162float(__float2bfloat16(ac[4 * jb + 2 + h] * sc));
     v[h] = moe3::silu_t(gb) * ub;
    }
    const float r = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const int col = jb * 8 + 2 * t + odd;
    if (col < cnt)
     *reinterpret_cast<__nv_bfloat162*>(A.inter + cm_off(start + col, f & ~1, A.rp8)) =
       odd ? __floats2bfloat162_rn(r, v[1]) : __floats2bfloat162_rn(v[0], r);
    if (split) { // w2 K pieces accumulate into y: zero its rows
#pragma unroll
     for (int h = 0; h < 2; ++h)
      if (jb * 8 + 2 * t + h < cnt) yf[(size_t)(start + jb * 8 + 2 * t + h) * KDIM + f] = 0.f;
    }
   }
  }
  __syncwarp();
  if (lane == 0) { // hand off to the release warp (mbarrier arrive: CTA-scope release)
   const unsigned k = sc_ctrl.wloc[m]++;
   if (k >= HB) // slot's previous use must be published
    while (sc_ctrl.wpub + HB <= k) __nanosleep(64);
   if (m == 0) sc_ctrl.hitem[k % HB] = DBL ? (ii | 0x40000000) : ii; // N2T: a double tile counts twice
   mbar_arrive(&sc_ctrl.hbar[k % HB]);
  }
 } else {
  const float sc = A.gs2[e] * 8192.f;
#pragma unroll
  for (int tt = 0; tt < NT; ++tt) {
   const int f = (DBL ? 2 * tile + tt : tile) * 128 + m * 16 + g;
   const float* ac = acc + (N / 2) * tt;
#pragma unroll
   for (int jb = 0; jb < N / 8; ++jb) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const int col = jb * 8 + 2 * t + h;
     if (col < cnt) {
      float* yp = yf + (size_t)(start + col) * KDIM + f;
      if (split) {
       atomicAdd(yp, ac[4 * jb + h] * sc);
       atomicAdd(yp + 8, ac[4 * jb + 2 + h] * sc);
      } else {
       yp[0] = ac[4 * jb + h] * sc;
       yp[8] = ac[4 * jb + 2 + h] * sc;
      }
     }
    }
   }
  }
 }
}
// Grid = 2 x SMs co-resident CTAs (the w2 producers wait on other CTAs' w13 tiles). ctr: 2 zeroed claim counters.
// W = true (moe4w): the 8 activation tensor maps of the W classes (x, inter per class); moe4: empty placeholders.
struct NoMap {};
template <bool W> using Map = std::conditional_t<W, CUtensorMap, NoMap>;
template <int NMAX, int S, bool W>
__global__ void __launch_bounds__(NTHREADS, 2) moe4_fused(Args A, Work w, float* __restrict__ yf, int* __restrict__ done,
                             int* __restrict__ ctr, const __grid_constant__ Map<W> xmap,
                             const __grid_constant__ Map<W> imap,
                             const __grid_constant__ Map<W> xmap1, const __grid_constant__ Map<W> imap1,
                             const __grid_constant__ Map<W> xmap2, const __grid_constant__ Map<W> imap2,
                             const __grid_constant__ Map<W> xmap3, const __grid_constant__ Map<W> imap3) {
 constexpr int NC = moe4::NC<W>, FS = moe4::FS<W>, NCW = moe4::NCW<W>;
 constexpr int STAGE = Lay<NMAX>::STAGE, OX = Lay<NMAX>::OX;
 static_assert(NST % S == 0 && (NST / S) % 2 == 0 && (NST / 4 / S) % 2 == 0, "pieces must be even ring rounds");
 extern __shared__ __align__(128) uint8_t smem[];
 uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * STAGE);
 uint64_t* empty = full + S;
 static_assert(MAXI <= NTHREADS, "the prologue loads the work list with one entry per thread");
 __shared__ int4 items[MAXI]; // (expert, start, count, class)
 __shared__ int ord[MAXI];
 __shared__ int s_cit[NC + 1]; // items before class c
 __shared__ __align__(16) SmemCtrl sc;
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x == 0) {
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], CWARPS);
  }
  for (int i = 0; i < 2; ++i) {
   mbar_init(&sc.qfull[i], 1);
   mbar_init(&sc.qempty[i], CWARPS);
  }
  for (int i = 0; i < HB; ++i) mbar_init(&sc.hbar[i], CWARPS);
  sc.wpub = 0;
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 if (threadIdx.x < CWARPS) sc.wloc[threadIdx.x] = 0;
 // route_align's work list (complete: two kernels back): pairs = an expert's consecutive PC-token chunks (moe4w:
 // WMAX); re-split each expert's c tokens into nk = ceil(c / PC) items of ~c / nk (multiples of 8).
 constexpr int PC = W ? WMAX : 64;
 int np;
 if (w.cap > 0) { // RTN: chunks at e * cap (final: every RTN CTA's count atomics returned before its trigger)
  __shared__ int s_np;
  if (threadIdx.x < 32) {
   const int ln = threadIdx.x;
   const int c = __ldcg(w.ecnt + ln), nch = (c + PC - 1) / PC;
   int pc = nch;
#pragma unroll
   for (int d = 1; d < 32; d <<= 1) {
    const int b = __shfl_up_sync(0xffffffffu, pc, d);
    if (ln >= d) pc += b;
   }
   const int oc = pc - nch;
   for (int k = 0; k < nch; ++k)
    if (oc + k < MAXI) items[oc + k] = make_int4(ln, ln * w.cap + k * PC, min(PC, c - k * PC), 0);
   if (ln == 31) s_np = pc;
  }
  __syncthreads();
  np = s_np;
 } else {
  np = *w.npairs;
  if (threadIdx.x < MAXI && threadIdx.x < w.pairs_cap) items[threadIdx.x] = w.pairs[threadIdx.x];
  __syncthreads();
 }
 int4 itv[(MAXI + NTHREADS - 1) / NTHREADS];
#pragma unroll
 for (int q = 0; q < (MAXI + NTHREADS - 1) / NTHREADS; ++q) {
  const int i = threadIdx.x + q * NTHREADS;
  if (i >= np) continue;
  const int4 p = items[i];
  int f = i, l = i;
  while (f > 0 && items[f - 1].x == p.x) --f;
  while (l + 1 < np && items[l + 1].x == p.x) ++l;
  const int nk = l - f + 1, o = items[f].y, c = (nk - 1) * PC + items[l].z;
  const int n8 = (c + 7) >> 3;
  const int wmax = nk <= 8 ? min(c, 8 * ((n8 + nk - 1) / nk)) : PC; // (nk <= 8: no empty items)
  const int k = i - f, st = o + k * wmax;
  itv[q] = make_int4(p.x, st, min(wmax, c - k * wmax), W ? width_cls(wmax) : NC - 1 - min((wmax - 1) / CSZ, NC - 1));
 }
 __syncthreads();
#pragma unroll
 for (int q = 0; q < (MAXI + NTHREADS - 1) / NTHREADS; ++q)
  if (threadIdx.x + q * NTHREADS < np) items[threadIdx.x + q * NTHREADS] = itv[q];
 __syncthreads();
 for (int i = threadIdx.x; i < np; i += blockDim.x) { // class-ordered (stable)
  const int ci = items[i].w;
  int r = 0;
  for (int j = 0; j < np; ++j) {
   const int cj = items[j].w;
   r += cj < ci || (cj == ci && j < i);
  }
  ord[r] = i;
 }
 if (threadIdx.x <= NC) {
  int n = 0;
  for (int j = 0; j < np; ++j) n += items[j].w < (int)threadIdx.x;
  s_cit[threadIdx.x] = n;
 }
 __syncthreads();
 // last nq narrowest-class items: w2 as K quarters, the rest of the class as halves
 const int nfs = s_cit[NC] - s_cit[FS];
 const int nq = min(nfs, ((int)gridDim.x + 4 * (W ? UPP2D : UPP2) - 1) / (4 * (W ? UPP2D : UPP2)));
 auto tst0 = [&](int ph, int c) { // first tile of class c, GEMM ph (moe4w N2T: from class ND in double tiles)
  if constexpr (W) {
   const int cc = c < ND ? c : ND, cd = c > ND ? c : ND; // whole tiles below ND, double tiles from ND on
   return ph ? UPP2 * s_cit[cc] + UPP2D * (s_cit[cd] - s_cit[ND]) + (c > FS ? UPP2D * (nfs + 2 * nq) : 0)
        : UPP1 * s_cit[cc] + UPP1D * (s_cit[cd] - s_cit[ND]);
  } else {
   return ph ? UPP2 * (s_cit[c] + (c > FS ? nfs + 2 * nq : 0)) : UPP1 * s_cit[c];
  }
 };
 const int total1 = tst0(0, NC), total2 = tst0(1, NC);
 // class start tiles per GEMM, once: the lookups below run in the producer thread and at every consumer tile switch
 // (in situ the producer's decode took 1.5-8 us per tile as a dependent chain of shared loads; the ring drained)
 __shared__ int s_tst[2][NC + 1];
 if (threadIdx.x < 2 * (NC + 1)) s_tst[threadIdx.x / (NC + 1)][threadIdx.x % (NC + 1)] = tst0(threadIdx.x / (NC + 1), threadIdx.x % (NC + 1));
 if (threadIdx.x == 0) sc.nh = nfs - nq;
 __syncthreads();
 auto tst = [&](int ph, int c) { return s_tst[ph][c]; };
 // first-wave mixing: with >= 2 tiles per CTA the last nback CTAs start on the narrowest class's last w13 tiles
 // (wide compute-heavy + narrow stream-bound tiles in the first wave: -0.4..-3.0 us)
 const int nback = total1 >= 2 * (int)gridDim.x ? min((int)gridDim.x / 2, (W ? UPP1D : UPP1) * nfs) : 0;
 const int front_end = total1 - nback, gfront = (int)gridDim.x - nback;
 const int t0 = (int)blockIdx.x >= gfront ? total1 - 1 - ((int)blockIdx.x - gfront) : (int)blockIdx.x;
 // TL3: after its first tile a CTA claims by SM role: list A = classes wider than 16 (W / mid), list B = widths <= 16;
 // SMs with %smid < KA[ph] take A then B, the others only B (B never takes A tiles: classes stay non-decreasing per
 // CTA after its first tile; every GEMM ends on B tiles). KA from a cost model of the two lists' work.
 constexpr int CB = NC - 2; // first class of width <= 16
 int PA[2], KA[2];
#pragma unroll
 for (int ph = 0; ph < 2; ++ph) {
  PA[ph] = s_tst[ph][CB];
  float ca = 0.f, cb = 0.f;
  for (int c = 0; c < NC; ++c) {
   const float n = (float)(s_cit[c + 1] - s_cit[c]);
   if (c < CB) ca += n * (c < NCW ? 2.1f : 1.4f); else cb += n;
  }
  // (132 = the H200's SM count = this grid / 2; KA only sizes the role PREFERENCE: CTA 0 drains list A on any chip)
  KA[ph] = min(132, max(1, (int)(132.f * (W ? 1.200f : 1.500f) * ca / fmaxf(ca + cb, 1e-6f) + 0.5f))); // (>= 1: A tiles need takers)
 }
 // tile t of GEMM ph in class c -> item, 128-row tile, piece (-1: the whole K, else (first stage << 8) | stages)
 auto decode = [&](int ph, int c, int t, int& ii, int& tile, int& piece) {
  static_assert(UPP1 == 64 && UPP2 == 32 && UPP1D == 32 && UPP2D == 16, "power-of-two tiles per item");
  const int lg = W ? (c >= ND ? (ph ? 4 : 5) : (ph ? 5 : 6)) : (ph ? 5 : 6); // log2 of the tiles per item
  int idx = t - tst(ph, c);
  if (!(ph && c >= FS)) {
   const int k = idx >> lg;
   ii = ord[s_cit[c] + k];
   tile = idx - (k << lg);
   piece = -1;
   return;
  }
  const int nh0 = sc.nh, nh = nh0 << (lg + 1);
  if (idx < nh) {
   const int k = idx >> (lg + 1), r = idx - (k << (lg + 1));
   ii = ord[s_cit[c] + k];
   tile = r >> 1;
   piece = ((r & 1) * (NST / 2) << 8) | (NST / 2);
  } else {
   idx -= nh;
   const int k = idx >> (lg + 2), r = idx - (k << (lg + 2));
   ii = ord[s_cit[c] + nh0 + k];
   tile = r >> 2;
   piece = ((r & 3) * (NST / 4) << 8) | (NST / 4);
  }
 };
 auto cls_of = [&](int ph, int t) {
  int c = 0; // (class starts are non-decreasing: the number of starts <= t past class 0)
#pragma unroll
  for (int j = 1; j < NC; ++j) c += s_tst[ph][j] <= t;
  return c;
 };
 if (warp == CWARPS + 1) { // release warp: w13 tiles in consumer order
  if (lane == 0) {
   for (unsigned k = 0;; ++k) {
    mbar_wait(&sc.hbar[k % HB], (k / HB) & 1);
    const int ii = sc.hitem[k % HB];
    if (ii < 0) break;
    if constexpr (W)
     moe3::red_release_add(done + (ii & 0x3fffffff), CWARPS << ((ii >> 30) & 1)); // N2T: double tiles count twice
    else
     moe3::red_release_add(done + ii, CWARPS); // w2 producers wait for UPP1 * CWARPS
    sc.wpub = k + 1;
   }
  }
  return;
 }
 if (warp >= CWARPS) { // producer (one thread)
  if (lane == 0) {
   const uint64_t pol = policy_evict_first();
   uint64_t pol_x; // activations: evict_last (re-read by every tile of the item)
   asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
   const int b = blockIdx.x;
   int qk = 0;
   auto push = [&](int v) {
    const int sl = qk & 1;
    if (qk >= 2) mbar_wait(&sc.qempty[sl], ((qk >> 1) & 1) ^ 1);
    sc.q[sl] = v;
    mbar_arrive(&sc.qfull[sl]);
    ++qk;
   };
   bool first = false; // static first tile's first round: weights in flight
   // pre-wait weights of the static first tile's first S stages only if some item is > 32 tokens wide (else the
   // burst competes with the x scatter: pre_expert_norm's, or route_norm_cap's from 65 tokens)
   if (t0 < total1 && s_cit[NC - 4] > 0) {
    int ii, tile, piece;
    const int cl0 = cls_of(0, t0);
    decode(0, cl0, t0, ii, tile, piece);
    const int4 it = items[ii];
    const int n8 = (it.z + 7) >> 3;
    const int wcl0 = W ? cl0 : 0;
    const bool wc = W && wcl0 < NCW, dbl0 = W && wcl0 >= ND; // moe4w: W class / N2T double tile
    const uint32_t wxb0 = wc ? (uint32_t)w_box(wcl0) : 0u;
    const uint8_t* wsrc = A.w13 + ((size_t)it.x * UPP1 + (dbl0 ? 2 * tile : tile)) * NKC * CH + (size_t)(piece >= 0 ? piece >> 8 : 0) * KCS * CH;
#pragma unroll
    for (int s = 0; s < B2_PRE; ++s) { // B2: first B2_PRE stages before the wait
     mbar_expect_tx(&full[s], wc ? CH + wxb0 : (dbl0 ? 2 : 1) * KCS * CH + KCS * n8 * 1024);
     bulk_g2s_ef(smem + s * STAGE, wsrc + (size_t)s * (wc ? CH : KCS * CH), wc ? CH : KCS * CH, &full[s], pol);
     if (dbl0) bulk_g2s_ef(smem + s * STAGE + OX, wsrc + (size_t)NKC * CH + (size_t)s * KCS * CH, KCS * CH, &full[s], pol);
    }
    first = true;
   }
   bool waited = false; // M4HW: the first tile's setup runs before the wait
   const bool pushed = false;
   int rdg = 0;
   for (int ph = 0; ph < 2; ++ph) {
    const int tot = ph ? total2 : total1;
    int* c = ctr + ph; // list A; list B at ctr[-1 - ph]
    unsigned smid_;
    asm("mov.u32 %0, %%smid;" : "=r"(smid_));
    // phase 0: a front CTA whose static tile is a B tile stays on B; back CTAs (first tile outside the loops) are free
    // (moe4w: selects, no local-memory indexing; moe4: the indexed form, measured 0.9% faster at 128 tokens (code shape))
    const int pa = W ? (ph ? PA[1] : PA[0]) : PA[ph], ka = W ? (ph ? KA[1] : KA[0]) : KA[ph];
    // CTA 0 is always an A taker (placement-independent liveness: list A drains even if no CTA ever lands on an A SM;
    // CTA 0 is a front CTA with t0 = 0 < PA[0] whenever list A is non-empty, so the exclusion never applies to it)
    bool roleA = ((int)(smid_ % 132u) < ka || b == 0) && !(ph == 0 && b < gfront && t0 >= PA[0]);
    const int a0 = ph == 0 ? gfront : 0, b0 = ph == 0 ? max(PA[0], gfront) : PA[1], bend = ph == 0 ? front_end : total2;
    auto claim = [&]() -> int {
     if (roleA) {
      const int v = a0 + atomicAdd(c, 1);
      if (v < pa) return v;
      roleA = false;
     }
     const int v = b0 + atomicAdd(ctr - 1 - ph, 1);
     return v < bend ? v : tot;
    };
    if (ph == 1 && !waited) {
     pdl_wait();
     waited = true;
    }
    int t = ph == 0 ? t0 : claim();
    while (t < tot) {
     if (!(pushed && ph == 0 && t == b)) push(t);
     const bool m1 = ph == 0;
     int ii, tile, piece;
     const int clt = cls_of(ph, t);
     decode(ph, clt, t, ii, tile, piece);
     const int upp = m1 ? UPP1 : UPP2;
     const int4 it = items[ii];
     const int n8 = (it.z + 7) >> 3;
     const int wcl = W ? clt : 0;
     const bool wc = W && wcl < NCW; // moe4w W class: activations by the 4D box
     const bool dbl = W && wcl >= ND; // N2T: two 128-row tiles' slabs per stage, one x copy
     const uint32_t wxb = wc ? (uint32_t)w_box(wcl) : 0u;
     const int sl0 = piece >= 0 ? piece >> 8 : 0, nsl = piece >= 0 ? piece & 255 : (wc ? NKC : NST);
     const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + ((size_t)it.x * upp + (dbl ? 2 * tile : tile)) * NKC * CH + (size_t)sl0 * KCS * CH;
     const size_t xstep = (size_t)A.rp8 * 2048;
     const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(m1 ? A.x : A.inter) + (size_t)(it.y >> 3) * 2048 +
                sl0 * KB * xstep;
     const uint32_t tx = wc ? CH + wxb : (dbl ? 2 : 1) * KCS * CH + KCS * n8 * 1024, xbytes = n8 * 2048;
     const uint32_t xoff = dbl ? 2 * OX : OX;
     int kc = 0; // W: k64 chunk of the next stage
     if (!waited) { // M4HW: claims and activations after the dependency wait
      pdl_wait();
      waited = true;
     }
     // next claim: w13 while this tile streams, w2 in its last ring round (no piece waits behind a tile)
     int nxt = ph == 0 ? claim() : 0;
     bool wait_dep = !m1;
     if (!wc) {
     for (int r = nsl / S; r > 0; --r, ++rdg) {
      const uint32_t par = (rdg & 1) ^ 1;
      if (ph == 1 && r == 1) nxt = claim();
#pragma unroll
      for (int s = 0; s < S; ++s) {
       if (!first || s >= B2_PRE) {
        if (rdg > 0 && !first) mbar_wait(&empty[s], par);
        mbar_expect_tx(&full[s], tx);
        bulk_g2s_ef(smem + s * STAGE, wsrc, KCS * CH, &full[s], pol);
        if (dbl) bulk_g2s_ef(smem + s * STAGE + OX, wsrc + (size_t)NKC * CH, KCS * CH, &full[s], pol);
       }
       if (wait_dep) { // w2 tile: activations = this item's w13 output
        while (ld_acquire(done + ii) < UPP1 * CWARPS) __nanosleep(64);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        wait_dep = false;
       }
#pragma unroll
       for (int kb = 0; kb < KB; ++kb) {
        bulk_g2s_ef(smem + s * STAGE + xoff + kb * Lay<NMAX>::XBLK, xsrc + kb * xstep, xbytes, &full[s], pol_x);
       }
       wsrc += KCS * CH;
       xsrc += KB * xstep;
      }
      first = false;
     }
     } else if constexpr (W) { // W class: 12 position groups per stage by the 4D box
     const CUtensorMap* amap = wcl == 0 ? (m1 ? &xmap : &imap) : wcl == 1 ? (m1 ? &xmap1 : &imap1)
                  : wcl == 2 ? (m1 ? &xmap2 : &imap2) : (m1 ? &xmap3 : &imap3);
     const int grp0 = it.y >> 3;
#pragma unroll 1
     for (int r = nsl / S; r > 0; --r, ++rdg) {
      const uint32_t par = (rdg & 1) ^ 1;
      if (ph == 1 && r == 1) nxt = claim();
#pragma unroll
      for (int s = 0; s < S; ++s) {
       if (!first || s >= B2_PRE) {
        if (rdg > 0 && !first) mbar_wait(&empty[s], par);
        mbar_expect_tx(&full[s], CH + wxb);
        bulk_g2s_ef(smem + s * STAGE, wsrc, CH, &full[s], pol);
       }
       if (wait_dep) {
        while (ld_acquire(done + ii) < UPP1 * CWARPS) __nanosleep(64);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        wait_dep = false;
       }
       asm volatile(
         "cp.async.bulk.tensor.4d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
         ::"r"(smem_u32(smem + s * STAGE + OX)), "l"(amap), "r"(0), "r"(0), "r"(kc & 1), "r"((kc >> 1) * A.rp8 + grp0),
         "r"(smem_u32(&full[s])), "l"(pol_x) : "memory");
       ++kc;
       wsrc += CH;
      }
      first = false;
     }
     }
     t = nxt; // (the claim's latency overlaps this tile; back tiles taken statically)
    }
    push(-1);
   }
  }
  return;
 }
 pdl_wait();
 // (no dependency wait: all predecessor data the consumers read arrives via stages the producer fills after its
 // griddepcontrol.wait, and their first global write follows such a stage)
 pdl_trigger();
 float acc[W ? MOE4_ACCN : NMAX / 2];
 const int m = warp; // m16 tile
 int qk = 0;
#define MOE4_LOOP(PH, C)                                                                                           \
  if constexpr ((C) < NC) {                                                                                        \
    constexpr int NN = W ? ((C) < NC ? cls_width(C) : 8) : (CSZ * (NC - (C)) < NMAX ? CSZ * (NC - (C)) : NMAX);    \
    while (true) {                                                                                                 \
      mbar_wait(&sc.qfull[qk & 1], (qk >> 1) & 1);                                                                 \
      const int t = sc.q[qk & 1];                                                                                  \
      if (t < 0 || t >= tst((PH), (C) + 1)) break;                                                                 \
      int ii, tile, piece;                                                                                         \
      decode((PH), (C), t, ii, tile, piece);                                                                       \
      __syncwarp();                                                                                                \
      if (lane == 0) mbar_arrive(&sc.qempty[qk & 1]);                                                              \
      ++qk;                                                                                                        \
      const int4 it = items[ii];                                                                                   \
      tile_mma<NN, NMAX, S, W>(smem, full, empty, m, lane, (PH) == 0, tile, ii, it.x, it.y, it.z, A, yf,           \
                               piece >= 0 ? (piece & 255) : ((C) < NCW ? NKC : NST), (C) >= FS, acc, sc);          \
    }                                                                                                              \
  }
#define MOE4_PHASE(PH)                                                                                             \
  MOE4_LOOP(PH, 0) MOE4_LOOP(PH, 1) MOE4_LOOP(PH, 2) MOE4_LOOP(PH, 3) MOE4_LOOP(PH, 4) MOE4_LOOP(PH, 5)              \
  MOE4_LOOP(PH, 6) MOE4_LOOP(PH, 7) MOE4_LOOP(PH, 8) MOE4_LOOP(PH, 9) MOE4_LOOP(PH, 10) MOE4_LOOP(PH, 11)            \
  { /* the end marker */                                                                                           \
    __syncwarp();                                                                                                  \
    if (lane == 0) mbar_arrive(&sc.qempty[qk & 1]);                                                                \
    ++qk;                                                                                                          \
  }
 if ((int)blockIdx.x >= gfront) { // a back CTA's static first tile precedes its in-order claims
  constexpr int NN = CSZ * (NC - FS);
  mbar_wait(&sc.qfull[qk & 1], (qk >> 1) & 1);
  const int t = sc.q[qk & 1];
  int ii, tile, piece;
  decode(0, FS, t, ii, tile, piece);
  __syncwarp();
  if (lane == 0) mbar_arrive(&sc.qempty[qk & 1]);
  ++qk;
  const int4 it = items[ii];
  tile_mma<NN, NMAX, S, W>(smem, full, empty, m, lane, true, tile, ii, it.x, it.y, it.z, A, yf, NST, true, acc, sc);
 }
 MOE4_PHASE(0)
 __syncwarp();
 if (lane == 0) { // end of w13 tiles: release warp exits
  const unsigned k = sc.wloc[m]++;
  if (k >= HB)
   while (sc.wpub + HB <= k) __nanosleep(64);
  if (m == 0) sc.hitem[k % HB] = -1;
  mbar_arrive(&sc.hbar[k % HB]);
 }
 MOE4_PHASE(1)
#undef MOE4_PHASE
#undef MOE4_LOOP
}
#undef DEQ
} // namespace moe4
namespace moe4w { // host names of the wide-item build
using moe4::NTHREADS;
using moe4::cls_width;
} // namespace moe4w
// Fused small kernels of the layer.
namespace fused {
__device__ __forceinline__ float to_f(float v) { return v; }
__device__ __forceinline__ float to_f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ uint16_t f2_to_e4m3x2(float lo, float hi) {
 uint16_t r;
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
 return r;
}
// Per token (one CTA of 20 warps): warp w < 16 normalizes q head w, 16-17 the k heads, 18-19 copy the v heads.
// RMSNorm (eps) per 64-wide head, interleaved RoPE (cos | sin table, when cos_sin != nullptr), then E4M3:
// q -> q8 [T][16][64]; k / k_scale, v / v_scale -> the cache rows at cache_loc (page rows of 2 x 64 bytes).
template <typename TI>
__global__ void __launch_bounds__(640) qkv_post(const TI* qkv, int ld, const int64_t* __restrict__ pos,
                        const float* __restrict__ cos_sin, const int64_t* __restrict__ cache_loc,
                        uint8_t* __restrict__ kc, uint8_t* __restrict__ vc,
                        const float* __restrict__ k_scale, const float* __restrict__ v_scale,
                        float eps, uint8_t* __restrict__ q8, int* __restrict__ reset,
                        float4* __restrict__ zr, int zr4) {
 const int tok = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 // step inputs (positions, RoPE table, cache rows, scales): read before the wait
 float c = 1.f, sn = 0.f;
 if (cos_sin != nullptr && warp < 18) {
  const long long ps = ld_pre64(pos + tok);
  c = rope_cs(cos_sin, ps, lane);
  sn = rope_cs(cos_sin, ps, 32 + lane);
 }
 size_t crow = 0;
 float inv = 1.f;
 if (warp >= 16) {
  crow = (size_t)ld_pre64(cache_loc + tok) * 128;
  inv = 1.f / ld_pref(warp < 18 ? k_scale : v_scale);
 }
 if (zr4 > 0) { for (int i_ = blockIdx.x * blockDim.x + threadIdx.x; i_ < zr4; i_ += gridDim.x * blockDim.x) zr[i_] = make_float4(0.f, 0.f, 0.f, 0.f); }
 // attention may launch: its pre-wait part reads only step inputs (lengths, page table, older cache rows)
 pdl_trigger();
 pdl_wait();
 if (reset != nullptr && blockIdx.x == 0 && threadIdx.x == 0) *reset = 0; // qkv GEMM's zeroing counter
 const TI* row = qkv + (size_t)tok * ld + warp * 64 + 2 * lane;
 float e = to_f(row[0]), o = to_f(row[1]);
 if (warp < 18) {
  float ss = e * e + o * o;
#pragma unroll
  for (int s = 16; s; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
  const float r = rsqrtf(ss * (1.f / 64.f) + eps);
  e *= r;
  o *= r;
  if (cos_sin != nullptr) {
   const float e2 = e * c - o * sn, o2 = e * sn + o * c;
   e = e2;
   o = o2;
  }
 }
 if (warp < 16) {
  *reinterpret_cast<uint16_t*>(q8 + ((size_t)tok * 16 + warp) * 64 + 2 * lane) = f2_to_e4m3x2(e, o);
 } else {
  const bool isk = warp < 18;
  const int h = isk ? warp - 16 : warp - 18;
  uint8_t* dst = (isk ? kc : vc) + crow + h * 64 + 2 * lane;
  *reinterpret_cast<uint16_t*>(dst) = f2_to_e4m3x2(e * inv, o * inv);
 }
}
#define ROUTE_CL 1
// Routing + MoE work list; a warp per token (one CTA up to 16 tokens, else ceil(T/8) CTAs of 256 threads).
// logits = hi + lo columns of pr [T][ld] (FP32) at col0, col0 + 256; s = sigmoid(mult * logit); top 8 by s + bias
// (warp max over keys = biased score's top 24 order bits | 255 - expert: near-ties within 2^-15 relative may resolve
// to the lower expert id); weights s / (sum + eps). A local route (e = (id - local_start) mod 256 < 32) gets a slot
// in its expert's segment (smem counters in one CTA, else ecount[e] atomics), stored as e << 16 | slot; the single or
// last CTA scans counts into eoff (padded to 8 per expert) and the work list (`chunk`-token pairs), resets the global
// counters; pre_expert_norm turns slots into positions eoff[e] + slot.
// PRA (NRM, 3..8 tokens; PRA9: 9..64 tokens, the moe_bws rows, with 512-thread routing CTAs of a warp per token): CTAs
// from nrt on run the pre-expert norm (pre_expert_norm's -3 rows, same arithmetic), nsub per token (subs > 0 only trigger
// + wait): the expert GEMM waits on this kernel alone
template <int NTH, bool NOLIDS = false, bool NRM = false> // block size: 1024 (one CTA) or 256 (8 tokens per CTA)
__global__ void __launch_bounds__(NTH) route_align(const float* pr, int ld, int col0,
                          const float* __restrict__ bias, float mult, float eps, int T,
                          const int* __restrict__ local_start, int chunk,
                          int* __restrict__ topk_ids, float* __restrict__ topk_w,
                          int* __restrict__ counter, int* __restrict__ done, moe2::Work w,
                          int* __restrict__ ecount, int* __restrict__ eoff,
                          int* __restrict__ rwait, int rneed, int conv, int* __restrict__ rep,
                          const float* __restrict__ w1p, float neps, __nv_bfloat16* __restrict__ xo, int nrt, int nsub) {
 if constexpr (NRM) {
  if ((int)blockIdx.x >= nrt) {
   const int b = (int)blockIdx.x - nrt, ntok = b / nsub, tid = threadIdx.x;
   pdl_trigger();
   if (b - ntok * nsub > 0) {
    pdl_wait();
    return;
   }
   __shared__ float nred[16];
   const float4 wp0 = ld_pre4(w1p + tid * 8), wp1 = ld_pre4(w1p + tid * 8 + 4);
   pdl_wait();
   const float wp[8] = {wp0.x, wp0.y, wp0.z, wp0.w, wp1.x, wp1.y, wp1.z, wp1.w};
   const float4 v0 = ld_cg4(pr + (size_t)ntok * ld + tid * 8), v1 = ld_cg4(pr + (size_t)ntok * ld + tid * 8 + 4);
   const float raw[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
   float f[8], ss = 0.f;
#pragma unroll
   for (int i = 0; i < 8; ++i) {
    f[i] = __bfloat162float(__float2bfloat16(raw[i]));
    ss += f[i] * f[i];
   }
#pragma unroll
   for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
   if ((tid & 31) == 0) nred[tid >> 5] = ss;
   __syncthreads();
   float tot = 0.f;
#pragma unroll
   for (int i = 0; i < 16; ++i) tot += nred[i];
   const float r = rsqrtf(tot / 4096 + neps);
   uint32_t pk[4];
#pragma unroll
   for (int i = 0; i < 4; ++i) {
    __nv_bfloat162 h = __halves2bfloat162(__float2bfloat16(f[2 * i] * r * wp[2 * i]), __float2bfloat16(f[2 * i + 1] * r * wp[2 * i + 1]));
    pk[i] = *reinterpret_cast<uint32_t*>(&h);
   }
   *reinterpret_cast<uint4*>(xo + (size_t)ntok * 4096 + tid * 8) = make_uint4(pk[0], pk[1], pk[2], pk[3]);
   return;
  }
 }
 const int ngr = NRM ? nrt : (int)gridDim.x; // routing CTAs
 __shared__ bool last;
 __shared__ int scount[32]; // routes per local expert (one CTA: the slots)
 __shared__ int sbase[32]; // several CTAs: base slot per expert (one global atomic per CTA and expert)
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int tok = blockIdx.x * (blockDim.x >> 5) + warp;
 const bool single = ngr == 1;
 if (conv & 8) {
  if (blockIdx.x == 0 && tid == 0) {
   counter[1] = 0;
   __threadfence();
  }
  __syncthreads();
  pdl_trigger();
 }
 if constexpr (!NOLIDS) {
  if (tid < 32) scount[tid] = 0;
  __syncthreads();
 }
 float bs[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) bs[i] = ld_pref(bias + lane + 32 * i); // static: before the wait
 int ls = 0;
 if constexpr (!NOLIDS) ls = ld_pre(local_start);
 if (rep != nullptr && tid < 16) rep[tid * 80 + 64] = ls; // REP: replicas for the expert GEMM's CTAs
 // rwait (router-early pooler, see dense.cu): router columns are complete once rwait reaches rneed: route during the
 // pooler's tail, then wait for the GEMM (pre_expert_norm, launched at this trigger, reads its output pre-wait)
 if (rwait != nullptr) {
  if (tid == 0) {
   int v;
   do {
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(rwait) : "memory");
   } while (v < rneed);
  }
  __syncthreads();
 } else {
  pdl_wait();
  if (!(conv & 1)) pdl_trigger(); // (conv: after the work list)
 }
 int my_e = -1, my_slot = 0;
 if (tok < T) {
  const float* lg = pr + (size_t)tok * ld + col0;
  float sc[8];
  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   const int ex = lane + 32 * i;
   // router-early: logits came by atomics after grid start: L2 loads (no stale L1)
   const float l = rwait != nullptr ? __ldcg(lg + ex) + __ldcg(lg + ex + 256) : lg[ex] + lg[ex + 256];
   sc[i] = 1.f / (1.f + __expf(-mult * l));
   const uint32_t b = __float_as_uint(sc[i] + bs[i]);
   const uint32_t u = b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
   key[i] = (u & 0xFFFFFF00u) | (uint32_t)(255 - ex);
  }
  float wsum = 0.f, myw = 0.f;
  int myid = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   uint32_t best = key[0];
   float bsc = sc[0];
#pragma unroll
   for (int i = 1; i < 8; ++i)
    if (key[i] > best) {
     best = key[i];
     bsc = sc[i];
    }
   const uint32_t win = __reduce_max_sync(0xffffffffu, best);
   const int ex = 255 - (int)(win & 0xFFu);
   const float s = __shfl_sync(0xffffffffu, bsc, ex & 31);
#pragma unroll
   for (int i = 0; i < 8; ++i)
    if (key[i] == win) key[i] = 0u;
   wsum += s;
   if (lane == k) {
    myid = ex;
    myw = s;
   }
  }
  if (lane < 8) {
   topk_ids[tok * 8 + lane] = myid;
   if (rep != nullptr)
#pragma unroll
    for (int c = 0; c < 16; ++c) rep[c * 80 + tok * 8 + lane] = myid;
   topk_w[tok * 8 + lane] = myw / (wsum + eps);
   if constexpr (!NOLIDS) {
    const int e = (myid - ls) & 255;
    if (e < 32) {
     my_e = e;
     my_slot = atomicAdd(scount + e, 1);
    }
    if (single) w.pos_of_route[tok * 8 + lane] = e < 32 ? (e << 16) | my_slot : -1;
   }
  }
 }
 if constexpr (NOLIDS) {
  if (rwait == nullptr) return;
  if (tok < T && lane < 8) __threadfence();
  __syncthreads();
  if (tid == 0) {
   int oldc;
   asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(oldc) : "l"(counter) : "memory");
   last = oldc == ngr - 1;
  }
  __syncthreads();
  if (!last || warp != 0) return;
  if (lane == 0) {
   *counter = 0;
   *rwait = 0;
   if (conv & 8) asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(counter + 1), "r"(1) : "memory");
  }
  if (!(conv & 8)) pdl_trigger();
  pdl_wait();
  return;
 }
 if (!single) { // CTA-aggregated slot atomics: one global atomic per CTA and expert
  __syncthreads();
  if (tid < 32) {
   const int c = scount[tid];
   sbase[tid] = c ? atomicAdd(ecount + tid, c) : 0;
  }
  __syncthreads();
  if (tok < T && lane < 8) w.pos_of_route[tok * 8 + lane] = my_e >= 0 ? (my_e << 16) | (sbase[my_e] + my_slot) : -1;
 }
 // moe3's per-pair w13 progress counters start at zero (a slice per CTA)
 if (done != nullptr)
  for (int i = blockIdx.x * blockDim.x + tid; i < T * 8 + 32; i += ngr * blockDim.x) done[i] = 0;
 if (single) { // whole step in this CTA: no global counters / hand-off
  __syncthreads();
  if (warp != 0) {
   if (rwait != nullptr && !(conv & 4)) pdl_wait(); // (et: warp 0 waits and triggers)
   return;
  }
 } else {
  __threadfence();
  __syncthreads();
  if (tid == 0) last = atomicAdd(counter, 1) == ngr - 1;
  __syncthreads();
  if (!last || warp != 0) {
   if (rwait != nullptr) {
    if (!(conv & 4)) {
     pdl_wait();
     pdl_trigger();
    } else if (!last) { // (et: routes fenced above; the last CTA triggers from warp 0 after the list)
     pdl_trigger();
    }
   }
   return;
  }
  __threadfence();
  if ((conv & 8) && lane == 0) asm volatile("st.release.gpu.global.b32 [%0], %1;" ::"l"(counter + 1), "r"(1) : "memory");
 }
 { // lane = expert: exclusive scans of padded / chunk counts, the work list, segment starts
  const int c = single ? scount[lane] : __ldcg(ecount + lane);
  const int pad = (c + 7) & ~7, nch = (c + chunk - 1) / chunk;
  int po = pad, pc = nch;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   const int a = __shfl_up_sync(0xffffffffu, po, d), b = __shfl_up_sync(0xffffffffu, pc, d);
   if (lane >= d) {
    po += a;
    pc += b;
   }
  }
  const int o = po - pad, oc = pc - nch;
  eoff[lane] = o;
  if (!single) ecount[lane] = 0;
  for (int k = 0; k < nch; ++k) w.pairs[oc + k] = make_int4(lane, o + k * chunk, min(chunk, c - k * chunk), 0);
  if ((conv & 1) && single) { // pre-expert norm folded into w13 (one token): slots become positions here
   __shared__ int seo[32];
   seo[lane] = o;
   __syncwarp();
   for (int r = lane; r < T * 8; r += 32) {
    const int v = w.pos_of_route[r];
    if (v >= 0) w.pos_of_route[r] = seo[v >> 16] + (v & 0xFFFF);
   }
  }
  if (lane == 31) {
   *w.npairs = pc;
   if (!single) *counter = 0;
   if (rwait != nullptr) *rwait = 0; // every CTA is past its wait on it
  }
 }
 // conv: next is the w13 GEMM, which reads the work list pre-wait: make it visible before the trigger
 if (conv & 1) __threadfence();
 if ((conv & 1) && rwait != nullptr) {
  // router-early + conv (one token): w13 reads only this kernel's fenced work list before its wait, the pooler output
  // after it (its wait covers this grid, which ends after the pdl_wait below): trigger first so w13's pre-wait expert
  // stages overlap the pooler's tail (-0.5 us per one-token shape)
  pdl_trigger();
  pdl_wait();
 } else if (rwait != nullptr && (conv & 4)) {
  __threadfence(); // the work list, read by the expert GEMM before its wait
  pdl_trigger();
  pdl_wait();
 } else if (rwait != nullptr) {
  pdl_wait();
  pdl_trigger();
 } else if (conv & 1) {
  pdl_wait(); // (repeated so every trigger follows a wait)
  pdl_trigger();
 }
}
// ROUTECL: route_align for 17-512 tokens in one cluster of C <= 16 CTAs (tpc tokens per CTA, a warp per token)
template <int NW>
__global__ void __launch_bounds__(NW * 32) route_align_cl(const float* pr, int ld, int col0, const float* __restrict__ bias,
                            float mult, float eps, int T, const int* __restrict__ local_start,
                            int chunk, int* __restrict__ topk_ids, float* __restrict__ topk_w,
                            int* __restrict__ done, moe2::Work w, int* __restrict__ eoff, int tpc) {
 __shared__ int scount[32], sbase[32], tot[32];
 __shared__ int se[NW * 8], sl[NW * 8]; // this CTA's routes: local expert (-1: not local), slot in the CTA
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 uint32_t cr;
 asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
 if (tid < 32) {
  scount[tid] = 0;
  tot[tid] = 0;
 }
 float bs[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) bs[i] = ld_pref(bias + lane + 32 * i); // static: before the wait
 const int ls = ld_pre(local_start);
 __syncthreads();
 asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); // CTA 0's totals are zero (waited below)
 pdl_wait();
 pdl_trigger();
 const int tok0 = (int)cr * tpc, ntok = max(0, min(T, tok0 + tpc) - tok0);
 if (warp < ntok) {
  const int tok = tok0 + warp;
  const float* lg = pr + (size_t)tok * ld + col0;
  float sc[8];
  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   const int ex = lane + 32 * i;
   const float l = lg[ex] + lg[ex + 256];
   sc[i] = 1.f / (1.f + __expf(-mult * l));
   const uint32_t b = __float_as_uint(sc[i] + bs[i]);
   const uint32_t u = b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
   key[i] = (u & 0xFFFFFF00u) | (uint32_t)(255 - ex);
  }
  float wsum = 0.f, myw = 0.f;
  int myid = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   uint32_t best = key[0];
   float bsc = sc[0];
#pragma unroll
   for (int i = 1; i < 8; ++i)
    if (key[i] > best) {
     best = key[i];
     bsc = sc[i];
    }
   const uint32_t win = __reduce_max_sync(0xffffffffu, best);
   const int ex = 255 - (int)(win & 0xFFu);
   const float s = __shfl_sync(0xffffffffu, bsc, ex & 31);
#pragma unroll
   for (int i = 0; i < 8; ++i)
    if (key[i] == win) key[i] = 0u;
   wsum += s;
   if (lane == k) {
    myid = ex;
    myw = s;
   }
  }
  if (lane < 8) {
   topk_ids[tok * 8 + lane] = myid;
   topk_w[tok * 8 + lane] = myw / (wsum + eps);
   const int e = (myid - ls) & 255;
   se[warp * 8 + lane] = e < 32 ? e : -1;
   sl[warp * 8 + lane] = e < 32 ? atomicAdd(scount + e, 1) : 0;
  }
 }
 if (done != nullptr)
  for (int i = (int)cr * blockDim.x + tid; i < T * 8 + 32; i += gridDim.x * blockDim.x) done[i] = 0;
 __syncthreads();
 asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
 if (tid < 32) { // base slot per expert: one DSMEM atomic on CTA 0's total
  const int c = scount[tid];
  int base = 0;
  if (c) {
   const uint32_t la = static_cast<uint32_t>(__cvta_generic_to_shared(tot + tid));
   uint32_t ra;
   asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(ra) : "r"(la));
   asm volatile("atom.shared::cluster.add.u32 %0, [%1], %2;" : "=r"(base) : "r"(ra), "r"(c) : "memory");
  }
  sbase[tid] = base;
 }
 __syncthreads();
 for (int i = tid; i < ntok * 8; i += NW * 32) {
  const int e = se[i];
  w.pos_of_route[tok0 * 8 + i] = e >= 0 ? (e << 16) | (sbase[e] + sl[i]) : -1;
 }
 asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); // totals final
 if (cr == 0 && warp == 0) { // lane = expert: exclusive scans of padded / chunk counts, the list
  const int c = tot[lane];
  const int pad = (c + 7) & ~7, nch = (c + chunk - 1) / chunk;
  int po = pad, pc = nch;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   const int a = __shfl_up_sync(0xffffffffu, po, d), b = __shfl_up_sync(0xffffffffu, pc, d);
   if (lane >= d) {
    po += a;
    pc += b;
   }
  }
  const int o = po - pad, oc = pc - nch;
  eoff[lane] = o;
  for (int k = 0; k < nch; ++k) w.pairs[oc + k] = make_int4(lane, o + k * chunk, min(chunk, c - k * chunk), 0);
  if (lane == 31) *w.npairs = pc;
 }
}
// RTN: routing + pre-expert norm above 64 tokens, one 512-thread CTA per token, no hand-off.
template <typename TX = float>
__global__ void __launch_bounds__(512) route_norm_cap(const TX* pr, int ld, const float* pr_rt, int rt_ld, int col0, const float* __restrict__ bias,
                           float mult, float eps, int T, const int* __restrict__ local_start,
                           int* __restrict__ topk_ids, float* __restrict__ topk_w,
                           int* __restrict__ pos_of_route, int* __restrict__ ecnt,
                           int* __restrict__ done, int ndone, int cap,
                           const float* __restrict__ w1p, float neps,
                           __nv_bfloat16* __restrict__ xout, int rp8) {
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, tok = (int)blockIdx.x;
 __shared__ float red[16];
 __shared__ int spos[8];
 const int kb = tid >> 4, hh = (tid >> 3) & 1, sg = tid & 7;
 const int cbase = kb * 128 + hh * 64 + 4 * (sg >> 1) + 2 * (sg & 1);
 float bs[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) bs[i] = ld_pref(bias + lane + 32 * i); // static: before the wait
 float2 wv_pre[4];
 if constexpr (sizeof(TX) == 2) {
#pragma unroll
  for (int a4 = 0; a4 < 4; ++a4) wv_pre[a4] = make_float2(ld_pref(w1p + cbase + 16 * a4), ld_pref(w1p + cbase + 16 * a4 + 1));
 }
 const int ls = ld_pre(local_start);
 pdl_wait();
 float2 xv[4];
 uint32_t xb[4];
 if constexpr (sizeof(TX) == 2) {
#pragma unroll
  for (int a4 = 0; a4 < 4; ++a4) xb[a4] = __ldcg(reinterpret_cast<const uint32_t*>(pr + (size_t)tok * ld + cbase + 16 * a4));
 } else {
#pragma unroll
  for (int a4 = 0; a4 < 4; ++a4) xv[a4] = __ldcg(reinterpret_cast<const float2*>(reinterpret_cast<const float*>(pr) + (size_t)tok * ld + cbase + 16 * a4));
 }
 if (warp == 0) {
  const float* lg = (sizeof(TX) == 2) ? (pr_rt + (size_t)tok * rt_ld + col0) : (reinterpret_cast<const float*>(pr) + (size_t)tok * ld + col0);
  float sc[8];
  uint32_t key[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   const int ex = lane + 32 * i;
   const float l = __ldcg(lg + ex) + __ldcg(lg + ex + 256);
   sc[i] = 1.f / (1.f + __expf(-mult * l));
   const uint32_t b = __float_as_uint(sc[i] + bs[i]);
   const uint32_t u = b ^ ((b >> 31) ? 0xFFFFFFFFu : 0x80000000u);
   key[i] = (u & 0xFFFFFF00u) | (uint32_t)(255 - ex);
  }
  float wsum = 0.f, myw = 0.f;
  int myid = 0;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   uint32_t best = key[0];
   float bsc = sc[0];
#pragma unroll
   for (int i = 1; i < 8; ++i)
    if (key[i] > best) {
     best = key[i];
     bsc = sc[i];
    }
   const uint32_t win = __reduce_max_sync(0xffffffffu, best);
   const int ex = 255 - (int)(win & 0xFFu);
   const float sv = __shfl_sync(0xffffffffu, bsc, ex & 31);
#pragma unroll
   for (int i = 0; i < 8; ++i)
    if (key[i] == win) key[i] = 0u;
   wsum += sv;
   if (lane == k) {
    myid = ex;
    myw = sv;
   }
  }
  int p = -1;
  if (lane < 8) {
   const int e = (myid - ls) & 255;
   p = e < 32 ? e * cap + atomicAdd(ecnt + e, 1) : -1;
   spos[lane] = p;
  }
  __syncwarp(); // RTE: every atomic of this token has returned: the counts moe4 reads before its wait are final
  if (lane == 0) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (lane < 8) {
   topk_ids[tok * 8 + lane] = myid;
   topk_w[tok * 8 + lane] = myw / (wsum + eps);
   pos_of_route[tok * 8 + lane] = p;
  }
 }
 for (int i = tok * 512 + tid; i < ndone; i += T * 512) done[i] = 0; // moe4's zeroed counters (read after its wait)
 __syncthreads();
 float f[8], ss = 0.f;
 if constexpr (sizeof(TX) == 2) {
#pragma unroll
  for (int a4 = 0; a4 < 4; ++a4) {
   const __nv_bfloat162 bv = *reinterpret_cast<const __nv_bfloat162*>(&xb[a4]);
   f[2 * a4] = __low2float(bv);
   f[2 * a4 + 1] = __high2float(bv);
   ss += f[2 * a4] * f[2 * a4] + f[2 * a4 + 1] * f[2 * a4 + 1];
  }
 } else {
#pragma unroll
  for (int a4 = 0; a4 < 4; ++a4) {
   f[2 * a4] = __bfloat162float(__float2bfloat16(xv[a4].x));
   f[2 * a4 + 1] = __bfloat162float(__float2bfloat16(xv[a4].y));
   ss += f[2 * a4] * f[2 * a4] + f[2 * a4 + 1] * f[2 * a4 + 1];
  }
 }
#pragma unroll
 for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
 if (lane == 0) red[warp] = ss;
 __syncthreads();
 float tot = 0.f;
#pragma unroll
 for (int i = 0; i < 16; ++i) tot += red[i];
 const float r = rsqrtf(tot / moe2::KDIM + neps);
 // segment element r8 = 2 a + d (stored index sk & 7 = 2 (p >> 4) + (p & 1))
 __align__(16) __nv_bfloat16 o[8];
#pragma unroll
 for (int a4 = 0; a4 < 4; ++a4) {
  const float2 wv = (sizeof(TX) == 2) ? wv_pre[a4] : *reinterpret_cast<const float2*>(w1p + cbase + 16 * a4);
  o[2 * a4] = __float2bfloat16(f[2 * a4] * r * wv.x);
  o[2 * a4 + 1] = __float2bfloat16(f[2 * a4 + 1] * r * wv.y);
 }
 const uint4 ov = *reinterpret_cast<const uint4*>(o);
 uint64_t pol;
 asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
 for (int sl = 0; sl < 8; ++sl) {
  const int p = spos[sl];
  if (p < 0) continue;
  // cm_off3(p, cbase, rp8) is the segment's first element (sk & 7 == 0)
  asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.b32 [%0], {%1, %2, %3, %4}, %5;\n" ::"l"(xout + moe2::cm_off3(p, cbase, rp8)),
        "r"(ov.x), "r"(ov.y), "r"(ov.z), "r"(ov.w), "l"(pol) : "memory"); // RNE: rows kept in L2 for moe4
 }
}
} // namespace fused
// Split-KV paged attention, FP8 E4M3 cache, decode steps (q_len L <= 2), GQA 16:2, head dim 64. One CTA = one
// sequence x one key range (both KV heads: a cached token's K row is 128 B). QK^T: mma.m16n8k32 e4m3 (queries
// rounded to FP8 as FA3 does); P.V: mma.m16n8k16 f16, V converted exactly from E4M3 (via ldmatrix.trans); online
// softmax in FP32.
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
namespace attn {
constexpr int HD = 64;
constexpr int TK = 64; // keys per smem tile
constexpr int ROWB = 128; // 128 B rows, 16 B chunks XOR-swizzled by (row & 7)
#define ATTN_NSTAGE 2
constexpr int NSTAGE = ATTN_NSTAGE;
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
 return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
// offset of 16 B chunk c of row r in a swizzled [rows][128 B] tile (conflict-free ldmatrix)
__device__ __forceinline__ uint32_t swz(int r, int c) { return r * ROWB + ((c ^ (r & 7)) << 4); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
 const int sz = pred ? 16 : 0;
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_fp8(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                    uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t lo16) {
 uint32_t r;
 asm("{\n .reg .b16 t;\n cvt.u16.u32 t, %1;\n cvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(r) : "r"(lo16));
 return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
 uint32_t r;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
 return r;
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
 __half2 h = __floats2half2_rn(lo, hi);
 return *reinterpret_cast<uint32_t*>(&h);
}
struct Params {
 const uint8_t* q; // [T][16][64] e4m3
 const uint8_t* kc; // cache rows [pages*P][2][64]
 const uint8_t* vc;
 const int* page_table; // [B][maxp]
 const int* cache_seqlens; // [B]
 const float* k_scale;
 const float* v_scale;
 float* part_o; // [B*NS][L*16][64]
 float* part_ml; // [B*NS][L*16][2]
 int maxp, page, window, L, ns, chunk;
 float scale_log2; // softmax scale * log2(e)
};
// Split-KV decode attention partial. MTW m16 tiles per warp (row = query*8 + head-in-group); warp w: KV head w % 2;
// KS = 1: m-group w / 2; KS = 2 (MTW = 1, L <= 2): key half w / 2 of every tile.
template <int MTW, int KS, int NW>
__global__ void __launch_bounds__(NW * 32) attn_fwd(Params p) {
 // Before the wait: lengths, page-table slice, leading tiles of rows older than the new tokens (step inputs);
 // q and the new tokens' rows (written by qkv_post) after it.
 extern __shared__ __align__(128) uint8_t asmem[];
 uint8_t (*sk)[TK * ROWB] = reinterpret_cast<uint8_t (*)[TK * ROWB]>(asmem);
 uint8_t (*sv)[TK * ROWB] = reinterpret_cast<uint8_t (*)[TK * ROWB]>(asmem + NSTAGE * TK * ROWB);
 float (*red)[MTW][16][66] = reinterpret_cast<float (*)[MTW][16][66]>(asmem); // reused after the loop (KS = 2)
 const int b = blockIdx.x / p.ns, split = blockIdx.x - b * p.ns;
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
 const int L = p.L;
 const int nk = ld_pre(p.cache_seqlens + b);
 const int seq = nk - L; // first new token's position
 const int lo_all = p.window ? max(0, seq - p.window + 1) : 0;
 const int k0 = lo_all + split * p.chunk;
 const int k1 = min(nk, k0 + p.chunk);
 const int hk = warp & 1;
 const int mg = KS == 1 ? (warp >> 1) : 0;
 const int ks = KS == 2 ? (warp >> 1) : 0;
 const int rows = L * 8;
 float o[MTW][8][4];
 float mrow[MTW][2], lrow[MTW][2];
#pragma unroll
 for (int m = 0; m < MTW; ++m) {
#pragma unroll
  for (int n = 0; n < 8; ++n)
#pragma unroll
   for (int q = 0; q < 4; ++q) o[m][n][q] = 0.f;
  mrow[m][0] = mrow[m][1] = -INFINITY;
  lrow[m][0] = lrow[m][1] = 0.f;
 }
 const float ksc = ld_pref(p.k_scale) * p.scale_log2;
 const int ntiles = k1 > k0 ? (k1 - k0 + TK - 1) / TK : 0;
 const int* pt = p.page_table + (size_t)b * p.maxp;
 // The CTA's page-table slice (chunk <= MAXCHUNK keys) is staged in smem first: no dependent lookup in the gathers.
 int* spt = reinterpret_cast<int*>(asmem + 2 * NSTAGE * TK * ROWB);
 const int pg0 = k0 / p.page;
 const int npg = k1 > k0 ? (k1 - 1) / p.page - pg0 + 1 : 0;
 for (int i = tid; i < npg; i += NW * 32) spt[i] = ld_pre(pt + pg0 + i);
 __syncthreads();
 // thread -> key r * (NW * 4) + tid / 8, 16 B chunk tid % 8
 auto load_tile = [&](int ti, int st) {
#pragma unroll
  for (int r = 0; r < TK / (NW * 4); ++r) {
   const int kk = r * (NW * 4) + (tid >> 3);
   const int key = k0 + ti * TK + kk;
   const bool ok = key < k1;
   const int row = ok ? spt[key / p.page - pg0] * p.page + key % p.page : 0;
   const uint32_t off = swz(kk, tid & 7);
   cp_async16(smem_u32(&sk[st][0]) + off, p.kc + (size_t)row * 128 + (tid & 7) * 16, ok);
   cp_async16(smem_u32(&sv[st][0]) + off, p.vc + (size_t)row * 128 + (tid & 7) * 16, ok);
  }
 };
 // prologue tiles of only old rows go before the wait
 int npre = 0;
#pragma unroll
 for (int s = 0; s < NSTAGE - 1; ++s) {
  if (s < ntiles && npre == s && min(k1, k0 + (s + 1) * TK) <= seq) {
   load_tile(s, s);
   cp_commit();
   ++npre;
  }
 }
 pdl_wait();
 // INVARIANT: trigger after own griddepcontrol.wait, so the merge launches only once qkv_post (and the qkv GEMM)
 // completed: the merges read the GATE (qkv GEMM output) before their wait.
 pdl_trigger();
#pragma unroll
 for (int s = 0; s < NSTAGE - 1; ++s) {
  if (s < npre) continue;
  if (s < ntiles) load_tile(s, s);
  cp_commit();
 }
 // Q fragments: [MTW][2 k-steps][4]
 uint32_t qa[MTW][2][4];
#pragma unroll
 for (int m = 0; m < MTW; ++m) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
   const int r = (mg * MTW + m) * 16 + g + 8 * h; // row within head group
   const bool ok = r < rows;
   const int qi = r >> 3, hh = r & 7;
   const uint8_t* qp = p.q + ((size_t)(b * L + (ok ? qi : 0)) * 16 + hk * 8 + hh) * HD;
#pragma unroll
   for (int s = 0; s < 2; ++s) {
    qa[m][s][h] = ok ? *reinterpret_cast<const uint32_t*>(qp + s * 32 + 4 * t) : 0u;
    qa[m][s][2 + h] = ok ? *reinterpret_cast<const uint32_t*>(qp + s * 32 + 16 + 4 * t) : 0u;
   }
  }
 }
 int qpos[MTW][2];
#pragma unroll
 for (int m = 0; m < MTW; ++m)
#pragma unroll
  for (int h = 0; h < 2; ++h) {
   const int r = (mg * MTW + m) * 16 + g + 8 * h;
   qpos[m][h] = r < rows ? seq + (r >> 3) : -1; // -1: padding row, sees nothing
  }
 for (int ti = 0; ti < ntiles; ++ti) {
  const int st = ti % NSTAGE;
  if (ti + NSTAGE - 1 < ntiles) load_tile(ti + NSTAGE - 1, (ti + NSTAGE - 1) % NSTAGE);
  cp_commit();
  cp_wait<NSTAGE - 1>();
  __syncthreads();
  const uint32_t kb = smem_u32(&sk[st][0]);
  const uint32_t vb = smem_u32(&sv[st][0]);
  const int tbase = k0 + ti * TK;
  // 16-key steps; with KS = 2 a warp takes steps ks, ks + 2
#pragma unroll
  for (int kk = 0; kk < TK / 16 / KS; ++kk) {
   const int ksub = kk * KS + ks;
   const int key0 = tbase + ksub * 16;
   // K fragments: 2 n8 key tiles x 2 k-steps (dims 0-31, 32-63)
   uint32_t kf[2][4];
#pragma unroll
   for (int n = 0; n < 2; ++n) {
    const int krow = ksub * 16 + n * 8 + (lane & 7);
    ldsm_x4(kf[n][0], kf[n][1], kf[n][2], kf[n][3], kb + swz(krow, hk * 4 + (lane >> 3)));
   }
   float s[MTW][2][4];
#pragma unroll
   for (int m = 0; m < MTW; ++m)
#pragma unroll
    for (int n = 0; n < 2; ++n) {
#pragma unroll
     for (int q = 0; q < 4; ++q) s[m][n][q] = 0.f;
     mma_fp8(s[m][n], qa[m][0], kf[n][0], kf[n][1]);
     mma_fp8(s[m][n], qa[m][1], kf[n][2], kf[n][3]);
    }
   // mask + online softmax (log2 domain)
#pragma unroll
   for (int m = 0; m < MTW; ++m) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const int qp = qpos[m][h];
     const int lo = p.window ? qp - p.window + 1 : 0;
     float mx = -INFINITY;
#pragma unroll
     for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
       const int key = key0 + n * 8 + 2 * t + c;
       float v = s[m][n][2 * h + c] * ksc;
       if (key > qp || key < lo || key >= k1) v = -INFINITY;
       s[m][n][2 * h + c] = v;
       mx = fmaxf(mx, v);
      }
     mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
     mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
     const float mnew = fmaxf(mrow[m][h], mx);
     const float msub = mnew == -INFINITY ? 0.f : mnew;
     const float alpha = exp2f(mrow[m][h] - msub);
     mrow[m][h] = mnew;
     float sum = 0.f;
#pragma unroll
     for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int c = 0; c < 2; ++c) {
       const float e = exp2f(s[m][n][2 * h + c] - msub);
       s[m][n][2 * h + c] = e;
       sum += e;
      }
     lrow[m][h] = lrow[m][h] * alpha + sum; // per-thread partial
#pragma unroll
     for (int n = 0; n < 8; ++n) {
      o[m][n][2 * h] *= alpha;
      o[m][n][2 * h + 1] *= alpha;
     }
    }
   }
   // V fragments: ldmatrix.trans, c = dims 0-31 / 32-63
   uint32_t vf[2][4];
#pragma unroll
   for (int c = 0; c < 2; ++c) {
    const int mi = lane >> 3;
    const int vrow = ksub * 16 + (mi & 1) * 8 + (lane & 7);
    ldsm_x4_t(vf[c][0], vf[c][1], vf[c][2], vf[c][3], vb + swz(vrow, hk * 4 + 2 * c + (mi >> 1)));
   }
#pragma unroll
   for (int m = 0; m < MTW; ++m) {
    const uint32_t a0 = pack_f16(s[m][0][0], s[m][0][1]);
    const uint32_t a1 = pack_f16(s[m][0][2], s[m][0][3]);
    const uint32_t a2 = pack_f16(s[m][1][0], s[m][1][1]);
    const uint32_t a3 = pack_f16(s[m][1][2], s[m][1][3]);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
     // r: bytes [V[2t][d], V[2t][d+1], V[2t+1][d], V[2t+1][d+1]] with d = 32c + 2g (+16 for vf[c][2,3])
#pragma unroll
     for (int hh = 0; hh < 2; ++hh) {
      const uint32_t lo = vf[c][2 * hh], hi = vf[c][2 * hh + 1];
      // even dims: bytes 0, 2 ; odd dims: bytes 1, 3
      const uint32_t be0 = e4m3x2_to_f16x2(prmt(lo, 0, 0x3320)), be1 = e4m3x2_to_f16x2(prmt(hi, 0, 0x3320));
      const uint32_t bo0 = e4m3x2_to_f16x2(prmt(lo, 0, 0x3331)), bo1 = e4m3x2_to_f16x2(prmt(hi, 0, 0x3331));
      mma_f16(o[m][c * 4 + hh * 2 + 0], a0, a1, a2, a3, be0, be1);
      mma_f16(o[m][c * 4 + hh * 2 + 1], a0, a1, a2, a3, bo0, bo1);
     }
    }
   }
  }
  __syncthreads();
 }
 cp_wait<0>();
 __syncthreads();
 // row sums over the quad
#pragma unroll
 for (int m = 0; m < MTW; ++m)
#pragma unroll
  for (int h = 0; h < 2; ++h) {
   float l = lrow[m][h];
   l += __shfl_xor_sync(0xffffffffu, l, 1);
   l += __shfl_xor_sync(0xffffffffu, l, 2);
   lrow[m][h] = l;
  }
 // KS = 2: merge the two key halves (warps w and w + 2 hold the same rows)
 if constexpr (KS == 2) {
  if (warp >= 2) {
#pragma unroll
   for (int m = 0; m < MTW; ++m)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const int r = g + 8 * h;
#pragma unroll
     for (int n = 0; n < 8; ++n) {
      red[warp][m][r][n * 8 + 2 * t] = o[m][n][2 * h];
      red[warp][m][r][n * 8 + 2 * t + 1] = o[m][n][2 * h + 1];
     }
     if (t == 0) {
      red[warp][m][r][64] = mrow[m][h];
      red[warp][m][r][65] = lrow[m][h];
     }
    }
  }
  __syncthreads();
  if (warp >= 2) return;
#pragma unroll
  for (int m = 0; m < MTW; ++m)
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int r = g + 8 * h;
    const float m2 = red[warp + 2][m][r][64], l2 = red[warp + 2][m][r][65];
    const float mn = fmaxf(mrow[m][h], m2);
    const float ms = mn == -INFINITY ? 0.f : mn;
    const float a1 = exp2f(mrow[m][h] - ms), a2 = exp2f(m2 - ms);
    lrow[m][h] = lrow[m][h] * a1 + l2 * a2;
    mrow[m][h] = mn;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
     o[m][n][2 * h] = o[m][n][2 * h] * a1 + red[warp + 2][m][r][n * 8 + 2 * t] * a2;
     o[m][n][2 * h + 1] = o[m][n][2 * h + 1] * a1 + red[warp + 2][m][r][n * 8 + 2 * t + 1] * a2;
    }
   }
 }
 // write the partial: rows (query i, q head hk*8 + hh); dims: n-tile n = c*4 + hh2*2 + parity, column 2t + q
 // -> dim 32c + 16*hh2 + 2*(2t + q) + parity
 const size_t cta = (size_t)b * p.ns + split;
#pragma unroll
 for (int m = 0; m < MTW; ++m)
#pragma unroll
  for (int h = 0; h < 2; ++h) {
   const int r = (mg * MTW + m) * 16 + g + 8 * h;
   if (r >= rows) continue;
   const int qi = r >> 3, hh = r & 7;
   const int orow = qi * 16 + hk * 8 + hh;
   float* op = p.part_o + (cta * (L * 16) + orow) * HD;
#pragma unroll
   for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int hh2 = 0; hh2 < 2; ++hh2) {
     const int d0 = 32 * c + 16 * hh2 + 4 * t;
     float4 v;
     v.x = o[m][c * 4 + hh2 * 2 + 0][2 * h];
     v.y = o[m][c * 4 + hh2 * 2 + 1][2 * h];
     v.z = o[m][c * 4 + hh2 * 2 + 0][2 * h + 1];
     v.w = o[m][c * 4 + hh2 * 2 + 1][2 * h + 1];
     *reinterpret_cast<float4*>(op + d0) = v;
    }
   if (t == 0) {
    p.part_ml[(cta * (L * 16) + orow) * 2] = mrow[m][h];
    p.part_ml[(cta * (L * 16) + orow) * 2 + 1] = lrow[m][h];
   }
  }
}
// out[token][head*64 + d] bf16 = rmsnorm_64(merge over the ns splits) * sigmoid(gate[token][head*64 + d]).
// One CTA (256 threads) per (token, head): 8 groups of 32 lanes take splits s = group (mod 8), lane = 2 dims.
template <typename TG, int NJ>
__global__ void __launch_bounds__(256) attn_combine(const float* part_o, const float* part_ml,
                          const float* __restrict__ v_scale, int T, int L, int ns,
                          const TG* __restrict__ gate, int gate_ld, float eps,
                          __nv_bfloat16* __restrict__ out) {
 // Early trigger: the o projection launches before this merge's wait (its pre-wait part streams static weights
 // only), overlapping its weight prefetch with the merge; faster than triggering after the wait for every merge.
 pdl_trigger();
 pdl_wait();
 __shared__ float sm[8], sl[8], so[8][64];
 const int tok = blockIdx.x >> 4, head = blockIdx.x & 15;
 const int grp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int b = tok / L, qi = tok - b * L;
 const int orow = qi * 16 + head;
 const size_t stride = (size_t)L * 16;
 const size_t base0 = (size_t)b * ns * stride + orow;
 float l = 0.f, o0 = 0.f, o1 = 0.f;
 if (ns <= 8 * NJ) {
  // short lists: splits grp + 8 j (j < NJ) in one round trip, rescaled after the max
  float2 mlv[NJ], ov[NJ];
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
   const int s = grp + 8 * j;
   const size_t base = base0 + s * stride;
   mlv[j] = s < ns ? *reinterpret_cast<const float2*>(part_ml + base * 2) : make_float2(-INFINITY, 0.f);
   ov[j] = s < ns ? *reinterpret_cast<const float2*>(part_o + base * HD + 2 * lane) : make_float2(0.f, 0.f);
  }
  float mg = mlv[0].x;
#pragma unroll
  for (int j = 1; j < NJ; ++j) mg = fmaxf(mg, mlv[j].x);
  if (lane == 0) sm[grp] = mg;
  __syncthreads();
  float M = sm[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) M = fmaxf(M, sm[i]);
  const float ms = M == -INFINITY ? 0.f : M;
#pragma unroll
  for (int j = 0; j < NJ; ++j) {
   const float a = mlv[j].x == -INFINITY ? 0.f : exp2f(mlv[j].x - ms);
   l += a * mlv[j].y;
   o0 += a * ov[j].x;
   o1 += a * ov[j].y;
  }
 } else {
  float M = -INFINITY;
  for (int s = threadIdx.x; s < ns; s += 256) M = fmaxf(M, part_ml[(base0 + s * stride) * 2]);
#pragma unroll
  for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  if (lane == 0) sm[grp] = M;
  __syncthreads();
  M = sm[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) M = fmaxf(M, sm[i]);
  const float ms = M == -INFINITY ? 0.f : M;
#pragma unroll 4
  for (int s = grp; s < ns; s += 8) {
   const size_t base = base0 + s * stride;
   const float m = part_ml[base * 2];
   const float a = m == -INFINITY ? 0.f : exp2f(m - ms);
   l += a * part_ml[base * 2 + 1];
   const float2 v = *reinterpret_cast<const float2*>(part_o + base * HD + 2 * lane);
   o0 += a * v.x;
   o1 += a * v.y;
  }
 }
 __syncthreads();
 if (lane == 0) sl[grp] = l;
 so[grp][2 * lane] = o0;
 so[grp][2 * lane + 1] = o1;
 __syncthreads();
 if (grp == 0) {
  float lt = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   lt += sl[i];
   a0 += so[i][2 * lane];
   a1 += so[i][2 * lane + 1];
  }
  const float inv = lt > 0.f ? *v_scale / lt : 0.f;
  // BF16-rounded output (as SGLang), then the gated per-head RMSNorm
  a0 = __bfloat162float(__float2bfloat16(a0 * inv));
  a1 = __bfloat162float(__float2bfloat16(a1 * inv));
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / 64.f) + eps);
  const TG* gp = gate + (size_t)tok * gate_ld + head * HD + 2 * lane;
  const float g0 = fused::to_f(gp[0]), g1 = fused::to_f(gp[1]);
  a0 = a0 * r / (1.f + __expf(-g0));
  a1 = a1 * r / (1.f + __expf(-g1));
  *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * 16 + head) * HD + 2 * lane) = __floats2bfloat162_rn(a0, a1);
 }
}
// Split-KV merge, one warp per (token, head) (as av::combine3): gate and v_scale before the wait, then (m, l)
// (lane = split) and partial rows (lane = 2 dims, CH splits) in one round trip.
template <typename TG, int CH>
__global__ void __launch_bounds__(256, CH <= 16 ? 4 : 2) attn_combine_w(const float* part_o, const float* part_ml,
                                   const float* __restrict__ v_scale, int T, int L,
                                   int ns, const TG* __restrict__ gate, int gate_ld,
                                   float eps, __nv_bfloat16* __restrict__ out) {
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int tok = blockIdx.x >> 1, head = (blockIdx.x & 1) * 8 + warp;
 const int b = tok / L, qi = tok - b * L;
 const int orow = qi * 16 + head;
 const size_t stride = (size_t)L * 16;
 float g0, g1;
 {
  const TG* gp = gate + (size_t)tok * gate_ld + head * HD + 2 * lane;
  if constexpr (sizeof(TG) == 4) {
   g0 = ld_pref(reinterpret_cast<const float*>(gp));
   g1 = ld_pref(reinterpret_cast<const float*>(gp) + 1);
  } else {
   g0 = fused::to_f(gp[0]);
   g1 = fused::to_f(gp[1]);
  }
 }
 const float vsc = ld_pref(v_scale);
 // early trigger (as attn_combine)
 pdl_trigger();
 pdl_wait();
 const size_t base0 = (size_t)b * ns * stride + orow;
 float Mrun = -INFINITY, l = 0.f, o0 = 0.f, o1 = 0.f;
 for (int r0 = 0; r0 < ns; r0 += 32) {
  const int s = r0 + lane;
  const float2 mlv = s < ns ? *reinterpret_cast<const float2*>(part_ml + (base0 + (size_t)s * stride) * 2)
               : make_float2(-INFINITY, 0.f);
  float2 v[CH];
#pragma unroll
  for (int i = 0; i < CH; ++i)
   v[i] = r0 + i < ns ? *reinterpret_cast<const float2*>(part_o + (base0 + (size_t)(r0 + i) * stride) * HD + 2 * lane)
            : make_float2(0.f, 0.f);
  float M = mlv.x;
#pragma unroll
  for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  M = fmaxf(M, Mrun);
  const float ms = M == -INFINITY ? 0.f : M;
  const float rs = Mrun == -INFINITY ? 0.f : exp2f(Mrun - ms);
  Mrun = M;
  l *= rs;
  o0 *= rs;
  o1 *= rs;
  const float a = mlv.x == -INFINITY ? 0.f : exp2f(mlv.x - ms);
  l += a * mlv.y;
#pragma unroll
  for (int i = 0; i < CH; ++i) {
   const float ai = __shfl_sync(0xffffffffu, a, i);
   o0 += ai * v[i].x;
   o1 += ai * v[i].y;
  }
#pragma unroll 1
  for (int c0 = CH; c0 < 32 && r0 + c0 < ns; c0 += CH) {
#pragma unroll
   for (int i = 0; i < CH; ++i)
    v[i] = r0 + c0 + i < ns
         ? *reinterpret_cast<const float2*>(part_o + (base0 + (size_t)(r0 + c0 + i) * stride) * HD + 2 * lane)
         : make_float2(0.f, 0.f);
#pragma unroll
   for (int i = 0; i < CH; ++i) {
    const float ai = __shfl_sync(0xffffffffu, a, c0 + i);
    o0 += ai * v[i].x;
    o1 += ai * v[i].y;
   }
  }
 }
#pragma unroll
 for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
 const float inv = l > 0.f ? vsc / l : 0.f;
 float a0 = __bfloat162float(__float2bfloat16(o0 * inv));
 float a1 = __bfloat162float(__float2bfloat16(o1 * inv));
 float ss = a0 * a0 + a1 * a1;
#pragma unroll
 for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
 const float r = rsqrtf(ss * (1.f / 64.f) + eps);
 a0 = a0 * r / (1.f + __expf(-g0));
 a1 = a1 * r / (1.f + __expf(-g1));
 *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * 16 + head) * HD + 2 * lane) = __floats2bfloat162_rn(a0, a1);
}
// attn_combine for long split lists (ns >= ATTN_WIDE_MIN_SPLITS): per round of 256 splits thread = one split's weight,
// then warp w sums splits 32 w .. +31 (lane = 2 dims) with all 32 row loads in flight.
template <typename TG>
__global__ void __launch_bounds__(256) attn_combine_wide(const float* part_o, const float* part_ml,
                          const float* __restrict__ v_scale, int T, int L, int ns,
                          const TG* __restrict__ gate, int gate_ld, float eps,
                          __nv_bfloat16* __restrict__ out) {
 pdl_trigger(); // early trigger (as attn_combine)
 pdl_wait();
 __shared__ float sm[8], sl[8], so[8][64];
 const int tok = blockIdx.x >> 4, head = blockIdx.x & 15;
 const int grp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int b = tok / L, qi = tok - b * L;
 const int orow = qi * 16 + head;
 const size_t stride = (size_t)L * 16;
 const size_t base0 = (size_t)b * ns * stride + orow;
 float M = -INFINITY;
 for (int s = threadIdx.x; s < ns; s += 256) M = fmaxf(M, part_ml[(base0 + s * stride) * 2]);
#pragma unroll
 for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
 if (lane == 0) sm[grp] = M;
 __syncthreads();
 M = sm[0];
#pragma unroll
 for (int i = 1; i < 8; ++i) M = fmaxf(M, sm[i]);
 const float ms = M == -INFINITY ? 0.f : M;
 // weights broadcast by shuffle
 float l = 0.f, o0 = 0.f, o1 = 0.f;
 for (int r0 = 0; r0 < ns; r0 += 256) {
  const int s = r0 + threadIdx.x;
  float a = 0.f;
  if (s < ns) {
   const float2 mlv = *reinterpret_cast<const float2*>(part_ml + (base0 + s * stride) * 2);
   a = mlv.x == -INFINITY ? 0.f : exp2f(mlv.x - ms);
   l += a * mlv.y;
  }
  const int sw = r0 + grp * 32;
  float2 v[32];
#pragma unroll
  for (int i = 0; i < 32; ++i)
   v[i] = sw + i < ns ? *reinterpret_cast<const float2*>(part_o + (base0 + (sw + i) * stride) * HD + 2 * lane)
            : make_float2(0.f, 0.f);
#pragma unroll
  for (int i = 0; i < 32; ++i) {
   const float ai = __shfl_sync(0xffffffffu, a, i);
   o0 += ai * v[i].x;
   o1 += ai * v[i].y;
  }
 }
#pragma unroll
 for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
 __syncthreads();
 if (lane == 0) sl[grp] = l;
 so[grp][2 * lane] = o0;
 so[grp][2 * lane + 1] = o1;
 __syncthreads();
 if (grp == 0) {
  float lt = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   lt += sl[i];
   a0 += so[i][2 * lane];
   a1 += so[i][2 * lane + 1];
  }
  const float inv = lt > 0.f ? *v_scale / lt : 0.f;
  // BF16-rounded output (as SGLang), then the gated per-head RMSNorm
  a0 = __bfloat162float(__float2bfloat16(a0 * inv));
  a1 = __bfloat162float(__float2bfloat16(a1 * inv));
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / 64.f) + eps);
  const TG* gp = gate + (size_t)tok * gate_ld + head * HD + 2 * lane;
  const float g0 = fused::to_f(gp[0]), g1 = fused::to_f(gp[1]);
  a0 = a0 * r / (1.f + __expf(-g0));
  a1 = a1 * r / (1.f + __expf(-g1));
  *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * 16 + head) * HD + 2 * lane) = __floats2bfloat162_rn(a0, a1);
 }
}
} // namespace attn
namespace attn {
constexpr int MAXCHUNK = 2048;
constexpr int SMEM_BYTES = 2 * NSTAGE * TK * ROWB + (MAXCHUNK + 1) * 4; // + page-table slice
}
// generated by gen_av.py
#pragma once
namespace av {
__device__ __forceinline__ void qk_n64_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
 asm volatile(
   "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
   : "l"(da), "l"(db), "r"(scale_d));
}
// O[64 x 72] += P[64 x 32] (E4M3, registers) * V^T (E4M3, K-major smem descriptor), accumulate
__device__ __forceinline__ void pv8_n72(float* d, const uint32_t* a, uint64_t desc) {
 asm volatile(
   "{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\nwgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
} // namespace av
// Persistent paged FP8 E4M3 attention for verify steps (L <= 8), GQA 16:2, hd 64: a KV head's L * 8 <= 64 query rows
// are one wgmma M=64 tile. All sequences' keys laid end to end are cut into gridDim.x (= SM count) equal ranges, one
// per CTA; a range crossing a sequence boundary yields one segment per sequence. CTA = 5 warpgroups (640 threads):
//  WG0 (32 regs): loaders: 64-key tiles (64 cache rows of K and V, 128 B: both KV heads) by 16 B cp.async into an
//    NS-stage ring, one mbarrier per stage; page-table entries PD tiles ahead (covered by tile t - PD's barrier).
//  WG1-4 (112 regs): warpgroup cw = 2 par + h: KV head h, tiles of parity par. Per tile: S = Q K^T (wgmma e4m3) and
//    V -> V^T, stage released; log2 softmax against a per-warp reference max (raised only past the TH headroom);
//    P V by wgmma.
namespace av {
#define AV_2C 0 // two 384-thread CTAs per SM (loader + one consumer warpgroup per KV head)
#define AV_NS 10
#define AV_RS 16
#define AV_PD (AV_NS < 8 ? AV_NS : 8) // <= NS: the loader waits on stage (t - PD) % NS
#define AV_MAXB 1024
constexpr int NCW = AV_2C ? 2 : 4; // consumer warpgroups per CTA
constexpr int NPAR = NCW / 2; // tile parities
constexpr int TN = 64; // keys per tile
constexpr int NS = AV_NS; // ring stages
constexpr int STAGE = TN * 128 * 2; // K rows then V rows (swizzled 128 B)
constexpr int RS = AV_RS; // page-table slots
static_assert(AV_PD <= AV_NS && 2 * AV_PD <= AV_RS, "AV_PD");
constexpr int PD = AV_PD; // page-table prefetch distance (tiles)
constexpr int MAXB = AV_MAXB;
constexpr int QBUF = 64 * 64; // per consumer WG: 64 query rows x 64 B
constexpr int FSTAGE = TN * 128; // V^T buffer of one tile and head
constexpr int OFF_F = NS * STAGE; // one V^T buffer per consumer WG
constexpr int OFF_Q = OFF_F + NCW * FSTAGE;
constexpr int OFF_BAR = OFF_Q + NCW * QBUF;
constexpr int NBAR = 2 * NS;
constexpr int OFF_IDX = OFF_BAR + ((NBAR * 8 + 127) / 128) * 128;
constexpr int OFF_PRE = OFF_IDX + RS * TN * 4;
#define AV_PMERGE 1
#define AV_TSPLIT 1
// AV_PMERGE: a head's two tile parities merge in the CTA at each segment end (one partial per CTA and sequence, slot
// cta + b); the odd warpgroup's (mu, l) go through OFF_X, its O through the head's two (then free) f16 V buffers.
constexpr int SLOTS_PER = AV_PMERGE ? 1 : 2;
constexpr int TSPLIT_UNIT = AV_TSPLIT ? TN : 1;
constexpr int OFF_X = OFF_PRE + 2 * (MAXB + 1) * 4;
constexpr int SMEM_BYTES = OFF_X + (AV_PMERGE && !AV_2C ? 2 * 2048 : 0) + 1024; // + alignment slack
constexpr int NTHR = 128 * (1 + NCW); // WG0 producer + NCW consumer warpgroups
static_assert(!AV_2C || SMEM_BYTES <= 113 * 1024, "AV_2C: two CTAs per SM");
constexpr int CREG = AV_2C ? 104 : 112; // consumer registers (setmaxnreg) <= (65536 - 128 * 32) / 512
#define AV_F8PV 1 // P V in FP8: E4M3 P, raw V^T + a ones row for the row sums
constexpr float TH = 8.f; // log2 headroom above the reference max before a rescale
#define AV_PSH 5 // P of the reference max = 2^5 after a rescale
// AV_F8PV: P = 2^(x + PSH) (x = log2 score - mu), rescaled when x + PSH > THP (P <= 2^8.5 < E4M3's 448): the E4M3
// normal range covers P down to 2^-(6 + PSH) of the reference instead of 2^-6; O and l carry the same 2^PSH (cancels).
constexpr float PSH = AV_F8PV ? (float)AV_PSH : 0.f;
constexpr float THP = AV_F8PV ? 8.5f : TH; // rescale when x + PSH exceeds this (2^8.5 = 362 < 448)
#define AV_LDSM_EARLY 1
#define PROF_T(acc, stmt) do { stmt; } while (0)
#define TLREC(k) do { } while (0)
#define TLREC_L(k) do { } while (0)
#define AV_ONEFENCE 0
#define AV_PIPE 0 // 1: FA3-style overlap (QK(next) + PV(this) + V^T(next) in flight); V^T double-buffered
#define AV_SPEC 0
#define AV_PREW_TILES AV_PD // <= PD
struct Params {
 const uint8_t* q; // [T][16][64] e4m3
 const uint8_t* kc;
 const uint8_t* vc;
 const int* page_table;
 const int* cache_seqlens;
 const float* k_scale;
 float* part_o; // [slots][L*16][64]
 float* part_ml; // [slots][L*16][2]
 int* slot_info; // [B][2] first slot, count; with ikm: per-sequence arrival counters (zero between calls)
 int B, maxp, page, window, L;
 int xc; // AV_TSPLIT: cost of a segment start, in tiles
 float scale_log2;
 // ikm (in-kernel merge): the last CTA to finish a sequence merges its partials + gated RMSNorm, writes out
 int ikm, gate_f32, gate_ld;
 const void* gate;
 const float* v_scale;
 float eps;
 __nv_bfloat16* out;
};
__device__ __forceinline__ void mbar_init(uint32_t a, int n) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint32_t a) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory");
}
// arrive once `dep` (computed from the stage's smem loads) exists: otherwise ptxas may issue the arrive while an LDSM
// of the stage is in flight (a register only named in the asm is dead to it) and the refill races the read (WAR).
// Storing `dep` to a scratch word waits for the loads; the arrive (release) follows the store.
__device__ __forceinline__ void mbar_arrive_after(uint32_t a, uint32_t scratch, uint32_t dep) {
 asm volatile("st.shared.b32 [%1], %2;\n\tmbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a), "r"(scratch), "r"(dep)
       : "memory");
}
__device__ __forceinline__ void mbar_arrive_cp(uint32_t a) {
 asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory");
}
#define AV_SUSP 1
__device__ __forceinline__ void mbar_wait(uint32_t a, uint32_t parity) {
 if (AV_SUSP) // suspend-time hint: sleep instead of busy polling
  asm volatile(
    "{\n .reg .pred P1;\n LAB_WAIT:\n"
    " mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1, %2;\n"
    " @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}" ::"r"(a),
    "r"(parity), "r"(0x989680)
    : "memory");
 else
  asm volatile(
    "{\n .reg .pred P1;\n LAB_WAIT:\n"
    " mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n"
    " @P1 bra DONE;\n bra LAB_WAIT;\n DONE:\n}" ::"r"(a),
    "r"(parity)
    : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N>
__device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
template <int R>
__device__ __forceinline__ void setmaxnreg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(R)); }
template <int R>
__device__ __forceinline__ void setmaxnreg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(R)); }
// keeps the compiler from moving wgmma operand register accesses across issue / wait points
template <int N>
__device__ __forceinline__ void fence_f(float* r) {
#pragma unroll
 for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ float f16lo(uint32_t a) {
 float r;
 asm("{\n .reg .f16 x, y;\n mov.b32 {x, y}, %1;\n cvt.f32.f16 %0, x;\n}" : "=f"(r) : "r"(a));
 return r;
}
__device__ __forceinline__ float f16hi(uint32_t a) {
 float r;
 asm("{\n .reg .f16 x, y;\n mov.b32 {x, y}, %1;\n cvt.f32.f16 %0, y;\n}" : "=f"(r) : "r"(a));
 return r;
}
__device__ __forceinline__ void sts128(uint32_t a, uint4 v) {
 asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
__device__ __forceinline__ void sts32(uint32_t a, uint32_t v) {
 asm volatile("st.shared.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
// four floats -> E4M3 bytes [x0, x1, x2, x3] (x0 in the low byte), saturating
__device__ __forceinline__ uint32_t pack_e4m3x4(float x0, float x1, float x2, float x3) {
 uint32_t r;
 asm("{\n .reg .b16 l, h;\n cvt.rn.satfinite.e4m3x2.f32 l, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 h, %4, %3;\n"
   " mov.b32 %0, {l, h};\n}" : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
 return r;
}
__device__ __forceinline__ int lds32(uint32_t a) {
 int v;
 asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a));
 return v;
}
// Segments of this CTA's key range: sequence b, keys [k0, k1), partial slot cta + b.
struct SegIt {
 int b, pos, end;
};
// Key ranges (attn_dec; attn_vfy without AV_TSPLIT): sequence b spans [pre[b], pre[b + 1]); lo[b] = its first key.
struct Shared {
 const int* pre; // [B + 1] prefix of the key ranges
 const int* lo; // [B] first key of each range
};
__device__ __forceinline__ int seg_nk(const Shared& sh, int b) { return sh.lo[b] + (sh.pre[b + 1] - sh.pre[b]); }
__device__ __forceinline__ int seg_lo(const Shared& sh, int b) { return sh.lo[b]; }
__device__ __forceinline__ bool seg_next(SegIt& it, const Shared& sh, int& b, int& k0, int& k1) {
 if (it.pos >= it.end) return false;
 b = it.b;
 const int f1 = min(it.end, sh.pre[b + 1]);
 k0 = sh.lo[b] + it.pos - sh.pre[b];
 k1 = k0 + (f1 - it.pos);
 it.pos = f1;
 it.b = b + 1;
 return true;
}
// AV_TSPLIT (attn_vfy): CTA ranges cut in cost units: xc for a segment start (Q reload, partial write, parity merge),
// then one per 64-key tile (full or not, a tile costs about the same), so no tile is split between CTAs and CTA costs
// are equal. Sequence b spans [pre[b], pre[b + 1]); nk[b] = cache_seqlens[b].
struct ShT {
 const int* pre; // [B + 1] prefix of the costs
 const int* nk; // [B] sequence lengths
 int window, L, xc;
};
__device__ __forceinline__ int seg_nk(const ShT& sh, int b) { return sh.nk[b]; }
__device__ __forceinline__ int seg_lo(const ShT& sh, int b) {
 const int nk = sh.nk[b];
 return sh.window ? max(0, nk - sh.L - sh.window + 1) : 0;
}
__device__ __forceinline__ bool seg_next(SegIt& it, const ShT& sh, int& b, int& k0, int& k1) {
 // a piece with only start units of b has no segment
 for (;;) {
  if (it.pos >= it.end) return false;
  b = it.b;
  const int t0 = sh.pre[b] + sh.xc;
  const int f0 = max(it.pos, t0), f1 = min(it.end, sh.pre[b + 1]);
  it.pos = f1;
  it.b = b + 1;
  if (f0 < f1) {
   const int l0 = seg_lo(sh, b);
   k0 = l0 + (f0 - t0) * TN;
   k1 = min(sh.nk[b], l0 + (f1 - t0) * TN);
   return true;
  }
 }
}
// Tile iterator across segments.
struct TileIt {
 SegIt seg;
 int b, kb, k1;
 bool valid;
};
template <class SH>
__device__ __forceinline__ void tile_first(TileIt& t, const SH& sh) {
 int b, k0, k1;
 t.valid = seg_next(t.seg, sh, b, k0, k1);
 if (t.valid) { t.b = b; t.kb = k0; t.k1 = k1; }
}
template <class SH>
__device__ __forceinline__ void tile_adv(TileIt& t, const SH& sh) {
 if (!t.valid) return;
 if (t.kb + TN < t.k1) { t.kb += TN; return; }
 tile_first(t, sh);
}
// MODE: only 0 is built (nonzero: diagnostic variants that skip work).
// OF: one proxy fence per tile (QK^T after the V^T stores; also covers the landed rows): wins at many tiles per CTA,
// loses at a few (QK^T no longer overlaps the V^T stores).
template <int MODE, bool OF = false>
__global__ void __launch_bounds__(NTHR, AV_2C ? 2 : 1) attn_vfy(Params p) {
 extern __shared__ uint8_t smem_raw[];
 const uint32_t sbase = (attn::smem_u32(smem_raw) + 1023) & ~1023u;
 uint8_t* smem = smem_raw + (sbase - attn::smem_u32(smem_raw));
 const uint32_t bar = sbase + OFF_BAR;
 // per stage: landed (128 loader threads), empty (8 consumer warps)
 auto landed_b = [&](int s) { return bar + s * 8; };
 auto empty_b = [&](int s) { return bar + (NS + s) * 8; };
 int* pre = reinterpret_cast<int*>(smem + OFF_PRE);
 int* lo = pre + MAXB + 1;
 const uint32_t sidx = sbase + OFF_IDX;
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int B = p.B, L = p.L;
 TLREC(0);
 // Key ranges (step inputs: before the wait).
 if (warp == 0) {
  int carry = 0;
  for (int b0 = 0; b0 < B; b0 += 32) {
   const int b = b0 + lane;
   int len = 0;
   if (b < B) {
    const int nk = p.cache_seqlens[b];
    const int l0 = p.window ? max(0, nk - L - p.window + 1) : 0;
    lo[b] = AV_TSPLIT ? nk : l0;
    len = AV_TSPLIT ? (nk - l0 + TN - 1) / TN + p.xc : nk - l0;
   }
   int x = len;
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
   }
   if (b < B) pre[b + 1] = carry + x;
   carry += __shfl_sync(0xffffffffu, x, 31);
  }
  if (lane == 0) pre[0] = 0;
 }
 if (tid == 32) {
  for (int s = 0; s < NS; ++s) {
   mbar_init(landed_b(s), 128);
   mbar_init(empty_b(s), 8);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 const ShT sh{pre, lo, p.window, L, p.xc}; // lo[] holds the lengths here
 const int total = pre[B];
 const int G = gridDim.x, c = blockIdx.x;
 const int Q = (total + G - 1) / G;
 SegIt seg0;
 seg0.pos = min(total, c * Q);
 seg0.end = min(total, seg0.pos + Q);
 {
  int lo_i = 0, hi_i = B - 1; // last b with pre[b] <= pos
  while (lo_i < hi_i) {
   const int mid = (lo_i + hi_i + 1) >> 1;
   if (pre[mid] <= seg0.pos) lo_i = mid; else hi_i = mid - 1;
  }
  seg0.b = lo_i;
 }
 if (warp < 4) {
  setmaxnreg_dec<32>();
  TileIt cur;
  cur.seg = seg0;
  tile_first(cur, sh);
  // ---- loaders (warps 0-3): thread -> 16 B chunk ch of rows kr + 16 j. Tile u + PD's page-table entries are
  // fetched by cp.async with tile u's rows, so tile u's landed barrier covers them.
  const int ch = tid & 7, kr = tid >> 3; // kr 0..15
  TileIt far = cur;
  auto prefetch = [&](int u) { // tile u's page-table entries -> slot u % RS
   if (tid < TN && far.valid) {
    const int key = far.kb + tid;
    if (key < far.k1) {
     const int* src = p.page_table + (size_t)far.b * p.maxp;
     if (p.page == 1) src += key; else src += key / p.page;
     asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sidx + ((u % RS) * TN + tid) * 4), "l"(src)
           : "memory");
    }
   }
   tile_adv(far, sh);
  };
  for (int u = 0; u < PD; ++u) prefetch(u);
  asm volatile("cp.async.wait_all;" ::: "memory");
  named_bar(1, 128);
  // tile t: gathers into stage t % NS (entries from slot t % RS), then tile t + PD's entries
  auto issue = [&](int t) {
    const int s = t % NS, ps = t % RS;
    if (t >= NS) PROF_T(lf_[0], mbar_wait(empty_b(s), ((t / NS) - 1) & 1));
    if (t >= PD) PROF_T(lf_[1], mbar_wait(landed_b((t - PD) % NS), ((t - PD) / NS) & 1)); // covers tile t's entries
    int rowv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) rowv[j] = lds32(sidx + (ps * TN + kr + 16 * j) * 4);
    // slot (t + PD) % RS was last read at tile t + PD - RS <= t - PD, whose readers arrived on tile t - PD's
    // landed barrier waited above (after their reads): safe to refill
    prefetch(t + PD);
    const uint32_t dk = sbase + s * STAGE, dv = dk + TN * 128;
    if (p.page != 1) { // row = entry * page + key % page
#pragma unroll
     for (int j = 0; j < 4; ++j) rowv[j] = rowv[j] * p.page + (cur.kb + kr + 16 * j) % p.page;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const int r = kr + 16 * j;
     const int key = cur.kb + r;
     const bool ok = key < cur.k1;
     int row = rowv[j];
     const size_t off = (size_t)(ok ? row : 0) * 128 + ch * 16;
     if (MODE != 2) {
      attn::cp_async16(dk + attn::swz(r, ch), p.kc + off, ok);
      attn::cp_async16(dv + attn::swz(r, ch), p.vc + off, ok);
     }
    }
    mbar_arrive_cp(landed_b(s));
  };
  int t = 0;
  // Leading tiles with only keys older than the new tokens are step inputs: gathered before the wait (up to PD
  // tiles: entries already staged, no ring waits).
  for (; cur.valid && t < AV_PREW_TILES; ++t, tile_adv(cur, sh)) {
   const int end = min(cur.k1, cur.kb + TN);
   if (end > seg_nk(sh, cur.b) - L) break;
   issue(t);
  }
  pdl_wait(); // the new cache rows are written by the previous kernel
  TLREC_L(15);
  for (; cur.valid; ++t, tile_adv(cur, sh)) issue(t);
  return;
 }
 // ---- consumers: warpgroup 1 + cw (cw = 2 par + h): KV head h, tiles of parity par
 setmaxnreg_inc<CREG>();
 pdl_wait();
 TLREC(1);
 // INVARIANT: trigger after own griddepcontrol.wait (see attn_fwd): the merges read the GATE before their wait.
 pdl_trigger();
 const int cw = (warp >> 2) - 1, h = cw & 1, par = cw >> 1;
 const int wtid = tid - 128 * (cw + 1);
 const int wi = warp & 3, g = lane >> 2, tq = lane & 3;
 const int r0 = 16 * wi + g; // rows r0, r0 + 8
 const int rows = L * 8;
 const float c2 = *p.k_scale * p.scale_log2;
 if (c == 0 && !p.ikm) { // the merge's slot ranges
  for (int b = tid - 128; b < B; b += 128 * NCW) {
   const int f = (pre[b] + p.xc) / Q, l = (pre[b + 1] - 1) / Q;
   p.slot_info[2 * b] = SLOTS_PER * (f + b);
   p.slot_info[2 * b + 1] = SLOTS_PER * (l - f + 1);
  }
 }
 int t = 0;
 SegIt seg = seg0;
 int b, k0, k1;
 float sc[32]; // S, then x = s c - mu, then 2^x (in place)
#define SC_FENCE() fence_f<32>(sc)
 constexpr int OSZ = AV_F8PV ? 36 : 32;
 float o[OSZ]; // + O cols 64..71 (64 = row sum of P via V^T's ones row)
 uint32_t pa[4][4];
 // wgmma descriptors (128 B swizzle): low word = address >> 4 (+ LBO), high word = SBO >> 4 | layout
 const uint32_t kdesc0 = ((sbase + h * 64) >> 4) | (1u << 16);
 const uint32_t fbuf = sbase + OFF_F + cw * FSTAGE;
 const uint32_t vdesc0 = (fbuf >> 4) | (64u << 16);
 // V^T (K-major B of the FP8 P V wgmma): [72 rows = dims 0..63, ones, 7 zero rows][64 B = keys in fragment order],
 // 64 B swizzle (chunk c of row n at c ^ ((n >> 1) & 3)); row 64 all 1.0 (e4m3 0x38): O[:, 64] = sum of P.
 static_assert(AV_PMERGE, "AV_F8PV needs AV_PMERGE");
 const uint64_t vdesc8 = (uint64_t)((fbuf >> 4) | (1u << 16)) | ((uint64_t)((512 >> 4) | (2u << 30)) << 32);
 if (!AV_PIPE) sts32(fbuf + 4096 + 4 * wtid, wtid < 16 ? 0x38383838u : 0u);
 // raw V chunk jobs j = wtid + 128 k -> key j >> 2, chunk 4h + (j & 3)
 uint32_t vro[2], vwo[2];
#pragma unroll
 for (int k = 0; k < 2; ++k) {
  const int j = wtid + 128 * k, r = j >> 2;
  vro[k] = TN * 128 + attn::swz(r, 4 * h + (j & 3));
  vwo[k] = attn::swz(r, 2 * (j & 3));
 }
 constexpr uint32_t DHI = (1024 >> 4) | (1u << 30);
 auto mkdesc = [](uint32_t lo) { return (uint64_t)lo | ((uint64_t)DHI << 32); };
 const uint32_t qbuf = sbase + OFF_Q + cw * QBUF;
 const uint64_t qdesc = (uint64_t)((qbuf >> 4) | (1u << 16)) | ((uint64_t)((512 >> 4) | (2u << 30)) << 32); // 64 B swizzle
 while (seg_next(seg, sh, b, k0, k1)) {
  TLREC(2 + 4 * min(si_, 2));
  const int nk = seg_nk(sh, b); // = cache_seqlens[b]
  const int sq = nk - L; // first query's position
  const int nt = (k1 - k0 + TN - 1) / TN;
  const int t0 = t;
  t += nt;
  const int i0 = NPAR == 1 ? 0 : (((t0 & 1) == par) ? 0 : 1); // tiles i0, i0 + NPAR, ...
  named_bar(2 + cw, 128); // the previous segment's QK^T reads are done
#pragma unroll
  for (int k = 0; k < 2; ++k) {
   const int j = wtid + 128 * k, r = j >> 2, ch = j & 3;
   uint4 v = make_uint4(0u, 0u, 0u, 0u);
   if (r < rows)
    v = *reinterpret_cast<const uint4*>(p.q + ((size_t)(b * L + (r >> 3)) * 16 + h * 8 + (r & 7)) * 64 + ch * 16);
   sts128(qbuf + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4), v);
  }
  fence_async_smem();
  named_bar(2 + cw, 128);
  int qpos[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
   const int r = r0 + 8 * hh;
   qpos[hh] = r < rows ? sq + (r >> 3) : -1;
  }
  const int lo_b = seg_lo(sh, b);
#pragma unroll
  for (int i = 0; i < (AV_F8PV ? 36 : 32); ++i) o[i] = 0.f;
  float mu[2] = {0.f, 0.f}, ls[2] = {0.f, 0.f};
  // QK^T of stage st_ into sc; raw V (this head) -> this warpgroup's V^T buffer; then the stage is released
  auto qk = [&](int st_) {
   // V ldmatrix.trans before the QK^T issue (latency overlap)
   uint32_t ve[2][4];
   {
    const uint32_t vst = sbase + st_ * STAGE + TN * 128;
    const int mi = lane >> 3, key = wi * 16 + (mi & 1) * 8 + (lane & 7);
#pragma unroll
    for (int cp = 0; cp < 2; ++cp) {
     const int chunk = h * 4 + 2 * cp + (mi >> 1);
     if (MODE != 3) attn::ldsm_x4_t(ve[cp][0], ve[cp][1], ve[cp][2], ve[cp][3], vst + key * 128 + ((chunk ^ (key & 7)) << 4));
    }
   }
   auto qk_issue = [&]() {
    if (MODE != 1 && MODE != 3) {
     SC_FENCE();
     wg_fence();
     qk_n64_ss(sc, qdesc, mkdesc(kdesc0 + st_ * (STAGE >> 4)), 0);
     qk_n64_ss(sc, qdesc + 2, mkdesc(kdesc0 + st_ * (STAGE >> 4) + 2), 1);
     wg_commit();
    }
   };
   if (!(AV_ONEFENCE || OF)) qk_issue();
   if (MODE == 3) {
    if (lane == 0) mbar_arrive(empty_b(st_));
    return;
   }
   // V -> V^T: warp wi takes keys 16 wi .. +15; lane (g, tq) gets keys 16 wi + {2tq, 2tq+1, 2tq+8, 2tq+9} of dims
   // 2g, 2g+1 = P's E4M3 A-fragment key order (kpos 16 wi + 4 tq + 0..3)
   {
    const uint32_t vst = sbase + st_ * STAGE + TN * 128;
    const int mi = lane >> 3, key = wi * 16 + (mi & 1) * 8 + (lane & 7);
    const uint32_t kp = 16 * wi + 4 * tq;
#pragma unroll
    for (int cp = 0; cp < 2; ++cp) {
     const int chunk = h * 4 + 2 * cp + (mi >> 1);
     uint32_t v0, v1, v2, v3;
     v0 = ve[cp][0]; v1 = ve[cp][1]; v2 = ve[cp][2]; v3 = ve[cp][3];
     (void)chunk;
     const int n0 = 32 * cp + 2 * g, n1 = n0 + 16;
     sts32(fbuf + n0 * 64 + (((kp >> 4) ^ ((n0 >> 1) & 3)) << 4) + (kp & 15), attn::prmt(v0, v1, 0x6420));
     sts32(fbuf + (n0 + 1) * 64 + (((kp >> 4) ^ (((n0 + 1) >> 1) & 3)) << 4) + (kp & 15), attn::prmt(v0, v1, 0x7531));
     sts32(fbuf + n1 * 64 + (((kp >> 4) ^ ((n1 >> 1) & 3)) << 4) + (kp & 15), attn::prmt(v2, v3, 0x6420));
     sts32(fbuf + (n1 + 1) * 64 + (((kp >> 4) ^ (((n1 + 1) >> 1) & 3)) << 4) + (kp & 15), attn::prmt(v2, v3, 0x7531));
    }
   }
   fence_async_smem(); // OF: also covers the landed K rows
   if (AV_ONEFENCE || OF) qk_issue();
   if (MODE != 1 && MODE != 3) {
    wg_wait<0>();
    SC_FENCE();
   }
   if (lane == 0) mbar_arrive(empty_b(st_));
  };
  // softmax of tile i: mask (boundary tiles), x = s c - mu; mu set to the row max on the first tile, raised when
  // x + PSH > THP (per warp: rows are warp-local); P as E4M3 A fragments
  auto softmax = [&](int i, bool first) {
   if (MODE == 1 || MODE == 3) return;
   const int kb = k0 + i * TN;
   const bool need_mask = (kb + TN > sq) || (kb + TN > k1) || (p.window && kb < lo_b + L);
   if (need_mask) {
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
     for (int hh = 0; hh < 2; ++hh)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
       const int key = kb + 8 * j + 2 * tq + e;
       const int qp = qpos[hh];
       const bool vis = key <= qp && key < k1 && (!p.window || key > qp - p.window);
       if (!vis) sc[4 * j + 2 * hh + e] = -INFINITY;
      }
   }
   float mx[2] = {-INFINITY, -INFINITY};
#pragma unroll
   for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
     for (int e = 0; e < 2; ++e) {
      const int i2 = 4 * j + 2 * hh + e;
      sc[i2] = fmaf(sc[i2], c2, PSH - mu[hh]);
      mx[hh] = fmaxf(mx[hh], sc[i2]);
     }
   if (__any_sync(0xffffffffu, first || mx[0] > THP || mx[1] > THP)) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
     float m = mx[hh];
     m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
     m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
     const float d = m == -INFINITY ? 0.f : (first ? m - PSH : fmaxf(m - PSH, 0.f));
     const float alpha = exp2f(-d);
     mu[hh] += d;
     ls[hh] *= alpha;
#pragma unroll
     for (int j = 0; j < 8; ++j) {
      o[4 * j + 2 * hh] *= alpha;
      o[4 * j + 2 * hh + 1] *= alpha;
      sc[4 * j + 2 * hh] -= d;
      sc[4 * j + 2 * hh + 1] -= d;
     }
     if (AV_F8PV) o[32 + 2 * hh] *= alpha; // the row sum (columns 65..71 stay 0)
    }
   }
   // P = 2^x as E4M3 A fragments of the two k32 steps (keys in V^T's order); row sums come from the ones row
#pragma unroll
   for (int m = 0; m < 2; ++m) {
    const int bs = 16 * m;
    pa[m][0] = pack_e4m3x4(exp2f(sc[bs + 0]), exp2f(sc[bs + 1]), exp2f(sc[bs + 4]), exp2f(sc[bs + 5]));
    pa[m][1] = pack_e4m3x4(exp2f(sc[bs + 2]), exp2f(sc[bs + 3]), exp2f(sc[bs + 6]), exp2f(sc[bs + 7]));
    pa[m][2] = pack_e4m3x4(exp2f(sc[bs + 8]), exp2f(sc[bs + 9]), exp2f(sc[bs + 12]), exp2f(sc[bs + 13]));
    pa[m][3] = pack_e4m3x4(exp2f(sc[bs + 10]), exp2f(sc[bs + 11]), exp2f(sc[bs + 14]), exp2f(sc[bs + 15]));
   }
  };
  if (i0 < nt) {
   // per tile: softmax, P V, next QK^T, each waited for (wgmma in flight across barrier waits gets serialized)
   int tt = t0 + i0, s = tt % NS, ph = (tt / NS) & 1;
   PROF_T(pf_[0], mbar_wait(landed_b(s), ph));
   TLREC(2 + 4 * min(si_, 2) + 1);
   if (!(AV_ONEFENCE || OF)) fence_async_smem();
   qk(s);
   for (int i = i0; i < nt; i += NPAR, tt += NPAR) {
    const bool more = i + NPAR < nt;
    int sn = s + NPAR, phn = ph;
    if (sn >= NS) { sn -= NS; phn ^= 1; }
    fence_f<OSZ>(o);
    softmax(i, i == i0);
    if (MODE != 3) PROF_T(pf_[1], named_bar(2 + cw, 128));
    if (MODE != 1 && MODE != 3) {
     fence_f<OSZ>(o);
     wg_fence();
#pragma unroll
     pv8_n72(o, pa[0], vdesc8);
     pv8_n72(o, pa[1], vdesc8 + 2);
     wg_commit();
     wg_wait<0>();
     fence_f<OSZ>(o);
    }
    if (!more) break;
    PROF_T(pf_[0], mbar_wait(landed_b(sn), phn));
    if (!(AV_ONEFENCE || OF)) fence_async_smem();
    qk(sn);
    s = sn;
    ph = phn;
   }
   fence_f<OSZ>(o);
  }
  TLREC(2 + 4 * min(si_, 2) + 2);
  if (NPAR == 2) {
   float* xo0 = reinterpret_cast<float*>(smem + OFF_F + h * FSTAGE);
   float* xo1 = reinterpret_cast<float*>(smem + OFF_F + (2 + h) * FSTAGE);
   float* xm = reinterpret_cast<float*>(smem + OFF_X + h * 2048);
   named_bar(6 + h, 256); // head h's warpgroups are done with the segment
   if (par == 1) {
#pragma unroll
    for (int i = 0; i < 16; ++i) {
     xo0[i * 128 + wtid] = o[i];
     xo1[i * 128 + wtid] = o[16 + i];
    }
    xm[wtid] = mu[0];
    xm[128 + wtid] = mu[1];
    xm[256 + wtid] = AV_F8PV ? o[32] : ls[0];
    xm[384 + wtid] = AV_F8PV ? o[34] : ls[1];
   }
   named_bar(8 + h, 256);
   if (par == 0) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
     const float m1 = xm[hh * 128 + wtid], l1 = xm[256 + hh * 128 + wtid];
     float r0s = o[32 + 2 * hh], r1s = l1; // row sums (4 lanes per row)
     r0s += __shfl_xor_sync(0xffffffffu, r0s, 1);
     r0s += __shfl_xor_sync(0xffffffffu, r0s, 2);
     r1s += __shfl_xor_sync(0xffffffffu, r1s, 1);
     r1s += __shfl_xor_sync(0xffffffffu, r1s, 2);
     const bool v0 = r0s > 0.f, v1 = r1s > 0.f;
     const float M = v0 && v1 ? fmaxf(mu[hh], m1) : (v0 ? mu[hh] : m1);
     const float a0 = v0 ? exp2f(mu[hh] - M) : 0.f, a1 = v1 ? exp2f(m1 - M) : 0.f;
     mu[hh] = M;
     o[32 + 2 * hh] = o[32 + 2 * hh] * a0 + l1 * a1;
#pragma unroll
     for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
       const int i2 = 4 * j + 2 * hh + e;
       o[i2] = o[i2] * a0 + (i2 < 16 ? xo0[i2 * 128 + wtid] : xo1[(i2 - 16) * 128 + wtid]) * a1;
      }
    }
   }
   if (par == 0 && !AV_PIPE) { // restore the ones / zero rows the exchange overwrote
    sts32(sbase + OFF_F + h * FSTAGE + 4096 + 4 * wtid, wtid < 16 ? 0x38383838u : 0u);
    sts32(sbase + OFF_F + (2 + h) * FSTAGE + 4096 + 4 * wtid, wtid < 16 ? 0x38383838u : 0u);
    fence_async_smem();
   }
   named_bar(10 + h, 256); // the odd warpgroup may reuse its buffers
  }
  if (par == 0 && 16 * wi < rows) {
   const size_t slot = (size_t)c + b;
#pragma unroll
   for (int hh = 0; hh < 2; ++hh) {
    float l = o[32 + 2 * hh];
    l += __shfl_xor_sync(0xffffffffu, l, 1);
    l += __shfl_xor_sync(0xffffffffu, l, 2);
    const int r = r0 + 8 * hh;
    if (r < rows) {
     const int orow = (r >> 3) * 16 + h * 8 + (r & 7);
     float* op = p.part_o + (slot * (L * 16) + orow) * 64;
#pragma unroll
     for (int j = 0; j < 8; ++j)
      *reinterpret_cast<float2*>(op + 8 * j + 2 * tq) = make_float2(o[4 * j + 2 * hh], o[4 * j + 2 * hh + 1]);
     if (tq == 0) {
      p.part_ml[(slot * (L * 16) + orow) * 2] = l > 0.f ? mu[hh] : -INFINITY;
      p.part_ml[(slot * (L * 16) + orow) * 2 + 1] = l;
     }
    }
   }
  }
  TLREC(2 + 4 * min(si_, 2) + 3);
 }
 TLREC(13);
 if (p.ikm) {
  // In-kernel merge: after all partials are stored, one thread publishes them (fence, one arrival per sequence)
  // and learns where this CTA arrived last (or alone); those sequences are merged by all 512 consumer threads
  // (thread = (row, 16 dims)), partials staged by cp.async through the idle ring, IKC slots per round trip.
  int* lastb = reinterpret_cast<int*>(smem + OFF_IDX); // [0] count, [1..] sequences
  named_bar(12, 512);
  if (tid == 128) {
   __threadfence();
   SegIt sg = seg0;
   int bb, ka, kz, n = 0;
   while (seg_next(sg, sh, bb, ka, kz)) {
    const int f = (pre[bb] + p.xc) / Q, l = (pre[bb + 1] - 1) / Q;
    bool last = true;
    if (l > f) {
     last = atomicAdd(p.slot_info + bb, 1) == l - f;
     if (last) p.slot_info[bb] = 0; // all others arrived: reset for the next call
    }
    if (last) lastb[1 + n++] = bb;
   }
   lastb[0] = n;
   __threadfence();
  }
  named_bar(12, 512);
  TLREC(10);
  const int nlast = lastb[0];
  const int ct = tid - 128, row = ct >> 2, qd = ct & 3, R = L * 16;
  constexpr int IKC = 5; // 5 x (32 + 4) KB of smem
  static_assert(AV_2C || (IKC * (512 * 64 + 512 * 8) <= OFF_BAR && AV_PMERGE), "ikm staging");
  for (int li = 0; li < nlast; ++li) {
   const int bb = lastb[1 + li];
   const int f = (pre[bb] + p.xc) / Q, l = (pre[bb + 1] - 1) / Q;
   const int first = SLOTS_PER * (f + bb), ns = SLOTS_PER * (l - f + 1);
   const int tok = bb * L + (row >> 4), head = row & 15;
   float g[16];
   if (row < R) {
    if (p.gate_f32) {
     const float4* gp = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(p.gate) + (size_t)tok * p.gate_ld + head * 64 + 16 * qd);
#pragma unroll
     for (int i = 0; i < 4; ++i) { const float4 v = gp[i]; g[4 * i] = v.x; g[4 * i + 1] = v.y; g[4 * i + 2] = v.z; g[4 * i + 3] = v.w; }
    } else {
     const uint4* gp = reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(p.gate) + (size_t)tok * p.gate_ld + head * 64 + 16 * qd);
#pragma unroll
     for (int i = 0; i < 2; ++i) {
      const uint4 v = gp[i];
      const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) { g[8 * i + 2 * k] = __uint_as_float(w[k] << 16); g[8 * i + 2 * k + 1] = __uint_as_float(w[k] & 0xffff0000u); }
     }
    }
   }
   float acc[16], M = -INFINITY, lsum = 0.f;
#pragma unroll
   for (int i = 0; i < 16; ++i) acc[i] = 0.f;
   for (int s0 = 0; s0 < ns; s0 += IKC) {
    const int nc = min(IKC, ns - s0);
    if (row < R) {
     for (int k = 0; k < nc; ++k) {
      const size_t sr = (size_t)(first + s0 + k) * R + row;
      const uint32_t d = sbase + k * (512 * 64 + 512 * 8) + ct * 64; // thread-private staging
      const float* src = p.part_o + sr * 64 + 16 * qd;
#pragma unroll
      for (int i = 0; i < 4; ++i)
       asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(d + 16 * i), "l"(src + 4 * i) : "memory");
     }
     float2 ml[IKC];
#pragma unroll
     for (int k = 0; k < IKC; ++k)
      ml[k] = k < nc ? __ldcg(reinterpret_cast<const float2*>(p.part_ml + ((size_t)(first + s0 + k) * R + row) * 2)) : make_float2(-INFINITY, 0.f);
     asm volatile("cp.async.wait_all;" ::: "memory");
     if (li == 0 && s0 == 0) TLREC(11);
     float Mn = M;
#pragma unroll
     for (int k = 0; k < IKC; ++k) Mn = fmaxf(Mn, ml[k].x);
     const float ms = Mn == -INFINITY ? 0.f : Mn;
     const float rs = M == -INFINITY ? 0.f : exp2f(M - ms);
     M = Mn;
     lsum *= rs;
#pragma unroll
     for (int i = 0; i < 16; ++i) acc[i] *= rs;
#pragma unroll
     for (int k = 0; k < IKC; ++k) {
      if (k >= nc) break;
      const float a = ml[k].x == -INFINITY ? 0.f : exp2f(ml[k].x - ms);
      lsum += a * ml[k].y;
      const float4* op = reinterpret_cast<const float4*>(smem + k * (512 * 64 + 512 * 8) + ct * 64);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
       const float4 v = op[i];
       acc[4 * i] += a * v.x; acc[4 * i + 1] += a * v.y; acc[4 * i + 2] += a * v.z; acc[4 * i + 3] += a * v.w;
      }
     }
    }
   }
   const float inv = lsum > 0.f ? *p.v_scale / lsum : 0.f;
   float ss = 0.f;
#pragma unroll
   for (int i = 0; i < 16; ++i) {
    acc[i] = __bfloat162float(__float2bfloat16(acc[i] * inv));
    ss += acc[i] * acc[i];
   }
   ss += __shfl_xor_sync(0xffffffffu, ss, 1);
   ss += __shfl_xor_sync(0xffffffffu, ss, 2);
   const float r = rsqrtf(ss * (1.f / 64.f) + p.eps);
   if (row < R) {
    uint32_t w[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
     const __nv_bfloat162 h2 = __floats2bfloat162_rn(acc[2 * i] * r / (1.f + __expf(-g[2 * i])), acc[2 * i + 1] * r / (1.f + __expf(-g[2 * i + 1])));
     w[i] = *reinterpret_cast<const uint32_t*>(&h2);
    }
    uint4* op = reinterpret_cast<uint4*>(p.out + ((size_t)tok * 16 + head) * 64 + 16 * qd);
    op[0] = make_uint4(w[0], w[1], w[2], w[3]);
    op[1] = make_uint4(w[4], w[5], w[6], w[7]);
   }
   named_bar(12, 512); // staging reused by the next sequence
   if (li == 0) TLREC(12);
  }
 }
 TLREC(14);
}
// Merge of a sequence's partials (slots slot_info[b]) + the gated per-head RMSNorm, as attn::attn_combine.
template <typename TG, int NWC>
__global__ void __launch_bounds__(NWC * 32) combine(const float* part_o, const float* part_ml,
                       const int* slot_info, const float* __restrict__ v_scale,
                       int L, const TG* __restrict__ gate, int gate_ld, float eps,
                       __nv_bfloat16* __restrict__ out) {
 pdl_trigger(); // early trigger (as attn_combine)
 pdl_wait();
 __shared__ float sm[NWC], sl[NWC], so[NWC][64];
 const int tok = blockIdx.x >> 4, head = blockIdx.x & 15;
 const int grp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int b = tok / L, qi = tok - b * L;
 const int orow = qi * 16 + head;
 const size_t stride = (size_t)L * 16;
 const int first = slot_info[2 * b], ns = slot_info[2 * b + 1];
 const size_t base0 = (size_t)first * stride + orow;
 float M = -INFINITY;
 for (int s = threadIdx.x; s < ns; s += NWC * 32) M = fmaxf(M, part_ml[(base0 + s * stride) * 2]);
#pragma unroll
 for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
 if (lane == 0) sm[grp] = M;
 __syncthreads();
 M = sm[0];
#pragma unroll
 for (int i = 1; i < NWC; ++i) M = fmaxf(M, sm[i]);
 float l = 0.f, o0 = 0.f, o1 = 0.f;
#pragma unroll 4
 for (int s = grp; s < ns; s += NWC) {
  const size_t base = base0 + s * stride;
  const float a = exp2f(part_ml[base * 2] - M);
  l += a * part_ml[base * 2 + 1];
  const float2 v = *reinterpret_cast<const float2*>(part_o + base * 64 + 2 * lane);
  o0 += a * v.x;
  o1 += a * v.y;
 }
 __syncthreads();
 if (lane == 0) sl[grp] = l;
 so[grp][2 * lane] = o0;
 so[grp][2 * lane + 1] = o1;
 __syncthreads();
 if (grp == 0) {
  float lt = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int i = 0; i < NWC; ++i) {
   lt += sl[i];
   a0 += so[i][2 * lane];
   a1 += so[i][2 * lane + 1];
  }
  const float inv = lt > 0.f ? *v_scale / lt : 0.f;
  a0 = __bfloat162float(__float2bfloat16(a0 * inv));
  a1 = __bfloat162float(__float2bfloat16(a1 * inv));
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / 64.f) + eps);
  const TG* gp = gate + (size_t)tok * gate_ld + head * 64 + 2 * lane;
  const float g0 = fused::to_f(gp[0]), g1 = fused::to_f(gp[1]);
  a0 = a0 * r / (1.f + __expf(-g0));
  a1 = a1 * r / (1.f + __expf(-g1));
  *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * 16 + head) * 64 + 2 * lane) = __floats2bfloat162_rn(a0, a1);
 }
}
// Verify merge for short slot lists (attn_vfy partials) + gated per-head RMSNorm: one warp per (token, head), one CTA
// per (token, KV head group). Slot range (from the lengths), gate and v_scale before the wait; then (m, l) (lane =
// slot) and partial rows (lane = 2 dims, CH slots) in one round trip.
template <typename TG, int CH>
__global__ void __launch_bounds__(256, CH <= 16 ? 4 : 2) combine3(const float* part_o, const float* part_ml,
                        const int* __restrict__ cache_seqlens, int B, int window, int G,
                        int per, int unit, int xc, const float* __restrict__ v_scale, int L,
                        const TG* __restrict__ gate, int gate_ld, float eps,
                        __nv_bfloat16* __restrict__ out) {
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int tok = blockIdx.x >> 1, head = (blockIdx.x & 1) * 8 + warp;
 const int b = tok / L, qi = tok - b * L;
 const int orow = qi * 16 + head;
 const size_t stride = (size_t)L * 16;
 float g0, g1;
 {
  const TG* gp = gate + (size_t)tok * gate_ld + head * 64 + 2 * lane;
  if constexpr (sizeof(TG) == 4) {
   g0 = ld_pref(reinterpret_cast<const float*>(gp));
   g1 = ld_pref(reinterpret_cast<const float*>(gp) + 1);
  } else {
   g0 = fused::to_f(gp[0]);
   g1 = fused::to_f(gp[1]);
  }
 }
 int tot = 0, before = 0;
 for (int i = lane; i < B; i += 32) {
  const int nk = ld_pre(cache_seqlens + i);
  const int len = (nk - (window ? max(0, nk - L - window + 1) : 0) + unit - 1) / unit + xc;
  tot += len;
  before += i < b ? len : 0;
 }
#pragma unroll
 for (int o = 16; o; o >>= 1) {
  tot += __shfl_xor_sync(0xffffffffu, tot, o);
  before += __shfl_xor_sync(0xffffffffu, before, o);
 }
 const int nkb = ld_pre(cache_seqlens + b);
 const int lenb = (nkb - (window ? max(0, nkb - L - window + 1) : 0) + unit - 1) / unit + xc;
 const float vsc = ld_pref(v_scale);
 const int Q = (tot + G - 1) / G;
 const int f = (before + xc) / Q, lq = (before + lenb - 1) / Q;
 const int first = per * (f + b), ns = per * (lq - f + 1);
 pdl_trigger(); // early trigger (as attn_combine)
 pdl_wait();
 const size_t base0 = (size_t)first * stride + orow;
 float Mrun = -INFINITY, l = 0.f, o0 = 0.f, o1 = 0.f;
 for (int r0 = 0; r0 < ns; r0 += 32) {
  const int s = r0 + lane;
  const float2 mlv = s < ns ? *reinterpret_cast<const float2*>(part_ml + (base0 + (size_t)s * stride) * 2)
               : make_float2(-INFINITY, 0.f);
  float2 v[CH];
#pragma unroll
  for (int i = 0; i < CH; ++i)
   v[i] = r0 + i < ns ? *reinterpret_cast<const float2*>(part_o + (base0 + (size_t)(r0 + i) * stride) * 64 + 2 * lane)
            : make_float2(0.f, 0.f);
  float M = mlv.x;
#pragma unroll
  for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  M = fmaxf(M, Mrun);
  const float ms = M == -INFINITY ? 0.f : M;
  const float rs = Mrun == -INFINITY ? 0.f : exp2f(Mrun - ms);
  Mrun = M;
  l *= rs;
  o0 *= rs;
  o1 *= rs;
  const float a = mlv.x == -INFINITY ? 0.f : exp2f(mlv.x - ms);
  l += a * mlv.y; // per lane; warp-summed at the end
#pragma unroll
  for (int i = 0; i < CH; ++i) {
   const float ai = __shfl_sync(0xffffffffu, a, i);
   o0 += ai * v[i].x;
   o1 += ai * v[i].y;
  }
#pragma unroll 1
  for (int c0 = CH; c0 < 32 && r0 + c0 < ns; c0 += CH) {
#pragma unroll
   for (int i = 0; i < CH; ++i)
    v[i] = r0 + c0 + i < ns
         ? *reinterpret_cast<const float2*>(part_o + (base0 + (size_t)(r0 + c0 + i) * stride) * 64 + 2 * lane)
         : make_float2(0.f, 0.f);
#pragma unroll
   for (int i = 0; i < CH; ++i) {
    const float ai = __shfl_sync(0xffffffffu, a, c0 + i);
    o0 += ai * v[i].x;
    o1 += ai * v[i].y;
   }
  }
 }
#pragma unroll
 for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
 const float inv = l > 0.f ? vsc / l : 0.f;
 float a0 = __bfloat162float(__float2bfloat16(o0 * inv));
 float a1 = __bfloat162float(__float2bfloat16(o1 * inv));
 float ss = a0 * a0 + a1 * a1;
#pragma unroll
 for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
 const float r = rsqrtf(ss * (1.f / 64.f) + eps);
 a0 = a0 * r / (1.f + __expf(-g0));
 a1 = a1 * r / (1.f + __expf(-g1));
 *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * 16 + head) * 64 + 2 * lane) = __floats2bfloat162_rn(a0, a1);
}
} // namespace av
// Persistent paged FP8 attention for long-context decode (L <= 2), GQA 16:2, hd 64: a dedicated loader ring streams
// page-size-1 gathers at the random-row rate (split-KV attn_fwd: ~3.0 TB/s). Work split as attn_vfy; segment b of CTA
// c writes slot c + b (unique: CTA ranges are monotone in the sequences), merged by av::combine. 12 warps: 0-3 loaders
// (as attn_vfy; tiles of only old rows before griddepcontrol.wait); 4-11 consumer w = 2 j + h: KV head h, tiles
// t % 4 == j: S = Q K^T (mma e4m3), FP32 online softmax (log2), P (f16) V (V converted exactly from E4M3). At a
// segment's end a head's four warps merge through smem and one writes the partial.
namespace adec {
constexpr int TN = 64;
#define ADEC_RINGS 2
#define ADEC_NS (ADEC_RINGS == 4 ? 8 : 10)
constexpr int NS = ADEC_NS;
constexpr int STAGE = TN * 128 * 2; // K rows then V rows
constexpr int RS = 16; // page-table slots
constexpr int PD = 8; // page-table prefetch distance (tiles)
constexpr int MAXB = 1024;
constexpr int NCW = 8; // consumer warps
constexpr int DUMPW = 36; // per consumer warp and lane: o[32], m[2], l[2]
constexpr int OFF_DUMP = NS * STAGE;
constexpr int OFF_BAR = OFF_DUMP + NCW * DUMPW * 32 * 4;
constexpr int OFF_IDX = OFF_BAR + ((2 * NS * 8 + 127) / 128) * 128;
constexpr int OFF_PRE = OFF_IDX + RS * TN * 4;
constexpr int SMEM_BYTES = OFF_PRE + 2 * (MAXB + 1) * 4 + 128;
constexpr int NTHR = 128 + NCW * 32;
// ADEC_RINGS: independent loader rings (2: warps 0-1 even tiles, 2-3 odd). One in-order ring per SM caps the page-1
// gather at ~3.6 TB/s; two reach the ~4.0 TB/s random-row ceiling.
constexpr int LGN = ADEC_RINGS;
struct Params {
 const uint8_t* q; // [T][16][64] e4m3
 const uint8_t* kc;
 const uint8_t* vc;
 const int* page_table;
 const int* cache_seqlens;
 const float* k_scale;
 float* part_o; // [G + B][L*16][64]
 float* part_ml; // [G + B][L*16][2]
 int* slot_info; // [B][2] first slot, count
 int B, maxp, page, window, L;
 float scale_log2;
};
template <int LL>
__global__ void __launch_bounds__(NTHR, 1) attn_dec(Params p) {
 extern __shared__ __align__(128) uint8_t smem[];
 __shared__ uint32_t arrive_scratch[8]; // mbar_arrive_after targets
 const uint32_t sbase = attn::smem_u32(smem);
 const uint32_t bar = sbase + OFF_BAR;
 auto landed_b = [&](int s) { return bar + s * 8; };
 auto empty_b = [&](int s) { return bar + (NS + s) * 8; };
 int* pre = reinterpret_cast<int*>(smem + OFF_PRE);
 int* lo = pre + MAXB + 1;
 const uint32_t sidx = sbase + OFF_IDX;
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int B = p.B;
 constexpr int L = LL;
 // key ranges (step inputs: before the wait)
 if (warp == 0) {
  int carry = 0;
  for (int b0 = 0; b0 < B; b0 += 32) {
   const int b = b0 + lane;
   int len = 0;
   if (b < B) {
    const int nk = ld_pre(p.cache_seqlens + b);
    const int l0 = p.window ? max(0, nk - L - p.window + 1) : 0;
    lo[b] = l0;
    len = nk - l0;
   }
   int x = len;
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += y;
   }
   if (b < B) pre[b + 1] = carry + x;
   carry += __shfl_sync(0xffffffffu, x, 31);
  }
  if (lane == 0) pre[0] = 0;
 }
 if (tid == 32) {
  for (int s = 0; s < NS; ++s) {
   av::mbar_init(landed_b(s), 128 / LGN);
   av::mbar_init(empty_b(s), 2);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads();
 const av::Shared sh{pre, lo};
 const int total = pre[B];
 const int G = gridDim.x, c = blockIdx.x;
 const int Q = (total + G - 1) / G;
 av::SegIt seg0;
 seg0.pos = min(total, c * Q);
 seg0.end = min(total, seg0.pos + Q);
 {
  int lo_i = 0, hi_i = B - 1; // last b with pre[b] <= pos
  while (lo_i < hi_i) {
   const int mid = (lo_i + hi_i + 1) >> 1;
   if (pre[mid] <= seg0.pos) lo_i = mid; else hi_i = mid - 1;
  }
  seg0.b = lo_i;
 }
 if (warp < 4) {
  // ---- loaders
  av::TileIt cur;
  cur.seg = seg0;
  av::tile_first(cur, sh);
  static_assert(PD % LGN == 0 && NS % LGN == 0 && RS % LGN == 0, "ADEC_RINGS: PD, NS, RS multiples of the ring count");
  const int lg = warp / (4 / LGN), ltid = tid % (128 / LGN);
  for (int i = 0; i < lg; ++i) av::tile_adv(cur, sh);
  const int ch = ltid & 7, kr = ltid >> 3; // kr 0..16 / LGN - 1
  av::TileIt far = cur;
  auto prefetch = [&](int u) { // tile u's page-table entries -> slot u % RS
#pragma unroll
   for (int e = ltid; e < TN; e += 128 / LGN) {
    if (!far.valid) break;
    const int key = far.kb + e;
    if (key < far.k1) {
     const int* src = p.page_table + (size_t)far.b * p.maxp;
     if (p.page == 1) src += key; else src += key / p.page;
     asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(sidx + ((u % RS) * TN + e) * 4), "l"(src)
           : "memory");
    }
   }
#pragma unroll
   for (int i = 0; i < LGN; ++i) av::tile_adv(far, sh);
  };
  for (int u = lg; u < PD; u += LGN) prefetch(u);
  asm volatile("cp.async.wait_all;" ::: "memory");
  av::named_bar(2, 128);
  bool waited = false;
  for (int t = lg; cur.valid; t += LGN) {
   const int s = t % NS, ps = t % RS;
   if (t >= NS) av::mbar_wait(empty_b(s), ((t / NS) - 1) & 1);
   if (t >= PD) av::mbar_wait(landed_b((t - PD) % NS), ((t - PD) / NS) & 1);
   // new tokens' rows (keys >= cache_seqlens - L) are written by the previous kernel
   if (!waited && min(cur.kb + TN, cur.k1) > pre[cur.b + 1] - pre[cur.b] + lo[cur.b] - L) {
    pdl_wait();
    waited = true;
   }
   const uint32_t dk = sbase + s * STAGE, dv = dk + TN * 128;
#pragma unroll
   for (int hb = 0; hb < LGN; ++hb) {
    int rowv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) rowv[j] = av::lds32(sidx + (ps * TN + kr + (16 / LGN) * (4 * hb + j)) * 4);
    if (hb == LGN - 1) prefetch(t + PD);
    if (p.page != 1) {
#pragma unroll
     for (int j = 0; j < 4; ++j) rowv[j] = rowv[j] * p.page + (cur.kb + kr + (16 / LGN) * (4 * hb + j)) % p.page;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const int r = kr + (16 / LGN) * (4 * hb + j);
     const bool ok = cur.kb + r < cur.k1;
     const size_t off = (size_t)(ok ? rowv[j] : 0) * 128 + ch * 16;
     attn::cp_async16(dk + attn::swz(r, ch), p.kc + off, ok);
     attn::cp_async16(dv + attn::swz(r, ch), p.vc + off, ok);
    }
   }
   av::mbar_arrive_cp(landed_b(s));
#pragma unroll
   for (int i = 0; i < LGN; ++i) av::tile_adv(cur, sh);
  }
  if (!waited) pdl_wait();
  return;
 }
 // ---- consumers
 pdl_wait();
 // INVARIANT: trigger after own griddepcontrol.wait (see attn_fwd): the merges read the GATE before their wait.
 pdl_trigger();
 const int cw = warp - 4, h = cw & 1, j4 = cw >> 1;
 const int g = lane >> 2, tq = lane & 3;
 constexpr int rows = L * 8;
 const float ksc = ld_pref(p.k_scale) * p.scale_log2;
 if (c == 0) {
  for (int b = tid - 128; b < B; b += NCW * 32) {
   const int f = pre[b] / Q, l = (pre[b + 1] - 1) / Q;
   p.slot_info[2 * b] = f + b;
   p.slot_info[2 * b + 1] = l - f + 1;
  }
 }
 float* dump = reinterpret_cast<float*>(smem + OFF_DUMP);
 int t = 0;
 av::SegIt seg = seg0;
 int b, k0, k1;
 while (av::seg_next(seg, sh, b, k0, k1)) {
  const int nk = pre[b + 1] - pre[b] + lo[b];
  const int sq = nk - L; // first query's position
  const int lo_b = lo[b];
  const int nt = (k1 - k0 + TN - 1) / TN;
  const int t0 = t;
  t += nt;
  // Q fragments of rows g (query 0) and g + 8 (query 1 when L = 2)
  uint32_t qa[2][4];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
   const bool ok = hh < L;
   const uint8_t* qp = p.q + ((size_t)(b * L + (ok ? hh : 0)) * 16 + h * 8 + g) * 64;
#pragma unroll
   for (int s = 0; s < 2; ++s) {
    qa[s][hh] = ok ? *reinterpret_cast<const uint32_t*>(qp + s * 32 + 4 * tq) : 0u;
    qa[s][2 + hh] = ok ? *reinterpret_cast<const uint32_t*>(qp + s * 32 + 16 + 4 * tq) : 0u;
   }
  }
  int qpos[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) qpos[hh] = hh < L ? sq + hh : -1;
  float o[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n)
#pragma unroll
   for (int e = 0; e < 4; ++e) o[n][e] = 0.f;
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  // this warp's tiles: (t0 + i) % 4 == j4
  const int i0 = (j4 - (t0 & 3) + 4) & 3;
  for (int i = i0; i < nt; i += 4) {
   const int tt = t0 + i, st = tt % NS;
   av::mbar_wait(landed_b(st), (tt / NS) & 1);
   const uint32_t kb = sbase + st * STAGE, vb = kb + TN * 128;
   const int kbase = k0 + i * TN;
   float s[8][4];
#pragma unroll
   for (int n = 0; n < 8; ++n) {
    uint32_t kf[4];
    attn::ldsm_x4(kf[0], kf[1], kf[2], kf[3], kb + attn::swz(n * 8 + (lane & 7), h * 4 + (lane >> 3)));
#pragma unroll
    for (int e = 0; e < 4; ++e) s[n][e] = 0.f;
    attn::mma_fp8(s[n], qa[0], kf[0], kf[1]);
    attn::mma_fp8(s[n], qa[1], kf[2], kf[3]);
   }
   const bool need_mask = (kbase + TN > k1) || (kbase + TN > sq + 1) || (p.window && kbase < lo_b + L - 1);
#pragma unroll
   for (int hh = 0; hh < L; ++hh) {
    const int qp = qpos[hh];
    const int qlo = p.window ? qp - p.window + 1 : 0;
    float mx = -INFINITY;
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
     for (int e = 0; e < 2; ++e) {
      float v = s[n][2 * hh + e] * ksc;
      if (need_mask) {
       const int key = kbase + n * 8 + 2 * tq + e;
       if (key > qp || key < qlo || key >= k1) v = -INFINITY;
      }
      s[n][2 * hh + e] = v;
      mx = fmaxf(mx, v);
     }
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    const float mnew = fmaxf(mrow[hh], mx);
    const float msub = mnew == -INFINITY ? 0.f : mnew;
    const float alpha = exp2f(mrow[hh] - msub);
    mrow[hh] = mnew;
    float sum = 0.f;
#pragma unroll
    for (int n = 0; n < 8; ++n)
#pragma unroll
     for (int e = 0; e < 2; ++e) {
      const float x = exp2f(s[n][2 * hh + e] - msub);
      s[n][2 * hh + e] = x;
      sum += x;
     }
    lrow[hh] = lrow[hh] * alpha + sum;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
     o[n][2 * hh] *= alpha;
     o[n][2 * hh + 1] *= alpha;
    }
   }
   if (L == 1) {
#pragma unroll
    for (int n = 0; n < 8; ++n) s[n][2] = s[n][3] = 0.f;
   }
   // P V over 4 k-steps of 16 keys
   uint32_t dep = 0; // stage released only after every V load completed
#pragma unroll
   for (int kk = 0; kk < 4; ++kk) {
    const uint32_t a0 = attn::pack_f16(s[2 * kk][0], s[2 * kk][1]);
    const uint32_t a1 = attn::pack_f16(s[2 * kk][2], s[2 * kk][3]);
    const uint32_t a2 = attn::pack_f16(s[2 * kk + 1][0], s[2 * kk + 1][1]);
    const uint32_t a3 = attn::pack_f16(s[2 * kk + 1][2], s[2 * kk + 1][3]);
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
     uint32_t vf[4];
     const int mi = lane >> 3;
     const int vrow = kk * 16 + (mi & 1) * 8 + (lane & 7);
     attn::ldsm_x4_t(vf[0], vf[1], vf[2], vf[3], vb + attn::swz(vrow, h * 4 + 2 * cc + (mi >> 1)));
     dep ^= vf[0];
#pragma unroll
     for (int h2 = 0; h2 < 2; ++h2) {
      const uint32_t lo4 = vf[2 * h2], hi4 = vf[2 * h2 + 1];
      const uint32_t be0 = attn::e4m3x2_to_f16x2(attn::prmt(lo4, 0, 0x3320));
      const uint32_t be1 = attn::e4m3x2_to_f16x2(attn::prmt(hi4, 0, 0x3320));
      const uint32_t bo0 = attn::e4m3x2_to_f16x2(attn::prmt(lo4, 0, 0x3331));
      const uint32_t bo1 = attn::e4m3x2_to_f16x2(attn::prmt(hi4, 0, 0x3331));
      attn::mma_f16(o[cc * 4 + h2 * 2 + 0], a0, a1, a2, a3, be0, be1);
      attn::mma_f16(o[cc * 4 + h2 * 2 + 1], a0, a1, a2, a3, bo0, bo1);
     }
    }
   }
   __syncwarp();
   if (lane == 0) av::mbar_arrive_after(empty_b(st), attn::smem_u32(&arrive_scratch[warp & 7]), dep);
  }
  // row sums over the quad
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
   float l = lrow[hh];
   l += __shfl_xor_sync(0xffffffffu, l, 1);
   l += __shfl_xor_sync(0xffffffffu, l, 2);
   lrow[hh] = l;
  }
  // merge head h's four warps through smem; warp j4 = 0 writes the partial
  if (j4 != 0) {
   float* d = dump + (size_t)cw * DUMPW * 32 + lane;
#pragma unroll
   for (int n = 0; n < 8; ++n)
#pragma unroll
    for (int e = 0; e < 4; ++e) d[(n * 4 + e) * 32] = o[n][e];
   d[32 * 32] = mrow[0];
   d[33 * 32] = mrow[1];
   d[34 * 32] = lrow[0];
   d[35 * 32] = lrow[1];
  }
  av::named_bar(1, NCW * 32);
  if (j4 == 0) {
#pragma unroll
   for (int hh = 0; hh < L; ++hh) {
    float M = mrow[hh];
#pragma unroll
    for (int w = 1; w < 4; ++w) M = fmaxf(M, dump[((2 * w + h) * DUMPW + 32 + hh) * 32 + lane]);
    const float ms = M == -INFINITY ? 0.f : M;
    const float a = exp2f(mrow[hh] - ms);
    float l = lrow[hh] * a;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
     o[n][2 * hh] *= a;
     o[n][2 * hh + 1] *= a;
    }
#pragma unroll
    for (int w = 1; w < 4; ++w) {
     const float* d = dump + (size_t)(2 * w + h) * DUMPW * 32 + lane;
     const float aw = exp2f(d[(32 + hh) * 32] - ms);
     l += d[(34 + hh) * 32] * aw;
#pragma unroll
     for (int n = 0; n < 8; ++n) {
      o[n][2 * hh] += aw * d[(n * 4 + 2 * hh) * 32];
      o[n][2 * hh + 1] += aw * d[(n * 4 + 2 * hh + 1) * 32];
     }
    }
    mrow[hh] = M;
    lrow[hh] = l;
   }
   const size_t slot = (size_t)c + b;
#pragma unroll
   for (int hh = 0; hh < L; ++hh) {
    const int orow = hh * 16 + h * 8 + g;
    float* op = p.part_o + (slot * (L * 16) + orow) * 64;
#pragma unroll
    for (int cc = 0; cc < 2; ++cc)
#pragma unroll
     for (int h2 = 0; h2 < 2; ++h2) {
      const int d0 = 32 * cc + 16 * h2 + 4 * tq;
      float4 v;
      v.x = o[cc * 4 + h2 * 2 + 0][2 * hh];
      v.y = o[cc * 4 + h2 * 2 + 1][2 * hh];
      v.z = o[cc * 4 + h2 * 2 + 0][2 * hh + 1];
      v.w = o[cc * 4 + h2 * 2 + 1][2 * hh + 1];
      *reinterpret_cast<float4*>(op + d0) = v;
     }
    if (tq == 0) {
     p.part_ml[(slot * (L * 16) + orow) * 2] = lrow[hh] > 0.f ? mrow[hh] : -INFINITY;
     p.part_ml[(slot * (L * 16) + orow) * 2 + 1] = lrow[hh];
    }
   }
  }
  av::named_bar(1, NCW * 32); // dump read before the next segment overwrites it
 }
}
} // namespace adec
namespace adec {
// Merge of a sequence's partial slots + gated per-head RMSNorm. WIDE: one CTA (8 warps) per (token, head), per round
// of 256 slots warp w takes slots 32 w .. +31 ((m, l) and rows in one round trip), weights after the block max.
// !WIDE: 4 warps, rounds of 16 slots (warp w: slots w + 4 j), for short lists. The gate (qkv GEMM output, complete
// once the attention kernel runs) is loaded before the wait.
template <typename TG, bool WIDE>
__global__ void __launch_bounds__(WIDE ? 256 : 128) combine2(const float* part_o, const float* part_ml,
                        const int* __restrict__ cache_seqlens, int B, int window, int G,
                        int vfy, int unit, int xc, const float* __restrict__ v_scale,
                        int L, const TG* __restrict__ gate, int gate_ld, float eps,
                        __nv_bfloat16* __restrict__ out) {
 constexpr int NW = WIDE ? 8 : 4;
 __shared__ float sm[NW], sl[NW], so[NW][64];
 __shared__ int sred[2][NW];
 const int tok = blockIdx.x >> 4, head = blockIdx.x & 15;
 const int grp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const int b = tok / L, qi = tok - b * L;
 const int orow = qi * 16 + head;
 const size_t stride = (size_t)L * 16;
 float g0 = 0.f, g1 = 0.f;
 if (grp == 0) {
  const TG* gp = gate + (size_t)tok * gate_ld + head * 64 + 2 * lane;
  if constexpr (sizeof(TG) == 4) {
   g0 = ld_pref(reinterpret_cast<const float*>(gp));
   g1 = ld_pref(reinterpret_cast<const float*>(gp) + 1);
  } else {
   g0 = fused::to_f(gp[0]);
   g1 = fused::to_f(gp[1]);
  }
 }
 // Slot range recomputed from the lengths (step inputs) exactly as the attention kernel splits the keys, and
 // v_scale: both before the wait, so after it only the partials are loaded.
 int tot = 0, before = 0;
 for (int i = threadIdx.x; i < B; i += NW * 32) {
  const int nk = ld_pre(cache_seqlens + i);
  const int len = (nk - (window ? max(0, nk - L - window + 1) : 0) + unit - 1) / unit + xc;
  tot += len;
  before += i < b ? len : 0;
 }
#pragma unroll
 for (int o = 16; o; o >>= 1) {
  tot += __shfl_xor_sync(0xffffffffu, tot, o);
  before += __shfl_xor_sync(0xffffffffu, before, o);
 }
 if (lane == 0) {
  sred[0][grp] = tot;
  sred[1][grp] = before;
 }
 const int nkb = ld_pre(cache_seqlens + b);
 const int lenb = (nkb - (window ? max(0, nkb - L - window + 1) : 0) + unit - 1) / unit + xc;
 const float vsc = ld_pref(v_scale);
 __syncthreads();
 tot = 0;
 before = 0;
#pragma unroll
 for (int i = 0; i < NW; ++i) {
  tot += sred[0][i];
  before += sred[1][i];
 }
 const int Q = (tot + G - 1) / G;
 const int f = (before + xc) / Q, lq = (before + lenb - 1) / Q;
 // attn_dec: slot c + b per CTA c meeting the sequence; attn_vfy: two (tile parities), 2 (c + b) + parity
 const int first = vfy ? 2 * (f + b) : f + b, ns = vfy ? 2 * (lq - f + 1) : lq - f + 1;
 pdl_trigger(); // early trigger (as attn_combine)
 pdl_wait();
 const size_t base0 = (size_t)first * stride + orow;
 float Mrun = -INFINITY, l = 0.f, o0 = 0.f, o1 = 0.f;
 if (!WIDE) {
  for (int r0 = 0; r0 < ns; r0 += 4 * NW) {
   float2 mlv[4], ov[4];
#pragma unroll
   for (int j = 0; j < 4; ++j) {
    const int s = r0 + grp + NW * j;
    const size_t base = base0 + (size_t)s * stride;
    mlv[j] = s < ns ? *reinterpret_cast<const float2*>(part_ml + base * 2) : make_float2(-INFINITY, 0.f);
    ov[j] = s < ns ? *reinterpret_cast<const float2*>(part_o + base * 64 + 2 * lane) : make_float2(0.f, 0.f);
   }
   if (lane == 0) sm[grp] = fmaxf(fmaxf(mlv[0].x, mlv[1].x), fmaxf(mlv[2].x, mlv[3].x));
   __syncthreads();
   float M = Mrun;
#pragma unroll
   for (int i = 0; i < NW; ++i) M = fmaxf(M, sm[i]);
   __syncthreads();
   const float ms = M == -INFINITY ? 0.f : M;
   const float rs = Mrun == -INFINITY ? 0.f : exp2f(Mrun - ms);
   Mrun = M;
   l *= rs;
   o0 *= rs;
   o1 *= rs;
#pragma unroll
   for (int j = 0; j < 4; ++j) {
    const float a = mlv[j].x == -INFINITY ? 0.f : exp2f(mlv[j].x - ms);
    if (lane == 0) l += a * mlv[j].y; // lanes of a group hold the same (m, l)
    o0 += a * ov[j].x;
    o1 += a * ov[j].y;
   }
  }
 } else
 for (int r0 = 0; r0 < ns; r0 += NW * 32) {
  const int sw = r0 + grp * 32;
  const int s = sw + lane;
  const float2 mlv = s < ns ? *reinterpret_cast<const float2*>(part_ml + (base0 + (size_t)s * stride) * 2)
               : make_float2(-INFINITY, 0.f);
  const int nv = min(32, ns - sw);
  float2 v[32];
#pragma unroll
  for (int i = 0; i < 32; ++i)
   v[i] = i < nv ? *reinterpret_cast<const float2*>(part_o + (base0 + (size_t)(sw + i) * stride) * 64 + 2 * lane)
          : make_float2(0.f, 0.f);
  float M = mlv.x;
#pragma unroll
  for (int o = 16; o; o >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, o));
  if (lane == 0) sm[grp] = M;
  __syncthreads();
  M = Mrun;
#pragma unroll
  for (int i = 0; i < NW; ++i) M = fmaxf(M, sm[i]);
  __syncthreads(); // sm is rewritten next round
  const float ms = M == -INFINITY ? 0.f : M;
  const float rs = Mrun == -INFINITY ? 0.f : exp2f(Mrun - ms); // rescale of earlier rounds
  Mrun = M;
  l *= rs;
  o0 *= rs;
  o1 *= rs;
  const float a = mlv.x == -INFINITY ? 0.f : exp2f(mlv.x - ms);
  l += a * mlv.y;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
   const float ai = __shfl_sync(0xffffffffu, a, i);
   o0 += ai * v[i].x;
   o1 += ai * v[i].y;
  }
 }
#pragma unroll
 for (int o = 16; o; o >>= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
 if (lane == 0) sl[grp] = l;
 so[grp][2 * lane] = o0;
 so[grp][2 * lane + 1] = o1;
 __syncthreads();
 if (grp == 0) {
  float lt = 0.f, a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int i = 0; i < NW; ++i) {
   lt += sl[i];
   a0 += so[i][2 * lane];
   a1 += so[i][2 * lane + 1];
  }
  const float inv = lt > 0.f ? vsc / lt : 0.f;
  a0 = __bfloat162float(__float2bfloat16(a0 * inv));
  a1 = __bfloat162float(__float2bfloat16(a1 * inv));
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  const float r = rsqrtf(ss * (1.f / 64.f) + eps);
  a0 = a0 * r / (1.f + __expf(-g0));
  a1 = a1 * r / (1.f + __expf(-g1));
  *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * 16 + head) * 64 + 2 * lane) = __floats2bfloat162_rn(a0, a1);
 }
}
} // namespace adec
// wgmma.m64nNk16.f32.bf16.bf16, A from registers (mma.m16n8k16 A-fragment layout per warp), B by a 64-bit descriptor
namespace dwr {
__device__ __forceinline__ void mma8(float* d, const uint32_t* a, uint64_t db) {
 asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
   "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void mma16(float* d, const uint32_t* a, uint64_t db) {
 asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
   "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, %12, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void mma32(float* d, const uint32_t* a, uint64_t db) {
 asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
   "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void mma64(float* d, const uint32_t* a, uint64_t db) {
 asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
   "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void mma128(float* d, const uint32_t* a, uint64_t db) {
 asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
   "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void mma96(float* d, const uint32_t* a, uint64_t db) {
 asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
   "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, %52, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
__device__ __forceinline__ void mma48(float* d, const uint32_t* a, uint64_t db) {
 asm volatile("{\n.reg .pred p;\nsetp.eq.u32 p, 1, 1;\n"
   "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, %28, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
template <int N> __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint64_t db) {
 if constexpr (N == 8) mma8(d, a, db); else if constexpr (N == 16) mma16(d, a, db); else if constexpr (N == 32) mma32(d, a, db); else if constexpr (N == 48) mma48(d, a, db); else if constexpr (N == 64) mma64(d, a, db); else if constexpr (N == 96) mma96(d, a, db); else mma128(d, a, db);
}
} // namespace dwr
// Pre-wait weight stages (before griddepcontrol.wait): the first DPF_FREE at once, the rest up to DPF_N PACED: stage i
// of CTA b at ((i - DPF_FREE) * grid + b) * stage bytes / DPF_RATE ns (GB/s) after CTA start, never once the wait
// returned (unpaced, 8-17 MB of second stages delay the predecessor's loads). The step's FIRST GEMM (qkv, zbuf;
// dgemm_tma <= 16 tokens) paces both stages: stage i of CTA b at (i G + b) stages' bytes / QKV_RATE ns.
#define QKV_RATE 6000
#define DPF_N 2
#define DPF_RATE 1500
#define DPF_FREE 1
namespace dense {
// %globaltimer only PACES pre-wait prefetch issue: it changes when bytes are requested, never what is computed; no
// harness timing is read or altered.
__device__ __forceinline__ unsigned long long gtime_ns() {
 unsigned long long t;
 asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
 return t;
}
} // namespace dense
// Skinny BF16 GEMM (T <= 64): Y[T][N] += X[T][K] . W[N][K]^T into a zeroed FP32 Y. W repacked in prepare() into
// mma.m16n8k16 A-fragment order [N/32 units][K/64][2 tiles][4 j][32 lanes][16 B]. Stream-K: the U x K/256 slabs (4 k64
// chunks of one 32-row unit) split evenly over the CTAs; a producer warp bulk-copies slabs (16 KB W + T activation
// rows), 4 consumer warps take one chunk each; partials reduced through smem, red.global.add.v4.f32 on unit change.
namespace dense {
constexpr int XROW = 528; // smem bytes per token row of a stage (4 chunks x 128 B + 16 pad: conflict-free)
__device__ __forceinline__ void red_add4(float* p, float a, float b, float c, float d) {
 asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
} // namespace dense
// Same GEMM, activations by TMA (rows >= T zero-filled). X3D: the stage's activation chunks in one box
// ([chunk][row][64 cols], see the launchers' 3D maps)
namespace dense {
__device__ __forceinline__ void tma_3d(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* bar) {
 asm volatile(
   "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];" ::"r"(
     moe2::smem_u32(dst)),
   "l"(map), "r"(c0), "r"(c1), "r"(c2), "r"(moe2::smem_u32(bar))
   : "memory");
}
// Z: lossless 12-bit weights (prepare's _compress_dense): per slab (ZSLAB B) 8 KB sign|mantissa bytes, 4 KB 4-bit
// exponent codes (exponent = base + code; code 0 = escape, decoded as 2^(base - 127)) and a 256 B header: escape count
// per k64 chunk, their prefix ends, up to 27 escapes by chunk (row << 8 | k, the exact BF16 bits; the owning lanes add
// (value - decoded) * x from the stage's activation tile), and the unit's exponent base (int 62).
constexpr int ZSLAB = 12288 + 256; // bytes of a compressed slab
// FX (unpooler, one token, NT 1, raw weights): activation row r (of 8 route slots) = bf16(fy[fpos[r]] * fpw) (0 if not
// local), built in smem by the consumers (moe_finalize folded away); Y row per slot (u). Unit-0 CTAs add each slot's
// row sum of squares over their k range into fss (zero at rest): every (slot, k) once; normalized by the FFN boundary.
template <int NT, int S, bool Z, bool MX, bool FX = false, bool ZC = true>
__global__ void __launch_bounds__(160) dgemm_tma(const uint8_t* __restrict__ wq, const __grid_constant__ CUtensorMap xmap,
                        int T, int K, int N, int ldy, float* __restrict__ y,
                        float4* __restrict__ zbuf, int zcount4, int* __restrict__ zcnt,
                        const uint8_t* __restrict__ wr, int nz, int rfirst, int rc,
                        int* __restrict__ rcnt, const float* fy, const int* fpos,
                        const __nv_bfloat16* __restrict__ fpw, float* fss, int th) {
 using namespace moe2;
 // MX: units < nz 12-bit from wq, >= nz (escape-heavy) raw from wr
 // th > 0 (H3): x rows th..2th-1 are the low parts of rows 0..th-1: router units add them into rows 0..th-1, other
 // units drop them
 constexpr int WB = Z && !MX ? 13 * 1024 : 4 * 4096; // Z: ZSLAB used, padded
 constexpr int WCOPY = Z ? ZSLAB : 4 * 4096;
 constexpr int XBOX = NT * 8 * 128;
 constexpr int STAGE = WB + 4 * XBOX;
 constexpr int NACC = 2 * NT * 4;
 extern __shared__ __align__(1024) uint8_t smem[];
 uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * STAGE);
 uint64_t* empty = full + S;
 float* red = reinterpret_cast<float*>(empty + S);
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 __shared__ int pwd_s; // set once the consumers' wait returned (ends paced pre-wait loads)
 volatile int* pwd = &pwd_s;
 if (threadIdx.x == 0) {
  pwd_s = 0;
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], 4);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  if constexpr (!FX) asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
 }
 __syncthreads();
 const int nsl = K >> 8;
 const int total = (N >> 5) * nsl;
 const int lgn = __ffs(nsl) - 1;
 const bool np2 = (nsl & (nsl - 1)) != 0; // K / 256 not a power of 2
 const uint32_t mg = np2 ? 0xFFFFFFFFu / (uint32_t)nsl + 1u : 0u; // UMG: ceil(2^32 / nsl), exact while x * nsl < 2^32
 auto udiv = [&](int x) { return np2 ? (int)__umulhi((uint32_t)x, mg) : x >> lgn; };
 auto umod = [&](int x) { return np2 ? x - udiv(x) * nsl : x & (nsl - 1); };
 const int per = (total + gridDim.x - 1) / gridDim.x;
 const int s0 = blockIdx.x * per, s1 = min(total, s0 + per);
 // Router-early mode (rc > 0): the router rows' slabs (from rfirst) go as groups of rc consecutive slabs to the first ng
 // CTAs, FIRST in their sequence; the rest re-split (<= per slabs per CTA). After a group's epilogue the CTA adds its
 // 32-row slabs to rcnt, which route_align waits on (routing overlaps the pooler's tail).
 int rn = 0, rb = 0, pb = s0, pn = s1 - s0;
 if (rc > 0) {
  const int ng = (total - rfirst) / rc, b = blockIdx.x;
  rn = b < ng ? rc : 0;
  rb = rfirst + b * rc;
  pb = min(rfirst, b * per - rc * min(b, ng));
  pn = min(rfirst, (b + 1) * per - rc * min(b + 1, ng)) - pb;
 }
 const int nv = rn + pn;
 auto phys = [&](int i) { return i < rn ? rb + i : pb + (i - rn); };
 if (warp == 4) {
  if (lane == 0) {
   const uint64_t pol = policy_evict_first();
   // one stage before the wait: more pre-wait copies delay the predecessor's own traffic more than they save
   int NPF = 0;
   const unsigned long long t0 = gtime_ns();
   for (int i = 0; i < min(DPF_N, S) && i < nv; ++i) {
    if (zbuf != nullptr) { // first GEMM: whole pre-loop fill paced at QKV_RATE
     const unsigned long long tg = t0 + (unsigned long long)(i * gridDim.x + blockIdx.x) * WCOPY / QKV_RATE;
     while (gtime_ns() < tg) __nanosleep(64);
    } else if (DPF_RATE > 0 && i >= DPF_FREE) { // paced (see above)
     const unsigned long long tg = t0 + (unsigned long long)((i - DPF_FREE) * gridDim.x + blockIdx.x) * WCOPY / DPF_RATE;
     while (!*pwd && gtime_ns() < tg) __nanosleep(100);
     if (*pwd) break; // predecessor done: stop pacing
    }
    const int sl = phys(i);
    const bool raw = MX && udiv(sl) >= nz;
    mbar_expect_tx(&full[i], (raw ? 16384 : WCOPY) + (FX ? 0 : 4 * XBOX));
    bulk_g2s_ef(smem + i * STAGE, raw ? wr + (size_t)sl * 16384 : wq + (size_t)sl * WCOPY, raw ? 16384 : WCOPY, &full[i], pol);
    if constexpr (Z && !MX && !FX && !ZC) { // QXF (lean instance, nz = 1 from the host): x = the step input, with its stage
     if (nz != 0) tma_3d(smem + i * STAGE + WB, &xmap, 0, 0, umod(sl) * 4, &full[i]);
    }
    ++NPF;
   }
   pdl_wait();
   int it = 0;
   for (int vi = 0; vi < nv; ++vi, ++it) {
  const int sl = phys(vi);
    const int kk = umod(sl);
    const int s = it % S;
    uint8_t* st = smem + s * STAGE;
    if (it >= NPF) {
     if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
     const bool raw = MX && udiv(sl) >= nz;
     mbar_expect_tx(&full[s], (raw ? 16384 : WCOPY) + (FX ? 0 : 4 * XBOX));
     bulk_g2s_ef(st, raw ? wr + (size_t)sl * 16384 : wq + (size_t)sl * WCOPY, raw ? 16384 : WCOPY, &full[s], pol);
    }
    if constexpr (!FX) {
     if (!(Z && !MX && !ZC) || nz == 0 || it >= NPF) tma_3d(st + WB, &xmap, 0, 0, kk * 4, &full[s]); // (QXF: pre-loop boxes issued)
    }
   }
  }
  return;
 }
 // FX: list of local route rows (token * 8 + slot, pos >= 0) from route_align (kernels earlier: read before the wait)
 __shared__ int fx_row_s[FX ? 64 : 1], fx_pos_s[FX ? 64 : 1], fx_n_s;
 if constexpr (FX) {
  if (warp == 0) {
   const int p0 = lane < T ? ld_pre(fpos + lane) : -1, p1 = lane + 32 < T ? ld_pre(fpos + lane + 32) : -1;
   const unsigned m0 = __ballot_sync(0xffffffffu, p0 >= 0), m1 = __ballot_sync(0xffffffffu, p1 >= 0);
   const unsigned lt = (1u << lane) - 1;
   if (p0 >= 0) {
    fx_row_s[__popc(m0 & lt)] = lane;
    fx_pos_s[__popc(m0 & lt)] = p0;
   }
   if (p1 >= 0) {
    fx_row_s[__popc(m0) + __popc(m1 & lt)] = lane + 32;
    fx_pos_s[__popc(m0) + __popc(m1 & lt)] = p1;
   }
   if (lane == 0) fx_n_s = __popc(m0) + __popc(m1);
  }
  bar_sync(1, 128);
 }
 pdl_wait();
 pdl_trigger();
 if (threadIdx.x == 0) *pwd = 1;
 // zbuf (step's first GEMM): this launch zeroes the FP32 output, a slice per CTA; the (co-resident) CTAs meet at a
 // counter before their first add (reset to 0 by the next kernel).
 bool zsynced = ZC ? (zbuf == nullptr || zcnt == nullptr) : true; // FZ: no counter = already zero (persistent); LQ: !ZC = compiled out
 if (!zsynced) {
  const int per4 = (zcount4 + gridDim.x - 1) / gridDim.x;
  const int z0 = blockIdx.x * per4, z1 = min(zcount4, z0 + per4);
  for (int i = z0 + threadIdx.x; i < z1; i += 128) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  bar_sync(1, 128);
  if (threadIdx.x == 0) {
   __threadfence();
   atomicAdd(zcnt, 1);
  }
 }
 const int kq = warp;
 const int g = lane >> 2, t = lane & 3;
 float acc[2][NT][4];
#pragma unroll
 for (int m = 0; m < 2; ++m)
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
   for (int q = 0; q < 4; ++q) acc[m][n][q] = 0.f;
 int it = 0;
 for (int vi = 0; vi < nv; ++vi, ++it) {
  const int sl = phys(vi);
  const int ru = udiv(sl);
  const int s = it % S;
  if constexpr (FX) { // FXR: this stage's route rows, built before its weights land (rows from FP32 y, after the wait)
   // x box of this warp's k64 chunk: 4 lanes per local route row, 8 rows per pass (both passes' loads in flight);
   // non-local rows stay unwritten (never read)
   const uint32_t xbf = smem_u32(smem + s * STAGE + WB + kq * XBOX);
   const int k0 = umod(sl) * 256 + kq * 64 + t * 16;
   const int nv8 = fx_n_s;
   const uint4 w0 = *reinterpret_cast<const uint4*>(fpw + k0), w1 = *reinterpret_cast<const uint4*>(fpw + k0 + 8);
   const uint32_t wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
   for (int p0 = 0; p0 < NT; p0 += 2) { // NT passes of 8 rows, two passes' loads in flight
   float4 z[2][4];
#pragma unroll
   for (int ps = 0; ps < 2; ++ps) {
    const int ci = g + 8 * (p0 + ps);
    if (ci < nv8) {
     const float4* p = reinterpret_cast<const float4*>(fy + (size_t)fx_pos_s[ci] * K + k0);
#pragma unroll
     for (int q = 0; q < 4; ++q) z[ps][q] = __ldcg(p + q);
    }
   }
#pragma unroll
   for (int ps = 0; ps < 2; ++ps) {
    const int ci = g + 8 * (p0 + ps);
    if (ci < nv8) {
     const int row = fx_row_s[ci];
     const float zz[16] = {z[ps][0].x, z[ps][0].y, z[ps][0].z, z[ps][0].w, z[ps][1].x, z[ps][1].y, z[ps][1].z, z[ps][1].w,
                z[ps][2].x, z[ps][2].y, z[ps][2].z, z[ps][2].w, z[ps][3].x, z[ps][3].y, z[ps][3].z, z[ps][3].w};
     float ss = 0.f;
     uint32_t pk[8];
#pragma unroll
     for (int q = 0; q < 8; ++q) {
      const float a = zz[2 * q] * __uint_as_float(wv[q] << 16), b = zz[2 * q + 1] * __uint_as_float(wv[q] & 0xffff0000u);
      ss += a * a + b * b;
      __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
      pk[q] = *reinterpret_cast<uint32_t*>(&h);
     }
     const uint32_t rb = xbf + row * 128;
     asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(rb + (((2 * t) ^ (row & 7)) << 4)), "r"(pk[0]),
           "r"(pk[1]), "r"(pk[2]), "r"(pk[3]) : "memory");
     asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(rb + (((2 * t + 1) ^ (row & 7)) << 4)), "r"(pk[4]),
           "r"(pk[5]), "r"(pk[6]), "r"(pk[7]) : "memory");
     if (udiv(sl) == 0) { // unit 0 covers every k once: row sums of squares
      const unsigned gm = 0xFu << (lane & ~3);
      ss += __shfl_xor_sync(gm, ss, 1, 4);
      ss += __shfl_xor_sync(gm, ss, 2, 4);
      if (t == 0) atomicAdd(fss + row, ss);
     }
    }
   }
   }
   __syncwarp();
  }
  mbar_wait(&full[s], (it / S) & 1);
  const uint8_t* st = smem + s * STAGE;
  uint4 wa[2][4];
  const bool zs = Z && !(MX && ru >= nz);
  if (zs) {
   // decode: bf16 = sign | (base + code) << 7 | mantissa; the s|m byte duplicated per half puts the sign at bit 15 (31)
   const int zb = reinterpret_cast<const int*>(st + 12288)[62];
   const uint32_t b2 = (uint32_t)(zb << 7) | ((uint32_t)zb << 23);
#pragma unroll
   for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint2 sm = *reinterpret_cast<const uint2*>(st + kq * 2048 + m * 1024 + j * 256 + lane * 8);
     const uint32_t ev = *reinterpret_cast<const uint32_t*>(st + 8192 + kq * 1024 + m * 512 + j * 128 + lane * 4);
     uint32_t r4[4];
#pragma unroll
     for (int r = 0; r < 4; ++r) {
      const uint32_t tt = prmt(r < 2 ? sm.x : sm.y, 0u, (r & 1) ? 0x3322u : 0x1100u);
      const uint32_t ef = ((ev >> (4 * r)) & 0x000F000Fu) * 128u + b2;
      r4[r] = (tt & 0x807F807Fu) | ef;
     }
     wa[m][j] = make_uint4(r4[0], r4[1], r4[2], r4[3]);
    }
  } else {
#pragma unroll
   for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int j = 0; j < 4; ++j)
     wa[m][j] = *reinterpret_cast<const uint4*>(st + kq * 4096 + m * 2048 + j * 512 + lane * 16);
  }
  const uint32_t xb = smem_u32(st + WB + kq * XBOX);
  uint32_t ldep = 0;
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
   for (int jp = 0; jp < 4; jp += 2) {
    uint32_t b0, b1, b2, b3;
    const int row = n * 8 + (lane & 7);
    const int c = (jp + (lane >> 4)) * 2 + ((lane >> 3) & 1);
    const uint32_t addr = xb + row * 128 + ((c ^ (row & 7)) << 4);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
    ldep ^= b0;
#pragma unroll
    for (int m = 0; m < 2; ++m) {
     mma_bf16(acc[m][n], wa[m][jp].x, wa[m][jp].y, wa[m][jp].z, wa[m][jp].w, b0, b1);
     mma_bf16(acc[m][n], wa[m][jp + 1].x, wa[m][jp + 1].y, wa[m][jp + 1].z, wa[m][jp + 1].w, b2, b3);
    }
   }
  }
  if (zs) { // lanes holding row r add (value - decoded) * x[token][k]
   const int* hdr = reinterpret_cast<const int*>(st + 12288);
   const int ce = hdr[kq], e1 = hdr[4 + kq]; // entries [e1 - ce, e1)
   // branch-free (other rows add 0): the loop unrolls, the smem loads overlap
   const float dec = __uint_as_float((uint32_t)reinterpret_cast<const int*>(st + 12288)[62] << 23);
   const uint8_t* xc = st + WB + kq * XBOX;
#pragma unroll 1
   for (int e = e1 - ce; e < e1; ++e) {
    const int pos = hdr[8 + 2 * e];
    const int r = (pos >> 8) & 31, kc = pos & 63;
    // exact BF16 value minus the decoded 2^(base - 127)
    const float dl = (r & 7) == g ? __uint_as_float((uint32_t)hdr[9 + 2 * e] << 16) - dec : 0.f;
    const int sel = r >> 3; // m * 2 + row half (indexing would demote acc to local memory)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
     for (int e2 = 0; e2 < 2; ++e2) {
      const int tok = n * 8 + 2 * t + e2;
      const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
        xc + tok * 128 + ((((kc >> 3) ^ (tok & 7))) << 4) + (kc & 7) * 2));
      const float c = dl * xv;
      acc[0][n][e2] += sel == 0 ? c : 0.f;
      acc[0][n][2 + e2] += sel == 1 ? c : 0.f;
      acc[1][n][e2] += sel == 2 ? c : 0.f;
      acc[1][n][2 + e2] += sel == 3 ? c : 0.f;
     }
   }
  }
  // Release the stage only once its smem reads COMPLETED: ptxas issues the last LDS before the arrive and its first use
  // after it (an asm register "dependency" is dead to ptxas), so the next copy could overwrite unread weights. Lane 0
  // first stores an accumulator value (depends on every load: weights, x, escapes) to scratch; the arrive follows it.
  {
   uint32_t dep = 0;
#pragma unroll
   for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int n = 0; n < NT; ++n) dep ^= __float_as_uint(acc[m][n][0]) ^ __float_as_uint(acc[m][n][1]);
   if (!zs) { // raw slab: the loaded registers (no wait for the mma)
    dep = ldep;
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
     for (int j = 0; j < 4; ++j) dep ^= wa[m][j].x;
   }
   __syncwarp();
   if (lane == 0)
    asm volatile("st.shared.b32 [%1], %2;\n\tmbarrier.arrive.shared::cta.b64 _, [%0];"
          ::"r"(smem_u32(&empty[s])), "r"(smem_u32(red + 3 * NACC * 32 + NT * 8 * 33 + kq)), "r"(dep) : "memory");
  }
  if (vi + 1 == nv || udiv(phys(vi + 1)) != ru) {
   if (kq > 0) {
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
     for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q) red[((kq - 1) * NACC + (m * NT + n) * 4 + q) * 32 + lane] = acc[m][n][q];
   }
   bar_sync(1, 128);
   float* tr = red + 3 * NACC * 32;
   if (kq == 0) {
#pragma unroll
    for (int r = 0; r < 3; ++r)
#pragma unroll
     for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int n = 0; n < NT; ++n)
#pragma unroll
       for (int q = 0; q < 4; ++q) acc[m][n][q] += red[(r * NACC + (m * NT + n) * 4 + q) * 32 + lane];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
     for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int q = 0; q < 4; ++q)
       tr[(n * 8 + 2 * t + (q & 1)) * 33 + m * 16 + g + (q >> 1) * 8] = acc[m][n][q];
   }
   if (!zsynced) {
    if (threadIdx.x == 0) {
     int v;
     do {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
     } while (v < (int)gridDim.x);
    }
    zsynced = true;
   }
   bar_sync(1, 128);
#pragma unroll
   for (int j_ = 0; j_ < (NT * 64 + 127) / 128; ++j_) { // DTE: T <= NT * 8, compile-time trip count
    const int i = threadIdx.x + j_ * 128;
    if (i >= T * 8) break;
    const int tok = i >> 3, r4 = (i & 7) * 4;
    const float* src = tr + tok * 33 + r4;
    if (th > 0 && tok >= th && ru * nsl < rfirst) continue; // H3: lo rows only for the router units
    red_add4(y + (size_t)(th > 0 && tok >= th ? tok - th : tok) * ldy + ru * 32 + r4, src[0], src[1], src[2], src[3]);
   }
   bar_sync(1, 128);
#pragma unroll
   for (int m = 0; m < 2; ++m)
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
     for (int q = 0; q < 4; ++q) acc[m][n][q] = 0.f;
   if (vi + 1 == rn) { // router-early: this CTA's router group added
    __threadfence();
    bar_sync(1, 128);
    if (threadIdx.x == 0) atomicAdd(rcnt, rn);
   }
  }
 }
}
#define DQ_RATE 6000
// dgemm_q: the step's FIRST GEMM (qkv, all units 12-bit) at 9-16 tokens (2 n8 tiles): 3 CTAs/SM, 2-slab rings, 8
// consumer warps = (k64 chunk kq, m16 tile m) of every slab: half a dgemm_tma warp's decode, shorter solo tail (16
// tokens 13.9 vs 14.8 us). Ring fill paced as dgemm_tma's first GEMM (DQ_RATE). On a unit change the 4 chunk warps of
// each m16 tile reduce through smem, every thread adds its entries. zbuf zeroed first (slice per CTA; co-resident CTAs
// meet at zcnt before their first add).
template <int NT, bool ZC = true>
__global__ void __launch_bounds__(288) dgemm_q(const uint8_t* __restrict__ wq, const __grid_constant__ CUtensorMap xmap,
                       int T, int K, int N, int ldy, float* __restrict__ y,
                       float4* __restrict__ zbuf, int zcount4, int* __restrict__ zcnt) {
 using namespace moe2;
 constexpr int S = 2;
 constexpr int WB = 13 * 1024;
 constexpr int XBOX = NT * 8 * 128;
 constexpr int STAGE = WB + 4 * XBOX;
 extern __shared__ __align__(1024) uint8_t smem[];
 uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * STAGE);
 uint64_t* empty = full + S;
 uint32_t* scratch = reinterpret_cast<uint32_t*>(empty + S); // [8] release words
 float* red = reinterpret_cast<float*>(scratch + 8);
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x == 0) {
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], 8);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
 }
 __syncthreads();
 const int nsl = K >> 8;
 const int total = (N >> 5) * nsl;
 const int lgn = __ffs(nsl) - 1;
 const bool np2 = (nsl & (nsl - 1)) != 0;
 const uint32_t mg = np2 ? 0xFFFFFFFFu / (uint32_t)nsl + 1u : 0u; // UMG: ceil(2^32 / nsl), exact while x * nsl < 2^32
 auto udiv = [&](int x) { return np2 ? (int)__umulhi((uint32_t)x, mg) : x >> lgn; };
 auto umod = [&](int x) { return np2 ? x - udiv(x) * nsl : x & (nsl - 1); };
 const int s0 = (int)((long long)blockIdx.x * total / gridDim.x), s1 = (int)((long long)(blockIdx.x + 1) * total / gridDim.x);
 const int nv = s1 - s0;
 if (warp == 8) {
  if (lane == 0) {
   const uint64_t pol = policy_evict_first();
   pdl_wait();
   const unsigned long long t0 = gtime_ns();
   for (int it = 0; it < nv; ++it) {
    const int sl = s0 + it, kk = umod(sl), s = it % S;
    uint8_t* st = smem + s * STAGE;
    if (DQ_RATE > 0 && it < S) { // first ring fill paced as dgemm_tma's
     const unsigned long long tg = t0 + (unsigned long long)(it * gridDim.x + blockIdx.x) * dense::ZSLAB / DQ_RATE;
     while (gtime_ns() < tg) __nanosleep(64);
    }
    if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
    mbar_expect_tx(&full[s], dense::ZSLAB + 4 * XBOX);
    bulk_g2s_ef(st, wq + (size_t)sl * dense::ZSLAB, dense::ZSLAB, &full[s], pol);
    dense::tma_3d(st + WB, &xmap, 0, 0, kk * 4, &full[s]);
   }
  }
  return;
 }
 pdl_wait();
 pdl_trigger();
 if (ZC && zcnt != nullptr) { // zero this CTA's zbuf slice, then count in zcnt (FZ: none; DQL twin: compiled out)
  const int per4 = (zcount4 + gridDim.x - 1) / gridDim.x;
  const int z0 = blockIdx.x * per4, z1 = min(zcount4, z0 + per4);
  for (int i = z0 + threadIdx.x; i < z1; i += 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  bar_sync(1, 256);
  if (threadIdx.x == 0) {
   __threadfence();
   atomicAdd(zcnt, 1);
  }
 }
 bool zsynced = !ZC || zcnt == nullptr;
 const int kq = warp >> 1, m = warp & 1;
 const int g = lane >> 2, t = lane & 3;
 float acc[NT][4];
#pragma unroll
 for (int n = 0; n < NT; ++n)
#pragma unroll
  for (int q = 0; q < 4; ++q) acc[n][q] = 0.f;
 for (int it = 0; it < nv; ++it) {
  const int sl = s0 + it, ru = udiv(sl), s = it % S;
  mbar_wait(&full[s], (it / S) & 1);
  const uint8_t* st = smem + s * STAGE;
  uint32_t wa[4][4];
  {
   const int zb = reinterpret_cast<const int*>(st + 12288)[62];
   const uint32_t b2 = (uint32_t)(zb << 7) | ((uint32_t)zb << 23);
#pragma unroll
   for (int j = 0; j < 4; ++j) {
    const uint2 sm = *reinterpret_cast<const uint2*>(st + kq * 2048 + m * 1024 + j * 256 + lane * 8);
    const uint32_t ev = *reinterpret_cast<const uint32_t*>(st + 8192 + kq * 1024 + m * 512 + j * 128 + lane * 4);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
     const uint32_t tt = prmt(r < 2 ? sm.x : sm.y, 0u, (r & 1) ? 0x3322u : 0x1100u);
     const uint32_t ef = ((ev >> (4 * r)) & 0x000F000Fu) * 128u + b2;
     wa[j][r] = (tt & 0x807F807Fu) | ef;
    }
   }
  }
  const uint32_t xb = smem_u32(st + WB + kq * XBOX);
#pragma unroll
  for (int n = 0; n < NT; ++n) {
#pragma unroll
   for (int jp = 0; jp < 4; jp += 2) {
    uint32_t b0, b1, b2, b3;
    const int row = n * 8 + (lane & 7);
    const int c = (jp + (lane >> 4)) * 2 + ((lane >> 3) & 1);
    const uint32_t addr = xb + row * 128 + ((c ^ (row & 7)) << 4);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
          : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3) : "r"(addr));
    mma_bf16(acc[n], wa[jp][0], wa[jp][1], wa[jp][2], wa[jp][3], b0, b1);
    mma_bf16(acc[n], wa[jp + 1][0], wa[jp + 1][1], wa[jp + 1][2], wa[jp + 1][3], b2, b3);
   }
  }
  { // escapes of this warp's 16 rows
   const int* hdr = reinterpret_cast<const int*>(st + 12288);
   const int ce = hdr[kq], e1 = hdr[4 + kq];
   const float dec = __uint_as_float((uint32_t)hdr[62] << 23);
   const uint8_t* xc = st + WB + kq * XBOX;
#pragma unroll 2
   for (int e = e1 - ce; e < e1; ++e) {
    const int pos = hdr[8 + 2 * e];
    const int r = (pos >> 8) & 31, kc = pos & 63;
    const float dl = ((r >> 4) == m && (r & 7) == g) ? __uint_as_float((uint32_t)hdr[9 + 2 * e] << 16) - dec : 0.f;
    const bool hi = (r >> 3) & 1;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
     for (int e2 = 0; e2 < 2; ++e2) {
      const int tok = n * 8 + 2 * t + e2;
      const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
        xc + tok * 128 + ((((kc >> 3) ^ (tok & 7))) << 4) + (kc & 7) * 2));
      const float cc = dl * xv;
      acc[n][e2] += hi ? 0.f : cc;
      acc[n][2 + e2] += hi ? cc : 0.f;
     }
   }
  }
  { // release after smem reads completed (as dgemm_tma)
   uint32_t dep = 0;
#pragma unroll
   for (int n = 0; n < NT; ++n) dep ^= __float_as_uint(acc[n][0]) ^ __float_as_uint(acc[n][3]);
   __syncwarp();
   if (lane == 0)
    asm volatile("st.shared.b32 [%1], %2;\n\tmbarrier.arrive.shared::cta.b64 _, [%0];"
          ::"r"(smem_u32(&empty[s])), "r"(smem_u32(scratch + warp)), "r"(dep) : "memory");
  }
  if (it + 1 == nv || udiv(sl + 1) != ru) { // unit changes: add partial rows
   if (!zsynced) {
    if (lane == 0) {
     int v;
     do {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
     } while (v < (int)gridDim.x);
    }
    __syncwarp();
    zsynced = true;
   }
   // reduce the 4 chunk warps per m16 tile through smem; acc[n][q]: row ru * 32 + m * 16 + g (+8 for q >= 2),
   // token 8 n + 2 t + (q & 1)
#pragma unroll
   for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int q = 0; q < 4; ++q) red[(((m * 4 + kq) * NT + n) * 4 + q) * 32 + lane] = acc[n][q];
   bar_sync(1, 256);
#pragma unroll
   for (int i = 0; i < NT; ++i) {
    const int e = threadIdx.x + 256 * i;
    const int l = e & 31, q = (e >> 5) & 3, n = (e >> 7) % NT, mm = (e >> 7) / NT;
    const float* src = red + ((mm * 4 * NT + n) * 4 + q) * 32 + l;
    const float v = src[0] + src[NT * 128] + src[2 * NT * 128] + src[3 * NT * 128];
    const int tok = n * 8 + 2 * (l & 3) + (q & 1);
    if (tok < T) atomicAdd(y + (size_t)tok * ldy + ru * 32 + mm * 16 + (l >> 2) + (q >> 1) * 8, v);
   }
   bar_sync(1, 256);
#pragma unroll
   for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
     acc[n][q] = 0.f;
    }
  }
 }
}
} // namespace dense
namespace dense {
// Same stream-K GEMM on wgmma, weights from registers (RS): a stage = a PAIR of 32-row units' slabs at one k range
// (64 x 256), one warpgroup's m64 (warp w: unit w >> 1, m16 tile w & 1; the fragment packing is the wgmma A layout),
// B = activation boxes (K-major, 128 B swizzle) by descriptor. Each warp owns whole output rows: transposes its 16 rows
// x T through own smem, red.global.add.v4.f32. 12-bit escapes go into separate registers while the wgmma is in flight.
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) { // K-major, 128 B swizzle, SBO 1024 B
 return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int NT, bool Z, bool MX = false>
struct WgCfg {
 static constexpr int WB1 = Z && !MX ? 13 * 1024 : 4 * 4096;
 static constexpr int WCOPY = Z ? ZSLAB : WB1;
 static constexpr int XBOX = NT * 8 * 128;
 static constexpr int STAGE = 2 * WB1 + 4 * XBOX;
 static constexpr int TR = 4 * 16 * (NT * 8 + 1) * 4;
 static constexpr int smem(int S) { return 1024 + S * STAGE + 2 * S * 8 + TR; }
};
template <int NT, int S, bool Z, bool MX>
__global__ void __launch_bounds__(160) dgemm_wg(const uint8_t* __restrict__ wq, const __grid_constant__ CUtensorMap xmap,
                        int T, int K, int N, int ldy, float* __restrict__ y,
                        float4* __restrict__ zbuf, int zcount4, int* __restrict__ zcnt,
                        const uint8_t* __restrict__ wr, int nz, int rfirst, int rc,
                        int* __restrict__ rcnt) {
 using namespace moe2;
 using C = WgCfg<NT, Z, MX>;
 constexpr int NA = NT * 4;
 extern __shared__ __align__(128) uint8_t smem_raw[];
 uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
 uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * C::STAGE);
 uint64_t* empty = full + S;
 float* trb = reinterpret_cast<float*>(empty + S);
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 __shared__ int pwd_s; // as dgemm_tma
 volatile int* pwd = &pwd_s;
 if (threadIdx.x == 0) {
  pwd_s = 0;
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], 4);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
 }
 __syncthreads();
 const int nsl = K >> 8;
 const int total = (N >> 6) * nsl;
 auto pdiv = [&](int x) { return (nsl & (nsl - 1)) ? x / nsl : x >> (__ffs(nsl) - 1); };
 auto pmod = [&](int x) { return (nsl & (nsl - 1)) ? x % nsl : x & (nsl - 1); };
 const int per = (total + gridDim.x - 1) / gridDim.x;
 const int s0 = blockIdx.x * per, s1 = min(total, s0 + per);
 // Router-early mode (rc > 0): as dgemm_tma.
 int rn = 0, rb = 0, pb = s0, pn = s1 - s0;
 if (rc > 0) {
  const int ng = (total - rfirst) / rc, b = blockIdx.x;
  rn = b < ng ? rc : 0;
  rb = rfirst + b * rc;
  pb = min(rfirst, b * per - rc * min(b, ng));
  pn = min(rfirst, (b + 1) * per - rc * min(b + 1, ng)) - pb;
 }
 const int nv = rn + pn;
 auto phys = [&](int i) { return i < rn ? rb + i : pb + (i - rn); };
 if (warp == 4) {
  if (lane == 0) {
   const uint64_t pol = policy_evict_first();
   auto load_w = [&](int p, int kk, uint8_t* st, uint64_t* bar) {
    const bool raw = MX && 2 * p >= nz;
    const int bytes = raw ? 16384 : C::WCOPY;
    const uint8_t* src = raw ? wr : wq;
    mbar_expect_tx(bar, 2 * bytes + 4 * C::XBOX);
    bulk_g2s_ef(st, src + ((size_t)(2 * p) * nsl + kk) * bytes, bytes, bar, pol);
    bulk_g2s_ef(st + C::WB1, src + ((size_t)(2 * p + 1) * nsl + kk) * bytes, bytes, bar, pol);
   };
   int NPF = 0;
   const unsigned long long t0 = gtime_ns();
   for (int i = 0; i < min(DPF_N, S) && i < nv; ++i) {
    if (DPF_RATE > 0 && i >= DPF_FREE) { // paced (no first-GEMM pacing here)
     const unsigned long long tg = t0 + (unsigned long long)((i - DPF_FREE) * gridDim.x + blockIdx.x) * 2 * C::WCOPY / DPF_RATE;
     while (!*pwd && gtime_ns() < tg) __nanosleep(100);
     if (*pwd) break;
    }
    const int p = pdiv(phys(i)), kk = pmod(phys(i));
    load_w(p, kk, smem + i * C::STAGE, &full[i]);
    ++NPF;
   }
   pdl_wait();
   int it = 0;
   for (int vi = 0; vi < nv; ++vi, ++it) {
  const int sl = phys(vi);
    const int p = pdiv(sl), kk = pmod(sl);
    const int s = it % S;
    uint8_t* st = smem + s * C::STAGE;
    if (it >= NPF) {
     if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
     load_w(p, kk, st, &full[s]);
    }
    tma_3d(st + 2 * C::WB1, &xmap, 0, 0, kk * 4, &full[s]);
   }
  }
  return;
 }
 pdl_wait();
 pdl_trigger();
 if (threadIdx.x == 0) *pwd = 1;
 bool zsynced = zbuf == nullptr || zcnt == nullptr; // FZ: no counter = already zero
 if (!zsynced) {
  const int per4 = (zcount4 + gridDim.x - 1) / gridDim.x;
  const int z0 = blockIdx.x * per4, z1 = min(zcount4, z0 + per4);
  for (int i = z0 + threadIdx.x; i < z1; i += 128) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  bar_sync(1, 128);
  if (threadIdx.x == 0) {
   __threadfence();
   atomicAdd(zcnt, 1);
  }
 }
 const int g = lane >> 2, t = lane & 3, un = warp >> 1, m = warp & 1;
 float acc[NA], cor[NA];
#pragma unroll
 for (int i = 0; i < NA; ++i) acc[i] = cor[i] = 0.f;
 float* tr = trb + warp * 16 * (NT * 8 + 1);
 int it = 0;
 const int lgn = __ffs(nsl) - 1;
 const bool np2 = (nsl & (nsl - 1)) != 0;
 for (int vi = 0; vi < nv; ++vi, ++it) {
  const int sl = phys(vi);
  const int p = np2 ? sl / nsl : sl >> lgn;
  const int s = it % S;
  mbar_wait(&full[s], (it / S) & 1);
  const uint8_t* st = smem + s * C::STAGE;
  const uint8_t* sb = st + un * C::WB1;
  uint32_t a[16][4];
  const bool zs = Z && !(MX && 2 * p >= nz);
  if (zs) {
   const int zb = reinterpret_cast<const int*>(sb + 12288)[62];
   const uint32_t b2 = (uint32_t)(zb << 7) | ((uint32_t)zb << 23);
#pragma unroll
   for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint2 sm = *reinterpret_cast<const uint2*>(sb + c * 2048 + m * 1024 + j * 256 + lane * 8);
     const uint32_t ev = *reinterpret_cast<const uint32_t*>(sb + 8192 + c * 1024 + m * 512 + j * 128 + lane * 4);
#pragma unroll
     for (int r = 0; r < 4; ++r) {
      const uint32_t tt = prmt(r < 2 ? sm.x : sm.y, 0u, (r & 1) ? 0x3322u : 0x1100u);
      const uint32_t ef = ((ev >> (4 * r)) & 0x000F000Fu) * 128u + b2;
      a[c * 4 + j][r] = (tt & 0x807F807Fu) | ef;
     }
    }
  } else {
#pragma unroll
   for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint4 v = *reinterpret_cast<const uint4*>(sb + c * 4096 + m * 2048 + j * 512 + lane * 16);
     a[c * 4 + j][0] = v.x, a[c * 4 + j][1] = v.y, a[c * 4 + j][2] = v.z, a[c * 4 + j][3] = v.w;
    }
  }
  const uint64_t d0 = desc_sw128(smem_u32(st + 2 * C::WB1)); // + offset >> 4: the 14-bit field never carries
  wgr::fence();
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
   for (int j = 0; j < 4; ++j) dwr::mma<NT * 8>(acc, a[c * 4 + j], d0 + (uint64_t)((c * C::XBOX + j * 32) >> 4));
  wgr::commit();
  if (zs) { // escapes into cor (wgmma in flight)
   const int* hdr = reinterpret_cast<const int*>(sb + 12288);
   const int ne = hdr[7];
   const float dec = __uint_as_float((uint32_t)hdr[62] << 23);
   for (int e = 0; e < ne; ++e) {
    const int pos = hdr[8 + 2 * e];
    const int r = (pos >> 8) & 31, kc = pos & 63, c = pos >> 16;
    if ((r >> 4) != m || (r & 7) != g) continue;
    const float dl = __uint_as_float((uint32_t)hdr[9 + 2 * e] << 16) - dec;
    const uint8_t* xc = st + 2 * C::WB1 + c * C::XBOX;
    const int hf = (r >> 3) & 1;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
     for (int e2 = 0; e2 < 2; ++e2) {
      const int tok = n * 8 + 2 * t + e2;
      const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
        xc + tok * 128 + ((((kc >> 3) ^ (tok & 7))) << 4) + (kc & 7) * 2));
      const float v = dl * xv;
      cor[4 * n + e2] += hf ? 0.f : v;
      cor[4 * n + 2 + e2] += hf ? v : 0.f;
     }
   }
  }
  wgr::wait<0>();
  __syncwarp();
  if (lane == 0) mbar_arrive(&empty[s]);
  if (vi + 1 == nv || (np2 ? phys(vi + 1) / nsl : phys(vi + 1) >> lgn) != p) {
   if (!zsynced) {
    if (threadIdx.x == 0) {
     int v;
     do {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
     } while (v < (int)gridDim.x);
    }
    bar_sync(1, 128);
    zsynced = true;
   }
   // acc[4 n + q]: row 16 warp + g (+8 for q >= 2), token 8 n + 2 t + (q & 1)
#pragma unroll
   for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int q = 0; q < 4; ++q)
     tr[((q >> 1) * 8 + g) * (NT * 8 + 1) + n * 8 + 2 * t + (q & 1)] = acc[4 * n + q] + cor[4 * n + q];
   __syncwarp();
   const int row0 = p * 64 + warp * 16;
   for (int i = lane; i < T * 4; i += 32) {
    const int tok = i >> 2, r4 = (i & 3) * 4;
    const float* src = tr + r4 * (NT * 8 + 1) + tok;
    red_add4(y + (size_t)tok * ldy + row0 + r4, src[0], src[NT * 8 + 1], src[2 * (NT * 8 + 1)], src[3 * (NT * 8 + 1)]);
   }
   __syncwarp();
#pragma unroll
   for (int i = 0; i < NA; ++i) acc[i] = cor[i] = 0.f;
   if (vi + 1 == rn) { // router-early: group (2 x 32 rows) added
    __threadfence();
    bar_sync(1, 128);
    if (threadIdx.x == 0) atomicAdd(rcnt, 2 * rn);
   }
  }
 }
}
} // namespace dense
namespace dense {
// wgmma stream-K GEMM for T > 64: two consumer warpgroups share each stage's activation tile (re-read once per 128
// rows). Stage = one k128 half of a QUAD of 32-row units' slabs (bytes, codes, header, or raw) + two k64 activation
// boxes; warpgroup g: units 2g, 2g + 1 (warp w: unit 2g + (w >> 1), m16 tile w & 1). Epilogue as dgemm_wg in rounds of 32.
template <int NT, bool Z>
struct Wg2Cfg {
 static constexpr int UB = Z ? 6656 : 8192; // Z: 4096 + 2048 + 256, padded
 static constexpr int XBOX = NT * 8 * 128;
 static constexpr int STAGE = 4 * UB + 2 * XBOX;
 static constexpr int TR = 8 * 16 * 33 * 4;
 static constexpr int smem(int S) { return 1024 + S * STAGE + 2 * S * 8 + TR; }
};
template <int NT, int S, bool Z>
__global__ void __launch_bounds__(288, 1) dgemm_wg2(const uint8_t* __restrict__ wq, const __grid_constant__ CUtensorMap xmap,
                          int T, int K, int N, int ldy, float* __restrict__ y,
                          float4* __restrict__ zbuf, int zcount4, int* __restrict__ zcnt) {
 using namespace moe2;
 using C = Wg2Cfg<NT, Z>;
 constexpr int NA = NT * 4;
 constexpr int SLAB = Z ? ZSLAB : 4 * 4096;
 extern __shared__ __align__(128) uint8_t smem_raw[];
 uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
 uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * C::STAGE);
 uint64_t* empty = full + S;
 float* trb = reinterpret_cast<float*>(empty + S);
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x == 0) {
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], 8);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
 }
 __syncthreads();
 const int nsl = K >> 8, nh = K >> 7;
 const int total = (N >> 7) * nh;
 const int per = (total + gridDim.x - 1) / gridDim.x;
 const int s0 = blockIdx.x * per, s1 = min(total, s0 + per);
 if (warp == 8) {
  if (lane == 0) {
   const uint64_t pol = policy_evict_first();
   auto load_w = [&](int sl, uint8_t* st, uint64_t* bar) {
    const int q = sl / nh, h = sl % nh, kk = h >> 1, hf = h & 1;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
     const uint8_t* src = wq + ((size_t)(4 * q + u) * nsl + kk) * SLAB;
     uint8_t* dst = st + u * C::UB;
     if constexpr (Z) {
      bulk_g2s_ef(dst, src + hf * 4096, 4096, bar, pol);
      bulk_g2s_ef(dst + 4096, src + 8192 + hf * 2048, 2048, bar, pol);
      bulk_g2s_ef(dst + 6144, src + 12288, 256, bar, pol);
     } else {
      bulk_g2s_ef(dst, src + hf * 8192, 8192, bar, pol);
     }
    }
   };
   constexpr int WBYTES = Z ? 4 * (4096 + 2048 + 256) : 4 * 8192;
   if (s0 < s1) { // one pre-wait stage (see dgemm_tma)
    mbar_expect_tx(&full[0], WBYTES + 2 * C::XBOX);
    load_w(s0, smem, &full[0]);
   }
   pdl_wait();
   int it = 0;
   for (int sl = s0; sl < s1; ++sl, ++it) {
    const int h = sl % nh;
    const int s = it % S;
    uint8_t* st = smem + s * C::STAGE;
    if (it >= 1) {
     if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
     mbar_expect_tx(&full[s], WBYTES + 2 * C::XBOX);
     load_w(sl, st, &full[s]);
    }
    tma_3d(st + 4 * C::UB, &xmap, 0, 0, h * 2, &full[s]);
   }
  }
  return;
 }
 pdl_wait();
 pdl_trigger();
 bool zsynced = zbuf == nullptr || zcnt == nullptr; // FZ: as dgemm_tma
 if (!zsynced) {
  const int per4 = (zcount4 + gridDim.x - 1) / gridDim.x;
  const int z0 = blockIdx.x * per4, z1 = min(zcount4, z0 + per4);
  for (int i = z0 + threadIdx.x; i < z1; i += 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
  bar_sync(1, 256);
  if (threadIdx.x == 0) {
   __threadfence();
   atomicAdd(zcnt, 1);
  }
 }
 const int g = lane >> 2, t = lane & 3, wg = warp >> 2, wl = warp & 3, un = 2 * wg + (wl >> 1), m = wl & 1;
 float acc[NA], cor[NA];
#pragma unroll
 for (int i = 0; i < NA; ++i) acc[i] = cor[i] = 0.f;
 float* tr = trb + warp * 16 * 33;
 int it = 0;
 for (int sl = s0; sl < s1; ++sl, ++it) {
  const int q = sl / nh, hf = (sl % nh) & 1;
  const int s = it % S;
  mbar_wait(&full[s], (it / S) & 1);
  const uint8_t* st = smem + s * C::STAGE;
  const uint8_t* sb = st + un * C::UB;
  uint32_t a[8][4];
  if constexpr (Z) {
   const int zb = reinterpret_cast<const int*>(sb + 6144)[62];
   const uint32_t b2 = (uint32_t)(zb << 7) | ((uint32_t)zb << 23);
#pragma unroll
   for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint2 sm = *reinterpret_cast<const uint2*>(sb + c * 2048 + m * 1024 + j * 256 + lane * 8);
     const uint32_t ev = *reinterpret_cast<const uint32_t*>(sb + 4096 + c * 1024 + m * 512 + j * 128 + lane * 4);
#pragma unroll
     for (int r = 0; r < 4; ++r) {
      const uint32_t tt = prmt(r < 2 ? sm.x : sm.y, 0u, (r & 1) ? 0x3322u : 0x1100u);
      const uint32_t ef = ((ev >> (4 * r)) & 0x000F000Fu) * 128u + b2;
      a[c * 4 + j][r] = (tt & 0x807F807Fu) | ef;
     }
    }
  } else {
#pragma unroll
   for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint4 v = *reinterpret_cast<const uint4*>(sb + c * 4096 + m * 2048 + j * 512 + lane * 16);
     a[c * 4 + j][0] = v.x, a[c * 4 + j][1] = v.y, a[c * 4 + j][2] = v.z, a[c * 4 + j][3] = v.w;
    }
  }
  const uint32_t xb = smem_u32(st + 4 * C::UB);
  wgr::fence();
#pragma unroll
  for (int c = 0; c < 2; ++c)
#pragma unroll
   for (int j = 0; j < 4; ++j) dwr::mma<NT * 8>(acc, a[c * 4 + j], desc_sw128(xb + c * C::XBOX + j * 32));
  wgr::commit();
  if constexpr (Z) { // escapes into cor
   const int* hdr = reinterpret_cast<const int*>(sb + 6144);
   const int ce = hdr[2 * hf] + hdr[2 * hf + 1], e1 = hdr[5 + 2 * hf];
   const float dec = __uint_as_float((uint32_t)hdr[62] << 23);
#pragma unroll 4
   for (int e = e1 - ce; e < e1; ++e) {
    const int pos = hdr[8 + 2 * e];
    const int r = (pos >> 8) & 31, kc = pos & 63, c = (pos >> 16) & 1;
    const float dl = ((r >> 4) == m && (r & 7) == g) ? __uint_as_float((uint32_t)hdr[9 + 2 * e] << 16) - dec : 0.f;
    const uint8_t* xc = st + 4 * C::UB + c * C::XBOX;
    const int hr = (r >> 3) & 1;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
     for (int e2 = 0; e2 < 2; ++e2) {
      const int tok = n * 8 + 2 * t + e2;
      const float xv = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(
        xc + tok * 128 + ((((kc >> 3) ^ (tok & 7))) << 4) + (kc & 7) * 2));
      const float v = dl * xv;
      cor[4 * n + e2] += hr ? 0.f : v;
      cor[4 * n + 2 + e2] += hr ? v : 0.f;
     }
   }
  }
  wgr::wait<0>();
  __syncwarp();
  if (lane == 0) mbar_arrive(&empty[s]);
  if (sl + 1 == s1 || (sl + 1) % nh == 0) {
   if (!zsynced) {
    if (threadIdx.x == 0) {
     int v;
     do {
      asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(zcnt) : "memory");
     } while (v < (int)gridDim.x);
    }
    bar_sync(1, 256);
    zsynced = true;
   }
   const int row0 = q * 128 + wg * 64 + wl * 16;
#pragma unroll
   for (int rd = 0; rd < (NT + 3) / 4; ++rd) {
#pragma unroll
    for (int n = 4 * rd; n < 4 * rd + 4 && n < NT; ++n)
#pragma unroll
     for (int qq = 0; qq < 4; ++qq)
      tr[((qq >> 1) * 8 + g) * 33 + (n - 4 * rd) * 8 + 2 * t + (qq & 1)] = acc[4 * n + qq] + cor[4 * n + qq];
    __syncwarp();
    const int nt = min(32, T - 32 * rd);
    for (int i = lane; i < nt * 4; i += 32) {
     const int tok = i >> 2, r4 = (i & 3) * 4;
     const float* src = tr + r4 * 33 + tok;
     red_add4(y + (size_t)(32 * rd + tok) * ldy + row0 + r4, src[0], src[33], src[66], src[99]);
    }
    __syncwarp();
   }
#pragma unroll
   for (int i = 0; i < NA; ++i) acc[i] = cor[i] = 0.f;
  }
 }
}
} // namespace dense
// wgmma.m64nNk16.f32.bf16.bf16, A and B from shared memory (generated code)
namespace wgs {
template <int N> __device__ __forceinline__ void mma(float* d, uint64_t da, uint64_t db, int scale_d);
template <> __device__ __forceinline__ void mma<64>(float* d, uint64_t da, uint64_t db, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
   : "l"(da), "l"(db), "r"(scale_d));
}
template <> __device__ __forceinline__ void mma<128>(float* d, uint64_t da, uint64_t db, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %66, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
   : "l"(da), "l"(db), "r"(scale_d));
}
template <> __device__ __forceinline__ void mma<192>(float* d, uint64_t da, uint64_t db, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %98, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n192k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95}, %96, %97, p, 1, 1, 0, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95])
   : "l"(da), "l"(db), "r"(scale_d));
}
template <> __device__ __forceinline__ void mma<256>(float* d, uint64_t da, uint64_t db, int scale_d) {
 asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, %130, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
   : "l"(da), "l"(db), "r"(scale_d));
}
} // namespace wgs
// dg5: BF16 y[T][N] = x[T][K] . W[N][K]^T for T > 32; weights by 2D TMA from the row-major tensor; wgmma, operands in
// smem. Tile = (64 NW rows, BN tokens); a cluster's C CTAs split its K range (rank r: chunks [r kc / C, (r + 1) kc / C))
// and reduce-scatter FP32 partials through DSMEM: token slice j goes to CTA j (st.async, counted on the receiver's
// mbarrier), each CTA writes its own slice (no L2 round trip). Per CTA: a producer warp (weight tiles, first stages
// before the dependency wait; activation tile by 2D TMA) and NW consumer warpgroups.
namespace dg5 {
using namespace moe2;
__device__ __forceinline__ uint64_t desc_sw128(uint32_t saddr) { // K-major, 128 B swizzle, SBO 1024 B
 return (uint64_t)((saddr >> 4) & 0x3FFF) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
__device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar) {
 asm volatile(
   "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::"r"(
     smem_u32(dst)),
   "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar))
   : "memory");
}
__device__ __forceinline__ void tma2d_hint(void* dst, const CUtensorMap* map, int c0, int c1, uint64_t* bar, uint64_t pol) {
 asm volatile(
   "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], "
   "[%4], %5;" ::"r"(smem_u32(dst)),
   "l"(map), "r"(c0), "r"(c1), "r"(smem_u32(bar)), "l"(pol)
   : "memory");
}
__device__ __forceinline__ uint32_t cluster_rank() {
 uint32_t r;
 asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
 return r;
}
__device__ __forceinline__ void cluster_sync() {
 asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}
// arrive on the mbarrier at bar's offset in CTA cta of the cluster (plain arrive: .release.cluster costs a membar)
__device__ __forceinline__ void mbar_arrive_cluster(uint64_t* bar, uint32_t cta) {
 asm volatile(
   "{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [ra];\n}" ::"r"(
     smem_u32(bar)),
   "r"(cta)
   : "memory");
}
constexpr int WT = 8192;
struct Args {
 int T, K, N;
 void* out;
 int ldo;
 int tma_out;
};
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t cta) {
 uint32_t r;
 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(cta));
 return r;
}
__device__ __forceinline__ void st_async4(uint32_t a, const float* v, uint32_t bar) {
 asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(a),
       "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "r"(bar)
       : "memory");
}
__device__ __forceinline__ void mbar_wait_cl(uint64_t* bar, uint32_t parity) { // acquire at cluster scope
 asm volatile(
   "{\n .reg .pred p;\n WAIT%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT%=;\n }\n" ::"r"(
     smem_u32(bar)),
   "r"(parity)
   : "memory");
}
template <int BN, int C>
struct Slices { // a thread's BN / 8 float4 groups cut into C slices
 static constexpr int NQ = BN / 8;
 __host__ __device__ static constexpr int lo(int j) { return j * NQ / C; }
 static constexpr int SLQ = (NQ + C - 1) / C;
};
template <int BN, int NW, int C>
constexpr int recv_bytes() {
 return C > 1 ? NW * (C - 1) * Slices<BN, C>::SLQ * 128 * 16 : 0;
}
// AL: the reduce-scatter receive buffer aliases the stage ring (one round of tiles only: the ring is idle by then)
template <int BN, int S, int NW, int C, bool AL = false>
constexpr int smem_bytes() {
 return 1024 + S * (NW * WT + BN * 128) + 256 + (AL ? 0 : recv_bytes<BN, NW, C>());
}
template <int BN, int S, bool OF32, int NW, int C, bool AL>
__global__ void __launch_bounds__(NW * 128 + 32, 1) dg5_gemm(Args A, const __grid_constant__ CUtensorMap wmap,
                               const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap omap) {
 constexpr int XT = BN * 128;
 constexpr int STAGE = NW * WT + XT;
 using SL = Slices<BN, C>;
 extern __shared__ __align__(128) uint8_t smem_raw[];
 uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
 uint64_t* full = reinterpret_cast<uint64_t*>(smem + S * STAGE);
 uint64_t* empty = full + S;
 uint64_t* rfull = empty + S; // [NW] peers' slices landed
 uint64_t* rfree = rfull + NW; // [NW] peers consumed what we sent
 static_assert(!AL || recv_bytes<BN, NW, C>() <= S * STAGE, "the aliased receive buffer must fit in the ring");
 float4* recv = reinterpret_cast<float4*>(AL ? smem : smem + S * STAGE + 256); // [NW][C - 1][SLQ][128]
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (threadIdx.x == 0) {
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], NW * 4);
  }
  if constexpr (C > 1)
   for (int i = 0; i < NW; ++i) {
    mbar_init(&rfull[i], 1);
    mbar_init(&rfree[i], (C - 1) * 4);
   }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 if constexpr (C > 1) cluster_sync(); else __syncthreads();
 const int crank = C > 1 ? (int)cluster_rank() : 0;
 const int cid = blockIdx.x / C, ncl = gridDim.x / C;
 const int nrt = A.N / (64 * NW), kc = A.K / 64, ntb = (A.T + BN - 1) / BN, ntiles = nrt * ntb;
 const int c0 = crank * kc / C, c1 = (crank + 1) * kc / C;
 if (warp == NW * 4) { // producer
  if (lane == 0) {
   const uint64_t pol = policy_evict_first();
   asm volatile("prefetch.tensormap [%0];" ::"l"(&wmap) : "memory");
   asm volatile("prefetch.tensormap [%0];" ::"l"(&xmap) : "memory");
   int it = 0;
   // one stage before the dependency wait (as the stream-K GEMM)
   constexpr int NPF = 1;
   for (int tile = cid; tile < ntiles && it < NPF; tile += ncl) {
    const int rt = tile % nrt;
    for (int c = c0; c < c1 && it < NPF; ++c, ++it) {
     mbar_expect_tx(&full[it], STAGE);
     tma2d_hint(smem + it * STAGE, &wmap, c * 64, rt * 64 * NW, &full[it], pol);
    }
   }
   pdl_wait();
   it = 0;
   for (int tile = cid; tile < ntiles; tile += ncl) {
    const int rt = tile % nrt, tb = tile / nrt;
    for (int c = c0; c < c1; ++c, ++it) {
     const int s = it % S;
     uint8_t* st = smem + s * STAGE;
     if (it >= NPF) {
      if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
      mbar_expect_tx(&full[s], STAGE);
      tma2d_hint(st, &wmap, c * 64, rt * 64 * NW, &full[s], pol);
     }
     tma2d(st + NW * WT, &xmap, c * 64, tb * BN, &full[s]); // rows >= T zero-filled
    }
   }
  }
  __syncwarp();
  if constexpr (AL && C > 1) cluster_sync();
 } else {
  pdl_wait();
  pdl_trigger();
  float acc[BN / 2];
  const int g = lane >> 2, t = lane & 3, wg = warp >> 2, wt = threadIdx.x & 127;
  int it = 0, round = 0;
  for (int tile = cid; tile < ntiles; tile += ncl, ++round) {
   const int rt = tile % nrt, tb = tile / nrt;
#pragma unroll
   for (int i = 0; i < BN / 2; ++i) acc[i] = 0.f;
   wgr::fence();
   // first chunk peeled: the body always releases the previous stage
   {
    const int s = it % S;
    mbar_wait(&full[s], (it / S) & 1);
    const uint32_t sa = smem_u32(smem + s * STAGE) + wg * WT, sb = smem_u32(smem + s * STAGE) + NW * WT;
    wgr::fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgs::mma<BN>(acc, desc_sw128(sa + j * 32), desc_sw128(sb + j * 32), 1);
    wgr::commit();
   }
   int prev = it % S;
   ++it;
#pragma unroll 1
   for (int c = c0 + 1; c < c1; ++c, ++it) {
    const int s = it % S;
    mbar_wait(&full[s], (it / S) & 1);
    const uint32_t sa = smem_u32(smem + s * STAGE) + wg * WT, sb = smem_u32(smem + s * STAGE) + NW * WT;
    wgr::fence();
#pragma unroll
    for (int j = 0; j < 4; ++j) wgs::mma<BN>(acc, desc_sw128(sa + j * 32), desc_sw128(sb + j * 32), 1);
    wgr::commit();
    wgr::wait<1>(); // previous group done: stage free
    __syncwarp();
    if (lane == 0) mbar_arrive(&empty[prev]);
    prev = s;
   }
   wgr::wait<0>();
   __syncwarp();
   if (lane == 0) mbar_arrive(&empty[prev]);
   // acc[4 jb + q]: row wg * 64 + (warp & 3) * 16 + g (+8 for q >= 2), token 8 jb + 2 t + (q & 1)
   if constexpr (C > 1) {
    // float4 group k (token block jb) belongs to slice j for SL::lo(j) <= k < SL::lo(j + 1)
    const uint32_t my_rfull = smem_u32(&rfull[wg]);
    if (wt == 0)
     mbar_expect_tx(&rfull[wg], (C - 1) * (SL::lo(crank + 1) - SL::lo(crank)) * 128 * 16);
    mbar_wait_cl(&rfree[wg], (round & 1) ^ 1);
    if constexpr (AL) cluster_sync(); // all CTAs done with their ring (= receive buffers)
#pragma unroll
    for (int j = 0; j < C; ++j) {
     if (j == crank) continue;
     const int slot = crank < j ? crank : crank - 1;
     const uint32_t base = mapa(smem_u32(recv + ((wg * (C - 1) + slot) * SL::SLQ) * 128 + wt), j);
     const uint32_t bar = mapa(my_rfull, j);
#pragma unroll
     for (int k = SL::lo(j); k < SL::lo(j + 1); ++k) st_async4(base + (k - SL::lo(j)) * 128 * 16, acc + 4 * k, bar);
    }
    mbar_wait_cl(&rfull[wg], round & 1);
#pragma unroll
    for (int j = 0; j < C; ++j) {
     if (j != crank) continue;
#pragma unroll
     for (int sl = 0; sl < C - 1; ++sl)
#pragma unroll
      for (int k = SL::lo(j); k < SL::lo(j + 1); ++k) {
       const float4 v = recv[((wg * (C - 1) + sl) * SL::SLQ + k - SL::lo(j)) * 128 + wt];
       acc[4 * k] += v.x, acc[4 * k + 1] += v.y, acc[4 * k + 2] += v.z, acc[4 * k + 3] += v.w;
      }
    }
    __syncwarp();
    if (lane == 0)
#pragma unroll
     for (int j = 0; j < C; ++j)
      if (j != crank) mbar_arrive_cluster(&rfree[wg], j); // receive buffer may be refilled
   }
   if (!OF32 && C == 1 && NW == 1 && A.tma_out && tile + ncl >= ntiles) { // NW 1: the slab is not another WG's live stage
    const int wq = warp & 3, m = lane >> 3, j = lane & 7;
    const uint32_t slab = smem_u32(smem) + wg * BN * 128;
    asm volatile("bar.sync %0, 128;" ::"r"(2 + wg) : "memory");
#pragma unroll 16
    for (int jb = 0; jb < BN / 8; jb += 2) {
     uint32_t r[4];
#pragma unroll 4
     for (int q = 0; q < 4; ++q)
      asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r[q]) : "f"(acc[4 * jb + 2 * q + 1]), "f"(acc[4 * jb + 2 * q]));
     const int tok = (jb + (m >> 1)) * 8 + j;
     const uint32_t a = slab + tok * 128 + ((((wq * 2 + (m & 1)) ^ j)) << 4);
     asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
           :: "r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    asm volatile("bar.sync %0, 128;" ::"r"(2 + wg) : "memory");
    if (wq == 0 && lane == 0) {
     asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
           :: "l"(&omap), "r"(rt * 64 * NW + wg * 64), "r"(tb * BN), "r"(slab) : "memory");
     asm volatile("cp.async.bulk.commit_group;" ::: "memory");
     asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
     asm volatile("fence.proxy.async.global;" ::: "memory");
    }
   } else {
    const int r0 = rt * 64 * NW + warp * 16 + g;
#pragma unroll
    for (int jb = 0; jb < BN / 8; ++jb) {
     if (C > 1 && (jb < SL::lo(crank) || jb >= SL::lo(crank + 1))) continue;
#pragma unroll
     for (int q = 0; q < 4; ++q) {
      const int tok = tb * BN + jb * 8 + 2 * t + (q & 1), row = r0 + (q >> 1) * 8;
      if (tok < A.T) {
       if constexpr (OF32)
        reinterpret_cast<float*>(A.out)[(size_t)tok * A.ldo + row] = acc[4 * jb + q];
       else
        reinterpret_cast<__nv_bfloat16*>(A.out)[(size_t)tok * A.ldo + row] = __float2bfloat16(acc[4 * jb + q]);
      }
     }
    }
   }
  }
 }
 __syncwarp();
 if constexpr (C > 1) cluster_sync(); // peers may still write into / arrive on this CTA
}
} // namespace dg5
// Residual boundaries of the layer, one CTA (256 threads) per token, hidden 8192:
//   f = branch (columns >= bcols are zero) [* in_w1p]
//   s = alpha * stream + beta * f * rsqrt(mean(f^2) + post_eps)
//   out = bf16(s * rsqrt(mean(s^2) + pre_eps) * out_w1p);  stream_out = s
// attention boundary: no input scale; FFN boundary: in_w1p = 1 + post_ffn_norm.
namespace boundary {
constexpr int H = 8192;
// split columns: a thread's 8 columns are two groups of 4 half a CTA slice apart (c, c + D): every warp access covers
// whole 32 B sectors instead of half of 32 sectors.
__device__ __forceinline__ void load8_pre(const float* p, float (&v)[8], int D) { // before pdl_wait
 const float4 a = ld_pre4(p), b = ld_pre4(p + D);
 v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w; v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}
// The branch (previous kernel's output) after pdl_wait: coherent volatile-asm loads stay behind the wait (ptxas may
// hoist ld.global.nc / const __restrict__ loads above griddepcontrol.wait and read stale data).
__device__ __forceinline__ void load8(const float* p, float (&v)[8], int D) {
 asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]) : "l"(p) : "memory");
 asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(v[4]), "=f"(v[5]), "=f"(v[6]), "=f"(v[7]) : "l"(p + D) : "memory");
}
__device__ __forceinline__ void load8(const __nv_bfloat16* p, float (&v)[8], int D) {
 uint32_t a[4];
 asm volatile("ld.global.v2.b32 {%0, %1}, [%2];" : "=r"(a[0]), "=r"(a[1]) : "l"(p) : "memory");
 asm volatile("ld.global.v2.b32 {%0, %1}, [%2];" : "=r"(a[2]), "=r"(a[3]) : "l"(p + D) : "memory");
#pragma unroll
 for (int i = 0; i < 4; ++i) {
  v[2 * i] = __uint_as_float(a[i] << 16);
  v[2 * i + 1] = __uint_as_float(a[i] & 0xffff0000u);
 }
}
__device__ __forceinline__ void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
template <int NS, int NW, int C>
__device__ __forceinline__ void fast_sums(float (&v)[NS], float (*red)[32], float* cs) {
 static_assert(NS <= 32 && NW <= 32 && C == 1, "fast_sums: one CTA (cluster boundaries reduce through push_sums)");
 const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
 for (int t = 0; t < NS; ++t)
#pragma unroll
  for (int o = 16; o; o >>= 1) v[t] += __shfl_xor_sync(0xffffffffu, v[t], o);
 if (lane == 0)
#pragma unroll
  for (int t = 0; t < NS; ++t) red[t][warp] = v[t];
 __syncthreads();
 __shared__ float tot[NS];
 if (warp == 0) {
  // lane = s + NS * w2: over warps w2, w2 + 32 / NS, ..., then lanes of the same s
  float x = 0.f;
  const int sidx = lane % NS;
  for (int w = lane / NS; w < NW; w += 32 / NS) x += red[sidx][w];
#pragma unroll
  for (int o = NS; o < 32; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  if (lane < NS) tot[lane] = x;
 }
 __syncthreads();
#pragma unroll
 for (int t = 0; t < NS; ++t) v[t] = tot[t];
}
#define BND_PUSH 1
// BND_PUSH (C > 1): each CTA st.async-pushes its NS sums into every peer's smem (4 tx bytes per sum on the peer's
// mbarrier), waits on its own barrier for the NS x C sums and adds them. One one-way hop, no trailing cluster barrier:
// a CTA's smem is written only before its own wait completes, so it may exit then. The barrier is initialized at start
// and published by a relaxed cluster arrive whose wait comes just before the push.
__device__ __forceinline__ void cl_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
template <int NS, int NW, int C>
__device__ __forceinline__ void push_sums(float (&v)[NS], float (*red)[32], float* pb, uint64_t* bar) {
 static_assert(NS <= 32 && NW <= 32 && NS * C <= 32 && (C & (C - 1)) == 0, "push_sums shape");
 const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
 for (int t = 0; t < NS; ++t)
#pragma unroll
  for (int o = 16; o; o >>= 1) v[t] += __shfl_xor_sync(0xffffffffu, v[t], o);
 if (lane == 0)
#pragma unroll
  for (int t = 0; t < NS; ++t) red[t][warp] = v[t];
 __syncthreads();
 __shared__ float tot[NS];
 cl_wait(); // peers' barriers initialized
 if (warp == 0) {
  float x = 0.f;
  const int sidx = lane % NS;
  for (int w = lane / NS; w < NW; w += 32 / NS) x += red[sidx][w];
#pragma unroll
  for (int o = NS; o < 32; o <<= 1) x += __shfl_xor_sync(0xffffffffu, x, o);
  uint32_t me;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(me));
  if (lane < NS * C) {
   const int r = lane / NS;
   const uint32_t la = static_cast<uint32_t>(__cvta_generic_to_shared(pb + me * NS + sidx));
   const uint32_t lb = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
   uint32_t ra, rb;
   asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(la), "r"(r));
   asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(lb), "r"(r));
   asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];"
         ::"r"(ra), "r"(__float_as_uint(x)), "r"(rb) : "memory");
  }
  const uint32_t lb = static_cast<uint32_t>(__cvta_generic_to_shared(bar));
  asm volatile(
    "{\n .reg .pred P1;\n W:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], 0;\n @P1 bra D;\n bra W;\n D:\n}"
    ::"r"(lb) : "memory");
  float y = lane < NS * C ? pb[lane] : 0.f;
#pragma unroll
  for (int o = NS; o < 32; o <<= 1) y += __shfl_xor_sync(0xffffffffu, y, o);
  if (lane < NS) tot[lane] = y;
 }
 __syncthreads();
#pragma unroll
 for (int t = 0; t < NS; ++t) v[t] = tot[t];
}
// 8 columns per thread, TPB tokens per CTA, a token's 8192 columns over a cluster's C CTAs (row sums via DSMEM).
template <typename TB, int TPB, int C, bool FXB = false, bool ETR = false>
__global__ void __launch_bounds__(1024 / C) residual_boundary(const TB* __restrict__ branch, int bld, int bcols,
                               const float* __restrict__ in_w1p,
                               const float* __restrict__ stream, const float* __restrict__ alpha,
                               const float* __restrict__ beta, float post_eps,
                               const float* __restrict__ out_w1p, float pre_eps, int T,
                               float* __restrict__ stream_out, __nv_bfloat16* __restrict__ out,
                               const float* fu, const float* fss,
                               const float* __restrict__ ftw, const int* __restrict__ fpos,
                               float feps, float* zb, float* fssz, float4* zr1, int zr1n,
                               float4* zr2, int zr2n, __nv_bfloat16* __restrict__ olo) {
 // FZ (zb != nullptr, step's last kernel): zeroes the dead regions zr1 / zr2 (float4 counts) before the wait and the
 // branch rows this CTA reads (zb; fssz = slot sums of squares) after reading, so the next call finds the buffer zero.
 if constexpr (ETR) pdl_trigger(); // BTE: bnd1 lets the pooler launch at its entry (see boundary_launch)
 if (zr1n > 0) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zr1n; i += gridDim.x * blockDim.x) zr1[i] = make_float4(0.f, 0.f, 0.f, 0.f);
 if (zr2n > 0) for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < zr2n; i += gridDim.x * blockDim.x) zr2[i] = make_float4(0.f, 0.f, 0.f, 0.f);
 constexpr int NW = 32 / C;
 constexpr int NS = 4 * TPB; // per token: sum a^2, f^2, a * g, g^2 (a = alpha * stream, g = beta * f)
 __shared__ float red[NS][32];
 __shared__ float cs[NS];
 __shared__ float pb[32];
 __shared__ uint64_t pbar;
 if constexpr (BND_PUSH && C > 1) {
  if (threadIdx.x == 0) {
   // STA: one local arrival expecting NS x C floats as tx bytes
   asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(&pbar))) : "memory");
   asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(static_cast<uint32_t>(__cvta_generic_to_shared(&pbar))), "r"(NS * C * 4) : "memory");
   asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  cl_arrive_relaxed();
 }
 constexpr int D = H / C / 2;
 const int tok0 = (blockIdx.x / C) * TPB, c = (blockIdx.x % C) * (H / C) + threadIdx.x * 4;
 float al[8], be[8], ow[8], iw[8];
 load8_pre(alpha + c, al, D);
 load8_pre(beta + c, be, D);
 load8_pre(out_w1p + c, ow, D);
 if (in_w1p != nullptr) load8_pre(in_w1p + c, iw, D);
 // stream (step input / attention boundary output) may be read before the wait; only the branch is the predecessor's
 float f[TPB][8], st[TPB][8], sums[NS];
#pragma unroll
 for (int t = 0; t < TPB; ++t) load8_pre(stream + (size_t)min(tok0 + t, T - 1) * H + c, st[t], D);
 // s = a + r1 * g, r1 = rsqrt(mean(f^2) + post_eps): sum s^2 = sum a^2 + 2 r1 sum a g + r1^2 sum g^2, so both norms
 // need ONE reduction (four sums per token) after the wait
#pragma unroll
 for (int t = 0; t < TPB; ++t) {
  float saa = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   st[t][k] *= al[k];
   saa += st[t][k] * st[t][k];
  }
  sums[4 * t] = saa;
 }
 // fu (one token, dgemm_tma FX): branch = sum over the 8 slots of tw * rsqrt(mean(row^2) + feps) * u[slot] (the
 // finalize's norm + weighted sum after the linear unpooler); route data before the wait, u / fss after.
 // TPB 1: token tok0, slot rows tok0 * 8 + j; FXB: own instantiation (TPB 1, C 8)
 constexpr bool FXOK = FXB;
 static_assert(!FXB || (TPB == 1 && C >= 8), "the fu path: one token per CTA cluster");
 float ftwv[8];
 bool fval[8];
 if (FXOK && fu != nullptr) {
#pragma unroll
  for (int j = 0; j < 8; ++j) {
   ftwv[j] = ld_pref(ftw + tok0 * 8 + j);
   fval[j] = ld_pre(fpos + tok0 * 8 + j) >= 0;
  }
 }
 pdl_wait();
 if constexpr (!ETR) pdl_trigger();
 if (FXOK && fu != nullptr) {
  float ssv[8], u[8][8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
   asm volatile("ld.global.f32 %0, [%1];" : "=f"(ssv[j]) : "l"(fss + tok0 * 8 + j) : "memory");
  if (c < bcols) {
#pragma unroll
   for (int j = 0; j < 8; ++j)
    if (fval[j]) load8(fu + (size_t)(tok0 * 8 + j) * bld + c, u[j], D);
   if (zb != nullptr) { // FZ: all 8 slot rows to zero (GEMM adds every tile row)
    const float4 z4 = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
     *reinterpret_cast<float4*>(zb + (size_t)(tok0 * 8 + j) * bld + c) = z4;
     *reinterpret_cast<float4*>(zb + (size_t)(tok0 * 8 + j) * bld + c + D) = z4;
    }
   }
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) f[0][k] = 0.f;
  if (c < bcols) {
#pragma unroll
   for (int j = 0; j < 8; ++j) {
    // non-local slots: u rows never written
    const float cf = ftwv[j] * rsqrtf(ssv[j] * (1.f / 4096.f) + feps);
#pragma unroll
    for (int k = 0; k < 8; ++k) f[0][k] = fval[j] ? fmaf(cf, u[j][k], f[0][k]) : f[0][k];
   }
  }
 } else {
#pragma unroll
 for (int t = 0; t < TPB; ++t) {
  const int tok = min(tok0 + t, T - 1);
  if (c + D < bcols) {
   load8(branch + (size_t)tok * bld + c, f[t], D);
   if (zb != nullptr && tok0 + t < T) { // FZ: columns read back to zero
    *reinterpret_cast<float4*>(zb + (size_t)tok * bld + c) = make_float4(0.f, 0.f, 0.f, 0.f);
    *reinterpret_cast<float4*>(zb + (size_t)tok * bld + c + D) = make_float4(0.f, 0.f, 0.f, 0.f);
   }
  } else {
   // columns >= bcols are zero (T <= 8 unpool: bcols = 1024 < H)
   float tmp[8];
   if (c < bcols) load8(branch + (size_t)tok * bld + c, tmp, 4); // first group only (c + 4 <= bcols)
   if (zb != nullptr && c < bcols && tok0 + t < T) *reinterpret_cast<float4*>(zb + (size_t)tok * bld + c) = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
   for (int k = 0; k < 8; ++k) f[t][k] = (k < 4 && c < bcols) ? tmp[k] : 0.f;
  }
 }
 }
#pragma unroll
 for (int t = 0; t < TPB; ++t) {
  float sff = 0.f, sag = 0.f, sgg = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   if (in_w1p != nullptr) f[t][k] *= iw[k];
   sff += f[t][k] * f[t][k];
   f[t][k] *= be[k];
   sag += st[t][k] * f[t][k];
   sgg += f[t][k] * f[t][k];
  }
  sums[4 * t + 1] = sff;
  sums[4 * t + 2] = sag;
  sums[4 * t + 3] = sgg;
 }
 if constexpr (BND_PUSH && C > 1) push_sums<NS, NW, C>(sums, red, pb, &pbar);
 else fast_sums<NS, NW, C>(sums, red, cs);
#pragma unroll
 for (int t = 0; t < TPB; ++t) {
  if (tok0 + t >= T) break;
  const float r1 = rsqrtf(sums[4 * t + 1] * (1.f / H) + post_eps);
  const float s2 = fmaxf(sums[4 * t] + r1 * (2.f * sums[4 * t + 2] + r1 * sums[4 * t + 3]), 0.f);
  const float r2 = rsqrtf(s2 * (1.f / H) + pre_eps);
#pragma unroll
  for (int k = 0; k < 8; ++k) st[t][k] += r1 * f[t][k];
  float* so = stream_out + (size_t)(tok0 + t) * H + c;
  *reinterpret_cast<float4*>(so) = make_float4(st[t][0], st[t][1], st[t][2], st[t][3]);
  *reinterpret_cast<float4*>(so + D) = make_float4(st[t][4], st[t][5], st[t][6], st[t][7]);
  uint4 pk;
  __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&pk);
  float hv[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) hv[k] = st[t][k] * r2 * ow[k];
#pragma unroll
  for (int i = 0; i < 4; ++i) h[i] = __floats2bfloat162_rn(hv[2 * i], hv[2 * i + 1]);
  __nv_bfloat16* op = out + (size_t)(tok0 + t) * H + c;
  *reinterpret_cast<uint2*>(op) = make_uint2(pk.x, pk.y);
  *reinterpret_cast<uint2*>(op + D) = make_uint2(pk.z, pk.w);
  if (olo != nullptr) { // H3: the FP32 router activation's BF16 low part (h - bf16(h)), rows T..2T-1
#pragma unroll
   for (int i = 0; i < 4; ++i)
    h[i] = __floats2bfloat162_rn(hv[2 * i] - __low2float(h[i]), hv[2 * i + 1] - __high2float(h[i]));
   __nv_bfloat16* lp = olo + (size_t)(tok0 + t) * H + c;
   *reinterpret_cast<uint2*>(lp) = make_uint2(pk.x, pk.y);
   *reinterpret_cast<uint2*>(lp + D) = make_uint2(pk.z, pk.w);
  }
 }
 // FZ: slot sums of squares to zero, after the cluster exchange
 if (fssz != nullptr && (blockIdx.x % C) == 0 && threadIdx.x < 8) fssz[tok0 * 8 + threadIdx.x] = 0.f;
}
// bnd_rc: residual_boundary (C = 1, TPB tokens per CTA, 1024 threads x 8 columns) in two modes:
//  MODE 1 (attention boundary): as residual_boundary, but stream_out is not written; r1out[tok] = rsqrt(mean(f^2) + post_eps)
//  MODE 2 (FFN boundary): the input stream s1 is recomputed: s1 = al1 * stream0 + r1[tok] * (be1 * a1) (as MODE 1 formed it)
template <typename TB, typename TA, int TPB, int MODE>
__global__ void __launch_bounds__(1024) bnd_rc(const TB* __restrict__ branch, int bld, const float* __restrict__ in_w1p,
                       const float* __restrict__ stream, const float* __restrict__ alpha,
                       const float* __restrict__ beta, float post_eps,
                       const float* __restrict__ out_w1p, float pre_eps, int T,
                       float* __restrict__ stream_out, __nv_bfloat16* __restrict__ out,
                       float* __restrict__ r1out, const TA* __restrict__ a1, int a1ld,
                       const float* __restrict__ al1, const float* __restrict__ be1,
                       const float* __restrict__ r1in) {
 constexpr int NW = 32, NS = 4 * TPB, D = H / 2;
 __shared__ float red[NS][32];
 __shared__ float cs[NS];
 const int tok0 = blockIdx.x * TPB, c = threadIdx.x * 4;
 float al[8], be[8], ow[8], iw[8];
 load8_pre(alpha + c, al, D);
 load8_pre(beta + c, be, D);
 load8_pre(out_w1p + c, ow, D);
 if (in_w1p != nullptr) load8_pre(in_w1p + c, iw, D);
 float f[TPB][8], st[TPB][8], sums[NS];
#pragma unroll
 for (int t = 0; t < TPB; ++t) load8_pre(stream + (size_t)min(tok0 + t, T - 1) * H + c, st[t], D);
 if constexpr (MODE == 2) {
  // s1 = al1 * stream0 + r1 * (be1 * a): inputs written >= 2 kernels earlier, read before the wait
  float a1v[8], b1v[8];
  load8_pre(al1 + c, a1v, D);
  load8_pre(be1 + c, b1v, D);
#pragma unroll
  for (int t = 0; t < TPB; ++t) {
   const int tok = min(tok0 + t, T - 1);
   float av[8];
   if constexpr (sizeof(TA) == 4) {
    load8_pre(reinterpret_cast<const float*>(a1) + (size_t)tok * a1ld + c, av, D);
   } else {
    const uint2 p0 = __ldg(reinterpret_cast<const uint2*>(a1 + (size_t)tok * a1ld + c));
    const uint2 p1 = __ldg(reinterpret_cast<const uint2*>(a1 + (size_t)tok * a1ld + c + D));
    const uint32_t w[4] = {p0.x, p0.y, p1.x, p1.y};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
     av[2 * i] = __uint_as_float(w[i] << 16);
     av[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
   }
   const float r1 = __ldg(r1in + tok);
#pragma unroll
   for (int k = 0; k < 8; ++k) {
    const float a = st[t][k] * a1v[k];
    const float g = av[k] * b1v[k];
    st[t][k] = a + r1 * g;
   }
  }
 }
#pragma unroll
 for (int t = 0; t < TPB; ++t) {
  float saa = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   st[t][k] *= al[k];
   saa += st[t][k] * st[t][k];
  }
  sums[4 * t] = saa;
 }
 pdl_wait();
 pdl_trigger();
#pragma unroll
 for (int t = 0; t < TPB; ++t) load8(branch + (size_t)min(tok0 + t, T - 1) * bld + c, f[t], D);
#pragma unroll
 for (int t = 0; t < TPB; ++t) {
  float sff = 0.f, sag = 0.f, sgg = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
   if (in_w1p != nullptr) f[t][k] *= iw[k];
   sff += f[t][k] * f[t][k];
   f[t][k] *= be[k];
   sag += st[t][k] * f[t][k];
   sgg += f[t][k] * f[t][k];
  }
  sums[4 * t + 1] = sff;
  sums[4 * t + 2] = sag;
  sums[4 * t + 3] = sgg;
 }
 fast_sums<NS, NW, 1>(sums, red, cs);
#pragma unroll
 for (int t = 0; t < TPB; ++t) {
  if (tok0 + t >= T) break;
  const float r1 = rsqrtf(sums[4 * t + 1] * (1.f / H) + post_eps);
  const float s2 = fmaxf(sums[4 * t] + r1 * (2.f * sums[4 * t + 2] + r1 * sums[4 * t + 3]), 0.f);
  const float r2 = rsqrtf(s2 * (1.f / H) + pre_eps);
  if constexpr (MODE == 1) {
   if (threadIdx.x == 0) r1out[tok0 + t] = r1;
  }
#pragma unroll
  for (int k = 0; k < 8; ++k) st[t][k] += r1 * f[t][k];
  if constexpr (MODE == 2) {
   float* so = stream_out + (size_t)(tok0 + t) * H + c;
   *reinterpret_cast<float4*>(so) = make_float4(st[t][0], st[t][1], st[t][2], st[t][3]);
   *reinterpret_cast<float4*>(so + D) = make_float4(st[t][4], st[t][5], st[t][6], st[t][7]);
  }
  uint2 pa, pb;
  __nv_bfloat162* ha = reinterpret_cast<__nv_bfloat162*>(&pa);
  __nv_bfloat162* hb = reinterpret_cast<__nv_bfloat162*>(&pb);
  ha[0] = __floats2bfloat162_rn(st[t][0] * r2 * ow[0], st[t][1] * r2 * ow[1]);
  ha[1] = __floats2bfloat162_rn(st[t][2] * r2 * ow[2], st[t][3] * r2 * ow[3]);
  hb[0] = __floats2bfloat162_rn(st[t][4] * r2 * ow[4], st[t][5] * r2 * ow[5]);
  hb[1] = __floats2bfloat162_rn(st[t][6] * r2 * ow[6], st[t][7] * r2 * ow[7]);
  __nv_bfloat16* op = out + (size_t)(tok0 + t) * H + c;
  *reinterpret_cast<uint2*>(op) = pa;
  *reinterpret_cast<uint2*>(op + D) = pb;
 }
}
// Attention output [T][16][64] (bf16) -> bf16 rmsnorm_64(o) * sigmoid(gate) [T][1024] (FA3 path).
template <typename TG>
__global__ void __launch_bounds__(512) norm_gate(const __nv_bfloat16* o, const TG* __restrict__ gate,
                        int gate_ld, float eps, __nv_bfloat16* __restrict__ out) {
 pdl_wait();
 pdl_trigger();
 const int tok = blockIdx.x, head = threadIdx.x >> 5, lane = threadIdx.x & 31;
 const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(o + ((size_t)tok * 16 + head) * 64 + 2 * lane);
 float a0 = __low2float(v), a1 = __high2float(v);
 float ss = a0 * a0 + a1 * a1;
#pragma unroll
 for (int s = 16; s; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
 const float r = rsqrtf(ss * (1.f / 64.f) + eps);
 const TG* gp = gate + (size_t)tok * gate_ld + head * 64 + 2 * lane;
 a0 = a0 * r / (1.f + __expf(-fused::to_f(gp[0])));
 a1 = a1 * r / (1.f + __expf(-fused::to_f(gp[1])));
 *reinterpret_cast<__nv_bfloat162*>(out + ((size_t)tok * 16 + head) * 64 + 2 * lane) = __floats2bfloat162_rn(a0, a1);
}
} // namespace boundary
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
using namespace moe2;
static Work mkwork(torch::Tensor pos_of_route, torch::Tensor pairs, torch::Tensor npairs) {
 Work w;
 w.pos_of_route = pos_of_route.numel() ? pos_of_route.data_ptr<int>() : nullptr;
 w.pairs = reinterpret_cast<int4*>(pairs.data_ptr<int>());
 w.npairs = npairs.data_ptr<int>();
 w.pairs_cap = (int)(pairs.numel() / 4);
 return w;
}
#define MOE_PE 1
template <int MODE, int MT, int NT, int S, int KS = 1, bool SK = false, bool TS = false, int MINB = 3, bool XF = false,
     bool PF = false>
static void launch(int sms, torch::Tensor wq, torch::Tensor wsf, torch::Tensor gs, torch::Tensor x, Work w,
         torch::Tensor out, cudaStream_t st, float* ws = nullptr, int* tcnt = nullptr, int cap = 0,
         const float* w1p = nullptr, float eps = 0.f, float* yz = nullptr) {
 constexpr int KPS = MT == 2 ? MOE_KPS2 : 1;
 constexpr int STAGE = KPS * (4 * MT * 512 + 4 * MT * 64 + NT * (MT == 2 && !XF ? ((PF || MODE == 2) ? 0 : 512) : 4096)); // MT 2: X1 activations (W2X: resident)
 constexpr bool PE = MOE_PE && MT == 8;
 static_assert(PE || !TS, "the tail split runs in the parallel epilogue");
 int smem = S * STAGE + 2 * S * 8 + (PE ? 4 : 3) * MT * NT * 4 * 32 * 4 + 16;
 auto kern = moe2::moe_gemm<MODE, MT, NT, S, false, KS, SK, TS, PE, MINB, XF, PF>;
 static int resident = 0;
 static int smem_cap = 0;
 if (!resident) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kern, 160, smem);
  if (cap > 0 && resident > cap) {
   // at most `cap` CTAs/SM, enforced by smem: a cap x SMs grid alone may pack some SMs and idle others
   int tot = 0, res = 0;
   cudaDeviceGetAttribute(&tot, cudaDevAttrMaxSharedMemoryPerMultiprocessor, 0);
   cudaDeviceGetAttribute(&res, cudaDevAttrReservedSharedMemoryPerBlock, 0);
   smem_cap = std::max(smem, tot / (cap + 1) - res + 128);
   cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_cap);
   cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kern, 160, smem_cap);
  }
  if (resident < 1) resident = 1;
 }
 if (smem_cap) smem = smem_cap;
 launch_pdl(kern, dim3((cap > 0 ? std::min(cap, resident) : resident) * sms), dim3(160), smem, st, wq.data_ptr<uint8_t>(), reinterpret_cast<const uint8_t*>(wsf.data_ptr()),
      gs.data_ptr<float>(), reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), w,
      reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), ws, tcnt, w1p, eps, yz);
}
// mt: m16 tiles per unit (wq packing), ntmax: n8 tiles per item; grid: SM count (all co-resident slots).
// ksplit > 1 (w2): out FP32 with routed rows zeroed (pre_expert_norm's yz), parts added atomically.
void moe_gemm(int64_t mode, int64_t mt, int64_t ntmax, int64_t stages, int64_t grid, torch::Tensor wq, torch::Tensor wsf,
       torch::Tensor gs, torch::Tensor x, torch::Tensor pos_of_route, torch::Tensor pairs, torch::Tensor npairs,
       torch::Tensor out, int64_t ksplit, torch::Tensor ws, torch::Tensor tcnt, int64_t wide, torch::Tensor w1p,
       double eps, torch::Tensor yz) {
 auto st = c10::cuda::getCurrentCUDAStream();
 Work w = mkwork(pos_of_route, pairs, npairs);
 // wide & 4: 1-token w13 with the pre-expert norm folded in (x FP32 pooler output, w1p 1 + w; zeroes yz's routed rows)
 if ((wide & 4) && mode == 1 && mt == 2 && ntmax == 1 && stages == 3 && ksplit == 1)
  return launch<1, 2, 1, 3, 1, false, false, 3, false, true>((int)grid, wq, wsf, gs, x, w, out, st, nullptr, nullptr, 0,
                               reinterpret_cast<const float*>(w1p.data_ptr()), (float)eps, yz.data_ptr<float>());
 // the configurations the Python dispatch asks for (_experts / _moe_tiles): 1 token (above), 2 tokens (mt 2, 4 stages,
 // frag activations), and with the peer path off 3-8 (the same) and 9-24 tokens (mt 8, 3 stages)
 if (mt == 2 && (wide & 2) && ntmax == 1 && stages == 4) {
  if (mode == 1 && ksplit == 1) return launch<1, 2, 1, 4, 1, false, false, 3, true>((int)grid, wq, wsf, gs, x, w, out, st);
  if (mode == 2 && ksplit == 2) return launch<2, 2, 1, 4, 1, true, false, 3, true>((int)grid, wq, wsf, gs, x, w, out, st);
 }
 if (mode == 2 && mt == 2 && ntmax == 1 && stages == 3 && ksplit == 2) return launch<2, 2, 1, 3, 1, true>((int)grid, wq, wsf, gs, x, w, out, st);
 // ksplit 0 (w2): stream-K, equal slab range per CTA, out FP32 (routed rows zeroed), cut units atomic
 if (mode == 2 && mt == 8 && ntmax == 1 && stages == 3 && ksplit == 0) return launch<2, 8, 1, 3, 1, true>((int)grid, wq, wsf, gs, x, w, out, st);
 // w13 tail split (ws FP32 [>= grid x 4 KB], tcnt int32 [>= grid]: zero at rest)
 if (mode == 1 && mt == 8 && ntmax == 1 && stages == 3 && ksplit == 1 && ws.numel())
  return launch<1, 8, 1, 3, 1, false, true>((int)grid, wq, wsf, gs, x, w, out, st, ws.data_ptr<float>(), tcnt.data_ptr<int>());
 TORCH_CHECK(false, "bad moe_gemm config");
}
void moe_finalize(torch::Tensor y, torch::Tensor topk_w, torch::Tensor pos_of_route, torch::Tensor pw, double eps,
         torch::Tensor out, torch::Tensor zc) {
 auto st = c10::cuda::getCurrentCUDAStream();
 int* zp = zc.numel() >= 32 ? zc.data_ptr<int>() : nullptr;
 const int T = out.size(0);
 int sms = 0;
 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
 // FIN2: one CTA (512 thr) per token up to the SM count, else ceil(T / SMs) tokens per CTA
 const int per = (T + sms - 1) / sms, grid = (T + per - 1) / per;
 // FIN4: from T > SMs / 2 one-token CTAs (local slots only) at 2 per SM fill every SM in one wave; below, FIN2's
 // multi-token CTAs
 if (FIN4 && 2 * T > sms) {
  if (y.scalar_type() == at::kFloat)
   launch_pdl(moe2::moe_finalize4<float>, dim3(T), dim3(512), 0, st, y.data_ptr<float>(), topk_w.data_ptr<float>(),
        pos_of_route.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()), (float)eps,
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, zp);
  else
   launch_pdl(moe2::moe_finalize4<__nv_bfloat16>, dim3(T), dim3(512), 0, st, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
        topk_w.data_ptr<float>(), pos_of_route.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()),
        (float)eps, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, zp);
  return;
 }
 if (y.scalar_type() == at::kFloat)
  launch_pdl(moe2::moe_finalize<float>, dim3(grid), dim3(512), 0, st, y.data_ptr<float>(), topk_w.data_ptr<float>(),
       pos_of_route.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()), (float)eps,
       reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, zp);
 else
  launch_pdl(moe2::moe_finalize<__nv_bfloat16>, dim3(grid), dim3(512), 0, st, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
       topk_w.data_ptr<float>(), pos_of_route.data_ptr<int>(), reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()),
       (float)eps, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), T, zp);
}
// yz (non-empty): an FP32 [positions][4096] buffer whose routed rows are zeroed (split-K w2 output)
void pre_expert_norm(torch::Tensor x, torch::Tensor w1p, double eps, torch::Tensor pos_of_route, torch::Tensor out,
          int64_t rp8, torch::Tensor eoff, torch::Tensor yz, int64_t et) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const int T = x.size(0);
 // CTAs per token: largest power of 2 <= 8 with T * nsub <= half the SMs (spreads the slots' writes and w2 zeroing;
 // each CTA recomputes the norm from L2)
 int sms = 0;
 cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
 const bool p8_r3 = (rp8 == -3 && yz.numel() != 0);
 int nsub = 1;
 while (nsub < (p8_r3 ? 32 : 8) && T * nsub <= (p8_r3 ? sms : sms / 2)) nsub *= 2;
 if (x.scalar_type() == at::kBFloat16) {
  auto pk = (rp8 == -3 && yz.numel() == 0) ? moe2::pre_expert_norm<true, __nv_bfloat16> : moe2::pre_expert_norm<false, __nv_bfloat16>;
  launch_pdl(pk, dim3(T * nsub), dim3(512), 0, st, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), (int)x.stride(0), w1p.data_ptr<float>(),
             (float)eps, pos_of_route.numel() ? pos_of_route.data_ptr<int>() : nullptr,
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)rp8, eoff.numel() ? eoff.data_ptr<int>() : nullptr,
             yz.numel() ? yz.data_ptr<float>() : nullptr, nsub, (int)et);
 } else {
  auto pk = (rp8 == -3 && yz.numel() == 0) ? moe2::pre_expert_norm<true, float> : moe2::pre_expert_norm<false, float>;
  launch_pdl(pk, dim3(T * nsub), dim3(512), 0, st, x.data_ptr<float>(), (int)x.stride(0), w1p.data_ptr<float>(),
             (float)eps, pos_of_route.numel() ? pos_of_route.data_ptr<int>() : nullptr,
             reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (int)rp8, eoff.numel() ? eoff.data_ptr<int>() : nullptr,
             yz.numel() ? yz.data_ptr<float>() : nullptr, nsub, (int)et);
 }
}
template <int NMAX, int S>
static void launch_moe3(int sms, moe3::Args a, Work w, int* done, cudaStream_t st) {
 constexpr int smem = S * moe3::Lay<NMAX>::STAGE + 2 * S * 8;
 auto kern = moe3::moe3_fused<NMAX, S>;
 static int resident = 0; // w2 tiles wait on w13 tiles: all co-resident
 if (!resident) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kern, 384, smem);
  TORCH_CHECK(resident >= 1, "moe3_fused does not fit on an SM");
 }
 launch_pdl(kern, dim3(resident * sms), dim3(384), smem, st, a, w, done);
}
// Both expert GEMMs with wgmma; w13 / w2 interleaved MT=8 packing; pairs <= nmax tokens; x / inter core-matrix layout
// (rp8, cm_off); done: zeroed int32 [>= pairs].
void moe3_fused(int64_t nmax, int64_t sms, torch::Tensor w13, torch::Tensor w13_gs, torch::Tensor x, torch::Tensor w2,
        torch::Tensor w2_gs, torch::Tensor inter, torch::Tensor y,
        int64_t rp8, torch::Tensor pos_of_route, torch::Tensor pairs, torch::Tensor npairs, torch::Tensor done) {
 auto st = c10::cuda::getCurrentCUDAStream();
 Work w = mkwork(pos_of_route, pairs, npairs);
 moe3::Args a{w13.data_ptr<uint8_t>(), w13_gs.data_ptr<float>(), w2.data_ptr<uint8_t>(), w2_gs.data_ptr<float>(),
       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),
       reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), (int)rp8};
 int* d = done.data_ptr<int>();
 if (nmax == 64) return launch_moe3<64, 4>((int)sms, a, w, d, st);
 TORCH_CHECK(false, "bad moe3 nmax");
}
#include <cudaTypedefs.h>
static PFN_cuTensorMapEncodeTiled_v12000 get_encode_m4() {
 static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
 if (!fn) {
  cudaDriverEntryPointQueryResult q;
  void* p = nullptr;
  cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
  TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled unavailable");
  fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
 }
 return fn;
}
// moe4 (moe4.cu): moe3's tiles at 2 CTAs per SM with dynamic width-class claims; y FP32 [pos][4096]; done: zeroed
// int32 [>= ctr_off + 2] (per-item w13 counters, then the two claim counters at ctr_off)
// RTN: routing + norm for the moe4 path (see fused::route_norm_cap)
void route_norm_cap(torch::Tensor pr, int64_t col0, torch::Tensor bias, double mult, double eps, torch::Tensor local_start,
           torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor pos_of_route, torch::Tensor ecnt,
           torch::Tensor done, int64_t cap, torch::Tensor w1p, double neps, torch::Tensor xout, int64_t rp8,
           torch::Tensor pr_rt) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const int T = pr.size(0);
 if (pr.scalar_type() == at::kBFloat16) {
  launch_pdl(fused::route_norm_cap<__nv_bfloat16>, dim3(T), dim3(512), 0, st,
        reinterpret_cast<const __nv_bfloat16*>(pr.data_ptr()), (int)pr.stride(0),
        pr_rt.data_ptr<float>(), (int)pr_rt.stride(0), (int)col0,
        bias.data_ptr<float>(), (float)mult, (float)eps, T, local_start.data_ptr<int>(), topk_ids.data_ptr<int>(),
        topk_w.data_ptr<float>(), pos_of_route.data_ptr<int>(), ecnt.data_ptr<int>(), done.data_ptr<int>(),
        (int)done.numel(), (int)cap, w1p.data_ptr<float>(), (float)neps,
        reinterpret_cast<__nv_bfloat16*>(xout.data_ptr()), (int)rp8);
 } else {
  launch_pdl(fused::route_norm_cap<float>, dim3(T), dim3(512), 0, st,
        pr.data_ptr<float>(), (int)pr.stride(0), (const float*)nullptr, 0, (int)col0,
        bias.data_ptr<float>(), (float)mult, (float)eps, T, local_start.data_ptr<int>(), topk_ids.data_ptr<int>(),
        topk_w.data_ptr<float>(), pos_of_route.data_ptr<int>(), ecnt.data_ptr<int>(), done.data_ptr<int>(),
        (int)done.numel(), (int)cap, w1p.data_ptr<float>(), (float)neps,
        reinterpret_cast<__nv_bfloat16*>(xout.data_ptr()), (int)rp8);
 }
}
void moe4_fused_cap(int64_t sms, torch::Tensor w13, torch::Tensor w13_gs, torch::Tensor x, torch::Tensor w2,
          torch::Tensor w2_gs, torch::Tensor inter, torch::Tensor y, int64_t rp8, torch::Tensor pos_of_route,
          torch::Tensor ecnt, int64_t cap, torch::Tensor done, int64_t ctr_off, int64_t wide);
static Work g_capw; // RTN: next moe4_fused list mode
static bool g_capw_on = false;
void moe4_fused(int64_t sms, torch::Tensor w13, torch::Tensor w13_gs, torch::Tensor x, torch::Tensor w2,
        torch::Tensor w2_gs, torch::Tensor inter, torch::Tensor y, int64_t rp8, torch::Tensor pos_of_route,
        torch::Tensor pairs, torch::Tensor npairs, torch::Tensor done, int64_t ctr_off, int64_t wide) {
 constexpr int S = 4;
 constexpr int smem = S * moe4::Lay<64>::STAGE + 2 * S * 8;
 auto st = c10::cuda::getCurrentCUDAStream();
 TORCH_CHECK(y.scalar_type() == at::kFloat && done.numel() >= ctr_off + 2 && ctr_off >= 2, "moe4: bad y / done");
 Work w = mkwork(pos_of_route, pairs, npairs);
 if (g_capw_on) {
  w.cap = g_capw.cap;
  w.ecnt = g_capw.ecnt;
  g_capw_on = false;
 }
 moe3::Args a{w13.data_ptr<uint8_t>(), w13_gs.data_ptr<float>(), w2.data_ptr<uint8_t>(), w2_gs.data_ptr<float>(),
       reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()), reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()),
       nullptr, (int)rp8};
 auto kern = moe4::moe4_fused<64, S, false>;
 static int resident = 0; // w2 tiles wait on w13 tiles: all co-resident
 if (!resident) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kern, moe4::NTHREADS, smem);
  TORCH_CHECK(resident >= 1, "moe4_fused does not fit on an SM");
 }
 int* d = done.data_ptr<int>();
 if (wide) { // moe4w: + the wide-item path; its activation boxes: x / inter (bf16, k128-interleaved core-matrix layout)
  // as 4D: 256 elts (512 B), 2 halves of a k64 1 KB block, k64 half in the 2 KB group, groups; box 12 groups
  auto map4 = [&](torch::Tensor t, CUtensorMap* mp, int groups) {
   const cuuint64_t gdim[4] = {256, 2, 2, (cuuint64_t)(t.numel() / 1024)};
   const cuuint64_t gstride[3] = {512, 1024, 2048};
   const cuuint32_t box[4] = {256, 2, 1, (cuuint32_t)groups};
   const cuuint32_t es[4] = {1, 1, 1, 1};
   CUresult r = get_encode_m4()(mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 4, t.data_ptr(), gdim, gstride, box, es,
                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
   TORCH_CHECK(r == CUDA_SUCCESS, "moe4w: activation map");
  };
  CUtensorMap mp[8]; // (x, inter) per W class
  for (int c = 0; c < 4; ++c) {
   map4(x, &mp[2 * c], moe4w::cls_width(c) / 8);
   map4(inter, &mp[2 * c + 1], moe4w::cls_width(c) / 8);
  }
  auto kw = moe4::moe4_fused<64, S, true>;
  static int resw = 0;
  if (!resw) {
   cudaFuncSetAttribute(kw, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
   cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resw, kw, moe4w::NTHREADS, smem);
   TORCH_CHECK(resw >= 1, "moe4w_fused does not fit on an SM");
  }
  launch_pdl(kw, dim3(resw * (int)sms), dim3(moe4w::NTHREADS), smem, st, a, w, y.data_ptr<float>(), d, d + ctr_off,
       mp[0], mp[1], mp[2], mp[3], mp[4], mp[5], mp[6], mp[7]);
  return;
 }
 launch_pdl(kern, dim3(resident * (int)sms), dim3(moe4::NTHREADS), smem, st, a, w, y.data_ptr<float>(), d, d + ctr_off,
      moe4::NoMap{}, moe4::NoMap{}, moe4::NoMap{}, moe4::NoMap{}, moe4::NoMap{}, moe4::NoMap{}, moe4::NoMap{},
      moe4::NoMap{});
}
void moe4_fused_cap(int64_t sms, torch::Tensor w13, torch::Tensor w13_gs, torch::Tensor x, torch::Tensor w2,
          torch::Tensor w2_gs, torch::Tensor inter, torch::Tensor y, int64_t rp8, torch::Tensor pos_of_route,
          torch::Tensor ecnt, int64_t cap, torch::Tensor done, int64_t ctr_off, int64_t wide) {
 g_capw.cap = (int)cap;
 g_capw.ecnt = ecnt.data_ptr<int>();
 g_capw_on = true;
 moe4_fused(sms, w13, w13_gs, x, w2, w2_gs, inter, y, rp8, pos_of_route, ecnt, ecnt, done, ctr_off, wide);
}
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
// split lists this long use attn_combine_wide (more loads in flight; costs registers)
#define ATTN_WIDE_MIN_SPLITS 128
// q fp8 [T,16,64]; caches fp8 [pages, P, 2, 64]; out bf16 [T,16,64]; part_o/part_ml workspaces.
void attn_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
        torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, int64_t L, int64_t window,
        double softmax_scale, int64_t ns, int64_t chunk, torch::Tensor part_o, torch::Tensor part_ml,
        torch::Tensor gate, double eps, torch::Tensor out) {
 auto st = c10::cuda::getCurrentCUDAStream();
 attn::Params p;
 p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
 p.kc = reinterpret_cast<const uint8_t*>(kc.data_ptr());
 p.vc = reinterpret_cast<const uint8_t*>(vc.data_ptr());
 p.page_table = page_table.data_ptr<int>();
 p.cache_seqlens = cache_seqlens.data_ptr<int>();
 p.k_scale = k_scale.data_ptr<float>();
 p.v_scale = v_scale.data_ptr<float>();
 p.part_o = part_o.data_ptr<float>();
 p.part_ml = part_ml.data_ptr<float>();
 p.maxp = page_table.size(1);
 p.page = kc.size(1);
 p.window = (int)window;
 p.L = (int)L;
 p.ns = (int)ns;
 p.chunk = (int)chunk;
 p.scale_log2 = (float)(softmax_scale * 1.4426950408889634);
 const int B = page_table.size(0);
 const int T = q.size(0);
 constexpr int SM = attn::SMEM_BYTES;
 if (L <= 2) {
  auto k = attn::attn_fwd<1, 2, 4>;
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); init = true; }
  launch_pdl(k, dim3(B * ns), dim3(128), SM, st, p);
 } else if (L <= 8) { // verify: 8 warps, one m16 tile each
  auto k = attn::attn_fwd<1, 1, 8>;
  static bool init8 = false;
  if (!init8) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SM); init8 = true; }
  launch_pdl(k, dim3(B * ns), dim3(256), SM, st, p);
 } else {
  TORCH_CHECK(false, "attn_decode: q_len > 8");
 }
 __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 if (ns >= ATTN_WIDE_MIN_SPLITS) {
  if (gate.scalar_type() == at::kFloat)
   launch_pdl(attn::attn_combine_wide<float>, dim3(T * 16), dim3(256), 0, st, part_o.data_ptr<float>(),
        part_ml.data_ptr<float>(), v_scale.data_ptr<float>(), T, (int)L, (int)ns, gate.data_ptr<float>(),
        (int)gate.stride(0), (float)eps, o);
  else
   launch_pdl(attn::attn_combine_wide<__nv_bfloat16>, dim3(T * 16), dim3(256), 0, st, part_o.data_ptr<float>(),
        part_ml.data_ptr<float>(), v_scale.data_ptr<float>(), T, (int)L, (int)ns,
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), (int)gate.stride(0), (float)eps, o);
  return;
 }
 // warp per (token, head), <= 16 partial rows in flight (64 regs: 4 CTAs/SM); below 8 tokens the CTA-per-row merge
 // spreads the loads over more SMs
 if (ns <= 16 && T >= 8) {
  const bool f32 = gate.scalar_type() == at::kFloat;
  const void* gp = gate.data_ptr();
  const int gl = (int)gate.stride(0);
  if (f32)
   launch_pdl(attn::attn_combine_w<float, 16>, dim3(T * 2), dim3(256), 0, st, part_o.data_ptr<float>(),
        part_ml.data_ptr<float>(), v_scale.data_ptr<float>(), T, (int)L, (int)ns, (const float*)gp, gl, (float)eps, o);
  else
   launch_pdl(attn::attn_combine_w<__nv_bfloat16, 16>, dim3(T * 2), dim3(256), 0, st, part_o.data_ptr<float>(),
        part_ml.data_ptr<float>(), v_scale.data_ptr<float>(), T, (int)L, (int)ns, (const __nv_bfloat16*)gp, gl,
        (float)eps, o);
  return;
 }
 if (gate.scalar_type() == at::kFloat)
  launch_pdl(ns > 32 ? attn::attn_combine<float, 8> : attn::attn_combine<float, 4>, dim3(T * 16), dim3(256), 0, st, part_o.data_ptr<float>(), part_ml.data_ptr<float>(),
                           v_scale.data_ptr<float>(), T, (int)L, (int)ns,
                           gate.data_ptr<float>(), (int)gate.stride(0), (float)eps, o);
 else
  launch_pdl(ns > 32 ? attn::attn_combine<__nv_bfloat16, 8> : attn::attn_combine<__nv_bfloat16, 4>, dim3(T * 16), dim3(256), 0, st,
    part_o.data_ptr<float>(), part_ml.data_ptr<float>(), v_scale.data_ptr<float>(), T, (int)L, (int)ns,
    reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), (int)gate.stride(0), (float)eps, o);
}
// co-resident CTAs/SM of the split-KV attention configs (decode, small verify), queried, for the host split plan
std::vector<int64_t> attn_fwd_occupancy() {
 constexpr int SM = attn::SMEM_BYTES;
 auto k1 = attn::attn_fwd<1, 2, 4>;
 auto k8 = attn::attn_fwd<1, 1, 8>;
 cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
 cudaFuncSetAttribute(k8, cudaFuncAttributeMaxDynamicSharedMemorySize, SM);
 int n1 = 0, n8 = 0;
 cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n1, k1, 128, SM);
 cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n8, k8, 256, SM);
 return {n1, n8};
}
#define AV_NWC 4 // merge warps per (token, head)
// Merge choice by expected slots per sequence (G / B + 1): long lists 8-warp one-round-trip merge, short 4-warp.
// AV_XC: cost of a segment start in a CTA (Q reload, partial write, parity merge), in 64-key tiles
#define AV_XC 2
#define COMBINE_WIDE_MIN_SLOTS 64
// Persistent paged attention for <= 8 query rows per sequence (av::attn_vfy) + merge with the gated norm.
// part_o [2 (G + B)][L*16][64], part_ml [2 (G + B)][L*16][2], slot_info int32 [B][2]; grid G = SM count.
void attn_vfy(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
       torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, int64_t L, int64_t window,
       double softmax_scale, int64_t grid, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor slot_info,
       torch::Tensor gate, double eps, torch::Tensor out, int64_t mode) {
 auto st = c10::cuda::getCurrentCUDAStream();
 av::Params p;
 p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
 p.kc = reinterpret_cast<const uint8_t*>(kc.data_ptr());
 p.vc = reinterpret_cast<const uint8_t*>(vc.data_ptr());
 p.page_table = page_table.data_ptr<int>();
 p.cache_seqlens = cache_seqlens.data_ptr<int>();
 p.k_scale = k_scale.data_ptr<float>();
 p.part_o = part_o.data_ptr<float>();
 p.part_ml = part_ml.data_ptr<float>();
 p.slot_info = slot_info.data_ptr<int>();
 p.B = page_table.size(0);
 p.maxp = page_table.size(1);
 p.page = kc.size(1);
 p.window = (int)window;
 p.L = (int)L;
 p.scale_log2 = (float)(softmax_scale * 1.4426950408889634);
 p.xc = AV_TSPLIT ? AV_XC : 0;
 // mode bit 16: in-kernel merge (slot_info = per-sequence arrival counters, zero on entry and left zero)
 p.ikm = (mode & 16) ? 1 : 0;
 // mode bit 32: one proxy fence per tile (the caller's cost model: many tiles per CTA)
 const bool onef = (mode & 32) != 0;
 mode &= 15;
 p.gate = gate.data_ptr();
 p.gate_f32 = gate.scalar_type() == at::kFloat;
 p.gate_ld = (int)gate.stride(0);
 p.v_scale = v_scale.data_ptr<float>();
 p.eps = (float)eps;
 p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 TORCH_CHECK(L >= 1 && L <= 8 && p.B <= av::MAXB, "attn_vfy: shape");
 TORCH_CHECK(!p.ikm || (slot_info.numel() >= p.B && slot_info.scalar_type() == at::kInt), "attn_vfy: counters");
 const int T = q.size(0);
 auto k = onef ? av::attn_vfy<0, true> : av::attn_vfy<0>;
 mode = 0;
 if (onef && mode == 0) mode = 4;
 static bool init[5] = {false, false, false, false, false};
 if (!init[mode]) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, av::SMEM_BYTES); init[mode] = true; }
 launch_pdl(k, dim3(grid), dim3(av::NTHR), av::SMEM_BYTES, st, p);
 if (p.ikm) return;
 const bool wide = av::SLOTS_PER * (grid / p.B + 1) > COMBINE_WIDE_MIN_SLOTS;
 __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 const int* csl = cache_seqlens.data_ptr<int>();
 if (wide) {
  if (gate.scalar_type() == at::kFloat)
   launch_pdl(adec::combine2<float, true>, dim3(T * 16), dim3(256), 0, st, part_o.data_ptr<float>(), part_ml.data_ptr<float>(),
        csl, p.B, p.window, (int)grid, av::SLOTS_PER - 1, av::TSPLIT_UNIT, p.xc, v_scale.data_ptr<float>(), (int)L, gate.data_ptr<float>(),
        (int)gate.stride(0), (float)eps, o);
  else
   launch_pdl(adec::combine2<__nv_bfloat16, true>, dim3(T * 16), dim3(256), 0, st, part_o.data_ptr<float>(),
        part_ml.data_ptr<float>(), csl, p.B, p.window, (int)grid, av::SLOTS_PER - 1, av::TSPLIT_UNIT, p.xc, v_scale.data_ptr<float>(), (int)L,
        reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), (int)gate.stride(0), (float)eps, o);
  return;
 }
 // one warp per (token, head), slot range and gate before the wait; CH = partial rows in flight per warp
 {
  const int exp_slots = av::SLOTS_PER * (grid / p.B + 1);
  const bool f32 = gate.scalar_type() == at::kFloat;
  const void* gp = gate.data_ptr();
  const int gl = (int)gate.stride(0);
  if (exp_slots <= 16) {
   if (f32)
    launch_pdl(av::combine3<float, 16>, dim3(T * 2), dim3(256), 0, st, part_o.data_ptr<float>(), part_ml.data_ptr<float>(),
         csl, p.B, p.window, (int)grid, av::SLOTS_PER, av::TSPLIT_UNIT, p.xc, v_scale.data_ptr<float>(), (int)L, (const float*)gp, gl, (float)eps, o);
   else
    launch_pdl(av::combine3<__nv_bfloat16, 16>, dim3(T * 2), dim3(256), 0, st, part_o.data_ptr<float>(),
         part_ml.data_ptr<float>(), csl, p.B, p.window, (int)grid, av::SLOTS_PER, av::TSPLIT_UNIT, p.xc, v_scale.data_ptr<float>(), (int)L,
         (const __nv_bfloat16*)gp, gl, (float)eps, o);
  } else {
   if (f32)
    launch_pdl(av::combine3<float, 32>, dim3(T * 2), dim3(256), 0, st, part_o.data_ptr<float>(), part_ml.data_ptr<float>(),
         csl, p.B, p.window, (int)grid, av::SLOTS_PER, av::TSPLIT_UNIT, p.xc, v_scale.data_ptr<float>(), (int)L, (const float*)gp, gl, (float)eps, o);
   else
    launch_pdl(av::combine3<__nv_bfloat16, 32>, dim3(T * 2), dim3(256), 0, st, part_o.data_ptr<float>(),
         part_ml.data_ptr<float>(), csl, p.B, p.window, (int)grid, av::SLOTS_PER, av::TSPLIT_UNIT, p.xc, v_scale.data_ptr<float>(), (int)L,
         (const __nv_bfloat16*)gp, gl, (float)eps, o);
  }
  return;
 }
 if (gate.scalar_type() == at::kFloat)
  launch_pdl(av::combine<float, AV_NWC>, dim3(T * 16), dim3(AV_NWC * 32), 0, st, part_o.data_ptr<float>(), part_ml.data_ptr<float>(),
       slot_info.data_ptr<int>(), v_scale.data_ptr<float>(), (int)L, gate.data_ptr<float>(),
       (int)gate.stride(0), (float)eps, o);
 else
  launch_pdl(av::combine<__nv_bfloat16, AV_NWC>, dim3(T * 16), dim3(AV_NWC * 32), 0, st, part_o.data_ptr<float>(),
       part_ml.data_ptr<float>(), slot_info.data_ptr<int>(), v_scale.data_ptr<float>(), (int)L,
       reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()), (int)gate.stride(0), (float)eps, o);
}
// Persistent decode attention (adec::attn_dec, L <= 2) + the same merge; part_o [G + B][L*16][64], part_ml
// [G + B][L*16][2], slot_info int32 [B][2]; grid G = SM count.
void attn_dec(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
       torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, int64_t L, int64_t window,
       double softmax_scale, int64_t grid, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor slot_info,
       torch::Tensor gate, double eps, torch::Tensor out) {
 auto st = c10::cuda::getCurrentCUDAStream();
 adec::Params p;
 p.q = reinterpret_cast<const uint8_t*>(q.data_ptr());
 p.kc = reinterpret_cast<const uint8_t*>(kc.data_ptr());
 p.vc = reinterpret_cast<const uint8_t*>(vc.data_ptr());
 p.page_table = page_table.data_ptr<int>();
 p.cache_seqlens = cache_seqlens.data_ptr<int>();
 p.k_scale = k_scale.data_ptr<float>();
 p.part_o = part_o.data_ptr<float>();
 p.part_ml = part_ml.data_ptr<float>();
 p.slot_info = slot_info.data_ptr<int>();
 p.B = page_table.size(0);
 p.maxp = page_table.size(1);
 p.page = kc.size(1);
 p.window = (int)window;
 p.L = (int)L;
 p.scale_log2 = (float)(softmax_scale * 1.4426950408889634);
 TORCH_CHECK(L >= 1 && L <= 2 && p.B <= adec::MAXB, "attn_dec: shape");
 const int T = q.size(0);
 auto k = L == 1 ? adec::attn_dec<1> : adec::attn_dec<2>;
 static bool init[3] = {false, false, false};
 if (!init[L]) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, adec::SMEM_BYTES); init[L] = true; }
 launch_pdl(k, dim3(grid), dim3(adec::NTHR), adec::SMEM_BYTES, st, p);
 const bool wide = grid / p.B + 1 > COMBINE_WIDE_MIN_SLOTS;
 __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 const int* csl = cache_seqlens.data_ptr<int>();
 if (gate.scalar_type() == at::kFloat)
  launch_pdl(wide ? adec::combine2<float, true> : adec::combine2<float, false>, dim3(T * 16), dim3(wide ? 256 : 128), 0, st,
       part_o.data_ptr<float>(), part_ml.data_ptr<float>(), csl, p.B, p.window, (int)grid, 0, 1, 0,
       v_scale.data_ptr<float>(), (int)L, gate.data_ptr<float>(), (int)gate.stride(0), (float)eps, o);
 else
  launch_pdl(wide ? adec::combine2<__nv_bfloat16, true> : adec::combine2<__nv_bfloat16, false>, dim3(T * 16), dim3(wide ? 256 : 128), 0, st,
       part_o.data_ptr<float>(), part_ml.data_ptr<float>(), csl, p.B, p.window, (int)grid, 0, 1, 0,
       v_scale.data_ptr<float>(), (int)L, reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
       (int)gate.stride(0), (float)eps, o);
}
void qkv_post(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor cache_loc, torch::Tensor kc,
       torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale, double eps, torch::Tensor q8,
       torch::Tensor reset, torch::Tensor zr) {
 float4* zp = zr.numel() ? reinterpret_cast<float4*>(zr.data_ptr<float>()) : nullptr;
 const int z4 = (int)(zr.numel() / 4);
 int* rs = reset.numel() ? reset.data_ptr<int>() : nullptr;
 auto st = c10::cuda::getCurrentCUDAStream();
 const int T = qkv.size(0), ld = qkv.stride(0);
 const float* cs = cos_sin.numel() ? cos_sin.data_ptr<float>() : nullptr;
 uint8_t* k = reinterpret_cast<uint8_t*>(kc.data_ptr());
 uint8_t* v = reinterpret_cast<uint8_t*>(vc.data_ptr());
 uint8_t* q = reinterpret_cast<uint8_t*>(q8.data_ptr());
 if (qkv.scalar_type() == at::kFloat)
  launch_pdl(fused::qkv_post<float>, dim3(T), dim3(640), 0, st, qkv.data_ptr<float>(), ld, pos.data_ptr<int64_t>(), cs,
                      cache_loc.data_ptr<int64_t>(), k, v, k_scale.data_ptr<float>(),
                      v_scale.data_ptr<float>(), (float)eps, q, rs, zp, z4);
 else
  launch_pdl(fused::qkv_post<__nv_bfloat16>, dim3(T), dim3(640), 0, st, reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr()), ld,
                          pos.data_ptr<int64_t>(), cs, cache_loc.data_ptr<int64_t>(), k, v,
                          k_scale.data_ptr<float>(), v_scale.data_ptr<float>(), (float)eps, q, rs, zp, z4);
}
void route_align(torch::Tensor pr, int64_t col0, torch::Tensor bias, double mult, double eps, torch::Tensor local_start,
        int64_t chunk, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor counter, torch::Tensor done,
        torch::Tensor pos_of_route, torch::Tensor pairs, torch::Tensor npairs, torch::Tensor ecount,
        torch::Tensor eoff, torch::Tensor rwait, int64_t rneed, int64_t conv, torch::Tensor rep, torch::Tensor w1p,
        double neps, torch::Tensor xo) {
 TORCH_CHECK(done.numel() == 0 || done.numel() >= pr.size(0) * 8 + 32, "route_align: done too small");
 TORCH_CHECK(rep.numel() == 0 || (pr.size(0) <= 8 && rep.numel() >= 16 * 80), "route_align: rep");
 auto st = c10::cuda::getCurrentCUDAStream();
 const int T = pr.size(0);
 // up to 8 tokens one CTA (a warp per token, no hand-off); 17..512 tokens the cluster form below (ROUTE_CL, its
 // conditions); else two tokens per CTA (a warp each)
 const bool one = T <= 8;
 if (ROUTE_CL && pos_of_route.numel() > 0 && T > 16 && T <= 512 && rwait.numel() == 0 && conv == 0 && rep.numel() == 0) {
  const int C = std::min(16, (T + 7) / 8);
  const int tpc = (T + C - 1) / C;
  auto launch = [&](auto kern, int nw) {
   cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
   launch_pdl_cluster(kern, dim3(C), dim3(nw * 32), 0, st, C, pr.data_ptr<float>(), (int)pr.stride(0), (int)col0,
            bias.data_ptr<float>(), (float)mult, (float)eps, T, local_start.data_ptr<int>(), (int)chunk,
            topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(), done.numel() ? done.data_ptr<int>() : nullptr,
            mkwork(pos_of_route, pairs, npairs), eoff.data_ptr<int>(), tpc);
  };
  if (tpc <= 8) launch(fused::route_align_cl<8>, 8);
  else if (tpc <= 16) launch(fused::route_align_cl<16>, 16);
  else launch(fused::route_align_cl<32>, 32);
  return;
 }
 // PRA (3..8 tokens) / PRA9 (9..64 tokens, the moe_bws rows: no route lists): the pre-expert norm in this launch
 const bool nrm = xo.numel() > 0 && (one || pos_of_route.numel() == 0);
 int nsub = 1, nrt = 1;
 if (nrm) {
  TORCH_CHECK(xo.numel() == (int64_t)T * 4096 && w1p.numel() == 4096 && pr.size(1) >= 4096, "route_align: PRA shapes");
  int sms_ = 0;
  cudaDeviceGetAttribute(&sms_, cudaDevAttrMultiProcessorCount, 0);
  if (one) while (nsub < 32 && T * nsub <= sms_) nsub *= 2; // (as pre_expert_norm's sub CTAs at 3..8 tokens)
  else {
   while (nsub < 8 && T * nsub <= sms_ / 2) nsub *= 2; // (as pre_expert_norm's sub CTAs at 9..64 tokens)
   nrt = (T + 15) / 16; // 512-thread routing CTAs: a warp per token
  }
 }
 auto rk = nrm ? (one ? fused::route_align<1024, false, true> : fused::route_align<512, true, true>) : one ? fused::route_align<1024, false> : (pos_of_route.numel() == 0 ? fused::route_align<256, true> : fused::route_align<256, false>);
 launch_pdl(rk, dim3(nrm ? nrt + T * nsub : one ? 1 : (T + 1) >> 1), dim3(nrm ? 512 : one ? 32 * T : 64), 0, st, pr.data_ptr<float>(), (int)pr.stride(0), (int)col0, bias.data_ptr<float>(),
                    (float)mult, (float)eps, T, local_start.data_ptr<int>(), (int)chunk,
                    topk_ids.data_ptr<int>(), topk_w.data_ptr<float>(), counter.data_ptr<int>(),
                    done.numel() ? done.data_ptr<int>() : nullptr,
                    mkwork(pos_of_route, pairs, npairs), ecount.data_ptr<int>(),
                    eoff.numel() ? eoff.data_ptr<int>() : nullptr, rwait.numel() ? rwait.data_ptr<int>() : nullptr, (int)rneed, (int)conv,
                    rep.numel() ? rep.data_ptr<int>() : nullptr, nrm ? w1p.data_ptr<float>() : nullptr, (float)neps,
                    nrm ? reinterpret_cast<__nv_bfloat16*>(xo.data_ptr()) : nullptr, nrm ? nrt : 0, nsub);
}
#include <cudaTypedefs.h>
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
 static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
 if (!fn) {
  cudaDriverEntryPointQueryResult q;
  void* p = nullptr;
  cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
  TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled unavailable");
  fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
 }
 return fn;
}
// Router-early mode (pooler + router launch): groups of rc consecutive slabs for the last rrows rows, one extra epilogue
// each; rc = largest power of 2 <= 4 at most half a CTA's range (groups end early), one CTA per group.
// Invariant: a launch with rc > 0 adds exactly rrows / 32 x nsl to rcnt (each router slab once), the count route_align
// waits for and then resets; rc is returned so the caller passes rcnt to route_align only then.
static int router_group(int rrows, int unit_rows, int N, int nsl, int G) {
 if (rrows <= 0 || rrows % unit_rows) return 0;
 const int total = N / unit_rows * nsl, R = rrows / unit_rows * nsl, per = (total + G - 1) / G;
 int rc = 4;
 while (rc > 1 && 2 * rc > per) rc /= 2;
 return (2 * rc <= per && nsl % rc == 0 && R % rc == 0 && R / rc <= G) ? rc : 0;
}
#define DQ_CTAS_PER_SM 3
#define DQ_MAX_TOKENS 16
#define DQ_MIN_TOKENS 9
template <int NT, bool ZC = true>
static void dense_q_launch(int sms, torch::Tensor wq, torch::Tensor x, int T, int K, int N, torch::Tensor y,
             torch::Tensor zbuf, torch::Tensor zcnt, cudaStream_t st) {
 constexpr int STAGE = 13 * 1024 + 4 * NT * 8 * 128;
 const int smem = 2 * STAGE + 2 * 2 * 8 + 8 * 4 + 1024 * NT * 4 + 1024;
 auto kern = dense::dgemm_q<NT, ZC>;
 static int resident = 0;
 if (!resident) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kern, 288, smem);
  resident = std::max(1, std::min(resident, DQ_CTAS_PER_SM));
 }
 CUtensorMap map;
 // X3D: [K/64 chunks][T rows][64 cols], one box of 4 chunks per stage
 const cuuint64_t gdim[3] = {64, (cuuint64_t)T, (cuuint64_t)(K / 64)};
 const cuuint64_t gstride[2] = {(cuuint64_t)x.stride(0) * 2, 128};
 const cuuint32_t box[3] = {64, (cuuint32_t)(NT * 8), 4};
 const cuuint32_t estride[3] = {1, 1, 1};
 CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstride, box, estride,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
 launch_pdl(kern, dim3(resident * sms), dim3(288), smem, st, wq.data_ptr<uint8_t>(), map, T, K, N, (int)y.stride(0),
      y.data_ptr<float>(), reinterpret_cast<float4*>(zbuf.data_ptr<float>()), (int)(zbuf.numel() / 4),
      zcnt.numel() ? zcnt.data_ptr<int>() : nullptr);
}
template <int NT, bool Z, bool MX = false, bool ZC = true>
static int dense_tma_launch(int sms, torch::Tensor wq, torch::Tensor x, int T, int K, int N, torch::Tensor y,
              torch::Tensor zbuf, torch::Tensor zcnt, cudaStream_t st, const uint8_t* wr = nullptr,
              int nz = 0, int rrows = 0, int* rcnt = nullptr) {
 constexpr int STAGE = (Z && !MX ? 13 * 1024 : 4 * 4096) + 4 * NT * 8 * 128;
 constexpr int S = 2; // 2-stage rings: more CTAs/SM beat deeper rings
 const int smem = S * STAGE + 2 * S * 8 + (3 * 2 * NT * 4 * 32 + NT * 8 * 33) * 4 + 1024;
 auto kern = dense::dgemm_tma<NT, S, Z, MX, false, ZC>;
 static int resident = 0;
 if (!resident) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kern, 160, smem);
  if (resident < 1) resident = 1;
 }
 CUtensorMap map;
 // X3D: [K/64 chunks][T rows][64 cols], one box of 4 chunks per stage
 const cuuint64_t gdim[3] = {64, (cuuint64_t)T, (cuuint64_t)(K / 64)};
 const cuuint64_t gstride[2] = {(cuuint64_t)x.stride(0) * 2, 128};
 const cuuint32_t box[3] = {64, (cuuint32_t)(NT * 8), 4};
 const cuuint32_t estride[3] = {1, 1, 1};
 CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstride, box, estride,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
 const int rc = rcnt ? router_group(rrows, 32, N, K >> 8, resident * sms) : 0;
 launch_pdl(kern, dim3(resident * sms), dim3(160), smem, st, wq.data_ptr<uint8_t>(), map, T, K, N, (int)y.stride(0),
      y.data_ptr<float>(), zbuf.numel() ? reinterpret_cast<float4*>(zbuf.data_ptr<float>()) : nullptr,
      (int)(zbuf.numel() / 4), (zbuf.numel() && zcnt.numel()) ? zcnt.data_ptr<int>() : nullptr, wr, nz,
      (N - rrows) / 32 * (K >> 8), rc, rcnt, (const float*)nullptr, (const int*)nullptr,
      (const __nv_bfloat16*)nullptr, (float*)nullptr, y.size(0) * 2 == T ? T / 2 : 0);
 return rc;
}
template <int NT, int S, bool Z, bool MX = false>
static int dense_wg_launch(int sms, torch::Tensor wq, torch::Tensor x, int T, int K, int N, torch::Tensor y,
              torch::Tensor zbuf, torch::Tensor zcnt, cudaStream_t st, const uint8_t* wr = nullptr,
              int nz = 0, int rrows = 0, int* rcnt = nullptr) {
 using C = dense::WgCfg<NT, Z, MX>;
 const int smem = C::smem(S);
 auto kern = dense::dgemm_wg<NT, S, Z, MX>;
 static int resident = 0;
 if (!resident) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kern, 160, smem);
  if (resident < 1) resident = 1;
 }
 CUtensorMap map;
 // X3D: [K/64 chunks][T rows][64 cols], one box of 4 chunks per stage
 const cuuint64_t gdim[3] = {64, (cuuint64_t)T, (cuuint64_t)(K / 64)};
 const cuuint64_t gstride[2] = {(cuuint64_t)x.stride(0) * 2, 128};
 const cuuint32_t box[3] = {64, (cuuint32_t)(NT * 8), 4};
 const cuuint32_t estride[3] = {1, 1, 1};
 CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstride, box, estride,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
 const int rc = rcnt ? router_group(rrows, 64, N, K >> 8, resident * sms) : 0;
 launch_pdl(kern, dim3(resident * sms), dim3(160), smem, st, wq.data_ptr<uint8_t>(), map, T, K, N, (int)y.stride(0),
      y.data_ptr<float>(), zbuf.numel() ? reinterpret_cast<float4*>(zbuf.data_ptr<float>()) : nullptr,
      (int)(zbuf.numel() / 4), (zbuf.numel() && zcnt.numel()) ? zcnt.data_ptr<int>() : nullptr, wr, nz,
      (N - rrows) / 64 * (K >> 8), rc, rcnt);
 return rc;
}
template <int NT, int S, bool Z>
static void dense_wg2_launch(int sms, torch::Tensor wq, torch::Tensor x, int T, int K, int N, torch::Tensor y,
              torch::Tensor zbuf, torch::Tensor zcnt, cudaStream_t st) {
 using C = dense::Wg2Cfg<NT, Z>;
 const int smem = C::smem(S);
 auto kern = dense::dgemm_wg2<NT, S, Z>;
 static bool init = false;
 if (!init) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  init = true;
 }
 CUtensorMap map;
 // X3D: [K/64 chunks][T rows][64 cols], one box of 2 chunks per stage
 const cuuint64_t gdim[3] = {64, (cuuint64_t)T, (cuuint64_t)(K / 64)};
 const cuuint64_t gstride[2] = {(cuuint64_t)x.stride(0) * 2, 128};
 const cuuint32_t box[3] = {64, (cuuint32_t)(NT * 8), 2};
 const cuuint32_t estride[3] = {1, 1, 1};
 CUresult r = get_encode()(&map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), gdim, gstride, box, estride,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "tensor map encode failed");
 launch_pdl(kern, dim3(sms), dim3(288), smem, st, wq.data_ptr<uint8_t>(), map, T, K, N, (int)y.stride(0),
      y.data_ptr<float>(), zbuf.numel() ? reinterpret_cast<float4*>(zbuf.data_ptr<float>()) : nullptr,
      (int)(zbuf.numel() / 4), (zbuf.numel() && zcnt.numel()) ? zcnt.data_ptr<int>() : nullptr);
}
// as dense_gemm, activations by 2D TMA (x row stride % 8 == 0); a non-empty zbuf (contiguous FP32, holding y) is
// zeroed by this launch first (zcnt: int32 at 0, reset by the next kernel); z: wq 12-bit (ZSLAB per slab), else packed
// BF16. rrows > 0 with rcnt (int32 [1], zero at rest, reset by route_align): router-early mode; returns 1 if on.
int64_t dense_gemm_tma(torch::Tensor wq, torch::Tensor x, int64_t N, int64_t sms, torch::Tensor y, torch::Tensor zbuf,
          torch::Tensor zcnt, bool z, torch::Tensor wr, int64_t nz, int64_t rrows, torch::Tensor rcnt) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const bool lean = ((rrows >> 30) & 1) != 0 && zcnt.numel() == 0; // LQ: no zeroing / counter paths needed
 const bool qxf = ((rrows >> 29) & 1) != 0 && lean && zbuf.numel() > 0; // QXF: x boxes with the paced stages
 rrows &= (1 << 29) - 1;
 const int T = x.size(0), K = x.size(1);
 TORCH_CHECK(zbuf.numel() % 4 == 0 && (zbuf.numel() == 0 || zbuf.is_contiguous()), "dense_gemm_tma zbuf");
 TORCH_CHECK(T <= 96 && K % 256 == 0 && N % 32 == 0 && y.stride(1) == 1 && x.stride(1) == 1, "dense_gemm_tma shape");
 const int nt = (T + 7) / 8;
 TORCH_CHECK(y.size(0) == T || (y.size(0) * 2 == T && nt <= 2 && rrows > 0 && !(z && wr.numel() > 0 && nz < N / 32 && T > 16)),
       "dense_gemm_tma: H3 2T-row input only on the dgemm_tma path");
 // mixed: a 12-bit weight streams its escape-heavy units (>= nz) raw from wr. Up to 16 tokens (mma.sync) all-12-bit is
 // cheaper (-0.3..-1.8 us per step); from 17 tokens (wgmma) the escape passes form the stream-K tail: mixed.
 const bool mx = z && wr.numel() > 0 && nz < N / 32 && T > 16;
 const uint8_t* wrp = mx ? wr.data_ptr<uint8_t>() : nullptr;
 // T > 16: mma.sync consumers are issue-bound (2 x NT x 4 mma.sync + NT ldmatrix per k16 per warp): dgemm_wg (32 tokens
 // -3.3..-4.7 us per step, 16 +1.2..+2.0). T > 64: the activation tile outweighs a 64-row stage: dgemm_wg2 shares it over
 // 128 rows (72 tokens -2.3..-3.5 us vs cuBLAS, 96 neutral vs dg5).
 if (z && !mx && zbuf.numel() > 0 && rrows <= 0 && T >= DQ_MIN_TOKENS && T <= DQ_MAX_TOKENS) { // first GEMM: dgemm_q
  (zcnt.numel() ? dense_q_launch<2, true> : dense_q_launch<2, false>)((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st); // DQL
  return 0;
 }
 if (nt > 8 && N % 128 == 0) {
  (z ? dense_wg2_launch<12, 3, true> : dense_wg2_launch<12, 3, false>)((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st);
  return 0;
 }
 int* rc = rcnt.numel() ? rcnt.data_ptr<int>() : nullptr;
 const int rr = (int)rrows;
 if (nt >= 3 && N % 64 == 0) {
  if (nt <= 4 && mx) return dense_wg_launch<4, 2, true, true>((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st, wrp, (int)nz & ~1, rr, rc) > 0;
  else if (nt <= 4) return (z ? dense_wg_launch<4, 2, true> : dense_wg_launch<4, 2, false>)((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st, nullptr, 0, rr, rc) > 0;
  else if (nt <= 6) (z ? dense_wg_launch<6, 2, true> : dense_wg_launch<6, 2, false>)((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st, nullptr, 0, 0, nullptr);
  else (z ? dense_wg_launch<8, 2, true> : dense_wg_launch<8, 2, false>)((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st, nullptr, 0, 0, nullptr);
  return 0;
 }
 if (nt == 2 && mx) return dense_tma_launch<2, true, true>((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st, wrp, (int)nz, rr, rc) > 0;
 else if (nt == 1) return (z ? (lean ? dense_tma_launch<1, true, false, false> : dense_tma_launch<1, true>) : dense_tma_launch<1, false>)((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st, nullptr, qxf ? 1 : 0, rr, rc) > 0;
 else if (nt == 2) return (z ? dense_tma_launch<2, true> : dense_tma_launch<2, false>)((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st, nullptr, 0, rr, rc) > 0;
 else if (nt <= 4) return (z ? dense_tma_launch<4, true> : dense_tma_launch<4, false>)((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st, nullptr, 0, rr, rc) > 0;
 else (z ? dense_tma_launch<8, true> : dense_tma_launch<8, false>)((int)sms, wq, x, T, K, (int)N, y, zbuf, zcnt, st, nullptr, 0, 0, nullptr);
 return 0;
}
template <int NT>
static void dense_fx_launch(int sms, torch::Tensor wq, torch::Tensor y, torch::Tensor pos, torch::Tensor pw, int rows, int K,
              int N, torch::Tensor u, torch::Tensor fss, cudaStream_t st) {
 constexpr int S = 2;
 constexpr int STAGE = 4 * 4096 + 4 * NT * 8 * 128;
 const int smem = S * STAGE + 2 * S * 8 + (3 * 2 * NT * 4 * 32 + NT * 8 * 33) * 4 + 1024;
 auto kern = dense::dgemm_tma<NT, S, false, false, true>;
 static int resident = 0;
 if (!resident) {
  cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, kern, 160, smem);
  if (resident < 1) resident = 1;
 }
 CUtensorMap map;
 memset(&map, 0, sizeof(map));
 launch_pdl(kern, dim3(resident * sms), dim3(160), smem, st, wq.data_ptr<uint8_t>(), map, rows, K, N, (int)u.stride(0),
      u.data_ptr<float>(), (float4*)nullptr, 0, (int*)nullptr, (const uint8_t*)nullptr, 0, N / 32 * (K >> 8), 0,
      (int*)nullptr, (const float*)y.data_ptr<float>(), (const int*)pos.data_ptr<int>(),
      reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()), fss.data_ptr<float>(), 0);
}
// Unpooler with the expert finalize folded in (dgemm_tma FX), <= 8 tokens: u[token * 8 + slot][N] (FP32, zeroed) +=
// bf16(y[pos] * pw) . W^T for local slots (other rows unwritten); fss (zeroed) += the rows' sums of squares. Token
// tiles: rows (8 per token) rounded up to a power of 2.
void dense_gemm_fx(torch::Tensor wq, torch::Tensor y, torch::Tensor pos, torch::Tensor pw, int64_t N, int64_t sms,
         torch::Tensor u, torch::Tensor fss) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const int K = y.size(1), rows = pos.numel();
 TORCH_CHECK(rows % 8 == 0 && rows <= 64 && u.size(0) == rows && fss.numel() == rows && K % 256 == 0 && N % 32 == 0 &&
       u.stride(1) == 1 && y.scalar_type() == at::kFloat && y.is_contiguous(), "dense_gemm_fx shape");
 const int nt = rows / 8;
 if (nt == 1) dense_fx_launch<1>((int)sms, wq, y, pos, pw, rows, K, (int)N, u, fss, st);
 else if (nt == 2) dense_fx_launch<2>((int)sms, wq, y, pos, pw, rows, K, (int)N, u, fss, st);
 else if (nt <= 4) dense_fx_launch<4>((int)sms, wq, y, pos, pw, rows, K, (int)N, u, fss, st);
 else dense_fx_launch<8>((int)sms, wq, y, pos, pw, rows, K, (int)N, u, fss, st);
}
// dg5: y = x . W^T (W BF16 [N][K] row-major) for more tokens than the stream-K GEMM. Cost model (tile config, cluster
// k-split C): CTA time = k64 chunks x stage bytes / ingest rate (S x stage / ~2.5 us per-stage latency, <= ~100 GB/s)
// x rounds of co-resident clusters, + ~1 us DSMEM reduction when C > 1.
template <int BN, int S, bool OF32, int NW, int C, bool AL>
static int dg5_clusters(int sms) {
 constexpr int smem = dg5::smem_bytes<BN, S, NW, C, AL>();
 static int ncl = -1;
 if (ncl < 0) {
  auto kern = dg5::dg5_gemm<BN, S, OF32, NW, C, AL>;
  ncl = 0;
  if (smem <= 227 * 1024) {
   cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
   if (C > 8) cudaFuncSetAttribute(kern, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
   cudaLaunchConfig_t cfg = {};
   cudaLaunchAttribute attr[1];
   attr[0].id = cudaLaunchAttributeClusterDimension;
   attr[0].val.clusterDim.x = C;
   attr[0].val.clusterDim.y = 1;
   attr[0].val.clusterDim.z = 1;
   cfg.attrs = attr;
   cfg.numAttrs = 1;
   cfg.blockDim = dim3(NW * 128 + 32);
   cfg.dynamicSmemBytes = smem;
   cfg.gridDim = dim3(sms / C * C);
   if (cudaOccupancyMaxActiveClusters(&ncl, kern, &cfg) != cudaSuccess) ncl = 0;
   cudaGetLastError();
  }
 }
 return ncl;
}
template <int BN, int S, bool OF32, int NW, int C, bool AL>
static void dg5_launch(int ncl, int ntiles, dg5::Args a, const CUtensorMap& wmap, const CUtensorMap& xmap, const CUtensorMap& omap, cudaStream_t st) {
 launch_pdl_cluster(dg5::dg5_gemm<BN, S, OF32, NW, C, AL>, dim3(std::min(ncl, ntiles) * C), dim3(NW * 128 + 32),
          dg5::smem_bytes<BN, S, NW, C, AL>(), st, C, a, wmap, xmap, omap);
}
struct Dg5Choice { int cfg = -1, csz = 1, ncl = 1; double cost = 1e30; };
// tile configurations (BN tokens, S stages, NW 64-row warpgroup tiles, CK: cluster k-splits 1..4 or 1 only); the 256-token
// tile reads each weight tile once for 129..256 tokens (o)
#define DG5_CFGS(X) X(0, 128, 8, 1, false, 4) X(1, 128, 5, 2, false, 4) X(2, 256, 5, 1, false, 1)
#define DG5_CK1(X, id, BN, S, NW, AL)
#define DG5_CK4(X, id, BN, S, NW, AL) X(id, BN, S, NW, AL, 2) X(id, BN, S, NW, AL, 3) X(id, BN, S, NW, AL, 4)
#define DG5_CS(X, id, BN, S, NW, AL, CK) X(id, BN, S, NW, AL, 1) DG5_CK##CK(X, id, BN, S, NW, AL)
void dg5_gemm(torch::Tensor w, torch::Tensor x, int64_t N, int64_t sms, torch::Tensor y) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const int T = x.size(0), K = x.size(1);
 TORCH_CHECK(w.size(0) == N && w.size(1) == K && w.stride(1) == 1 && (w.stride(0) * 2) % 16 == 0 && K % 64 == 0 &&
         N % 128 == 0 && x.stride(1) == 1 && (x.stride(0) * 2) % 16 == 0 && y.stride(1) == 1,
       "dg5: shape");
 const bool f32 = y.scalar_type() == at::kFloat;
 const int kc = K / 64;
 Dg5Choice best;
// per configuration: rounds of tiles x K chunks per cluster rank x stage bytes / the ring's rate (S stages per ~2.5-us
// DRAM round trip, capped at 100 GB/s per CTA), + 1 us for a cluster's DSMEM reduce
#define DG5_COST(id, BN, S, NW, AL, C)                                                                                  \
  if (C <= kc) {                                                                                                   \
    const int ncl = f32 ? dg5_clusters<BN, S, true, NW, C, AL>((int)sms) : dg5_clusters<BN, S, false, NW, C, AL>((int)sms); \
    const int ntiles = (int)N / (64 * NW) * ((T + BN - 1) / BN);                                                   \
    if (ncl > 0 && (!AL || ntiles <= ncl)) {                                                                       \
      const double stage = NW * 8192.0 + BN * 128.0;                                                               \
      const double rate = std::min(S * stage / 2.5e-6, 100e9);                                                     \
      const double cost = (double)((ntiles + ncl - 1) / ncl) * ((kc + C - 1) / C) * stage / rate + (C > 1 ? 1e-6 : 0.0); \
      if (cost < best.cost) best.cost = cost, best.cfg = id, best.csz = C, best.ncl = ncl;                           \
    }                                                                                                              \
  }
#define DG5_COST_CFG(id, BN, S, NW, AL, CK) DG5_CS(DG5_COST, id, BN, S, NW, AL, CK)
 DG5_CFGS(DG5_COST_CFG)
 TORCH_CHECK(best.cfg >= 0, "dg5: no configuration fits");
 const bool use_omap = !f32 && best.csz == 1 && ((uintptr_t)y.data_ptr() % 16 == 0) && ((y.stride(0) * 2) % 16 == 0);
 dg5::Args a{T, K, (int)N, y.data_ptr(), (int)y.stride(0), use_omap ? 1 : 0};
 int bn = 128, nw = 1;
#define DG5_DIMS(id, BN, S, NW, AL, CK) if (best.cfg == id) bn = BN, nw = NW;
 DG5_CFGS(DG5_DIMS)
 CUtensorMap wmap, xmap, omap = {};
 if (use_omap) {
  const cuuint64_t gdim[2] = {(cuuint64_t)N, (cuuint64_t)T};
  const cuuint64_t gstride[1] = {(cuuint64_t)y.stride(0) * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)bn};
  const cuuint32_t estride[2] = {1, 1};
  CUresult r = get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, y.data_ptr(), gdim, gstride, box, estride,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "dg5: output tensor map");
 }
 {
  const cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)N};
  const cuuint64_t gstride[1] = {(cuuint64_t)w.stride(0) * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)(64 * nw)};
  const cuuint32_t estride[2] = {1, 1};
  CUresult r = get_encode()(&wmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, w.data_ptr(), gdim, gstride, box, estride,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "dg5: weight tensor map");
 }
 {
  const cuuint64_t gdim[2] = {(cuuint64_t)K, (cuuint64_t)T};
  const cuuint64_t gstride[1] = {(cuuint64_t)x.stride(0) * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)bn};
  const cuuint32_t estride[2] = {1, 1};
  CUresult r = get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), gdim, gstride, box, estride,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "dg5: activation tensor map");
 }
 const int ntiles = (int)N / (64 * nw) * ((T + bn - 1) / bn);
#define DG5_GO(id, BN, S, NW, AL, C)                                                                         \
  if (best.cfg == id && best.csz == C) {                                                                   \
    if (f32) dg5_launch<BN, S, true, NW, C, AL>(best.ncl, ntiles, a, wmap, xmap, omap, st);                  \
    else dg5_launch<BN, S, false, NW, C, AL>(best.ncl, ntiles, a, wmap, xmap, omap, st);                     \
  }
#define DG5_GO_CFG(id, BN, S, NW, AL, CK) DG5_CS(DG5_GO, id, BN, S, NW, AL, CK)
 DG5_CFGS(DG5_GO_CFG)
}
// BND_WIDE_CLUSTERS: clusters up to the SM count at 9-66 tokens (16 tokens: -1.4 / -2.1 us); safe since dgemm_tma's stage
// release depends on the stage's loads (else a stage-ring WAR in the o GEMM).
#define BND_WIDE_CLUSTERS 1
#define BND_MAXC 8
struct BndZ { // FZ zeroing hooks (all null / 0: off)
 float* zb = nullptr;
 float* fssz = nullptr;
 float4* zr1 = nullptr;
 int zr1n = 0;
 float4* zr2 = nullptr;
 int zr2n = 0;
 __nv_bfloat16* olo = nullptr; // H3 low rows (attention boundary at <= 8 tokens)
};
static BndZ make_bndz(torch::Tensor zb, torch::Tensor fss, torch::Tensor zr1, torch::Tensor zr2) {
 BndZ z;
 TORCH_CHECK(zr1.numel() % 4 == 0 && zr2.numel() % 4 == 0 && zb.scalar_type() == at::kFloat, "FZ regions");
 z.zb = zb.data_ptr<float>();
 z.fssz = fss.numel() ? fss.data_ptr<float>() : nullptr;
 z.zr1 = zr1.numel() ? reinterpret_cast<float4*>(zr1.data_ptr<float>()) : nullptr;
 z.zr1n = (int)(zr1.numel() / 4);
 z.zr2 = zr2.numel() ? reinterpret_cast<float4*>(zr2.data_ptr<float>()) : nullptr;
 z.zr2n = (int)(zr2.numel() / 4);
 return z;
}
template <typename TB, int TPB, int C>
static void boundary_launch(const TB* branch, int bld, int bcols, const float* iw, torch::Tensor stream,
              torch::Tensor alpha, torch::Tensor beta, double post_eps, torch::Tensor out_w1p,
              double pre_eps, torch::Tensor stream_out, __nv_bfloat16* o, cudaStream_t st, BndZ z = BndZ{}) {
 const int T = stream.size(0);
 auto kern = boundary::residual_boundary<TB, TPB, C>;
 if constexpr (TPB == 1 && C >= 2) {
  // BTE: the attention boundary (no FFN-boundary zeroing hooks) in cluster form (C >= 2 CTAs per token, chosen by
  // boundary_dispatch only while C x T <= SMs: at most one CTA per SM) triggers the pooler at entry, so the pooler's CTAs
  // land during this kernel's wait (measured -0.66 us per 1-token step, -0.26 / -0.48 us per 16- / 32-token step); max
  // carveout so a big pooler CTA fits beside it
  if (z.zb == nullptr) {
   kern = boundary::residual_boundary<TB, TPB, C, false, true>;
   static bool cv = false;
   if (!cv) { cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100); cv = true; }
  }
 }
 launch_pdl_cluster(kern, dim3((T + TPB - 1) / TPB * C), dim3(1024 / C), 0, st, C,
          branch, bld, bcols, iw, stream.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(),
          (float)post_eps, out_w1p.data_ptr<float>(), (float)pre_eps, T, stream_out.data_ptr<float>(), o,
          (const float*)nullptr, (const float*)nullptr, (const float*)nullptr, (const int*)nullptr, 0.f,
          z.zb, z.fssz, z.zr1, z.zr1n, z.zr2, z.zr2n, z.olo);
}
template <typename TB>
static void boundary_dispatch(const TB* branch, int bld, int bcols, const float* iw, torch::Tensor stream,
               torch::Tensor alpha, torch::Tensor beta, double post_eps, torch::Tensor out_w1p,
               double pre_eps, torch::Tensor stream_out, __nv_bfloat16* o, int64_t sms, cudaStream_t st,
               BndZ z = BndZ{}) {
 // Few tokens: one token per cluster of C CTAs (C SMs share its ingest): C = 8 while the grid takes <= half the SMs (the
 // next GEMM starts on the rest; 1-8 tokens -1.4..-1.9 us per step vs C = 1), else the largest C in {4, 2} fitting once.
 // Else C = 1, TPB minimizing the busiest SM's ingest ceil(CTAs / SMs) x (16 B + TPB x ~12 B per column).
 const int T = stream.size(0);
 int tpb = 1, cl = 1;
 if (2 * BND_MAXC * T <= sms) {
  cl = BND_MAXC;
 } else if (BND_MAXC * T <= (z.zb != nullptr ? 2 * sms : sms)) { // BC8: the FFN boundary (FZ, last in the step) keeps C = 8 at 2 CTAs / SM
  cl = BND_MAXC;
 } else if (4 * T <= sms) {
  cl = 4;
 } else if (2 * T <= sms) {
  cl = 2;
 } else {
  double best = 1e30;
  for (int t = 1; t <= 4; t *= 2) {
   const int ctas = (T + t - 1) / t;
   const double c = (double)((ctas + sms - 1) / sms) * (16.0 + 12.0 * t);
   if (c < best - 1e-9) {
    best = c;
    tpb = t;
   }
  }
 }
 if (cl == BND_MAXC) boundary_launch<TB, 1, BND_MAXC>(branch, bld, bcols, iw, stream, alpha, beta, post_eps, out_w1p, pre_eps, stream_out, o, st, z);
 else if (cl == 4) boundary_launch<TB, 1, 4>(branch, bld, bcols, iw, stream, alpha, beta, post_eps, out_w1p, pre_eps, stream_out, o, st, z);
 else if (cl == 2) boundary_launch<TB, 1, 2>(branch, bld, bcols, iw, stream, alpha, beta, post_eps, out_w1p, pre_eps, stream_out, o, st, z);
 else if (tpb == 1) boundary_launch<TB, 1, 1>(branch, bld, bcols, iw, stream, alpha, beta, post_eps, out_w1p, pre_eps, stream_out, o, st, z);
 else if (tpb == 2) boundary_launch<TB, 2, 1>(branch, bld, bcols, iw, stream, alpha, beta, post_eps, out_w1p, pre_eps, stream_out, o, st, z);
 else boundary_launch<TB, 4, 1>(branch, bld, bcols, iw, stream, alpha, beta, post_eps, out_w1p, pre_eps, stream_out, o, st, z);
}
void residual_boundary(torch::Tensor branch, int64_t bcols, torch::Tensor in_w1p, torch::Tensor stream,
           torch::Tensor alpha, torch::Tensor beta, double post_eps, torch::Tensor out_w1p, double pre_eps,
           torch::Tensor stream_out, torch::Tensor out, int64_t sms) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const float* iw = in_w1p.numel() ? in_w1p.data_ptr<float>() : nullptr;
 __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 BndZ z; // out with 2T rows: rows T..2T-1 get the low parts (H3)
 if (out.size(0) == 2 * stream.size(0)) z.olo = o + (size_t)stream.size(0) * out.size(1);
 if (branch.scalar_type() == at::kFloat)
  boundary_dispatch<float>(branch.data_ptr<float>(), (int)branch.stride(0), (int)bcols, iw, stream, alpha, beta,
              post_eps, out_w1p, pre_eps, stream_out, o, sms, st, z);
 else
  boundary_dispatch<__nv_bfloat16>(reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()), (int)branch.stride(0),
                  (int)bcols, iw, stream, alpha, beta, post_eps, out_w1p, pre_eps, stream_out, o, sms,
                  st, z);
}
// FZ variants: the FFN boundary also restores the persistent stream-K buffer to zero: zr1 / zr2 (dead FP32 regions)
// before the wait, the branch / u / fss after reading.
void residual_boundary_z(torch::Tensor branch, int64_t bcols, torch::Tensor in_w1p, torch::Tensor stream,
            torch::Tensor alpha, torch::Tensor beta, double post_eps, torch::Tensor out_w1p, double pre_eps,
            torch::Tensor stream_out, torch::Tensor out, int64_t sms, torch::Tensor zr1, torch::Tensor zr2) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const float* iw = in_w1p.numel() ? in_w1p.data_ptr<float>() : nullptr;
 __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 TORCH_CHECK(branch.scalar_type() == at::kFloat, "residual_boundary_z: FP32 branch");
 torch::Tensor none = torch::empty({0}, branch.options());
 boundary_dispatch<float>(branch.data_ptr<float>(), (int)branch.stride(0), (int)bcols, iw, stream, alpha, beta,
             post_eps, out_w1p, pre_eps, stream_out, o, sms, st, make_bndz(branch, none, zr1, zr2));
}
void residual_boundary_fxz(torch::Tensor u, int64_t bcols, torch::Tensor fss, torch::Tensor topk_w, torch::Tensor pos,
             double fin_eps, torch::Tensor in_w1p, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta,
             double post_eps, torch::Tensor out_w1p, double pre_eps, torch::Tensor stream_out, torch::Tensor out,
             int64_t sms, torch::Tensor zr1, torch::Tensor zr2) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const int T = stream.size(0);
 TORCH_CHECK(T <= 8 && 2 * BND_MAXC * T <= sms && u.size(0) == 8 * T && u.scalar_type() == at::kFloat &&
       fss.numel() == 8 * T && topk_w.numel() == 8 * T && pos.numel() == 8 * T, "residual_boundary_fxz shape");
 const BndZ z = make_bndz(u, fss, zr1, zr2);
 launch_pdl_cluster(boundary::residual_boundary<float, 1, BND_MAXC, true>, dim3(T * BND_MAXC), dim3(1024 / BND_MAXC), 0,
          st, BND_MAXC, u.data_ptr<float>(), (int)u.stride(0), (int)bcols,
          in_w1p.numel() ? in_w1p.data_ptr<float>() : nullptr, stream.data_ptr<float>(), alpha.data_ptr<float>(),
          beta.data_ptr<float>(), (float)post_eps, out_w1p.data_ptr<float>(), (float)pre_eps, T,
          stream_out.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), u.data_ptr<float>(),
          fss.data_ptr<float>(), topk_w.data_ptr<float>(), pos.data_ptr<int>(), (float)fin_eps,
          z.zb, z.fssz, z.zr1, z.zr1n, z.zr2, z.zr2n, z.olo);
}
// bnd_rc launches (C = 1): mode 1 = attention boundary writing r1 (no stream1), mode 2 = FFN boundary recomputing stream1
template <typename TB, typename TA, int MODE>
static void rc_go(int tpb, const TB* br, int bld, const float* iw, torch::Tensor stream, torch::Tensor alpha,
         torch::Tensor beta, double post_eps, torch::Tensor out_w1p, double pre_eps, float* so,
         __nv_bfloat16* o, float* r1out, const TA* a1, int a1ld, const float* al1, const float* be1,
         const float* r1in, cudaStream_t st) {
 const int T = stream.size(0);
#define RC_L(TPB)                                                                                                   \
  launch_pdl(boundary::bnd_rc<TB, TA, TPB, MODE>, dim3((T + TPB - 1) / TPB), dim3(1024), 0, st, br, bld, iw,        \
             stream.data_ptr<float>(), alpha.data_ptr<float>(), beta.data_ptr<float>(), (float)post_eps,            \
             out_w1p.data_ptr<float>(), (float)pre_eps, T, so, o, r1out, a1, a1ld, al1, be1, r1in)
 if (tpb == 1) RC_L(1);
 else RC_L(2);
#undef RC_L
}
void residual_boundary_rc(torch::Tensor branch, torch::Tensor in_w1p, torch::Tensor stream, torch::Tensor alpha,
             torch::Tensor beta, double post_eps, torch::Tensor out_w1p, double pre_eps,
             torch::Tensor stream_out, torch::Tensor out, torch::Tensor r1, torch::Tensor a1,
             torch::Tensor al1, torch::Tensor be1, int64_t mode, int64_t sms) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const int T = stream.size(0);
 TORCH_CHECK(branch.size(1) == boundary::H && branch.stride(1) == 1 && r1.numel() >= T, "residual_boundary_rc: shape");
 // tokens per CTA (1 or 2) by a fitted per-wave cost: waves x (a fixed part - landing, the two block reductions - of
 // ~16 + ~12 per token row the CTA streams); 2 per CTA once 1-token CTAs would need a second wave
 int tpb = 1;
 double best = 1e30;
 for (int t = 1; t <= 2; t *= 2) {
  const int ctas = (T + t - 1) / t;
  const double c = (double)((ctas + sms - 1) / sms) * (16.0 + 12.0 * t);
  if (c < best - 1e-9) best = c, tpb = t;
 }
 const float* iw = in_w1p.numel() ? in_w1p.data_ptr<float>() : nullptr;
 __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 float* so = stream_out.numel() ? stream_out.data_ptr<float>() : nullptr;
 const bool bf = branch.scalar_type() == at::kBFloat16;
 if (mode == 1) {
  if (bf)
   rc_go<__nv_bfloat16, float, 1>(tpb, reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr()), (int)branch.stride(0), iw, stream, alpha, beta,
                  post_eps, out_w1p, pre_eps, so, o, r1.data_ptr<float>(), nullptr, 0, nullptr, nullptr, nullptr, st);
  else
   rc_go<float, float, 1>(tpb, branch.data_ptr<float>(), (int)branch.stride(0), iw, stream, alpha, beta, post_eps,
              out_w1p, pre_eps, so, o, r1.data_ptr<float>(), nullptr, 0, nullptr, nullptr, nullptr, st);
 } else {
  TORCH_CHECK(a1.size(1) == boundary::H && a1.stride(1) == 1 && so != nullptr, "residual_boundary_rc: a1");
  const float* p1 = al1.data_ptr<float>();
  const float* q1 = be1.data_ptr<float>();
  const float* rr = r1.data_ptr<float>();
#define RC_M2(TB, TA, BP, AP) rc_go<TB, TA, 2>(tpb, BP, (int)branch.stride(0), iw, stream, alpha, beta, post_eps, out_w1p, \
                                                pre_eps, so, o, nullptr, AP, (int)a1.stride(0), p1, q1, rr, st)
  const bool abf = a1.scalar_type() == at::kBFloat16;
  const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(a1.data_ptr());
  const __nv_bfloat16* bb = reinterpret_cast<const __nv_bfloat16*>(branch.data_ptr());
  if (bf && abf) RC_M2(__nv_bfloat16, __nv_bfloat16, bb, ab);
  else if (bf) RC_M2(__nv_bfloat16, float, bb, a1.data_ptr<float>());
  else if (abf) RC_M2(float, __nv_bfloat16, branch.data_ptr<float>(), ab);
  else RC_M2(float, float, branch.data_ptr<float>(), a1.data_ptr<float>());
#undef RC_M2
 }
}
void norm_gate(torch::Tensor o, torch::Tensor gate, double eps, torch::Tensor out) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const int T = out.size(0);
 const __nv_bfloat16* op = reinterpret_cast<const __nv_bfloat16*>(o.data_ptr());
 __nv_bfloat16* outp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 if (gate.scalar_type() == at::kFloat)
  launch_pdl(boundary::norm_gate<float>, dim3(T), dim3(512), 0, st, op, gate.data_ptr<float>(), (int)gate.stride(0), (float)eps, outp);
 else
  launch_pdl(boundary::norm_gate<__nv_bfloat16>, dim3(T), dim3(512), 0, st, op, reinterpret_cast<const __nv_bfloat16*>(gate.data_ptr()),
                            (int)gate.stride(0), (float)eps, outp);
}
// swa: sliding-window attention in one kernel: qkv_post's work (QK RMSNorm, interleaved RoPE, E4M3 query, new FP8 cache
// rows), attention, split merge, gated per-head RMSNorm. One cluster of C CTAs per (sequence, KV head); CTA c holds its
// 1/C of the key range in smem. Before griddepcontrol.wait (step inputs only: lengths, page table, cache rows older than
// the new tokens) gathers are issued, one mbarrier per 64-key tile. After it: queries and the new K / V rows of the
// CTA's range (into its tiles and, as unique owner, the cache), QK^T (f16 mma.sync on E4M3-exact values) / online
// softmax / P.V; the C x KG partials merged through DSMEM.
namespace swa {
constexpr int HD = 64;
constexpr int TK = 64; // keys per landing tile (one mbarrier)
constexpr int RB = 64; // smem row: 64 B (one KV head), 16 B chunks XOR-swizzled by (row >> 1) & 3
constexpr int PST = 68; // partial row stride in floats: o[64] | m | l | pad
__device__ __forceinline__ uint32_t swz(int r, int c) { return r * RB + ((c ^ ((r >> 1) & 3)) << 4); }
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, bool pred) {
 const int sz = pred ? 16 : 0;
 asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
__device__ __forceinline__ void cp_arrive(uint32_t bar) {
 asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_f16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                    uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// E4M3 pair (low 16 bits) -> f16x2 (exact)
__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint32_t lo16) {
 uint32_t r;
 asm("{\n .reg .b16 t;\n cvt.u16.u32 t, %1;\n cvt.rn.f16x2.e4m3x2 %0, t;\n}" : "=r"(r) : "r"(lo16));
 return r;
}
// 4 E4M3 bytes -> 2 f16x2 (bytes 0-1, bytes 2-3)
__device__ __forceinline__ void e4m3x4_to_f16x2x2(uint32_t x, uint32_t& lo, uint32_t& hi) {
 asm("{\n .reg .b16 l, h;\n mov.b32 {l, h}, %2;\n cvt.rn.f16x2.e4m3x2 %0, l;\n cvt.rn.f16x2.e4m3x2 %1, h;\n}"
   : "=r"(lo), "=r"(hi) : "r"(x));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
 uint32_t r;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
 return r;
}
__device__ __forceinline__ uint32_t movtrans(uint32_t a) {
 uint32_t r;
 asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(a));
 return r;
}
__device__ __forceinline__ uint32_t pack_f16(float lo, float hi) {
 __half2 h = __floats2half2_rn(lo, hi);
 return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint16_t f2_to_e4m3x2(float lo, float hi) {
 uint16_t r;
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
 return r;
}
__device__ __forceinline__ uint32_t cluster_rank() {
 uint32_t r;
 asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
 return r;
}
// address of the same shared variable in CTA `rank` of the cluster
__device__ __forceinline__ uint32_t mapa(uint32_t a, uint32_t rank) {
 uint32_t r;
 asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
 return r;
}
// qkv loads issued back to back (volatile keeps every load in flight before the first use)
template <typename TI>
__device__ __forceinline__ uint32_t ld_pair_raw(const TI* p, uint32_t& hi) {
 uint32_t lo;
 if constexpr (sizeof(TI) == 4) {
  asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(lo), "=r"(hi) : "l"(p) : "memory");
 } else {
  asm volatile("ld.global.b32 %0, [%1];" : "=r"(lo) : "l"(p) : "memory");
  hi = 0;
 }
 return lo;
}
template <typename TI>
__device__ __forceinline__ float2 cvt_pair(uint32_t lo, uint32_t hi) {
 if constexpr (sizeof(TI) == 4) {
  return make_float2(__uint_as_float(lo), __uint_as_float(hi));
 } else {
  return make_float2(__uint_as_float(lo << 16), __uint_as_float(lo & 0xFFFF0000u));
 }
}
template <int N>
__device__ __forceinline__ void fence_fn(float* r) {
#pragma unroll
 for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");
}
__device__ __forceinline__ void fence_f32(float* r) { fence_fn<32>(r); }
// S[64 x 64] (+)= A[64 x 32] (E4M3, smem) B[64 x 32]^T (E4M3, smem, K-major)
__device__ __forceinline__ void wqk(float* d, uint64_t da, uint64_t db, int scale_d) {
 asm volatile(
   "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
   : "l"(da), "l"(db), "r"(scale_d));
}
// O[64 x 64] += P[64 x 16] (f16, registers) V[16 x 64] (f16, smem, MN-major)
__device__ __forceinline__ void wpv(float* d, const uint32_t* a, uint64_t desc, int scale_d) {
 asm volatile(
   "{\n.reg .pred p;\nsetp.ne.b32 p, %37, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n64k16.f32.f16.f16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1, 1;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc), "r"(scale_d));
}
__device__ __forceinline__ float f16lo(uint32_t a) {
 float r;
 asm("{\n .reg .f16 x, y;\n mov.b32 {x, y}, %1;\n cvt.f32.f16 %0, x;\n}" : "=f"(r) : "r"(a));
 return r;
}
__device__ __forceinline__ float f16hi(uint32_t a) {
 float r;
 asm("{\n .reg .f16 x, y;\n mov.b32 {x, y}, %1;\n cvt.f32.f16 %0, y;\n}" : "=f"(r) : "r"(a));
 return r;
}
// per-head RMSNorm (64 dims, lane = dims 2 lane, 2 lane + 1) and interleaved RoPE of one row; ONE copy of the arithmetic, so
// the new keys written to the cache and the ones the row owners score (NKO) are bit-identical
__device__ __forceinline__ float2 norm_rope_row(float2 x, const float* cs, int lane, float eps) {
 float ss = x.x * x.x + x.y * x.y;
#pragma unroll
 for (int s = 16; s; s >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s);
 const float rr = rsqrtf(ss * (1.f / 64.f) + eps);
 x.x *= rr;
 x.y *= rr;
 if (cs != nullptr) {
  const float c = cs[lane], sn = cs[32 + lane];
  const float e2 = x.x * c - x.y * sn, o2 = x.x * sn + x.y * c;
  x.x = e2;
  x.y = o2;
 }
 return x;
}
struct Params {
 const void* qkv; // [T][ld] (float or bf16): q 16 x 64 | k 2 x 64 | v 2 x 64 | gate 16 x 64
 int ld;
 const int64_t* pos;
 const float* cos_sin; // [positions][64] cos | sin; nullptr: no RoPE
 const int64_t* cache_loc;
 uint8_t* kc; // [rows][2][64] e4m3
 uint8_t* vc;
 const int* page_table; // [B][maxp]
 const int* cache_seqlens; // [B]
 const float* k_scale;
 const float* v_scale;
 int* reset; // the qkv GEMM's zeroing counter (nullptr: none)
 float4* zr; // step buffer part zeroed before the wait (Z0), zr4 float4s
 int zr4;
 unsigned long long* tl; // unused (nullptr)
 __nv_bfloat16* out; // [T][16 * 64]
 int maxp, page, lp, window, L, maxk; // maxk: key rows per CTA in shared memory (multiple of TK)
 float scale_log2, eps;
 int etrig; // swd: trigger the dependent at kernel entry (the swd grid fills at most half the SMs)
};
// shared memory layout (bytes) for maxk rows, L tokens, NW warps (MT row tiles): K | V tiles (after the loop: the
// warps' partials [KG][R][PST] floats) | the CTA's merged partial [R][PST] | page-table slice | E4M3 queries |
// RoPE rows | tile mbarriers
__host__ __device__ constexpr int cmax(int a, int b) { return a > b ? a : b; }
__host__ __device__ constexpr int al1k(int x) { return (x + 1023) & ~1023; }
__host__ __device__ constexpr int off_v(int maxk) { return maxk * RB; }
__host__ __device__ constexpr int off_cp(int maxk, int L, int KG) { return al1k(cmax(2 * maxk * RB, KG * L * 8 * PST * 4)); }
__host__ __device__ constexpr int off_q(int maxk, int L, int KG) { return al1k(off_cp(maxk, L, KG) + (L * 8 + 16) * PST * 4); }
__host__ __device__ constexpr int off_vf(int maxk, int L, int KG) { return al1k(off_q(maxk, L, KG) + 64 * HD); }
__host__ __device__ constexpr int off_pt(int maxk, int L, int KG, int NVF) { return off_vf(maxk, L, KG) + NVF * 8192; }
__host__ __device__ constexpr int off_cs(int maxk, int L, int KG, int NVF) { return off_pt(maxk, L, KG, NVF) + ((maxk + 4) * 4 + 127) / 128 * 128; }
__host__ __device__ constexpr int off_loc(int maxk, int L, int KG, int NVF) { return off_cs(maxk, L, KG, NVF) + L * HD * 4; }
__host__ __device__ constexpr int off_bar(int maxk, int L, int KG, int NVF) { return off_loc(maxk, L, KG, NVF) + 64; }
// (+ 1 KB: the kernel aligns the base up to 1 KB for the wgmma swizzle atoms)
__host__ __device__ constexpr int smem_bytes(int maxk, int L, int KG, int NVF) { return off_bar(maxk, L, KG, NVF) + (maxk / TK) * 8 + 8 + 1024; }
#define SWA_VALIGN 8
#define SWA_NKO 1 // decode: the step's new keys are scored by the row owners in the merge (no post-wait tile)
#define SWA_TRIG 4 // 4: decode right after the wait, verify after the query / new-row loads
// NTW: tokens (n8 tiles of 8 query heads) per warp, NG token groups; NW warps = NG x KG (KG key groups); KB: 16-key
// blocks per work item (a warp's unit of online softmax); GR: max merge rows per warp (gate prefetch registers)
// WGV: verify on wgmma (NW / 4 consumer warpgroups of all 64 query rows, KG = NW / 4 key groups), else mma.sync
template <int NTW, int NG, int NW, int KB, int GR, bool WGV, typename TI>
__global__ void __launch_bounds__(NW * 32, 1) swa_attn(Params p) {
 constexpr int KG = WGV ? NW / 4 : NW / NG;
 constexpr int NVF = WGV ? NW / 4 : 0;
 constexpr int IK = KB * 16; // keys per work item
 extern __shared__ __align__(128) uint8_t smraw[];
 uint8_t* sm = smraw + ((1024 - (smem_u32(smraw) & 1023)) & 1023);
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
 uint32_t ncl;
 asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(ncl));
 const int NC = (int)ncl;
 const int crank = (int)cluster_rank();
 const int unit = blockIdx.x / NC;
 const int b = unit >> 1, h = unit & 1;
 const int L = p.L, R = L * 8;
 const uint32_t sbase = smem_u32(sm);
 const uint32_t sk0 = sbase, sv0 = sbase + off_v(p.maxk);
 float* part = reinterpret_cast<float*>(sm); // after the loop: [KG][R][PST]
 float* cpart = reinterpret_cast<float*>(sm + off_cp(p.maxk, L, KG));
 int* spt = reinterpret_cast<int*>(sm + off_pt(p.maxk, L, KG, NVF));
 uint8_t* sq = sm + off_q(p.maxk, L, KG); // E4M3 queries [64 rows][64 B], 64 B swizzle (wgmma A operand)
 float* scs = reinterpret_cast<float*>(sm + off_cs(p.maxk, L, KG, NVF));
 uint64_t* bars = reinterpret_cast<uint64_t*>(sm + off_bar(p.maxk, L, KG, NVF));
 long long* sloc = reinterpret_cast<long long*>(sm + off_loc(p.maxk, L, KG, NVF)); // the step's cache rows (pre-wait)
 const int ntm = p.maxk / TK;
 // tile barriers: every thread's cp.async arrive (+ 1 on the decode path: the new rows' writer, or thread 0 pre-wait)
 for (int i = tid; i < ntm; i += NW * 32) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bars + i)), "r"(NW * 32 + (WGV ? 0 : 1)));
 // ---- before the wait: step inputs only
 const float ksr = ld_pref(p.k_scale), vsc = ld_pref(p.v_scale);
 const int nk = ld_pre(p.cache_seqlens + b);
 const int seq = nk - L; // first new token's position
 const int lo = p.window ? max(0, seq - p.window + 1) : 0;
 // decode (NKO): the CTAs' shared-memory ranges hold the old keys only; the L new keys go to the row owners' merge
 constexpr bool NKO = !WGV && SWA_NKO;
 const int hi = NKO ? seq : nk;
 int ch = (hi - lo + NC - 1) / NC;
 ch = WGV ? (ch + SWA_VALIGN - 1) / SWA_VALIGN * SWA_VALIGN : (ch + 15) & ~15; // (verify: SWA_VALIGN-key multiples)
 const int k0 = min(hi, lo + crank * ch), k1 = min(hi, k0 + ch);
 const int* pt = p.page_table + (size_t)b * p.maxp;
 const int pg0 = k0 >> p.lp;
 const int npg = k1 > k0 ? ((k1 - 1) >> p.lp) - pg0 + 1 : 0;
 for (int i = tid; i < npg; i += NW * 32) spt[i] = ld_pre(pt + pg0 + i);
 const bool rope = p.cos_sin != nullptr;
 if (tid >= NW * 32 - L) sloc[NW * 32 - 1 - tid] = ld_pre64(p.cache_loc + (size_t)b * L + (NW * 32 - 1 - tid));
 if (rope) {
  for (int i = tid; i < L * HD; i += NW * 32) {
   const long long pi = ld_pre64(p.pos + (size_t)b * L + (i >> 6));
   scs[i] = rope_cs(p.cos_sin, pi, i & 63);
  }
 }
 const float kinv = __fdividef(1.f, ksr), vinv = __fdividef(1.f, vsc), ksc = ksr * p.scale_log2;
 // the merge's receive barrier: rows r = crank + NC j of this CTA; every CTA of the cluster pushes its partial of them
 uint64_t* rbar = bars + ntm;
 const int nown = crank < R ? (R - crank + NC - 1) / NC : 0;
 if (tid == 0) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(rbar)));
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads(); // (also publishes the mbarrier inits)
 if (tid == 0)
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(rbar)), "r"(nown * NC * 66 * 4) : "memory");
 if (NC > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); // (waited before the first push)
 const int kold = min(k1, max(k0, seq)); // [k0, kold) old rows, [kold, k1) the step's new rows
 const int nkeys = k1 - k0;
 const int nt = (nkeys + TK - 1) / TK;
 {
  const int c = tid & 3;
  for (int ti = 0; ti < nt; ++ti) {
   for (int kk = ti * TK + (tid >> 2); kk < ti * TK + TK; kk += NW * 8) {
    const int key = k0 + kk;
    if (key >= kold && key < k1) continue; // new row: written after the wait
    const bool ok = key < kold; // rows past k1: zero-filled (P = 0 there must not meet NaN bytes)
    const int row = ok ? spt[key / p.page - pg0] * p.page + key % p.page : 0;
    const size_t go = (size_t)row * 128 + h * 64 + c * 16;
    cp_async16(sk0 + swz(kk, c), p.kc + go, ok);
    cp_async16(sv0 + swz(kk, c), p.vc + go, ok);
   }
   cp_arrive(smem_u32(bars + ti));
  }
 }
 // decode: the tiles without new rows are complete once their gathers land
 const int tnew = kold < k1 ? (kold - k0) / TK : nt, tlast = kold < k1 ? (k1 - 1 - k0) / TK : -1;
 if (!WGV && tid == 0)
  for (int ti = 0; ti < nt; ++ti)
   if (ti < tnew || ti > tlast) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bars + ti)) : "memory");
 if (p.zr4 > 0) { for (int i_ = blockIdx.x * blockDim.x + threadIdx.x; i_ < p.zr4; i_ += gridDim.x * blockDim.x) p.zr[i_] = make_float4(0.f, 0.f, 0.f, 0.f); }
 pdl_wait();
 if (SWA_TRIG == 0 || !WGV) pdl_trigger();
 if (p.reset != nullptr && blockIdx.x == 0 && tid == 0) *p.reset = 0;
 // ---- after the wait: gate rows of this warp's merge rows (prefetch), queries, new K / V rows
 const TI* qkv = reinterpret_cast<const TI*>(p.qkv);
 uint32_t gl[GR], gh[GR];
#pragma unroll
 for (int j = 0; j < GR; ++j) {
  const int r = crank + NC * (warp + NW * j);
  gl[j] = gh[j] = 0;
  if (r < R) {
   const int tok = b * L + (r >> 3), head = h * 8 + (r & 7);
   gl[j] = ld_pair_raw(qkv + (size_t)tok * p.ld + 20 * HD + head * HD + 2 * lane, gh[j]);
  }
 }
 // NKO: the owned row's query and the L new K / V rows (token j: K at column (16 + h) HD, V at (18 + h) HD)
 constexpr int NL = NKO ? 2 : 1;
 uint32_t oq[2], nkr[NL][2], nvr[NL][2];
 if constexpr (NKO) {
  const int r = crank + NC * warp; // (GR = 1 on the decode path)
  oq[0] = oq[1] = 0;
#pragma unroll
  for (int j = 0; j < NL; ++j) nkr[j][0] = nkr[j][1] = nvr[j][0] = nvr[j][1] = 0;
  if (r < R) {
   const int tok = b * L + (r >> 3), head = h * 8 + (r & 7);
   oq[0] = ld_pair_raw(qkv + (size_t)tok * p.ld + head * HD + 2 * lane, oq[1]);
#pragma unroll
   for (int j = 0; j < NL; ++j)
    if (j < L) {
     nkr[j][0] = ld_pair_raw(qkv + (size_t)(b * L + j) * p.ld + (16 + h) * HD + 2 * lane, nkr[j][1]);
     nvr[j][0] = ld_pair_raw(qkv + (size_t)(b * L + j) * p.ld + (18 + h) * HD + 2 * lane, nvr[j][1]);
    }
  }
 }
 // decode: raw query values (head g of each token, dims 16 c + 4 t ..), in the same L2 round trip as the new rows
 constexpr int NXQ = WGV ? 1 : NTW;
 float xq[NXQ][4][4];
 if constexpr (!WGV) {
  const int ng0 = warp % NG;
#pragma unroll
  for (int nt = 0; nt < NXQ; ++nt) {
   const int tk = ng0 * NTW + nt;
#pragma unroll
   for (int c = 0; c < 4; ++c) {
    const TI* src = qkv + (size_t)(b * L + (tk < L ? tk : 0)) * p.ld + (h * 8 + g) * HD + 16 * c + 4 * t;
    if constexpr (sizeof(TI) == 4) {
     const float4 v = *reinterpret_cast<const float4*>(src);
     xq[nt][c][0] = v.x, xq[nt][c][1] = v.y, xq[nt][c][2] = v.z, xq[nt][c][3] = v.w;
    } else {
     const uint2 v = *reinterpret_cast<const uint2*>(src);
     xq[nt][c][0] = __uint_as_float(v.x << 16), xq[nt][c][1] = __uint_as_float(v.x & 0xFFFF0000u);
     xq[nt][c][2] = __uint_as_float(v.y << 16), xq[nt][c][3] = __uint_as_float(v.y & 0xFFFF0000u);
    }
   }
  }
 }
 if (WGV || warp == 0) {
  // units: q rows u < R (token u >> 3, head h * 8 + (u & 7)) (verify only), then new rows K (nnew), V (nnew)
  const int nnew = NKO ? 0 : k1 - kold; // (NKO: the owner of the last token's head-0 row writes the new rows)
  const int knew0 = NKO ? seq : kold; // first new key handled here
  const int nu = R + 2 * nnew;
  const int UW = WGV ? NW : 1;
  constexpr int UB = WGV ? (80 + NW - 1) / NW : 4; // units per warp per pass (verify: q 64 + new rows 16 in one pass)
  for (int u0 = (WGV ? warp : R); u0 < nu; u0 += UB * UW) {
   uint32_t lo4[UB], hi4[UB];
#pragma unroll
   for (int j = 0; j < UB; ++j) {
    const int u = u0 + j * UW;
    lo4[j] = hi4[j] = 0;
    if (u < nu) {
     int tok, col;
     if (u < R) {
      tok = b * L + (u >> 3);
      col = (h * 8 + (u & 7)) * HD;
     } else {
      const int v = u - R, isv = v >= nnew, key = knew0 + (isv ? v - nnew : v);
      tok = b * L + (key - seq);
      col = (16 + 2 * isv + h) * HD;
     }
     lo4[j] = ld_pair_raw(qkv + (size_t)tok * p.ld + col + 2 * lane, hi4[j]);
    }
   }
#pragma unroll
   for (int j = 0; j < UB; ++j) {
    const int u = u0 + j * UW;
    if (u >= nu) continue;
    float2 x = cvt_pair<TI>(lo4[j], hi4[j]);
    const bool isv = u >= R + nnew;
    int key = 0, qi;
    if (u < R) {
     qi = u >> 3;
    } else {
     key = knew0 + (isv ? u - R - nnew : u - R);
     qi = key - seq;
    }
    if (!isv) x = norm_rope_row(x, rope ? scs + qi * HD : nullptr, lane, p.eps);
    if (u < R) {
     *reinterpret_cast<uint16_t*>(sq + swz(u, lane >> 3) + ((2 * lane) & 15)) = f2_to_e4m3x2(x.x, x.y);
    } else {
     const float inv = isv ? vinv : kinv;
     const uint16_t v8 = f2_to_e4m3x2(x.x * inv, x.y * inv);
     const int kk = key - k0;
     // 2 bytes at dims 2 lane: chunk lane >> 3, byte (2 lane) & 15
     if (!NKO) *reinterpret_cast<uint16_t*>(sm + (isv ? off_v(p.maxk) : 0) + swz(kk, lane >> 3) + ((2 * lane) & 15)) = v8;
     const long long loc = sloc[qi];
     *reinterpret_cast<uint16_t*>((isv ? p.vc : p.kc) + (size_t)loc * 128 + h * 64 + 2 * lane) = v8;
    }
   }
  }
 }
 if constexpr (WGV) {
  for (int i = R * 16 + tid; i < 64 * 16; i += NW * 32) reinterpret_cast<uint32_t*>(sq)[i] = 0u;
  __syncthreads();
 } else {
  if (warp == 0) {
   __syncwarp();
   if (lane == 0)
    for (int ti = max(tnew, 0); ti <= tlast; ++ti)
     asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bars + ti)) : "memory");
  }
 }
 // (verify: triggered after the L2 reads, which the next GEMM's pre-wait weight stream would slow)
 if (SWA_TRIG == 3 || WGV) pdl_trigger();
 if constexpr (!WGV) {
 // ---- attention, transposed: S^T = K Q^T (m16 = 16 keys, n8 = one token's 8 query heads), online softmax per
 // column, O^T = V^T P^T with P^T moved into B fragments by movmatrix. warp = (token group ng, key group kg); work
 // items of KB 16-key blocks: it = kg, kg + KG ..
 const int ng = warp % NG, kg = warp / NG;
 uint32_t qb[NTW][4][2]; // Q B fragments per token nt, 16-dim chunk c: head g, dims 16c + 4t .. + 3 (k permuted)
 int qp[NTW];
#pragma unroll
 for (int nt = 0; nt < NTW; ++nt) {
  const int tk = ng * NTW + nt;
  qp[nt] = tk < L ? seq + tk : -1; // -1: padding token, sees nothing
  // from the qkv rows: head g of token tk, dims 16 c + 4 t .. + 3 (RMSNorm over lanes t, RoPE pairs), E4M3, exact f16
  float (&x)[4][4] = xq[nt];
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
   for (int i = 0; i < 4; ++i) ss += x[c][i] * x[c][i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rr = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
   float y[4];
#pragma unroll
   for (int pr = 0; pr < 2; ++pr) {
    const float e = x[c][2 * pr] * rr, od = x[c][2 * pr + 1] * rr;
    if (rope) {
     const int ip = 8 * c + 2 * t + pr;
     const float cs = scs[(tk < L ? tk : 0) * HD + ip], sn = scs[(tk < L ? tk : 0) * HD + 32 + ip];
     y[2 * pr] = e * cs - od * sn;
     y[2 * pr + 1] = e * sn + od * cs;
    } else {
     y[2 * pr] = e;
     y[2 * pr + 1] = od;
    }
   }
   qb[nt][c][0] = tk < L ? e4m3x2_to_f16x2(f2_to_e4m3x2(y[0], y[1])) : 0u;
   qb[nt][c][1] = tk < L ? e4m3x2_to_f16x2(f2_to_e4m3x2(y[2], y[3])) : 0u;
  }
 }
 const int qlo = seq + ng * NTW, qhi = seq + min(L - 1, ng * NTW + NTW - 1);
 float o[4][NTW][4]; // O^T: dim chunk c (rows 16c + 2g | + 1), token nt, (head 2t, 2t + 1) x (even, odd dim)
#pragma unroll
 for (int c = 0; c < 4; ++c)
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
   for (int q = 0; q < 4; ++q) o[c][nt][q] = 0.f;
 float mrow[NTW][2], lrow[NTW][2];
#pragma unroll
 for (int nt = 0; nt < NTW; ++nt) mrow[nt][0] = mrow[nt][1] = -INFINITY, lrow[nt][0] = lrow[nt][1] = 0.f;
 const int nitems = (nkeys + IK - 1) / IK;
 int waited = -1;
 const int lrow8 = (lane & 7) + ((lane >> 3) & 1) * 8, lch = lane >> 4;
 for (int it = kg; it < nitems; it += KG) {
  const int ti = (it * IK) / TK;
  if (ti != waited) {
   asm volatile(
     "{\n .reg .pred P1;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n @!P1 bra W%=;\n }\n" ::"r"(
       smem_u32(bars + ti))
     : "memory");
   waited = ti;
  }
  const int kr0 = it * IK; // first smem row of the item
  const int key0 = k0 + kr0;
  float s[KB][NTW][4];
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
   uint32_t ka[2][4];
#pragma unroll
   for (int cc = 0; cc < 2; ++cc)
    ldsm_x4(ka[cc][0], ka[cc][1], ka[cc][2], ka[cc][3], sk0 + swz(kr0 + kb * 16 + lrow8, 2 * cc + lch));
#pragma unroll
   for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
    for (int q = 0; q < 4; ++q) s[kb][nt][q] = 0.f;
#pragma unroll
   for (int c = 0; c < 4; ++c) {
    const uint32_t r0 = ka[c >> 1][(c & 1) * 2], r1 = ka[c >> 1][(c & 1) * 2 + 1]; // keys 0-7 / 8-15, chunk c
    uint32_t a0, a1, a2, a3;
    e4m3x4_to_f16x2x2(r0, a0, a2);
    e4m3x4_to_f16x2x2(r1, a1, a3);
#pragma unroll
    for (int nt = 0; nt < NTW; ++nt) mma_f16(s[kb][nt], a0, a1, a2, a3, qb[nt][c][0], qb[nt][c][1]);
   }
  }
  // mask (edge items only), online softmax per query row (2 per thread per token: heads 2t, 2t + 1)
  const bool full = key0 + IK <= k1 && key0 + IK - 1 <= qlo && (!p.window || key0 > qhi - p.window);
  if (!full) {
#pragma unroll
   for (int nt = 0; nt < NTW; ++nt) {
    const int wlo = p.window ? qp[nt] - p.window + 1 : 0;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb)
#pragma unroll
     for (int q = 0; q < 4; ++q) {
      const int key = key0 + kb * 16 + g + (q >> 1) * 8;
      if (key > qp[nt] || key < wlo || key >= k1) s[kb][nt][q] = -INFINITY;
     }
   }
  }
#pragma unroll
  for (int nt = 0; nt < NTW; ++nt)
#pragma unroll
   for (int j = 0; j < 2; ++j) {
    float mx = -INFINITY;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) mx = fmaxf(mx, fmaxf(s[kb][nt][j], s[kb][nt][2 + j]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    const float mnew = fmaxf(mrow[nt][j], mx * ksc);
    const float msub = mnew == -INFINITY ? 0.f : mnew;
    const float alpha = exp2f(mrow[nt][j] - msub);
    mrow[nt][j] = mnew;
    float sum = 0.f;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
     const float e0 = exp2f(fmaf(s[kb][nt][j], ksc, -msub)), e1 = exp2f(fmaf(s[kb][nt][2 + j], ksc, -msub));
     s[kb][nt][j] = e0;
     s[kb][nt][2 + j] = e1;
     sum += e0 + e1;
    }
    lrow[nt][j] = lrow[nt][j] * alpha + sum;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
     o[c][nt][j] *= alpha;
     o[c][nt][2 + j] *= alpha;
    }
   }
  // P.V
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
   uint32_t va[2][4];
#pragma unroll
   for (int cc = 0; cc < 2; ++cc)
    ldsm_x4_t(va[cc][0], va[cc][1], va[cc][2], va[cc][3], sv0 + swz(kr0 + kb * 16 + lrow8, 2 * cc + lch));
   uint32_t pb[NTW][2];
#pragma unroll
   for (int nt = 0; nt < NTW; ++nt) {
    pb[nt][0] = movtrans(pack_f16(s[kb][nt][0], s[kb][nt][1]));
    pb[nt][1] = movtrans(pack_f16(s[kb][nt][2], s[kb][nt][3]));
   }
#pragma unroll
   for (int c = 0; c < 4; ++c) {
    const uint32_t x0 = va[c >> 1][(c & 1) * 2], x1 = va[c >> 1][(c & 1) * 2 + 1]; // keys 0-7 / 8-15, chunk c
    const uint32_t a0 = e4m3x2_to_f16x2(prmt(x0, 0, 0x3320)), a1 = e4m3x2_to_f16x2(prmt(x0, 0, 0x3331));
    const uint32_t a2 = e4m3x2_to_f16x2(prmt(x1, 0, 0x3320)), a3 = e4m3x2_to_f16x2(prmt(x1, 0, 0x3331));
#pragma unroll
    for (int nt = 0; nt < NTW; ++nt) mma_f16(o[c][nt], a0, a1, a2, a3, pb[nt][0], pb[nt][1]);
   }
  }
 }
 __syncthreads(); // every warp is done with the K / V tiles: the partials take their place
 // the warp's partials: row r = token * 8 + head 2t (+1); o[c][nt][j] / o[c][nt][2 + j] = dim 16c + 2g / + 1
#pragma unroll
 for (int nt = 0; nt < NTW; ++nt) {
  const int tk = ng * NTW + nt;
  if (tk >= L) continue;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
   float l = lrow[nt][j];
   l += __shfl_xor_sync(0xffffffffu, l, 4);
   l += __shfl_xor_sync(0xffffffffu, l, 8);
   l += __shfl_xor_sync(0xffffffffu, l, 16);
   const int r = tk * 8 + 2 * t + j;
   float* pr = part + (kg * R + r) * PST;
#pragma unroll
   for (int c = 0; c < 4; ++c)
    *reinterpret_cast<float2*>(pr + 16 * c + 2 * g) = make_float2(o[c][nt][j], o[c][nt][2 + j]);
   if (g == 0) {
    pr[64] = mrow[nt][j];
    pr[65] = l;
   }
  }
 }
 __syncthreads();
 } else {
 // ---- verify on wgmma: warpgroup wg = key group (tiles wg, wg + KG, ..), M = all 64 query rows (token * 8 + head);
 // S = Q K^T (E4M3, smem, 64 B swizzle), online softmax in registers, O += P V (P f16 from registers, V converted per
 // tile to the warpgroup's f16 buffer, 128 B swizzle, MN-major)
 const int wg = warp >> 2, wt = tid & 127, w4 = warp & 3;
 const uint32_t qa_ = smem_u32(sq);
 const uint64_t qdesc = (uint64_t)((qa_ >> 4) | (1u << 16)) | ((uint64_t)((512 >> 4) | (2u << 30)) << 32);
 const uint32_t vfb = smem_u32(sm + off_vf(p.maxk, L, KG)) + wg * 8192;
 const uint64_t vdhi = (uint64_t)((1024 >> 4) | (1u << 30)) << 32;
 float sc[32], o[32];
#pragma unroll
 for (int i = 0; i < 32; ++i) o[i] = 0.f;
 float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
 const int rr0 = w4 * 16 + g; // rows rr0, rr0 + 8: tokens 2 w4, 2 w4 + 1
 int qpw[2];
#pragma unroll
 for (int hh = 0; hh < 2; ++hh) qpw[hh] = 2 * w4 + hh < L ? seq + 2 * w4 + hh : -1;
 // this thread's V conversion job per tile: key wt >> 1, dims 32 (wt & 1) .. + 31; tile-invariant smem offsets
 const int vkey = wt >> 1, vhalf = wt & 1;
 const uint32_t vsrc0 = sv0 + vkey * RB + (((2 * vhalf) ^ ((vkey >> 1) & 3)) << 4);
 const uint32_t vsrc1 = sv0 + vkey * RB + (((2 * vhalf + 1) ^ ((vkey >> 1) & 3)) << 4);
 uint32_t vdst[4];
#pragma unroll
 for (int q = 0; q < 4; ++q) vdst[q] = vfb + vkey * 128 + (((4 * vhalf + q) ^ (vkey & 7)) << 4);
 const uint64_t kdesc0 = (uint64_t)((sk0 >> 4) | (1u << 16)) | ((uint64_t)((512 >> 4) | (2u << 30)) << 32);
 const uint64_t vdesc0 = (uint64_t)((vfb >> 4) | (64u << 16)) | vdhi;
 const uint32_t bar0 = smem_u32(bars);
 for (int ti = wg; ti < nt; ti += KG) {
  asm volatile(
    "{\n .reg .pred P1;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n @!P1 bra W%=;\n }\n" ::"r"(
      bar0 + 8 * ti)
    : "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  const uint64_t kdesc = kdesc0 + (uint64_t)(ti * (TK * RB >> 4));
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
  wqk(sc, qdesc, kdesc, 0);
  wqk(sc, qdesc + 2, kdesc + 2, 1);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  // V tile -> f16 (overlaps the QK wgmma)
  {
   const uint32_t to = ti * TK * RB;
   uint32_t x[8];
   asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(x[0]), "=r"(x[1]), "=r"(x[2]), "=r"(x[3]) : "r"(vsrc0 + to));
   asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(x[4]), "=r"(x[5]), "=r"(x[6]), "=r"(x[7]) : "r"(vsrc1 + to));
   uint32_t f[16];
#pragma unroll
   for (int i = 0; i < 8; ++i) e4m3x4_to_f16x2x2(x[i], f[2 * i], f[2 * i + 1]);
#pragma unroll
   for (int q = 0; q < 4; ++q)
    asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" ::"r"(vdst[q]), "r"(f[4 * q]), "r"(f[4 * q + 1]),
          "r"(f[4 * q + 2]), "r"(f[4 * q + 3])
          : "memory");
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fence_f32(sc);
  // mask (edge tiles), online softmax: rows rr0 (hh 0), rr0 + 8 (hh 1); sc[4 j + 2 hh + c] = key 8 j + 2 t + c
  const int key0 = k0 + ti * TK;
  const bool full = key0 + TK <= k1 && key0 + TK - 1 <= seq && (!p.window || key0 > seq + L - 1 - p.window);
  if (!full) {
#pragma unroll
   for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int hh = 0; hh < 2; ++hh)
#pragma unroll
     for (int c = 0; c < 2; ++c) {
      const int key = key0 + 8 * j + 2 * t + c, qp = qpw[hh];
      if (key > qp || key >= k1 || (p.window && key <= qp - p.window)) sc[4 * j + 2 * hh + c] = -INFINITY;
     }
  }
  uint32_t pa[4][4];
  float alpha[2];
#pragma unroll
  for (int hh = 0; hh < 2; ++hh) {
   float mx = -INFINITY;
#pragma unroll
   for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fmaxf(sc[4 * j + 2 * hh], sc[4 * j + 2 * hh + 1]));
   mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
   mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
   const float mnew = fmaxf(mrow[hh], mx * ksc);
   const float msub = mnew == -INFINITY ? 0.f : mnew;
   alpha[hh] = exp2f(mrow[hh] - msub);
   mrow[hh] = mnew;
   float sum = 0.f;
#pragma unroll
   for (int j = 0; j < 8; ++j)
#pragma unroll
    for (int c = 0; c < 2; ++c) {
     const float e = exp2f(fmaf(sc[4 * j + 2 * hh + c], ksc, -msub));
     sc[4 * j + 2 * hh + c] = e;
     sum += e;
    }
   lrow[hh] = lrow[hh] * alpha[hh] + sum;
  }
  // O rescale only when some row's max moved (warp-uniform test)
  if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f)) {
#pragma unroll
   for (int j = 0; j < 8; ++j) {
    o[4 * j] *= alpha[0];
    o[4 * j + 1] *= alpha[0];
    o[4 * j + 2] *= alpha[1];
    o[4 * j + 3] *= alpha[1];
   }
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
   pa[kk][0] = pack_f16(sc[8 * kk], sc[8 * kk + 1]);
   pa[kk][1] = pack_f16(sc[8 * kk + 2], sc[8 * kk + 3]);
   pa[kk][2] = pack_f16(sc[8 * kk + 4], sc[8 * kk + 5]);
   pa[kk][3] = pack_f16(sc[8 * kk + 6], sc[8 * kk + 7]);
  }
  asm volatile("bar.sync %0, 128;" ::"r"(1 + wg) : "memory"); // the warpgroup's f16 V tile is complete
  fence_f32(o);
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) wpv(o, pa[kk], vdesc0 + kk * 128, 1);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  fence_f32(o);
 }
 __syncthreads(); // every warpgroup is done with the K / V tiles: the partials take their place
 // the warpgroup's partial: rows rr0 + 8 hh; o[4 j + 2 hh + c] = dim 8 j + 2 t + c
#pragma unroll
 for (int hh = 0; hh < 2; ++hh) {
  float l = lrow[hh];
  l += __shfl_xor_sync(0xffffffffu, l, 1);
  l += __shfl_xor_sync(0xffffffffu, l, 2);
  const int r = rr0 + 8 * hh;
  if (r >= R) continue;
  float* pr = part + (wg * R + r) * PST;
#pragma unroll
  for (int j = 0; j < 8; ++j) *reinterpret_cast<float2*>(pr + 8 * j + 2 * t) = make_float2(o[4 * j + 2 * hh], o[4 * j + 2 * hh + 1]);
  if (t == 0) {
   pr[64] = mrow[hh];
   pr[65] = l;
  }
 }
 __syncthreads();
 }
 // the CTA's partial: the KG key groups merged per row (thread = row x 4 dims), pushed into the row owner's receive
 // buffer (CTA r % NC, slot (r / NC) * NC + crank) by st.async, completing bytes on the owner's barrier
 if (NC > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); // every CTA's receive barrier is initialized
 const uint32_t rcv = smem_u32(cpart), rbar_a = smem_u32(rbar);
 for (int idx = tid; idx < R * 16; idx += NW * 32) {
  const int r = idx >> 4, q4 = idx & 15;
  float M = -INFINITY;
#pragma unroll
  for (int k = 0; k < KG; ++k) M = fmaxf(M, part[(k * R + r) * PST + 64]);
  const float ms = M == -INFINITY ? 0.f : M;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  float l = 0.f;
#pragma unroll
  for (int k = 0; k < KG; ++k) {
   const float* pr = part + (k * R + r) * PST;
   const float w = exp2f(pr[64] - ms); // (exp2(-inf) = 0)
   const float4 v = *reinterpret_cast<const float4*>(pr + 4 * q4);
   a.x += w * v.x;
   a.y += w * v.y;
   a.z += w * v.z;
   a.w += w * v.w;
   l += w * pr[65];
  }
  const uint32_t own = (uint32_t)(r % NC), slot = (uint32_t)((r / NC) * NC + crank);
  const uint32_t dst = mapa(rcv + (slot * PST + 4 * q4) * 4, own), mb = mapa(rbar_a, own);
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(dst),
        "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w), "r"(mb)
        : "memory");
  if (q4 == 0) {
   const uint32_t d2 = mapa(rcv + (slot * PST + 64) * 4, own);
   asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" ::"r"(d2), "f"(M),
         "f"(l), "r"(mb)
         : "memory");
  }
 }
 // ---- merge of the owned rows r = crank + NC j (warp: j = warp, warp + NW, ...), lane = 2 dims
 // NKO: the owned row's new keys (j <= its token, in the window) scored before the partials arrive: log2 score sn[j],
 // E4M3 values vn[j] exactly as cached (the owner of the last token's head-0 row writes the cache rows)
 float sn[NL], vn[NL][2];
#pragma unroll
 for (int jn = 0; jn < NL; ++jn) sn[jn] = -INFINITY, vn[jn][0] = vn[jn][1] = 0.f;
 if (NKO && crank + NC * warp < R) {
  if constexpr (NKO) {
   const int r = crank + NC * warp, tk = r >> 3; // (GR = 1 on the decode path)
   const float2 q = norm_rope_row(cvt_pair<TI>(oq[0], oq[1]), rope ? scs + tk * HD : nullptr, lane, p.eps);
   const uint32_t q8 = e4m3x2_to_f16x2(f2_to_e4m3x2(q.x, q.y));
#pragma unroll
   for (int jn = 0; jn < NL; ++jn) {
    sn[jn] = -INFINITY;
    vn[jn][0] = vn[jn][1] = 0.f;
    if (jn < L && (jn <= tk || r == (L - 1) * 8)) {
     float2 kx = norm_rope_row(cvt_pair<TI>(nkr[jn][0], nkr[jn][1]), rope ? scs + jn * HD : nullptr, lane, p.eps);
     const uint16_t kb8 = f2_to_e4m3x2(kx.x * kinv, kx.y * kinv);
     const float2 vx = cvt_pair<TI>(nvr[jn][0], nvr[jn][1]);
     const uint16_t vb8 = f2_to_e4m3x2(vx.x * vinv, vx.y * vinv);
     if (r == (L - 1) * 8) { // the step's new cache rows, written once per (sequence, KV head)
      const long long loc = sloc[jn];
      *reinterpret_cast<uint16_t*>(p.kc + (size_t)loc * 128 + h * 64 + 2 * lane) = kb8;
      *reinterpret_cast<uint16_t*>(p.vc + (size_t)loc * 128 + h * 64 + 2 * lane) = vb8;
     }
     if (jn > tk || (p.window && jn <= tk - p.window)) continue;
     const uint32_t k8 = e4m3x2_to_f16x2(kb8), v8 = e4m3x2_to_f16x2(vb8);
     float d = f16lo(q8) * f16lo(k8) + f16hi(q8) * f16hi(k8);
#pragma unroll
     for (int s2 = 16; s2; s2 >>= 1) d += __shfl_xor_sync(0xffffffffu, d, s2);
     sn[jn] = d * ksc;
     vn[jn][0] = f16lo(v8);
     vn[jn][1] = f16hi(v8);
    }
   }
  }
 }
 if (nown > 0) {
  asm volatile(
    "{\n .reg .pred P1;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n @!P1 bra W%=;\n }\n" ::"r"(rbar_a)
    : "memory");
 }
#pragma unroll
 for (int jr = 0; jr < GR; ++jr) {
  const int j = warp + NW * jr, r = crank + NC * j;
  if (r >= R) break;
  const float* rb = cpart + (size_t)j * NC * PST;
  float mv = -INFINITY, lv = 0.f;
  if (lane < NC) {
   mv = rb[lane * PST + 64];
   lv = rb[lane * PST + 65];
  }
  float M = mv;
#pragma unroll
  for (int s2 = 16; s2; s2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, s2));
#pragma unroll
  for (int jn = 0; jn < NL; ++jn)
   if (NKO) M = fmaxf(M, sn[jn]);
  const float ms = M == -INFINITY ? 0.f : M;
  const float wv = lane < NC ? exp2f(mv - ms) : 0.f;
  float lsum = wv * lv;
#pragma unroll
  for (int s2 = 16; s2; s2 >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, s2);
  float a0 = 0.f, a1 = 0.f;
  if constexpr (NKO) {
#pragma unroll
   for (int jn = 0; jn < NL; ++jn) {
    const float w = exp2f(sn[jn] - ms); // (0 for masked keys)
    lsum += w;
    a0 += w * vn[jn][0];
    a1 += w * vn[jn][1];
   }
  }
#pragma unroll 16
  for (int c = 0; c < NC; ++c) {
   const float w = __shfl_sync(0xffffffffu, wv, c);
   const float2 v = *reinterpret_cast<const float2*>(rb + c * PST + 2 * lane);
   a0 += w * v.x;
   a1 += w * v.y;
  }
  const float inv = lsum > 0.f ? vsc / lsum : 0.f;
  a0 = __bfloat162float(__float2bfloat16(a0 * inv));
  a1 = __bfloat162float(__float2bfloat16(a1 * inv));
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int s2 = 16; s2; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
  const float2 gv = cvt_pair<TI>(gl[jr], gh[jr]);
  a0 = a0 * rs / (1.f + __expf(-gv.x));
  a1 = a1 * rs / (1.f + __expf(-gv.y));
  const int tok = b * L + (r >> 3), head = h * 8 + (r & 7);
  *reinterpret_cast<__nv_bfloat162*>(p.out + ((size_t)tok * 16 + head) * HD + 2 * lane) = __floats2bfloat162_rn(a0, a1);
 }
}
} // namespace swa
// swa host side: launch config from (L, maxk, NC); occupancy query for the cost model.
#define SWA_NWD 8
#define SWA_NWV 16
#define SWA_WGV true
#define SWA_KBD 4
#define SWA_KBV 2
// decode (L <= 2): one token group of L tokens; verify (L <= 8): 2 groups of 4 tokens
template <int NTW, int NG, int NW, int KB, int GR, bool WGV, typename TI>
static void swa_launch(const swa::Params& p, int B, int NC, cudaStream_t st) {
 auto k = swa::swa_attn<NTW, NG, NW, KB, GR, WGV, TI>;
 const int smem = swa::smem_bytes(p.maxk, p.L, WGV ? NW / 4 : NW / NG, WGV ? NW / 4 : 0);
 cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
 if (NC > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
 launch_pdl_cluster(k, dim3(B * 2 * NC), dim3(NW * 32), smem, st, NC, p);
}
void swa_attn(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor cache_loc, torch::Tensor kc,
       torch::Tensor vc, torch::Tensor page_table, torch::Tensor cache_seqlens, torch::Tensor k_scale,
       torch::Tensor v_scale, int64_t L, int64_t window, double softmax_scale, double eps, int64_t nc,
       int64_t maxk, torch::Tensor reset, torch::Tensor zr, torch::Tensor out) {
 swa::Params p;
 p.zr = zr.numel() ? reinterpret_cast<float4*>(zr.data_ptr<float>()) : nullptr;
 p.zr4 = (int)(zr.numel() / 4);
 p.qkv = qkv.data_ptr();
 p.ld = (int)qkv.stride(0);
 p.pos = pos.data_ptr<int64_t>();
 p.cos_sin = cos_sin.numel() ? cos_sin.data_ptr<float>() : nullptr;
 p.cache_loc = cache_loc.data_ptr<int64_t>();
 p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
 p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
 p.page_table = page_table.data_ptr<int>();
 p.cache_seqlens = cache_seqlens.data_ptr<int>();
 p.k_scale = k_scale.data_ptr<float>();
 p.v_scale = v_scale.data_ptr<float>();
 p.reset = reset.numel() ? reset.data_ptr<int>() : nullptr;
 p.tl = nullptr;
 p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 p.maxp = (int)page_table.size(1);
 p.page = kc.dim() == 4 ? (int)kc.size(1) : 1;
 p.lp = __builtin_ctz((unsigned)p.page);
 p.window = (int)window;
 p.L = (int)L;
 p.maxk = (int)maxk;
 p.scale_log2 = (float)(softmax_scale * 1.4426950408889634);
 p.eps = (float)eps;
 const int B = (int)cache_seqlens.size(0);
 const int NC = (int)nc;
 auto st = c10::cuda::getCurrentCUDAStream().stream();
 const bool f32 = qkv.scalar_type() == torch::kFloat32;
 if (L <= 2) {
  // work items of KB 16-key blocks: the largest KB that still gives every warp an item
  const int blocks = p.maxk / 16;
  const int kb = blocks >= 4 * SWA_NWD ? 4 : blocks >= 2 * SWA_NWD ? 2 : 1;
#define SWA_DEC(L2, KB_)                                                          \
  if (f32) swa_launch<L2, 1, SWA_NWD, KB_, 1, false, float>(p, B, NC, st);        \
  else swa_launch<L2, 1, SWA_NWD, KB_, 1, false, __nv_bfloat16>(p, B, NC, st);
  if (L == 1) {
   if (kb == 4) { SWA_DEC(1, 4) } else if (kb == 2) { SWA_DEC(1, 2) } else { SWA_DEC(1, 1) }
  } else {
   if (kb == 4) { SWA_DEC(2, 4) } else if (kb == 2) { SWA_DEC(2, 2) } else { SWA_DEC(2, 1) }
  }
#undef SWA_DEC
 } else {
  TORCH_CHECK(L <= 8, "swa: q_len <= 8");
  if (f32) swa_launch<4, 2, SWA_NWV, SWA_KBV, (64 + SWA_NWV - 1) / SWA_NWV, SWA_WGV, float>(p, B, NC, st);
  else swa_launch<4, 2, SWA_NWV, SWA_KBV, (64 + SWA_NWV - 1) / SWA_NWV, SWA_WGV, __nv_bfloat16>(p, B, NC, st);
 }
}
// max co-resident clusters of nc CTAs at the footprint of (L, maxk)
int64_t swa_max_clusters(int64_t L, int64_t maxk, int64_t nc) {
 const int NW = L <= 2 ? SWA_NWD : SWA_NWV;
 const int smem = L <= 2 ? swa::smem_bytes((int)maxk, (int)L, NW, 0) : swa::smem_bytes((int)maxk, (int)L, SWA_WGV ? NW / 4 : NW / 2, SWA_WGV ? NW / 4 : 0);
 auto k = L <= 2 ? swa::swa_attn<1, 1, SWA_NWD, SWA_KBD, 1, false, __nv_bfloat16> : swa::swa_attn<4, 2, SWA_NWV, SWA_KBV, (64 + SWA_NWV - 1) / SWA_NWV, SWA_WGV, __nv_bfloat16>;
 if (smem > 227 * 1024) return 0;
 cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
 if (nc > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(nc * 64);
 cfg.blockDim = dim3(NW * 32);
 cfg.dynamicSmemBytes = smem;
 cudaLaunchAttribute attr[1];
 attr[0].id = cudaLaunchAttributeClusterDimension;
 attr[0].val.clusterDim.x = (unsigned)nc;
 attr[0].val.clusterDim.y = 1;
 attr[0].val.clusterDim.z = 1;
 cfg.attrs = attr;
 cfg.numAttrs = 1;
 int n = 0;
 if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) {
  cudaGetLastError();
  return 0;
 }
 return n;
}
// swd: sliding-window decode for many sequences, as swa but one cluster of C CTAs per SEQUENCE: CTA c owns 1/C of the
// old keys for BOTH KV heads (every gathered cache row a whole 128 B line; half swa's units cover the SMs); warps =
// (KV head, key group). New keys are scored by the merge's row owners (as swa NKO), which also write the cache rows.
namespace swd {
using namespace swa;
constexpr int RBD = 128; // smem row: 128 B (both KV heads), 16 B chunks XOR-swizzled by row & 7
__device__ __forceinline__ uint32_t swz2(int r, int c) { return r * RBD + ((c ^ (r & 7)) << 4); }
__host__ __device__ constexpr int off_v(int maxk) { return maxk * RBD; }
__host__ __device__ constexpr int off_cp(int maxk, int L, int KG) { return al1k(cmax(2 * maxk * RBD, KG * L * 16 * PST * 4)); }
__host__ __device__ constexpr int off_pt(int maxk, int L, int KG) { return off_cp(maxk, L, KG) + (L * 16 + 16) * PST * 4; }
__host__ __device__ constexpr int off_cs(int maxk, int L, int KG) { return off_pt(maxk, L, KG) + ((maxk + 4) * 4 + 127) / 128 * 128; }
__host__ __device__ constexpr int off_loc(int maxk, int L, int KG) { return off_cs(maxk, L, KG) + L * HD * 4; }
__host__ __device__ constexpr int off_bar(int maxk, int L, int KG) { return off_loc(maxk, L, KG) + 64; }
__host__ __device__ constexpr int smem_bytes(int maxk, int L, int KG) { return off_bar(maxk, L, KG) + (maxk / TK) * 8 + 8 + 128; }
// L tokens (1 or 2), NW warps = 2 KV heads x KG key groups, KB 16-key blocks per work item, GR merge rows per warp
template <int L, int NW, int KB, typename TI>
__global__ void __launch_bounds__(NW * 32, 1) swd_attn(Params p) {
 // small one-wave grids: o may launch now and land on the SMs this grid leaves free once the qkv GEMM's CTAs exit
 if constexpr (NW >= 8) { if (p.etrig) pdl_trigger(); }
 constexpr int KG = NW / 2;
 constexpr int IK = KB * 16;
 constexpr int R = L * 16; // rows: token * 16 + query head
 extern __shared__ __align__(128) uint8_t smraw[];
 uint8_t* sm = smraw + ((128 - (smem_u32(smraw) & 127)) & 127);
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
 uint32_t ncl;
 asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(ncl));
 const int NC = (int)ncl;
 const int crank = (int)cluster_rank();
 const int b = blockIdx.x / NC;
 const uint32_t sbase = smem_u32(sm);
 const uint32_t sk0 = sbase, sv0 = sbase + off_v(p.maxk);
 float* part = reinterpret_cast<float*>(sm); // after the loop: [KG][R][PST]
 float* cpart = reinterpret_cast<float*>(sm + off_cp(p.maxk, L, KG));
 int* spt = reinterpret_cast<int*>(sm + off_pt(p.maxk, L, KG));
 float* scs = reinterpret_cast<float*>(sm + off_cs(p.maxk, L, KG));
 uint64_t* bars = reinterpret_cast<uint64_t*>(sm + off_bar(p.maxk, L, KG));
 long long* sloc = reinterpret_cast<long long*>(sm + off_loc(p.maxk, L, KG));
 const int ntm = p.maxk / TK;
 for (int i = tid; i < ntm; i += NW * 32) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bars + i)), "r"(NW * 32));
 // ---- before the wait: step inputs only
 const float ksr = ld_pref(p.k_scale), vsc = ld_pref(p.v_scale);
 const int nk = ld_pre(p.cache_seqlens + b);
 const int seq = nk - L; // first new token's position; the CTAs hold the old keys [lo, seq) only
 const int lo = p.window ? max(0, seq - p.window + 1) : 0;
 const int hi = seq;
 const int ch = ((hi - lo + NC - 1) / NC + 15) & ~15;
 const int k0 = min(hi, lo + crank * ch), k1 = min(hi, k0 + ch);
 const int* pt = p.page_table + (size_t)b * p.maxp;
 const int pg0 = k0 / p.page;
 const int npg = k1 > k0 ? (k1 - 1) / p.page - pg0 + 1 : 0;
 for (int i = tid; i < npg; i += NW * 32) spt[i] = ld_pre(pt + pg0 + i);
 const bool rope = p.cos_sin != nullptr;
 if (tid >= NW * 32 - L) sloc[NW * 32 - 1 - tid] = ld_pre64(p.cache_loc + (size_t)b * L + (NW * 32 - 1 - tid));
 if (rope) {
  for (int i = tid; i < L * HD; i += NW * 32) {
   const long long pi = ld_pre64(p.pos + (size_t)b * L + i / HD);
   scs[i] = rope_cs(p.cos_sin, pi, i % HD);
  }
 }
 const float kinv = 1.f / ksr, vinv = 1.f / vsc, ksc = ksr * p.scale_log2;
 uint64_t* rbar = bars + ntm;
 const int nown = crank < R ? (R - crank + NC - 1) / NC : 0;
 if (tid == 0) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], 1;" ::"r"(smem_u32(rbar)));
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 __syncthreads(); // (also publishes the mbarrier inits and the page-table slice)
 if (tid == 0)
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(rbar)), "r"(nown * NC * 66 * 4) : "memory");
 asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); // (waited before the first push)
 const int nkeys = k1 - k0;
 const int nt = (nkeys + TK - 1) / TK;
 {
  const int c = tid & 7;
  for (int ti = 0; ti < nt; ++ti) {
   for (int kk = ti * TK + (tid >> 3); kk < ti * TK + TK; kk += NW * 4) {
    const int key = k0 + kk;
    const bool ok = key < k1; // rows past k1: zero-filled (P = 0 there must not meet NaN bytes)
    const int row = !ok ? 0 : p.lp == 0 ? spt[kk] : (spt[(key >> p.lp) - pg0] << p.lp) + (key & (p.page - 1));
    const size_t go = (size_t)row * 128 + c * 16;
    cp_async16(sk0 + swz2(kk, c), p.kc + go, ok);
    cp_async16(sv0 + swz2(kk, c), p.vc + go, ok);
   }
   cp_arrive(smem_u32(bars + ti));
  }
 }
 if (p.zr4 > 0) { for (int i_ = blockIdx.x * blockDim.x + threadIdx.x; i_ < p.zr4; i_ += gridDim.x * blockDim.x) p.zr[i_] = make_float4(0.f, 0.f, 0.f, 0.f); }
 pdl_wait();
 if (NW < 8 || !p.etrig) pdl_trigger();
 if (p.reset != nullptr && blockIdx.x == 0 && tid == 0) *p.reset = 0;
 // ---- after the wait: this warp's merge-row gate and query, the L new K / V rows and the raw queries (one L2 round)
 const TI* qkv = reinterpret_cast<const TI*>(p.qkv);
 const int h = warp & 1, kg = warp >> 1;
 const int orow = crank + NC * warp; // the merge row this warp owns (R <= NC x NW)
 const bool owner = orow < R;
 const int otk = orow >> 4, ohead = orow & 15, oh = ohead >> 3;
 uint32_t gl = 0, gh = 0, oq[2] = {0, 0}, nkr[L][2], nvr[L][2];
#pragma unroll
 for (int j = 0; j < L; ++j) nkr[j][0] = nkr[j][1] = nvr[j][0] = nvr[j][1] = 0;
 if (owner) {
  const size_t tok = (size_t)b * L + otk;
  gl = ld_pair_raw(qkv + tok * p.ld + 20 * HD + ohead * HD + 2 * lane, gh);
  oq[0] = ld_pair_raw(qkv + tok * p.ld + ohead * HD + 2 * lane, oq[1]);
#pragma unroll
  for (int j = 0; j < L; ++j) {
   nkr[j][0] = ld_pair_raw(qkv + (size_t)(b * L + j) * p.ld + (16 + oh) * HD + 2 * lane, nkr[j][1]);
   nvr[j][0] = ld_pair_raw(qkv + (size_t)(b * L + j) * p.ld + (18 + oh) * HD + 2 * lane, nvr[j][1]);
  }
 }
 // this thread's raw query values: head h * 8 + g of each token, dims 16 c + 4 t .. + 3
 float xq[L][4][4];
#pragma unroll
 for (int tk = 0; tk < L; ++tk)
#pragma unroll
  for (int c = 0; c < 4; ++c) {
   const TI* src = qkv + (size_t)(b * L + tk) * p.ld + (h * 8 + g) * HD + 16 * c + 4 * t;
   if constexpr (sizeof(TI) == 4) {
    const float4 v = *reinterpret_cast<const float4*>(src);
    xq[tk][c][0] = v.x, xq[tk][c][1] = v.y, xq[tk][c][2] = v.z, xq[tk][c][3] = v.w;
   } else {
    const uint2 v = *reinterpret_cast<const uint2*>(src);
    xq[tk][c][0] = __uint_as_float(v.x << 16), xq[tk][c][1] = __uint_as_float(v.x & 0xFFFF0000u);
    xq[tk][c][2] = __uint_as_float(v.y << 16), xq[tk][c][3] = __uint_as_float(v.y & 0xFFFF0000u);
   }
  }
 // ---- attention, transposed as in swa (n8 = the 8 query heads of KV head h, one token)
 uint32_t qb[L][4][2];
 int qp[L];
#pragma unroll
 for (int tk = 0; tk < L; ++tk) {
  qp[tk] = seq + tk;
  float (&x)[4][4] = xq[tk];
  float ss = 0.f;
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
   for (int i = 0; i < 4; ++i) ss += x[c][i] * x[c][i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  const float rr = rsqrtf(ss * (1.f / 64.f) + p.eps);
#pragma unroll
  for (int c = 0; c < 4; ++c) {
   float y[4];
#pragma unroll
   for (int pr = 0; pr < 2; ++pr) {
    const float e = x[c][2 * pr] * rr, od = x[c][2 * pr + 1] * rr;
    if (rope) {
     const int ip = 8 * c + 2 * t + pr;
     const float cs = scs[tk * HD + ip], sn = scs[tk * HD + 32 + ip];
     y[2 * pr] = e * cs - od * sn;
     y[2 * pr + 1] = e * sn + od * cs;
    } else {
     y[2 * pr] = e;
     y[2 * pr + 1] = od;
    }
   }
   qb[tk][c][0] = e4m3x2_to_f16x2(f2_to_e4m3x2(y[0], y[1]));
   qb[tk][c][1] = e4m3x2_to_f16x2(f2_to_e4m3x2(y[2], y[3]));
  }
 }
 const int qlo = seq, qhi = seq + L - 1;
 float o[4][L][4];
#pragma unroll
 for (int c = 0; c < 4; ++c)
#pragma unroll
  for (int tk = 0; tk < L; ++tk)
#pragma unroll
   for (int q = 0; q < 4; ++q) o[c][tk][q] = 0.f;
 float mrow[L][2], lrow[L][2];
#pragma unroll
 for (int tk = 0; tk < L; ++tk) mrow[tk][0] = mrow[tk][1] = -INFINITY, lrow[tk][0] = lrow[tk][1] = 0.f;
 const int nitems = (nkeys + IK - 1) / IK;
 int waited = -1;
 const int lrow8 = (lane & 7) + ((lane >> 3) & 1) * 8, lch = lane >> 4;
 for (int it = kg; it < nitems; it += KG) {
  const int ti = (it * IK) / TK;
  if (ti != waited) {
   asm volatile(
     "{\n .reg .pred P1;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n @!P1 bra W%=;\n }\n" ::"r"(
       smem_u32(bars + ti))
     : "memory");
   waited = ti;
  }
  const int kr0 = it * IK;
  const int key0 = k0 + kr0;
  float s[KB][L][4];
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
   uint32_t ka[2][4];
#pragma unroll
   for (int cc = 0; cc < 2; ++cc)
    ldsm_x4(ka[cc][0], ka[cc][1], ka[cc][2], ka[cc][3], sk0 + swz2(kr0 + kb * 16 + lrow8, 4 * h + 2 * cc + lch));
#pragma unroll
   for (int tk = 0; tk < L; ++tk)
#pragma unroll
    for (int q = 0; q < 4; ++q) s[kb][tk][q] = 0.f;
#pragma unroll
   for (int c = 0; c < 4; ++c) {
    const uint32_t r0 = ka[c >> 1][(c & 1) * 2], r1 = ka[c >> 1][(c & 1) * 2 + 1];
    uint32_t a0, a1, a2, a3;
    e4m3x4_to_f16x2x2(r0, a0, a2);
    e4m3x4_to_f16x2x2(r1, a1, a3);
#pragma unroll
    for (int tk = 0; tk < L; ++tk) mma_f16(s[kb][tk], a0, a1, a2, a3, qb[tk][c][0], qb[tk][c][1]);
   }
  }
  const bool full = key0 + IK <= k1 && key0 + IK - 1 <= qlo && (!p.window || key0 > qhi - p.window);
  if (!full) {
#pragma unroll
   for (int tk = 0; tk < L; ++tk) {
    const int wlo = p.window ? qp[tk] - p.window + 1 : 0;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb)
#pragma unroll
     for (int q = 0; q < 4; ++q) {
      const int key = key0 + kb * 16 + g + (q >> 1) * 8;
      if (key > qp[tk] || key < wlo || key >= k1) s[kb][tk][q] = -INFINITY;
     }
   }
  }
#pragma unroll
  for (int tk = 0; tk < L; ++tk)
#pragma unroll
   for (int j = 0; j < 2; ++j) {
    float mx = -INFINITY;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) mx = fmaxf(mx, fmaxf(s[kb][tk][j], s[kb][tk][2 + j]));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
    mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
    const float mnew = fmaxf(mrow[tk][j], mx * ksc);
    const float msub = mnew == -INFINITY ? 0.f : mnew;
    const float alpha = exp2f(mrow[tk][j] - msub);
    mrow[tk][j] = mnew;
    float sum = 0.f;
#pragma unroll
    for (int kb = 0; kb < KB; ++kb) {
     const float e0 = exp2f(fmaf(s[kb][tk][j], ksc, -msub)), e1 = exp2f(fmaf(s[kb][tk][2 + j], ksc, -msub));
     s[kb][tk][j] = e0;
     s[kb][tk][2 + j] = e1;
     sum += e0 + e1;
    }
    lrow[tk][j] = lrow[tk][j] * alpha + sum;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
     o[c][tk][j] *= alpha;
     o[c][tk][2 + j] *= alpha;
    }
   }
#pragma unroll
  for (int kb = 0; kb < KB; ++kb) {
   uint32_t va[2][4];
#pragma unroll
   for (int cc = 0; cc < 2; ++cc)
    ldsm_x4_t(va[cc][0], va[cc][1], va[cc][2], va[cc][3], sv0 + swz2(kr0 + kb * 16 + lrow8, 4 * h + 2 * cc + lch));
   uint32_t pb[L][2];
#pragma unroll
   for (int tk = 0; tk < L; ++tk) {
    pb[tk][0] = movtrans(pack_f16(s[kb][tk][0], s[kb][tk][1]));
    pb[tk][1] = movtrans(pack_f16(s[kb][tk][2], s[kb][tk][3]));
   }
#pragma unroll
   for (int c = 0; c < 4; ++c) {
    const uint32_t x0 = va[c >> 1][(c & 1) * 2], x1 = va[c >> 1][(c & 1) * 2 + 1];
    const uint32_t a0 = e4m3x2_to_f16x2(swa::prmt(x0, 0, 0x3320)), a1 = e4m3x2_to_f16x2(swa::prmt(x0, 0, 0x3331));
    const uint32_t a2 = e4m3x2_to_f16x2(swa::prmt(x1, 0, 0x3320)), a3 = e4m3x2_to_f16x2(swa::prmt(x1, 0, 0x3331));
#pragma unroll
    for (int tk = 0; tk < L; ++tk) mma_f16(o[c][tk], a0, a1, a2, a3, pb[tk][0], pb[tk][1]);
   }
  }
 }
 __syncthreads(); // every warp is done with the K / V tiles: the partials take their place
 // the warp's partials: row r = token * 16 + h * 8 + head 2t (+1)
#pragma unroll
 for (int tk = 0; tk < L; ++tk)
#pragma unroll
  for (int j = 0; j < 2; ++j) {
   float l = lrow[tk][j];
   l += __shfl_xor_sync(0xffffffffu, l, 4);
   l += __shfl_xor_sync(0xffffffffu, l, 8);
   l += __shfl_xor_sync(0xffffffffu, l, 16);
   const int r = tk * 16 + h * 8 + 2 * t + j;
   float* pr = part + (kg * R + r) * PST;
#pragma unroll
   for (int c = 0; c < 4; ++c)
    *reinterpret_cast<float2*>(pr + 16 * c + 2 * g) = make_float2(o[c][tk][j], o[c][tk][2 + j]);
   if (g == 0) {
    pr[64] = mrow[tk][j];
    pr[65] = l;
   }
  }
 __syncthreads();
 // the CTA's partial: merged over key groups and pushed by st.async to the row owner, as in swa
 asm volatile("barrier.cluster.wait.aligned;" ::: "memory"); // every CTA's receive barrier is initialized
 const uint32_t rcv = smem_u32(cpart), rbar_a = smem_u32(rbar);
 const uint32_t ncm = ncl - 1u;
 const bool nc_pow2 = (ncl & ncm) == 0u;
 for (int idx = tid; idx < R * 16; idx += NW * 32) {
  const int r = idx >> 4, q4 = idx & 15;
  float M = -INFINITY, l = 0.f;
  float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (KG == 2) {
   const float* p0 = part + r * PST;
   const float* p1 = p0 + R * PST;
   const float4 v0 = *reinterpret_cast<const float4*>(p0 + 4 * q4);
   const float4 v1 = *reinterpret_cast<const float4*>(p1 + 4 * q4);
   const float2 ml0 = *reinterpret_cast<const float2*>(p0 + 64);
   const float2 ml1 = *reinterpret_cast<const float2*>(p1 + 64);
   M = fmaxf(ml0.x, ml1.x);
   const float ms = M == -INFINITY ? 0.f : M;
   const float w0 = exp2f(ml0.x - ms), w1 = exp2f(ml1.x - ms);
   a.x = w0 * v0.x + w1 * v1.x;
   a.y = w0 * v0.y + w1 * v1.y;
   a.z = w0 * v0.z + w1 * v1.z;
   a.w = w0 * v0.w + w1 * v1.w;
   l = w0 * ml0.y + w1 * ml1.y;
  } else {
#pragma unroll
   for (int k = 0; k < KG; ++k) M = fmaxf(M, part[(k * R + r) * PST + 64]);
   const float ms = M == -INFINITY ? 0.f : M;
#pragma unroll
   for (int k = 0; k < KG; ++k) {
    const float* pr = part + (k * R + r) * PST;
    const float w = exp2f(pr[64] - ms);
    const float4 v = *reinterpret_cast<const float4*>(pr + 4 * q4);
    a.x += w * v.x;
    a.y += w * v.y;
    a.z += w * v.z;
    a.w += w * v.w;
    l += w * pr[65];
   }
  }
  const uint32_t own = nc_pow2 ? ((uint32_t)r & ncm) : (uint32_t)(r % NC);
  const uint32_t slot = (nc_pow2 ? ((uint32_t)r & ~ncm) : (uint32_t)((r / NC) * NC)) + (uint32_t)crank;
  const uint32_t dst = mapa(rcv + (slot * PST + 4 * q4) * 4, own), mb = mapa(rbar_a, own);
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];" ::"r"(dst),
        "f"(a.x), "f"(a.y), "f"(a.z), "f"(a.w), "r"(mb)
        : "memory");
  if (q4 == 0) {
   const uint32_t d2 = mapa(rcv + (slot * PST + 64) * 4, own);
   asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];" ::"r"(d2), "f"(M),
         "f"(l), "r"(mb)
         : "memory");
  }
 }
 // ---- merge of the owned row (warp: row crank + NC warp), lane = 2 dims; new keys scored first as in swa NKO (the
 // owner of the last token's head-0 row of each KV head writes that head's cache rows)
 float sn[L], vn[L][2];
#pragma unroll
 for (int jn = 0; jn < L; ++jn) sn[jn] = -INFINITY, vn[jn][0] = vn[jn][1] = 0.f;
 if (owner) {
  const float2 q = norm_rope_row(cvt_pair<TI>(oq[0], oq[1]), rope ? scs + otk * HD : nullptr, lane, p.eps);
  const uint32_t q8 = e4m3x2_to_f16x2(f2_to_e4m3x2(q.x, q.y));
  const bool writer = otk == L - 1 && (ohead & 7) == 0;
#pragma unroll
  for (int jn = 0; jn < L; ++jn) {
   if (jn <= otk || writer) {
    float2 kx = norm_rope_row(cvt_pair<TI>(nkr[jn][0], nkr[jn][1]), rope ? scs + jn * HD : nullptr, lane, p.eps);
    const uint16_t kb8 = f2_to_e4m3x2(kx.x * kinv, kx.y * kinv);
    const float2 vx = cvt_pair<TI>(nvr[jn][0], nvr[jn][1]);
    const uint16_t vb8 = f2_to_e4m3x2(vx.x * vinv, vx.y * vinv);
    if (writer) { // the step's new cache rows, written once per (sequence, KV head)
     const long long loc = sloc[jn];
     *reinterpret_cast<uint16_t*>(p.kc + (size_t)loc * 128 + oh * 64 + 2 * lane) = kb8;
     *reinterpret_cast<uint16_t*>(p.vc + (size_t)loc * 128 + oh * 64 + 2 * lane) = vb8;
    }
    if (jn > otk || (p.window && jn <= otk - p.window)) continue;
    const uint32_t k8 = e4m3x2_to_f16x2(kb8), v8 = e4m3x2_to_f16x2(vb8);
    float d = f16lo(q8) * f16lo(k8) + f16hi(q8) * f16hi(k8);
#pragma unroll
    for (int s2 = 16; s2; s2 >>= 1) d += __shfl_xor_sync(0xffffffffu, d, s2);
    sn[jn] = d * ksc;
    vn[jn][0] = f16lo(v8);
    vn[jn][1] = f16hi(v8);
   }
  }
 }
 if (nown > 0) {
  asm volatile(
    "{\n .reg .pred P1;\n W%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], 0;\n @!P1 bra W%=;\n }\n" ::"r"(rbar_a)
    : "memory");
 }
 if (owner) {
  const float* rb = cpart + (size_t)warp * NC * PST;
  float mv = -INFINITY, lv = 0.f;
  if (lane < NC) {
   const float2 ml = *reinterpret_cast<const float2*>(rb + lane * PST + 64);
   mv = ml.x;
   lv = ml.y;
  }
  float2 vp[16];
  if (NC == 16) {
#pragma unroll
   for (int c = 0; c < 16; ++c) vp[c] = *reinterpret_cast<const float2*>(rb + c * PST + 2 * lane);
  }
  float M = mv;
#pragma unroll
  for (int s2 = 16; s2; s2 >>= 1) M = fmaxf(M, __shfl_xor_sync(0xffffffffu, M, s2));
#pragma unroll
  for (int jn = 0; jn < L; ++jn) M = fmaxf(M, sn[jn]);
  const float ms = M == -INFINITY ? 0.f : M;
  const float wv = lane < NC ? exp2f(mv - ms) : 0.f;
  float lsum = wv * lv;
#pragma unroll
  for (int s2 = 16; s2; s2 >>= 1) lsum += __shfl_xor_sync(0xffffffffu, lsum, s2);
  float a0 = 0.f, a1 = 0.f;
#pragma unroll
  for (int jn = 0; jn < L; ++jn) {
   const float w = exp2f(sn[jn] - ms);
   lsum += w;
   a0 += w * vn[jn][0];
   a1 += w * vn[jn][1];
  }
  if (NC == 16) {
#pragma unroll
   for (int c = 0; c < 16; ++c) {
    const float w = __shfl_sync(0xffffffffu, wv, c);
    a0 += w * vp[c].x;
    a1 += w * vp[c].y;
   }
  } else {
#pragma unroll 16
   for (int c = 0; c < NC; ++c) {
    const float w = __shfl_sync(0xffffffffu, wv, c);
    const float2 v = *reinterpret_cast<const float2*>(rb + c * PST + 2 * lane);
    a0 += w * v.x;
    a1 += w * v.y;
   }
  }
  const float inv = lsum > 0.f ? __fdividef(vsc, lsum) : 0.f;
  a0 = __bfloat162float(__float2bfloat16(a0 * inv));
  a1 = __bfloat162float(__float2bfloat16(a1 * inv));
  float ss = a0 * a0 + a1 * a1;
#pragma unroll
  for (int s2 = 16; s2; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);
  const float rs = rsqrtf(ss * (1.f / 64.f) + p.eps);
  const float2 gv = cvt_pair<TI>(gl, gh);
  a0 = a0 * rs * __fdividef(1.f, 1.f + __expf(-gv.x));
  a1 = a1 * rs * __fdividef(1.f, 1.f + __expf(-gv.y));
  const int tok = b * L + otk;
  *reinterpret_cast<__nv_bfloat162*>(p.out + ((size_t)tok * 16 + ohead) * HD + 2 * lane) = __floats2bfloat162_rn(a0, a1);
 }
}
} // namespace swd
// swd host side
#define SWD_NW 4
template <int L, int NW, int KB, typename TI>
static void swd_launch(const swa::Params& p, int B, int NC, cudaStream_t st) {
 auto k = swd::swd_attn<L, NW, KB, TI>;
 const int smem = swd::smem_bytes(p.maxk, L, NW / 2);
 cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
 if (NC > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
 launch_pdl_cluster(k, dim3(B * NC), dim3(NW * 32), smem, st, NC, p);
}
void swd_attn(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor cache_loc, torch::Tensor kc,
       torch::Tensor vc, torch::Tensor page_table, torch::Tensor cache_seqlens, torch::Tensor k_scale,
       torch::Tensor v_scale, int64_t L, int64_t window, double softmax_scale, double eps, int64_t nc,
       int64_t maxk, torch::Tensor reset, torch::Tensor zr, torch::Tensor out) {
 swa::Params p;
 p.zr = zr.numel() ? reinterpret_cast<float4*>(zr.data_ptr<float>()) : nullptr;
 p.zr4 = (int)(zr.numel() / 4);
 p.qkv = qkv.data_ptr();
 p.ld = (int)qkv.stride(0);
 p.pos = pos.data_ptr<int64_t>();
 p.cos_sin = cos_sin.numel() ? cos_sin.data_ptr<float>() : nullptr;
 p.cache_loc = cache_loc.data_ptr<int64_t>();
 p.kc = reinterpret_cast<uint8_t*>(kc.data_ptr());
 p.vc = reinterpret_cast<uint8_t*>(vc.data_ptr());
 p.page_table = page_table.data_ptr<int>();
 p.cache_seqlens = cache_seqlens.data_ptr<int>();
 p.k_scale = k_scale.data_ptr<float>();
 p.v_scale = v_scale.data_ptr<float>();
 p.reset = reset.numel() ? reset.data_ptr<int>() : nullptr;
 p.tl = nullptr;
 p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 p.maxp = (int)page_table.size(1);
 p.page = kc.dim() == 4 ? (int)kc.size(1) : 1;
 p.lp = __builtin_ctz((unsigned)p.page);
 p.window = (int)window;
 p.L = (int)L;
 p.maxk = (int)maxk;
 p.scale_log2 = (float)(softmax_scale * 1.4426950408889634);
 p.eps = (float)eps;
 const int B = (int)cache_seqlens.size(0);
 const int NC = (int)nc;
 TORCH_CHECK(L == 1 && NC >= 2 && NC <= 16 && L * 16 <= NC * SWD_NW, "swd: shape (single-token decode, 2-16 CTAs per sequence, a merge row per warp)");
 auto st = c10::cuda::getCurrentCUDAStream().stream();
 const bool f32 = qkv.scalar_type() == torch::kFloat32;
 // at most one CTA per SM (few sequences): twice the key groups per CTA (the tile chain is the latency there; with
 // two CTAs per SM the bigger CTAs would not stay resident beside the qkv GEMM)
 static int nsm = 0;
 if (!nsm) { int dev; cudaGetDevice(&dev); cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev); }
 const bool wide = (long long)B * NC <= nsm;
 p.etrig = 2LL * B * NC <= nsm ? 1 : 0;
 // work items of KB 16-key blocks: the largest KB that still gives every key group an item
 const int blocks = p.maxk / 16, kgs = (wide ? 2 * SWD_NW : SWD_NW) / 2;
 const int kb = blocks >= 4 * kgs ? 4 : blocks >= 2 * kgs ? 2 : 1;
#define SWD_DEC(L2, KB_)                                                                                           \
  if (wide) { if (f32) swd_launch<L2, 2 * SWD_NW, KB_, float>(p, B, NC, st);                                     \
              else swd_launch<L2, 2 * SWD_NW, KB_, __nv_bfloat16>(p, B, NC, st); }                                \
  else if (f32) swd_launch<L2, SWD_NW, KB_, float>(p, B, NC, st);                                                 \
  else swd_launch<L2, SWD_NW, KB_, __nv_bfloat16>(p, B, NC, st);
 if (kb == 4) { SWD_DEC(1, 4) } else if (kb == 2) { SWD_DEC(1, 2) } else { SWD_DEC(1, 1) }
#undef SWD_DEC
}
// max co-resident clusters of nc CTAs at the footprint of (L, maxk)
int64_t swd_max_clusters(int64_t L, int64_t maxk, int64_t nc) {
 if (L != 1) return 0;
 const int smem = swd::smem_bytes((int)maxk, (int)L, SWD_NW / 2);
 auto k = swd::swd_attn<1, SWD_NW, 4, __nv_bfloat16>;
 if (smem > 227 * 1024) return 0;
 cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
 if (nc > 8) cudaFuncSetAttribute(k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = dim3(nc * 64);
 cfg.blockDim = dim3(SWD_NW * 32);
 cfg.dynamicSmemBytes = smem;
 cudaLaunchAttribute attr[1];
 attr[0].id = cudaLaunchAttributeClusterDimension;
 attr[0].val.clusterDim.x = (unsigned)nc;
 attr[0].val.clusterDim.y = 1;
 attr[0].val.clusterDim.z = 1;
 cfg.attrs = attr;
 cfg.numAttrs = 1;
 int n = 0;
 if (cudaOccupancyMaxActiveClusters(&n, k, &cfg) != cudaSuccess) {
  cudaGetLastError();
  return 0;
 }
 return n;
}
"""
_CPP_SRC = r"""#include <torch/extension.h>
void moe_gemm(int64_t mode, int64_t mt, int64_t ntmax, int64_t stages, int64_t grid, torch::Tensor wq, torch::Tensor wsf, torch::Tensor gs,
       torch::Tensor x, torch::Tensor pos_of_route, torch::Tensor pairs, torch::Tensor npairs, torch::Tensor out, int64_t ksplit, torch::Tensor ws, torch::Tensor tcnt, int64_t wide, torch::Tensor w1p, double eps, torch::Tensor yz);
void moe_finalize(torch::Tensor y, torch::Tensor topk_w, torch::Tensor pos_of_route, torch::Tensor pw, double eps,
         torch::Tensor out, torch::Tensor zc);
void pre_expert_norm(torch::Tensor x, torch::Tensor w1p, double eps, torch::Tensor pos_of_route, torch::Tensor out,
          int64_t rp8, torch::Tensor eoff, torch::Tensor yz, int64_t et);
void moe3_fused(int64_t nmax, int64_t sms, torch::Tensor w13, torch::Tensor w13_gs, torch::Tensor x, torch::Tensor w2,
        torch::Tensor w2_gs, torch::Tensor inter, torch::Tensor y,
        int64_t rp8, torch::Tensor pos_of_route, torch::Tensor pairs, torch::Tensor npairs, torch::Tensor done);
void moe4_fused(int64_t sms, torch::Tensor w13, torch::Tensor w13_gs, torch::Tensor x, torch::Tensor w2,
        torch::Tensor w2_gs, torch::Tensor inter, torch::Tensor y, int64_t rp8, torch::Tensor pos_of_route,
        torch::Tensor pairs, torch::Tensor npairs, torch::Tensor done, int64_t ctr_off, int64_t wide);
void route_norm_cap(torch::Tensor pr, int64_t col0, torch::Tensor bias, double mult, double eps, torch::Tensor local_start,
           torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor pos_of_route, torch::Tensor ecnt,
           torch::Tensor done, int64_t cap, torch::Tensor w1p, double neps, torch::Tensor xout, int64_t rp8,
           torch::Tensor pr_rt);
void moe4_fused_cap(int64_t sms, torch::Tensor w13, torch::Tensor w13_gs, torch::Tensor x, torch::Tensor w2,
          torch::Tensor w2_gs, torch::Tensor inter, torch::Tensor y, int64_t rp8, torch::Tensor pos_of_route,
          torch::Tensor ecnt, int64_t cap, torch::Tensor done, int64_t ctr_off, int64_t wide);
void attn_decode(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
        torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, int64_t L, int64_t window,
        double softmax_scale, int64_t ns, int64_t chunk, torch::Tensor part_o, torch::Tensor part_ml,
        torch::Tensor gate, double eps, torch::Tensor out);
std::vector<int64_t> attn_fwd_occupancy();
void attn_vfy(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
       torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, int64_t L, int64_t window,
       double softmax_scale, int64_t grid, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor slot_info,
       torch::Tensor gate, double eps, torch::Tensor out, int64_t mode);
void attn_dec(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table,
       torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, int64_t L, int64_t window,
       double softmax_scale, int64_t grid, torch::Tensor part_o, torch::Tensor part_ml, torch::Tensor slot_info,
       torch::Tensor gate, double eps, torch::Tensor out);
void qkv_post(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor cache_loc, torch::Tensor kc,
       torch::Tensor vc, torch::Tensor k_scale, torch::Tensor v_scale, double eps, torch::Tensor q8, torch::Tensor reset, torch::Tensor zr);
void route_align(torch::Tensor pr, int64_t col0, torch::Tensor bias, double mult, double eps, torch::Tensor local_start,
        int64_t chunk, torch::Tensor topk_ids, torch::Tensor topk_w, torch::Tensor counter, torch::Tensor done,
        torch::Tensor pos_of_route, torch::Tensor pairs, torch::Tensor npairs, torch::Tensor ecount,
        torch::Tensor eoff, torch::Tensor rwait, int64_t rneed, int64_t conv, torch::Tensor rep, torch::Tensor w1p,
        double neps, torch::Tensor xo);
int64_t dense_gemm_tma(torch::Tensor wq, torch::Tensor x, int64_t N, int64_t sms, torch::Tensor y, torch::Tensor zbuf, torch::Tensor zcnt, bool z, torch::Tensor wr, int64_t nz, int64_t rrows, torch::Tensor rcnt);
void dense_gemm_fx(torch::Tensor wq, torch::Tensor y, torch::Tensor pos, torch::Tensor pw, int64_t N, int64_t sms, torch::Tensor u, torch::Tensor fss);
void dg5_gemm(torch::Tensor w, torch::Tensor x, int64_t N, int64_t sms, torch::Tensor y);
void residual_boundary(torch::Tensor branch, int64_t bcols, torch::Tensor in_w1p, torch::Tensor stream,
           torch::Tensor alpha, torch::Tensor beta, double post_eps, torch::Tensor out_w1p, double pre_eps,
           torch::Tensor stream_out, torch::Tensor out, int64_t sms);
void norm_gate(torch::Tensor o, torch::Tensor gate, double eps, torch::Tensor out);
void residual_boundary_rc(torch::Tensor branch, torch::Tensor in_w1p, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta, double post_eps, torch::Tensor out_w1p, double pre_eps, torch::Tensor stream_out, torch::Tensor out, torch::Tensor r1, torch::Tensor a1, torch::Tensor al1, torch::Tensor be1, int64_t mode, int64_t sms);
void residual_boundary_z(torch::Tensor branch, int64_t bcols, torch::Tensor in_w1p, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta, double post_eps, torch::Tensor out_w1p, double pre_eps, torch::Tensor stream_out, torch::Tensor out, int64_t sms, torch::Tensor zr1, torch::Tensor zr2);
void residual_boundary_fxz(torch::Tensor u, int64_t bcols, torch::Tensor fss, torch::Tensor topk_w, torch::Tensor pos, double fin_eps, torch::Tensor in_w1p, torch::Tensor stream, torch::Tensor alpha, torch::Tensor beta, double post_eps, torch::Tensor out_w1p, double pre_eps, torch::Tensor stream_out, torch::Tensor out, int64_t sms, torch::Tensor zr1, torch::Tensor zr2);
void swa_attn(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, int64_t L, int64_t window, double softmax_scale, double eps, int64_t nc, int64_t maxk, torch::Tensor reset, torch::Tensor zr, torch::Tensor out);
int64_t swa_max_clusters(int64_t L, int64_t maxk, int64_t nc);
void swd_attn(torch::Tensor qkv, torch::Tensor pos, torch::Tensor cos_sin, torch::Tensor cache_loc, torch::Tensor kc, torch::Tensor vc, torch::Tensor page_table, torch::Tensor cache_seqlens, torch::Tensor k_scale, torch::Tensor v_scale, int64_t L, int64_t window, double softmax_scale, double eps, int64_t nc, int64_t maxk, torch::Tensor reset, torch::Tensor zr, torch::Tensor out);
int64_t swd_max_clusters(int64_t L, int64_t maxk, int64_t nc);
"""
_EXT = None

def _ext():
 global _EXT
 if _EXT is None:
  _EXT = load_inline("okc_muse_layer_stk_u14b_md1_hyb_fxr_x3d_dql_lq8_dte_esc1_umg_u168np_l1_pra_mpu1_m4hw_swt_rte_bc8_d18_bte_tl3f_qxfr2_btec2_d20l_pra9", _CPP_SRC, cuda_sources=_CUDA_SRC,
       functions=["swd_attn", "swd_max_clusters", "swa_attn", "swa_max_clusters", "moe_gemm", "moe3_fused", "moe4_fused", "moe_finalize", "pre_expert_norm", "attn_decode", "attn_fwd_occupancy", "attn_vfy", "attn_dec", "qkv_post",
          "route_align", "route_norm_cap", "moe4_fused_cap", "dense_gemm_tma", "dense_gemm_fx", "dg5_gemm", "residual_boundary", "norm_gate", "residual_boundary_rc", "residual_boundary_z", "residual_boundary_fxz"],
       extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
       verbose=False)
 return _EXT
# The local experts: weights repacked into mma.m16n8k16 A-fragment order (lossless: the same E2M1 codes and
# E4M3 block scales, only reordered), activations kept in fragment order per routed position.
# Bit positions (sign, e1, e0, m) of the 8 codes in a thread's 32-bit word for one k16 step, in the order
# R0lo R0hi R1lo R1hi R2lo R2hi R3lo R3hi (R0..R3 = the A fragment registers); the kernel recovers each register
# with a mask, two rotates and a multiply.
_PLACE = [(15, 8, 7, 6), (31, 24, 23, 22), (18, 11, 10, 9), (2, 27, 26, 25),
   (21, 14, 13, 12), (5, 30, 29, 28), (3, 1, 0, 4), (19, 17, 16, 20)]

def _pack_one(w, sf, perm, mt):
 """w uint8 [N, 2048], sf e4m3 [N, 256], perm [N] (packed row -> original row).
    Returns (codes uint8 [U, 64, MT, 32, 16], scales uint8 [U, 64, MT, 8, 8])."""
 n = w.shape[0]
 u = n // (16 * mt)
 w = w[perm]
 codes = torch.stack((w & 0xF, w >> 4), -1).reshape(n, 4096).to(torch.int32)
 c = codes.view(u, mt, 2, 8, 64, 4, 2, 4, 2) # [u][m][row half][g][kc][j][k half][t][elem]
 q = torch.zeros((u, mt, 8, 64, 4, 4), dtype=torch.int32, device=w.device) # [u][m][g][kc][j][t]
 for rh in range(2):
  for kh in range(2):
   for e in range(2):
    code = c[:, :, rh, :, :, :, kh, :, e]
    sb, m2, m1, m0 = _PLACE[2 * (rh + 2 * kh) + e]
    q |= ((code >> 3) & 1) << sb
    q |= ((code >> 2) & 1) << m2
    q |= ((code >> 1) & 1) << m1
    q |= (code & 1) << m0
 packed = q.permute(0, 3, 1, 2, 5, 4).contiguous().view(torch.uint8).view(u, 64, mt, 32, 16)
 s8 = sf.view(torch.uint8)[perm].view(u, mt, 2, 8, 64, 4) # [u][m][row half][g][kc][j]
 scales = s8.permute(0, 4, 1, 3, 2, 5).contiguous().view(u, 64, mt, 8, 8)
 return packed, scales

def _pack_one_kperm(w, sf, perm):
 """moe3's packing (MT = 8, interleaved): as _pack_one, but inside each k64 chunk the mma fragment's (k16 step j,
    k half kh, lane t, element e) is physical column 16 t + 4 j + 2 kh + e, so a lane's 16 values of a row form one
    NVFP4 scale block (block t). Returns uint8 [U, 64, 4096 + 512]: codes [m][lane][16 B], scales [m][g][t][row half]."""
 n, mt = w.shape[0], 8
 u = n // 128
 w = w[perm]
 codes = torch.stack((w & 0xF, w >> 4), -1).reshape(n, 4096).to(torch.int32)
 c = codes.view(u, mt, 2, 8, 64, 4, 4, 2, 2) # [u][m][row half][g][kc][t][j][k half][elem]
 q = torch.zeros((u, mt, 8, 64, 4, 4), dtype=torch.int32, device=w.device) # [u][m][g][kc][j][t]
 for rh in range(2):
  for kh in range(2):
   for e in range(2):
    code = c[:, :, rh, :, :, :, :, kh, e].permute(0, 1, 2, 3, 5, 4)
    sb, m2, m1, m0 = _PLACE[2 * (rh + 2 * kh) + e]
    q |= ((code >> 3) & 1) << sb
    q |= ((code >> 2) & 1) << m2
    q |= ((code >> 1) & 1) << m1
    q |= (code & 1) << m0
 packed = q.permute(0, 3, 1, 2, 5, 4).contiguous().view(torch.uint8).view(u, 64, 4096)
 s8 = sf.view(torch.uint8)[perm].view(u, mt, 2, 8, 64, 4) # [u][m][row half][g][kc][t]
 scales = s8.permute(0, 4, 1, 3, 5, 2).contiguous().view(u, 64, 512)
 return torch.cat((packed, scales), dim=-1).contiguous()

def _pack_moe3(weights):
 w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
 dev = w13.device
 uu = torch.arange(8192 // 128, device=dev)[:, None, None]
 mm = torch.arange(8, device=dev)[None, :, None]
 rr = torch.arange(16, device=dev)[None, None, :]
 # w13 row (unit u, tile m, row r) -> the feature whose STORED index (w2's K-permuted activation layout) is
 # u*64 + m*8 + r%8: a warp's 8 features fill one 16 B core-matrix row per position
 st = uu * 64 + mm * 8 + (rr % 8)
 q = st % 64
 feat = st - q + 16 * ((q >> 1) & 3) + 4 * (q >> 4) + 2 * ((q >> 3) & 1) + (q & 1) # kperm^-1 inside each k64 chunk
 perm1 = torch.where(rr < 8, feat, D_EXPERT + feat).reshape(-1)
 perm2 = torch.arange(D_EXPERT, device=dev)
 return {"w13_k": torch.stack([_pack_one_kperm(w13[e], w13_sf[e], perm1) for e in range(w13.shape[0])]),
    "w2_k": torch.stack([_pack_one_kperm(w2[e], w2_sf[e], perm2) for e in range(w2.shape[0])])}

def _pack_experts(weights, mt):
 w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
 dev = w13.device
 # w13 rows: unit u, tile m, row r: r < 8 gate feature u*8mt + m*8 + r, else the matching up row.
 uu = torch.arange(8192 // (16 * mt), device=dev)[:, None, None]
 mm = torch.arange(mt, device=dev)[None, :, None]
 rr = torch.arange(16, device=dev)[None, None, :]
 feat = uu * 8 * mt + mm * 8 + (rr % 8)
 perm1 = torch.where(rr < 8, feat, D_EXPERT + feat).reshape(-1)
 perm2 = torch.arange(D_EXPERT, device=dev)
 p1, s1, p2, s2 = [], [], [], []
 for e in range(w13.shape[0]):
  a, b = _pack_one(w13[e], w13_sf[e], perm1, mt)
  p1.append(a); s1.append(b)
  a, b = _pack_one(w2[e], w2_sf[e], perm2, mt)
  p2.append(a); s2.append(b)
 # The kernels decode E4M3 scales with a normal-number fast path.
 for sf in (weights["w13_sf"], weights["w2_sf"]):
  b = sf.view(torch.uint8)
  assert bool(((b & 0x78) != 0).all()) and bool(((b & 0x80) == 0).all()), "subnormal/negative block scales"
 out = {"w13_gs": weights["w13_gs"].float().contiguous(), "w2_gs": weights["w2_gs"].float().contiguous()}
 for name, p, s in (("w13", p1, s1), ("w2", p2, s2)):
  p, s = torch.stack(p), torch.stack(s)
  e, u = p.shape[:2]
  out[f"{name}_{mt}"] = torch.cat((p.view(e, u, 64, mt * 512), s.view(e, u, 64, mt * 64)), dim=-1).contiguous()
  del p, s
 return out

def _pack_dense(w):
 """BF16 [N, K] -> mma.m16n8k16 A-fragment order [N/32][K/64][2 tiles][4 k16][32 lanes][8 values] (a lossless
    reordering), as dense.cu streams it."""
 n, k = w.shape
 v = w.contiguous().view(n // 32, 2, 2, 8, k // 64, 4, 2, 4, 2) # [u][m][row half][g][kc][j][k half][t][e]
 return v.permute(0, 4, 1, 5, 3, 7, 6, 2, 8).contiguous().view(torch.uint8).view(-1)
ZSLAB = 12288 + 256 # bytes of a compressed slab (dense.cu)
ZSLAB_MAX_ESCAPES = 27
# 12-bit form only above 32 MB of weights: the bandwidth-bound GEMMs gain, the 8.4-16.8 MB latency-bound ones lose.
ZDENSE_MIN_BYTES = 32 << 20
# Up to 32 tokens the 12-bit form wins on units with rare escapes (each escape costs its warp a pass over the token
# rows); escape-heavy units (a suffix, _mixed_units) stream raw in the same launch.
ZDENSE_MAX_TOKENS = 32
ZDENSE_UNIT_MAX_ESCAPES = 4.0

def _unit_escapes(z, k):
 """The mean escape count per slab of each 32-row unit of a 12-bit weight (from the slab headers)."""
 hdr = z.view(-1, ZSLAB)[:, 12288:12288 + 16].contiguous().view(torch.int32)
 return hdr.sum(1).float().view(-1, k // 256).mean(1)

def _mixed_units(z, k):
 """Units [0, nz) stream 12-bit; from the first unit averaging > ZDENSE_UNIT_MAX_ESCAPES escapes per slab on, raw
    (router low parts ~9 per slab, Gaussian rows ~1): there the serial escape passes cost more than the 3.5 KB saved."""
 bad = (_unit_escapes(z, k) > ZDENSE_UNIT_MAX_ESCAPES).nonzero()
 return int(bad[0]) if bad.numel() else z.numel() // ZSLAB // (k // 256)

def _compress_dense(packed, n, k):
 """Lossless 12-bit form of _pack_dense's output, per slab (32 rows x 256 k, 16 KB raw -> ZSLAB bytes): 8 KB of
    sign | mantissa bytes, 4 KB of 4-bit exponent codes (word of a lane's 8 values: bits 4r.. = value 2r, bits
    16 + 4r.. = value 2r + 1), a 256 B header. Per 32-row unit an exponent base: code c in 1..15 is exponent base + c,
    code 0 an escape, decoded as 2^(base - 127), whose exact value the kernel restores from the header
    (chunk << 16 | row << 8 | k, the BF16 bits). None if a slab has more escapes than the header holds (raw then)."""
 dev = packed.device
 v = packed.view(torch.int16).to(torch.int32) & 0xFFFF
 units, per_unit = n // 32, (k // 64) * 2048
 v = v.view(units, per_unit)
 e = (v >> 7) & 0xFF
 hist = torch.zeros(units, 256, dtype=torch.int64, device=dev)
 hist.scatter_add_(1, e.long(), torch.ones_like(e, dtype=torch.int64))
 cs = torch.nn.functional.pad(torch.cumsum(hist, 1), (1, 0))
 lo = torch.argmax(cs[:, 16:257] - cs[:, 1:242], 1) + 1 # the 15-exponent window lo .. lo + 14 with most values
 base = (lo - 1).to(torch.int32)
 code = e - base[:, None]
 ok = (code >= 1) & (code <= 15)
 code = torch.where(ok, code, torch.zeros_like(code))
 smb = torch.where(ok, ((v >> 8) & 0x80) | (v & 0x7F), torch.zeros_like(v))
 nsl = k // 256
 slabs = units * nsl
 bad = (~ok).view(slabs, 8192)
 counts = bad.sum(1)
 if int(counts.max()) > ZSLAB_MAX_ESCAPES:
  return None
 code = code.view(slabs, 1024, 8).long()
 words = torch.zeros(slabs, 1024, dtype=torch.int64, device=dev)
 for r in range(4):
  words |= code[:, :, 2 * r] << (4 * r)
  words |= code[:, :, 2 * r + 1] << (16 + 4 * r)
 words = words.to(torch.int32).view(torch.uint8).view(slabs, 4096)
 # header ints: [0:4] escapes per k64 chunk, [4:8] their prefix ends, [8 + 2e, 9 + 2e] escape e (by chunk), [62] base
 hdr = torch.zeros(slabs, 64, dtype=torch.int32, device=dev)
 per_chunk = bad.view(slabs, 4, 2048).sum(2).to(torch.int32)
 hdr[:, 0:4] = per_chunk
 hdr[:, 4:8] = torch.cumsum(per_chunk, 1).to(torch.int32)
 idx = bad.nonzero() # sorted by slab, then value index (so by chunk)
 if idx.numel():
  sl, off = idx[:, 0], idx[:, 1]
  rank = torch.arange(sl.numel(), device=dev) - torch.nn.functional.pad(torch.cumsum(counts, 0), (1, 0))[sl]
  # value index -> fragment order [chunk][m][j][g][t][k half][row half][e] -> row in unit, k in chunk
  c, rem = off // 2048, off % 2048
  m, j, lane, i = rem // 1024, (rem // 256) % 4, (rem // 8) % 32, rem % 8
  g, t, kh, rh, el = lane // 4, lane % 4, i // 4, (i // 2) % 2, i % 2
  row = m * 16 + rh * 8 + g
  kc = j * 16 + kh * 8 + t * 2 + el
  hdr[sl, 8 + 2 * rank] = ((c << 16) | (row << 8) | kc).to(torch.int32)
  hdr[sl, 9 + 2 * rank] = v.view(slabs, 8192)[sl, off] # the exact BF16 bits
 hdr[:, 62] = base.repeat_interleave(nsl)
 out = torch.cat((smb.view(slabs, 8192).to(torch.uint8), words, hdr.view(torch.uint8)), 1).contiguous()
 assert out.shape[1] == ZSLAB
 return out

def _dense(state, name, x, n, y, zbuf=None, zcnt=None, rrows=0, rcnt=None, sms=0, lean=False, qxf=False):
 """y (FP32, zeroed, or zbuf: zeroed by this launch) += x . W^T on the stream-K GEMM (12-bit weights if they
    compressed). rrows / rcnt: router-early mode for the last rrows rows (returns True if the launch uses it)."""
 # 12-bit while weights dominate SM ingest (12 KB of weights vs 512 B per token); units from zdense_nz on stream raw
 w = state["zdense"].get(name) if x.shape[0] <= ZDENSE_MAX_TOKENS else None
 nob = state["no_rope"]
 return bool(_ext().dense_gemm_tma(state["packed"][name] if w is None else w, x, n, sms or state["num_sms"], y,
          nob if zbuf is None else zbuf, nob if zcnt is None else zcnt, w is not None,
          state["packed"][name], state["zdense_nz"].get(name, n // 32), rrows | ((1 << 30) if lean else 0) | ((1 << 29) if qxf else 0),
          nob if rcnt is None else rcnt))

def _gemm(x, w):
 return _bf16_gemm_dispatch_impl(x, w, None)
# dg5 (wgmma, cluster k-split reduced through DSMEM, TMA weights from the original tensors, PDL prefetch, one 128-token
# block): out-of-bounds token rows cost wgmma time, so a block must be >= 3/4 full (DG5_MIN_TOKENS); a second block would
# re-stream the weights. It is the fallback of the K >= DG5_MIN_K projections (qkv, pooler + router, unpooler) at
# DG5_MIN_TOKENS..DG5_MAX_TOKENS when rqx has no grid (rqx runs first, see _proj), and the o projection's engine where
# rqx's token tile would not be smaller than dg5's 128-token blocks (97..128 and 193..DG5_O_MAX tokens).
DG5_BLOCK = 128
DG5_MIN_TOKENS = DG5_BLOCK * 3 // 4
DG5_MAX_TOKENS = DG5_BLOCK
DG5_MIN_K = 4096
DG5_PROJ = ("qkv", "pool", "unpool")
# o projection (K = 1024, 16.8 MB, mostly prefetched under PDL before the attention ends): dg5 up to DG5_O_MAX tokens, above
# 128 in one 256-token tile pass (cost model in dg5_gemm), cheaper than cuBLAS's pipeline fill.
DG5_O = ("o",)
DG5_O_MAX = 2 * DG5_BLOCK
# ---- UX: the unpooler (BF16 rows) above 128 tokens on an own SS-wgmma GEMM with PDL ----
# (a fallback: _proj takes rqx first; UX runs at 129..256 tokens only when the unpooler's weights do not pack to rqx's
# exact 12 bits, and its one-wave bound (tiles x row blocks <= SMs) stops it above 256)
# 128-token x 128-row tiles, 2 consumer warpgroups, 2-CTA clusters sharing the weight tile by TMA multicast, the
# first ring round of weights issued before griddepcontrol.wait, the dependents launched after the last load is issued.
# Its body is ~15% slower than cuBLASLt's nvjet standalone, but the PDL overlap with the expert finalize / boundary
# kernels it sits between pays more (256-token unpooler -2.3..-2.5 us in-layer). Token tiles >= 7/8 full. (The pooler + router
# on the same engine, FP32 rows, loses: its body is >= 7 us behind nvjet there.)
_UX_SRC = r"""namespace ux { // (appended to the rqx extension: its includes, Tmap, wait_, expect_, tile_, desc_, map_)
using rqx::Tmap; using rqx::wait_; using rqx::expect_; using rqx::tile_; using rqx::desc_;
__device__ __forceinline__ void tile_mc_(uint32_t dst, const Tmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
 asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5, %6;\n"
       :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "h"((uint16_t)3), "l"(pol) : "memory");
}
__device__ __forceinline__ void cl_sync_() { asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_(float (&D)[N / 2], uint64_t da, uint64_t db, int scd);
@@WG@@
struct P { int M, N, K; void* out; };
// y[M][N] = x[M][K] . W[N][K]^T; CTA tile BM tokens x BN weight rows, cluster of 2 CTAs sharing the weight tile (each
// loads half, multicast); consumer warpgroup g: tokens [g BM / 2, (g + 1) BM / 2) as m64 waves
template <int BM, int BN, int NST>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1) ux_k(const __grid_constant__ Tmap xm, const __grid_constant__ Tmap wm,
                                    const __grid_constant__ Tmap om, const P p) {
 constexpr int MW = BM / 128, AB = BM * 128, STB = AB + BN * 128, WP = BN / 2;
 static_assert(WP % 8 == 0, "multicast halves are whole 1 KB swizzle atoms");
 extern __shared__ __align__(1024) unsigned char smem_raw[];
 const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw), sb = (sraw + 1023u) & ~1023u;
 unsigned char* gb = smem_raw + (sb - sraw);
 const uint32_t full0 = sb + NST * STB, empty0 = full0 + 8 * NST;
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int mt = (p.M + BM - 1) / BM, tn = blockIdx.x / mt, tm = blockIdx.x % mt;
 const int tok0 = tm * BM, row0 = tn * BN, NU = p.K >> 6;
 uint32_t rank;
 asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
 if (tid == 256) {
  for (int i = 0; i < NST; ++i) {
   asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(full0 + 8 * i) : "memory");
   asm volatile("mbarrier.init.shared.b64 [%0], 4;" :: "r"(empty0 + 8 * i) : "memory"); // 2 warpgroups x 2 CTAs
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 cl_sync_();
 if (warp >= 8) { // producer: weights (half, multicast) of the first ring round before the wait
  if (warp == 8 && lane == 0) {
   uint64_t pw, px;
   asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pw));
   asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
   auto ldw = [&](int i, int s) { tile_mc_(sb + s * STB + AB + rank * WP * 128, &wm, i * 64, row0 + rank * WP, full0 + 8 * s, pw); };
   for (int i = 0; i < NU && i < NST; ++i) {
    expect_(full0 + 8 * i, STB);
    ldw(i, i);
   }
   asm volatile("griddepcontrol.wait;" ::: "memory");
   for (int i = 0; i < NU; ++i) {
    const int s = i % NST;
    if (i >= NST) {
     wait_(empty0 + 8 * s, ((i / NST) - 1) & 1);
     expect_(full0 + 8 * s, STB);
     ldw(i, s);
    }
    tile_(sb + s * STB, &xm, i * 64, tok0, full0 + 8 * s, px);
   }
   asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  }
  __syncwarp();
  cl_sync_();
  return;
 }
 const int wg = warp >> 2, wq = warp & 3, g = lane >> 2, c = lane & 3;
 float acc[MW][BN / 2];
 for (int i = 0; i < NU; ++i) {
  const int s = i % NST;
  wait_(full0 + 8 * s, (i / NST) & 1);
  const uint32_t st = sb + s * STB;
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
   for (int w = 0; w < MW; ++w) wg_<BN>(acc[w], desc_(st + (wg * MW + w) * 8192 + j * 32), desc_(st + AB + j * 32), i | j);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
  if ((tid & 127) == 0) // the slot is free in both CTAs once both CTAs' warpgroups are done with it
   for (int q = 0; q < 2; ++q)
    asm volatile("{\n.reg .b32 ra;\nmapa.shared::cluster.u32 ra, %0, %1;\nmbarrier.arrive.shared::cluster.b64 _, [ra];\n}"
          :: "r"(empty0 + 8 * s), "r"(q) : "memory");
 }
#pragma unroll
 for (int w = 0; w < MW; ++w)
#pragma unroll
  for (int q = 0; q < BN / 2; ++q) asm volatile("" : "+f"(acc[w][q]) :: "memory");
 // BF16 rows: [BN / 64 boxes][BM rows][128 B] staging in the idle ring, 16-byte chunk q of row r at q ^ (r % 8)
 asm volatile("bar.sync 1, 256;" ::: "memory");
#pragma unroll
 for (int w = 0; w < MW; ++w) {
  const int tr = (wg * MW + w) * 64 + wq * 16 + g;
#pragma unroll
  for (int j = 0; j < BN / 8; ++j) {
   const int col = 8 * j + 2 * c, bx = col >> 6, ch = (col & 63) >> 3;
   *reinterpret_cast<__nv_bfloat162*>(gb + bx * BM * 128 + tr * 128 + ((ch ^ (tr & 7)) << 4) + 4 * c) =
     __floats2bfloat162_rn(acc[w][4 * j], acc[w][4 * j + 1]);
   *reinterpret_cast<__nv_bfloat162*>(gb + bx * BM * 128 + (tr + 8) * 128 + ((ch ^ ((tr + 8) & 7)) << 4) + 4 * c) =
     __floats2bfloat162_rn(acc[w][4 * j + 2], acc[w][4 * j + 3]);
  }
 }
 asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
 asm volatile("bar.sync 1, 256;" ::: "memory");
 if (tid == 0) {
  for (int bx = 0; bx < BN / 64; ++bx)
   asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
         :: "l"(&om), "r"(row0 + 64 * bx), "r"(tok0), "r"(sb + (uint32_t)(bx * BM * 128)) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
 }
 cl_sync_();
}
template <int BM, int BN, int NST>
static int go_(torch::Tensor x, torch::Tensor w, torch::Tensor out) {
 constexpr int SMEM = 1024 + NST * (BM + BN) * 128 + 16 * NST;
 auto k = ux_k<BM, BN, NST>;
 static bool once = false;
 if (!once) { cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM); once = true; }
 P p{(int)x.size(0), (int)w.size(0), (int)x.size(1), out.data_ptr()};
 const int mt = (p.M + BM - 1) / BM, nt = p.N / BN;
 if (p.N % BN || mt % 2) return -4;
 Tmap xm, wm, om;
 int r = rqx::map_(&xm, x.data_ptr(), p.K, p.M, BM, false);
 r |= rqx::map_(&wm, w.data_ptr(), p.K, p.N, BN / 2, false);
 r |= rqx::map_(&om, out.data_ptr(), p.N, p.M, BM, false);
 if (r) return r;
 cudaLaunchConfig_t lc = {};
 cudaLaunchAttribute at[1];
 at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 at[0].val.programmaticStreamSerializationAllowed = 1;
 lc.gridDim = dim3(mt * nt); lc.blockDim = dim3(384); lc.dynamicSmemBytes = SMEM;
 lc.stream = at::cuda::getCurrentCUDAStream(); lc.attrs = at; lc.numAttrs = 1;
 return cudaLaunchKernelEx(&lc, k, xm, wm, om, p) == cudaSuccess ? 0 : -1;
}
} // namespace ux
int64_t ux_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t cfg) {
 TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && w.scalar_type() == torch::kBFloat16 && x.size(1) == w.size(1) && x.size(1) % 64 == 0
       && out.size(0) == x.size(0) && out.size(1) == w.size(0) && x.is_contiguous() && w.is_contiguous() && out.is_contiguous()
       && out.scalar_type() == torch::kBFloat16, "ux: shapes");
 switch (cfg) {
  case 0: return ux::go_<128, 128, 6>(x, w, out); // BF16 rows (unpooler)
 }
 return -3;
}
"""
UX_SITES = ('unpool',)
UX_TILE = {"unpool": (0, 128)} # site -> (cfg, token tile)

def _ux_wgmma(n):
 """ux::wg_<n>: wgmma.mma_async m64n<n>k16 f32 += bf16 x bf16, both operands by smem descriptor"""
 h = n // 2
 d, o = ", ".join("%%%d" % i for i in range(h)), ", ".join('"+f"(D[%d])' % i for i in range(h))
 return ("template <> __device__ __forceinline__ void wg_<%d>(float (&D)[%d], uint64_t da, uint64_t db, int scd) {\n"
    "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\nwgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 "
    "{%s}, %%%d, %%%d, p, 1, 1, 0, 0;\\n}\\n\"\n    : %s : \"l\"(da), \"l\"(db), \"r\"(scd));\n}\n") % (
   n, h, h + 2, n, d, h, h + 1, o)

def _ux(state, x, w, name, out_dtype):
 cfg, bm = UX_TILE[name]
 m, nt = x.shape[0], -(-x.shape[0] // bm)
 if name not in UX_SITES or 8 * m < 7 * bm * nt or nt * w.shape[0] // 128 > state["num_sms"]:
  return None
 y = torch.empty((m, w.shape[0]), dtype=out_dtype, device=x.device)
 return y if _rqxext().ux_run(x, w, y, cfg) == 0 else None

def _proj(state, x, w, name, out_dtype=torch.bfloat16, bf=False):
 """y = x . W^T (W BF16 [N, K] as given) above the stream-K GEMM's token range."""
 r = state["rqx"].get(name) if (name in ("unpool", "qkv") or (name == "o" and x.shape[0] <= max(RQX_NTS) and min(t for t in RQX_NTS if t >= x.shape[0]) < -(-x.shape[0] // DG5_BLOCK) * DG5_BLOCK) or (name == "pool" and x.shape[0] <= DG5_BLOCK)) else None
 if name == "o" and r is not None:
  bf = True
 G = _rqx_grid(r, x.shape[0], state["num_sms"]) if r is not None else None
 if G is not None:
  # FP32 out (the K-split partials are summed in FP32), or bf (the qkv rows VJA reads, token tiles >= 64): BF16 rows,
  # the partials reduce-added in BF16 by TMA. A block has <= G / NB + 2 contributors (equal stream-K ranges, G <= SMs:
  # <= 7 for qkv on 132 SMs): measured rel L2 3.8e-3 vs FP64 (one BF16 rounding of FP32 sums: 1.7e-3)
  bf = (bf or (x.shape[0] > DG5_BLOCK and out_dtype == torch.bfloat16)) and RQB and x.shape[0] > 32
  y = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16 if bf else torch.float32, device=x.device)
  _rqx_run(r, x, y, G)
  return y
 if x.shape[0] > DG5_BLOCK and name in UX_TILE:
  y = _ux(state, x, w, name, torch.bfloat16)
  if y is not None:
   return y
 if (DG5_MIN_TOKENS <= x.shape[0] <= DG5_MAX_TOKENS and x.shape[1] >= DG5_MIN_K and name in DG5_PROJ) or (
    name in DG5_O and DG5_MIN_TOKENS <= x.shape[0] <= DG5_O_MAX):
  y = torch.empty((x.shape[0], w.shape[0]), dtype=out_dtype, device=x.device)
  _ext().dg5_gemm(w, x, w.shape[0], state["num_sms"], y)
  return y
 tm = _lt_plan(state, name, w, x.shape[0], out_dtype == torch.float32) if name in state["lt_w"] and \
 x.shape[0] > DG5_BLOCK else None
 if tm is not None:
  y = torch.empty((x.shape[0], w.shape[0]), dtype=out_dtype, device=x.device)
  lay = _lt_layout(tm, out_dtype == torch.float32)
  _ltext().lt_run(x, state["lt_wt"][name] if lay & 2 else w, y, state["lt_ws"], lay, _lt_cfg(tm))
  return y
 if out_dtype == torch.float32:
  return torch.mm(x, w.t(), out_dtype=torch.float32)
 return _gemm(x, w)
# ---- SXQ: the qkv projection at SXQ_MIN..256 tokens on eat_proj v27's sx engine (internal; see CREDITS) ----
# SS wgmma m64n144k16 with 64 TOKENS as A and 144 weight rows as B (weights pre-packed per tile as contiguous
# pre-swizzled 64-k units, one 1-D bulk copy per stage; x by one 3-D TMA box per stage), K split over SXQ_S CTAs (each
# zeroes a 1/S token slice of its tile, release counter + smem flag, then one BF16 TMA reduce-add of its partial tile).
# PDL: the weight copies of the first ring round are issued before griddepcontrol.wait; the trigger comes first.
_SXQ_SRC = r"""namespace sxq { // (appended to the rqx extension's source: its includes, wait_, desc_ and Enc)
using rqx::wait_;
using rqx::desc_;
constexpr int BR = 144, NST = 8, S = 2, PW = 2, BN = 64, WB = BR * 128, XB = BN * 128, STB = WB + XB;
constexpr int NTH = 128 + 32 * PW + 32;
@@WG@@
struct P { const uint8_t* w; void* out; int M, N, K, ny; int* cnt; };
__global__ void __launch_bounds__(NTH, 1) sx_k(const __grid_constant__ CUtensorMap xm, const __grid_constant__ CUtensorMap om64, const __grid_constant__ CUtensorMap om16, const P p) {
 extern __shared__ __align__(1024) unsigned char smem_raw[];
 const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw), sb = (sraw + 1023u) & ~1023u;
 unsigned char* gb = smem_raw + (sb - sraw);
 const uint32_t full0 = sb + NST * STB, empty0 = full0 + 8 * NST, zflag = empty0 + 8 * NST;
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int ty = blockIdx.x % p.ny, q = blockIdx.x / p.ny, rank = q % S, tile = q / S;
 const int row0 = tile * BR, tok0 = ty * BN, U = p.K >> 6;
 const int u0 = rank * U / S, NU = (rank + 1) * U / S - u0;
 const uint8_t* wsrc = p.w + ((size_t)tile * U + u0) * WB;
 if (tid == 128) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  for (int i = 0; i < NST; ++i) {
   asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(full0 + 8 * i), "r"(1) : "memory");
   asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(empty0 + 8 * i), "r"(1) : "memory");
  }
  asm volatile("st.shared.u32 [%0], 0;" :: "r"(zflag) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  asm volatile("prefetch.tensormap [%0];" :: "l"(&xm) : "memory");
  uint64_t pw;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
  for (int i = 0; i < NU && i < NST; ++i) {
   asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(full0 + 8 * i), "r"(WB + XB) : "memory");
   asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
         :: "r"(sb + i * STB), "l"(wsrc + (size_t)i * WB), "r"(WB), "r"(full0 + 8 * i), "l"(pw) : "memory");
  }
 }
 __syncthreads();
 if (warp == 4 + PW) { // zeroing warp: this CTA's 1/S token slice of the output tile, then the tile's counter
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int cols = min(BR, p.N - row0), rs = BN / S, r0 = tok0 + rank * rs, r1 = min(tok0 + (rank + 1) * rs, p.M);
  __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(p.out);
  for (int e = lane; e < max(0, r1 - r0) * (cols / 8); e += 32)
   asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};" :: "l"(ob + (size_t)(r0 + e / (cols / 8)) * p.N + row0 + (e % (cols / 8)) * 8), "r"(0) : "memory");
  asm volatile("fence.proxy.async.global;" ::: "memory");
  __syncwarp();
  if (lane == 0) {
   int* c0p = p.cnt + 2 * (tile * p.ny + ty);
   asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(c0p) : "memory");
   int c = 0;
   for (int it = 0; it < (1 << 22); ++it) {
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(c) : "l"(c0p) : "memory");
    if (c >= S) break;
    __nanosleep(64);
   }
   if (c < S) asm volatile("trap;");
   asm volatile("fence.proxy.async.global;" ::: "memory");
   asm volatile("st.release.cta.shared.u32 [%0], 1;" :: "r"(zflag) : "memory");
   if (atomicAdd(c0p + 1, 1) == S - 1) { c0p[0] = 0; c0p[1] = 0; }
  }
  return;
 }
 if (warp >= 4) { // producer warps: warp q issues stages i = q (mod PW); first ring round weights issued pre-barrier
  if (lane == 0) {
   const int qw = warp - 4;
   uint64_t pw, px;
   asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pw));
   asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(px));
   const uint32_t xb = XB; // the full box (rows past M are zero-filled and counted)
   asm volatile("griddepcontrol.wait;" ::: "memory");
   for (int i = qw; i < NU; i += PW) {
    const int slot = i % NST;
    if (i >= NST) {
     wait_(empty0 + 8 * slot, ((i / NST) - 1) & 1);
     asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(full0 + 8 * slot), "r"(WB + xb) : "memory");
     asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
           :: "r"(sb + slot * STB), "l"(wsrc + (size_t)i * WB), "r"(WB), "r"(full0 + 8 * slot), "l"(pw) : "memory");
    }
    asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3, %4}], [%5], %6;"
          :: "r"(sb + slot * STB + WB), "l"(&xm), "r"(0), "r"(tok0), "r"(u0 + i), "r"(full0 + 8 * slot), "l"(px) : "memory");
   }
  }
  return;
 }
 // consumer warpgroup
 const int wq = warp & 3;
 float acc[BR / 2];
 for (int i = 0; i < NU; ++i) {
  const int slot = i % NST;
  wait_(full0 + 8 * slot, (i / NST) & 1);
  const uint32_t st = sb + slot * STB;
  asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
#pragma unroll
  for (int j = 0; j < 4; ++j) wg144_(acc, desc_(st + WB + j * 32), desc_(st + j * 32), i | j);
  asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
  asm volatile("wgmma.wait_group.sync.aligned 1;" ::: "memory");
  if (i >= 1 && i - 1 + NST < NU && tid == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(empty0 + 8 * ((i - 1) % NST)) : "memory");
 }
 asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
#pragma unroll
 for (int qq = 0; qq < BR / 2; ++qq) asm volatile("" : "+f"(acc[qq]) :: "memory");
 // epilogue: BF16 partial tile -> smem [BN][BR] -> one TMA reduce-add into the zeroed output
 asm volatile("bar.sync 1, 128;" ::: "memory");
 const int lr = lane & 7, mi = lane >> 3, tok = wq * 16 + 8 * (mi & 1) + lr;
#pragma unroll
 for (int jj = 0; jj < BR / 16; ++jj) {
  const int j = 2 * jj;
  uint32_t r0, r1, r2, r3;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r0) : "f"(acc[4 * j + 1]), "f"(acc[4 * j]));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r1) : "f"(acc[4 * j + 3]), "f"(acc[4 * j + 2]));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r2) : "f"(acc[4 * j + 5]), "f"(acc[4 * j + 4]));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r3) : "f"(acc[4 * j + 7]), "f"(acc[4 * j + 6]));
  const uint32_t a = jj < 8
    ? (sb + (jj >> 2) * (BN * 128) + tok * 128 + ((((2 * (jj & 3) + (mi >> 1)) ^ (tok & 7))) << 4))
    : (sb + 2 * (BN * 128) + tok * 32 + ((((mi >> 1) ^ ((tok >> 2) & 1))) << 4));
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};"
        :: "r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
 }
 asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
 asm volatile("bar.sync 1, 128;" ::: "memory");
 if (tid == 0) {
  uint32_t f = 0;
  for (int it = 0; it < (1 << 24) && !f; ++it) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(f) : "r"(zflag) : "memory");
  if (!f) asm volatile("trap;");
  asm volatile("fence.proxy.async.global;" ::: "memory");
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
        :: "l"(&om64), "r"(row0), "r"(tok0), "r"(sb) : "memory");
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
        :: "l"(&om64), "r"(row0 + 64), "r"(tok0), "r"(sb + BN * 128) : "memory");
  asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];"
        :: "l"(&om16), "r"(row0 + 128), "r"(tok0), "r"(sb + 2 * BN * 128) : "memory");
  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
  asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  asm volatile("fence.proxy.async.global;" ::: "memory");
 }
}
static rqx::Enc enc_() {
 static rqx::Enc fn = nullptr;
 if (!fn) { cudaDriverEntryPointQueryResult q; cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q); }
 return fn;
}
constexpr size_t SMEM = 1024 + (size_t)NST * STB + 16 * NST + 16;
} // namespace sxq
// query: 0 = run; 1 = co-resident CTAs on the device
int64_t sxq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t query) {
 using namespace sxq;
 static bool once = false;
 if (!once) { cudaFuncSetAttribute(sx_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM); once = true; }
 if (query) {
  int nb = 0, sms = 0, dev = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, sx_k, NTH, SMEM);
  cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  cudaGetLastError();
  return (int64_t)nb * sms;
 }
 P p;
 p.w = (const uint8_t*)w.data_ptr(); p.out = out.data_ptr(); p.M = x.size(0); p.K = x.size(1); p.N = out.size(1);
 p.ny = (p.M + BN - 1) / BN; p.cnt = cnt.data_ptr<int>();
 const int tiles = (p.N + BR - 1) / BR;
 TORCH_CHECK(x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16 && p.K % 128 == 0 && p.N % 8 == 0
       && w.numel() == (int64_t)tiles * BR * p.K && cnt.numel() >= 2 * tiles * p.ny, "sxq: shapes");
 CUtensorMap xm, om64, om16;
 { // x as [K/64][M][64]: box {64, BN rows, 1}; rows past M read as zero
  cuuint64_t dims[3] = {64, (cuuint64_t)p.M, (cuuint64_t)(p.K / 64)};
  cuuint64_t strides[2] = {(cuuint64_t)p.K * 2, 128};
  cuuint32_t box[3] = {64, (cuuint32_t)BN, 1}, es[3] = {1, 1, 1};
  TORCH_CHECK(enc_()(&xm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), dims, strides, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "sxq: x map");
 }
 { // out [M][N] BF16: two 64-col SW128 slabs + one 16-col SW32 slab (OOB rows / cols clipped)
  cuuint64_t dims[2] = {(cuuint64_t)p.N, (cuuint64_t)p.M};
  cuuint64_t strides[1] = {(cuuint64_t)p.N * 2};
  cuuint32_t b64[2] = {64, (cuuint32_t)BN}, b16[2] = {16, (cuuint32_t)BN}, es[2] = {1, 1};
  TORCH_CHECK(enc_()(&om64, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, p.out, dims, strides, b64, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
           CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "sxq: out64 map");
  TORCH_CHECK(enc_()(&om16, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, p.out, dims, strides, b16, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
           CU_TENSOR_MAP_SWIZZLE_32B, CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS, "sxq: out16 map");
 }
 cudaLaunchConfig_t lc = {};
 cudaLaunchAttribute at[1];
 at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 at[0].val.programmaticStreamSerializationAllowed = 1;
 lc.gridDim = dim3(tiles * S * p.ny); lc.blockDim = dim3(NTH); lc.dynamicSmemBytes = SMEM;
 lc.stream = at::cuda::getCurrentCUDAStream(); lc.attrs = at; lc.numAttrs = 1;
 return cudaLaunchKernelEx(&lc, sx_k, xm, om64, om16, p) == cudaSuccess ? 0 : -1;
}
"""

def _sxq_wgmma():
 d = ", ".join("%%%d" % i for i in range(72))
 outs = ", ".join('"+f"(D[%d])' % i for i in range(72))
 return ("__device__ __forceinline__ void wg144_(float (&D)[72], uint64_t da, uint64_t db, int scd) {\n"
    "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%74, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n144k16.f32.bf16.bf16 {%s}, %%72, %%73, p, 1, 1, 0, 0;\\n}\\n\"\n"
    "    : %s : \"l\"(da), \"l\"(db), \"r\"(scd));\n}\n") % (d, outs)

def _sxqext():
 return _rqxext() # (sx is built into the rqx extension)
SXQ_BR, SXQ_S, SXQ_BN = 144, 2, 64
# from this many tokens the qkv projection runs on sx (below: rqx / dg5 up to 128); one co-resident wave required
SXQ_MIN_TOKENS = 129
# at most this many token tiles of SXQ_BN rows: prepare() sizes sx's tile counters for them (sxq_run checks cnt.numel() >=
# 2 x weight tiles x token tiles); a 5th tile would also break the one-wave test below for this layer's 16 weight tiles
SXQ_MAX_TILES = 4

def _sxq_pack(w):
 """W [N, K] BF16 -> [tiles][K/64][BR][64] BF16, 128B swizzle (16-byte chunk c of row r at c ^ (r % 8))."""
 N, K = w.shape
 tiles = -(-N // SXQ_BR)
 wp = torch.zeros(tiles * SXQ_BR, K, dtype=w.dtype, device=w.device)
 wp[:N] = w
 t = wp.view(tiles, SXQ_BR, K // 64, 8, 8).permute(0, 2, 1, 3, 4)
 r = torch.arange(SXQ_BR, device=w.device).view(SXQ_BR, 1)
 ch = torch.arange(8, device=w.device).view(1, 8)
 idx = (ch ^ (r % 8)).view(1, 1, SXQ_BR, 8, 1).expand(tiles, K // 64, SXQ_BR, 8, 8)
 return torch.gather(t, 3, idx).contiguous(), tiles

def _sxq(state, x, w):
 """qkv rows (BF16) on sx if this token count is in its range and its grid is one co-resident wave, else None."""
 m = x.shape[0]
 q = state.get("sxq")
 if q is None or m < SXQ_MIN_TOKENS or m > SXQ_MAX_TILES * SXQ_BN or x.shape[1] % 128:
  return None
 ny = -(-m // SXQ_BN)
 # one co-resident wave, and token tiles >= 80% full (each streams its weight tile again: 136 tokens = 3 tiles at 71%
 # measured -1% vs cuBLAS; 160 at 83% +1%)
 if q["tiles"] * SXQ_S * ny > q["occ"] or 5 * q["tiles"] * SXQ_S * ny < 4 * q["occ"] or 5 * m < 4 * SXQ_BN * ny:
  return None
 y = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=x.device)
 assert _sxqext().sxq_run(q["w"], x, y, q["cnt"], 0) == 0
 return y

def _res_coeffs(gate):
 """MuseSpark1xNormPreservingResidualConnection (temperature 0.3, eps 1e-3): new = alpha * stream + beta * branch."""
 w = gate.float() / 0.3
 beta = torch.sigmoid(w)
 alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-3))
 return alpha.contiguous(), beta.contiguous()
# DK: the T <= 32 dense projections on sk2 (from vjeux/okc-2026, Apache-2.0: swapped-operand mma.sync GEMM, each CTA owns
# R output rows over the whole K, so no cross-CTA reduction and FP32 rows are written directly; weights in its own
# lossless 12-bit tile-unit form (exact escape corrections), streamed stage-major through a ~200 KB ring, 1 CTA per SM).
# PDL: DK_PDL weight stages are issued before griddepcontrol.wait.
_dk_CUDA_SRC = r"""#include <ATen/core/Tensor.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <stdint.h>
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                    uint32_t b0, uint32_t b1) {
 asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
 uint32_t d;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
 return d;
}
__device__ __forceinline__ uint32_t lop3_sel(uint32_t a, uint32_t b, uint32_t c) {
 // c ? b : a, bitwise
 uint32_t d;
 asm("lop3.b32 %0, %1, %2, %3, 0xD8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
 return d;
}
// Decode 8 weights: low bytes of weights 0..3 in lw0, 4..7 in lw1, codes in nw
// (low nibble of byte b -> weight b, high nibble -> weight 4+b; code = s<<3 | o).
// Output: 4 bf16x2 registers r[0..3] = (w0,w1) (w2,w3) (w4,w5) (w6,w7).
__device__ __forceinline__ void decode8(uint32_t lw0, uint32_t lw1, uint32_t nw, uint32_t base4, uint32_t* r) {
 uint32_t ha = lop3_sel(nw & 0x07070707u, nw << 4, 0x80808080u) + base4;
 uint32_t hb = lop3_sel((nw >> 4) & 0x07070707u, nw, 0x80808080u) + base4;
 r[0] = prmt(lw0, ha, 0x5140);
 r[1] = prmt(lw0, ha, 0x7362);
 r[2] = prmt(lw1, hb, 0x5140);
 r[3] = prmt(lw1, hb, 0x7362);
}
template <typename T> __device__ __forceinline__ T cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }
@@MBAR@@
"""
_dk_MBAR_HELPERS = r"""// mbarrier / bulk copy helpers
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) {
 asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
 uint32_t ok;
 asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
       : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
 return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
 while (!mbar_test(bar, parity)) {}
}
// wait with a suspend-time hint (the warp sleeps in hardware instead of re-polling)
__device__ __forceinline__ void mbar_wait_sleep(uint32_t bar, uint32_t parity) {
 uint32_t ok = 0;
 do {
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3;\n selp.u32 %0, 1, 0, p;\n}\n"
        : "=r"(ok) : "r"(bar), "r"(parity), "r"(0x989680u) : "memory");
 } while (!ok);
}
__device__ __forceinline__ void mbar_arrive(uint32_t bar) {
 asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}
__device__ __forceinline__ void named_bar(int id, int n) {
 asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
 asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared.b64 st, [%0], %1;\n}\n" :: "r"(bar), "r"(bytes) : "memory");
}
// L2 policies: weights are read once per call -> evict_first; x tiles are re-read by every CTA -> evict_last
__device__ __forceinline__ uint64_t l2_pol_ef() {
 uint64_t p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ uint64_t l2_pol_el() {
 uint64_t p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p;
}
__device__ __forceinline__ void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
       :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(l2_pol_ef()) : "memory");
}
// wait on a local mbarrier whose phase another CTA of the cluster completes (acquire at cluster scope)
__device__ __forceinline__ void mbar_wait_cluster(uint32_t bar, uint32_t parity) {
 uint32_t ok = 0;
 do {
  asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%1], %2;\n"
        " selp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
 } while (!ok);
}
"""
_dk_MAP_SRC = r"""#include <cudaTypedefs.h>
#include <cstring>
__device__ __forceinline__ void tma_load_3d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1, int c2) {
 asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%3, %4, %5}], [%2], %6;"
       :: "r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1), "r"(c2), "l"(l2_pol_el()) : "memory");
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
 static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
 if (!fn) {
  cudaDriverEntryPointQueryResult q;
  void* p = nullptr;
  cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &p, cudaEnableDefault, &q);
  TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled not found");
  fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(p);
 }
 return fn;
}
// x [M, K] bf16 as 3-D {64 (k in unit), M (token), K/64 (unit)}: one TMA brings `units` tiles of [rows x 128 B]
static CUtensorMap make_map_x3d(const void* ptr, uint64_t m, uint64_t k, uint32_t box_rows, uint32_t units) {
 CUtensorMap mp;
 cuuint64_t dims[3] = {64, m, k / 64};
 cuuint64_t strides[2] = {k * 2, 128};
 cuuint32_t box[3] = {64, box_rows, units};
 cuuint32_t estr[3] = {1, 1, 1};
 CUresult r = get_encode()(&mp, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(ptr), dims, strides, box, estr,
              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
              CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
 TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (3d) failed: ", (int)r);
 return mp;
}
"""
_dk_SK2_SRC = r"""#define SK2_WAIT(bar, par) mbar_wait_sleep((bar), (par))
// sk2 PDL: 0 = plain launches; N > 0 = programmatic stream serialization, first N weight stages issued before
// griddepcontrol.wait (set by sk2_set_pdl)
static int g_sk2_pdl = 0;
void sk2_set_pdl(int64_t n) { g_sk2_pdl = (int)n; }
// sk2 (m <= 32): swapped operands
// A = x tile (16 tokens x 16 k; ldmatrix from the TMA-loaded, 128B-swizzled tile), B = weights (8 rows x 16 k),
// decoded to registers from the 12-bit stream (BF16 hi + lo for the router).  Each CTA owns R rows over the whole
// K: no cross-CTA reduction.  Warps split the CTA's rows (NWR x NT n8 tiles) and, inside every stage, K (WSK).
// A stage = UPS 64-k units: x tiles [UPS][TOKR rows x 128 B] (TMA, rows >= M zero-filled) + this CTA's weights.
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
     bool PK, bool FUSE, int PC = 0>
__global__ void __launch_bounds__((NWR * WSK + 1 + (COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1)) * 32, 1)
sk2_kernel(const __grid_constant__ CUtensorMap xmap, const uint8_t* __restrict__ Ws,
     const __nv_bfloat16* __restrict__ x, OutT* __restrict__ out,
     const int2* __restrict__ ptab, int pmax, uint32_t base4, int M, int N, int K, int dg,
     unsigned long long* __restrict__ dbg, const uint8_t* __restrict__ Wsr, float* __restrict__ outr,
     float* __restrict__ part, int* __restrict__ rcnt, int pdl) {
 (void)dbg; // unused (kept in the launch signature); dg & 1: LTRU (the unpooler: no trigger right after the wait)
 constexpr int NW = NWR * WSK;
 constexpr int NC = NW * 32;
 constexpr int R = NWR * NT * 8;
 constexpr int UPS = WSK * UPW;
 constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
 constexpr int WBY = NW * UPW * NT * TU;
 constexpr int XT = TOKR * 128;
 constexpr int XBY = UPS * XT;
 constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
 // partial sums [warp][token][RP] (rows fastest, padded): 64-bit stores in, 128-bit loads out
 constexpr int TOKS = 16 * MT;
 constexpr int RP = R + ((40 - (R % 32)) % 32); // >= R, = 8 (mod 32): conflict-free 64-bit stores
 constexpr int CP = R + 1; // corr[token][CP]: odd stride, conflict-free per-token updates
 extern __shared__ __align__(1024) unsigned char smem_raw[];
 const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem_raw);
 const uint32_t sbase = (sraw + 1023u) & ~1023u;
 unsigned char* gbase = smem_raw + (sbase - sraw);
 const uint32_t bars = sbase + NSTAGE * SST;
 const uint32_t full0 = bars, empty0 = bars + 8 * NSTAGE, pbar = bars + 16 * NSTAGE, cbar = pbar + 8, qbar = pbar + 16;
 // corrections, one copy per escape warp: [NESC][TOKS tokens][CP]; escape warps take turns on the stages
 constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
 static_assert(NESC <= NSTAGE, "sk2: escape warps need NESC <= NSTAGE");
 float* corr = reinterpret_cast<float*>(gbase + NSTAGE * SST + 16 * NSTAGE + 32);
 constexpr int CSZ = (TOKS * CP + 3) & ~3;
 float* peer = corr + NESC * CSZ; // [CL-1][WSK][TOKS][RP]: ranks > 0 per-warp sums
 int2* ptab_s = reinterpret_cast<int2*>(peer + (CL > 1 ? (CL - 1) * WSK * TOKS * RP : 0)); // [pmax]: escapes
 const uint32_t zrow = (uint32_t)__cvta_generic_to_shared(ptab_s + pmax); // 128 B of zeros (x rows >= M)
 // PK (M < TOKR, or TOKR == 8): packed x, exactly M rows per 64-k unit (no out-of-bounds TMA rows; rows >= M
 // read zrow); else the full TOKR-row tile with compile-time addressing
 const int Mb = PK ? M : TOKR;
 const uint32_t XU = (uint32_t)Mb * 128u;
 const uint32_t XBYr = UPS * XU;
 float* red = reinterpret_cast<float*>(gbase); // reuses the ring once every stage is consumed
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 // CL = 2: a cluster of two CTAs shares a row block; each streams one half of K, rank 1 hands its sums to rank 0
 const int cta = blockIdx.x / CL, crank = CL > 1 ? (int)(blockIdx.x % CL) : 0;
 const int tst = K / (UPS * 64); // stages over all of K
 const int gs0 = (crank * tst) / CL; // this CTA's first stage (uneven split for CL = 3)
 const int nst = ((crank + 1) * tst) / CL - gs0; // and its stage count
 // stage-major weight stream: [stage][row block][...] (at any moment all CTAs read one contiguous region)
 const uint8_t* wsrc = Ws + (size_t)cta * WBY;
 const size_t wstride = (size_t)(gridDim.x / CL) * WBY;
 // FUSE (pooler + router): after its pooler stages each CTA streams one router piece, 8 rows (tile rt = cta / 4) over
 // a quarter of K (rq = cta % 4) from the router's stage-major hi|lo stream: 4 more stages through the same ring
 constexpr int NSTR = FUSE ? 4 : 0;
 constexpr int WBYR = NW * 2048;
 static_assert(!FUSE || (COMP && CL == 1 && UPW == 1 && UPS == 8 && WBYR <= WBY), "sk2 fused: pooler-like config only");
 const int rt = cta >> 2, rq = cta & 3;
 const uint8_t* wsr = FUSE ? Wsr + (size_t)rt * WBYR : nullptr;
 const int nstt = nst + NSTR;
 // stages issued by the prologue: 1, or under PDL up to pdl (CL == 1 only; never past this CTA's own stages)
 // PC > 0 (SKP twin, launched only with pdl == PC <= nst): the same depth as a compile-time constant
 const int P = PC > 0 ? PC : (CL == 1 && pdl > 0) ? min(pdl, min(NSTAGE, nst)) : 1;
 if (tid == 0) {
  // stage 0 first (its latency is the kernel's ramp): the weight copy needs only its barrier. With CL > 1 a
  // cluster-scope release issued after a copy is in flight waits for it, so there all barriers are fenced first.
  asm volatile("prefetch.tensormap [%0];" :: "l"(&xmap) : "memory");
  mbar_init(full0, 1);
  if constexpr (CL == 1) // PDL: the first P stages' weights go out before the wait; their barriers first
   for (int i = 1; i < P; ++i) mbar_init(full0 + 8 * i, 1);
  if constexpr (CL > 1) {
   mbar_init(empty0, NW + (COMP ? NESC : 0));
   for (int i = 1; i < NSTAGE; ++i) { mbar_init(full0 + 8 * i, 1); mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0)); }
   mbar_init(pbar, 1);
   mbar_init(cbar, 32 * NESC);
   mbar_init(qbar, 1);
   if (crank == 0) mbar_expect_tx(qbar, (CL - 1) * NC * MT * NT * 16);
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  // weights never depend on the previous kernel (under PDL they stream while it finishes); x only after
  // griddepcontrol.wait
  for (int st = 0; st < P; ++st) {
   mbar_expect_tx(full0 + 8 * st, XBYr + WBY);
   bulk_g2s(sbase + st * SST + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * st);
  }
  if (PC > 0 || pdl) asm volatile("griddepcontrol.wait;" ::: "memory");
  for (int st = 0; st < P; ++st) tma_load_3d(sbase + st * SST, &xmap, full0 + 8 * st, 0, 0, (gs0 + st) * UPS);
  if (COMP) { // this CTA's escape table
   if constexpr (CL == 1) {
    mbar_init(pbar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
   }
   mbar_expect_tx(pbar, pmax * 8);
   bulk_g2s((uint32_t)__cvta_generic_to_shared(ptab_s), ptab + (size_t)cta * pmax, pmax * 8, pbar);
  }
  if constexpr (CL == 1) {
   mbar_init(empty0, NW + (COMP ? NESC : 0));
   for (int i = 1; i < NSTAGE; ++i) {
    if (i >= P) mbar_init(full0 + 8 * i, 1);
    mbar_init(empty0 + 8 * i, NW + (COMP ? NESC : 0));
   }
   if (!COMP) mbar_init(pbar, 1);
   mbar_init(cbar, 32 * NESC);
   mbar_init(qbar, 1);
   asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
 }
 if (tid >= 32 && tid < 64) reinterpret_cast<uint32_t*>(ptab_s + pmax)[tid - 32] = 0u;
 // the cluster barrier (rank 0's qbar initialized before ranks > 0 send into it): arrived here, waited on right
 // before the remote stores
 __syncthreads();
 if (PC > 0 || pdl) asm volatile("griddepcontrol.wait;" ::: "memory"); // every thread: x and the outputs are ours from here
 if ((PC > 0 || pdl) && !(dg & 1)) asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); // SKT: the boundary CTAs launch now (they become resident beside this CTA)
 if constexpr (CL > 1) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); // inits fenced above
 if (warp == NW) {
  // producer warp: lane 0 refills the ring
  if (lane == 0) {
   for (int st = P; st < nstt; ++st) {
    const int slot = st % NSTAGE;
    if (st >= NSTAGE) SK2_WAIT(empty0 + 8 * slot, ((st / NSTAGE) - 1) & 1);
    const uint32_t s0 = sbase + slot * SST;
    if (!FUSE || st < nst) {
     mbar_expect_tx(full0 + 8 * slot, XBYr + WBY);
     bulk_g2s(s0 + XBY, wsrc + (size_t)(gs0 + st) * wstride, WBY, full0 + 8 * slot);
     tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, (gs0 + st) * UPS);
    } else { // router piece: global router stage rq * 4 + j of tile rt
     const int gsr = rq * NSTR + (st - nst);
     mbar_expect_tx(full0 + 8 * slot, XBYr + WBYR);
     bulk_g2s(s0 + XBY, wsr + (size_t)gsr * (32 * WBYR), WBYR, full0 + 8 * slot);
     tma_load_3d(s0, &xmap, full0 + 8 * slot, 0, 0, gsr * UPS);
    }
   }
   if ((PC > 0 || pdl) && (dg & 1)) { // LTRU: the boundary launches once this CTA's last stage (x tile) has landed
    const int j = nstt - 1;
    SK2_WAIT(full0 + 8 * (j % NSTAGE), (j / NSTAGE) & 1);
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
   }
  }
  __syncwarp();
  if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  return;
 }
 if (warp >= NW + 1) {
  // NESC escape warps take turns on the stages: exact escape corrections from the ring's x tiles as each stage lands
  // (table in k order); lane t owns token t, so corr[t][row] needs no atomics; one copy per warp
  const int ew = warp - (NW + 1);
  if (COMP) {
   float* cr = corr + ew * CSZ;
   for (int i = lane; i < TOKS * CP; i += 32) cr[i] = 0.f;
   mbar_wait_sleep(pbar, 0);
   const int cnt = ptab_s[0].x;
   constexpr int KST = UPS * 64;
   int pe = 1;
   for (int st = 0; st < nstt; ++st) {
    const int slot = st % NSTAGE;
    if (FUSE && st >= nst) { // router stages: nothing to correct, only the slot hand-back (in order, as below)
     SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
     __syncwarp();
     if (lane == 0) mbar_arrive(empty0 + 8 * slot); // every escape warp hands every stage back
     continue;
    }
    const int kbeg = (gs0 + st) * KST, kend = kbeg + KST;
    // Every escape warp observes every stage in order, works only on its own (st % NESC == ew) and hands EVERY
    // stage back (empty barriers count NW + NESC arrivals): the producer never refills a slot before every escape
    // warp has seen it, so no warp can find its slot two phases ahead (an aliased parity wait would wedge the ring).
    SK2_WAIT(full0 + 8 * slot, (st / NSTAGE) & 1);
    if ((st % NESC) != ew) { // another warp's stage: skip its escapes, hand the slot back
     while (pe <= cnt && (ptab_s[pe].x & 0xFFFF) < kend) ++pe;
     __syncwarp();
     if (lane == 0) mbar_arrive(empty0 + 8 * slot);
     continue;
    }
    const unsigned char* xs = gbase + slot * SST;
    while (pe <= cnt) {
     const int2 e = ptab_s[pe];
     const int kk = e.x & 0xFFFF;
     if (kk >= kend) break;
     if (lane < M && kk >= kbeg) {
      const int kl = kk - kbeg, u = kl >> 6, kc = kl & 63;
      const __nv_bfloat16 v = *reinterpret_cast<const __nv_bfloat16*>(
        xs + u * XU + lane * 128 + (((kc >> 3) ^ ((u * Mb + lane) & 7)) << 4) + (kc & 7) * 2);
      cr[lane * CP + (e.x >> 16)] += __int_as_float(e.y) * __bfloat162float(v);
     }
     ++pe;
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
   }
  }
  mbar_arrive(cbar);
  __syncwarp();
  if constexpr (CL > 1) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  return;
 }
 // ---------------- consumers
 const int wr = warp / WSK, wk = warp % WSK;
 const int g = lane >> 2, t4 = lane & 3;
 const int q = lane >> 3;
 const int chi = q >> 1;
 int trow[MT];
#pragma unroll
 for (int mt = 0; mt < MT; ++mt) trow[mt] = TOKR >= 16 ? mt * 16 + (lane & 7) + 8 * (q & 1) : (lane & 7);
 float acc[NACC][MT][NT][4];
#pragma unroll
 for (int c = 0; c < NACC; ++c)
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
   for (int nt = 0; nt < NT; ++nt) acc[c][mt][nt][0] = acc[c][mt][nt][1] = acc[c][mt][nt][2] = acc[c][mt][nt][3] = 0.f;
 for (int st = 0; st < nst; ++st) {
  const int slot = st % NSTAGE;
  mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
  const uint32_t s0 = sbase + slot * SST;
#pragma unroll
  for (int uu = 0; uu < UPW; ++uu) {
   const int ui = wk * UPW + uu;
   const uint32_t xt = s0 + ui * XU;
   const uint32_t wb = s0 + XBY + (warp * UPW + uu) * NT * TU;
   // 1) every shared-memory load of this unit first (weights of all tiles, x fragments of all 4 k-steps)
   uint4 lw[NT];
   uint2 cw[NT];
   uint32_t b[NT][8];
   uint32_t bl[HL ? NT : 1][8];
#pragma unroll
   for (int nt = 0; nt < NT; ++nt) {
    if constexpr (COMP) {
     asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(lw[nt].x), "=r"(lw[nt].y), "=r"(lw[nt].z), "=r"(lw[nt].w) : "r"(wb + nt * TU + lane * 16));
     asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(cw[nt].x), "=r"(cw[nt].y) : "r"(wb + nt * TU + 512 + lane * 8));
    } else {
     const uint32_t a0 = wb + nt * TU + lane * 32;
     asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][0]), "=r"(b[nt][1]), "=r"(b[nt][2]), "=r"(b[nt][3]) : "r"(a0));
     asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(b[nt][4]), "=r"(b[nt][5]), "=r"(b[nt][6]), "=r"(b[nt][7]) : "r"(a0 + 16));
     if constexpr (HL) {
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][0]), "=r"(bl[nt][1]), "=r"(bl[nt][2]), "=r"(bl[nt][3]) : "r"(a0 + 1024));
      asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bl[nt][4]), "=r"(bl[nt][5]), "=r"(bl[nt][6]), "=r"(bl[nt][7]) : "r"(a0 + 1040));
     }
    }
   }
   uint32_t a[4][MT][4];
#pragma unroll
   for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
     ldsm_x4((PK && trow[mt] >= M) ? zrow
           : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
         a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
   // the stage's shared memory is in registers now: hand the slot back before decoding and multiplying
   if (UPW == 1 && uu == 0) {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // fence.proxy.async.shared::cta: the slot is refilled through the async proxy (TMA), so our generic reads of it are ordered first (else WAR)
    __syncwarp();
    if (lane == 0) mbar_arrive(empty0 + 8 * slot);
   }
   // 2) decode
   if constexpr (COMP) {
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
     decode8(lw[nt].x, lw[nt].y, cw[nt].x, base4, &b[nt][0]);
     decode8(lw[nt].z, lw[nt].w, cw[nt].y, base4, &b[nt][4]);
    }
   }
   // 3) tensor-core work: independent accumulators per k-step
#pragma unroll
   for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
     for (int nt = 0; nt < NT; ++nt) {
      constexpr int HM = HL ? 2 : 1;
      mma_bf16(acc[((uu * 4 + j) * HM) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], b[nt][2 * j], b[nt][2 * j + 1]);
      if constexpr (HL)
       mma_bf16(acc[((uu * 4 + j) * HM + 1) % NACC][mt][nt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bl[nt][2 * j], bl[nt][2 * j + 1]);
     }
  }
  if (UPW > 1) {
   asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // fence.proxy.async.shared::cta: the slot is refilled through the async proxy (TMA), so our generic reads of it are ordered first (else WAR)
   __syncwarp();
   if (lane == 0) mbar_arrive(empty0 + 8 * slot);
  }
 }
 if (PC > 0 || pdl) asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); // the next kernel may start its prologue
 if constexpr (FUSE) {
  // router piece: 8 rows (one tile) over 4 stages of 8 units; hi and lo BF16 tiles into two FP32 accumulators
  float accr[2][MT][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
   for (int mt = 0; mt < MT; ++mt) accr[h][mt][0] = accr[h][mt][1] = accr[h][mt][2] = accr[h][mt][3] = 0.f;
  for (int st = nst; st < nstt; ++st) {
   const int slot = st % NSTAGE;
   mbar_wait(full0 + 8 * slot, (st / NSTAGE) & 1);
   const uint32_t s0 = sbase + slot * SST;
   const int ui = wk;
   const uint32_t xt = s0 + ui * XU;
   const uint32_t a0 = s0 + XBY + warp * 2048 + lane * 32;
   uint32_t bh[8], bo[8];
   asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[0]), "=r"(bh[1]), "=r"(bh[2]), "=r"(bh[3]) : "r"(a0));
   asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bh[4]), "=r"(bh[5]), "=r"(bh[6]), "=r"(bh[7]) : "r"(a0 + 16));
   asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[0]), "=r"(bo[1]), "=r"(bo[2]), "=r"(bo[3]) : "r"(a0 + 1024));
   asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(bo[4]), "=r"(bo[5]), "=r"(bo[6]), "=r"(bo[7]) : "r"(a0 + 1040));
   uint32_t a[4][MT][4];
#pragma unroll
   for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
     ldsm_x4((PK && trow[mt] >= M) ? zrow
           : xt + trow[mt] * 128 + (((2 * j + chi) ^ ((ui * Mb + trow[mt]) & 7)) << 4),
         a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3]);
   asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // the router stage's reads before the async refill
   __syncwarp();
   if (lane == 0) mbar_arrive(empty0 + 8 * slot);
#pragma unroll
   for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
     mma_bf16(accr[0][mt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bh[2 * j], bh[2 * j + 1]);
     mma_bf16(accr[1][mt], a[j][mt][0], a[j][mt][1], a[j][mt][2], a[j][mt][3], bo[2 * j], bo[2 * j + 1]);
    }
  }
  // k-warp reduction of the 8 x TOKS piece through the (now idle) ring: redr[wk][tok][8]
  if constexpr (COMP) mbar_wait(cbar, 0); // the escape warps are done with the ring too
  named_bar(1, NC);
  float* redr = reinterpret_cast<float*>(gbase);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
   const int row = 2 * t4, tok = mt * 16 + g;
   redr[(wk * TOKS + tok) * 8 + row] = accr[0][mt][0] + accr[1][mt][0];
   redr[(wk * TOKS + tok) * 8 + row + 1] = accr[0][mt][1] + accr[1][mt][1];
   redr[(wk * TOKS + tok + 8) * 8 + row] = accr[0][mt][2] + accr[1][mt][2];
   redr[(wk * TOKS + tok + 8) * 8 + row + 1] = accr[0][mt][3] + accr[1][mt][3];
  }
  named_bar(1, NC);
  // this CTA's quarter-K partial -> part[rt][rq][TOKS][8]; the last of the 4 quarters (release/acquire counter)
  // adds them in quarter order (deterministic) and writes the router output
  float* pp = part + ((size_t)rt * 4 + rq) * 32 * 8;
  for (int i = tid; i < TOKS * 8; i += NC) {
   float v = 0.f;
#pragma unroll
   for (int w = 0; w < WSK; ++w) v += redr[(w * TOKS + (i >> 3)) * 8 + (i & 7)];
   __stcg(pp + i, v);
  }
  named_bar(1, NC);
  __shared__ int s_rlast;
  if (tid == 0) {
   int old;
   asm volatile("atom.add.release.gpu.global.s32 %0, [%1], 1;" : "=r"(old) : "l"(rcnt + rt) : "memory");
   s_rlast = (old & 3) == 3;
   if (s_rlast) asm volatile("fence.acq_rel.gpu;" ::: "memory");
  }
  named_bar(1, NC);
  if (s_rlast) {
   const float* pr = part + (size_t)rt * 4 * 32 * 8;
   for (int i = tid; i < M * 8; i += NC) {
    const float v = __ldcg(pr + i) + __ldcg(pr + 256 + i) + __ldcg(pr + 512 + i) + __ldcg(pr + 768 + i);
    outr[(size_t)(i >> 3) * 256 + rt * 8 + (i & 7)] = v;
   }
  }
  named_bar(1, NC); // the ring (redr) is reused by the pooler epilogue below
 }
 // ---------------- epilogue: K-warps reduce through shared memory (the ring is free now)
 if constexpr (COMP) mbar_wait(cbar, 0); // the escape warp reads the ring's x tiles until it is done
 if (CL > 1 && crank > 0) {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); // rank 0's qbar is initialized
  // ranks > 0: every accumulator goes straight into rank 0's peer buffer (slot crank - 1) by st.async
  // (completes rank 0's qbar transaction count; no fence, no wait), escape corrections folded into k-warp 0's
  const uint32_t peer_l = (uint32_t)__cvta_generic_to_shared(peer + (crank - 1) * WSK * TOKS * RP);
  uint32_t peer_r, qbar_r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(peer_r) : "r"(peer_l));
  asm volatile("mapa.shared::cluster.u32 %0, %1, 0;" : "=r"(qbar_r) : "r"(qbar));
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
   for (int nt = 0; nt < NT; ++nt) {
    const int row = (wr * NT + nt) * 8 + 2 * t4;
    const int tok = mt * 16 + g;
    float v[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     v[e] = acc[0][mt][nt][e];
#pragma unroll
     for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
    }
    if (COMP && wk == 0) {
     v[0] += corr[tok * CP + row];
     v[1] += corr[tok * CP + row + 1];
     if (tok + 8 < 32) {
      v[2] += corr[(tok + 8) * CP + row];
      v[3] += corr[(tok + 8) * CP + row + 1];
     }
    }
    const uint32_t a0 = peer_r + (uint32_t)(((wk * TOKS + tok) * RP + row) * 4);
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
          :: "r"(a0), "r"(__float_as_uint(v[0])), "r"(__float_as_uint(v[1])), "r"(qbar_r) : "memory");
    asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.b32 [%0], {%1, %2}, [%3];"
          :: "r"(a0 + 8 * RP * 4), "r"(__float_as_uint(v[2])), "r"(__float_as_uint(v[3])), "r"(qbar_r) : "memory");
   }
  return;
 }
 named_bar(1, NC);
#pragma unroll
 for (int mt = 0; mt < MT; ++mt)
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
   const int row = (wr * NT + nt) * 8 + 2 * t4;
   const int tok = mt * 16 + g;
   float* r0 = red + (wk * TOKS + tok) * RP + row;
   float v[4];
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    v[e] = acc[0][mt][nt][e];
#pragma unroll
    for (int c = 1; c < NACC; ++c) v[e] += acc[c][mt][nt][e];
   }
   *reinterpret_cast<float2*>(r0) = make_float2(v[0], v[1]);
   *reinterpret_cast<float2*>(r0 + 8 * RP) = make_float2(v[2], v[3]);
  }
 named_bar(1, NC);
 if constexpr (CL > 1) {
  asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
  mbar_wait_cluster(qbar, 0);
 }
 constexpr int R4 = R / 4;
 for (int idx = tid; idx < R4 * M; idx += NC) {
  const int tt = idx / R4, row = (idx - tt * R4) * 4;
  float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
  if constexpr (COMP) {
#pragma unroll
   for (int c = 0; c < NESC; ++c) {
    v.x += corr[c * CSZ + tt * CP + row];
    v.y += corr[c * CSZ + tt * CP + row + 1];
    v.z += corr[c * CSZ + tt * CP + row + 2];
    v.w += corr[c * CSZ + tt * CP + row + 3];
   }
  }
#pragma unroll
  for (int w = 0; w < WSK; ++w) {
   const float4 p = *reinterpret_cast<const float4*>(red + (w * TOKS + tt) * RP + row);
   v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
#pragma unroll
   for (int c = 0; c < CL - 1; ++c) {
    const float4 q = *reinterpret_cast<const float4*>(peer + ((c * WSK + w) * TOKS + tt) * RP + row);
    v.x += q.x; v.y += q.y; v.z += q.z; v.w += q.w;
   }
  }
  OutT* o = out + (size_t)tt * N + cta * R + row;
  if constexpr (sizeof(OutT) == 4) {
   *reinterpret_cast<float4*>(o) = v;
  } else {
   __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y), hi = __floats2bfloat162_rn(v.z, v.w);
   uint2 pk;
   pk.x = *reinterpret_cast<uint32_t*>(&lo);
   pk.y = *reinterpret_cast<uint32_t*>(&hi);
   *reinterpret_cast<uint2*>(o) = pk;
  }
 }
}
template <int MT, int TOKR, int NT, int NWR, int WSK, int UPW, int NSTAGE, bool COMP, bool HL, int NACC, int CL, typename OutT,
     bool FUSE = false>
static void launch_sk2(const at::Tensor& Ws, const at::Tensor& x, at::Tensor& out, const at::Tensor& ptab,
           int64_t pmax, int64_t base4, int M, int N, int K, int64_t dg, unsigned long long* dbg,
           const uint8_t* wsr = nullptr, float* outr = nullptr, float* part = nullptr, int* rcnt = nullptr) {
 constexpr int NW = NWR * WSK;
 constexpr int R = NWR * NT * 8;
 constexpr int UPS = WSK * UPW;
 constexpr int TU = COMP ? 768 : (HL ? 2048 : 1024);
 constexpr int WBY = NW * UPW * NT * TU;
 constexpr int XBY = UPS * TOKR * 128;
 constexpr int SST = ((XBY + WBY) + 1023) & ~1023;
 constexpr int TOKS = 16 * MT;
 constexpr int RP = R + ((40 - (R % 32)) % 32);
 constexpr int CP = R + 1;
 constexpr int NESC = COMP ? (NSTAGE >= 4 ? 4 : NSTAGE) : 1;
 const size_t smem = 1024 + (size_t)NSTAGE * SST + 16 * NSTAGE + 32 + (size_t)NESC * ((TOKS * CP + 3) & ~3) * 4 +
           (CL > 1 ? (size_t)(CL - 1) * WSK * TOKS * RP * 4 : 0) + (size_t)pmax * 8 + 128;
 auto go = [&](auto pkc, auto pcc) {
  constexpr bool PK = decltype(pkc)::value;
  auto kern = sk2_kernel<MT, TOKR, NT, NWR, WSK, UPW, NSTAGE, COMP, HL, NACC, CL, OutT, PK, FUSE, decltype(pcc)::value>;
  static bool attr_done = false;
  if (!attr_done) {
   int dev = 0, optin = 0;
   cudaGetDevice(&dev);
   cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
   cudaFuncAttributes fa;
   cudaFuncGetAttributes(&fa, kern);
   cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, optin - (int)fa.sharedSizeBytes);
   if constexpr (TOKR == 8) cudaFuncSetAttribute(kern, cudaFuncAttributePreferredSharedMemoryCarveout, 100); // QSK: room for the attention / o CTAs
   attr_done = true;
  }
  CUtensorMap xm = make_map_x3d(x.data_ptr(), (uint64_t)M, (uint64_t)K, PK ? (uint32_t)M : (uint32_t)TOKR, UPS);
  const uint8_t* wsp = reinterpret_cast<const uint8_t*>(Ws.data_ptr());
  const __nv_bfloat16* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  OutT* op = reinterpret_cast<OutT*>(out.data_ptr());
  const int2* tp = reinterpret_cast<const int2*>(ptab.data_ptr());
  const int pdl = g_sk2_pdl;
  if (CL > 1 || pdl > 0) {
   cudaLaunchConfig_t lc = {};
   lc.gridDim = dim3(N / R * CL);
   lc.blockDim = dim3((NW + 1 + NESC) * 32);
   lc.dynamicSmemBytes = smem;
   lc.stream = at::cuda::getCurrentCUDAStream();
   cudaLaunchAttribute at_[2];
   int na = 0;
   if (CL > 1) {
    at_[na].id = cudaLaunchAttributeClusterDimension;
    at_[na].val.clusterDim.x = CL;
    at_[na].val.clusterDim.y = 1;
    at_[na].val.clusterDim.z = 1;
    ++na;
   }
   if (pdl > 0) { // programmatic dependent launch: may start while the previous kernel in the stream finishes
    at_[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at_[na].val.programmaticStreamSerializationAllowed = 1;
    ++na;
   }
   lc.attrs = at_;
   lc.numAttrs = na;
   C10_CUDA_CHECK(cudaLaunchKernelEx(&lc, kern, xm, wsp, xp, op, tp, (int)pmax, (uint32_t)base4, M, N, K, (int)dg, dbg,
                    wsr, outr, part, rcnt, pdl));
  } else {
   kern<<<N / R, (NW + 1 + NESC) * 32, smem, at::cuda::getCurrentCUDAStream()>>>(xm, wsp, xp, op, tp, (int)pmax,
                                       (uint32_t)base4, M, N, K, (int)dg, dbg,
                                       wsr, outr, part, rcnt, 0);
   C10_CUDA_KERNEL_LAUNCH_CHECK();
  }
 };
 using P0 = std::integral_constant<int, 0>;
 if (TOKR == 8 || M < TOKR) go(std::true_type{}, P0{});
 else if (CL == 1 && g_sk2_pdl == 2 && K / (WSK * UPW * 64) >= 2) go(std::false_type{}, std::integral_constant<int, 2>{}); // SKP
 else go(std::false_type{}, P0{});
}
void sk2(at::Tensor Ws, at::Tensor x, at::Tensor out, at::Tensor ptab, int64_t pmax, int64_t base4,
    int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, at::Tensor dbgt) {
 unsigned long long* dbg = dbgt.numel() >= 8192 + 3 * 1024 ? reinterpret_cast<unsigned long long*>(dbgt.data_ptr()) : nullptr;
 if (cfg == 1 && tokr == 16) { launch_sk2<1, 16, 2, 2, 2, 2, 3, true, false, 1, 1, float>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
 if (cfg == 1 && tokr == 32) { launch_sk2<2, 32, 2, 2, 2, 2, 3, true, false, 1, 1, float>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
 if (cfg == 2 && tokr == 32) { launch_sk2<2, 32, 4, 2, 2, 2, 3, true, false, 1, 1, float>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; }
 if (cfg == 3 && tokr == 8) { launch_sk2<1, 8, 3, 1, 4, 2, 6, true, false, 1, 1, float>(Ws, x, out, ptab, pmax, base4, M, N, K, dg, dbg); return; } // QSK
 TORCH_CHECK(false, "sk2: no config");
}
"""

def _dk_sk2_tileunits(w):
 """W [N, K] -> [N/8, K/64, 32 lanes, 16] in mma.m16n8k16 B-fragment order: lane (g, t) holds row g and, for each
    k-step j of the 64-k unit, k = 16j + 2t, 2t+1, 2t+8, 2t+9."""
 n, k = w.shape
 t = w.view(n // 8, 8, k // 64, 4, 2, 4, 2) # [tile, g, unit, j, h, t, p]: k = 64u + 16j + 8h + 2t + p
 return t.permute(0, 2, 1, 5, 3, 4, 6).reshape(n // 8, k // 64, 32, 16)

def _dk_sk2_compress(w):
 """Lossless 12-bit packing of BF16 W [N, K] into B-fragment tile-units [N/8, K/64, 768] (512 B low bytes, lane-major,
    then 256 B of 4-bit codes) + escapes (row, k, delta) that the kernel corrects exactly.  Returns None if unsuitable."""
 n, k = w.shape
 tu = _dk_sk2_tileunits(w)
 bits = tu.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
 hi = bits >> 8
 low = bits & 0xFF
 e71 = hi & 0x7F
 sign = hi >> 7
 hist = torch.bincount(e71.flatten(), minlength=128)
 win = torch.stack([hist[b:b + 8].sum() for b in range(121)])
 base = int(win.argmax())
 o = (e71 - base).clamp(0, 7)
 code = (sign << 3) | o
 esc = (e71 < base) | (e71 > base + 7)
 if int(esc.sum()) > n * k // 200:
  return None
 T, U = n // 8, k // 64
 c8 = code.to(torch.uint8)
 w0 = c8[..., 0:4] | (c8[..., 4:8] << 4)
 w1 = c8[..., 8:12] | (c8[..., 12:16] << 4)
 codes = torch.cat([w0, w1], dim=-1) # [T, U, 32, 8]
 packed = torch.cat([low.to(torch.uint8).reshape(T, U, 512), codes.reshape(T, U, 256)], dim=-1).contiguous()
 idx = esc.nonzero() # [E, 4]: tile, unit, lane, v
 dec_bits = ((((sign << 7) | (base + o)) << 8) | low)[esc]
 wdec = dec_bits.to(torch.int16).view(torch.bfloat16).float()
 wtrue = tu[esc].float()
 delta = wtrue - wdec
 if not bool(((wdec + delta) == wtrue).all()):
  return None
 lane, v = idx[:, 2], idx[:, 3]
 rows = idx[:, 0] * 8 + (lane >> 2)
 cols = idx[:, 1] * 64 + 16 * (v >> 2) + 8 * ((v >> 1) & 1) + 2 * (lane & 3) + (v & 1)
 return {"packed": packed, "base4": base * 0x01010101, "rows": rows, "cols": cols, "delta": delta.contiguous()}

def _dk_sk2_stream(tub, n_cfg, R, NT, NWR, WSK, UPW):
 """Stage-major stream [stage][cta][warp][unit][tile][bytes] for the first n_cfg rows."""
 dev = tub.device
 U = tub.shape[1]
 ups = WSK * UPW
 ar = lambda v: torch.arange(v, device=dev)
 s = ar(U // ups).view(-1, 1, 1, 1, 1)
 c = ar(n_cfg // R).view(1, -1, 1, 1, 1)
 w = ar(NWR * WSK).view(1, 1, -1, 1, 1)
 uu = ar(UPW).view(1, 1, 1, -1, 1)
 nt = ar(NT).view(1, 1, 1, 1, -1)
 tile = c * (R // 8) + (w // WSK) * NT + nt
 unit = s * ups + (w % WSK) * UPW + uu
 return tub[tile, unit].contiguous()

def _dk_sk2_table(comp, n_cfg, R):
 """Per-CTA escape table int2 [ncta][pmax]: entry 0 = (count, 0); entries ((row_local << 16) | k, delta bits)."""
 dev = comp["rows"].device
 rows, cols, delta = comp["rows"], comp["cols"], comp["delta"]
 keep = rows < n_cfg
 rows, cols, delta = rows[keep], cols[keep], delta[keep]
 ncta = n_cfg // R
 cta = rows // R
 counts = torch.bincount(cta, minlength=ncta)
 pmax = int(counts.max().item()) + 1 if rows.numel() else 1
 pmax += pmax % 2
 order = torch.argsort(cta.long() * 65536 + cols.long()) # per CTA in k order (the kernel walks K once)
 cta, rows, cols, delta = cta[order], rows[order], cols[order], delta[order]
 start = torch.zeros(ncta + 1, dtype=torch.long, device=dev)
 start[1:] = torch.cumsum(counts, 0)
 slot = torch.arange(cta.numel(), device=dev) - start[cta] + 1
 tab = torch.zeros(ncta, pmax, 2, dtype=torch.int32, device=dev)
 tab[:, 0, 0] = counts.to(torch.int32)
 tab[cta, slot, 0] = (((rows % R) << 16) | cols).to(torch.int32)
 tab[cta, slot, 1] = delta.view(torch.int32)
 return tab.contiguous(), pmax
_DK_CPP = """void sk2(torch::Tensor Ws, torch::Tensor x, torch::Tensor out, torch::Tensor ptab, int64_t pmax, int64_t base4,
    int64_t M, int64_t N, int64_t K, int64_t cfg, int64_t tokr, int64_t dg, torch::Tensor dbgt);
void sk2_set_pdl(int64_t n);
"""
_DK_TABLE = [ # (key, token tile, cfg, weight, rows, R, NT, NWR, WSK, UPW): o / unpooler at 17-32 tokens
  ('o', 32, 1, 'o', 8192, 32, 2, 2, 2, 2),
  ('unpooler', 32, 2, 'unpooler', 8192, 64, 4, 2, 2, 2),
  ('qkv', 8, 3, 'qkv_gate', 2304, 24, 3, 1, 4, 2)] # QSK: the 1..8-token qkv (96 CTAs, one per SM, deep ring)
DK_LAYERS = {'unpooler', 'o', 'qkv'}
DK_PDL = 2
DK_MIN_TOKENS = 17
_DKEXT = None

def _dkext():
 global _DKEXT
 if _DKEXT is None:
  _DKEXT = load_inline("okc_dk_skt_u14b_s137_skp_u168np_qsk6c_ltru_sk2fp", "#include <torch/extension.h>\n" + _DK_CPP, cuda_sources=_dk_CUDA_SRC.replace("@@MBAR@@", _dk_MBAR_HELPERS)
        + _dk_MAP_SRC + _dk_SK2_SRC,
        functions=["sk2", "sk2_set_pdl"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], no_implicit_headers=True,
        verbose=False)
 return _DKEXT

def _dk_prepare(weights):
 dk, comp = {}, {}
 for key, tokr, ci, layer, n_rows, R, NT, NWR, WSK, UPW in _DK_TABLE:
  if key not in DK_LAYERS and not (key == "unpooler_slice" and "unpooler" in DK_LAYERS):
   continue
  if layer not in comp:
   comp[layer] = _dk_sk2_compress(weights[layer].contiguous())
  c = comp[layer]
  if c is None:
   continue
  tab, pmax = _dk_sk2_table(c, n_rows, R)
  dk[(key, tokr)] = (ci, _dk_sk2_stream(c["packed"], n_rows, R, NT, NWR, WSK, UPW), tab, pmax, c["base4"])
 return dk

def _dk_tokr(m):
 return 8 if m <= 8 else 16 if m <= 16 else 32

def _dk(state, key, x, y, min_tok=DK_MIN_TOKENS, lt=0):
 """y [T, n] FP32 = x . W^T on sk2 if it is prepared for (key, T), else returns False."""
 T = x.shape[0]
 # sk2 from DK_MIN_TOKENS (3 token tiles, where the stream-K GEMM switches to wgmma): below it the stream-K GEMMs'
 # PDL pre-wait fill beats sk2's standalone edge in-layer
 e = (state["dk"].get((key, _dk_tokr(T))) or state["dk"].get((key, 32))) if min_tok <= T <= 32 else None
 if e is None:
  return False
 ci, stream, tab, pmax, b4 = e
 ext = _dkext()
 ext.sk2_set_pdl(DK_PDL)
 ext.sk2(stream, x, y, tab, pmax, b4, T, y.shape[1], x.shape[1], ci, _dk_tokr(T), lt, state["no_rope"]) # (lt: LTRU)
 return True
# ---- RQX: the 12-bit RS-wgmma GEMM for 9..128 tokens (after chenwainuo's "rq", Apache-2.0; see CREDITS) ----
# y[m][N] (+)= x[m][K] . W[N][K]^T, m <= NT (RQX_NTS: 16 .. 256). W in a lossless 12-bit form (per 128-row block an
# 8-exponent window + low byte; escapes patched in registers), one 12,288 B bulk copy per (block, k64 stage), decoded
# into the A registers of m64nNTk16 wgmma (2 math warpgroups); x as the smem B operand by 2-D TMA. Stream-K grid over
# the NB x KC (block, stage) units: CTA c runs units [c U / G, (c + 1) U / G) (G >= NB: at most two blocks per CTA);
# each block segment is reduce-added by TMA (FP32) into an output the kernel zeroes itself (every contributor
# of a block zeroes a token slice, then a release counter that the block's adds wait for). G = NB x KS is rq's split.
# PDL: the weight ring fills before griddepcontrol.wait; the x loads and the zero stores come after it.
_RQX_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <stdint.h>
namespace rqx {
struct alignas(64) Tmap { unsigned long long v[16]; };
struct P {
 const uint8_t* W; // [NB][KC][8 tiles][1536]
 const uint4* esc; // [G][8 warps][32 lanes] 8 escape entries each (seq << 17 | lane << 12 | reg << 8 | half << 7 | xor7)
 const uint32_t* tb; // [NB] decode word: the block's exponent window base x 0x01010101
 void* out; // [m][N]
 int* cnt; // [2][NB], zero between launches
 int m, N, KC, NB, G;
 int zf; // 1: the output is already zero (no in-kernel zeroing)
 int lt; // LTRU (the unpooler): dependents launch once this CTA's x stream has landed (B20a)
 int wn; // WN: weights evict_normal (flush earlier phases' L2 lines)
};
// DRU: DR = the unpooler at 9..16 tokens (NT 16, FP32 out): RQX_ST_DR stages, filled before the wait during the
// experts' tail (one CTA per SM either way)
#define RQX_ST_DR 12
template <int NT, bool BF = false, bool DR = false> struct Cfg {
 static_assert(BF || NT <= 128, "FP32-out rqx_k tiles stop at 128 tokens (the 256-token FP32 router columns run in rqx_kh)");
 static constexpr int XB = NT * 128, WB = 12288, ND = NT / 2;
 static constexpr int ST0 = (BF && NT > 128) ? 4 : DR ? RQX_ST_DR : 5;
 // B20W-PW6S: instances with the producer-side WAR rule (PW) get one more stage so the refill keeps today's schedule
 static constexpr bool FITS = 1024 + (ST0 + 1) * (XB + WB) + 2 * ((BF && NT >= 256) ? 16384 : NT * 64 * (BF ? 2 : 4)) +
   24 * (ST0 + 1) + 24 <= 232448;
 static constexpr bool PW = FITS; // (an instance without the room keeps today's ring and hand-back; DR: PW6DR)
 static constexpr int ST = PW ? ST0 + 1 : ST0;
 static constexpr int OB = (BF && NT >= 256) ? 16384 : (NT * 64 * (BF ? 2 : 4)); // FP32 (BF: BF16) reduce-add staging per math warpgroup
 static constexpr int SMEM = 1024 + ST * (XB + WB) + 2 * OB + 8 * 3 * ST + 24;
};
template <int NT> struct CfgHyb {
 static constexpr int XB = NT * 128, WB = 12288, ND = NT / 2, ST0 = NT > 128 ? 4 : 5;
 static constexpr bool PW = 1024 + (ST0 + 1) * (XB + WB) + 2 * (NT >= 256 ? 16384 : NT * 64 * (NT > 128 ? 2 : 4)) +
   24 * (ST0 + 1) + 24 <= 232448; // B20W-PW: the producer-side rule where the extra stage fits
 static constexpr int ST = PW ? ST0 + 1 : ST0;
 static constexpr int OB = NT >= 256 ? 16384 : (NT * 64 * (NT > 128 ? 2 : 4));
 static constexpr int SMEM = 1024 + ST * (XB + WB) + 2 * OB + 8 * 3 * ST + 24;
};
__device__ __forceinline__ void wait_(uint32_t b, uint32_t ph) {
 asm volatile("{\n.reg .pred p;\nRQ_W_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra RQ_W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory");
}
__device__ __forceinline__ void arrive_(uint32_t b) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void arrive_r(uint32_t b) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory"); }
__device__ __forceinline__ void expect_(uint32_t b, uint32_t tx) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void bulk_(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n" :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tile_(uint32_t dst, const Tmap* tm, int k0, int r0, uint32_t bar, uint64_t pol) {
 asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1, {%2, %3}], [%4], %5;\n"
       :: "r"(dst), "l"((unsigned long long)tm), "r"(k0), "r"(r0), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ uint4 lds_(uint32_t a) {
 uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory"); return v;
}
__device__ __forceinline__ uint32_t prmt_(uint32_t a, uint32_t b, uint32_t s) { uint32_t d; asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
// 12-bit decode: per weight a low byte (planes 0-1) and a 4-bit code (plane 2: 3-bit exponent offset in the window, sign);
// the 8 hi bytes of a lane's 16 A values first (escapes patch these), then the A registers by byte permutes
__device__ __forceinline__ void hi8_(const uint4& q2, uint32_t Tb, uint32_t* H) {
 H[0] = (q2.x & 0x87878787u) + Tb; H[1] = (__funnelshift_r(q2.x, q2.x, 4) & 0x87878787u) + Tb;
 H[2] = (q2.y & 0x87878787u) + Tb; H[3] = (__funnelshift_r(q2.y, q2.y, 4) & 0x87878787u) + Tb;
 H[4] = (q2.z & 0x87878787u) + Tb; H[5] = (__funnelshift_r(q2.z, q2.z, 4) & 0x87878787u) + Tb;
 H[6] = (q2.w & 0x87878787u) + Tb; H[7] = (__funnelshift_r(q2.w, q2.w, 4) & 0x87878787u) + Tb;
}
__device__ __forceinline__ void prmtA_(const uint4& q0, const uint4& q1, const uint32_t* H, uint32_t* A) {
 A[0] = prmt_(q0.x, H[0], 0x5140); A[1] = prmt_(q0.x, H[0], 0x7362);
 A[2] = prmt_(q0.y, H[1], 0x5140); A[3] = prmt_(q0.y, H[1], 0x7362);
 A[4] = prmt_(q0.z, H[2], 0x5140); A[5] = prmt_(q0.z, H[2], 0x7362);
 A[6] = prmt_(q0.w, H[3], 0x5140); A[7] = prmt_(q0.w, H[3], 0x7362);
 A[8] = prmt_(q1.x, H[4], 0x5140); A[9] = prmt_(q1.x, H[4], 0x7362);
 A[10] = prmt_(q1.y, H[5], 0x5140); A[11] = prmt_(q1.y, H[5], 0x7362);
 A[12] = prmt_(q1.z, H[6], 0x5140); A[13] = prmt_(q1.z, H[6], 0x7362);
 A[14] = prmt_(q1.w, H[7], 0x5140); A[15] = prmt_(q1.w, H[7], 0x7362);
}
// one escape: XOR the exact exponent bits into hi byte (reg, half) of this lane (predicated asm: no if-conversion)
__device__ __forceinline__ void xor8_(uint32_t* H, uint32_t nx) {
 const uint32_t r = (nx >> 8) & 15u, xr = (nx & 0x7fu) << (16 * (r & 1u) + 8 * ((nx >> 7) & 1u)), ri = r >> 1;
 asm volatile(
   "{\n\t.reg .pred p;\n\t"
   "setp.eq.u32 p, %8, 0;\n\t@p xor.b32 %0, %0, %9;\n\t"
   "setp.eq.u32 p, %8, 1;\n\t@p xor.b32 %1, %1, %9;\n\t"
   "setp.eq.u32 p, %8, 2;\n\t@p xor.b32 %2, %2, %9;\n\t"
   "setp.eq.u32 p, %8, 3;\n\t@p xor.b32 %3, %3, %9;\n\t"
   "setp.eq.u32 p, %8, 4;\n\t@p xor.b32 %4, %4, %9;\n\t"
   "setp.eq.u32 p, %8, 5;\n\t@p xor.b32 %5, %5, %9;\n\t"
   "setp.eq.u32 p, %8, 6;\n\t@p xor.b32 %6, %6, %9;\n\t"
   "setp.eq.u32 p, %8, 7;\n\t@p xor.b32 %7, %7, %9;\n\t}"
   : "+r"(H[0]), "+r"(H[1]), "+r"(H[2]), "+r"(H[3]), "+r"(H[4]), "+r"(H[5]), "+r"(H[6]), "+r"(H[7])
   : "r"(ri), "r"(xr));
}
// this lane's escape cursor (4 entries, stage-sorted); the loop is warp-uniform (__any_sync) so the wgmma.fence never
// waits on one lane's walk
__device__ __forceinline__ void fix_(uint32_t* H, int seq, uint4& E, uint4& F, uint32_t& hs) {
 while (__any_sync(0xffffffffu, hs == (uint32_t)seq)) {
  if (hs == (uint32_t)seq) {
   xor8_(H, E.x);
   E.x = E.y; E.y = E.z; E.z = E.w; E.w = F.x; F.x = F.y; F.y = F.z; F.z = F.w; F.w = ~0u; hs = E.x >> 17;
  }
 }
}
__device__ __forceinline__ uint64_t desc_(uint32_t saddr) { // K-major SW128: LBO 1, SBO 1024 B
 return (uint64_t)((saddr & 0x3FFFFu) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int ND> __device__ __forceinline__ void facc_(float (&D)[ND]) {
#pragma unroll
 for (int i = 0; i < ND; i++) asm volatile("" : "+f"(D[i]) :: "memory");
}
__device__ __forceinline__ void fa_(uint32_t (&A)[16]) {
#pragma unroll
 for (int i = 0; i < 16; i++) asm volatile("" : "+r"(A[i]) :: "memory");
}
template <int NT> __device__ __forceinline__ void wgmma_(float (&D)[NT / 2], const uint32_t* a, uint64_t desc, int scd);
@@WGMMA@@
@@KERNELS@@typedef CUresult (*Enc)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
            const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
            CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static_assert(sizeof(CUtensorMap) == sizeof(Tmap), "CUtensorMap size");
// 2-D map, box {128 B of the inner dim, rows}, 128 B swizzle; rows past `outer` read as 0 and are not written
static int map_(Tmap* tm, const void* ptr, int64_t inner, int64_t outer, int box_outer, bool f32) {
 static Enc enc = nullptr;
 if (!enc) {
  void* fn = nullptr;
  cudaDriverEntryPointQueryResult q;
  if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fn, 12000, cudaEnableDefault, &q) != cudaSuccess || !fn) { cudaGetLastError(); return -20; }
  enc = (Enc)fn;
 }
 const int es = f32 ? 4 : 2;
 if (((uintptr_t)ptr) % 16 || (inner * es) % 16 || box_outer < 1 || box_outer > 256) return -21;
 cuuint64_t dims[2] = {(cuuint64_t)inner, (cuuint64_t)outer};
 cuuint64_t strides[1] = {(cuuint64_t)inner * es};
 cuuint32_t box[2] = {(cuuint32_t)(128 / es), (cuuint32_t)box_outer};
 cuuint32_t estr[2] = {1, 1};
 return enc((CUtensorMap*)tm, f32 ? CU_TENSOR_MAP_DATA_TYPE_FLOAT32 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, (void*)ptr, dims,
      strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS ? 0 : -22;
}
template <int NT, bool BF, bool RE, bool DR = false, bool BIG = (NT > 128)> struct PickK {
 static __host__ auto get() {
  auto k = rqx_k<NT, BF, RE, DR>;
  if constexpr (NT <= 32) k = rqx_kl<NT, BF, RE, DR>;
  return k;
 }
};
template <int NT, bool BF, bool RE, bool DR> struct PickK<NT, BF, RE, DR, true> {
 static __host__ auto get() { return rqx_k<NT, BF, RE, DR>; }
};
template <int NT, bool BF, bool RE = false, bool DR = false>
static int go_(P& p, torch::Tensor x, torch::Tensor out, bool pdl, int info) {
 using C = Cfg<NT, BF, DR>;
 auto k = PickK<NT, BF, RE, DR>::get(); // RLQ: lean launch at NT <= 32; NT > 128 skips rqx_kl instantiation
 static bool once = false;
 if (!once) {
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
  if (NT <= 32) cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
  once = true;
 }
 if (info) { // CTAs per SM at this geometry
  int nb = 0;
  if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, k, 384, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -1; }
  return nb;
 }
 Tmap tx, to;
 int r = map_(&tx, x.data_ptr(), p.KC * 64, x.size(0), NT, false);
 if (r) return r;
 r = map_(&to, out.data_ptr(), p.N, p.m, (C::OB == 16384 && NT > 128) ? 128 : NT, !BF);
 if (r) return r;
 cudaLaunchConfig_t cfg = {};
 cudaLaunchAttribute at[1];
 cfg.gridDim = dim3(p.G);
 cfg.blockDim = dim3(384);
 cfg.dynamicSmemBytes = C::SMEM;
 cfg.stream = at::cuda::getCurrentCUDAStream();
 at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 at[0].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = at;
 cfg.numAttrs = pdl ? 1 : 0;
 const cudaError_t e = cudaLaunchKernelEx(&cfg, k, p, tx, to);
 return e == cudaSuccess ? 0 : (int)e;
}
template <int NT>
static int go_hyb_(P& p, torch::Tensor x, torch::Tensor out, torch::Tensor rt, bool pdl) {
 using C = CfgHyb<NT>;
 constexpr int BOX_M = C::OB == 16384 && NT > 128 ? 128 : NT;
 auto k = rqx_kh<NT>;
 static bool once = false;
 if (!once) {
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM) != cudaSuccess) { cudaGetLastError(); return -6; }
  once = true;
 }
 Tmap tx, to, tr;
 int r = map_(&tx, x.data_ptr(), p.KC * 64, x.size(0), NT, false);
 if (r) return r;
 r = map_(&to, out.data_ptr(), 4096, p.m, BOX_M, false);
 if (r) return r;
 r = map_(&tr, rt.data_ptr(), 512, p.m, BOX_M, true);
 if (r) return r;
 cudaLaunchConfig_t cfg = {};
 cudaLaunchAttribute at[1];
 cfg.gridDim = dim3(p.G);
 cfg.blockDim = dim3(384);
 cfg.dynamicSmemBytes = C::SMEM;
 cfg.stream = at::cuda::getCurrentCUDAStream();
 at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 at[0].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = at;
 cfg.numAttrs = pdl ? 1 : 0;
 const cudaError_t e = cudaLaunchKernelEx(&cfg, k, p, rt.data_ptr(), tx, to, tr);
 return e == cudaSuccess ? 0 : (int)e;
}
} // namespace rqx
int64_t rqx_run_hyb(torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor rt, torch::Tensor esc, torch::Tensor tb, torch::Tensor cnt,
            int64_t G, int64_t nt, int64_t pdl) {
 TORCH_CHECK(W.dim() == 4 && W.size(0) == 36 && W.size(2) == 8 && W.size(3) == 1536 && x.dim() == 2 && out.dim() == 2 && rt.dim() == 2
       && x.size(0) == out.size(0) && x.size(0) == rt.size(0) && x.size(1) == W.size(1) * 64 && out.size(1) == 4096 && rt.size(1) == 512
       && x.scalar_type() == torch::kBFloat16 && out.scalar_type() == torch::kBFloat16 && rt.scalar_type() == torch::kFloat32
       && x.size(0) <= nt && G >= 36 && cnt.numel() >= 72, "rqx_hyb: shapes");
 rqx::P p = {};
 p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint4*)esc.data_ptr(); p.tb = (const uint32_t*)tb.data_ptr();
 p.out = out.data_ptr(); p.cnt = cnt.data_ptr<int>();
 p.m = (int)out.size(0); p.N = 4096; p.KC = (int)W.size(1); p.NB = 36; p.G = (int)G; p.zf = (int)((pdl >> 1) & 1); p.wn = (int)((pdl >> 5) & 1);
 switch (nt) {
  case 96: return rqx::go_hyb_<96>(p, x, out, rt, (pdl & 1) != 0);
  case 128: return rqx::go_hyb_<128>(p, x, out, rt, (pdl & 1) != 0);
  case 192: return rqx::go_hyb_<192>(p, x, out, rt, (pdl & 1) != 0);
  case 256: return rqx::go_hyb_<256>(p, x, out, rt, (pdl & 1) != 0);
 }
 return -2;
}
int64_t rqx_run(torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor tb, torch::Tensor cnt,
        int64_t G, int64_t nt, int64_t pdl, int64_t info) {
 rqx::P p = {};
 if (!info) {
  TORCH_CHECK(W.dim() == 4 && W.size(2) == 8 && W.size(3) == 1536 && x.dim() == 2 && out.dim() == 2
        && (x.size(0) == out.size(0) || ((pdl & 4) && nt == 16 && x.size(0) == 2 * out.size(0)))
        && x.size(1) == W.size(1) * 64 && out.size(1) == W.size(0) * 128 && x.scalar_type() == torch::kBFloat16
        && (out.scalar_type() == torch::kFloat32 || (out.scalar_type() == torch::kBFloat16 && nt >= 64)) && x.size(0) <= nt && G >= W.size(0) && esc.numel() >= G * 8 * 32 * 8 + G + 1 + 2 * W.size(0)
        && tb.numel() >= W.size(0) && cnt.numel() >= ((pdl & 4) ? 1 : 2 * W.size(0))
        && (!(pdl & 4) || (G == 128 && W.size(0) == 36 && W.size(1) == 128 && ((pdl >> 1) & 1))), "rqx: shapes");
  p.W = (const uint8_t*)W.data_ptr(); p.esc = (const uint4*)esc.data_ptr(); p.tb = (const uint32_t*)tb.data_ptr();
  p.out = out.data_ptr(); p.cnt = cnt.data_ptr<int>();
  p.m = (int)out.size(0); p.N = (int)out.size(1); p.KC = (int)W.size(1); p.NB = (int)W.size(0); p.G = (int)G;
  p.zf = (int)(((pdl >> 1) & 1) | ((x.size(0) == 2 * out.size(0)) ? 2 : 0) | (((pdl >> 7) & 1) ? 4 : 0)); // bit 2: PPW2 (2 pre-wait stages)
  p.lt = (int)((pdl >> 6) & 1);
 }
 int r = -2;
 switch (nt) {
@@CASES@@
 }
 return r;
}
"""
RQX_NTS = (16, 32, 48, 64, 96, 128, 192, 256) # NT48: 33..48-token tiles
# WN: the pooler's weight stream is evict_normal from this many tokens, so it flushes the earlier phases' L2 lines
# before the MoE phase (evict_first kept them: the MoE phase ran 2.5 us slower); not on the <= 95-token path
# (outputs in the persistent zeroed buffer; WN measured -1% there at 80 tokens)
RQX_WN_MIN = 96
RQB = True # BF16-output rqx instances (token tiles >= 64) for the qkv rows VJA reads (BF16 rows; PDL into the flat grid)

def _rqx_wgmma(n):
 """wgmma_<n>: wgmma.mma_async m64n<n>k16 f32 += bf16 (A: 4 registers) x bf16 (B: smem descriptor), scale-d from a
    register (0 on a segment's first k16: no accumulator zero-fill)"""
 nd = n // 2
 d = ", ".join("%%%d" % i for i in range(nd))
 a = ", ".join("%%%d" % (nd + i) for i in range(4))
 outs = ", ".join('"+f"(D[%d])' % i for i in range(nd))
 return (("template <> __device__ __forceinline__ void wgmma_<%d>(float (&D)[%d], const uint32_t* a, uint64_t desc, int scd) {\n"
    "  asm volatile(\"{\\n.reg .pred p;\\nsetp.ne.b32 p, %%%d, 0;\\n"
    "wgmma.mma_async.sync.aligned.m64n%dk16.f32.bf16.bf16 {%s}, {%s}, %%%d, p, 1, 1, 0;\\n}\\n\"\n"
    "    : %s\n    : \"r\"(a[0]), \"r\"(a[1]), \"r\"(a[2]), \"r\"(a[3]), \"l\"(desc), \"r\"(scd));\n}\n")
    % (n, nd, nd + 5, n, d, a, nd + 4, outs))

# rqx's three kernels share _RQX_BODY (compile-time flags LEAN / HYB): rqx_k, rqx_kl (rqx_k with a 136-register math
# budget under __maxnreg__(104), launched at NT <= 32) and rqx_kh (pooler + router hybrid: two output maps, to / tr)
_RQX_HEADS = (
 "template <int NT, bool BF, bool RE = false, bool DR = false>\n__global__ void __launch_bounds__(384, 1) rqx_k(const P p, "
 "const __grid_constant__ Tmap tx, const __grid_constant__ Tmap to) {\n constexpr bool LEAN = false, HYB = false;\n"
 " const Tmap& tr = to; void* const rt_ptr = nullptr; // (HYB only)\n",
 "template <int NT, bool BF, bool RE = false, bool DR = false>\n__global__ void __maxnreg__(104) rqx_kl(const P p, "
 "const __grid_constant__ Tmap tx, const __grid_constant__ Tmap to) {\n constexpr bool LEAN = true, HYB = false;\n"
 " const Tmap& tr = to; void* const rt_ptr = nullptr; // (HYB only)\n",
 "template <int NT, bool BF = false, bool RE = false>\n__global__ void __launch_bounds__(384, 1) rqx_kh(const P p, void* rt_ptr, "
 "const __grid_constant__ Tmap tx, const __grid_constant__ Tmap to, const __grid_constant__ Tmap tr) {\n"
 " constexpr bool LEAN = false, HYB = true, DR = false;\n")
_RQX_BODY = r"""// One body for three kernels (compile-time variants): rqx_k (BF16 or FP32 out), rqx_kl (= rqx_k with a 136-register math
// budget under __maxnreg__(104): the lean launch at NT <= 32) and rqx_kh (HYB: the pooler + router in one launch, its blocks
// b < 32 = the 4096 BF16 pooled columns into `to`, b >= 32 = the 512 FP32 router columns into `tr` / rt_ptr).
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
 using C = std::conditional_t<HYB, CfgHyb<NT>, Cfg<NT, BF, DR>>;
 constexpr int ST = C::ST, XB = C::XB, WB = C::WB, ND = C::ND, OB = C::OB;
 extern __shared__ __align__(1024) uint8_t smem[];
 const uint32_t sraw = (uint32_t)__cvta_generic_to_shared(smem), sbase = (sraw + 1023u) & ~1023u;
 const uint32_t xring = sbase, wring = sbase + ST * XB, stg = wring + ST * WB, bars = wring + ST * WB + 2 * OB;
 const uint32_t full = bars, wempty = bars + 8 * ST, xempty = bars + 16 * ST, zflag = bars + 24 * ST;
 const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
 const int c = blockIdx.x;
 const int* part = (const int*)p.esc + (size_t)p.G * 2048; // [G + 1] start units | [NB] first CTA | [NB] last CTA
 const int u0 = __ldg(part + c), n = __ldg(part + c + 1) - u0;
 if (n <= 0) return;
 const int b0 = RE ? (32 + (c >> 5)) : (u0 / p.KC), b1 = RE ? (c >> 2) : ((u0 + n - 1) / p.KC);
 uint4 E4 = make_uint4(~0u, ~0u, ~0u, ~0u), E5 = E4;
 if constexpr (NT <= 128) { if (warp < 8) { E4 = __ldg(p.esc + (((size_t)c * 8 + warp) * 32 + lane) * 2); E5 = __ldg(p.esc + (((size_t)c * 8 + warp) * 32 + lane) * 2 + 1); } }
 uint32_t hs = E4.x >> 17;
 if (tid == 0) {
  for (int i = 0; i < ST; i++) {
   asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(full + 8 * i), "r"(2));
   asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(wempty + 8 * i), "r"(8));
   asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(xempty + 8 * i), "r"(8));
  }
  asm volatile("st.shared.v2.u32 [%0], {%1, %1};\n" :: "r"(zflag), "r"(0) : "memory");
  asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
 }
 if (tid == 288) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tx) : "memory");
 if constexpr (HYB) {
  if (tid == 289) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&to) : "memory");
  if (tid == 290) asm volatile("prefetch.tensormap [%0];\n" :: "l"((unsigned long long)&tr) : "memory");
 }
 __syncthreads();
 if (warp >= 8) { // ---------------- producer warpgroup: W lane (warp 8), x lane (warp 9), zeroing (warps 10-11)
  asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n");
  if (warp == 8 && lane == 0) { // the weight stream needs no predecessor: it starts before griddepcontrol.wait
   uint64_t pol;
   if (p.wn) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;\n" : "=l"(pol));
   else asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
   const uint8_t* src = p.W + (size_t)u0 * WB;
   int slot = 0;
   uint32_t ph = 1;
   for (int i = 0; i < n; i++) {
    if constexpr (RE) { if (i == ((p.zf & 2) ? 3 : (p.zf & 4) ? 2 : -1)) asm volatile("griddepcontrol.wait;\n" ::: "memory"); } // PPW: 3 (H3 rows) / 2 (from 9 tokens, PPWA) pre-wait stages
    if constexpr (C::PW) { // B20W-PW: slot i % ST is refilled only after stage i - ST + 1 is handed back (no WAR)
     if (i >= ST) { const int j = i - ST + 1; wait_(wempty + 8 * (j % ST), (uint32_t)((j / ST) & 1)); }
    } else if (i >= ST) wait_(wempty + 8 * slot, ph);
    expect_(full + 8 * slot, WB);
    bulk_(wring + slot * WB, src + (size_t)i * WB, WB, full + 8 * slot, pol);
    if (++slot == ST) { slot = 0; ph ^= 1u; }
   }
  } else if (warp == 9 && lane == 0) {
   asm volatile("griddepcontrol.wait;\n" ::: "memory");
   // LTRU only in the DR instances (the 16-token unpooler; compile-time so every other instance keeps its v198 SASS)
   if (DR ? !p.lt : true) asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
   uint64_t pol;
   asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol));
   int slot = 0, kc = RE ? ((c & 31) * 4) : (u0 % p.KC);
   uint32_t ph = 1;
   for (int i = 0; i < n; i++) {
    if (i >= ST) wait_(xempty + 8 * slot, ph);
    expect_(full + 8 * slot, XB);
    tile_(xring + slot * XB, &tx, kc * 64, 0, full + 8 * slot, pol);
    if constexpr (RE) { if (i == 3) kc = (c & 3) * 32; else ++kc; }
    else if (++kc == p.KC) kc = 0;
    if (++slot == ST) { slot = 0; ph ^= 1u; }
   }
   if constexpr (DR) if (p.lt) { // LTRU: the boundary lands only once this CTA's last x stage is in shared memory (B20a)
    const int j = n - 1;
    wait_(full + 8 * (j % ST), (uint32_t)((j / ST) & 1));
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
   }
  } else if (warp >= 10 && p.zf) { // the output is already zero: the block segments' adds may start at once
   if (tid - 320 < 2 && (RE || b0 + tid - 320 <= b1)) asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag + 4 * (tid - 320)) : "memory");
  } else if constexpr (!RE) { if (warp >= 10) { // in-kernel zeroing: every contributor of a block zeroes its token slice of the block's
   // 128 out columns, then a release increment of the block's counter; the block's adds wait until it counts all
   asm volatile("griddepcontrol.wait;\n" ::: "memory");
   const int t = tid - 320;
   constexpr int ES = BF ? 2 : 4, V = 128 * ES / 16; // 16-byte stores per row of a block
   for (int b = b0; b <= b1; b++) {
    const int f = __ldg(part + p.G + 1 + b), nc = __ldg(part + p.G + 1 + p.NB + b) - f + 1, j = c - f;
    const int r0 = (NT > 128) ? (int)((uint32_t)(j * p.m) / (uint32_t)nc) : (int)((long long)j * p.m / nc),
              r1 = (NT > 128) ? (int)((uint32_t)((j + 1) * p.m) / (uint32_t)nc) : (int)((long long)(j + 1) * p.m / nc);
    if constexpr (HYB) { // BF16 pooled rows (4096 columns) / FP32 router rows (512 columns)
     if (b < 32) {
      for (int e = t; e < (r1 - r0) * 16; e += 64) {
       uint8_t* d = (uint8_t*)p.out + ((size_t)(r0 + (e >> 4)) * 4096 + (size_t)b * 128) * 2 + (e & 15) * 16;
       asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
     } else {
      for (int e = t; e < (r1 - r0) * 32; e += 64) {
       uint8_t* d = (uint8_t*)rt_ptr + ((size_t)(r0 + (e >> 5)) * 512 + (size_t)(b - 32) * 128) * 4 + (e & 31) * 16;
       asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
      }
     }
    } else {
     for (int e = t; e < (r1 - r0) * V; e += 64) {
      uint8_t* d = (uint8_t*)p.out + ((size_t)(r0 + e / V) * p.N + (size_t)b * 128) * ES + (e % V) * 16;
      asm volatile("st.global.v4.u32 [%0], {%1, %1, %1, %1};\n" :: "l"(d), "r"(0) : "memory");
     }
    }
   }
   asm volatile("fence.proxy.async.global;\n" ::: "memory"); // generic zero stores -> the TMA (async proxy) adds
   asm volatile("bar.sync 4, 64;\n" ::: "memory");
   if (t < 2 && b0 + t <= b1) {
    const int b = b0 + t, nc = __ldg(part + p.G + 1 + p.NB + b) - __ldg(part + p.G + 1 + b) + 1;
    asm volatile("red.release.gpu.global.add.u32 [%0], 1;\n" :: "l"(p.cnt + b) : "memory");
    uint32_t v = 0; // bounded: a grid that is not co-resident traps instead of hanging
    for (int it = 0; it < (1 << 22); it++) {
     asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p.cnt + b) : "memory");
     if ((int)v >= nc) break;
     __nanosleep(128);
    }
    if ((int)v < nc) asm volatile("trap;");
    asm volatile("fence.proxy.async.global;\n" ::: "memory");
    asm volatile("st.release.cta.shared.u32 [%0], 1;\n" :: "r"(zflag + 4 * t) : "memory");
    // the block's last poller resets both counters for the next launch
    if (atomicAdd(p.cnt + p.NB + b, 1) == nc - 1) { p.cnt[b] = 0; p.cnt[p.NB + b] = 0; }
   }
  } }
  return;
 }
 // ---------------- math warpgroups: warp w of WG g decodes W rows 64 g + 16 w .. +15 of the block (tile = warp)
 if constexpr (LEAN) asm volatile("setmaxnreg.inc.sync.aligned.u32 136;\n");
 else asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n");
 const int g = warp >> 2, w = warp & 3;
 if constexpr (NT > 128) {
  E4 = __ldg(p.esc + (((size_t)c * 8 + warp) * 32 + lane) * 2);
  E5 = __ldg(p.esc + (((size_t)c * 8 + warp) * 32 + lane) * 2 + 1);
  hs = E4.x >> 17;
 }
 const uint32_t wl = wring + warp * 1536 + lane * 16;
 const uint64_t xd0 = desc_(xring);
 float D[ND]; // never zero-filled: scale-d 0 on a segment's first k16
 uint32_t A0[16], A1[16];
#pragma unroll
 for (int i = 0; i < 16; i++) A0[i] = A1[i] = 0u;
 uint4 Q0 = make_uint4(0, 0, 0, 0), Q1 = Q0, Q2 = Q0;
 uint32_t Tb = __ldg(p.tb + b0);
 int seg = 0; // block segments done
 auto epi = [&](int b) { // the segment's partial tile -> staging -> TMA reduce-add into block b's 128 columns
  const uint32_t slab = stg + g * OB;
  const bool issuer = w == 0 && lane == 0;
  if (seg > 0) { // the previous segment's add must have read the staging
   if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
   asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
  }
  if (HYB ? b < 32 : BF) { // BF16 out (each side under `if constexpr`: rqx_k / rqx_kl instantiate only their own side)
   if constexpr (HYB || BF) {
   if constexpr (NT > 128 && C::OB == 16384) { // 2 token passes (128 + NT - 128) through one 16-KB staging slab
    const int m = lane >> 3, j = lane & 7;
    auto do_bf = [&](auto tp_c) {
     constexpr int tp = decltype(tp_c)::value, TB = tp ? (NT - 128) / 8 : 16;
     if constexpr (tp == 1) {
      if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
     }
#pragma unroll
     for (int tb = 0; tb < TB; tb += 2) {
      uint32_t r[4];
#pragma unroll
      for (int q = 0; q < 4; q++) asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r[q]) : "f"(D[tp * 64 + 4 * tb + 2 * q + 1]), "f"(D[tp * 64 + 4 * tb + 2 * q]));
      const int tok = (tb + (m >> 1)) * 8 + j;
      const uint32_t a = slab + tok * 128 + ((((w * 2 + (m & 1)) ^ (tok & 7))) << 4);
      asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n" :: "r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
     }
     asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
     asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
     if (issuer) {
      if constexpr (tp == 0) {
       uint32_t f = 0;
       for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag + 4 * (RE ? seg : (b - b0))) : "memory");
       if (!f) asm volatile("trap;");
       asm volatile("fence.proxy.async.global;\n" ::: "memory");
      }
      const int cb = b * 128 + 64 * g;
      asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n" :: "l"((unsigned long long)&to), "r"(cb), "r"(tp * 128), "r"(slab) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
     }
    };
    do_bf(std::integral_constant<int, 0>{});
    if (p.m > 128) do_bf(std::integral_constant<int, 1>{});
    ++seg; return;
   }
   // [NT tok][64 bf16], 128 B swizzle (one box): packed cvt + stmatrix.trans, 2 token blocks per x4
   const int m = lane >> 3, j = lane & 7;
#pragma unroll
   for (int tb = 0; tb < NT / 8; tb += 2) {
    uint32_t r[4];
#pragma unroll
    for (int q = 0; q < 4; q++) asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r[q]) : "f"(D[4 * tb + 2 * q + 1]), "f"(D[4 * tb + 2 * q]));
    const int tok = (tb + (m >> 1)) * 8 + j;
    const uint32_t a = slab + tok * 128 + ((((w * 2 + (m & 1)) ^ (tok & 7))) << 4);
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
          :: "r"(a), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]) : "memory");
   }
   }
  } else { // FP32 out: [2 boxes: rows 0-31, 32-63][NT tok][32 f32], 128 B swizzle
   if constexpr (HYB || !BF) {
    if constexpr (RE && NT == 16) {
     if ((p.zf & 2) && seg == 0 && p.m == 8) {
#pragma unroll
      for (int i = 0; i < 4; i++) D[i] += D[i + 4];
     }
    }
    const int bx = w >> 1;
    if constexpr (HYB && NT > 128 && C::OB == 16384) { // FP32 router columns at NT 256: 2 token passes x 2 boxes
     const int t0 = (lane & 3) * 2, r0 = (w & 1) * 16 + (lane >> 2);
     const uint32_t ab0i = slab + t0 * 128 + (((r0 >> 2) ^ t0) << 4) + (r0 & 3) * 4;
     const uint32_t ab1i = slab + (t0 + 1) * 128 + (((r0 >> 2) ^ (t0 + 1)) << 4) + (r0 & 3) * 4;
     const uint32_t ab2i = slab + t0 * 128 + ((((r0 + 8) >> 2) ^ t0) << 4) + (r0 & 3) * 4;
     const uint32_t ab3i = slab + (t0 + 1) * 128 + ((((r0 + 8) >> 2) ^ (t0 + 1)) << 4) + (r0 & 3) * 4;
     auto do_fp = [&](auto tp_c) {
      constexpr int tp = decltype(tp_c)::value, QL = tp ? (NT - 128) / 8 : 16;
#pragma unroll 1
      for (int pass = 0; pass < 2; ++pass) {
       if (tp > 0 || pass > 0) {
        if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
        asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
       }
       if (bx == pass) {
        uint32_t ab0 = ab0i, ab1 = ab1i, ab2 = ab2i, ab3 = ab3i;
#pragma unroll
        for (int q = 0; q < QL; ++q) {
         asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(ab0), "f"(D[tp * 64 + 4 * q]) : "memory");
         asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(ab1), "f"(D[tp * 64 + 4 * q + 1]) : "memory");
         asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(ab2), "f"(D[tp * 64 + 4 * q + 2]) : "memory");
         asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(ab3), "f"(D[tp * 64 + 4 * q + 3]) : "memory");
         ab0 += 1024; ab1 += 1024; ab2 += 1024; ab3 += 1024;
        }
       }
       asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
       asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
       if (issuer) {
        if (tp == 0 && pass == 0) {
         uint32_t f = 0;
         for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag + 4 * (b - b0)) : "memory");
         if (!f) asm volatile("trap;");
         asm volatile("fence.proxy.async.global;\n" ::: "memory");
        }
        const int cb = (b - 32) * 128 + 64 * g + pass * 32;
        asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n" :: "l"((unsigned long long)&tr), "r"(cb), "r"(tp * 128), "r"(slab) : "memory");
        asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
       }
      }
     };
     do_fp(std::integral_constant<int, 0>{});
     if (p.m > 128) do_fp(std::integral_constant<int, 1>{});
     ++seg; return;
    }
    if constexpr (HYB && NT == 192) { // FP32 router columns at NT 192: 2 boxes, one slab
     const int t0 = (lane & 3) * 2, r0 = (w & 1) * 16 + (lane >> 2);
     const uint32_t ab0i = slab + t0 * 128 + (((r0 >> 2) ^ t0) << 4) + (r0 & 3) * 4;
     const uint32_t ab1i = slab + (t0 + 1) * 128 + (((r0 >> 2) ^ (t0 + 1)) << 4) + (r0 & 3) * 4;
     const uint32_t ab2i = slab + t0 * 128 + ((((r0 + 8) >> 2) ^ t0) << 4) + (r0 & 3) * 4;
     const uint32_t ab3i = slab + (t0 + 1) * 128 + ((((r0 + 8) >> 2) ^ (t0 + 1)) << 4) + (r0 & 3) * 4;
#pragma unroll 1
     for (int pass = 0; pass < 2; ++pass) {
      if (bx == pass) {
       uint32_t ab0 = ab0i, ab1 = ab1i, ab2 = ab2i, ab3 = ab3i;
#pragma unroll
       for (int q = 0; q < ND / 4; ++q) {
        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(ab0), "f"(D[4 * q]) : "memory");
        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(ab1), "f"(D[4 * q + 1]) : "memory");
        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(ab2), "f"(D[4 * q + 2]) : "memory");
        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(ab3), "f"(D[4 * q + 3]) : "memory");
        ab0 += 1024; ab1 += 1024; ab2 += 1024; ab3 += 1024;
       }
      }
      asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      if (issuer) {
       if (pass == 0) {
        uint32_t f = 0;
        for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag + 4 * (b - b0)) : "memory");
        if (!f) asm volatile("trap;");
        asm volatile("fence.proxy.async.global;\n" ::: "memory");
       }
       const int cb = (b - 32) * 128 + 64 * g + pass * 32;
       asm volatile("cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n" :: "l"((unsigned long long)&tr), "r"(cb), "r"(0), "r"(slab) : "memory");
       asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
       if (pass == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
      }
      if (pass == 0) asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
     }
     ++seg; return;
    }
#pragma unroll
    for (int i = 0; i < ND; i++) {
     const int tok = (i >> 2) * 8 + (lane & 3) * 2 + (i & 1), rr = (w & 1) * 16 + (lane >> 2) + 8 * ((i >> 1) & 1);
     const uint32_t a = slab + bx * (NT * 128) + tok * 128 + ((((rr >> 2) ^ (tok & 7))) << 4) + (rr & 3) * 4;
     asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(a), "f"(D[i]) : "memory");
    }
    if constexpr (RE && NT == 16) {
     if ((p.zf & 2) && seg == 0 && p.m < 8) {
      asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
      const int tw = w * 32 + lane;
      if (tw < 64) {
       const int bx2 = tw >> 5, rr2 = tw & 31;
       for (int tk = 0; tk < p.m; tk++) {
        const int tk2 = tk + p.m;
        const uint32_t a0 = slab + bx2 * (16 * 128) + tk * 128 + ((((rr2 >> 2) ^ (tk & 7))) << 4) + (rr2 & 3) * 4;
        const uint32_t a1 = slab + bx2 * (16 * 128) + tk2 * 128 + ((((rr2 >> 2) ^ (tk2 & 7))) << 4) + (rr2 & 3) * 4;
        float v0, v1;
        asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v0) : "r"(a0));
        asm volatile("ld.shared.f32 %0, [%1];\n" : "=f"(v1) : "r"(a1));
        asm volatile("st.shared.f32 [%0], %1;\n" :: "r"(a0), "f"(v0 + v1) : "memory");
       }
      }
     }
    }
   }
  }
   asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  asm volatile("bar.sync %0, 128;\n" :: "r"(2 + g) : "memory");
  if (issuer) {
   uint32_t f = 0; // the block's zeroing is complete (bounded spin, trap on timeout)
   for (int it = 0; it < (1 << 24) && !f; it++) asm volatile("ld.acquire.cta.shared.u32 %0, [%1];\n" : "=r"(f) : "r"(zflag + 4 * (RE ? seg : (b - b0))) : "memory");
   if (!f) asm volatile("trap;");
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
#define RQX_OP "cp.reduce.async.bulk.tensor.2d.global.shared::cta.add.tile.bulk_group [%0, {%1, %2}], [%3];\n"
   if constexpr (HYB) {
    if (b < 32) {
     const int cb = b * 128 + 64 * g;
     asm volatile(RQX_OP :: "l"((unsigned long long)&to), "r"(cb), "r"(0), "r"(slab) : "memory");
    } else {
     const int cb = (b - 32) * 128 + 64 * g;
     asm volatile(RQX_OP :: "l"((unsigned long long)&tr), "r"(cb), "r"(0), "r"(slab) : "memory");
     asm volatile(RQX_OP :: "l"((unsigned long long)&tr), "r"(cb + 32), "r"(0), "r"(slab + NT * 128) : "memory");
    }
   } else {
    const int cb = b * 128 + 64 * g;
    asm volatile(RQX_OP :: "l"((unsigned long long)&to), "r"(cb), "r"(0), "r"(slab) : "memory");
    if constexpr (!BF) asm volatile(RQX_OP :: "l"((unsigned long long)&to), "r"(cb + 32), "r"(0), "r"(slab + NT * 128) : "memory");
   }
   asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
  }
  ++seg;
 };
 auto ldrs = [&](int s) { // full wait, LDS of this warp's 48 B per lane, W slot released
  const int slot = s % ST;
  wait_(full + 8 * slot, (s / ST) & 1);
  const uint32_t a = wl + slot * WB;
  Q0 = lds_(a); Q1 = lds_(a + 512); Q2 = lds_(a + 1024);
  __syncwarp();
  if (lane == 0) arrive_(wempty + 8 * slot);
 };
 auto xrels = [&](int s) {
  __syncwarp();
  if (lane == 0) arrive_r(xempty + 8 * (s % ST));
 };
 // stage s (t = s - sb within its segment): decode -> 4 wgmma -> LDS of s + 1 -> wait_group 1 -> release x of s - 1
 auto round = [&](int s, int t, int lim, uint32_t (&A)[16], uint32_t (&Ap)[16]) {
  {
   uint32_t H[8];
   hi8_(Q2, Tb, H);
   fix_(H, s, E4, E5, hs);
   prmtA_(Q0, Q1, H, A);
  }
  facc_<ND>(D);
  asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
  const uint64_t d = xd0 + (uint64_t)(((s % ST) * XB) >> 4);
#pragma unroll
  for (int q = 0; q < 4; q++) wgmma_<NT>(D, A + 4 * q, d + 2 * q, t | q);
  asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
  facc_<ND>(D);
  if (s + 1 < (NT > 128 ? lim : n)) ldrs(s + 1);
  asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
  fa_(Ap);
  if (t > 0) xrels(s - 1);
 };
 // a block segment [sb, se): the first stage peeled (scale-d 0), then pairs: no other branch in the loop (a
 // data-dependent branch there makes ptxas serialize the wgmma, C7518; a stage counter relative to the CTA, as rq's,
 // keeps the slot arithmetic on the uniform datapath: -0.3..-1.3 us vs the earlier running-slot loop)
 auto runseg = [&](int sb, int se, int b) {
  round(sb, 0, se, A0, A1);
  int t = 1;
#pragma unroll 1
  for (; sb + t + 1 < se; t += 2) { round(sb + t, t, se, A1, A0); round(sb + t + 1, t + 1, se, A0, A1); }
  if (sb + t < se) round(sb + t, t, se, A1, A0);
  asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
  facc_<ND>(D);
  fa_(A0); fa_(A1);
  xrels(se - 1);
  epi(b);
 };
 ldrs(0);
 if constexpr (RE) {
  runseg(0, 4, b0);
  if (w == 0 && lane == 0) {
   asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
   asm volatile("fence.proxy.async.global;\n" ::: "memory");
  }
  asm volatile("bar.sync 1, 256;\n" ::: "memory");
  if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 4;\n" :: "l"(p.cnt) : "memory");
  Tb = __ldg(p.tb + b1);
  runseg(4, n, b1);
 } else {
  const int se0 = min(n, (b0 + 1) * p.KC - u0);
  runseg(0, se0, b0);
  if (b1 > b0) {
   if constexpr (NT > 128) ldrs(se0);
   Tb = __ldg(p.tb + b1);
   runseg(se0, n, b1);
  }
 }
 if (w == 0 && lane == 0) { // adds complete (and visible to the async proxy) before the CTA exits
  asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory");
  asm volatile("fence.proxy.async.global;\n" ::: "memory");
 }
#endif
}
"""
def _rqx_source():
 def _cs(nt):
  if nt > 128:
   return "    case %d: r = out.scalar_type() == torch::kBFloat16 ? rqx::go_<%d, true>(p, x, out, (pdl & 1) != 0, (int)info) : -2; break;" % (nt, nt)
  re_br = ("(pdl & 4) ? rqx::go_<%d, false, true>(p, x, out, (pdl & 1) != 0, (int)info) : " % nt) if nt <= 64 else ""
  if nt >= 48:
   return ("    case %d: r = out.scalar_type() == torch::kBFloat16 ? rqx::go_<%d, true>(p, x, out, (pdl & 1) != 0, (int)info)"
       " : (%srqx::go_<%d, false>(p, x, out, (pdl & 1) != 0, (int)info)); break;") % (nt, nt, re_br, nt)
  dr_br = "(pdl & 8) ? rqx::go_<16, false, false, true>(p, x, out, (pdl & 1) != 0, (int)info) : " if nt == 16 else "" # DRU
  return "    case %d: r = %s%srqx::go_<%d, false>(p, x, out, (pdl & 1) != 0, (int)info); break;" % (nt, re_br, dr_br, nt)
 cases = "\n".join(_cs(nt) for nt in RQX_NTS)
 src = (_RQX_SRC.replace("@@WGMMA@@", "".join(_rqx_wgmma(n) for n in RQX_NTS)).replace("@@CASES@@", cases)
        .replace("@@KERNELS@@", "".join(h + _RQX_BODY for h in _RQX_HEADS)))
 return src + _SXQ_SRC.replace("@@WG@@", _sxq_wgmma()) + _UX_SRC.replace("@@WG@@", _ux_wgmma(128))
_RQX_EXT = None

def _rqxext():
 global _RQX_EXT
 if _RQX_EXT is None:
  _RQX_EXT = load_inline("okc_rqx_wn_u168np_nt48_ppw3_t8_ltru_ltc_pw6ak_pwdr13_ppwa", cpp_sources="int64_t rqx_run(torch::Tensor W, torch::Tensor x, torch::Tensor out, "
       "torch::Tensor esc, torch::Tensor tb, torch::Tensor cnt, int64_t G, int64_t nt, int64_t pdl, int64_t info);"
       "int64_t rqx_run_hyb(torch::Tensor W, torch::Tensor x, torch::Tensor out, torch::Tensor rt, torch::Tensor esc, torch::Tensor tb, torch::Tensor cnt, int64_t G, int64_t nt, int64_t pdl);"
       "int64_t sxq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor cnt, int64_t query);"
       "int64_t ux_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, int64_t cfg);",
       cuda_sources=_rqx_source(), functions=["rqx_run", "rqx_run_hyb", "sxq_run", "ux_run"],
       extra_cuda_cflags=["-gencode=arch=compute_90a,code=sm_90a", "-O3", "-DNDEBUG", "--expt-relaxed-constexpr"],
       extra_ldflags=["-lcuda"], verbose=False)
 return _RQX_EXT
# ------------------------------------------------------------------------------------------------ packing (prepare)
_RQX_OS = (0, 8, 16, 24, 4, 12, 20, 28) # rq's 4-bit code layout (variant 1): exponent offsets ...
_RQX_SS = (7, 15, 23, 31, 11, 19, 27, 3) # ... and sign bits of the 8 values of a lane's step

def _rqx_pack_nat(w):
 """bf16 [N, K] -> A fragments [N/16, K/64, 4 steps, 32 lanes, 8]: step q, lane g*4+t, value v = (kh, half, e) holds
    W[16T + 8*half + g][64c + 16q + 8*kh + 2t + e]"""
 N, K = w.shape
 W = w.view(N // 16, 2, 8, K // 64, 4, 2, 4, 2) # T, half, g, c, q, kh, t, e
 return W.permute(0, 3, 4, 2, 6, 5, 1, 7).reshape(N // 16, K // 64, 4, 32, 8).contiguous()

def _rqx_c12(fr):
 """fragments [T, KC, 4, 32, 8] -> (data uint8 [T, KC, 3, 32, 16], base [T/8] per 128-row block, escapes [E, 6]
    (tile, chunk, step, lane, value, xor)): each block's hi bytes as a 3-bit offset in its own 8-exponent window"""
 T, KC = fr.shape[:2]
 dev = fr.device
 b = fr.view(torch.int16).int() & 0xffff
 h7, sg = (b >> 8) & 127, b >> 15
 hb = h7.view(T // 8, -1)
 hist = torch.zeros((T // 8, 128), dtype=torch.long, device=dev).scatter_add_(1, hb.long(), torch.ones_like(hb, dtype=torch.long))
 B = hist.unfold(1, 8, 1).sum(2).argmax(1) # [NB] window base (<= 120)
 Bt = B.repeat_interleave(8)[:, None, None, None, None]
 d = h7 - Bt
 inw = (d >= 0) & (d < 8)
 d = torch.where(inw, d, 0).long()
 C = ((d << torch.tensor(_RQX_OS, device=dev)) | (sg.long() << torch.tensor(_RQX_SS, device=dev))).sum(-1)
 C = torch.where(C >= 2 ** 31, C - 2 ** 32, C).int()
 lo = (b & 255).to(torch.uint8)
 p0 = lo[:, :, 0:2].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
 p1 = lo[:, :, 2:4].permute(0, 1, 3, 2, 4).reshape(T, KC, 32, 16)
 p2 = C.permute(0, 1, 3, 2).contiguous().view(torch.uint8).view(T, KC, 32, 16)
 data = torch.stack((p0, p1, p2), 2).contiguous()
 ei = (~inw).nonzero()
 esc = torch.cat((ei, (h7[tuple(ei.t())] ^ Bt.flatten()[ei[:, 0]])[:, None].long()), 1)
 return data, B, esc

def _rqx_unc12(data, B, esc):
 """independent decoder (mirrors the kernel's byte permutes) for the exactness proof"""
 T, KC = data.shape[:2]
 dev = data.device
 w = data.view(torch.int32).view(T, KC, 3, 32, 4).long() & 0xffffffff
 L = torch.stack((w[:, :, 0, :, 0], w[:, :, 0, :, 1], w[:, :, 0, :, 2], w[:, :, 0, :, 3], w[:, :, 1, :, 0], w[:, :, 1, :, 1],
      w[:, :, 1, :, 2], w[:, :, 1, :, 3]), 2).view(T, KC, 4, 2, 32)
 C = w[:, :, 2].permute(0, 1, 3, 2)
 off = (C[..., None] >> torch.tensor(_RQX_OS, device=dev)) & 7
 sgn = (C[..., None] >> torch.tensor(_RQX_SS, device=dev)) & 1
 hi = (B.repeat_interleave(8)[:, None, None, None, None] + off) | (sgn << 7)
 lob = (L.permute(0, 1, 2, 4, 3)[..., None] >> (8 * torch.arange(4, device=dev))) & 255
 val = (hi << 8) | lob.reshape(T, KC, 4, 32, 8)
 if len(esc):
  t, c, j, l, vv, x = esc.t()
  val[t, c, j, l, vv] ^= x << 8
 return val.int()

def _rqx_pack(w):
 """W bf16 [N, K] (128 | N, 64 | K) -> (lay uint8 [NB][KC][8][1536], tb int32 [NB], escapes) or None if not exact"""
 N, K = w.shape
 if N % 128 or K % 64:
  return None
 fr = _rqx_pack_nat(w)
 data, B, esc = _rqx_c12(fr)
 if not torch.equal(_rqx_unc12(data, B, esc), fr.view(torch.int16).int() & 0xffff):
  return None
 T, KC = data.shape[:2]
 lay = data.reshape(N // 128, 8, KC, 1536).permute(0, 2, 1, 3).contiguous()
 tb = (B * 0x01010101).to(torch.int64)
 tb = torch.where(tb >= 2 ** 31, tb - 2 ** 32, tb).int().contiguous()
 return lay, tb, esc

# WP: cost-weighted stream-K ranges (unit = one stage) for pooler_router when G is not a multiple of its 36 blocks: a
# CTA straddling a block pays a mid-run epilogue (WP_EM, WP_EMR after a router block); the last 4 blocks (router hi | lo
# rows: escape-heavy codes, FP32 epilogue) cost WP_RHO per stage and WP_ER at the CTA's end (fitted on in-layer per-CTA
# stamps at 128 tokens; equal ranges left those CTAs 2-5 us behind the median)
WP_RHO, WP_EM, WP_EMR, WP_ER = 1.16, 3, 3.36, 2.6 # WPR: straddle refit on 96..256-tok stamps

def partition(NB, KC, G, eq=False):
 """CTA start units [G + 1] over the NB x KC (block, stage) units: equal ranges (pooler_router: WP cost-weighted)"""
 U = NB * KC
 w = None if eq else _wp_part(NB, KC, G)
 return w[0] if w else [c * U // G for c in range(G + 1)]

def _wp_part(NB, KC, G):
 """(starts, cost cap in stages) of the WP ranges, or None where equal ranges apply"""
 U = NB * KC
 if NB != 36 or G % NB == 0 or G >= U:
  return None
 def fill(cap):
  st, u = [0], 0
  while u < U and len(st) <= G:
   cost, b0 = 0.0, u // KC
   while u < U:
    b = u // KC
    add = WP_RHO if b >= NB - 4 else 1.0
    if b != b0 and u % KC == 0 and u > st[-1]:
     add += WP_EMR if b - 1 >= NB - 4 else WP_EM
    if cost + add + (WP_ER if b >= NB - 4 else 0.0) > cap and u > st[-1]:
     break
    cost += add
    u += 1
   st.append(u)
  return st if u >= U else None
 lo, hi = U / G, 2.0 * U / G + 4 * (WP_EMR + WP_ER)
 for _ in range(40):
  mid = 0.5 * (lo + hi)
  if fill(mid) is None:
   lo = mid
  else:
   hi = mid
 st = fill(hi)
 return st + [U] * (G + 1 - len(st)), hi

def _rqx_cursors(esc, NB, KC, G, dev, eq=False):
 """escape cursors for a G-CTA grid: [G][8 warps][32 lanes][8] entries (seq << 17 | lane << 12 | reg << 8 | half << 7 |
    xor7, seq = the stage's index in the CTA's unit range), stage-sorted, ~0-padded, then the partition table ([G + 1]
    start units, [NB] first CTA, [NB] last CTA of each block); None if a lane has more than 8"""
 U = NB * KC
 st = torch.tensor(partition(NB, KC, G, eq), dtype=torch.long, device=dev)
 blk = torch.arange(NB, device=dev)
 cnt = st[1:] - st[:-1]
 first = torch.searchsorted(st[1:], blk * KC, right=True)
 last = torch.searchsorted(st[:-1], (blk + 1) * KC, right=False) - 1
 arr = torch.full((G * 8 * 32 * 8,), 0xffffffff, dtype=torch.long, device=dev)
 if len(esc):
  tile, ch, q, ln, v, xr = [t.long() for t in esc.t()]
  unit = (tile // 8) * KC + ch
  c = torch.searchsorted(st[1:], unit, right=True) # the CTA whose range [st[c], st[c + 1]) holds unit
  seq = unit - st[c]
  ent = (seq << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
  slot = (c * 8 + tile % 8) * 32 + ln
  o = torch.argsort(slot * 65536 + seq)
  slot, ent = slot[o], ent[o]
  rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
  if int(rank.max()) >= 8: # (WP ranges: retry with equal ranges)
   return None if eq or NB != 36 else _rqx_cursors(esc, NB, KC, G, dev, True)
  arr[slot * 8 + rank] = ent
 arr = torch.cat((arr, st, first, last))
 assert int(cnt.min()) >= 0 and bool((last >= first).all())
 return torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous()

def _rqx_prepare(w):
 """12-bit pack of one projection weight for rqx (None if the exact pack is impossible)."""
 pk = _rqx_pack(w)
 if pk is None:
  return None
 lay, tb, esc = pk
 return {"lay": lay, "tb": tb, "esc": esc, "cnt": torch.zeros(2 * lay.shape[0], dtype=torch.int32, device=w.device),
    "cur": {}}

def _rqx_prepare_pool_re(r):
 """Router-early G=128 zero-straddle schedule for pooler_router [36, 128, 8, 1536]: 4 router stages + 32 pooler stages."""
 if r is None or r["lay"].shape[:2] != (36, 128):
  return None
 lay, esc, dev = r["lay"], r["esc"], r["lay"].device
 c = torch.arange(128, device=dev)
 r_blk = (32 + (c >> 5))[:, None].expand(128, 4)
 r_kc = (c & 31)[:, None] * 4 + torch.arange(4, device=dev)[None, :]
 p_blk = (c >> 2)[:, None].expand(128, 32)
 p_kc = (c & 3)[:, None] * 32 + torch.arange(32, device=dev)[None, :]
 lay_re = torch.cat((lay[r_blk, r_kc], lay[p_blk, p_kc]), dim=1).contiguous().view(36, 128, 8, 1536)
 arr = torch.full((128 * 8 * 32 * 8,), 0xffffffff, dtype=torch.long, device=dev)
 if len(esc):
  tile, ch, q, ln, v, xr = [t.long() for t in esc.t()]
  blk = tile // 8
  is_r = blk >= 32
  cta = torch.where(is_r, ((blk - 32) << 5) | (ch >> 2), (blk << 2) | (ch >> 5))
  seq = torch.where(is_r, ch & 3, 4 + (ch & 31))
  ent = (seq << 17) | (ln << 12) | ((q * 4 + v // 2) << 8) | ((v % 2) << 7) | xr
  slot = (cta * 8 + tile % 8) * 32 + ln
  o = torch.argsort(slot * 65536 + seq)
  slot, ent = slot[o], ent[o]
  rank = torch.arange(len(slot), device=dev) - torch.searchsorted(slot, slot)
  if int(rank.max()) >= 8:
   return None
  arr[slot * 8 + rank] = ent
 st = torch.arange(129, dtype=torch.long, device=dev) * 36
 pad = torch.zeros(72, dtype=torch.long, device=dev)
 arr = torch.cat((arr, st, pad))
 cur = torch.where(arr >= 2 ** 31, arr - 2 ** 32, arr).int().contiguous()
 return {"lay": lay_re, "tb": r["tb"], "cur": cur}
# rqx cost model (us, fitted standalone on this GPU, m 16..128): fixed launch + ring fill + the zeroing handshake + one
# reduce-add, the per-stage stream of one CTA (12 KB of 12-bit weights + its x tile), and the extra cost of a grid whose
# CTAs straddle two blocks (a second reduce-add, and TPC partners no longer share x tiles: unpool m128 G 132 vs 128 +2.5)
RQX_T0, RQX_TS, RQX_TE = 3.0, 0.5, 2.0
# from this many tokens o, the unpooler and the pooler + router (where pool_re does not run) take rqx (standalone at 16 / 32 tokens: pooler + router
# 17.5 / 17.8 us vs the stream-K GEMM's 19.2 / 19.8, unpooler 15.7 / 15.6 vs sk2 / stream-K 16.8 / 16.5)
RQX_SMALL_MIN = 33
# RLQ: the qkv projection (the step's first GEMM) on rqx from the token count where the stream-K GEMM needs wgmma
# (3 token tiles, dgemm_wg) up to the lean instances' NT = 32: their launch takes 104 of 168 registers per thread
# (__maxnreg__; math warpgroups setmaxnreg 136, no spills at NT 16/32) and the max smem carveout, so the attention
# kernel's PDL-early CTAs (swd / VJA, pre-wait gathers) stay resident beside it; the full-register launch fills the
# register file and lost 3-5% in-layer. Below 17 tokens dgemm_q's 3 small CTAs per SM leave more room for swd.
RLQ_MIN_TOKENS, RLQ_MAX_TOKENS = 17, 32
ONLY_POOL, ONLY_UNP = True, True

def _rqx_grid(r, m, sms):
 """The cheapest one-wave stream-K grid for m tokens (None above 256 tokens or if no escape cursor fits)."""
 if m > max(RQX_NTS):
  return None
 NB, KC = r["lay"].shape[:2]
 best = None
 for G in sorted({NB * k for k in range(1, sms // NB + 1)} | {sms}):
  if G < NB or G > sms:
   continue
  w = _wp_part(NB, KC, G) # WPG: a WP grid is priced by its own max CTA cost (straddles included)
  per = w[1] if w else -(-NB * KC // G)
  segs = 1 if (w or G % NB == 0) else 2 # G = NB x KS: block boundaries fall on CTA boundaries
  t = RQX_T0 + per * RQX_TS + (segs - 1) * RQX_TE
  if best is None or t < best[0]:
   best = (t, G)
 if best is None:
  return None
 G = best[1]
 if G not in r["cur"]:
  r["cur"][G] = _rqx_cursors(r["esc"], NB, KC, G, r["lay"].device)
 return G if r["cur"][G] is not None else None

def _rqx_run(r, x, y, G, zf=False, dr=False, lt=False):
 """zf: y is already zero (the step's persistent buffer): no in-kernel zeroing; dr: the 12-stage ring (NT 16, FP32 out);
    lt: dependents launch once the x stream has landed (LTRU, the unpooler; only on the 16-token DR ring: at 33..64 tokens
    the boundary's early landing costs nothing and the late trigger lost 0.2-0.8% held-out)"""
 nt = min(t for t in RQX_NTS if t >= x.shape[0])
 rc = _rqxext().rqx_run(r["lay"], x, y, r["cur"][G], r["tb"], r["cnt"], G, nt, 1 | (2 if zf else 0) | (8 if dr and nt == 16 else 0) | (64 if lt and dr and nt == 16 else 0), 0)
 assert rc == 0, rc

def _rqx_run_hyb(r, x, yp, yr, G, zf=False):
 nt = min(t for t in RQX_NTS if t >= x.shape[0])
 rc = _rqxext().rqx_run_hyb(r["lay"], x, yp, yr, r["cur"][G], r["tb"], r["cnt"], G, nt, 1 | (2 if zf else 0) | (32 if x.shape[0] >= RQX_WN_MIN else 0))
 assert rc == 0, rc

def _rqx_run_pool_re(re_st, x, y, rcnt, ppw2=False):
 # PPW (in the kernel, H3 rows = 1..8 tokens): 3 of the 5 ring stages before griddepcontrol.wait - the pooler lands during
 # the attention boundary (its entry trigger) and the rest of its fill would be in flight at that boundary's release
 # (measured 2..8 tok vs all 5: +0.2% / +0.24%; 1 token vs 2 / 4: +0.46 / +0.20%)
 nt = min(t for t in RQX_NTS if t >= x.shape[0])
 # PPWA (from 9 tokens): 2 stages before the wait. Issued all before it, the ring is landed long before the wait of an early
 # pooler (bnd1's entry trigger), so the post-wait stream restarts from an empty pipeline (one refill per hand-back: measured
 # 3.3-3.6 TB/s at 16 / 40 tokens), and beside an sk2 o its fill shares o's post-wait stream; 2 keep 4 copies issued at the
 # wait (measured 9..64 tok: 16 tok +0.2..0.3%, 32 tok +0.2..0.3%, held-out 10..64 tok -0.17..+0.67%)
 rc = _rqxext().rqx_run(re_st["lay"], x, y, re_st["cur"], re_st["tb"], rcnt, 128, nt, 1 | 2 | 4 | (128 if ppw2 else 0), 0)
 assert rc == 0, rc
# ---- LT: cuBLASLt's SM90 "nvjet" kernels (algo 66) with an explicitly configured tile, above 128 tokens ----
# (after eat_proj v27's "lt" engine; idea and the AlgoInit / AlgoConfigSetAttribute / AlgoCheck sequence from Nathen
# Fernandes's muse-bf16-proj, MIT; see CREDITS). Token tile 64, tm weight rows, no cluster / split-K. cuBLAS's default
# heuristic picks slower kernels at these shapes; here the tile height comes from the cost model cost_lt (v27's fit on
# this GPU), and lt runs only where it prices below cuBLAS (cost_cb). FP32 output for the pooler + router GEMM.
LT_CPP = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <tuple>
#define LTC(x) TORCH_CHECK((x) == CUBLAS_STATUS_SUCCESS, "cuBLASLt: ", #x)
static cublasLtHandle_t g_lt = nullptr;
struct LtDesc { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, d; };
static std::map<std::tuple<int, int, int, int>, LtDesc> g_desc;
static cublasLtHandle_t handle() { if (!g_lt) LTC(cublasLtCreate(&g_lt)); return g_lt; }
// layout: bit 0 = row-major view (x is cuBLAS's A, tokens its M); bit 1 = weights stored transposed ([K, N]);
// bit 2 = FP32 output
static LtDesc& desc(int m, int n, int k, int layout) {
 auto key = std::make_tuple(m, n, k, layout);
 auto it = g_desc.find(key);
 if (it != g_desc.end()) return it->second;
 LtDesc D;
 LTC(cublasLtMatmulDescCreate(&D.op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
 const bool row = layout & 1, packed = layout & 2;
 const cudaDataType_t od = (layout & 4) ? CUDA_R_32F : CUDA_R_16BF;
 cublasOperation_t ta = (!row && !packed) ? CUBLAS_OP_T : CUBLAS_OP_N;
 cublasOperation_t tb = (row && !packed) ? CUBLAS_OP_T : CUBLAS_OP_N;
 LTC(cublasLtMatmulDescSetAttribute(D.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)));
 LTC(cublasLtMatmulDescSetAttribute(D.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
 if (row) {
  LTC(cublasLtMatrixLayoutCreate(&D.a, CUDA_R_16BF, m, k, k));
  LTC(cublasLtMatrixLayoutCreate(&D.b, CUDA_R_16BF, packed ? k : n, packed ? n : k, packed ? n : k));
  LTC(cublasLtMatrixLayoutCreate(&D.d, od, m, n, n));
  cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
  for (auto l : {D.a, D.b, D.d}) LTC(cublasLtMatrixLayoutSetAttribute(l, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
 } else {
  LTC(cublasLtMatrixLayoutCreate(&D.a, CUDA_R_16BF, packed ? n : k, packed ? k : n, packed ? n : k));
  LTC(cublasLtMatrixLayoutCreate(&D.b, CUDA_R_16BF, k, m, k));
  LTC(cublasLtMatrixLayoutCreate(&D.d, od, n, m, n));
 }
 return g_desc.emplace(key, D).first->second;
}
static bool make_algo(const std::vector<int64_t>& c, bool f32, cublasLtMatmulAlgo_t& a) {
 if (c.size() != 9) return false;
 const cudaDataType_t od = f32 ? CUDA_R_32F : CUDA_R_16BF;
 if (cublasLtMatmulAlgoInit(handle(), CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, od, od, (int)c[0], &a)
   != CUBLAS_STATUS_SUCCESS) return false;
 for (int i = 1; i < 9; ++i) {
  cublasStatus_t s;
  if (i >= 7) { uint16_t v = (uint16_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v)); }
  else { uint32_t v = (uint32_t)c[i]; s = cublasLtMatmulAlgoConfigSetAttribute(&a, (cublasLtMatmulAlgoConfigAttributes_t)i, &v, sizeof(v)); }
  if (s != CUBLAS_STATUS_SUCCESS && c[i] != 0) return false;
 }
 return true;
}
// workspace bytes the configuration needs at this shape, or -1 if cuBLASLt rejects it
int64_t lt_check(int64_t m, int64_t n, int64_t k, int64_t layout, std::vector<int64_t> cfg) {
 cublasLtMatmulAlgo_t a;
 if (!make_algo(cfg, layout & 4, a)) return -1;
 auto& D = desc(m, n, k, layout);
 cublasLtMatmulHeuristicResult_t r{};
 if (cublasLtMatmulAlgoCheck(handle(), D.op, D.a, D.b, D.d, D.d, &a, &r) != CUBLAS_STATUS_SUCCESS) return -1;
 return r.state == CUBLAS_STATUS_SUCCESS ? (int64_t)r.workspaceSize : -1;
}
void lt_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, int64_t layout, std::vector<int64_t> cfg) {
 const int m = x.size(0), k = x.size(1), n = out.size(1);
 cublasLtMatmulAlgo_t a;
 TORCH_CHECK(make_algo(cfg, layout & 4, a), "lt: bad config");
 auto& D = desc(m, n, k, layout);
 const float alpha = 1.f, beta = 0.f;
 const void* A = (layout & 1) ? x.data_ptr() : w.data_ptr();
 const void* B = (layout & 1) ? w.data_ptr() : x.data_ptr();
 LTC(cublasLtMatmul(handle(), D.op, &alpha, A, D.a, B, D.b, &beta, out.data_ptr(), D.d, out.data_ptr(), D.d, &a,
          ws.data_ptr(), ws.numel(), at::cuda::getCurrentCUDAStream()));
}
"""
LT_TILE_IDS = {16: 47, 24: 59, 32: 12, 40: 80, 48: 92, 56: 104, 64: 15, 72: 124, 80: 134, 88: 143, 96: 27, 104: 157,
    112: 164, 120: 170, 128: 18, 136: 178, 144: 183, 152: 188, 160: 193, 168: 196, 176: 200, 184: 204,
    192: 208, 200: 211, 208: 214, 216: 217, 224: 220, 232: 223, 240: 226, 248: 229, 256: 21, 320: 247,
    384: 263, 448: 272, 512: 25}
_LT_EXT = None

def _ltext():
 global _LT_EXT
 if _LT_EXT is None:
  _LT_EXT = load_inline("okc_lt_b1_vd2_u14b_u168np", cpp_sources=LT_CPP, functions=["lt_check", "lt_run"], with_cuda=True,
        extra_ldflags=["-lcublasLt"], verbose=False)
 return _LT_EXT
LT_TOK = 64
LT_T0, LT_ING, LT_TC, LT_BW, LT_L3, LT_P, LT_P2, LT_KX = 3.9809, 19.428, 7.2105, 4.8365, 0.97342, 2.6869, 30, 1.2213
CB_T0, CB_TK, CB_BW, CB_TC = 3.319, 1.389, 4.8e6, 7.197e6
LT_WS_BYTES = 32 << 20

def _lt_layout(tm, f32):
 # tile heights that 64 divides run on the transposed weight copy ([K, N], row-major descriptors); bit 2: FP32 out
 return (3 if tm % 64 == 0 else 1) | (4 if f32 else 0)

def _lt_cfg(tm):
 # [ALGO_ID, TILE_ID, SPLITK_NUM, REDUCTION_SCHEME, CTA_SWIZZLING, CUSTOM_OPTION, STAGES_ID, INNER_SHAPE, CLUSTER_SHAPE]
 return [66, LT_TILE_IDS[tm], 1, 0, 0, 0, 35, 0, 2] # stages 64 x AUTO, cluster 1 x 1 x 1

def _lt_slots(sms):
 """Tiles nvjet runs in one wave: 128 on a 132-SM H200 (the SM count rounded down to the 16-SM GPC size)."""
 return max(16, sms // 16 * 16)

def _cost_lt(tm, N, K, m, sms):
 """One wave of 64-token x tm-row tiles: one SM's operand ingest vs tensor time, or the grid's weight stream."""
 # a padded last token tile costs a full tile: below half fill cuBLAS's narrower token tiles fit better (m 144-150: lt
 # -4..-6%, at half fill and above (160, 224, 248) lt +0.7..2%)
 if N % tm or (m % LT_TOK and 2 * (m % LT_TOK) < LT_TOK) or -(-N // tm) * -(-m // LT_TOK) > _lt_slots(sms):
  return None
 ingest = 2.0 * (tm + LT_KX * LT_TOK) * K / (LT_ING * 1e4)
 tensor = 2.0 * tm * LT_TOK * K / (LT_TC * 1e6)
 a = (ingest ** LT_P2 + tensor ** LT_P2) ** (1.0 / LT_P2)
 b = 2.0 * N * K / (LT_BW * 1e6)
 return LT_T0 + (a ** LT_P + b ** LT_P) ** (1.0 / LT_P) * (LT_L3 if tm % 64 == 0 else 1.0)

def _cost_cb(N, K, m, sms):
 """cuBLAS's default kernel (the baseline's GEMM)."""
 return CB_T0 + CB_TK * K / 1024 + max(N * K * 2.0 / CB_BW, 2.0 * m * N * K / (CB_TC * sms))

def _lt_big_ok(tm, N, m, f32):
 """the LT model above 256 tokens: an FP32-out plan's one wave holds 120 tiles, not 128 (with its FP32 epilogue tiles
 108 and 120 ran at the one-wave time, 126 at 1.3-1.5x); a BF16-out plan needs >= 4.75 token tiles of 64 (at 4.5-4.7 the
 default GEMM's narrower token tiles ran 1-8 us ahead)"""
 if f32:
  return -(-N // tm) * -(-m // LT_TOK) <= LT_SLOTS_F32
 return 4 * m >= 19 * LT_TOK

LT_SLOTS_F32 = 120

def _lt_plan(state, name, w, m, f32):
 """(tile height, workspace) of the cheapest lt tile for this GEMM if it prices below cuBLAS, else None (cached)."""
 key = (name, m)
 if key not in state["lt_plans"]:
  N, K = w.shape
  sms = state["num_sms"]
  best = None
  for tm in LT_TILE_IDS:
   t = _cost_lt(tm, N, K, m, sms)
   if t is not None and m > 256 and not _lt_big_ok(tm, N, m, f32):
    t = None
   if t is not None and t < _cost_cb(N, K, m, sms) and (best is None or t < best[0]):
    if 0 <= _ltext().lt_check(m, N, K, _lt_layout(tm, f32), _lt_cfg(tm)) <= LT_WS_BYTES:
     best = (t, tm)
  state["lt_plans"][key] = None if best is None else best[1]
 return state["lt_plans"][key]

def prepare(weights):
 # the expert extension builds in a second thread, beside the packing and the main build
 import threading
 pex = []
 def _pb():
  try:
   _pext()
   _dkext()
   _rqxext()
  except Exception as e: # re-raised below
   pex.append(e)
 pth = threading.Thread(target=_pb)
 pth.start()
 device = weights["qkv_gate"].device
 router = weights["router"]
 hi = router.to(torch.bfloat16)
 lo = (router - hi.float()).to(torch.bfloat16)
 # [2^21, 64] float32 cos | sin, as SGLang's RotaryEmbedding builds it.
 inv_freq = 1.0 / (ROPE_THETA ** (torch.arange(0, 64, 2, dtype=torch.float, device=device) / 64))
 freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
 pooler_router = torch.cat((weights["pooler"], hi, lo)).contiguous()
 # 12-bit forms of the bandwidth-bound weights (>= ZDENSE_MIN_BYTES; absent if a slab has too many escapes: raw then)
 zd = {name: (z, w.shape[1]) for name, w in (
   ("qkv", weights["qkv_gate"]), ("pooler_router", pooler_router), ("unpooler_slice", weights["unpooler"][:UNPOOL_SLICE]),
   ("unpooler", weights["unpooler"]), ("o", weights["o"]))
   if w.numel() * 2 >= ZDENSE_MIN_BYTES and (z := _compress_dense(_pack_dense(w), *w.shape)) is not None}
 state = {
  # cuBLAS paths (more tokens) use the original layouts, the stream-K GEMM the fragment-packed copies
   "dense": {name: weights[name].contiguous() for name in ("qkv_gate", "o", "unpooler")},
   "pooler_router": pooler_router,
  # + one last row: inv_freq | 0, for positions past the table (computed in-kernel)
   "cos_sin": torch.cat((torch.cat((freqs.cos(), freqs.sin()), dim=-1),
        torch.cat((inv_freq, torch.zeros_like(inv_freq)))[None])).contiguous(),
   "post_expert_w": (1.0 + weights["post_expert_norm"].float()).to(torch.bfloat16).contiguous(),
  # three lossless NVFP4 repacks (same E2M1 codes and E4M3 scales, only reordered), one per main-extension GEMM path:
  # moe2's 32-row units (1 token) and 128-row interleaved units (the fallback paths up to MOE3_MIN_TOKENS), moe3's
  # K-permuted units (moe3 / moe4 above MOE3_MIN_TOKENS); the 1..64-token peer engines read their own banks (state["pv"])
   "moe": {**_pack_experts(weights, 2), **_pack_experts(weights, 8), **_pack_moe3(weights)},
   "pre_expert_w1p": (1.0 + weights["pre_expert_norm"].float()).contiguous(),
   "pre_expert_wbf": weights["pre_expert_norm"].to(torch.bfloat16).contiguous(), # (the 1-token w13: w as BF16)
   "router_bias": weights["router_bias"].float().contiguous(),
   "zdense": {name: z for name, (z, _) in zd.items()},
  # per 12-bit weight: its units from this one on stream raw (_mixed_units)
   "zdense_nz": {name: _mixed_units(z, k) for name, (z, k) in zd.items()},
   "packed": {"qkv": _pack_dense(weights["qkv_gate"]),
     "pooler_router": _pack_dense(pooler_router),
     "unpooler_slice": _pack_dense(weights["unpooler"][:UNPOOL_SLICE]),
     "unpooler": _pack_dense(weights["unpooler"]),
     "o": _pack_dense(weights["o"])},
   "res_attn": _res_coeffs(weights["attn_residual_gate"]),
   "res_ffn": _res_coeffs(weights["ffn_residual_gate"]),
   "pre_ffn_w1p": (1.0 + weights["pre_ffn_norm"].float()).contiguous(),
   "post_ffn_w1p": (1.0 + weights["post_ffn_norm"].float()).contiguous(),
   "next_attn_w1p": (1.0 + weights["next_pre_attn_norm"].float()).contiguous(),
   "no_rope": torch.empty(0, dtype=torch.float32, device=device),
  # route_align's CTA counter: the last CTA builds the expert work list and resets it to 0.
   "route_counter": torch.zeros(2, dtype=torch.int32, device=device), # [1]: EL ready flag
  # router-early pooler: 32-row router slabs added so far (route_align waits on it and resets it to 0)
   "router_cnt": torch.zeros(1, dtype=torch.int32, device=device),
   "no_rope_i": torch.empty(0, dtype=torch.int32, device=device),
  # route_align's per-local-expert route counters (the last CTA resets them to 0)
   "expert_count": torch.zeros(LOCAL_EXPERTS, dtype=torch.int32, device=device),
  # FZ: the stream-K GEMMs' FP32 output buffer, all-zero between calls (each call restores it in its last kernel)
   "zbuf": torch.zeros(DENSE_MAX_TOKENS * (weights["qkv_gate"].shape[0] + D_EXPERT + 2 * N_EXPERTS + 2 * HIDDEN)
        + MOE_FIN_FOLD_MAX_TOKENS * TOP_K * (UNPOOL_SLICE + 1), dtype=torch.float32, device=device),
  # moe2's w13 tail split: per tail unit an FP32 workspace (128 rows x 8 tokens) and a part counter, both reset by
  # the unit's last part (tail units < CTA slots <= 8 per SM)
   "moe_ts_ws": torch.zeros(8 * torch.cuda.get_device_properties(device).multi_processor_count * 1024,
         dtype=torch.float32, device=device),
   "moe_ts_cnt": torch.zeros(8 * torch.cuda.get_device_properties(device).multi_processor_count, dtype=torch.int32,
         device=device),
   "num_sms": torch.cuda.get_device_properties(device).multi_processor_count,
   "attn_resident": dict(zip((1, 8), _ext().attn_fwd_occupancy())), # split-KV CTAs per SM (decode, verify)
   "swd_clusters": _swd_capacity(),
   "swa_clusters": _swa_capacity(), # co-resident swa clusters per (q_len, cluster size)
  }
 del freqs
 dev = weights["w13"].device
 # the one-launch path's E4M3 scale fast path: only if every scale is normal and non-negative
 state["pv_ok"] = all(bool(((b & 0x78) != 0).all()) and bool(((b & 0x80) == 0).all()) and bool((b != 0x7F).all())
       and bool(((b & 0xC0) == 0x40).all()) # SC6: the peer banks keep each scale's low 6 bits; a scale outside 64..127 -> pv_ok False -> every peer path (1..64 tok) takes the 8-bit fallback
       for b in (weights["w13_sf"].view(torch.uint8), weights["w2_sf"].view(torch.uint8)))
 state["pv"] = {**_ppack_bank2(weights), **(_ppack_bank8(weights) if P8_MAX > 8 else {}),
     "gcnt": torch.zeros((4,), dtype=torch.int32, device=dev),
     "done": torch.zeros((1024 + 256 + 1,), dtype=torch.int32, device=dev),
     "none": torch.zeros((0,), dtype=torch.int32, device=dev)}
 state["post_expert_wbf"] = weights["post_expert_norm"].to(torch.bfloat16).contiguous()
 state["dk"] = _dk_prepare(weights)
 # lt above 128 tokens: transposed weight copies (for tile heights that 64 divides), a workspace, plans per (GEMM, T)
 state["lt_w"] = {"qkv": state["dense"]["qkv_gate"], "pool": pooler_router, "unpool": state["dense"]["unpooler"]}
 _sw, _st = _sxq_pack(state["dense"]["qkv_gate"])
 state["sxq"] = {"w": _sw, "tiles": _st, "cnt": torch.zeros(2 * _st * SXQ_MAX_TILES, dtype=torch.int32, device=device),
      "occ": int(_sxqext().sxq_run(_sw, _sw, _sw, state["no_rope_i"], 1))}
 state["lt_wt"] = {n: w.t().contiguous() for n, w in state["lt_w"].items()}
 state["lt_ws"] = torch.empty(LT_WS_BYTES, dtype=torch.uint8, device=device)
 state["lt_plans"] = {}
 _ltext().lt_check(256, 2304, 8192, 3, _lt_cfg(256)) # creates the cuBLASLt handle outside any graph capture
 # rqx above the stream-K GEMM's token range (qkv, pooler + router with FP32 out, unpooler)
 state["rqx"] = {"qkv": _rqx_prepare(state["dense"]["qkv_gate"]), "pool": _rqx_prepare(pooler_router),
      "unpool": _rqx_prepare(state["dense"]["unpooler"]), "o": _rqx_prepare(state["dense"]["o"])}
 for r in state["rqx"].values(): # the grid and its escape cursors depend only on the weight and the SM count
  if r is not None:
   _rqx_grid(r, max(RQX_NTS), state["num_sms"])
 state["rqx"]["pool_re"] = _rqx_prepare_pool_re(state["rqx"]["pool"]) if state["num_sms"] >= 128 else None
 state["vja_ws"] = _vja_workspace(dev) # VJA accumulators / tickets (zero at rest, see _vja_workspace)
 _ext()
 pth.join()
 if pex:
  raise pex[0]
 _pext()
 _dkext()
 _rqxext()
 if RTN:
  state["rtn_cnt"] = torch.zeros((32,), dtype=torch.int32, device=dev)
 state["ids_rep"] = torch.zeros(16 * 80, dtype=torch.int32, device=weights["w13"].device)
 state["p1l_done"] = torch.zeros(2 * TOP_K + LOCAL_EXPERTS, dtype=torch.int32, device=weights["w13"].device) # (route_align zeroes T * 8 + 32)
 torch.cuda.synchronize()
 return state
# ---- routed experts at 2-8 tokens: one-launch moe_gemm (w13 + w2 units in one persistent launch, in-kernel routing
# from the local expert ids) + its finalize; adapted from okc_moe_w4a16 (peer v8b) ----
_PEER_CUDA_SRC = r"""// NVFP4 (W4A16) routed experts: in-kernel routing, two expert GEMMs (mma.sync, weights as the A operand dequantized
// in registers), post-expert norm + weighted sum.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>
namespace okc {
constexpr int KD = 4096; // hidden = expert width
constexpr int NKC = KD / 64; // k64 chunks
constexpr int KW = 4; // consumer warps = k64 chunks per stage
constexpr int NSLAB = NKC / KW; // stages per unit (full K)
constexpr int MAXLC = 256;
constexpr int EF_MAX_EXPERTS = 12;
#define W2KS 2
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ uint32_t rotr(uint32_t x, int s) {
 uint32_t r;
 asm("shf.r.wrap.b32 %0, %1, %1, %2;" : "=r"(r) : "r"(x), "r"(s));
 return r;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
 uint32_t r;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
 return r;
}
// a * (s.lo, s.lo) / a * (s.hi, s.hi): one scale register serves rows g and g + 8
__device__ __forceinline__ uint32_t hmul2_lo(uint32_t a, uint32_t s) {
 uint32_t r;
 asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {l, l};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
 return r;
}
__device__ __forceinline__ uint32_t hmul2_hi(uint32_t a, uint32_t s) {
 uint32_t r;
 asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {h, h};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
 return r;
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                    uint32_t b0, uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
   "{%0,%1,%2,%3};"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void mbar_init(uint64_t* bar, int count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_u32(bar)), "r"(count));
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar)) : "memory");
}
// arrive once `dep` (computed from every smem load of the stage) is available, i.e. the loads completed
__device__ __forceinline__ void mbar_arrive_after(uint64_t* bar, uint32_t dep) {
 asm volatile("{\n.reg .b32 d;\nmov.b32 d, %1;\nmbarrier.arrive.shared::cta.b64 _, [%0];\n}" ::"r"(smem_u32(bar)), "r"(dep)
       : "memory");
}
// PDA: arrive once `dep` (one register of every smem load of the stage) exists - the arrive's ADDRESS depends on dep masked by
// an opaque zero `z` (a kernel parameter >> 31), so ptxas cannot issue it before those loads return (WAR-safe hand-back)
__device__ __forceinline__ void mbar_arrive_dep(uint64_t* bar, uint32_t dep, uint32_t z) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_u32(bar) + (dep & z)) : "memory");
}
__device__ __forceinline__ bool mbar_test(uint64_t* bar, uint32_t parity) {
 uint32_t ok;
 asm volatile("{\n .reg .pred p;\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n }\n"
       : "=r"(ok) : "r"(smem_u32(bar)), "r"(parity) : "memory");
 return ok != 0;
}
__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
 asm volatile(
   "{\n .reg .pred p;\n WAIT%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra WAIT%=;\n }\n" ::"r"(
     smem_u32(bar)),
   "r"(parity)
   : "memory");
}
__device__ __forceinline__ void bulk_g2s(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(
         smem_u32(dst)),
       "l"(src), "r"(bytes), "r"(smem_u32(bar))
       : "memory");
}
__device__ __forceinline__ void bulk_g2s_pol(void* dst, const void* src, uint32_t bytes, uint64_t* bar, uint64_t pol) {
 asm volatile(
   "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(
     smem_u32(dst)),
   "l"(src), "r"(bytes), "r"(smem_u32(bar)), "l"(pol)
   : "memory");
}
__device__ __forceinline__ uint64_t policy_evict_first() {
 uint64_t p;
 asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
 return p;
}
__device__ __forceinline__ int ld_acquire(const int* p) {
 int v;
 asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
 return v;
}
__device__ __forceinline__ void red_release_add(int* p, int v) {
 asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void bar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void bar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
// Routing, computed by every CTA in shared memory from the step's topk ids (deterministic stable counting sort: every
// CTA and kernel derives the same positions). Local routes are grouped by expert; each expert's segment of positions
// starts at a multiple of 8. A work item is up to `chunk` consecutive positions of one expert.
struct RouteSmem {
 int* cnt; // [lc] routes per local expert
 int* seg; // [lc] first position of the expert's segment
 int* ioff; // [lc] first item of the expert
 int* ptok; // [P] token at each position (moe_gemm: route / topk), -1 for padding
 uint16_t* pt16; // moe_bws's table: [P] route index at each position, 0xFFFF for padding
 int4* items; // [maxitems] (local expert, first position, count, 0)
 int* misc; // [0] = number of items, [1] = positions used
};
__host__ __device__ inline int route_positions(int R, int lc) { return R + 7 * lc + 8; }
__host__ __device__ inline int route_maxitems(int R, int lc, int chunk) { return R / chunk + lc + 1; }
// persistent table bytes
__host__ __device__ inline int route_bytes(int R, int lc, int chunk) {
 return (3 * lc + 4 + route_positions(R, lc)) * 4 + route_maxitems(R, lc, chunk) * 16;
}
// temporary bytes (per-chunk counts + per-route info)
__host__ __device__ inline int route_tmp_bytes(int R, int lc) { return (((R + 31) / 32) * lc + R) * 4; }
__device__ __forceinline__ RouteSmem route_carve(uint8_t* p, int R, int lc, int chunk) {
 RouteSmem rs;
 rs.cnt = reinterpret_cast<int*>(p);
 rs.seg = rs.cnt + lc;
 rs.ioff = rs.seg + lc;
 rs.misc = rs.ioff + lc;
 rs.ptok = rs.misc + 4;
 const int P = route_positions(R, lc);
 uintptr_t ip = reinterpret_cast<uintptr_t>(rs.ptok + P);
 ip = (ip + 15) & ~uintptr_t(15);
 rs.items = reinterpret_cast<int4*>(ip);
 return rs;
}
// The step's routing into rs, by all threads of the CTA. ids: [R] expert ids (local expert id - ls in [0, lc)); tmp:
// route_tmp_bytes scratch. Out: rs (RouteSmem; ptok = route / tdiv), pos_out / rpos (optional): route -> position or
// -1. Positions: local experts ascending, segments starting at multiples of 8, route order inside a segment. One-warp
// fast paths when every expert fits one item (BALLOT: <= 64 routes; else <= 32), else a stable counting sort over
// 32-route chunks; all give the same positions.
template <bool BALLOT>
__device__ void route_build_rb(const int* __restrict__ ids, int R, int ls, int lc, int chunk, RouteSmem rs,
              int* __restrict__ tmp, int* __restrict__ pos_out, int* __restrict__ rpos = nullptr,
              int tdiv = 1) {
 const int tid = threadIdx.x, nth = blockDim.x, lane = tid & 31, warp = tid >> 5, nw = nth >> 5;
 if constexpr (BALLOT) {
 if (R <= 32 && lc <= 32) {
  __shared__ int s_fast;
  if (warp == 0) {
   int e = -1;
   if (lane < R) {
    const int d = __ldg(ids + lane) - ls;
    if (d >= 0 && d < lc) e = d;
   }
   // present experts in ascending order, one ballot each: count, stable rank, segment start, item index
   unsigned pres = __reduce_or_sync(0xffffffffu, e >= 0 ? 1u << e : 0u);
   const unsigned lt = (1u << lane) - 1u;
   int base = 0, ni = 0, maxc = 0, mybase = 0, idx = 0, rk = 0, c = 0;
   while (pres) {
    const int xe = __ffs(pres) - 1;
    pres &= pres - 1;
    const unsigned bl = __ballot_sync(0xffffffffu, e == xe);
    const int cx = __popc(bl);
    if (e == xe) {
     rk = __popc(bl & lt);
     c = cx;
     mybase = base;
     idx = ni;
    }
    maxc = max(maxc, cx);
    base += (cx + 7) & ~7;
    ++ni;
   }
   const bool lead = e >= 0 && rk == 0;
   const bool fast = maxc <= chunk;
   const int tot = base;
   base = mybase;
   if (lane == 0) s_fast = fast;
   if (fast) {
    for (int i = lane; i < tot; i += 32) rs.ptok[i] = -1; // positions past tot are never read
    __syncwarp();
    const int p = e >= 0 ? base + rk : -1;
    if (e >= 0) rs.ptok[p] = lane / tdiv;
    if (lane < R) {
     if (pos_out != nullptr) pos_out[lane] = p;
     if (rpos != nullptr) rpos[lane] = p;
    }
    if (lead) rs.items[idx] = make_int4(e, base, c, (idx << 8) | 1);
    if (lane == 0) {
     rs.misc[0] = ni;
     rs.misc[1] = tot;
    }
   }
  }
  __syncthreads();
  if (s_fast) return;
 }
 if (R > 32 && R <= 64 && lc <= 32) { // RB64: 33-64 routes, two ids per lane
  __shared__ int s_fast;
  if (warp == 0) {
   // routes lane and 32 + lane (stable: every first-half route precedes every second-half one)
   int e0 = -1, e1 = -1;
   if (lane < R) {
    const int d = __ldg(ids + lane) - ls;
    if (d >= 0 && d < lc) e0 = d;
   }
   if (lane + 32 < R) {
    const int d = __ldg(ids + lane + 32) - ls;
    if (d >= 0 && d < lc) e1 = d;
   }
   unsigned pres = __reduce_or_sync(0xffffffffu, (e0 >= 0 ? 1u << e0 : 0u) | (e1 >= 0 ? 1u << e1 : 0u));
   const unsigned lt = (1u << lane) - 1u;
   int base = 0, ni = 0, maxc = 0;
   int mb0 = 0, ix0 = 0, rk0 = 0, c0 = 0, mb1 = 0, ix1 = 0, rk1 = 0, c1 = 0;
   while (pres) {
    const int xe = __ffs(pres) - 1;
    pres &= pres - 1;
    const unsigned bl0 = __ballot_sync(0xffffffffu, e0 == xe), bl1 = __ballot_sync(0xffffffffu, e1 == xe);
    const int cx = __popc(bl0) + __popc(bl1);
    if (e0 == xe) {
     rk0 = __popc(bl0 & lt);
     c0 = cx;
     mb0 = base;
     ix0 = ni;
    }
    if (e1 == xe) {
     rk1 = __popc(bl0) + __popc(bl1 & lt);
     c1 = cx;
     mb1 = base;
     ix1 = ni;
    }
    maxc = max(maxc, cx);
    base += (cx + 7) & ~7;
    ++ni;
   }
   const bool fast = maxc <= chunk;
   const int tot = base;
   if (lane == 0) s_fast = fast;
   if (fast) {
    for (int i = lane; i < tot; i += 32) rs.ptok[i] = -1;
    __syncwarp();
    const int p0 = e0 >= 0 ? mb0 + rk0 : -1, p1 = e1 >= 0 ? mb1 + rk1 : -1;
    if (e0 >= 0) rs.ptok[p0] = lane / tdiv;
    if (e1 >= 0) rs.ptok[p1] = (lane + 32) / tdiv;
    if (lane < R) {
     if (pos_out != nullptr) pos_out[lane] = p0;
     if (rpos != nullptr) rpos[lane] = p0;
    }
    if (lane + 32 < R) {
     if (pos_out != nullptr) pos_out[lane + 32] = p1;
     if (rpos != nullptr) rpos[lane + 32] = p1;
    }
    if (e0 >= 0 && rk0 == 0) rs.items[ix0] = make_int4(e0, mb0, c0, (ix0 << 8) | 1);
    if (e1 >= 0 && rk1 == 0) rs.items[ix1] = make_int4(e1, mb1, c1, (ix1 << 8) | 1);
    if (lane == 0) {
     rs.misc[0] = ni;
     rs.misc[1] = tot;
    }
   }
  }
  __syncthreads();
  if (s_fast) return;
 }
 } else {
 if (R <= 32) {
  __shared__ int s_fast;
  if (warp == 0) {
   int e = -1;
   if (lane < R) {
    const int d = __ldg(ids + lane) - ls;
    if (d >= 0 && d < lc) e = d;
   }
   const unsigned peers = __match_any_sync(0xffffffffu, e);
   const int rk = __popc(peers & ((1u << lane) - 1u)), c = __popc(peers);
   const bool lead = e >= 0 && rk == 0;
   const bool fast = __reduce_max_sync(0xffffffffu, e >= 0 ? c : 0) <= chunk;
   if (lane == 0) s_fast = fast;
   int base = 0, idx = 0, tot = 0, ni = 0;
   for (int l = 0; l < R; ++l) {
    const int el = __shfl_sync(0xffffffffu, e, l), cl = __shfl_sync(0xffffffffu, c, l);
    const bool ll = __shfl_sync(0xffffffffu, lead ? 1 : 0, l) != 0;
    if (ll) {
     tot += (cl + 7) & ~7;
     ++ni;
     if (el < e) {
      base += (cl + 7) & ~7;
      ++idx;
     }
    }
   }
   if (fast) {
    for (int i = lane; i < tot; i += 32) rs.ptok[i] = -1;
    __syncwarp();
    const int p = e >= 0 ? base + rk : -1;
    if (e >= 0) rs.ptok[p] = lane / tdiv;
    if (lane < R) {
     if (pos_out != nullptr) pos_out[lane] = p;
     if (rpos != nullptr) rpos[lane] = p;
    }
    if (lead) rs.items[idx] = make_int4(e, base, c, (idx << 8) | 1);
    if (lane == 0) {
     rs.misc[0] = ni;
     rs.misc[1] = tot;
    }
   }
  }
  __syncthreads();
  if (s_fast) return;
 }
 }
 // general path: counting sort over 32-route chunks
 const int C = (R + 31) >> 5;
 int* ccount = tmp; // [C][lc]
 int* rinfo = tmp + C * lc; // [R] (local expert << 16) | rank in its chunk, or -1
 const int P = route_positions(R, lc);
 for (int i = tid; i < C * lc; i += nth) ccount[i] = 0;
 for (int i = tid; i < P; i += nth) rs.ptok[i] = -1;
 __syncthreads();
 for (int c = warp; c < C; c += nw) {
  const int r = c * 32 + lane;
  int e = -1;
  if (r < R) {
   const int d = __ldg(ids + r) - ls;
   if (d >= 0 && d < lc) e = d;
  }
  const unsigned peers = __match_any_sync(0xffffffffu, e);
  const int rk = __popc(peers & ((1u << lane) - 1u));
  if (e >= 0 && rk == 0) ccount[c * lc + e] = __popc(peers);
  if (r < R) rinfo[r] = e < 0 ? -1 : ((e << 16) | rk);
 }
 __syncthreads();
 for (int e = tid; e < lc; e += nth) {
  int s = 0;
  for (int c = 0; c < C; ++c) {
   const int v = ccount[c * lc + e];
   ccount[c * lc + e] = s;
   s += v;
  }
  rs.cnt[e] = s;
 }
 __syncthreads();
 if (warp == 0) {
  int base = 0, ibase = 0;
  for (int e0 = 0; e0 < lc; e0 += 32) {
   const int e = e0 + lane;
   const int c = e < lc ? rs.cnt[e] : 0;
   const int pad = (c + 7) & ~7, ni = (c + chunk - 1) / chunk;
   int ps = pad, is = ni;
#pragma unroll
   for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, ps, d), b = __shfl_up_sync(0xffffffffu, is, d);
    if (lane >= d) {
     ps += a;
     is += b;
    }
   }
   if (e < lc) {
    rs.seg[e] = base + ps - pad;
    rs.ioff[e] = ibase + is - ni;
   }
   base += __shfl_sync(0xffffffffu, ps, 31);
   ibase += __shfl_sync(0xffffffffu, is, 31);
  }
  if (lane == 0) {
   rs.misc[0] = ibase;
   rs.misc[1] = base;
  }
 }
 __syncthreads();
 for (int r = tid; r < R; r += nth) {
  const int v = rinfo[r];
  int p = -1;
  if (v >= 0) {
   const int e = v >> 16;
   p = rs.seg[e] + ccount[(r >> 5) * lc + e] + (v & 0xFFFF);
   rs.ptok[p] = r / tdiv;
  }
  if (pos_out != nullptr) pos_out[r] = p;
  if (rpos != nullptr) rpos[r] = p;
 }
 for (int e = tid; e < lc; e += nth) {
  const int c = rs.cnt[e];
  int i = rs.ioff[e];
  // .w: the expert's first item and item count
  const int nk = (c + chunk - 1) / chunk;
  for (int k = 0; k < nk; ++k, ++i)
   rs.items[i] = make_int4(e, rs.seg[e] + k * chunk, min(chunk, c - k * chunk), (rs.ioff[e] << 8) | nk);
 }
 __syncthreads();
}
// Packed weights (prepare): per expert, per unit of MT m16 row tiles, per k64 chunk: MT * 512 B of codes
// ([m][lane][16 B]) then MT * 64 B of block scales ([lane][m][row g, row g+8]). Lane (g, t) of tile m holds rows g and
// g + 8 for physical columns 16t .. 16t+15 of the chunk (one scale block each); its word j (k16 step j) carries the
// codes of columns 16t + 4j .. +3, which the mma treats as logical k 2t, 2t+1 (cols +0, +1) and 2t+8, 2t+9 (+2, +3).
// Activations stay in natural column order: lane (g, t) reads 32 contiguous bytes of token g at column 16t.
//
// inter layout (w13 output, w2 input): element (pos, f) at ((pos / 8) * 16 + f / 256) * 2048 + (pos % 8) * 256 +
// ((f % 256) ^ ((pos & 1) << 3)): a (8-position group, 256-column stage) block is 4 KB contiguous (one copy), and odd
// positions swap the 16 B halves of each 32 B lane piece (conflict-free shared loads).
__device__ __forceinline__ size_t inter_off(int pos, int f) {
 return ((size_t)((pos >> 3) * 16 + (f >> 8))) * 2048 + (pos & 7) * 256 + ((f & 255) ^ ((pos & 1) << 3));
}
constexpr int XROW = 528; // smem stride of a gathered token row (512 B + 16: conflict-free lane reads)
// KPS: k64 chunks per consumer warp per stage (2: half the bulk copies per byte, 32-row units)
template <int MT, int NT, int KPS = 1, int XROWS = 8>
struct GemmLay {
 static_assert(MT != 8 || KW * KPS == 4, "IL8: a 128-row stage is one 4-chunk block");
 static constexpr int CH = MT * 560; // one k64 chunk of a unit (SC6: a stage = its chunks' codes, then 6-bit scales)
 static constexpr int WB = KW * KPS * CH; // weights of a stage
 static constexpr int XR = KPS * 512 + 16; // smem stride of a gathered token row (+16: conflict-free)
 static constexpr int XB = XROWS * XR; // activations of one n8 tile per stage (P1F6: route row 0 only)
 static constexpr int STAGE = XROWS == 8 ? WB + NT * XB : (WB + NT * XB + 127) & ~127; // (128-B aligned stages)
 static constexpr int NACC = MT * NT * 4;
 static constexpr int NSL = NKC / (KW * KPS); // stages per unit (full K)
};
// IL2b: MT-2 banks are stage-interleaved: offset of (expert e of u units, unit t) and the stride between its stages
template <int MT> __device__ __forceinline__ size_t il_off(size_t e, int u, int t, int unit_bytes, int wb) {
 return MT == 2 || MT == 8 ? e * u * (size_t)unit_bytes + (size_t)t * wb : (e * u + t) * (size_t)unit_bytes;
}
template <int MT> __device__ __forceinline__ size_t il_str(int u, int wb) { return MT == 2 || MT == 8 ? (size_t)u * wb : (size_t)wb; }
struct GemmArgs {
 const uint8_t* w13; // packed weights [E][units][NKC][CH]
 const uint8_t* w2;
 const float* gs13; // [E] global scales
 const float* gs2;
 const int* ids; // [R] topk ids
 const __nv_bfloat16* xh; // hidden [T][KD]
 __nv_bfloat16* xg; // GATHER: the routed rows of x in the blocked layout (inter_off)
 __nv_bfloat16* inter; // silu(gate) * up, blocked layout (inter_off)
 float* y; // w2 output [P][KD] fp32
 int* pos_out; // route -> position (CTA 0 writes it)
 int* gcnt; // GATHER: CTAs done gathering; DY2: unit claims (zero between steps; moe_finalize re-zeroes it)
 int* done; // per-item finished w13 units (zero between steps; moe_finalize re-zeroes them)
 int R, topk, ls, lc, chunk;
 const int* lsp; // PX: the step's local_start (ids are route_align's global ids)
};
template <int MT, int NT, int S, int KPS>
__host__ __device__ inline int gemm_smem_bytes(int R, int lc, int chunk) {
 using L = GemmLay<MT, NT, KPS>;
 const int ring = S * L::STAGE + (S == 3 ? 8192 : 0); // XR1: the 1-token instance's resident x row
 const int tmp = route_tmp_bytes(R, lc);
 const int base = ((ring > tmp ? ring : tmp) + 15) & ~15;
 return base + 2 * S * 8 + KW * L::NACC * 32 * 4 + route_bytes(R, lc, chunk) + 32;
}
// P1F: three lane groups' rings / barriers / partial sums (128-B aligned blocks) and one routing
__host__ __device__ inline int p1f_smem_bytes(int R, int lc, int chunk) {
 using L = GemmLay<2, 1, 2, 8>;
 const int ring = 3 * L::STAGE + 8192, tmp = route_tmp_bytes(R, lc);
 const int gby = ((((ring > tmp ? ring : tmp) + 15) & ~15) + 2 * 3 * 8 + KW * L::NACC * 32 * 4 + 127) & ~127;
 return 3 * gby + route_bytes(R, lc, chunk) + 32;
}
template <int MT, int NT, int S, int KPS>
__host__ __device__ inline int gemm_smem_bytes_ep(int R, int lc, int chunk) {
 return gemm_smem_bytes<MT, NT, S, KPS>(R, lc, chunk);
}
// Both expert GEMMs of a step in one persistent launch (mma.sync, dequantized NVFP4 weights as A). Built only as
// !GATHER, S == 4 (GATHER / DX / S == 3 branches compile out). Units (item, MT m16 row tiles, full K): w13 units
// item-major, then w2 units; each CTA runs its units in increasing order (static stride G or DY2 claims), so its w13
// units precede its w2 units. A w2 unit's producer waits until A.done[item] == UPP1 (the item's w13 output complete);
// in the 1- / 2-token instances (PF1, SLD) only for the quarter of h its next stage reads (done counts per quarter in
// its bytes, re-acquired only when the last value read lacks that quarter). This resolves: all CTAs are co-resident
// and w13 units never wait. Warps: KW consumers (warp kq: chunks kq + KW j2
// of each stage, split K), producer KW (weights + scales, then x rows (w13) or inter blocks (w2) through an S-deep
// mbarrier ring), epilogue KW + 1 (sums the partials in red; w13: silu(gate) * up into inter, then releases
// A.done[item]; w2: FP32 y). MT 2: w2 units of items from isplit on run as KS K-pieces atomically added into y,
// zeroed by the item's w13 units (the items whose w13 units finish only in the last w13 round: their dependent w2
// work is cut finer for the tail; earlier items write y whole). DY2 (above 32 routes, > 4 items): the producer claims
// its next unit from A.gcnt two
// stages early and publishes it via s_uid / s_ubar; claims increase, so the order above holds. done / gcnt are zero
// at entry (moe_finalize re-zeroes them).
// P1L (one token, PF1): A.xh = the FP32 pooler row, A.xg = the pre-expert norm weight (BF16 [4096]; the 1-token
// instance gathers nothing)
__device__ __forceinline__ void red_add1(float* p, float a) { // RED1: a fire-and-forget reduce-add (no returned value)
 asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(a) : "memory");
}
template <bool GATHER, int MT, int NT, int S, int KPS, bool DY = false, bool PF1 = false, bool P2 = false>
__device__ __forceinline__ void moe_gemm_body_dy(GemmArgs A) {
 constexpr bool EPW = !GATHER; // epilogue warp
 constexpr bool DYN = !GATHER && (S == 4 || S == 3) && DY; // 1-token instance keeps static units
 __shared__ int s_uid[16]; // DY2: the CTA's unit ids by sequence number (producer -> consumers, epilogue)
 __shared__ uint64_t s_ubar; // DY2: one arrive per published id (unit 1, 2, ..., then -1)
 constexpr bool DX = GATHER && MT == 8 && S == 2 && NT == 1 && KPS == 1;
 using L = GemmLay<MT, NT, KPS, PF1 ? 8 : 8>;
 constexpr int CH = L::CH, WB = L::WB, XB = L::XB, STAGE = L::STAGE, NACC = L::NACC, NSLK = L::NSL, XR = L::XR;
 // activation bytes of a stage: cnt rows or the item's 8-row blocks
 auto xbytes = [&](bool rows, int cnt) { return rows ? cnt * 512 * KPS : KPS == 1 ? cnt * 512 : ((cnt + 7) >> 3) * 8192; };
 constexpr int UPP1 = 8192 / (16 * MT), UPP2 = 4096 / (16 * MT);
 extern __shared__ __align__(128) uint8_t smem_x[];
 constexpr bool XR1 = !GATHER && PF1 && !P2; // (P2F: two tokens, x rows from route_align's PRA rows)
 constexpr bool IRC = !GATHER && PF1;
 const int ring = S * STAGE + (XR1 ? 8192 : 0), tmpb = route_tmp_bytes(A.R, A.lc);
 // P1F (PF1): three lane groups of 192 threads per CTA, each with its own ring, barriers and partial sums (gby bytes,
 // p1f_smem_bytes), one routing after them
 // (the other instances read no special register here: an early read is CSE'd into later ones and moves their SASS)
 unsigned grp = 0u;
 if constexpr (PF1) grp = threadIdx.x / 192u;
 const int gby = PF1 ? ((((ring > tmpb ? ring : tmpb) + 15) & ~15) + 2 * S * 8 + KW * NACC * 32 * 4 + 127) & ~127 : 0;
 uint8_t* smem = smem_x + grp * gby;
 uint8_t* after = smem + (((ring > tmpb ? ring : tmpb) + 15) & ~15);
 uint64_t* full = reinterpret_cast<uint64_t*>(after);
 uint64_t* empty = full + S;
 float* red = reinterpret_cast<float*>(empty + S);
 RouteSmem rs = route_carve(PF1 ? smem_x + 3 * gby : reinterpret_cast<uint8_t*>(red + KW * NACC * 32), A.R, A.lc, A.chunk);
 const int warp = (PF1 ? threadIdx.x - 192u * grp : threadIdx.x) >> 5, lane = threadIdx.x & 31; // (warp in its lane group)
 // P1F: virtual grid 3 x CTAs - 1 (the unit schedule of the 3-CTA/SM grid), virtual block grp * CTAs + blockIdx
 int vgr = 0, vb0 = 0;
 if constexpr (PF1) {
  vgr = 3 * (int)gridDim.x - 1;
  const int vbk = (int)(grp * gridDim.x + blockIdx.x);
  vb0 = vbk >= vgr ? (1 << 30) : vbk; // (the idle virtual block: no units)
 }
 if constexpr (!PF1) if (blockIdx.x == 0 && threadIdx.x == 0) { // FCL: pos flag for the cluster finalize (set after the routing)
  A.gcnt[3] = 0;
  __threadfence();
 }
 if ((PF1 ? threadIdx.x - 192u * grp : threadIdx.x) == KW * 32) { // producer lane 0
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], KW);
  }
  if (DYN) mbar_init(&s_ubar, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 // PX (2-8 tokens): the ids are route_align's (two kernels back), so the routing and the first weight stages run before
 // the dependency wait; x (pre_expert_norm's output) only after it (ordering: see moe_bws's PX)
 constexpr bool PX = !GATHER && (S == 4 || S == 3 || PF1); // (PF1: route_align's global ids, the immediate predecessor's)
 const bool pxm = PX && A.lsp != nullptr;
 const int rof = pxm && A.lsp == A.ids + 64 ? (int)(blockIdx.x & 15) * 80 : 0; // REP: this CTA's replica
 const int lsv = pxm ? __ldcg(A.lsp + rof) : A.ls;
 // EH4: the first unit's stages from one ballot over the ids (producer warp), before the routing's barrier
 int eh4 = 0;
 // R3PW (not PF1): the pre-wait stages: 2 from 6 tokens (a lighter in-flight load across route_align's release), else S
#define R3PW_N (A.R >= 48 ? (2 < S ? 2 : S) : S)
 if (pxm && warp == KW && A.R <= 64 && A.lc <= 32) {
  int e0 = -1, e1 = -1;
  const int i0 = lane < A.R ? __ldg(A.ids + rof + lane) : 0, i1 = lane + 32 < A.R ? __ldg(A.ids + rof + lane + 32) : 0;
  if (lane < A.R && i0 - lsv >= 0 && i0 - lsv < A.lc) e0 = i0 - lsv;
  if (lane + 32 < A.R && i1 - lsv >= 0 && i1 - lsv < A.lc) e1 = i1 - lsv;
  const unsigned pres = __reduce_or_sync(0xffffffffu, (e0 >= 0 ? 1u << e0 : 0u) | (e1 >= 0 ? 1u << e1 : 0u));
  const int u0 = PF1 ? vb0 : (int)blockIdx.x, nie = __popc(pres);
  int maxc = 0, cnt = 0, xe = -1;
  {
   unsigned p = pres;
   for (int k = 0; p; ++k) {
    const int x = __ffs(p) - 1;
    p &= p - 1;
    const int c = __popc(__ballot_sync(0xffffffffu, e0 == x)) + __popc(__ballot_sync(0xffffffffu, e1 == x));
    maxc = max(maxc, c);
    if (k == u0 / UPP1) { xe = x; cnt = c; }
   }
  }
  if (maxc <= A.chunk && u0 < nie * UPP1 && xe >= 0) {
   if (lane == 0) {
    const int tile = u0 - (u0 / UPP1) * UPP1;
    const uint8_t* wsrc = A.w13 + il_off<MT>((size_t)(xe + A.ls), UPP1, tile, NKC * CH, WB);
    const uint64_t pol = policy_evict_first();
    for (int it = 0; it < S && it < NSLK; ++it) {
     if constexpr (PF1) if (it >= 1) break; // (PF1: one pre-wait stage)
     if constexpr (!PF1) if (it >= R3PW_N) break;
     if constexpr (PF1 && !P2) mbar_expect_tx(&full[it], WB); else // (PF1: x built by the consumers)
     mbar_expect_tx(&full[it], WB + xbytes(true, cnt));
     bulk_g2s_pol(smem + it * STAGE, wsrc + (size_t)it * il_str<MT>(UPP1, WB), WB, &full[it], pol);
    }
   }
   if constexpr (PF1) eh4 = S < NSLK ? S : NSLK; else eh4 = R3PW_N < NSLK ? R3PW_N : NSLK;
   if constexpr (PF1) eh4 = 1;
  }
 }
 if (!pxm) pdl_wait(); // the previous step is complete: the counters are shared
 int eh_pre = 0;
 if constexpr (false) { // (the v7u S == 3 pre-issue: no such instance)
  if (warp == KW && A.R <= A.topk && A.R <= 8 && A.lc <= 32) {
   int e = -1;
   if (lane < A.R) {
    const int d = __ldg(A.ids + lane) - A.ls;
    if (d >= 0 && d < A.lc) e = d;
   }
   const unsigned pres = __reduce_or_sync(0xffffffffu, e >= 0 ? 1u << e : 0u);
   const int u0 = blockIdx.x;
   if (u0 < __popc(pres) * UPP1) {
    const int ii = u0 / UPP1, tile = u0 - ii * UPP1;
    unsigned p = pres;
    for (int k = 0; k < ii; ++k) p &= p - 1;
    const int xe = __ffs(p) - 1;
    const int cnt = __popc(__ballot_sync(0xffffffffu, e == xe));
    if (lane == 0) {
     const uint64_t pol = policy_evict_first();
     const uint8_t* wsrc = A.w13 + il_off<MT>((size_t)(xe + A.ls), UPP1, tile, NKC * CH, WB);
     for (int it = 0; it < S; ++it) {
      uint8_t* st = smem + it * STAGE;
      mbar_expect_tx(&full[it], WB + (it == 0 ? 8192 : 0));
      bulk_g2s_pol(st, wsrc + (size_t)it * il_str<MT>(UPP1, WB), WB, &full[it], pol);
      if (it == 0) bulk_g2s(smem + S * STAGE, A.xh, 8192, &full[0]);
     }
    }
    eh_pre = S;
   }
  }
 }
 float4 pfv[PF1 ? 8 : 1]; // PFE: the FP32 pooler row's and the norm weight's loads in flight across the routing
 uint2 pfw[PF1 ? 8 : 1];
 if constexpr (PF1 && !P2) if (warp < KW) {
  pdl_wait();
#pragma unroll
  for (int q = 0; q < 8; ++q) pfw[q] = __ldg(reinterpret_cast<const uint2*>(A.xg + (q * KW * 32 + (int)(threadIdx.x - 192u * grp)) * 4));
#pragma unroll
  for (int q = 0; q < 8; ++q) pfv[q] = __ldcg(reinterpret_cast<const float4*>(reinterpret_cast<const float*>(A.xh) + (q * KW * 32 + (int)(threadIdx.x - 192u * grp)) * 4));
 }
 route_build_rb<!GATHER>(A.ids + rof, A.R, lsv, A.lc, A.chunk, rs, reinterpret_cast<int*>(PF1 ? smem_x : smem), blockIdx.x == 0 ? A.pos_out : nullptr,
            nullptr, A.topk);
 if constexpr (P2) if (blockIdx.x == 0) { __threadfence(); __syncthreads(); } // P2F: CTA 0's pos stores visible before the trigger (FX reads pos pre-wait)
 if constexpr (!PF1) if (blockIdx.x == 0 && threadIdx.x == 0) red_release_add(A.gcnt + 3, 1); // FCL: pos written (barrier above)
 const int ni = rs.misc[0];
 const int G = PF1 ? vgr : (int)gridDim.x, total1 = ni * UPP1;
 const int isplit = MT != 2 ? ni : max(0, min(ni, (((total1 + G - 1) / G - 1) * G) / UPP1));
 constexpr int KS = GATHER ? W2KS : 2; // direct-row path: w2 tail K-halves
 // SLD: PF1 w2 producers wait at a unit's first stage or at a quarter boundary (every NSLK / 4 stages); the wait-ahead
 // (up to S - 1 stages) must stay inside the unit / K piece
 static_assert(!PF1 || (S <= NSLK / KS && KS <= 4), "SLD: the wait-ahead must stay inside a unit");
 const int total2a = isplit * UPP2, total = total1 + total2a + (ni - isplit) * UPP2 * KS;
 auto decode = [&](int u, bool& m1, int& tile, int& ii, int& sl0, int& nsl, bool& split) {
  m1 = u < total1;
  split = false;
  sl0 = 0;
  nsl = NSLK;
  if (m1) {
   ii = u / UPP1;
   tile = u - ii * UPP1;
  } else if (MT != 2 || u - total1 < total2a) {
   const int v = u - total1;
   ii = v / UPP2;
   tile = v - ii * UPP2;
  } else {
   const int v = u - total1 - total2a, per = UPP2 * KS;
   ii = isplit + v / per;
   const int r = v - (ii - isplit) * per;
   tile = r / KS;
   nsl = NSLK / KS;
   sl0 = (r - tile * KS) * nsl;
   split = true;
  }
 };
 int px_pre = 0;
 if (pxm) {
  if (eh4) px_pre = eh4;
  if constexpr (!PF1) if (warp == KW && lane == 0 && (int)blockIdx.x < total && eh4 == 0) {
   bool m1, split;
   int tile, ii, sl0, nsl;
   decode(blockIdx.x, m1, tile, ii, sl0, nsl, split);
   const int4 item = rs.items[ii];
   const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + il_off<MT>((size_t)(item.x + A.ls), (m1 ? UPP1 : UPP2), tile, NKC * CH, WB);
   const uint64_t pol = policy_evict_first();
   for (int sl = sl0; sl < sl0 + nsl && px_pre < R3PW_N; ++sl, ++px_pre) {
    mbar_expect_tx(&full[px_pre], WB + xbytes(m1, item.z));
    bulk_g2s_pol(smem + px_pre * STAGE, wsrc + (size_t)sl * il_str<MT>(m1 ? UPP1 : UPP2, WB), WB, &full[px_pre], pol);
   }
  }
  pdl_wait();
 }
 if constexpr (GATHER && !DX) {
  const int pend = rs.misc[1];
  for (int p = blockIdx.x; p < pend; p += gridDim.x) {
   const int r = rs.ptok[p];
   if (r < 0) continue;
   const __nv_bfloat16* xr = A.xh + (size_t)r * KD;
   for (int f = threadIdx.x * 8; f < KD; f += blockDim.x * 8)
    *reinterpret_cast<uint4*>(A.xg + inter_off(p, f)) = *reinterpret_cast<const uint4*>(xr + f);
  }
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) atomicAdd(A.gcnt, 1);
 }
 if constexpr (EPW) {
 if (__any_sync(0xffffffffu, warp == KW + 1)) { // epilogue warp (warp-uniform branch for ptxas)
  constexpr int NB = (KW + 1) * 32;
  const int g = lane >> 2, t = lane & 3;
  const int nun = (PF1 ? vb0 : (int)blockIdx.x) < total ? (total - 1 - (PF1 ? vb0 : (int)blockIdx.x)) / G + 1 : 0;
  int j = 0;
  for (int u = PF1 ? vb0 : (int)blockIdx.x; u >= 0 && u < total; ++j) {
   bool m1, split;
   int tile, ii, sl0, nsl;
   decode(u, m1, tile, ii, sl0, nsl, split);
   const int4 item = rs.items[ii];
   const int e = item.x + A.ls, start = item.y, cnt = item.z;
   const int nt = (cnt + 7) >> 3;
   const float sc = __ldg((m1 ? A.gs13 : A.gs2) + e) * 16384.f; // 2^14 (the dequant's 2^-126 * 2^112)
   bar_sync(2 + 3 * (int)grp, NB);
   // the next unit: DY2 from the ring (the consumers read it from the producer before this barrier)
   const int un = DYN ? s_uid[(j + 1) & 15] : u + G;
   const float* rb = red;
   float v[MT][NT][4];
#pragma unroll
   for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < NT; ++n)
    {
      float4 a = reinterpret_cast<const float4*>(rb)[(m * NT + n) * 32 + lane];
#pragma unroll
      for (int r = 1; r < KW; ++r) {
       const float4 b = reinterpret_cast<const float4*>(rb)[(r * (NACC / 4) + (m * NT + n)) * 32 + lane];
       a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
      }
      v[m][n][0] = a.x * sc; v[m][n][1] = a.y * sc; v[m][n][2] = a.z * sc; v[m][n][3] = a.w * sc;
     }
   if (DYN ? un >= 0 : j + 1 < nun) bar_arrive(3 + 3 * (int)grp, NB);
#pragma unroll
   for (int m = 0; m < MT; ++m) {
#pragma unroll
    for (int n = 0; n < NT; ++n) {
     if (n >= nt) continue;
#pragma unroll
     for (int h = 0; h < 2; ++h) {
      const int i = n * 8 + 2 * t + h;
      if (i < cnt) {
       const int p = start + i;
       if (m1) {
        // rows g / g + 8 are gate / up of feature f
        const int f = tile * (8 * MT) + m * 8 + g;
        const float gt = v[m][n][h], up = v[m][n][2 + h];
        A.inter[IRC ? (size_t)p * KD + f : inter_off(p, f)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
       } else {
        const int f = tile * (16 * MT) + m * 16 + g;
        if (MT == 2 && split) {
         red_add1(A.y + (size_t)p * KD + f, v[m][n][h]);
         red_add1(A.y + (size_t)p * KD + f + 8, v[m][n][2 + h]);
        } else {
         A.y[(size_t)p * KD + f] = v[m][n][h];
         A.y[(size_t)p * KD + f + 8] = v[m][n][2 + h];
        }
       }
      }
     }
    }
   }
   if (m1) {
    if constexpr (PF1) { // SLD: quarter counts in done's bytes; split items' y rows zeroed by the quarter-0 units
     constexpr int QU = UPP1 / 4, FS = KD / QU;
     static_assert(UPP1 % 4 == 0 && QU <= 255 && NSLK % 4 == 0, "SLD: four quarters of <= 255 w13 units");
     if (MT == 2 && ii >= isplit && tile < QU)
      for (int q = lane; q < cnt * FS; q += 32) A.y[(size_t)(start + q / FS) * KD + tile * FS + q % FS] = 0.f;
     __syncwarp();
     if (lane == 0) red_release_add(A.done + ii, 1 << (8 * (tile / QU))); // after the __syncwarp: every lane's stores
    } else {
    if (MT == 2 && ii >= isplit) { // this unit's slice of the item's y rows, zeroed for the split w2 pieces
     constexpr int FS = KD / UPP1;
     for (int q = lane; q < cnt * FS; q += 32) A.y[(size_t)(start + q / FS) * KD + tile * FS + q % FS] = 0.f;
    }
    __syncwarp();
    if (lane == 0) red_release_add(A.done + ii, 1); // after the __syncwarp: every lane's stores
    }
   }
   u = un;
  }
  return;
 }
 }
 if constexpr (!GATHER && !PF1 && (S == 4 || S == 3)) {
 if (__any_sync(0xffffffffu, warp == KW + 2)) { // XW: the w13 units' activation rows, one lane per row
  int it = 0;
  int unc = -1;
  for (int u = blockIdx.x, jc = 0; u >= 0 && u < total; u = DYN ? unc : u + (int)gridDim.x, ++jc) {
   bool m1, split;
   int tile, ii, sl0, nsl;
   decode(u, m1, tile, ii, sl0, nsl, split);
   if (!m1) break; // (w2 units: the producer's inter blocks)
   const int4 item = rs.items[ii];
   const int cnt = item.z;
   const int tok = lane < cnt ? rs.ptok[item.y + lane] : 0;
   const uint8_t* xrow = reinterpret_cast<const uint8_t*>(A.xh) + (size_t)tok * KD * 2;
   for (int sl = sl0; sl < sl0 + nsl; ++sl, ++it) {
    const int s = it % S;
    if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
    if (lane < cnt)
     bulk_g2s(smem + s * STAGE + WB + (lane >> 3) * XB + (lane & 7) * XR, xrow + (size_t)sl * 256 * KPS * 2, 512 * KPS,
          &full[s]);
    if (DYN && sl == sl0 + nsl - 1) { // the next unit's id (published by the producer, as the consumers read it)
     mbar_wait(&s_ubar, jc & 1);
     unc = s_uid[(jc + 1) & 15];
    }
   }
  }
  return;
 }
 }
 if (__any_sync(0xffffffffu, warp == KW)) { // producer (warp-uniform branch)
  pdl_trigger();
  if (lane == 0) {
   int nexp = 0;
   if (MT == 8)
    for (int i = 0; i < ni; ++i) nexp += (rs.items[i].w >> 8) == i;
   const bool ef = MT != 8 || nexp <= EF_MAX_EXPERTS;
   const uint64_t pol = policy_evict_first();
   int it = 0;
   if (GATHER && !DX) {
    for (int u = blockIdx.x; u < total && it < S; u += gridDim.x) {
     bool m1, split;
     int tile, ii, sl0, nsl;
     decode(u, m1, tile, ii, sl0, nsl, split);
     const int4 item = rs.items[ii];
     const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + il_off<MT>((size_t)(item.x + A.ls), (m1 ? UPP1 : UPP2), tile, NKC * CH, WB);
     for (int sl = sl0; sl < sl0 + nsl && it < S; ++sl, ++it) {
      mbar_expect_tx(&full[it], WB + xbytes(false, item.z));
      if (ef) bulk_g2s_pol(smem + it * STAGE, wsrc + (size_t)sl * il_str<MT>(m1 ? UPP1 : UPP2, WB), WB, &full[it], pol); else bulk_g2s(smem + it * STAGE, wsrc + (size_t)sl * il_str<MT>(m1 ? UPP1 : UPP2, WB), WB, &full[it]);
     }
    }
    while (ld_acquire(A.gcnt) < (int)gridDim.x) __nanosleep(32);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    it = 0;
   }
   if constexpr (GATHER && MT == 8 && S == 2 && NT == 1 && KPS == 1) {
    uint32_t ph = 0;
    bool first = !DX;
    for (int u = blockIdx.x; u < total; u += gridDim.x) {
     const bool m1 = u < total1;
     const int v = m1 ? u : u - total1;
     const int ii = m1 ? v / UPP1 : v / UPP2;
     const int tile = m1 ? v - ii * UPP1 : v - ii * UPP2;
     const int4 item = rs.items[ii];
     const uint32_t xb = item.z * 512;
     const uint8_t* wp = (m1 ? A.w13 : A.w2) + il_off<MT>((size_t)(item.x + A.ls), (m1 ? UPP1 : UPP2), tile, NKC * CH, WB);
     const uint8_t* xp = reinterpret_cast<const uint8_t*>(m1 ? A.xg : A.inter) + (size_t)(item.y >> 3) * 16 * 4096;
     const uint8_t* xr[8];
     if (DX && m1) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
       xr[i] = reinterpret_cast<const uint8_t*>(A.xh) + (size_t)rs.ptok[item.y + (i < item.z ? i : 0)] * KD * 2;
     }
     bool ready = m1;
#pragma unroll 1
     for (int r = 0; r < NSLK / S; ++r, ph ^= 1u) {
#pragma unroll
      for (int s = 0; s < S; ++s) {
       uint8_t* st = smem + s * STAGE;
       if (!first) {
        mbar_wait(&empty[s], ph ^ 1u);
        mbar_expect_tx(&full[s], WB + xb);
        if (ef) bulk_g2s_pol(st, wp, WB, &full[s], pol); else bulk_g2s(st, wp, WB, &full[s]);
       }
       if (!ready) {
        while (ld_acquire(A.done + ii) < UPP1) __nanosleep(32);
        asm volatile("fence.proxy.async.global;" ::: "memory");
        ready = true;
       }
       if (DX && m1) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
         if (i < item.z) bulk_g2s(st + WB + i * XR, xr[i] + (size_t)(r * S + s) * 512, 512, &full[s]);
       } else {
        bulk_g2s(st + WB, xp, xb, &full[s]);
       }
       wp += il_str<MT>(m1 ? UPP1 : UPP2, WB);
       xp += 4096;
      }
      first = false;
     }
    }
   } else {
   int wa = 0;
   bool xr1 = eh_pre > 0;
   if constexpr (PF1) xr1 = true; // (no x copy)
   int cu = 0, csl = 0, c0 = 0, cn = 0;
   int jn = 0, unext = total; // DY2: units of this CTA so far, the claimed next unit
   for (int u = PF1 ? vb0 : (int)blockIdx.x; u < total; u = DYN ? unext : u + (PF1 ? G : (int)gridDim.x), ++jn) {
    bool m1, split;
    int tile, ii, sl0, nsl;
    decode(u, m1, tile, ii, sl0, nsl, split);
    if (DYN && jn > 0) { // publish (consumers wait for it at their previous unit's last stage)
     s_uid[jn & 15] = u;
     mbar_arrive(&s_ubar);
    }
    const int4 item = rs.items[ii];
    const int cnt = item.z, nt = (cnt + 7) >> 3;
    const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + il_off<MT>((size_t)(item.x + A.ls), (m1 ? UPP1 : UPP2), tile, NKC * CH, WB);
    const uint8_t* bsrc = reinterpret_cast<const uint8_t*>(m1 ? A.xg : A.inter);
    bool ready = m1;
    int known = 0; // SLD: the item's counter as last acquired (quarter counts in its bytes)
    for (int sl = sl0; sl < sl0 + nsl; ++sl, ++it) {
     if (DYN && sl == sl0 + max(0, nsl - 2)) unext = ni > 4 ? (int)gridDim.x + atomicAdd(A.gcnt, 1) : u + (int)gridDim.x; // DY2 claim (static with <= 4 items)
     if (it < eh_pre) continue;
     const int s = it % S;
     uint8_t* st = smem + s * STAGE;
     if (it < px_pre) {
     } else if (!GATHER && wa > 0) {
      --wa;
     } else if (!GATHER || it >= S) {
      if constexpr (PF1) { // ELS3: 2 stages in flight when issuing normally (stage it - 2 released), 3 only via the wait-ahead
       if (it >= 2) mbar_wait(&empty[(it - 2) % S], ((it - 2) / S) & 1);
      } else if (it >= S) mbar_wait(&empty[s], ((it / S) & 1) ^ 1);
      mbar_expect_tx(&full[s], WB + ((XR1 && m1) ? (xr1 ? 0 : 8192) : xbytes(!GATHER && (m1 || IRC), cnt)));
      if (ef) bulk_g2s_pol(st, wsrc + (size_t)sl * il_str<MT>(m1 ? UPP1 : UPP2, WB), WB, &full[s], pol); else bulk_g2s(st, wsrc + (size_t)sl * il_str<MT>(m1 ? UPP1 : UPP2, WB), WB, &full[s]);
     }
     if (XR1 && m1) {
      if (!xr1) bulk_g2s(smem + S * STAGE, A.xh, 8192, &full[s]);
      xr1 = true;
     } else if (!GATHER && m1) { // w13: the item's x rows (512 * KPS B each); S == 4: the x warp's
      if (PF1 || (S != 4 && S != 3))
      for (int i = 0; i < cnt; ++i) {
       const int tok = S == 3 && !PF1 ? 0 : rs.ptok[item.y + i];
       bulk_g2s(st + WB + (i >> 3) * XB + (i & 7) * XR,
           reinterpret_cast<const uint8_t*>(A.xh) + ((size_t)tok * KD + sl * 256 * KPS) * 2, 512 * KPS,
           &full[s]);
      }
     } else {
      if constexpr (PF1) { // SLD: the quarter this stage reads (+ quarter 0 for split pieces: their y zeros)
       constexpr int QU = UPP1 / 4;
       const int qs = 8 * (sl * 4 / NSLK);
       auto lacks = [&](int v) { return ((v >> qs) & 255) < QU || (split && (v & 255) < QU); };
       ready = !lacks(known);
      }
      if (!ready) { // w2 unit: its activations are this item's w13 output
       if (!GATHER && PF1) {
        constexpr int QU = UPP1 / 4;
        const int qs = 8 * (sl * 4 / NSLK);
        auto lacks = [&](int v) { return ((v >> qs) & 255) < QU || (split && (v & 255) < QU); };
        if (wa == 0) { cu = u; csl = sl; c0 = sl0; cn = nsl; }
        while (lacks(known = ld_acquire(A.done + ii))) {
         bool issued = false;
         if (wa < S - 1) {
          int nu = cu, nslc = csl + 1, n0 = c0, nn = cn;
          bool nm1 = false, nsp;
          int ntile, nii;
          if (nslc >= c0 + cn) { // (PF1: the wait-ahead stays inside the unit / K piece)
           nu = DYN || PF1 ? total : cu + (int)gridDim.x;
           if (nu < total) decode(nu, nm1, ntile, nii, n0, nn, nsp);
           nslc = n0;
          }
          const int j = it + wa + 1, sj = j % S;
          if (nu < total && (PF1 ? (j < 2 || mbar_test(&empty[(j - 2) % S], ((j - 2) / S) & 1)) // (ELS3S: stage j-2 released)
                             : (j < S || mbar_test(&empty[sj], ((j / S) & 1) ^ 1)))) {
           decode(nu, nm1, ntile, nii, n0, nn, nsp);
           const int4 nitem = rs.items[nii];
           const uint8_t* nw = (nm1 ? A.w13 : A.w2) + il_off<MT>((size_t)(nitem.x + A.ls), (nm1 ? UPP1 : UPP2), ntile, NKC * CH, WB);
           mbar_expect_tx(&full[sj], WB + ((XR1 && nm1) ? 0 : xbytes(nm1 || IRC, nitem.z)));
           if (ef) bulk_g2s_pol(smem + sj * STAGE, nw + (size_t)nslc * il_str<MT>(nm1 ? UPP1 : UPP2, WB), WB, &full[sj], pol);
           else bulk_g2s(smem + sj * STAGE, nw + (size_t)nslc * il_str<MT>(nm1 ? UPP1 : UPP2, WB), WB, &full[sj]);
           ++wa;
           cu = nu; csl = nslc; c0 = n0; cn = nn;
           issued = true;
          }
         }
         if (!issued) __nanosleep(32);
        }
       } else
       while (ld_acquire(A.done + ii) < UPP1) __nanosleep(32);
       asm volatile("fence.proxy.async.global;" ::: "memory");
       ready = true;
      }
      if (IRC) {
       for (int i = 0; i < cnt; ++i)
        bulk_g2s(st + WB + (i >> 3) * XB + (i & 7) * XR,
            reinterpret_cast<const uint8_t*>(A.inter) + ((size_t)(item.y + i) * KD + sl * 256 * KPS) * 2,
            512 * KPS, &full[s]);
      } else
      for (int n = 0; n < nt; ++n)
       bulk_g2s(st + WB + n * XB, bsrc + ((size_t)((item.y >> 3) + n) * 16 + sl * KPS) * 4096,
           KPS == 1 ? min(8, cnt - n * 8) * 512 : 8192, &full[s]);
     }
    }
   }
   if (DYN && jn > 0) { // DY2: no further unit
    s_uid[jn & 15] = -1;
    mbar_arrive(&s_ubar);
   }
   }
  }
  return;
 }
 if constexpr (PF1 && !P2) { // the pre-expert norm of the FP32 pooler row p into the XR1 row (natural order), with
  // pre_expert_norm's arithmetic: x = bf16(bf16(p) r (1 + w)), r = rsqrt(mean(bf16(p)^2) + eps)
  __nv_bfloat16* xs = reinterpret_cast<__nv_bfloat16*>(smem + S * STAGE);
  const float* xf = reinterpret_cast<const float*>(A.xh);
  float f[32], ss = 0.f;
  uint2 wr8[8]; // (the weight's loads in flight with the row's: one L2 round trip)
#pragma unroll
  for (int q = 0; q < 8; ++q) wr8[q] = pfw[q]; // (PFE: loaded before the routing)
#pragma unroll
  for (int q = 0; q < 8; ++q) {
   const float4 v = pfv[q];
   f[4 * q] = __bfloat162float(__float2bfloat16(v.x));
   f[4 * q + 1] = __bfloat162float(__float2bfloat16(v.y));
   f[4 * q + 2] = __bfloat162float(__float2bfloat16(v.z));
   f[4 * q + 3] = __bfloat162float(__float2bfloat16(v.w));
  }
#pragma unroll
  for (int i = 0; i < 32; ++i) ss += f[i] * f[i];
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  float* pss = red; // (free until the consumers' first partial sums)
  if (lane == 0) pss[warp] = ss;
  bar_sync(4 + 3 * (int)grp, KW * 32);
  float tot = 0.f;
#pragma unroll
  for (int i = 0; i < KW; ++i) tot += pss[i];
  const float r = rsqrtf(tot / KD + 1e-5f); // (RMS_EPS)
#pragma unroll
  for (int q = 0; q < 8; ++q) {
   const int k = (q * KW * 32 + (int)(threadIdx.x - 192u * grp)) * 4;
   const uint2 wr = wr8[q];
   const float wf[4] = {1.f + __uint_as_float(wr.x << 16), 1.f + __uint_as_float(wr.x & 0xFFFF0000u),
              1.f + __uint_as_float(wr.y << 16), 1.f + __uint_as_float(wr.y & 0xFFFF0000u)};
   __nv_bfloat162 h0 = __halves2bfloat162(__float2bfloat16(f[4 * q] * r * wf[0]), __float2bfloat16(f[4 * q + 1] * r * wf[1]));
   __nv_bfloat162 h1 = __halves2bfloat162(__float2bfloat16(f[4 * q + 2] * r * wf[2]), __float2bfloat16(f[4 * q + 3] * r * wf[3]));
   *reinterpret_cast<uint2*>(xs + k) = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
  }
  bar_sync(4 + 3 * (int)grp, KW * 32); // (x complete; pss read before any partial sums overwrite red)
 }
 const int kq = warp;
 const int g = lane >> 2, t = lane & 3;
 const uint32_t kz = threadIdx.x >> 10, k16 = 16u + kz, k30 = (1u << 30) + kz, k26 = (1u << 26) + kz, sbias = 0x78007800u + kz; // (opaque)
 int it = 0, jl = 0;
 int unc = -1; // DY2: the next unit (read at the current unit's last stage)
 for (int u = PF1 ? vb0 : (int)blockIdx.x, jc = 0; u >= 0 && u < total; u = DYN ? unc : u + (PF1 ? G : (int)gridDim.x), ++jc) {
  bool m1, split;
  int tile, ii, sl0, nsl;
  decode(u, m1, tile, ii, sl0, nsl, split);
  const int4 item = rs.items[ii];
  const int e = item.x + A.ls, start = item.y, cnt = item.z;
  const int nt = (cnt + 7) >> 3;
  float acc[MT][NT][4];
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
   for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int q = 0; q < 4; ++q) acc[m][n][q] = 0.f;
  const uint32_t o_w = kq * MT * 512 + lane * 16, o_s = KW * KPS * MT * 512 + kq * 192 + lane * 4, o_h = o_s + 128 - 2 * lane;
  const uint32_t o_xr = WB + g * XR + kq * 128 + t * 32, o_xb = WB + g * 512 + kq * 128 + t * 32 + ((g & 1) << 4);
  const uint32_t ox0 = m1 ? WB + g * XR + kq * 128 + t * 32 : WB + g * 512 + kq * 128 + t * 32 + ((g & 1) << 4);
  const uint32_t ox1 = m1 ? ox0 + 16 : (WB + g * 512 + kq * 128 + t * 32) + (((g & 1) << 4) ^ 16);
  auto stage_loop = [&](auto rows_c) {
   constexpr bool rows = decltype(rows_c)::value;
#pragma unroll 1
  for (int sl = 0; sl < nsl; ++sl, ++it) {
   const int s = GATHER ? it % S : (int)((unsigned)it % S);
   mbar_wait(&full[s], GATHER ? (it / S) & 1 : ((unsigned)it / S) & 1);
   const uint8_t* st = smem + s * STAGE;
   uint4 cwk[KPS][MT];
   uint32_t cswk[KPS][(MT + 1) / 2];
   uint4 cxk[KPS][NT][2];
#pragma unroll
   for (int j2 = 0; j2 < KPS; ++j2) {
    const int cc = kq + KW * j2;
#pragma unroll
    for (int m = 0; m < MT; ++m)
     cwk[j2][m] = *reinterpret_cast<const uint4*>(GATHER ? st + cc * CH + m * 512 + lane * 16 : st + o_w + j2 * KW * MT * 512 + m * 512);
    if constexpr (MT == 8) {
     const uint4 v = *reinterpret_cast<const uint4*>(st + cc * CH + MT * 512 + lane * 16);
     cswk[j2][0] = v.x; cswk[j2][1] = v.y; cswk[j2][2] = v.z; cswk[j2][3] = v.w;
    } else if constexpr (MT == 4) {
     const uint2 v = *reinterpret_cast<const uint2*>(st + cc * CH + MT * 512 + lane * 8);
     cswk[j2][0] = v.x; cswk[j2][1] = v.y;
    } else {
     static_assert(MT == 2, "MT 2, 4 or 8");
     cswk[j2][0] = j2 ? *reinterpret_cast<const uint16_t*>(st + o_h) : *reinterpret_cast<const uint32_t*>(st + o_s); // SC6: P, H
    }
#pragma unroll
    for (int n = 0; n < NT; ++n) {
     if (NT == 1 || n < nt) {
      if (!GATHER && rows) {
       const uint8_t* xp = (XR1 && m1) ? smem + S * STAGE + kq * 128 + t * 32 + sl * 512 * KPS + j2 * KW * 128
                   : st + o_xr + j2 * KW * 128;
       cxk[j2][n][0] = *reinterpret_cast<const uint4*>(xp);
       cxk[j2][n][1] = *reinterpret_cast<const uint4*>(xp + 16);
      } else if (!GATHER) {
       const uint8_t* xp = st + j2 * 4096;
       cxk[j2][n][0] = *reinterpret_cast<const uint4*>(xp + o_xb);
       cxk[j2][n][1] = *reinterpret_cast<const uint4*>(xp + (o_xb ^ 16));
      } else if (DX) {
       cxk[j2][n][0] = *reinterpret_cast<const uint4*>(st + ox0);
       cxk[j2][n][1] = *reinterpret_cast<const uint4*>(st + ox1);
      } else if (rows) {
       const uint8_t* xp = st + WB + n * XB + g * XR + cc * 128 + t * 32;
       cxk[j2][n][0] = *reinterpret_cast<const uint4*>(xp);
       cxk[j2][n][1] = *reinterpret_cast<const uint4*>(xp + 16);
      } else {
       const uint8_t* xp = st + WB + n * XB + j2 * 4096 + g * 512 + kq * 128 + t * 32;
       const int sw = (g & 1) << 4;
       cxk[j2][n][0] = *reinterpret_cast<const uint4*>(xp + sw);
       cxk[j2][n][1] = *reinterpret_cast<const uint4*>(xp + (sw ^ 16));
      }
     }
    }
   }
   // DY2: the next unit's id (published by the producer, normally long ago), read BEFORE this unit's last stage
   // is released: the producer cannot then finish the next unit (>= S stages) and publish the one after it
   // before this wait (one arrive per phase of s_ubar at most ahead: parity-safe)
   if (DYN && sl == nsl - 1) {
    mbar_wait(&s_ubar, jc & 1);
    unc = s_uid[(jc + 1) & 15];
   }
   {
    // the stage is in registers: hand it back before the math
    uint32_t dep = 0;
#pragma unroll
    for (int j2 = 0; j2 < KPS; ++j2) {
     dep ^= cswk[j2][0];
#pragma unroll
     for (int m = 0; m < MT; ++m) dep ^= cwk[j2][m].x;
#pragma unroll
     for (int n = 0; n < NT; ++n)
      if (NT == 1 || n < nt) dep ^= cxk[j2][n][0].x ^ cxk[j2][n][1].x;
    }
    __syncwarp();
    if constexpr (PF1) { if (lane == 0) mbar_arrive_after(&empty[s], dep); }
    else if (lane == 0) mbar_arrive_dep(&empty[s], dep, (uint32_t)A.lc >> 31); // (PDA)
   }
   // SC6: chunk kq + 4's fields at bits 4 / 10 (H's bytes beside P's)
   const uint32_t x6 = prmt(cswk[0][0], cswk[KPS - 1][0], 0x5341u);
#pragma unroll
   for (int j2 = 0; j2 < KPS; ++j2) {
   const uint4* cw = cwk[j2];
   uint4 (&cx)[NT][2] = cxk[j2];
#pragma unroll
   for (int m = 0; m < MT; ++m) {
    // block scales of rows g, g + 8 -> bf16x2 (s, s) * 2^112 (6-bit fields: shifts on the FMA pipe, one LOP3)
    const uint32_t xw = j2 == 0 ? cswk[0][0] : x6;
    const uint32_t sb = ((m == 0 ? (j2 == 0 ? xw * k16 : xw) : __umulhi(xw, j2 == 0 ? k30 : k26)) & 0x03F003F0u) | sbias;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
     const uint32_t q = j == 0 ? cw[m].x : j == 1 ? cw[m].y : j == 2 ? cw[m].z : cw[m].w;
     constexpr uint32_t P = 0x81C081C0u;
     const uint32_t a0 = hmul2_lo(q & P, sb);
     const uint32_t a1 = hmul2_hi(rotr(q, 3) & P, sb);
     const uint32_t a2 = hmul2_lo(rotr(q, 6) & P, sb);
     const uint32_t a3 = hmul2_hi(((q & 0x001B001Bu) * 0x1084u) & P, sb);
#pragma unroll
     for (int n = 0; n < NT; ++n) {
      if (NT == 1 || n < nt) {
       const uint32_t bb0 = j < 2 ? (j == 0 ? cx[n][0].x : cx[n][0].z) : (j == 2 ? cx[n][1].x : cx[n][1].z);
       const uint32_t bb1 = j < 2 ? (j == 0 ? cx[n][0].y : cx[n][0].w) : (j == 2 ? cx[n][1].y : cx[n][1].w);
       mma_bf16(acc[m][n], a0, a1, a2, a3, bb0, bb1);
      }
     }
    }
   }
   }
  }
  };
  if (!GATHER && (m1 || IRC)) stage_loop(std::true_type{}); else stage_loop(std::false_type{});
  if constexpr (EPW) {
   constexpr int NB = (KW + 1) * 32;
   if (jl >= 1) bar_sync(3 + 3 * (int)grp, NB);
   float* rb = red;
#pragma unroll
   for (int m = 0; m < MT; ++m)
#pragma unroll
    for (int n = 0; n < NT; ++n)
     reinterpret_cast<float4*>(rb)[(kq * (NACC / 4) + (m * NT + n)) * 32 + lane] =
       make_float4(acc[m][n][0], acc[m][n][1], acc[m][n][2], acc[m][n][3]);
   bar_arrive(2 + 3 * (int)grp, NB);
   ++jl;
   continue;
  }
#pragma unroll
  for (int m = 0; m < MT; ++m)
#pragma unroll
   for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int q = 0; q < 4; ++q) red[(kq * NACC + (m * NT + n) * 4 + q) * 32 + lane] = acc[m][n][q];
  bar_sync(1, KW * 32); // no epilogue warp (compiled out): warp kq finishes the tiles with (m * NT + n) % KW == kq
  const float sc = __ldg((m1 ? A.gs13 : A.gs2) + e) * 16384.f;
#pragma unroll
  for (int m = 0; m < MT; ++m) {
#pragma unroll
   for (int n = 0; n < NT; ++n) {
    if ((m * NT + n) % KW != kq || n >= nt) continue;
    float v[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
     float a = 0.f;
#pragma unroll
     for (int r = 0; r < KW; ++r) a += red[(r * NACC + (m * NT + n) * 4 + q) * 32 + lane];
     v[q] = a * sc;
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const int i = n * 8 + 2 * t + h;
     if (i < cnt) {
      const int p = start + i;
      if (m1) {
       const int f = tile * (8 * MT) + m * 8 + g;
       const float gt = v[h], up = v[2 + h];
       A.inter[inter_off(p, f)] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
      } else {
       const int f = tile * (16 * MT) + m * 16 + g;
       if (MT == 2 && split) {
        red_add1(A.y + (size_t)p * KD + f, v[h]);
        red_add1(A.y + (size_t)p * KD + f + 8, v[2 + h]);
       } else {
        if constexpr (GATHER) {
         __nv_bfloat16* yb = reinterpret_cast<__nv_bfloat16*>(A.y);
         yb[(size_t)p * KD + f] = __float2bfloat16(v[h]);
         yb[(size_t)p * KD + f + 8] = __float2bfloat16(v[2 + h]);
        } else {
         A.y[(size_t)p * KD + f] = v[h];
         A.y[(size_t)p * KD + f + 8] = v[2 + h];
        }
       }
      }
     }
    }
   }
  }
  if (MT == 2 && m1 && ii >= isplit) {
   constexpr int FS = KD / UPP1;
   for (int q = threadIdx.x; q < cnt * FS; q += KW * 32)
    A.y[(size_t)(start + q / FS) * KD + tile * FS + q % FS] = 0.f;
  }
  bar_sync(1, KW * 32);
  if (m1 && threadIdx.x == 0) red_release_add(A.done + ii, 1); // after the bar_sync: every warp's stores
 }
}
template <bool GATHER, int MT, int NT, int S, int KPS, bool DY = false>
__global__ void __launch_bounds__(GATHER ? 160 : 224) moe_gemm(GemmArgs A) {
 static_assert(!GATHER && (S == 4 || S == 3), "the peer GEMM runs the direct-row 4- / 3-stage builds only");
 moe_gemm_body_dy<GATHER, MT, NT, S, KPS, DY>(A);
}
// P1L: the one-token instance, 3 lane groups of (4 consumer warps, producer, epilogue warp; no x warp)
__global__ void __launch_bounds__(576) moe_gemm_1t(GemmArgs A) { moe_gemm_body_dy<false, 2, 1, 3, 2, false, true>(A); }
// P2F: the 2-token one-launch experts (x rows: route_align's PRA rows, bf16 [2, 4096])
__global__ void __launch_bounds__(576) moe_gemm_2t(GemmArgs A) { moe_gemm_body_dy<false, 2, 1, 3, 2, false, true, true>(A); }
// 3-CTA/SM direct-row launch: register cap by __maxnreg__ only
template <int MT, int NT, int S, int KPS, bool DY = false>
__global__ void __maxnreg__(96) moe_gemm_r3(GemmArgs A) {
 static_assert(S == 4 || S == 3, "the peer GEMM runs the direct-row 4- / 3-stage builds only");
 moe_gemm_body_dy<false, MT, NT, S, KPS, DY>(A);
}
// The positions of token tok's local routes (the same positions route_build_rb gives: experts' segments padded to 8,
// stable route order within an expert), computed by the CTA from the step's topk ids. All threads; returns in spos.
__device__ void token_positions(const int* __restrict__ ids, int R, int topk, int ls, int lc, int tok, int* hist,
                int* rank, int* mye, int* spos) {
 constexpr int MAXPT = 8; // ids per thread: R <= 8 * blockDim.x
 const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nth = blockDim.x;
 int ev[MAXPT];
#pragma unroll
 for (int k = 0; k < MAXPT; ++k) { // every id load first
  const int r = tid + k * nth;
  ev[k] = r < R ? __ldg(ids + r) - ls : -1;
 }
 for (int i = tid; i < lc; i += nth) hist[i] = 0;
 if (tid < 8) {
  rank[tid] = 0;
  int e = -1;
  if (tid < topk) {
   const int d = __ldg(ids + tok * topk + tid) - ls;
   if (d >= 0 && d < lc) e = d;
  }
  mye[tid] = e;
 }
 __syncthreads();
 int me[8], rk[8];
#pragma unroll
 for (int s = 0; s < 8; ++s) {
  me[s] = mye[s];
  rk[s] = 0;
 }
 const int r0 = tok * topk;
#pragma unroll
 for (int k = 0; k < MAXPT; ++k) {
  const int e = ev[k], r = tid + k * nth;
  if (e >= 0 && e < lc) {
   atomicAdd(&hist[e], 1);
#pragma unroll
   for (int s = 0; s < 8; ++s) rk[s] += (e == me[s] && r < r0 + s) ? 1 : 0;
  }
 }
#pragma unroll
 for (int s = 0; s < 8; ++s) {
  int v = rk[s];
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  if (lane == 0 && v) atomicAdd(&rank[s], v);
 }
 __syncthreads();
 if (warp == 0) { // segment starts: exclusive prefix of the padded counts
  int base = 0;
  for (int e0 = 0; e0 < lc; e0 += 32) {
   const int e = e0 + lane;
   const int pad = e < lc ? (hist[e] + 7) & ~7 : 0;
   int ps = pad;
#pragma unroll
   for (int d = 1; d < 32; d <<= 1) {
    const int a = __shfl_up_sync(0xffffffffu, ps, d);
    if (lane >= d) ps += a;
   }
   if (e < lc) hist[e] = base + ps - pad;
   base += __shfl_sync(0xffffffffu, ps, 31);
  }
 }
 __syncthreads();
 if (tid < 8) {
  const int e = mye[tid];
  spos[tid] = e >= 0 ? hist[e] + rank[tid] : -1;
 }
 __syncthreads();
}
// One CTA per token (res 2): after moe_gemm (pos == nullptr: positions recomputed by token_positions) or moe_bws (its
// pos, published by gcnt[3]): the token's local routes compacted, the first NV kept in registers (one pass over
// y), any further ones re-read for the combine; 2 CTAs per SM (one wave up to 2 x #SMs tokens).
__global__ void __launch_bounds__(512, 2) moe_finalize_c(const float* __restrict__ y, const int* __restrict__ ids, int R,
                          int ls, int lc, const int* __restrict__ pos,
                          const float* __restrict__ topk_w,
                          const __nv_bfloat16* __restrict__ pw, float eps, int topk,
                          __nv_bfloat16* __restrict__ out, int* __restrict__ gcnt,
                          int* __restrict__ dz, int ndz) {
 constexpr int NV = 4;
 const int tok = blockIdx.x, tid = threadIdx.x;
 __shared__ float red[8][16];
 __shared__ float coef[8], s_tw[8];
 __shared__ int hist[MAXLC], rank[8], mye[8], spos[8];
 float wpw[8];
 if (pos != nullptr) { // written by the GEMM's CTA 0 after its routing, published by gcnt[3]
  if (tid == 0)
   while (ld_acquire(gcnt + 3) == 0) __nanosleep(64);
  __syncthreads();
  if (tid < 8) spos[tid] = tid < topk ? __ldcg(pos + tok * topk + tid) : -1;
  __syncthreads();
 } else {
  token_positions(ids, R, topk, ls, lc, tok, hist, rank, mye, spos);
 }
 int qp[8], nq = 0; // positions of the local routes, compacted (block-uniform)
#pragma unroll
 for (int s = 0; s < 8; ++s) qp[s] = -1;
#pragma unroll
 for (int s = 0; s < 8; ++s) {
  const int p = spos[s];
  if (p >= 0) {
#pragma unroll
   for (int k = 0; k < 8; ++k)
    if (k == nq) qp[k] = p;
   ++nq;
  }
 }
 if (tid < 8) { // router weights of the compacted routes
  int k = 0;
  for (int s = 0; s < tid; ++s) k += spos[s] >= 0 ? 1 : 0;
  if (spos[tid] >= 0 && tid < topk) s_tw[k] = __ldg(topk_w + tok * topk + tid);
 }
 {
  const uint4 pwv = *reinterpret_cast<const uint4*>(pw + tid * 8);
  const __nv_bfloat16* pwb = reinterpret_cast<const __nv_bfloat16*>(&pwv);
#pragma unroll
  for (int i = 0; i < 8; ++i) wpw[i] = __bfloat162float(pwb[i]) + 1.f;
 }
 if ((tid & 31) == 0) { // TLB/L2 warm-up of the token's y rows and output row before the wait
  const int w = tid >> 5;
  int p = -1;
#pragma unroll
  for (int k = 0; k < 8; ++k)
   if (k == w) p = qp[k];
  if (w == 8) asm volatile("prefetch.global.L2 [%0];" ::"l"(out + (size_t)tok * KD));
  else if (p >= 0) { // FTW: a discarded load of the row's first line (TLB + L2 warm before the wait)
   uint32_t dmy;
   asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(dmy) : "l"(y + (size_t)p * KD));
  }
 }
 pdl_wait();
 pdl_trigger();
 if (gcnt != nullptr && tok == 0 && tid == 0) *gcnt = 0;
 if (dz != nullptr)
  for (int i = tok * 512 + tid; i < ndz; i += gridDim.x * 512) dz[i] = 0;
 float vals[NV][8];
#pragma unroll
 for (int k = 0; k < NV; ++k) {
  float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
  if (qp[k] >= 0) {
   const float* yp = y + (size_t)qp[k] * KD + tid * 8;
   a0 = __ldcg(reinterpret_cast<const float4*>(yp));
   a1 = __ldcg(reinterpret_cast<const float4*>(yp + 4));
  }
  vals[k][0] = a0.x; vals[k][1] = a0.y; vals[k][2] = a0.z; vals[k][3] = a0.w;
  vals[k][4] = a1.x; vals[k][5] = a1.y; vals[k][6] = a1.z; vals[k][7] = a1.w;
 }
#pragma unroll
 for (int k = 0; k < NV; ++k) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   const float a = vals[k][i] * wpw[i];
   vals[k][i] = a;
   ss += a * a;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[k][tid >> 5] = ss;
 }
 for (int k = NV; k < nq; ++k) { // rare: more local routes than registers
  const float* yp = y + (size_t)qp[k] * KD + tid * 8;
  const float4 a0 = __ldcg(reinterpret_cast<const float4*>(yp)), a1 = __ldcg(reinterpret_cast<const float4*>(yp + 4));
  const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += (v[i] * wpw[i]) * (v[i] * wpw[i]);
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[k][tid >> 5] = ss;
 }
 __syncthreads();
 if (tid < 8) {
  float ss = 0.f;
  for (int i = 0; i < 16; ++i) ss += red[tid][i];
  coef[tid] = tid < nq ? s_tw[tid] * rsqrtf(ss / KD + eps) : 0.f;
 }
 __syncthreads();
 float o[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
 for (int k = 0; k < NV; ++k) {
  const float c = coef[k];
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] += c * vals[k][i];
 }
 for (int k = NV; k < nq; ++k) {
  const float c = coef[k];
  const float* yp = y + (size_t)qp[k] * KD + tid * 8;
  const float4 a0 = __ldcg(reinterpret_cast<const float4*>(yp)), a1 = __ldcg(reinterpret_cast<const float4*>(yp + 4));
  const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] += c * (v[i] * wpw[i]);
 }
 uint4 ov;
 __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
 for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(o[i]);
 *reinterpret_cast<uint4*>(out + (size_t)tok * KD + tid * 8) = ov;
}
// After moe_bws: SPL CTAs (a cluster) per token, each over KD / SPL columns; the per-route sums
// of squares are summed across the cluster through distributed shared memory.
template <int SPL>
__global__ void __launch_bounds__(512 / SPL) moe_finalize_cl(const float* __restrict__ y, int R, const int* __restrict__ pos,
                          const float* __restrict__ topk_w,
                          const __nv_bfloat16* __restrict__ pw, float eps, int topk,
                          __nv_bfloat16* __restrict__ out, int* __restrict__ gcnt,
                          int* __restrict__ dz, int ndz, int early) {
 constexpr int NT = 512 / SPL, NW = NT / 32;
 if (early) pdl_trigger(); // S4E (9..64 tokens): the unpooler launches as soon as every finalize CTA is placed
 const int tok = blockIdx.x / SPL, crk = blockIdx.x % SPL, tid = threadIdx.x, col = (crk * NT + tid) * 8;
 __shared__ float red[8][NW];
 __shared__ float part[SPL][8];
 __shared__ int sps[8];
 __shared__ __align__(8) uint64_t pbar; // the SPL x 8 partial sums of squares, stored by the peers (st.async)
 if (tid == 0) {
  mbar_init(&pbar, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  mbar_expect_tx(&pbar, SPL * 8 * 4);
 }
 // every CTA of the cluster has started and initialized its barrier (waited before the first remote store)
 asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
 if (tid < 8) {
  if (tid == 0)
   while (ld_acquire(gcnt + 3) == 0) __nanosleep(64);
  __syncwarp(0xffu);
  sps[tid] = tid < topk ? __ldcg(pos + tok * topk + tid) : -1;
 }
 __syncthreads();
 int ps[8];
 float twv[8], wpw[8];
#pragma unroll
 for (int k = 0; k < 8; ++k) {
  ps[k] = sps[k];
  twv[k] = k < topk ? __ldg(topk_w + tok * topk + k) : 0.f;
 }
 {
  const uint4 pwv = *reinterpret_cast<const uint4*>(pw + col);
  const __nv_bfloat16* pwb = reinterpret_cast<const __nv_bfloat16*>(&pwv);
#pragma unroll
  for (int i = 0; i < 8; ++i) wpw[i] = __bfloat162float(pwb[i]) + 1.f;
 }
 if (tid <= 8) { // TLB/L2 warm-up of this CTA's y slices and output row before the wait
  const int p = tid < 8 ? sps[tid] : 0;
  const void* a = tid == 8 ? (const void*)(out + (size_t)tok * KD + crk * NT * 8) : (const void*)(y + (size_t)(p < 0 ? 0 : p) * KD + crk * NT * 8);
  if (p >= 0) asm volatile("prefetch.global.L2 [%0];" ::"l"(a));
 } else if (tid == 9 && dz != nullptr && blockIdx.x * NT < ndz) { // and of the counters re-zeroed after it
  asm volatile("prefetch.global.L2 [%0];" ::"l"(dz + blockIdx.x * NT));
 } else if (tid == 10 && gcnt != nullptr && blockIdx.x == 0) {
  asm volatile("prefetch.global.L2 [%0];" ::"l"(gcnt));
 }
 pdl_wait();
 if (!early) pdl_trigger();
 if (gcnt != nullptr && blockIdx.x == 0 && tid == 0) *gcnt = 0;
 if (dz != nullptr)
  for (int i = blockIdx.x * NT + tid; i < ndz; i += gridDim.x * NT) dz[i] = 0;
 float vals[8][8];
#pragma unroll
 for (int k = 0; k < 8; ++k) {
  float4 a0 = make_float4(0.f, 0.f, 0.f, 0.f), a1 = a0;
  if (ps[k] >= 0) {
   const float* yp = y + (size_t)ps[k] * KD + col;
   a0 = __ldcg(reinterpret_cast<const float4*>(yp));
   a1 = __ldcg(reinterpret_cast<const float4*>(yp + 4));
  }
  vals[k][0] = a0.x; vals[k][1] = a0.y; vals[k][2] = a0.z; vals[k][3] = a0.w;
  vals[k][4] = a1.x; vals[k][5] = a1.y; vals[k][6] = a1.z; vals[k][7] = a1.w;
 }
#pragma unroll
 for (int k = 0; k < 8; ++k) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
   const float a = vals[k][i] * wpw[i];
   vals[k][i] = a;
   ss += a * a;
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  if ((tid & 31) == 0) red[k][tid >> 5] = ss;
 }
 __syncthreads();
 asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
 if (tid < 8 * SPL) { // slot tid % 8's partial of this CTA into CTA tid / 8's part[crk], counted by its pbar
  const int k = tid & 7, dst = tid >> 3;
  float ss = 0.f;
#pragma unroll
  for (int w = 0; w < NW; ++w) ss += red[k][w];
  uint32_t a = smem_u32(&part[crk][k]), b = smem_u32(&pbar), ra, rb;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(ra) : "r"(a), "r"(dst));
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(b), "r"(dst));
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.b32 [%0], %1, [%2];" ::"r"(ra), "r"(__float_as_uint(ss)), "r"(rb)
        : "memory");
 }
 asm volatile(
   "{\n .reg .pred p;\n PW%=:\n mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], 0;\n @!p bra PW%=;\n }\n" ::"r"(
     smem_u32(&pbar))
   : "memory");
 float o[8];
#pragma unroll
 for (int i = 0; i < 8; ++i) o[i] = 0.f;
#pragma unroll
 for (int k = 0; k < 8; ++k) {
  float ss = 0.f;
#pragma unroll
  for (int r = 0; r < SPL; ++r) ss += part[r][k];
  const float c = ps[k] >= 0 ? twv[k] * rsqrtf(ss / KD + eps) : 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) o[i] += c * vals[k][i];
 }
 uint4 ov;
 __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
#pragma unroll
 for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16(o[i]);
 *reinterpret_cast<uint4*>(out + (size_t)tok * KD + col) = ov;
}
} // namespace okc
// wgmma.m64nNk16.f32.bf16.bf16 with A from registers, B (K-major, no swizzle) from a shared-memory descriptor.
namespace wgr {
__device__ __forceinline__ void fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> __device__ __forceinline__ void wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
// low descriptor word: start address >> 4, LBO (K direction) 128 B
__device__ __forceinline__ uint32_t desc_lo(uint32_t saddr) { return ((saddr >> 4) & 0x3FFF) | (8u << 16); }
template <int N, int SBO> struct MMA;
template <int SBO> struct MMA<8, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%8, %9};\n"
   "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, {%4, %5, %6, %7}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<16, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%12, %13};\n"
   "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, {%8, %9, %10, %11}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<24, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%16, %17};\n"
   "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<32, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%20, %21};\n"
   "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<40, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%24, %25};\n"
   "wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19}, {%20, %21, %22, %23}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<48, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%28, %29};\n"
   "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23}, {%24, %25, %26, %27}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<56, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%32, %33};\n"
   "wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27}, {%28, %29, %30, %31}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<64, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%36, %37};\n"
   "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<80, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%44, %45};\n"
   "wgmma.mma_async.sync.aligned.m64n80k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39}, {%40, %41, %42, %43}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<96, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%52, %53};\n"
   "wgmma.mma_async.sync.aligned.m64n96k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47}, {%48, %49, %50, %51}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<112, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%60, %61};\n"
   "wgmma.mma_async.sync.aligned.m64n112k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55}, {%56, %57, %58, %59}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int SBO> struct MMA<128, SBO> { static __device__ __forceinline__ void run(float* d, const uint32_t* a, uint32_t dlo) {
 asm volatile("{\n.reg .pred p;\n.reg .b64 dsc;\nsetp.eq.u32 p, 1, 1;\nmov.b64 dsc, {%68, %69};\n"
   "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, dsc, p, 1, 1, 0;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(dlo), "n"(SBO >> 4));
}};
template <int N, int SBO> __device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t dlo) { MMA<N, SBO>::run(d, a, dlo); }
} // namespace wgr
// moe_bws's wgmma items: a tile is (work item = up to NMAX routes of one
// expert, 128 packed weight rows) over the full K: each weight is dequantized once per item. Two consumer warpgroups
// (warp m = m16 tile m, A dequantized in registers) run m64nNk16 wgmmas, N from the item's route count; activations
// (core-matrix layout, K-major, columns permuted per k64 chunk to match the packing) are B in smem. A producer warp
// streams stages of two k64 chunks. w2 tiles wait for their item's w13 tiles (per-item counters, re-zeroed by moe_finalize).
namespace okc {
// Column order of the activations inside a k64 chunk: stored index 16 j + kl (k16 step j, logical k kl) holds physical
// column 16 (kl % 8 / 2) + 4 j + (kl % 2) + 2 (kl / 8) (the lane / scale-block order of the packed weights).
__device__ __forceinline__ int stored_of_phys(int p) {
 const int t = p >> 4, j = (p >> 2) & 3, kh = (p >> 1) & 1, e = p & 1;
 return 16 * j + 2 * t + e + 8 * kh;
}
// Element (pos, f) of a core-matrix activation buffer with rp8 groups of 8 positions: one (k128 step, 8-position group)
// block is 2 KB ([k64 half][8 core matrices of 8 positions x 16 B]), and a work item's groups for one step are adjacent.
__device__ __forceinline__ size_t cm_off(int pos, int f, int rp8) {
 const int sk = stored_of_phys(f & 63);
 return (((size_t)((f >> 7) * rp8 + (pos >> 3)) * 2048 + ((f >> 6) & 1) * 1024 + (sk >> 3) * 128 + (pos & 7) * 16 +
     (sk & 7) * 2) >> 1);
}
constexpr int WG_UPP1_PF = 8192 / 128; // w13 128-row tiles per expert
constexpr int WG_TILE_PF = (KD / 64) * 8 * 576; // bytes of one 128-row tile (NKC k64 chunks)
constexpr int WG_PF_BYTES = 4 * 2 * 8 * 576; // prefetched stages x 2 k64 chunks
constexpr int IL_BLK = 4 * 8 * 576; // IL8: one interleaved block (4 k64 chunks of a 128-row unit)
// class_rank: (class, expert)-order ranks of a warp's experts (lane = expert): per-class item counts by warp
// reductions, the rank inside the class by ballots over the bits of nk
__device__ __forceinline__ void class_rank(int cl, int nk, int nc, int lane, int& before, int& below) {
 before = 0;
 below = 0;
#pragma unroll
 for (int k = 1; k <= 8; ++k) {
  if (k <= nc) {
   const int sk = (int)__reduce_add_sync(0xffffffffu, (unsigned)(cl < k ? nk : 0));
   if (lane == k) below = sk;
   if (cl == k) before = sk;
  }
 }
 const unsigned lt = __match_any_sync(0xffffffffu, cl) & ((1u << lane) - 1u);
 const unsigned mx = __reduce_max_sync(0xffffffffu, (unsigned)nk);
 for (int b = 0; (mx >> b) != 0u; ++b) before += __popc(__ballot_sync(0xffffffffu, (nk >> b) & 1) & lt) << b;
}
struct WgArgs {
 const uint8_t* w13; // MT = 8 packing
 const float* gs13;
 const uint8_t* w2;
 const float* gs2;
 const int* ids;
 const __nv_bfloat16* xs; // expert input, core-matrix layout
 __nv_bfloat16* inter; // silu(gate) * up, core-matrix layout
 float* y; // w2 output [pos][KD] fp32
 int* done; // per-item w13 progress
 const __nv_bfloat16* x; // hidden states [T][KD]
 __nv_bfloat16* xsw; // = xs, written by the CTAs' scatter
 int* gcnt; // unused by moe_bws (its pflag is gcnt + 3)
 int* pos_out; // route -> position (CTA 0 writes it, then sets *pflag for the finalize)
 int* pflag; // 0 at the launch (CTA 0 resets it), 1 once pos_out is written
 int* ctr; // [2] tile claim counters of the two GEMMs (zero between steps; in the done buffer)
 int R, topk, ls, lc, rp8;
 int gmin; // unused by moe_bws
 __nv_bfloat16* inter2; // moe_bws: the wide items' inter, core-matrix layout
 const int* lsp; // PX (moe_bws): ids are global top-k ids, local_start read from here (else A.ls)
 const int* rflag; // EL: route_align's ready flag (1 once every id is written)
};
constexpr int WG_CH = 8 * 576; // one k64 chunk of a 128-row unit
constexpr int WG_KCS = 2; // k64 chunks per stage
constexpr int WG_NST = NKC / WG_KCS; // stages per tile
constexpr int WG_UPP1 = 8192 / 128, WG_UPP2 = 4096 / 128;
constexpr int WG_CWARPS = 8;
// widths up to WG_MSN run per-warp mma.sync instead of wgmma (no warpgroup coupling of the dequant; the stage is
// handed back once in registers); wider ones keep wgmma: per-warp ldmatrix of the activations is smem-bound from 24 on
constexpr int WG_MSN = 16;
template <int NMAX>
struct WgLay {
 static constexpr int OX = WG_KCS * WG_CH;
 static constexpr int STAGE = OX + WG_KCS * (NMAX / 8) * 1024;
};
// A fragments (4 k16 steps) of one m16 tile for one k64 chunk: codes (16 B per lane), block scales of rows g, g + 8.
// k16 == 16, opaque to ptxas (from threadIdx): the scale's shift-add stays an IMAD on the FMA pipe instead of a LEA on
// the ALU pipe, which bounds the dequant (idea from the decode-layer team's moe kernels)
__device__ __forceinline__ uint32_t wg_hmul2_h0(uint32_t a, uint32_t s) {
 uint32_t r;
 asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {l, l};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
 return r;
}
__device__ __forceinline__ uint32_t wg_hmul2_h1(uint32_t a, uint32_t s) {
 uint32_t r;
 asm("{\n.reg .b16 l, h;\n.reg .b32 d;\nmov.b32 {l, h}, %2;\nmov.b32 d, {h, h};\nmul.rn.bf16x2 %0, %1, d;\n}" : "=r"(r) : "r"(a), "r"(s));
 return r;
}
__device__ __forceinline__ void wg_dequant(const uint4 cw, uint32_t s2, uint32_t (&a)[4][4], uint32_t k16) {
 const uint32_t sb = prmt(s2, 0u, 0x4140u) * k16 + 0x74807480u; // bf16x2 (scale of row g, of row g + 8)
#pragma unroll
 for (int j = 0; j < 4; ++j) {
  const uint32_t q = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
  constexpr uint32_t P = 0x81C081C0u;
  a[j][0] = wg_hmul2_h0(q & P, sb);
  a[j][1] = wg_hmul2_h1(rotr(q, 3) & P, sb);
  a[j][2] = wg_hmul2_h0(rotr(q, 6) & P, sb);
  a[j][3] = wg_hmul2_h1(((q & 0x001B001Bu) * 0x1084u) & P, sb);
 }
}
} // namespace okc
// moe_bws: both expert GEMMs for up to 64 tokens and 32 local experts in one persistent launch, without a gather (no x
// scatter, no grid barrier before the first
// weight byte). Every CTA derives the routing (~3 block barriers); its producer streams weight stages and, per tile,
// the item's activation rows (x for w13, inter for w2) from the row-major tensors into one of two activation slots (K
// segments, cnt * segment fits a slot). Lane (g, t) reads physical columns 16t .. 16t + 15 of its token's row per
// k64 chunk (two 128-bit shared loads); items up to BW_MSN run per-warp mma.sync.
namespace okc {
constexpr int BW_S = 4; // weight ring stages
static_assert(BW_S % 2 == 0, "IL8: a ring round is whole blocks");
constexpr int BW_ST = WG_KCS * WG_CH; // 9216 B: one weight stage (2 k64 chunks of a 128-row tile)
// SC6 (<= 16 tokens): a bank chunk = 4096 code bytes + 3 words of 6-bit scales per lane; 8960-B stages in 9216-B slots
constexpr int BW_GCH = 8 * 512 + 32 * 12, BW_GST = WG_KCS * BW_GCH, IL_GBLK = 4 * BW_GCH;
// this warp's tile's scale pair (s_g, s_g+8) * 2^112: its field moved to bit 10 (x kw), then to 4 (IMAD.HI), exponent offset
__device__ __forceinline__ uint32_t sc6_pair(const uint8_t* p, uint32_t sel, uint32_t kw, uint32_t k26, uint32_t sb) {
 return (__umulhi(prmt(*reinterpret_cast<const uint32_t*>(p), *reinterpret_cast<const uint32_t*>(p + 4), sel) * kw, k26) & 0x03F003F0u) | sb;
}
__device__ __forceinline__ void sc6_dequant(const uint4 cw, uint32_t sb, uint32_t (&a)[4][4]) {
#pragma unroll
 for (int j = 0; j < 4; ++j) {
  const uint32_t q = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
  constexpr uint32_t P = 0x81C081C0u;
  a[j][0] = wg_hmul2_h0(q & P, sb);
  a[j][1] = wg_hmul2_h1(rotr(q, 3) & P, sb);
  a[j][2] = wg_hmul2_h0(rotr(q, 6) & P, sb);
  a[j][3] = wg_hmul2_h1(((q & 0x001B001Bu) * 0x1084u) & P, sb);
 }
}
constexpr int BW_XSLOT = 33280; // one activation slot: cnt rows x (2 L + 16) B, cnt * L <= 16384
constexpr int BW_NMAX = 32;
constexpr int BW_WC = 8;
constexpr int BW_MSN = 8; // wider items (9..32 routes) run wgmma on core-matrix activations
static_assert(BW_S * (BW_NMAX / 8) * 2048 <= BW_XSLOT, "N32: a round of wide x at the N = 32 stride fits a slot");
#define BW_TPF 0
#define BW_PF 0
// stages per segment (L / 128) and the row stride for an item of cnt routes
__device__ __forceinline__ int bw_lsh(int cnt) { return cnt <= 4 ? 5 : cnt <= 8 ? 4 : cnt <= 16 ? 3 : 2; }
__host__ __device__ inline int bw_smem_bytes(int R, int lc, int maxw = BW_NMAX) {
 const int P = route_positions(R, lc);
 return BW_S * BW_ST + 2 * BW_XSLOT + (2 * BW_S + 4) * 8 + (3 * lc + 4) * 4 + ((P * 2 + 15) & ~15) +
    route_maxitems(R, lc, maxw) * 16 + (R > 32 * BW_WC ? 2 : 1) * BW_WC * 32 * 4 + 64;
}
// wg_dequant with the scale bytes of rows g / g + 8 taken from bytes SEL of s2 (0x4140: bytes 0, 1; 0x4342: bytes 2, 3)
template <uint32_t SEL>
__device__ __forceinline__ void bw_dequant(const uint4 cw, uint32_t s2, uint32_t (&a)[4][4], uint32_t k16) {
 const uint32_t sb = prmt(s2, 0u, SEL) * k16 + 0x74807480u;
#pragma unroll
 for (int j = 0; j < 4; ++j) {
  const uint32_t q = j == 0 ? cw.x : j == 1 ? cw.y : j == 2 ? cw.z : cw.w;
  constexpr uint32_t P = 0x81C081C0u;
  a[j][0] = wg_hmul2_h0(q & P, sb);
  a[j][1] = wg_hmul2_h1(rotr(q, 3) & P, sb);
  a[j][2] = wg_hmul2_h0(rotr(q, 6) & P, sb);
  a[j][3] = wg_hmul2_h1(((q & 0x001B001Bu) * 0x1084u) & P, sb);
 }
}
// One tile (consumer warp m): K loop over nst stages (whole ring rounds), B from the activation slots, then the epilogue.
template <int N, int MSN = BW_MSN, int ACCN = BW_NMAX / 2, bool SC = false>
__device__ __forceinline__ void bw_tile(const uint8_t* smem, uint32_t xs0, uint64_t* full, uint64_t* empty,
                    uint64_t* xfull, uint64_t* xempty, int m, int lane, bool m1, int tile, int e,
                    int start, int cnt, const WgArgs& A, float (&acc)[ACCN], int nst,
                    bool split, int& rdc, int& xsq) {
 constexpr int S = BW_S, STAGE = BW_ST;
 const int rd0 = rdc;
 rdc += nst / S;
 const int g = lane >> 2, t = lane & 3;
 const int lsh = bw_lsh(cnt), nss = 1 << lsh;
 const int rstride = (2 << (lsh + 7)) + 16; // 2 L + 16 bytes, L = 128 nss
 uint32_t roff[N / 8];
#pragma unroll
 for (int jb = 0; jb < N / 8; ++jb) roff[jb] = (uint32_t)(min(jb * 8 + g, cnt - 1) * rstride + 32 * t);
#pragma unroll
 for (int i = 0; i < N / 2; ++i) acc[i] = 0.f;
 const uint8_t* wp = smem + m * 512 + lane * 16;
 const uint8_t* sp = smem + 8 * 512 + lane * 16 + m * 2;
 const uint32_t k16 = 16u + (threadIdx.x >> 10);
 // SC6: the words at rbo, rbo + 4 joined by PRMT psel hold tiles 2 rb, 2 rb + 1's fields at bits 0 / 6 (rb even) or 4 / 10
 constexpr int GCH = SC ? BW_GCH : WG_CH;
 const int rbw = m >> 1;
 const uint32_t rbo = rbw == 3 ? 8u : rbw == 2 ? 4u : 0u, psel = (rbw == 1 || rbw == 2) ? 0x6341u : 0x3210u;
 const uint32_t kz = threadIdx.x >> 10, ka = ((rbw & 1) ? 1u : 16u) + kz, kw = ((m & 1) ? 1u : 64u) * ((rbw & 1) ? 1u : 16u) + kz;
 const uint32_t k26 = (1u << 26) + kz, sbias = 0x78007800u + kz; // (opaque: shifts on the FMA pipe, one LOP3)
 const uint8_t* sp6 = smem + 8 * 512 + lane * 12 + rbo;
 uint32_t xb = 0;
 int me = m; // the m16 tile whose epilogue this warp runs
 if constexpr (N == 8) {
  // pair layout: warp (rb, c) = (m >> 1, m & 1) runs m16 tiles 2 rb and 2 rb + 1 on k64 chunk c of every stage (one B
  // fragment feeds 8 mma, the two tiles' scales are one 4-byte load); the pair's K halves are summed through smem.
  static_assert(N == 8, "pair layout: N8 only");
  const int c = m & 1, rb = m >> 1;
  const uint8_t* wq = smem + c * GCH + rb * 1024 + lane * 16;
  const uint8_t* sq = SC ? smem + c * GCH + 8 * 512 + lane * 12 + rbo : smem + c * WG_CH + 8 * 512 + lane * 16 + rb * 4;
  float accb[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) accb[i] = 0.f;
#pragma unroll 1
  for (int rd = 0; rd < nst / S; ++rd) {
   const uint32_t ph = (rd0 + rd) & 1;
   const int st0 = rd * S;
   if ((st0 & (nss - 1)) == 0) { // a new activation segment
    if (st0 > 0) {
     asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // B20W: generic reads of the slot before its async refill
     __syncwarp();
     if (lane == 0) mbar_arrive(&xempty[(xsq - 1) & 1]);
    }
    mbar_wait(&xfull[xsq & 1], (xsq >> 1) & 1);
    xb = xs0 + (xsq & 1) * BW_XSLOT;
    ++xsq;
   }
   const uint32_t xr = xb + ((st0 & (nss - 1)) << 8) + roff[0] + c * 128;
#pragma unroll
   for (int s = 0; s < S; ++s) {
    mbar_wait(&full[s], ph);
    const uint4 cw0 = *reinterpret_cast<const uint4*>(wq + s * STAGE);
    const uint4 cw1 = *reinterpret_cast<const uint4*>(wq + s * STAGE + 512);
    const uint32_t cs = *reinterpret_cast<const uint32_t*>(sq + s * STAGE);
    const uint32_t cs2 = SC ? *reinterpret_cast<const uint32_t*>(sq + s * STAGE + 4) : 0u;
    uint32_t bf[2][4];
#pragma unroll
    for (int q = 0; q < 2; ++q)
    {
     const uint4 v = *reinterpret_cast<const uint4*>(smem + (xr - smem_u32(smem)) + s * 256 + q * 16);
     bf[q][0] = v.x; bf[q][1] = v.y; bf[q][2] = v.z; bf[q][3] = v.w;
    }
    {
     const uint32_t dep = cw0.x ^ cw1.x ^ cs ^ cs2;
     asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // B20W: generic reads of the slot before its async refill
     __syncwarp();
     if (lane == 0) mbar_arrive_after(&empty[s], dep);
    }
    uint32_t a[4][4];
    const uint32_t cx = SC ? prmt(cs, cs2, psel) * ka : 0u;
    if constexpr (SC) sc6_dequant(cw0, (cx & 0x03F003F0u) | sbias, a); else
    bw_dequant<0x4140u>(cw0, cs, a, k16);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
     mma_bf16(*reinterpret_cast<float(*)[4]>(acc), a[jj][0], a[jj][1], a[jj][2], a[jj][3], bf[jj >> 1][(jj & 1) * 2],
         bf[jj >> 1][(jj & 1) * 2 + 1]);
    if constexpr (SC) sc6_dequant(cw1, (__umulhi(cx, k26) & 0x03F003F0u) | sbias, a); else
    bw_dequant<0x4342u>(cw1, cs, a, k16);
#pragma unroll
    for (int jj = 0; jj < 4; ++jj)
     mma_bf16(accb, a[jj][0], a[jj][1], a[jj][2], a[jj][3], bf[jj >> 1][(jj & 1) * 2], bf[jj >> 1][(jj & 1) * 2 + 1]);
   }
  }
  // pair exchange: warp c keeps tile 2 rb + c and sends the other one to its partner
  __shared__ __align__(16) float4 s_bxch[8][32];
  s_bxch[m][lane] = c ? make_float4(acc[0], acc[1], acc[2], acc[3]) : make_float4(accb[0], accb[1], accb[2], accb[3]);
  bar_sync(4 + rb, 64);
  const float4 o = s_bxch[m ^ 1][lane];
  bar_sync(4 + rb, 64);
  if (c) {
   acc[0] = accb[0] + o.x; acc[1] = accb[1] + o.y; acc[2] = accb[2] + o.z; acc[3] = accb[3] + o.w;
  } else {
   acc[0] += o.x; acc[1] += o.y; acc[2] += o.z; acc[3] += o.w;
  }
  me = 2 * rb + c;
 } else if constexpr (N > MSN) { // widest: wgmma, B = core-matrix blocks in the slot
  uint32_t a[WG_KCS][4][4];
#pragma unroll 1
  for (int rd = 0; rd < nst / S; ++rd) {
   const uint32_t ph = (rd0 + rd) & 1;
   if (rd > 0) {
    __syncwarp();
    if (lane == 0) mbar_arrive(&xempty[(xsq - 1) & 1]);
   }
   mbar_wait(&xfull[xsq & 1], (xsq >> 1) & 1);
   const uint32_t d0 = wgr::desc_lo(xs0 + (xsq & 1) * BW_XSLOT);
   ++xsq;
#pragma unroll
   for (int s = 0; s < S; ++s) {
    mbar_wait(&full[s], ph);
    uint4 cw[WG_KCS];
    uint32_t cs[WG_KCS];
#pragma unroll
    for (int c = 0; c < WG_KCS; ++c) {
     cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * GCH);
     if constexpr (SC) cs[c] = sc6_pair(sp6 + s * STAGE + c * GCH, psel, kw, k26, sbias); else cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * WG_CH);
    }
    {
     uint32_t dep = 0;
#pragma unroll
     for (int c2 = 0; c2 < WG_KCS; ++c2) dep ^= cw[c2].x ^ cs[c2];
     asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // B20W: generic reads of the slot before its async refill
     __syncwarp();
     if (lane == 0) mbar_arrive_after(&empty[s], dep);
    }
#pragma unroll
    for (int c = 0; c < WG_KCS; ++c) {
     if constexpr (SC) sc6_dequant(cw[c], cs[c], a[c]); else
     wg_dequant(cw[c], cs[c], a[c], k16);
     wgr::fence();
#pragma unroll
     for (int j = 0; j < 4; ++j) wgr::mma<N, 2048>(acc, a[c][j], d0 + ((s * (N / 8) * 2048 + c * 1024 + j * 256) >> 4));
     wgr::commit();
     wgr::wait<1>();
    }
   }
   wgr::wait<0>(); // the slot is released at the next round / tile end: its wgmmas must be done
  }
 } else { // wide: one accumulator chain per n8 block
#pragma unroll 1
  for (int rd = 0; rd < nst / S; ++rd) {
   const uint32_t ph = (rd0 + rd) & 1;
   const int st0 = rd * S;
   if ((st0 & (nss - 1)) == 0) {
    if (st0 > 0) {
     asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // B20W: generic reads of the slot before its async refill
     __syncwarp();
     if (lane == 0) mbar_arrive(&xempty[(xsq - 1) & 1]);
    }
    mbar_wait(&xfull[xsq & 1], (xsq >> 1) & 1);
    xb = xs0 + (xsq & 1) * BW_XSLOT;
    ++xsq;
   }
   const uint32_t xr = xb + ((st0 & (nss - 1)) << 8);
#pragma unroll
   for (int s = 0; s < S; ++s) {
    mbar_wait(&full[s], ph);
    uint4 cw[WG_KCS];
    uint32_t cs[WG_KCS];
#pragma unroll
    for (int c = 0; c < WG_KCS; ++c) {
     cw[c] = *reinterpret_cast<const uint4*>(wp + s * STAGE + c * GCH);
     if constexpr (SC) cs[c] = sc6_pair(sp6 + s * STAGE + c * GCH, psel, kw, k26, sbias); else cs[c] = *reinterpret_cast<const uint16_t*>(sp + s * STAGE + c * WG_CH);
    }
    {
     uint32_t dep = 0;
#pragma unroll
     for (int c2 = 0; c2 < WG_KCS; ++c2) dep ^= cw[c2].x ^ cs[c2];
     asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // B20W: generic reads of the slot before its async refill
     __syncwarp();
     if (lane == 0) mbar_arrive_after(&empty[s], dep); // the weights are in registers (B is in the slot)
    }
#pragma unroll
    for (int c = 0; c < WG_KCS; ++c) {
     uint32_t a[4][4];
     if constexpr (SC) sc6_dequant(cw[c], cs[c], a); else
     wg_dequant(cw[c], cs[c], a, k16);
#pragma unroll
     for (int jb = 0; jb < N / 8; ++jb) {
      uint32_t bf[2][4];
#pragma unroll
      for (int q = 0; q < 2; ++q)
       asm volatile("ld.shared.v4.b32 {%0, %1, %2, %3}, [%4];"
             : "=r"(bf[q][0]), "=r"(bf[q][1]), "=r"(bf[q][2]), "=r"(bf[q][3])
             : "r"(xr + roff[jb] + s * 256 + c * 128 + q * 16));
#pragma unroll
      for (int j = 0; j < 4; ++j)
       mma_bf16(*reinterpret_cast<float(*)[4]>(acc + 4 * jb), a[j][0], a[j][1], a[j][2], a[j][3],
           bf[j >> 1][(j & 1) * 2], bf[j >> 1][(j & 1) * 2 + 1]);
     }
    }
   }
  }
 }
 asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // B20W: generic reads of the slot before its async refill
 __syncwarp();
 if (lane == 0) mbar_arrive(&xempty[(xsq - 1) & 1]);
 if (m1) {
  const float sc = __ldg(A.gs13 + e) * (SC ? 16384.f : 8192.f); // (SC6: 2^112)
  const int f = tile * 64 + me * 8 + g;
  if constexpr (N > MSN) {
   const bool odd = g & 1;
#pragma unroll
   for (int jb = 0; jb < N / 8; ++jb) {
    float v[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const float gt = acc[4 * jb + h] * sc, up = acc[4 * jb + 2 + h] * sc;
     v[h] = gt / (1.f + __expf(-gt)) * up;
    }
    const float r = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
    const int col = jb * 8 + 2 * t + odd;
    if (col < cnt)
     *reinterpret_cast<__nv_bfloat162*>(A.inter2 + cm_off(start + col, f & ~1, A.rp8)) =
       odd ? __floats2bfloat162_rn(r, v[1]) : __floats2bfloat162_rn(v[0], r);
    if (split) {
#pragma unroll
     for (int h = 0; h < 2; ++h)
      if (jb * 8 + 2 * t + h < cnt) A.y[(size_t)(start + jb * 8 + 2 * t + h) * KD + f] = 0.f;
    }
   }
  } else {
#pragma unroll
   for (int jb = 0; jb < N / 8; ++jb) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
     const int col = jb * 8 + 2 * t + h;
     if (col < cnt) {
      const float gt = acc[4 * jb + h] * sc, up = acc[4 * jb + 2 + h] * sc;
      A.inter[(size_t)(start + col) * KD + f] = __float2bfloat16(gt / (1.f + __expf(-gt)) * up);
      if (split) A.y[(size_t)(start + col) * KD + f] = 0.f;
     }
    }
   }
  }
 } else {
  const float sc = __ldg(A.gs2 + e) * (SC ? 16384.f : 8192.f);
  const int f = tile * 128 + me * 16 + g;
#pragma unroll
  for (int jb = 0; jb < N / 8; ++jb) {
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int col = jb * 8 + 2 * t + h;
    if (col < cnt) {
     float* yp = A.y + (size_t)(start + col) * KD + f;
     if (split) {
      red_add1(yp, acc[4 * jb + h] * sc);
      red_add1(yp + 8, acc[4 * jb + 2 + h] * sc);
     } else {
      yp[0] = acc[4 * jb + h] * sc;
      yp[8] = acc[4 * jb + 2 + h] * sc;
     }
    }
   }
  }
 }
}
// RP routes per routing thread: 1 up to 32 tokens, 2 up to 64 (the items of an expert's > 32 routes split)
// MAXW: the widest item the launch can hold (<= 16 tokens: <= 16 routes per expert; the N = 32 path is not compiled in)
template <int RP, int MAXW = 32>
__global__ void __launch_bounds__(352, 2) moe_bws(WgArgs A) {
 constexpr int S = BW_S, STAGE = BW_ST, NMAX = MAXW;
 constexpr bool SC = MAXW <= 16; // SC6 banks
 constexpr int GCH = SC ? BW_GCH : WG_CH, GST = SC ? BW_GST : BW_ST, GBLK = SC ? IL_GBLK : IL_BLK;
 // T16M: at <= 16 tokens the 9..16-route items run mma.sync on row-major activations too (no core-matrix scatter)
 constexpr int MSN = MAXW <= 16 ? 16 : BW_MSN;
 constexpr bool WIDE = MSN < MAXW; // items wider than MSN possible (else their code is not compiled)
 constexpr int CSZ = 8, NC = 8;
 extern __shared__ __align__(128) uint8_t smem[];
 __shared__ int s_cit[NC + 1];
 __shared__ int s_q[2];
 __shared__ int4 s_first;
 __shared__ int s_wide;
 __shared__ int4 s_qd[2];
 __shared__ __align__(8) uint64_t s_qfull[2], s_qempty[2];
 uint8_t* xsm = smem + S * STAGE;
 uint64_t* full = reinterpret_cast<uint64_t*>(xsm + 2 * BW_XSLOT);
 uint64_t* empty = full + S;
 uint64_t* xfull = empty + S;
 uint64_t* xempty = xfull + 2;
 RouteSmem rs;
 rs.cnt = reinterpret_cast<int*>(xempty + 2);
 rs.seg = rs.cnt + A.lc;
 rs.ioff = rs.seg + A.lc;
 rs.misc = rs.ioff + A.lc;
 rs.ptok = nullptr;
 rs.pt16 = reinterpret_cast<uint16_t*>(rs.misc + 4);
 {
  const int off = (int)(reinterpret_cast<uint8_t*>(rs.pt16 + route_positions(A.R, A.lc)) - smem);
  rs.items = reinterpret_cast<int4*>(smem + ((off + 15) & ~15));
 }
 int* wc = reinterpret_cast<int*>(rs.items + route_maxitems(A.R, A.lc, NMAX)); // [RP * BW_WC][32]
 const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
 if (blockIdx.x == 0 && threadIdx.x == 0) {
  *A.pflag = 0;
  __threadfence();
 }
 // PX: the routing and the first weight ring round before the dependency wait (ids are route_align's, read through
 // L2; x only after the wait). Ordering (router-early et mode, the only one passing global ids here; > 8 tokens): every
 // route_align thread stores its ids, then __threadfence() before its CTA's griddepcontrol.launch_dependents or exit;
 // pre_expert_norm launches only once every route_align CTA has triggered or exited, and this kernel only once every
 // pre_expert_norm CTA has, so the fenced ids are in L2 before this grid starts.
 const int lsid = A.lsp != nullptr ? __ldcg(A.lsp) : A.ls;
 if (A.rflag != nullptr) { // EL: launched before route_align finished: read its ids only once its last CTA flagged them
  if (threadIdx.x == 0)
   while (ld_acquire(A.rflag) == 0) __nanosleep(32);
  __syncthreads();
 }
 // without PX the ids are pre_expert_norm's local ids, written after its trigger: route only after the wait
 if (A.lsp == nullptr) pdl_wait();
 // ---- routing: RP routes per thread of the first 8 warps (route q * 256 + thread: virtual warp q * 8 + warp)
 int ev[RP], rkv[RP];
 if (warp < BW_WC) {
#pragma unroll
  for (int q = 0; q < RP; ++q) {
   const int r = q * 32 * BW_WC + warp * 32 + lane;
   ev[q] = -1;
   rkv[q] = 0;
   if (r < A.R) {
    const int d = __ldcg(A.ids + r) - lsid;
    if (d >= 0 && d < A.lc) ev[q] = d;
   }
   wc[(q * BW_WC + warp) * 32 + lane] = 0;
  }
 }
 if (threadIdx.x == 0) {
  for (int i = 0; i < S; ++i) {
   mbar_init(&full[i], 1);
   mbar_init(&empty[i], WG_CWARPS);
  }
  for (int i = 0; i < 2; ++i) {
   mbar_init(&xfull[i], 1);
   mbar_init(&xempty[i], WG_CWARPS);
   mbar_init(&s_qfull[i], 1);
   mbar_init(&s_qempty[i], WG_CWARPS + 2); // consumers, signal warp, x warp (XWP)
  }
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
 }
 if (warp < BW_WC) {
  __syncwarp();
#pragma unroll
  for (int q = 0; q < RP; ++q) {
   const unsigned peers = __match_any_sync(0xffffffffu, ev[q]);
   rkv[q] = __popc(peers & ((1u << lane) - 1u));
   if (ev[q] >= 0 && rkv[q] == 0) wc[(q * BW_WC + warp) * 32 + ev[q]] = __popc(peers);
  }
 }
 __syncthreads();
 for (int i = threadIdx.x; i < route_positions(A.R, A.lc); i += blockDim.x) rs.pt16[i] = 0xFFFF;
 int fx_n = 0, fx_hx = 0, fx_lsh = 0; // PX: the first tile's x rows (warp 0, lane = token), issued after the wait
 uint32_t fx_tx = 0;
 if (warp == 0) { // lane = local expert: totals, prefixes, segments, items, class ranks
  int c = 0;
#pragma unroll
  for (int w = 0; w < RP * BW_WC; ++w) {
   const int v = wc[w * 32 + lane];
   wc[w * 32 + lane] = c;
   c += v;
  }
  if (lane >= A.lc) c = 0;
  // items: one per expert unless it has more than 32 routes (only with duplicate experts in a token's top-k): then
  // split evenly in multiples of 8 positions, all in the class of the widest
  const int pad = (c + 7) & ~7, nk = (c + NMAX - 1) / NMAX, n8 = (c + 7) >> 3;
  const int wmax = c <= NMAX ? max(c, 1) : 8 * ((n8 + nk - 1) / nk);
  int ps = pad, is = nk;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
   const int a = __shfl_up_sync(0xffffffffu, ps, d), b = __shfl_up_sync(0xffffffffu, is, d);
   if (lane >= d) {
    ps += a;
    is += b;
   }
  }
  const int seg = ps - pad, io = is - nk;
  const int cl = NC - 1 - min((wmax - 1) / CSZ, NC - 1);
  int before, below;
  class_rank(cl, nk, NC, lane, before, below);
  if (lane < A.lc) {
   rs.cnt[lane] = wmax; // the expert's item width (> MSN: core-matrix activations)
   rs.seg[lane] = seg;
   rs.ioff[lane] = io;
  }
  if (nk == 1) {
   int* it = reinterpret_cast<int*>(rs.items + io);
   it[0] = lane;
   it[1] = seg;
   it[2] = c;
   reinterpret_cast<int*>(rs.items + before)[3] = io;
  } else {
   for (int k = 0; k < nk; ++k) {
    const int p0 = 8 * ((k * n8 + nk - 1) / nk), p1 = min(c, 8 * (((k + 1) * n8 + nk - 1) / nk));
    int* it = reinterpret_cast<int*>(rs.items + io + k);
    it[0] = lane;
    it[1] = seg + p0;
    it[2] = p1 - p0;
    reinterpret_cast<int*>(rs.items + before + k)[3] = io + k;
   }
  }
  if (lane <= NC) s_cit[lane] = below;
  {
   const unsigned wb = __ballot_sync(0xffffffffu, c > 0 && WIDE && wmax > MSN);
   if (lane == 0) s_wide = wb != 0u;
  }
  if (lane == 31) {
   rs.misc[0] = is;
   rs.misc[1] = ps;
  }
  // this CTA's static first w13 tile (as the producer derives it below): its first ring round and activation segment
  // issued from here (the producer's code is cold after the judge's flush)
  {
   const int G = gridDim.x, ni = __shfl_sync(0xffffffffu, is, 31), b7 = __shfl_sync(0xffffffffu, below, NC - 1);
   const int tot1 = WG_UPP1 * ni;
   const int nbk = 0; // NB0 (as the producer's nback)
   const int t0 = (int)blockIdx.x >= G - nbk ? tot1 - 1 - ((int)blockIdx.x - (G - nbk)) : (int)blockIdx.x;
   if (lane == 0) s_first.x = -1;
   fx_n = 0;
   __syncwarp();
   const unsigned own = __ballot_sync(0xffffffffu, t0 < tot1 && nk && before <= (t0 >> 6) && (t0 >> 6) < before + nk);
   if (own) {
    const int e0 = __ffs(own) - 1, c0 = __shfl_sync(0xffffffffu, c, e0), lsh0 = bw_lsh(c0);
    // (wider or split: the producer copies the activations itself)
    const bool xrow = c0 <= MSN && __shfl_sync(0xffffffffu, nk, e0) == 1 && RP == 1; // lane = token
    if (lane == e0 && xrow) fx_tx = (uint32_t)c0 * (256u << lsh0);
    // its activation rows first (lane = token; rows in token order = route order), then the first ring round (the TMA
    // engine serves copies in issue order)
    int hit = 0; // this token's routes to e0 (> 1 only with duplicate experts in its top-k)
    if (xrow && lane * 8 < A.R) {
     const int4 i0 = __ldcg(reinterpret_cast<const int4*>(A.ids) + 2 * lane);
     const int4 i1 = __ldcg(reinterpret_cast<const int4*>(A.ids) + 2 * lane + 1);
     const int g0 = e0 + lsid;
     hit = (i0.x == g0) + (i0.y == g0) + (i0.z == g0) + (i0.w == g0) + (i1.x == g0) + (i1.y == g0) + (i1.z == g0) +
        (i1.w == g0);
    }
    const unsigned hm = __ballot_sync(0xffffffffu, hit > 0);
    int hx = __popc(hm & ((1u << lane) - 1u)); // rows before this token's (positions in route order)
    if (__any_sync(0xffffffffu, hit > 1)) {
     hx = hit;
#pragma unroll
     for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, hx, d);
      if (lane >= d) hx += a;
     }
     hx -= hit;
    }
    fx_n = hit;
    fx_hx = hx;
    fx_lsh = lsh0;
    if (lane == e0) {
     const uint64_t pol = policy_evict_first();
     // IL8: stage s = block s / 2, half s % 2
     const uint8_t* wsrc = A.w13 + (size_t)(lane + A.ls) * WG_UPP1 * NKC * GCH + (size_t)(t0 & 63) * GBLK;
#pragma unroll
     for (int s = 0; s < S; ++s) {
      mbar_expect_tx(&full[s], GST);
      bulk_g2s_pol(smem + s * STAGE, wsrc + (size_t)(s >> 1) * WG_UPP1 * GBLK + (s & 1) * GST, GST, &full[s], pol);
     }
     s_first = make_int4(lane, t0, c, xrow ? 1 : 0);
#pragma unroll 1
     for (int s = S; s < S + BW_TPF; ++s) // the next stages into L2, behind the first round
      asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(wsrc + (size_t)(s >> 1) * WG_UPP1 * IL_BLK + (s & 1) * STAGE), "r"((uint32_t)STAGE) : "memory");
     s_q[0] = t0;
     s_qd[0] = make_int4(io + (t0 >> 6) - before, t0 & 63, -1, 0);
     mbar_arrive(&s_qfull[0]);
    }
   }
  }
 }
 __syncthreads();
 if (BW_PF > 0 && s_first.x >= 0 && warp < BW_WC) { // the first tile's next stages into L2 by the load units
  const uint8_t* src = A.w13 + (size_t)(s_first.x + A.ls) * WG_UPP1 * NKC * WG_CH + (size_t)(s_first.y & 63) * IL_BLK;
  for (int i = threadIdx.x; i < BW_PF * STAGE / 128; i += BW_WC * 32) { // IL8: stage S + i / 72
   const int st = S + i / (STAGE / 128), o = i % (STAGE / 128);
   asm volatile("prefetch.global.L2 [%0];" ::"l"(src + (size_t)(st >> 1) * WG_UPP1 * IL_BLK + (st & 1) * STAGE + o * 128));
  }
 }
 if (warp < BW_WC) {
#pragma unroll
  for (int q = 0; q < RP; ++q) {
   const int r = q * 32 * BW_WC + warp * 32 + lane, e = ev[q];
   if (r < A.R) {
    const int p = e >= 0 ? rs.seg[e] + wc[(q * BW_WC + warp) * 32 + e] + rkv[q] : -1;
    if (e >= 0) rs.pt16[p] = (uint16_t)(WIDE && rs.cnt[e] > MSN ? (r | (e << 10) | 0x8000u) : r);
    if (blockIdx.x == 0) A.pos_out[r] = p;
   }
  }
 }
 __syncthreads();
 if (blockIdx.x == 0 && threadIdx.x == 0) red_release_add(A.pflag, 1);
 pdl_wait(); // (layer: x from the previous kernel)
 if (warp == 0) {
  if (fx_tx) mbar_expect_tx(&xfull[0], fx_tx);
  for (int j = 0; j < fx_n; ++j)
   bulk_g2s(xsm + (fx_hx + j) * ((2 << (fx_lsh + 7)) + 16), A.x + (size_t)lane * KD, 256u << fx_lsh, &xfull[0]);
 }
 constexpr int FS = NC - 1;
 constexpr int PQ = WG_NST / 8 >= S ? 8 : WG_NST / S;
 const int nq = min(s_cit[NC] - s_cit[FS], ((int)gridDim.x + 2 * PQ * WG_UPP2 - 1) / (2 * PQ * WG_UPP2));
 // whole-tile narrow w2 items: all but the last wave of half pieces (cost model: G CTAs, 2 UPP2 halves per item)
 const int nwh = max(0, s_cit[NC] - s_cit[FS] - nq - (1 * (int)gridDim.x + 2 * WG_UPP2 - 1) / (2 * WG_UPP2));
 auto tst = [&](int ph, int c) {
  return ph ? WG_UPP2 * (s_cit[c] + (c > FS ? s_cit[c] - s_cit[FS] + (PQ - 2) * nq - nwh : 0)) : WG_UPP1 * s_cit[c];
 };
 const int total1 = tst(0, NC), total2 = tst(1, NC);
 const int nback = 0; // NB0: no back-first CTAs (the w13 tiles run in the w2 pieces' order)
 const int front_end = total1 - nback;
 const int gfront = (int)gridDim.x - nback;
 const bool back_first = (int)blockIdx.x >= gfront;
 auto decode = [&](int ph, int c, int t, int& ii, int& tile, int& half) {
  const int upp = ph ? WG_UPP2 : WG_UPP1;
  int idx = t - tst(ph, c);
  if (!(ph && c >= FS)) {
   const int k = idx / upp;
   ii = rs.items[s_cit[c] + k].w;
   tile = idx - k * upp;
   half = -1;
   return;
  }
  if (idx < nwh * upp) {
   const int k = idx / upp;
   ii = rs.items[s_cit[c] + k].w;
   tile = idx - k * upp;
   half = -1;
   return;
  }
  idx -= nwh * upp;
  const int nh = (s_cit[NC] - s_cit[FS] - nq - nwh) * 2 * upp;
  if (idx < nh) {
   const int k = idx / (2 * upp), rr = idx - k * 2 * upp;
   ii = rs.items[s_cit[c] + nwh + k].w;
   tile = rr >> 1;
   half = ((rr & 1) * (WG_NST / 2) << 8) | (WG_NST / 2);
  } else {
   idx -= nh;
   const int k = idx / (PQ * upp), rr = idx - k * PQ * upp;
   ii = rs.items[s_cit[c] + (s_cit[NC] - s_cit[FS] - nq) + k].w;
   tile = rr / PQ;
   half = ((rr % PQ) * (WG_NST / PQ) << 8) | (WG_NST / PQ);
  }
 };
 auto cls_of = [&](int ph, int t) {
  int c = 0;
  while (c + 1 < NC && tst(ph, c + 1) <= t) ++c;
  return c;
 };
 // warp-uniform branch for ptxas (vote): the consumer code after the producer / signal warps' return stays provably
 // converged (no BSSY / BRA.DIV around the syncwarps, wgmma descriptors in uniform registers)
 if (__any_sync(0xffffffffu, warp >= WG_CWARPS)) {
  if (warp == WG_CWARPS && lane == 0) {
   const uint64_t pol = policy_evict_first();
   uint64_t pol_x;
   asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
   const int b = blockIdx.x;
   int qk = 0;
   auto push = [&](int v, int ii = 0, int tile = 0, int half = 0) {
    const int sl = qk & 1;
    if (qk >= 2) mbar_wait(&s_qempty[sl], ((qk >> 1) & 1) ^ 1);
    s_q[sl] = v;
    s_qd[sl] = make_int4(ii, tile, half, 0);
    mbar_arrive(&s_qfull[sl]);
    ++qk;
   };
   int rdg = 0, xp = 0;
   bool first = s_first.x >= 0;
   const bool firstx = first && s_first.w != 0; // its first activation segment issued by the routing warp too
   if (first) qk = 1;
   for (int ph = 0; ph < 2; ++ph) {
    const int tot = ph ? total2 : total1;
    int* ctr = A.ctr + ph;
    int t = ph == 0 ? (back_first ? total1 - 1 - (b - gfront) : b) : atomicAdd(ctr, 1);
    while (t < tot) {
     const bool m1 = ph == 0;
     int ii, tile, half;
     if (m1) { // w13 tiles: item rank t / 64 in class order (classes start at whole items)
      ii = rs.items[t >> 6].w;
      tile = t & 63;
      half = -1;
     } else {
      decode(ph, cls_of(ph, t), t, ii, tile, half);
     }
     if (!first) push(t, ii, tile, half);
     int nxt = 0;
     const int upp = m1 ? WG_UPP1 : WG_UPP2;
     const int4 item = rs.items[ii];
     const int cnt = item.z;
     const int wdt = rs.cnt[item.x]; // the expert's item width (class): > MSN = wgmma
     const int lsh = WIDE && wdt > MSN ? 2 : bw_lsh(cnt), nss = 1 << lsh;
     const int rstride = (2 << (lsh + 7)) + 16;
     const int sl0 = half >= 0 ? half >> 8 : 0, sl1 = half >= 0 ? sl0 + (half & 255) : WG_NST;
     // IL8: as above
     const size_t wblk = (size_t)upp * GBLK;
     const uint8_t* wsrc = (m1 ? A.w13 : A.w2) + (size_t)(item.x + A.ls) * upp * NKC * GCH + (size_t)tile * GBLK +
                (size_t)(sl0 >> 1) * wblk;
     bool wait_dep = !m1 || (WIDE && wdt > MSN);
     const int nr = (sl1 - sl0) / S;
     for (int rr = 0; rr < nr; ++rr, ++rdg) {
      const uint32_t par = (rdg & 1) ^ 1;
      if (rr == nr - 1) nxt = (m1 ? (int)gridDim.x : 0) + atomicAdd(ctr, 1);
      const int st0 = rr * S;
#pragma unroll
      for (int s = 0; s < S; ++s) {
       if (!first) {
        if (rdg > 0) mbar_wait(&empty[s], par);
        mbar_expect_tx(&full[s], GST);
        bulk_g2s_pol(smem + s * STAGE, wsrc + (s & 1) * GST, GST, &full[s], pol);
       }
       if (s & 1) wsrc += wblk;
       // (XWP: the activation copies are the x warp's)
      }
      first = false;
     }
     t = nxt;
    }
    push(-1);
   }
  } else if (warp == WG_CWARPS + 1) {
   int qk = 0, n = 0;
   for (int ph = 0; ph < 2; ++ph) {
    while (true) {
     mbar_wait(&s_qfull[qk & 1], (qk >> 1) & 1);
     const int t = s_q[qk & 1];
     const int qii = s_qd[qk & 1].x;
     __syncwarp();
     if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);
     ++qk;
     if (t < 0) break;
     if (ph == 0) {
      if (n & 1) asm volatile("bar.sync 3, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
      else asm volatile("bar.sync 2, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
      if (lane == 0) red_release_add(A.done + qii, WG_CWARPS);
      ++n;
     }
    }
   }
  } else if (warp == WG_CWARPS + 2) { // XWP: the activation copies, item by item from the consumers' queue
   uint64_t pol_x;
   asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol_x));
   int qk = 0, xp = 0;
   bool firstx = s_first.x >= 0 && s_first.w != 0; // the routing warp issued the first tile's first segment
   for (int ph = 0; ph < 2; ++ph) {
    const bool m1 = ph == 0;
    while (true) {
     mbar_wait(&s_qfull[qk & 1], (qk >> 1) & 1);
     const int t = s_q[qk & 1];
     const int4 qd = s_qd[qk & 1];
     __syncwarp();
     if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);
     ++qk;
     if (t < 0) break;
     const int ii = qd.x, half = qd.z;
     const int4 item = rs.items[ii];
     const int cnt = item.z;
     const int wdt = rs.cnt[item.x]; // the expert's item width (class): > MSN = wgmma
     const int lsh = WIDE && wdt > MSN ? 2 : bw_lsh(cnt), nss = 1 << lsh;
     const int rstride = (2 << (lsh + 7)) + 16;
     const int sl0 = half >= 0 ? half >> 8 : 0, sl1 = half >= 0 ? sl0 + (half & 255) : WG_NST;
     bool wait_dep = !m1 || (WIDE && wdt > MSN);
     for (int st0 = 0; st0 < sl1 - sl0; st0 += S) {
      if (firstx) { // (only the very first item's first segment)
       firstx = false;
       ++xp;
       continue;
      }
      if (wdt <= MSN && (st0 & (nss - 1)) != 0) continue; // narrow: one copy set per segment
      if (wait_dep) {
       if (lane == 0) {
        if (m1) { // (wide items only) the rows scattered into the core-matrix input
         while (ld_acquire(A.ctr + 2 + ii) < cnt) __nanosleep(32);
        } else {
         while (ld_acquire(A.done + ii) < WG_UPP1 * WG_CWARPS) __nanosleep(64);
        }
       }
       __syncwarp();
       asm volatile("fence.proxy.async.global;" ::: "memory");
       wait_dep = false;
      }
      const int sl = xp & 1;
      if (xp >= 2) mbar_wait(&xempty[sl], ((xp >> 1) & 1) ^ 1);
      if (WIDE && wdt > MSN) { // one round of per-stage core-matrix blocks (n8 x 2048 B), one lane per stage
       const uint32_t xb = (uint32_t)((wdt + 7) >> 3) * 2048u;
       if (lane == 0) mbar_expect_tx(&xfull[sl], S * xb);
       __syncwarp();
       const uint8_t* xsrc = reinterpret_cast<const uint8_t*>(m1 ? A.xs : A.inter2) +
                  (size_t)(item.y >> 3) * 2048 + (size_t)(sl0 + st0) * A.rp8 * 2048;
       if (lane < S)
        bulk_g2s_pol(xsm + sl * BW_XSLOT + lane * ((xb == 2u * 2048u) ? xb : (uint32_t)(BW_NMAX / 8 * 2048)), xsrc + (size_t)lane * A.rp8 * 2048, xb, &xfull[sl], pol_x);
      } else { // the segment's rows, one lane per row
       const int nseg = min(nss, sl1 - sl0 - st0);
       const uint32_t rb = (uint32_t)nseg * 256;
       if (lane == 0) mbar_expect_tx(&xfull[sl], rb * cnt);
       __syncwarp();
       uint8_t* dst = xsm + sl * BW_XSLOT;
       const int k0 = (sl0 + st0) * 128;
       if (lane < cnt) {
        const __nv_bfloat16* src = m1 ? A.x + (size_t)((rs.pt16[item.y + lane] >> 3)) * KD + k0
                       : A.inter + (size_t)(item.y + lane) * KD + k0;
        bulk_g2s_pol(dst + lane * rstride, src, rb, &xfull[sl], pol_x);
       }
      }
      ++xp;
     }
    }
   }
  }
  return;
 }
 pdl_wait();
 pdl_trigger();
 if (WIDE && s_wide) { // rows of the items wider than MSN: position p by CTA p % G into xs (cm_off), counted per item
  const int ct = threadIdx.x, pend = rs.misc[1];
  for (int p = blockIdx.x; p < pend; p += gridDim.x) {
   const int rr = rs.pt16[p];
   if ((rr & 0x8000) == 0 || rr == 0xFFFF) continue;
   const int ee = (rr >> 10) & 31;
   const __nv_bfloat16* xr = A.x + (size_t)((rr & 0x3FF) >> 3) * KD;
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    const int q = ct + h * WG_CWARPS * 32;
    const int c = q >> 3, r8 = q & 7, j = r8 >> 1, kh = r8 & 1;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(xr + c * 64 + 4 * j + 2 * kh);
    uint4 row;
    row.x = __ldg(src);
    row.y = __ldg(src + 8);
    row.z = __ldg(src + 16);
    row.w = __ldg(src + 24);
    const size_t off = ((size_t)((c >> 1) * A.rp8 + (p >> 3)) * 2048 + (c & 1) * 1024 + r8 * 128 + (p & 7) * 16) >> 1;
    *reinterpret_cast<uint4*>(A.xsw + off) = row;
   }
   bar_sync(1, WG_CWARPS * 32);
   if (threadIdx.x == 0) { // the item holding position p (an expert's items are consecutive)
    int k = rs.ioff[ee];
    while (p >= rs.items[k].y + rs.items[k].z) ++k;
    red_release_add(A.ctr + 2 + k, 1);
   }
  }
 }
 const uint32_t xs0 = smem_u32(xsm);
 int rdc = 0, xsq = 0, qk = 0;
 float acc[NMAX / 2];
 const int m = warp;
#pragma unroll 1
 for (int ph = 0; ph < 2; ++ph) {
  const bool m1 = ph == 0;
#pragma unroll 1
  while (true) {
   mbar_wait(&s_qfull[qk & 1], (qk >> 1) & 1);
   const int t = s_q[qk & 1];
   const int4 qd = s_qd[qk & 1];
   __syncwarp();
   if (lane == 0) mbar_arrive(&s_qempty[qk & 1]);
   ++qk;
   if (t < 0) break;
   const int4 item = rs.items[qd.x];
   // the item's class from its width (as the routing ranked it)
   const int c = NC - 1 - min((rs.cnt[item.x] - 1) / CSZ, NC - 1);
   const int nst = qd.z >= 0 ? (qd.z & 255) : WG_NST;
   const bool split = c >= FS && (m1 ? ((t >> 6) >= s_cit[FS] + nwh) : (qd.z >= 0));
   if (c == NC - 1)
    bw_tile<8, MSN, NMAX / 2, SC>(smem, xs0, full, empty, xfull, xempty, m, lane, m1, qd.y, item.x + A.ls, item.y, item.z, A, acc, nst,
         split, rdc, xsq);
   else if (c == NC - 2)
    bw_tile<16, MSN, NMAX / 2, SC>(smem, xs0, full, empty, xfull, xempty, m, lane, m1, qd.y, item.x + A.ls, item.y, item.z, A, acc, nst,
          split, rdc, xsq);
   else if constexpr (MAXW > 16)
    bw_tile<32, MSN, NMAX / 2, SC>(smem, xs0, full, empty, xfull, xempty, m, lane, m1, qd.y, item.x + A.ls, item.y, item.z, A, acc, nst,
          split, rdc, xsq);
   if (m1) {
    if (!(qk & 1)) asm volatile("bar.arrive 3, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
    else asm volatile("bar.arrive 2, %0;" ::"n"(WG_CWARPS * 32 + 32) : "memory");
   }
  }
 }
}
} // namespace okc
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <map>
template <typename... KArgs, typename... Args>
static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args... args) {
 cudaLaunchConfig_t cfg = {};
 cfg.gridDim = grid;
 cfg.blockDim = block;
 cfg.dynamicSmemBytes = smem;
 cfg.stream = st;
 cudaLaunchAttribute attr[1];
 attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
 attr[0].val.programmaticStreamSerializationAllowed = 1;
 cfg.attrs = attr;
 cfg.numAttrs = 1;
 cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}
static int num_sms() {
 static int n = 0;
 if (!n) {
  int dev;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
 }
 return n;
}
// Co-resident CTAs per SM of a kernel at a dynamic smem size (the persistent grids wait on each other's CTAs, so the
// grid is exactly the co-resident count). The smem limit is raised to the largest size ever requested, never lowered.
template <typename K>
static int resident(K kern, int threads, int smem) {
 static std::map<std::pair<const void*, int>, int> cache;
 static std::map<const void*, int> limit;
 const void* kp = reinterpret_cast<const void*>(kern);
 auto lim = limit.find(kp);
 if (lim == limit.end() || lim->second < smem) {
  TORCH_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem) == cudaSuccess,
        "smem ", smem, " too large");
  limit[kp] = smem;
 }
 auto key = std::make_pair(kp, smem);
 auto it = cache.find(key);
 if (it != cache.end()) return it->second;
 int r = 0;
 cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r, kern, threads, smem);
 TORCH_CHECK(r >= 1, "kernel does not fit on an SM (smem ", smem, ")");
 cache[key] = r;
 return r;
}
template <bool GATHER, int MT, int NT, int S, int KPS, bool DY = false>
static void launch_gemm(const okc::GemmArgs& a, cudaStream_t st) {
 const int smem = GATHER ? okc::gemm_smem_bytes<MT, NT, S, KPS>(a.R, a.lc, a.chunk)
             : okc::gemm_smem_bytes_ep<MT, NT, S, KPS>(a.R, a.lc, a.chunk);
 auto kern = okc::moe_gemm<GATHER, MT, NT, S, KPS, DY>;
 const int nth = GATHER ? 160 : 224;
 int r = resident(kern, nth, smem);
 // one token (<= 8 routes, ~3 experts): 2 CTAs per SM (fewer, longer CTAs: 1.8% faster at 1 token, 1.6% slower at 2)
 if (!GATHER && S == 3) r = std::min(r, 3); // R3S3: 3 CTAs per SM (the r3 kernel) with the 3-stage ring
 if (!GATHER && a.R <= 16) r = std::min(r, 2); // (R <= 16 = 1..2 tokens, which P1F / P2F run; kept for P1L / P2F off)
 // direct rows at 2 CTAs/SM (<= 2 tokens): one SM per token runs one CTA fewer, so the token's finalize CTA (<= 96
 // registers, beside one CTA's 6 warps x 64) is resident before the GEMM ends and its pre-wait part is off the tail
 const int grid = GATHER ? r * num_sms() : r * num_sms() - (a.R + a.topk - 1) / a.topk;
 if constexpr (!GATHER) {
  if (r == 3) {
   auto k3 = okc::moe_gemm_r3<MT, NT, S, KPS, DY>;
   if (resident(k3, nth, smem) >= 3) {
    launch_pdl(k3, dim3(grid), dim3(nth), smem, st, a);
    return;
   }
  }
 }
 launch_pdl(kern, dim3(grid), dim3(nth), smem, st, a);
}
// Both mma.sync expert GEMMs (moe_gemm). gather: copy the routed x rows into 8-row blocks first (xg); gcnt, done:
// zeroed step counters (moe_finalize re-zeroes them).
void moe_gemm(int64_t gather, int64_t mt, int64_t stages, torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2,
       torch::Tensor gs2, torch::Tensor ids, int64_t ls, int64_t lc, torch::Tensor x, torch::Tensor xg,
       torch::Tensor inter, torch::Tensor y, torch::Tensor gcnt, torch::Tensor done, torch::Tensor pos, torch::Tensor lsp) {
 okc::GemmArgs a = {};
 a.lsp = lsp.numel() ? lsp.data_ptr<int>() : nullptr;
 a.pos_out = pos.data_ptr<int>();
 a.w13 = w13.data_ptr<uint8_t>();
 a.w2 = w2.data_ptr<uint8_t>();
 a.gs13 = gs13.data_ptr<float>();
 a.gs2 = gs2.data_ptr<float>();
 a.ids = ids.data_ptr<int>();
 a.xh = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
 a.xg = reinterpret_cast<__nv_bfloat16*>(xg.data_ptr());
 a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
 a.y = y.data_ptr<float>();
 a.gcnt = gcnt.data_ptr<int>();
 a.done = done.data_ptr<int>();
 a.R = ids.numel();
 a.topk = ids.size(1);
 a.ls = ls;
 a.lc = lc;
 a.chunk = 8;
 TORCH_CHECK(done.numel() >= a.R / a.chunk + lc + 1, "done buffer too small");
 auto st = c10::cuda::getCurrentCUDAStream();
 // DY2 (dynamic unit claims) above 32 routes (5-8 tokens): at 2-4 tokens static units are balanced, claims cost ~1%
 if (!gather && mt == 2 && stages == 4) return a.R > 32 ? launch_gemm<false, 2, 1, 4, 2, true>(a, st) : launch_gemm<false, 2, 1, 4, 2>(a, st);
 if (!gather && mt == 2 && stages == 3) return a.R > 32 ? launch_gemm<false, 2, 1, 3, 2, true>(a, st) : launch_gemm<false, 2, 1, 3, 2>(a, st);
 TORCH_CHECK(false, "bad moe_gemm config");
}
// P1L: both 1-token expert GEMMs in one launch, pre-expert norm folded in (x: the FP32 pooler row, w1: its BF16 weight),
// FP32 y rows at route_align's positions (no finalize); done: per-item w13 counters (zeroed by route_align). One CTA
// per SM of 3 lane groups = the 3-CTA/SM schedule (2: the w13 units consume ~19% slower; 4: one w13 round, no
// overlap) without a co-residency assumption.
void moe_gemm_pf1(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ids, int64_t lc,
         torch::Tensor x, torch::Tensor inter, torch::Tensor y, torch::Tensor done, torch::Tensor lsp, torch::Tensor w1,
         double eps, torch::Tensor pos) {
 okc::GemmArgs a = {};
 a.lsp = lsp.data_ptr<int>();
 a.pos_out = nullptr;
 a.w13 = w13.data_ptr<uint8_t>();
 a.w2 = w2.data_ptr<uint8_t>();
 a.gs13 = gs13.data_ptr<float>();
 a.gs2 = gs2.data_ptr<float>();
 a.ids = ids.data_ptr<int>();
 a.xh = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); // (1 token: the FP32 pooler row; 2: bf16 x rows)
 a.xg = reinterpret_cast<__nv_bfloat16*>(w1.data_ptr());
 a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
 a.y = y.data_ptr<float>();
 a.done = done.data_ptr<int>();
 a.R = ids.numel();
 a.topk = ids.size(1);
 a.ls = 0;
 a.lc = lc;
 a.chunk = 8;
 const bool two = a.R == 2 * a.topk;
 TORCH_CHECK((a.R == a.topk || two) && a.lc <= 32 && done.numel() >= 1 * a.R && std::abs(eps - 1e-5) < 1e-12, "moe_gemm_pf1"); // (items <= routes)
 TORCH_CHECK(!two || (x.scalar_type() == at::kBFloat16 && x.numel() == 2 * 4096), "moe_gemm_pf1: 2-token x rows");
 if (two) { TORCH_CHECK(pos.numel() == a.R, "moe_gemm_pf1: pos"); a.pos_out = pos.data_ptr<int>(); } // (P1F routing order)
 const int smem = okc::p1f_smem_bytes(a.R, a.lc, a.chunk);
 auto kern = two ? okc::moe_gemm_2t : okc::moe_gemm_1t;
 resident(kern, 576, smem); // (one CTA per SM: every CTA lands, whatever the SMs' configurations)
 const int grid = num_sms();
 launch_pdl(kern, dim3(grid), dim3(576), smem, c10::cuda::getCurrentCUDAStream(), a);
}
// dz: counters to re-zero for the next step (the GEMM launch's)
void moe_finalize(torch::Tensor y, torch::Tensor ids, int64_t ls, int64_t lc, torch::Tensor pos, int64_t pos_mode,
         torch::Tensor topk_w, torch::Tensor pw, double eps, torch::Tensor out, torch::Tensor gcnt,
         torch::Tensor dz, int64_t res) {
 auto st = c10::cuda::getCurrentCUDAStream();
 const int T = out.size(0);
 const int early = (res & 16) ? 1 : 0; // S4E: the cluster finalize triggers at entry
 res &= 15;
 TORCH_CHECK(pos_mode == 3 || ids.numel() <= 8 * 512, "token_positions handles at most 4096 routes");
 if (res >= 4 && res <= 6) { // after moe_bws: clusters of SPL = 2 or 8 CTAs per token
  const int SPL = 1 << (res - 3);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(T * SPL);
  cfg.blockDim = dim3(512 / SPL);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute attr[2];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  attr[1].id = cudaLaunchAttributeClusterDimension;
  attr[1].val.clusterDim.x = SPL;
  attr[1].val.clusterDim.y = 1;
  attr[1].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 2;
  TORCH_CHECK(SPL == 8 || SPL == 4 || SPL == 2, "moe_finalize_cl: SPL 8, 4 or 2");
  auto kern = SPL == 8 ? okc::moe_finalize_cl<8> : SPL == 4 ? okc::moe_finalize_cl<4> : okc::moe_finalize_cl<2>;
  cudaLaunchKernelEx(&cfg, kern, (const float*)y.data_ptr<float>(), (int)ids.numel(),
           (const int*)pos.data_ptr<int>(), (const float*)topk_w.data_ptr<float>(),
           (const __nv_bfloat16*)reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()), (float)eps,
           (int)topk_w.size(1), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
           gcnt.numel() ? gcnt.data_ptr<int>() : (int*)nullptr,
           dz.numel() ? dz.data_ptr<int>() : (int*)nullptr, (int)dz.numel(), early);
  return;
 }
 if (res == 2) {
  launch_pdl(okc::moe_finalize_c, dim3(T), dim3(512), 0, st, (const float*)y.data_ptr<float>(),
       (const int*)ids.data_ptr<int>(), (int)ids.numel(), (int)ls, (int)lc,
       pos_mode == 3 ? (const int*)pos.data_ptr<int>() : (const int*)nullptr, (const float*)topk_w.data_ptr<float>(),
       (const __nv_bfloat16*)reinterpret_cast<const __nv_bfloat16*>(pw.data_ptr()), (float)eps, (int)topk_w.size(1),
       reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), gcnt.numel() ? gcnt.data_ptr<int>() : (int*)nullptr,
       dz.numel() ? dz.data_ptr<int>() : (int*)nullptr, (int)dz.numel());
  return;
 }
 TORCH_CHECK(false, "moe_finalize: unknown mode ", res);
}
// The gather-free expert GEMMs (moe_bws): IL8 banks, row-major x; done, gcnt: zeroed step counters; pos: route -> position.
void moe_bws(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ids,
      int64_t ls, int64_t lc, int64_t rp8, torch::Tensor x, torch::Tensor xs, torch::Tensor inter,
      torch::Tensor inter2, torch::Tensor y, torch::Tensor done, torch::Tensor gcnt, torch::Tensor pos,
      torch::Tensor lsp, torch::Tensor rflag) {
 okc::WgArgs a;
 a.lsp = lsp.numel() ? lsp.data_ptr<int>() : nullptr;
 a.rflag = rflag.numel() ? rflag.data_ptr<int>() : nullptr;
 a.inter2 = reinterpret_cast<__nv_bfloat16*>(inter2.data_ptr());
 a.pos_out = pos.data_ptr<int>();
 a.pflag = gcnt.data_ptr<int>() + 3;
 a.w13 = w13.data_ptr<uint8_t>();
 a.gs13 = gs13.data_ptr<float>();
 a.w2 = w2.data_ptr<uint8_t>();
 a.gs2 = gs2.data_ptr<float>();
 a.ids = ids.data_ptr<int>();
 a.xs = reinterpret_cast<const __nv_bfloat16*>(xs.data_ptr());
 a.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());
 a.y = y.data_ptr<float>();
 a.done = done.data_ptr<int>();
 a.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
 a.xsw = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr());
 a.gcnt = gcnt.data_ptr<int>();
 a.R = ids.numel();
 a.topk = ids.size(1);
 const int maxw = a.R <= 16 * a.topk ? 16 : okc::BW_NMAX;
 a.ctr = a.done + (a.R / maxw + lc + 1);
 a.ls = ls;
 a.lc = lc;
 a.rp8 = rp8;
 a.gmin = num_sms();
 TORCH_CHECK(a.R <= 64 * okc::BW_WC && lc <= 32 && a.topk == 8 && (reinterpret_cast<uintptr_t>(a.ids) & 15) == 0, "moe_bws: at most 64 tokens of top-8 routes, 32 local experts, 16-byte aligned ids");
 TORCH_CHECK(done.numel() >= 2 * (a.R / maxw) + 2 * lc + 4, "done buffer too small");
 const int smem = okc::bw_smem_bytes(a.R, a.lc, maxw);
 // routes per routing thread; <= 16 tokens (R <= 16 x topk): no item wider than 16 routes
 auto kern = a.R <= 16 * a.topk ? okc::moe_bws<1, 16> : a.R <= 32 * okc::BW_WC ? okc::moe_bws<1> : okc::moe_bws<2>;
 const int r = resident(kern, 352, smem);
 launch_pdl(kern, dim3(r * num_sms()), dim3(352), smem, c10::cuda::getCurrentCUDAStream(), a);
}
"""
_PEER_CPP_SRC = r"""#include <torch/extension.h>
void moe_gemm(int64_t gather, int64_t mt, int64_t stages, torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2,
       torch::Tensor gs2, torch::Tensor ids, int64_t ls, int64_t lc, torch::Tensor x, torch::Tensor xg,
       torch::Tensor inter, torch::Tensor y, torch::Tensor gcnt, torch::Tensor done, torch::Tensor pos, torch::Tensor lsp);
void moe_finalize(torch::Tensor y, torch::Tensor ids, int64_t ls, int64_t lc, torch::Tensor pos, int64_t pos_mode,
         torch::Tensor topk_w, torch::Tensor pw, double eps, torch::Tensor out, torch::Tensor gcnt,
         torch::Tensor dz, int64_t res);
void moe_gemm_pf1(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ids, int64_t lc,
         torch::Tensor x, torch::Tensor inter, torch::Tensor y, torch::Tensor done, torch::Tensor lsp, torch::Tensor w1,
         double eps, torch::Tensor pos);
void moe_bws(torch::Tensor w13, torch::Tensor gs13, torch::Tensor w2, torch::Tensor gs2, torch::Tensor ids,
      int64_t ls, int64_t lc, int64_t rp8, torch::Tensor x, torch::Tensor xs, torch::Tensor inter,
      torch::Tensor inter2, torch::Tensor y, torch::Tensor done, torch::Tensor gcnt, torch::Tensor pos,
      torch::Tensor lsp, torch::Tensor rflag);
"""
_PEXT = None

def _pext():
 global _PEXT
 if _PEXT is None:
  _PEXT = load_inline("okc_muse_layer_v115_pvv115rs_vd2_stkf_u14b_xw_fcl_s4e_nb0_d24_t16_xwp_t16mw_u168np_p1l3f_s2r8_pfe_r3s3_r3pw6_p2f_sc6_red1_sld_d20_els3s_pda3_b20wpf", _PEER_CPP_SRC, cuda_sources=_PEER_CUDA_SRC,
        functions=["moe_gemm", "moe_finalize", "moe_bws", "moe_gemm_pf1"],
        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"],
        verbose=False)
 return _PEXT
_PLACE = [(15, 8, 7, 6), (31, 24, 23, 22), (18, 11, 10, 9), (2, 27, 26, 25),
   (21, 14, 13, 12), (5, 30, 29, 28), (3, 1, 0, 4), (19, 17, 16, 20)]

def _ppack(w, sf, perm, mt):
 n = w.shape[0]
 u = n // (16 * mt)
 w = w[perm]
 codes = torch.stack((w & 0xF, w >> 4), -1).reshape(n, D_EXPERT).to(torch.int32)
 # row = (u, m, rh, g); column = (c, t, j, kh, e): physical column c*64 + 16t + 4j + 2kh + e
 c = codes.view(u, mt, 2, 8, 64, 4, 4, 2, 2)
 q = torch.zeros((u, mt, 8, 64, 4, 4), dtype=torch.int32, device=w.device) # [u][m][g][c][t][j]
 for rh in range(2):
  for kh in range(2):
   for e in range(2):
    code = c[:, :, rh, :, :, :, :, kh, e]
    sb, b2, b1, b0 = _PLACE[2 * (rh + 2 * kh) + e]
    q |= ((code >> 3) & 1) << sb
    q |= ((code >> 2) & 1) << b2
    q |= ((code >> 1) & 1) << b1
    q |= (code & 1) << b0
 cw = q.permute(0, 3, 1, 2, 4, 5).contiguous().view(torch.uint8).view(u, 64, mt * 512) # [u][c][m][g][t][j]
 s8 = sf.view(torch.uint8)[perm].view(u, mt, 2, 8, 64, 4) # [u][m][rh][g][c][t]
 cs = s8.permute(0, 4, 3, 5, 1, 2).contiguous().view(u, 64, mt * 64) # [u][c][g][t][m][rh]
 return torch.cat((cw, cs), dim=-1).contiguous()

def _sc6_2(b):
 """SC6 (mt 2): a stage = 8 chunks' codes, then per warp kq (chunks kq, kq + 4) its lanes' words P, then 16-bit H: 6-bit
 scale fields of row g (lo) / g + 8 (hi) at stream bits 0, 6, 12, 18; P = lo[:16] | hi[:16] << 16, H = lo[16:] | hi[16:] << 8."""
 u = b.shape[0]
 x = b.view(u, 8, 8, 1152)
 f = (x[..., 1024:].reshape(u, 8, 8, 32, 2, 2).to(torch.int64) & 63) # [u][stage][chunk][lane][m][rh]
 f = torch.stack((f[:, :, :4], f[:, :, 4:]), 3) # [u][stage][kq][j2][lane][m][rh]
 sh = torch.tensor([[0, 6], [12, 18]], dtype=torch.int64, device=b.device).view(2, 1, 2)
 lo, hi = (f[..., 0] << sh).sum((3, 5)), (f[..., 1] << sh).sum((3, 5)) # [u][stage][kq][lane]
 p = (lo & 0xFFFF) | ((hi & 0xFFFF) << 16)
 h = ((lo >> 16) & 0xFF) | (((hi >> 16) & 0xFF) << 8)
 pb = torch.stack([(p >> (8 * i)) & 255 for i in range(4)], -1).view(u, 8, 4, 128)
 hb = torch.stack([(h >> (8 * i)) & 255 for i in range(2)], -1).view(u, 8, 4, 64)
 reg = torch.cat((pb, hb), -1).to(torch.uint8).view(u, 8, 768)
 return torch.cat((x[..., :1024].reshape(u, 8, 8192), reg), -1)

def _sc6_8(b):
 """SC6 (mt 8): per chunk the codes, then per lane 3 words k = lo[16k:16k+16] | hi[16k:16k+16] << 16 (tile m at 6 m)."""
 u = b.shape[0]
 f = (b[..., 4096:].reshape(u, 64, 32, 8, 2).to(torch.int64) & 63) # [u][chunk][lane][m][rh]
 sh = 6 * torch.arange(8, dtype=torch.int64, device=b.device)
 lo, hi = (f[..., 0] << sh).sum(-1), (f[..., 1] << sh).sum(-1)
 w = torch.stack([((lo >> (16 * k)) & 0xFFFF) | (((hi >> (16 * k)) & 0xFFFF) << 16) for k in range(3)], -1)
 wb = torch.stack([(w >> (8 * i)) & 255 for i in range(4)], -1).to(torch.uint8).view(u, 64, 384)
 return torch.cat((b[..., :4096], wb), -1)

def _ppack_bank2(weights):
 """The peer's mt=2 bank in its IL2b stage-interleaved layout."""
 mt = 2
 w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
 dev = w13.device
 e_all, n13 = w13.shape[0], w13.shape[1]
 inter = n13 // 2
 uu = torch.arange(n13 // (16 * mt), device=dev)[:, None, None]
 mm = torch.arange(mt, device=dev)[None, :, None]
 rr = torch.arange(16, device=dev)[None, None, :]
 feat = uu * 8 * mt + mm * 8 + (rr % 8)
 perm1 = torch.where(rr < 8, feat, inter + feat).reshape(-1)
 perm2 = torch.arange(w2.shape[1], device=dev)
 p13 = torch.empty((e_all, n13 // (16 * mt), 8, 8960), dtype=torch.uint8, device=dev)
 p2 = torch.empty((e_all, w2.shape[1] // (16 * mt), 8, 8960), dtype=torch.uint8, device=dev)
 for e in range(e_all):
  p13[e] = _sc6_2(_ppack(w13[e], w13_sf[e], perm1, mt))
  p2[e] = _sc6_2(_ppack(w2[e], w2_sf[e], perm2, mt))
 res = {}
 for k, b in (("w13", p13), ("w2", p2)):
  e, u = b.shape[0], b.shape[1]
  res[k] = b.view(e, u, 8, -1).transpose(1, 2).contiguous()
 return res

def _ppack_bank8(weights):
 """The peer's mt=8 bank (moe_bws) in its IL8 stage-interleaved layout."""
 mt = 8
 w13, w13_sf, w2, w2_sf = weights["w13"], weights["w13_sf"], weights["w2"], weights["w2_sf"]
 dev = w13.device
 e_all, n13 = w13.shape[0], w13.shape[1]
 inter = n13 // 2
 uu = torch.arange(n13 // (16 * mt), device=dev)[:, None, None]
 mm = torch.arange(mt, device=dev)[None, :, None]
 rr = torch.arange(16, device=dev)[None, None, :]
 feat = uu * 8 * mt + mm * 8 + (rr % 8)
 perm1 = torch.where(rr < 8, feat, inter + feat).reshape(-1)
 perm2 = torch.arange(w2.shape[1], device=dev)
 p13 = torch.empty((e_all, n13 // (16 * mt), 64, mt * 576), dtype=torch.uint8, device=dev)
 p2 = torch.empty((e_all, w2.shape[1] // (16 * mt), 64, mt * 576), dtype=torch.uint8, device=dev)
 c13 = torch.empty((e_all, n13 // (16 * mt), 64, 4480), dtype=torch.uint8, device=dev) # SC6 (<= 16 tokens)
 c2 = torch.empty((e_all, w2.shape[1] // (16 * mt), 64, 4480), dtype=torch.uint8, device=dev)
 for e in range(e_all):
  p13[e] = _ppack(w13[e], w13_sf[e], perm1, mt)
  p2[e] = _ppack(w2[e], w2_sf[e], perm2, mt)
  c13[e], c2[e] = _sc6_8(p13[e]), _sc6_8(p2[e])
 res = {}
 for k, b in (("w13_8", p13), ("w2_8", p2), ("w13_8c", c13), ("w2_8c", c2)):
  e, u = b.shape[0], b.shape[1]
  res[k] = b.view(e, u, 16, -1).transpose(1, 2).contiguous()
 return res
# The peer path for P8_MIN..P8_MAX tokens (one launch for both expert GEMMs: the w2 units wait on per-item w13 counters)
P8_MIN, P8_MAX = 3, 64 # (64: moe_bws tags a route in 10 bits, assert below; from 65 tokens moe4 with the one-wave route_norm_cap, RTN_MIN_TOKENS)
PRA = True # pre-expert norm in route_align's launch at 3..8 tokens (router-early r3 path)
PRA9 = True # ... and at 9..64 tokens (moe_bws rows): moe_bws then waits on route_align alone (one kernel boundary fewer)
assert P8_MAX * TOP_K <= 1023 # moe_bws tags a wide route's index in 10 bits (pt16)

def _p8(tokens, state):
 return P8_MIN <= tokens <= P8_MAX and state["pv_ok"]

# R3S3: the r3 path's weight ring (3 stages per CTA, 3 CTAs per SM: 9 stages in flight per SM beat 12 (S = 4) and 6 (S = 2))
R3S_STAGES = 3

def _experts_p8(pr, topk_weights, pos, eoff, state, et, gids=None, lsp=None, xpra=None):
 """pre_expert_norm (row-major bf16 x + local expert ids), the peer's moe_gemm and moe_finalize: bf16 [T, 4096]."""
 ext, pext, pv = _ext(), _pext(), state["pv"]
 tokens = pr.shape[0]
 dev = pr.device
 r = tokens * TOP_K
 pp = r + 7 * LOCAL_EXPERTS + 8
 rp8 = (pp + 7) // 8
 x = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev) if xpra is None else xpra
 px_bws = tokens > 8 and gids is not None and pos.numel() == 0
 lids = None if px_bws else torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
 if xpra is None: # (PRA: route_align wrote x; the r3 path with route_align's ids reads no lids)
  ext.pre_expert_norm(pr, state["pre_expert_w1p"], RMS_EPS, pos, x, -3, eoff, state["no_rope"] if px_bws else lids.view(torch.float32), et)
 inter = torch.empty((rp8 * 8 * D_EXPERT,), dtype=torch.bfloat16, device=dev)
 y = torch.empty((pp * D_EXPERT,), dtype=torch.float32, device=dev)
 o = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
 done = pv["done"][:r // 8 + LOCAL_EXPERTS + 1]
 ppos = torch.empty((r,), dtype=torch.int32, device=dev)
 if tokens > 8: # moe_bws (wgmma / mma.sync items of whole experts, gather-free) + the cluster finalize
  done = pv["done"][:max(r // 8 + LOCAL_EXPERTS + 1, 2 * (r // (16 if r <= 128 else 32)) + 2 * LOCAL_EXPERTS + 4)]
  xs, inter2 = torch.empty_like(inter), torch.empty_like(inter)
  px = gids is not None
  c8 = "c" if tokens <= 16 else "" # SC6 banks for moe_bws<., 16>
  pext.moe_bws(pv["w13_8" + c8], state["moe"]["w13_gs"], pv["w2_8" + c8], state["moe"]["w2_gs"], gids if px else lids, 0,
      LOCAL_EXPERTS, rp8, x, xs, inter, inter2, y, done, pv["gcnt"], ppos, lsp if px else pv["none"],
      state["route_counter"][1:] if (px and et) else pv["none"])
  pext.moe_finalize(y, gids if px_bws else lids, 0, LOCAL_EXPERTS, ppos, 3, topk_weights, state["post_expert_wbf"], POST_NORM_EPS, o,
       pv["gcnt"], done, 2 if tokens > state["num_sms"] else (6 if 8 * tokens <= state["num_sms"] else 5) | 16) # S4E: SPL 4 (8 while T x 8 CTAs fit the SMs), entry trigger
  return o
 stages = 3 if tokens <= 1 else R3S_STAGES
 # PX (4 stages): with route_align's global ids (et), the routing and the first weight stages before the wait
 px = gids is not None and et and stages in (3, 4)
 if px and REP: # REP: the per-CTA replicas of the ids and local_start written by route_align
  rp_ = state["ids_rep"]
  pext.moe_gemm(0, 2, stages, pv["w13"], state["moe"]["w13_gs"], pv["w2"], state["moe"]["w2_gs"], rp_[:tokens * TOP_K].view(tokens, TOP_K), 0,
      LOCAL_EXPERTS, x, pv["none"], inter, y, pv["gcnt"], done, ppos, rp_[64:65])
 else:
  pext.moe_gemm(0, 2, stages, pv["w13"], state["moe"]["w13_gs"], pv["w2"], state["moe"]["w2_gs"], gids if px else lids, 0,
      LOCAL_EXPERTS, x, pv["none"], inter, y, pv["gcnt"], done, ppos, lsp if px else pv["none"])
 # FS8VE: SPL 8 clusters (as at 9..16 tokens) + entry trigger (S4E): the unpooler lands during r3's tail
 pext.moe_finalize(y, lids, 0, LOCAL_EXPERTS, ppos, 3, topk_weights, state["post_expert_wbf"], POST_NORM_EPS, o,
      pv["gcnt"], done, (6 if 8 * tokens <= state["num_sms"] else 5) | 16)
 return o

def _moe_tiles(tokens):
 """(m16 weight tiles per CTA unit, n8 token tiles per work item, pipeline stages) of the expert GEMMs.
    Few tokens: small units, so the few touched experts still spread over every SM, with a deep pipeline;
    more tokens: 128-row units (more independent mma chains per warp, fewer epilogues) with 8-token items.
    Above MOE3_MIN_TOKENS moe3 takes over."""
 if tokens <= MOE_X32_MAX_TOKENS and tokens > 1:
  return 2, 1, MOE_X32_STAGES
 if tokens <= 1:
  # stages of 8 k64 chunks (KPS = 2: half the copies and barrier round trips per byte); 3 stages (4 = 3 CTAs/SM loses
  # with 2 experts: unit-count quantization)
  return 2, 1, 3
 # 128-row units: up to MOE_3STAGE_MAX_TOKENS (<= ~7 local experts: few w13 units per CTA slot) a 3-stage ring at 3
 # CTAs per SM (the stage release waits for the stage's loads, so 2 stages leave ~1 in flight); at 32 tokens the
 # 3-CTA x 2-stage occupancy wins.
 return 8, 1, (3 if tokens <= MOE_3STAGE_MAX_TOKENS else 2)
# moe3/moe4 (both GEMMs in one launch, a pair's weights dequantized ONCE for all its tokens, up to MOE3_PAIR_TOKENS) vs
# moe2 (mma.sync units re-dequantizing the weights per 8-token item but spreading few experts over every SM). Cost
# model: moe3 pays once the dequant it saves outweighs moe2's spread, i.e. once the expected routes per local expert,
# T * TOP_K / N_EXPERTS, exceed MOE3_MIN_ROUTES_PER_EXPERT = 0.75 (skewed routing gives busy experts several times that).
# 2-8 tokens (MOE_X32_*): 32-row units (the few touched experts spread over every CTA slot) on the XR layout (an
# item's routed rows only, one n8 tile: items of <= 8 tokens), 4-stage rings of KPS 2 (3 CTAs per SM).
MOE_X32_MAX_TOKENS = 8
MOE_X32_STAGES = 4
# moe_finalize folded into the unpooler + FFN boundary (the unpooler is linear: unpool each local route slot's y * pw
# row, normalize and weight the slot rows in the boundary): one kernel hop fewer (3-4 us at <= 8 tokens). The fold's
# GEMM carries 8 activation rows per token, so its token tiles grow 8x: it wins up to MOE_FIN_FOLD_MAX_TOKENS (<= 4
# tiles, the 32-token GEMM's stage) and loses at 8 tokens (8 tiles: 48 KB stages, 2 CTAs per SM, 64-row epilogue).
# With the peer banks (pv_ok) the peer path takes 3..64 tokens, so the fold runs at 1..2; 4 bounds the 8-bit fallback.
MOE_FIN_FOLD = True
MOE_FIN_FOLD_MAX_TOKENS = 4
MOE_3STAGE_MAX_TOKENS = 24 # moe2's 128-row units: 3-stage rings up to this many tokens
MOE3_MIN_ROUTES_PER_EXPERT = 0.75
MOE3_MIN_TOKENS = int(MOE3_MIN_ROUTES_PER_EXPERT * N_EXPERTS / TOP_K) # moe4 (moe3) above this many tokens (24)
MOE_W2_KSPLIT = 2 # k-split of the w2 GEMM for the 32-row-unit configuration (<= 4 tokens)
# The 128-row-unit configuration's w2 GEMM as stream-K: its units (32 per pair) are fewer than the CTA slots and each is
# a 16-slab serial chain whose dequant + mma latency bounds the GEMM, so every CTA takes an equal contiguous slab range
# instead (cut units summed atomically in FP32).
MOE_W2_STREAMK = True
# The w13 GEMM's 128-row units (64 per pair): units beyond the last full round of CTA slots are split into k-parts so
# that round spreads over every CTA.
MOE_W13_TAIL_SPLIT = True
# Up to this many tokens (few local experts: fewer, fatter w13 units per step) the w13 GEMM runs 2 CTAs per SM, above
# it 3 (measured: 2 per SM wins at 12-24 tokens, 3 at 32).
MOE_W13_WIDE_MAX_TOKENS = 24
MOE4 = True # moe3's GEMMs at 2 CTAs per SM with dynamic claims
MOE4_MAX_ITEMS = 256 # work items moe4 holds in shared memory; more: moe3
MOE4W = True # moe4w above MOE4_WIDE_MIN_TOKENS (see _moe4_wide)
MOE4_WIDE_MIN_TOKENS = 160
MOE4_WMAX = 96 # moe4w's widest item
MOE3_PAIR_TOKENS = 64 # the wgmma width bound; experts with more tokens are split into several pairs

def _needs_done(tokens):
 """moe3 needs route_align's zeroed per-pair counters."""
 return tokens > MOE3_MIN_TOKENS

def _moe4_wide(tokens):
 """moe4w (one pass for experts with MOE3_PAIR_TOKENS < routes <= MOE4_WMAX) instead of moe4. Its code costs moe4 ~1%
    when no item uses it, so it is chosen once the hottest local expert (~30-40% of the local routes with this layer's
    skewed routing) is expected above 64 routes: from about MOE4_WIDE_MIN_TOKENS tokens."""
 return (MOE4W and MOE4 and tokens >= MOE4_WIDE_MIN_TOKENS
    and tokens * TOP_K // MOE3_PAIR_TOKENS + LOCAL_EXPERTS <= MOE4_MAX_ITEMS)

def _route_chunk(tokens):
 """Most tokens per expert work item (pair)."""
 if tokens > MOE3_MIN_TOKENS and _moe4_wide(tokens):
  return MOE4_WMAX
 return MOE3_PAIR_TOKENS if tokens > MOE3_MIN_TOKENS else 8 * _moe_tiles(tokens)[1]
# One token: the pre-expert norm folded into the w13 GEMM (each CTA normalizes the FP32 pooler row once into smem; the
# GEMM is linear in x, so the norm's scale applies in its epilogue): one kernel hop fewer (measured -1.5 us per shape).
MOE_PF = True

# P1L: the 1-token experts as one launch (moe_gemm_pf1: w13 + w2 units, per-item w13 -> w2 counters, the pre-expert norm
# and the finalize folded in as in the moe2 pair it replaces): the w2 of early items overlaps the w13 of later ones
P1L = True

def _p1l(tokens, state):
 return P1L and (tokens == 1 or (P2F and tokens == 2)) and state["pv_ok"]
# P2F: 2-token steps on the one-launch experts (moe_gemm_2t) with route_align's PRA x rows
P2F = True

def _pren_free(tokens):
 return MOE_PF and tokens == 1 and _moe_tiles(1) == (2, 1, 3) and MOE_W2_KSPLIT != 1
# RTN: above RTN_MIN_TOKENS (the moe4 path) one routing + norm kernel with capacity positions e * CAP + slot replaces
# route_align_cl + pre_expert_norm; moe4 builds its list from the counts.
RTN = True
# the moe4 path starts where the peer path's range ends (moe_bws tags a wide route's index in 10 bits: P8_MAX x TOP_K
# <= 1023): one wave of route_norm_cap CTAs (one per token) + PDL moe4_fused_cap
RTN_MIN_TOKENS = P8_MAX + 1

def _rtn_use(tokens, state):
 return (RTN and "rtn_cnt" in state and tokens >= RTN_MIN_TOKENS and tokens > MOE3_MIN_TOKENS and not _p8(tokens, state)
    and MOE4 and tokens * TOP_K // MOE3_PAIR_TOKENS + LOCAL_EXPERTS <= MOE4_MAX_ITEMS)

def _experts_rtn(pr, topk_w, topk_ids, local_start, state, pr_rt=None, col0=D_EXPERT):
 """route_norm_cap + moe4 (list from the counts) + moe_finalize; also returns the routing outputs."""
 ext, moe = _ext(), state["moe"]
 tokens = pr.shape[0]
 dev = pr.device
 cap = (tokens + 7) // 8 * 8
 rp = LOCAL_EXPERTS * cap
 pos = torch.empty(tokens * TOP_K, dtype=torch.int32, device=dev)
 done = torch.empty(tokens * TOP_K + LOCAL_EXPERTS, dtype=torch.int32, device=dev)
 xf = torch.empty((rp, D_EXPERT), dtype=torch.bfloat16, device=dev)
 inter = torch.empty((rp, D_EXPERT), dtype=torch.bfloat16, device=dev)
 y = torch.empty((rp, D_EXPERT), dtype=torch.float32, device=dev)
 out = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
 ext.route_norm_cap(pr, col0, state["router_bias"], ROUTER_MULTIPLIER, ROUTE_EPS, local_start, topk_ids, topk_w, pos,
      state["rtn_cnt"], done, cap, state["pre_expert_w1p"], RMS_EPS, xf, rp // 8, state["no_rope"] if pr_rt is None else pr_rt)
 ext.moe4_fused_cap(state["num_sms"], moe["w13_k"], moe["w13_gs"], xf, moe["w2_k"], moe["w2_gs"], inter, y, rp // 8, pos,
      state["rtn_cnt"], cap, done, tokens * TOP_K + LOCAL_EXPERTS - 2, int(_moe4_wide(tokens)))
 ext.moe_finalize(y, topk_w, pos, state["post_expert_w"], POST_NORM_EPS, out, state["rtn_cnt"])
 return out

def _experts(pr, topk_weights, pos, pairs, npairs, done, eoff, state, fold=False, et=0, gids=None, lsp=None, xpra=None):
 """The local experts on the pooler output (FP32 columns 0-4095 of pr), their post-expert norms and the
    weighted sum: bf16 [T, 4096]. fold (up to 8 tokens): the expert outputs y (FP32 [positions, 4096]) instead, the
    finalize being folded into the unpooler and the FFN boundary (dense_gemm_fx, residual_boundary_fxz)."""
 ext, moe = _ext(), state["moe"]
 tokens = pr.shape[0]
 if _p8(tokens, state):
  return _experts_p8(pr, topk_weights, pos, eoff, state, et, gids, lsp, xpra)
 dev = pr.device
 rp = tokens * TOP_K + 8 * LOCAL_EXPERTS # positions, each expert padded to a multiple of 8
 xf = torch.empty((rp, D_EXPERT), dtype=torch.bfloat16, device=dev)
 inter = torch.empty((rp, D_EXPERT), dtype=torch.bfloat16, device=dev)
 y = torch.empty((rp, D_EXPERT), dtype=torch.bfloat16, device=dev)
 out = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
 grid = state["num_sms"]
 if tokens > MOE3_MIN_TOKENS:
  # x and inter in the core-matrix layout of the wgmma B operand; done (zeroed by route_align): w13 progress
  rp8 = rp // 8
  ext.pre_expert_norm(pr, state["pre_expert_w1p"], RMS_EPS, pos, xf, rp8, eoff, state["no_rope"], et)
  if MOE4 and tokens * TOP_K // MOE3_PAIR_TOKENS + LOCAL_EXPERTS <= MOE4_MAX_ITEMS:
   # moe4: 2 CTAs per SM, dynamic width-class claims; FP32 y (its narrow w2 tiles run as K pieces); claim counters
   # in done's zeroed tail (route_align zeroes T * 8 + 32 entries; the items use fewer)
   y = torch.empty((rp, D_EXPERT), dtype=torch.float32, device=dev)
   ext.moe4_fused(grid, moe["w13_k"], moe["w13_gs"], xf, moe["w2_k"], moe["w2_gs"], inter, y, rp8, pos, pairs,
       npairs, done, tokens * TOP_K + LOCAL_EXPERTS - 2, int(_moe4_wide(tokens)))
  else:
   ext.moe3_fused(MOE3_PAIR_TOKENS, grid, moe["w13_k"], moe["w13_gs"], xf, moe["w2_k"], moe["w2_gs"], inter, y,
       rp8, pos, pairs, npairs, done)
 else:
  mt, ntmax, stages = _moe_tiles(tokens)
  w13, w2 = moe[f"w13_{mt}"], moe[f"w2_{mt}"]
  w13_s, w2_s = w13, w2 # codes + scales interleaved per k64 chunk
  # few tokens (the 32-row units): when the w2 units alone cannot fill the grid the kernel splits each into two k
  # halves added into an FP32 output (its routed rows zeroed by pre_expert_norm)
  ks = MOE_W2_KSPLIT if mt == 2 else (0 if MOE_W2_STREAMK else 1)
  if ks != 1:
   y = torch.empty((rp, D_EXPERT), dtype=torch.float32, device=dev)
  # rp8 -1: the 1-token config (32-row units) reads its activations in the X1 layout (one row per work item)
  x1 = mt == 2 and tokens <= 1
  nb = state["no_rope"]
  if _p1l(tokens, state) and gids is not None and lsp is not None and (_pren_free(tokens) or xpra is not None):
   # P1L: one launch; y rows at route_align's positions (the same per-expert segments the kernel derives)
   inter = torch.empty((rp, D_EXPERT), dtype=torch.bfloat16, device=dev)
   y = torch.empty((rp, D_EXPERT), dtype=torch.float32, device=dev)
   _pext().moe_gemm_pf1(state["pv"]["w13"], moe["w13_gs"], state["pv"]["w2"], moe["w2_gs"], gids, LOCAL_EXPERTS, pr if xpra is None else xpra,
       inter, y, state["p1l_done"], lsp, state["pre_expert_wbf"], RMS_EPS, pos)
   if fold:
    return y
   ext.moe_finalize(y, topk_weights, pos, state["post_expert_w"], POST_NORM_EPS, out, state.get("rtn_cnt", state["no_rope_i"]))
   return out
  elif _pren_free(tokens):
   # one token: no pre_expert_norm kernel; the w13 GEMM normalizes the FP32 pooler row itself (moe2.cu PF) and
   # zeroes the w2 output rows; route_align already turned the slots into positions
   assert ks != 1 and stages == 3
   ext.moe_gemm(1, mt, ntmax, stages, grid, w13, w13_s, moe["w13_gs"], pr, pos, pairs, npairs, inter, 1, nb, nb,
       int(tokens <= MOE_W13_WIDE_MAX_TOKENS) | 4, state["pre_expert_wbf"], RMS_EPS, y)
  else:
   ext.pre_expert_norm(pr, state["pre_expert_w1p"], RMS_EPS, pos, xf, -1 if x1 else (-2 if mt == 2 else 0), eoff,
         y if ks != 1 else nb, et)
   # w13 with the tail split on the 128-row units (ws / counters: zero at rest, reset by each unit's last part)
   tsw, tsc = (state["moe_ts_ws"], state["moe_ts_cnt"]) if MOE_W13_TAIL_SPLIT and mt == 8 else (nb, nb)
   ext.moe_gemm(1, mt, ntmax, stages, grid, w13, w13_s, moe["w13_gs"], xf, pos, pairs, npairs, inter, 1, tsw, tsc,
       int(tokens <= MOE_W13_WIDE_MAX_TOKENS) | (2 if mt == 2 and not x1 else 0), nb, 0.0, nb)
  ext.moe_gemm(2, mt, ntmax, stages, grid, w2, w2_s, moe["w2_gs"], inter, pos, pairs, npairs, y, ks, nb,
      nb, 2 if mt == 2 and not x1 else 0, nb, 0.0, nb)
  if fold:
   assert y.dtype == torch.float32
   return y
 ext.moe_finalize(y, topk_weights, pos, state["post_expert_w"], POST_NORM_EPS, out, state.get("rtn_cnt", state["no_rope_i"]))
 return out
# Our split-KV FP8 attention handles decode steps (q_len <= 2: one m16 tile per KV head, keys split over warps).
ATTN_MAX_QLEN = 2
# Verify blocks (q_len <= 8) with few cache bytes also take it (8 warps, one m16 tile each): FA3's fixed costs
# (scheduler-metadata and combine kernels, no programmatic launch) dominate there, and attn_vfy is ahead of it from
# ~2 MB (measured at q_len 8: 1 MB +0.6 us, 2 MB -1.7 us), so the split-KV kernel keeps verify blocks up to 1.5 MB.
ATTN_SMALL_VERIFY_MAX_BYTES = 1.5e6
ATTN_SMALL_VERIFY_MAX_QLEN = 8

def _pow2_page(cfg):
 """our attention kernels index pages by shifts: other page sizes take FA3 (as SGLang)"""
 return cfg["page_size"] > 0 and (cfg["page_size"] & (cfg["page_size"] - 1)) == 0

def _use_split_kv(cfg, page_table):
 if not _pow2_page(cfg):
  return False
 length = cfg["q_len"]
 if length <= ATTN_MAX_QLEN:
  return True
 if length > ATTN_SMALL_VERIFY_MAX_QLEN:
  return False
 max_keys = page_table.shape[1] * cfg["page_size"]
 keys = min(max_keys, cfg["window"] + length - 1) if cfg["window"] else max_keys
 return cfg["batch"] * keys * 2 * 128 <= ATTN_SMALL_VERIFY_MAX_BYTES
ATTN_MAX_CHUNK = 2048 # keys per CTA (the page-table slice it stages in smem)

def _attn_plan(batch, length, window, page, max_pages, num_sms, resident_ctas):
 """Splits per sequence and keys per split: ~16 CTAs per SM (4 co-resident; short splits keep the random-row
    gathers spread evenly), at least 128 keys each (256 on long ranges, where the split merge would dominate), at most
    ATTN_MAX_CHUNK."""
 max_keys = max_pages * page
 rng = min(max_keys, window + length - 1) if window else max_keys
 min_chunk = 128 if rng <= 16384 else 256
 # 64-key splits while the grid fits one wave of co-resident CTAs and the per-CTA chain, not the merge, dominates:
 # verify blocks (L > 2: 8 warps x 64 keys per tile) or several sequences (with one, extra splits only lengthen its
 # 16-row merge); beyond one wave they lose.
 resident = resident_ctas[1 if length <= 2 else 8] # co-resident CTAs per SM (queried in prepare)
 if rng <= 16384 and (length > 2 or batch > 1) and batch * -(-rng // 64) <= resident * num_sms:
  min_chunk = 64
 ns = max(1, min(-(-rng // min_chunk), -(-16 * num_sms // batch)), -(-rng // ATTN_MAX_CHUNK))
 chunk = -(-rng // ns)
 chunk = -(-chunk // 64) * 64
 return -(-rng // chunk), chunk
# Decode steps with many cache rows take the persistent decode attention (attn_dec: a loader ring per SM streams the
# gathers while consumer warps do the math; the split-KV kernel interleaves both per CTA). Its fixed cost (one CTA per
# SM walks its share of all keys, pipeline fill) loses on short ranges: crossover ~DEC_MIN_KEYS_PER_SM keys per SM
# (measured: ~500 keys per SM +0.4..+1.3 us, ~1000 -1.4..-2.9 us).
DEC_MIN_KEYS_PER_SM = 512
DEC_MIN_KEYS_PER_SM_LONG = 64
ATTN_LONG_RANGE = 16384

def _use_dec(cfg, page_table, num_sms):
 max_keys = page_table.shape[1] * cfg["page_size"]
 keys = min(max_keys, cfg["window"] + cfg["q_len"] - 1) if cfg["window"] else max_keys
 # long ranges: the split-KV kernel needs many splits and a wide merge there, so the persistent kernel wins from far
 # fewer keys per SM (DEC_MIN_KEYS_PER_SM_LONG)
 min_per_sm = DEC_MIN_KEYS_PER_SM_LONG if keys > ATTN_LONG_RANGE else DEC_MIN_KEYS_PER_SM
 return cfg["q_len"] <= 2 and cfg["batch"] <= 1024 and cfg["batch"] * keys >= min_per_sm * num_sms

def _attention(q8, gate, data, cfg, state):
 batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
 page_table = data["page_table"]
 if _use_dec(cfg, page_table, state["num_sms"]):
  grid = state["num_sms"]
  dev = q8.device
  part_o = torch.empty((grid + batch, length * 16, 64), dtype=torch.float32, device=dev)
  part_ml = torch.empty((grid + batch, length * 16, 2), dtype=torch.float32, device=dev)
  slot_info = torch.empty((batch, 2), dtype=torch.int32, device=dev)
  out = torch.empty((tokens, 16 * 64), dtype=torch.bfloat16, device=dev)
  _ext().attn_dec(q8, data["k_cache"], data["v_cache"], page_table, data["cache_seqlens"], data["k_scale"],
       data["v_scale"], length, cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"], grid, part_o,
       part_ml, slot_info, gate, RMS_EPS, out)
  return out
 ns, chunk = _attn_plan(batch, length, cfg["window"], cfg["page_size"], page_table.shape[1], state["num_sms"],
       state["attn_resident"])
 dev = q8.device
 part_o = torch.empty((batch * ns, length * 16, 64), dtype=torch.float32, device=dev)
 part_ml = torch.empty((batch * ns, length * 16, 2), dtype=torch.float32, device=dev)
 out = torch.empty((tokens, 16 * 64), dtype=torch.bfloat16, device=dev)
 _ext().attn_decode(q8, data["k_cache"], data["v_cache"], page_table, data["cache_seqlens"], data["k_scale"],
      data["v_scale"], length, cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"], ns, chunk,
      part_o, part_ml, gate, RMS_EPS, out)
 return out
# Verify blocks (3 <= q_len <= 8: all L * 8 query rows of a KV head fit one wgmma M=64 tile) use attn_vfy, a persistent
# kernel streaming cache rows at ~3 TB/s with a longer fixed cost. Cost model (cold L2): FA3 ~ 22 us + bytes / 1.8 TB/s,
# attn_vfy ~ 26 us + bytes / 2.9 TB/s; in the layer FA3 also pays its scheduler and combine kernels and blocks the o
# projection's programmatic early start, so attn_vfy is ahead from the split-KV kernel's limit on. The bytes are an
# upper bound from the shapes (full page-table length, or the window).
VFY_MIN_QLEN, VFY_MAX_QLEN = 3, 8
VFY_MIN_BYTES = ATTN_SMALL_VERIFY_MAX_BYTES
VFY_MAX_BATCH = 1024 # sequences whose key ranges the kernel keeps in shared memory

def _use_vfy(cfg, page_table, hq, hkv, d):
 batch, length, window = cfg["batch"], cfg["q_len"], cfg["window"]
 if not _pow2_page(cfg):
  return False
 if not (VFY_MIN_QLEN <= length <= VFY_MAX_QLEN and hq == 16 and hkv == 2 and d == 64 and batch <= VFY_MAX_BATCH):
  return False
 max_keys = page_table.shape[1] * cfg["page_size"]
 keys = min(max_keys, window + length - 1) if window else max_keys
 return batch * keys * 2 * hkv * d >= VFY_MIN_BYTES

def _attention_vfy(q8, gate, data, cfg, state):
 batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
 grid = state["num_sms"]
 dev = q8.device
 part_o = torch.empty((2 * (grid + batch), length * 16, 64), dtype=torch.float32, device=dev)
 part_ml = torch.empty((2 * (grid + batch), length * 16, 2), dtype=torch.float32, device=dev)
 slot_info = torch.empty((batch, 2), dtype=torch.int32, device=dev)
 out = torch.empty((tokens, 16 * 64), dtype=torch.bfloat16, device=dev)
 _ext().attn_vfy(q8, data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"], data["k_scale"],
      data["v_scale"], length, cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"], grid, part_o,
      part_ml, slot_info, gate, RMS_EPS, out, 0)
 return out
# Below dg5's range all four projections run on the weight-streaming dense GEMM (FP32 out into one buffer, no split-K
# reduce kernels; measured faster than cuBLAS at 33-95 tokens). It also keeps cuBLAS's split-K kernels out of the graph:
# their workspace is captured from torch's per-stream pool and dangles once an earlier graph is destroyed.
DENSE_MAX_TOKENS = DG5_MIN_TOKENS - 1
# Sliding-window steps run as ONE kernel (swa): qkv_post's work, the attention, the split merge and the gated norm.
# One cluster of nc CTAs per (sequence, KV head), each CTA holding its whole share of the window in shared memory.
# Cost model: the largest cluster that keeps every unit's CTAs in one wave (2 x batch x nc <= SMs) and fits the
# co-resident cluster count at its footprint; beyond that (big batches) the split-KV / persistent kernels stream better.
SWA_ENABLE = True
SWA_NCS = (16, 8, 4, 2)
SWA_MAX_QLEN = 2
SWA_VFY_MAX_QLEN = 8 # verify blocks above DG5_MAX_TOKENS tokens (see _swa_plan)
# decode cost model: swa gathers the whole window's cache rows (B x range x 2 heads x 128 B) before its wait, inside
# the qkv GEMM's weight stream; the split-KV path gathers after the wait. The pre-wait gathers pay off only while they
# land within that stream (measured -2.1..-3.6 us at 0.5 MB, ~0 at 6-8 MB, +1 us at 16.8 MB): swa up to 4.5 MB.
SWA_MAX_BYTES = 4.5e6
SWA_WINDOW_MAX = 2048 # the capacity table and the per-CTA shared-memory share are sized for windows up to this
SWA_VFY_WG = 4 # verify consumer warpgroups per CTA (swa.cu SWA_NWV / 4)

def _swa_chunk(rng, nc, L):
 ch = -(-rng // nc)
 return -(-ch // 8) * 8 if L > 2 else -(-ch // 16) * 16

def _swa_maxk(rng, nc, L):
 return -(-_swa_chunk(rng, nc, L) // 64) * 64

def _swa_capacity():
 """co-resident clusters per (q_len, nc) at the full window's footprint (shorter ranges only need less)"""
 cap = {}
 for L in range(1, 9):
  for nc in SWA_NCS:
   cap[(L, nc)] = int(_ext().swa_max_clusters(L, _swa_maxk(SWA_WINDOW_MAX + L - 1, nc, L), nc))
 return cap

def _swa_plan(cfg, page_table, state):
 """(cluster size, key rows per CTA) or None. Every (sequence, KV head) unit's cluster must be co-resident with
    the others in one wave (2 x batch x nc <= SMs, 2 x batch <= the clusters that fit at the kernel's footprint).
    Decode: the largest such cluster (the shortest per-CTA chain). Verify: the fewest rounds of 64-key tiles per
    consumer warpgroup (ceil(tiles per CTA / warpgroups)), then the smallest cluster (fewer partials to merge)."""
 window, L, B = cfg["window"], cfg["q_len"], cfg["batch"]
 if not SWA_ENABLE or not window or window > SWA_WINDOW_MAX or cfg["num_q_heads"] != 16 or cfg["num_kv_heads"] != 2 or cfg["head_dim"] != 64 or cfg["page_size"] <= 0 or (cfg["page_size"] & (cfg["page_size"] - 1)) != 0:
  return None
 # verify blocks: only above DG5_MAX_TOKENS tokens, behind a one-wave whole-SM qkv kernel (sx_k / rqx_k at 129..256
 # tokens: sx_k triggers at entry, rqx_k after its wait, but each holds ~200 KB of shared memory per SM; cuBLAS above):
 # no attention CTA lands before the qkv's CTAs exit, so attn_vfy's pre-wait gathers get no head start (measured at
 # 32 x 8 tokens +1.1%, at 16 x 8 behind dg5 -2.1%)
 if L > SWA_MAX_QLEN and not (L <= SWA_VFY_MAX_QLEN and cfg["tokens"] > DG5_MAX_TOKENS):
  return None
 rng = min(page_table.shape[1] * cfg["page_size"], window + L - 1)
 if L <= 2 and B * rng * 2 * 128 > SWA_MAX_BYTES:
  return None
 best = None
 for nc in SWA_NCS:
  if 2 * B * nc > state["num_sms"] or 2 * B > state["swa_clusters"][(L, nc)]:
   continue
  if L <= 2:
   return nc, _swa_maxk(rng, nc, L)
  rounds = -(-(-(-_swa_chunk(rng, nc, L) // 64)) // SWA_VFY_WG)
  if best is None or rounds <= best[0]:
   best = (rounds, nc)
 return None if best is None else (best[1], _swa_maxk(rng, best[1], L))
# Sliding-window decode steps just beyond swa's range: swd, one kernel as swa but one cluster of nc CTAs per SEQUENCE,
# each CTA holding 1/nc of the window's old keys for both KV heads, warps split by (KV head, key group). Cost model:
# small CTAs (4 warps, 32 KB of rows) so more are resident beside the qkv GEMM's tail and gather before its end (4 per
# SM, clusters up to 16); after it the rows share DRAM with the o projection's 16.8 MB weight stream. vs the split-KV
# path swd wins below ~12 MB of window rows per step (10-20 sequences x 2048 keys: split-KV -0.3..-1.4%), the two tie
# within +-0.7% at 12-15 MB (23-28 sequences) and split-KV wins from ~16 MB (2-9% at 32-64 sequences, also at 2K
# contexts): single-token steps up to SWD_MAX_BYTES.
SWD_ENABLE = True
SWD_CTAS_PER_SM = 4
SWD_MAX_NC = 16
SWD_MAX_BYTES = 15e6
SWD_WARPS = 4 # swd_bind.cu SWD_NW: each warp owns one merge row of its cluster, so nc x SWD_WARPS >= 16 rows

def _swd_maxk(rng, nc):
 ch = -(-(-(-rng // nc)) // 16) * 16
 return -(-ch // 64) * 64

def _swd_capacity():
 """co-resident clusters of nc CTAs at the full window's footprint (0: the footprint does not fit an SM)"""
 return {nc: int(_ext().swd_max_clusters(1, _swd_maxk(SWA_WINDOW_MAX, nc), nc)) for nc in range(2, SWD_MAX_NC + 1)}

def _swd_plan(cfg, page_table, state):
 """(cluster size, key rows per CTA) or None"""
 window, L, B = cfg["window"], cfg["q_len"], cfg["batch"]
 if not SWD_ENABLE or not window or window > SWA_WINDOW_MAX or L != 1 or cfg["num_q_heads"] != 16 or cfg["num_kv_heads"] != 2 or cfg["head_dim"] != 64 or cfg["page_size"] <= 0 or (cfg["page_size"] & (cfg["page_size"] - 1)) != 0:
  return None
 rng = min(page_table.shape[1] * cfg["page_size"], window + L - 1)
 if B * rng * 2 * 128 > SWD_MAX_BYTES:
  return None
 nc = min(SWD_MAX_NC, SWD_CTAS_PER_SM * state["num_sms"] // B)
 if nc < 2 or nc * SWD_WARPS < 16 * L or state["swd_clusters"].get(nc, 0) < 1:
  return None
 return nc, _swd_maxk(rng, nc)
# RC: from RC_MIN_TOKENS tokens the attention boundary does not store stream1 (T x 32 KB of FP32, at the end of the
# boundary) but r1 per token, and the FFN boundary recomputes stream1 from the step's stream, the o output and r1: the
# stream1 store costs more than the extra 16 KB per token the FFN boundary reads instead (explicit-stream twins: -0.1..-0.9%
# at 128 / 256 tokens), measured from 96 tokens up (RC_MIN_TOKENS shares that bound with the o projection's dg5 range)
RC = True
RC_MIN_TOKENS = DG5_MIN_TOKENS
# FZ: the stream-K GEMMs' FP32 output buffer is persistent and zero at call entry (restored by the FFN boundary at the end
# of every call), so the step's first GEMM neither zeroes it nor waits on the 660-CTA zero counter.
# Invariant (the same for every counter in prepare's state: route_counter, router_cnt, expert_count,
# moe_ts_cnt, pv gcnt/done): these are workspaces, all-zero (or at their reset value) at rest; nothing derived from a call's
# data survives it: the call that dirties a workspace restores it before it returns (in its own last kernel, or the last
# CTA of the kernel that used it). Every call computes its outputs from its own inputs only.
# ---- VJA: the one-kernel attention (after vjeux_okc-2026 muse_attention_decode.py, Apache-2.0) ----
_VJ_HEAD_DIM = 64 # head_dim of the supported layout
_VJ_Q_HEADS_PER_PAIR = 16 # query heads per KV-head pair (unit of work)
_VJ_MAX_BATCH = 512
_VJ_TILE_KEYS = 64 # keys per pipeline tile
_VJ_LOG2E = 1.4426950408889634 # log2(e)
# kernel-mode bitfield (the `tma` argument to run)
_VJ_COOP_BIT = 1
_VJ_PDL_BIT = 16
# per-request grids run slightly below the CTA target (finalize-tail headroom)
_VJ_PLAN_HEADROOM_NUM = 21
_VJ_PLAN_HEADROOM_DEN = 22
_VJ_CUDA_SRC = r"""#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <type_traits>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda.h>
#include <stdint.h>
#define VJA_ST1 3
#define VJA_PW 1
namespace {
__device__ __noinline__ void spin_fail() { __trap(); } // out of line: off the polling loop
#define SPIN_T0 unsigned _spin_n = 0
#define SPIN_CHECK do { if (++_spin_n > (1u << 24)) spin_fail(); } while (0)   /* trap after 2^24 polls */
template <int L, bool F>
struct Cfg {
 static constexpr int NT = (L == 1) ? 128 : 256; // consumer threads
 // flat kernel: producer warps issue every K/V copy (warp specialization), stages handed over by mbarriers
 static constexpr bool WS = F;
 static constexpr int NP = WS ? 128 : 0;
 static constexpr int NTX = NT + NP;
 static constexpr int MINB = 2; // CTAs per SM
 // setmaxnreg split of 65536 / (MINB * NTX) registers
 static constexpr int BASEREGS = (65536 / (2 * NTX)) / 8 * 8 > 255 ? 248 : (65536 / (2 * NTX)) / 8 * 8;
 static constexpr int PREGS = (L == 1) ? 56 : 32;
 static constexpr int CREGS = ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8 > 248
                 ? 248 : ((BASEREGS * NTX - PREGS * NP) / (NT > 0 ? NT : 1)) / 8 * 8;
 // pipeline depth: deep for flat runs, shallow (less smem, all clusters resident) for per-request grids
 static constexpr int STAGES = F ? ((L == 1) ? 3 : 4) : ((L == 1) ? VJA_ST1 : 3); // VJA_ST1: co-reside with the qkv GEMM
 // producer passes must tile the 64-row tile exactly, else the consumers wait forever
 static_assert(!WS || (NP % 8 == 0 && NP >= 8 && 64 % (NP >= 8 ? NP / 8 : 1) == 0),
        "producer threads must cover a tile in whole passes");
};
// per-request q_len-8 grids of many sequences (MODE & 16): warp-specialized like the flat kernel, one CTA per SM
// (registers uncapped: 232 per consumer thread), PQ8 tile loop
template <int L, bool F, int MODE>
struct KC {
 static constexpr bool WSR8 = !F && L == 8 && (MODE & 16) != 0;
 static constexpr bool WSR1 = !F && L == 1 && (MODE & 16) != 0;
 static constexpr bool WSR = WSR8 || WSR1;
 static constexpr bool WS = Cfg<L, F>::WS || WSR;
 static constexpr int NP = WSR ? 128 : Cfg<L, F>::NP;
 static constexpr int NTX = Cfg<L, F>::NT + NP;
 static constexpr int MINB = WSR8 ? 1 : Cfg<L, F>::MINB;
 static constexpr int PREGS = WSR8 ? 40 : (WSR1 ? 56 : Cfg<L, F>::PREGS);
 static constexpr int CREGS = WSR8 ? 232 : (WSR1 ? 200 : Cfg<L, F>::CREGS);
};
constexpr int TILE = 64;
constexpr int STAGES = 4;
constexpr int ROWB = 128; // 2 KV heads x 64
constexpr int STAGE_BYTES = TILE * ROWB;
constexpr int IDX_SLOTS = 2 * STAGES;
constexpr int MAXB = 512; // flat: sequences per call
constexpr int MAXSEG = 64; // flat: segments per CTA
// QB build (-DVJA_QBK, q_len > 8 as 8-token blocks): rows b * Lt + loff + j, positions from seq_lens + loff
#ifdef VJA_QBC
// QBC build (-DVJA_QBK -DVJA_QBC): all blocks in one launch, block = blockIdx.z / pairs, first token loff + 8 * block
#define QB_BLK ((int)blockIdx.z / (p.Hkv >> 1))
#define QB_LT p.Lt
#define QB_LOFF (p.loff + 8 * QB_BLK)
#define QB_NV min(L, p.Lt - QB_LOFF)
#define QB_CJ(j) min((j), QB_NV - 1)
#define QB_VALID(j) ((j) < QB_NV)
#define QB_PAIRZ ((int)blockIdx.z - QB_BLK * (p.Hkv >> 1))
#define QB_BP ((QB_BLK * p.B + b) * pairs + pair)
// pre-wait K/V copies stop at the step's cache length (earlier blocks' rows are qkv_post's, the predecessor's)
#define QB_PRE_LIMIT(w) ((w) ? seq : seq - QB_LOFF)
#define QB_NOWRITE true
#define QB_PATCH_PRE (end > seq - QB_LOFF && start < seq)
#elif defined(VJA_QBK)
#define QB_LT p.Lt
#define QB_LOFF p.loff
// rows of the block that are tokens of the step (q_len < 8: one block, rows >= q_len are padding)
#define QB_NV min(L, p.Lt - p.loff)
#define QB_CJ(j) min((j), QB_NV - 1)
#define QB_VALID(j) ((j) < QB_NV)
#else
#define QB_LT L
#define QB_LOFF 0
#define QB_CJ(j) (j)
#define QB_VALID(j) true
#endif
#ifndef VJA_QBC
#define QB_PAIRZ blockIdx.z
#define QB_BP (b * pairs + pair)
#define QB_PRE_LIMIT(w) seq
#define QB_NOWRITE false
#define QB_PATCH_PRE false
#endif
struct Params {
 const __nv_bfloat16* qkv;
 const float* qkvf; // FP32 qkv rows, else null
 int qf32;
 int trig; // PDL trigger: 0 tile-loop end, 1 after griddepcontrol.wait, 2 kernel start
 const int* seq_lens;
 const int64_t* cache_loc;
 uint8_t* k_cache;
 uint8_t* v_cache;
 const int* page_table;
 const float* k_scale;
 const float* v_scale;
 const float* inv_freq;
 __nv_bfloat16* out;
 float* ws_acc;
 float* ws_l;
 int* ws_cnt;
 int B, Hq, Hkv, P, max_pages, window, rope, n_splits, flat, nc;
 int cs, ncl; // cs CTAs per cluster, ncl clusters per request
 int ld_qkv, row_bytes;
 float scale_log2; // sm_scale * qk_scale_factor * log2(e)
 int coop; // all CTAs resident: each finalizes a slice of the rows
 int wsr; // q_len 8 per-request: warp-specialized PQ8 build (MODE | 16)
 int lp;
 int lrb;
 int off32; // caches < 4 GB: 32-bit offsets
 unsigned ns_magic; // ceil(2^32 / n_splits) (0: n_splits == 1)
 int Lt, loff; // q_len of the step and this launch's first token (q_len > 8: 8-token blocks)
#ifdef VJA_QBC
 int qbc; // QBC: all 8-token blocks in one launch (grid z = pairs x blocks)
#endif
};
__device__ __forceinline__ uint32_t smem_u32(const void* p) {
 return (uint32_t)__cvta_generic_to_shared(p);
}
// qkv_ld8: 8 qkv elements as bf16 (FP32 rows rounded to bf16, as the BF16 projection output)
__device__ __forceinline__ uint32_t pk_bf2(float a, float b) {
 __nv_bfloat162 h = __floats2bfloat162_rn(a, b);
 return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint4 cvt_bf8(const float4 a, const float4 b) {
 return make_uint4(pk_bf2(a.x, a.y), pk_bf2(a.z, a.w), pk_bf2(b.x, b.y), pk_bf2(b.z, b.w));
}
template <int QF = -1> // -1: run time; 0 / 1: BF16 / FP32 rows
__device__ __forceinline__ uint4 qkv_ld8(const Params& p, long long e) {
 if (QF < 0 ? p.qf32 != 0 : QF != 0) {
  const float4* f = reinterpret_cast<const float4*>(p.qkvf + e);
  return cvt_bf8(f[0], f[1]);
 }
 return *reinterpret_cast<const uint4*>(p.qkv + e);
}
template <int QF = -1>
__device__ __forceinline__ const void* qkv_addr(const Params& p, long long e) {
 return (QF < 0 ? p.qf32 != 0 : QF != 0) ? (const void*)(p.qkvf + e) : (const void*)(p.qkv + e);
}
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src, int src_bytes) {
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes, bool pred) {
 // pred = 0 issues nothing, src_bytes = 0 zero-fills
 asm volatile("{\n .reg .pred q;\n setp.ne.b32 q, %3, 0;\n @q cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
       ::"r"(dst), "l"(src), "r"(src_bytes), "r"((int)pred));
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
 asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// ---- mbarrier / bulk copy helpers ----
__device__ __forceinline__ void mbar_fence_init() {
 asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, int bytes) {
 asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_init_n(uint64_t* bar, int count) {
 asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_u32(bar)), "r"(count) : "memory");
}
__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
 asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void mbar_wait_full(uint64_t* bar, int parity) {
 asm volatile("{\n.reg .pred q;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 q, [%0], %1;\n@!q bra WAIT_%=;\n}\n"
       ::"r"(smem_u32(bar)), "r"(parity) : "memory");
}
// one arrival when this thread's earlier cp.async copies have landed
__device__ __forceinline__ void cp_async_mbar_arrive(uint64_t* bar) {
 asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_u32(bar)) : "memory");
}
// bulk copy global -> shared (16-byte aligned and sized), completion on an mbarrier
__device__ __forceinline__ void bulk_load(void* dst, const void* src, int bytes, uint64_t* bar) {
 asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
       ::"r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}
__device__ __forceinline__ void cp_async16_zero(uint32_t dst, const void* any_src) {
 asm volatile("cp.async.cg.shared.global [%0], [%1], 16, 0;\n" ::"r"(dst), "l"(any_src));
}
__device__ __forceinline__ void wgsync(int wg) {
 asm volatile("bar.sync %0, 128;\n" ::"r"(3 + wg) : "memory");
}
template <bool WS, int NT>
__device__ __forceinline__ void csync() {
 if constexpr (WS) asm volatile("bar.sync 1, %0;\n" ::"n"(NT) : "memory");
 else __syncthreads();
}
__device__ __forceinline__ float ex2(float x) {
 float y;
 asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
 return y;
}
__device__ __forceinline__ uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
 uint32_t d;
 asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
 return d;
}
// two e4m3 (high / low 16 bits of x) -> f16x2
__device__ __forceinline__ uint32_t cvt2h(uint32_t x) {
 uint32_t d;
 asm("{\n\t.reg .b16 t;\n\tmov.b32 {_, t}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
 return d;
}
__device__ __forceinline__ uint32_t cvt2(uint32_t x) {
 uint32_t d;
 asm("{\n\t.reg .b16 t;\n\tmov.b32 {t, _}, %1;\n\tcvt.rn.f16x2.e4m3x2 %0, t;\n\t}" : "=r"(d) : "r"(x));
 return d;
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
 __half2 h = __floats2half2_rn(lo, hi);
 return *reinterpret_cast<uint32_t*>(&h);
}
__device__ __forceinline__ uint8_t to_e4m3(float x) {
 return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ void mma_f16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                    uint32_t b0, uint32_t b1) {
 asm volatile(
   "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
   "{%0,%1,%2,%3};\n"
   : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
   : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint4 lds128(const uint8_t* p) { return *reinterpret_cast<const uint4*>(p); }
__device__ __forceinline__ uint2 lds64(const uint8_t* p) { return *reinterpret_cast<const uint2*>(p); }
// V B-fragments: 16 keys from kb, head hk, dims 8g..8g+7
__device__ __forceinline__ void load_v_frags(const uint8_t* V, int kb, int hk, int g, int tig, uint32_t* b0,
                      uint32_t* b1) {
 const int ch = hk * 4 + (g >> 1), off = (g & 1) * 8;
 const int k0 = kb + 2 * tig;
 const uint2 v0 = lds64(V + k0 * ROWB + ((ch ^ (k0 & 7)) << 4) + off);
 const uint2 v1 = lds64(V + (k0 + 1) * ROWB + ((ch ^ ((k0 + 1) & 7)) << 4) + off);
 const uint2 v2 = lds64(V + (k0 + 8) * ROWB + ((ch ^ ((k0 + 8) & 7)) << 4) + off);
 const uint2 v3 = lds64(V + (k0 + 9) * ROWB + ((ch ^ ((k0 + 9) & 7)) << 4) + off);
 uint32_t x;
 x = prmt(v0.x, v1.x, 0x5140); b0[0] = cvt2(x); b0[1] = cvt2h(x);
 x = prmt(v0.x, v1.x, 0x7362); b0[2] = cvt2(x); b0[3] = cvt2h(x);
 x = prmt(v0.y, v1.y, 0x5140); b0[4] = cvt2(x); b0[5] = cvt2h(x);
 x = prmt(v0.y, v1.y, 0x7362); b0[6] = cvt2(x); b0[7] = cvt2h(x);
 x = prmt(v2.x, v3.x, 0x5140); b1[0] = cvt2(x); b1[1] = cvt2h(x);
 x = prmt(v2.x, v3.x, 0x7362); b1[2] = cvt2(x); b1[3] = cvt2h(x);
 x = prmt(v2.y, v3.y, 0x5140); b1[4] = cvt2(x); b1[5] = cvt2h(x);
 x = prmt(v2.y, v3.y, 0x7362); b1[6] = cvt2(x); b1[7] = cvt2h(x);
}
__device__ __forceinline__ void gpu_fence() {
 __threadfence();
}
__device__ __forceinline__ void red_f32(float* a, float x) {
 asm volatile("red.global.add.f32 [%0], %1;" ::"l"(a), "f"(x) : "memory");
}
__device__ __forceinline__ void red_v4(float* a, float x, float y, float z, float w) {
 asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(a), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
 asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
       : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void stsm_x4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
 asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
       : "memory");
}
#define PROF_INIT
#define PROF_MARK(k)
#define PROF_TILE
#define PROF_DUMP
// ---- wgmma helpers ----
__device__ __forceinline__ void fence_proxy_async() {
 asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_fence() {
 asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void wgmma_commit() {
 asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void wgmma_wait() {
 asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void reg_fence(float& r) { asm volatile("" : "+f"(r)::"memory"); }
// the same, A from smem
__device__ __forceinline__ void wgmma_m64n64k32_e4m3_ss(float* d, uint64_t da, uint64_t db, int scale_d) {
 asm volatile(
   "{\n.reg .pred p;\nsetp.ne.b32 p, %34, 0;\n"
   "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
   "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
   "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, "
   "%32, %33, p, 1, 1;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
    "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
    "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
    "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
   : "l"(da), "l"(db), "r"(scale_d));
}
// K-major, 64-byte rows, 64B swizzle
__device__ __forceinline__ uint64_t desc_sw64(uint32_t addr) {
 return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | ((uint64_t)2 << 62);
}
// D[64x72] += A[64x32] (registers) * B[72x32]^T (smem), e4m3: 32 + 4 accumulators
__device__ __forceinline__ void wgmma_m64n72k32_e4m3(float* d, float* e, const uint32_t* a, uint64_t desc) {
 asm volatile(
   "{\n"
   "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
   "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
   "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, "
   "{%36, %37, %38, %39}, %40, 1, 1, 1;\n}\n"
   : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
    "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
    "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
    "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]),
    "+f"(e[0]), "+f"(e[1]), "+f"(e[2]), "+f"(e[3])
   : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// floor(x / d) for 0 <= x < 2^24, 1 <= d < 2^24: float reciprocal + one correction step
__device__ __forceinline__ int fdiv_i(int x, int d) {
 const float rd = __fdividef(1.f, __int2float_rn(d));
 int q = __float2int_rz(__int2float_rn(x) * rd);
 const int r = x - q * d;
 q += (r >= d) - (r < 0);
 return q;
}
// as SGLang's rms_norm_gate
__device__ __forceinline__ float sigm(float x) {
 return __fdividef(1.f, 1.f + __expf(-x));
}
// Split merge with a fixed reference: every split adds o * 2^m and l * 2^m (m = its own log2 offset: its running max
// of the scaled scores, at most 8 above it with the lazy q_len-8 offset) into FP32 accumulators, with no exchange of
// maxima between splits. This is exact (no clamping, no flush) while |m| <= 88: then 2^m is a normal FP32 value and
// 2^m * l, 2^m * o stay below 2^125 for up to 2^20 keys (P <= 2^8, |v| <= 448 * v_scale <= 2^9 at v_scale <= 1). The
// scores are bounded by |q|_2 |k|_2 sm_scale qk_scale_factor log2(e): RMS-normed query (|q|_2 <= 8.5 after E4M3, no
// q-norm weight), K-normed cache keys (|k|_2 = 8 before E4M3), so |m| <= 8.5 * 8.5 * 0.987 ~ 72. Measured max |m| over
// all eval cases: 46.6 (1.9x margin to 88); crossing 88 needs |k|_2 >= 10.5 within ~10 degrees of a query (a
// > 10-sigma event per key). A split outside [-88, 88] traps instead of returning a wrong result.
__device__ __noinline__ void ref_fail() { __trap(); }
__device__ __forceinline__ float ref_guard(float m) {
 if (!(fabsf(m) <= 88.f)) ref_fail();
 return m;
}
// PDL: wait for the grid writing qkv before the first qkv read; let the next grid start early. No-ops without PDL.
__device__ __forceinline__ void pdl_wait() {
 asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_launch_dependents() {
 asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
// 32-bit offsets for qkv, the workspace and the caches (the host checks the sizes)
typedef int ix_t;
template <bool O32 = false> // true: caches < 4 GB known
__device__ __forceinline__ const uint8_t* cache_row(const uint8_t* base, const Params& p, int64_t row, int col_bytes) {
 if (O32 || p.off32) return base + (((uint32_t)row << p.lrb) + (uint32_t)col_bytes);
 return base + row * p.row_bytes + col_bytes;
}
// `for (e = tid; e < N; e += NTH)`, compile-time trip count, unrolled
template <int N, int NTH, class F>
__device__ __forceinline__ void tfor(int tid, F&& f) {
#pragma unroll
 for (int e0 = 0; e0 < N; e0 += NTH) {
  const int e = e0 + tid;
  if ((N % NTH) == 0 || e < N) f(e);
 }
}
// four floats / four f16 -> four e4m3 bytes (low first), saturating
__device__ __forceinline__ uint32_t e4m3x4f(float x0, float x1, float x2, float x3) {
 uint16_t lo, hi;
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(x0), "f"(x1));
 asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(x2), "f"(x3));
 return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ uint32_t pack_e4m3x4(uint32_t h01, uint32_t h23) {
 __half2_raw a, b;
 a.x = (unsigned short)(h01 & 0xffffu); a.y = (unsigned short)(h01 >> 16);
 b.x = (unsigned short)(h23 & 0xffffu); b.y = (unsigned short)(h23 >> 16);
 const uint32_t lo = __nv_cvt_halfraw2_to_fp8x2(a, __NV_SATFINITE, __NV_E4M3);
 const uint32_t hi = __nv_cvt_halfraw2_to_fp8x2(b, __NV_SATFINITE, __NV_E4M3);
 return (lo & 0xffffu) | (hi << 16);
}
__device__ __forceinline__ float quad_max(float v) {
 v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
 v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
 return v;
}
__device__ __forceinline__ float quad_sum(float v) {
 v += __shfl_xor_sync(0xffffffffu, v, 1);
 v += __shfl_xor_sync(0xffffffffu, v, 2);
 return v;
}
__device__ __forceinline__ float oct_sum(float v) {
 v += __shfl_xor_sync(0xffffffffu, v, 1);
 v += __shfl_xor_sync(0xffffffffu, v, 2);
 v += __shfl_xor_sync(0xffffffffu, v, 4);
 return v;
}
template <int L, bool F>
struct Smem {
 uint8_t k[Cfg<L, F>::STAGES * STAGE_BYTES];
 uint8_t v[Cfg<L, F>::STAGES * STAGE_BYTES];
 uint64_t mbar[8];
 uint64_t pbar[4]; // page-index slots landed
 int pgc; // page-index fills of earlier segments
 int vidx; // weighted partition slot, -1 = uniform
 alignas(128) int pidx[4][80]; // page indices of upcoming tiles
 uint64_t full[8]; // stage landed
 uint64_t empty[8]; // stage consumed (one arrival per consumer warp)
 uint64_t vtf[2]; // V^T slot written
 uint64_t vte[2]; // V^T slot read
 uint64_t qdone; // q staging read, S.kn / S.vn staged
 int claim[2]; // next unclaimed tile per KV head
 int nxt[4][2]; // each warpgroup's next tile
 int idx[2 * Cfg<L, F>::STAGES * TILE];
 // L == 1: raw bf16 q rows. L == 8: q staging, then per tile the f16 V copy or (FP8 PV, double buffered) V^T per
 // KV head: 72 rows (64 dims + 8 rows of ones for the row sums) x 64 keys, K-major, 64B swizzle
 alignas(1024) uint8_t kvq[(L == 1) ? L * 16 * 64 * 2 : 18432];
 // L == 8 FP8 PV: e4m3 queries per KV head (64 x 64)
 alignas(1024) uint8_t q8s[(L == 8) ? 8192 : 16];
 __device__ __forceinline__ __nv_bfloat16* qst() { return reinterpret_cast<__nv_bfloat16*>(kvq); }
 __nv_bfloat16 kvst[L * 4 * 64]; // raw k then v rows (2 heads) per token
 __nv_bfloat16 gst[L * 4 * 64]; // clusters: gate rows of this CTA's slice
 uint8_t kn[L * ROWB]; // new keys of the block, e4m3
 uint8_t vn[L * ROWB];
 float cs[L * 32];
 float sn[L * 32];
 float ifreq[32];
 float scl[4];
 long long cloc[L]; // cache rows of the block's tokens
 int flag;
 int sense; // coop barrier flag
 int cum[F ? MAXB + 1 : 1];
 int seg[F ? MAXSEG : 1][3];
 int nseg;
 int fcs, fce; // this CTA's key range
 // flat dynamic chunks: producer's segment list, queue of segments (seq, first key, end, copy; -1 = done)
 int pseg[F ? MAXSEG : 1][3];
 int pnseg, pchunk;
 int dq[F ? 16 : 1][4];
 uint64_t dqf[F ? 16 : 1];
 uint64_t dqe[F ? 16 : 1];
};
// Sum the nc workspace copies of one (row, 8-dim part) of request-pair bp, token j, head hh, and zero them.
template <int L, int NCF = 0>
__device__ __forceinline__ void sum_copies(const Params& p, const int bp, const int j, const int hh, const int part,
                     const bool act, float (&y)[8], float& lsum) {
 const int nc_ = NCF ? NCF : p.nc; // (NCF: the plan's copies, known)
 if (nc_ == 1) {
  if (act) {
   float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
   const float4 xa = __ldcg(reinterpret_cast<const float4*>(acc));
   const float4 xb = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
   const float lc = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
   y[0] += xa.x; y[1] += xa.y; y[2] += xa.z; y[3] += xa.w;
   y[4] += xb.x; y[5] += xb.y; y[6] += xb.z; y[7] += xb.w;
   lsum += lc;
   *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
   *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
   if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
  }
  return;
 }
 if (nc_ == 8) { // all loads in one round trip
  if (act) {
   float4 xa[8], xb[8];
   float lc[8];
#pragma unroll
   for (int c = 0; c < 8; ++c) {
    const float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
    xa[c] = __ldcg(reinterpret_cast<const float4*>(acc));
    xb[c] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
    lc[c] = __ldcg(p.ws_l + ((bp * 8 + c) * L + j) * 16 + hh);
   }
#pragma unroll
   for (int c = 0; c < 8; ++c) {
    y[0] += xa[c].x; y[1] += xa[c].y; y[2] += xa[c].z; y[3] += xa[c].w;
    y[4] += xb[c].x; y[5] += xb[c].y; y[6] += xb[c].z; y[7] += xb[c].w;
    lsum += lc[c];
    float* acc = p.ws_acc + ((ix_t)((bp * 8 + c) * L + j) * 16 + hh) * 64 + part * 8;
    *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
    *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (part == 0) p.ws_l[((bp * 8 + c) * L + j) * 16 + hh] = 0.f;
   }
  }
  return;
 }
#pragma unroll 1
 for (int c0 = 0; c0 < nc_; c0 += 4) {
  float4 xa[4], xb[4];
  float lc[4];
#pragma unroll
  for (int u = 0; u < 4; ++u) {
   const int c = c0 + u;
   xa[u] = make_float4(0.f, 0.f, 0.f, 0.f);
   xb[u] = make_float4(0.f, 0.f, 0.f, 0.f);
   lc[u] = 0.f;
   if (act && c < nc_) {
    const float* acc = p.ws_acc + ((ix_t)((bp * nc_ + c) * L + j) * 16 + hh) * 64 + part * 8;
    xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
    xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
    lc[u] = __ldcg(p.ws_l + ((bp * nc_ + c) * L + j) * 16 + hh);
   }
  }
#pragma unroll
  for (int u = 0; u < 4; ++u) {
   const int c = c0 + u;
   if (act && c < nc_) {
    y[0] += xa[u].x; y[1] += xa[u].y; y[2] += xa[u].z; y[3] += xa[u].w;
    y[4] += xb[u].x; y[5] += xb[u].y; y[6] += xb[u].z; y[7] += xb[u].w;
    lsum += lc[u];
    float* acc = p.ws_acc + ((ix_t)((bp * nc_ + c) * L + j) * 16 + hh) * 64 + part * 8;
    *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
    *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (part == 0) p.ws_l[((bp * nc_ + c) * L + j) * 16 + hh] = 0.f;
   }
  }
 }
}
// Last-CTA finalize, one workspace copy: sum, normalize, rmsnorm * sigmoid(gate), store, zero the workspace.
template <int L, int NT, int QF = -1>
__device__ __forceinline__ void fin_nc1(const Params& p, const int b, const int pair, const int bp, const float vscale,
                  const int dry) {
 const int tid = threadIdx.x;
 // loads of 2 passes first, then math and stores
 constexpr int PASSES = L * 16 / (NT / 8);
 constexpr int GP = PASSES >= 2 ? 2 : 1;
 const int part = tid & 7;
#pragma unroll 1
 for (int p0 = 0; p0 < PASSES; p0 += GP) {
  float4 xa[GP], xb[GP];
  float lc[GP];
  uint4 graw[GP];
#pragma unroll
  for (int u = 0; u < GP; ++u) {
   const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
   const int j = rr >> 4, hh = rr & 15;
   const float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
   xa[u] = __ldcg(reinterpret_cast<const float4*>(acc));
   xb[u] = __ldcg(reinterpret_cast<const float4*>(acc) + 1);
   lc[u] = __ldcg(p.ws_l + (bp * L + j) * 16 + hh);
   graw[u] = qkv_ld8<QF>(p, (ix_t)(b * QB_LT + QB_LOFF + QB_CJ(j)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
  }
#pragma unroll
  for (int u = 0; u < GP; ++u) {
   const int rr = (p0 + u) * (NT / 8) + (tid >> 3);
   const int j = rr >> 4, hh = rr & 15;
   float* acc = p.ws_acc + ((ix_t)(bp * L + j) * 16 + hh) * 64 + part * 8;
   if (!dry) {
    *reinterpret_cast<float4*>(acc) = make_float4(0.f, 0.f, 0.f, 0.f);
    *(reinterpret_cast<float4*>(acc) + 1) = make_float4(0.f, 0.f, 0.f, 0.f);
    if (part == 0) p.ws_l[(bp * L + j) * 16 + hh] = 0.f;
   }
   const float inv = lc[u] > 0.f ? __fdividef(vscale, lc[u]) : 0.f;
   float y[8] = {(xa[u].x * inv), (xa[u].y * inv), (xa[u].z * inv), (xa[u].w * inv),
          (xb[u].x * inv), (xb[u].y * inv), (xb[u].z * inv), (xb[u].w * inv)};
   float ss = 0.f;
#pragma unroll
   for (int e = 0; e < 8; ++e) ss += y[e] * y[e];
   ss = oct_sum(ss);
   const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
   const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw[u]);
   uint4 ov;
   uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    const float2 gt = __bfloat1622float2(g2[e]);
    const float s0 = sigm(gt.x), s1 = sigm(gt.y);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
    ow[e] = *reinterpret_cast<uint32_t*>(&r2);
   }
   if (!dry) if (QB_VALID(j)) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * QB_LT + QB_LOFF + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
 }
}
// rare new-row patch of the q_len 8 flat loop (out of line)
template <int L, int NT, bool PTR, class SM>
__device__ __noinline__ bool ws_patch_ni(SM* Sp, int i, int st, int start, int seq, int end, int tid) {
 SM& S = *Sp;
 const int t0 = start + i * TILE;
 const int lo = max(t0, seq), hi = min(t0 + TILE, end);
 if (lo < hi) {
  for (int e = tid; e < (hi - lo) * 8; e += NT) {
   const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
   const int sw = ((c ^ (r & 7)) << 4);
   *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
   *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
  }
  if (L == 8) fence_proxy_async();
 }
 return lo < hi;
}
// One (request b, KV pair) segment [start, end) of the request's key positions.
template <int L, bool FLAT, int ROLE, int MODE = 0>
__device__ __forceinline__ bool segment(const Params& p, Smem<L, FLAT>& S, const int b_, const int pair_, const bool first,
                    const int start_, const int end_, const int seq_, const int n_keys_,
                    const int copy_, const int chunk_, const int tb_ = 0, const int seq_real_ = 0,
                    const bool skip_init_ = false) {
 // false only when a speculative build's length missed (nothing global written: the caller re-runs it)
 // lane-0 broadcasts: provably warp-uniform
#define UNI(x) __shfl_sync(0xffffffffu, (x), 0)
 const int b = UNI(b_), pair = UNI(pair_), start = UNI(start_), end = UNI(end_), seq = UNI(seq_);
 const int n_keys = UNI(n_keys_), copy = UNI(copy_), chunk = UNI(chunk_), tb = UNI(tb_);
#undef UNI
 constexpr bool SPZ = FLAT && ((MODE & 32) != 0); // flat, page-1 layout (see SPZ in launch)
 constexpr int SPZ_F32 = (MODE & 64) ? 1 : 0;
 // tb: tiles already run by this CTA's pipeline (flat: stage ring and mbarrier phases span segments).
 // MODE: 1 plain split-KV, 2 clusters, 3 cooperative, 0 = run time (flat); | 4: every split holds at most one
 // tile (host-checked); | 8: speculative length. One build per mode, each with only its own epilogue.
 constexpr bool ONE = !FLAT && (MODE & 4) != 0;
 constexpr bool M_CL = false; // (no cluster plans)
 const bool M_COOP = (MODE & 3) == 0 ? p.coop != 0 : (MODE & 3) == 3;
 constexpr int NT = Cfg<L, FLAT>::NT;
 constexpr int STAGES = Cfg<L, FLAT>::STAGES;
 constexpr int IDX_SLOTS = 2 * STAGES;
 constexpr bool WS = KC<L, FLAT, MODE>::WS;
 const int tid = threadIdx.x, lane = tid & 31, warp = __shfl_sync(0xffffffffu, tid >> 5, 0);
 const int g = lane >> 2, tig = lane & 3;
 const int split = first ? 0 : 1;
 const int pairs = p.Hkv >> 1;
 const int bp = QB_BP;
 const int ntiles = ONE ? 1 : (end - start + TILE - 1) / TILE; // (ONE: CTAs without keys returned earlier)
 if constexpr (WS) {
  constexpr int NP = KC<L, FLAT, MODE>::NP;
  constexpr int PR = NP / 8; // rows per pass
  constexpr int PK = TILE / PR;
  if (!skip_init_) { // (first segment: set up at kernel start)
   if (ROLE == 2 && tid == 0) { // fresh phases (previous segment consumed every stage)
    for (int st = 0; st < STAGES; ++st) {
     mbar_init_n(&S.full[st], NP);
     mbar_init_n(&S.empty[st], NT);
    }
    mbar_fence_init();
   }
   __syncthreads();
  }
  if constexpr (ROLE == 1) {
   // ---- producer: chunk (q & 7) of rows (q >> 3) + PR*k of every tile, zeros past the range; the block's new
   // keys are patched in by the consumers
   const int q = tid - NT;
   const int ch = q & 7, r0 = q >> 3;
   const int* ptr = p.page_table + (ix_t)b * p.max_pages;
   const int cache_end = min(end, seq);
   int pg[PK];
   static_assert(PR % 8 == 0, "PFAST: the swizzle chunk is the same for all of a thread's rows");
   const bool pfast = (SPZ ? 1 : p.off32) && (SPZ ? 0 : p.lp) == 0;
   const uint32_t pcol = (uint32_t)(pair * 128 + ch * 16);
   const uint32_t pso = r0 * ROWB + ((ch ^ (r0 & 7)) << 4);
   // page indices by TMA on q_len 1 only (slower in the q_len 8 flat kernel)
   constexpr bool TMAPG_ON = (L == 1);
   // one box per tile, PD tiles ahead, PS slots
   constexpr int PS = 4, PD = 3;
   int pgb = 0;
   if constexpr (TMAPG_ON) {
     if (q == 0) {
      for (int st = 0; st < PS; ++st) mbar_init_n(&S.pbar[st], 1);
      mbar_fence_init();
     }
     asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory");
   }
   // 16-byte aligned window of page indices: stays inside the allocation (256-byte aligned, padded)
   const long long pt_total = (long long)p.B * p.max_pages;
   const long long pt_lim = (pt_total + 3) & -4;
   auto fetch_pages = [&](int x) {
    if (q == 0 && x < ntiles) {
     const int slot = (pgb + x) % PS;
     const long long e0 = (long long)b * p.max_pages + ((start + x * TILE) >> (SPZ ? 0 : p.lp));
     const long long w0 = e0 & -4;
     const long long w1 = min(pt_lim, (e0 + 64 + 3) & -4);
     const int bytes = (int)(w1 - w0) * 4;
     mbar_expect_tx(&S.pbar[slot], bytes);
     bulk_load(&S.pidx[slot][0], p.page_table + w0, bytes, &S.pbar[slot]);
    }
   };
   if constexpr (TMAPG_ON) {
    for (int x = 0; x < PD; ++x) fetch_pages(x);
   }
   auto load_pages_t = [&](int x, int* dst) {
    const int slot = (pgb + x) % PS;
    mbar_wait_full(&S.pbar[slot], ((pgb + x) / PS) & 1);
    const int fp = (start + x * TILE) >> (SPZ ? 0 : p.lp);
    const int dl = (int)(((long long)b * p.max_pages + fp) & 3);
#pragma unroll
    for (int k = 0; k < PK; ++k) {
     const int pos = start + x * TILE + r0 + PR * k;
     dst[k] = (pos < cache_end) ? S.pidx[slot][(pos >> (SPZ ? 0 : p.lp)) - fp + dl] : 0;
    }
   };
   auto load_pages = [&](int x, int* dst) {
#pragma unroll
    for (int k = 0; k < PK; ++k) {
     const int pos = start + x * TILE + r0 + PR * k;
     dst[k] = (x < ntiles && pos < cache_end) ? __ldg(ptr + (pos >> (SPZ ? 0 : p.lp))) : 0;
    }
   };
   if constexpr (!TMAPG_ON) load_pages(0, pg);
   for (int x = 0; x < ntiles; ++x) {
    const int st = (tb + x) % STAGES;
    int pgn[PK];
    if constexpr (TMAPG_ON) {
     fetch_pages(x + PD);
     load_pages_t(x, pg);
    } else {
     load_pages(x + 1, pgn);
    }
    if (tb + x >= STAGES) mbar_wait_full(&S.empty[st], (((tb + x) / STAGES) - 1) & 1);
    const uint32_t kb = smem_u32(S.k + st * STAGE_BYTES), vb = smem_u32(S.v + st * STAGE_BYTES);
    // common tiles (all rows cached, page size 1, caches < 4 GB): no per-row branches
    if (pfast && start + x * TILE + TILE <= cache_end) {
#pragma unroll
     for (int k = 0; k < PK; ++k) {
      const uint32_t off = ((uint32_t)pg[k] << p.lrb) + pcol;
      cp_async16(kb + pso + k * (PR * ROWB), p.k_cache + off, 16);
      cp_async16(vb + pso + k * (PR * ROWB), p.v_cache + off, 16);
     }
    } else
#pragma unroll
    for (int k = 0; k < PK; ++k) {
     const int r = r0 + PR * k;
     const int pos = start + x * TILE + r;
     const uint32_t so = r * ROWB + ((ch ^ (r & 7)) << 4);
     if (pos < cache_end) {
      if ((SPZ ? 1 : p.off32)) {
       const uint32_t off = ((((uint32_t)pg[k] << (SPZ ? 0 : p.lp)) + (uint32_t)(pos & ((SPZ ? 1 : p.P) - 1))) << p.lrb) + (uint32_t)(pair * 128 + ch * 16);
       cp_async16(kb + so, p.k_cache + off, 16);
       cp_async16(vb + so, p.v_cache + off, 16);
      } else
      {
       const int64_t off = (((int64_t)pg[k] << (SPZ ? 0 : p.lp)) + (pos & ((SPZ ? 1 : p.P) - 1))) * p.row_bytes + pair * 128 + ch * 16;
       cp_async16(kb + so, p.k_cache + off, 16);
       cp_async16(vb + so, p.v_cache + off, 16);
      }
     } else if (pos >= end) {
      cp_async16_zero(kb + so, p.k_cache);
      cp_async16_zero(vb + so, p.v_cache);
     }
    }
    cp_async_mbar_arrive(&S.full[st]);
    PROF_TILE;
    if constexpr (TMAPG_ON) {
     asm volatile("bar.sync 2, %0;\n" ::"n"(NP) : "memory"); // slot x % PS is free for tile x + PS
    } else {
#pragma unroll
     for (int k = 0; k < PK; ++k) pg[k] = pgn[k];
    }
   }
   PROF_DUMP;
    cp_wait<0>();
    __syncthreads(); // matches the consumers' end-of-segment barrier
   return true;
  }
 }
 if constexpr (ROLE != 1) {
 const int prow = tid >> 1, phalf = tid & 1;
 const int* pt_row = p.page_table + (ix_t)b * p.max_pages;
 const int part = tid & 7;
 // K/V copies: chunk (tid & 7) of rows (tid >> 3) + RPP*k; new-token rows from S.kn / S.vn; past the range: zero
 const int cchunk = tid & 7, crow0 = tid >> 3;
 constexpr int RPP = NT / 8;
 auto issue_kv = [&](int x, bool with_new) {
  const int st = x % STAGES;
  const int* idxs = &S.idx[(x % IDX_SLOTS) * TILE];
  bool generic = false; // st.shared into K: the wgmma needs a proxy fence
  // every row cached, page size 1, caches < 4 GB: no per-row branches (in-loop issues only)
  if (with_new && (SPZ ? 1 : p.off32) && (SPZ ? 0 : p.lp) == 0 && start + x * TILE + TILE <= min(end, seq)) {
   const uint32_t kst = smem_u32(S.k + st * STAGE_BYTES), vst = smem_u32(S.v + st * STAGE_BYTES);
   const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
#pragma unroll
   for (int k = 0; k < TILE / RPP; ++k) {
    const int r = crow0 + RPP * k;
    const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
    const uint32_t off = ((uint32_t)idxs[r] << p.lrb) + col;
    cp_async16(kst + so, p.k_cache + off, 16);
    cp_async16(vst + so, p.v_cache + off, 16);
   }
   return;
  }
#pragma unroll
  for (int k = 0; k < TILE / RPP; ++k) {
   const int r = crow0 + RPP * k;
   const int pos = start + x * TILE + r;
   const int sw = ((cchunk ^ (r & 7)) << 4);
   uint8_t* dk = S.k + st * STAGE_BYTES + r * ROWB + sw;
   uint8_t* dv = S.v + st * STAGE_BYTES + r * ROWB + sw;
   if (pos < end && pos < QB_PRE_LIMIT(with_new)) {
    if ((SPZ ? 1 : p.off32)) {
     const uint32_t off = ((((uint32_t)idxs[r] << (SPZ ? 0 : p.lp)) + (uint32_t)(pos & ((SPZ ? 1 : p.P) - 1))) << p.lrb) + (uint32_t)(pair * 128 + cchunk * 16);
     cp_async16(smem_u32(dk), p.k_cache + off, 16);
     cp_async16(smem_u32(dv), p.v_cache + off, 16);
    } else
    {
     const int64_t row = ((int64_t)idxs[r] << (SPZ ? 0 : p.lp)) + (pos & ((SPZ ? 1 : p.P) - 1));
     const int64_t off = row * p.row_bytes + pair * 128 + cchunk * 16;
     cp_async16(smem_u32(dk), p.k_cache + off, 16);
     cp_async16(smem_u32(dv), p.v_cache + off, 16);
    }
   } else if (pos < end) {
    if (with_new) {
     *reinterpret_cast<uint4*>(dk) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
     *reinterpret_cast<uint4*>(dv) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
     generic = true;
    }
   } else { // past the range: masked out of S; V must be finite (P = 0 times V)
    *reinterpret_cast<uint4*>(dk) = make_uint4(0, 0, 0, 0);
    *reinterpret_cast<uint4*>(dv) = make_uint4(0, 0, 0, 0);
   }
  }
  if (L == 8 && generic) fence_proxy_async();
 };
 auto issue_idx = [&](int y) {
  if (phalf == 0 && prow < TILE && y < ntiles) {
   const int pos = start + y * TILE + prow;
   if (pos < end && pos < seq) cp_async4(smem_u32(&S.idx[(y % IDX_SLOTS) * TILE + prow]), pt_row + (pos >> (SPZ ? 0 : p.lp)));
  }
 };
 auto ws_patch = [&](int i, int st) { // the block's new rows (positions >= seq) into tile i's stage
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
   for (int e = tid; e < (hi - lo) * 8; e += NT) {
    const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
    const int sw = ((c ^ (r & 7)) << 4);
    *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
    *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
   }
   if (L == 8) fence_proxy_async();
  }
  return lo < hi;
 };
 auto ws_acquire = [&](int i, int st) {
  mbar_wait_full(&S.full[st], ((tb + i) / STAGES) & 1);
  const int t0 = start + i * TILE;
  const int lo = max(t0, seq), hi = min(t0 + TILE, end);
  if (lo < hi) {
   for (int e = tid; e < (hi - lo) * 8; e += NT) {
    const int pos = lo + (e >> 3), c = e & 7, r = pos - t0;
    const int sw = ((c ^ (r & 7)) << 4);
    *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + c * 16);
    *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + c * 16);
   }
   if (L == 8) fence_proxy_async();
  }
  return lo < hi;
 };
 // ---- 1. page indices of the first STAGES-1 tiles; raw q / k / v rows into registers ----
 int tidL = tid, partL = part;
 constexpr int QPASS = L * 16 / RPP;
 const bool has_new = end > seq;
 constexpr int KPASS = (L * 4 + RPP - 1) / RPP;
 constexpr bool QDIR = L == 8 && !WS;
 constexpr bool IDXF = !WS;
 constexpr int QCH = (L * 16 * 8 + NT - 1) / NT, KCH = (L * 4 * 8 + NT - 1) / NT;
 constexpr bool DIRECT_F32_STAGE = FLAT && (L == 8);
 float4 fq[DIRECT_F32_STAGE ? 1 : QCH][2], fkv[DIRECT_F32_STAGE ? 1 : KCH][2];
 const bool f32s = (SPZ ? SPZ_F32 : p.qf32);
 constexpr bool PWB = !FLAT && VJA_PW;
 {
 if constexpr (!WS) {
#pragma unroll
  for (int y = 0; y < STAGES - 1; ++y) issue_idx(y);
 }
 if constexpr (L == 1 && !FLAT && MODE == 1) { // LPF: page-table lines of the late wave into L2
  unsigned nsm;
  asm("mov.u32 %0, %%nsmid;" : "=r"(nsm));
  const int id = (int)(blockIdx.x + gridDim.x * blockIdx.y);
  const int k = 1 + (tid >> 4), ln = tid & 15;
  if (id < (int)nsm && k <= 2) {
   const int t = id + k * (int)nsm;
   const int bt = t / (int)gridDim.x, st2 = t - bt * (int)gridDim.x;
   if (bt < (int)gridDim.y) {
    const int sq = __ldg(p.seq_lens + bt);
    const int lo2 = p.window ? max(0, sq + 1 - p.window) : 0;
    const int nk = sq + 1 - lo2;
    const int ntl = ((nk + 63) >> 6) + p.n_splits - 1;
    const int ch2 = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
    const int s0 = lo2 + st2 * ch2, ce = min(min(sq + 1, s0 + ch2), sq);
    if (ce > s0) {
     const long long e0 = (long long)bt * p.max_pages + (s0 >> p.lp), e1 = (long long)bt * p.max_pages + ((ce - 1) >> p.lp);
     const long long l = (e0 >> 5) + ln;
     if (l <= (e1 >> 5)) asm volatile("cp.async.bulk.prefetch.L2.global [%0], 128;" ::"l"(p.page_table + (l << 5)) : "memory");
    }
   }
  }
 }
 if constexpr (!FLAT && VJA_PW) {
 // small per-call constants, staged with the same group
 if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
 else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
 else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
 else if (!FLAT && M_COOP && tidL == 10) // coop barrier flag / epoch
  cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
 else if (tidL >= 16 && tidL < 16 + L) {
  const int jj = tidL - 16;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * QB_LT + QB_LOFF + QB_CJ(jj)));
 }
 }
 cp_commit();
 if (!WS && (MODE & 8)) { // (speculative builds) late tid copy: keeps the math below after the page-index copies
  asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidL));
  partL = tidL & 7;
 }
 // VJA_PW (per-request): page indices, constants and the cached rows' K/V copies go out BEFORE griddepcontrol.wait
 // (step inputs, not the qkv GEMM's output); q / new k,v rows are loaded after the wait
 if constexpr (PWB) {
 } else {
 pdl_wait(); // qkv is the preceding kernel's output; nothing above reads or writes it
 // raw q rows. F32OK: FP32 rows into registers, rounded into the bf16 staging after the K/V copies issue
 if (f32s) {
  if constexpr (DIRECT_F32_STAGE) {
#pragma unroll
   for (int c = 0; c < QCH; ++c) {
    const int e = tidL + c * NT;
    if (e < L * 16 * 8) {
     const int rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
     const float4* f = reinterpret_cast<const float4*>(p.qkvf + (long long)(b * QB_LT + QB_LOFF + QB_CJ(j)) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8);
     *reinterpret_cast<uint4*>(&S.qst()[rr * 64 + ch * 8]) = cvt_bf8(f[0], f[1]);
    }
   }
   if (has_new) {
#pragma unroll
    for (int c = 0; c < KCH; ++c) {
     const int e = tidL + c * NT;
     if (e < L * 4 * 8) {
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      const float4* f = reinterpret_cast<const float4*>(p.qkvf + (long long)(b * QB_LT + QB_LOFF + QB_CJ(jj)) * p.ld_qkv + col);
      *reinterpret_cast<uint4*>(&S.kvst[rr * 64 + ch * 8]) = cvt_bf8(f[0], f[1]);
     }
    }
   }
  } else {
#pragma unroll
   for (int c = 0; c < QCH; ++c) {
    const int e = tidL + c * NT;
    if (e < L * 16 * 8) {
     const int rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
     const float4* f = reinterpret_cast<const float4*>(p.qkvf + (long long)(b * QB_LT + QB_LOFF + QB_CJ(j)) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8);
     fq[c][0] = f[0]; fq[c][1] = f[1];
    }
   }
   if (has_new) {
#pragma unroll
    for (int c = 0; c < KCH; ++c) {
     const int e = tidL + c * NT;
     if (e < L * 4 * 8) {
      const int rr = e >> 3, ch = e & 7;
      const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
      const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
      const float4* f = reinterpret_cast<const float4*>(p.qkvf + (long long)(b * QB_LT + QB_LOFF + QB_CJ(jj)) * p.ld_qkv + col);
      fkv[c][0] = f[0]; fkv[c][1] = f[1];
     }
    }
   }
  }
 } else {
 tfor<L * 16 * 8, NT>(tidL, [&](int e) {
  const int rr = e >> 3, ch = e & 7;
  const int j = rr >> 4, hh = rr & 15;
  cp_async16(smem_u32(&S.qst()[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * QB_LT + QB_LOFF + QB_CJ(j)) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8, 16);
 });
 if (has_new) {
  tfor<L * 4 * 8, NT>(tidL, [&](int e) {
   const int rr = e >> 3, ch = e & 7;
   const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
   const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
   cp_async16(smem_u32(&S.kvst[rr * 64 + ch * 8]), p.qkv + (ix_t)(b * QB_LT + QB_LOFF + QB_CJ(jj)) * p.ld_qkv + col, 16);
  });
 }
 }
 if (tidL < 8) cp_async16(smem_u32(&S.ifreq[tidL * 4]), p.inv_freq + tidL * 4, 16);
 else if (tidL == 8) cp_async4(smem_u32(&S.scl[0]), p.k_scale);
 else if (tidL == 9) cp_async4(smem_u32(&S.scl[1]), p.v_scale);
 else if (!FLAT && M_COOP && tidL == 10) // coop barrier flag / epoch
  cp_async4(smem_u32(&S.sense), p.ws_cnt + 24576 + bp);
 else if (tidL >= 16 && tidL < 16 + L) {
  const int jj = tidL - 16;
  asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(&S.cloc[jj])), "l"(p.cache_loc + b * QB_LT + QB_LOFF + QB_CJ(jj)));
 }
 cp_commit();
 if (split == 0 && (FLAT || !M_CL)) { // warm L2 with the gate rows for the last CTA
  tfor<L * 16, NT>(tidL, [&](int e) {
   const void* gp = qkv_addr<SPZ ? SPZ_F32 : -1>(p, (long long)(b * QB_LT + QB_LOFF + QB_CJ(e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64);
   asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
   if ((SPZ ? SPZ_F32 : p.qf32)) asm volatile("prefetch.global.L2 [%0];" ::"l"((const char*)gp + 128));
  });
 }
 }
 // ---- 2. K/V of the first STAGES-1 tiles in flight as soon as their page indices land ----
 cp_wait<(IDXF && !PWB) ? 1 : 0>();
 csync<WS, NT>();
 if constexpr (!FLAT && (MODE & 8) != 0) {
  // ranges and page indices used the speculated length; on a miss nothing global has been written: drain the
  // copies and let the caller redo the segment with the real length
  if (seq_real_ != seq) {
   cp_wait<0>();
   __syncthreads();
   return false;
  }
 }
 if constexpr (!WS) {
  constexpr int PRE = STAGES - 1;
  bool one = false;
  // a CTA with a single fully cached tile: straight-line copies, then the commits the group count expects
  if (ONE && (SPZ ? 1 : p.off32) && (SPZ ? 0 : p.lp) == 0) {
   one = true;
   const uint32_t kst = smem_u32(S.k), vst = smem_u32(S.v);
   const uint32_t col = (uint32_t)(pair * 128 + cchunk * 16);
   const int cend = min(end, QB_PRE_LIMIT(false));
#pragma unroll
   for (int k = 0; k < TILE / RPP; ++k) {
    const int r = crow0 + RPP * k;
    const uint32_t so = r * ROWB + ((cchunk ^ (r & 7)) << 4);
     // cached rows copy, rows past the range zero-fill (V must be finite), new rows skipped (patch pass)
     const int pr = start + r;
     const bool cached = pr < cend;
     const bool doit = cached || pr >= end;
     const uint32_t off = ((uint32_t)S.idx[r] << p.lrb) + col;
     cp_async16_pred(kst + so, p.k_cache + off, cached ? 16 : 0, doit);
     cp_async16_pred(vst + so, p.v_cache + off, cached ? 16 : 0, doit);
   }
#pragma unroll
   for (int k = 0; k < STAGES - 1; ++k) cp_commit();
  }
  if (!one) {
#pragma unroll
  for (int k = 0; k < STAGES - 1; ++k) {
   if (k < PRE && k < ntiles) issue_kv(k, false);
   issue_idx(k + STAGES - 1);
   if (k < PRE - 1 || k == STAGES - 2) cp_commit();
  }
  }
 }
 }
 constexpr bool Q1_FAST = PWB && (L == 1) && !WS;
 uint4 qv_reg = make_uint4(0, 0, 0, 0), kvv_reg = make_uint4(0, 0, 0, 0);
 if constexpr (Q1_FAST) {
  if ((SPZ ? 0 : p.rope)) {
   if (tidL < 32) {
    const float ang = (float)seq * S.ifreq[tidL];
    float sv, cv;
    const float kq = rintf(ang * 0.15915493667125702f);
    float rr = fmaf(-kq, 6.25f, ang);
    rr = fmaf(-kq, 0.03318530693650246f, rr);
    rr = fmaf(-kq, 2.430837753308879e-10f, rr);
    __sincosf(rr, &sv, &cv);
    S.cs[tidL] = cv;
    S.sn[tidL] = sv;
   }
   csync<WS, NT>();
  }
  pdl_wait();
  if (p.trig == 1) pdl_launch_dependents();
  if (split == 0 && !M_CL && tidL < 16) {
   const void* gp = qkv_addr<SPZ ? SPZ_F32 : -1>(p, (long long)(b * QB_LT + QB_LOFF) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + tidL) * 64);
   asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
   if ((SPZ ? SPZ_F32 : p.qf32)) asm volatile("prefetch.global.L2 [%0];" ::"l"((const char*)gp + 128));
  }
  const int hh_q = tidL >> 3;
  const long long qoff = (long long)(b * QB_LT + QB_LOFF) * p.ld_qkv + (16 * pair + hh_q) * 64 + partL * 8;
  qv_reg = qkv_ld8<SPZ ? SPZ_F32 : -1>(p, qoff);
  if (has_new && tidL < 32) {
   const int rr_k = tidL >> 3, kind_k = rr_k >> 1, hh_k = rr_k & 1;
   const int col_k = (kind_k == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh_k) * 64 + partL * 8;
   kvv_reg = qkv_ld8<SPZ ? SPZ_F32 : -1>(p, (long long)(b * QB_LT + QB_LOFF) * p.ld_qkv + col_k);
  }
 } else if constexpr (PWB) {
  pdl_wait(); // qkv is the preceding kernel's output
  if (p.trig == 1) pdl_launch_dependents();
 if (split == 0 && (FLAT || !M_CL)) { // warm L2 with the gate rows for the last CTA
   tfor<L * 16, NT>(tidL, [&](int e) {
    const void* gp = qkv_addr<SPZ ? SPZ_F32 : -1>(p, (long long)(b * QB_LT + QB_LOFF + QB_CJ(e >> 4)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + (e & 15)) * 64);
    asm volatile("prefetch.global.L2 [%0];" ::"l"(gp));
    if ((SPZ ? SPZ_F32 : p.qf32)) asm volatile("prefetch.global.L2 [%0];" ::"l"((const char*)gp + 128));
   });
  }
#pragma unroll
  for (int c = 0; c < QCH; ++c) {
   const int e = tidL + c * NT;
   if (e < L * 16 * 8) {
    const int rr = e >> 3, ch = e & 7, j = rr >> 4, hh = rr & 15;
    fq[c][0] = make_float4(0.f, 0.f, 0.f, 0.f);
    const long long off = (long long)(b * QB_LT + QB_LOFF + QB_CJ(j)) * p.ld_qkv + (16 * pair + hh) * 64 + ch * 8;
    if ((SPZ ? SPZ_F32 : p.qf32)) { const float4* f = reinterpret_cast<const float4*>(p.qkvf + off); fq[c][0] = f[0]; fq[c][1] = f[1]; }
    else { const uint4 u = *reinterpret_cast<const uint4*>(p.qkv + off); fq[c][0] = *reinterpret_cast<const float4*>(&u); }
   }
  }
  if (has_new) {
#pragma unroll
   for (int c = 0; c < KCH; ++c) {
    const int e = tidL + c * NT;
    if (e < L * 4 * 8) {
     const int rr = e >> 3, ch = e & 7;
     const int kind = rr / (2 * L), jj = (rr % (2 * L)) >> 1, hh = rr & 1;
     const int col = (kind == 0 ? p.Hq : p.Hq + p.Hkv) * 64 + (2 * pair + hh) * 64 + ch * 8;
     const long long off = (long long)(b * QB_LT + QB_LOFF + QB_CJ(jj)) * p.ld_qkv + col;
     if ((SPZ ? SPZ_F32 : p.qf32)) { const float4* f = reinterpret_cast<const float4*>(p.qkvf + off); fkv[c][0] = f[0]; fkv[c][1] = f[1]; }
     else { const uint4 u = *reinterpret_cast<const uint4*>(p.qkv + off); fkv[c][0] = *reinterpret_cast<const float4*>(&u); }
    }
   }
  }
#pragma unroll
  for (int c = 0; c < QCH; ++c) {
   const int e = tidL + c * NT;
   if (e < L * 16 * 8) *reinterpret_cast<uint4*>(&S.qst()[(e >> 3) * 64 + (e & 7) * 8]) =
     (SPZ ? SPZ_F32 : p.qf32) ? cvt_bf8(fq[c][0], fq[c][1]) : *reinterpret_cast<const uint4*>(&fq[c][0]);
  }
  if (has_new) {
#pragma unroll
   for (int c = 0; c < KCH; ++c) {
    const int e = tidL + c * NT;
    if (e < L * 4 * 8) *reinterpret_cast<uint4*>(&S.kvst[(e >> 3) * 64 + (e & 7) * 8]) =
      (SPZ ? SPZ_F32 : p.qf32) ? cvt_bf8(fkv[c][0], fkv[c][1]) : *reinterpret_cast<const uint4*>(&fkv[c][0]);
   }
  }
  csync<WS, NT>();
 } else if (!DIRECT_F32_STAGE && f32s) {
#pragma unroll
  for (int c = 0; c < QCH; ++c) {
   const int e = tidL + c * NT;
   if (e < L * 16 * 8) *reinterpret_cast<uint4*>(&S.qst()[(e >> 3) * 64 + (e & 7) * 8]) = cvt_bf8(fq[c][0], fq[c][1]);
  }
  if (has_new) {
#pragma unroll
   for (int c = 0; c < KCH; ++c) {
    const int e = tidL + c * NT;
    if (e < L * 4 * 8) *reinterpret_cast<uint4*>(&S.kvst[(e >> 3) * 64 + (e & 7) * 8]) = cvt_bf8(fkv[c][0], fkv[c][1]);
   }
  }
 }
 if constexpr (IDXF && !PWB) {
  cp_wait<STAGES - 1>();
  csync<WS, NT>();
 }
 // ---- 3. while they load: RoPE table, queries, the block's new keys / values ----
 if constexpr (!Q1_FAST) {
  if ((SPZ ? 0 : p.rope)) {
   tfor<L * 32, NT>(tidL, [&](int e) {
    const int j = e >> 5, i = e & 31;
    const float ang = (float)(seq + j) * S.ifreq[i]; // fp32 angle, as the reference
    float sv, cv;
    const float kq = rintf(ang * 0.15915493667125702f);
    float rr = fmaf(-kq, 6.25f, ang);
    rr = fmaf(-kq, 0.03318530693650246f, rr);
    rr = fmaf(-kq, 2.430837753308879e-10f, rr);
    __sincosf(rr, &sv, &cv);
    S.cs[e] = cv;
    S.sn[e] = sv;
   });
  }
  csync<WS, NT>();
 }
 const float kscale = S.scl[0], vscale = S.scl[1];
 const float sl2 = p.scale_log2 * kscale;
 if constexpr (QDIR) {
  // (q_len 8, QDIRECT): four threads per query row, 16 dims each
  constexpr int RP4 = NT / 4;
  constexpr int QP4 = L * 16 / RP4;
  const int q4 = tidL & 3;
#pragma unroll
  for (int ps = 0; ps < QP4; ++ps) {
   const int rr = ps * RP4 + (tidL >> 2);
   const int j = rr >> 4, hh = rr & 15;
   const uint4 qa = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16]);
   const uint4 qb = *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + q4 * 16 + 8]);
   const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&qa);
   const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&qb);
   float x[16];
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    const float2 fa = __bfloat1622float2(ha[e]);
    const float2 fb = __bfloat1622float2(hb[e]);
    x[2 * e] = fa.x; x[2 * e + 1] = fa.y;
    x[8 + 2 * e] = fb.x; x[8 + 2 * e + 1] = fb.y;
   }
   float ss = 0.f;
#pragma unroll
   for (int e = 0; e < 16; ++e) ss += x[e] * x[e];
   ss += __shfl_xor_sync(0xffffffffu, ss, 1);
   ss += __shfl_xor_sync(0xffffffffu, ss, 2);
   const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
   for (int e = 0; e < 16; ++e) x[e] *= r;
   if ((SPZ ? 0 : p.rope)) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
     const int i = q4 * 8 + e;
     const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
     const float a0 = x[2 * e], a1 = x[2 * e + 1];
     x[2 * e] = a0 * c - a1 * sn;
     x[2 * e + 1] = a0 * sn + a1 * c;
    }
   }
   const int hk4 = hh >> 3, gg4 = hh & 7;
   const int r4 = j * 8 + gg4, kb = q4 * 16;
   *reinterpret_cast<uint4*>(S.q8s + hk4 * 4096 + r4 * 64 + (((kb >> 4) ^ ((r4 >> 1) & 3)) << 4)) =
     make_uint4(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]),
          e4m3x4f(x[8], x[9], x[10], x[11]), e4m3x4f(x[12], x[13], x[14], x[15]));
  }
 } else
#pragma unroll
 for (int ps = 0; ps < QPASS; ++ps) {
  const int rr = ps * RPP + (tidL >> 3);
  const int j = rr >> 4, hh = rr & 15;
  const uint4 qv = Q1_FAST ? qv_reg : *reinterpret_cast<const uint4*>(&S.qst()[rr * 64 + partL * 8]);
  const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&qv);
  float x[8];
#pragma unroll
  for (int e = 0; e < 4; ++e) {
   const float2 f = __bfloat1622float2(h2[e]);
   x[2 * e] = f.x;
   x[2 * e + 1] = f.y;
  }
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
  ss = oct_sum(ss);
  const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
  for (int e = 0; e < 8; ++e) x[e] *= r;
  if ((SPZ ? 0 : p.rope)) {
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    const int i = partL * 4 + e;
    const float c = S.cs[j * 32 + i], sn = S.sn[j * 32 + i];
    const float a0 = x[2 * e], a1 = x[2 * e + 1];
    x[2 * e] = a0 * c - a1 * sn;
    x[2 * e + 1] = a0 * sn + a1 * c;
   }
  }
  // f16 query pre-scaled to log2 units, staged in the free last stage
  uint4 qw;
  uint32_t* qwp = reinterpret_cast<uint32_t*>(&qw);
  // (q_len 8: e4m3 query kept unit-RMS like SGLang -- kv-scale pre-scaling would hit e4m3 subnormals -- and the
  // scores scaled instead)
  const float qsc = (L == 8) ? 1.f : sl2;
  const int hk = hh >> 3, gg = hh & 7;
  if constexpr (QDIR) {
   // straight to the e4m3 A tile of the SS QK^T wgmma
   const int r = j * 8 + gg, kb = partL * 8;
   *reinterpret_cast<uint2*>(S.q8s + hk * 4096 + r * 64 + (((kb >> 4) ^ ((r >> 1) & 3)) << 4) + (kb & 15)) =
     make_uint2(e4m3x4f(x[0], x[1], x[2], x[3]), e4m3x4f(x[4], x[5], x[6], x[7]));
   continue;
  }
#pragma unroll
  for (int e = 0; e < 4; ++e) qwp[e] = pack_h2(x[2 * e] * qsc, x[2 * e + 1] * qsc);
  if constexpr (L == 1) { const uint32_t t1 = qwp[1]; qwp[1] = qwp[2]; qwp[2] = t1; }
  if constexpr (WS) {
   *reinterpret_cast<uint4*>(S.kvq + rr * 128 + partL * 16) = qw;
  } else {
   uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
   *reinterpret_cast<uint4*>(qs + (j * 8 + gg) * 128 + partL * 16) = qw;
  }
 }
 if constexpr (QDIR) fence_proxy_async();
 if (has_new) {
#pragma unroll
  for (int ps = 0; ps < KPASS; ++ps) {
   const int rr = ps * RPP + (tidL >> 3);
   const bool live = rr < L * 4;
   const int kind = rr / (2 * L);
   const int jj = (rr % (2 * L)) >> 1, hh = rr & 1;
   float x[8];
   const uint4 kvv = Q1_FAST ? kvv_reg : (live ? *reinterpret_cast<const uint4*>(&S.kvst[rr * 64 + partL * 8]) : make_uint4(0, 0, 0, 0));
   const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&kvv);
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    const float2 f = __bfloat1622float2(h2[e]);
    x[2 * e] = f.x;
    x[2 * e + 1] = f.y;
   }
   float ss = 0.f;
#pragma unroll
   for (int e = 0; e < 8; ++e) ss += x[e] * x[e];
   ss = oct_sum(ss);
   float sc;
   if (kind == 0) {
    const float r = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
#pragma unroll
    for (int e = 0; e < 8; ++e) x[e] *= r;
    if ((SPZ ? 0 : p.rope) && live) {
#pragma unroll
     for (int e = 0; e < 4; ++e) {
      const int i = partL * 4 + e;
      const float c = S.cs[jj * 32 + i], sn = S.sn[jj * 32 + i];
      const float a0 = x[2 * e], a1 = x[2 * e + 1];
      x[2 * e] = a0 * c - a1 * sn;
      x[2 * e + 1] = a0 * sn + a1 * c;
     }
    }
    sc = __fdividef(1.f, kscale); // MUFU.RCP: exact for the power-of-two scales
   } else {
    sc = __fdividef(1.f, vscale);
   }
   if (live) {
    uint32_t w0 = 0, w1 = 0;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
     w0 |= (uint32_t)to_e4m3(x[e] * sc) << (8 * e);
     w1 |= (uint32_t)to_e4m3(x[4 + e] * sc) << (8 * e);
    }
    uint8_t* dst = (kind == 0 ? S.kn : S.vn) + jj * ROWB + hh * 64 + partL * 8;
    *reinterpret_cast<uint2*>(dst) = make_uint2(w0, w1);
    const int pos = seq + jj;
    if (pos >= start && pos < end && QB_VALID(jj) && !QB_NOWRITE) {
     const int64_t row = S.cloc[jj];
     uint8_t* g8 = const_cast<uint8_t*>(cache_row<SPZ>(kind == 0 ? p.k_cache : p.v_cache, p, row, (2 * pair + hh) * 64 + partL * 8));
     *reinterpret_cast<uint2*>(g8) = make_uint2(w0, w1);
    }
   }
  }
 }
 csync<WS, NT>();
 if (!WS && (has_new || QB_PATCH_PRE)) {
  // new-token rows of the tiles already issued (QBC: and the earlier blocks' rows, from the cache after the wait)
  for (int x = 0; x < (STAGES - 1) && x < ntiles; ++x) {
   const int st = x % STAGES;
#pragma unroll
   for (int k = 0; k < TILE / RPP; ++k) {
    const int r = crow0 + RPP * k;
    const int pos = start + x * TILE + r;
    if (pos >= seq && pos < end) {
     const int sw = ((cchunk ^ (r & 7)) << 4);
     *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.kn + (pos - seq) * ROWB + cchunk * 16);
     *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = *reinterpret_cast<const uint4*>(S.vn + (pos - seq) * ROWB + cchunk * 16);
    }
#ifdef VJA_QBC
    else if (pos >= seq - QB_LOFF && pos < seq && pos < end) {
     const int sw = ((cchunk ^ (r & 7)) << 4);
     const int64_t row = ((int64_t)S.idx[(x % IDX_SLOTS) * TILE + r] << p.lp) + (pos & (p.P - 1));
     *reinterpret_cast<uint4*>(S.k + st * STAGE_BYTES + r * ROWB + sw) = __ldcg(reinterpret_cast<const uint4*>(cache_row(p.k_cache, p, row, pair * 128 + cchunk * 16)));
     *reinterpret_cast<uint4*>(S.v + st * STAGE_BYTES + r * ROWB + sw) = __ldcg(reinterpret_cast<const uint4*>(cache_row(p.v_cache, p, row, pair * 128 + cchunk * 16)));
    }
#endif
   }
  }
  if (L == 8) fence_proxy_async(); // read by the QK wgmma
 }
 // ---- consumer state ----
 constexpr int MT = 1;
 constexpr int NROW = (L == 1) ? 1 : 2;
 const int hk = __shfl_sync(0xffffffffu, (L == 1) ? (warp & 1) : ((warp & 7) >> 2), 0); // L==8: warpgroup = KV head
 const int wsub = __shfl_sync(0xffffffffu, (L == 1) ? (warp >> 1) : (warp & 3), 0); // L==1: key half; L==8: m-tile
 // QS4 (MODE | 128, QB build): q_len <= 4, token w on warp w's first rows, its second rows padding
 constexpr bool q4 = FLAT && L == 8 && WS && (MODE & 128) != 0;
 const int wgi = hk;
 float o[MT][8][4];
#pragma unroll
 for (int mt = 0; mt < MT; ++mt)
#pragma unroll
  for (int t = 0; t < 8; ++t)
#pragma unroll
   for (int e = 0; e < 4; ++e) o[mt][t][e] = 0.f;
 float m_r[NROW], l_r[NROW];
#pragma unroll
 for (int r = 0; r < NROW; ++r) { m_r[r] = -INFINITY; l_r[r] = 0.f; }
 // tiles with no window / causal / range edge skip the mask
 const int lo_all = (L == 1 || !(SPZ ? 0 : p.window)) ? start : max(start, seq + (L - 1) - (SPZ ? 0 : p.window) + 1);
 const int hi_all = __shfl_sync(0xffffffffu, min(end - 1, seq), 0);
 if constexpr (L == 1) {
 // Q A-fragments (f16, log2 units): dims 16*tig + 4*ks + {0,1} (a0), + {2,3} (a2); K B-fragments alike
 uint32_t qa[4][2];
 {
  const uint8_t* qs = WS ? S.kvq + hk * 8 * 128 : (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
  const uint4 l0 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig);
  const uint4 l1 = *reinterpret_cast<const uint4*>(qs + g * 128 + 32 * tig + 16);
  // (words stored in order 0, 2, 1, 3)
  qa[0][0] = l0.x; qa[0][1] = l0.y; qa[1][0] = l0.z; qa[1][1] = l0.w;
  qa[2][0] = l1.x; qa[2][1] = l1.y; qa[3][0] = l1.z; qa[3][1] = l1.w;
 }
 for (int i = 0; i < ntiles; ++i) {
  if constexpr (WS) {
   if (ws_acquire(i, (tb + i) % STAGES)) csync<WS, NT>();
  } else {
   cp_wait<STAGES - 2>();
   __syncthreads();
   if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
   issue_idx(i + 2 * STAGES - 2);
   cp_commit();
  }
  const uint8_t* K = S.k + ((tb + i) % STAGES) * STAGE_BYTES;
  const uint8_t* V = S.v + ((tb + i) % STAGES) * STAGE_BYTES;
  const int t0 = start + i * TILE;
  const bool interior = (t0 >= lo_all) && (t0 + TILE - 1 <= hi_all);
  // warp: kv head hk, keys [32*wsub, 32*wsub+32)
  float s[4][4];
  uint32_t kw[4][4];
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
   const int key = 32 * wsub + 8 * nt + g;
   const uint4 kb = lds128(K + key * ROWB + (((hk * 4 + tig) ^ (key & 7)) << 4));
   kw[nt][0] = kb.x; kw[nt][1] = kb.y; kw[nt][2] = kb.z; kw[nt][3] = kb.w;
  }
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) {
   float se[4] = {0.f, 0.f, 0.f, 0.f}, so[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
   for (int h = 0; h < 2; ++h) {
    mma_f16(se, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h]), cvt2h(kw[nt][2 * h]));
    mma_f16(so, qa[2 * h][0], qa[2 * h][1], qa[2 * h + 1][0], qa[2 * h + 1][1], cvt2(kw[nt][2 * h + 1]), cvt2h(kw[nt][2 * h + 1]));
   }
   s[nt][0] = se[0] + so[2]; s[nt][1] = se[1] + so[3]; s[nt][2] = 0.f; s[nt][3] = 0.f;
  }
  if (!interior) {
#pragma unroll
   for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
     const int pos = t0 + 32 * wsub + 8 * nt + 2 * tig + e;
     if (pos >= end) s[nt][e] = -INFINITY;
    }
  }
  float mx = -INFINITY;
#pragma unroll
  for (int nt = 0; nt < 4; ++nt) mx = fmaxf(mx, fmaxf(s[nt][0], s[nt][1]));
  mx = quad_max(mx);
  const float m_new = fmaxf(m_r[0], mx);
  if (m_new != -INFINITY) {
   const float alpha = ex2(m_r[0] - m_new);
   m_r[0] = m_new;
   float ls = 0.f;
#pragma unroll
   for (int nt = 0; nt < 4; ++nt)
#pragma unroll
    for (int e = 0; e < 2; ++e) {
     const float pv = ex2(s[nt][e] - m_new);
     s[nt][e] = pv;
     ls += pv;
    }
   if constexpr (ONE) { // only tile: o = l = 0
    l_r[0] = ls;
   } else {
    l_r[0] = l_r[0] * alpha + ls;
#pragma unroll
    for (int t = 0; t < 8; ++t) { o[0][t][0] *= alpha; o[0][t][1] *= alpha; }
   }
#pragma unroll
   for (int ks = 0; ks < 2; ++ks) {
    uint32_t b0[8], b1[8];
    load_v_frags(V, 32 * wsub + 16 * ks, hk, g, tig, b0, b1);
    const uint32_t a0 = pack_h2(s[2 * ks][0], s[2 * ks][1]);
    const uint32_t a2 = pack_h2(s[2 * ks + 1][0], s[2 * ks + 1][1]);
#pragma unroll
    for (int t = 0; t < 8; ++t) mma_f16(o[0][t], a0, 0u, a2, 0u, b0[t], b1[t]);
   }
  }
  if constexpr (WS) {
   __syncwarp();
   mbar_arrive(&S.empty[(tb + i) % STAGES]);
  }
  PROF_TILE;
 }
 PROF_DUMP;
 if (p.trig == 0) pdl_launch_dependents();
 } else {
 // ---- L == 8: QK^T by FP8 wgmma from the K tile in smem (warpgroup = KV head, 64 rows = 8 tokens x 8 heads),
 // PV by f16 mma.sync or FP8 wgmma; lazily updated per-row offset; row sums from a ones column.
 uint8_t* V16 = S.kvq;
 uint32_t qa8[2][4];
 if constexpr (!QDIR) {
  const uint8_t* qs = (hk ? S.v : S.k) + (STAGES - 1) * STAGE_BYTES;
  const int r0 = 16 * wsub + g, r1 = r0 + 8;
  const int tq0 = q4 ? wsub : (r0 >> 3), tq1 = q4 ? wsub : (r1 >> 3); // (QS4: row r1 = padding)
  const uint8_t* q0 = WS ? S.kvq + (tq0 * 16 + hk * 8 + (r0 & 7)) * 128 : qs + r0 * 128;
  const uint8_t* q1 = WS ? S.kvq + (tq1 * 16 + hk * 8 + (r1 & 7)) * 128 : qs + r1 * 128;
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
   for (int hf = 0; hf < 2; ++hf) {
    const int dofs = (32 * ks + 16 * hf + 4 * tig) * 2;
    const uint2 lo = *reinterpret_cast<const uint2*>(q0 + dofs);
    const uint2 hi = *reinterpret_cast<const uint2*>(q1 + dofs);
    qa8[ks][2 * hf] = pack_e4m3x4(lo.x, lo.y);
    qa8[ks][2 * hf + 1] = pack_e4m3x4(hi.x, hi.y);
   }
  }
#pragma unroll
   for (int ks = 0; ks < 2; ++ks)
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
     const int kb = 32 * ks + 16 * hf + 4 * tig;
     *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r0 * 64 + (((kb >> 4) ^ ((r0 >> 1) & 3)) << 4) + (kb & 15)) =
       qa8[ks][2 * hf];
     *reinterpret_cast<uint32_t*>(S.q8s + hk * 4096 + r1 * 64 + (((kb >> 4) ^ ((r1 >> 1) & 3)) << 4) + (kb & 15)) =
       qa8[ks][2 * hf + 1];
    }
   fence_proxy_async();
 }
 float cr[2] = {0.f, 0.f}; // per-row offsets (log2 units)
 const float ssc = sl2;
 // lazy-max test on raw scores against (offset + 8) / ssc (ssc > 0)
 float thr[2] = {0.f, 0.f};
 float lacc[4] = {0.f, 0.f, 0.f, 0.f};
 bool first = true;
  // zero init before the loop (else ptxas sinks it into the first QK^T: every wgmma serialized)
  float* oz = &o[0][0][0];
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(oz[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
 const int ckey = tid >> 2, cq = tid & 3;
 // FP8 PV (per-CTA kernels): V^T transpose, warp wq takes keys 16wq..16wq+15
 const int vwq = warp & 3, vq = lane & 3, vw = lane >> 2;
 const uint32_t vsel0 = (vw >= 4) ? 0x7531u : 0x6420u, vsel1 = (vw >= 4) ? 0x6420u : 0x7531u;
 const int vr0 = (vw >= 4) ? 1 : 0; // bank spread
 const uint32_t vt_off0 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * vr0;
 const uint32_t vt_off1 = 128 * vw + ((vwq ^ (vw & 3)) << 4) + 4 * vq + 64 * (1 - vr0);
 const int vkey_t = 16 * vwq + 8 * ((lane >> 3) & 1) + (lane & 7);
 const uint32_t vld_off0 = vkey_t * ROWB + (((4 * hk + 0 + ((lane >> 3) >> 1)) ^ (lane & 7)) << 4);
 // V^T stores as two stmatrix.x4 per thread
 const int stj = lane & 7, stm = lane >> 3;
 const uint32_t vst_off = 1024 * (stm >> 1) + 128 * stj + 64 * ((stm & 1) ^ (stj >> 2)) + ((vwq ^ (stj & 3)) << 4);
 constexpr bool STSM_ON = true;
 // P fragments of the in-flight PV wgmma: kept live (fenced) until the next wgmma wait
 uint32_t pa[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
 // per-tile addressing as loop-carried values (stage / phase counters, descriptors, V^T buffer)
 constexpr bool LSYNCN = !WS && !FLAT;
 constexpr bool LSYNC = WS;
 int st_c = tb % STAGES;
 uint32_t ph_c = (uint32_t)(tb / STAGES) & 1u;
 // descriptor low words from lane 0; +st*512 / +2 never carry out of the low word
 const uint32_t qlo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.q8s) + hk * 4096) >> 4) | 0x10000u, 0);
 const uint32_t klo0 = __shfl_sync(0xffffffffu, (uint32_t)((smem_u32(S.k) + hk * 64) >> 4) | 0x10000u, 0);
 const uint64_t qdesc0 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | qlo0;
 const uint32_t vsrc0 = smem_u32(S.v);
 uint8_t* vtb_c = S.kvq + hk * 4608;
 const uintptr_t vtb_x = uintptr_t(S.kvq + hk * 4608) ^ uintptr_t(S.kvq + (2 + hk) * 4608);
 uint64_t vdesc_c = desc_sw64(smem_u32(S.kvq + hk * 4608));
 const uint64_t vdesc_x = vdesc_c ^ desc_sw64(smem_u32(S.kvq + (2 + hk) * 4608));
 const int i_new = seq > start ? (seq - start) / TILE : 0;
 // interior tiles (no mask): i in [i_lo, i_lo + i_span]
 uint32_t i_lo = 0, i_span = 0;
 // (producer mode) common tiles (no mask, no new rows): i in [r_lo, r_lo + r_span]
 uint32_t r_lo = 0x7fffffffu, r_span = 0u;
 if constexpr (WS) {
  const int hi2 = min(end - 1, seq - 1);
  const int a = (lo_all - start + TILE - 1) / TILE;
  const int z = hi2 - (TILE - 1) - start;
  const int bz = z >= 0 ? z / TILE : -1;
  r_lo = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)a : 0x7fffffffu, 0);
  r_span = __shfl_sync(0xffffffffu, bz >= a ? (uint32_t)(bz - a) : 0u, 0);
 }
 // (flat producer mode) the two heads' warpgroups take turns in the exponential phase (barriers 5 / 6)
 if constexpr (WS && !FLAT) {
 // ---- PQ8: per warpgroup, QK^T(i+1) is issued before PV(i) and its softmax runs under PV(i) (FA3's intra-warpgroup
 // overlap); stages are handed over by mbarriers only (no CTA barrier per tile). Exact as the plain loop: the same
 // FP32 scores, P = e4m3(ex2(S c - m)), same offsets; an offset move (rare) rescales O after PV(i) has landed.
 static_assert(WS, "q_len 8 runs warp-specialized");
 const int nit = ntiles;
 uint32_t pb[2][4] = {{0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}};
 float s[32];
 float alo = 1.f, ahi = 1.f;
 bool resc = false;
 // tile i landed (+ the block's new rows patched in); both warpgroups meet at tile 0 (q staging) and patched tiles
 auto acquire = [&](int i, int st, uint32_t ph) {
  mbar_wait_full(&S.full[st], ph);
  const bool patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st, start, seq, end, tid);
  if (patched || i == 0) csync<WS, NT>();
 };
 auto qk = [&](int st) {
  const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
  const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
  const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
  const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
  wgmma_fence();
  wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
  wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
  wgmma_commit();
 };
 // this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order) by ldmatrix.trans + byte permutes
 auto vtrans = [&](int st, uint8_t* vtb) {
  const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
  for (int u = 0; u < 2; ++u) {
   uint32_t r0, r1, r2, r3;
   ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
#pragma unroll
   for (int g2 = 0; g2 < 2; ++g2) {
    const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
    *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel0);
    *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = prmt(R0, R1, vsel1);
   }
  }
 };
 // scores of tile i (in s, landed) -> P fragments pf; the offsets move (rare) only with resc set for O
 auto softmax = [&](int i, uint32_t (*pf)[4]) {
  const bool common_t = (uint32_t)i - r_lo <= r_span;
  const int t0 = start + i * TILE;
  if (!(common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all)))) {
#pragma unroll
   for (int hf = 0; hf < 2; ++hf) {
    const int pj = seq + 2 * wsub + hf;
    const int vlo = (SPZ ? 0 : p.window) ? max(start, pj - (SPZ ? 0 : p.window) + 1) : start;
    const int vhi = min(end - 1, pj);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
     for (int e = 0; e < 2; ++e) {
      const int pos = t0 + 8 * nt + 2 * tig + e;
      if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
     }
   }
  }
  auto rowmax = [&](float& hlo, float& hhi) {
   hlo = -INFINITY; hhi = -INFINITY;
#pragma unroll
   for (int nt = 0; nt < 8; ++nt) {
    hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
    hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
   }
   hlo = quad_max(hlo) * ssc;
   hhi = quad_max(hhi) * ssc;
  };
  if (first) {
   float mlo, mhi;
   rowmax(mlo, mhi);
   cr[0] = (mlo == -INFINITY) ? 0.f : mlo;
   cr[1] = (mhi == -INFINITY) ? 0.f : mhi;
  }
  auto pack = [&]() {
   const float dlo = cr[0], dhi = cr[1];
#pragma unroll
   for (int kk = 0; kk < 2; ++kk) {
    const float* sv = s + 16 * kk;
    pf[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
    pf[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
    pf[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
    pf[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
   }
  };
  pack();
  if (!first) {
   // an e4m3 byte above 0x78 (P > 256) sets bit 7 when 0x07 is added to every byte (P >= 0: no carry between bytes)
   constexpr uint32_t PB = 0x07070707u;
   const uint32_t ov = ((pf[0][0] + PB) | (pf[0][1] + PB) | (pf[0][2] + PB) | (pf[0][3] + PB) |
             (pf[1][0] + PB) | (pf[1][1] + PB) | (pf[1][2] + PB) | (pf[1][3] + PB)) & 0x80808080u;
   if (__any_sync(0xffffffffu, ov != 0u)) {
    // rare: offsets up to the row maxima (P <= 1 afterwards), O rescaled once PV(i - 1) has landed, P repacked
    float hlo, hhi;
    rowmax(hlo, hhi);
    const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
    alo = ex2(cr[0] - nlo); ahi = ex2(cr[1] - nhi);
    resc = true;
    cr[0] = nlo; cr[1] = nhi;
    pack();
   }
  }
  first = false;
 };
 auto pv = [&](uint32_t (*pf)[4]) {
  float* od = &o[0][0][0];
#pragma unroll
  for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pf[e >> 2][e & 3]));
  fence_proxy_async(); // every warp's V^T stores -> the async proxy, then the warpgroup meets
  wgsync(wgi);
  wgmma_fence();
  wgmma_m64n72k32_e4m3(od, lacc, pf[0], vdesc_c);
  wgmma_m64n72k32_e4m3(od, lacc, pf[1], vdesc_c + 2);
  wgmma_commit();
 };
 auto landed = [&](uint32_t (*pf)[4]) { // PV in flight done: O settled, pf free; deferred offset move
  wgmma_wait<0>();
  float* od = &o[0][0][0];
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
  for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pf[e >> 2][e & 3]));
  if (resc) {
#pragma unroll
   for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
   lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
   resc = false;
  }
 };
 auto next_stage = [&]() {
  if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
 };
 // tile 0: rows 64..71 of both V^T buffers = e4m3 ones (the PV wgmma also yields the row sums); after the first
 // barrier (the q staging shares this space)
 acquire(0, st_c, ph_c);
 {
  const int wt = tid & 127;
  *reinterpret_cast<uint2*>(S.kvq + ((wt >> 6) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) = make_uint2(0x38383838u, 0x38383838u);
 }
 qk(st_c);
 vtrans(st_c, vtb_c);
 wgmma_wait<0>();
#pragma unroll
 for (int e = 0; e < 32; ++e) reg_fence(s[e]);
 mbar_arrive(&S.empty[st_c]);
 softmax(0, pa);
 next_stage();
 // steady state: P(i) in pc, tile i + 1 exists
 auto step = [&](int i, uint32_t (*pc)[4], uint32_t (*pn)[4]) {
  acquire(i + 1, st_c, ph_c);
  qk(st_c);
  pv(pc);
  vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
  vdesc_c ^= vdesc_x;
  vtrans(st_c, vtb_c);
  wgmma_wait<1>();
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(s[e]);
  mbar_arrive(&S.empty[st_c]);
  softmax(i + 1, pn);
  landed(pc);
  next_stage();
 };
 int i = 0;
#pragma unroll 1
 for (; i + 2 < nit; i += 2) {
  step(i, pa, pb);
  step(i + 1, pb, pa);
 }
 if (i + 1 < nit) {
  step(i, pa, pb);
  pv(pb);
 } else {
  pv(pa);
 }
 PROF_DUMP;
 if (p.trig == 0) pdl_launch_dependents();
 landed(pa);
 } else {
 int i_cur = 0, cnt2 = 0;
 const int nit = ntiles;
 constexpr int UNR8 = WS ? 2 : 1;
#pragma unroll (UNR8)
 for (int jj = 0; jj < nit; ++jj) {
  const int i = jj;
   if constexpr (WS) {
   // tile i landed (+ new rows); this warpgroup's previous PV done. The two warpgroups only meet at tile 0 (q
   // staging) and tiles with new rows.
   bool patched;
    mbar_wait_full(&S.full[st_c], ph_c);
    patched = ((uint32_t)i - r_lo > r_span) && (i >= i_new) && ws_patch_ni<L, NT, false>(&S, i, st_c, start, seq, end, tid);
   if (patched || i == 0) csync<WS, NT>();
   // (FP8 PV: V^T is double-buffered and each warp's wgmma wait covers the PV that read it: no barrier here)
  } else {
   cp_wait<STAGES - 2>();
   __syncthreads(); // tile i landed; previous PV done (V16 free)
  }
  const int st = st_c;
  float s[32];
  wgmma_fence();
   const uint32_t kl = klo0 + (uint32_t)(st * (STAGE_BYTES >> 4));
   const uint64_t kd = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | kl;
   const uint64_t kd2 = ((uint64_t)((1024 >> 4) | (1u << 30)) << 32) | (kl + 2u);
   const uint64_t qd2 = ((uint64_t)((512 >> 4) | (2u << 30)) << 32) | (qlo0 + 2u);
   wgmma_m64n64k32_e4m3_ss(s, qdesc0, kd, 0);
   wgmma_m64n64k32_e4m3_ss(s, qd2, kd2, 1);
  wgmma_commit();
  if constexpr (!WS) {
   if (i + STAGES - 1 < ntiles) issue_kv(i + STAGES - 1, true);
   issue_idx(i + 2 * STAGES - 2);
   cp_commit();
  }
  if constexpr (FLAT) {
   // the previous tile's PV is done: its P registers are free; o / lacc settled
   wgmma_wait<1>();
#pragma unroll
   for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
   float* od0 = &o[0][0][0];
#pragma unroll
   for (int e = 0; e < 32; ++e) reg_fence(od0[e]);
#pragma unroll
   for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
  }
  uint8_t* V16t = V16 + 0; // double buffer
  uint8_t* vtb = vtb_c;
   if (jj == 0) { // rows 64..71: e4m3 ones (0x38), so the PV wgmma also yields the row sums
                  // (after the first barrier: the q staging shares this space)
    const int wt = tid & 127;
    *reinterpret_cast<uint2*>(S.kvq + ((0 + (wt >> 6)) * 2 + hk) * 4608 + 4096 + (wt & 63) * 8) =
      make_uint2(0x38383838u, 0x38383838u);
   }
    // this head's V tile -> V^T (FP8, 72 x 64, keys in P-register order) by ldmatrix.trans + byte permutes
   const uint32_t vsrc = vsrc0 + st * STAGE_BYTES;
#pragma unroll
   for (int u = 0; u < 2; ++u) {
    uint32_t r0, r1, r2, r3;
    ldsm_x4_t(vsrc + (u ? (vld_off0 ^ 32u) : vld_off0), r0, r1, r2, r3);
    if constexpr (STSM_ON) {
     stsm_x4(smem_u32(vtb) + vst_off + 2048 * u, prmt(r0, r1, vsel0), prmt(r0, r1, vsel1), prmt(r2, r3, vsel0),
         prmt(r2, r3, vsel1));
    } else {
#pragma unroll
    for (int g2 = 0; g2 < 2; ++g2) {
     const uint32_t R0 = g2 ? r2 : r0, R1 = g2 ? r3 : r1;
     const uint32_t w0 = prmt(R0, R1, vsel0), w1 = prmt(R0, R1, vsel1);
     *reinterpret_cast<uint32_t*>(vtb + vt_off0 + 1024 * (2 * u + g2)) = w0;
     *reinterpret_cast<uint32_t*>(vtb + vt_off1 + 1024 * (2 * u + g2)) = w1;
    }
    }
   }
   if (!LSYNC && !LSYNCN) fence_proxy_async(); // V^T st.shared, read by the PV wgmma
   if (LSYNC || LSYNCN) {
  } else wgsync(wgi); // this head's V16 / V^T ready
  wgmma_wait<0>();
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(s[e]);
#pragma unroll
   for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  if constexpr (WS) { // stage consumed
   mbar_arrive(&S.empty[st]);
  }
  const bool common_t = WS && ((uint32_t)i - r_lo <= r_span);
  const int t0 = start + i * TILE;
  const bool interior = common_t || ((t0 >= lo_all) && (t0 + TILE - 1 <= hi_all));
  if (!interior) {
#pragma unroll
   for (int hf = 0; hf < 2; ++hf) {
    const int pj = q4 ? (hf ? -1 : seq + wsub) : seq + 2 * wsub + hf; // (QS4: padding rows fully masked)
    const int vlo = (SPZ ? 0 : p.window) ? max(start, pj - (SPZ ? 0 : p.window) + 1) : start;
    const int vhi = min(end - 1, pj);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
     for (int e = 0; e < 2; ++e) {
      const int pos = t0 + 8 * nt + 2 * tig + e;
      if (pos < vlo || pos > vhi) s[4 * nt + 2 * hf + e] = -INFINITY;
     }
   }
  }
  // after a segment's first tile the offset test runs on the packed P: an e4m3 byte above 0x78 (P > 256) sets bit 7
  // when 0x07 is added to every byte (P >= 0: no carry between bytes); a rare hit moves the offset, repacks
  constexpr bool PCHK = WS;
  const bool chk = PCHK && !first;
  float mlo = -INFINITY, mhi = -INFINITY;
  if (!chk) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
   mlo = fmaxf(mlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
   mhi = fmaxf(mhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
  }
  }
  // an element past the offset + 8 shows in its own thread's partial max: no row reduction for the check
  if (!chk) {
   mlo *= ssc; // log2 units
   mhi *= ssc;
  }
  float dlo, dhi;
  if (first) {
   mlo = quad_max(mlo); mhi = quad_max(mhi);
   dlo = (mlo == -INFINITY) ? 0.f : mlo;
   dhi = (mhi == -INFINITY) ? 0.f : mhi;
   cr[0] = dlo; cr[1] = dhi;
   first = false;
  } else {
   dlo = cr[0]; dhi = cr[1];
   if (!PCHK && __any_sync(0xffffffffu, (mlo > cr[0] + 8.f || mhi > cr[1] + 8.f))) {
    // rare: a score grew past 2^8 relative to the offset -> move the offset up, rescale the state
    mlo = quad_max(mlo); mhi = quad_max(mhi);
    const float nlo = fmaxf(mlo, cr[0]), nhi = fmaxf(mhi, cr[1]);
    const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
    for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
    lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
    cr[0] = nlo; cr[1] = nhi;
    dlo = nlo; dhi = nhi;
   }
  }
   // P (e4m3, registers) x V^T (e4m3, 64 dims + 8 row-sum columns), async; the next tile's wgmma wait covers it
   constexpr bool PK2 = PCHK;
   if constexpr (PK2) {
    auto pack2 = [&]() {
#pragma unroll
     for (int kk = 0; kk < 2; ++kk) {
      const float* sv = s + 16 * kk;
      pa[kk][0] = e4m3x4f(ex2(fmaf(sv[0], ssc, -dlo)), ex2(fmaf(sv[1], ssc, -dlo)), ex2(fmaf(sv[4], ssc, -dlo)), ex2(fmaf(sv[5], ssc, -dlo)));
      if constexpr (q4) { // QS4: the second rows are padding (P = 0)
      pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
       pa[kk][1] = 0u;
       pa[kk][3] = 0u;
      } else {
      pa[kk][1] = e4m3x4f(ex2(fmaf(sv[2], ssc, -dhi)), ex2(fmaf(sv[3], ssc, -dhi)), ex2(fmaf(sv[6], ssc, -dhi)), ex2(fmaf(sv[7], ssc, -dhi)));
      pa[kk][2] = e4m3x4f(ex2(fmaf(sv[8], ssc, -dlo)), ex2(fmaf(sv[9], ssc, -dlo)), ex2(fmaf(sv[12], ssc, -dlo)), ex2(fmaf(sv[13], ssc, -dlo)));
      pa[kk][3] = e4m3x4f(ex2(fmaf(sv[10], ssc, -dhi)), ex2(fmaf(sv[11], ssc, -dhi)), ex2(fmaf(sv[14], ssc, -dhi)), ex2(fmaf(sv[15], ssc, -dhi)));
      }
     }
    };
    pack2();
    if (chk) {
     // byte > 0x78 (P > 256) sets bit 7 when 0x07 is added
     constexpr uint32_t PB = 0x07070707u;
     const uint32_t ov = ((pa[0][0] + PB) | (pa[0][1] + PB) | (pa[0][2] + PB) | (pa[0][3] + PB) |
               (pa[1][0] + PB) | (pa[1][1] + PB) | (pa[1][2] + PB) | (pa[1][3] + PB)) & 0x80808080u;
     if (__any_sync(0xffffffffu, ov != 0u)) {
      // rare: offsets up to the row maxima, state rescaled, both halves repacked (P <= 1 afterwards)
      float hlo = -INFINITY, hhi = -INFINITY;
#pragma unroll
      for (int nt = 0; nt < 8; ++nt) {
       hlo = fmaxf(hlo, fmaxf(s[4 * nt], s[4 * nt + 1]));
       hhi = fmaxf(hhi, fmaxf(s[4 * nt + 2], s[4 * nt + 3]));
      }
      hlo = quad_max(hlo) * ssc;
      hhi = quad_max(hhi) * ssc;
      const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
      const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
#pragma unroll
      for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
      lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
      cr[0] = nlo; cr[1] = nhi;
      dlo = nlo; dhi = nhi;
      pack2();
     }
    }
    float* odk = &o[0][0][0];
#pragma unroll
    for (int e = 0; e < 32; ++e) reg_fence(odk[e]);
#pragma unroll
    for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
    for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
    if constexpr (LSYNC) { // every warp's V^T written and visible
     fence_proxy_async();
     wgsync(wgi);
    }
    wgmma_fence();
     wgmma_m64n72k32_e4m3(odk, lacc, pa[0], vdesc_c);
     wgmma_m64n72k32_e4m3(odk, lacc, pa[1], vdesc_c + 2);
    wgmma_commit();
   }
#pragma unroll
   for (int kk = 0; kk < (PK2 ? 0 : 2); ++kk) {
    const float* sv = s + 16 * kk;
#define EXQ(x, q) ex2(x)
    bool rchk = chk; // one retry at most: after the offset move every finite P is <= 1 (NaN scores would
             // otherwise retrigger the check forever)
#pragma unroll 1
    for (;;) {
    pa[kk][0] = e4m3x4f(EXQ(fmaf(sv[0], ssc, -dlo), 0), EXQ(fmaf(sv[1], ssc, -dlo), 1), EXQ(fmaf(sv[4], ssc, -dlo), 2), EXQ(fmaf(sv[5], ssc, -dlo), 3));
    pa[kk][1] = e4m3x4f(EXQ(fmaf(sv[2], ssc, -dhi), 0), EXQ(fmaf(sv[3], ssc, -dhi), 1), EXQ(fmaf(sv[6], ssc, -dhi), 2), EXQ(fmaf(sv[7], ssc, -dhi), 3));
    pa[kk][2] = e4m3x4f(EXQ(fmaf(sv[8], ssc, -dlo), 0), EXQ(fmaf(sv[9], ssc, -dlo), 1), EXQ(fmaf(sv[12], ssc, -dlo), 2), EXQ(fmaf(sv[13], ssc, -dlo), 3));
    pa[kk][3] = e4m3x4f(EXQ(fmaf(sv[10], ssc, -dhi), 0), EXQ(fmaf(sv[11], ssc, -dhi), 1), EXQ(fmaf(sv[14], ssc, -dhi), 2), EXQ(fmaf(sv[15], ssc, -dhi), 3));
    if constexpr (!PCHK) break;
    else {
     if (!rchk) break;
     {
      constexpr uint32_t PB = 0x07070707u;
      const uint32_t ov = ((pa[kk][0] + PB) | (pa[kk][1] + PB) | (pa[kk][2] + PB) | (pa[kk][3] + PB)) & 0x80808080u;
      if (!__any_sync(0xffffffffu, ov != 0u)) break;
      {
       // rare: offsets up to the half's row maxima, state rescaled (half 0's PV finished first), this half repacked
       float hlo = fmaxf(fmaxf(fmaxf(sv[0], sv[1]), fmaxf(sv[4], sv[5])), fmaxf(fmaxf(sv[8], sv[9]), fmaxf(sv[12], sv[13])));
       float hhi = fmaxf(fmaxf(fmaxf(sv[2], sv[3]), fmaxf(sv[6], sv[7])), fmaxf(fmaxf(sv[10], sv[11]), fmaxf(sv[14], sv[15])));
       hlo = quad_max(hlo) * ssc;
       hhi = quad_max(hhi) * ssc;
       const float nlo = fmaxf(hlo, cr[0]), nhi = fmaxf(hhi, cr[1]);
       const float alo = ex2(cr[0] - nlo), ahi = ex2(cr[1] - nhi);
       if ((kk == 1)) { // (a PV wgmma may still accumulate into o)
        wgmma_wait<0>();
        float* odw = &o[0][0][0];
#pragma unroll
        for (int e = 0; e < 32; ++e) reg_fence(odw[e]);
#pragma unroll
        for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
       }
#pragma unroll
       for (int t = 0; t < 8; ++t) { o[0][t][0] *= alo; o[0][t][1] *= alo; o[0][t][2] *= ahi; o[0][t][3] *= ahi; }
       lacc[0] *= alo; lacc[1] *= alo; lacc[2] *= ahi; lacc[3] *= ahi;
       cr[0] = nlo; cr[1] = nhi;
       dlo = nlo; dhi = nhi;
       rchk = false;
      }
     }
    }
    }
#undef EXQ
     float* od = &o[0][0][0];
     if constexpr (LSYNCN) { // every warp's V^T written and visible
      if (kk == 0) {
       fence_proxy_async();
       wgsync(wgi);
      }
     }
     if (kk == 0) {
#pragma unroll
      for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
      for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
     }
#pragma unroll
     for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(pa[kk][e]));
     wgmma_fence();
     wgmma_m64n72k32_e4m3(od, lacc, pa[kk], vdesc_c + 2 * kk);
     wgmma_commit();
   }
   float* od = &o[0][0][0];
     // no wgmma in flight across the loop edge
     wgmma_wait<0>();
#pragma unroll
     for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
     for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
#pragma unroll
     for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
  PROF_TILE;
   if (++st_c == STAGES) { st_c = 0; ph_c ^= 1u; }
   vtb_c = reinterpret_cast<uint8_t*>(reinterpret_cast<uintptr_t>(vtb_c) ^ vtb_x);
   vdesc_c ^= vdesc_x;
 }
 PROF_DUMP;
 if (p.trig == 0) pdl_launch_dependents();
 wgmma_wait<0>();
#pragma unroll
  for (int e = 0; e < 8; ++e) asm volatile("" : "+r"(pa[e >> 2][e & 3]));
 {
  float* od = &o[0][0][0];
#pragma unroll
  for (int e = 0; e < 32; ++e) reg_fence(od[e]);
#pragma unroll
  for (int e = 0; e < 4; ++e) reg_fence(lacc[e]);
 }
 }
 m_r[0] = first ? -INFINITY : cr[0];
 m_r[1] = first ? -INFINITY : cr[1];
 l_r[0] = 0.25f * lacc[0]; // every lane of the quad holds the row sum
 l_r[1] = 0.25f * lacc[2];
 }
 // ---- merge: rescale to the fixed reference 2^0 and accumulate with FP32 atomics ----
 bool do_red = true;
 if (L == 1) {
  // warps 2,3 (second key half) hand their state to warps 0,1 through smem (outside cluster mode both add their own)
  cp_wait<0>();
  csync<WS, NT>();
  float* xs = reinterpret_cast<float*>(S.k) + ((warp & 1) * 32 + lane) * 18;
  if (wsub == 1) {
   xs[0] = m_r[0];
   xs[1] = l_r[0];
#pragma unroll
   for (int t = 0; t < 8; ++t) { xs[2 + 2 * t] = o[0][t][0]; xs[3 + 2 * t] = o[0][t][1]; }
  }
  csync<WS, NT>();
  if (wsub == 0) {
   const float m1 = xs[0], l1 = xs[1];
   const float mm = fmaxf(m_r[0], m1);
   const float f0 = (m_r[0] == -INFINITY) ? 0.f : ex2(m_r[0] - mm);
   const float f1 = (m1 == -INFINITY) ? 0.f : ex2(m1 - mm);
   m_r[0] = mm;
   l_r[0] = l_r[0] * f0 + l1 * f1;
#pragma unroll
   for (int t = 0; t < 8; ++t) {
    o[0][t][0] = o[0][t][0] * f0 + xs[2 + 2 * t] * f1;
    o[0][t][1] = o[0][t][1] * f0 + xs[3 + 2 * t] * f1;
   }
  } else {
   do_red = false;
  }
 }
 if (do_red) {
#pragma unroll
 for (int r = 0; r < NROW; ++r) {
  const int mt = r >> 1, hf = r & 1;
  if (q4 && hf) continue; // (QS4: padding row)
  const int j = (L == 1) ? 0 : (q4 ? wsub + mt : 2 * (wsub + mt) + hf);
  const int hh = hk * 8 + g;
  const float lsum = quad_sum(l_r[r]);
  const float f = (m_r[r] == -INFINITY) ? 0.f : ex2(ref_guard(m_r[r]));
  float* acc = p.ws_acc + ((ix_t)((bp * p.nc + copy) * L + j) * 16 + hh) * 64;
  if constexpr (L == 1) {
#pragma unroll
   for (int c = 0; c < 2; ++c)
#pragma unroll
    for (int t4 = 0; t4 < 8; t4 += 4)
     red_v4(acc + 16 * tig + 8 * c + t4, o[mt][t4][2 * hf + c] * f, o[mt][t4 + 1][2 * hf + c] * f,
        o[mt][t4 + 2][2 * hf + c] * f, o[mt][t4 + 3][2 * hf + c] * f);
  } else {
   // 16-byte atomics: lane pairs (tig, tig ^ 1) swap halves so each lane holds 4 consecutive dims
   const bool odd = tig & 1;
#pragma unroll
   for (int t = 0; t < 8; t += 2) {
    const float a0 = o[mt][t][2 * hf] * f, a1 = o[mt][t][2 * hf + 1] * f;
    const float b0 = o[mt][t + 1][2 * hf] * f, b1 = o[mt][t + 1][2 * hf + 1] * f;
    const float s0 = odd ? a0 : b0, s1 = odd ? a1 : b1;
    const float r0 = __shfl_xor_sync(0xffffffffu, s0, 1), r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
    red_v4(acc + 8 * (t + (odd ? 1 : 0)) + 4 * (tig >> 1), odd ? r0 : a0, odd ? r1 : a1, odd ? b0 : r0, odd ? b1 : r1);
   }
  }
  if (tig == 0) red_f32(p.ws_l + ((bp * p.nc + copy) * L + j) * 16 + hh, lsum * f);
 }
 }
 // (last-CTA finalize) one acq_rel atomic by thread 0 after the CTA barrier releases every thread's reds
 // (cumulativity through bar.sync, as CUTLASS's semaphore release) and acquires the others' for the last CTA
 const bool mode1 = !((FLAT && (L == 8)) && M_COOP) && !(!FLAT && M_COOP);
 // the same for the cooperative barrier's arrive
 if (!(mode1 || !mode1)) gpu_fence();
 csync<WS, NT>();
 if ((FLAT && (L == 8)) && M_COOP) {
  // flat cooperative mode: every sequence is finalized after all CTAs merged all their segments
 } else if (!FLAT && M_COOP) {
  // ---- all splits of this (sequence, kv pair) are resident: wait for every split's merge, then each CTA
  // finalizes its own slice of the rows
  const int split_idx = (int)blockIdx.x;
  int nact = fdiv_i(n_keys + chunk - 1, chunk);
  int R = fdiv_i(L * 16 + nact - 1, nact);
  // keep both divisions above the barrier wait (volatile asm keeps the order)
  asm volatile("" : "+r"(nact), "+r"(R));
   if (tid == 0) {
   // two key counters alternating per launch (parity = this slot's epoch, read in the prologue): the last split to
   // arrive resets the OTHER counter (unused until the next launch) and bumps the epoch, so no departure counter
   const int ep = S.sense;
   int* c = p.ws_cnt + ((ep & 1) ? 12288 : 8192) + bp;
   const int mine = end - start;
   int old;
   asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(c), "r"(mine) : "memory");
   if (old + mine == n_keys) {
    p.ws_cnt[((ep & 1) ? 8192 : 12288) + bp] = 0;
    p.ws_cnt[24576 + bp] = ep + 1;
   } else if (split_idx * R < L * 16) { // NFX: a split without finalize rows leaves at once
    int v;
    SPIN_T0;
    for (;;) {
     asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(c) : "memory");
     if (v >= n_keys) break;
     SPIN_CHECK;
     __nanosleep(64);
    }
   }
  } else if (tid == 0) {
   atomicAdd(p.ws_cnt + bp, end - start);
   int v;
   SPIN_T0;
   for (int spin = 0;; ++spin) {
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p.ws_cnt + bp) : "memory");
    if (v >= n_keys) break;
    SPIN_CHECK;
    __nanosleep(64);
   }
  }
  csync<WS, NT>();
  const int r_lo = split_idx * R, r_hi = min(L * 16, r_lo + R);
  const int part = tid & 7;
  for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
   const int rr = rbase + (tid >> 3);
   const bool act = rr < r_hi;
   const int j = act ? rr >> 4 : 0, hh = act ? rr & 15 : 0;
   const uint4 graw = act ? qkv_ld8<SPZ ? SPZ_F32 : -1>(p, (ix_t)(b * QB_LT + QB_LOFF + QB_CJ(j)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
              : make_uint4(0, 0, 0, 0);
   float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
   float lsum = 0.f;
   sum_copies<L, SPZ ? 1 : 0>(p, bp, j, hh, part, act, y, lsum);
   const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
   float ss = 0.f;
#pragma unroll
   for (int e = 0; e < 8; ++e) { y[e] = (y[e] * inv); ss += y[e] * y[e]; }
   ss += __shfl_xor_sync(0xffffffffu, ss, 1);
   ss += __shfl_xor_sync(0xffffffffu, ss, 2);
   ss += __shfl_xor_sync(0xffffffffu, ss, 4);
   const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
   const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
   uint4 ov;
   uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    const float2 gt = __bfloat1622float2(g2[e]);
    const float s0 = sigm(gt.x), s1 = sigm(gt.y);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
    ow[e] = *reinterpret_cast<uint32_t*>(&r2);
   }
   if (act) if (QB_VALID(j)) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * QB_LT + QB_LOFF + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
 } else {
 if (tid == 0) {
  const int mine = end - start;
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\n" : "=r"(old) : "l"(p.ws_cnt + bp), "r"(mine) : "memory");
  S.flag = (old + mine == n_keys);
 }
 csync<WS, NT>();
 if (S.flag) {
 // ---- last CTA: sum the copies, normalize, rmsnorm * sigmoid(gate), store; zero the workspace ----
 if (p.nc == 1) {
  fin_nc1<L, NT, SPZ ? SPZ_F32 : -1>(p, b, pair, bp, vscale, 0);
 } else
 {
  const int part = tid & 7;
  for (int rr = tid >> 3; rr < L * 16; rr += NT / 8) {
   const int j = rr >> 4, hh = rr & 15;
   float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
   float lsum = 0.f;
   const uint4 graw = qkv_ld8<SPZ ? SPZ_F32 : -1>(p, (ix_t)(b * QB_LT + QB_LOFF + QB_CJ(j)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8);
   sum_copies<L, SPZ ? 1 : 0>(p, bp, j, hh, part, true, y, lsum);
   const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
   float ss = 0.f;
#pragma unroll
   for (int e = 0; e < 8; ++e) { y[e] = (y[e] * inv); ss += y[e] * y[e]; }
   ss = oct_sum(ss);
   const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
   const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
   uint4 ov;
   uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
   for (int e = 0; e < 4; ++e) {
    const float2 gt = __bfloat1622float2(g2[e]);
    const float s0 = sigm(gt.x), s1 = sigm(gt.y);
    __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
    ow[e] = *reinterpret_cast<uint32_t*>(&r2);
   }
   if (QB_VALID(j)) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * QB_LT + QB_LOFF + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
  }
 }
 if (tid == 0) p.ws_cnt[bp] = 0;
 }
 }
 __syncthreads(); // smem is reused by the next segment
 }
 return true;
}
// Flat grids, all CTAs resident: once every CTA has merged all its segments (grid-wide count), each CTA finalizes
// its slice of all rows and zeroes the workspace; the last CTA out resets the two counters.
template <int L, bool WS, int NT, int SPF = 0>
__device__ __forceinline__ void flat_finalize(const Params& p, const int* sense_s) {
 const int tid = threadIdx.x;
 pdl_wait(); // a CTA without segments has not waited yet (gate rows are qkv)
 const int G = gridDim.x * gridDim.y * gridDim.z;
 const int c = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
 int* cnt = p.ws_cnt + 30000;
  // (thread 0's acq_rel arrive releases the CTA's reds)
 csync<WS, NT>();
 if (tid == 0) {
  // two grid counters alternating per launch (parity = epoch read at kernel start): the last CTA to arrive resets
  // the other counter and bumps the epoch
  cp_wait<0>();
  const int ep = *reinterpret_cast<const volatile int*>(sense_s);
  int* ac = p.ws_cnt + 30020 + (ep & 1);
  int old;
  asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\n" : "=r"(old) : "l"(ac) : "memory");
  if (old + 1 == G) {
   p.ws_cnt[30020 + ((ep & 1) ^ 1)] = 0;
   p.ws_cnt[30022] = ep + 1;
  } else {
   int v;
   SPIN_T0;
   for (;;) {
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(ac) : "memory");
    if (v >= G) break;
    SPIN_CHECK;
    __nanosleep(64);
   }
  }
 } else   if (tid == 0) {
  atomicAdd(cnt, 1);
  int v;
  SPIN_T0;
  for (;;) {
   asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(cnt) : "memory");
   if (v >= G) break;
   SPIN_CHECK;
   __nanosleep(64);
  }
 }
 csync<WS, NT>();
 const int pairs = p.Hkv >> 1;
 const int rows = p.B * pairs * L * 16;
 const int R = fdiv_i(rows + G - 1, G);
 const int r_lo = c * R, r_hi = min(rows, r_lo + R);
 const float vscale = __ldg(p.v_scale);
 const int part = tid & 7;
 for (int rbase = r_lo; rbase < r_hi; rbase += NT / 8) {
  const int r = rbase + (tid >> 3);
  const bool act = r < r_hi;
  const int bp = act ? r / (L * 16) : 0, rr = act ? r % (L * 16) : 0;
  const int j = rr >> 4, hh = rr & 15;
  const int b = (pairs == 1) ? bp : fdiv_i(bp, pairs), pair = bp - b * pairs;
  const uint4 graw = act ? qkv_ld8<SPF ? SPF - 1 : -1>(p, (ix_t)(b * QB_LT + QB_LOFF + QB_CJ(j)) * p.ld_qkv + (p.Hq + 2 * p.Hkv) * 64 + (16 * pair + hh) * 64 + part * 8)
             : make_uint4(0, 0, 0, 0);
  float y[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  float lsum = 0.f;
  sum_copies<L, SPF ? 1 : 0>(p, bp, j, hh, part, act, y, lsum);
  const float inv = lsum > 0.f ? __fdividef(vscale, lsum) : 0.f;
  float ss = 0.f;
#pragma unroll
  for (int e = 0; e < 8; ++e) { y[e] = (y[e] * inv); ss += y[e] * y[e]; }
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const __nv_bfloat162* g2 = reinterpret_cast<const __nv_bfloat162*>(&graw);
  uint4 ov;
  uint32_t* ow = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int e = 0; e < 4; ++e) {
   const float2 gt = __bfloat1622float2(g2[e]);
   const float s0 = sigm(gt.x), s1 = sigm(gt.y);
   __nv_bfloat162 r2 = __floats2bfloat162_rn(y[2 * e] * rn * s0, y[2 * e + 1] * rn * s1);
   ow[e] = *reinterpret_cast<uint32_t*>(&r2);
  }
  if (act) if (QB_VALID(j)) *reinterpret_cast<uint4*>(p.out + (ix_t)(b * QB_LT + QB_LOFF + j) * (p.Hq * 64) + (16 * pair + hh) * 64 + part * 8) = ov;
 }
}
template <int L, bool FLAT, int MODE, int MX>
__device__ __forceinline__ void attn_body(const Params& p) {
 constexpr bool SPZ = FLAT && ((MODE & 32) != 0); // flat, page-1 layout (see SPZ in launch)
 constexpr int SPZ_F32 = (MODE & 64) ? 1 : 0;
 if (p.trig == 2) pdl_launch_dependents();
 constexpr int NT = Cfg<L, FLAT>::NT;
 constexpr int STAGES = Cfg<L, FLAT>::STAGES;
 constexpr int IDX_SLOTS = 2 * STAGES;
 extern __shared__ __align__(1024) uint8_t smem_raw[];
 // 1024-byte aligned: 128B-swizzled wgmma tiles
 Smem<L, FLAT>& S = *reinterpret_cast<Smem<L, FLAT>*>(smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u));
 const int pair = QB_PAIRZ;
 if (!FLAT) {
  // grid (n_splits, B): request b, split s of its window / context
  const int split = blockIdx.x, b = blockIdx.y;
  // (MODE | 8, one request, page size 1): SGLang's FA3 backend builds page_table = req_to_token[req_pool_indices,
  // :max_seq_len_k] (flashattention_backend.py), so one request's row is seq_len + q_len wide: speculate seq = width
  // - q_len; the real length is checked (segment) before any K/V address or softmax work, a miss re-runs.
  const int seq_ld = (__ldg(p.seq_lens + b) + QB_LOFF);
  constexpr bool SPEC = (MODE & 8) != 0;
  int seq = SPEC ? p.max_pages - QB_LT + QB_LOFF : seq_ld;
  for (;;) {
  const int lo = (SPZ ? 0 : p.window) ? max(0, seq + 1 - (SPZ ? 0 : p.window)) : 0;
  const int n_keys = seq + L - lo;
  int chunk = fdiv_i(n_keys + p.n_splits - 1, p.n_splits);
  chunk = (chunk + 15) & -16;
  // plain split-KV: whole tiles per split (per-CTA tile count is the cost); trailing splits may get no keys and skip
  // the merge (the merge counts keys, the coop finalize counts splits with keys). Not for clusters.
  if ((MODE & 3) == 0 ? p.cs <= 1 : (MODE & 3) != 2) {
   const int ntl = ((n_keys + 63) >> 6) + p.n_splits - 1;
   // ceil(2^32 / n_splits) from the host (exact for ntl < 2^20, n_splits <= 1024)
   chunk = (p.ns_magic ? (int)__umulhi((unsigned)ntl, p.ns_magic) : ntl) << 6;
  }
  int start = lo + split * chunk;
  int end = min(seq + L, start + chunk);
  // splits beyond the SM count share an SM with a prioritized first-wave split: first-wave splits take w0/1024 of a
  // second-wave split's tiles (only if every split still gets a tile)
  if (start >= end) {
   if (SPEC && seq != seq_ld) { seq = seq_ld; continue; }
   return;
  }
  if constexpr (KC<L, FLAT, MODE>::WSR) {
   const int cpy = split - fdiv_i(split, p.nc) * p.nc;
   if (threadIdx.x >= NT) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(KC<L, FLAT, MODE>::PREGS));
    segment<L, FLAT, 1, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, cpy, chunk, 0, seq);
   } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(KC<L, FLAT, MODE>::CREGS));
    segment<L, FLAT, 2, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, cpy, chunk, 0, seq);
   }
   return;
  } else
  if (segment<L, FLAT, 0, MODE>(p, S, b, pair, split == 0, start, end, seq, n_keys, split - fdiv_i(split, p.nc) * p.nc,
                 chunk, 0, SPEC ? seq_ld : seq))
   return;
  seq = seq_ld; // (miss: redo with the real length)
  }
 }
 if constexpr (FLAT && (L == 8)) {
  if (p.coop && threadIdx.x == 0) {
   cp_async4(smem_u32(&S.sense), p.ws_cnt + 30022);
   cp_commit();
  }
 }
 // grid (G): CTA c takes keys [c*T/G, (c+1)*T/G) of all sequences' keys end to end; warp 0 builds its segments
 constexpr bool fpart = true;
 if constexpr (Cfg<L, FLAT>::WS) {
  if (threadIdx.x == 32) {
   for (int st = 0; st < Cfg<L, FLAT>::STAGES; ++st) {
    mbar_init_n(&S.full[st], Cfg<L, FLAT>::NP);
    mbar_init_n(&S.empty[st], Cfg<L, FLAT>::NT);
   }
   mbar_fence_init();
  }
 }
 if (threadIdx.x < 32) {
  int run = 0;
  int incl_l = 0, n_l = 0, seq_l = 0;
  for (int b0 = 0; b0 < p.B; b0 += 32) {
   const int b = b0 + (int)threadIdx.x;
   int n = 0;
   if (b < p.B) {
    const int seq = (__ldg(p.seq_lens + b) + QB_LOFF);
    const int lo = (SPZ ? 0 : p.window) ? max(0, seq + 1 - (SPZ ? 0 : p.window)) : 0;
    n = seq + L - lo;
    seq_l = seq;
   }
   int incl = n;
#pragma unroll
   for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, incl, o);
    if ((int)threadIdx.x >= o) incl += t;
   }
   if (b < p.B) S.cum[b + 1] = run + incl;
   run += __shfl_sync(0xffffffffu, incl, 31);
   incl_l = incl;
   n_l = n;
  }
  if (threadIdx.x == 0) S.cum[0] = 0;
  if (fpart && (!SPZ && p.B > 32)) { // many sequences: generic partition by lane 0
   __syncwarp();
   if (threadIdx.x == 0) {
    constexpr int SEGKF = (L == 8) ? 600 : 400;
    const int64_t Tg = (int64_t)S.cum[p.B] + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
    int csg = (int)((int64_t)blockIdx.x * Tg / gridDim.x), ceg = (int)((int64_t)(blockIdx.x + 1) * Tg / gridDim.x);
    if (SEGKF > 0) {
     auto vmapg = [&](int v) -> int {
      int lo_b = 0, hi_b = p.B - 1;
      while (lo_b < hi_b) {
       const int mid = (lo_b + hi_b + 1) >> 1;
       if (S.cum[mid] + mid * SEGKF <= v) lo_b = mid; else hi_b = mid - 1;
      }
      return min(v - lo_b * SEGKF, S.cum[lo_b + 1]);
     };
     csg = vmapg(csg);
     ceg = vmapg(ceg);
    }
    int b = 0, n = 0;
    while (S.cum[b + 1] <= csg) ++b;
    for (; b < p.B && S.cum[b] < ceg && n < MAXSEG; ++b) {
     S.seg[n][0] = b;
     S.seg[n][1] = max(csg, S.cum[b]) - S.cum[b];
     S.seg[n][2] = min(ceg, S.cum[b + 1]) - S.cum[b];
     ++n;
    }
    S.nseg = n;
    S.fcs = csg;
    S.fce = ceg;
   }
  } else if (fpart) {
   const unsigned FULL = 0xffffffffu;
   const int lane_f = (int)threadIdx.x;
   constexpr int SEGKF = (L == 8) ? 600 : 400;
   const int excl = incl_l - n_l;
   const int64_t Tf = (int64_t)__shfl_sync(FULL, incl_l, 31) + (SEGKF > 0 ? (int64_t)(p.B - 1) * SEGKF : 0);
   const int cf = blockIdx.x, Gf = gridDim.x;
   int csf = (int)((int64_t)cf * Tf / Gf), cef = (int)((int64_t)(cf + 1) * Tf / Gf);
   if (SEGKF > 0) { // virtual -> real: last request whose virtual start is <= v
    const int vstart = excl + lane_f * SEGKF;
    const unsigned ms = __ballot_sync(FULL, lane_f < p.B && vstart <= csf);
    const unsigned me = __ballot_sync(FULL, lane_f < p.B && vstart <= cef);
    const int bs = 31 - __clz(ms), be = 31 - __clz(me);
    const int is = __shfl_sync(FULL, incl_l, bs), ie = __shfl_sync(FULL, incl_l, be);
    csf = min(csf - bs * SEGKF, is);
    cef = min(cef - be * SEGKF, ie);
   }
   // segments: sequences with cum[b + 1] > cs and cum[b] < ce
   const bool in = lane_f < p.B && incl_l > csf && excl < cef;
   const unsigned mi = __ballot_sync(FULL, in);
   const int rank = __popc(mi & ((1u << lane_f) - 1u));
   if (in && rank < MAXSEG) {
    S.seg[rank][0] = lane_f;
    S.seg[rank][1] = max(csf, excl) - excl;
    S.seg[rank][2] = min(cef, incl_l) - excl;
   }
   if (lane_f == 0) {
    S.nseg = min(__popc(mi), MAXSEG);
    S.fcs = csf;
    S.fce = cef;
   }
   if (mi != 0u && csf < cef) { // page indices of the first tiles toward L2
    const int b0 = __ffs(mi) - 1;
    const int seqb = __shfl_sync(FULL, seq_l, b0), exb = __shfl_sync(FULL, excl, b0), inb = __shfl_sync(FULL, incl_l, b0);
    const int lob = (SPZ ? 0 : p.window) ? max(0, seqb + 1 - (SPZ ? 0 : p.window)) : 0;
    const int s0 = max(csf, exb) - exb + lob, s1 = min(cef, inb) - exb + lob;
    const int cend = min(min(s1, seqb), s0 + Cfg<L, FLAT>::STAGES * TILE);
    if (cend > s0) {
     const long long e0 = (long long)b0 * p.max_pages + (s0 >> (SPZ ? 0 : p.lp));
     const long long e1 = (long long)b0 * p.max_pages + ((cend - 1) >> (SPZ ? 0 : p.lp));
     const long long l0 = e0 >> 5, l1 = e1 >> 5;
     if (l0 + lane_f <= l1) asm volatile("prefetch.global.L2 [%0];" ::"l"(p.page_table + ((l0 + lane_f) << 5)));
    }
   }
  }
 }
 __syncthreads();
 const int64_t T0 = S.cum[p.B];
 // crossing a request boundary costs a whole extra segment, so shares are cut in a virtual key space with SEGK
 // keys inserted before each request after the first, then mapped back
 constexpr int SEGK = (L == 8) ? 600 : 400;
 const int64_t T = T0 + (int64_t)(p.B - 1) * SEGK;
 const int c = blockIdx.x, G = gridDim.x;
 const int cpart = c;
 int cs, ce;
 if constexpr (fpart) {
  cs = S.fcs;
  ce = S.fce;
 } else {
  cs = (int)((int64_t)cpart * T / G);
  ce = (int)((int64_t)(cpart + 1) * T / G);
 }
 int vc = c;
 if (!fpart) {
  auto vmap = [&](int v) -> int {
   int lo_b = 0, hi_b = p.B - 1;
   while (lo_b < hi_b) {
    const int mid = (lo_b + hi_b + 1) >> 1;
    if (S.cum[mid] + mid * SEGK <= v) lo_b = mid; else hi_b = mid - 1;
   }
   return min(v - lo_b * SEGK, S.cum[lo_b + 1]);
  };
  cs = vmap(cs);
  ce = vmap(ce);
 }
 if (cs >= ce) {
  if constexpr (L == 8) {
   if (p.coop) { // still part of the grid-wide finalize
    if constexpr (Cfg<L, FLAT>::WS) {
     if (threadIdx.x < Cfg<L, FLAT>::NT) flat_finalize<L, true, Cfg<L, FLAT>::NT, SPZ ? 1 + SPZ_F32 : 0>(p, &S.sense);
    } else {
     flat_finalize<L, false, Cfg<L, FLAT>::NTX, SPZ ? 1 + SPZ_F32 : 0>(p, &S.sense);
    }
   }
  }
  return;
 }
 if (threadIdx.x == 0 && !fpart) {
  int b = 0, n = 0;
  while (S.cum[b + 1] <= cs) ++b;
  for (; b < p.B && S.cum[b] < ce && n < MAXSEG; ++b) {
   S.seg[n][0] = b;
   S.seg[n][1] = max(cs, S.cum[b]) - S.cum[b];
   S.seg[n][2] = min(ce, S.cum[b + 1]) - S.cum[b];
   ++n;
  }
  S.nseg = n;
 }
 if (!fpart) __syncthreads();
 const int nseg = S.nseg;
 auto run_segments = [&](auto role) {
  constexpr int R = decltype(role)::value;
  int tb = 0;
#pragma unroll 1
  for (int k = 0; k < nseg; ++k) {
   const int b = S.seg[k][0];
   const int seq = (__ldg(p.seq_lens + b) + QB_LOFF);
   const int lo = (SPZ ? 0 : p.window) ? max(0, seq + 1 - (SPZ ? 0 : p.window)) : 0;
   const int n_keys = seq + L - lo;
   const int s0 = S.seg[k][1] + lo, s1 = S.seg[k][2] + lo;
   if (s0 < s1) {
    segment<L, FLAT, R, MODE>(p, S, b, pair, s0 == lo, s0, s1, seq, n_keys, vc - fdiv_i(vc, p.nc) * p.nc, 0,
              0, 0,
              Cfg<L, FLAT>::WS && k == 0);
    tb += (s1 - s0 + TILE - 1) / TILE;
   }
  }
 };
 if constexpr (Cfg<L, FLAT>::WS) {
  // separate code per role, so the producer warpgroup can hand its registers to the consumers
  if (threadIdx.x >= Cfg<L, FLAT>::NT) {
   asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(MX ? 56 : Cfg<L, FLAT>::PREGS));
   run_segments(std::integral_constant<int, 1>());
  } else {
   asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(MX ? 136 : Cfg<L, FLAT>::CREGS));
   run_segments(std::integral_constant<int, 2>());
   if constexpr (L == 8) {
    if (p.coop) flat_finalize<L, true, Cfg<L, FLAT>::NT, SPZ ? 1 + SPZ_F32 : 0>(p, &S.sense);
   }
  }
 } else {
  run_segments(std::integral_constant<int, 0>());
  if constexpr (FLAT && (L == 8)) {
   if (p.coop) flat_finalize<L, false, Cfg<L, FLAT>::NTX, SPZ ? 1 + SPZ_F32 : 0>(p, &S.sense);
  }
 }
}
template <int L, bool FLAT, int MODE = 0>
__global__ void __launch_bounds__(KC<L, FLAT, MODE>::NTX, KC<L, FLAT, MODE>::MINB) attn_kernel(const __grid_constant__ Params p) { attn_body<L, FLAT, MODE, 0>(p); }
// MX: register-capped launch (first wave resident beside the lean qkv GEMM before it ends)
template <int L, bool FLAT, int MODE>
__global__ void __maxnreg__(96) attn_kernel_mxf(const __grid_constant__ Params p) { attn_body<L, FLAT, MODE, 96>(p); }
} // namespace
template <int L>
void launch(const Params& p0, dim3 grid, cudaStream_t stream, int cs, bool pdl) {
 Params p = p0;
 static bool init = false;
 const int sm_f = (int)sizeof(Smem<L, true>) + 1024, sm_n = (int)sizeof(Smem<L, false>) + 1024;
 const int sm = p.flat ? sm_f : sm_n;
 static int occ_c = 0, occ_f = 0, nsm = 0;
 static int occ_c1 = 0, occ_sp = 0, occ_sp1 = 0;
 typedef void (*KernFn)(const Params);
 // per-request kernels, one build per launch mode
 static const KernFn kn[4] = {0, attn_kernel<L, false, 1>, 0, attn_kernel<L, false, 3>};
 static const KernFn kn1[4] = {0, attn_kernel<L, false, 5>, 0, attn_kernel<L, false, 7>};
 static const KernFn ksp[4] = {0, attn_kernel<L, false, 9>, 0, attn_kernel<L, false, 11>};
 static const KernFn ksp1[4] = {0, attn_kernel<L, false, 13>, 0, attn_kernel<L, false, 15>};
 static const KernFn kw[4] = {0, attn_kernel<L, false, 17>, 0, attn_kernel<L, false, 19>};
 constexpr int NTW = KC<L, false, 17>::NTX;
 static int occ_w = 0;
 if (!init) {
  for (int m = 1; m < 4; m += 2)
   cudaFuncSetAttribute(kn[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
  cudaFuncSetAttribute(kn1[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
  cudaFuncSetAttribute(kn1[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
  for (int m = 1; m < 4; m += 2) {
   cudaFuncSetAttribute(ksp[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
   cudaFuncSetAttribute(ksp1[m], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
  }
  cudaFuncSetAttribute(attn_kernel<L, true, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
  cudaFuncSetAttribute(attn_kernel<L, true, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
  cudaFuncSetAttribute(attn_kernel<L, true, 33>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
  cudaFuncSetAttribute(attn_kernel<L, true, 35>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
  cudaFuncSetAttribute(attn_kernel<L, true, 97>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
  if constexpr (L == 1) cudaFuncSetAttribute(attn_kernel_mxf<1, true, 97>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
  cudaFuncSetAttribute(attn_kernel<L, true, 99>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
#if defined(VJA_QBK) && !defined(VJA_QBC)
  if constexpr (L == 8) {
   cudaFuncSetAttribute(attn_kernel<L, true, 161>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
   cudaFuncSetAttribute(attn_kernel<L, true, 163>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
   cudaFuncSetAttribute(attn_kernel<L, true, 225>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
   cudaFuncSetAttribute(attn_kernel<L, true, 227>, cudaFuncAttributeMaxDynamicSharedMemorySize, sm_f);
  }
#endif
  cudaFuncSetAttribute(kw[1], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
  cudaFuncSetAttribute(kw[3], cudaFuncAttributeMaxDynamicSharedMemorySize, sm_n);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_w, kw[3], NTW, sm_n);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c, kn[3], Cfg<L, false>::NTX, sm_n);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_c1, kn1[3], Cfg<L, false>::NTX, sm_n);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp, ksp[3], Cfg<L, false>::NTX, sm_n);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_sp1, ksp1[3], Cfg<L, false>::NTX, sm_n);
  {
   int o1 = 0, o2 = 0, o3 = 0;
   cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o1, attn_kernel<L, true, 3>, Cfg<L, true>::NTX, sm_f); // (coop instances)
   cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o2, attn_kernel<L, true, 35>, Cfg<L, true>::NTX, sm_f);
   cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o3, attn_kernel<L, true, 99>, Cfg<L, true>::NTX, sm_f);
   occ_f = std::min(o1, std::min(o2, o3));
#if defined(VJA_QBK) && !defined(VJA_QBC)
   if constexpr (L == 8) {
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o2, attn_kernel<L, true, 163>, Cfg<L, true>::NTX, sm_f);
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o3, attn_kernel<L, true, 227>, Cfg<L, true>::NTX, sm_f);
    occ_f = std::min(occ_f, std::min(o2, o3));
   }
#endif
  }
  int dev;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  init = true;
 }
 // the cooperative finalize waits for every split of a request: only when the whole grid is resident
 Params q = p;
 if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)(p.flat ? occ_f : occ_c) * nsm) q.coop = 0;
 constexpr bool cl = false; // (no cluster plans)
 // flat, page-1 layout (SGLang's H200 serving layout): caches < 4 GB, full layer (no window, no RoPE), <= 32 sequences
 // (SPZ instances: they keep only the warp-parallel flat partition, one lane per sequence)
 const bool spz = p.flat && p.P == 1 && p.off32 && p.window == 0 && p.rope == 0 && p.B <= 32;
 KernFn kern = p.flat ? (q.coop ? (KernFn)attn_kernel<L, true, 3> : (KernFn)attn_kernel<L, true, 1>) : kn[cl ? 2 : (q.coop ? 3 : 1)];
 if (spz) kern = p.qf32 ? (q.coop ? (KernFn)attn_kernel<L, true, 99> : (L == 1 ? (KernFn)attn_kernel_mxf<1, true, 97> : (KernFn)attn_kernel<L, true, 97>))
                       : (q.coop ? (KernFn)attn_kernel<L, true, 35> : (KernFn)attn_kernel<L, true, 33>);
#if defined(VJA_QBK) && !defined(VJA_QBC)
 if constexpr (L == 8) // QS4: q_len <= 4 steps (one padded block) on the row-remapped instances
  if (spz && p.Lt <= 4 && p.loff == 0)
   kern = p.qf32 ? (q.coop ? (KernFn)attn_kernel<L, true, 227> : (KernFn)attn_kernel<L, true, 225>)
                 : (q.coop ? (KernFn)attn_kernel<L, true, 163> : (KernFn)attn_kernel<L, true, 161>);
#endif
 if (!p.flat && !cl) {
  // every split holds at most one tile
  const long long kmax = p.window ? std::min<long long>((long long)p.window + L - 1, (long long)p.max_pages * p.P)
                  : (long long)p.max_pages * p.P;
  if ((long long)p.n_splits * 64 >= kmax) kern = kn1[q.coop ? 3 : 1];
 }
 // one sequence, page size 1: speculative-length builds
 if (!p.flat && !cl && p.B == 1 && p.P == 1 && p.max_pages >= p.Lt && (int)grid.y == 1) {
  const bool one = kern != kn[q.coop ? 3 : 1];
  kern = one ? ksp1[q.coop ? 3 : 1] : ksp[q.coop ? 3 : 1];
 }
 if (q.coop && !p.flat && !cl) {
  // the launched instance must hold the whole grid, else its grid barrier would wait forever
  int occ_k = occ_c;
  KernFn plain = kn[1];
  if (kern == kn1[3]) { occ_k = occ_c1; plain = kn1[1]; }
  if (kern == ksp[3]) { occ_k = occ_sp; plain = ksp[1]; }
  if (kern == ksp1[3]) { occ_k = occ_sp1; plain = ksp1[1]; }
  if ((long long)grid.x * grid.y * grid.z > (long long)occ_k * nsm) {
   q.coop = 0;
   kern = plain;
  }
 }
 const bool wsr = p.wsr && !p.flat && !cl;
 if (wsr) { // (the plan admits one wave only)
  if (q.coop && (long long)grid.x * grid.y * grid.z > (long long)occ_w * nsm) q.coop = 0;
  kern = kw[q.coop ? 3 : 1];
 }
 const int nthr = p.flat ? Cfg<L, true>::NTX : (wsr ? NTW : Cfg<L, false>::NTX);
 if (cl || pdl) {
  // cluster dims and / or PDL (the kernel waits with griddepcontrol.wait before reading qkv)
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(nthr, 1, 1);
  cfg.dynamicSmemBytes = sm;
  cfg.stream = stream;
  cudaLaunchAttribute attr[2];
  int na = 0;
  if (pdl) {
   attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
   attr[na].val.programmaticStreamSerializationAllowed = 1;
   ++na;
  }
  cfg.attrs = attr;
  cfg.numAttrs = na;
  cudaLaunchKernelEx(&cfg, kern, q);
 } else {
  kern<<<grid, nthr, sm, stream>>>(q);
 }
}
typedef CUresult (*EncodeTiledFn)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                 const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                 CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
    torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
    torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
    int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
    int64_t cs, int64_t ncl,
    int64_t tma) {
 Params p;
 p.qf32 = qkv.scalar_type() == torch::kFloat32 ? 1 : 0;
 p.qkv = p.qf32 ? nullptr : reinterpret_cast<const __nv_bfloat16*>(qkv.data_ptr());
 p.qkvf = p.qf32 ? qkv.data_ptr<float>() : nullptr;
 p.seq_lens = seq_lens.data_ptr<int>();
 p.cache_loc = cache_loc.data_ptr<int64_t>();
 p.k_cache = reinterpret_cast<uint8_t*>(k_cache.data_ptr());
 p.v_cache = reinterpret_cast<uint8_t*>(v_cache.data_ptr());
 p.page_table = page_table.data_ptr<int>();
 p.k_scale = k_scale.data_ptr<float>();
 p.v_scale = v_scale.data_ptr<float>();
 p.inv_freq = inv_freq.data_ptr<float>();
 p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
 p.ws_acc = ws_acc.data_ptr<float>();
 p.ws_l = ws_l.data_ptr<float>();
 p.ws_cnt = ws_cnt.data_ptr<int>();
 p.B = (int)B; p.Hq = (int)Hq; p.Hkv = (int)Hkv; p.P = (int)P;
 TORCH_CHECK(P > 0 && (P & (P - 1)) == 0, "page size must be a power of two");
 TORCH_CHECK(k_cache.numel() / (Hkv * 64) < (1LL << 31), "cache rows must fit in 31 bits");
 p.lp = 0;
 while ((1 << p.lp) < P) ++p.lp;
 p.max_pages = (int)page_table.size(1);
 p.window = (int)window; p.rope = (int)rope; p.n_splits = (int)n_splits; p.flat = (int)flat; p.nc = (int)nc;
 p.ns_magic = (n_splits >= 2 && n_splits <= 1024) ? (unsigned)(((1ull << 32) + (uint64_t)n_splits - 1) / (uint64_t)n_splits) : 0u;
 TORCH_CHECK(n_splits <= 1024, "n_splits <= 1024");
 p.cs = (int)cs; p.ncl = (int)ncl;
 p.ld_qkv = (int)qkv.stride(-2);
 p.row_bytes = (int)(Hkv * 64);
 TORCH_CHECK((p.row_bytes & (p.row_bytes - 1)) == 0, "Hkv * 64 must be a power of two");
 p.lrb = 0;
 while ((1 << p.lrb) < p.row_bytes) ++p.lrb;
 p.off32 = (k_cache.numel() < (1LL << 32) && v_cache.numel() < (1LL << 32)) ? 1 : 0;
 TORCH_CHECK(ws_acc.numel() < (1LL << 31), "workspace too large");
 TORCH_CHECK(B * (Hkv / 2) <= 4096, "at most 4096 (sequence, kv pair) slots in the counter workspace");
 TORCH_CHECK(qkv.numel() < (1LL << 31), "qkv too large");
 TORCH_CHECK((out.numel() < (1LL << 31) && page_table.numel() < (1LL << 31)), "out / page table too large");
 p.scale_log2 = (float)scale_log2;
 dim3 grid((unsigned)n_splits, flat ? 1u : (unsigned)B, (unsigned)(Hkv / 2));
 cudaStream_t stream = at::cuda::getCurrentCUDAStream();
 p.coop = (int)((tma >> 1) & 1);
 p.wsr = (int)((tma >> 2) & 1);
 const bool pdl = ((tma >> 16) & 1);
 p.trig = pdl ? (int)((tma >> 17) & 3) : 0;
 p.Lt = (tma >> 24) & 255 ? (int)((tma >> 24) & 255) : (int)L;
 p.loff = (int)((tma >> 32) & 255);
#ifdef VJA_QBC
 {
  const int nb = (int)((tma >> 40) & 255); // QBC: blocks in this launch
  p.qbc = nb > 1 ? 1 : 0;
  if (nb > 1) {
   TORCH_CHECK(!flat && B * (Hkv / 2) * nb <= 4096, "QBC: per-sequence grids, at most 4096 (block, sequence, pair) slots");
   grid.z *= (unsigned)nb;
  }
 }
#endif
 if (L == 1) launch<1>(p, grid, stream, (int)cs, pdl);
 else launch<8>(p, grid, stream, (int)cs, pdl);
}
"""
_VJ_CPP_SRC = r"""void run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor cache_loc, torch::Tensor k_cache,
    torch::Tensor v_cache, torch::Tensor page_table, torch::Tensor k_scale, torch::Tensor v_scale,
    torch::Tensor inv_freq, torch::Tensor out, torch::Tensor ws_acc, torch::Tensor ws_l,
    torch::Tensor ws_cnt, int64_t B, int64_t L, int64_t Hq, int64_t Hkv, int64_t P, int64_t window,
    int64_t rope, int64_t n_splits, int64_t flat, int64_t nc, double scale_log2,
    int64_t cs, int64_t ncl,
    int64_t tma);
"""
_VJ__MOD = None
_VJ__MODQ = None
_VJ__MODC = None
_VJ__INV_FREQ = {}
_VJ__NUM_SMS = {}

def _VJ__cached(cache, key, make):
 """Memoized builder for device properties and small derived tensors."""
 value = cache.get(key)
 if value is None:
  value = make()
  cache[key] = value
 return value

def _VJ__build(tag="", flags=()):
 # Fixed build: sm_90a only.
 from torch.utils.cpp_extension import load_inline
 return load_inline(
   name=f"okc_vja_f32f{tag}pqm_spz2b_90a_u168np_mxf96_lpf_qbc_q4i_nfx",
   cpp_sources=_VJ_CPP_SRC,
   cuda_sources=_VJ_CUDA_SRC,
   functions=["run"],
   extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a",
       "--expt-relaxed-constexpr", *flags],
   verbose=False,
  )

def _VJ__module(qb=False):
 global _VJ__MOD, _VJ__MODQ, _VJ__MODC
 if qb == 2: # QBC: all 8-token blocks of a step in one launch (only q_len 9..64 per-sequence steps load it)
  if _VJ__MODC is None:
   _VJ__MODC = _VJ__build(tag="qbc", flags=("-DVJA_QBK", "-DVJA_QBC"))
  return _VJ__MODC
 if qb: # QB: the build with runtime row offsets (only q_len > 8 steps load it)
  if _VJ__MODQ is None:
   _VJ__MODQ = _VJ__build(tag="qb", flags=("-DVJA_QBK",))
  return _VJ__MODQ
 if _VJ__MOD is None:
  _VJ__MOD = _VJ__build(flags=())
 return _VJ__MOD

def _VJ__inv_freq(theta, device, n_pairs=_VJ_HEAD_DIM // 2):
 """RoPE inverse frequencies, 1 / theta^(2i / head_dim), one per pair."""
 def make():
  if theta:
   t = 1.0 / (theta ** (torch.arange(0, 2 * n_pairs, 2, device=device).float() / (2 * n_pairs)))
  else:
   t = torch.zeros(n_pairs, device=device)
  return t.float().contiguous()
 return _VJ__cached(_VJ__INV_FREQ, (float(theta), str(device), n_pairs), make)

def _VJ__num_sms(device):
 return _VJ__cached(_VJ__NUM_SMS, str(device), lambda: torch.cuda.get_device_properties(device).multi_processor_count)

def _VJ__splits(tiles, quota):
 """Splits per (sequence, KV pair): at least 1, at most one per tile."""
 return max(1, min(tiles, quota))

def _VJ__copies(n, cap):
 """Workspace copies: at least 1, at most cap."""
 return max(1, min(n, cap))

def _VJ__headroom(target):
 """The per-request grids run slightly below the CTA target."""
 return (target * _VJ_PLAN_HEADROOM_NUM) // _VJ_PLAN_HEADROOM_DEN

def _vja_perseq_full(B, pairs, keys, sms):
 """Full layers: the per-sequence grid (splits of every (sequence, KV pair) unit) instead of the flat grid (equal shares of
    all keys): always when 64 x units <= SMs; up to 64 x units <= 2 x SMs while its split chain stays short
    (ceil(tiles / splits) <= VJA_PSQ_TILES; past that the flat grid's equal shares win)."""
 units = B * pairs
 if 64 * units <= sms:
  return True
 if 64 * units > 2 * sms:
  return False
 tiles = max(1, -(-keys // _VJ_TILE_KEYS))
 n = _VJ__splits(tiles, _VJ__headroom(2 * sms) // units)
 return -(-tiles // n) <= VJA_PSQ_TILES

def _VJ__plan(B, pairs, L, window, max_pages, P, device, lt=0):
 """Launch plan for a shape: n_splits CTAs per (sequence, KV pair) or, flat, per KV pair over all
    sequences; clusters of cs CTAs reduce through DSMEM (ncl clusters per request); nc workspace copies."""
 sms = _VJ__num_sms(device)
 target = 2 * sms
 if not window and L == 8 and lt == 0 and pairs == 1 and VJA_PQFL_MIN_B <= B <= VJA_PQFL_MAX_B:
  tiles_ = max(1, (max_pages * P + _VJ_TILE_KEYS - 1) // _VJ_TILE_KEYS)
  n_ = _VJ__splits(tiles_, sms // B)
  if -(-tiles_ // n_) <= VJA_PQFL_TILES:
   # PQ8 (warp-specialized, one CTA per SM, one wave, cooperative finalize): its overlapped tile loop beats the
   # 2/SM per-sequence and the flat q8 grids while the chain is short (true q_len 8 only: padded QS blocks lose)
   return dict(n_splits=n_, flat=0, cs=0, ncl=1, nc=1, coop=1, wsr=1)
 if not window and 1 < B <= _VJ_MAX_BATCH and not _vja_perseq_full(B, pairs, max_pages * P, sms):
  # Full layer, several sequences: equal shares of all sequences' keys, one CTA pass per SM pair.
  return dict(n_splits=max(1, target // pairs), flat=1, cs=0, ncl=1, nc=1)
 keys_max = min(window + L - 1, max_pages * P) if window else max_pages * P
 tiles = max(1, (keys_max + _VJ_TILE_KEYS - 1) // _VJ_TILE_KEYS)
 reqs = B * pairs
 if not window:
  # Few long sequences: plain split-KV over 2 CTAs per SM (clusters slower).
  if L == 8:
   n = _VJ__splits(tiles, _VJ__headroom(target) // reqs)
   return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_VJ__copies(n, 8), coop=int(n * reqs <= target))
  # (plus the cooperative finalize when resident; 8 workspace copies against red contention). WS (wsr): the
  # warp-specialized q_len-1 build (producer warps stream the K / V tiles, consumers run QK / PV) once every split holds
  # >= 3 tiles - a chain long enough for the overlap to pay (measured 1-token 80K +0.72%, few-sequence long decode
  # +1.3..3.2%; shorter chains tie or lose)
  n = _VJ__splits(tiles, _VJ__headroom(target) // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=_VJ__copies(n, 8), coop=1, wsr=int(L == 1 and B * L <= 64 and tiles >= 3 * n))
 if L == 1 and reqs < 24:
  # Few sequences, sliding: plain split-KV, one tile per CTA, one workspace copy (reached only by windows whose rows
  # per step exceed SWD_MAX_BYTES at < 24 sequences, i.e. windows longer than swd's 2048-key capacity).
  n = _VJ__splits(tiles, target // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
 if L == 8 and reqs < 16:
  if window and B * L >= 65 and reqs <= sms:
   # from 65 tokens the qkv runs on whole-SM CTAs (rqx_k / dg5 / sx), so no attention CTA lands before its exit and
   # the warp-specialized PQ8 loop at one CTA per SM (as for >= 16 sequences below) beats the 2-per-SM grid
   n = _VJ__splits(tiles, sms // reqs)
   return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1, wsr=1)
  # q_len 8, few sequences: one tile per CTA + cooperative finalize beats clusters (headroom: a cooperative grid
  # keeps free slots, as below)
  n = _VJ__splits(tiles, _VJ__headroom(target) // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
 if L == 8 and reqs >= 16:
  # q_len 8, many sequences: ~94 KB CTAs, plus the cooperative finalize; up to sms / 8 units two per SM (MINB 2:
  # half the tiles per CTA chain), more units one per SM (the finalize's merge grows with the splits).
  if L == 8 and window and reqs <= sms:
   # PQ8 (warp-specialized, one CTA per SM, one wave): its tile loop is ~1.5x the plain loop's rate, so one
   # CTA per SM with twice the tiles beats two per SM (and halves the merge's partials)
   n = _VJ__splits(tiles, sms // reqs)
   return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1, wsr=1)
  n = _VJ__splits(tiles, (target if 8 * reqs <= sms else sms) // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1, coop=1)
 if reqs >= 24:
  # Many sequences: clusters no longer fit one CTA per SM; plain split-KV spreads evenly. q_len 1: three CTAs per SM
  # are resident (small q_len-1 footprint), so the splits fill 3 x SMs: shorter per-CTA tile chains (32 sliding
  # sequences: 4 -> ~3 tiles per CTA), measured ahead of 2 x SMs at 32-64 sequences, even at 24 (and ahead of 4 x SMs)
  n = _VJ__splits(tiles, ((VJA_Q1_CTAS_PER_SM * sms) if L == 1 else target) // reqs)
  return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)
 n = _VJ__splits(tiles, target // reqs) # (not reached for q_len 1 / 8)
 return dict(n_splits=n, flat=0, cs=0, ncl=1, nc=1)

def _VJ__launch(data, ws, pdl, trig, out=None, lt=0, loff=0):
 """One attention launch: ws = (acc, l, cnt) (_vja_workspace), pdl: PDL behind the qkv GEMM, trig: where the
    o projection may launch (0 after the tile loop, 2 at kernel start)."""
 cfg = data["config"]
 B, L = cfg["batch"], cfg["q_len"]
 hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
 if 1 < L < 8:
  # QS: one 8-token QB block (row stride q_len; rows >= q_len padding, never stored)
  o = out if out is not None else torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=data["qkv"].device)
  return _VJ__launch(dict(data, config=dict(cfg, q_len=8)), ws, pdl, trig, o, L, 0)
 if L > 8:
  # QB: 8-token blocks in order (the last overlaps its predecessor: same rows recomputed, same cache bytes); each
  # block after the first starts after the previous one completed (no PDL: its pre-wait part reads the cache rows
  # the previous block wrote). Positions and rows offset by the block's first token.
  o = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=data["qkv"].device)
  d8 = dict(data, config=dict(cfg, q_len=8))
  offs = list(range(0, L - 8, 8)) + [L - 8]
  for i, off in enumerate(offs):
   _VJ__launch(d8, ws, pdl and i == 0, trig if i == len(offs) - 1 else 0, o, L, off)
  return o
 qkv = data["qkv"]
 device = qkv.device
 pairs = hkv // 2
 window = cfg["window"]
 page_table = data["page_table"]
 if out is None:
  out = torch.empty((B, L, hq * d), dtype=torch.bfloat16, device=device)
 plan = _VJ__plan(B, pairs, L, window, page_table.shape[1], P, device, lt)
 n_splits, flat, cs, ncl, nc = plan["n_splits"], plan["flat"], plan["cs"], plan["ncl"], plan["nc"]
 # Cooperative finalize only for the long single-request grids (one SM would read and zero tens of KB).
 if flat: # the kernel re-checks residency
  coop = int(plan.get("coop", int(L == 8 and
           n_splits * pairs <= 2 * _VJ__num_sms(device))))
 else:
  coop = int(plan.get("coop", 0 if (cs > 1 or n_splits < 64) else
        int(n_splits * B * pairs <= 2 * _VJ__num_sms(device))))
 # bits 17-18: trigger point
 tma = (coop << _VJ_COOP_BIT) | (plan.get("wsr", 0) << 2) | (int(bool(pdl)) << _VJ_PDL_BIT) | (int(trig) << 17) | (lt << 24) | (loff << 32)
 if flat or cs <= 1:
  cs, ncl = 0, 1
 ws_acc, ws_l, ws_cnt = ws
 assert B * pairs * nc * L * _VJ_Q_HEADS_PER_PAIR * _VJ_HEAD_DIM <= ws_acc.numel(), "VJA workspace"
 scale_log2 = cfg["sm_scale"] * cfg["qk_scale_factor"] * _VJ_LOG2E
 _VJ__module(lt > 0).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], page_table,
      data["k_scale"], data["v_scale"], _VJ__inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l,
      ws_cnt, B, L, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n_splits, flat, nc, scale_log2,
      cs, ncl, tma)
 return out
# VJA workspace (prepare's state["vja_ws"]): FP32 accumulators and per-(sequence, KV pair) words. At rest the
# accumulators, the l sums and the last-CTA tickets (cnt[bp]) are zero (the finalizing CTAs restore them). The
# cooperative barriers use two parity counters per slot (cnt[8192 + bp], cnt[12288 + bp]) and an epoch word
# (cnt[24576 + bp]); the last arriver zeroes the other parity counter and advances the epoch. Those words carry only
# barrier sequencing between launches (which counter this launch uses), never values derived from a call's data or
# read into any output.
VJA_WS_ROWS = 1 << 16 # >= sequences * KV pairs * workspace copies * q_len * 16 of every plan _vja_use admits

def _vja_workspace(device):
 return (torch.zeros(VJA_WS_ROWS * _VJ_HEAD_DIM, dtype=torch.float32, device=device),
    torch.zeros(VJA_WS_ROWS, dtype=torch.float32, device=device),
    torch.zeros(max(VJA_WS_ROWS, 32768), dtype=torch.int32, device=device))

def _vja_use(cfg, tokens, data, num_sms):
 """Where the one-kernel attention (split-KV, in-kernel merge into the workspace, gated norm in its finalize) runs
    instead of qkv_post + the persistent / split-KV attention + a separate merge kernel. In the layer its cost is the
    merge's few round trips, the alternatives' is a second kernel hop plus their merge kernel's round trips:
    - sliding-window decode steps beyond swd's byte bound (SWD_MAX_BYTES; below it swd, one kernel with a cluster
      merge, is faster);
    - other steps with few sequences (64 x sequences <= SMs): every request's keys are split over (nearly) all SMs, so
      the alternatives' merge kernel reads a long slot list after a hop; here the merge is in-kernel;
    - sliding-window steps above DG5_MAX_TOKENS tokens (qkv on sx / rqx / cuBLAS: no early-start room for attn_vfy's
      pre-wait gathers, as in _swa_plan);
    - every sliding-window q_len-8 step from VJA_VFY_MIN_TOKENS (its one launch replaces qkv_post + attn_vfy + combine3
      and two hops; measured ahead at 24-256 tokens, also behind the T <= 64 engines' FP32 rows);
    - full-layer q_len-8 steps from VJA_FLAT_MIN_TOKENS (the flat grid, BF16 qkv rows: their qkv projection runs on
      cuBLAS / lt; measured ahead of rqx + qkv_post + attn_vfy + combine3 at 96-256 tokens (+0.7% at 96, +2.2% at 112),
      the flat grid with FP32 rows behind rqx was not), and below that from VJA_FLAT_MIN_KEYS cached keys per step
      when the plan is flat (3..11 sequences: the attn_vfy + combine3 path costs more per key, the flat grid a fixed
      ~2-4 us; measured +1.2..4.6% at 60K-1.1M keys, -0.3..-2.5% at 12K-24K)."""
 if not _pow2_page(cfg):
  return False
 if (VJA_QS and 1 < cfg["q_len"] < 8 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
   and cfg["batch"] <= _VJ_MAX_BATCH):
  # QS: as the q_len-8 step of the same sequences (one 8-token QB block, padding rows masked), where the padded
  # block pays: from 3 rows (q_len 2 keeps swa / attn_vfy), and from enough keys per sequence for the per-sequence
  # grid's fixed chain (full layers: measured -9..-12% at 2-3K keys, +2..3.5% from 20K; one sliding sequence: -0.3..-1%)
  keys = data["page_table"].shape[1] * cfg["page_size"]
  if cfg["window"]:
   keys = min(keys, cfg["window"] + cfg["q_len"] - 1)
  if (cfg["q_len"] < VJA_QS_MIN_QLEN or keys < (VJA_QS_MIN_KEYS_SLIDING if cfg["window"] else VJA_QS_MIN_KEYS_FULL)
    or (cfg["window"] and cfg["batch"] < 2)):
   return False
  return _vja_use(dict(cfg, q_len=8, tokens=8 * cfg["batch"]), 8 * cfg["batch"], data, num_sms)
 if cfg["num_q_heads"] != 16 or cfg["num_kv_heads"] != 2 or cfg["head_dim"] != 64 or cfg["q_len"] not in (1, 8):
  # QB: q_len 9..VJA_QB_MAX_QLEN as 8-token VJA blocks (replaces qkv_post + FA3 + norm_gate)
  # (the flat full-layer grid pays its fixed costs once per block: measured behind FA3 below ~128K keys of
  # B x longest context, e.g. 3 x 20K keys -14%, 8 x 8K 0%, 16 x 80K +19%)
  if not (VJA_QB and 8 < cfg["q_len"] <= VJA_QB_MAX_QLEN and cfg["head_dim"] == 64 and cfg["num_q_heads"] == 16
     and cfg["num_kv_heads"] == 2 and cfg["batch"] <= _VJ_MAX_BATCH):
   return False
  flat = not cfg["window"] and 64 * cfg["batch"] * (cfg["num_kv_heads"] // 2) > num_sms
  # per-sequence grids pay each block's fixed chain (~5 us) once more: ahead of FA3 up to two blocks (q_len 9-16:
  # +3..7%), behind from three (q_len 24 -5%, 32 -4%, 64 -23%); the flat grid stays ahead at 4 blocks (16 x 20K, q_len 32 +12%)
  if not flat:
   return cfg["q_len"] <= (VJA_QBC_MAX_QLEN if _vja_qbc(cfg, data, num_sms) else 2 * 8)
  return cfg["batch"] * data["page_table"].shape[1] * cfg["page_size"] >= VJA_QB_FLAT_MIN_KEYS
 window = cfg["window"]
 if cfg["batch"] > _VJ_MAX_BATCH:
  return False
 if window and cfg["q_len"] == 1:
  return cfg["batch"] * min(data["page_table"].shape[1] * cfg["page_size"], window) * 256 > SWD_MAX_BYTES
 if 64 * cfg['batch'] * (cfg['num_kv_heads'] // 2) <= num_sms or (not window and _vja_perseq_full(
   cfg["batch"], cfg["num_kv_heads"] // 2, data["page_table"].shape[1] * cfg["page_size"], num_sms)):
  return (bool(window) or cfg["q_len"] != 8
      or data["page_table"].shape[1] * cfg["page_size"] >= VJA_Q8_FEW_MIN_KEYS)
 # every other full-layer decode step (more sequences than fit per-sequence grids): the flat grid (FP32 rows of the
 # stream-K / rqx GEMMs or cuBLAS's BF16 rows; measured ahead of qkv_post + attn_dec + combine at 3-200 sequences:
 # 3-8 sequences +2.6..4.4% at 30-80K context, even at 2-6K)
 if not window and cfg["q_len"] == 1:
  return True
 if _vja_flat_full(cfg, tokens, data, num_sms):
  return True
 if window and cfg["q_len"] == 8 and tokens >= VJA_VFY_MIN_TOKENS:
  return True
 return bool(window) and tokens > DG5_MAX_TOKENS
VJA_PSQ_TILES = 8 # per-sequence full-layer grids up to 2 x SMs / 64 units: longest split chain (tiles)
# PQFL: full-layer q_len-8 steps of VJA_PQFL_MIN_B..VJA_PQFL_MAX_B sequences run the PQ8 plan while its split chain is
# <= VJA_PQFL_TILES tiles (measured +0.8..0.95% at 2-4 sequences x 30-52K keys; one sequence and longer chains lose)
VJA_PQFL_MIN_B, VJA_PQFL_MAX_B, VJA_PQFL_TILES = 2, 8, 16
VJA_VFY_MIN_TOKENS = 9 # (sliding q_len-8 steps of 3-8 sequences: +1.0..2.0% over qkv_post + attn_vfy + combine3)
VJA_QB = True
VJA_QS = True # q_len 3..7 verify steps on VJA (QB build, one padded 8-token block)
VJA_QS_MIN_QLEN, VJA_QS_MIN_KEYS_FULL, VJA_QS_MIN_KEYS_SLIDING = 3, 8192, 512
VJA_QB_MAX_QLEN = 64
VJA_QBC = True
VJA_QBC_MAX_QLEN = 64
VJA_QB_FLAT_MIN_KEYS = 1 << 17
VJA_Q1_CTAS_PER_SM = 3 # resident q_len-1 split CTAs per SM targeted by the many-sequence sliding plan
VJA_FLAT_MIN_TOKENS = 96
VJA_Q8_FEW_MIN_KEYS = 4096 # few-sequence full verify: per-sequence keys from which the per-sequence grid pays
VJA_FLAT_MIN_KEYS = 49152 # few-sequence full verify: cached keys per step from which the flat grid pays

def _vja_flat_full(cfg, tokens, data=None, num_sms=None):
 if cfg["window"] or cfg["q_len"] != 8 or cfg["batch"] > _VJ_MAX_BATCH:
  return False
 if tokens >= VJA_FLAT_MIN_TOKENS:
  return True
 # fewer tokens: only where the plan is the flat grid (more sequences than per-sequence grids fit) with long contexts
 return (data is not None and num_sms is not None and not _vja_perseq_full(cfg["batch"], cfg["num_kv_heads"] // 2,
   data["page_table"].shape[1] * cfg["page_size"], num_sms)
     and cfg["batch"] * data["page_table"].shape[1] * cfg["page_size"] >= VJA_FLAT_MIN_KEYS)

def _vja_qbc(cfg, data, num_sms):
 """QBC (all 8-token blocks of a q_len 9..64 step in one per-sequence launch behind qkv_post): blocks, else 0. Only on
    the per-sequence grids without warp-specialized plans (full layers of few sequences, sliding layers with fewer
    than 16 (sequence, block) units); the cost model: qkv_post's hop once instead of a per-block re-gather + chain."""
 L, B = cfg["q_len"], cfg["batch"]
 if not (VJA_QBC and 8 < L <= VJA_QB_MAX_QLEN and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
   and cfg["head_dim"] == 64 and _pow2_page(cfg)):
  return 0
 nb = (L + 7) // 8
 pairs = cfg["num_kv_heads"] // 2
 if not cfg["window"]:
  return nb if 64 * B * pairs <= num_sms else 0
 return nb if B * pairs * nb < 16 else 0

def _VJ__launch_qbc(data, ws, trig, nb):
 cfg = data["config"]
 B, Lt = cfg["batch"], cfg["q_len"]
 hq, hkv, d, P = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
 qkv = data["qkv"]
 device = qkv.device
 pairs = hkv // 2
 window = cfg["window"]
 pt = data["page_table"]
 sms = _VJ__num_sms(device)
 target = 2 * sms
 keys_max = min(window + 7, pt.shape[1] * P) if window else pt.shape[1] * P
 tiles = max(1, (keys_max + _VJ_TILE_KEYS - 1) // _VJ_TILE_KEYS)
 reqs = B * pairs * nb
 if window: # as the q_len-8 few-sequence plan (one tile per CTA, cooperative finalize), with the per-request grids'
  # headroom: a cooperative grid keeps >= SMs / 11 free CTA slots (PDL landing can leave an SM at one CTA)
  n, nc, coop = _VJ__splits(tiles, _VJ__headroom(target) // reqs), 1, 1
 else: # as the few-sequence full plan: ~2 CTAs per SM, 8 workspace copies, coop when resident
  n = _VJ__splits(tiles, _VJ__headroom(target) // reqs)
  nc = _VJ__copies(n, 8)
  coop = int(n * reqs <= target)
 tma = (coop << _VJ_COOP_BIT) | (1 << _VJ_PDL_BIT) | (int(trig) << 17) | (Lt << 24) | (nb << 40)
 out = torch.empty((B, Lt, hq * d), dtype=torch.bfloat16, device=device)
 ws_acc, ws_l, ws_cnt = ws
 assert reqs * nc * 8 * _VJ_Q_HEADS_PER_PAIR * _VJ_HEAD_DIM <= ws_acc.numel(), "VJA workspace"
 _VJ__module(2).run(qkv, data["seq_lens"], data["cache_loc"], data["k_cache"], data["v_cache"], pt,
      data["k_scale"], data["v_scale"], _VJ__inv_freq(cfg["rope_theta"], device), out, ws_acc, ws_l, ws_cnt,
      B, 8, hq, hkv, P, window, 1 if cfg["rope_theta"] else 0, n, 0, nc,
      cfg["sm_scale"] * cfg["qk_scale_factor"] * _VJ_LOG2E, 0, 1, tma)
 return out

def _vja_attention(data, cfg, qkv, state):
 d = {"config": cfg, "qkv": qkv, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
   "k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
   "k_scale": data["k_scale"], "v_scale": data["v_scale"]}
 # above DG5_MAX_TOKENS tokens (qkv on sx / rqx / cuBLAS) or on the 264-CTA flat q8 full grid (T >= 96) launch o after
 # the tile loop, else at kernel start
 c8 = dict(cfg, q_len=8, tokens=8 * cfg["batch"]) if 1 < cfg["q_len"] < 8 else cfg
 trig = 0 if (cfg["tokens"] > DG5_MAX_TOKENS or _vja_flat_full(c8, c8["tokens"], data, state["num_sms"])) else 2
 nb = _vja_qbc(cfg, data, state["num_sms"])
 if nb:
  # every new token's K/V cache rows first (the blocks read the earlier blocks' rows after their wait)
  q8s = torch.empty((cfg["tokens"], cfg["num_q_heads"], cfg["head_dim"]), dtype=FP8, device=qkv.device)
  _ext().qkv_post(qkv, data["positions"], state["cos_sin"] if cfg["rope_theta"] else state["no_rope"], data["cache_loc"],
      data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], RMS_EPS, q8s, state["no_rope"], state["no_rope"])
  return _VJ__launch_qbc(d, state["vja_ws"], trig, nb).view(cfg["tokens"], -1)
 return _VJ__launch(d, state["vja_ws"], True, trig).view(cfg["tokens"], -1)
REP = True # replicated ids / local_start for the 2-8-token expert GEMM

def _zbytes(state, name):
 w = state["zdense"].get(name)
 return 0 if w is None else w.numel() * w.element_size()

# QXF: the 1-token qkv issues its x boxes with its paced weight stages (first slabs consumed ~1.3 us earlier). Pays only
# where the attention waits for the qkv's exit: the warp-specialized full-layer plan (whole-RF CTAs land after the qkv).
# Beside swd / swa or a co-landing split-KV plan, or once the attention's FP8 K / V bytes pass ~4x the qkv's weight bytes,
# it competes with their pre-wait K / V ingest (1 token: sliding -0.4%, 5K keys -0.65%, 500K-1M keys -0.4..0; 52K-450K +0..0.6%).
QXF_KV_RATIO = 4
QXF = True

QSK_CTAS = 96 # the 1..8-token qkv on sk2: 2304 rows / 24 rows per CTA
def _vja_q8_ctas(cfg, data):
 """CTAs of the step's VJA launch if it is a per-request q_len-8 plan (q_len 3..7: the padded block), else 1 << 30"""
 L, B, pairs = cfg["q_len"], cfg["batch"], cfg["num_kv_heads"] // 2
 if L < 3 or L > 8:
  return 1 << 30
 pl = _VJ__plan(B, pairs, 8, cfg["window"], data["page_table"].shape[1], cfg["page_size"], data["attn_input"].device,
                L if L < 8 else 0)
 return 1 << 30 if pl.get("flat") else pl["n_splits"] * pairs * B
QSK = True

def kernel_fn(data, state):
 cfg = data["config"]
 batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
 hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
 dense, packed = state["dense"], state["packed"]
 ext = _ext()
 dev = data["attn_input"].device
 small = tokens <= DENSE_MAX_TOKENS
 # H3: as SGLang (ROUTER_FP32_MAX_TOKENS), the router takes the FP32 activation up to 8 tokens: hi + lo BF16 rows
 h3 = tokens <= ROUTER_FP32_MAX_TOKENS
 nobuf = state["no_rope"]
 sliced = tokens <= SLICED_UNPOOL_MAX_TOKENS
 n_qkv, n_pr = (hq + 2 * hkv) * d + hq * d, D_EXPERT + 2 * N_EXPERTS
 n_unp = UNPOOL_SLICE if sliced else HIDDEN
 # few tokens: expert finalize folded into the unpooler and the FFN boundary (needs 2 x 8 x tokens <= SMs)
 fold = not _p8(tokens, state) and small and sliced and MOE_FIN_FOLD and tokens <= MOE_FIN_FOLD_MAX_TOKENS and 16 * tokens <= state["num_sms"]
 if small: # one zeroed FP32 buffer for the stream-K outputs
  # FZ: persistent, zero at entry (restored by the FFN boundary); prepare sizes it for every <= DENSE_MAX_TOKENS step
  nb = n_qkv + n_pr + n_unp + HIDDEN
  nfx = tokens * TOP_K * (n_unp + 1) if fold else 0
  assert tokens * nb + nfx <= state["zbuf"].numel()
  fz = True
  zbuf = state["zbuf"][:tokens * nb + nfx]
  # [qkv | pooler+router | unpooler | o output | fold rows]
  nq = tokens * n_qkv
  qkv = zbuf[:nq].view(tokens, n_qkv)
  _r = [nq]
  def _part(n):
   v = zbuf[_r[0]:_r[0] + tokens * n].view(tokens, n); _r[0] += tokens * n
   return v
  pr_buf, unp_buf, ao_buf = _part(n_pr), _part(n_unp), _part(HIDDEN)
  vja_on = _vja_use(cfg, tokens, data, state["num_sms"])
  swd_pl = _swd_plan(cfg, data["page_table"], state) if not vja_on else None
  swa_pl = _swa_plan(cfg, data["page_table"], state) if swd_pl is None and not vja_on else None
  # FZ: the persistent buffer is already zero
  rq = state["rqx"]["qkv"] if fz and (RLQ_MIN_TOKENS <= tokens <= RLQ_MAX_TOKENS or (
   not sliced and swd_pl is None and swa_pl is None)) else None
  G = _rqx_grid(rq, tokens, state["num_sms"]) if rq is not None else None
  if G is not None: # RLQ (<=32, lean) or >= RQX_SMALL_MIN when swd/swa co-residency is not needed
   _rqx_run(rq, data["attn_input"], qkv, G, zf=True)
  else:
   # LQ8 / LQB: the lean 12-bit instance whenever the counter is empty (verify: one VJA CTA lands beside it; T = 1:
   # the pooler + router below runs the same function, its code already warm)
   # QSK: the qkv on sk2 (one CTA on each of 96 SMs) under a q_len-8 VJA plan of <= one CTA per SM sk2 leaves free: its
   # 92-KB CTAs land there at once (beside the lean qkv only once three of its five CTAs per SM exit) and keep room for
   # o's early CTAs (8-token sliding +0.7..0.8%; 66-68-CTA plans -0.2..-0.3%); and under a swd plan of <= that many CTAs
   # (1-2 sliding sequences): their pre-wait traffic is small, so sk2 runs near its stand-alone rate (1 sequence +0.6..1.7%,
   # 2 sequences -0.1..+0.4%)
   if not (QSK and fz and ((vja_on and _vja_q8_ctas(cfg, data) <= state["num_sms"] - QSK_CTAS)
                           or (swd_pl is not None and cfg["batch"] * swd_pl[0] <= state["num_sms"] - QSK_CTAS))
           and _dk(state, "qkv", data["attn_input"], qkv, 1)): _dense(state, "qkv", data["attn_input"], n_qkv, qkv, zbuf[:nq], state["no_rope_i"],
          lean=True, qxf=QXF and tokens == 1 and vja_on and not cfg["window"] and _VJ__plan(
           cfg["batch"], cfg["num_kv_heads"] // 2, cfg["q_len"], 0, data["page_table"].shape[1], cfg["page_size"],
           data["attn_input"].device).get("wsr", 0) == 1
          and data["page_table"].shape[1] * cfg["page_size"] * cfg["num_kv_heads"] * cfg["head_dim"] * 2
          <= QXF_KV_RATIO * _zbytes(state, "qkv"))
 else:
  fz = False
  vja_on = _vja_use(cfg, tokens, data, state["num_sms"])
  swd_pl = _swd_plan(cfg, data["page_table"], state) if not vja_on else None
  swa_pl = _swa_plan(cfg, data["page_table"], state) if swd_pl is None and not vja_on else None
  # full-layer verify blocks: BF16 qkv rows (cuBLAS) for VJA's flat grid (see _vja_use)
  qkv = _sxq(state, data["attn_input"], dense["qkv_gate"])
  if qkv is None:
   qkv = _proj(state, data["attn_input"], dense["qkv_gate"], "qkv", bf=vja_on)
 vja_o = _vja_attention(data, cfg, qkv, state) if vja_on else None
 if swa_pl is not None:
  o = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=dev)
  ext.swa_attn(qkv, data["positions"], state["cos_sin"] if cfg["rope_theta"] else state["no_rope"], data["cache_loc"],
      data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"], data["k_scale"],
      data["v_scale"], length, cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS, swa_pl[0],
      swa_pl[1], state["no_rope_i"], nobuf, o)
 if swd_pl is not None:
  o = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=dev)
  ext.swd_attn(qkv, data["positions"], state["cos_sin"] if cfg["rope_theta"] else state["no_rope"], data["cache_loc"],
      data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"], data["k_scale"],
      data["v_scale"], length, cfg["window"], cfg["sm_scale"] * cfg["qk_scale_factor"], RMS_EPS, swd_pl[0],
      swd_pl[1], state["no_rope_i"], nobuf, o)
  swa_pl = swd_pl
 # QK norms, RoPE, FP8 query and cache rows in one kernel.
 q8 = torch.empty((tokens, hq, d), dtype=FP8, device=dev) if swa_pl is None and vja_o is None else None
 if swa_pl is None and vja_o is None:
  ext.qkv_post(qkv, data["positions"], state["cos_sin"] if cfg["rope_theta"] else state["no_rope"],
     data["cache_loc"], data["k_cache"], data["v_cache"], data["k_scale"], data["v_scale"], RMS_EPS, q8,
     nobuf, nobuf)
 gate = qkv[:, hq * d + 2 * hkv * d:]
 if swa_pl is not None:
  pass
 elif vja_o is not None:
  o = vja_o
 elif _use_split_kv(cfg, data["page_table"]) and d == 64 and hq == 16 and hkv == 2:
  o = _attention(q8, gate, data, cfg, state)
 elif _use_vfy(cfg, data["page_table"], hq, hkv, d):
  o = _attention_vfy(q8, gate, data, cfg, state)
 else:
  window = cfg["window"]
  descale = {}
  if cfg["kv_scale"] != 1.0:
   descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
  out = flash_attn_with_kvcache(
    q=q8, k_cache=data["k_cache"], v_cache=data["v_cache"], page_table=data["page_table"],
    cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
    softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
    window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"],
    **descale)
  if isinstance(out, tuple):
   out = out[0]
  o = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=dev)
  ext.norm_gate(out.to(torch.bfloat16), gate, RMS_EPS, o) # RMSNorm * sigmoid(gate)
 if small:
  attn_output = ao_buf
  # o at 9..16 tokens beside swd: the register file decides where o's PDL-early CTAs land. Two swd CTAs (2 x 128 x 104
  # registers) plus one rqx_kl CTA (384 x 104) exceed an SM's 65,536, one sk2 CTA (256 x <= 64) fits. So sk2 once swd's
  # grid exceeds 1.5 CTAs per SM (most SMs then hold two: 13+ sequences of 16-CTA clusters; rqx measured -0.1..-0.2% at
  # 13-15 sequences, -0.9% at 16), else rqx (the two within +-0.5% at 1.1-1.45 CTAs per SM, 9-12 sequences, sign not
  # systematic); swa's one-wave grids (<= 0.5 CTA per SM) keep rqx
  dk_o_min = 9 if (swa_pl is not None and batch * swa_pl[0] > (3 * state["num_sms"]) // 2) else DK_MIN_TOKENS
  ro = state["rqx"]["o"] if not sliced and (tokens < dk_o_min or tokens >= RQX_SMALL_MIN) else None
  Go = _rqx_grid(ro, tokens, state["num_sms"]) if ro is not None else None
  if Go is not None:
   _rqx_run(ro, o, attn_output, Go, zf=fz)
  elif not _dk(state, "o", o, attn_output, dk_o_min): # DK: sk2
   _dense(state, "o", o, HIDDEN, attn_output)
 else:
  attn_output = _proj(state, o, dense["o"], "o")
 # Post-attention boundary: stream1 = a1 * stream + b1 * rmsnorm(a); ffn input = rmsnorm(stream1) * (1 + w).
 ffn_input = torch.empty((2 * tokens if h3 else tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
 rc = RC and tokens >= RC_MIN_TOKENS
 assert small or not h3
 if rc: # stream1 kept implicit (r1 per token)
  stream1 = None
  r1 = torch.empty(tokens, dtype=torch.float32, device=dev)
  ext.residual_boundary_rc(attn_output, state["no_rope"], data["stream"], *state["res_attn"], POST_NORM_EPS,
         state["pre_ffn_w1p"], RMS_EPS, state["no_rope"], ffn_input, r1, state["no_rope"],
         state["no_rope"], state["no_rope"], 1, state["num_sms"])
 else:
  stream1 = torch.empty_like(data["stream"])
  ext.residual_boundary(attn_output, HIDDEN, state["no_rope"], data["stream"], *state["res_attn"], POST_NORM_EPS,
        state["pre_ffn_w1p"], RMS_EPS, stream1, ffn_input, state["num_sms"])
 # pooler + router (BF16 hi + lo rows), one GEMM, FP32 output
 pr_r, pr_c0 = None, D_EXPERT
 if small:
  pr = pr_buf
  # pool_re (router-early rqx: one warp-specialized CTA per SM, 3 of its 5 stages before the wait) from 1 token: since
  # bnd1 triggers the pooler at its entry the pooler lands during bnd1, and pool_re's per-SM ring then outruns the lean
  # stream-K launch (5 CTAs / SM, 2 stages) also at 1 token (measured +0.3% sliding / +1.1% full 1-token steps)
  pre = state["rqx"].get("pool_re") if ffn_input.shape[0] >= 2 and tokens <= P8_MAX and fz and ONLY_POOL else None
  rq = state["rqx"]["pool"] if pre is None and tokens >= RQX_SMALL_MIN and ONLY_POOL else None
  G = _rqx_grid(rq, tokens, state["num_sms"]) if rq is not None else None
  if pre is not None:
   _rqx_run_pool_re(pre, ffn_input, pr, state["router_cnt"], not h3)
   router_early = True
  elif G is not None and tokens >= 65:
   pf = pr_buf.view(-1)
   pr = pf[:tokens * (D_EXPERT // 2)].view(torch.bfloat16).view(tokens, D_EXPERT)
   pr_r, pr_c0 = pf[tokens * (D_EXPERT // 2):tokens * (D_EXPERT // 2 + 2 * N_EXPERTS)].view(tokens, 2 * N_EXPERTS), 0
   _rqx_run_hyb(rq, ffn_input, pr, pr_r, G, zf=fz)
   router_early = False
  elif G is not None: # rqx (12-bit RS wgmma, FP32 K-split sums) beats the stream-K GEMM from RQX_SMALL_MIN tokens
   _rqx_run(rq, ffn_input, pr, G, zf=fz)
   router_early = False
  else:
   # router-early: router rows first, so route_align overlaps the pooler's tail
   router_early = _dense(state, "pooler_router", ffn_input, n_pr, pr, rrows=2 * N_EXPERTS, rcnt=state["router_cnt"],
                         lean=True)  # LQB: shares the qkv's lean function
 else:
  rq_p = state["rqx"].get("pool") if ONLY_POOL and tokens <= 256 else None
  Gp = _rqx_grid(rq_p, tokens, state["num_sms"]) if rq_p is not None else None
  if Gp is not None:
   pr = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev)
   pr_r, pr_c0 = torch.empty((tokens, 2 * N_EXPERTS), dtype=torch.float32, device=dev), 0
   _rqx_run_hyb(rq_p, ffn_input, pr, pr_r, Gp)
  else:
   pr = _proj(state, ffn_input, state["pooler_router"], "pool", torch.float32)
 # routing and the local experts' work list in one kernel
 topk_ids = torch.empty((tokens, TOP_K), dtype=torch.int32, device=dev)
 topk_w = torch.empty((tokens, TOP_K), dtype=torch.float32, device=dev)
 if _rtn_use(tokens, state):
  expert_output = _experts_rtn(pr, topk_w, topk_ids, data["local_start"], state, pr_r, pr_c0)
 else:
  p8_gt8 = small and router_early and not _pren_free(tokens) and tokens > 8 and _p8(tokens, state)
  ni = state["no_rope_i"]
  pos = ni if p8_gt8 else torch.empty(tokens * TOP_K, dtype=torch.int32, device=dev)
  pairs = ni if p8_gt8 else torch.empty((tokens * TOP_K + LOCAL_EXPERTS, 4), dtype=torch.int32, device=dev)
  npairs = ni if p8_gt8 else torch.empty(1, dtype=torch.int32, device=dev)
  eoff = ni if p8_gt8 else torch.empty(LOCAL_EXPERTS, dtype=torch.int32, device=dev)
  done = ni if p8_gt8 else torch.empty(tokens * TOP_K + LOCAL_EXPERTS if _needs_done(tokens) else 0, dtype=torch.int32, device=dev)
  if _p1l(tokens, state):
   done = state["p1l_done"] # (zeroed by route_align: P1L's per-item w13 counters)
  # PRA (3..8 tokens, router-early): the pre-expert norm rows written by route_align's extra CTAs
  xpra = torch.empty((tokens, D_EXPERT), dtype=torch.bfloat16, device=dev) if (
   PRA and small and router_early and pr_r is None and ((P8_MIN <= tokens <= 8 and _p8(tokens, state)) or (tokens == 2 and _p1l(tokens, state))
   or (PRA9 and 8 < tokens <= P8_MAX and _p8(tokens, state)))) else None
  ext.route_align(pr if pr_r is None else pr_r, pr_c0, state["router_bias"], ROUTER_MULTIPLIER, ROUTE_EPS, data["local_start"],
       _route_chunk(tokens), topk_ids, topk_w, state["route_counter"], done, pos, pairs, npairs,
       state["expert_count"], eoff,
       state["router_cnt"] if small and router_early else state["no_rope_i"],
       (2 * N_EXPERTS // 32) * (HIDDEN // 256), int(_pren_free(tokens) or (tokens == 2 and _p1l(tokens, state) and xpra is not None)) | (4 if small and router_early and not _pren_free(tokens) and not (tokens == 2 and _p1l(tokens, state) and xpra is not None) else 0)
       | (8 if small and router_early and not _pren_free(tokens) and tokens > 8 and _p8(tokens, state) else 0),
       state["ids_rep"] if REP and tokens <= 8 and _p8(tokens, state) else state["no_rope_i"],
       state["pre_expert_w1p"], RMS_EPS, xpra if xpra is not None else state["no_rope"])
  expert_output = _experts(pr, topk_w, pos, pairs, npairs, done, eoff, state, fold,
         int(bool(small and router_early and not _pren_free(tokens))), topk_ids, data["local_start"], xpra)
 # unpooler: this GPU's 1024 columns only (all-gather's others are zero)
 if fold:
  u = zbuf[tokens * nb:tokens * nb + tokens * TOP_K * n_unp].view(tokens * TOP_K, n_unp)
  fss = zbuf[tokens * nb + tokens * TOP_K * n_unp:]
  ext.dense_gemm_fx(packed["unpooler_slice"], expert_output, pos, state["post_expert_w"], n_unp, state["num_sms"], u, fss)
 elif small:
  ffn_output = unp_buf
  rq = state["rqx"]["unpool"] if (tokens < DK_MIN_TOKENS or tokens >= RQX_SMALL_MIN) and not sliced and ONLY_UNP else None
  G = _rqx_grid(rq, tokens, state["num_sms"]) if rq is not None else None
  if G is not None:
   _rqx_run(rq, expert_output, ffn_output, G, zf=fz, dr=True, lt=True) # DRU: 12-stage ring at 9..16 tokens; LTRU
  elif not _dk(state, "unpooler_slice" if sliced else "unpooler", expert_output, ffn_output, lt=1): # DK: sk2; LTRU
   # US: the slice GEMM (n_unp = 1024 columns, T <= 8) leaves up to SLICE_FREE_SMS SMs' worth of CTA slots free for its
   # PDL successor, the FFN boundary (measured: a plateau from 8 to 24 free SMs, 8-token verify +0.4..0.5%), but never
   # so many that a CTA gets a second 16-KB slab (SLF: that slab is paced before the wait; 4 free SMs on 132, 8-token
   # verify +0.5%)
   _dense(state, "unpooler_slice" if sliced else "unpooler", expert_output, n_unp, ffn_output,
     sms=state["num_sms"] - _slice_free(state, n_unp) if sliced else 0)
 else:
  ffn_output = _proj(state, expert_output, dense["unpooler"], "unpool", bf=True)
 # Post-FFN boundary, with the next layer's pre-attention norm.
 stream2 = torch.empty_like(data["stream"])
 next_attn_input = torch.empty((tokens, HIDDEN), dtype=torch.bfloat16, device=dev)
 if fold: # also restores the persistent buffer
  ext.residual_boundary_fxz(u, n_unp, fss, topk_w, pos, POST_NORM_EPS, state["post_ffn_w1p"], stream1, *state["res_ffn"],
         POST_NORM_EPS, state["next_attn_w1p"], RMS_EPS, stream2, next_attn_input, state["num_sms"],
         zbuf[:tokens * (n_qkv + n_pr)], ao_buf.view(-1))
 elif fz:
  ext.residual_boundary_z(ffn_output, n_unp, state["post_ffn_w1p"], stream1, *state["res_ffn"], POST_NORM_EPS,
         state["next_attn_w1p"], RMS_EPS, stream2, next_attn_input, state["num_sms"],
         zbuf[:tokens * (n_qkv + n_pr)], ao_buf.view(-1))
 else: # tokens >= RC_MIN_TOKENS
  assert rc and n_unp == HIDDEN
  ext.residual_boundary_rc(ffn_output, state["post_ffn_w1p"], data["stream"], *state["res_ffn"], POST_NORM_EPS,
         state["next_attn_w1p"], RMS_EPS, stream2, next_attn_input, r1, attn_output,
         *state["res_attn"], 2, state["num_sms"])
 return next_attn_input, stream2, topk_ids
