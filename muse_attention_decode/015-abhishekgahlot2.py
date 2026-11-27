# claude-f16qk-h F16QK (claude_f16qk/mk_f16qk.py) = row 6b1832ea + attn_vq FP16 Q.K^T, merge form (F16QK 1 at v16 f + v32 f)
# claude-attnb1-h SWDF-R6 FROZEN (SWLOT2 #11674) = attention_vqowner_7e2b8cec.py + swdf (d16 s / d32 s) compiled at ptxas --register-usage-level=6 (SWOPT 4 default; swv unchanged)
# claude-fullbal2-h PAGEPIPE (fullbal/pagepipe/mk_pagepipe.py) = attention_bundle_pdiet_9abbfdd7.py + PAGEPIPE / VQPIPE twin arms (0 = the base's kernels)
# claude-attn4 PDIET merge form = attention_bundle_a2shfl3_8cc9c124.py + v1 f verq_ws_p producer address diet (mk_pdiet.py, #11194 KEEP pd2) ON by default (FB_OFS 25)
# team-lead BUNDLE A2+SHFL3 = attention_6rg_a2_8908fa2c.py + claude-attn SHFL3 (#10853 KEEP): v1 f verq_ws_p quad max edit, same occurrence as attention_6rg_shfl3_f8e6c3a7.py
# claude-attn3 LEVER3 A2 merge form = attention_6rg_l3_25b64c13.py with VQ_L3 = 1 (attn_vq consumer ring slot a compile-time constant at the scored v16 f / v32 f instances)
# claude-attn3 LEVER3 (mk_l3.py, 11-02) = attention_6rg_c93082b1.py + attn_vq template L3 / host VQ_L3 (0 = the parent's attn_vq text and instance names): bit 0 A2 consumer ring slot constant, bit 1 A1 transposer ring base in a register, bit 2 A1m one proxy fence per tile
# ft-attn-tab BUNDLE6R (11-02) = BUNDLE6P 8d3145f1 + SWD-F16N (s-attn-hsplit, attention_swdf_e171355a, #9521 / #9579) + V1S-CRUMB-STACK
# (ft-attn-b1prep, attention_v1stack_c342dc5a, #9652): both pieces' in-place row edits replayed on the row text inside BUNDLE6P (no overlap).
# s-attn-hsplit SWD-F16N = attention LOT16 cda96496 + swa::swdf (sliding decode with decf's explicit FP16 Q.K^T chains) behind SW_F16 (0 = the row, byte-identical images; mk_swdf.py) [frozen ON build: SW_F16 default 1, otherwise attn_swdf_bba165a0.py]
# ft-attn-b1prep V1S-CRUMB-STACK (mk_v1stack.py) = attn_v1c171on_b3a38ad4 (row cda96496 + c171) + V1S-COPY-FIRST callC (mk_v1cf.py's edits) with FB_RR = 2 baked: fb::dechs2_c<..., 0, 0, 0, 2, 171> at v1 s
# ft-attn-b1prep V1S-FRSUM-B c171 ON: attn_v1frs_7b2ddbe2.py with FB_TAIL = 171 by default and the plain merges guarded by SV (judge-protocol candidate)
# ft-attn-b1prep V1S-FRSUM-B (mk_v1frs.py) = row LOT16 cda96496 + dechs2_c FRSUM spellings behind FB_TAIL (v1 s merges as branch-free plain sums); default = the row
# ft-attn-tab BUNDLE6P (11-02) = attention_bundle5_f6efb45c (LOT16 + COMB2R comb_p2 at v16 f, #8455) + PADSKIP's mk_f16n v6 block verbatim
# (attn_f16npadskip_265bd93a, L_F16N 8: attn_d d32 f as F16 HMMA chains + F16 P, and the decode tile's padding rows skipped, #8993 / #9347).
# = BUNDLE8 6c2387e9 without keell's path (no load_inline): the clean draw while keell's barrier fix is re-gated.
# ft-attn-d1s COMB2R (comb2/mk_comb2.py --v16 --on) on attention_lot16_cda96496 (bundle3 + LOT16)
# ft-attn-b1prep LOT16 (mk_lot16.py) = bundle3 bb515c4b with VKO's twin text in attn_vq's S == 4 (v16 f) instance only (schedule lottery: spill-free v16 f loop; bitwise)
# ft-attn-tab bundle (mk_bundle.py): attention_tail3022_591a26bb (row 596ef5f9 + ft-attn-d1s D1S-TAIL t3022) + VQ-SKEW at v16 f + v32 f (#8184 / #8289; attn_vq FL 1 for B >= 16; team-lead bundle3)
# ft-attn-d1s D1S-TAIL bake (dlot/mk_dlot.py --bake 3022): row attention_cf6_596ef5f9 + ticket 3022's d1 s dechs_rowlist_co edits (t3 + RMS-SMEM + OWN-WAIT) in _FB_SRC; outputs bitwise the row's (exp #8204)
# ft-attn-d1s COPY-FIRST (mk_cf.py) = head attention_v1rr_a2769801 + dechs_rowlist_co COV 6 / 7 (FB_COLD 6: d1 s first copies on the guessed span, verify before the loop, cold reissue out of line; 7: + the q / new-K/V loads as one predicated load); default FB_COLD 2 = the head
# ft-attn-b1prep V1S-ROWREG candidate: attn_rr_3770cc8a (head a528dbbb + V1S-ROWREG) with FB_RR = 1 and FB_LOT2 = 5 by default (v1 s no row list + rul3; d1 s mrr128 kept)
# ft-attn-b1prep V1S-ROWREG (mk_rowreg.py) = frozen attention_co2m128_a528dbbb + FB_RR: v1 s tiles 0-1 from page-table registers (no row list / barrier)
# ft-attn-b1prep CO-MRR128 candidate: attn_lot2co_928c51fc (COLD-OUT 595b1173 + the FB_LOT2 options-keyed cache) with FB_LOT2 = 2 by default (d1 s --maxrregcount=128); kernel source = 595b1173's
# ft-attn-b1prep B1-LOT2co (mk_lot2co.py) = COLD-OUT candidate attn_co2_595b1173 + FB_LOT2 ptxas option arms for d1 s dechs_rowlist_co
# ft-attn-hsplit co2 = attention pofs2 6881307a + COLD-OUT (mk_cold.py: fb::dechs_rowlist_co, dechs_tile_sv, __noinline__ dechs_cold_rerun / dechs_cold_rows; host switch FB_COLD = 2)
# ft-attn-b1n FD3TC1 = attention bank sv1 6f275aa2 + ATTN_VQ_FD_B16 3 + TAPER_C 1 with RL16 on its TQ 2 instance (mk_fd3tc1.py)
# ft-attn-tile sv1 = attention bank 4ead583a + SPEC-VOTE at v1 s only (dechs2_c; d1 s is the bank's) (mk_specvote.py)
# ft-attn-fence RL16C3 = attention bank 2a2676ef + _SCF_NAME16 on the TQ 4 instance (arch2's RL16 rowlate edit restored at d16 f after TAPER_C 3; mk_rl16c3.py)
# ft-attn-fence TAPERC3 = attention accum 559a6ca5 + TAPER_C 3 (d16 f: attn_d<64, 3, 4, 3, 2, 4, 4, 1>; d32 f keeps TAPER_C_DSK 16)
# hd-attn FRESHDISC = attention accum 862e6971 + attn_vq's one-wave schedule charging the fresh split ATTN_VQ_FD tiles (mk_freshdisc.py)
# web-attn mk_mstate: MSTATE arm msr = arm ms + dechs2_c's impossible refill compiled out; arm ms = attention accum 91aa1cef + dechs_tile2's -INF selects / first-tile test removed
# arch2 fastpack = 69ca0473 + B1-FAST-PACK in _FB_SRC (Attention #4618, mk_fpack.py)
# hd-attn SMFB = attn_xsc_b3e2fe88.py + _fb_launch raises _Refused on a refused smem opt-in (mk_smfb.py, host only)
# arch2 XS-C-RT = 37f0b96b + fresh-attn's verq_ws_p X-split + XC (FB_XS 6) on top of preg48 (mk_xsc.py)
# arch2 RL16 = 758e5a6d + box4's rowlate at d16 f too (fa::attn_d<64, 3, 4, 3, 2, 5, 4, 1>; mk_rl16.py, host routing only)
# arch2 B1S1 b1d1 = bfa7353f + B1D1 in _FB_SRC (Attention #4490, mk_b1s1.py)
# arch2 LOCK = 1b9c7e80 + host fallbacks for a rerun host's refused query / launch / attribute (_sw_clusters, _swdn, _fb_launch) (mk_lock.py; host only)
# arch2 V1F-REG preg48 = attention accum 413a28d6 + verq_ws_p setmaxnreg 48 / 104 (mk_v1freg.py)
# box4 SCHED-SW d32f rowlate = accum b4925f42 + attn_d refill's next page-table read after its issue (statement order) at fa::attn_d<64, 3, 4, 3, 2, 17, 3, 1> (mk_msched.py)
# fresh-attn LFB = attention accum d693ea2d + the fb cluster-launch fallback and a PDL retry (mk_lfb_attn.py)
# box4 SCHED-SW v32s red = attention accum 2cc67fef + SWV-RED's RED: the early read + a non-returning release tail at swa::swv<4, 8, 1, 1> (mk_sched.py)
# arch2 swfb = attention accum f8fd88e6 + a fallback when the sliding batch launch is refused (mk_swfb.py)
# web-attn mk_ewrf: EW-RF (ATT-T116) = attention accum db00fd10 + swd's early write, compile-time (each warp's partial in its own K/V area)
# arch2 combw8 = attention accum e9dc330e + web-attn COMBW (fa::comb_p<NS, W>) with W 8 at v32 f only (mk_combw8.py)
# fresh-attn V1B2 merge form = attention accum + dechs2_c MB2 (launch-bounds instance) and FB_V1B2 batch-2 routing (mk_v1b2.py)
# arch2 pg1b16 = the accum with ATTN_PG1 back at batch >= 16 (d16 f on PG 1 again, #3183; mk_pg1b16.py)
# arch2 pg1b32 = the accum with ATTN_PG1 at batch >= 32 only (d16 f back on PG 0; mk_pg1b32.py)
# arch2 pgvp = accum 5c01821a + fresh-attn's PGV (via pgvs 6f400411's diff vs ac1ff085) (attn_pgv_ad537e11.py's diff vs 5ed0dd37, patch -F0, asserted equal) with FB_PG64V 1
# fresh-attn PGV = attention accum + dechs2_c's page > 1 instance without the post-seq reload behind FB_PG64V (mk_pgv.py)
# arch2 pgfull = c8 + web-attn ATT-T84 PG64-FULL (attn_pg64_2673cda4.py's diff vs 9d6caaee; mk_chain.py D)
# arch2 c8 = swvn + prefill-attn DPSW_C8 (mk_chain.py C)
# arch2 swvn = revert + SWVDP as swa::swvn (heads dp sliding verify, SW_DP 1; mk_chain.py B)
# arch2 revert = accum dd6210be minus ROPE-SHFL arm B at d1 s (ROPE3R #2971 PARK; mk_chain.py A)
# arch2 pg64d = attention accum bee5fb9f + batch-1 page-64 rows by shift / mask and the one-page-wider guess in dechs_rowlist, decf rows by shift / mask (mk_pg64d.py; P1 = false code only; dechs2_c untouched)
# arch2 ropekv2m = attention accum 873e2fbc + fresh-attn ROPE-SHFL-KV v2 at v1 s (rope8_shfl2 in dechs2_c's prep; attn_ropekv2_88546a47.py's dechs2_c and helper, mk_ropekv2m.py)
# arch2 fbb2g = attention accum 5a7df64f + sliding decode at batch <= 2 through fb.cu (mk_fbb2g.py, host only)
# arch2 ropeb1m = attention accum 9d6caaee + fresh-attn ATT-T78 arm B at d1 s (rope8_shfl in dechs_rowlist; attn_ropeb1_3b744fb7.py's kernel edits, mk_ropeb1m.py)
# arch2 fbb2f = attention accum 2698b465 + full-layer decode / verify at batch <= 2 through fb.cu, decf's split count / batch (mk_fbb2bc.py + mk_fbb2f.py, host only)
# arch r2a = attention accum cef758b0 + SW_R2A_CM 6 (mk_r2a.py: R2a, swd's splits merged in a cluster, box 2's SW_CM)
# arch scm = attention accum 4c7203ca + web-latency SW_CHUNK 1 (ATT-T32, routing exception; mk_scm.py)
# web-latency swchunk = attention accum 9371f3ef + SW_CHUNK (mk_swchunk.py, ATT-T32: planless sliding batches as chunked cooperative launches)
# arch c0b1vqp = attention c0b1 9371f3ef + web-attn VQP (FB_VQP 1; attn_vqp.py 5203fdd3 via mk_vqpm.py)
# fresh-attn QLEN8 (arch2 mk_qlen8m.py) = 63e49025 + q_len 2..7 verify through the q_len-8 kernels with masked rows (mk_qlen8.py, phases 1,3a: 1 v1 s dechs2_c, 2 v16 s / v32 s swv, 3a v1 f verq_ws_p)
# arch c0b1 = attention accum fbad0f02 - C1 v3 (FB_C1 0) + web-attn B1C v1 s (FB_B1C_V 1; mk_c0b1.py)
# fresh-attn SWV-PEEL merge form (#1537): attention accum 54a44357 + the 3 measured edits in _SW_SRC in place (no switch; = attn_swvpeel_f09da9b4.py at SWV_PEEL 1)
# arch: attention accum 01337081 + LV in place, families 1 (mk_lv.py, ATT-T21: lane-local lazy-max votes, exact)
# attention accum candidate = 6f01daa7 + arch ATT-T14 C1 v3 (FB_C1 = 1, FB_C1_LAG 320; mk_c1v2.py + the explicit-cluster side launch):
#   at v1 f a 12-CTA PDL side grid on the SMs verq_ws leaves idle takes the span's tail into verq_ws's FP32 accumulator + tickets
# arch c1v2 = attention accum 6f01daa7 + FB_C1 (mk_c1v2.py: fresh-attn C1 v2, the v1 f side grid on verq_ws's idle SMs)
# attention accum = 269622ea + arch ATT-T12 race fix FB_WML_SYNC = 3 (mk_wml3.py: dechs / dechs_rowlist write (m, l) into each warp's
#   own ring slot, not the query area; landed on correctness, team-lead 10-27 04:0x)
# arch onewave2 = attention accum 7367c3ae + ATTN_VQ_ONEWAVE (mk_onewave2.py: 2 = a verify-full split count one over a
#   whole wave drops one split, B14 / B15; scored B16 / B32 dispatch unchanged)
# arch kvbsel = accum_kvb4_f9cd0bbb + ATTN_D_KVB_SMALL_B (mk_kvbsel.py: KVB 4 at decode B <= 16, KVB 3 above)
# arch kvb4 = attention accum c26309c4 + ATTN_D_KVB 4 (mk_kvb4.py: attn_d rows staged in smem, no sort; timing arm)
# arch kvb = attention accum a1 26e57958 + ATTN_D_KVB (mk_kvb.py: attn_d page-1 rows in address-bucket order)
# team-lead a1: attention_accum ddbb4e11 + FB_DEC_HS=(8, 2), FB_DECF=(8, 4, 128) (arch perm checks 14:04, d1 wins)
# box 5 mk_swws: swv<S, NT, 1> producer warpgroup for >= 6 tiles LATE=0 EARLY=2
# box 5 mk_vq5r: attn_vq full ring + row chunks
# box 5 mk_vqsp: attn_vq split producer (2 gather warps + 2 transpose warps)
# okc: problem=muse_attention_decode
# box 1: accumulators zeroed after the output store (verq_ws,swd,red_rows; mk_zl.py)
# box 1: attn_vq schedule weight 130:100 on grids with < 16 splits (mk_vqrw8.py)
# box 1: attn_vq one wave at two-wave grids + row chunks (mk_vqrc.py)
# box 1: attn_vq one-wave static schedule, rank weights 140:100 (mk_vqsch.py)
"""fb::decf 3 accumulator copies (box 8, mk_decf_cp.py).
fb::decf bit-identical tail trims 123 (box 8, mk_decf_cmb.py).
fb::dechs epilogue sum of squares before the scale (box 8, mk_dechs_pss.py).
fb::dechs receive variant nofin (box 8, mk_dechs_acq.py).
fb::dechs row sums from the P.V MMA (box 8, mk_dechs_lmma.py).
fb::dechs fixed softmax reference DH_M0 = 60, tile vote only (box 8, mk_dechs_m0.py tile).
fb::dechs bit-identical tail trims 123 (box 8, mk_dechs_cmb.py).
Gated attention decode, picked per shape (branching on config/shapes only):
fb::verh (B=1 sliding verify) runs per 4-token half: 4 clusters of 16 CTAs, 32 rows each (Claude box 5, mk_vth.py).
attn_vq's scheduled (one-wave) path writes FP32 split partials (Claude box 5, mk_vqbf_sched.py).
attn_vq's split partials carry O in BF16 (Claude box 5, mk_vqbf.py).
attn_d triggers the combine's PDL launch after its in-CTA merge (Claude box 5).
FAST-o6 (Claude box 5): E4M3 P at offset 6 / lazy 2.75 in fa:: and swa:: (v7m2's floor).
v7v (Claude box 5): the consumers' post-wait proxy fence on cp.async-landed K is gone in attn_vq, swv, verh and verq (as SGLang's own FA3 PagedKVNonTMA path); fences after generic st.shared stay.
PDL (Claude box 5): attn_vq -> its Triton combine as a programmatic dependent launch.

- full-attention layers (decode and 8-token verify): native CUDA compiled in-process by NVRTC. One CTA per
  (context split, request, KV-head pair) reads each token's 128-byte K/V rows once for both KV heads; decode on
  mma.sync, verify on wgmma (one warpgroup per KV head, the 8 tokens x 8 query heads as M = 64); FP8 E4M3 queries,
  FP16 P, FP32 accumulation; partials merged by the Triton combine below. Source: cuda/attn_full.cu.
  Verify at B >= 2 (attn_vq) and decode at B >= 2 (attn_d, attn_dsk) run P.V in FP8: E4M3 P under the running max,
  the cache's E4M3 V transposed in shared memory (FA3's FP8 recipe), row sums from the same E4M3 P. Every E4M3 P sits
  at FA3's floor (offset 8). Sliding-window layers: box 2's swa:: (FP8 P.V in swv, late K/V issue, swd chunk 0 first,
  one reciprocal per new cache row chunk).

- decode steps on full-attention layers: one program per request, both KV heads and a split of
  the context. Each cached token's two heads are one 128-byte FP8 row, read once (random 128-B
  rows read ~1.5x faster than 64-B on the H200, measured), Q.K^T on FP8 tensor cores straight
  from the cache (queries rounded to FP8 E4M3, as the rules allow), P.V in fp16.
- sliding-window layers at batch >= 2: one cooperative CUDA launch per call (split CTAs read each 128-byte
  K/V row once for both KV heads; FP8 tensor-core Q.K^T; splits merged through global memory in-kernel).
- sliding-window layers at batch 1 and short blocks: one program per KV head and split, bf16 queries.
- verify blocks on full-attention layers, and sliding verify at batch >= 32: SGLang's own path
  (FA3), which is still faster there.

Both Triton paths fuse QK-norm, RoPE, the FP8 cache write and attention into one kernel, and
the split merge with rmsnorm(attention) * sigmoid(gate) into a second."""

import ctypes
import math
from typing import TypedDict

import torch
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.kvcache.kvcache import store_cache
from sglang.kernels.ops.muse_spark_v12.fused_qk_norm import FusedQKNorm
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate


class Config(TypedDict):
    batch: int
    q_len: int
    num_q_heads: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    window: int
    rope_theta: float
    qk_scale_factor: float
    sm_scale: float
    kv_scale: float


class Inputs(TypedDict):
    qkv: torch.Tensor
    positions: torch.Tensor
    cache_loc: torch.Tensor
    cache_seqlens: torch.Tensor
    cu_seqlens_q: torch.Tensor
    scheduler_metadata: torch.Tensor | None
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    k_scale: torch.Tensor
    v_scale: torch.Tensor
    page_table: torch.Tensor
    seq_lens: torch.Tensor
    config: Config


RMS_EPS = 1e-5
LOG2E = 1.4426950408889634
NUM_STAGES = 3
# per-head path (sliding layers, short blocks)
H_BLOCK_N = 64
H_TARGET_PROGRAMS = 528
# per-head path, 8-token blocks: (programs, key tile, warps) by batch (sweep, box 1: v1 sliding 15.5 -> 11.7 us,
# v16 27.1 -> 20.6, v32 36.1 -> 28.2)
H_VERIFY_SMALL_B = (528, 32, 8)   # batch < 8
H_DECODE_SMALL_B = (264, 32, 4)   # decode (q_len 1), batch < 8
H_DECODE_LARGE_B = (528, 64, 4)   # decode, batch >= 8
H_VERIFY_LARGE_B = (264, 128, 4)  # batch >= 8
H_NUM_WARPS = 4
H_FP8 = True    # per-head path: FP8 E4M3 queries, keys straight from the FP8 cache, fp16 P.V (verify sliding -5..-6%, measured)
# KV-pair FP8 path (full-attention decode)
P_BLOCK_N = 128
P_SPLITS_PER_REQUEST = 33  # KV-pair path; measured d16 best at 528 programs and d32 at 1056 (243 vs 286 us)
P_NUM_WARPS = 4
COMBINE_SB = 128      # splits merged per step in the combine (swept: 32 -> 128 cut B=1 full decode 28.9 -> 23.6 us)
COMBINE_WARPS = 4
CUDA_COMBINE_WARPS = 1  # the CUDA paths' combine (one program per token x head: 1 warp 3.7 vs 4 warps 5.2 us at v16)
KV_PAIR_MIN_BATCH = 1      # full-attention decode: KV-pair path from this batch up
P_MIN_SPLITS = 264         # ...but at least this many splits per request (B=1 measured best at 264: 22.4 vs 23.8 us per-head)
FA3_MERGED = True   # full-attention verify: FA3 over one 128-wide merged KV head (B16 204.7->178.8, B32 392->318 us)
FA3_MERGED_MIN_BATCH = 16  # B=1 measured slower (38-41 -> 55 us)
VERIFY_KV_PAIR_MAX_BATCH = 8  # full-attention verify below the merged-FA3 batch: our KV-pair kernel up to this batch
P_BLOCK_N_VERIFY = 64  # KV-pair tiles for 8-token blocks (B=1 full verify: 34.5 us vs FA3 38.3-40.9, measured)
SLIDING_VERIFY_KV_PAIR = False  # measured 4-7x slower than per-head on sliding verify (block-diagonal rows); keep off
DECODE_FA3_MERGED = False  # measured slower than our KV-pair kernel: d16 175 vs 127, d32 316 vs 239 us
SLIDING_VERIFY_FA3_MIN_BATCH = 64  # sliding verify: ours (FP8) up to 32 now; measured 35.6-35.9 vs FA3 36.4-39.3 us at 32


@triton.jit
def _rope_h(x, pos, log2_theta, D: tl.constexpr):
    """Interleaved (GPT-J) RoPE on x [R, D] with positions pos [R]."""
    i = tl.arange(0, D // 2).to(tl.float32)
    inv_freq = tl.exp2(-(2.0 * i / D) * log2_theta)
    ang = pos.to(tl.float32)[:, None] * inv_freq[None, :]
    c, s = tl.cos(ang), tl.sin(ang)
    e, o = tl.split(tl.reshape(x, (x.shape[0], D // 2, 2)))
    return tl.reshape(tl.join(e * c - o * s, e * s + o * c), (x.shape[0], D))


@triton.jit
def _attn_split_h(qkv, seq_lens, cache_loc, page_table, pt_stride, k_cache, v_cache, k_scale_p, v_scale_p,
                ws_acc, ws_m, ws_l, qk_factor, sm_scale_log2, log2_theta,
                L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
                WINDOW: tl.constexpr, ROPE: tl.constexpr, NSPLIT: tl.constexpr,
                BLOCK_M: tl.constexpr, LP: tl.constexpr, BLOCK_N: tl.constexpr, FP8QK: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    G: tl.constexpr = HQ // HKV
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    d = tl.arange(0, D)

    seq = tl.load(seq_lens + b)
    k_scale = tl.load(k_scale_p)

    # queries of this kv head's group: row r = j * G + g
    r = tl.arange(0, BLOCK_M)
    j = r // G
    rmask = r < L * G
    qp = qkv + (b * L + j)[:, None] * ROW + (h * G + r % G)[:, None] * D + d[None, :]
    q = tl.load(qp, mask=rmask[:, None], other=0.0).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, 1) / D + 1e-5)[:, None]
    if not FP8QK:
        q = q * qk_factor
    pos = seq + j
    if ROPE:
        q = _rope_h(q, pos, log2_theta, D)
    if FP8QK:
        q = q.to(tl.float8e4nv)
    else:
        q = q.to(tl.bfloat16)

    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, D), tl.float32)
    qk_scale = sm_scale_log2 * k_scale
    if FP8QK:
        qk_scale = qk_scale * qk_factor

    # this split's share of the cached context [lo, seq)
    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
        lower = pos - WINDOW + 1  # per row: first visible position
    else:
        lo = seq * 0
        lower = pos * 0
    chunk = tl.cdiv(tl.cdiv(seq - lo, NSPLIT), BLOCK_N) * BLOCK_N
    start = lo + s * chunk
    end = tl.minimum(start + chunk, seq)
    kv_off = h * D + d
    for t0 in range(start, end, BLOCK_N):
        t = t0 + tl.arange(0, BLOCK_N)
        tmask = t < end
        page = tl.load(page_table + b * pt_stride + t // PAGE, mask=tmask, other=0)
        rows = page.to(tl.int64) * PAGE + t % PAGE
        kp = rows[:, None] * (HKV * D) + kv_off[None, :]
        kt = tl.load(k_cache + kp, mask=tmask[:, None], other=0.0)
        vt = tl.load(v_cache + kp, mask=tmask[:, None], other=0.0)
        if FP8QK:
            vt = vt.to(tl.bfloat16)
        else:
            kt = kt.to(tl.bfloat16)
            vt = vt.to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(kt)) * qk_scale
        vis = tmask[None, :] & (t[None, :] >= lower[:, None])
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(sc - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
        m_i = m_new

    if s == NSPLIT - 1:
        # the block's own tokens: normalize, rope, round to FP8, store, and attend them here
        jn = tl.arange(0, LP)
        nmask = jn < L
        base = qkv + (b * L + jn)[:, None] * ROW + d[None, :]
        kn = tl.load(base + (HQ + h) * D, mask=nmask[:, None], other=0.0).to(tl.float32)
        vn = tl.load(base + (HQ + HKV + h) * D, mask=nmask[:, None], other=0.0).to(tl.float32)
        kn = kn * tl.rsqrt(tl.sum(kn * kn, 1) / D + 1e-5)[:, None]
        if ROPE:
            kn = _rope_h(kn, seq + jn, log2_theta, D)
        v_scale = tl.load(v_scale_p)
        k8 = (kn / k_scale).to(tl.float8e4nv)
        v8 = (vn / v_scale).to(tl.float8e4nv)
        loc = tl.load(cache_loc + b * L + jn, mask=nmask, other=0)
        cp = loc[:, None] * (HKV * D) + kv_off[None, :]
        tl.store(k_cache + cp, k8, mask=nmask[:, None])
        tl.store(v_cache + cp, v8, mask=nmask[:, None])
        if FP8QK:
            kt = k8
            vt = v8.to(tl.bfloat16)
        else:
            kt = k8.to(tl.bfloat16)
            vt = v8.to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(kt)) * qk_scale
        vis = (jn[None, :] <= j[:, None]) & nmask[None, :]
        sc = tl.where(vis, sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(sc - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt)
        m_i = m_new

    w = ((b * NSPLIT + s) * HKV + h) * BLOCK_M + r
    tl.store(ws_m + w, m_i)
    tl.store(ws_l + w, l_i)
    tl.store(ws_acc + w[:, None] * D + d[None, :], acc)


@triton.jit
def _combine_h(qkv, ws_acc, ws_m, ws_l, v_scale_p, out,
             L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
             NSPLIT: tl.constexpr, NSP: tl.constexpr, SB: tl.constexpr, BLOCK_M: tl.constexpr):
    t = tl.program_id(0)  # token b * L + j
    hq = tl.program_id(1)
    G: tl.constexpr = HQ // HKV
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    b = t // L
    h = hq // G
    r = (t % L) * G + hq % G
    d = tl.arange(0, D)
    # pass 1: the largest split max; pass 2: rescale and sum, SB splits at a time
    sa = tl.arange(0, NSP)
    wa = ((b * NSPLIT + sa) * HKV + h) * BLOCK_M + r
    mx_all = tl.max(tl.load(ws_m + wa, mask=sa < NSPLIT, other=float("-inf")), 0)
    o = tl.zeros((D,), tl.float32)
    den = tl.zeros((SB,), tl.float32)
    for s0 in range(0, NSPLIT, SB):
        s = s0 + tl.arange(0, SB)
        smask = s < NSPLIT
        w = ((b * NSPLIT + s) * HKV + h) * BLOCK_M + r
        m = tl.load(ws_m + w, mask=smask, other=float("-inf"))
        sc = tl.where(m == float("-inf"), 0.0, tl.exp2(m - mx_all))
        den += tl.load(ws_l + w, mask=smask, other=0.0) * sc
        a = tl.load(ws_acc + w[:, None] * D + d[None, :], mask=smask[:, None], other=0.0)
        o += tl.sum(a * sc[:, None], 0)
    # the attention output rounded to BF16 before the norm, as SGLang's (FA3 writes BF16; rms_norm_gate reads it)
    o = (o / tl.sum(den, 0) * tl.load(v_scale_p)).to(tl.bfloat16).to(tl.float32)
    o = o * tl.rsqrt(tl.sum(o * o, 0) / D + 1e-5)
    g = tl.load(qkv + t * ROW + (HQ + 2 * HKV + hq) * D + d).to(tl.float32)
    o = o * tl.sigmoid(g)
    tl.store(out + t * HQ * D + hq * D + d, o.to(tl.bfloat16))


@triton.jit
def _rope_p(x, pos, log2_theta, D: tl.constexpr):
    """Interleaved (GPT-J) RoPE on x [R, W] (W = k heads of D, each roped alike), positions pos [R]."""
    W: tl.constexpr = x.shape[1]
    i = (tl.arange(0, W // 2) % (D // 2)).to(tl.float32)
    inv_freq = tl.exp2(-(2.0 * i / D) * log2_theta)
    ang = pos.to(tl.float32)[:, None] * inv_freq[None, :]
    c, s = tl.cos(ang), tl.sin(ang)
    e, o = tl.split(tl.reshape(x, (x.shape[0], W // 2, 2)))
    return tl.reshape(tl.join(e * c - o * s, e * s + o * c), (x.shape[0], W))


@triton.jit
def _head_rms_p(x, D: tl.constexpr):
    """RMS-normalize each D-wide head segment of x [R, W]."""
    R: tl.constexpr = x.shape[0]
    W: tl.constexpr = x.shape[1]
    x3 = tl.reshape(x, (R, W // D, D))
    x3 = x3 * tl.rsqrt(tl.sum(x3 * x3, 2) / D + 1e-5)[:, :, None]
    return tl.reshape(x3, (R, W))


@triton.jit
def _attn_split_p(qkv, seq_lens, cache_loc, page_table, pt_stride, k_cache, v_cache, k_scale_p, v_scale_p,
                ws_acc, ws_m, ws_l, qk_factor, sm_scale_log2, log2_theta,
                L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr,
                WINDOW: tl.constexpr, ROPE: tl.constexpr, NSPLIT: tl.constexpr, KVT: tl.constexpr,
                BLOCK_M: tl.constexpr, LP: tl.constexpr, BLOCK_N: tl.constexpr):
    """One program: request b, KV heads hg*KVT .. +KVT (one contiguous KVT*D-byte cache row
    segment per token), one split of the context. Queries sit block-diagonally in a
    [BLOCK_M, KVT*D] tile (row r = kvh*G*L + j*G + g, zeros outside its own head's
    columns), so one dot per tile covers all KVT heads."""
    b = tl.program_id(0)
    hg = tl.program_id(1)
    s = tl.program_id(2)
    G: tl.constexpr = HQ // HKV
    W: tl.constexpr = KVT * D
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    c = tl.arange(0, W)

    seq = tl.load(seq_lens + b)
    k_scale = tl.load(k_scale_p)

    r = tl.arange(0, BLOCK_M)
    kvh = r // (G * L)
    j = (r // G) % L
    rmask = r < KVT * G * L
    head = (hg * KVT + kvh) * G + r % G
    own = (c[None, :] // D) == kvh[:, None]
    qp = qkv + (b * L + j)[:, None] * ROW + head[:, None] * D + (c % D)[None, :]
    q = tl.load(qp, mask=rmask[:, None] & own, other=0.0).to(tl.float32)
    q = q * tl.rsqrt(tl.sum(q * q, 1) / D + 1e-5)[:, None]
    pos = seq + j
    if ROPE:
        q = _rope_p(q, pos, log2_theta, D)
    # FP8 E4M3 queries (rounded before qk_scale_factor, which folds into the score scale) so
    # Q.K^T runs on FP8 tensor cores straight from the FP8 cache, with no per-key conversion
    q = tl.where(own, q, 0.0).to(tl.float8e4nv)

    m_i = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l_i = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, W), tl.float32)
    qk_scale = sm_scale_log2 * k_scale * qk_factor

    if WINDOW > 0:
        lo = tl.maximum(seq - WINDOW + 1, 0)
        lower = pos - WINDOW + 1
    else:
        lo = seq * 0
        lower = pos * 0
    chunk = tl.cdiv(tl.cdiv(seq - lo, NSPLIT), BLOCK_N) * BLOCK_N
    start = lo + s * chunk
    end = tl.minimum(start + chunk, seq)
    kv_off = hg * W + c
    for t0 in range(start, end, BLOCK_N):
        t = t0 + tl.arange(0, BLOCK_N)
        tmask = t < end
        page = tl.load(page_table + b * pt_stride + t // PAGE, mask=tmask, other=0)
        rows = page.to(tl.int64) * PAGE + t % PAGE
        kp = rows[:, None] * (HKV * D) + kv_off[None, :]
        kt = tl.load(k_cache + kp, mask=tmask[:, None], other=0.0)
        vt = tl.load(v_cache + kp, mask=tmask[:, None], other=0.0).to(tl.bfloat16)
        sc = tl.dot(q, tl.trans(kt)) * qk_scale
        sc = tl.where(tmask[None, :] & (t[None, :] >= lower[:, None]), sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(sc - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), vt)
        m_i = m_new

    if s == NSPLIT - 1:
        # the block's own tokens: normalize, rope, round to FP8, store, and attend them here
        jn = tl.arange(0, LP)
        nmask = jn < L
        base = qkv + (b * L + jn)[:, None] * ROW + c[None, :]
        kn = tl.load(base + (HQ + hg * KVT) * D, mask=nmask[:, None], other=0.0).to(tl.float32)
        vn = tl.load(base + (HQ + HKV + hg * KVT) * D, mask=nmask[:, None], other=0.0).to(tl.float32)
        kn = _head_rms_p(kn, D)
        if ROPE:
            kn = _rope_p(kn, seq + jn, log2_theta, D)
        k8 = (kn / k_scale).to(tl.float8e4nv)
        v8 = (vn / tl.load(v_scale_p)).to(tl.float8e4nv)
        loc = tl.load(cache_loc + b * L + jn, mask=nmask, other=0)
        cp = loc[:, None] * (HKV * D) + kv_off[None, :]
        tl.store(k_cache + cp, k8, mask=nmask[:, None])
        tl.store(v_cache + cp, v8, mask=nmask[:, None])
        sc = tl.dot(q, tl.trans(k8)) * qk_scale
        sc = tl.where((jn[None, :] <= j[:, None]) & nmask[None, :], sc, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(sc, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(sc - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v8.to(tl.bfloat16))
        m_i = m_new

    w = ((b * NSPLIT + s) * (HKV // KVT) + hg) * BLOCK_M + r
    tl.store(ws_m + w, m_i)
    tl.store(ws_l + w, l_i)
    tl.store(ws_acc + w[:, None] * D + (c % D)[None, :], acc, mask=own)


@triton.jit
def _combine_p(qkv, ws_acc, ws_m, ws_l, v_scale_p, out,
             L: tl.constexpr, HQ: tl.constexpr, HKV: tl.constexpr, D: tl.constexpr,
             NSPLIT: tl.constexpr, NSP: tl.constexpr, SB: tl.constexpr, KVT: tl.constexpr, BLOCK_M: tl.constexpr):
    tl.extra.cuda.gdc_wait()  # PDL: the attention grid's partials are complete (a no-op without PDL)
    t = tl.program_id(0)  # token b * L + j
    hq = tl.program_id(1)
    G: tl.constexpr = HQ // HKV
    ROW: tl.constexpr = (2 * HQ + 2 * HKV) * D
    b = t // L
    j = t % L
    h = hq // G
    r = (h % KVT) * G * L + j * G + hq % G
    d = tl.arange(0, D)
    g = tl.load(qkv + t * ROW + (HQ + 2 * HKV + hq) * D + d).to(tl.float32)  # the gate, independent of the partials
    if NSP <= SB:  # one block of splits: m, l and O loaded together (no separate max pass over m); same math
        s = tl.arange(0, SB)
        smask = s < NSPLIT
        w = ((b * NSPLIT + s) * (HKV // KVT) + h // KVT) * BLOCK_M + r
        m = tl.load(ws_m + w, mask=smask, other=float("-inf"))
        lv = tl.load(ws_l + w, mask=smask, other=0.0)
        a = tl.load(ws_acc + w[:, None] * D + d[None, :], mask=smask[:, None], other=0.0)
        mx_all = tl.max(m, 0)
        sc = tl.where(m == float("-inf"), 0.0, tl.exp2(m - mx_all))
        den = lv * sc
        o = tl.sum(a * sc[:, None], 0)
    else:
        sa = tl.arange(0, NSP)
        wa = ((b * NSPLIT + sa) * (HKV // KVT) + h // KVT) * BLOCK_M + r
        mx_all = tl.max(tl.load(ws_m + wa, mask=sa < NSPLIT, other=float("-inf")), 0)
        o = tl.zeros((D,), tl.float32)
        den = tl.zeros((SB,), tl.float32)
        for s0 in range(0, NSPLIT, SB):
            s = s0 + tl.arange(0, SB)
            smask = s < NSPLIT
            w = ((b * NSPLIT + s) * (HKV // KVT) + h // KVT) * BLOCK_M + r
            m = tl.load(ws_m + w, mask=smask, other=float("-inf"))
            sc = tl.where(m == float("-inf"), 0.0, tl.exp2(m - mx_all))
            den += tl.load(ws_l + w, mask=smask, other=0.0) * sc
            a = tl.load(ws_acc + w[:, None] * D + d[None, :], mask=smask[:, None], other=0.0)
            o += tl.sum(a * sc[:, None], 0)
    # the attention output rounded to BF16 before the norm, as SGLang's (FA3 writes BF16; rms_norm_gate reads it)
    o = (o / tl.sum(den, 0) * tl.load(v_scale_p)).to(tl.bfloat16).to(tl.float32)
    o = o * tl.rsqrt(tl.sum(o * o, 0) / D + 1e-5)
    o = o * tl.sigmoid(g)
    tl.store(out + t * HQ * D + hq * D + d, o.to(tl.bfloat16))


def _per_head(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    window = cfg["window"]
    qkv = data["qkv"]
    pt = data["page_table"]
    span = window + L if window else pt.shape[1] * page  # most positions any request can attend
    if L == 1:
        h_target, h_block_n, h_warps = H_DECODE_SMALL_B if B < 8 else H_DECODE_LARGE_B
    else:
        h_target, h_block_n, h_warps = H_VERIFY_SMALL_B if B < 8 else H_VERIFY_LARGE_B
    nsplit = max(1, min(triton.cdiv(h_target, B * hkv), triton.cdiv(span, h_block_n)))
    block_m = max(16, triton.next_power_of_2(L * hq // hkv))
    lp = max(16, triton.next_power_of_2(L))  # the block's own tokens, padded: tl.dot needs 16
    dev = qkv.device
    ws_m = torch.empty((B, nsplit, hkv, block_m), dtype=torch.float32, device=dev)
    ws_l = torch.empty_like(ws_m)
    ws_acc = torch.empty((B, nsplit, hkv, block_m, D), dtype=torch.float32, device=dev)
    theta = cfg["rope_theta"]
    log2_theta = float(torch.log2(torch.tensor(theta))) if theta else 0.0
    _attn_split_h[(B, hkv, nsplit)](
        qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], ws_acc, ws_m, ws_l,
        cfg["qk_scale_factor"], cfg["sm_scale"] * 1.4426950408889634, log2_theta,
        L=L, HQ=hq, HKV=hkv, D=D, PAGE=page, WINDOW=window, ROPE=bool(theta), NSPLIT=nsplit,
        BLOCK_M=block_m, LP=lp, BLOCK_N=h_block_n, FP8QK=H_FP8, num_warps=h_warps, num_stages=NUM_STAGES)
    out = torch.empty((B, L, hq * D), dtype=torch.bfloat16, device=dev)
    _combine_h[(B * L, hq)](qkv, ws_acc, ws_m, ws_l, data["v_scale"], out,
                          L=L, HQ=hq, HKV=hkv, D=D, NSPLIT=nsplit, NSP=triton.next_power_of_2(nsplit), SB=min(COMBINE_SB, triton.next_power_of_2(nsplit)),
                          BLOCK_M=block_m, num_warps=COMBINE_WARPS)
    return out


def _kv_pair(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    window = cfg["window"]
    qkv = data["qkv"]
    pt = data["page_table"]
    span = window + L if window else pt.shape[1] * page  # most positions any request can attend
    kvt = min(hkv, 2)  # KV heads per program: one contiguous 128-byte FP8 row per token
    block_n = P_BLOCK_N if L == 1 else P_BLOCK_N_VERIFY
    target = max(P_SPLITS_PER_REQUEST * B, P_MIN_SPLITS) * hkv // kvt
    nsplit = max(1, min(triton.cdiv(target, B * hkv // kvt), triton.cdiv(span, block_n)))
    block_m = max(16, triton.next_power_of_2(kvt * L * hq // hkv))
    lp = max(16, triton.next_power_of_2(L))  # the block's own tokens, padded: tl.dot needs 16
    dev = qkv.device
    ws_m = torch.empty((B, nsplit, hkv // kvt, block_m), dtype=torch.float32, device=dev)
    ws_l = torch.empty_like(ws_m)
    ws_acc = torch.empty((B, nsplit, hkv // kvt, block_m, D), dtype=torch.float32, device=dev)
    theta = cfg["rope_theta"]
    log2_theta = float(torch.log2(torch.tensor(theta))) if theta else 0.0
    _attn_split_p[(B, hkv // kvt, nsplit)](
        qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), data["k_cache"], data["v_cache"],
        data["k_scale"], data["v_scale"], ws_acc, ws_m, ws_l,
        cfg["qk_scale_factor"], cfg["sm_scale"] * 1.4426950408889634, log2_theta,
        L=L, HQ=hq, HKV=hkv, D=D, PAGE=page, WINDOW=window, ROPE=bool(theta), NSPLIT=nsplit, KVT=kvt,
        BLOCK_M=block_m, LP=lp, BLOCK_N=block_n, num_warps=P_NUM_WARPS, num_stages=NUM_STAGES)
    out = torch.empty((B, L, hq * D), dtype=torch.bfloat16, device=dev)
    _combine_p[(B * L, hq)](qkv, ws_acc, ws_m, ws_l, data["v_scale"], out,
                          L=L, HQ=hq, HKV=hkv, D=D, NSPLIT=nsplit, NSP=triton.next_power_of_2(nsplit), SB=min(COMBINE_SB, triton.next_power_of_2(nsplit)),
                          KVT=kvt, BLOCK_M=block_m, num_warps=COMBINE_WARPS)
    return out


# ---- Native CUDA path for full-attention layers (source: cuda/attn_full.cu; compiled in-process by NVRTC) ----
# One CTA per (context split, request, KV-head pair) reads each token's 128-byte K and V rows once and serves both KV
# heads from them (FA3 reads each head's 64-byte half separately, which costs as much as the whole row). Decode runs
# attn_d (mma.sync: FP8 Q.K^T, BF16 P.V); 8-token verify runs attn_v (wgmma, one warpgroup per KV head, M = 64 =
# 8 tokens x 8 query heads). Both write per-split partials in the KV-pair layout; _combine_p merges them and applies
# rmsnorm x sigmoid(gate). Queries are rounded to FP8 E4M3 (allowed, as FA3 does); P and V are BF16 in P.V (FP32's
# exponent range: no probability the FP32 reference keeps underflows), accumulation FP32.
CUDA_FULL = True
ATTN_PG1 = 1  # web-attn PG1-D (#3002): 1 = page-1 B16 / B32 full decode on attn_dsk / attn_d PG 1 instances; read per call
ATTN_PG1_MIN_B = 16  # arch2 (mk_pg1b16.py): same-module PG1-B16 pab #3183 read d16 f KEEP (-0.130 / -0.091 us vs off), so PG 1 at B >= 16 (#3083's file-arm KILL was a per-file offset)
ATTN_PG64 = 1  # web-attn PG64 (ATT-T84): 1 = page-64 B16 / B32 full attention on PG 64 instances (shift / mask rows); read per call
CUDA_DSK = True  # full-attention decode at DSK_MIN_B..32 requests (one KV pair): stream-K attn_dsk, merge in-kernel
DSK_MIN_B = 28      # below: v5d's split grid + combine (nearby timing: B24 at 20-40K and B12-16 slower or even)
DSK_MIN_SPAN = 16384  # ...and only when the page table spans at least this many positions
DSK_RED = 1  # FAST (box 4): attn_dsk merges the requests' rows by red.add at the fixed reference 0 (box 7's decf):
ATTN_D_KVB_SMALL_B = (16, 4)  # arch (mk_kvbsel.py): decode at B <= 16 uses KVB 4 (stage only); None = ATTN_D_KVB everywhere
ATTN_VQ_ONEWAVE = 2  # arch ATT-T5 (mk_onewave2.py): 2 = a verify-full count one split over a whole wave drops it (B14, B15); 1 = v1 (#980); 0 = halving only
ATTN_D_KVB = 3  # arch (mk_kvb.py): attn_d rows in address-bucket order; 1 atomics sort, 2 deterministic warp sort; 4 stage only (mk_kvb4.py)
D_RED = 2    # 1 the request's last ticket finalizes, 2 adds only + red_fin (PDL); attn_d too (no workspace, no combine)
CUDA_DECODE = (64, 3, 4, 3)   # attn_d: (key tile, ring slots, warps, CTAs per SM): 3 CTAs/SM (74 KB smem, 127 regs)
CUDA_DECODE_SMALL = (64, 4, 4, 2)  # ... when B x KV pairs <= 2: deeper ring, fewer and longer splits (d1 14.6 vs 16.5)
CUDA_VERIFY = (3, 2)          # attn_v: (ring slots, CTAs per SM)
CUDA_VERIFY_PINGPONG = False  # alternate the two warpgroups' softmax phases (FA3 ping-pong)
CUDA_VQ_SLOTS = 5             # attn_vq ring slots (16 KB each; S - 1 tiles of gather lookahead)
VQ_SKEW = 1                   # ft-attn-tab VQ-SKEW (#8184): attn_vq FL 1 (second-wave CTAs swap gather / transpose warps)
VQ_L3 = 1                     # claude-attn3 LEVER3 A2 KEEP (#3613 + #3618 pooled N 6) (mk_l3.py): attn_vq L3 bits (1 A2 consumer slot constant, 2 A1 ring base, 4 A1m one fence)
VQ_SKEW_MIN_B = 16            # ft-attn-tab VQ-SKEW: a stack piece at v32 f (#8184) and v16 f (#8289, pooled N 16 -0.115 / -0.180 us)
ATTN_VQ_FD = 2                # hd-attn FRESHDISC (mk_freshdisc.py): tiles the one-wave schedule charges the fresh split for its
ATTN_VQ_FD_B16 = 3            # ft-attn-fence FD3-V16 (mk_fd3.py): FD on verify-full grids of B <= 16 (v16 f), ATTN_VQ_FD above; read per call
                              # new tokens (read per call; 0 = today's attn_vq instance)
CUDA_VERIFY_ROLES = 6         # 0: attn_v; 3: attn_vp (FA3 roles at 2 CTAs/SM: a producer warpgroup gathers and
                              # converts V; each P.V retired before the next Q.K^T); 1: attn_vp keeping P.V in flight;
                              # 5: as 3 with the consumers' softmax phases alternating (ping-pong);
                              # 6: attn_vq (as 3, BF16 V converted in place: CUDA_VQ_SLOTS ring slots, no V buffers);
                              # timing knobs: 2 producer only (consumers wait and release), 4 consumers only
C_SPLIT_TOKENS = 2600         # aim for about this many tokens per split, rounded to whole waves (B16/B32 -> 33)
C_MIN_SPLITS = 264            # ...and at least this many CTAs (one wave), so small batches still fill the GPU
C_MIN_SPLITS_PER_REQUEST = 33  # ...and at least this many per request (B16 at 40K: 33 splits 77 vs 16 splits 99.5 us)
C_V_SPLIT_TOKENS = 5200        # verify (attn_vq): about this many tokens per split, whole waves (B16/B32 at 80K -> 16)
C_V_MIN_SPLITS = 256           # ...at least this many CTAs
C_V_MIN_SPLITS_PER_REQUEST = 16  # ...and per request (one wave of longer splits: v32 -2.1%, v16 equal)
SM_COUNT = torch.cuda.get_device_properties(0).multi_processor_count if torch.cuda.is_available() else 132
# shared memory a CTA may use with two CTAs per SM (each CTA also holds 1 KB reserved by the system)
SMEM_PER_CTA_2 = ((torch.cuda.get_device_properties(0).shared_memory_per_multiprocessor if torch.cuda.is_available()
                   else 233472) - 2 * 1024) // 2

_CUDA_SRC = r"""
// Full-attention decode (L = 1) and verify (L = 8) over a paged FP8 E4M3 KV cache, page size any (1 in the scored
// cases). One CTA per (context split, request, KV-head pair): a token's two KV heads are one 128-byte cache row, read
// once (cp.async 16 B into an XOR-swizzled ring = the canonical 128B-swizzle layout) and used for both heads.
// Loads are spread over all warps: each warp issues its share of every 64-token tile one ring lap ahead, with mbarrier
// full/empty slots (cp.async.mbarrier.arrive) and no CTA-wide barrier in the loop.
//   attn_d (decode): warps = (KV head, token part); Q.K^T mma.sync m16n8k32 FP8, P.V mma.sync m16n8k16 BF16 over V the
//     warp converts FP8 -> BF16 itself (swizzled buffer, ldmatrix.trans); token parts merged through shared memory.
//   attn_v (verify): one warpgroup per KV head, M = 64 = 8 tokens x 8 query heads; Q.K^T wgmma m64n64k32 FP8 with
//     queries and keys from shared memory; V converted once per tile to an MN-major BF16 tile (double buffered);
//     P.V wgmma m64n64k16 BF16 with P from registers, issued at the end of tile t and retired with Q.K^T(t+1).
// Both: queries RMS-normalized and rounded to E4M3 (qk_scale_factor and k_scale folded into the exp2 scale); online
// softmax with lazy rescale (O, l rescaled only when a row max grows by > LAZY in log2 units); P.V in BF16 (FP32's
// exponent range, so no probability the FP32 reference keeps underflows), with V' = V * 2^-120 (the E4M3 bits moved
// into BF16 places, no multiply) and P' = P * 2^120; the last
// split also normalizes/quantizes the block's L new keys/values, stores them to their cache rows and attends them
// causally.
// Interface (ATTN_ARGS): qkv bf16 [B, L, (2HQ+2HKV)*64], seq_lens int32 [B] (cached tokens before the block),
// cache_loc int64 [B*L], page table int32 [B, pts] (row = pt[b][t / page] * page + t % page), k/v cache FP8
// [rows, HKV*64], k/v scale float32 scalars, workspace -> for each (request b, split s, pair hp, row r):
// ws_m (row max in log2 units, including the scale), ws_l (sum of 2^(score - m)), ws_acc (sum of 2^(score - m) * V,
// raw E4M3 units, 64 floats); r = head_in_pair * 8L + token * 8 + query_head_in_group, rows padded to BLOCK_M
// (16 decode, 128 verify). Grid (nsplit, B, HKV / 2); the split of request b covers tokens
// [s * chunk, min((s + 1) * chunk, seq)), chunk = ceil(ceil(seq / nsplit) / 64) * 64. Output = merge of the splits
// (out = sum_s acc * 2^(m - M) / sum_s l * 2^(m - M) * v_scale), then rmsnorm x sigmoid(gate): _combine_p.
// Self-contained for NVRTC (torch.cuda._compile_kernel): no headers.
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
typedef unsigned long long uintptr_t;
#else
#include <cstdint>
#endif
typedef unsigned short bf16_t;  // raw BF16 bits

#define DEV __device__ __forceinline__
#define NEG_INF __int_as_float(0xff800000)

#define VQ_RW1 150
#define VQ_RW1_LO 140  // box 1 (mk_vqrw8.py): grids with < 16 splits (box 5 sweep)
#define VQ_RW2 100
namespace fa {

DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// (No L2 cache hint: an evict-first cp.async gained 1-1.7%, but ptxas sometimes encodes it as LDGSTS [R+UR] with the
// policy descriptor in an odd uniform register, which faults with "illegal instruction" on the GPU.)
DEV void cp16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
DEV void cp4(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEV void named_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV void sts128(uint32_t a, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV bool mbar_try(uint32_t a, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n"
               : "=r"(ok) : "r"(a), "r"(parity) : "memory");
  return ok != 0;
}
DEV void mbar_init(uint32_t a, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
}
DEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
DEV void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n" ::"r"(a),
               "r"(parity)
               : "memory");
}
// arrives on the barrier once all of this thread's earlier cp.async copies have landed (count set at init)
DEV void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory"); }
DEV void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV void mma8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {  // BF16 inputs, FP32 accumulate
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// --- wgmma (sm_90a) ---
// Shared-memory matrix descriptor, 128-byte swizzle: start address, leading / stride byte offsets (16-B units).
DEV uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 62);
}
// 64-byte swizzle variant (K-major, 64-byte rows: 8-row atoms of 512 B; chunk c of row r at c ^ ((r >> 1) & 3))
DEV uint64_t gdesc64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}
DEV int sw64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
#define WG_ACC(d)                                                                                                    \
  "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),          \
      "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),      \
      "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),      \
      "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),      \
      "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
#define WG_D32 \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
// Whole wgmma batches as single asm statements (fence, the wgmmas, commit): the compiler cannot place any instruction
// inside a batch, which would make ptxas serialize the kernel's wgmmas.
// S[64x64] = Q[64x64] K[64x64]^T, E4M3: two k32 steps, A (queries) and B (keys) both from shared memory
DEV void wg_qk_batch_ss(float (&d)[8][4], uint64_t da0, uint64_t da1, uint64_t db0, uint64_t db1) {
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, %36, 0;\nsetp.eq.b32 p1, %36, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", %32, %34, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", %33, %35, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : WG_ACC(d)
               : "l"(da0), "l"(da1), "l"(db0), "l"(db1), "r"(0)
               : "memory");
}
// O[64x64] += P'[64x64] V'[64x64], BF16: four k16 steps, A (P') from registers, B (V', MN-major) from shared memory;
// plus the row sums into dl: P'[64x64] x c[64x8] (four m64n8k16 against a constant tile c = 2^-120, so every column of
// dl is the row sum of P = P' * 2^-120, in FP32): replaces 32 FADDs per thread per tile.
DEV void wg_pv_l_batch(float (&d)[8][4], float (&dl)[4], const uint32_t (&a)[4][4], uint64_t db0, uint64_t db1,
                       uint64_t db2, uint64_t db3, uint64_t dones) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %57, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%36,%37,%38,%39}, %52, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%40,%41,%42,%43}, %53, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%44,%45,%46,%47}, %54, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%48,%49,%50,%51}, %55, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%32,%33,%34,%35}, {%36,%37,%38,%39}, %56, p, 1, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%32,%33,%34,%35}, {%40,%41,%42,%43}, %56, p, 1, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%32,%33,%34,%35}, {%44,%45,%46,%47}, %56, p, 1, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%32,%33,%34,%35}, {%48,%49,%50,%51}, %56, p, 1, 1, 0;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : WG_ACC(d), "+f"(dl[0]), "+f"(dl[1]), "+f"(dl[2]), "+f"(dl[3])
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]),
                 "r"(a[3][2]), "r"(a[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3), "l"(dones), "r"(0)
               : "memory");
}
// FP8 P.V (attn_vq): O[64x64] += P[64x64] V[64x64] in E4M3, two k32 steps with A (P, see pack_p8) from registers and
// B (V^T: K-major, 64-byte swizzle, keys in transpose_v8's slot order) from shared memory; plus the row sums into dl
// against a constant E4M3 1.0 tile (two m64n8k32)
DEV void wg_pv8_l_batch(float (&d)[8][4], float (&dl)[4], const uint32_t (&a)[2][4], uint64_t db0, uint64_t db1,
                        uint64_t dones) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %47, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%36,%37,%38,%39}, %44, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%40,%41,%42,%43}, %45, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%32,%33,%34,%35}, {%36,%37,%38,%39}, %46, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%32,%33,%34,%35}, {%40,%41,%42,%43}, %46, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : WG_ACC(d), "+f"(dl[0]), "+f"(dl[1]), "+f"(dl[2]), "+f"(dl[3])
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "l"(db0), "l"(db1), "l"(dones), "r"(0)
               : "memory");
}
DEV uint32_t e4m3x4(float a, float b, float c, float e) {  // four floats -> four E4M3 bytes (a lowest)
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(e));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV void reg_fence8(uint32_t (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(r[i][e])::"memory");
}
DEV void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3)
               : "memory");
}
// no-swizzle descriptor (the constant row-sum tile: any layout reads the same value)
DEV uint64_t gdesc_ns(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
DEV void reg_fence(float (&r)[4]) {
#pragma unroll
  for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[e])::"memory");
}
// Pin registers at a wgmma wait: without it the compiler may move reads/writes of wgmma operands across
// wgmma.wait_group (it cannot see the asynchronous write), and ptxas then serializes every wgmma in the kernel.
DEV void reg_fence(float (&r)[8][4]) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[i][e])::"memory");
}
DEV void reg_fence(uint32_t (&r)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(r[i][e])::"memory");
}
DEV uint32_t bf2pack(float lo, float hi) {  // two floats -> bf16x2 (lo -> low half)
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
DEV uint32_t f8x2(float lo, float hi) {  // two floats -> two E4M3 in the low 16 bits (lo -> byte 0)
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV int sw128(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }  // 8 x 16-B chunks per row
DEV int sw256(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }  // 16 x 16-B chunks per row
DEV void bf16x8(const uint4& r, float* x) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(w[i] << 16);
    x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
// four E4M3 -> two bf16x2 holding V' = V * 2^-120: each byte's sign goes to bit 15 and its 7 exponent/mantissa bits to
// bits 10..4 (PRMT with sign replication, shift, mask), so E4M3's 4-bit exponent field becomes BF16's (bias 127 vs 7)
// with no multiply; E4M3 subnormals become BF16 subnormals, which the tensor cores keep (measured: mma.sync BF16 sums
// of 2^-127 .. 2^-133 inputs are exact). No sm_90 cvt goes E4M3 -> BF16.
DEV void f8x4_to_h4(uint32_t w, uint32_t& a, uint32_t& b) {
  a = (prmt(w, 0, 0x9180u) << 4) & 0x87F087F0u;  // bytes 0, 1
  b = (prmt(w, 0, 0xB3A2u) << 4) & 0x87F087F0u;  // bytes 2, 3
}
DEV void f8x16_to_h16(const uint4& w, uint4& lo, uint4& hi) {
  f8x4_to_h4(w.x, lo.x, lo.y);
  f8x4_to_h4(w.y, lo.z, lo.w);
  f8x4_to_h4(w.z, hi.x, hi.y);
  f8x4_to_h4(w.w, hi.z, hi.w);
}

template <int L_, int BN_, int ST_, int NW_>
struct Cfg {
  static constexpr int L = L_, BN = BN_, ST = ST_, NW = NW_, NT = NW * 32;
  static constexpr int G = 8;                     // query heads per KV head
  static constexpr int GL = G * L;                // query rows per KV head
  static constexpr int NMT = (GL + 15) / 16;      // 16-row m-tiles per head
  static constexpr int WPH = NW / 2;              // warps per head
  static constexpr int NTP = WPH / NMT;           // token parts (warps splitting a tile's tokens)
  static constexpr int TPN = BN / NTP;            // tokens per warp per tile
  static constexpr int TILE = BN * 256;           // K + V bytes per stage (BN rows of 128 B each)
  static constexpr int BLOCK_M = 2 * GL < 16 ? 16 : 2 * GL;  // partial rows per pair (the combine's layout)
  static constexpr int QROWS = NMT * 16;
  static_assert(NMT * NTP == WPH, "warps per head must cover the m-tiles");
  static_assert(TPN % 16 == 0, "tokens per warp must be a multiple of 16");
  // shared memory carve-up (bytes from a 1024-aligned base; the host adds 1024 bytes of alignment slack)
  static constexpr int OFF_VH = ST * TILE;                  // BF16 V: [BN][2 heads x 64] (mma) / [2][BN][64] (wgmma)
  static constexpr int OFF_Q = OFF_VH + BN * 256;           // E4M3 queries: [2 heads][QROWS][128 B], 128B-swizzled
  static constexpr int OFF_NK = OFF_Q + 2 * QROWS * 128;    // new keys [16][128 B]
  static constexpr int OFF_NV = OFF_NK + 16 * 128;          // new values, BF16 [16][256 B]
  static constexpr int OFF_IDX = OFF_NV + 16 * 256;         // end of the carve-up (mbarriers go here)
  static constexpr int MERGE = (NTP > 1) ? 2 * NMT * (NTP - 1) * (16 * 64 + 32) * 4 : 0;
  static_assert(MERGE <= ST * TILE, "merge scratch reuses the ring");
};

// Online softmax step. O, l are rescaled only when some row's max grew by more than LAZY (log2 units) since its last
// rescale (FA4-style), and P' = 2^(s - m + P_SHIFT) with m that stale max: P' <= 2^(LAZY + P_SHIFT) = 2^127 < BF16's
// max, and P' x V' = P x V exactly (V' = V * 2^-120). l sums P = P' * 2^-120 (exact). With FP16 P (v1/v2), keys more
// than ~2^-35 below the row max vanished from P.V while l still counted them: Codex's tail case and its stronger peaks
// (cuda/tail_case.py --sweep) returned 0 against a nonzero reference.
constexpr float LAZY = 7.f, P_SHIFT = 120.f;
// attn_vq's FP8 P.V: P = 2^(s - m + P8_SHIFT) in E4M3 with m stale by at most LAZY8, so P <= 2^8.75 = 430 < 448
// (E4M3's max); probabilities below 2^-18 of the row max flush to zero, FA3's FP8 floor (its max at 256). Offset 6 /
// threshold 2.75 was 1.4 / 1.9 us faster at v16 / v32 but flushed 2 octaves higher, which loses to FA3 on legal inputs
// whose mass sits in a tail 16-18 octaves down (vov/flush_witness.py).
// The producer stays at 32 registers (CTA budget: 128 * 32 + 256 * 104 = 384 * 80; 16 B of spill there).
constexpr float LAZY8 = 2.75f, P8_SHIFT = 6.f, P8_UNIT = 1.f / 64.f;  // offset 6 (FAST-o6)
// l: NL = 2, this thread's partial row sums (summed here); NL = 4, the full row sums (r, r, r + 8, r + 8) that the
// caller's P.V wgmma accumulates against a constant 2^-120 tile (only rescaled here).
template <int NT8, int NL = 2>
DEV void softmax_lazy(float (&sc)[NT8][4], float scale, float (&m)[2], float (&l)[NL], float (&o)[8][4],
                      uint32_t (&pa)[NT8 / 2][4]) {
  float r0 = NEG_INF, r1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    r0 = fmaxf(r0, fmaxf(sc[nt][0], sc[nt][1]));
    r1 = fmaxf(r1, fmaxf(sc[nt][2], sc[nt][3]));
  }
  if (__any_sync(0xffffffffu, r0 * scale > m[0] + LAZY || r1 * scale > m[1] + LAZY)) {  // arch LV (mk_lv.py): the vote on lane-local maxima, the quad's row max only when it fires (exact)
    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));
    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
    const float t0 = r0 * scale, t1 = r1 * scale;
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    const float a0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), a1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
    m[0] = mn0;
    m[1] = mn1;
    if constexpr (NL == 2) {
      l[0] *= a0;
      l[1] *= a1;
    } else {
      l[0] *= a0;
      l[1] *= a0;
      l[2] *= a1;
      l[3] *= a1;
    }
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      o[dn][0] *= a0;
      o[dn][1] *= a0;
      o[dn][2] *= a1;
      o[dn][3] *= a1;
    }
  }
  const float mu0 = (m[0] == NEG_INF ? 0.f : m[0]) - P_SHIFT, mu1 = (m[1] == NEG_INF ? 0.f : m[1]) - P_SHIFT;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    const float p0 = ex2(fmaf(sc[nt][0], scale, -mu0)), p1 = ex2(fmaf(sc[nt][1], scale, -mu0));
    const float p2 = ex2(fmaf(sc[nt][2], scale, -mu1)), p3 = ex2(fmaf(sc[nt][3], scale, -mu1));
    if constexpr (NL == 2) {  // each P' (up to 2^127) scaled before it is added: p0 + p1 could reach 2^128 = FP32 inf
      l[0] = fmaf(p1, 0x1p-120f, fmaf(p0, 0x1p-120f, l[0]));
      l[1] = fmaf(p3, 0x1p-120f, fmaf(p2, 0x1p-120f, l[1]));
    }
    pa[nt / 2][(nt & 1) * 2] = bf2pack(p0, p1);
    pa[nt / 2][(nt & 1) * 2 + 1] = bf2pack(p2, p3);
  }
}

// FP8 P.V step of the mma.sync decode tiles (tile_step CONVERT): softmax_lazy's lazy max with attn_vq's E4M3 P
// (P = 2^(s - m + P8_SHIFT), threshold LAZY8), packed as k32 A fragments in pack_p8 order; l is the m16n8 row-sum
// fragment of the P.V ones mma (only rescaled here)
template <int NT8>
DEV void softmax8(float (&sc)[NT8][4], float scale, float (&m)[2], float (&l)[4], float (&o)[8][4],
                  uint32_t (&pa)[NT8 / 4][4]) {
  float r0 = NEG_INF, r1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    r0 = fmaxf(r0, fmaxf(sc[nt][0], sc[nt][1]));
    r1 = fmaxf(r1, fmaxf(sc[nt][2], sc[nt][3]));
  }
  if (__any_sync(0xffffffffu, r0 * scale > m[0] + LAZY8 || r1 * scale > m[1] + LAZY8)) {  // arch LV (mk_lv.py): the vote on lane-local maxima, the quad's row max only when it fires (exact)
    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
    r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));
    r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
    const float t0 = r0 * scale, t1 = r1 * scale;
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    const float a0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), a1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
    m[0] = mn0;
    m[1] = mn1;
    l[0] *= a0;
    l[1] *= a0;
    l[2] *= a1;
    l[3] *= a1;
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      o[dn][0] *= a0;
      o[dn][1] *= a0;
      o[dn][2] *= a1;
      o[dn][3] *= a1;
    }
  }
  const float mu0 = (m[0] == NEG_INF ? 0.f : m[0]) - P8_SHIFT, mu1 = (m[1] == NEG_INF ? 0.f : m[1]) - P8_SHIFT;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -(e < 2 ? mu0 : mu1)));
#pragma unroll
  for (int kc = 0; kc < NT8 / 4; ++kc) {
    pa[kc][0] = e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
    pa[kc][1] = e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
    pa[kc][2] = e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
    pa[kc][3] = e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
  }
}

// O from the FP8 decode tiles' n8 blocks (block 4 db + w, column n = dims 32 db + 16 (w >> 1) + (w & 1) + 2 n) to the
// natural C layout (o[dn][2 r + b] = dim 8 dn + 2c + b): in each 16-dim group lane c holds dims 4c .. 4c + 3 and needs
// 2c, 2c + 1 (from lane c >> 1) and 8 + 2c, 9 + 2c (from lane 2 + (c >> 1)) of its quad
DEV void o_natural(float (&o)[8][4], int lane) {
  const int c = lane & 3, base = lane & ~3, s1 = base + (c >> 1), s2 = s1 + 2, hi = c & 1;
  float out[8][4];
#pragma unroll
  for (int g = 0; g < 4; ++g)  // 16-dim group: db = g >> 1, half = g & 1 -> blocks 4 db + 2 half + par
#pragma unroll
    for (int rh = 0; rh < 2; ++rh) {
      float p[4];  // dims 16 g + 4c + t
#pragma unroll
      for (int t = 0; t < 4; ++t) p[t] = o[4 * (g >> 1) + 2 * (g & 1) + (t & 1)][2 * rh + (t >> 1)];
#pragma unroll
      for (int b = 0; b < 2; ++b) {
        const float a0 = __shfl_sync(0xffffffffu, p[b], s1), a1 = __shfl_sync(0xffffffffu, p[2 + b], s1);
        const float b0 = __shfl_sync(0xffffffffu, p[b], s2), b1 = __shfl_sync(0xffffffffu, p[2 + b], s2);
        out[2 * g][2 * rh + b] = hi ? a1 : a0;
        out[2 * g + 1][2 * rh + b] = hi ? b1 : b0;
      }
    }
#pragma unroll
  for (int dn = 0; dn < 8; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] = out[dn][e];
}

// mma.sync tile: NTOK tokens (from tok0 inside the tile) for this warp: S = Q K^T, online softmax, O += P V.
// CONVERT (decode: attn_d, attn_dsk): FP8 P.V over this warp's own tokens of the raw E4M3 V tile vt8 (transposed into
// the warp's V^T scratch in vh); l is then the row-sum fragment (4). Otherwise BF16 P.V over the BF16 V in vh.
// MODE 0: no mask; 1: tokens >= nv masked; 2: new-token tile, causal (token jn visible to row token j iff jn <= j < L).
template <class C, int NTOK, bool CONVERT, int MODE>
DEV void tile_step(const uint8_t* kt, const uint8_t* vt8, uint8_t* vh, int tok0, int nv, int h, int mt, int lane,
                   int bar_id, const uint32_t (&qa)[2][4], float scale, float (&m)[2], float (&l)[CONVERT ? 4 : 2],
                   float (&o)[8][4]) {
  float sc[NTOK / 8][4];
#pragma unroll
  for (int nt = 0; nt < NTOK / 8; ++nt) {
    uint32_t b0, b1, b2, b3;
    ldsm4(su32(kt + sw128(tok0 + nt * 8 + (lane & 7), h * 4 + (lane >> 3))), b0, b1, b2, b3);
    sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
    mma8(sc[nt], qa[0], b0, b1);
    mma8(sc[nt], qa[1], b2, b3);
  }
  if constexpr (MODE == 1) {
#pragma unroll
    for (int nt = 0; nt < NTOK / 8; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (tok0 + nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
  } else if constexpr (MODE == 2) {
    const int j0 = (mt * 16 + (lane >> 2)) / C::G, j1 = (mt * 16 + (lane >> 2) + 8) / C::G;
#pragma unroll
    for (int nt = 0; nt < NTOK / 8; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int jn = nt * 8 + (lane & 3) * 2 + (e & 1);
        if (jn >= C::L || jn > (e < 2 ? j0 : j1)) sc[nt][e] = NEG_INF;
      }
  }
  if constexpr (CONVERT) {
    static_assert(C::NMT == 1 && NTOK == 32, "FP8 P.V decode tile: one m-tile, 32 tokens per warp");
    uint32_t pa8[1][4];
    softmax8<NTOK / 8>(sc, scale, m, l, o, pa8);
    // V straight into B fragments: ldmatrix.trans of four 8x8 b16 tiles (keys k0 + i (+8), dims d0 + 16 x) and the
    // key-pair prmt of transpose_v8 leave lane (q, c) holding keys k0 + {2c, 2c + 1, 8 + 2c, 9 + 2c} of dims
    // d0 + 2q (w0), + 1 (w1), + 16 (w2), + 17 (w3): the B fragment (k slots 4c.., column q) of an n8 step over dims
    // {d0 + 2q} etc. O's n8 block 4 db + w therefore covers dims 32 db + 16 (w >> 1) + (w & 1) + 2 n (see o_natural).
    const int j = lane >> 3, i = lane & 7;
    uint32_t w[2][2][4];  // [key group k0 = 16 kg][dim block d0 = 32 db][w0..w3]
#pragma unroll
    for (int kg = 0; kg < 2; ++kg)
#pragma unroll
      for (int db = 0; db < 2; ++db) {
        uint32_t r0, r1, r2, r3;
        ldsm4t(su32(vt8 + sw128(tok0 + 16 * kg + i + 8 * (j & 1), 4 * h + 2 * db + (j >> 1))), r0, r1, r2, r3);
        w[kg][db][0] = prmt(r0, r1, 0x6420);
        w[kg][db][1] = prmt(r0, r1, 0x7531);
        w[kg][db][2] = prmt(r2, r3, 0x6420);
        w[kg][db][3] = prmt(r2, r3, 0x7531);
      }
#pragma unroll
    for (int db = 0; db < 2; ++db)
#pragma unroll
      for (int x = 0; x < 4; ++x) mma8(o[4 * db + x], pa8[0], w[0][db][x], w[1][db][x]);
    mma8(l, pa8[0], 0x38383838u, 0x38383838u);  // row sums of the same E4M3 P (B = E4M3 1.0)
  } else {
    uint32_t pa[NTOK / 16][4];
    softmax_lazy<NTOK / 8>(sc, scale, m, l, o, pa);
#pragma unroll
    for (int kk = 0; kk < NTOK / 16; ++kk) {
#pragma unroll
      for (int dp = 0; dp < 4; ++dp) {
        uint32_t b0, b1, b2, b3;
        const int tok = tok0 + kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
        ldsm4t(su32(vh + sw256(tok, h * 8 + dp * 2 + (lane >> 4))), b0, b1, b2, b3);
        mma16(o[2 * dp], pa[kk], b0, b1);
        mma16(o[2 * dp + 1], pa[kk], b2, b3);
      }
    }
  }
}

// The block's new keys/values -> RMS-normalized (keys) E4M3 -> their cache rows and the new-token tile (nk FP8
// keys, nvh BF16 values; rows >= L zero). nthreads threads from tid 0.
template <int L>
DEV void new_tokens(const bf16_t* __restrict__ qkv, const int64_t* __restrict__ cache_loc, uint8_t* __restrict__ kc,
                    uint8_t* __restrict__ vc, float ks, float vs, int b, int hp, int HQ, int HKV, uint8_t* nk,
                    uint8_t* nvh, int tid, int nthreads) {
  const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const int64_t KVROW = (int64_t)HKV * 64;
  for (int i = tid; i < (16 - L) * 8; i += nthreads) ((uint4*)(nk + L * 128))[i] = make_uint4(0, 0, 0, 0);
  for (int i = tid; i < (16 - L) * 16; i += nthreads) ((uint4*)(nvh + L * 256))[i] = make_uint4(0, 0, 0, 0);
  const float rks = 1.f / ks, rvs = 1.f / vs;
  for (int r0 = 0; r0 < 2 * L * 8; r0 += nthreads) {  // uniform trip count: inactive lanes shuffle zeros
    const int r8 = r0 + tid;
    const bool act = r8 < 2 * L * 8;
    const int row = r8 >> 3, part = r8 & 7, jn = row >> 1, hh = row & 1;
    const int hg = hp * 2 + hh;
    const bf16_t* base = qkv + (int64_t)(b * L + jn) * ROW + part * 8;
    float k[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (act) {
      bf16x8(*(const uint4*)(base + (HQ + hg) * 64), k);
      bf16x8(*(const uint4*)(base + (HQ + HKV + hg) * 64), v);
    }
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += k[i] * k[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * rks;
    uint2 k8, v8;
    k8.x = f8x2(k[0] * inv, k[1] * inv) | (f8x2(k[2] * inv, k[3] * inv) << 16);
    k8.y = f8x2(k[4] * inv, k[5] * inv) | (f8x2(k[6] * inv, k[7] * inv) << 16);
    v8.x = f8x2(v[0] * rvs, v[1] * rvs) | (f8x2(v[2] * rvs, v[3] * rvs) << 16);
    v8.y = f8x2(v[4] * rvs, v[5] * rvs) | (f8x2(v[6] * rvs, v[7] * rvs) << 16);
    if (!act) continue;
    const int64_t loc = cache_loc[b * L + jn];
    *(uint2*)(kc + loc * KVROW + hg * 64 + part * 8) = k8;
    *(uint2*)(vc + loc * KVROW + hg * 64 + part * 8) = v8;
    *(uint2*)(nk + sw128(jn, hh * 4 + (part >> 1)) + (part & 1) * 8) = k8;
    uint4 vf;
    f8x4_to_h4(v8.x, vf.x, vf.y);
    f8x4_to_h4(v8.y, vf.z, vf.w);
    *(uint4*)(nvh + sw256(jn, hh * 8 + part)) = vf;
  }
}

// Decode prologue, in two halves so the query loads are in flight with seq_lens and the page-table rows: q_load issues
// this thread's NI 16-B query chunks of the pair (rows >= GL zero), q_store RMS-normalizes them, rounds to E4M3 and
// stores them 128B-swizzled ([2 heads][QROWS][128 B]).
template <class C>
struct QChunks {
  static constexpr int NI = 2 * C::QROWS * 8 / C::NT;
  static_assert((2 * C::QROWS * 8) % C::NT == 0, "query rows per pass");
  uint4 raw[NI];
};
template <class C>
DEV void q_load(QChunks<C>& q, const bf16_t* __restrict__ qkv, int b, int hp, int HQ, int HKV, int tid) {
  const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;  // qkv row (elements)
#pragma unroll
  for (int k = 0; k < QChunks<C>::NI; ++k) {
    const int r8 = tid + k * C::NT, row = r8 >> 3, part = r8 & 7, hh = row / C::QROWS, r = row % C::QROWS;
    q.raw[k] = r < C::GL ? *(const uint4*)(qkv + (int64_t)(b * C::L + r / C::G) * ROW +
                                           ((hp * 2 + hh) * C::G + r % C::G) * 64 + part * 8)
                         : make_uint4(0, 0, 0, 0);
  }
}
template <class C>
DEV void q_store(const QChunks<C>& q, uint8_t* qs, int tid) {
#pragma unroll
  for (int k = 0; k < QChunks<C>::NI; ++k) {  // trip count uniform: every lane shuffles
    const int r8 = tid + k * C::NT, row = r8 >> 3, part = r8 & 7, hh = row / C::QROWS, r = row % C::QROWS;
    float x[8];
    bf16x8(q.raw[k], x);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    uint2 pk;
    pk.x = f8x2(x[0] * inv, x[1] * inv) | (f8x2(x[2] * inv, x[3] * inv) << 16);
    pk.y = f8x2(x[4] * inv, x[5] * inv) | (f8x2(x[6] * inv, x[7] * inv) << 16);
    *(uint2*)(qs + hh * C::QROWS * 128 + sw128(r, part >> 1) + (part & 1) * 8) = pk;
  }
}

// Write this warp's rows of the split's partials (m, l reduced over the quad; o) in the combine's layout.
template <class C>
DEV void write_partials(float* __restrict__ ws_acc, float* __restrict__ ws_m, float* __restrict__ ws_l, int b, int s,
                        int nsplit, int hp, int npairs, int h, int mt, int lane, const float (&m)[2],
                        const float (&l)[2], const float (&o)[8][4]) {
  const int r0 = mt * 16 + (lane >> 2), c0 = (lane & 3) * 2;
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int r = r0 + hf * 8;
    if (r < C::GL) {
      const int64_t w = ((int64_t)(b * nsplit + s) * npairs + hp) * C::BLOCK_M + h * C::GL + r;
      if ((lane & 3) == 0) {
        ws_m[w] = m[hf];
        ws_l[w] = l[hf];
      }
#pragma unroll
      for (int dn = 0; dn < 8; ++dn)
        *(float2*)(ws_acc + w * 64 + dn * 8 + c0) = make_float2(o[dn][hf * 2], o[dn][hf * 2 + 1]);
    }
  }
}

// attn_vq's partials with O in BF16 (box 5, FAST): as write_partials, O as bf16x2 pairs
template <class C>
DEV void write_partials_bf(float* __restrict__ ws_acc, float* __restrict__ ws_m, float* __restrict__ ws_l, int b, int s,
                           int nsplit, int hp, int npairs, int h, int mt, int lane, const float (&m)[2],
                           const float (&l)[2], const float (&o)[8][4]) {
  const int r0 = mt * 16 + (lane >> 2), c0 = (lane & 3) * 2;
  uint32_t* acc = (uint32_t*)ws_acc;  // [rows][64] BF16 = [rows][32] bf16x2
#pragma unroll
  for (int hf = 0; hf < 2; ++hf) {
    const int r = r0 + hf * 8;
    if (r < C::GL) {
      const int64_t w = ((int64_t)(b * nsplit + s) * npairs + hp) * C::BLOCK_M + h * C::GL + r;
      if ((lane & 3) == 0) {
        ws_m[w] = m[hf];
        ws_l[w] = l[hf];
      }
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) acc[w * 32 + dn * 4 + (c0 >> 1)] = bf2pack(o[dn][hf * 2], o[dn][hf * 2 + 1]);
    }
  }
}

DEV void quad_sum(float (&l)[2]) {
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
}

// Timeline probe (debug builds only: the source string is prefixed with #define ATTN_TRACE): thread 0 of each CTA
// stamps %globaltimer at entry (0), after the prologue (1), when tile 0 is in (2), at the loop end (3), after the
// partials (5); slot 6 = %smid. g_trace is set from the host through the module global.
#ifdef ATTN_TRACE
__device__ unsigned long long* g_trace;
#define ATTN_TRACE_AT(k)                                                                                             \
  if (threadIdx.x == 0 && g_trace) {                                                                                 \
    unsigned long long t_, sm_;                                                                                      \
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                                           \
    asm volatile("mov.u32 %0, %%smid;" : "=r"(*(unsigned*)&sm_));                                                    \
    unsigned long long* q_ = g_trace + (blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 8;         \
    q_[k] = t_;                                                                                                      \
    q_[6] = sm_ & 0xffffffffu;                                                                                       \
  }
#else
#define ATTN_TRACE_AT(k)
#endif

#define ATTN_ARGS                                                                                                   \
  const bf16_t *__restrict__ qkv, const int *__restrict__ seq_lens, const int64_t *__restrict__ cache_loc,        \
      const int *__restrict__ pt, int pts, int page, uint8_t *__restrict__ kc, uint8_t *__restrict__ vc,           \
      const float *__restrict__ ksp, const float *__restrict__ vsp, float *__restrict__ ws_acc,                    \
      float *__restrict__ ws_m, float *__restrict__ ws_l, int HQ, int HKV, float scale_base

// Verify (L = 8): two warpgroups (KV head 0, 1) that also load. Every warp issues 1/8 of each tile's rows (its 8
// tokens' K and V rows: 4 x cp.async 16 B per lane) one ring lap ahead, into the slot all eight warps released one tile
// earlier (empty[slot]), arriving on full[slot] through cp.async.mbarrier.arrive. Per tile: Q.K^T(t) is issued while
// P.V(t-1) (issued at the end of tile t-1) still runs under the mbarrier wait, refill and V conversion.
template <int ST, int MINB, bool PP = false>  // PP: the two warpgroups' softmax phases alternate (FA3 ping-pong)
__global__ void __launch_bounds__(256, MINB) attn_v(ATTN_ARGS) {
  constexpr int BN = 64;
  using C = Cfg<8, BN, ST, 8>;
  // ring | BF16 V [head][buffer][64][128 B] | E4M3 queries [head][64][64 B] (64B-swizzled) | [new keys, new values] |
  // mbarriers | the split's rows
  constexpr int OFF_VH = ST * C::TILE, OFF_Q = OFF_VH + 4 * BN * 128, OFF_NK = OFF_Q + 2 * 64 * 64;
  constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_ONES = OFF_NV + 16 * 256, OFF_BAR = OFF_ONES + 512;
  constexpr int OFF_IDX = OFF_BAR + 128;
  static_assert(16 * ST <= 128, "barrier area");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);  // 1024-aligned, still a shared pointer
  const uint32_t ring0 = su32(sm), vh0 = ring0 + OFF_VH;  // vh: BF16 V [head][buffer][64][128 B]
  uint8_t* nk = sm + OFF_NK;
  uint8_t* nvh = sm + OFF_NV;
  int* idx = (int*)(sm + OFF_IDX);
  const uint32_t full0 = ring0 + OFF_BAR, empty0 = full0 + ST * 8;
  const int nsplit = gridDim.x, hp = blockIdx.z, npairs = gridDim.z;
  // the warp index through a shuffle: ptxas then knows it is warp-uniform and keeps the wgmma descriptor math in
  // uniform registers (a vector->uniform move between wgmmas makes it serialize them)
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int64_t KVROW = (int64_t)HKV * 64;
  const int s = blockIdx.x, b = blockIdx.y, seq = seq_lens[b];
  const int chunk = ((seq + nsplit - 1) / nsplit + BN - 1) / BN * BN;
  const int start = s * chunk;
  const int n = max(0, min(start + chunk, seq) - start);
  const bool last = s == nsplit - 1;
  const int ntiles = (n + BN - 1) / BN;
  ATTN_TRACE_AT(0);
  if (tid == 0) {
    for (int i = 0; i < ST; ++i) {
      mbar_init(full0 + i * 8, 256);
      mbar_init(empty0 + i * 8, 256);  // every thread arrives once it is done reading the slot
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // the split's cache rows (entries past n are 0; their copies use source size 0, see issue)
  // (page 1: copied with cp.async, all of a thread's entries in flight at once; a plain load-store loop waited one
  // memory latency per entry and made the prologue ~5.7 us of a ~59 us CTA)
  if (page == 1) {
    const int* ptb = pt + (int64_t)b * pts + start;
    for (int i = tid; i < ntiles * BN; i += 256) cp4(su32(idx + i), ptb + i, i < n ? 4 : 0);
    cp_commit();
  } else {
    for (int i = tid; i < ntiles * BN; i += 256) {
      const int t = start + i;
      idx[i] = i >= n ? 0 : pt[(int64_t)b * pts + t / page] * page + t % page;
    }
  }
  const float ks = *ksp;
  {  // queries -> E4M3, 64B-swizzled rows for the Q.K^T wgmma (A from shared memory: no register operand)
    const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
    uint4 raw[4];  // all four of this thread's 16-B query loads in flight before any is used
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = (tid + 256 * k) >> 3, part = tid & 7, hh = row >> 6, r = row & 63;
      raw[k] = *(const uint4*)(qkv + (int64_t)(b * 8 + (r >> 3)) * ROW + ((hp * 2 + hh) * 8 + (r & 7)) * 64 + part * 8);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = (tid + 256 * k) >> 3, part = tid & 7, hh = row >> 6, r = row & 63;
      float x[8];
      bf16x8(raw[k], x);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      uint2 pk;
      pk.x = f8x2(x[0] * inv, x[1] * inv) | (f8x2(x[2] * inv, x[3] * inv) << 16);
      pk.y = f8x2(x[4] * inv, x[5] * inv) | (f8x2(x[6] * inv, x[7] * inv) << 16);
      *(uint2*)(sm + OFF_Q + hh * 64 * 64 + sw64(r, part >> 1) + (part & 1) * 8) = pk;
    }
  }
  if (last) new_tokens<8>(qkv, cache_loc, kc, vc, ks, *vsp, b, hp, HQ, HKV, nk, nvh, tid, 256);
  if (tid < 32) ((uint4*)(sm + OFF_ONES))[tid] = make_uint4(0x03800380u, 0x03800380u, 0x03800380u, 0x03800380u);
  cp_wait<0>();        // this thread's row-list copies
  fence_async_smem();  // the queries and the row-sum tile are read by wgmma (async proxy)
  __syncthreads();

  // this warp's share of a tile: tokens 8 * warp + (0..7), K and V rows; lane = (token 4i + (lane >> 3), chunk lane & 7)
  const int ch = lane & 7;
  const uint8_t* kbase = kc + hp * 128 + ch * 16;
  const uint8_t* vbase = vc + hp * 128 + ch * 16;
  const int tw0 = 8 * warp + (lane >> 3);
  const uint32_t dk0 = sw128(tw0, ch), dk1 = sw128(tw0 + 4, ch);
  const uint32_t kvrow = (uint32_t)KVROW;
  const unsigned* rowp = (const unsigned*)idx + tw0;
  // tile u into ring slot sl (32 x 32 -> 64-bit row offsets). Tokens past n copy with source size 0 (zero fill, no
  // read): their padded entry names row 0, a live cache row that another request's CTA may be writing as a new token.
  auto issue = [&](int u, int sl) {
    const uint32_t sb = ring0 + sl * C::TILE;
    const uint64_t o0 = (uint64_t)rowp[u * BN] * kvrow, o1 = (uint64_t)rowp[u * BN + 4] * kvrow;
    const int z0 = u * BN + tw0 < n ? 16 : 0, z1 = u * BN + tw0 + 4 < n ? 16 : 0;
    cp16(sb + dk0, kbase + o0, z0);
    cp16(sb + dk1, kbase + o1, z1);
    cp16(sb + BN * 128 + dk0, vbase + o0, z0);
    cp16(sb + BN * 128 + dk1, vbase + o1, z1);
    cp_arrive(full0 + sl * 8);
  };
  for (int u = 0; u < ST && u < ntiles; ++u) issue(u, u);
  ATTN_TRACE_AT(1);

  // consumers: warpgroup h = KV head, warp mt = its 16 query rows (2 tokens x 8 heads)
  const int h = warp >> 2, mt = warp & 3, wtid = tid & 127;
  const uint32_t qaddr = ring0 + OFF_Q + h * 64 * 64;
  const float scale = scale_base * ks;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, lacc[4] = {0.f, 0.f, 0.f, 0.f};  // row sums r, r, r + 8, r + 8 (P.V wgmma)
  const uint64_t dones = gdesc_ns(ring0 + OFF_ONES);
  const int tk0 = wtid >> 2, tk1 = tk0 + 32, cc = wtid & 3;
  const uint32_t vs0 = BN * 128 + sw128(tk0, h * 4 + cc), vs1 = BN * 128 + sw128(tk1, h * 4 + cc);
  const uint32_t vhh = vh0 + h * 2 * BN * 128;
  const uint32_t vd00 = sw128(tk0, 2 * cc), vd01 = sw128(tk0, 2 * cc + 1), vd10 = sw128(tk1, 2 * cc),
                 vd11 = sw128(tk1, 2 * cc + 1);
  const uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vdesc = gdesc(vhh, 16, 1024);
  const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
  // Per tile: Q.K^T(t) is issued; P.V(t-1), issued at the end of the previous tile, is still running under this
  // tile's mbarrier wait, refill and V conversion; one wait then retires both. No wgmma input (scores, O, P, Q
  // fragments, descriptors) is written while a wgmma batch is in flight, which keeps ptxas from serializing them.
  uint32_t pa[4][4];
  if (PP && h == 1) named_arrive(3, 256);  // warpgroup 0 takes the first softmax turn
  int slot = 0;
  uint32_t phase = 0;  // = (t / ST) & 1
  for (int t = 0; t < ntiles; ++t) {
    const uint64_t kd0 = kdesc + (uint64_t)(slot * (C::TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vd0 = vdesc + (uint64_t)((t & 1) * (BN * 128 >> 4)), vd1 = vd0 + (2048 >> 4),
                   vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);
    mbar_wait(full0 + slot * 8, phase);
    if (t == 0) ATTN_TRACE_AT(2);
    fence_async_smem();
    float sc[8][4];
    wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
    if (t >= 1 && t + ST - 1 < ntiles) {  // refill the slot every warp released during tile t - 1
      const int ps = slot == 0 ? ST - 1 : slot - 1;
      mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
      issue(t + ST - 1, ps);
    }
    {
      const uint32_t sb = ring0 + slot * C::TILE, vb = vhh + (t & 1) * BN * 128;
      uint4 lo, hi;
      f8x16_to_h16(lds128(sb + vs0), lo, hi);
      sts128(vb + vd00, lo);
      sts128(vb + vd01, hi);
      f8x16_to_h16(lds128(sb + vs1), lo, hi);
      sts128(vb + vd10, lo);
      sts128(vb + vd11, hi);
    }
    fence_async_smem();
    wg_wait<0>();  // Q.K^T(t) and P.V(t-1) done
    reg_fence(sc);
    reg_fence(o);
    reg_fence(lacc);
    reg_fence(pa);
    // every thread releases the slot itself (a lane-0 arrive after __syncwarp is ordered by the warp barrier, but
    // compute-sanitizer 2025.3 racecheck flags the other lanes' reads against the refill as WAR hazards)
    mbar_arrive(empty0 + slot * 8);
    const int nv = n - t * BN;
    if (nv < BN) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    }
    if (PP) named_bar(3 + h, 256);  // our softmax turn
    softmax_lazy<8, 4>(sc, scale, m, lacc, o, pa);
    if (PP) named_arrive(3 + (h ^ 1), 256);  // the other warpgroup's turn
    named_bar(1 + h, 128);  // the head's BF16 V for tile t is complete (and P.V(t-1) done in every warp)
    wg_pv_l_batch(o, lacc, pa, vd0, vd1, vd2, vd3, dones);
    if (++slot == ST) {
      slot = 0;
      phase ^= 1;
    }
  }
  ATTN_TRACE_AT(3);
  wg_wait<0>();
  reg_fence(o);
  reg_fence(lacc);
  reg_fence(pa);  // wgmma operands stay allocated until the last batch reading them has retired
  // full row sums -> one thread per quad, so the new-token tile's per-thread partials and quad_sum add up
  float l[2] = {(lane & 3) == 0 ? lacc[0] : 0.f, (lane & 3) == 0 ? lacc[2] : 0.f};
  if (last) {  // mma.sync fragments of this warp's 16 query rows for the new-token tile
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    tile_step<C, 16, false, 2>(nk, nullptr, nvh, 0, 8, h, mt, lane, 0, qa, scale, m, l, o);
  }
  quad_sum(l);
  write_partials<C>(ws_acc, ws_m, ws_l, b, s, nsplit, hp, npairs, h, mt, lane, m, l, o);
  ATTN_TRACE_AT(5);
}


// Verify (L = 8) with FA3-style roles at 2 CTAs/SM (MS-A1): warpgroups 0, 1 consume (KV head 0, 1: Q.K^T wgmma,
// softmax, P.V wgmma); warpgroup 2 produces (every cp.async gather and refill of the ring, and the FP8 -> BF16 V
// conversion). setmaxnreg moves registers from the producer to the consumers: 80 each at launch (two CTAs fit an SM),
// then 32 / 104 (128 x 48 freed = 256 x 24 taken). Barriers: per ring slot, landed (the producer's copies, count 128)
// and empty (consumers done with its keys and the producer with its raw V: count 256 + 128, so no producer warp refills
// a slot another producer warp is still converting); per BF16 V buffer, vready (converted, count 128) and vfree
// (consumers' P.V done with it, count 256). KNOB (timing only): 1 = consumers only wait and release (the producer's
// gather + convert rate), 2 = the producer only arrives (no loads, no conversion: the consumers' rate). RETIRE: each
// P.V is retired before the next Q.K^T is issued (P and the next scores are never live together: at 104 registers
// ptxas otherwise overlaps them and serializes the wgmmas, C7515). PP: the consumers' softmax phases alternate (FA3
// ping-pong, named barriers 1 and 2), so one warpgroup's wgmmas run under the other's softmax.
template <int ST, int KNOB, bool RETIRE = false, bool PP = false>
__global__ void __launch_bounds__(384, 2) attn_vp(ATTN_ARGS) {
  constexpr int BN = 64, PREG = 32, CREG = 104;
  using C = Cfg<8, BN, ST, 8>;
  // as attn_v: ring | BF16 V [head][buffer][64][128 B] | E4M3 queries | [new keys, new values] | ones | mbarriers | rows
  constexpr int OFF_VH = ST * C::TILE, OFF_Q = OFF_VH + 4 * BN * 128, OFF_NK = OFF_Q + 2 * 64 * 64;
  constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_ONES = OFF_NV + 16 * 256, OFF_BAR = OFF_ONES + 512;
  constexpr int OFF_IDX = OFF_BAR + 128;
  static_assert(8 * (2 * ST + 4) <= 128, "barrier area");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);  // 1024-aligned, still a shared pointer
  const uint32_t ring0 = su32(sm), vh0 = ring0 + OFF_VH;
  uint8_t* nk = sm + OFF_NK;
  uint8_t* nvh = sm + OFF_NV;
  int* idx = (int*)(sm + OFF_IDX);
  const uint32_t landed0 = ring0 + OFF_BAR, empty0 = landed0 + ST * 8, vready0 = empty0 + ST * 8, vfree0 = vready0 + 16;
  const int nsplit = gridDim.x, hp = blockIdx.z, npairs = gridDim.z;
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int64_t KVROW = (int64_t)HKV * 64;
  const int s = blockIdx.x, b = blockIdx.y, seq = seq_lens[b];
  const int chunk = ((seq + nsplit - 1) / nsplit + BN - 1) / BN * BN;
  const int start = s * chunk;
  const int n = max(0, min(start + chunk, seq) - start);
  const bool last = s == nsplit - 1;
  const int ntiles = (n + BN - 1) / BN;
  if (tid == 0) {
    for (int i = 0; i < ST; ++i) {
      mbar_init(landed0 + i * 8, 128);
      mbar_init(empty0 + i * 8, 384);
    }
    for (int i = 0; i < 2; ++i) {
      mbar_init(vready0 + i * 8, 128);
      mbar_init(vfree0 + i * 8, 256);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // the split's cache rows (entries past n are 0; their copies use source size 0)
  if (page == 1) {
    const int* ptb = pt + (int64_t)b * pts + start;
    for (int i = tid; i < ntiles * BN; i += 384) cp4(su32(idx + i), ptb + i, i < n ? 4 : 0);
    cp_commit();
  } else {
    for (int i = tid; i < ntiles * BN; i += 384) {
      const int t = start + i;
      idx[i] = i >= n ? 0 : pt[(int64_t)b * pts + t / page] * page + t % page;
    }
  }
  const float ks = *ksp;
  if (warp < 8) {  // queries -> E4M3, 64B-swizzled (as attn_v); the new keys/values; the row-sum tile
    const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
    uint4 raw[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = (tid + 256 * k) >> 3, part = tid & 7, hh = row >> 6, r = row & 63;
      raw[k] = *(const uint4*)(qkv + (int64_t)(b * 8 + (r >> 3)) * ROW + ((hp * 2 + hh) * 8 + (r & 7)) * 64 + part * 8);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = (tid + 256 * k) >> 3, part = tid & 7, hh = row >> 6, r = row & 63;
      float x[8];
      bf16x8(raw[k], x);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      uint2 pk;
      pk.x = f8x2(x[0] * inv, x[1] * inv) | (f8x2(x[2] * inv, x[3] * inv) << 16);
      pk.y = f8x2(x[4] * inv, x[5] * inv) | (f8x2(x[6] * inv, x[7] * inv) << 16);
      *(uint2*)(sm + OFF_Q + hh * 64 * 64 + sw64(r, part >> 1) + (part & 1) * 8) = pk;
    }
    if (last) new_tokens<8>(qkv, cache_loc, kc, vc, ks, *vsp, b, hp, HQ, HKV, nk, nvh, tid, 256);
    if (tid < 32) ((uint4*)(sm + OFF_ONES))[tid] = make_uint4(0x03800380u, 0x03800380u, 0x03800380u, 0x03800380u);
  }
  cp_wait<0>();        // this thread's row-list copies
  fence_async_smem();  // the queries and the row-sum tile are read by wgmma (async proxy)
  __syncthreads();

  if (warp >= 8) {  // producer: tokens tw + 16 i (i < 4) of each tile, 16-B chunk ch of their K and V rows
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREG));
    const int ptid = tid - 256, ch = ptid & 7, tw = ptid >> 3;
    const uint8_t* kb = kc + hp * 128 + ch * 16;
    const uint8_t* vb = vc + hp * 128 + ch * 16;
    const uint32_t kvrow = (uint32_t)KVROW;
    auto issue = [&](int u, int sl) {  // tile u into slot sl; tokens past n copy with source size 0 (zero fill)
      const uint32_t sb = ring0 + sl * C::TILE;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tok = tw + 16 * i, j = u * BN + tok;
        const uint64_t off = (uint64_t)(uint32_t)idx[j] * kvrow;
        const int z = j < n ? 16 : 0;
        if (KNOB != 2) {
          cp16(sb + sw128(tok, ch), kb + off, z);
          cp16(sb + BN * 128 + sw128(tok, ch), vb + off, z);
        }
      }
      cp_arrive(landed0 + sl * 8);
    };
    for (int u = 0; u < ST && u < ntiles; ++u) issue(u, u);
    const int tk = ptid >> 2, cc = ptid & 3;  // conversion: tokens tk, tk + 32 of both heads, 16-B chunk cc
    int slot = 0;
    uint32_t phase = 0;  // = (t / ST) & 1
    for (int t = 0; t < ntiles; ++t) {
      if (t >= 1 && t + ST - 1 < ntiles) {  // refill the previous tile's slot: its keys read, its V converted
        const int ps = slot == 0 ? ST - 1 : slot - 1;
        mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
        issue(t + ST - 1, ps);
      }
      mbar_wait(landed0 + slot * 8, phase);
      if (t >= 2) mbar_wait(vfree0 + (t & 1) * 8, ((t >> 1) - 1) & 1);  // P.V(t - 2) done with this buffer
      const uint32_t sb = ring0 + slot * C::TILE + BN * 128, vb2 = vh0 + (t & 1) * BN * 128;
#pragma unroll
      for (int k = 0; k < (KNOB == 2 ? 0 : 4); ++k) {
        const int hh = k >> 1, tok = tk + 32 * (k & 1);
        uint4 lo, hi;
        f8x16_to_h16(lds128(sb + sw128(tok, hh * 4 + cc)), lo, hi);
        sts128(vb2 + hh * 2 * BN * 128 + sw128(tok, 2 * cc), lo);
        sts128(vb2 + hh * 2 * BN * 128 + sw128(tok, 2 * cc + 1), hi);
      }
      fence_async_smem();  // BF16 V is read by the consumers' P.V wgmma (async proxy)
      mbar_arrive(vready0 + (t & 1) * 8);
      mbar_arrive(empty0 + slot * 8);  // this thread is done reading the slot's raw V
      if (++slot == ST) {
        slot = 0;
        phase ^= 1;
      }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CREG));
  // consumers: warpgroup h = KV head, warp mt = its 16 query rows (2 tokens x 8 heads)
  const int h = warp >> 2, mt = warp & 3;
  const uint32_t qaddr = ring0 + OFF_Q + h * 64 * 64;
  const float scale = scale_base * ks;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, lacc[4] = {0.f, 0.f, 0.f, 0.f};  // row sums r, r, r + 8, r + 8 (P.V wgmma)
  const uint64_t dones = gdesc_ns(ring0 + OFF_ONES);
  const uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vdesc = gdesc(vh0 + h * 2 * BN * 128, 16, 1024);
  const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
  uint32_t pa[4][4];
  if (PP && h == 1) named_arrive(1, 256);  // warpgroup 0 takes the first softmax turn
  int slot = 0;
  uint32_t phase = 0;  // = (t / ST) & 1
  for (int t = 0; t < ntiles; ++t) {
    if constexpr (KNOB == 1) {
      mbar_wait(landed0 + slot * 8, phase);
      mbar_arrive(empty0 + slot * 8);
      mbar_wait(vready0 + (t & 1) * 8, (t >> 1) & 1);
      mbar_arrive(vfree0 + (t & 1) * 8);
    } else {
      const uint64_t kd0 = kdesc + (uint64_t)(slot * (C::TILE >> 4)), kd1 = kd0 + 2;
      const uint64_t vd0 = vdesc + (uint64_t)((t & 1) * (BN * 128 >> 4)), vd1 = vd0 + (2048 >> 4),
                     vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);
      mbar_wait(landed0 + slot * 8, phase);
      fence_async_smem();
      float sc[8][4];
      wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
      wg_wait<0>();  // Q.K^T(t) and P.V(t-1) done
      reg_fence(sc);
      reg_fence(o);
      reg_fence(lacc);
      reg_fence(pa);
      mbar_arrive(empty0 + slot * 8);                                   // this thread is done with the slot's keys
      if (!RETIRE && t >= 1) mbar_arrive(vfree0 + ((t - 1) & 1) * 8);  // ... and with P.V(t-1)'s V buffer
      const int nv = n - t * BN;
      if (nv < BN) {
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
          for (int e = 0; e < 4; ++e)
            if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
      }
      if (PP) named_bar(1 + h, 256);  // our softmax turn
      softmax_lazy<8, 4>(sc, scale, m, lacc, o, pa);
      if (PP) named_arrive(1 + (h ^ 1), 256);  // the other warpgroup's turn
      mbar_wait(vready0 + (t & 1) * 8, (t >> 1) & 1);
      wg_pv_l_batch(o, lacc, pa, vd0, vd1, vd2, vd3, dones);
      if constexpr (RETIRE) {
        wg_wait<0>();
        reg_fence(o);
        reg_fence(lacc);
        reg_fence(pa);
        mbar_arrive(vfree0 + (t & 1) * 8);
      }
    }
    if (++slot == ST) {
      slot = 0;
      phase ^= 1;
    }
  }
  wg_wait<0>();
  reg_fence(o);
  reg_fence(lacc);
  reg_fence(pa);
  float l[2] = {(lane & 3) == 0 ? lacc[0] : 0.f, (lane & 3) == 0 ? lacc[2] : 0.f};
  if (last) {  // mma.sync fragments of this warp's 16 query rows for the new-token tile
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    tile_step<C, 16, false, 2>(nk, nullptr, nvh, 0, 8, h, mt, lane, 0, qa, scale, m, l, o);
  }
  quad_sum(l);
  write_partials<C>(ws_acc, ws_m, ws_l, b, s, nsplit, hp, npairs, h, mt, lane, m, l, o);
}


#ifndef F16QK_MODE
#define F16QK_MODE 0
#endif
#if F16QK_MODE
// claude-f16qk-h F16QK: S[64x64] = Q K^T in E4M3 with FP16 accumulation (two k32 steps, both from shared memory); d[nt][0] = row r,
// columns 8 nt + 2 c, + 1 (low, high half), d[nt][1] = row r + 8 (the FP32 layout's element pairs, packed)
DEV void wg_qk16_batch_ss(uint32_t (&d)[8][2], uint64_t da0, uint64_t da1, uint64_t db0, uint64_t db1) {
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, %20, 0;\nsetp.eq.b32 p1, %20, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %18, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %17, %19, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]),
                 "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]),
                 "+r"(d[7][0]), "+r"(d[7][1])
               : "l"(da0), "l"(da1), "l"(db0), "l"(db1), "r"(0)
               : "memory");
}
DEV void reg_fence16(uint32_t (&r)[8][2]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) asm volatile("" : "+r"(r[i][0]), "+r"(r[i][1])::"memory");
}
DEV uint32_t h2max(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DEV float h2top(uint32_t a) {  // the larger half, as FP32 (exact)
  float f;
  asm("{\n.reg .b16 l, h, m;\nmov.b32 {l, h}, %1;\nmax.f16 m, l, h;\ncvt.f32.f16 %0, m;\n}" : "=f"(f) : "r"(a));
  return f;
}
DEV uint32_t h2bcast(float x) {  // x rounded to FP16 in both halves
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(x));
  return r;
}
DEV float f16r(float x) {  // x rounded to FP16, back in FP32 (exact)
  float r;
  asm("{\n.reg .b16 h;\ncvt.rn.f16.f32 h, %1;\ncvt.f32.f16 %0, h;\n}" : "=f"(r) : "f"(x));
  return r;
}
DEV uint32_t h2exp(uint32_t s, uint32_t sc2, uint32_t nmu2) {  // 2^(s scale - mu) per half
  uint32_t x, r;
  asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(x) : "r"(s), "r"(sc2), "r"(nmu2));
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
DEV uint32_t e4m3x4_h(uint32_t lo, uint32_t hi) {  // two f16x2 -> four E4M3 bytes (lo's low half lowest)
  uint32_t r;
  asm("{\n.reg .b16 a, b;\ncvt.rn.satfinite.e4m3x2.f16x2 a, %1;\ncvt.rn.satfinite.e4m3x2.f16x2 b, %2;\nmov.b32 %0, {a, b};\n}"
      : "=r"(r) : "r"(lo), "r"(hi));
  return r;
}
DEV uint32_t h2neg_inf(uint32_t v, bool lo, bool hi) {  // masked halves -> -inf
  if (lo) v = (v & 0xffff0000u) | 0x0000fc00u;
  if (hi) v = (v & 0x0000ffffu) | 0xfc000000u;
  return v;
}
// softmax_lazy<8, 4> + pack_p8 on f16x2 scores (attn_vq's L3 1 loop text otherwise): the vote and rescale stay FP32; when a row max
// moves, its reference g is rounded so that mu = g - P8_SHIFT is an exact FP16 (m = g, th = g + LAZY8)
DEV void f16qk_softmax(uint32_t (&s)[8][2], float scale, uint32_t sc2, float (&m)[2], float (&th)[2], uint32_t (&nmu2)[2],
                       float (&lacc)[4], float (&o)[8][4], uint32_t (&pa)[2][4]) {
  float r[2];
#pragma unroll
  for (int e = 0; e < 2; ++e)
    r[e] = h2top(h2max(h2max(h2max(s[0][e], s[1][e]), h2max(s[2][e], s[3][e])), h2max(h2max(s[4][e], s[5][e]), h2max(s[6][e], s[7][e]))));
  if (__any_sync(0xffffffffu, r[0] * scale > th[0] || r[1] * scale > th[1])) {
#pragma unroll
    for (int e = 0; e < 2; ++e) {
      r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
      r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
    }
    const float mn0 = fmaxf(m[0], r[0] * scale), mn1 = fmaxf(m[1], r[1] * scale);
    const float g0 = mn0 == NEG_INF ? 0.f : f16r(mn0 - P8_SHIFT) + P8_SHIFT;
    const float g1 = mn1 == NEG_INF ? 0.f : f16r(mn1 - P8_SHIFT) + P8_SHIFT;
    const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
    m[0] = mn0 == NEG_INF ? NEG_INF : g0;
    m[1] = mn1 == NEG_INF ? NEG_INF : g1;
    th[0] = m[0] + LAZY8;
    th[1] = m[1] + LAZY8;
    nmu2[0] = h2bcast(P8_SHIFT - g0);
    nmu2[1] = h2bcast(P8_SHIFT - g1);
    lacc[0] *= a0;
    lacc[1] *= a0;
    lacc[2] *= a1;
    lacc[3] *= a1;
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      o[dn][0] *= a0;
      o[dn][1] *= a0;
      o[dn][2] *= a1;
      o[dn][3] *= a1;
    }
  }
  uint32_t p[8][2];
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int e = 0; e < 2; ++e) p[nt][e] = h2exp(s[nt][e], sc2, nmu2[e]);
#pragma unroll
  for (int kc = 0; kc < 2; ++kc) {
    pa[kc][0] = e4m3x4_h(p[4 * kc][0], p[4 * kc + 1][0]);
    pa[kc][1] = e4m3x4_h(p[4 * kc][1], p[4 * kc + 1][1]);
    pa[kc][2] = e4m3x4_h(p[4 * kc + 2][0], p[4 * kc + 3][0]);
    pa[kc][3] = e4m3x4_h(p[4 * kc + 2][1], p[4 * kc + 3][1]);
  }
}
DEV void f16qk_mask(uint32_t (&s)[8][2], int nv, int lane) {
#pragma unroll
  for (int nt = 0; nt < 8; ++nt) {
    const int c = nt * 8 + (lane & 3) * 2;
    s[nt][0] = h2neg_inf(s[nt][0], c >= nv, c + 1 >= nv);
    s[nt][1] = h2neg_inf(s[nt][1], c >= nv, c + 1 >= nv);
  }
}
#endif
// Verify with FA3-style roles and the BF16 V converted in place (attn_vp with a deeper ring): once the consumers have
// read a tile's keys, the producer writes the tile's BF16 V over its own ring slot (head 0 over the keys, head 1 over
// the raw V), so the slot carries the tile from gather to P.V with no separate BF16 V buffers: S slots of 16 KB give
// S - 1 tiles of gather lookahead (attn_vp: 2). Per slot: landed (the producer's copies, count 128), kfree (consumers'
// Q.K^T done, 256), vready (BF16 V written, 128), empty (consumers' P.V done, 256).
template <int S, bool SCHED = false, bool RCH = false, int PG = 0, int FD = 0, int FL = 0, int L3 = 0>  // ft-attn-tab VQ-SKEW: FL; hd-attn FRESHDISC: FD; web-attn PG64 (ATT-T84): PG 0 = runtime page  // box 1: SCHED = one-wave schedule (mk_vqsch.py), RCH = row chunks (mk_vqrc.py)
__global__ void __launch_bounds__(384, 2) attn_vq(ATTN_ARGS) {
  int vko_ = 0;  // ft-attn-b1prep LOT16 (mk_lot16.py): VKO's twin text at S == 4 only (a schedule lottery; never taken)
  if constexpr (S == 4) {
    vko_ = HQ >> 16;
    HQ &= 0xffff;
  }
  constexpr int BN = 64, PREG = RCH ? 48 : 48, CREG = RCH ? 96 : 96;  // box 7 (mk_spill.py vqr40); box 5 mk_vqsp
  using C = Cfg<8, BN, S, 8>;
  // ring [S][keys -> V^T E4M3 head 0 | head 1 | raw V] | E4M3 queries | [new keys, new values] | ones | mbarriers | rows
  constexpr int OFF_Q = S * C::TILE, OFF_NK = OFF_Q + 2 * 64 * 64, OFF_NV = OFF_NK + 16 * 128;
  constexpr int OFF_ONES = OFF_NV + 16 * 256, OFF_BAR = OFF_ONES + 512, OFF_IDX = OFF_BAR + 256;
  static_assert(5 * 8 * S <= 256, "barrier area");  // box 8 kready: 5 barriers per slot
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);  // 1024-aligned, still a shared pointer
  const uint32_t ring0 = su32(sm);
  uint8_t* nk = sm + OFF_NK;
  uint8_t* nvh = sm + OFF_NV;
  int* idx = (int*)(sm + OFF_IDX);
  const uint32_t landed0 = ring0 + OFF_BAR, kfree0 = landed0 + S * 8, vready0 = kfree0 + S * 8, empty0 = vready0 + S * 8;
  const uint32_t kready0 = empty0 + S * 8;  // box 8 kready: the tile's K / V landed AND proxy-fenced by their writers
  // box 1 (mk_vqsch.py): one-wave static schedule (see the generator's notes); today's mapping otherwise.
  // Every warp computes it from seq_lens (lane = unit, units <= 32): f*_u in FP32, an inclusive warp scan, cumulative
  // rounding (identical in every thread; no 64-bit division: its subroutine call made ptxas spill the producer loop).
  // box 1 (mk_vqrw8.py): fast:slow weight; 130 on the one-wave grids with < 16 splits (B32 L8 witness)
  const int rw1_ = (int)gridDim.x < 16 ? VQ_RW1_LO : VQ_RW1;
  int unit_ = blockIdx.y + gridDim.y * blockIdx.z, s_ = blockIdx.x, fr_ = -1;
  if constexpr (SCHED) {
    const int units = gridDim.y * gridDim.z, ncta = gridDim.x * units, ln = threadIdx.x & 31, ns = gridDim.x;
    const int lin = blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z);
    if (ncta > VQ_NSM && ncta <= 2 * VQ_NSM && units <= 32) {
      const int tu = ln < units ? (seq_lens[ln % gridDim.y] + 63) / 64 : 0;
      int T = tu;
#pragma unroll
      for (int o = 16; o; o >>= 1) T += __shfl_xor_sync(0xffffffffu, T, o);
      float rT;
      asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(rT) : "f"((float)T));
      const float W = (float)(VQ_NSM * rw1_ + (ncta - VQ_NSM) * VQ_RW2);
      // f*_u = (W t_u / T - ns RW2) / (RW1 - RW2): this unit's share of the fast CTAs
      float c = ln < units ? (W * (float)tu * rT - (float)(ns * VQ_RW2)) * (1.f / (float)(rw1_ - VQ_RW2)) : 0.f;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {  // inclusive scan: c = sum over units <= ln
        const float y = __shfl_up_sync(0xffffffffu, c, o);
        if (ln >= o) c += y;
      }
      const bool okc = T > 0 && c > -0.5f && c < 4096.f;
      const int fn = okc ? (int)floorf(c + 0.5f) : 0;  // fast CTAs of units <= ln (cumulative rounding)
      const int fu = __shfl_up_sync(0xffffffffu, fn, 1), fp = ln ? fu : 0, f = fn - fp;
      const int sp = ln * ns - fp, sn = (ln + 1) * ns - fn;  // slow CTAs before / through unit ln
      const bool okl = ln >= units || (okc && f >= 0 && f <= ns && (f < ns || (ns & 1) == 0));
      const bool mine = ln < units && (lin < VQ_NSM ? lin >= fp && lin < fn : lin - VQ_NSM >= sp && lin - VQ_NSM < sn);
      const unsigned okm = __ballot_sync(0xffffffffu, okl), mm = __ballot_sync(0xffffffffu, mine);
      const int ftot = __shfl_sync(0xffffffffu, fn, units - 1);
      if (okm == 0xffffffffu && ftot == VQ_NSM && __popc(mm) == 1) {
        const int w = __ffs(mm) - 1;
        const int fw = __shfl_sync(0xffffffffu, f, w), fpw = __shfl_sync(0xffffffffu, fp, w);
        const int spw = __shfl_sync(0xffffffffu, sp, w);
        // member j (fast: j < f) -> position: fast pairs alternate from both ends, an odd fast member takes the
        // centre-left position c = ns / 2 - 1, slow members fill the rest of the middle
        const int j = lin < VQ_NSM ? lin - fpw : fw + (lin - VQ_NSM - spw), hf = fw >> 1, od = fw & 1, cl = (ns >> 1) - 1;
        unit_ = w;
        if (j < 2 * hf) s_ = (j & 1) ? ns - 1 - (j >> 1) : (j >> 1);
        else if (j < fw) s_ = cl;
        else s_ = hf + (j - fw) + (od && hf + (j - fw) >= cl ? 1 : 0);
        fr_ = fw;
      }
    }
  }
  const int nsplit = gridDim.x, npairs = gridDim.z;
  int hp = SCHED ? unit_ / (int)gridDim.y : (int)blockIdx.z;
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int64_t KVROW = (int64_t)HKV * 64;
  int s = SCHED ? s_ : (int)blockIdx.x, b = SCHED ? unit_ % (int)gridDim.y : (int)blockIdx.y;
  const int seq = seq_lens[b];
  int start, n;
  if (!SCHED || fr_ < 0) {  // today's equal splits
    const int chunk = ((seq + nsplit - 1) / nsplit + BN - 1) / BN * BN;
    start = s * chunk;
    n = max(0, min(start + chunk, seq) - start);
  } else {  // the unit's tiles split VQ_RW1 (fast positions: the first and last fr_ / 2, the centre-left if fr_ is odd) : VQ_RW2
    const int ntl = (seq + BN - 1) / BN, hf = fr_ >> 1, cl = (nsplit >> 1) - 1;
    auto wpre = [&](int k) {  // weight of positions < k (int32: ntl * wt < 2^31)
      return (min(k, hf) + max(0, k - (nsplit - hf))) * rw1_ + max(0, min(k, nsplit - hf) - hf) * VQ_RW2 +
             ((fr_ & 1) && k > cl ? rw1_ - VQ_RW2 : 0);
    };
    const int wt = wpre(nsplit);
    start = (ntl * wpre(s) + wt / 2) / wt * BN;
    n = max(0, min((ntl * wpre(s + 1) + wt / 2) / wt * BN, seq) - start);
    if constexpr (FD > 0) {  // hd-attn FRESHDISC: FD of the fresh split's (s0) cached tiles move to FD fast positions, one each
      // receiver j = the fast position of fast index (2 j + 1) fr_ / (2 FD); a boundary k moves by the receivers before it, minus FD
      // past s0. Applied (unit-wide) when s0 is slow, fr_ >= FD, s0 keeps >= FD tiles (ntl RW2 >= (FD + 1) wt) and, without row
      // chunks, a receiver's tiles (<= ntl rw1_ / wt + 2) fit the row list this launch allocated
      const int s0 = nsplit >> 1;
      bool fit = true;  // RCH instances stream the row list in chunks
      if constexpr (!RCH) {
        uint32_t dyn;
        asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
        fit = ntl * rw1_ + 2 * wt <= ((int)(dyn - 1024u - OFF_IDX) / 4) / BN * wt;
      }
      if (fit && fr_ >= FD && hf < nsplit - s0 && ntl * VQ_RW2 >= (FD + 1) * wt) {
        auto mv = [&](int k) {  // tiles boundary k moves
          const int f = min(k, hf) + max(0, k - (nsplit - hf)) + ((fr_ & 1) && k > cl ? 1 : 0);  // fast positions < k
          int e = k > s0 ? -FD : 0;
#pragma unroll
          for (int j = 0; j < FD; ++j) e += f > (2 * j + 1) * fr_ / (2 * FD) ? 1 : 0;
          return e;
        };
        const int e0 = mv(s);
        start += e0 * BN;
        n = max(0, min((ntl * wpre(s + 1) + wt / 2) / wt * BN + mv(s + 1) * BN, seq) - start);
      }
    }
  }
  bool last = s == (SCHED ? nsplit / 2 : nsplit - 1);
  const int ntiles = (n + BN - 1) / BN;
  static_assert(5 * 8 * S <= 224, "barrier area (box 8 kready: 5 per slot): box 1's row-half mbarriers at OFF_BAR + 224, schedule stash at + 240");
  if (tid == 0) {
    if constexpr (SCHED) *(int4*)(sm + OFF_BAR + 240) = make_int4(b, s, hp, 0);  // box 1 (mk_vqsch.py)
    for (int i = 0; i < S; ++i) {
      mbar_init(landed0 + i * 8, 64);  // box 5 mk_vqsp: 64 gather threads
      mbar_init(kfree0 + i * 8, 256);
      mbar_init(vready0 + i * 8, 64);  // box 5 mk_vqsp: 64 transpose threads
      mbar_init(empty0 + i * 8, 256);
      mbar_init(kready0 + i * 8, 64);  // box 8 kready3: the 64 transpose threads
    }
    if constexpr (RCH) {
      mbar_init(ring0 + OFF_BAR + 224, 64);  // box 5 mk_vqsp: row chunks come from the 64 gather threads
      mbar_init(ring0 + OFF_BAR + 232, 64);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // box 1 (mk_vqrc.py): with RCH the row list holds rcap rows (2 halves of rh); the prologue loads chunks 0, 1
  int rcap = ntiles * BN;
  if constexpr (RCH) {
    uint32_t dyn;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dyn));
    rcap = min(rcap, ((int)(dyn - 1024u - OFF_IDX) / 4) & ~127);
  }
  // the split's cache rows (entries past n are 0; their copies use source size 0)
  if ((PG ? PG : page) == 1) {
    const int* ptb = pt + (int64_t)b * pts + start;
    for (int i = tid; i < rcap; i += 384) cp4(su32(idx + i), ptb + i, i < n ? 4 : 0);
    cp_commit();
  } else {
    for (int i = tid; i < rcap; i += 384) {
      const int t = start + i;
      idx[i] = i >= n ? 0 : pt[(int64_t)b * pts + t / (PG ? PG : page)] * (PG ? PG : page) + t % (PG ? PG : page);
    }
  }
  const float ks = *ksp;
  if (warp < 8) {  // queries -> E4M3, 64B-swizzled (as attn_v); the new keys/values; the row-sum tile
    const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
    uint4 raw[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = (tid + 256 * k) >> 3, part = tid & 7, hh = row >> 6, r = row & 63;
      raw[k] = *(const uint4*)(qkv + (int64_t)(b * 8 + (r >> 3)) * ROW + ((hp * 2 + hh) * 8 + (r & 7)) * 64 + part * 8);
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int row = (tid + 256 * k) >> 3, part = tid & 7, hh = row >> 6, r = row & 63;
      float x[8];
      bf16x8(raw[k], x);
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
      uint2 pk;
      pk.x = f8x2(x[0] * inv, x[1] * inv) | (f8x2(x[2] * inv, x[3] * inv) << 16);
      pk.y = f8x2(x[4] * inv, x[5] * inv) | (f8x2(x[6] * inv, x[7] * inv) << 16);
      *(uint2*)(sm + OFF_Q + hh * 64 * 64 + sw64(r, part >> 1) + (part & 1) * 8) = pk;
    }
    if (last) new_tokens<8>(qkv, cache_loc, kc, vc, ks, *vsp, b, hp, HQ, HKV, nk, nvh, tid, 256);
    if (tid < 32) ((uint4*)(sm + OFF_ONES))[tid] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  }
  cp_wait<0>();        // this thread's row-list copies
  fence_async_smem();  // the queries and the row-sum tile are read by wgmma (async proxy)
  __syncthreads();

  if (warp >= 8) {  // producer, split (box 5 mk_vqsp): warps 8-9 gather, warps 10-11 transpose V
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(PREG));
    // ft-attn-tab VQ-SKEW (FL 1): the second-wave CTAs (linear id >= VQ_NSM) swap the producer roles (gather on warps
    // 10-11, transpose on 8-9), so the two CTAs an SM holds keep their gather warps on different sub-partitions
    unsigned cx_, cy_, cz_, nx_, ny_;  // ft-attn-tab VQ-SKEW v3: read here, so nothing new is live across the role branch
    asm volatile("mov.u32 %0, %%ctaid.x;" : "=r"(cx_)); asm volatile("mov.u32 %0, %%ctaid.y;" : "=r"(cy_));
    asm volatile("mov.u32 %0, %%ctaid.z;" : "=r"(cz_)); asm volatile("mov.u32 %0, %%nctaid.x;" : "=r"(nx_));
    asm volatile("mov.u32 %0, %%nctaid.y;" : "=r"(ny_));
    const int ptid = (tid - 256) ^ (FL && (int)(cx_ + nx_ * (cy_ + ny_ * cz_)) >= VQ_NSM ? 64 : 0);
    if (ptid < 64) {  // gather: tokens tw + 8 i (i < 8) of each tile, 16-B chunk ch of their K and V rows
      const int ch = ptid & 7, tw = ptid >> 3;
      const uint8_t* kb = kc + hp * 128 + ch * 16;
      const uint8_t* vb = vc + hp * 128 + ch * 16;
      const uint32_t kvrow = (uint32_t)KVROW;
      int roff = 0, rnext = RCH ? rcap / 2 : 0;  // box 1 (mk_vqrc.py): idx[j - roff] holds token j's row
      const int rh = rcap / 2;
      const uint32_t rowbar0 = ring0 + OFF_BAR + 224;
      const uint32_t dsto = tw * 128 + ((ch ^ tw) << 4);  // sw128(tw + 8 i, ch) = dsto + 1024 i (tw < 8)
      auto issue = [&](int u, int sl) {  // tile u into slot sl; tokens past n copy with source size 0 (zero fill)
        const uint32_t sb = ring0 + sl * C::TILE + dsto;
        const int j0 = u * BN + tw;
        const int* ip = idx + (j0 - roff);
#pragma unroll 1
        for (int i0 = 0; i0 < 8; i0 += 4) {  // 4 tokens per pass: bounded live registers at the producer's budget
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int ii = i0 + i;
            const uint64_t off = (uint64_t)(uint32_t)ip[8 * ii] * kvrow;
            const int z = j0 + 8 * ii < n ? 16 : 0;
            cp16(sb + ii * 1024, kb + off, z);
            cp16(sb + BN * 128 + ii * 1024, vb + off, z);
          }
        }
        cp_arrive(landed0 + sl * 8);
      };
      for (int u = 0; u < S && u < ntiles; ++u) issue(u, u);
      int ps = 0;
      uint32_t pph = 0;  // slot and empty-barrier parity of tile t - 1
      for (int t = 1; t + S - 1 < ntiles; ++t) {  // refill tile t - 1's slot with tile t + S - 1 once P.V(t - 1) is done
        mbar_wait(empty0 + ps * 8, pph);
        // box 1 (mk_vqrc.py): row chunks. Chunk k = split tokens [k rh, (k + 1) rh) sits in half k & 1 of idx; at
        // its first tile, chunk k + 1 is loaded into the half chunk k - 1 used (every gather thread is past it)
        if constexpr (RCH) {
          const int j0 = (t + S - 1) * BN;
          if (j0 >= rnext) {
            const int k = j0 / rh;
            if (k >= 2) mbar_wait(rowbar0 + (k & 1) * 8, ((k - 2) >> 1) & 1);  // chunk k's rows (loaded at chunk k - 1)
            roff = (k - (k & 1)) * rh;
            const int c0 = (k + 1) * rh, c1 = min(c0 + rh, ntiles * BN);
            if (c0 < c1) {
              asm volatile("bar.sync 1, 64;" ::: "memory");  // all gather threads are done with chunk k - 1's half
              int* dst = idx + ((k + 1) & 1) * rh - c0;
              if ((PG ? PG : page) == 1) {
                const int* ptb = pt + (int64_t)b * pts + start;
                for (int i = c0 + ptid; i < c1; i += 64) cp4(su32(dst + i), ptb + i, i < n ? 4 : 0);
                asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(rowbar0 + ((k + 1) & 1) * 8) : "memory");
              } else {
                for (int i = c0 + ptid; i < c1; i += 64) {
                  const int tt = start + i;
                  dst[i] = i >= n ? 0 : pt[(int64_t)b * pts + tt / (PG ? PG : page)] * (PG ? PG : page) + tt % (PG ? PG : page);
                }
                mbar_arrive(rowbar0 + ((k + 1) & 1) * 8);
              }
            }
            rnext += rh;
          }
        }
        issue(t + S - 1, ps);
        if (++ps == S) {
          ps = 0;
          pph ^= 1;
        }
      }
      asm volatile("cp.async.wait_all;" ::: "memory");  // no exit with this thread's copies in flight
      return;
    }
    // transpose_v8: the tile's raw V -> V^T per head (E4M3, K-major, 64-byte swizzle: row = dim, 64 B of keys) over the
    // slot's keys once both consumer warpgroups are done with them. Warp xw takes keys 16 xw .. 16 xw + 15 and
    // 16 (xw + 2) .. of both heads, dims 0-31 and 32-63: per unit an ldmatrix.trans of four 8x8 b16 tiles (2 keys x 2
    // dims per lane), a byte transpose of key pairs (prmt), one stmatrix. Inside each 16 keys, slot 4c + e holds key
    // 2c + (e & 1) + 8 (e >> 1) (c, e < 4): the order of each lane's own accumulator columns, so P goes into the k32 A
    // fragment unmoved. Block xw + 2: raw V rows + 32 (sw128 keeps row & 7) = +4096 B; V^T chunk xw + 2 = xw ^ 2.
    const int xt = ptid - 64, xw = xt >> 5, pj = (xt >> 3) & 3, pi = xt & 7;
    // unit u (head u >> 1, dims 32 (u & 1) ..): this lane's ldmatrix row loff0 ^ (u << 5), stmatrix row soff0 + 2048 u
    // (sw128 swizzles by row & 7 = pi; sw64 by (dim >> 1) & 3, unchanged by dim + 32): two registers for all units
    const uint32_t loff0 = BN * 128 + sw128(16 * xw + pi + 8 * (pj & 1), pj >> 1);
    const uint32_t soff0 = sw64(2 * pi + (pj & 1) + 16 * (pj >> 1), xw);
    if constexpr ((L3 & 2) != 0) {
    // claude-attn3 LEVER3 A1 (L3 bit 1): the ring base in a register (opaque, so ptxas keeps it instead of rebuilding the aligned
    // base every tile); barriers as offsets of one base (landed + 0, kfree + S 8, vready + 2 S 8, kready + 4 S 8).
    // A1m (L3 bit 2): one proxy fence per tile: V^T(t)'s stores and K(t + 1)'s landed copies share it, and kready(t + 1)
    // arrives right after vready(t) (tile 0's K is released before the loop).
    uint32_t rb_ = ring0;
    asm volatile("" : "+r"(rb_));
    const uint32_t bb_ = rb_ + OFF_BAR;
    int slot = 0;
    uint32_t phase = 0;  // = (t / S) & 1
    if constexpr ((L3 & 4) != 0) {
      if (ntiles > 0) {
        mbar_wait(bb_, 0);
        fence_async_smem();
        mbar_arrive(bb_ + 4 * S * 8);
      }
    }
    for (int t = 0; t < ntiles; ++t) {
      const uint32_t sb = rb_ + slot * C::TILE;
      const uint32_t bs_ = bb_ + slot * 8;
      const int ns_ = slot + 1 == S ? 0 : slot + 1;
      const uint32_t np_ = slot + 1 == S ? phase ^ 1u : phase;
      if constexpr ((L3 & 4) == 0) {
        mbar_wait(bs_, phase);
        fence_async_smem();
        mbar_arrive(bs_ + 4 * S * 8);
      }
      if (S == 4 && vko_) {  // ft-attn-b1prep LOT16: VKO's never-taken branch, kept at S == 4 for its schedule
        if constexpr ((L3 & 4) == 0) mbar_arrive(bs_ + 2 * S * 8);
      } else {
        // 8 units of r at a time (8 = 4: 16 data registers; 8 = 2: 8, for the 32-register producer budget)
  #pragma unroll
        for (int q = 0; q < 8; q += 8) {  // q = 4 * block + first unit: block 0 = keys 16 xw.., block 1 = 16 (xw + 2)..
          uint32_t r[8][4];
  #pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int u = (q + v) & 3, blk = (q + v) >> 2;
            ldsm4t(sb + (loff0 ^ (u << 5)) + blk * 4096, r[v][0], r[v][1], r[v][2], r[v][3]);
          }
          if (q == 0) mbar_wait(bs_ + S * 8, phase);
  #pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int u = (q + v) & 3, blk = (q + v) >> 2;
            stsm4(sb + (blk ? soff0 ^ 32 : soff0) + 2048 * u, prmt(r[v][0], r[v][1], 0x6420),
                  prmt(r[v][0], r[v][1], 0x7531), prmt(r[v][2], r[v][3], 0x6420), prmt(r[v][2], r[v][3], 0x7531));
          }
        }
        if constexpr ((L3 & 4) == 0) {
          fence_async_smem();  // V^T is read by the consumers' P.V wgmma (async proxy)
          mbar_arrive(bs_ + 2 * S * 8);
        }
      }
      if constexpr ((L3 & 4) != 0) {
        if (t + 1 < ntiles) mbar_wait(bb_ + ns_ * 8, np_);  // K(t + 1) landed (generic proxy)
        fence_async_smem();  // V^T(t) and K(t + 1) -> the consumers' wgmma (async proxy)
        mbar_arrive(bs_ + 2 * S * 8);
        if (t + 1 < ntiles) mbar_arrive(bb_ + 4 * S * 8 + ns_ * 8);
      }
      slot = ns_;
      phase = np_;
    }
    } else {
    int slot = 0;
    uint32_t phase = 0;  // = (t / S) & 1
    for (int t = 0; t < ntiles; ++t) {
      const uint32_t sb = ring0 + slot * C::TILE;
      mbar_wait(landed0 + slot * 8, phase);
      fence_async_smem();  // box 3 mk_kfence (Codex 06ad2d45), moved from the consumers to the transposers by box 8 kready3: cp.async-landed K (generic proxy) -> the consumers' QK wgmma (async proxy) after kready's release / acquire
      mbar_arrive(kready0 + slot * 8);  // box 8 kready3
      if (S == 4 && vko_) {  // ft-attn-b1prep LOT16: VKO's never-taken branch, kept at S == 4 for its schedule
        mbar_arrive(vready0 + slot * 8);
      } else {
        // 8 units of r at a time (8 = 4: 16 data registers; 8 = 2: 8, for the 32-register producer budget)
  #pragma unroll
        for (int q = 0; q < 8; q += 8) {  // q = 4 * block + first unit: block 0 = keys 16 xw.., block 1 = 16 (xw + 2)..
          uint32_t r[8][4];
  #pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int u = (q + v) & 3, blk = (q + v) >> 2;
            ldsm4t(sb + (loff0 ^ (u << 5)) + blk * 4096, r[v][0], r[v][1], r[v][2], r[v][3]);
          }
          if (q == 0) mbar_wait(kfree0 + slot * 8, phase);
  #pragma unroll
          for (int v = 0; v < 8; ++v) {
            const int u = (q + v) & 3, blk = (q + v) >> 2;
            stsm4(sb + (blk ? soff0 ^ 32 : soff0) + 2048 * u, prmt(r[v][0], r[v][1], 0x6420),
                  prmt(r[v][0], r[v][1], 0x7531), prmt(r[v][2], r[v][3], 0x6420), prmt(r[v][2], r[v][3], 0x7531));
          }
        }
        fence_async_smem();  // V^T is read by the consumers' P.V wgmma (async proxy)
        mbar_arrive(vready0 + slot * 8);
      }
      if (++slot == S) {
        slot = 0;
        phase ^= 1;
      }
    }
    }
    return;
  }

  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(CREG));
  // consumers: warpgroup h = KV head, warp mt = its 16 query rows (2 tokens x 8 heads)
  const int h = warp >> 2, mt = warp & 3;
  const uint32_t qaddr = ring0 + OFF_Q + h * 64 * 64;
  const float scale = scale_base * ks;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, lacc[4] = {0.f, 0.f, 0.f, 0.f};  // row sums r, r, r + 8, r + 8 (P.V wgmma)
  uint64_t dones = gdesc_ns(ring0 + OFF_ONES);
  uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vtdesc = gdesc64(ring0 + h * 4096);
  uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
  uint32_t bars = landed0;
  // opaque from here: computed once (the compiler otherwise rebuilds the aligned base and every descriptor each tile)
  asm volatile("" : "+l"(dones), "+l"(kdesc), "+l"(vtdesc), "+l"(qd0), "+l"(qd1), "+r"(bars));
  // the lazy-rescale state per row: m, m + LAZY (the rescale test) and m - P_SHIFT (P' = 2^(s scale - mu)), updated
  // only when the row max moves (the values softmax_lazy recomputes each tile)
  float th[2] = {NEG_INF, NEG_INF}, mu[2] = {-P8_SHIFT, -P8_SHIFT};
  uint32_t pa[2][4];  // P as E4M3, the two k32 A fragments
  if constexpr ((L3 & 1) != 0) {
#if F16QK_MODE == 1
  // claude-f16qk-h F16QK 1: FP16 Q.K^T accumulation + the f16x2 softmax front, today's loop order
  const uint32_t sc2 = h2bcast(scale);
  uint32_t nmu2[2] = {h2bcast(P8_SHIFT), h2bcast(P8_SHIFT)};
  uint32_t phase = 0;  // = (t / S) & 1
  for (int tb_ = 0; tb_ < ntiles; tb_ += S) {
#pragma unroll
    for (int sl = 0; sl < S; ++sl) {
      const int t = tb_ + sl;
      if (t >= ntiles) break;
      const uint64_t kd0 = kdesc + (uint64_t)(sl * (C::TILE >> 4)), kd1 = kd0 + 2;
      const uint64_t vt0 = vtdesc + (uint64_t)(sl * (C::TILE >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
      mbar_wait(bars + 4 * S * 8 + sl * 8, phase);  // kready3 (acquire)
      uint32_t s16[8][2];
      wg_qk16_batch_ss(s16, qd0, qd1, kd0, kd1);
      wg_wait<0>();  // Q.K^T(t) done
      reg_fence16(s16);
      reg_fence(o);
      reg_fence(lacc);
      reg_fence8(pa);
      mbar_arrive(bars + S * 8 + sl * 8);  // kfree
      if (n - t * BN < BN) f16qk_mask(s16, n - t * BN, lane);
      f16qk_softmax(s16, scale, sc2, m, th, nmu2, lacc, o, pa);
      mbar_wait(bars + 2 * S * 8 + sl * 8, phase);  // vready
      wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
      wg_wait<0>();
      reg_fence(o);
      reg_fence(lacc);
      reg_fence8(pa);
      mbar_arrive(bars + 3 * S * 8 + sl * 8);  // empty
    }
    phase ^= 1;
  }
#elif F16QK_MODE == 2
  // claude-f16qk-h F16QK 2: mode 1 + VQROT's rotation: Q.K^T(t + 1) issued right behind P.V(t), one wait per tile
  const uint32_t sc2 = h2bcast(scale);
  uint32_t nmu2[2] = {h2bcast(P8_SHIFT), h2bcast(P8_SHIFT)};
  uint32_t s16[8][2];  // S of the tile being softmaxed: tile 0 from the prologue, tile t + 1 from behind P.V(t)
  if (ntiles > 0) {
    mbar_wait(bars + 4 * S * 8, 0);  // kready3 (tile 0, slot 0)
    wg_qk16_batch_ss(s16, qd0, qd1, kdesc, kdesc + 2);
    wg_wait<0>();
    reg_fence16(s16);
    reg_fence(o);
    reg_fence(lacc);
    reg_fence8(pa);
    mbar_arrive(bars + S * 8);  // kfree (slot 0)
  }
  uint32_t phase = 0;  // = (t / S) & 1
  for (int tb_ = 0; tb_ < ntiles; tb_ += S) {
#pragma unroll
    for (int sl = 0; sl < S; ++sl) {
      const int t = tb_ + sl;
      if (t >= ntiles) break;
      const uint64_t vt0 = vtdesc + (uint64_t)(sl * (C::TILE >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
      if (n - t * BN < BN) f16qk_mask(s16, n - t * BN, lane);
      f16qk_softmax(s16, scale, sc2, m, th, nmu2, lacc, o, pa);
      mbar_wait(bars + 2 * S * 8 + sl * 8, phase);  // vready (t)
      wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
      const int s2 = sl + 1 == S ? 0 : sl + 1;
      const uint32_t ph2 = sl + 1 == S ? phase ^ 1u : phase;
      if (t + 1 < ntiles) {  // Q.K^T(t + 1) behind P.V(t); both retire at the wait below
        mbar_wait(bars + 4 * S * 8 + s2 * 8, ph2);  // kready3 (t + 1)
        const uint64_t k20 = kdesc + (uint64_t)(s2 * (C::TILE >> 4));
        wg_qk16_batch_ss(s16, qd0, qd1, k20, k20 + 2);
      }
      wg_wait<0>();  // P.V(t) and Q.K^T(t + 1)
      reg_fence16(s16);
      reg_fence(o);
      reg_fence(lacc);
      reg_fence8(pa);
      mbar_arrive(bars + 3 * S * 8 + sl * 8);  // empty (t)
      if (t + 1 < ntiles) mbar_arrive(bars + S * 8 + s2 * 8);  // kfree (t + 1)
    }
    phase ^= 1;
  }
#elif F16QK_MODE == 3
  // claude-f16qk-h F16QK 3: mode 2 with the Q.K^T(t + 1) batch unconditional: Q.K^T(t + 1) issued right behind P.V(t), one wait per tile
  const uint32_t sc2 = h2bcast(scale);
  uint32_t nmu2[2] = {h2bcast(P8_SHIFT), h2bcast(P8_SHIFT)};
  uint32_t s16[8][2];  // S of the tile being softmaxed: tile 0 from the prologue, tile t + 1 from behind P.V(t)
  if (ntiles > 0) {
    mbar_wait(bars + 4 * S * 8, 0);  // kready3 (tile 0, slot 0)
    wg_qk16_batch_ss(s16, qd0, qd1, kdesc, kdesc + 2);
    wg_wait<0>();
    reg_fence16(s16);
    reg_fence(o);
    reg_fence(lacc);
    reg_fence8(pa);
    mbar_arrive(bars + S * 8);  // kfree (slot 0)
  }
  uint32_t phase = 0;  // = (t / S) & 1
  for (int tb_ = 0; tb_ < ntiles; tb_ += S) {
#pragma unroll
    for (int sl = 0; sl < S; ++sl) {
      const int t = tb_ + sl;
      if (t >= ntiles) break;
      const uint64_t vt0 = vtdesc + (uint64_t)(sl * (C::TILE >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
      if (n - t * BN < BN) f16qk_mask(s16, n - t * BN, lane);
      f16qk_softmax(s16, scale, sc2, m, th, nmu2, lacc, o, pa);
      mbar_wait(bars + 2 * S * 8 + sl * 8, phase);  // vready (t)
      wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
      const int s2 = sl + 1 == S ? 0 : sl + 1;
      const uint32_t ph2 = sl + 1 == S ? phase ^ 1u : phase;
      const bool nx = t + 1 < ntiles;
      if (nx) mbar_wait(bars + 4 * S * 8 + s2 * 8, ph2);  // kready3 (t + 1)
      const uint64_t k20 = nx ? kdesc + (uint64_t)(s2 * (C::TILE >> 4)) : qd0;  // last tile: a dummy against the static Q tile
      wg_qk16_batch_ss(s16, qd0, qd1, k20, k20 + 2);  // Q.K^T(t + 1) behind P.V(t), no branch around it
      wg_wait<0>();  // P.V(t) and Q.K^T(t + 1)
      reg_fence16(s16);
      reg_fence(o);
      reg_fence(lacc);
      reg_fence8(pa);
      mbar_arrive(bars + 3 * S * 8 + sl * 8);  // empty (t)
      if (t + 1 < ntiles) mbar_arrive(bars + S * 8 + s2 * 8);  // kfree (t + 1)
    }
    phase ^= 1;
  }
#elif F16QK_MODE == 4
  // claude-f16qk-h F16QK 4: VQROT-96's runtime-slot rotated loop (#2579 text) with the FP16 Q.K^T front
  const uint32_t sc2 = h2bcast(scale);
  uint32_t nmu2[2] = {h2bcast(P8_SHIFT), h2bcast(P8_SHIFT)};
  int slot = 0;
  uint32_t phase = 0;  // = (t / S) & 1
  uint32_t s16[8][2];
  if (ntiles > 0) {
    mbar_wait(bars + 4 * S * 8, 0);  // kready3 (tile 0, slot 0)
    wg_qk16_batch_ss(s16, qd0, qd1, kdesc, kdesc + 2);
    wg_wait<0>();
    reg_fence16(s16);
    reg_fence(o);
    reg_fence(lacc);
    reg_fence8(pa);
    mbar_arrive(bars + S * 8);  // kfree (slot 0)
  }
  for (int t = 0; t < ntiles; ++t) {
    const uint64_t vt0 = vtdesc + (uint64_t)(slot * (C::TILE >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
    if (n - t * BN < BN) f16qk_mask(s16, n - t * BN, lane);
    f16qk_softmax(s16, scale, sc2, m, th, nmu2, lacc, o, pa);
    mbar_wait(bars + 2 * S * 8 + slot * 8, phase);  // vready
    wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
    const int s2 = slot + 1 == S ? 0 : slot + 1;
    const uint32_t ph2 = slot + 1 == S ? phase ^ 1u : phase;
    if (t + 1 < ntiles) {
      mbar_wait(bars + 4 * S * 8 + s2 * 8, ph2);  // kready3 (t + 1)
      const uint64_t k20 = kdesc + (uint64_t)(s2 * (C::TILE >> 4));
      wg_qk16_batch_ss(s16, qd0, qd1, k20, k20 + 2);
    }
    wg_wait<0>();  // P.V(t) and Q.K^T(t + 1)
    reg_fence16(s16);
    reg_fence(o);
    reg_fence(lacc);
    reg_fence8(pa);
    mbar_arrive(bars + 3 * S * 8 + slot * 8);  // empty (t)
    if (t + 1 < ntiles) mbar_arrive(bars + S * 8 + s2 * 8);  // kfree (t + 1)
    slot = s2;
    phase = ph2;
  }
#else
  // claude-attn3 LEVER3 A2 (L3 bit 0): S tiles per outer pass, the ring slot a compile-time constant in each copy
  uint32_t phase = 0;  // = (t / S) & 1
  for (int tb_ = 0; tb_ < ntiles; tb_ += S) {
#pragma unroll
    for (int sl = 0; sl < S; ++sl) {
      const int t = tb_ + sl;
      if (t >= ntiles) break;
    const uint64_t kd0 = kdesc + (uint64_t)(sl * (C::TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vt0 = vtdesc + (uint64_t)(sl * (C::TILE >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
    mbar_wait(bars + 4 * S * 8 + sl * 8, phase);  // box 8 kready3 (acquire): K landed, proxy-fenced by the transposers
    float sc[8][4];
    wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
    wg_wait<0>();  // Q.K^T(t) done
    reg_fence(sc);
    reg_fence(o);
    reg_fence(lacc);
    reg_fence8(pa);
    mbar_arrive(bars + S * 8 + sl * 8);  // kfree: this thread is done with the sl's keys
    const int nv = n - t * BN;
    if (nv < BN) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    }
    {  // softmax_lazy<8, 4> with the hoisted state; row maxima as trees
      float r[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float q[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) q[nt] = fmaxf(sc[nt][2 * e], sc[nt][2 * e + 1]);
        r[e] = fmaxf(fmaxf(fmaxf(q[0], q[1]), fmaxf(q[2], q[3])), fmaxf(fmaxf(q[4], q[5]), fmaxf(q[6], q[7])));
      }
      if (__any_sync(0xffffffffu, r[0] * scale > th[0] || r[1] * scale > th[1])) {  // arch LV (mk_lv.py): the vote on lane-local maxima, the quad's row max only when it fires (exact)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
          r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
        }
        const float t0 = r[0] * scale, t1 = r[1] * scale;
        const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
        const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
        const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
        m[0] = mn0;
        m[1] = mn1;
        th[0] = mn0 + LAZY8;
        th[1] = mn1 + LAZY8;
        mu[0] = g0 - P8_SHIFT;
        mu[1] = g1 - P8_SHIFT;
        lacc[0] *= a0;
        lacc[1] *= a0;
        lacc[2] *= a1;
        lacc[3] *= a1;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
          o[dn][0] *= a0;
          o[dn][1] *= a0;
          o[dn][2] *= a1;
          o[dn][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));
      // pack_p8: k32 step kc, A registers {rows r, r + 8} x {keys 0-15, 16-31 of the step} hold this lane's own
      // columns 2c, 2c + 1, 8 + 2c, 9 + 2c of each 16 (transpose_v8 orders V^T's keys to match)
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        pa[kc][0] = e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
        pa[kc][1] = e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
        pa[kc][2] = e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
        pa[kc][3] = e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
      }
    }
    mbar_wait(bars + 2 * S * 8 + sl * 8, phase);  // vready
    wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
    wg_wait<0>();
    reg_fence(o);
    reg_fence(lacc);
    reg_fence8(pa);
    mbar_arrive(bars + 3 * S * 8 + sl * 8);  // empty: ... and with its BF16 V
    }
    phase ^= 1;
  }
#endif
  } else {
  int slot = 0;
  uint32_t phase = 0;  // = (t / S) & 1
  for (int t = 0; t < ntiles; ++t) {
    const uint64_t kd0 = kdesc + (uint64_t)(slot * (C::TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vt0 = vtdesc + (uint64_t)(slot * (C::TILE >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
    mbar_wait(bars + 4 * S * 8 + slot * 8, phase);  // box 8 kready3 (acquire): K landed, proxy-fenced by the transposers
    float sc[8][4];
    wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
    wg_wait<0>();  // Q.K^T(t) done
    reg_fence(sc);
    reg_fence(o);
    reg_fence(lacc);
    reg_fence8(pa);
    mbar_arrive(bars + S * 8 + slot * 8);  // kfree: this thread is done with the slot's keys
    const int nv = n - t * BN;
    if (nv < BN) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    }
    {  // softmax_lazy<8, 4> with the hoisted state; row maxima as trees
      float r[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float q[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) q[nt] = fmaxf(sc[nt][2 * e], sc[nt][2 * e + 1]);
        r[e] = fmaxf(fmaxf(fmaxf(q[0], q[1]), fmaxf(q[2], q[3])), fmaxf(fmaxf(q[4], q[5]), fmaxf(q[6], q[7])));
      }
      if (__any_sync(0xffffffffu, r[0] * scale > th[0] || r[1] * scale > th[1])) {  // arch LV (mk_lv.py): the vote on lane-local maxima, the quad's row max only when it fires (exact)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
          r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
        }
        const float t0 = r[0] * scale, t1 = r[1] * scale;
        const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
        const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
        const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
        m[0] = mn0;
        m[1] = mn1;
        th[0] = mn0 + LAZY8;
        th[1] = mn1 + LAZY8;
        mu[0] = g0 - P8_SHIFT;
        mu[1] = g1 - P8_SHIFT;
        lacc[0] *= a0;
        lacc[1] *= a0;
        lacc[2] *= a1;
        lacc[3] *= a1;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
          o[dn][0] *= a0;
          o[dn][1] *= a0;
          o[dn][2] *= a1;
          o[dn][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));
      // pack_p8: k32 step kc, A registers {rows r, r + 8} x {keys 0-15, 16-31 of the step} hold this lane's own
      // columns 2c, 2c + 1, 8 + 2c, 9 + 2c of each 16 (transpose_v8 orders V^T's keys to match)
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        pa[kc][0] = e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
        pa[kc][1] = e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
        pa[kc][2] = e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
        pa[kc][3] = e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
      }
    }
    mbar_wait(bars + 2 * S * 8 + slot * 8, phase);  // vready
    wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
    wg_wait<0>();
    reg_fence(o);
    reg_fence(lacc);
    reg_fence8(pa);
    mbar_arrive(bars + 3 * S * 8 + slot * 8);  // empty: ... and with its BF16 V
    if (++slot == S) {
      slot = 0;
      phase ^= 1;
    }
  }
  }
  if constexpr (SCHED) {  // box 1 (mk_vqsch.py): the schedule's b, s, hp back from shared memory for the epilogue
    int x_, y_, z_, w_;
    asm volatile("ld.shared.v4.s32 {%0, %1, %2, %3}, [%4];" : "=r"(x_), "=r"(y_), "=r"(z_), "=r"(w_) : "r"(ring0 + OFF_BAR + 240));
    b = x_;
    s = y_;
    hp = z_;
    last = s == nsplit / 2;
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // PDL: the combine may launch now
  // P = 2^(s - m + P8_SHIFT): O and l back to the units of the new-token tile and the merge (exact)
#pragma unroll
  for (int dn = 0; dn < 8; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] *= P8_UNIT;
  float l[2] = {(lane & 3) == 0 ? lacc[0] * P8_UNIT : 0.f, (lane & 3) == 0 ? lacc[2] * P8_UNIT : 0.f};
  if (last) {  // mma.sync fragments of this warp's 16 query rows for the new-token tile
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    tile_step<C, 16, false, 2>(nk, nullptr, nvh, 0, 8, h, mt, lane, 0, qa, scale, m, l, o);
  }
  quad_sum(l);
  if constexpr (SCHED)  // the one-wave schedule's asymmetric splits keep FP32 partials (box 5)
    write_partials<C>(ws_acc, ws_m, ws_l, b, s, nsplit, hp, npairs, h, mt, lane, m, l, o);
  else
    write_partials_bf<C>(ws_acc, ws_m, ws_l, b, s, nsplit, hp, npairs, h, mt, lane, m, l, o);  // O in BF16 (box 5)
}


// Decode (L = 1) with the mbarrier ring of attn_v: each warp issues its share (BN / NW tokens) of every tile one ring
// lap ahead into the slot all warps released one tile earlier; warps own (head, token part) and run the mma.sync
// tile (Q.K^T FP8, BF16 P.V over their own converted V rows), so the loop has no CTA-wide barrier.
// MINB CTAs per SM through a register cap (__maxnreg__) rather than a launch-bound minimum, with which ptxas picks
// 127-128 registers and runs 3% slower than at its own 170 (d1, B2)
DEV float bf16_round(float x) {  // round to BF16 and back
  uint16_t r;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(x));
  return __uint_as_float((uint32_t)r << 16);
}
// One output item of a merged decode row (the row's 16 items are the 16 lanes of hm, 4 dims each): O / l x v_scale
// rounded to BF16 before the norm (as SGLang's and _combine_p), RMS-normalized over the row, x sigmoid(gate), BF16.
DEV void dsk_out(float4 o, float den, uint2 gr, float vs, bf16_t* dst, unsigned hm) {
  const float x0 = bf16_round(o.x / den * vs), x1 = bf16_round(o.y / den * vs);
  const float x2 = bf16_round(o.z / den * vs), x3 = bf16_round(o.w / den * vs);
  float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
  ss += __shfl_xor_sync(hm, ss, 1);
  ss += __shfl_xor_sync(hm, ss, 2);
  ss += __shfl_xor_sync(hm, ss, 4);
  ss += __shfl_xor_sync(hm, ss, 8);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float g0 = __uint_as_float(gr.x << 16), g1 = __uint_as_float(gr.x & 0xffff0000u);
  const float g2 = __uint_as_float(gr.y << 16), g3 = __uint_as_float(gr.y & 0xffff0000u);
  const float y0 = x0 * rn / (1.f + ex2(-g0 * 1.4426950408889634f));
  const float y1 = x1 * rn / (1.f + ex2(-g1 * 1.4426950408889634f));
  const float y2 = x2 * rn / (1.f + ex2(-g2 * 1.4426950408889634f));
  const float y3 = x3 * rn / (1.f + ex2(-g3 * 1.4426950408889634f));
  uint2 pk;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk.x) : "f"(y1), "f"(y0));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(pk.y) : "f"(y3), "f"(y2));
  *(uint2*)dst = pk;
}
DEV void red_add4(float* p, float4 v) {  // relaxed, gpu scope: the ticket's acq_rel orders them
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
DEV void red_add1(float* p, float v) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory"); }
// The gate words of decode row r (0..15: head x 8 + query) of request b, KV pair hp, dims fd .. fd + 3.
DEV uint2 gate4(const bf16_t* __restrict__ qkv, int b, int hp, int HQ, int HKV, int r, int fd) {
  return *(const uint2*)(qkv + b * (int64_t)(2 * HQ + 2 * HKV) * 64 + (HQ + 2 * HKV + hp * 16 + r) * 64 + fd);
}
// Thread tid's finalize item of one (request, pair): rows tid / 16 and + 8, dims 4 (tid % 16) .. + 3 of acc's sums at
// reference 0 -> the output rows from orow (BF16, normed, gated); acc's item zeroed for the next call.
DEV void red_rows(float* __restrict__ acc, uint2 gr0, uint2 gr1, float vs, bf16_t* __restrict__ orow, int tid) {
  const int fr = tid >> 4, fd = (tid & 15) * 4;
  float* const p0 = acc + fr * 68;
  float* const p1 = p0 + 8 * 68;
  const float4 a0 = __ldcg((const float4*)(p0 + fd)), a1 = __ldcg((const float4*)(p1 + fd));
  const float l0 = __ldcg(p0 + 64), l1 = __ldcg(p1 + 64);
  const unsigned hm = 0xffffu << (tid & 16);
  dsk_out(a0, l0, gr0, vs, orow + fr * 64 + fd, hm);
  dsk_out(a1, l1, gr1, vs, orow + (fr + 8) * 64 + fd, hm);
  __stcg((float4*)(p0 + fd), make_float4(0.f, 0.f, 0.f, 0.f));  // box 1 zl: after the output stores
  __stcg((float4*)(p1 + fd), make_float4(0.f, 0.f, 0.f, 0.f));
  if (fd == 0) {  // every thread of the row has loaded l (the shuffles above used it)
    __stcg(p0 + 64, 0.f);
    __stcg(p1 + 64, 0.f);
  }
}
// FAST merge (box 4; box 7's decf): this CTA's 16 rows of request b (KV pair hp), held by its tp == 0 warps after the
// token-part merge, added at the fixed reference 0 into acc[b x npairs + hp][16 rows: head x 8 + query][64 | l | pad];
// the request's nb-th ticket finalizes all 16 rows into out and leaves acc and the ticket zero. Every thread calls it
// (128 threads); fin is a shared-memory int.
template <class C, bool TICKET = true>
DEV void red_merge(float* __restrict__ acc0, int* __restrict__ tick, int b, int hp, int npairs, int nb, int h, int tp,
                   int lane, int tid, const float (&m)[2], const float (&l)[2], const float (&o)[8][4],
                   const bf16_t* __restrict__ qkv, int HQ, int HKV, float vs, bf16_t* __restrict__ out, int* fin) {
  static_assert(C::NT == 128 && C::L == 1 && C::NMT == 1, "finalize items: 128 threads x (2 rows, 4 dims)");
  const int g = b * npairs + hp;
  float* const acc = acc0 + (int64_t)g * 16 * 68;
  const int fr = tid >> 4, fd = (tid & 15) * 4;  // finalize item: rows fr, fr + 8, dims fd .. fd + 3
  uint2 gr0, gr1;  // TICKET: in flight across it
  if constexpr (TICKET) gr0 = gate4(qkv, b, hp, HQ, HKV, fr, fd), gr1 = gate4(qkv, b, hp, HQ, HKV, fr + 8, fd);
  if (tp == 0) {  // row lane >> 2 of head h (the m-tile's rows 8..15 are padding at L = 1)
    const int q = lane & 3;
    const float f = m[0] == NEG_INF ? 0.f : ex2(m[0]);
    float* const pr = acc + (h * 8 + (lane >> 2)) * 68;
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // lanes q, q ^ 1 trade halves: even q adds dims 16k + 2q .. + 3, odd q 16k + 2q + 6 ..
      const float s0 = (q & 1) ? o[2 * k][0] : o[2 * k + 1][0], s1 = (q & 1) ? o[2 * k][1] : o[2 * k + 1][1];
      const float t0 = __shfl_xor_sync(0xffffffffu, s0, 1), t1 = __shfl_xor_sync(0xffffffffu, s1, 1);
      const float4 v = (q & 1) ? make_float4(t0, t1, o[2 * k + 1][0], o[2 * k + 1][1])
                               : make_float4(o[2 * k][0], o[2 * k][1], t0, t1);
      if (f != 0.f)
        red_add4(pr + ((q & 1) ? 16 * k + 2 * q + 6 : 16 * k + 2 * q), make_float4(v.x * f, v.y * f, v.z * f, v.w * f));
    }
    if (q == 0 && f != 0.f) red_add1(pr + 64, l[0] * f);
  }
  if constexpr (!TICKET) return;  // red_fin finalizes after the grid (adds only)
  __syncthreads();  // this CTA's adds are issued; bar.sync makes thread 0's acq_rel cumulative
  if (tid == 0) {
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(tick + g) : "memory");
    if (old == nb - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(tick + g) : "memory");
    *(volatile int*)fin = old == nb - 1;
  }
  __syncthreads();
  // @dskf ticket taken
  if (*(volatile int*)fin) {  // the request's last CTA: acc = every CTA's rows at reference 0; finalize, zero acc
    red_rows(acc, gr0, gr1, vs, out + ((int64_t)b * HQ + hp * 16) * 64, tid);
    // @dskf finalized
  }
}
// RED == 2's finalize: one CTA per (request, KV pair), launched as a PDL dependent of the decode kernel; after
// griddepcontrol.wait every CTA's adds are done and visible, so acc holds the request's sums at reference 0.
__global__ void __launch_bounds__(128) red_fin(float* __restrict__ acc0, const bf16_t* __restrict__ qkv,
                                               const float* __restrict__ vsp, bf16_t* __restrict__ out, int HQ,
                                               int HKV, int npairs) {
  asm volatile("griddepcontrol.wait;" ::: "memory");
  const int g = blockIdx.x, b = g / npairs, hp = g % npairs, tid = threadIdx.x, fr = tid >> 4, fd = (tid & 15) * 4;
  red_rows(acc0 + (int64_t)g * 16 * 68, gate4(qkv, b, hp, HQ, HKV, fr, fd), gate4(qkv, b, hp, HQ, HKV, fr + 8, fd),
           *vsp, out + ((int64_t)b * HQ + hp * 16) * 64, tid);
}
// RED (FAST, box 4): the splits' rows merge by red_merge (ws_acc = its acc; out, tick) instead of partials + combine;
// 1: the request's last ticket finalizes, 2: adds only, red_fin (a PDL dependent) finalizes.
// arch KVB (mk_kvb.py): a CTA's page-1 rows ordered by address bucket (slot >> 14) into srow, so its K / V reads sweep
// the caches in address order. v[r] = row r * NT + tid of the chunk (valid when < n). KVB 1: counting sort with
// shared-memory atomics; KVB 2: warp-private counts + match.any ranks (deterministic). cnt: KVB 1 256 ints, KVB 2
// 256 x NT / 32 ints. Every thread of the CTA calls it (it holds __syncthreads); control flow is uniform.
constexpr int KVB_CAP = 4096, KVB_NB = 256, KVB_SHIFT = 14;
template <int KVB, int NT, int CAP = KVB_CAP>
DEV void kvb_order(const int (&v)[CAP / NT], int n, int* srow, int* cnt, int tid) {
  constexpr int R = CAP / NT, NWP = NT / 32;
  const int lane = tid & 31;
  if constexpr (KVB == 1) {
    for (int i = tid; i < KVB_NB; i += NT) cnt[i] = 0;
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (r * NT + tid < n) atomicAdd(&cnt[min(KVB_NB - 1, v[r] >> KVB_SHIFT)], 1);
    __syncthreads();
    if (tid < 32) {  // exclusive scan of the 256 counters, 8 per lane
      int c[KVB_NB / 32], s = 0;
#pragma unroll
      for (int j = 0; j < KVB_NB / 32; ++j) { c[j] = cnt[lane * (KVB_NB / 32) + j]; s += c[j]; }
      int incl = s;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
      int run = incl - s;
#pragma unroll
      for (int j = 0; j < KVB_NB / 32; ++j) { cnt[lane * (KVB_NB / 32) + j] = run; run += c[j]; }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (r * NT + tid < n) srow[atomicAdd(&cnt[min(KVB_NB - 1, v[r] >> KVB_SHIFT)], 1)] = v[r];
    __syncthreads();
  } else {
    int* cw = cnt + (tid >> 5) * KVB_NB;
    for (int i = tid; i < NWP * KVB_NB; i += NT) cnt[i] = 0;
    __syncthreads();
    int pos[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {  // this warp's round r: lanes of one bucket get consecutive slots, in lane order
      const bool ok = r * NT + tid < n;
      const int b = ok ? min(KVB_NB - 1, v[r] >> KVB_SHIFT) : KVB_NB;
      const unsigned m = __match_any_sync(0xffffffffu, b);
      const int base = ok ? cw[b] : 0;
      __syncwarp();
      if (ok && lane == __ffs(m) - 1) cw[b] = base + __popc(m);
      __syncwarp();
      pos[r] = base + __popc(m & ((1u << lane) - 1u));
    }
    __syncthreads();
    if (tid < 32) {  // exclusive scan over (bucket, warp), bucket-major: lane owns buckets 8 lane .. 8 lane + 7
      constexpr int PER = KVB_NB * NWP / 32;
      int c[PER], s = 0;
#pragma unroll
      for (int j = 0; j < PER; ++j) { const int q = lane * PER + j; c[j] = cnt[(q % NWP) * KVB_NB + q / NWP]; s += c[j]; }
      int incl = s;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) { const int y = __shfl_up_sync(0xffffffffu, incl, o); if (lane >= o) incl += y; }
      int run = incl - s;
#pragma unroll
      for (int j = 0; j < PER; ++j) { const int q = lane * PER + j; cnt[(q % NWP) * KVB_NB + q / NWP] = run; run += c[j]; }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < R; ++r)
      if (r * NT + tid < n) srow[cw[min(KVB_NB - 1, v[r] >> KVB_SHIFT)] + pos[r]] = v[r];
    __syncthreads();
  }
}
template <int BN, int ST, int NW, int MINB, int RED = 0, int TQ = 0, int KVB = 0, int PG = 0>  // web-attn PG64 (ATT-T84): PG 0 = runtime page  // arch KVB (mk_kvb.py)  // attn-b32 TAPER: TQ = c + 1, 0 = off
__global__ void __launch_bounds__(NW * 32)
    __maxnreg__(65536 / (MINB * NW * 32) / 8 * 8 > 255 ? 255 : 65536 / (MINB * NW * 32) / 8 * 8)
        attn_d(ATTN_ARGS, bf16_t* __restrict__ out, int* __restrict__ tick) {
  using C = Cfg<1, BN, ST, NW>;
  constexpr int TOK = BN / NW;  // tokens each warp loads per tile
  static_assert(TOK % 4 == 0 && C::NMT == 1, "decode layout");
  constexpr int OFF_BAR = C::OFF_IDX;  // mbarriers after the new values (no row list: rows prefetched in registers)
  static_assert(16 * ST <= 128, "barrier area");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  // 128-aligned (no wgmma descriptors here; the XOR swizzles only need 128-byte rows): 896 bytes less slack than
  // attn_v's 1024, which lets 3 CTAs with a 3-slot ring of 64-key tiles fit per SM
  uint8_t* sm = sm_raw + ((128u - (su32(sm_raw) & 127u)) & 127u);
  uint8_t* ring = sm;
  uint8_t* vh = sm + C::OFF_VH;
  uint8_t* qs = sm + C::OFF_Q;
  uint8_t* nk = sm + C::OFF_NK;
  uint8_t* nvh = sm + C::OFF_NV;
  const uint32_t ring0 = su32(ring), full0 = ring0 + OFF_BAR, empty0 = full0 + ST * 8;
  // TAPER: grid (B, G, pairs), so the block scheduler hands out every request's split 0 first, then split 1, ...
  const int s = TQ ? blockIdx.y : blockIdx.x, nsplit = TQ ? gridDim.y : gridDim.x, b = TQ ? blockIdx.x : blockIdx.y,
            hp = blockIdx.z, npairs = gridDim.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int64_t KVROW = (int64_t)HKV * 64;
  // everything that doesn't depend on the request's length goes out with seq_lens[b] (one memory latency, not three)
  const int seq = seq_lens[b];
  const float ks = *ksp, vs = *vsp;
  QChunks<C> qch;
  q_load<C>(qch, qkv, b, hp, HQ, HKV, tid);
  int start, n;
  if constexpr (TQ != 0) {  // tiles [T W(s) / W(G), T W(s + 1) / W(G)): W, T exact in double, the quotient correctly
    // rounded, so the boundaries are monotone in s, 0 at s = 0 and T at s = G (every tile once)
    const double c = TQ - 1, G = nsplit, T = (seq + BN - 1) / BN, WG = G * (G + c) - G * (G - 1) * 0.5;
    const double w0 = s * (G + c) - s * (s - 1.0) * 0.5, w1 = (s + 1.0) * (G + c) - (s + 1.0) * s * 0.5;
    const int t0 = (int)(T * w0 / WG), t1 = (int)(T * w1 / WG);
    start = t0 * BN;
    n = max(0, min(t1 * BN, seq) - start);
  } else {
    const int chunk = ((seq + nsplit - 1) / nsplit + BN - 1) / BN * BN;
    start = s * chunk;
    n = max(0, min(start + chunk, seq) - start);
  }
  const bool last = s == nsplit - 1;
  const int ntiles = (n + BN - 1) / BN;
  ATTN_TRACE_AT(0);
  // page-table entries of this warp's TOK tokens of tile u (lanes 0..TOK-1), raw until the tile issues; 0 past n (those
  // copies use source size 0, see issue)
  const int64_t prow = (int64_t)b * pts;
  // arch KVB: page-1 chunks of <= KVB_CAP rows read their rows from OFF_VH in address-bucket order (CTA-uniform)
  const bool kvb = KVB != 0 && (PG ? PG : page) == 1 && n <= KVB_CAP;
  // KVB 3: rows [0, KHEAD) stay unsorted (the first lap + first refill, rounded up to whole thread rounds so the
  // sorted part splits evenly over the CTA: (64, 4, 4, 2) has (ST + 1) BN = 320 -> 384); [KHEAD, n) sort into
  // srow[0, KCAP), KHEAD + KCAP = KVB_CAP, so every row < n is read exactly once from one of the two
  constexpr int KHEAD = KVB == 3 || KVB == 4 ? ((ST + 1) * BN + C::NT - 1) / C::NT * C::NT : 0, KCAP = KVB_CAP - KHEAD;
  static_assert(KCAP % C::NT == 0 && (KVB != 3 || KCAP + KVB_NB <= BN * 64), "KVB rows (+ KVB 3 counters) fit OFF_VH");
  const int* srow = reinterpret_cast<const int*>(vh);
  auto rows = [&](int u) {
    const int j = u * BN + warp * TOK + lane;
    return (lane < TOK && j < n) ? ((kvb && j >= KHEAD) ? srow[j - KHEAD] : pt[prow + ((PG ? PG : page) == 1 ? start + j : (start + j) / (PG ? PG : page))]) : 0;
  };
  int r0s[ST + 1];  // the first ring lap's entries (and the first refill's), all in flight together
  int kvr[KVB != 0 ? KCAP / C::NT : 1];  // arch KVB: the chunk's rows past KHEAD, all loads in flight together
  if (kvb) {
#pragma unroll
    for (int r = 0; r < KCAP / C::NT; ++r) {
      const int j = KHEAD + r * C::NT + tid;
      kvr[r] = j < n ? pt[prow + start + j] : 0;
    }
  }
  if (!kvb || KVB == 3 || KVB == 4) {
#pragma unroll
    for (int u = 0; u <= ST; ++u) r0s[u] = rows(u);
  }
  if (tid == 0) {
    for (int i = 0; i < ST; ++i) {
      mbar_init(full0 + i * 8, C::NT);
      mbar_init(empty0 + i * 8, C::NT);  // every thread arrives once it is done reading the slot
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  q_store<C>(qch, qs, tid);
  if (last) new_tokens<1>(qkv, cache_loc, kc, vc, ks, vs, b, hp, HQ, HKV, nk, nvh, tid, C::NT);
  if constexpr (KVB == 1 || KVB == 2) {
    if (kvb) {  // counters in the ring (empty until the first issue), rows into OFF_VH; then the first lap's rows
      kvb_order<KVB, C::NT>(kvr, n, reinterpret_cast<int*>(vh), reinterpret_cast<int*>(ring), tid);
#pragma unroll
      for (int u = 0; u <= ST; ++u) r0s[u] = rows(u);
    }
  }
  __syncthreads();
  const int ch = lane & 7;
  const uint8_t* kbase = kc + hp * 128 + ch * 16;
  const uint8_t* vbase = vc + hp * 128 + ch * 16;
  const uint32_t kvrow = (uint32_t)KVROW;
  // this warp's tokens of tile u into slot sl: 4 rows x 16 B per cp.async. Tokens past n copy with source size 0 (zero
  // fill, no read): their entry 0 names a live row that another request's CTA may be writing as a new token.
  auto issue = [&](int u, int sl, int raw) {
    const uint32_t sb = ring0 + sl * C::TILE;
#pragma unroll
    for (int i = 0; i < TOK / 4; ++i) {
      const int tok = warp * TOK + i * 4 + (lane >> 3);
      uint32_t row = __shfl_sync(0xffffffffu, raw, i * 4 + (lane >> 3));
      if ((PG ? PG : page) != 1) row = row * (PG ? PG : page) + (start + u * BN + tok) % (PG ? PG : page);
      const uint64_t off = (uint64_t)row * kvrow;
      const uint32_t d = sb + sw128(tok, ch);
      const int z = u * BN + tok < n ? 16 : 0;
      cp16(d, kbase + off, z);
      cp16(d + BN * 128, vbase + off, z);
    }
    cp_arrive(full0 + sl * 8);
  };
#pragma unroll
  for (int u = 0; u < ST; ++u)
    if (u < ntiles) issue(u, u, r0s[u]);
  int rows_next = r0s[ST];  // for the first refill; each refill prefetches the next one's
  if constexpr (KVB == 3) {  // arch KVB 3: sort rows [KHEAD, n) while the first lap streams; counters after them in OFF_VH
    if (kvb) kvb_order<1, C::NT, KCAP>(kvr, n - KHEAD, reinterpret_cast<int*>(vh), reinterpret_cast<int*>(vh) + KCAP, tid);
  }
  if constexpr (KVB == 4) {  // arch KVB 4 (mk_kvb4.py): stage only, rows [KHEAD, n) into OFF_VH in page-table order
    if (kvb) {
      int* sw = reinterpret_cast<int*>(vh);
#pragma unroll
      for (int r = 0; r < KCAP / C::NT; ++r)
        if (KHEAD + r * C::NT + tid < n) sw[r * C::NT + tid] = kvr[r];
      __syncthreads();
    }
  }
  ATTN_TRACE_AT(1);

  const int h = warp / C::WPH, tp = warp % C::WPH, mt = 0;
  uint32_t qa[2][4];
#pragma unroll
  for (int k2 = 0; k2 < 2; ++k2)
    ldsm4(su32(qs + h * C::QROWS * 128 + sw128((lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4))), qa[k2][0],
          qa[k2][1], qa[k2][2], qa[k2][3]);
  const float scale = scale_base * ks;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, lacc[4] = {0.f, 0.f, 0.f, 0.f};  // FP8 P.V row-sum fragment
  int slot = 0;
  uint32_t phase = 0;  // = (t / ST) & 1
  for (int t = 0; t < ntiles; ++t) {
    if (t >= 1) {  // every thread is done with tile t - 1 (its slot, and the warp's BF16 V scratch this tile rewrites)
      const int ps = slot == 0 ? ST - 1 : slot - 1;
      if (t + ST - 1 < ntiles) {  // refill that slot
        const int cur = rows_next;  // loaded a whole tile ago
        rows_next = rows(t + ST);
        mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
        issue(t + ST - 1, ps, cur);
      } else {  // the last ST - 1 tiles refill nothing, but the wait still orders the lanes' P.V reads of the previous
                // tile before this tile's V conversion (a converged-warp __syncwarp compiles to nothing)
        mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
      }
    }
    mbar_wait(full0 + slot * 8, phase);
    if (t == 0) ATTN_TRACE_AT(2);
    const uint8_t* kt = ring + slot * C::TILE;
    const int nv = n - t * BN;
    if (nv >= BN)
      tile_step<C, C::TPN, true, 0>(kt, kt + BN * 128, vh, tp * C::TPN, nv, h, mt, lane, 0, qa, scale, m, lacc, o);
    else
      tile_step<C, C::TPN, true, 1>(kt, kt + BN * 128, vh, tp * C::TPN, nv, h, mt, lane, 0, qa, scale, m, lacc, o);
    // every thread releases the slot itself (a lane-0 arrive after __syncwarp is ordered by the warp barrier, but
    // compute-sanitizer 2025.3 racecheck flags the other lanes' reads against the refill as WAR hazards)
    mbar_arrive(empty0 + slot * 8);
    if (++slot == ST) {
      slot = 0;
      phase ^= 1;
    }
  }
  ATTN_TRACE_AT(3);
  __syncthreads();  // ring free for the merge scratch
  o_natural(o, lane);  // FP8 P.V: O's columns back in dim order
  // FP8 P.V: O and the row sums back to the units of the new-token tile and the merge (exact)
#pragma unroll
  for (int dn = 0; dn < 8; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] *= P8_UNIT;
  float l[2] = {(lane & 3) == 0 ? lacc[0] * P8_UNIT : 0.f, (lane & 3) == 0 ? lacc[2] * P8_UNIT : 0.f};
  if (last && tp == 0) tile_step<C, 16, false, 2>(nk, nullptr, nvh, 0, 1, h, mt, lane, 0, qa, scale, m, l, o);
  quad_sum(l);
  if constexpr (C::NTP > 1) {  // merge the token parts of each head through shared memory
    float* scr = (float*)ring;
    constexpr int SLOT = 16 * 64 + 32;
    const int r0 = lane >> 2, c0 = (lane & 3) * 2;
    if (tp > 0) {
      float* p = scr + (h * (C::NTP - 1) + tp - 1) * SLOT;
      if ((lane & 3) == 0) {
        p[r0] = m[0], p[r0 + 8] = m[1], p[16 + r0] = l[0], p[16 + r0 + 8] = l[1];
      }
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        *(float2*)(p + 32 + r0 * 64 + dn * 8 + c0) = make_float2(o[dn][0], o[dn][1]);
        *(float2*)(p + 32 + (r0 + 8) * 64 + dn * 8 + c0) = make_float2(o[dn][2], o[dn][3]);
      }
    }
    __syncthreads();
    if (tp == 0) {
      for (int t2 = 1; t2 < C::NTP; ++t2) {
        const float* p = scr + (h * (C::NTP - 1) + t2 - 1) * SLOT;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int r = r0 + hf * 8;
          const float m2 = p[r], l2 = p[16 + r];
          const float mn = fmaxf(m[hf], m2), mu = mn == NEG_INF ? 0.f : mn;
          const float a = ex2(m[hf] - mu), a2 = ex2(m2 - mu);
          m[hf] = mn;
          l[hf] = l[hf] * a + l2 * a2;
#pragma unroll
          for (int dn = 0; dn < 8; ++dn) {
            const float2 v = *(const float2*)(p + 32 + r * 64 + dn * 8 + c0);
            o[dn][hf * 2] = o[dn][hf * 2] * a + v.x * a2;
            o[dn][hf * 2 + 1] = o[dn][hf * 2 + 1] * a + v.y * a2;
          }
        }
      }
    }
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // PDL: the combine may launch now
  if constexpr (RED)
    red_merge<C, RED == 1>(ws_acc, tick, b, hp, npairs, nsplit, h, tp, lane, tid, m, l, o, qkv, HQ, HKV, vs, out,
                           (int*)(sm + OFF_BAR + 16 * ST));
  else if (tp == 0)
    write_partials<C>(ws_acc, ws_m, ws_l, b, s, nsplit, hp, npairs, h, mt, lane, m, l, o);
  ATTN_TRACE_AT(5);
}



// --- stream-K decode with its split merge in-kernel ---
DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV float ldcg(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
  return v;
}
DEV float4 ldcg4(const float* p) {
  float4 v;
  asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
  return v;
}
// One merger CTA's share of request b's output (decode: 16 query rows of KV pair hp): rows [r_lo, r_lo + nr) over the
// request's nparts partials (slots slot0 .. slot0 + nparts - 1), as _combine_p does (max-shifted FP32 sums, BF16 round,
// rmsnorm, x sigmoid(gate)). It first waits for the request's nparts arrivals (arrive[g] >= nparts, thread 0 polls),
// counts its departure, and the last of the request's kb mergers resets both counters for the next call.
// Passes of up to NTHR / 16 rows; item = (row, 4 dims), SG = NTHR / items split groups; each thread folds every SG-th
// partial, U at a time with all U loads in flight; the groups combine through shared memory (scr: NTHR x 6 floats).
template <int NTHR, int U>
DEV void dsk_merge(int* __restrict__ arrive, int* __restrict__ depart, int g, int kb, int nparts, int slot0, int b,
                   int hp, int npairs, int r_lo, int nr, int HQ, int HKV, const float* __restrict__ ws_acc,
                   const float* __restrict__ ws_m, const float* __restrict__ ws_l, float vs,
                   const bf16_t* __restrict__ qkv, bf16_t* __restrict__ out, int tid, float* scr, int* sh) {
  constexpr int G = 8, ROWS = 16, RC = NTHR / 16;  // L = 1: the pair's 2 x 8 query rows; RC rows per pass
  const int64_t ROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  auto row_of = [&](int rc, int& it, int& sg, int& SG, int& items) {  // pass rc: this thread's (row, 4 dims) item
    items = min(RC, nr - rc) * 16, SG = max(1, NTHR / items), it = tid % items, sg = tid / items;
    return r_lo + rc + (it >> 4);
  };
  int it, sg, SG, items;
  int r = row_of(0, it, sg, SG, items);
  uint2 gr = make_uint2(0, 0);
  if (sg == 0) gr = *(const uint2*)(qkv + b * ROW + (HQ + 2 * HKV + (hp * 2 + r / G) * G + r % G) * 64 + (it & 15) * 4);
  if (tid == 0) {  // gate prefetched (pass 0): now wait for the request's partials
    while (ld_acquire(arrive + g) < nparts) __nanosleep(20);
    *(volatile int*)sh = atomicAdd(depart + g, 1);  // its round trip overlaps the merge
  }
  __syncthreads();
  for (int rc = 0; rc < nr; rc += RC) {
    if (rc) {
      __syncthreads();  // the previous pass's scr reads are done
      r = row_of(rc, it, sg, SG, items);
      if (sg == 0) gr = *(const uint2*)(qkv + b * ROW + (HQ + 2 * HKV + (hp * 2 + r / G) * G + r % G) * 64 + (it & 15) * 4);
    }
    const int d0 = (it & 15) * 4, hq = (hp * 2 + r / G) * G + r % G;
    const int64_t w0 = ((int64_t)slot0 * npairs + hp) * ROWS + r, ws = (int64_t)npairs * ROWS;
    float mx = NEG_INF, den = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
    if (sg < SG) {
      for (int s0 = sg; s0 < nparts; s0 += U * SG) {
        float mv[U], lv[U];
        float4 av[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {  // all U partials' loads in flight together
          const int q = s0 + u * SG;
          const int64_t w = w0 + (int64_t)min(q, nparts - 1) * ws;
          mv[u] = ldcg(ws_m + w);
          lv[u] = ldcg(ws_l + w);
          av[u] = ldcg4(ws_acc + w * 64 + d0);
          if (q >= nparts) mv[u] = NEG_INF;
        }
        float cm = mx;
#pragma unroll
        for (int u = 0; u < U; ++u) cm = fmaxf(cm, mv[u]);
        const float cu = cm == NEG_INF ? 0.f : cm, f = mx == NEG_INF ? 0.f : ex2(mx - cu);
        den *= f;
        o.x *= f;
        o.y *= f;
        o.z *= f;
        o.w *= f;
#pragma unroll
        for (int u = 0; u < U; ++u) {
          const float a = mv[u] == NEG_INF ? 0.f : ex2(mv[u] - cu);
          den += lv[u] * a;
          o.x += av[u].x * a;
          o.y += av[u].y * a;
          o.z += av[u].z * a;
          o.w += av[u].w * a;
        }
        mx = cm;
      }
    }
    if (SG > 1) {  // fold the split groups
      float* e = scr + tid * 6;
      e[0] = mx, e[1] = den, e[2] = o.x, e[3] = o.y, e[4] = o.z, e[5] = o.w;
      __syncthreads();
      if (sg == 0) {
        for (int q = 1; q < SG; ++q) {
          const float* f2 = scr + (q * items + it) * 6;
          const float m2 = f2[0], mn = fmaxf(mx, m2), mu = mn == NEG_INF ? 0.f : mn;
          const float a1 = mx == NEG_INF ? 0.f : ex2(mx - mu), a2 = m2 == NEG_INF ? 0.f : ex2(m2 - mu);
          den = den * a1 + f2[1] * a2;
          o.x = o.x * a1 + f2[2] * a2;
          o.y = o.y * a1 + f2[3] * a2;
          o.z = o.z * a1 + f2[4] * a2;
          o.w = o.w * a1 + f2[5] * a2;
          mx = mn;
        }
      }
    }
    if (sg == 0)  // threads 0..items-1: each row's 16 items are 16 lanes of one warp
      dsk_out(o, den, gr, vs, out + ((int64_t)b * HQ + hq) * 64 + d0, 0xffffu << (tid & 16));
  }
  if (tid == 0 && *(volatile int*)sh == kb - 1) {  // the request's last merger: every merger is past the wait
    arrive[g] = 0;
    depart[g] = 0;
  }
}

// Decode, stream-K: one wave of W = gridDim.x CTAs per KV-head pair. The requests' tiles laid end to end
// (a request with no cached token still counts one tile, for its new token) are cut into W equal runs, so every CTA
// streams the same number of tiles whatever the lengths; a run that crosses request boundaries is one segment per
// request, each the attn_d body (prologue, ring loop, token-part merge, partials). Partials of (CTA w, request b) go to
// slot w + b of nsplit = W + B - 1 (unique: runs and request ranges are both monotone). B <= 32 (one warp scans).
// RED (FAST, box 4): the requests' rows merge by red_merge (ws_acc = its acc, arrive = its tickets) instead of the
// partials + mergers; 1: the request's last ticket finalizes, 2: adds only, red_fin (a PDL dependent) finalizes.
template <int BN, int ST, int NW, int MINB, int RED = 0, int PG = 0>  // web-attn PG64 (ATT-T84): PG 0 = runtime page
__global__ void __launch_bounds__(NW * 32)
    __maxnreg__(65536 / (MINB * NW * 32) / 8 * 8 > 255 ? 255 : 65536 / (MINB * NW * 32) / 8 * 8)
        attn_dsk(ATTN_ARGS, int B, bf16_t* __restrict__ out, int* __restrict__ arrive,
                 int* __restrict__ depart) {
  using C = Cfg<1, BN, ST, NW>;
  constexpr int TOK = BN / NW;  // tokens each warp loads per tile
  static_assert(TOK % 4 == 0 && C::NMT == 1, "decode layout");
  constexpr int OFF_BAR = C::OFF_IDX;
  static_assert(16 * ST <= 128, "barrier area");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((128u - (su32(sm_raw) & 127u)) & 127u);
  uint8_t* ring = sm;
  uint8_t* vh = sm + C::OFF_VH;
  uint8_t* qs = sm + C::OFF_Q;
  uint8_t* nk = sm + C::OFF_NK;
  uint8_t* nvh = sm + C::OFF_NV;
  const uint32_t ring0 = su32(ring), full0 = ring0 + OFF_BAR, empty0 = full0 + ST * 8;
  const int w = blockIdx.x, W = gridDim.x, hp = blockIdx.z, npairs = gridDim.z, nsplit = W + B - 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int64_t KVROW = (int64_t)HKV * 64;
  ATTN_TRACE_AT(0);
  if constexpr (RED == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // red_fin may launch early
  const float ks = *ksp, vs = *vsp;
  // every warp scans the requests' tile counts over its lanes (inclusive ends)
  const int sq = lane < B ? seq_lens[lane] : 0;
  const int tl = lane < B ? max(1, (sq + BN - 1) / BN) : 0;
  int inc = tl;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int y = __shfl_up_sync(0xffffffffu, inc, d);
    if (lane >= d) inc += y;
  }
  const int TT = __shfl_sync(0xffffffffu, inc, 31);
  const int We = min(W, TT);  // CTAs with a run (one tile at least)
  if (w >= We) return;
  const int x0 = (int)((int64_t)w * TT / We), x1 = (int)((int64_t)(w + 1) * TT / We);
  auto owner = [&](int x) { return (int)(((int64_t)(x + 1) * We - 1) / TT); };  // the CTA whose run holds tile x
  const int b0 = __popc(__ballot_sync(0xffffffffu, lane < B && inc <= x0));  // requests ending at or before x0
  const int ch = lane & 7;
  const uint8_t* kbase = kc + hp * 128 + ch * 16;
  const uint8_t* vbase = vc + hp * 128 + ch * 16;
  const uint32_t kvrow = (uint32_t)KVROW;
  const int h = warp / C::WPH, tp = warp % C::WPH, mt = 0;
  const float scale = scale_base * ks;
  for (int b = b0; b < B; ++b) {
    const int pe = __shfl_sync(0xffffffffu, inc, b), tn = __shfl_sync(0xffffffffu, tl, b), pb = pe - tn;
    if (pb >= x1) break;
    const int seq = __shfl_sync(0xffffffffu, sq, b);
    const int ta = max(x0, pb) - pb, tb = min(x1, pe) - pb;  // this CTA's tiles of request b
    const int start = ta * BN;
    const int n = max(0, min(tb * BN, seq) - start);
    const bool last = tb == tn;
    const int ntiles = (n + BN - 1) / BN;
    QChunks<C> qch;
    q_load<C>(qch, qkv, b, hp, HQ, HKV, tid);
    const int64_t prow = (int64_t)b * pts;
    auto rows = [&](int u) {
      const int j = u * BN + warp * TOK + lane;
      return (lane < TOK && j < n) ? pt[prow + ((PG ? PG : page) == 1 ? start + j : (start + j) / (PG ? PG : page))] : 0;
    };
    int r0s[ST + 1];
#pragma unroll
    for (int u = 0; u <= ST; ++u) r0s[u] = rows(u);
    if (tid == 0) {
      for (int i = 0; i < ST; ++i) {
        if (b != b0) {  // a later segment: every wait and arrival on these is behind the previous segment's barrier
          asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(full0 + i * 8) : "memory");
          asm volatile("mbarrier.inval.shared::cta.b64 [%0];" ::"r"(empty0 + i * 8) : "memory");
        }
        mbar_init(full0 + i * 8, C::NT);
        mbar_init(empty0 + i * 8, C::NT);
      }
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    q_store<C>(qch, qs, tid);
    if (last) new_tokens<1>(qkv, cache_loc, kc, vc, ks, vs, b, hp, HQ, HKV, nk, nvh, tid, C::NT);
    __syncthreads();
    auto issue = [&](int u, int sl, int raw) {
      const uint32_t sb = ring0 + sl * C::TILE;
#pragma unroll
      for (int i = 0; i < TOK / 4; ++i) {
        const int tok = warp * TOK + i * 4 + (lane >> 3);
        uint32_t row = __shfl_sync(0xffffffffu, raw, i * 4 + (lane >> 3));
        if ((PG ? PG : page) != 1) row = row * (PG ? PG : page) + (start + u * BN + tok) % (PG ? PG : page);
        const uint64_t off = (uint64_t)row * kvrow;
        const uint32_t d = sb + sw128(tok, ch);
        const int z = u * BN + tok < n ? 16 : 0;
        cp16(d, kbase + off, z);
        cp16(d + BN * 128, vbase + off, z);
      }
      cp_arrive(full0 + sl * 8);
    };
#pragma unroll
    for (int u = 0; u < ST; ++u)
      if (u < ntiles) issue(u, u, r0s[u]);
    int rows_next = r0s[ST];
    if (b == b0) ATTN_TRACE_AT(1);
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(su32(qs + h * C::QROWS * 128 + sw128((lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4))),
            qa[k2][0], qa[k2][1], qa[k2][2], qa[k2][3]);
    float o[8][4];
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
    float m[2] = {NEG_INF, NEG_INF}, lacc[4] = {0.f, 0.f, 0.f, 0.f};  // FP8 P.V row-sum fragment
    int slot = 0;
    uint32_t phase = 0;  // = (t / ST) & 1
    for (int t = 0; t < ntiles; ++t) {
      if (t >= 1) {  // every thread is done with tile t - 1 (its slot, and the warp's BF16 V scratch this tile rewrites)
        const int ps = slot == 0 ? ST - 1 : slot - 1;
        if (t + ST - 1 < ntiles) {  // refill that slot
          const int cur = rows_next;  // loaded a whole tile ago
          rows_next = rows(t + ST);
          mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
          issue(t + ST - 1, ps, cur);
        } else {  // the last ST - 1 tiles refill nothing; the wait still orders the previous tile's P.V reads
          mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
        }
      }
      mbar_wait(full0 + slot * 8, phase);
      if (t == 0 && b == b0) ATTN_TRACE_AT(2);
      const uint8_t* kt = ring + slot * C::TILE;
      const int nv = n - t * BN;
      if (nv >= BN)
        tile_step<C, C::TPN, true, 0>(kt, kt + BN * 128, vh, tp * C::TPN, nv, h, mt, lane, 0, qa, scale, m, lacc, o);
      else
        tile_step<C, C::TPN, true, 1>(kt, kt + BN * 128, vh, tp * C::TPN, nv, h, mt, lane, 0, qa, scale, m, lacc, o);
      mbar_arrive(empty0 + slot * 8);
      if (++slot == ST) {
        slot = 0;
        phase ^= 1;
      }
    }
    ATTN_TRACE_AT(3);
    __syncthreads();  // ring free for the merge scratch
    o_natural(o, lane);  // FP8 P.V: O's columns back in dim order
    // FP8 P.V: O and the row sums back to the units of the new-token tile and the merge (exact)
#pragma unroll
    for (int dn = 0; dn < 8; ++dn)
#pragma unroll
      for (int e = 0; e < 4; ++e) o[dn][e] *= P8_UNIT;
    float l[2] = {(lane & 3) == 0 ? lacc[0] * P8_UNIT : 0.f, (lane & 3) == 0 ? lacc[2] * P8_UNIT : 0.f};
    if (last && tp == 0) tile_step<C, 16, false, 2>(nk, nullptr, nvh, 0, 1, h, mt, lane, 0, qa, scale, m, l, o);
    quad_sum(l);
    if constexpr (C::NTP > 1) {  // merge the token parts of each head through shared memory
      float* scr = (float*)ring;
      constexpr int SLOT = 16 * 64 + 32;
      const int r0 = lane >> 2, c0 = (lane & 3) * 2;
      if (tp > 0) {
        float* p = scr + (h * (C::NTP - 1) + tp - 1) * SLOT;
        if ((lane & 3) == 0) {
          p[r0] = m[0], p[r0 + 8] = m[1], p[16 + r0] = l[0], p[16 + r0 + 8] = l[1];
        }
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
          *(float2*)(p + 32 + r0 * 64 + dn * 8 + c0) = make_float2(o[dn][0], o[dn][1]);
          *(float2*)(p + 32 + (r0 + 8) * 64 + dn * 8 + c0) = make_float2(o[dn][2], o[dn][3]);
        }
      }
      __syncthreads();
      if (tp == 0) {
        for (int t2 = 1; t2 < C::NTP; ++t2) {
          const float* p = scr + (h * (C::NTP - 1) + t2 - 1) * SLOT;
#pragma unroll
          for (int hf = 0; hf < 2; ++hf) {
            const int r = r0 + hf * 8;
            const float m2 = p[r], l2 = p[16 + r];
            const float mn = fmaxf(m[hf], m2), mu = mn == NEG_INF ? 0.f : mn;
            const float a = ex2(m[hf] - mu), a2 = ex2(m2 - mu);
            m[hf] = mn;
            l[hf] = l[hf] * a + l2 * a2;
#pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
              const float2 v = *(const float2*)(p + 32 + r * 64 + dn * 8 + c0);
              o[dn][hf * 2] = o[dn][hf * 2] * a + v.x * a2;
              o[dn][hf * 2 + 1] = o[dn][hf * 2 + 1] * a + v.y * a2;
            }
          }
        }
      }
    }
    if constexpr (RED) {
      const int nb = owner(pe - 1) - owner(pb) + 1;  // the request's CTAs, one ticket each
      red_merge<C, RED == 1>(ws_acc, arrive, b, hp, npairs, nb, h, tp, lane, tid, m, l, o, qkv, HQ, HKV, vs, out,
                             (int*)(sm + OFF_BAR + 16 * ST));
    } else {
      if (tp == 0) write_partials<C>(ws_acc, ws_m, ws_l, 0, w + b, nsplit, hp, npairs, h, mt, lane, m, l, o);
      __syncthreads();  // every warp's partial stores are issued; the ring is free
      const int g = b * npairs + hp;
      if (tid == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(arrive + g) : "memory");
      // the request's CTAs: wf .. wl; mergers = those whose run ends inside it (wl only when it runs on), or a lone one
      const int wf = owner(pb), wl = owner(pe - 1), nb = wl - wf + 1;
      const bool on = x1 > pe;  // this CTA's run continues past request b
      if (!on || nb == 1) {
        const int mb = nb == 1 ? 1 : nb - ((int)((int64_t)(wl + 1) * TT / We) > pe ? 1 : 0);
        int kb = min(mb, 16);
        const int R = (16 + kb - 1) / kb;
        kb = (16 + R - 1) / R;
        const int idx = w - wf;
        if (idx < kb)
          dsk_merge<NW * 32, 16>(arrive, depart, g, kb, nb, wf + b, b, hp, npairs, idx * R, min(16, idx * R + R) - idx * R,
                                 HQ, HKV, ws_acc, ws_m, ws_l, vs, qkv, out, tid, (float*)ring,
                                 (int*)(sm + OFF_BAR + 16 * ST));
      }
    }
    __syncthreads();  // the next segment reuses the ring (merge scratch), the queries and the barriers
  }
  ATTN_TRACE_AT(5);
}



// box 9 mk_combc: _combine_p as CUDA for verify full at 8 / 16 splits; same operations and order as Triton's PTX.
DEV float cb_ex2ftz(float x) { float r; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float cb_ex2(float x) { float r; asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float cb_div(float a, float b) { float r; asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b)); return r; }
DEV float cb_rsq(float x) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x)); return r; }
DEV float cb_bf(float x) {  // round to BF16 (nearest even) and widen back
  unsigned short h;
  asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(h) : "f"(x));
  return __uint_as_float((unsigned)h << 16);
}

template <int NS, int W = 1>  // web-attn COMBW: W warps per CTA, each warp one (token, head) as before; W 1 = today's
__global__ void __launch_bounds__(32 * W) comb_p(const bf16_t* __restrict__ qkv, const float* ws_acc, const float* ws_m,
    const float* ws_l, const float* v_scale_p, bf16_t* __restrict__ out, int L, int HQ, int HKV, int BLOCK_M) {
  static_assert(NS == 8 || NS == 16, "comb_p: 8 or 16 splits");
  constexpr int D = 64, KVT = 2, R = NS / 2;  // R: rows (splits) per lane
  constexpr unsigned F = 0xffffffffu;
  const int lane = W == 1 ? (int)threadIdx.x : (int)(threadIdx.x & 31u), t = blockIdx.x,  // web-attn COMBW
            hq = W == 1 ? (int)blockIdx.y : (int)blockIdx.y * W + (int)(threadIdx.x >> 5);
  const int G = HQ / HKV, P = HKV / KVT, b = t / L, j = t % L, h = hq / G;
  const int r = (h % KVT) * G * L + j * G + hq % G;
  const int rg = lane >> 4, cq = lane & 15, e = lane % NS;
  // the gate's 4 columns of this lane: written before attn_vq started, so read before the wait, through L2
  const uint2 gv = __ldcg((const uint2*)(qkv + (int64_t)t * ((2 * HQ + 2 * HKV) * D) + (HQ + 2 * HKV + hq) * D + 4 * cq));
  asm volatile("griddepcontrol.wait;" ::: "memory");  // PDL: attn_vq's partials are complete
  const int w0 = (b * NS * P + h / KVT) * BLOCK_M + r, ws = P * BLOCK_M;  // w(s) = w0 + s * ws
  float mr[R], a[R][4];
#pragma unroll
  for (int k = 0; k < R; ++k) {  // rows rg + 2k: all loads in one round
    const int w = w0 + (rg + 2 * k) * ws;
    mr[k] = ws_m[w];
    const float4 v = *(const float4*)(ws_acc + (int64_t)w * D + 4 * cq);
    a[k][0] = v.x; a[k][1] = v.y; a[k][2] = v.z; a[k][3] = v.w;
  }
  const int we = w0 + e * ws;
  const float me = ws_m[we], le = ws_l[we], vs = *v_scale_p;
  float mx = me;  // the splits' max (exact in any order)
#pragma unroll
  for (int o = NS / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(F, mx, o));
  float sc[R];
#pragma unroll
  for (int k = 0; k < R; ++k) sc[k] = mr[k] == NEG_INF ? 0.f : cb_ex2ftz(__fsub_rn(mr[k], mx));
  const float se = me == NEG_INF ? 0.f : cb_ex2ftz(__fsub_rn(me, mx));
  // den: lane e's sc * l, butterfly over the NS lanes, its first add fused (Triton's lowering)
  float dn = __fmaf_rn(se, le, __shfl_xor_sync(F, __fmul_rn(se, le), NS / 2));
#pragma unroll
  for (int o = NS / 4; o > 0; o >>= 1) dn = __fadd_rn(dn, __shfl_xor_sync(F, dn, o));
  float o4[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {  // this lane's rows: pairs fma(sc_2q, a_2q, sc_2q+1 * a_2q+1), pairwise tree, then the other row half
    float f[R / 2];
#pragma unroll
    for (int q = 0; q < R / 2; ++q) f[q] = __fmaf_rn(sc[2 * q], a[2 * q][c], __fmul_rn(sc[2 * q + 1], a[2 * q + 1][c]));
    float s;
    if constexpr (R / 2 == 4) s = __fadd_rn(__fadd_rn(f[0], f[1]), __fadd_rn(f[2], f[3]));
    else s = __fadd_rn(f[0], f[1]);
    o4[c] = __fadd_rn(s, __shfl_xor_sync(F, s, 16));
  }
  float o[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) o[c] = cb_bf(__fmul_rn(cb_div(o4[c], dn), vs));  // BF16 round before the RMS statistic
  float q = __fadd_rn(__fmaf_rn(o[0], o[0], __fmul_rn(o[1], o[1])), __fmaf_rn(o[2], o[2], __fmul_rn(o[3], o[3])));
#pragma unroll
  for (int k = 8; k > 0; k >>= 1) q = __fadd_rn(q, __shfl_xor_sync(F, q, k));
  const float rs = cb_rsq(__fadd_rn(cb_div(q, 64.0f), 1e-5f));
  const float g[4] = {__uint_as_float(gv.x << 16), __uint_as_float(gv.x & 0xffff0000u), __uint_as_float(gv.y << 16),
                      __uint_as_float(gv.y & 0xffff0000u)};
  unsigned short y[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const float sg = cb_div(1.0f, __fadd_rn(cb_ex2(__fmul_rn(g[c], __uint_as_float(0xbfb8aa3bu))), 1.0f));
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y[c]) : "f"(__fmul_rn(__fmul_rn(rs, o[c]), sg)));
  }
  if (rg == 0)
    *(uint2*)(out + (int64_t)t * HQ * D + hq * D + 4 * cq) = make_uint2(y[0] | ((unsigned)y[1] << 16), y[2] | ((unsigned)y[3] << 16));
}

}  // namespace fa
"""
_CUDA_SRC = f"#define VQ_NSM {SM_COUNT}\n" + _CUDA_SRC  # box 1 (mk_vqsch.py)
_CUDA_KERNELS = {}


class _LaunchConfig(ctypes.Structure):
    _fields_ = [("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3), ("smem", ctypes.c_uint),
                ("stream", ctypes.c_void_p), ("attrs", ctypes.c_void_p), ("nattrs", ctypes.c_uint)]


class _LaunchAttr(ctypes.Structure):  # CUlaunchAttribute: id, padding, 64-byte value union
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_char * 64)]


_COOP = _LaunchAttr(id=2, value=(1).to_bytes(4, "little") + bytes(60))  # COOPERATIVE: the launch fails unless the
# whole grid is resident at once (attn_dsk's mergers wait for CTAs of their request)



# >>> box4 SCHED-SW MoE (okc/muse_moe_w4a16/box4/msched/mk_msched.py): d32f rowlate: attn_d refill's next page-table read after its issue (statement order).
# Only fa::attn_d<64, 3, 4, 3, 2, 17, 3, 1> compiles with _SCF_EDITS inside _SCF_REGION and _SCF_OPTS appended; every kernel compile in this file goes
# through _scf_cc, which passes every other kernel's source and options through unchanged.
_SCF_NAME = 'fa::attn_d<64, 3, 4, 3, 2, 17, 3, 1>'
_SCF_OPTS = None
_SCF_NAME16 = 'fa::attn_d<64, 3, 4, 3, 2, 4, 4, 1>'  # arch2 RL16: d16 f's instance compiles from the same edit (ft-attn-fence RL16C3: TAPER_C 3's TQ 4 instance; was TQ 5 = c 4)
_SCF_NAME16C1 = 'fa::attn_d<64, 3, 4, 3, 2, 2, 4, 1>'  # ft-attn-b1n FD3TC1: TAPER_C 1's TQ 2 instance gets RL16 too
_SCF_REGION = ('template <int BN, int ST, int NW, int MINB, int RED = 0, int TQ = 0, int KVB = 0, int PG = 0>', 'template <int NTHR, int U>')
_SCF_EDITS = [(r'''        const int cur = rows_next;  // loaded a whole tile ago
        rows_next = rows(t + ST);
        mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
        issue(t + ST - 1, ps, cur);
''', r'''        const int cur = rows_next;  // loaded a whole tile ago
        mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
        issue(t + ST - 1, ps, cur);
        rows_next = rows(t + ST);  // box4 SCHED-FULL rowlate: the next refill's rows read after this issue
''', 1)]


def _scf_src(src):
    if not _SCF_EDITS:
        return src
    a = src.index(_SCF_REGION[0])
    b = src.index(_SCF_REGION[1], a)
    body = src[a:b]
    for old, new, n in _SCF_EDITS:
        assert body.count(old) == n, ('SCHED-SW anchor', old[:60], body.count(old), n)
        body = body.replace(old, new)
    return src[:a] + body + src[b:]


def _scf_cc(src, name, compute_capability=None, cuda_include_dirs=None, nvcc_options=None):
    if name in (_SCF_NAME, _SCF_NAME16, _SCF_NAME16C1):  # box4 SCHED-SW: the target instances only (arch2 RL16: + d16 f; FD3TC1: + c 1's)
        src, nvcc_options = _scf_src(src), (list(nvcc_options or []) + list(_SCF_OPTS or [])) or None
    if name in ('fb::dechs2_c<8, 2, 9, true, true, 16, 2, 2048, 240>', 'fb::dechs2_c<8, 2, 9, true, true, 16, 2, 2048, 240, 0, 0, 0, 1>', 'fb::dechs2_c<8, 2, 9, true, true, 16, 2, 2048, 240, 0, 0, 0, 2>', 'fb::dechs2_c<8, 2, 9, true, true, 16, 2, 2048, 240, 0, 0, 0, 3>', 'fb::dechs2_c<8, 2, 9, true, true, 16, 2, 2048, 240, 0, 0, 0, 4>', 'fb::dechs2_c<8, 2, 9, true, true, 16, 2, 2048, 240, 0, 0, 0, 5>') and not any(o.startswith('--maxrregcount') for o in nvcc_options or []):  # ft-attn-b1prep B1-LOT2: an arm's own cap wins
        nvcc_options = list(nvcc_options or []) + ['--maxrregcount=168']
    return torch.cuda._compile_kernel(src, name, compute_capability, cuda_include_dirs, nvcc_options)
# <<< box4 SCHED-SW MoE

def _cuda_kernel(name, smem):
    """The compiled kernel (NVRTC, sm_90a, once per process, as v5d) with at least smem bytes of dynamic shared memory."""
    k = _CUDA_KERNELS.get(name)
    if k is None:
        k = _CUDA_KERNELS[name] = [_scf_cc(_CUDA_SRC, name, compute_capability="90a"), 0]
    if smem > k[1]:
        k[0].set_shared_memory_config(smem)
        k[1] = smem
    return k


_PDL = _LaunchAttr(id=6, value=(1).to_bytes(4, "little") + bytes(60))  # PROGRAMMATIC_STREAM_SERIALIZATION (box 4)


def _cuda_launch(name, grid, block, args, smem, coop=False, pdl=False):
    """Compile (once) and launch a kernel on the current stream: tensors pass as pointers, ints as int32, floats as
    float32. A cooperative launch returns the driver's code (0: launched) instead of asserting, so its caller can fall
    back."""
    k = _cuda_kernel(name, smem)
    keep = [ctypes.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else ctypes.c_float(x) if isinstance(x, float)
            else ctypes.c_int(x) for x in args]
    params = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in keep])
    cfg = _LaunchConfig((ctypes.c_uint * 3)(*grid), (ctypes.c_uint * 3)(*block), smem,
                        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                        ctypes.cast(ctypes.byref(_COOP if coop else _PDL), ctypes.c_void_p) if coop or pdl else None,
                        1 if coop or pdl else 0)
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg), k[0].func, params, None)
    if coop:
        return rc
    if rc != 0 and pdl:  # fresh-attn LFB: a refused PDL attribute: the same launch without it
        cfg.attrs, cfg.nattrs = None, 0
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg), k[0].func, params, None)
    assert rc == 0, f"cuLaunchKernelEx({name}) failed: {rc}"


def _cuda_ok(cfg):
    return (CUDA_FULL and cfg["window"] == 0 and cfg["q_len"] in (1, 8) and cfg["head_dim"] == 64
            and cfg["num_kv_heads"] % 2 == 0 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"])


def _cuda_splits(B, npairs, span, bn, per_sm, split_tokens=None, min_splits=None, min_per_request=None):
    """Splits per request (shapes only): whole waves of resident CTAs (floor, no partial wave) of about
    C_SPLIT_TOKENS tokens each, with enough waves for C_MIN_SPLITS_PER_REQUEST, and at least C_MIN_SPLITS CTAs
    (the three overridable, for verify's own sizes)."""
    split_tokens = C_SPLIT_TOKENS if split_tokens is None else split_tokens
    min_splits = C_MIN_SPLITS if min_splits is None else min_splits
    min_per_request = C_MIN_SPLITS_PER_REQUEST if min_per_request is None else min_per_request
    slots = SM_COUNT * per_sm
    waves = max(1, round(B * npairs * span / (slots * split_tokens)),
                triton.cdiv(min_per_request * B * npairs, slots))  # enough whole waves for the floor
    nsplit = max(waves * slots // (B * npairs), triton.cdiv(min_splits, B * npairs))
    return max(1, min(nsplit, triton.cdiv(span, bn)))


_DSK_CNT = {}
_DSK_OK = {}
_DSK_ACC = {}


def _red_fin(acc, data, out, n):
    """RED == 2: red_fin, one CTA per (request, KV pair), a PDL dependent of the decode kernel just launched."""
    cfg = data["config"]
    _cuda_launch("fa::red_fin", (n, 1, 1), (128, 1, 1),
                 [acc, data["qkv"], data["v_scale"], out, cfg["num_q_heads"], cfg["num_kv_heads"],
                  cfg["num_kv_heads"] // 2], 0, pdl=True)


def _red_bufs(dev, n):
    """red_merge's acc [n = requests x pairs][16][68] FP32 and its tickets (int32), zeroed once; every call leaves both
    zero (the counters' contract in _cuda_dsk: calls on a device run one at a time)."""
    acc, cnt = _DSK_ACC.get(dev), _DSK_CNT.get(dev)
    if acc is None or acc.numel() < n * 16 * 68:
        acc = _DSK_ACC[dev] = torch.zeros(max(n, 512) * 16 * 68, dtype=torch.float32, device=dev)  # 2.2 MB: no regrowth under captured graphs
    if cnt is None or cnt.numel() < 2 * n:
        cnt = _DSK_CNT[dev] = torch.zeros(max(2 * n, 4096), dtype=torch.int32, device=dev)
    return acc, cnt


def _dsk_kernel(pg=0):
    bn, st, nw, minb = CUDA_DECODE
    # attn_dsk's shared memory = attn_d's: 128 B alignment slack, ring, BF16 V, queries, new keys, new values, mbarriers
    smem = 128 + st * bn * 256 + bn * 256 + 2 * 16 * 128 + 16 * 128 + 16 * 256 + 128
    if pg:  # web-attn PG64: the page-64 instance (every argument written out so PG lands last)
        return f"fa::attn_dsk<{bn}, {st}, {nw}, {minb}, {int(DSK_RED)}, {pg}>", nw * 32, smem, minb
    return f"fa::attn_dsk<{bn}, {st}, {nw}, {minb}{f', {int(DSK_RED)}' if DSK_RED else ''}>", nw * 32, smem, minb


def _dsk_grid(dev):
    """CTAs per KV pair of attn_dsk's one wave on device dev (SMs x CTAs per SM), or 0 when the grid cannot be resident
    at once there. attn_dsk's mergers wait for other CTAs of their request, so the whole grid must be co-resident; its
    launch is cooperative (the driver refuses a grid that cannot be) and this check avoids that path beforehand.
    Occupancy math at (64, 3, 4, 3): 128 threads, registers capped at 65536 / (3 x 128) rounded down to 8 = 168
    (3 x 128 x 168 = 64,512 <= 65,536), shared memory 76,032 B + 1 KB the system reserves per CTA = 77,056 B
    (3 x 77,056 = 231,168 <= 233,472 B per SM): 3 CTAs per SM, 396 on a 132-SM H200. Both numbers are asked of the
    driver per device (cuOccupancyMaxActiveBlocksPerMultiprocessor, the device's SM count), not assumed; a failed query
    counts as "cannot" (v5d)."""
    key = dev.index if dev.index is not None else torch.cuda.current_device()
    w = _DSK_OK.get(key)
    if w is None:
        name, threads, smem, minb = _dsk_kernel()
        with torch.cuda.device(key):
            k = _cuda_kernel(name, smem)
            n = ctypes.c_int()
            rc = torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(n), k[0].func, threads, ctypes.c_size_t(smem))
        w = _DSK_OK[key] = torch.cuda.get_device_properties(key).multi_processor_count * minb \
            if rc == 0 and n.value >= minb else 0
    return w


def _cuda_dsk(data):
    """Decode as one wave of stream-K CTAs (attn_dsk) that also merge the splits: no combine launch. Returns None
    (the caller takes the v5d path) when the device cannot hold the wave or the cooperative launch is refused.
    Contract: the arrive / depart counters are one buffer per device, zeroed once (by the first call, normally the
    warm-up before any graph capture) and returned to 0 by every call. Calls on a device must therefore run one at a
    time (stream-ordered, as the harness and a model's layer loop do); two calls overlapping on different streams, or
    two graphs replaying at once, would share the counters and must not happen. (Keying the counters by stream instead
    put a zero-fill node into captured graphs: +1.5 us per d32 call.)"""
    cfg = data["config"]
    B, hq, hkv, D = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    qkv, pt, page = data["qkv"], data["page_table"], cfg["page_size"]
    npairs = hkv // 2
    dev = qkv.device
    name, threads, smem, minb = _dsk_kernel((64 if ATTN_PG64 and page == 64 else 1 if ATTN_PG1 and page == 1 and B >= ATTN_PG1_MIN_B else 0))  # web-attn PG64 / PG1-D; arch2 B >= ATTN_PG1_MIN_B
    w = _dsk_grid(dev) // npairs  # one wave
    if w == 0:
        return None
    nsplit = w + B - 1  # partial slots (CTA w, request b) -> w + b
    if DSK_RED:
        ws_acc, _ = _red_bufs(dev, B * npairs)
        ws_m = ws_l = ws_acc
    else:
        ws_m = torch.empty((1, nsplit, npairs, 16), dtype=torch.float32, device=dev)
        ws_l = torch.empty_like(ws_m)
        ws_acc = torch.empty((1, nsplit, npairs, 16, D), dtype=torch.float32, device=dev)
    out = torch.empty((B, 1, hq * D), dtype=torch.bfloat16, device=dev)
    cnt = _DSK_CNT.get(dev)  # arrive | depart per (request, pair), see the contract above
    if cnt is None or cnt.numel() < 2 * B * npairs:
        cnt = _DSK_CNT[dev] = torch.zeros(max(2 * B * npairs, 4096), dtype=torch.int32, device=dev)
    rc = _cuda_launch(name, (w, 1, npairs), (threads, 1, 1),
                      [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"],
                       data["v_cache"], data["k_scale"], data["v_scale"], ws_acc, ws_m, ws_l, hq, hkv,
                       float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E), B, out, cnt, cnt[B * npairs:]], smem,
                      coop=True)
    if rc != 0:  # refused (e.g. fewer SMs available than the device reports): v5d from now on
        _DSK_OK[dev.index if dev.index is not None else torch.cuda.current_device()] = 0
        return None
    if DSK_RED == 2:
        _red_fin(ws_acc, data, out, B * npairs)
    return out


TAPER_C = 1  # ft-attn-b1n FD3TC1: c 1 at d16 f (TQ 2, RL16 kept by _SCF_NAME16C1; the bank's c 3 = TQ 4); attn-b32 TAPER: decode chunks fall linearly in dispatch order, first / last = (G + c) / (1 + c); None = off
             # ft-attn-fence TAPER-RT (exp #5959 / Modal #986): 3 (was 4) at d16 f: -0.426 / -0.368 us vs off, -0.295 / -0.399 vs off_dup, FP64 PASS
TAPER_G = None  # splits per request under TAPER (None: _cuda_splits' count, whole waves)
TAPER_OVER_DSK = True  # True: decode at DSK_MIN_B..32 runs attn_d + TAPER instead of attn_dsk (d32 full -1.7 us)
TAPER_C_DSK = 16  # c on those dsk shapes (G37 c16..c24 measured best at d32 full)
TAPER_MIN_BP = 8  # TAPER only for grids of at least this many (request, KV pair)s and more than one wave


def _taper_c(B, npairs, nsplit, minb, dsk_shape=False):
    """TAPER's c for this decode grid (shapes only), or None: multi-wave grids of >= TAPER_MIN_BP requests x pairs;
    TAPER_C_DSK on the shapes attn_dsk would take (TAPER_OVER_DSK)."""
    if TAPER_C is None or not D_RED or B * npairs < TAPER_MIN_BP or B * npairs * nsplit <= SM_COUNT * minb:
        return None
    return int(TAPER_C_DSK if dsk_shape and TAPER_OVER_DSK else TAPER_C)


CUDA_COMBINE_PDL = True  # the combine as a programmatic dependent of the CUDA attention kernel
COMBW_W16 = 1  # web-attn COMBW: warps per fa::comb_p CTA at 16 splits (v16 f); 1 = today's one-warp CTAs (8 read +0.095 us, #3556)
COMBW_W8 = 8  # web-attn COMBW: the same at 8 splits (v32 f); arch2 mk_combw8.py: 8 by #3556's v32 f cell (-0.87 / -0.83 us, both orders)
COMBC = True  # box 9 mk_combc: verify full's combine at 8 / 16 splits as fa::comb_p (False: Triton _combine_p)
CUDA_COMBINE_PDL_VERIFY_MAX_B = 32  # verify above this is two waves of attn_vq: PDL measured +0.4 us at B32


def _kvb_for(B):
    """attn_d's row order for a decode batch of B requests (arch mk_kvbsel.py): ATTN_D_KVB_SMALL_B's value at B <= its
    bound, else ATTN_D_KVB; 0 / None keep today's path."""
    small = ATTN_D_KVB_SMALL_B
    return small[1] if ATTN_D_KVB and small and B <= small[0] else ATTN_D_KVB


def _cuda_full(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    hq, hkv, D, page = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"], cfg["page_size"]
    qkv, pt = data["qkv"], data["page_table"]
    span = pt.shape[1] * page  # most positions any request can attend
    npairs = hkv // 2
    if (L == 1 and CUDA_DSK and not (TAPER_OVER_DSK and TAPER_C is not None) and npairs == 1 and DSK_MIN_B <= B <= 32
            and span >= DSK_MIN_SPAN and _dsk_grid(qkv.device)):
        out = _cuda_dsk(data)
        if out is not None:
            return out
    if L == 1:
        bn, st, nw, minb = CUDA_DECODE if B * npairs > 2 else CUDA_DECODE_SMALL
        nsplit = _cuda_splits(B, npairs, span, bn, minb)  # minb = the launch bound = resident CTAs per SM
        # = attn_d's shared memory: ring, BF16 V, queries, new keys, new values, mbarriers (+128 B alignment slack)
        smem = 128 + st * bn * 256 + bn * 256 + 2 * 16 * 128 + 16 * 128 + 16 * 256 + 128
        name, threads = f"fa::attn_d<{bn}, {st}, {nw}, {minb}{f', {int(D_RED)}' if D_RED else ''}>", nw * 32
        if ATTN_D_KVB:  # arch KVB (mk_kvb.py): rows in address-bucket order
            name = f"fa::attn_d<{bn}, {st}, {nw}, {minb}, {int(D_RED)}, 0, {int(_kvb_for(B))}>"
        grid = (nsplit, B, npairs)
        tc = _taper_c(B, npairs, nsplit, minb, npairs == 1 and DSK_MIN_B <= B <= 32 and span >= DSK_MIN_SPAN)
        if tc is not None:  # attn-b32 TAPER: generation-major grid, chunks shrinking in dispatch order
            nsplit = TAPER_G or nsplit
            name, grid = f"fa::attn_d<{bn}, {st}, {nw}, {minb}, {int(D_RED)}, {tc + 1}{f', {int(_kvb_for(B))}' if ATTN_D_KVB else ''}>", (B, nsplit, npairs)
        pg = (64 if ATTN_PG64 and page == 64 else 1 if ATTN_PG1 and page == 1 and B >= ATTN_PG1_MIN_B else 0)  # arch2: PG 1 at B >= ATTN_PG1_MIN_B
        if pg:  # web-attn PG64 / PG1-D: attn_d's page-64 / page-1 instance (all 7 arguments, then PG)
            a = name[name.index("<") + 1:-1].split(", ")
            name = "fa::attn_d<" + ", ".join(a + ["0", "0", "0"][len(a) - 4:] + [str(pg)]) + ">"
        if D_RED:  # FAST: the splits merge by red_merge, no workspace and no combine
            acc, cnt = _red_bufs(qkv.device, B * npairs)
            out = torch.empty((B, L, hq * D), dtype=torch.bfloat16, device=qkv.device)
            _cuda_launch(name, grid, (threads, 1, 1),
                         [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"],
                          data["v_cache"], data["k_scale"], data["v_scale"], acc, acc, acc, hq, hkv,
                          float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E), out, cnt], smem)
            if D_RED == 2:
                _red_fin(acc, data, out, B * npairs)
            return out
    else:
        st, minb = CUDA_VERIFY
        bn = 64
        nsplit = _cuda_splits(B, npairs, span, bn, minb)
        maxchunk = triton.cdiv(triton.cdiv(span, nsplit), bn) * bn
        # = attn_v's: ring, BF16 V (2 heads x 2 buffers), queries, new keys, new values, row-sum tile, mbarriers, the split's rows
        smem = 1024 + st * bn * 256 + 4 * bn * 128 + 2 * 64 * 64 + 16 * 128 + 16 * 256 + 512 + 128 + maxchunk * 4
        name, threads = f"fa::attn_v<{st}, {minb}, {'true' if CUDA_VERIFY_PINGPONG else 'false'}>", 256
        if CUDA_VERIFY_ROLES == 6:  # verify's own split sizes (B16/B32 at 80K: one wave of longer splits)
            nsplit = _cuda_splits(B, npairs, span, bn, minb, C_V_SPLIT_TOKENS, C_V_MIN_SPLITS, C_V_MIN_SPLITS_PER_REQUEST)
            if 2 * SM_COUNT < nsplit * B * npairs <= 4 * SM_COUNT and B * npairs <= 32:
                one = 2 * SM_COUNT // (B * npairs)  # arch ATT-T5: the whole one-wave split count
                if ATTN_VQ_ONEWAVE == 1 or (ATTN_VQ_ONEWAVE == 2 and nsplit == one + 1):
                    nsplit = one  # v2: one split over a whole wave drops it (B14 19 -> 18; B15 18 -> 17, not halved to 9)
                elif nsplit % 2 == 0:
                    nsplit //= 2  # box 1 (mk_vqrc.py): one wave of longer splits, balanced by attn_vq's schedule
            maxchunk = triton.cdiv(triton.cdiv(span, nsplit), bn) * bn
            vq_sched = SM_COUNT < nsplit * B * npairs <= 2 * SM_COUNT and B * npairs <= 32  # box 1 (mk_vqsch.py)
            if vq_sched:  # attn_vq's one-wave schedule: its largest weighted split
                maxchunk = (triton.cdiv(triton.cdiv(span * 140, nsplit * 100), bn) + 1) * bn
            # ring, queries, new keys, new values, row-sum tile, mbarriers, the split's rows; as many ring slots (up to
            # CUDA_VQ_SLOTS) as keep two CTAs per SM
            vq_smem = lambda S: 1024 + S * bn * 256 + 2 * 64 * 64 + 16 * 128 + 16 * 256 + 512 + 256 + maxchunk * 4
            slots = CUDA_VQ_SLOTS
            while slots > 3 and vq_smem(slots) > SMEM_PER_CTA_2:
                slots -= 1
            smem = vq_smem(slots)
            vq_rch = smem > SMEM_PER_CTA_2  # box 1 (mk_vqrc.py): rows in two halves of what a 4-slot ring leaves
            if vq_rch:
                slots = CUDA_VQ_SLOTS  # box 5 (mk_vq5r.py rch): the full ring with row chunks (was 4)
                smem = vq_smem(slots) - maxchunk * 4 + (SMEM_PER_CTA_2 - vq_smem(slots) + maxchunk * 4) // 512 * 512
            name, threads = (f"fa::attn_vq<{slots}, {'true' if vq_sched else 'false'}, "
                             f"{'true' if vq_rch else 'false'}{', 64' if ATTN_PG64 and page == 64 else ''}>", 384)  # box 1: SCHED, RCH; web-attn PG64
            fd = ATTN_VQ_FD_B16 if B <= 16 else ATTN_VQ_FD  # ft-attn-fence FD3-V16: per-batch FD
            if vq_sched and fd:  # hd-attn FRESHDISC: PG spelled out, then FD
                name = name[:-1] + ("" if ATTN_PG64 and page == 64 else ", 0") + f", {int(fd)}>"
                if VQ_SKEW and B >= VQ_SKEW_MIN_B:  # ft-attn-tab VQ-SKEW: FL 1
                    name = name[:-1] + ", 1>"
                    if VQ_L3:  # claude-attn3 LEVER3: attn_vq L3 after FL
                        name = name[:-1] + f", {int(VQ_L3)}>"
        elif CUDA_VERIFY_ROLES:  # same shared-memory carve-up; 2 CTAs/SM by its launch bound
            knob = {2: 1, 4: 2}.get(CUDA_VERIFY_ROLES, 0)
            name, threads = (f"fa::attn_vp<{st}, {knob}, {'false' if CUDA_VERIFY_ROLES == 1 else 'true'}, "
                             f"{'true' if CUDA_VERIFY_ROLES == 5 else 'false'}>", 384)
    block_m = max(16, 2 * L * hq // hkv)
    dev = qkv.device
    ws_m = torch.empty((B, nsplit, npairs, block_m), dtype=torch.float32, device=dev)
    ws_l = torch.empty_like(ws_m)
    ws_acc = torch.empty((B, nsplit, npairs, block_m, D), device=dev,
                         dtype=torch.bfloat16 if L == 8 and CUDA_VERIFY_ROLES == 6 and not vq_sched else torch.float32)  # BF16 O off SCHED
    _cuda_launch(name, (nsplit, B, npairs), (threads, 1, 1),
                 [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"], data["v_cache"],
                  data["k_scale"], data["v_scale"], ws_acc, ws_m, ws_l, hq, hkv,
                  float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E)]
                 + ([ws_acc, ws_acc] if L == 1 else []), smem)  # attn_d's out / tick: unused without D_RED
    out = torch.empty((B, L, hq * D), dtype=torch.bfloat16, device=dev)
    nsp = triton.next_power_of_2(nsplit)
    pdl = CUDA_COMBINE_PDL and (L == 1 or B <= CUDA_COMBINE_PDL_VERIFY_MAX_B)
    if COMBC and L == 8 and nsplit in (8, 16) and nsp <= COMBINE_SB and D == 64 and ws_acc.dtype == torch.float32:
        w = COMBW_W16 if nsplit == 16 else COMBW_W8  # web-attn COMBW: W warps per CTA, grid (B * L, hq / W)
        w = w if w > 1 and hq % w == 0 else 1
        _cuda_launch(f"fa::comb_p<{nsplit}>" if w == 1 else f"fa::comb_p<{nsplit}, {w}>", (B * L, hq // w, 1), (32 * w, 1, 1),  # box 9 mk_combc
                     [qkv, ws_acc, ws_m, ws_l, data["v_scale"], out, L, hq, hkv, block_m], 0, pdl=pdl)
        return out
    _combine_p[(B * L, hq)](qkv, ws_acc, ws_m, ws_l, data["v_scale"], out, L=L, HQ=hq, HKV=hkv, D=D, NSPLIT=nsplit,
                            NSP=nsp, SB=min(COMBINE_SB, nsp), KVT=2, BLOCK_M=block_m, num_warps=CUDA_COMBINE_WARPS,
                            launch_pdl=pdl)
    return out


FP8 = torch.float8_e4m3fn
_NORMS = {}
_ROPE = {}
ROPE_POSITIONS = 1 << 21


def _qk_norm(hq, hkv, d):
    key = (hq, hkv, d)
    if key not in _NORMS:
        _NORMS[key] = FusedQKNorm(head_dim=d, num_q_heads=hq, num_kv_heads=hkv, eps=RMS_EPS)
    return _NORMS[key]


def _cos_sin(theta, d, device):
    """[2^21, d] float32 cos | sin, as SGLang's RotaryEmbedding builds it, cached per theta."""
    cache = _ROPE.get(theta)
    if cache is None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        cache = _ROPE[theta] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return cache


def _sglang_fa3(data):
    """SGLang's path, as baseline.py runs it."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device

    if cfg["rope_theta"]:
        q, k = _qk_norm(hq, hkv, d)(qkv, data["positions"], _cos_sin(cfg["rope_theta"], d, device))
    else:
        q, k = _qk_norm(hq, hkv, d)(qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]

    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    # The pool keeps FP8 rows as bytes; slot 0 is a live row here (SGLang reserves it for padding).
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)

    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    out = flash_attn_with_kvcache(
        q=q.view(tokens, hq, d).to(FP8),
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        # The 5.473 query factor is folded into the softmax scale, as SGLang does.
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        scheduler_metadata=data["scheduler_metadata"],
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS,
                      has_norm=True)
    return o.view(batch, length, hq * d)


def _fa3_merged(data):
    """SGLang's FA3 path, but the cache's two 64-wide KV heads are presented as ONE 128-wide head
    (each token's K/V row is 128 contiguous FP8 bytes), so FA3 reads whole 128-byte rows (random
    128-B rows read ~1.5x faster than 64-B ones on the H200, measured). Queries are zero-padded to
    128: KV head 0's query heads use dims 0-63, KV head 1's use 64-127, so q . k only sees its own
    head; each head keeps its own half of the output."""
    cfg = data["config"]
    batch, length = cfg["batch"], cfg["q_len"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    tokens = batch * length
    qkv = data["qkv"].view(tokens, -1)
    device = qkv.device
    if cfg["rope_theta"]:
        q, k = _qk_norm(hq, hkv, d)(qkv, data["positions"], _cos_sin(cfg["rope_theta"], d, device))
    else:
        q, k = _qk_norm(hq, hkv, d)(qkv)
    v = qkv[:, (hq + hkv) * d:(hq + 2 * hkv) * d]
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    k = k.reshape(tokens, hkv * d)
    if scaled:
        k, v = k / data["k_scale"], v / data["v_scale"]
    store_cache(k.to(FP8).view(torch.uint8), v.to(FP8).view(torch.uint8),
                k_cache.view(-1, hkv * d).view(torch.uint8), v_cache.view(-1, hkv * d).view(torch.uint8),
                data["cache_loc"], reserved_skip_index=-1)
    g = hq // hkv
    qm = torch.zeros((tokens, hq, hkv * d), dtype=torch.bfloat16, device=device)
    q4 = q.view(tokens, hkv, g, d)
    for h in range(hkv):
        qm.view(tokens, hkv, g, hkv * d)[:, h, :, h * d:(h + 1) * d] = q4[:, h]
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, 1),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, 1))
    pages, page = k_cache.shape[0], k_cache.shape[1]
    out = flash_attn_with_kvcache(
        q=qm.to(FP8),
        k_cache=k_cache.view(pages, page, 1, hkv * d),
        v_cache=v_cache.view(pages, page, 1, hkv * d),
        page_table=data["page_table"],
        cache_seqlens=data["cache_seqlens"],
        cu_seqlens_q=data["cu_seqlens_q"],
        max_seqlen_q=length,
        softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"],
        causal=True,
        window_size=(window - 1, 0) if window else (-1, -1),
        **descale,
    )
    if isinstance(out, tuple):
        out = out[0]
    o = out.view(tokens, hkv, g, hkv * d)
    o = torch.stack([o[:, h, :, h * d:(h + 1) * d] for h in range(hkv)], 1).reshape(tokens, hq * d)
    gate = qkv[:, (hq + 2 * hkv) * d:]
    o = rms_norm_gate(o.to(torch.bfloat16), gate, None, head_dim=d, eps=RMS_EPS, has_norm=True)
    return o.view(batch, length, hq * d)



# ---------------------------------------------------------------------------------------------------------------------
# Sliding-window layers at batch >= 2: one cooperative CUDA launch per call (NVRTC, sm_90a).
SW_CUDA = True
SW_F16 = 1  # s-attn-hsplit SWD-F16N (mk_swdf.py): 0 = the row's swd; 1 = swa::swdf (decf's explicit FP16 Q.K^T chains in dec_step); read per call; this file ships with 1 (ON)
SW_PG1 = 1  # web-attn PG1-SW (#3006): 1 = page-1 sliding batches on swd / swv PG 1 instances; read per call
SW_R2A_CM = 6  # arch (mk_r2a.py): R2a: 7 / 6 = decode as swd<S, 10 / 11 warps, 32, 1> in S-CTA clusters (DSMEM owner merge) where all B clusters co-reside at 1 CTA/SM; 0 = the parent
_SW_R2A_NW = {7: 10, 6: 11}  # arch (mk_r2a.py): warps per CTA that keep the parent's 2 sub-tiles of 16 keys per warp
SW_MIN_BATCH = 2
SW_DECODE_WARPS = 8  # warps per decode CTA, each owning its keys (8 beat 16: d16 7.68 vs 8.10 us net, d32 10.19 vs 10.46)

_SW_SRC = r"""
#define SWWS_LATE 0
#define SWWS_EARLY 2
// Sliding-window attention (window W, RoPE) over a paged FP8 E4M3 cache, one cooperative launch per call: CTA (s, b)
// takes split s of request b's window for both KV heads (a token's two heads are one 128-byte row, read once).
//   prologue: queries, gates and the block's new keys/values are staged into shared memory by cp.async at kernel start;
//     a RoPE (cos, sin) table is built once per CTA; queries are RMS-normalized, roped and rounded to E4M3 (the 5.47
//     factor and k_scale fold into the exp2 scale); the last split normalizes / ropes / quantizes the new keys and
//     values, stores their cache rows and attends them first (causal inside the block) while the cached keys land.
//   keys: page-table rows, then 16-B cp.async of whole K and V rows into 128B-swizzled shared tiles, all of the split
//     resident (issued up front).
//   math: online softmax in exp2 with lazy rescale (O, l rescaled only when a row max grows by > 8, so P <= 256 is
//     exact); P.V in BF16 (P and V: FP32's exponent range, so small probabilities survive).
//   merge: each split writes its partial rows to global memory; a per-request counter tells the split that owns a row
//     when all S partials are in; the owner merges them and writes rmsnorm(o) * sigmoid(gate) as BF16. The launch is
//     cooperative, so every CTA is resident and the wait cannot deadlock.
// swd (decode, L = 1): 16 query rows (KV head 0's 8 heads, then KV head 1's) against the whole 128-byte key row (each
//   row's other half of the query is zero), Q.K^T mma.sync m16n8k32 E4M3; each warp owns its keys (own cp.async
//   groups, no CTA barrier in the loop); P.V transposed (O^T = V^T P^T): the FP8 V tile is the A operand through
//   ldmatrix.trans + prmt + cvt, the score fragments are the B operand as they are.
// swv (verify, L = 8): 4 warpgroups = (KV head, tile parity); M = 64 rows = 8 tokens x 8 query heads per head; Q.K^T
//   wgmma m64n64k32 E4M3 from shared memory (no conversion), P.V wgmma m64n64k16 BF16 (V converted per tile).
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#else
#include <cstdint>
#endif
typedef unsigned short bf16_t;
#define DEV __device__ __forceinline__
#define NEG_INF __int_as_float(0xff800000)
#define FULL 0xffffffffu
#ifdef SW_PROF  // timing probes only (never in the submission build): clock64 per phase, thread 0 of each CTA
__device__ long long sw_prof[1 << 16];
#define PROF(i)                                                                                                     \
  do {                                                                                                              \
    if (threadIdx.x == 0) {                                                                                         \
      long long t_;                                                                                                 \
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_)::"memory");                                                 \
      sw_prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = t_;                                               \
      if ((i) == 0) {                                                                                               \
        unsigned sm_;                                                                                               \
        asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_));                                                           \
        sw_prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + 15] = sm_;                                             \
      }                                                                                                             \
    }                                                                                                               \
  } while (0)
#define PROFV(i, v)                                                                                                 \
  do {                                                                                                              \
    if (threadIdx.x == 0) {                                                                                         \
      long long t_;                                                                                                 \
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(t_) : "r"((int)(v)) : "memory");                               \
      sw_prof[(blockIdx.y * gridDim.x + blockIdx.x) * 16 + (i)] = t_;                                               \
    }                                                                                                               \
  } while (0)
#else
#define PROF(i) \
  do {          \
  } while (0)
#define PROFV(i, v) \
  do {              \
  } while (0)
#endif

#ifndef SW_EARLY
#define SW_EARLY 2
#endif
#ifndef SWD_EARLY
#define SWD_EARLY 1
#endif
namespace swa {
constexpr int D = 64, HQ = 16, HKV = 2, ROW = (2 * HQ + 2 * HKV) * D, KVROW = HKV * D;

DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void cp16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DEV void cp_arrive(uint32_t bar) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bar) : "memory"); }
DEV void mbar_init(uint32_t a, int n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(n) : "memory"); }
DEV void mbar_arrive(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
DEV void mbar_wait(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n" ::"r"(a),
               "r"(parity) : "memory");
}
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEV void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV void mma8(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mma16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {  // BF16 x BF16 -> FP32
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV uint32_t bf2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV uint32_t f8x2(float lo, float hi) {  // two floats -> two E4M3 in the low 16 bits (lo -> byte 0)
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
// E4M3 -> BF16 x 2^-120 with ALU ops only (sm_90 has no E4M3 -> BF16 cvt): BF16 bits s 0000eeee mmm0000 hold exactly
// v * 2^-120 for normal and subnormal E4M3 v. P is scaled by 2^120 to match (P' = 2^(s - m + 120)), so P'V' = PV.
// sel picks the two bytes into the low byte of each 16-bit half with the byte's sign replicated into the high byte
// (prmt selector bit 3); << 4 and the mask then place the 7 low bits at [10:4] and keep the sign at bit 15.
template <uint32_t SEL>
DEV uint32_t f8x2_to_bf2s(uint32_t x) {
  uint32_t z;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(z) : "r"(x), "n"(SEL));
  return (z << 4) & 0x87F087F0u;
}
DEV float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }     // 8 x 16-B chunks per row
DEV int swz256(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }  // 16 chunks per row
DEV void bf16x8(const uint4& r, float (&x)[8]) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(w[i] << 16);
    x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV void sts128(uint32_t a, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void f8x16_to_bf16(const uint4& w, uint4& lo, uint4& hi) {  // 16 E4M3 -> 16 BF16 x 2^-120
  lo = make_uint4(f8x2_to_bf2s<0x9180>(w.x), f8x2_to_bf2s<0xB3A2>(w.x), f8x2_to_bf2s<0x9180>(w.y), f8x2_to_bf2s<0xB3A2>(w.y));
  hi = make_uint4(f8x2_to_bf2s<0x9180>(w.z), f8x2_to_bf2s<0xB3A2>(w.z), f8x2_to_bf2s<0x9180>(w.w), f8x2_to_bf2s<0xB3A2>(w.w));
}
// --- wgmma (sm_90a) ---
// shared-memory matrix descriptors: 128-byte swizzle (start, leading / stride byte offsets in 16-B units), and the
// 64-byte swizzle for K-major 64-byte rows (8-row atoms of 512 B; chunk c of row r at c ^ ((r >> 1) & 3))
DEV uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 62);
}
DEV uint64_t gdesc64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}
DEV int sw64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
#define WG_ACC(d)                                                                                                    \
  "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),          \
      "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),      \
      "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),      \
      "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),      \
      "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
#define WG_D32 \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
// Whole wgmma batches (fence, wgmmas, commit) as single asm statements: an instruction placed inside a batch that
// defines a wgmma input makes ptxas serialize every wgmma of the kernel.
// S[64x64] = Q[64x64] K[64x64]^T, E4M3: two k32 steps, queries and keys from shared memory
DEV void wg_qk_batch_ss(float (&d)[8][4], uint64_t da0, uint64_t da1, uint64_t db0, uint64_t db1) {
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, %36, 0;\nsetp.eq.b32 p1, %36, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", %32, %34, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", %33, %35, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : WG_ACC(d)
               : "l"(da0), "l"(da1), "l"(db0), "l"(db1), "r"(0)
               : "memory");
}
// O[64x64] += P[64x64] V[64x64], BF16: four k16 steps, P from registers, V (MN-major) from shared memory
DEV void wg_pv_batch(float (&d)[8][4], const uint32_t (&a)[4][4], uint64_t db0, uint64_t db1, uint64_t db2,
                     uint64_t db3) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %52, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%32,%33,%34,%35}, %48, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%36,%37,%38,%39}, %49, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%40,%41,%42,%43}, %50, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " WG_D32 ", {%44,%45,%46,%47}, %51, p, 1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : WG_ACC(d)
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]),
                 "r"(a[3][2]), "r"(a[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3), "r"(0)
               : "memory");
}
// pin registers at a wgmma wait (the compiler cannot see the asynchronous writes; moving accesses across the wait
// makes ptxas serialize the wgmmas)
DEV void reg_fence(float (&r)[8][4]) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[i][e])::"memory");
}
DEV void reg_fence(uint32_t (&r)[4][4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(r[i][e])::"memory");
}

// --- FP8 P.V (v7s, from v7l's fa::attn_vq) ---
constexpr float LAZY8 = 2.75f, P8_SHIFT = 6.f, P8_UNIT = 1.f / 64.f;  // offset 6 (FAST-o6)
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
DEV void stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3)
               : "memory");
}
// no-swizzle descriptor (the constant row-sum tile: any layout reads the same value)
DEV uint64_t gdesc_ns(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
DEV uint32_t e4m3x4(float a, float b, float c, float e) {  // four floats -> four E4M3 bytes (a lowest)
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(e));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
DEV void reg_fence8(uint32_t (&r)[2][4]) {
#pragma unroll
  for (int i = 0; i < 2; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(r[i][e])::"memory");
}
DEV void reg_fence4(float (&r)[4]) {
#pragma unroll
  for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[e])::"memory");
}
// O[64x64] += P[64x64] V[64x64] in E4M3, two k32 steps with A (P) from registers and B (V^T: K-major, 64-byte swizzle,
// keys in the transpose's slot order) from shared memory; plus the row sums into dl against a constant E4M3 1.0 tile
DEV void wg_pv8_l_batch(float (&d)[8][4], float (&dl)[4], const uint32_t (&a)[2][4], uint64_t db0, uint64_t db1,
                        uint64_t dones) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %47, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%36,%37,%38,%39}, %44, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " WG_D32 ", {%40,%41,%42,%43}, %45, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%32,%33,%34,%35}, {%36,%37,%38,%39}, %46, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%32,%33,%34,%35}, {%40,%41,%42,%43}, %46, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : WG_ACC(d), "+f"(dl[0]), "+f"(dl[1]), "+f"(dl[2]), "+f"(dl[3])
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "l"(db0), "l"(db1), "l"(dones), "r"(0)
               : "memory");
}
// softmax step for FP8 P.V: P8 = 2^(s - m + P8_SHIFT) in E4M3, m stale by at most LAZY8 (P8 <= 2^8.75 = 430 < 448).
// A rescale moves O, the loop's row sums lacc and this lane's new-token partial sums l together. th = m + LAZY8,
// mu = m - P8_SHIFT (hoisted: recomputed only on a rescale). Row maxima as trees.
DEV void softmax_p8(float (&sc)[8][4], float scale, float (&m)[2], float (&th)[2], float (&mu)[2], float (&l)[2],
                    float (&lacc)[4], float (&o)[8][4], uint32_t (&pa)[2][4], bool first) {
  float r[2];
#pragma unroll
  for (int e = 0; e < 2; ++e) {
    float q[8];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) q[nt] = fmaxf(sc[nt][2 * e], sc[nt][2 * e + 1]);
    r[e] = fmaxf(fmaxf(fmaxf(q[0], q[1]), fmaxf(q[2], q[3])), fmaxf(fmaxf(q[4], q[5]), fmaxf(q[6], q[7])));
    r[e] = fmaxf(r[e], __shfl_xor_sync(FULL, r[e], 1));
    r[e] = fmaxf(r[e], __shfl_xor_sync(FULL, r[e], 2));
  }
  const float t0 = r[0] * scale, t1 = r[1] * scale;
  if (first) {  // fresh-attn SWV-PEEL: empty state, so the always-firing rescale only moves m / th / mu (exact)
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
    m[0] = mn0;
    m[1] = mn1;
    th[0] = mn0 + LAZY8;
    th[1] = mn1 + LAZY8;
    mu[0] = g0 - P8_SHIFT;
    mu[1] = g1 - P8_SHIFT;
  } else if (__any_sync(FULL, t0 > th[0] || t1 > th[1])) {
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
    const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
    m[0] = mn0;
    m[1] = mn1;
    th[0] = mn0 + LAZY8;
    th[1] = mn1 + LAZY8;
    mu[0] = g0 - P8_SHIFT;
    mu[1] = g1 - P8_SHIFT;
    lacc[0] *= a0;
    lacc[1] *= a0;
    lacc[2] *= a1;
    lacc[3] *= a1;
    l[0] *= a0;
    l[1] *= a1;
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      o[dn][0] *= a0;
      o[dn][1] *= a0;
      o[dn][2] *= a1;
      o[dn][3] *= a1;
    }
  }
#pragma unroll
  for (int nt = 0; nt < 8; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));
  // k32 step kc, A registers {rows r, r + 8} x {keys 0-15, 16-31 of the step} hold this lane's own columns 2c, 2c + 1,
  // 8 + 2c, 9 + 2c of each 16 (the transpose orders V^T's keys to match)
#pragma unroll
  for (int kc = 0; kc < 2; ++kc) {
    pa[kc][0] = e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
    pa[kc][1] = e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
    pa[kc][2] = e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
    pa[kc][3] = e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
  }
}

// x: 8 consecutive dims (8 * part ..) of one 64-wide head, the head spread over 8 adjacent lanes: 1 / rms of the head
DEV float rms8(const float (&x)[8]) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss = fmaf(x[i], x[i], ss);
  ss += __shfl_xor_sync(FULL, ss, 1);
  ss += __shfl_xor_sync(FULL, ss, 2);
  ss += __shfl_xor_sync(FULL, ss, 4);
  return rsqrtf(ss * (1.f / 64.f) + 1e-5f);
}
// interleaved (GPT-J) RoPE: pair (2i, 2i+1) rotates by pos * theta^(-2i/64); (cos, sin) in FP32 like the reference
DEV float2 rope_cs(int pos, int i, float log2_theta) {  // log2_theta 0: no RoPE (identity)
  if (log2_theta == 0.f) return make_float2(1.f, 0.f);
  const float inv_freq = exp2f(-(float)(2 * i) * (1.f / 64.f) * log2_theta);
  float sn, cs;
  sincosf((float)pos * inv_freq, &sn, &cs);
  return make_float2(cs, sn);
}
DEV void rope8(float (&x)[8], const float2* cs) {  // cs: (cos, sin) of this lane's 4 pairs
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 c = cs[k];
    const float e = x[2 * k], o = x[2 * k + 1];
    x[2 * k] = e * c.x - o * c.y;
    x[2 * k + 1] = e * c.y + o * c.x;
  }
}
DEV uint2 fp8x8m(const float (&x)[8], float r) {  // x * r -> 8 x E4M3 (r = 1 / scale: one division, not eight)
  uint2 v;
  v.x = f8x2(x[0] * r, x[1] * r) | (f8x2(x[2] * r, x[3] * r) << 16);
  v.y = f8x2(x[4] * r, x[5] * r) | (f8x2(x[6] * r, x[7] * r) << 16);
  return v;
}
DEV uint2 fp8x8(const float (&x)[8], float div) {  // x / div -> 8 x E4M3
  uint2 r;
  r.x = f8x2(x[0] / div, x[1] / div) | (f8x2(x[2] / div, x[3] / div) << 16);
  r.y = f8x2(x[4] / div, x[5] / div) | (f8x2(x[6] / div, x[7] / div) << 16);
  return r;
}
// rmsnorm over a row's 64 dims (4 per lane, 16 adjacent lanes) * sigmoid(gate) -> 4 x BF16. The attention output is
// rounded to BF16 first and widened back (SGLang's FA3 returns BF16 before its rms_norm_gate: same rounding point).
DEV void norm_gate4(float a0, float a1, float a2, float a3, uint2 graw, uint2& r) {
  const uint32_t o01 = bf2(a0, a1), o23 = bf2(a2, a3);
  a0 = __uint_as_float(o01 << 16), a1 = __uint_as_float(o01 & 0xffff0000u);
  a2 = __uint_as_float(o23 << 16), a3 = __uint_as_float(o23 & 0xffff0000u);
  float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
  ss += __shfl_xor_sync(FULL, ss, 1);
  ss += __shfl_xor_sync(FULL, ss, 2);
  ss += __shfl_xor_sync(FULL, ss, 4);
  ss += __shfl_xor_sync(FULL, ss, 8);
  const float rn = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float g0 = __uint_as_float(graw.x << 16), g1 = __uint_as_float(graw.x & 0xffff0000u);
  const float g2 = __uint_as_float(graw.y << 16), g3 = __uint_as_float(graw.y & 0xffff0000u);
  r.x = bf2(__fdividef(a0 * rn, 1.f + __expf(-g0)), __fdividef(a1 * rn, 1.f + __expf(-g1)));
  r.y = bf2(__fdividef(a2 * rn, 1.f + __expf(-g2)), __fdividef(a3 * rn, 1.f + __expf(-g3)));
}

// Online softmax over NT8 8-key score tiles (rows lane/4 -> m[0], lane/4 + 8 -> m[1]) into BF16 P fragments. O (NO
// n-tiles) and l are rescaled only when some row's max grew by more than LAZY (log2 units) since its last rescale, so
// P = 2^(s - m_stale) <= 2^LAZY; the merge uses the same m. P and V are BF16 in P.V: FP32's exponent range, so a tail
// of keys any distance below the max still reaches O (FP16 P lost keys 2^-24 (2^-39 with a 2^15 shift) below it while
// l counted them: cuda/tail_case.py --sweep, output 0 against a nonzero reference). P' = P * 2^120 meets V' = V * 2^-120
// (box 5's recipe: V needs only 3 ALU ops per pair).
constexpr float LAZY = 7.f, P_SHIFT = 120.f;  // P' = 2^(s - m + 120) <= 2^127 fits BF16; V' = V * 2^-120
constexpr float P_UNSHIFT = 7.52316384526264e-37f;  // 2^-120: l counts P = P' * 2^-120, one p at a time (no p + p)
template <int NT8, int NO>
DEV void softmax_lazy(float (&sc)[NT8][4], float scale, float (&m)[2], float (&l)[2], float (&o)[NO][4],
                      uint32_t (&pa)[NT8 / 2][4]) {
  float r0 = NEG_INF, r1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    r0 = fmaxf(r0, fmaxf(sc[nt][0], sc[nt][1]));
    r1 = fmaxf(r1, fmaxf(sc[nt][2], sc[nt][3]));
  }
  r0 = fmaxf(r0, __shfl_xor_sync(FULL, r0, 1));
  r0 = fmaxf(r0, __shfl_xor_sync(FULL, r0, 2));
  r1 = fmaxf(r1, __shfl_xor_sync(FULL, r1, 1));
  r1 = fmaxf(r1, __shfl_xor_sync(FULL, r1, 2));
  const float t0 = r0 * scale, t1 = r1 * scale;
  if (__any_sync(FULL, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    const float a0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), a1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
    m[0] = mn0;
    m[1] = mn1;
    l[0] *= a0;
    l[1] *= a1;
#pragma unroll
    for (int dn = 0; dn < NO; ++dn) {
      o[dn][0] *= a0;
      o[dn][1] *= a0;
      o[dn][2] *= a1;
      o[dn][3] *= a1;
    }
  }
  const float mu0 = (m[0] == NEG_INF ? 0.f : m[0]) - P_SHIFT, mu1 = (m[1] == NEG_INF ? 0.f : m[1]) - P_SHIFT;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    const float p0 = ex2(fmaf(sc[nt][0], scale, -mu0)), p1 = ex2(fmaf(sc[nt][1], scale, -mu0));
    const float p2 = ex2(fmaf(sc[nt][2], scale, -mu1)), p3 = ex2(fmaf(sc[nt][3], scale, -mu1));
    l[0] = fmaf(p1, P_UNSHIFT, fmaf(p0, P_UNSHIFT, l[0]));  // scale each p before adding: two p's can reach 2^128
    l[1] = fmaf(p3, P_UNSHIFT, fmaf(p2, P_UNSHIFT, l[1]));
    pa[nt / 2][(nt & 1) * 2] = bf2(p0, p1);
    pa[nt / 2][(nt & 1) * 2 + 1] = bf2(p2, p3);
  }
}

// Decode: 16 keys of a slot ([16][128 B] keys, then values; swizzled). S = Q K^T for both heads (16 merged rows:
// g -> KV head 0's query head g, g + 8 -> KV head 1's), lazy online softmax, O^T += V^T P^T. ot[h][c] holds dims
// 16c + 2g (c0, c1) and 16c + 2g + 1 (c2, c3) of KV head h's query heads 2t (c0, c2) and 2t + 1 (c1, c3), t = lane & 3.
DEV void dec_step(const uint8_t* kt, const uint8_t* vt, int nv, int lane, const uint32_t (&qa)[4][4], float scale,
                  float (&m)[2], float (&l)[2], float (&ot)[2][4][4]) {
  float sc[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int tok = nt * 8 + (lane & 7);
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    ldsm4(su32(kt + swz(tok, lane >> 3)), b0, b1, b2, b3);
    ldsm4(su32(kt + swz(tok, 4 + (lane >> 3))), b4, b5, b6, b7);
    sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
    mma8(sc[nt], qa[0], b0, b1);
    mma8(sc[nt], qa[1], b2, b3);
    mma8(sc[nt], qa[2], b4, b5);
    mma8(sc[nt], qa[3], b6, b7);
  }
  if (nv < 16) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
  }
  float x0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
  float x1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
  x0 = fmaxf(x0, __shfl_xor_sync(FULL, x0, 1));
  x0 = fmaxf(x0, __shfl_xor_sync(FULL, x0, 2));
  x1 = fmaxf(x1, __shfl_xor_sync(FULL, x1, 1));
  x1 = fmaxf(x1, __shfl_xor_sync(FULL, x1, 2));
  const float t0 = x0 * scale, t1 = x1 * scale;
  if (__any_sync(FULL, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    const float a0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), a1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
    m[0] = mn0;
    m[1] = mn1;
    l[0] *= a0;
    l[1] *= a1;
    const int q = (lane & 3) * 8;  // O^T's columns are query heads 2t, 2t + 1: their factors sit in lanes 8t, 8t + 4
    const float c00 = __shfl_sync(FULL, a0, q), c01 = __shfl_sync(FULL, a0, q + 4);
    const float c10 = __shfl_sync(FULL, a1, q), c11 = __shfl_sync(FULL, a1, q + 4);
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      ot[0][c][0] *= c00;
      ot[0][c][1] *= c01;
      ot[0][c][2] *= c00;
      ot[0][c][3] *= c01;
      ot[1][c][0] *= c10;
      ot[1][c][1] *= c11;
      ot[1][c][2] *= c10;
      ot[1][c][3] *= c11;
    }
  }
  const float mu0 = (m[0] == NEG_INF ? 0.f : m[0]) - P_SHIFT, mu1 = (m[1] == NEG_INF ? 0.f : m[1]) - P_SHIFT;
  float p[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) p[nt][e] = ex2(fmaf(sc[nt][e], scale, -(e < 2 ? mu0 : mu1)));
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {  // scale each p before adding: two p's can reach 2^128
    l[0] = fmaf(p[nt][1], P_UNSHIFT, fmaf(p[nt][0], P_UNSHIFT, l[0]));
    l[1] = fmaf(p[nt][3], P_UNSHIFT, fmaf(p[nt][2], P_UNSHIFT, l[1]));
  }
  // B = P^T (k = keys, n = query heads): the score fragments as they are
  const uint32_t pb[2][2] = {{bf2(p[0][0], p[0][1]), bf2(p[1][0], p[1][1])},
                             {bf2(p[0][2], p[0][3]), bf2(p[1][2], p[1][3])}};
  // A = V^T: ldmatrix.trans on the FP8 bytes (as b16) gives each lane keys 2t, 2t + 1 x dims 2g, 2g + 1 of a 16-dim
  // chunk; the selectors split even / odd dims (rows 0-7 / 8-15 of the chunk's m-tile) into V * 2^-120 BF16
  const int tok = (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int cp = 0; cp < 2; ++cp) {
      uint32_t r0, r1, r2, r3;
      ldsm4t(su32(vt + swz(tok, h * 4 + 2 * cp + (lane >> 4))), r0, r1, r2, r3);
      // even dims = bytes 0, 2 of each register, odd dims = bytes 1, 3 (selectors with sign replication)
      const uint32_t a0[4] = {f8x2_to_bf2s<0xA280>(r0), f8x2_to_bf2s<0xB391>(r0), f8x2_to_bf2s<0xA280>(r1),
                              f8x2_to_bf2s<0xB391>(r1)};
      const uint32_t a1[4] = {f8x2_to_bf2s<0xA280>(r2), f8x2_to_bf2s<0xB391>(r2), f8x2_to_bf2s<0xA280>(r3),
                              f8x2_to_bf2s<0xB391>(r3)};
      mma16(ot[h][2 * cp], a0, pb[h][0], pb[h][1]);
      mma16(ot[h][2 * cp + 1], a1, pb[h][0], pb[h][1]);
    }
}

#define SW_ARGS                                                                                                     \
  const bf16_t *__restrict__ qkv, const int *__restrict__ seq_lens, const int64_t *__restrict__ cache_loc,        \
      const int *__restrict__ pt, int pts, int page, uint8_t *__restrict__ kc, uint8_t *__restrict__ vc,           \
      const float *__restrict__ ksp, const float *__restrict__ vsp, bf16_t *__restrict__ out, int window,          \
      float scale_base, float log2_theta, unsigned *__restrict__ cnt, uint8_t *__restrict__ ws

// Splits of one request meet through global memory (the launch is cooperative: every CTA is resident). Writers store
// their partial rows to ws, fence, and one thread per writer group advances the request's counter.
// The counter wraps at a multiple of S; stream-ordered calls each advance exactly S times.
DEV unsigned split_limit(int S) { return ~0u - ((~0u % S + 1u) % S); }
DEV unsigned split_target(unsigned old, int S) {
  const unsigned target = old - old % S + S;
  return target > split_limit(S) ? 0u : target;
}
DEV unsigned arrive(unsigned* c, int S) {
  unsigned old;
  const unsigned limit = split_limit(S);
  if (limit == ~0u)
    asm volatile("atom.add.release.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
  else
    asm volatile("atom.release.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(c), "r"(limit) : "memory");
  return old;
}
DEV void wait_count(const unsigned* c, unsigned target) {
  for (;;) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(c) : "memory");
    if ((int)(v - target) >= 0) break;
  }
}
// all S splits of a request: publish this CTA's partial and wait for the others. The CTA barrier orders every
// thread's partial stores before thread 0's release add (cumulativity, as CUTLASS's arrive_inc); the acquire load +
// barrier order the peers' partials before this CTA's reads.
// lab swr (Claude proj-bigM agent): relaxed gpu-scope FP32 adds; the ticket's acq_rel orders them
DEV void swr_add4(float* p, float4 v) {
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
DEV void swr_add1(float* p, float v) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory"); }
DEV bool swr_ticket(unsigned* c, int S) {  // thread 0: this call's last arrival of the S splits?
  unsigned old;
  const unsigned limit = split_limit(S);
  if (limit == ~0u)
    asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
  else
    asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;" : "=r"(old) : "l"(c), "r"(limit) : "memory");
  return old % S == S - 1;
}
DEV void wait_splits(unsigned* c, int S) {
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned old = arrive(c, S);
    wait_count(c, split_target(old, S));
  }
  __syncthreads();
}
// arch R2a (mk_r2a.py; = box 2's mk_swcm.py): cluster helpers for swd's owner merge (as fb's mapa / st_async4 / st_async2 /
// mbar_expect_tx / mbar_wait_cluster)
DEV uint32_t cl_mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV void cl_st4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEV void cl_st2(uint32_t dst, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               ::"r"(dst), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEV void cl_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
DEV void cl_wait(uint32_t a, uint32_t parity) {  // the peers' st.async data: acquire at cluster scope
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n"
               "@!p bra W%=;\n}\n" ::"r"(a), "r"(parity) : "memory");
}
DEV void cp_wait_n(int n) {  // wait until at most n cp.async groups are pending (n <= 7)
  switch (n) {
    case 0: cp_wait<0>(); break;
    case 1: cp_wait<1>(); break;
    case 2: cp_wait<2>(); break;
    case 3: cp_wait<3>(); break;
    case 4: cp_wait<4>(); break;
    case 5: cp_wait<5>(); break;
    case 6: cp_wait<6>(); break;
    default: cp_wait<7>(); break;
  }
}

// ---- decode (L = 1): grid (S, B), NW warps; warp w owns keys [w * tpw, (w + 1) * tpw) of the split, all resident in
// its own 16-key chunks (one cp.async group each). Partials: 16 rows (query heads) x (O FP32[64], m, l) per split.
template <int S, int NW, int TPW, int CM = 0, int PG = 0>  // arch R2a (mk_r2a.py): CM 1 = the splits merge in an S-CTA cluster
__global__ void __launch_bounds__(NW * 32, 1) swd(SW_ARGS) {
  constexpr int RPO = (16 + S - 1) / S, NCH = TPW / 16, KVB = NW * TPW * 256, REDB = NW * 16 * 68 * 4;
  constexpr int OFF_Q8 = KVB > REDB ? KVB : REDB, OFF_QS = OFF_Q8 + 1024, OFF_GS = OFF_QS + 2048,
                OFF_NS = OFF_GS + 16 * 128, OFF_NK = OFF_NS + 512, OFF_NV = OFF_NK + 2048, OFF_RT = OFF_NV + 2048;
  // arch R2a: receive slots [source split][owned row][68 floats] (never reused), then the owner mbarrier
  constexpr int OFF_SLOT = OFF_RT + 256, OFF_MB = OFF_SLOT + S * RPO * 68 * 4;
  static_assert(NW >= 8 && NCH <= 7 && RPO * 8 <= 64, "thread roles");
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int s = blockIdx.x, b = blockIdx.y;
  const bool last = s == S - 1;
  PROF(0);
  const int nown = max(0, min(RPO, 16 - s * RPO));  // arch R2a: rows owned (cluster (S, 1, 1): rank = s)
  if constexpr (CM) {  // arch R2a (as fb::dechs): owner mbarrier + its expected bytes, then the cluster arrive
    if (tid == 0) {
      mbar_init(su32(sm + OFF_MB), 1);
      cl_expect_tx(su32(sm + OFF_MB), (uint32_t)(S * nown * 66 * 4));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int seq = seq_lens[b];
  const bf16_t* qrow = qkv + (int64_t)b * ROW;
  // staging, one cp.async group: queries (16 heads x 128 B), the owner rows' gates, the new key / value
  if (tid < 128) {  // query and gate row tid >> 3, 16 B each (lab swr: every gate row, the last split finalizes all)
    cp16(su32(sm + OFF_QS + tid * 16), qrow + tid * 8, 16);
    cp16(su32(sm + OFF_GS + tid * 16), qrow + (HQ + 2 * HKV) * D + tid * 8, 16);
  } else if (last && tid >= 224 && tid < 256) {  // key (i < 16) / value, KV head (i >> 3) & 1, 8 dims
    const int i = tid - 224;
    cp16(su32(sm + OFF_NS + i * 16), qrow + (HQ + (i >> 4) * HKV + ((i >> 3) & 1)) * D + (i & 7) * 8, 16);
  }
  cp_commit();
  const int64_t nloc = last ? cache_loc[b] : 0;
  const float ks = *ksp, vs = *vsp;

  // the window's cached keys [lo, seq) split S ways; this CTA: [start, start + n); this warp: [w0, w0 + wn) of those
  PROFV(9, seq);
  const int lo = max(0, seq - (window - 1));
  const int chunk = ((seq - lo + S - 1) / S + 15) & ~15;
  const int start = lo + s * chunk;
  const int n = max(0, min(chunk, seq - start));
  const int tpw = ((n + NW - 1) / NW + 15) & ~15;
  const int w0 = warp * tpw, wn = max(0, min(tpw, n - w0)), nch = (wn + 15) >> 4;
  uint8_t* wb = sm + warp * TPW * 256;  // chunk c: keys [16][128 B] at c * 4096, values at + 2048
  const int sub = lane >> 3, ch = lane & 7;
  int raw[(TPW + 31) / 32];  // page-table entries of this warp's keys 32i + lane
#pragma unroll
  for (int i = 0; i < (TPW + 31) / 32; ++i) {
    const int tl = 32 * i + lane, pos = start + w0 + tl;
    raw[i] = tl < wn ? pt[(int64_t)b * pts + ((PG ? PG : page) == 1 ? pos : pos / (PG ? PG : page))] : 0;
  }
  PROFV(10, raw[0]);
  auto issue_chunk = [&](int c) {  // every chunk its own group (empty past nch), so chunk c waits for itself only
    if (c < nch) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = 4 * k + sub, tl = 16 * c + r;
        int64_t row = __shfl_sync(FULL, raw[c >> 1], ((c & 1) << 4) + r);
        if ((PG ? PG : page) != 1) row = row * (PG ? PG : page) + (start + w0 + tl) % (PG ? PG : page);
        const int sz = tl < wn ? 16 : 0;
        cp16(su32(wb + c * 4096 + swz(r, ch)), kc + row * KVROW + ch * 16, sz);
        cp16(su32(wb + c * 4096 + 2048 + swz(r, ch)), vc + row * KVROW + ch * 16, sz);
      }
    }
    cp_commit();
  };
  constexpr int ED = NCH < SWD_EARLY ? NCH : SWD_EARLY;  // the first chunks now, the rest after the Q prep
#pragma unroll
  for (int c = 0; c < ED; ++c) issue_chunk(c);
  PROF(1);

  float2* rt = (float2*)(sm + OFF_RT);
  if (tid < 32) rt[tid] = rope_cs(seq, tid, log2_theta);
  if (last && tid >= 16 && tid < 256) {  // new-token tiles: rows 1-15 are masked keys, and their values must be zero
    const int i = tid - 16;
    ((uint4*)(sm + OFF_NK))[i < 120 ? 8 + i : 136 + (i - 120)] = make_uint4(0, 0, 0, 0);
  }
  cp_wait<ED>();  // the staging group (exactly ED key groups were committed after it)
  __syncthreads();
  if (tid < 128) {  // queries -> [head][64 B] E4M3: normalized, roped
    float x[8];
    bf16x8(*(const uint4*)(sm + OFF_QS + tid * 16), x);
    const float inv = rms8(x);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    rope8(x, rt + 4 * (tid & 7));
    *(uint2*)(sm + OFF_Q8 + tid * 8) = fp8x8(x, 1.f);
  }
  if (last && warp == NW - 1) {  // the new key (normalized, roped) and value -> E4M3 -> cache row and tile row 0
    float x[8];
    bf16x8(*(const uint4*)(sm + OFF_NS + lane * 16), x);
    const float inv = rms8(x);
    const bool isk = lane < 16;
    if (isk) {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= inv;
      rope8(x, rt + 4 * (lane & 7));
    }
    const uint2 pk = fp8x8m(x, 1.f / (isk ? ks : vs));  // scales 1 and 2^-6: exact either way
    const int hh = (lane >> 3) & 1, part = lane & 7;
    *(uint2*)((isk ? kc : vc) + nloc * KVROW + hh * D + part * 8) = pk;
    *(uint2*)(sm + (isk ? OFF_NK : OFF_NV) + (hh * 4 + (part >> 1)) * 16 + (part & 1) * 8) = pk;
  }
  __syncthreads();
  PROF(2);
#pragma unroll
  for (int c = ED; c < NCH; ++c) issue_chunk(c);  // the later chunks: after the first ones had the memory system

  uint32_t qa[4][4];  // A fragments: rows 0-7 = KV head 0's query heads (k bytes 0-63), rows 8-15 = KV head 1's (64-127)
  {
    const int g = lane >> 2, c4 = (lane & 3) * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint8_t* qr = sm + OFF_Q8 + ((k < 2 ? 0 : 8) + g) * 64 + (k & 1) * 32 + c4;
      const uint32_t lo4 = *(const uint32_t*)qr, hi4 = *(const uint32_t*)(qr + 16);
      qa[k][0] = k < 2 ? lo4 : 0u;
      qa[k][1] = k < 2 ? 0u : lo4;
      qa[k][2] = k < 2 ? hi4 : 0u;
      qa[k][3] = k < 2 ? 0u : hi4;
    }
  }
  const float scale = scale_base * ks;
  float ot[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int c = 0; c < 4; ++c) ot[h][c][0] = ot[h][c][1] = ot[h][c][2] = ot[h][c][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  if (last && warp == NW - 1) dec_step(sm + OFF_NK, sm + OFF_NV, 1, lane, qa, scale, m, l, ot);  // the new token first
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    if (c < nch) {
      cp_wait_n(NCH - 1 - c);
      __syncwarp();
      if (c == 0) PROF(3);
      dec_step(wb + c * 4096, wb + c * 4096 + 2048, wn - 16 * c, lane, qa, scale, m, l, ot);
    }
  }
  PROF(4);
  l[0] += __shfl_xor_sync(FULL, l[0], 1);
  l[0] += __shfl_xor_sync(FULL, l[0], 2);
  l[1] += __shfl_xor_sync(FULL, l[1], 1);
  l[1] += __shfl_xor_sync(FULL, l[1], 2);

  // web-attn EW-RF (ATT-T116): when this warp's own K/V area (TPW * 256 B) holds its partial, the warp writes it there at its own
  // loop end (its chunk reads are done and no other warp reads that area); the CTA barrier below then guards only the merge
  constexpr int WST = TPW * 256 >= 16 * 68 * 4 ? TPW * 64 : 16 * 68;  // warp stride of the partials, in floats
  if constexpr (WST != 16 * 68)
    __syncwarp();
  else
    __syncthreads();  // every warp is done with its keys: the warp merge reuses the area
  float* red = (float*)sm;  // [warp][16 rows][68]: O (64), m, l (warp stride WST)
  {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float* p = red + warp * WST + (h * 8 + 2 * t) * 68 + 16 * c + 2 * g;
        *(float2*)p = make_float2(ot[h][c][0], ot[h][c][2]);
        *(float2*)(p + 68) = make_float2(ot[h][c][1], ot[h][c][3]);
      }
    if (t == 0) {
      red[warp * WST + g * 68 + 64] = m[0];
      red[warp * WST + g * 68 + 65] = l[0];
      red[warp * WST + (8 + g) * 68 + 64] = m[1];
      red[warp * WST + (8 + g) * 68 + 65] = l[1];
    }
  }
  __syncthreads();
  PROF(5);
  if constexpr (CM) {  // arch R2a: rows to their owners by st.async, the owners merge; no ticket, no global sums
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's mbarrier is initialized
    if (tid < 256) {  // this split's partial of row tid >> 4 at its own row max -> the row's owner, slot [s][row % RPO]
      const int row = tid >> 4, d4 = (tid & 15) * 4;
      float mx = NEG_INF;
#pragma unroll
      for (int w = 0; w < NW; ++w) mx = fmaxf(mx, red[w * WST + row * 68 + 64]);
      float lsum = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float* p = red + w * WST + row * 68;
        const float mw = p[64];
        const float sc = mw == NEG_INF ? 0.f : ex2(mw - mx);
        lsum = fmaf(sc, p[65], lsum);
        const float4 v = *(const float4*)(p + d4);
        a0 = fmaf(sc, v.x, a0);
        a1 = fmaf(sc, v.y, a1);
        a2 = fmaf(sc, v.z, a2);
        a3 = fmaf(sc, v.w, a3);
      }
      const uint32_t owner = row / RPO, slot = su32(sm + OFF_SLOT) + (s * RPO + row % RPO) * 68 * 4;
      const uint32_t rbar = cl_mapa(su32(sm + OFF_MB), owner);
      cl_st4(cl_mapa(slot + d4 * 4, owner), a0, a1, a2, a3, rbar);
      if (d4 == 0) cl_st2(cl_mapa(slot + 64 * 4, owner), mx, lsum, rbar);
    }
    PROF(6);
    if (tid < nown * 16) {  // owned row s * RPO + (tid >> 4): merge the S partials (FP32, split order), normalize, gate, store
      cl_wait(su32(sm + OFF_MB), 0);
      PROF(7);
      const int lr = tid >> 4, row = s * RPO + lr, d4 = (tid & 15) * 4;
      const float* slots = (const float*)(sm + OFF_SLOT);
      float mx = NEG_INF;
#pragma unroll
      for (int q = 0; q < S; ++q) mx = fmaxf(mx, slots[(q * RPO + lr) * 68 + 64]);
      float den = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int q = 0; q < S; ++q) {
        const float* p = slots + (q * RPO + lr) * 68;
        const float w = p[64] == NEG_INF ? 0.f : ex2(p[64] - mx);
        den = fmaf(w, p[65], den);
        const float4 v = *(const float4*)(p + d4);
        a0 = fmaf(w, v.x, a0);
        a1 = fmaf(w, v.y, a1);
        a2 = fmaf(w, v.z, a2);
        a3 = fmaf(w, v.w, a3);
      }
      const float f = __fdividef(vs, den);
      uint2 res;
      norm_gate4(a0 * f, a1 * f, a2 * f, a3 * f, *(const uint2*)(sm + OFF_GS + row * 128 + d4 * 2), res);
      *(uint2*)(out + (int64_t)b * HQ * D + row * D + d4) = res;
    }
    PROF(8);
    return;
  }
  if (tid < 256) {  // this split's partial: 16 rows x 16 float4 -> ws[b][s][row][68]
    const int row = tid >> 4, d4 = (tid & 15) * 4;
    float mx = NEG_INF;
#pragma unroll
    for (int w = 0; w < NW; ++w) mx = fmaxf(mx, red[w * WST + row * 68 + 64]);
    float lsum = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float* p = red + w * WST + row * 68;
      const float mw = p[64];
      const float sc = mw == NEG_INF ? 0.f : ex2(mw - mx);
      lsum = fmaf(sc, p[65], lsum);
      const float4 v = *(const float4*)(p + d4);
      a0 = fmaf(sc, v.x, a0);
      a1 = fmaf(sc, v.y, a1);
      a2 = fmaf(sc, v.z, a2);
      a3 = fmaf(sc, v.w, a3);
    }
    if (mx != NEG_INF) {  // lab swr: this split's row at the fixed reference 0 (log2 units), added into acc[b][row]
      const float f = ex2(mx);
      float* acc = (float*)ws + ((int64_t)b * 16 + row) * 68;
      swr_add4(acc + d4, make_float4(a0 * f, a1 * f, a2 * f, a3 * f));
      if (d4 == 0) swr_add1(acc + 64, lsum * f);
    }
  }
  PROF(6);
  __syncthreads();  // this CTA's adds are issued and the warp-merge area is dead; bar.sync makes thread 0's release cumulative
  if (tid == 0) *(int*)sm = swr_ticket(cnt + b, S);
  __syncthreads();
  PROF(7);
  if (*(const int*)sm && tid < 256) {  // the last split of request b: every row from acc (zeroed for the next call)
    const int row = tid >> 4, d4 = (tid & 15) * 4;
    float* acc = (float*)ws + ((int64_t)b * 16 + row) * 68;
    const float4 o = __ldcg((const float4*)(acc + d4));
    const float lsum = __ldcg(acc + 64);
    const float f = __fdividef(vs, lsum);
    uint2 res;
    norm_gate4(o.x * f, o.y * f, o.z * f, o.w * f, *(const uint2*)(sm + OFF_GS + row * 128 + d4 * 2), res);
    *(uint2*)(out + (int64_t)b * HQ * D + row * D + d4) = res;
    __stcg((float4*)(acc + d4), make_float4(0.f, 0.f, 0.f, 0.f));  // box 1 zl: after the output store
    if (d4 == 0) __stcg(acc + 64, 0.f);  // the row's 16 threads have used lsum (norm_gate4's shuffles)
  }
  PROF(8);
}

template <int S, int NW, int TPW, int NP, int CM = 0>  // prefill-attn SWDN (ATT-T83): swd over NP KV-head pairs, grid z = pair
__global__ void __launch_bounds__(NW * 32, 1) swdn(SW_ARGS) {
  constexpr int RPO = (16 + S - 1) / S, NCH = TPW / 16, KVB = NW * TPW * 256, REDB = NW * 16 * 68 * 4;
  constexpr int OFF_Q8 = KVB > REDB ? KVB : REDB, OFF_QS = OFF_Q8 + 1024, OFF_GS = OFF_QS + 2048,
                OFF_NS = OFF_GS + 16 * 128, OFF_NK = OFF_NS + 512, OFF_NV = OFF_NK + 2048, OFF_RT = OFF_NV + 2048;
  // arch R2a: receive slots [source split][owned row][68 floats] (never reused), then the owner mbarrier
  constexpr int OFF_SLOT = OFF_RT + 256, OFF_MB = OFF_SLOT + S * RPO * 68 * 4;
  static_assert(NW >= 8 && NCH <= 7 && RPO * 8 <= 64, "thread roles");
  extern __shared__ __align__(16) uint8_t sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int s = blockIdx.x, b = blockIdx.y, pr = blockIdx.z, bp = b * NP + pr;  // SWDN: pair pr of request b
  const bool last = s == S - 1;
  PROF(0);
  const int nown = max(0, min(RPO, 16 - s * RPO));  // arch R2a: rows owned (cluster (S, 1, 1): rank = s)
  if constexpr (CM) {  // arch R2a (as fb::dechs): owner mbarrier + its expected bytes, then the cluster arrive
    if (tid == 0) {
      mbar_init(su32(sm + OFF_MB), 1);
      cl_expect_tx(su32(sm + OFF_MB), (uint32_t)(S * nown * 66 * 4));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
  }
  const int seq = seq_lens[b];
  const bf16_t* qrow = qkv + (int64_t)b * ROW * NP;
  // staging, one cp.async group: queries (16 heads x 128 B), the owner rows' gates, the new key / value
  if (tid < 128) {  // query and gate row tid >> 3, 16 B each (lab swr: every gate row, the last split finalizes all)
    cp16(su32(sm + OFF_QS + tid * 16), qrow + pr * HQ * D + tid * 8, 16);
    cp16(su32(sm + OFF_GS + tid * 16), qrow + (HQ + 2 * HKV) * NP * D + pr * HQ * D + tid * 8, 16);
  } else if (last && tid >= 224 && tid < 256) {  // key (i < 16) / value, KV head (i >> 3) & 1, 8 dims
    const int i = tid - 224;
    cp16(su32(sm + OFF_NS + i * 16), qrow + (HQ * NP + (i >> 4) * HKV * NP + pr * HKV + ((i >> 3) & 1)) * D + (i & 7) * 8, 16);
  }
  cp_commit();
  const int64_t nloc = last ? cache_loc[b] : 0;
  const float ks = *ksp, vs = *vsp;

  // the window's cached keys [lo, seq) split S ways; this CTA: [start, start + n); this warp: [w0, w0 + wn) of those
  PROFV(9, seq);
  const int lo = max(0, seq - (window - 1));
  const int chunk = ((seq - lo + S - 1) / S + 15) & ~15;
  const int start = lo + s * chunk;
  const int n = max(0, min(chunk, seq - start));
  const int tpw = ((n + NW - 1) / NW + 15) & ~15;
  const int w0 = warp * tpw, wn = max(0, min(tpw, n - w0)), nch = (wn + 15) >> 4;
  uint8_t* wb = sm + warp * TPW * 256;  // chunk c: keys [16][128 B] at c * 4096, values at + 2048
  const int sub = lane >> 3, ch = lane & 7;
  int raw[(TPW + 31) / 32];  // page-table entries of this warp's keys 32i + lane
#pragma unroll
  for (int i = 0; i < (TPW + 31) / 32; ++i) {
    const int tl = 32 * i + lane, pos = start + w0 + tl;
    raw[i] = tl < wn ? pt[(int64_t)b * pts + (page == 1 ? pos : pos / page)] : 0;
  }
  PROFV(10, raw[0]);
  auto issue_chunk = [&](int c) {  // every chunk its own group (empty past nch), so chunk c waits for itself only
    if (c < nch) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int r = 4 * k + sub, tl = 16 * c + r;
        int64_t row = __shfl_sync(FULL, raw[c >> 1], ((c & 1) << 4) + r);
        if (page != 1) row = row * page + (start + w0 + tl) % page;
        const int sz = tl < wn ? 16 : 0;
        cp16(su32(wb + c * 4096 + swz(r, ch)), kc + row * (KVROW * NP) + pr * KVROW + ch * 16, sz);
        cp16(su32(wb + c * 4096 + 2048 + swz(r, ch)), vc + row * (KVROW * NP) + pr * KVROW + ch * 16, sz);
      }
    }
    cp_commit();
  };
  constexpr int ED = NCH < SWD_EARLY ? NCH : SWD_EARLY;  // the first chunks now, the rest after the Q prep
#pragma unroll
  for (int c = 0; c < ED; ++c) issue_chunk(c);
  PROF(1);

  float2* rt = (float2*)(sm + OFF_RT);
  if (tid < 32) rt[tid] = rope_cs(seq, tid, log2_theta);
  if (last && tid >= 16 && tid < 256) {  // new-token tiles: rows 1-15 are masked keys, and their values must be zero
    const int i = tid - 16;
    ((uint4*)(sm + OFF_NK))[i < 120 ? 8 + i : 136 + (i - 120)] = make_uint4(0, 0, 0, 0);
  }
  cp_wait<ED>();  // the staging group (exactly ED key groups were committed after it)
  __syncthreads();
  if (tid < 128) {  // queries -> [head][64 B] E4M3: normalized, roped
    float x[8];
    bf16x8(*(const uint4*)(sm + OFF_QS + tid * 16), x);
    const float inv = rms8(x);
#pragma unroll
    for (int i = 0; i < 8; ++i) x[i] *= inv;
    rope8(x, rt + 4 * (tid & 7));
    *(uint2*)(sm + OFF_Q8 + tid * 8) = fp8x8(x, 1.f);
  }
  if (last && warp == NW - 1) {  // the new key (normalized, roped) and value -> E4M3 -> cache row and tile row 0
    float x[8];
    bf16x8(*(const uint4*)(sm + OFF_NS + lane * 16), x);
    const float inv = rms8(x);
    const bool isk = lane < 16;
    if (isk) {
#pragma unroll
      for (int i = 0; i < 8; ++i) x[i] *= inv;
      rope8(x, rt + 4 * (lane & 7));
    }
    const uint2 pk = fp8x8m(x, 1.f / (isk ? ks : vs));  // scales 1 and 2^-6: exact either way
    const int hh = (lane >> 3) & 1, part = lane & 7;
    *(uint2*)((isk ? kc : vc) + nloc * (KVROW * NP) + pr * KVROW + hh * D + part * 8) = pk;
    *(uint2*)(sm + (isk ? OFF_NK : OFF_NV) + (hh * 4 + (part >> 1)) * 16 + (part & 1) * 8) = pk;
  }
  __syncthreads();
  PROF(2);
#pragma unroll
  for (int c = ED; c < NCH; ++c) issue_chunk(c);  // the later chunks: after the first ones had the memory system

  uint32_t qa[4][4];  // A fragments: rows 0-7 = KV head 0's query heads (k bytes 0-63), rows 8-15 = KV head 1's (64-127)
  {
    const int g = lane >> 2, c4 = (lane & 3) * 4;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint8_t* qr = sm + OFF_Q8 + ((k < 2 ? 0 : 8) + g) * 64 + (k & 1) * 32 + c4;
      const uint32_t lo4 = *(const uint32_t*)qr, hi4 = *(const uint32_t*)(qr + 16);
      qa[k][0] = k < 2 ? lo4 : 0u;
      qa[k][1] = k < 2 ? 0u : lo4;
      qa[k][2] = k < 2 ? hi4 : 0u;
      qa[k][3] = k < 2 ? 0u : hi4;
    }
  }
  const float scale = scale_base * ks;
  float ot[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int c = 0; c < 4; ++c) ot[h][c][0] = ot[h][c][1] = ot[h][c][2] = ot[h][c][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  if (last && warp == NW - 1) dec_step(sm + OFF_NK, sm + OFF_NV, 1, lane, qa, scale, m, l, ot);  // the new token first
#pragma unroll
  for (int c = 0; c < NCH; ++c) {
    if (c < nch) {
      cp_wait_n(NCH - 1 - c);
      __syncwarp();
      if (c == 0) PROF(3);
      dec_step(wb + c * 4096, wb + c * 4096 + 2048, wn - 16 * c, lane, qa, scale, m, l, ot);
    }
  }
  PROF(4);
  l[0] += __shfl_xor_sync(FULL, l[0], 1);
  l[0] += __shfl_xor_sync(FULL, l[0], 2);
  l[1] += __shfl_xor_sync(FULL, l[1], 1);
  l[1] += __shfl_xor_sync(FULL, l[1], 2);

  __syncthreads();  // every warp is done with its keys: the warp merge reuses the area
  float* red = (float*)sm;  // [warp][16 rows][68]: O (64), m, l
  {
    const int g = lane >> 2, t = lane & 3;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        float* p = red + (warp * 16 + h * 8 + 2 * t) * 68 + 16 * c + 2 * g;
        *(float2*)p = make_float2(ot[h][c][0], ot[h][c][2]);
        *(float2*)(p + 68) = make_float2(ot[h][c][1], ot[h][c][3]);
      }
    if (t == 0) {
      red[(warp * 16 + g) * 68 + 64] = m[0];
      red[(warp * 16 + g) * 68 + 65] = l[0];
      red[(warp * 16 + 8 + g) * 68 + 64] = m[1];
      red[(warp * 16 + 8 + g) * 68 + 65] = l[1];
    }
  }
  __syncthreads();
  PROF(5);
  if constexpr (CM) {  // arch R2a: rows to their owners by st.async, the owners merge; no ticket, no global sums
    asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");  // every peer's mbarrier is initialized
    if (tid < 256) {  // this split's partial of row tid >> 4 at its own row max -> the row's owner, slot [s][row % RPO]
      const int row = tid >> 4, d4 = (tid & 15) * 4;
      float mx = NEG_INF;
#pragma unroll
      for (int w = 0; w < NW; ++w) mx = fmaxf(mx, red[(w * 16 + row) * 68 + 64]);
      float lsum = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float* p = red + (w * 16 + row) * 68;
        const float mw = p[64];
        const float sc = mw == NEG_INF ? 0.f : ex2(mw - mx);
        lsum = fmaf(sc, p[65], lsum);
        const float4 v = *(const float4*)(p + d4);
        a0 = fmaf(sc, v.x, a0);
        a1 = fmaf(sc, v.y, a1);
        a2 = fmaf(sc, v.z, a2);
        a3 = fmaf(sc, v.w, a3);
      }
      const uint32_t owner = row / RPO, slot = su32(sm + OFF_SLOT) + (s * RPO + row % RPO) * 68 * 4;
      const uint32_t rbar = cl_mapa(su32(sm + OFF_MB), owner);
      cl_st4(cl_mapa(slot + d4 * 4, owner), a0, a1, a2, a3, rbar);
      if (d4 == 0) cl_st2(cl_mapa(slot + 64 * 4, owner), mx, lsum, rbar);
    }
    PROF(6);
    if (tid < nown * 16) {  // owned row s * RPO + (tid >> 4): merge the S partials (FP32, split order), normalize, gate, store
      cl_wait(su32(sm + OFF_MB), 0);
      PROF(7);
      const int lr = tid >> 4, row = s * RPO + lr, d4 = (tid & 15) * 4;
      const float* slots = (const float*)(sm + OFF_SLOT);
      float mx = NEG_INF;
#pragma unroll
      for (int q = 0; q < S; ++q) mx = fmaxf(mx, slots[(q * RPO + lr) * 68 + 64]);
      float den = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
      for (int q = 0; q < S; ++q) {
        const float* p = slots + (q * RPO + lr) * 68;
        const float w = p[64] == NEG_INF ? 0.f : ex2(p[64] - mx);
        den = fmaf(w, p[65], den);
        const float4 v = *(const float4*)(p + d4);
        a0 = fmaf(w, v.x, a0);
        a1 = fmaf(w, v.y, a1);
        a2 = fmaf(w, v.z, a2);
        a3 = fmaf(w, v.w, a3);
      }
      const float f = __fdividef(vs, den);
      uint2 res;
      norm_gate4(a0 * f, a1 * f, a2 * f, a3 * f, *(const uint2*)(sm + OFF_GS + row * 128 + d4 * 2), res);
      *(uint2*)(out + (int64_t)bp * HQ * D + row * D + d4) = res;
    }
    PROF(8);
    return;
  }
  if (tid < 256) {  // this split's partial: 16 rows x 16 float4 -> ws[b][s][row][68]
    const int row = tid >> 4, d4 = (tid & 15) * 4;
    float mx = NEG_INF;
#pragma unroll
    for (int w = 0; w < NW; ++w) mx = fmaxf(mx, red[(w * 16 + row) * 68 + 64]);
    float lsum = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float* p = red + (w * 16 + row) * 68;
      const float mw = p[64];
      const float sc = mw == NEG_INF ? 0.f : ex2(mw - mx);
      lsum = fmaf(sc, p[65], lsum);
      const float4 v = *(const float4*)(p + d4);
      a0 = fmaf(sc, v.x, a0);
      a1 = fmaf(sc, v.y, a1);
      a2 = fmaf(sc, v.z, a2);
      a3 = fmaf(sc, v.w, a3);
    }
    if (mx != NEG_INF) {  // lab swr: this split's row at the fixed reference 0 (log2 units), added into acc[b][row]
      const float f = ex2(mx);
      float* acc = (float*)ws + ((int64_t)bp * 16 + row) * 68;
      swr_add4(acc + d4, make_float4(a0 * f, a1 * f, a2 * f, a3 * f));
      if (d4 == 0) swr_add1(acc + 64, lsum * f);
    }
  }
  PROF(6);
  __syncthreads();  // this CTA's adds are issued and the warp-merge area is dead; bar.sync makes thread 0's release cumulative
  if (tid == 0) *(int*)sm = swr_ticket(cnt + bp, S);
  __syncthreads();
  PROF(7);
  if (*(const int*)sm && tid < 256) {  // the last split of request b: every row from acc (zeroed for the next call)
    const int row = tid >> 4, d4 = (tid & 15) * 4;
    float* acc = (float*)ws + ((int64_t)bp * 16 + row) * 68;
    const float4 o = __ldcg((const float4*)(acc + d4));
    const float lsum = __ldcg(acc + 64);
    const float f = __fdividef(vs, lsum);
    uint2 res;
    norm_gate4(o.x * f, o.y * f, o.z * f, o.w * f, *(const uint2*)(sm + OFF_GS + row * 128 + d4 * 2), res);
    *(uint2*)(out + (int64_t)bp * HQ * D + row * D + d4) = res;
    __stcg((float4*)(acc + d4), make_float4(0.f, 0.f, 0.f, 0.f));  // box 1 zl: after the output store
    if (d4 == 0) __stcg(acc + 64, 0.f);  // the row's 16 threads have used lsum (norm_gate4's shuffles)
  }
  PROF(8);
}

// ---- verify (L = 8): grid (S, B), 4 warpgroups = (KV head h = wg & 1, tile parity kh = wg >> 1): warpgroup (h, kh)
// takes tiles kh, kh + 2, ... of the split for head h's 64 rows (8 tokens x 8 query heads; warp mt holds rows
// 16 mt .. 16 mt + 15 = tokens 2 mt, 2 mt + 1). Q.K^T = wgmma m64n64k32 E4M3 (queries 64B-swizzled, keys from the
// 128B-swizzled tile, both in shared memory); V converted per tile to an MN-major BF16 tile (double-buffered per
// warpgroup); P.V = wgmma m64n64k16 BF16 with P from registers, retired with the next Q.K^T. The split's NT tiles all
// stay resident (one mbarrier each). The two parities merge in shared memory; the split's partial (BF16 O / l, m, l
// per row; BF16, not FP16: outputs can be tiny before the final rmsnorm, see cuda/tail_case.py) goes to ws.
#ifndef SWWS_LATE
#define SWWS_LATE 1  // box 5 swws: 1 = the producer issues tiles >= SWWS_EARLY after the math warpgroups' query prep
#endif
#ifndef SWWS_EARLY
#define SWWS_EARLY 2
#endif
#ifndef SWWS_PREG
#define SWWS_PREG 32  // 640 threads at 96 registers: 128 x 32 + 512 x 112 <= 640 x 96
#endif
#ifndef SWWS_CREG
#define SWWS_CREG 112
#endif
template <int WS>
DEV void sync_m() {  // box 5 swws: the CTA barrier of swv's math warpgroups (with WS the producer has left)
  if constexpr (WS)
    asm volatile("bar.sync 7, 512;" ::: "memory");
  else
    __syncthreads();
}
template <int WS>
DEV void wait_splits_m(unsigned* c, int S) {  // = wait_splits over sync_m
  sync_m<WS>();
  if (threadIdx.x == 0) {
    const unsigned old = arrive(c, S);
    wait_count(c, split_target(old, S));
  }
  sync_m<WS>();
}
template <int S, int NT, int WS, int PG = 0>
__global__ void __launch_bounds__(WS ? 640 : 512, 1) swv(SW_ARGS) {  // box 5 swws: WS = + producer warpgroup 4
  constexpr int L = 8, RPO = (128 + S - 1) / S, TILE = 16384, PROW = 144;
  constexpr int OFF_VH = NT * TILE;                        // BF16 V [warpgroup][buffer][64 keys][128 B]
  constexpr int OFF_QS = OFF_VH, OFF_NS = OFF_VH + 16384;   // staging (BF16 queries, new keys / values) in VH
  constexpr int OFF_Q = OFF_VH + 65536;                    // E4M3 queries [head][64 rows][64 B], 64B-swizzled
  constexpr int OFF_NK = OFF_Q + 8192, OFF_NV = OFF_NK + 2048, OFF_GS = OFF_NV + 4096;
  constexpr int OFF_RT = OFF_GS + RPO * 128, OFF_BAR = OFF_RT + 2048, OFF_IDX = OFF_BAR + 8 * NT;
  constexpr int OFF_MRG = 0, OFF_STG = 40960;  // after the loop: parity-1 partials, then own rows [128][144 B]
  constexpr int OFF_VT = OFF_VH, OFF_ONES = OFF_VH + 32768;  // FP8 V^T [warpgroup][buffer][64 dims][64 B]; 1.0 tile
  static_assert(2 * 4 * 32 * 36 * 4 <= OFF_STG && OFF_STG + 128 * PROW <= NT * TILE, "merge scratch in the tiles");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);  // 1024-aligned (swizzle atoms)
  const uint32_t ring0 = su32(sm);
  // the warp index through a shuffle: warp-uniform, so ptxas keeps the descriptor math in uniform registers
  const int tid = threadIdx.x, warp = __shfl_sync(FULL, tid >> 5, 0), lane = tid & 31;
  const int wg = warp >> 2, h = wg & 1, kh = wg >> 1, mt = warp & 3;
  const int s = blockIdx.x, b = blockIdx.y;
  const bool last = s == S - 1;
  const uint32_t bar0 = ring0 + OFF_BAR;
  PROF(0);
  if (tid == 0) {
    for (int i = 0; i < NT; ++i) mbar_init(bar0 + 8 * i, WS ? 128 : 512);  // box 5 swws: the producer's arrivals
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int seq = seq_lens[b];
  // staging, one cp.async group: queries [token][head][128 B] (2 x 16 B per thread), the owner rows' gates, and on
  // the last split the block's new keys / values [kv][token][KV head][128 B]
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int it = tid + 512 * i;
    if (!WS || wg < 4)  // box 5 swws: the math warpgroups' 1024 query chunks
      cp16(ring0 + OFF_QS + it * 16, qkv + (int64_t)(b * L + (it >> 7)) * ROW + ((it >> 3) & 15) * D + (it & 7) * 8, 16);
  }
  if (tid < RPO * 8) {
    const int R = s * RPO + (tid >> 3), r = R & 63;  // row R = KV head R >> 6, token r >> 3, query head r & 7
    if (R < 128)
      cp16(ring0 + OFF_GS + tid * 16,
           qkv + (int64_t)(b * L + (r >> 3)) * ROW + (HQ + 2 * HKV + (R >> 6) * 8 + (r & 7)) * D + (tid & 7) * 8, 16);
  }
  if (last && tid < 256)
    cp16(ring0 + OFF_NS + tid * 16,
         qkv + (int64_t)(b * L + ((tid >> 4) & 7)) * ROW + (HQ + (tid >> 7) * HKV + ((tid >> 3) & 1)) * D + (tid & 7) * 8, 16);
  cp_commit();
  const int64_t nloc = last && tid < 256 ? cache_loc[b * L + ((tid >> 4) & 7)] : 0;
  const float ks = *ksp, vs = *vsp;
  __syncthreads();  // mbarriers initialized

  PROFV(9, seq);
  const int lo = max(0, seq - (window - 1));
  const int chunk = ((seq - lo + S - 1) / S + 63) & ~63;
  const int start = lo + s * chunk;
  const int n = max(0, min(chunk, seq - start));
  const int ntiles = (n + 63) >> 6;
  if constexpr (WS) {
    if (wg == 4) {  // box 5 swws: the producer warpgroup: the split's page-table rows, then every tile's K / V
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(SWWS_PREG));
      int* idx = (int*)(sm + OFF_IDX);  // the split's cache rows
      const int pq = tid - 512;
#pragma unroll
      for (int j = 0; j < (NT + 1) / 2; ++j) {
        const int tl = pq + 128 * j, pos = start + tl;
        if (tl < n) {
          const int rw = pt[(int64_t)b * pts + ((PG ? PG : page) == 1 ? pos : pos / (PG ? PG : page))];
          idx[tl] = (PG ? PG : page) == 1 ? rw : rw * (PG ? PG : page) + pos % (PG ? PG : page);
        }
      }
      asm volatile("bar.sync 5, 128;" ::: "memory");  // every row of the split is in idx
      const int r0 = pq >> 3, ch = pq & 7;  // per tile: keys r0 + 16 i (i < 4) at 16-B chunk ch (a warp: 4 keys x 8 chunks)
      auto issue = [&](int t) {
        if (t < ntiles) {
          const uint32_t kt = ring0 + t * TILE;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int r = r0 + 16 * i, tl = 64 * t + r;
            const int64_t row = tl < n ? idx[tl] : 0;
            const int sz = tl < n ? 16 : 0;
            cp16(kt + swz(r, ch), kc + row * KVROW + ch * 16, sz);
            cp16(kt + 8192 + swz(r, ch), vc + row * KVROW + ch * 16, sz);
          }
          cp_arrive(bar0 + 8 * t);
        }
      };
#pragma unroll
      for (int t = 0; t < (NT < SWWS_EARLY ? NT : SWWS_EARLY); ++t) issue(t);
      if (SWWS_LATE) asm volatile("bar.sync 6, 640;" ::: "memory");  // the math warpgroups' query prep is done
#pragma unroll
      for (int t = SWWS_EARLY; t < NT; ++t) issue(t);
      asm volatile("cp.async.wait_all;" ::: "memory");  // this warpgroup's copies complete before it exits
      return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(SWWS_CREG));
  } else {
  int* idx = (int*)(sm + OFF_IDX);  // the split's cache rows; warp w fills keys 4w .. 4w + 3 of every tile
  {
    int rw[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tl = 64 * t + 4 * warp + lane, pos = start + tl;
      rw[t] = lane < 4 && tl < n ? pt[(int64_t)b * pts + ((PG ? PG : page) == 1 ? pos : pos / (PG ? PG : page))] : 0;
    }
    PROFV(10, rw[0]);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tl = 64 * t + 4 * warp + lane;
      if (lane < 4 && tl < n) idx[tl] = (PG ? PG : page) == 1 ? rw[t] : rw[t] * (PG ? PG : page) + (start + tl) % (PG ? PG : page);
    }
    __syncwarp();
    const int r = 4 * warp + (lane >> 3), ch = lane & 7;  // every tile: this warp's 4 keys, lane = (key, 16-B chunk)
#pragma unroll
    for (int t = 0; t < (NT < SW_EARLY ? NT : SW_EARLY); ++t) {  // the first tiles now, the rest after the Q prep
      if (t < ntiles) {
        const uint32_t kt = ring0 + t * TILE;
        const int tl = 64 * t + r;
        const int64_t row = tl < n ? idx[tl] : 0;
        const int sz = tl < n ? 16 : 0;
        cp16(kt + swz(r, ch), kc + row * KVROW + ch * 16, sz);
        cp16(kt + 8192 + swz(r, ch), vc + row * KVROW + ch * 16, sz);
        cp_arrive(bar0 + 8 * t);
      }
    }
  }
  }
  PROF(1);

  float2* rt = (float2*)(sm + OFF_RT);  // RoPE (cos, sin): 8 positions x 32 pairs
  if (tid < 256) rt[tid] = rope_cs(seq + (tid >> 5), tid & 31, log2_theta);
  if (last && tid < 192) {  // rows 8-15 of the new-token tiles: masked keys, zero values
    if (tid < 64)
      ((uint4*)(sm + OFF_NK))[64 + tid] = make_uint4(0, 0, 0, 0);
    else
      ((uint4*)(sm + OFF_NV))[128 + (tid - 64)] = make_uint4(0, 0, 0, 0);
  }
  cp_wait<0>();  // the staging group (the key tiles are tracked by the mbarriers, not by groups)
  sync_m<WS>();
#pragma unroll
  for (int i = 0; i < 2; ++i) {  // queries -> E4M3 [KV head][row j * 8 + g][64 B] (64B-swizzled), roped at seq + j
    const int it = tid + 512 * i, j = it >> 7, head = (it >> 3) & 15, part = it & 7;
    float x[8];
    bf16x8(*(const uint4*)(sm + OFF_QS + it * 16), x);
    const float inv = rms8(x);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= inv;
    rope8(x, rt + j * 32 + 4 * part);
    *(uint2*)(sm + OFF_Q + (head >> 3) * 4096 + sw64(j * 8 + (head & 7), part >> 1) + (part & 1) * 8) = fp8x8(x, 1.f);
  }
  if (last && tid < 256) {  // new keys (normalized, roped) / values -> E4M3 -> cache rows; FP8 key tile, BF16 values
    const bool isk = tid < 128;
    const int j = (tid >> 4) & 7, hh = (tid >> 3) & 1, part = tid & 7;
    float x[8];
    bf16x8(*(const uint4*)(sm + OFF_NS + tid * 16), x);
    const float inv = rms8(x);
    if (isk) {
#pragma unroll
      for (int k = 0; k < 8; ++k) x[k] *= inv;
      rope8(x, rt + j * 32 + 4 * part);
    }
    const uint2 pk = fp8x8m(x, 1.f / (isk ? ks : vs));  // scales 1 and 2^-6: exact either way
    *(uint2*)((isk ? kc : vc) + nloc * KVROW + hh * D + part * 8) = pk;
    if (isk)
      *(uint2*)(sm + OFF_NK + swz(j, hh * 4 + (part >> 1)) + (part & 1) * 8) = pk;
    else
      *(uint4*)(sm + OFF_NV + swz256(j, hh * 8 + part)) =
          make_uint4(f8x2_to_bf2s<0x9180>(pk.x), f8x2_to_bf2s<0xB3A2>(pk.x), f8x2_to_bf2s<0x9180>(pk.y),
                     f8x2_to_bf2s<0xB3A2>(pk.y));
  }
  if (tid < 128) ((uint32_t*)(sm + OFF_ONES))[tid] = 0x38383838u;  // E4M3 1.0: the row-sum tile (outside the staging)
  fence_async_smem();  // the queries are read by wgmma (async proxy)
  sync_m<WS>();     // queries and new-token tiles ready; the staging (in the BF16 V area) is dead
  PROF(2);
  if constexpr (WS) {  // box 5 swws: the producer issues the later tiles
    if (SWWS_LATE) asm volatile("bar.arrive 6, 640;" ::: "memory");
  } else if (NT > SW_EARLY) {  // the later tiles' K/V: issued after the first tiles had the memory system to themselves
    int* idx2 = (int*)(sm + OFF_IDX);
    const int r = 4 * warp + (lane >> 3), ch = lane & 7;
#pragma unroll
    for (int t = SW_EARLY; t < NT; ++t) {
      if (t < ntiles) {
        const uint32_t kt = ring0 + t * TILE;
        const int tl = 64 * t + r;
        const int64_t row = tl < n ? idx2[tl] : 0;
        const int sz = tl < n ? 16 : 0;
        cp16(kt + swz(r, ch), kc + row * KVROW + ch * 16, sz);
        cp16(kt + 8192 + swz(r, ch), vc + row * KVROW + ch * 16, sz);
        cp_arrive(bar0 + 8 * t);
      }
    }
  }

  const uint32_t qaddr = ring0 + OFF_Q + h * 4096;
  const float scale = scale_base * ks;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  const int j0 = 2 * mt, j1 = 2 * mt + 1;  // tokens of rows lane/4 and lane/4 + 8 of this warp
  if (last && kh == 1) {  // the block's own keys, while the cached keys land (causal: token j sees new key jn <= j)
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    float sc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t b0, b1, b2, b3;
      ldsm4(su32(sm + OFF_NK + swz(nt * 8 + (lane & 7), h * 4 + (lane >> 3))), b0, b1, b2, b3);
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
      mma8(sc[nt], qa[0], b0, b1);
      mma8(sc[nt], qa[1], b2, b3);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int jn = nt * 8 + (lane & 3) * 2 + (e & 1);
        if (jn >= L || jn > (e < 2 ? j0 : j1)) sc[nt][e] = NEG_INF;
      }
    }
    uint32_t pn[1][4];
    softmax_lazy<2, 8>(sc, scale, m, l, o, pn);
    const int tok = (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      uint32_t b0, b1, b2, b3;
      ldsm4t(su32(sm + OFF_NV + swz256(tok, h * 8 + 2 * dp + (lane >> 4))), b0, b1, b2, b3);
      mma16(o[2 * dp], pn[0], b0, b1);
      mma16(o[2 * dp + 1], pn[0], b2, b3);
    }
  }
  const int lb0 = seq + j0 - (window - 1) - start, lb1 = lb0 + 1;  // first key index each row may see
  // FP8 P.V: this warpgroup's V(t) -> V^T E4M3 (K-major, 64-byte swizzle, keys in attn_vq's slot order) per tile:
  // thread (pw, pj, pi) of the warpgroup: ldmatrix.trans of keys 16 pw .. of dims 32 uu .., key-pair prmt, stmatrix
  const int wtid = tid & 127, pw = wtid >> 5, pj = (wtid >> 3) & 3, pi = wtid & 7;
  uint32_t loff[2], soff[2];
#pragma unroll
  for (int uu = 0; uu < 2; ++uu) {
    loff[uu] = 8192 + swz(16 * pw + pi + 8 * (pj & 1), 4 * h + 2 * uu + (pj >> 1));
    soff[uu] = sw64(32 * uu + 2 * pi + (pj & 1) + 16 * (pj >> 1), pw);
  }
  const uint32_t vtw = ring0 + OFF_VT + wg * 8192;
  const uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vtdesc = gdesc64(vtw);
  const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32), dones = gdesc_ns(ring0 + OFF_ONES);
  // FP8 units: P8 = 2^(s - m + P8_SHIFT) = (1 / P8_UNIT) x the new-token tile's P'V' scale; back after the loop (exact)
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) {
    o[dn][0] *= 1.f / P8_UNIT;
    o[dn][1] *= 1.f / P8_UNIT;
    o[dn][2] *= 1.f / P8_UNIT;
    o[dn][3] *= 1.f / P8_UNIT;
  }
  l[0] *= 1.f / P8_UNIT;
  l[1] *= 1.f / P8_UNIT;
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};  // the loop's row sums (rows r, r, r + 8, r + 8; every column = the sum)
  float th[2] = {m[0] + LAZY8, m[1] + LAZY8};
  float mu[2] = {(m[0] == NEG_INF ? 0.f : m[0]) - P8_SHIFT, (m[1] == NEG_INF ? 0.f : m[1]) - P8_SHIFT};
  uint32_t pa[2][4];  // P as E4M3, the two k32 A fragments
  for (int u = 0, t = kh; t < ntiles; ++u, t += 2) {
    const uint64_t kd0 = kdesc + (uint64_t)(t * (TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vt0 = vtdesc + (uint64_t)((u & 1) * (4096 >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
    mbar_wait(bar0 + 8 * t, 0);
    fence_async_smem();  // box 3 mk_kfence (Codex 06ad2d45): cp.async-landed K (generic proxy) -> the QK wgmma (async proxy)
    if (u == 0) PROF(3);
    float sc[8][4];
    wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
    {  // this head's V(t) -> V^T buffer u & 1 (its last reader, the P.V two tiles back, retired at the previous wait)
      const uint32_t sb = ring0 + t * TILE, vb = vtw + (u & 1) * 4096;
      uint32_t r[2][4];
#pragma unroll
      for (int uu = 0; uu < 2; ++uu) ldsm4t(sb + loff[uu], r[uu][0], r[uu][1], r[uu][2], r[uu][3]);
#pragma unroll
      for (int uu = 0; uu < 2; ++uu)
        stsm4(vb + soff[uu], prmt(r[uu][0], r[uu][1], 0x6420), prmt(r[uu][0], r[uu][1], 0x7531),
              prmt(r[uu][2], r[uu][3], 0x6420), prmt(r[uu][2], r[uu][3], 0x7531));
    }
    fence_async_smem();
    wg_wait<0>();  // Q.K^T(t) and the previous P.V done
    reg_fence(sc);
    reg_fence(o);
    reg_fence4(lacc);
    reg_fence8(pa);
    if (64 * t < lb1 || 64 * t + 64 > n) {  // window edge or partial tile
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 64 * t + nt * 8 + (lane & 3) * 2 + (e & 1);
          if (i >= n || i < (e < 2 ? lb0 : lb1)) sc[nt][e] = NEG_INF;
        }
    }
    softmax_p8(sc, scale, m, th, mu, l, lacc, o, pa, u == 0 && !(last && kh == 1));  // fresh-attn SWV-PEEL
    named_bar(1 + wg, 128);  // the warpgroup's V^T(t) is complete (and its previous P.V retired in every warp)
    wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
  }
  wg_wait<0>();
  reg_fence(o);
  reg_fence4(lacc);
  reg_fence8(pa);  // wgmma operands stay allocated until the last batch reading them has retired
  // back to natural units; the loop's row sums join this lane's new-token partial sums (one lane per row quad)
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) {
    o[dn][0] *= P8_UNIT;
    o[dn][1] *= P8_UNIT;
    o[dn][2] *= P8_UNIT;
    o[dn][3] *= P8_UNIT;
  }
  l[0] = l[0] * P8_UNIT + ((lane & 3) == 0 ? lacc[0] * P8_UNIT : 0.f);
  l[1] = l[1] * P8_UNIT + ((lane & 3) == 0 ? lacc[2] * P8_UNIT : 0.f);
  PROF(4);
  l[0] += __shfl_xor_sync(FULL, l[0], 1);
  l[0] += __shfl_xor_sync(FULL, l[0], 2);
  l[1] += __shfl_xor_sync(FULL, l[1], 1);
  l[1] += __shfl_xor_sync(FULL, l[1], 2);

  sync_m<WS>();  // every warpgroup is done with the tiles: merge scratch and staging reuse them
  float* mrg = (float*)(sm + OFF_MRG) + ((h * 4 + mt) * 32 + lane) * 36;  // this thread's slot (same in both parities)
  if (kh == 1) {
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) *(float4*)(mrg + 4 * dn) = make_float4(o[dn][0], o[dn][1], o[dn][2], o[dn][3]);
    *(float4*)(mrg + 32) = make_float4(m[0], m[1], l[0], l[1]);
  }
  sync_m<WS>();
  if (kh == 0) {  // merge the parities, then stage the split's rows [R][144 B]: O / l in BF16, m, l
    float4 vv[8];  // lab swvm: the parity-1 partial in registers before the first staging store
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) vv[dn] = *(const float4*)(mrg + 4 * dn);
    const float4 ml = *(const float4*)(mrg + 32);
    const float mo[2] = {ml.x, ml.y}, lo2[2] = {ml.z, ml.w};
    float a[2], c[2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float mn = fmaxf(m[hf], mo[hf]), mu = mn == NEG_INF ? 0.f : mn;
      a[hf] = ex2(m[hf] - mu);
      c[hf] = ex2(mo[hf] - mu);
      l[hf] = l[hf] * a[hf] + lo2[hf] * c[hf];
      m[hf] = mn;
    }
    const int g = lane >> 2, c2 = (lane & 3) * 2;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int R = h * 64 + mt * 16 + g + 8 * hf;
      const float inv = l[hf] > 0.f ? __fdividef(1.f, l[hf]) : 0.f;
      uint8_t* p = sm + OFF_STG + R * PROW;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        const float4 v = vv[dn];
        const float x0 = (o[dn][2 * hf] * a[hf] + (hf ? v.z : v.x) * c[hf]) * inv;
        const float x1 = (o[dn][2 * hf + 1] * a[hf] + (hf ? v.w : v.y) * c[hf]) * inv;
        *(uint32_t*)(p + (8 * dn + c2) * 2) = bf2(x0, x1);
      }
      if ((lane & 3) == 0) *(float2*)(p + 128) = make_float2(m[hf], l[hf]);
    }
  }
  sync_m<WS>();
  PROF(5);
  {  // the split's rows -> ws[b][s][128][144 B], 16 B per thread (lab swvm: a thread's loads before its stores)
    uint4 t[3];
#pragma unroll
    for (int k = 0; k < 3; ++k)
      if (tid + 512 * k < 128 * 9) t[k] = *(const uint4*)(sm + OFF_STG + (tid + 512 * k) * 16);
#pragma unroll
    for (int k = 0; k < 3; ++k)
      if (tid + 512 * k < 128 * 9) *(uint4*)(ws + ((int64_t)(b * S + s) * 128) * PROW + (tid + 512 * k) * 16) = t[k];
  }
  PROF(6);
  wait_splits_m<WS>(cnt + b, S);
  PROF(7);
  for (int it = tid; it < ((RPO * 16 + 31) & ~31); it += 512) {  // owner rows, whole warps
    const int lr = it >> 4, d4 = (it & 15) * 4, R = min(s * RPO + lr, 127), r = R & 63;
    float2 ml[S];
    uint2 hv[S];
#pragma unroll
    for (int q = 0; q < S; ++q) {
      const uint8_t* p = ws + ((int64_t)(b * S + q) * 128 + R) * PROW;
      ml[q] = __ldcg((const float2*)(p + 128));
      hv[q] = __ldcg((const uint2*)(p + d4 * 2));
    }
    float mx = NEG_INF;
#pragma unroll
    for (int q = 0; q < S; ++q) mx = fmaxf(mx, ml[q].x);
    float den = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int q = 0; q < S; ++q) {
      const float w = ml[q].x == NEG_INF ? 0.f : ex2(ml[q].x - mx) * ml[q].y;
      den += w;
      const float2 f0 = make_float2(__uint_as_float(hv[q].x << 16), __uint_as_float(hv[q].x & 0xffff0000u));
      const float2 f1 = make_float2(__uint_as_float(hv[q].y << 16), __uint_as_float(hv[q].y & 0xffff0000u));
      a0 = fmaf(w, f0.x, a0);
      a1 = fmaf(w, f0.y, a1);
      a2 = fmaf(w, f1.x, a2);
      a3 = fmaf(w, f1.y, a3);
    }
    const float f = __fdividef(vs, den);
    const bool own = lr < RPO && s * RPO + lr < 128;
    const uint2 g = own ? *(const uint2*)(sm + OFF_GS + lr * 128 + d4 * 2) : make_uint2(0, 0);
    uint2 res;
    norm_gate4(a0 * f, a1 * f, a2 * f, a3 * f, g, res);
    if (own) *(uint2*)(out + (int64_t)(b * L + (r >> 3)) * HQ * D + ((R >> 6) * 8 + (r & 7)) * D + d4) = res;
  }
  PROF(8);
}

template <int S, int NT, int WS, int NP>  // arch2 SWVDP (mk_chain.py B): swv over NP KV-head pairs (heads dp); a copy, so
// swv's names and SASS stay
__global__ void __launch_bounds__(WS ? 640 : 512, 1) swvn(SW_ARGS) {  // box 5 swws: WS = + producer warpgroup 4
  constexpr int L = 8, RPO = (128 + S - 1) / S, TILE = 16384, PROW = 144;
  constexpr int OFF_VH = NT * TILE;                        // BF16 V [warpgroup][buffer][64 keys][128 B]
  constexpr int OFF_QS = OFF_VH, OFF_NS = OFF_VH + 16384;   // staging (BF16 queries, new keys / values) in VH
  constexpr int OFF_Q = OFF_VH + 65536;                    // E4M3 queries [head][64 rows][64 B], 64B-swizzled
  constexpr int OFF_NK = OFF_Q + 8192, OFF_NV = OFF_NK + 2048, OFF_GS = OFF_NV + 4096;
  constexpr int OFF_RT = OFF_GS + RPO * 128, OFF_BAR = OFF_RT + 2048, OFF_IDX = OFF_BAR + 8 * NT;
  constexpr int OFF_MRG = 0, OFF_STG = 40960;  // after the loop: parity-1 partials, then own rows [128][144 B]
  constexpr int OFF_VT = OFF_VH, OFF_ONES = OFF_VH + 32768;  // FP8 V^T [warpgroup][buffer][64 dims][64 B]; 1.0 tile
  static_assert(2 * 4 * 32 * 36 * 4 <= OFF_STG && OFF_STG + 128 * PROW <= NT * TILE, "merge scratch in the tiles");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);  // 1024-aligned (swizzle atoms)
  const uint32_t ring0 = su32(sm);
  // the warp index through a shuffle: warp-uniform, so ptxas keeps the descriptor math in uniform registers
  const int tid = threadIdx.x, warp = __shfl_sync(FULL, tid >> 5, 0), lane = tid & 31;
  const int wg = warp >> 2, h = wg & 1, kh = wg >> 1, mt = warp & 3;
  const int s = blockIdx.x, b = blockIdx.y;
  // arch2 SWVDP: pair pp's heads (q 16 pp.., kv 2 pp..), strides over every pair, the split state keyed by (request, pair)
  constexpr int HQn = HQ * NP, HKVn = HKV * NP, ROWn = (2 * HQn + 2 * HKVn) * D, KVROWn = HKVn * D;
  const int pp = NP > 1 ? (int)blockIdx.z : 0, qo = pp * HQ, ko = pp * HKV, bp = b * NP + pp;
  const bool last = s == S - 1;
  const uint32_t bar0 = ring0 + OFF_BAR;
  PROF(0);
  if (tid == 0) {
    for (int i = 0; i < NT; ++i) mbar_init(bar0 + 8 * i, WS ? 128 : 512);  // box 5 swws: the producer's arrivals
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  const int seq = seq_lens[b];
  // staging, one cp.async group: queries [token][head][128 B] (2 x 16 B per thread), the owner rows' gates, and on
  // the last split the block's new keys / values [kv][token][KV head][128 B]
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int it = tid + 512 * i;
    if (!WS || wg < 4)  // box 5 swws: the math warpgroups' 1024 query chunks
      cp16(ring0 + OFF_QS + it * 16, qkv + (int64_t)(b * L + (it >> 7)) * ROWn + (qo + ((it >> 3) & 15)) * D + (it & 7) * 8, 16);
  }
  if (tid < RPO * 8) {
    const int R = s * RPO + (tid >> 3), r = R & 63;  // row R = KV head R >> 6, token r >> 3, query head r & 7
    if (R < 128)
      cp16(ring0 + OFF_GS + tid * 16,
           qkv + (int64_t)(b * L + (r >> 3)) * ROWn + (HQn + 2 * HKVn + qo + (R >> 6) * 8 + (r & 7)) * D + (tid & 7) * 8, 16);
  }
  if (last && tid < 256)
    cp16(ring0 + OFF_NS + tid * 16,
         qkv + (int64_t)(b * L + ((tid >> 4) & 7)) * ROWn + (HQn + (tid >> 7) * HKVn + ko + ((tid >> 3) & 1)) * D + (tid & 7) * 8, 16);
  cp_commit();
  const int64_t nloc = last && tid < 256 ? cache_loc[b * L + ((tid >> 4) & 7)] : 0;
  const float ks = *ksp, vs = *vsp;
  __syncthreads();  // mbarriers initialized

  PROFV(9, seq);
  const int lo = max(0, seq - (window - 1));
  const int chunk = ((seq - lo + S - 1) / S + 63) & ~63;
  const int start = lo + s * chunk;
  const int n = max(0, min(chunk, seq - start));
  const int ntiles = (n + 63) >> 6;
  if constexpr (WS) {
    if (wg == 4) {  // box 5 swws: the producer warpgroup: the split's page-table rows, then every tile's K / V
      asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(SWWS_PREG));
      int* idx = (int*)(sm + OFF_IDX);  // the split's cache rows
      const int pq = tid - 512;
#pragma unroll
      for (int j = 0; j < (NT + 1) / 2; ++j) {
        const int tl = pq + 128 * j, pos = start + tl;
        if (tl < n) {
          const int rw = pt[(int64_t)b * pts + (page == 1 ? pos : pos / page)];
          idx[tl] = page == 1 ? rw : rw * page + pos % page;
        }
      }
      asm volatile("bar.sync 5, 128;" ::: "memory");  // every row of the split is in idx
      const int r0 = pq >> 3, ch = pq & 7;  // per tile: keys r0 + 16 i (i < 4) at 16-B chunk ch (a warp: 4 keys x 8 chunks)
      auto issue = [&](int t) {
        if (t < ntiles) {
          const uint32_t kt = ring0 + t * TILE;
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int r = r0 + 16 * i, tl = 64 * t + r;
            const int64_t row = tl < n ? idx[tl] : 0;
            const int sz = tl < n ? 16 : 0;
            cp16(kt + swz(r, ch), kc + row * KVROWn + ko * D + ch * 16, sz);
            cp16(kt + 8192 + swz(r, ch), vc + row * KVROWn + ko * D + ch * 16, sz);
          }
          cp_arrive(bar0 + 8 * t);
        }
      };
#pragma unroll
      for (int t = 0; t < (NT < SWWS_EARLY ? NT : SWWS_EARLY); ++t) issue(t);
      if (SWWS_LATE) asm volatile("bar.sync 6, 640;" ::: "memory");  // the math warpgroups' query prep is done
#pragma unroll
      for (int t = SWWS_EARLY; t < NT; ++t) issue(t);
      asm volatile("cp.async.wait_all;" ::: "memory");  // this warpgroup's copies complete before it exits
      return;
    }
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(SWWS_CREG));
  } else {
  int* idx = (int*)(sm + OFF_IDX);  // the split's cache rows; warp w fills keys 4w .. 4w + 3 of every tile
  {
    int rw[NT];
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tl = 64 * t + 4 * warp + lane, pos = start + tl;
      rw[t] = lane < 4 && tl < n ? pt[(int64_t)b * pts + (page == 1 ? pos : pos / page)] : 0;
    }
    PROFV(10, rw[0]);
#pragma unroll
    for (int t = 0; t < NT; ++t) {
      const int tl = 64 * t + 4 * warp + lane;
      if (lane < 4 && tl < n) idx[tl] = page == 1 ? rw[t] : rw[t] * page + (start + tl) % page;
    }
    __syncwarp();
    const int r = 4 * warp + (lane >> 3), ch = lane & 7;  // every tile: this warp's 4 keys, lane = (key, 16-B chunk)
#pragma unroll
    for (int t = 0; t < (NT < SW_EARLY ? NT : SW_EARLY); ++t) {  // the first tiles now, the rest after the Q prep
      if (t < ntiles) {
        const uint32_t kt = ring0 + t * TILE;
        const int tl = 64 * t + r;
        const int64_t row = tl < n ? idx[tl] : 0;
        const int sz = tl < n ? 16 : 0;
        cp16(kt + swz(r, ch), kc + row * KVROWn + ko * D + ch * 16, sz);
        cp16(kt + 8192 + swz(r, ch), vc + row * KVROWn + ko * D + ch * 16, sz);
        cp_arrive(bar0 + 8 * t);
      }
    }
  }
  }
  PROF(1);

  float2* rt = (float2*)(sm + OFF_RT);  // RoPE (cos, sin): 8 positions x 32 pairs
  if (tid < 256) rt[tid] = rope_cs(seq + (tid >> 5), tid & 31, log2_theta);
  if (last && tid < 192) {  // rows 8-15 of the new-token tiles: masked keys, zero values
    if (tid < 64)
      ((uint4*)(sm + OFF_NK))[64 + tid] = make_uint4(0, 0, 0, 0);
    else
      ((uint4*)(sm + OFF_NV))[128 + (tid - 64)] = make_uint4(0, 0, 0, 0);
  }
  cp_wait<0>();  // the staging group (the key tiles are tracked by the mbarriers, not by groups)
  sync_m<WS>();
#pragma unroll
  for (int i = 0; i < 2; ++i) {  // queries -> E4M3 [KV head][row j * 8 + g][64 B] (64B-swizzled), roped at seq + j
    const int it = tid + 512 * i, j = it >> 7, head = (it >> 3) & 15, part = it & 7;
    float x[8];
    bf16x8(*(const uint4*)(sm + OFF_QS + it * 16), x);
    const float inv = rms8(x);
#pragma unroll
    for (int k = 0; k < 8; ++k) x[k] *= inv;
    rope8(x, rt + j * 32 + 4 * part);
    *(uint2*)(sm + OFF_Q + (head >> 3) * 4096 + sw64(j * 8 + (head & 7), part >> 1) + (part & 1) * 8) = fp8x8(x, 1.f);
  }
  if (last && tid < 256) {  // new keys (normalized, roped) / values -> E4M3 -> cache rows; FP8 key tile, BF16 values
    const bool isk = tid < 128;
    const int j = (tid >> 4) & 7, hh = (tid >> 3) & 1, part = tid & 7;
    float x[8];
    bf16x8(*(const uint4*)(sm + OFF_NS + tid * 16), x);
    const float inv = rms8(x);
    if (isk) {
#pragma unroll
      for (int k = 0; k < 8; ++k) x[k] *= inv;
      rope8(x, rt + j * 32 + 4 * part);
    }
    const uint2 pk = fp8x8m(x, 1.f / (isk ? ks : vs));  // scales 1 and 2^-6: exact either way
    *(uint2*)((isk ? kc : vc) + nloc * KVROWn + (ko + hh) * D + part * 8) = pk;
    if (isk)
      *(uint2*)(sm + OFF_NK + swz(j, hh * 4 + (part >> 1)) + (part & 1) * 8) = pk;
    else
      *(uint4*)(sm + OFF_NV + swz256(j, hh * 8 + part)) =
          make_uint4(f8x2_to_bf2s<0x9180>(pk.x), f8x2_to_bf2s<0xB3A2>(pk.x), f8x2_to_bf2s<0x9180>(pk.y),
                     f8x2_to_bf2s<0xB3A2>(pk.y));
  }
  if (tid < 128) ((uint32_t*)(sm + OFF_ONES))[tid] = 0x38383838u;  // E4M3 1.0: the row-sum tile (outside the staging)
  fence_async_smem();  // the queries are read by wgmma (async proxy)
  sync_m<WS>();     // queries and new-token tiles ready; the staging (in the BF16 V area) is dead
  PROF(2);
  if constexpr (WS) {  // box 5 swws: the producer issues the later tiles
    if (SWWS_LATE) asm volatile("bar.arrive 6, 640;" ::: "memory");
  } else if (NT > SW_EARLY) {  // the later tiles' K/V: issued after the first tiles had the memory system to themselves
    int* idx2 = (int*)(sm + OFF_IDX);
    const int r = 4 * warp + (lane >> 3), ch = lane & 7;
#pragma unroll
    for (int t = SW_EARLY; t < NT; ++t) {
      if (t < ntiles) {
        const uint32_t kt = ring0 + t * TILE;
        const int tl = 64 * t + r;
        const int64_t row = tl < n ? idx2[tl] : 0;
        const int sz = tl < n ? 16 : 0;
        cp16(kt + swz(r, ch), kc + row * KVROWn + ko * D + ch * 16, sz);
        cp16(kt + 8192 + swz(r, ch), vc + row * KVROWn + ko * D + ch * 16, sz);
        cp_arrive(bar0 + 8 * t);
      }
    }
  }

  const uint32_t qaddr = ring0 + OFF_Q + h * 4096;
  const float scale = scale_base * ks;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  const int j0 = 2 * mt, j1 = 2 * mt + 1;  // tokens of rows lane/4 and lane/4 + 8 of this warp
  if (last && kh == 1) {  // the block's own keys, while the cached keys land (causal: token j sees new key jn <= j)
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    float sc[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      uint32_t b0, b1, b2, b3;
      ldsm4(su32(sm + OFF_NK + swz(nt * 8 + (lane & 7), h * 4 + (lane >> 3))), b0, b1, b2, b3);
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
      mma8(sc[nt], qa[0], b0, b1);
      mma8(sc[nt], qa[1], b2, b3);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int jn = nt * 8 + (lane & 3) * 2 + (e & 1);
        if (jn >= L || jn > (e < 2 ? j0 : j1)) sc[nt][e] = NEG_INF;
      }
    }
    uint32_t pn[1][4];
    softmax_lazy<2, 8>(sc, scale, m, l, o, pn);
    const int tok = (lane & 7) + ((lane >> 3) & 1) * 8;
#pragma unroll
    for (int dp = 0; dp < 4; ++dp) {
      uint32_t b0, b1, b2, b3;
      ldsm4t(su32(sm + OFF_NV + swz256(tok, h * 8 + 2 * dp + (lane >> 4))), b0, b1, b2, b3);
      mma16(o[2 * dp], pn[0], b0, b1);
      mma16(o[2 * dp + 1], pn[0], b2, b3);
    }
  }
  const int lb0 = seq + j0 - (window - 1) - start, lb1 = lb0 + 1;  // first key index each row may see
  // FP8 P.V: this warpgroup's V(t) -> V^T E4M3 (K-major, 64-byte swizzle, keys in attn_vq's slot order) per tile:
  // thread (pw, pj, pi) of the warpgroup: ldmatrix.trans of keys 16 pw .. of dims 32 uu .., key-pair prmt, stmatrix
  const int wtid = tid & 127, pw = wtid >> 5, pj = (wtid >> 3) & 3, pi = wtid & 7;
  uint32_t loff[2], soff[2];
#pragma unroll
  for (int uu = 0; uu < 2; ++uu) {
    loff[uu] = 8192 + swz(16 * pw + pi + 8 * (pj & 1), 4 * h + 2 * uu + (pj >> 1));
    soff[uu] = sw64(32 * uu + 2 * pi + (pj & 1) + 16 * (pj >> 1), pw);
  }
  const uint32_t vtw = ring0 + OFF_VT + wg * 8192;
  const uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vtdesc = gdesc64(vtw);
  const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32), dones = gdesc_ns(ring0 + OFF_ONES);
  // FP8 units: P8 = 2^(s - m + P8_SHIFT) = (1 / P8_UNIT) x the new-token tile's P'V' scale; back after the loop (exact)
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) {
    o[dn][0] *= 1.f / P8_UNIT;
    o[dn][1] *= 1.f / P8_UNIT;
    o[dn][2] *= 1.f / P8_UNIT;
    o[dn][3] *= 1.f / P8_UNIT;
  }
  l[0] *= 1.f / P8_UNIT;
  l[1] *= 1.f / P8_UNIT;
  float lacc[4] = {0.f, 0.f, 0.f, 0.f};  // the loop's row sums (rows r, r, r + 8, r + 8; every column = the sum)
  float th[2] = {m[0] + LAZY8, m[1] + LAZY8};
  float mu[2] = {(m[0] == NEG_INF ? 0.f : m[0]) - P8_SHIFT, (m[1] == NEG_INF ? 0.f : m[1]) - P8_SHIFT};
  uint32_t pa[2][4];  // P as E4M3, the two k32 A fragments
  for (int u = 0, t = kh; t < ntiles; ++u, t += 2) {
    const uint64_t kd0 = kdesc + (uint64_t)(t * (TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vt0 = vtdesc + (uint64_t)((u & 1) * (4096 >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
    mbar_wait(bar0 + 8 * t, 0);
    fence_async_smem();  // box 3 mk_kfence (Codex 06ad2d45): cp.async-landed K (generic proxy) -> the QK wgmma (async proxy)
    if (u == 0) PROF(3);
    float sc[8][4];
    wg_qk_batch_ss(sc, qd0, qd1, kd0, kd1);
    {  // this head's V(t) -> V^T buffer u & 1 (its last reader, the P.V two tiles back, retired at the previous wait)
      const uint32_t sb = ring0 + t * TILE, vb = vtw + (u & 1) * 4096;
      uint32_t r[2][4];
#pragma unroll
      for (int uu = 0; uu < 2; ++uu) ldsm4t(sb + loff[uu], r[uu][0], r[uu][1], r[uu][2], r[uu][3]);
#pragma unroll
      for (int uu = 0; uu < 2; ++uu)
        stsm4(vb + soff[uu], prmt(r[uu][0], r[uu][1], 0x6420), prmt(r[uu][0], r[uu][1], 0x7531),
              prmt(r[uu][2], r[uu][3], 0x6420), prmt(r[uu][2], r[uu][3], 0x7531));
    }
    fence_async_smem();
    wg_wait<0>();  // Q.K^T(t) and the previous P.V done
    reg_fence(sc);
    reg_fence(o);
    reg_fence4(lacc);
    reg_fence8(pa);
    if (64 * t < lb1 || 64 * t + 64 > n) {  // window edge or partial tile
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 64 * t + nt * 8 + (lane & 3) * 2 + (e & 1);
          if (i >= n || i < (e < 2 ? lb0 : lb1)) sc[nt][e] = NEG_INF;
        }
    }
    softmax_p8(sc, scale, m, th, mu, l, lacc, o, pa, u == 0 && !(last && kh == 1));  // fresh-attn SWV-PEEL
    named_bar(1 + wg, 128);  // the warpgroup's V^T(t) is complete (and its previous P.V retired in every warp)
    wg_pv8_l_batch(o, lacc, pa, vt0, vt1, dones);
  }
  wg_wait<0>();
  reg_fence(o);
  reg_fence4(lacc);
  reg_fence8(pa);  // wgmma operands stay allocated until the last batch reading them has retired
  // back to natural units; the loop's row sums join this lane's new-token partial sums (one lane per row quad)
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) {
    o[dn][0] *= P8_UNIT;
    o[dn][1] *= P8_UNIT;
    o[dn][2] *= P8_UNIT;
    o[dn][3] *= P8_UNIT;
  }
  l[0] = l[0] * P8_UNIT + ((lane & 3) == 0 ? lacc[0] * P8_UNIT : 0.f);
  l[1] = l[1] * P8_UNIT + ((lane & 3) == 0 ? lacc[2] * P8_UNIT : 0.f);
  PROF(4);
  l[0] += __shfl_xor_sync(FULL, l[0], 1);
  l[0] += __shfl_xor_sync(FULL, l[0], 2);
  l[1] += __shfl_xor_sync(FULL, l[1], 1);
  l[1] += __shfl_xor_sync(FULL, l[1], 2);

  sync_m<WS>();  // every warpgroup is done with the tiles: merge scratch and staging reuse them
  float* mrg = (float*)(sm + OFF_MRG) + ((h * 4 + mt) * 32 + lane) * 36;  // this thread's slot (same in both parities)
  if (kh == 1) {
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) *(float4*)(mrg + 4 * dn) = make_float4(o[dn][0], o[dn][1], o[dn][2], o[dn][3]);
    *(float4*)(mrg + 32) = make_float4(m[0], m[1], l[0], l[1]);
  }
  sync_m<WS>();
  if (kh == 0) {  // merge the parities, then stage the split's rows [R][144 B]: O / l in BF16, m, l
    float4 vv[8];  // lab swvm: the parity-1 partial in registers before the first staging store
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) vv[dn] = *(const float4*)(mrg + 4 * dn);
    const float4 ml = *(const float4*)(mrg + 32);
    const float mo[2] = {ml.x, ml.y}, lo2[2] = {ml.z, ml.w};
    float a[2], c[2];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float mn = fmaxf(m[hf], mo[hf]), mu = mn == NEG_INF ? 0.f : mn;
      a[hf] = ex2(m[hf] - mu);
      c[hf] = ex2(mo[hf] - mu);
      l[hf] = l[hf] * a[hf] + lo2[hf] * c[hf];
      m[hf] = mn;
    }
    const int g = lane >> 2, c2 = (lane & 3) * 2;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int R = h * 64 + mt * 16 + g + 8 * hf;
      const float inv = l[hf] > 0.f ? __fdividef(1.f, l[hf]) : 0.f;
      uint8_t* p = sm + OFF_STG + R * PROW;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        const float4 v = vv[dn];
        const float x0 = (o[dn][2 * hf] * a[hf] + (hf ? v.z : v.x) * c[hf]) * inv;
        const float x1 = (o[dn][2 * hf + 1] * a[hf] + (hf ? v.w : v.y) * c[hf]) * inv;
        *(uint32_t*)(p + (8 * dn + c2) * 2) = bf2(x0, x1);
      }
      if ((lane & 3) == 0) *(float2*)(p + 128) = make_float2(m[hf], l[hf]);
    }
  }
  sync_m<WS>();
  PROF(5);
  {  // the split's rows -> ws[b][s][128][144 B], 16 B per thread (lab swvm: a thread's loads before its stores)
    uint4 t[3];
#pragma unroll
    for (int k = 0; k < 3; ++k)
      if (tid + 512 * k < 128 * 9) t[k] = *(const uint4*)(sm + OFF_STG + (tid + 512 * k) * 16);
#pragma unroll
    for (int k = 0; k < 3; ++k)
      if (tid + 512 * k < 128 * 9) *(uint4*)(ws + ((int64_t)(bp * S + s) * 128) * PROW + (tid + 512 * k) * 16) = t[k];
  }
  PROF(6);
  wait_splits_m<WS>(cnt + bp, S);
  PROF(7);
  for (int it = tid; it < ((RPO * 16 + 31) & ~31); it += 512) {  // owner rows, whole warps
    const int lr = it >> 4, d4 = (it & 15) * 4, R = min(s * RPO + lr, 127), r = R & 63;
    float2 ml[S];
    uint2 hv[S];
#pragma unroll
    for (int q = 0; q < S; ++q) {
      const uint8_t* p = ws + ((int64_t)(bp * S + q) * 128 + R) * PROW;
      ml[q] = __ldcg((const float2*)(p + 128));
      hv[q] = __ldcg((const uint2*)(p + d4 * 2));
    }
    float mx = NEG_INF;
#pragma unroll
    for (int q = 0; q < S; ++q) mx = fmaxf(mx, ml[q].x);
    float den = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int q = 0; q < S; ++q) {
      const float w = ml[q].x == NEG_INF ? 0.f : ex2(ml[q].x - mx) * ml[q].y;
      den += w;
      const float2 f0 = make_float2(__uint_as_float(hv[q].x << 16), __uint_as_float(hv[q].x & 0xffff0000u));
      const float2 f1 = make_float2(__uint_as_float(hv[q].y << 16), __uint_as_float(hv[q].y & 0xffff0000u));
      a0 = fmaf(w, f0.x, a0);
      a1 = fmaf(w, f0.y, a1);
      a2 = fmaf(w, f1.x, a2);
      a3 = fmaf(w, f1.y, a3);
    }
    const float f = __fdividef(vs, den);
    const bool own = lr < RPO && s * RPO + lr < 128;
    const uint2 g = own ? *(const uint2*)(sm + OFF_GS + lr * 128 + d4 * 2) : make_uint2(0, 0);
    uint2 res;
    norm_gate4(a0 * f, a1 * f, a2 * f, a3 * f, g, res);
    if (own) *(uint2*)(out + (int64_t)(b * L + (r >> 3)) * HQn * D + (qo + (R >> 6) * 8 + (r & 7)) * D + d4) = res;
  }
  PROF(8);
}

}  // namespace swa
"""
_SW_KERNELS = {}  # name -> (kernel, CTAs of it that can be resident at once)
_SW_PLANS = {}
_SW_COUNTERS = {}  # (batch, q_len, splits) -> int32 [batch]: +splits modulo floor(2**32/splits)*splits
_SW_ACC = {}  # lab swr: (batch, q_len) -> FP32 row accumulators, zero between calls


class _SwAttr(ctypes.Structure):  # CUlaunchAttribute: id, 4 bytes padding, a 64-byte value union (here an int)
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_int), ("value", ctypes.c_int), ("rest", ctypes.c_int * 15)]


_SW_COOP = _SwAttr(2, 0, 1)  # CU_LAUNCH_ATTRIBUTE_COOPERATIVE = 1: every CTA resident (the splits wait for each other)
_SW_CL = {}  # arch (mk_r2a.py): CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4, value = (C, 1, 1)


def _sw_cluster(C):  # arch (mk_r2a.py, = box 2's mk_swcm.py)
    if C not in _SW_CL:
        a = _SW_CL[C] = _SwAttr(4, 0, C)
        a.rest[0] = a.rest[1] = 1
    return _SW_CL[C]


def _sw_clusters(name, smem, threads, S, B):  # arch (mk_r2a.py, = box 2's): co-resident clusters of S of this kernel
    n = ctypes.c_int()
    cfg = _LaunchConfig((ctypes.c_uint * 3)(S, B, 1), (ctypes.c_uint * 3)(threads, 1, 1), smem, None,
                        ctypes.cast(ctypes.byref(_sw_cluster(S)), ctypes.c_void_p), 1)
    fn = _sw_kernel(name, smem, threads)[0]
    rc = torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveClusters(ctypes.byref(n), fn.func, ctypes.byref(cfg))
    return n.value if rc == 0 else 0  # arch2 LOCK: a failed query = 0 clusters, so _sw_plan takes the plain swd plan


# >>> box4 SCHED-SW (Attention ATT-T120, okc/muse_attention_decode/box4/sched/mk_sched.py): v32s red: SWV-RED's RED: the early read + a non-returning release tail.
# Only swa::swv<4, 8, 1, 1> compiles from _SCH_SRC (an edited copy of _SW_SRC) with _SCH_OPTS; every other
# kernel compiles from the unchanged _SW_SRC with no options, so its SASS is byte-identical to 2cc67fef's.
_SCH_NAME = 'swa::swv<4, 8, 1, 1>'
_SCH_OPTS = None
_SCH_REGION = ('__global__ void __launch_bounds__(WS ? 640 : 512, 1) swv(SW_ARGS) {', 'template <int S, int NT, int WS, int NP>')
_SCH_EDITS = [(r'''  cp_commit();
  const int64_t nloc = last && tid < 256 ? cache_loc[b * L + ((tid >> 4) & 7)] : 0;
''', r'''  cp_commit();
  // box4 SCHED-SW pre (= fresh-attn SWV-RED PRE, #3771, at this instance only): thread 0 loads the counter now
  unsigned red_v = 0u;
  if (tid == 0) asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(red_v) : "l"(cnt + b) : "memory");
  const int64_t nloc = last && tid < 256 ? cache_loc[b * L + ((tid >> 4) & 7)] : 0;
''', 1), (r'''  sync_m<WS>();     // queries and new-token tiles ready; the staging (in the BF16 V area) is dead
  PROF(2);
''', r'''  sync_m<WS>();     // queries and new-token tiles ready; the staging (in the BF16 V area) is dead
  PROF(2);
  if (tid == 0)  // box4 SCHED-SW pre: the target in the 4 free bytes after the 1.0 tile
    asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(ring0 + OFF_ONES + 512), "r"(split_target(red_v, S)) : "memory");
''', 1), (r'''  wait_splits_m<WS>(cnt + b, S);
  PROF(7);
''', r'''  {  // box4 SCHED-SW red (= SWV-RED RED): the barrier, a non-returning release, the early target, the acquire poll
    sync_m<WS>();
    if (tid == 0) {
      unsigned target;
      asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(target) : "r"(ring0 + OFF_ONES + 512) : "memory");
      asm volatile("red.release.gpu.global.add.u32 [%0], 1;" ::"l"(cnt + b) : "memory");
      wait_count(cnt + b, target);
    }
    sync_m<WS>();
  }
  PROF(7);
''', 1)]
_SCH_GLOBAL = []


def _sch_src(src):
    a = src.index(_SCH_REGION[0])
    b = src.index(_SCH_REGION[1], a)
    body = src[a:b]
    for old, new, n in _SCH_EDITS:
        assert body.count(old) == n, ('SCHED-SW anchor', old[:60], body.count(old), n)
        body = body.replace(old, new)
    out = src[:a] + body + src[b:]
    for old, new, n in _SCH_GLOBAL:
        assert out.count(old) == n, ('SCHED-SW global anchor', old[:60], out.count(old), n)
        out = out.replace(old, new)
    return '' + out


_SCH_SRC = _sch_src(_SW_SRC)
# <<< box4 SCHED-SW

# >>> s-attn-hsplit SWD-F16N (mk_swdf.py): swa::swdf = swd with dec_step_f; compiles from _SWF_SRC, production names keep _SW_SRC

_SWF_SWD_BEGIN = r"""template <int S, int NW, int TPW, int CM = 0, int PG = 0>  // arch R2a (mk_r2a.py): CM 1 = the splits merge in an S-CTA cluster
__global__ void __launch_bounds__(NW * 32, 1) swd(SW_ARGS) {"""
_SWF_SWD_END = "template <int S, int NW, int TPW, int NP, int CM = 0>  // prefill-attn SWDN (ATT-T83): swd over NP KV-head pairs, grid z = pair"
_SWF_DEC_BEGIN = "DEV void dec_step(const uint8_t* kt, const uint8_t* vt, int nv, int lane, const uint32_t (&qa)[4][4], float scale,"
_SWF_DEC_END = "\n#define SW_ARGS"
_SWF_QK_OLD = r"""  float sc[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int tok = nt * 8 + (lane & 7);
    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;"""
_SWF_QK_TAIL = "  if (nv < 16) {\n"
_SWF_PRE = r"""// ---- s-attn-hsplit SWD-F16N: FP16 helpers (decf's, attention_lot16_cda96496.py:5817-5830) and dec_step_f ----
DEV void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void f8x4_f16(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
"""
_SWF_QK_NEW = r"""  float sc[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {  // SWD-F16N: decf's dec_tile block, explicit FP16 chains (Q's zero halves are not added)
    const int tok = nt * 8 + (lane & 7);
    uint32_t b[8], bl[8], bh[8];
    ldsm4(su32(kt + swz(tok, lane >> 3)), b[0], b[1], b[2], b[3]);
    ldsm4(su32(kt + swz(tok, 4 + (lane >> 3))), b[4], b[5], b[6], b[7]);
#pragma unroll
    for (int k = 0; k < 8; ++k) f8x4_f16(b[k], bl[k], bh[k]);
    float x[4][4];
#pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
      x[k2][0] = x[k2][1] = x[k2][2] = x[k2][3] = 0.f;
      mma_f16(x[k2], qh[k2], bl[2 * k2], bl[2 * k2 + 1]);
      mma_f16(x[k2], qh[k2] + 4, bh[2 * k2], bh[2 * k2 + 1]);
    }
    sc[nt][0] = x[0][0] + x[1][0];
    sc[nt][1] = x[0][1] + x[1][1];
    sc[nt][2] = x[2][2] + x[3][2];
    sc[nt][3] = x[2][3] + x[3][3];
  }
"""
_SWF_EDITS = [
    ("swd(SW_ARGS) {", "swdf(SW_ARGS) {  // SWD-F16N: swd with dec_step_f"),
    ("  const float scale = scale_base * ks;\n  float ot[2][4][4];",
     "  uint32_t qh[4][8];  // SWD-F16N: Q's E4M3 fragments as FP16 (lo halves 0..3, hi halves 4..7), once per CTA\n"
     "#pragma unroll\n  for (int k = 0; k < 4; ++k)\n#pragma unroll\n    for (int r = 0; r < 4; ++r) f8x4_f16(qa[k][r], qh[k][r], qh[k][4 + r]);\n"
     "  const float scale = scale_base * ks;\n  float ot[2][4][4];"),
    ("dec_step(sm + OFF_NK, sm + OFF_NV, 1, lane, qa, scale, m, l, ot);", "dec_step_f(sm + OFF_NK, sm + OFF_NV, 1, lane, qh, scale, m, l, ot);"),
    ("dec_step(wb + c * 4096, wb + c * 4096 + 2048, wn - 16 * c, lane, qa, scale, m, l, ot);",
     "dec_step_f(wb + c * 4096, wb + c * 4096 + 2048, wn - 16 * c, lane, qh, scale, m, l, ot);"),
]


def _swdf_src(src):
    a = src.index(_SWF_DEC_BEGIN)
    b = src.index(_SWF_DEC_END, a)
    dec = src[a:b]
    assert dec.count(_SWF_QK_OLD) == 1 and dec.count(_SWF_QK_TAIL) == 1, "dec_step anchors"
    qs, qe = dec.index(_SWF_QK_OLD), dec.index(_SWF_QK_TAIL)
    head = dec[:qs].replace("DEV void dec_step(", "DEV void dec_step_f(", 1).replace("const uint32_t (&qa)[4][4]", "const uint32_t (&qh)[4][8]", 1)
    assert "dec_step_f(" in head and "(&qh)[4][8]" in head
    dec_f = head + _SWF_QK_NEW + dec[qe:]
    s0 = src.index(_SWF_SWD_BEGIN)
    s1 = src.index(_SWF_SWD_END, s0)
    assert s0 > b, "swd must follow dec_step"
    swdf = src[s0:s1]
    for old, new in _SWF_EDITS:
        assert swdf.count(old) == 1, ("SWD-F16N anchor", old[:70], swdf.count(old))
        swdf = swdf.replace(old, new)
    assert "dec_step(" not in swdf
    return src[:b] + "\n" + _SWF_PRE + dec_f + src[b:s1] + swdf + src[s1:]


_SWF_SRC = _swdf_src(_SW_SRC)
# <<< s-attn-hsplit SWD-F16N


def _sw_kernel(name, smem, threads):
    k = _SW_KERNELS.get(name)
    if k is None:
        sch = name == _SCH_NAME  # box4 SCHED-SW: the target instance only
        fn = _scf_cc(_SWF_SRC if name.startswith('swa::swdf<') else (_SCH_SRC if sch else _SW_SRC), name, compute_capability="90a",
                                        nvcc_options=_SCH_OPTS if sch else None)  # s-attn-hsplit SWD-F16N: the twin from _SWF_SRC
        fn.set_shared_memory_config(smem)
        lib = torch.cuda._utils._get_gpu_runtime_library()
        per_sm = ctypes.c_int(0)
        lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(per_sm), fn.func, threads, smem)
        k = _SW_KERNELS[name] = (fn, per_sm.value * torch.cuda.get_device_properties().multi_processor_count)
    return k


_SW_REFUSED = set()  # arch2 SWFB: devices whose sliding cooperative / cluster launch the driver refused
SW_CHUNK = 1  # (arch mk_scm.py: merged under the RULES §3 routing exception) web-latency (mk_swchunk.py, ATT-T32): 1 = a sliding batch with no _sw_plan runs as chunked cooperative launches
SW_CHUNK_MIN_B, SW_CHUNK_MAX_B = 34, 64  # web-latency ATT-T32: chunked only in [34, 64): verify's first planless batch .. sliding verify FA3
SWWS_MIN_NT = 6  # box 5 swws: swv<S, NT, 1> (producer warpgroup) for splits of >= 6 key tiles
SW_DP = 1  # arch2 SWVDP: sliding verify at q == 8 kv, kv even (heads dp) on swvn<S, NT, WS, kv / 2>; 0 = today's routing


def _sw_plan(cfg):
    """(kernel name, splits S, threads, shared memory): the most splits (4..8) whose B x S CTAs can all be resident
    (the launch is cooperative), else None."""
    NP = cfg.get("num_kv_heads", 2) // 2  # arch2 SWVDP: KV-head pairs per request (tp8: 1)
    key = (cfg["batch"], cfg["q_len"], cfg["window"], SW_DECODE_WARPS, SW_R2A_CM, NP, bool(SW_PG1 and cfg["page_size"] == 1))  # web-attn PG1-SW
    if key not in _SW_PLANS:
        B, L, window = key[:3]
        _SW_PLANS[key] = None
        if L == 1 and SW_R2A_CM:  # arch (mk_r2a.py): the cluster instance, if all B clusters co-reside at 1 CTA/SM
            S, nw = SW_R2A_CM, _SW_R2A_NW[SW_R2A_CM]
            chunk = triton.cdiv(triton.cdiv(window - 1, S), 16) * 16
            tpw = triton.cdiv(triton.cdiv(chunk, nw), 16) * 16
            name, threads = f"swa::swd<{S}, {nw}, {tpw}, 1{', 1' if key[6] else ''}>", nw * 32  # web-attn PG1-SW
            smem = (max(nw * tpw * 256, nw * 16 * 68 * 4) + 1024 + 2048 + 16 * 128 + 512 + 4096 + 256
                    + S * triton.cdiv(16, S) * 68 * 4 + 16)  # + receive slots and the owner mbarrier
            nsm = torch.cuda.get_device_properties().multi_processor_count
            if tpw <= 32 and _sw_kernel(name, smem, threads)[1] == nsm and B <= _sw_clusters(name, smem, threads, S, B):
                _SW_PLANS[key] = (name, S, threads, smem, _sw_cluster(S))
                return _SW_PLANS[key]
        for S in range(8, 3, -1):
            if L == 1:  # = swd's carve-up: keys + values (or the warp merge), queries, staging, new-token tiles, RoPE
                nw = SW_DECODE_WARPS
                chunk = triton.cdiv(triton.cdiv(window - 1, S), 16) * 16
                tpw = triton.cdiv(triton.cdiv(chunk, nw), 16) * 16
                name, threads = f"swa::swd<{S}, {nw}, {tpw}{', 0, 1' if key[6] else ''}>", nw * 32  # web-attn PG1-SW
                smem = max(nw * tpw * 256, nw * 16 * 68 * 4) + 1024 + 2048 + 16 * 128 + 512 + 4096 + 256  # lab swr: 16 gate rows
            else:  # = swv's carve-up: key tiles, BF16 V (4 x 2), queries, new-token tiles, gates, RoPE, mbarriers, rows
                nt = triton.cdiv(triton.cdiv(window - 1, S), 64)
                ws_ = int(nt >= SWWS_MIN_NT)  # box 5 swws: the producer-warpgroup instance
                name, threads = (f"swa::swvn<{S}, {nt}, {ws_}, {NP}>" if NP > 1 else f"swa::swv<{S}, {nt}, {ws_}{', 1' if key[6] else ''}>"), 640 if ws_ else 512  # arch2 SWVDP
                smem = (1024 + nt * 16384 + 65536 + 8192 + 2048 + 4096 + triton.cdiv(128, S) * 128 + 2048 + 8 * nt
                        + nt * 64 * 4)
            if B * NP * S <= _sw_kernel(name, smem, threads)[1]:  # arch2 SWVDP: every pair's splits resident
                _SW_PLANS[key] = (name, S, threads, smem, _SW_COOP)
                break
    return _SW_PLANS[key]


def _sw_chunks(cfg):
    """web-latency ATT-T32: [(b0, b1, plan)] for the fewest near-equal chunks that each have a plan, when the whole batch has none
    (SW_CHUNK on, SW_CHUNK_MIN_B <= B < SW_CHUNK_MAX_B), else None."""
    B = cfg["batch"]
    dp = cfg.get("num_kv_heads", 2) > 2  # arch2 SWVDP: heads dp chunks at any batch
    if not SW_CHUNK or not (dp or SW_CHUNK_MIN_B <= B < SW_CHUNK_MAX_B) or _sw_plan(cfg) is not None:
        return None
    for n in range(2, B + 1):
        sizes = [B // n + (i < B % n) for i in range(n)]
        plans = [_sw_plan({**cfg, "batch": sz}) for sz in sizes]
        if all(p is not None for p in plans):
            ends = [sum(sizes[:i + 1]) for i in range(n)]
            return [(e - sz, e, p) for e, sz, p in zip(ends, sizes, plans)]
    return None


def _sw_ok(cfg):
    return (SW_CUDA and torch.cuda.current_device() not in _SW_REFUSED and 2048 >= cfg["window"] > 1 and cfg["batch"] >= SW_MIN_BATCH
            and cfg["q_len"] in (1, 8) and (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 or (SW_DP and cfg["q_len"] == 8 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["num_kv_heads"] % 2 == 0))  # arch2 SWVDP
            and cfg["head_dim"] == 64 and (_sw_plan(cfg) is not None or _sw_chunks(cfg) is not None))  # web-latency ATT-T32


def _sw_cuda(data):
    cfg = data["config"]
    B, L = cfg["batch"], cfg["q_len"]
    plan = _sw_plan(cfg)
    out = torch.empty((B, L, cfg["num_q_heads"] * 64), dtype=torch.bfloat16, device=data["qkv"].device)  # arch2 SWVDP: dp width
    launches = [(0, B, plan)] if plan is not None else _sw_chunks(cfg)  # web-latency ATT-T32: else chunked cooperative launches
    for b0, b1, p in launches:
        if _sw_launch(data, p, b0, b1, out) != 0:  # arch2 SWFB: refused (fewer co-resident CTAs / clusters than the query said)
            _SW_REFUSED.add(torch.cuda.current_device())  # the non-sw paths from now on, as _cuda_dsk's _DSK_OK
            return None
    return out


SWDN_ON = True  # prefill-attn SWDN (ATT-T83): heads dp sliding decode at batch >= 2 on swa::swdn (grid z = KV-head pair)
SWDN_S = 8  # splits per (request, pair)
_SWDN_REFUSED = set()  # arch2 LOCK: devices whose swdn launch the driver refused (kernel_fn skips swdn there)
_SWDN_BUF = {}  # (device, B x NP, S) -> (FP32 acc [B x NP][16][68], zero between calls; tickets [B x NP])


def _swdn(data):  # prefill-attn SWDN: one plain launch of swdn over (S, B, NP); ticket + red.add merge, no split waits
    cfg = data["config"]
    B, hq, hkv, window = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["window"]
    NP, S, nw = hkv // 2, SWDN_S, SW_DECODE_WARPS
    chunk = triton.cdiv(triton.cdiv(window - 1, S), 16) * 16
    tpw = triton.cdiv(triton.cdiv(chunk, nw), 16) * 16
    name, threads = f"swa::swdn<{S}, {nw}, {tpw}, {NP}>", nw * 32
    smem = max(nw * tpw * 256, nw * 16 * 68 * 4) + 1024 + 2048 + 16 * 128 + 512 + 4096 + 256  # = swd's carve-up
    fn = _sw_kernel(name, smem, threads)[0]
    qkv, pt = data["qkv"], data["page_table"]
    dev = qkv.device
    buf = _SWDN_BUF.get((dev, B * NP, S))
    if buf is None:
        buf = _SWDN_BUF[(dev, B * NP, S)] = (torch.zeros(B * NP * 16 * 68, dtype=torch.float32, device=dev),
                                             torch.zeros(B * NP, dtype=torch.int32, device=dev))
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    args = [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), cfg["page_size"], data["k_cache"], data["v_cache"],
            data["k_scale"], data["v_scale"], out, window, float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E),
            float(math.log2(cfg["rope_theta"])) if cfg["rope_theta"] else 0.0, buf[1], buf[0]]
    keep = [ctypes.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else ctypes.c_float(x) if isinstance(x, float)
            else ctypes.c_int(x) for x in args]
    params = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in keep])
    launch = _LaunchConfig((ctypes.c_uint * 3)(S, B, NP), (ctypes.c_uint * 3)(threads, 1, 1), smem,
                           ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), None, 0)
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(launch), fn.func, params, None)
    if rc != 0:  # arch2 LOCK: refused (nothing ran): kernel_fn takes the non-swdn paths from now on on this device
        _SWDN_REFUSED.add(torch.cuda.current_device())
        return None
    return out


def _sw_launch(data, plan, b0, b1, out):  # web-latency ATT-T32: one cooperative launch over requests b0 .. b1 - 1 (0 .. B unless chunked)
    cfg = data["config"]
    B, L = b1 - b0, cfg["q_len"]
    NP = cfg["num_kv_heads"] // 2  # arch2 SWVDP: KV-head pairs
    name, S, threads, smem, attr = plan
    if SW_F16 and name.startswith('swa::swd<'):  # s-attn-hsplit SWD-F16N: the twin, same grid / smem / cluster attribute
        name = name.replace('swa::swd<', 'swa::swdf<', 1)
    fn = _sw_kernel(name, smem, threads)[0]
    qkv, pt = data["qkv"][b0:b1], data["page_table"][b0:b1]
    dev = qkv.device
    cnt = _SW_COUNTERS.get((B, L, S, NP))
    if cnt is None:
        cnt = _SW_COUNTERS[(B, L, S, NP)] = torch.zeros(B * NP, dtype=torch.int32, device=dev)
    ws = torch.empty((B, S, 16, 68 * 4) if L == 1 else (B * NP, S, 128, 144), dtype=torch.uint8, device=dev)
    if L == 1:  # lab swr: swd adds into acc[B][16][68] FP32 (zero between calls: the last split re-zeroes it)
        ws = _SW_ACC.get((B, L))
        if ws is None:
            ws = _SW_ACC[(B, L)] = torch.zeros(B * 16 * 68, dtype=torch.float32, device=dev)
    args = [qkv, data["seq_lens"][b0:b1], data["cache_loc"][b0 * L:b1 * L], pt, pt.stride(0), cfg["page_size"], data["k_cache"],
            data["v_cache"], data["k_scale"], data["v_scale"], out[b0:b1], cfg["window"],
            float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E),
            float(math.log2(cfg["rope_theta"])) if cfg["rope_theta"] else 0.0, cnt, ws]
    keep = [ctypes.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else ctypes.c_float(x) if isinstance(x, float)
            else ctypes.c_int(x) for x in args]
    params = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in keep])
    launch = _LaunchConfig((ctypes.c_uint * 3)(S, B, NP), (ctypes.c_uint * 3)(threads, 1, 1), smem,
                           ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                           ctypes.cast(ctypes.byref(attr), ctypes.c_void_p), 1)
    return torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(launch), fn.func, params, None)  # arch2 SWFB: the caller falls back on nonzero


# --- batch-1 fused path: one CUDA kernel per call (fb.cu below) ---
FB_ON = True
FB_OFS = 25  # claude-attn4 PDIET-V1F MERGED (#11194 KEEP): 25 = POFS 2 + producer address diet PDV 2, served only at hkv 2 (else 2); 24 PDV 1 / 2 = the bundle's. ft-attn-c1v1f V1F-POFS ON (ofs2 STACK PIECE #6687; = attn_pofs_075aac14 with this default flipped): 0 = the bank's v1 f kernel; 1 / 2 = parity 1 released after parity 0's Q.K^T(0) / softmax(0)
FB_TAIL = 171  # ft-attn-b1prep V1S-FRSUM-B c171 BAKED (cold FRSUM + plain merges, SV-guarded; #9176 -0.042 / -0.031 us). Was 0 (mk_v1frs.py): 160 + A / 170 + B = v1 s FRSUM (rows to the fixed reference; store / cold spellings) + branch-free plain merges; 3 = plain, no rescale (TIMING BOUND); read per call
FB_RR = 2  # ft-attn-b1prep V1S-CRUMB-STACK BAKED (mk_v1stack.py: callC + c171). V1S-COPY-FIRST (mk_v1cf.py): 2 = ROWREG with both tiles' copies on the guessed span (no seq_lens ahead of them), 3 = 2 + tile 1 zero-filled (TIMING ONLY); 1 = the parent attn_v1c171on_b3a38ad4. ft-attn-b1prep V1S-ROWREG ON (exp #6951 / #6978 PIECE at v1 s with LOT2 5). (mk_rowreg.py): 1 = v1 s dechs2_c (batch 1, page 1, q_len 8) without the row list; read per call
FB_LOT2 = 5  # ft-attn-b1prep V1S-ROWREG: default 5 = d1 s --maxrregcount=128 (CO-MRR128, as 2) + v1 s --maxrregcount=168 + register-usage-level 3. Was: CO-MRR128 (exp #6872 PIECE at d1 s): default 2 = d1 s dechs_rowlist_co compiled with --maxrregcount=128. B1-LOT2 (mk_lot2.py): 0 production; k = LOT2_ARMS[k]'s NVRTC options (d1 s dechs_rowlist, v1 s dechs2_c); read per call
LOT2_ARMS = [(None, None), (['--ptxas-options=--register-usage-level=6'], None), (['--maxrregcount=128'], None), (['--maxrregcount=88'], None), (['--maxrregcount=72'], None),
             (['--maxrregcount=128'], ['--maxrregcount=168', '--ptxas-options=--register-usage-level=3'])]  # ft-attn-b1prep V1S-ROWREG: 5 = the head's d1 s + v1 s rul3 ticket
FB_C1 = 0  # arch (mk_c0b1.py: off, ATT-T33 #1715 slow mode); arch (mk_c1v2.py): 1 = v1 f side grid on verq_ws's idle SMs (fresh-attn C1), 2 = its sanitizer form (no PDL)
FB_C1_LAG = 320  # arch (mk_c1v2.py): keys fewer per side CTA: its start lag (0.96 us, #1150) / verq_ws's ~12 ns per key per CTA (8.2 us / 667, LEDGER:3810); tune on GPU
FB_WML_SYNC = 3  # arch (mk_wml3.py): dechs / dechs_rowlist (m, l)-in-qs race fix: 0 off, 1 barrier before the stores, 2 barrier after the query loads, 3 (m, l) in the ring (no barrier); landed 10-27 on correctness (team-lead)
FB_DEC_SLIDING = (8, 2, 16, 1)  # decode, sliding layers: (warps, ring stages per warp, cluster CTAs, clusters)
FB_DEC_HS = (8, 2)              # lab dhs: sliding decode on fb::dechs, one 16-CTA cluster per KV head: (warps, ring stages); None: dec
FB_PG64V = 1  # fresh-attn mk_pgv.py: 1 = v1 s dechs2_c at page > 1 on the PGD = 1 instance (page entries loaded before seq; no reload); arch2: on at merge (#3024 KEEP)
FB_QLEN8_F = 1  # fresh-attn mk_qlen8.py (ATT-T79) phase 3a: batch-1 page-1 full verify at q_len 2..7 runs verq_ws_p<..., q_len> (+ C1's side grid); read per call
FB_QLEN8_S = 1  # fresh-attn mk_qlen8.py (ATT-T79): batch-1 page-1 sliding verify at q_len 2..7 runs dechs2_c<..., q_len> (was the Triton path); read per call
FB_B1C_V = 1  # arch (mk_c0b1.py): web-attn B1C (#1718), v1 s on fb::dechs2_c (config as template constants, FB_ARGS_C); 0 = dechs2
FB_VQP = 1  # (arch mk_vqpm.py: merged, ATT-T34) web-attn mk_vqp.py: v1 f verq_ws with FB_ARGS_P and NS as a constant (1)
FB_DEC_ROWLIST = True  # isolated decode: register row addresses when each warp has at most one cached tile
FB_COLD = 6  # ft-attn-d1s COPY-FIRST PIECE (#7126, Modal #1514: d1 s -0.070 us both orders); was 2. ft-attn-hsplit COLD-OUT (mk_cold.py): d1 s dechs_rowlist_co; 1 vote rerun + FRSUM out of line, 2 + seq-guess row reload out of line; 0: the bank's dechs_rowlist
FB_DEC_FULL = (8, 4, 8, 15)     # decode, full layers (at 1 CTA/SM at most 15 clusters of 8 are co-resident)
FB_DECF = (8, 4, 128)            # lab decf: full decode on fb::decf: (warps, ring stages, CTAs; 0 = one per SM); None: dec
FB_VER_SLIDING_ON = True        # 8-token verify on sliding layers: fb::verh (one CTA per split x KV head)
FB_VER_DECV2 = (8, 2, 9)  # box 7 dechs2: ... as per-token-pair decodes, (warps, ring stages, cluster = splits); None: verh
DPSW_C8 = True  # prefill-attn DPSW2 (arch2's rule): heads dp (hkv > 2) v1 s on dechs2_c in clusters of 8; tp8 keeps 9
FB_VER_FULL_MODE = "quad"       # ... on full layers: "quad" = fb::verq (one launch, 4 warpgroups), "split" = fb::ver split
                                # kernel + fb::comb (measured = the base's path), "pair" = fb::ver one launch (slower),
                                # "base" = the base's kernels
FB_VERQ_WS = 3  # box 8: fb::verq_ws ring slots per parity (0 = verq)
FB_VER_QUAD = (2, 8, 15)        # verq: (ring slots per parity, cluster CTAs, clusters: 15 x 8 co-reside at 1 CTA/SM)
FB_VER_SPLIT_ST = 3             # ring slots of the split kernel
FB_VER_SLIDING = (2, 16)        # verh: (ring slots per warpgroup, cluster CTAs = splits)
FB_VER_TH = 2                  # verh token halves (box 5, mk_vth.py): 2 = clusters per (request, KV head, 4 tokens); 1 = per (request, KV head)
FB_VER_FULL = (3, 8, 15)        # ver: (ring slots, cluster CTAs, clusters)

_FB_SRC = r"""
// One launch per attention call (batch-general grid; tuned for batch 1): QK-norm, RoPE, the FP8 cache write,
// split attention over the paged FP8 cache and the split merge with rmsnorm(attention) * sigmoid(gate), in one kernel.
//
// Grid (C * NCL splits, B requests, HKV / 2 KV-head pairs), clusters of C CTAs along the splits. Each CTA reads its
// split's whole 128-byte cache rows once for both KV heads of its pair (a 64-byte half costs as much as the whole row
// on the H200). Splits merge in-kernel: each CTA scatters its partial rows (m, l, o) into the shared memory of the
// cluster CTA that owns them (st.async + mbarrier); with NCL > 1 cluster partials, the owners also write them to a
// workspace and the last of the NCL owners of a row group (atomic ticket) merges those and runs the epilogue.
//
// dec (L = 1): 16 query rows per pair (2 KV heads x 8 query heads) in one m16 tile, block-diagonal over the 128-byte
// row. Warps take interleaved 16-token sub-tiles, each through its own cp.async ring (no CTA barrier in the loop).
// Q.K^T: mma.sync m16n8k32 E4M3 (queries rounded to E4M3 after RMSNorm/RoPE, as the rules allow; the 5.47 factor
// and k_scale fold into the exp2 scale). P.V: mma.sync m16n8k16 FP16 computed as O^T = V^T P^T, so P comes straight
// from the score registers and V^T fragments are built from the FP8 bytes in registers (PRMT + cvt): no FP16 V tile.
// Self-contained for NVRTC (torch.cuda._compile_kernel): no headers.
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long uint64_t;
#else
#include <cstdint>
#endif
typedef unsigned short bf16_t;  // raw BF16 bits

#define DEV __device__ __forceinline__
#define NEG_INF __int_as_float(0xff800000)

#ifdef FB_TRACE
extern "C" {
__device__ unsigned long long fb_trace[1 << 16];
}
#endif

namespace fb {

DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void cp16(uint32_t dst, const void* src, int sz) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(sz) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory"); }
DEV void ldsm4(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
DEV uint2 lds64(uint32_t a) {
  uint2 v;
  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");
  return v;
}
// C[16x8] += A[16x32] B[32x8], E4M3 in, FP32 accumulate
DEV void mma_qk(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// C[16x8] += A[16x16] B[16x8], BF16 in, FP32 accumulate
DEV void mma_pv_bf(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// C[16x8] += A[16x16] B[16x8], FP16 in, FP32 accumulate
DEV void mma_f16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// four E4M3 (one word) -> FP16x2 of bytes 0, 1 (lo) and 2, 3 (hi), exact. An E4M3 m16n8k32 fragment converted this way
// on both operands is two m16n8k16 FP16 fragments with the same k order (lo halves, then hi halves).
DEV void f8x4_f16(uint32_t w, uint32_t& lo, uint32_t& hi) {
  asm("{.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}"
      : "=r"(lo), "=r"(hi) : "r"(w));
}
DEV uint32_t bf2pack(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
// Each 16-bit half of w = an E4M3 byte (low) under a byte of copies of its sign bit (high; PRMT selector bit 3) ->
// BF16x2 of value * 2^-120, exact for every E4M3 code (normals, subnormals, zero): shifted left 4, the 7 exponent and
// mantissa bits land in BF16's bits 10..4 (the E4M3 exponent field becomes the BF16 one without its bias, 127 - 7 =
// 120) and a sign copy lands in bit 15; the mask clears the rest. P carries the 2^120 back.
DEV uint32_t bf_from_f8sr(uint32_t w) { return (w << 4) & 0x87F087F0u; }

constexpr float BF_SHIFT = 120.f;          // P = 2^(s - m + 120) pairs with V * 2^-120: P.V in true units
constexpr float BF_UNSHIFT = 0x1p-120f;    // l += P * 2^-120 (true units)
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t r;
  asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
  return r;
}
// four E4M3 (one word, byte i = value i) -> two BF16x2 (values 0, 1 and 2, 3) of value * 2^-120 (PTX prmt: its
// selector's bit 3 replicates the byte's sign; __byte_perm ignores that bit)
DEV void f8x4_to_bf4(uint32_t w, uint32_t& a, uint32_t& b) {
  a = bf_from_f8sr(prmt(w, 0u, 0x9180u));  // byte 0, its sign, byte 1, its sign
  b = bf_from_f8sr(prmt(w, 0u, 0xB3A2u));
}
DEV uint32_t f8x2(float lo, float hi) {  // two floats -> two E4M3 in the low 16 bits (lo -> byte 0)
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV float ex2(float x) {
  float r;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}
DEV int swz(int row, int chunk) { return row * 128 + ((chunk ^ (row & 7)) << 4); }  // 128-B rows, 16-B chunks
DEV void bf16x8(const uint4& r, float* x) {
  const uint32_t w[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(w[i] << 16);
    x[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
  }
}
DEV float bf2f(bf16_t x) { return __uint_as_float((uint32_t)x << 16); }
DEV bf16_t f2bf(float x) {  // round to nearest even
  uint32_t u = __float_as_uint(x);
  u += 0x7fffu + ((u >> 16) & 1u);
  return (bf16_t)(u >> 16);
}

// --- clusters (sm_90) ---
DEV uint32_t cluster_rank() {
  uint32_t r;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r));
  return r;
}
DEV void cluster_arrive() { asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory"); }
DEV void cluster_arrive_relaxed() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cluster_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
  uint32_t r;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
  return r;
}
DEV void st_async4(uint32_t dst, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               ::"r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
DEV void st_async2(uint32_t dst, float a, float b, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v2.f32 [%0], {%1, %2}, [%3];"
               ::"r"(dst), "f"(a), "f"(b), "r"(bar) : "memory");
}
DEV void mbar_init(uint32_t a, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(a), "r"(count) : "memory");
}
DEV void mbar_expect_tx(uint32_t a, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(a), "r"(bytes) : "memory");
}
DEV void mbar_wait_cluster(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n"
               ::"r"(a), "r"(parity) : "memory");
}

#ifdef FB_TRACE  // timing probe only: globaltimer stamps of thread 0 per CTA (fb_trace is defined before namespace fb)
#define TR(i)                                                                                    \
  do {                                                                                           \
    if (threadIdx.x == 0) {                                                                      \
      unsigned long long t_;                                                                     \
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_));                                     \
      fb_trace[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 32 + (i)] = t_; \
    }                                                                                            \
  } while (0)
// stamp once v has arrived (the add consumes it, and asm volatile statements keep their order)
#define TRV(i, v)                                                                                \
  do {                                                                                           \
    uint32_t d_;                                                                                 \
    asm volatile("add.u32 %0, %1, 0;" : "=r"(d_) : "r"((uint32_t)(v)));                          \
    TR(i);                                                                                       \
    if (d_ == 0x7fffffffu) fb_trace[0] = 1;                                                      \
  } while (0)
// raw value v into slot i (phase cycle sums)
#define TRS(i, v)                                                                                \
  do {                                                                                           \
    if (threadIdx.x == 0) fb_trace[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 32 + (i)] = (v); \
  } while (0)
#define CLKV(t, v)                                                                               \
  do {                                                                                           \
    uint32_t d_;                                                                                 \
    asm volatile("add.u32 %0, %1, 0;" : "=r"(d_) : "r"((uint32_t)(v)));                          \
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(t));                                            \
    if (d_ == 0x7fffffffu) fb_trace[1] = 2;                                                      \
  } while (0)
#define TRC(i)                                                                                   \
  do {                                                                                           \
    if (threadIdx.x == 0) {                                                                      \
      long long c_;                                                                              \
      asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_));                                         \
      fb_trace[(blockIdx.x + gridDim.x * (blockIdx.y + gridDim.y * blockIdx.z)) * 32 + (i)] = c_; \
    }                                                                                            \
  } while (0)
#else
#define TR(i)
#define TRV(i, v)
#define TRC(i)
#define TRS(i, v)
#define CLKV(t, v)
#endif

#ifndef FB_KO  // timing knockouts only (1: no tile math, 2: no split merge, 8: no cross-cluster ticket/merge)
#define FB_KO 0
#endif

constexpr int PART = 68;  // floats per partial row: o[64], m, l, pad (16-B aligned rows)
// P.V runs in BF16 (FP32's exponent range): a key far below the row max keeps its weight (Codex's tail cases: FP16
// P underflowed with the max at a value-0 peak over a value-1 tail, even shifted by 2^15). P = 2^(s - m + 120) with V
// as BF16 of V * 2^-120 (exact, see bf_from_f8hi), so P.V and l stay in true units. LAZY: rescale threshold (log2) of
// the lazy softmax (ver, verh, new-token tiles): P <= 2^(120 + LAZY) < BF16's max.
constexpr float LAZY = 4.f;

// One 16-token sub-tile for one warp (decode): S = Q K^T for both heads (block-diagonal Q), online softmax, O += P V.
// st: the sub-tile in shared memory, K rows [16][128 B] then V rows [16][128 B], 16-B chunks XOR-swizzled by row.
// Score rows: g (head 0, query head g), g + 8 (head 1, query head g); acc[h][j][e]: O_h[query 2q + (e & 1)]
// [dim 8g + j + 4 (e >> 1)] (m-tile j of O^T holds dims 8i + j / 8i + 4 + j in its rows i / i + 8).
// qh: the E4M3 queries as FP16 m16n8k16 A fragments (k-step k2: lo halves qh[k2][0..3], hi halves qh[k2][4..7]),
// converted once per CTA; Q.K^T = FP16 mma.sync on keys converted per tile (exact, as E4M3 MMA does internally).
// One instance for every tile (compact code); lazy softmax (O and l rescale only when a row max grows by > LAZY, so
// P <= 2^(120 + LAZY)); the first tile only sets m (O and l are still zero).
DEV void dec_tile(const uint8_t* st, int valid, const uint32_t (&qh)[4][8], float scale, float (&m)[2], float (&l)[2],
                  float (&acc)[2][4][4], int lane) {
  const int g = lane >> 2, q = lane & 3;
  // V^T fragments first: their shared-memory loads overlap the Q.K^T
  const uint8_t* vt = st + 16 * 128;
  uint2 vw[2][4];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const int ch = h * 4 + (g >> 1), off = (g & 1) * 8;
    vw[h][0] = lds64(su32(vt + swz(2 * q, ch) + off));
    vw[h][1] = lds64(su32(vt + swz(2 * q + 1, ch) + off));
    vw[h][2] = lds64(su32(vt + swz(2 * q + 8, ch) + off));
    vw[h][3] = lds64(su32(vt + swz(2 * q + 9, ch) + off));
  }
  // block-diagonal Q: head 0's rows only see k-steps 0, 1 and head 1's only 2, 3; one accumulator per k-step, so every
  // chain is 2 MMAs (lo and hi halves) long
  float sc[2][4];
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    uint32_t b[8], bl[8], bh[8];
    const int row = nb * 8 + (lane & 7);
    ldsm4(su32(st + swz(row, lane >> 3)), b[0], b[1], b[2], b[3]);
    ldsm4(su32(st + swz(row, 4 + (lane >> 3))), b[4], b[5], b[6], b[7]);
#pragma unroll
    for (int k = 0; k < 8; ++k) f8x4_f16(b[k], bl[k], bh[k]);
    float x[4][4];
#pragma unroll
    for (int k2 = 0; k2 < 4; ++k2) {
      x[k2][0] = x[k2][1] = x[k2][2] = x[k2][3] = 0.f;
      mma_f16(x[k2], qh[k2], bl[2 * k2], bl[2 * k2 + 1]);
      mma_f16(x[k2], qh[k2] + 4, bh[2 * k2], bh[2 * k2 + 1]);
    }
    sc[nb][0] = x[0][0] + x[1][0], sc[nb][1] = x[0][1] + x[1][1];
    sc[nb][2] = x[2][2] + x[3][2], sc[nb][3] = x[2][3] + x[3][3];
  }
  if (valid < 16) {
#pragma unroll
    for (int nb = 0; nb < 2; ++nb)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (nb * 8 + 2 * q + (e & 1) >= valid) sc[nb][e] = NEG_INF;
  }
  float r0 = fmaxf(fmaxf(sc[0][0], sc[0][1]), fmaxf(sc[1][0], sc[1][1]));
  float r1 = fmaxf(fmaxf(sc[0][2], sc[0][3]), fmaxf(sc[1][2], sc[1][3]));
  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));
  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
  const float t0 = r0 * scale, t1 = r1 * scale;
  if (__any_sync(0xffffffffu, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    if (__any_sync(0xffffffffu, m[0] != NEG_INF || m[1] != NEG_INF)) {  // not the first tile: rescale O and l
      const float al0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), al1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
      // this thread's O rows are query heads 2q, 2q + 1: their factors live in lanes 8q and 8q + 4
      const float a00 = __shfl_sync(0xffffffffu, al0, 8 * q), a01 = __shfl_sync(0xffffffffu, al0, 8 * q + 4);
      const float a10 = __shfl_sync(0xffffffffu, al1, 8 * q), a11 = __shfl_sync(0xffffffffu, al1, 8 * q + 4);
      l[0] *= al0;
      l[1] *= al1;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        acc[0][j][0] *= a00, acc[0][j][2] *= a00, acc[0][j][1] *= a01, acc[0][j][3] *= a01;
        acc[1][j][0] *= a10, acc[1][j][2] *= a10, acc[1][j][1] *= a11, acc[1][j][3] *= a11;
      }
    }
    m[0] = mn0;
    m[1] = mn1;
  }
  // P = 2^(s - m + 120) <= 2^(120 + LAZY) (BF16, pairs with V * 2^-120)
  const float ms0 = (m[0] == NEG_INF ? 0.f : m[0]) - BF_SHIFT, ms1 = (m[1] == NEG_INF ? 0.f : m[1]) - BF_SHIFT;
  float p[2][4];
#pragma unroll
  for (int nb = 0; nb < 2; ++nb) {
    p[nb][0] = ex2(fmaf(sc[nb][0], scale, -ms0));
    p[nb][1] = ex2(fmaf(sc[nb][1], scale, -ms0));
    p[nb][2] = ex2(fmaf(sc[nb][2], scale, -ms1));
    p[nb][3] = ex2(fmaf(sc[nb][3], scale, -ms1));
  }
  l[0] = fmaf((p[0][0] + p[0][1]) + (p[1][0] + p[1][1]), BF_UNSHIFT, l[0]);  // each p <= 2^124: the sum fits FP32
  l[1] = fmaf((p[0][2] + p[0][3]) + (p[1][2] + p[1][3]), BF_UNSHIFT, l[1]);
  // P^T fragments (B operand, BF16, column = query head g): tokens 2q, 2q + 1 and 8 + 2q, 9 + 2q
  const uint32_t pb[2][2] = {{bf2pack(p[0][0], p[0][1]), bf2pack(p[1][0], p[1][1])},
                             {bf2pack(p[0][2], p[0][3]), bf2pack(p[1][2], p[1][3])}};
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint2 X = vw[h][0], Y = vw[h][1], Z = vw[h][2], W = vw[h][3];
#pragma unroll
    for (int j = 0; j < 4; ++j) {  // m-tile j: dims 8g + j (rows g) and 8g + 4 + j (rows g + 8); BF16 V * 2^-120
      const uint32_t sel = 0xC480u + 0x1111u * j;  // byte j of each token's word under a byte of its sign copies
      const uint32_t a[4] = {bf_from_f8sr(prmt(X.x, Y.x, sel)), bf_from_f8sr(prmt(X.y, Y.y, sel)),
                             bf_from_f8sr(prmt(Z.x, W.x, sel)), bf_from_f8sr(prmt(Z.y, W.y, sel))};
      mma_pv_bf(acc[h][j], a, pb[h][0], pb[h][1]);
    }
  }
}

// RMS-normalize (times extra) 8 values held by each of 8 consecutive lanes (one 64-wide head row); all 32 lanes call.
DEV void rms8(float (&x)[8], float extra) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) ss += x[i] * x[i];
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f) * extra;
#pragma unroll
  for (int i = 0; i < 8; ++i) x[i] *= inv;
}
// Interleaved RoPE on dims 8 part .. 8 part + 7 (pairs 4 part + i) at position pos.
DEV void rope8(float (&x)[8], int part, float pos, float log2_theta) {
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float f = exp2f(-(float)(2 * (4 * part + i)) * (1.f / 64.f) * log2_theta);
    const float a = pos * f;  // the fp32 angle (as the reference forms it), reduced to [-pi, pi] in double
    const double t = (double)a - 6.283185307179586 * rint((double)a * 0.15915494309189535);
    float sn, cs;
    __sincosf((float)t, &sn, &cs);
    const float e = x[2 * i], o = x[2 * i + 1];
    x[2 * i] = e * cs - o * sn;
    x[2 * i + 1] = e * sn + o * cs;
  }
}
// fresh-prefill FR32 (ATT-T140, Kimi R3-2): the angle reduced in FP32. k = rint(a / 2pi) by the 1.5 * 2^23 FMA (|a| < 2^22);
// a - k C1 is exact; C1 + C2 + (-2^-47) = 2pi_d. Within one rounding of the FP64 form (ropecheck.py).
DEV float rope_red32(float a) {
  const float k = fmaf(a, 0x1.45f306p-3f, 0x1.8p23f) - 0x1.8p23f;
  return fmaf(-k, -0x1.777a5cp-23f, fmaf(-k, 0x1.921fb6p+2f, a));
}
// fresh-attn ROPE-SHFL-KV: lanes l and l ^ 8 share one token and part; lane l forms pairs h and h + 2 (h = (l >> 3) & 1) with rope8's
// expressions and takes pairs 1 - h and 3 - h from lane l ^ 8: bitwise rope8. Whole warps only (16-lane token groups allowed).
DEV void rope8_shfl2(float (&x)[8], int part, float pos, float log2_theta, int lane, bool apply = true) {
  const int h = (lane >> 3) & 1;
  float s0, c0;
  {
    const float f = exp2f(-(float)(2 * (4 * part + h)) * (1.f / 64.f) * log2_theta);
    const float a = pos * f;  // rope8's expressions for pair h
    const float t = rope_red32(a);  // fresh-prefill FR32: FP32 Cody-Waite
    __sincosf(t, &s0, &c0);
  }
  float s1, c1;
  {
    const float f = exp2f(-(float)(2 * (4 * part + h + 2)) * (1.f / 64.f) * log2_theta);
    const float a = pos * f;  // rope8's expressions for pair h + 2
    const float t = rope_red32(a);  // fresh-prefill FR32: FP32 Cody-Waite
    __sincosf(t, &s1, &c1);
  }
  const float oc0 = __shfl_xor_sync(0xffffffffu, c0, 8), os0 = __shfl_xor_sync(0xffffffffu, s0, 8);
  const float oc1 = __shfl_xor_sync(0xffffffffu, c1, 8), os1 = __shfl_xor_sync(0xffffffffu, s1, 8);
  const float cs[4] = {h ? oc0 : c0, h ? c0 : oc0, h ? oc1 : c1, h ? c1 : oc1};
  const float sn[4] = {h ? os0 : s0, h ? s0 : os0, h ? os1 : s1, h ? s1 : os1};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float e = x[2 * i], o = x[2 * i + 1];
    if (apply) {
      x[2 * i] = e * cs[i] - o * sn[i];
      x[2 * i + 1] = e * sn[i] + o * cs[i];
    }
  }
}
// fresh-attn ROPE-DEDUPE arm B: a q warp's 4 heads share part (lane & 7)'s 4 pairs. Lane l computes pair (l >> 3) & 3 of part
// l & 7 with rope8's expressions, then each lane takes its 4 pairs' (cos, sin) from lanes part + 8 i: bitwise rope8. Whole warps only.
DEV void rope8_shfl(float (&x)[8], int part, float pos, float log2_theta, int lane, bool apply = true) {
  const int i0 = (lane >> 3) & 3;
  const float f = exp2f(-(float)(2 * (4 * part + i0)) * (1.f / 64.f) * log2_theta);
  const float a = pos * f;  // the fp32 angle (as the reference forms it), reduced to [-pi, pi] in double
  const float t = rope_red32(a);  // fresh-prefill FR32: FP32 Cody-Waite
  float sn0, cs0;
  __sincosf(t, &sn0, &cs0);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float cs = __shfl_sync(0xffffffffu, cs0, part + 8 * i), sn = __shfl_sync(0xffffffffu, sn0, part + 8 * i);
    const float e = x[2 * i], o = x[2 * i + 1];
    if (apply) {
      x[2 * i] = e * cs - o * sn;
      x[2 * i + 1] = e * sn + o * cs;
    }
  }
}
DEV uint2 pack8_e4m3(const float (&x)[8]) {
  return make_uint2(f8x2(x[0], x[1]) | (f8x2(x[2], x[3]) << 16), f8x2(x[4], x[5]) | (f8x2(x[6], x[7]) << 16));
}


// The split's cache rows, in two steps so the page-table loads are issued before anything else and the warp only
// stalls on them when it stores: load() fills 4 registers per thread (the first 4 * NT rows), store() writes them to
// idx and handles longer splits batch by batch. P1: page size 1 (compiles without the page division).
template <int NT, bool P1 = false, bool SH = false>  // arch2 PG64 (mk_pg64.py): SH = shift / mask rows on power-of-two pages
struct PtRows {
  int v[4], st0, cnt;
  int vb[4];  // arch2 PG64 (SH, P1 = false): each row one page earlier (load2), for back()
  DEV static int row(const int* __restrict__ pt, int64_t prow, int page, int t) {
    if constexpr (SH && !P1) {
      if ((page & (page - 1)) == 0) {
        const int lp = __ffs(page) - 1;
        return (pt[prow + (t >> lp)] << lp) | (t & (page - 1));
      }
    }
    return P1 || page == 1 ? pt[prow + t] : pt[prow + t / page] * page + t % page;
  }
  // arch2 PG64: load(), plus the row one page before each of the first n2 >= n (positions below the span only)
  DEV void load2(const int* __restrict__ pt, int64_t prow, int page, int st, int n, int n2, int tid) {
    load(pt, prow, page, st, n, tid);
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = k * NT + tid;
      vb[k] = i < n2 && st + i >= page ? row(pt, prow, page, st + i - page) : 0;
    }
  }
  // arch2 PG64: the rows of [st0 - dl, st0 - dl + n2) for 0 < dl < page (a power of two): a position whose offset in its page
  // is >= dl stays in that page (v - dl), else it sits in the page before (vb + page - dl); positions past the span have
  // offset < dl, so v's zeros there are never read
  DEV void back(int page, int dl, int n2, int tid) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = k * NT + tid;
      const int off = (st0 + i) & (page - 1);
      v[k] = i < n2 ? (off >= dl ? v[k] - dl : vb[k] + page - dl) : 0;
    }
    st0 -= dl, cnt = n2;
  }
  DEV void load(const int* __restrict__ pt, int64_t prow, int page, int st, int n, int tid) {
    st0 = st, cnt = n;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = k * NT + tid;
      v[k] = i < n ? row(pt, prow, page, st + i) : 0;
    }
  }
  DEV void store(const int* __restrict__ pt, int64_t prow, int page, int* idx, int tid) const {
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (k * NT + tid < cnt) idx[k * NT + tid] = v[k];
    for (int i = 4 * NT + tid; i < cnt; i += NT) idx[i] = row(pt, prow, page, st0 + i);  // very long splits
  }
};

#define FB_ARGS_C                                                                                                    \
  const int *__restrict__ pt, int pts, int page, const int *__restrict__ seq_lens, const float *__restrict__ ksp,         \
      const float *__restrict__ vsp, const bf16_t *__restrict__ qkv, const int64_t *__restrict__ cache_loc,             \
      uint8_t *__restrict__ kc, uint8_t *__restrict__ vc, bf16_t *__restrict__ out, float *__restrict__ ws,             \
      int *__restrict__ cnt, int HQ_p, int HKV_p, int window_p, int chunk_p, int maxchunk, float log2_theta, float scale_base
#define FB_ARGS_P                                                                                                    \
  const int *__restrict__ pt, const int *__restrict__ seq_lens, int pts, int page, int window, int chunk, int HKV, int HQ, \
      const bf16_t *__restrict__ qkv, const int64_t *__restrict__ cache_loc, uint8_t *__restrict__ kc,                   \
      uint8_t *__restrict__ vc, const float *__restrict__ ksp, const float *__restrict__ vsp, bf16_t *__restrict__ out, \
      float *__restrict__ ws, int *__restrict__ cnt, int maxchunk, float log2_theta, float scale_base
#define FB_ARGS                                                                                                      \
  const bf16_t *__restrict__ qkv, const int *__restrict__ seq_lens, const int64_t *__restrict__ cache_loc,         \
      const int *__restrict__ pt, int pts, int page, uint8_t *__restrict__ kc, uint8_t *__restrict__ vc,            \
      const float *__restrict__ ksp, const float *__restrict__ vsp, bf16_t *__restrict__ out,                       \
      float *__restrict__ ws, int *__restrict__ cnt, int HQ, int HKV, int window, int chunk, int maxchunk,          \
      float log2_theta, float scale_base

// Decode (L = 1). NW warps, ST-stage ring per warp, clusters of C CTAs (C divides 16). chunk: cached tokens per
// split (host: ceil((window - 1) / splits) on sliding layers, ceil(page-table span / splits) on full layers, in
// whole 16-token sub-tiles). Sliding splits start at max(0, seq - window + 1), full splits at 0. Compile-time call
// shape (compact code: each instance holds only what its calls run): MULTI = more than one cluster (NCL > 1, the
// workspace + ticket merge), P1 = page size 1, ROPE = log2_theta > 0.
template <int NW, int ST, int C, bool MULTI, bool P1, bool ROPE>
__global__ void __launch_bounds__(NW * 32, 1) dec(FB_ARGS) {
  constexpr int NT = NW * 32, ROWS = 16, RPC = ROWS / C, SUB = 16, STAGE = SUB * 256;
  constexpr int WPART = 32 * 32 + ROWS * 2;  // floats per warp partial: 32 lanes x 8 float4, then (m, l) per row
  constexpr int RING = (NW * ST * STAGE > NW * WPART * 4) ? NW * ST * STAGE : NW * WPART * 4;
  static_assert(ROWS % C == 0 && NW >= 8 && NT >= ROWS * 16, "layout");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;                                        // NW warps x ST stages x (K, V) [16][128 B]
  uint8_t* qs = smem + RING;                                   // E4M3 queries [16][128 B], block-diagonal, swizzled
  uint8_t* nt = qs + 16 * 128;                                 // the new token's sub-tile (K, V rows; rest zero)
  float* slots = (float*)(nt + STAGE);                         // cluster partials received: [C][RPC][PART]
  uint64_t* bar = (uint64_t*)(slots + C * RPC * PART);
  int* sflag = (int*)(bar + 1);
  int* idx = sflag + 2;                                        // the split's cache rows
  float* wp = (float*)ring;                                    // after the loop: warp partials [NW][WPART]

  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t cr = cluster_rank();
  const int NCL = NS / C, kcl = s / C;
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  const uint32_t bar_a = su32(bar);
  TR(0);
  TRC(30);

  // --- first the split's page-table rows (full layers start at s * chunk without waiting for seq_len; sliding
  // layers guess seq_len = page-table span - 1, as a batch-1 page table ends at its request, and reload if wrong)
  const int seq = seq_lens[b];
  const int span = pts * page;
  const int64_t prow = (int64_t)b * pts;
  const int st_g = (window > 0 ? max(0, span - window) : 0) + s * chunk;
  PtRows<NT, P1> rows;
  rows.load(pt, prow, page, st_g, max(0, min(chunk, span - st_g)), tid);
  // this lane's rows of the warp's first sub-tile (u = warp: tokens 16 u + 2 k + (lane >> 4)) straight from the page
  // table, so that tile's copies leave as soon as the rows and seq_len land (no shared row list, no CTA barrier)
  int r0[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int j = warp * SUB + 2 * k + (lane >> 4);
    r0[k] = j < chunk && st_g + j < span ? PtRows<NT, P1>::row(pt, prow, page, st_g + j) : 0;
  }
  // --- loads that need nothing: scales, the gate rows this CTA may finalize, queries, the new K/V
  const float ks = *ksp, vs = *vsp;
  const bool act = tid < RPC * 16;  // finalizing threads: row cr * RPC + (tid >> 4), dims (tid & 15) * 4 ..
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
  const int hqR = (hp * 2 + (R >> 3)) * 8 + (R & 7);
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)b * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t loc = 0;
  if (tid < 128) {  // query row tid >> 3 (= h * 8 + query head), dims (tid & 7) * 8 ..
    const int Rq = tid >> 3;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + ((hp * 2 + (Rq >> 3)) * 8 + (Rq & 7)) * 64 + (tid & 7) * 8);
  } else if (last && tid < 160) {  // new key (kv 0) / value (kv 1) of head h, dims part * 8 ..
    const int lt = tid - 128, kv = (lt >> 3) & 1, h = lt >> 4;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (HQ + kv * HKV + hp * 2 + h) * 64 + (lt & 7) * 8);
    loc = cache_loc[b];
  }
  const int start = window > 0 ? max(0, seq - window + 1) + s * chunk : st_g;
  const int n = max(0, min(start + chunk, seq) - start);
  // --- this warp's sub-tiles u = warp, warp + NW, ... of the split's ceil(n / 16) through its ST-stage ring
  const int nsub = (n + SUB - 1) / SUB;
  const int nw = warp < nsub ? (nsub - warp + NW - 1) / NW : 0;
  const int ch = lane & 7;
  uint8_t* wring = ring + warp * ST * STAGE;
  auto issue_rows = [&](int i, const int (&r)[8]) {  // sub-tile i's K and V rows (r: this lane's 8 cache rows)
    uint8_t* st = wring + (i % ST) * STAGE;
    const int u = warp + i * NW;
#pragma unroll
    for (int k = 0; k < 8; ++k) {  // 2 tokens x (8 K + 8 V chunks) per instruction
      const int tok = 2 * k + (lane >> 4), part = (lane >> 3) & 1;
      const bool ok = u * SUB + tok < n;  // padded rows: zero fill (src-size 0) from cache row 0, never an unused entry
      cp16(su32(st + part * 16 * 128 + swz(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 128 + ch * 16,
           ok ? 16 : 0);
    }
  };
  auto issue = [&](int i) {  // from the shared row list: all 8 rows first, then the copies (no load between copies)
    const int u = warp + i * NW;
    int r[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int j = u * SUB + 2 * k + (lane >> 4);
      r[k] = j < n ? idx[j] : 0;
    }
    issue_rows(i, r);
  };
  const bool direct = start == st_g;  // the guessed window start held (always on full layers): tile 0 from r0
  if (direct) {
    if (nw > 0) issue_rows(0, r0);
    cp_commit();
  }
  if (!direct) rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
  rows.store(pt, prow, page, idx, tid);
  if (tid == 0 && n > 0) TRV(1, idx[0]);
  __syncthreads();
  TR(2);
#pragma unroll 1
  for (int i = direct ? 1 : 0; i < ST; ++i) {
    if (i < nw) issue(i);
    cp_commit();
  }

  // --- while the rows load: queries -> RMSNorm (+ RoPE) -> E4M3 (block-diagonal); the new key/value -> cache
  const float pos = (float)seq;  // the new token's position
  if (tid < 128 || (last && tid < 160)) {  // one code path (compact): queries, then the new key / value (warp 4)
    const bool isq = tid < 128;
    const int part = tid & 7, kv = isq ? 0 : (tid >> 3) & 1, h = isq ? tid >> 6 : (tid >> 4) & 1;
    float x[8], y[8];
    bf16x8(xraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = x[i];
    rms8(y, isq ? 1.f : 1.f / ks);  // every lane of the warp shuffles; values keep x
    if (kv) {
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = x[i] * (1.f / vs);
    } else if (ROPE) {
      rope8(y, part, pos, log2_theta);
    }
    const uint2 pk = pack8_e4m3(y);
    const int own = h * 64 + part * 8;
    if (isq) {
      const int Rq = tid >> 3, other = (1 - h) * 64 + part * 8;
      *(uint2*)(qs + swz(Rq, own >> 4) + (own & 15)) = pk;
      *(uint2*)(qs + swz(Rq, other >> 4) + (other & 15)) = make_uint2(0u, 0u);
    } else {
      *(uint2*)((kv ? vc : kc) + loc * KVROW + hp * 128 + own) = pk;
      *(uint2*)(nt + kv * 16 * 128 + swz(0, own >> 4) + (own & 15)) = pk;
    }
  } else if (last && tid < 160 + 30) {  // the rest of the new-token sub-tile (rows 1..15 of K and V) is zero
    const int lt = tid - 160, kv = lt / 15, r = 1 + lt % 15;
#pragma unroll
    for (int c = 0; c < 8; ++c) *(uint4*)(nt + kv * 16 * 128 + r * 128 + c * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  TR(3);
  if (tid == NT - 1) {  // the cluster mbarrier: its init fence costs ~0.5 us, so it runs while the rows load
    mbar_init(bar_a, 1);
    mbar_expect_tx(bar_a, C * RPC * (64 + 2) * 4);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_arrive_relaxed();
  uint32_t qh[4][8];  // the E4M3 query fragments as FP16 (lo halves 0..3, hi halves 4..7)
#pragma unroll
  for (int k2 = 0; k2 < 4; ++k2) {
    uint32_t a[4];
    ldsm4(su32(qs + swz((lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4))), a[0], a[1], a[2], a[3]);
#pragma unroll
    for (int r = 0; r < 4; ++r) f8x4_f16(a[r], qh[k2][r], qh[k2][4 + r]);
  }
  const float scale = scale_base * ks;
  float sg[4];  // sigmoid(gate) of this thread's 4 output dims (finalizing threads)
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
  }
  float acc[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[h][j][0] = acc[h][j][1] = acc[h][j][2] = acc[h][j][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  cluster_wait();  // every CTA's mbarrier is initialized (all arrived after their prologue, before any row lands)
  // the new token: in the free row n % 16 of the split's last sub-tile, else its own tile (iteration nw) on the least
  // busy warp; one dec_tile site for all (compact code)
  const bool fold = last && (n & 15) != 0;
  const int ilast = fold && warp == (nsub - 1) % NW ? (nsub - 1) / NW : -1;
  const int nit = nw + (last && !fold && warp == nsub % NW ? 1 : 0);
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    cp_wait<ST - 1>();
    __syncwarp();
    uint8_t* st = i < nw ? wring + (i % ST) * STAGE : nt;
    int valid = i < nw ? n - (warp + i * NW) * SUB : 1;
    if (i == ilast) {
      if (lane < 16) {
        const int kv = lane >> 3, c = lane & 7;
        *(uint4*)(st + kv * 16 * 128 + swz(n & 15, c)) = *(const uint4*)(nt + kv * 16 * 128 + swz(0, c));
      }
      __syncwarp();
      valid += 1;
    }
    if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
    if (FB_KO & 1)
      acc[0][0][0] += __int_as_float(*(const int*)(st + lane * 4 + 2048)) * valid;
    else
      dec_tile(st, valid, qh, scale, m, l, acc, lane);
    if (i == 0) TR(5);
    __syncwarp();
    if (i + ST < nw) issue(i + ST);
    cp_commit();
  }
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  TR(6);
  cp_wait<0>();
  if (FB_KO & 2) {  // timing only: skip every merge, write this warp's raw sums
    if (warp == 0 && act)
      *(uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0) = make_uint2(__float_as_uint(acc[0][0][0] + l[0] + m[0]), 0u);
    return;
  }
  __syncthreads();  // every warp is out of the ring: it becomes the warp-partial area
  TR(7);

  // --- warp partials, fragment-native: lane L's float4 k = (head h, row parity e, dim half) at slot
  // k ^ (L & 7) ^ ((L >> 3) << 1): the merge's 8-lane phases then hit 8 distinct 16-B bank groups
  {
    const int g = lane >> 2, q = lane & 3;
    float* w = wp + warp * WPART;
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int k = h * 4 + e * 2 + hf, ee = e + 2 * hf;
          *(float4*)(w + lane * 32 + ((k ^ (lane & 7) ^ ((lane >> 3) << 1)) << 2)) =
              make_float4(acc[h][0][ee], acc[h][1][ee], acc[h][2][ee], acc[h][3][ee]);
        }
    if (q == 0) {
      *(float2*)(w + 1024 + g * 2) = make_float2(m[0], l[0]);
      *(float2*)(w + 1024 + (8 + g) * 2) = make_float2(m[1], l[1]);
    }
  }
  __syncthreads();
  TR(8);
  // --- CTA partial of row Rm (16 threads per row, 4 dims each) -> the owning CTA's slot [cr][Rm % RPC]
  {
    const int Rm = tid >> 4, dm = (tid & 15) * 4;
    const int hh = Rm >> 3, qh = Rm & 7, L = (dm >> 3) * 4 + (qh >> 1);
    const int k = hh * 4 + (qh & 1) * 2 + ((dm >> 2) & 1), fo = L * 32 + ((k ^ (L & 7) ^ ((L >> 3) << 1)) << 2);
    float mw[NW], lw[NW];
    float mx = NEG_INF;
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float2 ml = *(const float2*)(wp + w * WPART + 1024 + Rm * 2);
      mw[w] = ml.x, lw[w] = ml.y;
      mx = fmaxf(mx, ml.x);
    }
    const float mu = mx == NEG_INF ? 0.f : mx;
    float Ls = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float f = ex2(mw[w] - mu);
      Ls += lw[w] * f;
      const float4 v = *(const float4*)(wp + w * WPART + fo);
      o.x += v.x * f, o.y += v.y * f, o.z += v.z * f, o.w += v.w * f;
    }
    const uint32_t dst_rank = Rm / RPC;
    const uint32_t slot = su32(slots + ((int)cr * RPC + Rm % RPC) * PART);
    const uint32_t rbar = mapa(bar_a, dst_rank);
    st_async4(mapa(slot + dm * 4, dst_rank), o, rbar);
    if (dm == 0) st_async2(mapa(slot + 64 * 4, dst_rank), mx, Ls, rbar);
  }
  TR(9);
  mbar_wait_cluster(bar_a, 0);
  cluster_arrive_relaxed();  // received; once every CTA has arrived no store touches anyone's shared memory
  TR(10);

  // --- this CTA's RPC rows: merge the C partials; NCL == 1: epilogue; else workspace + ticket
  const int rr = tid >> 4;
  const unsigned hmask = RPC * 16 >= 32 ? 0xffffffffu : 0x0000ffffu;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  float mx = NEG_INF, Ls = 0.f;
  if (act) {
    float mc[C], lc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float2 ml = *(const float2*)(slots + (c * RPC + rr) * PART + 64);
      mc[c] = ml.x, lc[c] = ml.y;
      mx = fmaxf(mx, ml.x);
    }
    const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float f = ex2(mc[c] - mu);
      Ls += lc[c] * f;
      const float4 v = *(const float4*)(slots + (c * RPC + rr) * PART + d0);
      o.x += v.x * f, o.y += v.y * f, o.z += v.z * f, o.w += v.w * f;
    }
  }
  TR(11);
  bool fin = true;
  if (MULTI && !(FB_KO & 8)) {
    const int64_t wrow = ((int64_t)(b * npairs + hp) * ROWS + R) * NCL;
    if (act) {
      float* p = ws + (wrow + kcl) * PART;
      *(float4*)(p + d0) = o;
      if (d0 == 0) *(float2*)(p + 64) = make_float2(mx, Ls);
    }
    __syncthreads();
    if (tid == 0) {  // release this CTA's partial (bar.sync makes it cumulative), acquire the others' on the last
      int* c = cnt + (b * npairs + hp) * C + cr;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      sflag[0] = old == NCL - 1;
      if (old == NCL - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    __syncthreads();
    fin = sflag[0] != 0;
    if (fin && act) {  // the NCL cluster partials of this row, 16 at a time with every load in flight
      mx = NEG_INF;
      Ls = 0.f;
      o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k0 = 0; k0 < NCL; k0 += 16) {
        float2 ml[16];
        float4 v[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float* p = ws + (wrow + min(k0 + k, NCL - 1)) * PART;
          ml[k] = __ldcg((const float2*)(p + 64));
          v[k] = __ldcg((const float4*)(p + d0));
        }
#pragma unroll
        for (int k = 0; k < 16; ++k)
          if (k0 + k >= NCL) ml[k].x = NEG_INF, ml[k].y = 0.f;
        float mn = mx;
#pragma unroll
        for (int k = 0; k < 16; ++k) mn = fmaxf(mn, ml[k].x);
        const float mu = mn == NEG_INF ? 0.f : mn, a = ex2(mx - mu);
        Ls *= a, o.x *= a, o.y *= a, o.z *= a, o.w *= a;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float f = ex2(ml[k].x - mu);
          Ls += ml[k].y * f;
          o.x += v[k].x * f, o.y += v[k].y * f, o.z += v[k].z * f, o.w += v[k].w * f;
        }
        mx = mn;
      }
    }
  }
  TR(12);
  if (fin && act) {
    const float sc = __fdividef(vs, Ls);
    o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
    o.x = bf2f(f2bf(o.x)), o.y = bf2f(f2bf(o.y)), o.z = bf2f(f2bf(o.z)), o.w = bf2f(f2bf(o.w));  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    ss += __shfl_xor_sync(hmask, ss, 4);
    ss += __shfl_xor_sync(hmask, ss, 8);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
    *(uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0) =
        make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
  }
  cluster_wait();  // DSMEM lifetime: no CTA exits before every peer has received its rows
  TR(13);
  TRC(31);
}


// ---- lab dhs (Claude proj-bigM agent): sliding decode split by KV head (fb::dechs) ----
DEV int hs_sk64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }  // 64-B rows, 16-B chunks
DEV int hs_swq(int r) { return ((r >> 1) & 1) | (r & 4); }  // warp-partial slot swizzle per query head (conflict-free)
DEV uint32_t hs_movt(uint32_t x) {  // transpose an 8x8 b16 block held as mma fragments
  uint32_t r;
  asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(r) : "r"(x));
  return r;
}
// pairwise max with compile-time indices (box 8, mk_dechs_cmb.py)
template <int N>
struct DhTree {
  static DEV float mx(const float* t) { return fmaxf(DhTree<N / 2>::mx(t), DhTree<N / 2>::mx(t + N / 2)); }
};
template <>
struct DhTree<1> {
  static DEV float mx(const float* t) { return t[0]; }
};

// fb::dechs fixed softmax reference (box 8, mk_dechs_m0.py tile)
constexpr float DH_M0 = 60.f;

// One 16-token sub-tile of one KV head for one warp: S^T = K Q^T (keys on M: m16n8k16 FP16 on the keys converted per
// tile, Q^T converted once), column (query-head) online softmax over the keys, O^T += V^T P^T (BF16, as dec_tile).
// st: K rows [16][64 B] then V rows [16][64 B], 16-B chunks XOR-swizzled (hs_sk64). Score element e of this thread:
// key g + 8 (e >> 1), query head 2q + (e & 1). acc[j][e]: O^T[dim 8g + j + 4 (e >> 1)][query head 2q + (e & 1)].
// m, l: query heads 2q, 2q + 1 (l sums this thread's keys only; the caller adds the lanes of equal q at the end).
DEV void dechs_tile(const uint8_t* st, int valid, const uint32_t (&qb)[2][4], float scale, float (&m)[2], float (&l)[4],
                    float (&acc)[4][4], int lane) {
  const int g = lane >> 2, q = lane & 3;
  // V^T fragments first (keys 2q, 2q + 1, 2q + 8, 2q + 9; dims 8g .. 8g + 7): their loads overlap K.Q^T
  const uint8_t* vt = st + 16 * 64;
  const int vc = g >> 1, vo = (g & 1) * 8;
  const uint2 X = lds64(su32(vt + hs_sk64(2 * q, vc) + vo)), Y = lds64(su32(vt + hs_sk64(2 * q + 1, vc) + vo));
  const uint2 Z = lds64(su32(vt + hs_sk64(2 * q + 8, vc) + vo)), W = lds64(su32(vt + hs_sk64(2 * q + 9, vc) + vo));
  float sc[4];
  {
    float x[2][4];  // one accumulator per E4M3 k-step (32 dims): chains of 2 MMAs (lo and hi halves)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4], lo[4], hi[4];
      ldsm4(su32(st + hs_sk64((lane & 7) + ((lane >> 3) & 1) * 8, 2 * ks + (lane >> 4))), a[0], a[1], a[2], a[3]);
#pragma unroll
      for (int r = 0; r < 4; ++r) f8x4_f16(a[r], lo[r], hi[r]);
      x[ks][0] = x[ks][1] = x[ks][2] = x[ks][3] = 0.f;
      mma_f16(x[ks], lo, qb[ks][0], qb[ks][1]);
      mma_f16(x[ks], hi, qb[ks][2], qb[ks][3]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[e] = x[0][e] + x[1][e];
  }
  if (valid < 16) {
    if (g >= valid) sc[0] = sc[1] = NEG_INF;
    if (g + 8 >= valid) sc[2] = sc[3] = NEG_INF;
  }
  float c0 = fmaxf(sc[0], sc[2]), c1 = fmaxf(sc[1], sc[3]);  // query heads 2q, 2q + 1 over this thread's 2 keys
  // m starts at the fixed reference DH_M0: the shuffled max and the rescale run only if a score passes it (box 8)
  if (__any_sync(0xffffffffu, c0 * scale > m[0] + LAZY || c1 * scale > m[1] + LAZY)) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      c0 = fmaxf(c0, __shfl_xor_sync(0xffffffffu, c0, o));
      c1 = fmaxf(c1, __shfl_xor_sync(0xffffffffu, c1, o));
    }
    const float t0 = c0 * scale, t1 = c1 * scale;
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    if (__any_sync(0xffffffffu, m[0] != NEG_INF || m[1] != NEG_INF)) {  // not the first tile: rescale O and l
      const float al0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), al1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
      l[0] *= al0, l[2] *= al0;
      l[1] *= al1, l[3] *= al1;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j][0] *= al0, acc[j][2] *= al0, acc[j][1] *= al1, acc[j][3] *= al1;
    }
    m[0] = mn0;
    m[1] = mn1;
  }
  // P = 2^(s - m + 120) <= 2^(120 + LAZY) (BF16, pairs with V * 2^-120)
  const float ms0 = (m[0] == NEG_INF ? 0.f : m[0]) - BF_SHIFT, ms1 = (m[1] == NEG_INF ? 0.f : m[1]) - BF_SHIFT;
  const float p0 = ex2(fmaf(sc[0], scale, -ms0)), p1 = ex2(fmaf(sc[1], scale, -ms1));
  const float p2 = ex2(fmaf(sc[2], scale, -ms0)), p3 = ex2(fmaf(sc[3], scale, -ms1));
  // P^T fragments (B operand, column = query head g): P's [key][query head] 8x8 blocks, transposed
  const uint32_t b0 = hs_movt(bf2pack(p0, p1)), b1 = hs_movt(bf2pack(p2, p3));
#pragma unroll
  for (int j = 0; j < 4; ++j) {  // m-tile j: dims 8g + j (rows g) and 8g + 4 + j (rows g + 8); BF16 V * 2^-120
    const uint32_t sel = 0xC480u + 0x1111u * j;  // byte j of each token's word under a byte of its sign copies
    const uint32_t a[4] = {bf_from_f8sr(prmt(X.x, Y.x, sel)), bf_from_f8sr(prmt(X.y, Y.y, sel)),
                           bf_from_f8sr(prmt(Z.x, W.x, sel)), bf_from_f8sr(prmt(Z.y, W.y, sel))};
    mma_pv_bf(acc[j], a, b0, b1);
  }
  {  // row sums (box 8, mk_dechs_lmma.py): A row 0 = 2^-120 (BF16 0x0380), rows 1..15 zero; lanes g == 0 get l
    const uint32_t o1 = (lane >> 2) == 0 ? 0x03800380u : 0u;
    const uint32_t a[4] = {o1, 0u, o1, 0u};
    mma_pv_bf(l, a, b0, b1);
  }
}

#define FB_CO_FORCE 0  // ft-attn-hsplit COLD-OUT: 1 = TEST ONLY (every d1 s tile fires: the cold rerun runs)
// ft-attn-hsplit COLD-OUT: ft-attn-tile SPEC-VOTE's d1 s fast tile (mk_specvote.py sv_tile), m == DH_M0; returns the warp's vote
DEV bool dechs_tile_sv(const uint8_t* st, int valid, const uint32_t (&qb)[2][4], float scale, float (&l)[4], float (&acc)[4][4],
                       int lane) {
  const int g = lane >> 2, q = lane & 3;
  // V^T fragments first (keys 2q, 2q + 1, 2q + 8, 2q + 9; dims 8g .. 8g + 7): their loads overlap K.Q^T
  const uint8_t* vt = st + 16 * 64;
  const int vc = g >> 1, vo = (g & 1) * 8;
  const uint2 X = lds64(su32(vt + hs_sk64(2 * q, vc) + vo)), Y = lds64(su32(vt + hs_sk64(2 * q + 1, vc) + vo));
  const uint2 Z = lds64(su32(vt + hs_sk64(2 * q + 8, vc) + vo)), W = lds64(su32(vt + hs_sk64(2 * q + 9, vc) + vo));
  float sc[4];
  {
    float x[2][4];  // one accumulator per E4M3 k-step (32 dims): chains of 2 MMAs (lo and hi halves)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4], lo[4], hi[4];
      ldsm4(su32(st + hs_sk64((lane & 7) + ((lane >> 3) & 1) * 8, 2 * ks + (lane >> 4))), a[0], a[1], a[2], a[3]);
#pragma unroll
      for (int r = 0; r < 4; ++r) f8x4_f16(a[r], lo[r], hi[r]);
      x[ks][0] = x[ks][1] = x[ks][2] = x[ks][3] = 0.f;
      mma_f16(x[ks], lo, qb[ks][0], qb[ks][1]);
      mma_f16(x[ks], hi, qb[ks][2], qb[ks][3]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[e] = x[0][e] + x[1][e];
  }
  if (valid < 16) {
    if (g >= valid) sc[0] = sc[1] = NEG_INF;
    if (g + 8 >= valid) sc[2] = sc[3] = NEG_INF;
  }
  float c0 = fmaxf(sc[0], sc[2]), c1 = fmaxf(sc[1], sc[3]);  // query heads 2q, 2q + 1 over this thread's 2 keys
  // ft-attn-tile SPEC-VOTE: the bank's vote predicate at m = DH_M0, recorded, not waited on (P below needs no vote)
  const bool fire = FB_CO_FORCE || c0 * scale > DH_M0 + LAZY || c1 * scale > DH_M0 + LAZY;
  // P = 2^(s - m + 120) <= 2^(120 + LAZY) (BF16, pairs with V * 2^-120)
  const float ms0 = DH_M0 - BF_SHIFT, ms1 = DH_M0 - BF_SHIFT;  // ft-attn-tile SPEC-VOTE: m == DH_M0 on the fast path
  const float p0 = ex2(fmaf(sc[0], scale, -ms0)), p1 = ex2(fmaf(sc[1], scale, -ms1));
  const float p2 = ex2(fmaf(sc[2], scale, -ms0)), p3 = ex2(fmaf(sc[3], scale, -ms1));
  // P^T fragments (B operand, column = query head g): P's [key][query head] 8x8 blocks, transposed
  const uint32_t b0 = hs_movt(bf2pack(p0, p1)), b1 = hs_movt(bf2pack(p2, p3));
#pragma unroll
  for (int j = 0; j < 4; ++j) {  // m-tile j: dims 8g + j (rows g) and 8g + 4 + j (rows g + 8); BF16 V * 2^-120
    const uint32_t sel = 0xC480u + 0x1111u * j;  // byte j of each token's word under a byte of its sign copies
    const uint32_t a[4] = {bf_from_f8sr(prmt(X.x, Y.x, sel)), bf_from_f8sr(prmt(X.y, Y.y, sel)),
                           bf_from_f8sr(prmt(Z.x, W.x, sel)), bf_from_f8sr(prmt(Z.y, W.y, sel))};
    mma_pv_bf(acc[j], a, b0, b1);
  }
  {  // row sums (box 8, mk_dechs_lmma.py): A row 0 = 2^-120 (BF16 0x0380), rows 1..15 zero; lanes g == 0 get l
    const uint32_t o1 = (lane >> 2) == 0 ? 0x03800380u : 0u;
    const uint32_t a[4] = {o1, 0u, o1, 0u};
    mma_pv_bf(l, a, b0, b1);
  }
  return __any_sync(0xffffffffu, fire);
}

// ft-attn-hsplit COLD-OUT (mk_cold.py): never-run d1 s paths kept out of dechs_rowlist_co's instruction stream (__noinline__ callees;
// results return through a local struct whose address is taken only on the cold branch, so the hot body's state stays in registers)
struct DhsCold {
  float acc[4][4], m[2], l[4];
};
struct DhsQb {
  uint32_t q[2][4];
};
template <int NW, int ST, int STAGE, int SUB>
__device__ __noinline__ void dechs_cold_rerun(DhsCold* cs, const uint8_t* wring, const uint8_t* nt, int nw, int nit, int n, int warp,
                                              int ilast, DhsQb qv, float scale, int lane) {
  // a vote fired: the bank's loop with the bank's tile from the bank's initial state (the new token already sits in row n & 15 of
  // the folding tile: the fast loop folded it), then the bank's FRSUM rescale
  float acc[4][4], m[2] = {DH_M0, DH_M0}, l[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    const uint8_t* st = i < nw ? wring + (i % ST) * STAGE : nt;
    const int valid = (i < nw ? n - (warp + i * NW) * SUB : 1) + (i == ilast ? 1 : 0);
    dechs_tile(st, valid, qv.q, scale, m, l, acc, lane);
  }
#pragma unroll
  for (int e = 0; e < 2; ++e)
    if (m[e] != DH_M0) {
      const float f = ex2(m[e] - DH_M0);
      l[e] *= f;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j][e] *= f, acc[j][e + 2] *= f;
    }
#pragma unroll
  for (int j = 0; j < 4; ++j)
#pragma unroll
    for (int e = 0; e < 4; ++e) cs->acc[j][e] = acc[j][e];
  cs->m[0] = m[0], cs->m[1] = m[1];
#pragma unroll
  for (int e = 0; e < 4; ++e) cs->l[e] = l[e];
}
struct DhsRows {
  int r[4];
};
template <int NT, bool P1>
__device__ __noinline__ void dechs_cold_rows(DhsRows* rs, const int* __restrict__ pt, int64_t prow, int page, int start, int n, int warp,
                                             int lane) {
  // the sliding seq-guess missed (start != st_g; never on a batch-1 page table that ends at its request): the bank's row reload
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = warp * 16 + 4 * k + (lane >> 3);
    rs->r[k] = j < n ? PtRows<NT, P1, true>::row(pt, prow, page, start + j) : 0;
  }
}


DEV void dechs_tile_lo(const uint8_t* st, int valid, int vlo, const uint32_t (&qb)[2][4], float scale, float (&m)[2],
                       float (&l)[4], float (&acc)[4][4], int lane) {  // box 7 dechs2: rows < vlo masked too
  const int g = lane >> 2, q = lane & 3;
  // V^T fragments first (keys 2q, 2q + 1, 2q + 8, 2q + 9; dims 8g .. 8g + 7): their loads overlap K.Q^T
  const uint8_t* vt = st + 16 * 64;
  const int vc = g >> 1, vo = (g & 1) * 8;
  const uint2 X = lds64(su32(vt + hs_sk64(2 * q, vc) + vo)), Y = lds64(su32(vt + hs_sk64(2 * q + 1, vc) + vo));
  const uint2 Z = lds64(su32(vt + hs_sk64(2 * q + 8, vc) + vo)), W = lds64(su32(vt + hs_sk64(2 * q + 9, vc) + vo));
  float sc[4];
  {
    float x[2][4];  // one accumulator per E4M3 k-step (32 dims): chains of 2 MMAs (lo and hi halves)
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4], lo[4], hi[4];
      ldsm4(su32(st + hs_sk64((lane & 7) + ((lane >> 3) & 1) * 8, 2 * ks + (lane >> 4))), a[0], a[1], a[2], a[3]);
#pragma unroll
      for (int r = 0; r < 4; ++r) f8x4_f16(a[r], lo[r], hi[r]);
      x[ks][0] = x[ks][1] = x[ks][2] = x[ks][3] = 0.f;
      mma_f16(x[ks], lo, qb[ks][0], qb[ks][1]);
      mma_f16(x[ks], hi, qb[ks][2], qb[ks][3]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) sc[e] = x[0][e] + x[1][e];
  }
  if (valid < 16 || vlo > 0) {
    if (g >= valid || g < vlo) sc[0] = sc[1] = NEG_INF;
    if (g + 8 >= valid || g + 8 < vlo) sc[2] = sc[3] = NEG_INF;
  }
  float c0 = fmaxf(sc[0], sc[2]), c1 = fmaxf(sc[1], sc[3]);  // query heads 2q, 2q + 1 over this thread's 2 keys
  // m starts at the fixed reference DH_M0: the shuffled max and the rescale run only if a score passes it (box 8)
  if (__any_sync(0xffffffffu, c0 * scale > m[0] + LAZY || c1 * scale > m[1] + LAZY)) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      c0 = fmaxf(c0, __shfl_xor_sync(0xffffffffu, c0, o));
      c1 = fmaxf(c1, __shfl_xor_sync(0xffffffffu, c1, o));
    }
    const float t0 = c0 * scale, t1 = c1 * scale;
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    if (__any_sync(0xffffffffu, m[0] != NEG_INF || m[1] != NEG_INF)) {  // not the first tile: rescale O and l
      const float al0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), al1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
      l[0] *= al0, l[2] *= al0;
      l[1] *= al1, l[3] *= al1;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j][0] *= al0, acc[j][2] *= al0, acc[j][1] *= al1, acc[j][3] *= al1;
    }
    m[0] = mn0;
    m[1] = mn1;
  }
  // P = 2^(s - m + 120) <= 2^(120 + LAZY) (BF16, pairs with V * 2^-120)
  const float ms0 = (m[0] == NEG_INF ? 0.f : m[0]) - BF_SHIFT, ms1 = (m[1] == NEG_INF ? 0.f : m[1]) - BF_SHIFT;
  const float p0 = ex2(fmaf(sc[0], scale, -ms0)), p1 = ex2(fmaf(sc[1], scale, -ms1));
  const float p2 = ex2(fmaf(sc[2], scale, -ms0)), p3 = ex2(fmaf(sc[3], scale, -ms1));
  // P^T fragments (B operand, column = query head g): P's [key][query head] 8x8 blocks, transposed
  const uint32_t b0 = hs_movt(bf2pack(p0, p1)), b1 = hs_movt(bf2pack(p2, p3));
#pragma unroll
  for (int j = 0; j < 4; ++j) {  // m-tile j: dims 8g + j (rows g) and 8g + 4 + j (rows g + 8); BF16 V * 2^-120
    const uint32_t sel = 0xC480u + 0x1111u * j;  // byte j of each token's word under a byte of its sign copies
    const uint32_t a[4] = {bf_from_f8sr(prmt(X.x, Y.x, sel)), bf_from_f8sr(prmt(X.y, Y.y, sel)),
                           bf_from_f8sr(prmt(Z.x, W.x, sel)), bf_from_f8sr(prmt(Z.y, W.y, sel))};
    mma_pv_bf(acc[j], a, b0, b1);
  }
  {  // row sums (box 8, mk_dechs_lmma.py): A row 0 = 2^-120 (BF16 0x0380), rows 1..15 zero; lanes g == 0 get l
    const uint32_t o1 = (lane >> 2) == 0 ? 0x03800380u : 0u;
    const uint32_t a[4] = {o1, 0u, o1, 0u};
    mma_pv_bf(l, a, b0, b1);
  }
}

// box 7 mk_dechs2p: both tokens of a pair on one K/V sub-tile. The sub-tile's K and V are loaded and converted once;
// the two tokens' MMAs are issued interleaved. Per token: dechs_tile's arithmetic (token 0) / dechs_tile_lo's (token 1,
// rows < vlo1 masked too), unchanged in order, so the results are bitwise those of the two calls.
DEV void dechs_tile2(const uint8_t* st, int valid0, int valid1, int vlo1, const uint32_t (&qb0)[2][4],
                     const uint32_t (&qb1)[2][4], float scale, float (&m0)[2], float (&l0)[4], float (&acc0)[4][4],
                     float (&m1)[2], float (&l1)[4], float (&acc1)[4][4], int lane) {
  const int g = lane >> 2, q = lane & 3;
  const uint8_t* vt = st + 16 * 64;
  const int vc = g >> 1, vo = (g & 1) * 8;
  const uint2 X = lds64(su32(vt + hs_sk64(2 * q, vc) + vo)), Y = lds64(su32(vt + hs_sk64(2 * q + 1, vc) + vo));
  const uint2 Z = lds64(su32(vt + hs_sk64(2 * q + 8, vc) + vo)), W = lds64(su32(vt + hs_sk64(2 * q + 9, vc) + vo));
  float sc0[4], sc1[4];
  {
    float x0[2][4], x1[2][4];  // per token: one accumulator per E4M3 k-step, chains of 2 MMAs (lo, hi) as dechs_tile
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4], lo[4], hi[4];
      ldsm4(su32(st + hs_sk64((lane & 7) + ((lane >> 3) & 1) * 8, 2 * ks + (lane >> 4))), a[0], a[1], a[2], a[3]);
#pragma unroll
      for (int r = 0; r < 4; ++r) f8x4_f16(a[r], lo[r], hi[r]);
      x0[ks][0] = x0[ks][1] = x0[ks][2] = x0[ks][3] = 0.f;
      x1[ks][0] = x1[ks][1] = x1[ks][2] = x1[ks][3] = 0.f;
      mma_f16(x0[ks], lo, qb0[ks][0], qb0[ks][1]);
      mma_f16(x1[ks], lo, qb1[ks][0], qb1[ks][1]);
      mma_f16(x0[ks], hi, qb0[ks][2], qb0[ks][3]);
      mma_f16(x1[ks], hi, qb1[ks][2], qb1[ks][3]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) sc0[e] = x0[0][e] + x0[1][e], sc1[e] = x1[0][e] + x1[1][e];
  }
  if (valid0 < 16) {
    if (g >= valid0) sc0[0] = sc0[1] = NEG_INF;
    if (g + 8 >= valid0) sc0[2] = sc0[3] = NEG_INF;
  }
  if (valid1 < 16 || vlo1 > 0) {
    if (g >= valid1 || g < vlo1) sc1[0] = sc1[1] = NEG_INF;
    if (g + 8 >= valid1 || g + 8 < vlo1) sc1[2] = sc1[3] = NEG_INF;
  }
  float c0_0 = fmaxf(sc0[0], sc0[2]), c1_0 = fmaxf(sc0[1], sc0[3]);
  float c0_1 = fmaxf(sc1[0], sc1[2]), c1_1 = fmaxf(sc1[1], sc1[3]);
  if (__any_sync(0xffffffffu, c0_0 * scale > m0[0] + LAZY || c1_0 * scale > m0[1] + LAZY)) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      c0_0 = fmaxf(c0_0, __shfl_xor_sync(0xffffffffu, c0_0, o));
      c1_0 = fmaxf(c1_0, __shfl_xor_sync(0xffffffffu, c1_0, o));
    }
    const float t0_0 = c0_0 * scale, t1_0 = c1_0 * scale;
    const float mn0_0 = fmaxf(m0[0], t0_0), mn1_0 = fmaxf(m0[1], t1_0);
    {  // MSTATE: m never equals -INF (DH_M0 init, fmaxf updates only): the growth branch always rescales O and l
      const float al0_0 = ex2(m0[0] - mn0_0), al1_0 = ex2(m0[1] - mn1_0);
      l0[0] *= al0_0, l0[2] *= al0_0;
      l0[1] *= al1_0, l0[3] *= al1_0;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc0[j][0] *= al0_0, acc0[j][2] *= al0_0, acc0[j][1] *= al1_0, acc0[j][3] *= al1_0;
    }
    m0[0] = mn0_0;
    m0[1] = mn1_0;
  }
  // P = 2^(s - m + 120) <= 2^(120 + LAZY) (BF16, pairs with V * 2^-120)
  const float ms0_0 = m0[0] - BF_SHIFT, ms1_0 = m0[1] - BF_SHIFT;
  const float p0_0 = ex2(fmaf(sc0[0], scale, -ms0_0)), p1_0 = ex2(fmaf(sc0[1], scale, -ms1_0));
  const float p2_0 = ex2(fmaf(sc0[2], scale, -ms0_0)), p3_0 = ex2(fmaf(sc0[3], scale, -ms1_0));
  // P^T fragments (B operand, column = query head g): P's [key][query head] 8x8 blocks, transposed
  const uint32_t b0_0 = hs_movt(bf2pack(p0_0, p1_0)), b1_0 = hs_movt(bf2pack(p2_0, p3_0));
  if (__any_sync(0xffffffffu, c0_1 * scale > m1[0] + LAZY || c1_1 * scale > m1[1] + LAZY)) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
      c0_1 = fmaxf(c0_1, __shfl_xor_sync(0xffffffffu, c0_1, o));
      c1_1 = fmaxf(c1_1, __shfl_xor_sync(0xffffffffu, c1_1, o));
    }
    const float t0_1 = c0_1 * scale, t1_1 = c1_1 * scale;
    const float mn0_1 = fmaxf(m1[0], t0_1), mn1_1 = fmaxf(m1[1], t1_1);
    {  // MSTATE: m never equals -INF (DH_M0 init, fmaxf updates only): the growth branch always rescales O and l
      const float al0_1 = ex2(m1[0] - mn0_1), al1_1 = ex2(m1[1] - mn1_1);
      l1[0] *= al0_1, l1[2] *= al0_1;
      l1[1] *= al1_1, l1[3] *= al1_1;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc1[j][0] *= al0_1, acc1[j][2] *= al0_1, acc1[j][1] *= al1_1, acc1[j][3] *= al1_1;
    }
    m1[0] = mn0_1;
    m1[1] = mn1_1;
  }
  // P = 2^(s - m + 120) <= 2^(120 + LAZY) (BF16, pairs with V * 2^-120)
  const float ms0_1 = m1[0] - BF_SHIFT, ms1_1 = m1[1] - BF_SHIFT;
  const float p0_1 = ex2(fmaf(sc1[0], scale, -ms0_1)), p1_1 = ex2(fmaf(sc1[1], scale, -ms1_1));
  const float p2_1 = ex2(fmaf(sc1[2], scale, -ms0_1)), p3_1 = ex2(fmaf(sc1[3], scale, -ms1_1));
  // P^T fragments (B operand, column = query head g): P's [key][query head] 8x8 blocks, transposed
  const uint32_t b0_1 = hs_movt(bf2pack(p0_1, p1_1)), b1_1 = hs_movt(bf2pack(p2_1, p3_1));
#pragma unroll
  for (int j = 0; j < 4; ++j) {  // m-tile j: V converted once, then each token's P.V
    const uint32_t sel = 0xC480u + 0x1111u * j;
    const uint32_t a[4] = {bf_from_f8sr(prmt(X.x, Y.x, sel)), bf_from_f8sr(prmt(X.y, Y.y, sel)),
                           bf_from_f8sr(prmt(Z.x, W.x, sel)), bf_from_f8sr(prmt(Z.y, W.y, sel))};
    mma_pv_bf(acc0[j], a, b0_0, b1_0);
    mma_pv_bf(acc1[j], a, b0_1, b1_1);
  }
  {  // row sums: A row 0 = 2^-120 (BF16 0x0380), rows 1..15 zero; lanes g == 0 get l
    const uint32_t o1 = (lane >> 2) == 0 ? 0x03800380u : 0u;
    const uint32_t a[4] = {o1, 0u, o1, 0u};
    mma_pv_bf(l0, a, b0_0, b1_0);
    mma_pv_bf(l1, a, b0_1, b1_1);
  }
}

// ft-attn-tile SPEC-VOTE (mk_specvote.py): fast tiles at the fixed reference; FB_SV_FORCE 1 = test only (every tile fires)
#define FB_SV_FORCE 0
DEV bool dechs_tile2_sv(const uint8_t* st, int valid0, int valid1, int vlo1, const uint32_t (&qb0)[2][4],
                        const uint32_t (&qb1)[2][4], float scale, float (&l0)[4], float (&acc0)[4][4], float (&l1)[4],
                        float (&acc1)[4][4], int lane) {  // ft-attn-tile SPEC-VOTE: dechs_tile2 on the fast path; returns the vote
  const int g = lane >> 2, q = lane & 3;
  const uint8_t* vt = st + 16 * 64;
  const int vc = g >> 1, vo = (g & 1) * 8;
  const uint2 X = lds64(su32(vt + hs_sk64(2 * q, vc) + vo)), Y = lds64(su32(vt + hs_sk64(2 * q + 1, vc) + vo));
  const uint2 Z = lds64(su32(vt + hs_sk64(2 * q + 8, vc) + vo)), W = lds64(su32(vt + hs_sk64(2 * q + 9, vc) + vo));
  float sc0[4], sc1[4];
  {
    float x0[2][4], x1[2][4];  // per token: one accumulator per E4M3 k-step, chains of 2 MMAs (lo, hi) as dechs_tile
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      uint32_t a[4], lo[4], hi[4];
      ldsm4(su32(st + hs_sk64((lane & 7) + ((lane >> 3) & 1) * 8, 2 * ks + (lane >> 4))), a[0], a[1], a[2], a[3]);
#pragma unroll
      for (int r = 0; r < 4; ++r) f8x4_f16(a[r], lo[r], hi[r]);
      x0[ks][0] = x0[ks][1] = x0[ks][2] = x0[ks][3] = 0.f;
      x1[ks][0] = x1[ks][1] = x1[ks][2] = x1[ks][3] = 0.f;
      mma_f16(x0[ks], lo, qb0[ks][0], qb0[ks][1]);
      mma_f16(x1[ks], lo, qb1[ks][0], qb1[ks][1]);
      mma_f16(x0[ks], hi, qb0[ks][2], qb0[ks][3]);
      mma_f16(x1[ks], hi, qb1[ks][2], qb1[ks][3]);
    }
#pragma unroll
    for (int e = 0; e < 4; ++e) sc0[e] = x0[0][e] + x0[1][e], sc1[e] = x1[0][e] + x1[1][e];
  }
  if (valid0 < 16) {
    if (g >= valid0) sc0[0] = sc0[1] = NEG_INF;
    if (g + 8 >= valid0) sc0[2] = sc0[3] = NEG_INF;
  }
  if (valid1 < 16 || vlo1 > 0) {
    if (g >= valid1 || g < vlo1) sc1[0] = sc1[1] = NEG_INF;
    if (g + 8 >= valid1 || g + 8 < vlo1) sc1[2] = sc1[3] = NEG_INF;
  }
  float c0_0 = fmaxf(sc0[0], sc0[2]), c1_0 = fmaxf(sc0[1], sc0[3]);
  float c0_1 = fmaxf(sc1[0], sc1[2]), c1_1 = fmaxf(sc1[1], sc1[3]);
  const bool fire0 = c0_0 * scale > DH_M0 + LAZY || c1_0 * scale > DH_M0 + LAZY;  // ft-attn-tile SPEC-VOTE: recorded, not waited on
  // P = 2^(s - m + 120) <= 2^(120 + LAZY) (BF16, pairs with V * 2^-120)
  const float ms0_0 = DH_M0 - BF_SHIFT, ms1_0 = DH_M0 - BF_SHIFT;  // ft-attn-tile SPEC-VOTE: m == DH_M0
  const float p0_0 = ex2(fmaf(sc0[0], scale, -ms0_0)), p1_0 = ex2(fmaf(sc0[1], scale, -ms1_0));
  const float p2_0 = ex2(fmaf(sc0[2], scale, -ms0_0)), p3_0 = ex2(fmaf(sc0[3], scale, -ms1_0));
  // P^T fragments (B operand, column = query head g): P's [key][query head] 8x8 blocks, transposed
  const uint32_t b0_0 = hs_movt(bf2pack(p0_0, p1_0)), b1_0 = hs_movt(bf2pack(p2_0, p3_0));
  const bool fire1 = c0_1 * scale > DH_M0 + LAZY || c1_1 * scale > DH_M0 + LAZY;  // ft-attn-tile SPEC-VOTE: recorded, not waited on
  // P = 2^(s - m + 120) <= 2^(120 + LAZY) (BF16, pairs with V * 2^-120)
  const float ms0_1 = DH_M0 - BF_SHIFT, ms1_1 = DH_M0 - BF_SHIFT;  // ft-attn-tile SPEC-VOTE: m == DH_M0
  const float p0_1 = ex2(fmaf(sc1[0], scale, -ms0_1)), p1_1 = ex2(fmaf(sc1[1], scale, -ms1_1));
  const float p2_1 = ex2(fmaf(sc1[2], scale, -ms0_1)), p3_1 = ex2(fmaf(sc1[3], scale, -ms1_1));
  // P^T fragments (B operand, column = query head g): P's [key][query head] 8x8 blocks, transposed
  const uint32_t b0_1 = hs_movt(bf2pack(p0_1, p1_1)), b1_1 = hs_movt(bf2pack(p2_1, p3_1));
#pragma unroll
  for (int j = 0; j < 4; ++j) {  // m-tile j: V converted once, then each token's P.V
    const uint32_t sel = 0xC480u + 0x1111u * j;
    const uint32_t a[4] = {bf_from_f8sr(prmt(X.x, Y.x, sel)), bf_from_f8sr(prmt(X.y, Y.y, sel)),
                           bf_from_f8sr(prmt(Z.x, W.x, sel)), bf_from_f8sr(prmt(Z.y, W.y, sel))};
    mma_pv_bf(acc0[j], a, b0_0, b1_0);
    mma_pv_bf(acc1[j], a, b0_1, b1_1);
  }
  {  // row sums: A row 0 = 2^-120 (BF16 0x0380), rows 1..15 zero; lanes g == 0 get l
    const uint32_t o1 = (lane >> 2) == 0 ? 0x03800380u : 0u;
    const uint32_t a[4] = {o1, 0u, o1, 0u};
    mma_pv_bf(l0, a, b0_0, b1_0);
    mma_pv_bf(l1, a, b0_1, b1_1);
  }
  return __any_sync(0xffffffffu, FB_SV_FORCE || fire0 || fire1);
}

// lab dhs: sliding decode split by KV head (see dechs_tile)
template <int NW, int ST, int STAGE>
DEV float* wml_ring(uint8_t* ring, int w) {  // arch FB_WML_SYNC 3 (mk_wml3.py): warp w's (m, l), never in qs
  static_assert(ST >= 2 ? 512 * 4 + 64 <= ST * STAGE : STAGE == 512 * 4, "(m, l) after the warp's O partial");
  return ST >= 2 ? (float*)(ring + w * ST * STAGE) + 512 : (float*)(ring + NW * ST * STAGE) + w * 16;
}
template <int NW, int ST, int C, bool MULTI, bool P1, bool ROPE, int WSYNC = 0>  // arch FB_WML_SYNC (mk_wml3.py)
__global__ void __launch_bounds__(NW * 32, 1) dechs(FB_ARGS) {
  constexpr int NT = NW * 32, ROWS = 8, RPC = 1, SUB = 16, STAGE = SUB * 128;  // one KV head: 8 rows, owners 0..7
  constexpr int WPART = 8 * 64 + 8 * 2;  // floats per warp partial: O[8 query heads][64], then (m, l) per query head
  constexpr int RING = (NW * ST * STAGE > NW * WPART * 4) ? NW * ST * STAGE : NW * WPART * 4;
  static_assert(WSYNC != 3 || ST >= 2 || RING >= NW * ST * STAGE + NW * 64, "form 3: (m, l) in the ring's tail");
  static_assert(C >= ROWS && NW >= 8 && NT >= ROWS * 16 && !MULTI, "layout: one cluster per KV head, owners 0..7");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;                                        // NW warps x ST stages x (K, V) [16][64 B] (one head)
  uint8_t* qs = smem + RING;                                   // E4M3 queries rows 0..7, bytes 0..63 (128-B rows, swizzled)
  uint8_t* nt = qs + 16 * 128;                                 // the new token's sub-tile (K, V rows [16][64 B]; rest zero)
  float* slots = (float*)(nt + STAGE);                         // cluster partials received: [C][RPC][PART]
  uint64_t* bar = (uint64_t*)(slots + C * RPC * PART);
  int* sflag = (int*)(bar + 1);
  int* idx = sflag + 2;                                        // the split's cache rows
  float* wp = (float*)ring;                                    // after the loop: warp partials [NW][WPART]

  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;  // hp: the KV head
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t cr = cluster_rank();
  const int NCL = NS / C, kcl = s / C;
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  const uint32_t bar_a = su32(bar);
  TR(0);
  TRC(30);

  // --- first the split's page-table rows (full layers start at s * chunk without waiting for seq_len; sliding
  // layers guess seq_len = page-table span - 1, as a batch-1 page table ends at its request, and reload if wrong)
  const int seq = seq_lens[b];
  const int span = pts * page;
  const int64_t prow = (int64_t)b * pts;
  const int st_g = (window > 0 ? max(0, span - window) : 0) + s * chunk;
  PtRows<NT, P1> rows;
  rows.load(pt, prow, page, st_g, max(0, min(chunk, span - st_g)), tid);
  // this lane's rows of the warp's first sub-tile (u = warp: tokens 16 u + 4 k + (lane >> 3)) straight from the page
  // table, so that tile's copies leave as soon as the rows and seq_len land (no shared row list, no CTA barrier)
  int r0[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = warp * SUB + 4 * k + (lane >> 3);
    r0[k] = j < chunk && st_g + j < span ? PtRows<NT, P1>::row(pt, prow, page, st_g + j) : 0;
  }
  // --- loads that need nothing: scales, the gate rows this CTA may finalize, queries, the new K/V
  const float ks = *ksp, vs = *vsp;
  const bool act = (int)cr < ROWS && tid < 16;  // finalizing threads (ranks 0..7): row cr, dims (tid & 15) * 4 ..
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
  const int hqR = hp * 8 + R;
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)b * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t loc = 0;
  if (tid < 64) {  // query row tid >> 3 (= query head of KV head hp), dims (tid & 7) * 8 ..
    const int Rq = tid >> 3;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (hp * 8 + Rq) * 64 + (tid & 7) * 8);
  } else if (last && tid < 96) {  // new key (kv 0) / value (kv 1) of head hp, dims part * 8 (lanes 16.. repeat 0..15)
    const int lt = (tid - 64) & 15, kv = lt >> 3;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (HQ + kv * HKV + hp) * 64 + (lt & 7) * 8);
    loc = cache_loc[b];
  }
  const int start = window > 0 ? max(0, seq - window + 1) + s * chunk : st_g;
  const int n = max(0, min(start + chunk, seq) - start);
  // --- this warp's sub-tiles u = warp, warp + NW, ... of the split's ceil(n / 16) through its ST-stage ring
  const int nsub = (n + SUB - 1) / SUB;
  const int nw = warp < nsub ? (nsub - warp + NW - 1) / NW : 0;
  const int ch = lane & 3;
  uint8_t* wring = ring + warp * ST * STAGE;
  auto issue_rows = [&](int i, const int (&r)[4]) {  // sub-tile i's K and V rows of head hp (r: this lane's 4 cache rows)
    uint8_t* st = wring + (i % ST) * STAGE;
    const int u = warp + i * NW;
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // 4 tokens x (4 K + 4 V chunks of head hp) per instruction
      const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
      const bool ok = u * SUB + tok < n;  // padded rows: zero fill (src-size 0) from cache row 0, never an unused entry
      cp16(su32(st + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 64 + ch * 16,
           ok ? 16 : 0);
    }
  };
  auto issue = [&](int i) {  // from the shared row list: all 4 rows first, then the copies (no load between copies)
    const int u = warp + i * NW;
    int r[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int j = u * SUB + 4 * k + (lane >> 3);
      r[k] = j < n ? idx[j] : 0;
    }
    issue_rows(i, r);
  };
  const bool direct = start == st_g;  // the guessed window start held (always on full layers): tile 0 from r0
  if (direct) {
    if (nw > 0) issue_rows(0, r0);
    cp_commit();
  }
  if (!direct) rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
  rows.store(pt, prow, page, idx, tid);
  if (tid == 0 && n > 0) TRV(1, idx[0]);
  __syncthreads();
  TR(2);
#pragma unroll 1
  for (int i = direct ? 1 : 0; i < ST; ++i) {
    if (i < nw) issue(i);
    cp_commit();
  }

  // --- while the rows load: queries -> RMSNorm (+ RoPE) -> E4M3 (head hp); the new key/value -> cache
  const float pos = (float)seq;  // the new token's position
  if (tid < 64 || (last && tid < 96)) {  // one code path (compact): queries, then the new key / value (warp 2, whole)
    const bool isq = tid < 64;
    const int part = tid & 7, kv = isq ? 0 : (tid >> 3) & 1;
    float x[8], y[8];
    bf16x8(xraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = x[i];
    rms8(y, isq ? 1.f : 1.f / ks);  // every lane of the warp shuffles; values keep x
    if (kv) {
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = x[i] * (1.f / vs);
    } else if (ROPE) {
      rope8(y, part, pos, log2_theta);
    }
    const uint2 pk = pack8_e4m3(y);
    if (isq) {
      *(uint2*)(qs + swz(tid >> 3, part >> 1) + (part & 1) * 8) = pk;
    } else {
      *(uint2*)((kv ? vc : kc) + loc * KVROW + hp * 64 + part * 8) = pk;
      *(uint2*)(nt + kv * 16 * 64 + hs_sk64(0, part >> 1) + (part & 1) * 8) = pk;
    }
  } else if (last && tid < 96 + 30) {  // the rest of the new-token sub-tile (rows 1..15 of K and V) is zero
    const int lt = tid - 96, kv = lt / 15, r = 1 + lt % 15;
#pragma unroll
    for (int c = 0; c < 4; ++c) *(uint4*)(nt + kv * 16 * 64 + r * 64 + c * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  TR(3);
  if (tid == NT - 1) {  // the cluster mbarrier: its init fence costs ~0.5 us, so it runs while the rows load
    mbar_init(bar_a, 1);
    mbar_expect_tx(bar_a, (int)cr < ROWS ? C * RPC * (64 + 2) * 4 : 0);  // ranks 8.. own no row
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_arrive_relaxed();
  uint32_t qb[2][4];  // the E4M3 queries as FP16 B fragments of K.Q^T: k-step ks, {lo b0, lo b1, hi b0, hi b1}
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int Rq = lane >> 2, qo = 4 * (lane & 3);
    f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks) + qo), qb[ks][0], qb[ks][2]);
    f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks + 1) + qo), qb[ks][1], qb[ks][3]);
  }
  if constexpr (WSYNC == 2) __syncthreads();  // arch (mk_wml3.py, Codex #1069's form): retire every warp's qs reads
  const float scale = scale_base * ks;
  float sg[4];  // sigmoid(gate) of this thread's 4 output dims (finalizing threads)
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
    asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));  // computed here, not sunk (box 8)
  }
  uint2* optr = (uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0);
  asm volatile("" : "+l"(optr));
  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float m[2] = {DH_M0, DH_M0}, l[4] = {0.f, 0.f, 0.f, 0.f};  // fixed reference (box 8)
  cluster_wait();  // every CTA's mbarrier is initialized (all arrived after their prologue, before any row lands)
  // the new token: in the free row n % 16 of the split's last sub-tile, else its own tile (iteration nw) on the least
  // busy warp; one dec_tile site for all (compact code)
  const bool fold = last && (n & 15) != 0;
  const int ilast = fold && warp == (nsub - 1) % NW ? (nsub - 1) / NW : -1;
  const int nit = nw + (last && !fold && warp == nsub % NW ? 1 : 0);
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    cp_wait<ST - 1>();
    __syncwarp();
    uint8_t* st = i < nw ? wring + (i % ST) * STAGE : nt;
    int valid = i < nw ? n - (warp + i * NW) * SUB : 1;
    if (i == ilast) {
      if (lane < 8) {
        const int kv = lane >> 2, c = lane & 3;
        *(uint4*)(st + kv * 16 * 64 + hs_sk64(n & 15, c)) = *(const uint4*)(nt + kv * 16 * 64 + hs_sk64(0, c));
      }
      __syncwarp();
      valid += 1;
    }
    if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
    if (FB_KO & 1)
      acc[0][0] += __int_as_float(*(const int*)(st + lane * 4 + 1024)) * valid;
    else
      dechs_tile(st, valid, qb, scale, m, l, acc, lane);
    if (i == 0) TR(5);
    __syncwarp();
    if (i + ST < nw) issue(i + ST);
    cp_commit();
  }
  // l: lanes g == 0 already hold the row sums from the P.V MMA (box 8, mk_dechs_lmma.py)
  TR(6);
  cp_wait<0>();
  if (FB_KO & 2) {  // timing only: skip every merge, write this warp's raw sums
    if (warp == 0 && act)
      *(uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0) = make_uint2(__float_as_uint(acc[0][0] + l[0] + m[0]), 0u);
    return;
  }
  // no ring-free barrier (box 8): each warp's O partial goes to its own ring slot, (m, l) to the query area
  TR(7);
  if constexpr (WSYNC == 1) __syncthreads();  // arch (mk_wml.py): every warp's qs reads are done before (m, l) overwrite them

  // --- warp partials: O[query head qr][dims 4c .. 4c + 3] at float4 slot qr * 16 + (c ^ hs_swq(qr)) (stores and the
  // merge's loads both hit 8 distinct 16-B bank groups per 8-lane phase), then (m, l) per query head
  {
    const int g = lane >> 2, q = lane & 3;
    float* w = (float*)(ring + warp * ST * STAGE);
    float* wml = WSYNC == 3 ? wml_ring<NW, ST, STAGE>(ring, warp) : (float*)qs + warp * 16;  // arch (mk_wml3.py)
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int qr = 2 * q + e, c = 2 * g + hf;
        *(float4*)(w + qr * 64 + ((c ^ hs_swq(qr)) << 2)) =
            make_float4(acc[0][e + 2 * hf], acc[1][e + 2 * hf], acc[2][e + 2 * hf], acc[3][e + 2 * hf]);
      }
    if (g == 0) {
      *(float2*)(wml + (2 * q) * 2) = make_float2(m[0], l[0]);
      *(float2*)(wml + (2 * q + 1) * 2) = make_float2(m[1], l[1]);
    }
  }
  __syncthreads();
  TR(8);
  // --- CTA partial of row Rm (16 threads per row, 4 dims each) -> the owning CTA's (rank Rm) slot [cr]
  if (tid < ROWS * 16) {
    const int Rm = tid >> 4, dm = (tid & 15) * 4;
    const int fo = Rm * 64 + (((dm >> 2) ^ hs_swq(Rm)) << 2);
    float mw[NW], lw[NW];
    float4 vw[NW];  // every load in one round (box 8)
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float2 ml = *(const float2*)((WSYNC == 3 ? (const float*)wml_ring<NW, ST, STAGE>(ring, w) : (const float*)qs + w * 16) + Rm * 2);
      mw[w] = ml.x, lw[w] = ml.y;
      vw[w] = *(const float4*)((const float*)(ring + w * ST * STAGE) + fo);
    }
    const float mx = DhTree<NW>::mx(mw);
    const float mu = mx == NEG_INF ? 0.f : mx;
    float Ls = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float f = ex2(mw[w] - mu);
      Ls += lw[w] * f;
      o.x += vw[w].x * f, o.y += vw[w].y * f, o.z += vw[w].z * f, o.w += vw[w].w * f;
    }
    const uint32_t dst_rank = Rm / RPC;
    const uint32_t slot = su32(slots + ((int)cr * RPC + Rm % RPC) * PART);
    const uint32_t rbar = mapa(bar_a, dst_rank);
    st_async4(mapa(slot + dm * 4, dst_rank), o, rbar);
    if (dm == 0) st_async2(mapa(slot + 64 * 4, dst_rank), mx, Ls, rbar);
  }
  TR(9);
  mbar_wait_cluster(bar_a, 0);
  TR(10);

  // --- this CTA's RPC rows: merge the C partials; NCL == 1: epilogue; else workspace + ticket
  const int rr = tid >> 4;
  const unsigned hmask = RPC * 16 >= 32 ? 0xffffffffu : 0x0000ffffu;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  float mx = NEG_INF, Ls = 0.f;
  if (act) {
    float mc[C], lc[C];
    float4 vc[C];  // every load in one round (box 8)
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float2 ml = *(const float2*)(slots + (c * RPC + rr) * PART + 64);
      mc[c] = ml.x, lc[c] = ml.y;
      vc[c] = *(const float4*)(slots + (c * RPC + rr) * PART + d0);
    }
    mx = DhTree<C>::mx(mc);
    const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float f = ex2(mc[c] - mu);
      Ls += lc[c] * f;
      o.x += vc[c].x * f, o.y += vc[c].y * f, o.z += vc[c].z * f, o.w += vc[c].w * f;
    }
  }
  TR(11);
  bool fin = true;
  if (MULTI && !(FB_KO & 8)) {
    const int64_t wrow = ((int64_t)(b * npairs + hp) * ROWS + R) * NCL;
    if (act) {
      float* p = ws + (wrow + kcl) * PART;
      *(float4*)(p + d0) = o;
      if (d0 == 0) *(float2*)(p + 64) = make_float2(mx, Ls);
    }
    __syncthreads();
    if (tid == 0) {  // release this CTA's partial (bar.sync makes it cumulative), acquire the others' on the last
      int* c = cnt + (b * npairs + hp) * C + cr;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      sflag[0] = old == NCL - 1;
      if (old == NCL - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    __syncthreads();
    fin = sflag[0] != 0;
    if (fin && act) {  // the NCL cluster partials of this row, 16 at a time with every load in flight
      mx = NEG_INF;
      Ls = 0.f;
      o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k0 = 0; k0 < NCL; k0 += 16) {
        float2 ml[16];
        float4 v[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float* p = ws + (wrow + min(k0 + k, NCL - 1)) * PART;
          ml[k] = __ldcg((const float2*)(p + 64));
          v[k] = __ldcg((const float4*)(p + d0));
        }
#pragma unroll
        for (int k = 0; k < 16; ++k)
          if (k0 + k >= NCL) ml[k].x = NEG_INF, ml[k].y = 0.f;
        float mn = mx;
#pragma unroll
        for (int k = 0; k < 16; ++k) mn = fmaxf(mn, ml[k].x);
        const float mu = mn == NEG_INF ? 0.f : mn, a = ex2(mx - mu);
        Ls *= a, o.x *= a, o.y *= a, o.z *= a, o.w *= a;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float f = ex2(ml[k].x - mu);
          Ls += ml[k].y * f;
          o.x += v[k].x * f, o.y += v[k].y * f, o.z += v[k].z * f, o.w += v[k].w * f;
        }
        mx = mn;
      }
    }
  }
  TR(12);
  if (fin && act) {
    // RMS statistic before the 1/l scale, so the shuffles overlap the reciprocal (box 8, mk_dechs_pss.py). O and l carry
    // the softmax reference (a fixed one can sit ~120 binades above a row's max), so square o * 2^-e(l), not o.
    const int le = __float_as_int(Ls) & 0x7f800000;  // l = 1.x * 2^e: exponent bits
    const float r = __int_as_float(0x7f000000 - le), pe = __int_as_float(le);  // 2^-e, 2^e (exact)
    float ss = (o.x * r) * (o.x * r) + (o.y * r) * (o.y * r) + (o.z * r) * (o.z * r) + (o.w * r) * (o.w * r);
    const float sc = __fdividef(vs, Ls);
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    ss += __shfl_xor_sync(hmask, ss, 4);
    ss += __shfl_xor_sync(hmask, ss, 8);
    o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
    o.x = bf2f(f2bf(o.x)), o.y = bf2f(f2bf(o.y)), o.z = bf2f(f2bf(o.z)), o.w = bf2f(f2bf(o.w));  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    const float t = sc * pe;  // vs / (l 2^-e): in (vs / 2, vs]
    const float inv = rsqrtf(ss * (t * t) * (1.f / 64.f) + 1e-5f);
    const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
    *optr =
        make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
  }
  // no final cluster barrier (box 8): owners read only after all their bytes landed; non-owners' shared memory is never accessed
  TR(13);
  TRC(31);
}

// Register-row decode; original dechs remains the same-file control.
template <int NW, int ST, int C, bool MULTI, bool P1, bool ROPE, int WSYNC = 0>  // arch FB_WML_SYNC (mk_wml3.py)
__global__ void __launch_bounds__(NW * 32, 1) dechs_rowlist(FB_ARGS) {
  constexpr int NT = NW * 32, ROWS = 8, RPC = 1, SUB = 16, STAGE = SUB * 128;  // one KV head: 8 rows, owners 0..7
  constexpr int WPART = 8 * 64 + 8 * 2;  // floats per warp partial: O[8 query heads][64], then (m, l) per query head
  constexpr int RING = (NW * ST * STAGE > NW * WPART * 4) ? NW * ST * STAGE : NW * WPART * 4;
  static_assert(WSYNC != 3 || ST >= 2 || RING >= NW * ST * STAGE + NW * 64, "form 3: (m, l) in the ring's tail");
  static_assert(C >= ROWS && NW >= 8 && NT >= ROWS * 16 && !MULTI, "layout: one cluster per KV head, owners 0..7");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;                                        // NW warps x ST stages x (K, V) [16][64 B] (one head)
  uint8_t* qs = smem + RING;                                   // E4M3 queries rows 0..7, bytes 0..63 (128-B rows, swizzled)
  uint8_t* nt = qs + 16 * 128;                                 // the new token's sub-tile (K, V rows [16][64 B]; rest zero)
  float* slots = (float*)(nt + STAGE);                         // cluster partials received: [C][RPC][PART]
  uint64_t* bar = (uint64_t*)(slots + C * RPC * PART);
  int* sflag = (int*)(bar + 1);
  float* wp = (float*)ring;                                    // after the loop: warp partials [NW][WPART]

  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;  // hp: the KV head
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t cr = cluster_rank();
  const int NCL = NS / C, kcl = s / C;
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  const uint32_t bar_a = su32(bar);
  TR(0);
  TRC(30);

  // --- first the split's page-table rows (full layers start at s * chunk without waiting for seq_len; sliding
  // layers guess seq_len = page-table span - 1, as a batch-1 page table ends at its request, and reload if wrong)
  const int seq = seq_lens[b];
  const int span = pts * page;
  const int64_t prow = (int64_t)b * pts;
  const int st_g = (window > 0 ? max(0, span - window) : 0) + s * chunk;
  // this lane's rows of the warp's first sub-tile (u = warp: tokens 16 u + 4 k + (lane >> 3)) straight from the page
  // table, so that tile's copies leave as soon as the rows and seq_len land (no shared row list, no CTA barrier)
  int r0[4], rb[4];  // arch2 PG64: rb = each row one page earlier (P1 = false), for a true start up to page - 1 tokens back
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = warp * SUB + 4 * k + (lane >> 3);
    r0[k] = j < chunk && st_g + j < span ? PtRows<NT, P1, true>::row(pt, prow, page, st_g + j) : 0;
    if constexpr (!P1) rb[k] = j < chunk && st_g + j < span + page - 1 && st_g + j >= page ? PtRows<NT, P1, true>::row(pt, prow, page, st_g + j - page) : 0;
  }
  // --- loads that need nothing: scales, the gate rows this CTA may finalize, queries, the new K/V
  const float ks = *ksp, vs = *vsp;
  const bool act = (int)cr < ROWS && tid < 16;  // finalizing threads (ranks 0..7): row cr, dims (tid & 15) * 4 ..
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
  const int hqR = hp * 8 + R;
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)b * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t loc = 0;
  if (tid < 64) {  // query row tid >> 3 (= query head of KV head hp), dims (tid & 7) * 8 ..
    const int Rq = tid >> 3;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (hp * 8 + Rq) * 64 + (tid & 7) * 8);
  } else if (last && tid < 96) {  // new key (kv 0) / value (kv 1) of head hp, dims part * 8 (lanes 16.. repeat 0..15)
    const int lt = (tid - 64) & 15, kv = lt >> 3;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (HQ + kv * HKV + hp) * 64 + (lt & 7) * 8);
    loc = cache_loc[b];
  }
  const int start = window > 0 ? max(0, seq - window + 1) + s * chunk : st_g;
  const int n = max(0, min(start + chunk, seq) - start);
  // --- this warp's sub-tiles u = warp, warp + NW, ... of the split's ceil(n / 16) through its ST-stage ring
  const int nsub = (n + SUB - 1) / SUB;
  const int nw = warp < nsub ? (nsub - warp + NW - 1) / NW : 0;
  const int ch = lane & 3;
  uint8_t* wring = ring + warp * ST * STAGE;
  auto issue_rows = [&](int i, const int (&r)[4]) {  // sub-tile i's K and V rows of head hp (r: this lane's 4 cache rows)
    uint8_t* st = wring + (i % ST) * STAGE;
    const int u = warp + i * NW;
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // 4 tokens x (4 K + 4 V chunks of head hp) per instruction
      const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
      const bool ok = u * SUB + tok < n;  // padded rows: zero fill (src-size 0) from cache row 0, never an unused entry
      cp16(su32(st + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 64 + ch * 16,
           ok ? 16 : 0);
    }
  };
  // Host admits only chunk <= NW * SUB; r0 covers every cached tile this warp can consume.
  if (start != st_g) {
    const int dl = st_g - start;
    bool moved = false;
    if constexpr (!P1) {  // arch2 PG64: the true start 1..page-1 tokens before the guess: rows from the guess's entries
      if ((page & (page - 1)) == 0 && dl > 0 && dl < page) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = warp * SUB + 4 * k + (lane >> 3);
          const int off = (st_g + j) & (page - 1);
          r0[k] = j < n ? (off >= dl ? r0[k] - dl : rb[k] + page - dl) : 0;
        }
        moved = true;
      }
    }
    if (!moved) {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int j = warp * SUB + 4 * k + (lane >> 3);
        r0[k] = j < n ? PtRows<NT, P1, true>::row(pt, prow, page, start + j) : 0;
      }
    }
  }
  if (nw > 0) issue_rows(0, r0);
  cp_commit();
  if (tid == 0 && n > 0) TRV(1, r0[0]);
  TR(2);  // First cached copies issued; this specialization has no shared row-list barrier.
#pragma unroll 1
  for (int i = 1; i < ST; ++i) cp_commit();

  // --- while the rows load: queries -> RMSNorm (+ RoPE) -> E4M3 (head hp); the new key/value -> cache
  const float pos = (float)seq;  // the new token's position
  if (tid < 64 || (last && tid < 96)) {  // one code path (compact): queries, then the new key / value (warp 2, whole)
    const bool isq = tid < 64;
    const int part = tid & 7, kv = isq ? 0 : (tid >> 3) & 1;
    float x[8], y[8];
    bf16x8(xraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = x[i];
    rms8(y, isq ? 1.f : 1.f / ks);  // every lane of the warp shuffles; values keep x
    if (kv) {
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = x[i] * (1.f / vs);
    }
    if (ROPE) rope8_shfl(y, part, pos, log2_theta, lane, !kv);  // fresh-attn ROPE-DEDUPE B: whole warps of one token (q 0-1, K / V 2)
    const uint2 pk = pack8_e4m3(y);
    if (isq) {
      *(uint2*)(qs + swz(tid >> 3, part >> 1) + (part & 1) * 8) = pk;
    } else {
      *(uint2*)((kv ? vc : kc) + loc * KVROW + hp * 64 + part * 8) = pk;
      *(uint2*)(nt + kv * 16 * 64 + hs_sk64(0, part >> 1) + (part & 1) * 8) = pk;
    }
  } else if (last && tid < 96 + 30) {  // the rest of the new-token sub-tile (rows 1..15 of K and V) is zero
    const int lt = tid - 96, kv = lt / 15, r = 1 + lt % 15;
#pragma unroll
    for (int c = 0; c < 4; ++c) *(uint4*)(nt + kv * 16 * 64 + r * 64 + c * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  TR(3);
  if (tid == NT - 1) {  // the cluster mbarrier: its init fence costs ~0.5 us, so it runs while the rows load
    mbar_init(bar_a, 1);
    mbar_expect_tx(bar_a, (int)cr < ROWS ? C * RPC * (64 + 2) * 4 : 0);  // ranks 8.. own no row
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_arrive_relaxed();
  uint32_t qb[2][4];  // the E4M3 queries as FP16 B fragments of K.Q^T: k-step ks, {lo b0, lo b1, hi b0, hi b1}
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int Rq = lane >> 2, qo = 4 * (lane & 3);
    f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks) + qo), qb[ks][0], qb[ks][2]);
    f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks + 1) + qo), qb[ks][1], qb[ks][3]);
  }
  if constexpr (WSYNC == 2) __syncthreads();  // arch (mk_wml3.py, Codex #1069's form): retire every warp's qs reads
  const float scale = scale_base * ks;
  float sg[4];  // sigmoid(gate) of this thread's 4 output dims (finalizing threads)
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
    asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));  // computed here, not sunk (box 8)
  }
  uint2* optr = (uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0);
  asm volatile("" : "+l"(optr));
  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float m[2] = {DH_M0, DH_M0}, l[4] = {0.f, 0.f, 0.f, 0.f};  // fixed reference (box 8)
  cluster_wait();  // every CTA's mbarrier is initialized (all arrived after their prologue, before any row lands)
  // the new token: in the free row n % 16 of the split's last sub-tile, else its own tile (iteration nw) on the least
  // busy warp; one dec_tile site for all (compact code)
  const bool fold = last && (n & 15) != 0;
  const int ilast = fold && warp == (nsub - 1) % NW ? (nsub - 1) / NW : -1;
  const int nit = nw + (last && !fold && warp == nsub % NW ? 1 : 0);
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    cp_wait<ST - 1>();
    __syncwarp();
    uint8_t* st = i < nw ? wring + (i % ST) * STAGE : nt;
    int valid = i < nw ? n - (warp + i * NW) * SUB : 1;
    if (i == ilast) {
      if (lane < 8) {
        const int kv = lane >> 2, c = lane & 3;
        *(uint4*)(st + kv * 16 * 64 + hs_sk64(n & 15, c)) = *(const uint4*)(nt + kv * 16 * 64 + hs_sk64(0, c));
      }
      __syncwarp();
      valid += 1;
    }
    if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
    if (FB_KO & 1)
      acc[0][0] += __int_as_float(*(const int*)(st + lane * 4 + 1024)) * valid;
    else
      dechs_tile(st, valid, qb, scale, m, l, acc, lane);
    if (i == 0) TR(5);
    __syncwarp();
    cp_commit();
  }
  // l: lanes g == 0 already hold the row sums from the P.V MMA (box 8, mk_dechs_lmma.py)
  TR(6);
  cp_wait<0>();
  if (FB_KO & 2) {  // timing only: skip every merge, write this warp's raw sums
    if (warp == 0 && act)
      *(uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0) = make_uint2(__float_as_uint(acc[0][0] + l[0] + m[0]), 0u);
    return;
  }
  // no ring-free barrier (box 8): each warp's O partial goes to its own ring slot, (m, l) to the query area
  TR(7);
  if constexpr (WSYNC == 1) __syncthreads();  // arch (mk_wml.py): every warp's qs reads are done before (m, l) overwrite them

  // --- warp partials: O[query head qr][dims 4c .. 4c + 3] at float4 slot qr * 16 + (c ^ hs_swq(qr)) (stores and the
  // merge's loads both hit 8 distinct 16-B bank groups per 8-lane phase), then (m, l) per query head
  // arch2 B1S FRSUM (Argon R2-3): each warp partial at the fixed reference DH_M0. A row whose max passed it (a rescale fired)
  // is scaled by 2^(m - DH_M0) here, so the CTA and owner merges are plain FP32 sums; post-norm keys and queries keep
  // m - DH_M0 <= ~5 (no overflow), and with no rescale every sum is bitwise the max-tree merge's (ex2(0) = 1).
#pragma unroll
  for (int e = 0; e < 2; ++e)
    if (m[e] != DH_M0) {
      const float f = ex2(m[e] - DH_M0);
      l[e] *= f;
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[j][e] *= f, acc[j][e + 2] *= f;
    }
  {
    const int g = lane >> 2, q = lane & 3;
    float* w = (float*)(ring + warp * ST * STAGE);
    float* wml = WSYNC == 3 ? wml_ring<NW, ST, STAGE>(ring, warp) : (float*)qs + warp * 16;  // arch (mk_wml3.py)
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int qr = 2 * q + e, c = 2 * g + hf;
        *(float4*)(w + qr * 64 + ((c ^ hs_swq(qr)) << 2)) =
            make_float4(acc[0][e + 2 * hf], acc[1][e + 2 * hf], acc[2][e + 2 * hf], acc[3][e + 2 * hf]);
      }
    if (g == 0) {
      *(float2*)(wml + (2 * q) * 2) = make_float2(m[0], l[0]);
      *(float2*)(wml + (2 * q + 1) * 2) = make_float2(m[1], l[1]);
    }
  }
  __syncthreads();
  TR(8);
  // --- CTA partial of row Rm (16 threads per row, 4 dims each) -> the owning CTA's (rank Rm) slot [cr]
  if (tid < ROWS * 16) {
    const int Rm = tid >> 4, dm = (tid & 15) * 4;
    const int fo = Rm * 64 + (((dm >> 2) ^ hs_swq(Rm)) << 2);
    float lw[NW];
    float4 vw[NW];  // every load in one round (box 8)
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      lw[w] = ((WSYNC == 3 ? (const float*)wml_ring<NW, ST, STAGE>(ring, w) : (const float*)qs + w * 16) + Rm * 2)[1];
      vw[w] = *(const float4*)((const float*)(ring + w * ST * STAGE) + fo);
    }
    const float mx = DH_M0;  // arch2 B1S FRSUM: every warp partial is at the fixed reference
    float Ls = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      Ls += lw[w];
      o.x += vw[w].x, o.y += vw[w].y, o.z += vw[w].z, o.w += vw[w].w;
    }
    const uint32_t dst_rank = Rm / RPC;
    const uint32_t slot = su32(slots + ((int)cr * RPC + Rm % RPC) * PART);
    const uint32_t rbar = mapa(bar_a, dst_rank);
    st_async4(mapa(slot + dm * 4, dst_rank), o, rbar);
    if (dm == 0) st_async2(mapa(slot + 64 * 4, dst_rank), mx, Ls, rbar);
  }
  TR(9);
  mbar_wait_cluster(bar_a, 0);
  TR(10);

  // --- this CTA's RPC rows: merge the C partials; NCL == 1: epilogue; else workspace + ticket
  const int rr = tid >> 4;
  const unsigned hmask = RPC * 16 >= 32 ? 0xffffffffu : 0x0000ffffu;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  float mx = NEG_INF, Ls = 0.f;
  if (act) {
    float lc[C];
    float4 vc[C];  // every load in one round (box 8)
#pragma unroll
    for (int c = 0; c < C; ++c) {
      lc[c] = slots[(c * RPC + rr) * PART + 65];
      vc[c] = *(const float4*)(slots + (c * RPC + rr) * PART + d0);
    }
    mx = DH_M0;  // arch2 B1S FRSUM: every CTA partial is at the fixed reference
#pragma unroll
    for (int c = 0; c < C; ++c) {
      Ls += lc[c];
      o.x += vc[c].x, o.y += vc[c].y, o.z += vc[c].z, o.w += vc[c].w;
    }
  }
  TR(11);
  bool fin = true;
  if (MULTI && !(FB_KO & 8)) {
    const int64_t wrow = ((int64_t)(b * npairs + hp) * ROWS + R) * NCL;
    if (act) {
      float* p = ws + (wrow + kcl) * PART;
      *(float4*)(p + d0) = o;
      if (d0 == 0) *(float2*)(p + 64) = make_float2(mx, Ls);
    }
    __syncthreads();
    if (tid == 0) {  // release this CTA's partial (bar.sync makes it cumulative), acquire the others' on the last
      int* c = cnt + (b * npairs + hp) * C + cr;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      sflag[0] = old == NCL - 1;
      if (old == NCL - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    __syncthreads();
    fin = sflag[0] != 0;
    if (fin && act) {  // the NCL cluster partials of this row, 16 at a time with every load in flight
      mx = NEG_INF;
      Ls = 0.f;
      o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k0 = 0; k0 < NCL; k0 += 16) {
        float2 ml[16];
        float4 v[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float* p = ws + (wrow + min(k0 + k, NCL - 1)) * PART;
          ml[k] = __ldcg((const float2*)(p + 64));
          v[k] = __ldcg((const float4*)(p + d0));
        }
#pragma unroll
        for (int k = 0; k < 16; ++k)
          if (k0 + k >= NCL) ml[k].x = NEG_INF, ml[k].y = 0.f;
        float mn = mx;
#pragma unroll
        for (int k = 0; k < 16; ++k) mn = fmaxf(mn, ml[k].x);
        const float mu = mn == NEG_INF ? 0.f : mn, a = ex2(mx - mu);
        Ls *= a, o.x *= a, o.y *= a, o.z *= a, o.w *= a;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float f = ex2(ml[k].x - mu);
          Ls += ml[k].y * f;
          o.x += v[k].x * f, o.y += v[k].y * f, o.z += v[k].z * f, o.w += v[k].w * f;
        }
        mx = mn;
      }
    }
  }
  TR(12);
  if (fin && act) {
    // RMS statistic before the 1/l scale, so the shuffles overlap the reciprocal (box 8, mk_dechs_pss.py). O and l carry
    // the softmax reference (a fixed one can sit ~120 binades above a row's max), so square o * 2^-e(l), not o.
    const int le = __float_as_int(Ls) & 0x7f800000;  // l = 1.x * 2^e: exponent bits
    const float r = __int_as_float(0x7f000000 - le), pe = __int_as_float(le);  // 2^-e, 2^e (exact)
    float ss = (o.x * r) * (o.x * r) + (o.y * r) * (o.y * r) + (o.z * r) * (o.z * r) + (o.w * r) * (o.w * r);
    const float sc = __fdividef(vs, Ls);
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    ss += __shfl_xor_sync(hmask, ss, 4);
    ss += __shfl_xor_sync(hmask, ss, 8);
    o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
    {  // arch2 FAST-PACK: two cvt.rn.bf16x2.f32 (bitwise the four f2bf round trips)
      const uint32_t o01 = bf2pack(o.x, o.y), o23 = bf2pack(o.z, o.w);
      o.x = __uint_as_float(o01 << 16), o.y = __uint_as_float(o01 & 0xffff0000u);
      o.z = __uint_as_float(o23 << 16), o.w = __uint_as_float(o23 & 0xffff0000u);
    }  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    const float t = sc * pe;  // vs / (l 2^-e): in (vs / 2, vs]
    const float inv = rsqrtf(ss * (t * t) * (1.f / 64.f) + 1e-5f);
    const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
    *optr =
        make_uint2(bf2pack(y0, y1), bf2pack(y2, y3));  // arch2 FAST-PACK
  }
  // no final cluster barrier (box 8): owners read only after all their bytes landed; non-owners' shared memory is never accessed
  TR(13);
  TRC(31);
}

// ft-attn-d1s COPY-FIRST (mk_cf.py): the guess missed (start or n differs from seq = span - 1; never on a batch-1 page table that
// ends at its request): drain the guessed copies, then the bank's rows (reloaded from the true start when it moved) and padding
template <int NT, bool P1>
__device__ __noinline__ void dechs_cold_reissue(uint8_t* wring, const uint8_t* kc, const uint8_t* vc, const int* __restrict__ pt,
                                                int64_t prow, int page, int start, int n, int warp, int lane, int hp, int64_t KVROW) {
  asm volatile("cp.async.wait_all;" ::: "memory");  // the guessed copies have landed: nothing writes the ring behind the reissue
  int r[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = warp * 16 + 4 * k + (lane >> 3);
    r[k] = j < n ? PtRows<NT, P1, true>::row(pt, prow, page, start + j) : 0;
  }
  if (warp * 16 < n) {
    const int ch = lane & 3;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
      const bool ok = warp * 16 + tok < n;
      cp16(su32(wring + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 64 + ch * 16,
           ok ? 16 : 0);
    }
  }
  asm volatile("cp.async.wait_all;" ::: "memory");  // landed before the loop's cp_wait<ST - 1> (which counts groups) reads them
}

template <int NW, int ST, int C, bool MULTI, bool P1, bool ROPE, int WSYNC, int COV>  // ft-attn-hsplit COLD-OUT
__global__ void __launch_bounds__(NW * 32, 1) dechs_rowlist_co(FB_ARGS) {
  // COLD-OUT (mk_cold.py): COV 1 the vote rerun + FRSUM out of line; COV 2 + the seq-guess row reload out of line
  static_assert(COV == 1 || COV == 2 || COV == 6 || COV == 7, "COLD-OUT variant (6 / 7: ft-attn-d1s COPY-FIRST)");
  constexpr int NT = NW * 32, ROWS = 8, RPC = 1, SUB = 16, STAGE = SUB * 128;  // one KV head: 8 rows, owners 0..7
  constexpr int WPART = 8 * 64 + 8 * 2;  // floats per warp partial: O[8 query heads][64], then (m, l) per query head
  constexpr int RING = (NW * ST * STAGE > NW * WPART * 4) ? NW * ST * STAGE : NW * WPART * 4;
  static_assert(WSYNC != 3 || ST >= 2 || RING >= NW * ST * STAGE + NW * 64, "form 3: (m, l) in the ring's tail");
  static_assert(C >= ROWS && NW >= 8 && NT >= ROWS * 16 && !MULTI, "layout: one cluster per KV head, owners 0..7");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;                                        // NW warps x ST stages x (K, V) [16][64 B] (one head)
  uint8_t* qs = smem + RING;                                   // E4M3 queries rows 0..7, bytes 0..63 (128-B rows, swizzled)
  uint8_t* nt = qs + 16 * 128;                                 // the new token's sub-tile (K, V rows [16][64 B]; rest zero)
  float* slots = (float*)(nt + STAGE);                         // cluster partials received: [C][RPC][PART]
  uint64_t* bar = (uint64_t*)(slots + C * RPC * PART);
  int* sflag = (int*)(bar + 1);
  float* wp = (float*)ring;                                    // after the loop: warp partials [NW][WPART]

  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;  // hp: the KV head
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t cr = cluster_rank();
  const int NCL = NS / C, kcl = s / C;
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  const uint32_t bar_a = su32(bar);
  TR(0);
  TRC(30);

  // --- first the split's page-table rows (full layers start at s * chunk without waiting for seq_len; sliding
  // layers guess seq_len = page-table span - 1, as a batch-1 page table ends at its request, and reload if wrong)
  const int seq = seq_lens[b];
  const int span = pts * page;
  const int64_t prow = (int64_t)b * pts;
  const int st_g = (window > 0 ? max(0, span - window) : 0) + s * chunk;
  // this lane's rows of the warp's first sub-tile (u = warp: tokens 16 u + 4 k + (lane >> 3)) straight from the page
  // table, so that tile's copies leave as soon as the rows and seq_len land (no shared row list, no CTA barrier)
  int r0[4], rb[4];  // arch2 PG64: rb = each row one page earlier (P1 = false), for a true start up to page - 1 tokens back
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = warp * SUB + 4 * k + (lane >> 3);
    r0[k] = j < chunk && st_g + j < span ? PtRows<NT, P1, true>::row(pt, prow, page, st_g + j) : 0;
    if constexpr (!P1) rb[k] = j < chunk && st_g + j < span + page - 1 && st_g + j >= page ? PtRows<NT, P1, true>::row(pt, prow, page, st_g + j - page) : 0;
  }
  // --- loads that need nothing: scales, the gate rows this CTA may finalize, queries, the new K/V
  const float ks = *ksp, vs = *vsp;
  const bool act = (int)cr < ROWS && tid < 16;  // finalizing threads (ranks 0..7): row cr, dims (tid & 15) * 4 ..
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
  const int hqR = hp * 8 + R;
  uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t loc = 0;
  if constexpr (COV == 7) {  // ft-attn-d1s COPY-FIRST 7: the head's two loads as one predicated load, no divergent block ahead of the copies
    const bool isq = tid < 64, isk = !isq && last && tid < 96;
    const int lt = (tid - 64) & 15, kv = lt >> 3;
    const int64_t xo = (int64_t)b * QROW + (isq ? (hp * 8 + (tid >> 3)) * 64 + (tid & 7) * 8 : (HQ + kv * HKV + hp) * 64 + (lt & 7) * 8);
    if (isq || isk) xraw = *(const uint4*)(qkv + xo);
    if (isk) loc = cache_loc[b];
  } else {
  if (tid < 64) {  // query row tid >> 3 (= query head of KV head hp), dims (tid & 7) * 8 ..
    const int Rq = tid >> 3;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (hp * 8 + Rq) * 64 + (tid & 7) * 8);
  } else if (last && tid < 96) {  // new key (kv 0) / value (kv 1) of head hp, dims part * 8 (lanes 16.. repeat 0..15)
    const int lt = (tid - 64) & 15, kv = lt >> 3;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (HQ + kv * HKV + hp) * 64 + (lt & 7) * 8);
    loc = cache_loc[b];
  }
  }
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)b * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  const int start = window > 0 ? max(0, seq - window + 1) + s * chunk : st_g;
  const int n = max(0, min(start + chunk, seq) - start);
  // --- this warp's sub-tiles u = warp, warp + NW, ... of the split's ceil(n / 16) through its ST-stage ring
  const int nsub = (n + SUB - 1) / SUB;
  const int nw = warp < nsub ? (nsub - warp + NW - 1) / NW : 0;
  const int ch = lane & 3;
  uint8_t* wring = ring + warp * ST * STAGE;
  auto issue_rows = [&](int i, const int (&r)[4]) {  // sub-tile i's K and V rows of head hp (r: this lane's 4 cache rows)
    uint8_t* st = wring + (i % ST) * STAGE;
    const int u = warp + i * NW;
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // 4 tokens x (4 K + 4 V chunks of head hp) per instruction
      const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
      const bool ok = u * SUB + tok < n;  // padded rows: zero fill (src-size 0) from cache row 0, never an unused entry
      cp16(su32(st + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 64 + ch * 16,
           ok ? 16 : 0);
    }
  };
  // Host admits only chunk <= NW * SUB; r0 covers every cached tile this warp can consume.
  const int n_g = max(0, min(st_g + chunk, span - 1) - st_g);  // ft-attn-d1s COPY-FIRST: n under the guess seq = span - 1
  if constexpr (COV == 6 || COV == 7) {  // ft-attn-d1s COPY-FIRST: the first copies leave on the guessed span alone (no seq_lens wait, no
    // seq-dependent branch ahead of them; zero fill past n_g); the guess is verified before the tile loop
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // = issue_rows(0, r0) with n_g for n
      const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
      const bool ok = warp * SUB + tok < n_g;
      cp16(su32(wring + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r0[k] : 0) * KVROW + hp * 64 + ch * 16,
           ok ? 16 : 0);
    }
    cp_commit();
  } else {
  if (start != st_g) {
    const int dl = st_g - start;
    bool moved = false;
    if constexpr (!P1) {  // arch2 PG64: the true start 1..page-1 tokens before the guess: rows from the guess's entries
      if ((page & (page - 1)) == 0 && dl > 0 && dl < page) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = warp * SUB + 4 * k + (lane >> 3);
          const int off = (st_g + j) & (page - 1);
          r0[k] = j < n ? (off >= dl ? r0[k] - dl : rb[k] + page - dl) : 0;
        }
        moved = true;
      }
    }
    if (!moved) {
      if constexpr (COV == 2) {  // COLD-OUT-ALL: the reload out of line
        DhsRows rs;
        dechs_cold_rows<NT, P1>(&rs, pt, prow, page, start, n, warp, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) r0[k] = rs.r[k];
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int j = warp * SUB + 4 * k + (lane >> 3);
          r0[k] = j < n ? PtRows<NT, P1, true>::row(pt, prow, page, start + j) : 0;
        }
      }
    }
  }
  if (nw > 0) issue_rows(0, r0);
  cp_commit();
  }
  if (tid == 0 && n > 0) TRV(1, r0[0]);
  TR(2);  // First cached copies issued; this specialization has no shared row-list barrier.
#pragma unroll 1
  for (int i = 1; i < ST; ++i) cp_commit();

  // --- while the rows load: queries -> RMSNorm (+ RoPE) -> E4M3 (head hp); the new key/value -> cache
  const float pos = (float)seq;  // the new token's position
  if (tid < 64 || (last && tid < 96)) {  // one code path (compact): queries, then the new key / value (warp 2, whole)
    const bool isq = tid < 64;
    const int part = tid & 7, kv = isq ? 0 : (tid >> 3) & 1;
    float x[8], y[8];
    bf16x8(xraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = x[i];
    rms8(y, isq ? 1.f : 1.f / ks);  // every lane of the warp shuffles; values keep x
    if (kv) {
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = x[i] * (1.f / vs);
    }
    if (ROPE) rope8_shfl(y, part, pos, log2_theta, lane, !kv);  // fresh-attn ROPE-DEDUPE B: whole warps of one token (q 0-1, K / V 2)
    const uint2 pk = pack8_e4m3(y);
    if (isq) {
      *(uint2*)(qs + swz(tid >> 3, part >> 1) + (part & 1) * 8) = pk;
    } else {
      *(uint2*)((kv ? vc : kc) + loc * KVROW + hp * 64 + part * 8) = pk;
      *(uint2*)(nt + kv * 16 * 64 + hs_sk64(0, part >> 1) + (part & 1) * 8) = pk;
    }
  } else if (last && tid < 96 + 30) {  // the rest of the new-token sub-tile (rows 1..15 of K and V) is zero
    const int lt = tid - 96, kv = lt / 15, r = 1 + lt % 15;
#pragma unroll
    for (int c = 0; c < 4; ++c) *(uint4*)(nt + kv * 16 * 64 + r * 64 + c * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  TR(3);
  if (tid == NT - 1) {  // the cluster mbarrier: its init fence costs ~0.5 us, so it runs while the rows load
    mbar_init(bar_a, 1);
    mbar_expect_tx(bar_a, (int)cr < ROWS ? C * RPC * (64 + 2) * 4 : 0);  // ranks 8.. own no row
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_arrive_relaxed();
  uint32_t qb[2][4];  // the E4M3 queries as FP16 B fragments of K.Q^T: k-step ks, {lo b0, lo b1, hi b0, hi b1}
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int Rq = lane >> 2, qo = 4 * (lane & 3);
    f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks) + qo), qb[ks][0], qb[ks][2]);
    f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks + 1) + qo), qb[ks][1], qb[ks][3]);
  }
  if constexpr (WSYNC == 2) __syncthreads();  // arch (mk_wml3.py, Codex #1069's form): retire every warp's qs reads
  const float scale = scale_base * ks;
  float sg[4];  // sigmoid(gate) of this thread's 4 output dims (finalizing threads)
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
    asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));  // computed here, not sunk (box 8)
  }
  uint2* optr = (uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0);
  asm volatile("" : "+l"(optr));
  float acc[4][4];
#pragma unroll
  for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;
  float m[2] = {DH_M0, DH_M0}, l[4] = {0.f, 0.f, 0.f, 0.f};  // fixed reference (box 8)
  cluster_wait();  // every CTA's mbarrier is initialized (all arrived after their prologue, before any row lands)
  // the new token: in the free row n % 16 of the split's last sub-tile, else its own tile (iteration nw) on the least
  // busy warp; one dec_tile site for all (compact code)
  const bool fold = last && (n & 15) != 0;
  const int ilast = fold && warp == (nsub - 1) % NW ? (nsub - 1) / NW : -1;
  const int nit = nw + (last && !fold && warp == nsub % NW ? 1 : 0);
  if constexpr (COV == 6 || COV == 7) {  // ft-attn-d1s COPY-FIRST: a missed guess drains and reissues out of line (waits for its own copies)
    if (start != st_g || n != n_g) dechs_cold_reissue<NT, P1>(wring, kc, vc, pt, prow, page, start, n, warp, lane, hp, KVROW);
  }
  bool fired = false;  // COLD-OUT: P at the fixed reference DH_M0, the vote off the chain (SPEC-VOTE)
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    cp_wait<ST - 1>();
    __syncwarp();
    uint8_t* st = i < nw ? wring + (i % ST) * STAGE : nt;
    int valid = i < nw ? n - (warp + i * NW) * SUB : 1;
    if (i == ilast) {
      if (lane < 8) {
        const int kv = lane >> 2, c = lane & 3;
        *(uint4*)(st + kv * 16 * 64 + hs_sk64(n & 15, c)) = *(const uint4*)(nt + kv * 16 * 64 + hs_sk64(0, c));
      }
      __syncwarp();
      valid += 1;
    }
    if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
    fired |= dechs_tile_sv(st, valid, qb, scale, l, acc, lane);  // ft-attn-tile SPEC-VOTE fast tile
    if (i == 0) TR(5);
    __syncwarp();
    cp_commit();
  }
  if (fired) {  // a vote fired (never on judged data): the bank's tiles + FRSUM, out of line
    DhsCold cs;
    DhsQb qv;
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 4; ++e) qv.q[t][e] = qb[t][e];
    dechs_cold_rerun<NW, ST, STAGE, SUB>(&cs, wring, nt, nw, nit, n, warp, ilast, qv, scale, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[j][e] = cs.acc[j][e];
    m[0] = cs.m[0], m[1] = cs.m[1];
#pragma unroll
    for (int e = 0; e < 4; ++e) l[e] = cs.l[e];
  }
  // l: lanes g == 0 already hold the row sums from the P.V MMA (box 8, mk_dechs_lmma.py)
  TR(6);
  cp_wait<0>();
  if (FB_KO & 2) {  // timing only: skip every merge, write this warp's raw sums
    if (warp == 0 && act)
      *(uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0) = make_uint2(__float_as_uint(acc[0][0] + l[0] + m[0]), 0u);
    return;
  }
  // no ring-free barrier (box 8): each warp's O partial goes to its own ring slot, (m, l) to the query area
  TR(7);
  if constexpr (WSYNC == 1) __syncthreads();  // arch (mk_wml.py): every warp's qs reads are done before (m, l) overwrite them

  // --- warp partials: O[query head qr][dims 4c .. 4c + 3] at float4 slot qr * 16 + (c ^ hs_swq(qr)) (stores and the
  // merge's loads both hit 8 distinct 16-B bank groups per 8-lane phase), then (m, l) per query head
  // arch2 B1S FRSUM (Argon R2-3): each warp partial at the fixed reference DH_M0. A row whose max passed it (a rescale fired)
  // is scaled by 2^(m - DH_M0) here, so the CTA and owner merges are plain FP32 sums; post-norm keys and queries keep
  // m - DH_M0 <= ~5 (no overflow), and with no rescale every sum is bitwise the max-tree merge's (ex2(0) = 1).
  // COLD-OUT: FRSUM runs inside dechs_cold_rerun (no vote fired: m == DH_M0 exactly, the check is a no-op)
  {
    const int g = lane >> 2, q = lane & 3;
    float* w = (float*)(ring + warp * ST * STAGE);
    float* wml = WSYNC == 3 ? wml_ring<NW, ST, STAGE>(ring, warp) : (float*)qs + warp * 16;  // arch (mk_wml3.py)
#pragma unroll
    for (int e = 0; e < 2; ++e)
#pragma unroll
      for (int hf = 0; hf < 2; ++hf) {
        const int qr = 2 * q + e, c = 2 * g + hf;
        *(float4*)(w + qr * 64 + ((c ^ hs_swq(qr)) << 2)) =
            make_float4(acc[0][e + 2 * hf], acc[1][e + 2 * hf], acc[2][e + 2 * hf], acc[3][e + 2 * hf]);
      }
    if (g == 0) {
      *(float2*)(wml + (2 * q) * 2) = make_float2(m[0], l[0]);
      *(float2*)(wml + (2 * q + 1) * 2) = make_float2(m[1], l[1]);
    }
  }
  __syncthreads();
  TR(8);
  // --- CTA partial of row Rm (16 threads per row, 4 dims each) -> the owning CTA's (rank Rm) slot [cr]
  if (tid < ROWS * 16) {
    const int Rm = tid >> 4, dm = (tid & 15) * 4;
    const int fo = Rm * 64 + (((dm >> 2) ^ hs_swq(Rm)) << 2);
    float lw[NW];
    float4 vw[NW];  // every load in one round (box 8)
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      lw[w] = ((WSYNC == 3 ? (const float*)wml_ring<NW, ST, STAGE>(ring, w) : (const float*)qs + w * 16) + Rm * 2)[1];
      vw[w] = *(const float4*)((const float*)(ring + w * ST * STAGE) + fo);
    }
    const float mx = DH_M0;  // arch2 B1S FRSUM: every warp partial is at the fixed reference
    float Ls = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      Ls += lw[w];
      o.x += vw[w].x, o.y += vw[w].y, o.z += vw[w].z, o.w += vw[w].w;
    }
    const uint32_t dst_rank = Rm / RPC;
    const uint32_t slot = su32(slots + ((int)cr * RPC + Rm % RPC) * PART);
    const uint32_t rbar = mapa(bar_a, dst_rank);
    st_async4(mapa(slot + dm * 4, dst_rank), o, rbar);
    if (dm == 0) st_async2(mapa(slot + 64 * 4, dst_rank), mx, Ls, rbar);
  }
  TR(9);
  if (!act) return;  // ft-attn-d1s OWN-WAIT (mk_dlot.py): only the finalizing lanes wait for the owner bytes; the rest exit
  mbar_wait_cluster(bar_a, 0);
  TR(10);

  // --- this CTA's RPC rows: merge the C partials; NCL == 1: epilogue; else workspace + ticket
  const int rr = tid >> 4;
  const unsigned hmask = RPC * 16 >= 32 ? 0xffffffffu : 0x0000ffffu;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  float mx = NEG_INF, Ls = 0.f;
  if (act) {
    float lc[C];
    float4 vc[C];  // every load in one round (box 8)
#pragma unroll
    for (int c = 0; c < C; ++c) {
      lc[c] = slots[(c * RPC + rr) * PART + 65];
      vc[c] = *(const float4*)(slots + (c * RPC + rr) * PART + d0);
    }
    mx = DH_M0;  // arch2 B1S FRSUM: every CTA partial is at the fixed reference
#pragma unroll
    for (int c = 0; c < C; ++c) {
      Ls += lc[c];
      o.x += vc[c].x, o.y += vc[c].y, o.z += vc[c].z, o.w += vc[c].w;
    }
  }
  TR(11);
  bool fin = true;
  if (MULTI && !(FB_KO & 8)) {
    const int64_t wrow = ((int64_t)(b * npairs + hp) * ROWS + R) * NCL;
    if (act) {
      float* p = ws + (wrow + kcl) * PART;
      *(float4*)(p + d0) = o;
      if (d0 == 0) *(float2*)(p + 64) = make_float2(mx, Ls);
    }
    __syncthreads();
    if (tid == 0) {  // release this CTA's partial (bar.sync makes it cumulative), acquire the others' on the last
      int* c = cnt + (b * npairs + hp) * C + cr;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      sflag[0] = old == NCL - 1;
      if (old == NCL - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    __syncthreads();
    fin = sflag[0] != 0;
    if (fin && act) {  // the NCL cluster partials of this row, 16 at a time with every load in flight
      mx = NEG_INF;
      Ls = 0.f;
      o = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k0 = 0; k0 < NCL; k0 += 16) {
        float2 ml[16];
        float4 v[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float* p = ws + (wrow + min(k0 + k, NCL - 1)) * PART;
          ml[k] = __ldcg((const float2*)(p + 64));
          v[k] = __ldcg((const float4*)(p + d0));
        }
#pragma unroll
        for (int k = 0; k < 16; ++k)
          if (k0 + k >= NCL) ml[k].x = NEG_INF, ml[k].y = 0.f;
        float mn = mx;
#pragma unroll
        for (int k = 0; k < 16; ++k) mn = fmaxf(mn, ml[k].x);
        const float mu = mn == NEG_INF ? 0.f : mn, a = ex2(mx - mu);
        Ls *= a, o.x *= a, o.y *= a, o.z *= a, o.w *= a;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float f = ex2(ml[k].x - mu);
          Ls += ml[k].y * f;
          o.x += v[k].x * f, o.y += v[k].y * f, o.z += v[k].z * f, o.w += v[k].w * f;
        }
        mx = mn;
      }
    }
  }
  TR(12);
  if (fin && act) {
    // RMS statistic before the 1/l scale, so the shuffles overlap the reciprocal (box 8, mk_dechs_pss.py). O and l carry
    // the softmax reference (a fixed one can sit ~120 binades above a row's max), so square o * 2^-e(l), not o.
    const int le = __float_as_int(Ls) & 0x7f800000;  // l = 1.x * 2^e: exponent bits
    const float r = __int_as_float(0x7f000000 - le), pe = __int_as_float(le);  // 2^-e, 2^e (exact)
    float ss = (o.x * r) * (o.x * r) + (o.y * r) * (o.y * r) + (o.z * r) * (o.z * r) + (o.w * r) * (o.w * r);
    const float sc = __fdividef(vs, Ls);
    {  // ft-attn-d1s RMS-SMEM (mk_dlot.py): the butterfly's own tree from one shared-memory round (same pairs: bitwise)
      float* sq = (float*)qs;  // free: the prep barrier, the tile loop and the partial barrier all passed before any owner byte
      sq[tid] = ss;
      __syncwarp(hmask);
      const float4 h0 = *(const float4*)sq, h1 = *(const float4*)(sq + 4), h2 = *(const float4*)(sq + 8), h3 = *(const float4*)(sq + 12);
      ss = (((h0.x + h0.y) + (h0.z + h0.w)) + ((h1.x + h1.y) + (h1.z + h1.w))) +
           (((h2.x + h2.y) + (h2.z + h2.w)) + ((h3.x + h3.y) + (h3.z + h3.w)));
    }
    o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
    {  // arch2 FAST-PACK: two cvt.rn.bf16x2.f32 (bitwise the four f2bf round trips)
      const uint32_t o01 = bf2pack(o.x, o.y), o23 = bf2pack(o.z, o.w);
      o.x = __uint_as_float(o01 << 16), o.y = __uint_as_float(o01 & 0xffff0000u);
      o.z = __uint_as_float(o23 << 16), o.w = __uint_as_float(o23 & 0xffff0000u);
    }  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    const float t = sc * pe;  // vs / (l 2^-e): in (vs / 2, vs]
    const float inv = rsqrtf(ss * (t * t) * (1.f / 64.f) + 1e-5f);
    const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
    *optr =
        make_uint2(bf2pack(y0, y1), bf2pack(y2, y3));  // arch2 FAST-PACK
  }
  // no final cluster barrier (box 8): owners read only after all their bytes landed; non-owners' shared memory is never accessed
  TR(13);
  TRC(31);
}


// ---- box 7 dechs2: B = 1 sliding verify as per-token-pair decodes (see mk_dechs2.py) ----
template <int NW, int ST, int C, bool P1, bool ROPE>
__global__ void __launch_bounds__(NW * 32, 1) dechs2(FB_ARGS) {
  constexpr int NT = NW * 32, L = 8, ROWS = 16, RPC = 2, OWN = ROWS / RPC, SUB = 16, STAGE = SUB * 128;
  constexpr int RING = NW * ST * STAGE;  // the ring; after the loop each warp's slot holds its O partial [16][64] floats
  static_assert(C >= OWN && (NW == 8 || NW == 16) && ST * STAGE >= ROWS * 64 * 4, "layout: owners 0..7 x 2 rows");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;                                        // NW warps x ST stages x (K, V) [16][64 B] (one head)
  uint8_t* qs = smem + RING;                                   // E4M3 queries rows 0..15 (token t * 8 + head), swizzled
  uint8_t* nt = qs + 16 * 128;                                 // the new tokens' sub-tile (K, V rows [16][64 B])
  float* slots = (float*)(nt + STAGE);                         // cluster partials received: [C][RPC][PART]
  uint64_t* bar = (uint64_t*)(slots + C * RPC * PART);
  int* idx = (int*)(bar + 2);                                  // the split's cache rows
  float* wml = (float*)(idx + maxchunk);                       // warp partials' (m, l): [NW][16][2]

  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = (int)blockIdx.z % HKV, tp = (int)blockIdx.z / HKV;
  const int j0 = 2 * tp, j1 = j0 + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t cr = cluster_rank();
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  const uint32_t bar_a = su32(bar);
  TR(0);

  // --- the split's page-table rows of token j0's window (guess: a batch-1 page table ends at the block's last token)
  const int seq = seq_lens[b];
  const int span = pts * page;
  const int64_t prow = (int64_t)b * pts;
  const int st_g = max(0, span - L - window + 1 + j0) + s * chunk;
  PtRows<NT, P1> rows;
  rows.load(pt, prow, page, st_g, max(0, min(chunk, span - st_g)), tid);
  int r0[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = warp * SUB + 4 * k + (lane >> 3);
    r0[k] = j < chunk && st_g + j < span ? PtRows<NT, P1>::row(pt, prow, page, st_g + j) : 0;
  }
  // --- loads that need nothing: scales, the gate rows this CTA may finalize, queries, the new K / V
  const float ks = *ksp, vs = *vsp;
  const bool act = (int)cr < OWN && tid < RPC * 16;  // finalizing threads (ranks 0..7): rows 2 cr, 2 cr + 1
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4, jR = j0 + (R >> 3), hqR = hp * 8 + (R & 7);
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)(b * L + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t loc = 0;
  if (tid < 128) {  // query row tid >> 3 = token (tid >> 6) x 8 + query head, dims (tid & 7) * 8 ..
    xraw = *(const uint4*)(qkv + (int64_t)(b * L + j0 + (tid >> 6)) * QROW + (hp * 8 + ((tid >> 3) & 7)) * 64 + (tid & 7) * 8);
  } else if (last && tid < 256) {  // new token ni's key (kv 0) / value (kv 1) of head hp, dims part * 8 (16 lanes per token)
    const int lt = tid - 128, ni = lt >> 4, kv = (lt >> 3) & 1;
    if (ni <= j1) xraw = *(const uint4*)(qkv + (int64_t)(b * L + ni) * QROW + (HQ + kv * HKV + hp) * 64 + (lt & 7) * 8);
    loc = cache_loc[b * L + ni];
  }
  const int lo0 = max(0, seq + j0 - window + 1), lo1 = max(0, seq + j1 - window + 1);
  const int start = lo0 + s * chunk;
  const int n = max(0, min(start + chunk, seq) - start);
  const int nsub = (n + SUB - 1) / SUB;
  const int nw = warp < nsub ? (nsub - warp + NW - 1) / NW : 0;
  const int ch = lane & 3;
  uint8_t* wring = ring + warp * ST * STAGE;
  auto issue_rows = [&](int i, const int (&r)[4]) {  // sub-tile i's K and V rows of head hp (r: this lane's 4 cache rows)
    uint8_t* st = wring + (i % ST) * STAGE;
    const int u = warp + i * NW;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
      const bool ok = u * SUB + tok < n;
      cp16(su32(st + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 64 + ch * 16,
           ok ? 16 : 0);
    }
  };
  auto issue = [&](int i) {
    const int u = warp + i * NW;
    int r[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int j = u * SUB + 4 * k + (lane >> 3);
      r[k] = j < n ? idx[j] : 0;
    }
    issue_rows(i, r);
  };
  const bool direct = start == st_g;
  if (direct) {
    if (nw > 0) issue_rows(0, r0);
    cp_commit();
  }
  if (!direct) rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
  rows.store(pt, prow, page, idx, tid);
  if (tid == 0 && n > 0) TRV(1, idx[0]);
  __syncthreads();
  TR(2);
#pragma unroll 1
  for (int i = direct ? 1 : 0; i < ST; ++i) {
    if (i < nw) issue(i);
    cp_commit();
  }

  // --- queries (tokens j0, j1) -> RMSNorm + RoPE -> E4M3; new keys / values 0..j1 -> new-token tile (+ cache rows j0, j1)
  if (tid < 128 || (last && tid < 256)) {  // whole warps: queries on warps 0-3, the last split's new K / V on warps 4-7
    const bool isq = tid < 128;
    const int part = tid & 7, kv = isq ? 0 : (tid >> 3) & 1, ni = isq ? 0 : (tid - 128) >> 4;
    const float pq = (float)(seq + (isq ? j0 + (tid >> 6) : ni));  // token t sits at seq + t
    float x[8], y[8];
    bf16x8(xraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = x[i];
    rms8(y, isq ? 1.f : 1.f / ks);  // every lane of the warp shuffles; values keep x
    if (kv) {
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = x[i] * (1.f / vs);
    } else if (ROPE) {
      rope8(y, part, pq, log2_theta);
    }
    const uint2 pk = pack8_e4m3(y);
    if (isq) {
      *(uint2*)(qs + swz(tid >> 3, part >> 1) + (part & 1) * 8) = pk;
    } else {
      if (ni == j0 || ni == j1) *(uint2*)((kv ? vc : kc) + loc * KVROW + hp * 64 + part * 8) = pk;  // one writer per row
      *(uint2*)(nt + kv * 16 * 64 + hs_sk64(ni, part >> 1) + (part & 1) * 8) = ni <= j1 ? pk : make_uint2(0u, 0u);
      if (tid < 192) {  // rows 8..15 of the new-token K and V sub-tiles are zero (64 chunks of 16 B)
        const int e = tid - 128, kz = e >> 5, r = 8 + ((e >> 2) & 7), c = e & 3;
        *(uint4*)(nt + kz * 16 * 64 + r * 64 + c * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();
  TR(3);
  if (tid == NT - 1) {  // the cluster mbarrier: its init fence runs while the rows load
    mbar_init(bar_a, 1);
    mbar_expect_tx(bar_a, (int)cr < OWN ? C * RPC * (64 + 2) * 4 : 0);  // rank 8 owns no row
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_arrive_relaxed();
  uint32_t qb[2][2][4];  // token t: the E4M3 queries as FP16 B fragments of K.Q^T (k-step ks, {lo b0, lo b1, hi b0, hi b1})
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int ks2 = 0; ks2 < 2; ++ks2) {
      const int Rq = t * 8 + (lane >> 2), qo = 4 * (lane & 3);
      f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks2) + qo), qb[t][ks2][0], qb[t][ks2][2]);
      f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks2 + 1) + qo), qb[t][ks2][1], qb[t][ks2][3]);
    }
  const float scale = scale_base * ks;
  float sg[4];  // sigmoid(gate) of this thread's 4 output dims (finalizing threads)
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
    asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));
  }
  uint2* optr = (uint2*)(out + (int64_t)(b * L + jR) * HQ * 64 + hqR * 64 + d0);
  asm volatile("" : "+l"(optr));
  float acc[2][4][4];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[t][j][0] = acc[t][j][1] = acc[t][j][2] = acc[t][j][3] = 0.f;
  float m[2][2] = {{DH_M0, DH_M0}, {DH_M0, DH_M0}}, l[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  cluster_wait();  // every CTA's mbarrier is initialized
  // the new tokens 0..j1: their own tile (iteration nw) on the least busy warp of the last split
  const int nit = nw + (last && warp == nsub % NW ? 1 : 0);
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    cp_wait<ST - 1>();
    __syncwarp();
    const bool cached = i < nw;
    uint8_t* st = cached ? wring + (i % ST) * STAGE : nt;
    const int u = warp + i * NW;
    const int v0 = cached ? n - u * SUB : j0 + 1, v1 = cached ? n - u * SUB : j1 + 1;
    const int vlo1 = cached && s == 0 && u == 0 ? lo1 - lo0 : 0;  // token j1's window starts one key later
    if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
    dechs_tile2(st, v0, v1, vlo1, qb[0], qb[1], scale, m[0], l[0], acc[0], m[1], l[1], acc[1], lane);  // box 7
    if (i == 0) TR(5);
    __syncwarp();
    if (i + ST < nw) issue(i + ST);
    cp_commit();
  }
  TR(6);
  cp_wait<0>();
  TR(7);

  // --- warp partials: O of row t * 8 + qr at float4 slot (t * 8 + qr) * 16 + (c ^ hs_swq(qr)) of this warp's ring slot,
  // (m, l) per row in wml
  {
    const int g = lane >> 2, q = lane & 3;
    float* w = (float*)(ring + warp * ST * STAGE);
    float* wm = wml + warp * 32;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int qr = 2 * q + e, c = 2 * g + hf;
          *(float4*)(w + (t * 8 + qr) * 64 + ((c ^ hs_swq(qr)) << 2)) = make_float4(
              acc[t][0][e + 2 * hf], acc[t][1][e + 2 * hf], acc[t][2][e + 2 * hf], acc[t][3][e + 2 * hf]);
        }
      if (g == 0) {
        *(float2*)(wm + (t * 8 + 2 * q) * 2) = make_float2(m[t][0], l[t][0]);
        *(float2*)(wm + (t * 8 + 2 * q + 1) * 2) = make_float2(m[t][1], l[t][1]);
      }
    }
  }
  __syncthreads();
  TR(8);
  // --- CTA partial of row Rm (16 threads per row, 4 dims each) -> the owning CTA's (rank Rm / RPC) slot [cr][Rm % RPC]
  if (tid < ROWS * 16) {
    const int Rm = tid >> 4, dm = (tid & 15) * 4;
    const int fo = Rm * 64 + (((dm >> 2) ^ hs_swq(Rm & 7)) << 2);
    float mw[NW], lw[NW];
    float4 vw[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float2 ml = *(const float2*)(wml + w * 32 + Rm * 2);
      mw[w] = ml.x, lw[w] = ml.y;
      vw[w] = *(const float4*)((const float*)(ring + w * ST * STAGE) + fo);
    }
    const float mx = DhTree<NW>::mx(mw);
    const float mu = mx == NEG_INF ? 0.f : mx;
    float Ls = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float f = ex2(mw[w] - mu);
      Ls += lw[w] * f;
      o.x += vw[w].x * f, o.y += vw[w].y * f, o.z += vw[w].z * f, o.w += vw[w].w * f;
    }
    const uint32_t dst_rank = Rm / RPC;
    const uint32_t slot = su32(slots + ((int)cr * RPC + Rm % RPC) * PART);
    const uint32_t rbar = mapa(bar_a, dst_rank);
    st_async4(mapa(slot + dm * 4, dst_rank), o, rbar);
    if (dm == 0) st_async2(mapa(slot + 64 * 4, dst_rank), mx, Ls, rbar);
  }
  TR(9);
  mbar_wait_cluster(bar_a, 0);
  TR(10);

  // --- this CTA's RPC rows: merge the C partials, epilogue
  if (act) {
    const int rr = tid >> 4;
    float mc[C], lc[C];
    float4 vc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float2 ml = *(const float2*)(slots + (c * RPC + rr) * PART + 64);
      mc[c] = ml.x, lc[c] = ml.y;
      vc[c] = *(const float4*)(slots + (c * RPC + rr) * PART + d0);
    }
    float mx = mc[0];
#pragma unroll
    for (int c = 1; c < C; ++c) mx = fmaxf(mx, mc[c]);
    const float mu = mx == NEG_INF ? 0.f : mx;
    float Ls = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float f = ex2(mc[c] - mu);
      Ls += lc[c] * f;
      o.x += vc[c].x * f, o.y += vc[c].y * f, o.z += vc[c].z * f, o.w += vc[c].w * f;
    }
    TR(11);
    // RMS statistic before the 1/l scale (as dechs): square o * 2^-e(l), not o
    const int le = __float_as_int(Ls) & 0x7f800000;
    const float r = __int_as_float(0x7f000000 - le), pe = __int_as_float(le);
    float ss = (o.x * r) * (o.x * r) + (o.y * r) * (o.y * r) + (o.z * r) * (o.z * r) + (o.w * r) * (o.w * r);
    const float sc = __fdividef(vs, Ls);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
    o.x = bf2f(f2bf(o.x)), o.y = bf2f(f2bf(o.y)), o.z = bf2f(f2bf(o.z)), o.w = bf2f(f2bf(o.w));  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    const float t2 = sc * pe;
    const float inv = rsqrtf(ss * (t2 * t2) * (1.f / 64.f) + 1e-5f);
    const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
    *optr =
        make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
  }
  // no final cluster barrier (as dechs): owners read only after all their bytes landed
  TR(13);
}

// ---- lab decf (Claude proj-bigM agent): full-layer decode on every SM, FP32 red.add merge ----
DEV void red_add4(float* p, float4 v) {  // relaxed, gpu scope: the ticket's acq_rel orders them
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
               : "memory");
}
DEV void red_add1(float* p, float v) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" ::"l"(p), "f"(v) : "memory"); }
template <int NW, int ST, bool P1, bool ROPE>
__global__ void __launch_bounds__(NW * 32, 1) decf(FB_ARGS) {
  constexpr int C = 1;  // lab decf: no cluster; ws = the FP32 row accumulators, cnt = their arrival counters
  constexpr int NT = NW * 32, ROWS = 16, RPC = ROWS / C, SUB = 16, STAGE = SUB * 256;
  constexpr int WPART = 32 * 32 + ROWS * 2;  // floats per warp partial: 32 lanes x 8 float4, then (m, l) per row
  constexpr int RING = (NW * ST * STAGE > NW * WPART * 4) ? NW * ST * STAGE : NW * WPART * 4;
  static_assert(ROWS % C == 0 && NW >= 8 && NT >= ROWS * 16, "layout");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;                                        // NW warps x ST stages x (K, V) [16][128 B]
  uint8_t* qs = smem + RING;                                   // E4M3 queries [16][128 B], block-diagonal, swizzled
  uint8_t* nt = qs + 16 * 128;                                 // the new token's sub-tile (K, V rows; rest zero)
  float* slots = (float*)(nt + STAGE);                         // cluster partials received: [C][RPC][PART]
  uint64_t* bar = (uint64_t*)(slots + C * RPC * PART);
  int* sflag = (int*)(bar + 1);
  int* idx = sflag + 2;                                        // the split's cache rows
  float* wp = (float*)ring;                                    // after the loop: warp partials [NW][WPART]

  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t cr = cluster_rank();
  const int NCL = NS / C, kcl = s / C;
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  const uint32_t bar_a = su32(bar);
  TR(0);
  TRC(30);

  // --- first the split's page-table rows (full layers start at s * chunk without waiting for seq_len; sliding
  // layers guess seq_len = page-table span - 1, as a batch-1 page table ends at its request, and reload if wrong)
  const int seq = seq_lens[b];
  const int span = pts * page;
  const int64_t prow = (int64_t)b * pts;
  const int st_g = (window > 0 ? max(0, span - window) : 0) + s * chunk;
  PtRows<NT, P1, true> rows;
  rows.load(pt, prow, page, st_g, max(0, min(chunk, span - st_g)), tid);
  // this lane's rows of the warp's first sub-tile (u = warp: tokens 16 u + 2 k + (lane >> 4)) straight from the page
  // table, so that tile's copies leave as soon as the rows and seq_len land (no shared row list, no CTA barrier)
  int r0[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int j = warp * SUB + 2 * k + (lane >> 4);
    r0[k] = j < chunk && st_g + j < span ? PtRows<NT, P1, true>::row(pt, prow, page, st_g + j) : 0;
  }
  // --- loads that need nothing: scales, the gate rows this CTA may finalize, queries, the new K/V
  const float ks = *ksp, vs = *vsp;
  const bool act = tid < RPC * 16;  // finalizing threads: row cr * RPC + (tid >> 4), dims (tid & 15) * 4 ..
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
  const int hqR = (hp * 2 + (R >> 3)) * 8 + (R & 7);
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)b * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t loc = 0;
  if (tid < 128) {  // query row tid >> 3 (= h * 8 + query head), dims (tid & 7) * 8 ..
    const int Rq = tid >> 3;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + ((hp * 2 + (Rq >> 3)) * 8 + (Rq & 7)) * 64 + (tid & 7) * 8);
  } else if (last && tid < 160) {  // new key (kv 0) / value (kv 1) of head h, dims part * 8 ..
    const int lt = tid - 128, kv = (lt >> 3) & 1, h = lt >> 4;
    xraw = *(const uint4*)(qkv + (int64_t)b * QROW + (HQ + kv * HKV + hp * 2 + h) * 64 + (lt & 7) * 8);
    loc = cache_loc[b];
  }
  const int start = window > 0 ? max(0, seq - window + 1) + s * chunk : st_g;
  const int n = max(0, min(start + chunk, seq) - start);
  // --- this warp's sub-tiles u = warp, warp + NW, ... of the split's ceil(n / 16) through its ST-stage ring
  const int nsub = (n + SUB - 1) / SUB;
  const int nw = warp < nsub ? (nsub - warp + NW - 1) / NW : 0;
  const int ch = lane & 7;
  uint8_t* wring = ring + warp * ST * STAGE;
  auto issue_rows = [&](int i, const int (&r)[8]) {  // sub-tile i's K and V rows (r: this lane's 8 cache rows)
    uint8_t* st = wring + (i % ST) * STAGE;
    const int u = warp + i * NW;
#pragma unroll
    for (int k = 0; k < 8; ++k) {  // 2 tokens x (8 K + 8 V chunks) per instruction
      const int tok = 2 * k + (lane >> 4), part = (lane >> 3) & 1;
      const bool ok = u * SUB + tok < n;  // padded rows: zero fill (src-size 0) from cache row 0, never an unused entry
      cp16(su32(st + part * 16 * 128 + swz(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 128 + ch * 16,
           ok ? 16 : 0);
    }
  };
  auto issue = [&](int i) {  // from the shared row list: all 8 rows first, then the copies (no load between copies)
    const int u = warp + i * NW;
    int r[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const int j = u * SUB + 2 * k + (lane >> 4);
      r[k] = j < n ? idx[j] : 0;
    }
    issue_rows(i, r);
  };
  const bool direct = start == st_g;  // the guessed window start held (always on full layers): tile 0 from r0
  if (direct) {
    if (nw > 0) issue_rows(0, r0);
    cp_commit();
  }
  if (!direct) rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
  rows.store(pt, prow, page, idx, tid);
  if (tid == 0 && n > 0) TRV(1, idx[0]);
  __syncthreads();
  TR(2);
#pragma unroll 1
  for (int i = direct ? 1 : 0; i < ST; ++i) {
    if (i < nw) issue(i);
    cp_commit();
  }

  // --- while the rows load: queries -> RMSNorm (+ RoPE) -> E4M3 (block-diagonal); the new key/value -> cache
  const float pos = (float)seq;  // the new token's position
  if (tid < 128 || (last && tid < 160)) {  // one code path (compact): queries, then the new key / value (warp 4)
    const bool isq = tid < 128;
    const int part = tid & 7, kv = isq ? 0 : (tid >> 3) & 1, h = isq ? tid >> 6 : (tid >> 4) & 1;
    float x[8], y[8];
    bf16x8(xraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = x[i];
    rms8(y, isq ? 1.f : 1.f / ks);  // every lane of the warp shuffles; values keep x
    if (kv) {
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = x[i] * (1.f / vs);
    } else if (ROPE) {
      rope8(y, part, pos, log2_theta);
    }
    const uint2 pk = pack8_e4m3(y);
    const int own = h * 64 + part * 8;
    if (isq) {
      const int Rq = tid >> 3, other = (1 - h) * 64 + part * 8;
      *(uint2*)(qs + swz(Rq, own >> 4) + (own & 15)) = pk;
      *(uint2*)(qs + swz(Rq, other >> 4) + (other & 15)) = make_uint2(0u, 0u);
    } else {
      *(uint2*)((kv ? vc : kc) + loc * KVROW + hp * 128 + own) = pk;
      *(uint2*)(nt + kv * 16 * 128 + swz(0, own >> 4) + (own & 15)) = pk;
    }
  } else if (last && tid < 160 + 30) {  // the rest of the new-token sub-tile (rows 1..15 of K and V) is zero
    const int lt = tid - 160, kv = lt / 15, r = 1 + lt % 15;
#pragma unroll
    for (int c = 0; c < 8; ++c) *(uint4*)(nt + kv * 16 * 128 + r * 128 + c * 16) = make_uint4(0u, 0u, 0u, 0u);
  }
  __syncthreads();
  TR(3);
  uint32_t qh[4][8];  // the E4M3 query fragments as FP16 (lo halves 0..3, hi halves 4..7)
#pragma unroll
  for (int k2 = 0; k2 < 4; ++k2) {
    uint32_t a[4];
    ldsm4(su32(qs + swz((lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4))), a[0], a[1], a[2], a[3]);
#pragma unroll
    for (int r = 0; r < 4; ++r) f8x4_f16(a[r], qh[k2][r], qh[k2][4 + r]);
  }
  const float scale = scale_base * ks;
  float sg[4];  // sigmoid(gate) of this thread's 4 output dims (finalizing threads)
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
    asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));  // computed here, not sunk (box 8)
  }
  uint2* optr = (uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0);
  asm volatile("" : "+l"(optr));
  float acc[2][4][4];
#pragma unroll
  for (int h = 0; h < 2; ++h)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[h][j][0] = acc[h][j][1] = acc[h][j][2] = acc[h][j][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  // the new token: in the free row n % 16 of the split's last sub-tile, else its own tile (iteration nw) on the least
  // busy warp; one dec_tile site for all (compact code)
  const bool fold = last && (n & 15) != 0;
  const int ilast = fold && warp == (nsub - 1) % NW ? (nsub - 1) / NW : -1;
  const int nit = nw + (last && !fold && warp == nsub % NW ? 1 : 0);
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    cp_wait<ST - 1>();
    __syncwarp();
    uint8_t* st = i < nw ? wring + (i % ST) * STAGE : nt;
    int valid = i < nw ? n - (warp + i * NW) * SUB : 1;
    if (i == ilast) {
      if (lane < 16) {
        const int kv = lane >> 3, c = lane & 7;
        *(uint4*)(st + kv * 16 * 128 + swz(n & 15, c)) = *(const uint4*)(nt + kv * 16 * 128 + swz(0, c));
      }
      __syncwarp();
      valid += 1;
    }
    if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
    if (FB_KO & 1)
      acc[0][0][0] += __int_as_float(*(const int*)(st + lane * 4 + 2048)) * valid;
    else
      dec_tile(st, valid, qh, scale, m, l, acc, lane);
    if (i == 0) TR(5);
    __syncwarp();
    if (i + ST < nw) issue(i + ST);
    cp_commit();
  }
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  TR(6);
  cp_wait<0>();
  if (FB_KO & 2) {  // timing only: skip every merge, write this warp's raw sums
    if (warp == 0 && act)
      *(uint2*)(out + (int64_t)b * HQ * 64 + hqR * 64 + d0) = make_uint2(__float_as_uint(acc[0][0][0] + l[0] + m[0]), 0u);
    return;
  }
  // no ring-free barrier (box 8): each warp's partial goes to its own ring area
  static_assert(ST * STAGE >= WPART * 4, "warp partial fits the warp's ring");
  TR(7);

  // --- warp partials, fragment-native: lane L's float4 k = (head h, row parity e, dim half) at slot
  // k ^ (L & 7) ^ ((L >> 3) << 1): the merge's 8-lane phases then hit 8 distinct 16-B bank groups
  {
    const int g = lane >> 2, q = lane & 3;
    float* w = (float*)(ring + warp * ST * STAGE);
#pragma unroll
    for (int h = 0; h < 2; ++h)
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int k = h * 4 + e * 2 + hf, ee = e + 2 * hf;
          *(float4*)(w + lane * 32 + ((k ^ (lane & 7) ^ ((lane >> 3) << 1)) << 2)) =
              make_float4(acc[h][0][ee], acc[h][1][ee], acc[h][2][ee], acc[h][3][ee]);
        }
    if (q == 0) {
      *(float2*)(w + 1024 + g * 2) = make_float2(m[0], l[0]);
      *(float2*)(w + 1024 + (8 + g) * 2) = make_float2(m[1], l[1]);
    }
  }
  __syncthreads();
  TR(8);
  // --- CTA partial of row Rm (16 threads per row, 4 dims each) -> the owning CTA's slot [cr][Rm % RPC]
  {
    const int Rm = tid >> 4, dm = (tid & 15) * 4;
    const int hh = Rm >> 3, qh = Rm & 7, L = (dm >> 3) * 4 + (qh >> 1);
    const int k = hh * 4 + (qh & 1) * 2 + ((dm >> 2) & 1), fo = L * 32 + ((k ^ (L & 7) ^ ((L >> 3) << 1)) << 2);
    float mw[NW], lw[NW];
    float4 vw[NW];  // every load in one round (box 8)
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float2 ml = *(const float2*)((const float*)(ring + w * ST * STAGE) + 1024 + Rm * 2);
      mw[w] = ml.x, lw[w] = ml.y;
      vw[w] = *(const float4*)((const float*)(ring + w * ST * STAGE) + fo);
    }
    const float mx = DhTree<NW>::mx(mw);
    const float mu = mx == NEG_INF ? 0.f : mx;
    float Ls = 0.f;
    float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float f = ex2(mw[w] - mu);
      Ls += lw[w] * f;
      o.x += vw[w].x * f, o.y += vw[w].y * f, o.z += vw[w].z * f, o.w += vw[w].w * f;
    }
    if (mx != NEG_INF) {  // this CTA's row at the fixed reference 0 (log2 units), added into the request's accumulator
      const float f = ex2(mx);
      float* pa = ws + (s % 3) * (1 << 16) + ((int64_t)(b * npairs + hp) * ROWS + Rm) * PART;  // copy s % 3 (box 8)
      red_add4(pa + dm, make_float4(o.x * f, o.y * f, o.z * f, o.w * f));
      if (dm == 0) red_add1(pa + 64, Ls * f);
    }
  }
  TR(9);

  // --- the last CTA to arrive finalizes every row: acc holds the sum of all CTAs' rows at reference 0
  const unsigned hmask = 0xffffffffu;
  __syncthreads();  // this CTA's adds are issued; bar.sync makes thread 0's release cumulative
  if (tid == 0) {
    int* c = cnt + b * npairs + hp;
    int old;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
    sflag[0] = old == NS - 1;
    if (old == NS - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
  }
  __syncthreads();
  TR(11);
  const bool fin = sflag[0] != 0;
  float* pa = ws + ((int64_t)(b * npairs + hp) * ROWS + R) * PART;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
  float Ls = 1.f;
  if (fin) {  // the 3 accumulator copies (box 8, mk_decf_cp.py): every load in one round, summed in copy order
    float4 oc[3];
    float lc[3];
#pragma unroll
    for (int c = 0; c < 3; ++c) oc[c] = __ldcg((const float4*)(pa + c * (1 << 16) + d0)), lc[c] = __ldcg(pa + c * (1 << 16) + 64);
    o = oc[0];
    Ls = lc[0];
#pragma unroll
    for (int c = 1; c < 3; ++c) o.x += oc[c].x, o.y += oc[c].y, o.z += oc[c].z, o.w += oc[c].w, Ls += lc[c];
#pragma unroll
    for (int c = 0; c < 3; ++c) __stcg((float4*)(pa + c * (1 << 16) + d0), make_float4(0.f, 0.f, 0.f, 0.f));
  }
  TR(12);
  if (fin && act) {
    const float sc = __fdividef(vs, Ls);
    o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
    {  // arch2 FAST-PACK: two cvt.rn.bf16x2.f32 (bitwise the four f2bf round trips)
      const uint32_t o01 = bf2pack(o.x, o.y), o23 = bf2pack(o.z, o.w);
      o.x = __uint_as_float(o01 << 16), o.y = __uint_as_float(o01 & 0xffff0000u);
      o.z = __uint_as_float(o23 << 16), o.w = __uint_as_float(o23 & 0xffff0000u);
    }  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    ss += __shfl_xor_sync(hmask, ss, 4);
    ss += __shfl_xor_sync(hmask, ss, 8);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
    *optr =
        make_uint2(bf2pack(y0, y1), bf2pack(y2, y3));  // arch2 FAST-PACK
    if (d0 == 0)  // every thread of the row has used l (the shuffles above)
#pragma unroll
      for (int c = 0; c < 3; ++c) __stcg(pa + c * (1 << 16) + 64, 0.f);
  }
  TR(13);
  TRC(31);
}

// ================================ verify (L = 8) ================================
// Core: the attn_v design of cuda/attn_full.cu (box 5): two warpgroups = the pair's two KV heads, M = 64 query rows
// (8 tokens x 8 query heads) each; Q.K^T wgmma m64n64k32 E4M3 (queries and keys from shared memory), V converted per
// tile into an MN-major FP16 tile, P.V wgmma m64n64k16 FP16 with P from registers, issued at the end of tile t and
// retired with Q.K^T(t + 1); loads spread over all warps through an mbarrier full/empty ring. Around it: the fused
// prologue (RoPE, page-table rows without waiting on seq_len, new K/V) and the in-kernel split merge of dec.
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
DEV void named_bar(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
DEV uint4 lds128(uint32_t a) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a));
  return v;
}
DEV void sts128(uint32_t a, const uint4& v) {
  asm volatile("st.shared.v4.u32 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void mbar_arrive_cta(uint32_t a) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(a) : "memory"); }
DEV void mbar_wait_cta(uint32_t a, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W%=;\n}\n"
               ::"r"(a), "r"(parity) : "memory");
}
// arrives on the barrier once all of this thread's earlier cp.async copies have landed (count set at init)
DEV void cp_arrive(uint32_t a) { asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(a) : "memory"); }
// four BF16 (two words, low half first) -> floats
DEV float4 bf4f(uint2 w) {
  return make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16),
                     __uint_as_float(w.y & 0xffff0000u));
}
// shared::cta -> a cluster peer's shared memory, completion counted on the peer's mbarrier (both mapa addresses)
DEV void bulk_to_peer(uint32_t dst, uint32_t src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               ::"r"(dst), "r"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void ldsm4t(uint32_t a, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(a) : "memory");
}
// wgmma shared-memory descriptors: 128-byte swizzle (start, leading / stride byte offsets) and the 64-byte variant
DEV uint64_t gdesc(uint32_t addr, uint32_t lbo, uint32_t sbo) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)(lbo >> 4) << 16) | ((uint64_t)(sbo >> 4) << 32) | (1ull << 62);
}
DEV uint64_t gdesc64(uint32_t addr) {
  return (uint64_t)((addr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62);
}
DEV int sw64(int row, int chunk) { return row * 64 + ((chunk ^ ((row >> 1) & 3)) << 4); }
DEV int sw256(int row, int chunk) { return row * 256 + ((chunk ^ (row & 7)) << 4); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" ::"n"(N) : "memory"); }
#define FB_WG_ACC(d)                                                                                                 \
  "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),          \
      "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),      \
      "+f"(d[3][2]), "+f"(d[3][3]), "+f"(d[4][0]), "+f"(d[4][1]), "+f"(d[4][2]), "+f"(d[4][3]), "+f"(d[5][0]),      \
      "+f"(d[5][1]), "+f"(d[5][2]), "+f"(d[5][3]), "+f"(d[6][0]), "+f"(d[6][1]), "+f"(d[6][2]), "+f"(d[6][3]),      \
      "+f"(d[7][0]), "+f"(d[7][1]), "+f"(d[7][2]), "+f"(d[7][3])
#define FB_WG_D32 \
  "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}"
// Whole wgmma batches as single asm statements (fence, the wgmmas, commit): no instruction can land inside a batch,
// which would make ptxas serialize the kernel's wgmmas. S[64x64] = Q[64x64] K[64x64]^T, E4M3, both from shared.
DEV void wg_qk(float (&d)[8][4], uint64_t da0, uint64_t da1, uint64_t db0, uint64_t db1) {
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, %36, 0;\nsetp.eq.b32 p1, %36, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " FB_WG_D32 ", %32, %34, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " FB_WG_D32 ", %33, %35, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : FB_WG_ACC(d)
               : "l"(da0), "l"(da1), "l"(db0), "l"(db1), "r"(0)
               : "memory");
}
// O[64x64] += P[64x64] V[64x64], BF16: four k16 steps, A (P) from registers, B (V, MN-major) from shared memory
DEV void wg_pv(float (&d)[8][4], const uint32_t (&a)[4][4], uint64_t db0, uint64_t db1, uint64_t db2, uint64_t db3) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %52, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%32,%33,%34,%35}, %48, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%36,%37,%38,%39}, %49, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%40,%41,%42,%43}, %50, p, 1, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 " FB_WG_D32 ", {%44,%45,%46,%47}, %51, p, 1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : FB_WG_ACC(d)
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "r"(a[2][0]), "r"(a[2][1]), "r"(a[2][2]), "r"(a[2][3]), "r"(a[3][0]), "r"(a[3][1]),
                 "r"(a[3][2]), "r"(a[3][3]), "l"(db0), "l"(db1), "l"(db2), "l"(db3), "r"(0)
               : "memory");
}
// Pin registers at a wgmma wait (the compiler cannot see the asynchronous write; moving reads/writes of wgmma
// operands across the wait makes ptxas serialize every wgmma).
template <int N>
DEV void reg_fence(float (&r)[N][4]) {
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+f"(r[i][e])::"memory");
}
template <int N>
DEV void reg_fence(uint32_t (&r)[N][4]) {
#pragma unroll
  for (int i = 0; i < N; ++i)
#pragma unroll
    for (int e = 0; e < 4; ++e) asm volatile("" : "+r"(r[i][e])::"memory");
}
DEV void f8x16_to_bf16(const uint4& w, uint4& lo, uint4& hi) {  // 16 E4M3 -> 16 BF16 of value * 2^-120
  f8x4_to_bf4(w.x, lo.x, lo.y);
  f8x4_to_bf4(w.y, lo.z, lo.w);
  f8x4_to_bf4(w.z, hi.x, hi.y);
  f8x4_to_bf4(w.w, hi.z, hi.w);
}
// Online softmax over raw scores sc (masked = -inf) with lazy rescale: O, l rescaled only when a row max grows by
// more than LAZY (log2 units); P = 2^(s - m + 120) <= 2^124 -> BF16 A fragments (pairs with V * 2^-120), l in true
// units.
template <int NT8>
DEV void softmax_lazy(float (&sc)[NT8][4], float scale, float (&m)[2], float (&l)[2], float (&o)[8][4],
                      uint32_t (&pa)[NT8 / 2][4]) {
  float r0 = NEG_INF, r1 = NEG_INF;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    r0 = fmaxf(r0, fmaxf(sc[nt][0], sc[nt][1]));
    r1 = fmaxf(r1, fmaxf(sc[nt][2], sc[nt][3]));
  }
  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 1));
  r0 = fmaxf(r0, __shfl_xor_sync(0xffffffffu, r0, 2));
  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 1));
  r1 = fmaxf(r1, __shfl_xor_sync(0xffffffffu, r1, 2));
  const float t0 = r0 * scale, t1 = r1 * scale;
  if (__any_sync(0xffffffffu, t0 > m[0] + LAZY || t1 > m[1] + LAZY)) {
    const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
    const float a0 = ex2(m[0] - (mn0 == NEG_INF ? 0.f : mn0)), a1 = ex2(m[1] - (mn1 == NEG_INF ? 0.f : mn1));
    m[0] = mn0;
    m[1] = mn1;
    l[0] *= a0;
    l[1] *= a1;
#pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
      o[dn][0] *= a0;
      o[dn][1] *= a0;
      o[dn][2] *= a1;
      o[dn][3] *= a1;
    }
  }
  const float mu0 = (m[0] == NEG_INF ? 0.f : m[0]) - BF_SHIFT, mu1 = (m[1] == NEG_INF ? 0.f : m[1]) - BF_SHIFT;
#pragma unroll
  for (int nt = 0; nt < NT8; ++nt) {
    const float p0 = ex2(fmaf(sc[nt][0], scale, -mu0)), p1 = ex2(fmaf(sc[nt][1], scale, -mu0));
    const float p2 = ex2(fmaf(sc[nt][2], scale, -mu1)), p3 = ex2(fmaf(sc[nt][3], scale, -mu1));
    l[0] = fmaf(p0 + p1, BF_UNSHIFT, l[0]);
    l[1] = fmaf(p2 + p3, BF_UNSHIFT, l[1]);
    pa[nt / 2][(nt & 1) * 2] = bf2pack(p0, p1);
    pa[nt / 2][(nt & 1) * 2 + 1] = bf2pack(p2, p3);
  }
}
// The block's 8 new tokens for one warp (head h, rows mt*16 ..): causal mma.sync tile over nk (E4M3 keys [16][128 B],
// 128B-swizzled) and nvh (BF16 values * 2^-120 [16][256 B]); token jn is visible to row token j iff jn <= j.
DEV void ver_new_tile(const uint8_t* nk, const uint8_t* nvh, int h, int mt, int lane, const uint32_t (&qa)[2][4],
                      float scale, float (&m)[2], float (&l)[2], float (&o)[8][4]) {
  float sc[2][4];
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    uint32_t b0, b1, b2, b3;
    ldsm4(su32(nk + swz(nt * 8 + (lane & 7), h * 4 + (lane >> 3))), b0, b1, b2, b3);
    sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
    mma_qk(sc[nt], qa[0], b0, b1);
    mma_qk(sc[nt], qa[1], b2, b3);
  }
  const int j0 = (mt * 16 + (lane >> 2)) >> 3, j1 = (mt * 16 + (lane >> 2) + 8) >> 3;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt)
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int jn = nt * 8 + (lane & 3) * 2 + (e & 1);
      if (jn >= 8 || jn > (e < 2 ? j0 : j1)) sc[nt][e] = NEG_INF;
    }
  uint32_t pa[1][4];
  softmax_lazy<2>(sc, scale, m, l, o, pa);
#pragma unroll
  for (int dp = 0; dp < 4; ++dp) {
    uint32_t b0, b1, b2, b3;
    const int tok = (lane & 7) + ((lane >> 3) & 1) * 8;
    ldsm4t(su32(nvh + sw256(tok, h * 8 + dp * 2 + (lane >> 4))), b0, b1, b2, b3);
    mma_pv_bf(o[2 * dp], pa[0], b0, b1);
    mma_pv_bf(o[2 * dp + 1], pa[0], b2, b3);
  }
}

// Verify (L = 8): ST-slot ring of 64-key tiles, clusters of C CTAs (C divides 128 rows), 8 warps = 2 warpgroups.
// SPLIT: no cluster or in-kernel merge, 2 CTAs per SM; each CTA writes its split's partials in the base's workspace
// layout (ws = [m | l | acc] for [B][splits][pairs][128 rows]) for fb::comb.
template <int ST, int C, bool SPLIT = false>
__global__ void __launch_bounds__(256, SPLIT ? 2 : 1) ver(FB_ARGS) {
  constexpr int L = 8, BN = 64, NT = 256, ROWS = 128, RPC = ROWS / C, TILE = BN * 256;
  // 1024-aligned carve-up: ring | BF16 V [head][buffer][64][128 B] | E4M3 queries [head][64][64 B] (64B-swizzled) |
  // new keys [16][128 B] | new values BF16 [16][256 B] | RoPE cos/sin [8][32] | ring mbarriers | cluster mbarrier,
  // flag | cluster partials received [C][RPC][PART] (not with SPLIT) | the split's cache rows
  constexpr int OFF_VH = ST * TILE, OFF_Q = OFF_VH + 4 * BN * 128, OFF_NK = OFF_Q + 2 * 64 * 64;
  constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_CS = OFF_NV + 16 * 256, OFF_BAR = OFF_CS + 8 * 32 * 8;
  constexpr int OFF_CB = OFF_BAR + 16 * ST, OFF_SL = OFF_CB + 16, OFF_IDX = OFF_SL + (SPLIT ? 0 : C * RPC * PART * 4);
  static_assert(SPLIT || (ROWS % C == 0 && RPC * 16 <= NT), "layout");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);  // 1024-aligned, still a shared pointer
  const uint32_t ring0 = su32(sm), vh0 = ring0 + OFF_VH, full0 = ring0 + OFF_BAR, empty0 = full0 + ST * 8;
  uint8_t* nk = sm + OFF_NK;
  uint8_t* nvh = sm + OFF_NV;
  float2* cs = (float2*)(sm + OFF_CS);
  const uint32_t bar_a = ring0 + OFF_CB;
  int* sflag = (int*)(sm + OFF_CB + 8);
  float* slots = (float*)(sm + OFF_SL);
  int* idx = (int*)(sm + OFF_IDX);
  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;
  // the warp index through a shuffle: ptxas then keeps the wgmma descriptor math in uniform registers
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const uint32_t cr = SPLIT ? 0u : cluster_rank();
  const int NCL = NS / C, kcl = s / C;
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  TR(0);

  // --- loads that need nothing: seq_len, scales, gate rows this CTA may finalize, queries, the new K/V
  const int seq = seq_lens[b];
  const float ks = *ksp, vs = *vsp;
  const bool act = !SPLIT && tid < RPC * 16;  // finalizing threads: row cr * RPC + (tid >> 4), dims (tid & 15) * 4 ..
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
  const int hR = R >> 6, jR = (R & 63) >> 3, hqR = (hp * 2 + hR) * 8 + (R & 7);
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)(b * L + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  uint4 qraw[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {  // item tid + 256 k: row = head * 64 + token * 8 + query head, dims part * 8 ..
    const int it = tid + k * NT, row = it >> 3, hh = row >> 6, j = (row & 63) >> 3, g = row & 7;
    qraw[k] = *(const uint4*)(qkv + (int64_t)(b * L + j) * QROW + ((hp * 2 + hh) * 8 + g) * 64 + (it & 7) * 8);
  }
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  int64_t loc = 0;
  if (last && tid < 128) {  // new token tid >> 4, head (tid >> 3) & 1, dims (tid & 7) * 8 ..
    const int jn = tid >> 4, hh = (tid >> 3) & 1;
    const bf16_t* base = qkv + (int64_t)(b * L + jn) * QROW + (tid & 7) * 8;
    kraw = *(const uint4*)(base + (HQ + hp * 2 + hh) * 64);
    vraw = *(const uint4*)(base + (HQ + HKV + hp * 2 + hh) * 64);
    loc = cache_loc[b * L + jn];
  }

  // --- the split's cache rows: full layers from s * chunk (no wait for seq_len); sliding layers from the window
  // start, guessed as span - L (a batch-1 page table ends at its block) and reloaded if wrong
  auto load_idx = [&](int st0, int cnt) {
    for (int base = 0; base < cnt; base += 4 * NT) {
      int v[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int i = base + k * NT + tid, t = st0 + i;
        v[k] = i < cnt ? (page == 1 ? pt[(int64_t)b * pts + t] : pt[(int64_t)b * pts + t / page] * page + t % page) : 0;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (base + k * NT + tid < cnt) idx[base + k * NT + tid] = v[k];
    }
  };
  const int span = pts * page;
  int start, lo = 0;
  if (window > 0) {
    const int lo_g = max(0, span - L - window + 1);
    const int st_g = lo_g + s * chunk;
    load_idx(st_g, max(0, min(chunk, span - st_g)));
    lo = max(0, seq - window + 1);
    start = lo + s * chunk;
    if (start != st_g) load_idx(start, max(0, min(chunk, span - start)));
  } else {
    start = s * chunk;
    load_idx(start, max(0, min(chunk, span - start)));
  }
  const int n = max(0, min(start + chunk, seq) - start);
  const int ntiles = (n + BN - 1) / BN;
  if (tid == 0) {
    for (int i = 0; i < ST; ++i) {
      mbar_init(full0 + i * 8, NT);
      mbar_init(empty0 + i * 8, NT);  // every thread arrives (racecheck models no __syncwarp + lane-0 arrive)
    }
  }
  if (tid < 256) {  // RoPE table: token tid >> 5, frequency pair tid & 31 at position seq + token
    const float f = exp2f(-(float)(2 * (tid & 31)) * (1.f / 64.f) * log2_theta);
    const float a = (float)(seq + (tid >> 5)) * f;
    const double t = (double)a - 6.283185307179586 * rint((double)a * 0.15915494309189535);
    float sn, cn;
    __sincosf((float)t, &sn, &cn);
    cs[tid] = make_float2(cn, sn);
  }
  __syncthreads();
  TR(1);

  // --- issue the ring's first ST tiles: each warp loads 8 tokens of every tile (K and V rows, 16-B chunk lane & 7)
  const int ch = lane & 7;
  const uint8_t* kbase = kc + hp * 128 + ch * 16;
  const uint8_t* vbase = vc + hp * 128 + ch * 16;
  const int tw0 = 8 * warp + (lane >> 3);
  auto issue = [&](int u) {
    const uint32_t sb = ring0 + (u % ST) * TILE;
    int64_t r[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) r[i] = u * BN + tw0 + 4 * i < n ? idx[u * BN + tw0 + 4 * i] : 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) cp16(sb + swz(tw0 + 4 * i, ch), kbase + r[i] * KVROW, u * BN + tw0 + 4 * i < n ? 16 : 0);
#pragma unroll
    for (int i = 0; i < 2; ++i)
      cp16(sb + BN * 128 + swz(tw0 + 4 * i, ch), vbase + r[i] * KVROW, u * BN + tw0 + 4 * i < n ? 16 : 0);
    cp_arrive(full0 + (u % ST) * 8);
  };
  for (int u = 0; u < ST && u < ntiles; ++u) issue(u);

  // --- while the rows load: queries -> RMSNorm (+ RoPE) -> E4M3, 64B-swizzled for the Q.K^T wgmma; new K/V
  const bool rope = log2_theta > 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int it = tid + k * NT, row = it >> 3, part = it & 7, hh = row >> 6, r = row & 63, j = r >> 3;
    float x[8];
    bf16x8(qraw[k], x);
    rms8(x, 1.f);
    if (rope) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 c = cs[j * 32 + 4 * part + i];
        const float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * c.x - o * c.y;
        x[2 * i + 1] = e * c.y + o * c.x;
      }
    }
    *(uint2*)(sm + OFF_Q + hh * 64 * 64 + sw64(r, part >> 1) + (part & 1) * 8) = pack8_e4m3(x);
  }
  if (last) {
    if (tid < 128) {
      const int jn = tid >> 4, hh = (tid >> 3) & 1, part = tid & 7;
      float k8[8], v8[8];
      bf16x8(kraw, k8);
      bf16x8(vraw, v8);
      rms8(k8, 1.f / ks);
      if (rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 c = cs[jn * 32 + 4 * part + i];
          const float e = k8[2 * i], o = k8[2 * i + 1];
          k8[2 * i] = e * c.x - o * c.y;
          k8[2 * i + 1] = e * c.y + o * c.x;
        }
      }
#pragma unroll
      for (int i = 0; i < 8; ++i) v8[i] *= 1.f / vs;
      const uint2 kq = pack8_e4m3(k8), vq = pack8_e4m3(v8);
      *(uint2*)(kc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = kq;
      *(uint2*)(vc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = vq;
      *(uint2*)(nk + swz(jn, hh * 4 + (part >> 1)) + (part & 1) * 8) = kq;
      uint4 vf;
      f8x4_to_bf4(vq.x, vf.x, vf.y);
      f8x4_to_bf4(vq.y, vf.z, vf.w);
      *(uint4*)(nvh + sw256(jn, hh * 8 + part)) = vf;
    } else {  // rows 8..15 of the new-token tiles are zero
      const int i = tid - 128;  // 128 threads: nk rows 8..15 (8 x 8 chunks) and nvh rows 8..15 (8 x 16 chunks)
      if (i < 64) *(uint4*)(nk + 8 * 128 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)(nvh + 8 * 256 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  fence_async_smem();  // the queries are read by wgmma (async proxy)
  __syncthreads();
  TR(2);
  if (!SPLIT) {
    if (tid == NT - 1) {  // the cluster mbarrier for the split merge (its init fence runs while the rows load)
      mbar_init(bar_a, 1);
      mbar_expect_tx(bar_a, (C - 1) * RPC * PART * 4);  // the C - 1 peers' rows (this CTA's own stay in staging)
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive_relaxed();
  }

  // --- main loop (warpgroup h = KV head, warp mt = its 16 query rows: tokens 2 mt, 2 mt + 1 x 8 query heads)
  const int h = warp >> 2, mt = warp & 3, wtid = tid & 127, g = lane >> 2;
  const uint32_t qaddr = ring0 + OFF_Q + h * 64 * 64;
  const float scale = scale_base * ks;
  float sg[4];  // sigmoid(gate) of this thread's 4 output dims (finalizing threads)
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
  }
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  const int tk0 = wtid >> 2, tk1 = tk0 + 32, cc = wtid & 3;
  const uint32_t vs0 = BN * 128 + swz(tk0, h * 4 + cc), vs1 = BN * 128 + swz(tk1, h * 4 + cc);
  const uint32_t vhh = vh0 + h * 2 * BN * 128;
  const uint32_t vd00 = swz(tk0, 2 * cc), vd01 = swz(tk0, 2 * cc + 1), vd10 = swz(tk1, 2 * cc), vd11 = swz(tk1, 2 * cc + 1);
  const uint64_t kdesc = gdesc(ring0 + h * 64, 16, 1024), vdesc = gdesc(vhh, 16, 1024);
  const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
  // sliding layers: row token j sees keys from lo + j only when the window starts inside the cache (the first ~8)
  const int lowj0 = window > 0 ? max(0, seq + 2 * mt - window + 1) : 0;
  const int lowj1 = window > 0 ? max(0, seq + 2 * mt + 1 - window + 1) : 0;
  uint32_t pa[4][4];
#ifdef FB_TRACE
  long long ph[7] = {0, 0, 0, 0, 0, 0, 0}, tc0 = 0, tc1 = 0;
#endif
  for (int t = 0; t < ntiles; ++t) {
#ifdef FB_TRACE
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(tc0));
#endif
    const int slot = t % ST;
    const uint64_t kd0 = kdesc + (uint64_t)(slot * (TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vd0 = vdesc + (uint64_t)((t & 1) * (BN * 128 >> 4)), vd1 = vd0 + (2048 >> 4),
                   vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);
    mbar_wait_cta(full0 + slot * 8, (t / ST) & 1);
#ifdef FB_TRACE
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(tc1)); ph[0] += tc1 - tc0; tc0 = tc1;
#endif
    fence_async_smem();
    float sc[8][4];
    wg_qk(sc, qd0, qd1, kd0, kd1);
    if (t >= 1 && t + ST - 1 < ntiles) {  // refill the slot every warp released during tile t - 1
      mbar_wait_cta(empty0 + ((t - 1) % ST) * 8, ((t - 1) / ST) & 1);
      issue(t + ST - 1);
    }
#ifdef FB_TRACE
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(tc1)); ph[1] += tc1 - tc0; tc0 = tc1;
#endif
    {
      const uint32_t sb = ring0 + slot * TILE, vb = vhh + (t & 1) * BN * 128;
      uint4 lo4, hi4;
      f8x16_to_bf16(lds128(sb + vs0), lo4, hi4);
      sts128(vb + vd00, lo4);
      sts128(vb + vd01, hi4);
      f8x16_to_bf16(lds128(sb + vs1), lo4, hi4);
      sts128(vb + vd10, lo4);
      sts128(vb + vd11, hi4);
    }
    fence_async_smem();
#ifdef FB_TRACE
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(tc1)); ph[2] += tc1 - tc0; tc0 = tc1;
#endif
    wg_wait<0>();  // Q.K^T(t) and P.V(t - 1) done
    reg_fence(sc);
    reg_fence(o);
    reg_fence(pa);
#ifdef FB_TRACE
    CLKV(tc1, __float_as_uint(sc[0][0])); ph[3] += tc1 - tc0; tc0 = tc1;
#endif
    mbar_arrive_cta(empty0 + slot * 8);  // this thread is done reading the slot
    const int nv = n - t * BN, kt0 = start + t * BN;
    if (nv < BN || kt0 < lowj1) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = nt * 8 + (lane & 3) * 2 + (e & 1);
          if (c >= nv || kt0 + c < (e < 2 ? lowj0 : lowj1)) sc[nt][e] = NEG_INF;
        }
    }
    softmax_lazy<8>(sc, scale, m, l, o, pa);
#ifdef FB_TRACE
    CLKV(tc1, pa[3][3] ^ pa[0][0]); ph[4] += tc1 - tc0; tc0 = tc1;
#endif
    named_bar(1 + h, 128);  // the head's FP16 V for tile t is complete (and P.V(t - 1) done in every warp)
#ifdef FB_TRACE
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(tc1)); ph[5] += tc1 - tc0; tc0 = tc1;
#endif
    wg_pv(o, pa, vd0, vd1, vd2, vd3);
#ifdef FB_TRACE
    asm volatile("mov.u64 %0, %%clock64;" : "=l"(tc1)); ph[6] += tc1 - tc0; tc0 = tc1;
#endif
  }
#ifdef FB_TRACE
  for (int i = 0; i < 7; ++i) TRS(20 + i, ph[i]);
  TRS(27, ntiles);
#endif
  wg_wait<0>();
  reg_fence(o);
  reg_fence(pa);  // wgmma operands stay allocated until the last batch reading them has retired
  if (last) {  // mma.sync fragments of this warp's 16 query rows for the new-token tile
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    ver_new_tile(nk, nvh, h, mt, lane, qa, scale, m, l, o);
  }
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  TR(3);

  if constexpr (SPLIT) {  // this warp's 16 rows -> the workspace (m, l by one lane per quad; acc)
    const int64_t nrow = (int64_t)gridDim.y * NS * npairs * ROWS;
    const int q = lane & 3;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const int64_t w = ((int64_t)(b * NS + s) * npairs + hp) * ROWS + h * 64 + mt * 16 + g + hf * 8;
      if (q == 0) ws[w] = m[hf], ws[nrow + w] = l[hf];
#pragma unroll
      for (int dn = 0; dn < 8; ++dn)
        *(float2*)(ws + 2 * nrow + w * 64 + dn * 8 + 2 * q) = make_float2(o[dn][2 * hf], o[dn][2 * hf + 1]);
    }
    return;
  }
  // --- this warp's 16 rows (h*64 + mt*16 + g, + 8) -> staging [owner][row % RPC][PART] in the idle ring, then one
  // bulk copy per owner CTA into its slots [cr][..] (a few large transactions instead of thousands of small stores)
  __syncthreads();  // every warpgroup is out of the ring
  {
    float* stg = (float*)sm;
    const int q = lane & 3;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float* p = stg + (h * 64 + mt * 16 + g + hf * 8) * PART;  // rows in order: owner = row / RPC
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) *(float2*)(p + dn * 8 + 2 * q) = make_float2(o[dn][2 * hf], o[dn][2 * hf + 1]);
      if (q == 0) *(float2*)(p + 64) = make_float2(m[hf], l[hf]);
    }
  }
  fence_async_smem();  // the staged rows are read by the bulk copies (async proxy)
  __syncthreads();
  cluster_wait();  // every CTA's mbarrier is initialized
  if (tid < C && tid != (int)cr)  // peers only: this bulk copy's destination must be another CTA
    bulk_to_peer(mapa(su32(slots + (int)cr * RPC * PART), tid), ring0 + tid * RPC * PART * 4, RPC * PART * 4,
                 mapa(bar_a, tid));
  mbar_wait_cluster(bar_a, 0);
  cluster_arrive_relaxed();  // received; once every CTA has arrived no copy touches anyone's shared memory
  TR(4);

  // --- this CTA's RPC rows: merge the C partials; NCL == 1: epilogue; else workspace + ticket
  const int rr = tid >> 4;
  const unsigned hmask = RPC * 16 >= 32 ? 0xffffffffu : 0x0000ffffu;
  float4 oo = make_float4(0.f, 0.f, 0.f, 0.f);
  float mx = NEG_INF, Ls = 0.f;
  if (act) {
    float mc[C], lc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float2 ml = *(const float2*)((c == (int)cr ? (const float*)sm : slots) + (c * RPC + rr) * PART + 64);
      mc[c] = ml.x, lc[c] = ml.y;
      mx = fmaxf(mx, ml.x);
    }
    const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float f = ex2(mc[c] - mu);
      Ls += lc[c] * f;
      const float4 v = *(const float4*)((c == (int)cr ? (const float*)sm : slots) + (c * RPC + rr) * PART + d0);
      oo.x += v.x * f, oo.y += v.y * f, oo.z += v.z * f, oo.w += v.w * f;
    }
  }
  bool fin = true;
  if (NCL > 1) {
    const int64_t wrow = ((int64_t)(b * npairs + hp) * ROWS + R) * NCL;
    if (act) {
      float* p = ws + (wrow + kcl) * PART;
      *(float4*)(p + d0) = oo;
      if (d0 == 0) *(float2*)(p + 64) = make_float2(mx, Ls);
    }
    __syncthreads();
    if (tid == 0) {  // release this CTA's partial (bar.sync makes it cumulative), acquire the others' on the last
      int* c = cnt + (b * npairs + hp) * C + cr;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      sflag[0] = old == NCL - 1;
      if (old == NCL - 1) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    __syncthreads();
    fin = sflag[0] != 0;
    if (fin && act) {  // the NCL cluster partials of this row, 8 at a time with every load in flight
      mx = NEG_INF;
      Ls = 0.f;
      oo = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k0 = 0; k0 < NCL; k0 += 8) {
        float2 ml[8];
        float4 v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float* p = ws + (wrow + min(k0 + k, NCL - 1)) * PART;
          ml[k] = __ldcg((const float2*)(p + 64));
          v[k] = __ldcg((const float4*)(p + d0));
        }
#pragma unroll
        for (int k = 0; k < 8; ++k)
          if (k0 + k >= NCL) ml[k].x = NEG_INF, ml[k].y = 0.f;
        float mn = mx;
#pragma unroll
        for (int k = 0; k < 8; ++k) mn = fmaxf(mn, ml[k].x);
        const float mu = mn == NEG_INF ? 0.f : mn, a = ex2(mx - mu);
        Ls *= a, oo.x *= a, oo.y *= a, oo.z *= a, oo.w *= a;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
          const float f = ex2(ml[k].x - mu);
          Ls += ml[k].y * f;
          oo.x += v[k].x * f, oo.y += v[k].y * f, oo.z += v[k].z * f, oo.w += v[k].w * f;
        }
        mx = mn;
      }
    }
  }
  if (fin && act) {
    const float sc = __fdividef(vs, Ls);
    oo.x *= sc, oo.y *= sc, oo.z *= sc, oo.w *= sc;
    oo.x = bf2f(f2bf(oo.x)), oo.y = bf2f(f2bf(oo.y)), oo.z = bf2f(f2bf(oo.z)), oo.w = bf2f(f2bf(oo.w));  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    float ss = oo.x * oo.x + oo.y * oo.y + oo.z * oo.z + oo.w * oo.w;
    ss += __shfl_xor_sync(hmask, ss, 1);
    ss += __shfl_xor_sync(hmask, ss, 2);
    ss += __shfl_xor_sync(hmask, ss, 4);
    ss += __shfl_xor_sync(hmask, ss, 8);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float y0 = oo.x * inv * sg[0], y1 = oo.y * inv * sg[1], y2 = oo.z * inv * sg[2], y3 = oo.w * inv * sg[3];
    *(uint2*)(out + (int64_t)(b * L + jR) * HQ * 64 + hqR * 64 + d0) =
        make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
  }
  cluster_wait();  // DSMEM lifetime: no CTA exits before every peer has received its rows
  TR(5);
}

// Verify on sliding layers (L = 8): one CTA per (split, request, KV head) reading its head's 64-byte halves of the rows;
// the two warpgroups take alternate 64-key tiles of the split (the attn_v core per warpgroup, keys 64B-swizzled for the
// Q.K^T wgmma), merge through shared memory, then the cluster merges 64 rows (17 KB per CTA, one bulk copy per owner).
template <int ST, int C, int TH = 1>  // TH = 2 (box 5, mk_vth.py): token halves, a CTA holds 4 tokens' 32 rows
__global__ void __launch_bounds__(256, 1) verh(FB_ARGS) {
  constexpr int L = 8, BN = 64, NT = 256, ROWS = 64, XR = ROWS / TH, RPC = XR / C, TILE = BN * 128;  // K [64][64 B] | V [64][64 B]
  constexpr int PB = 36;  // 32-bit words per exchanged partial row: o[64] as BF16 pairs, m, l, pad (144 B)
  // 1024-aligned carve-up: rings [WG][ST][TILE] | FP16 V [WG][2][64][128 B] | queries [64][64 B] | new K [16][128 B] |
  // new V [16][256 B] | RoPE [8][32] | warpgroup-1 partial [36][128] | staged rows [64][PB words] | ring mbarriers |
  // cluster mbarrier, flag | cluster slots [C][RPC][PB words] | the split's cache rows
  constexpr int OFF_VH = 2 * ST * TILE, OFF_Q = OFF_VH + 2 * 2 * BN * 128, OFF_NK = OFF_Q + 64 * 64;
  constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_CS = OFF_NV + 16 * 256, OFF_WM = OFF_CS + 8 * 32 * 8;
  constexpr int OFF_STG = OFF_WM + 36 * 128 * 4, OFF_BAR = OFF_STG + ROWS * PB * 4, OFF_CB = OFF_BAR + 2 * ST * 16;
  constexpr int OFF_SL = OFF_CB + 16, OFF_IDX = OFF_SL + C * RPC * PB * 4;
  static_assert(XR % C == 0 && RPC * 16 <= 128 && (TH == 1 || TH == 2), "layout");
  constexpr int TOK0 = L / TH;  // tokens per CTA: global token = th * TOK0 + local token
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
  const uint32_t sm0 = su32(sm);
  uint8_t* nk = sm + OFF_NK;
  uint8_t* nvh = sm + OFF_NV;
  float2* cs = (float2*)(sm + OFF_CS);
  float* wm = (float*)(sm + OFF_WM);
  float* stg = (float*)(sm + OFF_STG);
  const uint32_t bar_a = sm0 + OFF_CB;
  float* slots = (float*)(sm + OFF_SL);
  int* idx = (int*)(sm + OFF_IDX);
  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hk = (int)blockIdx.z / TH, th = (int)blockIdx.z % TH;
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int wg = warp >> 2, mt = warp & 3, wtid = tid & 127, g = lane >> 2;
  const uint32_t cr = cluster_rank();
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  const uint32_t full0 = sm0 + OFF_BAR + wg * ST * 16, empty0 = full0 + ST * 8;  // this warpgroup's ring barriers
  TR(0);

  const int seq = seq_lens[b];
  const float ks = *ksp, vs = *vsp;
  const bool act = tid < RPC * 16;  // finalizing threads: row cr * RPC + (tid >> 4) = token * 8 + query head
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4, jR = th * TOK0 + (R >> 3), hqR = hk * 8 + (R & 7);
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)(b * L + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  uint4 qraw[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {  // item tid + 256 k: row = token * 8 + query head, dims part * 8 ..
    const int it = tid + k * NT, row = it >> 3;
    qraw[k] = k * NT >= XR * 8 ? make_uint4(0u, 0u, 0u, 0u)  // TH = 2: rows 32..63 are padding
                               : *(const uint4*)(qkv + (int64_t)(b * L + th * TOK0 + (row >> 3)) * QROW +
                                                 (hk * 8 + (row & 7)) * 64 + (it & 7) * 8);
  }
  uint4 kvraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t loc = 0;
  if (last && tid < 128) {  // new token tid >> 4, key (kv 0) / value (kv 1) (tid >> 3) & 1, dims (tid & 7) * 8 ..
    const int jn = tid >> 4, kv = (tid >> 3) & 1;
    kvraw = *(const uint4*)(qkv + (int64_t)(b * L + jn) * QROW + (HQ + kv * HKV + hk) * 64 + (tid & 7) * 8);
    loc = cache_loc[b * L + jn];
  }
  // the split's page-table rows (the window start guessed as span - L - window + 1, reloaded if wrong); here
  // after the query loads (measured 0.15 us better than first, unlike dec)
  const int span = pts * page;
  const int64_t prow = (int64_t)b * pts;
  const int st_g = max(0, span - L - window + 1) + s * chunk;
  // this thread's rows of its warpgroup's first tile (tokens (wtid >> 3) + 16 k) straight from the page table, so that
  // tile's copies leave as soon as the rows and seq_len land (no shared row list, no CTA barrier first)
  int r0[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = wg * BN + (wtid >> 3) + 16 * k;
    r0[k] = j < chunk && st_g + j < span ? PtRows<NT>::row(pt, prow, page, st_g + j) : 0;
  }
  PtRows<NT> rows;
  rows.load(pt, prow, page, st_g, max(0, min(chunk, span - st_g)), tid);
  if (wtid == 0)  // this warpgroup's ring barriers (only its own threads arrive on them and wait)
    for (int i = 0; i < ST; ++i) {
      mbar_init(full0 + i * 8, 128);   // full: every thread of the warpgroup
      mbar_init(empty0 + i * 8, 128);  // empty: every thread of the warpgroup
    }
  named_bar(1 + wg, 128);
  const int lo = max(0, seq - window + 1), start = lo + s * chunk;
  const int n = max(0, min(start + chunk, seq) - start);
  const int ntiles = (n + BN - 1) / BN, nt_w = ntiles > wg ? (ntiles - wg + 1) / 2 : 0;  // tiles wg, wg + 2, ...
  const uint32_t ring = sm0 + wg * ST * TILE;
  auto issue_rows = [&](int i, const int (&r)[4]) {  // tile wg + 2 i: this thread's 4 chunks (r: their cache rows)
    const uint32_t sb = ring + (i % ST) * TILE;
    const int u = wg + 2 * i;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int c = wtid + 128 * k, tok = c >> 3, part = c & 7, j = u * BN + tok;
      const bool ok = j < n;
      cp16(sb + (part >> 2) * (BN * 64) + sw64(tok, part & 3),
           (part < 4 ? kc : vc) + (int64_t)(ok ? r[k] : 0) * KVROW + hk * 64 + (part & 3) * 16, ok ? 16 : 0);
    }
    cp_arrive(full0 + (i % ST) * 8);
  };
  const bool direct = start == st_g;  // the guessed window start held: tile 0 from r0
  if (direct && nt_w > 0) issue_rows(0, r0);
  if (!direct) rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
  rows.store(pt, prow, page, idx, tid);
  {  // RoPE table: token tid >> 5, frequency pair tid & 31 at position seq + token
    const float f = exp2f(-(float)(2 * (tid & 31)) * (1.f / 64.f) * log2_theta);
    const float a = (float)(seq + (tid >> 5)) * f;
    const double t = (double)a - 6.283185307179586 * rint((double)a * 0.15915494309189535);
    float sn, cn;
    __sincosf((float)t, &sn, &cn);
    cs[tid] = make_float2(cn, sn);
  }
  __syncthreads();
  TR(1);

  // --- this warpgroup's tiles: tokens of tile u = wg + 2 i, 16-B chunks (K 0..3, V 4..7) spread over its 128 threads
  auto issue = [&](int i) {  // from the shared row list
    const int u = wg + 2 * i;
    int r[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int j = u * BN + (wtid >> 3) + 16 * k;
      r[k] = j < n ? idx[j] : 0;
    }
    issue_rows(i, r);
  };
  for (int i = direct ? 1 : 0; i < ST && i < nt_w; ++i) issue(i);

  // --- queries -> RMSNorm + RoPE -> E4M3 [64][64 B] (64B-swizzled); the new key/value -> cache + new-token tiles
  const bool rope = log2_theta > 0.f;
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int it = tid + k * NT, r = it >> 3, part = it & 7, j = th * TOK0 + (r >> 3);
    if (k * NT >= XR * 8) {  // TH = 2: padding rows stay zero
      *(uint2*)(sm + OFF_Q + sw64(r, part >> 1) + (part & 1) * 8) = make_uint2(0u, 0u);
      continue;
    }
    float x[8];
    bf16x8(qraw[k], x);
    rms8(x, 1.f);
    if (rope)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 c = cs[j * 32 + 4 * part + i];
        const float e = x[2 * i], o = x[2 * i + 1];
        x[2 * i] = e * c.x - o * c.y;
        x[2 * i + 1] = e * c.y + o * c.x;
      }
    *(uint2*)(sm + OFF_Q + sw64(r, part >> 1) + (part & 1) * 8) = pack8_e4m3(x);
  }
  if (last) {
    if (tid < 128) {
      const int jn = tid >> 4, kv = (tid >> 3) & 1, part = tid & 7;
      float x[8], y[8];
      bf16x8(kvraw, x);
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = x[i];
      rms8(y, 1.f / ks);  // every lane of the warp shuffles; values keep x
      if (kv) {
#pragma unroll
        for (int i = 0; i < 8; ++i) y[i] = x[i] * (1.f / vs);
      } else if (rope) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float2 c = cs[jn * 32 + 4 * part + i];
          const float e = y[2 * i], o = y[2 * i + 1];
          y[2 * i] = e * c.x - o * c.y;
          y[2 * i + 1] = e * c.y + o * c.x;
        }
      }
      const uint2 pk = pack8_e4m3(y);
      if (th == 0) *(uint2*)((kv ? vc : kc) + loc * KVROW + hk * 64 + part * 8) = pk;  // one writer per row
      if (kv) {
        uint4 vf;
        f8x4_to_bf4(pk.x, vf.x, vf.y);
        f8x4_to_bf4(pk.y, vf.z, vf.w);
        *(uint4*)(nvh + sw256(jn, part)) = vf;
      } else {
        *(uint2*)(nk + swz(jn, part >> 1) + (part & 1) * 8) = pk;
      }
    } else {  // rows 8..15 of the new-token tiles are zero
      const int i = tid - 128;
      if (i < 64) *(uint4*)(nk + 8 * 128 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)(nvh + 8 * 256 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  fence_async_smem();  // the queries are read by wgmma (async proxy)
  __syncthreads();
  TR(2);
  if (tid == NT - 1) {  // the cluster mbarrier for the split merge
    mbar_init(bar_a, 1);
    mbar_expect_tx(bar_a, (C - 1) * RPC * PB * 4);  // the C - 1 peers' rows (this CTA's own stay in staging)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_arrive_relaxed();

  // --- main loop: this warpgroup's tiles; warp mt = its 16 query rows (tokens 2 mt, 2 mt + 1 x 8 query heads)
  const uint32_t qaddr = sm0 + OFF_Q;
  const float scale = scale_base * ks;
  float sg[4];
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
  }
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  const int tk0 = wtid >> 2, tk1 = tk0 + 32, cc = wtid & 3;
  const uint32_t vhh = sm0 + OFF_VH + wg * 2 * BN * 128;
  const uint32_t vd00 = swz(tk0, 2 * cc), vd01 = swz(tk0, 2 * cc + 1), vd10 = swz(tk1, 2 * cc), vd11 = swz(tk1, 2 * cc + 1);
  const uint64_t vdesc = gdesc(vhh, 16, 1024), qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
  const int jt = th * TOK0 + 2 * mt, lowj0 = max(0, seq + jt - window + 1), lowj1 = max(0, seq + jt + 1 - window + 1);
  uint32_t pa[4][4];
  for (int i = 0; i < nt_w; ++i) {
    const int slot = i % ST, u = wg + 2 * i;
    const uint32_t sb = ring + slot * TILE;
    const uint64_t kd0 = gdesc64(sb), kd1 = gdesc64(sb + 32);
    const uint64_t vd0 = vdesc + (uint64_t)((i & 1) * (BN * 128 >> 4)), vd1 = vd0 + (2048 >> 4),
                   vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);
    mbar_wait_cta(full0 + slot * 8, (i / ST) & 1);
    fence_async_smem();  // box 3 mk_kfence (Codex 06ad2d45): cp.async-landed K (generic proxy) -> the QK wgmma (async proxy)
    float sc[8][4];
    wg_qk(sc, qd0, qd1, kd0, kd1);
    if (i >= 1 && i + ST - 1 < nt_w) {  // refill the slot this warpgroup released during its tile i - 1
      mbar_wait_cta(empty0 + ((i - 1) % ST) * 8, ((i - 1) / ST) & 1);
      issue(i + ST - 1);
    }
    {
      const uint32_t vb = vhh + (i & 1) * BN * 128;
      uint4 lo4, hi4;
      f8x16_to_bf16(lds128(sb + BN * 64 + sw64(tk0, cc)), lo4, hi4);
      sts128(vb + vd00, lo4);
      sts128(vb + vd01, hi4);
      f8x16_to_bf16(lds128(sb + BN * 64 + sw64(tk1, cc)), lo4, hi4);
      sts128(vb + vd10, lo4);
      sts128(vb + vd11, hi4);
    }
    fence_async_smem();
    wg_wait<0>();  // Q.K^T(i) and P.V(i - 1) done
    reg_fence(sc);
    reg_fence(o);
    reg_fence(pa);
    mbar_arrive_cta(empty0 + slot * 8);  // every thread: done reading the slot
    const int nv = n - u * BN, kt0 = start + u * BN;
    if (nv < BN || kt0 < lowj1) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int c = nt * 8 + (lane & 3) * 2 + (e & 1);
          if (c >= nv || kt0 + c < (e < 2 ? lowj0 : lowj1)) sc[nt][e] = NEG_INF;
        }
    }
    softmax_lazy<8>(sc, scale, m, l, o, pa);
    named_bar(1 + wg, 128);  // this warpgroup's FP16 V for tile i is complete (and its P.V(i - 1) done)
    wg_pv(o, pa, vd0, vd1, vd2, vd3);
  }
  wg_wait<0>();
  reg_fence(o);
  reg_fence(pa);
  if (last && wg == 1) {  // the block's own tokens (causal), on the warpgroup with fewer cached keys
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    ver_new_tile(nk, nvh, 0, mt + th * TOK0 / 2, lane, qa, scale, m, l, o);  // causal mask on global tokens
  }
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  TR(3);

  // --- warpgroup 1's partial -> shared ([value][thread], conflict-free); warpgroup 0 merges it into its own
  if (wg == 1 && mt * 16 < XR) {  // TH = 2: warps 2, 3 of each warpgroup hold only padding rows
#pragma unroll
    for (int dn = 0; dn < 8; ++dn)
#pragma unroll
      for (int e = 0; e < 4; ++e) wm[(dn * 4 + e) * 128 + wtid] = o[dn][e];
    wm[32 * 128 + wtid] = m[0], wm[33 * 128 + wtid] = m[1], wm[34 * 128 + wtid] = l[0], wm[35 * 128 + wtid] = l[1];
  }
  named_bar(3, 256);
  if (wg == 0) {
    if (mt * 16 < XR) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float m2 = wm[(32 + hf) * 128 + wtid], l2 = wm[(34 + hf) * 128 + wtid];
      const float mn = fmaxf(m[hf], m2), mu = mn == NEG_INF ? 0.f : mn;
      const float a = ex2(m[hf] - mu), a2 = ex2(m2 - mu);
      m[hf] = mn;
      l[hf] = l[hf] * a + l2 * a2;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        o[dn][2 * hf] = o[dn][2 * hf] * a + wm[(dn * 4 + 2 * hf) * 128 + wtid] * a2;
        o[dn][2 * hf + 1] = o[dn][2 * hf + 1] * a + wm[(dn * 4 + 2 * hf + 1) * 128 + wtid] * a2;
      }
    }
    // staged rows (owner-major: row r = token * 8 + query head goes to CTA r / RPC)
    const int q = lane & 3;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      uint32_t* p = (uint32_t*)stg + (mt * 16 + g + hf * 8) * PB;  // BF16 o pairs (columns dn * 8 + 2 q, + 1)
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) p[dn * 4 + q] = (uint32_t)f2bf(o[dn][2 * hf]) | ((uint32_t)f2bf(o[dn][2 * hf + 1]) << 16);
      if (q == 0) *(float2*)(p + 32) = make_float2(m[hf], l[hf]);
    }
    }
    fence_async_smem();  // the staged rows are read by the bulk copies (async proxy)
    named_bar(4, 128);
  }
  cluster_wait();  // every CTA's mbarrier is initialized
  if (tid >= 1 && tid < C) {  // the C - 1 peers (d == cr would be this CTA), staggered by sender rank
    const int d = (tid + (int)cr) % C;
    bulk_to_peer(mapa(su32(slots + (int)cr * RPC * PB), d), sm0 + OFF_STG + d * RPC * PB * 4, RPC * PB * 4,
                 mapa(bar_a, d));
  }
  mbar_wait_cluster(bar_a, 0);
  cluster_arrive_relaxed();  // received; once every CTA has arrived no copy touches anyone's shared memory
  TR(4);

  // --- this CTA's RPC rows: merge the C partials, epilogue
  if (act) {
    const int rr = tid >> 4;
    float mc[C], lc[C], mx = NEG_INF, Ls = 0.f;
    float4 oo = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float2 ml = *(const float2*)((c == (int)cr ? stg : slots) + (c * RPC + rr) * PB + 32);
      mc[c] = ml.x, lc[c] = ml.y;
      mx = fmaxf(mx, ml.x);
    }
    const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float f = ex2(mc[c] - mu);
      Ls += lc[c] * f;
      const uint2 w2 = *(const uint2*)((c == (int)cr ? stg : slots) + (c * RPC + rr) * PB + d0 / 2);
      const float4 v = make_float4(__uint_as_float(w2.x << 16), __uint_as_float(w2.x & 0xffff0000u),
                                   __uint_as_float(w2.y << 16), __uint_as_float(w2.y & 0xffff0000u));
      oo.x += v.x * f, oo.y += v.y * f, oo.z += v.z * f, oo.w += v.w * f;
    }
    const float sc = __fdividef(vs, Ls);
    oo.x *= sc, oo.y *= sc, oo.z *= sc, oo.w *= sc;
    oo.x = bf2f(f2bf(oo.x)), oo.y = bf2f(f2bf(oo.y)), oo.z = bf2f(f2bf(oo.z)), oo.w = bf2f(f2bf(oo.w));  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    float ss = oo.x * oo.x + oo.y * oo.y + oo.z * oo.z + oo.w * oo.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float y0 = oo.x * inv * sg[0], y1 = oo.y * inv * sg[1], y2 = oo.z * inv * sg[2], y3 = oo.w * inv * sg[3];
    *(uint2*)(out + (int64_t)(b * L + jR) * HQ * 64 + hqR * 64 + d0) =
        make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
  }
  cluster_wait();  // DSMEM lifetime: no CTA exits before every peer has received its rows
  TR(5);
}

// Merge the splits of the base's full-attention split kernels (cuda_full: ws_m / ws_l [B][NS][NP][BM], ws_acc
// [B][NS][NP][BM][64]; row r = head_in_pair * 8L + token * 8 + query head) with rmsnorm x sigmoid(gate): one CTA per
// (row, request, pair), SG split groups x 16 dim-quads, every load of a thread (KMAX splits) in flight at once.
template <int L, int KMAX, int SG>
__global__ void __launch_bounds__(SG * 16, 1) comb(const bf16_t* __restrict__ qkv, const float* __restrict__ ws_acc,
                                               const float* __restrict__ ws_m, const float* __restrict__ ws_l,
                                               const float* __restrict__ vsp, bf16_t* __restrict__ out, int NS, int HQ,
                                               int HKV) {
  constexpr int BM = 16 * L;
  __shared__ float red[SG][16][8];  // [split group][dim quad]: m, l, o[4], pad
  const int r = blockIdx.x, b = blockIdx.y, hp = blockIdx.z, NP = gridDim.z;
  const int tid = threadIdx.x, sg = tid >> 4, dq = tid & 15;
  float mk[KMAX], lk[KMAX];
  float4 vk[KMAX];
#pragma unroll
  for (int k = 0; k < KMAX; ++k) {
    const int sp = min(sg + SG * k, NS - 1);
    const int64_t i = ((int64_t)(b * NS + sp) * NP + hp) * BM + r;
    mk[k] = __ldcg(ws_m + i);
    lk[k] = __ldcg(ws_l + i);
    vk[k] = __ldcg((const float4*)(ws_acc + i * 64 + dq * 4));
  }
  const int h = r / (8 * L), j = (r % (8 * L)) >> 3, hq = (hp * 2 + h) * 8 + (r & 7);
  const int64_t QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  uint2 graw = make_uint2(0u, 0u);
  if (sg == 0) graw = *(const uint2*)(qkv + (int64_t)(b * L + j) * QROW + (HQ + 2 * HKV + hq) * 64 + dq * 4);
  float mx = NEG_INF;
#pragma unroll
  for (int k = 0; k < KMAX; ++k)
    if (sg + SG * k < NS) mx = fmaxf(mx, mk[k]);
  const float mu = mx == NEG_INF ? 0.f : mx;
  float Ls = 0.f;
  float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int k = 0; k < KMAX; ++k) {
    const float f = sg + SG * k < NS ? ex2(mk[k] - mu) : 0.f;
    Ls += lk[k] * f;
    o.x += vk[k].x * f, o.y += vk[k].y * f, o.z += vk[k].z * f, o.w += vk[k].w * f;
  }
  *(float4*)&red[sg][dq][0] = make_float4(mx, Ls, 0.f, 0.f);
  *(float4*)&red[sg][dq][4] = o;
  __syncthreads();
  if (sg != 0) return;
  float M = NEG_INF;
#pragma unroll
  for (int g = 0; g < SG; ++g) M = fmaxf(M, red[g][dq][0]);
  const float Mu = M == NEG_INF ? 0.f : M;
  float LL = 0.f;
  o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
  for (int g = 0; g < SG; ++g) {
    const float f = ex2(red[g][dq][0] - Mu);
    LL += red[g][dq][1] * f;
    const float4 v = *(const float4*)&red[g][dq][4];
    o.x += v.x * f, o.y += v.y * f, o.z += v.z * f, o.w += v.w * f;
  }
  const float sc = __fdividef(*vsp, LL);
  o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
  o.x = bf2f(f2bf(o.x)), o.y = bf2f(f2bf(o.y)), o.z = bf2f(f2bf(o.z)), o.w = bf2f(f2bf(o.w));  // BF16 attention output, as SGLang rounds it before the output RMSNorm
  float ss = o.x * o.x + o.y * o.y + o.z * o.z + o.w * o.w;
  ss += __shfl_xor_sync(0x0000ffffu, ss, 1);
  ss += __shfl_xor_sync(0x0000ffffu, ss, 2);
  ss += __shfl_xor_sync(0x0000ffffu, ss, 4);
  ss += __shfl_xor_sync(0x0000ffffu, ss, 8);
  const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
  const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
  float y[4] = {o.x, o.y, o.z, o.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) y[i] = __fdividef(y[i] * inv, 1.f + __expf(-g4[i]));
  *(uint2*)(out + (int64_t)(b * L + j) * HQ * 64 + hq * 64 + dq * 4) =
      make_uint2((uint32_t)f2bf(y[0]) | ((uint32_t)f2bf(y[1]) << 16), (uint32_t)f2bf(y[2]) | ((uint32_t)f2bf(y[3]) << 16));
}

// Full-attention verify (L = 8) at batch 1 in one launch: 4 warpgroups = (KV head h, tile parity p). Tile t (64 keys,
// whole 128-B K and V rows of both heads) is loaded once into parity (t & 1)'s ring by that parity's 8 warps and used by
// its two warpgroups (one per head), so each row is read once and two tiles are in flight per CTA at a time (the
// concurrency of 2 CTAs/SM in one CTA). The attn_v core per warpgroup, BF16 P.V. Parity partials merge in shared
// memory; splits merge through the cluster (one bulk copy per owner) and an atomic ticket across clusters, as in ver.
template <int ST, int C>
__global__ void __launch_bounds__(512, 1) verq(FB_ARGS) {
  constexpr int L = 8, BN = 64, NT = 512, ROWS = 128, RPC = ROWS / C, TILE = BN * 256;
  constexpr int PB = 36;  // words per split partial row: o / l as 64 BF16, then FP32 (m, l), pad (144 B)
  // 1024-aligned carve-up: rings [parity][ST][TILE] | BF16 V [warpgroup][2][64][128 B] | E4M3 queries [head][64][64 B] |
  // new keys [16][128 B] | new values BF16 [16][256 B] | ring mbarriers [parity][full ST | empty ST] | cluster mbarrier,
  // flag | cluster slots [C][RPC][PART] | the split's cache rows. After the loop the rings hold the parity-1 partials
  // and the V area the staged rows.
  constexpr int OFF_VH = 2 * ST * TILE, OFF_Q = OFF_VH + 4 * 2 * BN * 128, OFF_NK = OFF_Q + 2 * 64 * 64;
  constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_BAR = OFF_NV + 16 * 256, OFF_CB = OFF_BAR + 2 * ST * 16;
  constexpr int OFF_SL = OFF_CB + 16, OFF_IDX = OFF_SL + C * RPC * PART * 4;
  static_assert(ROWS % C == 0 && RPC * 16 <= NT && 2 * 36 * 128 * 4 <= OFF_VH && ROWS * PART * 4 <= OFF_Q - OFF_VH,
                "layout");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
  const uint32_t sm0 = su32(sm), bar_a = sm0 + OFF_CB;
  uint8_t* nk = sm + OFF_NK;
  uint8_t* nvh = sm + OFF_NV;
  float* slots = (float*)(sm + OFF_SL);
  int* idx = (int*)(sm + OFF_IDX);
  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int wg = warp >> 2, h = wg & 1, par = wg >> 1, mt = warp & 3, lw = warp & 7, wtid = tid & 127, g = lane >> 2;
  const uint32_t cr = cluster_rank();
  const int NCL = NS / C, kcl = s / C;
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  TR(0);

  // --- the split's page-table rows first (fixed chunks: nothing to wait for), then the other loads
  const int seq = seq_lens[b];
  const int span = pts * page, start = s * chunk;
  const int64_t prow = (int64_t)b * pts;
  PtRows<NT> rows;
  rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
  const float ks = *ksp, vs = *vsp;
  const bool act = tid < RPC * 16;  // finalizing threads: row cr * RPC + (tid >> 4), dims (tid & 15) * 4 ..
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
  const int jR = (R & 63) >> 3, hqR = (hp * 2 + (R >> 6)) * 8 + (R & 7);
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)(b * L + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  uint4 qraw[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {  // item tid + 512 k: row = head * 64 + token * 8 + query head, dims part * 8 ..
    const int it = tid + k * NT, row = it >> 3, j = (row & 63) >> 3;
    qraw[k] = *(const uint4*)(qkv + (int64_t)(b * L + j) * QROW + ((hp * 2 + (row >> 6)) * 8 + (row & 7)) * 64 +
                              (it & 7) * 8);
  }
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  int64_t loc = 0;
  if (last && tid < 128) {  // new token tid >> 4, head (tid >> 3) & 1, dims (tid & 7) * 8 ..
    const int jn = tid >> 4, hh = (tid >> 3) & 1;
    const bf16_t* base = qkv + (int64_t)(b * L + jn) * QROW + (tid & 7) * 8;
    kraw = *(const uint4*)(base + (HQ + hp * 2 + hh) * 64);
    vraw = *(const uint4*)(base + (HQ + HKV + hp * 2 + hh) * 64);
    loc = cache_loc[b * L + jn];
  }
  rows.store(pt, prow, page, idx, tid);
  const int n = max(0, min(start + chunk, seq) - start);
  const int ntiles = (n + BN - 1) / BN, nt_p = ntiles > par ? (ntiles - par + 1) / 2 : 0;  // tiles par, par + 2, ..
  if (tid == 0)
    for (int i = 0; i < 2 * ST; ++i) {
      mbar_init(sm0 + OFF_BAR + (i / ST) * ST * 16 + (i % ST) * 8, 256);      // full: the parity's 256 threads
      mbar_init(sm0 + OFF_BAR + (i / ST) * ST * 16 + ST * 8 + (i % ST) * 8, 256);  // empty: the parity's 256 threads
    }
  __syncthreads();
  TR(1);

  // --- this parity's ring: warp lw loads tokens 8 lw + (lane >> 3) + 4 k of every tile (K and V rows, chunk lane & 7)
  const uint32_t ring = sm0 + par * ST * TILE, full0 = sm0 + OFF_BAR + par * ST * 16, empty0 = full0 + ST * 8;
  const int ch = lane & 7;
  const uint8_t* kbase = kc + hp * 128 + ch * 16;
  const uint8_t* vbase = vc + hp * 128 + ch * 16;
  const int tw0 = 8 * lw + (lane >> 3);
  auto issue = [&](int i) {
    const uint32_t sb = ring + (i % ST) * TILE;
    const int t0 = (par + 2 * i) * BN;
    int64_t r[2];
#pragma unroll
    for (int k = 0; k < 2; ++k) r[k] = t0 + tw0 + 4 * k < n ? idx[t0 + tw0 + 4 * k] : 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) cp16(sb + swz(tw0 + 4 * k, ch), kbase + r[k] * KVROW, t0 + tw0 + 4 * k < n ? 16 : 0);
#pragma unroll
    for (int k = 0; k < 2; ++k)
      cp16(sb + BN * 128 + swz(tw0 + 4 * k, ch), vbase + r[k] * KVROW, t0 + tw0 + 4 * k < n ? 16 : 0);
    cp_arrive(full0 + (i % ST) * 8);
  };
  for (int i = 0; i < ST && i < nt_p; ++i) issue(i);

  // --- while the rows load: queries -> RMSNorm -> E4M3 (64B-swizzled for the Q.K^T wgmma); the new keys/values
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int it = tid + k * NT, row = it >> 3, part = it & 7;
    float x[8];
    bf16x8(qraw[k], x);
    rms8(x, 1.f);
    *(uint2*)(sm + OFF_Q + (row >> 6) * 64 * 64 + sw64(row & 63, part >> 1) + (part & 1) * 8) = pack8_e4m3(x);
  }
  if (last) {
    if (tid < 128) {
      const int jn = tid >> 4, hh = (tid >> 3) & 1, part = tid & 7;
      float k8[8], v8[8];
      bf16x8(kraw, k8);
      bf16x8(vraw, v8);
      rms8(k8, 1.f / ks);
#pragma unroll
      for (int i = 0; i < 8; ++i) v8[i] *= 1.f / vs;
      const uint2 kq = pack8_e4m3(k8), vq = pack8_e4m3(v8);
      *(uint2*)(kc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = kq;
      *(uint2*)(vc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = vq;
      *(uint2*)(nk + swz(jn, hh * 4 + (part >> 1)) + (part & 1) * 8) = kq;
      uint4 vf;
      f8x4_to_bf4(vq.x, vf.x, vf.y);
      f8x4_to_bf4(vq.y, vf.z, vf.w);
      *(uint4*)(nvh + sw256(jn, hh * 8 + part)) = vf;
    } else if (tid < 256) {  // rows 8..15 of the new-token tiles are zero
      const int i = tid - 128;
      if (i < 64) *(uint4*)(nk + 8 * 128 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)(nvh + 8 * 256 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  fence_async_smem();  // the queries are read by wgmma (async proxy)
  __syncthreads();
  TR(2);
  if (tid == NT - 1) {  // the cluster mbarrier for the split merge (its init fence runs while the rows load)
    mbar_init(bar_a, 1);
    mbar_expect_tx(bar_a, (C - 1) * RPC * PB * 4);  // the C - 1 peers' rows (this CTA's own stay in staging)
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_arrive_relaxed();

  // --- main loop: this warpgroup's tiles (parity par) for KV head h; warp mt = its 16 query rows
  const uint32_t qaddr = sm0 + OFF_Q + h * 64 * 64;
  const float scale = scale_base * ks;
  float sg[4];
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
  }
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, l[2] = {0.f, 0.f};
  const int tk0 = wtid >> 2, tk1 = tk0 + 32, cc = wtid & 3;
  const uint32_t vs0 = BN * 128 + swz(tk0, h * 4 + cc), vs1 = BN * 128 + swz(tk1, h * 4 + cc);
  const uint32_t vhh = sm0 + OFF_VH + wg * 2 * BN * 128;
  const uint32_t vd00 = swz(tk0, 2 * cc), vd01 = swz(tk0, 2 * cc + 1), vd10 = swz(tk1, 2 * cc), vd11 = swz(tk1, 2 * cc + 1);
  const uint64_t kdesc = gdesc(ring + h * 64, 16, 1024), vdesc = gdesc(vhh, 16, 1024);
  const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
  uint32_t pa[4][4];
  for (int i = 0; i < nt_p; ++i) {
    const int slot = i % ST, t = par + 2 * i;
    const uint64_t kd0 = kdesc + (uint64_t)(slot * (TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vd0 = vdesc + (uint64_t)((i & 1) * (BN * 128 >> 4)), vd1 = vd0 + (2048 >> 4),
                   vd2 = vd0 + 2 * (2048 >> 4), vd3 = vd0 + 3 * (2048 >> 4);
    mbar_wait_cta(full0 + slot * 8, (i / ST) & 1);
    fence_async_smem();  // box 3 mk_kfence (Codex 06ad2d45): cp.async-landed K (generic proxy) -> the QK wgmma (async proxy)
    float sc[8][4];
    wg_qk(sc, qd0, qd1, kd0, kd1);
    if (i >= 1 && i + ST - 1 < nt_p) {  // refill the slot this parity's 8 warps released during tile i - 1
      mbar_wait_cta(empty0 + ((i - 1) % ST) * 8, ((i - 1) / ST) & 1);
      issue(i + ST - 1);
    }
    {
      const uint32_t sb = ring + slot * TILE, vb = vhh + (i & 1) * BN * 128;
      uint4 lo4, hi4;
      f8x16_to_bf16(lds128(sb + vs0), lo4, hi4);
      sts128(vb + vd00, lo4);
      sts128(vb + vd01, hi4);
      f8x16_to_bf16(lds128(sb + vs1), lo4, hi4);
      sts128(vb + vd10, lo4);
      sts128(vb + vd11, hi4);
    }
    fence_async_smem();
    wg_wait<0>();  // Q.K^T(i) and P.V(i - 1) done
    reg_fence(sc);
    reg_fence(o);
    reg_fence(pa);
    mbar_arrive_cta(empty0 + slot * 8);  // every thread: done reading the slot
    const int nv = n - t * BN;
    if (nv < BN) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    }
    softmax_lazy<8>(sc, scale, m, l, o, pa);
    named_bar(1 + wg, 128);  // this warpgroup's BF16 V for tile i is complete (and its P.V(i - 1) done)
    wg_pv(o, pa, vd0, vd1, vd2, vd3);
  }
  wg_wait<0>();
  reg_fence(o);
  reg_fence(pa);
  if (last && par == 1) {  // the block's own tokens (causal), on the parity with fewer (or equal) tiles
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    ver_new_tile(nk, nvh, h, mt, lane, qa, scale, m, l, o);
  }
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  TR(3);

  // --- parity 1 -> shared ([head][value][thread], conflict-free); parity 0 merges it and stages the head's 64 rows
  __syncthreads();  // every warpgroup is out of the rings and V tiles
  float* pm = (float*)sm + h * 36 * 128;
  if (par == 1) {
#pragma unroll
    for (int dn = 0; dn < 8; ++dn)
#pragma unroll
      for (int e = 0; e < 4; ++e) pm[(dn * 4 + e) * 128 + wtid] = o[dn][e];
    pm[32 * 128 + wtid] = m[0], pm[33 * 128 + wtid] = m[1], pm[34 * 128 + wtid] = l[0], pm[35 * 128 + wtid] = l[1];
  }
  __syncthreads();
  if (par == 0) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float m2 = pm[(32 + hf) * 128 + wtid], l2 = pm[(34 + hf) * 128 + wtid];
      const float mn = fmaxf(m[hf], m2), mu = mn == NEG_INF ? 0.f : mn;
      const float a = ex2(m[hf] - mu), a2 = ex2(m2 - mu);
      m[hf] = mn;
      l[hf] = l[hf] * a + l2 * a2;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        o[dn][2 * hf] = o[dn][2 * hf] * a + pm[(dn * 4 + 2 * hf) * 128 + wtid] * a2;
        o[dn][2 * hf + 1] = o[dn][2 * hf + 1] * a + pm[(dn * 4 + 2 * hf + 1) * 128 + wtid] * a2;
      }
    }
    float* stg = (float*)(sm + OFF_VH);  // owner-major rows (owner = row / RPC)
    const int q = lane & 3;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      float* p = stg + (h * 64 + mt * 16 + g + hf * 8) * PB;
      const float il = l[hf] > 0.f ? __fdividef(1.f, l[hf]) : 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) ((uint32_t*)p)[dn * 4 + q] = bf2pack(o[dn][2 * hf] * il, o[dn][2 * hf + 1] * il);
      if (q == 0) *(float2*)(p + 32) = make_float2(m[hf], l[hf]);
    }
    fence_async_smem();  // the staged rows are read by the bulk copies (async proxy)
  }
  __syncthreads();
  cluster_wait();  // every CTA's mbarrier is initialized
  if (tid >= 1 && tid < C) {  // the C - 1 peers (d == cr would be this CTA), staggered by sender rank
    const int d = (tid + (int)cr) % C;
    bulk_to_peer(mapa(su32(slots + (int)cr * RPC * PB), d), sm0 + OFF_VH + d * RPC * PB * 4, RPC * PB * 4,
                 mapa(bar_a, d));
  }
  mbar_wait_cluster(bar_a, 0);
  cluster_arrive_relaxed();  // received; once every CTA has arrived no copy touches anyone's shared memory
  TR(4);

  // --- this CTA's RPC rows: merge the C partials; then workspace + ticket across clusters; epilogue
  const int rr = tid >> 4;
  float4 oo = make_float4(0.f, 0.f, 0.f, 0.f);
  float mx = NEG_INF, Ls = 0.f;
  if (act) {
    float mc[C], lc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float2 ml = *(const float2*)((c == (int)cr ? (const float*)(sm + OFF_VH) : slots) + (c * RPC + rr) * PB + 32);
      mc[c] = ml.x, lc[c] = ml.y;
      mx = fmaxf(mx, ml.x);
    }
    const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float f = lc[c] * ex2(mc[c] - mu);
      Ls += f;
      const float4 v = bf4f(*(const uint2*)((c == (int)cr ? (const float*)(sm + OFF_VH) : slots) + (c * RPC + rr) * PB + d0 / 2));
      oo.x += v.x * f, oo.y += v.y * f, oo.z += v.z * f, oo.w += v.w * f;
    }
  }
  bool fin = true;
  if (NCL > 1) {
    const int64_t wrow = ((int64_t)(b * npairs + hp) * ROWS + R) * NCL;
    if (act) {
      float* p = ws + (wrow + kcl) * PB;
      const float il = Ls > 0.f ? __fdividef(1.f, Ls) : 0.f;
      *(uint2*)(p + d0 / 2) = make_uint2(bf2pack(oo.x * il, oo.y * il), bf2pack(oo.z * il, oo.w * il));
      if (d0 == 0) *(float2*)(p + 32) = make_float2(mx, Ls);
    }
    __syncthreads();
    int lastc = 0;
    if (tid == 0) {  // release this CTA's partial (bar.sync makes it cumulative), acquire the others' on the last
      int* c = cnt + (b * npairs + hp) * C + cr;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      lastc = old == NCL - 1;
      if (lastc) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    fin = __syncthreads_or(lastc) != 0;  // the barrier broadcasts thread 0's ticket (no shared flag)
    if (fin && act) {  // the NCL cluster partials of this row, 16 at a time with every load in flight
      mx = NEG_INF;
      Ls = 0.f;
      oo = make_float4(0.f, 0.f, 0.f, 0.f);
      for (int k0 = 0; k0 < NCL; k0 += 16) {
        float2 ml[16];
        uint2 vb[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float* p = ws + (wrow + min(k0 + k, NCL - 1)) * PB;
          ml[k] = __ldcg((const float2*)(p + 32));
          vb[k] = __ldcg((const uint2*)(p + d0 / 2));
        }
#pragma unroll
        for (int k = 0; k < 16; ++k)
          if (k0 + k >= NCL) ml[k].x = NEG_INF, ml[k].y = 0.f;
        float mn = mx;
#pragma unroll
        for (int k = 0; k < 16; ++k) mn = fmaxf(mn, ml[k].x);
        const float mu = mn == NEG_INF ? 0.f : mn, a = ex2(mx - mu);
        Ls *= a, oo.x *= a, oo.y *= a, oo.z *= a, oo.w *= a;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          const float f = ml[k].y * ex2(ml[k].x - mu);
          const float4 v = bf4f(vb[k]);
          Ls += f;
          oo.x += v.x * f, oo.y += v.y * f, oo.z += v.z * f, oo.w += v.w * f;
        }
        mx = mn;
      }
    }
  }
  if (fin && act) {
    const float sc = __fdividef(vs, Ls);
    oo.x *= sc, oo.y *= sc, oo.z *= sc, oo.w *= sc;
    oo.x = bf2f(f2bf(oo.x)), oo.y = bf2f(f2bf(oo.y)), oo.z = bf2f(f2bf(oo.z)), oo.w = bf2f(f2bf(oo.w));  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    float ss = oo.x * oo.x + oo.y * oo.y + oo.z * oo.z + oo.w * oo.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float y0 = oo.x * inv * sg[0], y1 = oo.y * inv * sg[1], y2 = oo.z * inv * sg[2], y3 = oo.w * inv * sg[3];
    *(uint2*)(out + (int64_t)(b * L + jR) * HQ * 64 + hqR * 64 + d0) =
        make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
  }
  cluster_wait();  // DSMEM lifetime: no CTA exits before every peer has received its rows
  TR(5);
}


// ---- verq_ws helpers (box 8): attn_vq's FP8 P.V pieces for namespace fb ----
constexpr int WS_PREG = 40, WS_CREG = 104;  // 640 threads at 96 registers: 128 x 40 + 512 x 104 <= 640 x 96
constexpr float WS_LAZY8 = 0.75f, WS_P8_SHIFT = 8.f, WS_P8_UNIT = 1.f / 256.f;  // v7t's E4M3 floor (offset 8)
DEV void ws_stsm4(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};" ::"r"(a), "r"(r0), "r"(r1), "r"(r2),
               "r"(r3)
               : "memory");
}
DEV uint32_t ws_e4m3x4(float a, float b, float c, float e) {  // four floats -> four E4M3 bytes (a lowest)
  uint16_t lo, hi;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(e));
  return (uint32_t)lo | ((uint32_t)hi << 16);
}
// O[64x64] += P[64x64] V[64x64] in E4M3: two k32 steps, A (P) from registers, B (V^T, K-major, 64-byte swizzle) from
// shared memory (attn_vq's wg_pv8_batch)
DEV void ws_pv8(float (&d)[8][4], const uint32_t (&a)[2][4], uint64_t db0, uint64_t db1) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %42, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " FB_WG_D32 ", {%32,%33,%34,%35}, %40, p, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " FB_WG_D32 ", {%36,%37,%38,%39}, %41, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : FB_WG_ACC(d)
               : "r"(a[0][0]), "r"(a[0][1]), "r"(a[0][2]), "r"(a[0][3]), "r"(a[1][0]), "r"(a[1][1]), "r"(a[1][2]),
                 "r"(a[1][3]), "l"(db0), "l"(db1), "r"(0)
               : "memory");
}
DEV void ws_red4(float* p, float a, float b, float c, float d) {  // FP32 adds into global memory (no return)
  asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(a), "f"(b), "f"(c), "f"(d) : "memory");
}
DEV void ws_red1(float* p, float a) { asm volatile("red.global.add.f32 [%0], %1;" ::"l"(p), "f"(a) : "memory"); }
// half tile: S[64x32] = Q[64x64] K[32x64]^T, E4M3, two k32 steps, both from shared (the first 32 keys of the slot)
DEV void ws_qk32(float (&d)[4][4], uint64_t da0, uint64_t da1, uint64_t db0, uint64_t db1) {
  asm volatile("{\n.reg .pred p0, p1;\nsetp.ne.b32 p0, %20, 0;\nsetp.eq.b32 p1, %20, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %18, p0, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n32k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %17, %19, p1, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : "+f"(d[0][0]), "+f"(d[0][1]), "+f"(d[0][2]), "+f"(d[0][3]), "+f"(d[1][0]), "+f"(d[1][1]), "+f"(d[1][2]),
                 "+f"(d[1][3]), "+f"(d[2][0]), "+f"(d[2][1]), "+f"(d[2][2]), "+f"(d[2][3]), "+f"(d[3][0]), "+f"(d[3][1]),
                 "+f"(d[3][2]), "+f"(d[3][3])
               : "l"(da0), "l"(da1), "l"(db0), "l"(db1), "r"(0)
               : "memory");
}
// half tile: O[64x64] += P[64x32] V[32x64], E4M3, one k32 step (V^T keys 0-31)
DEV void ws_pv8h(float (&d)[8][4], const uint32_t (&a)[4], uint64_t db0) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.b32 p, %37, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 " FB_WG_D32 ", {%32,%33,%34,%35}, %36, p, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\n}\n"
               : FB_WG_ACC(d)
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db0), "r"(0)
               : "memory");
}
// bar.sync on named barrier id over n threads, returning whether any of them passed a nonzero pred
DEV int ws_bar_or(int id, int n, int pred) {
  int r;
  asm volatile("{\n.reg .pred p, q;\nsetp.ne.s32 p, %1, 0;\nbar.red.or.pred q, %2, %3, p;\nselp.s32 %0, 1, 0, q;\n}\n"
               : "=r"(r) : "r"(pred), "r"(id), "r"(n) : "memory");
  return r;
}

template <int ST, int C, int SIDE = 0, int TGT = 0>  // arch C1 (mk_c1v2.py): SIDE 1 / 3 primary with a side grid (3: no PDL
                                                    // trigger, the sanitizer form), 2 side CTA; TGT the ticket target
__global__ void __launch_bounds__(640, 1) verq_ws(FB_ARGS) {
  constexpr int L = 8, BN = 64, NT = 640, NTC = 512, ROWS = 128, RPC = ROWS / C, TILE = BN * 256;
  constexpr int PB = 36;  // words per split partial row: o / l as 64 BF16, then FP32 (m, l), pad (144 B)
  // 1024-aligned carve-up: rings [parity][ST][TILE] | BF16 V [warpgroup][2][64][128 B] | E4M3 queries [head][64][64 B] |
  // new keys [16][128 B] | new values BF16 [16][256 B] | ring mbarriers [parity][full ST | empty ST] | cluster mbarrier,
  // flag | cluster slots [C][RPC][PART] | the split's cache rows. After the loop the rings hold the parity-1 partials
  // and the V area the staged rows.
  // verq_ws: no BF16 V area (V^T goes over each slot's keys); OFF_VH is only the staged rows after the loop, and the
  // ring mbarriers are [parity][landed ST | kfree ST | vready ST | empty ST]
  constexpr int OFF_VH = 2 * ST * TILE, OFF_Q = OFF_VH + 35 * 1024, OFF_NK = OFF_Q + 2 * 64 * 64;
  constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_BAR = OFF_NV + 16 * 256, OFF_CB = OFF_BAR + 2 * 4 * ST * 8;
  constexpr int OFF_SL = OFF_CB + 16, OFF_IDX = OFF_SL + C * RPC * PART * 4;
  static_assert(ROWS % C == 0 && RPC * 16 <= NT && 2 * 36 * 128 * 4 <= OFF_VH && ROWS * PART * 4 <= OFF_Q - OFF_VH,
                "layout");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
  const uint32_t sm0 = su32(sm), bar_a = sm0 + OFF_CB;
  uint8_t* nk = sm + OFF_NK;
  uint8_t* nvh = sm + OFF_NV;
  float* slots = (float*)(sm + OFF_SL);
  int* idx = (int*)(sm + OFF_IDX);
  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int wg = warp >> 2, h = wg & 1, par = wg >> 1, mt = warp & 3, lw = warp & 7, wtid = tid & 127, g = lane >> 2;
  const uint32_t cr = cluster_rank();
  const int NCL = NS / C, kcl = s / C;
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = SIDE != 2 && s == NS - 1;  // arch C1: the primary's last CTA keeps the new tokens
  TR(0);
  if constexpr (SIDE == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // arch C1: the side grid may launch

  // --- the split's page-table rows first (fixed chunks: nothing to wait for), then the other loads
  const int seq = seq_lens[b];
  const int span = pts * page, start = (SIDE == 2 ? window : 0) + s * chunk;  // arch C1: a side CTA starts at window (= the primary's end)
  const int64_t prow = (int64_t)b * pts;
  PtRows<NT> rows;
  rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
  const float ks = *ksp, vs = *vsp;
  const bool act = tid < RPC * 16;  // finalizing threads: row cr * RPC + (tid >> 4), dims (tid & 15) * 4 ..
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
  const int jR = (R & 63) >> 3, hqR = (hp * 2 + (R >> 6)) * 8 + (R & 7);
  uint4 qraw[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {  // item tid + 512 k: row = head * 64 + token * 8 + query head, dims part * 8 ..
    const int it = min(tid, NTC - 1) + k * NTC, row = it >> 3, j = (row & 63) >> 3;
    qraw[k] = *(const uint4*)(qkv + (int64_t)(b * L + j) * QROW + ((hp * 2 + (row >> 6)) * 8 + (row & 7)) * 64 +
                              (it & 7) * 8);
  }
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  int64_t loc = 0;
  if (last && tid < 128) {  // new token tid >> 4, head (tid >> 3) & 1, dims (tid & 7) * 8 ..
    const int jn = tid >> 4, hh = (tid >> 3) & 1;
    const bf16_t* base = qkv + (int64_t)(b * L + jn) * QROW + (tid & 7) * 8;
    kraw = *(const uint4*)(base + (HQ + hp * 2 + hh) * 64);
    vraw = *(const uint4*)(base + (HQ + HKV + hp * 2 + hh) * 64);
    loc = cache_loc[b * L + jn];
  }
  rows.store(pt, prow, page, idx, tid);
  const int n = max(0, min(start + chunk, seq) - start);
  const int ntiles = (n + BN - 1) / BN, nt_p = ntiles > par ? (ntiles - par + 1) / 2 : 0;  // tiles par, par + 2, ..
  if (tid == 0)  // ring mbarriers (CTA scope: the barrier below publishes them)
    for (int i = 0; i < 2 * ST; ++i) {
      const uint32_t bp = sm0 + OFF_BAR + (i / ST) * 4 * ST * 8 + (i % ST) * 8;
      mbar_init(bp, 64);                // landed: the parity's 64 producer threads (cp.async arrivals)
      mbar_init(bp + ST * 8, 256);      // kfree: both of the parity's math warpgroups read the keys
      mbar_init(bp + 2 * ST * 8, 64);   // vready: V^T written
      mbar_init(bp + 3 * ST * 8, 256);  // empty: both math warpgroups' P.V done
    }
  __syncthreads();
  TR(1);

  if (wg == 4) {  // --- producer warpgroup: the gather of both parities and E4M3 V^T over each slot's keys
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(WS_PREG));
    const int pq = warp - 16, pp = pq >> 1, ptid = (pq & 1) * 32 + lane;  // parity pp, thread ptid of its 64
    const uint32_t ringp = sm0 + pp * ST * TILE, bp = sm0 + OFF_BAR + pp * 4 * ST * 8;
    const int ntp = ntiles > pp ? (ntiles - pp + 1) / 2 : 0;  // tiles pp, pp + 2, ..
    const int ch = ptid & 7, tw = ptid >> 3;
    const uint8_t* kb = kc + hp * 128 + ch * 16;
    const uint8_t* vb = vc + hp * 128 + ch * 16;
    auto issue = [&](int u, int sl) {  // the parity's tile u into slot sl: tokens tw + 8 i, 16-B chunk ch of K and V
      const uint32_t sb = ringp + sl * TILE;
      const int t0 = (pp + 2 * u) * BN;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int tok = tw + 8 * i, j = t0 + tok;
        const int64_t r = j < n ? idx[j] : 0;
        const int z = j < n ? 16 : 0;
        cp16(sb + swz(tok, ch), kb + r * KVROW, z);
        cp16(sb + BN * 128 + swz(tok, ch), vb + r * KVROW, z);
      }
      cp_arrive(bp + sl * 8);
    };
    for (int u = 0; u < ST && u < ntp; ++u) issue(u, u);
    if (tid == NT - 1) {  // the cluster mbarrier of the split merge: its init fence (~0.5 us) runs while the tiles land,
      mbar_init(bar_a, 1);  // off the math warpgroups and off the CTA barrier (ATTN-LEADER-HUNT item 1)
      mbar_expect_tx(bar_a, SIDE == 2 ? 0 : (C - 1) * RPC * PB * 4);  // the C - 1 peers' rows (arch C1: a side CTA has no peers)
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive_relaxed();  // the math warpgroups arrive after their query prep
    // attn_vq's transpose_v8 with 2 warps per parity: this warp takes the 16-key blocks pq & 1 and (pq & 1) + 2, for
    // each the units (head hh, dims 32 (e & 1) ..): ldmatrix.trans of four 8x8 b16 tiles, a byte transpose of key pairs
    // (prmt), one stmatrix. Inside each 16 keys, slot 4c + e holds key 2c + (e & 1) + 8 (e >> 1): the order of each
    // math lane's own accumulator columns, so P goes into the k32 A fragment unmoved.
    const int pi = lane & 7, pj = (lane >> 3) & 3;
    for (int u = 0; u < ntp; ++u) {
      const int sl = u % ST;
      const uint32_t ph = (u / ST) & 1, sb = ringp + sl * TILE;
      mbar_wait_cta(bp + sl * 8, ph);  // landed
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        const int kbk = (pq & 1) + 2 * w;
        uint32_t r[4][4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hh = e >> 1, dd = (e & 1) * 32;
          ldsm4t(sb + BN * 128 + swz(16 * kbk + pi + 8 * (pj & 1), 4 * hh + dd / 16 + (pj >> 1)), r[e][0], r[e][1], r[e][2],
                 r[e][3]);
        }
        if (w == 0) mbar_wait_cta(bp + ST * 8 + sl * 8, ph);  // kfree: both math warpgroups are done with the keys
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hh = e >> 1, dd = (e & 1) * 32, dim = dd + 2 * pi + (pj & 1) + 16 * (pj >> 1);
          ws_stsm4(sb + hh * 4096 + sw64(dim, kbk), prmt(r[e][0], r[e][1], 0x6420), prmt(r[e][0], r[e][1], 0x7531),
                   prmt(r[e][2], r[e][3], 0x6420), prmt(r[e][2], r[e][3], 0x7531));
        }
      }
      fence_async_smem();  // V^T is read by the math warpgroups' P.V wgmma (async proxy)
      mbar_arrive_cta(bp + 2 * ST * 8 + sl * 8);  // vready
      if (u >= 1 && u + ST - 1 < ntp) {  // refill the previous tile's slot once its P.V is done
        const int ps = (u - 1) % ST;
        mbar_wait_cta(bp + 3 * ST * 8 + ps * 8, ((u - 1) / ST) & 1);  // empty
        issue(u + ST - 1, ps);
      }
    }
    cluster_wait();  // the phases of the cluster barrier the math warpgroups use around the merge (no work here)
    cluster_arrive_relaxed();
    cluster_wait();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(WS_CREG));

  // --- while the rows load: queries -> RMSNorm -> E4M3 (64B-swizzled for the Q.K^T wgmma); the new keys/values
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int it = tid + k * NTC, row = it >> 3, part = it & 7;
    float x[8];
    bf16x8(qraw[k], x);
    rms8(x, 1.f);
    *(uint2*)(sm + OFF_Q + (row >> 6) * 64 * 64 + sw64(row & 63, part >> 1) + (part & 1) * 8) = pack8_e4m3(x);
  }
  if (last) {
    if (tid < 128) {
      const int jn = tid >> 4, hh = (tid >> 3) & 1, part = tid & 7;
      float k8[8], v8[8];
      bf16x8(kraw, k8);
      bf16x8(vraw, v8);
      rms8(k8, 1.f / ks);
#pragma unroll
      for (int i = 0; i < 8; ++i) v8[i] *= 1.f / vs;
      const uint2 kq = pack8_e4m3(k8), vq = pack8_e4m3(v8);
      *(uint2*)(kc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = kq;
      *(uint2*)(vc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = vq;
      *(uint2*)(nk + swz(jn, hh * 4 + (part >> 1)) + (part & 1) * 8) = kq;
      uint4 vf;
      f8x4_to_bf4(vq.x, vf.x, vf.y);
      f8x4_to_bf4(vq.y, vf.z, vf.w);
      *(uint4*)(nvh + sw256(jn, hh * 8 + part)) = vf;
    } else if (tid < 256) {  // rows 8..15 of the new-token tiles are zero
      const int i = tid - 128;
      if (i < 64) *(uint4*)(nk + 8 * 128 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)(nvh + 8 * 256 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  fence_async_smem();  // the queries are read by wgmma (async proxy)
  named_bar(5, NTC);
  TR(2);
  cluster_arrive_relaxed();

  // --- main loop: this warpgroup's tiles (parity par) for KV head h; warp mt = its 16 query rows
  const uint32_t qaddr = sm0 + OFF_Q + h * 64 * 64;
  const float scale = scale_base * ks;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, lacc[2] = {0.f, 0.f};  // FP32 row sums of the unrounded P (rows r, r + 8)
  const uint32_t ring = sm0 + par * ST * TILE, bp = sm0 + OFF_BAR + par * 4 * ST * 8;
  const uint64_t kdesc = gdesc(ring + h * 64, 16, 1024), vtdesc = gdesc64(ring + h * 4096);
  const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
  // attn_vq's lazy-rescale state per row: m + LAZY8 (the rescale test) and m - P8_SHIFT (P = 2^(s scale - mu))
  float th[2] = {NEG_INF, NEG_INF}, mu[2] = {-WS_P8_SHIFT, -WS_P8_SHIFT};
  uint32_t pa[2][4];  // P as E4M3, the two k32 A fragments
  // half: this parity's last tile is the split's last and holds at most 32 keys -> peeled, at N = 32
  const bool hlast = nt_p > 0 && par + 2 * (nt_p - 1) == ntiles - 1 && n - (ntiles - 1) * BN <= 32;
  for (int i = 0; i < nt_p - (hlast ? 1 : 0); ++i) {
    const int slot = i % ST, t = par + 2 * i;
    const uint32_t ph = (i / ST) & 1;
    const uint64_t kd0 = kdesc + (uint64_t)(slot * (TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vt0 = vtdesc + (uint64_t)(slot * (TILE >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
    mbar_wait_cta(bp + slot * 8, ph);  // landed
    fence_async_smem();
    float sc[8][4];
    wg_qk(sc, qd0, qd1, kd0, kd1);
    wg_wait<0>();  // Q.K^T(i) done
    reg_fence(sc);
    reg_fence(o);
    reg_fence(pa);
    mbar_arrive_cta(bp + ST * 8 + slot * 8);  // kfree: this thread is done with the slot's keys
    const int nv = n - t * BN;
    if (nv < BN) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    }
    {  // attn_vq's softmax_lazy<8, 4> with the hoisted state; row maxima as trees (v7u: FP32 row sums)
      float r[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float q[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) q[nt] = fmaxf(sc[nt][2 * e], sc[nt][2 * e + 1]);
        r[e] = fmaxf(fmaxf(fmaxf(q[0], q[1]), fmaxf(q[2], q[3])), fmaxf(fmaxf(q[4], q[5]), fmaxf(q[6], q[7])));
        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
      }
      const float t0 = r[0] * scale, t1 = r[1] * scale;
      if (__any_sync(0xffffffffu, t0 > th[0] || t1 > th[1])) {
        const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
        const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
        const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
        m[0] = mn0;
        m[1] = mn1;
        th[0] = mn0 + WS_LAZY8;
        th[1] = mn1 + WS_LAZY8;
        mu[0] = g0 - WS_P8_SHIFT;
        mu[1] = g1 - WS_P8_SHIFT;
        lacc[0] *= a0;
        lacc[1] *= a1;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
          o[dn][0] *= a0;
          o[dn][1] *= a0;
          o[dn][2] *= a1;
          o[dn][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));
#pragma unroll
      for (int e = 0; e < 2; ++e) {  // this thread's FP32 row sums of the unrounded P (rows r, r + 8), as FA3 sums them
        float q[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) q[nt] = sc[nt][2 * e] + sc[nt][2 * e + 1];
        lacc[e] += ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]));
      }
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {  // k32 step kc: this lane's own columns 2c, 2c + 1, 8 + 2c, 9 + 2c of each 16
        pa[kc][0] = ws_e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
        pa[kc][1] = ws_e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
        pa[kc][2] = ws_e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
        pa[kc][3] = ws_e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
      }
    }
    mbar_wait_cta(bp + 2 * ST * 8 + slot * 8, ph);  // vready
    ws_pv8(o, pa, vt0, vt1);
    wg_wait<0>();  // P.V(i) retired inside its tile (one in flight across the back-edge makes ptxas serialize wgmmas)
    reg_fence(o);
    reg_fence(pa);
    mbar_arrive_cta(bp + 3 * ST * 8 + slot * 8);  // empty
  }
  if (hlast) {  // the peeled half tile: Q.K^T and the softmax over keys 0-31, P.V over keys 0-31
    const int i = nt_p - 1, slot = i % ST, t = par + 2 * i;
    const uint32_t ph = (i / ST) & 1;
    const uint64_t kd0 = kdesc + (uint64_t)(slot * (TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vt0 = vtdesc + (uint64_t)(slot * (TILE >> 4));
    mbar_wait_cta(bp + slot * 8, ph);  // landed
    fence_async_smem();
    float sc[4][4];
    ws_qk32(sc, qd0, qd1, kd0, kd1);
    wg_wait<0>();
    reg_fence(sc);
    reg_fence(o);
    mbar_arrive_cta(bp + ST * 8 + slot * 8);  // kfree
    const int nv = n - t * BN;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    uint32_t p4[4];
    {
      float r[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        r[e] = fmaxf(fmaxf(fmaxf(sc[0][2 * e], sc[0][2 * e + 1]), fmaxf(sc[1][2 * e], sc[1][2 * e + 1])),
                     fmaxf(fmaxf(sc[2][2 * e], sc[2][2 * e + 1]), fmaxf(sc[3][2 * e], sc[3][2 * e + 1])));
        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
      }
      const float t0 = r[0] * scale, t1 = r[1] * scale;
      if (__any_sync(0xffffffffu, t0 > th[0] || t1 > th[1])) {
        const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
        const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
        const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
        m[0] = mn0;
        m[1] = mn1;
        th[0] = mn0 + WS_LAZY8;
        th[1] = mn1 + WS_LAZY8;
        mu[0] = g0 - WS_P8_SHIFT;
        mu[1] = g1 - WS_P8_SHIFT;
        lacc[0] *= a0;
        lacc[1] *= a1;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
          o[dn][0] *= a0;
          o[dn][1] *= a0;
          o[dn][2] *= a1;
          o[dn][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));
#pragma unroll
      for (int e = 0; e < 2; ++e)
        lacc[e] += ((sc[0][2 * e] + sc[0][2 * e + 1]) + (sc[1][2 * e] + sc[1][2 * e + 1])) +
                   ((sc[2][2 * e] + sc[2][2 * e + 1]) + (sc[3][2 * e] + sc[3][2 * e + 1]));
      p4[0] = ws_e4m3x4(sc[0][0], sc[0][1], sc[1][0], sc[1][1]);
      p4[1] = ws_e4m3x4(sc[0][2], sc[0][3], sc[1][2], sc[1][3]);
      p4[2] = ws_e4m3x4(sc[2][0], sc[2][1], sc[3][0], sc[3][1]);
      p4[3] = ws_e4m3x4(sc[2][2], sc[2][3], sc[3][2], sc[3][3]);
    }
    mbar_wait_cta(bp + 2 * ST * 8 + slot * 8, ph);  // vready
    ws_pv8h(o, p4, vt0);
    wg_wait<0>();
    reg_fence(o);
    mbar_arrive_cta(bp + 3 * ST * 8 + slot * 8);  // empty
  }
  // P = 2^(s - m + 8): O and l back to true units for the new-token tile and the merges (exact)
#pragma unroll
  for (int dn = 0; dn < 8; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] *= WS_P8_UNIT;
  float l[2] = {lacc[0] * WS_P8_UNIT, lacc[1] * WS_P8_UNIT};  // this thread's partials, summed below
  if (last && par == 1) {  // the block's own tokens (causal), on the parity with fewer (or equal) tiles
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    ver_new_tile(nk, nvh, h, mt, lane, qa, scale, m, l, o);
  }
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  TR(3);
  // the output gate, loaded after the loop (not kept alive across it) and its sigmoid while the merges run
  uint2 graw = make_uint2(0u, 0u);
  if (act) graw = *(const uint2*)(qkv + (int64_t)(b * L + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  float sg[4];
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
  }

  // --- parity 1 -> shared ([head][value][thread], conflict-free); parity 0 merges it and stages the head's 64 rows
  named_bar(5, NTC);  // every math warpgroup is out of the rings
  float* pm = (float*)sm + h * 36 * 128;
  if (par == 1) {
#pragma unroll
    for (int dn = 0; dn < 8; ++dn)
#pragma unroll
      for (int e = 0; e < 4; ++e) pm[(dn * 4 + e) * 128 + wtid] = o[dn][e];
    pm[32 * 128 + wtid] = m[0], pm[33 * 128 + wtid] = m[1], pm[34 * 128 + wtid] = l[0], pm[35 * 128 + wtid] = l[1];
  }
  named_bar(5, NTC);
  if (par == 0) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float m2 = pm[(32 + hf) * 128 + wtid], l2 = pm[(34 + hf) * 128 + wtid];
      const float mn = fmaxf(m[hf], m2), mu = mn == NEG_INF ? 0.f : mn;
      const float a = ex2(m[hf] - mu), a2 = ex2(m2 - mu);
      m[hf] = mn;
      l[hf] = l[hf] * a + l2 * a2;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        o[dn][2 * hf] = o[dn][2 * hf] * a + pm[(dn * 4 + 2 * hf) * 128 + wtid] * a2;
        o[dn][2 * hf + 1] = o[dn][2 * hf + 1] * a + pm[(dn * 4 + 2 * hf + 1) * 128 + wtid] * a2;
      }
    }
    float* stg = (float*)(sm + OFF_VH);  // owner-major rows (owner = row / RPC)
    const int q = lane & 3;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if constexpr (SIDE == 2) {  // arch C1: a side CTA's rows stay FP32 (unnormalized o, then m, l): PART floats per row
        float* p = stg + (h * 64 + mt * 16 + g + hf * 8) * PART;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) *(float2*)(p + 8 * dn + 2 * q) = make_float2(o[dn][2 * hf], o[dn][2 * hf + 1]);
        if (q == 0) *(float2*)(p + 64) = make_float2(m[hf], l[hf]);
        continue;
      }
      float* p = stg + (h * 64 + mt * 16 + g + hf * 8) * PB;
      const float il = l[hf] > 0.f ? __fdividef(1.f, l[hf]) : 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) ((uint32_t*)p)[dn * 4 + q] = bf2pack(o[dn][2 * hf] * il, o[dn][2 * hf + 1] * il);
      if (q == 0) *(float2*)(p + 32) = make_float2(m[hf], l[hf]);
    }
    fence_async_smem();  // the staged rows are read by the bulk copies (async proxy)
  }
  named_bar(5, NTC);
  cluster_wait();  // every CTA's mbarrier is initialized
  if (SIDE != 2 && tid >= 1 && tid < C) {  // the C - 1 peers (d == cr would be this CTA), staggered by sender rank
    const int d = (tid + (int)cr) % C;
    bulk_to_peer(mapa(su32(slots + (int)cr * RPC * PB), d), sm0 + OFF_VH + d * RPC * PB * 4, RPC * PB * 4,
                 mapa(bar_a, d));
  }
  mbar_wait_cluster(bar_a, 0);
  cluster_arrive_relaxed();  // received; once every CTA has arrived no copy touches anyone's shared memory
  TR(4);

  // --- this CTA's RPC rows: merge the C partials; then workspace + ticket across clusters; epilogue
  const int rr = tid >> 4;
  if constexpr (SIDE == 2) {  // arch C1 (mk_c1v2.py): this side CTA owns all ROWS staged rows of its split
    const int t2 = tid & 255, r2 = t2 >> 4, d2 = (t2 & 15) * 4;  // 512 math threads = 2 row groups x 16 rows x 16 dim quads
    if (tid < NTC) {
#pragma unroll
      for (int pass = 0; pass < C / 2; ++pass) {  // the FP32 rows -> sums at the fixed reference 0 in the accumulator
        const int R2 = (2 * pass + (tid >> 8)) * RPC + r2;
        const float* p = (const float*)(sm + OFF_VH) + R2 * PART;
        const float2 ml = *(const float2*)(p + 64);
        const float f = ml.x == NEG_INF ? 0.f : ex2(ml.x);  // 2^m (o is unnormalized)
        const float4 v = *(const float4*)(p + d2);
        float* acc = ws + ((int64_t)(b * npairs + hp) * ROWS + R2) * 68;
        ws_red4(acc + d2, v.x * f, v.y * f, v.z * f, v.w * f);
        if (d2 == 0) ws_red1(acc + 64, ml.y * f);
      }
    }
    named_bar(5, NTC);  // every thread's adds are issued; each ticket's acq_rel release is cumulative through this barrier
    int mine = 0;
    if (tid < C) {  // thread gi takes row group gi's ticket: the C tickets are in flight together
      int* c = cnt + (b * npairs + hp) * C + tid;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      mine = old == TGT - 1;
      if (mine) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    int won = 0;
#pragma unroll
    for (int gi = 0; gi < C; ++gi) won |= (ws_bar_or(5, NTC, tid == gi && mine) != 0) << gi;
    if (tid < NTC && won) {
#pragma unroll 1
      for (int pass = 0; pass < C / 2; ++pass) {  // the owners' epilogue for the row groups this CTA won, 2 per pass
        const int gi = 2 * pass + (tid >> 8);
        if (!((won >> gi) & 1)) continue;  // warp-uniform: 256 threads per group
        const int R2 = gi * RPC + r2, jR2 = (R2 & 63) >> 3, hqR2 = (hp * 2 + (R2 >> 6)) * 8 + (R2 & 7);
        float* acc = ws + ((int64_t)(b * npairs + hp) * ROWS + R2) * 68;
        const uint2 gr = *(const uint2*)(qkv + (int64_t)(b * L + jR2) * QROW + (HQ + 2 * HKV + hqR2) * 64 + d2);
        float4 oo = __ldcg((const float4*)(acc + d2));
        const float Ls2 = __ldcg(acc + 64);
        const float g4[4] = {bf2f(gr.x & 0xffff), bf2f(gr.x >> 16), bf2f(gr.y & 0xffff), bf2f(gr.y >> 16)};
        float s4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) s4[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
        const float sc = __fdividef(vs, Ls2);
        oo.x *= sc, oo.y *= sc, oo.z *= sc, oo.w *= sc;
        oo.x = bf2f(f2bf(oo.x)), oo.y = bf2f(f2bf(oo.y)), oo.z = bf2f(f2bf(oo.z)), oo.w = bf2f(f2bf(oo.w));
        float ss = oo.x * oo.x + oo.y * oo.y + oo.z * oo.z + oo.w * oo.w;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float y0 = oo.x * inv * s4[0], y1 = oo.y * inv * s4[1], y2 = oo.z * inv * s4[2], y3 = oo.w * inv * s4[3];
        *(uint2*)(out + (int64_t)(b * L + jR2) * HQ * 64 + hqR2 * 64 + d2) =
            make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
        __stcg((float4*)(acc + d2), make_float4(0.f, 0.f, 0.f, 0.f));  // zero the row for the next call
        if (d2 == 0) __stcg(acc + 64, 0.f);
      }
    }
    cluster_wait();  // the arrive above (a one-CTA cluster) and the producer's phases, as the owners' final wait
    TR(5);
    return;
  }
  float4 oo = make_float4(0.f, 0.f, 0.f, 0.f);
  float mx = NEG_INF, Ls = 0.f;
  if (act) {
    float mc[C], lc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float2 ml = *(const float2*)((c == (int)cr ? (const float*)(sm + OFF_VH) : slots) + (c * RPC + rr) * PB + 32);
      mc[c] = ml.x, lc[c] = ml.y;
      mx = fmaxf(mx, ml.x);
    }
    const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float f = lc[c] * ex2(mc[c] - mu);
      Ls += f;
      const float4 v = bf4f(*(const uint2*)((c == (int)cr ? (const float*)(sm + OFF_VH) : slots) + (c * RPC + rr) * PB + d0 / 2));
      oo.x += v.x * f, oo.y += v.y * f, oo.z += v.z * f, oo.w += v.w * f;
    }
  }
  bool fin = true;
  float* acz = nullptr;  // box 1 zl: the winner's row in the accumulator, zeroed after its output store
  if (NCL > 1) {  // xr: the clusters' partials meet as FP32 sums at the fixed reference 0 in a self-zeroing accumulator
    float* acc = ws + ((int64_t)(b * npairs + hp) * ROWS + R) * 68;  // this thread's row: o 64 | l | pad 3
    if (act) {
      const float f = mx == NEG_INF ? 0.f : ex2(mx);  // 2^mx: exact
      ws_red4(acc + d0, oo.x * f, oo.y * f, oo.z * f, oo.w * f);
      if (d0 == 0) ws_red1(acc + 64, Ls * f);
    }
    named_bar(5, NTC);  // thread 0's acq_rel ticket releases every thread's adds (cumulative through this barrier)
    int lastc = 0;
    if (tid == 0) {  // release this CTA's sums (bar.sync makes it cumulative), acquire the others' on the last
      int* c = cnt + (b * npairs + hp) * C + cr;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      lastc = old == (SIDE == 1 || SIDE == 3 ? TGT : NCL) - 1;  // arch C1: + the side CTAs
      if (lastc) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    fin = ws_bar_or(5, NTC, lastc) != 0;  // the barrier broadcasts thread 0's ticket (no shared flag)
    if (fin && act) {  // the sums of this row, then zero for the next call
      oo = __ldcg((const float4*)(acc + d0));
      Ls = __ldcg(acc + 64);
      acz = acc;
    }
  }
  if (fin && act) {
    const float sc = __fdividef(vs, Ls);
    oo.x *= sc, oo.y *= sc, oo.z *= sc, oo.w *= sc;
    oo.x = bf2f(f2bf(oo.x)), oo.y = bf2f(f2bf(oo.y)), oo.z = bf2f(f2bf(oo.z)), oo.w = bf2f(f2bf(oo.w));  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    float ss = oo.x * oo.x + oo.y * oo.y + oo.z * oo.z + oo.w * oo.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float y0 = oo.x * inv * sg[0], y1 = oo.y * inv * sg[1], y2 = oo.z * inv * sg[2], y3 = oo.w * inv * sg[3];
    *(uint2*)(out + (int64_t)(b * L + jR) * HQ * 64 + hqR * 64 + d0) =
        make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
    if (acz) {  // zero this row for the next call
      __stcg((float4*)(acz + d0), make_float4(0.f, 0.f, 0.f, 0.f));
      if (d0 == 0) __stcg(acz + 64, 0.f);
    }
  }
  cluster_wait();  // DSMEM lifetime: no CTA exits before every peer has received its rows
  TR(5);
}


// ---- web-attn B1C (mk_b1front.py arm 3, the dechs2 half; merged by arch mk_c0b1.py) ----
// ft-attn-b1prep V1S-COPY-FIRST (mk_v1cf.py callC): a missed guess drains the guessed copies, then ROWREG's reload + copies
template <int NT, int NW, bool P1>
__device__ __noinline__ void dechs2_cold_reissue(uint8_t* wring, const uint8_t* kc, const uint8_t* vc, const int* __restrict__ pt,
                                                 int64_t prow, int page, int start, int n, int nw, int warp, int lane, int hp, int64_t KVROW) {
  asm volatile("cp.async.wait_all;" ::: "memory");
  const int ch = lane & 3;
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    if (i < nw) {
      int r[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int j = (warp + i * NW) * 16 + 4 * k + (lane >> 3);
        r[k] = j < n ? PtRows<NT, P1>::row(pt, prow, page, start + j) : 0;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
        const bool ok = (warp + i * NW) * 16 + tok < n;
        cp16(su32(wring + i * 2048 + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 64 + ch * 16,
             ok ? 16 : 0);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  }
  asm volatile("cp.async.wait_all;" ::: "memory");
}

template <int NW, int ST, int C, bool P1, bool ROPE, int HQC, int HKVC, int WINC, int CHC, int PGD = 0, int MB2 = 0, int QL = 0, int RRF = 0, int TAIL = 0>  // ft-attn-b1prep V1S-FRSUM-B: TAIL; fresh-attn QLEN8: QL = q_len, 0 = 8; ft-attn-b1prep V1S-ROWREG: RRF
__global__ void __launch_bounds__(NW * 32, 1 + MB2) dechs2_c(FB_ARGS_C) {  // fresh-attn V1B2: MB2 1 = two CTAs per SM (batch 2)
  constexpr int LQ = QL ? QL : 8;  // fresh-attn QLEN8: a default 0 keeps today's normalized kernel name (census strips ', 0')
  static_assert(!(P1 && PGD), "PGD is the page > 1 form");
  const int HQ = HQC, HKV = HKVC, window = WINC, chunk = CHC;  // web-attn B1FRONT arm 3: config as constants
  (void)HQ_p, (void)HKV_p, (void)window_p, (void)chunk_p;

  constexpr int NT = NW * 32, L = LQ, ROWS = 16, RPC = 2, OWN = ROWS / RPC, SUB = 16, STAGE = SUB * 128;
  constexpr bool RR = RRF && !PGD && ST == 2 && CHC <= 2 * NW * SUB;  // ft-attn-b1prep V1S-ROWREG
  constexpr bool CF = RR && RRF >= 2, T1KO = RR && RRF == 3;  // ft-attn-b1prep V1S-COPY-FIRST (mk_v1cf.py); T1KO: timing only
  constexpr int RING = NW * ST * STAGE;  // the ring; after the loop each warp's slot holds its O partial [16][64] floats
  static_assert(C >= OWN && (NW == 8 || NW == 16) && ST * STAGE >= ROWS * 64 * 4, "layout: owners 0..7 x 2 rows");
  extern __shared__ __align__(128) uint8_t smem[];
  uint8_t* ring = smem;                                        // NW warps x ST stages x (K, V) [16][64 B] (one head)
  uint8_t* qs = smem + RING;                                   // E4M3 queries rows 0..15 (token t * 8 + head), swizzled
  uint8_t* nt = qs + 16 * 128;                                 // the new tokens' sub-tile (K, V rows [16][64 B])
  float* slots = (float*)(nt + STAGE);                         // cluster partials received: [C][RPC][PART]
  uint64_t* bar = (uint64_t*)(slots + C * RPC * PART);
  int* idx = (int*)(bar + 2);                                  // the split's cache rows
  float* wml = (float*)(idx + maxchunk);                       // warp partials' (m, l): [NW][16][2]

  const int s = blockIdx.x, NS = gridDim.x, b = blockIdx.y, hp = (int)blockIdx.z % HKV, tp = (int)blockIdx.z / HKV;
  const int j0 = 2 * tp, j1 = j0 + 1;
  const bool has1 = LQ == 8 || j1 < LQ;  // fresh-attn QLEN8: odd q_len masks the last pair's second token
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t cr = cluster_rank();
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = s == NS - 1;
  const uint32_t bar_a = su32(bar);
  TR(0);

  // --- the split's page-table rows of token j0's window (guess: a batch-1 page table ends at the block's last token)
  const int seq = seq_lens[b];
  const int span = pts * page;
  const int64_t prow = (int64_t)b * pts;
  const int st_g = max(0, span - L - window + 1 + j0) + s * chunk;
  PtRows<NT, P1> rows;
  int q0[4], q1[4];  // fresh-attn PGD: each list row's guessed page entry and the one before
  if constexpr (!PGD) {
  if constexpr (!RR) rows.load(pt, prow, page, st_g, max(0, min(chunk, span - st_g)), tid);  // ft-attn-b1prep V1S-ROWREG: no row list
  } else {
    const int ng = max(0, min(chunk, span - st_g));
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = k * NT + tid, p = (st_g + i) / page;
      q0[k] = i < ng ? pt[prow + p] : -1;
      q1[k] = i < ng && p > 0 ? pt[prow + p - 1] : -1;
    }
  }
  int r0[4], r1[4];  // fresh-attn PGD (page > 1): r0 / r1 hold the page entries of the guessed token's page and the one before
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int j = warp * SUB + 4 * k + (lane >> 3);
    if constexpr (!PGD) {
    r0[k] = j < chunk && st_g + j < span ? PtRows<NT, P1>::row(pt, prow, page, st_g + j) : 0;
    } else {
      const int p = (st_g + j) / page;
      const bool g = j < chunk && st_g + j < span;
      r0[k] = g ? pt[prow + p] : -1;
      r1[k] = g && p > 0 ? pt[prow + p - 1] : -1;
    }
  }
  if constexpr (RR) {  // ft-attn-b1prep V1S-ROWREG: tile 1's rows straight from the page table too
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int j = (warp + NW) * SUB + 4 * k + (lane >> 3);
      r1[k] = j < chunk && st_g + j < span ? PtRows<NT, P1>::row(pt, prow, page, st_g + j) : 0;
    }
  }
  // --- loads that need nothing: scales, the gate rows this CTA may finalize, queries, the new K / V
  const float ks = *ksp, vs = *vsp;
  const bool act = (int)cr < OWN && tid < RPC * 16;  // finalizing threads (ranks 0..7): rows 2 cr, 2 cr + 1
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4, jR = j0 + (R >> 3), hqR = hp * 8 + (R & 7);
  uint2 graw = make_uint2(0u, 0u);
  if (act && (LQ == 8 || jR < LQ)) graw = *(const uint2*)(qkv + (int64_t)(b * L + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);
  uint4 xraw = make_uint4(0u, 0u, 0u, 0u);
  int64_t loc = 0;
  if (tid < 128) {  // query row tid >> 3 = token (tid >> 6) x 8 + query head, dims (tid & 7) * 8 ..
    if (tid < 64 || has1) xraw = *(const uint4*)(qkv + (int64_t)(b * L + j0 + (tid >> 6)) * QROW + (hp * 8 + ((tid >> 3) & 7)) * 64 + (tid & 7) * 8);
  } else if (last && tid < 256) {  // new token ni's key (kv 0) / value (kv 1) of head hp, dims part * 8 (16 lanes per token)
    const int lt = tid - 128, ni = lt >> 4, kv = (lt >> 3) & 1;
    if (ni <= j1 && (LQ == 8 || ni < LQ)) xraw = *(const uint4*)(qkv + (int64_t)(b * L + ni) * QROW + (HQ + kv * HKV + hp) * 64 + (lt & 7) * 8);
    if (LQ == 8 || ni < LQ) loc = cache_loc[b * L + ni];
  }
  // ft-attn-b1prep V1S-COPY-FIRST: the geometry from seq_lens, computed once: here, or under CF after the prep barrier (CF's
  // copies run on the guess seq = span - L, n_g below, so nothing ahead of them reads seq_lens; a miss takes the cold block)
  int lo0, lo1, start, n, nsub, nw;
  auto geo = [&](int sq) {
    lo0 = max(0, sq + j0 - window + 1), lo1 = max(0, sq + j1 - window + 1);
    start = lo0 + s * chunk;
    n = max(0, min(start + chunk, sq) - start);
    nsub = (n + SUB - 1) / SUB;
    nw = warp < nsub ? (nsub - warp + NW - 1) / NW : 0;
  };
  if constexpr (!CF) geo(seq);
  const int n_g = max(0, min(st_g + chunk, span - L) - st_g);
  bool miss = false;
  const int ch = lane & 3;
  uint8_t* wring = ring + warp * ST * STAGE;
  auto issue_rows = [&](int i, const int (&r)[4]) {  // sub-tile i's K and V rows of head hp (r: this lane's 4 cache rows)
    uint8_t* st = wring + (i % ST) * STAGE;
    const int u = warp + i * NW;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
      const bool ok = u * SUB + tok < n;
      cp16(su32(st + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? r[k] : 0) * KVROW + hp * 64 + ch * 16,
           ok ? 16 : 0);
    }
  };
  auto issue = [&](int i) {
    const int u = warp + i * NW;
    int r[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int j = u * SUB + 4 * k + (lane >> 3);
      r[k] = j < n ? idx[j] : 0;
    }
    issue_rows(i, r);
  };
  if constexpr (PGD) {  // fresh-attn PGD: r0 and the row list of start's window from the loaded entries (rows past n unused)
#pragma unroll
    for (int k = 0; k < 4; ++k) {  // token start + j: on the guessed page or the one before; else today's load
      const int j = warp * SUB + 4 * k + (lane >> 3), t = start + j, p = (st_g + j) / page, pg = t / page;
      r0[k] = j < n ? (pg == p && r0[k] >= 0 ? r0[k] : pg == p - 1 && r1[k] >= 0 ? r1[k] : pt[prow + pg]) * page + t % page : 0;
    }
    rows.st0 = start, rows.cnt = n;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int i = k * NT + tid, t = start + i, p = (st_g + i) / page, pg = t / page;
      rows.v[k] = i < n ? (pg == p && q0[k] >= 0 ? q0[k] : pg == p - 1 && q1[k] >= 0 ? q1[k] : pt[prow + pg]) * page + t % page : 0;
    }
  }
  const bool direct = PGD || CF ? true : start == st_g;  // fresh-attn PGD: start's rows are ready, the first tile issues at once
  if constexpr (CF) {  // ft-attn-b1prep V1S-COPY-FIRST: issue_rows(i, r_i) with n_g for n: ROWREG's rows, predicates and slots
    const int nsub_g = (n_g + SUB - 1) / SUB;
    const int nw_g = warp < nsub_g ? (nsub_g - warp + NW - 1) / NW : 0;
#pragma unroll
    for (int i = 0; i < ST; ++i) {
      if (i < nw_g) {
        uint8_t* stg = wring + i * STAGE;
        const int u = warp + i * NW;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int tok = 4 * k + (lane >> 3), part = (lane >> 2) & 1;
          const bool ok = u * SUB + tok < n_g && !(T1KO && i == 1);  // T1KO: tile 1 zero-filled, no global read (timing only)
          const int rk = i == 0 ? r0[k] : r1[k];
          cp16(su32(stg + part * 16 * 64 + hs_sk64(tok, ch)), (part ? vc : kc) + (int64_t)(ok ? rk : 0) * KVROW + hp * 64 + ch * 16,
               ok ? 16 : 0);
        }
      }
      cp_commit();
    }
    TR(2);
  } else if constexpr (RR) {  // ft-attn-b1prep V1S-ROWREG: no row list and no row-list barrier (every warp has <= ST = 2 tiles)
    if (!direct) {  // the seq guess missed: start's rows (dechs_rowlist's form)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int j = warp * SUB + 4 * k + (lane >> 3), j2 = j + NW * SUB;
        r0[k] = j < n ? PtRows<NT, P1>::row(pt, prow, page, start + j) : 0;
        r1[k] = j2 < n ? PtRows<NT, P1>::row(pt, prow, page, start + j2) : 0;
      }
    }
    if (nw > 0) issue_rows(0, r0);
    cp_commit();
    if (nw > 1) issue_rows(1, r1);
    cp_commit();
    TR(2);
  } else {
    if (direct) {
      if (nw > 0) issue_rows(0, r0);
      cp_commit();
    }
    if (!direct) rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
    rows.store(pt, prow, page, idx, tid);
    if (tid == 0 && n > 0) TRV(1, idx[0]);
    __syncthreads();
    TR(2);
#pragma unroll 1
    for (int i = direct ? 1 : 0; i < ST; ++i) {
      if (i < nw) issue(i);
      cp_commit();
    }
  }

  // --- queries (tokens j0, j1) -> RMSNorm + RoPE -> E4M3; new keys / values 0..j1 -> new-token tile (+ cache rows j0, j1)
  if (tid < 128 || (last && tid < 256)) {  // whole warps: queries on warps 0-3, the last split's new K / V on warps 4-7
    const bool isq = tid < 128;
    const int part = tid & 7, kv = isq ? 0 : (tid >> 3) & 1, ni = isq ? 0 : (tid - 128) >> 4;
    const float pq = (float)(seq + (isq ? j0 + (tid >> 6) : ni));  // token t sits at seq + t
    float x[8], y[8];
    bf16x8(xraw, x);
#pragma unroll
    for (int i = 0; i < 8; ++i) y[i] = x[i];
    rms8(y, isq ? 1.f : 1.f / ks);  // every lane of the warp shuffles; values keep x
    if (kv) {
#pragma unroll
      for (int i = 0; i < 8; ++i) y[i] = x[i] * (1.f / vs);
    }
    if (ROPE) rope8_shfl2(y, part, pq, log2_theta, lane, !kv);  // fresh-attn ROPE-SHFL-KV v2: every prep warp, 2 chains per lane
    const uint2 pk = pack8_e4m3(y);
    if (isq) {
      *(uint2*)(qs + swz(tid >> 3, part >> 1) + (part & 1) * 8) = pk;
    } else {
      if ((ni == j0 || ni == j1) && (LQ == 8 || ni < LQ)) *(uint2*)((kv ? vc : kc) + loc * KVROW + hp * 64 + part * 8) = pk;  // one writer per row
      *(uint2*)(nt + kv * 16 * 64 + hs_sk64(ni, part >> 1) + (part & 1) * 8) = ni <= j1 && (LQ == 8 || ni < LQ) ? pk : make_uint2(0u, 0u);
      if (tid < 192) {  // rows 8..15 of the new-token K and V sub-tiles are zero (64 chunks of 16 B)
        const int e = tid - 128, kz = e >> 5, r = 8 + ((e >> 2) & 7), c = e & 3;
        *(uint4*)(nt + kz * 16 * 64 + r * 64 + c * 16) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  __syncthreads();
  TR(3);
  if constexpr (CF) {  // ft-attn-b1prep V1S-COPY-FIRST: the true geometry (seq_lens landed long before) and the guess check
    geo(seq);
    miss = start != st_g || n != n_g;
    if (miss) dechs2_cold_reissue<NT, NW, P1>(wring, kc, vc, pt, prow, page, start, n, nw, warp, lane, hp, KVROW);
  }
  if (tid == NT - 1) {  // the cluster mbarrier: its init fence runs while the rows load
    mbar_init(bar_a, 1);
    mbar_expect_tx(bar_a, (int)cr < OWN ? C * RPC * (64 + 2) * 4 : 0);  // rank 8 owns no row
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  cluster_arrive_relaxed();
  uint32_t qb[2][2][4];  // token t: the E4M3 queries as FP16 B fragments of K.Q^T (k-step ks, {lo b0, lo b1, hi b0, hi b1})
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int ks2 = 0; ks2 < 2; ++ks2) {
      const int Rq = t * 8 + (lane >> 2), qo = 4 * (lane & 3);
      f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks2) + qo), qb[t][ks2][0], qb[t][ks2][2]);
      f8x4_f16(*(const uint32_t*)(qs + swz(Rq, 2 * ks2 + 1) + qo), qb[t][ks2][1], qb[t][ks2][3]);
    }
  const float scale = scale_base * ks;
  float sg[4];  // sigmoid(gate) of this thread's 4 output dims (finalizing threads)
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
    asm volatile("" : "+f"(sg[0]), "+f"(sg[1]), "+f"(sg[2]), "+f"(sg[3]));
  }
  uint2* optr = (uint2*)(out + (int64_t)(b * L + jR) * HQ * 64 + hqR * 64 + d0);
  asm volatile("" : "+l"(optr));
  float acc[2][4][4];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[t][j][0] = acc[t][j][1] = acc[t][j][2] = acc[t][j][3] = 0.f;
  float m[2][2] = {{DH_M0, DH_M0}, {DH_M0, DH_M0}}, l[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  cluster_wait();  // every CTA's mbarrier is initialized
  // the new tokens 0..j1: their own tile (iteration nw) on the least busy warp of the last split
  const int nit = nw + (last && warp == nsub % NW ? 1 : 0);
  // ft-attn-tile SPEC-VOTE where every tile stays resident (no refill: MSTATE msr's own condition) on the judged instance shape
  constexpr bool SV = !(((CHC + SUB - 1) / SUB + NW - 1) / NW > ST) && PGD == 0 && MB2 == 0 && QL == 0;
  if constexpr (SV) {
  bool fired = false;
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    cp_wait<ST - 1>();
    __syncwarp();
    const bool cached = i < nw;
    uint8_t* st = cached ? wring + (i % ST) * STAGE : nt;
    const int u = warp + i * NW;
    const int v0 = cached ? n - u * SUB : j0 + 1, v1 = cached ? n - u * SUB : j1 + 1;
    const int vlo1 = cached && s == 0 && u == 0 ? lo1 - lo0 : 0;  // token j1's window starts one key later
    if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
    fired = dechs_tile2_sv(st, v0, v1, vlo1, qb[0], qb[1], scale, l[0], acc[0], l[1], acc[1], lane);  // ft-attn-tile SPEC-VOTE
    if (i == 0) TR(5);
    __syncwarp();
    if constexpr (((CHC + SUB - 1) / SUB + NW - 1) / NW > ST) {  // MSTATE msr: otherwise nw <= ST and the refill can never fire
      if (i + ST < nw) issue(i + ST);
    }
    cp_commit();
    if (fired) break;  // a vote fired (never on real data): rerun the bank's loop below
  }
  if (fired) {  // cold path: the bank's loop from the bank's initial state
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int j = 0; j < 4; ++j) acc[t][j][0] = acc[t][j][1] = acc[t][j][2] = acc[t][j][3] = 0.f;
    m[0][0] = m[0][1] = m[1][0] = m[1][1] = DH_M0;
#pragma unroll
    for (int t = 0; t < 2; ++t) l[t][0] = l[t][1] = l[t][2] = l[t][3] = 0.f;
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    cp_wait<ST - 1>();
    __syncwarp();
    const bool cached = i < nw;
    uint8_t* st = cached ? wring + (i % ST) * STAGE : nt;
    const int u = warp + i * NW;
    const int v0 = cached ? n - u * SUB : j0 + 1, v1 = cached ? n - u * SUB : j1 + 1;
    const int vlo1 = cached && s == 0 && u == 0 ? lo1 - lo0 : 0;  // token j1's window starts one key later
    if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
    dechs_tile2(st, v0, v1, vlo1, qb[0], qb[1], scale, m[0], l[0], acc[0], m[1], l[1], acc[1], lane);  // box 7
    if (i == 0) TR(5);
    __syncwarp();
    if constexpr (((CHC + SUB - 1) / SUB + NW - 1) / NW > ST) {  // MSTATE msr: otherwise nw <= ST and the refill can never fire
      if (i + ST < nw) issue(i + ST);
    }
    cp_commit();
  }
    if constexpr (TAIL == 171) {  // ft-attn-b1prep V1S-FRSUM-B cold 1: the rerun's rows to the fixed reference
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
          l[t][e] *= f;
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
          m[t][e] = DH_M0;
        }
    }
    if constexpr (TAIL == 172) {  // ft-attn-b1prep V1S-FRSUM-B cold 2: the rerun's rows to the fixed reference
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
          l[t][e] *= f;
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
        }
    }
    if constexpr (TAIL == 173) {  // ft-attn-b1prep V1S-FRSUM-B cold 3: the rerun's rows to the fixed reference
#pragma unroll
      for (int t = 0; t < 2; ++t)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          asm volatile("" : "+f"(m[t][e]));
          const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
          l[t][e] *= f;
#pragma unroll
          for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
          m[t][e] = DH_M0;
        }
    }
  }
  if constexpr (TAIL == 164) {  // ft-attn-b1prep V1S-FRSUM-B store 4: every row to the fixed reference, no branch
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
        l[t][e] *= f, l[t][e + 2] *= f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
        m[t][e] = DH_M0;
      }
  }
  } else {  // the bank's loop, verbatim
#pragma unroll 1
  for (int i = 0; i < nit; ++i) {
    cp_wait<ST - 1>();
    __syncwarp();
    const bool cached = i < nw;
    uint8_t* st = cached ? wring + (i % ST) * STAGE : nt;
    const int u = warp + i * NW;
    const int v0 = cached ? n - u * SUB : j0 + 1, v1 = cached ? n - u * SUB : j1 + 1;
    const int vlo1 = cached && s == 0 && u == 0 ? lo1 - lo0 : 0;  // token j1's window starts one key later
    if (i == 0) TRV(4, *(const uint32_t*)(st + 64));
    dechs_tile2(st, v0, v1, vlo1, qb[0], qb[1], scale, m[0], l[0], acc[0], m[1], l[1], acc[1], lane);  // box 7
    if (i == 0) TR(5);
    __syncwarp();
    if constexpr (((CHC + SUB - 1) / SUB + NW - 1) / NW > ST) {  // MSTATE msr: otherwise nw <= ST and the refill can never fire
      if (i + ST < nw) issue(i + ST);
    }
    cp_commit();
  }
  }
  TR(6);
  if constexpr (TAIL == 163) {  // ft-attn-b1prep V1S-FRSUM-B store 3: every row to the fixed reference, no branch
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
        l[t][e] *= f, l[t][e + 2] *= f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
        m[t][e] = DH_M0;
      }
  }
  if constexpr (TAIL == 167) {  // ft-attn-b1prep V1S-FRSUM-B store 7: every row to the fixed reference, no branch
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
        l[t][e] *= f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
        m[t][e] = DH_M0;
      }
  }
  cp_wait<0>();
  TR(7);
  if constexpr (TAIL == 160) {  // ft-attn-b1prep V1S-FRSUM-B store 0: every row to the fixed reference, no branch
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
        l[t][e] *= f, l[t][e + 2] *= f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
        m[t][e] = DH_M0;
      }
  }
  if constexpr (TAIL == 162) {  // ft-attn-b1prep V1S-FRSUM-B store 2: every row to the fixed reference, no branch
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
        l[t][e] *= f, l[t][e + 2] *= f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
      }
  }
  if constexpr (TAIL == 165) {  // ft-attn-b1prep V1S-FRSUM-B store 5: every row to the fixed reference, no branch
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
        l[t][e] *= f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
        m[t][e] = DH_M0;
      }
  }
  if constexpr (TAIL == 166) {  // ft-attn-b1prep V1S-FRSUM-B store 6: every row to the fixed reference, no branch
#pragma unroll
    for (int t = 0; t < 2; ++t)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const float f = ex2(m[t][e] - DH_M0);  // 1 exactly when no vote fired
        l[t][e] *= f;
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[t][j][e] *= f, acc[t][j][e + 2] *= f;
      }
  }

  // --- warp partials: O of row t * 8 + qr at float4 slot (t * 8 + qr) * 16 + (c ^ hs_swq(qr)) of this warp's ring slot,
  // (m, l) per row in wml
  {
    const int g = lane >> 2, q = lane & 3;
    float* w = (float*)(ring + warp * ST * STAGE);
    float* wm = wml + warp * 32;
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int e = 0; e < 2; ++e)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
          const int qr = 2 * q + e, c = 2 * g + hf;
          if constexpr (TAIL == 161) {  // ft-attn-b1prep V1S-FRSUM-B store 1: f folded into the stored values
            const float f = ex2(m[t][e] - DH_M0);
            *(float4*)(w + (t * 8 + qr) * 64 + ((c ^ hs_swq(qr)) << 2)) = make_float4(
                acc[t][0][e + 2 * hf] * f, acc[t][1][e + 2 * hf] * f, acc[t][2][e + 2 * hf] * f, acc[t][3][e + 2 * hf] * f);
          } else {
            *(float4*)(w + (t * 8 + qr) * 64 + ((c ^ hs_swq(qr)) << 2)) = make_float4(
                acc[t][0][e + 2 * hf], acc[t][1][e + 2 * hf], acc[t][2][e + 2 * hf], acc[t][3][e + 2 * hf]);
          }
        }
      if (g == 0) {
        if constexpr (TAIL == 161) {
          *(float2*)(wm + (t * 8 + 2 * q) * 2) = make_float2(DH_M0, l[t][0] * ex2(m[t][0] - DH_M0));
          *(float2*)(wm + (t * 8 + 2 * q + 1) * 2) = make_float2(DH_M0, l[t][1] * ex2(m[t][1] - DH_M0));
        } else {
          *(float2*)(wm + (t * 8 + 2 * q) * 2) = make_float2(m[t][0], l[t][0]);
          *(float2*)(wm + (t * 8 + 2 * q + 1) * 2) = make_float2(m[t][1], l[t][1]);
        }
      }
    }
  }
  __syncthreads();
  TR(8);
  // --- CTA partial of row Rm (16 threads per row, 4 dims each) -> the owning CTA's (rank Rm / RPC) slot [cr][Rm % RPC]
  if (tid < ROWS * 16) {
    const int Rm = tid >> 4, dm = (tid & 15) * 4;
    const int fo = Rm * 64 + (((dm >> 2) ^ hs_swq(Rm & 7)) << 2);
    float mw[NW], lw[NW];
    float4 vw[NW];
#pragma unroll
    for (int w = 0; w < NW; ++w) {
      const float2 ml = *(const float2*)(wml + w * 32 + Rm * 2);
      mw[w] = ml.x, lw[w] = ml.y;
      vw[w] = *(const float4*)((const float*)(ring + w * ST * STAGE) + fo);
    }
    if constexpr ((TAIL == 3 || TAIL >= 160) && SV) {  // plain merges only where SPEC-VOTE keeps every m at DH_M0 or FRSUM rescales it
      const float mx = DH_M0;  // ft-attn-b1prep V1S-FRSUM-B: every warp partial is at the fixed reference
      float Ls = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        Ls += lw[w];
        o.x += vw[w].x, o.y += vw[w].y, o.z += vw[w].z, o.w += vw[w].w;
      }
      const uint32_t dst_rank = Rm / RPC;
      const uint32_t slot = su32(slots + ((int)cr * RPC + Rm % RPC) * PART);
      const uint32_t rbar = mapa(bar_a, dst_rank);
      st_async4(mapa(slot + dm * 4, dst_rank), o, rbar);
      if (dm == 0) st_async2(mapa(slot + 64 * 4, dst_rank), mx, Ls, rbar);
    } else {
      const float mx = DhTree<NW>::mx(mw);
      const float mu = mx == NEG_INF ? 0.f : mx;
      float Ls = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int w = 0; w < NW; ++w) {
        const float f = ex2(mw[w] - mu);
        Ls += lw[w] * f;
        o.x += vw[w].x * f, o.y += vw[w].y * f, o.z += vw[w].z * f, o.w += vw[w].w * f;
      }
      const uint32_t dst_rank = Rm / RPC;
      const uint32_t slot = su32(slots + ((int)cr * RPC + Rm % RPC) * PART);
      const uint32_t rbar = mapa(bar_a, dst_rank);
      st_async4(mapa(slot + dm * 4, dst_rank), o, rbar);
      if (dm == 0) st_async2(mapa(slot + 64 * 4, dst_rank), mx, Ls, rbar);
    }
  }
  TR(9);
  mbar_wait_cluster(bar_a, 0);
  TR(10);

  // --- this CTA's RPC rows: merge the C partials, epilogue
  if (act) {
    const int rr = tid >> 4;
    float mc[C], lc[C];
    float4 vc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float2 ml = *(const float2*)(slots + (c * RPC + rr) * PART + 64);
      mc[c] = ml.x, lc[c] = ml.y;
      vc[c] = *(const float4*)(slots + (c * RPC + rr) * PART + d0);
    }
    if constexpr ((TAIL == 3 || TAIL >= 160) && SV) {  // plain merges only where SPEC-VOTE keeps every m at DH_M0 or FRSUM rescales it
      float Ls = 0.f;  // ft-attn-b1prep V1S-FRSUM-B: every CTA partial is at the fixed reference
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int c = 0; c < C; ++c) {
        Ls += lc[c];
        o.x += vc[c].x, o.y += vc[c].y, o.z += vc[c].z, o.w += vc[c].w;
      }
      TR(11);
      // RMS statistic before the 1/l scale (as dechs): square o * 2^-e(l), not o
      const int le = __float_as_int(Ls) & 0x7f800000;
      const float r = __int_as_float(0x7f000000 - le), pe = __int_as_float(le);
      float ss = (o.x * r) * (o.x * r) + (o.y * r) * (o.y * r) + (o.z * r) * (o.z * r) + (o.w * r) * (o.w * r);
      const float sc = __fdividef(vs, Ls);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
      {  // arch2 FAST-PACK: two cvt.rn.bf16x2.f32 (bitwise the four f2bf round trips)
        const uint32_t o01 = bf2pack(o.x, o.y), o23 = bf2pack(o.z, o.w);
        o.x = __uint_as_float(o01 << 16), o.y = __uint_as_float(o01 & 0xffff0000u);
        o.z = __uint_as_float(o23 << 16), o.w = __uint_as_float(o23 & 0xffff0000u);
      }  // BF16 attention output, as SGLang rounds it before the output RMSNorm
      const float t2 = sc * pe;
      const float inv = rsqrtf(ss * (t2 * t2) * (1.f / 64.f) + 1e-5f);
      const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
      if (LQ == 8 || jR < LQ) *optr =
          make_uint2(bf2pack(y0, y1), bf2pack(y2, y3));  // arch2 FAST-PACK
    } else {
      float mx = mc[0];
#pragma unroll
      for (int c = 1; c < C; ++c) mx = fmaxf(mx, mc[c]);
      const float mu = mx == NEG_INF ? 0.f : mx;
      float Ls = 0.f;
      float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int c = 0; c < C; ++c) {
        const float f = ex2(mc[c] - mu);
        Ls += lc[c] * f;
        o.x += vc[c].x * f, o.y += vc[c].y * f, o.z += vc[c].z * f, o.w += vc[c].w * f;
      }
      TR(11);
      // RMS statistic before the 1/l scale (as dechs): square o * 2^-e(l), not o
      const int le = __float_as_int(Ls) & 0x7f800000;
      const float r = __int_as_float(0x7f000000 - le), pe = __int_as_float(le);
      float ss = (o.x * r) * (o.x * r) + (o.y * r) * (o.y * r) + (o.z * r) * (o.z * r) + (o.w * r) * (o.w * r);
      const float sc = __fdividef(vs, Ls);
      ss += __shfl_xor_sync(0xffffffffu, ss, 1);
      ss += __shfl_xor_sync(0xffffffffu, ss, 2);
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      o.x *= sc, o.y *= sc, o.z *= sc, o.w *= sc;
      {  // arch2 FAST-PACK: two cvt.rn.bf16x2.f32 (bitwise the four f2bf round trips)
        const uint32_t o01 = bf2pack(o.x, o.y), o23 = bf2pack(o.z, o.w);
        o.x = __uint_as_float(o01 << 16), o.y = __uint_as_float(o01 & 0xffff0000u);
        o.z = __uint_as_float(o23 << 16), o.w = __uint_as_float(o23 & 0xffff0000u);
      }  // BF16 attention output, as SGLang rounds it before the output RMSNorm
      const float t2 = sc * pe;
      const float inv = rsqrtf(ss * (t2 * t2) * (1.f / 64.f) + 1e-5f);
      const float y0 = o.x * inv * sg[0], y1 = o.y * inv * sg[1], y2 = o.z * inv * sg[2], y3 = o.w * inv * sg[3];
      if (LQ == 8 || jR < LQ) *optr =
          make_uint2(bf2pack(y0, y1), bf2pack(y2, y3));  // arch2 FAST-PACK
    }
  }
  // no final cluster barrier (as dechs): owners read only after all their bytes landed
  TR(13);
}

// ---- web-attn VQP arm (mk_vqp.py) ----
template <int ST, int C, int SIDE = 0, int TGT = 0, int NSC = 0, int QL = 0, int OFS = 0>  // fresh-attn QLEN8: QL = q_len, 0 = 8; arch C1 (mk_c1v2.py): SIDE 1 / 3 primary with a side grid (3: no PDL
                                                    // trigger, the sanitizer form), 2 side CTA; TGT the ticket target
__global__ void __launch_bounds__(640, 1) verq_ws_p(FB_ARGS_P) {
  constexpr int OFB = OFS >= 24 ? 2 : OFS, PDV = OFS >= 24 ? OFS - 23 : 0;  // claude-attn4 PDIET-V1F (mk_pdiet.py)
  constexpr int LQ = QL ? QL : 8;  // fresh-attn QLEN8: default 0 keeps today's normalized name
  constexpr int L = 8, BN = 64, NT = 640, NTC = 512, ROWS = 128, RPC = ROWS / C, TILE = BN * 256;
  constexpr int PB = 36;  // words per split partial row: o / l as 64 BF16, then FP32 (m, l), pad (144 B)
  // 1024-aligned carve-up: rings [parity][ST][TILE] | BF16 V [warpgroup][2][64][128 B] | E4M3 queries [head][64][64 B] |
  // new keys [16][128 B] | new values BF16 [16][256 B] | ring mbarriers [parity][full ST | empty ST] | cluster mbarrier,
  // flag | cluster slots [C][RPC][PART] | the split's cache rows. After the loop the rings hold the parity-1 partials
  // and the V area the staged rows.
  // verq_ws: no BF16 V area (V^T goes over each slot's keys); OFF_VH is only the staged rows after the loop, and the
  // ring mbarriers are [parity][landed ST | kfree ST | vready ST | empty ST]
  constexpr int OFF_VH = 2 * ST * TILE, OFF_Q = OFF_VH + 35 * 1024, OFF_NK = OFF_Q + 2 * 64 * 64;
  constexpr int OFF_NV = OFF_NK + 16 * 128, OFF_BAR = OFF_NV + 16 * 256, OFF_CB = OFF_BAR + 2 * 4 * ST * 8;
  constexpr int OFF_SL = OFF_CB + 16, OFF_IDX = OFF_SL + C * RPC * PART * 4;
  static_assert(ROWS % C == 0 && RPC * 16 <= NT && 2 * 36 * 128 * 4 <= OFF_VH && ROWS * PART * 4 <= OFF_Q - OFF_VH,
                "layout");
  extern __shared__ __align__(16) uint8_t sm_raw[];
  uint8_t* sm = sm_raw + ((1024u - (su32(sm_raw) & 1023u)) & 1023u);
  const uint32_t sm0 = su32(sm), bar_a = sm0 + OFF_CB;
  uint8_t* nk = sm + OFF_NK;
  uint8_t* nvh = sm + OFF_NV;
  float* slots = (float*)(sm + OFF_SL);
  int* idx = (int*)(sm + OFF_IDX);
  const int s = blockIdx.x, NS = NSC ? NSC : (int)gridDim.x,  /* web-attn VQP: the grid size as a constant */ b = blockIdx.y, hp = blockIdx.z, npairs = gridDim.z;
  const int tid = threadIdx.x, warp = __shfl_sync(0xffffffffu, tid >> 5, 0), lane = tid & 31;
  const int wg = warp >> 2, h = wg & 1, par = wg >> 1, mt = warp & 3, lw = warp & 7, wtid = tid & 127, g = lane >> 2;
  const uint32_t cr = cluster_rank();
  const int NCL = NS / C, kcl = s / C;
  const int64_t KVROW = (int64_t)HKV * 64, QROW = (int64_t)(2 * HQ + 2 * HKV) * 64;
  const bool last = SIDE != 2 && s == NS - 1;  // arch C1: the primary's last CTA keeps the new tokens
  TR(0);
  if constexpr (SIDE == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");  // arch C1: the side grid may launch

  // --- the split's page-table rows first (fixed chunks: nothing to wait for), then the other loads
  const int seq = seq_lens[b];
  const int span = pts * page, start = (SIDE == 2 ? window : 0) + s * chunk;  // arch C1: a side CTA starts at window (= the primary's end)
  const int64_t prow = (int64_t)b * pts;
  PtRows<NT> rows;
  rows.load(pt, prow, page, start, max(0, min(chunk, span - start)), tid);
  const float ks = *ksp, vs = *vsp;
  const bool act = tid < RPC * 16;  // finalizing threads: row cr * RPC + (tid >> 4), dims (tid & 15) * 4 ..
  const int R = (int)cr * RPC + (tid >> 4), d0 = (tid & 15) * 4;
  const int jR = (R & 63) >> 3, hqR = (hp * 2 + (R >> 6)) * 8 + (R & 7);
  uint4 qraw[2];
#pragma unroll
  for (int k = 0; k < 2; ++k) {  // item tid + 512 k: row = head * 64 + token * 8 + query head, dims part * 8 ..
    const int it = min(tid, NTC - 1) + k * NTC, row = it >> 3, j = (row & 63) >> 3;
    qraw[k] = LQ == 8 || j < LQ ? *(const uint4*)(qkv + (int64_t)(b * LQ + j) * QROW + ((hp * 2 + (row >> 6)) * 8 + (row & 7)) * 64 +
                                                  (it & 7) * 8) : make_uint4(0u, 0u, 0u, 0u);  // fresh-attn QLEN8: zero rows past q_len
  }
  uint4 kraw = make_uint4(0u, 0u, 0u, 0u), vraw = kraw;
  int64_t loc = 0;
  if (last && tid < 128 && (LQ == 8 || (tid >> 4) < LQ)) {  // new token tid >> 4, head (tid >> 3) & 1, dims (tid & 7) * 8 .. (fresh-attn QLEN8: < q_len)
    const int jn = tid >> 4, hh = (tid >> 3) & 1;
    const bf16_t* base = qkv + (int64_t)(b * LQ + jn) * QROW + (tid & 7) * 8;
    kraw = *(const uint4*)(base + (HQ + hp * 2 + hh) * 64);
    vraw = *(const uint4*)(base + (HQ + HKV + hp * 2 + hh) * 64);
    loc = cache_loc[b * LQ + jn];
  }
  rows.store(pt, prow, page, idx, tid);
  const int n = max(0, min(start + chunk, seq) - start);
  const int ntiles = (n + BN - 1) / BN, nt_p = ntiles > par ? (ntiles - par + 1) / 2 : 0;  // tiles par, par + 2, ..
  if (tid == 0)  // ring mbarriers (CTA scope: the barrier below publishes them)
    for (int i = 0; i < 2 * ST; ++i) {
      const uint32_t bp = sm0 + OFF_BAR + (i / ST) * 4 * ST * 8 + (i % ST) * 8;
      mbar_init(bp, 64);                // landed: the parity's 64 producer threads (cp.async arrivals)
      mbar_init(bp + ST * 8, 256);      // kfree: both of the parity's math warpgroups read the keys
      mbar_init(bp + 2 * ST * 8, 64);   // vready: V^T written
      mbar_init(bp + 3 * ST * 8, 256);  // empty: both math warpgroups' P.V done
    }
  if constexpr (OFB != 0) {  // ft-attn-c1v1f V1F-POFS: parity 0's one-shot offset mbarrier (the unused word at OFF_CB + 8)
    if (tid == 0) mbar_init(sm0 + OFF_CB + 8, 256);
  }
  __syncthreads();
  TR(1);

  if (wg == 4) {  // --- producer warpgroup: the gather of both parities and E4M3 V^T over each slot's keys
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(WS_PREG));
    const int pq = warp - 16, pp = pq >> 1, ptid = (pq & 1) * 32 + lane;  // parity pp, thread ptid of its 64
    const uint32_t ringp = sm0 + pp * ST * TILE, bp = sm0 + OFF_BAR + pp * 4 * ST * 8;
    const int ntp = ntiles > pp ? (ntiles - pp + 1) / 2 : 0;  // tiles pp, pp + 2, ..
    const int ch = ptid & 7, tw = ptid >> 3;
    const uint8_t* kb = kc + hp * 128 + ch * 16;
    const uint8_t* vb = vc + hp * 128 + ch * 16;
    auto issue = [&](int u, int sl) {  // the parity's tile u into slot sl: tokens tw + 8 i, 16-B chunk ch of K and V
      const uint32_t sb = ringp + sl * TILE;
      const int t0 = (pp + 2 * u) * BN;
#pragma unroll
      if constexpr (PDV == 0) {
      for (int i = 0; i < 8; ++i) {
        const int tok = tw + 8 * i, j = t0 + tok;
        const int64_t r = j < n ? idx[j] : 0;
        const int z = j < n ? 16 : 0;
        cp16(sb + swz(tok, ch), kb + r * KVROW, z);
        cp16(sb + BN * 128 + swz(tok, ch), vb + r * KVROW, z);
      }
      } else {  // claude-attn4 PDIET: 32-bit row index x the compile-time row stride (HKV 2: 128 B), one IMAD.WIDE.U32 per address
        if (PDV == 3 && t0 + BN <= n) {  // claude-fullbal2-h: a full tile's rows load first (no LDS between LDGSTS: ptxas FILLER-RULE)
          uint32_t rr[8];
#pragma unroll
          for (int i = 0; i < 8; ++i) rr[i] = (uint32_t)idx[t0 + tw + 8 * i];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int tok = tw + 8 * i;
            cp16(sb + swz(tok, ch), kb + (size_t)rr[i] * 128u, 16);
            cp16(sb + BN * 128 + swz(tok, ch), vb + (size_t)rr[i] * 128u, 16);
          }
        } else if (PDV == 2 && t0 + BN <= n) {  // a full tile: every token is in the split
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int tok = tw + 8 * i;
            const uint32_t r = (uint32_t)idx[t0 + tok];
            cp16(sb + swz(tok, ch), kb + (size_t)r * 128u, 16);
            cp16(sb + BN * 128 + swz(tok, ch), vb + (size_t)r * 128u, 16);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const int tok = tw + 8 * i, j = t0 + tok;
            const uint32_t r = j < n ? (uint32_t)idx[j] : 0u;
            const int z = j < n ? 16 : 0;
            cp16(sb + swz(tok, ch), kb + (size_t)r * 128u, z);
            cp16(sb + BN * 128 + swz(tok, ch), vb + (size_t)r * 128u, z);
          }
        }
      }
      cp_arrive(bp + sl * 8);
    };
    for (int u = 0; u < ST && u < ntp; ++u) issue(u, u);
    if (tid == NT - 1) {  // the cluster mbarrier of the split merge: its init fence (~0.5 us) runs while the tiles land,
      mbar_init(bar_a, 1);  // off the math warpgroups and off the CTA barrier (ATTN-LEADER-HUNT item 1)
      mbar_expect_tx(bar_a, SIDE == 2 ? 0 : (C - 1) * RPC * PB * 4);  // the C - 1 peers' rows (arch C1: a side CTA has no peers)
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    cluster_arrive_relaxed();  // the math warpgroups arrive after their query prep
    // attn_vq's transpose_v8 with 2 warps per parity: this warp takes the 16-key blocks pq & 1 and (pq & 1) + 2, for
    // each the units (head hh, dims 32 (e & 1) ..): ldmatrix.trans of four 8x8 b16 tiles, a byte transpose of key pairs
    // (prmt), one stmatrix. Inside each 16 keys, slot 4c + e holds key 2c + (e & 1) + 8 (e >> 1): the order of each
    // math lane's own accumulator columns, so P goes into the k32 A fragment unmoved.
    const int pi = lane & 7, pj = (lane >> 3) & 3;
    for (int u = 0; u < ntp; ++u) {
      const int sl = u % ST;
      const uint32_t ph = (u / ST) & 1, sb = ringp + sl * TILE;
      mbar_wait_cta(bp + sl * 8, ph);  // landed
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        const int kbk = (pq & 1) + 2 * w;
        uint32_t r[4][4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hh = e >> 1, dd = (e & 1) * 32;
          ldsm4t(sb + BN * 128 + swz(16 * kbk + pi + 8 * (pj & 1), 4 * hh + dd / 16 + (pj >> 1)), r[e][0], r[e][1], r[e][2],
                 r[e][3]);
        }
        if (w == 0) mbar_wait_cta(bp + ST * 8 + sl * 8, ph);  // kfree: both math warpgroups are done with the keys
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int hh = e >> 1, dd = (e & 1) * 32, dim = dd + 2 * pi + (pj & 1) + 16 * (pj >> 1);
          ws_stsm4(sb + hh * 4096 + sw64(dim, kbk), prmt(r[e][0], r[e][1], 0x6420), prmt(r[e][0], r[e][1], 0x7531),
                   prmt(r[e][2], r[e][3], 0x6420), prmt(r[e][2], r[e][3], 0x7531));
        }
      }
      fence_async_smem();  // V^T is read by the math warpgroups' P.V wgmma (async proxy)
      mbar_arrive_cta(bp + 2 * ST * 8 + sl * 8);  // vready
      if (u >= 1 && u + ST - 1 < ntp) {  // refill the previous tile's slot once its P.V is done
        const int ps = (u - 1) % ST;
        mbar_wait_cta(bp + 3 * ST * 8 + ps * 8, ((u - 1) / ST) & 1);  // empty
        issue(u + ST - 1, ps);
      }
    }
    cluster_wait();  // the phases of the cluster barrier the math warpgroups use around the merge (no work here)
    cluster_arrive_relaxed();
    cluster_wait();
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(WS_CREG));

  // --- while the rows load: queries -> RMSNorm -> E4M3 (64B-swizzled for the Q.K^T wgmma); the new keys/values
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const int it = tid + k * NTC, row = it >> 3, part = it & 7;
    float x[8];
    bf16x8(qraw[k], x);
    rms8(x, 1.f);
    *(uint2*)(sm + OFF_Q + (row >> 6) * 64 * 64 + sw64(row & 63, part >> 1) + (part & 1) * 8) = pack8_e4m3(x);
  }
  if (last) {
    if (tid < 128) {
      const int jn = tid >> 4, hh = (tid >> 3) & 1, part = tid & 7;
      float k8[8], v8[8];
      bf16x8(kraw, k8);
      bf16x8(vraw, v8);
      rms8(k8, 1.f / ks);
#pragma unroll
      for (int i = 0; i < 8; ++i) v8[i] *= 1.f / vs;
      const uint2 kq = pack8_e4m3(k8), vq = pack8_e4m3(v8);
      if (LQ == 8 || jn < LQ) {  // fresh-attn QLEN8: no cache row for a token past q_len
        *(uint2*)(kc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = kq;
        *(uint2*)(vc + loc * KVROW + hp * 128 + hh * 64 + part * 8) = vq;
      }
      *(uint2*)(nk + swz(jn, hh * 4 + (part >> 1)) + (part & 1) * 8) = kq;
      uint4 vf;
      f8x4_to_bf4(vq.x, vf.x, vf.y);
      f8x4_to_bf4(vq.y, vf.z, vf.w);
      *(uint4*)(nvh + sw256(jn, hh * 8 + part)) = vf;
    } else if (tid < 256) {  // rows 8..15 of the new-token tiles are zero
      const int i = tid - 128;
      if (i < 64) *(uint4*)(nk + 8 * 128 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
      *(uint4*)(nvh + 8 * 256 + i * 16) = make_uint4(0u, 0u, 0u, 0u);
    }
  }
  fence_async_smem();  // the queries are read by wgmma (async proxy)
  named_bar(5, NTC);
  TR(2);
  cluster_arrive_relaxed();

  // --- main loop: this warpgroup's tiles (parity par) for KV head h; warp mt = its 16 query rows
  const uint32_t qaddr = sm0 + OFF_Q + h * 64 * 64;
  const float scale = scale_base * ks;
  float o[8][4];
#pragma unroll
  for (int dn = 0; dn < 8; ++dn) o[dn][0] = o[dn][1] = o[dn][2] = o[dn][3] = 0.f;
  float m[2] = {NEG_INF, NEG_INF}, lacc[2] = {0.f, 0.f};  // FP32 row sums of the unrounded P (rows r, r + 8)
  const uint32_t ring = sm0 + par * ST * TILE, bp = sm0 + OFF_BAR + par * 4 * ST * 8;
  const uint64_t kdesc = gdesc(ring + h * 64, 16, 1024), vtdesc = gdesc64(ring + h * 4096);
  const uint64_t qd0 = gdesc64(qaddr), qd1 = gdesc64(qaddr + 32);
  // attn_vq's lazy-rescale state per row: m + LAZY8 (the rescale test) and m - P8_SHIFT (P = 2^(s scale - mu))
  float th[2] = {NEG_INF, NEG_INF}, mu[2] = {-WS_P8_SHIFT, -WS_P8_SHIFT};
  uint32_t pa[2][4];  // P as E4M3, the two k32 A fragments
  // half: this parity's last tile is the split's last and holds at most 32 keys -> peeled, at N = 32
  const bool hlast = nt_p > 0 && par + 2 * (nt_p - 1) == ntiles - 1 && n - (ntiles - 1) * BN <= 32;
  if constexpr (OFB != 0) {  // V1F-POFS: parity 1 starts its tiles once parity 0 passed its offset point in tile 0
    if (par == 1) mbar_wait_cta(sm0 + OFF_CB + 8, 0);
  }
  for (int i = 0; i < nt_p - (hlast ? 1 : 0); ++i) {
    const int slot = i % ST, t = par + 2 * i;
    const uint32_t ph = (i / ST) & 1;
    const uint64_t kd0 = kdesc + (uint64_t)(slot * (TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vt0 = vtdesc + (uint64_t)(slot * (TILE >> 4)), vt1 = vt0 + 2;  // keys 0-31, 32-63
    mbar_wait_cta(bp + slot * 8, ph);  // landed
    fence_async_smem();
    float sc[8][4];
    wg_qk(sc, qd0, qd1, kd0, kd1);
    wg_wait<0>();  // Q.K^T(i) done
    reg_fence(sc);
    reg_fence(o);
    reg_fence(pa);
    mbar_arrive_cta(bp + ST * 8 + slot * 8);  // kfree: this thread is done with the slot's keys
    if constexpr (OFB == 1) {  // V1F-POFS 1: release parity 1 after Q.K^T(0)
      if (par == 0 && i == 0) mbar_arrive_cta(sm0 + OFF_CB + 8);
    }
    const int nv = n - t * BN;
    if (nv < BN) {
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    }
    {  // attn_vq's softmax_lazy<8, 4> with the hoisted state; row maxima as trees (v7u: FP32 row sums)
      float r[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        float q[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) q[nt] = fmaxf(sc[nt][2 * e], sc[nt][2 * e + 1]);
        r[e] = fmaxf(fmaxf(fmaxf(q[0], q[1]), fmaxf(q[2], q[3])), fmaxf(fmaxf(q[4], q[5]), fmaxf(q[6], q[7])));
        {  // claude-attn SHFL3 (#10844 KEEP): the quad max in one butterfly round (xor 1 / 2 / 3 together); max is exact in any order
          const float s1 = __shfl_xor_sync(0xffffffffu, r[e], 1), s2 = __shfl_xor_sync(0xffffffffu, r[e], 2);
          const float s3 = __shfl_xor_sync(0xffffffffu, r[e], 3);
          r[e] = fmaxf(fmaxf(r[e], s1), fmaxf(s2, s3));
        }
      }
      const float t0 = r[0] * scale, t1 = r[1] * scale;
      if (__any_sync(0xffffffffu, t0 > th[0] || t1 > th[1])) {
        const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
        const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
        const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
        m[0] = mn0;
        m[1] = mn1;
        th[0] = mn0 + WS_LAZY8;
        th[1] = mn1 + WS_LAZY8;
        mu[0] = g0 - WS_P8_SHIFT;
        mu[1] = g1 - WS_P8_SHIFT;
        lacc[0] *= a0;
        lacc[1] *= a1;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
          o[dn][0] *= a0;
          o[dn][1] *= a0;
          o[dn][2] *= a1;
          o[dn][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 8; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));
#pragma unroll
      for (int e = 0; e < 2; ++e) {  // this thread's FP32 row sums of the unrounded P (rows r, r + 8), as FA3 sums them
        float q[8];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) q[nt] = sc[nt][2 * e] + sc[nt][2 * e + 1];
        lacc[e] += ((q[0] + q[1]) + (q[2] + q[3])) + ((q[4] + q[5]) + (q[6] + q[7]));
      }
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {  // k32 step kc: this lane's own columns 2c, 2c + 1, 8 + 2c, 9 + 2c of each 16
        pa[kc][0] = ws_e4m3x4(sc[4 * kc][0], sc[4 * kc][1], sc[4 * kc + 1][0], sc[4 * kc + 1][1]);
        pa[kc][1] = ws_e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);
        pa[kc][2] = ws_e4m3x4(sc[4 * kc + 2][0], sc[4 * kc + 2][1], sc[4 * kc + 3][0], sc[4 * kc + 3][1]);
        pa[kc][3] = ws_e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);
      }
    }
    if constexpr (OFB == 2) {  // V1F-POFS 2: release parity 1 after the softmax(0)
      if (par == 0 && i == 0) mbar_arrive_cta(sm0 + OFF_CB + 8);
    }
    mbar_wait_cta(bp + 2 * ST * 8 + slot * 8, ph);  // vready
    ws_pv8(o, pa, vt0, vt1);
    wg_wait<0>();  // P.V(i) retired inside its tile (one in flight across the back-edge makes ptxas serialize wgmmas)
    reg_fence(o);
    reg_fence(pa);
    mbar_arrive_cta(bp + 3 * ST * 8 + slot * 8);  // empty
  }
  if (hlast) {  // the peeled half tile: Q.K^T and the softmax over keys 0-31, P.V over keys 0-31
    const int i = nt_p - 1, slot = i % ST, t = par + 2 * i;
    const uint32_t ph = (i / ST) & 1;
    const uint64_t kd0 = kdesc + (uint64_t)(slot * (TILE >> 4)), kd1 = kd0 + 2;
    const uint64_t vt0 = vtdesc + (uint64_t)(slot * (TILE >> 4));
    mbar_wait_cta(bp + slot * 8, ph);  // landed
    fence_async_smem();
    float sc[4][4];
    ws_qk32(sc, qd0, qd1, kd0, kd1);
    wg_wait<0>();
    reg_fence(sc);
    reg_fence(o);
    mbar_arrive_cta(bp + ST * 8 + slot * 8);  // kfree
    if constexpr (OFB == 1) {  // V1F-POFS 1: the peeled half tile is tile 0 when nt_p == 1
      if (par == 0 && nt_p == 1) mbar_arrive_cta(sm0 + OFF_CB + 8);
    }
    const int nv = n - t * BN;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e)
        if (nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;
    uint32_t p4[4];
    {
      float r[2];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        r[e] = fmaxf(fmaxf(fmaxf(sc[0][2 * e], sc[0][2 * e + 1]), fmaxf(sc[1][2 * e], sc[1][2 * e + 1])),
                     fmaxf(fmaxf(sc[2][2 * e], sc[2][2 * e + 1]), fmaxf(sc[3][2 * e], sc[3][2 * e + 1])));
        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 1));
        r[e] = fmaxf(r[e], __shfl_xor_sync(0xffffffffu, r[e], 2));
      }
      const float t0 = r[0] * scale, t1 = r[1] * scale;
      if (__any_sync(0xffffffffu, t0 > th[0] || t1 > th[1])) {
        const float mn0 = fmaxf(m[0], t0), mn1 = fmaxf(m[1], t1);
        const float g0 = mn0 == NEG_INF ? 0.f : mn0, g1 = mn1 == NEG_INF ? 0.f : mn1;
        const float a0 = ex2(m[0] - g0), a1 = ex2(m[1] - g1);
        m[0] = mn0;
        m[1] = mn1;
        th[0] = mn0 + WS_LAZY8;
        th[1] = mn1 + WS_LAZY8;
        mu[0] = g0 - WS_P8_SHIFT;
        mu[1] = g1 - WS_P8_SHIFT;
        lacc[0] *= a0;
        lacc[1] *= a1;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
          o[dn][0] *= a0;
          o[dn][1] *= a0;
          o[dn][2] *= a1;
          o[dn][3] *= a1;
        }
      }
#pragma unroll
      for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu[e >> 1]));
#pragma unroll
      for (int e = 0; e < 2; ++e)
        lacc[e] += ((sc[0][2 * e] + sc[0][2 * e + 1]) + (sc[1][2 * e] + sc[1][2 * e + 1])) +
                   ((sc[2][2 * e] + sc[2][2 * e + 1]) + (sc[3][2 * e] + sc[3][2 * e + 1]));
      p4[0] = ws_e4m3x4(sc[0][0], sc[0][1], sc[1][0], sc[1][1]);
      p4[1] = ws_e4m3x4(sc[0][2], sc[0][3], sc[1][2], sc[1][3]);
      p4[2] = ws_e4m3x4(sc[2][0], sc[2][1], sc[3][0], sc[3][1]);
      p4[3] = ws_e4m3x4(sc[2][2], sc[2][3], sc[3][2], sc[3][3]);
    }
    if constexpr (OFB == 2) {  // V1F-POFS 2: the peeled half tile is tile 0 when nt_p == 1
      if (par == 0 && nt_p == 1) mbar_arrive_cta(sm0 + OFF_CB + 8);
    }
    mbar_wait_cta(bp + 2 * ST * 8 + slot * 8, ph);  // vready
    ws_pv8h(o, p4, vt0);
    wg_wait<0>();
    reg_fence(o);
    mbar_arrive_cta(bp + 3 * ST * 8 + slot * 8);  // empty
  }
  if constexpr (OFB != 0) {  // V1F-POFS: a parity 0 with no tiles still releases parity 1
    if (par == 0 && nt_p == 0) mbar_arrive_cta(sm0 + OFF_CB + 8);
  }
  // P = 2^(s - m + 8): O and l back to true units for the new-token tile and the merges (exact)
#pragma unroll
  for (int dn = 0; dn < 8; ++dn)
#pragma unroll
    for (int e = 0; e < 4; ++e) o[dn][e] *= WS_P8_UNIT;
  float l[2] = {lacc[0] * WS_P8_UNIT, lacc[1] * WS_P8_UNIT};  // this thread's partials, summed below
  if (last && par == 1) {  // the block's own tokens (causal), on the parity with fewer (or equal) tiles
    uint32_t qa[2][4];
#pragma unroll
    for (int k2 = 0; k2 < 2; ++k2)
      ldsm4(qaddr + sw64(mt * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, k2 * 2 + (lane >> 4)), qa[k2][0], qa[k2][1],
            qa[k2][2], qa[k2][3]);
    ver_new_tile(nk, nvh, h, mt, lane, qa, scale, m, l, o);
  }
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 1);
  l[0] += __shfl_xor_sync(0xffffffffu, l[0], 2);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 1);
  l[1] += __shfl_xor_sync(0xffffffffu, l[1], 2);
  TR(3);
  // the output gate, loaded after the loop (not kept alive across it) and its sigmoid while the merges run
  uint2 graw = make_uint2(0u, 0u);
  if (act && (LQ == 8 || jR < LQ)) graw = *(const uint2*)(qkv + (int64_t)(b * LQ + jR) * QROW + (HQ + 2 * HKV + hqR) * 64 + d0);  // fresh-attn QLEN8
  float sg[4];
  {
    const float g4[4] = {bf2f(graw.x & 0xffff), bf2f(graw.x >> 16), bf2f(graw.y & 0xffff), bf2f(graw.y >> 16)};
#pragma unroll
    for (int i = 0; i < 4; ++i) sg[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
  }

  // --- parity 1 -> shared ([head][value][thread], conflict-free); parity 0 merges it and stages the head's 64 rows
  named_bar(5, NTC);  // every math warpgroup is out of the rings
  float* pm = (float*)sm + h * 36 * 128;
  if (par == 1) {
#pragma unroll
    for (int dn = 0; dn < 8; ++dn)
#pragma unroll
      for (int e = 0; e < 4; ++e) pm[(dn * 4 + e) * 128 + wtid] = o[dn][e];
    pm[32 * 128 + wtid] = m[0], pm[33 * 128 + wtid] = m[1], pm[34 * 128 + wtid] = l[0], pm[35 * 128 + wtid] = l[1];
  }
  named_bar(5, NTC);
  if (par == 0) {
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      const float m2 = pm[(32 + hf) * 128 + wtid], l2 = pm[(34 + hf) * 128 + wtid];
      const float mn = fmaxf(m[hf], m2), mu = mn == NEG_INF ? 0.f : mn;
      const float a = ex2(m[hf] - mu), a2 = ex2(m2 - mu);
      m[hf] = mn;
      l[hf] = l[hf] * a + l2 * a2;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) {
        o[dn][2 * hf] = o[dn][2 * hf] * a + pm[(dn * 4 + 2 * hf) * 128 + wtid] * a2;
        o[dn][2 * hf + 1] = o[dn][2 * hf + 1] * a + pm[(dn * 4 + 2 * hf + 1) * 128 + wtid] * a2;
      }
    }
    float* stg = (float*)(sm + OFF_VH);  // owner-major rows (owner = row / RPC)
    const int q = lane & 3;
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
      if constexpr (SIDE == 2) {  // arch C1: a side CTA's rows stay FP32 (unnormalized o, then m, l): PART floats per row
        float* p = stg + (h * 64 + mt * 16 + g + hf * 8) * PART;
#pragma unroll
        for (int dn = 0; dn < 8; ++dn) *(float2*)(p + 8 * dn + 2 * q) = make_float2(o[dn][2 * hf], o[dn][2 * hf + 1]);
        if (q == 0) *(float2*)(p + 64) = make_float2(m[hf], l[hf]);
        continue;
      }
      float* p = stg + (h * 64 + mt * 16 + g + hf * 8) * PB;
      const float il = l[hf] > 0.f ? __fdividef(1.f, l[hf]) : 0.f;
#pragma unroll
      for (int dn = 0; dn < 8; ++dn) ((uint32_t*)p)[dn * 4 + q] = bf2pack(o[dn][2 * hf] * il, o[dn][2 * hf + 1] * il);
      if (q == 0) *(float2*)(p + 32) = make_float2(m[hf], l[hf]);
    }
    fence_async_smem();  // the staged rows are read by the bulk copies (async proxy)
  }
  named_bar(5, NTC);
  cluster_wait();  // every CTA's mbarrier is initialized
  if (SIDE != 2 && tid >= 1 && tid < C) {  // the C - 1 peers (d == cr would be this CTA), staggered by sender rank
    const int d = (tid + (int)cr) % C;
    bulk_to_peer(mapa(su32(slots + (int)cr * RPC * PB), d), sm0 + OFF_VH + d * RPC * PB * 4, RPC * PB * 4,
                 mapa(bar_a, d));
  }
  mbar_wait_cluster(bar_a, 0);
  cluster_arrive_relaxed();  // received; once every CTA has arrived no copy touches anyone's shared memory
  TR(4);

  // --- this CTA's RPC rows: merge the C partials; then workspace + ticket across clusters; epilogue
  const int rr = tid >> 4;
  if constexpr (SIDE == 2) {  // arch C1 (mk_c1v2.py): this side CTA owns all ROWS staged rows of its split
    const int t2 = tid & 255, r2 = t2 >> 4, d2 = (t2 & 15) * 4;  // 512 math threads = 2 row groups x 16 rows x 16 dim quads
    if (tid < NTC) {
#pragma unroll
      for (int pass = 0; pass < C / 2; ++pass) {  // the FP32 rows -> sums at the fixed reference 0 in the accumulator
        const int R2 = (2 * pass + (tid >> 8)) * RPC + r2;
        const float* p = (const float*)(sm + OFF_VH) + R2 * PART;
        const float2 ml = *(const float2*)(p + 64);
        const float f = ml.x == NEG_INF ? 0.f : ex2(ml.x);  // 2^m (o is unnormalized)
        const float4 v = *(const float4*)(p + d2);
        float* acc = ws + ((int64_t)(b * npairs + hp) * ROWS + R2) * 68;
        ws_red4(acc + d2, v.x * f, v.y * f, v.z * f, v.w * f);
        if (d2 == 0) ws_red1(acc + 64, ml.y * f);
      }
    }
    named_bar(5, NTC);  // every thread's adds are issued; each ticket's acq_rel release is cumulative through this barrier
    int mine = 0;
    if (tid < C) {  // thread gi takes row group gi's ticket: the C tickets are in flight together
      int* c = cnt + (b * npairs + hp) * C + tid;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      mine = old == TGT - 1;
      if (mine) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    int won = 0;
#pragma unroll
    for (int gi = 0; gi < C; ++gi) won |= (ws_bar_or(5, NTC, tid == gi && mine) != 0) << gi;
    if (tid < NTC && won) {
#pragma unroll 1
      for (int pass = 0; pass < C / 2; ++pass) {  // the owners' epilogue for the row groups this CTA won, 2 per pass
        const int gi = 2 * pass + (tid >> 8);
        if (!((won >> gi) & 1)) continue;  // warp-uniform: 256 threads per group
        const int R2 = gi * RPC + r2, jR2 = (R2 & 63) >> 3, hqR2 = (hp * 2 + (R2 >> 6)) * 8 + (R2 & 7);
        float* acc = ws + ((int64_t)(b * npairs + hp) * ROWS + R2) * 68;
        const uint2 gr = LQ == 8 || jR2 < LQ ? *(const uint2*)(qkv + (int64_t)(b * LQ + jR2) * QROW + (HQ + 2 * HKV + hqR2) * 64 + d2)
                                             : make_uint2(0u, 0u);  // fresh-attn QLEN8
        float4 oo = __ldcg((const float4*)(acc + d2));
        const float Ls2 = __ldcg(acc + 64);
        const float g4[4] = {bf2f(gr.x & 0xffff), bf2f(gr.x >> 16), bf2f(gr.y & 0xffff), bf2f(gr.y >> 16)};
        float s4[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) s4[i] = __fdividef(1.f, 1.f + __expf(-g4[i]));
        const float sc = __fdividef(vs, Ls2);
        oo.x *= sc, oo.y *= sc, oo.z *= sc, oo.w *= sc;
        oo.x = bf2f(f2bf(oo.x)), oo.y = bf2f(f2bf(oo.y)), oo.z = bf2f(f2bf(oo.z)), oo.w = bf2f(f2bf(oo.w));
        float ss = oo.x * oo.x + oo.y * oo.y + oo.z * oo.z + oo.w * oo.w;
        ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        ss += __shfl_xor_sync(0xffffffffu, ss, 2);
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
        const float y0 = oo.x * inv * s4[0], y1 = oo.y * inv * s4[1], y2 = oo.z * inv * s4[2], y3 = oo.w * inv * s4[3];
        if (LQ == 8 || jR2 < LQ) *(uint2*)(out + (int64_t)(b * LQ + jR2) * HQ * 64 + hqR2 * 64 + d2) =  // fresh-attn QLEN8
            make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
        __stcg((float4*)(acc + d2), make_float4(0.f, 0.f, 0.f, 0.f));  // zero the row for the next call
        if (d2 == 0) __stcg(acc + 64, 0.f);
      }
    }
    cluster_wait();  // the arrive above (a one-CTA cluster) and the producer's phases, as the owners' final wait
    TR(5);
    return;
  }
  float4 oo = make_float4(0.f, 0.f, 0.f, 0.f);
  float mx = NEG_INF, Ls = 0.f;
  if (act) {
    float mc[C], lc[C];
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float2 ml = *(const float2*)((c == (int)cr ? (const float*)(sm + OFF_VH) : slots) + (c * RPC + rr) * PB + 32);
      mc[c] = ml.x, lc[c] = ml.y;
      mx = fmaxf(mx, ml.x);
    }
    const float mu = mx == NEG_INF ? 0.f : mx;
#pragma unroll
    for (int c = 0; c < C; ++c) {
      const float f = lc[c] * ex2(mc[c] - mu);
      Ls += f;
      const float4 v = bf4f(*(const uint2*)((c == (int)cr ? (const float*)(sm + OFF_VH) : slots) + (c * RPC + rr) * PB + d0 / 2));
      oo.x += v.x * f, oo.y += v.y * f, oo.z += v.z * f, oo.w += v.w * f;
    }
  }
  bool fin = true;
  float* acz = nullptr;  // box 1 zl: the winner's row in the accumulator, zeroed after its output store
  if (NCL > 1) {  // xr: the clusters' partials meet as FP32 sums at the fixed reference 0 in a self-zeroing accumulator
    float* acc = ws + ((int64_t)(b * npairs + hp) * ROWS + R) * 68;  // this thread's row: o 64 | l | pad 3
    if (act) {
      const float f = mx == NEG_INF ? 0.f : ex2(mx);  // 2^mx: exact
      ws_red4(acc + d0, oo.x * f, oo.y * f, oo.z * f, oo.w * f);
      if (d0 == 0) ws_red1(acc + 64, Ls * f);
    }
    named_bar(5, NTC);  // thread 0's acq_rel ticket releases every thread's adds (cumulative through this barrier)
    int lastc = 0;
    if (tid == 0) {  // release this CTA's sums (bar.sync makes it cumulative), acquire the others' on the last
      int* c = cnt + (b * npairs + hp) * C + cr;
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(old) : "l"(c) : "memory");
      lastc = old == (SIDE == 1 || SIDE == 3 ? TGT : NCL) - 1;  // arch C1: + the side CTAs
      if (lastc) asm volatile("st.relaxed.gpu.global.s32 [%0], 0;" ::"l"(c) : "memory");
    }
    fin = ws_bar_or(5, NTC, lastc) != 0;  // the barrier broadcasts thread 0's ticket (no shared flag)
    if (fin && act) {  // the sums of this row, then zero for the next call
      oo = __ldcg((const float4*)(acc + d0));
      Ls = __ldcg(acc + 64);
      acz = acc;
    }
  }
  if (fin && act) {
    const float sc = __fdividef(vs, Ls);
    oo.x *= sc, oo.y *= sc, oo.z *= sc, oo.w *= sc;
    oo.x = bf2f(f2bf(oo.x)), oo.y = bf2f(f2bf(oo.y)), oo.z = bf2f(f2bf(oo.z)), oo.w = bf2f(f2bf(oo.w));  // BF16 attention output, as SGLang rounds it before the output RMSNorm
    float ss = oo.x * oo.x + oo.y * oo.y + oo.z * oo.z + oo.w * oo.w;
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 8);
    const float inv = rsqrtf(ss * (1.f / 64.f) + 1e-5f);
    const float y0 = oo.x * inv * sg[0], y1 = oo.y * inv * sg[1], y2 = oo.z * inv * sg[2], y3 = oo.w * inv * sg[3];
    if (LQ == 8 || jR < LQ) *(uint2*)(out + (int64_t)(b * LQ + jR) * HQ * 64 + hqR * 64 + d0) =  // fresh-attn QLEN8
        make_uint2((uint32_t)f2bf(y0) | ((uint32_t)f2bf(y1) << 16), (uint32_t)f2bf(y2) | ((uint32_t)f2bf(y3) << 16));
    if (acz) {  // zero this row for the next call
      __stcg((float4*)(acz + d0), make_float4(0.f, 0.f, 0.f, 0.f));
      if (d0 == 0) __stcg(acz + 64, 0.f);
    }
  }
  cluster_wait();  // DSMEM lifetime: no CTA exits before every peer has received its rows
  TR(5);
}

}  // namespace fb
"""  # end _FB_SRC
_FB_K = {}
_FB_CNT = {}


class _FbAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("val", ctypes.c_uint * 16)]


class _FbCfg(ctypes.Structure):
    _fields_ = [("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3), ("smem", ctypes.c_uint),
                ("stream", ctypes.c_void_p), ("attrs", ctypes.POINTER(_FbAttr)), ("nattrs", ctypes.c_uint)]



def _fb_argc(a):  # web-attn B1FRONT arm 3 (mk_b1front.py): FB_ARGS order -> FB_ARGS_C order
    return [a[3], a[4], a[5], a[1], a[8], a[9], a[0], a[2], a[6], a[7], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17],
            a[18], a[19]]


def _fb_argp(kname, a):  # web-attn: FB_ARGS order -> FB_ARGS_P order for the _f2 / VQP kernels
    if not kname.endswith("_f2"):
        return a
    return [a[3], a[1], a[4], a[5], a[15], a[16], a[14], a[13], a[0], a[2], a[6], a[7], a[8], a[9], a[10], a[11], a[12], a[17],
            a[18], a[19]]

class _Refused(RuntimeError):  # fresh-attn LFB: a refused cluster launch (nothing ran)
    pass


_FB_REFUSED = set()  # fresh-attn LFB: devices whose fb cluster launch was refused


# >>> arch2 V1F-REG (Attention ATT-T124, okc/muse_attention_decode/arch2/v1freg/mk_v1freg.py): preg48: verq_ws_p setmaxnreg producer 48 / consumer 104 (base 40 / 104).
# Only fb::verq_ws_p* compiles from _V1FR_SRC (an edited copy of _FB_SRC); every other kernel compiles from the unchanged
# _FB_SRC, so its SASS is byte-identical to b4925f42's. Names apart from the box4 SCHED-SW block's.
_V1FR_NAME = 'fb::verq_ws_p'
_V1FR_REGION = ('verq_ws_p(FB_ARGS_P) {', '}  // namespace fb')
_V1FR_EDITS = [('asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(WS_PREG));', 'asm volatile("setmaxnreg.dec.sync.aligned.u32 48;");  // arch2 V1F-REG')]


def _v1fr_src(src):
    a = src.index(_V1FR_REGION[0])
    b = src.index(_V1FR_REGION[1], a)
    body = src[a:b]
    for old, new in _V1FR_EDITS:
        assert body.count(old) == 1, ('V1F-REG anchor', old[:60], body.count(old))
        body = body.replace(old, new)
    return src[:a] + body + src[b:]


_V1FR_SRC = _v1fr_src(_FB_SRC)
# >>> arch2 XS-C-RT (item from hd-attn; mk_xsc.py): fresh-attn's verq_ws_p X-split + XC (FB_XS 6, #2120), box4's attn_sch_v1f_xsc
# edits verbatim, applied on top of preg48's _V1FR_SRC: every fb::verq_ws_p instance compiles with both; other kernels unchanged.
_XSC_REGION = ('verq_ws_p(FB_ARGS_P) {', '}  // namespace fb')
_XSC_EDITS = [(r'''  float* pm = (float*)sm + h * 36 * 128;
''', r'''  float* pm = (float*)sm + h * 36 * 128;
  if ((FB_XS & 2) && par == 0) cluster_wait();  // fresh-attn XC: parity 0 takes the phase-0 wait while parity 1 writes
''', 1), (r'''  named_bar(5, NTC);
  if (par == 0) {
''', r'''  named_bar(5, NTC);
  if ((FB_XS & 2) && par == 1) cluster_wait();  // fresh-attn XC: parity 1 takes it while parity 0 merges and stages
  if (par == 0) {
''', 1), (r'''    fence_async_smem();  // the staged rows are read by the bulk copies (async proxy)
  }
  named_bar(5, NTC);
  cluster_wait();  // every CTA's mbarrier is initialized
  if (SIDE != 2 && tid >= 1 && tid < C) {''', r'''    fence_async_smem();  // the staged rows are read by the bulk copies (async proxy)
    if constexpr (SIDE != 2) {
      if (FB_XS & 4) {  // fresh-attn X-split: this warp's 16 staged rows are owner 4 h + mt's; one bulk copy now
        __syncwarp();
        const int d = h * 4 + mt;
        if (lane == 0 && d != (int)cr)
          bulk_to_peer(mapa(su32(slots + (int)cr * RPC * PB), d), sm0 + OFF_VH + d * RPC * PB * 4, RPC * PB * 4,
                       mapa(bar_a, d));
      }
    }
  }
  named_bar(5, NTC);
  if (!(FB_XS & 2)) cluster_wait();  // every CTA's mbarrier is initialized (fresh-attn XC: taken above)
  if (!(FB_XS & 4) && SIDE != 2 && tid >= 1 && tid < C) {''', 1)]


def _xsc_src(src):
    a = src.index(_XSC_REGION[0])
    b = src.index(_XSC_REGION[1], a)
    body = src[a:b]
    for old, new, n in _XSC_EDITS:
        assert body.count(old) == n, ('XS-C anchor', old[:60], body.count(old), n)
        body = body.replace(old, new)
    return '#define FB_XS 6\n' + src[:a] + body + src[b:]


_V1FR_SRC = _xsc_src(_V1FR_SRC)
# <<< arch2 XS-C-RT
# <<< arch2 V1F-REG


def _fb_launch(name, grid, threads, cluster, smem, args, opts=None):  # ft-attn-b1prep B1-LOT2: opts = NVRTC options (None: production)
    """Compile once (NVRTC) and launch on the current stream with a cluster shape: tensors pass as pointers,
    ints as int32, floats as float32."""
    lib = torch.cuda._utils._get_gpu_runtime_library()
    key = (name, tuple(opts)) if opts else name  # ft-attn-b1prep B1-LOT2: the compile cache keys on the options too
    k = _FB_K.get(key)
    if k is None:
        v1fr = name.startswith(_V1FR_NAME)  # arch2 V1F-REG: verq_ws_p instances only
        k = _FB_K[key] = [_scf_cc(_V1FR_SRC if v1fr else _FB_SRC, name, compute_capability="90a", nvcc_options=opts), 0]
        if lib.cuFuncSetAttribute(k[0].func, 14, 1) != 0 and cluster > 8:  # arch2 LOCK: non-portable cluster sizes (16) refused
            del _FB_K[key]  # no half-set entry: the next compile sets the attribute again
            raise _Refused(f"{name}: a non-portable cluster of {cluster} CTAs is not allowed")
    if smem > k[1]:
        if lib.cuFuncSetAttribute(k[0].func, 8, smem) != 0:  # max dynamic shared memory (hd-attn SMFB: refused -> fall back)
            raise _Refused(f"{name}: {smem} B of dynamic shared memory refused")
        k[1] = smem
    keep = [ctypes.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else ctypes.c_float(x) if isinstance(x, float)
            else ctypes.c_int(x) for x in args]
    params = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in keep])
    attrs = (_FbAttr * 1)()
    attrs[0].id = 4  # cluster dimension
    attrs[0].val[0], attrs[0].val[1], attrs[0].val[2] = cluster, 1, 1
    cfg = _FbCfg((ctypes.c_uint * 3)(*grid), (ctypes.c_uint * 3)(threads, 1, 1), smem,
                 ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), attrs, 1)
    rc = lib.cuLaunchKernelEx(ctypes.byref(cfg), k[0].func, params, None)
    if rc != 0:  # fresh-attn LFB: kernel_fn falls through to the non-fb paths
        raise _Refused(f"cuLaunchKernelEx({name}) refused: {rc}")


def _fb_launch_side(name, grid, threads, smem, args):
    """arch C1 (mk_c1v2.py, = mk_c1side.py's): NVRTC compile + launch as a programmatic dependent of the previous launch
    (attribute 6), no cluster, with the given dynamic smem (so its CTAs can't share an SM with the primary's)."""
    lib = torch.cuda._utils._get_gpu_runtime_library()
    k = _FB_K.get(name)
    if k is None:
        k = _FB_K[name] = [_scf_cc(_FB_SRC, name, compute_capability="90a"), 0]
    if smem > k[1]:
        assert lib.cuFuncSetAttribute(k[0].func, 8, smem) == 0  # max dynamic shared memory
        k[1] = smem
    keep = [ctypes.c_void_p(x.data_ptr()) if isinstance(x, torch.Tensor) else ctypes.c_float(x) if isinstance(x, float)
            else ctypes.c_int(x) for x in args]
    params = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in keep])
    attrs = (_FbAttr * 2)()
    attrs[0].id = 6  # programmatic stream serialization: a PDL dependent
    attrs[0].val[0] = 1
    attrs[1].id = 4  # arch C1 v3: an explicit (1, 1, 1) cluster, so barrier.cluster.* runs as the cluster barrier; without it
    attrs[1].val[0], attrs[1].val[1], attrs[1].val[2] = 1, 1, 1  # NVRTC's fallback is BAR.SYNC 0 at each site (synccheck #1201)
    cfg = _FbCfg((ctypes.c_uint * 3)(*grid), (ctypes.c_uint * 3)(threads, 1, 1), smem,
                 ctypes.c_void_p(torch.cuda.current_stream().cuda_stream), attrs, 2)
    rc = lib.cuLaunchKernelEx(ctypes.byref(cfg), k[0].func, params, None)
    assert rc == 0, f"cuLaunchKernelEx({name}) failed: {rc}"


def _fb_counters(dev):
    """Per-(request, pair, cluster rank) tickets for the cross-cluster merge; each call leaves them at zero."""
    c = _FB_CNT.get(dev)
    if c is None:
        c = _FB_CNT[dev] = torch.zeros(1 << 14, dtype=torch.int32, device=dev)
    return c


FB_V1B2 = 1  # fresh-attn mk_v1b2.py: v1 s at batch 2 (tp8, page 1) through dechs2_c with __launch_bounds__(256, 2) (MB2 1: two CTAs per SM, one wave); 0 = off fb
FB_B2_SLIDING_DEC = 0  # ft-attn-b1prep FINALS-SAFETY: 0 = sliding decode at B 2 off the fb path (#3360 IMA)
FB_MAX_B = 2  # arch2 ATT-T3 (mk_fbb2f.py + mk_fbb2g.py): full-layer decode / verify and sliding decode at batch <= FB_MAX_B go
# through fb.cu; sliding verify stays batch 1 (FBB2d #2876 KILLED); d1 s B2 by RULES:34 (b') (FBBAND #2840)


def _fb_ok(cfg):
    # full verify: one KV-head pair only (with 8 pairs verq's 8-CTA clusters lose to the base: 1.13x vs ~1.5x)
    ver_on = FB_VER_SLIDING_ON if cfg["window"] else FB_VER_FULL_MODE != "base" and cfg["num_kv_heads"] == 2
    nb = cfg["batch"] == 1 or (cfg["batch"] <= FB_MAX_B and (not cfg["window"] or (cfg["q_len"] == 1 and FB_B2_SLIDING_DEC)))  # arch2 FBB2f + FBB2g
    nb = nb or (FB_V1B2 and cfg["batch"] == 2 and cfg["window"] and cfg["q_len"] == 8 and cfg["num_kv_heads"] == 2
                and cfg["page_size"] == 1)  # fresh-attn V1B2: v1 s at batch 2 (tp8, page 1) on dechs2_c MB2 1
    qlen8 = (FB_QLEN8_S and cfg["window"] and cfg["batch"] == 1 and cfg["page_size"] == 1 and 2 <= cfg["q_len"] <= 7
             and FB_VER_DECV2 and FB_B1C_V)  # fresh-attn QLEN8: v1 s at q_len 2..7 on dechs2_c<..., LQ>
    qlen8f = (FB_QLEN8_F and not cfg["window"] and cfg["batch"] == 1 and cfg["page_size"] == 1 and 2 <= cfg["q_len"] <= 7
              and FB_VER_FULL_MODE == "quad" and FB_VERQ_WS and FB_VQP)  # fresh-attn QLEN8: v1 f at q_len 2..7 on verq_ws_p<..., LQ>
    return (FB_ON and nb and (cfg["q_len"] == 1 or (ver_on and (cfg["q_len"] == 8 or qlen8 or qlen8f))) and cfg["head_dim"] == 64
            and cfg["num_kv_heads"] % 2 == 0 and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"]
            and torch.cuda.current_device() not in _FB_REFUSED)  # fresh-attn LFB


_FB_ACC = {}


def _fb_acc(dev):
    """lab decf: FP32 row accumulators [request x pair][16][68] and their arrival counters; each call leaves both zero."""
    a = _FB_ACC.get(dev)
    if a is None:
        n = (1 << 16) * 3  # 3 copies (box 8, mk_decf_cp.py); >= B x pairs x 16 x 68 floats per copy at B = 1
        a = _FB_ACC[dev] = (torch.zeros(n, dtype=torch.float32, device=dev), torch.zeros(1 << 10, dtype=torch.int32, device=dev))
    return a


def _fb_dec(data):
    cfg = data["config"]
    B, hq, hkv, page, window = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
    nw, st, C, ncl = FB_DEC_SLIDING if window else FB_DEC_FULL
    ncl = max(1, ncl // (B * (hkv // 2)))  # about one wave of co-resident clusters in all (more pairs: fewer clusters each)
    ns = C * ncl
    pt, qkv = data["page_table"], data["qkv"]
    # cached tokens per split, whole 16-token sub-tiles: sliding layers hold at most window - 1 per request
    chunk = triton.cdiv(triton.cdiv(window - 1 if window else pt.shape[1] * page, ns), 16) * 16
    kname, nz, ntb = "dec", hkv // 2, 4096
    decf = not window and FB_DECF
    if decf:  # lab decf: independent CTAs over the context, merged by red.add (no cluster)
        nw, st, ns = FB_DECF
        ns, C, ncl = max(16, (ns or torch.cuda.get_device_properties(qkv.device).multi_processor_count) // B), 1, 1  # arch2 FBB2c: one wave at batch > 1
        chunk = triton.cdiv(triton.cdiv(pt.shape[1] * page, ns), 16) * 16
        kname = "decf"
    if window and FB_DEC_HS and ncl == 1:  # lab dhs: one cluster per KV head (64-B row halves, 8 rows)
        (nw, st), kname, nz, ntb = FB_DEC_HS, "dechs", hkv, 2048
        ring = max(nw * st * 2048, nw * (8 * 64 + 16) * 4)
    else:
        ring = max(nw * st * 4096, nw * (32 * 32 + 32) * 4)
    rowlist = FB_DEC_ROWLIST and kname == "dechs" and chunk <= nw * 16
    if rowlist:
        kname = "dechs_rowlist"
    smem = ring + 2048 + ntb + 16 * 68 * 4 + 16 + (0 if rowlist else chunk * 4)
    dev = qkv.device
    out = torch.empty((B, 1, hq * 64), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((B * (hkv // 2) * 16 * ncl * 68,), dtype=torch.float32, device=dev) if ncl > 1 else out
    cnt = _fb_counters(dev)
    if decf:
        ws, cnt = _fb_acc(dev)
    theta = cfg["rope_theta"]
    l2t = float(math.log2(theta)) if theta else 0.0
    tb = lambda x: "true" if x else "false"
    targs = f"{nw}, {st}, {tb(page == 1)}, {tb(l2t > 0.0)}" if decf else f"{nw}, {st}, {C}, {tb(ncl > 1)}, {tb(page == 1)}, {tb(l2t > 0.0)}"
    if FB_WML_SYNC and kname in ("dechs", "dechs_rowlist"):  # arch (mk_wml3.py): the (m, l)-in-qs race fix form
        targs += f", {int(FB_WML_SYNC)}"
    if FB_COLD and kname == "dechs_rowlist":  # ft-attn-hsplit COLD-OUT (mk_cold.py): 1 vote rerun + FRSUM out of line, 2 + row reload
        kname = "dechs_rowlist_co"
        targs += f"{'' if FB_WML_SYNC else ', 0'}, {int(FB_COLD)}"
    _fb_launch(f"fb::{kname}<{targs}>", (ns, B, nz), nw * 32,
               C, smem,
               [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"], data["v_cache"],
                data["k_scale"], data["v_scale"], out, ws, cnt, hq, hkv, window, chunk, chunk,
                l2t, float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E)],
               opts=LOT2_ARMS[FB_LOT2][0] if kname == "dechs_rowlist_co" and B == 1 and page == 1 else None)  # ft-attn-b1prep B1-LOT2
    return out


def _fb_ver(data):
    cfg = data["config"]
    B, hq, hkv, page, window = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"], cfg["window"]
    pt, qkv = data["page_table"], data["qkv"]
    dev = qkv.device
    Lq = cfg["q_len"]  # fresh-attn QLEN8: 8, or 2..7 on the batch-1 page-1 sliding path (dechs2_c)
    out = torch.empty((B, Lq, hq * 64), dtype=torch.bfloat16, device=dev)
    theta = cfg["rope_theta"]
    rope = [float(math.log2(theta)) if theta else 0.0, float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E)]
    if window and FB_VER_DECV2:  # box 7 dechs2: grid (C splits, B, KV heads x 4 token pairs), clusters of C
        nw, st, C = FB_VER_DECV2
        if DPSW_C8 and hkv > 2:  # arch2 FBB2d's cap (#2876); never under dechs2_c's 8 owners
            C = max(8, min(C, SM_COUNT // (B * hkv * 4)))
        chunk = triton.cdiv(triton.cdiv(window - 1, C), 16) * 16
        smem = nw * st * 2048 + 2048 + 2048 + C * 2 * 68 * 4 + 16 + chunk * 4 + nw * 32 * 4  # = dechs2's carve-up
        tb = lambda x: "true" if x else "false"
        k2, cx = ("dechs2_c", f", {hq}, {hkv}, {window}, {chunk}") if FB_B1C_V else ("dechs2", "")  # arch mk_c0b1.py: web-attn B1C
        a2 = [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"], data["v_cache"],
              data["k_scale"], data["v_scale"], out, out, _fb_counters(dev), hq, hkv, window, chunk, chunk] + rope
        _fb_launch(f"fb::{k2}<{nw}, {st}, {C}, {tb(page == 1)}, {tb(rope[0] > 0.0)}{cx}{f', 0, 0, {Lq}' if Lq != 8 else ', 0, 1' if FB_V1B2 and FB_B1C_V and B == 2 else (', 1' if FB_PG64V and FB_B1C_V and page > 1 else '')}{(f', 0, 0, 0, {int(FB_RR)}, {int(FB_TAIL)}' if FB_TAIL else f', 0, 0, 0, {int(FB_RR)}') if FB_RR and FB_B1C_V and B == 1 and page == 1 and Lq == 8 else ''}>", (C, B, hkv * ((Lq + 1) // 2)), nw * 32, C, smem,
                   _fb_argc(a2) if FB_B1C_V else a2,
                   opts=LOT2_ARMS[FB_LOT2][1] if FB_B1C_V and B == 1 and page == 1 and Lq == 8 else None)  # ft-attn-b1prep B1-LOT2
        return out
    if window:  # verh: grid (splits, B, KV heads), one cluster of C splits per (request, head)
        st, C = FB_VER_SLIDING
        chunk = triton.cdiv(triton.cdiv(window - 1, C), 16) * 16
        # = verh's carve-up: rings, FP16 V, queries, new K, new V, RoPE, warpgroup partial, staged rows, mbarriers,
        # cluster slots, rows (+ alignment)
        smem = (1024 + 2 * st * 8192 + 32768 + 4096 + 2048 + 4096 + 2048 + 18432 + 64 * 144 + 2 * st * 16 + 16
                + 64 * 144 + chunk * 4)  # lab: BF16 exchanged rows (144 B)
        _fb_launch(f"fb::verh<{st}, {C}, {FB_VER_TH}>", (C, B, hkv * FB_VER_TH), 256, C, smem,
                   [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"], data["v_cache"],
                    data["k_scale"], data["v_scale"], out, out, out, hq, hkv, window, chunk, chunk] + rope)
        return out
    if FB_VER_FULL_MODE == "quad":
        return _fb_full_quad(data)
    if FB_VER_FULL_MODE == "split":
        return _fb_full_split(data)
    st, C, ncl = FB_VER_FULL
    ns = C * ncl
    chunk = triton.cdiv(triton.cdiv(pt.shape[1] * page, ns), 16) * 16
    # = ver's carve-up: ring, FP16 V, queries, new K, new V, RoPE table, mbarriers, cluster slots, rows (+ alignment)
    smem = 1024 + st * 16384 + 32768 + 8192 + 2048 + 4096 + 2048 + 16 * st + 16 + 128 * 68 * 4 + chunk * 4
    ws = torch.empty((B * (hkv // 2) * 128 * ncl * 68,), dtype=torch.float32, device=dev) if ncl > 1 else out
    _fb_launch(f"fb::ver<{st}, {C}>", (ns, B, hkv // 2), 256, C, smem,
               [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"], data["v_cache"],
                data["k_scale"], data["v_scale"], out, ws, _fb_counters(dev), hq, hkv, window, chunk, chunk] + rope)
    return out


_WS_ACC: dict = {}


def _ws_acc(dev, n):
    """verq_ws's FP32 cross-cluster accumulator: zero on entry, re-zeroed by each call's ticket winners."""
    a = _WS_ACC.get((dev, n))
    if a is None:
        a = _WS_ACC[(dev, n)] = torch.zeros(n, dtype=torch.float32, device=dev)
    return a


def _fb_full_quad(data):
    """Full-attention 8-token verify at batch 1 in one launch: fb::verq (4 warpgroups, cluster + ticket merge)."""
    cfg = data["config"]
    Lq = cfg["q_len"]  # fresh-attn QLEN8: 8, or 2..7 at batch 1 page 1
    B, hq, hkv, page = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    qkv, pt = data["qkv"], data["page_table"]
    npairs = hkv // 2
    st, C, ncl = FB_VER_QUAD
    ncl = max(1, ncl // (B * npairs))  # about one wave of co-resident clusters in all
    ns = C * ncl
    chunk = triton.cdiv(triton.cdiv(pt.shape[1] * page, ns), 16) * 16
    c1 = FB_C1 and FB_VERQ_WS and ncl > 1 and B * npairs == 1 and SM_COUNT > ns  # arch C1 (mk_c1v2.py): idle SMs for a side grid
    if c1:  # the primary's chunk, then the side CTAs' (FB_C1_LAG fewer keys each: they start ~1 us later, #1150)
        nside = SM_COUNT - ns
        chunk = triton.cdiv(triton.cdiv(pt.shape[1] * page + nside * FB_C1_LAG, ns + nside), 16) * 16
        chunk_s = max(16, triton.cdiv(triton.cdiv(max(pt.shape[1] * page - ns * chunk, 0), nside), 16) * 16)
    # = verq's carve-up: rings, BF16 V, queries, new K, new V, mbarriers, cluster slots, rows (+ alignment)
    smem = 1024 + 2 * st * 16384 + 65536 + 8192 + 2048 + 4096 + 2 * st * 16 + 16 + 128 * 68 * 4 + chunk * 4
    name, nthr = f"fb::verq<{st}, {C}>", 512
    if FB_VERQ_WS:  # box 8: the warp-specialized verq (= verq_ws's carve-up: rings, staged rows, queries, new K, new V,
        # mbarriers, cluster slots, rows); the deepest ring (<= FB_VERQ_WS slots per parity) that fits beside the rows
        for st in range(FB_VERQ_WS, 1, -1):
            smem = 1024 + 2 * st * 16384 + 35 * 1024 + 8192 + 2048 + 4096 + 2 * 4 * st * 8 + 16 + 128 * 68 * 4 + chunk * 4
            if smem <= 227 * 1024 - 1024:  # the opt-in maximum less verq_ws's 1 KB of static shared memory
                break
        name, nthr = f"fb::verq_ws<{st}, {C}{f', {1 if FB_C1 == 1 else 3}, {ncl + nside}' if c1 else ''}>", 640  # arch C1 (mk_c1v2.py)
        if FB_VQP:  # web-attn VQP
            name = f"fb::verq_ws_p<{st}, {C}, {(1 if FB_C1 == 1 else 3) if c1 else 0}, {ncl + nside if c1 else 0}, {ns}{f', {Lq}' if Lq != 8 else ''}>"  # fresh-attn QLEN8
            if FB_OFS and not c1:  # ft-attn-c1v1f V1F-POFS (mk_pofs.py): the parity phase-offset instance
                name = f"fb::verq_ws_p<{st}, {C}, 0, 0, {ns}, {Lq if Lq != 8 else 0}, {FB_OFS if FB_OFS < 24 or hkv == 2 else 2}>"
    dev = qkv.device
    out = torch.empty((B, Lq, hq * 64), dtype=torch.bfloat16, device=dev)  # fresh-attn QLEN8
    ws = torch.empty((B * npairs * 128 * ncl * 68,), dtype=torch.float32, device=dev) if ncl > 1 else out
    if FB_VERQ_WS and ncl > 1:  # box 8 xr: verq_ws's cross-cluster sums, a persistent self-zeroing FP32 accumulator
        ws = _ws_acc(dev, B * npairs * 128 * 68)
    _fb_launch(name, (ns, B, npairs), nthr, C, smem,
               _fb_argp("_f2" if FB_VQP else "", [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"], data["v_cache"],
                data["k_scale"], data["v_scale"], out, ws, _fb_counters(dev), hq, hkv, 0, chunk, chunk, 0.0,
                float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E)]))
    if c1:  # arch C1: the side grid from the primary's end (window = ns * chunk): a PDL dependent (FB_C1 1), else stream-ordered
        sargs = [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"], data["v_cache"],
                 data["k_scale"], data["v_scale"], out, ws, _fb_counters(dev), hq, hkv, ns * chunk, chunk_s, chunk_s, 0.0,
                 float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E)]
        sname, ssmem = f"fb::verq_ws<{st}, {C}, 2, {ncl + nside}>", smem - chunk * 4 + chunk_s * 4
        if FB_VQP:  # web-attn VQP
            sname, sargs = f"fb::verq_ws_p<{st}, {C}, 2, {ncl + nside}, {nside}{f', {Lq}' if Lq != 8 else ''}>", _fb_argp("_f2", sargs)  # fresh-attn QLEN8
        if FB_C1 == 1:
            _fb_launch_side(sname, (nside, B, npairs), nthr, ssmem, sargs)
        else:
            _fb_launch(sname, (nside, B, npairs), nthr, 1, ssmem, sargs)
    return out


def _fb_full_split(data):
    """Full-attention 8-token verify at batch 1: fb::ver as a split kernel (2 CTAs/SM, one wave), then fb::comb."""
    cfg = data["config"]
    B, hq, hkv, page = cfg["batch"], cfg["num_q_heads"], cfg["num_kv_heads"], cfg["page_size"]
    qkv, pt = data["qkv"], data["page_table"]
    span = pt.shape[1] * page
    npairs = hkv // 2
    st = FB_VER_SPLIT_ST
    nsplit = max(1, min(2 * SM_COUNT // (B * npairs), triton.cdiv(span, 64)))
    chunk = triton.cdiv(triton.cdiv(span, nsplit), 16) * 16
    # = ver's carve-up without cluster slots: ring, BF16 V, queries, new K, new V, RoPE table, mbarriers, rows
    smem = 1024 + st * 16384 + 32768 + 8192 + 2048 + 4096 + 2048 + 16 * st + 16 + chunk * 4
    dev = qkv.device
    nrow = B * nsplit * npairs * 128
    ws = torch.empty((66 * nrow,), dtype=torch.float32, device=dev)  # [m | l | acc]
    out = torch.empty((B, 8, hq * 64), dtype=torch.bfloat16, device=dev)
    _fb_launch(f"fb::ver<{st}, 1, true>", (nsplit, B, npairs), 256, 1, smem,
               [qkv, data["seq_lens"], data["cache_loc"], pt, pt.stride(0), page, data["k_cache"], data["v_cache"],
                data["k_scale"], data["v_scale"], out, ws, _fb_counters(dev), hq, hkv, 0, chunk, chunk, 0.0,
                float(cfg["sm_scale"] * cfg["qk_scale_factor"] * LOG2E)])
    sg = 16 if nsplit <= 16 * 20 else 32
    _fb_launch(f"fb::comb<8, {triton.cdiv(nsplit, sg)}, {sg}>", (128, B, npairs), sg * 16, 1, 0,
               [qkv, ws[2 * nrow:], ws[:nrow], ws[nrow:2 * nrow], data["v_scale"], out, nsplit, hq, hkv])
    return out
def kernel_fn(data: Inputs) -> torch.Tensor:
    cfg = data["config"]
    if cfg["q_len"] > 8:  # prefill-size blocks (muse_prefill_layer reuses this file): SGLang's FA3
        return _sglang_fa3(data)
    if _fb_ok(cfg):  # batch-1 calls (and full layers at batch <= FB_MAX_B): one fused launch (fb.cu)
        try:
            return _fb_dec(data) if cfg["q_len"] == 1 else _fb_ver(data)
        except _Refused:  # fresh-attn LFB: the non-fb paths from now on on this device
            _FB_REFUSED.add(torch.cuda.current_device())
    if _cuda_ok(cfg):  # full-attention decode / 8-token verify: the native CUDA path
        return _cuda_full(data)
    if cfg["window"]:  # sliding layers: at most 2,055 keys per request
        if (SWDN_ON and torch.cuda.current_device() not in _SWDN_REFUSED and cfg["q_len"] == 1 and cfg["batch"] >= 2 and cfg["num_kv_heads"] > 2 and cfg["num_kv_heads"] % 2 == 0
                and cfg["num_q_heads"] == 8 * cfg["num_kv_heads"] and cfg["head_dim"] == 64 and 2048 >= cfg["window"] > 1):
            out = _swdn(data)  # prefill-attn SWDN (ATT-T83)
            if out is not None:  # arch2 LOCK: None = the launch was refused; fall through
                return out
        if _sw_ok(cfg):  # batch >= 2: one fused CUDA launch
            out = _sw_cuda(data)
            if out is not None:  # arch2 SWFB: None = the launch was refused; fall through
                return out
        if cfg["q_len"] > 1 and cfg["batch"] >= SLIDING_VERIFY_FA3_MIN_BATCH:
            return _sglang_fa3(data)
        if SLIDING_VERIFY_KV_PAIR and cfg["q_len"] > 1 and cfg["num_kv_heads"] % 2 == 0:
            return _kv_pair(data)
        return _per_head(data)
    if cfg["q_len"] == 1:
        if DECODE_FA3_MERGED and cfg["batch"] >= FA3_MERGED_MIN_BATCH and cfg["num_kv_heads"] * cfg["head_dim"] in (128, 256):
            return _fa3_merged(data)
        return _kv_pair(data) if cfg["batch"] >= KV_PAIR_MIN_BATCH and cfg["num_kv_heads"] % 2 == 0 else _per_head(data)
    if FA3_MERGED and cfg["batch"] >= FA3_MERGED_MIN_BATCH and cfg["num_kv_heads"] * cfg["head_dim"] in (128, 256):
        return _fa3_merged(data)
    if cfg["batch"] <= VERIFY_KV_PAIR_MAX_BATCH and cfg["num_kv_heads"] % 2 == 0:
        return _kv_pair(data)
    return _sglang_fa3(data)  # full-attention verify: FA3 is still faster (judge: ours 0.95x at batch 1)

# >>> ft-attn-d1s COMB2R (comb2/mk_comb2.py): verify full's comb_p as comb_p2 (two rows per warp; bitwise); see the kernel's notes
COMB2 = 1  # read per call: 0 = fa::comb_p (production); 1 = fa::comb_p2; 2 = fa::comb_p2 with the gate sigmoid before the PDL wait
_COMB2_SRC = _CUDA_SRC + '\nnamespace fa {\n// >>> ft-attn-d1s COMB2R (comb2/mk_comb2.py): comb_p with two (token, head) rows per warp, one per 16-lane half; bitwise comb_p\ntemplate <int NS, int W, bool SGE>\n__global__ void __launch_bounds__(32 * W) comb_p2(const bf16_t* __restrict__ qkv, const float* ws_acc, const float* ws_m,\n    const float* ws_l, const float* v_scale_p, bf16_t* __restrict__ out, int L, int HQ, int HKV, int BLOCK_M) {\n  static_assert(NS == 8 || NS == 16, "comb_p2: 8 or 16 splits");\n  constexpr int D = 64, KVT = 2, Q4 = NS / 4;  // Q4: pairs per parity (comb_p\'s R / 2)\n  constexpr unsigned F = 0xffffffffu;\n  const int lane = (int)(threadIdx.x & 31u), t = blockIdx.x, half = lane >> 4, cq = lane & 15, e = cq % NS;\n  const int hq = ((int)blockIdx.y * W + (int)(threadIdx.x >> 5)) * 2 + half;  // half 0: head 2 i, half 1: head 2 i + 1\n  const int G = HQ / HKV, P = HKV / KVT, b = t / L, j = t % L, h = hq / G;\n  const int r = (h % KVT) * G * L + j * G + hq % G;\n  const uint2 gv = __ldcg((const uint2*)(qkv + (int64_t)t * ((2 * HQ + 2 * HKV) * D) + (HQ + 2 * HKV + hq) * D + 4 * cq));\n  const float g[4] = {__uint_as_float(gv.x << 16), __uint_as_float(gv.x & 0xffff0000u), __uint_as_float(gv.y << 16),\n                      __uint_as_float(gv.y & 0xffff0000u)};\n  float sg[4];\n  if constexpr (SGE) {  // the gate sigmoid while attn_vq still runs (same operations as comb_p\'s epilogue)\n#pragma unroll\n    for (int c = 0; c < 4; ++c) sg[c] = cb_div(1.0f, __fadd_rn(cb_ex2(__fmul_rn(g[c], __uint_as_float(0xbfb8aa3bu))), 1.0f));\n  }\n  asm volatile("griddepcontrol.wait;" ::: "memory");  // PDL: attn_vq\'s partials are complete\n  const int w0 = (b * NS * P + h / KVT) * BLOCK_M + r, ws = P * BLOCK_M;  // w(s) = w0 + s * ws\n  float mr[NS], a[NS][4];\n#pragma unroll\n  for (int s = 0; s < NS; ++s) {  // every split of this lane\'s 4 dims: all loads in one round\n    const int w = w0 + s * ws;\n    mr[s] = ws_m[w];\n    const float4 v = *(const float4*)(ws_acc + (int64_t)w * D + 4 * cq);\n    a[s][0] = v.x; a[s][1] = v.y; a[s][2] = v.z; a[s][3] = v.w;\n  }\n  const int we = w0 + e * ws;\n  const float me = ws_m[we], le = ws_l[we], vs = *v_scale_p;\n  float mx = me;  // the splits\' max (exact in any order); xor offsets < 16: inside this half\n#pragma unroll\n  for (int o = NS / 2; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(F, mx, o));\n  float sc[NS];\n#pragma unroll\n  for (int s = 0; s < NS; ++s) sc[s] = mr[s] == NEG_INF ? 0.f : cb_ex2ftz(__fsub_rn(mr[s], mx));\n  const float se = me == NEG_INF ? 0.f : cb_ex2ftz(__fsub_rn(me, mx));\n  float dn = __fmaf_rn(se, le, __shfl_xor_sync(F, __fmul_rn(se, le), NS / 2));  // = comb_p\'s den, its pairs per half\n#pragma unroll\n  for (int o = NS / 4; o > 0; o >>= 1) dn = __fadd_rn(dn, __shfl_xor_sync(F, dn, o));\n  float o4[4];\n#pragma unroll\n  for (int c = 0; c < 4; ++c) {  // comb_p\'s two halves\' folds in one lane: even splits 0, 2, 4, .. and odd 1, 3, 5, .., then even + odd\n    float fe[Q4], fo[Q4];\n#pragma unroll\n    for (int q = 0; q < Q4; ++q) {\n      fe[q] = __fmaf_rn(sc[4 * q], a[4 * q][c], __fmul_rn(sc[4 * q + 2], a[4 * q + 2][c]));\n      fo[q] = __fmaf_rn(sc[4 * q + 1], a[4 * q + 1][c], __fmul_rn(sc[4 * q + 3], a[4 * q + 3][c]));\n    }\n    float sv, so;\n    if constexpr (Q4 == 4) {\n      sv = __fadd_rn(__fadd_rn(fe[0], fe[1]), __fadd_rn(fe[2], fe[3]));\n      so = __fadd_rn(__fadd_rn(fo[0], fo[1]), __fadd_rn(fo[2], fo[3]));\n    } else {\n      sv = __fadd_rn(fe[0], fe[1]);\n      so = __fadd_rn(fo[0], fo[1]);\n    }\n    o4[c] = __fadd_rn(sv, so);\n  }\n  float o[4];\n#pragma unroll\n  for (int c = 0; c < 4; ++c) o[c] = cb_bf(__fmul_rn(cb_div(o4[c], dn), vs));  // BF16 round before the RMS statistic\n  float q = __fadd_rn(__fmaf_rn(o[0], o[0], __fmul_rn(o[1], o[1])), __fmaf_rn(o[2], o[2], __fmul_rn(o[3], o[3])));\n#pragma unroll\n  for (int k = 8; k > 0; k >>= 1) q = __fadd_rn(q, __shfl_xor_sync(F, q, k));\n  const float rs = cb_rsq(__fadd_rn(cb_div(q, 64.0f), 1e-5f));\n  if constexpr (!SGE) {\n#pragma unroll\n    for (int c = 0; c < 4; ++c) sg[c] = cb_div(1.0f, __fadd_rn(cb_ex2(__fmul_rn(g[c], __uint_as_float(0xbfb8aa3bu))), 1.0f));\n  }\n  unsigned short y[4];\n#pragma unroll\n  for (int c = 0; c < 4; ++c) asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y[c]) : "f"(__fmul_rn(__fmul_rn(rs, o[c]), sg[c])));\n  *(uint2*)(out + (int64_t)t * HQ * D + hq * D + 4 * cq) = make_uint2(y[0] | ((unsigned)y[1] << 16), y[2] | ((unsigned)y[3] << 16));\n}\n// <<< ft-attn-d1s COMB2R\n}  // namespace fa\n'
_COMB2_K = {}
_COMB2_N = [0]  # comb_p2 launches (comb2_gate.py's route count)
_comb2_prev_cuda_kernel = _cuda_kernel


def _cuda_kernel(name, smem):
    if not name.startswith("fa::comb_p2<"):
        return _comb2_prev_cuda_kernel(name, smem)
    k = _COMB2_K.get(name)
    if k is None:
        k = _COMB2_K[name] = [_scf_cc(_COMB2_SRC, name, compute_capability="90a"), 0]
    if smem > k[1]:
        k[0].set_shared_memory_config(smem)
        k[1] = smem
    return k


_comb2_prev_cuda_launch = _cuda_launch


def _cuda_launch(name, grid, block, args, smem, coop=False, pdl=False):
    if COMB2 and name.startswith("fa::comb_p<16"):  # v16 f only (judgeemu #8455: v16 f -0.448 us, v32 f no gain)
        p = [int(x) for x in name[len("fa::comb_p<"):-1].split(",")]
        ns, w = p[0], (p[1] if len(p) > 1 else 1)
        hq = grid[1] * w
        w2 = max(1, w // 2)
        assert block[0] == 32 * w and hq % (2 * w2) == 0 and int(COMB2) in (1, 2), (name, grid, block, COMB2)
        name = f"fa::comb_p2<{ns}, {w2}, {'true' if int(COMB2) == 2 else 'false'}>"
        grid, block = (grid[0], hq // (2 * w2), 1), (32 * w2, 1, 1)
        _COMB2_N[0] += 1
    return _comb2_prev_cuda_launch(name, grid, block, args, smem, coop, pdl)
# <<< ft-attn-d1s COMB2R

# ---- ft-attn-tab F16N (mk_f16n.py): attn_d's FP8 mma.sync as explicit F16 HMMA chains (arithmetic change, FP64-gated) ----
L_F16N = 8
_F16N_HELP = r"""DEV void f16n_unpack(uint32_t f, uint32_t& lo, uint32_t& hi) {  // ft-attn-tab F16N: four E4M3 -> two F16x2 (exact)
  asm("{\n.reg .b16 l, h;\nmov.b32 {l, h}, %2;\ncvt.rn.f16x2.e4m3x2 %0, l;\ncvt.rn.f16x2.e4m3x2 %1, h;\n}\n" : "=r"(lo), "=r"(hi) : "r"(f));
}
DEV uint32_t f16n_pack(float lo, float hi) {  // ft-attn-tab F16N PF16: two FP32 -> one F16x2 (lo -> low half)
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
DEV void f16n_unpack_a(const uint32_t* a, uint32_t* a16) {  // m16n8k32 e4m3 A -> two m16n8k16 f16 A fragments (B uses the same k permutation)
  uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
  f16n_unpack(a[0], l0, h0);
  f16n_unpack(a[1], l1, h1);
  f16n_unpack(a[2], l2, h2);
  f16n_unpack(a[3], l3, h3);
  a16[0] = l0, a16[1] = l1, a16[2] = h0, a16[3] = h1, a16[4] = l2, a16[5] = l3, a16[6] = h2, a16[7] = h3;
}
DEV void f16n_mma16(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {  // F16 inputs, FP32 accumulate
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void f16n_mma8(float* c, const uint32_t* a16, uint32_t b0, uint32_t b1) {  // one m16n8k32 e4m3 mma as two chained f16 k16 mmas
  uint32_t b00, b01, b10, b11;
  f16n_unpack(b0, b00, b01);
  f16n_unpack(b1, b10, b11);
  f16n_mma16(c, a16, b00, b01);
  f16n_mma16(c, a16 + 4, b10, b11);
}
DEV void f16n_mma8h(float* c, const uint32_t* a16, uint32_t b0, uint32_t b1) {  // hybrid: k16 lo into C, k16 hi on a zero accumulator in parallel, one FADD set
  uint32_t b00, b01, b10, b11;
  f16n_unpack(b0, b00, b01);
  f16n_unpack(b1, b10, b11);
  float t[4] = {0.f, 0.f, 0.f, 0.f};
  f16n_mma16(c, a16, b00, b01);
  f16n_mma16(t, a16 + 4, b10, b11);
  c[0] += t[0], c[1] += t[1], c[2] += t[2], c[3] += t[3];
}
DEV void swq_qk_skel(float (&sc)[4][4], uint64_t dk, uint64_t dq) {  // ft-attn-tab SWQ-SKEL (timing only): S^T = K Q^T, E4M3 wgmma
  // A = the K tile (64 keys x 128 B rows: head 0 at +0, head 1 at +64 B), B = the queries ([2 heads][16 rows][128 B]); per head two k32
  // steps (+32 B); descriptor start addresses count 16-B units, so +32 B = +2, +64 B = +4, Q's head 1 (16 rows x 128 B) = +128
  const uint64_t k0 = dk, k1 = dk + 2, k2 = dk + 4, k3 = dk + 6, q0 = dq, q1 = dq + 2, q2 = dq + 128, q3 = dq + 130;
  asm volatile("{\n.reg .pred pz, po;\nsetp.ne.b32 pz, %24, 0;\nsetp.eq.b32 po, %24, 0;\n"
               "wgmma.fence.sync.aligned;\n"
               "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %16, %20, pz, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%0,%1,%2,%3,%4,%5,%6,%7}, %17, %21, po, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%8,%9,%10,%11,%12,%13,%14,%15}, %18, %22, pz, 1, 1;\n"
               "wgmma.mma_async.sync.aligned.m64n16k32.f32.e4m3.e4m3 {%8,%9,%10,%11,%12,%13,%14,%15}, %19, %23, po, 1, 1;\n"
               "wgmma.commit_group.sync.aligned;\nwgmma.wait_group.sync.aligned 0;\n}\n"
               : "+f"(sc[0][0]), "+f"(sc[0][1]), "+f"(sc[0][2]), "+f"(sc[0][3]), "+f"(sc[1][0]), "+f"(sc[1][1]), "+f"(sc[1][2]), "+f"(sc[1][3]),
                 "+f"(sc[2][0]), "+f"(sc[2][1]), "+f"(sc[2][2]), "+f"(sc[2][3]), "+f"(sc[3][0]), "+f"(sc[3][1]), "+f"(sc[3][2]), "+f"(sc[3][3])
               : "l"(k0), "l"(k1), "l"(k2), "l"(k3), "l"(q0), "l"(q1), "l"(q2), "l"(q3), "r"(0)
               : "memory");
}
"""
_F16N_EDITS = [
    ("  float sc[NTOK / 8][4];\n#pragma unroll\n  for (int nt = 0; nt < NTOK / 8; ++nt) {\n",
     "  float sc[NTOK / 8][4];\n  uint32_t qa16[2][8];  // ft-attn-tab F16N: the query's A fragments as F16 (loop-invariant)\n"
     "  f16n_unpack_a(qa[0], qa16[0]);\n  f16n_unpack_a(qa[1], qa16[1]);\n#pragma unroll\n  for (int nt = 0; nt < NTOK / 8; ++nt) {\n"),
    ("    mma8(sc[nt], qa[0], b0, b1);\n    mma8(sc[nt], qa[1], b2, b3);\n",
     "    f16n_mma8(sc[nt], qa16[0], b0, b1);  // ft-attn-tab F16N\n    f16n_mma8(sc[nt], qa16[1], b2, b3);\n"),
    ("    softmax8<NTOK / 8>(sc, scale, m, l, o, pa8);\n",
     "    softmax8<NTOK / 8>(sc, scale, m, l, o, pa8);\n    uint32_t p16[8];  // ft-attn-tab F16N: P (E4M3, as before) unpacked once per tile\n    f16n_unpack_a(pa8[0], p16);\n"),
    ("      for (int x = 0; x < 4; ++x) mma8(o[4 * db + x], pa8[0], w[0][db][x], w[1][db][x]);\n",
     "      for (int x = 0; x < 4; ++x) f16n_mma8(o[4 * db + x], p16, w[0][db][x], w[1][db][x]);  // ft-attn-tab F16N\n"),
    ("    mma8(l, pa8[0], 0x38383838u, 0x38383838u);  // row sums of the same E4M3 P (B = E4M3 1.0)\n",
     "    f16n_mma16(l, p16, 0x3C003C00u, 0x3C003C00u);  // ft-attn-tab F16N: row sums, B = F16 1.0\n    f16n_mma16(l, p16 + 4, 0x3C003C00u, 0x3C003C00u);\n"),
]
_F16N_TS = "template <class C, int NTOK, bool CONVERT, int MODE>\nDEV void tile_step("
_SWQ_QK = ("  uint32_t qa16[2][8];  // ft-attn-tab F16N: the query's A fragments as F16 (loop-invariant)\n  f16n_unpack_a(qa[0], qa16[0]);\n"
           "  f16n_unpack_a(qa[1], qa16[1]);\n#pragma unroll\n  for (int nt = 0; nt < NTOK / 8; ++nt) {\n    uint32_t b0, b1, b2, b3;\n"
           "    ldsm4(su32(kt + sw128(tok0 + nt * 8 + (lane & 7), h * 4 + (lane >> 3))), b0, b1, b2, b3);\n"
           "    sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;\n    f16n_mma8(sc[nt], qa16[0], b0, b1);  // ft-attn-tab F16N\n"
           "    f16n_mma8(sc[nt], qa16[1], b2, b3);\n  }\n")
_PAD_MASK = ("      for (int e = 0; e < 4; ++e)\n        if (tok0 + nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;\n",
             "      for (int e = 0; e < 2; ++e)  // ft-attn-tab PADSKIP: rows 8-15 are padding\n        if (tok0 + nt * 8 + (lane & 3) * 2 + (e & 1) >= nv) sc[nt][e] = NEG_INF;\n")
_PAD_TILE = {  # by PF16 (True: F16N4's P packs in tile_step) / the row's path (False: softmax8 packs E4M3 P)
    True: [_PAD_MASK, ("      p16[2 * nt + 1] = f16n_pack(sc[nt][2], sc[nt][3]);\n", "      p16[2 * nt + 1] = 0u;  // ft-attn-tab PADSKIP: padding rows 8-15\n")],
    False: [_PAD_MASK]}
_PAD_COMMON = [("    r1 = fmaxf(r1, fmaxf(sc[nt][2], sc[nt][3]));\n", ""),  # padding rows never raise r1 (stays -inf: no vote, a1 = 0)
               ("    for (int e = 0; e < 4; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -(e < 2 ? mu0 : mu1)));\n",
                "    for (int e = 0; e < 2; ++e) sc[nt][e] = ex2(fmaf(sc[nt][e], scale, -mu0));  // ft-attn-tab PADSKIP: real rows only\n")]
_PAD_SM = {True: _PAD_COMMON,
           False: _PAD_COMMON + [("    pa[kc][1] = e4m3x4(sc[4 * kc][2], sc[4 * kc][3], sc[4 * kc + 1][2], sc[4 * kc + 1][3]);\n", "    pa[kc][1] = 0u;  // ft-attn-tab PADSKIP\n"),
                                 ("    pa[kc][3] = e4m3x4(sc[4 * kc + 2][2], sc[4 * kc + 2][3], sc[4 * kc + 3][2], sc[4 * kc + 3][3]);\n", "    pa[kc][3] = 0u;  // ft-attn-tab PADSKIP\n")]}
_SWQ_NEW = ("  // ft-attn-tab SWQ-SKEL (timing only): both heads' Q.K^T as E4M3 wgmma with the keys on M; scores land unpermuted\n"
            "  fence_async_smem();\n  swq_qk_skel(sc, gdesc(su32(kt), 16, 1024), gdesc(su32(vh + (C::OFF_Q - C::OFF_VH)), 16, 1024));\n")


def _f16n_src(src, mode=1, skel=False, pad=False):
    assert src.count(_F16N_TS) == 1, "F16N tile_step anchor"
    a = src.index(_F16N_TS)
    i = src.index("{", src.index("DEV void tile_step(", a)) + 1
    depth = 1
    while depth:
        depth += {"{": 1, "}": -1}.get(src[i], 0)
        i += 1
    body = src[a:i]
    for old, new in (_F16N_EDITS if mode else []):  # mode 0 (PADSKIP on the row's path): no F16N edits
        assert body.count(old) == 1, ("F16N anchor", old[:60])
        body = body.replace(old, new)
    if skel:  # SWQ-SKEL: the whole Q.K^T loop (and the query unpack) becomes the wgmma batch
        assert body.count(_SWQ_QK) == 1, "SWQ-SKEL anchor"
        body = body.replace(_SWQ_QK, _SWQ_NEW)
    if mode in (4, 5):  # PF16: P straight from the exps to F16 (no E4M3 rounding, no pack / unpack); slots as the unpack gave them
        old = "    uint32_t p16[8];  // ft-attn-tab F16N: P (E4M3, as before) unpacked once per tile\n    f16n_unpack_a(pa8[0], p16);\n"
        assert body.count(old) == 1, "PF16 anchor"
        body = body.replace(old, "    uint32_t p16[8];  // ft-attn-tab F16N PF16: P as F16 straight from the exps\n"
                            "#pragma unroll\n    for (int nt = 0; nt < 4; ++nt) {\n      p16[2 * nt] = f16n_pack(sc[nt][0], sc[nt][1]);\n      p16[2 * nt + 1] = f16n_pack(sc[nt][2], sc[nt][3]);\n    }\n")
    if mode in (3, 5):  # hybrid: every FP8 mma as f16n_mma8h; the row sums the same way
        assert body.count("f16n_mma8(") == (1 if skel else 3) and body.count("f16n_mma16(l, p16 + 4,") == 1
        body = body.replace("f16n_mma8(", "f16n_mma8h(").replace("    f16n_mma16(l, p16 + 4, 0x3C003C00u, 0x3C003C00u);\n",
            "    { float t[4] = {0.f, 0.f, 0.f, 0.f}; f16n_mma16(t, p16 + 4, 0x3C003C00u, 0x3C003C00u); l[0] += t[0], l[1] += t[1], l[2] += t[2], l[3] += t[3]; }\n")
    if pad:  # PADSKIP: tile_step's padding-row work (mask, P pack)
        for old, new in _PAD_TILE[mode in (4, 5)]:
            assert body.count(old) == 1, ("PADSKIP tile_step anchor", old[:60])
            body = body.replace(old, new)
    out = src[:a] + _F16N_HELP + body + src[i:]
    if pad:  # PADSKIP: softmax8's padding-row max and exps (and its E4M3 packs on the row's path)
        b0 = out.index("DEV void softmax8(")
        b1 = out.index("\n}\n", b0)
        sm = out[b0:b1]
        for old, new in _PAD_SM[mode in (4, 5)]:
            assert sm.count(old) == 1, ("PADSKIP softmax8 anchor", old[:60])
            sm = sm.replace(old, new)
        out = out[:b0] + sm + out[b1:]
    if mode in (4, 5):  # softmax8 no longer packs P (tile_step packs F16 itself); its pa output goes unused
        b0 = out.index("DEV void softmax8(")
        old = "#pragma unroll\n  for (int kc = 0; kc < NT8 / 4; ++kc) {\n    pa[kc][0] = e4m3x4("
        k0 = out.index(old, b0)
        k1 = out.index("\n  }\n", k0) + len("\n  }\n")
        out = out[:k0] + "  // ft-attn-tab F16N PF16: no E4M3 packs (tile_step packs P as F16)\n" + out[k1:]
    return out


_F16N_KC = {}
_f16n_prev_ck = _cuda_kernel


_F16N_D32 = "fa::attn_d<64, 3, 4, 3, 2, 17, 3, 1>"  # d32 f's instance (L_F16N 2 edits only this one)


def _cuda_kernel(name, smem):
    if not (L_F16N and name.startswith("fa::attn_d<")) or (L_F16N in (2, 4) and name != _F16N_D32):
        return _f16n_prev_ck(name, smem)
    mode = (4 if name == _F16N_D32 else 5) if L_F16N in (6, 7) else (4 if name == _F16N_D32 else 0) if L_F16N == 8 else {1: 1, 2: 1, 3: 3, 4: 4, 5: 5}[L_F16N]
    k = _F16N_KC.get((L_F16N, name))
    if k is None:
        k = _F16N_KC[(L_F16N, name)] = [_scf_cc(_f16n_src(_CUDA_SRC, mode, L_F16N == 7, L_F16N == 8), name, compute_capability="90a"), 0]
    if smem > k[1]:
        k[0].set_shared_memory_config(smem)
        k[1] = smem
    return k


# >>> claude-fullbal2-h PAGEPIPE (fullbal/pagepipe/mk_pagepipe.py): gather-address arms; twins compile under the production names from the production
# source plus these edits (F16N + rowlate first), keyed by mode; 0 = the production kernels. The modes' notes are in the generator.
PAGEPIPE = 0  # read per call: attn_d d16 f + d32 f instances
VQPIPE = 10   # read per call: attn_vq gather at the B >= 16 scored instances; 10 = row owners (S 4, v16 f: 11), #3997 on top of VQ 3: v16 f v11 -0.82 / -0.76, v32 f v10 -0.72 / -0.78 us (per-process medians)
_PP_KC = {}
_PP_LAST = [None]  # (mode, name) of the last twin resolved (the gate's route check)
_PP_HKV = [2]
_PP_D = (_SCF_NAME, _SCF_NAME16, _SCF_NAME16C1)


def _pp_rep(body, old, new):
    assert body.count(old) == 1, ("PAGEPIPE anchor", body.count(old), old[:80])
    return body.replace(old, new)


_PP_ISSUE = """  auto issue = [&](int u, int sl, int raw) {
    const uint32_t sb = ring0 + sl * C::TILE;
#pragma unroll
    for (int i = 0; i < TOK / 4; ++i) {
      const int tok = warp * TOK + i * 4 + (lane >> 3);
      uint32_t row = __shfl_sync(0xffffffffu, raw, i * 4 + (lane >> 3));
      if ((PG ? PG : page) != 1) row = row * (PG ? PG : page) + (start + u * BN + tok) % (PG ? PG : page);
      const uint64_t off = (uint64_t)row * kvrow;
      const uint32_t d = sb + sw128(tok, ch);
      const int z = u * BN + tok < n ? 16 : 0;
      cp16(d, kbase + off, z);
      cp16(d + BN * 128, vbase + off, z);
    }
    cp_arrive(full0 + sl * 8);
  };
"""
_PP_ROWLATE = """        const int cur = rows_next;  // loaded a whole tile ago
        mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
        issue(t + ST - 1, ps, cur);
        rows_next = rows(t + ST);  // box4 SCHED-FULL rowlate: the next refill's rows read after this issue
"""


def _pp_d(src, mode):
    a = src.index(_SCF_REGION[0])
    b = src.index(_SCF_REGION[1], a)
    body = src[a:b]
    if mode in (1, 2):
        if mode == 2:
            body = _pp_rep(body, "  auto rows = [&](int u) {", "  auto rows = [&](int u) -> uint64_t {")
            old = "    return (lane < TOK && j < n) ? ((kvb && j >= KHEAD) ? srow[j - KHEAD] : pt[prow + ((PG ? PG : page) == 1 ? start + j : (start + j) / (PG ? PG : page))]) : 0;"
            body = _pp_rep(body, old, old.replace("    return ", "    const uint32_t raw = ") + "\n    return (uint64_t)raw * (uint32_t)KVROW;")
            body = _pp_rep(body, "  int r0s[ST + 1];", "  uint64_t r0s[ST + 1];")
            body = _pp_rep(body, "  int rows_next = r0s[ST];", "  uint64_t rows_next = r0s[ST];")
            body = _pp_rep(body, "        const int cur = rows_next;", "        const uint64_t cur = rows_next;")
        sig, vr = ("uint64_t raw", "raw") if mode == 2 else ("int raw", "byte_raw")
        extra = "" if mode == 2 else "\n    const uint64_t byte_raw = (uint64_t)(uint32_t)raw * kvrow;"
        new = _PP_ISSUE.replace("int raw) {", sig + ") {" + extra)
        old = """      uint32_t row = __shfl_sync(0xffffffffu, raw, i * 4 + (lane >> 3));
      if ((PG ? PG : page) != 1) row = row * (PG ? PG : page) + (start + u * BN + tok) % (PG ? PG : page);
      const uint64_t off = (uint64_t)row * kvrow;
"""
        rep = f"""      // one multiply per row-owner lane, before the four row broadcasts
      const uint32_t olo = __shfl_sync(0xffffffffu, (uint32_t){vr}, i * 4 + (lane >> 3));
      const uint32_t ohi = __shfl_sync(0xffffffffu, (uint32_t)({vr} >> 32), i * 4 + (lane >> 3));
      const uint64_t off = ((uint64_t)ohi << 32) | olo;
"""
        return src[:a] + _pp_rep(body, _PP_ISSUE, _pp_rep(new, old, rep)) + src[b:]
    # modes 3-6: compile-time stride (only the PG 1 target instances compile from this text)
    if mode == 3:
        new = _PP_ISSUE.replace("(uint64_t)row * kvrow", "(uint64_t)row * 128u")
        return src[:a] + _pp_rep(body, _PP_ISSUE, new) + src[b:]
    new = """  auto issue = [&](int u, int sl, int raw) {
    const uint32_t sb = ring0 + sl * C::TILE;
    if ((u + 1) * BN <= n) {  // a full tile: every token is in the split
#pragma unroll
      for (int i = 0; i < TOK / 4; ++i) {
        const int tok = warp * TOK + i * 4 + (lane >> 3);
        const uint32_t row = __shfl_sync(0xffffffffu, raw, i * 4 + (lane >> 3));
        const uint64_t off = (uint64_t)row * 128u;
        const uint32_t d = sb + sw128(tok, ch);
        cp16(d, kbase + off, 16);
        cp16(d + BN * 128, vbase + off, 16);
      }
    } else {
#pragma unroll
      for (int i = 0; i < TOK / 4; ++i) {
        const int tok = warp * TOK + i * 4 + (lane >> 3);
        const int z = u * BN + tok < n ? 16 : 0;
        const uint32_t row = z ? __shfl_sync(0xffffffffu, raw, i * 4 + (lane >> 3)) : 0;
        const uint64_t off = (uint64_t)row * 128u;
        const uint32_t d = sb + sw128(tok, ch);
        cp16(d, kbase + off, z);
        cp16(d + BN * 128, vbase + off, z);
      }
    }
    cp_arrive(full0 + sl * 8);
  };
"""
    if mode == 6:
        new += """  auto issue_s = [&](int u, int sl) {  // a kvb CTA's tile past KHEAD: each lane loads its own row from smem
    const uint32_t sb = ring0 + sl * C::TILE;
    const int ju = u * BN - KHEAD;
    if ((u + 1) * BN <= n) {
#pragma unroll
      for (int i = 0; i < TOK / 4; ++i) {
        const int tok = warp * TOK + i * 4 + (lane >> 3);
        const uint64_t off = (uint64_t)(uint32_t)srow[ju + tok] * 128u;
        const uint32_t d = sb + sw128(tok, ch);
        cp16(d, kbase + off, 16);
        cp16(d + BN * 128, vbase + off, 16);
      }
    } else {
#pragma unroll
      for (int i = 0; i < TOK / 4; ++i) {
        const int tok = warp * TOK + i * 4 + (lane >> 3);
        const int z = u * BN + tok < n ? 16 : 0;
        const uint64_t off = (uint64_t)(uint32_t)(z ? srow[ju + tok] : 0) * 128u;
        const uint32_t d = sb + sw128(tok, ch);
        cp16(d, kbase + off, z);
        cp16(d + BN * 128, vbase + off, z);
      }
    }
    cp_arrive(full0 + sl * 8);
  };
"""
    body = _pp_rep(body, _PP_ISSUE, new)
    hot = "kvb ? srow[(t + ST) * BN + warp * TOK + lane - KHEAD] : rows(t + ST)"
    if mode == 5:
        body = _pp_rep(body, _PP_ROWLATE, _PP_ROWLATE.replace("rows_next = rows(t + ST);", f"rows_next = {hot};"))
    if mode == 6:
        body = _pp_rep(body, _PP_ROWLATE, """        const int cur = rows_next;  // loaded a whole tile ago
        mbar_wait(empty0 + ps * 8, slot == 0 ? phase ^ 1 : phase);
        if (kvb && t >= 2) {
          issue_s(t + ST - 1, ps);
        } else {
          issue(t + ST - 1, ps, cur);
          if (!kvb) rows_next = rows(t + ST);
        }
""")
    return src[:a] + body + src[b:]


_PP_VQ_OLD = """#pragma unroll 1
        for (int i0 = 0; i0 < 8; i0 += 4) {  // 4 tokens per pass: bounded live registers at the producer's budget
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int ii = i0 + i;
            const uint64_t off = (uint64_t)(uint32_t)ip[8 * ii] * kvrow;
            const int z = j0 + 8 * ii < n ? 16 : 0;
            cp16(sb + ii * 1024, kb + off, z);
            cp16(sb + BN * 128 + ii * 1024, vb + off, z);
          }
        }
"""
_PP_VQ_T = """#pragma unroll 1
        for (int i0 = 0; i0 < 8; i0 += 4) {  // 4 tokens per pass: bounded live registers at the producer's budget
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const int ii = i0 + i;
            const uint64_t off = (uint64_t)(uint32_t)ip[8 * ii] * 128u;
ZLINE
            cp16(sb + ii * 1024, kb + off, ZV);
            cp16(sb + BN * 128 + ii * 1024, vb + off, ZV);
          }
        }
"""


def _pp_vq(src, mode):
    a = src.index("__global__ void __launch_bounds__(384, 2) attn_vq(ATTN_ARGS) {")
    b = src.index("\n}\n", a)
    body = src[a:b]
    slow = _PP_VQ_T.replace("ZLINE", "            const int z = j0 + 8 * ii < n ? 16 : 0;").replace("ZV", "z")
    if mode == 1:
        new = slow
    elif mode == 2:
        fast = _PP_VQ_T.replace("ZLINE\n", "").replace("ZV", "16")
        new = "        if ((u + 1) * BN <= n) {  // a full tile: every token is in the split\n" + fast + "        } else {\n" + slow + "        }\n"
    else:
        addr = "cp16(sb + ii * 1024, kb + (uint64_t)rw[ii] * 128u, 16);\n            cp16(sb + BN * 128 + ii * 1024, vb + (uint64_t)rw[ii] * 128u, 16);"
        new = ("        if ((u + 1) * BN <= n) {  // a full tile: the 8 rows load first (no LDS between LDGSTS: ptxas FILLER-RULE)\n"
               "          uint32_t rw[8];\n#pragma unroll\n          for (int ii = 0; ii < 8; ++ii) rw[ii] = (uint32_t)ip[8 * ii];\n"
               "#pragma unroll\n          for (int ii = 0; ii < 8; ++ii) {\n            " + addr + "\n          }\n"
               "        } else {\n" + slow + "        }\n")
    return src[:a] + _pp_rep(body, _PP_VQ_OLD, new) + src[b:]


_pp_prev_ck = _cuda_kernel
_pp_prev_launch = _cuda_launch


def _cuda_kernel(name, smem):
    h2 = _PP_HKV[0] == 2
    if name in _PP_D and PAGEPIPE and (h2 or PAGEPIPE < 3):
        key = (int(PAGEPIPE), name)
    elif VQPIPE and h2 and name.startswith("fa::attn_vq<") and name.endswith(", 1, 1>"):  # FL 1 + L3 1: the B >= 16 instances
        key = (100 + (11 if VQPIPE == 10 and name.startswith("fa::attn_vq<4,") else int(VQPIPE)), name)
    else:
        _PP_LAST[0] = (0, name)
        return _pp_prev_ck(name, smem)
    _PP_LAST[0] = key
    k = _PP_KC.get(key)
    if k is None:
        if key[0] < 100:  # as L_F16N 8's hook + _scf_cc on these names, then the edit
            src = _pp_d(_scf_src(_f16n_src(_CUDA_SRC, 4 if name == _F16N_D32 else 0, False, True)), key[0])
        else:
            src = _pp_vq(_CUDA_SRC, key[0] - 100)
        k = _PP_KC[key] = [torch.cuda._compile_kernel(src, name, "90a", None, None), 0]
    if smem > k[1]:
        k[0].set_shared_memory_config(smem)
        k[1] = smem
    return k


def _cuda_launch(name, grid, block, args, smem, coop=False, pdl=False):
    if name.startswith(("fa::attn_d<", "fa::attn_vq<")):
        _PP_HKV[0] = args[14]  # ATTN_ARGS: HKV
    return _pp_prev_launch(name, grid, block, args, smem, coop, pdl)
# <<< claude-fullbal2-h PAGEPIPE

# SCOUT2 VQ row-owner arms: VQPIPE 3/10/11
_VQOWN_START = '__global__ void __launch_bounds__(384, 2) attn_vq(ATTN_ARGS) {'
_VQOWN_ROWS = '''          uint32_t rw[8];
#pragma unroll
          for (int ii = 0; ii < 8; ++ii) rw[ii] = (uint32_t)ip[8 * ii];'''
_VQOWN_ADDR = '''cp16(sb + ii * 1024, kb + (uint64_t)rw[ii] * 128u, 16);
            cp16(sb + BN * 128 + ii * 1024, vb + (uint64_t)rw[ii] * 128u, 16);'''


def _vqown_rep(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:100])
    return s.replace(old, new)


def _vqown_patch_cuda(src, mode):
    """Apply AFTER _pp_vq(src,3). 0=VQ3, 1=row32, 2=byte64; full tiles only."""
    assert mode in (0, 1, 2)
    if mode == 0:
        return src
    a = src.index(_VQOWN_START)
    b = src.index('\n}\n', a)
    body = src[a:b]
    owner = '''          // same tile, AFTER the empty wait; one unique row per lane
          const uint32_t own_row = (uint32_t)idx[u * BN - roff +
              (ptid >> 5) * 4 + (lane & 3) + (lane >> 2) * 8];'''
    if mode == 1:
        owner += '''
          uint32_t rw[8];
#pragma unroll
          for (int ii = 0; ii < 8; ++ii)
            rw[ii] = __shfl_sync(0xffffffffu, own_row, ii * 4 + (tw & 3));'''
        body = _vqown_rep(body, _VQOWN_ROWS, owner)
    else:
        owner += '''
          const uint64_t own_off = (uint64_t)own_row * 128u;
          uint64_t offsets[8];
#pragma unroll
          for (int ii = 0; ii < 8; ++ii) {
            const int from = ii * 4 + (tw & 3);
            const uint32_t lo = __shfl_sync(0xffffffffu, (uint32_t)own_off, from);
            const uint32_t hi = __shfl_sync(0xffffffffu, (uint32_t)(own_off >> 32), from);
            offsets[ii] = ((uint64_t)hi << 32) | lo;
          }'''
        body = _vqown_rep(body, _VQOWN_ROWS, owner)
        body = _vqown_rep(body, _VQOWN_ADDR, _VQOWN_ADDR.replace('(uint64_t)rw[ii] * 128u', 'offsets[ii]'))
    return src[:a] + body + src[b:]


_vqown_original_pp_vq = _pp_vq
def _pp_vq(src, mode):
    if mode in (10, 11):
        return _vqown_patch_cuda(_vqown_original_pp_vq(src, 3), mode - 9)
    return _vqown_original_pp_vq(src, mode)

# >>> claude-attnb1-h SWLOT (claude_attnb1/swlot/mk_swlot.py): swdf / swv ptxas option twins at the scored sliding batches (0 = production)
SWOPT = 4  # claude-attnb1-h SWLOT2 FROZEN (exp #11674, Modal #4071): swdf at --register-usage-level=6 (d32 s -0.054 / -0.053, d16 s -0.062 / -0.046 us); 0 = production
_SWOPT_NAMES = ('swa::swdf<6, 11, 32, 1, 1>', 'swa::swdf<8, 8, 32, 0, 1>')  # SWLOT2 FROZEN: swv stays production (r6 +0.06..+0.17 us at v16 s / v32 s)
_SWOPT_ARMS = {1: ["--ptxas-options=--register-usage-level=0"], 2: ["--ptxas-options=--register-usage-level=2"],
               3: ["--ptxas-options=--register-usage-level=4"], 4: ["--ptxas-options=--register-usage-level=6"],
               5: ["--ptxas-options=--register-usage-level=8"], 6: ["--ptxas-options=--register-usage-level=10"],
               7: ["--ptxas-options=-O2"], 8: ["--ptxas-options=--allow-expensive-optimizations=false"],
               9: ["--ptxas-options=-O1"]}
_SWOPT_K = {}
_SWOPT_FIRED = {}
_swopt_prev_sw_kernel = _sw_kernel


def _swopt_src(name):
    sch = name == _SCH_NAME
    src = _SWF_SRC if name.startswith('swa::swdf<') else (_SCH_SRC if sch else _SW_SRC)
    return src, list((_SCH_OPTS or []) if sch else [])


def _sw_kernel(name, smem, threads):
    k_ = int(SWOPT)
    if not k_ or name not in _SWOPT_NAMES:
        return _swopt_prev_sw_kernel(name, smem, threads)
    k = _SWOPT_K.get((name, k_))
    if k is None:
        src, opts = _swopt_src(name)
        fn = _scf_cc(src, name, compute_capability="90a", nvcc_options=opts + list(_SWOPT_ARMS[k_]))
        fn.set_shared_memory_config(smem)
        lib = torch.cuda._utils._get_gpu_runtime_library()
        per_sm = ctypes.c_int(0)
        lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(per_sm), fn.func, threads, smem)
        k = _SWOPT_K[(name, k_)] = (fn, per_sm.value * torch.cuda.get_device_properties().multi_processor_count)
    _SWOPT_FIRED[k_] = _SWOPT_FIRED.get(k_, 0) + 1
    return k
# <<< claude-attnb1-h SWLOT


# >>> claude-f16qk-h F16QK (claude_f16qk/mk_f16qk.py): attn_vq's B >= 16 instances with FP16 Q.K^T accumulation (0 = production)
F16QK = 1  # merge form (row 6b1832ea, mk_on.py edits: 1 at both); read per call: 1 = FP16 Q.K^T + f16x2 softmax front, 2 = 1 + VQROT rotation, 3 = 2 unconditional, 4 = runtime-slot rotation; 0 = production
_F16QK_K = {}
_F16QK_ONLY = ("fa::attn_vq<4,", "fa::attn_vq<5,")  # the instances this merge form fires at
_F16QK_FIRED = [0]
_f16qk_prev_ck = _cuda_kernel


def _cuda_kernel(name, smem):
    md = int(F16QK)
    if not md or not VQPIPE or _PP_HKV[0] != 2 or not (name.startswith(_F16QK_ONLY) and name.endswith(", 1, 1>")):
        return _f16qk_prev_ck(name, smem)
    key = (md, name)
    k = _F16QK_K.get(key)
    if k is None:  # the VQPIPE chain's source for this name, with the mode defined in front
        pp = 11 if VQPIPE == 10 and name.startswith("fa::attn_vq<4,") else int(VQPIPE)
        src = f"#define F16QK_MODE {md}\n" + _pp_vq(_CUDA_SRC, pp)
        k = _F16QK_K[key] = [torch.cuda._compile_kernel(src, name, "90a", None, None), 0]
    if smem > k[1]:
        k[0].set_shared_memory_config(smem)
        k[1] = smem
    _F16QK_FIRED[0] += 1
    return k
# <<< claude-f16qk-h F16QK
