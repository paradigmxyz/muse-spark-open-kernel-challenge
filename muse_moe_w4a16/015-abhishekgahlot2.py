# claude-projtab-h 11-05 MOE-TAB-PORT pred16+m0099+dgc+sl on moe_g256_66dfd758.py (okc/muse_moe_w4a16/claude_projtab/mk_moe.py)
# claude-moefix-h MOEFIX-HP16 (okc/muse_moe_w4a16/claude_moefix/mk_fix.py, 11-04) = moe_farmall3epi3_a2c9a2d6.py with HP16's moe_gwuhpc rename fenced to m < P4S_MIN (129) tokens: nearby bs 320+ ran it outside its window (wrong rows 384-512, hang 400 skewed / 640, #12840)
# claude-ssq2-h MOE-BUNDLE4 (mk_b4.py) = b78b61ad V32-SSQ-OWNER + PAD-ASYNC-DN v16 (9edda510) + SSQ-D16 (M_SSQD 3, #3930) + H6-PREALIGN DN (M_HPA 2, #3935)
# claude-dbldg-h V32-SSQ-OWNER M_SSQ = 1 pinned on moe_ssq_c99809fc.py = MoE 0ee22088 + owner sumsq reduction in the v32 down, v16 down and K-half tails (#3920: v32 -0.99 / -1.07, v16 -1.15 / -1.10 us, d32 flat)
# claude-outside-h PAD-ASYNC-DN pinned on moe_pad_30114486.py: v16 down late form only; parent b78b61ad
# claude-moed32-h M2FULL (okc/muse_moe_w4a16/claude_moed32/m2ca): = M2V1PDCA 751c1232 + CB16's CRUMB-D1 block; M2V1PDCA = M2V1PCA 7f95581a + CB16's D32-DOWN-STREAM + PW2-D16 blocks; M2V1PCA = M2V1CA 11b1f1d5 + m3's PMAJ-D32 block; MoE row m2 241acdea + V1-AS-D16 (ft-prefill-rul0 mk_v1d16.py arm c16's 4 host edits that
# exist in m2: v1 = 8 tokens on the 9-16-token path) + L1X-CA-G2 (x / inter via L1 where template G == 2: d16 / d32 / v1)
# ft-moe-skew HP16 v2 (okc/muse_moe_w4a16/ft_moe_skew/hp16/mk_hp16.py on moe_k128 f4e77015, M_HP16 1): v16's 2-unit runs as two half items per
# column tile at moe_gwupc's 5 CTAs/SM (moe_gwuhpc), the run's W13 decoded once; inter bitwise the bank's. v16 -0.71 / -0.55 us (pooled N 16, #6469)
# ft-moe-perwave PWPC (mk_pw.py) = MoE b0db32a9 + the per-call wave organization of the d1 gate/up behind M_PW (0 = b0db32a9's launches)
# arch2 GWS-PEEK (mk_gwspk.py) on MoE v30b b99536ff: switch M_GWSPK (0 = v30b)
# fresh-moe CRUMB29 frozen ON form (mk_crumb_freeze.py): M_CRUMB default 7
# fresh-moe CRUMB29 (mk_crumb.py) on MoE v29 f3557483: switch M_CRUMB (0 = v29)
# MoE v29 (arch2 mk_v29.py, team-lead 10:1x) = v28 0169d6b4 + XWYR-FIX fs on (M_XWYR 1, #5017) + UR-FIX on (M_URFIX 1)
# arch2 XWYR fix fs (mk_xwyr2.py) on moe_xwyr_57c504df: M_XWYR 1's UNR 2 loop only
# fresh-moe XWYR (mk_xwyr.py) on MoE v28 0169d6b4: switch M_XWYR (0 = v28)
# fresh-moe LOCAL-PERM ON (mk_lperm.py, M_LPERM default 1) on MoE v27 6b5fa7aa: fast-lane candidate, exp #4903 / Modal #434
# MoE v27 (hd-moe mk_stack27.py) = v26 6d9bdfa1 + web-moe H6-SK16 on (M_H6SK 1; mk_h6sk.py's EDITS)
# MoE v26 (hd-moe) = v25 2db89d37 + X1-GU on (M_D1X1 3: the d1 down and gate/up on their one live row)
# MoE v25 (hd-moe) = v24 edb858e5 + D1-X1 + RED32 on (M_D1X1 1; the d1x1g.patch edit set of mk_d1x1.py + mk_d1x1g.py)
# MoE v24 (hd-moe mk_stack24.py) = v23 85944ee5 + EVF-PAIR on (#4641)
# hd-moe EVF-PAIR (mk_evfp.py) on MoE v23 85944ee5: EVF's evict_first for sole-reader pair items, switch M_EVFP (0 = v23)
# moe-mech mk_pbdv32 arm all (PBD-V32 on MoE v21 + LFB 1630d4c7: PBDV in the v32 kernels only)
# MoE v21 + LFB (logged) = v21 f13d0837 + a PDL retry in _launch that prints MOE_LFB_FALLBACK to stderr when it fires (mk_v21lfb.py)
# MoE stack v21 = v20 dc187006 + copy-stable SK16 / SKG-CODEC lookup (planes in the state; STATECOPY.md L3549; host only) (mk_stack21.py)
# MoE stack v20 = v19 783c747b + DN-MP v5 (v32 down pair items, M_DNMP 2, #3723) + GWMIN (GW_MIN = GU_WG_MIN = 65, #3629) (mk_stack20.py)
# MoE stack v19 = v17 8081f2d4 + FHEAD (one head grid moe_head for moe_xperm + moe_prep2 at 100-512 tokens, M_FHEAD 1, #3516) (mk_stack19.py)
# moescale MoE stack v17 = v16 2e4213b9 + SK16 (SKG-CODEC on G 2 moe_gemm launches, M_SKGC 2, row 74b) (mk_stack17.py)
# moescale mk_skgc: SKG-CODEC (row 74) = MoE accum v16 2e4213b9 + host switch M_SKGC (default 0 = v16)
# web-attn mk_skpc: SKPC (MoE row 68, 6-bit scale codes) = MoE accum 74fa9d9e + host switch M_SKPC (0 = the parent)
# web-moe mk_v12: MoE stack v12 = v11 71c1f334 + MPT11 (MULTIPAIR-TAB #2666) with M_P4S 0, M_GWU4 1, M_PAIR 2 as defaults
# web-moe mk_mpt11 (MULTIPAIR-TAB on v11 71c1f334: ON = M_P4S 0, M_GWU4 1, M_PAIR 2 -> moe-mech's MULTIPAIR moe_gwu4; fresh-moe's mk_mptab)
# fresh-layer mk_v11: MoE stack v11 candidate = v10 3c0f0db6 + KD2S-D32 (M_KD2S 12) + TVEC-v16 (M_TVEC16 1), module 2's device edits
# fresh-layer mk_v10d8v1: MoE stack v10 candidate = v9 b1c6f506 + D8-V1 (M_NMV1D8 = 1)
# fresh-layer mk_v9fpf: MoE stack v9 candidate = v8f 2cf68921 + FPF (mk_fpf.py e9575eab, M_FPF = True)
# moe-mech mk_v8f: MoE v8 c1e78ff7 + box1's K1 __ldcg fix (gw_item CG flag, set only by moe_gwp; L9547)
# moescale MoE stack v8 = v6 bdf7e240 + PAIR4-S (moe-mech moe_pair4s_f0fd883b, M_P4S 1 at 129-319 tokens) (mk_stack8.py)
# moe-mech mk_pair4s (PAIR4-S on PAIR4-7 5a49de8c / v6 bdf7e240: K1 moe_gwp 1/SM + v6's moe_gwu 4/SM, moe_prep2s split, M_P4S)
# moe-mech mk_pair4 (PAIR4-L on v6 bdf7e240: moe_gwu4 with pair items at 4 CTAs/SM, M_GWU4 / M_PAIR)
# moescale MoE stack v6 = v5 225c077b + DUNR (mk_stack6.py)
# web-latency mk_dunr (DUNR: the d1 GUF down's K loop unrolled, switch M_DUNR) on the MoE stack v5 225c077b
# moescale MoE stack v5 = v4 b708fd26 + XPF16 (M_XPF16 1) + KSV (M_KSV 1) (mk_stack5.py)
# moescale mk_ksv (vector-major K-half partials, switch M_KSV) on the MoE stack v4 b708fd26
# box3 mk_xpf16 (XPF16: XPF_GU at 9-64 tokens, M_XPF16) on the MoE accum b708fd26
# moescale MoE stack v4 = b580db4b + KD2 RHX (M_KD2 7, mk_stack4.py)
# moescale mk_kd2l (box3 KD2 R / H / X / P as switch M_KD2) on the MoE accum b580db4b
# moescale mk_stack3a16: moe_accum 57082a7b + box3 A16S (ALU16 gate/up at 17..64 tokens), M_A16 = 2
# moescale mk_gws (box3 GW-STRIDE as switch M_GWS) on the MoE accum facb91f7
# moescale mk_moestack2: MoE stack v2 = 1c47fcd4 + SMALLCAP v1 (M_SCAPV1 = 1)
# box3 mk_scapv1 (M_SCAPV1: SMALLCAP's v1 part) on the MoE accum 1c47fcd4
# moescale mk_moestack: a7125ee1 + DEC8 bit 4 + DEC8 arm-2 d16 / d32 + V1t (MoE stack for the §5 qualification)
# okc: problem=muse_moe_w4a16
"""(box9 guf10: GUF at 2-8 tokens, items routed up front) (box9 guf9: GUF items without CTA barriers) (box1 ef: early per-stage proxy fence under the MMAs) Routed NVFP4 experts on H200: a fresh grouped W4A16 path (CUDA via NVRTC, no SGLang kernels).
v17gu3c_nhsd (box 1, lab) = v17gu3c_nhw e70699c4 with the cheaper decode also in moe_gemm's down GEMM (claude_b1/mk_nhs.py).
v17gu3c_nhw (box 1) = v17gu3c_nh with the warpgroup gate/up and down from 100 tokens (was 240).
v17gu3c_nh (box 1) = v17gu3c fafd43aa with the 7-ALU + 2-IMAD FP4 decode in moe_gb / moe_gwu / moe_gw only, on
their weight copy (b13 / b2) packed with _BITS_N (claude_b1/mk_nh.py); moe_gemm unchanged.
v17gu3c (Claude proj-mid agent) = v17r_dsplit6 dba7838f + the gate/up GEMM on warpgroup MMAs (moe_gwu) from GU_WG_MIN
tokens, on hidden states permuted by moe_xperm, which kernel_fn launches first (moe_prep overlaps it).
v17r (Claude proj-mid agent) = v17p 60d517c4 + early first items: at 1-64 tokens each gate/up CTA derives its first
work unit from topk_ids itself (moe_prep's rules, experts of one unit) and issues that item's weights and x while
moe_prep runs; after its griddep_wait it maps its rows to moe_prep's positions (pos), so moe_prep is unchanged.
Only through kernel_fn. Also: the moe_gb gate/up grid cap is 5 CTAs/SM (was 4), and moe_gemm launches assert a
validated (G, K split) path.
v17p (Claude proj-mid agent) = v14gb fc8853cc + DN_PRE + L2::evict_first on the 1-64-token GEMMs' streamed weights.
DN_PRE = a down CTA loads
nunits, its unit row and its unit counter (acquire) at entry in parallel instead of in series; DN_RED_ALIAS = the down
GEMM's K-split reduction buffer reuses the ring (one extra barrier), so its CTAs need 36 KB and 5 fit per SM. Same
kernels, rounding points and outputs otherwise.

prepare() repacks each local expert's NVFP4 data losslessly: codes so one 16-byte load gives a lane its
mma.m16n8k16 A fragments for four k16 blocks (bits permuted so 8 values decode in 9 integer ops), E4M3 scales
so a lane's 4 scale bytes for one 64-wide K step sit together. kernel_fn runs four launches, each after the
first as a programmatic dependent (PDL) of the one before:
  1. moe_prep: routes -> per-expert positions and work units of up to 8*G tokens of one expert (largest first).
  2. moe_gemm<1>: gate+up GEMM; codes decoded in registers (E2M1 bits placed into a BF16 = code * 2^-126, times
     the E4M3 scale * 2^119), BF16 mma with FP32 accumulation, SiLU(gate)*up -> BF16 intermediate; each CTA tile
     done bumps its unit's counter.
  3. moe_gemm<2>: down GEMM, started early (PDL); each item prefetches its first weights, waits for its own unit's
     counter, then -> y in BF16 and each pair's sum of z^2, z = y * BF16(1 + w) in FP32 (atomics).
  4. moe_final: out[t] = sum over the token's local slots of weight * z * rsqrt(mean z^2 + 1e-8) -> BF16.
Weights stay NVFP4 (codes, E4M3 scales, FP32 global scale). BF16 where SGLang has BF16: gate and up before SiLU,
the SiLU*up intermediate, y, and the norm weight 1 + w; accumulation and norm math in FP32.

Batches of GB_MIN..GB_MAX - 1 tokens (the 8-token verify of 16/32 requests, 128/256 tokens) run v10's 32-token-unit
GEMM as moe_gb on a second copy of the weights laid out so a CTA's step is one contiguous 4608-B chunk, with the down
GEMM launched one CTA per possible item (the hardware hands each freed slot to the next item). From GW_MIN tokens the
down GEMM is moe_gw: the same items, but warpgroup MMAs (wgmma, sm_90a) on the decoded fragments, which hide under other
CTAs' decode better than mma.sync; the gate/up GEMM then writes the intermediate in the fragments' K order. GB_SC picks
their scale conversion (2: two rows per register with the multiply on the FMA pipe, as the small-batch path). Same
rounding points everywhere. Batches up to 64 and from 512 tokens run exactly v11's kernels.
"""
import ctypes
from typing import TypedDict

import torch

KD = 4096          # D_HIDDEN == D_EXPERT
N_LOCAL = 32       # experts on this GPU (ep8)


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int
    d_hidden: int
    d_expert: int
    n_experts: int
    local_start: int
    local_count: int
    top_k: int
    sharding: str


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8]
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


_SRC = r"""
typedef unsigned int u32;
typedef unsigned short u16;
#define KD 4096
#define NSTEP 64
#define LDX 72
#ifndef DN_PRE
#define DN_PRE 1
#endif
#ifndef DN_MINB
#define DN_MINB 1
#endif
#ifndef DN_RED_ALIAS
#define DN_RED_ALIAS 0
#endif
#define DN_SPLIT_L 6  // box 8 lab: split the last units' down items
#define DN_SPLIT_ST ST  // their ring depth
#define GUF_RMAX 16  // box 9 guf10: GUF gate/up items per CTA routed up front (= host GUF_RMAX)
#define R2_BASE 64     // box 3 D1_R2MAP: per-SM rank counters done[64 + smid] (moe_final_d1 re-arms them)
#define R2_SMS 124     // box 3 D1_R2MAP: SMs 0-123 own round-2+ items; the top 8 SM ids (the measured slow set) none
#define R2_NSM_DEV 132 // box 3 D1_R2ORPH: the per-SM count array's size (= host R2_NSM)
#define R2_SLOTS 496   // box 3 D1_R2MAP: R2_SMS x 4 ranks
#define R2_PC 196      // box 3 D1_R2ORPH: producer tickets
#define R2_TC 197      // box 3 D1_R2ORPH: taker tickets
#define R2_OR 198      // box 3 D1_R2ORPH: 32 orphan slots done[198, 230)
#define RK5_N 5        // ft-moe-perwave RANK5: CTA slots per SM of the one-token GUF gate/up (grid RK5_N x 132)
#define RK_BASE 256    // ft-moe-perwave PWPC-R2O: per-SM rank counters done[256, 388) (r2o keeps done[64, 230))

__device__ __forceinline__ void cp16(u32 dst, const void* src, int nbytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
typedef unsigned long long u64p;
__device__ __forceinline__ void cp16h(u32 dst, const void* src, u64p pol) {  // 16 B with an L2 eviction-priority policy
  asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, 16, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
__device__ __forceinline__ void cp4h(u32 dst, const void* src, u64p pol) {
  asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, 4, %2;\n" :: "r"(dst), "l"(src), "l"(pol) : "memory");
}
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }


#define MOE_EPI 3  // gate/up epilogue variant (claude_bm7/mk_moe_epi.py); team-lead 11-04: 3 = one-MUFU tanh SiLU (judge check passed on 05e2320d, ecc5ce5f)
#ifndef MOE_EPI
#define MOE_EPI 0
#endif
// SiLU of a BF16-rounded gate (MOE_EPI: 0 IEEE division, 1 / 4 __fdividef, 2 / 3 0.5 g (1 + tanh(0.5 g)), one MUFU)
__device__ __forceinline__ float silu_e(float g) {
#if MOE_EPI == 1 || MOE_EPI == 4
  return __fdividef(g, 1.0f + __expf(-g));
#elif MOE_EPI == 2 || MOE_EPI == 3
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * g));
  return 0.5f * g * (1.0f + t);
#else
  return g / (1.0f + __expf(-g));
#endif
}
// one thread's publish after a CTA barrier: the barrier orders the CTA's stores before it (cumulative release)
__device__ __forceinline__ void publish_e(int* c) {
#if MOE_EPI >= 3
  asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(c) : "memory");
#else
  __threadfence();
  atomicAdd(c, 1);
#endif
}
// programmatic dependent launch: wait for the previous grid's results / let the next grid start early
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
__device__ __forceinline__ u32 bmul(u32 a, u32 b) {
  u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d;
}
__device__ __forceinline__ u32 rotr(u32 q, int n) { return __funnelshift_r(q, q, n); }
// one repacked word (8 E2M1 codes, see _BITS) -> the four bf16x2 A-fragment registers of one m16n8k16 block:
// each pair lands as code * 2^-126 (E2M1 bits placed at BF16 bits 15, 8:6), times the scale carrying 2^119.
__device__ __forceinline__ void dec(u32 q, u32 s0, u32 s1, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmul(rotr(q, 2) & 0x81C081C0u, s0);
  p1 = bmul(rotr(q, 6) & 0x81C081C0u, s1);
  p2 = bmul(rotr(q, 12) & 0x81C081C0u, s0);
  p3 = bmul((q & 0x80C080C0u) | (rotr(q, 8) & 0x01000100u), s1);
}
// same, with the two rows' scales packed in one register (row r0 in the low half, r0 + 8 in the high half): each
// multiply broadcasts its row's half, which ptxas folds into HMUL2's .H0_H0 / .H1_H1 operand select
__device__ __forceinline__ u32 bmulh(u32 a, u32 s, bool hi) {
  u32 b;
  if (hi) asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {h, h}; }" : "=r"(b) : "r"(s));
  else asm("{ .reg .b16 l, h; mov.b32 {l, h}, %1; mov.b32 %0, {l, l}; }" : "=r"(b) : "r"(s));
  return bmul(a, b);
}
__device__ __forceinline__ void dec2(u32 q, u32 s, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmulh(rotr(q, 2) & 0x81C081C0u, s, false);
  p1 = bmulh(rotr(q, 6) & 0x81C081C0u, s, true);
  p2 = bmulh(rotr(q, 12) & 0x81C081C0u, s, false);
  p3 = bmulh((q & 0x80C080C0u) | (rotr(q, 8) & 0x01000100u), s, true);
}
// 65-511 tokens (moe_gb / moe_gwu / moe_gw, weight copy b13 / b2 packed with _BITS_N): (a0, a1) in place; (a2, a3)
// 4 bits low, placed by q * k16 (a run-time 16: an IMAD on the FMA pipe, not an ALU shift); (a4, a5) 2 bits high
// (rotate) except the mantissa bits, 6 low (q * k64, a run-time 64); (a6, a7) 6 bits high (rotate). 7 ALU + 2 IMAD
// per word instead of 9 ALU.
__device__ __forceinline__ void decn(u32 q, u32 s0, u32 s1, u32 k16, u32 k64, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmul(q & 0x81C081C0u, s0);
  p1 = bmul((q * k16) & 0x81C081C0u, s1);
  p2 = bmul(((q * k64) & 0x00400040u) | (rotr(q, 2) & 0x81808180u), s0);
  p3 = bmul(rotr(q, 6) & 0x81C081C0u, s1);
}
__device__ __forceinline__ void dec2n(u32 q, u32 s, u32 k16, u32 k64, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmulh(q & 0x81C081C0u, s, false);
  p1 = bmulh((q * k16) & 0x81C081C0u, s, true);
  p2 = bmulh(((q * k64) & 0x00400040u) | (rotr(q, 2) & 0x81808180u), s, false);
  p3 = bmulh(rotr(q, 6) & 0x81C081C0u, s, true);
}
// box3 DEC8 (layout _BITS_N8): dec2n's registers from 5 LOP3 + 2 SHF + 1 IMAD; the masked multiply by kc = 4228 places the
// three shifted copies of q & 0x001B001B without carries (check_layout.py). dec8: bmulh form; dec8s: bmul form (decn's paths)
__device__ __forceinline__ void dec8(u32 q, u32 s, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmulh(q & 0x81C081C0u, s, false);
  p1 = bmulh(rotr(q, 22) & 0x81C081C0u, s, true);
  p2 = bmulh(((q & 0x001B001Bu) * kc) & 0x81C081C0u, s, false);
  p3 = bmulh(rotr(q, 19) & 0x81C081C0u, s, true);
}
__device__ __forceinline__ void dec8s(u32 q, u32 s0, u32 s1, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {
  p0 = bmul(q & 0x81C081C0u, s0);
  p1 = bmul(rotr(q, 22) & 0x81C081C0u, s1);
  p2 = bmul(((q & 0x001B001Bu) * kc) & 0x81C081C0u, s0);
  p3 = bmul(rotr(q, 19) & 0x81C081C0u, s1);
}
// box3 ALU16 (box5 REPORT.md / check_alu16.py; layout _A16): two repacked words -> the 8 bf16x2 A registers of two m16n8k16
// blocks (r[0..3] = block j, r[4..7] = block j + 1, as dec2 makes them) in 6 SHF + 9 LOP3 + 1 PRMT, no IMAD (dec2: 9 ALU per word)
__device__ __forceinline__ void alu16(u32 q0, u32 q1, u32 (&r)[8]) {
  const u32 y = __funnelshift_l(q0, q0, 18);
  r[0] = q0 & 0x81C081C0u;
  r[1] = __funnelshift_l(q0, q0, 28) & 0x81C081C0u;
  r[2] = __funnelshift_l(q0, q0, 6) & 0x81C081C0u;
  r[3] = __funnelshift_l(q1, q1, 6) & 0x81C081C0u;
  r[4] = __funnelshift_l(q1, q1, 2) & 0x81C081C0u;
  r[5] = __funnelshift_l(q1, q1, 28) & 0x81C081C0u;
  r[6] = (q1 & 0x01800180u) | (y & 0x80408040u);
  r[7] = __byte_perm(y, q1, 0x2705) & 0x81C081C0u;
}
__device__ __forceinline__ void a16h(u32 q0, u32 q1, u32 s, u32* p, u32* n) {  // dec2's bmulh form (rows r0 / r0 + 8 in one scale)
  u32 r[8];
  alu16(q0, q1, r);
  p[0] = bmulh(r[0], s, false); p[1] = bmulh(r[1], s, true); p[2] = bmulh(r[2], s, false); p[3] = bmulh(r[3], s, true);
  n[0] = bmulh(r[4], s, false); n[1] = bmulh(r[5], s, true); n[2] = bmulh(r[6], s, false); n[3] = bmulh(r[7], s, true);
}
__device__ __forceinline__ void a16s(u32 q0, u32 q1, u32 s0, u32 s1, u32* p, u32* n) {  // dec's bmul form (two scales)
  u32 r[8];
  alu16(q0, q1, r);
  p[0] = bmul(r[0], s0); p[1] = bmul(r[1], s1); p[2] = bmul(r[2], s0); p[3] = bmul(r[3], s1);
  n[0] = bmul(r[4], s0); n[1] = bmul(r[5], s1); n[2] = bmul(r[6], s0); n[3] = bmul(r[7], s1);
}
__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// two E4M3 scales (low 16 bits of v: row r0, row r0+8) -> bf16x2 (s, s) each, times 2^119 (exact)
__device__ __forceinline__ void scale2(u32 v, u32& s0, u32& s1) {
  u32 h;
  asm("{ .reg .b16 t; cvt.u16.u32 t, %1; cvt.rn.f16x2.e4m3x2 %0, t; }" : "=r"(h) : "r"(v));
  float f0, f1;
  asm("{ .reg .b16 lo, hi; mov.b32 {lo, hi}, %2; cvt.f32.f16 %0, lo; cvt.f32.f16 %1, hi; }" : "=f"(f0), "=f"(f1) : "r"(h));
  f0 *= 6.646139978924579e35f;
  f1 *= 6.646139978924579e35f;
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(s0) : "f"(f0));
  asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(s1) : "f"(f1));
}
// four E4M3 scale bytes (all positive normals) -> bf16x2 (s, s) * 2^119 each, exact: bf16 bits of an E4M3 normal b
// times 2^119 are ((b & 0x7F) << 4) + (239 << 7); prmt duplicates byte i into both halves, imad shifts and biases
__device__ __forceinline__ void scale4_fast(u32 v, u32& a0, u32& a1, u32& b0, u32& b1) {
  a0 = __byte_perm(v, 0, 0x4040) * 16u + 0x77807780u;
  a1 = __byte_perm(v, 0, 0x4141) * 16u + 0x77807780u;
  b0 = __byte_perm(v, 0, 0x4242) * 16u + 0x77807780u;
  b1 = __byte_perm(v, 0, 0x4343) * 16u + 0x77807780u;
}
// small batches: the same conversion two scales per register, (b0, b1) -> bf16 (s0 | s1 << 16) * 2^119 per tile
// (rows r0, r0 + 8; dec2 broadcasts the row's half). k16 must be 16 but unknown to ptxas (a runtime value), so the
// multiply-add stays an IMAD on the FMA pipe instead of becoming a shift-add on the ALU pipe, which bounds the decode.
__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {
  sa = __byte_perm(v, 0, 0x4140) * k16 + 0x77807780u;
  sb = __byte_perm(v, 0, 0x4342) * k16 + 0x77807780u;
}
__device__ __forceinline__ u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
__device__ __forceinline__ float bf2f(u16 h) { return __uint_as_float((u32)h << 16); }

// routes -> units (expert, first position, count <= tc), experts largest first; stok[position] = token,
// pos[pair] = position or -1. Any number of pairs (one CTA, strided loops; ranks parked in pos). Also zeroes the
// per-position sums of squares and the per-unit gate/up done counters.
// moe_xperm: hidden states with each 64-feature block in moe_gb's fragment K order (feature f at (f & ~63) +
// linv(f & 63), as the PERM intermediate), so the warpgroup gate/up reads them with its weights' packing; pairs move
__global__ void __launch_bounds__(256) moe_xperm(const u32* __restrict__ X, u32* __restrict__ Xp, int npairs) {
  griddep_launch();  // the next grid (moe_prep, or the gate/up) may start now
  for (int i = 4 * (blockIdx.x * 256 + threadIdx.x); i < npairs; i += 4 * gridDim.x * 256) {  // 16 B per thread
    const uint4 v = *(const uint4*)(X + i);
    const u32 w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      const int f = 2 * (i + j), p = f & 63;
      Xp[((f & ~63) + 16 * ((p >> 2) & 3) + 2 * (p >> 4) + 8 * ((p >> 1) & 1)) >> 1] = w[j];
    }
  }
  griddep_wait();  // after moe_prep (split API): complete only after it; launched first: no-op
}

__global__ void __launch_bounds__(1024) moe_prep(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc,
    int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl) {
  __shared__ int cnt[32], off[32], order[32];
  const int tid = threadIdx.x;
  if (early) griddep_launch();  // the gate/up grid may become resident now: before its griddep_wait it reads only
                                // topk_ids, x and weights (early first items), the tables after it
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = tid; i < ndone; i += 1024) done[i] = 0;
  for (int i = tid; i < npairs; i += 1024) sumsq[i] = 0.f;
  __syncthreads();
  for (int p = tid; p < npairs; p += 1024) {
    const int e = ids[p] - lstart;
    pos[p] = (e >= 0 && e < 32) ? atomicAdd(&cnt[e], 1) : -1;  // rank inside its expert for now
  }
  __syncthreads();
  if (tid < 32) {  // one warp: order experts by count (largest first), offsets, unit table
    const unsigned F = 0xffffffffu;
    const int c = cnt[tid];
    int r = 0;
#pragma unroll 8
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(F, c, j);
      r += cj > c || (cj == c && j < tid);
    }
    int inc = c;  // positions: experts in index order
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }
    off[tid] = inc - c;
    int pr = r;
    if (tc == 32) {  // box1 zz: zig-zag over the non-empty experts (largest, smallest, 2nd largest, ...)
      const int n = __popc(__ballot_sync(F, c > 0));
      if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;
    }
    order[pr] = tid;
    __syncwarp();
    const int e = order[tid];  // expert at rank tid
    const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);
    const int nu = (ce + tc - 1) / tc;
    int ub = nu;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }
    if (tid == 31) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units
    int u = ub - nu;
    for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }
  }
  __syncthreads();
  if (!early) griddep_wait();  // launched (PDL) after moe_xperm (65+ tokens): complete only after it; else a no-op
  for (int p = tid; p < npairs; p += 1024) {
    const int rk = pos[p];
    if (rk >= 0) { const int q = off[ids[p] - lstart] + rk; stok[q] = p >> 3; pos[p] = q; }
  }
}

#define PREP2_PP 4  // box1 mk_prep2: pairs per thread held in registers (host guard: npairs <= 4096)
__global__ void __launch_bounds__(1024) moe_prep2(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc,
    int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl) {
  __shared__ int cnt[32], off[32], order[32];
  const int tid = threadIdx.x;
  if (early) griddep_launch();  // the gate/up grid may become resident now: before its griddep_wait it reads only
                                // topk_ids, x and weights (early first items), the tables after it
  int id_[PREP2_PP], rk_[PREP2_PP];  // box1 mk_prep2: this thread's pairs, loaded once, ranks kept in registers
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) { const int p = tid + 1024 * k; id_[k] = p < npairs ? ids[p] : 0; }  // all loads in flight
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = tid; i < ndone; i += 1024) done[i] = 0;
  for (int i = tid; i < npairs; i += 1024) sumsq[i] = 0.f;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) {
    const int p = tid + 1024 * k, e = id_[k] - lstart;
    rk_[k] = p < npairs && e >= 0 && e < 32 ? atomicAdd(&cnt[e], 1) : -1;  // rank inside its expert
  }
  __syncthreads();
  if (tid < 32) {  // one warp: order experts by count (largest first), offsets, unit table
    const unsigned F = 0xffffffffu;
    const int c = cnt[tid];
    int r = 0;
#pragma unroll 8
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(F, c, j);
      r += cj > c || (cj == c && j < tid);
    }
    int inc = c;  // positions: experts in index order
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }
    off[tid] = inc - c;
    int pr = r;
    if (tc == 32) {  // box1 zz: zig-zag over the non-empty experts (largest, smallest, 2nd largest, ...)
      const int n = __popc(__ballot_sync(F, c > 0));
      if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;
    }
    order[pr] = tid;
    __syncwarp();
    const int e = order[tid];  // expert at rank tid
    const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);
    const int nu = (ce + tc - 1) / tc;
    int ub = nu;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }
    if (tid == 31) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units
    int u = ub - nu;
    for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }
  }
  __syncthreads();
  if (!early) griddep_wait();  // launched (PDL) after moe_xperm (65+ tokens): complete only after it; else a no-op
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) {
    const int p = tid + 1024 * k;
    if (p < npairs) {
      int q = -1;
      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }
      pos[p] = q;
    }
  }
}

// moe-mech PAIR4-S: moe_prep2 + the pair / split table (template, so v6's modules compile no new code)
template <bool PS>
__global__ void __launch_bounds__(1024) moe_prep2s(const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc,
    int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl,
    int* __restrict__ kp, int pmode) {
  __shared__ int cnt[32], off[32], order[32];
  const int tid = threadIdx.x;
  if (early) griddep_launch();  // the gate/up grid may become resident now: before its griddep_wait it reads only
                                // topk_ids, x and weights (early first items), the tables after it
  int id_[PREP2_PP], rk_[PREP2_PP];  // box1 mk_prep2: this thread's pairs, loaded once, ranks kept in registers
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) { const int p = tid + 1024 * k; id_[k] = p < npairs ? ids[p] : 0; }  // all loads in flight
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = tid; i < ndone; i += 1024) done[i] = 0;
  for (int i = tid; i < npairs; i += 1024) sumsq[i] = 0.f;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) {
    const int p = tid + 1024 * k, e = id_[k] - lstart;
    rk_[k] = p < npairs && e >= 0 && e < 32 ? atomicAdd(&cnt[e], 1) : -1;  // rank inside its expert
  }
  __syncthreads();
  if (tid < 32) {  // one warp: order experts by count (largest first), offsets, unit table
    const unsigned F = 0xffffffffu;
    const int c = cnt[tid];
    int r = 0;
#pragma unroll 8
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(F, c, j);
      r += cj > c || (cj == c && j < tid);
    }
    int inc = c;  // positions: experts in index order
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }
    off[tid] = inc - c;
    int pr = r;
    if (tc == 32) {  // box1 zz: zig-zag over the non-empty experts (largest, smallest, 2nd largest, ...)
      const int n = __popc(__ballot_sync(F, c > 0));
      if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;
    }
    order[pr] = tid;
    __syncwarp();
    const int e = order[tid];  // expert at rank tid
    const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);
    const int nu = (ce + tc - 1) / tc;
    int ub = nu;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }
    const int NU = __shfl_sync(F, ub, 31);
    if (tid == 31) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units (all units, as moe_prep2)
    // moe-mech PAIR4-S: an expert's last two units (the full unit before the tail + the tail) pair when their NG <= 7, at most NU / 6
    // pairs (K1, 1 CTA per SM, carries about a fifth of the work), first in table order. Table [K2 singles][pairs][K1 singles].
    const int tl = ce - tc * (nu - 1);  // the last unit's rows
    const bool elig = pmode && nu >= 2 && ((tc + tl + 7) >> 3) <= 7;
    const unsigned em = __ballot_sync(F, elig);
    const int erank = __popc(em & ((1u << tid) - 1u)), pcap = NU / 6;
    const bool pq = elig && erank < pcap;  // this expert's last two units pair
    const int P = min(__popc(em), pcap), se = nu - (pq ? 2 : 0);  // pairs formed; this expert's single units
    int si = se;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, si, d); if (tid >= d) si += v; }
    const int NS = __shfl_sync(F, si, 31), S1 = max((NS - 4 * P) / 5, 0), NK2 = NS - S1;  // K2: the first NK2 singles in table order
    for (int i = 0, q = si - se; i < se; ++i, ++q) {  // single q -> slot q (K2) or q + 2P (K1, after the pairs)
      const int x = q < NK2 ? q : q + 2 * P;
      units[3 * x] = e; units[3 * x + 1] = oe + tc * i; units[3 * x + 2] = min(tc, ce - tc * i);
    }
    if (pq) {  // pair erank: slots NK2 + 2 erank (the full unit) and + 1 (the tail), contiguous rows
      const int x = NK2 + 2 * erank;
      units[3 * x] = e; units[3 * x + 1] = oe + tc * (nu - 2); units[3 * x + 2] = tc;
      units[3 * x + 3] = e; units[3 * x + 4] = oe + tc * (nu - 1); units[3 * x + 5] = tl;
    }
    if (tid == 31) { kp[0] = NK2; kp[1] = P; kp[2] = S1; }  // K2's units, then K1's pairs and singles
  }
  __syncthreads();
  if (!early) griddep_wait();  // launched (PDL) after moe_xperm (65+ tokens): complete only after it; else a no-op
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) {
    const int p = tid + 1024 * k;
    if (p < npairs) {
      int q = -1;
      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }
      pos[p] = q;
    }
  }
}

__device__ __forceinline__ void bar(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void cp4(u32 dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(dst), "l"(src) : "memory");
}

// One work item: unit u (expert, positions [start, start+len)), CTA tile ct. A down item prefetches its first weight
// stages, then waits until done[u] reaches need (all gate/up tiles of unit u written), or with no counters for the
// whole previous grid (pdl_wait, first item of a CTA). A gate/up item bumps done[u] when written.
// MODE 1: inter[pos][n] = bf16(silu(gate) * up); a warp owns 16 gate rows + the matching 16 up rows (tile pair).
// MODE 2: Y[pos][n] = bf16 y, sumsq[pos] += sum (y * bf16(1 + w))^2; a warp owns 32 rows (tile pair 2p, 2p+1).
// KS warps share one tile pair, each a K/KS slice (reduced through shared memory); a CTA of NW warps holds NW/KS pairs.
// Warps with the same K slice share the x tile (bar.sync per slice group). Codes and scales of a warp's step
// arrive by cp.async (16 + 16 + 4 bytes per lane); x rows of the unit's tokens likewise.
template <int F> __device__ __forceinline__ u32 urf_base(u32 a, int lane) {  // arch2 UR-FIX: F 1 = an opaque copy of a ring base
  if constexpr (F != 0) return __shfl_sync(0xffffffffu, a, lane); else return a;
}
// box3 XPF16: cross-item weight prefetch for the gate/up at G <= 2 (the 9-64-token base item loop passes XPF)
#define XPF_ON (XPF != 0 && G <= 2 && MODE == 1)
template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW, int NW, bool GUF = false, bool D8 = false, int XPF = 0,
          int UNR = 0, int KPL = 0, int X1R = 0, int URF = 0>  // URF: arch2 UR-FIX; D8: box3 DEC8 (MODE 2); UNR: web-latency DUNR; KPL: box3 KD2-S (fresh-layer NM2 port); X1R: hd-moe D1-X1 + RED32 (m = 1 down)
__device__ __forceinline__ void gemm_item(const int u, const int ct, const bool pdl_wait, const uint4* __restrict__ W,
    const u32* __restrict__ S, const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
    const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, unsigned char* smem_raw, int* __restrict__ done, int need,
    const int4 pre = make_int4(-1, 0, 0, 0), const int* ost = nullptr, const int pw = -1, const int* pos = nullptr,
    const int nxe = -1, const int nxct = 0) {  // box3 XPF16: nxe >= 0 = the next item's expert, nxct its CTA tile; pre.x >= 0: (e, start, len) and a first done[u] value loaded at entry
  // ost (MODE 1): pair index of each row of an early first item (pre = its unit row, a one-unit expert); pw: expert
  // whose first ST-1 weight stages the CTA already issued (own commit group). The item waits for moe_prep after its
  // prologue, then takes its rows' positions from pos. ost points to shared memory: no __restrict__ (const
  // __restrict__ lets the compiler use global-only ld.global.nc)
  constexpr int TC = 8 * G;
  constexpr int TT = MODE == 1 ? 512 : 256;      // 16-row tiles per matrix
  constexpr int TP = MODE == 1 ? 256 : 128;      // tile pairs per matrix
  constexpr int NTG = NW / KS;
  constexpr int KST = NSTEP / KS;
  constexpr int XST = TC * LDX;
  constexpr int GT = 32 * NTG;
  constexpr int XCH = (TC * 8 + GT - 1) / GT;
  constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);  // weights + scales per stage (bytes)
  u16* xs = (u16*)smem_raw;                                         // [ST][KS][TC][LDX]
  unsigned char* wsb = smem_raw + ST * KS * XST * 2;                // [ST][codes 4x2x32x16 | scales 4x32x4]
  float* red = (MODE == 2 && DN_RED_ALIAS) ? (float*)wsb : (float*)(wsb + ST * WSB);  // [NW warps][8G][32]
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kp = warp % KS, tg = warp / KS, gi = tg * 32 + lane;
  const int r0 = lane >> 2, c2 = (lane & 3) * 2;
  const uint4* wq = (const uint4*)(wsb + (warp * 2 * 32 + lane) * 16);
  const u32* wsv = (const u32*)(wsb + NW * 2 * 32 * 16 + (warp * 32 + lane) * 4);
  // arch2 UR-FIX (URF 1): the ring bases go through a shuffle, so ptxas can't emit LDGSTS [R + UR0 + imm], desc[UR1] for their copies
  const u32 wsm = urf_base<(URF >> 1) & 1>((u32)__cvta_generic_to_shared(wq), lane);
  const u32 ssm = urf_base<(URF >> 1) & 1>((u32)__cvta_generic_to_shared(wsv), lane);
  u64p polw;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(polw));
  // GUF: the down reads gate/up CTA 0's tables (written while the gate/up runs): coherent (.cg) loads, never .nc
  const int e = pre.x >= 0 ? pre.x : (GUF ? __ldcg(units + 3 * u) : units[3 * u]),
            start = pre.x >= 0 ? pre.y : (GUF ? __ldcg(units + 3 * u + 1) : units[3 * u + 1]),
            len = pre.x >= 0 ? pre.z : (GUF ? __ldcg(units + 3 * u + 2) : units[3 * u + 2]);
  const int ng = (len + 7) >> 3;
  const int nt = ct * NTG + tg;
  int eq[G][2];  // early first item: inter row of each of this lane's epilogue rows (moe_prep's positions)
  const int t0 = MODE == 1 ? nt : 2 * nt, t1 = MODE == 1 ? 256 + nt : 2 * nt + 1;
  const int k0 = kp * KST;
  const uint4* w0 = W + ((size_t)(e * TT + t0) * NSTEP + k0) * 32 + lane;
  const uint4* w1 = W + ((size_t)(e * TT + t1) * NSTEP + k0) * 32 + lane;
  const u32* sp = S + ((size_t)(e * TP + nt) * NSTEP + k0) * 32 + lane;
  u16* xg = xs + kp * XST;
  const u32 xsm = (u32)__cvta_generic_to_shared(xg);
  const u16* xsrc[XCH];
  bool xok[XCH];
#pragma unroll
  for (int i = 0; i < XCH; ++i) {
    const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
    xok[i] = idx < TC * 8 && row < len;
    const int srow = xok[i] ? (MODE == 1 ? (ost ? ost[row] >> 3 : stok[start + row]) : start + row) : 0;
    xsrc[i] = X + (size_t)srow * KD + k0 * 64 + ch * 8;
    if (!X1R && idx < TC * 8 && row >= len && row < ng * 8) {  // hd-moe D1-X1: rows 1-7 are never read
#pragma unroll
      for (int b = 0; b < ST; ++b) *(uint4*)(xg + b * KS * XST + row * LDX + ch * 8) = make_uint4(0, 0, 0, 0);
    }
  }
  auto load_x = [&](int buf, int step) {
#pragma unroll
    for (int i = 0; i < XCH; ++i) {
      if (xok[i]) {
        const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
        cp16(xsm + (u32)((buf * KS * XST + row * LDX + ch * 8) * 2), xsrc[i] + step * 64, 16);
      }
    }
  };
  auto load_w = [&](int buf, int step) {
    cp16h(wsm + buf * WSB, w0 + step * 32, polw);
    cp16h(wsm + buf * WSB + 512, w1 + step * 32, polw);
    cp4h(ssm + buf * WSB, sp + step * 32, polw);
  };
  constexpr bool SPLIT = MODE == 2;  // down item: prefetch weights, then wait for the intermediate
  if (SPLIT) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); cp_commit(); }
    if (done) {  // wait until this unit's gate/up items are all written (need = gate/up items per unit)
      if (tid == 0 && !(pre.x >= 0 && pre.w >= need)) {  // pre.w: an acquire load of done[u] made at entry
        int v;
        while (true) {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");
          if (v >= need) break;
          __nanosleep(32);
        }
      }
      __syncthreads();
    } else if (pdl_wait) griddep_wait();
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) load_x(s, s);
    cp_commit();
  } else if (G <= 2) {  // small batches: weight loads go out before the stok lookups resolve; one group + empty ones
    if (pw != e) {
#pragma unroll
      for (int s = 0; s < ST - 1; ++s) load_w(s, s);
    }
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) load_x(s, s);
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) cp_commit();
    if (MODE == 1 && ost) {  // early first item: its loads are out, now wait for moe_prep, then its rows' positions
      if constexpr (!GUF) {  // GUF: no moe_prep before this grid; the positions are start + row (the tables' pair order)
        griddep_wait();
        griddep_launch();
      }
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 2; ++i) { const int tk = g * 8 + c2 + i; eq[g][i] = GUF ? start + tk : tk < len ? pos[ost[tk]] : 0; }
    }
  } else {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }
  }
  float acc[2][G][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[a][g][i] = 0.f;
  // G <= 2: each block of ST steps addresses its copies from block bases kept opaque (asm) to the loop strength
  // reduction, so a step's copy is base + constant instead of 64-bit sums and lane offsets recomputed on the ALU pipe
  u32 xd[XCH];
#pragma unroll
  for (int i = 0; i < XCH; ++i) {
    const int idx = gi + GT * i, row = idx >> 3, ch = idx & 7;
    xd[i] = xsm + (u32)((row * LDX + ch * 8) * 2);
    if (G <= 2) asm("" : "+r"(xd[i]));
  }
  u32 k16 = blockDim.x / (2 * NW);  // 16, a run-time value (see scale4_pair), computed once per item
  if (G <= 2) asm("" : "+r"(k16));
  u32 k64 = k16 << 2;  // decn / dec2n's second run-time multiplier
  asm("" : "+r"(k64));
  u32 kc = 0;  // box3 DEC8: dec8's run-time 4228 (one IMAD, no shift chain)
  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }
  constexpr bool NEWD = MODE == 2;  // box 1 nhs: this GEMM's copy uses _BITS_N
  if constexpr (UNR == 2) {  // fresh-moe XWYR (c) (GLM G2-1, MoE.md item 41): DUNR's loop decode-ahead: step s+1's LDS + decode run under
                             // step s's mma.sync; one __syncwarp per step as DUNR; exact (the same decode, the same MMA order into acc)
  static_assert(MODE == 2 && G == 1 && FASTS && !D8 && SYNCW && GT == 32 && ST == 4 && KST % ST == 0 && SPLIT, "XWYR: the 1-2-token down");
  auto ldec = [&](const int b, u32 (&Ao)[4][4], u32 (&Bo)[4][4]) {  // stage b's W codes + scales -> A / B fragments (DUNR's FASTS dec2n)
    const uint4 q0 = *(const uint4*)((const unsigned char*)wq + b * WSB);
    const uint4 q1 = *(const uint4*)((const unsigned char*)wq + b * WSB + 512);
    const u32 svd = *(const u32*)((const unsigned char*)wsv + b * WSB);  // svd: not the twins' anchor text 'scale4_pair(sv, k16, ...'
    u32 sa, sb;
    scale4_pair(svd, k16, sa, sb);
    dec2n(q0.x, sa, k16, k64, Ao[0][0], Ao[0][1], Ao[0][2], Ao[0][3]);
    dec2n(q0.y, sa, k16, k64, Ao[1][0], Ao[1][1], Ao[1][2], Ao[1][3]);
    dec2n(q0.z, sa, k16, k64, Ao[2][0], Ao[2][1], Ao[2][2], Ao[2][3]);
    dec2n(q0.w, sa, k16, k64, Ao[3][0], Ao[3][1], Ao[3][2], Ao[3][3]);
    dec2n(q1.x, sb, k16, k64, Bo[0][0], Bo[0][1], Bo[0][2], Bo[0][3]);
    dec2n(q1.y, sb, k16, k64, Bo[1][0], Bo[1][1], Bo[1][2], Bo[1][3]);
    dec2n(q1.z, sb, k16, k64, Bo[2][0], Bo[2][1], Bo[2][2], Bo[2][3]);
    dec2n(q1.w, sb, k16, k64, Bo[3][0], Bo[3][1], Bo[3][2], Bo[3][3]);
  };
  u32 A[4][4], B[4][4];
  cp_wait<0>();  // step 0 (SPLIT): every prologue group (W stages 0-2, then the x group)
  __syncwarp();
  ldec(0, A, B);
  // arch2 XWYR fix: opaque ring bases, so ptxas keeps the refills in v28's [R + imm] form (the uniform-base form it chose
  // here, LDGSTS [R + UR + imm >= 0x8000], faulted: illegal instruction at the first refill, Modal #463 / #473)
  const u32 wsmo = __shfl_sync(0xffffffffu, wsm, lane), ssmo = __shfl_sync(0xffffffffu, ssm, lane);
#pragma unroll
  for (int s0 = 0; s0 < KST; s0 += ST) {  // DUNR's passes and its opaque per-pass copy bases (base + constant per step)
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spq = sp + (s0 + ST - 1) * 32;  // spq: not _src_gc's anchor text
    const u16* xgb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xgb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    asm("" : "+l"(wb0), "+l"(wb1), "+l"(spq));
#pragma unroll
    for (int i = 0; i < XCH; ++i) asm("" : "+l"(xgb[i]));
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf, lb = (buf + ST - 1) % ST;
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;  // hd-moe D1-X1: every lane on token 0's row
      const uint4 xv0 = *(const uint4*)xr, xv1 = *(const uint4*)(xr + 8);  // read before this step's refill reuses step - 1's buffer
      if (buf == 0 || s0 + ST < KST) {  // = step + ST - 1 < KST (DUNR's one predicate per block)
        cp16h(wsmo + lb * WSB, wb0 + buf * 32, polw);
        cp16h(wsmo + lb * WSB + 512, wb1 + buf * 32, polw);
        cp4h(ssmo + lb * WSB, spq + buf * 32, polw);
#pragma unroll
        for (int i = 0; i < XCH; ++i)
          if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xgb[i] + buf * 64, 16);
      }
      cp_commit();
      u32 An[4][4], Bn[4][4];
      if (step + 1 < KST) {
        cp_wait<ST - 2>();  // step + 1's group is done (this step's refill and the one before may still fly)
        __syncwarp();       // every lane's copies visible; every lane's step - 1 reads done before the next refill
        ldec((buf + 1) % ST, An, Bn);
      }
      mma(acc[0][0], A[0][0], A[0][1], A[0][2], A[0][3], xv0.x, xv0.y);
      mma(acc[1][0], B[0][0], B[0][1], B[0][2], B[0][3], xv0.x, xv0.y);
      mma(acc[0][0], A[1][0], A[1][1], A[1][2], A[1][3], xv0.z, xv0.w);
      mma(acc[1][0], B[1][0], B[1][1], B[1][2], B[1][3], xv0.z, xv0.w);
      mma(acc[0][0], A[2][0], A[2][1], A[2][2], A[2][3], xv1.x, xv1.y);
      mma(acc[1][0], B[2][0], B[2][1], B[2][2], B[2][3], xv1.x, xv1.y);
      mma(acc[0][0], A[3][0], A[3][1], A[3][2], A[3][3], xv1.z, xv1.w);
      mma(acc[1][0], B[3][0], B[3][1], B[3][2], B[3][3], xv1.z, xv1.w);
      if (step + 1 < KST) {
#pragma unroll
        for (int r = 0; r < 4; ++r)
#pragma unroll
          for (int c = 0; c < 4; ++c) { A[r][c] = An[r][c]; B[r][c] = Bn[r][c]; }
      }
    }
  }
  } else if constexpr (UNR > 0) {  // web-latency DUNR: v5's K loop with its passes unrolled (8 steps straight-line at d1)
#pragma unroll
  for (int s0 = 0; s0 < KST; s0 += ST) {
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spb = sp + (s0 + ST - 1) * 32;
    const u16* xb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    if (G <= 2) {
      asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
      for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (G <= 2) {
        if ((buf == 0 || s0 + ST < KST) && (KST % ST == 0 || ls < KST)) {  // = ls < KST, one predicate per block
          cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
          cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
          cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
          for (int i = 0; i < XCH; ++i)
            if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 A[4][4], B[4][4];
      if (FASTS && G <= 2) {  // one scale register per tile, half-broadcast in the multiply
        u32 sa, sb;
        scale4_pair(sv, k16, sa, sb);
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16h(q0.x, q0.y, sa, A[0], A[1]);
          a16h(q0.z, q0.w, sa, A[2], A[3]);
          a16h(q1.x, q1.y, sb, B[0], B[1]);
          a16h(q1.z, q1.w, sb, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2(q0.x, sa, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2(q0.y, sa, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2(q0.z, sa, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2(q0.w, sa, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2(q1.x, sb, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2(q1.y, sb, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2(q1.z, sb, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2(q1.w, sb, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16s(q0.x, q0.y, sa0, sa1, A[0], A[1]);
          a16s(q0.z, q0.w, sa0, sa1, A[2], A[3]);
          a16s(q1.x, q1.y, sb0, sb1, B[0], B[1]);
          a16s(q1.z, q1.w, sb0, sb1, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      }
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;  // hd-moe D1-X1: every lane on token 0's row
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g >= ng) break;
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  } else {
  if constexpr (KPL != 0 && G == 2) {  // box3 KD2-S: versioned on ng (both groups / group 0 only), no branch inside a step
  static_assert(KST % ST == 0, "box3 KD2-S: whole passes");
  if (ng >= 2) {
  for (int s0 = 0; s0 < KST - ST; s0 += ST) {  // box3 KD2-S: the main loop, no refill guard
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spb = sp + (s0 + ST - 1) * 32;
    const u16* xb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    if (G <= 2) {
      asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
      for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (G <= 2) {
        if (true) {  // box3 KD2-S
          cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
          cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
          cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
          for (int i = 0; i < XCH; ++i)
            if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 A[4][4], B[4][4];
      if (FASTS && G <= 2) {  // one scale register per tile, half-broadcast in the multiply
        u32 sa, sb;
        scale4_pair(sv, k16, sa, sb);
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16h(q0.x, q0.y, sa, A[0], A[1]);
          a16h(q0.z, q0.w, sa, A[2], A[3]);
          a16h(q1.x, q1.y, sb, B[0], B[1]);
          a16h(q1.z, q1.w, sb, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2(q0.x, sa, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2(q0.y, sa, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2(q0.z, sa, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2(q0.w, sa, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2(q1.x, sb, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2(q1.y, sb, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2(q1.z, sb, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2(q1.w, sb, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16s(q0.x, q0.y, sa0, sa1, A[0], A[1]);
          a16s(q0.z, q0.w, sa0, sa1, A[2], A[3]);
          a16s(q1.x, q1.y, sb0, sb1, B[0], B[1]);
          a16s(q1.z, q1.w, sb0, sb1, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      }
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;  // hd-moe D1-X1: every lane on token 0's row
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  {  // box3 KD2-S: the last pass, rolled, with an opaque s0 (no tail addresses held over the main loop)
    int s0 = KST - ST;
    asm("" : "+r"(s0));
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spb = sp + (s0 + ST - 1) * 32;
    const u16* xb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    if (G <= 2) {
      asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
      for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
#pragma unroll 1
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (G <= 2) {
        if (buf == 0) {  // box3 KD2-S: the last pass refills only its first step (ls = KST - 1)
          cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
          cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
          cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
          for (int i = 0; i < XCH; ++i)
            if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 A[4][4], B[4][4];
      if (FASTS && G <= 2) {  // one scale register per tile, half-broadcast in the multiply
        u32 sa, sb;
        scale4_pair(sv, k16, sa, sb);
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16h(q0.x, q0.y, sa, A[0], A[1]);
          a16h(q0.z, q0.w, sa, A[2], A[3]);
          a16h(q1.x, q1.y, sb, B[0], B[1]);
          a16h(q1.z, q1.w, sb, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2(q0.x, sa, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2(q0.y, sa, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2(q0.z, sa, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2(q0.w, sa, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2(q1.x, sb, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2(q1.y, sb, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2(q1.z, sb, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2(q1.w, sb, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16s(q0.x, q0.y, sa0, sa1, A[0], A[1]);
          a16s(q0.z, q0.w, sa0, sa1, A[2], A[3]);
          a16s(q1.x, q1.y, sb0, sb1, B[0], B[1]);
          a16s(q1.z, q1.w, sb0, sb1, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      }
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;  // hd-moe D1-X1: every lane on token 0's row
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  } else {
  for (int s0 = 0; s0 < KST - ST; s0 += ST) {  // box3 KD2-S: the main loop, no refill guard
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spb = sp + (s0 + ST - 1) * 32;
    const u16* xb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    if (G <= 2) {
      asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
      for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (G <= 2) {
        if (true) {  // box3 KD2-S
          cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
          cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
          cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
          for (int i = 0; i < XCH; ++i)
            if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 A[4][4], B[4][4];
      if (FASTS && G <= 2) {  // one scale register per tile, half-broadcast in the multiply
        u32 sa, sb;
        scale4_pair(sv, k16, sa, sb);
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16h(q0.x, q0.y, sa, A[0], A[1]);
          a16h(q0.z, q0.w, sa, A[2], A[3]);
          a16h(q1.x, q1.y, sb, B[0], B[1]);
          a16h(q1.z, q1.w, sb, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2(q0.x, sa, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2(q0.y, sa, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2(q0.z, sa, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2(q0.w, sa, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2(q1.x, sb, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2(q1.y, sb, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2(q1.z, sb, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2(q1.w, sb, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16s(q0.x, q0.y, sa0, sa1, A[0], A[1]);
          a16s(q0.z, q0.w, sa0, sa1, A[2], A[3]);
          a16s(q1.x, q1.y, sb0, sb1, B[0], B[1]);
          a16s(q1.z, q1.w, sb0, sb1, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      }
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;  // hd-moe D1-X1: every lane on token 0's row
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g >= 1) break;
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  {  // box3 KD2-S: the last pass, rolled, with an opaque s0 (no tail addresses held over the main loop)
    int s0 = KST - ST;
    asm("" : "+r"(s0));
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spb = sp + (s0 + ST - 1) * 32;
    const u16* xb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    if (G <= 2) {
      asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
      for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
#pragma unroll 1
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (G <= 2) {
        if (buf == 0) {  // box3 KD2-S: the last pass refills only its first step (ls = KST - 1)
          cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
          cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
          cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
          for (int i = 0; i < XCH; ++i)
            if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 A[4][4], B[4][4];
      if (FASTS && G <= 2) {  // one scale register per tile, half-broadcast in the multiply
        u32 sa, sb;
        scale4_pair(sv, k16, sa, sb);
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16h(q0.x, q0.y, sa, A[0], A[1]);
          a16h(q0.z, q0.w, sa, A[2], A[3]);
          a16h(q1.x, q1.y, sb, B[0], B[1]);
          a16h(q1.z, q1.w, sb, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2(q0.x, sa, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2(q0.y, sa, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2(q0.z, sa, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2(q0.w, sa, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2(q1.x, sb, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2(q1.y, sb, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2(q1.z, sb, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2(q1.w, sb, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16s(q0.x, q0.y, sa0, sa1, A[0], A[1]);
          a16s(q0.z, q0.w, sa0, sa1, A[2], A[3]);
          a16s(q1.x, q1.y, sb0, sb1, B[0], B[1]);
          a16s(q1.z, q1.w, sb0, sb1, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      }
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;  // hd-moe D1-X1: every lane on token 0's row
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g >= 1) break;
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  }
  } else if constexpr (KPL != 0 && G == 1) {  // box3 KD2-S: ng >= 1 for every item (len >= 1), so no group break
  static_assert(KST % ST == 0, "box3 KD2-S: whole passes");
  for (int s0 = 0; s0 < KST - ST; s0 += ST) {  // box3 KD2-S: the main loop, no refill guard
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spb = sp + (s0 + ST - 1) * 32;
    const u16* xb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    if (G <= 2) {
      asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
      for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (G <= 2) {
        if (true) {  // box3 KD2-S
          cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
          cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
          cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
          for (int i = 0; i < XCH; ++i)
            if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 A[4][4], B[4][4];
      if (FASTS && G <= 2) {  // one scale register per tile, half-broadcast in the multiply
        u32 sa, sb;
        scale4_pair(sv, k16, sa, sb);
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16h(q0.x, q0.y, sa, A[0], A[1]);
          a16h(q0.z, q0.w, sa, A[2], A[3]);
          a16h(q1.x, q1.y, sb, B[0], B[1]);
          a16h(q1.z, q1.w, sb, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2(q0.x, sa, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2(q0.y, sa, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2(q0.z, sa, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2(q0.w, sa, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2(q1.x, sb, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2(q1.y, sb, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2(q1.z, sb, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2(q1.w, sb, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16s(q0.x, q0.y, sa0, sa1, A[0], A[1]);
          a16s(q0.z, q0.w, sa0, sa1, A[2], A[3]);
          a16s(q1.x, q1.y, sb0, sb1, B[0], B[1]);
          a16s(q1.z, q1.w, sb0, sb1, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      }
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;  // hd-moe D1-X1: every lane on token 0's row
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  {  // box3 KD2-S: the last pass, rolled, with an opaque s0 (no tail addresses held over the main loop)
    int s0 = KST - ST;
    asm("" : "+r"(s0));
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spb = sp + (s0 + ST - 1) * 32;
    const u16* xb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    if (G <= 2) {
      asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
      for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
#pragma unroll 1
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (G <= 2) {
        if (buf == 0) {  // box3 KD2-S: the last pass refills only its first step (ls = KST - 1)
          cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
          cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
          cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
          for (int i = 0; i < XCH; ++i)
            if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 A[4][4], B[4][4];
      if (FASTS && G <= 2) {  // one scale register per tile, half-broadcast in the multiply
        u32 sa, sb;
        scale4_pair(sv, k16, sa, sb);
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16h(q0.x, q0.y, sa, A[0], A[1]);
          a16h(q0.z, q0.w, sa, A[2], A[3]);
          a16h(q1.x, q1.y, sb, B[0], B[1]);
          a16h(q1.z, q1.w, sb, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2(q0.x, sa, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2(q0.y, sa, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2(q0.z, sa, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2(q0.w, sa, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2(q1.x, sb, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2(q1.y, sb, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2(q1.z, sb, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2(q1.w, sb, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16s(q0.x, q0.y, sa0, sa1, A[0], A[1]);
          a16s(q0.z, q0.w, sa0, sa1, A[2], A[3]);
          a16s(q1.x, q1.y, sb0, sb1, B[0], B[1]);
          a16s(q1.z, q1.w, sb0, sb1, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      }
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;  // hd-moe D1-X1: every lane on token 0's row
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  } else {
  for (int s0 = 0; s0 < KST; s0 += ST) {
    const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;
    const u32* spb = sp + (s0 + ST - 1) * 32;
    const u16* xb[XCH];
#pragma unroll
    for (int i = 0; i < XCH; ++i) xb[i] = xsrc[i] + (s0 + ST - 1) * 64;
    if (G <= 2) {
      asm("" : "+l"(wb0), "+l"(wb1), "+l"(spb));
#pragma unroll
      for (int i = 0; i < XCH; ++i) asm("" : "+l"(xb[i]));
    }
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (KST % ST && step >= KST) break;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      if (GT == 32 && SYNCW) __syncwarp();  // one-warp K slice: no named barrier (they cap CTAs per SM)
      else if (KS == 1) __syncthreads();
      else bar(1 + kp, GT);
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (G <= 2) {
        if ((buf == 0 || s0 + ST < KST) && (KST % ST == 0 || ls < KST)) {  // = ls < KST, one predicate per block
          cp16h(wsm + lb * WSB, wb0 + buf * 32, polw);
          cp16h(wsm + lb * WSB + 512, wb1 + buf * 32, polw);
          cp4h(ssm + lb * WSB, spb + buf * 32, polw);
#pragma unroll
          for (int i = 0; i < XCH; ++i)
            if (xok[i]) cp16(xd[i] + (u32)(lb * KS * XST * 2), xb[i] + buf * 64, 16);
        }
      } else if (ls < KST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)((const unsigned char*)wq + buf * WSB);
      const uint4 q1 = *(const uint4*)((const unsigned char*)wq + buf * WSB + 512);
      const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);
      u32 A[4][4], B[4][4];
      if (FASTS && G <= 2) {  // one scale register per tile, half-broadcast in the multiply
        u32 sa, sb;
        scale4_pair(sv, k16, sa, sb);
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16h(q0.x, q0.y, sa, A[0], A[1]);
          a16h(q0.z, q0.w, sa, A[2], A[3]);
          a16h(q1.x, q1.y, sb, B[0], B[1]);
          a16h(q1.z, q1.w, sb, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2(q0.x, sa, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2(q0.y, sa, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2(q0.z, sa, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2(q0.w, sa, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2(q1.x, sb, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2(q1.y, sb, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2(q1.z, sb, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2(q1.w, sb, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (!NEWD && D8) {  // box3 ALU16: MODE 1 on two-word groups (w13a)
          a16s(q0.x, q0.y, sa0, sa1, A[0], A[1]);
          a16s(q0.z, q0.w, sa0, sa1, A[2], A[3]);
          a16s(q1.x, q1.y, sb0, sb1, B[0], B[1]);
          a16s(q1.z, q1.w, sb0, sb1, B[2], B[3]);
        } else {
        if constexpr (NEWD && D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else if constexpr (NEWD) decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]); else dec(q0.x, sa0, sa1, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (NEWD && D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else if constexpr (NEWD) decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]); else dec(q0.y, sa0, sa1, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (NEWD && D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else if constexpr (NEWD) decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]); else dec(q0.z, sa0, sa1, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (NEWD && D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else if constexpr (NEWD) decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]); else dec(q0.w, sa0, sa1, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (NEWD && D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else if constexpr (NEWD) decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]); else dec(q1.x, sb0, sb1, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (NEWD && D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else if constexpr (NEWD) decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]); else dec(q1.y, sb0, sb1, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (NEWD && D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else if constexpr (NEWD) decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]); else dec(q1.z, sb0, sb1, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (NEWD && D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else if constexpr (NEWD) decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]); else dec(q1.w, sb0, sb1, B[3][0], B[3][1], B[3][2], B[3][3]);
        }
      }
      const u16* xr = xg + buf * KS * XST + (X1R ? 0 : r0) * LDX + (lane & 3) * 16;  // hd-moe D1-X1: every lane on token 0's row
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g >= ng) break;
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  }
  }
  if constexpr (XPF_ON) {  // box3 XPF16: the next item's first ST-1 weight stages (this warp's slots), one group
    if (nxe >= 0) {
      const int xnt = nxct * NTG + tg, xt0 = xnt, xt1 = 256 + xnt;
      const uint4* xw0 = W + ((size_t)(nxe * TT + xt0) * NSTEP + k0) * 32 + lane;
      const uint4* xw1 = W + ((size_t)(nxe * TT + xt1) * NSTEP + k0) * 32 + lane;
      const u32* xsp = S + ((size_t)(nxe * TP + xnt) * NSTEP + k0) * 32 + lane;
#pragma unroll
      for (int s = 0; s < ST - 1; ++s) {
        cp16h(wsm + s * WSB, xw0 + s * 32, polw);
        cp16h(wsm + s * WSB + 512, xw1 + s * 32, polw);
        cp4h(ssm + s * WSB, xsp + s * 32, polw);
      }
      cp_commit();
    }
  }
  if (KS > 1) {
    if (MODE == 2 && DN_RED_ALIAS) __syncthreads();  // red reuses the ring: all warps past their last stage
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int g = 0; g < G; ++g)
#pragma unroll
        for (int i = 0; i < 4; i += (X1R ? 2 : 1)) red[(warp * 8 * G + (a * G + g) * 4 + i) * 32 + lane] = acc[a][g][i];  // hd-moe RED32: token 0's [0] / [2]
    __syncthreads();
    if (kp == 0) {
#pragma unroll
      for (int w = 1; w < KS; ++w)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int g = 0; g < G; ++g)
#pragma unroll
            for (int i = 0; i < 4; i += (X1R ? 2 : 1)) acc[a][g][i] += red[((warp + w) * 8 * G + (a * G + g) * 4 + i) * 32 + lane];  // hd-moe RED32
    }
  }
  if (kp == 0) {
    const float gs = GS[e] * 128.0f;
    float w1v[4];
    if (MODE == 2) {
#pragma unroll
      for (int i = 0; i < 4; ++i) w1v[i] = bf2f(nw1[t0 * 16 + r0 + 8 * i]);
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tk = g * 8 + c2 + i;
        float ss = 0.f;
        if (tk < len) {
          const size_t prow = (size_t)(MODE == 1 && ost ? eq[g][i] : start + tk) * KD;
          if (MODE == 1) {
            u16* o = inter + prow + nt * 16 + r0;  // gate, up and their SiLU product rounded to BF16 as in SGLang
            float gt = bf2f(f2bf(acc[0][g][i] * gs)), up = bf2f(f2bf(acc[1][g][i] * gs));
            o[0] = f2bf(silu_e(gt) * up);
            gt = bf2f(f2bf(acc[0][g][2 + i] * gs)); up = bf2f(f2bf(acc[1][g][2 + i] * gs));
            o[8] = f2bf(silu_e(gt) * up);
          } else {
            u16* o = Y + prow + t0 * 16 + r0;  // y rounded to BF16 as in SGLang; z = y * bf16(1 + w) in FP32
            const u16 y0 = f2bf(acc[0][g][i] * gs), y1 = f2bf(acc[0][g][2 + i] * gs);
            const u16 y2 = f2bf(acc[1][g][i] * gs), y3 = f2bf(acc[1][g][2 + i] * gs);
            o[0] = y0; o[8] = y1; o[16] = y2; o[24] = y3;
            const float z0 = bf2f(y0) * w1v[0], z1 = bf2f(y1) * w1v[1], z2 = bf2f(y2) * w1v[2], z3 = bf2f(y3) * w1v[3];
            ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
          }
        }
        if (MODE == 2) {  // sum over the 8 lanes holding this token's rows
          ss += __shfl_xor_sync(0xffffffffu, ss, 4);
          ss += __shfl_xor_sync(0xffffffffu, ss, 8);
          ss += __shfl_xor_sync(0xffffffffu, ss, 16);
          if (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);
        }
      }
    }
  }
  if (GUF && MODE == 1 && ct == 0 && tid < len) sumsq[start + tid] = 0.f;  // GUF: the unit's sums of squares, before its bump
  __syncthreads();
  if (MODE == 1 && done && tid == 0) publish_e(done + u);  // publish: this CTA's tile of unit u is written
}

// Early first items (1-64 tokens through kernel_fn). Unit u of the routing by moe_prep's rules: per-expert pair counts;
// units in order of count (descending, ties: lower expert), ceil(count / TC) per expert; positions in expert order;
// an expert's pairs ranked in pair order. Scratch f (in the K-split reduction buffer): f[0..2] = (e, start, len) or
// f[0] = -1 (no such unit, or its expert has more than TC pairs), f[3 + r] = pair of row r (pair order), f[19] = 0,
// f[20] = rows done,
// f[24..87] counts / order, f[88..] each pair's local expert or -1. early_unit: all NT threads, ends after a barrier.
template <int TC, int NT>
__device__ __forceinline__ void early_unit(const int* __restrict__ ids, const int npairs, const int lstart, const int u,
                                           int* f) {  // f: shared memory, no __restrict__ (noalias lets loads move across the barriers)
  const unsigned F = 0xffffffffu;
  const int tid = threadIdx.x, lane = tid & 31;
  int* sc = f + 24;
  int* ev = f + 88;
  if (tid < 32) {
    sc[lane] = 0;
    f[20] = 0;
    if (npairs <= 8) {  // one token, distinct ids: each local expert is a 1-row unit, units and positions in expert order
      const int v = lane < npairs ? ids[lane] - lstart : -1;
      const int e = (v >= 0 && v < 32) ? v : 32 + lane;  // non-local: distinct keys after every local expert
      int r = 0, dup = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) { const int ej = __shfl_sync(F, e, j); r += ej < e; dup |= (ej == e) & (j != lane); }
      if (!__any_sync(F, lane < npairs && dup)) {
        const unsigned hit = __ballot_sync(F, lane < npairs && e < 32 && r == u);
        const int ek = __shfl_sync(F, e, hit ? __ffs(hit) - 1 : 0);
        if (lane == 0) {
          f[20] = 1;
          if (hit) { f[0] = ek; f[1] = u; f[2] = 1; f[3] = __ffs(hit) - 1; } else f[0] = -1;  // row 0 = pair (token 0, that slot)
        }
      }
    }
  }
  __syncthreads();
  if (f[20]) return;
  for (int p = tid; p < npairs; p += NT) {
    const int v = ids[p] - lstart, e = (v >= 0 && v < 32) ? v : -1;
    ev[p] = e;
    if (e >= 0) atomicAdd(&sc[e], 1);
  }
  __syncthreads();
  if (tid < 32) {  // rank: count descending, ties by lower expert (bit-sliced ballots over the 7-bit counts)
    const unsigned lt = (1u << lane) - 1u;
    const int c = sc[lane];  // pairs of expert `lane` (<= 64)
    int gt = 0;
    unsigned eq = F;
#pragma unroll
    for (int b = 6; b >= 0; --b) {
      const bool bit = (c >> b) & 1;
      const unsigned B = __ballot_sync(F, bit);
      if (!bit) gt += __popc(eq & B);
      eq &= bit ? B : ~B;
    }
    const int r = gt + __popc(eq & lt);
    int e, s = 0;
    unsigned hit;
    if (__all_sync(F, c <= TC)) {  // one unit per expert at most: unit u = the expert of rank u
      hit = __ballot_sync(F, c > 0 && r == u);
      e = hit ? __ffs(hit) - 1 : 0;
    } else {  // ceil(count / TC) units per expert, in rank order
      sc[32 + r] = lane;  // expert at rank r
      __syncwarp();
      const int ek = sc[32 + lane], ck = __shfl_sync(F, c, ek), nuk = (ck + TC - 1) / TC;
      int ub = nuk;  // units up to and including rank `lane`
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (lane >= d) ub += v; }
      hit = __ballot_sync(F, u >= ub - nuk && u < ub);
      const int k = hit ? __ffs(hit) - 1 : 0;
      e = __shfl_sync(F, ek, k);
      s = (u - __shfl_sync(F, ub - nuk, k)) * TC;
    }
    const int ce = __shfl_sync(F, c, e);
    const int start = (int)__reduce_add_sync(F, lane < e ? (unsigned)c : 0u) + s;  // positions: experts in index order
    if (lane == 0) {
      if (hit && ce <= TC) { f[0] = e; f[1] = start; f[2] = ce; f[19] = s; } else f[0] = -1;  // a multi-unit expert: v17p's path
    }
  }
  __syncthreads();
}

// Rows of the early unit (one warp, after early_unit): the expert's pairs in pair order, ranks [s, s + len).
__device__ __forceinline__ void early_rows(const int npairs, int* f) {
  const unsigned F = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const unsigned lt = (1u << lane) - 1u;
  const int e = f[0], s = f[19], len = f[2];
  const int* ev = f + 88;
  int base = 0;
  for (int p0 = 0; p0 < npairs; p0 += 32) {
    const bool m = p0 + lane < npairs && ev[p0 + lane] == e;
    const unsigned b = __ballot_sync(F, m);
    const int rk = base + __popc(b & lt);
    if (m && rk >= s && rk < s + len) f[3 + rk - s] = p0 + lane;  // the pair (token = p >> 3)
    base += __popc(b);
  }
}

// ft-moe-perwave RANK5: per-SM arrival rank r of a CTA on SM s -> its logical slot r x 132 + s. A CTA ranked >= RK5_N (its SM got
// more than RK5_N CTAs: only off a co-resident launch) claims a slot some SM left empty; the grid is RK5_N x 132, so a slot is always
// left for it (counters only grow, each atomicAdd value < RK5_N is one slot) and the slots stay a bijection. All 32 lanes of warp 0 run
// it in warp-uniform control flow (a divergent loop here costs the hot K loop a uniform-register waterfall, E2B).
__device__ __forceinline__ int rank_slot_w(int* cnt, const int r, const unsigned s, const int lane) {
  const unsigned F = 0xffffffffu;
  if (r < RK5_N && s < R2_NSM_DEV) return r * R2_NSM_DEV + (int)s;
  for (int q0 = 0; q0 < R2_NSM_DEV; q0 += 32) {
    for (;;) {
      const int q = q0 + lane;
      const unsigned m = __ballot_sync(F, q < R2_NSM_DEV && *(volatile int*)(cnt + q) < RK5_N);
      if (!m) break;
      const int src = __ffs(m) - 1;
      int v = 0;
      if (lane == src) v = atomicAdd(cnt + q, 1);
      v = __shfl_sync(F, v, src);
      if (v < RK5_N) return v * R2_NSM_DEV + q0 + src;
    }
  }
  return 0x3fffffff;  // unreachable (see above)
}

// box 9 GUF: the gate/up's own routing, once per CTA. Scratch f as early_unit's: f[20] = one-token fast path,
// f[21] = units of this routing; fast path: f[24 + r] = local expert of rank r, f[56 + r] = its slot; otherwise
// f[24..55] = pairs per expert, f[88 + p] = local expert of pair p or -1. All NT threads; ends after a barrier.
template <int TC, int NT, bool RK = false>  // RK: ft-moe-perwave RANK5 (warp 0 stores the CTA's slot to f[636])
__device__ __forceinline__ void guf_count(const int* __restrict__ ids, const int npairs, const int lstart, int* f,
                                          const int rk = 0, const unsigned rs = 0u, int* rdone = nullptr) {
  const unsigned F = 0xffffffffu;
  const int tid = threadIdx.x, lane = tid & 31;
  int* sc = f + 24;
  int* ev = f + 88;
  if (tid < 32) {
    sc[lane] = 0;
    if (lane == 0) f[20] = 0;
    __syncwarp();
    if (npairs <= 8) {  // one token, distinct ids: each local expert is a 1-row unit, units and positions in expert order
      const int v = lane < npairs ? ids[lane] - lstart : -1;
      const int e = (v >= 0 && v < 32) ? v : 32 + lane;
      int r = 0, dup = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) { const int ej = __shfl_sync(F, e, j); r += ej < e; dup |= (ej == e) & (j != lane); }
      if (!__any_sync(F, lane < npairs && dup)) {
        const bool loc = lane < npairs && e < 32;
        const int nl = __popc(__ballot_sync(F, loc));
        if (loc) { f[24 + r] = e; f[56 + r] = lane; }
        if (lane == 0) { f[20] = 1; f[21] = nl; }
      }
    }
  }
  if (RK && tid < 32) {  // ft-moe-perwave RANK5: thread 0's rank, broadcast; warp 0 stores the slot before the barrier
    const int sl = rank_slot_w(rdone, __shfl_sync(F, rk, 0), __shfl_sync(F, rs, 0), lane);
    if (lane == 0) f[636] = sl;
  }
  __syncthreads();
  if (f[20]) return;
  for (int p = tid; p < npairs; p += NT) {
    const int v = ids[p] - lstart, e = (v >= 0 && v < 32) ? v : -1;
    ev[p] = e;
    if (e >= 0) atomicAdd(&sc[e], 1);
  }
  __syncthreads();
  if (tid < 32) {
    const int nu = (int)__reduce_add_sync(F, (unsigned)((sc[lane] + TC - 1) / TC));
    if (lane == 0) f[21] = nu;
  }
  __syncthreads();
}

// box 9 guf9: unit u of guf_count's routing by moe_prep's rules (count descending, ties lower expert; ceil(count / TC)
// units per expert; positions in expert order), computed redundantly by EVERY warp in uniform control flow (no
// tid < 32 branch, so no WARPSYNC / ENDCOLLECTIVE, and no CTA barrier): (expert, first position, rows, first rank).
// sc = f + 24 (guf_count's counts); ws: this warp's 32-int scratch (multi-unit experts only).
template <int TC>
__device__ __forceinline__ int4 guf_unit_w(const int u, const int* f, int* ws) {
  const unsigned F = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const unsigned lt = (1u << lane) - 1u;
  if (f[20]) return make_int4(f[24 + u], u, 1, 0);  // one token: guf_count's rank tables
  const int c = f[24 + lane];
  int gt = 0;
  unsigned eq = F;
#pragma unroll
  for (int b = 6; b >= 0; --b) {
    const bool bit = (c >> b) & 1;
    const unsigned B = __ballot_sync(F, bit);
    if (!bit) gt += __popc(eq & B);
    eq &= bit ? B : ~B;
  }
  const int r = gt + __popc(eq & lt);
  int e, s = 0;
  if (__all_sync(F, c <= TC)) {
    const unsigned hit = __ballot_sync(F, c > 0 && r == u);
    e = hit ? __ffs(hit) - 1 : 0;
  } else {
    ws[r] = lane;
    __syncwarp();
    const int ek = ws[lane], ck = __shfl_sync(F, c, ek), nuk = (ck + TC - 1) / TC;
    __syncwarp();
    int ub = nuk;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (lane >= d) ub += v; }
    const unsigned hit = __ballot_sync(F, u >= ub - nuk && u < ub);
    const int k = hit ? __ffs(hit) - 1 : 0;
    e = __shfl_sync(F, ek, k);
    s = (u - __shfl_sync(F, ub - nuk, k)) * TC;
  }
  const int ce = __shfl_sync(F, c, e);
  const int start = (int)__reduce_add_sync(F, lane < e ? (unsigned)c : 0u) + s;
  return make_int4(e, start, min(TC, ce - s), s);
}

// The unit's rows (pairs of expert e with ranks [s, s + len) in pair order) into this warp's own 16 ints.
__device__ __forceinline__ void early_rows_w(const int npairs, const int* f, const int4 un, const int u, int* rows) {
  const unsigned F = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const unsigned lt = (1u << lane) - 1u;
  if (f[20]) {  // one token: the unit's one row
    if (lane == 0) rows[0] = f[56 + u];
    __syncwarp();
    return;
  }
  const int* ev = f + 88;
  int base = 0;
  for (int p0 = 0; p0 < npairs; p0 += 32) {
    const bool m = p0 + lane < npairs && ev[p0 + lane] == un.x;
    const unsigned b = __ballot_sync(F, m);
    const int rk = base + __popc(b & lt);
    if (m && rk >= un.w && rk < un.w + un.z) rows[rk - un.w] = p0 + lane;
    base += __popc(b);
  }
  __syncwarp();
}

// box 9 GUF: moe_prep's tables, written by warp 0 of gate/up CTA 0 from guf_count's counts (no table kernel: a separate
// one-warp kernel launched behind the gate/up could not get an SM where the gate/up's CTAs hold all 64 named barriers,
// measured v3). units / nunits / stok / pos as moe_prep, with an expert's pairs ranked in PAIR order (deterministic,
// = guf_unit_w / early_rows_w), so every gate/up item's rows land where the down and the final look. Scratch: f[600..631]
// running counts, f[56..87] expert at rank (multi-token only: there guf_count leaves f[56..87] unused).
template <int TC>
__device__ __forceinline__ void guf_tables(const int npairs, int* f, int* __restrict__ units, int* __restrict__ nunits,
                                           int* __restrict__ stok, int* __restrict__ pos) {
  const unsigned F = 0xffffffffu;
  const int lane = threadIdx.x & 31;
  const unsigned lt = (1u << lane) - 1u;
  if (f[20]) {  // one token: unit r = local expert of rank r, at position r
    const int nl = f[21];
    if (lane < npairs) pos[lane] = -1;
    __syncwarp();
    if (lane < nl) {
      units[3 * lane] = f[24 + lane]; units[3 * lane + 1] = lane; units[3 * lane + 2] = 1;
      pos[f[56 + lane]] = lane; stok[lane] = 0;
    }
    if (lane == 0) nunits[0] = nl;
    return;
  }
  const int* sc = f + 24;
  const int* ev = f + 88;
  int* cnt = f + 600;
  int* order = f + 56;
  const int c = sc[lane];
  int inc = c;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (lane >= d) inc += v; }
  const int off = inc - c;  // positions: experts in index order
  int r = 0;
#pragma unroll 8
  for (int j = 0; j < 32; ++j) { const int cj = __shfl_sync(F, c, j); r += cj > c || (cj == c && j < lane); }
  order[r] = lane;  // count descending, ties lower expert
  cnt[lane] = 0;
  __syncwarp();
  const int e = order[lane];
  const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, off, e);
  const int nu = (ce + TC - 1) / TC;
  int ub = nu;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (lane >= d) ub += v; }
  if (lane == 31) nunits[0] = ub;
  int u = ub - nu;
  for (int s = 0; s < ce; s += TC, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(TC, ce - s); }
  for (int p0 = 0; p0 < npairs; p0 += 32) {  // ranks in pair order: earlier chunks + lower lanes of this chunk
    const int p = p0 + lane, ep = p < npairs ? ev[p] : -1;
    const unsigned mk = __match_any_sync(F, ep);
    const int oq = __shfl_sync(F, off, ep & 31);
    const int rk = ep >= 0 ? cnt[ep] + __popc(mk & lt) : 0;
    __syncwarp();
    if (ep >= 0 && (mk & lt) == 0) cnt[ep] += __popc(mk);
    __syncwarp();
    if (p < npairs) {
      if (ep >= 0) { pos[p] = oq + rk; stok[oq + rk] = p >> 3; } else pos[p] = -1;
    }
  }
}

// The first ST-1 weight stages of a gate/up item (expert e, CTA tile ct), as gemm_item's load_w, in their own group.
template <int G, int ST, int KS, int NW, int URF = 0>  // URF bit 0: arch2 UR-FIX
__device__ __forceinline__ void issue_first_w(const int e, const int ct, const uint4* __restrict__ W,
                                              const u32* __restrict__ S, unsigned char* smem_raw) {
  constexpr int TC = 8 * G, NTG = NW / KS, KST = NSTEP / KS, XST = TC * LDX;
  constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);
  unsigned char* wsb = smem_raw + ST * KS * XST * 2;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, kp = warp % KS, tg = warp / KS;
  const u32 wsm = urf_base<URF & 1>((u32)__cvta_generic_to_shared(wsb + (warp * 2 * 32 + lane) * 16), lane);  // arch2 UR-FIX
  const u32 ssm = urf_base<URF & 1>((u32)__cvta_generic_to_shared(wsb + NW * 2 * 32 * 16 + (warp * 32 + lane) * 4), lane);
  u64p polw;
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(polw));
  const int nt = ct * NTG + tg, k0 = kp * KST;
  const uint4* w0 = W + ((size_t)(e * 512 + nt) * NSTEP + k0) * 32 + lane;
  const uint4* w1 = W + ((size_t)(e * 512 + 256 + nt) * NSTEP + k0) * 32 + lane;
  const u32* sp = S + ((size_t)(e * 256 + nt) * NSTEP + k0) * 32 + lane;
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) {
    cp16h(wsm + s * WSB, w0 + s * 32, polw);
    cp16h(wsm + s * WSB + 512, w1 + s * 32, polw);
    cp4h(ssm + s * WSB, sp + s * 32, polw);
  }
  cp_commit();
}

// One GEMM per launch, persistent CTAs taking items (unit x CTA tile, units largest first) round-robin.
template <int MODE, int G, int ST, int KS, bool FASTS, bool SYNCW, int NW, bool GUF = false, int R2 = 0, bool D8 = false, int XPF = 0,
          int UNR = 0, int KPL = 0, int CF = 0, int X1R = 0, int URF = 0>  // URF: arch2 UR-FIX; hd-moe D1-X1 + RED32: X1R (m = 1 GUF down only). web-latency DUNR (mk_dunr.py): the K loop's passes unrolled; KPL: box3 KD2-S (fresh-layer NM2); CF: web-moe CTA0-FENCE
__global__ void __launch_bounds__(32 * NW, (MODE == 2 && NW == 4 && G <= 2) ? DN_MINB : (UNR ? 2 : 1)) moe_gemm(const uint4* __restrict__ W, const u32* __restrict__ S,
    const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
    const int* __restrict__ nunits, const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need,
    const int* __restrict__ ids, int npairs, int lstart0, const int* __restrict__ lstart_ptr, const int* pos) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  constexpr int NC = (MODE == 1 ? 256 : 128) * KS / NW;  // CTA tiles per unit
  if constexpr (GUF && MODE == 1) {  // the chain's first kernel: every item's unit from topk_ids, no table, no wait
    int r2k = 0;  // box 3 D1_R2MAP (R2 > 0): thread 0's rank on its SM, from one atomic at entry (read after item 0)
    unsigned r2s = 0;
    if constexpr (R2 != 0)
      if (threadIdx.x == 0) {
        asm volatile("mov.u32 %0, %%smid;" : "=r"(r2s));
        if ((R2 == 3 || R2 == 6 || R2 == 8) && blockIdx.x % 37u == 5u) r2k = R2 == 3 ? 4 : RK5_N;  // test knob: no rank taken, so this SM misses one: fill it
        else if (R2 == 1 || R2 == 3 || R2 == 5 || R2 == 6) r2k = atomicAdd(done + R2_BASE + r2s, 1);  // R2 5 / 6: ft-moe-perwave RANK5
        else if (R2 == 7 || R2 == 8) r2k = atomicAdd(done + RK_BASE + r2s, 1);  // R2 7 / 8: PWPC-R2O's own rank counters
      }
    int* f = (int*)(smem_raw + ST * KS * (8 * G * LDX) * 2 + ST * NW * (2 * 32 * 16 + 32 * 4) + NW * 8 * G * 32 * 4);
    guf_count<8 * G, 32 * NW, R2 >= 5 && R2 <= 8>(ids, npairs, lstart_ptr ? *lstart_ptr : lstart0, f, r2k, r2s, done + ((R2 == 7 || R2 == 8) ? RK_BASE : R2_BASE));  // RANK5: f[636]
    if (blockIdx.x == 0) {  // the down's and the final's tables, before this CTA's trigger
      if (threadIdx.x < 32) {
        guf_tables<8 * G>(npairs, f, (int*)units, (int*)nunits, (int*)stok, (int*)pos);
        if constexpr (CF != 0) __threadfence();  // web-moe CTA0-FENCE (MoE row 70, arch2): warp 0's fence before the barrier,
      }                                          // so every thread's launch_dependents follows it
      __syncthreads();
      if constexpr (CF == 0) __threadfence();
    }
    griddep_launch();  // the down (PDL dependent) launches once every CTA got here: the tables are written
    const int total = f[21] * NC;
    int* rows = f + 640 + (threadIdx.x >> 5) * 48;  // guf9: this warp's 16 rows + 32-int rank scratch (after f[0..639])
    bool one = false;  // one token: guf9's per-item loop (unit and row are two shared loads). G 2 means 9+ tokens, so
    if constexpr (G == 1) one = f[20] || npairs <= 8;
    if constexpr (R2 >= 5 && R2 <= 8) one = true;  // ft-moe-perwave RANK5: launched at one token only (8 pairs: guf9's loop)  // that loop is compiled at G 1 only (two item loops at G 2: 129 regs, 3 CTAs/SM)
    if (one) {
      int o_role = 0, o_slot = 32, o_t = 32;  // box 3 D1_R2ORPH (thread 0): 1 producer / 2 taker, its slot, taker ticket
      bool o_pub = false;  // producer: its publish CAS returned 0
      int o_early = 0;  // R2 4 test knob: a taker's slot value closed in round 1
      for (int item = ((R2 >= 5 && R2 <= 8) && total <= (int)gridDim.x) ? (int)__reduce_min_sync(0xffffffffu, (unsigned)f[636]) : (int)blockIdx.x; item < total;) {  // ft-moe-perwave PWPC: one-round waves (2e) from the rank slot (REDUX: warp-uniform), multi-round (3e+) static as SWM1
        const int4 un = guf_unit_w<8 * G>(item / NC, f, rows + 16);  // every warp, no CTA barrier
        issue_first_w<G, ST, KS, NW, URF>(un.x, item % NC, W, S, smem_raw);  // weights out before the rows are known
        if constexpr (R2 == 2 || R2 == 4 || R2 == 7 || R2 == 8)  // R2 7 / 8: ft-moe-perwave PWPC-R2O
          if (threadIdx.x == 0 && item == (int)blockIdx.x && total > (int)gridDim.x && total - (int)gridDim.x <= (int)gridDim.x) {
            const int n2 = total - (int)gridDim.x;
            if ((int)blockIdx.x < n2) {  // a static 2-item CTA
              if (r2s < R2_NSM_DEV) atomicAdd(done + R2_BASE + r2s, 1);  // this SM's static round-2 count (RED)
              if (r2s >= R2_SMS && !(R2 == 4 && blockIdx.x % 3u == 0u)) {
                o_role = 1;
                o_slot = atomicAdd(done + R2_PC, 1);
                if (o_slot < 32) o_pub = atomicCAS(done + R2_OR + o_slot, 0, (int)blockIdx.x + (int)gridDim.x + 1) == 0;
              }
            } else if (r2s < R2_SMS && *(volatile int*)(done + R2_BASE + r2s) <= 1) {  // a 1-item CTA on a light SM
              o_role = 2;
              o_t = atomicAdd(done + R2_TC, 1);
              if (R2 == 4 && o_t < 32 && (o_t & 1)) o_early = atomicExch(done + R2_OR + o_t, -1);  // test: close early
            }
          }
        early_rows_w(npairs, f, un, item / NC, rows);
        gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, true, D8, 0, 0, KPL, X1R, URF>(item / NC, item % NC, false, W, S, GS, X, units, stok, inter, Y,
                                                        sumsq, nw1, smem_raw, done, need, make_int4(un.x, un.y, un.z, 0), rows,
                                                        un.x, pos);
        if constexpr (R2 != 0 && R2 != 5 && R2 != 6) {  // RANK5 (R2 5 / 6): static over its slot, below. box 3 D1_R2MAP: next item from this CTA's slot(s); f[632..635] are free scratch
          if (total <= (int)gridDim.x) {
            item = total;
          } else if (R2 == 2 || R2 == 4 || R2 == 7 || R2 == 8) {  // orphan forms (R2 7 / 8: PWPC-R2O)
            if (total - (int)gridDim.x > (int)gridDim.x) {
              item += gridDim.x;  // 5+ units: static (the orphan form needs the one-extra-item shape)
            } else {
            if (threadIdx.x == 0) {
              int nx = total;
              if (item == (int)blockIdx.x) {  // after round 1
                if (o_role == 1) {  // producer: run it unless a taker got it
                  if (o_slot >= 32 || !o_pub) nx = item + (int)gridDim.x;
                  else { const int v = atomicExch(done + R2_OR + o_slot, -1); nx = v > 0 ? v - 1 : total; }
                } else if (o_role == 2) {  // taker
                  if (o_t < 32) {
                    const int v = (R2 == 4 && (o_t & 1)) ? o_early : atomicExch(done + R2_OR + o_t, -1);
                    nx = v > 0 ? v - 1 : total;
                  }
                } else if ((int)blockIdx.x < total - (int)gridDim.x) {
                  nx = item + (int)gridDim.x;  // static round 2
                }
              }
              f[632] = nx;
            }
            __syncthreads();
            item = f[632];  // rewritten only after the next item's own CTA barriers
            }
          } else {
            if (threadIdx.x == 0) {
              const int n2 = total - (int)gridDim.x;
              int j, scan;  // this slot's next item index (past the grid), the fill scan position (-1: not a filler)
              if (item == (int)blockIdx.x) {  // after round 1
                j = r2k < 4 && r2s < R2_SMS ? r2k * R2_SMS + (int)r2s : n2;
                scan = r2k >= 4 ? 0 : -1;
              } else {
                j = f[633] + R2_SLOTS;
                scan = f[634];
              }
              while (j >= n2 && scan >= 0 && scan < R2_SMS) {  // rank fill (only off a co-resident launch)
                int* c = done + R2_BASE + scan;
                const int r = *(volatile int*)c < 4 ? atomicAdd(c, 1) : 4;
                if (r < 4) j = r * R2_SMS + scan;  // this CTA now owns slot (r, scan); scan stays to look for more
                else ++scan;
              }
              f[633] = j; f[634] = scan;
              f[632] = j < n2 ? (int)gridDim.x + j : total;
            }
            __syncthreads();
            item = f[632];  // rewritten only after the next item's own CTA barriers
          }
        } else {
          item += gridDim.x;
        }
      }
    } else {  // guf10: this CTA's items routed once up front (warp w: items w, w + NW, ...) while item 0's weights stream
      int4* uts = (int4*)(f + 640 + NW * 48);         // [GUF_RMAX] (expert, first position, rows, first rank)
      int* rws = f + 640 + NW * 48 + 4 * GUF_RMAX;    // [GUF_RMAX][16] each item's rows (pairs)
      const int nmine = (int)blockIdx.x < total ? (total - 1 - (int)blockIdx.x) / (int)gridDim.x + 1 : 0;
      if (nmine > 0) {
        const int4 un0 = guf_unit_w<8 * G>(blockIdx.x / NC, f, rows + 16);
        issue_first_w<G, ST, KS, NW, URF>(un0.x, blockIdx.x % NC, W, S, smem_raw);
      }
      for (int k = threadIdx.x >> 5; k < min(nmine, GUF_RMAX); k += NW) {
        const int u = (blockIdx.x + k * gridDim.x) / NC;
        const int4 un = guf_unit_w<8 * G>(u, f, rows + 16);
        early_rows_w(npairs, f, un, u, rws + 16 * k);
        if ((threadIdx.x & 31) == 0) uts[k] = un;
      }
      __syncthreads();  // every item's slot written before any item reads one
      for (int k = 0; k < nmine; ++k) {
        const int item = blockIdx.x + k * gridDim.x;
        int4 un;
        const int* rk = rows;
        if (k < GUF_RMAX) {
          un = uts[k];
          rk = rws + 16 * k;
        } else {  // past the slots: guf9's per-item derivation
          un = guf_unit_w<8 * G>(item / NC, f, rows + 16);
          early_rows_w(npairs, f, un, item / NC, rows);
        }
        if (k > 0) issue_first_w<G, ST, KS, NW, URF>(un.x, item % NC, W, S, smem_raw);
        gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, true, D8, 0, 0, KPL, X1R, URF>(item / NC, item % NC, false, W, S, GS, X, units, stok, inter, Y,
                                                        sumsq, nw1, smem_raw, done, need, make_int4(un.x, un.y, un.z, 0), rk,
                                                        un.x, pos);
      }
    }
  } else {
  int i0 = blockIdx.x;
  if (MODE == 1 && G <= 2 && KS > 1 && ids) {  // early first item: unit derived here, loads issued while moe_prep runs
    // scratch: EARLY_SMEM bytes after the GEMM's own dynamic smem (the host adds them); static shared memory here
    // would shift the dynamic base, +23-30% on v17p (measured: v17p_ss)
    int* f = (int*)(smem_raw + ST * KS * (8 * G * LDX) * 2 + ST * NW * (2 * 32 * 16 + 32 * 4) + NW * 8 * G * 32 * 4);
    early_unit<8 * G, 32 * NW>(ids, npairs, lstart_ptr ? *lstart_ptr : lstart0, blockIdx.x / NC, f);
    if (f[0] >= 0) {
      issue_first_w<G, ST, KS, NW, URF>(f[0], blockIdx.x % NC, W, S, smem_raw);  // weights out before the rows are known
      if (!f[20]) {
        if (threadIdx.x < 32) early_rows(npairs, f);
        __syncthreads();
      }
      gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, false, D8, 0, 0, KPL, 0, URF>(blockIdx.x / NC, blockIdx.x % NC, false, W, S, GS, X, units, stok, inter, Y,
                                                sumsq, nw1, smem_raw, done, need, make_int4(f[0], f[1], f[2], 0), f + 3, f[0], pos);
      i0 += gridDim.x;
    } else {
      griddep_wait();
      griddep_launch();
    }
  } else {
    if (MODE == 1 && !GUF) griddep_wait();  // routing tables from moe_prep (GUF's down: gate/up CTA 0 writes them
                                            // before its trigger, so they precede this grid's launch)
    griddep_launch();
  }
  int4 pre = make_int4(-1, 0, 0, 0);
  if (MODE == 2 && DN_PRE) {  // nunits, this CTA's first unit row and its counter, all in flight at once
    constexpr bool DSPL = MODE == 2 && G == 2 && KS == 2 && NW == 4 && DN_SPLIT_L > 0;
    int u0 = blockIdx.x / NC;  // < max_units for every CTA that starts on a full-size item
    if (DSPL) u0 = min(u0, (int)(gridDim.x / NC) - DN_SPLIT_L - 1);  // grid = (max_units + DN_SPLIT_L) * NC
    int dv = 0;
    if (done && threadIdx.x == 0) asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(dv) : "l"(done + u0) : "memory");
    pre = GUF ? make_int4(__ldcg(units + 3 * u0), __ldcg(units + 3 * u0 + 1), __ldcg(units + 3 * u0 + 2), dv)
              : make_int4(units[3 * u0], units[3 * u0 + 1], units[3 * u0 + 2], dv);
  }
  constexpr bool DSPL = MODE == 2 && G == 2 && KS == 2 && NW == 4 && DN_SPLIT_L > 0;
  bool first = MODE == 2;  // the down GEMM waits for the gate/up GEMM after its first weight prefetch
  if constexpr (!DSPL) {  // every other kernel: the base loop unchanged
    const int total = (GUF ? __ldcg(nunits) : nunits[0]) * NC;
    int xpe = -1;  // box3 XPF16: expert whose first weight stages the previous item issued for this one
    for (int item = i0; item < total; item += gridDim.x) {
      const int nx = item + gridDim.x;
      const int nxe = (XPF != 0 && G <= 2 && MODE == 1 && nx < total) ? (GUF ? __ldcg(units + 3 * (nx / NC)) : units[3 * (nx / NC)]) : -1;
      gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8, XPF, UNR, KPL, X1R, URF>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1,
                                                smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0), nullptr, xpe, nullptr, nxe, nx % NC);
      xpe = nxe;
      first = false;
    }
  } else {  // the last DN_SPLIT_L units' items run as 32-row halves (G 1, K split 4) when the unit has <= 8 tokens
    const int nu = GUF ? __ldcg(nunits) : nunits[0];
    const int nl = min(DN_SPLIT_L, nu);
    const int nn = (nu - nl) * NC;
    const int total = nn + nl * 2 * NC;
    for (int item = i0; item < total; item += gridDim.x) {
      if (item < nn) {
        gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF>(item / NC, item % NC, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1,
                                                  smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0));
      } else {
        const int j = item - nn, u = nu - nl + j / (2 * NC), pc = j % (2 * NC);
        if ((GUF ? __ldcg(units + 3 * u + 2) : units[3 * u + 2]) <= 8)
          gemm_item<MODE, 1, DN_SPLIT_ST, 4, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
                                                            done, need);
        else if (pc < NC)
          gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
                                                    done, need);
      }
      first = false;
    }
  }
  if (first && !done) griddep_wait();  // no item: still order before dependents
  if constexpr (MODE == 2 && R2 == 9) griddep_wait();  // box 3 D1_DNWAIT: complete only after the gate/up grid, so
                                                      // r2o's post-item exchanges land before moe_final_d1's reset
  }
}

// out[t] = sum over local slots s: w[t,s] * z * rsqrt(sumsq/4096 + 1e-8), z = y[pos] * bf16(1 + post_norm_w), FP32
template <bool ALL>
__global__ void __launch_bounds__(256) moe_final(const u16* __restrict__ Y, const int* __restrict__ pos,
    const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out,
    int* __restrict__ done, int ndone) {
  griddep_wait();
  const int t = blockIdx.x, col = blockIdx.y * 1024 + threadIdx.x * 4;
  const uint2 wv = *(const uint2*)(nw1 + col);  // BF16(1 + w), widened
  const float4 w = make_float4(bf2f((u16)(wv.x & 0xFFFF)), bf2f((u16)(wv.x >> 16)), bf2f((u16)(wv.y & 0xFFFF)),
                               bf2f((u16)(wv.y >> 16)));
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  if (ALL) {  // ALL: the 8 slots' loads are independent (rows clamped to 0, results selected), so they overlap
    int ps[8];
    float r[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) ps[s] = pos[t * 8 + s];
    uint2 y[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = max(ps[s], 0);
      r[s] = tw[t * 8 + s] * rsqrtf(sumsq[q] * (1.0f / KD) + 1e-8f);
      y[s] = *(const uint2*)(Y + (size_t)q * KD + col);
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (ps[s] >= 0) {
        acc.x += bf2f((u16)(y[s].x & 0xFFFF)) * w.x * r[s]; acc.y += bf2f((u16)(y[s].x >> 16)) * w.y * r[s];
        acc.z += bf2f((u16)(y[s].y & 0xFFFF)) * w.z * r[s]; acc.w += bf2f((u16)(y[s].y >> 16)) * w.w * r[s];
      }
    }
  } else
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int p = pos[t * 8 + s];
    if (p >= 0) {
      const float r = tw[t * 8 + s] * rsqrtf(sumsq[p] * (1.0f / KD) + 1e-8f);
      const uint2 y = *(const uint2*)(Y + (size_t)p * KD + col);
      acc.x += bf2f((u16)(y.x & 0xFFFF)) * w.x * r; acc.y += bf2f((u16)(y.x >> 16)) * w.y * r;
      acc.z += bf2f((u16)(y.y & 0xFFFF)) * w.z * r; acc.w += bf2f((u16)(y.y >> 16)) * w.w * r;
    }
  }
  uint2 v;
  v.x = (u32)f2bf(acc.x) | ((u32)f2bf(acc.y) << 16);
  v.y = (u32)f2bf(acc.z) | ((u32)f2bf(acc.w) << 16);
  *(uint2*)(out + (size_t)t * KD + col) = v;
  if (done && blockIdx.x == 0 && blockIdx.y == 0)  // GUF: after the downs (griddep_wait): re-arm the unit counters
    for (int i = threadIdx.x; i < ndone; i += blockDim.x) done[i] = 0;
}
"""

# Only d1 compiles this extra final; original native compile inputs stay unchanged.
_SRC_D1 = _SRC + r"""
template <bool ALL, bool PF = false>  // moescale FPF: PF = the pre-wait prefetch
__global__ void __launch_bounds__(256) moe_final_d1(const u16* __restrict__ Y, const int* __restrict__ pos,
    const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out,
    int* __restrict__ done, int ndone) {
  static_assert(ALL || !PF, "FPF: only the ALL form reads y with __ldcg");
  if constexpr (!PF) griddep_wait();
  const int t = blockIdx.x, col = blockIdx.y * 1024 + threadIdx.x * 4;
  const uint2 wv = PF ? __ldcg((const uint2*)(nw1 + col)) : *(const uint2*)(nw1 + col);  // BF16(1 + w), widened
  const float4 w = make_float4(bf2f((u16)(wv.x & 0xFFFF)), bf2f((u16)(wv.x >> 16)), bf2f((u16)(wv.y & 0xFFFF)),
                               bf2f((u16)(wv.y >> 16)));
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  const int lane = threadIdx.x & 31;
  int slot_pos = -1;
  float slot_r = 0.f;
  if constexpr (!PF) {
  if (lane < 8) {  // one lane owns each route's scalar work; every lane retains its output columns
    slot_pos = pos[t * 8 + lane];
    if (ALL || slot_pos >= 0) {
      const int q = max(slot_pos, 0);
      slot_r = tw[t * 8 + lane] * rsqrtf(sumsq[q] * (1.0f / KD) + 1e-8f);
    }
  }
  } else {  // moescale FPF: pos (fenced table) and tw (input) before the wait; sumsq and y after it
    float slot_tw = 0.f;
    if (lane < 8) {
      slot_pos = __ldcg(pos + t * 8 + lane);
      slot_tw = __ldcg(tw + t * 8 + lane);
    }
    griddep_wait();
    if (lane < 8 && (ALL || slot_pos >= 0)) {
      const int q = max(slot_pos, 0);
      slot_r = slot_tw * rsqrtf(__ldcg(sumsq + q) * (1.0f / KD) + 1e-8f);
    }
  }
  if (ALL) {  // ALL: the 8 slots' loads are independent (rows clamped to 0, results selected), so they overlap
    int ps[8];
    float r[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) ps[s] = __shfl_sync(0xffffffffu, slot_pos, s);
    uint2 y[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = max(ps[s], 0);
      r[s] = __shfl_sync(0xffffffffu, slot_r, s);
      y[s] = PF ? __ldcg((const uint2*)(Y + (size_t)q * KD + col)) : *(const uint2*)(Y + (size_t)q * KD + col);
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      if (ps[s] >= 0) {
        acc.x += bf2f((u16)(y[s].x & 0xFFFF)) * w.x * r[s]; acc.y += bf2f((u16)(y[s].x >> 16)) * w.y * r[s];
        acc.z += bf2f((u16)(y[s].y & 0xFFFF)) * w.z * r[s]; acc.w += bf2f((u16)(y[s].y >> 16)) * w.w * r[s];
      }
    }
  } else
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const int p = __shfl_sync(0xffffffffu, slot_pos, s);
    const float r = __shfl_sync(0xffffffffu, slot_r, s);
    if (p >= 0) {
      const uint2 y = *(const uint2*)(Y + (size_t)p * KD + col);
      acc.x += bf2f((u16)(y.x & 0xFFFF)) * w.x * r; acc.y += bf2f((u16)(y.x >> 16)) * w.y * r;
      acc.z += bf2f((u16)(y.y & 0xFFFF)) * w.z * r; acc.w += bf2f((u16)(y.y >> 16)) * w.w * r;
    }
  }
  uint2 v;
  v.x = (u32)f2bf(acc.x) | ((u32)f2bf(acc.y) << 16);
  v.y = (u32)f2bf(acc.z) | ((u32)f2bf(acc.w) << 16);
  *(uint2*)(out + (size_t)t * KD + col) = v;
  if (done && blockIdx.x == 0 && blockIdx.y == 0)  // GUF: after the downs (griddep_wait): re-arm the unit counters
    for (int i = threadIdx.x; i < ndone; i += blockDim.x) done[i] = 0;
}
"""

# Batches of GB_MIN..GB_MAX - 1 tokens (verify 16/32 and nearby): moe_gb, compiled from _SRC + this so the kernels above
# stay byte-identical. v10's CFG_BIG GEMM (32-token units, K not split, 4 warps per CTA, a warp per tile pair) on a
# per-CTA-step contiguous weight layout (prepare: "b13", "b2"): for expert e, CTA tile ct, step s one 4608-B chunk =
# 4 warps x [codes of the pair's first tile (32 lanes x 16 B) | codes of its second tile | scales (32 lanes x 4 B)].
# PERM: the gate/up epilogue writes the intermediate in the weight fragments' K order (moe_gw reads it that way).
_SRC_B = _SRC + r"""
#define GB_WS 1152
#define GS_CW 1984  // box3 GW-STRIDE: per-pass code-base centre (a pass's 4 steps x 1152 + 512 B fit the LDGSTS immediates)
#define GS_CS 1728  // GW-STRIDE: per-pass scale-base centre
#define GB_SS 4608
// scale4_fast with the shift-by-4 as a multiply by a run-time 16 (k16), so ptxas keeps it an IMAD on the FMA pipe
// instead of a shift-add on the ALU pipe that bounds the decode (the box-2 lane's trick, v11's scale4_pair for 4 regs)
__device__ __forceinline__ void scale4_rt(u32 v, u32 k16, u32& a0, u32& a1, u32& b0, u32& b1) {
  a0 = __byte_perm(v, 0, 0x4040) * k16 + 0x77807780u;
  a1 = __byte_perm(v, 0, 0x4141) * k16 + 0x77807780u;
  b0 = __byte_perm(v, 0, 0x4242) * k16 + 0x77807780u;
  b1 = __byte_perm(v, 0, 0x4343) * k16 + 0x77807780u;
}
template <int MODE, int ST, bool FASTS, bool PERM, int SC, int OPQ>
__device__ __forceinline__ void gb_item(const int u, const int ct, const bool pdl_wait, const unsigned char* __restrict__ Wb,
    const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,
    const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,
    const u16* __restrict__ nw1, unsigned char* smem_raw, int* __restrict__ done, int need) {
  constexpr int G = 4, TC = 32, XST = TC * LDX, XCH = 2;
  constexpr int NCT = MODE == 1 ? 64 : 32;
  u16* xs = (u16*)smem_raw;                                  // [ST][TC][LDX]
  unsigned char* wsb = smem_raw + ST * XST * 2;              // [ST][GB_SS]
  const u32 wbase = (u32)__cvta_generic_to_shared(wsb);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = lane >> 2, c2 = (lane & 3) * 2;
  const unsigned char* wq = wsb + warp * GB_WS + lane * 16;  // + buf * GB_SS; second tile + 512
  const unsigned char* wsv = wsb + warp * GB_WS + 1024 + lane * 4;
  const u32 wsm = wbase + warp * GB_WS + lane * 16, ssm = wbase + warp * GB_WS + 1024 + lane * 4;
  const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];
  const int ng = (len + 7) >> 3;
  const int nt = ct * 4 + warp;
  const int t0 = MODE == 1 ? nt : 2 * nt;
  const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * 64 * GB_SS;
  const unsigned char* wl = wg + warp * GB_WS + lane * 16;
  const unsigned char* wls = wg + warp * GB_WS + 1024 + lane * 4;
  const u32 xsm = (u32)__cvta_generic_to_shared(xs);
  const u16* xsrc[XCH];
  bool xok[XCH];
#pragma unroll
  for (int i = 0; i < XCH; ++i) {
    const int idx = tid + 128 * i, row = idx >> 3, ch = idx & 7;
    xok[i] = row < len;
    const int srow = xok[i] ? (MODE == 1 ? stok[start + row] : start + row) : 0;
    xsrc[i] = X + (size_t)srow * KD + ch * 8;
    if (row >= len && row < ng * 8) {
#pragma unroll
      for (int b = 0; b < ST; ++b) *(uint4*)(xs + b * XST + row * LDX + ch * 8) = make_uint4(0, 0, 0, 0);
    }
  }
  auto load_x = [&](int buf, int step) {
#pragma unroll
    for (int i = 0; i < XCH; ++i) {
      if (xok[i]) {
        const int idx = tid + 128 * i, row = idx >> 3, ch = idx & 7;
        cp16(xsm + (u32)((buf * XST + row * LDX + ch * 8) * 2), xsrc[i] + step * 64, 16);
      }
    }
  };
  auto load_w = [&](int buf, int step) {
    cp16(wsm + buf * GB_SS, wl + step * GB_SS, 16);
    cp16(wsm + buf * GB_SS + 512, wl + step * GB_SS + 512, 16);
    cp4(ssm + buf * GB_SS, wls + step * GB_SS);
  };
  constexpr bool SPLIT = MODE == 2;  // down item: prefetch weights, then wait for the intermediate
  if (SPLIT) {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); cp_commit(); }
    if (done) {
      if (tid == 0) {
        int v;
        while (true) {
          asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");
          if (v >= need) break;
          __nanosleep(32);
        }
      }
      __syncthreads();
    } else if (pdl_wait) griddep_wait();
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) load_x(s, s);
    cp_commit();
  } else {
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }
  }
  float acc[2][G][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int g = 0; g < G; ++g)
#pragma unroll
      for (int i = 0; i < 4; ++i) acc[a][g][i] = 0.f;
  // OPQ: each block of ST steps addresses its copies from bases kept opaque (asm) to the loop's strength reduction, so a
  // step's copy is base + a constant offset instead of 64-bit sums recomputed on the ALU pipe (as v14's small batches)
  u32 xd[XCH];
#pragma unroll
  for (int i = 0; i < XCH; ++i) {
    const int idx = tid + 128 * i, row = idx >> 3, ch = idx & 7;
    xd[i] = xsm + (u32)((row * LDX + ch * 8) * 2);
  }
  if (OPQ) asm("" : "+r"(xd[0]), "+r"(xd[1]));
  u32 k16 = blockDim.x >> 3;  // 16 at run time (scale4_pair / scale4_rt keep their IMAD on the FMA pipe), once per item
  if (OPQ) asm("" : "+r"(k16));
  u32 k64 = k16 << 2;  // decn / dec2n's second run-time multiplier (opaque: no (q * k16) << 2 on the ALU pipe)
  asm("" : "+r"(k64));
  for (int s0 = 0; s0 < NSTEP; s0 += ST) {
    const unsigned char *wb = wl + (s0 + ST - 1) * GB_SS, *wbs = wls + (s0 + ST - 1) * GB_SS;
    const u16 *xb0 = xsrc[0] + (s0 + ST - 1) * 64, *xb1 = xsrc[1] + (s0 + ST - 1) * 64;  // XCH == 2
    if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1));
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if (SPLIT && step == 0) cp_wait<0>(); else cp_wait<ST - 2>();
      __syncthreads();
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (OPQ) {
        if ((buf == 0 || s0 + ST < NSTEP) && (NSTEP % ST == 0 || ls < NSTEP)) {  // = ls < NSTEP, one predicate per block
          cp16(wsm + lb * GB_SS, wb + buf * GB_SS, 16);
          cp16(wsm + lb * GB_SS + 512, wb + buf * GB_SS + 512, 16);
          cp4(ssm + lb * GB_SS, wbs + buf * GB_SS);
          if (xok[0]) cp16(xd[0] + (u32)(lb * XST * 2), xb0 + buf * 64, 16);
          if (xok[1]) cp16(xd[1] + (u32)(lb * XST * 2), xb1 + buf * 64, 16);
        }
      } else if (ls < NSTEP) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      const uint4 q0 = *(const uint4*)(wq + buf * GB_SS);
      const uint4 q1 = *(const uint4*)(wq + buf * GB_SS + 512);
      const u32 sv = *(const u32*)(wsv + buf * GB_SS);
      const u16* xr = xs + buf * XST + r0 * LDX + (lane & 3) * 16;
      u32 A[4][4], B[4][4];
      if (FASTS && SC == 2) {  // one scale register per tile (rows r0 | r0 + 8), half-broadcast inside the multiply
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);  // blockDim.x = 128: k16 = 16, unknown to ptxas
        dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
        dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS && SC == 1) scale4_rt(sv, OPQ ? k16 : blockDim.x >> 3, sa0, sa1, sb0, sb1);
        else if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
        decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        if (g >= ng) break;
        const uint4 xa = *(const uint4*)(xr + g * 8 * LDX), xb = *(const uint4*)(xr + g * 8 * LDX + 8);
        mma(acc[0][g], A[0][0], A[0][1], A[0][2], A[0][3], xa.x, xa.y);
        mma(acc[1][g], B[0][0], B[0][1], B[0][2], B[0][3], xa.x, xa.y);
        mma(acc[0][g], A[1][0], A[1][1], A[1][2], A[1][3], xa.z, xa.w);
        mma(acc[1][g], B[1][0], B[1][1], B[1][2], B[1][3], xa.z, xa.w);
        mma(acc[0][g], A[2][0], A[2][1], A[2][2], A[2][3], xb.x, xb.y);
        mma(acc[1][g], B[2][0], B[2][1], B[2][2], B[2][3], xb.x, xb.y);
        mma(acc[0][g], A[3][0], A[3][1], A[3][2], A[3][3], xb.z, xb.w);
        mma(acc[1][g], B[3][0], B[3][1], B[3][2], B[3][3], xb.z, xb.w);
      }
    }
  }
  const float gs = GS[e] * 128.0f;
  float w1v[4];
  if (MODE == 2) {
#pragma unroll
    for (int i = 0; i < 4; ++i) w1v[i] = bf2f(nw1[t0 * 16 + r0 + 8 * i]);
  }
#pragma unroll
  for (int g = 0; g < G; ++g) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int tk = g * 8 + c2 + i;
      float ss = 0.f;
      if (tk < len) {
        const size_t prow = (size_t)(start + tk) * KD;
        if (MODE == 1) {
          u16* o = inter + prow;  // gate, up and their SiLU product rounded to BF16 as in SGLang
          int o0 = nt * 16 + r0, o1 = o0 + 8;
          if (PERM) {  // feature f at (f & ~63) + linv(f & 63), linv(p) = 16 ((p >> 2) & 3) + 2 (p >> 4) + (p & 1) + 8 ((p >> 1) & 1)
            o0 = (o0 & ~63) + 16 * ((o0 >> 2) & 3) + 2 * ((o0 & 63) >> 4) + (o0 & 1) + 8 * ((o0 >> 1) & 1);
            o1 = (o1 & ~63) + 16 * ((o1 >> 2) & 3) + 2 * ((o1 & 63) >> 4) + (o1 & 1) + 8 * ((o1 >> 1) & 1);
          }
          float gt = bf2f(f2bf(acc[0][g][i] * gs)), up = bf2f(f2bf(acc[1][g][i] * gs));
          o[o0] = f2bf(silu_e(gt) * up);
          gt = bf2f(f2bf(acc[0][g][2 + i] * gs)); up = bf2f(f2bf(acc[1][g][2 + i] * gs));
          o[o1] = f2bf(silu_e(gt) * up);
        } else {
          u16* o = Y + prow + t0 * 16 + r0;  // y rounded to BF16 as in SGLang; z = y * bf16(1 + w) in FP32
          const u16 y0 = f2bf(acc[0][g][i] * gs), y1 = f2bf(acc[0][g][2 + i] * gs);
          const u16 y2 = f2bf(acc[1][g][i] * gs), y3 = f2bf(acc[1][g][2 + i] * gs);
          o[0] = y0; o[8] = y1; o[16] = y2; o[24] = y3;
          const float z0 = bf2f(y0) * w1v[0], z1 = bf2f(y1) * w1v[1], z2 = bf2f(y2) * w1v[2], z3 = bf2f(y3) * w1v[3];
          ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
        }
      }
      if (MODE == 2) {  // sum over the 8 lanes holding this token's rows
        ss += __shfl_xor_sync(0xffffffffu, ss, 4);
        ss += __shfl_xor_sync(0xffffffffu, ss, 8);
        ss += __shfl_xor_sync(0xffffffffu, ss, 16);
        if (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);
      }
    }
  }
  __syncthreads();
  if (MODE == 1 && done && tid == 0) publish_e(done + u);  // publish: this CTA's tile of unit u is written
}

// Persistent CTAs taking items (unit x CTA tile, units largest first) round-robin, as moe_gemm; the host launches the
// down GEMM with one CTA per possible item instead, so the hardware hands freed slots to the next item.
template <int MODE, int ST, bool FASTS, bool PERM, int SC, int OPQ>
__global__ void __launch_bounds__(128) moe_gb(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,
    u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq, const u16* __restrict__ nw1,
    int* __restrict__ done, int need) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  constexpr int NC = MODE == 1 ? 64 : 32;
  if (MODE == 1) griddep_wait();  // routing tables from moe_prep
  griddep_launch();
  const int total = nunits[0] * NC;
  bool first = MODE == 2;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    gb_item<MODE, ST, FASTS, PERM, SC, OPQ>(item / NC, item % NC, first, Wb, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,
                                   done, need);
    first = false;
  }
  if (first && !done) griddep_wait();
}
"""


def _wgmma_fn(n: int) -> str:
    """CUDA source of wg<n>: d[64 x n] += A[64 x 16] (registers, m16n8k16 fragment layout per warp) * B[n x 16]
    (shared-memory descriptor), FP32 accumulate."""
    k = n // 2
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(k))
    regs = ",".join(f"%{i}" for i in range(k))
    return (f"__device__ __forceinline__ void wg{n}(float* d, const u32* a, u64 b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"\n'
            f'    "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, '
            f'{{%{k},%{k + 1},%{k + 2},%{k + 3}}}, %{k + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f'    : {outs}\n    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));\n}}\n')


# moe_gw (sm_90a): the down GEMM from GW_MIN tokens. moe_gb's items, weights and decode, but warpgroup MMAs
# m64n(8 NG)k16: the 4 warps' decoded fragments (64 rows) are the register A operand, the unit's intermediate rows the
# shared-memory B operand (K-major, 128B swizzle; cp.async'd, then fence.proxy.async). The gate/up GEMM (moe_gb, PERM)
# wrote the intermediate in the fragments' K order. NG = token groups of 8 (the kernel dispatches on the unit's size).
_SRC_W = _SRC_B + r"""
typedef unsigned long long u64;
__device__ __forceinline__ u64 wg_desc(u32 a) {  // K-major, 128B swizzle, 8-row groups 1024 B apart
  return (u64)((a & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" :: "n"(N) : "memory"); }
""" + "".join(_wgmma_fn(n) for n in (8, 16, 24, 32, 40, 48, 56, 64)) + r"""
template <int N> __device__ __forceinline__ void wgn(float* d, const u32* a, u64 b) {
  if constexpr (N == 8) wg8(d, a, b);
  else if constexpr (N == 16) wg16(d, a, b);
  else if constexpr (N == 24) wg24(d, a, b);
  else if constexpr (N == 32) wg32(d, a, b);
  else if constexpr (N == 40) wg40(d, a, b);
  else if constexpr (N == 48) wg48(d, a, b);
  else if constexpr (N == 56) wg56(d, a, b);
  else wg64(d, a, b);
}
// keep the compiler from moving accumulator accesses across wgmma issue / wait points (else ptxas serializes)
template <int R> __device__ __forceinline__ void wg_pin(float (&acc)[2][R]) {
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int i = 0; i < R; ++i) asm volatile("" : "+f"(acc[t][i]) :: "memory");
}

template <int ST, bool FASTS, int NG, int SC, int OPQ, bool GU = false, bool PERM = false, bool KH = false,
          bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0, bool KSV = false, bool CG = false, int VEC = 0, int NSM = 8, bool PBDV = false, bool EVFP = false, int PK = 0>  // arch2 GWS-PEEK: PK 1 / 2 = the K-half tail's ticket peek; moe-mech PBDV: PBD-V32 (own W words before the per-step barrier; v32 kernels only). fresh-layer NM2 TVEC: VEC bit 2 = proj-midm's DN-VEC (staged 16-B Y stores). moe-mech CG: table reads via __ldcg (PAIR4-S K1, no PDL wait; default off). moescale KSV: vector-major K-half partials. box3 KD2 (moescale build): bit 1 R / 2 H / 4 X. GWS: box3 GW-STRIDE (warp-major weight copy); D8: box3 DEC8; GU: gate/up item; KH: K-split half (lab ksp); MS1: moe-mech NG1 steps on mma.sync
__device__ __forceinline__ void gw_item(const int u, const int ct, const bool pdl_wait, const unsigned char* __restrict__ Wb,
    const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, unsigned char* smem, int* __restrict__ done, int need,
    const int* __restrict__ stok = nullptr, u16* __restrict__ inter = nullptr, const int kh = 0, const int ts = 0,
    const int ksr = 1, float* __restrict__ kpart = nullptr, int* __restrict__ ktick = nullptr, const int plen = 0) {  // plen: PAIR4 item length (NG > 4)
  constexpr int XSB = NG > 4 ? 8192 : 4096, XCH = NG > 4 ? 4 : 2, NCT = GU ? 64 : 32, R = 4 * NG;  // PAIR4: 64 token rows at NG > 4
  constexpr bool MS = MS1 && NG == 1;  // moe-mech MS1: mma.sync + ldmatrix, no async proxy, so no proxy fence
  constexpr bool KP = KD2 & 8, KR = (KD2 & 1) || KP, KHO = KD2 & 2, KX = (KD2 & 4) && NG <= 2;  // box3 KD2 R / H / X / P
  constexpr int NST = KH ? NSTEP / 2 : NSTEP;  // lab ksp: K steps of this item
  const int k0 = KH ? kh * (NSTEP / 2) : 0;      // lab ksp: first K step
  const u32 xsm = (u32)__cvta_generic_to_shared(smem);     // [ST][32 rows x 128 B, swizzled], 1024-aligned
  unsigned char* wsb = smem + ST * XSB;                    // [ST][GB_SS]
  const u32 wbase = xsm + ST * XSB;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = lane >> 2, c2 = (lane & 3) * 2;
  const unsigned char* wq = wsb + warp * GB_WS + lane * 16;
  const unsigned char* wsv = wsb + warp * GB_WS + 1024 + lane * 4;
  const u32 wsm = wbase + warp * GB_WS + lane * 16, ssm = wbase + warp * GB_WS + 1024 + lane * 4;
  const int e = CG ? __ldcg(units + 3 * u) : units[3 * u], start = CG ? __ldcg(units + 3 * u + 1) : units[3 * u + 1],
            len = NG > 4 ? plen : (CG ? __ldcg(units + 3 * u + 2) : units[3 * u + 2]);  // PAIR4: both units' rows; CG: __ldcg
  u64p pol_ef, pol_nm;  // moescale EVF D: evict_first only for a sole-reader expert
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_nm));
  const bool sole = ((EVFP && NG > 4) ? len < 64 : len < 32) && (u == 0 || (CG ? __ldcg(units + 3 * (u - 1)) : units[3 * (u - 1)]) != e);
  const u64p polw = sole ? pol_ef : pol_nm;
  const int nt = ct * 4 + warp, t0 = 2 * nt;
  const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * 64 * GB_SS;
  constexpr int WSTEP = GWS ? GB_WS : GB_SS;  // box3 GW-STRIDE: in the warp-major copy a warp's K steps are 1152 B apart
  constexpr int WCW = GWS ? GS_CW : 0, WCS = GWS ? GS_CS : 0;  // GW-STRIDE: centred per-pass bases
  const unsigned char* wl = wg + warp * (GWS ? 64 * GB_WS : GB_WS) + lane * 16 + k0 * WSTEP;
  const unsigned char* wls = wg + warp * (GWS ? 64 * GB_WS : GB_WS) + 1024 + lane * 4 + k0 * WSTEP;
  const u16* xsrc[XCH];
  u32 xdst[XCH];
  bool xok[XCH];
#pragma unroll
  for (int i = 0; i < XCH; ++i) {  // 16-B chunk ch of row `row` goes to chunk ch ^ (row & 7) (128B swizzle)
    const int idx = tid + 128 * i, row = idx >> 3, ch = idx & 7;
    xok[i] = row < len;
    xsrc[i] = X + (size_t)(GU ? (xok[i] ? (CG ? __ldcg(stok + start + row) : stok[start + row]) : 0) : start + (xok[i] ? row : 0)) * KD + k0 * 64 + ch * 8;
    xdst[i] = xsm + row * 128 + ((ch ^ (row & 7)) << 4);
  }
  auto load_x = [&](int buf, int step) {
#pragma unroll
    for (int i = 0; i < (KX ? 1 : XCH); ++i)  // box3 KD2 X: rows 16-31 exist only at NG > 2; PAIR4: rows 32-63 at NG > 4
      if (xok[i]) cp16(xdst[i] + buf * XSB, xsrc[i] + step * 64, 16);
  };
  auto load_w = [&](int buf, int step) {
    cp16h(wsm + buf * GB_SS, wl + step * WSTEP, polw);
    cp16h(wsm + buf * GB_SS + 512, wl + step * WSTEP + 512, polw);
    cp4h(ssm + buf * GB_SS, wls + step * WSTEP, polw);
  };
  if constexpr (GU) {  // gate/up: weights and token rows together (moe_gwu waited for moe_prep)
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) { load_w(s, s); load_x(s, s); cp_commit(); }
  } else {
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) { load_w(s, s); cp_commit(); }  // weights first, then wait for the intermediate
  if (done) {
    if (tid == 0) {
      int v;
      while (true) {
        asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(done + u) : "memory");
        if (v >= need) break;
        __nanosleep(32);
      }
    }
    __syncthreads();
  } else if (pdl_wait) griddep_wait();
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) load_x(s, s);
  cp_commit();
  }
  float acc[2][R];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int i = 0; i < R; ++i) acc[t][i] = 0.f;
  wg_pin<R>(acc);
  u32 xd[XCH], k16 = blockDim.x >> 3;
#pragma unroll
  for (int i = 0; i < XCH; ++i) xd[i] = xdst[i];
  if constexpr (XCH == 4) { if (OPQ) asm("" : "+r"(xd[0]), "+r"(xd[1]), "+r"(xd[2]), "+r"(xd[3]), "+r"(k16)); }
  else { if (OPQ) asm("" : "+r"(xd[0]), "+r"(xd[1]), "+r"(k16)); }
  u32 k64 = k16 << 2;  // decn / dec2n's second run-time multiplier (opaque: no (q * k16) << 2 on the ALU pipe)
  asm("" : "+r"(k64));
  u32 kc = 0;  // box3 DEC8: dec8's run-time 4228 (one IMAD, no shift chain)
  if constexpr (D8) { kc = k16 * 264u + 4u; asm("" : "+r"(kc)); }
  if constexpr (KHO) {  // box3 KD2 H: step 0's wait + proxy fence, before the pass loop (same order)
  if (!GU) cp_wait<0>(); else cp_wait<ST - 2>();
  if constexpr (!MS) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
  }
  if constexpr (KR) {
  static_assert(NST % ST == 0, "box3 KD2 R: whole passes");
  for (int s0 = 0; s0 < NST - ST; s0 += ST) {  // box3 KD2 R: the main loop, no refill guard
    const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;
    const u16 *xb0 = xsrc[0] + (s0 + ST - 1) * 64, *xb1 = xsrc[1] + (s0 + ST - 1) * 64;
    const u16 *xb2 = xsrc[XCH > 2 ? 2 : 0] + (s0 + ST - 1) * 64, *xb3 = xsrc[XCH > 3 ? 3 : 0] + (s0 + ST - 1) * 64;  // PAIR4 (NG > 4)
    if constexpr (KX) { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0)); }  // box3 KD2 X: no xb1 at NG <= 2
    else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); if constexpr (XCH == 4) { if (OPQ) asm("" : "+l"(xb2), "+l"(xb3)); } }
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if constexpr (!KHO) {  // box3 KD2 H moves this block before the pass loop
      if (step == 0) {  // box1 ef: stage 0 here; stage s+1 is waited + fenced right after step s's WGMMA issue
        if (!GU) cp_wait<0>(); else cp_wait<ST - 2>();
        if constexpr (!MS) {  // moe-mech MS1: NG1 items read X only through ldmatrix (generic proxy)
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's cp.async rows -> async proxy
        }
      }
      }
      if constexpr (!PBDV) __syncthreads();  // moe-mech PBD-V32: with PBDV, this thread's own cp.async words are read first
      const uint4 q0 = *(const uint4*)(wq + buf * GB_SS);
      const uint4 q1 = *(const uint4*)(wq + buf * GB_SS + 512);
      const u32 sv = *(const u32*)(wsv + buf * GB_SS);
      if constexpr (PBDV) __syncthreads();
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (OPQ) {
        if (true) {  // box3 KD2 R: every pass but the last refills each step
          cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);
          cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);
          cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);
          if (xok[0]) cp16(xd[0] + lb * XSB, xb0 + buf * 64, 16);
          if (!KX && xok[1]) cp16(xd[1] + lb * XSB, xb1 + buf * 64, 16);  // box3 KD2 X
          if constexpr (XCH == 4) {  // PAIR4: rows 32-63
            if (xok[XCH > 2 ? 2 : 0]) cp16(xd[XCH > 2 ? 2 : 0] + lb * XSB, xb2 + buf * 64, 16);
            if (xok[XCH > 3 ? 3 : 0]) cp16(xd[XCH > 3 ? 3 : 0] + lb * XSB, xb3 + buf * 64, 16);
          }
        }
      } else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      if constexpr (NG >= NSM && FASTS && SC == 2 && !MS) {  // moe-mech NG8-S: per-k16-slice decode -> RS wgmma, two slice buffers
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
        const u32 qa[4] = {q0.x, q0.y, q0.z, q0.w}, qb[4] = {q1.x, q1.y, q1.z, q1.w};
        u32 F[2][2][4];  // [slice buffer][gate, up][4]
        const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));  // box3 V1t: the descriptor low word as a 32-bit add
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (D8) {
            dec8(qa[j], sa, kc, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
            dec8(qb[j], sb, kc, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
          } else {
            dec2n(qa[j], sa, k16, k64, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
            dec2n(qb[j], sb, k16, k64, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
          }
          wg_fence();
          wgn<8 * NG>(acc[0], F[j & 1][0], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
          wgn<8 * NG>(acc[1], F[j & 1][1], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
          wg_commit();
          if (j >= 1 && j < 3) wg_wait<1>();  // slice j - 1's MMAs retired: its buffer takes slice j + 1
        }
        if (step + 1 < NST) {  // box1 ef: stage step+1's own copies done, then the proxy fence, under this step's MMAs
          cp_wait<ST - 2>();
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        wg_wait<0>();
        wg_pin<R>(acc);
      } else {
      u32 A[4][4], B[4][4];
      if (FASTS && SC == 2) {
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
        if constexpr (D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
        if constexpr (D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS && SC == 1) scale4_rt(sv, OPQ ? k16 : blockDim.x >> 3, sa0, sa1, sb0, sb1);
        else if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
      }
      if constexpr (MS) {  // moe-mech MS1: NG1 steps as mma.sync on ldmatrix'd X (generic proxy end to end)
#pragma unroll
        for (int jj = 0; jj < 4; jj += 2) {  // k16 slices jj, jj + 1 = 16-B chunks 2jj .. 2jj + 3 of X rows 0-7
          const int xrow = lane & 7, xch = 2 * jj + (lane >> 3);  // lane i addresses row i & 7 of matrix i >> 3
          u32 b0, b1, b2, b3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                       : "r"(xsm + buf * XSB + xrow * 128 + ((xch ^ (xrow & 7)) << 4)) : "memory");
          mma(acc[0], A[jj][0], A[jj][1], A[jj][2], A[jj][3], b0, b1);
          mma(acc[1], B[jj][0], B[jj][1], B[jj][2], B[jj][3], b0, b1);
          mma(acc[0], A[jj + 1][0], A[jj + 1][1], A[jj + 1][2], A[jj + 1][3], b2, b3);
          mma(acc[1], B[jj + 1][0], B[jj + 1][1], B[jj + 1][2], B[jj + 1][3], b2, b3);
        }
        if (step + 1 < NST) cp_wait<ST - 2>();  // stage step+1's own copies; the next step's barrier publishes them
      } else {
      const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));  // box3 V1t: the descriptor low word as a 32-bit add
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
      wg_commit();
      if (step + 1 < NST) {  // box1 ef: stage step+1's own copies done, then the proxy fence, under this step's MMAs
        cp_wait<ST - 2>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's cp.async rows -> async proxy
      }
      wg_wait<0>();
      wg_pin<R>(acc);
      }
      }
    }
  }
  if constexpr (KP) {  // box3 KD2 P: the last pass, peeled unrolled, constant s0
    const int s0 = NST - ST;
    const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;
    const u16 *xb0 = xsrc[0] + (s0 + ST - 1) * 64, *xb1 = xsrc[1] + (s0 + ST - 1) * 64;
    const u16 *xb2 = xsrc[XCH > 2 ? 2 : 0] + (s0 + ST - 1) * 64, *xb3 = xsrc[XCH > 3 ? 3 : 0] + (s0 + ST - 1) * 64;  // PAIR4 (NG > 4)
    if constexpr (KX) { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0)); }  // box3 KD2 X: no xb1 at NG <= 2
    else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); if constexpr (XCH == 4) { if (OPQ) asm("" : "+l"(xb2), "+l"(xb3)); } }
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if constexpr (!KHO) {  // box3 KD2 H moves this block before the pass loop
      if (step == 0) {  // box1 ef: stage 0 here; stage s+1 is waited + fenced right after step s's WGMMA issue
        if (!GU) cp_wait<0>(); else cp_wait<ST - 2>();
        if constexpr (!MS) {  // moe-mech MS1: NG1 items read X only through ldmatrix (generic proxy)
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's cp.async rows -> async proxy
        }
      }
      }
      if constexpr (!PBDV) __syncthreads();  // moe-mech PBD-V32: with PBDV, this thread's own cp.async words are read first
      const uint4 q0 = *(const uint4*)(wq + buf * GB_SS);
      const uint4 q1 = *(const uint4*)(wq + buf * GB_SS + 512);
      const u32 sv = *(const u32*)(wsv + buf * GB_SS);
      if constexpr (PBDV) __syncthreads();
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (OPQ) {
        if (buf == 0) {  // box3 KD2 P: the peeled last pass refills only its first step (ls = NST - 1)
          cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);
          cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);
          cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);
          if (xok[0]) cp16(xd[0] + lb * XSB, xb0 + buf * 64, 16);
          if (!KX && xok[1]) cp16(xd[1] + lb * XSB, xb1 + buf * 64, 16);  // box3 KD2 X
          if constexpr (XCH == 4) {  // PAIR4: rows 32-63
            if (xok[XCH > 2 ? 2 : 0]) cp16(xd[XCH > 2 ? 2 : 0] + lb * XSB, xb2 + buf * 64, 16);
            if (xok[XCH > 3 ? 3 : 0]) cp16(xd[XCH > 3 ? 3 : 0] + lb * XSB, xb3 + buf * 64, 16);
          }
        }
      } else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      if constexpr (NG >= NSM && FASTS && SC == 2 && !MS) {  // moe-mech NG8-S: per-k16-slice decode -> RS wgmma, two slice buffers
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
        const u32 qa[4] = {q0.x, q0.y, q0.z, q0.w}, qb[4] = {q1.x, q1.y, q1.z, q1.w};
        u32 F[2][2][4];  // [slice buffer][gate, up][4]
        const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));  // box3 V1t: the descriptor low word as a 32-bit add
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (D8) {
            dec8(qa[j], sa, kc, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
            dec8(qb[j], sb, kc, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
          } else {
            dec2n(qa[j], sa, k16, k64, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
            dec2n(qb[j], sb, k16, k64, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
          }
          wg_fence();
          wgn<8 * NG>(acc[0], F[j & 1][0], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
          wgn<8 * NG>(acc[1], F[j & 1][1], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
          wg_commit();
          if (j >= 1 && j < 3) wg_wait<1>();  // slice j - 1's MMAs retired: its buffer takes slice j + 1
        }
        if (step + 1 < NST) {  // box1 ef: stage step+1's own copies done, then the proxy fence, under this step's MMAs
          cp_wait<ST - 2>();
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        wg_wait<0>();
        wg_pin<R>(acc);
      } else {
      u32 A[4][4], B[4][4];
      if (FASTS && SC == 2) {
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
        if constexpr (D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
        if constexpr (D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS && SC == 1) scale4_rt(sv, OPQ ? k16 : blockDim.x >> 3, sa0, sa1, sb0, sb1);
        else if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
      }
      if constexpr (MS) {  // moe-mech MS1: NG1 steps as mma.sync on ldmatrix'd X (generic proxy end to end)
#pragma unroll
        for (int jj = 0; jj < 4; jj += 2) {  // k16 slices jj, jj + 1 = 16-B chunks 2jj .. 2jj + 3 of X rows 0-7
          const int xrow = lane & 7, xch = 2 * jj + (lane >> 3);  // lane i addresses row i & 7 of matrix i >> 3
          u32 b0, b1, b2, b3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                       : "r"(xsm + buf * XSB + xrow * 128 + ((xch ^ (xrow & 7)) << 4)) : "memory");
          mma(acc[0], A[jj][0], A[jj][1], A[jj][2], A[jj][3], b0, b1);
          mma(acc[1], B[jj][0], B[jj][1], B[jj][2], B[jj][3], b0, b1);
          mma(acc[0], A[jj + 1][0], A[jj + 1][1], A[jj + 1][2], A[jj + 1][3], b2, b3);
          mma(acc[1], B[jj + 1][0], B[jj + 1][1], B[jj + 1][2], B[jj + 1][3], b2, b3);
        }
        if (step + 1 < NST) cp_wait<ST - 2>();  // stage step+1's own copies; the next step's barrier publishes them
      } else {
      const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));  // box3 V1t: the descriptor low word as a 32-bit add
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
      wg_commit();
      if (step + 1 < NST) {  // box1 ef: stage step+1's own copies done, then the proxy fence, under this step's MMAs
        cp_wait<ST - 2>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's cp.async rows -> async proxy
      }
      wg_wait<0>();
      wg_pin<R>(acc);
      }
      }
    }
  } else {  // box3 KD2 R: the last pass, peeled
    int s0 = NST - ST;
    asm("" : "+r"(s0));  // opaque: no tail addresses held over the main loop
    const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;
    const u16 *xb0 = xsrc[0] + (s0 + ST - 1) * 64, *xb1 = xsrc[1] + (s0 + ST - 1) * 64;
    const u16 *xb2 = xsrc[XCH > 2 ? 2 : 0] + (s0 + ST - 1) * 64, *xb3 = xsrc[XCH > 3 ? 3 : 0] + (s0 + ST - 1) * 64;  // PAIR4 (NG > 4)
    if constexpr (KX) { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0)); }  // box3 KD2 X: no xb1 at NG <= 2
    else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); if constexpr (XCH == 4) { if (OPQ) asm("" : "+l"(xb2), "+l"(xb3)); } }
#pragma unroll 1
    for (int buf = 0; buf < ST; ++buf) {  // box3 KD2 R: the tail rolled
      const int step = s0 + buf;
      if constexpr (!KHO) {  // box3 KD2 H moves this block before the pass loop
      if (step == 0) {  // box1 ef: stage 0 here; stage s+1 is waited + fenced right after step s's WGMMA issue
        if (!GU) cp_wait<0>(); else cp_wait<ST - 2>();
        if constexpr (!MS) {  // moe-mech MS1: NG1 items read X only through ldmatrix (generic proxy)
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's cp.async rows -> async proxy
        }
      }
      }
      if constexpr (!PBDV) __syncthreads();  // moe-mech PBD-V32: with PBDV, this thread's own cp.async words are read first
      const uint4 q0 = *(const uint4*)(wq + buf * GB_SS);
      const uint4 q1 = *(const uint4*)(wq + buf * GB_SS + 512);
      const u32 sv = *(const u32*)(wsv + buf * GB_SS);
      if constexpr (PBDV) __syncthreads();
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (OPQ) {
        if (buf == 0) {  // box3 KD2 P: the peeled last pass refills only its first step (ls = NST - 1)
          cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);
          cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);
          cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);
          if (xok[0]) cp16(xd[0] + lb * XSB, xb0 + buf * 64, 16);
          if (!KX && xok[1]) cp16(xd[1] + lb * XSB, xb1 + buf * 64, 16);  // box3 KD2 X
          if constexpr (XCH == 4) {  // PAIR4: rows 32-63
            if (xok[XCH > 2 ? 2 : 0]) cp16(xd[XCH > 2 ? 2 : 0] + lb * XSB, xb2 + buf * 64, 16);
            if (xok[XCH > 3 ? 3 : 0]) cp16(xd[XCH > 3 ? 3 : 0] + lb * XSB, xb3 + buf * 64, 16);
          }
        }
      } else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      if constexpr (NG >= NSM && FASTS && SC == 2 && !MS) {  // moe-mech NG8-S: per-k16-slice decode -> RS wgmma, two slice buffers
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
        const u32 qa[4] = {q0.x, q0.y, q0.z, q0.w}, qb[4] = {q1.x, q1.y, q1.z, q1.w};
        u32 F[2][2][4];  // [slice buffer][gate, up][4]
        const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));  // box3 V1t: the descriptor low word as a 32-bit add
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (D8) {
            dec8(qa[j], sa, kc, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
            dec8(qb[j], sb, kc, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
          } else {
            dec2n(qa[j], sa, k16, k64, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
            dec2n(qb[j], sb, k16, k64, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
          }
          wg_fence();
          wgn<8 * NG>(acc[0], F[j & 1][0], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
          wgn<8 * NG>(acc[1], F[j & 1][1], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
          wg_commit();
          if (j >= 1 && j < 3) wg_wait<1>();  // slice j - 1's MMAs retired: its buffer takes slice j + 1
        }
        if (step + 1 < NST) {  // box1 ef: stage step+1's own copies done, then the proxy fence, under this step's MMAs
          cp_wait<ST - 2>();
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        wg_wait<0>();
        wg_pin<R>(acc);
      } else {
      u32 A[4][4], B[4][4];
      if (FASTS && SC == 2) {
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
        if constexpr (D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
        if constexpr (D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS && SC == 1) scale4_rt(sv, OPQ ? k16 : blockDim.x >> 3, sa0, sa1, sb0, sb1);
        else if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
      }
      if constexpr (MS) {  // moe-mech MS1: NG1 steps as mma.sync on ldmatrix'd X (generic proxy end to end)
#pragma unroll
        for (int jj = 0; jj < 4; jj += 2) {  // k16 slices jj, jj + 1 = 16-B chunks 2jj .. 2jj + 3 of X rows 0-7
          const int xrow = lane & 7, xch = 2 * jj + (lane >> 3);  // lane i addresses row i & 7 of matrix i >> 3
          u32 b0, b1, b2, b3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                       : "r"(xsm + buf * XSB + xrow * 128 + ((xch ^ (xrow & 7)) << 4)) : "memory");
          mma(acc[0], A[jj][0], A[jj][1], A[jj][2], A[jj][3], b0, b1);
          mma(acc[1], B[jj][0], B[jj][1], B[jj][2], B[jj][3], b0, b1);
          mma(acc[0], A[jj + 1][0], A[jj + 1][1], A[jj + 1][2], A[jj + 1][3], b2, b3);
          mma(acc[1], B[jj + 1][0], B[jj + 1][1], B[jj + 1][2], B[jj + 1][3], b2, b3);
        }
        if (step + 1 < NST) cp_wait<ST - 2>();  // stage step+1's own copies; the next step's barrier publishes them
      } else {
      const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));  // box3 V1t: the descriptor low word as a 32-bit add
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
      wg_commit();
      if (step + 1 < NST) {  // box1 ef: stage step+1's own copies done, then the proxy fence, under this step's MMAs
        cp_wait<ST - 2>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's cp.async rows -> async proxy
      }
      wg_wait<0>();
      wg_pin<R>(acc);
      }
      }
    }
  }
  } else {
  for (int s0 = 0; s0 < NST; s0 += ST) {
    const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;
    const u16 *xb0 = xsrc[0] + (s0 + ST - 1) * 64, *xb1 = xsrc[1] + (s0 + ST - 1) * 64;
    const u16 *xb2 = xsrc[XCH > 2 ? 2 : 0] + (s0 + ST - 1) * 64, *xb3 = xsrc[XCH > 3 ? 3 : 0] + (s0 + ST - 1) * 64;  // PAIR4 (NG > 4)
    if constexpr (KX) { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0)); }  // box3 KD2 X: no xb1 at NG <= 2
    else { if (OPQ) asm("" : "+l"(wb), "+l"(wbs), "+l"(xb0), "+l"(xb1)); if constexpr (XCH == 4) { if (OPQ) asm("" : "+l"(xb2), "+l"(xb3)); } }
#pragma unroll
    for (int buf = 0; buf < ST; ++buf) {
      const int step = s0 + buf;
      if constexpr (!KHO) {  // box3 KD2 H moves this block before the pass loop
      if (step == 0) {  // box1 ef: stage 0 here; stage s+1 is waited + fenced right after step s's WGMMA issue
        if (!GU) cp_wait<0>(); else cp_wait<ST - 2>();
        if constexpr (!MS) {  // moe-mech MS1: NG1 items read X only through ldmatrix (generic proxy)
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's cp.async rows -> async proxy
        }
      }
      }
      if constexpr (!PBDV) __syncthreads();  // moe-mech PBD-V32: with PBDV, this thread's own cp.async words are read first
      const uint4 q0 = *(const uint4*)(wq + buf * GB_SS);
      const uint4 q1 = *(const uint4*)(wq + buf * GB_SS + 512);
      const u32 sv = *(const u32*)(wsv + buf * GB_SS);
      if constexpr (PBDV) __syncthreads();
      const int ls = step + ST - 1, lb = (buf + ST - 1) % ST;
      if (OPQ) {
        if ((buf == 0 || s0 + ST < NST) && (NST % ST == 0 || ls < NST)) {  // = ls < NSTEP, one predicate per block
          cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);
          cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);
          cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);
          if (xok[0]) cp16(xd[0] + lb * XSB, xb0 + buf * 64, 16);
          if (!KX && xok[1]) cp16(xd[1] + lb * XSB, xb1 + buf * 64, 16);  // box3 KD2 X
          if constexpr (XCH == 4) {  // PAIR4: rows 32-63
            if (xok[XCH > 2 ? 2 : 0]) cp16(xd[XCH > 2 ? 2 : 0] + lb * XSB, xb2 + buf * 64, 16);
            if (xok[XCH > 3 ? 3 : 0]) cp16(xd[XCH > 3 ? 3 : 0] + lb * XSB, xb3 + buf * 64, 16);
          }
        }
      } else if (ls < NST) { load_w(lb, ls); load_x(lb, ls); }
      cp_commit();
      if constexpr (NG >= NSM && FASTS && SC == 2 && !MS) {  // moe-mech NG8-S: per-k16-slice decode -> RS wgmma, two slice buffers
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
        const u32 qa[4] = {q0.x, q0.y, q0.z, q0.w}, qb[4] = {q1.x, q1.y, q1.z, q1.w};
        u32 F[2][2][4];  // [slice buffer][gate, up][4]
        const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));  // box3 V1t: the descriptor low word as a 32-bit add
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          if constexpr (D8) {
            dec8(qa[j], sa, kc, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
            dec8(qb[j], sb, kc, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
          } else {
            dec2n(qa[j], sa, k16, k64, F[j & 1][0][0], F[j & 1][0][1], F[j & 1][0][2], F[j & 1][0][3]);
            dec2n(qb[j], sb, k16, k64, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);
          }
          wg_fence();
          wgn<8 * NG>(acc[0], F[j & 1][0], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
          wgn<8 * NG>(acc[1], F[j & 1][1], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
          wg_commit();
          if (j >= 1 && j < 3) wg_wait<1>();  // slice j - 1's MMAs retired: its buffer takes slice j + 1
        }
        if (step + 1 < NST) {  // box1 ef: stage step+1's own copies done, then the proxy fence, under this step's MMAs
          cp_wait<ST - 2>();
          asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
        }
        wg_wait<0>();
        wg_pin<R>(acc);
      } else {
      u32 A[4][4], B[4][4];
      if (FASTS && SC == 2) {
        u32 sa, sb;
        scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);
        if constexpr (D8) dec8(q1.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else dec2n(q1.x, sb, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (D8) dec8(q1.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else dec2n(q1.y, sb, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (D8) dec8(q1.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else dec2n(q1.z, sb, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (D8) dec8(q1.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else dec2n(q1.w, sb, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
        if constexpr (D8) dec8(q0.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else dec2n(q0.x, sa, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (D8) dec8(q0.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else dec2n(q0.y, sa, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (D8) dec8(q0.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else dec2n(q0.z, sa, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (D8) dec8(q0.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else dec2n(q0.w, sa, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
      } else {
        u32 sa0, sa1, sb0, sb1;
        if (FASTS && SC == 1) scale4_rt(sv, OPQ ? k16 : blockDim.x >> 3, sa0, sa1, sb0, sb1);
        else if (FASTS) scale4_fast(sv, sa0, sa1, sb0, sb1);
        else { scale2(sv, sa0, sa1); scale2(sv >> 16, sb0, sb1); }
        if constexpr (D8) dec8s(q0.x, sa0, sa1, kc, A[0][0], A[0][1], A[0][2], A[0][3]); else decn(q0.x, sa0, sa1, k16, k64, A[0][0], A[0][1], A[0][2], A[0][3]);
        if constexpr (D8) dec8s(q0.y, sa0, sa1, kc, A[1][0], A[1][1], A[1][2], A[1][3]); else decn(q0.y, sa0, sa1, k16, k64, A[1][0], A[1][1], A[1][2], A[1][3]);
        if constexpr (D8) dec8s(q0.z, sa0, sa1, kc, A[2][0], A[2][1], A[2][2], A[2][3]); else decn(q0.z, sa0, sa1, k16, k64, A[2][0], A[2][1], A[2][2], A[2][3]);
        if constexpr (D8) dec8s(q0.w, sa0, sa1, kc, A[3][0], A[3][1], A[3][2], A[3][3]); else decn(q0.w, sa0, sa1, k16, k64, A[3][0], A[3][1], A[3][2], A[3][3]);
        if constexpr (D8) dec8s(q1.x, sb0, sb1, kc, B[0][0], B[0][1], B[0][2], B[0][3]); else decn(q1.x, sb0, sb1, k16, k64, B[0][0], B[0][1], B[0][2], B[0][3]);
        if constexpr (D8) dec8s(q1.y, sb0, sb1, kc, B[1][0], B[1][1], B[1][2], B[1][3]); else decn(q1.y, sb0, sb1, k16, k64, B[1][0], B[1][1], B[1][2], B[1][3]);
        if constexpr (D8) dec8s(q1.z, sb0, sb1, kc, B[2][0], B[2][1], B[2][2], B[2][3]); else decn(q1.z, sb0, sb1, k16, k64, B[2][0], B[2][1], B[2][2], B[2][3]);
        if constexpr (D8) dec8s(q1.w, sb0, sb1, kc, B[3][0], B[3][1], B[3][2], B[3][3]); else decn(q1.w, sb0, sb1, k16, k64, B[3][0], B[3][1], B[3][2], B[3][3]);
      }
      if constexpr (MS) {  // moe-mech MS1: NG1 steps as mma.sync on ldmatrix'd X (generic proxy end to end)
#pragma unroll
        for (int jj = 0; jj < 4; jj += 2) {  // k16 slices jj, jj + 1 = 16-B chunks 2jj .. 2jj + 3 of X rows 0-7
          const int xrow = lane & 7, xch = 2 * jj + (lane >> 3);  // lane i addresses row i & 7 of matrix i >> 3
          u32 b0, b1, b2, b3;
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                       : "=r"(b0), "=r"(b1), "=r"(b2), "=r"(b3)
                       : "r"(xsm + buf * XSB + xrow * 128 + ((xch ^ (xrow & 7)) << 4)) : "memory");
          mma(acc[0], A[jj][0], A[jj][1], A[jj][2], A[jj][3], b0, b1);
          mma(acc[1], B[jj][0], B[jj][1], B[jj][2], B[jj][3], b0, b1);
          mma(acc[0], A[jj + 1][0], A[jj + 1][1], A[jj + 1][2], A[jj + 1][3], b2, b3);
          mma(acc[1], B[jj + 1][0], B[jj + 1][1], B[jj + 1][2], B[jj + 1][3], b2, b3);
        }
        if (step + 1 < NST) cp_wait<ST - 2>();  // stage step+1's own copies; the next step's barrier publishes them
      } else {
      const u32 dl = (u32)wg_desc(xsm) + (u32)(buf * (XSB >> 4));  // box3 V1t: the descriptor low word as a 32-bit add
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
      wg_commit();
      if (step + 1 < NST) {  // box1 ef: stage step+1's own copies done, then the proxy fence, under this step's MMAs
        cp_wait<ST - 2>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's cp.async rows -> async proxy
      }
      wg_wait<0>();
      wg_pin<R>(acc);
      }
      }
    }
  }
  }
  if constexpr (KH && KSV) {  // moescale KSV: the same exchange, partials vector-major ([q][tid] float4 slots)
  if constexpr (PK == 0) {  // v29 verbatim
    if (ksr) {
      float4* mine = (float4*)(kpart + (size_t)(ts * 2 + kh) * 4096) + tid;  // half = 128 threads x 8 float4 slots, as before
      const float4* oth = (const float4*)(kpart + (size_t)(ts * 2 + (kh ^ 1)) * 4096) + tid;
#pragma unroll
      for (int q = 0; q < R / 2; ++q) {
        const int t = 4 * q / R, i = 4 * q % R;
        mine[q * 128] = make_float4(acc[t][i], acc[t][i + 1], acc[t][i + 2], acc[t][i + 3]);  // a warp: 512 contiguous B per slot
      }
      __syncthreads();  // every thread's partial (and every warp's last MMA smem read) is done
      volatile int* kt = (volatile int*)smem;  // the token-tile ring is free now
      if (tid == 0) {
        int v;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(v) : "l"(ktick + ts), "r"(1) : "memory");
        kt[0] = v;
      }
      __syncthreads();
      if (kt[0] == 0) return;  // first finisher: the other half completes the item
#pragma unroll
      for (int q = 0; q < R / 2; ++q) {
        const int t = 4 * q / R, i = 4 * q % R;
        const float4 o = __ldcg(oth + q * 128);
        acc[t][i] += o.x; acc[t][i + 1] += o.y; acc[t][i + 2] += o.z; acc[t][i + 3] += o.w;
      }
    }
  } else {  // arch2 GWS-PEEK pk1 / pk2: a second finisher that sees the ticket at >= 1 merges with no atomic
    if (ksr) {
      float4* mine = (float4*)(kpart + (size_t)(ts * 2 + kh) * 4096) + tid;  // half = 128 threads x 8 float4 slots, as before
      const float4* oth = (const float4*)(kpart + (size_t)(ts * 2 + (kh ^ 1)) * 4096) + tid;
      volatile int* kt = (volatile int*)smem;  // the token-tile ring, free once every warp's last MMA smem read is done
      bool peeked = false;
      if constexpr (PK == 1) {  // pk1: peek before storing; a second finisher stores no partial
        __syncthreads();  // every warp's last MMA smem read is done (kt reuses the ring)
        if (tid == 0) {
          int v;
          asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ktick + ts) : "memory");
          kt[0] = v;
        }
        __syncthreads();
        peeked = kt[0] != 0;
      }
      if (!peeked) {
#pragma unroll
        for (int q = 0; q < R / 2; ++q) {
          const int t = 4 * q / R, i = 4 * q % R;
          mine[q * 128] = make_float4(acc[t][i], acc[t][i + 1], acc[t][i + 2], acc[t][i + 3]);  // a warp: 512 contiguous B per slot
        }
        __syncthreads();  // every thread's partial (and every warp's last MMA smem read) is done
        if (tid == 0) {
          int v = 0;
          if constexpr (PK == 2)  // pk2: store, then peek; a second finisher skips the atomic
            asm volatile("ld.acquire.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(ktick + ts) : "memory");
          if (v == 0)
            asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(v) : "l"(ktick + ts), "r"(1) : "memory");
          kt[0] = v;
        }
        __syncthreads();
        if (kt[0] == 0) return;  // first finisher: the other half completes the item
      }
#pragma unroll
      for (int q = 0; q < R / 2; ++q) {
        const int t = 4 * q / R, i = 4 * q % R;
        const float4 o = __ldcg(oth + q * 128);
        acc[t][i] += o.x; acc[t][i + 1] += o.y; acc[t][i + 2] += o.z; acc[t][i + 3] += o.w;
      }
    }
  }
  }
  else
  if constexpr (KH) {  // lab ksp: K-split half; the second finisher adds the other half, then the normal epilogue
    if (ksr) {
      float4* mine = (float4*)(kpart + ((size_t)(ts * 2 + kh) * 128 + tid) * 32);
      const float4* oth = (const float4*)(kpart + ((size_t)(ts * 2 + (kh ^ 1)) * 128 + tid) * 32);
#pragma unroll
      for (int q = 0; q < R / 2; ++q) {
        const int t = 4 * q / R, i = 4 * q % R;
        mine[q] = make_float4(acc[t][i], acc[t][i + 1], acc[t][i + 2], acc[t][i + 3]);
      }
      __syncthreads();  // every thread's partial (and every warp's last MMA smem read) is done
      volatile int* kt = (volatile int*)smem;  // the token-tile ring is free now
      if (tid == 0) {
        int v;
        asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;" : "=r"(v) : "l"(ktick + ts), "r"(1) : "memory");
        kt[0] = v;
      }
      __syncthreads();
      if (kt[0] == 0) return;  // first finisher: the other half completes the item
#pragma unroll
      for (int q = 0; q < R / 2; ++q) {
        const int t = 4 * q / R, i = 4 * q % R;
        const float4 o = __ldcg(oth + q);
        acc[t][i] += o.x; acc[t][i + 1] += o.y; acc[t][i + 2] += o.z; acc[t][i + 3] += o.w;
      }
    }
  }
  const float gs = GS[e] * 128.0f;
  if constexpr (GU) {  // moe_gb<1>'s epilogue; accumulator [4 g + i] / [4 g + 2 + i]: rows r0 / r0 + 8, token 8 g + c2 + i
#pragma unroll
    for (int g = 0; g < NG; ++g)
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int tk = g * 8 + c2 + i;
        if (tk < len) {
          u16* o = inter + (size_t)(start + tk) * KD;  // gate, up and their SiLU product rounded to BF16 as in SGLang
          int o0 = nt * 16 + r0, o1 = o0 + 8;
          if (PERM) {  // feature f at (f & ~63) + linv(f & 63), as moe_gb
            o0 = (o0 & ~63) + 16 * ((o0 >> 2) & 3) + 2 * ((o0 & 63) >> 4) + (o0 & 1) + 8 * ((o0 >> 1) & 1);
            o1 = (o1 & ~63) + 16 * ((o1 >> 2) & 3) + 2 * ((o1 & 63) >> 4) + (o1 & 1) + 8 * ((o1 >> 1) & 1);
          }
          float gt = bf2f(f2bf(acc[0][4 * g + i] * gs)), up = bf2f(f2bf(acc[1][4 * g + i] * gs));
          o[o0] = f2bf(silu_e(gt) * up);
          gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gs)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gs));
          o[o1] = f2bf(silu_e(gt) * up);
        }
      }
    __syncthreads();
    if (done && tid == 0) {  // publish: this CTA's tile of unit u is written (PAIR4: and of unit u + 1)
      publish_e(done + u);
      if constexpr (NG > 4) publish_e(done + u + 1);
    }
    return;
  }
  float w1v[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) w1v[i] = bf2f(nw1[t0 * 16 + r0 + 8 * i]);
#pragma unroll
  for (int g = 0; g < NG; ++g)
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // accumulator [4 g + i] / [4 g + 2 + i]: rows r0 / r0 + 8, token 8 g + c2 + i
      const int tk = g * 8 + c2 + i;
      float ss = 0.f;
      if (tk < len) {
        const u16 y0 = f2bf(acc[0][4 * g + i] * gs), y1 = f2bf(acc[0][4 * g + 2 + i] * gs);
        const u16 y2 = f2bf(acc[1][4 * g + i] * gs), y3 = f2bf(acc[1][4 * g + 2 + i] * gs);
        if constexpr (VEC & 2) {  // proj-midm DN-VEC: this warp's columns are chunks 4 warp .. 4 warp + 3 of the CTA's staged [32][128] tile
          const u32 rr = xsm + XSB + tk * 256 + r0 * 2;
          asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 0) ^ (tk & 7)) << 4)), "h"(y0) : "memory");
          asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 1) ^ (tk & 7)) << 4)), "h"(y1) : "memory");
          asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 2) ^ (tk & 7)) << 4)), "h"(y2) : "memory");
          asm volatile("st.shared.u16 [%0], %1;" :: "r"(rr + (((4 * warp + 3) ^ (tk & 7)) << 4)), "h"(y3) : "memory");
        } else {
          u16* o = Y + (size_t)(start + tk) * KD + t0 * 16 + r0;  // y rounded to BF16 as in SGLang
          o[0] = y0; o[8] = y1; o[16] = y2; o[24] = y3;
        }
        const float z0 = bf2f(y0) * w1v[0], z1 = bf2f(y1) * w1v[1], z2 = bf2f(y2) * w1v[2], z3 = bf2f(y3) * w1v[3];
        ss = z0 * z0 + z1 * z1 + z2 * z2 + z3 * z3;
      }
      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      ss += __shfl_xor_sync(0xffffffffu, ss, 8);
      ss += __shfl_xor_sync(0xffffffffu, ss, 16);
      if (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);
    }
  if constexpr (VEC & 2) {  // proj-midm DN-VEC: buffers 1-2's X slots are free after the K loop (KD2 R; the tail's ticket is at smem[0])
    static_assert(KR && ST == 4, "DN-VEC stages in ring buffers 1-2, free after the K loop only in KD2 R's ST-4 form");
    __syncthreads();
    for (int q = tid; q < len * 16; q += 128) {
      const int r = q >> 4, c = q & 15;
      uint4 v;  // the CTA's 128 columns start at ct * 128 = (t0 * 16) & ~127 (t0 is live; ct is not)
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                   : "r"(xsm + XSB + r * 256 + ((c ^ (r & 7)) << 4)) : "memory");
      *(uint4*)(Y + (size_t)(start + r) * KD + ((t0 * 16) & ~127) + c * 8) = v;
    }
  }
  __syncthreads();
}

template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0>
__global__ void __launch_bounds__(128) moe_gw(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need) {
  constexpr int KG = KD2;  // box3 KD2: the form this kernel's gw_item calls get
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  griddep_launch();
  const int total = nunits[0] * 32;
  bool first = true;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int u = item / 32, ng = (units[3 * u + 2] + 7) >> 3;
    if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    else gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    first = false;
  }
  if (first && !done) griddep_wait();
}

// moescale GW5: moe_gw at 5 CTAs/SM (<= 96 registers), the same items and gw_item
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0>
__global__ void __launch_bounds__(128, 4) moe_gwl(  // box3 KD2 L
const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need) {
  constexpr int KG = KD2;  // box3 KD2: the form this kernel's gw_item calls get
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  griddep_launch();
  const int total = nunits[0] * 32;
  bool first = true;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int u = item / 32, ng = (units[3 * u + 2] + 7) >> 3;
    if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    else gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    first = false;
  }
  if (first && !done) griddep_wait();
}

// moescale GW5: moe_gw at 5 CTAs/SM (<= 96 registers), the same items and gw_item
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0>
__global__ void __launch_bounds__(128, 5) moe_gw5(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need) {
  constexpr int KG = KD2 & 7;  // box3 KD2: the form this kernel's gw_item calls get
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  griddep_launch();
  const int total = nunits[0] * 32;
  bool first = true;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int u = item / 32, ng = (units[3 * u + 2] + 7) >> 3;
    if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    else gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    first = false;
  }
  if (first && !done) griddep_wait();
}

// moe_gwu: the 65-511-token gate/up GEMM on warpgroup MMAs; persistent CTAs taking items round-robin as moe_gb<1>
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0, bool KSV = false, int VEC = 0, bool PBDV = false, int PK = 0>  // arch2 GWS-PEEK: PK; moe-mech PBD-V32: PBDV on the v32 tail only
__global__ void __launch_bounds__(128) moe_gws(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need,
    int ksl, float* __restrict__ kpart, int* __restrict__ ktick) {  // lab ksp2k: the last ksl units' items as K halves
  constexpr int KG = (D8 && GWS) ? KD2 : (KD2 & 7);  // box3 KD2: the form this kernel's gw_item calls get
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  griddep_launch();
  const int nu = nunits[0], kl = min(ksl, nu), j = blockIdx.x;
  if (j < kl * 64) {
    const int u = nu - kl + j / 64, ct = (j % 64) >> 1, kh = j & 1, ts = (j / 64) * 32 + ct;
    const int ng = (units[3 * u + 2] + 7) >> 3;
    if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, true, MS1, D8, GWS, KG, KSV, false, VEC, 8, PBDV, false, PK>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
    else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, true, MS1, D8, GWS, KG, KSV, false, VEC, 8, PBDV, false, PK>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
    else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, true, MS1, D8, GWS, KG, KSV, false, VEC, 8, PBDV, false, PK>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
    else gw_item<ST, FASTS, 4, SC, OPQ, false, false, true, MS1, D8, GWS, KG, KSV, false, VEC, 8, PBDV, false, PK>(u, ct, true, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, kh, ts, 1, kpart, ktick);
  }
  griddep_wait();  // complete only after moe_gw: moe_final's griddepcontrol.wait then covers every down item
}

template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0>
__global__ void __launch_bounds__(128, 5) moe_gwu(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,
    u16* __restrict__ inter, int* __restrict__ done) {
  constexpr int KG = KD2 & 7;  // box3 KD2: the form this kernel's gw_item calls get
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  griddep_wait();  // routing tables from moe_prep
  griddep_launch();
  const int total = nunits[0] * 64;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int u = item / 64, ct = item % 64, ng = (units[3 * u + 2] + 7) >> 3;
    if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
    else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
    else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
    else gw_item<ST, FASTS, 4, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
  }
}

// moe-mech PAIR4-L (fresh-layer's MOE-WINDOW.md §7): moe_gwu with pair items, one grid at 4 CTAs/SM (REG <= 128). With pair != 0 the first two
// units of each multi-unit expert (adjacent, contiguous rows) run as one item over both units' rows (NG 5-8: each W fragment decoded once for
// up to 64 tokens; the item publishes both units); a third unit runs single. pair == 0: every unit single (the same-binary schedule control).
// moe-mech MULTIPAIR: moe_gwu4's item-list builder, out of line (warp 0, before the gate/up's first wgmma)
__device__ __forceinline__ void mp_build(const int* __restrict__ units, const int nu, const int pair, int* vu, int* nvu) {
    const int lane = threadIdx.x;
    int n = 0;
    for (int b = 0; b < nu; b += 32) {
      const int u = b + lane;
      bool keep = false, head = false;
      if (u < nu) {  // runs = same expert, adjacent, contiguous rows
        const int e = units[3 * u];
        const bool prev = u >= 1 && units[3 * (u - 1)] == e && units[3 * u + 1] == units[3 * (u - 1) + 1] + units[3 * (u - 1) + 2];
        const bool next = u + 1 < nu && units[3 * (u + 1)] == e && units[3 * (u + 1) + 1] == units[3 * u + 1] + units[3 * u + 2];
        const bool next2 = next && u + 2 < nu && units[3 * (u + 2)] == e && units[3 * (u + 2) + 1] == units[3 * (u + 1) + 1] + units[3 * (u + 1) + 2];
        // last-two pairing: u heads a pair iff it is its run's second-to-last unit and the pair's NG fits PMAX
        if (pair == 2) {  // moe-mech MULTIPAIR: even offsets in the run head a pair with the next unit; odd offsets ride in it
          int c = 0;  // u's offset in its expert's run (adjacent units, contiguous rows)
          for (int v = u; v >= 1 && units[3 * (v - 1)] == e && units[3 * v + 1] == units[3 * (v - 1) + 1] + units[3 * (v - 1) + 2]; --v) ++c;
          head = next && !(c & 1);
          keep = !(c & 1);
        } else {  // pair 1: PAIR4-7's rule (a run's last two units iff NG <= 7); pair 0: all single (SC)
          head = pair && next && !next2 && ((units[3 * u + 2] + units[3 * u + 5] + 7) >> 3) <= 7;
          keep = !(pair && prev && !next && ((units[3 * (u - 1) + 2] + units[3 * u + 2] + 7) >> 3) <= 7);
        }
      }
      const unsigned m = __ballot_sync(0xffffffffu, keep);
      if (keep) vu[n + __popc(m & ((1u << lane) - 1u))] = u | (head ? 1 << 16 : 0);
      n += __popc(m);
    }
    if (lane == 0) *nvu = n;
}

template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0,
          bool EVFP = false>  // hd-moe EVF-PAIR
__global__ void __launch_bounds__(128, 4) moe_gwu4(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,
    u16* __restrict__ inter, int* __restrict__ done, const int pair) {
  constexpr int KG = KD2 & 7;
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  __shared__ int vu[160];  // items' units: u | (pair head << 16), in table order (<= 160 units at 65-511 tokens)
  __shared__ int nvu;
  griddep_wait();  // routing tables from moe_prep
  griddep_launch();
  const int nu = nunits[0];
  if (threadIdx.x < 32) mp_build(units, nu, pair, vu, &nvu);  // moe-mech MULTIPAIR: the builder out of line
  __syncthreads();
  const int total = nvu * 64;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int v = vu[item / 64], u = v & 0xFFFF, ct = item % 64;
    if (v >> 16) {
      const int len = units[3 * u + 2] + units[3 * u + 5], ng = (len + 7) >> 3;
      if (ng <= 5) gw_item<ST, FASTS, 5, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, true, EVFP>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, len);
      else if (ng == 6) gw_item<ST, FASTS, 6, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, true, EVFP>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, len);
      else if (ng == 7) gw_item<ST, FASTS, 7, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 7, true, EVFP>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, len);  // fresh-moe MULTIPAIR-TAB: PMAX 8, NG 7 / 8 on NG8-S
      else gw_item<ST, FASTS, 8, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 7, true, EVFP>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, len);
    } else {
      const int ng = (units[3 * u + 2] + 7) >> 3;
      if (ng <= 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
      else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
      else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
      else gw_item<ST, FASTS, 4, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
    }
  }
}

// moe-mech PAIR4-S (muse/research/MoE/moe-mech_20261027_ff/PAIR4-S.md): K1, 1 CTA per SM beside v6's moe_gwu at 4 per SM (K2).
// moe_prep2s's table is [K2 singles][pairs][K1 singles], kp = {K2's units, pairs, K1's singles}. Pairs first (each W fragment decoded
// once for both units; the item publishes done[u] and done[u + 1]), then K1's singles. K2's PDL dependent: it launches only after every
// K2 CTA passed its wait on moe_prep2s, so the tables are complete; no entry or exit wait (v6's down orders on done[] only).
template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0>
__global__ void __launch_bounds__(128, 4) moe_gwp(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ kp, const int* __restrict__ stok,
    u16* __restrict__ inter, int* __restrict__ done) {
  constexpr int KG = KD2 & 7;
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  griddep_launch();
  const int nk2 = __ldcg(kp), np = __ldcg(kp + 1), total = (np + __ldcg(kp + 2)) * 64;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int g = item / 64, ct = item % 64;
    if (g < np) {  // pair g: units nk2 + 2g (full) and nk2 + 2g + 1 (tail)
      const int u = nk2 + 2 * g, len = __ldcg(units + 3 * u + 2) + __ldcg(units + 3 * u + 5), ng = (len + 7) >> 3;
      if (ng <= 5) gw_item<ST, FASTS, 5, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, len);
      else if (ng == 6) gw_item<ST, FASTS, 6, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, len);
      else gw_item<ST, FASTS, 7, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, len);
    } else {  // K1 single g - np: unit nk2 + 2 np + (g - np)
      const int u = nk2 + np + g, ng = (__ldcg(units + 3 * u + 2) + 7) >> 3;
      if (ng <= 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
      else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
      else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
      else gw_item<ST, FASTS, 4, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, true>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
    }
  }
}
"""

_SRC_DNMP3 = []
_DNMP3_K = """
// moe-mech DN-MP v3: v32's main down, production's grid, per-unit roles from moe_head3 (0 single, 1 pair head, 2 rider)
template <int ST, bool FASTS, int SC, int OPQ, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0,
          bool EVFP = false>  // hd-moe EVF-PAIR
__global__ void __launch_bounds__(128, 4) moe_gwp4(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, u16* __restrict__ Y,
    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need, const int* __restrict__ role) {
  constexpr int KG = KD2;
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  griddep_launch();
  const int total = nunits[0] * 32;
  bool first = true;
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int u = item / 32, ct = item % 32, rl = __ldcg(role + u), l0 = units[3 * u + 2];
    if (rl == 2) continue;  // a rider: its head's pair item covers its rows
    if (rl == 1) {  // a pair head: units u and u + 1 of one expert, contiguous rows, one W2 decode
      const int len = l0 + units[3 * u + 5], ng = (len + 7) >> 3;
      if (ng <= 5) gw_item<ST, FASTS, 5, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, false, 0, 8, true, EVFP>(u, ct, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, len);
      else if (ng == 6) gw_item<ST, FASTS, 6, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, false, 0, 8, true, EVFP>(u, ct, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, len);
      else if (ng == 7) gw_item<ST, FASTS, 7, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, false, 0, 7, true, EVFP>(u, ct, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, len);
      else gw_item<ST, FASTS, 8, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, false, 0, 7, true, EVFP>(u, ct, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need, nullptr, nullptr, 0, 0, 1, nullptr, nullptr, len);
    } else {
      const int ng = (l0 + 7) >> 3;
      if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, false, 0, 8, true>(u, ct, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
      else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, false, 0, 8, true>(u, ct, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
      else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, false, 0, 8, true>(u, ct, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
      else gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG, false, false, 0, 8, true>(u, ct, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);
    }
    first = false;
  }
  if (first && !done) griddep_wait();
}
"""


def _src_dnmp3():  # moe-mech DN-MP v3: _SRC_W + the second unit's wait for down pair items + the role-reading down moe_gwp4
    if not _SRC_DNMP3:
        t = _SRC_W
        g0 = t.index("__device__ __forceinline__ void gw_item(")
        i, d = t.index("{", t.index(") {", g0)), 0
        while True:  # gw_item's closing brace (no braces in its strings / chars)
            d += {"{": 1, "}": -1}.get(t[i], 0)
            if d == 0:
                break
            i += 1
        b = t[g0:i + 1]
        old = ("        asm volatile(\"ld.acquire.gpu.global.b32 %0, [%1];\" : \"=r\"(v) : \"l\"(done + u) : \"memory\");\n"
               "        if (v >= need) break;\n        __nanosleep(32);\n      }\n    }\n    __syncthreads();\n  } else if (pdl_wait) griddep_wait();\n"
               "#pragma unroll\n  for (int s = 0; s < ST - 1; ++s) load_x(s, s);\n")
        assert b.count(old) == 1, b.count(old)
        new = ("        asm volatile(\"ld.acquire.gpu.global.b32 %0, [%1];\" : \"=r\"(v) : \"l\"(done + u) : \"memory\");\n"
               "        if (v >= need) break;\n        __nanosleep(32);\n      }\n"
               "      if constexpr (NG > 4) {  // moe-mech DN-MP: a down pair item also waits for its second unit\n"
               "        while (true) {\n          asm volatile(\"ld.acquire.gpu.global.b32 %0, [%1];\" : \"=r\"(v) : \"l\"(done + u + 1) : \"memory\");\n"
               "          if (v >= need) break;\n          __nanosleep(32);\n        }\n      }\n"
               "    }\n    __syncthreads();\n  } else if (pdl_wait) griddep_wait();\n"
               "#pragma unroll\n  for (int s = 0; s < ST - 1; ++s) load_x(s, s);\n")
        _SRC_DNMP3.append(t[:g0] + b.replace(old, new) + t[i + 1:] + _DNMP3_K)
    return _SRC_DNMP3[0]


_SRC_FH5 = []

M_LPERM = 1  # fresh-moe LOCAL-PERM (MoE.md item 39): 1 = the head's permutation leg skips tokens with no local expert (twins moe_headl / moe_head5l); read per call
_SRC_FHL = {}


def _src_fhl(five: bool) -> str:  # fresh-moe LOCAL-PERM: moe_head's (or moe_head5's) source with the local-token test, renamed ...l
    if five not in _SRC_FHL:
        assert KD == 4096, "the twin's token index is i >> 11 (KD / 2 u32 a row)"
        t = _src_fh5() if five else _SRC_FH
        a = "__global__ void __launch_bounds__(1024) " + ("moe_head5(" if five else "moe_head(")
        assert t.count(a) == 1 and t.count(PERM_OLD_FHL) == 1
        _SRC_FHL[five] = t.replace(a, a[:-1] + "l(").replace(PERM_OLD_FHL, PERM_NEW_FHL)
    return _SRC_FHL[five]


PERM_OLD_FHL = "  if (blockIdx.x > 0) {  // moe-mech FHEAD: moe_xperm's permutation on CTAs 1.. (1024 threads each)\n  for (int i = 4 * ((blockIdx.x - 1) * 1024 + threadIdx.x); i < nxp; i += 4 * (gridDim.x - 1) * 1024) {  // 16 B per thread\n      const uint4 v = *(const uint4*)(X + i);\n"
PERM_NEW_FHL = "  if (blockIdx.x > 0) {  // moe-mech FHEAD: moe_xperm's permutation on CTAs 1.. (1024 threads each)\n  const int lsl = lstart_ptr ? *lstart_ptr : lstart0;  // fresh-moe LOCAL-PERM: a token with no local expert is never read from Xp\n  for (int i = 4 * ((blockIdx.x - 1) * 1024 + threadIdx.x); i < nxp; i += 4 * (gridDim.x - 1) * 1024) {  // 16 B per thread\n      const int4 ka = *(const int4*)(ids + 8 * (i >> 11)), kb = *(const int4*)(ids + 8 * (i >> 11) + 4);  // its token's 8 ids (KD / 2 = 2,048 u32 a token)\n      if (((unsigned)(ka.x - lsl) >= 32u) & ((unsigned)(ka.y - lsl) >= 32u) & ((unsigned)(ka.z - lsl) >= 32u) & ((unsigned)(ka.w - lsl) >= 32u)\n          & ((unsigned)(kb.x - lsl) >= 32u) & ((unsigned)(kb.y - lsl) >= 32u) & ((unsigned)(kb.z - lsl) >= 32u) & ((unsigned)(kb.w - lsl) >= 32u))\n        continue;\n      const uint4 v = *(const uint4*)(X + i);\n"


def _src_fh5():  # moe-mech DN-MP v5: FHEAD's head whose units loop also stores each unit's role, as the twin moe_head5
    if not _SRC_FH5:
        h = _SRC_FH
        k = "__global__ void __launch_bounds__(1024) moe_head("
        assert h.count(k) == 1
        h = h.replace(k, "__global__ void __launch_bounds__(1024) moe_head5(")
        a = "    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl) {"
        assert h.count(a) == 1
        h = h.replace(a, "    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl,\n"
                         "    int* __restrict__ role, int pmode) {")
        s = "    int u = ub - nu;\n    for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }\n  }\n"
        assert h.count(s) == 1
        h = h.replace(s, "    int u = ub - nu;\n"
                         "    const int u0 = u, nt = __shfl_sync(F, ub, 31), lim = min(ub, pmode ? nt - ksl : 0);  // moe-mech DN-MP v5: pairs stay inside the run and [0, nmain)\n"
                         "    for (int s = 0; s < ce; s += tc, ++u) {\n"
                         "      units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s);\n"
                         "      const int o = (u ^ u0) & 1;  // offset parity: even = a pair head, odd = a rider, when the pair's head index + 1 < lim\n"
                         "      role[u] = u - o + 1 < lim ? 1 + o : 0;\n    }\n  }\n")
        _SRC_FH5.append(h)
    return _SRC_FH5[0]

_KERNELS: dict[str, object] = {}
_OCC: dict[str, int] = {}

# Bit layout of one repacked 32-bit word: (bit, value a0..a7, code bit). dec() rotates right by 2, 6, 12 for
# pairs (a0,a1), (a2,a3), (a4,a5) and masks to BF16 bits {6,7,8,15,22,23,24,31}; (a6,a7) is in place except
# its exponent high bits, which sit at 16 and 0 (rotate by 8).
_BITS = [(8, 0, 0), (9, 0, 1), (10, 0, 2), (17, 0, 3), (24, 1, 0), (25, 1, 1), (26, 1, 2), (1, 1, 3),
         (12, 2, 0), (13, 2, 1), (14, 2, 2), (21, 2, 3), (28, 3, 0), (29, 3, 1), (30, 3, 2), (5, 3, 3),
         (18, 4, 0), (19, 4, 1), (20, 4, 2), (27, 4, 3), (2, 5, 0), (3, 5, 1), (4, 5, 2), (11, 5, 3),
         (6, 6, 0), (7, 6, 1), (16, 6, 2), (15, 6, 3), (22, 7, 0), (23, 7, 1), (0, 7, 2), (31, 7, 3)]
# moe_gb / moe_gw weight copy (b13 / b2): the decn / dec2n layout (claude_b1/mk_nd.py, host-checked)
_BITS_N8 = [(6, 0, 0), (7, 0, 1), (8, 0, 2), (15, 0, 3), (22, 1, 0), (23, 1, 1), (24, 1, 2), (31, 1, 3),  # box3 DEC8 (check_layout.py)
            (28, 2, 0), (29, 2, 1), (30, 2, 2), (5, 2, 3), (12, 3, 0), (13, 3, 1), (14, 3, 2), (21, 3, 3),
            (4, 4, 0), (0, 4, 1), (1, 4, 2), (3, 4, 3), (20, 5, 0), (16, 5, 1), (17, 5, 2), (19, 5, 3),
            (25, 6, 0), (26, 6, 1), (27, 6, 2), (2, 6, 3), (9, 7, 0), (10, 7, 1), (11, 7, 2), (18, 7, 3)]
_BITS_N = [(6, 0, 0), (7, 0, 1), (8, 0, 2), (15, 0, 3), (22, 1, 0), (23, 1, 1), (24, 1, 2), (31, 1, 3),
           (2, 2, 0), (3, 2, 1), (4, 2, 2), (11, 2, 3), (18, 3, 0), (19, 3, 1), (20, 3, 2), (27, 3, 3),
           (0, 4, 0), (9, 4, 1), (10, 4, 2), (17, 4, 3), (16, 5, 0), (25, 5, 1), (26, 5, 2), (1, 5, 3),
           (12, 6, 0), (13, 6, 1), (14, 6, 2), (21, 6, 3), (28, 7, 0), (29, 7, 1), (30, 7, 2), (5, 7, 3)]


# moe-mech FHEAD (MoE row FHEAD): moe_head = moe_xperm + moe_prep2 in one grid (CTA 0: the tables; CTAs 1..: the permutation),
# its own source so every existing kernel stays byte-identical
_SRC_FH = r"""
typedef unsigned int u32;
#define PREP2_PP 4
__global__ void __launch_bounds__(1024) moe_head(const u32* __restrict__ X, u32* __restrict__ Xp, int nxp, const int* __restrict__ ids, int npairs, int lstart0,
    const int* __restrict__ lstart_ptr, int tc,
    int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,
    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl) {
  if (blockIdx.x > 0) {  // moe-mech FHEAD: moe_xperm's permutation on CTAs 1.. (1024 threads each)
  for (int i = 4 * ((blockIdx.x - 1) * 1024 + threadIdx.x); i < nxp; i += 4 * (gridDim.x - 1) * 1024) {  // 16 B per thread
      const uint4 v = *(const uint4*)(X + i);
      const u32 w[4] = {v.x, v.y, v.z, v.w};
  #pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int f = 2 * (i + j), p = f & 63;
        Xp[((f & ~63) + 16 * ((p >> 2) & 3) + 2 * (p >> 4) + 8 * ((p >> 1) & 1)) >> 1] = w[j];
      }
    }
    return;
  }
  __shared__ int cnt[32], off[32], order[32];
  const int tid = threadIdx.x;
  int id_[PREP2_PP], rk_[PREP2_PP];  // box1 mk_prep2: this thread's pairs, loaded once, ranks kept in registers
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) { const int p = tid + 1024 * k; id_[k] = p < npairs ? ids[p] : 0; }  // all loads in flight
  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;
  if (tid < 32) cnt[tid] = 0;
  for (int i = tid; i < ndone; i += 1024) done[i] = 0;
  for (int i = tid; i < npairs; i += 1024) sumsq[i] = 0.f;
  __syncthreads();
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) {
    const int p = tid + 1024 * k, e = id_[k] - lstart;
    rk_[k] = p < npairs && e >= 0 && e < 32 ? atomicAdd(&cnt[e], 1) : -1;  // rank inside its expert
  }
  __syncthreads();
  if (tid < 32) {  // one warp: order experts by count (largest first), offsets, unit table
    const unsigned F = 0xffffffffu;
    const int c = cnt[tid];
    int r = 0;
#pragma unroll 8
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(F, c, j);
      r += cj > c || (cj == c && j < tid);
    }
    int inc = c;  // positions: experts in index order
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }
    off[tid] = inc - c;
    int pr = r;
    if (tc == 32) {  // box1 zz: zig-zag over the non-empty experts (largest, smallest, 2nd largest, ...)
      const int n = __popc(__ballot_sync(F, c > 0));
      if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;
    }
    order[pr] = tid;
    __syncwarp();
    const int e = order[tid];  // expert at rank tid
    const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);
    const int nu = (ce + tc - 1) / tc;
    int ub = nu;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }
    if (tid == 31) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units
    int u = ub - nu;
    for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }
  }
  __syncthreads();
#pragma unroll
  for (int k = 0; k < PREP2_PP; ++k) {
    const int p = tid + 1024 * k;
    if (p < npairs) {
      int q = -1;
      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }
      pos[p] = q;
    }
  }
}
"""
FH_XCTAS = 131  # moe-mech FHEAD: moe_head's permutation CTAs (with CTA 0, one 1024-thread CTA per SM on 132 SMs)


M_CRUMB = 7  # fresh-moe CRUMB29 (mk_crumb.py): 1 T16P, 2 T16D8, 4 NGREV, 8 O1 (see the generator's docstring); 0 = v29; read per call
_CRUMB_NG_REGION = ('__global__ void __launch_bounds__(128, 5) moe_gw5(', '\n// moe_gwu: the 65-511-token gate/up GEMM')
_CRUMB_NG_OLD = '    if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n    else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n    else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n    else gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n'
_CRUMB_NG_NEW = '    if (ng >= 4 || ng <= 0) gw_item<ST, FASTS, 4, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n    else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n    else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n    else gw_item<ST, FASTS, 1, SC, OPQ, false, false, false, MS1, D8, GWS, KG>(u, item % 32, first, Wb, GS, X, units, Y, sumsq, nw1, smem, done, need);\n'
_SRC_GW5R, _SRC_GWP4O = [], []


def _src_gw5r():  # fresh-moe CRUMB29 NGREV: _SRC_W with moe_gw5's entry dispatch largest-NG first, the kernel renamed moe_gw5r
    if not _SRC_GW5R:
        t = _SRC_W
        a = t.index(_CRUMB_NG_REGION[0])
        b = t.index(_CRUMB_NG_REGION[1], a)
        body = t[a:b]
        assert body.count(_CRUMB_NG_OLD) == 1, body.count(_CRUMB_NG_OLD)
        body = body.replace(_CRUMB_NG_OLD, _CRUMB_NG_NEW).replace(") moe_gw5(", ") moe_gw5r(", 1)
        _SRC_GW5R.append(t[:a] + body + t[b:])
    return _SRC_GW5R[0]


def _src_gwp4o():  # fresh-moe CRUMB29 O1: DN-MP v3's source with moe_gwp4 renamed moe_gwp4o (compiled at ptxas -O1)
    if not _SRC_GWP4O:
        t = _src_dnmp3()
        assert t.count(") moe_gwp4(") == 1, t.count(") moe_gwp4(")
        _SRC_GWP4O.append(t.replace(") moe_gwp4(", ") moe_gwp4o(", 1))
    return _SRC_GWP4O[0]


def _kernel(name: str, smem: int = 0):
    k = _KERNELS.get(name)
    if k is None:
        if name.startswith("moe_gwp4o<"):  # fresh-moe CRUMB29 O1 twin
            k = _hpa_compile(_src_gwp4o(), name, compute_capability="90a", nvcc_options=["--ptxas-options=-O1"])
        elif name.startswith("moe_gw5r<"):  # fresh-moe CRUMB29 NGREV twin (warpgroup MMA: sm_90a, as moe_gw5)
            k = _hpa_compile(_src_gw5r(), name, compute_capability="90a")
        elif name.startswith("moe_gwp4<"):  # moe-mech DN-MP v3 (sm_90a)
            k = _hpa_compile(_src_dnmp3(), name, compute_capability="90a")
        elif name in ("moe_headl", "moe_head5l"):  # fresh-moe LOCAL-PERM twins
            k = _hpa_compile(_src_fhl(name == "moe_head5l"), name)
        elif name == "moe_head5":  # moe-mech DN-MP v5: the head whose units loop also stores the roles
            k = _hpa_compile(_src_fh5(), name)
        elif name == "moe_head":  # moe-mech FHEAD
            k = _hpa_compile(_SRC_FH, name)
        elif name.startswith(("moe_gwupc", "moe_gwu4pc", "moe_gwdpc", "moe_gwspc", "moe_gwupd", "moe_gwu4pd")):  # web-attn SKPC twins (sm_90a)
            k = _hpa_compile(_src_wpc(name.split("<")[0].endswith("pd")), name, compute_capability="90a")
        elif name.startswith("moe_gw"):  # warpgroup MMA: sm_90a
            k = _hpa_compile(_SRC_W, name, compute_capability="90a")
        elif name.startswith("moe_final_d1<"):  # moescale FPF: both forms
            k = _hpa_compile(_SRC_D1, name)
        else:
            k = _hpa_compile(_src_gch() if name.startswith("moe_gemmch") else _src_gcp() if name.startswith("moe_gemmcp") else (_src_gc() if name.startswith("moe_gemmc") else (_SRC_B if name.startswith("moe_gb") else _SRC)), name)  # moescale SKG-CODEC / SKGP16
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        _KERNELS[name] = k
    return k


class _LaunchAttr(ctypes.Structure):
    _fields_ = [("id", ctypes.c_int), ("pad", ctypes.c_char * 4), ("value", ctypes.c_char * 64)]


class _LaunchConfig(ctypes.Structure):
    _fields_ = [("grid", ctypes.c_uint * 3), ("block", ctypes.c_uint * 3), ("smem", ctypes.c_uint),
                ("stream", ctypes.c_void_p), ("attrs", ctypes.POINTER(_LaunchAttr)), ("nattrs", ctypes.c_uint)]


def _launch(name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    """Launch a compiled kernel on the current stream. Tensors pass as pointers, ints as int32, None as a null
    pointer. pdl=True makes it a programmatic dependent of the previous launch on the stream
    (CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION), which CUDA graphs capture as such an edge."""
    if M_SKGC and name.startswith("moe_gemm<") and isinstance(args[1], torch.Tensor):  # moescale SKG-CODEC
        hit = next((h for h in _SKGC_CUR if h[0] is args[1]), None)  # fresh-moe v21: the passed state's own planes
        if hit is not None and (M_SKGC == 1 or name.split(", ")[1] == "2"):  # moescale SKG16: 2 / 3 = G 2 launches only
            pad = M_SKGC == 3
            name, args = name.replace("moe_gemm<", "moe_gemmcp<" if pad else "moe_gemmc<", 1), [args[0], hit[2] if pad else hit[1]] + list(args[2:])
            if M_H6SK and not pad and name.split(", ")[1] == "2" and name.split(", ")[4] == "true" and hit[3] is not None \
                    and not (name.startswith("moe_gemmc<2,") and len(name.split(", ")) > 12 and name[:-1].split(", ")[12] != "0"):  # web-moe H6-SK16 (#4653 step 0: the KPL down = d32 dn failed REG, stays on moe_gemmc)
                name, args = name.replace("moe_gemmc<", "moe_gemmch<", 1), [args[0], hit[3]] + list(args[2:])
    if M_URFIX and name.startswith(("moe_gemm<1, ", "moe_gemmc<1, ", "moe_gemmch<1, ")):  # arch2 UR-FIX: the D8 gate/ups
        a = name[name.index("<") + 1:-1].split(", ")
        if len(a) >= 10 and a[9] == "true":
            a += ["false", "0", "false", "0", "0", "0", "0", "0"][len(a) - 7:]  # GUF R2 D8 XPF UNR KPL CF X1R defaults
            name = name[:name.index("<") + 1] + ", ".join(a + ["3" if name.startswith("moe_gemmc<") else "1"]) + ">"
    if M_GWSPK and name.startswith("moe_gws<"):  # arch2 GWS-PEEK: the K-half tail's ticket peek (PK 1 / 2)
        a = name[name.index("<") + 1:-1].split(", ")
        name = "moe_gws<" + ", ".join(a + ["0", "false"][len(a) - 9:] + [str(M_GWSPK)]) + ">"  # VEC / PBDV defaults, then PK
    k = _kernel(name, smem)
    keep = [ctypes.c_void_p(a.data_ptr()) if isinstance(a, torch.Tensor) else ctypes.c_void_p(0) if a is None
            else ctypes.c_int(a) for a in args]
    params = (ctypes.c_void_p * len(keep))(*[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in keep])
    attr = _LaunchAttr(id=6)  # CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
    attr.value = (1).to_bytes(4, "little") + bytes(60)
    use = pdl and USE_PDL
    cfg = _LaunchConfig((ctypes.c_uint * 3)(*grid), (ctypes.c_uint * 3)(*block), smem,
                        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
                        ctypes.pointer(attr) if use else None, 1 if use else 0)
    rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg), k.func, params, None)
    if rc != 0 and use:  # fresh-attn LFB: a refused PDL attribute: the same launch without it (logged: fresh-moe v21lfb)
        import sys as _s
        print(f"MOE_LFB_FALLBACK {name} rc={rc}", file=_s.stderr, flush=True)
        cfg.attrs, cfg.nattrs = None, 0
        rc = torch.cuda._utils._get_gpu_runtime_library().cuLaunchKernelEx(ctypes.byref(cfg), k.func, params, None)
    assert rc == 0, f"cuLaunchKernelEx({name}) failed: {rc}"


def _occupancy(name: str, smem: int, threads: int = 128) -> int:
    """Resident CTAs per SM for a compiled kernel (CUDA occupancy API)."""
    if name not in _OCC:
        n = ctypes.c_int()
        lib = torch.cuda._utils._get_gpu_runtime_library()
        assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), _kernel(name, smem).func, threads, smem) == 0
        _OCC[name] = max(1, n.value)
    return _OCC[name]


ST_SMALL = 4  # cp.async stages for batches up to 64
ST_LARGE = 4
# (token groups of 8 per unit, K split of the gate/up GEMM, K split of the down GEMM) by batch size
CFG_1 = (1, 4, 8)     # 1..2 tokens: the down GEMM's few items (2 per SM) get 8 warps each (K split 8)
CFG_8 = (1, 4, 4)     # 3..8 tokens
CFG_16 = (2, 2, 2)    # 9..16
CFG_64 = (2, 2, 2)    # 17..64
CFG_BIG = (4, 1, 1)   # 65..511
CFG_HUGE = (8, 1, 1)  # 512+ (prefill-sized: fewer re-decodes of each expert's weights)


def _config(m: int) -> tuple[int, int, int, int]:
    """(token groups G, K split gate/up, K split down, pipeline stages) for batch m."""
    if m <= 2:
        return (*CFG_1, ST_SMALL)
    if m <= 7:
        return (*CFG_8, ST_SMALL)
    if m <= 16:
        return (*CFG_16, ST_SMALL)
    if m <= 64:
        return (*CFG_64, ST_SMALL)
    if m < _gb_max():  # moe-mech BIG-X: v12 has 512
        return (*CFG_BIG, ST_LARGE)
    return (*CFG_HUGE, ST_LARGE)


M_EVFP = 1  # MoE v24 (hd-moe, #4641 WIN). hd-moe EVF-PAIR: 1 = the v32 pair items (moe_gwu4 / moe_gwp4 NG 5-8) take EVF's evict_first when sole readers; read per call


def _evfp(name: str) -> str:  # hd-moe EVF-PAIR: the moe_gwu4 / moe_gwp4 instance with EVFP (every template argument is explicit at M_KD2)
    if not (M_EVFP and name.startswith(("moe_gwu4<", "moe_gwp4<"))):
        return name
    assert name.count(",") == (8 if name.startswith("moe_gwu4<") else 7), name
    return name[:-1] + ", true>"


M_D1X1 = 3  # MoE v26 (hd-moe, X1-GU WIN; bit 1 since v25). MoE v25 (hd-moe, D1-X1 + RED32 WIN). hd-moe D1-X1 + RED32: bit 1 = the m = 1 GUF down, bit 2 (X1-GU) = the m = 1 GUF gate/up; reads token 0's x row on every lane (no zero-fill) and reduces only its accumulators; read per call
SMALL_M = 64  # up to here (G <= 2): final loads all 8 slots at once; above, v10's final unchanged
USE_PDL = True    # launch each kernel as a programmatic dependent of the previous one
M_KSL = 4  # lab ksp2k (box 8 mk_ksp2k.py): the last M_KSL units' down items run as two K halves in moe_gws (0 = off)


def _warps(ks: int) -> int:
    return max(4, ks)  # K split 8: an 8-warp CTA holds one tile pair


DN_RED_ALIAS = False  # must match the CUDA define (default 1)


EARLY_SMEM = 2560  # bytes after a gate/up CTA's GEMM smem: the early first item's scratch (24 + 64 + 512 ints)
M_EARLY_IDS = False  # moe-mech EID: False = no early first item at 9-64 tokens (ids None; EARLY_SMEM + grid kept)


def _gemm_smem(g: int, ks: int, st: int, mode: int = 1) -> int:
    nw = _warps(ks)
    red = nw * 8 * g * 32 * 4 if ks > 1 else 0
    if mode == 2 and DN_RED_ALIAS:
        assert red <= st * (ks * 8 * g * 72 * 2 + nw * 1152)
        red = 0  # the reduction reuses the ring
    return st * (ks * 8 * g * 72 * 2 + nw * 1152) + red


SYNCWARP_MIN_M = 2  # from this batch, one-warp K slices sync with __syncwarp (5 CTAs/SM for G=1) instead of a
                    # named barrier (4 CTAs/SM); 5-seed A/B: bs1 6% better with 4, bs2-8 2-3% better with 5
UNIT_WAIT = True  # down items wait for their unit's gate/up items (counters), not for the whole gate/up GEMM
PREP2 = True  # box1 mk_prep2: moe_prep2 (ids loaded once, ranks in registers) up to 4,096 pairs; read per call
FAST_SCALES = True  # use the integer E4M3 -> BF16 scale path when prepare() finds every scale a positive normal


_GEMM_OK = {(1, 4), (1, 8), (2, 2), (2, 4), (8, 1)}  # (G, K split) of moe_gemm launches that ran and passed on H200;
# (1, 2) and (4, 1) hit an illegal instruction (configs (1,2,x), (1,4,2), (4,1,1); LEDGER 2026-10-24), others untested


def _d8dn(m: int) -> bool:  # box3 DEC8 arm 2 scope, stack piece (team-lead 04:1x): the d16 / d32 down form at 9 .. SMALL_M tokens; v1's GUF form, d1's and CFG_HUGE's keep dec2n
    return (bool(M_DEC8 & 2) and GUF_MAX_M < m <= SMALL_M) or (bool(M_NMV1D8) and 2 < m <= GUF_MAX_M)  # fresh-layer D8-V1 (#1153's v1 form; NM1PAB #2404 + NM1R #2441)


def _a16gu(m: int) -> bool:  # box3 ALU16: moe_gemm's gate/up on alu16 at d1 / v1 / d16 / d32
    return (bool(M_A16 & 1) and m <= SMALL_M) or (bool(M_A16 & 2) and 16 < m <= SMALL_M) or (bool(M_A16 & 4) and 8 < m <= 16)  # box3 a16s: bit 2 = 17..64 tokens only; claude-armoe2-h A16P64: bit 4 = 9..16


def _gemm_name(mode: int, g: int, ks: int, st: int, m: int, fast_ok: bool, guf: bool = False) -> str:
    fast = "true" if FAST_SCALES and fast_ok else "false"
    syncw = "true" if m >= SYNCWARP_MIN_M or ks == 8 else "false"  # 8 named barriers would cap CTAs per SM
    if (mode == 2 and _d8dn(m)) or (mode == 1 and _a16gu(m)):  # box3 DEC8 arm 2: the D8 down (GUF and R2 explicit; R2 9 is d1-only, outside the scope); box3 ALU16: the gate/up
        return f"moe_gemm<{mode}, {g}, {st}, {ks}, {fast}, {syncw}, {_warps(ks)}, {'true' if guf else 'false'}, 0, true>"
    return f"moe_gemm<{mode}, {g}, {st}, {ks}, {fast}, {syncw}, {_warps(ks)}{', true' if guf else ''}>"


M_BIGX = 1  # moe-mech BIG-X (team-lead 05:3x robustness): 1 = the CFG_BIG path to BIGX_MAX - 1 tokens (v12: 511; bs 511 -> 512 was 271 -> 387 us, SGLang flat); 0 = v12; read per call
BIGX_MAX = 4097  # moe-mech BIG-X: CFG_HUGE from here when M_BIGX


def _gb_max() -> int:  # moe-mech BIG-X: the first CFG_HUGE batch
    return BIGX_MAX if M_BIGX else GB_MAX


GB_MIN, GB_MAX = 65, 512  # moe_gb batches (v10's CFG_BIG range: 32-token units, no K split); from 512 CFG_HUGE
GW_MIN = 65  # MoE stack v20 GWMIN (fresh-moe, gates PASS #3629; was 100). (box 1 nhw: was 240 before the cheaper decode) from here the down GEMM is moe_gw (warpgroup MMAs). Fresh-process sweep vs v10, 2 routings
                          # each: mma.sync down 1.012 / 1.010 / 1.015 at 200 / 256 / 300 tokens, moe_gw 0.985 / 1.019 / 1.035
GB_ST = 4                 # ring stages (cp.async), as v10's ST_LARGE
M_SCAPV1 = 1  # MoE stack v2 (moescale 04:5x, team-lead 04:4x): ON. box3: SMALLCAP's v1 part (host-only GUF down grid cap at 3-8 tokens; moescale #1100); read per call
SCAPV1_UNITS = 16  # the p99.99 unit count at 8 tokens (fresh-moe route_sim); the item loop takes any overflow
M_GWSPK = 1  # arch2 GWS-PEEK (MoE.md item 48): 1 = pk1 (peek, then store only if first), 2 = pk2 (store, then peek); read per call
M_URFIX = 1  # arch2 UR-FIX (MoE v29): 1 = the D8 gate/up launches (MODE 1) run URF 1 (moe_gemm / moe_gemmch) or 3 (moe_gemmc) (opaque ring bases: no mis-encoded LDGSTS [R + UR0 + imm], desc[UR1]); read per call
M_XWYR = 1  # MoE v29: XWYR-FIX on (arch2 #5017, ruled STACK PIECE 10:1x). fresh-moe XWYR (c) (MoE.md item 41): 1 = the 1-2-token GUF down (DUNR) runs UNR 2, the decode-ahead K loop (step s+1's LDS + decode under step s's mma.sync); read per call
M_DUNR = 1  # MERGED stack v6 (moescale mk_stack6.py; #1700 + its confirmation). web-latency (mk_dunr.py): 1 = the d1 GUF down's K loop with its passes unrolled (#1700); read per call
M_KSV = 1  # MERGED stack v5 (#1404). moescale KSV (Codex fresh-levers #1): 1 = the K-split tail's FP32 partials vector-major ([q][tid]); read per call
M_KD2 = 7  # MERGED stack v4 (KD2 head-to-head LEADER RHX #1366 + release gate). box3 K-loop diet II (L7804 + L7826; moescale build): bit 1 R (rolled last-pass peel) / 2 H (step-0 hoist) / 4 X (NG <= 2 X-row prune) / 8 P (unrolled peel on moe_gw + moe_gws v32; PHXL = 15); read per call
M_GWS = 2  # MERGED 10-27 05:5x (STACK PIECE #1223: v32 -1.15 / -1.07 us, cold-predecessor read). box3 GW-STRIDE (moescale build): 1 = every D8 gw launch (gwu / gw / gw5 / gws) runs its GWS form on the warp-major copies b13n8s / b2n8s, 2 = the same except moe_gw5 (v16 down) stays D8; read per call
M_A16 = 6  # claude-armoe2-h A16P64: + bit 4 (d16 gate/up on alu16 with the pm64 twin); MoE stack v3 piece 2 (STACK PIECE #1273, d32 -0.91 / -0.85 us; moescale merge 06:4x). box3 ALU16 (box5): 1 = moe_gemm's gate/up at <= SMALL_M tokens on alu16 (w13a); read per call
M_DEC8 = 7  # MoE stack 10-27 04:2x: bit 1 arm 1 (#1152) + bit 2 d16 / d32 (§4 piece, #1153) + bit 4 v32 (#1160). box3 DEC8 (moescale build; scope team-lead 03:5x): bit 1 = moe_gwu + moe_gw5 below GW5_MAX tokens (v16) on b13n8 / b2n8, bit 2 = the MODE 2 down at 3 .. SMALL_M tokens on w2n8 (_d8dn); read per call
M_NMV1D8 = 1  # MoE stack v10: D8-V1, PARK by the line, ENTERS by the stacking rule (NM1R #2441, v1 -0.27 / -0.30 us); v1's GUF down (3..8 tokens) on D8 / w2n8; read per call

M_SKPC = 2  # web-attn SKPC (MoE row 68b): 1 = the v16 / v32 gate/up (moe_gwu + moe_gwu4) on b13n8s_pc (6-bit scale codes, 4480-B passes) when prepare()
            # built it; 2 = moe_gwu only (v16 class: #3270 read v32's moe_gwu4pc +0.89 us slower, v16 -1.35); 3 = as 1 on the padded
            # copy b13n8s_pd (twins moe_gwupd / moe_gwu4pd keep v15's 294,912-B tile stride, as moescale's KO); read per call
M_SKPCD = 0  # web-attn SKPC-D (MoE row 68c, after 68b's verdict; moescale): 1 = the v32 down moe_gw + K-split tail moe_gws on b2n8s_pc, same codec; read per call
_SRC_WPC = {}


def _src_wpc(pad=False):  # web-attn SKPC: _SRC_W with per-pass W addressing (moescale's SKP-PASS edits, 128-B scale planes) and the scale
    if pad not in _SRC_WPC:  # decode; pad: the twins keep v15's 64 x GB_SS tile base (b13n8s_pd: each packed tile padded back to 294,912 B)
        t = _SRC_W
        macros = ("#define SKPB 4480\n#define SKSB 128\n"
                  "#define SKPC(s) (GWS ? ((((s) >> 2) * SKPB) + (((s) & 3) * 1024)) : ((s) * WSTEP))\n"
                  "#define SKPS(s) (GWS ? ((((s) >> 2) * SKPB) + (((s) & 3) * SKSB)) : ((s) * WSTEP))\n")
        for a, b, n in (
            ("  constexpr int WCW = GWS ? GS_CW : 0, WCS = GWS ? GS_CS : 0;  // GW-STRIDE: centred per-pass bases\n",
             "  constexpr int WCW = GWS ? GS_CW : 0, WCS = GWS ? GS_CS : 0;  // GW-STRIDE: centred per-pass bases\n"
             "  static_assert(!GWS || ST == 4, \"SKPC: 4-step passes\");\n", 1),
            ("  const unsigned char* wl = wg + warp * (GWS ? 64 * GB_WS : GB_WS) + lane * 16 + k0 * WSTEP;\n",
             "  const unsigned char* wl = wg + warp * (GWS ? 16 * SKPB : GB_WS) + lane * 16 + SKPC(k0);\n", 1),
            ("  const unsigned char* wls = wg + warp * (GWS ? 64 * GB_WS : GB_WS) + 1024 + lane * 4 + k0 * WSTEP;\n",
             "  const unsigned char* wls = wg + warp * (GWS ? 16 * SKPB : GB_WS) + (GWS ? 4096 : 1024) + lane * 4 + SKPS(k0);\n", 1),
            ("    cp16h(wsm + buf * GB_SS, wl + step * WSTEP, polw);\n    cp16h(wsm + buf * GB_SS + 512, wl + step * WSTEP + 512, polw);\n    cp4h(ssm + buf * GB_SS, wls + step * WSTEP, polw);\n",
             "    cp16h(wsm + buf * GB_SS, wl + SKPC(step), polw);\n    cp16h(wsm + buf * GB_SS + 512, wl + SKPC(step) + 512, polw);\n"
             "    if (!GWS || buf != 3) cp4h(ssm + buf * GB_SS, wls + SKPS(step), polw);  // web-attn SKPC: step 3's scales ride planes 0-2\n", 1),
            ("const unsigned char *wb = wl + (s0 + ST - 1) * WSTEP + WCW, *wbs = wls + (s0 + ST - 1) * WSTEP + WCS;",
             "const unsigned char *wb = wl + (GWS ? ((s0) >> 2) * SKPB : (s0 + ST - 1) * WSTEP) + WCW, *wbs = wls + (GWS ? ((s0) >> 2) * SKPB : (s0 + ST - 1) * WSTEP) + WCS;", 4),
            ("cp16h(wsm + lb * GB_SS, wb + (buf * WSTEP - WCW), polw);", "cp16h(wsm + lb * GB_SS, wb + ((GWS ? SKPC(buf + ST - 1) : buf * WSTEP) - WCW), polw);", 4),
            ("cp16h(wsm + lb * GB_SS + 512, wb + (buf * WSTEP - WCW + 512), polw);", "cp16h(wsm + lb * GB_SS + 512, wb + ((GWS ? SKPC(buf + ST - 1) : buf * WSTEP) - WCW + 512), polw);", 4),
            ("cp4h(ssm + lb * GB_SS, wbs + (buf * WSTEP - WCS), polw);",
             "if (!GWS || lb != 3) cp4h(ssm + lb * GB_SS, wbs + ((GWS ? SKPS(buf + ST - 1) : buf * WSTEP) - WCS), polw);", 4),
            ("__launch_bounds__(128, 5) moe_gwu(", "__launch_bounds__(128, 5) moe_gwupc(", 1),
            ("__launch_bounds__(128, 4) moe_gwu4(", "__launch_bounds__(128, 4) moe_gwu4pc(", 1),
            ("__global__ void __launch_bounds__(128) moe_gw(", "__global__ void __launch_bounds__(128) moe_gwdpc(", 1),
            ("__global__ void __launch_bounds__(128) moe_gws(", "__global__ void __launch_bounds__(128) moe_gwspc(", 1)):
            assert t.count(a) == n, (a[:70], t.count(a))
            t = t.replace(a, b)
        # the decode: only inside gw_item (gb_item reads its own scale words unchanged)
        g0 = t.index("__device__ __forceinline__ void gw_item(")
        g1 = t.index("\n}\n", g0)
        body = t[g0:g1]
        wg_old = "  const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * 64 * GB_SS;\n"
        assert body.count(wg_old) == 1
        body = body if pad else body.replace(wg_old, "  const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * (GWS ? 64 * SKPB : 64 * GB_SS);  // web-attn SKPC: a b13n8s_pc tile is 4 warps x 16 passes x 4480 B\n")
        sa = "  static_assert(!GWS || ST == 4, \"SKPC: 4-step passes\");\n"
        assert body.count(sa) == 1
        body = body.replace(sa, sa + "  constexpr u32 SKOR = (FASTS && SC == 2) ? 0u : 0x40404040u;  // web-attn SKPC: scale4_pair adds the 0x40 bit in its constant\n")
        sp_old = "scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb);"
        assert body.count(sp_old) == 8, body.count(sp_old)
        body = body.replace(sp_old, "scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb, GWS ? 0x7B807B80u : 0x77807780u);  // web-attn SKPC")
        sv_old = "const u32 sv = *(const u32*)(wsv + buf * GB_SS);"
        assert body.count(sv_old) == 4, body.count(sv_old)
        head = "for (int buf = 0; buf < ST; ++buf)"
        sv_reg = ("u32 sv;  // web-attn SKPC: steps 0-2 decode their plane word (6-bit codes); step 3's bits gather in p3 over the pass (by step 3\n"
                  "      if constexpr (GWS) {  // the main loop has refilled buffers 0-1 with the next pass, so planes 0-1 are gone)\n"
                  "        if (buf < 3) {\n"
                  "          const u32 w = *(const u32*)(wsv + buf * GB_SS);\n"
                  "          sv = (w & 0x3F3F3F3Fu) | SKOR;\n"
                  "          if (buf == 0) p3 = w >> 6;\n"
                  "          else if (buf == 1) p3 = (p3 & 0x03030303u) | ((w >> 4) & 0xFCFCFCFCu);\n"
                  "          else p3 = (p3 & 0x0F0F0F0Fu) | ((w >> 2) & 0xF0F0F0F0u);\n"
                  "        } else {\n"
                  "          sv = (p3 & 0x3F3F3F3Fu) | SKOR;\n"
                  "        }\n"
                  "      } else {\n"
                  "        sv = *(const u32*)(wsv + buf * GB_SS);\n"
                  "      }")
        sv_roll = ("u32 sv;  // web-attn SKPC: the rolled last pass refills only buffer 3 (codes, at buf 0), so step 3 reads planes 0-2 directly\n"
                   "      if constexpr (GWS) {\n"
                   "        if (buf < 3) sv = (*(const u32*)(wsv + buf * GB_SS) & 0x3F3F3F3Fu) | SKOR;\n"
                   "        else sv = ((*(const u32*)wsv >> 6) & 0x03030303u) | ((*(const u32*)(wsv + GB_SS) >> 4) & 0x0C0C0C0Cu)\n"
                   "                | ((*(const u32*)(wsv + 2 * GB_SS) >> 2) & 0x30303030u) | SKOR;\n"
                   "      } else {\n"
                   "        sv = *(const u32*)(wsv + buf * GB_SS);\n"
                   "      }")
        nroll = 0
        for _ in range(4):  # last site first, so earlier offsets stay valid
            j = body.rindex(sv_old)
            h = body.rindex(head, 0, j)
            l0 = body.rindex("\n", 0, h) + 1  # the for line
            p0 = body.rindex("\n", 0, l0 - 1) + 1  # the pragma line above it
            prag = body[p0:l0].strip()
            assert prag in ("#pragma unroll", "#pragma unroll 1"), prag
            if prag == "#pragma unroll 1":
                nroll += 1
                body = body[:j] + sv_roll + body[j + len(sv_old):]
            else:
                body = body[:j] + sv_reg + body[j + len(sv_old):]
                body = body[:p0] + "    u32 p3 = 0;  // web-attn SKPC: step 3's scale bits, gathered over the pass\n" + body[p0:]
        assert nroll == 1, nroll
        t = t[:g0] + body + t[g1:]
        sp_def = "__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {"
        assert t.count(sp_def) == 1
        t = t.replace(sp_def, "__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb, u32 c) {  // web-attn SKPC: the constant as a parameter\n"
                      "  sa = __byte_perm(v, 0, 0x4140) * k16 + c;\n  sb = __byte_perm(v, 0, 0x4342) * k16 + c;\n}\n" + sp_def)
        if pad:  # the padded twins: moe_gw*pc -> moe_gw*pd
            for k in ("moe_gwupc(", "moe_gwu4pc(", "moe_gwdpc(", "moe_gwspc("):
                assert t.count(k) == 1, k
                t = t.replace(k, k.replace("pc(", "pd("))
        _SRC_WPC[pad] = macros + t
    return _SRC_WPC[pad]


def _skpc_on(gs, state):
    return bool(M_SKPC) and gs and state.get("b13n8s_pc") is not None


def _skpc(name, gs, state):  # web-attn SKPC: the gate/up's twin name when the codec is on (warp-major path only)
    if not _skpc_on(gs, state) or (M_SKPC == 2 and name.startswith("moe_gwu4<")):
        return name
    sfx = "pd" if M_SKPC == 3 else "pc"  # M_SKPC 3: the padded twins (v15's tile stride)
    return name.replace("moe_gwu4<", f"moe_gwu4{sfx}<", 1).replace("moe_gwu<", f"moe_gwu{sfx}<", 1)


def _skpcd_on(g, state):  # web-attn SKPC-D: the v32 down / K-split tail on b2n8s_pc (MoE row 71 scope)
    return bool(M_SKPCD) and g and state.get("b2n8s_pc") is not None


def _skpcd(name, g, state):  # web-attn SKPC-D: the down's / tail's twin name when the codec is on (warp-major b2n8s only)
    if not _skpcd_on(g, state):
        return name
    return name.replace("moe_gws<", "moe_gwspc<", 1).replace("moe_gw<", "moe_gwdpc<", 1)


def _skpc_args(gargs, nk, state):  # web-attn SKPC: a twin (by its launched name) reads the repacked buffer
    if nk.startswith(("moe_gwupd<", "moe_gwu4pd<")):
        return [state["b13n8s_pd"]] + gargs[1:]
    return [state["b13n8s_pc"]] + gargs[1:] if nk.startswith(("moe_gwupc<", "moe_gwu4pc<")) else gargs


def _skpc_pack(b):
    """b13n8s [E, tiles, 4 warps, 64 steps, 1152] -> [E, tiles, 4, 16 passes, 4480]: the pass's 4 x 1024 code bytes, then 3 planes x 32
    lanes x 4 B: low 6 bits = step k's scale byte, top 2 bits = bits 2k..2k+1 of step 3's; None if a scale byte is outside [0x40, 0x7F]."""
    e, t, w = b.shape[:3]
    v = b.view(e, t, w, 16, 4, 1152)
    sc = v[..., 1024:].reshape(e, t, w, 16, 4, 32, 4)  # [E, tiles, warp, pass, step, lane, byte]
    if not bool(((sc & 0xC0) == 0x40).all()):
        return None
    low, s3 = sc & 0x3F, sc[..., 3, :, :] & 0x3F
    planes = torch.stack([low[..., k, :, :] | (((s3 >> (2 * k)) & 3) << 6) for k in range(3)], dim=-3)  # [.., pass, plane, lane, byte]
    out = torch.cat([v[..., :1024].reshape(e, t, w, 16, 4096), planes.reshape(e, t, w, 16, 384)], -1).contiguous()
    return out


def _skpc_pad(pc):  # web-attn SKPC M_SKPC 3: each packed tile (4 warps x 16 x 4480 = 286,720 B) back on v15's 294,912-B tile stride, zero gap
    if pc is None:
        return None
    e, t = pc.shape[:2]
    out = torch.zeros((e, t, 64 * 4608), dtype=pc.dtype, device=pc.device)
    out[..., :pc[0, 0].numel()] = pc.reshape(e, t, -1)
    return out


M_SKGC = 2  # MERGED MoE stack v17 (moescale; row 74b SK16 KEEP #3297). moescale SKG-CODEC (row 74): 1 = the 1-64-token moe_gemm path reads its scales as 3 planes per 4-step pass (lossless 6-bit); 2 = SKG16 (row 74b): only G 2 launches (9-64 tokens); 3 = SKGP16: G 2 only, planes at v15's 8-KB tile stride (moe_gemmcp); read per call
_SRC_GCP = []


def _src_gcp():  # moescale SKGP16: the SKG-CODEC twin with v15's tile-pair stride (64 plane slots, 48 used), renamed moe_gemmcp
    if not _SRC_GCP:
        t = _src_gc()
        for a, b, n in (("* (NSTEP / 4 * 3) + (k0 >> 2) * 3) * 32 + lane;", "* NSTEP + (k0 >> 2) * 3) * 32 + lane;", 3),
                        (") moe_gemmc(const uint4* __restrict__ W, const u32* __restrict__ S,", ") moe_gemmcp(const uint4* __restrict__ W, const u32* __restrict__ S,", 1)):
            assert t.count(a) == n, (a[:70], t.count(a))
            t = t.replace(a, b)
        _SRC_GCP.append(t)
    return _SRC_GCP[0]
_SKGC_CUR = []  # fresh-moe v21: this call's (source, planes, padded) from the passed state (kernel_fn sets it; no id() registry)
_SRC_GC = []

M_H6SK = 1  # MoE v27 (hd-moe; web-moe H6-SK16 #4703, team-lead fast-lane ruling 05:3x). web-moe H6-SK16 (#4653): 1 = the G 2 FASTS moe_gemmc launches (9-64 tokens) run moe_gemmch on the halfword planes s13gch / s2gch; read per call
_SRC_GCH = []


def _src_gch():  # web-moe H6-SK16: moe_gemmc's source with each plane word decoded straight to scale4_pair's sa / sb, renamed moe_gemmch
    if not _SRC_GCH:
        t = _src_gc()
        helper = ("__device__ __forceinline__ void h6sk_dec(u32 w, const int j, u32& h3a, u32& h3b, u32& sa, u32& sb) {  // web-moe H6-SK16\n"
                  "  if (j == 3) { sa = h3a; sb = h3b; return; }\n"
                  "  sa = ((w & 0x003F003Fu) << 4) + 0x7B807B80u;\n"
                  "  sb = ((w & 0x0FC00FC0u) >> 2) + 0x7B807B80u;\n"
                  "  if (j == 0) h3a = ((w & 0xF000F000u) >> 8) + 0x7B807B80u;\n"
                  "  else if (j == 1) { h3a += (w & 0x30003000u) >> 4; h3b = ((w & 0xC000C000u) >> 10) + 0x7B807B80u; }\n"
                  "  else h3b += (w & 0xF000F000u) >> 6;\n"
                  "}\n")
        for a, b, n in (
            ("__device__ __forceinline__ u32 skc_dec(", helper + "__device__ __forceinline__ u32 skc_dec(", 1),
            ("u32 skg = 0;  // SKG-CODEC: this pass's planes, step 3's gather",
             "u32 skg = 0, h3a = 0u, h3b = 0u;  // SKG-CODEC + web-moe H6-SK16: step 3's halfword gather", 8),
            ("const u32 sv = skc_dec(*(const u32*)((const unsigned char*)wsv + buf * WSB), buf, skg);  // SKG-CODEC",
             "const u32 skw = *(const u32*)((const unsigned char*)wsv + buf * WSB); const u32 sv = skc_dec(skw, buf, skg);"
             " u32 sva, svb; h6sk_dec(skw, buf, h3a, h3b, sva, svb);  // web-moe H6-SK16 (sv: the dead non-FASTS branch only)", 8),
            ("scale4_pair(sv, k16, sa, sb);", "sa = sva; sb = svb;  // web-moe H6-SK16: halfword planes", 8),
            (") moe_gemmc(const uint4* __restrict__ W, const u32* __restrict__ S,", ") moe_gemmch(const uint4* __restrict__ W, const u32* __restrict__ S,", 1)):
            assert t.count(a) == n, (a[:70], t.count(a))
            t = t.replace(a, b)
        _SRC_GCH.append(t)
    return _SRC_GCH[0]


def _h6sk_pack(sc):  # web-moe H6-SK16: [E, P, 64, 32, 4] uint8 -> [E, P, 16, 3, 32, 4] plane bytes in the halfword layout (None if a byte is outside [0x40, 0x7F])
    if not bool(((sc & 0xC0) == 0x40).all()):
        return None
    E, P = sc.shape[:2]
    out = torch.empty((E, P, 16, 3, 32, 4), dtype=torch.uint8, device=sc.device)
    for x in range(E):  # one expert at a time: int64 words of every expert would be ~8x the scale bytes
        c = (sc[x].view(P, 16, 4, 32, 4) & 0x3F).to(torch.int64)  # [tile, pass, step, lane, byte]
        d = c[:, :, 3]
        sp = (((d[..., 0] & 15), (d[..., 1] & 15)),
              (((d[..., 0] >> 4) & 3) | ((d[..., 2] & 3) << 2), ((d[..., 1] >> 4) & 3) | ((d[..., 3] & 3) << 2)),
              (((d[..., 2] >> 2) & 15), ((d[..., 3] >> 2) & 15)))
        w = [c[:, :, k, :, 0] | (c[:, :, k, :, 2] << 6) | (sp[k][0] << 12) | (c[:, :, k, :, 1] << 16) | (c[:, :, k, :, 3] << 22) | (sp[k][1] << 28)
             for k in range(3)]
        rec = torch.stack([torch.stack([wk & 63, (wk >> 16) & 63, (wk >> 6) & 63, (wk >> 22) & 63], dim=-1) for wk in w]
                          + [torch.stack([((w[0] >> 12) & 15) | (((w[1] >> 12) & 3) << 4), ((w[0] >> 28) & 15) | (((w[1] >> 28) & 3) << 4),
                                          ((w[1] >> 14) & 3) | (((w[2] >> 12) & 15) << 2), ((w[1] >> 30) & 3) | (((w[2] >> 28) & 15) << 2)], dim=-1)],
                          dim=2)  # the kernel's decode, back to codes: [tile, pass, step, lane, byte]
        assert torch.equal(rec, c), "H6-SK16 pack is not lossless"
        pw = torch.stack(w, dim=2)  # [tile, pass, plane, lane]
        out[x] = torch.stack([(pw >> (8 * j)) & 0xFF for j in range(4)], dim=-1).to(torch.uint8)  # little-endian bytes
    return out


def _skgc_pack(sc):  # moescale SKG-CODEC: [E, P, 64, 32, 4] uint8 -> [E, P, 16, 3, 32, 4] planes (None if a byte is outside [0x40, 0x7F])
    if not bool(((sc & 0xC0) == 0x40).all()):
        return None
    E, P = sc.shape[:2]
    w = sc.view(E, P, 16, 4, 32, 4)
    hi = w[:, :, :, 3] & 0x3F
    planes = torch.stack([(w[:, :, :, j] & 0x3F) | (((hi >> (2 * j)) & 0x3) << 6) for j in range(3)], dim=3).contiguous()
    dec = [(planes[:, :, :, j] & 0x3F) | 0x40 for j in range(3)]
    dec.append(((planes[:, :, :, 0] >> 6) | ((planes[:, :, :, 1] >> 6) << 2) | ((planes[:, :, :, 2] >> 6) << 4)) | 0x40)
    assert torch.equal(torch.stack(dec, dim=3).view_as(sc), sc), "SKG-CODEC pack is not lossless"
    padded = torch.zeros_like(sc)  # moescale SKGP16: the same planes at v15's tile-pair stride (64 slots, the first 48 used)
    padded.view(E, P, 64, 32, 4)[:, :, :48] = planes.view(E, P, 48, 32, 4)
    return planes, padded  # fresh-moe v21: the caller keeps both in the state (copy-stable)


def _src_gc():  # moescale SKG-CODEC: _SRC with moe_gemm's scale stream on 3 planes per 4-step pass, the kernel renamed moe_gemmc
    if not _SRC_GC:
        t = _SRC
        helper = ("__device__ __forceinline__ u32 skc_dec(u32 raw, const int j, u32& g) {  // moescale SKG-CODEC: step j's exact E4M3 bytes\n"
                  "  if (j == 3) return g;\n"
                  "  if (j == 0) g = ((raw >> 6) & 0x03030303u) | 0x40404040u;\n"
                  "  else if (j == 1) g |= (raw >> 4) & 0x0C0C0C0Cu;\n"
                  "  else g |= (raw >> 2) & 0x30303030u;\n"
                  "  return (raw & 0x3F3F3F3Fu) | 0x40404040u;\n"
                  "}\n")
        for a, b, n in (
            ("__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {",
             helper + "__device__ __forceinline__ void scale4_pair(u32 v, u32 k16, u32& sa, u32& sb) {", 1),
            ("const u32* sp = S + ((size_t)(e * TP + nt) * NSTEP + k0) * 32 + lane;",
             "const u32* sp = S + ((size_t)(e * TP + nt) * (NSTEP / 4 * 3) + (k0 >> 2) * 3) * 32 + lane; static_assert(ST == 4 && KST % 4 == 0, \"SKG-CODEC: whole 4-step passes\");  // SKG-CODEC planes", 1),
            ("const u32* xsp = S + ((size_t)(nxe * TP + xnt) * NSTEP + k0) * 32 + lane;",
             "const u32* xsp = S + ((size_t)(nxe * TP + xnt) * (NSTEP / 4 * 3) + (k0 >> 2) * 3) * 32 + lane;  // SKG-CODEC planes", 1),
            ("const u32* sp = S + ((size_t)(e * 256 + nt) * NSTEP + k0) * 32 + lane;",
             "const u32* sp = S + ((size_t)(e * 256 + nt) * (NSTEP / 4 * 3) + (k0 >> 2) * 3) * 32 + lane; static_assert(ST == 4 && KST % 4 == 0, \"SKG-CODEC: whole 4-step passes\");  // SKG-CODEC planes", 1),
            ("cp4h(ssm + buf * WSB, sp + step * 32, polw);",
             "if ((step & 3) != 3) cp4h(ssm + buf * WSB, sp + ((step >> 2) * 3 + (step & 3)) * 32, polw);  // SKG-CODEC: no plane at step 3", 1),
            ("const u32* spb = sp + (s0 + ST - 1) * 32;", "const u32* spb = sp + (s0 >> 2) * 96; u32 skg = 0;  // SKG-CODEC: this pass's planes, step 3's gather", 8),
            ("cp4h(ssm + lb * WSB, spb + buf * 32, polw);", "if (buf != 0) cp4h(ssm + lb * WSB, spb + (buf + 2) * 32, polw);  // SKG-CODEC: step s0+buf+3's plane", 8),
            ("const u32 sv = *(const u32*)((const unsigned char*)wsv + buf * WSB);",
             "const u32 sv = skc_dec(*(const u32*)((const unsigned char*)wsv + buf * WSB), buf, skg);  // SKG-CODEC", 8),
            ("(MODE == 2 && NW == 4 && G <= 2) ? DN_MINB : (UNR ? 2 : 1)) moe_gemm(const uint4* __restrict__ W, const u32* __restrict__ S,",
             "(MODE == 2 && NW == 4 && G <= 2) ? (G == 1 ? 5 : 4) : (UNR ? 2 : 1)) moe_gemmc(const uint4* __restrict__ W, const u32* __restrict__ S,", 1)):  # min blocks = v15's occupancy: gate run 1 (uncapped) d16 / d32 D8 down 133 regs = 3 CTAs/SM (v15 4); run 2 (4 for both) v1 GUF down 102 regs = 4 (v15 5)
            assert t.count(a) == n, (a[:70], t.count(a))
            t = t.replace(a, b)
        _SRC_GC.append(t)
    return _SRC_GC[0]

M_MS1 = 1  # moe-mech MS1: 1 = NG1 gw_item steps on mma.sync + ldmatrix (no proxy fence); 0 = the parent's wgmma; read per call
M_GW5 = 1  # moescale GW5: 1 = the down GEMM as moe_gw5 (__launch_bounds__(128, 5), 5 CTAs/SM); 0 = the parent's moe_gw
M_GW5_SMEM = 0  # moescale GW5 A/B pin: extra dynamic smem per down CTA (10240 = 4 CTAs/SM)
GW5_MAX = 200  # moescale GW5: moe_gw5 only below this many tokens (v16 -1.25 us; v32 +1.22 at 5/SM)
GB_SC = 2                 # moe_gb / moe_gw scale conversion: 0 scale4_fast, 1 its shift as an FMA-pipe IMAD, 2 scale4_pair
GB_OPQ = 1                # moe_gb / moe_gw per-step copies from opaque per-block bases (v14's small-batch addressing)
GU_WG = True  # gate/up GEMM on warpgroup MMAs (moe_gwu) from GU_WG_MIN to 511 tokens
M_GWU4 = 1  # web-moe v12 (MPT11 STACK PIECE #2666): ON. moe-mech PAIR4-L: 1 = the 65-511-token gate/up on moe_gwu4 (4 CTAs/SM) instead of moe_gwu; read per call
M_PAIR = 2  # web-moe v12: full-run pairs (MULTIPAIR). moe-mech PAIR4-L: with M_GWU4, 1 = pair items (decode once for a multi-unit expert's first two units), 0 = all single (SC)
M_FHEAD = 1  # MERGED MoE stack v19 (fresh-moe; FHEAD KEEP #3516). moe-mech FHEAD (MoE row FHEAD): 1 = at the moe_xperm + moe_prep2 sizes (100-512 tokens) one head grid moe_head does both; exact; read per call


def _fh_ok(m):  # moe-mech FHEAD: where today's path runs moe_prep2 right after moe_xperm
    return bool(M_FHEAD) and PREP2 and 8 * m <= 4096 and not (M_P4S and P4S_MIN <= m <= P4S_MAX)


M_DNMP = 2  # MERGED MoE stack v20 (fresh-moe; DN-MP v5 KEEP #3723). moe-mech DN-MP v5: the v32 down on moe_gwp4 + per-unit roles from moe_head5: 1 = SC (roles 0), 2 = ON; read per call
M_P4S = 0  # web-moe v12: PAIR4-S off (moe_gwu4 MULTIPAIR runs 129..319). MoE stack v8 (moescale mk_stack8.py). moe-mech PAIR4-S: 1 = pairs on K1 (moe_gwp, 1 CTA/SM) beside v6's moe_gwu at 4 CTAs/SM (K2), work split per call by moe_prep2s; 2 = SC (the same split and kernels, no pairs); 0 = v6; read per call
P4S_MIN, P4S_MAX = 129, 319  # moe-mech PAIR4-S window (v32's 256 tokens; v16's 128 joins with P4S_MIN <= 128, a reported arm)
GU_WG_MIN = 65  # MoE stack v20 GWMIN (fresh-moe, gates PASS #3629; was 100). (box 1 nhw: was 240 before the cheaper decode) = GW_MIN: 16 seeds, v17gu (moe_xperm after moe_prep) v32 -3.9 us, v16 +5.2
XPERM_CTAS = 1024  # moe_xperm grid cap (m * 2 CTAs of 256 threads x 16 B): one resident wave, so its PDL trigger fires at once
GB_GU_CTAS = 5            # gate/up CTAs per SM at most: on fresh routings 5 beats 4 (v16 -0.7%, v32 -1.5..-1.8%;
                          # 4 had won under a fixed routing; box 3 found it on the layer's inputs)


def _gb_smem(st: int) -> int:
    return st * (32 * 72 * 2 + 4608)


def _gw_smem(st: int) -> int:
    return st * (4096 + 4608) + 1024  # + alignment slack: the swizzled token tiles start on 1024 B


def _gw_smem4(st: int) -> int:  # moe-mech PAIR4-L: 64-row (8 KB) token stages for the pair items
    return st * (8192 + 4608) + 1024


def _p4s_kernel(name: str, smem: int, same: bool = False) -> str:
    """moe-mech PAIR4-S: the kernel K2 (v6's moe_gwu compiled again as its own module: same source and name, so the same SASS; v6's own
    moe_gwu object is untouched) or K1 (same=True: moe_gwp, cached under its own name), with the max smem carveout preference (CORES #1551:
    an SM takes K1's CTA beside 4 of K2's only at the max split). Returns its _KERNELS key for _launch."""
    key = name if same else "p4s:" + name
    if key not in _P4S:
        k = _kernel(name, smem) if same else _hpa_compile(_SRC_W, name, compute_capability="90a")
        if not same and smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        rc = torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func, 9, 100)  # 9 = PREFERRED_SHARED_MEMORY_CARVEOUT
        assert rc == 0, f"cuFuncSetAttribute(carveout) {name}: {rc}"
        _KERNELS[key] = k
        _P4S.add(key)
    return key


_P4S: set = set()


def _gb_name(mode: int, perm: bool, fast_ok: bool) -> str:
    return (f"moe_gb<{mode}, {GB_ST}, {'true' if FAST_SCALES and fast_ok else 'false'}, {'true' if perm else 'false'}, "
            f"{GB_SC}, {GB_OPQ}>")


def _tf(v) -> str:
    return "true" if v else "false"


def _gwu_name(perm: bool, fast_ok: bool, d8: bool = False, gs: bool = False, kd2: int = 0) -> str:
    if kd2:  # box3 KD2: every template argument explicit, then KD2
        return f"moe_gwu<{GB_ST}, {_tf(FAST_SCALES and fast_ok)}, {GB_SC}, {GB_OPQ}, {_tf(perm)}, {_tf(M_MS1)}, {_tf(d8)}, {_tf(gs)}, {kd2}>"
    return (f"moe_gwu<{GB_ST}, {'true' if FAST_SCALES and fast_ok else 'false'}, {GB_SC}, {GB_OPQ}, "
            f"{'true' if perm else 'false'}{(', ' + ('true' if M_MS1 else 'false') + ', true' + (', true' if gs else '')) if d8 else (', true' if M_MS1 else '')}>")


def _gw_name(fast_ok: bool, gw5=None, d8: bool = False, gs: bool = False, kd2: int = 0, lb: bool = False) -> str:
    gw5 = M_GW5 if gw5 is None else gw5
    if kd2:  # box3 KD2: every template argument explicit, then KD2 (bit 8 on the v32 down: moe_gwl, __launch_bounds__(128, 4))
        return f"{'moe_gw5' if gw5 else ('moe_gwl' if lb and kd2 & 8 else 'moe_gw')}<{GB_ST}, {_tf(FAST_SCALES and fast_ok)}, {GB_SC}, {GB_OPQ}, {_tf(M_MS1)}, {_tf(d8)}, {_tf(gs)}, {kd2}>"
    return f"{'moe_gw5' if gw5 else 'moe_gw'}<{GB_ST}, {'true' if FAST_SCALES and fast_ok else 'false'}, {GB_SC}, {GB_OPQ}{(', ' + ('true' if M_MS1 else 'false') + ', true' + (', true' if gs else '')) if d8 else (', true' if M_MS1 else '')}>"  # moescale GW5


def _pack_b(codes: torch.Tensor, scales: torch.Tensor, mode: int) -> torch.Tensor:
    """moe_gb/moe_gw layout from the packed codes [E, tiles, 64, 32, 16] and scales [E, pairs, 64, 32, 4]: uint8
    [E, pairs / 4, 64 steps, 4 warps, 1152] = per (CTA tile of 4 pairs, step), each warp's first-tile codes, second-tile
    codes and pair scales, as the lanes read them (same bytes as the packed tensors, rearranged). Pairs as in
    _pack_scales."""
    e, pairs = scales.shape[0], scales.shape[1]
    c = codes.reshape(e, -1, 64, 512)
    if mode == 1:
        first, second = c[:, :pairs], c[:, pairs:]
    else:
        first, second = c.view(e, pairs, 2, 64, 512)[:, :, 0], c.view(e, pairs, 2, 64, 512)[:, :, 1]
    chunk = torch.cat((first, second, scales.reshape(e, pairs, 64, 128)), -1)  # [E, pairs, 64, 1152]
    return chunk.view(e, pairs // 4, 4, 64, 1152).permute(0, 1, 3, 2, 4).contiguous()


def _pack_codes(w: torch.Tensor, bits=None) -> torch.Tensor:
    """uint8 [N, K/2] (low nibble = even k) -> uint8 [N/16, 64, 32, 16]: per (16-row tile, 64-wide K step), lane
    r0*4+c gets rows r0, r0+8 at k = 64*step + 16c + 4j + v (j = MMA k16 block, v = 0..3) as 4 words (word j =
    block j); a0..a7 = (r0,v0), (r0,v1), (r0+8,v0), (r0+8,v1), (r0,v2), (r0,v3), (r0+8,v2), (r0+8,v3), the
    m16n8k16 A fragment, placed bit by bit as _BITS says."""
    n = w.shape[0]
    codes = torch.stack((w & 0xF, w >> 4), -1).reshape(n, KD)
    c = codes.view(n // 16, 2, 8, 64, 4, 4, 4).to(torch.int64)  # [tile, h (row r0 / r0+8), r0, step, c, j, v]
    vals = [c[:, h, ..., v] for h, v in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3))]
    word = torch.zeros_like(vals[0])
    for bit, i, b in (bits or _BITS):
        word |= ((vals[i] >> b) & 1) << bit
    by = torch.stack([((word >> (8 * i)) & 0xFF).to(torch.uint8) for i in range(4)], -1)  # [tile, r0, step, c, j, 4]
    return by.permute(0, 2, 1, 3, 4, 5).contiguous().view(n // 16, 64, 32, 16)


# box3 ALU16 (box5 check_alu16.py layout): (word of the pair, stored bit, value V, code bit); V < 8 = the pair's first word's
# a_V, V >= 8 = its second word's a_(V - 8); register r = V // 2 holds (a_2r', a_2r'+1) exactly as dec2's
_A16 = [(0, 0, 4, 0), (0, 1, 4, 1), (0, 2, 4, 2), (0, 3, 3, 3), (0, 4, 13, 0), (0, 5, 15, 3), (0, 6, 0, 0), (0, 7, 0, 1), (0, 8, 0, 2),
        (0, 9, 4, 3), (0, 10, 2, 0), (0, 11, 2, 1), (0, 12, 2, 2), (0, 13, 13, 3), (0, 14, 14, 2), (0, 15, 0, 3), (0, 16, 5, 0),
        (0, 17, 5, 1), (0, 18, 5, 2), (0, 19, 2, 3), (0, 20, 12, 0), (0, 21, 14, 3), (0, 22, 1, 0), (0, 23, 1, 1), (0, 24, 1, 2),
        (0, 25, 5, 3), (0, 26, 3, 0), (0, 27, 3, 1), (0, 28, 3, 2), (0, 29, 12, 3), (0, 30, 15, 2), (0, 31, 1, 3), (1, 0, 6, 0),
        (1, 1, 6, 1), (1, 2, 6, 2), (1, 3, 11, 3), (1, 4, 8, 0), (1, 5, 8, 1), (1, 6, 8, 2), (1, 7, 12, 1), (1, 8, 12, 2),
        (1, 9, 6, 3), (1, 10, 10, 0), (1, 11, 10, 1), (1, 12, 10, 2), (1, 13, 8, 3), (1, 14, 14, 0), (1, 15, 14, 1), (1, 16, 7, 0),
        (1, 17, 7, 1), (1, 18, 7, 2), (1, 19, 10, 3), (1, 20, 9, 0), (1, 21, 9, 1), (1, 22, 9, 2), (1, 23, 13, 1), (1, 24, 13, 2),
        (1, 25, 7, 3), (1, 26, 11, 0), (1, 27, 11, 1), (1, 28, 11, 2), (1, 29, 9, 3), (1, 30, 15, 0), (1, 31, 15, 1)]


def _pack_codes_a16(w: torch.Tensor) -> torch.Tensor:
    """box3 ALU16: _pack_codes with words (0, 1) and (2, 3) of each lane-step packed as one two-word group by _A16 (alu16's layout)."""
    n = w.shape[0]
    codes = torch.stack((w & 0xF, w >> 4), -1).reshape(n, KD)
    c = codes.view(n // 16, 2, 8, 64, 4, 4, 4).to(torch.int64)  # [tile, h, r0, step, c, j, v]
    vals = [c[:, h, ..., v] for h, v in ((0, 0), (0, 1), (1, 0), (1, 1), (0, 2), (0, 3), (1, 2), (1, 3))]
    word = torch.zeros_like(vals[0])  # [tile, r0, step, c, j]
    for wsel, bit, v, b in _A16:
        word[..., wsel::2] |= ((vals[v % 8][..., v // 8::2] >> b) & 1) << bit
    by = torch.stack([((word >> (8 * i)) & 0xFF).to(torch.uint8) for i in range(4)], -1)  # [tile, r0, step, c, j, 4]
    return by.permute(0, 2, 1, 3, 4, 5).contiguous().view(n // 16, 64, 32, 16)


def _pack_scales(sf: torch.Tensor, mode: int) -> torch.Tensor:
    """float8_e4m3fn [N, 256] -> uint8 [pairs, 64, 32, 4]: per (tile pair, 64-wide K step), lane r0*4+c gets the
    scales of k16-block 4*step + c for rows r0, r0+8 of the pair's first tile, then of its second tile. Pairs:
    (t, 256 + t) for gate/up (mode 1), (2t, 2t + 1) for down (mode 2)."""
    n = sf.shape[0]
    s = sf.view(torch.uint8).view(n // 16, 2, 8, 64, 4)  # [tile, h, r0, step, c]
    s = s.view(2, n // 32, 2, 8, 64, 4) if mode == 1 else s.view(n // 32, 2, 2, 8, 64, 4).transpose(0, 1)
    return s.permute(1, 4, 3, 5, 0, 2).contiguous().view(n // 32, 64, 32, 4)  # [pair, step, r0, c, tile, h]


def prepare(weights: Weights) -> dict:
    lo, n = 0, N_LOCAL  # ep8: this GPU's experts 0-31
    w13 = torch.stack([_pack_codes(weights["w13"][e]) for e in range(lo, lo + n)])
    s13 = torch.stack([_pack_scales(weights["w13_sf"][e], 1) for e in range(lo, lo + n)])
    gc13 = _skgc_pack(s13)  # moescale SKG-CODEC planes (None if a byte is out of range); fresh-moe v21: kept in the state
    w2 = torch.stack([_pack_codes(weights["w2"][e], _BITS_N) for e in range(lo, lo + n)])  # box 1 nhs
    # integer scale conversion is exact for positive normal E4M3 (sign 0, exponent field 1..15); else the cvt path
    fast_ok = all(bool(((b & 0x80) == 0).all() and ((b & 0x78) != 0).all())
                      for b in (weights["w13_sf"][lo:lo + n].view(torch.uint8), weights["w2_sf"][lo:lo + n].view(torch.uint8)))
    s2 = torch.stack([_pack_scales(weights["w2_sf"][e], 2) for e in range(lo, lo + n)])
    gc2 = _skgc_pack(s2)  # moescale SKG-CODEC planes
    for m in (1, 2, 16, 64, 128, 512, BIGX_MAX):  # moe-mech BIG-X: CFG_HUGE stays warm at BIGX_MAX
        g, ks1, ks2, st = _config(m)
        for mode, ks in ((1, ks1), (2, ks2)):
            _occupancy(_gemm_name(mode, g, ks, st, m, fast_ok), _gemm_smem(g, ks, st, mode), 32 * _warps(ks))
    for mode, perm in ((1, False), (1, True), (2, False)):
        _occupancy(_gb_name(mode, perm, fast_ok), _gb_smem(GB_ST))
    global M_MS1
    ms1_set = M_MS1
    for M_MS1 in (0, 1):  # moe-mech MS1: both forms in this module, whatever the switch says
        for g5 in (0, 1):  # moescale GW5: both, for same-module A/B
            _occupancy(_gw_name(fast_ok, g5), _gw_smem(GB_ST))
        _kernel(_gw_name(fast_ok, 0).replace("moe_gw<", "moe_gws<"), _gw_smem(GB_ST))
        for perm in (False, True):
            _occupancy(_gwu_name(perm, fast_ok), _gw_smem(GB_ST))
    M_MS1 = ms1_set
    global M_DEC8
    dec8_set = M_DEC8
    M_DEC8 = 2  # box3 DEC8: the in-scope D8 forms too, for the same-module switch (the v1 GUF down compiles on first use, as its parent)
    _occupancy(_gw_name(fast_ok, 1, True), _gw_smem(GB_ST))
    for g5 in (0, 1):  # box3 GW-STRIDE: the GS forms of every D8 gw kernel (gws and gw compile here too)
        _occupancy(_gw_name(fast_ok, g5, True, True), _gw_smem(GB_ST))
    _kernel(_gw_name(fast_ok, 0, True, True).replace("moe_gw<", "moe_gws<"), _gw_smem(GB_ST))
    for perm in (False, True):
        _occupancy(_gwu_name(perm, fast_ok, True, True), _gw_smem(GB_ST))
    for perm in (False, True):
        _occupancy(_gwu_name(perm, fast_ok, True), _gw_smem(GB_ST))
    for m in (16, 64):
        g, ks1, ks2, st = _config(m)
        _occupancy(_gemm_name(2, g, ks2, st, m, fast_ok), _gemm_smem(g, ks2, st, 2), 32 * _warps(ks2))
    M_DEC8 = dec8_set
    _kernel("moe_xperm")
    _kernel("moe_prep")
    _kernel("moe_prep2")
    _kernel("moe_final<true>")
    _kernel("moe_final<false>")
    _kernel("moe_final_d1<true>")
    _kernel("moe_final_d1<true, true>")  # moescale FPF
    torch.cuda.synchronize()
    return {
        "local": (lo, n), "fast": fast_ok,  # per bank: decoder choice follows this state's scales
        "w13": w13, "s13": s13, "gs13": weights["w13_gs"][lo:lo + n].float().contiguous(),
        "w2": w2, "s2": s2, "gs2": weights["w2_gs"][lo:lo + n].float().contiguous(),
        "s13gc": gc13[0] if gc13 else None, "s13gcp": gc13[1] if gc13 else None,  # fresh-moe v21: SKG-CODEC planes in the state
        "s2gc": gc2[0] if gc2 else None, "s2gcp": gc2[1] if gc2 else None,  # (a tree-copied state carries its own)
        "s13gch": _h6sk_pack(s13) if gc13 else None, "s2gch": _h6sk_pack(s2) if gc2 else None,  # web-moe H6-SK16 halfword planes
        "nw1": (1.0 + weights["post_norm_w"].float()).to(torch.bfloat16).contiguous(),  # BF16(1 + w) as SGLang, kept BF16
        # moe_gb / moe_gw layout, codes packed with _BITS_N (their decoders decn / dec2n)
        "b13": _pack_b(torch.stack([_pack_codes(weights["w13"][e], _BITS_N) for e in range(lo, lo + n)]), s13, 1),
        "b2": _pack_b(torch.stack([_pack_codes(weights["w2"][e], _BITS_N) for e in range(lo, lo + n)]), s2, 2),
        # box3 DEC8: the same weights in _BITS_N8 for the D8 readers (A/B copies)
        "w13a": torch.stack([_pack_codes_a16(weights["w13"][e]) for e in range(lo, lo + n)]),  # box3 ALU16
        "b13n8": _pack_b(torch.stack([_pack_codes(weights["w13"][e], _BITS_N8) for e in range(lo, lo + n)]), s13, 1),
        "b2n8": _pack_b(torch.stack([_pack_codes(weights["w2"][e], _BITS_N8) for e in range(lo, lo + n)]), s2, 2),
        "w2n8": torch.stack([_pack_codes(weights["w2"][e], _BITS_N8) for e in range(lo, lo + n)]),
        # box3 GW-STRIDE: the n8 copies warp-major ([E, pairs / 4, 4 warps, 64 steps, 1152]; same bytes)
        "b13n8s": _pack_b(torch.stack([_pack_codes(weights["w13"][e], _BITS_N8) for e in range(lo, lo + n)]), s13, 1).permute(0, 1, 3, 2, 4).contiguous(),
        "b2n8s": _pack_b(torch.stack([_pack_codes(weights["w2"][e], _BITS_N8) for e in range(lo, lo + n)]), s2, 2).permute(0, 1, 3, 2, 4).contiguous(),
        "guf_done": torch.zeros(512, dtype=torch.int32, device="cuda"),  # ft-moe-perwave PWPC-R2O: + rank counters done[256, 388)  # box 9 GUF unit counters + box 3 D1_R2MAP per-SM ranks
        # at [64, 196) (moe_final re-arms both)
    }


def route_prep(topk_ids: torch.Tensor, topk_weights: torch.Tensor, local_start, state: dict, pdl: bool = False, fh=None) -> dict:
    """Routing only (moe_prep): no hidden states needed, so it can run early on a side stream. local_start is an
    int or a device int32 tensor of shape [1] (read on the GPU, graph-safe). Returns the tables experts() uses."""
    ids = topk_ids.contiguous()
    assert ids.dim() == 2 and ids.shape[1] == 8, "top-8 routing"
    m = ids.shape[0]
    p = m * 8
    g = _config(m)[0]
    tc = 8 * g
    max_units = min(N_LOCAL, p) + (p + tc - 1) // tc  # sum over experts of ceil(count / tc)
    dev = ids.device
    kt = 32 * M_KSL  # lab ksp2k: K-split tickets right after done[] (moe_prep zeroes both); nmain last
    p4s = bool(M_P4S) and P4S_MIN <= m <= P4S_MAX and PREP2 and p <= 4096 and tc == 32  # moe-mech PAIR4-S (3 more ints: kp)
    iw = torch.empty(4 * max_units + 1 + 2 * p + kt + 1 + (3 if p4s else 0), dtype=torch.int32, device=dev)
    o = 3 * max_units
    units, nunits, done = iw[:o], iw[o:o + 1], iw[o + 1:o + 1 + max_units]
    ktick = iw[o + 1 + max_units:o + 1 + max_units + kt]
    stok, pos = iw[o + 1 + max_units + kt:o + 1 + max_units + kt + p], iw[o + 1 + max_units + kt + p:o + 1 + max_units + kt + 2 * p]
    nmain = iw[o + 1 + max_units + kt + 2 * p:o + 1 + max_units + kt + 2 * p + 1] if p4s else iw[o + 1 + max_units + kt + 2 * p:]
    kp = iw[o + 2 + max_units + kt + 2 * p:] if p4s else None
    sumsq = torch.empty(p, dtype=torch.float32, device=dev)
    dev_ls = isinstance(local_start, torch.Tensor)
    pargs = [ids, p, 0 if dev_ls else int(local_start), local_start if dev_ls else None, tc, units, nunits, stok, pos,
             sumsq, done, max_units + kt, int(m <= SMALL_M), nmain, M_KSL]
    if fh is not None:  # moe-mech FHEAD: one grid, moe_prep2's body on CTA 0 and moe_xperm's permutation on CTAs 1.. (launched first: no PDL)
        assert not p4s and PREP2 and p <= 4096
        if M_DNMP and m >= GW5_MAX:  # moe-mech DN-MP v5: the head twin also stores each unit's role (pmode 0 = SC, 1 = ON)
            pl = torch.empty(max_units, dtype=torch.int32, device=dev)
            _launch("moe_head5l" if M_LPERM else "moe_head5", (1 + min(FH_XCTAS, -(-(m * KD // 2) // 4096)), 1, 1), (1024, 1, 1),
                    list(fh) + [m * KD // 2] + pargs + [pl, int(M_DNMP == 2)])
        else:
            pl = None
            _launch("moe_headl" if M_LPERM else "moe_head", (1 + min(FH_XCTAS, -(-(m * KD // 2) // 4096)), 1, 1), (1024, 1, 1), list(fh) + [m * KD // 2] + pargs)
    else:
        pl = None
        _launch("moe_prep2s<true>" if p4s else ("moe_prep2" if PREP2 and p <= 4096 else "moe_prep"), (1, 1, 1), (1024, 1, 1),
                pargs + ([kp, int(M_P4S == 1)] if p4s else []), pdl=pdl)
    return {"m": m, "max_units": max_units, "units": units, "nunits": nunits, "stok": stok, "pos": pos,
            "sumsq": sumsq, "done": done, "tw": topk_weights.contiguous(), "ktick": ktick, "nmain": nmain,
            "ids": ids, "ls0": 0 if dev_ls else int(local_start), "lsp": local_start if dev_ls else None, "kp": kp, "pl": pl}


def experts(x: torch.Tensor, prep: dict, state: dict) -> torch.Tensor:
    """The gate/up GEMM, down GEMM and weighted norm-sum for the routes in prep: bfloat16 [T, 4096]."""
    x = x.contiguous()
    m = prep["m"]
    assert x.shape == (m, KD) and x.dtype == torch.bfloat16
    p = m * 8
    g, ks1, ks2, st = _config(m)
    dev = x.device
    early = prep.get("early", False) and m <= SMALL_M  # moe_prep ran right before on this stream (kernel_fn)
    inter = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
    y = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, KD), dtype=torch.bfloat16, device=dev)
    if GB_MIN <= m < _gb_max():  # moe-mech BIG-X. 32-token units (route_prep's tc = 8 * CFG_BIG[0])
        sms = torch.cuda.get_device_properties(dev).multi_processor_count
        wg_down = m >= GW_MIN
        d8 = bool(M_DEC8 & 1) and bool(M_GW5) and m < GW5_MAX  # box3 DEC8 arm 1 scope: moe_gwu + moe_gw5 (v16); moe_gw / moe_gws keep dec2n
        d8t = bool(M_DEC8 & 4) and m >= GW5_MAX  # box3 DEC8 bit 4 (v32 scope): moe_gwu + moe_gw + moe_gws D8 on b13n8 / b2n8
        d8 = d8 or d8t
        gs, gst = d8 and bool(M_GWS), d8t and bool(M_GWS)  # box3 GW-STRIDE: the D8 gw forms on the warp-major copies
        gsd = gs and not (M_GWS == 2 and M_GW5 and m < GW5_MAX)  # GW-STRIDE 2: moe_gw5 (the v16 down) keeps its D8 form
        if GU_WG and m >= GU_WG_MIN:  # gate/up on warpgroup MMAs: persistent CTAs, on the hidden states in fragment K order
            xp = prep.get("xp")
            if xp is None:  # split API: permute after moe_prep
                xp = torch.empty_like(x)
                _launch("moe_xperm", (min(m * 2, XPERM_CTAS), 1, 1), (256, 1, 1), [x, xp, m * KD // 2], pdl=True)
            name = _gwu_name(wg_down, state["fast"], d8, gs, M_KD2)
            gargs = [state["b13n8s" if gs else ("b13n8" if d8 else "b13")], state["gs13"], xp, prep["units"], prep["nunits"], prep["stok"], inter,
                     prep["done"] if UNIT_WAIT else None]
            if prep.get("kp") is not None:  # moe-mech PAIR4-S: K2 = v6's moe_gwu (own load, carveout 100) at 4 per SM, then K1 = moe_gwp at 1 per SM
                _launch(_p4s_kernel(name, _gw_smem(GB_ST)), (sms * 4, 1, 1), (128, 1, 1), gargs[:4] + [prep["kp"][:1]] + gargs[5:],
                        _gw_smem(GB_ST), pdl=True)
                namep = name.replace("moe_gwu<", "moe_gwp<", 1)
                _launch(_p4s_kernel(namep, _gw_smem4(GB_ST), True), (sms, 1, 1), (128, 1, 1), gargs[:4] + [prep["kp"]] + gargs[5:],
                        _gw_smem4(GB_ST), pdl=True)
            elif M_GWU4 and P4S_MIN <= m <= P4S_MAX:  # fresh-moe MULTIPAIR-TAB: moe_gwu4 only in the PAIR4-S window. moe-mech PAIR4-L: the gate/up on moe_gwu4 (4 CTAs/SM, 8 KB x stages), pair items per M_PAIR (0 = SC)
                name4 = _evfp(_skpc(name.replace("moe_gwu<", "moe_gwu4<", 1), gs, state))  # web-attn SKPC; hd-moe EVF-PAIR
                _launch(name4, (min(prep["max_units"] * 64, sms * min(4, _occupancy(name4, _gw_smem4(GB_ST)))), 1, 1),
                        (128, 1, 1), _skpc_args(gargs, name4, state) + [int(M_PAIR)], _gw_smem4(GB_ST), pdl=True)
            else:
                nk = _skpc(name, gs, state)  # web-attn SKPC
                _launch(nk, (min(prep["max_units"] * 64, sms * min(GB_GU_CTAS, _occupancy(nk, _gw_smem(GB_ST)))), 1, 1),
                        (128, 1, 1), _skpc_args(gargs, nk, state), _gw_smem(GB_ST), pdl=True)
        else:
            name = _gb_name(1, wg_down, state["fast"])  # gate/up: persistent CTAs
            _launch(name, (min(prep["max_units"] * 64, sms * min(GB_GU_CTAS, _occupancy(name, _gb_smem(GB_ST)))), 1, 1), (128, 1, 1),
                    [state["b13"], state["gs13"], x, prep["units"], prep["nunits"], prep["stok"], inter, y, prep["sumsq"],
                     state["nw1"], prep["done"] if UNIT_WAIT else None, 64], _gb_smem(GB_ST), pdl=True)
        if wg_down:  # down: one CTA per possible item
            dname = _skpcd(_gw_name(state["fast"], M_GW5 and m < GW5_MAX, d8, gsd, M_KD2, lb=True), gsd, state)
            if M_CRUMB & 4 and dname.startswith("moe_gw5<"):  # fresh-moe CRUMB29 NGREV
                dname = dname.replace("moe_gw5<", "moe_gw5r<", 1)
            pl = prep.get("pl")
            mp = pl is not None and dname.startswith("moe_gw<")  # moe-mech DN-MP v3: the down on per-unit roles
            _launch((lambda n: n.replace("moe_gwp4<", "moe_gwp4o<", 1) if M_CRUMB & 8 else n)(_evfp(dname.replace("moe_gw<", "moe_gwp4<", 1))) if mp else dname, (prep["max_units"] * 32, 1, 1), (128, 1, 1),  # web-attn SKPC-D  # moescale GW5: 5 CTAs/SM below GW5_MAX tokens only
                    [state[("b2n8s_pc" if _skpcd_on(gsd, state) else "b2n8s") if gsd else ("b2n8" if d8 else "b2")], state["gs2"], inter, prep["units"], prep["nmain"] if M_KSL else prep["nunits"], y,
                     prep["sumsq"], state["nw1"], prep["done"] if UNIT_WAIT else None, 64] + ([pl] if mp else []),
                    _gw_smem4(GB_ST) if mp else _gw_smem(GB_ST) + M_GW5_SMEM, pdl=True)
            if M_KSL:  # lab ksp2k: the tail halves, then moe_final as before
                kpart = torch.empty(M_KSL * 32 * 2 * 128 * 32, dtype=torch.float32, device=y.device)
                d8u = d8t or (bool(M_CRUMB & 2) and m < GW5_MAX)  # fresh-moe CRUMB29 T16D8: the tail-only D8 / GWS form at v16
                gsu = d8u and bool(M_GWS)
                tname = _gw_name(state["fast"], 0, d8u, gsu, M_KD2).replace("moe_gw<", "moe_gws<")
                if M_KSV:  # moescale KSV: the tail's vector-major form (its name is explicit while M_KD2 != 0)
                    assert M_KD2 and tname.endswith(f", {M_KD2}>"), tname
                    tname = tname[:-1] + ", true>"
                if M_TVEC16 and m < GW5_MAX:  # fresh-layer NM2 TVEC: DN-VEC on the v16 K-split tail only
                    tname = _vec(tname, 2)
                    if M_CRUMB & 1:  # fresh-moe CRUMB29 T16P: PBDV on the v16 tail
                        tname = tname[:-1] + ", true>"
                if m >= GW5_MAX:  # moe-mech PBD-V32: the v32 K-split tail with PBDV (VEC 0 explicit)
                    tname = tname[:-1] + ", 0, true>"
                _launch(_skpcd(tname, gsu, state), (64 * M_KSL, 1, 1), (128, 1, 1),  # moescale GW5: the K-split tail stays the parent's (box3 bit 4: its D8 form at v32); web-attn SKPC-D
                        [state[("b2n8s_pc" if _skpcd_on(gsu, state) else "b2n8s") if gsu else ("b2n8" if d8u else "b2")], state["gs2"], inter, prep["units"], prep["nunits"], y, prep["sumsq"], state["nw1"],
                         prep["done"], 64, M_KSL, kpart, prep["ktick"]], _gw_smem(GB_ST), pdl=True)
        else:
            _launch(_gb_name(2, False, state["fast"]), (prep["max_units"] * 32, 1, 1), (128, 1, 1),
                    [state["b2"], state["gs2"], inter, prep["units"], prep["nunits"], prep["stok"], inter, y,
                     prep["sumsq"], state["nw1"], prep["done"] if UNIT_WAIT else None, 64], _gb_smem(GB_ST), pdl=True)
        _launch("moe_final<false>", (m, 4, 1), (256, 1, 1), [y, prep["pos"], prep["tw"], prep["sumsq"], state["nw1"], out,
                                                       None, 0],
                pdl=True)
        return out
    need = 256 * ks1 // _warps(ks1)  # gate/up CTA tiles per unit
    for mode, ks, w, sc, gs, xin, nc in ((1, ks1, "w13a" if _a16gu(m) else "w13", "s13", "gs13", x, need), (2, ks2, "w2n8" if _d8dn(m) else "w2", "s2", "gs2", inter, 128 * ks2 // _warps(ks2))):
        assert (g, ks) in _GEMM_OK, f"moe_gemm G={g}, K split {ks}: not a validated template path (see _GEMM_OK)"
        smem = _gemm_smem(g, ks, st, mode) + (EARLY_SMEM if early and mode == 1 else 0)
        name = _gemm_name(mode, g, ks, st, m, state["fast"])
        grid = min(prep["max_units"] * nc, torch.cuda.get_device_properties(dev).multi_processor_count * _occupancy(name, smem, 32 * _warps(ks)))
        if mode == 2 and 2 < m <= SMALL_M:  # down: one CTA per possible item, the hardware gives each freed slot the
            grid = prep["max_units"] * nc   # next item (as moe_gb's down); at 1-2 tokens the empty CTAs cost more
            if g == 2 and ks == 2:  # box 8 lab: DN_SPLIT_L units' items run as 32-row halves
                grid += 6 * nc
        if M_XPF16 and mode == 1 and g <= 2 and 7 < m <= SMALL_M:  # box3 XPF16: the d16 / d32 gate/up (grid from the OFF name above)
            a = name[len("moe_gemm<"):-1].split(", ")
            a += ["false", "0", "false"][len(a) - 7:]
            name = "moe_gemm<" + ", ".join(a + ["1"]) + ">"
        if g <= 2 and 16 < m <= SMALL_M and ((M_KD2S & 4 and mode == 1) or (M_KD2S & 8 and mode == 2)):  # NM2 KD2S-D32: d32 only
            name = _kpl(name)
        _launch(name, (grid, 1, 1), (32 * _warps(ks), 1, 1), [state[w], state[sc], state[gs], xin, prep["units"], prep["nunits"],
                                                  prep["stok"], inter, y, prep["sumsq"], state["nw1"],
                                                  prep["done"] if UNIT_WAIT else None, need,
                                                  prep["ids"] if early and mode == 1 and M_EARLY_IDS else None, p, prep["ls0"], prep["lsp"], prep["pos"]],
                smem, pdl=True)
    final = "moe_final_d1<true>" if m == 1 else ("moe_final<true>" if m <= SMALL_M else "moe_final<false>")
    _launch(final, (m, 4, 1), (256, 1, 1), [y, prep["pos"], prep["tw"], prep["sumsq"], state["nw1"], out, None, 0], pdl=True)
    return out


GUF = True       # box 9: kernel_fn runs gate/up first up to GUF_MAX_M tokens (see _guf)
GUF_MAX_M = 7    # guf10 (each CTA routes its items once up front; guf9's per-item loop at 1 token): v1 -0.80 us = the
                 # kop oracle; at 9-64 tokens GUF ties or loses (d16 -0.15, d32 +0.50 us), so they keep the base path
GUF_RMAX = 16    # = the CUDA define: items per GUF gate/up CTA routed up front (max_units * need / grid <= 16 here)
M_XPF16 = 1  # MERGED stack v5 (#1408). box3 XPF16 (Codex #1323 check 3): 1 = the 9-64-token gate/up prefetches its next item's first weight stages; read per call
M_TVEC16 = 1  # MoE stack v11: TVEC-v16 ENTERS by the stacking rule (#2529); fresh-layer NM2 (proj-midm DN-VEC as fresh-moe's TVEC, #1545 v16 info -0.35 / -0.27 us): 1 = the v16 moe_gws K-split tail stores Y as staged 16-B rows; read per call


def _vec(name: str, v: int) -> str:  # proj-midm VEC: an explicit moe_gws name (KD2 != 0, KSV given) -> the same instance with VEC = v
    a = name[name.index("<") + 1:-1].split(", ")
    assert name.startswith("moe_gws<") and len(a) == 9, name
    return name[:name.index("<") + 1] + ", ".join(a + [str(v)]) + ">"


M_KD2S = 8  # claude-moedn-h S6 A16-D32 (exp #13022, Modal #5181: d32 -0.346 / -0.249 us both orders): bit 4 (d32 gate/up KPL) off, so 17..64 tokens run A16P64's no-KPL ALU16 gate/up on w13a_pm64 (_PMD32_G16 call-site key); was 12. MoE stack v11: KD2S-D32 ENTERS by the stacking rule (#2529); fresh-layer NM2 (box3 KD2-S, fresh-moe's KD2S-D32): bit 4 the gate/up, bit 8 the down, at 17..64 tokens only; read per call


def _kpl(name: str) -> str:  # box3 KD2-S: moe_gemm<...> -> the same instance with KPL = 1 (pads GUF / R2 / D8 / XPF / UNR to their defaults)
    a = name[len("moe_gemm<"):-1].split(", ")
    a += ["false", "0", "false", "0", "0"][len(a) - 7:]
    return "moe_gemm<" + ", ".join(a + ["1"]) + ">"


GUF_UNITS = 64   # >= max_units at <= 64 tokens: 32 experts + 512 pairs / 16
D1_R2MAP = True  # box 3: d1 gate/up round-2+ items by (per-SM rank, SM) slots on SMs 0-123, rank-fill safe (see _guf)
D1_R2TEST = False  # box 3: gates only: the rank-fill test kernel (r2f) / the orphan test knobs (D1_R2ORPH)
D1_R2ORPH = True  # box 3: the orphan form (static spread; only SMs 124-131's round-2 items move); False = r2f
M_FPF = True  # MoE stack v9 candidate: FPF STACK PIECE (NM1PAB #2380, d1 -0.566 / -0.563 us on pab). moescale FPF: d1 final's pre-wait prefetch (nw1 / pos / tw); read per call
D1_DNWAIT = True  # box 3 r2o-safe: with an R2 gate/up, the d1 down waits for the gate/up grid at exit (reset lifetime)
R2_NSM, R2_NDONE = 132, 196  # = the CUDA defines (R2_BASE + 132 SMs)


M_PW = 3  # ft-moe-perwave PWPC-R2O: 3 = PWPC-R2O (R2 7), 4 = its fill test (R2 8). RANK5 (mk_pw.py), the one-token GUF gate/up: 1 = syncwarp K slices at 5 CTAs/SM, items by (per-SM rank,
          # SM) slots (residency per wave); 2 = the same with the fill-path test knob (R2 6, gates only); 0 = production; read per call
M_CF0 = 1  # web-moe CTA0-FENCE (MoE row 70): 1 = the GUF gate/up's CTA 0 fences before its barrier (moe_gemm CF 1); read per call


def _guf(x: torch.Tensor, topk_ids: torch.Tensor, topk_weights: torch.Tensor, local_start: int, state: dict) -> torch.Tensor:
    """1-64 tokens, gate/up first (box 9): gate/up (chain head, no PDL; CTA 0 writes the tables) -> down (PDL) -> final (PDL)."""
    ids = topk_ids.contiguous()
    assert ids.dim() == 2 and ids.shape[1] == 8, "top-8 routing"
    m = x.shape[0]
    p = m * 8
    g, ks1, ks2, st = _config(m)
    assert (g, ks1) in _GEMM_OK and (g, ks2) in _GEMM_OK, "moe_gemm path not validated (see _GEMM_OK)"
    assert g <= 2 and ks1 > 1, "GUF runs every gate/up item as an early item"
    tc = 8 * g
    max_units = min(N_LOCAL, p) + (p + tc - 1) // tc
    assert max_units <= GUF_UNITS
    dev = x.device
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    iw = torch.empty(3 * max_units + 1 + 2 * p, dtype=torch.int32, device=dev)
    o = 3 * max_units
    units, nunits, stok, pos = iw[:o], iw[o:o + 1], iw[o + 1:o + 1 + p], iw[o + 1 + p:]
    sumsq = torch.empty(p, dtype=torch.float32, device=dev)
    done = state["guf_done"]
    inter = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
    y = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, KD), dtype=torch.bfloat16, device=dev)
    need = 256 * ks1 // _warps(ks1)  # gate/up CTA tiles per unit
    ls = int(local_start)
    name = _gemm_name(1, g, ks1, st, m, state["fast"], True)
    smem = _gemm_smem(g, ks1, st, 1) + EARLY_SMEM + _warps(ks1) * 48 * 4  # guf9: + each warp's rows / rank scratch
    if p > 8:  # guf10: + the up-front item slots (int4 unit + 16 rows each)
        smem += GUF_RMAX * 20 * 4
    grid = min(max_units * need, sms * _occupancy(name, smem, 32 * _warps(ks1)))
    ndone = max_units
    pw = False
    if M_PW and m == 1 and sms == R2_NSM:  # ft-moe-perwave RANK5: 5 slots/SM, the wave fills breadth-first by per-SM rank
        assert name == "moe_gemm<1, 1, 4, 4, true, false, 4, true>", name
        assert M_CF0 and M_D1X1 & 2, 'RANK5 spells production CF 1 / X1R 1'
        name_pw = f"moe_gemm<1, 1, 4, 4, true, true, 4, true, {4 + M_PW}, false, 0, 0, 0, 1, 1>"  # the launched instance (CF 1, X1R 1)
        if min(max_units * need, sms * _occupancy(name_pw, smem, 32 * _warps(ks1))) == 5 * sms:
            name, grid, ndone, pw = name_pw, 5 * sms, (R2_NDONE if M_PW <= 2 else 388), True  # R2O (M_PW 3 / 4): re-arm done[0, 388)  # moe_final_d1 re-arms the rank counters done[64, 196)
    if D1_R2MAP and m == 1 and sms == R2_NSM and not pw:  # box 3: a 132-SM part with a 4-per-SM grid, else the static loop
        r2v = (4 if D1_R2TEST else 2) if D1_R2ORPH else (3 if D1_R2TEST else 1)
        name_r2 = name.replace(", 0, true>", f", {r2v}, true>") if _a16gu(m) else name[:-1] + f", {r2v}>"  # box3 ALU16: R2 before the D8 flag
        if grid == 4 * sms and min(max_units * need, sms * _occupancy(name_r2, smem, 32 * _warps(ks1))) == grid:
            name, ndone = name_r2, (230 if D1_R2ORPH else R2_NDONE)  # orphan: + tickets and slots done[196, 230)
    if M_CF0 and not pw:  # ft-moe-perwave: RANK5's name carries CF 1. web-moe CTA0-FENCE: the gate/up's instance with CF = 1 (all 13 template arguments spelled out first)
        a = name[name.index("<") + 1:-1].split(", ")
        name = f"moe_gemm<{', '.join(a + ['false', '0', 'false', '0', '0', '0'][len(a) - 7:] + ['1'])}>"
    if M_D1X1 & 2 and m == 1 and not pw:  # ft-moe-perwave: RANK5's name carries X1R 1. hd-moe X1-GU: the gate/up's one live row (X1R after CF)
        assert M_CF0 and name.count(",") == 13, name
        name = name[:-1] + ", 1>"
    _launch(name, (grid, 1, 1), (32 * _warps(ks1), 1, 1),
            [state["w13a" if _a16gu(m) else "w13"], state["s13"], state["gs13"], x, units, nunits, stok, inter, y, sumsq, state["nw1"], done, need,
             ids, p, ls, None, pos], smem, pdl=False)
    nc = 128 * ks2 // _warps(ks2)
    name = _gemm_name(2, g, ks2, st, m, state["fast"], True)
    if D1_DNWAIT and ndone != max_units:  # box 3: the gate/up ran an R2 form (exchanges after its first release)
        name = name[:-1] + ", 9>"  # R2 9: the down waits for the gate/up grid at exit
    if M_DUNR and m <= 2 and state["fast"] and not _d8dn(m):  # web-latency DUNR: R2 / D8 / XPF spelled out, then UNR 1
        a = name[name.index("<") + 1:-1].split(", ")
        a += ["0", "false", "0"][len(a) - 8:]
        assert len(a) == 11 and a[0] == "2" and a[9] == "false", name
        name = "moe_gemm<" + ", ".join(a + ["2" if M_XWYR else "1"]) + ">"  # fresh-moe XWYR: UNR 2 = the decode-ahead loop
        if M_D1X1 & 1 and m == 1:  # hd-moe D1-X1 + RED32: one row per unit at one token
            name = name[:-1] + ", 0, 0, 1>"
    smem = _gemm_smem(g, ks2, st, 2)
    if m <= 2:
        grid = min(max_units * nc, sms * _occupancy(name, smem, 32 * _warps(ks2)))
    else:  # one CTA per possible item (box 8: the split tail adds 6 units' halves at G 2 / K split 2)
        cap = SCAPV1_UNITS if M_SCAPV1 and m <= 8 and not (g == 2 and ks2 == 2) else None  # box3 SMALLCAP v1 part (moescale #1100)
        grid = (max_units if cap is None else min(max_units, cap)) * nc + (6 * nc if g == 2 and ks2 == 2 else 0)
    _launch(name, (grid, 1, 1), (32 * _warps(ks2), 1, 1),
            [state["w2n8" if _d8dn(m) else "w2"], state["s2"], state["gs2"], inter, units, nunits, stok, inter, y, sumsq, state["nw1"], done, need,
             None, p, ls, None, pos], smem, pdl=True)
    _launch(("moe_final_d1<true, true>" if M_FPF else "moe_final_d1<true>") if m == 1 else "moe_final<true>", (m, 4, 1), (256, 1, 1),
            [y, pos, topk_weights.contiguous(), sumsq, state["nw1"], out, done, ndone], pdl=True)
    return out


def kernel_fn(data: Inputs, state: dict) -> torch.Tensor:
    _SKGC_CUR[:] = [(state[k], state[k + "gc"], state[k + "gcp"], state.get(k + "gch")) for k in ("s13", "s2") if state.get(k + "gc") is not None]  # fresh-moe v21
    cfg = data["config"]
    assert (cfg["local_start"], cfg["local_count"]) == state["local"], "prepared for ep8 experts 0-31"
    x = data["hidden_states"].contiguous()
    m = x.shape[0]
    if GUF and m <= GUF_MAX_M:
        return _guf(x, data["topk_ids"], data["topk_weights"], cfg["local_start"], state)
    xp = fh = None
    if GU_WG and max(GB_MIN, GU_WG_MIN) <= m < _gb_max():  # moe-mech BIG-X. moe_xperm first; moe_prep (PDL) overlaps it, completes after it
        xp = torch.empty_like(x)
        fh = (x, xp) if _fh_ok(m) else None  # moe-mech FHEAD: moe_head does this permutation inside route_prep's grid
        if fh is None:
            _launch("moe_xperm", (min(m * 2, XPERM_CTAS), 1, 1), (256, 1, 1), [x, xp, m * KD // 2])
    prep = route_prep(data["topk_ids"], data["topk_weights"], cfg["local_start"], state, pdl=xp is not None and fh is None, fh=fh)
    prep["early"] = True  # moe_prep is the gate/up's direct predecessor and x is complete: early first items are safe
    prep["xp"] = xp
    return experts(x, prep, state)


_skpc_prepare0 = prepare


def prepare(weights):  # web-attn SKPC: v14b's state plus the repacked gate/up copy (None if a scale byte can't take the 6-bit code)
    state = _skpc_prepare0(weights)
    if "b13n8s" in state:
        state["b13n8s_pc"] = _skpc_pack(state["b13n8s"])
        state["b13n8s_pd"] = _skpc_pad(state["b13n8s_pc"])  # web-attn SKPC M_SKPC 3
    if "b2n8s" in state:  # web-attn SKPC-D
        state["b2n8s_pc"] = _skpc_pack(state["b2n8s"])
    return state


def _lot_selected_kernel(name: str, smem: int = 0):
    k = _LOT_KERNELS.get((_LOT_ACTIVE_ARM, name))
    if k is None:
        if name.startswith("moe_gwp4o<"):  # fresh-moe CRUMB29 O1 twin
            k = _lot_compile(_src_gwp4o(), name, compute_capability="90a", nvcc_options=["--ptxas-options=-O1"])
        elif name.startswith("moe_gw5r<"):  # fresh-moe CRUMB29 NGREV twin (warpgroup MMA: sm_90a, as moe_gw5)
            k = _lot_compile(_src_gw5r(), name, compute_capability="90a")
        elif name.startswith("moe_gwp4<"):  # moe-mech DN-MP v3 (sm_90a)
            k = _lot_compile(_src_dnmp3(), name, compute_capability="90a")
        elif name in ("moe_headl", "moe_head5l"):  # fresh-moe LOCAL-PERM twins
            k = _lot_compile(_src_fhl(name == "moe_head5l"), name)
        elif name == "moe_head5":  # moe-mech DN-MP v5: the head whose units loop also stores the roles
            k = _lot_compile(_src_fh5(), name)
        elif name == "moe_head":  # moe-mech FHEAD
            k = _lot_compile(_SRC_FH, name)
        elif name.startswith(("moe_gwupc", "moe_gwu4pc", "moe_gwdpc", "moe_gwspc", "moe_gwupd", "moe_gwu4pd")):  # web-attn SKPC twins (sm_90a)
            k = _lot_compile(_src_wpc(name.split("<")[0].endswith("pd")), name, compute_capability="90a")
        elif name.startswith("moe_gw"):  # warpgroup MMA: sm_90a
            k = _lot_compile(_SRC_W, name, compute_capability="90a")
        elif name.startswith("moe_final_d1<"):  # moescale FPF: both forms
            k = _lot_compile(_SRC_D1, name)
        else:
            k = _lot_compile(_src_gch() if name.startswith("moe_gemmch") else _src_gcp() if name.startswith("moe_gemmcp") else (_src_gc() if name.startswith("moe_gemmc") else (_SRC_B if name.startswith("moe_gb") else _SRC)), name)  # moescale SKG-CODEC / SKGP16
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        _LOT_KERNELS[(_LOT_ACTIVE_ARM, name)] = k
    return k

# LOTTERY manifest and build metadata (generated; do not edit candidate.py).
LOT_ARMS = {1: {'id': 1, 'name': 'd32DN_r80', 'case': 2, 'target': 'moe_gemmc<2, 2, 4, 2, true, true, 4, false, 0, true, 0, 0, 1>', 'opts': ['--maxrregcount=80'], 'edits': [], 'desc': 'd32 down, first candidate (KEEP #915 / exp #5810)'}, 2: {'id': 2, 'name': 'd32GU_r128', 'case': 2, 'target': 'moe_gemmch<1, 2, 4, 2, true, true, 4, false, 0, true, 1, 0, 1, 0, 0, 1>', 'opts': ['--maxrregcount=128'], 'edits': [], 'desc': 'd32 gate/up register cap 128 (pooled -0.144 +- 0.056 us, #877/#891)'}, 3: {'id': 3, 'name': 'v32TAIL_m4', 'case': 5, 'target': 'moe_gws<4, true, 2, 1, true, true, true, 7, true, 0, true, 1>', 'opts': ['--ptxas-options=--minnctapersm=4'], 'edits': [], 'desc': 'wf-moe2b mincta4 tail-only handoff; E2B lottery_generated clean REG121 versus OFF109 (pooled -0.102 +- 0.030 us, #866/#882)'}, 4: {'id': 4, 'name': 'd16FINAL_r96', 'case': 1, 'target': 'moe_final<true>', 'opts': ['--maxrregcount=96'], 'edits': [], 'desc': 'd16 final, register cap 96 (pooled -0.074 +- 0.026 us, #877/#891)'}, 5: {'id': 5, 'name': 'd1FINAL_r96', 'case': 0, 'target': 'moe_final_d1<true, true>', 'opts': ['--maxrregcount=96'], 'edits': [], 'desc': 'd1 final register cap 96 (pooled -0.068 +- 0.034 us, #878/#892)'}, 6: {'id': 6, 'name': 'd32DN_r80+d32GU_r128', 'case': 2, 'target': 'parts 1+2 at d32', 'parts': [1, 2], 'opts': [], 'edits': [], 'desc': 'stack: d32 down r80 and d32 gate/up r128 together (graded over d32DN_r80)'}, 7: {'id': 7, 'name': 'd32DN_r80+d32GU_r128+d16FINAL_r96', 'case': 2, 'target': 'parts 1+2 at d32, 4 at d16', 'parts': [1, 2, 4, 8], 'opts': [], 'edits': [], 'desc': 'stack: KEEPs #915 + #933 (d32 down r80, d32 gate/up r128) + #943 (d16 final r96) + d32 final r96 (KNOBS C1)'}, 8: {'id': 8, 'name': 'd32FINAL_r96', 'case': 2, 'target': 'moe_final<true>', 'opts': ['--maxrregcount=96'], 'edits': [], 'desc': 'd32 final, register cap 96 (claude-knobs-moe-h C1 N 16: d32 -0.085 us)'}}
LOT_CASE_NAMES = {'0': {'label': 'd1', 'gu': 'moe_gemm<1, 1, 4, 4, true, false, 4, true, 2, false, 0, 0, 0, 1, 1>', 'dn': 'moe_gemm<2, 1, 4, 8, true, true, 8, true, 9, false, 0, 2, 0, 0, 1>', 'final': 'moe_final_d1<true, true>'}, '1': {'label': 'd16', 'gu': 'moe_gemmch<1, 2, 4, 2, true, true, 4, false, 0, false, 1>', 'dn': 'moe_gemmch<2, 2, 4, 2, true, true, 4, false, 0, true>', 'final': 'moe_final<true>', 'prep': 'moe_prep2'}, '2': {'label': 'd32', 'gu': 'moe_gemmch<1, 2, 4, 2, true, true, 4, false, 0, true, 1, 0, 1, 0, 0, 1>', 'dn': 'moe_gemmc<2, 2, 4, 2, true, true, 4, false, 0, true, 0, 0, 1>', 'final': 'moe_final<true>', 'prep': 'moe_prep2'}, '3': {'label': 'v1', 'gu': 'moe_gemm<1, 1, 4, 4, true, true, 4, true, 0, false, 0, 0, 0, 1>', 'dn': 'moe_gemm<2, 1, 4, 4, true, true, 4, true, 0, true>', 'final': 'moe_final<true>'}, '4': {'label': 'v16', 'gu': 'moe_gwupc<4, true, 2, 1, true, true, true, true, 7>', 'dn': 'moe_gw5r<4, true, 2, 1, true, true, false, 7>', 'tail': 'moe_gws<4, true, 2, 1, true, true, true, 7, true, 2, true, 1>', 'final': 'moe_final<false>', 'head': 'moe_headl'}, '5': {'label': 'v32', 'gu': 'moe_gwu4<4, true, 2, 1, true, true, true, true, 7, true>', 'dn': 'moe_gwp4<4, true, 2, 1, true, true, true, 7, true>', 'tail': 'moe_gws<4, true, 2, 1, true, true, true, 7, true, 0, true, 1>', 'final': 'moe_final<false>', 'head': 'moe_head5l'}}
_LOT_FROZEN_ARM = 7
_LOT_SELECTION_METADATA = {'first_six': [1, 2, 3, 4, 5, 6], 'targets': ['d32DN', 'd32GU', 'v32TAIL', 'd16FINAL', 'd1FINAL', 'd32DN+GU'], 'rule': 'ft-moe-confirm CONFIRM-2 (team-lead 10-30 P2): the pooled near-misses, d32GU on top of d32DN_r80; arm 7 = the KEEP stack (CONFIRM-3 #943)', 'max_candidates': 7, 'frozen_arm': 7, 'base_md5': '050c7a0d6d3bca7bdc5cd8bd1f559f3d'}

"""Runtime half of the per-case compiler lottery.

build.py appends this text to the frozen module after the AST-extracted route
selector.  The ordinary base _kernel is never patched or routed through a
process-global torch compile hook: only the selected exact launch name uses
_LOT_SELECTED_KERNEL, and every unmatched name calls the frozen _kernel.
"""

# build.py injects these constants immediately before this file.
LOT_ARMS = globals().get("LOT_ARMS", {})
LOT_CASE_NAMES = globals().get("LOT_CASE_NAMES", {})
_LOT_FROZEN_ARM = int(globals().get("_LOT_FROZEN_ARM", 0) or 0)

# 0 is the exact frozen off path. A positive value is a key in LOT_ARMS.
M_LOT = _LOT_FROZEN_ARM
_LOT_CURRENT_BATCH = -1
_LOT_ACTIVE_ARM = 0
_LOT_KERNELS = {}
_LOT_SOURCES = {}
_LOT_LIBRARIES = {}

# Keep these aliases explicit: base behavior, including its own source choices,
# remains available for every unmatched case/name.
_LOT_OFF_KERNEL = _kernel
_LOT_OFF_KERNEL_FN = kernel_fn


def _lot_case(data):
    """Map the serving batch shape to receipt816's six case numbers."""
    m = int(data["hidden_states"].shape[0])
    return {1: 0, 16: 1, 32: 2, 8: 3, 128: 4, 256: 5}.get(m, -1)


def _lot_arm_for(name):
    if not M_LOT:
        return 0
    arm = LOT_ARMS.get(int(M_LOT))
    if not arm:
        return 0
    # ft-moe-confirm: an arm with "parts" applies each listed arm at its own case / target (stacked arms); the part's id
    # picks the compile options and the kernel cache key, so a part compiles to the same binary as when timed alone.
    for part in [LOT_ARMS[int(p)] for p in arm.get("parts", ())] or [arm]:
        if int(part["case"]) == _LOT_CURRENT_BATCH and (name == part["target"] or name in part.get("aliases", ())):
            return int(part["id"])
    return 0


def _lot_edit_source(source, edits):
    """Apply only manifest-declared launch-bound edits to served source.

    The edit is deliberately narrow: it changes the existing min-blocks
    operand and does not add a new kernel or alter the name expression.
    """
    import re

    out = source
    for edit in edits or ():
        if edit.get("op") != "launch_bounds":
            raise ValueError(f"unknown lottery source edit: {edit!r}")
        kernel = str(edit["kernel"])
        blocks = int(edit["min_blocks"])
        pat = re.compile(r"(__launch_bounds__\(\s*128\s*,\s*)\d+(\s*\)\s*" + re.escape(kernel) + r"\b)")
        out, n = pat.subn(rf"\g<1>{blocks}\g<2>", out, count=1)
        if n == 0:
            # moe_gemm/moe_gemmc/moe_gemmch have a nested conditional
            # expression in the existing min-block bound.
            pat = re.compile(
                r"(__launch_bounds__\(\s*32\s*\*\s*NW\s*,\s*)(.*?)"
                r"(\)\s*" + re.escape(kernel) + r"\b)", re.S)
            out, n = pat.subn(rf"\g<1>{blocks}\g<3>", out, count=1)
        if n != 1:
            raise RuntimeError(f"launch-bound edit did not match {kernel!r}")
    return out


def _lot_compile(source, name, compute_capability=None, cuda_include_dirs=None,
                 nvcc_options=None):
    """Compile one served source/name under the active arm, locally.

    The source and returned library are cached by (arm, name, source/options),
    while the CUDA name expression is passed byte-for-byte unchanged.
    """
    arm_id = int(_LOT_ACTIVE_ARM)
    arm = LOT_ARMS.get(arm_id)
    opts = list(nvcc_options or ())
    edits = arm.get("edits", ()) if arm else ()
    opts.extend(x for x in (arm.get("opts", ()) if arm else ()) if x not in opts)
    source = _lot_edit_source(source, edits)
    source_key = (arm_id, hash(source), tuple(opts), compute_capability,
                  tuple(cuda_include_dirs or ()))
    served = _LOT_SOURCES.setdefault(source_key, source)
    library_key = (arm_id, name, source_key)
    library = _LOT_LIBRARIES.get(library_key)
    if library is None:
        library = _hpa_compile(
            served, name, compute_capability=compute_capability,
            cuda_include_dirs=cuda_include_dirs, nvcc_options=opts or None)
        _LOT_LIBRARIES[library_key] = library
    return library


def _kernel(name: str, smem: int = 0):
    arm = _lot_arm_for(name)
    if not arm:
        return _LOT_OFF_KERNEL(name, smem)
    previous = _LOT_ACTIVE_ARM
    try:
        globals()["_LOT_ACTIVE_ARM"] = arm
        return _lot_selected_kernel(name, smem)
    finally:
        globals()["_LOT_ACTIVE_ARM"] = previous


def kernel_fn(data, state):
    # This assignment MUST precede the base path: _launch performs URFIX/H6SK
    # rewriting before calling _kernel, so selection is based on final names.
    globals()["_LOT_CURRENT_BATCH"] = _lot_case(data)
    return _LOT_OFF_KERNEL_FN(data, state)


# ---- ft-moe-confirm N1 HEAD-VU (appended to stack3 98657c0d by ft_moe_confirm/n1/mk_n1.py; do not edit)
M_HVU = 1  # 0 = stack3; 1 = the head writes the gate/up's item list, moe_gwu4v reads it (no mp_build)
_HVU_CAP = 8192  # vul entries (items <= units); v32 has ~100-160 units
_HVU_VUL = [None]  # this call's item list, set by the head launch, used by the gate/up launch


def _hvu_sub(src, pairs):
    for old, new in pairs:
        assert src.count(old) == 1, ("HVU anchor", src.count(old), old[:80])
        src = src.replace(old, new)
    return src


_HVU_ROLE = "      role[u] = u - o + 1 < lim ? 1 + o : 0;\n    }\n  }\n"
_HVU_LIST = ("      role[u] = u - o + 1 < lim ? 1 + o : 0;\n    }\n"
             "    {  // ft-moe-confirm N1 HEAD-VU: the gate/up's MULTIPAIR item list (even run offsets head a pair with the next unit)\n"
             "      const int ni = (nu + 1) >> 1;\n"
             "      int ib = ni;\n"
             "#pragma unroll\n"
             "      for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ib, d); if (tid >= d) ib += v; }\n"
             "      for (int k = 0; k < ni; ++k) vul[1 + ib - ni + k] = (u0 + 2 * k) | (2 * k + 1 < nu ? 1 << 16 : 0);\n"
             "      if (tid == 31) vul[0] = ib;\n"
             "    }\n  }\n")
_HVU_PARAM = ("    int* __restrict__ role, int pmode) {", "    int* __restrict__ role, int pmode, int* __restrict__ vul) {")


def _hvu_head_src(lperm: bool) -> str:
    t, k = (_src_fhl(True), "moe_head5l(") if lperm else (_src_fh5(), "moe_head5(")
    return _hvu_sub(t, [("__global__ void __launch_bounds__(1024) " + k, "__global__ void __launch_bounds__(1024) " + k[:-1] + "v("),
                        _HVU_PARAM, (_HVU_ROLE, _HVU_LIST)])


_HVU_GU_SRC = _hvu_sub(_SRC_W, [
    ("__global__ void __launch_bounds__(128, 4) moe_gwu4(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,\n"
     "    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,\n"
     "    u16* __restrict__ inter, int* __restrict__ done, const int pair) {",
     "__global__ void __launch_bounds__(128, 4) moe_gwu4v(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,\n"
     "    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,\n"
     "    u16* __restrict__ inter, int* __restrict__ done, const int pair, const int* __restrict__ vul) {"),
    ("  if (threadIdx.x < 32) mp_build(units, nu, pair, vu, &nvu);  // moe-mech MULTIPAIR: the builder out of line\n",
     "  if (threadIdx.x < 32) {  // N1 HEAD-VU: copy the head's item list (one coalesced trip) instead of mp_build\n"
     "    const int n = __ldcg(vul);\n"
     "    for (int i = threadIdx.x; i < n; i += 32) vu[i] = __ldcg(vul + 1 + i);\n"
     "    if (threadIdx.x == 0) nvu = n;\n"
     "  }\n")])
_hvu_prev_kernel = _kernel
_hvu_prev_launch = _launch
_hvu_prev_kernel_fn = kernel_fn


def _kernel(name: str, smem: int = 0):
    if name in ("moe_head5lv", "moe_head5v") or name.startswith("moe_gwu4v<"):
        k = _KERNELS.get(name)
        if k is None:
            if name.startswith("moe_gwu4v<"):
                k = _hpa_compile(_HVU_GU_SRC, name, compute_capability="90a")
            else:
                k = _hpa_compile(_hvu_head_src(name == "moe_head5lv"), name)
            if smem >= 48 * 1024:
                k.set_shared_memory_config(smem)
            _KERNELS[name] = k
        return k
    return _hvu_prev_kernel(name, smem)


def _launch(name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    if M_HVU == 1 and M_PAIR == 2:
        if name in ("moe_head5l", "moe_head5"):
            vul = torch.empty(1 + _HVU_CAP, dtype=torch.int32, device="cuda")
            _HVU_VUL[0] = vul
            name, args = name + "v", list(args) + [vul]
        elif name.startswith("moe_gwu4<") and _HVU_VUL[0] is not None:
            name, args = "moe_gwu4v<" + name[len("moe_gwu4<"):], list(args) + [_HVU_VUL[0]]
    return _hvu_prev_launch(name, grid, block, args, smem, pdl)


def kernel_fn(data, state):
    _HVU_VUL[0] = None  # a list never crosses calls
    try:
        return _hvu_prev_kernel_fn(data, state)
    finally:
        _HVU_VUL[0] = None


# ---- ft-moe-confirm FPF-PRED revival (ft_moe_confirm/fpfp/mk_fpfp4.py; F4.16 #3705) on stack4: v1 / d16 final = moe_fpfp<2> (PRED)
M_FPFP = 3  # bit 1 = v1 (2-8 tokens), bit 2 = d16 (9-16 tokens); 0 = stack4  (claude-projtab-h PRED16 port: + bit 2, d16)

_SRC_FP = _SRC + r"""
// fresh-moe FPF-PRED (mk_fpfp.py): the 2-64-token final with FPF's pre-wait loads; FORM 1 CLAMP, 2 PRED, 3 WEAK (see mk_fpfp.py)
template <int FORM>
__global__ void __launch_bounds__(256) moe_fpfp(const u16* __restrict__ Y, const int* __restrict__ pos,
    const float* __restrict__ tw, const float* __restrict__ sumsq, const u16* __restrict__ nw1, u16* __restrict__ out,
    int* __restrict__ done, int ndone) {
  const int t = blockIdx.x, col = blockIdx.y * 1024 + threadIdx.x * 4;
  const uint2 wv = __ldcg((const uint2*)(nw1 + col));  // BF16(1 + w), widened: a weight, loaded before the wait
  const float4 w = make_float4(bf2f((u16)(wv.x & 0xFFFF)), bf2f((u16)(wv.x >> 16)), bf2f((u16)(wv.y & 0xFFFF)),
                               bf2f((u16)(wv.y >> 16)));
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  int ps[8];
  float r[8];
  uint2 y[8];
  if constexpr (FORM == 2) {  // PRED: lane-owned scalars, no load for a non-local slot
    const int lane = threadIdx.x & 31;
    int slot_pos = -1;
    float slot_tw = 0.f, slot_r = 0.f;
    if (lane < 8) {
      slot_pos = __ldcg(pos + t * 8 + lane);
      slot_tw = __ldcg(tw + t * 8 + lane);
    }
    griddep_wait();
    if (lane < 8 && slot_pos >= 0) slot_r = slot_tw * rsqrtf(__ldcg(sumsq + slot_pos) * (1.0f / KD) + 1e-8f);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ps[s] = __shfl_sync(0xffffffffu, slot_pos, s);
      r[s] = __shfl_sync(0xffffffffu, slot_r, s);
    }
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      y[s].x = 0u; y[s].y = 0u;
      if (ps[s] >= 0) y[s] = __ldcg((const uint2*)(Y + (size_t)ps[s] * KD + col));
    }
  } else {  // CLAMP / WEAK: per-warp scalars before the wait, every slot clamped to row 0 after it
    float tws[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      ps[s] = __ldcg(pos + t * 8 + s);
      tws[s] = __ldcg(tw + t * 8 + s);
    }
    griddep_wait();
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int q = max(ps[s], 0);
      if constexpr (FORM == 1) {
        r[s] = tws[s] * rsqrtf(__ldcg(sumsq + q) * (1.0f / KD) + 1e-8f);
        y[s] = __ldcg((const uint2*)(Y + (size_t)q * KD + col));
      } else {
        r[s] = tws[s] * rsqrtf(__ldca(sumsq + q) * (1.0f / KD) + 1e-8f);
        y[s] = __ldca((const uint2*)(Y + (size_t)q * KD + col));
      }
    }
  }
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    if (ps[s] >= 0) {
      acc.x += bf2f((u16)(y[s].x & 0xFFFF)) * w.x * r[s]; acc.y += bf2f((u16)(y[s].x >> 16)) * w.y * r[s];
      acc.z += bf2f((u16)(y[s].y & 0xFFFF)) * w.z * r[s]; acc.w += bf2f((u16)(y[s].y >> 16)) * w.w * r[s];
    }
  }
  uint2 v;
  v.x = (u32)f2bf(acc.x) | ((u32)f2bf(acc.y) << 16);
  v.y = (u32)f2bf(acc.z) | ((u32)f2bf(acc.w) << 16);
  *(uint2*)(out + (size_t)t * KD + col) = v;
  if (done && blockIdx.x == 0 && blockIdx.y == 0)  // GUF: after the downs (griddep_wait): re-arm the unit counters
    for (int i = threadIdx.x; i < ndone; i += blockDim.x) done[i] = 0;
}
"""


_fpfp4_prev_kernel = _kernel
_fpfp4_prev_launch = _launch


def _kernel(name: str, smem: int = 0):
    if name.startswith("moe_fpfp<"):
        k = _KERNELS.get(name)
        if k is None:
            k = _hpa_compile(_SRC_FP, name, nvcc_options=["--maxrregcount=84"])  # claude-knobs-moe-h KNOBS C3: v1 final, N 16 -0.144 us
            _KERNELS[name] = k
        return k
    return _fpfp4_prev_kernel(name, smem)


def _launch(name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    if M_FPFP and name == "moe_final<true>" and tuple(grid)[1:] == (4, 1):
        m = int(grid[0])
        if M_FPFP & (1 if 2 <= m <= 8 else 2 if 9 <= m <= 16 else 0):  # claude-moed1e-h FPF-C16: m = 8 on moe_fpfp<2> again (v1 -0.155 / -0.231 us, today's d16-class route)
            name = "moe_fpfp<2>"
    return _fpfp4_prev_launch(name, grid, block, args, smem, pdl)


# ---- ft-moe-dream K128-V32 (okc/muse_moe_w4a16/ft_moe_dream/mk_k128.py on stack7 eb9cfa53; do not edit; exp #6191): v32's gate/up
# moe_gwu4v with its NG 1-2 single items on 128-K steps (gw_item_k128: one barrier / refill / commit / wait / fence per two K64 halves,
# a 3-stage K128 ring). Bytes, layout, prepare, smem and every other kernel unchanged; inter bitwise gw_item's.
M_K128 = 1  # 1 = moe_gwu4v's NG 1-2 singles on gw_item_k128; read per launch (frozen ON: exp #6209 KEEP v32 -0.43 / -0.40 us)
_K128_ITEM = r'''
// ft-moe-dream K128-V32 (mk_k128.py): moe_gwu4v's NG 1-2 single items on 128-K steps. One barrier, refill block, commit, wait and proxy
// fence per two K64 halves; a 3-stage ring of K128 stages. Each half is gw_item's own step, so the accumulators are gw_item's bit for bit.
// smem (1024-B aligned): [3 stages][2 halves][16 rows x 128 B] x (128B swizzle), then [3 stages][4 warps][2304 B] W: h0 q0 | h0 q1 |
// h1 q0 | h1 q1 (lane * 16 each) | {h0, h1} scale words at 2048 + lane * 8. Every thread reads only the W words it copied.
template <int NG>
__device__ __forceinline__ void gw_item_k128(const int u, const int ct, const unsigned char* __restrict__ Wb,
    const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units, unsigned char* smem,
    int* __restrict__ done, const int* __restrict__ stok, u16* __restrict__ inter) {
  static_assert(NG == 1 || NG == 2, "K128: the NG 1-2 single items");
  constexpr bool MS = NG == 1;  // NG 1: gw_item's MS1 body (mma.sync on ldmatrix'd x, generic proxy only)
  constexpr int NS = NSTEP / 2, R = 4 * NG;  // K128 steps; accumulator floats per [gate | up]
  constexpr int XH = 2048, XS = 2 * XH, WW = 2 * GB_WS, WS = 4 * WW;  // x half, x stage, a warp's W stage, a W stage
  const u32 xsm = (u32)__cvta_generic_to_shared(smem);
  const u32 wbase = xsm + 3 * XS;
  unsigned char* wsb = smem + 3 * XS;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int r0 = lane >> 2, c2 = (lane & 3) * 2;
  const unsigned char* wq = wsb + warp * WW + lane * 16;
  const unsigned char* wsv = wsb + warp * WW + 2048 + lane * 8;
  const u32 wsm = wbase + warp * WW + lane * 16, ssm = wbase + warp * WW + 2048 + lane * 8;
  const int e = units[3 * u], start = units[3 * u + 1], len = units[3 * u + 2];
  u64p pol_ef, pol_nm;  // moescale EVF D: evict_first only for a sole-reader expert (gw_item's single-item rule)
  asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol_ef));
  asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol_nm));
  const bool sole = len < 32 && (u == 0 || units[3 * (u - 1)] != e);
  const u64p polw = sole ? pol_ef : pol_nm;
  const int nt = ct * 4 + warp;
  const unsigned char* wg = Wb + (size_t)(e * 64 + ct) * 64 * GB_SS;  // GW-STRIDE warp-major copy: a warp's K64 steps GB_WS apart
  const unsigned char* wl = wg + warp * (64 * GB_WS) + lane * 16;
  const unsigned char* wls = wg + warp * (64 * GB_WS) + 1024 + lane * 4;
  const int row = tid >> 3, ch = tid & 7;  // gw_item's KD2-X chunk: rows 0-15, one 16-B chunk per K64 half
  const bool xok = row < len;
  const u16* xsrc = X + (size_t)(xok ? stok[start + row] : 0) * KD + ch * 8;
  const u32 xdst = xsm + row * 128 + ((ch ^ (row & 7)) << 4);
  auto load = [&](const int stg, const unsigned char* w, const unsigned char* s, const u16* x) {  // one K128 step's W, scales, x
    cp16h(wsm + stg * WS, w, polw);  // w / s / x: K64 step 2S of this warp's slice / scale words / this thread's x chunk
    cp16h(wsm + stg * WS + 512, w + 512, polw);
    cp16h(wsm + stg * WS + 1024, w + GB_WS, polw);
    cp16h(wsm + stg * WS + 1536, w + GB_WS + 512, polw);
    cp4h(ssm + stg * WS, s, polw);
    cp4h(ssm + stg * WS + 4, s + GB_WS, polw);
    if (xok) {
      cp16(xdst + stg * XS, x, 16);
      cp16(xdst + stg * XS + XH, x + 64, 16);
    }
  };
  float acc[2][R];
#pragma unroll
  for (int t = 0; t < 2; ++t)
#pragma unroll
    for (int i = 0; i < R; ++i) acc[t][i] = 0.f;
  wg_pin<R>(acc);
  u32 k16 = blockDim.x >> 3;  // 16 at run time (scale4_pair's multiplier stays an IMAD)
  asm("" : "+r"(k16));
  u32 kc = k16 * 264u + 4u;  // box3 DEC8's run-time 4228
  asm("" : "+r"(kc));
  load(0, wl, wls, xsrc);
  cp_commit();
  load(1, wl + WW, wls + WW, xsrc + 128);
  cp_commit();
  cp_wait<1>();  // stage 0's own copies
  if constexpr (!MS) asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");  // this thread's x chunks -> async proxy
  auto ms_half = [&](const int stg, const int h, const u32 (&A)[4][4], const u32 (&B)[4][4]) {  // gw_item's MS1 MMAs on x half h
#pragma unroll
    for (int jj = 0; jj < 4; jj += 2) {
      const int xrow = lane & 7, xch = 2 * jj + (lane >> 3);
      u32 x0, x1, x2, x3;
      asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                   : "=r"(x0), "=r"(x1), "=r"(x2), "=r"(x3)
                   : "r"(xsm + stg * XS + h * XH + xrow * 128 + ((xch ^ (xrow & 7)) << 4)) : "memory");
      mma(acc[0], A[jj][0], A[jj][1], A[jj][2], A[jj][3], x0, x1);
      mma(acc[1], B[jj][0], B[jj][1], B[jj][2], B[jj][3], x0, x1);
      mma(acc[0], A[jj + 1][0], A[jj + 1][1], A[jj + 1][2], A[jj + 1][3], x2, x3);
      mma(acc[1], B[jj + 1][0], B[jj + 1][1], B[jj + 1][2], B[jj + 1][3], x2, x3);
    }
  };
  auto step = [&](const int stg, const int S, const bool refill, const unsigned char* w, const unsigned char* s, const u16* x) {
    const uint4 q0a = *(const uint4*)(wq + stg * WS), q1a = *(const uint4*)(wq + stg * WS + 512);
    const uint4 q0b = *(const uint4*)(wq + stg * WS + 1024), q1b = *(const uint4*)(wq + stg * WS + 1536);
    const uint2 sv = *(const uint2*)(wsv + stg * WS);
    __syncthreads();  // x: every thread's waited + fenced chunks of stage stg (RAW); every warp retired its reads of the refilled stage (WAR)
    if (refill) {  // K128 step S + 2 into the stage step S - 1 read
      load(stg == 0 ? 2 : stg - 1, w, s, x);
      cp_commit();
    }
    u32 sa, sb, A[4][4], B[4][4];
    scale4_pair(sv.x, k16, sa, sb);
    dec8(q1a.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]);
    dec8(q1a.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]);
    dec8(q1a.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]);
    dec8(q1a.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]);
    dec8(q0a.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]);
    dec8(q0a.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]);
    dec8(q0a.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]);
    dec8(q0a.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]);
    if constexpr (MS) {
      ms_half(stg, 0, A, B);
      scale4_pair(sv.y, k16, sa, sb);
      dec8(q1b.x, sb, kc, B[0][0], B[0][1], B[0][2], B[0][3]);
      dec8(q1b.y, sb, kc, B[1][0], B[1][1], B[1][2], B[1][3]);
      dec8(q1b.z, sb, kc, B[2][0], B[2][1], B[2][2], B[2][3]);
      dec8(q1b.w, sb, kc, B[3][0], B[3][1], B[3][2], B[3][3]);
      dec8(q0b.x, sa, kc, A[0][0], A[0][1], A[0][2], A[0][3]);
      dec8(q0b.y, sa, kc, A[1][0], A[1][1], A[1][2], A[1][3]);
      dec8(q0b.z, sa, kc, A[2][0], A[2][1], A[2][2], A[2][3]);
      dec8(q0b.w, sa, kc, A[3][0], A[3][1], A[3][2], A[3][3]);
      ms_half(stg, 1, A, B);
      if (S + 1 < NS) {  // stage S + 1's own copies; the next step's barrier publishes them
        if (refill) cp_wait<1>(); else cp_wait<0>();
      }
    } else {
      const u32 dl = (u32)wg_desc(xsm) + (u32)(stg * (XS >> 4));  // box3 V1t: the descriptor low word as a 32-bit add
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], A[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));
      wg_commit();
      u32 C[4][4], D[4][4];  // half 1's fragments: a second set (half 0's wgmmas still read A / B)
      scale4_pair(sv.y, k16, sa, sb);
      dec8(q1b.x, sb, kc, D[0][0], D[0][1], D[0][2], D[0][3]);
      dec8(q1b.y, sb, kc, D[1][0], D[1][1], D[1][2], D[1][3]);
      dec8(q1b.z, sb, kc, D[2][0], D[2][1], D[2][2], D[2][3]);
      dec8(q1b.w, sb, kc, D[3][0], D[3][1], D[3][2], D[3][3]);
      dec8(q0b.x, sa, kc, C[0][0], C[0][1], C[0][2], C[0][3]);
      dec8(q0b.y, sa, kc, C[1][0], C[1][1], C[1][2], C[1][3]);
      dec8(q0b.z, sa, kc, C[2][0], C[2][1], C[2][2], C[2][3]);
      dec8(q0b.w, sa, kc, C[3][0], C[3][1], C[3][2], C[3][3]);
      wg_fence();
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[0], C[j], ((u64)0x40000040u << 32) | (u64)(dl + (XH >> 4) + 2 * j));
#pragma unroll
      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], D[j], ((u64)0x40000040u << 32) | (u64)(dl + (XH >> 4) + 2 * j));
      wg_commit();
      if (S + 1 < NS) {  // stage S + 1's own copies done, then the proxy fence, under this step's MMAs
        if (refill) cp_wait<1>(); else cp_wait<0>();
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
      }
      wg_wait<0>();
      wg_pin<R>(acc);
    }
  };
  for (int S0 = 0; S0 < NS - 2; S0 += 3) {  // K128 steps 0-29 in 10 passes: step S0 + b uses stage b and refills stage (b + 2) % 3
    const unsigned char *wb = wl + (S0 + 2) * WW, *wbs = wls + (S0 + 2) * WW;  // the pass's refill sources (K128 steps S0 + 2 ..)
    const u16* xb = xsrc + (S0 + 2) * 128;
    asm("" : "+l"(wb), "+l"(wbs), "+l"(xb));  // opaque per-pass bases (gw_item's KD2 R form): immediates inside the pass
#pragma unroll
    for (int b = 0; b < 3; ++b) step(b, S0 + b, true, wb + b * WW, wbs + b * WW, xb + b * 128);
  }
#pragma unroll 1
  for (int b = 0; b < 2; ++b) step(b, NS - 2 + b, false, wl, wls, xsrc);  // steps 30, 31 (stages 0, 1): nothing left to load
  const float gs = GS[e] * 128.0f;
#pragma unroll
  for (int g = 0; g < NG; ++g)
#pragma unroll
    for (int i = 0; i < 2; ++i) {  // gw_item's GU epilogue: accumulator [4 g + i] / [4 g + 2 + i] = rows r0 / r0 + 8, token 8 g + c2 + i
      const int tk = g * 8 + c2 + i;
      if (tk < len) {
        u16* o = inter + (size_t)(start + tk) * KD;  // gate, up and their SiLU product rounded to BF16 as in SGLang
        int o0 = nt * 16 + r0, o1 = o0 + 8;
        o0 = (o0 & ~63) + 16 * ((o0 >> 2) & 3) + 2 * ((o0 & 63) >> 4) + (o0 & 1) + 8 * ((o0 >> 1) & 1);
        o1 = (o1 & ~63) + 16 * ((o1 >> 2) & 3) + 2 * ((o1 & 63) >> 4) + (o1 & 1) + 8 * ((o1 >> 1) & 1);
        float gt = bf2f(f2bf(acc[0][4 * g + i] * gs)), up = bf2f(f2bf(acc[1][4 * g + i] * gs));
        o[o0] = f2bf(silu_e(gt) * up);
        gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gs)); up = bf2f(f2bf(acc[1][4 * g + 2 + i] * gs));
        o[o1] = f2bf(silu_e(gt) * up);
      }
    }
  __syncthreads();
  if (done && tid == 0) publish_e(done + u);  // publish: this CTA's tile of unit u is written
}

'''
_K128_ANCHOR = "// moe-mech PAIR4-L (fresh-layer's MOE-WINDOW.md §7): moe_gwu with pair items"
_K128_CALL = "(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);\n"
_K128_SUBS = [("      if (ng <= 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, true>" + _K128_CALL,
               "      if (ng <= 1) gw_item_k128<1>(u, ct, Wb, GS, X, units, smem, done, stok, inter);  // ft-moe-dream K128\n"),
              ("      else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, true>" + _K128_CALL,
               "      else if (ng == 2) gw_item_k128<2>(u, ct, Wb, GS, X, units, smem, done, stok, inter);  // ft-moe-dream K128\n")]
_K128_SRC = []
_K128_KERNELS = {}
_k128_prev_kernel = _kernel


def _k128_src() -> str:  # moe_gwu4v's source (HEAD-VU twin) + gw_item_k128 before the moe_gwu4 family; NG 1-2 singles call it
    if not _K128_SRC:
        s = _HVU_GU_SRC
        assert s.count(_K128_ANCHOR) == 1, ("K128 anchor", s.count(_K128_ANCHOR))
        s = s.replace(_K128_ANCHOR, _K128_ITEM + _K128_ANCHOR, 1)
        for old, new in _K128_SUBS:
            assert s.count(old) == 1, ("K128 dispatch anchor", s.count(old), old[:90])
            s = s.replace(old, new, 1)
        _K128_SRC.append(s)
    return _K128_SRC[0]


def _kernel(name: str, smem: int = 0):
    if not (M_K128 & 1 and name.startswith("moe_gwu4v<")):
        return _k128_prev_kernel(name, smem)
    k = _K128_KERNELS.get(name)
    if k is None:
        a = name[name.index("<") + 1:-1].split(", ")
        assert a[0] == "4" and a[5] == "true", f"K128 twin needs moe_gwu4v's ST 4 / MS1 instance: {name}"
        k = _hpa_compile(_k128_src(), name, compute_capability="90a")
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        lib, n = torch.cuda._utils._get_gpu_runtime_library(), [ctypes.c_int(), ctypes.c_int()]
        for kk, c in zip((_k128_prev_kernel(name, smem), k), n):
            assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c), kk.func, 128, smem) == 0
        assert n[0].value == n[1].value, f"K128 twin {name}: {n[1].value} CTAs/SM vs {n[0].value}"
        _K128_KERNELS[name] = k
    return k


# ---- ft-moe-skew HP16 (okc/muse_moe_w4a16/ft_moe_skew/hp16/mk_hp16.py on moe_k128 f4e77015; do not edit): v16's gate/up with each
# 2-unit run (one expert, two adjacent 32-token units, contiguous rows) as two half items per column tile. Half h covers features
# ct * 64 + 32 h .. + 31 for both units' tokens in one m64 tile: warps 0 / 1 decode source warps 2 h / 2 h + 1's gate rows, warps 2 / 3 their
# up rows (NG 5-8, one accumulator set), so the run's W13 tile is copied and decoded once at moe_gwupc's 5 CTAs/SM. The up warps hand their
# accumulators to the gate warps through the idle x ring; every inter element is rounded as a single item rounds it. Singles count done[u]
# twice and a half counts both units once, so the down and the K-split tail wait for 128 per unit.
M_HP16 = 1  # FROZEN ON (ft-moe-skew 10-30: #6467, confirm #6469). 0 = the bank (moe_gwupc); 1 = moe_gwuhpc half pairs; 2 = moe_gwuhpc, every unit single (null); read per call
            # (MODE 3, SIB-ALIGN, was KILLED on #1215 and is gone)
_HP16_SMEM = 4 * (8192 + 2560) + 1024  # ST 4 x (64-row x stage + 4 x 640-B one-tile W slots) + the 1024-B alignment pad
_HP16_SRC = []
_HP16_ON = [False]
_HP16_KERNELS = {}
_HP16_EPI = r"""  if constexpr (HP == 1) {  // ft-moe-skew HP16: up warps (2, 3) hand their accumulators to gate warps (0, 1) through the idle x ring
    cp_wait<0>();
    __syncthreads();
    float* xs = (float*)smem;  // [R][64] floats: <= 8 KB of the 32-KB x ring
    if (warp >= 2) {
#pragma unroll
      for (int i = 0; i < R; ++i) xs[i * 64 + (warp - 2) * 32 + lane] = acc[0][i];
    }
    __syncthreads();
    if (warp < 2) {
      const int nh = ct * 4 + 2 * hsel + warp;  // the source warp's 16 features (production's nt)
#pragma unroll
      for (int g = 0; g < NG; ++g)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int tk = g * 8 + c2 + i;
          if (tk < len) {
            u16* o = inter + (size_t)(start + tk) * KD;  // gate, up and their SiLU product rounded to BF16 as in SGLang
            int o0 = nh * 16 + r0, o1 = o0 + 8;
            if (PERM) {  // feature f at (f & ~63) + linv(f & 63), as moe_gb
              o0 = (o0 & ~63) + 16 * ((o0 >> 2) & 3) + 2 * ((o0 & 63) >> 4) + (o0 & 1) + 8 * ((o0 >> 1) & 1);
              o1 = (o1 & ~63) + 16 * ((o1 >> 2) & 3) + 2 * ((o1 & 63) >> 4) + (o1 & 1) + 8 * ((o1 >> 1) & 1);
            }
            float gt = bf2f(f2bf(acc[0][4 * g + i] * gs)), up = bf2f(f2bf(xs[(4 * g + i) * 64 + warp * 32 + lane] * gs));
            o[o0] = f2bf(silu_e(gt) * up);
            gt = bf2f(f2bf(acc[0][4 * g + 2 + i] * gs)); up = bf2f(f2bf(xs[(4 * g + 2 + i) * 64 + warp * 32 + lane] * gs));
            o[o1] = f2bf(silu_e(gt) * up);
          }
        }
    }
    __syncthreads();
    if (done && tid == 0) {  // this half of both units' rows is written
      publish_e(done + u);
      publish_e(done + u + 1);
    }
    return;
  }
"""
_HP16_EDITS = [  # (old, new, count) inside gw_item of _src_wpc(False)
    ("bool PBDV = false, bool EVFP = false, int PK = 0>", "bool PBDV = false, bool EVFP = false, int PK = 0, int HP = 0>", 1),
    ("const int plen = 0) {  // plen: PAIR4 item length (NG > 4)\n",
     "const int plen = 0, const int hsel = 0) {  // plen: PAIR4 item length (NG > 4); hsel: ft-moe-skew HP16's half (HP 1)\n", 1),
    ("  constexpr int XSB = NG > 4 ? 8192 : 4096, XCH = NG > 4 ? 4 : 2, NCT = GU ? 64 : 32, R = 4 * NG;  // PAIR4: 64 token rows at NG > 4\n",
     "  constexpr int XSB = NG > 4 ? 8192 : 4096, XCH = NG > 4 ? 4 : 2, NCT = GU ? 64 : 32, R = 4 * NG;  // PAIR4: 64 token rows at NG > 4\n"
     "  constexpr int HSS = HP == 1 ? 2560 : GB_SS, HWS = HP == 1 ? 640 : GB_WS, HSO = HP == 1 ? 512 : 1024, NT = HP == 1 ? 1 : 2;  // HP16: one tile\n"
     "  static_assert(HP != 1 || (NG > 4 && GU && GWS && FASTS && SC == 2 && !KH && !KSV && !CG && !VEC && !PBDV && NSM == 8),\n"
     "                \"ft-moe-skew HP16: v16's SKPC gate/up halves only\");\n", 1),
    ("  const u32 xsm = (u32)__cvta_generic_to_shared(smem);     // [ST][32 rows x 128 B, swizzled], 1024-aligned\n",
     "  if constexpr (HP == 1) asm volatile(\"\" : \"+l\"(smem));  // HP16: the half body's smem base per item (E2B: else its offsets are hoisted\n"
     "                                                       // out of the item loop and the singles' K loops spill)\n"
     "  const u32 xsm = (u32)__cvta_generic_to_shared(smem);     // [ST][32 rows x 128 B, swizzled], 1024-aligned\n", 1),
    ("  const unsigned char* wq = wsb + warp * GB_WS + lane * 16;\n", "  const unsigned char* wq = wsb + warp * HWS + lane * 16;\n", 1),
    ("  const unsigned char* wsv = wsb + warp * GB_WS + 1024 + lane * 4;\n", "  const unsigned char* wsv = wsb + warp * HWS + HSO + lane * 4;\n", 1),
    ("  const u32 wsm = wbase + warp * GB_WS + lane * 16, ssm = wbase + warp * GB_WS + 1024 + lane * 4;\n",
     "  const u32 wsm = wbase + warp * HWS + lane * 16, ssm = wbase + warp * HWS + HSO + lane * 4;\n", 1),
    ("  const unsigned char* wl = wg + warp * (GWS ? 16 * SKPB : GB_WS) + lane * 16 + SKPC(k0);\n",
     "  const int wsrc = HP == 1 ? 2 * hsel + (warp & 1) : warp;  // HP16: warps 0 / 1 read source warps 2 hsel / 2 hsel + 1's gate codes, 2 / 3 their up codes\n"
     "  const unsigned char* wl = wg + wsrc * (GWS ? 16 * SKPB : GB_WS) + lane * 16 + SKPC(k0) + (HP == 1 ? 512 * (warp >> 1) : 0);\n", 1),
    ("  const unsigned char* wls = wg + warp * (GWS ? 16 * SKPB : GB_WS) + (GWS ? 4096 : 1024) + lane * 4 + SKPS(k0);\n",
     "  const unsigned char* wls = wg + wsrc * (GWS ? 16 * SKPB : GB_WS) + (GWS ? 4096 : 1024) + lane * 4 + SKPS(k0);\n", 1),
    ("buf * GB_SS", "buf * HSS", 19),
    ("lb * GB_SS", "lb * HSS", 12),
    ("(wsv + GB_SS)", "(wsv + HSS)", 1),
    ("(wsv + 2 * GB_SS)", "(wsv + 2 * HSS)", 1),
    ("    cp16h(wsm + buf * HSS + 512, wl + SKPC(step) + 512, polw);\n",
     "    if constexpr (HP != 1) cp16h(wsm + buf * HSS + 512, wl + SKPC(step) + 512, polw);\n", 1),
    ("cp16h(wsm + lb * HSS + 512, ", "if constexpr (HP != 1) cp16h(wsm + lb * HSS + 512, ", 4),
    ("const uint4 q1 = *(const uint4*)(wq + buf * HSS + 512);", "const uint4 q1 = HP == 1 ? q0 : *(const uint4*)(wq + buf * HSS + 512);", 4),
    ("scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb, GWS ? 0x7B807B80u : 0x77807780u);  // web-attn SKPC\n",
     "scale4_pair(sv, OPQ ? k16 : blockDim.x >> 3, sa, sb, GWS ? 0x7B807B80u : 0x77807780u);  // web-attn SKPC\n"
     "        if constexpr (HP == 1) { if (warp >> 1) sa = sb; }  // ft-moe-skew HP16: the up warps' scale\n", 8),
    ("dec8(qb[j], sb, kc, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);",
     "if constexpr (HP != 1) dec8(qb[j], sb, kc, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);", 4),
    ("dec2n(qb[j], sb, k16, k64, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);",
     "if constexpr (HP != 1) dec2n(qb[j], sb, k16, k64, F[j & 1][1][0], F[j & 1][1][1], F[j & 1][1][2], F[j & 1][1][3]);", 4),
    ("wgn<8 * NG>(acc[1], F[j & 1][1], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));",
     "if constexpr (HP != 1) wgn<8 * NG>(acc[1], F[j & 1][1], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));", 4),
    ("        if constexpr (D8) dec8(q1.", "        if constexpr (HP != 1) if constexpr (D8) dec8(q1.", 16),
    ("      for (int j = 0; j < 4; ++j) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j));",
     "      for (int j = 0; j < 4; ++j) { if constexpr (HP != 1) wgn<8 * NG>(acc[1], B[j], ((u64)0x40000040u << 32) | (u64)(dl + 2 * j)); }", 4),
    ("  float acc[2][R];\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n", "  float acc[NT][R];\n#pragma unroll\n  for (int t = 0; t < NT; ++t)\n", 1),
    ("  const float gs = GS[e] * 128.0f;\n  if constexpr (GU) {  // moe_gb<1>'s epilogue;",
     "  const float gs = GS[e] * 128.0f;\n" + _HP16_EPI + "  if constexpr (GU && HP != 1) {  // moe_gb<1>'s epilogue;", 1),
    ("      publish_e(done + u);\n      if constexpr (NG > 4) publish_e(done + u + 1);\n",
     "      if constexpr (HP == 2) asm volatile(\"red.release.gpu.global.add.s32 [%0], 2;\" :: \"l\"(done + u) : \"memory\");  // HP16: a single counts\n"
     "      else publish_e(done + u);  // twice (the down waits for 128) in one release (#1215: two releases per item cost the null +0.2-0.7 us)\n"
     "      if constexpr (NG > 4) publish_e(done + u + 1);\n", 1),
]
_HP16_PIN = ("template <int R> __device__ __forceinline__ void wg_pin(float (&acc)[2][R]) {\n#pragma unroll\n  for (int t = 0; t < 2; ++t)\n",
             "template <int R, int T = 2> __device__ __forceinline__ void wg_pin(float (&acc)[T][R]) {  // ft-moe-skew HP16: T = 1\n#pragma unroll\n"
             "  for (int t = 0; t < T; ++t)\n")
_HP16_K = r"""
// ft-moe-skew HP16: moe_gwupc's twin, MODE a template argument (a run-time mode stayed live across the inlined bodies: E2B #1 spilled
// 11 times in the NG 4 loop). MODE 1: a 2-unit run's head items take half 0 and its rider's items half 1 of each column tile (gw_item HP 1
// over both units' rows on one NG 8 body: rows past the pair's length are masked loads, never stored), so the item count stays; a run's
// odd last unit stays single. MODE 2: every unit single (null). Singles are gw_item HP 2 in every mode and come first in the dispatch
// (E2B: one half call site after them keeps the singles' K loops at production's spill count + 2 LDL; four NG 5-8 half sites spilled 34-48).
// Roles come from one round of independent loads (u - 3 .. u + 1): a while-walk of dependent loads cost ~0.6 us per call (SIB #1215).
// A run has at most 4 units here: moe_gwupc runs below P4S_MIN (129) tokens, and an expert gets at most one pair per token.
template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0, int MODE = 1>
__global__ void __launch_bounds__(128, 5) moe_gwuhpc(const unsigned char* __restrict__ Wb, const float* __restrict__ GS,
    const u16* __restrict__ X, const int* __restrict__ units, const int* __restrict__ nunits, const int* __restrict__ stok,
    u16* __restrict__ inter, int* __restrict__ done) {
  static_assert(MODE == 1 || MODE == 2, "HP16: MODE 1 (half pairs) or 2 (null)");
  constexpr int KG = KD2 & 7;
  extern __shared__ __align__(1024) unsigned char gw_raw[];
  const u32 raw = (u32)__cvta_generic_to_shared(gw_raw);
  unsigned char* smem = gw_raw + (((raw + 1023) & ~1023u) - raw);
  griddep_wait();  // routing tables from moe_prep
  griddep_launch();
  const int total = nunits[0] * 64;  // the only loop-carried value besides item
  for (int item = blockIdx.x; item < total; item += gridDim.x) {
    const int u = item / 64, ct = item % 64;
    int h = -1;
    if constexpr (MODE == 1) {  // u's offset in its run and whether a next unit exists: units of one expert are adjacent and contiguous
      const int e = units[3 * u], nu = total >> 6;
      const bool p1 = u >= 1 && units[3 * (u - 1)] == e, p2 = p1 && u >= 2 && units[3 * (u - 2)] == e;
      const bool p3 = p2 && u >= 3 && units[3 * (u - 3)] == e, nx = u + 1 < nu && units[3 * (u + 1)] == e;
      h = ((int)p1 + (int)p2 + (int)p3) & 1 ? 1 : (nx ? 0 : -1);  // odd offset: the rider of u - 1's pair; even with a next unit: the head
    }
    if (h < 0) {
      const int ng = (units[3 * u + 2] + 7) >> 3;
      if (ng == 1) gw_item<ST, FASTS, 1, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, false, false, 0, 2>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
      else if (ng == 2) gw_item<ST, FASTS, 2, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, false, false, 0, 2>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
      else if (ng == 3) gw_item<ST, FASTS, 3, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, false, false, 0, 2>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
      else gw_item<ST, FASTS, 4, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, false, false, 0, 2>(u, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter);
    } else {  // one half body for every pair
      const int b = u - h;
      gw_item<ST, FASTS, 8, SC, OPQ, true, PERM, false, MS1, D8, GWS, KG, false, false, 0, 8, false, true, 0, 1>(b, ct, false, Wb, GS, X, units, nullptr, nullptr, nullptr, smem, done, 0, stok, inter, 0, 0, 1, nullptr, nullptr, units[3 * b + 2] + units[3 * b + 5], h);
    }
  }
}
"""


def _hp16_src():
    if not _HP16_SRC:
        s = _src_wpc(False)
        a = s.index("template <int ST, bool FASTS, int NG, int SC, int OPQ, bool GU = false")
        b = s.index("\n}\n", s.index("void gw_item(", a)) + 3
        body = s[a:b]
        for old, new, n in _HP16_EDITS:
            assert body.count(old) == n, ("HP16 anchor", body.count(old), n, old[:80])
            body = body.replace(old, new)
        s = s[:a] + body + s[b:]
        assert s.count(_HP16_PIN[0]) == 1, "HP16 wg_pin anchor"
        _HP16_SRC.append(s.replace(_HP16_PIN[0], _HP16_PIN[1]) + _HP16_K)
    return _HP16_SRC[0]


_hp16_prev_kernel = _kernel
_hp16_prev_launch = _launch
_hp16_prev_kernel_fn = kernel_fn


def _kernel(name: str, smem: int = 0):
    if not name.startswith("moe_gwuhpc<"):
        return _hp16_prev_kernel(name, smem)
    k = _HP16_KERNELS.get(name)
    if k is None:
        k = _hpa_compile(_hp16_src(), name, compute_capability="90a")
        n = ctypes.c_int()  # uncached query at the twin's own smem (never moe_gwupc's _OCC entry)
        assert torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), k.func, 128, _HP16_SMEM) == 0
        assert n.value == 5, f"HP16 twin {name}: {n.value} CTAs/SM at {_HP16_SMEM} B dynamic smem (moe_gwupc runs 5)"
        _HP16_KERNELS[name] = k
    return k


def _launch(name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    if M_HP16 and name.startswith("moe_gwupc<") and args[2].shape[0] < P4S_MIN:  # v16's gate/up (M_SKPC 2: the only moe_gwupc launch). claude-moefix-h MOEFIX: only below P4S_MIN tokens (a run <= 4 units; no moe_gwp4 down there); at 320+ it hung / gave wrong rows (#12840)
        name, smem = "moe_gwuhpc<" + name[len("moe_gwupc<"):-1] + f", {int(M_HP16)}>", _HP16_SMEM  # MODE = M_HP16
        _HP16_ON[0] = True
    elif _HP16_ON[0] and name.startswith(("moe_gw5r<", "moe_gw5<", "moe_gws<", "moe_gw<")):  # the down and the K-split tail of that call
        assert args[9] == 64, f"HP16: {name} need {args[9]}"
        args = list(args[:9]) + [128] + list(args[10:])
    elif name.startswith("moe_final<"):
        _HP16_ON[0] = False
    return _hp16_prev_launch(name, grid, block, args, smem, pdl)


def kernel_fn(data, state):
    _HP16_ON[0] = False  # never carried across calls
    try:
        return _hp16_prev_kernel_fn(data, state)
    finally:
        _HP16_ON[0] = False


# ---- lmsys-audit PMAJ (okc/muse_moe_w4a16/lmsys_audit/pmaj/mk_pm.py): v16 gate/up W in pass-major order across tile groups ----
M_PM = 64  # m1 default (ft-moe-fused mk_m1b.py): the measured pm64 arm; 0 = production moe_gwuhpc on b13n8s_pc; G in PM_GS = twin moe_gwuhpm<..., G> on state["b13n8s_pm<G>"]; read per call
PM_GS = (64,)  # m1: only the default path's copy (was (1, 8, 64) in the A/B module); tile-group sizes built at prepare (each divides the 64 column tiles); 1 = the control (same code path and spill relief, warps interleaved per pass inside a tile only)
_PM_SRC = []
_PM_KERNELS = {}
_PM_N = [0]
_PM_CUR = [None]
_PM_MAC = [  # (old, new) on the twin source's macro lines (each once in the whole source; used only inside gw_item)
    ("#define SKPC(s) (GWS ? ((((s) >> 2) * SKPB) + (((s) & 3) * 1024)) : ((s) * WSTEP))",
     "#define SKPC(s) (GWS ? ((((s) >> 2) * PSTR) + (((s) & 3) * 1024)) : ((s) * WSTEP))  // lmsys-audit PMAJ: PSTR = gw_item's pass stride"),
    ("#define SKPS(s) (GWS ? ((((s) >> 2) * SKPB) + (((s) & 3) * SKSB)) : ((s) * WSTEP))",
     "#define SKPS(s) (GWS ? ((((s) >> 2) * PSTR) + (((s) & 3) * SKSB)) : ((s) * WSTEP))  // lmsys-audit PMAJ"),
]
_PM_GW = [  # (old, new, count) inside the twin source's gw_item
    ("bool PBDV = false, bool EVFP = false, int PK = 0, int HP = 0>", "bool PBDV = false, bool EVFP = false, int PK = 0, int HP = 0, int PMG = 0>", 1),
    ("  const unsigned char* wg = Wb + (size_t)(e * NCT + ct) * (GWS ? 64 * SKPB : 64 * GB_SS);",
     "  constexpr int PMGD = PMG ? PMG : 1, PSTR = PMG ? PMG * 4 * SKPB : SKPB, WSTR = PMG ? SKPB : 16 * SKPB;  // lmsys-audit PMAJ strides\n"
     "  static_assert(!PMG || (GWS && GU && NCT % PMGD == 0), \"lmsys-audit PMAJ: the SKPC gate/up only\");\n"
     "  const unsigned char* wg = PMG ? Wb + (((size_t)e * (NCT / PMGD) + ct / PMGD) * 16 * PMGD + ct % PMGD) * 4 * SKPB  // lmsys-audit PMAJ\n"
     "                                : Wb + (size_t)(e * NCT + ct) * (GWS ? 64 * SKPB : 64 * GB_SS);", 1),
    ("wsrc * (GWS ? 16 * SKPB : GB_WS)", "wsrc * (GWS ? WSTR : GB_WS)", 2),
    ("(GWS ? ((s0) >> 2) * SKPB : (s0 + ST - 1) * WSTEP)", "(GWS ? ((s0) >> 2) * PSTR : (s0 + ST - 1) * WSTEP)", 8),
]
_PM_KSTART = ("template <int ST, bool FASTS, int SC, int OPQ, bool PERM, bool MS1 = false, bool D8 = false, bool GWS = false, int KD2 = 0, "
              "int MODE = 1>\n__global__ void __launch_bounds__(128, 5) moe_gwuhpc(")


def _pm_src():
    if not _PM_SRC:
        s = _hp16_src()
        for old, new in _PM_MAC:
            assert s.count(old) == 1, ("PMAJ macro anchor", s.count(old), old[:60])
            s = s.replace(old, new)
        a = s.index("void gw_item(")
        t0 = s.rindex("template <", 0, a)
        b = s.index("\n}\n", a) + 3
        g = s[t0:b]
        for old, new, n in _PM_GW:
            assert g.count(old) == n, ("PMAJ gw anchor", g.count(old), n, old[:80])
            g = g.replace(old, new)
        s = s[:t0] + g + s[b:]
        assert s.count(_PM_KSTART) == 1, "PMAJ kernel anchor"
        k = s[s.index(_PM_KSTART):]
        k = k.replace("int KD2 = 0, int MODE = 1>\n__global__ void __launch_bounds__(128, 5) moe_gwuhpc(",
                      "int KD2 = 0, int MODE = 1, int PMG = 0>\n__global__ void __launch_bounds__(128, 5) moe_gwuhpm(", 1)
        n0 = k.count(", 0, 2>(u, ct, false,") + k.count(", 0, 1>(b, ct, false,")
        assert n0 == 5, ("PMAJ gw_item sites", n0)
        k = k.replace(", 0, 2>(u, ct, false,", ", 0, 2, PMG>(u, ct, false,").replace(", 0, 1>(b, ct, false,", ", 0, 1, PMG>(b, ct, false,")
        _PM_SRC.append(s + "\n// lmsys-audit PMAJ twin\n" + k)
    return _PM_SRC[0]


def _pm_pack(pc, g):  # [E, 64 tiles, 4 warps, 16 passes, 4480] -> [E, 64 / g, 16 passes, g, 4 warps, 4480]: the same bytes, pass-major in groups
    e, t, w, p, b = pc.shape
    assert (t, w, p, b) == (64, 4, 16, 4480) and t % g == 0, pc.shape
    return pc.view(e, t // g, g, w, p, b).permute(0, 1, 4, 2, 3, 5).contiguous()


_pm_prev_kernel = _kernel


def _kernel(name: str, smem: int = 0):
    if not name.startswith("moe_gwuhpm<"):
        return _pm_prev_kernel(name, smem)
    k = _PM_KERNELS.get(name)
    if k is None:
        k = _hpa_compile(_pm_src(), name, compute_capability="90a")
        n = ctypes.c_int()  # uncached query at the twin's own smem
        assert torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), k.func, 128, _HP16_SMEM) == 0
        assert n.value == 5, f"PMAJ twin {name}: {n.value} CTAs/SM at {_HP16_SMEM} B dynamic smem (moe_gwuhpc runs 5)"
        _PM_KERNELS[name] = k
    return k


_pm_inner_launch = _hp16_prev_launch


def _pm_launch(name, grid, block, args, smem=0, pdl=False):  # under HP16's _launch: sees moe_gwuhpc after its rename
    if M_PM and name.startswith("moe_gwuhpc<"):
        st = _PM_CUR[0]
        assert M_PM in PM_GS and name.endswith(", 1>") and st is not None and args[0] is st["b13n8s_pc"], (M_PM, name)
        name, args = "moe_gwuhpm<" + name[len("moe_gwuhpc<"):-1] + f", {M_PM}>", [st[f"b13n8s_pm{M_PM}"]] + list(args[1:])
        _PM_N[0] += 1
    return _pm_inner_launch(name, grid, block, args, smem, pdl)


_hp16_prev_launch = _pm_launch
_pm_prev_prepare = prepare


def prepare(weights):
    st = _pm_prev_prepare(weights)
    if st.get("b13n8s_pc") is not None:
        for g in PM_GS:
            st[f"b13n8s_pm{g}"] = _pm_pack(st["b13n8s_pc"], g)
    return st


_pm_prev_kernel_fn = kernel_fn


def kernel_fn(data, state):
    _PM_CUR[0] = state
    try:
        return _pm_prev_kernel_fn(data, state)
    finally:
        _PM_CUR[0] = None


# ---- ft-moe-fused PMAJ-D16 (okc/muse_moe_w4a16/ft_moe_fused/pmd/mk_pmd.py): the d16 gate/up W pass-major in tile groups ----
M_PMD = 64  # m2 default (ft-moe-fused mk_m2.py): the measured pm64 arm; 0 = production moe_gemmch on state["w13"]; G in PMD_GS = twin moe_gemmcq (PMD_G G) on state["w13_pm<G>"]; read per launch
PMD_GS = (64,)  # m2: only the default path's copy (was (8, 64, 256) in the A/B module); tile-group sizes built at prepare (each divides the 256 gate and 256 up tiles)
_PMD_PRE = "moe_gemm<1, 2, 4, 2, true, true, 4, false, 0, false, 1>"  # the d16 gate/up as its call site names it (before SKG / H6-SK16)
_PMD_NAME = "moe_gemmch<1, 2, 4, 2, true, true, 4, false, 0, false, 1>"  # what the base _launch compiles for it
_PMD_PERM = (0, 1, 4, 2, 3, 5, 6, 7)  # [E, 512 / G, G, 2 K halves, 9 passes, 4 slots, 32, 16] -> [E, 512 / G, 9 passes, G, 2 halves, 4 slots, 32, 16]
_PMD_SRC: dict = {}
_PMD_KERNELS: dict = {}
_PMD_N = [0]
_PMD_CUR = [None]
_PMD_ARM = [0]
_PMD_MAC = (  # uint4 units; PMQ / PMQD are constexprs of the function that uses them
    "#define PMSO(s) (PMQ ? ((((s) + 1) >> 2) * (PMQ * 256) + (((s) + 1) & 3) * 32) : (s) * 32)  // ft-moe-fused PMAJ-D16: step s of a K half (pass (s + 1) / 4)\n"
    "#define PMLB(s0) (PMQ ? (((s0) >> 2) + 1) * (PMQ * 256) : ((s0) + ST - 1) * 32)  // a K-loop block's refill base: steps s0 + 3 + b at + b * 32 (s0 % 4 == 0)\n"
    "#define PMTB(e, t, k0, TT) (PMQ ? (((size_t)((e) * ((TT) / PMQD) + (t) / PMQD) * 9 * PMQ + (t) % PMQD) * 256 + (size_t)((k0) >> 5) * 128) \\\n"
    "                                : ((size_t)((e) * (TT) + (t)) * NSTEP + (k0)) * 32)\n")
_PMD_GI = [  # (old, new, count) inside gemm_item
    ("  constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);  // weights + scales per stage (bytes)\n",
     "  constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);  // weights + scales per stage (bytes)\n"
     "  constexpr int PMQ = MODE == 1 ? PMD_G : 0, PMQD = PMQ ? PMQ : 1;  // ft-moe-fused PMAJ-D16\n"
     "  static_assert(!PMQ || (KS == 2 && ST == 4 && NSTEP == 64 && 256 % PMQ == 0), \"PMAJ-D16: the d16 gate/up's K halves and 4-step blocks\");\n", 1),
    ("const uint4* w0 = W + ((size_t)(e * TT + t0) * NSTEP + k0) * 32 + lane;", "const uint4* w0 = W + PMTB(e, t0, k0, TT) + lane;", 1),
    ("const uint4* w1 = W + ((size_t)(e * TT + t1) * NSTEP + k0) * 32 + lane;", "const uint4* w1 = W + PMTB(e, t1, k0, TT) + lane;", 1),
    ("cp16h(wsm + buf * WSB, w0 + step * 32, polw);", "cp16h(wsm + buf * WSB, w0 + PMSO(step), polw);", 1),
    ("cp16h(wsm + buf * WSB + 512, w1 + step * 32, polw);", "cp16h(wsm + buf * WSB + 512, w1 + PMSO(step), polw);", 1),
    ("const uint4 *wb0 = w0 + (s0 + ST - 1) * 32, *wb1 = w1 + (s0 + ST - 1) * 32;",
     "const uint4 *wb0 = w0 + PMLB(s0), *wb1 = w1 + PMLB(s0);", 9),
    ("const uint4* xw0 = W + ((size_t)(nxe * TT + xt0) * NSTEP + k0) * 32 + lane;", "const uint4* xw0 = W + PMTB(nxe, xt0, k0, TT) + lane;", 1),
    ("const uint4* xw1 = W + ((size_t)(nxe * TT + xt1) * NSTEP + k0) * 32 + lane;", "const uint4* xw1 = W + PMTB(nxe, xt1, k0, TT) + lane;", 1),
    ("xw0 + s * 32", "xw0 + PMSO(s)", 1),
    ("xw1 + s * 32", "xw1 + PMSO(s)", 1),
]
_PMD_IF = [  # (old, new, count) inside issue_first_w (MODE 1 only)
    ("  constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\n",
     "  constexpr int WSB = NW * (2 * 32 * 16 + 32 * 4);\n  constexpr int PMQ = PMD_G, PMQD = PMQ ? PMQ : 1;  // ft-moe-fused PMAJ-D16\n"
     "  static_assert(!PMQ || (KS == 2 && ST == 4 && NSTEP == 64), \"PMAJ-D16: the d16 gate/up's K halves\");\n", 1),
    ("const uint4* w0 = W + ((size_t)(e * 512 + nt) * NSTEP + k0) * 32 + lane;", "const uint4* w0 = W + PMTB(e, nt, k0, 512) + lane;", 1),
    ("const uint4* w1 = W + ((size_t)(e * 512 + 256 + nt) * NSTEP + k0) * 32 + lane;", "const uint4* w1 = W + PMTB(e, 256 + nt, k0, 512) + lane;", 1),
    ("cp16h(wsm + s * WSB, w0 + s * 32, polw);", "cp16h(wsm + s * WSB, w0 + PMSO(s), polw);", 1),
    ("cp16h(wsm + s * WSB + 512, w1 + s * 32, polw);", "cp16h(wsm + s * WSB + 512, w1 + PMSO(s), polw);", 1),
]


def _pmd_fn(s, sig):  # [template start, end) of the first function whose signature contains sig
    a = s.index(sig)
    return s.rindex("template <", 0, a), s.index("\n}\n", a) + 3


def _pmd_src(g: int) -> str:
    if g not in _PMD_SRC:
        s = _src_gch()
        for tok in ("PMSO", "PMLB", "PMTB", "PMQ", "PMD_G", "moe_gemmcq"):
            assert tok not in s, ("PMAJ-D16: name taken", tok)
        for sig, subs in (("void gemm_item(", _PMD_GI), ("void issue_first_w(", _PMD_IF)):
            t0, b = _pmd_fn(s, sig)
            f = s[t0:b]
            for old, new, n in subs:
                assert f.count(old) == n, ("PMAJ-D16 anchor", sig, f.count(old), n, old[:70])
                f = f.replace(old, new)
            s = s[:t0] + f + s[b:]
        assert s.count(") moe_gemmch(") == 1, "PMAJ-D16 kernel anchor"
        s = s.replace(") moe_gemmch(", ") moe_gemmcq(", 1)
        _PMD_SRC[g] = f"#define PMD_G {g}  // ft-moe-fused PMAJ-D16: tile group of the pass-major W copy (0 = production's addressing)\n" + _PMD_MAC + s
    return _PMD_SRC[g]


def _pmd_pack(w: torch.Tensor, g: int) -> torch.Tensor:  # [E, 512, 64, 32, 16] -> each K half's steps at slots 1..32 of 36, pass-major in groups of g tiles
    e = w.shape[0]
    assert tuple(w.shape[1:]) == (512, 64, 32, 16) and 256 % g == 0, w.shape
    x = torch.nn.functional.pad(w.view(e, 512, 2, 32, 32, 16), (0, 0, 0, 0, 1, 3))  # [E, tile, half, 36 slots, 32, 16], slot = step + 1
    return x.view(e, 512 // g, g, 2, 9, 4, 32, 16).permute(*_PMD_PERM).contiguous()


_pmd_prev_kernel = _kernel


def _kernel(name: str, smem: int = 0):
    g = _PMD_ARM[0]
    if not (g and name == _PMD_NAME):
        return _pmd_prev_kernel(name, smem)
    _PMD_ARM[0] = 0
    k = _PMD_KERNELS.get(g)
    if k is None:
        k = _hpa_compile(_pmd_src(g), "moe_gemmcq" + name[len("moe_gemmch"):])  # production's compile (no arch option)
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        lib, n = torch.cuda._utils._get_gpu_runtime_library(), [ctypes.c_int(), ctypes.c_int()]
        for kk, c in zip((_pmd_prev_kernel(name, smem), k), n):
            assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c), kk.func, 128, smem) == 0
        assert n[0].value == n[1].value, f"PMAJ-D16 twin G {g}: {n[1].value} CTAs/SM vs production's {n[0].value}"
        _PMD_KERNELS[g] = k
    return k


_pmd_prev_launch = _launch


def _launch(name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    st = _PMD_CUR[0]
    if not (M_PMD and name == _PMD_PRE and st is not None and args[0] is st["w13"]):
        return _pmd_prev_launch(name, grid, block, args, smem, pdl)
    assert M_PMD in PMD_GS and not _PMD_ARM[0], ("PMAJ-D16", M_PMD)
    _PMD_ARM[0] = M_PMD
    try:
        _pmd_prev_launch(name, grid, block, [st[f"w13_pm{M_PMD}"]] + list(args[1:]), smem, pdl)
    finally:
        armed, _PMD_ARM[0] = _PMD_ARM[0], 0
    assert not armed, f"PMAJ-D16: {name} launched without the twin (on the pass-major copy)"
    _PMD_N[0] += 1


_pmd_prev_prepare = prepare


def prepare(weights):
    st = _pmd_prev_prepare(weights)
    for g in PMD_GS:
        st[f"w13_pm{g}"] = _pmd_pack(st["w13"], g)
    torch.cuda.synchronize()
    return st


_pmd_prev_kernel_fn = kernel_fn


def kernel_fn(data, state):
    _PMD_CUR[0] = state
    try:
        return _pmd_prev_kernel_fn(data, state)
    finally:
        _PMD_CUR[0] = None


# ---- ft-moe-fused PMAJ-D32 (okc/muse_moe_w4a16/ft_moe_fused/pmd/mk_pmd32.py): the d32 gate/up W pass-major in tile groups ----
M_PMD32 = 256  # m3 default (ft-moe-fused mk_m3.py): the measured pm256 arm; 0 = production d32 gate/up on state["w13a"]; G in PMD32_GS = twin moe_gemmcq (PMD_G G) on state["w13a_pm<G>"]; read per launch
PMD32_GS = (64, 256)  # claude-armoe2-h A16P64: + w13a_pm64 for the d16 alu16 gate/up; m3: only the default path's copy (was (64, 256) in the A/B module); tile-group sizes built at prepare
_PMD32_NAME = "moe_gemmch<1, 2, 4, 2, true, true, 4, false, 0, true, 1, 0, 1, 0, 0, 1>"  # the d32 gate/up as the base _launch compiles it
_PMD32_KERNELS: dict = {}
_PMD32_G16 = {"moe_gemm<1, 2, 4, 2, true, true, 4, false, 0, true, 1>": 256}  # claude-moe4-h G16TG (exp #13066 / #13076: pm256 vs pm64 d16 -0.154/-0.044, d32 -0.092/-0.081 us both orders) on claude-armoe2-h A16P64: the d16 / d32 alu16 gate/up call site -> its tile group
_PMD32_NAME16 = "moe_gemmch<1, 2, 4, 2, true, true, 4, false, 0, true, 1, 0, 0, 0, 0, 1>"  # A16P64: that gate/up as the base _launch compiles it (no KPL)
_PMD32_N = [0]
_PMD32_ARM = [0]


def _pmd32_opts():  # the frozen LOT arm's compile options for this name at d32 (part 2 of arm 7: --maxrregcount=128)
    arm = LOT_ARMS[int(M_LOT)]
    part = next(LOT_ARMS[int(p)] for p in arm.get("parts", (arm["id"],)) if LOT_ARMS[int(p)]["target"] == _PMD32_NAME)
    assert int(part["case"]) == 2 and not part["edits"], part
    return list(part["opts"])


_pmd32_prev_kernel = _kernel


def _kernel(name: str, smem: int = 0):
    g = _PMD32_ARM[0]
    if not (g and name in (_PMD32_NAME, _PMD32_NAME16)):
        return _pmd32_prev_kernel(name, smem)
    _PMD32_ARM[0] = 0
    k = _PMD32_KERNELS.get((g, name))
    if k is None:
        k = _hpa_compile(_pmd_src(g), "moe_gemmcq" + name[len("moe_gemmch"):], nvcc_options=_pmd32_opts() if name == _PMD32_NAME else None)  # as _lot_compile (A16P64: the d16 name has no LOT arm)
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        lib, n = torch.cuda._utils._get_gpu_runtime_library(), [ctypes.c_int(), ctypes.c_int()]
        for kk, c in zip((_pmd32_prev_kernel(name, smem), k), n):
            assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c), kk.func, 128, smem) == 0
        assert n[0].value == n[1].value, f"PMAJ-D32 twin G {g}: {n[1].value} CTAs/SM vs production's {n[0].value}"
        _PMD32_KERNELS[(g, name)] = k
    return k


_pmd32_prev_launch = _launch


def _launch(name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    st = _PMD_CUR[0]
    if not (M_PMD32 and st is not None and name.startswith("moe_gemm<1, 2, ") and args[0] is st["w13a"]):
        return _pmd32_prev_launch(name, grid, block, args, smem, pdl)
    g = _PMD32_G16.get(name, M_PMD32)  # claude-armoe2-h A16P64: the d16 alu16 gate/up keeps tile group 64
    assert g in PMD32_GS and not _PMD32_ARM[0], ("PMAJ-D32", g)
    _PMD32_ARM[0] = g
    try:
        _pmd32_prev_launch(name, grid, block, [st[f"w13a_pm{g}"]] + list(args[1:]), smem, pdl)
    finally:
        armed, _PMD32_ARM[0] = _PMD32_ARM[0], 0
    assert not armed, f"PMAJ-D32: {name} launched without the twin (on the pass-major copy)"
    _PMD32_N[0] += 1


_pmd32_prev_prepare = prepare


def prepare(weights):
    st = _pmd32_prev_prepare(weights)
    for g in PMD32_GS:
        st[f"w13a_pm{g}"] = _pmd_pack(st["w13a"], g)
    torch.cuda.synchronize()
    return st


# ---- ft-moe-d1 CRUMB-D1 (okc/muse_moe_w4a16/ft_moe_d1/mk_cb.py on moe_m4_f60c1ce2; do not edit by hand)
M_CB = 7  # release default (exp #8559: KEEP under the judge protocol): bits 1 PLG (RANK5 gate/up params in line 0x200), 2 PLD (the d1 XWYR down too), 4 GSW (RANK5 gate/up W ring first); 0 = the bank
_CB_GU = "moe_gemm<1, 1, 4, 4, true, true, 4, true, 7, false, 0, 0, 0, 1, 1>"
_CB_DN = "moe_gemm<2, 1, 4, 8, true, true, 8, true, 9, false, 0, 2, 0, 0, 1>"
_CB_PERM = (11, 13, 16, 4, 5, 14, 15, 0, 1, 2, 3, 6, 7, 8, 9, 10, 12, 17)
_CB_OLD_SIG = 'moe_gemm(const uint4* __restrict__ W, const u32* __restrict__ S,\n    const float* __restrict__ GS, const u16* __restrict__ X, const int* __restrict__ units,\n    const int* __restrict__ nunits, const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y,\n    float* __restrict__ sumsq, const u16* __restrict__ nw1, int* __restrict__ done, int need,\n    const int* __restrict__ ids, int npairs, int lstart0, const int* __restrict__ lstart_ptr, const int* pos) {'
_CB_NEW_SIG = 'moe_gemmCB(int* __restrict__ done, const int* __restrict__ ids, const int* __restrict__ lstart_ptr,\n    const int* __restrict__ units, const int* __restrict__ nunits, int npairs, int lstart0,  // ft-moe-d1 PLINE2: line 0x200\n    const uint4* __restrict__ W, const u32* __restrict__ S, const float* __restrict__ GS, const u16* __restrict__ X,\n    const int* __restrict__ stok, u16* __restrict__ inter, u16* __restrict__ Y, float* __restrict__ sumsq,\n    const u16* __restrict__ nw1, int need, const int* pos) {'
_CB_MACROS = "\n#ifndef FK_XROWS\n#define FK_XROWS 0  // ft-moe-fused layout macros (mk_dlay.py): x ring rows (0 = the bank's TC)\n#endif\n#ifndef FK_SWAP\n#define FK_SWAP 0   // 1: the W ring at offset 0, the x ring after it\n#endif\n#ifndef FK_WGAP\n#define FK_WGAP 0   // bytes between the two rings\n#endif\n#define FK_XR(tc) (FK_XROWS ? FK_XROWS : (tc))\n#define FK_XOFF(xr, wr) (FK_SWAP ? (wr) + FK_WGAP : 0)\n#define FK_WOFF(xr, wr) (FK_SWAP ? 0 : (xr) + FK_WGAP)\n"
_CB_LAYOUT = [('#define LDX 72\n', "#define LDX 72\n\n#ifndef FK_XROWS\n#define FK_XROWS 0  // ft-moe-fused layout macros (mk_dlay.py): x ring rows (0 = the bank's TC)\n#endif\n#ifndef FK_SWAP\n#define FK_SWAP 0   // 1: the W ring at offset 0, the x ring after it\n#endif\n#ifndef FK_WGAP\n#define FK_WGAP 0   // bytes between the two rings\n#endif\n#define FK_XR(tc) (FK_XROWS ? FK_XROWS : (tc))\n#define FK_XOFF(xr, wr) (FK_SWAP ? (wr) + FK_WGAP : 0)\n#define FK_WOFF(xr, wr) (FK_SWAP ? 0 : (xr) + FK_WGAP)\n", 1), ('constexpr int XST = TC * LDX;', 'constexpr int XST = FK_XR(TC) * LDX;', 1), ('constexpr int TC = 8 * G, NTG = NW / KS, KST = NSTEP / KS, XST = TC * LDX;', 'constexpr int TC = 8 * G, NTG = NW / KS, KST = NSTEP / KS, XST = FK_XR(TC) * LDX;', 1), ('  u16* xs = (u16*)smem_raw;', '  u16* xs = (u16*)(smem_raw + FK_XOFF(ST * KS * XST * 2, ST * WSB));', 1), ('unsigned char* wsb = smem_raw + ST * KS * XST * 2;', 'unsigned char* wsb = smem_raw + FK_WOFF(ST * KS * XST * 2, ST * WSB);', 2), ('(float*)wsb : (float*)(wsb + ST * WSB);', '(float*)wsb : (float*)(smem_raw + ST * KS * XST * 2 + FK_WGAP + ST * WSB);', 1), ('(int*)(smem_raw + ST * KS * (8 * G * LDX) * 2 + ST * NW * (2 * 32 * 16 + 32 * 4) + NW * 8 * G * 32 * 4);', '(int*)(smem_raw + ST * KS * (FK_XR(8 * G) * LDX) * 2 + FK_WGAP + ST * NW * (2 * 32 * 16 + 32 * 4) + NW * 8 * G * 32 * 4);', 2)]  # mk_dlay.py's twin_src edits: (old, new, count)
_CB_SRC = {}  # "cs" / "cp" -> _SRC with the layout macros at the bank's defaults and the bank's / PLINE2's signature (built on first use)
_CB_KERNELS = {}


def _cb_src(prefix: str) -> str:  # "moe_gemmcs1" / "moe_gemmcp0" / "moe_gemmcp1": signature family + FK_SWAP digit
    if not _CB_SRC:
        s = _SRC
        for old, new, n in _CB_LAYOUT:
            assert s.count(old) == n, (s.count(old), n, old[:80])
            s = s.replace(old, new)
        assert s.count(") " + _CB_OLD_SIG) == 1
        _CB_SRC["cs"] = s.replace(") " + _CB_OLD_SIG, ") " + _CB_OLD_SIG.replace("moe_gemm(", "moe_gemmCB(", 1), 1)
        _CB_SRC["cp"] = s.replace(") " + _CB_OLD_SIG, ") " + _CB_NEW_SIG, 1)
    fam, sw = prefix[len("moe_gemm"):len("moe_gemm") + 2], prefix[-1]
    return f"#define FK_SWAP {sw}\n" + _CB_SRC[fam].replace(" moe_gemmCB(", f" {prefix}(", 1)


def _cb_route(name: str, args):  # -> (name, args) for M_CB; only the d1 RANK5 gate/up and the d1 XWYR down change
    if not M_CB:
        return name, args
    if name == _CB_GU and (M_CB & 5):
        fam, sw = ("cp" if M_CB & 1 else "cs"), (1 if M_CB & 4 else 0)
        name = f"moe_gemm{fam}{sw}<" + name[len("moe_gemm<"):]
        if fam == "cp":
            args = [args[i] for i in _CB_PERM]
    elif name == _CB_DN and (M_CB & 2):
        name, args = "moe_gemmcp0<" + name[len("moe_gemm<"):], [args[i] for i in _CB_PERM]
    return name, args


_cb_prev_kernel = _kernel


def _kernel(name: str, smem: int = 0):
    if not name.startswith(("moe_gemmcs", "moe_gemmcp")):
        return _cb_prev_kernel(name, smem)
    k = _CB_KERNELS.get(name)
    if k is None:
        k = _CB_KERNELS[name] = _hpa_compile(_cb_src(name.split("<", 1)[0]), name)
    if smem >= 48 * 1024:
        k.set_shared_memory_config(smem)
    return k


_cb_prev_launch = _launch


def _launch(name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    n, a = _cb_route(name, args)
    assert len(a) == len(args), (name, len(args))
    return _cb_prev_launch(n, grid, block, a, smem, pdl)


# ---- ft-moe-fused D32-DOWN-STREAM (okc/muse_moe_w4a16/ft_moe_fused/dnpm/mk_dnpm.py; team-lead 23:1x, ft-moe-bet2's handoff): loads-only
# twins of the d32 down moe_gemmc<2, 2, 4, 2, ...> (cb7 serves it on _src_gc(), H6-SK16 #4653) on today's W2 vs a pass-major W2 image
# (cb7's PMAJ edits _PMD_GI with PMQ on for MODE 2, + bet2's KOD stubs), armed per launch by the rig (dnpm_rig.py); timing only.
_DNPM = {"src": {}, "k": {}, "n": [0]}
_DNPM_ARM = [None]  # (PMD_G, GUKO) for the next d32 down launch, set by the rig; None = production
_DNPM_NAME = "moe_gemmc<2, 2, 4, 2, "
_DNPM_GI0 = ("constexpr int PMQ = MODE == 1 ? PMD_G : 0, PMQD = PMQ ? PMQ : 1;",  # both item kinds of the launch read one W pointer: the
             "constexpr int PMQ = (MODE == 2 && (KS == 2 || KS == 4) && ST == 4) ? PMD_G : 0, PMQD = PMQ ? PMQ : 1;")  # KS 2 items and the DN_SPLIT (G 1, KS 4) items
_DNPM_SA = ("KS == 2 && ST == 4 && NSTEP == 64 && 256 % PMQ == 0", "(KS == 2 || KS == 4) && ST == 4 && NSTEP == 64 && 256 % PMQ == 0")
# PMTB's K-quarter term: a KS 4 item's k0 16 / 48 starts 4 passes into its K half (gate FAIL #2759: those items read the image with production
# addressing; scratch pm_addr_check: 1,344 of 2,688 KS 4 addresses wrong before, 0 after; KS 2 unchanged)
_DNPM_TB = ("(size_t)((k0) >> 5) * 128)", "(size_t)((k0) >> 5) * 128 + (size_t)(((k0) & 31) >> 2) * (PMQ * 256))")
_DNPM_KO_FN = (
 ("__device__ __forceinline__ void dec(u32 q, u32 s0, u32 s1, u32& p0, u32& p1, u32& p2, u32& p3) {", "if constexpr (GUKO & 1) { p0 = q; p1 = q ^ s0; p2 = q ^ s1; p3 = s0 ^ s1; return; }"),
 ("__device__ __forceinline__ void dec2(u32 q, u32 s, u32& p0, u32& p1, u32& p2, u32& p3) {", "if constexpr (GUKO & 1) { p0 = q; p1 = q ^ s; p2 = q ^ 0x3C3C3C3Cu; p3 = s ^ 0x5A5A5A5Au; return; }"),
 ("__device__ __forceinline__ void decn(u32 q, u32 s0, u32 s1, u32 k16, u32 k64, u32& p0, u32& p1, u32& p2, u32& p3) {", "if constexpr (GUKO & 1) { p0 = q; p1 = q ^ s0; p2 = q ^ s1; p3 = s0 ^ k64; return; }"),
 ("__device__ __forceinline__ void dec2n(u32 q, u32 s, u32 k16, u32 k64, u32& p0, u32& p1, u32& p2, u32& p3) {", "if constexpr (GUKO & 1) { p0 = q; p1 = q ^ s; p2 = q ^ 0x3C3C3C3Cu; p3 = s ^ k64; return; }"),
 ("__device__ __forceinline__ void dec8(u32 q, u32 s, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {", "if constexpr (GUKO & 1) { p0 = q; p1 = q ^ s; p2 = q ^ 0x3C3C3C3Cu; p3 = s ^ kc; return; }"),
 ("__device__ __forceinline__ void dec8s(u32 q, u32 s0, u32 s1, u32 kc, u32& p0, u32& p1, u32& p2, u32& p3) {", "if constexpr (GUKO & 1) { p0 = q; p1 = q ^ s0; p2 = q ^ s1; p3 = s0 ^ kc; return; }"),
 ("__device__ __forceinline__ void alu16(u32 q0, u32 q1, u32 (&r)[8]) {", "if constexpr (GUKO & 1) { r[0] = q0; r[1] = q1; r[2] = q0 ^ q1; r[3] = q0 ^ 0x3C3C3C3Cu; r[4] = q1 ^ 0x3C3C3C3Cu; r[5] = q0 + q1; r[6] = q0 - q1; r[7] = q1 ^ 0x5A5A5A5Au; return; }"),
 ("__device__ __forceinline__ void mma(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {", "if constexpr (GUKO & 2) return;"),
 ("__device__ __forceinline__ void cp16h(u32 dst, const void* src, u64p pol) {", "if constexpr (GUKO & 4) return;"),
 ("__device__ __forceinline__ void cp4h(u32 dst, const void* src, u64p pol) {", "if constexpr (GUKO & 4) return;"),
 ("__device__ __forceinline__ void cp16(u32 dst, const void* src, int nbytes) {", "if constexpr (GUKO & 8) return;"),
 ("template <int N> __device__ __forceinline__ void cp_wait() {", "if constexpr ((GUKO & 32) && N > 0) return;"),
)
_DNPM_ACC = ("for (int i = 0; i < 4; ++i) acc[a][g][i] = 0.f;",
            "for (int i = 0; i < 4; ++i) acc[a][g][i] = (GUKO & 2) ? __uint_as_float(0x3F000000u | ((threadIdx.x * 2654435761u + (unsigned)i * 40503u + (unsigned)(a * 8 + g) * 97u) & 0x007FFFFFu)) : 0.f;")


def _dnpm_src(g, ko):
    key = (g, ko)
    if key not in _DNPM["src"]:
        s = _src_gc()
        for tok in ("PMSO", "PMLB", "PMTB", "PMQ", "PMD_G", "moe_gemmcd", "GUKO"):
            assert tok not in s, ("D32-DOWN-STREAM: name taken", tok)
        a = s.index("void gemm_item(")
        t0, b = s.rindex("template <", 0, a), s.index("\n}\n", a) + 3
        f = s[t0:b]
        for old, new, n in _PMD_GI:
            if _DNPM_GI0[0] in new:
                assert new.count(_DNPM_SA[0]) == 1, "D32-DOWN-STREAM static_assert anchor"
                new = new.replace(*_DNPM_GI0).replace(*_DNPM_SA)
            assert f.count(old) == n, ("D32-DOWN-STREAM PMAJ anchor", f.count(old), n, old[:70])
            f = f.replace(old, new)
        s = s[:t0] + f + s[b:]
        for head, stub in _DNPM_KO_FN:
            assert s.count(head) == 1, ("D32-DOWN-STREAM KO anchor", head[:60], s.count(head))
            s = s.replace(head, head + " " + stub)
        assert s.count(_DNPM_ACC[0]) == 1
        s = s.replace(*_DNPM_ACC)
        k0 = ") moe_gemmc(const uint4* __restrict__ W, const u32* __restrict__ S,"
        assert s.count(k0) == 1
        s = s.replace(k0, k0.replace(" moe_gemmc(", " moe_gemmcd("), 1)
        assert _PMD_MAC.count(_DNPM_TB[0]) == 1, "D32-DOWN-STREAM PMTB anchor"
        _DNPM["src"][key] = f"#define PMD_G {g}\n#define GUKO {ko}\n" + _PMD_MAC.replace(*_DNPM_TB) + s
    return _DNPM["src"][key]


def _dnpm_pack(w, g):  # [E, TT, 64, 32, 16] -> each K half's steps at slots 1..32 of 36, pass-major in groups of g tiles (cb7's _pmd_pack, any TT)
    e, tt = w.shape[0], w.shape[1]
    assert tuple(w.shape[2:]) == (64, 32, 16) and tt % g == 0 and 256 % g == 0, (tuple(w.shape), g)
    x = torch.nn.functional.pad(w.view(e, tt, 2, 32, 32, 16), (0, 0, 0, 0, 1, 3))
    return x.view(e, tt // g, g, 2, 9, 4, 32, 16).permute(*_PMD_PERM).contiguous()


_dnpm_prev_kernel = _kernel


def _kernel(name, smem=0):
    arm = _DNPM_ARM[0]
    if arm is None or not name.startswith(_DNPM_NAME):
        return _dnpm_prev_kernel(name, smem)
    _DNPM_ARM[0] = None
    key = (arm, name)
    k = _DNPM["k"].get(key)
    if k is None:
        k = _hpa_compile(_dnpm_src(*arm), "moe_gemmcd" + name[len("moe_gemmc"):], nvcc_options=["--maxrregcount=80"])
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        lib, n = torch.cuda._utils._get_gpu_runtime_library(), [ctypes.c_int(), ctypes.c_int()]
        for kk, c in zip((_dnpm_prev_kernel(name, smem), k), n):
            assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c), kk.func, 128, smem) == 0
        assert n[0].value == n[1].value, f"D32-DOWN-STREAM twin {arm}: {n[1].value} CTAs/SM vs production's {n[0].value}"
        _DNPM["k"][key] = k
    _DNPM["n"][0] += 1
    return k


# ---- D32-DOWN-STREAM real form (team-lead 23:3x, a crumb for the next MoE build): the d32 down on a pass-major W2 image, exact ----
M_DNPM = 256  # read per call: 0 = production; G in DNPM_GS = the d32 down as twin moe_gemmcd (PMD_G G, GUKO 0) on state["<w2 key>_pm<G>"]
DNPM_GS = (256,)
_DNPM_D32 = "moe_gemm<2, 2, 4, 2, true, true, 4, false, 0, true, 0, 0, 1>"  # the d32 down as its call site names it (#9087 capture)
_DNPM_CUR = [None]


def _dnpm_w2key(st, w):
    for k in ("w2n8", "w2"):
        if st.get(k) is w:
            return k
    return None


_dnpm_prev_launch = _launch


def _launch(name, grid, block, args, smem=0, pdl=False):
    st = _DNPM_CUR[0]
    if not (M_DNPM and st is not None and name == _DNPM_D32):
        return _dnpm_prev_launch(name, grid, block, args, smem, pdl)
    hit = next((h for h in _SKGC_CUR if h[0] is args[1]), None)  # ft-moe-fused PMG: the base renames it to moe_gemmc only then
    if not (M_SKGC in (1, 2) and hit is not None):
        return _dnpm_prev_launch(name, grid, block, args, smem, pdl)
    key = _dnpm_w2key(st, args[0])
    assert key is not None and M_DNPM in DNPM_GS and _DNPM_ARM[0] is None, ("D32-DOWN-STREAM real", key, M_DNPM)
    _DNPM_ARM[0] = (M_DNPM, 0)
    try:
        _dnpm_prev_launch(name, grid, block, [st[f"{key}_pm{M_DNPM}"]] + list(args[1:]), smem, pdl)
    finally:
        armed, _DNPM_ARM[0] = _DNPM_ARM[0], None
    assert armed is None, f"D32-DOWN-STREAM: {name} launched without the twin"


_dnpm_prev_prepare = prepare


def prepare(weights):
    st = _dnpm_prev_prepare(weights)
    for k in ("w2n8", "w2"):
        w = st.get(k)
        if isinstance(w, torch.Tensor) and w.dim() == 5 and tuple(w.shape[1:]) == (256, 64, 32, 16):
            for g in DNPM_GS:
                st[f"{k}_pm{g}"] = _dnpm_pack(w, g)
    torch.cuda.synchronize()
    return st


_dnpm_prev_kernel_fn = kernel_fn


def kernel_fn(data, state):
    _DNPM_CUR[0] = state
    try:
        return _dnpm_prev_kernel_fn(data, state)
    finally:
        _DNPM_CUR[0] = None



# ---- ft-moe-fused PW2-D16 (okc/muse_moe_w4a16/ft_moe_fused/cb8/mk_cb9g.py): the d16 down on cb8g's pass-major W2 image ----
M_DNPM16 = 1  # read per call: 1 = the d16 down runs twin moe_gemmchd (PMD_G = M_DNPM) on state["<w2 key>_pm<M_DNPM>"]; 0 = cb8g
_DNPM16_D16 = "moe_gemm<2, 2, 4, 2, true, true, 4, false, 0, true>"  # the d16 down as its call site names it (H6-SK16 -> moe_gemmch)
_DNPM16 = {"src": {}, "k": {}, "n": [0], "arm": [0]}


def _dnpm16_src(g):
    if g not in _DNPM16["src"]:
        s = _src_gch()
        for tok in ("PMSO", "PMLB", "PMTB", "PMQ", "PMD_G", "moe_gemmchd", "GUKO"):
            assert tok not in s, ("PW2-D16: name taken", tok)
        a = s.index("void gemm_item(")
        t0, b = s.rindex("template <", 0, a), s.index("\n}\n", a) + 3
        f = s[t0:b]
        for old, new, n in _PMD_GI:
            if _DNPM_GI0[0] in new:
                assert new.count(_DNPM_SA[0]) == 1, "PW2-D16 static_assert anchor"
                new = new.replace(*_DNPM_GI0).replace(*_DNPM_SA)
            assert f.count(old) == n, ("PW2-D16 PMAJ anchor", f.count(old), n, old[:70])
            f = f.replace(old, new)
        s = s[:t0] + f + s[b:]
        k0 = ") moe_gemmch(const uint4* __restrict__ W, const u32* __restrict__ S,"
        assert s.count(k0) == 1
        s = s.replace(k0, k0.replace(" moe_gemmch(", " moe_gemmchd("), 1)
        assert _PMD_MAC.count(_DNPM_TB[0]) == 1, "PW2-D16 PMTB anchor"
        _DNPM16["src"][g] = f"#define PMD_G {g}\n" + _PMD_MAC.replace(*_DNPM_TB) + s
    return _DNPM16["src"][g]


_dnpm16_prev_kernel = _kernel


def _kernel(name, smem=0):
    g = _DNPM16["arm"][0]
    if not (g and name.startswith("moe_gemmch<2, 2, 4, 2, ")):
        return _dnpm16_prev_kernel(name, smem)
    _DNPM16["arm"][0] = 0
    k = _DNPM16["k"].get((g, name))
    if k is None:
        k = _hpa_compile(_dnpm16_src(g), "moe_gemmchd" + name[len("moe_gemmch"):])  # production's compile for moe_gemmch
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        lib, n = torch.cuda._utils._get_gpu_runtime_library(), [ctypes.c_int(), ctypes.c_int()]
        for kk, c in zip((_dnpm16_prev_kernel(name, smem), k), n):
            assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c), kk.func, 128, smem) == 0
        assert n[0].value == n[1].value, f"PW2-D16 twin: {n[1].value} CTAs/SM vs production's {n[0].value}"
        _DNPM16["k"][(g, name)] = k
    _DNPM16["n"][0] += 1
    return k


_dnpm16_prev_launch = _launch


def _launch(name, grid, block, args, smem=0, pdl=False):
    st = _DNPM_CUR[0]
    if not (M_DNPM16 and M_DNPM and st is not None and name == _DNPM16_D16):
        return _dnpm16_prev_launch(name, grid, block, args, smem, pdl)
    key = _dnpm_w2key(st, args[0])
    hit = next((h for h in _SKGC_CUR if h[0] is args[1]), None)
    if key is None or f"{key}_pm{M_DNPM}" not in st or not (M_H6SK and M_SKGC in (1, 2) and hit is not None and len(hit) > 3 and hit[3] is not None):
        return _dnpm16_prev_launch(name, grid, block, args, smem, pdl)  # ft-moe-fused PMG: H6-SK16 renames it moe_gemmch only then
    assert not _DNPM16["arm"][0], "PW2-D16: nested arm"
    _DNPM16["arm"][0] = M_DNPM
    try:
        _dnpm16_prev_launch(name, grid, block, [st[f"{key}_pm{M_DNPM}"]] + list(args[1:]), smem, pdl)
    finally:
        armed, _DNPM16["arm"][0] = _DNPM16["arm"][0], 0
    assert not armed, f"PW2-D16: {name} launched without the twin"



# ---- claude-moed32-h L1X-CA-G2 on the m2 row (okc/muse_moe_w4a16/claude_moed32/m2ca; MoE tab #11243 / #11246 / #11295; m2 A/B #3872):
# the 9-64-token moe_gemm path's x / inter copies via L1, ONLY where the kernel's template G == 2 (d16 / d32 gate/ups and downs): a
# templated cp16x<G> replaces gemm_item's cp16 calls in every source derived from _src_gc(); G 1 (d1 / v1) and all other kernels keep .cg.
_L1XR_DEF = 'asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");\n}\n'
_L1XR_X = ('template <int GG> __device__ __forceinline__ void cp16x(u32 dst, const void* src, int nbytes) {  // L1X-CA-G2: G 2 via L1\n'
           '  if constexpr (GG == 2) asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");\n'
           '  else asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\\n" :: "r"(dst), "l"(src), "r"(nbytes) : "memory");\n}\n')
assert not _SRC_GC and not _SRC_GCH and not _SRC_GCP and not _PMD_SRC, "L1X-CA-G2: a 9-64-token source was built before this block"
_l1xr_prev_src_gc = _src_gc


def _src_gc():
    s = _l1xr_prev_src_gc()
    assert s.count(_L1XR_DEF) == 1 and "cp16x" not in s, "L1X-CA-G2 anchor"
    s = s.replace(_L1XR_DEF, _L1XR_DEF + _L1XR_X, 1)
    a = s.index("void gemm_item(")
    b = s.index("\n}\n", a)
    body = s[a:b]
    n = body.count("cp16(")
    assert n >= 8, ("L1X-CA-G2: gemm_item cp16 calls", n)
    return s[:a] + body.replace("cp16(", "cp16x<G>(") + s[b:]


# ZPNEXT: padding-only ZPAD port. 1=both paths, 2=general, 3=K128 singles.
# Every real activation remains BF16; all accumulator/merge types unchanged.
M_ZPNEXT = 1
_ZPNEXT_EDITS = [('    xdst[i] = xsm + row * 128 + ((ch ^ (row & 7)) << 4);\n  }\n', "    xdst[i] = xsm + row * 128 + ((ch ^ (row & 7)) << 4);\n  }\n#pragma unroll\n  for (int i = 0; i < XCH; ++i) {  // ft-moe-fused ZPAD (lmsys-audit #8192): the MMA's padding x rows (len <= row < 8 NG) hold zeros\n    const int row = (tid + 128 * i) >> 3;\n    if (!xok[i] && row < 8 * NG) {\n#pragma unroll\n      for (int b = 0; b < ST; ++b) *(uint4*)(smem + (xdst[i] - xsm) + b * XSB) = make_uint4(0u, 0u, 0u, 0u);\n    }\n  }\n"), ('  const u32 xdst = xsm + row * 128 + ((ch ^ (row & 7)) << 4);\n', '  const u32 xdst = xsm + row * 128 + ((ch ^ (row & 7)) << 4);\n  if (!xok && row < 8 * NG) {  // ft-moe-fused ZPAD (lmsys-audit #8192): both K64 halves of the 3 x stages\n#pragma unroll\n    for (int b = 0; b < 3; ++b) {\n      *(uint4*)(smem + (xdst - xsm) + b * XS) = make_uint4(0u, 0u, 0u, 0u);\n      *(uint4*)(smem + (xdst - xsm) + b * XS + XH) = make_uint4(0u, 0u, 0u, 0u);\n    }\n  }\n')]
_ZPNEXT_SRC = {}
_ZPNEXT_K = {}
_ZPNEXT_HITS = [0]
_zpnext_prev_kernel = _kernel


def _zpnext_src(mode):
    if mode not in _ZPNEXT_SRC:
        s = _k128_src()
        for i, (old, new) in enumerate(_ZPNEXT_EDITS):
            if (i == 0 and mode in (1, 2)) or (i == 1 and mode in (1, 3)):
                assert s.count(old) == 1, ("ZPNEXT anchor", mode, i, s.count(old))
                s = s.replace(old, new, 1)
        assert s.count(" moe_gwu4v(") == 1
        s = s.replace(" moe_gwu4v(", " moe_gwu4vznext%d(" % mode, 1)
        _ZPNEXT_SRC[mode] = s
    return _ZPNEXT_SRC[mode]


def _kernel(name, smem=0):
    mode = M_ZPNEXT
    if not (mode and name.startswith("moe_gwu4v<") and M_K128 & 1):
        return _zpnext_prev_kernel(name, smem)
    assert mode in (1, 2, 3)
    key = (mode, name, smem)
    k = _ZPNEXT_K.get(key)
    if k is None:
        twin = "moe_gwu4vznext%d" % mode + name[len("moe_gwu4v"):]
        k = _hpa_compile(_zpnext_src(mode), twin, compute_capability="90a")
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        _ZPNEXT_K[key] = k
    _ZPNEXT_HITS[0] += 1
    return k


# ---- claude-dbldg-h V32-SSQ-OWNER port (11-03; team-lead 06:4x; generated by okc/muse_moe_w4a16/claude_dbldg/ssq/mk_ssq.py; do not edit) ----
# codex-astra scout V32-SSQ-OWNER (muse/research/Cross/codex_astra_20261103_scouts/moe-v32-epilogue/; CUTLASS swap-shuffle reduction,
# BSD-3-Clause, LICENSE.cutlass there): gw_item's down epilogue reduce-scatters the per-token sum-of-squares across the 8 r0 lanes (same
# ascending 4 / 8 / 16 sum tree, token ownership moved) instead of a full XOR butterfly per token published by r0 == 0. Same atomics count.
# M_SSQ 0 = production; 1 = owner form in the v32 down (moe_gwp4), v16 down (moe_gw5r) and K-half tails (moe_gws); 2 = tails only;
# 3 = tails + v16 down (the v32 down twin spills 20 B on E2B).
# Twins moe_gwp4ssq / moe_gw5rssq / moe_gwsssq compiled from the row's own sources with the edit; production sources stay byte-identical.
M_SSQ = 1  # V32-SSQ-OWNER pinned: arm 1 (#3920)
_SSQ = {"on": 0}
_SSQ_K = {}
_SSQ_SRCS = {}
_SSQ_START = '  float w1v[4];\n#pragma unroll\n'
_SSQ_STOP = '  if constexpr (VEC & 2) {  // proj-midm DN-VEC: buffers'
_SSQ_REDUCE = '      ss += __shfl_xor_sync(0xffffffffu, ss, 4);\n      ss += __shfl_xor_sync(0xffffffffu, ss, 8);\n      ss += __shfl_xor_sync(0xffffffffu, ss, 16);\n      if (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);\n'
_SSQ_OWNER = '\n  // CUTLASS swap-shuffle idea, specialized to 8 feature lanes x 2*NG tokens.\n  // Preserve the ascending (4,8,16) sum tree; only token ownership moves.\n  // No additional shared/global storage, barriers, or global merge traffic.\n#pragma unroll\n  for (int batch = 0; batch < (2 * NG + 7) / 8; ++batch) {\n    constexpr int Q = NG == 1 ? 2 : NG == 2 ? 4 : 8;\n    float own[Q];\n#pragma unroll\n    for (int q = 0; q < Q; ++q)\n      own[q] = batch * 8 + q < 2 * NG ? ssq_owner[batch * 8 + q] : 0.f;\n    // At stage b, lane r0 keeps token bit b equal to its own bit b.\n#pragma unroll\n    for (int bit = 1; bit < Q; bit *= 2) {\n      const bool hi = (r0 & bit) != 0;\n#pragma unroll\n      for (int q = 0; q < Q / (2 * bit); ++q) {\n        const float keep = hi ? own[2*q + 1] : own[2*q];\n        const float send = hi ? own[2*q] : own[2*q + 1];\n        const float other = __shfl_xor_sync(0xffffffffu, send, 4 * bit);\n        own[q] = hi ? __fadd_rn(other, keep) : __fadd_rn(keep, other);\n      }\n    }\n    // Q<8: finish remaining feature lanes without changing token ownership.\n#pragma unroll\n    for (int bit = Q; bit < 8; bit *= 2) {\n      const float other = __shfl_xor_sync(0xffffffffu, own[0], 4 * bit);\n      own[0] = (r0 & bit) ? __fadd_rn(other, own[0]) : __fadd_rn(own[0], other);\n    }\n    const int q = batch * 8 + r0;\n    const int tk = (q / 2) * 8 + c2 + (q & 1);\n    if (r0 < Q && q < 2 * NG && tk < len)\n      atomicAdd(sumsq + start + tk, own[0]);\n  }\n'
_SSQ_FAM = {"moe_gws<": ("_SRC_W", " moe_gws("), "moe_gwp4<": ("_src_dnmp3", " moe_gwp4("), "moe_gw5r<": ("_src_gw5r", " moe_gw5r(")}


def _ssq_patch(text):
    lo = text.index("__device__ __forceinline__ void gw_item(")
    hi = text.index("template <int ST, bool FASTS, int SC, int OPQ, bool MS1", lo)
    body = text[lo:hi]
    assert body.count(_SSQ_START) == body.count(_SSQ_STOP) == body.count(_SSQ_REDUCE) == 1, "SSQ anchors"
    a, b = body.index(_SSQ_START), body.index(_SSQ_STOP)
    old = body[a:b]
    new = "  float ssq_owner[2 * NG];\n" + old.replace(_SSQ_REDUCE, "      ssq_owner[2*g+i] = ss;\n") + _SSQ_OWNER
    return text[:lo] + body[:a] + new + body[b:] + text[hi:]


def _ssq_src(fam):
    if fam not in _SSQ_SRCS:
        src_name, decl = _SSQ_FAM[fam]
        src = globals()[src_name]
        t = _ssq_patch(src() if callable(src) else src)
        assert t.count(decl) == 1, ("SSQ kernel decl", decl, t.count(decl))
        _SSQ_SRCS[fam] = t.replace(decl, decl[:-1] + "ssq(", 1)
    return _SSQ_SRCS[fam]


_ssq_prev_kernel = _kernel


def _kernel(name, smem=0):
    fam = next((f for f in _SSQ_FAM if name.startswith(f)), None)
    if not (fam and (M_SSQ == 1 or (M_SSQ == 2 and fam == "moe_gws<") or (M_SSQ == 3 and fam != "moe_gwp4<"))):
        return _ssq_prev_kernel(name, smem)
    tw = fam[:-1] + "ssq<" + name[len(fam):]
    k = _SSQ_K.get((tw, smem))
    if k is None:
        k = _hpa_compile(_ssq_src(fam), tw, compute_capability="90a")
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        lib = torch.cuda._utils._get_gpu_runtime_library()
        n0, n1 = ctypes.c_int(), ctypes.c_int()
        assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n0), _ssq_prev_kernel(name, smem).func, 128, smem) == 0
        assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n1), k.func, 128, smem) == 0
        assert n1.value == n0.value, f"SSQ {tw}: {n1.value} CTAs/SM vs production {n0.value}"
        _SSQ_K[(tw, smem)] = k
    _SSQ["on"] += 1
    return k


# ---- claude-outside-h PAD-ASYNC-DN (11-03; generated by okc/muse_moe_w4a16/claude_outside/pad/mk_pad.py; do not edit) ----
# The v32 / v16 downs' padded B columns (rows len .. 8 NG - 1) zero-filled once per item by cp.async with source size 0 (CUTLASS cp_async_zfill's
# primitive, BSD-3-Clause, on our own cp16). Live outputs unchanged. M_PADA 0 = production; 1 = early, 2 = late in the prologue. Read per call.
M_PADA = 2  # PAD-ASYNC-DN pinned by freeze_pad.py: v16 down, late form
_PADA = {"on": 0, "occ": {}}
_PADA_K = {}
_PADA_SRCS = {}
_PADA_FAM = {"moe_gw5r<": " moe_gw5rssq("}
_PADA_FORMS = {
    2: ("  auto load_x = [&](int buf, int step) {\n", """
  if constexpr (!GU) {
#pragma unroll
    for (int zi = 0; zi < XCH; ++zi) {
      const int zr = (tid + 128 * zi) >> 3;
      if (!xok[zi] && zr < 8 * NG) {
#pragma unroll
        for (int zs = 0; zs < ST; ++zs)
          cp16(xdst[zi] + zs * XSB, X, 0);
      }
    }
  }
"""),
}


def _pada_src(fam, arm):
    key = (fam, arm)
    if key not in _PADA_SRCS:
        t, decl = _ssq_src(fam), _PADA_FAM[fam]
        lo = t.index("__device__ __forceinline__ void gw_item(")
        hi = t.index("template <int ST, bool FASTS, int SC, int OPQ, bool MS1", lo)
        body = t[lo:hi]
        anchor, fill = _PADA_FORMS[arm]
        assert body.count(anchor) == 1, ("PAD-ASYNC-DN anchor", fam, arm, body.count(anchor))
        t = t[:lo] + body.replace(anchor, fill + anchor, 1) + t[hi:]
        assert t.count(decl) == 1, ("PAD-ASYNC-DN kernel decl", decl, t.count(decl))
        _PADA_SRCS[key] = t.replace(decl, decl[:-1] + f"pa{arm}(", 1)
    return _PADA_SRCS[key]


_pada_prev_kernel = _kernel


def _kernel(name, smem=0):
    arm = int(M_PADA)
    fam = next((f for f in _PADA_FAM if name.startswith(f)), None)
    if not (arm and fam):
        return _pada_prev_kernel(name, smem)
    assert arm in _PADA_FORMS and M_SSQ == 1, ("PAD-ASYNC-DN arm", arm, M_SSQ)
    tw = f"{fam[:-1]}ssqpa{arm}<" + name[len(fam):]
    k = _PADA_K.get((tw, smem))
    if k is None:
        k = _hpa_compile(_pada_src(fam, arm), tw, compute_capability="90a")
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        lib = torch.cuda._utils._get_gpu_runtime_library()
        n0, n1 = ctypes.c_int(), ctypes.c_int()
        assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n0), _pada_prev_kernel(name, smem).func, 128, smem) == 0
        assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n1), k.func, 128, smem) == 0
        assert n1.value == n0.value, f"PAD-ASYNC-DN {tw}: {n1.value} CTAs/SM vs production {n0.value}"
        _PADA["occ"][tw] = n1.value
        _PADA_K[(tw, smem)] = k
    _PADA["on"] += 1
    return k


# ---- claude-ssq2-h SSQ-D16 (11-03; generated by okc/muse_moe_w4a16/claude_ssq2/mk_ssqd.py; do not edit) ----
# V32-SSQ-OWNER's owner reduction (CUTLASS swap-shuffle, BSD-3-Clause, muse/research/Cross/codex_astra_20261103_scouts/moe-v32-epilogue/) in
# gemm_item's down epilogue: the 8 r0 lanes reduce-scatter the per-token sums of squares (same ascending 4 / 8 / 16 tree, same atomics count)
# instead of a full XOR butterfly per token published by r0 == 0. Bit 1 = moe_gemmchd (d16 / v1), bit 2 = moe_gemmcd (d32); read per launch.
# Twins moe_gemmchdo / moe_gemmcdo come from the row's own _dnpm16_src / _dnpm_src text with the edit; production sources stay byte-identical.
M_SSQD = 3  # SSQ-D16 pinned (#3930)
_SSQD = {"on": 0, "k": {}, "src": {}}
_SSQD_DECL = '    float w1v[4];\n    if (MODE == 2) {\n'
_SSQD_REDUCE = "        if (MODE == 2) {  // sum over the 8 lanes holding this token's rows\n          ss += __shfl_xor_sync(0xffffffffu, ss, 4);\n          ss += __shfl_xor_sync(0xffffffffu, ss, 8);\n          ss += __shfl_xor_sync(0xffffffffu, ss, 16);\n          if (r0 == 0 && tk < len) atomicAdd(sumsq + start + tk, ss);\n        }\n      }\n    }\n"
_SSQD_OWNER = '        if constexpr (MODE == 2) ssq_owner[2 * g + i] = ss;\n      }\n    }\n    if constexpr (MODE == 2) {\n      // CUTLASS swap-shuffle idea, specialized to 8 feature lanes x 2 G tokens per lane class. The ascending (4, 8, 16) sum tree stays;\n      // only token ownership moves. No added shared / global bytes, barriers or atomics.\n      static_assert(G == 1 || G == 2, "SSQ-D16: G 1 / 2 only");\n      constexpr int Q = 2 * G;\n      float own[Q];\n#pragma unroll\n      for (int q = 0; q < Q; ++q) own[q] = ssq_owner[q];\n      // At stage b, lane r0 keeps token bit b equal to its own bit b.\n#pragma unroll\n      for (int bit = 1; bit < Q; bit *= 2) {\n        const bool hi = (r0 & bit) != 0;\n#pragma unroll\n        for (int q = 0; q < Q / (2 * bit); ++q) {\n          const float keep = hi ? own[2 * q + 1] : own[2 * q];\n          const float send = hi ? own[2 * q] : own[2 * q + 1];\n          const float other = __shfl_xor_sync(0xffffffffu, send, 4 * bit);\n          own[q] = hi ? __fadd_rn(other, keep) : __fadd_rn(keep, other);\n        }\n      }\n      // Q < 8: finish the remaining feature lanes without changing token ownership.\n#pragma unroll\n      for (int bit = Q; bit < 8; bit *= 2) {\n        const float other = __shfl_xor_sync(0xffffffffu, own[0], 4 * bit);\n        own[0] = (r0 & bit) ? __fadd_rn(other, own[0]) : __fadd_rn(own[0], other);\n      }\n      const int otk = (r0 / 2) * 8 + c2 + (r0 & 1);\n      if (r0 < Q && otk < len) atomicAdd(sumsq + start + otk, own[0]);\n    }\n'
_SSQD_FAM = {"moe_gemmchd": lambda arm: _dnpm16_src(arm), "moe_gemmcd": lambda arm: _dnpm_src(*arm)}


def _ssqd_src(fam, arm):
    if (fam, arm) not in _SSQD["src"]:
        s = _SSQD_FAM[fam](arm)
        a = s.index("void gemm_item(")
        b = s.index("\n}\n", a)
        body = s[a:b]
        assert body.count(_SSQD_DECL) == 1 and body.count(_SSQD_REDUCE) == 1 and "ssq_owner" not in s, "SSQ-D16 anchors"
        body = body.replace(_SSQD_DECL, "    float ssq_owner[2 * G];\n" + _SSQD_DECL, 1).replace(_SSQD_REDUCE, _SSQD_OWNER, 1)
        s = s[:a] + body + s[b:]
        assert s.count(f" {fam}(") == 1, ("SSQ-D16 kernel name", fam)
        _SSQD["src"][fam, arm] = s.replace(f" {fam}(", f" {fam}o(", 1)
    return _SSQD["src"][fam, arm]


_ssqd_prev_kernel = _kernel


def _ssqd_twin(fam, arm, name, prod_prefix, smem, opts):
    tw = fam + "o" + name[len(prod_prefix):]
    k = _SSQD["k"].get((tw, arm, smem))
    if k is None:
        k = _hpa_compile(_ssqd_src(fam, arm), tw, nvcc_options=opts)  # the production twin's compile (no arch option)
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        lib, n = torch.cuda._utils._get_gpu_runtime_library(), [ctypes.c_int(), ctypes.c_int()]
        for kk, c in zip((_ssqd_prev_kernel(name, smem), k), n):
            assert lib.cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(c), kk.func, 128, smem) == 0
        assert n[0].value == n[1].value, f"SSQ-D16 {tw}: {n[1].value} CTAs/SM vs production's {n[0].value}"
        _SSQD["k"][tw, arm, smem] = k
    _SSQD["on"] += 1
    return k


def _kernel(name, smem=0):
    g = _DNPM16["arm"][0]
    if (M_SSQD & 1) and g and name.startswith("moe_gemmch<2, 2, 4, 2, "):
        _DNPM16["arm"][0] = 0
        return _ssqd_twin("moe_gemmchd", g, name, "moe_gemmch", smem, None)
    arm = _DNPM_ARM[0]
    if (M_SSQD & 2) and arm is not None and name.startswith(_DNPM_NAME):
        _DNPM_ARM[0] = None
        return _ssqd_twin("moe_gemmcd", arm, name, "moe_gemmc", smem, ["--maxrregcount=80"])
    return _ssqd_prev_kernel(name, smem)


# H6-GATHER-PREALIGN: original adaptation of TRT-LLM Marlin bit placement.
# Inspiration: NVIDIA CORPORATION & AFFILIATES 2022-2026, Apache-2.0,
# c3c1ad3ab84c811a5c2841a946c841dd3c8c2b1c marlin.cuh:274-281,295-302,323-330.
# No scale layout, BF16 boundary, FP32 accumulator, or fallback change.
M_HPA = 2  # DN only, frozen form (#3935)
_HPA_COMPILED = {}
_HPA_KERNELS = {}
_HPA_HITS = [0, 0]
_HPA_WITNESS = set()
_HPA_OLD = '''  if (j == 0) h3a = ((w & 0xF000F000u) >> 8) + 0x7B807B80u;
  else if (j == 1) { h3a += (w & 0x30003000u) >> 4; h3b = ((w & 0xC000C000u) >> 10) + 0x7B807B80u; }
  else h3b += (w & 0xF000F000u) >> 6;'''
_HPA_NEW = '''  if (j == 0) h3a = w & 0xF000F000u;
  else if (j == 1) {
    h3a = (h3a >> 4) | (w & 0x30003000u);
    h3a = (h3a >> 4) + 0x7B807B80u;
    h3b = w & 0xC000C000u;
  } else {
    h3b = (h3b >> 4) | (w & 0xF000F000u);
    h3b = (h3b >> 6) + 0x7B807B80u;
  }'''


KOPT = {}    # claude-knobs-moe-h (mk_sweep.py): {kernel name prefix (or exact name + "$"): [NVRTC options]} appended to that kernel's compile (a same-flag option replaces the old one)
KATTR = {}   # claude-farmall-h-moe: {kernel name prefix (or exact name + "$"): [[CUfunction_attribute, value], ...]} set right after the compile
SRCSUB = []  # claude-knobs-moe-h: [[kernel name prefix, old, new], ...] one-line source edits for the matching kernels (old must occur)


def _kmatch(_p, name):  # a key ending in "$" matches that exact kernel name, else any name starting with the key
    return name == _p[:-1] if _p.endswith("$") else name.startswith(_p)


def _kcompile(source, name, *args, **kwargs):  # KOPT / SRCSUB / census, then the compile: every NVRTC compile of the head goes through here
    for _p, _o in KOPT.items():
        if _kmatch(_p, name):
            _fl = {x.split("=")[0] for x in _o}
            kwargs["nvcc_options"] = [x for x in (kwargs.get("nvcc_options") or []) if x.split("=")[0] not in _fl] + list(_o)
            for _x in [x for x in kwargs["nvcc_options"] if x.startswith("--cc=")]:  # pseudo-option: --cc=90a sets the compute capability
                kwargs["compute_capability"] = _x[5:]
                kwargs["nvcc_options"] = [x for x in kwargs["nvcc_options"] if x != _x] or None
    for _p, _old, _new in SRCSUB:
        if _kmatch(_p, name):
            assert _old in source, ("SRCSUB anchor missing", name, _old[:80])
            source = source.replace(_old, _new)
    k = torch.cuda._compile_kernel(source, name, *args, **kwargs)
    for _p, _al in KATTR.items():
        if _kmatch(_p, name):
            for _at, _v in _al:
                _rc = torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(k.func, _at, _v)
                assert _rc == 0, ("KATTR cuFuncSetAttribute", name, _at, _v, _rc)
    return source, k, kwargs


def _hpa_compile(source, name, *args, **kwargs):
    source, k, kwargs = _kcompile(source, name, *args, **kwargs)
    _HPA_COMPILED[id(k)] = (k, source, name, args, kwargs)
    return k


_hpa_prev_kernel = _kernel


def _kernel(name, smem=0):
    # Let the incumbent consume its per-launch PMAJ flags and choose the real
    # final source/options first. Never patch an intermediate generator string.
    k = _hpa_prev_kernel(name, smem)
    mode = M_HPA
    if not mode or not name.startswith("moe_gemmch<"):
        return k
    phase = int(name.split("<", 1)[1].split(",", 1)[0])
    assert phase in (1, 2)
    if not (mode & phase):
        return k
    assert id(k) in _HPA_COMPILED, ("HPA missing actual compiler record", name)
    _, source, actual, args, kwargs = _HPA_COMPILED[id(k)]
    assert source.count(_HPA_OLD) == 1, ("HPA final gather anchor", actual)
    key = (id(k), smem)
    twin = _HPA_KERNELS.get(key)
    if twin is None:
        prefix = actual.split("<", 1)[0]
        newprefix = prefix + "hpa"
        anchor = " " + prefix + "("
        assert source.count(anchor) == 1, ("HPA actual entry anchor", actual)
        source = source.replace(_HPA_OLD, _HPA_NEW, 1).replace(anchor, " " + newprefix + "(", 1)
        _, twin, _ = _kcompile(source, newprefix + actual[len(prefix):], *args, **kwargs)
        if smem >= 48 * 1024:
            twin.set_shared_memory_config(smem)
        _HPA_KERNELS[key] = twin
    _HPA_HITS[phase - 1] += 1
    _HPA_WITNESS.add((mode, name, actual))
    return twin


# ---- claude-moev1-h GUF-C16 (okc/muse_moe_w4a16/claude_moev1/gq/mk_gq.py on moe_fpf8_7ba54b21; do not edit): v1 (m = 8) gate/up first on the
# c16 kernels' own sources, no moe_prep2 node (see the generator's docstring). M_GQ 0 = 7ba54b21; read per call.
M_GQ = 64  # frozen release; unsafe diagnostic bit 8 removed                                                                                                                                                        
_GQ = {"arm": None, "k": {}, "n": [0, 0, 0, 0, 0], "occ": {}, "m": 0}  # n: gate/up twins, down twins, of which GQ-DN1, GQ-DN2, GQ-DN2L
_GQ_GU = "moe_gemmch<1, 2, 4, 2, true, true, 4, false, 0, false, 1>"  # = _PMD_NAME: the c16 gate/up as the base _launch asks _kernel for it
_GQ_DN = "moe_gemmch<2, 2, 4, 2, true, true, 4, false, 0, true>"  # the c16 down, likewise (PW2-D16 / SSQ-D16 / HPA pick its source)
_GQ_GU_TW = "moe_gemmcq<1, 2, 4, 2, true, true, 4, true, 0, false, 1, 0, 0, 1>"  # the PMAJ-D16 twin as GUF (8th), XPF 1 (11th), CF 1 (14th)
_GQ_OLD = '        if (k > 0) issue_first_w<G, ST, KS, NW, URF>(un.x, item % NC, W, S, smem_raw);\n        gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, true, D8, 0, 0, KPL, X1R, URF>(item / NC, item % NC, false, W, S, GS, X, units, stok, inter, Y,\n                                                        sumsq, nw1, smem_raw, done, need, make_int4(un.x, un.y, un.z, 0), rk,\n                                                        un.x, pos);'
_GQ_NEW = "        if (k > 0 && !(XPF != 0 && k < GUF_RMAX)) issue_first_w<G, ST, KS, NW, URF>(un.x, item % NC, W, S, smem_raw);  // claude-moev1-h GUF-C16: with XPF the item before issued them\n        const int gqx = (XPF != 0 && k + 1 < nmine && k + 1 < GUF_RMAX) ? uts[k + 1].x : -1;  // GUF-C16: XPF16, the next item's expert (its CTA tile below)\n        gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, true, D8, XPF, 0, KPL, X1R, URF>(item / NC, item % NC, false, W, S, GS, X, units, stok, inter, Y,\n                                                        sumsq, nw1, smem_raw, done, need, make_int4(un.x, un.y, un.z, 0), rk,\n                                                        un.x, pos, gqx, (item + (int)gridDim.x) % NC);"
_GQ_DN1_OLD = '        const int j = item - nn, u = nu - nl + j / (2 * NC), pc = j % (2 * NC);\n        if ((GUF ? __ldcg(units + 3 * u + 2) : units[3 * u + 2]) <= 8)\n          gemm_item<MODE, 1, DN_SPLIT_ST, 4, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,\n                                                            done, need);\n        else if (pc < NC)\n          gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,\n                                                    done, need);'
_GQ_DN1_NEW = '        const int j = item - nn, u = nu - nl + j / (2 * NC), pc = j % (2 * NC);\n        const int4 ur = GUF ? make_int4(__ldcg(units + 3 * u), __ldcg(units + 3 * u + 1), __ldcg(units + 3 * u + 2), 0) : make_int4(-1, 0, 0, 0);  // claude-moev1-h GQ-DN1: the row in one trip, passed as pre\n        if ((GUF ? ur.z : units[3 * u + 2]) <= 8)\n          gemm_item<MODE, 1, DN_SPLIT_ST, 4, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,\n                                                            done, need, ur);\n        else if (pc < NC)\n          gemm_item<MODE, G, ST, KS, FASTS, SYNCW, NW, GUF, D8, 0, 0, KPL, 0, URF>(u, pc, first, W, S, GS, X, units, stok, inter, Y, sumsq, nw1, smem_raw,\n                                                    done, need, ur);'
_GQ_DN2 = [("  } else {  // the last DN_SPLIT_L units' items run as 32-row halves (G 1, K split 4) when the unit has <= 8 tokens\n    const int nu = GUF ? __ldcg(nunits) : nunits[0];\n", "  } else {  // the last DN_SPLIT_L units' items run as 32-row halves (G 1, K split 4) when the unit has <= 8 tokens\n    int tv0 = 0, tv1 = 0, tv2 = 0, tv3 = 0, tv4 = 0, tv5 = 0;  // claude-moev1-h GQ-DN2: every warp holds the whole unit table, loaded with nunits (one coherent trip)\n    if constexpr (GUF) {\n      const int tn = 3 * ((int)(gridDim.x / NC) - DN_SPLIT_L), ln = threadIdx.x & 31;  // 3 x max_units ints: grid = (max_units + DN_SPLIT_L) x NC\n      if (ln < tn) tv0 = __ldcg(units + ln);\n      if (32 + ln < tn) tv1 = __ldcg(units + 32 + ln);\n      if (64 + ln < tn) tv2 = __ldcg(units + 64 + ln);\n      if (96 + ln < tn) tv3 = __ldcg(units + 96 + ln);\n      if (128 + ln < tn) tv4 = __ldcg(units + 128 + ln);\n      if (160 + ln < tn) tv5 = __ldcg(units + 160 + ln);\n    }\n    auto dn2 = [&](const int i) {  // GQ-DN2: table int i (warp-uniform) from the lane that loaded it\n      const int r = i >> 5, x = r == 0 ? tv0 : r == 1 ? tv1 : r == 2 ? tv2 : r == 3 ? tv3 : r == 4 ? tv4 : tv5;\n      return __shfl_sync(0xffffffffu, x, i & 31);\n    };\n    const int nu = GUF ? __ldcg(nunits) : nunits[0];\n"), ('        const int4 ur = GUF ? make_int4(__ldcg(units + 3 * u), __ldcg(units + 3 * u + 1), __ldcg(units + 3 * u + 2), 0) : make_int4(-1, 0, 0, 0);  // claude-moev1-h GQ-DN1: the row in one trip, passed as pre\n', '        const int4 ur = GUF ? make_int4(dn2(3 * u), dn2(3 * u + 1), dn2(3 * u + 2), 0) : make_int4(-1, 0, 0, 0);  // claude-moev1-h GQ-DN2: the row from the table loaded with nunits\n')]  # (old, new) applied after GQ-DN1's edit
_GQ_DN2L = [("  } else {  // the last DN_SPLIT_L units' items run as 32-row halves (G 1, K split 4) when the unit has <= 8 tokens\n    const int nu = GUF ? __ldcg(nunits) : nunits[0];\n", "  } else {  // the last DN_SPLIT_L units' items run as 32-row halves (G 1, K split 4) when the unit has <= 8 tokens\n    int sv = 0;  // claude-moev1-h GQ-DN2L: lane l < 12 loads int l % 3 of this CTA's split-tail unit row as if l / 3 main units ran, with nunits (one coherent trip)\n    if constexpr (GUF) {\n      const int ln = threadIdx.x & 31, q = ln / 3, b = (int)blockIdx.x, mu = (int)(gridDim.x / NC) - DN_SPLIT_L;\n      const int uq = q + (b - q * NC) / (2 * NC);\n      if (ln < 12 && b >= q * NC && uq < mu) sv = __ldcg(units + 3 * uq + ln % 3);\n    }\n    const int nu = GUF ? __ldcg(nunits) : nunits[0];\n"), ('        const int4 ur = GUF ? make_int4(__ldcg(units + 3 * u), __ldcg(units + 3 * u + 1), __ldcg(units + 3 * u + 2), 0) : make_int4(-1, 0, 0, 0);  // claude-moev1-h GQ-DN1: the row in one trip, passed as pre\n', "        const int qs = nu - nl;  // GQ-DN2L: main units; the speculated row when this is the CTA's first item and qs <= 3, else one more trip (GQ-DN1)\n        int4 ur;\n        if (GUF && item == (int)blockIdx.x && qs <= 3)\n          ur = make_int4(__shfl_sync(0xffffffffu, sv, 3 * qs), __shfl_sync(0xffffffffu, sv, 3 * qs + 1), __shfl_sync(0xffffffffu, sv, 3 * qs + 2), 0);\n        else\n          ur = GUF ? make_int4(__ldcg(units + 3 * u), __ldcg(units + 3 * u + 1), __ldcg(units + 3 * u + 2), 0) : make_int4(-1, 0, 0, 0);\n")]  # GQ-DN2L's (old, new), after GQ-DN1's edit


def _gq_gu_src():  # the c16 gate/up's own source (what PMAJ-D16 compiles) with the GUF item loop's XPF16 edit
    s = _pmd_src(M_PMD)
    assert s.count(_GQ_OLD) == 1, "GUF-C16 loop anchor"
    return s.replace(_GQ_OLD, _GQ_NEW, 1)


def _gq_flip(name):  # GUF (the 8th template argument) false -> true
    a = name[name.index("<") + 1:-1].split(", ")
    assert a[7] == "false", name
    a[7] = "true"
    return name[:name.index("<")] + "<" + ", ".join(a) + ">"


def _gq_twin(tw, src, smem, args=(), kw=None):
    k = _GQ["k"].get((tw, smem))
    if k is None:
        _, k, _ = _kcompile(src, tw, *args, **(kw or {}))
        if smem >= 48 * 1024:
            k.set_shared_memory_config(smem)
        _GQ["k"][(tw, smem)] = k
    return k


def _gq_occ(k, smem, threads=128):
    n = ctypes.c_int()
    assert torch.cuda._utils._get_gpu_runtime_library().cuOccupancyMaxActiveBlocksPerMultiprocessor(ctypes.byref(n), k.func, threads, smem) == 0
    return n.value


_gq_prev_kernel = _kernel


def _kernel(name, smem=0):
    arm = _GQ["arm"]
    k = _gq_prev_kernel(name, smem)  # production's chain first: it consumes the PMAJ-D16 / PW2-D16 / SSQ-D16 arms and picks the real kernel
    if arm is None:
        return k
    _GQ["arm"] = None
    if arm == "gu":
        assert name == _GQ_GU and k is _PMD_KERNELS.get(M_PMD), ("GUF-C16 gate/up: the chain did not pick the PMAJ-D16 twin", name)
        rec = _HPA_COMPILED[id(k)]
        assert rec[1] == _pmd_src(M_PMD) and rec[2] == "moe_gemmcq" + name[len("moe_gemmch"):] and not rec[3] and not rec[4], rec[2:]
        tw = _gq_twin(_GQ_GU_TW, _gq_gu_src(), smem)
    else:
        assert arm in ("dn", "dn1", "dn2", "dn2l") and name == _GQ_DN, (arm, name)
        ik = next(kk for kk, t in _HPA_KERNELS.items() if t is k and kk[1] == smem)  # HPA's own key: (id of its source kernel, smem)
        _, src, actual, args, kw = _HPA_COMPILED[ik[0]]
        prefix = actual.split("<", 1)[0]
        assert prefix == "moe_gemmchdo" and actual == prefix + name[len("moe_gemmch"):], actual
        src = src.replace(_HPA_OLD, _HPA_NEW, 1).replace(" " + prefix + "(", " " + prefix + "hpa(", 1)  # = the HPA layer's own twin source
        sfx = "hpa"
        if arm in ("dn1", "dn2", "dn2l"):  # GQ-DN1: the split-tail row in one trip; GQ-DN2: the table loaded with nunits
            assert src.count(_GQ_DN1_OLD) == 1 and src.count(" " + prefix + "hpa(") == 1, "GQ-DN1 anchors"
            src, sfx = src.replace(_GQ_DN1_OLD, _GQ_DN1_NEW, 1), "hpa1"
            if arm in ("dn2", "dn2l"):
                for o, n in (_GQ_DN2 if arm == "dn2" else _GQ_DN2L):
                    assert src.count(o) == 1, ("GQ-DN2 anchor", o[:60])
                    src = src.replace(o, n, 1)
                sfx = "hpa2" if arm == "dn2" else "hpa3"
            src = src.replace(" " + prefix + "hpa(", " " + prefix + sfx + "(", 1)
            _GQ["n"][{"dn1": 2, "dn2": 3, "dn2l": 4}[arm]] += 1
        tw = _gq_twin(_gq_flip(prefix + sfx + actual[len(prefix):]), src, smem, args, kw)
    _GQ["n"][arm != "gu"] += 1
    _GQ["occ"][arm] = (_gq_occ(k, smem), _gq_occ(tw, smem))
    return tw


def _gq(x, topk_ids, topk_weights, local_start, state):
    """v1 GUF-C16: gate/up (chain head, no PDL; CTA 0 writes the tables) -> down (PDL) -> final (PDL), on the c16 kernels' sources."""
    ids = topk_ids.contiguous()
    m = x.shape[0]
    p = m * 8
    g, ks1, ks2, st = _config(m)
    assert m == 8 and (g, ks1, ks2, st) == (2, 2, 2, 4) and _d8dn(m) and not _a16gu(m) and M_PMD and M_XPF16 and M_H6SK, "GUF-C16: the c16 route at m = 8"
    tc = 8 * g
    max_units = min(N_LOCAL, p) + (p + tc - 1) // tc
    dev = x.device
    sms = torch.cuda.get_device_properties(dev).multi_processor_count
    iw = torch.empty(3 * max_units + 1 + 2 * p, dtype=torch.int32, device=dev)
    o = 3 * max_units
    units, nunits, stok, pos = iw[:o], iw[o:o + 1], iw[o + 1:o + 1 + p], iw[o + 1 + p:]
    sumsq = torch.empty(p, dtype=torch.float32, device=dev)
    done = state["guf_done"]
    inter = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
    y = torch.empty((p, KD), dtype=torch.bfloat16, device=dev)
    out = torch.empty((m, KD), dtype=torch.bfloat16, device=dev)
    need = 256 * ks1 // _warps(ks1)  # gate/up CTA tiles per unit
    ls = int(local_start)
    smem = _gemm_smem(g, ks1, st, 1) + EARLY_SMEM + _warps(ks1) * 48 * 4 + GUF_RMAX * 20 * 4  # as _guf (p > 8: the up-front item slots)
    grid = min(max_units * need, sms * max(1, _gq_occ(_gq_twin(_GQ_GU_TW, _gq_gu_src(), smem), smem, 32 * _warps(ks1))))
    _GQ["arm"] = "gu"
    _launch(_PMD_PRE, (grid, 1, 1), (32 * _warps(ks1), 1, 1),
            [state["w13"], state["s13"], state["gs13"], x, units, nunits, stok, inter, y, sumsq, state["nw1"], done, need, ids, p, ls, None, pos], smem, pdl=False)
    assert _GQ["arm"] is None, "GUF-C16: the gate/up launch did not reach _kernel"
    nc = 128 * ks2 // _warps(ks2)
    _GQ["arm"] = "dn2l" if M_GQ & 64 else "dn2" if M_GQ & 32 else "dn1" if M_GQ & 16 else "dn"  # coherent down only; unsafe bit 8 removed                                                     
    _launch(_DNPM16_D16, ((max_units + 6) * nc, 1, 1), (32 * _warps(ks2), 1, 1),  # as the c16 down: one CTA per possible item + the split tail's 6 units
            [state["w2n8"], state["s2"], state["gs2"], inter, units, nunits, stok, inter, y, sumsq, state["nw1"], done, need, None, p, ls, None, pos],
            _gemm_smem(g, ks2, st, 2), pdl=True)
    assert _GQ["arm"] is None, "GUF-C16: the down launch did not reach _kernel"
    _launch("moe_final<true>", (m, 4, 1), (256, 1, 1), [y, pos, topk_weights.contiguous(), sumsq, state["nw1"], out, done, max_units], pdl=True)
    return out


_gq_prev_launch = _launch


def _launch(name, grid, block, args, smem=0, pdl=False):  # split bit 4: the base path's c16 down at m = 8 on its GUF twin
    if not (M_GQ & 4 and _GQ["m"] == 8 and name == _DNPM16_D16 and _GQ["arm"] is None):
        return _gq_prev_launch(name, grid, block, args, smem, pdl)
    _GQ["arm"] = "dn"
    _gq_prev_launch(name, grid, block, args, smem, pdl)
    assert _GQ["arm"] is None, "GUF-C16 split: the base down launch did not reach _kernel"


_gq_prev_guf = _guf


def _guf(x, topk_ids, topk_weights, local_start, state):
    if M_GQ & 113 and x.shape[0] == 8:
        return _gq(x, topk_ids, topk_weights, local_start, state)
    return _gq_prev_guf(x, topk_ids, topk_weights, local_start, state)


_gq_prev_kernel_fn = kernel_fn


def kernel_fn(data, state):
    if not (M_GQ & 113 and data["hidden_states"].shape[0] == 8):
        _GQ["m"] = data["hidden_states"].shape[0]
        try:
            return _gq_prev_kernel_fn(data, state)
        finally:
            _GQ["m"], _GQ["arm"] = 0, None
    g = globals()
    old = g["GUF_MAX_M"]
    g["GUF_MAX_M"] = 8  # the base kernel_fn sends m = 8 to _guf (-> _gq); _d8dn(8) stays True
    try:
        return _gq_prev_kernel_fn(data, state)
    finally:
        g["GUF_MAX_M"] = old
        _GQ["arm"] = None


# ---- claude-farmall-h-moe stack 3: compile options / function attributes of the measured keeps (muse/LEDGER.md, exp FARMALL-MOE-*); no numerics change
KOPT = {"moe_gemmchdohpa<2, 2, 4, 2, true, true, 4, false, 0, true>$": ["--maxrregcount=176"], "moe_gemmcq<1, 2, 4, 2, true, true, 4, true, 0, false, 1, 0, 0, 1>$": ["--ptxas-options=--register-usage-level=6"], "moe_gemmchdohpa3<2, 2, 4, 2, true, true, 4, true, 0, true>$": ["--maxrregcount=188"], "moe_final<false>$": ["--ptxas-options=--minnctapersm=1"], "moe_prep2$": ["--ptxas-options=--minnctapersm=1"], "moe_gwsssq<4, true, 2, 1, true, true, true, 7, true, 0, true, 1>$": ["--maxrregcount=112"], "moe_gwu4vznext1<4, true, 2, 1, true, true, true, true, 7, true>$": ["--ptxas-options=--register-usage-level=10"]}
KATTR = {}


# >>> claude-projtab-h 11-05 DGC (SLDG-V32 port, layer #13231): cap the v32 main-down (moe_gwp4) grid at M_DGC32 CTAs (grid stride over the real
# items, so exact): the K-split tail moe_gws launches once every down CTA has dispatched, and the ~2,400 empty CTAs of the 3,072 grid hold it
# behind the gate/up's end. Host-side only.
M_DGC32 = 1056
_DGC_N = [0]
_dgc_prev_launch = _launch


def _launch(name, grid, block, args, smem=0, pdl=False):
    if M_DGC32 and name.startswith("moe_gwp4") and grid[0] > M_DGC32:
        grid = (M_DGC32,) + tuple(grid[1:])
        _DGC_N[0] += 1
    return _dgc_prev_launch(name, grid, block, args, smem, pdl)
# <<< claude-projtab-h DGC


# >>> claude-projtab-h 11-05 SL (SLDG-V32 port, layer #13231): the tc-32 (v32) head order keeps the zig-zag over all but the 4 smallest experts and puts
# those 4 last, so the K-split tail (the last M_KSL = 4 units) runs NG 1 bodies. Order only, exact.
_SL_OLD = "if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;"
_SL_NEW = "if (r < n) { const int m_ = n - 4; pr = r >= m_ ? r : (r < (m_ + 1) / 2 ? 2 * r : 2 * (m_ - 1 - r) + 1); }  // claude-projtab-h SL"
_sl_prev_head_src = _hvu_head_src


def _hvu_head_src(lperm: bool) -> str:
    s = _sl_prev_head_src(lperm)
    a = s.rindex("__global__", 0, s.index("moe_head5lv(" if lperm else "moe_head5v("))
    i = s.index("{", s.index(") {", a))
    d, j = 0, i
    while True:
        d += (s[j] == "{") - (s[j] == "}")
        if d == 0:
            break
        j += 1
    f = s[a:j + 1]
    assert f.count(_SL_OLD) == 1, ("SL anchor", f.count(_SL_OLD))
    return s[:a] + f.replace(_SL_OLD, _SL_NEW) + s[j + 1:]
# <<< claude-projtab-h SL


# ---- claude-moetab-h FINPAR (okc/muse_moe_w4a16/claude_moetab/finpar/mk_finpar2.py + mk_finpar_mod.py): the small finals'
# post-wait loads in one L2 trip (all y + sumsq issued before the sumsq-dependent rsqrt); only _SRC_FP / _SRC_D1 change
_FINPAR_ANCHOR = '__device__ __forceinline__ void griddep_launch()'
_FINPAR_HELP = '\n// claude-moetab-h FINPAR: issue-order pins for the small finals (volatile PTX keeps the order ptxas re-lays in C)\n__device__ __forceinline__ uint2 fin_ldy(const u16* p, bool on) {  // predicated .cg y load: 0 when the slot is not local\n  uint2 r; r.x = 0u; r.y = 0u;\n  asm volatile("{ .reg .pred q; setp.ne.b32 q, %2, 0; @q ld.global.cg.v2.u32 {%0, %1}, [%3]; }" : "+r"(r.x), "+r"(r.y) : "r"((int)on), "l"(p));\n  return r;\n}\n__device__ __forceinline__ float fin_lds(const float* p, bool on) {  // predicated .cg sumsq load\n  float r = 0.f;\n  asm volatile("{ .reg .pred q; setp.ne.b32 q, %1, 0; @q ld.global.cg.f32 %0, [%2]; }" : "+f"(r) : "r"((int)on), "l"(p));\n  return r;\n}\n// sq + (+-0): bit-identical (sumsq >= +0; +0 + -0 = +0), but a true dependency on every y load, so ptxas issues them all before the\n// sumsq-dependent rsqrt instead of batching some behind it (E2B claude_moetab_finpar3)\n__device__ __forceinline__ float fin_dep(float sq, const uint2 (&y)[8]) {\n  u32 d = 0u;\n#pragma unroll\n  for (int s = 0; s < 8; ++s) d |= y[s].x | y[s].y;\n  return sq + __int_as_float(d & 0x80000000u) * 0.0f;\n}\n'
_FINPAR_FP = [('    griddep_wait();\n    if (lane < 8 && slot_pos >= 0) slot_r = slot_tw * rsqrtf(__ldcg(sumsq + slot_pos) * (1.0f / KD) + 1e-8f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      ps[s] = __shfl_sync(0xffffffffu, slot_pos, s);\n      r[s] = __shfl_sync(0xffffffffu, slot_r, s);\n    }\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      y[s].x = 0u; y[s].y = 0u;\n      if (ps[s] >= 0) y[s] = __ldcg((const uint2*)(Y + (size_t)ps[s] * KD + col));\n    }\n', '#pragma unroll\n    for (int s = 0; s < 8; ++s) ps[s] = __shfl_sync(0xffffffffu, slot_pos, s);  // claude-moetab-h FINPAR: rows known before the wait\n    griddep_wait();\n#pragma unroll\n    for (int s = 0; s < 8; ++s) y[s] = fin_ldy(Y + (size_t)max(ps[s], 0) * KD + col, ps[s] >= 0);  // FINPAR: all y loads, then sumsq: one trip\n    const float sq = fin_dep(fin_lds(sumsq + max(slot_pos, 0), lane < 8 && slot_pos >= 0), y);\n    if (lane < 8 && slot_pos >= 0) slot_r = slot_tw * rsqrtf(sq * (1.0f / KD) + 1e-8f);\n#pragma unroll\n    for (int s = 0; s < 8; ++s) r[s] = __shfl_sync(0xffffffffu, slot_r, s);\n')]
_FINPAR_D1 = [("    griddep_wait();\n    if (lane < 8 && (ALL || slot_pos >= 0)) {\n      const int q = max(slot_pos, 0);\n      slot_r = slot_tw * rsqrtf(__ldcg(sumsq + q) * (1.0f / KD) + 1e-8f);\n    }\n  }\n  if (ALL) {  // ALL: the 8 slots' loads are independent (rows clamped to 0, results selected), so they overlap\n    int ps[8];\n    float r[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) ps[s] = __shfl_sync(0xffffffffu, slot_pos, s);\n    uint2 y[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = max(ps[s], 0);\n      r[s] = __shfl_sync(0xffffffffu, slot_r, s);\n      y[s] = PF ? __ldcg((const uint2*)(Y + (size_t)q * KD + col)) : *(const uint2*)(Y + (size_t)q * KD + col);\n    }\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      if (ps[s] >= 0) {\n        acc.x += bf2f((u16)(y[s].x & 0xFFFF)) * w.x * r[s]; acc.y += bf2f((u16)(y[s].x >> 16)) * w.y * r[s];\n        acc.z += bf2f((u16)(y[s].y & 0xFFFF)) * w.z * r[s]; acc.w += bf2f((u16)(y[s].y >> 16)) * w.w * r[s];\n      }\n    }\n  } else\n", "  }\n  if (ALL) {  // ALL: the 8 slots' loads are independent (rows clamped to 0, results selected), so they overlap\n    int ps[8];\n    float r[8];\n#pragma unroll\n    for (int s = 0; s < 8; ++s) ps[s] = __shfl_sync(0xffffffffu, slot_pos, s);\n    uint2 y[8];\n    if constexpr (PF) {  // claude-moetab-h FINPAR: after the wait every y load, then sumsq (one trip, not two); same math\n      griddep_wait();\n#pragma unroll\n      for (int s = 0; s < 8; ++s) y[s] = fin_ldy(Y + (size_t)max(ps[s], 0) * KD + col, true);\n      const float sq = fin_dep(fin_lds(sumsq + max(slot_pos, 0), lane < 8), y);\n      if (lane < 8) slot_r = slot_tw * rsqrtf(sq * (1.0f / KD) + 1e-8f);\n#pragma unroll\n      for (int s = 0; s < 8; ++s) r[s] = __shfl_sync(0xffffffffu, slot_r, s);\n    } else {\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {\n      const int q = max(ps[s], 0);\n      r[s] = __shfl_sync(0xffffffffu, slot_r, s);\n      y[s] = *(const uint2*)(Y + (size_t)q * KD + col);\n    }\n    }\n#pragma unroll\n    for (int s = 0; s < 8; ++s) {  // claude-moetab-h FINPAR: selects, not branches (same sums, bit-identical): no y load sinks into a branch\n      const bool ok = ps[s] >= 0;\n      const float ax = acc.x + bf2f((u16)(y[s].x & 0xFFFF)) * w.x * r[s], ay = acc.y + bf2f((u16)(y[s].x >> 16)) * w.y * r[s];\n      const float az = acc.z + bf2f((u16)(y[s].y & 0xFFFF)) * w.z * r[s], aw = acc.w + bf2f((u16)(y[s].y >> 16)) * w.w * r[s];\n      acc.x = ok ? ax : acc.x; acc.y = ok ? ay : acc.y; acc.z = ok ? az : acc.z; acc.w = ok ? aw : acc.w;\n    }\n  } else\n"), ('    float slot_tw = 0.f;\n    if (lane < 8) {\n      slot_pos = __ldcg(pos + t * 8 + lane);', '    if (lane < 8) {\n      slot_pos = __ldcg(pos + t * 8 + lane);'), ('  int slot_pos = -1;\n  float slot_r = 0.f;\n  if constexpr (!PF) {', '  int slot_pos = -1;\n  float slot_r = 0.f;\n  float slot_tw = 0.f;  // claude-moetab-h FINPAR: hoisted so the post-wait sumsq read sits after the y loads\n  if constexpr (!PF) {')]


def _finpar(s, pairs):
    i = s.index(_FINPAR_ANCHOR)
    j = s.index("\n", i) + 1
    s = s[:j] + _FINPAR_HELP + s[j:]
    for old, new in pairs:
        assert s.count(old) == 1, ("FINPAR anchor", old[:60])
        s = s.replace(old, new)
    return s


_SRC_FP = _finpar(_SRC_FP, _FINPAR_FP)
_SRC_D1 = _finpar(_SRC_D1, _FINPAR_D1)


# ---- claude-moetab-h PRED32 (on FINPAR 2d2353e1): the d32 final (17-32 tokens) on moe_fpfp<2> (FPF-PRED + FINPAR's one-trip loads), as
# FPF-C16 / PRED16 already route 2-16 tokens; same args, same math as moe_final<true> per local slot (PRED skips non-local slots' loads)
_pred32_prev_launch = _launch


def _launch(name: str, grid, block, args, smem: int = 0, pdl: bool = False) -> None:
    if name == "moe_final<true>" and tuple(grid)[1:] == (4, 1) and 17 <= int(grid[0]) <= 32:
        name = "moe_fpfp<2>"
    return _pred32_prev_launch(name, grid, block, args, smem, pdl)


# ---- claude-moetab-h HEADPT (okc/muse_moe_w4a16/claude_moetab/headpt/mk_headpt.py): the v16 / v32 head's expert table by 32 warps
# in parallel (bit-identical tables) + HEAD-HOIST's perm-leg load order; only moe_headl / moe_head5lv's compiled source changes
_HPT_OLD = {'moe_headl': "  if (tid < 32) {  // one warp: order experts by count (largest first), offsets, unit table\n    const unsigned F = 0xffffffffu;\n    const int c = cnt[tid];\n    int r = 0;\n#pragma unroll 8\n    for (int j = 0; j < 32; ++j) {\n      const int cj = __shfl_sync(F, c, j);\n      r += cj > c || (cj == c && j < tid);\n    }\n    int inc = c;  // positions: experts in index order\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }\n    off[tid] = inc - c;\n    int pr = r;\n    if (tc == 32) {  // box1 zz: zig-zag over the non-empty experts (largest, smallest, 2nd largest, ...)\n      const int n = __popc(__ballot_sync(F, c > 0));\n      if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;\n    }\n    order[pr] = tid;\n    __syncwarp();\n    const int e = order[tid];  // expert at rank tid\n    const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);\n    const int nu = (ce + tc - 1) / tc;\n    int ub = nu;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }\n    if (tid == 31) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units\n    int u = ub - nu;\n    for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }\n  }\n  __syncthreads();\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) {\n    const int p = tid + 1024 * k;\n    if (p < npairs) {\n      int q = -1;\n      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }\n      pos[p] = q;\n    }\n  }\n}\n", 'moe_head5lv': "  if (tid < 32) {  // one warp: order experts by count (largest first), offsets, unit table\n    const unsigned F = 0xffffffffu;\n    const int c = cnt[tid];\n    int r = 0;\n#pragma unroll 8\n    for (int j = 0; j < 32; ++j) {\n      const int cj = __shfl_sync(F, c, j);\n      r += cj > c || (cj == c && j < tid);\n    }\n    int inc = c;  // positions: experts in index order\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }\n    off[tid] = inc - c;\n    int pr = r;\n    if (tc == 32) {  // box1 zz: zig-zag over the non-empty experts (largest, smallest, 2nd largest, ...)\n      const int n = __popc(__ballot_sync(F, c > 0));\n      if (r < n) { const int m_ = n - 4; pr = r >= m_ ? r : (r < (m_ + 1) / 2 ? 2 * r : 2 * (m_ - 1 - r) + 1); }  // claude-projtab-h SL\n    }\n    order[pr] = tid;\n    __syncwarp();\n    const int e = order[tid];  // expert at rank tid\n    const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);\n    const int nu = (ce + tc - 1) / tc;\n    int ub = nu;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }\n    if (tid == 31) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units\n    int u = ub - nu;\n    const int u0 = u, nt = __shfl_sync(F, ub, 31), lim = min(ub, pmode ? nt - ksl : 0);  // moe-mech DN-MP v5: pairs stay inside the run and [0, nmain)\n    for (int s = 0; s < ce; s += tc, ++u) {\n      units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s);\n      const int o = (u ^ u0) & 1;  // offset parity: even = a pair head, odd = a rider, when the pair's head index + 1 < lim\n      role[u] = u - o + 1 < lim ? 1 + o : 0;\n    }\n    {  // ft-moe-confirm N1 HEAD-VU: the gate/up's MULTIPAIR item list (even run offsets head a pair with the next unit)\n      const int ni = (nu + 1) >> 1;\n      int ib = ni;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ib, d); if (tid >= d) ib += v; }\n      for (int k = 0; k < ni; ++k) vul[1 + ib - ni + k] = (u0 + 2 * k) | (2 * k + 1 < nu ? 1 << 16 : 0);\n      if (tid == 31) vul[0] = ib;\n    }\n  }\n  __syncthreads();\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) {\n    const int p = tid + 1024 * k;\n    if (p < npairs) {\n      int q = -1;\n      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }\n      pos[p] = q;\n    }\n  }\n}\n"}
_HPT_NEW = {'moe_headl': "  {  // claude-moetab-h HEADPT phase 1: warp w = expert w (same rank / offset / zig-zag formulas as warp 0's serial form)\n    const unsigned F = 0xffffffffu;\n    const int w = tid >> 5, ln = tid & 31;\n    const int cl = cnt[ln], cw = cnt[w];\n    const int r = __popc(__ballot_sync(F, cl > cw || (cl == cw && ln < w)));\n    const int inc = (int)__reduce_add_sync(F, ln <= w ? (unsigned)cl : 0u);\n    int pr = r;\n    if (tc == 32) {\n      const int n = __popc(__ballot_sync(F, cl > 0));\n      if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;\n    }\n    if (ln == 0) { off[w] = inc - cw; order[pr] = w; }\n  }\n  __syncthreads();\n  {  // HEADPT phase 2: warp k = rank position k (its expert's units), lane j = rank position j (the units prefix)\n    const unsigned F = 0xffffffffu;\n    const int w = tid >> 5, ln = tid & 31;\n    const int el = order[ln], ew = order[w];\n    const int cel = cnt[el], cew = cnt[ew];\n    const int nul = (cel + tc - 1) / tc, nuw = (cew + tc - 1) / tc;\n    const int ub = (int)__reduce_add_sync(F, ln <= w ? (unsigned)nul : 0u);\n    if (w == 31 && ln == 0) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units\n    const int u0 = ub - nuw, oe = off[ew];\n    for (int i = ln; i < nuw; i += 32) { const int u = u0 + i, s = i * tc; units[3 * u] = ew; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, cew - s); }\n  }\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) {\n    const int p = tid + 1024 * k;\n    if (p < npairs) {\n      int q = -1;\n      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }\n      pos[p] = q;\n    }\n  }\n}\n", 'moe_head5lv': "  {  // claude-moetab-h HEADPT phase 1: warp w = expert w (same rank / offset / zig-zag formulas as warp 0's serial form)\n    const unsigned F = 0xffffffffu;\n    const int w = tid >> 5, ln = tid & 31;\n    const int cl = cnt[ln], cw = cnt[w];\n    const int r = __popc(__ballot_sync(F, cl > cw || (cl == cw && ln < w)));\n    const int inc = (int)__reduce_add_sync(F, ln <= w ? (unsigned)cl : 0u);\n    int pr = r;\n    if (tc == 32) {\n      const int n = __popc(__ballot_sync(F, cl > 0));\n      if (r < n) { const int m_ = n - 4; pr = r >= m_ ? r : (r < (m_ + 1) / 2 ? 2 * r : 2 * (m_ - 1 - r) + 1); }  // claude-projtab-h SL\n    }\n    if (ln == 0) { off[w] = inc - cw; order[pr] = w; }\n  }\n  __syncthreads();\n  {  // HEADPT phase 2: warp k = rank position k (its expert's units), lane j = rank position j (the units prefix)\n    const unsigned F = 0xffffffffu;\n    const int w = tid >> 5, ln = tid & 31;\n    const int el = order[ln], ew = order[w];\n    const int cel = cnt[el], cew = cnt[ew];\n    const int nul = (cel + tc - 1) / tc, nuw = (cew + tc - 1) / tc;\n    const int ub = (int)__reduce_add_sync(F, ln <= w ? (unsigned)nul : 0u);\n    if (w == 31 && ln == 0) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units\n    const int u0 = ub - nuw, oe = off[ew];\n    const int nt = (int)__reduce_add_sync(F, (unsigned)nul), lim = min(ub, pmode ? nt - ksl : 0);  // moe-mech DN-MP v5 roles\n    for (int i = ln; i < nuw; i += 32) {\n      const int u = u0 + i, s = i * tc;\n      units[3 * u] = ew; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, cew - s);\n      const int o = (u ^ u0) & 1;\n      role[u] = u - o + 1 < lim ? 1 + o : 0;\n    }\n    const int nil = (nul + 1) >> 1, niw = (nuw + 1) >> 1;  // ft-moe-confirm N1 HEAD-VU pair list\n    const int ib = (int)__reduce_add_sync(F, ln <= w ? (unsigned)nil : 0u);\n    for (int q = ln; q < niw; q += 32) vul[1 + ib - niw + q] = (u0 + 2 * q) | (2 * q + 1 < nuw ? 1 << 16 : 0);\n    if (w == 31 && ln == 0) vul[0] = ib;\n  }\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) {\n    const int p = tid + 1024 * k;\n    if (p < npairs) {\n      int q = -1;\n      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }\n      pos[p] = q;\n    }\n  }\n}\n"}
_HPT_HOIST = ("  if (blockIdx.x > 0) {  // moe-mech FHEAD: moe_xperm's permutation on CTAs 1.. (1024 threads each)\n  const int lsl = lstart_ptr ? *lstart_ptr : lstart0;  // fresh-moe LOCAL-PERM: a token with no local expert is never read from Xp\n  for (int i = 4 * ((blockIdx.x - 1) * 1024 + threadIdx.x); i < nxp; i += 4 * (gridDim.x - 1) * 1024) {  // 16 B per thread\n      const int4 ka = *(const int4*)(ids + 8 * (i >> 11)), kb = *(const int4*)(ids + 8 * (i >> 11) + 4);  // its token's 8 ids (KD / 2 = 2,048 u32 a token)\n      if (((unsigned)(ka.x - lsl) >= 32u) & ((unsigned)(ka.y - lsl) >= 32u) & ((unsigned)(ka.z - lsl) >= 32u) & ((unsigned)(ka.w - lsl) >= 32u)\n          & ((unsigned)(kb.x - lsl) >= 32u) & ((unsigned)(kb.y - lsl) >= 32u) & ((unsigned)(kb.z - lsl) >= 32u) & ((unsigned)(kb.w - lsl) >= 32u))\n        continue;\n      const uint4 v = *(const uint4*)(X + i);\n", "  if (blockIdx.x > 0) {  // moe-mech FHEAD: moe_xperm's permutation on CTAs 1.. (1024 threads each)\n  const int lsl = lstart_ptr ? *lstart_ptr : lstart0;  // fresh-moe LOCAL-PERM: a token with no local expert is never read from Xp\n  for (int i = 4 * ((blockIdx.x - 1) * 1024 + threadIdx.x); i < nxp; i += 4 * (gridDim.x - 1) * 1024) {  // 16 B per thread\n      const uint4 v = *(const uint4*)(X + i);  // claude-moetab-h HEAD-HOIST: x issued with the ids\n      const int4 ka = *(const int4*)(ids + 8 * (i >> 11)), kb = *(const int4*)(ids + 8 * (i >> 11) + 4);  // its token's 8 ids (KD / 2 = 2,048 u32 a token)\n      if (((unsigned)(ka.x - lsl) >= 32u) & ((unsigned)(ka.y - lsl) >= 32u) & ((unsigned)(ka.z - lsl) >= 32u) & ((unsigned)(ka.w - lsl) >= 32u)\n          & ((unsigned)(kb.x - lsl) >= 32u) & ((unsigned)(kb.y - lsl) >= 32u) & ((unsigned)(kb.z - lsl) >= 32u) & ((unsigned)(kb.w - lsl) >= 32u))\n        continue;\n")
_hpt_prev_kcompile = _kcompile


def _kcompile(source, name, *args, **kwargs):
    if name in _HPT_OLD:
        assert source.count(_HPT_OLD[name]) == 1, ("HEADPT block", name)
        source = source.replace(_HPT_OLD[name], _HPT_NEW[name])
        if _HPT_HOIST is not None:
            assert source.count(_HPT_HOIST[0]) == 1, ("HEADPT hoist anchor", name)
            source = source.replace(_HPT_HOIST[0], _HPT_HOIST[1])
    return _hpt_prev_kcompile(source, name, *args, **kwargs)

_PREPPT_OLD_FUNCTION = "__global__ void __launch_bounds__(1024) moe_prep2(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc,\n    int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,\n    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl) {\n  __shared__ int cnt[32], off[32], order[32];\n  const int tid = threadIdx.x;\n  if (early) griddep_launch();  // the gate/up grid may become resident now: before its griddep_wait it reads only\n                                // topk_ids, x and weights (early first items), the tables after it\n  int id_[PREP2_PP], rk_[PREP2_PP];  // box1 mk_prep2: this thread's pairs, loaded once, ranks kept in registers\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) { const int p = tid + 1024 * k; id_[k] = p < npairs ? ids[p] : 0; }  // all loads in flight\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = tid; i < ndone; i += 1024) done[i] = 0;\n  for (int i = tid; i < npairs; i += 1024) sumsq[i] = 0.f;\n  __syncthreads();\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) {\n    const int p = tid + 1024 * k, e = id_[k] - lstart;\n    rk_[k] = p < npairs && e >= 0 && e < 32 ? atomicAdd(&cnt[e], 1) : -1;  // rank inside its expert\n  }\n  __syncthreads();\n  if (tid < 32) {  // one warp: order experts by count (largest first), offsets, unit table\n    const unsigned F = 0xffffffffu;\n    const int c = cnt[tid];\n    int r = 0;\n#pragma unroll 8\n    for (int j = 0; j < 32; ++j) {\n      const int cj = __shfl_sync(F, c, j);\n      r += cj > c || (cj == c && j < tid);\n    }\n    int inc = c;  // positions: experts in index order\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, inc, d); if (tid >= d) inc += v; }\n    off[tid] = inc - c;\n    int pr = r;\n    if (tc == 32) {  // box1 zz: zig-zag over the non-empty experts (largest, smallest, 2nd largest, ...)\n      const int n = __popc(__ballot_sync(F, c > 0));\n      if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;\n    }\n    order[pr] = tid;\n    __syncwarp();\n    const int e = order[tid];  // expert at rank tid\n    const int ce = __shfl_sync(F, c, e), oe = __shfl_sync(F, inc - c, e);\n    const int nu = (ce + tc - 1) / tc;\n    int ub = nu;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(F, ub, d); if (tid >= d) ub += v; }\n    if (tid == 31) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units\n    int u = ub - nu;\n    for (int s = 0; s < ce; s += tc, ++u) { units[3 * u] = e; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, ce - s); }\n  }\n  __syncthreads();\n  if (!early) griddep_wait();  // launched (PDL) after moe_xperm (65+ tokens): complete only after it; else a no-op\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) {\n    const int p = tid + 1024 * k;\n    if (p < npairs) {\n      int q = -1;\n      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }\n      pos[p] = q;\n    }\n  }\n}\n"
_PREPPT_NEW_FUNCTION = "__global__ void __launch_bounds__(1024) moe_prep2pt(const int* __restrict__ ids, int npairs, int lstart0,\n    const int* __restrict__ lstart_ptr, int tc,\n    int* __restrict__ units, int* __restrict__ nunits, int* __restrict__ stok, int* __restrict__ pos,\n    float* __restrict__ sumsq, int* __restrict__ done, int ndone, int early, int* __restrict__ nmain, int ksl) {\n  __shared__ int cnt[32], off[32], order[32];\n  const int tid = threadIdx.x;\n  if (early) griddep_launch();  // the gate/up grid may become resident now: before its griddep_wait it reads only\n                                // topk_ids, x and weights (early first items), the tables after it\n  int id_[PREP2_PP], rk_[PREP2_PP];  // box1 mk_prep2: this thread's pairs, loaded once, ranks kept in registers\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) { const int p = tid + 1024 * k; id_[k] = p < npairs ? ids[p] : 0; }  // all loads in flight\n  const int lstart = lstart_ptr ? *lstart_ptr : lstart0;\n  if (tid < 32) cnt[tid] = 0;\n  for (int i = tid; i < ndone; i += 1024) done[i] = 0;\n  for (int i = tid; i < npairs; i += 1024) sumsq[i] = 0.f;\n  __syncthreads();\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) {\n    const int p = tid + 1024 * k, e = id_[k] - lstart;\n    rk_[k] = p < npairs && e >= 0 && e < 32 ? atomicAdd(&cnt[e], 1) : -1;  // rank inside its expert\n  }\n  __syncthreads();\n  {  // codex-astra-moefinal-h PREPPT (HEADPT donor) phase 1: warp w = expert w (same rank / offset / zig-zag formulas as warp 0's serial form)\n    const unsigned F = 0xffffffffu;\n    const int w = tid >> 5, ln = tid & 31;\n    const int cl = cnt[ln], cw = cnt[w];\n    const int r = __popc(__ballot_sync(F, cl > cw || (cl == cw && ln < w)));\n    const int inc = (int)__reduce_add_sync(F, ln <= w ? (unsigned)cl : 0u);\n    int pr = r;\n    if (tc == 32) {\n      const int n = __popc(__ballot_sync(F, cl > 0));\n      if (r < n) pr = r < (n + 1) / 2 ? 2 * r : 2 * (n - 1 - r) + 1;\n    }\n    if (ln == 0) { off[w] = inc - cw; order[pr] = w; }\n  }\n  __syncthreads();\n  {  // HEADPT phase 2: warp k = rank position k (its expert's units), lane j = rank position j (the units prefix)\n    const unsigned F = 0xffffffffu;\n    const int w = tid >> 5, ln = tid & 31;\n    const int el = order[ln], ew = order[w];\n    const int cel = cnt[el], cew = cnt[ew];\n    const int nul = (cel + tc - 1) / tc, nuw = (cew + tc - 1) / tc;\n    const int ub = (int)__reduce_add_sync(F, ln <= w ? (unsigned)nul : 0u);\n    if (w == 31 && ln == 0) { nunits[0] = ub; if (nmain) nmain[0] = max(ub - ksl, 0); }  // lab ksp2k: moe_gw's units\n    const int u0 = ub - nuw, oe = off[ew];\n    for (int i = ln; i < nuw; i += 32) { const int u = u0 + i, s = i * tc; units[3 * u] = ew; units[3 * u + 1] = oe + s; units[3 * u + 2] = min(tc, cew - s); }\n  }\n  if (!early) griddep_wait();  // launched (PDL) after moe_xperm (65+ tokens): complete only after it; else a no-op\n#pragma unroll\n  for (int k = 0; k < PREP2_PP; ++k) {\n    const int p = tid + 1024 * k;\n    if (p < npairs) {\n      int q = -1;\n      if (rk_[k] >= 0) { q = off[id_[k] - lstart] + rk_[k]; stok[q] = p >> 3; }\n      pos[p] = q;\n    }\n  }\n}\n"

# PREPPT: parallel integer expert tables, adapted from HEADPT's moe_headl.
# The original final CTA barrier moves between rank/offset and unit writes.
# pos/stok read only off[], published by that barrier; all global outputs
# complete before this kernel exits. Every current-call load/PDL edge remains.
M_PREPPT = 1
_PREPPT_CACHE = {}
_PREPPT_HITS = [0, 0]
_preppt_prev_kernel = _kernel

def _preppt_source(source):
    assert source.count(_PREPPT_OLD_FUNCTION) == 1, "PREPPT exact function drift"
    return source.replace(_PREPPT_OLD_FUNCTION, _PREPPT_NEW_FUNCTION, 1)

def _kernel(name, smem=0):
    original = _preppt_prev_kernel(name, smem)
    if name != "moe_prep2":
        return original
    arm = int(M_PREPPT)
    assert arm in (0, 1)
    _PREPPT_HITS[arm] += 1
    if not arm:
        return original
    key = (id(original), smem)
    if key not in _PREPPT_CACHE:
        _, source, actual, args, kwargs = _HPA_COMPILED[id(original)]
        assert actual == "moe_prep2"
        source = _preppt_source(source)
        # Reuse the ACTUAL original compile arguments, including its tickets.
        twin = torch.cuda._compile_kernel(source, "moe_prep2pt", *args, **kwargs)
        if smem >= 48 * 1024:
            twin.set_shared_memory_config(smem)
        for prefix, attrs in KATTR.items():
            if _kmatch(prefix, actual):
                for attribute, value in attrs:
                    assert torch.cuda._utils._get_gpu_runtime_library().cuFuncSetAttribute(twin.func, attribute, value) == 0
        _PREPPT_CACHE[key] = twin
    return _PREPPT_CACHE[key]


# >>> claude-portmoe-h GDW-LAST (MoE tab port of claude-layerstack5c-h's layer GDW-LAST, exp #14428 / Modal #6637; ft-layer-swd mk_gdwl.py 10-31;
# generated by okc/muse_moe_w4a16/claude_portmoe/mk_gdwl.py, do not edit): the d1 down (moe_gemmcp0, the CB PLD route; no other kernel compiles
# from that source) runs its LAST unit's items on griddepcontrol.wait (the whole gate/up grid complete and visible) instead of polling done[u];
# earlier units keep their counters. Same math, same order; only the wait changes (sumsq's FP32 atomicAdd order may differ, #8189 / #8198).
L_GDWL = 2  # 0 = HEADPTH's d1 down; 1 = edited source, switch off (re-lay control); 2 = the last unit waits on the grid; 3 = every unit does
_GDWL_DN = "moe_gemmcp0<" + _CB_DN[len("moe_gemm<"):]
_GDWL_N = [0]
_GDWL_EDITS = (('    const int total = (GUF ? __ldcg(nunits) : nunits[0]) * NC;\n    int xpe = -1;  // box3 XPF16: expert whose first weight stages the previous item issued for this one\n', '    const int total = (GUF ? __ldcg(nunits) : nunits[0]) * NC;\n    const int gwl_from = ((need >> 20) & 1) ? (((need >> 22) & 1) ? 0 : total / NC - 1) : 0x7FFFFFFF;  // GDW-LAST: first unit on the grid wait (bit 20 on, bit 22 all)\n    const int needv = need & 0xFFFFF;\n    int xpe = -1;  // box3 XPF16: expert whose first weight stages the previous item issued for this one\n'), ('smem_raw, done, need, first ? pre : make_int4(-1, 0, 0, 0), nullptr, xpe, nullptr, nxe, nx % NC);', 'smem_raw, done, item / NC >= gwl_from ? (needv | (1 << 21)) : needv, first ? pre : make_int4(-1, 0, 0, 0), nullptr, xpe, nullptr, nxe, nx % NC);'), ("    if (done) {  // wait until this unit's gate/up items are all written (need = gate/up items per unit)\n", '    if (done && !(need & (1 << 21))) {  // GDW-LAST: every unit but the flagged ones polls its done[u] (need = gate/up items per unit)\n'), ('    } else if (pdl_wait) griddep_wait();\n#pragma unroll\n    for (int s = 0; s < ST - 1; ++s) load_x(s, s);\n', '    } else if (pdl_wait || (need & (1 << 21))) griddep_wait();  // GDW-LAST: a flagged unit waits for the whole gate/up grid (complete and visible)\n#pragma unroll\n    for (int s = 0; s < ST - 1; ++s) load_x(s, s);\n'))
_gdwl_prev_cb_src = _cb_src


def _cb_src(prefix: str) -> str:
    s = _gdwl_prev_cb_src(prefix)
    if not L_GDWL or prefix != "moe_gemmcp0":
        return s
    assert "GDW-LAST" not in s, "GDW-LAST: already applied"
    for old, new in _GDWL_EDITS:
        assert s.count(old) == 1, ("GDW-LAST anchor", s.count(old), old[:70])
        s = s.replace(old, new)
    return s


_gdwl_prev_launch = _cb_prev_launch  # CB's _launch hands the routed d1 down (need at 16 in the PLINE2 order) to this name at call time


def _gdwl_launch(name, grid, block, args, smem=0, pdl=False):
    if L_GDWL >= 2 and name == _GDWL_DN and pdl and USE_PDL:  # griddep_wait needs the PDL launch (its primary: the d1 gate/up)
        a = list(args)
        assert isinstance(a[16], int) and 0 < a[16] < (1 << 20), ("GDW-LAST: need", a[16])
        a[16] |= (1 << 20) | ((1 << 22) if L_GDWL == 3 else 0)
        _GDWL_N[0] += 1
        return _gdwl_prev_launch(name, grid, block, a, smem, pdl)
    return _gdwl_prev_launch(name, grid, block, args, smem, pdl)


_cb_prev_launch = _gdwl_launch
# <<< claude-portmoe-h GDW-LAST


# >>> claude-farm11-h FARM fd1g3c160 = moe_ppgdwl2_e165d7eb.py + M0807 M0848 M0189 (muse/research/Cross/claude-farm11-h_20261105/RESULTS.tsv): compile options exactly as each farm A/B built the variant (production options + the arm's flags); no numerics change
KOPT.pop('moe_final_d1<true, true>$', None)
KOPT['moe_final_d1<true, true>$'] = ['--ptxas-options=--minnctapersm=1']  # M0807
KOPT.pop('moe_gemmcp0<2, 1, 4, 8, true, true, 8, true, 9, false, 0, 2, 0, 0, 1>$', None)
KOPT['moe_gemmcp0<2, 1, 4, 8, true, true, 8, true, 9, false, 0, 2, 0, 0, 1>$'] = ['--ptxas-options=--register-usage-level=10', '--maxrregcount=128']  # M0848
KOPT.pop('moe_gemmcp1<1, 1, 4, 4, true, true, 4, true, 7, false, 0, 0, 0, 1, 1>$', None)
KOPT['moe_gemmcp1<1, 1, 4, 4, true, true, 4, true, 7, false, 0, 0, 0, 1, 1>$'] = ['--maxrregcount=160']  # M0189
# <<< claude-farm11-h FARM
