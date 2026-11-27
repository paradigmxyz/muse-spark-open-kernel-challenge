# okc: problem=muse_prefill_layer
# PFT-1113 v1 = pft1058_v7 + wattn16 on sliding layers: QK^T accumulated in FP16 (official rules of Nov 3), queries folded by the prologue,
#   e4m3 P from one fma.rn.relu.f16x2 + shift + cvt e4m3x2.f16x2 per score pair (subnormals kept); FP32 SAT fallback on big keys. lab/micro/pft1113_build.py
# PFT-1058 v7 = champion pfti24_v1 (b0d315c9fd) + fattnQ16: the full layers' persistent attention kernel accumulates QK^T in FP16 on the tensor core
#   v5: a key-magnitude guard (the gather's max e4m3 byte, reported only from |k| >= 32; the kernel shifts its e4m3 queries by a power of two so the
#   FP16 scores cannot overflow on any legal cache; the scored path's bytes are unchanged and issue no atomics).
#   (wgmma m64n64k32.f16.e4m3.e4m3; allowed by the Nov 3 rules), the prologue folds 8 x the softmax scale into the e4m3 queries (scores in e4m3 code
#   units), and each score pair becomes its e4m3 P code with one fma.rn.relu.f16x2 (the champion's FFMA + cvt pair per score removed). Frame logic,
#   FP32 ones-wgmma row sums, FP32 P.V, stream-K partials, merge and epilogue are the champion's. Built by lab/micro/pft1058_build.py.
# INTEGRATE-23 pfti23_v1 = champion pfti22_v1 (3ed71c7ec8) + PFT-871 v2 (pft871_v2 9fc6814dda: under capture only, the unpooler -> b2r programmatic edge is re-added from port 1 to launch-completion port 2 after b2r launches; device code unchanged; namespace p849_v3_16 renamed p871_v2_16), merged by lab/micro/i23_build.py.
# INTEGRATE-22 pfti22_v1 = champion pfti21_v1 (99083d3b42) + PFT-849 v3 (pft849_v3 753c9ce3a5: boundary-1 b1n, T >= 2048 only, declares pack-0 second gate float4 loads ea1 / eb1 after griddep_wait and selects them for pk == 0; ptxas reschedules one stream load earlier; namespace p827_v3_16 renamed p849_v3_16), merged by lab/micro/i22_build.py.
# INTEGRATE-21 pfti21_v1 = champion pfti19_v1 (0bb2556df1) + PFT-827 v3 (pft827_v3 03ee692e48: boundary-2 b2r issues the pack-0 a / s loads right after griddep_wait, overlapping the f / first-reduction round trip; pf16 namespace renamed p827_v3_16), merged by lab/micro/i21_build.py.
# INTEGRATE-19 pfti19_v1 = champion pfti18_v1 (9bf3a4da3a) + PFT-508 v7 (pft508_v7 0b450f2c7b: N96 small-T MoE (_pf442_small_ext) selected for 512 <= T < 4096 instead of < 2048; shared-ring sliding attention _PF508_SHARED_CU (three 8-position groups, one six-stage K/V ring, per-group masks, nspl 1) at tokens >= 8192; pf2 / pf10 / pf442_small namespace renamed pft464_v1 -> pft508_v7), merged by lab/micro/i19_build.py.
# INTEGRATE-18 pfti18_v1 = champion pfti16_v1 (653e1ac92c) + PFT-464 v1 (pft464_v1 5cb93de283: PFT-442 V5 N96 TS1 class, TWO_MAX 1, one-unit helper SwiGLU, 24/240 register split in _pf442_small_CUDA_SRC, used only for 512 <= T < 2048; pf2 / pf10 namespace renamed pft178_v1 -> pft464_v1), merged by lab/micro/i18_build.py.
# INTEGRATE-16 pfti16_v1 = champion pfti15_v1 (84a6acbf25) + PFT-277 v1 (pft277_v1 a375f3b774: exact Q max tree in _PF29_CU; cold-epilogue exp2 SiLU in _pf2_CUDA_SRC) + PFT-222 v4 (pft222_v4 638e9fb460: the same two changes plus b1n4 only at T < 2048 in _pf16_CUDA_SRC), merged by lab/micro/i16_build.py.
# INTEGRATE-15 pfti15_v1 = champion pfti14_v1 (eab8b6a3d2) + PFT-178 v1 (pft178_v1 002d8d6ebd: lossless MoE K relabel; pf2 / pf10 sources, _pf2_pack, _pf2_prepare_moe) + PFT-200 v14 (pft200_v14 e34f56096f: boundary-1 b1n4 at T < 8192; _pf16_CUDA_SRC), merged by lab/micro/i15_build.py.
# PFT-178 v1: lossless K relabel and matching activation/inter permutation; FP32 reduction order changes.
# INTEGRATE-14 pfti14_v1 = champion pfti13_v1 (b8a4d91052) + PFT-078 v5 (pft078_v5 455320a60d: PFT-068b v3 gated cold-W2 quarter split, T < 2048 only, + fs independent split-table loads; pf2 / pf10 sources), applied as a patch (lab/micro/i14_build.py).
# INTEGRATE-13 pfti13_v1 = champion pfti11_v1 (1f27350225) + PFT-090 v1 (pft090_v1 777182ee48: fattnQ interior tiles j < jm skip the never-taken causal mask_h branch via q_step<..., INTERIOR=true>; bitwise the champion), namespace pf27 kept.
# INTEGRATE-11 pfti11_v1 = champion pfti9_v2 (cba11d6b9b) + PFT-053 v2 (pft053_v2 f43569bb04: pf2 SHFL4 + SMLEAN + Form-A1 decode / repack; base for this file) + PFT-054 v3 hunks (pft054_v3 63a69a4cdf: exponent placement in prepare + pooler@16K tile 503) with PF54_A = 0 (= v1's b2 state). PFT-048 / 049 / 049b not merged: SAT+frame8 base only.
# pfti9_v2 = pfti8_v1 (b7827c414a) + PFT-046b v3 (fused q/k/v + stable attention for kv_scale outside (0, 1.5]), applied with its own patch tool (lab/micro/i9_pft046b_patch.py; INTEGRATE-9). PFT-038b left out: its port onto pfti8 re-rolled fattnQ (lab/reports/INTEGRATE/log.md).
# pfti8_v1 = pfti7_v1 (5a2dbf3400) + PFT-036b g3 (light slow path: lower-bound shift, repeated; |kv_scale| >= 512 runs FA3) + PFT-034b's fattnQ RING + RSQK and fattnA DESC, ported to PFT-031b's text (lab/micro/i8_build.py).
# INTEGRATE-7 pfti7_v1 = champion pfti3_v1 (f1b34cf361) + PFT-028b wattn SAT repair (_PF25_CU byte-identical to pft-028b_v1) + PFT-031b fattn merged vote (_PF29_CU byte-identical to pft-031b_v2); PFT-031 dropped (same _PF29_CU sites, smaller verified gain)
# INTEGRATE-3 pfti3_v1 = champion pft013_v1 (31ed0f79a3) + PFT-016 B3 boundaries (every pft016_v1 node byte-identical) + PFT-017 pft017_v1 MoE package (S1 + E3 + Z1; every changed node byte-identical). PFT-016b dropped (same slot as PFT-016).
# PFT-016 pft016_v1 = pfti1_v3 + B3: the boundary pair without the s1 FP32 round trip (section PFT-016; boundary 1 writes h + rstd1, boundary 2 rebuilds s1 from s, a, rstd1;
#   prepare()-fused FP32 gates a21 / b21; 2 CTAs/SM, max-L1 carveout) for T >= PF16_MIN_T; h bitwise, s2 = the champion's up to FP32 reassociation. Built by lab/micro/pft016_build.py.
# PFT-017 pft017_v1 = pfti1_v3 + TS 1 hot-set harvest (S1 1: N128 class as M256/KCOM2 tiles with dual-job HWE; E3 1: e3_strict at 2048 <= T < 8192; Z1 1: 256-aligned expert bases + zeroed gap rows at 2048 <= T <= 4096).
# PFT-013 pft013_v1 = pfti1_v3 + fattnQ (4 consumer warpgroups on 64-key halves of one shared 128-key ring, db13 arithmetic, ones row sums in PV's commit group) on full layers with >= PF13_MIN_ITEMS super-items and >= PF13_MIN_STAGES stages per CTA (t4f, first turn full); fattnA elsewhere.
# base: INTEGRATE-1 pfti1_v3 = PFT-003 pft003_v2 (fattnA db13 on every full layer) + PFT-005b v1 (direct-bits P + ones-wgmma FP32 row sums in pf25::wattn) + PF29_SK_MIN_CTX 2048 (stream-K from 2048 cached keys) + PF29_MIN_T 256 (full layers under 256 tokens keep FA3); scored shapes unchanged; base pf_v16.
# PFT-003 v2 = v1 + (a) the frame raise decided by one warp vote in the QK/PV shadow of the next tile + (d) the light exact slow path (frame from the f16 code max, no FP32 max tree).
# PF-033 pf033_v1 = pf_v14 + three small items (lab/micro/pf033_build.py; every edit an asserted text substitution on pf_v14):
#   (a) PF-032's early combine at T >= PF33_EC_MIN_T (2048): combine CTAs idle in pf2_fgemm<2>'s tail combine the tokens whose routes all lie in pf2_fgemm<1>'s chunks (a one-warp
#       flag kernel between the two tile sets; the pf2 launcher change is host-only, both fgemm kernels' SASS unchanged); bitwise pf_v14, T < 2048 launches pf_v14's kernels;
#   (b) TASK.md's T <= 8 rule: the unpooler computes only rows [:1024] of the weight and zero-pads (baseline.py), a static dispatch on the token count;
#   (c) PF-029's persistent kernel also takes FULL layers (ctx >= 16384, T >= 512) whose FA3 tiles (batch x 2 x ceil(q_len / 24)) fill their waves of SMs worse than PF33_FILL_MAX:
#       the eight scored shapes keep pf_v14's dispatch.
# PF-V14 pf_v14 = pf_v13 (pf_v12 + PF-030's helper-warp epilogue in pf2_fgemm) + PF-028 pf028_v3 + PF-029 pf029_v2, all three written on pf_v12, composed hunk by hunk
#   by lab/micro/pfv14_build.py (no hunk of one overlaps another's; at a common insertion point PF-028 goes first, then PF-029):
#   PF-028 (SLIDING layers, T <= PF28_MAX_T = 4096): ONE kernel pf28::pro_k = the dense-window gather CTAs beside the prologue CTAs (new K rows from the prologue,
#     new V rows from the qkv output with the prologue's arithmetic), then PF-025's window kernel with PDL; its Q tile now waits for griddepcontrol.wait (EARLY 2,
#     also on the T > 4096 sliding chain, where it only moves the Q load). Its hook precedes the prologue in _pf_attention (it is the prologue). Bitwise pf_v13.
#   PF-029 v1 (FULL layers that _pf29_plan picks by shape: one request of q_len 512..1024 with >= 16384 cached keys, or q_len >= 8192 at any context; v2's wider
#     rule (any batch, any T >= 512) lost on turn 4 full in the formal benches): PF-025's persistent body with the window off,
#     stream-K (snake order below 16384 cached keys), norm-gate fused; empty stream-K slots skipped by the owner (the fix of PF-027's hang). Its hook follows
#     the prologue (it reads the pool rows the prologue wrote). The two hooks are disjoint (cfg['window'] set or not); PF-030's pf2_fgemm is untouched by both.
# PF-029 pf029_vN: pf_v12.py + PF-027's persistent FP8 attention (PF-025's body, window off; stream-K / snake schedules; norm-gate fused) on the FULL layers where the shape rule (_pf29_plan) selects it; built by lab/micro/pf029_build.py
# PF-026 pf026_v1: pf_v11.py + PF-024's boundary dispatch + the loop-order flag (tokens last-to-first) in the MoE combine for T 1601..4095; built by lab/micro/pf026_build.py min; bitwise pf_v11 outputs
# PF-024: PF-014's boundary kernels above T 1600 (boundary 1 plain, boundary 2 plain with its rows last-to-first; bitwise SGLang's outputs), applied by lab/micro/pf024_build.py's edits
# PF-015 (pf015_v1): pf_v9 + the dense-KV pre-pass on full-attention layers (one gather kernel after the prologue, FA3 without a page table; bitwise the paged call's output); lab/micro/pf015_apply.py builds this file from pf_v9.py.
# PF-014 (pf014_v4): pf_v9 + the two norm + residual boundaries as a copy of SGLang's kernel arithmetic with lane-contiguous fp32 stores (section PF-014): bitwise SGLang's outputs for 192 <= T <= PF14_MAX_T, SGLang's own kernel elsewhere.
# PF-012: pf_v8 + the merged / chunked router (PF-009 v6 + PF-012 v6c): T 512-999 4-chunk bmm router + pf2_route_logits_p (bitwise the pair), T 1000-2559 2 chunks, T >= 2560 merged N 512 GEMM + pf2_route_logits (bitwise at T 3012 / 16384); lab/micro/pf012_apply.py is the edit list
"""One Muse Spark Open decoder layer per call at prefill shapes (TP8 / EP8 on one H200; all-reduces are the identity).

PF-002 hybrid candidate (on PF-001's layer): below PF2_MIN_T tokens the routed NVFP4 experts run on the MoE lab's champion lane (moe_w4a16 moe_v15, verbatim below but
for its renamed entry points and the listed source patches ['p3']); everything else follows SGLang's own path (baseline.py) through its functional ops.
Sources: moe_w4a16 moe_v15 moe_v15.py sha256:36b15519aeab. From PF2_MIN_T tokens on they run on PF-002's grouped big-M NVFP4 kernel (its section precedes the layer). The layer itself (prepare, kernel_fn) is at the end of the file.
"""

# PF-003 (pf003_v2): pf_v2 with the dense GEMMs on the static cuBLASLt table below (section "PF-003").
# PF-005 (pf005_v1): pf_v3 with PF-002's big-M MoE fused: W13 and W2 in ONE persistent kernel per tile set (pf2_fgemm, per-chunk W13 completion counters: no W13 -> W2 kernel boundary);
#   PDL fixes (the end-of-kernel grid-dependency wait only in the consumer warpgroups; coherent chunk-list loads); post = combine;
#   lane -> big-M cut PF2_MIN_T = 512.
# PF-006 (pf006_v2): pf_v4 +
#   TS 1 epilogue: the whole tile staged in smem as TMA store boxes (TS 1's weight ring made compact to free 64 KB); full 256-route tiles stored by TMA from one producer-warpgroup thread (which also publishes a W13 tile once its stores are complete), partial ones by coalesced 128-byte row stores; outputs bitwise pf_v4's.
#   GEMM table: pf003_v3's 11 entries (o / pooler @753 and pooler / unpooler @3012 added to pf_v4's 8; PF-003 / PF-005 logs).
# PF-008 (pf009_v4): pf_v5 + PDL hardening: no `const __restrict__` (= ld.global.nc, hoistable above griddepcontrol.wait) on the data a PDL
#   predecessor writes: pf2_route / pf2_route_count (ids), pf2_route_scatter (ids, cw_g, ct_g), pf2_gather_norm (x, sr); pf2_gather / pf2_post / pf2_post2 / pf2_post3 (not launched by default).
#   Qualifier-only edits (lab/micro/pf008_build.py); outputs bitwise pf_v5's.
# PF-009 (pf009_v1): pf_v5 with the MoE route kernels (pf2_route / pf2_route_count + pf2_route_scatter) launched on the router's SIDE stream right after local_ids,
#   i.e. under the pooler GEMM instead of after it (the join stays in front of the gather); same kernels, same outputs (bitwise pf_v5's).
# PF-009 (pf009_v2): + the experts' remainder chunks ordered by route count, largest first (pf2_route / pf2_route_scatter chunk list); outputs bitwise pf_v5's.
# PF-009 router options (lab constants PF9_ROUTER_SPLIT / PF9_ROUTER_FIRST / PF9_SIDE_PRIO): the lo router GEMM on a second side stream next to the hi GEMM, the router GEMMs
#   captured before the pooler GEMM, the side streams' priority; outputs bitwise pf_v5's in every setting.
# PF-009: pf009_v4 = pf_v5 + (1) the MoE route kernels on the router's side stream + (2) remainder chunks largest first + (3) PF-008's PDL hardening (pf008_build.py) + (4) the router restructure: the lo router GEMM on a 2nd side stream next to the hi GEMM, both captured BEFORE the pooler GEMM, side streams at priority -1.
# PF-009:   Effect: the router chain (2 GEMMs, add, routing, local ids) and the route kernels finish under the pooler GEMM instead of after it (T 753: the chain ended 41 us after the pooler); outputs bitwise pf_v5's (lab/reports/PF-009/log.md).
# PF-011 (pf011_v1): pf_v6 + the PF-003 cuBLASLt plans run with workspace size 0 / a null workspace (pf3_run): the big tilings (AlgoCheck workspace 4 bytes = a dynamic tile
#   counter, zeroed by a cudaMemset graph node before every launch, ~4.8 us of launch gap per GEMM at T 3012 / 16K) run their static-schedule variant (kernel name ..._ssched_bz_...,
#   no memset node, same kernel time, BITWISE the same outputs); algo structs zero-initialised; the table's configs unchanged (re-ranking the whole valid algo-66 grid in this mode found no
#   better one). lab/reports/PF-011/log.md.
# PF-011 (pf011_v2): + the attention prologue as a one-warp-per-token CUDA kernel (pf11_prologue, section PF-011): 16-B loads of a token's 20 rows, RoPE partners in registers,
#   one cos / sin vector load per lane, 128-B KV line stores; bit-identical to the Triton _pf_prologue_k it replaces (rstd, bf16 q / k / v values and E4M3 bytes checked on 21M elements
#   per case); _pf_prologue_k stays as the fallback for other shapes / dtypes.
# PF-010 (pf010_v7): pf_v7 + the MoE aux kernels in their own extension (section "PF-010"): the gather + pre-expert norm (one warp per token, 2 per CTA, x row and route rows in one round trip; bitwise pf2_gather_norm's rows) + the post-expert norm + weighted combine (persistent, bulk-copy ring of y rows, 3 CTAs per SM, PDL).


######################################################################################################################
# SECTION: moe_w4a16 moe_v15 (/Users/admin/Documents/GitHub/moe_w4a16/lab/candidates/moe_v15.py, sha256 36b15519aeab), verbatim but for the renamed names and the patches ['p3']
######################################################################################################################

# moe013_v1 (MOE-013 merge) = moe_v14 (MOE-011: lane cold-tile consumer) + moe012_v1 (MOE-012: fat-expert engine units); both notes follow.
# moe011_v2 (MOE-011) = moe_v13 + an ENGINE-LAYOUT CONSUMER for the bs >= 41 lane's cold tiles (<= 16 tokens: the nt 1 / 2 mma.sync tiles,
#   72-88% of the lane's tiles), fed by ONE bulk copy per stage. prepare() re-orders the bs <= 40 engine's copy of the weights (MOE-002's
#   layout: per (32-row group, 64-k chunk) 1152 B = 2 m-tiles x 32 lanes x 16 B of code words + 32 lanes x 4 B of scales, lane t's words
#   covering the 16-k block t of the chunk) into lane-tile stages: stage (expert, tile, ks) = 8 row groups x 2 chunks = 18432 B, row group w
#   = engine column block 4 cb + w / 2, half w % 2 (W13: 16 gate + 16 up rows) or engine row block 8 cb + w (W2). A permutation of 2304 B
#   blocks: lossless, the same E2M1 codes and E4M3 bytes, +906 MB of state (1.89 -> 2.80 GB). Consumer warp w owns row group w for the whole
#   K: one scale word per lane per 64-k chunk serves 4 fragments (the lane's own layout needs a scale pair per fragment), B = the stage's
#   activation box (TMA, SW128, unchanged) read as 2 x 16 B per lane per chunk (token g, k 16 t .. 16 t + 15: the engine's K order), gate /
#   up (W2: m-tile 0 / 1) HMMAs alternating, every output from one FP32 accumulator chain per lane. Same exact decode / scale_bits as the
#   lane (any E4M3 scales in the M3_GEN build). Hot tiles (nt 4 / 8, RS wgmma) and their source are unchanged; the tail extension is
#   byte-identical to moe_v13's. Outputs are not bitwise moe_v13's on cold tiles (K order inside / across HMMAs: FP32 rounding only);
#   deterministic. Measured: lab/board/MOE-011/log.md.
# moe012_v1 (MOE-012) = moe_v13 + FAT-EXPERT UNITS in the bs <= 40 engine (r2 design C). A new kernel pair eng_f (W13 + SwiGLU, W2 + norm partials) next to
#   eng_k (eng_k and its two instantiations are untouched: SASS-identical to moe_v13's, so bs < FAT_MIN_BS runs moe_v13's exact kernels):
#  - the engine's virtual experts hold up to 16 routes (G = 16, was 8); a virtual expert with more than 8 routes (a FAT unit) runs a TWO-TILE body in which every
#    decoded weight fragment feeds two mma.sync (tokens 0-7 and 8-15) instead of the expert's weights being decoded and streamed once per 8 routes; a virtual
#    expert with at most 8 routes runs the one-tile body (eng_k's statements). The choice is made per unit on the device from the route tables (data), never
#    on the host; the host picks the kernel pair by bs only (FAT_MIN_BS = 9, the first bs where an expert can have more than 8 routes).
#  - exactness: a route's value is the same fixed-order FP32 sum of the same products wherever it sits (tile / unit), so outputs are bitwise moe_v13's except
#    where the number of units changes parity (the odd-E cooperative block then sums its 16 K-partials instead of 8: rel L2 <= 4e-5), deterministic.
#  - partial-sum buffers: ONE layout for both unit types (2 tiles per block, fixed group regions): the two W2 groups run independent unit streams, so a group's
#    region must not depend on its unit's type (a type-dependent layout overlapped across groups: wrong, nondeterministic results in the first build).
#  - cost model measured (lab/board/MOE-012/log.md): a two-tile unit costs 1.15-1.2 one-tile units in W13 and ~1.4 in W2; the cold loops of the dual kernels were
#    re-drawn (ptxas schedule lottery, +-1% per unit) over 11 tickets: the shipped one (W13 cold REFMID, W2 cold XLATE, fat FOPT 0) is as fast as moe_v13's on cold routings.
#  - measured vs a moe_v13 twin (order-rotated module A/Bs and 3 lab.py benches): bs 32 -4.0 .. -6.3 % (-5.2 .. -8.0 us), bs 24-40 -2 .. -7 %, bs 16 -0.8 .. -1.3 %
#    (mean; the median routing has no fat expert), bs <= 11 identical; skewed bs 16 / 29 / 32 / 36 / 40 -19 / -26 / -26 / -26 / -25 % (1.23x -> 1.65x vs SGLang
#    at skewed bs 32-40). The lane (bs >= 41) is untouched.
# moe008_v4 (MOE-008) = moe_v12 + lane scheduling changes: (1) start-up: the first tile of CTA b is tile b, the consumers copy its activation rows for the ring's first NW stages straight into the ring
#   while the gather's loads are in flight (no global gather barrier and no TMA for those stages), x / g13 / g2 are prefetched into L2 before the PDL wait; (2) the next tile is drawn late (stage NKS - 6: finishing order, list scheduling); (3) W2 tiles trail W13 tiles by LANE_LAG = 12 ranks (segment tables built by both route kernels; the tail kernel's tiles stay the last ones); (4) the stage loops' source order is perturbed (ticket tk = 10: the cw loads in reverse order; decode_step's two blocks in reverse order; same math, same accumulation order per accumulator): ptxas draws
#   another schedule for them, chosen offline among 22 tickets (lab/board/MOE-008/log.md).
#   NOTE: the lane's and the tail's CUDA sources are therefore NOT byte-identical to moe_v9 / moe_v10 / moe_v12's (see the moe_v12 header below).
#   Outputs bitwise moe_v12's (tiles are independent of their order).
# moe009_v1 (MOE-009) = moe_v11 with the engine -> lane cutover moved from bs 48 to bs 40: ENGINE_MAX_BS = 40, LANE_MIN_BS = 41.
#   Constants only: no kernel, extension source, repack or state change (every CUDA string is byte-identical to moe_v11's, so the
#   compiled extensions are the same); bs 1-40 and bs >= 49 take exactly moe_v11's paths, so all 6 scored shapes (bs 1, 8, 16, 32,
#   128, 256) are unchanged. Measured (lab/board/MOE-009/log.md, engine vs lane in one run):
#   normal routings: the engine is 2-9% faster at bs 32-40 and 0-7% (mean 3%) faster at 41-48; skewed routings (a few experts take most
# routes; the engine re-streams a hot expert per group of 8 routes): the lane is 20-27% faster at bs 32-40 and 31-40% at 41-48.
# moe009_v2 = moe009_v1 + the chunked path (bs > 512, chunks of 512 tokens): a last chunk of <= 16 tokens runs on the NVFP4
#   engine (cheaper than the lane for a handful of tokens: 4-10% faster at 1-16 tokens, a tie at 18-20, and 2-9% SLOWER on skewed
#   routings from 24 tokens on, so the cut is 16) and writes straight into its rows of the output; every other chunk and every
#   bs <= 512 is moe009_v1's path.
#   The cut minimizes the expected loss against the better path when about 8-12% of the evaluated shapes are skewed (44 below 8%,
#   36 above 12%; table in the log); with only normal routings 48 would be ~1% better on average over bs 33-56 (3% at bs 41-48).
# moe007_v4 (MOE-007) = moe_v10 (copy-safe pure-data state, MOE-006 tail kernel) + two changes to the bs <= 48 engine's W13 / W2 kernels (research vehicle: lab/candidates/moe007_v1.py,
#  identical engine source; the shipped instantiation is eng_k<0,..,537202693> (W13) and eng_k<2,..,805834753> (W2), everything else
#  in eng_k's OPT notes below is a lab-only toggle that is compiled out here):
#  - EXPERT-MINOR UNIT MAPPING (OPT bit 29): CTA b streams column block b of every virtual expert in turn instead of E consecutive
#    blocks of the flat (expert, block) list. Each output cell is computed by the same arithmetic (bitwise moe_v10's).
#  - COOPERATIVE ODD W2 BLOCK (OPT bit 28): with E odd, group 0 used to run the last W2 block alone on 8 warps (latency-bound, ~3.3 us
#    against ~2.2) while group 1 idled; now both groups take a K half of it (the regular chunk body for 4 chunks) and the 16 partials
#    are summed in a fixed order after one CTA barrier (a different, fixed FP32 order than moe_v10's 8 partials: not bitwise moe_v10's
#    for odd E, relative difference <= 1.5e-4, deterministic). It lives in a __noinline__ function.
#  - W2's schedule ticket re-picked (SCFIRST only: REFMID off) for the new compile context.
#  Measured (lab/board/MOE-007/log.md; module-level twin A/B vs moe_v10's engine, graph replays, J-cold thrasher + cold L2, order rotated and
#  reversed, 20 fresh routings per shape; twin-vs-twin noise +-0.1 us): normal routings bs 1 / 2 / 4 / 8 / 12 / 16 / 24 / 32 / 40 / 48 =
#  -0.22 / -0.37 / -0.61 / -1.01 / -1.32 / -1.29 / -1.14 / -0.94 / -2.07 / -2.06 us (-0.7 .. -1.6 %); the lane (bs >= 49) is untouched.
#  COST: skewed routings (a few hot experts that repeat their weights per 8-route group; there the x / inter rows no longer stay in L1
#  across a CTA's units): skewed bs 8 -0.3, bs 16 +0.6, bs 32 +2.6, bs 48 +5.0 us. A device-side switch back to the old mapping changed
#  the unrolled loops and lost everywhere (moe007_v2 / v5), so the compile-time mapping is what ships.
#  The state stays pure data: two extra tensors (an unused 32-int counter and an empty int32 tensor), no objects.
#  Tried and dropped: gated L2 prefetch of W2's first chunks (every variant lost), early first-chunk staging from a min-of-ids expert
#  guess (front 0.6 us earlier, loop +2..5 % slower), fused W13 -> W2 (v9, even expert-minor: slower).
# moe_v10 = moe_v9 with a state that is pure data (pre-flight audit, Oct 27): no module objects, no stream objects and no TMA descriptors in
#   the state - the extensions are looked up by name (_m3_ext / _t6_ext), the graph side stream by device (_side_stream), and the descriptors
#   of THIS state's xs / inter buffers are encoded per call in _lane_run - so a state that was copied by cloning its tensors or with
#   copy.deepcopy works like a freshly prepared one; prepare() builds the three extensions in plain host threads (threading.Thread)
#   instead of a thread pool. Every CUDA string is byte-identical to moe_v9's (same modules, same SASS).
# moe006_v1 (MOE-006) = moe_v8 + the lane's trailing W2 tiles as a SEPARATE kernel. The lane extension (moe3_gemm, the 9-op word layout, its route
#   and post) is moe_v8's source verbatim (its SASS is untouched). A second extension adds moe6_route (= the lane's route + a shortened W2 tile count
#   for the GEMM kernel, which stops earlier: a data change) and t6_tail, launched on a side stream forked after the route kernel: its CTAs start on
#   the SMs the lane's CTAs leave (a graph fork / join: 0.22 us after an SM is free) and finish the cut tiles (experts with <= 16 local tokens) as
#   128-row halves, 32 stages each, decoded and multiplied exactly as the lane's mma.sync path (outputs bitwise moe_v8's, no cross-CTA reduction).
# moe004_v6 (MOE-004) = moe004_v4 + the W2 kernel's mma.sync unpredicated (no WARPSYNC per HMMA); W13 code unchanged.
# moe004_v4 (MOE-004) = moe_v7 with the bs >= 49 lane's NVFP4 words in MOE-002's 9-op bit layout (5 LOP3 + 4 shifts per
#   256-weight fragment instead of 6 + 5): same A fragments bit for bit (outputs bitwise moe_v7's); the lane's consumer loop
#   runs ~10% fewer cycles per stage (lab/micro/moe004_lanetp.py). The bs <= 48 engine is moe_v7's, unchanged.
# MOE-005 (moe005_v10 = moe_v6 + the engine's boundary code): bs <= 48 runs the same three engine kernels, but
#  - the route prologue (every kernel recomputes the routing from topk_ids before its first weight load) is a match.any based
#    `route_fast` (two barriers, three with the sorted pair list; no loop over the pairs) called through a NON-INLINED function:
#    W13 1.8-2.8 us -> ~1.3-1.5 us, W2's (the critical chain of the W13 -> W2 handoff) 1.5-2.5 -> ~0.8 us; the sorted pair list is not
#    built where nothing reads it (W2), written behind the first weight loads in W13, CTA 0's dead pair -> route map is gone;
#  - the combine loads its y rows before the ss -> shuffle -> rsqrt chain (they were serialized) and uses route_fast's inverse map;
#  - the unrolled main loops keep moe_v6's instruction mix; ptxas draws a different SCHEDULE of each loop for every different
#    compile context (+-3% per unit), so the route code lives in a non-inlined function and two neutral source-order probes were
#    picked by A/B (lab/board/MOE-005/log.md).
# Outputs are bitwise identical to moe_v6's (same tables, same math).
# moe003_v7 (MOE-003 round 2) = moe_v5 without its Marlin path: two engines, one weight layout each, none of SGLang's kernels.
#  bs <= 48: MOE-002's NVFP4 stream engine (moe_v4 / moe_v5, verbatim below): exact for any NVFP4 weights.
#  bs >= 49: MOE-003's grouped-GEMM lane (moe_v5's, bitwise unchanged on positive normal block scales), now exact for ANY E4M3
#    block scales too: the repack folds a negative scale's sign into its block's 16 code signs (the scale byte keeps its sign: a
#    bijection), and weights with zero / subnormal / negative / NaN scales get the M3_GEN build of the same kernels (|scale| ->
#    bf16 x 2^-120 by a shift, then two exact HMUL2; compiled in prepare() only for such weights). bs > 512 runs in chunks of 512
#    tokens. prepare() compiles the two extensions in parallel threads while the GPU repacks run.
# The lane: one persistent CTA per SM (a producer warpgroup + 2 consumer warpgroups) over tiles of 256 packed weight rows x full
# K x <= 64 tokens of one expert (hot experts first, grabbed dynamically): W13 tiles with gate and up rows interleaved so SwiGLU
# runs in registers, then W2 tiles that wait (acquire) for their expert's W13 tiles; weights by one 18 KB cp.async.bulk per
# 128-k stage, activation rows by 2-D TMA boxes from x gathered into route order inside the kernel; tiles of <= 16 tokens on
# mma.sync m16n8k16, 17-64 on RS wgmma m64n32/n64k16; NVFP4 decoded exactly to bf16 in registers; FP32 accumulators, full K per
# tile, bitwise deterministic. Then an FP32 post-norm + weighted-sum kernel.
"""Muse Spark Open routed experts (top-8 of 256, 32 local under ep8), NVFP4 weights, BF16 activations."""

from typing import TypedDict

import hashlib
import threading

import torch
from torch.utils.cpp_extension import load_inline


class _MOE_Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class _MOE_Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class _MOE_Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: _MOE_Config


N_EXPERTS = 256
TOP_K = 8
POST_NORM_EPS = 1e-8
D_HIDDEN = 4096


# --------------------------------------------------------------------------------------------- MOE-002: the NVFP4 stream engine
# bs <= ENGINE_MAX_BS: three kernels instead of moe_v2's five, every weight byte read once at near-stream rate.
#  eng<0> (W13): persistent, 128 CTAs x 16 warps. The touched experts' 32-column blocks (64 W13 rows: gate + up) are split
#    evenly over the CTAs (E blocks each). A warp owns one 16-column half of a block (gate + up m-tiles) and one 512-wide K slice;
#    its 64 B chunks per lane are LDG'd 2 chunks ahead into registers, decoded in registers into bf16 mma.sync A fragments
#    (9 integer ops + 4 HMUL2 per 256 weights: the repack puts each E2M1 code's bits where o0..o3 below need them; the E4M3 scale
#    is applied exactly by HMUL2, global scale x 2^112 in the epilogue) and multiplied by x fragments (FP32 accumulation). The 8
#    K-slice partials are summed in a fixed order in shared memory, then SwiGLU -> bf16 inter (expert-sorted routes).
#  eng<2> (W2): the same engine on a W2 repack (32-row blocks), with eng<0>'s geometry: each 8-warp group takes every other
#    block of the CTA's range (K slices of 512 = two adjacent 256-slices of the repack); B = inter; epilogue y (FP32) and per
#    block the sum of squares of y * (1 + w) per route. PDL: its routing and first weight chunks run before it waits for eng<0>.
#    (v2's eng<1>: 16 K slices of 256 per 32-row block, one 512-thread barrier per block, ran 65-77% of a plain read; eng<0> 87-93%.)
#  comb: per token, rsqrt(mean square) per local route from the 128 block sums (fixed order), out = sum_k g_k * y * (1 + w) * rs;
#    its route map comes from its own routing prologue (before the PDL wait), so y / ss are its only dependent loads.
# Precision: NVFP4 weights decoded exactly to bf16 (e2m1 x e4m3 has <= 6 significant bits), bf16 x, FP32 accumulators, bf16
# inter (as SGLang), FP32 y, norm and weighted sum. Deterministic: no atomics, fixed-order reductions, stable route order.
# The engine's batch range (route arrays are sized for 64). Measured vs a moe_v2 twin (lab/reports/MOE-002/log.md): normal
# routings win at every bs 1-64 (bs 33-64: 1.47-1.55x), skewed routings (a few experts take most routes; groups of 8 routes
# re-stream a hot expert's weights) win to bs 40 (1.11-1.77x), tie at 48 (0.99x) and lose at 64 (0.89x): static cut at 48.
# MOE-009 re-measured it against the lane (moe_v11, bs 28-56, 24 inputs, normal / skewed; lab/board/MOE-009/log.md): normal routings: the engine is 2-9% faster at bs 32-40 and 0-7% (mean 3%) faster at 41-48; skewed routings (a few experts take most
# routes; the engine re-streams a hot expert per group of 8 routes): the lane is 20-27% faster at bs 32-40 and 31-40% at 41-48
# -> cut at 40, lane from 41.
ENGINE_MAX_BS = 40
_ENG_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>

namespace eng {

constexpr int CHUNK = 1152;      // one chunk of 64 K for one lane group: 2 quads x 32 lanes x 16 B + 32 lanes x 4 B scales
constexpr int MAXENT = 512;      // (token, slot) pairs: bs <= 64
constexpr int RBS = 176;         // floats per (warp, m-tile, n-tile) partial block: 8 tokens x stride 20 (conflict-free)
constexpr int MAXV = 96;        // virtual experts: a local expert's routes in groups of <= 8 NT tokens (<= 32 + 512 / 8)
constexpr int RSM = 4 * (2 * MAXENT + 32 + 36 + 3 * MAXV + 4 + 32);

__device__ __forceinline__ uint4 ldg_w4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t ldg_w1(const void* p) {
  uint32_t r;
  asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_x4(const void* p) {
  uint4 r;
  asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint4 ldg_b4(const void* p) {  // data written by the previous kernel of this call: coherent load
  uint4 r;
  asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
__device__ __forceinline__ uint32_t bmul(uint32_t a, uint32_t b) {
  uint32_t d;
  asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b));
  return d;
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void griddep_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
// MOE-005: global loads that issue where they are written (no sinking below the barriers that follow)
__device__ __forceinline__ int ldg_i1(const void* p) {
  int r;
  asm volatile("ld.global.nc.s32 %0, [%1];" : "=r"(r) : "l"(p));
  return r;
}
__device__ __forceinline__ float ldg_f1(const void* p) {
  float r;
  asm volatile("ld.global.nc.f32 %0, [%1];" : "=f"(r) : "l"(p));
  return r;
}
// MOE-007: W13 -> W2 progress counter (polled with a plain volatile load; a hint only, never a data dependency) and L2 bulk prefetch
__device__ __forceinline__ int ld_vol(const int* p) {
  int v;
  asm volatile("ld.volatile.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void l2_prefetch(const void* p, uint32_t bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(p), "r"(bytes) : "memory");
}
__device__ __forceinline__ int4 ldg_i4(const void* p) {
  int4 r;
  asm volatile("ld.global.nc.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
// MOE-007 EARLY: the first unit's first chunks go to shared memory by cp.async (no registers held across the route call)
__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async4(uint32_t dst, const void* src) {
  asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ uint4 lds_w4(uint32_t a) {
  uint4 r;
  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(a));
  return r;
}
__device__ __forceinline__ uint32_t lds_w1(uint32_t a) {
  uint32_t r;
  asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(a));
  return r;
}
// bf16x2 of bits (b & 0x7F) << 4 per half = sf x 2^-120 (exact, also for E4M3 subnormals); x 2^127 x 2^7 -> sf x 2^14
__device__ __forceinline__ uint32_t scale_pair(uint32_t bits) { return bmul(bmul(bits, 0x7F007F00u), 0x43004300u); }

// one quad: 4 code words (lane: rows g, g+8 of a 16-row m-tile, one 16-K block) + its scale pair -> 4 mma per live n-tile
template <int NT, bool UNPRED = false>
__device__ __forceinline__ void quad_mma(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
                                         const uint4 (&xb)[NT], int ntu) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t sl = __byte_perm(S, 0, 0x1010), sh = __byte_perm(S, 0, 0x3232);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v = w[j];
    const uint32_t o0 = v & M;                                                  // row g,   k 4j, 4j+1   (x 2^-126)
    const uint32_t o1 = __funnelshift_r(v, v, 6) & M;                           // row g+8, k 4j, 4j+1
    const uint32_t o2 = (v << 4) & M;                                           // row g,   k 4j+2, 4j+3
    const uint32_t o3 = ((v << 6) & 0x80C080C0u) | ((v >> 2) & 0x01000100u);    // row g+8, k 4j+2, 4j+3
    const uint32_t a0 = bmul(o0, sl), a1 = bmul(o1, sh), a2 = bmul(o2, sl), a3 = bmul(o3, sh);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if ((UNPRED && NT == 1) || nt < ntu) {  // MOE-004: W2 (UNPRED): no predicate -> no WARPSYNC.ALL before each HMMA
        const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;
        const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;
        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
  }
}

// every CTA: the local (token, slot) pairs grouped by local expert (ascending), stable in the pair index:
// s_off[e] .. s_off[e + 1] = routes of expert e, s_rent[route] = pair index; virtual experts i < *s_E: expert s_vexp[i], its
// routes s_vroff[i] .. + s_vte[i] (an expert with more than G routes is split into groups of G, ascending)
// NEED_RENT false: the sorted pair list s_rent is not built (the W2 kernel never reads it)
template <int G, bool NEED_RENT>
__device__ __forceinline__ void route_prologue(const int* __restrict__ ids, int nent, int local_start, int* s_ent, int* s_cnt,
                                               int* s_off, int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent /*TL:sig*/) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  for (int i = tid; i < nent; i += blockDim.x) {
    const int e = ids[i] - local_start;
    s_ent[i] = (e >= 0 && e < 32) ? e : -1;
  }
  /*TL:p1*/
  __syncthreads();
  /*TL:p2*/
  const int nw = blockDim.x >> 5;
  for (int e = warp; e < 32; e += nw) {
    int c = 0;
    for (int base = 0; base < nent; base += 32) {
      const int i = base + lane;
      c += __popc(__ballot_sync(~0u, i < nent && s_ent[i] == e));
    }
    if (lane == 0) s_cnt[e] = c;
  }
  __syncthreads();
  /*TL:p3*/
  if (warp == 0) {
    const int c = s_cnt[lane];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(~0u, incl, d);
      if (lane >= d) incl += v;
    }
    s_off[lane] = incl - c;
    if (lane == 31) s_off[32] = incl;
    const int nv = (c + G - 1) / G;
    int vincl = nv;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(~0u, vincl, d);
      if (lane >= d) vincl += v;
    }
    for (int v = 0; v < nv; ++v) {
      s_vexp[vincl - nv + v] = lane;
      s_vroff[vincl - nv + v] = incl - c + v * G;
      s_vte[vincl - nv + v] = min(G, c - v * G);
    }
    if (lane == 31) *s_E = vincl;
  }
  __syncthreads();
  /*TL:p4*/
  if (NEED_RENT) {
    for (int e = warp; e < 32; e += nw) {
      int pos = s_off[e];
      for (int base = 0; base < nent; base += 32) {
        const int i = base + lane;
        const bool m = i < nent && s_ent[i] == e;
        const unsigned b = __ballot_sync(~0u, m);
        if (m) s_rent[pos + __popc(b & ((1u << lane) - 1u))] = i;
        pos += __popc(b);
      }
    }
    __syncthreads();
  }
}

// MOE-005: the same tables in two barriers (three with the sorted pair list) and no loop over the pairs. Every thread owns one pair
// (nent <= blockDim.x = 512); e is its local expert (-1: not local / past nent). match.any groups equal experts inside the warp,
// a [warp][expert] count table (wc, 16 x 32 ints) gives the cross-warp prefix; pair order = thread order, so the sorted list is
// stable in the pair index exactly as route_prologue's. gsv (this thread's global-scale load, threads >= 480) lands in s_gs
// behind the first barrier, so the load overlaps the ids load.
// INV: s_rent[pair] = the pair's route position (-1: not local) instead of the sorted pair list (the combine's map)
template <int G, bool NEED_RENT, bool INV, int SCANW = 0, bool PRE1 = false, bool DEFER = false>
__device__ __forceinline__ int route_fast(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte,
                                           int* s_E, int* s_rent, float* s_gs /*TL:sig*/) {
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const unsigned m = __match_any_sync(~0u, e);
  const int rank = __popc(m & ((1u << lane) - 1u));
  /*TL:p1*/
  wc[warp * 32 + lane] = 0;
  __syncwarp();
  if (e >= 0 && rank == 0) wc[warp * 32 + e] = __popc(m);
  __syncthreads();
  /*TL:p2*/
  if (!INV && tid >= 480) s_gs[tid - 480] = gsv;
  int pre = 0;
  if (SCANW != 0 && e >= 0) {
    if (PRE1) {
#pragma unroll 1
      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
    } else {
      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
    }
  }
  if (warp == SCANW) {
    int c = 0;
    for (int w = 0; w < ((nent + 31) >> 5); ++w) c += wc[w * 32 + lane];
    int incl = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(~0u, incl, d);
      if (lane >= d) incl += v;
    }
    s_off[lane] = incl - c;
    if (lane == 31) s_off[32] = incl;
    const int nv = (c + G - 1) / G;
    int vincl = nv;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int v = __shfl_up_sync(~0u, vincl, d);
      if (lane >= d) vincl += v;
    }
    for (int v = 0; v < nv; ++v) {
      s_vexp[vincl - nv + v] = lane;
      s_vroff[vincl - nv + v] = incl - c + v * G;
      s_vte[vincl - nv + v] = min(G, c - v * G);
    }
    if (lane == 31) *s_E = vincl;
  } else if (SCANW == 0 && e >= 0) {
    if (PRE1) {
#pragma unroll 1
      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
    } else {
      for (int w = 0; w < warp; ++w) pre += wc[w * 32 + e];
    }
  }
  __syncthreads();
  /*TL:p3*/
  const int slot = e >= 0 ? s_off[e] + pre + rank : -1;  // this pair's position in the sorted list
  if (INV) {
    if ((int)tid < nent) s_rent[tid] = slot;
    __syncthreads();
  } else if (NEED_RENT && !DEFER) {
    if (e >= 0) s_rent[slot] = tid;
    __syncthreads();
  }
  return slot;
}

// non-inlined copies of the two route prologues (a compile-boundary probe: does the loop's code depend on the prologue's?)
template <int G, bool NEED_RENT, bool INV = false, bool DEFER = false>
__device__ __noinline__ int route_fast_ni(int e, int nent, float gsv, int* wc, int* s_off, int* s_vexp, int* s_vroff, int* s_vte,
                                          int* s_E, int* s_rent, float* s_gs /*TL:sig*/) {
  return route_fast<G, NEED_RENT, INV, 0, false, DEFER>(e, nent, gsv, wc, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs /*TL:arg3*/);
}
template <int G, bool NEED_RENT>
__device__ __noinline__ void route_old_ni(const int* __restrict__ ids, int nent, int local_start, int* s_ent, int* s_cnt, int* s_off,
                                          int* s_vexp, int* s_vroff, int* s_vte, int* s_E, int* s_rent /*TL:sig*/) {
  route_prologue<G, NEED_RENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg3*/);
}

// MOE-007: the odd last W2 block of a CTA, K-split over BOTH 8-warp groups (it used to run alone on group 0: 8 warps cannot keep the
// SM's share of the stream in flight, 3.3 us against ~2.2). Warp (grp, kw) takes the K half grp of its 512-wide slice kw: weight chunks
// 4 grp .. 4 grp + 3 of its 9216 B, x columns kw * 512 + grp * 256 .. + 256, i.e. the regular chunk body for 4 chunks. The 16 partials
// (slot grp * 8 + kw of red buffer `buf`) are summed in a fixed order after a CTA-wide barrier, then the regular W2 epilogue (y, sum of
// squares). lo / sc: the half's first two chunks (loaded by the previous unit's refill, or before the PDL wait). Not inlined, so the
// regular units' unrolled loop is compiled in the same context as before.
template <int NT, int NB>
__device__ __noinline__ void coop_w2(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0,
                                     const uint32_t s1, const uint8_t* ub, const __nv_bfloat16* B, const int roff, const int te,
                                     const int cb, const float gs, const int buf, float* red, const float* nw1, float* yout,
                                     float* ssout) {
  static_assert(NB == 2, "coop_w2 holds two chunks");
  constexpr int CPH = 4;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 3, kw = warp & 7;
  uint4 lo[NB][2];
  uint32_t sc[NB];
  lo[0][0] = l00;
  lo[0][1] = l01;
  lo[1][0] = l10;
  lo[1][1] = l11;
  sc[0] = s0;
  sc[1] = s1;
  const int ntu = min((te + 7) >> 3, NT);
  const __nv_bfloat16* xp[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int j = nt * 8 + g;
    xp[nt] = j < te ? B + (size_t)(roff + j) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  uint4 xa[2][NT], xb[2][NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    xa[0][nt] = xp[nt] ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
    xb[0][nt] = xp[nt] ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int ch = 0; ch < CPH; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
    if (ch + 1 < CPH) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        xa[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
        xb[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    quad_mma<NT, true>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
    quad_mma<NT, true>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
    if (ch + NB < CPH) {
      const uint8_t* p = ub + (ch + NB) * CHUNK;
      lo[s][0] = ldg_w4(p + lane * 16);
      lo[s][1] = ldg_w4(p + 512 + lane * 16);
      sc[s] = ldg_w1(p + 1024 + lane * 4);
    }
  }
  float* rb = red + ((size_t)((buf * 2 + grp) * 8 + kw) * 2) * NT * RBS;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntu) {
        float* b_ = rb + (mt * NT + nt) * RBS;
        b_[(2 * t) * 20 + g] = acc[mt][nt][0];
        b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];
        b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];
        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];
      }
    }
  __syncthreads();
  const int j = warp, r = lane;  // token j of the block, row r of its 32 rows
  if (j < te && j < NT * 8) {
    const float* rg = red + ((size_t)(buf * 16) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);
    float sacc = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * NT * RBS];
    const float y = sacc * gs;
    yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;
    const float yw = y * nw1[cb * 32 + r];
    float q = yw * yw;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
    if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;
  }
}

// MODE 0: W13 (2 groups x 8 K slices of 512, 8 chunks), B = x rows, epilogue SwiGLU -> inter (bf16)
// MODE 1: W2 (1 group x 16 K slices of 256, 4 chunks), B = inter rows, epilogue y (FP32) + sum of squares of y * (1 + w)
// MODE 2: W2 with MODE 0's geometry: group g takes blocks g, g + 2, ... of the CTA's range, 8 K slices of 512, 8 chunks
// OPT (compile time; MOE-005): the route prologue every kernel runs before its first weight load
//   bit 0 FASTRT: route_fast (match.any + a [warp][expert] count table; 2 barriers, 3 with the sorted pair list) instead of
//                 route_prologue (ballot loops over the pairs, 4 barriers)
//   bit 1 NORENT: MODE 2 (W2) only, with route_prologue: skip the sorted pair list (only MODE 0 reads s_rent); FASTRT implies it
//   bit 2 NORMAP: MODE 0: skip CTA 0's pair -> route map rmap (nothing reads it since the combine builds its own map)
//   bit 3: FASTRT's ids load as a plain load; bits 4-7: PAD warp-sync instructions after the prologue (code layout probe);
//   bits 8-10 / 11: micro-only start delay / stagger (the delay marker below)
//   bit 12: FASTRT's route via a non-inlined function; 13: the old route via a non-inlined function; 14: route_fast's scan in warp 1;
//   15: route_fast's cross-warp prefix loop not unrolled (all four: compile-context probes for the main loop's code)
template <int MODE, int NT, int NB, int OPT>
__global__ void __launch_bounds__(512, 1) eng_k(const uint8_t* __restrict__ W, const float* __restrict__ gsc,
    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start,
    __nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1,
    int* __restrict__ rmap, int* __restrict__ gate, const int gth) {
  constexpr int NG = MODE == 1 ? 1 : 2;
  constexpr int KW = 16 / NG;
  constexpr int CPW = 64 / KW;
  constexpr int KSL = 4096 / KW;
  constexpr int WARP_BYTES = CPW * CHUNK;
  static_assert(CPW % NB == 0, "NB | CPW");
  constexpr bool FASTRT = (OPT & 1) != 0;
  constexpr bool NORENT = MODE == 2 && (OPT & 2) != 0;
  constexpr bool NORMAP = (OPT & 4) != 0;
  constexpr bool DEFER = MODE == 0 && FASTRT && (OPT & 65536) != 0;  // write the sorted pair list after the weight loads are issued
  // schedule probes: semantically neutral source-order changes of the main loop (ptxas schedules the unrolled body differently)
  constexpr bool REV = (OPT & 131072) != 0;      // the initial weight loads in reverse chunk order
  constexpr bool LATEACC = (OPT & 262144) != 0;  // zero the accumulators after the B loads are issued
  constexpr bool SCFIRST = (OPT & 524288) != 0;  // both scale pairs before the first MMA
  constexpr bool REFMID = (OPT & 1048576) != 0;  // refill the first quad's registers (and the scale word) between the two quads
  constexpr bool XLATE = (OPT & 2097152) != 0;   // the next chunk's B loads after the first quad instead of before it
  // MOE-007 (see the notes below): cooperative odd W2 block, expert-minor unit mapping, early first chunks
  // (the W13 -> W2 progress counter / gated L2 prefetch of the first round lost everywhere and is gone; `gate` / `gth` stay as unused
  //  kernel parameters in this research vehicle)
  constexpr bool COOP = MODE == 2 && (OPT & 268435456) != 0;      // W2: an odd last block is split over both groups
  // MINOR: expert-minor unit mapping: CTA b owns column block b of EVERY virtual expert (unit ui = (vi ui, cb b)), not E consecutive
  //   units of the call's flat (expert, block) list. Each output cell is still computed by the same arithmetic (outputs bitwise equal).
  // EARLY (needs MINOR, FASTRT): the first unit is then (virtual expert 0, block b), and virtual expert 0 is the smallest local expert
  //   of the call (W2 group 1: the second smallest, a guess that is verified): every warp's own min over the ids gives the first
  //   weight address right when the ids land, so the first chunks are requested (cp.async to shared memory) before the route tables
  //   exist; they are read back only after the first unit's x loads are in flight.
  constexpr bool MINOR = (OPT & 536870912) != 0;
  constexpr bool EARLY = MINOR && (OPT & 1073741824) != 0 && (OPT & 1) != 0;
  constexpr int REDB = 2 * NG * KW * 2 * NT * RBS * 4;
  constexpr bool ALIAS = (OPT & 8388608) != 0;  // EARLY's staging area shares the (still unused) partial-sum buffers
  constexpr int STG_OFF = ALIAS ? RSM : RSM + REDB;  // EARLY's staging area: NB chunks per warp
  extern __shared__ __align__(16) uint8_t smem[];
  /*TL:entry*/
  int* s_ent = reinterpret_cast<int*>(smem);
  int* s_rent = s_ent + MAXENT;
  int* s_cnt = s_rent + MAXENT;
  int* s_off = s_cnt + 32;
  int* s_vexp = s_off + 36;
  int* s_vroff = s_vexp + MAXV;
  int* s_vte = s_vroff + MAXV;
  int* s_E = s_vte + MAXV;
  float* s_gs = reinterpret_cast<float*>(s_E + 4);
  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][NG][KW][2 mt][NT][RBS]
  int slot = -1;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp / KW, kw = warp % KW;
  int eg = 99;  // EARLY: the expert of this warp's first unit (99: none)
  if (FASTRT) {
    int e0 = -1;
    if ((int)threadIdx.x < nent) {
      const int v = ((OPT & 8) ? ids[threadIdx.x] : ldg_i1(ids + threadIdx.x)) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;
    if (EARLY) {
      // every warp reads ALL the ids itself (<= 2 KB from L2) and takes the two smallest distinct local experts with warp-level ops:
      // no barrier between the ids landing and the first weight request (the route tables need three)
      int4 iv[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int idx = lane + 32 * k;
        iv[k] = (idx * 4 < nent) ? ldg_i4(ids + 4 * idx) : make_int4(-1, -1, -1, -1);
      }
      unsigned a = 99u, b = 99u;  // this lane's two smallest distinct local experts
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int vv[4] = {iv[k].x, iv[k].y, iv[k].z, iv[k].w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const int v = vv[q] - local_start;
          const unsigned u = (v >= 0 && v < 32) ? (unsigned)v : 99u;
          if (u < a) {
            b = a;
            a = u;
          } else if (u > a && u < b) {
            b = u;
          }
        }
      }
      const unsigned m1 = __reduce_min_sync(~0u, a);
      const unsigned m2 = MODE == 2 ? __reduce_min_sync(~0u, a == m1 ? b : a) : 99u;
      eg = (int)((MODE == 2 && grp == 1) ? m2 : m1);
      /*TL:early*/
      if (eg < 32) {
        const uint8_t* eb = W + (MODE == 2 ? (((size_t)eg * 128 + blockIdx.x) * 8 + kw) : (((size_t)eg * 128 + blockIdx.x) * 16 + warp)) * WARP_BYTES;
        const uint32_t sd = (uint32_t)__cvta_generic_to_shared(smem + STG_OFF + warp * (NB * CHUNK));
#pragma unroll
        for (int f = 0; f < NB; ++f) {
          cp_async16(sd + f * CHUNK + lane * 16, eb + f * CHUNK + lane * 16);
          cp_async16(sd + f * CHUNK + 512 + lane * 16, eb + f * CHUNK + 512 + lane * 16);
          cp_async4(sd + f * CHUNK + 1024 + lane * 4, eb + f * CHUNK + 1024 + lane * 4);
        }
        cp_async_commit();
      }
    }
    if (OPT & 4096) {
      slot = route_fast_ni<8 * NT, MODE != 2, false, DEFER>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent,
                                                            s_gs /*TL:arg0*/);
    } else {
      slot = route_fast<8 * NT, MODE != 2, false, (OPT >> 14) & 1, (OPT & 32768) != 0, DEFER>(
          e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs /*TL:arg0*/);
    }
  } else {
    if (threadIdx.x >= 480) s_gs[threadIdx.x - 480] = gsc[threadIdx.x - 480];
    if (OPT & 8192) {
      route_old_ni<8 * NT, !NORENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg0*/);
    } else {
      route_prologue<8 * NT, !NORENT>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg0*/);
    }
  }
  const int E = *s_E;
  /*TL:prol*/
  if (MODE == 0 && blockIdx.x == 0 && !NORMAP) {  // pair -> route map for the combine
    for (int i = threadIdx.x; i < nent; i += blockDim.x) rmap[i] = -1;
    __syncthreads();
    for (int i = threadIdx.x; i < s_off[32]; i += blockDim.x) rmap[s_rent[i]] = i;
  }
  griddep_launch();
  if (E == 0) {
    if (MODE != 0) griddep_wait();  // a PDL kernel must not complete before its predecessor
    return;
  }
#pragma unroll
  for (int pi = 0; pi < ((OPT >> 4) & 15); ++pi) asm volatile("bar.warp.sync 0xffffffff;" ::: "memory");  // code-layout probe (micro)
  /*TL:delay*/
  const int u0 = blockIdx.x * E;
  const int ust = MODE == 2 ? grp : 0, ustep = MODE == 2 ? 2 : 1;  // this warp's units: ust, ust + ustep, ... < E
  auto unit_base = [&](int ui) -> const uint8_t* {
    const int u = u0 + ui;
    // MODE 2: warp (grp, kw) reads the repack's K slices 2 kw, 2 kw + 1 (contiguous): ((e * 128 + blk) * 16 + 2 kw) * 4608
    //         = ((e * 128 + blk) * 8 + kw) * 9216 (a 32-row block is 16 x 4608 = 8 x 9216 bytes)
    const size_t blk = MINOR ? (size_t)s_vexp[ui] * 128 + blockIdx.x : (size_t)s_vexp[u >> 7] * 128 + (u & 127);
    return W + (MODE == 2 ? (blk * 8 + kw) : (blk * 16 + warp)) * WARP_BYTES;
  };
  uint4 lo[NB][2];
  uint32_t sc[NB];
  // MOE-007 COOP (W2): with an odd E the last block is not a unit of one group: both groups take a K half of it after their regular
  // units (Er = E - 1 regular units, an equal number per group); cbase = this group's half (4 of the warp's 8 chunks)
  const bool coop = COOP && (E & 1) != 0;
  const int Er = coop ? E - 1 : E;
  const uint8_t* cbase = coop ? unit_base(E - 1) + grp * (CPW / 2) * CHUNK : nullptr;
  const uint8_t* ubc = ust < Er ? unit_base(ust) : cbase;
  const uint8_t* ubn = ust + ustep < Er ? unit_base(ust + ustep) : (ust < Er ? cbase : nullptr);
  const uint8_t* ebase = nullptr;  // EARLY: where the staged chunks came from
  bool staged = false;             // ... and whether this warp's first unit is exactly that (a verified guess)
  if (EARLY) {
    if (eg < 32) ebase = W + (MODE == 2 ? (((size_t)eg * 128 + blockIdx.x) * 8 + kw) : (((size_t)eg * 128 + blockIdx.x) * 16 + warp)) * WARP_BYTES;
    staged = ubc != nullptr && ubc == ebase && ust < Er;
  }
  if (ubc && !staged) {
#pragma unroll
    for (int ff = 0; ff < NB; ++ff) {
      const int f = REV ? NB - 1 - ff : ff;
      const uint8_t* p = ubc + f * CHUNK;
      lo[f][0] = ldg_w4(p + lane * 16);
      lo[f][1] = ldg_w4(p + 512 + lane * 16);
      sc[f] = ldg_w1(p + 1024 + lane * 4);
    }
  }
  if (DEFER) {  // the weights' DRAM latency hides the sorted-list phase
    if (slot >= 0) s_rent[slot] = threadIdx.x;
    __syncthreads();
  }
  if (MODE != 0) griddep_wait();  // inter (B) is written by eng<0>
  /*TL:wait*/
  if (EARLY && staged) {  // MOE-007: the first unit's x lines go to L1 first, THEN the wait for the staged chunks (the loop's own x loads hit)
    const int roff0 = s_vroff[ust], te0 = s_vte[ust];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int j = nt * 8 + g;
      if (j < te0) {
        const int row = MODE == 0 ? (s_rent[roff0 + min(j, te0 - 1)] >> 3) : roff0 + j;
        const __nv_bfloat16* a = B + (size_t)row * 4096 + kw * KSL + t * 16;
        asm volatile("prefetch.global.L1 [%0];" ::"l"(a));
        asm volatile("prefetch.global.L1 [%0];" ::"l"(a + 64));
      }
    }
    cp_async_wait0();
    const uint32_t sd = (uint32_t)__cvta_generic_to_shared(smem + STG_OFF + warp * (NB * CHUNK));
#pragma unroll
    for (int f = 0; f < NB; ++f) {
      lo[f][0] = lds_w4(sd + f * CHUNK + lane * 16);
      lo[f][1] = lds_w4(sd + f * CHUNK + 512 + lane * 16);
      sc[f] = lds_w1(sd + f * CHUNK + 1024 + lane * 4);
    }
  }
  int buf = 0;
  for (int ui = ust; ui < Er; ui += ustep) {
    const int u = u0 + ui;
    const int cb = MINOR ? (int)blockIdx.x : (u & 127), vi = MINOR ? ui : (u >> 7), e = s_vexp[vi];
    const int roff = s_vroff[vi], te = s_vte[vi];
    const int ntu = min((te + 7) >> 3, NT);
    const __nv_bfloat16* xp[NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int j = nt * 8 + g;
      const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + j;
      xp[nt] = j < te ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
    }
    float acc[2][NT][4];
    if (!LATEACC) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    }
    uint4 xa[2][NT], xb[2][NT];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (MODE == 0) {
        xa[0][nt] = xp[nt] ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = xp[nt] ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
      } else {
        xa[0][nt] = xp[nt] ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
        xb[0][nt] = xp[nt] ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
      }
    }
    if (LATEACC) {
#pragma unroll
      for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
    }
#pragma unroll
    for (int ch = 0; ch < CPW; ++ch) {
      const int s = ch % NB;
      const int xbuf = ch & 1;
#define NEXT_X_LOADS                                                                                              \
  if (ch + 1 < CPW) {                                                                                             \
    _Pragma("unroll") for (int nt = 0; nt < NT; ++nt) {                                                           \
      if (MODE == 0) {                                                                                            \
        xa[xbuf ^ 1][nt] = xp[nt] ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = xp[nt] ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      } else {                                                                                                    \
        xa[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      }                                                                                                           \
    }                                                                                                             \
  }
      if (!XLATE) {
        NEXT_X_LOADS
      }
      const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
      const uint8_t* p = (ch + NB < CPW) ? ubc + (ch + NB) * CHUNK : (ubn ? ubn + (ch + NB - CPW) * CHUNK : nullptr);
      if (SCFIRST) {
        const uint32_t S0 = scale_pair(sbg), S1 = scale_pair(sbu);
        quad_mma<NT, MODE == 2>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
        if (XLATE) {
          NEXT_X_LOADS
        }
        if (REFMID && p) {
          lo[s][0] = ldg_w4(p + lane * 16);
          sc[s] = ldg_w1(p + 1024 + lane * 4);
        }
        quad_mma<NT, MODE == 2>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
      } else {
        quad_mma<NT, MODE == 2>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
        if (XLATE) {
          NEXT_X_LOADS
        }
        if (REFMID && p) {
          lo[s][0] = ldg_w4(p + lane * 16);
          sc[s] = ldg_w1(p + 1024 + lane * 4);
        }
        quad_mma<NT, MODE == 2>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
      }
#undef NEXT_X_LOADS
      /*TL:c0*/
      if (p) {
        if (REFMID) {
          lo[s][1] = ldg_w4(p + 512 + lane * 16);
        } else {
          lo[s][0] = ldg_w4(p + lane * 16);
          lo[s][1] = ldg_w4(p + 512 + lane * 16);
          sc[s] = ldg_w1(p + 1024 + lane * 4);
        }
      }
    }
    float* rb = red + ((size_t)((buf * NG + grp) * KW + kw) * 2) * NT * RBS;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        if (nt < ntu) {
          float* b_ = rb + (mt * NT + nt) * RBS;
          b_[(2 * t) * 20 + g] = acc[mt][nt][0];
          b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];
          b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];
          b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];
        }
      }
    const float gs = s_gs[e];
    if (MODE == 2) {
      asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");
      const int gt = threadIdx.x & 255;
      const int j = gt >> 5, r = lane;  // token j of the group, row r of the 32-row block (rows 16 mt + (g / g + 8))
      if (j < te && j < NT * 8) {
        const float* rg = red + ((size_t)((buf * NG + grp) * KW) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS +
                          (j & 7) * 20 + (r & 15);
        float sacc = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * NT * RBS];
        const float y = sacc * gs;
        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;
        const float yw = y * nw1[cb * 32 + r];
        float q = yw * yw;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;
      }
    } else if (MODE == 0) {
      asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");
      const int gt = threadIdx.x & 255;
      const int j = gt >> 4, r = gt & 15;
      if (j < te && j < NT * 8) {
        const float* rg = red + ((size_t)((buf * NG + grp) * KW) * 2) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + r;
        float sg = 0.f, su = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KW; ++k2) {
          sg += rg[(k2 * 2 + 0) * NT * RBS];
          su += rg[(k2 * 2 + 1) * NT * RBS];
        }
        const float hg = sg * gs, hu = su * gs;
        const float v = hg / (1.f + expf(-hg)) * hu;
        inter[(size_t)(roff + j) * 4096 + cb * 32 + grp * 16 + r] = __float2bfloat16(v);
      }
    } else {
      __syncthreads();
      const int j = warp, r = lane;  // token j of the expert, row r of the 32-row block
      if (j < te && j < NT * 8) {
        const float* rg = red + ((size_t)(buf * KW) * 2) * NT * RBS + (r >> 4) * NT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);
        float s = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KW; ++k2) s += rg[k2 * 2 * NT * RBS];
        const float y = s * gs;
        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;
        const float yw = y * nw1[cb * 32 + r];
        float q = yw * yw;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;
      }
    }
    /*TL:uend*/
    buf ^= 1;
    ubc = ubn;
    ubn = (ui + 2 * ustep < Er) ? unit_base(ui + 2 * ustep) : (ui + ustep < Er ? cbase : nullptr);
  }
  if (EARLY) cp_async_wait0();  // a wrong guess leaves its (unused) copies in flight: drain before the CTA can retire
  if (coop) {  // the odd last block, K-split over both groups (ubc = this group's half; lo / sc hold its first two chunks)
    const int u = u0 + E - 1;
    const int vi = MINOR ? E - 1 : (u >> 7);
    coop_w2<NT, NB>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], MINOR ? (int)blockIdx.x : (u & 127),
                    s_gs[s_vexp[vi]], buf, red, nw1, yout, ssout);
  }
  /*TL:exit*/
}

// ======================================================================================================== MOE-012: FAT-expert units
// eng_f = eng_k's MINOR / COOP engine whose virtual experts hold up to 16 routes (G = 16). A virtual expert with more than 8 routes (a FAT unit)
// runs the two-tile body: every decoded weight fragment feeds two mma.sync (tokens 0-7 and 8-15) instead of the unit being streamed twice; a
// virtual expert with at most 8 routes runs the one-tile body (eng_k's statements). A route's value does not depend on which tile of which
// unit computed it (every output cell is the same fixed-order FP32 sum of the same products), so outputs are bitwise eng_k's except for the
// odd-E cooperative block (a different fixed partial order). The partial-sum buffers (2 x NG * KW * 2 m-tiles * LNT tiles * RBS floats) use ONE
// layout for both unit types (LNT = 2 tiles per block, a one-tile unit leaves the second half of each block unused): the two W2 groups run
// independent unit streams, so a group's region must not depend on the type of the unit it is in.
// OPT bit 3 (8) NOFAT: G = 8, no two-tile body, LNT = 1 (= eng_k's layout and tables; lab probe of the refactor's own cost); bit 4 (16): launch with the
// dual-path kernels' shared memory anyway (lab probe of the L1 carve-out).
// OPT: eng_k's bits (65536 DEFER, 131072 REV, 262144 LATEACC, 524288 SCFIRST, 1048576 REFMID, 2097152 XLATE, 268435456 COOP) for the one-tile body;
// FOPT: 1 LATEACC, 2 SCFIRST, 4 REFMID, 8 XLATE for the two-tile body (neutral source-order probes: ptxas draws another schedule for each).

// the quad with ALL = "every n-tile is live": no predicate, so no WARPSYNC.ALL before each HMMA
template <int NT, bool ALL>
__device__ __forceinline__ void quad_mma_g(float (&acc)[NT][4], const uint4& q, uint32_t S, const uint4 (&xa)[NT],
                                           const uint4 (&xb)[NT], int ntu) {
  const uint32_t M = 0x81C081C0u;
  const uint32_t sl = __byte_perm(S, 0, 0x1010), sh = __byte_perm(S, 0, 0x3232);
  const uint32_t w[4] = {q.x, q.y, q.z, q.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t v = w[j];
    const uint32_t o0 = v & M;
    const uint32_t o1 = __funnelshift_r(v, v, 6) & M;
    const uint32_t o2 = (v << 4) & M;
    const uint32_t o3 = ((v << 6) & 0x80C080C0u) | ((v >> 2) & 0x01000100u);
    const uint32_t a0 = bmul(o0, sl), a1 = bmul(o1, sh), a2 = bmul(o2, sl), a3 = bmul(o3, sh);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (ALL || nt < ntu) {
        const uint32_t b0 = (j == 0) ? xa[nt].x : (j == 1) ? xa[nt].z : (j == 2) ? xb[nt].x : xb[nt].z;
        const uint32_t b1 = (j == 0) ? xa[nt].y : (j == 1) ? xa[nt].w : (j == 2) ? xb[nt].y : xb[nt].w;
        mma16816(acc[nt], a0, a1, a2, a3, b0, b1);
      }
    }
  }
}

// one unit (virtual expert vi, this CTA's column block) with NTU n-tiles: the chunk loop, the partial sums, the group reduction and the epilogue.
// lo / sc / ubc / ubn / buf: the weight register ring and the double buffer, carried from unit to unit by the caller.
// TK: 1 LATEACC, 2 SCFIRST, 4 REFMID, 8 XLATE.
template <int MODE, int NTU, int TK, int LNT>
__device__ __forceinline__ void eng_unit(uint4 (&lo)[2][2], uint32_t (&sc)[2], const uint8_t* const ubc, const uint8_t* const ubn, const int buf,
                                         const int vi, const __nv_bfloat16* __restrict__ B, const int* s_rent, const int* s_vexp,
                                         const int* s_vroff, const int* s_vte, const float* s_gs, float* red, __nv_bfloat16* __restrict__ inter,
                                         float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {
  constexpr int NB = 2, NG = 2, KW = 8, CPW = 8, KSL = 512;
  constexpr bool LATEACC = (TK & 1) != 0, SCFIRST = (TK & 2) != 0, REFMID = (TK & 4) != 0, XLATE = (TK & 8) != 0;
  constexpr int REDHALF = NG * KW * 2 * LNT * RBS;
  constexpr bool ALL = NTU == 2 || MODE == 2;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp / KW, kw = warp % KW;
  const int cb = blockIdx.x, e = s_vexp[vi];
  const int roff = s_vroff[vi], te = s_vte[vi];
  const int ntu = NTU == 2 ? 2 : min((te + 7) >> 3, NTU);
  const __nv_bfloat16* xp[NTU];
#pragma unroll
  for (int nt = 0; nt < NTU; ++nt) {
    const int j = nt * 8 + g;
    const int row = MODE == 0 ? (s_rent[roff + min(j, te - 1)] >> 3) : roff + j;
    xp[nt] = j < te ? B + (size_t)row * 4096 + kw * KSL + t * 16 : nullptr;
  }
  float acc[2][NTU][4];
  if (!LATEACC) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < NTU; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  }
  uint4 xa[2][NTU], xb[2][NTU];
#pragma unroll
  for (int nt = 0; nt < NTU; ++nt) {
    if (MODE == 0) {
      xa[0][nt] = xp[nt] ? ldg_x4(xp[nt]) : make_uint4(0, 0, 0, 0);
      xb[0][nt] = xp[nt] ? ldg_x4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
    } else {
      xa[0][nt] = xp[nt] ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
      xb[0][nt] = xp[nt] ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
    }
  }
  if (LATEACC) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
      for (int nt = 0; nt < NTU; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  }
#pragma unroll
  for (int ch = 0; ch < CPW; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
#define NEXT_X_LOADS_F                                                                                            \
  if (ch + 1 < CPW) {                                                                                             \
    _Pragma("unroll") for (int nt = 0; nt < NTU; ++nt) {                                                          \
      if (MODE == 0) {                                                                                            \
        xa[xbuf ^ 1][nt] = xp[nt] ? ldg_x4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = xp[nt] ? ldg_x4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      } else {                                                                                                    \
        xa[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);                      \
        xb[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);                  \
      }                                                                                                           \
    }                                                                                                             \
  }
    if (!XLATE) {
      NEXT_X_LOADS_F
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    const uint8_t* p = (ch + NB < CPW) ? ubc + (ch + NB) * CHUNK : (ubn ? ubn + (ch + NB - CPW) * CHUNK : nullptr);
    if (SCFIRST) {
      const uint32_t S0 = scale_pair(sbg), S1 = scale_pair(sbu);
      quad_mma_g<NTU, ALL>(acc[0], lo[s][0], S0, xa[xbuf], xb[xbuf], ntu);
      if (XLATE) {
        NEXT_X_LOADS_F
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(p + lane * 16);
        sc[s] = ldg_w1(p + 1024 + lane * 4);
      }
      quad_mma_g<NTU, ALL>(acc[1], lo[s][1], S1, xa[xbuf], xb[xbuf], ntu);
    } else {
      quad_mma_g<NTU, ALL>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
      if (XLATE) {
        NEXT_X_LOADS_F
      }
      if (REFMID && p) {
        lo[s][0] = ldg_w4(p + lane * 16);
        sc[s] = ldg_w1(p + 1024 + lane * 4);
      }
      quad_mma_g<NTU, ALL>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
    }
#undef NEXT_X_LOADS_F
    if (p) {
      if (REFMID) {
        lo[s][1] = ldg_w4(p + 512 + lane * 16);
      } else {
        lo[s][0] = ldg_w4(p + lane * 16);
        lo[s][1] = ldg_w4(p + 512 + lane * 16);
        sc[s] = ldg_w1(p + 1024 + lane * 4);
      }
    }
  }
  float* rbuf = red + (size_t)buf * REDHALF;
  float* rb = rbuf + ((size_t)(grp * KW + kw) * 2) * LNT * RBS;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NTU; ++nt) {
      if (NTU == 2 || nt < ntu) {
        float* b_ = rb + (mt * LNT + nt) * RBS;
        b_[(2 * t) * 20 + g] = acc[mt][nt][0];
        b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];
        b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];
        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];
      }
    }
  const float gs = s_gs[e];
  asm volatile("bar.sync %0, 256;" :: "r"(1 + grp) : "memory");
  const int gt = threadIdx.x & 255;
  if (MODE == 2) {
    const int r = lane;  // row r of the 32-row block; warp (gt >> 5) of the group: token j (+ 8 for the second pass)
#pragma unroll
    for (int pass = 0; pass < NTU; ++pass) {
      const int j = (gt >> 5) + 8 * pass;
      if (j < te && j < NTU * 8) {
        const float* rg = rbuf + ((size_t)(grp * KW) * 2) * LNT * RBS + (r >> 4) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);
        float sacc = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < KW; ++k2) sacc += rg[k2 * 2 * LNT * RBS];
        const float y = sacc * gs;
        yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;
        const float yw = y * nw1[cb * 32 + r];
        float q = yw * yw;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
        if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;
      }
    }
  } else {
    const int j = gt >> 4, r = gt & 15;
    if (j < te && j < NTU * 8) {
      const float* rg = rbuf + ((size_t)(grp * KW) * 2) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + r;
      float sg = 0.f, su = 0.f;
#pragma unroll
      for (int k2 = 0; k2 < KW; ++k2) {
        sg += rg[(k2 * 2 + 0) * LNT * RBS];
        su += rg[(k2 * 2 + 1) * LNT * RBS];
      }
      const float hg = sg * gs, hu = su * gs;
      const float v = hg / (1.f + expf(-hg)) * hu;
      inter[(size_t)(roff + j) * 4096 + cb * 32 + grp * 16 + r] = __float2bfloat16(v);
    }
  }
}

// coop_w2 with the partial-sum layout of eng_unit (LNT tiles per block, groups at fixed offsets): NT = tiles computed (1 or 2)
template <int NT, int LNT>
__device__ __noinline__ void coop_f(const uint4 l00, const uint4 l01, const uint4 l10, const uint4 l11, const uint32_t s0, const uint32_t s1,
                                    const uint8_t* ub, const __nv_bfloat16* B, const int roff, const int te, const int cb, const float gs,
                                    float* red, const float* nw1, float* yout, float* ssout) {
  constexpr int NB = 2;
  constexpr int CPH = 4;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  const int grp = warp >> 3, kw = warp & 7;
  uint4 lo[NB][2];
  uint32_t sc[NB];
  lo[0][0] = l00;
  lo[0][1] = l01;
  lo[1][0] = l10;
  lo[1][1] = l11;
  sc[0] = s0;
  sc[1] = s1;
  const int ntu = min((te + 7) >> 3, NT);
  const __nv_bfloat16* xp[NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    const int j = nt * 8 + g;
    xp[nt] = j < te ? B + (size_t)(roff + j) * 4096 + kw * 512 + grp * 256 + t * 16 : nullptr;
  }
  float acc[2][NT][4];
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;
  uint4 xa[2][NT], xb[2][NT];
#pragma unroll
  for (int nt = 0; nt < NT; ++nt) {
    xa[0][nt] = xp[nt] ? ldg_b4(xp[nt]) : make_uint4(0, 0, 0, 0);
    xb[0][nt] = xp[nt] ? ldg_b4(xp[nt] + 8) : make_uint4(0, 0, 0, 0);
  }
#pragma unroll
  for (int ch = 0; ch < CPH; ++ch) {
    const int s = ch % NB;
    const int xbuf = ch & 1;
    if (ch + 1 < CPH) {
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) {
        xa[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64) : make_uint4(0, 0, 0, 0);
        xb[xbuf ^ 1][nt] = xp[nt] ? ldg_b4(xp[nt] + (ch + 1) * 64 + 8) : make_uint4(0, 0, 0, 0);
      }
    }
    const uint32_t sbg = (sc[s] << 4) & 0x07F007F0u, sbu = (sc[s] >> 4) & 0x07F007F0u;
    quad_mma_g<NT, NT == 1>(acc[0], lo[s][0], scale_pair(sbg), xa[xbuf], xb[xbuf], ntu);
    quad_mma_g<NT, NT == 1>(acc[1], lo[s][1], scale_pair(sbu), xa[xbuf], xb[xbuf], ntu);
    if (ch + NB < CPH) {
      const uint8_t* p = ub + (ch + NB) * CHUNK;
      lo[s][0] = ldg_w4(p + lane * 16);
      lo[s][1] = ldg_w4(p + 512 + lane * 16);
      sc[s] = ldg_w1(p + 1024 + lane * 4);
    }
  }
  float* rb = red + ((size_t)(grp * 8 + kw) * 2) * LNT * RBS;
#pragma unroll
  for (int mt = 0; mt < 2; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      if (nt < ntu) {
        float* b_ = rb + (mt * LNT + nt) * RBS;
        b_[(2 * t) * 20 + g] = acc[mt][nt][0];
        b_[(2 * t + 1) * 20 + g] = acc[mt][nt][1];
        b_[(2 * t) * 20 + g + 8] = acc[mt][nt][2];
        b_[(2 * t + 1) * 20 + g + 8] = acc[mt][nt][3];
      }
    }
  __syncthreads();
  const int j = warp, r = lane;  // token j of the block, row r of its 32 rows
  if (j < te && j < NT * 8) {
    const float* rg = red + (r >> 4) * LNT * RBS + (j >> 3) * RBS + (j & 7) * 20 + (r & 15);
    float sacc = 0.f;
#pragma unroll
    for (int k2 = 0; k2 < 16; ++k2) sacc += rg[k2 * 2 * LNT * RBS];
    const float y = sacc * gs;
    yout[(size_t)(roff + j) * 4096 + cb * 32 + r] = y;
    const float yw = y * nw1[cb * 32 + r];
    float q = yw * yw;
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) q += __shfl_xor_sync(0xffffffffu, q, d);
    if (lane == 0) ssout[(size_t)(roff + j) * 128 + cb] = q;
  }
}

// MODE 0: W13 + SwiGLU -> inter; MODE 2: W2 + norm partials (the two 8-warp groups take the units alternately; an odd last unit is split over
// both groups). Unit order = ascending expert, groups of <= 16 routes; the MINOR mapping (CTA b owns column block b of every unit).
template <int MODE, int OPT, int FOPT>
__global__ void __launch_bounds__(512, 1) eng_f(const uint8_t* __restrict__ W, const float* __restrict__ gsc,
    const __nv_bfloat16* __restrict__ B, const int* __restrict__ ids, int nent, int local_start,
    __nv_bfloat16* __restrict__ inter, float* __restrict__ yout, float* __restrict__ ssout, const float* __restrict__ nw1) {
  constexpr int NG = 2, KW = 8, CPW = 8;
  constexpr int WARP_BYTES = CPW * CHUNK;
  constexpr bool DEFER = MODE == 0 && (OPT & 65536) != 0;
  constexpr bool REV = (OPT & 131072) != 0;
  constexpr bool COOP = MODE == 2 && (OPT & 268435456) != 0;
  constexpr int CTK = ((OPT & 262144) ? 1 : 0) | ((OPT & 524288) ? 2 : 0) | ((OPT & 1048576) ? 4 : 0) | ((OPT & 2097152) ? 8 : 0);
  constexpr int FTK = FOPT & 15;
  constexpr bool NOFAT = (OPT & 8) != 0;  // lab probe: eng_k's tables (G = 8) and layout, no two-tile body
  constexpr int G = NOFAT ? 8 : 16;
  constexpr int LNT = NOFAT ? 1 : 2;
  constexpr int REDHALF = NG * KW * 2 * LNT * RBS;
  extern __shared__ __align__(16) uint8_t smem[];
  int* s_ent = reinterpret_cast<int*>(smem);
  int* s_rent = s_ent + MAXENT;
  int* s_cnt = s_rent + MAXENT;
  int* s_off = s_cnt + 32;
  int* s_vexp = s_off + 36;
  int* s_vroff = s_vexp + MAXV;
  int* s_vte = s_vroff + MAXV;
  int* s_E = s_vte + MAXV;
  float* s_gs = reinterpret_cast<float*>(s_E + 4);
  float* red = reinterpret_cast<float*>(smem + RSM);  // [2 buf][REDHALF]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int grp = warp / KW, kw = warp % KW;
  int slot = -1;
  {
    int e0 = -1;
    if ((int)threadIdx.x < nent) {
      const int v = ldg_i1(ids + threadIdx.x) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    const float gsv = threadIdx.x >= 480 ? ldg_f1(gsc + (threadIdx.x - 480)) : 0.f;
    slot = route_fast_ni<G, MODE != 2, false, DEFER>(e0, nent, gsv, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent, s_gs);
  }
  const int E = *s_E;
  griddep_launch();
  if (E == 0) {
    if (MODE != 0) griddep_wait();  // a PDL kernel must not complete before its predecessor
    return;
  }
  const int ust = MODE == 2 ? grp : 0, ustep = MODE == 2 ? 2 : 1;
  auto unit_base = [&](int ui) -> const uint8_t* {
    const size_t blk = (size_t)s_vexp[ui] * 128 + blockIdx.x;
    return W + (MODE == 2 ? (blk * 8 + kw) : (blk * 16 + warp)) * WARP_BYTES;
  };
  uint4 lo[2][2];
  uint32_t sc[2];
  const bool coop = COOP && (E & 1) != 0;
  const int Er = coop ? E - 1 : E;
  const uint8_t* cbase = coop ? unit_base(E - 1) + grp * (CPW / 2) * CHUNK : nullptr;
  const uint8_t* ubc = ust < Er ? unit_base(ust) : cbase;
  const uint8_t* ubn = ust + ustep < Er ? unit_base(ust + ustep) : (ust < Er ? cbase : nullptr);
  if (ubc) {
#pragma unroll
    for (int ff = 0; ff < 2; ++ff) {
      const int f = REV ? 1 - ff : ff;
      const uint8_t* p = ubc + f * CHUNK;
      lo[f][0] = ldg_w4(p + lane * 16);
      lo[f][1] = ldg_w4(p + 512 + lane * 16);
      sc[f] = ldg_w1(p + 1024 + lane * 4);
    }
  }
  if (DEFER) {  // the weights' DRAM latency hides the sorted-list phase
    if (slot >= 0) s_rent[slot] = threadIdx.x;
    __syncthreads();
  }
  if (MODE != 0) griddep_wait();  // inter (B) is written by eng<0>
  int buf = 0;
  for (int ui = ust; ui < Er; ui += ustep) {
    if (!NOFAT && s_vte[ui] > 8) {
      eng_unit<MODE, 2, FTK, LNT>(lo, sc, ubc, ubn, buf, ui, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);
    } else {
      eng_unit<MODE, 1, CTK, LNT>(lo, sc, ubc, ubn, buf, ui, B, s_rent, s_vexp, s_vroff, s_vte, s_gs, red, inter, yout, ssout, nw1);
    }
    buf ^= 1;
    ubc = ubn;
    ubn = (ui + 2 * ustep < Er) ? unit_base(ui + 2 * ustep) : (ui + ustep < Er ? cbase : nullptr);
  }
  if (coop) {  // the odd last unit, K-split over both groups (ubc = this group's half; lo / sc hold its first two chunks)
    const int vi = E - 1;
    float* rbuf = red + (size_t)buf * REDHALF;
    if (!NOFAT && s_vte[vi] > 8) {
      coop_f<2, LNT>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
                     yout, ssout);
    } else {
      coop_f<1, LNT>(lo[0][0], lo[0][1], lo[1][0], lo[1][1], sc[0], sc[1], ubc, B, s_vroff[vi], s_vte[vi], (int)blockIdx.x, s_gs[s_vexp[vi]], rbuf, nw1,
                     yout, ssout);
    }
  }
}

// out[t] = sum over local slots k of g_k * y_k * (1 + w) * rsqrt(mean((y_k * (1 + w))^2) + eps); zero rows for tokens with no
// local slot. One CTA per token, 512 threads x 8 columns.
// COPT (compile time; MOE-005): bit 0: issue the y loads BEFORE the ss block (the ss -> shuffle -> rsqrt chain would otherwise
//   hold the y loads back by one L2 round trip: they were serialized, ~0.5 us on the critical path); bit 1: the route prologue
//   of route_fast, which writes the pair -> route map directly (3 us -> ~1 us at bs 32, where it used to outlast W2's tail).
template <int COPT>
__global__ void __launch_bounds__(512) comb_k(const float* __restrict__ y, const float* __restrict__ ss, const float* __restrict__ tw,
                                              const float* __restrict__ nw1, const int* __restrict__ ids, int nent, int local_start,
                                              __nv_bfloat16* __restrict__ out, float eps, int* __restrict__ gate) {
  __shared__ float s_inv[8];
  __shared__ int s_ent[MAXENT], s_rent[MAXENT], s_cnt[32], s_off[36], s_vexp[MAXV], s_vroff[MAXV], s_vte[MAXV], s_E[4];
  __shared__ int s_inv_r[MAXENT];
  const int tok = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  /*TL:centry*/
  float gk[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) gk[k] = tw[tok * 8 + k];
  const float4 w0 = *reinterpret_cast<const float4*>(nw1 + tid * 8), w1 = *reinterpret_cast<const float4*>(nw1 + tid * 8 + 4);
  // the route of every (token, slot) pair, as the engine kernels number them (inputs only: before the wait)
  int rk[8];
  if (COPT & 2) {
    int e0 = -1;
    if (tid < nent) {
      const int v = ldg_i1(ids + tid) - local_start;
      e0 = (v >= 0 && v < 32) ? v : -1;
    }
    if (COPT & 4) {
      route_fast_ni<8, false, true>(e0, nent, 0.f, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r, nullptr /*TL:arg2*/);
    } else {
      route_fast<8, false, true>(e0, nent, 0.f, s_ent, s_off, s_vexp, s_vroff, s_vte, s_E, s_inv_r, nullptr /*TL:arg2*/);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) rk[k] = s_inv_r[tok * 8 + k];
  } else {
    route_prologue<8, true>(ids, nent, local_start, s_ent, s_cnt, s_off, s_vexp, s_vroff, s_vte, s_E, s_rent /*TL:arg2*/);
    for (int i = tid; i < s_off[32]; i += blockDim.x) s_inv_r[s_rent[i]] = i;
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 8; ++k) rk[k] = s_ent[tok * 8 + k] >= 0 ? s_inv_r[tok * 8 + k] : -1;
  }
  /*TL:cprol*/
  griddep_wait();
  /*TL:cwait*/
  if (gate != nullptr && blockIdx.x == 0 && tid == 0) *gate = 0;  // MOE-007: W2 (all its pollers) is complete: reset the W13 -> W2 counter
  float4 ya[8], yb[8];
  if (COPT & 1) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (rk[k] >= 0) {
        ya[k] = *reinterpret_cast<const float4*>(y + (size_t)rk[k] * 4096 + tid * 8);
        yb[k] = *reinterpret_cast<const float4*>(y + (size_t)rk[k] * 4096 + tid * 8 + 4);
      }
    }
  }
  if (warp < 8) {
    const int r = rk[warp];
    float s = 0.f;
    if (r >= 0) {
      const float4 v = *reinterpret_cast<const float4*>(ss + (size_t)r * 128 + lane * 4);
      s = (v.x + v.y) + (v.z + v.w);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) s += __shfl_xor_sync(0xffffffffu, s, d);
    if (lane == 0) s_inv[warp] = rsqrtf(s * (1.0f / 4096.0f) + eps);
  }
  if (!(COPT & 1)) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      ya[k] = yb[k] = make_float4(0.f, 0.f, 0.f, 0.f);
      if (rk[k] >= 0) {
        ya[k] = *reinterpret_cast<const float4*>(y + (size_t)rk[k] * 4096 + tid * 8);
        yb[k] = *reinterpret_cast<const float4*>(y + (size_t)rk[k] * 4096 + tid * 8 + 4);
      }
    }
  }
  __syncthreads();
  float a[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  const float wv[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (rk[k] >= 0) {
      const float f = s_inv[k] * gk[k];
      const float yv[8] = {ya[k].x, ya[k].y, ya[k].z, ya[k].w, yb[k].x, yb[k].y, yb[k].z, yb[k].w};
#pragma unroll
      for (int c = 0; c < 8; ++c) a[c] = fmaf(yv[c] * wv[c], f, a[c]);
    }
  }
  uint4 o;
  o.x = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[0])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[1])) << 16);
  o.y = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[2])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[3])) << 16);
  o.z = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[4])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[5])) << 16);
  o.w = (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[6])) | ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(a[7])) << 16);
  *reinterpret_cast<uint4*>(out + (size_t)tok * 4096 + tid * 8) = o;
  /*TL:cend*/
}

template <int COPT>
void launch_comb(torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int lo,
                 torch::Tensor out, double eps, torch::Tensor gate, bool pdl) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, comb_k<COPT>, (const float*)y.data_ptr<float>(), (const float*)ss.data_ptr<float>(),
      (const float*)tw.data_ptr<float>(), (const float*)nw1.data_ptr<float>(), (const int*)ids.data_ptr<int>(),
      (int)ids.numel(), lo, reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps,
      gate.numel() ? gate.data_ptr<int>() : (int*)nullptr));
}

template <int MODE, int NT, int NB, int OPT>
void launch_eng(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter,
                torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate, int gth, bool pdl) {
  const int nent = (int)ids.numel();
  constexpr int NG = MODE == 1 ? 1 : 2;
  constexpr int KW = 16 / NG;
  constexpr bool EARLYL = (OPT & 536870912) != 0 && (OPT & 1073741824) != 0 && (OPT & 1) != 0;
  const int smem = RSM + 2 * NG * KW * 2 * NT * RBS * 4 + ((EARLYL && (OPT & 8388608) == 0) ? 16 * NB * CHUNK : 0) +
                   ((OPT & 4194304) != 0 ? 16 * NB * CHUNK : 0);  // bit 22: unused padding (a micro-only probe of the L1 / shared-memory split)
  auto kern = eng_k<MODE, NT, NB, OPT>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(),
      (const float*)nw1.data_ptr<float>(), rmap.data_ptr<int>(), gate.data_ptr<int>(), gth));
}

// MOE-012: the dual-path kernels' launcher (no PDL attribute for MODE 0; W2 launches with pdl = 1 like eng_k's)
template <int MODE, int OPT, int FOPT>
void launch_engf(torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int lo, torch::Tensor inter, torch::Tensor yout,
                 torch::Tensor ssout, torch::Tensor nw1, bool pdl) {
  const int nent = (int)ids.numel();
  const int lnt = ((OPT & 8) != 0 && (OPT & 16) == 0) ? 1 : 2;  // NOFAT: eng_k's layout (unless the lab probe pads the shared memory)
  const int smem = RSM + 2 * (2 * 8 * 2 * lnt * RBS) * 4;  // two buffers of the partial-sum layout
  auto kern = eng_f<MODE, OPT, FOPT>;
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(128);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, (const uint8_t*)W.data_ptr<uint8_t>(), (const float*)gsc.data_ptr<float>(),
      reinterpret_cast<const __nv_bfloat16*>(b.data_ptr()), (const int*)ids.data_ptr<int>(), nent, lo,
      reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()), yout.data_ptr<float>(), ssout.data_ptr<float>(),
      (const float*)nw1.data_ptr<float>()));
}

}  // namespace eng

// variant: W13 12 (NT 1, NB 2), W2 212; opt: eng_k's OPT
void eng_run(int64_t variant, int64_t opt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo,
             torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate,
             int64_t gth, int64_t pdl) {
  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "eng: ids");
#define ENG_CASE(V, O, M)                                                                                              \
  case (V) * 4294967296LL + (O): eng::launch_eng<M, 1, 2, O>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, rmap, gate, (int)gth, pdl); return;
  switch (variant * 4294967296LL + opt) {
    @@CASES@@
    default: TORCH_CHECK(false, "eng: variant / opt");
  }
#undef ENG_CASE
}

void comb_run(int64_t copt, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, int64_t lo,
              torch::Tensor out, double eps, torch::Tensor gate, int64_t pdl) {
  switch (copt) {
    case 0: eng::launch_comb<0>(y, ss, tw, nw1, ids, (int)lo, out, eps, gate, pdl); return;  // moe_v5's combine
    case 7: eng::launch_comb<7>(y, ss, tw, nw1, ids, (int)lo, out, eps, gate, pdl); return;
    default: TORCH_CHECK(false, "comb: opt");
  }
}

// MOE-012: mode 0 (W13) / 2 (W2) dual-path engine; opt / fopt as eng_f's OPT / FOPT
void engf_run(int64_t mode, int64_t opt, int64_t fopt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo,
              torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, int64_t pdl) {
  TORCH_CHECK(ids.numel() <= eng::MAXENT && ids.scalar_type() == at::kInt && ids.is_contiguous(), "engf: ids");
#define ENG_CASEF(M, O, F)                                                                                             \
  if (mode == (M) && opt == (O) && fopt == (F)) {                                                                      \
    eng::launch_engf<M, O, F>(W, gsc, b, ids, (int)lo, inter, yout, ssout, nw1, pdl);                                  \
    return;                                                                                                            \
  }
  @@CASESF@@
#undef ENG_CASEF
  TORCH_CHECK(false, "engf: mode / opt / fopt");
}

// lab-only: {registers, local-memory bytes, static shared bytes} of one instantiation
torch::Tensor engf_attrs(int64_t mode, int64_t opt, int64_t fopt) {
  cudaFuncAttributes a{};
  bool found = false;
#define ENG_CASEF(M, O, F)                                                                                             \
  if (mode == (M) && opt == (O) && fopt == (F)) {                                                                      \
    C10_CUDA_CHECK(cudaFuncGetAttributes(&a, eng::eng_f<M, O, F>));                                                    \
    found = true;                                                                                                      \
  }
  @@CASESF@@
#undef ENG_CASEF
  TORCH_CHECK(found, "engf_attrs: mode / opt / fopt");
  return torch::tensor({(int64_t)a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.sharedSizeBytes}, torch::kInt64);
}
"""

_ENG_CPP = (
    "void eng_run(int64_t variant, int64_t opt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, int64_t lo, "
    "torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, torch::Tensor rmap, torch::Tensor gate, "
    "int64_t gth, int64_t pdl);\n"
    "void comb_run(int64_t copt, torch::Tensor y, torch::Tensor ss, torch::Tensor tw, torch::Tensor nw1, torch::Tensor ids, "
    "int64_t lo, torch::Tensor out, double eps, torch::Tensor gate, int64_t pdl);\n"
    "void engf_run(int64_t mode, int64_t opt, int64_t fopt, torch::Tensor W, torch::Tensor gsc, torch::Tensor b, torch::Tensor ids, "
    "int64_t lo, torch::Tensor inter, torch::Tensor yout, torch::Tensor ssout, torch::Tensor nw1, int64_t pdl);\n"
    "torch::Tensor engf_attrs(int64_t mode, int64_t opt, int64_t fopt);"
)

_ENG_EXT = {}
# the kernel instantiations the extension holds: ENG_CASE(variant, opt, mode) (W13: variant 12 mode 0, W2: variant 212 mode 2)
_ENG_DEFAULT_CASES = "ENG_CASE(12, 537202693, 0) ENG_CASE(212, 805834753, 2)"
# MOE-012: the dual-path (fat-expert) kernels: ENG_CASEF(mode, opt, fopt); opt: the one-tile body's bits (= the champion's), fopt: the two-tile body's
_ENGF_DEFAULT_CASES = "ENG_CASEF(0, 537989125, 0) ENG_CASEF(2, 807407617, 0)"


class _Build(threading.Thread):
    """A JIT build in its own host thread (nvcc runs while the GPU repacks the weights); result() joins it."""

    def __init__(self, fn, *args):
        super().__init__(daemon=True)
        self._fn, self._args, self._val, self._err = fn, args, None, None
        self.start()

    def run(self):
        try:
            self._val = self._fn(*self._args)
        except BaseException as e:  # noqa: BLE001  raised again by result()
            self._err = e

    def result(self):
        self.join()
        if self._err is not None:
            raise self._err
        return self._val


_SIDE_STREAMS = {}


def _side_stream(device):
    """The tail kernel's graph side stream: one per device, made by prepare() (never inside a capture), looked up by kernel_fn."""
    key = (device.type, device.index)
    if key not in _SIDE_STREAMS:
        _SIDE_STREAMS[key] = torch.cuda.Stream(device=device)
    return _SIDE_STREAMS[key]


def _eng_ext(cases=None, casesf=None):
    """cases: eng_k instantiations (default: the champion's pair); casesf: eng_f instantiations (default none: the dual-path kernels have their own
    extension, _engf_ext(), built in its own host thread, so the champion's extension keeps its build time)."""
    cases = _ENG_DEFAULT_CASES if cases is None else cases
    casesf = "" if casesf is None else casesf
    key = (cases, casesf)
    if key not in _ENG_EXT:
        src = _ENG_SRC.replace("@@CASES@@", cases).replace("@@CASESF@@", casesf)
        name = "okc_moe012_" + hashlib.sha1((src + _ENG_CPP).encode()).hexdigest()[:12]
        _ENG_EXT[key] = load_inline(name=name, cpp_sources=_ENG_CPP, cuda_sources=src,
                                    functions=["eng_run", "comb_run", "engf_run", "engf_attrs"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _ENG_EXT[key]


def _engf_ext():
    return _eng_ext(cases="", casesf=_ENGF_DEFAULT_CASES)


# where each 4-bit code (sign, e1, e0, m) of a lane's word goes: (h, q) = (row g / g+8, value q of the 4 per row and mma)
_PLACE = {
    (0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22),
    (1, 0): (21, 14, 13, 12), (1, 1): (5, 30, 29, 28),
    (0, 2): (11, 4, 3, 2), (0, 3): (27, 20, 19, 18),
    (1, 2): (9, 10, 1, 0), (1, 3): (25, 26, 17, 16),
}


def _codes_signfold(codes, sf):
    """[R, K/2] packed E2M1 -> [R, K] codes, with the sign of a negative block scale folded into the block's 16 code signs (the
    scale byte keeps its sign bit, so the original bits stay recoverable; the kernel uses |scale|)."""
    nib = torch.stack([codes & 0xF, codes >> 4], dim=-1).view(codes.shape[0], -1)
    neg = (sf.view(torch.uint8) >> 7).to(torch.uint8)
    return nib ^ (neg.repeat_interleave(16, dim=1) << 3)


def _words(nib, hdim, qdim, out_shape):
    """Pack the codes into each lane's 32-bit words (lossless bit permutation, _PLACE)."""
    word = torch.zeros(out_shape, dtype=torch.int64, device=nib.device)
    for (h, q), pos in _PLACE.items():
        c = nib.select(qdim, q).select(hdim, h)
        for b, p in zip((3, 2, 1, 0), pos):
            word |= ((c >> b) & 1) << p
    return word.to(torch.int32)


def _repack_w13(w13, sf):
    """[E, 8192, 2048] + [E, 8192, 256] -> [E, 128 column blocks, 16 warps (grp, kw), 8 chunks, 1152]: lossless."""
    E = w13.shape[0]
    out = torch.empty((E, 128, 16, 8, 1152), dtype=torch.uint8, device=w13.device)
    for e in range(E):
        s = sf[e].view(torch.uint8)
        nib = _codes_signfold(w13[e], sf[e]).view(2, 128, 2, 2, 8, 8, 8, 4, 4, 4).to(torch.int64)  # mt cb grp h g kw ch t j q
        word = _words(nib, 3, 9, (2, 128, 2, 8, 8, 8, 4, 4))  # mt cb grp g kw ch t j
        out[e, :, :, :, :1024] = word.permute(1, 2, 4, 5, 0, 3, 6, 7).contiguous().view(torch.uint8).view(128, 16, 8, 1024)
        out[e, :, :, :, 1024:] = s.view(2, 128, 2, 2, 8, 8, 8, 4).permute(1, 2, 5, 6, 4, 7, 3, 0).contiguous().view(128, 16, 8, 128)
    return out


def _repack_w2(w2, sf):
    """[E, 4096, 2048] + [E, 4096, 256] -> [E, 128 row blocks, 16 K slices, 4 chunks, 1152]: lossless."""
    E = w2.shape[0]
    out = torch.empty((E, 128, 16, 4, 1152), dtype=torch.uint8, device=w2.device)
    for e in range(E):
        s = sf[e].view(torch.uint8)
        nib = _codes_signfold(w2[e], sf[e]).view(128, 2, 2, 8, 16, 4, 4, 4, 4).to(torch.int64)  # ub mt h g kw ch t j q
        word = _words(nib, 2, 8, (128, 2, 8, 16, 4, 4, 4))  # ub mt g kw ch t j
        out[e, :, :, :, :1024] = word.permute(0, 3, 4, 1, 2, 5, 6).contiguous().view(torch.uint8).view(128, 16, 4, 1024)
        out[e, :, :, :, 1024:] = s.view(128, 2, 2, 8, 16, 4, 4).permute(0, 4, 5, 3, 6, 2, 1).contiguous().view(128, 16, 4, 128)
    return out


def _engine_state(weights, start, count):
    sl = slice(start, start + count)
    dev = weights["w13"].device
    st = {
        "w13": _repack_w13(weights["w13"][sl], weights["w13_sf"][sl]),
        "w2": _repack_w2(weights["w2"][sl], weights["w2_sf"][sl]),
        "gs13": (weights["w13_gs"][sl].float() * 2.0 ** 112).contiguous(),
        "gs2": (weights["w2_gs"][sl].float() * 2.0 ** 112).contiguous(),
        "nw1": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "inter": torch.zeros((ENGINE_MAX_BS * TOP_K, 4096), dtype=torch.bfloat16, device=dev),
        "y": torch.zeros((ENGINE_MAX_BS * TOP_K, 4096), dtype=torch.float32, device=dev),
        "ss": torch.zeros((ENGINE_MAX_BS * TOP_K, 128), dtype=torch.float32, device=dev),
        "rmap": torch.zeros((ENGINE_MAX_BS * TOP_K,), dtype=torch.int32, device=dev),
        "gate": torch.zeros((32,), dtype=torch.int32, device=dev),  # lab-only W13 -> W2 progress counter: unused in the shipped config
        "nogate": torch.zeros((0,), dtype=torch.int32, device=dev),  # the combine gets this one: no reset store
    }
    return st


# n-tiles (token group size / 8) of the engine kernels per batch size; experts with more routes run as several groups (their
# weights stream once per group). NT 1 beat NT 2 at every bs 8-32 (lab/micro/moe002_nt_sweep.py: bs 16 96 vs 103 us, bs 32 138
# vs 154 us): the one-n-tile kernel's decode keeps up with the stream better than the extra bytes of the split hot experts cost.
ENGINE_NT = {bs: 1 for bs in range(1, ENGINE_MAX_BS + 1)}
W2_VARIANT = 200  # eng<2> (100: v2's eng<1>)


ENG_OPT13, ENG_OPT2, ENG_COPT = 537202693, 805834753, 7  # eng_k OPT of the W13 and the W2 kernel, comb_k COPT (see the kernels)
ENG_GTH = 0  # lab-only gate toggles are off: `gate` is never touched


# MOE-012: batch sizes from FAT_MIN_BS up run the dual-path kernels (virtual experts of up to 16 routes; a unit with more than 8 routes runs the
# two-tile body, the others eng_k's one-tile body); below it the engine is moe_v13's. Chosen offline from the lab's measurements.
FAT_MIN_BS = 9  # a token routes to an expert at most once, so with bs <= 8 no expert has more than 8 routes: no fat unit can occur
ENGF_OPT13, ENGF_FOPT13, ENGF_OPT2, ENGF_FOPT2 = 537989125, 0, 807407617, 0


def _engine_fn(data, st, nt=None, opt13=None, opt2=None, copt=None, out=None, fat=None):
    x = data["hidden_states"]
    if not x.is_contiguous():
        x = x.contiguous()
    ids = data["topk_ids"]
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    tw = data["topk_weights"]
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.to(torch.float32).contiguous()
    bs = x.shape[0]
    lo = data["config"]["local_start"]
    nt = nt or ENGINE_NT[bs]
    if fat is None:
        fat = bs >= FAT_MIN_BS
    if fat:  # fat: True (the shipped dual-path kernels) or a lab tuple (extension, opt13, fopt13, opt2, fopt2[, champion extension]); opt 0 = eng_k
        ext, o13, f13, o2, f2, *rest = fat if isinstance(fat, tuple) else (_engf_ext(), ENGF_OPT13, ENGF_FOPT13, ENGF_OPT2, ENGF_FOPT2)
        base = rest[0] if rest else _eng_ext()  # the champion's extension (eng_k, comb)
        if o13:
            ext.engf_run(0, o13, f13, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], 0)
        else:
            base.eng_run(nt * 10 + 2, ENG_OPT13, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], st["rmap"],
                         st["gate"], ENG_GTH, 0)
        if o2:
            ext.engf_run(2, o2, f2, st["w2"], st["gs2"], st["inter"], ids, lo, st["inter"], st["y"], st["ss"], st["nw1"], 1)
        else:
            base.eng_run(W2_VARIANT + nt * 10 + 2, ENG_OPT2, st["w2"], st["gs2"], st["inter"], ids, lo, st["inter"], st["y"], st["ss"], st["nw1"],
                         st["rmap"], st["gate"], ENG_GTH, 1)
    else:
        base = _eng_ext()
        base.eng_run(nt * 10 + 2, ENG_OPT13 if opt13 is None else opt13, st["w13"], st["gs13"], x, ids, lo, st["inter"], st["y"],
                     st["ss"], st["nw1"], st["rmap"], st["gate"], ENG_GTH, 0)
        base.eng_run(W2_VARIANT + nt * 10 + 2, ENG_OPT2 if opt2 is None else opt2, st["w2"], st["gs2"], st["inter"], ids, lo,
                     st["inter"], st["y"], st["ss"], st["nw1"], st["rmap"], st["gate"], ENG_GTH, 1)
    if out is None:
        out = torch.empty((bs, 4096), dtype=torch.bfloat16, device=x.device)
    base.comb_run(ENG_COPT if copt is None else copt, st["y"], st["ss"], tw, st["nw1"], ids, lo, out, POST_NORM_EPS, st["nogate"], 1)
    return out


# ============================================================================================= MOE-003 lane
HID = 4096
LANE_MIN_BS = ENGINE_MAX_BS + 1  # bs >= LANE_MIN_BS: this lane; below: MOE-002's NVFP4 stream engine (cut: MOE-009)
LANE_MAX_BS = 512    # route tables hold bs * 8 <= 4096 routes: larger batches run in chunks of 512 tokens
CHUNK_ENGINE_MAX = 16  # MOE-009: a last chunk of at most this many tokens runs on the engine (chosen offline)
LANE_EXPERTS = (0, 32)
LANE_LAG = 12     # the lane's tile list: W2 tiles of rank q trail the W13 tiles of rank q by this many ranks (>= 32: all W13, then all W2)

_M3_CUDA_SRC = r"""
#ifndef M3_KERNELS_ONLY
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#endif
#include <cuda.h>
#include <cudaTypedefs.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define DEV __device__ __forceinline__

namespace m3 {
constexpr int KDIM = 4096, KC = 128, NKS = KDIM / KC;      // 32 stages of 128 k per tile
constexpr int CODE_B = 16384, SC_B = 2048, STAGE_B = CODE_B + SC_B;
constexpr int NW = 6;                                        // ring slots (weights + activation rows)
constexpr int XSLOT = 16384;                                 // 2 x (64 rows x 128 B) SW128 atoms
constexpr int NCW = 8;                                       // consumer warps = 2 warpgroups
constexpr int NTHR = 384;
#ifndef M3_TMAX
#define M3_TMAX 64
#endif
#ifndef M3_NREG_CONS
#define M3_NREG_CONS 232
#endif
#ifndef M3_NREG_PROD
#define M3_NREG_PROD 40
#endif
constexpr int TMAX = M3_TMAX;                                // tokens per tile (wgmma N <= 64)
constexpr int MAXR = 32768;                                  // routes per call (bs <= 4096; PF-001: was 4096)
constexpr int RCH = 4096;                                    // PF-001: routes per pass of the route kernels
constexpr int OFF_W = 0;
constexpr int OFF_X = NW * STAGE_B;                          // 110592 = 108 KB (1024-aligned)
constexpr int OFF_STG = OFF_X + NW * XSLOT;
constexpr int OFF_HDR = OFF_STG + NCW * 512;
constexpr int OFF_BAR = OFF_HDR + NW * 64;                   // full[NW], empty[NW], hdr-ready[NW]
constexpr int OFF_XD = OFF_BAR + 3 * NW * 8;                 // the consumers' 'first tile's x rows are in the ring' barrier (8 warp arrivals)
constexpr int OFF_TAB = OFF_XD + 16;
// int tables: global workspace and smem copy share offsets 0..T_CTR-1
constexpr int T_CNT = 0, T_OFF = 32, T_ORD = 65, T_P13 = 97, T_P2 = 130, T_N13 = 163, T_N2 = 164, T_CTR = 165,
              T_GCNT = 166;
constexpr int T_DONE = 168;                                  // global only: W13 tiles done per expert
constexpr int T_G13 = 168, T_G2 = 200, T_SMEM = 400;         // smem only: global scale x 128 per expert
constexpr int T_SEGS = 256, T_SEGK = 321, T_NTOT = 385;      // tile list as segments: prefix sums [65], (kind << 8 | rank) [64], total [1]
constexpr int SMEM = OFF_TAB + T_SMEM * 4 + 1024;
constexpr int F_ONLY13 = 1, F_NOLOAD = 4, F_PRINT = 8, F_PDL = 16;

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int cnt) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t ph) {
  asm volatile("{\n .reg .pred p;\n LAB_WAIT:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra LAB_WAIT;\n}\n"
               ::"r"(bar), "r"(ph) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEV void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\n" ::: "memory"); }
DEV void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
DEV int ld_acquire(const int* p) {
  int v;
  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
template <int R> DEV void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(R)); }
template <int R> DEV void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(R)); }
// K-major operand, 128 B rows with the 128 B swizzle, 8-row groups 1024 B apart
DEV uint64_t desc_sw128(uint32_t saddr) {
  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
template <int N> DEV void wgmma_rs(float* d, const uint32_t (&a)[4], uint64_t b);
@@WGMMA_RS@@
DEV void mma16816(float* d, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void ldsm_x4(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
DEV void ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
template <int NR> DEV void fence_acc(float (&a)[NR]) {
#pragma unroll
  for (int i = 0; i < NR; ++i) asm volatile("" : "+f"(a[i])::"memory");
}
DEV void stsm_x4_t(uint32_t a, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n"
               ::"r"(a), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {
  uint32_t d;
  asm("prmt.b32 %0, %1, %2, %3;\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
  return d;
}
DEV void bar_consumers() { asm volatile("bar.sync 1, 256;\n" ::: "memory"); }
DEV uint32_t u4w(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
DEV uint32_t bfmul(uint32_t a, __nv_bfloat162 b) {
  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), b);
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV uint32_t pack2(float lo, float hi) {
  __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<uint32_t*>(&r);
}
DEV float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }

// One A fragment (16 rows x 16 k of an m16 / wgmma m64 warp slice) from the lane's packed word q and its block scales
// S = (row g, row g + 8) as bf16 scale x 2^119. MOE-004: MOE-002's 9-op word layout (_PLACE; was 11 ops: 6 LOP3 + 5 shifts):
// R0 = q & M, R1 = rotr(q, 6) & M, R2 = (q << 4) & M, R3 = ((q << 6) & 0x80C080C0) | ((q >> 2) & 0x01000100), M = 0x81C081C0
// (5 LOP3 + 4 shifts, the minimum for this bf16 target: lab/board/MOE-004/log.md). bf16 with the magnitude at [8:6] = e2m1 x 2^-126.
DEV void decode(uint32_t q, uint32_t S, uint32_t (&a)[4]) {
  const uint32_t r0 = q & 0x81C081C0u;
  const uint32_t r1 = __funnelshift_r(q, q, 6) & 0x81C081C0u;
  const uint32_t r2 = (q << 4) & 0x81C081C0u;
  const uint32_t r3 = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);
  const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&S);
  const __nv_bfloat162 slo = __low2bfloat162(s2), shi = __high2bfloat162(s2);
  a[0] = bfmul(r0, slo);
  a[1] = bfmul(r1, shi);
  a[2] = bfmul(r2, slo);
  a[3] = bfmul(r3, shi);
}
// The two block scales (rows g, g + 8) of one k16 step as bf16x2 scale x 2^119. A scale word holds the bytes of steps 2p (bytes
// 0, 2) and 2p + 1 (bytes 1, 3). Fast build: positive normal E4M3, one shift-add puts the exponent bias in. M3_GEN build (any
// E4M3: the repack folds a negative scale's sign into its block's 16 code signs and keeps the byte): |scale| -> bf16 bits
// (b & 0x7F) << 4 = scale x 2^-120, exact also for zero and subnormal scales, then x 2^127 x 2^112 by two exact HMUL2.
__device__ uint32_t g_m3_mul16 = 16u;  // the scale decode's x16 as a run-time value: ptxas emits an IMAD, not a LEA
DEV uint32_t scale_bits(uint32_t sw4, int hh, uint32_t m16) {
#ifdef M3_GEN
  const uint32_t b = (hh ? prmt(sw4, 0u, 0x4341u) : sw4) & 0x007F007Fu;
  return bfmul(bfmul(b << 4, __floats2bfloat162_rn(0x1p127f, 0x1p127f)), __floats2bfloat162_rn(0x1p112f, 0x1p112f));
#else
  const uint32_t sbits = hh ? prmt(sw4, 0u, 0x4341u) : (sw4 & 0x00FF00FFu);
  return sbits * m16 + 0x77807780u;
#endif
}
// the 8 fragments of one 64-k half stage (4 k16 steps x the warp's 2 m64 blocks): f[step * 2 + block]
template <int H> DEV void decode_half(uint32_t (&f)[8][4], const uint4 (&cw)[4], const uint4& sw, uint32_t m16) {
#pragma unroll
  for (int st = 0; st < 4; ++st) {
    const int pp = 2 * H + (st >> 1), hh = st & 1;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
      const uint32_t qw = u4w(cw[pp], hh * 2 + blk);
      const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + blk);
      decode(qw, scale_bits(sw4, hh, m16), f[st * 2 + blk]);
    }
  }
}

// k16 step ST of a stage: the fragments of the warp's two m-blocks
template <int ST> DEV void decode_step(uint32_t (&f0)[4], uint32_t (&f1)[4], const uint4 (&cw)[4], const uint4& sw0,
                                       const uint4& sw1, uint32_t m16) {
  constexpr int pp = ST >> 1, hh = ST & 1;
  const uint4& sw = pp < 2 ? sw0 : sw1;
#pragma unroll
  for (int blk = 1; blk >= 0; --blk) {
    const uint32_t qw = u4w(cw[pp], hh * 2 + blk);
    const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + blk);
    decode(qw, scale_bits(sw4, hh, m16), blk ? f1 : f0);
  }
}

struct GemmP {
  int bs;
  const uint8_t* w13p;
  const uint8_t* w2p;
  const uint8_t* c13p;  // MOE-011: the cold tiles' copies (engine words in lane-tile stages)
  const uint8_t* c2p;
  const __nv_bfloat16* x;
  __nv_bfloat16* xs;
  __nv_bfloat16* inter;
  __nv_bfloat16* y;
  int* ws;
  const int* rt;
  const float* g13;
  const float* g2;
  int flags;
};
// MOE-011 (lab-only A/B switch, compiled in by -DM11_KNOB only): 0 = the lane's own n8 / n16 path, 1 = the engine-layout cold path
#ifdef M11_KNOB
__device__ int g_m11_cold = 1;
#define M11_COLD_ON (*reinterpret_cast<volatile const int*>(&g_m11_cold) != 0)
#else
#define M11_COLD_ON true
#endif
struct TMaps {
  CUtensorMap m[8];  // x_sorted (N = 8, 16, 32, 64), then inter
};

struct Tile {
  int kind, e, cb, rbase, tcnt, nt, gsc;
};
DEV Tile tile_of(const int* tab, int tile, int n13) {
  Tile t;
  int j = 0;
  while (tab[T_SEGS + j + 1] <= tile) ++j;
  const int kq = tab[T_SEGK + j];
  t.kind = kq >> 8;
  t.e = tab[T_ORD + (kq & 255)];
  const int li = tile - tab[T_SEGS + j];
  const int T = tab[T_CNT + t.e];
  const int nch = (T + TMAX - 1) / TMAX;
  t.cb = li / nch;
  const int ch = li - t.cb * nch;
  const int t0 = ch * T / nch, t1 = (ch + 1) * T / nch;
  t.tcnt = t1 - t0;
  t.rbase = tab[T_OFF + t.e] + t0;
  const int n8 = (t.tcnt + 7) >> 3;
  // n8 tiles 1 / 2: mma.sync; 4 / 8: RS wgmma N 32 / 64 (two wgmma widths per function keep ptxas from serializing them)
  t.nt = n8 <= 1 ? 1 : n8 <= 2 ? 2 : n8 <= 4 ? 4 : 8;
  t.gsc = t.kind ? tab[T_G2 + t.e] : tab[T_G13 + t.e];
  return t;
}

// MOE-008: L2 prefetch of this CTA's slice of x (the slices of all CTAs are the whole [bs, 4096] matrix) and of the two global-scale
// tables, issued before griddepcontrol.wait: the route kernel is still running, so the start-up's x loads find them in L2.
DEV void pf_issue(const GemmP& p) {
  if (threadIdx.x != 0) return;
  const size_t total = (size_t)p.bs * KDIM * 2;
  const size_t per = (((total + gridDim.x - 1) / gridDim.x) + 127) & ~(size_t)127;
  const size_t off = (size_t)blockIdx.x * per;
  if (off < total) {
    const size_t n = per < total - off ? per : total - off;
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(reinterpret_cast<const char*>(p.x) + off), "r"((uint32_t)n) : "memory");
  }
  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p.g13));
  asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p.g2));
}

// MOE-008: the consumers' start-up, everything in flight together. The first tile of CTA b is tile b (producer_w), so its rows are known from
// the smem table right after the barrier: (1) if it is a W13 tile, its activation rows for the ring's first NW stages go straight into the ring
// (cp.async to the SW128 positions the TMA boxes would use; the x producer is told by the OFF_XD barrier: those stages need neither the global
// gather barrier nor TMA); (2) this CTA's rows of x_sorted for all later TMA loads (up to 4 rows per CTA in registers, the rest in a loop);
// (3) the gather's release. Rows beyond the tile's token count are left stale: they only feed accumulator columns the epilogue drops.
DEV void consumer_prologue(const GemmP& p, uint8_t* smem, const int* tab, const int ct) {
  const uint32_t sb = smem_u32(smem);
  const int R = tab[T_OFF + 32];
  Tile t = {-1, 0, 0, 0, 0, 1, 0};
  if ((int)blockIdx.x < tab[T_NTOT]) t = tile_of(tab, (int)blockIdx.x, 0);
  const bool direct = t.kind == 0;
  if (direct) {
    const int per_stage = t.tcnt * 16;
    int tok[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = ct + it * 256;
      tok[it] = idx < per_stage ? p.rt[t.rbase + (idx >> 4)] : 0;
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int idx = ct + it * 256;
      if (idx < per_stage) {
        const int row = idx >> 4, bc = idx & 15, b = bc >> 3, c = bc & 7;
        const __nv_bfloat16* src = p.x + (size_t)tok[it] * KDIM + b * 64 + c * 8;
        const uint32_t dst0 = sb + OFF_X + b * 8192 + row * 128 + ((c ^ (row & 7)) << 4);
#pragma unroll
        for (int ks = 0; ks < NW; ++ks)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst0 + ks * XSLOT), "l"(src + ks * KC) : "memory");
      }
    }
  }
  uint4 ga[4], gb[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int r = blockIdx.x + j * gridDim.x;
    if (r < R) {
      const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)p.rt[r] * KDIM);
      ga[j] = src[ct];
      gb[j] = src[ct + 256];
    }
  }
  if (direct) {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if ((threadIdx.x & 31) == 0) mbar_arrive(sb + OFF_XD);
  }
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int r = blockIdx.x + j * gridDim.x;
    if (r < R) {
      uint4* dst = reinterpret_cast<uint4*>(p.xs + (size_t)r * KDIM);
      dst[ct] = ga[j];
      dst[ct + 256] = gb[j];
    }
  }
  for (int r = blockIdx.x + 4 * gridDim.x; r < R; r += gridDim.x) {
    const uint4* src = reinterpret_cast<const uint4*>(p.x + (size_t)p.rt[r] * KDIM);
    uint4* dst = reinterpret_cast<uint4*>(p.xs + (size_t)r * KDIM);
    const uint4 a = src[ct], b = src[ct + 256];
    dst[ct] = a;
    dst[ct + 256] = b;
  }
  fence_proxy_async_global();
  bar_consumers();
  if (ct == 0) red_release_add(p.ws + T_GCNT, 1);
}

// thread 0: tiles (dynamic, hot experts first), stage headers, the weight stream (one 18 KB bulk copy per stage)
DEV void producer_w(const GemmP& p, uint8_t* smem, const int* tab) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8, HDRR = EMPTY + NW * 8;
  const int ntot = tab[T_NTOT];  // the tail kernel's tiles (the last ones of the list) are cut off by the route kernel
  uint32_t s = 0;
  const bool m11_cold = M11_COLD_ON;  // MOE-011 (a constant outside the lab's knob build)
  int tile = (int)blockIdx.x;    // the first wave is static: CTA b starts with tile b, its x rows are filled by the consumers
  while (tile < ntot) {
    int nxt = 0;
    
    const Tile t = tile_of(tab, tile, 0);
    const bool cold = m11_cold && t.nt <= 2;  // MOE-011: a cold tile streams its stages from the cold copy (same [e][tile][ks] shape)
    const uint8_t* wsrc = (cold ? (t.kind ? p.c2p : p.c13p) : (t.kind ? p.w2p : p.w13p)) + (size_t)(t.e * (t.kind ? 16 : 32) + t.cb) * NKS * STAGE_B;
    for (int ks = 0; ks < NKS; ++ks) {
      // the next tile: drawn LATE, in finishing order (list scheduling); the atomic's round trip hides behind the last stages
      if (ks == NKS - 6) nxt = atomicAdd(p.ws + T_CTR, 1) + (int)gridDim.x;
      const int slot = (int)(s % NW);
      if (s >= NW) mbar_wait(EMPTY + slot * 8, ((s / NW) - 1) & 1);
      int* h = reinterpret_cast<int*>(smem + OFF_HDR + slot * 64);
      h[0] = t.kind; h[1] = t.e; h[2] = t.cb; h[3] = t.rbase; h[4] = t.tcnt; h[5] = t.nt; h[6] = ks; h[8] = t.gsc;
      mbar_arrive(HDRR + slot * 8);
      if (p.flags & F_NOLOAD) {
        mbar_arrive(FULL + slot * 8);
      } else {
        mbar_expect_tx(FULL + slot * 8, STAGE_B);
        bulk_g2s(sb + OFF_W + slot * STAGE_B, wsrc + (size_t)ks * STAGE_B, STAGE_B, FULL + slot * 8);
      }
      ++s;
    }
    tile = nxt;
  }
  const int slot = (int)(s % NW);
  if (s >= NW) mbar_wait(EMPTY + slot * 8, ((s / NW) - 1) & 1);
  reinterpret_cast<volatile int*>(smem + OFF_HDR + slot * 64)[0] = -1;
  mbar_arrive(HDRR + slot * 8);
  mbar_arrive(FULL + slot * 8);
}

// thread 32: the activation rows of each stage, two 2-D TMA boxes {64 k, N rows} (SW128) from x_sorted (W13) or inter (W2)
DEV void producer_x(const GemmP& p, const TMaps& tm, uint8_t* smem, const int* tab) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + OFF_BAR, HDRR = FULL + 2 * NW * 8;
  uint32_t s = 0;
  bool gathered = false;
  while (true) {
    const int slot = (int)(s % NW);
    mbar_wait(HDRR + slot * 8, (s / NW) & 1);
    const volatile int* h = reinterpret_cast<const volatile int*>(smem + OFF_HDR + slot * 64);
    const int kind = h[0];
    if (kind < 0) {
      mbar_arrive(FULL + slot * 8);
      break;
    }
    const int e = h[1], rbase = h[3], nt = h[5], ks = h[6];
    if (p.flags & F_NOLOAD) {
      mbar_arrive(FULL + slot * 8);
      ++s;
      continue;
    }
    if (s < (uint32_t)NW && kind == 0) {  // the first tile's first stages: the consumers copied the activation rows into this slot
      if (s == 0) mbar_wait(sb + OFF_XD, 0);
      mbar_arrive(FULL + slot * 8);
      ++s;
      continue;
    }
    if (kind == 0) {
      if (!gathered) {  // every CTA's share of x_sorted is written (generic stores -> this TMA's async proxy)
        while (ld_acquire(p.ws + T_GCNT) < (int)gridDim.x) __nanosleep(64);
        fence_proxy_async_global();
        gathered = true;
      }
    } else if (ks == 0) {  // W2 tile: its expert's inter rows are complete
      const int T = tab[T_CNT + e];
      const int need = 32 * ((T + TMAX - 1) / TMAX);
      while (ld_acquire(p.ws + T_DONE + e) < need) __nanosleep(128);
      fence_proxy_async_global();
    }
    const int mi = nt == 1 ? 0 : nt == 2 ? 1 : nt == 4 ? 2 : 3;  // box rows 8 / 16 / 32 / 64
    const CUtensorMap* map = &tm.m[(kind ? 4 : 0) + mi];
    const uint32_t xdst = sb + OFF_X + slot * XSLOT;
    mbar_expect_tx(FULL + slot * 8, (uint32_t)nt * 2048u);
    tma2d(xdst, map, FULL + slot * 8, ks * KC, rbase);
    tma2d(xdst + 8192, map, FULL + slot * 8, ks * KC + 64, rbase);
    ++s;
  }
}

template <int NT>
DEV void run_tile(const GemmP& p, uint8_t* smem, uint32_t& s, const int wgc, const int q, const int lane) {
  constexpr int N = NT * 8, NR = N / 2;
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8;
  int slot = (int)(s % NW);
  const int* h0 = reinterpret_cast<const int*>(smem + OFF_HDR + slot * 64);
  const int kind = h0[0], e = h0[1], cb = h0[2], rbase = h0[3], tcnt = h0[4];
  const float gsc = __int_as_float(h0[8]);
  const int cwi = wgc * 4 + q;
  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);
  float acc0[NR], acc1[NR];
#pragma unroll
  for (int i = 0; i < NR; ++i) acc0[i] = acc1[i] = 0.f;
  const uint8_t* cwp = smem + OFF_W + cwi * 2048 + lane * 16;
  const uint8_t* swp = smem + OFF_W + CODE_B + cwi * 256 + (lane >> 2) * 32;
  uint32_t fa[8][4], fb[8][4];
  int prev = -1;
  if constexpr (NT <= 2) {
    // small tiles: mma.sync m16n8k16 per fragment (no warpgroup sync, no fixed wgmma cost); B fragments by ldmatrix from the
    // SW128 stage (row t's 16 B chunk c at c ^ (t & 7)): conflict-free
    const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;
    const int bt = NT == 1 ? lt : 8 * lp + lt;  // this lane's ldmatrix row (token)
    for (int ks = 0; ks < NKS; ++ks) {
      if (ks) {
        slot = (int)(s % NW);
        mbar_wait(FULL + slot * 8, (s / NW) & 1);
      }
      const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * STAGE_B);
      uint4 cw[4];
#pragma unroll
      for (int i = 3; i >= 0; --i) cw[i] = cw4[i * 32];
      const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B);
      const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B + 16);
      const uint32_t xrow = sb + OFF_X + slot * XSLOT + bt * 128;
#define M3_STEP(ST)                                                                                      \
      {                                                                                                  \
        uint32_t f0[4], f1[4];                                                                           \
        decode_step<ST>(f0, f1, cw, sw0, sw1, m16);                                                      \
        const uint32_t xa = xrow + (ST >> 2) * 8192 + ((((ST & 3) * 2 + lh) ^ lt) << 4);                \
        float* a0 = acc0;                                                                                \
        float* a1 = acc1;                                                                                \
        if (NT == 1) {                                                                                   \
          uint32_t b0, b1;                                                                               \
          ldsm_x2(b0, b1, xa);                                                                           \
          mma16816(a0, f0, b0, b1);                                                                      \
          mma16816(a1, f1, b0, b1);                                                                      \
        } else {                                                                                         \
          uint32_t b[4];                                                                                 \
          ldsm_x4(b, xa);                                                                                \
          mma16816(a0, f0, b[0], b[1]);                                                                  \
          mma16816(a1, f1, b[0], b[1]);                                                                  \
          mma16816(a0 + 4, f0, b[2], b[3]);                                                              \
          mma16816(a1 + 4, f1, b[2], b[3]);                                                              \
        }                                                                                                \
      }
      M3_STEP(0) M3_STEP(1) M3_STEP(2) M3_STEP(3) M3_STEP(4) M3_STEP(5) M3_STEP(6) M3_STEP(7)
#undef M3_STEP
      __syncwarp();
      if (lane == 0) mbar_arrive(EMPTY + slot * 8);
      ++s;
    }
  } else
  {
  for (int ks = 0; ks < NKS; ++ks) {
    if (ks) {
      slot = (int)(s % NW);
      mbar_wait(FULL + slot * 8, (s / NW) & 1);
    }
    {
      const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * STAGE_B);
      uint4 cw[4];
#pragma unroll
      for (int i = 0; i < 4; ++i) cw[i] = cw4[i * 32];
      const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B);
      const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * STAGE_B + 16);
      const uint32_t xb = sb + OFF_X + slot * XSLOT;
      decode_half<0>(fa, cw, sw0, m16);
      wgmma_fence();
      const uint64_t d0 = desc_sw128(xb);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        wgmma_rs<N>(acc0, fa[st * 2], d0 + 2 * st);
        wgmma_rs<N>(acc1, fa[st * 2 + 1], d0 + 2 * st);
      }
      wgmma_commit();
      wgmma_wait<1>();  // the previous half (previous stage's second) is done: release its slot
      if (prev >= 0) {
        __syncwarp();
        if (lane == 0) mbar_arrive(EMPTY + prev * 8);
      }
      decode_half<1>(fb, cw, sw1, m16);
      wgmma_fence();
      const uint64_t d1 = desc_sw128(xb + 8192);
#pragma unroll
      for (int st = 0; st < 4; ++st) {
        wgmma_rs<N>(acc0, fb[st * 2], d1 + 2 * st);
        wgmma_rs<N>(acc1, fb[st * 2 + 1], d1 + 2 * st);
      }
      wgmma_commit();
      wgmma_wait<1>();  // this stage's first half is done: fa is free again
      prev = slot;
    }
    ++s;
  }
  wgmma_wait<0>();
  fence_acc(acc0);
  fence_acc(acc1);
  __syncwarp();
  if (lane == 0) mbar_arrive(EMPTY + prev * 8);
  }
  const uint32_t stg = sb + OFF_STG + cwi * 512;
  const uint8_t* stgp = smem + OFF_STG + cwi * 512;
  if (kind == 0) {
    // W13: block b's rows g / g + 8 = gate / up of inter col cb*128 + (8 wgc + 4 b + q) * 8 + g
#pragma unroll
    for (int jp = 0; jp < (NT + 1) / 2; ++jp) {
      uint32_t v[4];
#pragma unroll
      for (int jj = 0; jj < 2; ++jj)
#pragma unroll
        for (int b = 0; b < 2; ++b) {
          const int j = 2 * jp + jj, jc = j < NT ? j : 0;
          uint32_t r = 0u;
          if (j < NT) {
            const float g0 = (b ? acc1[4 * jc] : acc0[4 * jc]) * gsc, g1 = (b ? acc1[4 * jc + 1] : acc0[4 * jc + 1]) * gsc;
            const float u0 = (b ? acc1[4 * jc + 2] : acc0[4 * jc + 2]) * gsc;
            const float u1 = (b ? acc1[4 * jc + 3] : acc0[4 * jc + 3]) * gsc;
            r = pack2(silu(g0) * u0, silu(g1) * u1);
          }
          v[jj * 2 + b] = r;
        }
      {
        const int m = lane >> 3, tl = 8 * (m >> 1) + (lane & 7), hf = m & 1;
        stsm_x4_t(stg + tl * 32 + ((hf ^ ((tl >> 2) & 1)) << 4), v[0], v[1], v[2], v[3]);
      }
      __syncwarp();
      {
        const int tl = lane >> 1, hf = lane & 1, tok = 16 * jp + tl;
        if (tok < tcnt) {
          const uint4 val = *reinterpret_cast<const uint4*>(stgp + tl * 32 + ((hf ^ ((tl >> 2) & 1)) << 4));
          *reinterpret_cast<uint4*>(p.inter + (size_t)(rbase + tok) * KDIM + cb * 128 + (8 * wgc + 4 * hf + q) * 8) = val;
        }
      }
      __syncwarp();
    }
    // publish: these generic stores -> the W2 tiles' TMA (async proxy) on other SMs
    fence_proxy_async_global();
    bar_consumers();
    if (wgc == 0 && q == 0 && lane == 0) red_release_add(p.ws + T_DONE + e, 1);
  } else {
    // W2: y[route][cb*256 + (8 wgc + 4 b + q) * 16 + 8 hr + g]
#pragma unroll
    for (int j = 0; j < NT; ++j) {
      const uint32_t v0 = pack2(acc0[4 * j] * gsc, acc0[4 * j + 1] * gsc);
      const uint32_t v1 = pack2(acc0[4 * j + 2] * gsc, acc0[4 * j + 3] * gsc);
      const uint32_t v2 = pack2(acc1[4 * j] * gsc, acc1[4 * j + 1] * gsc);
      const uint32_t v3 = pack2(acc1[4 * j + 2] * gsc, acc1[4 * j + 3] * gsc);
      {
        const int m = lane >> 3, i = lane & 7;
        stsm_x4_t(stg + i * 64 + ((m ^ ((i >> 1) & 3)) << 4), v0, v1, v2, v3);
      }
      __syncwarp();
      {
        const int i = lane >> 2, qq = lane & 3, tok = 8 * j + i;
        if (tok < tcnt) {
          const uint4 val = *reinterpret_cast<const uint4*>(stgp + i * 64 + ((qq ^ ((i >> 1) & 3)) << 4));
          *reinterpret_cast<uint4*>(p.y + (size_t)(rbase + tok) * KDIM + cb * 256 + (8 * wgc + 4 * (qq >> 1) + q) * 16 +
                                    (qq & 1) * 8) = val;
        }
      }
      __syncwarp();
    }
  }
}

// MOE-011: a cold tile (<= 16 tokens) on the engine-layout stage: warp cwi = row group cwi, lane (g, t); per chunk 2 x 16 B of words
// (m-tile a / b), 1 scale word (bytes: a row g, b row g, a row g + 8, b row g + 8), B = token g (+ 8 n) at k 16 t .. 16 t + 15 of the
// chunk (2 x 16 B of the SW128 box). Word j of a quad pairs with B values k 16 t + 4 j .. + 3 (the engine's quad_mma order).
template <int NT>
DEV void run_cold(const GemmP& p, uint8_t* smem, uint32_t& s, const int wgc, const int q, const int lane) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NW * 8;
  int slot = (int)(s % NW);
  const int* h0 = reinterpret_cast<const int*>(smem + OFF_HDR + slot * 64);
  const int kind = h0[0], e = h0[1], cb = h0[2], rbase = h0[3], tcnt = h0[4];
  const float gsc = __int_as_float(h0[8]);
  const int cwi = wgc * 4 + q, g = lane >> 2, t = lane & 3;
  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);
  float acc0[NT][4], acc1[NT][4];
#pragma unroll
  for (int n = 0; n < NT; ++n)
#pragma unroll
    for (int i = 0; i < 4; ++i) acc0[n][i] = acc1[n][i] = 0.f;
  const uint8_t* wq = smem + OFF_W + cwi * 2304 + lane * 16;
  const uint8_t* wsc = smem + OFF_W + cwi * 2304 + 1024 + lane * 4;
  const uint8_t* xr0 = smem + OFF_X + g * 128 + (((2 * t) ^ g) << 4);
  const uint8_t* xr1 = smem + OFF_X + g * 128 + (((2 * t + 1) ^ g) << 4);
  for (int ks = 0; ks < NKS; ++ks) {
    if (ks) {
      slot = (int)(s % NW);
      mbar_wait(FULL + slot * 8, (s / NW) & 1);
    }
#pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
      const uint4 qa = *reinterpret_cast<const uint4*>(wq + slot * STAGE_B + ch * 1152);
      const uint4 qb = *reinterpret_cast<const uint4*>(wq + slot * STAGE_B + ch * 1152 + 512);
      const uint32_t sc = *reinterpret_cast<const uint32_t*>(wsc + slot * STAGE_B + ch * 1152);
      uint4 xa[NT], xb[NT];
#pragma unroll
      for (int n = 0; n < NT; ++n) {
        xa[n] = *reinterpret_cast<const uint4*>(xr0 + slot * XSLOT + ch * 8192 + n * 1024);
        xb[n] = *reinterpret_cast<const uint4*>(xr1 + slot * XSLOT + ch * 8192 + n * 1024);
      }
      const uint32_t Sa = scale_bits(sc, 0, m16), Sb = scale_bits(sc, 1, m16);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t fa[4], fb[4];
        decode(u4w(qb, j), Sb, fb);
        decode(u4w(qa, j), Sa, fa);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
          const uint32_t b0 = j == 0 ? xa[n].x : j == 1 ? xa[n].z : j == 2 ? xb[n].x : xb[n].z;
          const uint32_t b1 = j == 0 ? xa[n].y : j == 1 ? xa[n].w : j == 2 ? xb[n].y : xb[n].w;
          mma16816(acc1[n], fb, b0, b1);
          mma16816(acc0[n], fa, b0, b1);
        }
      }
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(EMPTY + slot * 8);
    ++s;
  }
  if (kind == 0) {
    // W13: acc0 = gate, acc1 = up rows of inter column cb * 128 + 32 (cwi / 2) + 16 (cwi % 2) + g (+ 8 for c2 / c3); the lane's SwiGLU
    const int col = cb * 128 + (cwi >> 1) * 32 + (cwi & 1) * 16 + g;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tok = 8 * n + 2 * t + (i & 1);
        if (tok < tcnt) {
          const float gv = acc0[n][i] * gsc, uv = acc1[n][i] * gsc;
          p.inter[(size_t)(rbase + tok) * KDIM + col + (i >> 1) * 8] = __float2bfloat16_rn(silu(gv) * uv);
        }
      }
    // publish: these generic stores -> the W2 tiles' TMA (async proxy) on other SMs
    fence_proxy_async_global();
    bar_consumers();
    if (wgc == 0 && q == 0 && lane == 0) red_release_add(p.ws + T_DONE + e, 1);
  } else {
    // W2: acc0 / acc1 = output rows cb * 256 + 32 cwi + 16 m + g (+ 8)
    const int col = cb * 256 + cwi * 32 + g;
#pragma unroll
    for (int n = 0; n < NT; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int tok = 8 * n + 2 * t + (i & 1);
        if (tok < tcnt) {
          __nv_bfloat16* yr = p.y + (size_t)(rbase + tok) * KDIM + col + (i >> 1) * 8;
          yr[0] = __float2bfloat16_rn(acc0[n][i] * gsc);
          yr[16] = __float2bfloat16_rn(acc1[n][i] * gsc);
        }
      }
  }
}

DEV void consumer(const GemmP& p, uint8_t* smem, const int wgc) {
  const int q = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31;
  const uint32_t sb = smem_u32(smem);
  uint32_t s = 0;
  const bool m11_cold = M11_COLD_ON;
  while (true) {
    const int slot = (int)(s % NW);
    mbar_wait(sb + OFF_BAR + slot * 8, (s / NW) & 1);
    const int* h = reinterpret_cast<const int*>(smem + OFF_HDR + slot * 64);
    if (h[0] < 0) break;
    if (h[5] <= 2) {
      if (m11_cold) {
        if (h[5] == 1) run_cold<1>(p, smem, s, wgc, q, lane);
        else run_cold<2>(p, smem, s, wgc, q, lane);
      } else {
#ifdef M11_KNOB
        if (h[5] == 1) run_tile<1>(p, smem, s, wgc, q, lane);
        else run_tile<2>(p, smem, s, wgc, q, lane);
#endif
      }
    }
    else if (h[5] == 4) run_tile<4>(p, smem, s, wgc, q, lane);
    else run_tile<8>(p, smem, s, wgc, q, lane);
  }
}

__global__ void __launch_bounds__(NTHR, 1) moe3_gemm(const __grid_constant__ GemmP p, const __grid_constant__ TMaps tm) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x;
  const uint32_t sb = smem_u32(smem);
  int* tab = reinterpret_cast<int*>(smem + OFF_TAB);
  if (tid == 0) {
    for (int i = 0; i < NW; ++i) {
      mbar_init(sb + OFF_BAR + i * 8, 2);              // full: the weight producer's and the x producer's arrivals
      mbar_init(sb + OFF_BAR + (NW + i) * 8, NCW);     // empty: the consumer warps
      mbar_init(sb + OFF_BAR + (2 * NW + i) * 8, 1);   // header ready (weight producer -> x producer)
    }
    mbar_init(sb + OFF_XD, 8);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  pf_issue(p);
  if (p.flags & F_PDL) griddep_wait();  // the route kernel's tables
  for (int i = tid; i < T_CTR; i += NTHR) tab[i] = p.ws[i];
  for (int i = tid; i < 130; i += NTHR) tab[T_SEGS + i] = p.ws[T_SEGS + i];
  for (int i = tid; i < 32; i += NTHR) {
    tab[T_G13 + i] = __float_as_int(p.g13[i]);
    tab[T_G2 + i] = __float_as_int(p.g2[i]);
  }
  __syncthreads();
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  if (wg == 0) {
#ifndef M3_NO_SETMAXNREG
    reg_dec<M3_NREG_PROD>();
#endif
    if (tid == 0) producer_w(p, smem, tab);
    else if (tid == 32) producer_x(p, tm, smem, tab);
  } else {
#ifndef M3_NO_SETMAXNREG
    reg_inc<M3_NREG_CONS>();
#endif
    consumer_prologue(p, smem, tab, tid - 128);
    consumer(p, smem, wg - 1);
  }
}

// ---------------------------------------------------------------------------------------------- route
constexpr int RT = 1024, RWN = RT / 32, RMAXIT = RCH / RT;
// One CTA: local experts' (token, slot) pairs grouped by expert, stable in the pair index (token order), as route lists;
// per expert counts and offsets, experts sorted by count (desc, then id), tile prefix sums; resets the tile counter, the
// gather counter and the W13-done counters.
// PF-001: passes of RCH routes (any n <= MAXR): each pass turns its per-(chunk, expert) counts into positions within the expert's
// list after the earlier passes (carry), parked in sr; after the last pass the tables, then rt / sr = expert offset + position.
__global__ void __launch_bounds__(RT) moe3_route(const int* __restrict__ ids, int n, int lstart, int lcount,
                                                 int* __restrict__ ws, int* __restrict__ rt, int* __restrict__ sr, int lag) {
  __shared__ int cc[(RCH / 32) * 33];
  __shared__ int s_cnt[32], s_off[33];
  griddep_launch();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int carry = 0;  // warp e < lcount: expert e's local routes in the passes so far
  for (int base = 0; base < n; base += RCH) {
    const int nb = min(RCH, n - base);
    const int C = (nb + 31) >> 5;
    int idv[RMAXIT];
#pragma unroll
    for (int it = 0; it < RMAXIT; ++it) {
      const int i = it * RT + tid;
      idv[it] = i < nb ? ids[base + i] : 0;
    }
    for (int i = tid; i < C * 33; i += RT) cc[i] = 0;
    __syncthreads();
    int ev[RMAXIT];
    unsigned mk[RMAXIT];
#pragma unroll
    for (int it = 0; it < RMAXIT; ++it) {
      const int i = it * RT + tid;
      const int le = idv[it] - lstart;
      const bool loc = i < nb && (unsigned)le < (unsigned)lcount;
      const int e = loc ? le : -1;
      ev[it] = e;
      if (i < nb && !loc) sr[base + i] = -1;
      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);
      mk[it] = m;
      if (loc && lane == __ffs(m) - 1) cc[(it * RWN + warp) * 33 + e] = __popc(m);
    }
    __syncthreads();
    if (warp < lcount) {  // warp e: exclusive prefix of expert e's per-chunk counts, in chunk (= pair) order, after the earlier passes
#pragma unroll
      for (int j = 0; j < RMAXIT; ++j) {
        const int c = j * 32 + lane;
        const int v = c < C ? cc[c * 33 + warp] : 0;
        int incl = v;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int t = __shfl_up_sync(0xffffffffu, incl, d);
          if (lane >= d) incl += t;
        }
        if (c < C) cc[c * 33 + warp] = carry + incl - v;
        carry += __shfl_sync(0xffffffffu, incl, 31);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < RMAXIT; ++it) {
      const int e = ev[it];
      if (e >= 0) {
        const int i = it * RT + tid;
        sr[base + i] = cc[(it * RWN + warp) * 33 + e] + __popc(mk[it] & ((1u << lane) - 1u));
      }
    }
    __syncthreads();  // cc is rewritten by the next pass
  }
  if (warp < lcount && lane == 0) s_cnt[warp] = carry;
  __syncthreads();
  if (warp == 0) {
    const int c = lane < lcount ? s_cnt[lane] : 0;
    int x = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, x, d);
      if (lane >= d) x += t;
    }
    s_off[lane] = x - c;
    if (lane == 31) s_off[32] = x;
    const int ce = lane < lcount ? c : -1;
    int rank = 0;
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, ce, j);
      rank += (cj > ce) || (cj == ce && j < lane);
    }
    int e_at = 0;
    for (int j = 0; j < 32; ++j) {
      const int rj = __shfl_sync(0xffffffffu, rank, j);
      if (rj == lane) e_at = j;
    }
    const int T = __shfl_sync(0xffffffffu, c, e_at);
    const int nch = (T + TMAX - 1) / TMAX;
    int a13 = 32 * nch, a2 = 16 * nch;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int y13 = __shfl_up_sync(0xffffffffu, a13, d), y2 = __shfl_up_sync(0xffffffffu, a2, d);
      if (lane >= d) { a13 += y13; a2 += y2; }
    }
    ws[T_CNT + lane] = c;
    ws[T_OFF + lane] = x - c;
    ws[T_ORD + lane] = e_at < lcount ? e_at : 0;
    ws[T_P13 + 1 + lane] = a13;
    ws[T_P2 + 1 + lane] = a2;
    ws[T_DONE + lane] = 0;
    if (lane == 0) { ws[T_P13] = 0; ws[T_P2] = 0; ws[T_CTR] = 0; ws[T_GCNT] = 0; }
    if (lane == 31) { ws[T_OFF + 32] = x; ws[T_N13] = a13; ws[T_N2] = a2; }

    {  // MOE-008: the tile list as segments (kind, rank q): W13 tiles in rank order, W2(q) trailing W13(q) by `lag` ranks (lag >= 32: all W13, then all W2)
      const int Ee = __popc(__ballot_sync(0xffffffffu, nch > 0));
      const int L = min(lag, Ee);
      int run = 0;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int pp = lane + 32 * h;
        int kind = 0, qq = 0, ok = 1;
        if (pp < L) { kind = 0; qq = pp; }
        else if (pp < 2 * Ee - L) { const int d = pp - L; kind = d & 1; qq = (d & 1) ? (d >> 1) : (L + (d >> 1)); }
        else if (pp < 2 * Ee) { kind = 1; qq = pp - Ee; }
        else ok = 0;
        const int nq = __shfl_sync(0xffffffffu, nch, ok ? qq : 0);
        int incl = ok ? (kind ? 16 : 32) * nq : 0;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int v = __shfl_up_sync(0xffffffffu, incl, d);
          if (lane >= d) incl += v;
        }
        ws[T_SEGS + 1 + pp] = run + incl;
        ws[T_SEGK + pp] = (kind << 8) | qq;
        run += __shfl_sync(0xffffffffu, incl, 31);
      }
      if (lane == 0) ws[T_SEGS] = 0;
      if (lane == 31) ws[T_NTOT] = run;
    }
  }
  __syncthreads();
  for (int i = tid; i < n; i += RT) {  // the same thread parked this route's position (i mod RT == tid in every pass)
    const int le = ids[i] - lstart;
    if ((unsigned)le < (unsigned)lcount) {
      const int r = s_off[le] + sr[i];
      rt[r] = i >> 3;
      sr[i] = r;
    }
  }
}

// ---------------------------------------------------------------------------------------------- post
// out[t] = sum over the token's local slots (slot order) of tw * rmsnorm(y[route] * (1 + w)); FP32 throughout, bf16 out
__global__ void __launch_bounds__(512, 2) moe3_post(const __nv_bfloat16* __restrict__ y, const int* __restrict__ sr,
                                                    const float* __restrict__ tw, const float* __restrict__ pw1,
                                                    __nv_bfloat16* __restrict__ out, float eps) {
  // one CTA per token; thread t owns columns 8t .. 8t+7 of every slot. The slot rows stay packed (bf16) in registers between
  // the two passes (<= 64 registers: two CTAs per SM, one wave at bs 256); same FP32 math and order as before.
  __shared__ float red[8][16];
  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  griddep_wait();
  int rk[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) rk[k] = sr[t * 8 + k];
  uint4 yr[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    yr[k] = make_uint4(0u, 0u, 0u, 0u);
    if (rk[k] >= 0) yr[k] = *reinterpret_cast<const uint4*>(y + (size_t)rk[k] * KDIM + tid * 8);
  }
  const float4 wa = reinterpret_cast<const float4*>(pw1)[2 * tid], wb = reinterpret_cast<const float4*>(pw1)[2 * tid + 1];
  const float w1[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(h2[i]);
      const float v0 = f.x * w1[2 * i], v1 = f.y * w1[2 * i + 1];
      ss = fmaf(v0, v0, ss);
      ss = fmaf(v1, v1, ss);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if (lane == 0) red[k][warp] = ss;
  }
  __syncthreads();
  float acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) acc[i] = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    if (rk[k] >= 0) {
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 16; ++w) tot += red[k][w];
      const float rs = rsqrtf(tot * (1.f / KDIM) + eps);
      const float g = tw[t * 8 + k];
      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = __bfloat1622float2(h2[i]);
        acc[2 * i] = fmaf(g, (f.x * w1[2 * i]) * rs, acc[2 * i]);
        acc[2 * i + 1] = fmaf(g, (f.y * w1[2 * i + 1]) * rs, acc[2 * i + 1]);
      }
    }
  }
  uint4 o;
  o.x = pack2(acc[0], acc[1]); o.y = pack2(acc[2], acc[3]); o.z = pack2(acc[4], acc[5]); o.w = pack2(acc[6], acc[7]);
  *reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 8) = o;
}
}  // namespace m3

#ifndef M3_KERNELS_ONLY
// ---------------------------------------------------------------------------------------------- host
static PFN_cuTensorMapEncodeTiled_v12000 m3_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(ptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}

static void m3_map(CUtensorMap* m, void* base, int rows, int64_t nrows) {
  const cuuint64_t dims[2] = {(cuuint64_t)m3::KDIM, (cuuint64_t)nrows};  // PF-001: the buffer's own rows (was MAXR)
  const cuuint64_t strides[1] = {(cuuint64_t)m3::KDIM * 2};
  const cuuint32_t box[2] = {64, (cuuint32_t)rows};
  const cuuint32_t estr[2] = {1, 1};
  CUresult r = m3_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, estr,
                           CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                           CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}

torch::Tensor maps(torch::Tensor xs, torch::Tensor inter) {
  TORCH_CHECK(xs.size(0) >= 1 && xs.size(0) <= m3::MAXR && inter.size(0) == xs.size(0) && xs.size(1) == m3::KDIM &&
              inter.size(1) == m3::KDIM, "buffer shapes");  // PF-001: per-call buffers of the call's routes
  auto out = torch::empty({(int64_t)sizeof(m3::TMaps)}, torch::dtype(torch::kUInt8));
  m3::TMaps tm;
  const int rows[4] = {8, 16, 32, 64};
  for (int i = 0; i < 4; ++i) {
    m3_map(&tm.m[i], xs.data_ptr(), rows[i], xs.size(0));
    m3_map(&tm.m[4 + i], inter.data_ptr(), rows[i], inter.size(0));
  }
  memcpy(out.data_ptr(), &tm, sizeof(tm));
  return out;
}

void route(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t lag) {
  TORCH_CHECK(ids.numel() <= m3::MAXR && lcount <= 32, "route limits");
  m3::moe3_route<<<1, m3::RT, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), (int)ids.numel(), (int)lstart, (int)lcount, ws.data_ptr<int>(), rt.data_ptr<int>(),
      sr.data_ptr<int>(), (int)lag);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void gemm(torch::Tensor w13p, torch::Tensor w2p, torch::Tensor c13p, torch::Tensor c2p, torch::Tensor x, torch::Tensor xs,
          torch::Tensor inter, torch::Tensor y, torch::Tensor ws, torch::Tensor rt, torch::Tensor g13, torch::Tensor g2,
          torch::Tensor tmaps, int64_t flags, int64_t grid) {
  static bool attr = false;
  if (!attr) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(m3::moe3_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, m3::SMEM));
    attr = true;
    if (flags & m3::F_PRINT) {
      cudaFuncAttributes fa;
      C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, m3::moe3_gemm));
      fprintf(stderr, "moe3_gemm: regs %d maxThreadsPerBlock %d localBytes %d smem %d\n", fa.numRegs, fa.maxThreadsPerBlock,
              (int)fa.localSizeBytes, m3::SMEM);
    }
  }
  m3::GemmP p;
  p.w13p = w13p.data_ptr<uint8_t>(); p.w2p = w2p.data_ptr<uint8_t>();
  p.c13p = c13p.data_ptr<uint8_t>(); p.c2p = c2p.data_ptr<uint8_t>();
  p.x = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()); p.xs = reinterpret_cast<__nv_bfloat16*>(xs.data_ptr());
  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr()); p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.ws = ws.data_ptr<int>(); p.rt = rt.data_ptr<int>(); p.g13 = g13.data_ptr<float>(); p.g2 = g2.data_ptr<float>();
  p.flags = (int)flags;
  p.bs = (int)x.size(0);
  m3::TMaps tm;
  memcpy(&tm, tmaps.data_ptr(), sizeof(tm));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(m3::NTHR);
  cfg.dynamicSmemBytes = m3::SMEM;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = la;
  cfg.numAttrs = (flags & m3::F_PDL) ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_gemm, p, tm));
}

void post(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)out.size(0));
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = la;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, m3::moe3_post, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),
                                    (const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),
                                    (const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                                    (float)eps));
}
#ifdef M11_KNOB
void m11_set(int64_t a, int64_t b) {
  const int v = (int)a;
  C10_CUDA_CHECK(cudaMemcpyToSymbol(m3::g_m11_cold, &v, sizeof(v)));
}
#endif
#endif  // M3_KERNELS_ONLY
"""

_M3_CPP_SRC = r"""
torch::Tensor maps(torch::Tensor xs, torch::Tensor inter);
void route(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t lag);
void gemm(torch::Tensor w13p, torch::Tensor w2p, torch::Tensor c13p, torch::Tensor c2p, torch::Tensor x, torch::Tensor xs,
          torch::Tensor inter, torch::Tensor y, torch::Tensor ws, torch::Tensor rt, torch::Tensor g13, torch::Tensor g2,
          torch::Tensor tmaps, int64_t flags, int64_t grid);
void post(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps);
"""

F_ONLY13, F_NOLOAD, F_PRINT, F_PDL = 1, 4, 8, 16
LANE_MAXR = 4096


def _wgmma_rs_src(n):
    """wgmma m64nNk16 bf16 -> fp32, A from 4 registers (the m16n8k16 A fragment of each warp's 16 rows), B (K-major, SW128)
    from a shared-memory descriptor; accumulates."""
    nreg = n // 2
    regs = ", ".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"template <> DEV void wgmma_rs<{n}>(float* d, const uint32_t (&a)[4], uint64_t b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"\n'
            f'      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, '
            f'%{nreg + 3}}}, %{nreg + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"      : {outs}\n"
            f'      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));\n}}\n')


def _m3_src():
    return _M3_CUDA_SRC.replace("@@WGMMA_RS@@", "".join(_wgmma_rs_src(n) for n in (8, 16, 32, 64)))


_M3_BUILD_FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
_M3_EXT = {}


def _m3_ext(gen=False):
    tag = "gen" if gen else "ext"
    if tag not in _M3_EXT:
        src = _m3_src()
        flags = list(_M3_BUILD_FLAGS) + (["-DM3_GEN"] if gen else [])
        key = hashlib.sha1((src + _M3_CPP_SRC + " ".join(flags)).encode()).hexdigest()[:12]
        _M3_EXT[tag] = load_inline(name="moe003_v7_" + key, cpp_sources=_M3_CPP_SRC, cuda_sources=src,
                                   functions=["route", "gemm", "post", "maps"], extra_cuda_cflags=flags,
                                   verbose=_M3_EXT.get("verbose", False))
    return _M3_EXT[tag]


# ----------------------------------------------------------------------------------------------- MOE-006: the tail kernel (2nd extension)
# The lane's source above is untouched. The tail extension reuses the lane source's helper prefix (decode, scale_bits, the mbarrier / TMA
# wrappers: everything before `struct GemmP`), so the tail decodes the weights exactly as the lane does, and adds moe6_route + t6_tail.
_T6_CUDA_BODY = r"""
// ---------------------------------------------------------------------------------------------- MOE-006: the tail
constexpr int T6_NWT = 12;                            // ring slots
constexpr int T6_WB = 8192 + 1024;                    // one stage of a half tile: 8 KB codes (4 warp slices) + 1 KB scales
constexpr int T6_XB = 4096;                           // activation rows of a stage: two boxes (64 k each) of <= 16 rows x 128 B, 2 KB apart
constexpr int T6_OFF_X = T6_NWT * T6_WB;              // 110592 (1024-aligned)
constexpr int T6_OFF_BAR = T6_OFF_X + T6_NWT * T6_XB;  // full[T6_NWT], empty[T6_NWT]
constexpr int T6_OFF_TAB = T6_OFF_BAR + 2 * T6_NWT * 8;
constexpr int T6_TAB = 240;
constexpr int T6_SMEM = T6_OFF_TAB + T6_TAB * 4 + 1024;
constexpr int T_TL = 232, T_TN2 = 233;                // global ws slots written by moe6_route: tail tiles, W2 tiles before the cut
constexpr int T6_MAXT = 16;                           // tail tiles have <= 16 tokens: the mma.sync path (n8 <= 2)
constexpr int T6_RT = 1024, T6_RWN = T6_RT / 32, T6_RMAXIT = RCH / T6_RT;
struct T6Pol {
  int l[12];
};

// One CTA: local experts' (token, slot) pairs grouped by expert, stable in the pair index (token order), as route lists;
// per expert counts and offsets, experts sorted by count (desc, then id), tile prefix sums; resets the tile counter, the
// gather counter and the W13-done counters.
// PF-001: passes of RCH routes (any n <= MAXR), as moe3_route.
__global__ void __launch_bounds__(T6_RT) moe6_route(const int* __restrict__ ids, int n, int lstart, int lcount,
                                                 int* __restrict__ ws, int* __restrict__ rt, int* __restrict__ sr,
                                                 int ltarget, T6Pol pol, int nsm, int lag) {
  __shared__ int cc[(RCH / 32) * 33];
  __shared__ int s_cnt[32], s_off[33];
  griddep_launch();
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  int carry = 0;  // warp e < lcount: expert e's local routes in the passes so far
  for (int base = 0; base < n; base += RCH) {
    const int nb = min(RCH, n - base);
    const int C = (nb + 31) >> 5;
    int idv[T6_RMAXIT];
#pragma unroll
    for (int it = 0; it < T6_RMAXIT; ++it) {
      const int i = it * T6_RT + tid;
      idv[it] = i < nb ? ids[base + i] : 0;
    }
    for (int i = tid; i < C * 33; i += T6_RT) cc[i] = 0;
    __syncthreads();
    int ev[T6_RMAXIT];
    unsigned mk[T6_RMAXIT];
#pragma unroll
    for (int it = 0; it < T6_RMAXIT; ++it) {
      const int i = it * T6_RT + tid;
      const int le = idv[it] - lstart;
      const bool loc = i < nb && (unsigned)le < (unsigned)lcount;
      const int e = loc ? le : -1;
      ev[it] = e;
      if (i < nb && !loc) sr[base + i] = -1;
      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);
      mk[it] = m;
      if (loc && lane == __ffs(m) - 1) cc[(it * T6_RWN + warp) * 33 + e] = __popc(m);
    }
    __syncthreads();
    if (warp < lcount) {  // warp e: exclusive prefix of expert e's per-chunk counts, in chunk (= pair) order, after the earlier passes
#pragma unroll
      for (int j = 0; j < T6_RMAXIT; ++j) {
        const int c = j * 32 + lane;
        const int v = c < C ? cc[c * 33 + warp] : 0;
        int incl = v;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int t = __shfl_up_sync(0xffffffffu, incl, d);
          if (lane >= d) incl += t;
        }
        if (c < C) cc[c * 33 + warp] = carry + incl - v;
        carry += __shfl_sync(0xffffffffu, incl, 31);
      }
    }
    __syncthreads();
#pragma unroll
    for (int it = 0; it < T6_RMAXIT; ++it) {
      const int e = ev[it];
      if (e >= 0) {
        const int i = it * T6_RT + tid;
        sr[base + i] = cc[(it * T6_RWN + warp) * 33 + e] + __popc(mk[it] & ((1u << lane) - 1u));
      }
    }
    __syncthreads();  // cc is rewritten by the next pass
  }
  if (warp < lcount && lane == 0) s_cnt[warp] = carry;
  __syncthreads();
  if (warp == 0) {
    const int c = lane < lcount ? s_cnt[lane] : 0;
    int x = c;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, x, d);
      if (lane >= d) x += t;
    }
    s_off[lane] = x - c;
    if (lane == 31) s_off[32] = x;
    const int ce = lane < lcount ? c : -1;
    int rank = 0;
    for (int j = 0; j < 32; ++j) {
      const int cj = __shfl_sync(0xffffffffu, ce, j);
      rank += (cj > ce) || (cj == ce && j < lane);
    }
    int e_at = 0;
    for (int j = 0; j < 32; ++j) {
      const int rj = __shfl_sync(0xffffffffu, rank, j);
      if (rj == lane) e_at = j;
    }
    const int T = __shfl_sync(0xffffffffu, c, e_at);
    const int nch = (T + TMAX - 1) / TMAX;
    int a13 = 32 * nch, a2 = 16 * nch;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int y13 = __shfl_up_sync(0xffffffffu, a13, d), y2 = __shfl_up_sync(0xffffffffu, a2, d);
      if (lane >= d) { a13 += y13; a2 += y2; }
    }
    ws[T_CNT + lane] = c;
    ws[T_OFF + lane] = x - c;
    ws[T_ORD + lane] = e_at < lcount ? e_at : 0;
    ws[T_P13 + 1 + lane] = a13;
    ws[T_P2 + 1 + lane] = a2;
    ws[T_DONE + lane] = 0;
    if (lane == 0) { ws[T_P13] = 0; ws[T_P2] = 0; ws[T_CTR] = 0; ws[T_GCNT] = 0; }
    if (lane == 31) { ws[T_OFF + 32] = x; ws[T_N13] = a13; }
    // MOE-006: the last Ltail W2 tiles (they belong to experts with 1..T6_MAXT local tokens: the list is sorted by count) go to the tail kernel;
    // the lane's GEMM kernel reads the shortened count from the same table slot it always read.
    const unsigned smallm = __ballot_sync(0xffffffffu, lane < lcount && T >= 1 && T <= T6_MAXT);
    // ltarget >= 0: that many tiles. ltarget < 0: the tail size comes from a stored table indexed by the last partial wave of the persistent
    // grid: r = tiles mod #SMs (scaled to 132), in bins of 12 (offline-tuned constants, T6Pol)
    const int ntiles = a13 + a2;
    const int rr = (ntiles % nsm) * 132 / nsm;
    const int Lpol = pol.l[min(rr / 12, 11)];
    const int Ltail = min(ltarget >= 0 ? ltarget : Lpol, 16 * __popc(smallm));
    // MOE-008: the tail tiles are the LAST Ltail tiles of the lane's list, i.e. of the trailing W2 segments (the last `lag` ranks, in rank order):
    // clamp the tail to them (it never binds for lag >= 2: a tail is <= 24 tiles), then the segment tables below
    const int LT = __shfl_sync(0xffffffffu, Ltail, 31);
    const int a2tot = __shfl_sync(0xffffffffu, a2, 31);
    const int EeT = __popc(__ballot_sync(0xffffffffu, nch > 0));
    const int LL = min(lag, EeT);
    const int a2pre = EeT > LL ? __shfl_sync(0xffffffffu, a2, EeT - LL - 1) : 0;
    const int LTc = min(LT, a2tot - a2pre);
    if (lane == 31) { ws[T_N2] = a2tot - LTc; ws[T_TL] = LTc; ws[T_TN2] = a2tot; }

    {  // MOE-008: the tile list as segments (kind, rank q): W13 tiles in rank order, W2(q) trailing W13(q) by `lag` ranks (lag >= 32: all W13, then all W2)
      const int Ee = __popc(__ballot_sync(0xffffffffu, nch > 0));
      const int L = min(lag, Ee);
      int run = 0;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int pp = lane + 32 * h;
        int kind = 0, qq = 0, ok = 1;
        if (pp < L) { kind = 0; qq = pp; }
        else if (pp < 2 * Ee - L) { const int d = pp - L; kind = d & 1; qq = (d & 1) ? (d >> 1) : (L + (d >> 1)); }
        else if (pp < 2 * Ee) { kind = 1; qq = pp - Ee; }
        else ok = 0;
        const int nq = __shfl_sync(0xffffffffu, nch, ok ? qq : 0);
        int incl = ok ? (kind ? 16 : 32) * nq : 0;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
          const int v = __shfl_up_sync(0xffffffffu, incl, d);
          if (lane >= d) incl += v;
        }
        ws[T_SEGS + 1 + pp] = run + incl;
        ws[T_SEGK + pp] = (kind << 8) | qq;
        run += __shfl_sync(0xffffffffu, incl, 31);
      }
      if (lane == 0) ws[T_SEGS] = 0;
      ws[T_NTOT] = run - LTc;  // (every lane writes the same value)
    }
  }
  __syncthreads();
  for (int i = tid; i < n; i += T6_RT) {  // the same thread parked this route's position (i mod T6_RT == tid in every pass)
    const int le = ids[i] - lstart;
    if ((unsigned)le < (unsigned)lcount) {
      const int r = s_off[le] + sr[i];
      rt[r] = i >> 3;
      sr[i] = r;
    }
  }
}


struct T6P {
  const uint8_t* w2p;
  __nv_bfloat16* y;
  int* ws;
  const float* g2;
};
struct T6Maps {
  CUtensorMap m[2];  // the lane's inter maps with 8 and 16 box rows
};
struct T6Unit {
  int e, cb, h, rbase, tcnt, nt;
  float gsc;
};
// unit u = 2 * (tail tile) + half; tail tile k is W2 tile n2 - Ltail + k of the sorted list
DEV T6Unit t6_unit(const int* tab, int u) {
  T6Unit t;
  const int tidx = tab[T_TN2] - tab[T_TL] + (u >> 1);
  t.h = u & 1;
  int q = 0;
  while (q < 31 && tab[T_P2 + q + 1] <= tidx) ++q;
  t.e = tab[T_ORD + q];
  t.cb = tidx - tab[T_P2 + q];  // <= 16 tokens: one token chunk, so the tile's index in the expert is its column block
  t.tcnt = tab[T_CNT + t.e];
  t.rbase = tab[T_OFF + t.e];
  t.nt = t.tcnt <= 8 ? 1 : 2;
  t.gsc = __int_as_float(tab[T_G2 + t.e]);
  return t;
}
// the lane's decode_step for ONE m-tile (blk = MT): the same decode / scale_bits on the same words
template <int ST, int MT> DEV void decode_step1(uint32_t (&f)[4], const uint4 (&cw)[4], const uint4& sw0, const uint4& sw1, uint32_t m16) {
  constexpr int pp = ST >> 1, hh = ST & 1;
  const uint4& sw = pp < 2 ? sw0 : sw1;
  const uint32_t qw = u4w(cw[pp], hh * 2 + MT);
  const uint32_t sw4 = u4w(sw, (pp & 1) * 2 + MT);
  decode(qw, scale_bits(sw4, hh, m16), f);
}

DEV void t6_producer_w(const T6P& p, uint8_t* smem, const int* tab) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + T6_OFF_BAR, EMPTY = FULL + T6_NWT * 8;
  const int U = 2 * tab[T_TL];
  uint32_t s = 0;
  for (int u = blockIdx.x; u < U; u += gridDim.x) {
    const T6Unit t = t6_unit(tab, u);
    const uint8_t* tile = p.w2p + (size_t)(t.e * 16 + t.cb) * NKS * STAGE_B;
    const uint8_t* wcode = tile + t.h * 8192;
    const uint8_t* wsc = tile + CODE_B + t.h * 1024;
    for (int ks = 0; ks < NKS; ++ks) {
      const int slot = (int)(s % T6_NWT);
      if (s >= T6_NWT) mbar_wait(EMPTY + slot * 8, ((s / T6_NWT) - 1) & 1);
      mbar_expect_tx(FULL + slot * 8, T6_WB);
      bulk_g2s(sb + slot * T6_WB, wcode + (size_t)ks * STAGE_B, 8192, FULL + slot * 8);
      bulk_g2s(sb + slot * T6_WB + 8192, wsc + (size_t)ks * STAGE_B, 1024, FULL + slot * 8);
      ++s;
    }
  }
}

DEV void t6_producer_x(const T6P& p, const T6Maps& tm, uint8_t* smem, const int* tab) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + T6_OFF_BAR, EMPTY = FULL + T6_NWT * 8;
  const int U = 2 * tab[T_TL];
  uint32_t s = 0;
  for (int u = blockIdx.x; u < U; u += gridDim.x) {
    const T6Unit t = t6_unit(tab, u);
    // the tile's expert has all its W13 tiles done (32 column blocks x 1 chunk): their `inter` rows are complete
    while (ld_acquire(p.ws + T_DONE + t.e) < 32) __nanosleep(64);
    fence_proxy_async_global();
    const CUtensorMap* map = &tm.m[t.nt == 1 ? 0 : 1];
    for (int ks = 0; ks < NKS; ++ks) {
      const int slot = (int)(s % T6_NWT);
      if (s >= T6_NWT) mbar_wait(EMPTY + slot * 8, ((s / T6_NWT) - 1) & 1);
      mbar_expect_tx(FULL + slot * 8, (uint32_t)t.nt * 2048u);
      tma2d(sb + T6_OFF_X + slot * T6_XB, map, FULL + slot * 8, ks * KC, t.rbase);
      tma2d(sb + T6_OFF_X + slot * T6_XB + 2048, map, FULL + slot * 8, ks * KC + 64, t.rbase);
      ++s;
    }
  }
}

// one unit on one consumer warp: m-tile (8 h + 4 MT + wp) of the tile's 16, all 4096 k, NT n8 token tiles
template <int NT, int MT>
DEV void t6_run(const T6P& p, uint8_t* smem, uint32_t& s, const T6Unit& t, const int wp, const int lane, const uint32_t m16) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + T6_OFF_BAR, EMPTY = FULL + T6_NWT * 8;
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  const uint8_t* cwp = smem + wp * 2048 + lane * 16;
  const uint8_t* swp = smem + 8192 + wp * 256 + (lane >> 2) * 32;
  const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;
  const int bt = NT == 1 ? lt : 8 * lp + lt;
  for (int ks = 0; ks < NKS; ++ks) {
    const int slot = (int)(s % T6_NWT);
    mbar_wait(FULL + slot * 8, (s / T6_NWT) & 1);
    const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * T6_WB);
    uint4 cw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) cw[i] = cw4[i * 32];
    const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * T6_WB);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * T6_WB + 16);
    const uint32_t xrow = sb + T6_OFF_X + slot * T6_XB + bt * 128;
#define T6_STEP(ST)                                                                                          \
    {                                                                                                        \
      uint32_t f[4];                                                                                         \
      decode_step1<ST, MT>(f, cw, sw0, sw1, m16);                                                            \
      const uint32_t xa = xrow + (ST >> 2) * 2048 + ((((ST & 3) * 2 + lh) ^ lt) << 4);                      \
      if constexpr (NT == 1) {                                                                               \
        uint32_t b0, b1;                                                                                     \
        ldsm_x2(b0, b1, xa);                                                                                 \
        mma16816(acc, f, b0, b1);                                                                            \
      } else {                                                                                               \
        uint32_t b[4];                                                                                       \
        ldsm_x4(b, xa);                                                                                      \
        mma16816(acc, f, b[0], b[1]);                                                                        \
        mma16816(acc + 4, f, b[2], b[3]);                                                                    \
      }                                                                                                      \
    }
    T6_STEP(0) T6_STEP(1) T6_STEP(2) T6_STEP(3) T6_STEP(4) T6_STEP(5) T6_STEP(6) T6_STEP(7)
#undef T6_STEP
    __syncwarp();
    if (lane == 0) mbar_arrive(EMPTY + slot * 8);
    ++s;
  }
  // y[route][cb * 256 + (8 h + 4 MT + wp) * 16 + 8 hr + g] = bf16(acc * gsc): the lane's W2 epilogue values
  const int g = lane >> 2, c4 = lane & 3;
  const int col0 = t.cb * 256 + (8 * t.h + 4 * MT + wp) * 16 + g;
#pragma unroll
  for (int j = 0; j < NT; ++j) {
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      const int tok = 8 * j + 2 * c4 + (e & 1);
      if (tok < t.tcnt) p.y[(size_t)(t.rbase + tok) * KDIM + col0 + (e >> 1) * 8] = __float2bfloat16_rn(acc[4 * j + e] * t.gsc);
    }
  }
}

__global__ void __launch_bounds__(NTHR, 1) t6_tail(const __grid_constant__ T6P p, const __grid_constant__ T6Maps tm) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x;
  const uint32_t sb = smem_u32(smem);
  int* tab = reinterpret_cast<int*>(smem + T6_OFF_TAB);
  if (tid == 0) {
    for (int i = 0; i < T6_NWT; ++i) {
      mbar_init(sb + T6_OFF_BAR + i * 8, 2);               // full: the weight producer's and the x producer's arrivals
      mbar_init(sb + T6_OFF_BAR + (T6_NWT + i) * 8, 8);    // empty: the 8 consumer warps
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  for (int i = tid; i < T_CTR; i += NTHR) tab[i] = p.ws[i];
  if (tid < 32) tab[T_G2 + tid] = __float_as_int(p.g2[tid]);
  if (tid == 32) tab[T_TL] = p.ws[T_TL];
  if (tid == 33) tab[T_TN2] = p.ws[T_TN2];
  __syncthreads();
  if (tab[T_TL] == 0) return;
  if ((tid >> 7) == 0) {
    if (tid == 0) t6_producer_w(p, smem, tab);
    else if (tid == 32) t6_producer_x(p, tm, smem, tab);
  } else {
    const int cwi = (tid >> 5) - 4, lane = tid & 31;  // consumer warp 0..7: m-tile slice (wp = cwi >> 1, MT = cwi & 1)
    const int wp = cwi >> 1;
    const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);
    uint32_t s = 0;
    const int U = 2 * tab[T_TL];
    for (int u = blockIdx.x; u < U; u += gridDim.x) {
      const T6Unit t = t6_unit(tab, u);
      if (t.nt == 1) {
        if (cwi & 1) t6_run<1, 1>(p, smem, s, t, wp, lane, m16);
        else t6_run<1, 0>(p, smem, s, t, wp, lane, m16);
      } else {
        if (cwi & 1) t6_run<2, 1>(p, smem, s, t, wp, lane, m16);
        else t6_run<2, 0>(p, smem, s, t, wp, lane, m16);
      }
    }
  }
}

// ---------------------------------------------------------------------------------------------- quarters: units of 64 rows
// unit u = 4 * (tail tile) + quarter: regions 2 qtr, 2 qtr + 1 of the tile's 8 (4 m-tiles). The 8 consumer warps = 2 warpgroups x (2 regions x 2 m-tiles):
// warpgroup g takes the stages of parity g (16 of the 32), each warp one m-tile, its own FP32 accumulators; at the unit's end the odd group's
// partial sums go through shared memory and the even group adds them (acc_even + acc_odd, a fixed order) before the bf16 store.
constexpr int Q_NWT = 20;
constexpr int Q_WB = 4096 + 512;                     // 2 regions of codes + their scales per stage
constexpr int Q_XB = 4096;
constexpr int Q_OFF_X = Q_NWT * Q_WB;                // 92160 (1024-aligned)
constexpr int Q_OFF_BAR = Q_OFF_X + Q_NWT * Q_XB;
constexpr int Q_OFF_EXCH = Q_OFF_BAR + 2 * Q_NWT * 8;
constexpr int Q_OFF_TAB = Q_OFF_EXCH + 8192;         // exchange: 2 buffers x 4 warps x 8 floats x 32 lanes
constexpr int Q_SMEM = Q_OFF_TAB + T6_TAB * 4 + 1024;

struct T6QUnit {
  int e, cb, qtr, rbase, tcnt, nt;
  float gsc;
};
DEV T6QUnit t6q_unit(const int* tab, int u) {
  T6QUnit t;
  const int tidx = tab[T_TN2] - tab[T_TL] + (u >> 2);
  t.qtr = u & 3;
  int q = 0;
  while (q < 31 && tab[T_P2 + q + 1] <= tidx) ++q;
  t.e = tab[T_ORD + q];
  t.cb = tidx - tab[T_P2 + q];
  t.tcnt = tab[T_CNT + t.e];
  t.rbase = tab[T_OFF + t.e];
  t.nt = t.tcnt <= 8 ? 1 : 2;
  t.gsc = __int_as_float(tab[T_G2 + t.e]);
  return t;
}

// role 0: codes of the quarter, 1: scales, 2 / 3: the activation box of k 0..63 / 64..127 (each a thread of the producer warpgroup)
DEV void t6q_producer(const int role, const T6P& p, const T6Maps& tm, uint8_t* smem, const int* tab) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + Q_OFF_BAR, EMPTY = FULL + Q_NWT * 8;
  const int U = 4 * tab[T_TL];
  uint32_t s = 0;
  for (int u = blockIdx.x; u < U; u += gridDim.x) {
    const T6QUnit t = t6q_unit(tab, u);
    const uint8_t* tile = p.w2p + (size_t)(t.e * 16 + t.cb) * NKS * STAGE_B;
    if (role >= 2) {  // the tile's expert has all its W13 tiles done: their `inter` rows are complete
      while (ld_acquire(p.ws + T_DONE + t.e) < 32) __nanosleep(64);
      fence_proxy_async_global();
    }
    const CUtensorMap* map = &tm.m[t.nt == 1 ? 0 : 1];
    for (int ks = 0; ks < NKS; ++ks) {
      const int slot = (int)(s % Q_NWT);
      if (s >= Q_NWT) mbar_wait(EMPTY + slot * 8, ((s / Q_NWT) - 1) & 1);
      if (role == 0) {
        mbar_expect_tx(FULL + slot * 8, 4096);
        bulk_g2s(sb + slot * Q_WB, tile + t.qtr * 4096 + (size_t)ks * STAGE_B, 4096, FULL + slot * 8);
      } else if (role == 1) {
        mbar_expect_tx(FULL + slot * 8, 512);
        bulk_g2s(sb + slot * Q_WB + 4096, tile + CODE_B + t.qtr * 512 + (size_t)ks * STAGE_B, 512, FULL + slot * 8);
      } else {
        const int bx = role - 2;
        mbar_expect_tx(FULL + slot * 8, (uint32_t)t.nt * 1024u);
        tma2d(sb + Q_OFF_X + slot * Q_XB + bx * 2048, map, FULL + slot * 8, ks * KC + bx * 64, t.rbase);
      }
      ++s;
    }
  }
}

// one unit on one consumer warp: region a (0 / 1) of the quarter, m-tile MT of it, the stages of parity wg
template <int NT, int MT>
DEV void t6q_run(const T6P& p, uint8_t* smem, uint32_t& s, const T6QUnit& t, const int a, const int wg, const int j, const int lane,
                 const uint32_t m16, const int ordinal) {
  const uint32_t sb = smem_u32(smem);
  const uint32_t FULL = sb + Q_OFF_BAR, EMPTY = FULL + Q_NWT * 8;
  float acc[NT * 4];
#pragma unroll
  for (int i = 0; i < NT * 4; ++i) acc[i] = 0.f;
  const uint8_t* cwp = smem + a * 2048 + lane * 16;
  const uint8_t* swp = smem + 4096 + a * 256 + (lane >> 2) * 32;
  const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;
  const int bt = NT == 1 ? lt : 8 * lp + lt;
  for (int ks = wg; ks < NKS; ks += 2) {
    const uint32_t ss = s + ks;
    const int slot = (int)(ss % Q_NWT);
    mbar_wait(FULL + slot * 8, (ss / Q_NWT) & 1);
    const uint4* cw4 = reinterpret_cast<const uint4*>(cwp + slot * Q_WB);
    uint4 cw[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) cw[i] = cw4[i * 32];
    const uint4 sw0 = *reinterpret_cast<const uint4*>(swp + slot * Q_WB);
    const uint4 sw1 = *reinterpret_cast<const uint4*>(swp + slot * Q_WB + 16);
    const uint32_t xrow = sb + Q_OFF_X + slot * Q_XB + bt * 128;
#define T6Q_STEP(ST)                                                                                         \
    {                                                                                                        \
      uint32_t f[4];                                                                                         \
      decode_step1<ST, MT>(f, cw, sw0, sw1, m16);                                                            \
      const uint32_t xa = xrow + (ST >> 2) * 2048 + ((((ST & 3) * 2 + lh) ^ lt) << 4);                      \
      if constexpr (NT == 1) {                                                                               \
        uint32_t b0, b1;                                                                                     \
        ldsm_x2(b0, b1, xa);                                                                                 \
        mma16816(acc, f, b0, b1);                                                                            \
      } else {                                                                                               \
        uint32_t b[4];                                                                                       \
        ldsm_x4(b, xa);                                                                                      \
        mma16816(acc, f, b[0], b[1]);                                                                        \
        mma16816(acc + 4, f, b[2], b[3]);                                                                    \
      }                                                                                                      \
    }
    T6Q_STEP(0) T6Q_STEP(1) T6Q_STEP(2) T6Q_STEP(3) T6Q_STEP(4) T6Q_STEP(5) T6Q_STEP(6) T6Q_STEP(7)
#undef T6Q_STEP
    __syncwarp();
    if (lane == 0) mbar_arrive(EMPTY + slot * 8);
  }
  s += NKS;
  // the odd group's partial sums -> shared memory; the even group adds them (own + odd: fixed order) and stores
  float* ex = reinterpret_cast<float*>(smem + Q_OFF_EXCH) + (ordinal & 1) * 1024;
  if (wg == 1) {
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) ex[(j * 8 + i) * 32 + lane] = acc[i];
  }
  bar_consumers();
  if (wg == 0) {
#pragma unroll
    for (int i = 0; i < NT * 4; ++i) acc[i] += ex[(j * 8 + i) * 32 + lane];
    const int w = 2 * t.qtr + a;
    const int g = lane >> 2, c4 = lane & 3;
    const int col0 = t.cb * 256 + (8 * (w >> 2) + 4 * MT + (w & 3)) * 16 + g;
#pragma unroll
    for (int jn = 0; jn < NT; ++jn) {
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int tok = 8 * jn + 2 * c4 + (e & 1);
        if (tok < t.tcnt) p.y[(size_t)(t.rbase + tok) * KDIM + col0 + (e >> 1) * 8] = __float2bfloat16_rn(acc[4 * jn + e] * t.gsc);
      }
    }
  }
}

__global__ void __launch_bounds__(NTHR, 1) t6_tailq(const __grid_constant__ T6P p, const __grid_constant__ T6Maps tm) {
  extern __shared__ uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x;
  const uint32_t sb = smem_u32(smem);
  int* tab = reinterpret_cast<int*>(smem + Q_OFF_TAB);
  if (tid == 0) {
    for (int i = 0; i < Q_NWT; ++i) {
      mbar_init(sb + Q_OFF_BAR + i * 8, 4);               // full: the four producer threads' arrivals
      mbar_init(sb + Q_OFF_BAR + (Q_NWT + i) * 8, 4);     // empty: the 4 warps of the group that consumes the stage
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  for (int i = tid; i < T_CTR; i += NTHR) tab[i] = p.ws[i];
  if (tid < 32) tab[T_G2 + tid] = __float_as_int(p.g2[tid]);
  if (tid == 32) tab[T_TL] = p.ws[T_TL];
  if (tid == 33) tab[T_TN2] = p.ws[T_TN2];
  __syncthreads();
  if (tab[T_TL] == 0) return;
  if ((tid >> 7) == 0) {
    if ((tid & 31) == 0) t6q_producer(tid >> 5, p, tm, smem, tab);
  } else {
    const int cwi = (tid >> 5) - 4, lane = tid & 31;
    const int wg = cwi >> 2, j = cwi & 3, a = j >> 1;
    const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_m3_mul16);
    uint32_t s = 0;
    const int U = 4 * tab[T_TL];
    int ordinal = 0;
    for (int u = blockIdx.x; u < U; u += gridDim.x, ++ordinal) {
      const T6QUnit t = t6q_unit(tab, u);
      if (t.nt == 1) {
        if (j & 1) t6q_run<1, 1>(p, smem, s, t, a, wg, j, lane, m16, ordinal);
        else t6q_run<1, 0>(p, smem, s, t, a, wg, j, lane, m16, ordinal);
      } else {
        if (j & 1) t6q_run<2, 1>(p, smem, s, t, a, wg, j, lane, m16, ordinal);
        else t6q_run<2, 0>(p, smem, s, t, a, wg, j, lane, m16, ordinal);
      }
    }
  }
}
}  // namespace m3

#ifndef M3_KERNELS_ONLY
// ---------------------------------------------------------------------------------------------- host
static bool t6_init = false;
static void t6_setup() {
  if (!t6_init) {
    C10_CUDA_CHECK(cudaFuncSetAttribute(m3::t6_tail, cudaFuncAttributeMaxDynamicSharedMemorySize, m3::T6_SMEM));
    C10_CUDA_CHECK(cudaFuncSetAttribute(m3::t6_tailq, cudaFuncAttributeMaxDynamicSharedMemorySize, m3::Q_SMEM));
    t6_init = true;
  }
}
void route2(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t ltarget,
            torch::Tensor pol, int64_t nsm, int64_t lag) {
  m3::T6Pol pl;
  TORCH_CHECK(pol.numel() == 12 && pol.scalar_type() == torch::kInt32 && !pol.is_cuda(), "policy table");
  memcpy(&pl, pol.data_ptr<int>(), sizeof(pl));
  TORCH_CHECK(ids.numel() <= m3::MAXR && lcount <= 32, "route limits");
  t6_setup();
  m3::moe6_route<<<1, m3::T6_RT, 0, at::cuda::getCurrentCUDAStream()>>>(
      ids.data_ptr<int>(), (int)ids.numel(), (int)lstart, (int)lcount, ws.data_ptr<int>(), rt.data_ptr<int>(), sr.data_ptr<int>(),
      (int)ltarget, pl, (int)nsm, (int)lag);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
// launched on an explicit (side) stream: python forks it after route2 and joins it before the post kernel
void tail_run(torch::Tensor w2p, torch::Tensor y, torch::Tensor ws, torch::Tensor g2, torch::Tensor tmaps, int64_t side, int64_t grid, int64_t quarters) {
  t6_setup();
  m3::T6P p;
  p.w2p = w2p.data_ptr<uint8_t>();
  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());
  p.ws = ws.data_ptr<int>();
  p.g2 = g2.data_ptr<float>();
  m3::T6Maps tm;
  memcpy(&tm, tmaps.data_ptr<uint8_t>() + 4 * sizeof(CUtensorMap), sizeof(tm));
  if (quarters) m3::t6_tailq<<<(unsigned)grid, m3::NTHR, m3::Q_SMEM, reinterpret_cast<cudaStream_t>(side)>>>(p, tm);
  else m3::t6_tail<<<(unsigned)grid, m3::NTHR, m3::T6_SMEM, reinterpret_cast<cudaStream_t>(side)>>>(p, tm);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif  // M3_KERNELS_ONLY
"""
_T6_CPP_SRC = r"""
void route2(torch::Tensor ids, int64_t lstart, int64_t lcount, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, int64_t ltarget,
            torch::Tensor pol, int64_t nsm, int64_t lag);
void tail_run(torch::Tensor w2p, torch::Tensor y, torch::Tensor ws, torch::Tensor g2, torch::Tensor tmaps, int64_t side, int64_t grid, int64_t quarters);
"""
TAIL_QUARTERS = True  # True: units of 64 rows (the K split between the two consumer groups); False: units of 128 rows (bitwise the lane's)
TAIL_LTARGET = -1     # >= 0: a fixed number of tail tiles; -1: from TAIL_TABLE
# tail tiles (W2 tiles of experts with <= 16 tokens, handed to the tail kernel) by the last partial wave r = tiles mod #SMs, bins of 12 (r // 12)
TAIL_TABLE = (12, 12, 24, 24, 20, 20, 24, 16, 12, 16, 20, 20)
# stored constants, chosen offline
_T6_EXT = {}


def _t6_src():
    return _M3_CUDA_SRC[:_M3_CUDA_SRC.index("struct GemmP {")].replace("@@WGMMA_RS@@", "") + _T6_CUDA_BODY


def _t6_ext(gen=False):
    tag = "gen" if gen else "ext"
    if tag not in _T6_EXT:
        src = _t6_src()
        flags = list(_M3_BUILD_FLAGS) + (["-DM3_GEN"] if gen else [])
        key = hashlib.sha1((src + _T6_CPP_SRC + " ".join(flags)).encode()).hexdigest()[:12]
        _T6_EXT[tag] = load_inline(name="moe006_t6_" + key, cpp_sources=_T6_CPP_SRC, cuda_sources=src,
                                   functions=["route2", "tail_run"], extra_cuda_cflags=flags)
    return _T6_EXT[tag]


# ----------------------------------------------------------------------------------------------- lossless repack
# Bit positions of a code's (sign, e1, e0, m) in the packed word, indexed [hr][hk][b]: hr = row g / g + 8 of the m16 slice,
# hk = k 2c.. / 2c + 8.., b = even / odd k (lo / hi half of the bf16x2 register): MOE-002's _PLACE[(hr, 2 hk + b)] (MOE-004).
_LPOS = [[[list(_PLACE[(hr, 2 * hk + b)]) for b in range(2)] for hk in range(2)] for hr in range(2)]


def _pack_rows(w, sf, perm):
    """One expert's matrix: codes uint8 [N, K/2] and E4M3 scale bytes uint8 [N, K/16], rows reordered by perm ->
    uint8 [N/256, K/128, 18432]: per (256-row block, 128-k stage) 16 KB of fragment words then 2 KB of scale words.
    A bit permutation: every code bit and scale byte appears exactly once."""
    n, k = w.shape[0], w.shape[1] * 2
    dev = w.device
    wp = w[perm]
    codes = torch.stack((wp & 15, wp >> 4), dim=-1).reshape(n, k)
    del wp
    # a negative block scale's sign moves into its 16 codes' signs (the scale byte keeps it: still a bijection); the kernels
    # use |scale|. No-op for positive scales.
    codes ^= ((sf[perm] >> 7).to(torch.uint8).repeat_interleave(16, dim=1) << 3)
    # n = cb*256 + w*32 + mt*16 + hr*8 + g ; k = ks*128 + i*32 + sh*16 + hk*8 + c*2 + b
    c6 = codes.reshape(n // 256, 8, 2, 2, 8, k // 128, 4, 2, 2, 4, 2).to(torch.int64)
    del codes
    pos = torch.tensor(_LPOS, dtype=torch.int64, device=dev)  # [hr][hk][b][sign, e1, e0, m]
    word = None
    for bi, sh_ in enumerate((3, 2, 1, 0)):
        part = ((c6 >> sh_) & 1) << pos[..., bi].reshape(1, 1, 1, 2, 1, 1, 1, 1, 2, 1, 2)
        word = part if word is None else word | part
        del part
    del c6
    word = word.sum(dim=(3, 8, 10))                           # cb w mt g ks i sh c
    word = word.permute(0, 4, 1, 5, 3, 7, 6, 2).contiguous()  # cb ks w i g c sh mt
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    codes_b = word.view(torch.uint8).reshape(n // 256, k // 128, 16384)
    s6 = sf[perm].reshape(n // 256, 8, 2, 2, 8, k // 128, 4, 2)   # cb w mt hr g ks p sh
    s6 = s6.permute(0, 5, 1, 4, 6, 2, 3, 7).contiguous()          # cb ks w g p mt hr sh
    sc_b = s6.reshape(n // 256, k // 128, 2048)
    return torch.cat((codes_b, sc_b), dim=2).contiguous()


def _mtile_of(wmt):
    """Packed (warp w, block mt) slot wmt = 2 w + mt -> the 16-row m-tile of the 256-row tile it holds: consumer warp
    w % 4 of warpgroup w // 4, m64 block mt."""
    return 8 * (wmt // 8) + 4 * (wmt % 2) + (wmt // 2) % 4


def _perm13(n_inter, dev):
    """W13 rows in packed order: m-tile mi of column block cb = 8 gate rows then the 8 matching up rows of inter
    columns cb*128 + 8 mi .. + 8 (SwiGLU stays inside one lane of the accumulator)."""
    pr = torch.arange(2 * n_inter, device=dev)
    cb, rem = pr // 256, pr % 256
    wmt, r16 = rem // 16, rem % 16
    return cb * 128 + _mtile_of(wmt) * 8 + (r16 % 8) + n_inter * (r16 // 8)


def _perm2(n, dev):
    pr = torch.arange(n, device=dev)
    cb, rem = pr // 256, pr % 256
    wmt, r16 = rem // 16, rem % 16
    return cb * 256 + _mtile_of(wmt) * 16 + r16


def _fast_scales(sf_u8):
    """Positive, normal, finite E4M3 block scales: the fast build's one shift-add scale decode is exact for these; any other
    scales (zero, subnormal, negative, NaN) use the M3_GEN build, exact for every E4M3 byte."""
    e = (sf_u8 >> 3) & 15
    return bool(((sf_u8 & 0x80) == 0).all()) and bool((e != 0).all()) and bool((sf_u8 != 0x7F).all())


def _lane_gen(weights):
    """True when the weights need the exact any-scale (M3_GEN) build."""
    sl = slice(LANE_EXPERTS[0], LANE_EXPERTS[0] + LANE_EXPERTS[1])
    return not (_fast_scales(weights["w13_sf"][sl].view(torch.uint8)) and _fast_scales(weights["w2_sf"][sl].view(torch.uint8)))


def _lane_prepare(weights, gen=None, ext=None, tail_ext=None):
    start, count = LANE_EXPERTS
    sl = slice(start, start + count)
    sf13 = weights["w13_sf"][sl].view(torch.uint8)
    sf2 = weights["w2_sf"][sl].view(torch.uint8)
    if gen is None:
        gen = _lane_gen(weights)
    dev = weights["w13"].device
    perm13 = _perm13(weights["w13"].shape[1] // 2, dev)
    perm2 = _perm2(weights["w2"].shape[1], dev)
    p13 = torch.stack([_pack_rows(weights["w13"][start + e], sf13[e], perm13) for e in range(count)])
    p2 = torch.stack([_pack_rows(weights["w2"][start + e], sf2[e], perm2) for e in range(count)])
    # activation rows sorted by route (x gathered each call; inter written by the W13 tiles): fixed buffers for the
    # tensor maps the GEMM reads them through
    xs = torch.zeros((LANE_MAXR, HID), dtype=torch.bfloat16, device=dev)
    inter = torch.zeros((LANE_MAXR, HID), dtype=torch.bfloat16, device=dev)
    torch.cuda.synchronize()
    if ext is None:
        ext = _m3_ext(gen)
    elif hasattr(ext, "result"):  # a build running in prepare()'s thread pool
        ext = ext.result()
    if tail_ext is not None and hasattr(tail_ext, "result"):
        tail_ext = tail_ext.result()
    _side_stream(dev)  # created here, outside any capture
    # Pure data (tensors, ints, bools): the extensions are looked up by name at call time (_m3_ext / _t6_ext), the side stream by device,
    # and the TMA descriptors, which encode the addresses of THIS state's xs / inter buffers, are encoded per call in _lane_run.
    return {
        "p13": p13, "p2": p2, "xs": xs, "inter": inter, "gen": bool(gen),
        "g13": (weights["w13_gs"][sl].float() * 128.0).contiguous(),
        "g2": (weights["w2_gs"][sl].float() * 128.0).contiguous(),
        "pw1": (weights["post_norm_w"].float() + 1.0).contiguous(),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
        # the tail kernel (its extension and its side stream are looked up at call time): the number of W2 tiles it takes
        # (-1: from the table, 0: none), its units, and the table (a host tensor)
        "tail": None if tail_ext is None else {"l": TAIL_LTARGET, "q": TAIL_QUARTERS, "tab": torch.tensor(TAIL_TABLE, dtype=torch.int32)},
    }


# MOE-011: the cold tiles' weight copies. The engine's words (MOE-002 layout, _repack_w13 / _repack_w2) re-ordered so that stage (expert,
# lane tile, ks) is 8 row groups x 2 chunks x 1152 B: row group w of a W13 tile cb = engine column block 4 cb + w // 2, half w % 2, K slice
# ks // 4, chunks 2 (ks % 4) .. + 1; of a W2 tile cb = engine row block 8 cb + w, K slice ks // 2, chunks 2 (ks % 2) .. + 1. A permutation of
# 2304 B blocks (lossless; the same E2M1 codes and E4M3 bytes as the engine copy). Same [e][tile][ks][18432] shape as the lane's p13 / p2.
def _cold_copies(est):
    E = est["w13"].shape[0]
    c13 = est["w13"].view(E, 32, 4, 2, 8, 4, 2304).permute(0, 1, 4, 5, 2, 3, 6).contiguous().view(E, 32, 32, 18432)
    c2 = est["w2"].view(E, 16, 8, 16, 2, 2304).permute(0, 1, 3, 4, 2, 5).contiguous().view(E, 16, 32, 18432)
    return {"c13": c13, "c2": c2}


def _lane_ok(cfg, state):
    return (state.get("lane") is not None and (cfg["local_start"], cfg["local_count"]) == LANE_EXPERTS
            and cfg["bs"] >= LANE_MIN_BS and cfg["top_k"] == TOP_K)


def _lane_run(data, state, only13=False, dbg=0, out=None):
    lane = state["lane"]
    ext = _m3_ext(lane["gen"])  # built (and cached) by prepare()
    cfg = data["config"]
    x = data["hidden_states"]
    if not x.is_contiguous():
        x = x.contiguous()
    ids = data["topk_ids"]
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    bs = x.shape[0]
    n = bs * TOP_K
    dev = x.device
    ws = torch.empty((512,), dtype=torch.int32, device=dev)
    rt = torch.empty((n,), dtype=torch.int32, device=dev)
    sr = torch.empty((n,), dtype=torch.int32, device=dev)
    y = lane["inter"] if only13 else torch.empty((n, HID), dtype=torch.bfloat16, device=dev)
    flags = (F_ONLY13 if only13 else 0) | dbg | F_PDL
    # the TMA descriptors of THIS state's xs / inter buffers, encoded on the host at launch (graph capture bakes them into the nodes)
    maps = ext.maps(lane["xs"], lane["inter"])
    tail = None if only13 else lane.get("tail")
    if tail is not None and tail["l"] != 0:
        # route (+ the cut of the tail tiles) -> fork -> the lane's GEMM on this stream, the tail kernel on the side stream -> join -> post
        main, side = torch.cuda.current_stream(), _side_stream(dev)
        tail_ext = _t6_ext(lane["gen"])  # built (and cached) by prepare()
        tail_ext.route2(ids, cfg["local_start"], cfg["local_count"], ws, rt, sr, int(tail["l"]), tail["tab"], lane["grid"], LANE_LAG)
        side.wait_stream(main)
        ext.gemm(lane["p13"], lane["p2"], lane["c13"], lane["c2"], x, lane["xs"], lane["inter"], y, ws, rt, lane["g13"], lane["g2"],
                 maps, flags, lane["grid"])
        tail_ext.tail_run(lane["p2"], y, ws, lane["g2"], maps, side.cuda_stream, lane["grid"], 1 if tail["q"] else 0)
        main.wait_stream(side)
    else:
        ext.route(ids, cfg["local_start"], cfg["local_count"], ws, rt, sr, LANE_LAG)
        ext.gemm(lane["p13"], lane["p2"], lane["c13"], lane["c2"], x, lane["xs"], lane["inter"], y, ws, rt, lane["g13"], lane["g2"],
                 maps, flags, lane["grid"])
    if only13:
        return lane["inter"], ws, rt, sr
    tw = data["topk_weights"]
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.to(torch.float32).contiguous()
    if out is None:
        out = torch.empty((bs, HID), dtype=torch.bfloat16, device=dev)
    ext.post(y, sr, tw, lane["pw1"], out, POST_NORM_EPS)
    return out


def _lane_kernel_fn(data, state):
    """bs <= LANE_MAX_BS in one pass; larger batches in token chunks of LANE_MAX_BS (tokens are independent; the chunks run back
    to back on the stream and share the lane's workspaces)."""
    bs = data["hidden_states"].shape[0]
    if bs <= LANE_MAX_BS:
        return _lane_run(data, state)
    out = torch.empty((bs, HID), dtype=torch.bfloat16, device=data["hidden_states"].device)
    cfg = data["config"]
    st = state["engine"].get((cfg["local_start"], cfg["local_count"]))
    for c0 in range(0, bs, LANE_MAX_BS):
        n = min(LANE_MAX_BS, bs - c0)
        sub = {"hidden_states": data["hidden_states"][c0:c0 + n], "topk_ids": data["topk_ids"][c0:c0 + n],
               "topk_weights": data["topk_weights"][c0:c0 + n], "config": dict(cfg, bs=n)}
        if st is not None and n <= min(CHUNK_ENGINE_MAX, ENGINE_MAX_BS):  # MOE-009: a short last chunk streams cheaper through the engine
            _engine_fn(sub, st, out=out[c0:c0 + n])
        else:
            _lane_run(sub, state, out=out[c0:c0 + n])
    return out


# --------------------------------------------------------------------------------------------- entry points
def _moe_prepare(weights):
    gen = _lane_gen(weights)
    eng_build = _Build(_eng_ext)  # nvcc for the four extensions while the GPU repacks the weights
    engf_build = _Build(_engf_ext)
    lane_build = _Build(_m3_ext, gen)
    tail_build = _Build(_t6_ext, gen)
    engine = {(0, 32): _engine_state(weights, 0, 32)}
    lane = _lane_prepare(weights, gen=gen, ext=lane_build, tail_ext=tail_build)
    lane.update(_cold_copies(engine[(0, 32)]))  # MOE-011
    eng_build.result()
    engf_build.result()
    torch.cuda.synchronize()
    return {"engine": engine, "lane": lane}


def _moe_kernel_fn(data, state):
    cfg = data["config"]
    st = state["engine"].get((cfg["local_start"], cfg["local_count"]))
    if st is not None and cfg["bs"] <= ENGINE_MAX_BS and data["hidden_states"].shape[0] <= ENGINE_MAX_BS:
        return _engine_fn(data, st)
    if _lane_ok(cfg, state):
        return _lane_kernel_fn(data, state)
    raise NotImplementedError("only this GPU's ep8 bank of 32 experts is prepared (as in the baseline)")




# =====================================================================================================================
# PF-002: the routed experts as a grouped big-M NVFP4 GEMM (prefill_layer lab/micro/pf002_moe.py; lab/reports/PF-002/log.md)
# =====================================================================================================================
# route (one CTA: stable sort of the local (token, slot) pairs by expert, chunks of <= 256 routes per expert) -> gather (activation
# rows in route order) -> W13 (+ SwiGLU) and W2 as persistent grouped GEMMs over (chunk, 128- or 256-row block) tiles: per 64-k stage
# one bulk copy of packed NVFP4 weights + TMA boxes of bf16 activations, the NVFP4 codes decoded EXACTLY to bf16 in registers (the
# moe_v15 lane's 9-op decoder; e2m1 x E4M3 has <= 6 significant bits; the FP32 global scale multiplies the FP32 accumulators),
# wgmma RS m64nNk16 (N 32 / 64 / 128 / 192 / 256 by chunk size), FP32 accumulation, one kernel per tile set (PDL-chained) -> the
# moe_v15 lane's post kernel (FP32 rmsnorm(y (1 + w)) per local slot, weighted sum in slot order, bf16 out). Deterministic (stable
# route order, every output element from one fixed-order FP32 sum), CUDA-graph capturable, no host syncs; the repack is a lossless
# bit permutation of the NVFP4 codes and E4M3 bytes; nothing is cached across calls.
import hashlib as _pf2_hashlib  # noqa: E402
import threading as _pf2_threading  # noqa: E402
PF2_KDIM = 4096
PF2_NWT13, PF2_NWT2 = 64, 32
PF2_WST = 4608
PF2_POST_NORM_EPS = 1e-8
PF2_W_CNT, PF2_W_OFF, PF2_W_NCH, PF2_W_CTR13, PF2_W_CTR2, PF2_W_R, PF2_W_NBIG, PF2_W_CTR13B, PF2_W_CTR2B, PF2_W_CH = 0, 32, 65, 66, 67, 68, 69, 70, 71, 128
W_CTR13C, W_CTR2C, W_NMID = 72, 73, 74
PF2_CLS_N = (32, 64, 96, 128, 160, 192, 224, 256)

_pf2_CUDA_SRC = '// PFT-078 v5: PFT-068b v3 + fs (independent split-table loads; lab/micro/pft078_arms.py p68_fs)\n// PFT-053 (lab/micro/pft053_patch.py): R4_SMLEAN=1 R4_A1M=1 R4_SHFL4=1 PFT53_E3_33=0 PFT53_E3W=0 PFT53_EXIT2=0 PFT53_HSLEEP=0 PFT53_ORA=0 PFT53_CLSMASK=0\n#define R4_SMLEAN 1\n#define PF68_R8Q 4  // PFT-068b: K-pieces per split W2 tile\n#define R4_A1M 1\n#define R4_SHFL4 1\n#define PFT53_E3_33 0\n#define PFT53_E3W 0\n#define PFT53_EXIT2 0\n#define PFT53_HSLEEP 0\n#define PFT53_ORA 0\n#define PFT53_CLSMASK 0\n#ifndef R4_HOT1X\n#define R4_HOT1X 0\n#endif\n#ifndef R4_SHFL4\n#define R4_SHFL4 0\n#endif\n#ifndef R4_SMLEAN\n#define R4_SMLEAN 0\n#endif\n#ifndef R4_NS2\n#define R4_NS2 4\n#endif\n#ifndef R4_A1M\n#define R4_A1M 0\n#endif\n// PFT-017 levers (pft017_patch.py): S1 = s1_ts1_hwe, E3 = e3_strict, Z1 = 256-aligned bases at 2048 <= T <= 4096\n#define PFT17_S1 1\n#define PFT17_E3 1\n#define PFT17_Z1 1\n\n#ifndef PF2_KERNELS_ONLY\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#endif\n#include <cuda.h>\n#include <cudaTypedefs.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n\n#define DEV __device__ __forceinline__\n\nnamespace pft508_v7_pf2 {\nconstexpr int KDIM = 4096, KS = 64, NKS = KDIM / KS;\nconstexpr int WCODE = 4096, WSC = 512, WST = WCODE + WSC;   // one 128-row block\'s 64-k stage\nconstexpr int WST2 = 2 * WST;                               // a 256-row tile\'s 64-k stage = the packed layout\'s stage stride\nconstexpr int WSLOT = 2 * WST2;                             // weight slot: a 256-row tile\'s 128-k stage (two 64-k stages)\nconstexpr int XST = 256 * KS * 2;                           // activation slot: 32 KB (N <= 256 rows x 64 k, or N <= 128 x 128 k)\nconstexpr int NTHR = 384;\n#ifndef PF2_NS\n#define PF2_NS 4\n#endif\nconstexpr int NS = PF2_NS;\nconstexpr int OFF_X = 0;\nconstexpr int OFF_W = NS * XST;\nconstexpr int OFF_STG = OFF_W + NS * WSLOT;\nconstexpr int OFF_TQ = OFF_STG + 8 * 512;\nconstexpr int OFF_BAR = OFF_TQ + 2 * 16;              // full[NS], empty[NS], tfull[2], tempty[2]\nconstexpr int SMEM = OFF_BAR + (2 * NS + 4) * 8 + 1024;\nconstexpr int W_CNT = 0, W_OFF = 32, W_NCH = 65, W_CTR13 = 66, W_CTR2 = 67, W_R = 68, W_NBIG = 69, W_CTR13B = 70, W_CTR2B = 71,\n              W_CTR13C = 72, W_CTR2C = 73, W_NMID = 74, W_ACT2 = 75, W_NHI = 76, W_CH = 128;\n// size classes of a route chunk: N = 32 (c + 1) (wgmma width = TMA box rows); classes 0-2 (N <= 96) run 256-row tiles with two\n// accumulator chains (MB 2; <= 16 routes on mma.sync), classes 3 / 5 / 7 (N 128 / 192 / 256) 128-row tiles with one chain (MB 1).\n// Three tile-set kernels (ptxas keeps a function\'s wgmmas pipelined only for some width sets: measured by SASS census, e.g. MB1\n// {128, 192, 256} yes, 4 MB1 widths no, MB2 {32, 64} / {32, 96} / {96} yes, {64, 96} no): TS 1 = MB1 {128, 192, 256}, TS 3 = MB2 {96},\n// TS 2 = MB2 {32, 64} + the mma.sync path; chunk list order: TS 1\'s chunks [0, nbig), TS 3\'s [nbig, nmid), TS 2\'s [nmid, nch)\nDEV int cls_n(int c) { return 32 * (c + 1); }  // class c: N = 32 (c + 1), c = 0 .. 7\n// the class of a remainder of r routes: the smallest compiled width holding it (32 / 64 / 96 two-chain, 128 / 192 / 256 one-chain)\n#ifndef PF2_TS3\n#define PF2_TS3 0  // the TS 3 kernel (two-chain N 96) between TS 1 and TS 2: measured SLOWER at T 753 (PDL launch order: TS 2 waits for every\n                   // TS 3 CTA to start, i.e. for TS 1\'s tail) -> off: 65-96 routes run on TS 1\'s N 128\n#endif\nDEV int cls_of(int r) {\n  return r <= 0 ? -1 : r <= 32 ? 0 : r <= 64 ? 1 : (PF2_TS3 && r <= 96) ? 2 : r <= 128 ? 3 : r <= 192 ? 5 : 7;\n}\n// classes <= PF2_TWO_MAX run 256-row tiles (MB 2: N 32 / 64), the others 128-row tiles (MB 1: N 128 / 192 / 256). The two tile sets\n// are separate kernels: ptxas serializes every wgmma of a function that holds both (and the two-chain N = 128 path), measured by SASS.\n#define PF2_TWO_MAX 2\n#ifndef PFT17_S1\n#define PFT17_S1 0\n#endif\n#ifndef PFT17_E3\n#define PFT17_E3 0\n#endif\n#ifndef PFT17_Z1\n#define PFT17_Z1 0\n#endif\n#define PFT17_Z1_LO 16384  // PFT-017 Z1: pairs (T x 8) from which / up to which expert bases are 256-aligned\n#define PFT17_Z1_HI 32768\n// PFT-053 M3 (E3W): the promotions `resc` already decided stay; further candidates (nfull >= 1, a 1..64 remainder) are promoted\n// largest remainder first (ties: lower expert), as many as fit TS 1\'s current wave: t = TS 1 tiles (96 per class 5 / 7 chunk, 48 per\n// class 3 chunk, PFT-017 S1), slack = (grid - t % grid) % grid; k promotions add 48 k tiles and keep ceil(t / grid) iff 48 k <= slack.\n// lane = expert, whole warp; deterministic (counts only)\nDEV bool pft53_e3w(const bool resc, const int nfull, const int rem, const int totfull, const int grid, const int lane) {\n  const int c2 = cls_of(resc ? 64 + rem : rem);\n  const int nhi = totfull + __popc(__ballot_sync(0xffffffffu, c2 >= 5));\n  const int nlo = __popc(__ballot_sync(0xffffffffu, c2 > PF2_TWO_MAX && c2 < 5));\n  const int t = nhi * 96 + nlo * 48;\n  const int slack = ((grid - t % grid) % grid) / 48;\n  const bool cand = !resc && nfull >= 1 && rem >= 1 && rem <= 64;\n  int crank = 0;\n  for (int j = 0; j < 32; ++j) {\n    const int rj = __shfl_sync(0xffffffffu, rem, j);\n    const bool cj = __shfl_sync(0xffffffffu, (int)cand, j) != 0;\n    crank += cj && ((rj > rem) || (rj == rem && j < lane));\n  }\n  return resc || (cand && crank < slack);\n}\n// PF-005 (fused kernels, order 1): the static tile-cost model behind ws[W_ACT2]: us per tile of TS 1 by class (N 256 / 192 / 128) and of\n// TS 2 (class 0: <= 32 routes, class 1: 33-64), and a bias on TS 2\'s share (constants chosen offline, passed by value)\nstruct CostM {\n  float c7, c5, c3, cs0, cs1, bias;\n};\n// TS 2\'s share of the SMs (lane = expert; nfull full chunks, a remainder of class cls): fixed-order warp sums, deterministic\nDEV int act2_of(const int nfull, const int rem, const int cls, const int grid, const CostM& cm) {\n  float w1 = (float)nfull * 96.f * cm.c7, w2 = 0.f;\n  if (rem > 0) {\n    if (cls > PF2_TWO_MAX) w1 += 96.f * (cls == 7 ? cm.c7 : cls >= 5 ? cm.c5 : cm.c3);\n    else w2 = 48.f * (cls == 0 ? cm.cs0 : cm.cs1);\n  }\n#pragma unroll\n  for (int o = 16; o; o >>= 1) {\n    w1 += __shfl_xor_sync(0xffffffffu, w1, o);\n    w2 += __shfl_xor_sync(0xffffffffu, w2, o);\n  }\n  if (w2 <= 0.f) return 0;\n  if (w1 <= 0.f) return grid;\n  const int a = (int)((float)grid * w2 / (w1 + w2) * cm.bias + 0.5f);\n  return a < 1 ? 1 : a > grid - 1 ? grid - 1 : a;\n}\n\nstruct GP {\n  const uint8_t* w;      // packed weights [32][nwt / 2][NKS][2][WST]\n  const float* gsc;      // per expert: global scale x 128\n  __nv_bfloat16* out;    // mode 0: inter [Rmax, 4096]; mode 1: y [Rmax, 4096]\n  int* ws;\n  int nwt;               // 128-row blocks per expert: 64 (W13) / 32 (W2)\n  int ctr;\n  float* ssp;            // W2 (post v3): per route, per 16-column group: the FP32 sum of squares of bf16(y) * (1 + w); null: off\n  int small_mma;         // class 0 (<= 32 routes) tiles on mma.sync m16n8k16 (1) or on wgmma n32 (0)\n  const float* pw1;      // the post-expert norm\'s (1 + w), FP32 [4096]\n  long long* trace;      // lab-only (-DPF2_TRACE): per CTA, per tile (cls | n << 8 | e << 20, t0, t1, clocks)\n};\nstruct Maps {\n  CUtensorMap m[8];      // B operand boxes {64 k, 32 (c + 1) rows}\n};\n\nDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nDEV void mbar_init(uint32_t bar, int cnt) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(bar), "r"(cnt) : "memory");\n}\n#ifdef PF30_WATCHDOG\n// PF-030, LAB BUILDS ONLY (-DPF30_WATCHDOG; never in a submission): every mbarrier wait and the W2 producer\'s dn spin are bounded by an\n// ITERATION COUNT (no clock read) and report + trap instead of hanging (r44\'s first HWE call hung ~15 GPU-min on an 8-arrival barrier)\n#ifndef PF30_WD_SPINS\n#define PF30_WD_SPINS (1u << 22)\n#endif\n__device__ __noinline__ void pf30_wd_fail(const char* what, uint32_t a, uint32_t b) {\n  printf("PF30 WATCHDOG %s: block %d thread %d (%u, %u)\\n", what, (int)blockIdx.x, (int)threadIdx.x, a, b);\n  __trap();\n}\n#endif\nDEV void mbar_wait(uint32_t bar, uint32_t ph) {\n#ifdef PF30_WATCHDOG\n  for (uint32_t i = 0;; ++i) {\n    uint32_t ok;\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n                 : "=r"(ok) : "r"(bar), "r"(ph) : "memory");\n    if (ok) return;\n    if (i >= PF30_WD_SPINS) pf30_wd_fail("mbar_wait", bar, ph);\n  }\n#else\n  asm volatile("{\\n .reg .pred p;\\n LAB_WAIT:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra LAB_WAIT;\\n}\\n"\n               ::"r"(bar), "r"(ph) : "memory");\n#endif\n}\nDEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(bar) : "memory"); }\nDEV void mbar_expect_tx(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"(tx) : "memory");\n}\nDEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\nDEV void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\\n"\n               ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");\n}\n// PF-008 PDL rule: a kernel launched with the programmatic-serialization attribute must read what its PDL predecessor wrote through PLAIN\n// pointers. A `const T* __restrict__` parameter compiles to ld.global.nc (SASS LDG.E.CONSTANT), which ptxas may schedule ABOVE\n// griddepcontrol.wait (it then reads the previous call\'s values); a plain LDG.E stays below it. __restrict__ stays on true constants\n// (weights written in prepare()) and on pure outputs.\nDEV void griddep_wait() { asm volatile("griddepcontrol.wait;\\n" ::: "memory"); }\nDEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory"); }\nDEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\nDEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int K> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(K) : "memory"); }\ntemplate <int R> DEV void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(R)); }\ntemplate <int R> DEV void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" ::"n"(R)); }\nDEV uint64_t desc_sw128(uint32_t saddr) {\n  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);\n}\ntemplate <int N> DEV void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t b);\n@@WGMMA@@\ntemplate <int NR> DEV void fence_acc(float (&a)[NR]) {\n#pragma unroll\n  for (int i = 0; i < NR; ++i) asm volatile("" : "+f"(a[i])::"memory");\n}\nDEV void stsm_x4_t(uint32_t a, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\\n"\n               ::"r"(a), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");\n}\nDEV void stsm_x2_t(uint32_t a, uint32_t v0, uint32_t v1) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};\\n"\n               ::"r"(a), "r"(v0), "r"(v1) : "memory");\n}\nDEV void stsm_x1_t(uint32_t a, uint32_t v0) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};\\n"\n               ::"r"(a), "r"(v0) : "memory");\n}\nDEV void mma16816(float* d, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\nDEV void ldsm_x4(uint32_t (&r)[4], uint32_t a) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"\n               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));\n}\nDEV void ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t a) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n" : "=r"(r0), "=r"(r1) : "r"(a));\n}\nDEV uint4 lds128(uint32_t a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\nDEV uint2 lds64(uint32_t a) {\n  uint2 v;\n  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");\n  return v;\n}\nDEV uint32_t lds32(uint32_t a) {\n  uint32_t v;\n  asm volatile("ld.shared.u32 %0, [%1];\\n" : "=r"(v) : "r"(a) : "memory");\n  return v;\n}\nDEV void sts128(uint32_t a, int4 v) {\n  asm volatile("st.shared.v4.s32 [%0], {%1,%2,%3,%4};\\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n}\nDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));\n  return d;\n}\nDEV uint32_t bfmul(uint32_t a, __nv_bfloat162 b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), b);\n  return *reinterpret_cast<uint32_t*>(&r);\n}\nDEV uint32_t pack2(float lo, float hi) {\n  __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);\n  return *reinterpret_cast<uint32_t*>(&r);\n}\nDEV float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }\n\n// the moe_v15 lane\'s exact decode (MOE-004\'s 9-op word layout): bf16 e2m1 x 2^-126 times the E4M3 scale as bf16 x 2^119\n#if R4_A1M\n__device__ uint32_t g_pf2_mul16 = 16u;\n#if R4_A1M\nDEV void decode_a1(uint32_t q, uint32_t S, uint32_t (&a)[4], uint32_t m_a1) {\n  const uint32_t r0 = q & 0x81C081C0u;\n  const uint32_t r1 = ((q & 0x001B001Bu) * m_a1) & 0x81C081C0u;\n  const uint32_t r2 = __funnelshift_r(q, q, 3) & 0x81C081C0u;\n  const uint32_t r3 = __funnelshift_r(q, q, 6) & 0x81C081C0u;\n  const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&S);\n  const __nv_bfloat162 slo = __low2bfloat162(s2), shi = __high2bfloat162(s2);\n  a[0] = bfmul(r0, slo);\n  a[1] = bfmul(r1, shi);\n  a[2] = bfmul(r2, slo);\n  a[3] = bfmul(r3, shi);\n}\n#endif\nDEV void decode(uint32_t q, uint32_t S, uint32_t (&a)[4]) {\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  decode_a1(q, S, a, m16 * 0x108u + 4u);\n}\n#else\nDEV void decode(uint32_t q, uint32_t S, uint32_t (&a)[4]) {\n  const uint32_t r0 = q & 0x81C081C0u;\n  const uint32_t r1 = __funnelshift_r(q, q, 6) & 0x81C081C0u;\n  const uint32_t r2 = (q << 4) & 0x81C081C0u;\n  const uint32_t r3 = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);\n  const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&S);\n  const __nv_bfloat162 slo = __low2bfloat162(s2), shi = __high2bfloat162(s2);\n  a[0] = bfmul(r0, slo);\n  a[1] = bfmul(r1, shi);\n  a[2] = bfmul(r2, slo);\n  a[3] = bfmul(r3, shi);\n}\n__device__ uint32_t g_pf2_mul16 = 16u;\n#endif\nDEV uint32_t scale_bits(uint32_t sw4, int hh, uint32_t m16) {\n#ifdef PF2_GEN\n  const uint32_t b = (hh ? prmt(sw4, 0u, 0x4341u) : sw4) & 0x007F007Fu;\n  return bfmul(bfmul(b << 4, __floats2bfloat162_rn(0x1p127f, 0x1p127f)), __floats2bfloat162_rn(0x1p112f, 0x1p112f));\n#else\n  const uint32_t sbits = hh ? prmt(sw4, 0u, 0x4341u) : (sw4 & 0x00FF00FFu);\n  return sbits * m16 + 0x77807780u;\n#endif\n}\n#if R4_SHFL4\nDEV uint32_t scale_lane1(uint32_t saddr, uint32_t lane_off, uint32_t psel, uint32_t m16) {\n  const uint32_t sw4 = lds32(saddr + lane_off);\n#ifdef PF2_GEN\n  const uint32_t b = prmt(sw4, 0u, psel) & 0x007F007Fu;\n  return bfmul(bfmul(b << 4, __floats2bfloat162_rn(0x1p127f, 0x1p127f)), __floats2bfloat162_rn(0x1p112f, 0x1p112f));\n#else\n  return prmt(sw4, 0u, psel) * m16 + 0x77807780u;\n#endif\n}\nDEV void fdec4_shfl(const uint4 cw, uint32_t saddr, uint32_t lane_off, uint32_t psel, uint32_t m16, uint32_t (&F)[4][4]) {\n  const uint32_t sm = scale_lane1(saddr, lane_off, psel, m16);\n  const uint32_t s0 = sm;\n  const uint32_t s1 = sm;\n  const uint32_t s2 = sm;\n  const uint32_t s3 = sm;\n#if R4_A1M\n  const uint32_t ma1 = m16 * 0x108u + 4u;\n  decode_a1(cw.x, s0, F[0], ma1);\n  decode_a1(cw.y, s1, F[1], ma1);\n  decode_a1(cw.z, s2, F[2], ma1);\n  decode_a1(cw.w, s3, F[3], ma1);\n#else\n  decode(cw.x, s0, F[0]);\n  decode(cw.y, s1, F[1]);\n  decode(cw.z, s2, F[2]);\n  decode(cw.w, s3, F[3]);\n#endif\n}\n#endif\n\n// ------------------------------------------------------------------------------------------------ grouped GEMM\n// tile t: the first nbig * nwt tiles are 128-row blocks of the chunks of class 3 / 4 (chunk t / nwt, block t % nwt), the rest 256-row\n// tiles (two blocks) of the class 0-2 chunks (chunk nbig + t\' / (nwt / 2), tile t\' % (nwt / 2)); chunks are in the route kernel\'s order\n// TS 1: the 128-row tiles of chunks [0, nbig) (tile t: chunk t / nwt, block t % nwt); TS 2: the 256-row tiles of chunks [nbig, nch)\ntemplate <int TS, int VAR>\nDEV void producer(const GP& p, const Maps& tm, uint8_t* smem, const int nch, const int nbig) {\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NS * 8, TFULL = EMPTY + NS * 8, TEMPTY = TFULL + 16;\n  const int nwt = p.nwt, nwt2 = nwt >> 1;\n  const int nmid = p.ws[W_NMID];\n  const int per = TS == 1 ? nwt : nwt2;\n  const int c0 = TS == 1 ? 0 : TS == 3 ? nbig : nmid;\n  const int ntiles = (TS == 1 ? nbig : TS == 3 ? nmid - nbig : nch - nmid) * per;\n  const int ctr = TS == 1 ? p.ctr : TS == 3 ? p.ctr + 6 : p.ctr + 4;\n  const int4* chl = reinterpret_cast<const int4*>(p.ws + W_CH);\n  uint32_t s = 0, tq = 0;\n  int t = atomicAdd(p.ws + ctr, 1);\n  while (true) {\n    const bool done = t >= ntiles;\n    int4 ch = make_int4(-1, 0, 0, 0), ent = make_int4(-1, 0, 0, 0);\n    int wt = 0;\n    if (!done) {\n      const int ci = t / per;\n      ch = __ldcg(chl + c0 + ci);\n      wt = t - ci * per;\n      ent = make_int4(ch.x, wt, ch.y, ch.z | (ch.w << 16));\n    }\n    const uint32_t qs = tq & 1;\n    if (tq >= 2) mbar_wait(TEMPTY + qs * 8, ((tq >> 1) - 1) & 1);\n    sts128(sb + OFF_TQ + qs * 16, ent);\n    mbar_arrive(TFULL + qs * 8);\n    ++tq;\n    if (done) break;\n    const int cls = ch.w;\n    // class 0-2 (256-row tiles): 128-k stages (32 per tile): 18 KB of weights + two {64 k, N} boxes; class 3-4 (128-row tiles):\n    // 64-k stages (64 per tile): 4.5 KB + one box\n    const bool two = cls <= PF2_TWO_MAX;\n    const int nst = two ? NKS / 2 : NKS;\n    const CUtensorMap* map = &tm.m[cls];\n    const uint32_t box = (uint32_t)cls_n(cls) * 128u;\n    const uint32_t wbytes = two ? WSLOT : WST;\n    const uint32_t xbytes = two ? 2 * box : box;\n    const size_t wstep = two ? WSLOT : WST2;\n    const uint8_t* wsrc = two ? p.w + (size_t)(ch.x * nwt2 + wt) * NKS * WST2\n                              : p.w + (size_t)(ch.x * nwt2 + (wt >> 1)) * NKS * WST2 + (wt & 1) * WST;\n    int tn = 0;\n    for (int ks = 0; ks < nst; ++ks, ++s) {\n      if (ks == nst - 8) tn = atomicAdd(p.ws + ctr, 1);  // the next tile, drawn early: its round trip hides behind 8 stages\n      const int slot = (int)(s % NS);\n      if (s >= (uint32_t)NS) mbar_wait(EMPTY + slot * 8, ((s / NS) - 1) & 1);\n      if (VAR == 3) {\n        mbar_arrive(FULL + slot * 8);\n      } else {\n        mbar_expect_tx(FULL + slot * 8, wbytes + xbytes);\n        bulk_g2s(sb + OFF_W + slot * WSLOT, wsrc + (size_t)ks * wstep, wbytes, FULL + slot * 8);\n        if (two) {\n          tma2d(sb + OFF_X + slot * XST, map, FULL + slot * 8, ks * 2 * KS, ch.y);\n          tma2d(sb + OFF_X + slot * XST + box, map, FULL + slot * 8, ks * 2 * KS + KS, ch.y);\n        } else {\n          tma2d(sb + OFF_X + slot * XST, map, FULL + slot * 8, ks * KS, ch.y);\n        }\n      }\n    }\n    t = tn;\n  }\n}\n\n// the epilogue of one 128-row block (block index wb of the expert\'s packed rows) from its accumulators\ntemplate <int MODE, int N>\nDEV void epilogue(const GP& p, const float (&acc)[N / 2], const uint32_t stg, const int wb, const int rbase, const int n,\n                  const float gs, const int w, const int lane) {\n  if (MODE == 0) {\n    // acc[4i + 0/1] = gate row g (inter col j0 + g), routes 8i + 2c (+1); acc[4i + 2/3] = the up row (g + 8)\n    const int j0 = wb * 64 + w * 8;\n#pragma unroll\n    for (int jp = 0; jp < N / 32; ++jp) {\n      uint32_t v[4];\n#pragma unroll\n      for (int u = 0; u < 4; ++u) {\n        const int i = jp * 4 + u;\n        const float g0 = acc[4 * i] * gs, g1 = acc[4 * i + 1] * gs;\n        const float u0 = acc[4 * i + 2] * gs, u1 = acc[4 * i + 3] * gs;\n        v[u] = pack2(silu(g0) * u0, silu(g1) * u1);\n      }\n      stsm_x4_t(stg + lane * 16, v[0], v[1], v[2], v[3]);\n      __syncwarp();\n      const int route = jp * 32 + lane;\n      if (route < n) {\n        const uint4 val = lds128(stg + lane * 16);\n        *reinterpret_cast<uint4*>(p.out + (size_t)(rbase + route) * KDIM + j0) = val;\n      }\n      __syncwarp();\n    }\n  } else {\n    // acc[4i + 0/1] = output col c0 + g, routes 8i + 2c (+1); acc[4i + 2/3] = col c0 + 8 + g\n    const int c0 = wb * 128 + w * 16;\n    const int mi = lane >> 3, rr = lane & 7;\n    const int rl = 8 * (mi >> 1) + rr, hf = mi & 1;\n    const uint32_t sta = stg + rl * 32 + ((hf ^ ((rl >> 2) & 1)) << 4);\n    const int ql = lane >> 1, qh = lane & 1;\n    const uint32_t lda = stg + ql * 32 + ((qh ^ ((ql >> 2) & 1)) << 4);\n#ifdef PF2_SSP\n    const int g = lane >> 2, c = lane & 3;\n    const bool want_ss = p.ssp != nullptr;\n    const float pwl = want_ss ? p.pw1[c0 + g] : 0.f, pwh = want_ss ? p.pw1[c0 + 8 + g] : 0.f;\n#endif\n#pragma unroll\n    for (int jp = 0; jp < N / 16; ++jp) {\n      const int i0 = 2 * jp, i1 = 2 * jp + 1;\n      const uint32_t v0 = pack2(acc[4 * i0] * gs, acc[4 * i0 + 1] * gs);\n      const uint32_t v1 = pack2(acc[4 * i0 + 2] * gs, acc[4 * i0 + 3] * gs);\n      const uint32_t v2 = pack2(acc[4 * i1] * gs, acc[4 * i1 + 1] * gs);\n      const uint32_t v3 = pack2(acc[4 * i1 + 2] * gs, acc[4 * i1 + 3] * gs);\n#ifdef PF2_SSP\n      if (want_ss) {\n        // routes 8 i + 2 c + e: cols c0 + g (v0 / v2) and c0 + 8 + g (v1 / v3), summed over the 8 lanes of each c (fixed tree)\n        const uint32_t lo[2] = {v0, v2}, hi[2] = {v1, v3};\n#pragma unroll\n        for (int ii = 0; ii < 2; ++ii)\n#pragma unroll\n          for (int e = 0; e < 2; ++e) {\n            const __nv_bfloat162 l2 = *reinterpret_cast<const __nv_bfloat162*>(&lo[ii]);\n            const __nv_bfloat162 h2 = *reinterpret_cast<const __nv_bfloat162*>(&hi[ii]);\n            const float a = (e ? __high2float(l2) : __low2float(l2)) * pwl;\n            const float b = (e ? __high2float(h2) : __low2float(h2)) * pwh;\n            float part = fmaf(a, a, b * b);\n            part += __shfl_xor_sync(0xffffffffu, part, 4);\n            part += __shfl_xor_sync(0xffffffffu, part, 8);\n            part += __shfl_xor_sync(0xffffffffu, part, 16);\n            const int route = 8 * (2 * jp + ii) + 2 * c + e;\n            if (g == 0 && route < n) p.ssp[(size_t)(rbase + route) * 256 + (c0 >> 4)] = part;\n          }\n      }\n#endif\n      stsm_x4_t(sta, v0, v1, v2, v3);\n      __syncwarp();\n      const int route = jp * 16 + ql;\n      if (route < n) {\n        const uint4 val = lds128(lda);\n        *reinterpret_cast<uint4*>(p.out + (size_t)(rbase + route) * KDIM + c0 + 8 * qh) = val;\n      }\n      __syncwarp();\n    }\n  }\n}\n\n// one tile: MB = 1 (128 rows, one accumulator chain) or 2 (256 rows: blocks 2 wt and 2 wt + 1, two chains, their wgmmas interleaved)\n#ifdef PF2_NOINLINE\n#define PF2_RT __device__ __noinline__\n#else\n#define PF2_RT DEV\n#endif\ntemplate <int MODE, int N, int MB, int VAR>\nPF2_RT void run_tile(const GP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, const uint32_t tqi) {\n  constexpr int NR = N / 2;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NS * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wofs = sb + OFF_W + w * 512 + lane * 16;\n  const uint32_t sofs = sb + OFF_W + WCODE + w * 64 + g * 8;\n  float acc0[NR], acc1[MB == 2 ? NR : 1];\n#pragma unroll\n  for (int i = 0; i < NR; ++i) acc0[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < (MB == 2 ? NR : 1); ++i) acc1[i] = 0.f;\n  int prev = -1;\n  uint32_t fa[MB][4][4], fb[MB][4][4];\n// one 64-k step: decode the warp\'s MB fragments x 4 k16 steps at weight byte offset WOFF of slot SLOT into F, then the 4 x MB wgmmas\n// on the activation box at XOFF (alternating the chains), commit\n#define PF2_SUB(F, SLOT, WOFF, XOFF)                                                                     \\\n  {                                                                                                      \\\n    _Pragma("unroll") for (int h = 0; h < MB; ++h) {                                                     \\\n      const uint4 cw = lds128(wofs + (SLOT) * WSLOT + (WOFF) + h * WST);                                 \\\n      const uint2 sw = lds64(sofs + (SLOT) * WSLOT + (WOFF) + h * WST);                                  \\\n      if (VAR == 1) {                                                                                    \\\n        _Pragma("unroll") for (int j = 0; j < 4; ++j) {                                                  \\\n          F[h][0][j] = cw.x; F[h][1][j] = cw.y; F[h][2][j] = cw.z; F[h][3][j] = cw.w ^ sw.x;             \\\n        }                                                                                                \\\n      } else {                                                                                           \\\n        decode(cw.x, scale_bits(sw.x, 0, m16), F[h][0]);                                                 \\\n        decode(cw.y, scale_bits(sw.x, 1, m16), F[h][1]);                                                 \\\n        decode(cw.z, scale_bits(sw.y, 0, m16), F[h][2]);                                                 \\\n        decode(cw.w, scale_bits(sw.y, 1, m16), F[h][3]);                                                 \\\n      }                                                                                                  \\\n    }                                                                                                    \\\n    wgmma_fence();                                                                                       \\\n    const uint64_t d = desc_sw128(sb + OFF_X + (SLOT) * XST + (XOFF));                                   \\\n    _Pragma("unroll") for (int st = 0; st < 4; ++st) {                                                   \\\n      wgmma_rs<N>(acc0, F[0][st], d + 2 * st);                                                           \\\n      if constexpr (MB == 2) wgmma_rs<N>(acc1, F[MB - 1][st], d + 2 * st);                               \\\n    }                                                                                                    \\\n    wgmma_commit();                                                                                      \\\n  }\n#define PF2_RELEASE_PREV()                                                                               \\\n  if (prev >= 0) {                                                                                       \\\n    __syncwarp();                                                                                        \\\n    if (lane == 0) mbar_arrive(EMPTY + prev * 8);                                                        \\\n  }\n  if constexpr (MB == 2) {\n    // 128-k stages: two 64-k steps per slot; the slot is released once its second step\'s group is done (the next stage\'s first wait)\n    for (int ks = 0; ks < NKS / 2; ++ks) {\n      const int slot = (int)(s % NS);\n      mbar_wait(FULL + slot * 8, (s / NS) & 1);\n      PF2_SUB(fa, slot, 0, 0)\n      wgmma_wait<1>();\n      PF2_RELEASE_PREV()\n      PF2_SUB(fb, slot, WST2, N * 128)\n      wgmma_wait<1>();\n      prev = slot;\n      ++s;\n    }\n  } else {\n    for (int ks = 0; ks < NKS; ks += 2) {\n      {\n        const int slot = (int)(s % NS);\n        mbar_wait(FULL + slot * 8, (s / NS) & 1);\n        PF2_SUB(fa, slot, 0, 0)\n        wgmma_wait<1>();\n        PF2_RELEASE_PREV()\n        prev = slot;\n        ++s;\n      }\n      {\n        const int slot = (int)(s % NS);\n        mbar_wait(FULL + slot * 8, (s / NS) & 1);\n        PF2_SUB(fb, slot, 0, 0)\n        wgmma_wait<1>();\n        PF2_RELEASE_PREV()\n        prev = slot;\n        ++s;\n      }\n    }\n  }\n#undef PF2_SUB\n#undef PF2_RELEASE_PREV\n  wgmma_wait<0>();\n  fence_acc(acc0);\n  if constexpr (MB == 2) fence_acc(acc1);\n  __syncwarp();\n  if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n  const int e = ent.x, wt = ent.y, rbase = ent.z, n = ent.w & 0xFFFF;\n  const float gs = __ldcg(p.gsc + e);\n  const uint32_t stg = sb + OFF_STG + w * 512;\n  if constexpr (MB == 2) {\n    epilogue<MODE, N>(p, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n    epilogue<MODE, N>(p, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n  } else {\n    epilogue<MODE, N>(p, acc0, stg, wt, rbase, n, gs, w, lane);\n  }\n}\n\n// a class 0 tile (<= 32 routes, 256 rows = blocks 2 wt and 2 wt + 1) on mma.sync m16n8k16: per k16 step the warp\'s two decoded\n// fragments (the same A registers the wgmma path builds) x NT n8 blocks, B fragments by ldmatrix from the SW128 box (row t\'s 16 B chunk\n// c at c ^ (t & 7)); every MMA is synchronous for the warp, so a slot is released right after its last ldmatrix. 128-k stages.\ntemplate <int MODE, int NT>\nPF2_RT void run_mma(const GP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, const uint32_t tqi) {\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NS * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wofs = sb + OFF_W + w * 512 + lane * 16;\n  const uint32_t sofs = sb + OFF_W + WCODE + w * 64 + g * 8;\n  const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;\n  float acc0[16], acc1[16];\n#pragma unroll\n  for (int i = 0; i < 16; ++i) acc0[i] = acc1[i] = 0.f;\n  for (int ks = 0; ks < NKS / 2; ++ks) {\n    const int slot = (int)(s % NS);\n    mbar_wait(FULL + slot * 8, (s / NS) & 1);\n#pragma unroll\n    for (int j = 0; j < 2; ++j) {\n      const uint4 cw0 = lds128(wofs + slot * WSLOT + j * WST2);\n      const uint2 sw0 = lds64(sofs + slot * WSLOT + j * WST2);\n      const uint4 cw1 = lds128(wofs + slot * WSLOT + j * WST2 + WST);\n      const uint2 sw1 = lds64(sofs + slot * WSLOT + j * WST2 + WST);\n      const uint32_t xb = sb + OFF_X + slot * XST + j * (32 * 128);\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t f0[4], f1[4];\n        const uint32_t q0 = st == 0 ? cw0.x : st == 1 ? cw0.y : st == 2 ? cw0.z : cw0.w;\n        const uint32_t q1 = st == 0 ? cw1.x : st == 1 ? cw1.y : st == 2 ? cw1.z : cw1.w;\n        decode(q0, scale_bits(st < 2 ? sw0.x : sw0.y, st & 1, m16), f0);\n        decode(q1, scale_bits(st < 2 ? sw1.x : sw1.y, st & 1, m16), f1);\n        const uint32_t ch = (uint32_t)(((2 * st + lh) ^ lt) << 4);\n        if (NT == 1) {\n          uint32_t b0, b1;\n          ldsm_x2(b0, b1, xb + lt * 128 + ch);\n          mma16816(acc0, f0, b0, b1);\n          mma16816(acc1, f1, b0, b1);\n        } else {\n#pragma unroll\n          for (int hb = 0; hb < NT / 2; ++hb) {\n            uint32_t b[4];\n            ldsm_x4(b, xb + (16 * hb + 8 * lp + lt) * 128 + ch);\n            mma16816(acc0 + 8 * hb, f0, b[0], b[1]);\n            mma16816(acc1 + 8 * hb, f1, b[0], b[1]);\n            mma16816(acc0 + 8 * hb + 4, f0, b[2], b[3]);\n            mma16816(acc1 + 8 * hb + 4, f1, b[2], b[3]);\n          }\n        }\n      }\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(EMPTY + slot * 8);\n    ++s;\n  }\n  const int e = ent.x, wt = ent.y, rbase = ent.z, n = ent.w & 0xFFFF;\n  const float gs = __ldcg(p.gsc + e);\n  const uint32_t stg = sb + OFF_STG + w * 512;\n  epilogue<MODE, 32>(p, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n  epilogue<MODE, 32>(p, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n}\n\ntemplate <int MODE, int TS, int VAR>\nDEV void consumer(const GP& p, uint8_t* smem, const int wgc) {\n  const int q = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, w = wgc * 4 + q;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t TFULL = sb + OFF_BAR + 2 * NS * 8, TEMPTY = TFULL + 16;\n  uint32_t s = 0, tq = 0;\n  while (true) {\n    const uint32_t qs = tq & 1;\n    mbar_wait(TFULL + qs * 8, (tq >> 1) & 1);\n    const uint4 eu = lds128(sb + OFF_TQ + qs * 16);\n    __syncwarp();\n    if (lane == 0) mbar_arrive(TEMPTY + qs * 8);\n    ++tq;\n    const int4 ent = make_int4((int)eu.x, (int)eu.y, (int)eu.z, (int)eu.w);\n    if (ent.x < 0) break;\n    const int cls = ent.w >> 16;\n#ifndef PF2_TS1_MASK\n#define PF2_TS1_MASK 31   // classes 3..7 (bit c - 3) compiled into TS 1 (lab bisect switch)\n#endif\n#ifndef PF2_TS2_MASK\n#define PF2_TS2_MASK 7    // classes 0..2 compiled into TS 2\n#endif\n    if constexpr (TS == 1) {\n      if (cls == 7) run_tile<MODE, 256, 1, VAR>(p, smem, s, ent, w, lane, tq - 1);\n      else if (cls == 5) run_tile<MODE, 192, 1, VAR>(p, smem, s, ent, w, lane, tq - 1);\n      else run_tile<MODE, 128, 1, VAR>(p, smem, s, ent, w, lane, tq - 1);\n    } else if constexpr (TS == 3) {\n      run_tile<MODE, 96, 2, VAR>(p, smem, s, ent, w, lane, tq - 1);\n    } else {\n      if (cls == 1) {\n        run_tile<MODE, 64, 2, VAR>(p, smem, s, ent, w, lane, tq - 1);\n      } else if (p.small_mma && (ent.w & 0xFFFF) <= 16) {\n        // <= 16 routes: mma.sync (measured per 128 rows: 4 routes 9.2 vs 12.1 us on wgmma n32, 16 routes 10.6 vs 12.0; 32 routes 13.4\n        // vs 12.1, so 17-32 stay on wgmma)\n        if ((ent.w & 0xFFFF) <= 8) run_mma<MODE, 1>(p, smem, s, ent, w, lane, tq - 1);\n        else run_mma<MODE, 2>(p, smem, s, ent, w, lane, tq - 1);\n      } else {\n        run_tile<MODE, 32, 2, VAR>(p, smem, s, ent, w, lane, tq - 1);\n      }\n    }\n  }\n}\n\n// TS 1 waits for the previous kernel (gather / the other GEMM) before it starts; TS 3 rides right behind TS 1 and TS 2 behind TS 3\n// (programmatic dependent launch: their CTAs take the SMs the previous kernel\'s CTAs leave); they read only data that was complete\n// before TS 1 passed its own wait, and each waits for its predecessor at its END, so the next kernel\'s wait (on TS 2) covers all three.\ntemplate <int MODE, int TS, int VAR>\n__global__ void __launch_bounds__(NTHR, 1) pft508_v7_pf2_gemm(const __grid_constant__ GP p, const __grid_constant__ Maps tm) {\n  extern __shared__ uint8_t smem_raw[];\n  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);\n  const uint32_t sb = smem_u32(smem);\n  if (threadIdx.x == 0) {\n    for (int i = 0; i < NS; ++i) {\n      mbar_init(sb + OFF_BAR + i * 8, 1);\n      mbar_init(sb + OFF_BAR + (NS + i) * 8, 8);\n    }\n    for (int i = 0; i < 2; ++i) {\n      mbar_init(sb + OFF_BAR + (2 * NS + i) * 8, 1);\n      mbar_init(sb + OFF_BAR + (2 * NS + 2 + i) * 8, 8);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    for (int i = 0; i < 8; ++i) asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.m[i]) : "memory");\n  }\n  if (TS == 1) griddep_wait();  // the route tables / the previous GEMM\'s output\n  griddep_launch();\n  __syncthreads();\n  const int wg = __shfl_sync(0xffffffffu, (int)threadIdx.x >> 7, 0);\n  if (wg == 0) {\n    reg_dec<40>();\n    if (threadIdx.x == 0) producer<TS, VAR>(p, tm, smem, p.ws[W_NCH], p.ws[W_NBIG]);\n  } else {\n    reg_inc<232>();\n    consumer<MODE, TS, VAR>(p, smem, wg - 1);\n    // PF-005: only the consumer warpgroups wait for the previous kernel at the end (the producer warp\'s idle lanes must not: a\n    // griddepcontrol.wait in a diverged warp stalls the producer lane too, until the previous kernel completes)\n    if (TS != 1) griddep_wait();\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ route\n// One CTA, 32 warps. Warp w owns pairs [w * per, (w + 1) * per): counts per (warp, expert), prefix over warps per expert (stable:\n// pair order), offsets per expert; the chunk list; then the scatter in the same order.\n__global__ void __launch_bounds__(1024) pft508_v7_pf2_route(const int* ids, int n, int* __restrict__ ws, int* __restrict__ rt,\n                                                  int* __restrict__ sr, int* __restrict__ dn, int grid, const CostM cm) {\n  __shared__ int cw[32 * 33];\n  __shared__ int s_off[33], s_cnt[32], s_nch;\n  griddep_wait();\n  griddep_launch();\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int per = ((n + 1023) >> 10) << 5;\n  const int beg = warp * per, end = min(n, beg + per);\n  for (int i = tid; i < 32 * 33; i += 1024) cw[i] = 0;\n  __syncthreads();\n  // pass 1: counts per (warp, expert); 16 loads in flight per lane\n  for (int b0 = beg; b0 < end; b0 += 512) {\n    int ev[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      ev[j] = i < end ? ids[i] : 255;\n    }\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int e = ev[j];\n      const bool loc = (unsigned)e < 32u;\n      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);\n      if (loc && lane == __ffs(m) - 1) cw[warp * 33 + e] += __popc(m);\n      __syncwarp();\n    }\n  }\n  __syncthreads();\n  {\n    const int e = warp;\n    const int v = cw[lane * 33 + e];\n    int incl = v;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, incl, d);\n      if (lane >= d) incl += t;\n    }\n    cw[lane * 33 + e] = incl - v;\n    if (lane == 31) s_cnt[e] = incl;\n  }\n  __syncthreads();\n  if (warp == 0) {\n    const int c = s_cnt[lane];\n    int x = c;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, x, d);\n      if (lane >= d) x += t;\n    }\n    const int off = x - c;\n    s_off[lane] = off;\n    ws[W_CNT + lane] = c;\n    ws[W_OFF + lane] = off;\n    if (lane == 31) { s_off[32] = x; ws[W_OFF + 32] = x; ws[W_R] = x; }\n    // chunks: every expert\'s full 256-route chunks (class 4) in expert order, then the remainders by size (PF-009: largest first; the class\n    // is monotone in the size, so the classes stay in order), then expert; the class 3 / 4 chunks (128-row tiles) come first: nbig of them\n    const int nfull = c >> 8, rem = c & 255;\n    int fx = nfull;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, fx, d);\n      if (lane >= d) fx += t;\n    }\n    const int totfull = __shfl_sync(0xffffffffu, fx, 31);\n    int4* chl = reinterpret_cast<int4*>(ws + W_CH);\n#if PFT53_E3_33 || PFT53_E3W || PFT53_ORA\n    // PFT-053 M2: E3_33 (nfull >= 1, a 33..64 remainder -> the last full chunk as 192 routes + the remainder as 64 + rem, TS 1\'s class 3)\n    // only for n <= 8192 (T <= 1024: at T 1601 it opens a 9th TS 1 wave); M3: the wave-gated rest\n    bool resc = PFT53_E3_33 && n <= 8192 && nfull >= 1 && rem >= 33 && rem <= 64;\n#if PFT53_E3W\n    resc = pft53_e3w(resc, nfull, rem, totfull, grid, lane);\n#endif\n    for (int j = 0; j < nfull; ++j) {\n      const bool lr = resc && (j == nfull - 1);\n      chl[fx - nfull + j] = make_int4(lane, off + 256 * j, lr ? 192 : 256, lr ? 5 : 7);\n    }\n    int rem2 = resc ? (64 + rem) : rem;\n#if PFT53_ORA\n    if (!resc && nfull >= 1 && rem >= 1 && rem <= 64) rem2 = 0;  // lab-only destructive oracle: M3\'s pot\n#endif\n    const int roff = resc ? (off + 256 * (nfull - 1) + 192) : (off + 256 * nfull);\n    const int cls = cls_of(rem2);\n    int rank = 0;\n    for (int j = 0; j < 32; ++j) {\n      const int rj = __shfl_sync(0xffffffffu, rem2, j);\n      rank += (rj > rem2) || (rj == rem2 && j < lane);\n    }\n    if (rem2) chl[totfull + rank] = make_int4(lane, roff, rem2, cls);\n    const int nrem = __popc(__ballot_sync(0xffffffffu, rem2 > 0));\n    const int nrbig = __popc(__ballot_sync(0xffffffffu, cls > PF2_TWO_MAX));\n#if PFT17_S1\n    const int nrhi = __popc(__ballot_sync(0xffffffffu, cls >= 5));\n#endif\n      const int nrmid = __popc(__ballot_sync(0xffffffffu, cls >= 2));\n    const int act2 = act2_of(nfull, rem2, cls, grid, cm);\n#else\n    for (int j = 0; j < nfull; ++j) chl[fx - nfull + j] = make_int4(lane, off + 256 * j, 256, 7);\n    const int cls = cls_of(rem);\n    int rank = 0;\n    for (int j = 0; j < 32; ++j) {\n      const int rj = __shfl_sync(0xffffffffu, rem, j);  // PF-009: remainders largest first (cls_of is monotone: classes stay in order)\n      rank += (rj > rem) || (rj == rem && j < lane);\n    }\n    if (rem) chl[totfull + rank] = make_int4(lane, off + 256 * nfull, rem, cls);\n    const int nrem = __popc(__ballot_sync(0xffffffffu, rem > 0));\n    const int nrbig = __popc(__ballot_sync(0xffffffffu, cls > PF2_TWO_MAX));\n#if PFT17_S1\n    const int nrhi = __popc(__ballot_sync(0xffffffffu, cls >= 5));\n#endif\n      const int nrmid = __popc(__ballot_sync(0xffffffffu, cls >= 2));\n    const int act2 = act2_of(nfull, rem, cls, grid, cm);\n#endif\n    if (lane == 0) {\n      ws[W_NCH] = totfull + nrem; ws[W_NBIG] = totfull + nrbig; ws[W_NMID] = totfull + nrmid;\n#if PFT17_S1\n      ws[W_NHI] = totfull + nrhi;\n#endif\n      ws[W_CTR13] = 0; ws[W_CTR2] = 0; ws[W_CTR13B] = 0; ws[W_CTR2B] = 0; ws[W_CTR13C] = 0; ws[W_CTR2C] = 0;\n      ws[W_ACT2] = act2;\n      s_nch = totfull + nrem;\n    }\n  }\n  __syncthreads();\n  for (int i = tid; i < s_nch; i += 1024) dn[i] = 0;  // PF-005: the fused kernel\'s per-chunk W13 completion counters\n  // pass 2: the scatter, in the same (stable) order\n  for (int b0 = beg; b0 < end; b0 += 512) {\n    int ev[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      ev[j] = i < end ? ids[i] : 255;\n    }\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      const int e = ev[j];\n      const bool loc = (unsigned)e < 32u;\n      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);\n      int r = -1;\n      if (loc) {\n        r = s_off[e] + cw[warp * 33 + e] + __popc(m & ((1u << lane) - 1u));\n        rt[r] = i >> 3;\n      }\n      __syncwarp();\n      if (loc && lane == __ffs(m) - 1) cw[warp * 33 + e] += __popc(m);\n      __syncwarp();\n      if (i < end) sr[i] = r;\n    }\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ gather\n__global__ void __launch_bounds__(256) pft508_v7_pf2_gather(const __nv_bfloat16* x, const int* ws,\n                                                  const int* rt, __nv_bfloat16* __restrict__ xs) {\n  griddep_wait();\n  griddep_launch();\n  const int R = ws[W_R];\n  const int lane = threadIdx.x & 31;\n  const int nw = gridDim.x * 8;\n  for (int r = blockIdx.x * 8 + (threadIdx.x >> 5); r < R; r += nw) {\n    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)rt[r] * KDIM);\n    uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)r * KDIM);\n    uint4 v[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) v[j] = src[lane + 32 * j];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) dst[lane + 32 * j] = v[j];\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ post (moe_v15 lane\'s moe3_post)\n// out[t] = sum over the token\'s local slots (slot order) of tw * rmsnorm(y[route] * (1 + w)); FP32 throughout, bf16 out\n__global__ void __launch_bounds__(512, 2) pft508_v7_pf2_post(const __nv_bfloat16* y, const int* sr,\n                                                   const float* tw, const float* __restrict__ pw1,\n                                                   __nv_bfloat16* __restrict__ out, float eps) {\n  __shared__ float red[8][16];\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  griddep_wait();\n  griddep_launch();\n  int rk[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) rk[k] = sr[t * 8 + k];\n  uint4 yr[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    yr[k] = make_uint4(0u, 0u, 0u, 0u);\n    if (rk[k] >= 0) yr[k] = *reinterpret_cast<const uint4*>(y + (size_t)rk[k] * KDIM + tid * 8);\n  }\n  const float4 wa = reinterpret_cast<const float4*>(pw1)[2 * tid], wb = reinterpret_cast<const float4*>(pw1)[2 * tid + 1];\n  const float w1[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);\n    float ss = 0.f;\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      const float v0 = f.x * w1[2 * i], v1 = f.y * w1[2 * i + 1];\n      ss = fmaf(v0, v0, ss);\n      ss = fmaf(v1, v1, ss);\n    }\n#pragma unroll\n    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n    if (lane == 0) red[k][warp] = ss;\n  }\n  __syncthreads();\n  float acc[8];\n#pragma unroll\n  for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    if (rk[k] >= 0) {\n      float tot = 0.f;\n#pragma unroll\n      for (int w = 0; w < 16; ++w) tot += red[k][w];\n      const float rs = rsqrtf(tot * (1.f / KDIM) + eps);\n      const float g = tw[t * 8 + k];\n      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        const float2 f = __bfloat1622float2(h2[i]);\n        acc[2 * i] = fmaf(g, (f.x * w1[2 * i]) * rs, acc[2 * i]);\n        acc[2 * i + 1] = fmaf(g, (f.y * w1[2 * i + 1]) * rs, acc[2 * i + 1]);\n      }\n    }\n  }\n  uint4 o;\n  o.x = pack2(acc[0], acc[1]); o.y = pack2(acc[2], acc[3]); o.z = pack2(acc[4], acc[5]); o.w = pack2(acc[6], acc[7]);\n  *reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 8) = o;\n}\n\n// ------------------------------------------------------------------------------------------------ post v2\n// one warp per token, no block barrier: pass 1 loads each local slot\'s y row (16 x 16 B per lane in flight) and reduces its sum of\n// squares of y * (1 + w) (fixed-order shuffle tree), pass 2 re-reads the rows 256 columns at a time and accumulates\n// tw * rsqrt(mean + eps) * y * (1 + w) over the slots in slot order; FP32 throughout, bf16 out\n__global__ void __launch_bounds__(256) pft508_v7_pf2_post2(const __nv_bfloat16* y, const int* sr,\n                                                 const float* tw, const float* __restrict__ pw1,\n                                                 __nv_bfloat16* __restrict__ out, float eps, int T) {\n  __shared__ float s_pw[KDIM];\n  for (int i = threadIdx.x; i < KDIM; i += 256) s_pw[i] = pw1[i];\n  griddep_wait();\n  griddep_launch();\n  __syncthreads();\n  const int lane = threadIdx.x & 31;\n  const int t = blockIdx.x * 8 + (threadIdx.x >> 5);\n  if (t >= T) return;\n  const int myr = lane < 8 ? sr[t * 8 + lane] : -1;\n  const float myg = lane < 8 ? tw[t * 8 + lane] : 0.f;\n  float rsg[8];\n  int rr[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    rr[k] = __shfl_sync(0xffffffffu, myr, k);\n    rsg[k] = 0.f;\n    if (rr[k] >= 0) {\n      const uint4* row = reinterpret_cast<const uint4*>(y + (size_t)rr[k] * KDIM) + lane;\n      uint4 v[16];\n#pragma unroll\n      for (int j = 0; j < 16; ++j) v[j] = row[j * 32];\n      float ss = 0.f;\n#pragma unroll\n      for (int j = 0; j < 16; ++j) {\n        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v[j]);\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n          const float2 f = __bfloat1622float2(h2[i]);\n          const float a = f.x * s_pw[j * 256 + lane * 8 + 2 * i], b = f.y * s_pw[j * 256 + lane * 8 + 2 * i + 1];\n          ss = fmaf(a, a, ss);\n          ss = fmaf(b, b, ss);\n        }\n      }\n#pragma unroll\n      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n      rsg[k] = rsqrtf(ss * (1.f / KDIM) + eps) * __shfl_sync(0xffffffffu, myg, k);\n    }\n  }\n  __nv_bfloat16* orow = out + (size_t)t * KDIM + lane * 8;\n#pragma unroll 4\n  for (int j = 0; j < 16; ++j) {\n    float a[8];\n#pragma unroll\n    for (int i = 0; i < 8; ++i) a[i] = 0.f;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      if (rr[k] >= 0) {\n        const uint4 v = *(reinterpret_cast<const uint4*>(y + (size_t)rr[k] * KDIM + j * 256 + lane * 8));\n        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v);\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n          const float2 f = __bfloat1622float2(h2[i]);\n          a[2 * i] = fmaf(rsg[k], f.x * s_pw[j * 256 + lane * 8 + 2 * i], a[2 * i]);\n          a[2 * i + 1] = fmaf(rsg[k], f.y * s_pw[j * 256 + lane * 8 + 2 * i + 1], a[2 * i + 1]);\n        }\n      }\n    }\n    uint4 o;\n    o.x = pack2(a[0], a[1]); o.y = pack2(a[2], a[3]); o.z = pack2(a[4], a[5]); o.w = pack2(a[6], a[7]);\n    *reinterpret_cast<uint4*>(orow + j * 256) = o;\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ post v3\n// one CTA per token, thread = 8 columns, no barrier: each warp sums the W2 epilogue\'s 256 partial sums of squares of every local slot\n// (8 per lane in order, then a fixed xor tree) -> coef = tw * rsqrt(mean + eps), the y loads of all slots are in flight meanwhile;\n// out = sum over slots (slot order) of coef * y * (1 + w). FP32, bf16 out.\n__global__ void __launch_bounds__(512, 2) pft508_v7_pf2_post3(const __nv_bfloat16* y, const float* ssp,\n                                                    const int* sr, const float* tw,\n                                                    const float* __restrict__ pw1, __nv_bfloat16* __restrict__ out, float eps) {\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;\n  const float4 wa = reinterpret_cast<const float4*>(pw1)[2 * tid], wb = reinterpret_cast<const float4*>(pw1)[2 * tid + 1];\n  griddep_wait();\n  griddep_launch();\n  const int myr = lane < 8 ? sr[t * 8 + lane] : -1;\n  const float myg = lane < 8 ? tw[t * 8 + lane] : 0.f;\n  uint4 yr[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const int r = __shfl_sync(0xffffffffu, myr, k);\n    yr[k] = make_uint4(0u, 0u, 0u, 0u);\n    if (r >= 0) yr[k] = *reinterpret_cast<const uint4*>(y + (size_t)r * KDIM + tid * 8);\n  }\n  float mycoef = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const int r = __shfl_sync(0xffffffffu, myr, k);\n    if (r >= 0) {\n      const float4 a = reinterpret_cast<const float4*>(ssp + (size_t)r * 256 + lane * 8)[0];\n      const float4 b = reinterpret_cast<const float4*>(ssp + (size_t)r * 256 + lane * 8)[1];\n      float sv = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));\n#pragma unroll\n      for (int o = 16; o; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);\n      const float cf = rsqrtf(sv * (1.f / KDIM) + eps) * __shfl_sync(0xffffffffu, myg, k);\n      if (lane == k) mycoef = cf;\n    }\n  }\n  const float w1[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};\n  float acc[8];\n#pragma unroll\n  for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const float cf = __shfl_sync(0xffffffffu, mycoef, k);\n    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      acc[2 * i] = fmaf(cf, f.x * w1[2 * i], acc[2 * i]);\n      acc[2 * i + 1] = fmaf(cf, f.y * w1[2 * i + 1], acc[2 * i + 1]);\n    }\n  }\n  uint4 o;\n  o.x = pack2(acc[0], acc[1]); o.y = pack2(acc[2], acc[3]); o.z = pack2(acc[4], acc[5]); o.w = pack2(acc[6], acc[7]);\n  *reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 8) = o;\n}\n\n// ------------------------------------------------------------------------------------------------ gather v2: + the pre-expert RMSNorm\n// one warp per token: the raw row (pooler output, bf16) -> FP32 sum of squares (fixed-order shuffle tree) -> bf16(x * rstd * w) written\n// to each of the token\'s local route rows (sr); tokens without local routes are skipped. w = the norm\'s effective weight (1 + w) bf16.\n__global__ void __launch_bounds__(256) pft508_v7_pf2_gather_norm(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ wn,\n                                                       const int* sr, __nv_bfloat16* __restrict__ xs, float eps, int T) {\n  __shared__ float s_w[KDIM];\n  for (int i = threadIdx.x; i < KDIM; i += 256) s_w[i] = __bfloat162float(wn[i]);\n  griddep_wait();\n  griddep_launch();\n  __syncthreads();\n  const int lane = threadIdx.x & 31;\n  const int t = blockIdx.x * 8 + (threadIdx.x >> 5);\n  if (t >= T) return;\n  const int myr = lane < 8 ? sr[t * 8 + lane] : -1;\n  if (__ballot_sync(0xffffffffu, myr >= 0) == 0u) return;\n  const uint4* row = reinterpret_cast<const uint4*>(x + (size_t)t * KDIM) + lane;\n  uint4 v[16];\n#pragma unroll\n  for (int j = 0; j < 16; ++j) v[j] = row[j * 32];\n  float ss = 0.f;\n#pragma unroll\n  for (int j = 0; j < 16; ++j) {\n    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v[j]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      ss = fmaf(f.x, f.x, ss);\n      ss = fmaf(f.y, f.y, ss);\n    }\n  }\n#pragma unroll\n  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n  const float rstd = rsqrtf(ss * (1.f / KDIM) + eps);\n#pragma unroll\n  for (int j = 0; j < 16; ++j) {\n    __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&v[j]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      h2[i] = __floats2bfloat162_rn(f.x * rstd * s_w[j * 256 + lane * 8 + 2 * i], f.y * rstd * s_w[j * 256 + lane * 8 + 2 * i + 1]);\n    }\n  }\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const int r = __shfl_sync(0xffffffffu, myr, k);\n    if (r >= 0) {\n      uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)r * KDIM) + lane;\n#pragma unroll\n      for (int j = 0; j < 16; ++j) dst[j * 32] = v[j];\n    }\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ route, multi-CTA (large T)\n// R1: CTA c counts its slice of pairs per (warp, expert) -> cw_g[c][32][32] and per expert -> ct_g[c][32]\n__global__ void __launch_bounds__(1024) pft508_v7_pf2_route_count(const int* ids, int n, int per_cta, int* __restrict__ cw_g,\n                                                        int* __restrict__ ct_g) {\n  __shared__ int cw[32 * 33];\n  griddep_wait();\n  griddep_launch();\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x;\n  const int cb = c * per_cta, ce = min(n, cb + per_cta);\n  const int per = per_cta >> 5;\n  const int beg = cb + warp * per, end = min(ce, beg + per);\n  for (int i = tid; i < 32 * 33; i += 1024) cw[i] = 0;\n  __syncthreads();\n  for (int b0 = beg; b0 < end; b0 += 512) {\n    int ev[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      ev[j] = i < end ? ids[i] : 255;\n    }\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int e = ev[j];\n      const bool loc = (unsigned)e < 32u;\n      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);\n      if (loc && lane == __ffs(m) - 1) cw[warp * 33 + e] += __popc(m);\n      __syncwarp();\n    }\n  }\n  __syncthreads();\n  cw_g[(size_t)c * 1024 + warp * 32 + lane] = cw[warp * 33 + lane];\n  if (warp == 0) {\n    int tot = 0;\n    for (int w = 0; w < 32; ++w) tot += cw[w * 33 + lane];\n    ct_g[c * 32 + lane] = tot;\n  }\n}\n\n// R2: per CTA: expert offsets from all CTAs\' totals, this CTA\'s base per expert, per-warp bases, the stable scatter of its slice;\n// CTA 0 also writes the counts / offsets / chunk list and resets the tile counters (the same tables as pft508_v7_pf2_route)\n__global__ void __launch_bounds__(1024) pft508_v7_pf2_route_scatter(const int* ids, int n, int per_cta, const int* cw_g,\n                                                          const int* ct_g, int* __restrict__ ws, int* __restrict__ rt,\n                                                          int* __restrict__ sr, int* __restrict__ dn, int grid, const CostM cm) {\n  __shared__ int cw[32 * 33];\n  __shared__ int s_off[33], s_cnt[32], s_cb[32], s_nch;\n  griddep_wait();\n  griddep_launch();\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x, C = gridDim.x;\n  {  // warp e: totals of expert e over all CTAs (fixed order) and the exclusive prefix over CTAs < c\n    const int e = warp;\n    int pre = 0, tot = 0;\n    for (int c0 = 0; c0 < C; c0 += 32) {\n      const int cc = c0 + lane;\n      const int v = cc < C ? ct_g[cc * 32 + e] : 0;\n      int incl = v;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) {\n        const int t = __shfl_up_sync(0xffffffffu, incl, d);\n        if (lane >= d) incl += t;\n      }\n      const int blk = __shfl_sync(0xffffffffu, incl, 31);\n      const int below = c - c0;  // CTAs of this block before c\n      if (below > 0) pre += below >= 32 ? blk : __shfl_sync(0xffffffffu, incl, below - 1);\n      tot += blk;\n    }\n    if (lane == 0) { s_cnt[e] = tot; s_cb[e] = pre; }\n    // per-warp exclusive prefix of this CTA\'s counts for expert e\n    const int v = cw_g[(size_t)c * 1024 + lane * 32 + e];\n    int incl = v;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, incl, d);\n      if (lane >= d) incl += t;\n    }\n    cw[lane * 33 + e] = incl - v;\n  }\n  __syncthreads();\n  if (warp == 0) {\n#if PFT17_Z1\n    const int cnt = s_cnt[lane];\n    const int ca = (n >= PFT17_Z1_LO && n <= PFT17_Z1_HI) ? ((cnt + 255) & ~255) : cnt;  // PFT-017 Z1: aligned bases\n    int x = ca;\n#else\n    const int cnt = s_cnt[lane];\n    int x = cnt;\n#endif\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, x, d);\n      if (lane >= d) x += t;\n    }\n#if PFT17_Z1\n    const int off = x - ca;\n    s_off[lane] = off + s_cb[lane];\n#else\n    const int off = x - cnt;\n    s_off[lane] = off + s_cb[lane];\n#endif\n    if (c == 0) {\n      ws[W_CNT + lane] = cnt;\n      ws[W_OFF + lane] = off;\n      if (lane == 31) { ws[W_OFF + 32] = x; ws[W_R] = x; }\n      const int nfull = cnt >> 8, rem = cnt & 255;\n      int fx = nfull;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) {\n        const int t = __shfl_up_sync(0xffffffffu, fx, d);\n        if (lane >= d) fx += t;\n      }\n      const int totfull = __shfl_sync(0xffffffffu, fx, 31);\n      int4* chl = reinterpret_cast<int4*>(ws + W_CH);\n#if PFT17_E3\n      // PFT-017 e3_strict (2048 <= T < 8192): nfull >= 2 and a 33..64 remainder -> the last full chunk as 192 routes, the remainder\n      // as 64 + rem (97..128: TS 1\'s cls 3) instead of a TS 2 N64 chunk\n#if PFT53_E3W || PFT53_ORA\n      bool resc = (n < 65536 && nfull >= 2 && rem >= 33 && rem <= 64);\n#if PFT53_E3W\n      resc = pft53_e3w(resc, nfull, rem, totfull, grid, lane);  // PFT-053 M3: the wave-gated rest (also n >= 65536)\n#endif\n#else\n      const bool resc = (n < 65536 && nfull >= 2 && rem >= 33 && rem <= 64);\n#endif\n      for (int j = 0; j < nfull; ++j) {\n        const bool lr = resc && (j == nfull - 1);\n        chl[fx - nfull + j] = make_int4(lane, off + 256 * j, lr ? 192 : 256, lr ? 5 : 7);\n      }\n#if PFT53_ORA\n      int rem2 = resc ? (64 + rem) : rem;\n      if (!resc && nfull >= 1 && rem >= 1 && rem <= 64) rem2 = 0;  // lab-only destructive oracle: M3\'s pot\n#else\n      const int rem2 = resc ? (64 + rem) : rem;\n#endif\n      const int roff = resc ? (off + 256 * (nfull - 1) + 192) : (off + 256 * nfull);\n      const int cls = cls_of(rem2);\n      int rank = 0;\n      for (int j = 0; j < 32; ++j) {\n        const int rj = __shfl_sync(0xffffffffu, rem2, j);\n        rank += (rj > rem2) || (rj == rem2 && j < lane);\n      }\n      if (rem2) chl[totfull + rank] = make_int4(lane, roff, rem2, cls);\n      const int nrem = __popc(__ballot_sync(0xffffffffu, rem2 > 0));\n#else\n      for (int j = 0; j < nfull; ++j) chl[fx - nfull + j] = make_int4(lane, off + 256 * j, 256, 7);\n      const int cls = cls_of(rem);\n      int rank = 0;\n      for (int j = 0; j < 32; ++j) {\n        const int rj = __shfl_sync(0xffffffffu, rem, j);  // PF-009: remainders largest first (cls_of is monotone: classes stay in order)\n        rank += (rj > rem) || (rj == rem && j < lane);\n      }\n      if (rem) chl[totfull + rank] = make_int4(lane, off + 256 * nfull, rem, cls);\n      const int nrem = __popc(__ballot_sync(0xffffffffu, rem > 0));\n#endif\n      const int nrbig = __popc(__ballot_sync(0xffffffffu, cls > PF2_TWO_MAX));\n#if PFT17_S1\n      const int nrhi = __popc(__ballot_sync(0xffffffffu, cls >= 5));\n#endif\n      const int nrmid = __popc(__ballot_sync(0xffffffffu, cls >= 2));\n#if PFT17_E3\n      const int act2 = act2_of(nfull, rem2, cls, grid, cm);\n#else\n      const int act2 = act2_of(nfull, rem, cls, grid, cm);\n#endif\n      if (lane == 0) {\n        ws[W_NCH] = totfull + nrem; ws[W_NBIG] = totfull + nrbig; ws[W_NMID] = totfull + nrmid;\n#if PFT17_S1\n        ws[W_NHI] = totfull + nrhi;\n#endif\n        ws[W_CTR13] = 0; ws[W_CTR2] = 0; ws[W_CTR13B] = 0; ws[W_CTR2B] = 0; ws[W_CTR13C] = 0; ws[W_CTR2C] = 0;\n        ws[W_ACT2] = act2;\n        s_nch = totfull + nrem;\n      }\n    }\n  }\n  __syncthreads();\n  if (c == 0)\n    for (int i = tid; i < s_nch; i += 1024) dn[i] = 0;  // PF-005: the fused kernel\'s per-chunk W13 completion counters\n  const int cb = c * per_cta, ce = min(n, cb + per_cta);\n  const int per = per_cta >> 5;\n  const int beg = cb + warp * per, end = min(ce, beg + per);\n  for (int b0 = beg; b0 < end; b0 += 512) {\n    int ev[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      ev[j] = i < end ? ids[i] : 255;\n    }\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      const int e = ev[j];\n      const bool loc = (unsigned)e < 32u;\n      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);\n      int r = -1;\n      if (loc) {\n        r = s_off[e] + cw[warp * 33 + e] + __popc(m & ((1u << lane) - 1u));\n        rt[r] = i >> 3;\n      }\n      __syncwarp();\n      if (loc && lane == __ffs(m) - 1) cw[warp * 33 + e] += __popc(m);\n      __syncwarp();\n      if (i < end) sr[i] = r;\n    }\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ PF-005: fused W13 -> W2\n// One persistent kernel per tile set computes W13 AND W2. Its tile list: the W13 tiles of its chunks (chunk-major, the chunk list\'s\n// order: big chunks first), then the W2 tiles of the same chunks. A W13 tile publishes its inter rows: every consumer thread\'s\n// generic stores -> fence.proxy.async (for the W2 tiles\' TMA reads) -> consumer barrier -> one red.release.gpu add on dn[chunk]. A W2\n// tile\'s producer acquires dn[chunk] == W13 tiles per chunk (spinning with nanosleep) + fence.proxy.async before its first TMA of\n// inter rows; its weight stream is independent. No W13 -> W2 kernel boundary: the W2 tiles take the SMs the W13 tail leaves. The tile\n// bodies are pft508_v7_pf2_gemm\'s (frun_tile = run_tile\'s mainloop; the mode is read at run time and selects only the epilogue), so every\n// output is bitwise pft508_v7_pf2_gemm\'s. Tile sets as pft508_v7_pf2_gemm: TS 1 = 128-row tiles of chunks [0, nbig), TS 2 = 256-row tiles (+ mma.sync)\n// of [nmid, nch), TS 2 PDL-launched behind TS 1 (takes the SMs TS 1 leaves; waits for TS 1 at its end).\n// PF-030: TS 1\'s epilogue is r44\'s helper-warp epilogue (HWE, fhelper): the consumers only stage bf16 tiles; the producer warpgroup\'s\n// warps 1-3 do the W13 SwiGLU (on the bf16 gate / up, as SGLang), the stores and the publish. TS 2 is unchanged.\n#ifndef PF2_TRC\n#define PF2_TRC 192  // lab-only trace entries per CTA per tile set\n#endif\n#define PF2_TF 8     // lab-only: int64 fields per trace entry\nstruct FP {\n  const uint8_t* w13;    // packed W13 [32][32][NKS][2][WST]\n  const uint8_t* w2;     // packed W2  [32][16][NKS][2][WST]\n  const float* g13;      // per expert: global scale x 128\n  const float* g2;\n  __nv_bfloat16* inter;  // W13 out, W2 in\n  __nv_bfloat16* y;      // W2 out\n  int* ws;\n  int* dn;               // per chunk: W13 tiles done (zeroed by the route kernel)\n  int small_mma;\n  int order;             // 0: TS 1 launched first, TS 2 behind it; 1: TS 2 first on ws[W_ACT2] CTAs, TS 1 behind it\n  long long* trace;      // lab-only (-DPF2_TRACE)\n  float* scr;            // PFT-068b (SP instance): the split chunks\' FP32 W2 rows [3 slots][16 routes][KDIM], zeroed by their W13 tiles\n};\nstruct FMaps {\n  CUtensorMap x[8];      // B boxes {64 k, 32 (c + 1) rows} of xs (W13)\n  CUtensorMap h[8];      // the same of inter (W2)\n  CUtensorMap y[8];      // PF-030: TMA store boxes {64 columns, 32 (c + 1) rows} of y (W2 out); W13 stores use h (inter)\n};\n// smem layout of a tile set\'s fused kernel. PF-006: TS 1 (128-row tiles, 64-k stages) uses only 4.5 KB of each 18 KB weight slot, so its weight\n// ring is compact (stride WST) and the freed space holds a whole tile\'s output (64 KB: an N 256 W2 tile); TS 2 keeps PF-005\'s layout\ntemplate <int TS>\nstruct Lay {\n  static constexpr bool BIG = TS == 1;\n  static constexpr int NST = BIG ? NS : R4_NS2;\n  static constexpr int XSTT = BIG ? XST : ((R4_NS2 > 4) ? 16384 : XST);\n  static constexpr int OFF_WT = NST * XSTT;\n  static constexpr int WSS = BIG ? WST : WSLOT;\n  static constexpr int OFF_STG = OFF_WT + NST * WSS;\n  static constexpr int STGW = BIG ? 8192 : 512;\n  static constexpr int OFF_XT = OFF_STG + 8 * STGW;\n  static constexpr int XT_SZ = (BIG && R4_HOT1X > 0) ? (4 * 4096) : 0;\n  static constexpr int OFF_TQ = OFF_XT + XT_SZ;\n  static constexpr int OFF_DESC = OFF_TQ + 2 * 16;\n  static constexpr int OFF_BAR = OFF_DESC + 16;\n  static constexpr int PAD_SM = (BIG && R4_HOT1X > 0) ? 512 : 1024;\n  static constexpr int SMEM = OFF_BAR + (2 * NST + 6) * 8 + PAD_SM;\n};\nstatic_assert(Lay<1>::SMEM <= 232448 && Lay<2>::SMEM <= 232448, "smem");\nDEV void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\\n" ::: "memory"); }\nDEV void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p), "r"(v) : "memory"); }\nDEV int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\nDEV void bar_consumers() { asm volatile("bar.sync 1, 256;\\n" ::: "memory"); }\n\n// entry: x = expert | mode << 5 | chunk << 6 (-1: end), y = tile in the expert (TS 1: 128-row block, TS 2: 256-row tile), z = rbase,\n// w = routes | class << 16\ntemplate <int TS, int SP = 0>\nDEV void fproducer(const FP& p, const FMaps& tm, uint8_t* smem) {\n  const uint32_t sb = smem_u32(smem);\n  constexpr int NST = Lay<TS>::NST;\n  const uint32_t FULL = sb + Lay<TS>::OFF_BAR, EMPTY = FULL + NST * 8, TFULL = EMPTY + NST * 8, TEMPTY = TFULL + 16;\n#if PFT17_S1\n  const int nch = p.ws[W_NCH], nbig = p.ws[W_NBIG], nmid = p.ws[W_NMID];\n  const int c0 = TS == 1 ? 0 : nmid;\n  const int nc = TS == 1 ? nbig : nch - nmid;\n  constexpr int PER13 = TS == 1 ? 64 : 32, PER2 = TS == 1 ? 32 : 16;\n  const int nhi = TS == 1 ? p.ws[W_NHI] : 0, nlo = nbig - nhi;  // PFT-017 S1: TS 1 chunks [nhi, nbig) are cls 3 (256-row units)\n  const int n13_hi = nhi * 64, n2_hi = nhi * 32;\n  const int n13 = TS == 1 ? (n13_hi + nlo * 32) : (nc * PER13);\n  int r8L = 0;  // PFT-068b (SP): the last (<= 3) TS 2 chunks of <= 16 routes run their W2 tiles as PF68_R8Q K-pieces\n  if constexpr (TS == 2 && SP) {\n    int4 lq[3];\n#pragma unroll\n    for (int i = 0; i < 3; ++i) lq[i] = __ldcg(reinterpret_cast<const int4*>(p.ws + W_CH) + c0 + max(nc - 1 - i, 0));  // PFT-078 fs\n    for (int i = 0; i < 3 && i < nc; ++i) {\n      if (lq[i].z <= 16) ++r8L;\n      else break;\n    }\n    if (blockIdx.x == 0) {\n      int4* hdr = reinterpret_cast<int4*>(p.scr + 3 * 16 * KDIM);\n      for (int i = 0; i < 3; ++i) {\n        const int4 ch = i < r8L ? lq[i] : make_int4(0, 0, 0, 0);\n        hdr[i] = make_int4(ch.y, ch.z, ch.x & 31, 0);\n      }\n    }\n  }\n  const int r8n2a = (nc - r8L) * PER2;\n  const int ntiles = TS == 1 ? (n13 + n2_hi + nlo * 16) : (n13 + r8n2a + r8L * PER2 * PF68_R8Q);\n#else\n  const int nch = p.ws[W_NCH], nbig = p.ws[W_NBIG], nmid = p.ws[W_NMID];\n  const int c0 = TS == 1 ? 0 : nmid;\n  const int nc = TS == 1 ? nbig : nch - nmid;\n  constexpr int PER13 = TS == 1 ? 64 : 32, PER2 = TS == 1 ? 32 : 16;\n  const int n13 = nc * PER13, ntiles = n13 + nc * PER2;\n#endif\n  const int ctr = TS == 1 ? W_CTR13 : W_CTR13B;\n  const int4* chl = reinterpret_cast<const int4*>(p.ws + W_CH);\n  uint32_t s = 0, tq = 0;\n  int t = atomicAdd(p.ws + ctr, 1);\n  while (true) {\n    const bool done = t >= ntiles;\n    int4 ch = make_int4(-1, 0, 0, 0), ent = make_int4(-1, 0, 0, 0);\n    int wt = 0, mode = 0, c = 0, r8f = 0;  // r8f (PFT-068b): (slot + 1) << 12 | piece << 8\n    if (!done) {\n#if PFT17_S1\n      int ci;\n      if constexpr (TS == 1) {\n        if (t < n13_hi) {\n          ci = t >> 6;\n          wt = t & 63;\n        } else if (t < n13) {\n          const int u = t - n13_hi;\n          ci = nhi + (u >> 5);\n          wt = u & 31;\n        } else if (t < n13 + n2_hi) {\n          const int u = t - n13;\n          ci = u >> 5;\n          wt = u & 31;\n          mode = 1;\n        } else {\n          const int u = t - (n13 + n2_hi);\n          ci = nhi + (u >> 4);\n          wt = u & 15;\n          mode = 1;\n        }\n      } else {\n        if (t < n13) {\n          ci = t / PER13;\n          wt = t - ci * PER13;\n          if (SP && ci >= nc - r8L) r8f = (nc - ci) << 12;  // PFT-068b: this W13 tile zeroes its 1/32 of the split slot\n        } else if (!SP || t < n13 + r8n2a) {\n          const int u = t - n13;\n          ci = u / PER2;\n          wt = u - ci * PER2;\n          mode = 1;\n        } else {  // PFT-068b: K-piece (1 + rr % R8Q) of W2 tile wt of a split chunk\n          const int u = t - n13 - r8n2a;\n          ci = (nc - r8L) + u / (PER2 * PF68_R8Q);\n          const int rr = u % (PER2 * PF68_R8Q);\n          wt = rr / PF68_R8Q;\n          r8f = ((nc - ci) << 12) | ((1 + rr % PF68_R8Q) << 8);\n          mode = 1;\n        }\n      }\n#else\n      int ci;\n      if (t < n13) {\n        ci = t / PER13;\n        wt = t - ci * PER13;\n      } else {\n        const int u = t - n13;\n        ci = u / PER2;\n        wt = u - ci * PER2;\n        mode = 1;\n      }\n#endif\n      c = c0 + ci;\n      ch = __ldcg(chl + c);\n      const int rem_t = (R4_HOT1X > 0 && TS == 1 && ch.z > 256) ? (ch.z - 256) : 0;\n      const int n_eff = rem_t ? 256 : ch.z;\n      ent = make_int4(ch.x | (mode << 5) | (c << 6), wt | r8f, ch.y, n_eff | (ch.w << 16) | (rem_t << 24));\n    }\n    const uint32_t qs = tq & 1;\n    if (tq >= 2) mbar_wait(TEMPTY + qs * 8, ((tq >> 1) - 1) & 1);\n    sts128(sb + Lay<TS>::OFF_TQ + qs * 16, ent);\n    mbar_arrive(TFULL + qs * 8);\n    ++tq;\n    if (done) break;\n    const int cls = ch.w;\n    constexpr bool two = TS != 1;\n    constexpr int nst = two ? NKS / 2 : NKS;\n#if R4_SMLEAN == 1\n    const bool sm16 = (TS == 2 && p.small_mma && ch.z <= 16);\n    const int midx = sm16 ? (ch.z <= 8 ? 6 : 4) : cls;\n    const CUtensorMap* map = mode ? &tm.h[midx] : &tm.x[midx];\n    const uint32_t box = sm16 ? ((ch.z <= 8 ? 8u : 16u) * 128u) : ((uint32_t)cls_n(cls) * 128u);\n#elif R4_SMLEAN == 2\n    const bool sm16 = (TS == 2 && p.small_mma && ch.z <= 16);\n    const int midx = sm16 ? 4 : cls;\n    const CUtensorMap* map = mode ? &tm.h[midx] : &tm.x[midx];\n    const uint32_t box = sm16 ? (16u * 128u) : ((uint32_t)cls_n(cls) * 128u);\n#else\n    const CUtensorMap* map = mode ? &tm.h[cls] : &tm.x[cls];\n    const uint32_t box = (uint32_t)cls_n(cls) * 128u;\n#endif\n#if PFT17_S1\n    const bool ts1_m256 = (TS == 1 && cls <= 3);  // PFT-017 S1: a 256-row unit\'s contiguous 9216 B stage into the X slot\'s upper half\n    const uint32_t wbytes = two ? WSLOT : (ts1_m256 ? WST2 : WST);\n    const uint32_t xbytes = two ? 2 * box : box;\n    constexpr size_t wstep = two ? WSLOT : WST2;\n    const int nwt2 = mode ? 16 : 32;  // 256-row units per expert\n    const uint8_t* wb = mode ? p.w2 : p.w13;\n    const uint8_t* wsrc = (two || ts1_m256) ? wb + (size_t)(ch.x * nwt2 + wt) * NKS * WST2\n                                            : wb + (size_t)(ch.x * nwt2 + (wt >> 1)) * NKS * WST2 + (wt & 1) * WST;\n#else\n    constexpr uint32_t wbytes = two ? WSLOT : WST;\n    const uint32_t xbytes = two ? 2 * box : box;\n    constexpr size_t wstep = two ? WSLOT : WST2;\n    const int nwt2 = mode ? 16 : 32;  // 256-row units per expert\n    const uint8_t* wb = mode ? p.w2 : p.w13;\n    const uint8_t* wsrc = two ? wb + (size_t)(ch.x * nwt2 + wt) * NKS * WST2\n                              : wb + (size_t)(ch.x * nwt2 + (wt >> 1)) * NKS * WST2 + (wt & 1) * WST;\n#endif\n    if (mode) {  // W2: the chunk\'s inter rows are complete once all its W13 tiles have published\n      const int need_dn = (R4_HOT1X > 0 && TS == 1 && ch.z > 256) ? (2 * PER13) : PER13;\n#ifdef PF30_WATCHDOG\n      for (uint32_t i = 0; ld_acquire(p.dn + c) < need_dn; ++i) {\n        __nanosleep(64);\n        if (i >= PF30_WD_SPINS) pf30_wd_fail("dn", (uint32_t)c, (uint32_t)ld_acquire(p.dn + c));\n      }\n#else\n      while (ld_acquire(p.dn + c) < need_dn) __nanosleep(64);\n#endif\n      fence_proxy_async_global();\n    }\n    int tn = 0;\n    const int r8p = (r8f >> 8) & 7;  // PFT-068b: piece r8p (1 .. R8Q) streams the stages [r8k0, r8k1) only\n    const int r8k0 = r8p ? (r8p - 1) * (nst / PF68_R8Q) : 0, r8k1 = r8p ? r8k0 + nst / PF68_R8Q : nst;\n    static_assert(NKS / 2 / PF68_R8Q >= 8, "a piece draws its next tile 8 stages before its end");\n    for (int ks = r8k0; ks < r8k1; ++ks, ++s) {\n      if (ks == r8k1 - 8) tn = atomicAdd(p.ws + ctr, 1);  // the next tile, drawn early: its round trip hides behind 8 stages\n      const int slot = (int)(s % NST);\n      if (s >= (uint32_t)NST) mbar_wait(EMPTY + slot * 8, ((s / NST) - 1) & 1);\n      const bool htail_p = (R4_HOT1X > 0) && (TS == 1) && (ch.z > 256);\n      mbar_expect_tx(FULL + slot * 8, wbytes + xbytes + (htail_p ? 4096u : 0u));\n#if PFT17_S1\n      const uint32_t wdst = ts1_m256 ? (sb + OFF_X + slot * Lay<TS>::XSTT + 16384u) : (sb + Lay<TS>::OFF_WT + slot * Lay<TS>::WSS);\n      bulk_g2s(wdst, wsrc + (size_t)ks * wstep, wbytes, FULL + slot * 8);\n#else\n      bulk_g2s(sb + Lay<TS>::OFF_WT + slot * Lay<TS>::WSS, wsrc + (size_t)ks * wstep, wbytes, FULL + slot * 8);\n#endif\n      if (two) {\n        tma2d(sb + OFF_X + slot * Lay<TS>::XSTT, map, FULL + slot * 8, ks * 2 * KS, ch.y);\n        tma2d(sb + OFF_X + slot * Lay<TS>::XSTT + box, map, FULL + slot * 8, ks * 2 * KS + KS, ch.y);\n      } else {\n        tma2d(sb + OFF_X + slot * Lay<TS>::XSTT, map, FULL + slot * 8, ks * KS, ch.y);\n        if (htail_p) {\n          const CUtensorMap* map_t = mode ? &tm.h[0] : &tm.x[0];\n          tma2d(sb + Lay<TS>::OFF_XT + slot * 4096u, map_t, FULL + slot * 8, ks * KS, ch.y + 256);\n        }\n      }\n    }\n    t = tn;\n  }\n}\n\n// PFT-189: native exp2 in cold epilogue; x>87 underflow cannot change 1+exp(-x).\ntemplate <int N>\nDEV float pft222_epi_silu(float x) {\n  if constexpr (N <= 256) {\n    float e;\n    const float v = x * -1.4426950408889634f;\n    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v));\n    return __fdividef(x, 1.f + e);\n  } else return silu(x);\n}\n// epilogue (pft508_v7_pf2\'s, out explicit, no SSP): MODE 0 = SwiGLU -> inter, MODE 1 = y\ntemplate <int MODE, int N>\nDEV void fepi(__nv_bfloat16* out, const float (&acc)[N / 2], const uint32_t stg, const int wb, const int rbase, const int n,\n              const float gs, const int w, const int lane) {\n  if constexpr (MODE == 0 && N == 8) {\n    const int j0 = wb * 64 + w * 8;\n    const float g0 = acc[0] * gs, g1 = acc[1] * gs;\n    const float u0 = acc[2] * gs, u1 = acc[3] * gs;\n    const uint32_t v0 = pack2(pft222_epi_silu<N>(g0) * u0, pft222_epi_silu<N>(g1) * u1);\n    stsm_x1_t(stg + (lane & 7) * 16, v0);\n    __syncwarp();\n    if (lane < n) {\n      const uint4 val = lds128(stg + lane * 16);\n      *reinterpret_cast<uint4*>(out + (size_t)(rbase + lane) * KDIM + j0) = val;\n    }\n    __syncwarp();\n    return;\n  } else if constexpr (MODE == 0 && N == 16) {\n    const int j0 = wb * 64 + w * 8;\n    uint32_t v[2];\n#pragma unroll\n    for (int u = 0; u < 2; ++u) {\n      const float g0 = acc[4 * u] * gs, g1 = acc[4 * u + 1] * gs;\n      const float u0 = acc[4 * u + 2] * gs, u1 = acc[4 * u + 3] * gs;\n      v[u] = pack2(pft222_epi_silu<N>(g0) * u0, pft222_epi_silu<N>(g1) * u1);\n    }\n    stsm_x2_t(stg + (lane & 15) * 16, v[0], v[1]);\n    __syncwarp();\n    if (lane < n) {\n      const uint4 val = lds128(stg + lane * 16);\n      *reinterpret_cast<uint4*>(out + (size_t)(rbase + lane) * KDIM + j0) = val;\n    }\n    __syncwarp();\n    return;\n  } else if constexpr (MODE == 1 && N == 8) {\n    const int c0 = wb * 128 + w * 16;\n    const int mi = lane >> 3, rr = lane & 7;\n    const int hf = mi & 1;\n    const uint32_t sta = (lane < 16) ? (stg + rr * 32 + ((hf ^ ((rr >> 2) & 1)) << 4)) : stg;\n    const int ql = lane >> 1, qh = lane & 1;\n    const uint32_t lda = stg + ql * 32 + ((qh ^ ((ql >> 2) & 1)) << 4);\n    const uint32_t v0 = pack2(acc[0] * gs, acc[1] * gs);\n    const uint32_t v1 = pack2(acc[2] * gs, acc[3] * gs);\n    stsm_x2_t(sta, v0, v1);\n    __syncwarp();\n    if (ql < n) {\n      const uint4 val = lds128(lda);\n      *reinterpret_cast<uint4*>(out + (size_t)(rbase + ql) * KDIM + c0 + 8 * qh) = val;\n    }\n    __syncwarp();\n    return;\n  }\n  if (MODE == 0) {\n    const int j0 = wb * 64 + w * 8;\n#pragma unroll\n    for (int jp = 0; jp < N / 32; ++jp) {\n      uint32_t v[4];\n#pragma unroll\n      for (int u = 0; u < 4; ++u) {\n        const int i = jp * 4 + u;\n        const float g0 = acc[4 * i] * gs, g1 = acc[4 * i + 1] * gs;\n        const float u0 = acc[4 * i + 2] * gs, u1 = acc[4 * i + 3] * gs;\n        v[u] = pack2(pft222_epi_silu<N>(g0) * u0, pft222_epi_silu<N>(g1) * u1);\n      }\n      stsm_x4_t(stg + lane * 16, v[0], v[1], v[2], v[3]);\n      __syncwarp();\n      const int route = jp * 32 + lane;\n      if (route < n) {\n        const uint4 val = lds128(stg + lane * 16);\n        *reinterpret_cast<uint4*>(out + (size_t)(rbase + route) * KDIM + j0) = val;\n      }\n      __syncwarp();\n    }\n  } else {\n    const int c0 = wb * 128 + w * 16;\n    const int mi = lane >> 3, rr = lane & 7;\n    const int rl = 8 * (mi >> 1) + rr, hf = mi & 1;\n    const uint32_t sta = stg + rl * 32 + ((hf ^ ((rl >> 2) & 1)) << 4);\n    const int ql = lane >> 1, qh = lane & 1;\n    const uint32_t lda = stg + ql * 32 + ((qh ^ ((ql >> 2) & 1)) << 4);\n#pragma unroll\n    for (int jp = 0; jp < N / 16; ++jp) {\n      const int i0 = 2 * jp, i1 = 2 * jp + 1;\n      const uint32_t v0 = pack2(acc[4 * i0] * gs, acc[4 * i0 + 1] * gs);\n      const uint32_t v1 = pack2(acc[4 * i0 + 2] * gs, acc[4 * i0 + 3] * gs);\n      const uint32_t v2 = pack2(acc[4 * i1] * gs, acc[4 * i1 + 1] * gs);\n      const uint32_t v3 = pack2(acc[4 * i1 + 2] * gs, acc[4 * i1 + 3] * gs);\n      stsm_x4_t(sta, v0, v1, v2, v3);\n      __syncwarp();\n      const int route = jp * 16 + ql;\n      if (route < n) {\n        const uint4 val = lds128(lda);\n        *reinterpret_cast<uint4*>(out + (size_t)(rbase + route) * KDIM + c0 + 8 * qh) = val;\n      }\n      __syncwarp();\n    }\n  }\n}\n\n// PF-006 (TS 1): the tile\'s output staged as TMA store boxes: sub-tile (c >> 3) = 64 columns, [256 routes][128 B] with the 128-byte\n// swizzle (16-byte chunk c & 7 of route r at chunk (c & 7) ^ (r & 7)).\n// PF-030 (HWE): the consumers stage bf16(acc x gs) only (PF-006\'s W2 packing, for W13 too): W2 as PF-006 (warp w owns chunks 2w, 2w + 1 = y columns\n// 16 w .. 16 w + 15 of the tile); W13 with the gate rows (hf 0) in sub-tile 0 and the up rows (hf 1) in sub-tile 1, chunk w = inter\n// columns 8 w .. 8 w + 7, so the helpers\' SwiGLU unit (route r, chunk c) reads gate and up at the same offset in the two sub-tiles and\n// writes its result over the gate chunk: the TMA store layout of the {64 columns, n routes} inter box, with no hazard between units.\nconstexpr int SUBT = 256 * 128;\ntemplate <int N>\nDEV void fstage_h(const float (&acc)[N / 2], const uint32_t ctile, const float gs, const int w, const int lane, const int mode) {\n  const int mi = lane >> 3, rr = lane & 7;\n  const int rl = 8 * (mi >> 1) + rr, hf = mi & 1;\n  const int cc = mode == 0 ? (hf << 3) | w : 2 * w + hf;\n  const uint32_t a0 = ctile + (cc >> 3) * SUBT + rl * 128 + (((cc & 7) ^ (rl & 7)) << 4);\n#pragma unroll\n  for (int jp = 0; jp < N / 16; ++jp) {\n    const int i0 = 2 * jp, i1 = 2 * jp + 1;\n    const uint32_t v0 = pack2(acc[4 * i0] * gs, acc[4 * i0 + 1] * gs);\n    const uint32_t v1 = pack2(acc[4 * i0 + 2] * gs, acc[4 * i0 + 3] * gs);\n    const uint32_t v2 = pack2(acc[4 * i1] * gs, acc[4 * i1 + 1] * gs);\n    const uint32_t v3 = pack2(acc[4 * i1 + 2] * gs, acc[4 * i1 + 3] * gs);\n    stsm_x4_t(a0 + jp * 16 * 128, v0, v1, v2, v3);\n  }\n}\nDEV void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory"); }\nDEV void tma_store2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\\n"\n               ::"l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");\n}\nDEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory"); }\nDEV void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory"); }\nDEV void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\\n" ::: "memory"); }\n// PF-030 (r44 plan HWE): the producer warpgroup\'s warps 1-3 (threads 32..127, 40 registers; thread 0 stays the TMA producer) finish every\n// TS 1 tile off the consumers\' critical path. sfull: one arrival per consumer warp per job (and for the end marker, entry x < 0); sempty:\n// helper 0, once the job\'s staging has been read. W13: SwiGLU per 16-byte unit (route r, chunk c) = 8 x silu(gate) x up in FP32 from the\n// staged bf16 gate / up (SGLang\'s numerics: Marlin\'s bf16 gate / up, silu_and_mul\'s FP32 math, bf16 out), written over the gate chunk; the\n// first na = 32 floor(n / 32) routes leave by ONE TMA store (a {64, na} box of tm.h), the n - na <= 31 others by coalesced 16-byte stores\n// (4 whole 128-byte rows per warp instruction); then the publish: the TMA part\'s wait_group 0 + fence.proxy.async.global and the stores\'\n// fence.proxy.async.global + barrier before helper 0\'s release add on dn[chunk] (PF-005 / PF-006\'s two protocols). W2: helper 0 issues\n// the TMA stores of the first na routes (two {64, na} boxes of tm.y) at once, the helpers copy the other routes out meanwhile.\n// (v2) Two SwiGLU units in flight per helper thread; the exit waits only for the TMA\'s reads of the staging.\nDEV void bar_helpers() { asm volatile("bar.sync 2, 96;\\n" ::: "memory"); }\nDEV uint32_t swiglu2(const uint32_t g, const uint32_t u) {\n  const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g));\n  const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));\n  return pack2(silu(gf.x) * uf.x, silu(gf.y) * uf.y);\n}\nDEV int4 swiglu4(const uint4 g, const uint4 u) {\n  return make_int4((int)swiglu2(g.x, u.x), (int)swiglu2(g.y, u.y), (int)swiglu2(g.z, u.z), (int)swiglu2(g.w, u.w));\n}\nDEV void fhelper(const FP& p, const FMaps& tm, uint8_t* smem) {\n  using LY = Lay<1>;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t SFULL = sb + LY::OFF_BAR + (2 * NS + 4) * 8, SEMPTY = SFULL + 8;\n  const uint32_t ctile = sb + LY::OFF_STG;\n  const int ht = (int)threadIdx.x - 32;  // 0 .. 95\n  for (uint32_t u = 0;; ++u) {\n#if PFT53_HSLEEP\n    for (;;) {  // PFT-053 M5: a sleeping poll for the next job (R5 c-claude s256) instead of the try_wait spin\n      uint32_t ok;\n      asm volatile("{\\n .reg .pred q;\\n mbarrier.test_wait.parity.shared::cta.b64 q, [%1], %2;\\n selp.u32 %0, 1, 0, q;\\n}\\n"\n                   : "=r"(ok) : "r"(SFULL), "r"(u & 1) : "memory");\n      if (ok) break;\n      __nanosleep(PFT53_HSLEEP);\n    }\n#else\n    mbar_wait(SFULL, u & 1);\n#endif\n    const uint4 d = lds128(sb + LY::OFF_DESC);\n    const int ex = (int)d.x;\n    if (ex < 0) break;\n    const int mode = (ex >> 5) & 1, chunk = ex >> 6, wt = (int)d.y, rbase = (int)d.z, n = (int)(d.w & 0xFFFFu);\n    const int na = n & ~31;  // routes stored by TMA\n    if (mode == 0) {\n      // two units in flight per thread (units q and q + 96, 12 routes apart): their four smem loads issue before the math (under the\n      // mainloop\'s wgmma / TMA traffic a helper\'s smem load takes ~600 cycles: one unit at a time made the SwiGLU ~4.7x its MUFU bound)\n      const int nu = n * 8;\n#pragma unroll 1\n      for (int q = ht; q < nu; q += 192) {\n        const int q2 = q + 96;\n        const int r = q >> 3, c = q & 7, r2 = q2 >> 3, c2 = q2 & 7;\n        const uint32_t a = ctile + r * 128 + ((c ^ (r & 7)) << 4), a2 = ctile + r2 * 128 + ((c2 ^ (r2 & 7)) << 4);\n        const uint4 g = lds128(a), v = lds128(a + SUBT);\n        uint4 g2 = g, v2 = v;\n        if (q2 < nu) {\n          g2 = lds128(a2);\n          v2 = lds128(a2 + SUBT);\n        }\n        const int4 o = swiglu4(g, v);\n        if (r < na) sts128(a, o);\n        else *reinterpret_cast<int4*>(p.inter + (size_t)(rbase + r) * KDIM + wt * 64 + c * 8) = o;\n        if (q2 < nu) {\n          const int4 o2 = swiglu4(g2, v2);\n          if (r2 < na) sts128(a2, o2);\n          else *reinterpret_cast<int4*>(p.inter + (size_t)(rbase + r2) * KDIM + wt * 64 + c2 * 8) = o2;\n        }\n      }\n      fence_proxy_async_smem();                 // the in-place results -> the TMA store (async proxy)\n      if (na < n) fence_proxy_async_global();   // the 16-byte stores -> the W2 tiles\' TMA loads (as fpublish)\n      bar_helpers();\n      if (ht == 0) {\n        if (na > 0) {  // (TS 1 chunks have n >= 65: always; kept for any class split)\n          tma_store2d(&tm.h[(na >> 5) - 1], ctile, wt * 64, rbase);\n          bulk_commit();\n          bulk_wait_read0();\n        }\n        mbar_arrive(SEMPTY);\n        if (na > 0) {\n          bulk_wait0();\n          fence_proxy_async_global();\n        }\n        red_release_add(p.dn + chunk, 1);\n      }\n    } else {\n      if (ht == 0 && na > 0) {\n        tma_store2d(&tm.y[(na >> 5) - 1], ctile, wt * 128, rbase);\n        tma_store2d(&tm.y[(na >> 5) - 1], ctile + SUBT, wt * 128 + 64, rbase);\n        bulk_commit();\n      }\n#pragma unroll 1\n      for (int q = na * 16 + ht; q < n * 16; q += 96) {\n        const int r = q >> 4, cc = q & 15;\n        const uint4 v = lds128(ctile + (cc >> 3) * SUBT + r * 128 + (((cc & 7) ^ (r & 7)) << 4));\n        *reinterpret_cast<uint4*>(p.y + (size_t)(rbase + r) * KDIM + wt * 128 + cc * 8) = v;\n      }\n      bar_helpers();\n      if (ht == 0) {\n        if (na > 0) bulk_wait_read0();\n        mbar_arrive(SEMPTY);\n      }\n    }\n  }\n  // the CTA may exit once its last TMA stores have READ the staging (CUTLASS\'s tma_store_wait): their global writes complete with the grid\n  // (y is read only by the combine, after TS 2 has waited for this grid; the W13 stores were completed above for the publish). Waiting for\n  // the writes here held the SM ~2 us longer, and TS 2\'s CTA (205 KB of smem) cannot start on it before this one has exited.\n  if (ht == 0) bulk_wait_read0();\n}\n\n// the four k16 A fragments of one 64-k stage of a warp\'s 16-row slice (pft508_v7_pf2\'s decode)\nDEV void fdec4(const uint4 cw, const uint2 sw, const uint32_t m16, uint32_t (&F)[4][4]) {\n#if R4_A1M\n  const uint32_t ma1 = m16 * 0x108u + 4u;\n  decode_a1(cw.x, scale_bits(sw.x, 0, m16), F[0], ma1);\n  decode_a1(cw.y, scale_bits(sw.x, 1, m16), F[1], ma1);\n  decode_a1(cw.z, scale_bits(sw.y, 0, m16), F[2], ma1);\n  decode_a1(cw.w, scale_bits(sw.y, 1, m16), F[3], ma1);\n#else\n  decode(cw.x, scale_bits(sw.x, 0, m16), F[0]);\n  decode(cw.y, scale_bits(sw.x, 1, m16), F[1]);\n  decode(cw.z, scale_bits(sw.y, 0, m16), F[2]);\n  decode(cw.w, scale_bits(sw.y, 1, m16), F[3]);\n#endif\n}\n\n// after a W13 tile\'s epilogue: publish its inter rows to the W2 tiles (TMA, async proxy, other SMs)\nDEV void fpublish(const FP& p, const int chunk, const int w, const int lane) {\n  fence_proxy_async_global();\n  bar_consumers();\n  if (w == 0 && lane == 0) red_release_add(p.dn + chunk, 1);\n}\n\ntemplate <int N, int MB>\nDEV void frun_tile(const FP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, const uint32_t tqi,\n                   uint32_t& ue) {\n  constexpr int NR = N / 2;\n  using LY = Lay<MB == 1 ? 1 : 2>;\n  constexpr int NST = LY::NST;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + LY::OFF_BAR, EMPTY = FULL + NST * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wofs = sb + LY::OFF_WT + w * 512 + lane * 16;\n  const uint32_t sofs = sb + LY::OFF_WT + WCODE + w * 64 + g * 8;\n#if R4_SHFL4\n  const uint32_t sh_off = (uint32_t)((lane & 2) << 1), sh_psel = 0x4240u + (uint32_t)(lane & 1) * 0x0101u;\n#endif\n  float acc0[NR], acc1[MB == 2 ? NR : 1];\n#pragma unroll\n  for (int i = 0; i < NR; ++i) acc0[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < (MB == 2 ? NR : 1); ++i) acc1[i] = 0.f;\n  int prev = -1;\n  uint32_t fa[MB][4][4], fb[MB][4][4];\n#if R4_SHFL4\n#define R4_FDEC_CALL(CW, SADDR, FOUT) fdec4_shfl((CW), (SADDR), sh_off, sh_psel, m16, (FOUT))\n#else\n#define R4_FDEC_CALL(CW, SADDR, FOUT) do { const uint2 sw = lds64(SADDR); fdec4((CW), sw, m16, (FOUT)); } while (0)\n#endif\n#define PF2_SUB(F, SLOT, WOFF, XOFF)                                                                     \\\n  {                                                                                                      \\\n    _Pragma("unroll") for (int h = 0; h < MB; ++h) {                                                     \\\n      const uint4 cw = lds128(wofs + (SLOT) * LY::WSS + (WOFF) + h * WST);                               \\\n      R4_FDEC_CALL(cw, sofs + (SLOT) * LY::WSS + (WOFF) + h * WST, F[h]);                                \\\n    }                                                                                                    \\\n    wgmma_fence();                                                                                       \\\n    const uint64_t d = desc_sw128(sb + OFF_X + (SLOT) * LY::XSTT + (XOFF));                              \\\n    _Pragma("unroll") for (int st = 0; st < 4; ++st) {                                                   \\\n      wgmma_rs<N>(acc0, F[0][st], d + 2 * st);                                                           \\\n      if constexpr (MB == 2) wgmma_rs<N>(acc1, F[MB - 1][st], d + 2 * st);                               \\\n    }                                                                                                    \\\n    wgmma_commit();                                                                                      \\\n  }\n#define PF2_RELEASE_PREV()                                                                               \\\n  if (prev >= 0) {                                                                                       \\\n    __syncwarp();                                                                                        \\\n    if (lane == 0) mbar_arrive(EMPTY + prev * 8);                                                        \\\n  }\n  if constexpr (MB == 2) {\n    for (int ks = 0; ks < NKS / 2; ++ks) {\n      const int slot = (int)(s % NST);\n      mbar_wait(FULL + slot * 8, (s / NST) & 1);\n      PF2_SUB(fa, slot, 0, 0)\n      wgmma_wait<1>();\n      PF2_RELEASE_PREV()\n      PF2_SUB(fb, slot, WST2, N * 128)\n      wgmma_wait<1>();\n      prev = slot;\n      ++s;\n    }\n  } else {\n    for (int ks = 0; ks < NKS; ks += 2) {\n      {\n        const int slot = (int)(s % NS);\n        mbar_wait(FULL + slot * 8, (s / NS) & 1);\n        PF2_SUB(fa, slot, 0, 0)\n        wgmma_wait<1>();\n        PF2_RELEASE_PREV()\n        prev = slot;\n        ++s;\n      }\n      {\n        const int slot = (int)(s % NS);\n        mbar_wait(FULL + slot * 8, (s / NS) & 1);\n        PF2_SUB(fb, slot, 0, 0)\n        wgmma_wait<1>();\n        PF2_RELEASE_PREV()\n        prev = slot;\n        ++s;\n      }\n    }\n  }\n#undef PF2_SUB\n#undef PF2_RELEASE_PREV\n  wgmma_wait<0>();\n  fence_acc(acc0);\n  if constexpr (MB == 2) fence_acc(acc1);\n  __syncwarp();\n  if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n  const int e = ent.x & 31, mode = (ent.x >> 5) & 1, chunk = ent.x >> 6;\n  const int wt = ent.y, rbase = ent.z, n = ent.w & 0xFFFF;\n  const uint32_t stg = sb + LY::OFF_STG + w * LY::STGW;\n  if constexpr (MB == 1) {\n    // PF-030 (HWE): once the helpers have released the previous job\'s staging, stage bf16(acc x gs) (W13: gate / up; W2: y), fence it for\n    // the TMA store (W2 reads it directly; the W13 helpers fence their own results), then ONE sfull arrival per warp (8 per job); warp 0\n    // writes the job\'s entry first. The SwiGLU, the stores and the W13 publish are the helper warps\' (fhelper). wt / rbase / n / chunk\n    // travel in the entry.\n    const uint32_t ctile = sb + LY::OFF_STG;\n    const uint32_t SFULL = sb + LY::OFF_BAR + (2 * NS + 4) * 8, SEMPTY = SFULL + 8;\n    if (ue > 0) mbar_wait(SEMPTY, (ue - 1) & 1);\n    fstage_h<N>(acc0, ctile, __ldcg(mode == 0 ? p.g13 + e : p.g2 + e), w, lane, mode);\n    if (mode == 1) fence_proxy_async_smem();\n    __syncwarp();\n    if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, ent);\n    if (lane == 0) mbar_arrive(SFULL);\n    ++ue;\n  } else\n  if (mode == 0) {\n    const float gs = __ldcg(p.g13 + e);\n    if constexpr (MB == 2) {\n      fepi<0, N>(p.inter, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n      fepi<0, N>(p.inter, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n    } else {\n      fepi<0, N>(p.inter, acc0, stg, wt, rbase, n, gs, w, lane);\n    }\n    fpublish(p, chunk, w, lane);\n  } else {\n    const float gs = __ldcg(p.g2 + e);\n    if constexpr (MB == 2) {\n      fepi<1, N>(p.y, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n      fepi<1, N>(p.y, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n    } else {\n      fepi<1, N>(p.y, acc0, stg, wt, rbase, n, gs, w, lane);\n    }\n  }\n}\n\n\n// PFT-068b split helpers (SP instance only)\n// zero this W13 tile\'s 1/32 of its chunk\'s split slot (16 routes x KDIM FP32): 512 float4 per tile, 2 per consumer thread\nDEV void pf68_zero(float* slot, const int wt, const int w, const int lane) {\n  float4* b = reinterpret_cast<float4*>(slot) + wt * 512 + w * 32 + lane;\n  b[0] = make_float4(0.f, 0.f, 0.f, 0.f);\n  b[256] = make_float4(0.f, 0.f, 0.f, 0.f);\n}\nDEV void pf68_red4(float* a, const float (&x)[4]) {\n  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"l"(a), "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]) : "memory");\n}\n// 4x4 transpose over lane bits 2..3 (k = (lane >> 2) & 3): in, lane k holds row k\'s values of the 4 routes j; out, route k\'s 4 rows\nDEV void pf68_t4(float (&x)[4], const int k) {\n  const bool hi = k & 2, od = k & 1;\n  float s0 = hi ? x[0] : x[2], s1 = hi ? x[1] : x[3];\n  float r0 = __shfl_xor_sync(0xffffffffu, s0, 8), r1 = __shfl_xor_sync(0xffffffffu, s1, 8);\n  if (hi) { x[0] = r0; x[1] = r1; } else { x[2] = r0; x[3] = r1; }\n  s0 = od ? x[0] : x[1];\n  s1 = od ? x[2] : x[3];\n  r0 = __shfl_xor_sync(0xffffffffu, s0, 4);\n  r1 = __shfl_xor_sync(0xffffffffu, s1, 4);\n  if (od) { x[0] = r0; x[2] = r1; } else { x[1] = r0; x[3] = r1; }\n}\n// a K-piece\'s partial W2 tile (frun_mma\'s m16n8 fragments, warp w: y columns 256 wt + 128 A + 16 w + row) -> red.add into the slot,\n// one 16-byte vector per (route, 4 consecutive columns)\ntemplate <int ANR>\nDEV void pf68_red(float* slot, const float (&acc0)[ANR], const float (&acc1)[ANR], const int wt, const int n, const int w, const int lane) {\n  const int k = (lane >> 2) & 3;\n  const int route = 8 * (k >> 1) + 2 * (lane & 3) + (k & 1);\n  float* rowp = slot + (size_t)route * KDIM + 256 * wt + 16 * w + 4 * (lane >> 4);\n#pragma unroll\n  for (int A = 0; A < 2; ++A) {\n#pragma unroll\n    for (int R = 0; R < 2; ++R) {\n      float x[4];\n#pragma unroll\n      for (int j = 0; j < 4; ++j) {\n        const int i = (j >> 1) * 4 + 2 * R + (j & 1);  // fragment element of route 8 (j >> 1) + 2 (lane & 3) + (j & 1), row 8 R + g\n        x[j] = i < ANR ? (A ? acc1[i < ANR ? i : 0] : acc0[i < ANR ? i : 0]) : 0.f;\n      }\n      pf68_t4(x, k);\n      if (route < n) pf68_red4(rowp + 128 * A + 8 * R, x);\n    }\n  }\n}\ntemplate <int NT, int SP = 0, int PC = 0>\nDEV void frun_mma(const FP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, const uint32_t tqi) {\n  constexpr int NST = Lay<2>::NST;\n  constexpr int EN = (R4_SMLEAN == 1) ? (8 * NT) : 32;\n  constexpr int ANR = EN / 2;\n  constexpr uint32_t XBOX = (R4_SMLEAN == 1) ? ((uint32_t)(8 * NT) * 128u) : (32u * 128u);\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + Lay<2>::OFF_BAR, EMPTY = FULL + NST * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n#if R4_A1M\n  const uint32_t ma1 = m16 * 0x108u + 4u;\n#endif\n  const uint32_t wofs = sb + Lay<2>::OFF_WT + w * 512 + lane * 16;\n  const uint32_t sofs = sb + Lay<2>::OFF_WT + WCODE + w * 64 + g * 8;\n#if R4_SHFL4\n  const uint32_t sh_off = (uint32_t)((lane & 2) << 1), sh_psel = 0x4240u + (uint32_t)(lane & 1) * 0x0101u;\n#endif\n  const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;\n  float acc0[ANR], acc1[ANR];\n#pragma unroll\n  for (int i = 0; i < ANR; ++i) acc0[i] = acc1[i] = 0.f;\n  for (int ks = 0; ks < (PC ? NKS / 2 / PF68_R8Q : NKS / 2); ++ks) {\n    const uint32_t si = PC ? s + ks : s;\n    const int slot = (int)(si % NST);\n    mbar_wait(FULL + slot * 8, (si / NST) & 1);\n#pragma unroll\n    for (int j = 0; j < 2; ++j) {\n#if R4_SHFL4 || R4_A1M\n      const uint4 cw0 = lds128(wofs + slot * WSLOT + j * WST2);\n      const uint4 cw1 = lds128(wofs + slot * WSLOT + j * WST2 + WST);\n#if R4_SHFL4\n      const uint32_t sm0 = scale_lane1(sofs + slot * WSLOT + j * WST2, sh_off, sh_psel, m16);\n      const uint32_t sm1 = scale_lane1(sofs + slot * WSLOT + j * WST2 + WST, sh_off, sh_psel, m16);\n#else\n      const uint2 sw0 = lds64(sofs + slot * WSLOT + j * WST2);\n      const uint2 sw1 = lds64(sofs + slot * WSLOT + j * WST2 + WST);\n#endif\n      const uint32_t xb = sb + OFF_X + slot * Lay<2>::XSTT + j * XBOX;\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t f0[4], f1[4];\n        const uint32_t q0 = st == 0 ? cw0.x : st == 1 ? cw0.y : st == 2 ? cw0.z : cw0.w;\n        const uint32_t q1 = st == 0 ? cw1.x : st == 1 ? cw1.y : st == 2 ? cw1.z : cw1.w;\n#if R4_SHFL4\n        const uint32_t sc0 = sm0;\n        const uint32_t sc1 = sm1;\n#else\n        const uint32_t sc0 = scale_bits(st < 2 ? sw0.x : sw0.y, st & 1, m16);\n        const uint32_t sc1 = scale_bits(st < 2 ? sw1.x : sw1.y, st & 1, m16);\n#endif\n#if R4_A1M\n        decode_a1(q0, sc0, f0, ma1);\n        decode_a1(q1, sc1, f1, ma1);\n#else\n        decode(q0, sc0, f0);\n        decode(q1, sc1, f1);\n#endif\n#else\n      const uint4 cw0 = lds128(wofs + slot * WSLOT + j * WST2);\n      const uint2 sw0 = lds64(sofs + slot * WSLOT + j * WST2);\n      const uint4 cw1 = lds128(wofs + slot * WSLOT + j * WST2 + WST);\n      const uint2 sw1 = lds64(sofs + slot * WSLOT + j * WST2 + WST);\n      const uint32_t xb = sb + OFF_X + slot * Lay<2>::XSTT + j * XBOX;\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t f0[4], f1[4];\n        const uint32_t q0 = st == 0 ? cw0.x : st == 1 ? cw0.y : st == 2 ? cw0.z : cw0.w;\n        const uint32_t q1 = st == 0 ? cw1.x : st == 1 ? cw1.y : st == 2 ? cw1.z : cw1.w;\n        decode(q0, scale_bits(st < 2 ? sw0.x : sw0.y, st & 1, m16), f0);\n        decode(q1, scale_bits(st < 2 ? sw1.x : sw1.y, st & 1, m16), f1);\n#endif\n        const uint32_t chh = (uint32_t)(((2 * st + lh) ^ lt) << 4);\n        if (NT == 1) {\n          uint32_t b0, b1;\n          ldsm_x2(b0, b1, xb + lt * 128 + chh);\n          mma16816(acc0, f0, b0, b1);\n          mma16816(acc1, f1, b0, b1);\n        } else {\n#pragma unroll\n          for (int hb = 0; hb < NT / 2; ++hb) {\n            uint32_t b[4];\n            ldsm_x4(b, xb + (16 * hb + 8 * lp + lt) * 128 + chh);\n            mma16816(acc0 + 8 * hb, f0, b[0], b[1]);\n            mma16816(acc1 + 8 * hb, f1, b[0], b[1]);\n            mma16816(acc0 + 8 * hb + 4, f0, b[2], b[3]);\n            mma16816(acc1 + 8 * hb + 4, f1, b[2], b[3]);\n          }\n        }\n      }\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(EMPTY + slot * 8);\n    if constexpr (!PC) ++s;\n  }\n  if constexpr (PC) {\n    static_assert((NKS / 2 - NKS / 2 / PF68_R8Q) % (2 * NST) == 0, "a piece must leave the ring where a whole tile does");\n    s += NKS / 2;\n  }\n  const int r8s = SP ? ((ent.y >> 12) & 3) : 0;  // PFT-068b: split slot + 1\n  const int e = ent.x & 31, mode = (ent.x >> 5) & 1, chunk = ent.x >> 6;\n  const int wt = SP ? (ent.y & 255) : ent.y, rbase = ent.z, n = ent.w & 0xFFFF;\n  const uint32_t stg = sb + Lay<2>::OFF_STG + w * Lay<2>::STGW;\n  if (mode == 0) {\n    const float gs = __ldcg(p.g13 + e);\n    fepi<0, EN>(p.inter, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n    fepi<0, EN>(p.inter, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n    if (SP && r8s) pf68_zero(p.scr + (size_t)(r8s - 1) * 16 * KDIM, wt, w, lane);  // ordered before the pieces by the publish\n    fpublish(p, chunk, w, lane);\n  } else if constexpr (PC) {  // PFT-068b: the piece\'s FP32 partials (no scale: the combine applies gs once to the sum)\n    pf68_red<ANR>(p.scr + (size_t)(r8s - 1) * 16 * KDIM, acc0, acc1, wt, n, w, lane);\n  } else {\n    const float gs = __ldcg(p.g2 + e);\n    fepi<1, EN>(p.y, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n    fepi<1, EN>(p.y, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n  }\n}\n\n\n#if PFT17_S1\n// PFT-017 s1_ts1_hwe (R01-c-gemini 3.3): a cls-3 (N128) chunk\'s tile is one 256-row weight unit (MB 2, KCOM 2: one commit per 32 k);\n// its 9216 B weight stage sits in the upper half of the X slot ([16384, 25600): a 128-route box fills only [0, 16384)); the two\n// 128-row halves are staged one after the other into the HWE staging as the jobs 2 wt and 2 wt + 1 (the helpers\' dn publish: 64 per\n// W13 chunk, as with 128-row tiles). Same k order per accumulator as frun_tile<128, 1>: bitwise its outputs.\nDEV void frun_tile_ts1_m256_k32(const FP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, uint32_t& ue) {\n  constexpr int N = 128, NR = N / 2;\n  using LY = Lay<1>;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + LY::OFF_BAR, EMPTY = FULL + NS * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wbase = sb + OFF_X + 16384u;\n  const uint32_t wofs2 = wbase + w * 512 + lane * 16;\n  const uint32_t sofs2 = wbase + WCODE + w * 64 + g * 8;\n#if R4_SHFL4\n  const uint32_t sh_off2 = (uint32_t)((lane & 2) << 1), sh_psel2 = 0x4240u + (uint32_t)(lane & 1) * 0x0101u;\n#endif\n  float acc0[NR], acc1[NR];\n#pragma unroll\n  for (int i = 0; i < NR; ++i) {\n    acc0[i] = 0.f;\n    acc1[i] = 0.f;\n  }\n  int prev = -1;\n  uint32_t fa[2][2][4], fb[2][2][4];\n  for (int ks = 0; ks < NKS; ++ks) {\n    const int slot = (int)(s % NS);\n    mbar_wait(FULL + slot * 8, (s / NS) & 1);\n#if R4_SHFL4 || R4_A1M\n    uint4 cw[2];\n#if R4_SHFL4\n    uint32_t sm_s1[2];\n#else\n    uint2 sw[2];\n#endif\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      cw[h] = lds128(wofs2 + slot * XST + h * WST);\n#if R4_SHFL4\n      sm_s1[h] = scale_lane1(sofs2 + slot * XST + h * WST, sh_off2, sh_psel2, m16);\n      const uint32_t s0 = sm_s1[h];\n      const uint32_t s1 = sm_s1[h];\n#else\n      sw[h] = lds64(sofs2 + slot * XST + h * WST);\n      const uint32_t s0 = scale_bits(sw[h].x, 0, m16);\n      const uint32_t s1 = scale_bits(sw[h].x, 1, m16);\n#endif\n#if R4_A1M\n      const uint32_t ma1_a = m16 * 0x108u + 4u;\n      decode_a1(cw[h].x, s0, fa[h][0], ma1_a);\n      decode_a1(cw[h].y, s1, fa[h][1], ma1_a);\n#else\n      decode(cw[h].x, s0, fa[h][0]);\n      decode(cw[h].y, s1, fa[h][1]);\n#endif\n    }\n#else\n    uint4 cw[2];\n    uint2 sw[2];\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      cw[h] = lds128(wofs2 + slot * XST + h * WST);\n      sw[h] = lds64(sofs2 + slot * XST + h * WST);\n      decode(cw[h].x, scale_bits(sw[h].x, 0, m16), fa[h][0]);\n      decode(cw[h].y, scale_bits(sw[h].x, 1, m16), fa[h][1]);\n    }\n#endif\n    const uint64_t d = desc_sw128(sb + OFF_X + slot * XST);\n    wgmma_fence();\n#pragma unroll\n    for (int st = 0; st < 2; ++st) {\n      wgmma_rs<N>(acc0, fa[0][st], d + 2 * st);\n      wgmma_rs<N>(acc1, fa[1][st], d + 2 * st);\n    }\n    wgmma_commit();\n    wgmma_wait<1>();\n    if (prev >= 0) {\n      __syncwarp();\n      if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n    }\n#if R4_SHFL4 || R4_A1M\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n#if R4_SHFL4\n      const uint32_t s2 = sm_s1[h];\n      const uint32_t s3 = sm_s1[h];\n#else\n      const uint32_t s2 = scale_bits(sw[h].y, 0, m16);\n      const uint32_t s3 = scale_bits(sw[h].y, 1, m16);\n#endif\n#if R4_A1M\n      const uint32_t ma1_b = m16 * 0x108u + 4u;\n      decode_a1(cw[h].z, s2, fb[h][0], ma1_b);\n      decode_a1(cw[h].w, s3, fb[h][1], ma1_b);\n#else\n      decode(cw[h].z, s2, fb[h][0]);\n      decode(cw[h].w, s3, fb[h][1]);\n#endif\n    }\n#else\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      decode(cw[h].z, scale_bits(sw[h].y, 0, m16), fb[h][0]);\n      decode(cw[h].w, scale_bits(sw[h].y, 1, m16), fb[h][1]);\n    }\n#endif\n    wgmma_fence();\n#pragma unroll\n    for (int st = 0; st < 2; ++st) {\n      wgmma_rs<N>(acc0, fb[0][st], d + 4 + 2 * st);\n      wgmma_rs<N>(acc1, fb[1][st], d + 4 + 2 * st);\n    }\n    wgmma_commit();\n    wgmma_wait<1>();\n    prev = slot;\n    ++s;\n  }\n  wgmma_wait<0>();\n  fence_acc(acc0);\n  fence_acc(acc1);\n  __syncwarp();\n  if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n  const int e = ent.x & 31, mode = (ent.x >> 5) & 1;\n  const int wt = ent.y;\n  const uint32_t SFULL = sb + LY::OFF_BAR + (2 * NS + 4) * 8, SEMPTY = SFULL + 8;\n  const uint32_t ctile = sb + LY::OFF_STG;\n  const float gs = __ldcg(mode == 0 ? p.g13 + e : p.g2 + e);\n  if (ue > 0) mbar_wait(SEMPTY, (ue - 1) & 1);\n  fstage_h<N>(acc0, ctile, gs, w, lane, mode);\n  if (mode == 1) fence_proxy_async_smem();\n  __syncwarp();\n  if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, make_int4(ent.x, 2 * wt, ent.z, ent.w));\n  if (lane == 0) mbar_arrive(SFULL);\n  ++ue;\n  mbar_wait(SEMPTY, (ue - 1) & 1);\n  fstage_h<N>(acc1, ctile, gs, w, lane, mode);\n  if (mode == 1) fence_proxy_async_smem();\n  __syncwarp();\n  if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, make_int4(ent.x, 2 * wt + 1, ent.z, ent.w));\n  if (lane == 0) mbar_arrive(SFULL);\n  ++ue;\n}\n#endif\n\n#if R4_HOT1X > 0\nDEV void frun_hot1x_256_32(const FP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, uint32_t& ue) {\n  using LY = Lay<1>;\n  const uint32_t sb = smem_u32(smem);\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wofs = sb + LY::OFF_WT + w * 512 + lane * 16;\n  const uint32_t sofs = sb + LY::OFF_WT + WCODE + w * 64 + g * 8;\n#if R4_HOT1X == 2\n  const int lt_h = lane & 7, lh_h = (lane >> 3) & 1, lp_h = lane >> 4;\n#endif\n  float acc0[128], acc_t[16];\n#pragma unroll\n  for (int i = 0; i < 128; ++i) acc0[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < 16; ++i) acc_t[i] = 0.f;\n  uint32_t fa[2][4], fb[2][4];\n  const uint32_t s0 = s, s_end = s0 + NKS;\n#pragma unroll 1\n  for (; s < s_end; ++s) {\n    const uint32_t slot = s & 3u;\n    mbar_wait(sb + LY::OFF_BAR + slot * 8u, (s >> 2) & 1u);\n    {\n      const uint2 cw0 = lds64(wofs + slot * LY::WSS);\n      const uint32_t sw0 = lds32(sofs + slot * LY::WSS);\n#if R4_A1M\n      const uint32_t ma1 = m16 * 0x108u + 4u;\n      decode_a1(cw0.x, scale_bits(sw0, 0, m16), fa[0], ma1);\n      decode_a1(cw0.y, scale_bits(sw0, 1, m16), fa[1], ma1);\n#else\n      decode(cw0.x, scale_bits(sw0, 0, m16), fa[0]);\n      decode(cw0.y, scale_bits(sw0, 1, m16), fa[1]);\n#endif\n    }\n    wgmma_fence();\n#pragma unroll\n    for (int st = 0; st < 2; ++st) {\n      wgmma_rs<256>(acc0, fa[st], desc_sw128(sb + OFF_X + slot * LY::XSTT) + 2 * st);\n#if R4_HOT1X == 1\n      wgmma_rs<32>(acc_t, fa[st], desc_sw128(sb + LY::OFF_XT + slot * 4096u) + 2 * st);\n#endif\n    }\n    wgmma_commit();\n#if R4_HOT1X == 2\n    {\n      const uint32_t xbt = sb + LY::OFF_XT + slot * 4096u;\n#pragma unroll\n      for (int st = 0; st < 2; ++st) {\n        const uint32_t chh = (uint32_t)(((2 * st + lh_h) ^ lt_h) << 4);\n#pragma unroll\n        for (int hb = 0; hb < 2; ++hb) {\n          uint32_t bt[4];\n          ldsm_x4(bt, xbt + (16 * hb + 8 * lp_h + lt_h) * 128 + chh);\n          mma16816(acc_t + 8 * hb, fa[st], bt[0], bt[1]);\n          mma16816(acc_t + 8 * hb + 4, fa[st], bt[2], bt[3]);\n        }\n      }\n    }\n#endif\n    wgmma_wait<1>();\n    if (s > s0) {\n      __syncwarp();\n      if (lane == 0) mbar_arrive(sb + (LY::OFF_BAR + 32u) + ((s - 1u) & 3u) * 8u);\n    }\n    {\n      const uint2 cw1 = lds64(wofs + slot * LY::WSS + 8u);\n      const uint32_t sw1 = lds32(sofs + slot * LY::WSS + 4u);\n#if R4_A1M\n      const uint32_t ma1 = m16 * 0x108u + 4u;\n      decode_a1(cw1.x, scale_bits(sw1, 0, m16), fb[0], ma1);\n      decode_a1(cw1.y, scale_bits(sw1, 1, m16), fb[1], ma1);\n#else\n      decode(cw1.x, scale_bits(sw1, 0, m16), fb[0]);\n      decode(cw1.y, scale_bits(sw1, 1, m16), fb[1]);\n#endif\n    }\n    wgmma_fence();\n#pragma unroll\n    for (int st = 0; st < 2; ++st) {\n      wgmma_rs<256>(acc0, fb[st], desc_sw128(sb + OFF_X + slot * LY::XSTT) + 4 + 2 * st);\n#if R4_HOT1X == 1\n      wgmma_rs<32>(acc_t, fb[st], desc_sw128(sb + LY::OFF_XT + slot * 4096u) + 4 + 2 * st);\n#endif\n    }\n    wgmma_commit();\n#if R4_HOT1X == 2\n    {\n      const uint32_t xbt = sb + LY::OFF_XT + slot * 4096u;\n#pragma unroll\n      for (int st = 2; st < 4; ++st) {\n        const uint32_t chh = (uint32_t)(((2 * st + lh_h) ^ lt_h) << 4);\n#pragma unroll\n        for (int hb = 0; hb < 2; ++hb) {\n          uint32_t bt[4];\n          ldsm_x4(bt, xbt + (16 * hb + 8 * lp_h + lt_h) * 128 + chh);\n          mma16816(acc_t + 8 * hb, fb[st - 2], bt[0], bt[1]);\n          mma16816(acc_t + 8 * hb + 4, fb[st - 2], bt[2], bt[3]);\n        }\n      }\n    }\n#endif\n    wgmma_wait<1>();\n  }\n  wgmma_wait<0>();\n  fence_acc(acc0);\n  fence_acc(acc_t);\n  __syncwarp();\n  if (lane == 0) mbar_arrive(sb + (LY::OFF_BAR + 32u) + ((s - 1u) & 3u) * 8u);\n  const int e = ent.x & 31, mode = (ent.x >> 5) & 1;\n  const int wt = ent.y, rbase = ent.z, rem_t = (ent.w >> 24) & 0x3F;\n  const uint32_t SFULL = sb + LY::OFF_BAR + (2 * LY::NST + 4) * 8, SEMPTY = SFULL + 8;\n  const uint32_t ctile = sb + LY::OFF_STG;\n  const float gs = __ldcg(mode == 0 ? p.g13 + e : p.g2 + e);\n  if (ue > 0) mbar_wait(SEMPTY, (ue - 1) & 1);\n  fstage_h<256>(acc0, ctile, gs, w, lane, mode);\n  if (mode == 1) fence_proxy_async_smem();\n  __syncwarp();\n  if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, make_int4(ent.x, wt, rbase, 256));\n  if (lane == 0) mbar_arrive(SFULL);\n  ++ue;\n  mbar_wait(SEMPTY, (ue - 1) & 1);\n  fstage_h<32>(acc_t, ctile, gs, w, lane, mode);\n  if (mode == 1) fence_proxy_async_smem();\n  __syncwarp();\n  if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, make_int4(ent.x, wt, rbase + 256, rem_t));\n  if (lane == 0) mbar_arrive(SFULL);\n  ++ue;\n}\n#endif\ntemplate <int TS, int SP = 0>\nDEV void fconsumer(const FP& p, uint8_t* smem, const int wgc) {\n  const int q = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, w = wgc * 4 + q;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t TFULL = sb + Lay<TS>::OFF_BAR + 2 * Lay<TS>::NST * 8, TEMPTY = TFULL + 16;\n  uint32_t s = 0, tq = 0, ue = 0;\n  while (true) {\n    const uint32_t qs = tq & 1;\n    mbar_wait(TFULL + qs * 8, (tq >> 1) & 1);\n    const uint4 eu = lds128(sb + Lay<TS>::OFF_TQ + qs * 16);\n    __syncwarp();\n    if (lane == 0) mbar_arrive(TEMPTY + qs * 8);\n    ++tq;\n    const int4 ent = make_int4((int)eu.x, (int)eu.y, (int)eu.z, (int)eu.w);\n    if (ent.x < 0) {\n      if constexpr (TS == 1) {  // the end marker for the helper warps, once they have released the last job\'s staging: like every job,\n                                // ONE sfull arrival PER WARP (sfull takes 8; a single arrival would leave the helpers waiting forever)\n        const uint32_t SFULL = sb + Lay<TS>::OFF_BAR + (2 * NS + 4) * 8, SEMPTY = SFULL + 8;\n        if (ue > 0) mbar_wait(SEMPTY, (ue - 1) & 1);\n        if (w == 0 && lane == 0) sts128(sb + Lay<TS>::OFF_DESC, make_int4(-1, 0, 0, 0));\n        __syncwarp();\n        if (lane == 0) mbar_arrive(SFULL);\n      }\n      break;\n    }\n#if R4_HOT1X > 0 || PFT53_CLSMASK\n    const int cls = (ent.w >> 16) & 0xFF;\n#else\n    const int cls = ent.w >> 16;\n#endif\n    if constexpr (TS == 1) {\n#if R4_HOT1X > 0\n      if (cls == 7) {\n        if ((ent.w >> 24) & 0x3F) frun_hot1x_256_32(p, smem, s, ent, w, lane, ue);\n        else frun_tile<256, 1>(p, smem, s, ent, w, lane, tq - 1, ue);\n      }\n#else\n      if (cls == 7) frun_tile<256, 1>(p, smem, s, ent, w, lane, tq - 1, ue);\n#endif\n      else if (cls == 5) frun_tile<192, 1>(p, smem, s, ent, w, lane, tq - 1, ue);\n#if PFT17_S1\n      else frun_tile_ts1_m256_k32(p, smem, s, ent, w, lane, ue);\n#else\n      else frun_tile<128, 1>(p, smem, s, ent, w, lane, tq - 1, ue);\n#endif\n    } else {\n      if (cls == 1) {\n        frun_tile<64, 2>(p, smem, s, ent, w, lane, tq - 1, ue);\n#if R4_SMLEAN == 2\n      } else if (p.small_mma && (ent.w & 0xFFFF) <= 16) {\n        frun_tile<16, 2>(p, smem, s, ent, w, lane, tq - 1, ue);\n      } else {\n#else\n      } else if (p.small_mma && (ent.w & 0xFFFF) <= 16) {\n        if constexpr (SP) {\n          if ((ent.y >> 8) & 7) {\n            if ((ent.w & 0xFFFF) <= 8) frun_mma<1, 1, 1>(p, smem, s, ent, w, lane, tq - 1);\n            else frun_mma<2, 1, 1>(p, smem, s, ent, w, lane, tq - 1);\n          } else if ((ent.w & 0xFFFF) <= 8) frun_mma<1, 1, 0>(p, smem, s, ent, w, lane, tq - 1);\n          else frun_mma<2, 1, 0>(p, smem, s, ent, w, lane, tq - 1);\n        } else {\n        if ((ent.w & 0xFFFF) <= 8) frun_mma<1, 0>(p, smem, s, ent, w, lane, tq - 1);\n        else frun_mma<2, 0>(p, smem, s, ent, w, lane, tq - 1);\n        }\n      } else {\n#endif\n        frun_tile<32, 2>(p, smem, s, ent, w, lane, tq - 1, ue);\n      }\n    }\n  }\n}\n\ntemplate <int TS, int SP = 0>\n__global__ void __launch_bounds__(NTHR, 1) pft508_v7_pf2_fgemm(const __grid_constant__ FP p, const __grid_constant__ FMaps tm) {\n  extern __shared__ uint8_t smem_raw[];\n  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);\n  const uint32_t sb = smem_u32(smem);\n  if (threadIdx.x == 0) {\n    constexpr int OB = Lay<TS>::OFF_BAR;\n    constexpr int NST = Lay<TS>::NST;\n    for (int i = 0; i < NST; ++i) {\n      mbar_init(sb + OB + i * 8, 1);\n      mbar_init(sb + OB + (NST + i) * 8, 8);\n    }\n    for (int i = 0; i < 2; ++i) {\n      mbar_init(sb + OB + (2 * NST + i) * 8, 1);\n      mbar_init(sb + OB + (2 * NST + 2 + i) * 8, 8);\n    }\n    if (TS == 1) {\n      mbar_init(sb + OB + (2 * NST + 4) * 8, 8);\n      mbar_init(sb + OB + (2 * NST + 5) * 8, 1);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    for (int i = 0; i < 8; ++i) {\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.x[i]) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.h[i]) : "memory");\n      if (TS == 1) asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.y[i]) : "memory");\n    }\n  }\n  // the first-launched tile set waits for the gather (route tables, xs); the second rides behind it (PDL: its CTAs take the SMs the first\n  // one does not use or leaves; it reads only data complete before the first one passed its wait) and waits for it at its END, so the\n  // next kernel\'s wait covers both. order 1: TS 2 first, its CTAs beyond the route kernel\'s ws[W_ACT2] leave at once (after the wait).\n  const bool first = (TS == 1) == (p.order == 0);\n  if (first) griddep_wait();\n#if PFT53_EXIT2\n  if (TS == 2 && p.order == 0) {  // PFT-053 M4: CTAs past TS 2\'s tiles (48 per chunk) leave at once; CTA 0 always stays (its end wait\n                                 // on TS 1 keeps the chain transitive even with no TS 2 chunk)\n    const int nt2 = (p.ws[W_NCH] - p.ws[W_NMID]) * 48;\n    if ((int)blockIdx.x >= (nt2 > 1 ? nt2 : 1)) return;\n  }\n#endif\n  if (TS == 2 && p.order == 1 && (int)blockIdx.x >= p.ws[W_ACT2]) {\n    return;\n  }\n  griddep_launch();\n  __syncthreads();\n  const int wg = __shfl_sync(0xffffffffu, (int)threadIdx.x >> 7, 0);\n  if (wg == 0) {\n    reg_dec<40>();\n    if (threadIdx.x == 0) fproducer<TS, SP>(p, tm, smem);\n    else if (TS == 1 && threadIdx.x >= 32) fhelper(p, tm, smem);  // PF-030: warps 1-3 = the helper warps\n  } else {\n    reg_inc<232>();\n    fconsumer<TS, SP>(p, smem, wg - 1);\n    // only the consumer warpgroups wait for the first-launched kernel at the end: a griddepcontrol.wait executed by the producer warp\'s\n    // idle lanes stalls the diverged producer lane too (measured: the second kernel\'s producer froze until the first kernel completed)\n    if (!first) griddep_wait();\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ PF-012: the merged / chunked router\'s routing kernels\n// SGLang\'s fused_muse_spark_routing on l = l_hi + l_lo (decode_layer\'s route_k float op for float op, validated bitwise against SGLang there and by lab/micro/pf012_multi.py\n// routecheck on real h and adversarial logits), one warp per token, + this GPU\'s local ids; both read what their predecessor wrote with PLAIN loads after griddepcontrol.wait.\nDEV float pft508_v7_pf2_ex2(float x) {\n  float r;\n  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));\n  return r;\n}\nDEV float pft508_v7_pf2_divf(float a, float b) {\n  float r;\n  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));\n  return r;\n}\nDEV float pft508_v7_pf2_tsigmoid(float x) { return pft508_v7_pf2_divf(1.0f, pft508_v7_pf2_ex2((0.0f - x) * 1.4426950408889634f) + 1.0f); }\nDEV float pft508_v7_pf2_wmax(float v) {\n#pragma unroll\n  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));\n  return v;\n}\n\n// 4 warps per CTA, one token per warp; lg: the GEMM\'s FP32 output, row stride ld; hi logits at column c0, lo logits at c0 + 256\n__global__ void __launch_bounds__(128) pft508_v7_pf2_route_logits(const float* lg, int ld, int c0, const float* __restrict__ bias, float* __restrict__ wout,\n                                                        int* __restrict__ idout, int* __restrict__ lidout, const int* __restrict__ lstart,\n                                                        float mult, float eps, int T) {\n  const int lane = threadIdx.x & 31, token = blockIdx.x * 4 + (threadIdx.x >> 5);\n  const float4 b0 = __ldg(reinterpret_cast<const float4*>(bias + lane * 4)), b1 = __ldg(reinterpret_cast<const float4*>(bias + 128 + lane * 4));\n  const int ls = *lstart;\n  griddep_wait();\n  if (token >= T) return;\n  const float* row = lg + (size_t)token * ld + c0;\n  float4 g0 = *reinterpret_cast<const float4*>(row + lane * 4), g1 = *reinterpret_cast<const float4*>(row + 128 + lane * 4);\n  {\n    const float4 h0 = *reinterpret_cast<const float4*>(row + 256 + lane * 4), h1 = *reinterpret_cast<const float4*>(row + 256 + 128 + lane * 4);\n    g0.x += h0.x; g0.y += h0.y; g0.z += h0.z; g0.w += h0.w;\n    g1.x += h1.x; g1.y += h1.y; g1.z += h1.z; g1.w += h1.w;\n  }\n  float score[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};\n  const float biased[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n  int expert[8];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    expert[j] = lane * 4 + j;\n    expert[4 + j] = 128 + lane * 4 + j;\n  }\n#pragma unroll\n  for (int s = 0; s < 8; ++s) score[s] *= mult;\n#pragma unroll\n  for (int s = 0; s < 8; ++s) score[s] = pft508_v7_pf2_tsigmoid(score[s]);\n  float key[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) key[s] = biased[s] + score[s];\n  // stable odd-even transposition sort of the lane\'s 8 slots (descending key, equal keys keep their slot = id order)\n#pragma unroll\n  for (int r = 0; r < 8; ++r) {\n#pragma unroll\n    for (int i = r % 2; i + 1 < 8; i += 2) {\n      const bool swap = key[i + 1] > key[i];\n      const float k0 = swap ? key[i + 1] : key[i];\n      const float k1 = swap ? key[i] : key[i + 1];\n      const int e0 = swap ? expert[i + 1] : expert[i];\n      const int e1 = swap ? expert[i] : expert[i + 1];\n      const float s0 = swap ? score[i + 1] : score[i];\n      const float s1 = swap ? score[i] : score[i + 1];\n      key[i] = k0; key[i + 1] = k1;\n      expert[i] = e0; expert[i + 1] = e1;\n      score[i] = s0; score[i + 1] = s1;\n    }\n  }\n  float score_sum = 0.f;\n  int out_id = 0;\n  float out_score = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const float round_max = pft508_v7_pf2_wmax(key[0]);\n    const bool is_head = key[0] == round_max;\n    unsigned owners = 0;\n#pragma unroll\n    for (int g = 1; g >= 0; --g) {\n      const unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / 128 == g);\n      owners = (m != 0u) ? m : owners;\n    }\n    const int owner = __ffs(owners) - 1;\n    const int winner = __shfl_sync(0xffffffffu, expert[0], owner);\n    const float selected = __shfl_sync(0xffffffffu, score[0], owner);\n    const bool pop = expert[0] == winner;\n#pragma unroll\n    for (int s = 0; s + 1 < 8; ++s) {\n      if (s + k <= 6) {\n        key[s] = pop ? key[s + 1] : key[s];\n        expert[s] = pop ? expert[s + 1] : expert[s];\n        score[s] = pop ? score[s + 1] : score[s];\n      }\n    }\n    score_sum += selected;\n    if (lane == k) {\n      out_id = winner;\n      out_score = selected;\n    }\n  }\n  score_sum += eps;\n  const float inv = pft508_v7_pf2_divf(1.0f, score_sum);\n  if (lane < 8) {\n    idout[token * 8 + lane] = out_id;\n    lidout[token * 8 + lane] = (out_id - ls) & 255;\n    wout[token * 8 + lane] = out_score * inv;\n  }\n  griddep_launch();\n}\n\n// PF-012 (v6c): the same routing on NP K-chunk partials of the router GEMM ([NP, T, ld] FP32, chunk p at lg + p * pstride; hi logits at column c0, lo logits at c0 + 256 of each):\n// hi = (((p0 + p1) + p2) + ...), lo likewise (a fixed order), then l = hi + lo as pft508_v7_pf2_route_logits does; the rest is that kernel\'s text. No separate sum kernel, no split-K reduce kernel:\n// the chain behind the GEMM is this one small kernel (128 threads, a few dozen registers: it fits beside a resident pooler CTA).\ntemplate <int NP>\n__global__ void __launch_bounds__(128) pft508_v7_pf2_route_logits_p(const float* lg, long pstride, int ld, int c0, const float* __restrict__ bias, float* __restrict__ wout,\n                                                          int* __restrict__ idout, int* __restrict__ lidout, const int* __restrict__ lstart,\n                                                          float mult, float eps, int T) {\n  const int lane = threadIdx.x & 31, token = blockIdx.x * 4 + (threadIdx.x >> 5);\n  const float4 b0 = __ldg(reinterpret_cast<const float4*>(bias + lane * 4)), b1 = __ldg(reinterpret_cast<const float4*>(bias + 128 + lane * 4));\n  const int ls = *lstart;\n  griddep_wait();\n  if (token >= T) return;\n  const float* row = lg + (size_t)token * ld + c0;\n  float4 a0[NP], a1[NP], h0[NP], h1[NP];\n#pragma unroll\n  for (int p = 0; p < NP; ++p) {\n    const float* rp = row + (size_t)p * pstride;\n    a0[p] = *reinterpret_cast<const float4*>(rp + lane * 4);\n    a1[p] = *reinterpret_cast<const float4*>(rp + 128 + lane * 4);\n    h0[p] = *reinterpret_cast<const float4*>(rp + 256 + lane * 4);\n    h1[p] = *reinterpret_cast<const float4*>(rp + 256 + 128 + lane * 4);\n  }\n  float4 g0 = a0[0], g1 = a1[0], l0 = h0[0], l1 = h1[0];\n#pragma unroll\n  for (int p = 1; p < NP; ++p) {\n    g0.x = __fadd_rn(g0.x, a0[p].x); g0.y = __fadd_rn(g0.y, a0[p].y); g0.z = __fadd_rn(g0.z, a0[p].z); g0.w = __fadd_rn(g0.w, a0[p].w);\n    g1.x = __fadd_rn(g1.x, a1[p].x); g1.y = __fadd_rn(g1.y, a1[p].y); g1.z = __fadd_rn(g1.z, a1[p].z); g1.w = __fadd_rn(g1.w, a1[p].w);\n    l0.x = __fadd_rn(l0.x, h0[p].x); l0.y = __fadd_rn(l0.y, h0[p].y); l0.z = __fadd_rn(l0.z, h0[p].z); l0.w = __fadd_rn(l0.w, h0[p].w);\n    l1.x = __fadd_rn(l1.x, h1[p].x); l1.y = __fadd_rn(l1.y, h1[p].y); l1.z = __fadd_rn(l1.z, h1[p].z); l1.w = __fadd_rn(l1.w, h1[p].w);\n  }\n  g0.x = __fadd_rn(g0.x, l0.x); g0.y = __fadd_rn(g0.y, l0.y); g0.z = __fadd_rn(g0.z, l0.z); g0.w = __fadd_rn(g0.w, l0.w);\n  g1.x = __fadd_rn(g1.x, l1.x); g1.y = __fadd_rn(g1.y, l1.y); g1.z = __fadd_rn(g1.z, l1.z); g1.w = __fadd_rn(g1.w, l1.w);\n  float score[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};\n  const float biased[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n  int expert[8];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    expert[j] = lane * 4 + j;\n    expert[4 + j] = 128 + lane * 4 + j;\n  }\n#pragma unroll\n  for (int s = 0; s < 8; ++s) score[s] *= mult;\n#pragma unroll\n  for (int s = 0; s < 8; ++s) score[s] = pft508_v7_pf2_tsigmoid(score[s]);\n  float key[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) key[s] = biased[s] + score[s];\n  // stable odd-even transposition sort of the lane\'s 8 slots (descending key, equal keys keep their slot = id order)\n#pragma unroll\n  for (int r = 0; r < 8; ++r) {\n#pragma unroll\n    for (int i = r % 2; i + 1 < 8; i += 2) {\n      const bool swap = key[i + 1] > key[i];\n      const float k0 = swap ? key[i + 1] : key[i];\n      const float k1 = swap ? key[i] : key[i + 1];\n      const int e0 = swap ? expert[i + 1] : expert[i];\n      const int e1 = swap ? expert[i] : expert[i + 1];\n      const float s0 = swap ? score[i + 1] : score[i];\n      const float s1 = swap ? score[i] : score[i + 1];\n      key[i] = k0; key[i + 1] = k1;\n      expert[i] = e0; expert[i + 1] = e1;\n      score[i] = s0; score[i + 1] = s1;\n    }\n  }\n  float score_sum = 0.f;\n  int out_id = 0;\n  float out_score = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const float round_max = pft508_v7_pf2_wmax(key[0]);\n    const bool is_head = key[0] == round_max;\n    unsigned owners = 0;\n#pragma unroll\n    for (int g = 1; g >= 0; --g) {\n      const unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / 128 == g);\n      owners = (m != 0u) ? m : owners;\n    }\n    const int owner = __ffs(owners) - 1;\n    const int winner = __shfl_sync(0xffffffffu, expert[0], owner);\n    const float selected = __shfl_sync(0xffffffffu, score[0], owner);\n    const bool pop = expert[0] == winner;\n#pragma unroll\n    for (int s = 0; s + 1 < 8; ++s) {\n      if (s + k <= 6) {\n        key[s] = pop ? key[s + 1] : key[s];\n        expert[s] = pop ? expert[s + 1] : expert[s];\n        score[s] = pop ? score[s + 1] : score[s];\n      }\n    }\n    score_sum += selected;\n    if (lane == k) {\n      out_id = winner;\n      out_score = selected;\n    }\n  }\n  score_sum += eps;\n  const float inv = pft508_v7_pf2_divf(1.0f, score_sum);\n  if (lane < 8) {\n    idout[token * 8 + lane] = out_id;\n    lidout[token * 8 + lane] = (out_id - ls) & 255;\n    wout[token * 8 + lane] = out_score * inv;\n  }\n  griddep_launch();\n}\n}  // namespace pft508_v7_pf2\n\n// ------------------------------------------------------------------------------------------------ host\n#ifndef PF2_KERNELS_ONLY\nstatic PFN_cuTensorMapEncodeTiled_v12000 pft508_v7_pf2_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    void* ptr = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q));\n    TORCH_CHECK(ptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);\n  }\n  return fn;\n}\n\nstatic void pft508_v7_pf2_map(CUtensorMap* m, void* base, int64_t rows, int box_rows) {\n  const cuuint64_t dims[2] = {(cuuint64_t)pft508_v7_pf2::KDIM, (cuuint64_t)rows};\n  const cuuint64_t strides[1] = {(cuuint64_t)pft508_v7_pf2::KDIM * 2};\n  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};\n  const cuuint32_t estr[2] = {1, 1};\n  CUresult r = pft508_v7_pf2_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, estr,\n                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,\n                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);\n}\n\nstatic cudaLaunchConfig_t pdl_cfg(dim3 grid, dim3 block, size_t smem, cudaLaunchAttribute* la, bool pdl) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = grid;\n  cfg.blockDim = block;\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  la[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = la;\n  cfg.numAttrs = pdl ? 1 : 0;\n  return cfg;\n}\n\nstatic pft508_v7_pf2::CostM pft508_v7_pf2_cost(torch::Tensor cm) {\n  TORCH_CHECK(!cm.is_cuda() && cm.scalar_type() == torch::kFloat32 && cm.numel() == 6, "cost model: 6 host floats");\n  pft508_v7_pf2::CostM c;\n  memcpy(&c, cm.data_ptr<float>(), sizeof(c));\n  return c;\n}\n\nvoid route(torch::Tensor ids, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, torch::Tensor dn, int64_t grid, torch::Tensor cm,\n           int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3(1), dim3(1024), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_route, (const int*)ids.data_ptr<int>(), (int)ids.numel(), ws.data_ptr<int>(),\n                                    rt.data_ptr<int>(), sr.data_ptr<int>(), dn.data_ptr<int>(), (int)grid, pft508_v7_pf2_cost(cm)));\n}\n\nvoid gather(torch::Tensor x, torch::Tensor ws, torch::Tensor rt, torch::Tensor xs, int64_t grid, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)grid), dim3(256), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gather, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n                                    (const int*)ws.data_ptr<int>(), (const int*)rt.data_ptr<int>(),\n                                    reinterpret_cast<__nv_bfloat16*>(xs.data_ptr())));\n}\n\nvoid gemm(int64_t mode, torch::Tensor wp, torch::Tensor gsc, torch::Tensor b, torch::Tensor out, torch::Tensor ws, int64_t nwt,\n          int64_t ctr, int64_t grid, int64_t pdl, torch::Tensor trace, int64_t var, torch::Tensor ssp, torch::Tensor pw1,\n          int64_t small_mma) {\n  TORCH_CHECK(b.size(1) == pft508_v7_pf2::KDIM && b.scalar_type() == torch::kBFloat16, "B operand");\n  static bool attr = false;\n  if (!attr) {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<1, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<1, 2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 3, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<1, 3, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n#ifdef PF2_DIAG\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n#endif\n    attr = true;\n  }\n  pft508_v7_pf2::GP p;\n  p.w = wp.data_ptr<uint8_t>();\n  p.gsc = gsc.data_ptr<float>();\n  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n  p.ws = ws.data_ptr<int>();\n  p.nwt = (int)nwt;\n  p.ctr = (int)ctr;\n  p.trace = trace.numel() ? reinterpret_cast<long long*>(trace.data_ptr<int64_t>()) : nullptr;\n  p.ssp = ssp.numel() ? ssp.data_ptr<float>() : nullptr;\n  p.small_mma = small_mma;\n  p.pw1 = pw1.numel() ? pw1.data_ptr<float>() : nullptr;\n  pft508_v7_pf2::Maps tm;\n  for (int i = 0; i < 8; ++i) pft508_v7_pf2_map(&tm.m[i], b.data_ptr(), b.size(0), 32 * (i + 1));\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), pft508_v7_pf2::SMEM, la, pdl != 0);\n  cudaLaunchAttribute la2[1];\n  auto cfg2 = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), pft508_v7_pf2::SMEM, la2, true);  // TS 2 always rides behind TS 1\n#ifdef PF2_DIAG\n  if (var == 1) {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 1>, p, tm));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 1>, p, tm));\n    return;\n  }\n  if (var == 3) {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 3>, p, tm));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 3>, p, tm));\n    return;\n  }\n#endif\n  TORCH_CHECK(var == 0, "variant not built");\n  cudaLaunchAttribute la3[1];\n  auto cfg3 = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), pft508_v7_pf2::SMEM, la3, true);\n  if (mode == 0) {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 0>, p, tm));\n    if (PF2_TS3) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg3, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 3, 0>, p, tm));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 0>, p, tm));\n  } else {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gemm<1, 1, 0>, p, tm));\n    if (PF2_TS3) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg3, pft508_v7_pf2::pft508_v7_pf2_gemm<1, 3, 0>, p, tm));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_gemm<1, 2, 0>, p, tm));\n  }\n}\n\nvoid post(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)out.size(0)), dim3(512), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_post, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),\n                                    (const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),\n                                    (const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),\n                                    (float)eps));\n}\n\nvoid post2(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  const int T = (int)out.size(0);\n  auto cfg = pdl_cfg(dim3((unsigned)((T + 7) / 8)), dim3(256), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_post2, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),\n                                    (const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),\n                                    (const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),\n                                    (float)eps, T));\n}\n\nvoid post3(torch::Tensor y, torch::Tensor ssp, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps,\n           int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)out.size(0)), dim3(512), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_post3, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),\n                                    (const float*)ssp.data_ptr<float>(), (const int*)sr.data_ptr<int>(),\n                                    (const float*)tw.data_ptr<float>(), (const float*)pw1.data_ptr<float>(),\n                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));\n}\n\nvoid gather_norm(torch::Tensor x, torch::Tensor wn, torch::Tensor sr, torch::Tensor xs, double eps, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  const int T = (int)x.size(0);\n  auto cfg = pdl_cfg(dim3((unsigned)((T + 7) / 8)), dim3(256), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gather_norm, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n                                    reinterpret_cast<const __nv_bfloat16*>(wn.data_ptr()), (const int*)sr.data_ptr<int>(),\n                                    reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), (float)eps, T));\n}\n\nvoid route_logits(torch::Tensor lg, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout, torch::Tensor lidout, torch::Tensor lstart,\n                  double mult, double eps, int64_t c0, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  const int T = (int)lg.size(0);\n  TORCH_CHECK(lg.scalar_type() == torch::kFloat32 && (lg.size(1) == 4608 || lg.size(1) == 512) && lg.is_contiguous(), "route_logits: o32 [T, 4608] fp32");\n  auto cfg = pdl_cfg(dim3((unsigned)((T + 3) / 4)), dim3(128), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_route_logits, (const float*)lg.data_ptr<float>(), (int)lg.size(1), (int)c0,\n                                    (const float*)bias.data_ptr<float>(), wout.data_ptr<float>(), idout.data_ptr<int>(), lidout.data_ptr<int>(),\n                                    (const int*)lstart.data_ptr<int>(), (float)mult, (float)eps, T));\n}\n\nvoid route_logits_p(torch::Tensor lg, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout, torch::Tensor lidout, torch::Tensor lstart,\n                    double mult, double eps, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  TORCH_CHECK(lg.scalar_type() == torch::kFloat32 && lg.dim() == 3 && lg.size(2) == 512 && lg.is_contiguous(), "route_logits_p: parts [NP, T, 512] fp32");\n  const int NP = (int)lg.size(0), T = (int)lg.size(1);\n  const long pstride = (long)T * 512;\n  auto cfg = pdl_cfg(dim3((unsigned)((T + 3) / 4)), dim3(128), 0, la, pdl != 0);\n#define PF2_RLP(N)                                                                                                                                       \\\n  if (NP == N) {                                                                                                                                         \\\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_route_logits_p<N>, (const float*)lg.data_ptr<float>(), pstride, 512, 0,                             \\\n                                      (const float*)bias.data_ptr<float>(), wout.data_ptr<float>(), idout.data_ptr<int>(), lidout.data_ptr<int>(),      \\\n                                      (const int*)lstart.data_ptr<int>(), (float)mult, (float)eps, T));                                                  \\\n    return;                                                                                                                                              \\\n  }\n  PF2_RLP(2) PF2_RLP(4) PF2_RLP(8)\n#undef PF2_RLP\n  TORCH_CHECK(false, "route_logits_p: NP must be 2, 4 or 8");\n}\n\nvoid route_mc(torch::Tensor ids, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, torch::Tensor dn, torch::Tensor scratch,\n              int64_t nctas, int64_t grid, torch::Tensor cm, int64_t pdl) {\n  const int n = (int)ids.numel();\n  const int C = (int)nctas;\n  const int per_cta = (((n + C - 1) / C) + 1023) / 1024 * 1024;\n  TORCH_CHECK(scratch.numel() >= (int64_t)C * (1024 + 32), "route scratch");\n  int* cw_g = scratch.data_ptr<int>();\n  int* ct_g = cw_g + (size_t)C * 1024;\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)C), dim3(1024), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_route_count, (const int*)ids.data_ptr<int>(), n, per_cta, cw_g, ct_g));\n  cudaLaunchAttribute la2[1];\n  auto cfg2 = pdl_cfg(dim3((unsigned)C), dim3(1024), 0, la2, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_route_scatter, (const int*)ids.data_ptr<int>(), n, per_cta,\n                                    (const int*)cw_g, (const int*)ct_g, ws.data_ptr<int>(), rt.data_ptr<int>(), sr.data_ptr<int>(),\n                                    dn.data_ptr<int>(), (int)grid, pft508_v7_pf2_cost(cm)));\n}\n\nvoid fgemm(torch::Tensor w13p, torch::Tensor w2p, torch::Tensor g13, torch::Tensor g2, torch::Tensor xs, torch::Tensor inter,\n           torch::Tensor y, torch::Tensor ws, torch::Tensor dn, int64_t grid, int64_t pdl, int64_t small_mma, torch::Tensor trace,\n           int64_t order, int64_t which, int64_t sp, torch::Tensor scr) {\n  TORCH_CHECK(!sp || (order == 0 && small_mma && scr.scalar_type() == torch::kFloat32 && scr.numel() >= 3 * 16 * pft508_v7_pf2::KDIM + 12), "PFT-068b split");\n  TORCH_CHECK(xs.size(1) == pft508_v7_pf2::KDIM && inter.size(1) == pft508_v7_pf2::KDIM && xs.scalar_type() == torch::kBFloat16 &&\n              inter.scalar_type() == torch::kBFloat16, "B operands");\n  static bool attr = false;\n  if (!attr) {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_fgemm<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::Lay<1>::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_fgemm<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::Lay<2>::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_fgemm<2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::Lay<2>::SMEM));\n    attr = true;\n  }\n  pft508_v7_pf2::FP p;\n  p.w13 = w13p.data_ptr<uint8_t>();\n  p.w2 = w2p.data_ptr<uint8_t>();\n  p.g13 = g13.data_ptr<float>();\n  p.g2 = g2.data_ptr<float>();\n  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());\n  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());\n  p.ws = ws.data_ptr<int>();\n  p.dn = dn.data_ptr<int>();\n  p.small_mma = (int)small_mma;\n  p.order = (int)order;\n  p.trace = trace.numel() ? reinterpret_cast<long long*>(trace.data_ptr<int64_t>()) : nullptr;\n  p.scr = sp ? scr.data_ptr<float>() : nullptr;\n  pft508_v7_pf2::FMaps tm;\n  for (int i = 0; i < 8; ++i) {\n    pft508_v7_pf2_map(&tm.x[i], xs.data_ptr(), xs.size(0), 32 * (i + 1));\n    pft508_v7_pf2_map(&tm.h[i], inter.data_ptr(), inter.size(0), 32 * (i + 1));\n  }\n  for (int i = 0; i < 8; ++i) pft508_v7_pf2_map(&tm.y[i], y.data_ptr(), y.size(0), 32 * (i + 1));\n  pft508_v7_pf2::FMaps tm2 = tm;\n#if R4_SMLEAN == 1\n  pft508_v7_pf2_map(&tm2.x[6], xs.data_ptr(), xs.size(0), 8);\n  pft508_v7_pf2_map(&tm2.h[6], inter.data_ptr(), inter.size(0), 8);\n  pft508_v7_pf2_map(&tm2.x[4], xs.data_ptr(), xs.size(0), 16);\n  pft508_v7_pf2_map(&tm2.h[4], inter.data_ptr(), inter.size(0), 16);\n#elif R4_SMLEAN == 2\n  pft508_v7_pf2_map(&tm2.x[4], xs.data_ptr(), xs.size(0), 16);\n  pft508_v7_pf2_map(&tm2.h[4], inter.data_ptr(), inter.size(0), 16);\n#endif\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), order == 0 ? pft508_v7_pf2::Lay<1>::SMEM : pft508_v7_pf2::Lay<2>::SMEM, la, pdl != 0);\n  cudaLaunchAttribute la2[1];\n  auto cfg2 = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), order == 0 ? pft508_v7_pf2::Lay<2>::SMEM : pft508_v7_pf2::Lay<1>::SMEM, la2, true);\n  if (order == 0) {\n    if (which != 2) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_fgemm<1>, p, tm));\n    auto k2s = pft508_v7_pf2::pft508_v7_pf2_fgemm<2, 1>;  // PFT-068b: the split instance (T < PF33_EC_MIN_T only)\n    if (which != 1) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, sp ? k2s : pft508_v7_pf2::pft508_v7_pf2_fgemm<2>, p, tm2));\n  } else {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_fgemm<2>, p, tm2));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_fgemm<1>, p, tm));\n  }\n}\n\nstd::vector<int64_t> info() {\n  std::vector<int64_t> r;\n  cudaFuncAttributes fa;\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 0>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 0>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  r.push_back(pft508_v7_pf2::Lay<1>::SMEM);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_fgemm<1>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_fgemm<2>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_fgemm<2, 1>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  return r;\n}\n#else\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<1, 1, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<1, 2, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<0, 3, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<1, 3, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_fgemm<1>(const __grid_constant__ pft508_v7_pf2::FP, const __grid_constant__ pft508_v7_pf2::FMaps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_fgemm<2>(const __grid_constant__ pft508_v7_pf2::FP, const __grid_constant__ pft508_v7_pf2::FMaps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_fgemm<2, 1>(const __grid_constant__ pft508_v7_pf2::FP, const __grid_constant__ pft508_v7_pf2::FMaps);\n#endif\n'
_pf442_small_CUDA_SRC = '// PFT-078 v5: PFT-068b v3 + fs (independent split-table loads; lab/micro/pft078_arms.py p68_fs)\n// PFT-053 (lab/micro/pft053_patch.py): R4_SMLEAN=1 R4_A1M=1 R4_SHFL4=1 PFT53_E3_33=0 PFT53_E3W=0 PFT53_EXIT2=0 PFT53_HSLEEP=0 PFT53_ORA=0 PFT53_CLSMASK=0\n#define R4_SMLEAN 1\n#define PF68_R8Q 4  // PFT-068b: K-pieces per split W2 tile\n#define R4_A1M 1\n#define R4_SHFL4 1\n#define PFT53_E3_33 0\n#define PFT53_E3W 0\n#define PFT53_EXIT2 0\n#define PFT53_HSLEEP 0\n#define PFT53_ORA 0\n#define PFT53_CLSMASK 0\n#ifndef R4_HOT1X\n#define R4_HOT1X 0\n#endif\n#ifndef R4_SHFL4\n#define R4_SHFL4 0\n#endif\n#ifndef R4_SMLEAN\n#define R4_SMLEAN 0\n#endif\n#ifndef R4_NS2\n#define R4_NS2 4\n#endif\n#ifndef R4_A1M\n#define R4_A1M 0\n#endif\n// PFT-017 levers (pft017_patch.py): S1 = s1_ts1_hwe, E3 = e3_strict, Z1 = 256-aligned bases at 2048 <= T <= 4096\n#define PFT17_S1 1\n#define PFT17_E3 1\n#define PFT17_Z1 1\n\n#ifndef PF2_KERNELS_ONLY\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#endif\n#include <cuda.h>\n#include <cudaTypedefs.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <stdio.h>\n#include <string.h>\n\n#define DEV __device__ __forceinline__\n\nnamespace pft508_v7_pf2 {\nconstexpr int KDIM = 4096, KS = 64, NKS = KDIM / KS;\nconstexpr int WCODE = 4096, WSC = 512, WST = WCODE + WSC;   // one 128-row block\'s 64-k stage\nconstexpr int WST2 = 2 * WST;                               // a 256-row tile\'s 64-k stage = the packed layout\'s stage stride\nconstexpr int WSLOT = 2 * WST2;                             // weight slot: a 256-row tile\'s 128-k stage (two 64-k stages)\nconstexpr int XST = 256 * KS * 2;                           // activation slot: 32 KB (N <= 256 rows x 64 k, or N <= 128 x 128 k)\nconstexpr int NTHR = 384;\n#ifndef PF2_NS\n#define PF2_NS 4\n#endif\nconstexpr int NS = PF2_NS;\nconstexpr int OFF_X = 0;\nconstexpr int OFF_W = NS * XST;\nconstexpr int OFF_STG = OFF_W + NS * WSLOT;\nconstexpr int OFF_TQ = OFF_STG + 8 * 512;\nconstexpr int OFF_BAR = OFF_TQ + 2 * 16;              // full[NS], empty[NS], tfull[2], tempty[2]\nconstexpr int SMEM = OFF_BAR + (2 * NS + 4) * 8 + 1024;\nconstexpr int W_CNT = 0, W_OFF = 32, W_NCH = 65, W_CTR13 = 66, W_CTR2 = 67, W_R = 68, W_NBIG = 69, W_CTR13B = 70, W_CTR2B = 71,\n              W_CTR13C = 72, W_CTR2C = 73, W_NMID = 74, W_ACT2 = 75, W_NHI = 76, W_CH = 128;\n// size classes of a route chunk: N = 32 (c + 1) (wgmma width = TMA box rows); classes 0-2 (N <= 96) run 256-row tiles with two\n// accumulator chains (MB 2; <= 16 routes on mma.sync), classes 3 / 5 / 7 (N 128 / 192 / 256) 128-row tiles with one chain (MB 1).\n// Three tile-set kernels (ptxas keeps a function\'s wgmmas pipelined only for some width sets: measured by SASS census, e.g. MB1\n// {128, 192, 256} yes, 4 MB1 widths no, MB2 {32, 64} / {32, 96} / {96} yes, {64, 96} no): TS 1 = MB1 {128, 192, 256}, TS 3 = MB2 {96},\n// TS 2 = MB2 {32, 64} + the mma.sync path; chunk list order: TS 1\'s chunks [0, nbig), TS 3\'s [nbig, nmid), TS 2\'s [nmid, nch)\nDEV int cls_n(int c) { return 32 * (c + 1); }  // class c: N = 32 (c + 1), c = 0 .. 7\n// the class of a remainder of r routes: the smallest compiled width holding it (32 / 64 / 96 two-chain, 128 / 192 / 256 one-chain)\n#ifndef PF2_TS3\n#define PF2_TS3 0  // the TS 3 kernel (two-chain N 96) between TS 1 and TS 2: measured SLOWER at T 753 (PDL launch order: TS 2 waits for every\n                   // TS 3 CTA to start, i.e. for TS 1\'s tail) -> off: 65-96 routes run on TS 1\'s N 128\n#endif\nDEV int cls_of(int r) {\n  return r <= 0 ? -1 : r <= 32 ? 0 : r <= 64 ? 1 : (r <= 96) ? 2 : r <= 128 ? 3 : r <= 192 ? 5 : 7;\n}\n// classes <= PF2_TWO_MAX run 256-row tiles (MB 2: N 32 / 64), the others 128-row tiles (MB 1: N 128 / 192 / 256). The two tile sets\n// are separate kernels: ptxas serializes every wgmma of a function that holds both (and the two-chain N = 128 path), measured by SASS.\n#define PF2_TWO_MAX 1\n#ifndef PFT17_S1\n#define PFT17_S1 0\n#endif\n#ifndef PFT17_E3\n#define PFT17_E3 0\n#endif\n#ifndef PFT17_Z1\n#define PFT17_Z1 0\n#endif\n#define PFT17_Z1_LO 16384  // PFT-017 Z1: pairs (T x 8) from which / up to which expert bases are 256-aligned\n#define PFT17_Z1_HI 32768\n// PFT-053 M3 (E3W): the promotions `resc` already decided stay; further candidates (nfull >= 1, a 1..64 remainder) are promoted\n// largest remainder first (ties: lower expert), as many as fit TS 1\'s current wave: t = TS 1 tiles (96 per class 5 / 7 chunk, 48 per\n// class 3 chunk, PFT-017 S1), slack = (grid - t % grid) % grid; k promotions add 48 k tiles and keep ceil(t / grid) iff 48 k <= slack.\n// lane = expert, whole warp; deterministic (counts only)\nDEV bool pft53_e3w(const bool resc, const int nfull, const int rem, const int totfull, const int grid, const int lane) {\n  const int c2 = cls_of(resc ? 64 + rem : rem);\n  const int nhi = totfull + __popc(__ballot_sync(0xffffffffu, c2 >= 5));\n  const int nlo = __popc(__ballot_sync(0xffffffffu, c2 > PF2_TWO_MAX && c2 < 5));\n  const int t = nhi * 96 + nlo * 48;\n  const int slack = ((grid - t % grid) % grid) / 48;\n  const bool cand = !resc && nfull >= 1 && rem >= 1 && rem <= 64;\n  int crank = 0;\n  for (int j = 0; j < 32; ++j) {\n    const int rj = __shfl_sync(0xffffffffu, rem, j);\n    const bool cj = __shfl_sync(0xffffffffu, (int)cand, j) != 0;\n    crank += cj && ((rj > rem) || (rj == rem && j < lane));\n  }\n  return resc || (cand && crank < slack);\n}\n// PF-005 (fused kernels, order 1): the static tile-cost model behind ws[W_ACT2]: us per tile of TS 1 by class (N 256 / 192 / 128) and of\n// TS 2 (class 0: <= 32 routes, class 1: 33-64), and a bias on TS 2\'s share (constants chosen offline, passed by value)\nstruct CostM {\n  float c7, c5, c3, cs0, cs1, bias;\n};\n// TS 2\'s share of the SMs (lane = expert; nfull full chunks, a remainder of class cls): fixed-order warp sums, deterministic\nDEV int act2_of(const int nfull, const int rem, const int cls, const int grid, const CostM& cm) {\n  float w1 = (float)nfull * 96.f * cm.c7, w2 = 0.f;\n  if (rem > 0) {\n    if (cls > PF2_TWO_MAX) w1 += 96.f * (cls == 7 ? cm.c7 : cls >= 5 ? cm.c5 : cm.c3);\n    else w2 = 48.f * (cls == 0 ? cm.cs0 : cm.cs1);\n  }\n#pragma unroll\n  for (int o = 16; o; o >>= 1) {\n    w1 += __shfl_xor_sync(0xffffffffu, w1, o);\n    w2 += __shfl_xor_sync(0xffffffffu, w2, o);\n  }\n  if (w2 <= 0.f) return 0;\n  if (w1 <= 0.f) return grid;\n  const int a = (int)((float)grid * w2 / (w1 + w2) * cm.bias + 0.5f);\n  return a < 1 ? 1 : a > grid - 1 ? grid - 1 : a;\n}\n\nstruct GP {\n  const uint8_t* w;      // packed weights [32][nwt / 2][NKS][2][WST]\n  const float* gsc;      // per expert: global scale x 128\n  __nv_bfloat16* out;    // mode 0: inter [Rmax, 4096]; mode 1: y [Rmax, 4096]\n  int* ws;\n  int nwt;               // 128-row blocks per expert: 64 (W13) / 32 (W2)\n  int ctr;\n  float* ssp;            // W2 (post v3): per route, per 16-column group: the FP32 sum of squares of bf16(y) * (1 + w); null: off\n  int small_mma;         // class 0 (<= 32 routes) tiles on mma.sync m16n8k16 (1) or on wgmma n32 (0)\n  const float* pw1;      // the post-expert norm\'s (1 + w), FP32 [4096]\n  long long* trace;      // lab-only (-DPF2_TRACE): per CTA, per tile (cls | n << 8 | e << 20, t0, t1, clocks)\n};\nstruct Maps {\n  CUtensorMap m[8];      // B operand boxes {64 k, 32 (c + 1) rows}\n};\n\nDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nDEV void mbar_init(uint32_t bar, int cnt) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(bar), "r"(cnt) : "memory");\n}\n#ifdef PF30_WATCHDOG\n// PF-030, LAB BUILDS ONLY (-DPF30_WATCHDOG; never in a submission): every mbarrier wait and the W2 producer\'s dn spin are bounded by an\n// ITERATION COUNT (no clock read) and report + trap instead of hanging (r44\'s first HWE call hung ~15 GPU-min on an 8-arrival barrier)\n#ifndef PF30_WD_SPINS\n#define PF30_WD_SPINS (1u << 22)\n#endif\n__device__ __noinline__ void pf30_wd_fail(const char* what, uint32_t a, uint32_t b) {\n  printf("PF30 WATCHDOG %s: block %d thread %d (%u, %u)\\n", what, (int)blockIdx.x, (int)threadIdx.x, a, b);\n  __trap();\n}\n#endif\nDEV void mbar_wait(uint32_t bar, uint32_t ph) {\n#ifdef PF30_WATCHDOG\n  for (uint32_t i = 0;; ++i) {\n    uint32_t ok;\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n                 : "=r"(ok) : "r"(bar), "r"(ph) : "memory");\n    if (ok) return;\n    if (i >= PF30_WD_SPINS) pf30_wd_fail("mbar_wait", bar, ph);\n  }\n#else\n  asm volatile("{\\n .reg .pred p;\\n LAB_WAIT:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra LAB_WAIT;\\n}\\n"\n               ::"r"(bar), "r"(ph) : "memory");\n#endif\n}\nDEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(bar) : "memory"); }\nDEV void mbar_expect_tx(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"(tx) : "memory");\n}\nDEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\nDEV void tma2d(uint32_t dst, const CUtensorMap* map, uint32_t bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\\n"\n               ::"r"(dst), "l"(map), "r"(bar), "r"(c0), "r"(c1) : "memory");\n}\n// PF-008 PDL rule: a kernel launched with the programmatic-serialization attribute must read what its PDL predecessor wrote through PLAIN\n// pointers. A `const T* __restrict__` parameter compiles to ld.global.nc (SASS LDG.E.CONSTANT), which ptxas may schedule ABOVE\n// griddepcontrol.wait (it then reads the previous call\'s values); a plain LDG.E stays below it. __restrict__ stays on true constants\n// (weights written in prepare()) and on pure outputs.\nDEV void griddep_wait() { asm volatile("griddepcontrol.wait;\\n" ::: "memory"); }\nDEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory"); }\nDEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\nDEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int K> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(K) : "memory"); }\ntemplate <int R> DEV void reg_inc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(R)); }\ntemplate <int R> DEV void reg_dec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" ::"n"(R)); }\nDEV uint64_t desc_sw128(uint32_t saddr) {\n  return (uint64_t)((saddr & 0x3FFFF) >> 4) | ((uint64_t)1 << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);\n}\ntemplate <int N> DEV void wgmma_rs(float (&d)[N / 2], const uint32_t (&a)[4], uint64_t b);\n@@WGMMA@@\ntemplate <int NR> DEV void fence_acc(float (&a)[NR]) {\n#pragma unroll\n  for (int i = 0; i < NR; ++i) asm volatile("" : "+f"(a[i])::"memory");\n}\nDEV void stsm_x4_t(uint32_t a, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\\n"\n               ::"r"(a), "r"(v0), "r"(v1), "r"(v2), "r"(v3) : "memory");\n}\nDEV void stsm_x2_t(uint32_t a, uint32_t v0, uint32_t v1) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x2.trans.shared.b16 [%0], {%1,%2};\\n"\n               ::"r"(a), "r"(v0), "r"(v1) : "memory");\n}\nDEV void stsm_x1_t(uint32_t a, uint32_t v0) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x1.trans.shared.b16 [%0], {%1};\\n"\n               ::"r"(a), "r"(v0) : "memory");\n}\nDEV void mma16816(float* d, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {\n  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\\n"\n      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])\n      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));\n}\nDEV void ldsm_x4(uint32_t (&r)[4], uint32_t a) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"\n               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));\n}\nDEV void ldsm_x2(uint32_t& r0, uint32_t& r1, uint32_t a) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\\n" : "=r"(r0), "=r"(r1) : "r"(a));\n}\nDEV uint4 lds128(uint32_t a) {\n  uint4 v;\n  asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\\n" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a) : "memory");\n  return v;\n}\nDEV uint2 lds64(uint32_t a) {\n  uint2 v;\n  asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];\\n" : "=r"(v.x), "=r"(v.y) : "r"(a) : "memory");\n  return v;\n}\nDEV uint32_t lds32(uint32_t a) {\n  uint32_t v;\n  asm volatile("ld.shared.u32 %0, [%1];\\n" : "=r"(v) : "r"(a) : "memory");\n  return v;\n}\nDEV void sts128(uint32_t a, int4 v) {\n  asm volatile("st.shared.v4.s32 [%0], {%1,%2,%3,%4};\\n" ::"r"(a), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n}\nDEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t sel) {\n  uint32_t d;\n  asm("prmt.b32 %0, %1, %2, %3;\\n" : "=r"(d) : "r"(a), "r"(b), "r"(sel));\n  return d;\n}\nDEV uint32_t bfmul(uint32_t a, __nv_bfloat162 b) {\n  __nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), b);\n  return *reinterpret_cast<uint32_t*>(&r);\n}\nDEV uint32_t pack2(float lo, float hi) {\n  __nv_bfloat162 r = __floats2bfloat162_rn(lo, hi);\n  return *reinterpret_cast<uint32_t*>(&r);\n}\nDEV float silu(float x) { return __fdividef(x, 1.f + __expf(-x)); }\n\n// the moe_v15 lane\'s exact decode (MOE-004\'s 9-op word layout): bf16 e2m1 x 2^-126 times the E4M3 scale as bf16 x 2^119\n#if R4_A1M\n__device__ uint32_t g_pf2_mul16 = 16u;\n#if R4_A1M\nDEV void decode_a1(uint32_t q, uint32_t S, uint32_t (&a)[4], uint32_t m_a1) {\n  const uint32_t r0 = q & 0x81C081C0u;\n  const uint32_t r1 = ((q & 0x001B001Bu) * m_a1) & 0x81C081C0u;\n  const uint32_t r2 = __funnelshift_r(q, q, 3) & 0x81C081C0u;\n  const uint32_t r3 = __funnelshift_r(q, q, 6) & 0x81C081C0u;\n  const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&S);\n  const __nv_bfloat162 slo = __low2bfloat162(s2), shi = __high2bfloat162(s2);\n  a[0] = bfmul(r0, slo);\n  a[1] = bfmul(r1, shi);\n  a[2] = bfmul(r2, slo);\n  a[3] = bfmul(r3, shi);\n}\n#endif\nDEV void decode(uint32_t q, uint32_t S, uint32_t (&a)[4]) {\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  decode_a1(q, S, a, m16 * 0x108u + 4u);\n}\n#else\nDEV void decode(uint32_t q, uint32_t S, uint32_t (&a)[4]) {\n  const uint32_t r0 = q & 0x81C081C0u;\n  const uint32_t r1 = __funnelshift_r(q, q, 6) & 0x81C081C0u;\n  const uint32_t r2 = (q << 4) & 0x81C081C0u;\n  const uint32_t r3 = ((q << 6) & 0x80C080C0u) | ((q >> 2) & 0x01000100u);\n  const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&S);\n  const __nv_bfloat162 slo = __low2bfloat162(s2), shi = __high2bfloat162(s2);\n  a[0] = bfmul(r0, slo);\n  a[1] = bfmul(r1, shi);\n  a[2] = bfmul(r2, slo);\n  a[3] = bfmul(r3, shi);\n}\n__device__ uint32_t g_pf2_mul16 = 16u;\n#endif\nDEV uint32_t scale_bits(uint32_t sw4, int hh, uint32_t m16) {\n#ifdef PF2_GEN\n  const uint32_t b = (hh ? prmt(sw4, 0u, 0x4341u) : sw4) & 0x007F007Fu;\n  return bfmul(bfmul(b << 4, __floats2bfloat162_rn(0x1p127f, 0x1p127f)), __floats2bfloat162_rn(0x1p112f, 0x1p112f));\n#else\n  const uint32_t sbits = hh ? prmt(sw4, 0u, 0x4341u) : (sw4 & 0x00FF00FFu);\n  return sbits * m16 + 0x77807780u;\n#endif\n}\n#if R4_SHFL4\nDEV uint32_t scale_lane1(uint32_t saddr, uint32_t lane_off, uint32_t psel, uint32_t m16) {\n  const uint32_t sw4 = lds32(saddr + lane_off);\n#ifdef PF2_GEN\n  const uint32_t b = prmt(sw4, 0u, psel) & 0x007F007Fu;\n  return bfmul(bfmul(b << 4, __floats2bfloat162_rn(0x1p127f, 0x1p127f)), __floats2bfloat162_rn(0x1p112f, 0x1p112f));\n#else\n  return prmt(sw4, 0u, psel) * m16 + 0x77807780u;\n#endif\n}\nDEV void fdec4_shfl(const uint4 cw, uint32_t saddr, uint32_t lane_off, uint32_t psel, uint32_t m16, uint32_t (&F)[4][4]) {\n  const uint32_t sm = scale_lane1(saddr, lane_off, psel, m16);\n  const uint32_t s0 = sm;\n  const uint32_t s1 = sm;\n  const uint32_t s2 = sm;\n  const uint32_t s3 = sm;\n#if R4_A1M\n  const uint32_t ma1 = m16 * 0x108u + 4u;\n  decode_a1(cw.x, s0, F[0], ma1);\n  decode_a1(cw.y, s1, F[1], ma1);\n  decode_a1(cw.z, s2, F[2], ma1);\n  decode_a1(cw.w, s3, F[3], ma1);\n#else\n  decode(cw.x, s0, F[0]);\n  decode(cw.y, s1, F[1]);\n  decode(cw.z, s2, F[2]);\n  decode(cw.w, s3, F[3]);\n#endif\n}\n#endif\n\n// ------------------------------------------------------------------------------------------------ grouped GEMM\n// tile t: the first nbig * nwt tiles are 128-row blocks of the chunks of class 3 / 4 (chunk t / nwt, block t % nwt), the rest 256-row\n// tiles (two blocks) of the class 0-2 chunks (chunk nbig + t\' / (nwt / 2), tile t\' % (nwt / 2)); chunks are in the route kernel\'s order\n// TS 1: the 128-row tiles of chunks [0, nbig) (tile t: chunk t / nwt, block t % nwt); TS 2: the 256-row tiles of chunks [nbig, nch)\ntemplate <int TS, int VAR>\nDEV void producer(const GP& p, const Maps& tm, uint8_t* smem, const int nch, const int nbig) {\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NS * 8, TFULL = EMPTY + NS * 8, TEMPTY = TFULL + 16;\n  const int nwt = p.nwt, nwt2 = nwt >> 1;\n  const int nmid = p.ws[W_NMID];\n  const int per = TS == 1 ? nwt : nwt2;\n  const int c0 = TS == 1 ? 0 : TS == 3 ? nbig : nmid;\n  const int ntiles = (TS == 1 ? nbig : TS == 3 ? nmid - nbig : nch - nmid) * per;\n  const int ctr = TS == 1 ? p.ctr : TS == 3 ? p.ctr + 6 : p.ctr + 4;\n  const int4* chl = reinterpret_cast<const int4*>(p.ws + W_CH);\n  uint32_t s = 0, tq = 0;\n  int t = atomicAdd(p.ws + ctr, 1);\n  while (true) {\n    const bool done = t >= ntiles;\n    int4 ch = make_int4(-1, 0, 0, 0), ent = make_int4(-1, 0, 0, 0);\n    int wt = 0;\n    if (!done) {\n      const int ci = t / per;\n      ch = __ldcg(chl + c0 + ci);\n      wt = t - ci * per;\n      ent = make_int4(ch.x, wt, ch.y, ch.z | (ch.w << 16));\n    }\n    const uint32_t qs = tq & 1;\n    if (tq >= 2) mbar_wait(TEMPTY + qs * 8, ((tq >> 1) - 1) & 1);\n    sts128(sb + OFF_TQ + qs * 16, ent);\n    mbar_arrive(TFULL + qs * 8);\n    ++tq;\n    if (done) break;\n    const int cls = ch.w;\n    // class 0-2 (256-row tiles): 128-k stages (32 per tile): 18 KB of weights + two {64 k, N} boxes; class 3-4 (128-row tiles):\n    // 64-k stages (64 per tile): 4.5 KB + one box\n    const bool two = cls <= PF2_TWO_MAX;\n    const int nst = two ? NKS / 2 : NKS;\n    const CUtensorMap* map = &tm.m[cls];\n    const uint32_t box = (uint32_t)cls_n(cls) * 128u;\n    const uint32_t wbytes = two ? WSLOT : WST;\n    const uint32_t xbytes = two ? 2 * box : box;\n    const size_t wstep = two ? WSLOT : WST2;\n    const uint8_t* wsrc = two ? p.w + (size_t)(ch.x * nwt2 + wt) * NKS * WST2\n                              : p.w + (size_t)(ch.x * nwt2 + (wt >> 1)) * NKS * WST2 + (wt & 1) * WST;\n    int tn = 0;\n    for (int ks = 0; ks < nst; ++ks, ++s) {\n      if (ks == nst - 8) tn = atomicAdd(p.ws + ctr, 1);  // the next tile, drawn early: its round trip hides behind 8 stages\n      const int slot = (int)(s % NS);\n      if (s >= (uint32_t)NS) mbar_wait(EMPTY + slot * 8, ((s / NS) - 1) & 1);\n      if (VAR == 3) {\n        mbar_arrive(FULL + slot * 8);\n      } else {\n        mbar_expect_tx(FULL + slot * 8, wbytes + xbytes);\n        bulk_g2s(sb + OFF_W + slot * WSLOT, wsrc + (size_t)ks * wstep, wbytes, FULL + slot * 8);\n        if (two) {\n          tma2d(sb + OFF_X + slot * XST, map, FULL + slot * 8, ks * 2 * KS, ch.y);\n          tma2d(sb + OFF_X + slot * XST + box, map, FULL + slot * 8, ks * 2 * KS + KS, ch.y);\n        } else {\n          tma2d(sb + OFF_X + slot * XST, map, FULL + slot * 8, ks * KS, ch.y);\n        }\n      }\n    }\n    t = tn;\n  }\n}\n\n// the epilogue of one 128-row block (block index wb of the expert\'s packed rows) from its accumulators\ntemplate <int MODE, int N>\nDEV void epilogue(const GP& p, const float (&acc)[N / 2], const uint32_t stg, const int wb, const int rbase, const int n,\n                  const float gs, const int w, const int lane) {\n  if (MODE == 0) {\n    // acc[4i + 0/1] = gate row g (inter col j0 + g), routes 8i + 2c (+1); acc[4i + 2/3] = the up row (g + 8)\n    const int j0 = wb * 64 + w * 8;\n#pragma unroll\n    for (int jp = 0; jp < N / 32; ++jp) {\n      uint32_t v[4];\n#pragma unroll\n      for (int u = 0; u < 4; ++u) {\n        const int i = jp * 4 + u;\n        const float g0 = acc[4 * i] * gs, g1 = acc[4 * i + 1] * gs;\n        const float u0 = acc[4 * i + 2] * gs, u1 = acc[4 * i + 3] * gs;\n        v[u] = pack2(silu(g0) * u0, silu(g1) * u1);\n      }\n      stsm_x4_t(stg + lane * 16, v[0], v[1], v[2], v[3]);\n      __syncwarp();\n      const int route = jp * 32 + lane;\n      if (route < n) {\n        const uint4 val = lds128(stg + lane * 16);\n        *reinterpret_cast<uint4*>(p.out + (size_t)(rbase + route) * KDIM + j0) = val;\n      }\n      __syncwarp();\n    }\n  } else {\n    // acc[4i + 0/1] = output col c0 + g, routes 8i + 2c (+1); acc[4i + 2/3] = col c0 + 8 + g\n    const int c0 = wb * 128 + w * 16;\n    const int mi = lane >> 3, rr = lane & 7;\n    const int rl = 8 * (mi >> 1) + rr, hf = mi & 1;\n    const uint32_t sta = stg + rl * 32 + ((hf ^ ((rl >> 2) & 1)) << 4);\n    const int ql = lane >> 1, qh = lane & 1;\n    const uint32_t lda = stg + ql * 32 + ((qh ^ ((ql >> 2) & 1)) << 4);\n#ifdef PF2_SSP\n    const int g = lane >> 2, c = lane & 3;\n    const bool want_ss = p.ssp != nullptr;\n    const float pwl = want_ss ? p.pw1[c0 + g] : 0.f, pwh = want_ss ? p.pw1[c0 + 8 + g] : 0.f;\n#endif\n#pragma unroll\n    for (int jp = 0; jp < N / 16; ++jp) {\n      const int i0 = 2 * jp, i1 = 2 * jp + 1;\n      const uint32_t v0 = pack2(acc[4 * i0] * gs, acc[4 * i0 + 1] * gs);\n      const uint32_t v1 = pack2(acc[4 * i0 + 2] * gs, acc[4 * i0 + 3] * gs);\n      const uint32_t v2 = pack2(acc[4 * i1] * gs, acc[4 * i1 + 1] * gs);\n      const uint32_t v3 = pack2(acc[4 * i1 + 2] * gs, acc[4 * i1 + 3] * gs);\n#ifdef PF2_SSP\n      if (want_ss) {\n        // routes 8 i + 2 c + e: cols c0 + g (v0 / v2) and c0 + 8 + g (v1 / v3), summed over the 8 lanes of each c (fixed tree)\n        const uint32_t lo[2] = {v0, v2}, hi[2] = {v1, v3};\n#pragma unroll\n        for (int ii = 0; ii < 2; ++ii)\n#pragma unroll\n          for (int e = 0; e < 2; ++e) {\n            const __nv_bfloat162 l2 = *reinterpret_cast<const __nv_bfloat162*>(&lo[ii]);\n            const __nv_bfloat162 h2 = *reinterpret_cast<const __nv_bfloat162*>(&hi[ii]);\n            const float a = (e ? __high2float(l2) : __low2float(l2)) * pwl;\n            const float b = (e ? __high2float(h2) : __low2float(h2)) * pwh;\n            float part = fmaf(a, a, b * b);\n            part += __shfl_xor_sync(0xffffffffu, part, 4);\n            part += __shfl_xor_sync(0xffffffffu, part, 8);\n            part += __shfl_xor_sync(0xffffffffu, part, 16);\n            const int route = 8 * (2 * jp + ii) + 2 * c + e;\n            if (g == 0 && route < n) p.ssp[(size_t)(rbase + route) * 256 + (c0 >> 4)] = part;\n          }\n      }\n#endif\n      stsm_x4_t(sta, v0, v1, v2, v3);\n      __syncwarp();\n      const int route = jp * 16 + ql;\n      if (route < n) {\n        const uint4 val = lds128(lda);\n        *reinterpret_cast<uint4*>(p.out + (size_t)(rbase + route) * KDIM + c0 + 8 * qh) = val;\n      }\n      __syncwarp();\n    }\n  }\n}\n\n// one tile: MB = 1 (128 rows, one accumulator chain) or 2 (256 rows: blocks 2 wt and 2 wt + 1, two chains, their wgmmas interleaved)\n#ifdef PF2_NOINLINE\n#define PF2_RT __device__ __noinline__\n#else\n#define PF2_RT DEV\n#endif\ntemplate <int MODE, int N, int MB, int VAR>\nPF2_RT void run_tile(const GP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, const uint32_t tqi) {\n  constexpr int NR = N / 2;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NS * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wofs = sb + OFF_W + w * 512 + lane * 16;\n  const uint32_t sofs = sb + OFF_W + WCODE + w * 64 + g * 8;\n  float acc0[NR], acc1[MB == 2 ? NR : 1];\n#pragma unroll\n  for (int i = 0; i < NR; ++i) acc0[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < (MB == 2 ? NR : 1); ++i) acc1[i] = 0.f;\n  int prev = -1;\n  uint32_t fa[MB][4][4], fb[MB][4][4];\n// one 64-k step: decode the warp\'s MB fragments x 4 k16 steps at weight byte offset WOFF of slot SLOT into F, then the 4 x MB wgmmas\n// on the activation box at XOFF (alternating the chains), commit\n#define PF2_SUB(F, SLOT, WOFF, XOFF)                                                                     \\\n  {                                                                                                      \\\n    _Pragma("unroll") for (int h = 0; h < MB; ++h) {                                                     \\\n      const uint4 cw = lds128(wofs + (SLOT) * WSLOT + (WOFF) + h * WST);                                 \\\n      const uint2 sw = lds64(sofs + (SLOT) * WSLOT + (WOFF) + h * WST);                                  \\\n      if (VAR == 1) {                                                                                    \\\n        _Pragma("unroll") for (int j = 0; j < 4; ++j) {                                                  \\\n          F[h][0][j] = cw.x; F[h][1][j] = cw.y; F[h][2][j] = cw.z; F[h][3][j] = cw.w ^ sw.x;             \\\n        }                                                                                                \\\n      } else {                                                                                           \\\n        decode(cw.x, scale_bits(sw.x, 0, m16), F[h][0]);                                                 \\\n        decode(cw.y, scale_bits(sw.x, 1, m16), F[h][1]);                                                 \\\n        decode(cw.z, scale_bits(sw.y, 0, m16), F[h][2]);                                                 \\\n        decode(cw.w, scale_bits(sw.y, 1, m16), F[h][3]);                                                 \\\n      }                                                                                                  \\\n    }                                                                                                    \\\n    wgmma_fence();                                                                                       \\\n    const uint64_t d = desc_sw128(sb + OFF_X + (SLOT) * XST + (XOFF));                                   \\\n    _Pragma("unroll") for (int st = 0; st < 4; ++st) {                                                   \\\n      wgmma_rs<N>(acc0, F[0][st], d + 2 * st);                                                           \\\n      if constexpr (MB == 2) wgmma_rs<N>(acc1, F[MB - 1][st], d + 2 * st);                               \\\n    }                                                                                                    \\\n    wgmma_commit();                                                                                      \\\n  }\n#define PF2_RELEASE_PREV()                                                                               \\\n  if (prev >= 0) {                                                                                       \\\n    __syncwarp();                                                                                        \\\n    if (lane == 0) mbar_arrive(EMPTY + prev * 8);                                                        \\\n  }\n  if constexpr (MB == 2) {\n    // 128-k stages: two 64-k steps per slot; the slot is released once its second step\'s group is done (the next stage\'s first wait)\n    for (int ks = 0; ks < NKS / 2; ++ks) {\n      const int slot = (int)(s % NS);\n      mbar_wait(FULL + slot * 8, (s / NS) & 1);\n      PF2_SUB(fa, slot, 0, 0)\n      wgmma_wait<1>();\n      PF2_RELEASE_PREV()\n      PF2_SUB(fb, slot, WST2, N * 128)\n      wgmma_wait<1>();\n      prev = slot;\n      ++s;\n    }\n  } else {\n    for (int ks = 0; ks < NKS; ks += 2) {\n      {\n        const int slot = (int)(s % NS);\n        mbar_wait(FULL + slot * 8, (s / NS) & 1);\n        PF2_SUB(fa, slot, 0, 0)\n        wgmma_wait<1>();\n        PF2_RELEASE_PREV()\n        prev = slot;\n        ++s;\n      }\n      {\n        const int slot = (int)(s % NS);\n        mbar_wait(FULL + slot * 8, (s / NS) & 1);\n        PF2_SUB(fb, slot, 0, 0)\n        wgmma_wait<1>();\n        PF2_RELEASE_PREV()\n        prev = slot;\n        ++s;\n      }\n    }\n  }\n#undef PF2_SUB\n#undef PF2_RELEASE_PREV\n  wgmma_wait<0>();\n  fence_acc(acc0);\n  if constexpr (MB == 2) fence_acc(acc1);\n  __syncwarp();\n  if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n  const int e = ent.x, wt = ent.y, rbase = ent.z, n = ent.w & 0xFFFF;\n  const float gs = __ldcg(p.gsc + e);\n  const uint32_t stg = sb + OFF_STG + w * 512;\n  if constexpr (MB == 2) {\n    epilogue<MODE, N>(p, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n    epilogue<MODE, N>(p, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n  } else {\n    epilogue<MODE, N>(p, acc0, stg, wt, rbase, n, gs, w, lane);\n  }\n}\n\n// a class 0 tile (<= 32 routes, 256 rows = blocks 2 wt and 2 wt + 1) on mma.sync m16n8k16: per k16 step the warp\'s two decoded\n// fragments (the same A registers the wgmma path builds) x NT n8 blocks, B fragments by ldmatrix from the SW128 box (row t\'s 16 B chunk\n// c at c ^ (t & 7)); every MMA is synchronous for the warp, so a slot is released right after its last ldmatrix. 128-k stages.\ntemplate <int MODE, int NT>\nPF2_RT void run_mma(const GP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, const uint32_t tqi) {\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + OFF_BAR, EMPTY = FULL + NS * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wofs = sb + OFF_W + w * 512 + lane * 16;\n  const uint32_t sofs = sb + OFF_W + WCODE + w * 64 + g * 8;\n  const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;\n  float acc0[16], acc1[16];\n#pragma unroll\n  for (int i = 0; i < 16; ++i) acc0[i] = acc1[i] = 0.f;\n  for (int ks = 0; ks < NKS / 2; ++ks) {\n    const int slot = (int)(s % NS);\n    mbar_wait(FULL + slot * 8, (s / NS) & 1);\n#pragma unroll\n    for (int j = 0; j < 2; ++j) {\n      const uint4 cw0 = lds128(wofs + slot * WSLOT + j * WST2);\n      const uint2 sw0 = lds64(sofs + slot * WSLOT + j * WST2);\n      const uint4 cw1 = lds128(wofs + slot * WSLOT + j * WST2 + WST);\n      const uint2 sw1 = lds64(sofs + slot * WSLOT + j * WST2 + WST);\n      const uint32_t xb = sb + OFF_X + slot * XST + j * (32 * 128);\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t f0[4], f1[4];\n        const uint32_t q0 = st == 0 ? cw0.x : st == 1 ? cw0.y : st == 2 ? cw0.z : cw0.w;\n        const uint32_t q1 = st == 0 ? cw1.x : st == 1 ? cw1.y : st == 2 ? cw1.z : cw1.w;\n        decode(q0, scale_bits(st < 2 ? sw0.x : sw0.y, st & 1, m16), f0);\n        decode(q1, scale_bits(st < 2 ? sw1.x : sw1.y, st & 1, m16), f1);\n        const uint32_t ch = (uint32_t)(((2 * st + lh) ^ lt) << 4);\n        if (NT == 1) {\n          uint32_t b0, b1;\n          ldsm_x2(b0, b1, xb + lt * 128 + ch);\n          mma16816(acc0, f0, b0, b1);\n          mma16816(acc1, f1, b0, b1);\n        } else {\n#pragma unroll\n          for (int hb = 0; hb < NT / 2; ++hb) {\n            uint32_t b[4];\n            ldsm_x4(b, xb + (16 * hb + 8 * lp + lt) * 128 + ch);\n            mma16816(acc0 + 8 * hb, f0, b[0], b[1]);\n            mma16816(acc1 + 8 * hb, f1, b[0], b[1]);\n            mma16816(acc0 + 8 * hb + 4, f0, b[2], b[3]);\n            mma16816(acc1 + 8 * hb + 4, f1, b[2], b[3]);\n          }\n        }\n      }\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(EMPTY + slot * 8);\n    ++s;\n  }\n  const int e = ent.x, wt = ent.y, rbase = ent.z, n = ent.w & 0xFFFF;\n  const float gs = __ldcg(p.gsc + e);\n  const uint32_t stg = sb + OFF_STG + w * 512;\n  epilogue<MODE, 32>(p, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n  epilogue<MODE, 32>(p, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n}\n\ntemplate <int MODE, int TS, int VAR>\nDEV void consumer(const GP& p, uint8_t* smem, const int wgc) {\n  const int q = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, w = wgc * 4 + q;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t TFULL = sb + OFF_BAR + 2 * NS * 8, TEMPTY = TFULL + 16;\n  uint32_t s = 0, tq = 0;\n  while (true) {\n    const uint32_t qs = tq & 1;\n    mbar_wait(TFULL + qs * 8, (tq >> 1) & 1);\n    const uint4 eu = lds128(sb + OFF_TQ + qs * 16);\n    __syncwarp();\n    if (lane == 0) mbar_arrive(TEMPTY + qs * 8);\n    ++tq;\n    const int4 ent = make_int4((int)eu.x, (int)eu.y, (int)eu.z, (int)eu.w);\n    if (ent.x < 0) break;\n    const int cls = ent.w >> 16;\n#ifndef PF2_TS1_MASK\n#define PF2_TS1_MASK 31   // classes 3..7 (bit c - 3) compiled into TS 1 (lab bisect switch)\n#endif\n#ifndef PF2_TS2_MASK\n#define PF2_TS2_MASK 7    // classes 0..2 compiled into TS 2\n#endif\n    if constexpr (TS == 1) {\n      if (cls == 7) run_tile<MODE, 256, 1, VAR>(p, smem, s, ent, w, lane, tq - 1);\n      else if (cls == 5) run_tile<MODE, 192, 1, VAR>(p, smem, s, ent, w, lane, tq - 1);\n      else run_tile<MODE, 128, 1, VAR>(p, smem, s, ent, w, lane, tq - 1);\n    } else if constexpr (TS == 3) {\n      run_tile<MODE, 96, 2, VAR>(p, smem, s, ent, w, lane, tq - 1);\n    } else {\n      if (cls == 1) {\n        run_tile<MODE, 64, 2, VAR>(p, smem, s, ent, w, lane, tq - 1);\n      } else if (p.small_mma && (ent.w & 0xFFFF) <= 16) {\n        // <= 16 routes: mma.sync (measured per 128 rows: 4 routes 9.2 vs 12.1 us on wgmma n32, 16 routes 10.6 vs 12.0; 32 routes 13.4\n        // vs 12.1, so 17-32 stay on wgmma)\n        if ((ent.w & 0xFFFF) <= 8) run_mma<MODE, 1>(p, smem, s, ent, w, lane, tq - 1);\n        else run_mma<MODE, 2>(p, smem, s, ent, w, lane, tq - 1);\n      } else {\n        run_tile<MODE, 32, 2, VAR>(p, smem, s, ent, w, lane, tq - 1);\n      }\n    }\n  }\n}\n\n// TS 1 waits for the previous kernel (gather / the other GEMM) before it starts; TS 3 rides right behind TS 1 and TS 2 behind TS 3\n// (programmatic dependent launch: their CTAs take the SMs the previous kernel\'s CTAs leave); they read only data that was complete\n// before TS 1 passed its own wait, and each waits for its predecessor at its END, so the next kernel\'s wait (on TS 2) covers all three.\ntemplate <int MODE, int TS, int VAR>\n__global__ void __launch_bounds__(NTHR, 1) pft508_v7_pf2_gemm(const __grid_constant__ GP p, const __grid_constant__ Maps tm) {\n  extern __shared__ uint8_t smem_raw[];\n  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);\n  const uint32_t sb = smem_u32(smem);\n  if (threadIdx.x == 0) {\n    for (int i = 0; i < NS; ++i) {\n      mbar_init(sb + OFF_BAR + i * 8, 1);\n      mbar_init(sb + OFF_BAR + (NS + i) * 8, 8);\n    }\n    for (int i = 0; i < 2; ++i) {\n      mbar_init(sb + OFF_BAR + (2 * NS + i) * 8, 1);\n      mbar_init(sb + OFF_BAR + (2 * NS + 2 + i) * 8, 8);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    for (int i = 0; i < 8; ++i) asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.m[i]) : "memory");\n  }\n  if (TS == 1) griddep_wait();  // the route tables / the previous GEMM\'s output\n  griddep_launch();\n  __syncthreads();\n  const int wg = __shfl_sync(0xffffffffu, (int)threadIdx.x >> 7, 0);\n  if (wg == 0) {\n    reg_dec<40>();\n    if (threadIdx.x == 0) producer<TS, VAR>(p, tm, smem, p.ws[W_NCH], p.ws[W_NBIG]);\n  } else {\n    reg_inc<232>();\n    consumer<MODE, TS, VAR>(p, smem, wg - 1);\n    // PF-005: only the consumer warpgroups wait for the previous kernel at the end (the producer warp\'s idle lanes must not: a\n    // griddepcontrol.wait in a diverged warp stalls the producer lane too, until the previous kernel completes)\n    if (TS != 1) griddep_wait();\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ route\n// One CTA, 32 warps. Warp w owns pairs [w * per, (w + 1) * per): counts per (warp, expert), prefix over warps per expert (stable:\n// pair order), offsets per expert; the chunk list; then the scatter in the same order.\n__global__ void __launch_bounds__(1024) pft508_v7_pf2_route(const int* ids, int n, int* __restrict__ ws, int* __restrict__ rt,\n                                                  int* __restrict__ sr, int* __restrict__ dn, int grid, const CostM cm) {\n  __shared__ int cw[32 * 33];\n  __shared__ int s_off[33], s_cnt[32], s_nch;\n  griddep_wait();\n  griddep_launch();\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  const int per = ((n + 1023) >> 10) << 5;\n  const int beg = warp * per, end = min(n, beg + per);\n  for (int i = tid; i < 32 * 33; i += 1024) cw[i] = 0;\n  __syncthreads();\n  // pass 1: counts per (warp, expert); 16 loads in flight per lane\n  for (int b0 = beg; b0 < end; b0 += 512) {\n    int ev[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      ev[j] = i < end ? ids[i] : 255;\n    }\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int e = ev[j];\n      const bool loc = (unsigned)e < 32u;\n      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);\n      if (loc && lane == __ffs(m) - 1) cw[warp * 33 + e] += __popc(m);\n      __syncwarp();\n    }\n  }\n  __syncthreads();\n  {\n    const int e = warp;\n    const int v = cw[lane * 33 + e];\n    int incl = v;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, incl, d);\n      if (lane >= d) incl += t;\n    }\n    cw[lane * 33 + e] = incl - v;\n    if (lane == 31) s_cnt[e] = incl;\n  }\n  __syncthreads();\n  if (warp == 0) {\n    const int c = s_cnt[lane];\n    int x = c;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, x, d);\n      if (lane >= d) x += t;\n    }\n    const int off = x - c;\n    s_off[lane] = off;\n    ws[W_CNT + lane] = c;\n    ws[W_OFF + lane] = off;\n    if (lane == 31) { s_off[32] = x; ws[W_OFF + 32] = x; ws[W_R] = x; }\n    // chunks: every expert\'s full 256-route chunks (class 4) in expert order, then the remainders by size (PF-009: largest first; the class\n    // is monotone in the size, so the classes stay in order), then expert; the class 3 / 4 chunks (128-row tiles) come first: nbig of them\n    const int nfull = c >> 8, rem = c & 255;\n    int fx = nfull;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, fx, d);\n      if (lane >= d) fx += t;\n    }\n    const int totfull = __shfl_sync(0xffffffffu, fx, 31);\n    int4* chl = reinterpret_cast<int4*>(ws + W_CH);\n#if PFT53_E3_33 || PFT53_E3W || PFT53_ORA\n    // PFT-053 M2: E3_33 (nfull >= 1, a 33..64 remainder -> the last full chunk as 192 routes + the remainder as 64 + rem, TS 1\'s class 3)\n    // only for n <= 8192 (T <= 1024: at T 1601 it opens a 9th TS 1 wave); M3: the wave-gated rest\n    bool resc = PFT53_E3_33 && n <= 8192 && nfull >= 1 && rem >= 33 && rem <= 64;\n#if PFT53_E3W\n    resc = pft53_e3w(resc, nfull, rem, totfull, grid, lane);\n#endif\n    for (int j = 0; j < nfull; ++j) {\n      const bool lr = resc && (j == nfull - 1);\n      chl[fx - nfull + j] = make_int4(lane, off + 256 * j, lr ? 192 : 256, lr ? 5 : 7);\n    }\n    int rem2 = resc ? (64 + rem) : rem;\n#if PFT53_ORA\n    if (!resc && nfull >= 1 && rem >= 1 && rem <= 64) rem2 = 0;  // lab-only destructive oracle: M3\'s pot\n#endif\n    const int roff = resc ? (off + 256 * (nfull - 1) + 192) : (off + 256 * nfull);\n    const int cls = cls_of(rem2);\n    int rank = 0;\n    for (int j = 0; j < 32; ++j) {\n      const int rj = __shfl_sync(0xffffffffu, rem2, j);\n      rank += (rj > rem2) || (rj == rem2 && j < lane);\n    }\n    if (rem2) chl[totfull + rank] = make_int4(lane, roff, rem2, cls);\n    const int nrem = __popc(__ballot_sync(0xffffffffu, rem2 > 0));\n    const int nrbig = __popc(__ballot_sync(0xffffffffu, cls > PF2_TWO_MAX));\n#if PFT17_S1\n    const int nrhi = __popc(__ballot_sync(0xffffffffu, cls >= 5));\n#endif\n      const int nrmid = __popc(__ballot_sync(0xffffffffu, cls >= 2));\n    const int act2 = act2_of(nfull, rem2, cls, grid, cm);\n#else\n    for (int j = 0; j < nfull; ++j) chl[fx - nfull + j] = make_int4(lane, off + 256 * j, 256, 7);\n    const int cls = cls_of(rem);\n    int rank = 0;\n    for (int j = 0; j < 32; ++j) {\n      const int rj = __shfl_sync(0xffffffffu, rem, j);  // PF-009: remainders largest first (cls_of is monotone: classes stay in order)\n      rank += (rj > rem) || (rj == rem && j < lane);\n    }\n    if (rem) chl[totfull + rank] = make_int4(lane, off + 256 * nfull, rem, cls);\n    const int nrem = __popc(__ballot_sync(0xffffffffu, rem > 0));\n    const int nrbig = __popc(__ballot_sync(0xffffffffu, cls > PF2_TWO_MAX));\n#if PFT17_S1\n    const int nrhi = __popc(__ballot_sync(0xffffffffu, cls >= 5));\n#endif\n      const int nrmid = __popc(__ballot_sync(0xffffffffu, cls >= 2));\n    const int act2 = act2_of(nfull, rem, cls, grid, cm);\n#endif\n    if (lane == 0) {\n      ws[W_NCH] = totfull + nrem; ws[W_NBIG] = totfull + nrbig; ws[W_NMID] = totfull + nrmid;\n#if PFT17_S1\n      ws[W_NHI] = totfull + nrhi;\n#endif\n      ws[W_CTR13] = 0; ws[W_CTR2] = 0; ws[W_CTR13B] = 0; ws[W_CTR2B] = 0; ws[W_CTR13C] = 0; ws[W_CTR2C] = 0;\n      ws[W_ACT2] = act2;\n      s_nch = totfull + nrem;\n    }\n  }\n  __syncthreads();\n  for (int i = tid; i < s_nch; i += 1024) dn[i] = 0;  // PF-005: the fused kernel\'s per-chunk W13 completion counters\n  // pass 2: the scatter, in the same (stable) order\n  for (int b0 = beg; b0 < end; b0 += 512) {\n    int ev[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      ev[j] = i < end ? ids[i] : 255;\n    }\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      const int e = ev[j];\n      const bool loc = (unsigned)e < 32u;\n      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);\n      int r = -1;\n      if (loc) {\n        r = s_off[e] + cw[warp * 33 + e] + __popc(m & ((1u << lane) - 1u));\n        rt[r] = i >> 3;\n      }\n      __syncwarp();\n      if (loc && lane == __ffs(m) - 1) cw[warp * 33 + e] += __popc(m);\n      __syncwarp();\n      if (i < end) sr[i] = r;\n    }\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ gather\n__global__ void __launch_bounds__(256) pft508_v7_pf2_gather(const __nv_bfloat16* x, const int* ws,\n                                                  const int* rt, __nv_bfloat16* __restrict__ xs) {\n  griddep_wait();\n  griddep_launch();\n  const int R = ws[W_R];\n  const int lane = threadIdx.x & 31;\n  const int nw = gridDim.x * 8;\n  for (int r = blockIdx.x * 8 + (threadIdx.x >> 5); r < R; r += nw) {\n    const uint4* src = reinterpret_cast<const uint4*>(x + (size_t)rt[r] * KDIM);\n    uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)r * KDIM);\n    uint4 v[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) v[j] = src[lane + 32 * j];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) dst[lane + 32 * j] = v[j];\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ post (moe_v15 lane\'s moe3_post)\n// out[t] = sum over the token\'s local slots (slot order) of tw * rmsnorm(y[route] * (1 + w)); FP32 throughout, bf16 out\n__global__ void __launch_bounds__(512, 2) pft508_v7_pf2_post(const __nv_bfloat16* y, const int* sr,\n                                                   const float* tw, const float* __restrict__ pw1,\n                                                   __nv_bfloat16* __restrict__ out, float eps) {\n  __shared__ float red[8][16];\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  griddep_wait();\n  griddep_launch();\n  int rk[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) rk[k] = sr[t * 8 + k];\n  uint4 yr[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    yr[k] = make_uint4(0u, 0u, 0u, 0u);\n    if (rk[k] >= 0) yr[k] = *reinterpret_cast<const uint4*>(y + (size_t)rk[k] * KDIM + tid * 8);\n  }\n  const float4 wa = reinterpret_cast<const float4*>(pw1)[2 * tid], wb = reinterpret_cast<const float4*>(pw1)[2 * tid + 1];\n  const float w1[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);\n    float ss = 0.f;\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      const float v0 = f.x * w1[2 * i], v1 = f.y * w1[2 * i + 1];\n      ss = fmaf(v0, v0, ss);\n      ss = fmaf(v1, v1, ss);\n    }\n#pragma unroll\n    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n    if (lane == 0) red[k][warp] = ss;\n  }\n  __syncthreads();\n  float acc[8];\n#pragma unroll\n  for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    if (rk[k] >= 0) {\n      float tot = 0.f;\n#pragma unroll\n      for (int w = 0; w < 16; ++w) tot += red[k][w];\n      const float rs = rsqrtf(tot * (1.f / KDIM) + eps);\n      const float g = tw[t * 8 + k];\n      const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);\n#pragma unroll\n      for (int i = 0; i < 4; ++i) {\n        const float2 f = __bfloat1622float2(h2[i]);\n        acc[2 * i] = fmaf(g, (f.x * w1[2 * i]) * rs, acc[2 * i]);\n        acc[2 * i + 1] = fmaf(g, (f.y * w1[2 * i + 1]) * rs, acc[2 * i + 1]);\n      }\n    }\n  }\n  uint4 o;\n  o.x = pack2(acc[0], acc[1]); o.y = pack2(acc[2], acc[3]); o.z = pack2(acc[4], acc[5]); o.w = pack2(acc[6], acc[7]);\n  *reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 8) = o;\n}\n\n// ------------------------------------------------------------------------------------------------ post v2\n// one warp per token, no block barrier: pass 1 loads each local slot\'s y row (16 x 16 B per lane in flight) and reduces its sum of\n// squares of y * (1 + w) (fixed-order shuffle tree), pass 2 re-reads the rows 256 columns at a time and accumulates\n// tw * rsqrt(mean + eps) * y * (1 + w) over the slots in slot order; FP32 throughout, bf16 out\n__global__ void __launch_bounds__(256) pft508_v7_pf2_post2(const __nv_bfloat16* y, const int* sr,\n                                                 const float* tw, const float* __restrict__ pw1,\n                                                 __nv_bfloat16* __restrict__ out, float eps, int T) {\n  __shared__ float s_pw[KDIM];\n  for (int i = threadIdx.x; i < KDIM; i += 256) s_pw[i] = pw1[i];\n  griddep_wait();\n  griddep_launch();\n  __syncthreads();\n  const int lane = threadIdx.x & 31;\n  const int t = blockIdx.x * 8 + (threadIdx.x >> 5);\n  if (t >= T) return;\n  const int myr = lane < 8 ? sr[t * 8 + lane] : -1;\n  const float myg = lane < 8 ? tw[t * 8 + lane] : 0.f;\n  float rsg[8];\n  int rr[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    rr[k] = __shfl_sync(0xffffffffu, myr, k);\n    rsg[k] = 0.f;\n    if (rr[k] >= 0) {\n      const uint4* row = reinterpret_cast<const uint4*>(y + (size_t)rr[k] * KDIM) + lane;\n      uint4 v[16];\n#pragma unroll\n      for (int j = 0; j < 16; ++j) v[j] = row[j * 32];\n      float ss = 0.f;\n#pragma unroll\n      for (int j = 0; j < 16; ++j) {\n        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v[j]);\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n          const float2 f = __bfloat1622float2(h2[i]);\n          const float a = f.x * s_pw[j * 256 + lane * 8 + 2 * i], b = f.y * s_pw[j * 256 + lane * 8 + 2 * i + 1];\n          ss = fmaf(a, a, ss);\n          ss = fmaf(b, b, ss);\n        }\n      }\n#pragma unroll\n      for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n      rsg[k] = rsqrtf(ss * (1.f / KDIM) + eps) * __shfl_sync(0xffffffffu, myg, k);\n    }\n  }\n  __nv_bfloat16* orow = out + (size_t)t * KDIM + lane * 8;\n#pragma unroll 4\n  for (int j = 0; j < 16; ++j) {\n    float a[8];\n#pragma unroll\n    for (int i = 0; i < 8; ++i) a[i] = 0.f;\n#pragma unroll\n    for (int k = 0; k < 8; ++k) {\n      if (rr[k] >= 0) {\n        const uint4 v = *(reinterpret_cast<const uint4*>(y + (size_t)rr[k] * KDIM + j * 256 + lane * 8));\n        const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v);\n#pragma unroll\n        for (int i = 0; i < 4; ++i) {\n          const float2 f = __bfloat1622float2(h2[i]);\n          a[2 * i] = fmaf(rsg[k], f.x * s_pw[j * 256 + lane * 8 + 2 * i], a[2 * i]);\n          a[2 * i + 1] = fmaf(rsg[k], f.y * s_pw[j * 256 + lane * 8 + 2 * i + 1], a[2 * i + 1]);\n        }\n      }\n    }\n    uint4 o;\n    o.x = pack2(a[0], a[1]); o.y = pack2(a[2], a[3]); o.z = pack2(a[4], a[5]); o.w = pack2(a[6], a[7]);\n    *reinterpret_cast<uint4*>(orow + j * 256) = o;\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ post v3\n// one CTA per token, thread = 8 columns, no barrier: each warp sums the W2 epilogue\'s 256 partial sums of squares of every local slot\n// (8 per lane in order, then a fixed xor tree) -> coef = tw * rsqrt(mean + eps), the y loads of all slots are in flight meanwhile;\n// out = sum over slots (slot order) of coef * y * (1 + w). FP32, bf16 out.\n__global__ void __launch_bounds__(512, 2) pft508_v7_pf2_post3(const __nv_bfloat16* y, const float* ssp,\n                                                    const int* sr, const float* tw,\n                                                    const float* __restrict__ pw1, __nv_bfloat16* __restrict__ out, float eps) {\n  const int t = blockIdx.x, tid = threadIdx.x, lane = tid & 31;\n  const float4 wa = reinterpret_cast<const float4*>(pw1)[2 * tid], wb = reinterpret_cast<const float4*>(pw1)[2 * tid + 1];\n  griddep_wait();\n  griddep_launch();\n  const int myr = lane < 8 ? sr[t * 8 + lane] : -1;\n  const float myg = lane < 8 ? tw[t * 8 + lane] : 0.f;\n  uint4 yr[8];\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const int r = __shfl_sync(0xffffffffu, myr, k);\n    yr[k] = make_uint4(0u, 0u, 0u, 0u);\n    if (r >= 0) yr[k] = *reinterpret_cast<const uint4*>(y + (size_t)r * KDIM + tid * 8);\n  }\n  float mycoef = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const int r = __shfl_sync(0xffffffffu, myr, k);\n    if (r >= 0) {\n      const float4 a = reinterpret_cast<const float4*>(ssp + (size_t)r * 256 + lane * 8)[0];\n      const float4 b = reinterpret_cast<const float4*>(ssp + (size_t)r * 256 + lane * 8)[1];\n      float sv = ((a.x + a.y) + (a.z + a.w)) + ((b.x + b.y) + (b.z + b.w));\n#pragma unroll\n      for (int o = 16; o; o >>= 1) sv += __shfl_xor_sync(0xffffffffu, sv, o);\n      const float cf = rsqrtf(sv * (1.f / KDIM) + eps) * __shfl_sync(0xffffffffu, myg, k);\n      if (lane == k) mycoef = cf;\n    }\n  }\n  const float w1[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};\n  float acc[8];\n#pragma unroll\n  for (int i = 0; i < 8; ++i) acc[i] = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const float cf = __shfl_sync(0xffffffffu, mycoef, k);\n    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yr[k]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      acc[2 * i] = fmaf(cf, f.x * w1[2 * i], acc[2 * i]);\n      acc[2 * i + 1] = fmaf(cf, f.y * w1[2 * i + 1], acc[2 * i + 1]);\n    }\n  }\n  uint4 o;\n  o.x = pack2(acc[0], acc[1]); o.y = pack2(acc[2], acc[3]); o.z = pack2(acc[4], acc[5]); o.w = pack2(acc[6], acc[7]);\n  *reinterpret_cast<uint4*>(out + (size_t)t * KDIM + tid * 8) = o;\n}\n\n// ------------------------------------------------------------------------------------------------ gather v2: + the pre-expert RMSNorm\n// one warp per token: the raw row (pooler output, bf16) -> FP32 sum of squares (fixed-order shuffle tree) -> bf16(x * rstd * w) written\n// to each of the token\'s local route rows (sr); tokens without local routes are skipped. w = the norm\'s effective weight (1 + w) bf16.\n__global__ void __launch_bounds__(256) pft508_v7_pf2_gather_norm(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ wn,\n                                                       const int* sr, __nv_bfloat16* __restrict__ xs, float eps, int T) {\n  __shared__ float s_w[KDIM];\n  for (int i = threadIdx.x; i < KDIM; i += 256) s_w[i] = __bfloat162float(wn[i]);\n  griddep_wait();\n  griddep_launch();\n  __syncthreads();\n  const int lane = threadIdx.x & 31;\n  const int t = blockIdx.x * 8 + (threadIdx.x >> 5);\n  if (t >= T) return;\n  const int myr = lane < 8 ? sr[t * 8 + lane] : -1;\n  if (__ballot_sync(0xffffffffu, myr >= 0) == 0u) return;\n  const uint4* row = reinterpret_cast<const uint4*>(x + (size_t)t * KDIM) + lane;\n  uint4 v[16];\n#pragma unroll\n  for (int j = 0; j < 16; ++j) v[j] = row[j * 32];\n  float ss = 0.f;\n#pragma unroll\n  for (int j = 0; j < 16; ++j) {\n    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v[j]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      ss = fmaf(f.x, f.x, ss);\n      ss = fmaf(f.y, f.y, ss);\n    }\n  }\n#pragma unroll\n  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n  const float rstd = rsqrtf(ss * (1.f / KDIM) + eps);\n#pragma unroll\n  for (int j = 0; j < 16; ++j) {\n    __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&v[j]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      h2[i] = __floats2bfloat162_rn(f.x * rstd * s_w[j * 256 + lane * 8 + 2 * i], f.y * rstd * s_w[j * 256 + lane * 8 + 2 * i + 1]);\n    }\n  }\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const int r = __shfl_sync(0xffffffffu, myr, k);\n    if (r >= 0) {\n      uint4* dst = reinterpret_cast<uint4*>(xs + (size_t)r * KDIM) + lane;\n#pragma unroll\n      for (int j = 0; j < 16; ++j) dst[j * 32] = v[j];\n    }\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ route, multi-CTA (large T)\n// R1: CTA c counts its slice of pairs per (warp, expert) -> cw_g[c][32][32] and per expert -> ct_g[c][32]\n__global__ void __launch_bounds__(1024) pft508_v7_pf2_route_count(const int* ids, int n, int per_cta, int* __restrict__ cw_g,\n                                                        int* __restrict__ ct_g) {\n  __shared__ int cw[32 * 33];\n  griddep_wait();\n  griddep_launch();\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x;\n  const int cb = c * per_cta, ce = min(n, cb + per_cta);\n  const int per = per_cta >> 5;\n  const int beg = cb + warp * per, end = min(ce, beg + per);\n  for (int i = tid; i < 32 * 33; i += 1024) cw[i] = 0;\n  __syncthreads();\n  for (int b0 = beg; b0 < end; b0 += 512) {\n    int ev[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      ev[j] = i < end ? ids[i] : 255;\n    }\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int e = ev[j];\n      const bool loc = (unsigned)e < 32u;\n      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);\n      if (loc && lane == __ffs(m) - 1) cw[warp * 33 + e] += __popc(m);\n      __syncwarp();\n    }\n  }\n  __syncthreads();\n  cw_g[(size_t)c * 1024 + warp * 32 + lane] = cw[warp * 33 + lane];\n  if (warp == 0) {\n    int tot = 0;\n    for (int w = 0; w < 32; ++w) tot += cw[w * 33 + lane];\n    ct_g[c * 32 + lane] = tot;\n  }\n}\n\n// R2: per CTA: expert offsets from all CTAs\' totals, this CTA\'s base per expert, per-warp bases, the stable scatter of its slice;\n// CTA 0 also writes the counts / offsets / chunk list and resets the tile counters (the same tables as pft508_v7_pf2_route)\n__global__ void __launch_bounds__(1024) pft508_v7_pf2_route_scatter(const int* ids, int n, int per_cta, const int* cw_g,\n                                                          const int* ct_g, int* __restrict__ ws, int* __restrict__ rt,\n                                                          int* __restrict__ sr, int* __restrict__ dn, int grid, const CostM cm) {\n  __shared__ int cw[32 * 33];\n  __shared__ int s_off[33], s_cnt[32], s_cb[32], s_nch;\n  griddep_wait();\n  griddep_launch();\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, c = blockIdx.x, C = gridDim.x;\n  {  // warp e: totals of expert e over all CTAs (fixed order) and the exclusive prefix over CTAs < c\n    const int e = warp;\n    int pre = 0, tot = 0;\n    for (int c0 = 0; c0 < C; c0 += 32) {\n      const int cc = c0 + lane;\n      const int v = cc < C ? ct_g[cc * 32 + e] : 0;\n      int incl = v;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) {\n        const int t = __shfl_up_sync(0xffffffffu, incl, d);\n        if (lane >= d) incl += t;\n      }\n      const int blk = __shfl_sync(0xffffffffu, incl, 31);\n      const int below = c - c0;  // CTAs of this block before c\n      if (below > 0) pre += below >= 32 ? blk : __shfl_sync(0xffffffffu, incl, below - 1);\n      tot += blk;\n    }\n    if (lane == 0) { s_cnt[e] = tot; s_cb[e] = pre; }\n    // per-warp exclusive prefix of this CTA\'s counts for expert e\n    const int v = cw_g[(size_t)c * 1024 + lane * 32 + e];\n    int incl = v;\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, incl, d);\n      if (lane >= d) incl += t;\n    }\n    cw[lane * 33 + e] = incl - v;\n  }\n  __syncthreads();\n  if (warp == 0) {\n#if PFT17_Z1\n    const int cnt = s_cnt[lane];\n    const int ca = (n >= PFT17_Z1_LO && n <= PFT17_Z1_HI) ? ((cnt + 255) & ~255) : cnt;  // PFT-017 Z1: aligned bases\n    int x = ca;\n#else\n    const int cnt = s_cnt[lane];\n    int x = cnt;\n#endif\n#pragma unroll\n    for (int d = 1; d < 32; d <<= 1) {\n      const int t = __shfl_up_sync(0xffffffffu, x, d);\n      if (lane >= d) x += t;\n    }\n#if PFT17_Z1\n    const int off = x - ca;\n    s_off[lane] = off + s_cb[lane];\n#else\n    const int off = x - cnt;\n    s_off[lane] = off + s_cb[lane];\n#endif\n    if (c == 0) {\n      ws[W_CNT + lane] = cnt;\n      ws[W_OFF + lane] = off;\n      if (lane == 31) { ws[W_OFF + 32] = x; ws[W_R] = x; }\n      const int nfull = cnt >> 8, rem = cnt & 255;\n      int fx = nfull;\n#pragma unroll\n      for (int d = 1; d < 32; d <<= 1) {\n        const int t = __shfl_up_sync(0xffffffffu, fx, d);\n        if (lane >= d) fx += t;\n      }\n      const int totfull = __shfl_sync(0xffffffffu, fx, 31);\n      int4* chl = reinterpret_cast<int4*>(ws + W_CH);\n#if PFT17_E3\n      // PFT-017 e3_strict (2048 <= T < 8192): nfull >= 2 and a 33..64 remainder -> the last full chunk as 192 routes, the remainder\n      // as 64 + rem (97..128: TS 1\'s cls 3) instead of a TS 2 N64 chunk\n#if PFT53_E3W || PFT53_ORA\n      bool resc = (n < 65536 && nfull >= 2 && rem >= 33 && rem <= 64);\n#if PFT53_E3W\n      resc = pft53_e3w(resc, nfull, rem, totfull, grid, lane);  // PFT-053 M3: the wave-gated rest (also n >= 65536)\n#endif\n#else\n      const bool resc = (n < 65536 && nfull >= 2 && rem >= 33 && rem <= 64);\n#endif\n      for (int j = 0; j < nfull; ++j) {\n        const bool lr = resc && (j == nfull - 1);\n        chl[fx - nfull + j] = make_int4(lane, off + 256 * j, lr ? 192 : 256, lr ? 5 : 7);\n      }\n#if PFT53_ORA\n      int rem2 = resc ? (64 + rem) : rem;\n      if (!resc && nfull >= 1 && rem >= 1 && rem <= 64) rem2 = 0;  // lab-only destructive oracle: M3\'s pot\n#else\n      const int rem2 = resc ? (64 + rem) : rem;\n#endif\n      const int roff = resc ? (off + 256 * (nfull - 1) + 192) : (off + 256 * nfull);\n      const int cls = cls_of(rem2);\n      int rank = 0;\n      for (int j = 0; j < 32; ++j) {\n        const int rj = __shfl_sync(0xffffffffu, rem2, j);\n        rank += (rj > rem2) || (rj == rem2 && j < lane);\n      }\n      if (rem2) chl[totfull + rank] = make_int4(lane, roff, rem2, cls);\n      const int nrem = __popc(__ballot_sync(0xffffffffu, rem2 > 0));\n#else\n      for (int j = 0; j < nfull; ++j) chl[fx - nfull + j] = make_int4(lane, off + 256 * j, 256, 7);\n      const int cls = cls_of(rem);\n      int rank = 0;\n      for (int j = 0; j < 32; ++j) {\n        const int rj = __shfl_sync(0xffffffffu, rem, j);  // PF-009: remainders largest first (cls_of is monotone: classes stay in order)\n        rank += (rj > rem) || (rj == rem && j < lane);\n      }\n      if (rem) chl[totfull + rank] = make_int4(lane, off + 256 * nfull, rem, cls);\n      const int nrem = __popc(__ballot_sync(0xffffffffu, rem > 0));\n#endif\n      const int nrbig = __popc(__ballot_sync(0xffffffffu, cls > PF2_TWO_MAX));\n#if PFT17_S1\n      const int nrhi = __popc(__ballot_sync(0xffffffffu, cls >= 5));\n#endif\n      const int nrmid = __popc(__ballot_sync(0xffffffffu, cls >= 2));\n#if PFT17_E3\n      const int act2 = act2_of(nfull, rem2, cls, grid, cm);\n#else\n      const int act2 = act2_of(nfull, rem, cls, grid, cm);\n#endif\n      if (lane == 0) {\n        ws[W_NCH] = totfull + nrem; ws[W_NBIG] = totfull + nrbig; ws[W_NMID] = totfull + nrmid;\n#if PFT17_S1\n        ws[W_NHI] = totfull + nrhi;\n#endif\n        ws[W_CTR13] = 0; ws[W_CTR2] = 0; ws[W_CTR13B] = 0; ws[W_CTR2B] = 0; ws[W_CTR13C] = 0; ws[W_CTR2C] = 0;\n        ws[W_ACT2] = act2;\n        s_nch = totfull + nrem;\n      }\n    }\n  }\n  __syncthreads();\n  if (c == 0)\n    for (int i = tid; i < s_nch; i += 1024) dn[i] = 0;  // PF-005: the fused kernel\'s per-chunk W13 completion counters\n  const int cb = c * per_cta, ce = min(n, cb + per_cta);\n  const int per = per_cta >> 5;\n  const int beg = cb + warp * per, end = min(ce, beg + per);\n  for (int b0 = beg; b0 < end; b0 += 512) {\n    int ev[16];\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      ev[j] = i < end ? ids[i] : 255;\n    }\n#pragma unroll\n    for (int j = 0; j < 16; ++j) {\n      const int i = b0 + 32 * j + lane;\n      const int e = ev[j];\n      const bool loc = (unsigned)e < 32u;\n      const unsigned m = __match_any_sync(0xffffffffu, loc ? e : 32);\n      int r = -1;\n      if (loc) {\n        r = s_off[e] + cw[warp * 33 + e] + __popc(m & ((1u << lane) - 1u));\n        rt[r] = i >> 3;\n      }\n      __syncwarp();\n      if (loc && lane == __ffs(m) - 1) cw[warp * 33 + e] += __popc(m);\n      __syncwarp();\n      if (i < end) sr[i] = r;\n    }\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ PF-005: fused W13 -> W2\n// One persistent kernel per tile set computes W13 AND W2. Its tile list: the W13 tiles of its chunks (chunk-major, the chunk list\'s\n// order: big chunks first), then the W2 tiles of the same chunks. A W13 tile publishes its inter rows: every consumer thread\'s\n// generic stores -> fence.proxy.async (for the W2 tiles\' TMA reads) -> consumer barrier -> one red.release.gpu add on dn[chunk]. A W2\n// tile\'s producer acquires dn[chunk] == W13 tiles per chunk (spinning with nanosleep) + fence.proxy.async before its first TMA of\n// inter rows; its weight stream is independent. No W13 -> W2 kernel boundary: the W2 tiles take the SMs the W13 tail leaves. The tile\n// bodies are pft508_v7_pf2_gemm\'s (frun_tile = run_tile\'s mainloop; the mode is read at run time and selects only the epilogue), so every\n// output is bitwise pft508_v7_pf2_gemm\'s. Tile sets as pft508_v7_pf2_gemm: TS 1 = 128-row tiles of chunks [0, nbig), TS 2 = 256-row tiles (+ mma.sync)\n// of [nmid, nch), TS 2 PDL-launched behind TS 1 (takes the SMs TS 1 leaves; waits for TS 1 at its end).\n// PF-030: TS 1\'s epilogue is r44\'s helper-warp epilogue (HWE, fhelper): the consumers only stage bf16 tiles; the producer warpgroup\'s\n// warps 1-3 do the W13 SwiGLU (on the bf16 gate / up, as SGLang), the stores and the publish. TS 2 is unchanged.\n#ifndef PF2_TRC\n#define PF2_TRC 192  // lab-only trace entries per CTA per tile set\n#endif\n#define PF2_TF 8     // lab-only: int64 fields per trace entry\nstruct FP {\n  const uint8_t* w13;    // packed W13 [32][32][NKS][2][WST]\n  const uint8_t* w2;     // packed W2  [32][16][NKS][2][WST]\n  const float* g13;      // per expert: global scale x 128\n  const float* g2;\n  __nv_bfloat16* inter;  // W13 out, W2 in\n  __nv_bfloat16* y;      // W2 out\n  int* ws;\n  int* dn;               // per chunk: W13 tiles done (zeroed by the route kernel)\n  int small_mma;\n  int order;             // 0: TS 1 launched first, TS 2 behind it; 1: TS 2 first on ws[W_ACT2] CTAs, TS 1 behind it\n  long long* trace;      // lab-only (-DPF2_TRACE)\n  float* scr;            // PFT-068b (SP instance): the split chunks\' FP32 W2 rows [3 slots][16 routes][KDIM], zeroed by their W13 tiles\n};\nstruct FMaps {\n  CUtensorMap x[8];      // B boxes {64 k, 32 (c + 1) rows} of xs (W13)\n  CUtensorMap h[8];      // the same of inter (W2)\n  CUtensorMap y[8];      // PF-030: TMA store boxes {64 columns, 32 (c + 1) rows} of y (W2 out); W13 stores use h (inter)\n};\n// smem layout of a tile set\'s fused kernel. PF-006: TS 1 (128-row tiles, 64-k stages) uses only 4.5 KB of each 18 KB weight slot, so its weight\n// ring is compact (stride WST) and the freed space holds a whole tile\'s output (64 KB: an N 256 W2 tile); TS 2 keeps PF-005\'s layout\ntemplate <int TS>\nstruct Lay {\n  static constexpr bool BIG = TS == 1;\n  static constexpr int NST = BIG ? NS : R4_NS2;\n  static constexpr int XSTT = BIG ? XST : ((R4_NS2 > 4) ? 16384 : XST);\n  static constexpr int OFF_WT = NST * XSTT;\n  static constexpr int WSS = BIG ? WST : WSLOT;\n  static constexpr int OFF_STG = OFF_WT + NST * WSS;\n  static constexpr int STGW = BIG ? 8192 : 512;\n  static constexpr int OFF_XT = OFF_STG + 8 * STGW;\n  static constexpr int XT_SZ = (BIG && R4_HOT1X > 0) ? (4 * 4096) : 0;\n  static constexpr int OFF_TQ = OFF_XT + XT_SZ;\n  static constexpr int OFF_DESC = OFF_TQ + 2 * 16;\n  static constexpr int OFF_BAR = OFF_DESC + 16;\n  static constexpr int PAD_SM = (BIG && R4_HOT1X > 0) ? 512 : 1024;\n  static constexpr int SMEM = OFF_BAR + (2 * NST + 6) * 8 + PAD_SM;\n};\nstatic_assert(Lay<1>::SMEM <= 232448 && Lay<2>::SMEM <= 232448, "smem");\nDEV void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\\n" ::: "memory"); }\nDEV void red_release_add(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p), "r"(v) : "memory"); }\nDEV int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\nDEV void bar_consumers() { asm volatile("bar.sync 1, 256;\\n" ::: "memory"); }\n\n// entry: x = expert | mode << 5 | chunk << 6 (-1: end), y = tile in the expert (TS 1: 128-row block, TS 2: 256-row tile), z = rbase,\n// w = routes | class << 16\ntemplate <int TS, int SP = 0>\nDEV void fproducer(const FP& p, const FMaps& tm, uint8_t* smem) {\n  const uint32_t sb = smem_u32(smem);\n  constexpr int NST = Lay<TS>::NST;\n  const uint32_t FULL = sb + Lay<TS>::OFF_BAR, EMPTY = FULL + NST * 8, TFULL = EMPTY + NST * 8, TEMPTY = TFULL + 16;\n#if PFT17_S1\n  const int nch = p.ws[W_NCH], nbig = p.ws[W_NBIG], nmid = p.ws[W_NMID];\n  const int c0 = TS == 1 ? 0 : nmid;\n  const int nc = TS == 1 ? nbig : nch - nmid;\n  constexpr int PER13 = TS == 1 ? 64 : 32, PER2 = TS == 1 ? 32 : 16;\n  const int nhi = TS == 1 ? p.ws[W_NHI] : 0, nlo = nbig - nhi;  // PFT-017 S1: TS 1 chunks [nhi, nbig) are cls 3 (256-row units)\n  const int n13_hi = nhi * 64, n2_hi = nhi * 32;\n  const int n13 = TS == 1 ? (n13_hi + nlo * 32) : (nc * PER13);\n  int r8L = 0;  // PFT-068b (SP): the last (<= 3) TS 2 chunks of <= 16 routes run their W2 tiles as PF68_R8Q K-pieces\n  if constexpr (TS == 2 && SP) {\n    int4 lq[3];\n#pragma unroll\n    for (int i = 0; i < 3; ++i) lq[i] = __ldcg(reinterpret_cast<const int4*>(p.ws + W_CH) + c0 + max(nc - 1 - i, 0));  // PFT-078 fs\n    for (int i = 0; i < 3 && i < nc; ++i) {\n      if (lq[i].z <= 16) ++r8L;\n      else break;\n    }\n    if (blockIdx.x == 0) {\n      int4* hdr = reinterpret_cast<int4*>(p.scr + 3 * 16 * KDIM);\n      for (int i = 0; i < 3; ++i) {\n        const int4 ch = i < r8L ? lq[i] : make_int4(0, 0, 0, 0);\n        hdr[i] = make_int4(ch.y, ch.z, ch.x & 31, 0);\n      }\n    }\n  }\n  const int r8n2a = (nc - r8L) * PER2;\n  const int ntiles = TS == 1 ? (n13 + n2_hi + nlo * 16) : (n13 + r8n2a + r8L * PER2 * PF68_R8Q);\n#else\n  const int nch = p.ws[W_NCH], nbig = p.ws[W_NBIG], nmid = p.ws[W_NMID];\n  const int c0 = TS == 1 ? 0 : nmid;\n  const int nc = TS == 1 ? nbig : nch - nmid;\n  constexpr int PER13 = TS == 1 ? 64 : 32, PER2 = TS == 1 ? 32 : 16;\n  const int n13 = nc * PER13, ntiles = n13 + nc * PER2;\n#endif\n  const int ctr = TS == 1 ? W_CTR13 : W_CTR13B;\n  const int4* chl = reinterpret_cast<const int4*>(p.ws + W_CH);\n  uint32_t s = 0, tq = 0;\n  int t = atomicAdd(p.ws + ctr, 1);\n  while (true) {\n    const bool done = t >= ntiles;\n    int4 ch = make_int4(-1, 0, 0, 0), ent = make_int4(-1, 0, 0, 0);\n    int wt = 0, mode = 0, c = 0, r8f = 0;  // r8f (PFT-068b): (slot + 1) << 12 | piece << 8\n    if (!done) {\n#if PFT17_S1\n      int ci;\n      if constexpr (TS == 1) {\n        if (t < n13_hi) {\n          ci = t >> 6;\n          wt = t & 63;\n        } else if (t < n13) {\n          const int u = t - n13_hi;\n          ci = nhi + (u >> 5);\n          wt = u & 31;\n        } else if (t < n13 + n2_hi) {\n          const int u = t - n13;\n          ci = u >> 5;\n          wt = u & 31;\n          mode = 1;\n        } else {\n          const int u = t - (n13 + n2_hi);\n          ci = nhi + (u >> 4);\n          wt = u & 15;\n          mode = 1;\n        }\n      } else {\n        if (t < n13) {\n          ci = t / PER13;\n          wt = t - ci * PER13;\n          if (SP && ci >= nc - r8L) r8f = (nc - ci) << 12;  // PFT-068b: this W13 tile zeroes its 1/32 of the split slot\n        } else if (!SP || t < n13 + r8n2a) {\n          const int u = t - n13;\n          ci = u / PER2;\n          wt = u - ci * PER2;\n          mode = 1;\n        } else {  // PFT-068b: K-piece (1 + rr % R8Q) of W2 tile wt of a split chunk\n          const int u = t - n13 - r8n2a;\n          ci = (nc - r8L) + u / (PER2 * PF68_R8Q);\n          const int rr = u % (PER2 * PF68_R8Q);\n          wt = rr / PF68_R8Q;\n          r8f = ((nc - ci) << 12) | ((1 + rr % PF68_R8Q) << 8);\n          mode = 1;\n        }\n      }\n#else\n      int ci;\n      if (t < n13) {\n        ci = t / PER13;\n        wt = t - ci * PER13;\n      } else {\n        const int u = t - n13;\n        ci = u / PER2;\n        wt = u - ci * PER2;\n        mode = 1;\n      }\n#endif\n      c = c0 + ci;\n      ch = __ldcg(chl + c);\n      const int rem_t = (R4_HOT1X > 0 && TS == 1 && ch.z > 256) ? (ch.z - 256) : 0;\n      const int n_eff = rem_t ? 256 : ch.z;\n      ent = make_int4(ch.x | (mode << 5) | (c << 6), wt | r8f, ch.y, n_eff | (ch.w << 16) | (rem_t << 24));\n    }\n    const uint32_t qs = tq & 1;\n    if (tq >= 2) mbar_wait(TEMPTY + qs * 8, ((tq >> 1) - 1) & 1);\n    sts128(sb + Lay<TS>::OFF_TQ + qs * 16, ent);\n    mbar_arrive(TFULL + qs * 8);\n    ++tq;\n    if (done) break;\n    const int cls = ch.w;\n    constexpr bool two = TS != 1;\n    constexpr int nst = two ? NKS / 2 : NKS;\n#if R4_SMLEAN == 1\n    const bool sm16 = (TS == 2 && p.small_mma && ch.z <= 16);\n    const int midx = sm16 ? (ch.z <= 8 ? 6 : 4) : cls;\n    const CUtensorMap* map = mode ? &tm.h[midx] : &tm.x[midx];\n    const uint32_t box = sm16 ? ((ch.z <= 8 ? 8u : 16u) * 128u) : ((uint32_t)cls_n(cls) * 128u);\n#elif R4_SMLEAN == 2\n    const bool sm16 = (TS == 2 && p.small_mma && ch.z <= 16);\n    const int midx = sm16 ? 4 : cls;\n    const CUtensorMap* map = mode ? &tm.h[midx] : &tm.x[midx];\n    const uint32_t box = sm16 ? (16u * 128u) : ((uint32_t)cls_n(cls) * 128u);\n#else\n    const CUtensorMap* map = mode ? &tm.h[cls] : &tm.x[cls];\n    const uint32_t box = (uint32_t)cls_n(cls) * 128u;\n#endif\n#if PFT17_S1\n    const bool ts1_m256 = (TS == 1 && cls <= 3);  // PFT-017 S1: a 256-row unit\'s contiguous 9216 B stage into the X slot\'s upper half\n    const uint32_t wbytes = two ? WSLOT : (ts1_m256 ? WST2 : WST);\n    const uint32_t xbytes = two ? 2 * box : box;\n    constexpr size_t wstep = two ? WSLOT : WST2;\n    const int nwt2 = mode ? 16 : 32;  // 256-row units per expert\n    const uint8_t* wb = mode ? p.w2 : p.w13;\n    const uint8_t* wsrc = (two || ts1_m256) ? wb + (size_t)(ch.x * nwt2 + wt) * NKS * WST2\n                                            : wb + (size_t)(ch.x * nwt2 + (wt >> 1)) * NKS * WST2 + (wt & 1) * WST;\n#else\n    constexpr uint32_t wbytes = two ? WSLOT : WST;\n    const uint32_t xbytes = two ? 2 * box : box;\n    constexpr size_t wstep = two ? WSLOT : WST2;\n    const int nwt2 = mode ? 16 : 32;  // 256-row units per expert\n    const uint8_t* wb = mode ? p.w2 : p.w13;\n    const uint8_t* wsrc = two ? wb + (size_t)(ch.x * nwt2 + wt) * NKS * WST2\n                              : wb + (size_t)(ch.x * nwt2 + (wt >> 1)) * NKS * WST2 + (wt & 1) * WST;\n#endif\n    if (mode) {  // W2: the chunk\'s inter rows are complete once all its W13 tiles have published\n      const int need_dn = (R4_HOT1X > 0 && TS == 1 && ch.z > 256) ? (2 * PER13) : PER13;\n#ifdef PF30_WATCHDOG\n      for (uint32_t i = 0; ld_acquire(p.dn + c) < need_dn; ++i) {\n        __nanosleep(64);\n        if (i >= PF30_WD_SPINS) pf30_wd_fail("dn", (uint32_t)c, (uint32_t)ld_acquire(p.dn + c));\n      }\n#else\n      while (ld_acquire(p.dn + c) < need_dn) __nanosleep(64);\n#endif\n      fence_proxy_async_global();\n    }\n    int tn = 0;\n    const int r8p = (r8f >> 8) & 7;  // PFT-068b: piece r8p (1 .. R8Q) streams the stages [r8k0, r8k1) only\n    const int r8k0 = r8p ? (r8p - 1) * (nst / PF68_R8Q) : 0, r8k1 = r8p ? r8k0 + nst / PF68_R8Q : nst;\n    static_assert(NKS / 2 / PF68_R8Q >= 8, "a piece draws its next tile 8 stages before its end");\n    for (int ks = r8k0; ks < r8k1; ++ks, ++s) {\n      if (ks == r8k1 - 8) tn = atomicAdd(p.ws + ctr, 1);  // the next tile, drawn early: its round trip hides behind 8 stages\n      const int slot = (int)(s % NST);\n      if (s >= (uint32_t)NST) mbar_wait(EMPTY + slot * 8, ((s / NST) - 1) & 1);\n      const bool htail_p = (R4_HOT1X > 0) && (TS == 1) && (ch.z > 256);\n      mbar_expect_tx(FULL + slot * 8, wbytes + xbytes + (htail_p ? 4096u : 0u));\n#if PFT17_S1\n      const uint32_t wdst = ts1_m256 ? (sb + OFF_X + slot * Lay<TS>::XSTT + 16384u) : (sb + Lay<TS>::OFF_WT + slot * Lay<TS>::WSS);\n      bulk_g2s(wdst, wsrc + (size_t)ks * wstep, wbytes, FULL + slot * 8);\n#else\n      bulk_g2s(sb + Lay<TS>::OFF_WT + slot * Lay<TS>::WSS, wsrc + (size_t)ks * wstep, wbytes, FULL + slot * 8);\n#endif\n      if (two) {\n        tma2d(sb + OFF_X + slot * Lay<TS>::XSTT, map, FULL + slot * 8, ks * 2 * KS, ch.y);\n        tma2d(sb + OFF_X + slot * Lay<TS>::XSTT + box, map, FULL + slot * 8, ks * 2 * KS + KS, ch.y);\n      } else {\n        tma2d(sb + OFF_X + slot * Lay<TS>::XSTT, map, FULL + slot * 8, ks * KS, ch.y);\n        if (htail_p) {\n          const CUtensorMap* map_t = mode ? &tm.h[0] : &tm.x[0];\n          tma2d(sb + Lay<TS>::OFF_XT + slot * 4096u, map_t, FULL + slot * 8, ks * KS, ch.y + 256);\n        }\n      }\n    }\n    t = tn;\n  }\n}\n\n// PFT-189: native exp2 in cold epilogue; x>87 underflow cannot change 1+exp(-x).\ntemplate <int N>\nDEV float pft222_epi_silu(float x) {\n  if constexpr (N <= 256) {\n    float e;\n    const float v = x * -1.4426950408889634f;\n    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(v));\n    return __fdividef(x, 1.f + e);\n  } else return silu(x);\n}\n// epilogue (pft508_v7_pf2\'s, out explicit, no SSP): MODE 0 = SwiGLU -> inter, MODE 1 = y\ntemplate <int MODE, int N>\nDEV void fepi(__nv_bfloat16* out, const float (&acc)[N / 2], const uint32_t stg, const int wb, const int rbase, const int n,\n              const float gs, const int w, const int lane) {\n  if constexpr (MODE == 0 && N == 8) {\n    const int j0 = wb * 64 + w * 8;\n    const float g0 = acc[0] * gs, g1 = acc[1] * gs;\n    const float u0 = acc[2] * gs, u1 = acc[3] * gs;\n    const uint32_t v0 = pack2(pft222_epi_silu<N>(g0) * u0, pft222_epi_silu<N>(g1) * u1);\n    stsm_x1_t(stg + (lane & 7) * 16, v0);\n    __syncwarp();\n    if (lane < n) {\n      const uint4 val = lds128(stg + lane * 16);\n      *reinterpret_cast<uint4*>(out + (size_t)(rbase + lane) * KDIM + j0) = val;\n    }\n    __syncwarp();\n    return;\n  } else if constexpr (MODE == 0 && N == 16) {\n    const int j0 = wb * 64 + w * 8;\n    uint32_t v[2];\n#pragma unroll\n    for (int u = 0; u < 2; ++u) {\n      const float g0 = acc[4 * u] * gs, g1 = acc[4 * u + 1] * gs;\n      const float u0 = acc[4 * u + 2] * gs, u1 = acc[4 * u + 3] * gs;\n      v[u] = pack2(pft222_epi_silu<N>(g0) * u0, pft222_epi_silu<N>(g1) * u1);\n    }\n    stsm_x2_t(stg + (lane & 15) * 16, v[0], v[1]);\n    __syncwarp();\n    if (lane < n) {\n      const uint4 val = lds128(stg + lane * 16);\n      *reinterpret_cast<uint4*>(out + (size_t)(rbase + lane) * KDIM + j0) = val;\n    }\n    __syncwarp();\n    return;\n  } else if constexpr (MODE == 1 && N == 8) {\n    const int c0 = wb * 128 + w * 16;\n    const int mi = lane >> 3, rr = lane & 7;\n    const int hf = mi & 1;\n    const uint32_t sta = (lane < 16) ? (stg + rr * 32 + ((hf ^ ((rr >> 2) & 1)) << 4)) : stg;\n    const int ql = lane >> 1, qh = lane & 1;\n    const uint32_t lda = stg + ql * 32 + ((qh ^ ((ql >> 2) & 1)) << 4);\n    const uint32_t v0 = pack2(acc[0] * gs, acc[1] * gs);\n    const uint32_t v1 = pack2(acc[2] * gs, acc[3] * gs);\n    stsm_x2_t(sta, v0, v1);\n    __syncwarp();\n    if (ql < n) {\n      const uint4 val = lds128(lda);\n      *reinterpret_cast<uint4*>(out + (size_t)(rbase + ql) * KDIM + c0 + 8 * qh) = val;\n    }\n    __syncwarp();\n    return;\n  }\n  if (MODE == 0) {\n    const int j0 = wb * 64 + w * 8;\n#pragma unroll\n    for (int jp = 0; jp < N / 32; ++jp) {\n      uint32_t v[4];\n#pragma unroll\n      for (int u = 0; u < 4; ++u) {\n        const int i = jp * 4 + u;\n        const float g0 = acc[4 * i] * gs, g1 = acc[4 * i + 1] * gs;\n        const float u0 = acc[4 * i + 2] * gs, u1 = acc[4 * i + 3] * gs;\n        v[u] = pack2(pft222_epi_silu<N>(g0) * u0, pft222_epi_silu<N>(g1) * u1);\n      }\n      stsm_x4_t(stg + lane * 16, v[0], v[1], v[2], v[3]);\n      __syncwarp();\n      const int route = jp * 32 + lane;\n      if (route < n) {\n        const uint4 val = lds128(stg + lane * 16);\n        *reinterpret_cast<uint4*>(out + (size_t)(rbase + route) * KDIM + j0) = val;\n      }\n      __syncwarp();\n    }\n  } else {\n    const int c0 = wb * 128 + w * 16;\n    const int mi = lane >> 3, rr = lane & 7;\n    const int rl = 8 * (mi >> 1) + rr, hf = mi & 1;\n    const uint32_t sta = stg + rl * 32 + ((hf ^ ((rl >> 2) & 1)) << 4);\n    const int ql = lane >> 1, qh = lane & 1;\n    const uint32_t lda = stg + ql * 32 + ((qh ^ ((ql >> 2) & 1)) << 4);\n#pragma unroll\n    for (int jp = 0; jp < N / 16; ++jp) {\n      const int i0 = 2 * jp, i1 = 2 * jp + 1;\n      const uint32_t v0 = pack2(acc[4 * i0] * gs, acc[4 * i0 + 1] * gs);\n      const uint32_t v1 = pack2(acc[4 * i0 + 2] * gs, acc[4 * i0 + 3] * gs);\n      const uint32_t v2 = pack2(acc[4 * i1] * gs, acc[4 * i1 + 1] * gs);\n      const uint32_t v3 = pack2(acc[4 * i1 + 2] * gs, acc[4 * i1 + 3] * gs);\n      stsm_x4_t(sta, v0, v1, v2, v3);\n      __syncwarp();\n      const int route = jp * 16 + ql;\n      if (route < n) {\n        const uint4 val = lds128(lda);\n        *reinterpret_cast<uint4*>(out + (size_t)(rbase + route) * KDIM + c0 + 8 * qh) = val;\n      }\n      __syncwarp();\n    }\n  }\n}\n\n// PF-006 (TS 1): the tile\'s output staged as TMA store boxes: sub-tile (c >> 3) = 64 columns, [256 routes][128 B] with the 128-byte\n// swizzle (16-byte chunk c & 7 of route r at chunk (c & 7) ^ (r & 7)).\n// PF-030 (HWE): the consumers stage bf16(acc x gs) only (PF-006\'s W2 packing, for W13 too): W2 as PF-006 (warp w owns chunks 2w, 2w + 1 = y columns\n// 16 w .. 16 w + 15 of the tile); W13 with the gate rows (hf 0) in sub-tile 0 and the up rows (hf 1) in sub-tile 1, chunk w = inter\n// columns 8 w .. 8 w + 7, so the helpers\' SwiGLU unit (route r, chunk c) reads gate and up at the same offset in the two sub-tiles and\n// writes its result over the gate chunk: the TMA store layout of the {64 columns, n routes} inter box, with no hazard between units.\nconstexpr int SUBT = 256 * 128;\ntemplate <int N>\nDEV void fstage_h(const float (&acc)[N / 2], const uint32_t ctile, const float gs, const int w, const int lane, const int mode) {\n  const int mi = lane >> 3, rr = lane & 7;\n  const int rl = 8 * (mi >> 1) + rr, hf = mi & 1;\n  const int cc = mode == 0 ? (hf << 3) | w : 2 * w + hf;\n  const uint32_t a0 = ctile + (cc >> 3) * SUBT + rl * 128 + (((cc & 7) ^ (rl & 7)) << 4);\n#pragma unroll\n  for (int jp = 0; jp < N / 16; ++jp) {\n    const int i0 = 2 * jp, i1 = 2 * jp + 1;\n    const uint32_t v0 = pack2(acc[4 * i0] * gs, acc[4 * i0 + 1] * gs);\n    const uint32_t v1 = pack2(acc[4 * i0 + 2] * gs, acc[4 * i0 + 3] * gs);\n    const uint32_t v2 = pack2(acc[4 * i1] * gs, acc[4 * i1 + 1] * gs);\n    const uint32_t v3 = pack2(acc[4 * i1 + 2] * gs, acc[4 * i1 + 3] * gs);\n    stsm_x4_t(a0 + jp * 16 * 128, v0, v1, v2, v3);\n  }\n}\nDEV void fence_proxy_async_smem() { asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory"); }\nDEV void tma_store2d(const CUtensorMap* map, uint32_t src, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\\n"\n               ::"l"(map), "r"(src), "r"(c0), "r"(c1) : "memory");\n}\nDEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory"); }\nDEV void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory"); }\nDEV void bulk_wait0() { asm volatile("cp.async.bulk.wait_group 0;\\n" ::: "memory"); }\n// PF-030 (r44 plan HWE): the producer warpgroup\'s warps 1-3 (threads 32..127, 40 registers; thread 0 stays the TMA producer) finish every\n// TS 1 tile off the consumers\' critical path. sfull: one arrival per consumer warp per job (and for the end marker, entry x < 0); sempty:\n// helper 0, once the job\'s staging has been read. W13: SwiGLU per 16-byte unit (route r, chunk c) = 8 x silu(gate) x up in FP32 from the\n// staged bf16 gate / up (SGLang\'s numerics: Marlin\'s bf16 gate / up, silu_and_mul\'s FP32 math, bf16 out), written over the gate chunk; the\n// first na = 32 floor(n / 32) routes leave by ONE TMA store (a {64, na} box of tm.h), the n - na <= 31 others by coalesced 16-byte stores\n// (4 whole 128-byte rows per warp instruction); then the publish: the TMA part\'s wait_group 0 + fence.proxy.async.global and the stores\'\n// fence.proxy.async.global + barrier before helper 0\'s release add on dn[chunk] (PF-005 / PF-006\'s two protocols). W2: helper 0 issues\n// the TMA stores of the first na routes (two {64, na} boxes of tm.y) at once, the helpers copy the other routes out meanwhile.\n// (v2) Two SwiGLU units in flight per helper thread; the exit waits only for the TMA\'s reads of the staging.\nDEV void bar_helpers() { asm volatile("bar.sync 2, 96;\\n" ::: "memory"); }\nDEV uint32_t swiglu2(const uint32_t g, const uint32_t u) {\n  const float2 gf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&g));\n  const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u));\n  return pack2(silu(gf.x) * uf.x, silu(gf.y) * uf.y);\n}\nDEV int4 swiglu4(const uint4 g, const uint4 u) {\n  return make_int4((int)swiglu2(g.x, u.x), (int)swiglu2(g.y, u.y), (int)swiglu2(g.z, u.z), (int)swiglu2(g.w, u.w));\n}\nDEV void fhelper(const FP& p, const FMaps& tm, uint8_t* smem) {\n  using LY = Lay<1>;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t SFULL = sb + LY::OFF_BAR + (2 * NS + 4) * 8, SEMPTY = SFULL + 8;\n  const uint32_t ctile = sb + LY::OFF_STG;\n  const int ht = (int)threadIdx.x - 32;  // 0 .. 95\n  for (uint32_t u = 0;; ++u) {\n#if PFT53_HSLEEP\n    for (;;) {  // PFT-053 M5: a sleeping poll for the next job (R5 c-claude s256) instead of the try_wait spin\n      uint32_t ok;\n      asm volatile("{\\n .reg .pred q;\\n mbarrier.test_wait.parity.shared::cta.b64 q, [%1], %2;\\n selp.u32 %0, 1, 0, q;\\n}\\n"\n                   : "=r"(ok) : "r"(SFULL), "r"(u & 1) : "memory");\n      if (ok) break;\n      __nanosleep(PFT53_HSLEEP);\n    }\n#else\n    mbar_wait(SFULL, u & 1);\n#endif\n    const uint4 d = lds128(sb + LY::OFF_DESC);\n    const int ex = (int)d.x;\n    if (ex < 0) break;\n    const int mode = (ex >> 5) & 1, chunk = ex >> 6, wt = (int)d.y, rbase = (int)d.z, n = (int)(d.w & 0xFFFFu);\n    const int na = n & ~31;  // routes stored by TMA\n    if (mode == 0) {\n      // One unit per helper thread fits the smaller producer register allocation.\n      const int nu = n * 8;\n#pragma unroll 1\n      for (int q = ht; q < nu; q += 96) {\n        const int r = q >> 3, c = q & 7;\n        const uint32_t a = ctile + r * 128 + ((c ^ (r & 7)) << 4);\n        const uint4 g = lds128(a), v = lds128(a + SUBT);\n        const int4 o = swiglu4(g, v);\n        if (r < na) sts128(a, o);\n        else *reinterpret_cast<int4*>(p.inter + (size_t)(rbase + r) * KDIM + wt * 64 + c * 8) = o;\n      }\n      fence_proxy_async_smem();                 // the in-place results -> the TMA store (async proxy)\n      if (na < n) fence_proxy_async_global();   // the 16-byte stores -> the W2 tiles\' TMA loads (as fpublish)\n      bar_helpers();\n      if (ht == 0) {\n        if (na > 0) {  // (TS 1 chunks have n >= 65: always; kept for any class split)\n          tma_store2d(&tm.h[(na >> 5) - 1], ctile, wt * 64, rbase);\n          bulk_commit();\n          bulk_wait_read0();\n        }\n        mbar_arrive(SEMPTY);\n        if (na > 0) {\n          bulk_wait0();\n          fence_proxy_async_global();\n        }\n        red_release_add(p.dn + chunk, 1);\n      }\n    } else {\n      if (ht == 0 && na > 0) {\n        tma_store2d(&tm.y[(na >> 5) - 1], ctile, wt * 128, rbase);\n        tma_store2d(&tm.y[(na >> 5) - 1], ctile + SUBT, wt * 128 + 64, rbase);\n        bulk_commit();\n      }\n#pragma unroll 1\n      for (int q = na * 16 + ht; q < n * 16; q += 96) {\n        const int r = q >> 4, cc = q & 15;\n        const uint4 v = lds128(ctile + (cc >> 3) * SUBT + r * 128 + (((cc & 7) ^ (r & 7)) << 4));\n        *reinterpret_cast<uint4*>(p.y + (size_t)(rbase + r) * KDIM + wt * 128 + cc * 8) = v;\n      }\n      bar_helpers();\n      if (ht == 0) {\n        if (na > 0) bulk_wait_read0();\n        mbar_arrive(SEMPTY);\n      }\n    }\n  }\n  // the CTA may exit once its last TMA stores have READ the staging (CUTLASS\'s tma_store_wait): their global writes complete with the grid\n  // (y is read only by the combine, after TS 2 has waited for this grid; the W13 stores were completed above for the publish). Waiting for\n  // the writes here held the SM ~2 us longer, and TS 2\'s CTA (205 KB of smem) cannot start on it before this one has exited.\n  if (ht == 0) bulk_wait_read0();\n}\n\n// the four k16 A fragments of one 64-k stage of a warp\'s 16-row slice (pft508_v7_pf2\'s decode)\nDEV void fdec4(const uint4 cw, const uint2 sw, const uint32_t m16, uint32_t (&F)[4][4]) {\n#if R4_A1M\n  const uint32_t ma1 = m16 * 0x108u + 4u;\n  decode_a1(cw.x, scale_bits(sw.x, 0, m16), F[0], ma1);\n  decode_a1(cw.y, scale_bits(sw.x, 1, m16), F[1], ma1);\n  decode_a1(cw.z, scale_bits(sw.y, 0, m16), F[2], ma1);\n  decode_a1(cw.w, scale_bits(sw.y, 1, m16), F[3], ma1);\n#else\n  decode(cw.x, scale_bits(sw.x, 0, m16), F[0]);\n  decode(cw.y, scale_bits(sw.x, 1, m16), F[1]);\n  decode(cw.z, scale_bits(sw.y, 0, m16), F[2]);\n  decode(cw.w, scale_bits(sw.y, 1, m16), F[3]);\n#endif\n}\n\n// after a W13 tile\'s epilogue: publish its inter rows to the W2 tiles (TMA, async proxy, other SMs)\nDEV void fpublish(const FP& p, const int chunk, const int w, const int lane) {\n  fence_proxy_async_global();\n  bar_consumers();\n  if (w == 0 && lane == 0) red_release_add(p.dn + chunk, 1);\n}\n\ntemplate <int N, int MB>\nDEV void frun_tile(const FP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, const uint32_t tqi,\n                   uint32_t& ue) {\n  constexpr int NR = N / 2;\n  using LY = Lay<MB == 1 ? 1 : 2>;\n  constexpr int NST = LY::NST;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + LY::OFF_BAR, EMPTY = FULL + NST * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wofs = sb + LY::OFF_WT + w * 512 + lane * 16;\n  const uint32_t sofs = sb + LY::OFF_WT + WCODE + w * 64 + g * 8;\n#if R4_SHFL4\n  const uint32_t sh_off = (uint32_t)((lane & 2) << 1), sh_psel = 0x4240u + (uint32_t)(lane & 1) * 0x0101u;\n#endif\n  float acc0[NR], acc1[MB == 2 ? NR : 1];\n#pragma unroll\n  for (int i = 0; i < NR; ++i) acc0[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < (MB == 2 ? NR : 1); ++i) acc1[i] = 0.f;\n  int prev = -1;\n  uint32_t fa[MB][4][4], fb[MB][4][4];\n#if R4_SHFL4\n#define R4_FDEC_CALL(CW, SADDR, FOUT) fdec4_shfl((CW), (SADDR), sh_off, sh_psel, m16, (FOUT))\n#else\n#define R4_FDEC_CALL(CW, SADDR, FOUT) do { const uint2 sw = lds64(SADDR); fdec4((CW), sw, m16, (FOUT)); } while (0)\n#endif\n#define PF2_SUB(F, SLOT, WOFF, XOFF)                                                                     \\\n  {                                                                                                      \\\n    _Pragma("unroll") for (int h = 0; h < MB; ++h) {                                                     \\\n      const uint4 cw = lds128(wofs + (SLOT) * LY::WSS + (WOFF) + h * WST);                               \\\n      R4_FDEC_CALL(cw, sofs + (SLOT) * LY::WSS + (WOFF) + h * WST, F[h]);                                \\\n    }                                                                                                    \\\n    wgmma_fence();                                                                                       \\\n    const uint64_t d = desc_sw128(sb + OFF_X + (SLOT) * LY::XSTT + (XOFF));                              \\\n    _Pragma("unroll") for (int st = 0; st < 4; ++st) {                                                   \\\n      wgmma_rs<N>(acc0, F[0][st], d + 2 * st);                                                           \\\n      if constexpr (MB == 2) wgmma_rs<N>(acc1, F[MB - 1][st], d + 2 * st);                               \\\n    }                                                                                                    \\\n    wgmma_commit();                                                                                      \\\n  }\n#define PF2_RELEASE_PREV()                                                                               \\\n  if (prev >= 0) {                                                                                       \\\n    __syncwarp();                                                                                        \\\n    if (lane == 0) mbar_arrive(EMPTY + prev * 8);                                                        \\\n  }\n  if constexpr (MB == 2) {\n    for (int ks = 0; ks < NKS / 2; ++ks) {\n      const int slot = (int)(s % NST);\n      mbar_wait(FULL + slot * 8, (s / NST) & 1);\n      PF2_SUB(fa, slot, 0, 0)\n      wgmma_wait<1>();\n      PF2_RELEASE_PREV()\n      PF2_SUB(fb, slot, WST2, N * 128)\n      wgmma_wait<1>();\n      prev = slot;\n      ++s;\n    }\n  } else {\n    for (int ks = 0; ks < NKS; ks += 2) {\n      {\n        const int slot = (int)(s % NS);\n        mbar_wait(FULL + slot * 8, (s / NS) & 1);\n        PF2_SUB(fa, slot, 0, 0)\n        wgmma_wait<1>();\n        PF2_RELEASE_PREV()\n        prev = slot;\n        ++s;\n      }\n      {\n        const int slot = (int)(s % NS);\n        mbar_wait(FULL + slot * 8, (s / NS) & 1);\n        PF2_SUB(fb, slot, 0, 0)\n        wgmma_wait<1>();\n        PF2_RELEASE_PREV()\n        prev = slot;\n        ++s;\n      }\n    }\n  }\n#undef PF2_SUB\n#undef PF2_RELEASE_PREV\n  wgmma_wait<0>();\n  fence_acc(acc0);\n  if constexpr (MB == 2) fence_acc(acc1);\n  __syncwarp();\n  if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n  const int e = ent.x & 31, mode = (ent.x >> 5) & 1, chunk = ent.x >> 6;\n  const int wt = ent.y, rbase = ent.z, n = ent.w & 0xFFFF;\n  const uint32_t stg = sb + LY::OFF_STG + w * LY::STGW;\n  if constexpr (MB == 1) {\n    // PF-030 (HWE): once the helpers have released the previous job\'s staging, stage bf16(acc x gs) (W13: gate / up; W2: y), fence it for\n    // the TMA store (W2 reads it directly; the W13 helpers fence their own results), then ONE sfull arrival per warp (8 per job); warp 0\n    // writes the job\'s entry first. The SwiGLU, the stores and the W13 publish are the helper warps\' (fhelper). wt / rbase / n / chunk\n    // travel in the entry.\n    const uint32_t ctile = sb + LY::OFF_STG;\n    const uint32_t SFULL = sb + LY::OFF_BAR + (2 * NS + 4) * 8, SEMPTY = SFULL + 8;\n    if (ue > 0) mbar_wait(SEMPTY, (ue - 1) & 1);\n    fstage_h<N>(acc0, ctile, __ldcg(mode == 0 ? p.g13 + e : p.g2 + e), w, lane, mode);\n    if (mode == 1) fence_proxy_async_smem();\n    __syncwarp();\n    if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, ent);\n    if (lane == 0) mbar_arrive(SFULL);\n    ++ue;\n  } else\n  if (mode == 0) {\n    const float gs = __ldcg(p.g13 + e);\n    if constexpr (MB == 2) {\n      fepi<0, N>(p.inter, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n      fepi<0, N>(p.inter, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n    } else {\n      fepi<0, N>(p.inter, acc0, stg, wt, rbase, n, gs, w, lane);\n    }\n    fpublish(p, chunk, w, lane);\n  } else {\n    const float gs = __ldcg(p.g2 + e);\n    if constexpr (MB == 2) {\n      fepi<1, N>(p.y, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n      fepi<1, N>(p.y, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n    } else {\n      fepi<1, N>(p.y, acc0, stg, wt, rbase, n, gs, w, lane);\n    }\n  }\n}\n\n\n// PFT-068b split helpers (SP instance only)\n// zero this W13 tile\'s 1/32 of its chunk\'s split slot (16 routes x KDIM FP32): 512 float4 per tile, 2 per consumer thread\nDEV void pf68_zero(float* slot, const int wt, const int w, const int lane) {\n  float4* b = reinterpret_cast<float4*>(slot) + wt * 512 + w * 32 + lane;\n  b[0] = make_float4(0.f, 0.f, 0.f, 0.f);\n  b[256] = make_float4(0.f, 0.f, 0.f, 0.f);\n}\nDEV void pf68_red4(float* a, const float (&x)[4]) {\n  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"l"(a), "f"(x[0]), "f"(x[1]), "f"(x[2]), "f"(x[3]) : "memory");\n}\n// 4x4 transpose over lane bits 2..3 (k = (lane >> 2) & 3): in, lane k holds row k\'s values of the 4 routes j; out, route k\'s 4 rows\nDEV void pf68_t4(float (&x)[4], const int k) {\n  const bool hi = k & 2, od = k & 1;\n  float s0 = hi ? x[0] : x[2], s1 = hi ? x[1] : x[3];\n  float r0 = __shfl_xor_sync(0xffffffffu, s0, 8), r1 = __shfl_xor_sync(0xffffffffu, s1, 8);\n  if (hi) { x[0] = r0; x[1] = r1; } else { x[2] = r0; x[3] = r1; }\n  s0 = od ? x[0] : x[1];\n  s1 = od ? x[2] : x[3];\n  r0 = __shfl_xor_sync(0xffffffffu, s0, 4);\n  r1 = __shfl_xor_sync(0xffffffffu, s1, 4);\n  if (od) { x[0] = r0; x[2] = r1; } else { x[1] = r0; x[3] = r1; }\n}\n// a K-piece\'s partial W2 tile (frun_mma\'s m16n8 fragments, warp w: y columns 256 wt + 128 A + 16 w + row) -> red.add into the slot,\n// one 16-byte vector per (route, 4 consecutive columns)\ntemplate <int ANR>\nDEV void pf68_red(float* slot, const float (&acc0)[ANR], const float (&acc1)[ANR], const int wt, const int n, const int w, const int lane) {\n  const int k = (lane >> 2) & 3;\n  const int route = 8 * (k >> 1) + 2 * (lane & 3) + (k & 1);\n  float* rowp = slot + (size_t)route * KDIM + 256 * wt + 16 * w + 4 * (lane >> 4);\n#pragma unroll\n  for (int A = 0; A < 2; ++A) {\n#pragma unroll\n    for (int R = 0; R < 2; ++R) {\n      float x[4];\n#pragma unroll\n      for (int j = 0; j < 4; ++j) {\n        const int i = (j >> 1) * 4 + 2 * R + (j & 1);  // fragment element of route 8 (j >> 1) + 2 (lane & 3) + (j & 1), row 8 R + g\n        x[j] = i < ANR ? (A ? acc1[i < ANR ? i : 0] : acc0[i < ANR ? i : 0]) : 0.f;\n      }\n      pf68_t4(x, k);\n      if (route < n) pf68_red4(rowp + 128 * A + 8 * R, x);\n    }\n  }\n}\ntemplate <int NT, int SP = 0, int PC = 0>\nDEV void frun_mma(const FP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, const uint32_t tqi) {\n  constexpr int NST = Lay<2>::NST;\n  constexpr int EN = (R4_SMLEAN == 1) ? (8 * NT) : 32;\n  constexpr int ANR = EN / 2;\n  constexpr uint32_t XBOX = (R4_SMLEAN == 1) ? ((uint32_t)(8 * NT) * 128u) : (32u * 128u);\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + Lay<2>::OFF_BAR, EMPTY = FULL + NST * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n#if R4_A1M\n  const uint32_t ma1 = m16 * 0x108u + 4u;\n#endif\n  const uint32_t wofs = sb + Lay<2>::OFF_WT + w * 512 + lane * 16;\n  const uint32_t sofs = sb + Lay<2>::OFF_WT + WCODE + w * 64 + g * 8;\n#if R4_SHFL4\n  const uint32_t sh_off = (uint32_t)((lane & 2) << 1), sh_psel = 0x4240u + (uint32_t)(lane & 1) * 0x0101u;\n#endif\n  const int lt = lane & 7, lh = (lane >> 3) & 1, lp = lane >> 4;\n  float acc0[ANR], acc1[ANR];\n#pragma unroll\n  for (int i = 0; i < ANR; ++i) acc0[i] = acc1[i] = 0.f;\n  for (int ks = 0; ks < (PC ? NKS / 2 / PF68_R8Q : NKS / 2); ++ks) {\n    const uint32_t si = PC ? s + ks : s;\n    const int slot = (int)(si % NST);\n    mbar_wait(FULL + slot * 8, (si / NST) & 1);\n#pragma unroll\n    for (int j = 0; j < 2; ++j) {\n#if R4_SHFL4 || R4_A1M\n      const uint4 cw0 = lds128(wofs + slot * WSLOT + j * WST2);\n      const uint4 cw1 = lds128(wofs + slot * WSLOT + j * WST2 + WST);\n#if R4_SHFL4\n      const uint32_t sm0 = scale_lane1(sofs + slot * WSLOT + j * WST2, sh_off, sh_psel, m16);\n      const uint32_t sm1 = scale_lane1(sofs + slot * WSLOT + j * WST2 + WST, sh_off, sh_psel, m16);\n#else\n      const uint2 sw0 = lds64(sofs + slot * WSLOT + j * WST2);\n      const uint2 sw1 = lds64(sofs + slot * WSLOT + j * WST2 + WST);\n#endif\n      const uint32_t xb = sb + OFF_X + slot * Lay<2>::XSTT + j * XBOX;\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t f0[4], f1[4];\n        const uint32_t q0 = st == 0 ? cw0.x : st == 1 ? cw0.y : st == 2 ? cw0.z : cw0.w;\n        const uint32_t q1 = st == 0 ? cw1.x : st == 1 ? cw1.y : st == 2 ? cw1.z : cw1.w;\n#if R4_SHFL4\n        const uint32_t sc0 = sm0;\n        const uint32_t sc1 = sm1;\n#else\n        const uint32_t sc0 = scale_bits(st < 2 ? sw0.x : sw0.y, st & 1, m16);\n        const uint32_t sc1 = scale_bits(st < 2 ? sw1.x : sw1.y, st & 1, m16);\n#endif\n#if R4_A1M\n        decode_a1(q0, sc0, f0, ma1);\n        decode_a1(q1, sc1, f1, ma1);\n#else\n        decode(q0, sc0, f0);\n        decode(q1, sc1, f1);\n#endif\n#else\n      const uint4 cw0 = lds128(wofs + slot * WSLOT + j * WST2);\n      const uint2 sw0 = lds64(sofs + slot * WSLOT + j * WST2);\n      const uint4 cw1 = lds128(wofs + slot * WSLOT + j * WST2 + WST);\n      const uint2 sw1 = lds64(sofs + slot * WSLOT + j * WST2 + WST);\n      const uint32_t xb = sb + OFF_X + slot * Lay<2>::XSTT + j * XBOX;\n#pragma unroll\n      for (int st = 0; st < 4; ++st) {\n        uint32_t f0[4], f1[4];\n        const uint32_t q0 = st == 0 ? cw0.x : st == 1 ? cw0.y : st == 2 ? cw0.z : cw0.w;\n        const uint32_t q1 = st == 0 ? cw1.x : st == 1 ? cw1.y : st == 2 ? cw1.z : cw1.w;\n        decode(q0, scale_bits(st < 2 ? sw0.x : sw0.y, st & 1, m16), f0);\n        decode(q1, scale_bits(st < 2 ? sw1.x : sw1.y, st & 1, m16), f1);\n#endif\n        const uint32_t chh = (uint32_t)(((2 * st + lh) ^ lt) << 4);\n        if (NT == 1) {\n          uint32_t b0, b1;\n          ldsm_x2(b0, b1, xb + lt * 128 + chh);\n          mma16816(acc0, f0, b0, b1);\n          mma16816(acc1, f1, b0, b1);\n        } else {\n#pragma unroll\n          for (int hb = 0; hb < NT / 2; ++hb) {\n            uint32_t b[4];\n            ldsm_x4(b, xb + (16 * hb + 8 * lp + lt) * 128 + chh);\n            mma16816(acc0 + 8 * hb, f0, b[0], b[1]);\n            mma16816(acc1 + 8 * hb, f1, b[0], b[1]);\n            mma16816(acc0 + 8 * hb + 4, f0, b[2], b[3]);\n            mma16816(acc1 + 8 * hb + 4, f1, b[2], b[3]);\n          }\n        }\n      }\n    }\n    __syncwarp();\n    if (lane == 0) mbar_arrive(EMPTY + slot * 8);\n    if constexpr (!PC) ++s;\n  }\n  if constexpr (PC) {\n    static_assert((NKS / 2 - NKS / 2 / PF68_R8Q) % (2 * NST) == 0, "a piece must leave the ring where a whole tile does");\n    s += NKS / 2;\n  }\n  const int r8s = SP ? ((ent.y >> 12) & 3) : 0;  // PFT-068b: split slot + 1\n  const int e = ent.x & 31, mode = (ent.x >> 5) & 1, chunk = ent.x >> 6;\n  const int wt = SP ? (ent.y & 255) : ent.y, rbase = ent.z, n = ent.w & 0xFFFF;\n  const uint32_t stg = sb + Lay<2>::OFF_STG + w * Lay<2>::STGW;\n  if (mode == 0) {\n    const float gs = __ldcg(p.g13 + e);\n    fepi<0, EN>(p.inter, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n    fepi<0, EN>(p.inter, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n    if (SP && r8s) pf68_zero(p.scr + (size_t)(r8s - 1) * 16 * KDIM, wt, w, lane);  // ordered before the pieces by the publish\n    fpublish(p, chunk, w, lane);\n  } else if constexpr (PC) {  // PFT-068b: the piece\'s FP32 partials (no scale: the combine applies gs once to the sum)\n    pf68_red<ANR>(p.scr + (size_t)(r8s - 1) * 16 * KDIM, acc0, acc1, wt, n, w, lane);\n  } else {\n    const float gs = __ldcg(p.g2 + e);\n    fepi<1, EN>(p.y, acc0, stg, 2 * wt, rbase, n, gs, w, lane);\n    fepi<1, EN>(p.y, acc1, stg, 2 * wt + 1, rbase, n, gs, w, lane);\n  }\n}\n\n\n#if PFT17_S1\n// PFT-017 s1_ts1_hwe (R01-c-gemini 3.3): a cls-3 (N128) chunk\'s tile is one 256-row weight unit (MB 2, KCOM 2: one commit per 32 k);\n// its 9216 B weight stage sits in the upper half of the X slot ([16384, 25600): a 128-route box fills only [0, 16384)); the two\n// 128-row halves are staged one after the other into the HWE staging as the jobs 2 wt and 2 wt + 1 (the helpers\' dn publish: 64 per\n// W13 chunk, as with 128-row tiles). Same k order per accumulator as frun_tile<128, 1>: bitwise its outputs.\ntemplate <int N>\nDEV void frun_tile_ts1_m256_k32(const FP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, uint32_t& ue) {\n  constexpr int NR = N / 2;\n  using LY = Lay<1>;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t FULL = sb + LY::OFF_BAR, EMPTY = FULL + NS * 8;\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wbase = sb + OFF_X + 16384u;\n  const uint32_t wofs2 = wbase + w * 512 + lane * 16;\n  const uint32_t sofs2 = wbase + WCODE + w * 64 + g * 8;\n#if R4_SHFL4\n  const uint32_t sh_off2 = (uint32_t)((lane & 2) << 1), sh_psel2 = 0x4240u + (uint32_t)(lane & 1) * 0x0101u;\n#endif\n  float acc0[NR], acc1[NR];\n#pragma unroll\n  for (int i = 0; i < NR; ++i) {\n    acc0[i] = 0.f;\n    acc1[i] = 0.f;\n  }\n  int prev = -1;\n  uint32_t fa[2][2][4], fb[2][2][4];\n  for (int ks = 0; ks < NKS; ++ks) {\n    const int slot = (int)(s % NS);\n    mbar_wait(FULL + slot * 8, (s / NS) & 1);\n#if R4_SHFL4 || R4_A1M\n    uint4 cw[2];\n#if R4_SHFL4\n    uint32_t sm_s1[2];\n#else\n    uint2 sw[2];\n#endif\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      cw[h] = lds128(wofs2 + slot * XST + h * WST);\n#if R4_SHFL4\n      sm_s1[h] = scale_lane1(sofs2 + slot * XST + h * WST, sh_off2, sh_psel2, m16);\n      const uint32_t s0 = sm_s1[h];\n      const uint32_t s1 = sm_s1[h];\n#else\n      sw[h] = lds64(sofs2 + slot * XST + h * WST);\n      const uint32_t s0 = scale_bits(sw[h].x, 0, m16);\n      const uint32_t s1 = scale_bits(sw[h].x, 1, m16);\n#endif\n#if R4_A1M\n      const uint32_t ma1_a = m16 * 0x108u + 4u;\n      decode_a1(cw[h].x, s0, fa[h][0], ma1_a);\n      decode_a1(cw[h].y, s1, fa[h][1], ma1_a);\n#else\n      decode(cw[h].x, s0, fa[h][0]);\n      decode(cw[h].y, s1, fa[h][1]);\n#endif\n    }\n#else\n    uint4 cw[2];\n    uint2 sw[2];\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      cw[h] = lds128(wofs2 + slot * XST + h * WST);\n      sw[h] = lds64(sofs2 + slot * XST + h * WST);\n      decode(cw[h].x, scale_bits(sw[h].x, 0, m16), fa[h][0]);\n      decode(cw[h].y, scale_bits(sw[h].x, 1, m16), fa[h][1]);\n    }\n#endif\n    const uint64_t d = desc_sw128(sb + OFF_X + slot * XST);\n    wgmma_fence();\n#pragma unroll\n    for (int st = 0; st < 2; ++st) {\n      wgmma_rs<N>(acc0, fa[0][st], d + 2 * st);\n      wgmma_rs<N>(acc1, fa[1][st], d + 2 * st);\n    }\n    wgmma_commit();\n    wgmma_wait<1>();\n    if (prev >= 0) {\n      __syncwarp();\n      if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n    }\n#if R4_SHFL4 || R4_A1M\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n#if R4_SHFL4\n      const uint32_t s2 = sm_s1[h];\n      const uint32_t s3 = sm_s1[h];\n#else\n      const uint32_t s2 = scale_bits(sw[h].y, 0, m16);\n      const uint32_t s3 = scale_bits(sw[h].y, 1, m16);\n#endif\n#if R4_A1M\n      const uint32_t ma1_b = m16 * 0x108u + 4u;\n      decode_a1(cw[h].z, s2, fb[h][0], ma1_b);\n      decode_a1(cw[h].w, s3, fb[h][1], ma1_b);\n#else\n      decode(cw[h].z, s2, fb[h][0]);\n      decode(cw[h].w, s3, fb[h][1]);\n#endif\n    }\n#else\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      decode(cw[h].z, scale_bits(sw[h].y, 0, m16), fb[h][0]);\n      decode(cw[h].w, scale_bits(sw[h].y, 1, m16), fb[h][1]);\n    }\n#endif\n    wgmma_fence();\n#pragma unroll\n    for (int st = 0; st < 2; ++st) {\n      wgmma_rs<N>(acc0, fb[0][st], d + 4 + 2 * st);\n      wgmma_rs<N>(acc1, fb[1][st], d + 4 + 2 * st);\n    }\n    wgmma_commit();\n    wgmma_wait<1>();\n    prev = slot;\n    ++s;\n  }\n  wgmma_wait<0>();\n  fence_acc(acc0);\n  fence_acc(acc1);\n  __syncwarp();\n  if (lane == 0) mbar_arrive(EMPTY + prev * 8);\n  const int e = ent.x & 31, mode = (ent.x >> 5) & 1;\n  const int wt = ent.y;\n  const uint32_t SFULL = sb + LY::OFF_BAR + (2 * NS + 4) * 8, SEMPTY = SFULL + 8;\n  const uint32_t ctile = sb + LY::OFF_STG;\n  const float gs = __ldcg(mode == 0 ? p.g13 + e : p.g2 + e);\n  if (ue > 0) mbar_wait(SEMPTY, (ue - 1) & 1);\n  fstage_h<N>(acc0, ctile, gs, w, lane, mode);\n  if (mode == 1) fence_proxy_async_smem();\n  __syncwarp();\n  if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, make_int4(ent.x, 2 * wt, ent.z, ent.w));\n  if (lane == 0) mbar_arrive(SFULL);\n  ++ue;\n  mbar_wait(SEMPTY, (ue - 1) & 1);\n  fstage_h<N>(acc1, ctile, gs, w, lane, mode);\n  if (mode == 1) fence_proxy_async_smem();\n  __syncwarp();\n  if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, make_int4(ent.x, 2 * wt + 1, ent.z, ent.w));\n  if (lane == 0) mbar_arrive(SFULL);\n  ++ue;\n}\n#endif\n\n#if R4_HOT1X > 0\nDEV void frun_hot1x_256_32(const FP& p, uint8_t* smem, uint32_t& s, const int4 ent, const int w, const int lane, uint32_t& ue) {\n  using LY = Lay<1>;\n  const uint32_t sb = smem_u32(smem);\n  const int g = lane >> 2;\n  const uint32_t m16 = *reinterpret_cast<volatile const uint32_t*>(&g_pf2_mul16);\n  const uint32_t wofs = sb + LY::OFF_WT + w * 512 + lane * 16;\n  const uint32_t sofs = sb + LY::OFF_WT + WCODE + w * 64 + g * 8;\n#if R4_HOT1X == 2\n  const int lt_h = lane & 7, lh_h = (lane >> 3) & 1, lp_h = lane >> 4;\n#endif\n  float acc0[128], acc_t[16];\n#pragma unroll\n  for (int i = 0; i < 128; ++i) acc0[i] = 0.f;\n#pragma unroll\n  for (int i = 0; i < 16; ++i) acc_t[i] = 0.f;\n  uint32_t fa[2][4], fb[2][4];\n  const uint32_t s0 = s, s_end = s0 + NKS;\n#pragma unroll 1\n  for (; s < s_end; ++s) {\n    const uint32_t slot = s & 3u;\n    mbar_wait(sb + LY::OFF_BAR + slot * 8u, (s >> 2) & 1u);\n    {\n      const uint2 cw0 = lds64(wofs + slot * LY::WSS);\n      const uint32_t sw0 = lds32(sofs + slot * LY::WSS);\n#if R4_A1M\n      const uint32_t ma1 = m16 * 0x108u + 4u;\n      decode_a1(cw0.x, scale_bits(sw0, 0, m16), fa[0], ma1);\n      decode_a1(cw0.y, scale_bits(sw0, 1, m16), fa[1], ma1);\n#else\n      decode(cw0.x, scale_bits(sw0, 0, m16), fa[0]);\n      decode(cw0.y, scale_bits(sw0, 1, m16), fa[1]);\n#endif\n    }\n    wgmma_fence();\n#pragma unroll\n    for (int st = 0; st < 2; ++st) {\n      wgmma_rs<256>(acc0, fa[st], desc_sw128(sb + OFF_X + slot * LY::XSTT) + 2 * st);\n#if R4_HOT1X == 1\n      wgmma_rs<32>(acc_t, fa[st], desc_sw128(sb + LY::OFF_XT + slot * 4096u) + 2 * st);\n#endif\n    }\n    wgmma_commit();\n#if R4_HOT1X == 2\n    {\n      const uint32_t xbt = sb + LY::OFF_XT + slot * 4096u;\n#pragma unroll\n      for (int st = 0; st < 2; ++st) {\n        const uint32_t chh = (uint32_t)(((2 * st + lh_h) ^ lt_h) << 4);\n#pragma unroll\n        for (int hb = 0; hb < 2; ++hb) {\n          uint32_t bt[4];\n          ldsm_x4(bt, xbt + (16 * hb + 8 * lp_h + lt_h) * 128 + chh);\n          mma16816(acc_t + 8 * hb, fa[st], bt[0], bt[1]);\n          mma16816(acc_t + 8 * hb + 4, fa[st], bt[2], bt[3]);\n        }\n      }\n    }\n#endif\n    wgmma_wait<1>();\n    if (s > s0) {\n      __syncwarp();\n      if (lane == 0) mbar_arrive(sb + (LY::OFF_BAR + 32u) + ((s - 1u) & 3u) * 8u);\n    }\n    {\n      const uint2 cw1 = lds64(wofs + slot * LY::WSS + 8u);\n      const uint32_t sw1 = lds32(sofs + slot * LY::WSS + 4u);\n#if R4_A1M\n      const uint32_t ma1 = m16 * 0x108u + 4u;\n      decode_a1(cw1.x, scale_bits(sw1, 0, m16), fb[0], ma1);\n      decode_a1(cw1.y, scale_bits(sw1, 1, m16), fb[1], ma1);\n#else\n      decode(cw1.x, scale_bits(sw1, 0, m16), fb[0]);\n      decode(cw1.y, scale_bits(sw1, 1, m16), fb[1]);\n#endif\n    }\n    wgmma_fence();\n#pragma unroll\n    for (int st = 0; st < 2; ++st) {\n      wgmma_rs<256>(acc0, fb[st], desc_sw128(sb + OFF_X + slot * LY::XSTT) + 4 + 2 * st);\n#if R4_HOT1X == 1\n      wgmma_rs<32>(acc_t, fb[st], desc_sw128(sb + LY::OFF_XT + slot * 4096u) + 4 + 2 * st);\n#endif\n    }\n    wgmma_commit();\n#if R4_HOT1X == 2\n    {\n      const uint32_t xbt = sb + LY::OFF_XT + slot * 4096u;\n#pragma unroll\n      for (int st = 2; st < 4; ++st) {\n        const uint32_t chh = (uint32_t)(((2 * st + lh_h) ^ lt_h) << 4);\n#pragma unroll\n        for (int hb = 0; hb < 2; ++hb) {\n          uint32_t bt[4];\n          ldsm_x4(bt, xbt + (16 * hb + 8 * lp_h + lt_h) * 128 + chh);\n          mma16816(acc_t + 8 * hb, fb[st - 2], bt[0], bt[1]);\n          mma16816(acc_t + 8 * hb + 4, fb[st - 2], bt[2], bt[3]);\n        }\n      }\n    }\n#endif\n    wgmma_wait<1>();\n  }\n  wgmma_wait<0>();\n  fence_acc(acc0);\n  fence_acc(acc_t);\n  __syncwarp();\n  if (lane == 0) mbar_arrive(sb + (LY::OFF_BAR + 32u) + ((s - 1u) & 3u) * 8u);\n  const int e = ent.x & 31, mode = (ent.x >> 5) & 1;\n  const int wt = ent.y, rbase = ent.z, rem_t = (ent.w >> 24) & 0x3F;\n  const uint32_t SFULL = sb + LY::OFF_BAR + (2 * LY::NST + 4) * 8, SEMPTY = SFULL + 8;\n  const uint32_t ctile = sb + LY::OFF_STG;\n  const float gs = __ldcg(mode == 0 ? p.g13 + e : p.g2 + e);\n  if (ue > 0) mbar_wait(SEMPTY, (ue - 1) & 1);\n  fstage_h<256>(acc0, ctile, gs, w, lane, mode);\n  if (mode == 1) fence_proxy_async_smem();\n  __syncwarp();\n  if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, make_int4(ent.x, wt, rbase, 256));\n  if (lane == 0) mbar_arrive(SFULL);\n  ++ue;\n  mbar_wait(SEMPTY, (ue - 1) & 1);\n  fstage_h<32>(acc_t, ctile, gs, w, lane, mode);\n  if (mode == 1) fence_proxy_async_smem();\n  __syncwarp();\n  if (w == 0 && lane == 0) sts128(sb + LY::OFF_DESC, make_int4(ent.x, wt, rbase + 256, rem_t));\n  if (lane == 0) mbar_arrive(SFULL);\n  ++ue;\n}\n#endif\ntemplate <int TS, int SP = 0>\nDEV void fconsumer(const FP& p, uint8_t* smem, const int wgc) {\n  const int q = (threadIdx.x >> 5) & 3, lane = threadIdx.x & 31, w = wgc * 4 + q;\n  const uint32_t sb = smem_u32(smem);\n  const uint32_t TFULL = sb + Lay<TS>::OFF_BAR + 2 * Lay<TS>::NST * 8, TEMPTY = TFULL + 16;\n  uint32_t s = 0, tq = 0, ue = 0;\n  while (true) {\n    const uint32_t qs = tq & 1;\n    mbar_wait(TFULL + qs * 8, (tq >> 1) & 1);\n    const uint4 eu = lds128(sb + Lay<TS>::OFF_TQ + qs * 16);\n    __syncwarp();\n    if (lane == 0) mbar_arrive(TEMPTY + qs * 8);\n    ++tq;\n    const int4 ent = make_int4((int)eu.x, (int)eu.y, (int)eu.z, (int)eu.w);\n    if (ent.x < 0) {\n      if constexpr (TS == 1) {  // the end marker for the helper warps, once they have released the last job\'s staging: like every job,\n                                // ONE sfull arrival PER WARP (sfull takes 8; a single arrival would leave the helpers waiting forever)\n        const uint32_t SFULL = sb + Lay<TS>::OFF_BAR + (2 * NS + 4) * 8, SEMPTY = SFULL + 8;\n        if (ue > 0) mbar_wait(SEMPTY, (ue - 1) & 1);\n        if (w == 0 && lane == 0) sts128(sb + Lay<TS>::OFF_DESC, make_int4(-1, 0, 0, 0));\n        __syncwarp();\n        if (lane == 0) mbar_arrive(SFULL);\n      }\n      break;\n    }\n#if R4_HOT1X > 0 || PFT53_CLSMASK\n    const int cls = (ent.w >> 16) & 0xFF;\n#else\n    const int cls = ent.w >> 16;\n#endif\n    if constexpr (TS == 1) {\n#if R4_HOT1X > 0\n      if (cls == 7) {\n        if ((ent.w >> 24) & 0x3F) frun_hot1x_256_32(p, smem, s, ent, w, lane, ue);\n        else frun_tile<256, 1>(p, smem, s, ent, w, lane, tq - 1, ue);\n      }\n#else\n      if (cls == 7) frun_tile<256, 1>(p, smem, s, ent, w, lane, tq - 1, ue);\n#endif\n      else if (cls == 5) frun_tile<192, 1>(p, smem, s, ent, w, lane, tq - 1, ue);\n#if PFT17_S1\n      else if (cls == 2) frun_tile_ts1_m256_k32<96>(p, smem, s, ent, w, lane, ue);\n      else frun_tile_ts1_m256_k32<128>(p, smem, s, ent, w, lane, ue);\n#else\n      else frun_tile<128, 1>(p, smem, s, ent, w, lane, tq - 1, ue);\n#endif\n    } else {\n      if (cls == 1) {\n        frun_tile<64, 2>(p, smem, s, ent, w, lane, tq - 1, ue);\n#if R4_SMLEAN == 2\n      } else if (p.small_mma && (ent.w & 0xFFFF) <= 16) {\n        frun_tile<16, 2>(p, smem, s, ent, w, lane, tq - 1, ue);\n      } else {\n#else\n      } else if (p.small_mma && (ent.w & 0xFFFF) <= 16) {\n        if constexpr (SP) {\n          if ((ent.y >> 8) & 7) {\n            if ((ent.w & 0xFFFF) <= 8) frun_mma<1, 1, 1>(p, smem, s, ent, w, lane, tq - 1);\n            else frun_mma<2, 1, 1>(p, smem, s, ent, w, lane, tq - 1);\n          } else if ((ent.w & 0xFFFF) <= 8) frun_mma<1, 1, 0>(p, smem, s, ent, w, lane, tq - 1);\n          else frun_mma<2, 1, 0>(p, smem, s, ent, w, lane, tq - 1);\n        } else {\n        if ((ent.w & 0xFFFF) <= 8) frun_mma<1, 0>(p, smem, s, ent, w, lane, tq - 1);\n        else frun_mma<2, 0>(p, smem, s, ent, w, lane, tq - 1);\n        }\n      } else {\n#endif\n        frun_tile<32, 2>(p, smem, s, ent, w, lane, tq - 1, ue);\n      }\n    }\n  }\n}\n\ntemplate <int TS, int SP = 0>\n__global__ void __launch_bounds__(NTHR, 1) pft508_v7_pf2_fgemm(const __grid_constant__ FP p, const __grid_constant__ FMaps tm) {\n  extern __shared__ uint8_t smem_raw[];\n  uint8_t* smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);\n  const uint32_t sb = smem_u32(smem);\n  if (threadIdx.x == 0) {\n    constexpr int OB = Lay<TS>::OFF_BAR;\n    constexpr int NST = Lay<TS>::NST;\n    for (int i = 0; i < NST; ++i) {\n      mbar_init(sb + OB + i * 8, 1);\n      mbar_init(sb + OB + (NST + i) * 8, 8);\n    }\n    for (int i = 0; i < 2; ++i) {\n      mbar_init(sb + OB + (2 * NST + i) * 8, 1);\n      mbar_init(sb + OB + (2 * NST + 2 + i) * 8, 8);\n    }\n    if (TS == 1) {\n      mbar_init(sb + OB + (2 * NST + 4) * 8, 8);\n      mbar_init(sb + OB + (2 * NST + 5) * 8, 1);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n    for (int i = 0; i < 8; ++i) {\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.x[i]) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.h[i]) : "memory");\n      if (TS == 1) asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.y[i]) : "memory");\n    }\n  }\n  // the first-launched tile set waits for the gather (route tables, xs); the second rides behind it (PDL: its CTAs take the SMs the first\n  // one does not use or leaves; it reads only data complete before the first one passed its wait) and waits for it at its END, so the\n  // next kernel\'s wait covers both. order 1: TS 2 first, its CTAs beyond the route kernel\'s ws[W_ACT2] leave at once (after the wait).\n  const bool first = (TS == 1) == (p.order == 0);\n  if (first) griddep_wait();\n#if PFT53_EXIT2\n  if (TS == 2 && p.order == 0) {  // PFT-053 M4: CTAs past TS 2\'s tiles (48 per chunk) leave at once; CTA 0 always stays (its end wait\n                                 // on TS 1 keeps the chain transitive even with no TS 2 chunk)\n    const int nt2 = (p.ws[W_NCH] - p.ws[W_NMID]) * 48;\n    if ((int)blockIdx.x >= (nt2 > 1 ? nt2 : 1)) return;\n  }\n#endif\n  if (TS == 2 && p.order == 1 && (int)blockIdx.x >= p.ws[W_ACT2]) {\n    return;\n  }\n  griddep_launch();\n  __syncthreads();\n  const int wg = __shfl_sync(0xffffffffu, (int)threadIdx.x >> 7, 0);\n  if (wg == 0) {\n    reg_dec<TS == 1 ? 24 : 40>();\n    if (threadIdx.x == 0) fproducer<TS, SP>(p, tm, smem);\n    else if (TS == 1 && threadIdx.x >= 32) fhelper(p, tm, smem);  // PF-030: warps 1-3 = the helper warps\n  } else {\n    reg_inc<TS == 1 ? 240 : 232>();\n    fconsumer<TS, SP>(p, smem, wg - 1);\n    // only the consumer warpgroups wait for the first-launched kernel at the end: a griddepcontrol.wait executed by the producer warp\'s\n    // idle lanes stalls the diverged producer lane too (measured: the second kernel\'s producer froze until the first kernel completed)\n    if (!first) griddep_wait();\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ PF-012: the merged / chunked router\'s routing kernels\n// SGLang\'s fused_muse_spark_routing on l = l_hi + l_lo (decode_layer\'s route_k float op for float op, validated bitwise against SGLang there and by lab/micro/pf012_multi.py\n// routecheck on real h and adversarial logits), one warp per token, + this GPU\'s local ids; both read what their predecessor wrote with PLAIN loads after griddepcontrol.wait.\nDEV float pft508_v7_pf2_ex2(float x) {\n  float r;\n  asm("ex2.approx.f32 %0, %1;" : "=f"(r) : "f"(x));\n  return r;\n}\nDEV float pft508_v7_pf2_divf(float a, float b) {\n  float r;\n  asm("div.full.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));\n  return r;\n}\nDEV float pft508_v7_pf2_tsigmoid(float x) { return pft508_v7_pf2_divf(1.0f, pft508_v7_pf2_ex2((0.0f - x) * 1.4426950408889634f) + 1.0f); }\nDEV float pft508_v7_pf2_wmax(float v) {\n#pragma unroll\n  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));\n  return v;\n}\n\n// 4 warps per CTA, one token per warp; lg: the GEMM\'s FP32 output, row stride ld; hi logits at column c0, lo logits at c0 + 256\n__global__ void __launch_bounds__(128) pft508_v7_pf2_route_logits(const float* lg, int ld, int c0, const float* __restrict__ bias, float* __restrict__ wout,\n                                                        int* __restrict__ idout, int* __restrict__ lidout, const int* __restrict__ lstart,\n                                                        float mult, float eps, int T) {\n  const int lane = threadIdx.x & 31, token = blockIdx.x * 4 + (threadIdx.x >> 5);\n  const float4 b0 = __ldg(reinterpret_cast<const float4*>(bias + lane * 4)), b1 = __ldg(reinterpret_cast<const float4*>(bias + 128 + lane * 4));\n  const int ls = *lstart;\n  griddep_wait();\n  if (token >= T) return;\n  const float* row = lg + (size_t)token * ld + c0;\n  float4 g0 = *reinterpret_cast<const float4*>(row + lane * 4), g1 = *reinterpret_cast<const float4*>(row + 128 + lane * 4);\n  {\n    const float4 h0 = *reinterpret_cast<const float4*>(row + 256 + lane * 4), h1 = *reinterpret_cast<const float4*>(row + 256 + 128 + lane * 4);\n    g0.x += h0.x; g0.y += h0.y; g0.z += h0.z; g0.w += h0.w;\n    g1.x += h1.x; g1.y += h1.y; g1.z += h1.z; g1.w += h1.w;\n  }\n  float score[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};\n  const float biased[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n  int expert[8];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    expert[j] = lane * 4 + j;\n    expert[4 + j] = 128 + lane * 4 + j;\n  }\n#pragma unroll\n  for (int s = 0; s < 8; ++s) score[s] *= mult;\n#pragma unroll\n  for (int s = 0; s < 8; ++s) score[s] = pft508_v7_pf2_tsigmoid(score[s]);\n  float key[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) key[s] = biased[s] + score[s];\n  // stable odd-even transposition sort of the lane\'s 8 slots (descending key, equal keys keep their slot = id order)\n#pragma unroll\n  for (int r = 0; r < 8; ++r) {\n#pragma unroll\n    for (int i = r % 2; i + 1 < 8; i += 2) {\n      const bool swap = key[i + 1] > key[i];\n      const float k0 = swap ? key[i + 1] : key[i];\n      const float k1 = swap ? key[i] : key[i + 1];\n      const int e0 = swap ? expert[i + 1] : expert[i];\n      const int e1 = swap ? expert[i] : expert[i + 1];\n      const float s0 = swap ? score[i + 1] : score[i];\n      const float s1 = swap ? score[i] : score[i + 1];\n      key[i] = k0; key[i + 1] = k1;\n      expert[i] = e0; expert[i + 1] = e1;\n      score[i] = s0; score[i + 1] = s1;\n    }\n  }\n  float score_sum = 0.f;\n  int out_id = 0;\n  float out_score = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const float round_max = pft508_v7_pf2_wmax(key[0]);\n    const bool is_head = key[0] == round_max;\n    unsigned owners = 0;\n#pragma unroll\n    for (int g = 1; g >= 0; --g) {\n      const unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / 128 == g);\n      owners = (m != 0u) ? m : owners;\n    }\n    const int owner = __ffs(owners) - 1;\n    const int winner = __shfl_sync(0xffffffffu, expert[0], owner);\n    const float selected = __shfl_sync(0xffffffffu, score[0], owner);\n    const bool pop = expert[0] == winner;\n#pragma unroll\n    for (int s = 0; s + 1 < 8; ++s) {\n      if (s + k <= 6) {\n        key[s] = pop ? key[s + 1] : key[s];\n        expert[s] = pop ? expert[s + 1] : expert[s];\n        score[s] = pop ? score[s + 1] : score[s];\n      }\n    }\n    score_sum += selected;\n    if (lane == k) {\n      out_id = winner;\n      out_score = selected;\n    }\n  }\n  score_sum += eps;\n  const float inv = pft508_v7_pf2_divf(1.0f, score_sum);\n  if (lane < 8) {\n    idout[token * 8 + lane] = out_id;\n    lidout[token * 8 + lane] = (out_id - ls) & 255;\n    wout[token * 8 + lane] = out_score * inv;\n  }\n  griddep_launch();\n}\n\n// PF-012 (v6c): the same routing on NP K-chunk partials of the router GEMM ([NP, T, ld] FP32, chunk p at lg + p * pstride; hi logits at column c0, lo logits at c0 + 256 of each):\n// hi = (((p0 + p1) + p2) + ...), lo likewise (a fixed order), then l = hi + lo as pft508_v7_pf2_route_logits does; the rest is that kernel\'s text. No separate sum kernel, no split-K reduce kernel:\n// the chain behind the GEMM is this one small kernel (128 threads, a few dozen registers: it fits beside a resident pooler CTA).\ntemplate <int NP>\n__global__ void __launch_bounds__(128) pft508_v7_pf2_route_logits_p(const float* lg, long pstride, int ld, int c0, const float* __restrict__ bias, float* __restrict__ wout,\n                                                          int* __restrict__ idout, int* __restrict__ lidout, const int* __restrict__ lstart,\n                                                          float mult, float eps, int T) {\n  const int lane = threadIdx.x & 31, token = blockIdx.x * 4 + (threadIdx.x >> 5);\n  const float4 b0 = __ldg(reinterpret_cast<const float4*>(bias + lane * 4)), b1 = __ldg(reinterpret_cast<const float4*>(bias + 128 + lane * 4));\n  const int ls = *lstart;\n  griddep_wait();\n  if (token >= T) return;\n  const float* row = lg + (size_t)token * ld + c0;\n  float4 a0[NP], a1[NP], h0[NP], h1[NP];\n#pragma unroll\n  for (int p = 0; p < NP; ++p) {\n    const float* rp = row + (size_t)p * pstride;\n    a0[p] = *reinterpret_cast<const float4*>(rp + lane * 4);\n    a1[p] = *reinterpret_cast<const float4*>(rp + 128 + lane * 4);\n    h0[p] = *reinterpret_cast<const float4*>(rp + 256 + lane * 4);\n    h1[p] = *reinterpret_cast<const float4*>(rp + 256 + 128 + lane * 4);\n  }\n  float4 g0 = a0[0], g1 = a1[0], l0 = h0[0], l1 = h1[0];\n#pragma unroll\n  for (int p = 1; p < NP; ++p) {\n    g0.x = __fadd_rn(g0.x, a0[p].x); g0.y = __fadd_rn(g0.y, a0[p].y); g0.z = __fadd_rn(g0.z, a0[p].z); g0.w = __fadd_rn(g0.w, a0[p].w);\n    g1.x = __fadd_rn(g1.x, a1[p].x); g1.y = __fadd_rn(g1.y, a1[p].y); g1.z = __fadd_rn(g1.z, a1[p].z); g1.w = __fadd_rn(g1.w, a1[p].w);\n    l0.x = __fadd_rn(l0.x, h0[p].x); l0.y = __fadd_rn(l0.y, h0[p].y); l0.z = __fadd_rn(l0.z, h0[p].z); l0.w = __fadd_rn(l0.w, h0[p].w);\n    l1.x = __fadd_rn(l1.x, h1[p].x); l1.y = __fadd_rn(l1.y, h1[p].y); l1.z = __fadd_rn(l1.z, h1[p].z); l1.w = __fadd_rn(l1.w, h1[p].w);\n  }\n  g0.x = __fadd_rn(g0.x, l0.x); g0.y = __fadd_rn(g0.y, l0.y); g0.z = __fadd_rn(g0.z, l0.z); g0.w = __fadd_rn(g0.w, l0.w);\n  g1.x = __fadd_rn(g1.x, l1.x); g1.y = __fadd_rn(g1.y, l1.y); g1.z = __fadd_rn(g1.z, l1.z); g1.w = __fadd_rn(g1.w, l1.w);\n  float score[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};\n  const float biased[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};\n  int expert[8];\n#pragma unroll\n  for (int j = 0; j < 4; ++j) {\n    expert[j] = lane * 4 + j;\n    expert[4 + j] = 128 + lane * 4 + j;\n  }\n#pragma unroll\n  for (int s = 0; s < 8; ++s) score[s] *= mult;\n#pragma unroll\n  for (int s = 0; s < 8; ++s) score[s] = pft508_v7_pf2_tsigmoid(score[s]);\n  float key[8];\n#pragma unroll\n  for (int s = 0; s < 8; ++s) key[s] = biased[s] + score[s];\n  // stable odd-even transposition sort of the lane\'s 8 slots (descending key, equal keys keep their slot = id order)\n#pragma unroll\n  for (int r = 0; r < 8; ++r) {\n#pragma unroll\n    for (int i = r % 2; i + 1 < 8; i += 2) {\n      const bool swap = key[i + 1] > key[i];\n      const float k0 = swap ? key[i + 1] : key[i];\n      const float k1 = swap ? key[i] : key[i + 1];\n      const int e0 = swap ? expert[i + 1] : expert[i];\n      const int e1 = swap ? expert[i] : expert[i + 1];\n      const float s0 = swap ? score[i + 1] : score[i];\n      const float s1 = swap ? score[i] : score[i + 1];\n      key[i] = k0; key[i + 1] = k1;\n      expert[i] = e0; expert[i + 1] = e1;\n      score[i] = s0; score[i + 1] = s1;\n    }\n  }\n  float score_sum = 0.f;\n  int out_id = 0;\n  float out_score = 0.f;\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const float round_max = pft508_v7_pf2_wmax(key[0]);\n    const bool is_head = key[0] == round_max;\n    unsigned owners = 0;\n#pragma unroll\n    for (int g = 1; g >= 0; --g) {\n      const unsigned m = __ballot_sync(0xffffffffu, is_head && expert[0] / 128 == g);\n      owners = (m != 0u) ? m : owners;\n    }\n    const int owner = __ffs(owners) - 1;\n    const int winner = __shfl_sync(0xffffffffu, expert[0], owner);\n    const float selected = __shfl_sync(0xffffffffu, score[0], owner);\n    const bool pop = expert[0] == winner;\n#pragma unroll\n    for (int s = 0; s + 1 < 8; ++s) {\n      if (s + k <= 6) {\n        key[s] = pop ? key[s + 1] : key[s];\n        expert[s] = pop ? expert[s + 1] : expert[s];\n        score[s] = pop ? score[s + 1] : score[s];\n      }\n    }\n    score_sum += selected;\n    if (lane == k) {\n      out_id = winner;\n      out_score = selected;\n    }\n  }\n  score_sum += eps;\n  const float inv = pft508_v7_pf2_divf(1.0f, score_sum);\n  if (lane < 8) {\n    idout[token * 8 + lane] = out_id;\n    lidout[token * 8 + lane] = (out_id - ls) & 255;\n    wout[token * 8 + lane] = out_score * inv;\n  }\n  griddep_launch();\n}\n}  // namespace pft508_v7_pf2\n\n// ------------------------------------------------------------------------------------------------ host\n#ifndef PF2_KERNELS_ONLY\nstatic PFN_cuTensorMapEncodeTiled_v12000 pft508_v7_pf2_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    void* ptr = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q));\n    TORCH_CHECK(ptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);\n  }\n  return fn;\n}\n\nstatic void pft508_v7_pf2_map(CUtensorMap* m, void* base, int64_t rows, int box_rows) {\n  const cuuint64_t dims[2] = {(cuuint64_t)pft508_v7_pf2::KDIM, (cuuint64_t)rows};\n  const cuuint64_t strides[1] = {(cuuint64_t)pft508_v7_pf2::KDIM * 2};\n  const cuuint32_t box[2] = {64, (cuuint32_t)box_rows};\n  const cuuint32_t estr[2] = {1, 1};\n  CUresult r = pft508_v7_pf2_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, base, dims, strides, box, estr,\n                            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,\n                            CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);\n}\n\nstatic cudaLaunchConfig_t pdl_cfg(dim3 grid, dim3 block, size_t smem, cudaLaunchAttribute* la, bool pdl) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = grid;\n  cfg.blockDim = block;\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  la[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = la;\n  cfg.numAttrs = pdl ? 1 : 0;\n  return cfg;\n}\n\nstatic pft508_v7_pf2::CostM pft508_v7_pf2_cost(torch::Tensor cm) {\n  TORCH_CHECK(!cm.is_cuda() && cm.scalar_type() == torch::kFloat32 && cm.numel() == 6, "cost model: 6 host floats");\n  pft508_v7_pf2::CostM c;\n  memcpy(&c, cm.data_ptr<float>(), sizeof(c));\n  return c;\n}\n\nvoid route(torch::Tensor ids, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, torch::Tensor dn, int64_t grid, torch::Tensor cm,\n           int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3(1), dim3(1024), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_route, (const int*)ids.data_ptr<int>(), (int)ids.numel(), ws.data_ptr<int>(),\n                                    rt.data_ptr<int>(), sr.data_ptr<int>(), dn.data_ptr<int>(), (int)grid, pft508_v7_pf2_cost(cm)));\n}\n\nvoid gather(torch::Tensor x, torch::Tensor ws, torch::Tensor rt, torch::Tensor xs, int64_t grid, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)grid), dim3(256), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gather, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n                                    (const int*)ws.data_ptr<int>(), (const int*)rt.data_ptr<int>(),\n                                    reinterpret_cast<__nv_bfloat16*>(xs.data_ptr())));\n}\n\nvoid gemm(int64_t mode, torch::Tensor wp, torch::Tensor gsc, torch::Tensor b, torch::Tensor out, torch::Tensor ws, int64_t nwt,\n          int64_t ctr, int64_t grid, int64_t pdl, torch::Tensor trace, int64_t var, torch::Tensor ssp, torch::Tensor pw1,\n          int64_t small_mma) {\n  TORCH_CHECK(b.size(1) == pft508_v7_pf2::KDIM && b.scalar_type() == torch::kBFloat16, "B operand");\n  static bool attr = false;\n  if (!attr) {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<1, 1, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<1, 2, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 3, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<1, 3, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n#ifdef PF2_DIAG\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 3>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::SMEM));\n#endif\n    attr = true;\n  }\n  pft508_v7_pf2::GP p;\n  p.w = wp.data_ptr<uint8_t>();\n  p.gsc = gsc.data_ptr<float>();\n  p.out = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());\n  p.ws = ws.data_ptr<int>();\n  p.nwt = (int)nwt;\n  p.ctr = (int)ctr;\n  p.trace = trace.numel() ? reinterpret_cast<long long*>(trace.data_ptr<int64_t>()) : nullptr;\n  p.ssp = ssp.numel() ? ssp.data_ptr<float>() : nullptr;\n  p.small_mma = small_mma;\n  p.pw1 = pw1.numel() ? pw1.data_ptr<float>() : nullptr;\n  pft508_v7_pf2::Maps tm;\n  for (int i = 0; i < 8; ++i) pft508_v7_pf2_map(&tm.m[i], b.data_ptr(), b.size(0), 32 * (i + 1));\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), pft508_v7_pf2::SMEM, la, pdl != 0);\n  cudaLaunchAttribute la2[1];\n  auto cfg2 = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), pft508_v7_pf2::SMEM, la2, true);  // TS 2 always rides behind TS 1\n#ifdef PF2_DIAG\n  if (var == 1) {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 1>, p, tm));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 1>, p, tm));\n    return;\n  }\n  if (var == 3) {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 3>, p, tm));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 3>, p, tm));\n    return;\n  }\n#endif\n  TORCH_CHECK(var == 0, "variant not built");\n  cudaLaunchAttribute la3[1];\n  auto cfg3 = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), pft508_v7_pf2::SMEM, la3, true);\n  if (mode == 0) {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 0>, p, tm));\n    if (PF2_TS3) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg3, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 3, 0>, p, tm));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 0>, p, tm));\n  } else {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gemm<1, 1, 0>, p, tm));\n    if (PF2_TS3) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg3, pft508_v7_pf2::pft508_v7_pf2_gemm<1, 3, 0>, p, tm));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_gemm<1, 2, 0>, p, tm));\n  }\n}\n\nvoid post(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)out.size(0)), dim3(512), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_post, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),\n                                    (const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),\n                                    (const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),\n                                    (float)eps));\n}\n\nvoid post2(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  const int T = (int)out.size(0);\n  auto cfg = pdl_cfg(dim3((unsigned)((T + 7) / 8)), dim3(256), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_post2, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),\n                                    (const int*)sr.data_ptr<int>(), (const float*)tw.data_ptr<float>(),\n                                    (const float*)pw1.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),\n                                    (float)eps, T));\n}\n\nvoid post3(torch::Tensor y, torch::Tensor ssp, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps,\n           int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)out.size(0)), dim3(512), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_post3, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()),\n                                    (const float*)ssp.data_ptr<float>(), (const int*)sr.data_ptr<int>(),\n                                    (const float*)tw.data_ptr<float>(), (const float*)pw1.data_ptr<float>(),\n                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps));\n}\n\nvoid gather_norm(torch::Tensor x, torch::Tensor wn, torch::Tensor sr, torch::Tensor xs, double eps, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  const int T = (int)x.size(0);\n  auto cfg = pdl_cfg(dim3((unsigned)((T + 7) / 8)), dim3(256), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_gather_norm, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n                                    reinterpret_cast<const __nv_bfloat16*>(wn.data_ptr()), (const int*)sr.data_ptr<int>(),\n                                    reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), (float)eps, T));\n}\n\nvoid route_logits(torch::Tensor lg, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout, torch::Tensor lidout, torch::Tensor lstart,\n                  double mult, double eps, int64_t c0, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  const int T = (int)lg.size(0);\n  TORCH_CHECK(lg.scalar_type() == torch::kFloat32 && (lg.size(1) == 4608 || lg.size(1) == 512) && lg.is_contiguous(), "route_logits: o32 [T, 4608] fp32");\n  auto cfg = pdl_cfg(dim3((unsigned)((T + 3) / 4)), dim3(128), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_route_logits, (const float*)lg.data_ptr<float>(), (int)lg.size(1), (int)c0,\n                                    (const float*)bias.data_ptr<float>(), wout.data_ptr<float>(), idout.data_ptr<int>(), lidout.data_ptr<int>(),\n                                    (const int*)lstart.data_ptr<int>(), (float)mult, (float)eps, T));\n}\n\nvoid route_logits_p(torch::Tensor lg, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout, torch::Tensor lidout, torch::Tensor lstart,\n                    double mult, double eps, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  TORCH_CHECK(lg.scalar_type() == torch::kFloat32 && lg.dim() == 3 && lg.size(2) == 512 && lg.is_contiguous(), "route_logits_p: parts [NP, T, 512] fp32");\n  const int NP = (int)lg.size(0), T = (int)lg.size(1);\n  const long pstride = (long)T * 512;\n  auto cfg = pdl_cfg(dim3((unsigned)((T + 3) / 4)), dim3(128), 0, la, pdl != 0);\n#define PF2_RLP(N)                                                                                                                                       \\\n  if (NP == N) {                                                                                                                                         \\\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_route_logits_p<N>, (const float*)lg.data_ptr<float>(), pstride, 512, 0,                             \\\n                                      (const float*)bias.data_ptr<float>(), wout.data_ptr<float>(), idout.data_ptr<int>(), lidout.data_ptr<int>(),      \\\n                                      (const int*)lstart.data_ptr<int>(), (float)mult, (float)eps, T));                                                  \\\n    return;                                                                                                                                              \\\n  }\n  PF2_RLP(2) PF2_RLP(4) PF2_RLP(8)\n#undef PF2_RLP\n  TORCH_CHECK(false, "route_logits_p: NP must be 2, 4 or 8");\n}\n\nvoid route_mc(torch::Tensor ids, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, torch::Tensor dn, torch::Tensor scratch,\n              int64_t nctas, int64_t grid, torch::Tensor cm, int64_t pdl) {\n  const int n = (int)ids.numel();\n  const int C = (int)nctas;\n  const int per_cta = (((n + C - 1) / C) + 1023) / 1024 * 1024;\n  TORCH_CHECK(scratch.numel() >= (int64_t)C * (1024 + 32), "route scratch");\n  int* cw_g = scratch.data_ptr<int>();\n  int* ct_g = cw_g + (size_t)C * 1024;\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)C), dim3(1024), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_route_count, (const int*)ids.data_ptr<int>(), n, per_cta, cw_g, ct_g));\n  cudaLaunchAttribute la2[1];\n  auto cfg2 = pdl_cfg(dim3((unsigned)C), dim3(1024), 0, la2, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_route_scatter, (const int*)ids.data_ptr<int>(), n, per_cta,\n                                    (const int*)cw_g, (const int*)ct_g, ws.data_ptr<int>(), rt.data_ptr<int>(), sr.data_ptr<int>(),\n                                    dn.data_ptr<int>(), (int)grid, pft508_v7_pf2_cost(cm)));\n}\n\nvoid fgemm(torch::Tensor w13p, torch::Tensor w2p, torch::Tensor g13, torch::Tensor g2, torch::Tensor xs, torch::Tensor inter,\n           torch::Tensor y, torch::Tensor ws, torch::Tensor dn, int64_t grid, int64_t pdl, int64_t small_mma, torch::Tensor trace,\n           int64_t order, int64_t which, int64_t sp, torch::Tensor scr) {\n  TORCH_CHECK(!sp || (order == 0 && small_mma && scr.scalar_type() == torch::kFloat32 && scr.numel() >= 3 * 16 * pft508_v7_pf2::KDIM + 12), "PFT-068b split");\n  TORCH_CHECK(xs.size(1) == pft508_v7_pf2::KDIM && inter.size(1) == pft508_v7_pf2::KDIM && xs.scalar_type() == torch::kBFloat16 &&\n              inter.scalar_type() == torch::kBFloat16, "B operands");\n  static bool attr = false;\n  if (!attr) {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_fgemm<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::Lay<1>::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_fgemm<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::Lay<2>::SMEM));\n    C10_CUDA_CHECK(cudaFuncSetAttribute(pft508_v7_pf2::pft508_v7_pf2_fgemm<2, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, pft508_v7_pf2::Lay<2>::SMEM));\n    attr = true;\n  }\n  pft508_v7_pf2::FP p;\n  p.w13 = w13p.data_ptr<uint8_t>();\n  p.w2 = w2p.data_ptr<uint8_t>();\n  p.g13 = g13.data_ptr<float>();\n  p.g2 = g2.data_ptr<float>();\n  p.inter = reinterpret_cast<__nv_bfloat16*>(inter.data_ptr());\n  p.y = reinterpret_cast<__nv_bfloat16*>(y.data_ptr());\n  p.ws = ws.data_ptr<int>();\n  p.dn = dn.data_ptr<int>();\n  p.small_mma = (int)small_mma;\n  p.order = (int)order;\n  p.trace = trace.numel() ? reinterpret_cast<long long*>(trace.data_ptr<int64_t>()) : nullptr;\n  p.scr = sp ? scr.data_ptr<float>() : nullptr;\n  pft508_v7_pf2::FMaps tm;\n  for (int i = 0; i < 8; ++i) {\n    pft508_v7_pf2_map(&tm.x[i], xs.data_ptr(), xs.size(0), 32 * (i + 1));\n    pft508_v7_pf2_map(&tm.h[i], inter.data_ptr(), inter.size(0), 32 * (i + 1));\n  }\n  for (int i = 0; i < 8; ++i) pft508_v7_pf2_map(&tm.y[i], y.data_ptr(), y.size(0), 32 * (i + 1));\n  pft508_v7_pf2::FMaps tm2 = tm;\n#if R4_SMLEAN == 1\n  pft508_v7_pf2_map(&tm2.x[6], xs.data_ptr(), xs.size(0), 8);\n  pft508_v7_pf2_map(&tm2.h[6], inter.data_ptr(), inter.size(0), 8);\n  pft508_v7_pf2_map(&tm2.x[4], xs.data_ptr(), xs.size(0), 16);\n  pft508_v7_pf2_map(&tm2.h[4], inter.data_ptr(), inter.size(0), 16);\n#elif R4_SMLEAN == 2\n  pft508_v7_pf2_map(&tm2.x[4], xs.data_ptr(), xs.size(0), 16);\n  pft508_v7_pf2_map(&tm2.h[4], inter.data_ptr(), inter.size(0), 16);\n#endif\n  cudaLaunchAttribute la[1];\n  auto cfg = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), order == 0 ? pft508_v7_pf2::Lay<1>::SMEM : pft508_v7_pf2::Lay<2>::SMEM, la, pdl != 0);\n  cudaLaunchAttribute la2[1];\n  auto cfg2 = pdl_cfg(dim3((unsigned)grid), dim3(pft508_v7_pf2::NTHR), order == 0 ? pft508_v7_pf2::Lay<2>::SMEM : pft508_v7_pf2::Lay<1>::SMEM, la2, true);\n  if (order == 0) {\n    if (which != 2) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_fgemm<1>, p, tm));\n    auto k2s = pft508_v7_pf2::pft508_v7_pf2_fgemm<2, 1>;  // PFT-068b: the split instance (T < PF33_EC_MIN_T only)\n    if (which != 1) C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, sp ? k2s : pft508_v7_pf2::pft508_v7_pf2_fgemm<2>, p, tm2));\n  } else {\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf2::pft508_v7_pf2_fgemm<2>, p, tm2));\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg2, pft508_v7_pf2::pft508_v7_pf2_fgemm<1>, p, tm));\n  }\n}\n\nstd::vector<int64_t> info() {\n  std::vector<int64_t> r;\n  cudaFuncAttributes fa;\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 0>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 0>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  r.push_back(pft508_v7_pf2::Lay<1>::SMEM);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_fgemm<1>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_fgemm<2>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf2::pft508_v7_pf2_fgemm<2, 1>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  return r;\n}\n#else\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<0, 1, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<0, 2, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<1, 1, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<1, 2, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<0, 3, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_gemm<1, 3, 0>(const __grid_constant__ pft508_v7_pf2::GP, const __grid_constant__ pft508_v7_pf2::Maps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_fgemm<1>(const __grid_constant__ pft508_v7_pf2::FP, const __grid_constant__ pft508_v7_pf2::FMaps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_fgemm<2>(const __grid_constant__ pft508_v7_pf2::FP, const __grid_constant__ pft508_v7_pf2::FMaps);\ntemplate __global__ void pft508_v7_pf2::pft508_v7_pf2_fgemm<2, 1>(const __grid_constant__ pft508_v7_pf2::FP, const __grid_constant__ pft508_v7_pf2::FMaps);\n#endif\n'

_pf2_CPP_SRC = r"""
void route(torch::Tensor ids, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, torch::Tensor dn, int64_t grid, torch::Tensor cm,
           int64_t pdl);
void gather(torch::Tensor x, torch::Tensor ws, torch::Tensor rt, torch::Tensor xs, int64_t grid, int64_t pdl);
void gemm(int64_t mode, torch::Tensor wp, torch::Tensor gsc, torch::Tensor b, torch::Tensor out, torch::Tensor ws, int64_t nwt,
          int64_t ctr, int64_t grid, int64_t pdl, torch::Tensor trace, int64_t var, torch::Tensor ssp, torch::Tensor pw1,
          int64_t small_mma);
void post3(torch::Tensor y, torch::Tensor ssp, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps,
           int64_t pdl);
void post(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t pdl);
void post2(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t pdl);
void gather_norm(torch::Tensor x, torch::Tensor wn, torch::Tensor sr, torch::Tensor xs, double eps, int64_t pdl);
void route_logits(torch::Tensor lg, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout, torch::Tensor lidout, torch::Tensor lstart,
                  double mult, double eps, int64_t c0, int64_t pdl);
void route_logits_p(torch::Tensor lg, torch::Tensor bias, torch::Tensor wout, torch::Tensor idout, torch::Tensor lidout, torch::Tensor lstart,
                    double mult, double eps, int64_t pdl);
void route_mc(torch::Tensor ids, torch::Tensor ws, torch::Tensor rt, torch::Tensor sr, torch::Tensor dn, torch::Tensor scratch,
              int64_t nctas, int64_t grid, torch::Tensor cm, int64_t pdl);
void fgemm(torch::Tensor w13p, torch::Tensor w2p, torch::Tensor g13, torch::Tensor g2, torch::Tensor xs, torch::Tensor inter,
           torch::Tensor y, torch::Tensor ws, torch::Tensor dn, int64_t grid, int64_t pdl, int64_t small_mma, torch::Tensor trace,
           int64_t order, int64_t which, int64_t sp, torch::Tensor scr);
std::vector<int64_t> info();
"""


def _pf2_wgmma_src(n):
    nreg = n // 2
    regs = ", ".join(f"%{i}" for i in range(nreg))
    outs = ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    return (f"template <> DEV void wgmma_rs<{n}>(float (&d)[{nreg}], const uint32_t (&a)[4], uint64_t b) {{\n"
            f'  asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, %{nreg + 5}, 0;\\n"\n'
            f'      "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{regs}}}, {{%{nreg}, %{nreg + 1}, %{nreg + 2}, '
            f'%{nreg + 3}}}, %{nreg + 4}, p, 1, 1, 0;\\n}}\\n"\n'
            f"      : {outs}\n"
            f'      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b), "r"(1));\n}}\n')


def _pf2_src(small=False):
    return (_pf442_small_CUDA_SRC if small else _pf2_CUDA_SRC).replace("@@WGMMA@@", "".join(_pf2_wgmma_src(n) for n in (32, 64, 96, 128, 160, 192, 224, 256)))


_pf2_EXT = {}
_pf2_EXT_LOCK = _pf2_threading.Lock()


def _pf2_build(gen=False, verbose=False, extra=()):
    key0 = (gen, tuple(extra))
    with _pf2_EXT_LOCK:
        if key0 not in _pf2_EXT:
            src = _pf2_src("-DP442_SMALL" in extra)
            flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DPF2_GEN"] if gen else []) + list(extra)
            key = _pf2_hashlib.sha1((src + _pf2_CPP_SRC + " ".join(flags)).encode()).hexdigest()[:12]
            _pf2_EXT[key0] = load_inline(name="pf006_cand_" + key, cpp_sources=_pf2_CPP_SRC, cuda_sources=src,
                                     functions=["route", "gather", "gemm", "fgemm", "post", "post2", "post3", "gather_norm", "route_mc",
                                                "route_logits", "route_logits_p", "info"], extra_cuda_cflags=flags,
                                     verbose=verbose)
    return _pf2_EXT[key0]


def _pf442_small_ext(gen):
    return _pf2_build(gen, extra=("-DP442_SMALL",))


# ------------------------------------------------------------------------------------------------------------- repack
_pf2_PLACE = {  # PFT-053 M1: PFT-004b Form A1 (R4_A1M in the pf2 source): r1 = ((q & 0x001B001B) * (m16 * 0x108 + 4)) & M, r2 / r3 rotates
    (0, 0): (15, 8, 7, 6), (0, 1): (31, 24, 23, 22),
    (1, 0): (3, 1, 0, 4), (1, 1): (19, 17, 16, 20),
    (0, 2): (18, 11, 10, 9), (0, 3): (2, 27, 26, 25),
    (1, 2): (21, 14, 13, 12), (1, 3): (5, 30, 29, 28),
}
_pf2_LPOS = [[[list(_pf2_PLACE[(hr, 2 * hk + b)]) for b in range(2)] for hk in range(2)] for hr in range(2)]


def _pf2_pack(wp, sfp):
    """Rows in packed order: codes uint8 [N, K/2], E4M3 scale bytes uint8 [N, K/16] -> uint8 [N/128, K/64, 4608] (a lossless
    bit permutation: per (128-row tile, 64-k stage) 4096 B of code words [8 warps][32 lanes][4 k16 steps] then 512 B of scale
    words [8 warps][8 g][2 words: bytes (step 2p, row g), (2p + 1, g), (2p, g + 8), (2p + 1, g + 8)])."""
    n, k = wp.shape[0], wp.shape[1] * 2
    dev = wp.device
    codes = torch.stack((wp & 15, wp >> 4), dim=-1).reshape(n, k)
    codes ^= ((sfp >> 7).to(torch.uint8).repeat_interleave(16, dim=1) << 3)  # negative scale: sign into its 16 codes
    codes = codes.reshape(n, k // 64, 4, 2, 4, 2).permute(0, 1, 4, 3, 2, 5).contiguous().reshape(n, k)
    c6 = codes.reshape(n // 128, 8, 2, 8, k // 64, 4, 2, 4, 2).to(torch.int64)  # wt w hr g ks st hk c b
    del codes
    pos = torch.tensor(_pf2_LPOS, dtype=torch.int64, device=dev)
    word = None
    for bi, sh in enumerate((3, 2, 1, 0)):
        part = ((c6 >> sh) & 1) << pos[..., bi].reshape(1, 1, 2, 1, 1, 1, 2, 1, 2)
        word = part if word is None else word | part
        del part
    del c6
    word = word.sum(dim=(2, 6, 8))
    word = word.permute(0, 3, 1, 2, 5, 4).contiguous()       # wt ks w g c st
    word = torch.where(word >= 2 ** 31, word - 2 ** 32, word).to(torch.int32)
    codes_b = word.view(torch.uint8).reshape(n // 128, k // 64, 4096)
    s = sfp.reshape(n // 128, 8, 2, 8, k // 64, 2, 2).permute(0, 4, 1, 3, 5, 2, 6).contiguous()  # wt ks w g p hr sh
    blk = torch.cat((codes_b, s.reshape(n // 128, k // 64, 512)), dim=2)  # [128-row block][ks][4608]
    # 256-row tiles: [n / 256][ks][2 blocks][4608] (block 2 t + h); a 128-row block's stage is 4608 contiguous bytes at stride 9216
    return blk.view(n // 256, 2, k // 64, 4608).permute(0, 2, 1, 3).contiguous()


def _pf2_perm13(n_inter, dev):
    """Packed W13 row -> original row: tile wt, warp w, h (gate / up), g -> inter column 64 wt + 8 w + g."""
    pr = torch.arange(2 * n_inter, device=dev)
    wt, rem = pr // 128, pr % 128
    w, r16 = rem // 16, rem % 16
    return (r16 // 8) * n_inter + wt * 64 + w * 8 + (r16 % 8)


def _pf2_fast_scales(sf_u8):
    e = (sf_u8 >> 3) & 15
    return bool(((sf_u8 & 0x80) == 0).all()) and bool((e != 0).all()) and bool((sf_u8 != 0x7F).all())


def _pf2_prepare_moe(weights, start=0, count=32, build_ext=True):
    """weights: w13 uint8 [E, 8192, 2048], w13_sf e4m3 [E, 8192, 256], w13_gs fp32 [E], w2 [E, 4096, 2048], w2_sf, w2_gs,
    post_expert_norm bf16 [4096]. Pure-data state (tensors, ints, bools)."""
    sl = slice(start, start + count)
    sf13 = weights["w13_sf"][sl].view(torch.uint8)
    sf2 = weights["w2_sf"][sl].view(torch.uint8)
    gen = not (_pf2_fast_scales(sf13) and _pf2_fast_scales(sf2))
    th = None
    if build_ext:
        th = _pf2_threading.Thread(target=_pf2_build, args=(gen,))
        th.start()
    dev = weights["w13"].device
    p13 = _pf2_perm13(weights["w13"].shape[1] // 2, dev)
    p13 = (p13 // 64) * 64 + 16 * ((p13 & 7) // 2) + (p13 & 8) + 2 * ((p13 & 63) // 16) + (p13 & 1)
    w13p = torch.stack([_pf2_pack(weights["w13"][start + e][p13], sf13[e][p13]) for e in range(count)])
    w2p = torch.stack([_pf2_pack(weights["w2"][start + e], sf2[e]) for e in range(count)])
    state = {
        "w13p": w13p, "w2p": w2p, "gen": bool(gen),
        "g13": (weights["w13_gs"][sl].float() * 128.0).contiguous(),
        "g2": (weights["w2_gs"][sl].float() * 128.0).contiguous(),
        "pw1": (weights["post_expert_norm"].float() + 1.0).contiguous(),
        "grid": torch.cuda.get_device_properties(dev).multi_processor_count,
    }
    if th is not None:
        th.join()
        _pf2_build(gen)  # the cached module, or the _pf2_build's error raised here (inside prepare)
    torch.cuda.synchronize()
    return state


# PFT-054: the exponent placement of the big-M MoE's operands (state only: the pf2 kernels are unchanged). A power-of-two move between the
# activations / block scales and the FP32 global scales is exact (BF16 / E4M3 normal-range scaling, FP32 accumulators scale with it), so the
# outputs stay bitwise; it changes which exponent-field bits the tensor cores toggle (decoded e2m1 x s x 2^-7 values straddle 2.0).
PF54_B = 2     # pf2's xs = bf16(rmsnorm(p) (1 + w)) x 2^-PF54_B through an exact BF16 copy of the norm weight; the W13 global scales x 2^PF54_B
PF54_A = 0     # INTEGRATE-11: off (v3 measured 6). The a6 arm only fires when every block scale is >= 1.0 (the generator's [8, 448] range; real
               # checkpoints and --wide-scales fall back), so its ~+0.07% is tied to the weight generator. 0 builds pft054_v1's b2 state exactly.
               # 6: every pf2 E4M3 block-scale byte's exponent field - PF54_A (W13 and W2), the expert's FP32 global scale x 2^PF54_A: all 32 experts of both
               # matrices or none (a weight set where any expert cannot take it exactly runs PF54_B alone; a mixed state was never measured)
PF54_B_A = 4   # the activation shift used with PF54_A (a6b4 measured best; a6 with b2 was not)
PF54_W2K = 0   # an extra W2-only shift (the same per-expert rule)


def _pf54_ok(wp, g, k):
    """Per expert: can every E4M3 block-scale byte of the packed copy wp [E, ..., 4608] take exponent field - k exactly (every field stays >= 1, no NaN
    byte 0x7F / 0xFF) with g x 2^k finite and nonzero?"""
    out = []
    for e in range(wp.shape[0]):
        s = wp[e][..., 4096:]
        ok = int(((s >> 3) & 15).min()) >= k + 1 and not bool(((s & 0x7F) == 0x7F).any())
        out.append(bool(ok and bool(torch.isfinite(g[e] * 2.0 ** k)) and float(g[e]) != 0.0))
    return out


def _pf54_shift(wp, g, k):
    """In place: expert e's E4M3 block-scale bytes in the packed copy wp [E, ..., 4608] (bytes 4096.. of every stage) get exponent field - k and
    g[e] x 2^k: the decoded weights and the accumulators scale by 2^-k exactly and the global scale repays it. Per expert, k = 0 (untouched) unless
    every field stays >= 1 after the shift (a zero / subnormal byte would change value), no byte is NaN (0x7F / 0xFF) and g x 2^k stays finite.
    Returns (the new g, the per-expert shifts); every shifted expert's scales and global are checked exact against the originals."""
    g = g.clone()
    ks = []
    for e in range(wp.shape[0]):
        ke = 0
        if k > 0:
            s = wp[e][..., 4096:]
            ok = int(((s >> 3) & 15).min()) >= k + 1 and not bool(((s & 0x7F) == 0x7F).any())
            ok = ok and bool(torch.isfinite(g[e] * 2.0 ** k)) and float(g[e]) != 0.0
            if ok:
                orig = s.contiguous().view(torch.float8_e4m3fn).float()
                s.sub_(k << 3)
                assert torch.equal(s.contiguous().view(torch.float8_e4m3fn).float() * 2.0 ** k, orig), "PFT-054: inexact scale shift"
                g0 = g[e].clone()
                g[e] = g[e] * 2.0 ** k
                assert bool(g[e] * 2.0 ** -k == g0), "PFT-054: inexact global shift"
                ke = k
        ks.append(ke)
    return g.contiguous(), ks


def _pf54_apply(pf2, nw, b=None, a=None, w2k=None):
    """PFT-054 on a fresh _pf2_prepare_moe state (in place: its packed weights, new g13 / g2 tensors); nw: the bf16 (1 + pre_expert_norm).
    Returns pf2's own norm weight (bf16, nw x 2^-b, or nw itself when b = 0 or the copy would not be exact)."""
    a = PF54_A if a is None else a
    w2k = PF54_W2K if w2k is None else w2k
    if a > 0 and not (all(_pf54_ok(pf2["w13p"], pf2["g13"], a)) and all(_pf54_ok(pf2["w2p"], pf2["g2"], a + w2k))):
        a = 0  # all or none
    if b is None:
        b = PF54_B_A if a > 0 else PF54_B
    pf2["g13"], pf2["pf54_k13"] = _pf54_shift(pf2["w13p"], pf2["g13"], a)
    pf2["g2"], pf2["pf54_k2"] = _pf54_shift(pf2["w2p"], pf2["g2"], a + w2k)
    if b > 0:
        nwb = (nw.float() * 2.0 ** -b).to(torch.bfloat16).contiguous()
        g13 = (pf2["g13"] * 2.0 ** b).contiguous()
        if (torch.equal(nwb.float() * 2.0 ** b, nw.float()) and bool(torch.isfinite(g13).all())
                and torch.equal(g13 * 2.0 ** -b, pf2["g13"])):
            pf2["g13"], pf2["pf54_b"] = g13, b
            torch.cuda.synchronize()
            return nwb
    pf2["pf54_b"] = 0
    torch.cuda.synchronize()
    return nw


_pf2_NOTRACE = {}


def _pf2_notrace(dev, dtype=torch.int64):
    key = (dev, dtype)
    if key not in _pf2_NOTRACE:
        _pf2_NOTRACE[key] = torch.empty((0,), dtype=dtype, device=dev)
    return _pf2_NOTRACE[key]


ROUTE_MC_MIN_PAIRS = 16384  # pairs (tokens x 8) from which the route runs on several CTAs (count + scatter kernels)
SMALL_MMA = 1              # chunks of <= 32 routes on mma.sync (1) or on wgmma n32 (0)
POST_V2_MIN_T = 8192       # (post_mode 2) tokens from which the warp-per-token post runs
POST_MODE = 2              # 2: the moe_v15 lane's post below POST_V2_MIN_T tokens, post2 from there; 1: always the lane's post;
                           # 3 (lab only, needs -DPF2_SSP): W2 epilogue partial sums of squares + a barrier-free combine (measured slower)


# PF-005: W13 and W2 in ONE persistent kernel per tile set (pf2_fgemm: a W13 tile publishes its inter rows with a per-chunk
# completion counter, a W2 tile's producer waits for its chunk's counter before its first TMA of inter: no W13 -> W2 kernel boundary),
# else PF-002's pf2_gemm per GEMM
PF5_FUSED = True
PF5_ORDER = 0  # tile-set launch order of the fused kernels: 0 = TS 1 (128-row tiles) first, TS 2 (256-row tiles) PDL-launched behind it
# the route kernels' tile-cost model for order 1 (us per tile: TS 1 N 256 / 192 / 128, TS 2 class 0 / 1, share bias): static, unused by
# order 0 (the route kernels compute the share either way)
PF5_COST = (44.0, 34.0, 26.0, 16.0, 30.0, 1.0)
PF5_POST = "combine"  # "combine": the post-expert norm + weighted sum on the layer's Triton combine (_pf_combine_k, one program per
                       # token; the big-M y carries its expert's W2 global scale); "pf2": PF-002's post kernels
_pf5_COST_T = {}


def _pf5_cost_tensor(cost):
    """The cost model as 6 host floats (passed by value to the route kernels): a constant, made once per value."""
    key = tuple(float(c) for c in cost)
    if key not in _pf5_COST_T:
        _pf5_COST_T[key] = torch.tensor(key, dtype=torch.float32)
    return _pf5_COST_T[key]


PF9_ROUTE_SIDE = True  # PF-009: kernel_fn launches the route kernels on the router's side stream (False: in _pf2_moe, on the main stream, as pf_v5)
PF9_ROUTE_PDL = True   # the route kernels are launched with the programmatic-serialization attribute (as pf_v5's)
PF9_ROUTER_SPLIT = True  # lab option: the lo router GEMM on a second side stream, concurrent with the hi GEMM
PF9_ROUTER_FIRST = True  # lab option: the router GEMMs are captured before the pooler GEMM (they are dispatched first)
PF9_SIDE_PRIO = -1         # lab option: priority of the side streams (0 default, -1 high)

PF12_V6_MIN_T = 2560   # PF-012: from this many tokens the router is ONE N = 512 [hi; lo] GEMM (torch.mm, FP32 out) + pf2_route_logits on the side stream; logits bitwise the pair's at T 3012 / 16384
PF12_CHUNKS = 2        # PF-012 (v6c): PF2_MIN_T <= T < PF12_V6_MIN_T: the router as ONE bmm over K-chunks of h and the router (FP32 partials, no split-K reduce kernel), summed inside
PF12_CHUNKS_SMALL = 4  #   pf2_route_logits_p in a fixed order: PF12_CHUNKS_SMALL chunks below PF12_SMALL_T tokens (4 chunks = the pair's own split-K order: bitwise at T 512 / 753), PF12_CHUNKS from there
PF12_SMALL_T = 1000    #   (PF12_CHUNKS = 0: off, pf_v8's pair runs below PF12_V6_MIN_T)


# PF-033 (a): PF-032's early combine (EC). PF33_EC_MIN_T: from this many tokens (PF-032 measured the MoE block +2.6 us at T 753, -7.7 us at T 3012, -13.2 us at T 16384)
PF33_EC = True
PF33_EC_MIN_T = 2048
# PFT-068b: below PF33_EC_MIN_T tokens (shape-only gate: at T >= 2048 PF-033's early combine uses the TS 2 tail SMs) the last <= 3
# TS 2 chunks of <= 16 routes run their W2 tiles as 4 K-pieces (pf2_fgemm<2, 1>, FP32 red.add into a call-local scratch zeroed by their
# W13 tiles); the combine finalizes them (combine_sp). False: the champion's path at every T.
PF68_SPLIT = True


def _pf2_route_logits(o32, bias, local_start, state, ext=None, pdl=True, c0=0):
    """SGLang's routing of l = l_hi + l_lo (the router GEMM's FP32 output o32 [T, 512]: hi logits in columns c0 .. c0 + 255, lo logits in c0 + 256 .. c0 + 511): topk weights fp32 [T, 8],
    global ids int32 [T, 8] and this GPU's local ids ((id - local_start) mod 256) int32 [T, 8]; one kernel (pf2_route_logits)."""
    ext = ext or _pf2_build(state["gen"])
    T = o32.shape[0]
    w = torch.empty((T, 8), dtype=torch.float32, device=o32.device)
    ids = torch.empty((T, 8), dtype=torch.int32, device=o32.device)
    lid = torch.empty((T, 8), dtype=torch.int32, device=o32.device)
    ext.route_logits(o32, bias, w, ids, lid, local_start, PF_ROUTER_MULT, PF_ROUTE_EPS, c0, 1 if pdl else 0)
    return w, ids, lid


def _pf2_route_logits_p(parts, bias, local_start, state, ext=None, pdl=True):
    """pf2_route_logits on NP K-chunk partials parts [NP, T, 512] fp32 (hi logits in columns 0-255, lo in 256-511 of every chunk): the chunks are added in a fixed order
    inside the kernel (hi and lo separately, then hi + lo); same outputs as _pf2_route_logits."""
    ext = ext or _pf2_build(state["gen"])
    T = parts.shape[1]
    w = torch.empty((T, 8), dtype=torch.float32, device=parts.device)
    ids = torch.empty((T, 8), dtype=torch.int32, device=parts.device)
    lid = torch.empty((T, 8), dtype=torch.int32, device=parts.device)
    ext.route_logits_p(parts, bias, w, ids, lid, local_start, PF_ROUTER_MULT, PF_ROUTE_EPS, 1 if pdl else 0)
    return w, ids, lid


PFT17_Z1 = True  # PFT-017 Z1 (compiled in pf2 as PFT17_Z1; the route kernel gates it by n too)
PFT17_Z1_LO_T, PFT17_Z1_HI_T = 2048, 4096
PFT17_Z1_PAD = 8192  # extra xs / inter / rt rows: up to 32 x 255 rows of 256-alignment gaps


def _pft17_z1(T, mc):
    return PFT17_Z1 and mc and PFT17_Z1_LO_T <= T <= PFT17_Z1_HI_T


def _pf2_route_alloc(T, dev, grid, route_mc=None):
    """The route kernels' outputs - the chunk table / tile counters ws, the per-chunk W13 counters dn, route -> token rt, slot -> route
    sr - and the multi-CTA route's scratch, on the CURRENT stream. kernel_fn allocates them on the main stream BEFORE the side stream
    forks, so every earlier use of these blocks is ordered before the side stream's route kernels."""
    n = T * 8
    maxch = T // 32 + 64
    mc = n >= ROUTE_MC_MIN_PAIRS if route_mc is None else bool(route_mc)
    nct = min(grid, max(2, (n + 2047) // 2048)) if mc else 0
    return {"ws": torch.empty((PF2_W_CH + 4 * maxch,), dtype=torch.int32, device=dev),
            "dn": torch.empty((maxch,), dtype=torch.int32, device=dev),  # per chunk: W13 tiles done (zeroed by the route kernel)
            "rt": torch.empty((n + (PFT17_Z1_PAD if _pft17_z1(T, mc) else 0),), dtype=torch.int32, device=dev),
            "sr": torch.empty((n,), dtype=torch.int32, device=dev),
            "scratch": torch.empty((nct * (1024 + 32),), dtype=torch.int32, device=dev) if mc else None, "mc": mc, "nct": nct}


def _pf2_route_run(ids, rb, state, ext=None, pdl=True):
    """Launch the route kernel (T < 2048) or route_count + route_scatter on the CURRENT stream, into rb's buffers. Returns ids (int32,
    contiguous: a conversion, if one is needed, runs on this stream too)."""
    ext = ext or (_pf442_small_ext(state["gen"]) if PF2_MIN_T <= ids.shape[0] < (4096 if PF508_MOE else PF33_EC_MIN_T) else _pf2_build(state["gen"]))
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    pd = 1 if pdl else 0
    if rb["mc"]:
        ext.route_mc(ids, rb["ws"], rb["rt"], rb["sr"], rb["dn"], rb["scratch"], rb["nct"], state["grid"], _pf5_cost_tensor(PF5_COST), pd)
    else:
        ext.route(ids, rb["ws"], rb["rt"], rb["sr"], rb["dn"], state["grid"], _pf5_cost_tensor(PF5_COST), pd)
    return ids


def _pf2_moe(p, ids, tw, state, out=None, pdl=True, dbg=None, upto=5, ext=None, trace13=None, trace2=None, norm_w=None,
        norm_eps=1e-5, route_mc=None, post_v2=None, post_mode=None, small_mma=None, fused=None, post=None, rb=None):
    """p bf16 [T, 4096], ids int32 [T, 8] local expert ids (local iff 0 <= id < 32), tw fp32 [T, 8] -> bf16 [T, 4096].
    upto (lab timing of pipeline prefixes): 1 route, 2 + gather, 3 + W13, 4 + W2, 5 + post (the whole call).
    rb: the route buffers of a route that already ran (kernel_fn: on the side stream, joined before this call); None: route here."""
    ext = ext or (_pf442_small_ext(state["gen"]) if PF2_MIN_T <= p.shape[0] < (4096 if PF508_MOE else PF33_EC_MIN_T) else _pf2_build(state["gen"]))
    T = p.shape[0]
    n = T * 8
    dev = p.device
    routed = rb is not None
    if not routed:
        rb = _pf2_route_alloc(T, dev, state["grid"], route_mc)
    ws, dn, rt, sr = rb["ws"], rb["dn"], rb["rt"], rb["sr"]
    z1 = _pft17_z1(T, rb["mc"])  # PFT-017 Z1: aligned expert bases need the padding rows (zeroed by gather_norm_z)
    nrow = n + (PFT17_Z1_PAD if z1 else 0)
    xs = torch.empty((nrow, PF2_KDIM), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((nrow, PF2_KDIM), dtype=torch.bfloat16, device=dev)
    y = xs  # xs is dead once W13 has run
    if not p.is_contiguous():
        p = p.contiguous()
    if ids.dtype != torch.int32 or not ids.is_contiguous():
        ids = ids.to(torch.int32).contiguous()
    if tw.dtype != torch.float32 or not tw.is_contiguous():
        tw = tw.to(torch.float32).contiguous()
    pd = 1 if pdl else 0
    grid = state["grid"]
    # PF-033 (a): the early combine on the layer's MoE block (fused W13 + W2, PF-010's gather and combine) from PF33_EC_MIN_T tokens: three EC words per call (zeroed by the gather)
    ec = None
    if (PF33_EC and T >= PF33_EC_MIN_T and norm_w is not None and PF10_GATHER and PF10_COMBINE and PF5_FUSED and fused is None and PF5_ORDER == 0 and upto >= 5
            and PF5_POST == "combine" and post is None):
        ec = torch.empty((4,), dtype=torch.int32, device=dev)
    if not routed:
        _pf2_route_run(ids, rb, state, ext, pdl)
    if upto >= 2:
        if norm_w is not None:  # p is the raw pooler output: the pre-expert RMSNorm is applied while gathering
            if PF10_GATHER and z1:  # PFT-017 Z1: the same gather-norm + the CTAs zeroing the remainder chunks' gap rows of xs / inter
                _pf10_ext().gather_norm_z(p, norm_w, sr, xs, norm_eps, PF10_GN_WPC if T >= PF10_GN_BIG_T else PF10_GN_WPC_SMALL, pd,
                                          ec if ec is not None else torch.empty((0,), dtype=torch.int32, device=dev), ws, inter)
            elif PF10_GATHER:  # PF-010: one warp per token, x and the route rows in one round trip (bitwise the same rows)
                _pf10_ext().gather_norm(p, norm_w, sr, xs, norm_eps, PF10_GN_WPC if T >= PF10_GN_BIG_T else PF10_GN_WPC_SMALL, pd,
                                        ec if ec is not None else torch.empty((0,), dtype=torch.int32, device=dev))
            else:
                ext.gather_norm(p, norm_w, sr, xs, norm_eps, pd)
        else:
            ext.gather(p, ws, rt, xs, grid * 4, pd)
    pm = POST_MODE if post_mode is None else post_mode
    if post_v2 is not None:
        pm = 2 if post_v2 else 1
    if pm == 2 and post_v2 is None and T < POST_V2_MIN_T:
        pm = 1
    nf = _pf2_notrace(dev, torch.float32)
    ssp = torch.empty((n, 256), dtype=torch.float32, device=dev) if pm == 3 else nf
    fz = PF5_FUSED if fused is None else bool(fused)
    sp = False
    if fz and upto >= 3:  # W13 + W2 in one call (pf2_fgemm TS 1, then TS 2 PDL-launched behind it)
        assert pm != 3, "post v3 needs the unfused W2 epilogue"
        sp = bool(PF68_SPLIT and ec is None and T < PF33_EC_MIN_T and PF5_ORDER == 0 and upto >= 5 and PF10_COMBINE and post is None
                  and PF5_POST == "combine" and (SMALL_MMA if small_mma is None else int(small_mma)))
        scr = torch.empty((3 * 16 * PF2_KDIM + 16,), dtype=torch.float32, device=dev) if sp else _pf2_notrace(dev, torch.float32)
        fargs = (state["w13p"], state["w2p"], state["g13"], state["g2"], xs, inter, y, ws, dn, grid, pd,
                 SMALL_MMA if small_mma is None else int(small_mma), _pf2_notrace(dev) if trace13 is None else trace13, PF5_ORDER)
        if ec is None:
            ext.fgemm(*fargs, 0, 1 if sp else 0, scr)
        else:  # PF-033 (a): TS 1, the flag kernel (waits for TS 1's completion, publishes it), TS 2 (its consumers wait for the flag kernel at their end: the chain stays transitive)
            ext.fgemm(*fargs, 1, 0, scr)
            _pf10_ext().f1done(ec, pd)
            ext.fgemm(*fargs, 2, 0, scr)
    if not fz and upto >= 3:
        ext.gemm(0, state["w13p"], state["g13"], xs, inter, ws, PF2_NWT13, PF2_W_CTR13, grid, pd,
                 _pf2_notrace(dev) if trace13 is None else trace13, 0, nf, nf, SMALL_MMA if small_mma is None else int(small_mma))
    if not fz and upto >= 4:
        ext.gemm(1, state["w2p"], state["g2"], inter, y, ws, PF2_NWT2, PF2_W_CTR2, grid, pd,
                 _pf2_notrace(dev) if trace2 is None else trace2, 0, ssp, state["pw1"] if pm == 3 else nf,
                 SMALL_MMA if small_mma is None else int(small_mma))
    if out is None:
        out = torch.empty((T, PF2_KDIM), dtype=torch.bfloat16, device=dev)
    ps = PF5_POST if post is None else post
    if upto >= 5 and ps == "combine":
        # the layer's Triton combine (PF-001): out[t] = sum over the token's local slots (slot order) of tw * rmsnorm(y[route] (1 + w)),
        # FP32, bf16 out; HAS_GS False: the big-M W2 epilogue already multiplied y by the expert's W2 global scale
        if PF10_COMBINE:  # PF-010: the CUDA combine (same math, a fixed FP32 order), PDL-launched behind fgemm<2>
            if ec is not None:  # PF-033 (a): the same combine whose idle CTAs take the tokens that only touch TS 1's finished chunks before the wait (bitwise the same rows)
                _pf10_ext().combine_ec(y, sr, tw, state["pw1"], out, PF2_POST_NORM_EPS, grid * PF10_CB_CTAS, pd, _pf26_cb_rev(T), ws, ec, 0)
            elif sp:  # PFT-068b: the same combine + the split routes' finalize
                _pf10_ext().combine_sp(y, sr, tw, state["pw1"], out, PF2_POST_NORM_EPS, grid * PF10_CB_CTAS, pd, _pf26_cb_rev(T), ws, scr,
                                       state["g2"])
            else:
                _pf10_ext().combine(y, sr, tw, state["pw1"], out, PF2_POST_NORM_EPS, grid * PF10_CB_CTAS, pd, _pf26_cb_rev(T))
        else:
            _pf_combine_k[(T,)](y, sr, ids, tw, state["pw1"], state["pw1"], out, PF2_POST_NORM_EPS, H=PF2_KDIM, TOPK=8,
                                HAS_GS=False, num_warps=8)
    elif upto >= 5:
        if pm == 3:
            ext.post3(y, ssp, sr, tw, state["pw1"], out, PF2_POST_NORM_EPS, pd)
        elif pm == 2:
            ext.post2(y, sr, tw, state["pw1"], out, PF2_POST_NORM_EPS, pd)
        else:
            ext.post(y, sr, tw, state["pw1"], out, PF2_POST_NORM_EPS, pd)
    if dbg is not None:
        dbg.update(ws=ws, rt=rt, sr=sr, inter=inter, y=y, ssp=ssp, dn=dn)
    return out


# =====================================================================================================================
# PF-010: the MoE's aux kernels (the big-M path, T >= PF2_MIN_T): gather + pre-expert RMSNorm, and the post-expert norm + weighted combine
# =====================================================================================================================
# Their own small extension (the pf2 extension above is untouched). Measured on the layer's routing (lab/reports/PF-010/log.md): standalone the
# champion's gather-norm (one warp per token, 8 per CTA, 255 registers, 16 scalar weight loads + 16 KB of float weights per CTA, the x row
# loaded only once sr is known) ran at 2.0 / 3.2 / 3.6 TB/s at T 753 / 3012 / 16384 and the Triton combine (one program per token, the
# routes one after the other) at 1.9 / 3.0 / 3.3 TB/s, against 2.9 / 4.0 / 4.0 TB/s for a plain SM copy of the same bytes.
#   pf10_gather_norm: one warp per token, PF10_GN_WPC warps per CTA (all SMs busy at T 753); the token's x row, its 8 route rows and the
#     bf16 (1 + w) weights (16-byte loads, staged in smem) all in flight together (one round trip; a token without a local route reads its row
#     for nothing: ~4-11% of the tokens), then the champion's per-warp math: lane j owns the 16-byte groups j + 32 i, FP32 sum of squares in
#     the same order, rstd = rsqrt(ss / 4096 + eps), bf16(x * rstd * w): BITWISE pf2_gather_norm's rows.
#   pf10_combine: persistent, PF10_CB_CTAS CTAs per SM; per CTA a producer warp takes the CTA's tokens (c, c + G, ...; sr / tw of 4 tokens per
#     warp load, a batch ahead) and streams each local route's y row (8 KB) into an S-slot smem ring by one bulk copy, in slot order, with a
#     descriptor (token, first / last / no-route flags, route weight); the NCW consumer warps take every entry together (thread j owns the
#     16-byte groups j + 128 q): v = y (1 + w), FP32 sum of squares (fixed order: per thread, xor tree, warps 0..NCW-1), rs = rsqrt(ss / 4096
#     + eps), acc += tw (v rs) in slot order, the bf16 row stored once per token (zeros without a local route). Deterministic; the FP32 sum order
#     differs from the Triton combine's (1 bf16 ulp on some elements).
# PDL rule (PF-008): what a PDL predecessor writes (x, sr, tw, y) is read only after griddepcontrol.wait, through plain (coherent) pointers or
# the bulk-copy engine; only prepare()-time constants (the norm weights) are read before it, with __ldg.
PF10_GATHER = True    # the gather-norm below (False: pf2_gather_norm)
PF10_COMBINE = True   # the CUDA combine below (False: the Triton _pf_combine_k)
PF10_GN_WPC = 2       # gather-norm: tokens (warps) per CTA from PF10_GN_BIG_T tokens on (compiled: 2, 8)
PF10_GN_WPC_SMALL = 2  # below PF10_GN_BIG_T: with 8 per CTA the grid stays under the SM count at T < 1056, so fgemm<1> (a whole SM per CTA)
                       # can PDL-pre-launch on the SMs the gather leaves free
PF10_GN_BIG_T = 2048
PF10_CB_CTAS = 3      # combine: CTAs per SM (the kernel is built for NCW 4, S 8, 3 CTAs per SM)

_pf10_CUDA_SRC = '#define PFT53_GNZ64 0\n\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <stdint.h>\n#include <vector>\n\n#define DEV __device__ __forceinline__\n\nnamespace pft508_v7_pf10 {\nconstexpr int KDIM = 4096, ROWB = KDIM * 2, NU4 = KDIM / 8;  // a bf16 row: 8192 B = 512 16-byte groups\nconstexpr int CF_FIRST = 1, CF_LAST = 2, CF_ZERO = 4, CF_TERM = 8;\n\nDEV void griddep_wait() { asm volatile("griddepcontrol.wait;\\n" ::: "memory"); }\nDEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory"); }\nDEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nDEV void mbar_init(uint32_t bar, int cnt) {\n  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(bar), "r"(cnt) : "memory");\n}\nDEV void mbar_wait(uint32_t bar, uint32_t ph) {\n  asm volatile("{\\n .reg .pred p;\\n LAB_WAIT:\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\\n @!p bra LAB_WAIT;\\n}\\n"\n               ::"r"(bar), "r"(ph) : "memory");\n}\nDEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(bar) : "memory"); }\nDEV void mbar_arrive_tx(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"(tx) : "memory");\n}\nDEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {\n  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\\n"\n               ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");\n}\nDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory"); }\nDEV void bar_named(int id, int n) { asm volatile("bar.sync %0, %1;\\n" ::"r"(id), "r"(n) : "memory"); }\n// PF-032 (EC)\nDEV int ld_acquire(const int* p) {\n  int v;\n  asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\nDEV void st_release(int* p, int v) { asm volatile("st.release.gpu.global.b32 [%0], %1;\\n" ::"l"(p), "r"(v) : "memory"); }\nDEV void fence_proxy_async_global() { asm volatile("fence.proxy.async.global;\\n" ::: "memory"); }\nconstexpr int W_NCH = 65, W_NBIG = 69, W_CH = 128;\nconstexpr int W_NMID = 74, CF_SPLIT = 16;  // PFT-068b: TS 2\'s first chunk; a split route\'s entry  // pf2\'s route-kernel table (ws): chunk count, TS 1 chunks, chunk list (int4 each)\n\n\n// PFT-178: involution P(16s+8h+2c+b)=16c+8h+2s+b, per 64 BF16s.\n// The four 32-bit stores preserve each original adjacent BF16 pair exactly.\nDEV void pft178_kp_store(__nv_bfloat16* row, int u, uint4 v) {\n  uint32_t* d = reinterpret_cast<uint32_t*>(row) + (u >> 3) * 32;\n  const int a = 4 * (u & 1) + ((u >> 1) & 3);\n  d[a] = v.x;\n  d[8 + a] = v.y;\n  d[16 + a] = v.z;\n  d[24 + a] = v.w;\n}\n\n// ------------------------------------------------------------------------------------------------ gather + pre-expert RMSNorm\n// one warp per token (WPC per CTA): the raw pooler row x[t] (bf16) -> FP32 sum of squares -> bf16(x * rstd * w) written to each of the token\'s\n// local route rows (sr[t * 8 + k] >= 0); w = the norm\'s effective weight (1 + w), bf16. The math and the lane -> element mapping are\n// pf2_gather_norm\'s (bitwise the same rows).\ntemplate <int WPC, bool EC>\n__global__ void __launch_bounds__(WPC * 32) gather_norm_k(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ wn, const int* sr,\n                                                          __nv_bfloat16* __restrict__ xs, float eps, int T, int* __restrict__ ec) {\n  constexpr int NW = NU4 / (WPC * 32);  // weight groups per thread\n  static_assert(NU4 % (WPC * 32) == 0, "weight groups per thread");\n  __shared__ uint4 sw[NU4];\n  griddep_wait();\n  griddep_launch();\n  if (EC && blockIdx.x == 0 && threadIdx.x == 0) {  // PF-033 (PF-032): this call\'s EC words (the pf2_fgemm<1> flag, the combine\'s two token counters); only the EC instance\n    ec[0] = 0;\n    ec[1] = 0;\n    ec[2] = 0;\n  }\n  const int lane = threadIdx.x & 31;\n  const int t = blockIdx.x * WPC + (threadIdx.x >> 5);\n  const bool live = t < T;\n  // the token\'s row and route rows, then the weights (a prepare()-time constant) to smem: all loads in flight together (one round trip)\n  uint4 v[16];\n  int myr = -1;\n  if (live) {\n    const uint4* row = reinterpret_cast<const uint4*>(x + (size_t)t * KDIM) + lane;\n#pragma unroll\n    for (int j = 0; j < 16; ++j) v[j] = row[j * 32];\n    myr = lane < 8 ? sr[t * 8 + lane] : -1;\n  }\n  {\n    uint4 wv[NW];\n#pragma unroll\n    for (int k = 0; k < NW; ++k) wv[k] = __ldg(reinterpret_cast<const uint4*>(wn) + threadIdx.x + k * WPC * 32);\n#pragma unroll\n    for (int k = 0; k < NW; ++k) sw[threadIdx.x + k * WPC * 32] = wv[k];\n  }\n  __syncthreads();\n  if (!live || __ballot_sync(0xffffffffu, myr >= 0) == 0u) return;\n  float ss = 0.f;\n#pragma unroll\n  for (int j = 0; j < 16; ++j) {\n    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v[j]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      ss = fmaf(f.x, f.x, ss);\n      ss = fmaf(f.y, f.y, ss);\n    }\n  }\n#pragma unroll\n  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n  const float rstd = rsqrtf(ss * (1.f / KDIM) + eps);\n#pragma unroll\n  for (int j = 0; j < 16; ++j) {\n    const uint4 wq = sw[j * 32 + lane];\n    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wq);\n    __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&v[j]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      const float2 w = __bfloat1622float2(w2[i]);\n      h2[i] = __floats2bfloat162_rn(f.x * rstd * w.x, f.y * rstd * w.y);\n    }\n  }\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const int r = __shfl_sync(0xffffffffu, myr, k);\n    if (r >= 0) {\n      __nv_bfloat16* dst = xs + (size_t)r * KDIM;\n#pragma unroll\n      for (int j = 0; j < 16; ++j) pft178_kp_store(dst, j * 32 + lane, v[j]);\n    }\n  }\n}\n\n// PFT-017 Z1: gather_norm_k + the gap-zeroing CTAs\ntemplate <int WPC, bool EC>\n__global__ void __launch_bounds__(WPC * 32) gather_norm_zk(const __nv_bfloat16* x, const __nv_bfloat16* __restrict__ wn, const int* sr,\n                                                          __nv_bfloat16* __restrict__ xs, float eps, int T, int* __restrict__ ec,\n                                                           const int* zws, __nv_bfloat16* __restrict__ zinter) {\n  constexpr int NW = NU4 / (WPC * 32);  // weight groups per thread\n  static_assert(NU4 % (WPC * 32) == 0, "weight groups per thread");\n  __shared__ uint4 sw[NU4];\n  griddep_wait();\n  griddep_launch();\n  {  // PFT-017 Z1 (PFT-008b z2): CTAs past the gather\'s zero 4 gap rows each of xs and inter: expert e = job / 16, rows\n     // [off + cnt + r0, + 4) inside [off + cnt, off + cnt + width - rem) (width = the remainder chunk\'s box rows), every call\n    const int normal_ctas = (T + WPC - 1) / WPC;\n    if ((int)blockIdx.x >= normal_ctas) {\n      constexpr int ROWS = 4, JOBS = 64 / ROWS;\n      const int job = (int)blockIdx.x - normal_ctas;\n      const int e = job / JOBS, r0 = (job % JOBS) * ROWS;\n      const int cnt = zws[e], rem = cnt & 255;\n      // PFT-053 M3: a promoted 1..32 remainder runs as 64 + rem routes in a 128-row box: zero 64 - rem gap rows\n      const int width = rem == 0 ? 0 : rem <= 32 ? ((PFT53_GNZ64 && cnt >= 256) ? 64 : 32) : rem <= 64 ? 64 : rem <= 128 ? 128 : rem <= 192 ? 192 : 256;\n      const int nr = min(ROWS, width - rem - r0);\n      if (nr > 0) {\n        const size_t lo = (size_t)(zws[32 + e] + cnt + r0) * (KDIM / 8);\n        const int groups = nr * (KDIM / 8);\n        uint4* a = reinterpret_cast<uint4*>(xs);\n        uint4* b = reinterpret_cast<uint4*>(zinter);\n        for (int q = threadIdx.x; q < groups; q += WPC * 32) {\n          a[lo + q] = make_uint4(0, 0, 0, 0);\n          b[lo + q] = make_uint4(0, 0, 0, 0);\n        }\n      }\n      return;\n    }\n  }\n  if (EC && blockIdx.x == 0 && threadIdx.x == 0) {  // PF-033 (PF-032): this call\'s EC words (the pf2_fgemm<1> flag, the combine\'s two token counters); only the EC instance\n    ec[0] = 0;\n    ec[1] = 0;\n    ec[2] = 0;\n  }\n  const int lane = threadIdx.x & 31;\n  const int t = blockIdx.x * WPC + (threadIdx.x >> 5);\n  const bool live = t < T;\n  // the token\'s row and route rows, then the weights (a prepare()-time constant) to smem: all loads in flight together (one round trip)\n  uint4 v[16];\n  int myr = -1;\n  if (live) {\n    const uint4* row = reinterpret_cast<const uint4*>(x + (size_t)t * KDIM) + lane;\n#pragma unroll\n    for (int j = 0; j < 16; ++j) v[j] = row[j * 32];\n    myr = lane < 8 ? sr[t * 8 + lane] : -1;\n  }\n  {\n    uint4 wv[NW];\n#pragma unroll\n    for (int k = 0; k < NW; ++k) wv[k] = __ldg(reinterpret_cast<const uint4*>(wn) + threadIdx.x + k * WPC * 32);\n#pragma unroll\n    for (int k = 0; k < NW; ++k) sw[threadIdx.x + k * WPC * 32] = wv[k];\n  }\n  __syncthreads();\n  if (!live || __ballot_sync(0xffffffffu, myr >= 0) == 0u) return;\n  float ss = 0.f;\n#pragma unroll\n  for (int j = 0; j < 16; ++j) {\n    const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&v[j]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      ss = fmaf(f.x, f.x, ss);\n      ss = fmaf(f.y, f.y, ss);\n    }\n  }\n#pragma unroll\n  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);\n  const float rstd = rsqrtf(ss * (1.f / KDIM) + eps);\n#pragma unroll\n  for (int j = 0; j < 16; ++j) {\n    const uint4 wq = sw[j * 32 + lane];\n    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&wq);\n    __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&v[j]);\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      const float2 f = __bfloat1622float2(h2[i]);\n      const float2 w = __bfloat1622float2(w2[i]);\n      h2[i] = __floats2bfloat162_rn(f.x * rstd * w.x, f.y * rstd * w.y);\n    }\n  }\n#pragma unroll\n  for (int k = 0; k < 8; ++k) {\n    const int r = __shfl_sync(0xffffffffu, myr, k);\n    if (r >= 0) {\n      __nv_bfloat16* dst = xs + (size_t)r * KDIM;\n#pragma unroll\n      for (int j = 0; j < 16; ++j) pft178_kp_store(dst, j * 32 + lane, v[j]);\n    }\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ post-expert norm + weighted combine\n// out[t] = sum over the token\'s local slots k (slot order) of tw[t, k] * rmsnorm(y[sr[t, k]] * (1 + w)), FP32, bf16 out (zeros for a token\n// without a local route). y carries its expert\'s W2 global scale (the big-M W2 epilogue applied it).\ntemplate <int NCW, int S>\nstruct CbLay {\n  static constexpr int OFF_DESC = S * ROWB, OFF_RED = OFF_DESC + S * 16, OFF_BAR = OFF_RED + ((2 * NCW * 4 + 7) / 8) * 8,\n                       SMEM = OFF_BAR + 2 * S * 8;\n};\n\ntemplate <int NCW, int S, int MINB>\n__global__ void __launch_bounds__((NCW + 1) * 32, MINB)\n    combine_k(const __nv_bfloat16* y, const int* sr, const float* tw, const float* __restrict__ pw1, __nv_bfloat16* __restrict__ out,\n              float eps, int T, int rev) {\n  constexpr int NT = NCW * 32, NV = NU4 / NT;  // consumer threads; 16-byte groups per consumer thread\n  static_assert(NU4 % NT == 0, "groups per thread");\n  using L = CbLay<NCW, S>;\n  extern __shared__ __align__(128) uint8_t smem[];\n  const uint32_t sbase = smem_u32(smem);\n  int4* desc = reinterpret_cast<int4*>(smem + L::OFF_DESC);\n  float* red = reinterpret_cast<float*>(smem + L::OFF_RED);\n  const uint32_t full0 = sbase + L::OFF_BAR, empty0 = full0 + 8 * S;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  if (tid == 0) {\n    for (int i = 0; i < S; ++i) {\n      mbar_init(full0 + 8 * i, 1);      // the producer\'s arrival (+ the slot\'s bytes)\n      mbar_init(empty0 + 8 * i, NCW);   // one arrival per consumer warp\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  float w1[NV * 8];  // (1 + w) of this thread\'s columns: a prepare()-time constant\n  if (warp < NCW) {\n#pragma unroll\n    for (int q = 0; q < NV; ++q) {\n      const float4* p4 = reinterpret_cast<const float4*>(pw1 + 8 * (q * NT + tid));\n      const float4 a = __ldg(p4), b = __ldg(p4 + 1);\n      w1[8 * q + 0] = a.x; w1[8 * q + 1] = a.y; w1[8 * q + 2] = a.z; w1[8 * q + 3] = a.w;\n      w1[8 * q + 4] = b.x; w1[8 * q + 5] = b.y; w1[8 * q + 6] = b.z; w1[8 * q + 7] = b.w;\n    }\n  }\n  __syncthreads();\n  griddep_wait();\n  griddep_launch();\n  const int G = gridDim.x;\n  if (warp == NCW) {  // producer: entries in token order (c, c + G, ...), a token\'s local routes in slot order\n    const int q = lane >> 3, k = lane & 7;\n    int i = 0;\n    int tq = blockIdx.x + q * G;  // PF-026: tq is the LOGICAL token; the memory index is the token itself (rev = 0) or T - 1 - tq (the last token first)\n    int r_nx = tq < T ? sr[(rev ? T - 1 - tq : tq) * 8 + k] : -1;\n    float w_nx = tq < T ? tw[(rev ? T - 1 - tq : tq) * 8 + k] : 0.f;\n    for (int base = blockIdx.x; base < T; base += 4 * G) {\n      const int r = r_nx;\n      const float wv = w_nx;\n      tq = base + 4 * G + q * G;  // the next batch\'s route rows / weights, in flight while this batch is pushed\n      r_nx = tq < T ? sr[(rev ? T - 1 - tq : tq) * 8 + k] : -1;\n      w_nx = tq < T ? tw[(rev ? T - 1 - tq : tq) * 8 + k] : 0.f;\n      const unsigned m = __ballot_sync(0xffffffffu, r >= 0);\n      for (int qq = 0; qq < 4; ++qq) {\n        const int t = base + qq * G;\n        if (t >= T) break;\n        const unsigned mk = (m >> (8 * qq)) & 0xFFu;\n        for (int kk = 0; kk < 8; ++kk) {\n          const bool zero = mk == 0u;\n          if (!zero && !((mk >> kk) & 1u)) continue;\n          const int rr = __shfl_sync(0xffffffffu, r, 8 * qq + kk);\n          const float ww = __shfl_sync(0xffffffffu, wv, 8 * qq + kk);\n          const int fl = zero ? (CF_FIRST | CF_LAST | CF_ZERO)\n                              : (((mk & ((1u << kk) - 1u)) == 0u ? CF_FIRST : 0) | ((mk >> (kk + 1)) == 0u ? CF_LAST : 0));\n          const int s = i % S, u = i / S;\n          if (u > 0) mbar_wait(empty0 + 8 * s, (u - 1) & 1);\n          if (lane == 0) {\n            desc[s] = make_int4(rev ? T - 1 - t : t, fl, __float_as_int(ww), rr);\n            if (zero) {\n              mbar_arrive(full0 + 8 * s);\n            } else {\n              mbar_arrive_tx(full0 + 8 * s, ROWB);\n              bulk_g2s(sbase + s * ROWB, y + (size_t)rr * KDIM, ROWB, full0 + 8 * s);\n            }\n          }\n          __syncwarp();\n          ++i;\n          if (zero) break;\n        }\n      }\n    }\n    const int s = i % S, u = i / S;  // the terminator\n    if (u > 0) mbar_wait(empty0 + 8 * s, (u - 1) & 1);\n    if (lane == 0) {\n      desc[s] = make_int4(-1, CF_TERM, 0, 0);\n      mbar_arrive(full0 + 8 * s);\n    }\n    __syncwarp();\n  } else {  // consumers: every entry, all NCW warps together\n    float acc[NV * 8];\n#pragma unroll\n    for (int c = 0; c < NV * 8; ++c) acc[c] = 0.f;\n    int par = 0;\n    for (int i = 0;; ++i) {\n      const int s = i % S, u = i / S;\n      mbar_wait(full0 + 8 * s, u & 1);\n      const int4 d = desc[s];\n      if (d.y & CF_TERM) break;\n      if (d.y & CF_FIRST) {\n#pragma unroll\n        for (int c = 0; c < NV * 8; ++c) acc[c] = 0.f;\n      }\n      if (!(d.y & CF_ZERO)) {\n        const uint4* row = reinterpret_cast<const uint4*>(smem + s * ROWB);\n        uint4 yv[NV];\n#pragma unroll\n        for (int q = 0; q < NV; ++q) yv[q] = row[q * NT + tid];\n        fence_async_smem();  // this thread\'s reads of the slot are ordered before the slot\'s next bulk copy\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * s);\n        float v[NV * 8];\n        float ps = 0.f;\n#pragma unroll\n        for (int q = 0; q < NV; ++q) {\n          const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[q]);\n#pragma unroll\n          for (int e = 0; e < 4; ++e) {\n            const float2 f = __bfloat1622float2(h2[e]);\n            v[8 * q + 2 * e] = f.x * w1[8 * q + 2 * e];\n            v[8 * q + 2 * e + 1] = f.y * w1[8 * q + 2 * e + 1];\n            ps = fmaf(v[8 * q + 2 * e], v[8 * q + 2 * e], ps);\n            ps = fmaf(v[8 * q + 2 * e + 1], v[8 * q + 2 * e + 1], ps);\n          }\n        }\n#pragma unroll\n        for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);\n        if (lane == 0) red[par * NCW + warp] = ps;\n        bar_named(1, NT);\n        float ss = 0.f;\n#pragma unroll\n        for (int w = 0; w < NCW; ++w) ss += red[par * NCW + w];\n        const float rs = rsqrtf(ss * (1.f / KDIM) + eps);\n        const float twf = __int_as_float(d.z);\n#pragma unroll\n        for (int c = 0; c < NV * 8; ++c) acc[c] = fmaf(twf, v[c] * rs, acc[c]);\n        par ^= 1;\n      } else {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * s);\n      }\n      if (d.y & CF_LAST) {\n        uint4* o = reinterpret_cast<uint4*>(out + (size_t)d.x * KDIM);\n#pragma unroll\n        for (int q = 0; q < NV; ++q) {\n          uint4 pk;\n          __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&pk);\n#pragma unroll\n          for (int e = 0; e < 4; ++e) p2[e] = __floats2bfloat162_rn(acc[8 * q + 2 * e], acc[8 * q + 2 * e + 1]);\n          o[q * NT + tid] = pk;\n        }\n      }\n    }\n  }\n}\n\n// PFT-068b: combine_k + the finalize of the split routes (T < PF33_EC_MIN_T with pf2_fgemm<2, 1>)\ntemplate <int NCW, int S, int MINB>\n__global__ void __launch_bounds__((NCW + 1) * 32, MINB)\n    combine_sp_k(const __nv_bfloat16* y, const int* sr, const float* tw, const float* __restrict__ pw1, __nv_bfloat16* __restrict__ out,\n              float eps, int T, int rev, const int* ws, const float* scr, const float* __restrict__ g2) {\n  constexpr int NT = NCW * 32, NV = NU4 / NT;  // consumer threads; 16-byte groups per consumer thread\n  static_assert(NU4 % NT == 0, "groups per thread");\n  using L = CbLay<NCW, S>;\n  extern __shared__ __align__(128) uint8_t smem[];\n  const uint32_t sbase = smem_u32(smem);\n  int4* desc = reinterpret_cast<int4*>(smem + L::OFF_DESC);\n  float* red = reinterpret_cast<float*>(smem + L::OFF_RED);\n  const uint32_t full0 = sbase + L::OFF_BAR, empty0 = full0 + 8 * S;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  if (tid == 0) {\n    for (int i = 0; i < S; ++i) {\n      mbar_init(full0 + 8 * i, 1);      // the producer\'s arrival (+ the slot\'s bytes)\n      mbar_init(empty0 + 8 * i, NCW);   // one arrival per consumer warp\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  float w1[NV * 8];  // (1 + w) of this thread\'s columns: a prepare()-time constant\n  if (warp < NCW) {\n#pragma unroll\n    for (int q = 0; q < NV; ++q) {\n      const float4* p4 = reinterpret_cast<const float4*>(pw1 + 8 * (q * NT + tid));\n      const float4 a = __ldg(p4), b = __ldg(p4 + 1);\n      w1[8 * q + 0] = a.x; w1[8 * q + 1] = a.y; w1[8 * q + 2] = a.z; w1[8 * q + 3] = a.w;\n      w1[8 * q + 4] = b.x; w1[8 * q + 5] = b.y; w1[8 * q + 6] = b.z; w1[8 * q + 7] = b.w;\n    }\n  }\n  __syncthreads();\n  griddep_wait();\n  griddep_launch();\n  const int G = gridDim.x;\n  if (warp == NCW) {  // producer: entries in token order (c, c + G, ...), a token\'s local routes in slot order\n    // PFT-068b v3: the split table pf2_fgemm<2, 1> published (slot i = y rows [lo_i, lo_i + n_i), expert e_i; n_i 0: unused); one round trip\n    const int4 spc = lane < 3 ? __ldcg(reinterpret_cast<const int4*>(scr + 3 * 16 * KDIM) + lane) : make_int4(0, 0, 0, 0);\n    const int sl0 = __shfl_sync(0xffffffffu, spc.x, 0), sl1 = __shfl_sync(0xffffffffu, spc.x, 1), sl2 = __shfl_sync(0xffffffffu, spc.x, 2);\n    const int sn0 = __shfl_sync(0xffffffffu, spc.y, 0), sn1 = __shfl_sync(0xffffffffu, spc.y, 1), sn2 = __shfl_sync(0xffffffffu, spc.y, 2);\n    const int se0 = __shfl_sync(0xffffffffu, spc.z, 0), se1 = __shfl_sync(0xffffffffu, spc.z, 1), se2 = __shfl_sync(0xffffffffu, spc.z, 2);\n    const int q = lane >> 3, k = lane & 7;\n    int i = 0;\n    int tq = blockIdx.x + q * G;  // PF-026: tq is the LOGICAL token; the memory index is the token itself (rev = 0) or T - 1 - tq (the last token first)\n    int r_nx = tq < T ? sr[(rev ? T - 1 - tq : tq) * 8 + k] : -1;\n    float w_nx = tq < T ? tw[(rev ? T - 1 - tq : tq) * 8 + k] : 0.f;\n    for (int base = blockIdx.x; base < T; base += 4 * G) {\n      const int r = r_nx;\n      const float wv = w_nx;\n      tq = base + 4 * G + q * G;  // the next batch\'s route rows / weights, in flight while this batch is pushed\n      r_nx = tq < T ? sr[(rev ? T - 1 - tq : tq) * 8 + k] : -1;\n      w_nx = tq < T ? tw[(rev ? T - 1 - tq : tq) * 8 + k] : 0.f;\n      const unsigned m = __ballot_sync(0xffffffffu, r >= 0);\n      for (int qq = 0; qq < 4; ++qq) {\n        const int t = base + qq * G;\n        if (t >= T) break;\n        const unsigned mk = (m >> (8 * qq)) & 0xFFu;\n        for (int kk = 0; kk < 8; ++kk) {\n          const bool zero = mk == 0u;\n          if (!zero && !((mk >> kk) & 1u)) continue;\n          const int rr = __shfl_sync(0xffffffffu, r, 8 * qq + kk);\n          const float ww = __shfl_sync(0xffffffffu, wv, 8 * qq + kk);\n          const int fl = zero ? (CF_FIRST | CF_LAST | CF_ZERO)\n                              : (((mk & ((1u << kk) - 1u)) == 0u ? CF_FIRST : 0) | ((mk >> (kk + 1)) == 0u ? CF_LAST : 0));\n          int sidx = -1, sfl = 0;  // PFT-068b: a split route reads its FP32 row from scr (no y copy)\n          if (!zero) {\n            if ((unsigned)(rr - sl0) < (unsigned)sn0) { sidx = rr - sl0; sfl = CF_SPLIT | (se0 << 8); }\n            else if ((unsigned)(rr - sl1) < (unsigned)sn1) { sidx = 16 + rr - sl1; sfl = CF_SPLIT | (se1 << 8); }\n            else if ((unsigned)(rr - sl2) < (unsigned)sn2) { sidx = 32 + rr - sl2; sfl = CF_SPLIT | (se2 << 8); }\n          }\n          const int s = i % S, u = i / S;\n          if (u > 0) mbar_wait(empty0 + 8 * s, (u - 1) & 1);\n          if (lane == 0) {\n            desc[s] = make_int4(rev ? T - 1 - t : t, fl | sfl, __float_as_int(ww), sidx >= 0 ? sidx : rr);\n            if (zero || sidx >= 0) {\n              mbar_arrive(full0 + 8 * s);\n            } else {\n              mbar_arrive_tx(full0 + 8 * s, ROWB);\n              bulk_g2s(sbase + s * ROWB, y + (size_t)rr * KDIM, ROWB, full0 + 8 * s);\n            }\n          }\n          __syncwarp();\n          ++i;\n          if (zero) break;\n        }\n      }\n    }\n    const int s = i % S, u = i / S;  // the terminator\n    if (u > 0) mbar_wait(empty0 + 8 * s, (u - 1) & 1);\n    if (lane == 0) {\n      desc[s] = make_int4(-1, CF_TERM, 0, 0);\n      mbar_arrive(full0 + 8 * s);\n    }\n    __syncwarp();\n  } else {  // consumers: every entry, all NCW warps together\n    float acc[NV * 8];\n#pragma unroll\n    for (int c = 0; c < NV * 8; ++c) acc[c] = 0.f;\n    int par = 0;\n    for (int i = 0;; ++i) {\n      const int s = i % S, u = i / S;\n      mbar_wait(full0 + 8 * s, u & 1);\n      const int4 d = desc[s];\n      if (d.y & CF_TERM) break;\n      if (d.y & CF_FIRST) {\n#pragma unroll\n        for (int c = 0; c < NV * 8; ++c) acc[c] = 0.f;\n      }\n      if (!(d.y & CF_ZERO)) {\n        uint4 yv[NV];\n        if (d.y & CF_SPLIT) {  // PFT-068b: finalize a split route as pf2\'s W2 epilogue would: bf16(FP32 sum of the pieces x gs)\n          __syncwarp();\n          if (lane == 0) mbar_arrive(empty0 + 8 * s);\n          const float gs = __ldg(g2 + ((d.y >> 8) & 31));\n          const float4* fr = reinterpret_cast<const float4*>(scr + (size_t)d.w * KDIM);\n          float4 fa[NV], fb[NV];\n#pragma unroll\n          for (int q = 0; q < NV; ++q) {\n            fa[q] = __ldcg(fr + 2 * (q * NT + tid));\n            fb[q] = __ldcg(fr + 2 * (q * NT + tid) + 1);\n          }\n#pragma unroll\n          for (int q = 0; q < NV; ++q) {\n            __nv_bfloat162* h2 = reinterpret_cast<__nv_bfloat162*>(&yv[q]);\n            h2[0] = __floats2bfloat162_rn(fa[q].x * gs, fa[q].y * gs);\n            h2[1] = __floats2bfloat162_rn(fa[q].z * gs, fa[q].w * gs);\n            h2[2] = __floats2bfloat162_rn(fb[q].x * gs, fb[q].y * gs);\n            h2[3] = __floats2bfloat162_rn(fb[q].z * gs, fb[q].w * gs);\n          }\n        } else {\n        const uint4* row = reinterpret_cast<const uint4*>(smem + s * ROWB);\n#pragma unroll\n        for (int q = 0; q < NV; ++q) yv[q] = row[q * NT + tid];\n        fence_async_smem();  // this thread\'s reads of the slot are ordered before the slot\'s next bulk copy\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * s);\n        }\n        float v[NV * 8];\n        float ps = 0.f;\n#pragma unroll\n        for (int q = 0; q < NV; ++q) {\n          const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[q]);\n#pragma unroll\n          for (int e = 0; e < 4; ++e) {\n            const float2 f = __bfloat1622float2(h2[e]);\n            v[8 * q + 2 * e] = f.x * w1[8 * q + 2 * e];\n            v[8 * q + 2 * e + 1] = f.y * w1[8 * q + 2 * e + 1];\n            ps = fmaf(v[8 * q + 2 * e], v[8 * q + 2 * e], ps);\n            ps = fmaf(v[8 * q + 2 * e + 1], v[8 * q + 2 * e + 1], ps);\n          }\n        }\n#pragma unroll\n        for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);\n        if (lane == 0) red[par * NCW + warp] = ps;\n        bar_named(1, NT);\n        float ss = 0.f;\n#pragma unroll\n        for (int w = 0; w < NCW; ++w) ss += red[par * NCW + w];\n        const float rs = rsqrtf(ss * (1.f / KDIM) + eps);\n        const float twf = __int_as_float(d.z);\n#pragma unroll\n        for (int c = 0; c < NV * 8; ++c) acc[c] = fmaf(twf, v[c] * rs, acc[c]);\n        par ^= 1;\n      } else {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * s);\n      }\n      if (d.y & CF_LAST) {\n        uint4* o = reinterpret_cast<uint4*>(out + (size_t)d.x * KDIM);\n#pragma unroll\n        for (int q = 0; q < NV; ++q) {\n          uint4 pk;\n          __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&pk);\n#pragma unroll\n          for (int e = 0; e < 4; ++e) p2[e] = __floats2bfloat162_rn(acc[8 * q + 2 * e], acc[8 * q + 2 * e + 1]);\n          o[q * NT + tid] = pk;\n        }\n      }\n    }\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ PF-032: fgemm<1> completion flag\n// PDL-launched between pf2_fgemm<1> and pf2_fgemm<2>: it lets pf2_fgemm<2> launch at once (as when it followed pf2_fgemm<1> directly), waits for\n// pf2_fgemm<1>\'s completion (its y rows, TMA-stored, are then final and visible) and publishes it with a release store. One warp, no smem: it\n// sits beside a resident fgemm CTA. pf2_fgemm<2>\'s consumers wait for this grid at their end, so the next kernel\'s wait still covers both.\n__global__ void __launch_bounds__(32, 1) f1done_k(int* ec) {\n  griddep_launch();\n  griddep_wait();\n  if (threadIdx.x == 0) {\n    __threadfence();\n    st_release(ec, 1);\n  }\n}\n\n// ------------------------------------------------------------------------------------------------ PF-032: the early combine (EC)\n// PF-010\'s combine (same ring, same consumer code, same per-token math: bitwise its output) whose CTAs do not idle on the SMs pf2_fgemm<2>\n// frees in its cold tail: while pf2_fgemm<2> still runs they combine the tokens whose local routes are all HOT (rows of TS 1 chunks\n// [0, nbig), final once pf2_fgemm<1> completed: ec[0], set by f1done_k), and after griddepcontrol.wait the tokens with a COLD route (a TS 2\n// chunk [nbig, nch): at most one remainder chunk per expert, so <= 32 ranges). The producer draws batches of 4 logical tokens (PF-026\'s rev\n// order) from ec[1] (hot-only tokens: combined in either phase, cold ones skipped) and, after the wait, from ec[2] (cold tokens; hot-only\n// ones skipped): every token is combined exactly once, by one CTA. ec[0..2] are zeroed by this call\'s gather_norm. mode 1 (lab bound):\n// no early phase and no hot token at all (their rows are left unwritten).\ntemplate <int NCW, int S, int MINB>\n__global__ void __launch_bounds__((NCW + 1) * 32, MINB)\n    combine_ec_k(const __nv_bfloat16* y, const int* sr, const float* tw, const float* __restrict__ pw1, __nv_bfloat16* __restrict__ out,\n                 float eps, int T, int rev, const int* ws, int* ec, int mode) {\n  constexpr int NT = NCW * 32, NV = NU4 / NT;  // consumer threads; 16-byte groups per consumer thread\n  static_assert(NU4 % NT == 0, "groups per thread");\n  using L = CbLay<NCW, S>;\n  extern __shared__ __align__(128) uint8_t smem[];\n  const uint32_t sbase = smem_u32(smem);\n  int4* desc = reinterpret_cast<int4*>(smem + L::OFF_DESC);\n  float* red = reinterpret_cast<float*>(smem + L::OFF_RED);\n  const uint32_t full0 = sbase + L::OFF_BAR, empty0 = full0 + 8 * S;\n  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;\n  if (tid == 0) {\n    for (int i = 0; i < S; ++i) {\n      mbar_init(full0 + 8 * i, 1);      // the producer\'s arrival (+ the slot\'s bytes)\n      mbar_init(empty0 + 8 * i, NCW);   // one arrival per consumer warp\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  float w1[NV * 8];  // (1 + w) of this thread\'s columns: a prepare()-time constant\n  if (warp < NCW) {\n#pragma unroll\n    for (int q = 0; q < NV; ++q) {\n      const float4* p4 = reinterpret_cast<const float4*>(pw1 + 8 * (q * NT + tid));\n      const float4 a = __ldg(p4), b = __ldg(p4 + 1);\n      w1[8 * q + 0] = a.x; w1[8 * q + 1] = a.y; w1[8 * q + 2] = a.z; w1[8 * q + 3] = a.w;\n      w1[8 * q + 4] = b.x; w1[8 * q + 5] = b.y; w1[8 * q + 6] = b.z; w1[8 * q + 7] = b.w;\n    }\n  }\n  __syncthreads();\n  if (warp == NCW) {  // producer: batches of 4 logical tokens from the counters, a token\'s local routes in slot order\n    const int q = lane >> 3, k = lane & 7;\n    // the cold ranges (written by the route kernel, complete before pf2_fgemm<1> started, as pf2_fgemm<2> reads them): TS 2 chunks\n    const int nch = __shfl_sync(0xffffffffu, lane == 0 ? ws[W_NCH] : 0, 0), nbig = __shfl_sync(0xffffffffu, lane == 0 ? ws[W_NBIG] : 0, 0);\n    const int ncold = min(max(nch - nbig, 0), 32);\n    int clo = 0, chi = 0;\n    if (lane < ncold) {\n      const int4 ch = reinterpret_cast<const int4*>(ws + W_CH)[nbig + lane];\n      clo = ch.y;\n      chi = ch.y + ch.z;\n    }\n    int i = 0;  // ring entries pushed\n    auto draw = [&](int* ctr) {\n      int b = 0;\n      if (lane == 0) b = atomicAdd(ctr, 4);\n      return __shfl_sync(0xffffffffu, b, 0);\n    };\n    auto load = [&](const int v0, int& r, float& wv) {\n      const int v = v0 + q;\n      const int tm = rev ? T - 1 - v : v;\n      r = v < T ? sr[tm * 8 + k] : -1;\n      wv = v < T ? tw[tm * 8 + k] : 0.f;\n    };\n    // push the entries of the batch\'s hot-only tokens (sel 0) or of its cold tokens (sel 1), as PF-010\'s producer does for a token\n    auto batch = [&](const int v0, const int r, const float wv, const int sel) {\n      bool cold = false;\n      for (int j = 0; j < ncold; ++j) {\n        const int lo = __shfl_sync(0xffffffffu, clo, j), hi = __shfl_sync(0xffffffffu, chi, j);\n        cold |= (r >= lo) & (r < hi);\n      }\n      const unsigned m = __ballot_sync(0xffffffffu, r >= 0), mc = __ballot_sync(0xffffffffu, cold);\n      for (int qq = 0; qq < 4; ++qq) {\n        const int t = v0 + qq;\n        if (t >= T) break;\n        if ((((mc >> (8 * qq)) & 0xFFu) != 0u) != (sel == 1)) continue;\n        const unsigned mk = (m >> (8 * qq)) & 0xFFu;\n        for (int kk = 0; kk < 8; ++kk) {\n          const bool zero = mk == 0u;\n          if (!zero && !((mk >> kk) & 1u)) continue;\n          const int rr = __shfl_sync(0xffffffffu, r, 8 * qq + kk);\n          const float ww = __shfl_sync(0xffffffffu, wv, 8 * qq + kk);\n          const int fl = zero ? (CF_FIRST | CF_LAST | CF_ZERO)\n                              : (((mk & ((1u << kk) - 1u)) == 0u ? CF_FIRST : 0) | ((mk >> (kk + 1)) == 0u ? CF_LAST : 0));\n          const int s = i % S, u = i / S;\n          if (u > 0) mbar_wait(empty0 + 8 * s, (u - 1) & 1);\n          if (lane == 0) {\n            desc[s] = make_int4(rev ? T - 1 - t : t, fl, __float_as_int(ww), rr);\n            if (zero) {\n              mbar_arrive(full0 + 8 * s);\n            } else {\n              mbar_arrive_tx(full0 + 8 * s, ROWB);\n              bulk_g2s(sbase + s * ROWB, y + (size_t)rr * KDIM, ROWB, full0 + 8 * s);\n            }\n          }\n          __syncwarp();\n          ++i;\n          if (zero) break;\n        }\n      }\n    };\n    // hot-only tokens from ec[1]: two batches\' tickets and route rows in flight while one is pushed\n    auto run_hot = [&]() {\n      int a0 = draw(ec + 1), r0 = -1;\n      float x0 = 0.f;\n      if (a0 < T) load(a0, r0, x0);\n      int a1 = a0 < T ? draw(ec + 1) : T, r1 = -1;\n      float x1 = 0.f;\n      if (a1 < T) load(a1, r1, x1);\n      int nraw = 0;\n      if (lane == 0 && a1 < T) nraw = atomicAdd(ec + 1, 4);\n      while (a0 < T) {\n        batch(a0, r0, x0, 0);\n        a0 = a1;\n        r0 = r1;\n        x0 = x1;\n        if (a0 >= T) break;\n        a1 = __shfl_sync(0xffffffffu, nraw, 0);\n        if (a1 < T) {\n          load(a1, r1, x1);\n          if (lane == 0) nraw = atomicAdd(ec + 1, 4);\n        }\n      }\n    };\n    bool early = false;\n    if (mode == 0) {\n      early = __shfl_sync(0xffffffffu, lane == 0 ? ld_acquire(ec) : 0, 0) != 0;  // pf2_fgemm<1> complete (f1done_k)\n      if (early) {\n        fence_proxy_async_global();  // the hot rows were written by pf2_fgemm<1>\'s TMA stores: order the bulk reads after the acquire\n        run_hot();                   // until ec[1] is drained: every hot-only token is then taken\n      }\n    }\n    // the first cold batch: its ticket and route rows before the wait, the next ticket in flight (no atomic, no load after the wait\n    // before this CTA\'s first bulk copy)\n    int c0 = draw(ec + 2), cr = -1;\n    float cw = 0.f;\n    if (c0 < T) load(c0, cr, cw);\n    int craw = 0;\n    if (lane == 0 && c0 < T) craw = atomicAdd(ec + 2, 4);\n    griddep_wait();\n    griddep_launch();\n    if (mode == 0 && !early) run_hot();  // no early phase ran (flag not yet set): the hot-only tokens now\n    while (c0 < T) {\n      const int c1 = __shfl_sync(0xffffffffu, craw, 0);\n      int cr1 = -1;\n      float cw1 = 0.f;\n      if (c1 < T) {\n        load(c1, cr1, cw1);\n        if (lane == 0) craw = atomicAdd(ec + 2, 4);\n      }\n      batch(c0, cr, cw, 1);\n      c0 = c1;\n      cr = cr1;\n      cw = cw1;\n    }\n    const int s = i % S, u = i / S;  // the terminator\n    if (u > 0) mbar_wait(empty0 + 8 * s, (u - 1) & 1);\n    if (lane == 0) {\n      desc[s] = make_int4(-1, CF_TERM, 0, 0);\n      mbar_arrive(full0 + 8 * s);\n    }\n    __syncwarp();\n  } else {  // consumers: every entry, all NCW warps together (PF-010\'s code)\n    float acc[NV * 8];\n#pragma unroll\n    for (int c = 0; c < NV * 8; ++c) acc[c] = 0.f;\n    int par = 0;\n    for (int i = 0;; ++i) {\n      const int s = i % S, u = i / S;\n      mbar_wait(full0 + 8 * s, u & 1);\n      const int4 d = desc[s];\n      if (d.y & CF_TERM) break;\n      if (d.y & CF_FIRST) {\n#pragma unroll\n        for (int c = 0; c < NV * 8; ++c) acc[c] = 0.f;\n      }\n      if (!(d.y & CF_ZERO)) {\n        const uint4* row = reinterpret_cast<const uint4*>(smem + s * ROWB);\n        uint4 yv[NV];\n#pragma unroll\n        for (int q = 0; q < NV; ++q) yv[q] = row[q * NT + tid];\n        fence_async_smem();  // this thread\'s reads of the slot are ordered before the slot\'s next bulk copy\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * s);\n        float v[NV * 8];\n        float ps = 0.f;\n#pragma unroll\n        for (int q = 0; q < NV; ++q) {\n          const __nv_bfloat162* h2 = reinterpret_cast<const __nv_bfloat162*>(&yv[q]);\n#pragma unroll\n          for (int e = 0; e < 4; ++e) {\n            const float2 f = __bfloat1622float2(h2[e]);\n            v[8 * q + 2 * e] = f.x * w1[8 * q + 2 * e];\n            v[8 * q + 2 * e + 1] = f.y * w1[8 * q + 2 * e + 1];\n            ps = fmaf(v[8 * q + 2 * e], v[8 * q + 2 * e], ps);\n            ps = fmaf(v[8 * q + 2 * e + 1], v[8 * q + 2 * e + 1], ps);\n          }\n        }\n#pragma unroll\n        for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, o);\n        if (lane == 0) red[par * NCW + warp] = ps;\n        bar_named(1, NT);\n        float ss = 0.f;\n#pragma unroll\n        for (int w = 0; w < NCW; ++w) ss += red[par * NCW + w];\n        const float rs = rsqrtf(ss * (1.f / KDIM) + eps);\n        const float twf = __int_as_float(d.z);\n#pragma unroll\n        for (int c = 0; c < NV * 8; ++c) acc[c] = fmaf(twf, v[c] * rs, acc[c]);\n        par ^= 1;\n      } else {\n        __syncwarp();\n        if (lane == 0) mbar_arrive(empty0 + 8 * s);\n      }\n      if (d.y & CF_LAST) {\n        uint4* o = reinterpret_cast<uint4*>(out + (size_t)d.x * KDIM);\n#pragma unroll\n        for (int q = 0; q < NV; ++q) {\n          uint4 pk;\n          __nv_bfloat162* p2 = reinterpret_cast<__nv_bfloat162*>(&pk);\n#pragma unroll\n          for (int e = 0; e < 4; ++e) p2[e] = __floats2bfloat162_rn(acc[8 * q + 2 * e], acc[8 * q + 2 * e + 1]);\n          o[q * NT + tid] = pk;\n        }\n      }\n    }\n  }\n}\n}  // namespace pft508_v7_pf10\n\n// ------------------------------------------------------------------------------------------------ host\nstatic cudaLaunchConfig_t pft508_v7_pf10_cfg(dim3 grid, dim3 block, size_t smem, cudaLaunchAttribute* la, bool pdl) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = grid;\n  cfg.blockDim = block;\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  la[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = la;\n  cfg.numAttrs = pdl ? 1 : 0;\n  return cfg;\n}\n\nconstexpr int PF10_NCW = 4, PF10_S = 8, PF10_MINB = 3;\n\ntemplate <int WPC, bool EC>\nstatic void gather_norm_launch(torch::Tensor& x, torch::Tensor& wn, torch::Tensor& sr, torch::Tensor& xs, double eps, bool pdl, int* ec) {\n  cudaLaunchAttribute la[1];\n  const int T = (int)x.size(0);\n  auto cfg = pft508_v7_pf10_cfg(dim3((unsigned)((T + WPC - 1) / WPC)), dim3(WPC * 32), 0, la, pdl);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf10::gather_norm_k<WPC, EC>, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n                                    reinterpret_cast<const __nv_bfloat16*>(wn.data_ptr()), (const int*)sr.data_ptr<int>(),\n                                    reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), (float)eps, T, ec));\n}\n\ntemplate <int WPC, bool EC>\nstatic void gather_norm_z_launch(torch::Tensor& x, torch::Tensor& wn, torch::Tensor& sr, torch::Tensor& xs, double eps, bool pdl, int* ec,\n                                 torch::Tensor& ws, torch::Tensor& inter) {\n  cudaLaunchAttribute la[1];\n  const int T = (int)x.size(0);\n  auto cfg = pft508_v7_pf10_cfg(dim3((unsigned)((T + WPC - 1) / WPC + 512)), dim3(WPC * 32), 0, la, pdl);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf10::gather_norm_zk<WPC, EC>, reinterpret_cast<const __nv_bfloat16*>(x.data_ptr()),\n                                    reinterpret_cast<const __nv_bfloat16*>(wn.data_ptr()), (const int*)sr.data_ptr<int>(),\n                                    reinterpret_cast<__nv_bfloat16*>(xs.data_ptr()), (float)eps, T, ec, (const int*)ws.data_ptr<int>(),\n                                    reinterpret_cast<__nv_bfloat16*>(inter.data_ptr())));\n}\n\n// PFT-017 Z1: gather_norm + the gap-zeroing CTAs (ws: the route table; xs / inter: with the aligned bases\' padding rows)\nvoid gather_norm_z(torch::Tensor x, torch::Tensor wn, torch::Tensor sr, torch::Tensor xs, double eps, int64_t wpc, int64_t pdl, torch::Tensor ec,\n                   torch::Tensor ws, torch::Tensor inter) {\n  TORCH_CHECK(x.is_contiguous() && x.size(1) == pft508_v7_pf10::KDIM && x.scalar_type() == torch::kBFloat16, "x");\n  TORCH_CHECK(xs.is_contiguous() && xs.size(1) == pft508_v7_pf10::KDIM && xs.scalar_type() == torch::kBFloat16, "xs");\n  TORCH_CHECK(inter.is_contiguous() && inter.size(1) == pft508_v7_pf10::KDIM && inter.scalar_type() == torch::kBFloat16, "inter");\n  TORCH_CHECK(xs.size(0) >= x.size(0) * 8 + 8192 && inter.size(0) >= x.size(0) * 8 + 8192, "Z1 padding rows");\n  TORCH_CHECK(ws.is_contiguous() && ws.scalar_type() == torch::kInt32 && ws.numel() >= 64, "ws");\n  TORCH_CHECK(sr.is_contiguous() && sr.scalar_type() == torch::kInt32 && sr.numel() >= x.size(0) * 8, "sr");\n  TORCH_CHECK(wn.is_contiguous() && wn.numel() == pft508_v7_pf10::KDIM && wn.scalar_type() == torch::kBFloat16, "wn");\n  const bool use_ec = ec.numel() > 0;\n  if (use_ec) TORCH_CHECK(ec.is_contiguous() && ec.scalar_type() == torch::kInt32 && ec.numel() >= 3, "ec");\n  int* ecp = use_ec ? ec.data_ptr<int>() : nullptr;\n  if (wpc == 2) {\n    if (use_ec) gather_norm_z_launch<2, true>(x, wn, sr, xs, eps, pdl != 0, ecp, ws, inter);\n    else gather_norm_z_launch<2, false>(x, wn, sr, xs, eps, pdl != 0, ecp, ws, inter);\n  } else if (wpc == 8) {\n    if (use_ec) gather_norm_z_launch<8, true>(x, wn, sr, xs, eps, pdl != 0, ecp, ws, inter);\n    else gather_norm_z_launch<8, false>(x, wn, sr, xs, eps, pdl != 0, ecp, ws, inter);\n  } else TORCH_CHECK(false, "gather_norm_z: tokens per CTA 2 or 8");\n}\n\n// PF-033: ec = an int32 tensor of >= 3 words (the call\'s EC words, zeroed by block 0) or an EMPTY tensor (no EC: pf_v14\'s instance)\nvoid gather_norm(torch::Tensor x, torch::Tensor wn, torch::Tensor sr, torch::Tensor xs, double eps, int64_t wpc, int64_t pdl, torch::Tensor ec) {\n  TORCH_CHECK(x.is_contiguous() && x.size(1) == pft508_v7_pf10::KDIM && x.scalar_type() == torch::kBFloat16, "x");\n  TORCH_CHECK(xs.is_contiguous() && xs.size(1) == pft508_v7_pf10::KDIM && xs.scalar_type() == torch::kBFloat16, "xs");\n  TORCH_CHECK(sr.is_contiguous() && sr.scalar_type() == torch::kInt32 && sr.numel() >= x.size(0) * 8, "sr");\n  TORCH_CHECK(wn.is_contiguous() && wn.numel() == pft508_v7_pf10::KDIM && wn.scalar_type() == torch::kBFloat16, "wn");\n  const bool use_ec = ec.numel() > 0;\n  if (use_ec) TORCH_CHECK(ec.is_contiguous() && ec.scalar_type() == torch::kInt32 && ec.numel() >= 3, "ec");\n  int* ecp = use_ec ? ec.data_ptr<int>() : nullptr;\n  if (wpc == 2) {\n    if (use_ec) gather_norm_launch<2, true>(x, wn, sr, xs, eps, pdl != 0, ecp);\n    else gather_norm_launch<2, false>(x, wn, sr, xs, eps, pdl != 0, ecp);\n  } else if (wpc == 8) {\n    if (use_ec) gather_norm_launch<8, true>(x, wn, sr, xs, eps, pdl != 0, ecp);\n    else gather_norm_launch<8, false>(x, wn, sr, xs, eps, pdl != 0, ecp);\n  } else TORCH_CHECK(false, "gather_norm: tokens per CTA 2 or 8");\n}\n\nvoid combine(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t grid,\n             int64_t pdl, int64_t rev) {\n  TORCH_CHECK(y.is_contiguous() && y.size(1) == pft508_v7_pf10::KDIM && y.scalar_type() == torch::kBFloat16, "y");\n  TORCH_CHECK(out.is_contiguous() && out.size(1) == pft508_v7_pf10::KDIM && out.scalar_type() == torch::kBFloat16, "out");\n  TORCH_CHECK(sr.is_contiguous() && sr.scalar_type() == torch::kInt32 && sr.numel() >= out.size(0) * 8, "sr");\n  TORCH_CHECK(tw.is_contiguous() && tw.scalar_type() == torch::kFloat32 && tw.numel() >= out.size(0) * 8, "tw");\n  TORCH_CHECK(pw1.is_contiguous() && pw1.scalar_type() == torch::kFloat32 && pw1.numel() == pft508_v7_pf10::KDIM, "pw1");\n  auto k = pft508_v7_pf10::combine_k<PF10_NCW, PF10_S, PF10_MINB>;\n  constexpr int SM = pft508_v7_pf10::CbLay<PF10_NCW, PF10_S>::SMEM;\n  static bool attr = false;\n  if (!attr) {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));\n    attr = true;\n  }\n  cudaLaunchAttribute la[1];\n  auto cfg = pft508_v7_pf10_cfg(dim3((unsigned)grid), dim3((PF10_NCW + 1) * 32), SM, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), (const int*)sr.data_ptr<int>(),\n                                    (const float*)tw.data_ptr<float>(), (const float*)pw1.data_ptr<float>(),\n                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps, (int)out.size(0), (int)rev));\n}\n\nvoid combine_sp(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t grid,\n                int64_t pdl, int64_t rev, torch::Tensor ws, torch::Tensor scr, torch::Tensor g2) {\n  TORCH_CHECK(y.is_contiguous() && y.size(1) == pft508_v7_pf10::KDIM && y.scalar_type() == torch::kBFloat16, "y");\n  TORCH_CHECK(out.is_contiguous() && out.size(1) == pft508_v7_pf10::KDIM && out.scalar_type() == torch::kBFloat16, "out");\n  TORCH_CHECK(sr.is_contiguous() && sr.scalar_type() == torch::kInt32 && sr.numel() >= out.size(0) * 8, "sr");\n  TORCH_CHECK(tw.is_contiguous() && tw.scalar_type() == torch::kFloat32 && tw.numel() >= out.size(0) * 8, "tw");\n  TORCH_CHECK(pw1.is_contiguous() && pw1.scalar_type() == torch::kFloat32 && pw1.numel() == pft508_v7_pf10::KDIM, "pw1");\n  TORCH_CHECK(ws.is_contiguous() && ws.scalar_type() == torch::kInt32 && ws.numel() >= pft508_v7_pf10::W_CH, "ws");\n  TORCH_CHECK(scr.is_contiguous() && scr.scalar_type() == torch::kFloat32 && scr.numel() >= 3 * 16 * pft508_v7_pf10::KDIM + 12, "scr");\n  TORCH_CHECK(g2.is_contiguous() && g2.scalar_type() == torch::kFloat32 && g2.numel() >= 32, "g2");\n  auto k = pft508_v7_pf10::combine_sp_k<PF10_NCW, PF10_S, PF10_MINB>;\n  constexpr int SM = pft508_v7_pf10::CbLay<PF10_NCW, PF10_S>::SMEM;\n  static bool attr = false;\n  if (!attr) {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));\n    attr = true;\n  }\n  cudaLaunchAttribute la[1];\n  auto cfg = pft508_v7_pf10_cfg(dim3((unsigned)grid), dim3((PF10_NCW + 1) * 32), SM, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), (const int*)sr.data_ptr<int>(),\n                                    (const float*)tw.data_ptr<float>(), (const float*)pw1.data_ptr<float>(),\n                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps, (int)out.size(0), (int)rev,\n                                    (const int*)ws.data_ptr<int>(), (const float*)scr.data_ptr<float>(), (const float*)g2.data_ptr<float>()));\n}\n\nvoid f1done(torch::Tensor ec, int64_t pdl) {\n  cudaLaunchAttribute la[1];\n  auto cfg = pft508_v7_pf10_cfg(dim3(1), dim3(32), 0, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, pft508_v7_pf10::f1done_k, ec.data_ptr<int>()));\n}\n\nvoid combine_ec(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t grid,\n                int64_t pdl, int64_t rev, torch::Tensor ws, torch::Tensor ec, int64_t mode) {\n  TORCH_CHECK(y.is_contiguous() && y.size(1) == pft508_v7_pf10::KDIM && y.scalar_type() == torch::kBFloat16, "y");\n  TORCH_CHECK(out.is_contiguous() && out.size(1) == pft508_v7_pf10::KDIM && out.scalar_type() == torch::kBFloat16, "out");\n  TORCH_CHECK(sr.is_contiguous() && sr.scalar_type() == torch::kInt32 && sr.numel() >= out.size(0) * 8, "sr");\n  TORCH_CHECK(tw.is_contiguous() && tw.scalar_type() == torch::kFloat32 && tw.numel() >= out.size(0) * 8, "tw");\n  TORCH_CHECK(pw1.is_contiguous() && pw1.scalar_type() == torch::kFloat32 && pw1.numel() == pft508_v7_pf10::KDIM, "pw1");\n  TORCH_CHECK(ws.is_contiguous() && ws.scalar_type() == torch::kInt32 && ws.numel() >= pft508_v7_pf10::W_CH, "ws");\n  TORCH_CHECK(ec.is_contiguous() && ec.scalar_type() == torch::kInt32 && ec.numel() >= 3, "ec");\n  auto k = pft508_v7_pf10::combine_ec_k<PF10_NCW, PF10_S, PF10_MINB>;\n  constexpr int SM = pft508_v7_pf10::CbLay<PF10_NCW, PF10_S>::SMEM;\n  static bool attr = false;\n  if (!attr) {\n    C10_CUDA_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, SM));\n    attr = true;\n  }\n  cudaLaunchAttribute la[1];\n  auto cfg = pft508_v7_pf10_cfg(dim3((unsigned)grid), dim3((PF10_NCW + 1) * 32), SM, la, pdl != 0);\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, k, reinterpret_cast<const __nv_bfloat16*>(y.data_ptr()), (const int*)sr.data_ptr<int>(),\n                                    (const float*)tw.data_ptr<float>(), (const float*)pw1.data_ptr<float>(),\n                                    reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), (float)eps, (int)out.size(0), (int)rev,\n                                    (const int*)ws.data_ptr<int>(), ec.data_ptr<int>(), (int)mode));\n}\n\nstd::vector<int64_t> info() {\n  std::vector<int64_t> r;\n  cudaFuncAttributes fa;\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf10::gather_norm_k<2, false>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf10::gather_norm_k<8, false>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf10::combine_k<PF10_NCW, PF10_S, PF10_MINB>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf10::combine_ec_k<PF10_NCW, PF10_S, PF10_MINB>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf10::combine_sp_k<PF10_NCW, PF10_S, PF10_MINB>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf10::f1done_k));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, pft508_v7_pf10::gather_norm_k<2, true>));\n  r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  return r;\n}\n'

_pf10_CPP_SRC = r"""
#include <vector>
void gather_norm(torch::Tensor x, torch::Tensor wn, torch::Tensor sr, torch::Tensor xs, double eps, int64_t wpc, int64_t pdl,
                 torch::Tensor ec);
void gather_norm_z(torch::Tensor x, torch::Tensor wn, torch::Tensor sr, torch::Tensor xs, double eps, int64_t wpc, int64_t pdl, torch::Tensor ec,
                   torch::Tensor ws, torch::Tensor inter);
void f1done(torch::Tensor ec, int64_t pdl);
void combine_ec(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t grid,
                int64_t pdl, int64_t rev, torch::Tensor ws, torch::Tensor ec, int64_t mode);
void combine(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t grid,
             int64_t pdl, int64_t rev);
void combine_sp(torch::Tensor y, torch::Tensor sr, torch::Tensor tw, torch::Tensor pw1, torch::Tensor out, double eps, int64_t grid,
                int64_t pdl, int64_t rev, torch::Tensor ws, torch::Tensor scr, torch::Tensor g2);
std::vector<int64_t> info();
"""

_pf10_EXT = {}
_pf10_EXT_LOCK = threading.Lock()


def _pf10_ext():
    """PF-010's extension (built by prepare() in its own host thread, looked up by name at call time)."""
    with _pf10_EXT_LOCK:
        if "ext" not in _pf10_EXT:
            flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
            key = hashlib.sha1((_pf10_CUDA_SRC + _pf10_CPP_SRC + " ".join(flags)).encode()).hexdigest()[:12]
            _pf10_EXT["ext"] = load_inline(name="pf010_aux_" + key, cpp_sources=_pf10_CPP_SRC, cuda_sources=_pf10_CUDA_SRC,
                                           functions=["gather_norm", "gather_norm_z", "combine", "combine_sp", "f1done", "combine_ec", "info"], extra_cuda_cflags=flags, verbose=False)
    return _pf10_EXT["ext"]


# =====================================================================================================================
# PF-014: the two norm + residual boundaries with lane-contiguous fp32 stores (BITWISE SGLang's fused_norm_residual for T >= 192)
# =====================================================================================================================
# SGLang's kernel (muse_spark_norm_residual_kernel<8192, 512, ...>, one CTA per row) gives a thread 8 consecutive columns: its fp32 stream is two 16-byte accesses at a 32-byte lane
# stride, i.e. every fp32 store instruction writes HALF of each 32-byte sector on sm_90 (the kernel was written for sm_100's 32-byte vectors) and the L2 write path runs at about half
# its rate (byte-matched passes, lab/reports/PF-014/null2.txt: write-only 2.1 TB/s with that map, 3.8 TB/s lane-contiguous at T 753). pf14 below is a line-for-line copy of the kernel's
# arithmetic (per-thread fmaf chains over the same 16 columns, the same xor-butterfly warp tree and smem tree, the same bf16 rounding points, `ga * s + gb * normed` as written) whose
# `new_stream` stores are made lane-contiguous with 8 warp shuffles per pack (a select-before-send permutation, 2 shuffles per component): every output bit equals SGLang's.
# Below T 192 SGLang switches to a 256-thread / 4-pack kernel (another summation order): pf14 is NOT bitwise there and is not used. Above PF14_MAX_T the boundary already runs at the
# DRAM roofline (4.0 TB/s) and SGLang's kernel stays (in the layer the kernel ties at T 2048 and loses 1-3 us per pair at T 3012-4096). PF14_VAR*: 0 plain, 1 the second-level
# reductions skip their exact-zero first step, 2 = 1 + ld.global.cs loads, 3 = 1 + L1::no_allocate loads, 4 / 5 = 2 / 3 with the weights ld.global.nc.L1::evict_last: the streaming
# data must not evict the 80-96 KB of weights every row re-reads from L1 (worth 2-4 us per pair at T 512-753 in the layer); 6 / 7 = 2 + a bulk L2 prefetch of the weights (and 7: of
# the CTA's stream row) at kernel start, ahead of the PDL wait.
PF14_ON = True
PF14_MIN_T = 192
PF14_MAX_T = 1600
PF14_CS_MAX_T = 1400
PF14_NV = 3       # kernels per flavor (lean: 3 = plain / skip / cs; full: 8, see pf014_v3.py)
PF14_VAR1_SMALL = 2   # boundary 1, T < PF14_CS_MAX_T
PF14_VAR2_SMALL = 2   # boundary 2, T < PF14_CS_MAX_T
PF14_VAR1_LARGE = 1   # boundary 1, T >= PF14_CS_MAX_T
PF14_VAR2_LARGE = 1   # boundary 2, T >= PF14_CS_MAX_T
# PF-024: PF-014's kernels also at the larger T the range above leaves to SGLang's kernel, per boundary: PF24_BIG[flavor] = (first T, last T), inclusive (empty when first > last);
# there PF24_VAR[flavor] is the variant (0 plain / full reduction tree) and PF24_REV[flavor] makes the CTAs take the rows from the last one down.
PF24_BIG = ((1601, 1073741824), (1601, 1073741824))
PF24_VAR = (0, 0)
PF24_REV = (False, True)

# PF-026: the loop-order flag in the MoE combine: for PF26_CB_LO <= T <= PF26_CB_HI its CTAs take the tokens from the last one down (the fgemm<2> output's L2-resident tail first).
# Measured (lab/reports/PF-026): T 3012 -3.8 / -4.5 us (sliding / full), T 753 and T 16384 no gain; only the order of independent tokens changes: the outputs are bitwise the forward order's.
PF26_CB_LO = 1601
PF26_CB_HI = 4095


def _pf26_cb_rev(tokens):
    return 1 if PF26_CB_LO <= tokens <= PF26_CB_HI else 0

_pf14_CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

namespace pf14 {
constexpr int HID = 8192, NT = 512, NW = NT / 32, ROW4 = HID / 8;  // ROW4 = 16-byte groups of a bf16 row
constexpr unsigned FULL = 0xffffffffu;

DEV void griddep_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
// cp.async.bulk.prefetch.L2: bring a global range into L2 (no registers, no barrier); a cache hint only (L2 is the point of coherence: it can never return stale data)
DEV void prefetch_l2(const void* p, uint32_t bytes) { asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" ::"l"(p), "r"(bytes) : "memory"); }

DEV float2 bf2f(uint32_t u) { return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)); }
DEV uint32_t f2bf(float x, float y) {
  const __nv_bfloat162 r = __floats2bfloat162_rn(x, y);
  return *reinterpret_cast<const uint32_t*>(&r);
}
DEV float2 rbf(float2 v) { return bf2f(f2bf(v.x, v.y)); }  // SGLang's round_bf16

// load hints on the streaming data: 0 plain, 1 ld.global.cs, 2 ld.global.L1::no_allocate (keep the weights hot in L1). All coherent loads, issued after griddepcontrol.wait.
// weight loads: 0 __ldg, 1 ld.global.nc.L1::evict_last (the weights are prepare()-time constants)
DEV uint4 ld_na(const uint4* p) {
  uint4 r;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p) : "memory");
  return r;
}
DEV float4 ld_na(const float4* p) {
  float4 r;
  asm volatile("ld.global.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
  return r;
}
DEV uint4 ld_el(const uint4* p) {
  uint4 r;
  asm("ld.global.nc.L1::evict_last.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
  return r;
}
DEV float4 ld_el(const float4* p) {
  float4 r;
  asm("ld.global.nc.L1::evict_last.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
  return r;
}
template <int LDH> DEV uint4 ldd(const uint4* p) { if (LDH == 1) return __ldcs(p); if (LDH == 2) return ld_na(p); return *p; }
template <int LDH> DEV float4 ldd(const float4* p) { if (LDH == 1) return __ldcs(p); if (LDH == 2) return ld_na(p); return *p; }
template <int WH> DEV uint4 ldw(const uint4* p) { if (WH == 1) return ld_el(p); return __ldg(p); }
template <int WH> DEV float4 ldw(const float4* p) { if (WH == 1) return ld_el(p); return __ldg(p); }

DEV float wsum(float v) {
#pragma unroll
  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  return v;
}
DEV float wsum16(float v) {
#pragma unroll
  for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
  return v;
}
// sglang::device::cta::reduce_sum<512>: warp sum (xor butterfly 16..1), lane 0 -> smem[warp], __syncthreads, warp sum of (lane < 16 ? smem[lane] : 0).
// SK16: lanes 16..31 read smem[lane - 16] and the first (o = 16) step, which adds exact zeros, is skipped: bitwise the same value in every lane
template <bool SK16> DEV float bsum(float v, float* sm) {
  v = wsum(v);
  const int lane = threadIdx.x & 31;
  if (lane == 0) sm[threadIdx.x >> 5] = v;
  __syncthreads();
  if (SK16) return wsum16(sm[lane & (NW - 1)]);
  return wsum(lane < NW ? sm[lane] : 0.f);
}

// lane l holds A = seg[2 l], B = seg[2 l + 1] (a warp's 64 consecutive float4); returns T0 = seg[l], T1 = seg[32 + l]: two shuffles per component
DEV void st_transpose(const float4 A, const float4 B, int lane, float4& T0, float4& T1) {
  const bool lo = lane < 16, ev = !(lane & 1);
  const int src1 = ev ? (lane >> 1) : 16 + (lane >> 1);
  const int src2 = ev ? 16 + (lane >> 1) : (lane >> 1);
  const float4 o1 = lo ? A : B, o2 = lo ? B : A;
  float4 r1, r2;
  r1.x = __shfl_sync(FULL, o1.x, src1); r1.y = __shfl_sync(FULL, o1.y, src1); r1.z = __shfl_sync(FULL, o1.z, src1); r1.w = __shfl_sync(FULL, o1.w, src1);
  r2.x = __shfl_sync(FULL, o2.x, src2); r2.y = __shfl_sync(FULL, o2.y, src2); r2.z = __shfl_sync(FULL, o2.z, src2); r2.w = __shfl_sync(FULL, o2.w, src2);
  T0 = ev ? r1 : r2;
  T1 = ev ? r2 : r1;
}

struct Params {
  const uint4* branch;   // bf16 [T, 8192], the previous kernel's output (plain / .cs loads after griddepcontrol.wait)
  const float4* stream;  // fp32 [T, 8192]
  uint4* out;            // bf16 [T, 8192]
  float4* new_stream;    // fp32 [T, 8192]
  const uint4* post_w;   // bf16 [8192] (SCALE only), a prepare()-time constant
  const uint4* pre_w;    // bf16 [8192]
  const float4* alpha;   // fp32 [8192]
  const float4* beta;    // fp32 [8192]
  float post_eps, pre_eps;
  int rev;  // PF-024: 1 = the CTAs take the rows from the last one down (the producer's L2-resident tail first)
};

// SCALE = boundary 2 (input-scale post norm with a post weight); !SCALE = boundary 1 (plain post norm, no post weight)
template <bool SCALE, int LDH, int WH, bool SK16, int PF>
__global__ void __launch_bounds__(NT) bk(const Params p) {
  __shared__ float sm[2 * NW];
  const int t = threadIdx.x, lane = t & 31;
  const size_t rb = (size_t)(p.rev ? (int)gridDim.x - 1 - (int)blockIdx.x : (int)blockIdx.x) * ROW4;
  uint4 bv[2];
  float4 sv[2][2];
  float2 vals[2][4];
  if (PF >= 1 && t == 0 && blockIdx.x < 2 * 132) {  // the first wave's CTAs pull the (constant) weights into L2 before anything else, ahead of the PDL wait
    prefetch_l2(p.alpha, HID * 4);
    prefetch_l2(p.beta, HID * 4);
    prefetch_l2(p.pre_w, HID * 2);
    if (SCALE) prefetch_l2(p.post_w, HID * 2);
    if (PF >= 2) prefetch_l2(p.stream + 2 * rb, HID * 4);  // PF 2: also this CTA's own stream row (a pure input at boundary 1)
  }
  griddep_wait();
#pragma unroll
  for (int pk = 0; pk < 2; ++pk) {
    const int idx = t + pk * NT;
    bv[pk] = ldd<LDH>(p.branch + rb + idx);
    sv[pk][0] = ldd<LDH>(p.stream + 2 * (rb + idx));
    sv[pk][1] = ldd<LDH>(p.stream + 2 * (rb + idx) + 1);
  }
  float ss = 0.f;
#pragma unroll
  for (int pk = 0; pk < 2; ++pk) {
    const int idx = t + pk * NT;
    uint4 wv = make_uint4(0u, 0u, 0u, 0u);
    if (SCALE) wv = ldw<WH>(p.post_w + idx);
    const uint32_t bw[4] = {bv[pk].x, bv[pk].y, bv[pk].z, bv[pk].w};
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 v = bf2f(bw[q]);
      if (SCALE) {
        const float2 w = bf2f(ww[q]);
        v.x *= w.x;
        v.y *= w.y;
        v = rbf(v);
      }
      vals[pk][q] = v;
      ss = fmaf(v.x, v.x, ss);
      ss = fmaf(v.y, v.y, ss);
    }
  }
  ss = bsum<SK16>(ss, sm);
  const float post_rstd = rsqrtf(ss * 0.0001220703125f + p.post_eps);
  float pss = 0.f;
#pragma unroll
  for (int pk = 0; pk < 2; ++pk) {
    const int idx = t + pk * NT;
    const float4 al0 = ldw<WH>(p.alpha + 2 * idx), al1 = ldw<WH>(p.alpha + 2 * idx + 1);
    const float4 be0 = ldw<WH>(p.beta + 2 * idx), be1 = ldw<WH>(p.beta + 2 * idx + 1);
    const float ga[8] = {al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w};
    const float gb[8] = {be0.x, be0.y, be0.z, be0.w, be1.x, be1.y, be1.z, be1.w};
    const float sx[8] = {sv[pk][0].x, sv[pk][0].y, sv[pk][0].z, sv[pk][0].w, sv[pk][1].x, sv[pk][1].y, sv[pk][1].z, sv[pk][1].w};
    float ns[8];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 nb = vals[pk][q];
      nb.x *= post_rstd;
      nb.y *= post_rstd;
      nb = rbf(nb);
      // SGLang's `ga * s + gb * normed` exactly as written: nvcc contracts it the same way (checked bit-exact on 10^8 elements)
      const float2 n2 = make_float2(ga[2 * q] * sx[2 * q] + gb[2 * q] * nb.x, ga[2 * q + 1] * sx[2 * q + 1] + gb[2 * q + 1] * nb.y);
      ns[2 * q] = n2.x;
      ns[2 * q + 1] = n2.y;
      vals[pk][q] = n2;
      pss = fmaf(n2.x, n2.x, pss);
      pss = fmaf(n2.y, n2.y, pss);
    }
    float4 T0, T1;
    st_transpose(make_float4(ns[0], ns[1], ns[2], ns[3]), make_float4(ns[4], ns[5], ns[6], ns[7]), lane, T0, T1);
    const size_t nb = 2 * (rb + (t - lane) + pk * NT);  // the warp's 64 float4 of this pack start here; 512 contiguous bytes per store instruction
    p.new_stream[nb + lane] = T0;
    p.new_stream[nb + 32 + lane] = T1;
  }
  pss = bsum<SK16>(pss, sm + NW);
  const float pre_rstd = rsqrtf(pss * 0.0001220703125f + p.pre_eps);
#pragma unroll
  for (int pk = 0; pk < 2; ++pk) {
    const int idx = t + pk * NT;
    const uint4 wv = ldw<WH>(p.pre_w + idx);
    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};
    uint32_t ow[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      float2 v = vals[pk][q];
      v.x *= pre_rstd;
      v.y *= pre_rstd;
      const float2 w = bf2f(ww[q]);
      v.x *= w.x;
      v.y *= w.y;
      ow[q] = f2bf(v.x, v.y);
    }
    p.out[rb + idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);
  }
  griddep_launch();
}

template <bool SCALE, int LDH, int WH, bool SK16, int PF>
static void launch_b(const Params& p, int T, cudaStream_t st) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)T);
  cfg.blockDim = dim3(NT);
  cfg.dynamicSmemBytes = 0;
  cfg.stream = st;
  cudaLaunchAttribute la[1];
  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  la[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = la;
  cfg.numAttrs = 1;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, bk<SCALE, LDH, WH, SK16, PF>, p));
}
}  // namespace pf14

// kind = flavor * NV + variant (NV = 3 lean / 8 full); flavor 0 = boundary 1, 1 = boundary 2; variants (loads, weights, reductions):
//   0 plain / __ldg / full tree   1 plain / __ldg / skip-the-zero-step   2 .cs / __ldg / skip   3 no_allocate / __ldg / skip   4 .cs / evict_last / skip   5 no_allocate / evict_last / skip
//   6 = 2 + L2 prefetch of the weights at kernel start   7 = 6 + L2 prefetch of the CTA's stream row
void pf14_boundary(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w, torch::Tensor pre_w,
                   torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t kind) {
  using namespace pf14;
  TORCH_CHECK(branch.is_contiguous() && branch.dim() == 2 && branch.size(1) == HID && branch.scalar_type() == torch::kBFloat16, "branch");
  TORCH_CHECK(stream.is_contiguous() && stream.sizes() == branch.sizes() && stream.scalar_type() == torch::kFloat32, "stream");
  TORCH_CHECK(out.is_contiguous() && out.sizes() == branch.sizes() && out.scalar_type() == torch::kBFloat16, "out");
  TORCH_CHECK(new_stream.is_contiguous() && new_stream.sizes() == branch.sizes() && new_stream.scalar_type() == torch::kFloat32, "new_stream");
  TORCH_CHECK(post_w.numel() == HID && post_w.scalar_type() == torch::kBFloat16 && pre_w.numel() == HID && pre_w.scalar_type() == torch::kBFloat16, "weights");
  TORCH_CHECK(alpha.numel() == HID && alpha.scalar_type() == torch::kFloat32 && beta.numel() == HID && beta.scalar_type() == torch::kFloat32, "gates");
  Params p;
  p.branch = reinterpret_cast<const uint4*>(branch.data_ptr());
  p.stream = reinterpret_cast<const float4*>(stream.data_ptr());
  p.out = reinterpret_cast<uint4*>(out.data_ptr());
  p.new_stream = reinterpret_cast<float4*>(new_stream.data_ptr());
  p.post_w = reinterpret_cast<const uint4*>(post_w.data_ptr());
  p.pre_w = reinterpret_cast<const uint4*>(pre_w.data_ptr());
  p.alpha = reinterpret_cast<const float4*>(alpha.data_ptr());
  p.beta = reinterpret_cast<const float4*>(beta.data_ptr());
  p.post_eps = (float)post_eps;
  p.pre_eps = (float)pre_eps;
  p.rev = kind >= 100 ? 1 : 0;
  kind = kind % 100;
  const int T = (int)branch.size(0);
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  switch (kind) {
    case 0: launch_b<false, 0, 0, false, 0>(p, T, st); break;
    case 1: launch_b<false, 0, 0, true, 0>(p, T, st); break;
    case 2: launch_b<false, 1, 0, true, 0>(p, T, st); break;
    case 3: launch_b<true, 0, 0, false, 0>(p, T, st); break;
    case 4: launch_b<true, 0, 0, true, 0>(p, T, st); break;
    case 5: launch_b<true, 1, 0, true, 0>(p, T, st); break;

    default: TORCH_CHECK(false, "pf14 kind");
  }
}
"""
_pf14_CPP_SRC = r"""void pf14_boundary(torch::Tensor branch, torch::Tensor stream, torch::Tensor out, torch::Tensor new_stream, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t kind);"""
_pf14_EXT = {}
_pf14_EXT_LOCK = threading.Lock()


def _pf14_ext():
    """PF-014's extension (built by prepare() in its own host thread, looked up by name at call time)."""
    with _pf14_EXT_LOCK:
        if "ext" not in _pf14_EXT:
            flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
            key = hashlib.sha1((_pf14_CUDA_SRC + _pf14_CPP_SRC + " ".join(flags)).encode()).hexdigest()[:12]
            _pf14_EXT["ext"] = load_inline(name="pf014_bnd_" + key, cpp_sources=_pf14_CPP_SRC, cuda_sources=_pf14_CUDA_SRC,
                                           functions=["pf14_boundary"], extra_cuda_cflags=flags, verbose=False)
    return _pf14_EXT["ext"]


# =====================================================================================================================
# PFT-016 (B3): the boundary pair without the s1 FP32 round trip (boundary 1 writes h + rstd1 [T]; boundary 2 rebuilds s1 from s, a, rstd1 in registers)
# =====================================================================================================================
# The pair is write-bound (FP32 stores at 2.1-2.4 TB/s vs reads at 3.7-4.5): dropping s1 removes its 32 KB/row write and 32 KB/row re-read; boundary 2 reads s (fp32) and a (bf16)
# instead, -8 KB/row net, and no FP32 write. The gates are fused in prepare() (a21 = a2 * a1, b21 = a2 * b1: FP32 reassociation only); h, rstd1 and every bf16 rounding point are
# PF-014's (bitwise h; s2 differs from the champion only by the reassociation, rel ~5e-8). 512 threads, __launch_bounds__(512, 2): 64 registers, 2 CTAs per SM.
# PF16_ON: used for PF16_MIN_T <= T (and where PF-014 / PF-024 run, i.e. T >= 192); SGLang's kernel stays below. Variants follow PF-014's (.cs loads below PF14_CS_MAX_T).
PF16_ON = True
PF16_MIN_T = 192
PF16_S_CS = 0      # 1: boundary 2 reads s with ld.global.cs (T > PF14_MAX_T only)

_pf16_CUDA_SRC = '\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cuda_bf16.h>\n#include <cuda_runtime.h>\n#include <stdint.h>\n#include <vector>\n#include <type_traits>\n\n#define DEV __device__ __forceinline__\n\nnamespace p871_v2_16 {\nconstexpr int HID = 8192, NT = 512, NW = NT / 32, ROW4 = HID / 8;\nconstexpr unsigned FULL = 0xffffffffu;\n\nDEV void griddep_wait() { asm volatile("griddepcontrol.wait;\\n" ::: "memory"); }\nDEV void griddep_launch() { asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory"); }\n\nDEV float2 bf2f(uint32_t u) { return make_float2(__uint_as_float(u << 16), __uint_as_float(u & 0xffff0000u)); }\nDEV uint32_t f2bf(float x, float y) {\n  const __nv_bfloat162 r = __floats2bfloat162_rn(x, y);\n  return *reinterpret_cast<const uint32_t*>(&r);\n}\nDEV float2 rbf(float2 v) { return bf2f(f2bf(v.x, v.y)); }\n\ntemplate <int LDH> DEV uint4 ldd(const uint4* p) { if (LDH == 1) return __ldcs(p); return *p; }\ntemplate <int LDH> DEV float4 ldd(const float4* p) { if (LDH == 1) return __ldcs(p); return *p; }\n\nDEV float wsum(float v) {\n#pragma unroll\n  for (int o = 16; o >= 1; o >>= 1) v += __shfl_xor_sync(FULL, v, o);\n  return v;\n}\nDEV float wsum16(float v) {\n#pragma unroll\n  for (int o = 8; o >= 1; o >>= 1) v += __shfl_xor_sync(FULL, v, o);\n  return v;\n}\n// PF-014\'s bsum (SGLang\'s cta::reduce_sum<512>; SK16 skips the exact-zero step: bitwise the same value)\ntemplate <bool SK16> DEV float bsum(float v, float* sm) {\n  v = wsum(v);\n  const int lane = threadIdx.x & 31;\n  if (lane == 0) sm[threadIdx.x >> 5] = v;\n  __syncthreads();\n  if (SK16) return wsum16(sm[lane & (NW - 1)]);\n  return wsum(lane < NW ? sm[lane] : 0.f);\n}\n\n// PF-014\'s store permutation: lane l holds A = seg[2 l], B = seg[2 l + 1]; returns T0 = seg[l], T1 = seg[32 + l] (512 contiguous bytes per store instruction)\nDEV void st_transpose(const float4 A, const float4 B, int lane, float4& T0, float4& T1) {\n  const bool lo = lane < 16, ev = !(lane & 1);\n  const int src1 = ev ? (lane >> 1) : 16 + (lane >> 1);\n  const int src2 = ev ? 16 + (lane >> 1) : (lane >> 1);\n  const float4 o1 = lo ? A : B, o2 = lo ? B : A;\n  float4 r1, r2;\n  r1.x = __shfl_sync(FULL, o1.x, src1); r1.y = __shfl_sync(FULL, o1.y, src1); r1.z = __shfl_sync(FULL, o1.z, src1); r1.w = __shfl_sync(FULL, o1.w, src1);\n  r2.x = __shfl_sync(FULL, o2.x, src2); r2.y = __shfl_sync(FULL, o2.y, src2); r2.z = __shfl_sync(FULL, o2.z, src2); r2.w = __shfl_sync(FULL, o2.w, src2);\n  T0 = ev ? r1 : r2;\n  T1 = ev ? r2 : r1;\n}\n\nstruct B1 {\n  const uint4* branch;   // a: bf16 [T, 8192], the o GEMM\'s output\n  const float4* stream;  // s: fp32 [T, 8192] (input, read only)\n  uint4* out;            // h: bf16 [T, 8192]\n  float* rstd;           // rstd1: fp32 [T]\n  const uint4* pre_w;    // bf16 [8192] (1 + pre_ffn_norm)\n  const float4* alpha;   // a1\n  const float4* beta;    // b1\n  float post_eps, pre_eps;\n};\n\n// boundary 1 without s1: PF-014 flavor 0\'s arithmetic (h bitwise); s1 lives only in registers\ntemplate <int LDH, bool SK16>\n__global__ void __launch_bounds__(NT, 2) b1n(const B1 p) {\n  __shared__ float sm[2 * NW];\n  const int t = threadIdx.x;\n  const int row = (int)blockIdx.x;\n  const size_t rb = (size_t)row * ROW4;\n  uint4 bv[2];\n  float4 sv[2][2];\n  float2 vals[2][4];\n  griddep_wait();\n  const float4 ea1 = __ldg(p.alpha + 2*t+1);\n  const float4 eb1 = __ldg(p.beta + 2*t+1);\n#pragma unroll\n  for (int pk = 0; pk < 2; ++pk) {\n    const int idx = t + pk * NT;\n    bv[pk] = ldd<LDH>(p.branch + rb + idx);\n    sv[pk][0] = ldd<LDH>(p.stream + 2 * (rb + idx));\n    sv[pk][1] = ldd<LDH>(p.stream + 2 * (rb + idx) + 1);\n  }\n  float ss = 0.f;\n#pragma unroll\n  for (int pk = 0; pk < 2; ++pk) {\n    const uint32_t bw[4] = {bv[pk].x, bv[pk].y, bv[pk].z, bv[pk].w};\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      const float2 v = bf2f(bw[q]);\n      vals[pk][q] = v;\n      ss = fmaf(v.x, v.x, ss);\n      ss = fmaf(v.y, v.y, ss);\n    }\n  }\n  ss = bsum<SK16>(ss, sm);\n  const float post_rstd = rsqrtf(ss * 0.0001220703125f + p.post_eps);\n  if (t == 0) p.rstd[row] = post_rstd;\n  float pss = 0.f;\n#pragma unroll\n  for (int pk = 0; pk < 2; ++pk) {\n    const int idx = t + pk * NT;\n    const float4 al0 = __ldg(p.alpha + 2 * idx), al1 = pk == 0 ? ea1 : __ldg(p.alpha + 2 * idx + 1);\n    const float4 be0 = __ldg(p.beta + 2 * idx), be1 = pk == 0 ? eb1 : __ldg(p.beta + 2 * idx + 1);\n    const float ga[8] = {al0.x, al0.y, al0.z, al0.w, al1.x, al1.y, al1.z, al1.w};\n    const float gb[8] = {be0.x, be0.y, be0.z, be0.w, be1.x, be1.y, be1.z, be1.w};\n    const float sx[8] = {sv[pk][0].x, sv[pk][0].y, sv[pk][0].z, sv[pk][0].w, sv[pk][1].x, sv[pk][1].y, sv[pk][1].z, sv[pk][1].w};\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      float2 nb = vals[pk][q];\n      nb.x *= post_rstd;\n      nb.y *= post_rstd;\n      nb = rbf(nb);\n      const float2 n2 = make_float2(ga[2 * q] * sx[2 * q] + gb[2 * q] * nb.x, ga[2 * q + 1] * sx[2 * q + 1] + gb[2 * q + 1] * nb.y);\n      vals[pk][q] = n2;\n      pss = fmaf(n2.x, n2.x, pss);\n      pss = fmaf(n2.y, n2.y, pss);\n    }\n  }\n  pss = bsum<SK16>(pss, sm + NW);\n  const float pre_rstd = rsqrtf(pss * 0.0001220703125f + p.pre_eps);\n#pragma unroll\n  for (int pk = 0; pk < 2; ++pk) {\n    const int idx = t + pk * NT;\n    const uint4 wv = __ldg(p.pre_w + idx);\n    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};\n    uint32_t ow[4];\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      float2 v = vals[pk][q];\n      v.x *= pre_rstd;\n      v.y *= pre_rstd;\n      const float2 w = bf2f(ww[q]);\n      v.x *= w.x;\n      v.y *= w.y;\n      ow[q] = f2bf(v.x, v.y);\n    }\n    p.out[rb + idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);\n  }\n  griddep_launch();\n}\n\ntemplate <int LDH, bool SK16>\n__global__ void __launch_bounds__(NT, 2) b1n4(const B1 p) {\n  __shared__ float sm[2 * NW];\n  constexpr int NP = HID / (4 * NT);\n  const int t = threadIdx.x, row = (int)blockIdx.x;\n  const size_t rb = (size_t)row * (HID / 4);\n  const uint2* branch = reinterpret_cast<const uint2*>(p.branch);\n  const uint2* pre = reinterpret_cast<const uint2*>(p.pre_w);\n  uint2* out = reinterpret_cast<uint2*>(p.out);\n  float4 sv[NP]; uint2 bv[NP]; float2 vals[NP][2];\n  griddep_wait();\n#pragma unroll\n  for (int pk=0; pk<NP; ++pk) {\n    const int idx = t + pk*NT;\n    bv[pk] = LDH ? __ldcs(branch + rb + idx) : branch[rb + idx];\n    sv[pk] = ldd<LDH>(p.stream + rb + idx);\n  }\n  float ss=0.f;\n#pragma unroll\n  for (int pk=0; pk<NP; ++pk) {\n    const uint32_t bw[2] = {bv[pk].x,bv[pk].y};\n#pragma unroll\n    for (int q=0; q<2; ++q) {\n      const float2 v=bf2f(bw[q]); vals[pk][q]=v;\n      ss=fmaf(v.x,v.x,ss); ss=fmaf(v.y,v.y,ss);\n    }\n  }\n  ss=bsum<SK16>(ss,sm);\n  const float r=rsqrtf(ss*0.0001220703125f+p.post_eps);\n  if(t==0) p.rstd[row]=r;\n  float pss=0.f;\n#pragma unroll\n  for (int pk=0; pk<NP; ++pk) {\n    const int idx=t+pk*NT;\n    const float4 ga=__ldg(p.alpha+idx), gb=__ldg(p.beta+idx);\n    const float aa[4]={ga.x,ga.y,ga.z,ga.w}, bb[4]={gb.x,gb.y,gb.z,gb.w};\n    const float sx[4]={sv[pk].x,sv[pk].y,sv[pk].z,sv[pk].w};\n#pragma unroll\n    for(int q=0;q<2;++q) {\n      float2 v=vals[pk][q]; v.x*=r; v.y*=r; v=rbf(v);\n      v=make_float2(aa[2*q]*sx[2*q]+bb[2*q]*v.x,aa[2*q+1]*sx[2*q+1]+bb[2*q+1]*v.y);\n      vals[pk][q]=v; pss=fmaf(v.x,v.x,pss); pss=fmaf(v.y,v.y,pss);\n    }\n  }\n  pss=bsum<SK16>(pss,sm+NW);\n  const float rpre=rsqrtf(pss*0.0001220703125f+p.pre_eps);\n#pragma unroll\n  for(int pk=0;pk<NP;++pk) {\n    const int idx=t+pk*NT;\n    const uint2 wv=__ldg(pre+idx); const uint32_t ww[2]={wv.x,wv.y}; uint32_t ow[2];\n#pragma unroll\n    for(int q=0;q<2;++q) {\n      float2 v=vals[pk][q]; v.x*=rpre; v.y*=rpre;\n      const float2 w=bf2f(ww[q]); v.x*=w.x; v.y*=w.y;\n      ow[q]=f2bf(v.x,v.y);\n    }\n    out[rb+idx]=make_uint2(ow[0],ow[1]);\n  }\n  griddep_launch();\n}\n\nstruct B2 {\n  const uint4* f;        // bf16 [T, 8192], the unpooler GEMM\'s output\n  const uint4* a;        // bf16 [T, 8192], the o GEMM\'s output\n  const float4* s;       // fp32 [T, 8192], the layer\'s input stream (read only)\n  const float* rstd1;    // fp32 [T], from b1n\n  uint4* out;            // hidden: bf16 [T, 8192]\n  float4* s2;            // fp32 [T, 8192]\n  const uint4* post_w;   // bf16 [8192] (1 + post_ffn_norm)\n  const uint4* pre_w;    // bf16 [8192] (1 + next_pre_attn_norm)\n  const float4* a21;     // a2 * a1 (prepare())\n  const float4* b21;     // a2 * b1 (prepare())\n  const float4* b2;      // b2\n  float post_eps, pre_eps;\n  int rev;               // PF-024: rows from the last one down (the unpooler\'s L2-resident tail first)\n};\n\n// boundary 2 rebuilding s1: s2 = a21 s + b21 rbf(a rstd1) + b2 rbf(rbf(f post_w) rstd2); one pack at a time after the first reduction (64 registers)\ntemplate <int LDH, bool SK16, int SLDH>\n__global__ void __launch_bounds__(NT, 2) b2r(const B2 p) {\n  __shared__ float sm[2 * NW];\n  const int t = threadIdx.x, lane = t & 31;\n  const int row = p.rev ? ((int)gridDim.x - 1 - (int)blockIdx.x) : (int)blockIdx.x;\n  const size_t rb = (size_t)row * ROW4;\n  griddep_wait();\n  const uint4 early_a = ldd<LDH>(p.a + rb + t);\n  const float4 early_s0 = ldd<SLDH>(p.s + 2 * (rb + t));\n  const float4 early_s1 = ldd<SLDH>(p.s + 2 * (rb + t) + 1);\n  const float r1 = p.rstd1[row];\n  uint4 fv[2];\n  float2 fvals[2][4];\n#pragma unroll\n  for (int pk = 0; pk < 2; ++pk) fv[pk] = ldd<LDH>(p.f + rb + t + pk * NT);\n  float ss = 0.f;\n#pragma unroll\n  for (int pk = 0; pk < 2; ++pk) {\n    const int idx = t + pk * NT;\n    const uint4 wv = __ldg(p.post_w + idx);\n    const uint32_t fw[4] = {fv[pk].x, fv[pk].y, fv[pk].z, fv[pk].w};\n    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      float2 v = bf2f(fw[q]);\n      const float2 w = bf2f(ww[q]);\n      v.x *= w.x;\n      v.y *= w.y;\n      v = rbf(v);\n      fvals[pk][q] = v;\n      ss = fmaf(v.x, v.x, ss);\n      ss = fmaf(v.y, v.y, ss);\n    }\n  }\n  ss = bsum<SK16>(ss, sm);\n  const float r2 = rsqrtf(ss * 0.0001220703125f + p.post_eps);\n  float pss = 0.f;\n#pragma unroll\n  for (int pk = 0; pk < 2; ++pk) {\n    const int idx = t + pk * NT;\n    const uint4 av = pk == 0 ? early_a : ldd<LDH>(p.a + rb + idx);\n    const float4 sv0 = pk == 0 ? early_s0 : ldd<SLDH>(p.s + 2 * (rb + idx));\n    const float4 sv1 = pk == 0 ? early_s1 : ldd<SLDH>(p.s + 2 * (rb + idx) + 1);\n    const float4 ga0 = __ldg(p.a21 + 2 * idx), ga1 = __ldg(p.a21 + 2 * idx + 1);\n    const float4 gb0 = __ldg(p.b21 + 2 * idx), gb1 = __ldg(p.b21 + 2 * idx + 1);\n    const float4 gc0 = __ldg(p.b2 + 2 * idx), gc1 = __ldg(p.b2 + 2 * idx + 1);\n    const float ga[8] = {ga0.x, ga0.y, ga0.z, ga0.w, ga1.x, ga1.y, ga1.z, ga1.w};\n    const float gb[8] = {gb0.x, gb0.y, gb0.z, gb0.w, gb1.x, gb1.y, gb1.z, gb1.w};\n    const float gc[8] = {gc0.x, gc0.y, gc0.z, gc0.w, gc1.x, gc1.y, gc1.z, gc1.w};\n    const float sx[8] = {sv0.x, sv0.y, sv0.z, sv0.w, sv1.x, sv1.y, sv1.z, sv1.w};\n    const uint32_t aw[4] = {av.x, av.y, av.z, av.w};\n    float ns[8];\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      float2 n1 = bf2f(aw[q]);\n      n1.x *= r1;\n      n1.y *= r1;\n      n1 = rbf(n1);  // boundary 1\'s normed branch, bitwise\n      float2 n2 = fvals[pk][q];\n      n2.x *= r2;\n      n2.y *= r2;\n      n2 = rbf(n2);\n      const float2 o = make_float2(ga[2 * q] * sx[2 * q] + gb[2 * q] * n1.x + gc[2 * q] * n2.x,\n                                   ga[2 * q + 1] * sx[2 * q + 1] + gb[2 * q + 1] * n1.y + gc[2 * q + 1] * n2.y);\n      ns[2 * q] = o.x;\n      ns[2 * q + 1] = o.y;\n      fvals[pk][q] = o;\n      pss = fmaf(o.x, o.x, pss);\n      pss = fmaf(o.y, o.y, pss);\n    }\n    float4 T0, T1;\n    st_transpose(make_float4(ns[0], ns[1], ns[2], ns[3]), make_float4(ns[4], ns[5], ns[6], ns[7]), lane, T0, T1);\n    const size_t nb = 2 * (rb + (t - lane) + pk * NT);\n    p.s2[nb + lane] = T0;\n    p.s2[nb + 32 + lane] = T1;\n  }\n  pss = bsum<SK16>(pss, sm + NW);\n  const float pre_rstd = rsqrtf(pss * 0.0001220703125f + p.pre_eps);\n#pragma unroll\n  for (int pk = 0; pk < 2; ++pk) {\n    const int idx = t + pk * NT;\n    const uint4 wv = __ldg(p.pre_w + idx);\n    const uint32_t ww[4] = {wv.x, wv.y, wv.z, wv.w};\n    uint32_t ow[4];\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      float2 v = fvals[pk][q];\n      v.x *= pre_rstd;\n      v.y *= pre_rstd;\n      const float2 w = bf2f(ww[q]);\n      v.x *= w.x;\n      v.y *= w.y;\n      ow[q] = f2bf(v.x, v.y);\n    }\n    p.out[rb + idx] = make_uint4(ow[0], ow[1], ow[2], ow[3]);\n  }\n  griddep_launch();\n}\n\n\n// PFT-871: early launch of this consumer; its device completion wait is unchanged.\n// During eager execution the ordinary programmatic launch remains in force.\nstatic void pf871_early(cudaStream_t stream) {\n  cudaStreamCaptureStatus status;\n  cudaGraph_t graph = nullptr;\n  unsigned long long id = 0;\n  const cudaGraphNode_t* tail = nullptr;\n  size_t ntail = 0;\n#if CUDART_VERSION >= 13000\n  const cudaGraphEdgeData* tail_edges = nullptr;\n  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(stream, &status, &id, &graph, &tail, &tail_edges, &ntail));\n#else\n  C10_CUDA_CHECK(cudaStreamGetCaptureInfo_v3(stream, &status, &id, &graph, &tail, nullptr, &ntail));\n#endif\n  if (status != cudaStreamCaptureStatusActive) return;\n  TORCH_CHECK(ntail == 1, "boundary capture tail");\n  cudaGraphNode_t consumer = tail[0];\n  size_t n = 0;\n#if CUDART_VERSION >= 13000\n  C10_CUDA_CHECK(cudaGraphNodeGetDependencies(consumer, nullptr, nullptr, &n));\n#else\n  C10_CUDA_CHECK(cudaGraphNodeGetDependencies_v2(consumer, nullptr, nullptr, &n));\n#endif\n  std::vector<cudaGraphNode_t> from(n);\n  std::vector<cudaGraphEdgeData> edge(n);\n#if CUDART_VERSION >= 13000\n  C10_CUDA_CHECK(cudaGraphNodeGetDependencies(consumer, from.data(), edge.data(), &n));\n#else\n  C10_CUDA_CHECK(cudaGraphNodeGetDependencies_v2(consumer, from.data(), edge.data(), &n));\n#endif\n  for (size_t i=0; i<n; ++i) {\n    if (edge[i].type != cudaGraphDependencyTypeProgrammatic || edge[i].from_port != 1) continue;\n    auto next = edge[i];\n    next.from_port = 2;\n#if CUDART_VERSION >= 13000\n    C10_CUDA_CHECK(cudaGraphRemoveDependencies(graph, &from[i], &consumer, &edge[i], 1));\n    C10_CUDA_CHECK(cudaGraphAddDependencies(graph, &from[i], &consumer, &next, 1));\n#else\n    C10_CUDA_CHECK(cudaGraphRemoveDependencies_v2(graph, &from[i], &consumer, &edge[i], 1));\n    C10_CUDA_CHECK(cudaGraphAddDependencies_v2(graph, &from[i], &consumer, &next, 1));\n#endif\n  }\n}\n\ntemplate <typename K, typename P>\nstatic void launch(K kernel, const P& p, int T, cudaStream_t st) {\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3((unsigned)T);\n  cfg.blockDim = dim3(NT);\n  cfg.dynamicSmemBytes = 0;\n  cfg.stream = st;\n  cudaLaunchAttribute la[1];\n  la[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  la[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = la;\n  cfg.numAttrs = 1;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kernel, p));\n  if (((2 & 1) && std::is_same<P, B1>::value) || ((2 & 2) && std::is_same<P, B2>::value)) pf871_early(st);\n}\n\n#define PF16_B1_LIST(X) X(0, false) X(0, true) X(1, false) X(1, true)\n#define PF16_B2_LIST(X) X(0, false, 0) X(0, true, 0) X(1, false, 0) X(1, true, 0) X(0, false, 1) X(0, true, 1) X(1, false, 1) X(1, true, 1)\n}  // namespace p871_v2_16\n\n// the max-L1 carveout (the 128 KB of per-column weights every row re-reads stay in L1); host-only function attributes, set by prepare() before any capture\nvoid pf16_init() {\n  using namespace p871_v2_16;\n#define PF16_SET1(L, S) C10_CUDA_CHECK(cudaFuncSetAttribute(b1n<L, S>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxL1));\n#define PF16_SET2(L, S, D) C10_CUDA_CHECK(cudaFuncSetAttribute(b2r<L, S, D>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxL1));\n  PF16_B1_LIST(PF16_SET1)\n#define PF200_SET1(L, S) C10_CUDA_CHECK(cudaFuncSetAttribute(b1n4<L,S>, cudaFuncAttributePreferredSharedMemoryCarveout, (int)cudaSharedmemCarveoutMaxL1));\n  PF16_B1_LIST(PF200_SET1)\n  PF16_B2_LIST(PF16_SET2)\n}\n\n// registers / local bytes of every instantiation (b1n x 4, then b2r x 8)\nstd::vector<int64_t> pf16_attrs() {\n  using namespace p871_v2_16;\n  std::vector<int64_t> r;\n  cudaFuncAttributes fa;\n#define PF16_ATT1(L, S) C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, b1n<L, S>)); r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n#define PF16_ATT2(L, S, D) C10_CUDA_CHECK(cudaFuncGetAttributes(&fa, b2r<L, S, D>)); r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  PF16_B1_LIST(PF16_ATT1)\n  PF16_B2_LIST(PF16_ATT2)\n#define PF200_ATT1(L, S) C10_CUDA_CHECK(cudaFuncGetAttributes(&fa,b1n4<L,S>)); r.push_back(fa.numRegs); r.push_back((int64_t)fa.localSizeBytes);\n  PF16_B1_LIST(PF200_ATT1)\n  return r;\n}\n\n// kind bits: 1 = .cs loads of the streaming data, 2 = SK16 reductions\nvoid pf16_b1(torch::Tensor a, torch::Tensor s, torch::Tensor h, torch::Tensor rstd, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta,\n             double post_eps, double pre_eps, int64_t kind) {\n  using namespace p871_v2_16;\n  TORCH_CHECK(a.is_contiguous() && a.dim() == 2 && a.size(1) == HID && a.scalar_type() == torch::kBFloat16, "a");\n  TORCH_CHECK(s.is_contiguous() && s.sizes() == a.sizes() && s.scalar_type() == torch::kFloat32, "s");\n  TORCH_CHECK(h.is_contiguous() && h.sizes() == a.sizes() && h.scalar_type() == torch::kBFloat16, "h");\n  TORCH_CHECK(rstd.is_contiguous() && rstd.numel() == a.size(0) && rstd.scalar_type() == torch::kFloat32, "rstd");\n  TORCH_CHECK(pre_w.numel() == HID && pre_w.scalar_type() == torch::kBFloat16, "pre_w");\n  TORCH_CHECK(alpha.numel() == HID && alpha.scalar_type() == torch::kFloat32 && beta.numel() == HID && beta.scalar_type() == torch::kFloat32, "gates");\n  B1 p;\n  p.branch = reinterpret_cast<const uint4*>(a.data_ptr());\n  p.stream = reinterpret_cast<const float4*>(s.data_ptr());\n  p.out = reinterpret_cast<uint4*>(h.data_ptr());\n  p.rstd = rstd.data_ptr<float>();\n  p.pre_w = reinterpret_cast<const uint4*>(pre_w.data_ptr());\n  p.alpha = reinterpret_cast<const float4*>(alpha.data_ptr());\n  p.beta = reinterpret_cast<const float4*>(beta.data_ptr());\n  p.post_eps = (float)post_eps;\n  p.pre_eps = (float)pre_eps;\n  const int T = (int)a.size(0);\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  if (T < 2048) {\n  switch (kind & 3) {\n    case 0: launch(b1n4<0, false>, p, T, st); break;\n    case 1: launch(b1n4<1, false>, p, T, st); break;\n    case 2: launch(b1n4<0, true>, p, T, st); break;\n    default: launch(b1n4<1, true>, p, T, st); break;\n  }\n    return;\n  }\n  switch (kind & 3) {\n    case 0: launch(b1n<0, false>, p, T, st); break;\n    case 1: launch(b1n<1, false>, p, T, st); break;\n    case 2: launch(b1n<0, true>, p, T, st); break;\n    default: launch(b1n<1, true>, p, T, st); break;\n  }\n}\n\n// kind bits: 1 = .cs loads of f / a, 2 = SK16 reductions, 4 = rows last-to-first, 8 = .cs loads of s\nvoid pf16_b2(torch::Tensor f, torch::Tensor a, torch::Tensor s, torch::Tensor rstd1, torch::Tensor out, torch::Tensor s2, torch::Tensor post_w, torch::Tensor pre_w,\n             torch::Tensor a21, torch::Tensor b21, torch::Tensor b2, double post_eps, double pre_eps, int64_t kind) {\n  using namespace p871_v2_16;\n  TORCH_CHECK(f.is_contiguous() && f.dim() == 2 && f.size(1) == HID && f.scalar_type() == torch::kBFloat16, "f");\n  TORCH_CHECK(a.is_contiguous() && a.sizes() == f.sizes() && a.scalar_type() == torch::kBFloat16, "a");\n  TORCH_CHECK(s.is_contiguous() && s.sizes() == f.sizes() && s.scalar_type() == torch::kFloat32, "s");\n  TORCH_CHECK(rstd1.is_contiguous() && rstd1.numel() == f.size(0) && rstd1.scalar_type() == torch::kFloat32, "rstd1");\n  TORCH_CHECK(out.is_contiguous() && out.sizes() == f.sizes() && out.scalar_type() == torch::kBFloat16, "out");\n  TORCH_CHECK(s2.is_contiguous() && s2.sizes() == f.sizes() && s2.scalar_type() == torch::kFloat32, "s2");\n  TORCH_CHECK(post_w.numel() == HID && post_w.scalar_type() == torch::kBFloat16 && pre_w.numel() == HID && pre_w.scalar_type() == torch::kBFloat16, "weights");\n  TORCH_CHECK(a21.numel() == HID && a21.scalar_type() == torch::kFloat32 && b21.numel() == HID && b21.scalar_type() == torch::kFloat32 &&\n              b2.numel() == HID && b2.scalar_type() == torch::kFloat32, "gates");\n  B2 p;\n  p.f = reinterpret_cast<const uint4*>(f.data_ptr());\n  p.a = reinterpret_cast<const uint4*>(a.data_ptr());\n  p.s = reinterpret_cast<const float4*>(s.data_ptr());\n  p.rstd1 = rstd1.data_ptr<float>();\n  p.out = reinterpret_cast<uint4*>(out.data_ptr());\n  p.s2 = reinterpret_cast<float4*>(s2.data_ptr());\n  p.post_w = reinterpret_cast<const uint4*>(post_w.data_ptr());\n  p.pre_w = reinterpret_cast<const uint4*>(pre_w.data_ptr());\n  p.a21 = reinterpret_cast<const float4*>(a21.data_ptr());\n  p.b21 = reinterpret_cast<const float4*>(b21.data_ptr());\n  p.b2 = reinterpret_cast<const float4*>(b2.data_ptr());\n  p.post_eps = (float)post_eps;\n  p.pre_eps = (float)pre_eps;\n  p.rev = (kind & 4) ? 1 : 0;\n  const int T = (int)f.size(0);\n  cudaStream_t st = at::cuda::getCurrentCUDAStream();\n  switch ((kind & 3) | ((kind & 8) >> 1)) {\n    case 0: launch(b2r<0, false, 0>, p, T, st); break;\n    case 1: launch(b2r<1, false, 0>, p, T, st); break;\n    case 2: launch(b2r<0, true, 0>, p, T, st); break;\n    case 3: launch(b2r<1, true, 0>, p, T, st); break;\n    case 4: launch(b2r<0, false, 1>, p, T, st); break;\n    case 5: launch(b2r<1, false, 1>, p, T, st); break;\n    case 6: launch(b2r<0, true, 1>, p, T, st); break;\n    default: launch(b2r<1, true, 1>, p, T, st); break;\n  }\n}\n'
_pf16_CPP_SRC = r"""void pf16_init();
std::vector<int64_t> pf16_attrs();
void pf16_b1(torch::Tensor a, torch::Tensor s, torch::Tensor h, torch::Tensor rstd, torch::Tensor pre_w, torch::Tensor alpha, torch::Tensor beta, double post_eps, double pre_eps, int64_t kind);
void pf16_b2(torch::Tensor f, torch::Tensor a, torch::Tensor s, torch::Tensor rstd1, torch::Tensor out, torch::Tensor s2, torch::Tensor post_w, torch::Tensor pre_w, torch::Tensor a21, torch::Tensor b21, torch::Tensor b2, double post_eps, double pre_eps, int64_t kind);"""
_pf16_EXT = {}
_pf16_EXT_LOCK = threading.Lock()


def _pf16_ext():
    """PFT-016's extension (built by prepare() in its own host thread; the carveout attributes are set once, on the build)."""
    with _pf16_EXT_LOCK:
        if "ext" not in _pf16_EXT:
            flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
            key = hashlib.sha1((_pf16_CUDA_SRC + _pf16_CPP_SRC + " ".join(flags)).encode()).hexdigest()[:12]
            ext = load_inline(name="pft016_bnd_" + key, cpp_sources=_pf16_CPP_SRC, cuda_sources=_pf16_CUDA_SRC,
                              functions=["pf16_init", "pf16_attrs", "pf16_b1", "pf16_b2"], extra_cuda_cflags=flags, verbose=False)
            ext.pf16_init()
            _pf16_EXT["ext"] = ext
    return _pf16_EXT["ext"]


def _pf16_use(tokens):
    return PF16_ON and tokens >= PF16_MIN_T and _pf14_use(tokens, 0) and _pf14_use(tokens, 1)


def _pf16_kinds(tokens):
    """(boundary-1 kind, boundary-2 kind): PF-014 / PF-024's load hints, reductions and row order for this T."""
    small = tokens < PF14_CS_MAX_T
    big = tokens > PF14_MAX_T
    sk1 = (PF24_VAR[0] if big else (PF14_VAR1_SMALL if small else PF14_VAR1_LARGE)) >= 1
    sk2 = (PF24_VAR[1] if big else (PF14_VAR2_SMALL if small else PF14_VAR2_LARGE)) >= 1
    k1 = (1 if small else 0) | (2 if sk1 else 0)
    k2 = (1 if small else 0) | (2 if sk2 else 0) | (4 if (big and PF24_REV[1]) else 0) | (8 if (big and PF16_S_CS) else 0)
    return k1, k2


def _pf16_b1(a, stream, glue, tokens):
    """h, carry = boundary 1; carry is rstd1 [T] fp32 on PFT-016's path, else s1 (PF-014 / SGLang's kernel)."""
    if not _pf16_use(tokens):
        return _pf14_b1(a, stream, glue, tokens)
    h = torch.empty_like(a)
    rstd = torch.empty((tokens,), dtype=torch.float32, device=a.device)
    _pf16_ext().pf16_b1(a, stream, h, rstd, glue["pre_ffn"], glue["a1"], glue["b1"], PF_POST_EPS, PF_RMS_EPS, _pf16_kinds(tokens)[0])
    return h, rstd


def _pf16_b2(f, carry, a, stream, glue, tokens):
    """hidden, s2 = boundary 2 (carry from _pf16_b1; a: the o GEMM output; stream: the layer's input stream)."""
    if not _pf16_use(tokens):
        return _pf14_b2(f, carry, glue, tokens)
    hidden = torch.empty_like(f)
    s2 = torch.empty_like(stream)
    _pf16_ext().pf16_b2(f, a, stream, carry, hidden, s2, glue["post_ffn"], glue["next_attn"], glue["a21"], glue["b21"], glue["b2"],
                        PF_POST_EPS, PF_RMS_EPS, _pf16_kinds(tokens)[1])
    return hidden, s2


def _pf14_use(tokens, flavor=0):
    if not PF14_ON:
        return False
    return PF14_MIN_T <= tokens <= PF14_MAX_T or PF24_BIG[flavor][0] <= tokens <= PF24_BIG[flavor][1]


def _pf14_run(branch, stream, flavor, glue, tokens):
    small = tokens < PF14_CS_MAX_T
    big = tokens > PF14_MAX_T  # PF-024: only reached through PF24_BIG
    var = PF24_VAR[flavor] if big else ((PF14_VAR1_SMALL if small else PF14_VAR1_LARGE) if flavor == 0 else (PF14_VAR2_SMALL if small else PF14_VAR2_LARGE))
    rev = 100 if (big and PF24_REV[flavor]) else 0
    out = torch.empty_like(branch)
    new_stream = torch.empty_like(stream)
    if flavor == 0:  # boundary 1: plain post norm (no post weight), pre norm = (1 + pre_ffn_norm), gates a1 / b1
        _pf14_ext().pf14_boundary(branch, stream, out, new_stream, glue["pre_ffn"], glue["pre_ffn"], glue["a1"], glue["b1"], PF_POST_EPS, PF_RMS_EPS, var + rev)
    else:            # boundary 2: input-scale post norm with (1 + post_ffn_norm), pre norm = (1 + next_pre_attn_norm), gates a2 / b2
        _pf14_ext().pf14_boundary(branch, stream, out, new_stream, glue["post_ffn"], glue["next_attn"], glue["a2"], glue["b2"], PF_POST_EPS, PF_RMS_EPS, PF14_NV + var + rev)
    return out, new_stream


def _pf14_b1(a, stream, glue, tokens):
    """h, s1 = boundary 1 (a: the o GEMM output bf16 [T, 8192]; stream: fp32 [T, 8192])."""
    if _pf14_use(tokens, 0):
        return _pf14_run(a, stream, 0, glue, tokens)
    h, s1, _ = _pf_norm_residual(a, stream, PF_POST_EPS, PF_RMS_EPS, post_norm_is_input_scale=False, post_weight=None, pre_weight=glue["pre_ffn"],
                                 alpha=glue["a1"], beta=glue["b1"])
    return h, s1


def _pf14_b2(f, s1, glue, tokens):
    """hidden, s2 = boundary 2 (f: the unpooler GEMM output bf16 [T, 8192]; s1: fp32 [T, 8192])."""
    if _pf14_use(tokens, 1):
        return _pf14_run(f, s1, 1, glue, tokens)
    hidden, s2, _ = _pf_norm_residual(f, s1, PF_POST_EPS, PF_RMS_EPS, post_norm_is_input_scale=True, post_weight=glue["post_ffn"],
                                      pre_weight=glue["next_attn"], alpha=glue["a2"], beta=glue["b2"])
    return hidden, s2


# =====================================================================================================================
# PF-001: the prefill decoder layer: moe_v15's lane for the routed experts, SGLang's own path for everything else
# =====================================================================================================================
# kernel_fn, in order (T = tokens >= 200 at every prefill shape and test; every launch depends on shapes / config only):
#   qkv = attn_input @ qkv_gate^T                    cuBLAS through SGLang's _bf16_gemm_dispatch_impl         bf16 [T, 2304]
#   q, k = per-head RMSNorm (+ interleaved RoPE)     v5: ONE Triton prologue (_pf_prologue_k) = FusedQKNorm's math + baseline's
#   k, v -> FP8 (/ k_scale, v_scale) at cache_loc    / k_scale, v_scale + FP8 casts + store_cache (the pool is written in place);
#   q -> FP8 for FA3                                 it replaces FusedQKNorm, three cast kernels and store_cache
#   att = FA3 flash_attn_with_kvcache                FP8 queries (5.473 folded into the softmax scale), paged FP8 KV,
#                                                    causal, window (2047, 0) on sliding layers                bf16 [T, 1024]
#   o = rms_norm_gate(att, gate)                     SGLang's JIT per-head RMSNorm x sigmoid(gate)
#   a = o @ o_w^T                                    cuBLAS (the all-reduce: identity)
#   h, s1 = boundary(s, a)                           SGLang fused_norm_residual (JIT): s1 = a1 s + b1 bf16(rms(a)),
#                                                    h = bf16(rms(s1) (1 + w_pre_ffn))
#   logits = h @ (router_hi + router_lo)^T           two cuBLAS BF16 GEMMs with FP32 output on the hi / lo split of the FP32
#                                                    router (as SGLang above 8 tokens), on a side stream beside the pooler
#   topk = route(logits)                             SGLang fused_muse_spark_routing (JIT): sigmoid(0.177 l) + bias -> top 8,
#                                                    renormalized unbiased scores
#   p = rms_norm(h @ pooler^T) (1 + w)               cuBLAS; the norm runs in the MoE's gather (PF-002)
#   y = experts(p, local ids)                        local ids = (id - local_start) mod 256 on the device: this GPU's experts
#                                                    are 0-31, every other id is skipped. PF-002's grouped big-M NVFP4 MoE at
#                                                    every T (section above): route + gather + W13 / W2 grouped GEMMs (exact
#                                                    register decode, wgmma, FP32 accumulation) + the post-norm weighted sum.
#   f = y @ unpooler^T                               cuBLAS (T > 8: the whole unpooler)
#   hidden, s2 = boundary(s1, f)                     SGLang fused_norm_residual (post-FFN norm with input scale)
# The state is pure data (tensors, ints, bools, dicts): every extension is looked up at call time (module-level, keyed by config /
# device: the lane's extensions and side stream, the RoPE table, the router's side stream).

import torch.nn.functional as F
import triton
import triton.language as tl
from sgl_kernel.flash_attn import flash_attn_with_kvcache
from sglang.kernels.ops.muse_spark_v12.norm_gate import rms_norm_gate
from sglang.kernels.ops.muse_spark_v12.norm_residual import fused_norm_residual as _pf_norm_residual
from sglang.kernels.ops.muse_spark_v12.routing import fused_muse_spark_routing as _pf_routing
from sglang.srt.layers.quantization.unquant import _bf16_gemm_dispatch_impl as _pf_gemm_impl


class Weights(TypedDict):
    qkv_gate: torch.Tensor            # bfloat16 [2304, 8192]: q 16x64, k 2x64, v 2x64, output gate 16x64
    o: torch.Tensor                   # bfloat16 [8192, 1024]
    attn_residual_gate: torch.Tensor  # bfloat16 [8192], the post-attention residual gate's weight
    pre_ffn_norm: torch.Tensor        # bfloat16 [8192] (applied as 1 + w)
    router: torch.Tensor              # float32 [256, 8192]
    router_bias: torch.Tensor         # float32 [256], added to the scores only to choose experts
    pooler: torch.Tensor              # bfloat16 [4096, 8192]
    pre_expert_norm: torch.Tensor     # bfloat16 [4096] (applied as 1 + w)
    w13: torch.Tensor                 # uint8 [32, 8192, 2048]: this GPU's experts, gate then up rows, packed E2M1
    w13_sf: torch.Tensor              # float8_e4m3fn [32, 8192, 256]
    w13_gs: torch.Tensor              # float32 [32]
    w2: torch.Tensor                  # uint8 [32, 4096, 2048]
    w2_sf: torch.Tensor               # float8_e4m3fn [32, 4096, 256]
    w2_gs: torch.Tensor               # float32 [32]
    post_expert_norm: torch.Tensor    # bfloat16 [4096] (applied as 1 + w, before normalizing)
    unpooler: torch.Tensor            # bfloat16 [8192, 4096]; up to 8 tokens only rows 0-1023 (this GPU's slice)
    post_ffn_norm: torch.Tensor       # bfloat16 [8192] (applied as 1 + w, before normalizing)
    ffn_residual_gate: torch.Tensor   # bfloat16 [8192]
    next_pre_attn_norm: torch.Tensor  # bfloat16 [8192], the next layer's input norm (applied as 1 + w)


class Config(TypedDict):
    batch: int            # B sequences
    q_len: int            # L: 200-16384 on muse_prefill_layer (causal inside the block)
    tokens: int           # T = B * L, request-major
    hidden: int           # 8192
    num_q_heads: int      # 16 per GPU under TP8
    num_kv_heads: int     # 2
    head_dim: int         # 64
    page_size: int        # 1 in the scored cases, 64 in one test
    window: int           # 2048 on sliding-window layers; 0 = all
    rope_theta: float     # 500000 on sliding-window layers (interleaved RoPE); 0 = no RoPE
    qk_scale_factor: float
    sm_scale: float       # 1/8
    kv_scale: float       # the cache scales' value: 1 in the scored cases
    n_experts: int        # 256
    top_k: int            # 8
    local_experts: int    # 32: this GPU computes experts local_start .. local_start + 31


class Inputs(TypedDict):
    stream: torch.Tensor      # float32 [T, 8192], the residual stream
    attn_input: torch.Tensor  # bfloat16 [T, 8192], the normalized stream
    k_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    v_cache: torch.Tensor     # float8_e4m3fn [pages, page_size, 2, 64], written in place
    positions: torch.Tensor   # int64 [T], each new token's position (seq_lens[b] + i)
    cache_loc: torch.Tensor   # int64 [T], each new token's flat cache row
    cache_seqlens: torch.Tensor  # int32 [B], seq_lens + L
    cu_seqlens_q: torch.Tensor   # int32 [B+1], 0, L, 2L, ...
    scheduler_metadata: torch.Tensor | None  # None at prefill
    k_scale: torch.Tensor     # float32 [], key = e4m3 * k_scale
    v_scale: torch.Tensor     # float32 []
    page_table: torch.Tensor  # int32 [B, max_pages]
    seq_lens: torch.Tensor    # int32 [B], cached tokens per request; the block starts at this position
    local_start: torch.Tensor # int32 [1], this GPU's first expert (a multiple of 32; its weights are w13[0], ...)
    config: Config


PF_HIDDEN = 8192
PF_D_EXPERT = 4096
PF_N_EXPERTS = 256
PF_TOP_K = 8
PF_RMS_EPS = 1e-5
PF_POST_EPS = 1e-8
PF_ROUTER_MULT = 0.1767766952966369
PF_ROUTE_EPS = 1e-15
PF_RES_TEMPERATURE, PF_RES_EPS = 0.3, 1e-3
PF_ROPE_THETA = 500000.0
PF_ROPE_POSITIONS = 1 << 21  # SGLang's RotaryEmbedding table length
PF_FP8 = torch.float8_e4m3fn
PF_DENSE = ("qkv_gate", "o", "pooler", "unpooler")
# PF-033 (b): TASK.md / reference.py: up to PF_SLICED_MAX_TOKENS tokens the unpooler computes only this GPU's 1/8 of its output columns (rows [:PF_UNPOOL_SLICE] of the weight), the
# other columns are zero (the all-gather is a zero pad: baseline.py's path)
PF_SLICED_MAX_TOKENS = 8
PF_UNPOOL_SLICE = PF_HIDDEN // 8
# moe_v15's view of this GPU: its 32 experts are local ids 0-31 (the layer maps global ids by local_start first)
PF_MOE_CFG = {"d_hidden": 4096, "d_expert": 4096, "n_experts": 256, "local_start": 0, "local_count": 32, "top_k": 8,
              "sharding": "ep8"}

_PF_ROPE = {}    # (theta, d, device) -> [2^21, d] fp32 cos | sin: a model constant, built once (prepare) and kept
_PF_SIDE = {}    # device -> the router's side stream (made by prepare, never inside a capture)


def _pf_cos_sin(theta, d, device):
    """[2^21, d] float32 cos | sin, as SGLang's RotaryEmbedding builds it."""
    key = (float(theta), d, str(device))
    if key not in _PF_ROPE:
        inv_freq = 1.0 / (theta ** (torch.arange(0, d, 2, dtype=torch.float, device=device) / d))
        freqs = torch.einsum("i,j -> ij", torch.arange(PF_ROPE_POSITIONS, dtype=torch.float, device=device), inv_freq)
        _PF_ROPE[key] = torch.cat((freqs.cos(), freqs.sin()), dim=-1)
    return _PF_ROPE[key]


def _pf_side_stream(device, k=0):
    key = (str(device), k)
    if key not in _PF_SIDE:
        _PF_SIDE[key] = torch.cuda.Stream(device=device, priority=PF9_SIDE_PRIO)
    return _PF_SIDE[key]



######################################################################################################################
# SECTION: PF-003 static cuBLASLt configurations for the dense GEMMs (lab/helpers/pf003_dense.py, table from lab/reports/PF-003)
######################################################################################################################

# ---- BEGIN PF3 BLOCK
import hashlib as _pf3_hashlib
import threading as _pf3_threading

import torch
from torch.utils.cpp_extension import load_inline as _pf3_load_inline

_PF3_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <vector>
namespace {
cublasLtHandle_t pf3_handle = nullptr;
struct Pf3Plan { cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t a, b, c; cublasLtMatmulAlgo_t algo; int64_t ws; };
std::vector<Pf3Plan> pf3_plans;
bool pf3_ok(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS; }
}
// out[m, n] (row-major) = x[m, k] @ W[n, k]^T as the column-major C[n x m] = A @ B. layout 0: A = W as given (TRANSA = T);
// layout 1: A = the transposed weight Wt [k, n] (TRANSA = N). fp32 = 1: FP32 output. cfg = {algo, tile, stages, cluster, custom,
// split-K, reduction scheme, swizzle, inner shape}. Returns a plan index, or -1 if cuBLASLt rejects the configuration here.
int64_t pf3_make(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t fp32, std::vector<int64_t> cfg, int64_t ws_cap, int64_t batch) {
  if (cfg.size() < 9) return -1;
  if (batch < 1 || k % batch) return -1;
  const int64_t kc = k / batch;  // PF-035: batch > 1 = a strided batch over K-chunks (the router's bmm); batch = 1: kc = k, the plain GEMM
  if (!pf3_handle && !pf3_ok(cublasLtCreate(&pf3_handle))) return -1;
  cudaDataType ct = fp32 ? CUDA_R_32F : CUDA_R_16BF;
  Pf3Plan p = {};
  if (!pf3_ok(cublasLtMatmulDescCreate(&p.op, CUBLAS_COMPUTE_32F, CUDA_R_32F))) return -1;
  cublasOperation_t ta = layout == 0 ? CUBLAS_OP_T : CUBLAS_OP_N, tb = CUBLAS_OP_N;
  if (!pf3_ok(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof(ta)))) return -1;
  if (!pf3_ok(cublasLtMatmulDescSetAttribute(p.op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)))) return -1;
  bool good = true;
  if (layout == 0) {
    good &= pf3_ok(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, kc, n, k));
  } else {
    good &= pf3_ok(cublasLtMatrixLayoutCreate(&p.a, CUDA_R_16BF, n, kc, n));
  }
  good &= pf3_ok(cublasLtMatrixLayoutCreate(&p.b, CUDA_R_16BF, kc, m, k));
  good &= pf3_ok(cublasLtMatrixLayoutCreate(&p.c, ct, n, m, n));
  if (!good) return -1;
  if (batch > 1) {
    int32_t bc = (int32_t)batch;
    int64_t sb3[3] = {layout == 0 ? kc : kc * n, kc, m * n};
    cublasLtMatrixLayout_t ls[3] = {p.a, p.b, p.c};
    for (int i = 0; i < 3; ++i) {
      good &= pf3_ok(cublasLtMatrixLayoutSetAttribute(ls[i], CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)));
      good &= pf3_ok(cublasLtMatrixLayoutSetAttribute(ls[i], CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb3[i], sizeof(int64_t)));
    }
    if (!good) return -1;
  }
  if (!pf3_ok(cublasLtMatmulAlgoInit(pf3_handle, CUBLAS_COMPUTE_32F, CUDA_R_32F, CUDA_R_16BF, CUDA_R_16BF, ct, ct,
                                     (int)cfg[0], &p.algo))) return -1;
  uint32_t tl = (uint32_t)cfg[1], st = (uint32_t)cfg[2], cu = (uint32_t)cfg[4], red = (uint32_t)cfg[6], sw = (uint32_t)cfg[7];
  uint16_t cl = (uint16_t)cfg[3];
  int sp = (int)cfg[5];
  bool ok = true;
  ok &= pf3_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &tl, sizeof(tl)));
  ok &= pf3_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &st, sizeof(st)));
  ok &= pf3_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, &cl, sizeof(cl)));
  ok &= pf3_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &cu, sizeof(cu)));
  ok &= pf3_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sp, sizeof(sp)));
  ok &= pf3_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red)));
  ok &= pf3_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof(sw)));
  if (cfg[8] > 0) {
    uint16_t in = (uint16_t)cfg[8];
    ok &= pf3_ok(cublasLtMatmulAlgoConfigSetAttribute(&p.algo, CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, &in, sizeof(in)));
  }
  if (!ok) return -1;
  cublasLtMatmulHeuristicResult_t r;
  if (!pf3_ok(cublasLtMatmulAlgoCheck(pf3_handle, p.op, p.a, p.b, p.c, p.c, &p.algo, &r))) return -1;
  if (r.workspaceSize > (size_t)ws_cap) return -1;
  p.ws = (int64_t)r.workspaceSize;
  pf3_plans.push_back(p);
  return (int64_t)pf3_plans.size() - 1;
}
int64_t pf3_ws(int64_t plan) { return pf3_plans[plan].ws; }
// out = x @ W^T + beta * out (beta = 1 accumulates into an FP32 out: the router's lo GEMM)
// workspace size 0 + a null workspace: AlgoCheck reports 4 bytes for the big tilings (a dynamic tile counter, zeroed by a cudaMemset node before
// every launch: ~4.8 us of launch gap per GEMM at T 3012 / 16K); handed no workspace the same algorithm runs its static-schedule variant
// (no counter, no memset node; the same tile order per CTA, the same FP32 accumulation order per output tile: bitwise the same outputs)
void pf3_run(int64_t plan, torch::Tensor w, torch::Tensor x, torch::Tensor out, double beta) {
  Pf3Plan& p = pf3_plans[plan];
  const float alpha = 1.f, bt = (float)beta;
  TORCH_CHECK(cublasLtMatmul(pf3_handle, p.op, &alpha, w.data_ptr(), p.a, x.data_ptr(), p.b, &bt, out.data_ptr(), p.c,
                             out.data_ptr(), p.c, &p.algo, nullptr, 0,
                             at::cuda::getCurrentCUDAStream()) == CUBLAS_STATUS_SUCCESS, "pf3 cublasLtMatmul failed");
}
"""

PF3_WS_CAP = 64 << 20
# (N, K, T) -> (layout, (algo, tile, stages, cluster, custom, split-K, reduction scheme, swizzle, inner shape)); N = 256 is the router
# (FP32 out, K = 8192). Chosen offline: lab/reports/PF-003.  FILLED BY lab/micro/pf003/make_table.py
PF3_TABLE = {
    (8192, 1024, 753): (0, (66, 20, 35, 2, 0, 1, 0, 0, 0)),  # o T753 (PF-035): 128x128 persistent, cluster 1x1, custom 0: 19.41 vs PF-003's 20.83 us (paired, 40 rounds cool / 20 hot: -1.33 / -1.42)
    (4096, 8192, 753): (0, (66, 32, 35, 3, 5, 1, 0, 0, 0)),  # pooler T753: default / this = 1.0236 [1.0210, 1.0260] (strict paired A/B, steady state)
    (8192, 4096, 753): (0, (66, 20, 35, 3, 1, 1, 0, 0, 0)),  # unpooler T753 (PF-035): 128x128 persistent, cluster 2x1, custom 1: -0.26 / -0.27 us vs PF-003's (noise-level)
    (8192, 1024, 3012): (0, (66, 408, 35, 5, 3, 1, 0, 0, 0)),  # o T3012: default / this = 1.1071 [1.1050, 1.1110] (strict paired A/B, steady state)
    (8192, 4096, 3012): (0, (66, 408, 35, 3, 1, 1, 0, 0, 0)),  # unpooler T3012: default / this = 1.0080 [1.0080, 1.0090] (strict paired A/B, steady state)
    (2304, 8192, 3012): (0, (66, 496, 35, 2, 5, 1, 0, 0, 0)),  # qkv T3012 (PF-035): 256x104 cluster 1x1 custom 5 (was custom 7): -0.86 cool / -1.66 hot us
    (4096, 8192, 3012): (0, (66, 24, 35, 5, 6, 1, 0, 0, 0)),  # pooler T3012: default / this = 1.0108 [1.0100, 1.0110] (strict paired A/B, steady state)
    (8192, 1024, 16384): (0, (66, 408, 35, 3, 1, 1, 0, 0, 0)),  # o T16384: default / this = 1.1136 [1.1130, 1.1150] (strict paired A/B, steady state)
    (4096, 8192, 16384): (0, (66, 503, 35, 5, 7, 1, 0, 0, 0)),  # pooler T16384 (PFT-054): 256x168 cluster 1x2 custom 7 (was tile 500): -12.9 us at s32 (R5 b-claude, 26 inputs, 3 GPUs)
    (2304, 8192, 16384): (0, (66, 500, 35, 5, 7, 1, 0, 0, 0)),  # qkv T16384: default / this = 1.0184 [1.0170, 1.0190] (strict paired A/B, steady state)
    (8192, 4096, 16384): (0, (66, 201, 35, 5, 2, 1, 0, 0, 0)),  # unpooler T16384: default / this = 1.0509 [1.0500, 1.0520] (strict paired A/B, steady state)
    (512, 8192, 3012): (1, (66, 33, 35, 2, 7, 1, 0, 0, 0)),  # PF-035: the router's N = 512 FP32 GEMM @ T3012, layout 1 (router_cat_t as given): 128x96 cluster 1x1 custom 7: -2.3 cool / -1.9 hot us
}
# (N, K, T, S) -> (layout, cfg): strided batches over S K-chunks (the router's bmm at T < PF12_V6_MIN_T), FP32 partials [S, T, N]
PF3_BMM_TABLE = {
    (512, 8192, 753, 4): (1, (66, 33, 35, 2, 7, 1, 0, 0, 0)),  # PF-035: router bmm @ T753, S = 4: 128x96 cluster 1x1 custom 7: -0.62 cool / -0.42 hot us vs torch.bmm's 128x96 cluster 1x2
}

_pf3_lock = _pf3_threading.Lock()
_pf3_ext_mod = None
_pf3_plans = {}   # (N, K, T) -> (plan index, layout, workspace bytes); made by pf3_prepare (never inside a graph capture)


def _pf3_ext():
    global _pf3_ext_mod
    if _pf3_ext_mod is None:
        with _pf3_lock:
            if _pf3_ext_mod is None:
                _pf3_ext_mod = _pf3_load_inline(
                    name="pf3_lt_" + _pf3_hashlib.sha1(_PF3_SRC.encode()).hexdigest()[:12], cpp_sources=_PF3_SRC,
                    functions=["pf3_make", "pf3_ws", "pf3_run"], with_cuda=True, extra_cflags=["-O2"],
                    extra_ldflags=["-lcublasLt"], verbose=False)
    return _pf3_ext_mod


def pf3_prepare(device):
    """Create the cuBLASLt plan of every table entry (host-side objects, module level, once) and run each once on random
    operands against the default path on a few rows (a numeric self-check, no timing): a configuration cuBLAS rejects here, fails to
    run or gets wrong numbers stays on the fallback. PF3_TABLE: plain GEMMs, key (N, K, T); PF3_BMM_TABLE: strided batches over
    K-chunks (the router's bmm), key (N, K, T, S)."""
    ext = _pf3_ext()
    if _pf3_plans.keys() >= PF3_TABLE.keys() | PF3_BMM_TABLE.keys():
        return
    with torch.cuda.device(device):
        gen = torch.Generator(device=device).manual_seed(3)
        entries = [(key, 1, layout, cfg) for key, (layout, cfg) in sorted(PF3_TABLE.items())] + \
                  [(key, key[3], layout, cfg) for key, (layout, cfg) in sorted(PF3_BMM_TABLE.items())]
        for key, batch, layout, cfg in entries:
            if key in _pf3_plans:
                continue
            n, k, t = key[:3]
            fp32 = 1 if n in (256, 512) else 0
            idx = ext.pf3_make(t, n, k, layout, fp32, list(cfg), PF3_WS_CAP, batch)
            if idx < 0:
                continue
            try:
                x = torch.randn((t, k), generator=gen, device=device).to(torch.bfloat16)
                w = (torch.randn((n, k), generator=gen, device=device) * (k ** -0.5)).to(torch.bfloat16)
                a = w if layout == 0 else w.t().contiguous()
                out = torch.full((batch, t, n) if batch > 1 else (t, n), float("nan"), dtype=torch.float32 if fp32 else torch.bfloat16, device=device)
                ext.pf3_run(idx, a, x, out, 0.0)
                rows = torch.linspace(0, t - 1, steps=min(t, 64), device=device).long()
                kc = k // batch
                if batch > 1:
                    ref = torch.stack([x[rows][:, s * kc:(s + 1) * kc].double() @ w[:, s * kc:(s + 1) * kc].double().T for s in range(batch)])
                    got = out[:, rows, :].double()
                else:
                    ref = x[rows].double() @ w.double().T
                    got = out[rows].double()
                err = float((got - ref).norm() / ref.norm())
                ok = err < (5e-5 if fp32 else 4e-3)
            except Exception:
                ok = False
            if ok:
                _pf3_plans[key] = (idx, layout, int(ext.pf3_ws(idx)))
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def pf3_gemm(x, w, fallback):
    """out = x @ w^T (bf16 [T, N]) with the table's configuration for (N, K, T), else fallback(x, w). w: bf16 [N, K] as given."""
    plan = _pf3_plans.get((w.shape[0], w.shape[1], x.shape[0]))
    if plan is None or plan[1] != 0 or x.dtype != torch.bfloat16 or w.dtype != torch.bfloat16 or not x.is_contiguous() \
            or not w.is_contiguous():
        return fallback(x, w)
    out = torch.empty((x.shape[0], w.shape[0]), dtype=torch.bfloat16, device=x.device)
    _pf3_ext().pf3_run(plan[0], w, x, out, 0.0)
    return out


def pf3_router(h, hi_t, lo_t, fallback):
    """FP32 logits [T, 256] = h @ hi + h @ lo (hi_t / lo_t: the bf16 hi / lo split of the FP32 router weight, transposed [8192, 256]);
    the lo GEMM accumulates into the hi GEMM's output (beta = 1): no add kernel. Else fallback(h)."""
    plan = _pf3_plans.get((256, 8192, h.shape[0]))
    if plan is None or plan[1] != 1 or h.dtype != torch.bfloat16 or not h.is_contiguous():
        return fallback(h)
    out = torch.empty((h.shape[0], 256), dtype=torch.float32, device=h.device)
    ext = _pf3_ext()
    ext.pf3_run(plan[0], hi_t, h, out, 0.0)
    ext.pf3_run(plan[0], lo_t, h, out, 1.0)
    return out


def pf3_router512(h, cat_t, fallback):
    """PF-035: the router's ONE N = 512 GEMM (T >= PF12_V6_MIN_T): FP32 logits [T, 512] = h @ cat_t (cat_t: the bf16 [hi; lo] split of the FP32 router weight, transposed [8192, 512], as
    given: layout 1) with the table's configuration for (512, 8192, T), else fallback() (torch.mm). Bitwise torch.mm's: same FP32 K-order per output."""
    plan = _pf3_plans.get((cat_t.shape[1], h.shape[1], h.shape[0]))
    if plan is None or plan[1] != 1 or h.dtype != torch.bfloat16 or cat_t.dtype != torch.bfloat16 or not h.is_contiguous() \
            or not cat_t.is_contiguous() or cat_t.shape[0] != h.shape[1]:
        return fallback()
    out = torch.empty((h.shape[0], cat_t.shape[1]), dtype=torch.float32, device=h.device)
    _pf3_ext().pf3_run(plan[0], cat_t, h, out, 0.0)
    return out


def pf3_router_bmm(h, cat_t, nchunks, fallback):
    """PF-035: the router's K-chunked bmm (T < PF12_V6_MIN_T): FP32 partials [S, T, 512] = h[:, chunk s] @ cat_t[chunk s, :] with the table's configuration for (512, 8192, T, S), else
    fallback() (torch.bmm). Bitwise torch.bmm's."""
    plan = _pf3_plans.get((cat_t.shape[1], h.shape[1], h.shape[0], nchunks))
    if plan is None or plan[1] != 1 or h.dtype != torch.bfloat16 or cat_t.dtype != torch.bfloat16 or not h.is_contiguous() \
            or not cat_t.is_contiguous() or cat_t.shape[0] != h.shape[1]:
        return fallback()
    out = torch.empty((nchunks, h.shape[0], cat_t.shape[1]), dtype=torch.float32, device=h.device)
    _pf3_ext().pf3_run(plan[0], cat_t, h, out, 0.0)
    return out


def _pf_gemm_default(x, w):
    return _pf_gemm_impl(x, w, None)


def _pf_gemm(x, w):
    return pf3_gemm(x, w, _pf_gemm_default)


def _pf_router_logits(h, state):
    logits = torch.mm(h, state["router_hi_t"], out_dtype=torch.float32)
    logits += torch.mm(h, state["router_lo_t"], out_dtype=torch.float32)
    return logits


def _pf_residual(gate):
    """MuseSpark1xNormPreservingResidualConnection.precompute_coefficients (temperature 0.3, eps 1e-3), as SGLang computes
    it: (alpha, beta), FP32 [8192] each."""
    w = gate.view(1, -1).float() / PF_RES_TEMPERATURE
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=PF_RES_EPS))
    return alpha.reshape(-1).float().contiguous(), beta.reshape(-1).float().contiguous()


def _pf_eff(w):
    """A zero-centered norm weight as SGLang's MuseSpark1xRMSNorm resolves it: bf16 w + 1.0, a bf16 tensor."""
    return (w.to(torch.bfloat16) + 1.0).contiguous()


def _pf_glue(weights):
    a1, b1 = _pf_residual(weights["attn_residual_gate"])
    a2, b2 = _pf_residual(weights["ffn_residual_gate"])
    return {"a1": a1, "b1": b1, "a2": a2, "b2": b2, "a21": (a2 * a1).contiguous(), "b21": (a2 * b1).contiguous(),  # PFT-016: the fused gates
            "pre_ffn": _pf_eff(weights["pre_ffn_norm"]), "pre_expert": _pf_eff(weights["pre_expert_norm"]),
            "post_ffn": _pf_eff(weights["post_ffn_norm"]), "next_attn": _pf_eff(weights["next_pre_attn_norm"]),
            "bias": weights["router_bias"].float().contiguous()}


def _pf_cold_copies(moe_w):
    """The lane's cold-tile weight copies (MOE-011): the engine's repack of the 32 experts re-ordered into lane-tile stages;
    the engine layout itself is not kept (this layer never runs the engine: T >= 200)."""
    sl = slice(0, 32)
    est = {"w13": _repack_w13(moe_w["w13"][sl], moe_w["w13_sf"][sl]), "w2": _repack_w2(moe_w["w2"][sl], moe_w["w2_sf"][sl])}
    out = _cold_copies(est)
    del est
    return out


# P3: one lane call covers up to PF_LANE_MAX_BS tokens (the lane's route kernels run passes of 4096 routes, the TMA maps take the
# per-call buffers' rows: see the patches noted in the section header), so T = 753 and 3012 are ONE chunk: every touched expert's
# weights are streamed once per call instead of once per 512-token chunk
PF_LANE_MAX_BS = 4096


def _pf_lane_run(p, ids, tw, lane, out):
    """moe_v15's _lane_run (route + tail cut -> fork -> the lane's GEMM here, the tail kernel on the side stream -> join -> post) on
    PER-CALL activation buffers sized for this call's routes (xs: x gathered in route order, inter: the W13 tiles' SwiGLU output),
    whose TMA maps are encoded here; local ids (this GPU's experts are 0-31)."""
    ext = _m3_ext(lane["gen"])  # built (and cached) by prepare()
    tail_ext = _t6_ext(lane["gen"])
    tail = lane["tail"]
    bs = p.shape[0]
    n = bs * TOP_K
    dev = p.device
    ws = torch.empty((512,), dtype=torch.int32, device=dev)
    rt = torch.empty((n,), dtype=torch.int32, device=dev)
    sr = torch.empty((n,), dtype=torch.int32, device=dev)
    xs = torch.empty((n, HID), dtype=torch.bfloat16, device=dev)
    inter = torch.empty((n, HID), dtype=torch.bfloat16, device=dev)
    y = torch.empty((n, HID), dtype=torch.bfloat16, device=dev)
    maps = ext.maps(xs, inter)
    main, side = torch.cuda.current_stream(), _side_stream(dev)
    tail_ext.route2(ids, 0, 32, ws, rt, sr, int(tail["l"]), tail["tab"], lane["grid"], LANE_LAG)
    side.wait_stream(main)
    ext.gemm(lane["p13"], lane["p2"], lane["c13"], lane["c2"], p, xs, inter, y, ws, rt, lane["g13"], lane["g2"], maps, F_PDL,
             lane["grid"])
    tail_ext.tail_run(lane["p2"], y, ws, lane["g2"], maps, side.cuda_stream, lane["grid"], 1 if tail["q"] else 0)
    main.wait_stream(side)
    # the post-expert norm + weighted sum: the Triton combine (one program per token) instead of moe3_post (same FP32 math)
    _pf_combine_k[(bs,)](y, sr, ids, tw, lane["pw1"], lane["pw1"], out, POST_NORM_EPS, H=HID, TOPK=TOP_K, HAS_GS=False,
                         num_warps=8)
    return out


def _pf_lane_experts(p, local_ids, tw, moe):
    """The lane over the tokens in balanced chunks of at most PF_LANE_MAX_BS (one chunk at every scored T below the big-M cut); the
    chunks run back to back on the stream and write their rows of the output in place."""
    tokens = p.shape[0]
    out = torch.empty((tokens, PF_D_EXPERT), dtype=torch.bfloat16, device=p.device)
    nch = -(-tokens // PF_LANE_MAX_BS)
    for c in range(nch):
        c0, c1 = c * tokens // nch, (c + 1) * tokens // nch
        _pf_lane_run(p[c0:c1], local_ids[c0:c1], tw[c0:c1], moe["lane"], out[c0:c1])
    return out


@triton.jit
def _pf_combine_k(y_ptr, sr_ptr, loc_ptr, tw_ptr, gs_ptr, pw_ptr, out_ptr, eps, H: tl.constexpr, TOPK: tl.constexpr,
                  HAS_GS: tl.constexpr):
    """out[t] = sum over the token's local routes (slot order) of tw x rmsnorm(g2 y[route] (1 + w)); HAS_GS: g2 = the route's
    expert's W2 global scale (the big-M path's y is unscaled), else 1 (the lane's y carries it); FP32 throughout, bf16 out (zeros
    for a token without local routes)."""
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    w1 = tl.load(pw_ptr + cols)
    acc = tl.zeros([H], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        r = tl.load(sr_ptr + t * TOPK + k)
        if r >= 0:
            v = tl.load(y_ptr + r.to(tl.int64) * H + cols).to(tl.float32)
            if HAS_GS:
                v = v * tl.load(gs_ptr + tl.load(loc_ptr + t * TOPK + k))
            v = v * w1
            rs = tl.rsqrt(tl.sum(v * v, axis=0) / H + eps)
            acc += tl.load(tw_ptr + t * TOPK + k) * (v * rs)
    tl.store(out_ptr + t.to(tl.int64) * H + cols, acc.to(tl.bfloat16))


@triton.jit
def _pf_rmsnorm_k(x_ptr, w_ptr, out_ptr, eps, H: tl.constexpr):
    """out[t] = bf16(x[t] rsqrt(mean(x[t]^2) + eps) w): FP32 math on the bf16 row and the bf16 (1 + w) weight (F.rms_norm's
    formula; SGLang's pre-expert norm)."""
    t = tl.program_id(0)
    cols = tl.arange(0, H)
    x = tl.load(x_ptr + t.to(tl.int64) * H + cols).to(tl.float32)
    rs = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
    tl.store(out_ptr + t.to(tl.int64) * H + cols, (x * rs * tl.load(w_ptr + cols).to(tl.float32)).to(tl.bfloat16))


# below PF2_MIN_T tokens the routed experts run on PF-001's moe_v15 lane (many small experts: its fused W13 -> W2 persistent
# kernel and cold-tile streaming win there), from PF2_MIN_T on PF-002's grouped big-M kernel (chosen offline from same-run benches);
# PF-005: with the fused W13 -> W2 kernels and the Triton combine the big-M path wins from T = 753 (PF-005 log), so the cut moves down
PF2_MIN_T = 512


def _pf_experts(p, local_ids, tw, state):
    """The lane below PF2_MIN_T tokens (p: the normalized expert input; local ids: this GPU's experts are 0-31)."""
    return _pf_lane_experts(p, local_ids, tw, state["moe"])


# (token, head) rows per program of the attention prologue (_pf_attention): FusedQKNorm's own choice for its q + k row count (8 below
# 8192 rows, 16 from there; its 32 above 65536 rows is replaced by 16, which gives the same per-row reduction), so that q and k come out
# bitwise as FusedQKNorm writes them (checked against v4 on the 5 tests and 3 scored shapes: lab/micro/pf001/pf001_ab_bits.py)


@triton.jit(do_not_specialize=["n_rows"])
def _pf_prologue_k(QKV, Q8, POS, COS_SIN, K_CACHE, V_CACHE, CACHE_LOC, KS, VS, eps, stride_qkv, n_rows,
                   NUM_Q_HEADS: tl.constexpr, NUM_KV_HEADS: tl.constexpr, D: tl.constexpr, BLOCK_M: tl.constexpr,
                   HAS_ROPE: tl.constexpr):
    """SGLang's attention prologue in one kernel: FusedQKNorm's per-head RMSNorm (+ interleaved RoPE on the bf16-rounded row and
    partner, as its Triton kernel), q / k rounded to bf16 as it writes them, then what baseline.py does next: k, v divided by
    k_scale / v_scale (IEEE division, rounded to bf16, as the bf16 tensor ops; exact for scale 1), cast to FP8 E4M3 (round to
    nearest even), q into the FP8 query buffer FA3 reads, k and v into the paged cache at cache_loc (every row, slot 0 included).
    One (token, head) row of 64 per lane group; rows: q heads, then k heads, then v heads of each token (the qkv layout)."""
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    cols = tl.arange(0, D)
    mask = row_mask[:, None]
    HEADS: tl.constexpr = NUM_Q_HEADS + 2 * NUM_KV_HEADS
    token = (rows // HEADS).to(tl.int64)
    head = rows % HEADS
    is_q = head < NUM_Q_HEADS
    is_k = (head >= NUM_Q_HEADS) & (head < NUM_Q_HEADS + NUM_KV_HEADS)
    is_v = head >= NUM_Q_HEADS + NUM_KV_HEADS
    src = token * stride_qkv + head * D
    raw = tl.load(QKV + src[:, None] + cols[None, :], mask=mask, other=0.0)
    x = raw.to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, axis=1) / D + eps)
    x = x * rstd[:, None]
    if HAS_ROPE:
        x = x.to(tl.bfloat16).to(tl.float32)
        xp = tl.load(QKV + src[:, None] + (cols ^ 1)[None, :], mask=mask, other=0.0).to(tl.float32)
        xp = (xp * rstd[:, None]).to(tl.bfloat16).to(tl.float32)
        pos = tl.load(POS + token, mask=row_mask, other=0).to(tl.int64)
        freq = cols // 2
        cos = tl.load(COS_SIN + pos[:, None] * D + freq[None, :], mask=mask, other=1.0)
        sin = tl.load(COS_SIN + pos[:, None] * D + D // 2 + freq[None, :], mask=mask, other=0.0)
        x = tl.where((cols % 2 == 0)[None, :], x * cos - xp * sin, xp * sin + x * cos)
    x = x.to(tl.bfloat16).to(tl.float32)  # q / k as FusedQKNorm writes them
    x = tl.where(is_v[:, None], raw.to(tl.float32), x)  # v: the projection's own bf16 value
    sc = tl.where(is_v, tl.load(VS), tl.load(KS))
    xs = tl.math.div_rn(x, sc[:, None]).to(tl.bfloat16).to(tl.float32)
    x8 = tl.where(is_q[:, None], x, xs).to(tl.float8e4nv)
    loc = tl.load(CACHE_LOC + token, mask=row_mask, other=0).to(tl.int64)
    kv_head = tl.where(is_v, head - NUM_Q_HEADS - NUM_KV_HEADS, head - NUM_Q_HEADS)
    kv_dst = loc * (NUM_KV_HEADS * D) + kv_head * D
    tl.store(K_CACHE + kv_dst[:, None] + cols[None, :], x8, mask=mask & is_k[:, None])
    tl.store(V_CACHE + kv_dst[:, None] + cols[None, :], x8, mask=mask & is_v[:, None])
    q_dst = tl.where(is_q, (token * NUM_Q_HEADS + head) * D, 0)
    tl.store(Q8 + q_dst[:, None] + cols[None, :], x8, mask=mask & is_q[:, None])


######################################################################################################################
# SECTION: PF-011 the attention prologue as a one-warp-per-token CUDA kernel (lab/micro/pf011_pro.py: bitwise against _pf_prologue_k)
######################################################################################################################

_PF11_CPP = ("void pf11_prologue(torch::Tensor qkv, torch::Tensor q8, torch::Tensor pos, torch::Tensor cs, torch::Tensor kc, torch::Tensor vc, "
             "torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double eps, int64_t rope, int64_t warps, double qfold, torch::Tensor kmaxw);")
_PF11_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

// PF-011: the attention prologue, one warp per token. Lane l: row group rg = l / 8 (4 rows per step), chunk ch = l % 8 (8 contiguous
// columns of the 64-wide row, one 16-byte load). A token's 20 rows (16 q heads, 2 k heads, 2 v heads of the qkv row) are 5 steps.
// The FP32 math is the shipped Triton kernel's, operation for operation (checked bitwise on rstd, on the bf16-rounded q / k / v values and on
// the final E4M3 bytes, 21M elements per case, in lab/micro/pf011_pro.py): per-row sum of squares as four (x0^2 -> fma x1^2) pairs added
// (s0 + s1) + (s2 + s3), then a butterfly over the 8 lanes of the row (xor 4, 2, 1); rstd = rsqrt.approx(ss / 64 + eps); x * rstd rounded to bf16;
// interleaved RoPE on the bf16-rounded pair, both outputs fusing the x * cos product (even: fma(xe, c, -(xo * s)), odd: fma(xo, c, xe * s)),
// rounded to bf16; k / v divided by their scale (IEEE division; skipped when the scale is exactly 1: the quotient has the same bits) and rounded
// to bf16; E4M3 conversion (round to nearest even, saturating). q -> q8 [T, 1024]; k, v -> the paged pool rows at cache_loc (128 B each).
#define DEV __device__ __forceinline__

DEV float pf11_bf16r(float f) { return __bfloat162float(__float2bfloat16_rn(f)); }
DEV void pf11_unpack8(const uint4& v, float* x) {
  x[0] = __uint_as_float(v.x << 16); x[1] = __uint_as_float(v.x & 0xffff0000u);
  x[2] = __uint_as_float(v.y << 16); x[3] = __uint_as_float(v.y & 0xffff0000u);
  x[4] = __uint_as_float(v.z << 16); x[5] = __uint_as_float(v.z & 0xffff0000u);
  x[6] = __uint_as_float(v.w << 16); x[7] = __uint_as_float(v.w & 0xffff0000u);
}
DEV uint2 pf11_pack_fp8(const float* x) {
  uint32_t w[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(x[4 * i + 0], x[4 * i + 1]), __NV_SATFINITE, __NV_E4M3);
    __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(x[4 * i + 2], x[4 * i + 3]), __NV_SATFINITE, __NV_E4M3);
    w[i] = (uint32_t)p0 | ((uint32_t)p1 << 16);
  }
  return make_uint2(w[0], w[1]);
}
DEV float pf11_rsqrt(float v) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }

DEV float pf11_sumsq8(const float* x) {
  float s0 = __fmul_rn(x[0], x[0]); s0 = fmaf(x[1], x[1], s0);
  float s1 = __fmul_rn(x[2], x[2]); s1 = fmaf(x[3], x[3], s1);
  float s2 = __fmul_rn(x[4], x[4]); s2 = fmaf(x[5], x[5], s2);
  float s3 = __fmul_rn(x[6], x[6]); s3 = fmaf(x[7], x[7], s3);
  return __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));
}
DEV void pf11_rope_pair(float xe, float xo, float c, float s, float& oe, float& oo) {
  // even: x * cos - xp * sin (x = xe, xp = xo);  odd: xp * sin + x * cos (x = xo, xp = xe); both fuse the x * cos product
  oe = fmaf(xe, c, -__fmul_rn(xo, s));
  oo = fmaf(xo, c, __fmul_rn(xe, s));
}

template <int WARPS, bool ROPE>
__global__ void __launch_bounds__(WARPS * 32)
pf11_prologue_k(const uint4* __restrict__ qkv, long stride_u4, uint2* __restrict__ q8, const int64_t* __restrict__ pos,
                const float4* __restrict__ cs, uint2* __restrict__ kc, uint2* __restrict__ vc, const int64_t* __restrict__ loc,
                const float* __restrict__ ksp, const float* __restrict__ vsp, float eps, int ntok, float qfold, int* __restrict__ kmaxw) {
  if (blockIdx.x == 0 && threadIdx.x == 0) *kmaxw = 0;  // PFT-1058 v5: the full layers' key-magnitude guard word, fresh every call
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const long t = (long)blockIdx.x * WARPS + warp;
  if (t >= ntok) return;
  const int rg = lane >> 3, ch = lane & 7;
  const uint4* src = qkv + t * stride_u4;
  uint4 raw[5];
#pragma unroll
  for (int s = 0; s < 5; ++s) raw[s] = src[(4 * s + rg) * 8 + ch];
  float cosv[4] = {1.f, 1.f, 1.f, 1.f}, sinv[4] = {0.f, 0.f, 0.f, 0.f};
  if (ROPE) {
    const int64_t p = pos[t];
    const float4 c = cs[p * 16 + ch];
    const float4 sn = cs[p * 16 + 8 + ch];
    cosv[0] = c.x; cosv[1] = c.y; cosv[2] = c.z; cosv[3] = c.w;
    sinv[0] = sn.x; sinv[1] = sn.y; sinv[2] = sn.z; sinv[3] = sn.w;
  }
  const float ks = *ksp, vs = *vsp;
  const int64_t slot = loc[t];
#pragma unroll
  for (int s = 0; s < 5; ++s) {
    float x[8];
    pf11_unpack8(raw[s], x);
    float ss = pf11_sumsq8(x);
    ss += __shfl_xor_sync(0xffffffffu, ss, 4);
    ss += __shfl_xor_sync(0xffffffffu, ss, 2);
    ss += __shfl_xor_sync(0xffffffffu, ss, 1);
    const float rstd = pf11_rsqrt(fmaf(ss, 0.015625f, eps));
    float xn[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) xn[i] = pf11_bf16r(__fmul_rn(x[i], rstd));
    float out[8];
    if (ROPE) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        float oe, oo;
        pf11_rope_pair(xn[2 * j], xn[2 * j + 1], cosv[j], sinv[j], oe, oo);
        out[2 * j] = pf11_bf16r(oe);
        out[2 * j + 1] = pf11_bf16r(oo);
      }
    } else {
#pragma unroll
      for (int i = 0; i < 8; ++i) out[i] = xn[i];
    }
    if (s < 4) {
      if (qfold != 0.f) {  // PFT-1058: the queries carry qfold x k_scale (the softmax scale in e4m3 code units) for the FP16-accumulating kernel
        const float qf = qfold * ks;
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = __fmul_rn(out[i], qf);
      }
      q8[t * 128 + (4 * s + rg) * 8 + ch] = pf11_pack_fp8(out);
    } else {
      const bool is_v = rg >= 2;
      if (is_v) {
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = x[i];  // v: the projection's own bf16 value
      }
      const float sc = is_v ? vs : ks;
      if (sc != 1.0f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = pf11_bf16r(__fdiv_rn(out[i], sc));
      }
      (is_v ? vc : kc)[slot * 16 + (rg & 1) * 8 + ch] = pf11_pack_fp8(out);
    }
  }
}

template <int W, bool R>
static void pf11_launch(const torch::Tensor& qkv, const torch::Tensor& q8, const torch::Tensor& pos, const torch::Tensor& cs,
                        const torch::Tensor& kc, const torch::Tensor& vc, const torch::Tensor& loc, const torch::Tensor& ks,
                        const torch::Tensor& vs, float eps, float qfold, const torch::Tensor& kmaxw) {
  const int ntok = (int)qkv.size(0);
  dim3 grid((ntok + W - 1) / W), block(W * 32);
  pf11_prologue_k<W, R><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)qkv.data_ptr(), qkv.stride(0) / 8, (uint2*)q8.data_ptr(), (const int64_t*)pos.data_ptr(), (const float4*)cs.data_ptr(),
      (uint2*)kc.data_ptr(), (uint2*)vc.data_ptr(), (const int64_t*)loc.data_ptr(), (const float*)ks.data_ptr(), (const float*)vs.data_ptr(), eps,
      ntok, qfold, kmaxw.data_ptr<int>());
}

void pf11_prologue(torch::Tensor qkv, torch::Tensor q8, torch::Tensor pos, torch::Tensor cs, torch::Tensor kc, torch::Tensor vc,
                   torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double eps, int64_t rope, int64_t warps, double qfold, torch::Tensor kmaxw) {
  TORCH_CHECK(kmaxw.dtype() == torch::kInt32 && kmaxw.numel() == 1, "kmaxw int32 [1]");
#define PF11_CASE(W) if (warps == W) { if (rope) pf11_launch<W, true>(qkv, q8, pos, cs, kc, vc, loc, ks, vs, (float)eps, (float)qfold, kmaxw); \
                                       else pf11_launch<W, false>(qkv, q8, pos, cs, kc, vc, loc, ks, vs, (float)eps, (float)qfold, kmaxw); return; }
  PF11_CASE(2) PF11_CASE(4)
  TORCH_CHECK(false, "pf11_prologue: warps must be 2 or 4");
}

"""
_PF11_EXT = {}
_PF11_LOCK = threading.Lock()
PF11_WARPS_SMALL = 2   # warps per block below PF11_BIG_T tokens (latency-bound), PF11_WARPS_BIG from there; both are instantiated in the kernel
PF11_WARPS_BIG = 4
PF11_BIG_T = 8192


def _pf11_ext():
    with _PF11_LOCK:
        if "ext" not in _PF11_EXT:
            name = "pf011_pro_" + hashlib.sha1((_PF11_CU + _PF11_CPP).encode()).hexdigest()[:12]
            _PF11_EXT["ext"] = load_inline(name=name, cpp_sources=_PF11_CPP, cuda_sources=_PF11_CU, functions=["pf11_prologue"],
                                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _PF11_EXT["ext"]


def _pf11_warm(dev):
    """Load every instantiation of the CUDA prologue (both block sizes, with and without RoPE) on tiny synthetic tensors, so that no kernel is first
    launched inside a graph capture (the layer's own warm-up calls only reach the sizes below PF11_BIG_T)."""
    ext = _pf11_ext()
    qkv = torch.zeros((8, 2304), dtype=torch.bfloat16, device=dev)
    q8 = torch.zeros((8, 1024), dtype=torch.uint8, device=dev).view(PF_FP8)
    kc = torch.zeros((8, 1, 2, 64), dtype=torch.uint8, device=dev).view(PF_FP8)
    vc = torch.zeros((8, 1, 2, 64), dtype=torch.uint8, device=dev).view(PF_FP8)
    pos = torch.arange(8, dtype=torch.int64, device=dev)
    loc = torch.arange(8, dtype=torch.int64, device=dev)
    one = torch.ones((), dtype=torch.float32, device=dev)
    cs = _pf_cos_sin(PF_ROPE_THETA, 64, dev)
    kw = torch.zeros((1,), dtype=torch.int32, device=dev)  # PFT-1058 v5: the guard word
    for rope in (1, 0):
        for warps in (PF11_WARPS_SMALL, PF11_WARPS_BIG):
            ext.pf11_prologue(qkv, q8, pos, cs if rope else qkv, kc, vc, loc, one, one, PF_RMS_EPS, rope, warps, 0.0, kw)
    torch.cuda.synchronize()


def _pf11_ok(qkv, data, cfg):
    """The CUDA prologue handles the model's shapes (16 q heads, 2 kv heads, head dim 64), a bf16 qkv with 16-byte aligned rows, int64 positions /
    cache rows, FP32 scales and RoPE table, contiguous FP8 pools; anything else takes the Triton kernel."""
    kc, vc = data["k_cache"], data["v_cache"]
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64 and qkv.dtype == torch.bfloat16
            and qkv.stride(1) == 1 and qkv.stride(0) % 8 == 0 and qkv.data_ptr() % 16 == 0
            and data["positions"].dtype == torch.int64 and data["cache_loc"].dtype == torch.int64
            and data["positions"].is_contiguous() and data["cache_loc"].is_contiguous()
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32
            and kc.dtype == PF_FP8 and vc.dtype == PF_FP8 and kc.is_contiguous() and vc.is_contiguous()
            and tuple(kc.shape[-2:]) == (2, 64) and tuple(vc.shape[-2:]) == (2, 64))



######################################################################################################################
# SECTION: PF-015 the dense-KV pre-pass for FULL-attention layers (lab/micro/pf015_kill.py, lab/reports/PF-015)
######################################################################################################################
# FA3 reads a page-1 pool with cp.async gathers (PagedKVNonTMA); the same kernel template reads a dense [B, S, 2, 64] cache with TMA and runs 5-6% faster (turn-4 full 1540 vs 1625 us) with
# BITWISE the same output (same tile 192 x 160 x 64, same key-tile order, same combine). Per call, after the prologue has written the new rows into the pool, ONE gather kernel copies the
# K and V rows of every request (page_table -> pool row) into the scratch; rows >= cache_seqlens[b] are never touched (they keep whatever finite bytes the scratch holds: FA3 masks them,
# and zero-filled memory cannot hold the e4m3 NaN codes that 0 x NaN would spread). The gather moves ~0.12 us per 1000 key rows at the HBM copy rate (turn-4 full: 82.7 MB read + 82.7 MB written, 39 us).

_PF15_CPP = ("void pf15_gather(torch::Tensor kp, torch::Tensor vp, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kd, torch::Tensor vd, int64_t dst_stride, "
             "int64_t page, int64_t max_rows, int64_t grid, int64_t chunk);")
_PF15_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

// Rows of 128 B (2 KV heads x 64 e4m3) = 8 x uint4. One warp-wide load instruction moves 4 rows (lane = 8 chunks of 16 B x 4 row groups); a thread keeps 4 rows of K and 4 of V in flight.
// A CTA works on chunks of `chunk` rows of one request (grid-stride over (request, chunk)); n = seqlens[b] is a device value (the grid is sized for the host maximum S).
template <int U, bool PAGE1>
__global__ void __launch_bounds__(256)
pf15_gather_k(const uint4* __restrict__ kp, const uint4* __restrict__ vp, const int* __restrict__ pt, int pt_stride, int page, const int* __restrict__ seqlens,
              uint4* __restrict__ kd, uint4* __restrict__ vd, long dst_stride, int chunk, int chunks_per_req, int total_chunks) {
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
  const int g = lane >> 3, c = lane & 7;
  for (int ch = blockIdx.x; ch < total_chunks; ch += gridDim.x) {
    const int b = ch / chunks_per_req, cb = ch - b * chunks_per_req;
    const int c0 = cb * chunk;
    const int c1 = min(seqlens[b], c0 + chunk);
    const int* ptb = pt + (long)b * pt_stride;
    uint4* kdb = kd + (long)b * dst_stride * 8;
    uint4* vdb = vd + (long)b * dst_stride * 8;
    for (int rb = c0 + warp * 4 * U; rb < c1; rb += nw * 4 * U) {
      long src[U];
      bool ok[U];
#pragma unroll
      for (int j = 0; j < U; ++j) {
        const int s = rb + j * 4 + g;
        ok[j] = s < c1;
        int p = 0;
        if (ok[j]) p = PAGE1 ? ptb[s] : ptb[s / page];
        src[j] = PAGE1 ? (long)p : ((long)p * page + (s % page));
      }
      uint4 kv[U], vv[U];
#pragma unroll
      for (int j = 0; j < U; ++j) {
        if (ok[j]) {
          kv[j] = __ldg(kp + src[j] * 8 + c);
          vv[j] = __ldg(vp + src[j] * 8 + c);
        }
      }
#pragma unroll
      for (int j = 0; j < U; ++j) {
        if (ok[j]) {
          const long d = (long)(rb + j * 4 + g) * 8 + c;
          kdb[d] = kv[j];
          vdb[d] = vv[j];
        }
      }
    }
  }
}

template <bool P>
static void pf15_launch(const torch::Tensor& kp, const torch::Tensor& vp, const torch::Tensor& pt, const torch::Tensor& seqlens, const torch::Tensor& kd, const torch::Tensor& vd,
                        int64_t dst_stride, int64_t page, int cpr, int total, int g, int64_t chunk) {
  pf15_gather_k<4, P><<<g, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)kp.data_ptr(), (const uint4*)vp.data_ptr(), (const int*)pt.data_ptr(), (int)pt.size(1), (int)page, (const int*)seqlens.data_ptr(), (uint4*)kd.data_ptr(),
      (uint4*)vd.data_ptr(), (long)dst_stride, (int)chunk, cpr, total);
}

void pf15_gather(torch::Tensor kp, torch::Tensor vp, torch::Tensor pt, torch::Tensor seqlens, torch::Tensor kd, torch::Tensor vd, int64_t dst_stride, int64_t page,
                 int64_t max_rows, int64_t grid, int64_t chunk) {
  const int nreq = (int)seqlens.size(0);
  const int cpr = (int)((max_rows + chunk - 1) / chunk);
  const int total = cpr * nreq;
  if (total <= 0) return;
  const int g = (int)std::min<int64_t>(grid, total);
  if (page == 1) pf15_launch<true>(kp, vp, pt, seqlens, kd, vd, dst_stride, page, cpr, total, g, chunk);
  else pf15_launch<false>(kp, vp, pt, seqlens, kd, vd, dst_stride, page, cpr, total, g, chunk);
}
"""
_PF15_EXT = {}
_PF15_LOCK = threading.Lock()
PF15_MODE = 1             # 0: off (pf_v9's paged call); 1: the size rule below; 2: dense whenever the scratch is big enough (lab tests of the small-shape / page-64 paths)
PF15_CAP_ROWS = 1 << 19   # scratch capacity in key rows (B x S) per tensor: K and V each hold PF15_CAP_ROWS x 128 B (64 MiB each; turn-4 full needs 323,012 rows)
PF15_CHUNK = 128          # rows per CTA work item and CTAs launched (stored constants chosen offline: lab/micro/pf015_kill.py, +-3% between variants)
PF15_GRID = 1056
# size rule (stored constants from the same micro): the dense call saves ~0.30 us per million attended (query, key) pairs; the gather costs ~2.5 us + 0.113 us per 1000 key rows; 3 us margin
PF15_SAVE_US_PER_MPAIR = 0.30
PF15_COST_BASE_US = 2.5
PF15_COST_US_PER_KROW = 0.113
PF15_MARGIN_US = 3.0
_PF15_FORCE = [False]     # prepare()'s warm-up calls take the dense path whatever its size, so that its kernels are loaded before any capture


def _pf15_ext():
    with _PF15_LOCK:
        if "ext" not in _PF15_EXT:
            name = "pf015_gather_" + hashlib.sha1((_PF15_CU + _PF15_CPP).encode()).hexdigest()[:12]
            _PF15_EXT["ext"] = load_inline(name=name, cpp_sources=_PF15_CPP, cuda_sources=_PF15_CU, functions=["pf15_gather"],
                                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _PF15_EXT["ext"]


def _pf15_scratch(dev):
    """The dense K / V scratch (zero-filled: the bytes FA3 may read past a request's length stay finite). Pure data in the state; rewritten from the pool by every call."""
    return {"k": torch.zeros((PF15_CAP_ROWS, 2, 64), dtype=PF_FP8, device=dev), "v": torch.zeros((PF15_CAP_ROWS, 2, 64), dtype=PF_FP8, device=dev)}


def _pf15_warm(dev):
    """Load both gather instantiations (page 1 and page > 1) on tiny synthetic tensors, so that no kernel is first launched inside a graph capture."""
    ext = _pf15_ext()
    kc = torch.zeros((128, 1, 2, 64), dtype=PF_FP8, device=dev)
    vc = torch.zeros((128, 1, 2, 64), dtype=PF_FP8, device=dev)
    kd = torch.zeros((2, 64, 2, 64), dtype=PF_FP8, device=dev)
    vd = torch.zeros((2, 64, 2, 64), dtype=PF_FP8, device=dev)
    seq = torch.full((2,), 64, dtype=torch.int32, device=dev)
    pt1 = torch.arange(128, dtype=torch.int32, device=dev).view(2, 64)
    ext.pf15_gather(kc, vc, pt1, seq, kd, vd, 64, 1, 64, 4, PF15_CHUNK)
    pt2 = torch.arange(4, dtype=torch.int32, device=dev).view(2, 2)
    ext.pf15_gather(kc, vc, pt2, seq, kd, vd, 64, 32, 64, 4, PF15_CHUNK)
    torch.cuda.synchronize()


def _pf15_dense(cfg, data, state):
    """True when this call's attention reads the dense scratch: a full-attention layer, the model's KV geometry, FP8 contiguous pools, an int32 page table and lengths, the scratch big
    enough for B x S rows (S = page-table width x page size, FA3's seqlen_k in the paged call too), and the size rule (shapes only: no value of the data decides)."""
    if PF15_MODE == 0 or cfg["window"] or state is None or "pf15" not in state:
        return False
    kc, vc, pt = data["k_cache"], data["v_cache"], data["page_table"]
    if not (cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64 and kc.dtype == PF_FP8 and vc.dtype == PF_FP8 and kc.is_contiguous() and vc.is_contiguous()
            and tuple(kc.shape[-2:]) == (2, 64) and tuple(vc.shape[-2:]) == (2, 64) and pt.dtype == torch.int32 and pt.dim() == 2 and pt.is_contiguous()
            and data["cache_seqlens"].dtype == torch.int32 and data["cache_seqlens"].is_contiguous()):
        return False
    batch, length = cfg["batch"], cfg["q_len"]
    s_max = pt.shape[1] * cfg["page_size"]
    rows = batch * s_max
    if rows > PF15_CAP_ROWS:
        return False
    if PF15_MODE == 2 or _PF15_FORCE[0]:
        return True
    pairs = batch * length * (s_max - length // 2)
    return PF15_SAVE_US_PER_MPAIR * pairs / 1e6 > PF15_COST_BASE_US + PF15_COST_US_PER_KROW * rows / 1e3 + PF15_MARGIN_US


def _pf15_gather(data, cfg, state):
    """K / V rows of every request (s < cache_seqlens[b]) from the paged pool into the scratch viewed as [B, S, 2, 64]."""
    batch, page, pt = cfg["batch"], cfg["page_size"], data["page_table"]
    s_max = pt.shape[1] * page
    sc = state["pf15"]
    kd = sc["k"][: batch * s_max].view(batch, s_max, 2, 64)
    vd = sc["v"][: batch * s_max].view(batch, s_max, 2, 64)
    _pf15_ext().pf15_gather(data["k_cache"], data["v_cache"], pt, data["cache_seqlens"], kd, vd, s_max, page, s_max, PF15_GRID, PF15_CHUNK)
    return kd, vd


######################################################################################################################
# SECTION: PF-025 window-aware persistent FP8 attention for SLIDING layers (lab/micro/pf025_wattn.py, lab/reports/PF-025)
######################################################################################################################
# On sliding-window layers FA3 runs its window path at the rate of its small items (T 753: 64 items split to 128 x 6.5 tiles, + prepare + split-combine
# kernels) and SGLang's rms_norm_gate follows as its own kernel. Here, after the prologue (which wrote the new K / V rows into the pool):
#   pf25::gwin   the exact dense window per request (dense row r = key max(0, cached - 2047) + r): K rows -> kd [B, WDP, 2, 64], V rows -> V^T
#                [B, 2, 64, WDP] in the QK accumulator's 16-key slot order (TMA store), rows past the window zero; PDL trigger at its start.
#   pf25::wattn  persistent, 1 CTA / SM, 512 threads: producer warps 0-2 each feed one consumer warpgroup's private TMA ring (3 stages of a 128-key K
#                tile + V^T tile) and its Q / gate double buffers; consumer warpgroup = one item (request, KV head, 8 positions x 8 q heads = 64 rows)
#                over the union of its 8 windows (17 tiles of 128 keys from a 16-aligned start; window / causal masks on the edge tiles only).
#                FA3's ORDER A body (QK(j) + PV(j-1), softmax(j) beside PV(j-1)), FP32 FADD row sums, FP32 O accumulation (wgmma); P = e4m3 against
#                the TILE's own row max (per-tile frame, clamped to >= running max - 24; O and l rescaled by the same 2^(f_old - f_new)).
#                NSPL 3 (items <= 1.5 x SMs, e.g. T 753): warpgroups 0 / 1 of CTA x take item x's two key halves, merged in FP32 through shared memory;
#                items beyond the grid split across warpgroup 2 of two CTAs, merged through L2 (FP32 partial + release / acquire flag, fixed order,
#                self-resetting flags in the state). Epilogue: O x v_scale x rcp.approx(l), per-head RMSNorm in FP32 (eps 1e-5), x sigmoid(gate)
#                with the gate tile TMA-loaded into shared memory beside Q, rcp.approx for 1 / (1 + 2^(-g log2 e)), bf16 [T, 1024].
# Precision: Q e4m3 (the prologue's FP8 queries, the 5.473 factor in the softmax scale as FA3), K / V e4m3 as cached (k_scale in the exp2 scale,
# v_scale in the epilogue), P e4m3 for PV, FP32 accumulation / row sums / rescales / merge, every key of the 2048 window attended. Deterministic: fixed
# reduction order everywhere, no float atomics. Shapes alone choose the path; nothing derived from the data survives the call.

_PF25_CPP = 'void pf25_attn(torch::Tensor q8, torch::Tensor kd, torch::Tensor vt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor gate, torch::Tensor out, torch::Tensor part, torch::Tensor flags, int64_t L, int64_t window, int64_t nspl, double sl2, double eps, int64_t grid, int64_t pdl);\nvoid pf25_gather(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor kd, torch::Tensor vt, int64_t L, int64_t window);\n'
_PF25_CU = r"""
#ifndef PF25_LOCAL_CHECK
#include <stdint.h>
#include <math.h>
#include <cuda.h>
#include <cuda_runtime.h>
#endif
#ifndef PF25_KERNELS_ONLY
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cudaTypedefs.h>
#endif

#define DEV __device__ __forceinline__
#ifndef PF25_S
#define PF25_S 3
#endif
#ifndef PF25_PREG
#define PF25_PREG 32
#endif
#ifndef PF25_CREG
#define PF25_CREG 160
#endif
#ifndef PF25_EPI
#define PF25_EPI 1
#endif
#ifndef PF25_FRM
#define PF25_FRM 1
#endif
#ifndef PF25_EARLY
#define PF25_EARLY 1
#endif
#define FULLM 0xffffffffu
// PFT-005b direct-bits P: 1 = ones-wgmma row sums waited at once, 2 = retired by the next tile's wait
#ifndef PF25_DB
#define PF25_DB 1
#endif
#define PF25_DBC 6.947500000f

namespace pf25 {
constexpr int BN = 128;     // keys per tile
constexpr int KT = 8192;    // K tile [128 keys][64 B] (64B swizzle)
constexpr int VT = 8192;    // V^T tile [64 dims][128 key slots] (128B swizzle; the 16-key slot order of the QK accumulator)
constexpr int QT = 4096;    // Q tile [64 rows = 8 positions x 8 q heads][64 B] (64B swizzle)
constexpr int GT = 8192;    // gate tile [64 rows = 8 positions x 8 q heads][64 bf16 = 128 B] (128B swizzle), loaded with the unit's Q tile
constexpr int S = PF25_S;   // ring stages per consumer warpgroup
constexpr int PW = 66;      // cross-CTA split partial row: O[64], m, l (FP32)
constexpr int PAD = 135;    // rows past a request's window that a tile can read (zero-filled by the gather)
constexpr int HB = 2048;    // in-CTA partial (NSPL 3): float4 [9][128 threads] = 18 KB in warpgroup 0's K ring
constexpr float FRAME_C = 24.f;  // FRM 1: a tile's P frame never sits more than 24 (log2 units) below the running max (|rescale| <= 2^24)
static_assert(S * KT >= 9 * HB, "the in-CTA partial lives in warpgroup 0's K ring");

struct WArgs {
  uint16_t* out;              // bf16 [T, Hq * 64]
  float* part;                // cross-CTA split partials: [n_items][64][PW]
  unsigned* flags;            // cross-CTA split flags: [n_items], 0 between calls (self-resetting)
  const int* seq;             // cache_seqlens [B] (cached + L)
  const float* ks;
  const float* vs;
  int B, L, Hkv, WDP, n_grp, n_items, n_units, NSPL, wl;
  float sl2;                  // softmax scale x log2(e) (k_scale applied in-kernel)
  float eps;                  // the norm-gate's RMSNorm eps
};
struct Maps { CUtensorMap k, vt, q, g; };
struct Unit { int k, part, b, h, i0, pmin, T0, nt, ta, tb; };

DEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(bar), "r"(cnt) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t ph) {
  uint32_t ok = 0;
  while (!ok) {
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(bar), "r"(ph) : "memory");
  }
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(bar) : "memory"); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t tx) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(bar), "r"(tx) : "memory");
}
DEV void tma3d(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               ::"r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
DEV void tma2d(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               ::"r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
DEV void tma_store2d(const CUtensorMap* m, uint32_t src, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\n" ::"l"(m), "r"(src), "r"(c0), "r"(c1)
               : "memory");
}
DEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\n" ::: "memory"); }
DEV void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
DEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
DEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
DEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(N) : "memory"); }
DEV void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
DEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }
DEV uint64_t desc64(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62); }
DEV uint64_t desc128(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62); }
DEV void sts128(uint32_t addr, uint4 v) {
  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
DEV void sts4f(uint32_t addr, float x, float y, float z, float w) {
  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");
}
DEV float4 lds4f(uint32_t addr) {
  float4 v;
  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");
  return v;
}
DEV uint32_t lds32(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.b32 %0, [%1];\n" : "=r"(v) : "r"(addr) : "memory");
  return v;
}
// 4 floats -> 4 e4m3 bytes (x0 lowest), round to nearest even, saturating
// PFT028B_SAT: z = sat(1 - y / 512) (y = L8 + 127 - c <= 135 here, so z > 0.5); e = bits 0x80000000 - (bits(z) << 8) = FP32 Mitchell 2^(y - 127), +0 at z = 1
// (masked keys); the native conversion rounds e to e4m3, so subnormal P codes are correctly rounded and the top code is 0x7E (satfinite)
DEV float zsat(float s, float a, float b) {
  float z;
  asm("fma.rn.sat.f32 %0, %1, %2, %3;\n" : "=f"(z) : "f"(s), "f"(a), "f"(b));
  return z;
}
DEV float zexp(float z) {
  uint32_t e;
  asm("mad.lo.u32 %0, %1, 0xFFFFFF00, 0x80000000;\n" : "=r"(e) : "r"(__float_as_uint(z)));
  return __uint_as_float(e);
}
DEV uint32_t pk4(float x0, float x1, float x2, float x3) {
#if PF25_DB
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n mov.b32 %0, {lo, hi};\n}\n"
      : "=r"(r) : "f"(zexp(x0)), "f"(zexp(x1)), "f"(zexp(x2)), "f"(zexp(x3)));
  return r;
#else
  uint32_t r;
  asm volatile("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
               " mov.b32 %0, {lo, hi};\n}\n"
               : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));
  return r;
#endif
}
DEV void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");
}
DEV void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
               : "memory");
}
DEV float ex2a(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEV float rsqa(float x) {
  float y;
  asm("rsqrt.approx.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
// the fast epilogue's reciprocal: one MUFU.RCP (PTX: max error 1 ulp over the full range; ftz: subnormal inputs / outputs flush to 0)
DEV float rcpa(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
  return y;
}
DEV uint32_t bf2(float lo, float hi) {  // two floats -> bf16x2 (round to nearest even), lo in the low half
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\n" : "=r"(r) : "f"(lo), "f"(hi));
  return r;
}
DEV void stg_u32(void* p, uint32_t v) { asm volatile("st.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEV float2 ldcg_f2(const float* p) {
  float2 v;
  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\n" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");
  return v;
}
DEV float ldcg_f(const float* p) {
  float v;
  asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p) : "memory");
  return v;
}
DEV void stcg_f2(float* p, float x, float y) { asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};\n" ::"l"(p), "f"(x), "f"(y) : "memory"); }
DEV void stcg_f(float* p, float x) { asm volatile("st.global.cg.f32 [%0], %1;\n" ::"l"(p), "f"(x) : "memory"); }
DEV unsigned ld_acquire(const unsigned* p) {
  unsigned v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV void red_release_add(unsigned* p, unsigned v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEV void st_relaxed(unsigned* p, unsigned v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory"); }
DEV void nbar_sync(uint32_t id, uint32_t n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void nbar_arrive(uint32_t id, uint32_t n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
DEV void nsleep() { asm volatile("nanosleep.u32 32;\n" ::: "memory"); }

DEV void qk0(float (&d)[64], uint64_t adesc, uint64_t bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])
               : "l"(adesc), "l"(bdesc) : "memory");
}
DEV void qk1(float (&d)[64], uint64_t adesc, uint64_t bdesc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
               : "l"(adesc), "l"(bdesc) : "memory");
}
DEV void pv64(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\n}\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc) : "memory");
}


DEV int unit_of(int s, int r, int S3) { return r * S3 + ((r & 1) ? (S3 - 1 - s) : s); }
// the work unit of warpgroup c of CTA x in round r (false: none left). Item k = (request b, KV head h, 8 positions from i0), longest windows first.
// NSPL 1: item = unit (snake rounds); NSPL 2: item = unit / 2, part = unit & 1, every unit in round 0; NSPL 3 (one round): warpgroups 0 / 1 of CTA x
// take item x's parts 0 / 1, warpgroup 2 of CTA x takes part x & 1 of item G + x / 2. Part 0 = the item's first nt / 2 tiles, part 1 = the rest (the
// causal edge). Dense row coordinates: pmin = the own key of position i0; the item's keys = [T0, T0 + 128 nt).
DEV bool unit_at(const WArgs& a, int c, int x, int G, int r, Unit& U) {
  int k, part;
  if (a.NSPL == 3) {
    if (r > 0) return false;
    k = (c < 2) ? x : G + (x >> 1);
    part = (c < 2) ? c : (x & 1);
    if (k >= a.n_items) return false;
  } else {
    const int u = unit_of(c * G + x, r, 3 * G);
    if (u >= a.n_units) return false;
    k = (a.NSPL == 2) ? (u >> 1) : u;
    part = (a.NSPL == 2) ? (u & 1) : 0;
  }
  U.k = k;
  U.part = part;
  const int nbh = a.B * a.Hkv;
  const int q = k / nbh;
  const int bh = k - q * nbh;
  U.b = bh / a.Hkv;
  U.h = bh - U.b * a.Hkv;
  U.i0 = 8 * (a.n_grp - 1 - q);
  const int sc = a.seq[U.b] - a.L;   // cached tokens of request b
  const int w0 = max(0, sc - a.wl);  // its dense window starts at key w0
  U.pmin = sc - w0 + U.i0;
  U.T0 = max(0, U.pmin - a.wl) & ~15;  // 16-aligned: the V^T slot permutation works on 16-key groups
  U.nt = (U.pmin + 8 - U.T0 + BN - 1) / BN;
  const int h2 = U.nt >> 1;
  const bool split = a.NSPL >= 2;
  U.ta = (split && part == 1) ? h2 : 0;
  U.tb = (split && part == 0) ? h2 : U.nt;
  return true;
}

DEV void cvt_p(const float (&s)[64], uint32_t (&p)[16]) {
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    p[4 * c + 0] = pk4(s[16 * c + 0], s[16 * c + 1], s[16 * c + 4], s[16 * c + 5]);
    p[4 * c + 1] = pk4(s[16 * c + 2], s[16 * c + 3], s[16 * c + 6], s[16 * c + 7]);
    p[4 * c + 2] = pk4(s[16 * c + 8], s[16 * c + 9], s[16 * c + 12], s[16 * c + 13]);
    p[4 * c + 3] = pk4(s[16 * c + 10], s[16 * c + 11], s[16 * c + 14], s[16 * c + 15]);
  }
}
// element 4 jj + e = (row g + 8 (e >> 1), tile key 8 jj + 2 t + (e & 1)); base = (dense position of row g) - 2 t - (tile start)
// causal: masked iff 8 jj + (e & 1) > base + (e >> 1)   (key after the row's own key)
DEV void mask_c(float (&s)[64], int base) {
#pragma unroll
  for (int jj = 0; jj < 16; ++jj)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[4 * jj + e] = (8 * jj + (e & 1) > base + (e >> 1)) ? -INFINITY : s[4 * jj + e];
}
// window: masked iff 8 jj + (e & 1) < base + (e >> 1), base = the causal base - (W - 1)   (key older than the row's window)
DEV void mask_w(float (&s)[64], int base) {
#pragma unroll
  for (int jj = 0; jj < 16; ++jj)
#pragma unroll
    for (int e = 0; e < 4; ++e) s[4 * jj + e] = (8 * jj + (e & 1) < base + (e >> 1)) ? -INFINITY : s[4 * jj + e];
}
// m = the running row max, f = the frame O and l are kept in (log2 units). FRM 0 (FA3 / PF-022): f = m, P quantized against the running max.
// FRM 1: f = the tile's own row max (clamped to >= m - FRAME_C): every tile's P uses e4m3's whole range (P <= 2^8, no saturation); O and l are
// rescaled by the same factor 2^(f_old - f_new) (<= 2^FRAME_C), which cancels exactly in O / l.
template <int FRM>
DEV void max_fin(float mx0, float mx1, float& m0, float& m1, float& f0, float& f1, float& al0, float& al1, float& nb0, float& nb1, float sl2) {
  mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));
  mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));
  mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));
  mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));
  if constexpr (FRM == 0) {
    const float mn0 = fmaxf(m0, mx0 * sl2), mn1 = fmaxf(m1, mx1 * sl2);
    const float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;
    al0 = ex2a(m0 - mu0);
    al1 = ex2a(m1 - mu1);
    m0 = mn0;
    m1 = mn1;
    f0 = mn0;
    f1 = mn1;
    nb0 = 8.f - mu0;  // FA3's FP8 max_offset 8: P <= 2^8
    nb1 = 8.f - mu1;
  } else {
    const float t0 = mx0 * sl2, t1 = mx1 * sl2;  // this tile's row max
    m0 = fmaxf(m0, t0);
    m1 = fmaxf(m1, t1);
    const float fn0 = fmaxf(t0, m0 - FRAME_C), fn1 = fmaxf(t1, m1 - FRAME_C);  // -inf only while every key so far is masked
    const float fu0 = (fn0 == -INFINITY) ? 0.f : fn0, fu1 = (fn1 == -INFINITY) ? 0.f : fn1;
    al0 = ex2a(f0 - fu0);  // f = -inf before the first key: 0
    al1 = ex2a(f1 - fu1);
    f0 = fn0;
    f1 = fn1;
    nb0 = 8.f - fu0;  // max_offset 8 against the frame: P <= 2^8
    nb1 = 8.f - fu1;
  }
}
// PF-018 KIND 3 / PF-022 ORD 0: chain row max, exps in place, FP32 FADD sums over the whole tile
template <int FRM>
DEV void sm_a(float (&s)[64], float& m0, float& m1, float& f0, float& f1, float& l0, float& l1, float& al0, float& al1, float sl2) {
  float mx0 = fmaxf(s[0], s[1]), mx1 = fmaxf(s[2], s[3]);
#pragma unroll
  for (int jj = 1; jj < 16; ++jj) {
    mx0 = fmaxf(mx0, fmaxf(s[4 * jj], s[4 * jj + 1]));
    mx1 = fmaxf(mx1, fmaxf(s[4 * jj + 2], s[4 * jj + 3]));
  }
  float nb0, nb1;
  max_fin<FRM>(mx0, mx1, m0, m1, f0, f1, al0, al1, nb0, nb1, sl2);
#if PF25_DB
  // PFT028B_SAT: z = sat(1 - y / 512), y = L8 + 127 - c, L8 = s sl2 + nb (<= 8 against the frame), c = 7 - DBC = 0.0525 (pk4 encodes z)
  const float sA = sl2 * -0.001953125f, B0 = (392.f - PF25_DBC - nb0) * 0.001953125f, B1 = (392.f - PF25_DBC - nb1) * 0.001953125f;
#pragma unroll
  for (int i = 0; i < 64; ++i) s[i] = zsat(s[i], sA, (i & 2) ? B1 : B0);
#else
  float sa0 = 0.f, sa1 = 0.f, sb0 = 0.f, sb1 = 0.f;
#pragma unroll
  for (int i = 0; i < 64; ++i) {
    const float e = ex2a(fmaf(s[i], sl2, (i & 2) ? nb1 : nb0));
    s[i] = e;
    if (i & 2) { if (i & 4) sb1 += e; else sa1 += e; }
    else       { if (i & 4) sb0 += e; else sa0 += e; }
  }
  l0 = fmaf(l0, al0, sa0 + sb0);
  l1 = fmaf(l1, al1, sa1 + sb1);
#endif
}
// one tile's masks + softmax; kb = the tile's first dense row, pb = the dense position of row g - 2 t
template <int FRM>
DEV void soft_a(float (&s)[64], float& m0, float& m1, float& f0, float& f1, float& l0, float& l1, float& al0, float& al1, float sl2, int kb, int pmin,
                int pb, int wl) {
  if (kb + (BN - 1) > pmin) mask_c(s, pb - kb);
  if (kb < pmin + 7 - wl) mask_w(s, pb - kb - wl);
  sm_a<FRM>(s, m0, m1, f0, f1, l0, l1, al0, al1, sl2);
}
#if PF25_DB
DEV void ones4(float (&d)[4], const uint32_t (&p)[16], uint64_t desc) {
  asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 0, 0;\n"
               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "l"(desc) : "memory");
#pragma unroll
  for (int c = 1; c < 4; ++c)
    asm volatile("{\n .reg .pred p;\n setp.ne.b32 p, 1, 0;\n"
                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\n}\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(p[4 * c]), "r"(p[4 * c + 1]), "r"(p[4 * c + 2]), "r"(p[4 * c + 3]), "l"(desc)
                 : "memory");
}
DEV void fence4(float (&d)[4]) { asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])::"memory"); }
#endif
DEV void pv4(float (&o)[32], const uint32_t (&p)[16], uint64_t dv) {
  pv64(o, p[0], p[1], p[2], p[3], dv);
  pv64(o, p[4], p[5], p[6], p[7], dv + 2);
  pv64(o, p[8], p[9], p[10], p[11], dv + 4);
  pv64(o, p[12], p[13], p[14], p[15], dv + 6);
}

template <int EPI, int FRM, int EARLY>
__global__ void __launch_bounds__(512, 1) wattn(const __grid_constant__ WArgs a, const __grid_constant__ Maps tm) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);
  const uint32_t sK = su32(smem), sV = sK + 3 * S * KT, sQ = sV + 3 * S * VT, sG = sQ + 6 * QT;
  const uint32_t fullb = sG + 6 * GT, emptyb = fullb + 24 * S, qfullb = emptyb + 24 * S, qemptyb = qfullb + 48, gfullb = qemptyb + 48;
#if PF25_DB
  const uint32_t onesb = (gfullb + 48 + 127) & ~127u;
#endif
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int G = gridDim.x, x = blockIdx.x;
  if (tid == 0) {
    for (int i = 0; i < 3 * S; ++i) {
      mbar_init(fullb + 8 * i, 1);
      mbar_init(emptyb + 8 * i, 4);  // one arrive per consumer warp of the ring's warpgroup
    }
    for (int i = 0; i < 6; ++i) {
      mbar_init(qfullb + 8 * i, 1);
      mbar_init(qemptyb + 8 * i, 4);
      mbar_init(gfullb + 8 * i, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
#if PF25_DB
  if (tid < 256) asm volatile("st.shared.b32 [%0], %1;\n" ::"r"(onesb + 4 * tid), "r"(0x38383838u) : "memory");
  fence_async_smem();
#endif
  __syncthreads();
  // PDL: griddepcontrol.wait = the gather (and everything before it) is complete and visible. EARLY 1: only the reads of the gather's output (the
  // K / V tile TMAs) wait; the first unit's seq decode and Q / gate TMAs read the prologue's q8, the GEMM's gate and inputs, all complete before the
  // gather started (it is launched without PDL); warp 3 waits too, so this grid never completes before the gather.
  if (!EARLY) pdl_wait();
  if (warp < 4) {
    // ------------------------------------------------------------------------------------------------ producers: warp c feeds warpgroup c
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(PF25_PREG) : "memory");
    if (warp < 3 && lane == 0) {
      const int c = warp;
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(&tm.k) : "memory");
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(&tm.vt) : "memory");
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(&tm.q) : "memory");
      asm volatile("prefetch.tensormap [%0];\n" ::"l"(&tm.g) : "memory");
      const uint32_t rK = sK + c * S * KT, rV = sV + c * S * VT, rQ = sQ + 2 * c * QT, rG = sG + 2 * c * GT;
      const uint32_t rf = fullb + 8 * S * c, re = emptyb + 8 * S * c, qf = qfullb + 16 * c, qe = qemptyb + 16 * c, gf = gfullb + 16 * c;
      int st = 0, n = 0;
      uint32_t ph = 0;
      bool waited = !EARLY;
      Unit U;
      for (int r = 0; unit_at(a, c, x, G, r, U); ++r) {
        const int qs = r & 1;
        if (r >= 2) mbar_wait(qe + 8 * qs, ((r >> 1) - 1) & 1);  // unit r - 2 released its Q / gate slot (after its epilogue)
        if (EARLY != 2) {  // EARLY 1: q8 is complete before the previous kernel starts
          mbar_expect_tx(qf + 8 * qs, QT);
          tma3d(rQ + qs * QT, &tm.q, qf + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0);
        }
        mbar_expect_tx(gf + 8 * qs, GT);
        tma3d(rG + qs * GT, &tm.g, gf + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0);
        if (!waited) {
          pdl_wait();
          waited = true;
        }
        if (EARLY == 2) {  // EARLY 2 (PF-028): q8 is written by the kernel this one follows (the fused prologue + gather): the Q tile waits for it, the gate tile (a GEMM output) does not
          mbar_expect_tx(qf + 8 * qs, QT);
          tma3d(rQ + qs * QT, &tm.q, qf + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0);
        }
        for (int j = U.ta; j < U.tb; ++j) {
          if (n >= S) mbar_wait(re + 8 * st, ph ^ 1);
          const int kb = U.T0 + BN * j;
          mbar_expect_tx(rf + 8 * st, KT + VT);
          tma3d(rK + st * KT, &tm.k, rf + 8 * st, 0, U.h, U.b * a.WDP + kb);
          tma2d(rV + st * VT, &tm.vt, rf + 8 * st, kb, (U.b * a.Hkv + U.h) * 64);
          ++n;
          if (++st == S) { st = 0; ph ^= 1; }
        }
      }
      if (!waited) pdl_wait();
    } else if (EARLY && warp == 3) {
      pdl_wait();
    }
    return;
  }

  // -------------------------------------------------------------------------------------------------- consumers: warpgroup c = 64 rows
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(PF25_CREG) : "memory");
  const int cw = __shfl_sync(FULLM, warp - 4, 0);  // warp-uniform to the compiler
  const int c = cw >> 2, w = cw & 3;
  const int g = lane >> 2, t = lane & 3;
  const float sl2 = a.sl2 * __ldg(a.ks);
  const float vsc = __ldg(a.vs);
  const uint64_t dK0 = desc64(sK + c * S * KT), dV0 = desc128(sV + c * S * VT), dQ0 = desc64(sQ + 2 * c * QT);
  const uint32_t rf = fullb + 8 * S * c, re = emptyb + 8 * S * c, qf = qfullb + 16 * c, qe = qemptyb + 16 * c, gf = gfullb + 16 * c;
#if PF25_DB
  const uint64_t dOn = (uint64_t)((onesb & 0x3FFFF) >> 4) | (8ull << 16) | (16ull << 32);
#endif
  const int R0 = 16 * w + g;  // this thread's rows R0, R0 + 8 of the unit's 64 (row = 8 x position + head)
  const uint32_t pin = sK + (uint32_t)(32 * w + lane) * 16;  // NSPL 3 in-CTA partial slot of this thread (warpgroup 0's K ring)
  int st = 0;
  uint32_t ph = 0;
  Unit U;
  for (int r = 0; unit_at(a, c, x, G, r, U); ++r) {
    const int qs = r & 1;
    const uint64_t dQ = dQ0 + (uint64_t)(qs * (QT >> 4));
    const int pb = U.pmin + 2 * w - 2 * t;  // dense position of row g (row g + 8: + 1), minus 2 t
    float o[32];
#pragma unroll
    for (int k = 0; k < 32; ++k) o[k] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, f0 = -INFINITY, f1 = -INFINITY, l0 = 0.f, l1 = 0.f;
    mbar_wait(qf + 8 * qs, (r >> 1) & 1);
    if (U.tb > U.ta) {
      float s[64];
      uint32_t p[16];
      float al0, al1;
      int kb = U.T0 + BN * U.ta;
      mbar_wait(rf + 8 * st, ph);
      wgmma_fence();
      qk0(s, dQ, dK0 + (uint64_t)(st * (KT >> 4)));
      qk1(s, dQ + 2, dK0 + (uint64_t)(st * (KT >> 4) + 2));
      wgmma_commit();
      wgmma_wait<0>();
      soft_a<FRM>(s, m0, m1, f0, f1, l0, l1, al0, al1, sl2, kb, U.pmin, pb, a.wl);
      cvt_p(s, p);
#if PF25_DB
      {
        float d8[4];
        wgmma_fence();
        ones4(d8, p, dOn);
        wgmma_commit();
        wgmma_wait<0>();
        fence4(d8);
        l0 = fmaf(l0, al0, d8[0]);
        l1 = fmaf(l1, al1, d8[2]);
      }
#endif
#pragma unroll 1
      for (int j = U.ta + 1; j < U.tb; ++j) {
        int st1 = st + 1;
        uint32_t ph1 = ph;
        if (st1 == S) { st1 = 0; ph1 ^= 1; }
        mbar_wait(rf + 8 * st1, ph1);
        wgmma_fence();
        qk0(s, dQ, dK0 + (uint64_t)(st1 * (KT >> 4)));
        qk1(s, dQ + 2, dK0 + (uint64_t)(st1 * (KT >> 4) + 2));
        wgmma_commit();
        pv4(o, p, dV0 + (uint64_t)(st * (VT >> 4)));
        wgmma_commit();
        kb = U.T0 + BN * j;
        wgmma_wait<1>();  // QK(j) done; PV(j-1) may still run
        soft_a<FRM>(s, m0, m1, f0, f1, l0, l1, al0, al1, sl2, kb, U.pmin, pb, a.wl);
        wgmma_wait<0>();  // PV(j-1) done: O and the P registers are free
#pragma unroll
        for (int k = 0; k < 32; ++k) o[k] *= (k & 2) ? al1 : al0;
        __syncwarp();
        if (lane == 0) mbar_arrive(re + 8 * st);
        st = st1;
        ph = ph1;
        cvt_p(s, p);
#if PF25_DB
        {
          float d8[4];
          wgmma_fence();
          ones4(d8, p, dOn);
          wgmma_commit();
          wgmma_wait<0>();
          fence4(d8);
          l0 = fmaf(l0, al0, d8[0]);
          l1 = fmaf(l1, al1, d8[2]);
        }
#endif
      }
      wgmma_fence();
      pv4(o, p, dV0 + (uint64_t)(st * (VT >> 4)));
      wgmma_commit();
      wgmma_wait<0>();
      __syncwarp();
      if (lane == 0) mbar_arrive(re + 8 * st);
      if (++st == S) { st = 0; ph ^= 1; }
    }
#if !PF25_DB
    l0 += __shfl_xor_sync(FULLM, l0, 1);
    l1 += __shfl_xor_sync(FULLM, l1, 1);
    l0 += __shfl_xor_sync(FULLM, l0, 2);
    l1 += __shfl_xor_sync(FULLM, l1, 2);
#endif
    bool epi = true;
    if (a.NSPL >= 2) {
      const bool incta = (a.NSPL == 3) && (c < 2);
      if (U.part == 0) {
        epi = false;
        if (incta) {  // part 0 of an in-CTA item (warpgroup 0): FP32 (O and l in frame f, f, l) into its own idle K ring, then named barrier 4
#pragma unroll
          for (int k4 = 0; k4 < 8; ++k4) sts4f(pin + k4 * HB, o[4 * k4], o[4 * k4 + 1], o[4 * k4 + 2], o[4 * k4 + 3]);
          sts4f(pin + 8 * HB, f0, f1, l0, l1);
          __threadfence_block();
          nbar_arrive(4, 256);
        } else {  // part 0 of a cross-CTA item: FP32 partial -> L2, then the flag (one release-add per warp)
          float* pp = a.part + (size_t)U.k * (64 * PW);
#pragma unroll
          for (int r2 = 0; r2 < 2; ++r2) {
            float* pr = pp + (R0 + 8 * r2) * PW;
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) stcg_f2(pr + 8 * jj + 2 * t, o[4 * jj + 2 * r2], o[4 * jj + 2 * r2 + 1]);
            if (t == 0) {
              stcg_f(pr + 64, r2 ? f1 : f0);
              stcg_f(pr + 65, r2 ? l1 : l0);
            }
          }
          __syncwarp();
          if (lane == 0) {
            __threadfence();
            red_release_add(a.flags + U.k, 1u);
          }
        }
      } else if (incta) {  // part 1 of an in-CTA item (warpgroup 1, the owner): merge part 0 (first), then part 1, in FP32
        nbar_sync(4, 256);
        const float4 ml = lds4f(pin + 8 * HB);
        float4 ov[8];
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) ov[k4] = lds4f(pin + k4 * HB);
        const float mm0 = fmaxf(ml.x, f0), mm1 = fmaxf(ml.y, f1);
        const float fa0 = (ml.x == -INFINITY) ? 0.f : ex2a(ml.x - mm0), fb0 = (f0 == -INFINITY) ? 0.f : ex2a(f0 - mm0);
        const float fa1 = (ml.y == -INFINITY) ? 0.f : ex2a(ml.y - mm1), fb1 = (f1 == -INFINITY) ? 0.f : ex2a(f1 - mm1);
#pragma unroll
        for (int k4 = 0; k4 < 8; ++k4) {
          o[4 * k4 + 0] = fmaf(ov[k4].x, fa0, o[4 * k4 + 0] * fb0);
          o[4 * k4 + 1] = fmaf(ov[k4].y, fa0, o[4 * k4 + 1] * fb0);
          o[4 * k4 + 2] = fmaf(ov[k4].z, fa1, o[4 * k4 + 2] * fb1);
          o[4 * k4 + 3] = fmaf(ov[k4].w, fa1, o[4 * k4 + 3] * fb1);
        }
        l0 = fmaf(ml.z, fa0, l0 * fb0);
        l1 = fmaf(ml.w, fa1, l1 * fb1);
      } else {  // part 1 of a cross-CTA item (the owner): wait for part 0's four warps, merge in a fixed order (part 0, then part 1)
        float* pp = a.part + (size_t)U.k * (64 * PW);
        if (lane == 0) {
          while (ld_acquire(a.flags + U.k) < 4u) nsleep();
        }
        __syncwarp();
#pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {
          const float* pr = pp + (R0 + 8 * r2) * PW;
          const float ma = ldcg_f(pr + 64), la = ldcg_f(pr + 65);
          const float mb = r2 ? f1 : f0, lb = r2 ? l1 : l0;
          const float mm = fmaxf(ma, mb);
          const float fa = (ma == -INFINITY) ? 0.f : ex2a(ma - mm), fb = (mb == -INFINITY) ? 0.f : ex2a(mb - mm);
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const float2 v = ldcg_f2(pr + 8 * jj + 2 * t);
            o[4 * jj + 2 * r2] = fmaf(v.x, fa, o[4 * jj + 2 * r2] * fb);
            o[4 * jj + 2 * r2 + 1] = fmaf(v.y, fa, o[4 * jj + 2 * r2 + 1] * fb);
          }
          if (r2) l1 = fmaf(la, fa, lb * fb);
          else l0 = fmaf(la, fa, lb * fb);
        }
        nbar_sync(1 + c, 128);  // the warpgroup's four warps have read the partial
        if (w == 0 && lane == 0) st_relaxed(a.flags + U.k, 0u);  // self-reset for the next call
      }
    }
    mbar_wait(gf + 8 * qs, (r >> 1) & 1);  // the gate tile (issued with the Q tile, long landed)
    if (epi) {
      // epilogue: O * v_scale / l, per-head RMSNorm (FP32), * sigmoid(gate), bf16; the gate from shared memory (128B swizzle: 16-byte chunk
      // jj of row R sits at chunk jj ^ (R & 7) = jj ^ g; the 16 loads are bank-conflict-free)
      const uint32_t gsm = sG + (uint32_t)((2 * c + qs) * GT) + (uint32_t)(R0 * 128 + 4 * t);
      uint32_t gv[16];
#pragma unroll
      for (int r2 = 0; r2 < 2; ++r2)
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) gv[8 * r2 + jj] = lds32(gsm + (uint32_t)(r2 * 1024 + ((jj ^ g) << 4)));
      const int hq = 8 * U.h + g;
#pragma unroll
      for (int r2 = 0; r2 < 2; ++r2) {
        const int pos = U.i0 + 2 * w + r2;  // warp-uniform
        if (pos < a.L) {
          const size_t tok = (size_t)U.b * a.L + pos;
          const float lr = r2 ? l1 : l0;
          const float inv = (EPI == 1) ? vsc * rcpa(lr) : vsc / lr;
          float xv[16];
          float ss = 0.f;
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            xv[2 * jj] = o[4 * jj + 2 * r2] * inv;
            xv[2 * jj + 1] = o[4 * jj + 2 * r2 + 1] * inv;
            ss = fmaf(xv[2 * jj], xv[2 * jj], ss);
            ss = fmaf(xv[2 * jj + 1], xv[2 * jj + 1], ss);
          }
          ss += __shfl_xor_sync(FULLM, ss, 1);
          ss += __shfl_xor_sync(FULLM, ss, 2);
          const float rs = rsqa(ss * (1.f / 64.f) + a.eps);
          uint16_t* op = a.out + tok * (size_t)(8 * a.Hkv * 64) + hq * 64 + 2 * t;
#pragma unroll
          for (int jj = 0; jj < 8; ++jj) {
            const uint32_t gw = gv[8 * r2 + jj];
            const float g0 = __uint_as_float(gw << 16), g1 = __uint_as_float(gw & 0xffff0000u);
            float y0, y1;
            if (EPI == 1) {
              y0 = xv[2 * jj] * rs * rcpa(1.f + ex2a(-g0 * 1.4426950408889634f));
              y1 = xv[2 * jj + 1] * rs * rcpa(1.f + ex2a(-g1 * 1.4426950408889634f));
            } else {
              y0 = xv[2 * jj] * rs / (1.f + ex2a(-g0 * 1.4426950408889634f));
              y1 = xv[2 * jj + 1] * rs / (1.f + ex2a(-g1 * 1.4426950408889634f));
            }
            stg_u32(op + 8 * jj, bf2(y0, y1));
          }
        }
      }
    }
    fence_async_smem();  // the generic reads of the gate slot precede the producer's next TMA write into it
    __syncwarp();
    if (lane == 0) mbar_arrive(qe + 8 * qs);
  }
}

// the exact dense-window gather (PF-022's, unchanged): dense row r of request b <-> key w0 + r (w0 = max(0, cached - wl)), r < WD = cache_seqlens - w0;
// rows [WD, WD + PAD) zero (finite bytes for every tile the attention reads); K rows -> kd [B, WDP, 2, 64]; V rows -> smem -> ldmatrix.x4.trans / PRMT /
// stmatrix.x4 -> V^T [128 rows = (head, dim)][128 key slots] (128B swizzle, the QK accumulator's 16-key slot order) -> one TMA 2D store at (chunk, request)
__global__ void __launch_bounds__(256) gwin(const uint4* __restrict__ kp, const uint4* __restrict__ vp, const int* __restrict__ pt, int pt_stride,
                                            int page, const int* __restrict__ seqlens, int L, int wl, uint4* __restrict__ kd, int WDP, int cpr,
                                            const __grid_constant__ CUtensorMap vtmap) {
  pdl_trigger();  // the attention kernel may launch (its threads wait for this grid in griddepcontrol.wait)
  extern __shared__ __align__(1024) uint8_t g_raw[];
  uint8_t* gs = g_raw + ((1024 - (su32(g_raw) & 1023)) & 1023);
  const uint32_t sv = su32(gs), svt = sv + 16384;
  const int b = blockIdx.x / cpr, cb = blockIdx.x - b * cpr, c0 = cb * 128;
  const int sq = seqlens[b], sc = sq - L, w0 = max(0, sc - wl), WD = sq - w0;
  if (c0 >= WD + PAD) return;
  const int tid = threadIdx.x, cc = tid & 7, warp = tid >> 5, lane = tid & 31;
  const int* ptb = pt + (long long)b * pt_stride;
  uint4 kv[4], vv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int r = c0 + (tid >> 3) + 32 * i;
    kv[i] = make_uint4(0, 0, 0, 0);
    vv[i] = make_uint4(0, 0, 0, 0);
    if (r < WD) {
      const int key = w0 + r;
      const long long src = (page == 1) ? (long long)ptb[key] : (long long)ptb[key / page] * page + (key % page);
      kv[i] = __ldg(kp + src * 8 + cc);
      vv[i] = __ldg(vp + src * 8 + cc);
    }
  }
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int rl = (tid >> 3) + 32 * i;
    kd[((long long)b * WDP + c0 + rl) * 8 + cc] = kv[i];
    sts128(sv + rl * 128 + ((cc ^ (rl & 7)) << 4), vv[i]);
  }
  __syncthreads();
  {
    const int kg = warp & 3, hh = warp >> 2;
    const int sm = lane >> 3, sr = lane & 7;
    const int sn = 2 * sr + ((sm & 1) ^ (sr >> 2));
    const uint32_t sel0 = ((lane >> 2) < 4) ? 0x6420u : 0x7531u, sel1 = sel0 ^ 0x1111u;
#pragma unroll
    for (int dg = 0; dg < 4; ++dg) {
      uint32_t r0, r1, r2, r3;
      ldsm4t(sv + (uint32_t)(32 * kg + lane) * 128u + ((uint32_t)((4 * hh + dg) ^ (lane & 7)) << 4), r0, r1, r2, r3);
      const int row = 64 * hh + 16 * dg + sn, chunk = 2 * kg + (sm >> 1);
      stsm4(svt + (uint32_t)row * 128u + ((uint32_t)(chunk ^ (row & 7)) << 4), __byte_perm(r0, r1, sel0), __byte_perm(r0, r1, sel1),
            __byte_perm(r2, r3, sel0), __byte_perm(r2, r3, sel1));
    }
  }
  fence_async_smem();
  __syncthreads();
  if (tid == 0) {
    tma_store2d(&vtmap, svt, c0, b * 128);
    bulk_commit();
    bulk_wait_read0();
  }
}
}  // namespace pf25

#ifdef PF25_LOCAL_CHECK
template __global__ void pf25::wattn<1, 0, 0>(const pf25::WArgs, const pf25::Maps);
template __global__ void pf25::wattn<1, 1, 1>(const pf25::WArgs, const pf25::Maps);
template __global__ void pf25::wattn<2, 0, 0>(const pf25::WArgs, const pf25::Maps);
#endif

#ifndef PF25_KERNELS_ONLY
static PFN_cuTensorMapEncodeTiled_v12000 pf25_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    void* ptr = nullptr;
    cudaDriverEntryPointQueryResult q;
    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q));
    TORCH_CHECK(ptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");
    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);
  }
  return fn;
}
static void pf25_map(CUtensorMap* m, void* base, int rank, const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,
                     CUtensorMapSwizzle sw) {
  const cuuint32_t estr[3] = {1, 1, 1};
  CUresult r = pf25_encode()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, base, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,
                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);
}
static void pf25_vt_map(CUtensorMap* m, const torch::Tensor& vt, int box_rows) {
  const int64_t WDP = vt.size(3);
  const cuuint64_t dims[2] = {(cuuint64_t)WDP, (cuuint64_t)(vt.size(0) * vt.size(1) * 64)};
  const cuuint64_t strides[1] = {(cuuint64_t)WDP};
  const cuuint32_t box[2] = {pf25::BN, (cuuint32_t)box_rows};
  pf25_map(m, vt.data_ptr(), 2, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
}
static size_t pf25_smem() { return (size_t)(PF25_DB ? 1152 : 0) + 6 * pf25::S * 8192 + 6 * pf25::QT + 6 * pf25::GT + 8 * (6 * pf25::S + 18) + 1024; }

void pf25_attn(torch::Tensor q8, torch::Tensor kd, torch::Tensor vt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor gate,
               torch::Tensor out, torch::Tensor part, torch::Tensor flags, int64_t L, int64_t window, int64_t nspl, double sl2, double eps,
               int64_t grid, int64_t pdl) {
  pf25::WArgs a;
  a.B = (int)kd.size(0);
  a.WDP = (int)kd.size(1);
  a.Hkv = (int)kd.size(2);
  a.L = (int)L;
  a.wl = (int)window - 1;
  a.n_grp = (int)((L + 7) / 8);
  a.n_items = a.B * a.Hkv * a.n_grp;
  a.NSPL = (int)nspl;
  a.n_units = (nspl == 1) ? a.n_items : 2 * a.n_items;
  const int64_t T = (int64_t)a.B * L, hq = 8 * a.Hkv;
  TORCH_CHECK(nspl >= 1 && nspl <= 3, "nspl");
  TORCH_CHECK(kd.dim() == 4 && kd.size(3) == 64 && kd.is_contiguous(), "kd [B, WDP, Hkv, 64]");
  TORCH_CHECK(vt.dim() == 4 && vt.size(0) == a.B && vt.size(1) == a.Hkv && vt.size(2) == 64 && vt.size(3) == a.WDP && vt.is_contiguous(), "vt");
  TORCH_CHECK(a.WDP % 128 == 0 && a.WDP >= L + window - 1 + pf25::PAD, "WDP");
  TORCH_CHECK(q8.size(0) == T && q8.size(1) == hq && q8.size(2) == 64 && q8.is_contiguous(), "q8 [T, Hq, 64]");
  TORCH_CHECK(gate.dim() == 2 && gate.size(0) == T && gate.size(1) == hq * 64 && gate.stride(1) == 1 && (gate.stride(0) * 2) % 16 == 0 &&
              ((uintptr_t)gate.data_ptr() & 15) == 0 && gate.element_size() == 2, "gate bf16 [T, Hq * 64], 16-byte aligned rows");
  TORCH_CHECK(out.dim() == 2 && out.size(0) == T && out.size(1) == hq * 64 && out.is_contiguous(), "out");
  TORCH_CHECK(seq.dtype() == torch::kInt32 && seq.numel() == a.B, "seq");
  if (nspl >= 2) TORCH_CHECK(part.numel() >= (int64_t)a.n_items * 64 * pf25::PW && flags.numel() >= a.n_items, "split workspaces");
  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());
  a.part = part.data_ptr<float>();
  a.flags = reinterpret_cast<unsigned*>(flags.data_ptr<int>());
  a.seq = seq.data_ptr<int>();
  a.ks = ks.data_ptr<float>();
  a.vs = vs.data_ptr<float>();
  a.sl2 = (float)sl2;
  a.eps = (float)eps;
  pf25::Maps m;
  {
    const cuuint64_t dims[3] = {64, (cuuint64_t)a.Hkv, (cuuint64_t)a.B * a.WDP};
    const cuuint64_t strides[2] = {64, (cuuint64_t)a.Hkv * 64};
    const cuuint32_t box[3] = {64, 1, pf25::BN};
    pf25_map(&m.k, kd.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_64B);
  }
  pf25_vt_map(&m.vt, vt, 64);
  {
    const cuuint64_t dims[3] = {64, (cuuint64_t)hq, (cuuint64_t)T};
    const cuuint64_t strides[2] = {64, (cuuint64_t)hq * 64};
    const cuuint32_t box[3] = {64, 8, 8};
    pf25_map(&m.q, q8.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_64B);
  }
  {
    const cuuint64_t dims[3] = {128, (cuuint64_t)hq, (cuuint64_t)T};
    const cuuint64_t strides[2] = {128, (cuuint64_t)gate.stride(0) * 2};
    const cuuint32_t box[3] = {128, 8, 8};
    pf25_map(&m.g, gate.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  int G;
  if (nspl == 3) {
    G = (int)std::min<int64_t>(grid, a.n_items);
    TORCH_CHECK(2 * (a.n_items - G) <= G, "NSPL 3 needs n_items <= 1.5 x grid");
  } else {
    G = (int)std::min<int64_t>(grid, a.n_units);
    TORCH_CHECK(nspl == 1 || a.n_units <= 3 * G, "NSPL 2 needs every unit in the first round");
  }
  auto kern = pf25::wattn<PF25_EPI, PF25_FRM, PF25_EARLY>;
  const size_t smem = pf25_smem();
  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(G);
  cfg.blockDim = dim3(512);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = pdl ? 1 : 0;
  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, a, m));
}

void pf25_gather(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor kd, torch::Tensor vt, int64_t L, int64_t window) {
  const int B = (int)seq.size(0);
  const int WDP = (int)kd.size(1);
  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.size(-2) == 2 && kc.size(-1) == 64, "pools [pages, page, 2, 64]");
  TORCH_CHECK(kd.size(0) == B && kd.size(2) == 2 && WDP % 128 == 0 && vt.size(3) == WDP, "kd / vt");
  TORCH_CHECK(pt.dtype() == torch::kInt32 && pt.is_contiguous() && seq.dtype() == torch::kInt32, "pt / seq int32");
  const int page = (int)kc.size(1), cpr = WDP / 128;
  CUtensorMap m;
  pf25_vt_map(&m, vt, 128);
  pf25::gwin<<<B * cpr, 256, 32768 + 1024, at::cuda::getCurrentCUDAStream()>>>(
      (const uint4*)kc.data_ptr(), (const uint4*)vc.data_ptr(), pt.data_ptr<int>(), (int)pt.size(1), page, seq.data_ptr<int>(), (int)L,
      (int)window - 1, (uint4*)kd.data_ptr(), WDP, cpr, m);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
#endif
"""
_PF25_EXT = {}
_PF25_LOCK = threading.Lock()
PF25_ON = True
PF25_WINDOW_FLAGS = 256   # cross-CTA split flags in the state (NSPL 3: items beyond the grid, <= SMs / 2 of them)
PF25_FLAGS_CU = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DPF25_EPI=1", "-DPF25_S=3", "-DPF25_FRM=1", "-DPF25_EARLY=2"]


def _pf25_ext():
    with _PF25_LOCK:
        if "ext" not in _PF25_EXT:
            name = "pf025_wattn_" + hashlib.sha1((_PF25_CU + _PF25_CPP + " ".join(PF25_FLAGS_CU)).encode()).hexdigest()[:12]
            _PF25_EXT["ext"] = load_inline(name=name, cpp_sources=_PF25_CPP, cuda_sources=_PF25_CU, functions=["pf25_attn", "pf25_gather", "pf25_attn16", "pf25_gather16"],
                                           extra_cuda_cflags=PF25_FLAGS_CU, verbose=False)
    return _PF25_EXT["ext"]


def _pf25_state(dev):
    """Pure data: the self-resetting split flags (zero between calls) and the SM count (the persistent grid)."""
    return {"flags": torch.zeros((PF25_WINDOW_FLAGS,), dtype=torch.int32, device=dev),
            "sms": int(torch.cuda.get_device_properties(dev).multi_processor_count)}


PF36_MAX_KV_SCALE = 512.  # PFT-036b: from this cache scale on the direct-bits frames lose FP32 exactness at near-448 keys (|logit| >= 2^24 log2 units): FA3's exact path (config value only)


def _pf1113_use(cfg):
    """PFT-1113: the sliding layers' window attention runs wattn16 on folded queries for cache scales in (0, PF1113_MAX_KS] (config only)."""
    return PF1113_ON and bool(cfg["window"]) and 0.0 < float(cfg["kv_scale"]) <= PF1113_MAX_KS


def _pf25_use(cfg, data, qkv, state):
    """True on a sliding-window layer with the model's attention geometry (16 q heads, 2 kv heads, head dim 64), contiguous FP8 pools, int32 page
    table / lengths, FP32 scales and a bf16 qkv whose gate rows are 16-byte aligned (shapes and dtypes only: no value of the data decides)."""
    if not PF25_ON or not cfg["window"] or state is None or "pf25" not in state or abs(cfg["kv_scale"]) >= PF36_MAX_KV_SCALE:
        return False
    kc, vc, pt, cs = data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"]
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and kc.dtype == PF_FP8 and vc.dtype == PF_FP8 and kc.is_contiguous() and vc.is_contiguous() and kc.dim() == 4
            and tuple(kc.shape[-2:]) == (2, 64) and tuple(vc.shape[-2:]) == (2, 64) and kc.shape[1] == vc.shape[1]
            and pt.dtype == torch.int32 and pt.dim() == 2 and pt.is_contiguous() and cs.dtype == torch.int32 and cs.is_contiguous()
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32
            and data["k_scale"].numel() == 1 and data["v_scale"].numel() == 1
            and qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1 and qkv.stride(0) % 8 == 0 and qkv.data_ptr() % 16 == 0)


def _pf25_attention(data, q8, gate, cfg, state, w16=False):
    """rmsnorm(window attention) * sigmoid(gate), bf16 [T, 1024], for a sliding layer (after the prologue): the dense-window gather, then the window
    kernel (PDL). NSPL 3 when the items fit in 1.5 x the grid (T 753: 190 items), else NSPL 1 (T 3012 / 16384): a static choice by shape."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    window, dev = cfg["window"], q8.device
    wdp = (length + window - 1 + 135 + 127) // 128 * 128
    kd = torch.empty((batch, wdp, 2, 64), dtype=PF_FP8, device=dev)
    vt = torch.empty((batch, 2, 64, wdp), dtype=PF_FP8, device=dev)
    sms, flags = state["pf25"]["sms"], state["pf25"]["flags"]
    n_items = batch * 2 * ((length + 7) // 8)
    grid = min(sms, n_items)
    nspl = 3 if (2 * (n_items - grid) <= grid and n_items <= flags.numel()) else 1
    part = torch.empty((n_items * 64 * 66 if nspl == 3 else 1,), dtype=torch.float32, device=dev)
    out = torch.empty((tokens, 16 * 64), dtype=torch.bfloat16, device=dev)
    ext = _pf508_ext() if tokens >= 8192 else _pf25_ext()
    if w16:  # PFT-1113: the queries carry the folded scale; the gather writes one guard slot per CTA
        kmx = torch.empty((batch * (wdp // 128),), dtype=torch.int32, device=dev)
        ext.pf25_gather16(data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"], kd, vt, length, window, kmx)
        ext.pf25_attn16(q8.view(tokens, 16, 64), kd, vt, data["cache_seqlens"], data["k_scale"], data["v_scale"], gate, out, part, flags, length,
                        window, nspl, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634, PF_RMS_EPS, sms, 1, 1, kmx)
        return out
    ext.pf25_gather(data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"], kd, vt, length, window)
    ext.pf25_attn(q8.view(tokens, 16, 64), kd, vt, data["cache_seqlens"], data["k_scale"], data["v_scale"], gate, out, part, flags, length, window,
                  nspl, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634, PF_RMS_EPS, sms, 1)
    return out


def _pf25_warm(dev, state):
    """Load both kernels (and set their shared-memory attribute) on tiny synthetic tensors, NSPL 3 and NSPL 1, before any graph capture."""
    ext = _pf25_ext()
    for batch, length, ctx, page in ((1, 64, 100, 1), (2, 40, 3000, 64)):
        tokens = batch * length
        pages = (ctx + length + page - 1) // page + 1
        kc = torch.zeros((batch * pages, page, 2, 64), dtype=PF_FP8, device=dev)
        vc = torch.zeros((batch * pages, page, 2, 64), dtype=PF_FP8, device=dev)
        pt = torch.arange(batch * pages, dtype=torch.int32, device=dev).view(batch, pages)
        cs = torch.full((batch,), ctx + length, dtype=torch.int32, device=dev)
        q8 = torch.zeros((tokens, 16, 64), dtype=PF_FP8, device=dev)
        qkv = torch.zeros((tokens, 2304), dtype=torch.bfloat16, device=dev)
        one = torch.ones((), dtype=torch.float32, device=dev)
        wdp = (length + 2047 + 135 + 127) // 128 * 128
        kd = torch.empty((batch, wdp, 2, 64), dtype=PF_FP8, device=dev)
        vt = torch.empty((batch, 2, 64, wdp), dtype=PF_FP8, device=dev)
        n_items = batch * 2 * ((length + 7) // 8)
        part = torch.empty((n_items * 64 * 66,), dtype=torch.float32, device=dev)
        flags = torch.zeros((max(n_items, 1),), dtype=torch.int32, device=dev)
        out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=dev)
        for nspl in (3, 1):
            ext.pf25_gather(kc, vc, pt, cs, kd, vt, length, 2048)
            ext.pf25_attn(q8, kd, vt, cs, one, one, qkv[:, 1280:], out, part, flags, length, 2048, nspl, 1.0, PF_RMS_EPS, state["pf25"]["sms"], 1)
        kmx = torch.empty((batch * (wdp // 128),), dtype=torch.int32, device=dev)  # PFT-1113: wattn16 and gwin16 in both window modules
        for wext in (ext, _pf508_ext()):
            for nspl in (3, 1):
                wext.pf25_gather16(kc, vc, pt, cs, kd, vt, length, 2048, kmx)
                wext.pf25_attn16(q8, kd, vt, cs, one, one, qkv[:, 1280:], out, part, flags, length, 2048, nspl, 1.0, PF_RMS_EPS, state["pf25"]["sms"], 1, 1, kmx)
    torch.cuda.synchronize()


######################################################################################################################
# SECTION: PF-028 the sliding chain's dense-window gather off the critical path (lab/micro/pf028_src2.py, lab/reports/PF-028)
######################################################################################################################
# pf_v12's sliding chain: qkv GEMM -> prologue (qk-norm, RoPE, q8, the new K / V rows into the pool) -> pf25::gwin (the exact dense window of every request:
# K rows, V^T in the accumulator's slot order; a latency chain of seqlens -> page table -> pool rows -> transposition -> TMA store, ~4.7 us at T 753) -> pf25::wattn.
# Here the gather leaves the critical path: ONE kernel, pf28::pro_k = the gather's CTAs + the prologue's CTAs (8 tokens each). The new K rows are written into the
# dense K buffer by the prologue itself; the new V rows come from the qkv GEMM output (the prologue's own v arithmetic: bitwise the bytes it puts in the pool), so the
# gather needs nothing the prologue produces and runs beside it; the window kernel follows with PDL (it needs the whole kernel, so its Q tile now waits for it too:
# EARLY 2). The dense buffers are byte-identical to pf_v12's (checked bitwise), so every later stage and the output are pf_v12's. Shapes alone choose the path.

_PF28_CPP = 'void pf28_pro(torch::Tensor qkv, torch::Tensor q8, torch::Tensor pos, torch::Tensor cs, torch::Tensor kc, torch::Tensor vc, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, torch::Tensor seq, torch::Tensor pt, torch::Tensor kd, torch::Tensor vt, double eps, int64_t L, int64_t window);\nvoid pf981_gate_edge();\n'
_PF28_CU = '\n#ifndef PF28_LOCAL_CHECK\n#include <stdint.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n#include <cuda_bf16.h>\n#include <cuda_fp8.h>\n#endif\n#ifndef PF28_KERNELS_ONLY\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cudaTypedefs.h>\n#endif\n\n#define DEV __device__ __forceinline__\n\nnamespace p981_v2 {\nconstexpr int NT = 256;        // threads per CTA: a gather CTA = one 128-row chunk (4 rows of K and V per thread), a prologue CTA = TPB tokens\nconstexpr int TPB = 8;         // prologue tokens per CTA (one warp each)\nconstexpr int PAD = 135;       // dense rows past a window that an attention tile can read (zero-filled), as PF-025\'s gather\nconstexpr int GSMEM = 32768 + 1024;  // V staging 16 KB + V^T tile 16 KB + 1 KB alignment slack\nconstexpr int VCOL = 144;      // uint4 column of the V part of a qkv row: (16 q + 2 k heads) x 64 bf16 / 8\n\nDEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nDEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory"); }\nDEV void pdl_wait() { asm volatile("griddepcontrol.wait;\\n" ::: "memory"); }\nDEV void sts128(uint32_t addr, uint4 v) {\n  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n}\nDEV void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\\n"\n               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");\n}\nDEV void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)\n               : "memory");\n}\nDEV void tma_store2d(const CUtensorMap* m, uint32_t src, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\\n" ::"l"(m), "r"(src), "r"(c0), "r"(c1)\n               : "memory");\n}\nDEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory"); }\nDEV void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory"); }\nDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory"); }\n\n// ---- PF-011\'s prologue arithmetic (lab/candidates/pf_v12.py, section PF-011): the same functions, operation for operation\nDEV float bf16r(float f) { return __bfloat162float(__float2bfloat16_rn(f)); }\nDEV void unpack8(const uint4& v, float* x) {\n  x[0] = __uint_as_float(v.x << 16); x[1] = __uint_as_float(v.x & 0xffff0000u);\n  x[2] = __uint_as_float(v.y << 16); x[3] = __uint_as_float(v.y & 0xffff0000u);\n  x[4] = __uint_as_float(v.z << 16); x[5] = __uint_as_float(v.z & 0xffff0000u);\n  x[6] = __uint_as_float(v.w << 16); x[7] = __uint_as_float(v.w & 0xffff0000u);\n}\nDEV uint2 pack_fp8(const float* x) {\n  uint32_t w[2];\n#pragma unroll\n  for (int i = 0; i < 2; ++i) {\n    __nv_fp8x2_storage_t p0 = __nv_cvt_float2_to_fp8x2(make_float2(x[4 * i + 0], x[4 * i + 1]), __NV_SATFINITE, __NV_E4M3);\n    __nv_fp8x2_storage_t p1 = __nv_cvt_float2_to_fp8x2(make_float2(x[4 * i + 2], x[4 * i + 3]), __NV_SATFINITE, __NV_E4M3);\n    w[i] = (uint32_t)p0 | ((uint32_t)p1 << 16);\n  }\n  return make_uint2(w[0], w[1]);\n}\nDEV float rsq(float v) { float r; asm("rsqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }\nDEV float sumsq8(const float* x) {\n  float s0 = __fmul_rn(x[0], x[0]); s0 = fmaf(x[1], x[1], s0);\n  float s1 = __fmul_rn(x[2], x[2]); s1 = fmaf(x[3], x[3], s1);\n  float s2 = __fmul_rn(x[4], x[4]); s2 = fmaf(x[5], x[5], s2);\n  float s3 = __fmul_rn(x[6], x[6]); s3 = fmaf(x[7], x[7], s3);\n  return __fadd_rn(__fadd_rn(s0, s1), __fadd_rn(s2, s3));\n}\nDEV void rope_pair(float xe, float xo, float c, float s, float& oe, float& oo) {\n  oe = fmaf(xe, c, -__fmul_rn(xo, s));\n  oo = fmaf(xo, c, __fmul_rn(xe, s));\n}\n\nstruct GArgs {\n  const uint4* kp;          // K pool (rows of 8 x uint4 = 128 B)\n  const uint4* vp;          // V pool\n  const int* pt;            // page table [B, pt_stride]\n  const int* seq;           // cache_seqlens [B] (cached + L)\n  const uint4* qkv;         // the qkv GEMM output (new V rows at uint4 column VCOL)\n  const float* vsp;         // v_scale\n  uint4* kd;                // dense K [B, WDP, 8 x uint4]\n  long long qstride;        // qkv row stride in uint4\n  int pt_stride, page, L, wl, WDP, cpr, n_g;\n};\nstruct PArgs {\n  const uint4* qkv; long long stride_u4;\n  uint2* q8; const int64_t* pos; const float4* cs;\n  uint2* kc; uint2* vc; const int64_t* loc;\n  const float* ksp; const float* vsp;\n  uint2* kd; const int* seq;\n  float eps;\n  int ntok, L, wl, WDP;\n};\n\n// One 128-row chunk (c0 = chunk x 128) of request b. A row r is cached (r < nc), new (nc <= r < WD) or zero pad. K: cached rows from the pool, zero pad as zeros,\n// NEW rows are the prologue\'s (it writes kd). V: cached rows from the pool, NEW rows from the qkv GEMM output (the prologue\'s v arithmetic), zero pad zeros; then\n// PF-025\'s transposition and the tile\'s TMA store.\nDEV void gather_chunk(const GArgs& g, int id, const CUtensorMap* vtmap) {\n  extern __shared__ __align__(1024) uint8_t g_raw[];\n  uint8_t* gs = g_raw + ((1024 - (su32(g_raw) & 1023)) & 1023);\n  const uint32_t sv = su32(gs), svt = sv + 16384;\n  const int b = id / g.cpr, cb = id - b * g.cpr, c0 = cb * 128;\n  const int sq = g.seq[b], sc = sq - g.L, w0 = max(0, sc - g.wl), nc = sc - w0, WD = sq - w0;\n  if (c0 >= WD + PAD) return;\n  if (c0 + 128 > nc && c0 < WD) pdl_wait();  // new V reads QKV\n  const int tid = threadIdx.x, cc = tid & 7, warp = tid >> 5, lane = tid & 31;\n  const int* ptb = g.pt + (long long)b * g.pt_stride;\n  const float vs = *g.vsp;\n  uint4 kv[4], vv[4];\n#pragma unroll\n  for (int i = 0; i < 4; ++i) {\n    const int r = c0 + (tid >> 3) + 32 * i;\n    kv[i] = make_uint4(0, 0, 0, 0);\n    vv[i] = make_uint4(0, 0, 0, 0);\n    if (r < nc) {\n      const int key = w0 + r;\n      const long long src = (g.page == 1) ? (long long)ptb[key] : (long long)ptb[key / g.page] * g.page + (key % g.page);\n      kv[i] = __ldg(g.kp + src * 8 + cc);\n      vv[i] = __ldg(g.vp + src * 8 + cc);\n    } else if (r < WD) {\n      const long long tok = (long long)b * g.L + (r - nc);\n      const uint4* qv = g.qkv + tok * g.qstride + VCOL + 2 * cc;\n      const uint4 a0 = qv[0], a1 = qv[1];\n      float x[16];\n      unpack8(a0, x);\n      unpack8(a1, x + 8);\n      if (vs != 1.0f) {\n#pragma unroll\n        for (int j = 0; j < 16; ++j) x[j] = bf16r(__fdiv_rn(x[j], vs));\n      }\n      const uint2 lo = pack_fp8(x), hi = pack_fp8(x + 8);\n      vv[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);\n    }\n  }\n#pragma unroll\n  for (int i = 0; i < 4; ++i) {\n    const int rl = (tid >> 3) + 32 * i;\n    const int r = c0 + rl;\n    if (r < nc || r >= WD) g.kd[((long long)b * g.WDP + r) * 8 + cc] = kv[i];\n    sts128(sv + rl * 128 + ((cc ^ (rl & 7)) << 4), vv[i]);\n  }\n  __syncthreads();\n  {\n    const int kg = warp & 3, hh = warp >> 2;\n    const int sm = lane >> 3, sr = lane & 7;\n    const int sn = 2 * sr + ((sm & 1) ^ (sr >> 2));\n    const uint32_t sel0 = ((lane >> 2) < 4) ? 0x6420u : 0x7531u, sel1 = sel0 ^ 0x1111u;\n#pragma unroll\n    for (int dg = 0; dg < 4; ++dg) {\n      uint32_t r0, r1, r2, r3;\n      ldsm4t(sv + (uint32_t)(32 * kg + lane) * 128u + ((uint32_t)((4 * hh + dg) ^ (lane & 7)) << 4), r0, r1, r2, r3);\n      const int row = 64 * hh + 16 * dg + sn, chunk = 2 * kg + (sm >> 1);\n      stsm4(svt + (uint32_t)row * 128u + ((uint32_t)(chunk ^ (row & 7)) << 4), __byte_perm(r0, r1, sel0), __byte_perm(r0, r1, sel1),\n            __byte_perm(r2, r3, sel0), __byte_perm(r2, r3, sel1));\n    }\n  }\n  fence_async_smem();\n  __syncthreads();\n  if (tid == 0) {\n    tma_store2d(vtmap, svt, c0, b * 128);\n    bulk_commit();\n    bulk_wait_read0();\n  }\n}\n\n// PF-011\'s prologue for one token (warp), RoPE on: lane l = row group rg = l / 8 (4 rows per step) x chunk ch = l % 8 (8 columns of the 64-wide row).\n// Added: the K rows (rg 0 / 1 of step 4) are also written to the dense K buffer at the token\'s dense row (nc_b + i).\nDEV void prologue_warp(const PArgs& p, long long t, int lane) {\n  const int rg = lane >> 3, ch = lane & 7;\n  const uint4* src = p.qkv + t * p.stride_u4;\n  float cosv[4], sinv[4];\n  {\n    const int64_t ps = p.pos[t];\n    const float4 c = p.cs[ps * 16 + ch];\n    const float4 sn = p.cs[ps * 16 + 8 + ch];\n    cosv[0] = c.x; cosv[1] = c.y; cosv[2] = c.z; cosv[3] = c.w;\n    sinv[0] = sn.x; sinv[1] = sn.y; sinv[2] = sn.z; sinv[3] = sn.w;\n  }\n  const float ks = *p.ksp, vs = *p.vsp;\n  const int64_t slot = p.loc[t];\n  const int b = (int)(t / p.L);\n  const int ti = (int)(t - (long long)b * p.L);\n  const long long drow = (long long)b * p.WDP + min(p.seq[b] - p.L, p.wl) + ti;\n  asm volatile("" :: "f"(cosv[0]), "f"(cosv[1]), "f"(cosv[2]), "f"(cosv[3]),\n      "f"(sinv[0]), "f"(sinv[1]), "f"(sinv[2]), "f"(sinv[3]), "f"(ks), "f"(vs), "l"(slot), "l"(drow) : "memory");\n  pdl_wait();  // every QKV-dependent load remains below the completion wait\n  uint4 raw[5];\n#pragma unroll\n  for (int s = 0; s < 5; ++s) raw[s] = src[(4 * s + rg) * 8 + ch];\n#pragma unroll\n  for (int s = 0; s < 5; ++s) {\n    float x[8];\n    unpack8(raw[s], x);\n    float ss = sumsq8(x);\n    ss += __shfl_xor_sync(0xffffffffu, ss, 4);\n    ss += __shfl_xor_sync(0xffffffffu, ss, 2);\n    ss += __shfl_xor_sync(0xffffffffu, ss, 1);\n    const float rstd = rsq(fmaf(ss, 0.015625f, p.eps));\n    float xn[8];\n#pragma unroll\n    for (int i = 0; i < 8; ++i) xn[i] = bf16r(__fmul_rn(x[i], rstd));\n    float out[8];\n#pragma unroll\n    for (int j = 0; j < 4; ++j) {\n      float oe, oo;\n      rope_pair(xn[2 * j], xn[2 * j + 1], cosv[j], sinv[j], oe, oo);\n      out[2 * j] = bf16r(oe);\n      out[2 * j + 1] = bf16r(oo);\n    }\n    if (s < 4) {\n      p.q8[t * 128 + (4 * s + rg) * 8 + ch] = pack_fp8(out);\n    } else {\n      const bool is_v = rg >= 2;\n      if (is_v) {\n#pragma unroll\n        for (int i = 0; i < 8; ++i) out[i] = x[i];  // v: the projection\'s own bf16 value\n      }\n      const float sc = is_v ? vs : ks;\n      if (sc != 1.0f) {\n#pragma unroll\n        for (int i = 0; i < 8; ++i) out[i] = bf16r(__fdiv_rn(out[i], sc));\n      }\n      const uint2 pk = pack_fp8(out);\n      (is_v ? p.vc : p.kc)[slot * 16 + (rg & 1) * 8 + ch] = pk;\n      if (!is_v) p.kd[drow * 16 + (rg & 1) * 8 + ch] = pk;\n    }\n  }\n}\n\n__global__ void __launch_bounds__(NT, 4) pro_k(const PArgs p, const GArgs g, const __grid_constant__ CUtensorMap vtmap) {\n  pdl_trigger();  // the attention kernel may launch now (its threads wait for this grid in griddepcontrol.wait)\n  if ((int)blockIdx.x < g.n_g) {\n    gather_chunk(g, (int)blockIdx.x, &vtmap);\n    return;\n  }\n  const long long t = (long long)((int)blockIdx.x - g.n_g) * TPB + (threadIdx.x >> 5);\n  if (t >= p.ntok) return;\n  prologue_warp(p, t, threadIdx.x & 31);\n}\n}  // namespace p981_v2\n\n\n#ifndef PF28_KERNELS_ONLY\nstatic PFN_cuTensorMapEncodeTiled_v12000 pf28_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    void* ptr = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q));\n    TORCH_CHECK(ptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);\n  }\n  return fn;\n}\n// V^T [B, 2, 64, WDP] as a 2D byte tensor {WDP, B x 128}: the store box is one 128-slot chunk of one request (128 rows = 2 heads x 64 dims), 128B swizzle\nstatic void pf28_vt_map(CUtensorMap* m, const torch::Tensor& vt) {\n  const int64_t WDP = vt.size(3);\n  const cuuint64_t dims[2] = {(cuuint64_t)WDP, (cuuint64_t)(vt.size(0) * vt.size(1) * 64)};\n  const cuuint64_t strides[1] = {(cuuint64_t)WDP};\n  const cuuint32_t box[2] = {128, 128};\n  const cuuint32_t estr[2] = {1, 1};\n  CUresult r = pf28_encode()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, vt.data_ptr(), dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE,\n                             CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);\n}\nstatic void pf28_gargs(p981_v2::GArgs& g, const torch::Tensor& kc, const torch::Tensor& vc, const torch::Tensor& pt, const torch::Tensor& seq,\n                       const torch::Tensor& qkv, const torch::Tensor& vs, const torch::Tensor& kd, const torch::Tensor& vt, int64_t L, int64_t window) {\n  const int B = (int)seq.size(0);\n  const int WDP = (int)kd.size(1);\n  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.size(-2) == 2 && kc.size(-1) == 64 && kc.size(1) == vc.size(1), "pools [pages, page, 2, 64]");\n  TORCH_CHECK(kd.dim() == 4 && kd.size(0) == B && kd.size(2) == 2 && kd.size(3) == 64 && kd.is_contiguous() && WDP % 128 == 0, "kd [B, WDP, 2, 64]");\n  TORCH_CHECK(vt.dim() == 4 && vt.size(0) == B && vt.size(1) == 2 && vt.size(2) == 64 && vt.size(3) == WDP && vt.is_contiguous(), "vt [B, 2, 64, WDP]");\n  TORCH_CHECK(WDP >= L + window - 1 + p981_v2::PAD, "WDP");\n  TORCH_CHECK(pt.dtype() == torch::kInt32 && pt.is_contiguous() && pt.dim() == 2 && seq.dtype() == torch::kInt32 && pt.size(0) == B, "pt / seq int32");\n  TORCH_CHECK(vs.dtype() == torch::kFloat32 && vs.numel() == 1, "v_scale");\n  g.kp = (const uint4*)kc.data_ptr();\n  g.vp = (const uint4*)vc.data_ptr();\n  g.pt = pt.data_ptr<int>();\n  g.seq = seq.data_ptr<int>();\n  g.qkv = (const uint4*)qkv.data_ptr();\n  g.vsp = vs.data_ptr<float>();\n  g.kd = (uint4*)kd.data_ptr();\n  g.qstride = qkv.stride(0) / 8;\n  g.pt_stride = (int)pt.size(1);\n  g.page = (int)kc.size(1);\n  g.L = (int)L;\n  g.wl = (int)window - 1;\n  g.WDP = WDP;\n  g.cpr = WDP / 128;\n  g.n_g = B * g.cpr;\n}\n\n\n// Capture-only metadata. No graph handles or pointers survive a call.\nstatic bool pf981_tail(cudaGraph_t& graph, cudaGraphNode_t& node) {\n  cudaStreamCaptureStatus status;\n  unsigned long long id = 0;\n  const cudaGraphNode_t* tail = nullptr;\n  size_t n = 0;\n#if CUDART_VERSION >= 13000\n  C10_CUDA_CHECK(cudaStreamGetCaptureInfo(at::cuda::getCurrentCUDAStream(), &status, &id, &graph, &tail, nullptr, &n));\n#else\n  C10_CUDA_CHECK(cudaStreamGetCaptureInfo_v3(at::cuda::getCurrentCUDAStream(), &status, &id, &graph, &tail, nullptr, &n));\n#endif\n  if (status != cudaStreamCaptureStatusActive) return false;\n  TORCH_CHECK(n == 1, "PFT981 capture tail must be one kernel");\n  node = tail[0];\n  return true;\n}\nstatic cudaGraphNode_t pf981_parent(cudaGraphNode_t node, cudaGraphEdgeData& edge) {\n  size_t n = 0;\n#if CUDART_VERSION >= 13000\n  C10_CUDA_CHECK(cudaGraphNodeGetDependencies(node, nullptr, nullptr, &n));\n#else\n  C10_CUDA_CHECK(cudaGraphNodeGetDependencies_v2(node, nullptr, nullptr, &n));\n#endif\n  TORCH_CHECK(n == 1, "PFT981 expected one direct producer");\n  cudaGraphNode_t parent;\n#if CUDART_VERSION >= 13000\n  C10_CUDA_CHECK(cudaGraphNodeGetDependencies(node, &parent, &edge, &n));\n#else\n  C10_CUDA_CHECK(cudaGraphNodeGetDependencies_v2(node, &parent, &edge, &n));\n#endif\n  cudaGraphNodeType type;\n  C10_CUDA_CHECK(cudaGraphNodeGetType(parent, &type));\n  TORCH_CHECK(type == cudaGraphNodeTypeKernel, "PFT981 producer is a kernel");\n  return parent;\n}\nstatic void pf981_release() {\n  cudaGraph_t graph = nullptr;\n  cudaGraphNode_t pro;\n  if (!pf981_tail(graph, pro)) return;\n  cudaGraphEdgeData edge{};\n  cudaGraphNode_t qkv = pf981_parent(pro, edge);\n  TORCH_CHECK(edge.type == cudaGraphDependencyTypeProgrammatic && edge.from_port == 1,\n              "PFT981 expected pro programmatic edge");\n  auto early = edge;\n  early.from_port = 2;\n#if CUDART_VERSION >= 13000\n  C10_CUDA_CHECK(cudaGraphRemoveDependencies(graph, &qkv, &pro, &edge, 1));\n  C10_CUDA_CHECK(cudaGraphAddDependencies(graph, &qkv, &pro, &early, 1));\n#else\n  C10_CUDA_CHECK(cudaGraphRemoveDependencies_v2(graph, &qkv, &pro, &edge, 1));\n  C10_CUDA_CHECK(cudaGraphAddDependencies_v2(graph, &qkv, &pro, &early, 1));\n#endif\n}\nvoid pf981_gate_edge() {\n  cudaGraph_t graph = nullptr;\n  cudaGraphNode_t attention;\n  if (!pf981_tail(graph, attention)) return;\n  cudaGraphEdgeData edge{};\n  cudaGraphNode_t pro = pf981_parent(attention, edge);\n  TORCH_CHECK(edge.type == cudaGraphDependencyTypeProgrammatic && edge.from_port == 1,\n              "PFT981 expected attention programmatic edge");\n  cudaGraphNode_t qkv = pf981_parent(pro, edge);\n  TORCH_CHECK(edge.type == cudaGraphDependencyTypeProgrammatic && edge.from_port == 2,\n              "PFT981 expected early QKV edge");\n  // The gate TMA precedes attention\'s pro_k completion wait. Protect it with\n  // an explicit full QKV edge; launch release does not publish QKV data.\n  cudaGraphEdgeData full{};\n#if CUDART_VERSION >= 13000\n  C10_CUDA_CHECK(cudaGraphAddDependencies(graph, &qkv, &attention, &full, 1));\n#else\n  C10_CUDA_CHECK(cudaGraphAddDependencies_v2(graph, &qkv, &attention, &full, 1));\n#endif\n}\n\nvoid pf28_pro(torch::Tensor qkv, torch::Tensor q8, torch::Tensor pos, torch::Tensor cs, torch::Tensor kc, torch::Tensor vc, torch::Tensor loc,\n              torch::Tensor ks, torch::Tensor vs, torch::Tensor seq, torch::Tensor pt, torch::Tensor kd, torch::Tensor vt, double eps, int64_t L,\n              int64_t window) {\n  const int ntok = (int)qkv.size(0);\n  TORCH_CHECK(qkv.dim() == 2 && qkv.size(1) == 2304 && qkv.stride(1) == 1 && qkv.stride(0) % 8 == 0 && ((uintptr_t)qkv.data_ptr() & 15) == 0 &&\n              qkv.dtype() == torch::kBFloat16, "qkv bf16 [T, 2304], 16-byte aligned rows");\n  TORCH_CHECK(q8.is_contiguous() && q8.numel() == (int64_t)ntok * 1024 && q8.element_size() == 1, "q8 [T, 1024]");\n  TORCH_CHECK(pos.dtype() == torch::kInt64 && loc.dtype() == torch::kInt64 && pos.numel() == ntok && loc.numel() == ntok &&\n              pos.is_contiguous() && loc.is_contiguous(), "positions / cache_loc int64 [T]");\n  TORCH_CHECK(ks.dtype() == torch::kFloat32 && ks.numel() == 1, "k_scale");\n  TORCH_CHECK(cs.dtype() == torch::kFloat32 && cs.dim() == 2 && cs.size(1) == 64 && cs.is_contiguous(), "cos_sin [N, 64] fp32");\n  TORCH_CHECK(L > 0 && ntok % L == 0 && ntok / L == seq.size(0), "equal blocks: T = B x L");\n  p981_v2::GArgs g;\n  pf28_gargs(g, kc, vc, pt, seq, qkv, vs, kd, vt, L, window);\n  p981_v2::PArgs p;\n  p.qkv = (const uint4*)qkv.data_ptr();\n  p.stride_u4 = qkv.stride(0) / 8;\n  p.q8 = (uint2*)q8.data_ptr();\n  p.pos = pos.data_ptr<int64_t>();\n  p.cs = (const float4*)cs.data_ptr();\n  p.kc = (uint2*)kc.data_ptr();\n  p.vc = (uint2*)vc.data_ptr();\n  p.loc = loc.data_ptr<int64_t>();\n  p.ksp = ks.data_ptr<float>();\n  p.vsp = vs.data_ptr<float>();\n  p.kd = (uint2*)kd.data_ptr();\n  p.seq = seq.data_ptr<int>();\n  p.eps = (float)eps;\n  p.ntok = ntok;\n  p.L = (int)L;\n  p.wl = (int)window - 1;\n  p.WDP = g.WDP;\n  CUtensorMap m;\n  pf28_vt_map(&m, vt);\n  const int n_p = (ntok + p981_v2::TPB - 1) / p981_v2::TPB;\n  const dim3 grid(g.n_g + n_p), block(p981_v2::NT);\n  cudaStreamCaptureStatus status;\n  C10_CUDA_CHECK(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(), &status));\n  if (status == cudaStreamCaptureStatusActive) {\n    cudaLaunchConfig_t cfg{};\n    cfg.gridDim = grid;\n    cfg.blockDim = block;\n    cfg.dynamicSmemBytes = p981_v2::GSMEM;\n    cfg.stream = at::cuda::getCurrentCUDAStream();\n    cudaLaunchAttribute attr{};\n    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;\n    attr.val.programmaticStreamSerializationAllowed = 1;\n    cfg.attrs = &attr;\n    cfg.numAttrs = 1;\n    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, p981_v2::pro_k, p, g, m));\n    pf981_release();\n  } else {\n  p981_v2::pro_k<<<grid, block, p981_v2::GSMEM, at::cuda::getCurrentCUDAStream()>>>(p, g, m);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n  }\n}\n\n#endif\n'
_PF28_EXT = {}
_PF28_LOCK = threading.Lock()
PF28_ON = True       # False: pf_v12's chain (prologue, gwin, wattn)
PF28_MAX_T = 4096    # tokens: the fused chain up to here (the prologue's small-block regime), pf_v12's chain above
PF28_FLAGS_CU = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]


def _pf28_ext():
    with _PF28_LOCK:
        if "ext" not in _PF28_EXT:
            name = "pf028_fuse_" + hashlib.sha1((_PF28_CU + _PF28_CPP + " ".join(PF28_FLAGS_CU)).encode()).hexdigest()[:12]
            _PF28_EXT["ext"] = load_inline(name=name, cpp_sources=_PF28_CPP, cuda_sources=_PF28_CU, functions=["pf28_pro", "pf981_gate_edge"],
                                           extra_cuda_cflags=PF28_FLAGS_CU, verbose=False)
    return _PF28_EXT["ext"]


def _pf28_use(cfg, data, state):
    """True on a sliding layer with the model's geometry at T <= PF28_MAX_T whose inputs the fused kernel takes: int64 positions / cache rows, int32 page table /
    lengths, FP32 scales, contiguous FP8 pools (shapes and dtypes only: no value of the data decides)."""
    if not PF28_ON or not cfg["window"] or not cfg["rope_theta"] or state is None or "pf25" not in state or cfg["tokens"] > PF28_MAX_T or abs(cfg["kv_scale"]) >= PF36_MAX_KV_SCALE:
        return False
    kc, vc, pt, cs = data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"]
    pos, loc = data["positions"], data["cache_loc"]
    return (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64 and cs.numel() == cfg["batch"]
            and cfg["tokens"] == cfg["batch"] * cfg["q_len"]
            and pos.dtype == torch.int64 and loc.dtype == torch.int64 and pos.is_contiguous() and loc.is_contiguous()
            and pos.numel() == cfg["tokens"] and loc.numel() == cfg["tokens"]
            and kc.dtype == PF_FP8 and vc.dtype == PF_FP8 and kc.is_contiguous() and vc.is_contiguous() and kc.dim() == 4
            and tuple(kc.shape[-2:]) == (2, 64) and tuple(vc.shape[-2:]) == (2, 64) and kc.shape[1] == vc.shape[1]
            and pt.dtype == torch.int32 and pt.dim() == 2 and pt.is_contiguous() and cs.dtype == torch.int32 and cs.is_contiguous()
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32
            and data["k_scale"].numel() == 1 and data["v_scale"].numel() == 1)


def _pf28_ok(qkv, data, cfg, state):
    """The fused prologue needs pf_v12's CUDA prologue and window kernel conditions on the qkv GEMM output."""
    return _pf11_ok(qkv, data, cfg) and _pf25_use(cfg, data, qkv, state) and qkv.shape[1] == 2304


def _pf28_attention(data, qkv, cfg, state):
    """rmsnorm(window attention) * sigmoid(gate), bf16 [T, 1024], for a sliding layer: ONE kernel (prologue + the gather), then the window kernel (PDL)."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    window, dev = cfg["window"], qkv.device
    wdp = (length + window - 1 + 135 + 127) // 128 * 128
    kd = torch.empty((batch, wdp, 2, 64), dtype=PF_FP8, device=dev)
    vt = torch.empty((batch, 2, 64, wdp), dtype=PF_FP8, device=dev)
    gate = qkv[:, 1280:]
    q8 = torch.empty((tokens, 1024), dtype=PF_FP8, device=dev)
    w16 = _pf1113_use(cfg)  # PFT-1113: wattn16 on folded queries
    qfold = 8.0 * cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634 if w16 else 0.0
    kmx = torch.empty((batch * (wdp // 128),), dtype=torch.int32, device=dev)  # one guard slot per gather CTA, written every call
    _pf28_ext().pf28_pro(qkv, q8, data["positions"], _pf_cos_sin(cfg["rope_theta"], 64, dev), data["k_cache"], data["v_cache"], data["cache_loc"],
                         data["k_scale"], data["v_scale"], data["cache_seqlens"], data["page_table"], kd, vt, PF_RMS_EPS, length, window, qfold, kmx)
    sms, flags = state["pf25"]["sms"], state["pf25"]["flags"]
    n_items = batch * 2 * ((length + 7) // 8)
    grid = min(sms, n_items)
    nspl = 3 if (2 * (n_items - grid) <= grid and n_items <= flags.numel()) else 1
    part = torch.empty((n_items * 64 * 66 if nspl == 3 else 1,), dtype=torch.float32, device=dev)
    out = torch.empty((tokens, 16 * 64), dtype=torch.bfloat16, device=dev)
    ext = _pf508_ext() if tokens >= 8192 else _pf25_ext()
    if w16:
        ext.pf25_attn16(q8.view(tokens, 16, 64), kd, vt, data["cache_seqlens"], data["k_scale"], data["v_scale"], gate, out, part, flags, length, window,
                        nspl, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634, PF_RMS_EPS, sms, 1, 1, kmx)
    else:
        ext.pf25_attn(q8.view(tokens, 16, 64), kd, vt, data["cache_seqlens"], data["k_scale"], data["v_scale"], gate, out, part, flags, length, window,
                      nspl, cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634, PF_RMS_EPS, sms, 1)
    _pf28_ext().pf981_gate_edge()
    return out


def _pf28_warm(dev):
    """Load the fused kernel (and set nothing else: its dynamic shared memory is below the default limit) on tiny synthetic tensors before any graph capture."""
    ext = _pf28_ext()
    cs = _pf_cos_sin(PF_ROPE_THETA, 64, dev)
    for batch, length, ctx, page in ((1, 64, 100, 1), (2, 40, 3000, 64)):
        tokens = batch * length
        pages = (ctx + length + page - 1) // page + 1
        kc = torch.zeros((batch * pages, page, 2, 64), dtype=PF_FP8, device=dev)
        vc = torch.zeros((batch * pages, page, 2, 64), dtype=PF_FP8, device=dev)
        pt = torch.arange(batch * pages, dtype=torch.int32, device=dev).view(batch, pages)
        seq = torch.full((batch,), ctx + length, dtype=torch.int32, device=dev)
        qkv = torch.zeros((tokens, 2304), dtype=torch.bfloat16, device=dev)
        q8 = torch.zeros((tokens, 1024), dtype=torch.uint8, device=dev).view(PF_FP8)
        pos = (seq.long()[:, None] - length + torch.arange(length, device=dev)).reshape(-1).contiguous()
        loc = torch.arange(tokens, dtype=torch.int64, device=dev)
        one = torch.ones((), dtype=torch.float32, device=dev)
        wdp = (length + 2047 + 135 + 127) // 128 * 128
        kd = torch.empty((batch, wdp, 2, 64), dtype=PF_FP8, device=dev)
        vt = torch.empty((batch, 2, 64, wdp), dtype=PF_FP8, device=dev)
        kmx = torch.empty((batch * (wdp // 128),), dtype=torch.int32, device=dev)
        ext.pf28_pro(qkv, q8, pos, cs, kc, vc, loc, one, one, seq, pt, kd, vt, PF_RMS_EPS, length, 2048, 0.0, kmx)
    torch.cuda.synchronize()


######################################################################################################################
# SECTION: PF-029 persistent FP8 attention for FULL-attention layers (lab/micro/pf027_fattn.py, lab/reports/PF-027 and PF-029)
######################################################################################################################
# PF-025's window kernel with the window OFF: on a full layer the same persistent kernel (1 CTA / SM, 512 threads: a producer warpgroup + 3 consumer warpgroups, each
# consumer warpgroup running its own work items; item = (request, KV head, 8 positions x 8 q heads = 64 rows) over keys [0, cached + position], 128-key tiles) replaces
# pf_v12's chain of PF-015's dense gather + FA3 + SGLang's rms_norm_gate. After the prologue (which wrote the new K / V rows into the pool):
#   pf27::gwin    the dense copy of every request's K rows -> kd [B, WDP, 2, 64] and V rows -> V^T [B, 2, 64, WDP] in the QK accumulator's 16-key slot order (TMA store),
#                 rows [seq, seq + 135) zero (the tile overread); PDL trigger at its start.
#   pf27::fattnA  FA3's ORDER A body (QK(j) + PV(j-1), softmax(j) beside PV(j-1)), FP32 FADD row sums, FP32 O accumulation (wgmma); P = e4m3 against the TILE's own row
#                 max (clamped to >= running max - 24; O and l rescaled by the same 2^(f_old - f_new)); epilogue: O x v_scale x rcp.approx(l), per-head RMSNorm in FP32
#                 (eps 1e-5), x sigmoid(gate) (gate tile TMA-loaded beside Q), bf16 [T, 1024] -> the o GEMM. Schedules (a runtime argument; both deterministic):
#                   sched 1 STREAM-K: warpgroup slot s of N takes the equal contiguous range [s W / N, (s + 1) W / N) of the global tile sequence (items in (request, KV head,
#                     8-position group) order); an item cut between slots is merged in FP32 by the slot holding its last tile, in a fixed slot order (partials through L2
#                     + release / acquire flags, self-resetting: the owner clears them, so every call starts from zero flags);
#                   sched 0 SNAKE: whole items, longest first, dealt to the slots 0..N-1, N-1..0, ... (items of few tiles, ctx 0).
# Precision: Q e4m3 (the prologue's FP8 queries, the 5.473 factor in the softmax scale as FA3), K / V e4m3 as cached (k_scale in the exp2 scale, v_scale in the epilogue),
# P e4m3 for PV against each tile's own row max, FP32 wgmma accumulation / row sums / rescales / merges, exps on the MUFU (no polynomial emulation), reciprocals
# rcp.approx.ftz.f32. Every key of the context is attended (causal inside the block). Shapes alone choose the path (_pf29_plan); nothing derived from the data survives the call.

_PF29_CPP = 'void pf27_attn(torch::Tensor q8, torch::Tensor kd, torch::Tensor vt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor gate, torch::Tensor out, torch::Tensor part, torch::Tensor flags, int64_t L, int64_t kind, int64_t npoly, int64_t sched, double sl2, double eps, int64_t grid, int64_t pdl, torch::Tensor kmaxw);\nvoid pf27_gather(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor kd, torch::Tensor vt, int64_t L, torch::Tensor kmaxw);\n'
_PF29_CU = '\n#ifndef PF27_LOCAL_CHECK\n#include <stdint.h>\n#include <math.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n#endif\n#ifndef PF27_KERNELS_ONLY\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cudaTypedefs.h>\n#endif\n\n#define DEV __device__ __forceinline__\n#define PF34_DESCA 1\n#define PF34_DESC 1\n#define PF34_RING 1\n#define PF34_RSQK 1\n\n#ifndef PF34_DESC\n#define PF34_DESC 0\n#endif\n#ifndef PF34_RING\n#define PF34_RING 0\n#endif\n#ifndef PF34_RSQK\n#define PF34_RSQK 0\n#endif\n#ifndef PF34_ORD\n#define PF34_ORD 0\n#endif\n#ifndef PF34_DESCA\n#define PF34_DESCA 0\n#endif\n#ifndef PF34_RINGA\n#define PF34_RINGA 0\n#endif\n#ifndef PF34_RSQKA\n#define PF34_RSQKA 0\n#endif\n#define FULLM 0xffffffffu\n\nnamespace pf27 {\nconstexpr int BN = 128;     // keys per tile\nconstexpr int KT = 8192;    // K tile [128 keys][64 B] (64B swizzle)\n#define PF27_DB 13\n#define PF27_TC (PF27_DB == 5 || PF27_DB == 7 || PF27_DB == 8 || PF27_DB == 9 || PF27_DB >= 10)\n#define PF27_LAG (PF27_DB == 8 || PF27_DB >= 10)\n#define PF27_DEF (PF27_DB == 11 || PF27_DB >= 13)\n#define PF27_LIGHT (PF27_DB == 12 || PF27_DB >= 13)\n#define PF27_TCD (PF27_DB >= 14)\n#define PF27_OFF 6.000f\n#define PF27_CTI 104\n#define PF36_VX 1024.f\n#define PF36_PASSES 4\n#define PF27_OFF0 (PF27_OFF - ((PF27_DB >= 15) ? 1.f : 0.f))\n#define DBC 6.947500000f\nconstexpr int VT = 8192;\nconstexpr int VTS = 9216;    // V^T tile [64 dims][128 key slots] (128B swizzle; the 16-key slot order of the QK accumulator)\nconstexpr int QT = 4096;    // Q tile [64 rows = 8 positions x 8 q heads][64 B] (64B swizzle)\nconstexpr int GT = 8192;    // gate tile [64 rows][64 bf16 = 128 B] (128B swizzle), loaded with the unit\'s Q tile\nconstexpr int PW = 66;      // split partial row: O[64], f, l (FP32)\nconstexpr int PAD = 135;    // rows past a request\'s keys that a tile can read (zero-filled by the gather)\nconstexpr int SA = 3;       // fattnA: ring stages per consumer warpgroup (PF-025)\nconstexpr int SP = 5;       // fattnP: ring stages per consumer warpgroup (QK runs two tiles ahead)\nconstexpr float FRAME_C = 24.f;  // a tile\'s P frame never sits more than 24 (log2 units) below the running max (|rescale| <= 2^24)\n\nstruct FArgs {\n  uint16_t* out;              // bf16 [T, Hq * 64]\n  float* part;                // stream-K partials: [slots][64][PW]\n  unsigned* flags;            // stream-K flags: [slots], 0 between calls (self-resetting)\n  const int* seq;             // cache_seqlens [B] (cached + L)\n  const float* ks;\n  const float* vs;\n  int B, L, Hkv, WDP, n_grp, n_items, sched;\n  float sl2;                  // softmax scale x log2(e) (k_scale applied in-kernel)\n  float eps;                  // the norm-gate\'s RMSNorm eps\n  const int* kmax;            // PFT-1058 v5: the gathered keys\' max e4m3 magnitude byte (0 below 0x60), zeroed by the prologue each call\n};\nstruct Maps { CUtensorMap k, vt, q, g; };\nstruct Unit { int k, b, h, i0, pmin, ta, tb, role, sfirst; };  // role 0: whole item; 1: partial writer; 2: owner (merges slots sfirst .. slot - 1)\n\nDEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nDEV void mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(bar), "r"(cnt) : "memory"); }\nDEV void mbar_wait(uint32_t bar, uint32_t ph) {\n  uint32_t ok = 0;\n  while (!ok) {\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n                 : "=r"(ok) : "r"(bar), "r"(ph) : "memory");\n  }\n}\nDEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(bar) : "memory"); }\nDEV void mbar_arrive_if(uint32_t bar, uint32_t pr) {  // predicated arrive (no branch in the caller\'s code)\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.u32 p, %1, 0;\\n @p mbarrier.arrive.shared::cta.b64 _, [%0];\\n}\\n" ::"r"(bar), "r"(pr) : "memory");\n}\nDEV void mbar_expect_tx(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"(tx) : "memory");\n}\nDEV void tma3d(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, int c2) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\\n"\n               ::"r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");\n}\nDEV void tma2d(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\\n"\n               ::"r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");\n}\nDEV void tma_store2d(const CUtensorMap* m, uint32_t src, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\\n" ::"l"(m), "r"(src), "r"(c0), "r"(c1)\n               : "memory");\n}\nDEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory"); }\nDEV void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory"); }\nDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory"); }\nDEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\nDEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N) : "memory"); }\nDEV void pdl_wait() { asm volatile("griddepcontrol.wait;\\n" ::: "memory"); }\nDEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory"); }\nDEV uint64_t desc64(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62); }\nDEV uint64_t desc128(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62); }\nDEV void sts128(uint32_t addr, uint4 v) {\n  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n}\nDEV uint32_t lds32(uint32_t addr) {\n  uint32_t v;\n  asm volatile("ld.shared.b32 %0, [%1];\\n" : "=r"(v) : "r"(addr) : "memory");\n  return v;\n}\nDEV void sts32(uint32_t addr, uint32_t v) { asm volatile("st.shared.b32 [%0], %1;\\n" ::"r"(addr), "r"(v) : "memory"); }\n// 4 floats -> 4 e4m3 bytes (x0 lowest), round to nearest even, saturating\nDEV uint32_t pk4db(float x0, float x1, float x2, float x3) {\n  uint32_t a, b, r;\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a) : "f"(x0), "f"(x1));\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b) : "f"(x2), "f"(x3));\n  asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(r) : "r"(a), "r"(b));\n  return r;\n}\nDEV uint32_t pk4(float x0, float x1, float x2, float x3) {\n#if PF27_DB\n  return pk4db(x0, x1, x2, x3);\n#endif\n  uint32_t r;\n  asm volatile("{\\n .reg .b16 lo, hi;\\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\\n"\n               " mov.b32 %0, {lo, hi};\\n}\\n"\n               : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));\n  return r;\n}\nDEV void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\\n"\n               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");\n}\nDEV void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)\n               : "memory");\n}\nDEV float ex2a(float x) {\n  float y;\n  asm("ex2.approx.ftz.f32 %0, %1;\\n" : "=f"(y) : "f"(x));\n  return y;\n}\nDEV float rsqa(float x) {\n  float y;\n  asm("rsqrt.approx.f32 %0, %1;\\n" : "=f"(y) : "f"(x));\n  return y;\n}\nDEV float rcpa(float x) {\n  float y;\n  asm("rcp.approx.ftz.f32 %0, %1;\\n" : "=f"(y) : "f"(x));\n  return y;\n}\n// 2^x on the FMA pipe, FP32-accurate: x clamped at -127 (masked -inf -> +0.0 exactly; x < -126 -> 0 or a value < 2^-126, ftz-equivalent), Cody-Waite\n// split with the 1.5 x 2^23 magic add (round to nearest, exact for |x| < 2^22), f = x - round(x) in [-1/2, 1/2] exact, p(f) = degree-6 minimax of 2^f\n// with p(0) = 1 exactly, Horner in FP32 FMAs, 2^round(x) applied to the exponent field (exact). CPU emulation: max 0.93 ulp, mean 0.26 ulp.\nDEV float ex2_emu(float x) {\n  x = fmaxf(x, -127.f);\n  const float t = __fadd_rn(x, 12582912.f);\n  const float r = __fadd_rn(t, -12582912.f);\n  const float f = __fadd_rn(x, -r);\n  float p = fmaf(f, 1.534581242594868e-04f, 1.3399930903688073e-03f);\n  p = fmaf(p, f, 9.618489071726799e-03f);\n  p = fmaf(p, f, 5.550328642129898e-02f);\n  p = fmaf(p, f, 2.4022646248340607e-01f);\n  p = fmaf(p, f, 6.931471824645996e-01f);\n  p = fmaf(p, f, 1.0f);\n  return __uint_as_float(__float_as_uint(p) + (__float_as_uint(t) << 23));\n}\n__host__ __device__ constexpr bool is_poly(int np, int i) { return np > 0 && ((i + 1) * np) / 64 != (i * np) / 64; }\nDEV uint32_t bf2(float lo, float hi) {  // two floats -> bf16x2 (round to nearest even), lo in the low half\n  uint32_t r;\n  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\\n" : "=r"(r) : "f"(lo), "f"(hi));\n  return r;\n}\nDEV void stg_u32(void* p, uint32_t v) { asm volatile("st.global.u32 [%0], %1;\\n" ::"l"(p), "r"(v) : "memory"); }\nDEV float2 ldcg_f2(const float* p) {\n  float2 v;\n  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\\n" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");\n  return v;\n}\nDEV float ldcg_f(const float* p) {\n  float v;\n  asm volatile("ld.global.cg.f32 %0, [%1];\\n" : "=f"(v) : "l"(p) : "memory");\n  return v;\n}\nDEV void stcg_f2(float* p, float x, float y) { asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};\\n" ::"l"(p), "f"(x), "f"(y) : "memory"); }\nDEV void stcg_f(float* p, float x) { asm volatile("st.global.cg.f32 [%0], %1;\\n" ::"l"(p), "f"(x) : "memory"); }\nDEV unsigned ld_acquire(const unsigned* p) {\n  unsigned v;\n  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\nDEV void red_release_add(unsigned* p, unsigned v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;\\n" ::"l"(p), "r"(v) : "memory"); }\nDEV void st_relaxed(unsigned* p, unsigned v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\\n" ::"l"(p), "r"(v) : "memory"); }\nDEV void nbar_sync(uint32_t id, uint32_t n) { asm volatile("bar.sync %0, %1;\\n" ::"r"(id), "r"(n) : "memory"); }\nDEV void nsleep() { asm volatile("nanosleep.u32 32;\\n" ::: "memory"); }\n\nDEV void qk0(float (&d)[64], uint64_t adesc, uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])\n               : "l"(adesc), "l"(bdesc) : "memory");\n}\nDEV void qk1(float (&d)[64], uint64_t adesc, uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n               : "l"(adesc), "l"(bdesc) : "memory");\n}\nDEV void pv72(float (&d)[32], float (&r)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(r[0]), "+f"(r[1]), "+f"(r[2]), "+f"(r[3])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc) : "memory");\n}\nDEV void pv64(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc) : "memory");\n}\nDEV void qk0p(float (&d)[64], uint64_t adesc, uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n               : "l"(adesc), "l"(bdesc) : "memory");\n}\n\n\n// PFT-034 (c): a descriptor plus a start-address offset as one 32-bit add on the low word (the 14-bit address field plus offset never carries out\n// of bit 31, so the bits equal the 64-bit add\'s)\nDEV uint64_t pf34_dlo(uint64_t d, uint32_t off) {\n  uint32_t lo, hi;\n  asm("mov.b64 {%0, %1}, %2;\\n" : "=r"(lo), "=r"(hi) : "l"(d));\n  uint64_t r;\n  asm("mov.b64 %0, {%1, %2};\\n" : "=l"(r) : "r"(lo + off), "r"(hi));\n  return r;\n}\n#if PF34_DESC\n#define PF34D(d, off) dlo((d), (int)(off))\n#else\n#define PF34D(d, off) ((d) + (uint64_t)(off))\n#endif\n#if PF34_DESCA\n#define PF34DA(d, off) pf34_dlo((d), (uint32_t)(off))\n#else\n#define PF34DA(d, off) ((d) + (uint64_t)(off))\n#endif\n// PFT-034 RS-QK: Q fragments of m64nNk32 e4m3 (A operand) for warp w: k-step ks in qa[4 ks .. 4 ks + 3] = (row g, k 4t..), (row g + 8), (k + 16),\n// (row g + 8, k + 16); one ldmatrix.x4 per k-step from the [64 rows][64 B] 64B-swizzled Q tile (16 B chunk ^= (row >> 1) & 3)\nDEV void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\\n" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");\n}\nDEV void pf34_qload(uint32_t (&qa)[8], uint32_t qbase, int w, int lane) {\n  const int row = 16 * w + (lane & 7) + 8 * ((lane >> 3) & 1);\n#pragma unroll\n  for (int ks = 0; ks < 2; ++ks) {\n    const int ch = 2 * ks + (lane >> 4);\n    ldsm4(qbase + (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4)), qa[4 * ks], qa[4 * ks + 1], qa[4 * ks + 2], qa[4 * ks + 3]);\n  }\n}\nDEV void qh0r(float (&d)[32], const uint32_t (&qa)[8], uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])\n               : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "l"(bdesc) : "memory");\n}\nDEV void qh1r(float (&d)[32], const uint32_t (&qa)[8], uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n               : "r"(qa[4]), "r"(qa[5]), "r"(qa[6]), "r"(qa[7]), "l"(bdesc) : "memory");\n}\nDEV void qk0r(float (&d)[64], const uint32_t (&qa)[8], uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])\n               : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "l"(bdesc) : "memory");\n}\nDEV void qk1r(float (&d)[64], const uint32_t (&qa)[8], uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n               : "r"(qa[4]), "r"(qa[5]), "r"(qa[6]), "r"(qa[7]), "l"(bdesc) : "memory");\n}\n\n// ------------------------------------------------------------------------------------------------------------------------------- schedules\n// Item k (stream-K order) = (request b, KV head h, 8-position group q ascending); its keys = [0, cached + 8 q + 8) -> nt = (cached + 8 q + 135) >> 7\n// tiles = (alpha_b + q) >> 4 with alpha_b = (cached + 135) >> 3. F(N) = sum_{m < N} (m >> 4) gives the per-request prefix sums in closed form.\nDEV int skF(int N) { const int Q = N >> 4, R = N & 15; return 8 * Q * (Q - 1) + R * Q; }\nDEV int sk_alpha(const FArgs& a, int b) { return (__ldg(a.seq + b) - a.L + PAD) >> 3; }\nDEV void sk_locate(const FArgs& a, int G, int& k, int& o) {\n  int base = 0;\n  for (int b = 0; b < a.B; ++b) {\n    const int al = sk_alpha(a, b), Fa = skF(al), tb = skF(al + a.n_grp) - Fa;\n    if (G < base + a.Hkv * tb) {\n      int rem = G - base;\n      const int h = rem / tb;\n      rem -= h * tb;\n      int lo = 0, hi = a.n_grp - 1;\n      while (lo < hi) {\n        const int mid = (lo + hi + 1) >> 1;\n        if (skF(al + mid) - Fa <= rem) lo = mid; else hi = mid - 1;\n      }\n      k = (b * a.Hkv + h) * a.n_grp + lo;\n      o = rem - (skF(al + lo) - Fa);\n      return;\n    }\n    base += a.Hkv * tb;\n  }\n  k = 0;\n  o = 0;\n}\n// slot info in shared memory (written once per warpgroup before the role split): lo, hi, kA, oA, kB, oB, W, nsl\nDEV void sk_slot(const FArgs& a, int id, int nsl, uint32_t si) {\n  int W = 0;\n  for (int b = 0; b < a.B; ++b) {\n    const int al = sk_alpha(a, b);\n    W += a.Hkv * (skF(al + a.n_grp) - skF(al));\n  }\n  const int lo = (int)((long long)id * W / nsl), hi = (int)((long long)(id + 1) * W / nsl);\n  int kA = 0, oA = 0, kB = 0, oB = 0;\n  if (lo < hi) {\n    sk_locate(a, lo, kA, oA);\n    sk_locate(a, hi - 1, kB, oB);\n  }\n  sts32(si + 0, lo); sts32(si + 4, hi); sts32(si + 8, kA); sts32(si + 12, oA);\n  sts32(si + 16, kB); sts32(si + 20, oB); sts32(si + 24, W); sts32(si + 28, nsl);\n}\n// the r-th unit of warpgroup c of CTA x (false: none left). sched 0: snake over whole items, longest first (PF-025\'s NSPL 1). sched 1: stream-K units of\n// slot x * NWG + c: [head of its last item kB (partial unless whole)] [whole items kA + 1 .. kB - 1] [tail of its first item kA (owner unless whole)].\nDEV bool get_unit(const FArgs& a, uint32_t si, int c, int x, int G, int NWG, int r, Unit& U) {\n  if (a.sched == 0) {\n    const int s = c * G + x, NS = NWG * G;\n    const int u = r * NS + ((r & 1) ? (NS - 1 - s) : s);\n    if (u >= a.n_items) return false;\n    const int nbh = a.B * a.Hkv, q = u / nbh, bh = u - q * nbh;\n    U.k = u;\n    U.b = bh / a.Hkv;\n    U.h = bh - U.b * a.Hkv;\n    U.i0 = 8 * (a.n_grp - 1 - q);\n    U.pmin = __ldg(a.seq + U.b) - a.L + U.i0;\n    U.ta = 0;\n    U.tb = (U.pmin + 8 + BN - 1) >> 7;\n    U.role = 0;\n    U.sfirst = 0;\n    return true;\n  }\n  const int lo = (int)lds32(si), hi = (int)lds32(si + 4);\n  if (lo >= hi) return false;\n  const int kA = (int)lds32(si + 8), oA = (int)lds32(si + 12), kB = (int)lds32(si + 16), oB = (int)lds32(si + 20);\n  int k, ta, tb = -1;\n  bool tail = false;\n  if (kA == kB) {\n    if (r > 0) return false;\n    k = kA; ta = oA; tb = oB + 1; tail = true;\n  } else {\n    const int nfull = kB - kA - 1;\n    if (r == 0) { k = kB; ta = 0; tb = oB + 1; }\n    else if (r <= nfull) { k = kA + r; ta = 0; }\n    else if (r == nfull + 1) { k = kA; ta = oA; tail = true; }\n    else return false;\n  }\n  const int q = k % a.n_grp, bh = k / a.n_grp;\n  U.k = k;\n  U.b = bh / a.Hkv;\n  U.h = bh - U.b * a.Hkv;\n  U.i0 = 8 * q;\n  U.pmin = __ldg(a.seq + U.b) - a.L + U.i0;\n  const int n = (U.pmin + 8 + BN - 1) >> 7;  // the item\'s tiles\n  if (tb < 0) tb = n;\n  U.ta = ta;\n  U.tb = tb;\n  U.role = (ta == 0 && tb == n) ? 0 : (tb < n ? 1 : 2);\n  U.sfirst = 0;\n  if (U.role == 2 && tail) {\n    const int W = (int)lds32(si + 24), nsl = (int)lds32(si + 28);\n    const long long cum = (long long)(lo - oA);  // the item\'s first global tile\n    U.sfirst = (int)(((cum + 1) * nsl - 1) / W);\n  }\n  return true;\n}\n\n// ------------------------------------------------------------------------------------------------------------------------------- tile math\nDEV void cvt_g(const float (&s)[64], uint32_t (&p)[16], int c) {\n  p[4 * c + 0] = pk4(s[16 * c + 0], s[16 * c + 1], s[16 * c + 4], s[16 * c + 5]);\n  p[4 * c + 1] = pk4(s[16 * c + 2], s[16 * c + 3], s[16 * c + 6], s[16 * c + 7]);\n  p[4 * c + 2] = pk4(s[16 * c + 8], s[16 * c + 9], s[16 * c + 12], s[16 * c + 13]);\n  p[4 * c + 3] = pk4(s[16 * c + 10], s[16 * c + 11], s[16 * c + 14], s[16 * c + 15]);\n}\nDEV void cvt_p(const float (&s)[64], uint32_t (&p)[16]) {\n#pragma unroll\n  for (int c = 0; c < 4; ++c) cvt_g(s, p, c);\n}\n// element 4 jj + e = (row g + 8 (e >> 1), tile key 8 jj + 2 t + (e & 1)); base = (dense position of row g) - 2 t - (tile start)\n// causal: masked iff 8 jj + (e & 1) > base + (e >> 1)   (key after the row\'s own key)\nDEV void mask_c(float (&s)[64], int base) {\n#pragma unroll\n  for (int jj = 0; jj < 16; ++jj)\n#pragma unroll\n    for (int e = 0; e < 4; ++e) s[4 * jj + e] = (8 * jj + (e & 1) > base + (e >> 1)) ? -INFINITY : s[4 * jj + e];\n}\nDEV void mask_all(float (&s)[64]) {\n#pragma unroll\n  for (int i = 0; i < 64; ++i) s[i] = -INFINITY;\n}\n// FRM 1 (PF-025): m = the running row max, f = the frame O and l are kept in = the tile\'s own row max clamped to >= m - FRAME_C; al = 2^(f_old - f_new)\n// rescales O and l; nb = 8 - f (FA3\'s max_offset 8 against the frame: P <= 2^8)\nDEV void max_fin(float mx0, float mx1, float& m0, float& m1, float& f0, float& f1, float& al0, float& al1, float& nb0, float& nb1, float sl2) {\n  mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));\n  mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));\n  mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));\n  mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));\n  const float t0 = mx0 * sl2, t1 = mx1 * sl2;\n  m0 = fmaxf(m0, t0);\n  m1 = fmaxf(m1, t1);\n#if PF27_DB == 7\n  const float fn0 = m0, fn1 = m1;\n#else\n  const float fn0 = fmaxf(t0, m0 - FRAME_C), fn1 = fmaxf(t1, m1 - FRAME_C);\n#endif\n  const float fu0 = (fn0 == -INFINITY) ? 0.f : fn0, fu1 = (fn1 == -INFINITY) ? 0.f : fn1;\n  al0 = ex2a(f0 - fu0);\n  al1 = ex2a(f1 - fu1);\n  f0 = fn0;\n  f1 = fn1;\n  nb0 = PF27_OFF0 - fu0;\n  nb1 = PF27_OFF0 - fu1;\n}\ntemplate <int J0, int J1>\nDEV void max_r(const float (&s)[64], float& mx0, float& mx1) {\n#pragma unroll\n  for (int jj = J0; jj < J1; ++jj) {\n    mx0 = fmaxf(mx0, fmaxf(s[4 * jj], s[4 * jj + 1]));\n    mx1 = fmaxf(mx1, fmaxf(s[4 * jj + 2], s[4 * jj + 3]));\n  }\n}\n// exps of elements [I0, I1) in place + the four FP32 FADD row-sum chains (fixed order: increasing i); NP of every 64 on the FMA pipe\ntemplate <int NP, int I0, int I1>\nDEV void exps_r(float (&s)[64], float nb0, float nb1, float sl2, float& sa0, float& sa1, float& sb0, float& sb1) {\n#if PF27_DB\n  const float sA = sl2 * 4.76837158203125e-07f, B0 = (nb0 + DBC) * 4.76837158203125e-07f, B1 = (nb1 + DBC) * 4.76837158203125e-07f;\n#pragma unroll\n  for (int i = I0; i < I1; ++i) s[i] = fmaf(s[i], sA, (i & 2) ? B1 : B0);\n  return;\n#endif\n#pragma unroll\n  for (int i = I0; i < I1; ++i) {\n    const float xv = fmaf(s[i], sl2, (i & 2) ? nb1 : nb0);\n    const float e = is_poly(NP, i) ? ex2_emu(xv) : ex2a(xv);\n    s[i] = e;\n    if (i & 2) { if (i & 4) sb1 += e; else sa1 += e; }\n    else       { if (i & 4) sb0 += e; else sa0 += e; }\n  }\n}\n// fattnA\'s softmax of one tile (PF-025 sm_a, FRM 1): chain max, exps in place, sums\ntemplate <int NP>\nDEV void soft_a(float (&s)[64], float& m0, float& m1, float& f0, float& f1, float& l0, float& l1, float& al0, float& al1, float sl2, int kb, int pmin,\n                int pb) {\n  if (kb + (BN - 1) > pmin) mask_c(s, pb - kb);\n#if PF27_DB == 6\n  float mx0 = s[0], mx1 = s[2];\n#elif PF27_DB == 9\n  const float q0_0 = fmaxf(s[0], s[1]);\n  const float q0_1 = fmaxf(s[4], s[5]);\n  const float q0_2 = fmaxf(s[8], s[9]);\n  const float q0_3 = fmaxf(s[12], s[13]);\n  const float q0_4 = fmaxf(s[16], s[17]);\n  const float q0_5 = fmaxf(s[20], s[21]);\n  const float q0_6 = fmaxf(s[24], s[25]);\n  const float q0_7 = fmaxf(s[28], s[29]);\n  const float q0_8 = fmaxf(s[32], s[33]);\n  const float q0_9 = fmaxf(s[36], s[37]);\n  const float q0_10 = fmaxf(s[40], s[41]);\n  const float q0_11 = fmaxf(s[44], s[45]);\n  const float q0_12 = fmaxf(s[48], s[49]);\n  const float q0_13 = fmaxf(s[52], s[53]);\n  const float q0_14 = fmaxf(s[56], s[57]);\n  const float q0_15 = fmaxf(s[60], s[61]);\n  const float u0_0 = fmaxf(q0_0, q0_1);\n  const float u0_1 = fmaxf(q0_2, q0_3);\n  const float u0_2 = fmaxf(q0_4, q0_5);\n  const float u0_3 = fmaxf(q0_6, q0_7);\n  const float u0_4 = fmaxf(q0_8, q0_9);\n  const float u0_5 = fmaxf(q0_10, q0_11);\n  const float u0_6 = fmaxf(q0_12, q0_13);\n  const float u0_7 = fmaxf(q0_14, q0_15);\n  const float u0_8 = fmaxf(u0_0, u0_1);\n  const float u0_9 = fmaxf(u0_2, u0_3);\n  const float u0_10 = fmaxf(u0_4, u0_5);\n  const float u0_11 = fmaxf(u0_6, u0_7);\n  const float u0_12 = fmaxf(u0_8, u0_9);\n  const float u0_13 = fmaxf(u0_10, u0_11);\n  const float u0_14 = fmaxf(u0_12, u0_13);\n  float mx0 = u0_14;\n  const float q1_0 = fmaxf(s[2], s[3]);\n  const float q1_1 = fmaxf(s[6], s[7]);\n  const float q1_2 = fmaxf(s[10], s[11]);\n  const float q1_3 = fmaxf(s[14], s[15]);\n  const float q1_4 = fmaxf(s[18], s[19]);\n  const float q1_5 = fmaxf(s[22], s[23]);\n  const float q1_6 = fmaxf(s[26], s[27]);\n  const float q1_7 = fmaxf(s[30], s[31]);\n  const float q1_8 = fmaxf(s[34], s[35]);\n  const float q1_9 = fmaxf(s[38], s[39]);\n  const float q1_10 = fmaxf(s[42], s[43]);\n  const float q1_11 = fmaxf(s[46], s[47]);\n  const float q1_12 = fmaxf(s[50], s[51]);\n  const float q1_13 = fmaxf(s[54], s[55]);\n  const float q1_14 = fmaxf(s[58], s[59]);\n  const float q1_15 = fmaxf(s[62], s[63]);\n  const float u1_0 = fmaxf(q1_0, q1_1);\n  const float u1_1 = fmaxf(q1_2, q1_3);\n  const float u1_2 = fmaxf(q1_4, q1_5);\n  const float u1_3 = fmaxf(q1_6, q1_7);\n  const float u1_4 = fmaxf(q1_8, q1_9);\n  const float u1_5 = fmaxf(q1_10, q1_11);\n  const float u1_6 = fmaxf(q1_12, q1_13);\n  const float u1_7 = fmaxf(q1_14, q1_15);\n  const float u1_8 = fmaxf(u1_0, u1_1);\n  const float u1_9 = fmaxf(u1_2, u1_3);\n  const float u1_10 = fmaxf(u1_4, u1_5);\n  const float u1_11 = fmaxf(u1_6, u1_7);\n  const float u1_12 = fmaxf(u1_8, u1_9);\n  const float u1_13 = fmaxf(u1_10, u1_11);\n  const float u1_14 = fmaxf(u1_12, u1_13);\n  float mx1 = u1_14;\n#else\n  float mx0 = fmaxf(s[0], s[1]), mx1 = fmaxf(s[2], s[3]);\n  max_r<1, 16>(s, mx0, mx1);\n#endif\n  float nb0, nb1;\n  max_fin(mx0, mx1, m0, m1, f0, f1, al0, al1, nb0, nb1, sl2);\n  float sa0 = 0.f, sa1 = 0.f, sb0 = 0.f, sb1 = 0.f;\n  exps_r<NP, 0, 64>(s, nb0, nb1, sl2, sa0, sa1, sb0, sb1);\n#if PF27_DB == 0\n  l0 = fmaf(l0, al0, sa0 + sb0);\n  l1 = fmaf(l1, al1, sa1 + sb1);\n#endif\n}\ntemplate <int N> DEV void fence_regs(float (&r)[N]) {\n#pragma unroll\n  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(r[i])::"memory");\n}\ntemplate <int N> DEV void fence_regs(uint32_t (&r)[N]) {\n#pragma unroll\n  for (int i = 0; i < N; ++i) asm volatile("" : "+r"(r[i])::"memory");\n}\n#if PF27_LAG\nDEV void codes_lag(float (&s)[64], float nb0, float nb1, float sl2) {\n  const float sA = sl2 * 4.76837158203125e-07f, B0 = (nb0 + DBC) * 4.76837158203125e-07f, B1 = (nb1 + DBC) * 4.76837158203125e-07f;\n#pragma unroll\n  for (int i = 0; i < 64; ++i) s[i] = fmaf(s[i], sA, (i & 2) ? B1 : B0);\n}\nDEV uint32_t umax2(uint32_t a, uint32_t b) {\n  uint32_t r;\n  asm("max.u16x2 %0, %1, %2;\\n" : "=r"(r) : "r"(a), "r"(b));\n  return r;\n}\nDEV uint32_t umx3(uint32_t a, uint32_t b, uint32_t c) { return umax2(a, umax2(b, c)); }  // PFT031B\nDEV float bnb(float f) { const float nb = PF27_OFF - f; return (nb + DBC) * 4.76837158203125e-07f; }  // PFT031B: the codes bias of frame f\nDEV int lanemax(uint32_t r) { return max((int)(r & 0xFFFFu), (int)(r >> 16)); }  // PFT031B\nDEV uint64_t dlo(uint64_t d, int off) {  // PFT031B: descriptor + offset on the low word only (the 14-bit address field cannot carry)\n  return (d & 0xFFFFFFFF00000000ull) | (uint64_t)((uint32_t)d + (uint32_t)off);\n}\n// cvt + prmt exactly as cvt_p / pk4db, plus each row\'s per-thread max code (words 4c+0 / 4c+2 = row 0, 4c+1 / 4c+3 = row 1)\nDEV void cvt_lag(const float (&s)[64], uint32_t (&p)[16], uint32_t& r0, uint32_t& r1) {\n  uint32_t r[2];  // PFT031B max_a: running per-row max\n#pragma unroll\n  for (int c = 0; c < 4; ++c) {\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      const int e0 = 16 * c + ((q & 1) ? 2 : 0) + ((q & 2) ? 8 : 0);\n      uint32_t a, b;\n      asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a) : "f"(s[e0]), "f"(s[e0 + 1]));\n      asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b) : "f"(s[e0 + 4]), "f"(s[e0 + 5]));\n      asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[4 * c + q]) : "r"(a), "r"(b));\n      const int row = q & 1;\n      if (c == 0 && q < 2) r[row] = umax2(a, b);\n      else r[row] = umx3(r[row], a, b);\n    }\n  }\n  r0 = r[0];\n  r1 = r[1];\n}\n#endif\n// PFT031B vote_a\nDEV void ones4(float (&d)[4], const uint32_t (&p)[16], uint64_t desc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "l"(desc) : "memory");\n#pragma unroll\n  for (int c = 1; c < 4; ++c)\n    asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\\n}\\n"\n                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(p[4 * c]), "r"(p[4 * c + 1]), "r"(p[4 * c + 2]), "r"(p[4 * c + 3]), "l"(desc) : "memory");\n}\nDEV void pv4r(float (&o)[32], float (&r)[4], const uint32_t (&p)[16], uint64_t dv) {\n  pv72(o, r, p[0], p[1], p[2], p[3], dv);\n  pv72(o, r, p[4], p[5], p[6], p[7], dv + 2);\n  pv72(o, r, p[8], p[9], p[10], p[11], dv + 4);\n  pv72(o, r, p[12], p[13], p[14], p[15], dv + 6);\n}\nDEV void pv4(float (&o)[32], const uint32_t (&p)[16], uint64_t dv) {\n  pv64(o, p[0], p[1], p[2], p[3], dv);\n  pv64(o, p[4], p[5], p[6], p[7], PF34DA(dv, 2));\n  pv64(o, p[8], p[9], p[10], p[11], PF34DA(dv, 4));\n  pv64(o, p[12], p[13], p[14], p[15], PF34DA(dv, 6));\n}\n\n// ------------------------------------------------------------------------------------------------------------------------------- unit ends\n// partial writer: FP32 (O, f, l) of rows R0, R0 + 8 -> part[slot]; one release-add per warp (the owner waits for 4)\nDEV void sk_write(const FArgs& a, int slot, const float (&o)[32], float f0, float f1, float l0, float l1, int R0, int t, int lane) {\n  float* pp = a.part + (size_t)slot * (64 * PW);\n#pragma unroll\n  for (int r2 = 0; r2 < 2; ++r2) {\n    float* pr = pp + (R0 + 8 * r2) * PW;\n#pragma unroll\n    for (int jj = 0; jj < 8; ++jj) stcg_f2(pr + 8 * jj + 2 * t, o[4 * jj + 2 * r2], o[4 * jj + 2 * r2 + 1]);\n    if (t == 0) {\n      stcg_f(pr + 64, r2 ? f1 : f0);\n      stcg_f(pr + 65, r2 ? l1 : l0);\n    }\n  }\n  __syncwarp();\n  if (lane == 0) {\n    __threadfence();\n    red_release_add(a.flags + slot, 1u);\n  }\n}\n// owner: merge the partials of slots slot - 1 down to sfirst into (O, f, l) in that fixed order (FP32, explicit fmaf), then reset their flags\nDEV void sk_merge(const FArgs& a, int slot, int sfirst, int W, int nsl, float (&o)[32], float& f0, float& f1, float& l0, float& l1, int R0, int t, int lane,\n                  int w, int bar_id) {\n  for (int sp = slot - 1; sp >= sfirst; --sp) {\n    // PF-029: a slot with no tile (total tiles W < the slot count: tiny contexts) writes no partial and never sets its flag; waiting for it would spin forever\n    if ((long long)sp * W / nsl == (long long)(sp + 1) * W / nsl) continue;\n    const float* pp = a.part + (size_t)sp * (64 * PW);\n    if (lane == 0) {\n      while (ld_acquire(a.flags + sp) < 4u) nsleep();\n    }\n    __syncwarp();\n#pragma unroll\n    for (int r2 = 0; r2 < 2; ++r2) {\n      const float* pr = pp + (R0 + 8 * r2) * PW;\n      const float ma = ldcg_f(pr + 64), la = ldcg_f(pr + 65);\n      const float mb = r2 ? f1 : f0, lb = r2 ? l1 : l0;\n      const float mm = fmaxf(ma, mb);\n      const float fa = (ma == -INFINITY) ? 0.f : ex2a(ma - mm), fb = (mb == -INFINITY) ? 0.f : ex2a(mb - mm);\n#pragma unroll\n      for (int jj = 0; jj < 8; ++jj) {\n        const float2 v = ldcg_f2(pr + 8 * jj + 2 * t);\n        o[4 * jj + 2 * r2] = fmaf(v.x, fa, o[4 * jj + 2 * r2] * fb);\n        o[4 * jj + 2 * r2 + 1] = fmaf(v.y, fa, o[4 * jj + 2 * r2 + 1] * fb);\n      }\n      const float ln = fmaf(la, fa, lb * fb);\n      if (r2) { l1 = ln; f1 = mm; } else { l0 = ln; f0 = mm; }\n    }\n  }\n  nbar_sync(bar_id, 128);  // the warpgroup\'s four warps have read every partial\n  if (w == 0)\n    for (int i = sfirst + lane; i < slot; i += 32) st_relaxed(a.flags + i, 0u);  // self-reset for the next call\n}\n// epilogue (PF-025 EPI 1): O * v_scale * rcp(l), per-head RMSNorm (FP32), * sigmoid(gate) with rcp.approx, bf16; the gate from shared memory\nDEV void epilogue(const FArgs& a, const Unit& U, const float (&o)[32], float l0, float l1, uint32_t gsm, int w, int g, int t, float vsc) {\n  uint32_t gv[16];\n#pragma unroll\n  for (int r2 = 0; r2 < 2; ++r2)\n#pragma unroll\n    for (int jj = 0; jj < 8; ++jj) gv[8 * r2 + jj] = lds32(gsm + (uint32_t)(r2 * 1024 + ((jj ^ g) << 4)));\n  const int hq = 8 * U.h + g;\n#pragma unroll\n  for (int r2 = 0; r2 < 2; ++r2) {\n    const int pos = U.i0 + 2 * w + r2;  // warp-uniform\n    if (pos < a.L) {\n      const size_t tok = (size_t)U.b * a.L + pos;\n      const float inv = vsc * rcpa(r2 ? l1 : l0);\n      float xv[16];\n      float ss = 0.f;\n#pragma unroll\n      for (int jj = 0; jj < 8; ++jj) {\n        xv[2 * jj] = o[4 * jj + 2 * r2] * inv;\n        xv[2 * jj + 1] = o[4 * jj + 2 * r2 + 1] * inv;\n        ss = fmaf(xv[2 * jj], xv[2 * jj], ss);\n        ss = fmaf(xv[2 * jj + 1], xv[2 * jj + 1], ss);\n      }\n      ss += __shfl_xor_sync(FULLM, ss, 1);\n      ss += __shfl_xor_sync(FULLM, ss, 2);\n      const float rs = rsqa(ss * (1.f / 64.f) + a.eps);\n      uint16_t* op = a.out + tok * (size_t)(8 * a.Hkv * 64) + hq * 64 + 2 * t;\n#pragma unroll\n      for (int jj = 0; jj < 8; ++jj) {\n        const uint32_t gw = gv[8 * r2 + jj];\n        const float g0 = __uint_as_float(gw << 16), g1 = __uint_as_float(gw & 0xffff0000u);\n        const float y0 = xv[2 * jj] * rs * rcpa(1.f + ex2a(-g0 * 1.4426950408889634f));\n        const float y1 = xv[2 * jj + 1] * rs * rcpa(1.f + ex2a(-g1 * 1.4426950408889634f));\n        stg_u32(op + 8 * jj, bf2(y0, y1));\n      }\n    }\n  }\n}\n\n// ------------------------------------------------------------------------------------------------------------------------------- fattnA\n#if PF27_DB == 2\n#define VSTR VTS\n#else\n#define VSTR VT\n#endif\ntemplate <int NP>\n__global__ void __launch_bounds__(512, 1) fattnA(const __grid_constant__ FArgs a, const __grid_constant__ Maps tm) {\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);\n  constexpr int S = SA;\n#if PF34_RINGA\n  const uint32_t sK = (su32(smem_raw) + 1023u) & ~1023u, sV = sK + 3 * S * KT,  // = su32(smem), from the shared symbol\n#else\n  const uint32_t sK = su32(smem), sV = sK + 3 * S * KT,\n#endif\n    sQ = sV + 3 * S * VSTR, sG = sQ + 6 * QT;\n  const uint32_t fullb = sG + 6 * GT, emptyb = fullb + 24 * S, qfullb = emptyb + 24 * S, qemptyb = qfullb + 48, gfullb = qemptyb + 48;\n  const uint32_t sinfo = gfullb + 48;  // 3 x 32 B of slot info\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int G = gridDim.x, x = blockIdx.x;\n  if (tid == 0) {\n    for (int i = 0; i < 3 * S; ++i) {\n      mbar_init(fullb + 8 * i, 1);\n      mbar_init(emptyb + 8 * i, 4);\n    }\n    for (int i = 0; i < 6; ++i) {\n      mbar_init(qfullb + 8 * i, 1);\n      mbar_init(qemptyb + 8 * i, 4);\n      mbar_init(gfullb + 8 * i, 1);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  if (a.sched == 1 && tid >= 32 && tid < 35) sk_slot(a, x * 3 + (tid - 32), 3 * G, sinfo + 32 * (tid - 32));\n#if PF27_TC\n  if (tid < 256) sts32(sinfo + 128 + 4 * tid, 0x38383838u);\n  fence_async_smem();\n#endif\n#if PF27_DB == 2\n  for (int i = tid; i < 9 * 256; i += 512) sts32(sV + (uint32_t)((i >> 8) * VTS + 8192 + 4 * (i & 255)), 0x38383838u);\n  fence_async_smem();\n#endif\n  __syncthreads();\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" ::"n"(32) : "memory");\n    if (warp < 3 && lane == 0) {\n      const int c = warp;\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.k) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.vt) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.q) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.g) : "memory");\n      const uint32_t rK = sK + c * S * KT, rV = sV + c * S * VSTR, rQ = sQ + 2 * c * QT, rG = sG + 2 * c * GT;\n      const uint32_t rf = fullb + 8 * S * c, re = emptyb + 8 * S * c, qf = qfullb + 16 * c, qe = qemptyb + 16 * c, gf = gfullb + 16 * c;\n      int st = 0, n = 0;\n      uint32_t ph = 0;\n      bool waited = false;\n      Unit U;\n      for (int r = 0; get_unit(a, sinfo + 32 * c, c, x, G, 3, r, U); ++r) {\n        const int qs = r & 1;\n        if (r >= 2) mbar_wait(qe + 8 * qs, ((r >> 1) - 1) & 1);\n        mbar_expect_tx(qf + 8 * qs, QT);\n        tma3d(rQ + qs * QT, &tm.q, qf + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0);\n        mbar_expect_tx(gf + 8 * qs, GT);\n        tma3d(rG + qs * GT, &tm.g, gf + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0);\n        if (!waited) {\n          pdl_wait();\n          waited = true;\n        }\n        for (int j = U.ta; j < U.tb; ++j) {\n          if (n >= S) mbar_wait(re + 8 * st, ph ^ 1);\n          const int kb = BN * j;\n          mbar_expect_tx(rf + 8 * st, KT + VT);\n          tma3d(rK + st * KT, &tm.k, rf + 8 * st, 0, U.h, U.b * a.WDP + kb);\n          tma2d(rV + st * VSTR, &tm.vt, rf + 8 * st, kb, (U.b * a.Hkv + U.h) * 64);\n          ++n;\n          if (++st == S) { st = 0; ph ^= 1; }\n        }\n      }\n      if (!waited) pdl_wait();\n    } else if (warp == 3) {\n      pdl_wait();\n    }\n    return;\n  }\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(160) : "memory");\n  const int cw = __shfl_sync(FULLM, warp - 4, 0);\n  const int c = cw >> 2, w = cw & 3;\n  const int g = lane >> 2, t = lane & 3;\n  const float sl2 = a.sl2 * __ldg(a.ks);\n  const float vsc = __ldg(a.vs);\n  const uint64_t dK0 = desc64(sK + c * S * KT), dV0 = desc128(sV + c * S * VSTR), dQ0 = desc64(sQ + 2 * c * QT);\n  const uint32_t rf = fullb + 8 * S * c, re = emptyb + 8 * S * c, qf = qfullb + 16 * c, qe = qemptyb + 16 * c, gf = gfullb + 16 * c;\n  const int R0 = 16 * w + g;\n#if PF27_TC\n  uint32_t dOnL = (((sinfo + 128) & 0x3FFFF) >> 4) | (8u << 16);  // PFT031B don_a: pinned, or ptxas rematerializes it in the burst\n  asm volatile("" : "+r"(dOnL));\n#endif\n  const int slot = x * 3 + c;\n  int st = 0;\n  uint32_t ph = 0;\n  Unit U;\n  for (int r = 0; get_unit(a, sinfo + 32 * c, c, x, G, 3, r, U); ++r) {\n    const int qs = r & 1;\n    const uint64_t dQ = PF34DA(dQ0, qs * (QT >> 4));\n    const int pb = U.pmin + 2 * w - 2 * t;\n    float o[32];\n#pragma unroll\n    for (int k = 0; k < 32; ++k) o[k] = 0.f;\n    float rs[4] = {0.f, 0.f, 0.f, 0.f};\n    float m0 = -INFINITY, m1 = -INFINITY, f0 = -INFINITY, f1 = -INFINITY, l0 = 0.f, l1 = 0.f;\n    mbar_wait(qf + 8 * qs, (r >> 1) & 1);\n#if PF34_RSQKA\n    uint32_t qa[8];\n    pf34_qload(qa, sQ + (uint32_t)((2 * c + qs) * QT), w, lane);\n#endif\n    {\n      float s[64];\n      uint32_t p[16];\n      float al0, al1;\n#if PF27_DEF\n      int pc0 = 0, pc1 = 0;\n      bool rz = false;\n#endif\n#if PF27_TCD\n      float d8[4];\n#endif\n      int kb = BN * U.ta;\n      mbar_wait(rf + 8 * st, ph);\n      wgmma_fence();\n#if PF34_RSQKA\n      qk0r(s, qa, PF34DA(dK0, st * (KT >> 4)));\n      qk1r(s, qa, PF34DA(dK0, st * (KT >> 4) + 2));\n#else\n      qk0(s, dQ, PF34DA(dK0, st * (KT >> 4)));\n      qk1(s, PF34DA(dQ, 2), PF34DA(dK0, st * (KT >> 4) + 2));\n#endif\n      wgmma_commit();\n      wgmma_wait<0>();\n      soft_a<NP>(s, m0, m1, f0, f1, l0, l1, al0, al1, sl2, kb, U.pmin, pb);\n      cvt_p(s, p);\n#if PF27_TC && !PF27_TCD\n      { float d8[4]; wgmma_fence(); ones4(d8, p, (uint64_t)dOnL | (16ull << 32)); wgmma_commit(); wgmma_wait<0>(); fence_regs(d8); l0 = fmaf(l0, al0, d8[0]); l1 = fmaf(l1, al1, d8[2]); }\n#endif\n#if PF27_LAG\n      al0 = 1.f; al1 = 1.f;\n      f0 = ((f0 == -INFINITY) ? 0.f : f0) + (PF27_OFF - PF27_OFF0);\n      f1 = ((f1 == -INFINITY) ? 0.f : f1) + (PF27_OFF - PF27_OFF0);\n#endif\n#pragma unroll 1\n      for (int j = U.ta + 1; j < U.tb; ++j) {\n        int st1 = st + 1;\n        uint32_t ph1 = ph;\n        if (st1 == S) { st1 = 0; ph1 ^= 1; }\n        mbar_wait(rf + 8 * st1, ph1);\n        wgmma_fence();\n#if PF34_RSQKA\n        qk0r(s, qa, PF34DA(dK0, st1 * (KT >> 4)));\n        qk1r(s, qa, PF34DA(dK0, st1 * (KT >> 4) + 2));\n#else\n        qk0(s, dQ, PF34DA(dK0, st1 * (KT >> 4)));\n        qk1(s, PF34DA(dQ, 2), PF34DA(dK0, st1 * (KT >> 4) + 2));\n#endif\n        wgmma_commit();\n#if PF27_DB == 2\n        pv4r(o, rs, p, dV0 + (uint64_t)(st * (VSTR >> 4)));\n#else\n        pv4(o, p, PF34DA(dV0, st * (VSTR >> 4)));\n#endif\n#if PF27_TCD\n        ones4(d8, p, (uint64_t)dOnL | (16ull << 32));\n#endif\n        wgmma_commit();\n        kb = BN * j;\n#if PF27_DEF\n        if (rz) {\n#ifdef PF27_CENSUS\n          if (lane == 0) atomicAdd(&pf27_raise_n, 1ull);\n#endif\n          pc0 = max(pc0, __shfl_xor_sync(FULLM, pc0, 1));\n          pc0 = max(pc0, __shfl_xor_sync(FULLM, pc0, 2));\n          pc1 = max(pc1, __shfl_xor_sync(FULLM, pc1, 1));\n          pc1 = max(pc1, __shfl_xor_sync(FULLM, pc1, 2));\n          const float n0 = (pc0 > PF27_CTI) ? (float)(pc0 - (PF27_CTI - 1)) * 0.125f : 0.f, n1 = (pc1 > PF27_CTI) ? (float)(pc1 - (PF27_CTI - 1)) * 0.125f : 0.f;\n          al0 = ex2a(-n0);\n          al1 = ex2a(-n1);\n          f0 += n0;\n          f1 += n1;\n        }\n#endif\n        wgmma_wait<1>();  // QK(j) done; PV(j-1) may still run\n#if PF27_LAG\n        if (kb + (BN - 1) > U.pmin) mask_c(s, pb - kb);\n        codes_lag(s, PF27_OFF - f0, PF27_OFF - f1, sl2);\n#else\n        soft_a<NP>(s, m0, m1, f0, f1, l0, l1, al0, al1, sl2, kb, U.pmin, pb);\n#endif\n        wgmma_wait<0>();  // PV(j-1) done: O and the P registers are free\n#if PF27_DB == 2\n        l0 = (l0 + rs[0]) * al0;\n        l1 = (l1 + rs[2]) * al1;\n        rs[0] = 0.f; rs[1] = 0.f; rs[2] = 0.f; rs[3] = 0.f;\n#endif\n#if PF27_TCD\n        fence_regs(d8);\n        l0 += d8[0];\n        l1 += d8[2];\n#endif\n        if (rz) {  // PFT031B gate_a\n          l0 *= al0;\n          l1 *= al1;\n#pragma unroll\n          for (int k = 0; k < 32; ++k) o[k] *= (k & 2) ? al1 : al0;\n        }\n        __syncwarp();\n        if (lane == 0) mbar_arrive(re + 8 * st);\n        st = st1;\n        ph = ph1;\n#if PF27_LAG\n        {\n          uint32_t r0, r1;\n          cvt_lag(s, p, r0, r1);\n          rz = false;\n          if (__any_sync(FULLM, ((umax2(r0, r1) + (uint32_t)(0x00010001u * (127 - PF27_CTI))) & 0xFF80FF80u) != 0u)) {\n          int c0 = lanemax(r0), c1 = lanemax(r1);\n          if (__any_sync(FULLM, (c0 >= 127) || (c1 >= 127))) {  // a code past e4m3\'s top: the exact frame from this tile\'s FP32 codes (rare)\n#ifdef PF27_CENSUS\n            if (lane == 0) atomicAdd(&pf27_slow_n, 1ull);\n#endif\n#pragma unroll 1\n            for (int pass = 0; pass < PF36_PASSES; ++pass) {\n#if PF27_LIGHT\n            // (d) the row max code from the f16 code lanes already in hand (no FP32 max tree): f16(v) is v rounded to nearest (rel. error <= 2^-11,\n            // abs. <= 0.5 code in the f16 subnormals), so v 2^24 (1 + 2^-10) + 0.5 bounds the true max code from above: the shifted codes stay <= CTI - 1\n            int q0 = max(c0, __shfl_xor_sync(FULLM, c0, 1)), q1 = max(c1, __shfl_xor_sync(FULLM, c1, 1));\n            q0 = max(q0, __shfl_xor_sync(FULLM, q0, 2));\n            q1 = max(q1, __shfl_xor_sync(FULLM, q1, 2));\n            float v0, v1;\n            asm("cvt.f32.f16 %0, %1;\\n" : "=f"(v0) : "h"((unsigned short)q0));\n            asm("cvt.f32.f16 %0, %1;\\n" : "=f"(v1) : "h"((unsigned short)q1));\n            v0 = fmaf(v0, 16777216.f * 1.0009765625f, 0.5f);\n            v1 = fmaf(v1, 16777216.f * 1.0009765625f, 0.5f);\n            v0 = (v0 > PF36_VX) ? v0 * 0.998046875f : v0;  // PFT-036b G1c: the light bound overshoots by ~v / 1024 codes: above PF36_VX a lower bound, and another pass\n            v1 = (v1 > PF36_VX) ? v1 * 0.998046875f : v1;\n            const float sh0 = fmaxf(0.f, (v0 - (float)(PF27_CTI - 1)) * 0.125f), sh1 = fmaxf(0.f, (v1 - (float)(PF27_CTI - 1)) * 0.125f);\n#else\n            float v0 = -INFINITY, v1 = -INFINITY;\n#pragma unroll\n            for (int i = 0; i < 64; ++i) {\n              if (i & 2) v1 = fmaxf(v1, s[i]);\n              else v0 = fmaxf(v0, s[i]);\n            }\n            v0 = fmaxf(v0, __shfl_xor_sync(FULLM, v0, 1));\n            v0 = fmaxf(v0, __shfl_xor_sync(FULLM, v0, 2));\n            v1 = fmaxf(v1, __shfl_xor_sync(FULLM, v1, 1));\n            v1 = fmaxf(v1, __shfl_xor_sync(FULLM, v1, 2));\n            // the row max\'s code is v 2^24: shift the frame so the max lands one code under the frame\'s top (120 at offset 8, 104 at 6)\n            const float sh0 = fmaxf(0.f, (v0 * 16777216.f - (float)(PF27_CTI - 1)) * 0.125f), sh1 = fmaxf(0.f, (v1 * 16777216.f - (float)(PF27_CTI - 1)) * 0.125f);\n#endif\n            const float a0 = ex2a(-sh0), a1 = ex2a(-sh1);\n#pragma unroll\n            for (int k = 0; k < 32; ++k) o[k] *= (k & 2) ? a1 : a0;\n            l0 *= a0;\n            l1 *= a1;\n            f0 += sh0;\n            f1 += sh1;\n            const float d0 = sh0 * 4.76837158203125e-07f, d1 = sh1 * 4.76837158203125e-07f;\n#pragma unroll\n            for (int i = 0; i < 64; ++i) s[i] -= (i & 2) ? d1 : d0;\n            cvt_lag(s, p, r0, r1);\n            c0 = lanemax(r0);\n            c1 = lanemax(r1);\n            if (!__any_sync(FULLM, (c0 >= 127) || (c1 >= 127))) break;\n            }\n          }\n#if PF27_DEF\n          pc0 = c0;  // (a) the frame raise is applied at the next loop top\n          pc1 = c1;\n          rz = __any_sync(FULLM, (c0 > PF27_CTI) || (c1 > PF27_CTI));\n          }\n#else\n          // the next tile\'s frame (FA3\'s running max, lagged one tile): raised when this tile\'s max code passed 120\n          c0 = max(c0, __shfl_xor_sync(FULLM, c0, 1));\n          c0 = max(c0, __shfl_xor_sync(FULLM, c0, 2));\n          c1 = max(c1, __shfl_xor_sync(FULLM, c1, 1));\n          c1 = max(c1, __shfl_xor_sync(FULLM, c1, 2));\n          const float n0 = (c0 > PF27_CTI) ? (float)(c0 - (PF27_CTI - 1)) * 0.125f : 0.f, n1 = (c1 > PF27_CTI) ? (float)(c1 - (PF27_CTI - 1)) * 0.125f : 0.f;\n          al0 = (n0 > 0.f) ? ex2a(-n0) : 1.f;\n          al1 = (n1 > 0.f) ? ex2a(-n1) : 1.f;\n          f0 += n0;\n          f1 += n1;\n#ifdef PF27_CENSUS\n          { const bool rv = __any_sync(FULLM, (n0 > 0.f) || (n1 > 0.f)); if (lane == 0 && rv) atomicAdd(&pf27_raise_n, 1ull); }\n#endif\n#endif\n        }\n#else\n        cvt_p(s, p);\n#endif\n#if PF27_TC && !PF27_TCD\n        { float d8[4]; wgmma_fence(); ones4(d8, p, (uint64_t)dOnL | (16ull << 32)); wgmma_commit(); wgmma_wait<0>(); fence_regs(d8);\n#if PF27_LAG\n          l0 += d8[0]; l1 += d8[2]; }\n#else\n          l0 = fmaf(l0, al0, d8[0]); l1 = fmaf(l1, al1, d8[2]); }\n#endif\n#endif\n      }\n      wgmma_fence();\n#if PF27_DB == 2\n      pv4r(o, rs, p, dV0 + (uint64_t)(st * (VSTR >> 4)));\n#else\n      pv4(o, p, PF34DA(dV0, st * (VSTR >> 4)));\n#endif\n#if PF27_TCD\n      ones4(d8, p, (uint64_t)dOnL | (16ull << 32));\n#endif\n      wgmma_commit();\n      wgmma_wait<0>();\n#if PF27_TCD\n      fence_regs(d8);\n      l0 += d8[0];\n      l1 += d8[2];\n#endif\n#if PF27_DB == 2\n      l0 += rs[0];\n      l1 += rs[2];\n#endif\n#if PF27_LAG && !PF27_DEF\n#pragma unroll\n      for (int k = 0; k < 32; ++k) o[k] *= (k & 2) ? al1 : al0;\n      l0 *= al0;\n      l1 *= al1;\n#endif\n      __syncwarp();\n      if (lane == 0) mbar_arrive(re + 8 * st);\n      if (++st == S) { st = 0; ph ^= 1; }\n    }\n#if PF27_DB == 0\n    l0 += __shfl_xor_sync(FULLM, l0, 1);\n    l1 += __shfl_xor_sync(FULLM, l1, 1);\n    l0 += __shfl_xor_sync(FULLM, l0, 2);\n    l1 += __shfl_xor_sync(FULLM, l1, 2);\n#elif PF27_DB == 1 || PF27_DB == 6\n    l0 = 1.f;\n    l1 = 1.f;\n#endif\n    if (U.role == 1) sk_write(a, slot, o, f0, f1, l0, l1, R0, t, lane);\n    else if (U.role == 2) sk_merge(a, slot, U.sfirst, (int)lds32(sinfo + 32 * c + 24), (int)lds32(sinfo + 32 * c + 28), o, f0, f1, l0, l1, R0, t, lane, w, 1 + c);\n    mbar_wait(gf + 8 * qs, (r >> 1) & 1);\n    if (U.role != 1) epilogue(a, U, o, l0, l1, sG + (uint32_t)((2 * c + qs) * GT) + (uint32_t)(R0 * 128 + 4 * t), w, g, t, vsc);\n    fence_async_smem();\n    __syncwarp();\n    if (lane == 0) mbar_arrive(qe + 8 * qs);\n  }\n}\n\n// ------------------------------------------------------------------------------------------------------------------------------- gathers, probe\n// PF-025\'s exact dense gather (here with an unbounded window, wl >= every cached length: w0 = 0): dense row r of request b = key r, r < seq; rows\n// [seq, seq + PAD) zero; K rows -> kd [B, WDP, 2, 64]; V rows -> smem -> ldmatrix.x4.trans / PRMT / stmatrix.x4 -> V^T [128 rows = (head, dim)][128 key\n// slots] (128B swizzle, the QK accumulator\'s 16-key slot order) -> one TMA 2D store at (chunk, request)\n__global__ void __launch_bounds__(256) gwin(const uint4* __restrict__ kp, const uint4* __restrict__ vp, const int* __restrict__ pt, int pt_stride,\n                                            int page, const int* __restrict__ seqlens, int L, int wl, uint4* __restrict__ kd, int WDP, int cpr,\n                                            const __grid_constant__ CUtensorMap vtmap, int* __restrict__ kmaxw) {\n  pdl_trigger();\n  extern __shared__ __align__(1024) uint8_t g_raw[];\n  uint8_t* gs = g_raw + ((1024 - (su32(g_raw) & 1023)) & 1023);\n  const uint32_t sv = su32(gs), svt = sv + 16384;\n  const int b = blockIdx.x / cpr, cb = blockIdx.x - b * cpr, c0 = cb * 128;\n  const int sq = seqlens[b], sc = sq - L, w0 = max(0, sc - wl), WD = sq - w0;\n  if (c0 >= WD + PAD) return;\n  const int tid = threadIdx.x, cc = tid & 7, warp = tid >> 5, lane = tid & 31;\n  const int* ptb = pt + (long long)b * pt_stride;\n  uint4 kv[4], vv[4];\n#pragma unroll\n  for (int i = 0; i < 4; ++i) {\n    const int r = c0 + (tid >> 3) + 32 * i;\n    kv[i] = make_uint4(0, 0, 0, 0);\n    vv[i] = make_uint4(0, 0, 0, 0);\n    if (r < WD) {\n      const int key = w0 + r;\n      const long long src = (page == 1) ? (long long)ptb[key] : (long long)ptb[key / page] * page + (key % page);\n      kv[i] = __ldg(kp + src * 8 + cc);\n      vv[i] = __ldg(vp + src * 8 + cc);\n    }\n  }\n  {  // PFT-1058 v5: the keys\' max e4m3 magnitude byte; reported only from 0x60 (|k| >= 32), which unit-RMS keys never reach\n    uint32_t mx = 0u;\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n      mx = __vmaxu4(mx, kv[i].x & 0x7F7F7F7Fu);\n      mx = __vmaxu4(mx, kv[i].y & 0x7F7F7F7Fu);\n      mx = __vmaxu4(mx, kv[i].z & 0x7F7F7F7Fu);\n      mx = __vmaxu4(mx, kv[i].w & 0x7F7F7F7Fu);\n    }\n    int mb = max(max((int)(mx & 0xFFu), (int)((mx >> 8) & 0xFFu)), max((int)((mx >> 16) & 0xFFu), (int)(mx >> 24)));\n    mb = __reduce_max_sync(FULLM, mb);\n    if (lane == 0 && mb >= 0x60) atomicMax(kmaxw, mb);\n  }\n#pragma unroll\n  for (int i = 0; i < 4; ++i) {\n    const int rl = (tid >> 3) + 32 * i;\n    kd[((long long)b * WDP + c0 + rl) * 8 + cc] = kv[i];\n    sts128(sv + rl * 128 + ((cc ^ (rl & 7)) << 4), vv[i]);\n  }\n  __syncthreads();\n  {\n    const int kg = warp & 3, hh = warp >> 2;\n    const int sm = lane >> 3, sr = lane & 7;\n    const int sn = 2 * sr + ((sm & 1) ^ (sr >> 2));\n    const uint32_t sel0 = ((lane >> 2) < 4) ? 0x6420u : 0x7531u, sel1 = sel0 ^ 0x1111u;\n#pragma unroll\n    for (int dg = 0; dg < 4; ++dg) {\n      uint32_t r0, r1, r2, r3;\n      ldsm4t(sv + (uint32_t)(32 * kg + lane) * 128u + ((uint32_t)((4 * hh + dg) ^ (lane & 7)) << 4), r0, r1, r2, r3);\n      const int row = 64 * hh + 16 * dg + sn, chunk = 2 * kg + (sm >> 1);\n      stsm4(svt + (uint32_t)row * 128u + ((uint32_t)(chunk ^ (row & 7)) << 4), __byte_perm(r0, r1, sel0), __byte_perm(r0, r1, sel1),\n            __byte_perm(r2, r3, sel0), __byte_perm(r2, r3, sel1));\n    }\n  }\n  fence_async_smem();\n  __syncthreads();\n  if (tid == 0) {\n    tma_store2d(&vtmap, svt, c0, b * 128);\n    bulk_commit();\n    bulk_wait_read0();\n  }\n}\n\n// ------------------------------------------------------------------------------------------------------------------------------- fattnQ (PFT-013 fork A)\n#ifndef PFQ_S\n#define PFQ_S 6\n#endif\n#ifndef PFQ_REG\n#define PFQ_REG 112\n#endif\nconstexpr int SQ = PFQ_S;   // fattnQ: shared ring stages (K 8 KB + V^T 8 KB each; 9 KB V^T stages with MODE 14\'s ones rows)\nDEV int skF4(int N) { const int Q = N >> 2, R = N & 3; return 2 * Q * (Q - 1) + R * Q; }\nDEV int q_u(const FArgs& a, int b) { return (sk_alpha(a, b) + 3) >> 2; }\nDEV void q_locate(const FArgs& a, int nsg, int G, int& k, int& o) {\n  int base = 0;\n  for (int b = 0; b < a.B; ++b) {\n    const int u = q_u(a, b), Fa = skF4(u), tb = skF4(u + nsg) - Fa;\n    if (G < base + a.Hkv * tb) {\n      int rem = G - base;\n      const int h = rem / tb;\n      rem -= h * tb;\n      int lo = 0, hi = nsg - 1;\n      while (lo < hi) {\n        const int mid = (lo + hi + 1) >> 1;\n        if (skF4(u + mid) - Fa <= rem) lo = mid; else hi = mid - 1;\n      }\n      k = (b * a.Hkv + h) * nsg + lo;\n      o = rem - (skF4(u + lo) - Fa);\n      return;\n    }\n    base += a.Hkv * tb;\n  }\n  k = 0;\n  o = 0;\n}\nDEV void q_slot(const FArgs& a, int nsg, int id, int nsl, uint32_t si) {\n  int W = 0;\n  for (int b = 0; b < a.B; ++b) {\n    const int u = q_u(a, b);\n    W += a.Hkv * (skF4(u + nsg) - skF4(u));\n  }\n  const int lo = (int)((long long)id * W / nsl), hi = (int)((long long)(id + 1) * W / nsl);\n  int kA = 0, oA = 0, kB = 0, oB = 0;\n  if (lo < hi) {\n    q_locate(a, nsg, lo, kA, oA);\n    q_locate(a, nsg, hi - 1, kB, oB);\n  }\n  sts32(si + 0, lo); sts32(si + 4, hi); sts32(si + 8, kA); sts32(si + 12, oA);\n  sts32(si + 16, kB); sts32(si + 20, oB); sts32(si + 24, W); sts32(si + 28, nsl);\n}\nDEV bool q_unit(const FArgs& a, int nsg, uint32_t si, int x, int G, int r, Unit& U) {\n  if (a.sched == 0) {\n    const int u = r * G + ((r & 1) ? (G - 1 - x) : x);\n    if (u >= a.n_items) return false;\n    const int nbh = a.B * a.Hkv, q = u / nbh, bh = u - q * nbh;\n    U.k = u;\n    U.b = bh / a.Hkv;\n    U.h = bh - U.b * a.Hkv;\n    U.i0 = 32 * (nsg - 1 - q);\n    U.pmin = __ldg(a.seq + U.b) - a.L + U.i0;\n    U.ta = 0;\n    U.tb = (U.pmin + 32 + BN - 1) >> 7;\n    U.role = 0;\n    U.sfirst = 0;\n    return true;\n  }\n  const int lo = (int)lds32(si), hi = (int)lds32(si + 4);\n  if (lo >= hi) return false;\n  const int kA = (int)lds32(si + 8), oA = (int)lds32(si + 12), kB = (int)lds32(si + 16), oB = (int)lds32(si + 20);\n  int k, ta, tb = -1;\n  bool tail = false;\n  if (kA == kB) {\n    if (r > 0) return false;\n    k = kA; ta = oA; tb = oB + 1; tail = true;\n  } else {\n    const int nfull = kB - kA - 1;\n#if PF34_ORD\n    if (r < nfull) { k = kA + 1 + r; ta = 0; }\n    else if (r == nfull) { k = kB; ta = 0; tb = oB + 1; }\n#else\n    if (r == 0) { k = kB; ta = 0; tb = oB + 1; }\n    else if (r <= nfull) { k = kA + r; ta = 0; }\n#endif\n    else if (r == nfull + 1) { k = kA; ta = oA; tail = true; }\n    else return false;\n  }\n  const int q = k % nsg, bh = k / nsg;\n  U.k = k;\n  U.b = bh / a.Hkv;\n  U.h = bh - U.b * a.Hkv;\n  U.i0 = 32 * q;\n  U.pmin = __ldg(a.seq + U.b) - a.L + U.i0;\n  const int n = (U.pmin + 32 + BN - 1) >> 7;  // the super-item\'s tiles (its 4th group\'s)\n  if (tb < 0) tb = n;\n  U.ta = ta;\n  U.tb = tb;\n  U.role = (ta == 0 && tb == n) ? 0 : (tb < n ? 1 : 2);\n  U.sfirst = 0;\n  if (U.role == 2 && tail) {\n    const int W = (int)lds32(si + 24), nsl = (int)lds32(si + 28);\n    const long long cum = (long long)(lo - oA);\n    U.sfirst = (int)(((cum + 1) * nsl - 1) / W);\n  }\n  return true;\n}\n// owner merge over CTA slots x - 1 .. sfirst (partial / flag of warpgroup c of slot sp at 4 sp + c), fixed order, then self-reset\nDEV void q_merge(const FArgs& a, int x, int c, int sfirst, int W, int nsl, float (&o)[32], float& f0, float& f1, float& l0, float& l1, int R0, int t,\n                 int lane, int w) {\n  for (int sp = x - 1; sp >= sfirst; --sp) {\n    if ((long long)sp * W / nsl == (long long)(sp + 1) * W / nsl) continue;\n    const float* pp = a.part + (size_t)(4 * sp + c) * (64 * PW);\n    if (lane == 0) {\n      while (ld_acquire(a.flags + 4 * sp + c) < 4u) nsleep();\n    }\n    __syncwarp();\n#pragma unroll\n    for (int r2 = 0; r2 < 2; ++r2) {\n      const float* pr = pp + (R0 + 8 * r2) * PW;\n      const float ma = ldcg_f(pr + 64), la = ldcg_f(pr + 65);\n      const float mb = r2 ? f1 : f0, lb = r2 ? l1 : l0;\n      const float mm = fmaxf(ma, mb);\n      const float fa = (ma == -INFINITY) ? 0.f : ex2a(ma - mm), fb = (mb == -INFINITY) ? 0.f : ex2a(mb - mm);\n#pragma unroll\n      for (int jj = 0; jj < 8; ++jj) {\n        const float2 v = ldcg_f2(pr + 8 * jj + 2 * t);\n        o[4 * jj + 2 * r2] = fmaf(v.x, fa, o[4 * jj + 2 * r2] * fb);\n        o[4 * jj + 2 * r2 + 1] = fmaf(v.y, fa, o[4 * jj + 2 * r2 + 1] * fb);\n      }\n      const float ln = fmaf(la, fa, lb * fb);\n      if (r2) { l1 = ln; f1 = mm; } else { l0 = ln; f0 = mm; }\n    }\n  }\n  nbar_sync(1 + c, 128);\n  if (w == 0)\n    for (int i = sfirst + lane; i < x; i += 32) st_relaxed(a.flags + 4 * i + c, 0u);\n}\n// QK of one 64-key half: S[64 rows][64 keys] = two m64n64k32 (dims 0-31, 32-63)\nDEV void qh0(float (&d)[32], uint64_t adesc, uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])\n               : "l"(adesc), "l"(bdesc) : "memory");\n}\nDEV void qh1(float (&d)[32], uint64_t adesc, uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n               : "l"(adesc), "l"(bdesc) : "memory");\n}\n// ones-wgmma row sums of one half\'s P (2 k-steps; scale-d 0 on the first = a fresh per-half partial)\nDEV void ones2(float (&d)[4], const uint32_t (&p)[8], uint64_t desc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "l"(desc) : "memory");\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(p[4]), "r"(p[5]), "r"(p[6]), "r"(p[7]), "l"(desc) : "memory");\n}\n// PV k-step with scale-d 0 (O = P V): the first PV of a unit, so that no zero-initialized accumulator is fed to the wgmma\nDEV void pv64z(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc) : "memory");\n}\nDEV void pv72z(float (&d)[32], float (&r)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35}, {%36, %37, %38, %39}, %40, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc) : "memory");\n}\n// half-tile helpers: element 4 jj + e (jj < 8) = (row g + 8 (e >> 1), half key 8 jj + 2 t + (e & 1))\nDEV void mask_h(float (&s)[32], int base) {\n#pragma unroll\n  for (int jj = 0; jj < 8; ++jj)\n#pragma unroll\n    for (int e = 0; e < 4; ++e) s[4 * jj + e] = (8 * jj + (e & 1) > base + (e >> 1)) ? -INFINITY : s[4 * jj + e];\n}\nDEV void codes_h(float (&s)[32], float nb0, float nb1, float sl2) {\n  const float sA = sl2 * 4.76837158203125e-07f, B0 = (nb0 + DBC) * 4.76837158203125e-07f, B1 = (nb1 + DBC) * 4.76837158203125e-07f;\n#pragma unroll\n  for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sA, (i & 2) ? B1 : B0);\n}\nDEV void codes_hb(float (&s)[32], float B0, float B1, float sl2) {  // PFT031B bias_q\n  const float sA = sl2 * 4.76837158203125e-07f;\n#pragma unroll\n  for (int i = 0; i < 32; ++i) s[i] = fmaf(s[i], sA, (i & 2) ? B1 : B0);\n}\nDEV void cvt_hp(const float (&s)[32], uint32_t (&p)[8], uint32_t& r0, uint32_t& r1) {\n  uint32_t a0_0, b0_0;\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a0_0) : "f"(s[0]), "f"(s[1]));\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b0_0) : "f"(s[4]), "f"(s[5]));\n  asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[0]) : "r"(a0_0), "r"(b0_0));\n  uint32_t a0_1, b0_1;\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a0_1) : "f"(s[2]), "f"(s[3]));\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b0_1) : "f"(s[6]), "f"(s[7]));\n  asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[1]) : "r"(a0_1), "r"(b0_1));\n  uint32_t a0_2, b0_2;\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a0_2) : "f"(s[8]), "f"(s[9]));\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b0_2) : "f"(s[12]), "f"(s[13]));\n  asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[2]) : "r"(a0_2), "r"(b0_2));\n  uint32_t a0_3, b0_3;\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a0_3) : "f"(s[10]), "f"(s[11]));\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b0_3) : "f"(s[14]), "f"(s[15]));\n  asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[3]) : "r"(a0_3), "r"(b0_3));\n  uint32_t a1_0, b1_0;\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a1_0) : "f"(s[16]), "f"(s[17]));\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b1_0) : "f"(s[20]), "f"(s[21]));\n  asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[4]) : "r"(a1_0), "r"(b1_0));\n  uint32_t a1_1, b1_1;\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a1_1) : "f"(s[18]), "f"(s[19]));\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b1_1) : "f"(s[22]), "f"(s[23]));\n  asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[5]) : "r"(a1_1), "r"(b1_1));\n  uint32_t a1_2, b1_2;\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a1_2) : "f"(s[24]), "f"(s[25]));\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b1_2) : "f"(s[28]), "f"(s[29]));\n  asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[6]) : "r"(a1_2), "r"(b1_2));\n  uint32_t a1_3, b1_3;\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(a1_3) : "f"(s[26]), "f"(s[27]));\n  asm("cvt.rn.relu.f16x2.f32 %0, %2, %1;\\n" : "=r"(b1_3) : "f"(s[30]), "f"(s[31]));\n  asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[7]) : "r"(a1_3), "r"(b1_3));\n  const uint32_t m0_0_0 = umx3(a0_0, b0_0, a0_2);\n  const uint32_t m0_0_3 = umx3(b0_2, a1_0, b1_0);\n  const uint32_t m0_0_6 = umax2(a1_2, b1_2);\n  const uint32_t m0_1_0 = umx3(m0_0_0, m0_0_3, m0_0_6);\n  r0 = m0_1_0;\n  const uint32_t m1_0_0 = umx3(a0_1, b0_1, a0_3);\n  const uint32_t m1_0_3 = umx3(b0_3, a1_1, b1_1);\n  const uint32_t m1_0_6 = umax2(a1_3, b1_3);\n  const uint32_t m1_1_0 = umx3(m1_0_0, m1_0_3, m1_0_6);\n  r1 = m1_1_0;\n}\nDEV void cvt_h(const float (&s)[32], uint32_t (&p)[8], int& c0, int& c1) {\n  uint32_t r0, r1;\n  cvt_hp(s, p, r0, r1);\n  c0 = lanemax(r0);\n  c1 = lanemax(r1);\n}\nDEV void cvt_ph(const float (&s)[32], uint32_t (&p)[8]) {\n#pragma unroll\n  for (int c = 0; c < 2; ++c) {\n    p[4 * c + 0] = pk4db(s[16 * c + 0], s[16 * c + 1], s[16 * c + 4], s[16 * c + 5]);\n    p[4 * c + 1] = pk4db(s[16 * c + 2], s[16 * c + 3], s[16 * c + 6], s[16 * c + 7]);\n    p[4 * c + 2] = pk4db(s[16 * c + 8], s[16 * c + 9], s[16 * c + 12], s[16 * c + 13]);\n    p[4 * c + 3] = pk4db(s[16 * c + 10], s[16 * c + 11], s[16 * c + 14], s[16 * c + 15]);\n  }\n}\n// the exact first-half frame (db13\'s first tile on 64 keys): row max (FP32 tree), FA3\'s frame, codes in place\ntemplate <int MODE>\nDEV void soft_h(float (&s)[32], float& m0, float& m1, float& f0, float& f1, float& al0, float& al1, float sl2, int kb, int pmin, int pb) {\n  if (kb + 63 > pmin) mask_h(s, pb - kb);\n  float mx0, mx1;\n  if (MODE == 6) {\n    mx0 = s[0];\n    mx1 = s[2];\n  } else {\n    mx0 = fmaxf(s[0], s[1]);\n    mx1 = fmaxf(s[2], s[3]);\n#pragma unroll\n    for (int jj = 1; jj < 8; ++jj) {\n      mx0 = fmaxf(mx0, fmaxf(s[4 * jj], s[4 * jj + 1]));\n      mx1 = fmaxf(mx1, fmaxf(s[4 * jj + 2], s[4 * jj + 3]));\n    }\n  }\n  float nb0, nb1;\n  max_fin(mx0, mx1, m0, m1, f0, f1, al0, al1, nb0, nb1, sl2);\n  codes_h(s, nb0, nb1, sl2);\n}\n// the slow path of one half (a code past e4m3\'s top): db13\'s light exact frame from the f16 code max, O / l rescaled, codes recomputed\nDEV void slow_h(float (&s)[32], uint32_t (&p)[8], float (&o)[32], float& l0, float& l1, float& f0, float& f1, int& c0, int& c1) {\n#pragma unroll 1\n  for (int pass = 0; pass < PF36_PASSES; ++pass) {\n  int q0 = max(c0, __shfl_xor_sync(FULLM, c0, 1)), q1 = max(c1, __shfl_xor_sync(FULLM, c1, 1));\n  q0 = max(q0, __shfl_xor_sync(FULLM, q0, 2));\n  q1 = max(q1, __shfl_xor_sync(FULLM, q1, 2));\n  float v0, v1;\n  asm("cvt.f32.f16 %0, %1;\\n" : "=f"(v0) : "h"((unsigned short)q0));\n  asm("cvt.f32.f16 %0, %1;\\n" : "=f"(v1) : "h"((unsigned short)q1));\n  v0 = fmaf(v0, 16777216.f * 1.0009765625f, 0.5f);\n  v1 = fmaf(v1, 16777216.f * 1.0009765625f, 0.5f);\n  v0 = (v0 > PF36_VX) ? v0 * 0.998046875f : v0;  // PFT-036b G1c: the light bound overshoots by ~v / 1024 codes: above PF36_VX a lower bound, and another pass\n  v1 = (v1 > PF36_VX) ? v1 * 0.998046875f : v1;\n  const float sh0 = fmaxf(0.f, (v0 - (float)(PF27_CTI - 1)) * 0.125f), sh1 = fmaxf(0.f, (v1 - (float)(PF27_CTI - 1)) * 0.125f);\n  const float a0 = ex2a(-sh0), a1 = ex2a(-sh1);\n#pragma unroll\n  for (int k = 0; k < 32; ++k) o[k] *= (k & 2) ? a1 : a0;\n  l0 *= a0;\n  l1 *= a1;\n  f0 += sh0;\n  f1 += sh1;\n  const float d0 = sh0 * 4.76837158203125e-07f, d1 = sh1 * 4.76837158203125e-07f;\n#pragma unroll\n  for (int i = 0; i < 32; ++i) s[i] -= (i & 2) ? d1 : d0;\n  cvt_h(s, p, c0, c1);\n  if (!__any_sync(FULLM, (c0 >= 127) || (c1 >= 127))) break;\n  }\n}\n#if PF34_RING\n#define PF34_BO(st) (st)\n#define PF34_KO(st) ((st) * ((KT >> 4) / 8))\n#define PF34_VO(st) ((st) * ((VQ >> 4) / 8))\n#define PF34_ADV(st, ph) if ((st += 8) == 8 * SQ) { st = 0; ph ^= 1; }\n#else\n#define PF34_BO(st) (8 * (st))\n#define PF34_KO(st) ((st) * (KT >> 4))\n#define PF34_VO(st) ((st) * (VQ >> 4))\n#define PF34_ADV(st, ph) if (++st == SQ) { st = 0; ph ^= 1; }\n#endif\n// one half-step (tile j, half H): QK(j, H) + PV(previous half) in flight; codes(j, H) under PV; previous stage released after PV when H == 0\n// PFT031B desc_q\ntemplate <int MODE, int H, bool FIRST = false, bool INTERIOR = false>\nDEV void q_step(float (&s)[32], uint32_t (&p)[8], float (&o)[32], float (&rr)[4], float& l0, float& l1, float& f0, float& f1, float& B0, float& B1, float& m0, float& m1, int& pc0, int& pc1,\n                const uint32_t (&qa)[8], uint64_t dQ, uint64_t dK0, uint64_t dV0, uint64_t dOn, uint32_t rf, uint32_t re, int& st, uint32_t& ph, int j, int pmin, int pb,\n                float sl2, int lane) {\n  int stc = st;\n  uint32_t phc = ph;\n  if (H == 0) {\n    PF34_ADV(stc, phc)\n    mbar_wait(rf + PF34_BO(stc), phc);\n  }\n  wgmma_fence();\n#if PF34_RSQK\n  qh0r(s, qa, PF34D(dK0, PF34_KO(stc) + H * (4096 >> 4)));\n  qh1r(s, qa, PF34D(dK0, PF34_KO(stc) + H * (4096 >> 4) + 2));\n#else\n  qh0(s, dQ, PF34D(dK0, PF34_KO(stc) + H * (4096 >> 4)));\n  qh1(s, PF34D(dQ, 2), PF34D(dK0, PF34_KO(stc) + H * (4096 >> 4) + 2));\n#endif\n  wgmma_commit();\n  constexpr int VQ = (MODE == 14) ? 9216 : VT;\n  if (MODE == 14) {\n    if (FIRST) pv72z(o, rr, p[0], p[1], p[2], p[3], PF34D(dV0, PF34_VO(st) + (H ? 0 : 4)));\n    else pv72(o, rr, p[0], p[1], p[2], p[3], PF34D(dV0, PF34_VO(st) + (H ? 0 : 4)));\n    pv72(o, rr, p[4], p[5], p[6], p[7], PF34D(dV0, PF34_VO(st) + (H ? 2 : 6)));\n  } else {\n    if (FIRST) pv64z(o, p[0], p[1], p[2], p[3], PF34D(dV0, PF34_VO(st) + (H ? 0 : 4)));\n    else pv64(o, p[0], p[1], p[2], p[3], PF34D(dV0, PF34_VO(st) + (H ? 0 : 4)));\n    pv64(o, p[4], p[5], p[6], p[7], PF34D(dV0, PF34_VO(st) + (H ? 2 : 6)));\n  }\n  float d8[4];\n  if (MODE == 15) ones2(d8, p, dOn);\n  wgmma_commit();\n  const int kb = BN * j + 64 * H;\n  float al0 = 1.f, al1 = 1.f;\n  bool rz = false;\n  if (MODE == 13 || MODE == 14 || (MODE == 15 && H == 0)) {\n    rz = (pc0 & 0x10000) != 0;\n    if (rz) {\n      pc0 &= 0xFFFF;\n      pc0 = max(pc0, __shfl_xor_sync(FULLM, pc0, 1));\n      pc0 = max(pc0, __shfl_xor_sync(FULLM, pc0, 2));\n      pc1 = max(pc1, __shfl_xor_sync(FULLM, pc1, 1));\n      pc1 = max(pc1, __shfl_xor_sync(FULLM, pc1, 2));\n      const float n0 = (pc0 > PF27_CTI) ? (float)(pc0 - (PF27_CTI - 1)) * 0.125f : 0.f, n1 = (pc1 > PF27_CTI) ? (float)(pc1 - (PF27_CTI - 1)) * 0.125f : 0.f;\n      al0 = ex2a(-n0);\n      al1 = ex2a(-n1);\n      f0 += n0;\n      f1 += n1;\n      B0 = bnb(f0);\n      B1 = bnb(f1);\n      pc0 = 0;\n      pc1 = 0;\n    }\n  }\n  wgmma_wait<1>();  // QK(j, H) done; PV(previous half) may still run\n  if (MODE >= 13) {\n    if (!INTERIOR && kb + 63 > pmin) mask_h(s, pb - kb);\n    codes_hb(s, B0, B1, sl2);\n  } else {\n    float a0, a1;\n    soft_h<MODE>(s, m0, m1, f0, f1, a0, a1, sl2, kb, pmin, pb);\n  }\n  wgmma_wait<0>();  // PV(previous half) done: O and P free\n  if (MODE == 14) {  // the previous half\'s row sums (its PV\'s ones column) promoted into FP32 l, in that half\'s frame, then the raise\n    l0 = (l0 + rr[0]) * al0;\n    l1 = (l1 + rr[2]) * al1;\n#pragma unroll\n    for (int k = 0; k < 4; ++k) asm volatile("mov.b32 %0, 0;\\n" : "=f"(rr[k]));  // distinct registers (no shared zero fed to the wgmma)\n  }\n  if (MODE == 15) {  // the previous half\'s ones sums (PV\'s group, done at the wait<0>) in that half\'s frame, then the raise\n    fence_regs(d8);\n    l0 += d8[0];\n    l1 += d8[2];\n    if (rz) {\n      l0 *= al0;\n      l1 *= al1;\n    }\n  }\n  if (MODE >= 13) {\n    if (MODE == 13) {\n      l0 *= al0;\n      l1 *= al1;\n    }\n    if (rz && !FIRST)  // FIRST: O = P(ta, 0) V is in the first half\'s own frame; a raise only changes the frame from here on\n#pragma unroll\n      for (int k = 0; k < 32; ++k) o[k] *= (k & 2) ? al1 : al0;\n  }\n  if (H == 0) {\n    __syncwarp();\n    if (lane == 0) mbar_arrive(re + PF34_BO(st));\n    st = stc;\n    ph = phc;\n  }\n  if (MODE >= 13) {\n    uint32_t r0, r1;\n    cvt_hp(s, p, r0, r1);\n    if (__any_sync(FULLM, ((umax2(r0, r1) + (uint32_t)(0x00010001u * (127 - PF27_CTI))) & 0xFF80FF80u) != 0u)) {\n    int c0 = lanemax(r0), c1 = lanemax(r1);\n    if (__any_sync(FULLM, (c0 >= 127) || (c1 >= 127))) { slow_h(s, p, o, l0, l1, f0, f1, c0, c1); B0 = bnb(f0); B1 = bnb(f1); }\n    if (MODE == 15) {\n      pc0 = max(pc0 & 0xFFFF, c0) | (pc0 & 0x10000);\n      pc1 = max(pc1, c1);\n      if (__any_sync(FULLM, ((pc0 & 0xFFFF) > PF27_CTI) || (pc1 > PF27_CTI))) pc0 |= 0x10000;\n    } else {\n      pc0 = c0;\n      pc1 = c1;\n    }\n    }\n  }\n  if (MODE == 13) {\n    wgmma_fence();\n    ones2(d8, p, dOn);\n    wgmma_commit();\n    wgmma_wait<0>();\n    fence_regs(d8);\n    l0 += d8[0];\n    l1 += d8[2];\n  }\n  if (MODE == 6) cvt_ph(s, p);\n}\n\ntemplate <int MODE>\n__global__ void __launch_bounds__(640, 1) fattnQ(const __grid_constant__ FArgs a, const __grid_constant__ Maps tm) {\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);\n  constexpr int VQ = (MODE == 14) ? 9216 : VT;\n#if PF34_RING\n  const uint32_t sK = (su32(smem_raw) + 1023u) & ~1023u, sV = sK + SQ * KT,  // = su32(smem), from the shared symbol (no generic round trip)\n#else\n  const uint32_t sK = su32(smem), sV = sK + SQ * KT,\n#endif\n    sQ = sV + SQ * VQ, sG = sQ + 8 * QT;\n  const uint32_t fullb = sG + 8 * GT, emptyb = fullb + 8 * SQ, qfullb = emptyb + 8 * SQ, qemptyb = qfullb + 16, gfullb = qemptyb + 16;\n  const uint32_t sinfo = gfullb + 16;  // 32 B of slot info, then (at +128) the 1 KB of e4m3 1.0 for the ones wgmma\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int G = gridDim.x, x = blockIdx.x;\n  const int nsg = (a.n_grp + 3) >> 2;\n  if (tid == 0) {\n    for (int i = 0; i < SQ; ++i) {\n      mbar_init(fullb + 8 * i, 1);\n      mbar_init(emptyb + 8 * i, 16);\n    }\n    for (int i = 0; i < 2; ++i) {\n      mbar_init(qfullb + 8 * i, 1);\n      mbar_init(qemptyb + 8 * i, 16);\n      mbar_init(gfullb + 8 * i, 1);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  if (a.sched == 1 && tid == 32) q_slot(a, nsg, x, G, sinfo);\n  if (tid < 256) sts32(sinfo + 128 + 4 * tid, 0x38383838u);\n  if (MODE == 14)\n    for (int i = tid; i < SQ * 256; i += 640) sts32(sV + (uint32_t)((i >> 8) * VQ + 8192 + 4 * (i & 255)), 0x38383838u);\n  fence_async_smem();\n  __syncthreads();\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" ::"n"(24) : "memory");\n    if (warp == 0 && lane == 0) {\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.k) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.vt) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.q) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.g) : "memory");\n      int st = 0, n = 0;\n      uint32_t ph = 0;\n      bool waited = false;\n      Unit U;\n      for (int r = 0; q_unit(a, nsg, sinfo, x, G, r, U); ++r) {\n        const int qs = r & 1;\n        if (r >= 2) mbar_wait(qemptyb + 8 * qs, ((r >> 1) - 1) & 1);\n        mbar_expect_tx(qfullb + 8 * qs, 4 * QT);\n        for (int c = 0; c < 4; ++c) tma3d(sQ + (uint32_t)((4 * qs + c) * QT), &tm.q, qfullb + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0 + 8 * c);\n        mbar_expect_tx(gfullb + 8 * qs, 4 * GT);\n        for (int c = 0; c < 4; ++c) tma3d(sG + (uint32_t)((4 * qs + c) * GT), &tm.g, gfullb + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0 + 8 * c);\n        if (!waited) {\n          pdl_wait();\n          waited = true;\n        }\n        for (int j = U.ta; j < U.tb; ++j) {\n          if (n >= SQ) mbar_wait(emptyb + 8 * st, ph ^ 1);\n          const int kb = BN * j;\n          mbar_expect_tx(fullb + 8 * st, KT + VT);\n          tma3d(sK + st * KT, &tm.k, fullb + 8 * st, 0, U.h, U.b * a.WDP + kb);\n          tma2d(sV + st * VQ, &tm.vt, fullb + 8 * st, kb, (U.b * a.Hkv + U.h) * 64);\n          ++n;\n          if (++st == SQ) { st = 0; ph ^= 1; }\n        }\n      }\n      if (!waited) pdl_wait();\n    }\n    return;\n  }\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(PFQ_REG) : "memory");\n  const int cw = __shfl_sync(FULLM, warp - 4, 0);\n  const int c = cw >> 2, w = cw & 3;\n  const int g = lane >> 2, t = lane & 3;\n  const float sl2 = a.sl2 * __ldg(a.ks);\n  const float vsc = __ldg(a.vs);\n  const uint64_t dK0 = desc64(sK), dV0 = desc128(sV), dQ0 = desc64(sQ + (uint32_t)(c * QT));\n  const uint32_t rf = fullb, re = emptyb;\n  const int R0 = 16 * w + g;\n  uint32_t dOnL = (((sinfo + 128) & 0x3FFFF) >> 4) | (8u << 16);  // PFT031B don_q\n  asm volatile("" : "+r"(dOnL));\n  const uint64_t dOn = (uint64_t)dOnL | (16ull << 32);\n  int st = 0;\n  uint32_t ph = 0;\n  Unit U;\n  for (int r = 0; q_unit(a, nsg, sinfo, x, G, r, U); ++r) {\n    const int qs = r & 1;\n    const uint64_t dQ = PF34D(dQ0, qs * ((4 * QT) >> 4));\n    Unit Uc = U;\n    Uc.i0 += 8 * c;\n    Uc.pmin += 8 * c;\n    const int pmin = Uc.pmin;\n    const int tbc = min(U.tb, (pmin + 8 + BN - 1) >> 7);  // this warpgroup\'s own last tile + 1\n    const int pb = pmin + 2 * w - 2 * t;\n    float o[32];\n    float rr[4] = {0.f, 0.f, 0.f, 0.f};\n    float m0 = -INFINITY, m1 = -INFINITY, f0 = -INFINITY, f1 = -INFINITY, l0 = 0.f, l1 = 0.f, B0 = 0.f, B1 = 0.f;\n    mbar_wait(qfullb + 8 * qs, (r >> 1) & 1);\n    uint32_t qa[8];\n#if PF34_RSQK\n    pf34_qload(qa, sQ + (uint32_t)((4 * qs + c) * QT), w, lane);\n#endif\n    if (U.ta < tbc) {\n      float s[32];\n      uint32_t p[8];\n      int pc0 = 0, pc1 = 0;\n      {\n        float al0, al1;\n        mbar_wait(rf + PF34_BO(st), ph);\n        wgmma_fence();\n#if PF34_RSQK\n        qh0r(s, qa, PF34D(dK0, PF34_KO(st)));\n        qh1r(s, qa, PF34D(dK0, PF34_KO(st) + 2));\n#else\n        qh0(s, dQ, PF34D(dK0, PF34_KO(st)));\n        qh1(s, PF34D(dQ, 2), PF34D(dK0, PF34_KO(st) + 2));\n#endif\n        wgmma_commit();\n        wgmma_wait<0>();\n        soft_h<MODE>(s, m0, m1, f0, f1, al0, al1, sl2, BN * U.ta, pmin, pb);\n        if (MODE >= 13) {\n          int c0, c1;\n          cvt_h(s, p, c0, c1);\n          pc0 = 0;  // the first half\'s frame is its own max: no raise pending\n          pc1 = 0;\n          if (MODE == 13 || MODE == 15) l0 = l1 = 0.f;\n          if (MODE == 13) {\n            float d8[4];\n            wgmma_fence();\n            ones2(d8, p, dOn);\n            wgmma_commit();\n            wgmma_wait<0>();\n            fence_regs(d8);\n            l0 = d8[0];\n            l1 = d8[2];\n          }\n          f0 = ((f0 == -INFINITY) ? 0.f : f0) + (PF27_OFF - PF27_OFF0);\n          f1 = ((f1 == -INFINITY) ? 0.f : f1) + (PF27_OFF - PF27_OFF0);\n          B0 = bnb(f0);\n          B1 = bnb(f1);\n        } else {\n          cvt_ph(s, p);\n        }\n      }\n      q_step<MODE, 1, true>(s, p, o, rr, l0, l1, f0, f1, B0, B1, m0, m1, pc0, pc1, qa, dQ, dK0, dV0, dOn, rf, re, st, ph, U.ta, pmin, pb, sl2, lane);\n      const int jm = max(U.ta + 1, min(tbc, (pmin >= 127) ? (pmin - 127) / BN + 1 : 0));\n#pragma unroll 1\n      for (int j = U.ta + 1; j < jm; ++j) {\n        q_step<MODE, 0, false, true>(s, p, o, rr, l0, l1, f0, f1, B0, B1, m0, m1, pc0, pc1, qa, dQ, dK0, dV0, dOn, rf, re, st, ph, j, pmin, pb, sl2, lane);\n        q_step<MODE, 1, false, true>(s, p, o, rr, l0, l1, f0, f1, B0, B1, m0, m1, pc0, pc1, qa, dQ, dK0, dV0, dOn, rf, re, st, ph, j, pmin, pb, sl2, lane);\n      }\n#pragma unroll 1\n      for (int j = jm; j < tbc; ++j) {\n        q_step<MODE, 0>(s, p, o, rr, l0, l1, f0, f1, B0, B1, m0, m1, pc0, pc1, qa, dQ, dK0, dV0, dOn, rf, re, st, ph, j, pmin, pb, sl2, lane);\n        q_step<MODE, 1>(s, p, o, rr, l0, l1, f0, f1, B0, B1, m0, m1, pc0, pc1, qa, dQ, dK0, dV0, dOn, rf, re, st, ph, j, pmin, pb, sl2, lane);\n      }\n      wgmma_fence();\n      if (MODE == 14) {\n        pv72(o, rr, p[0], p[1], p[2], p[3], PF34D(dV0, PF34_VO(st) + 4));\n        pv72(o, rr, p[4], p[5], p[6], p[7], PF34D(dV0, PF34_VO(st) + 6));\n      } else {\n        pv64(o, p[0], p[1], p[2], p[3], PF34D(dV0, PF34_VO(st) + 4));\n        pv64(o, p[4], p[5], p[6], p[7], PF34D(dV0, PF34_VO(st) + 6));\n      }\n      float d8f[4];\n      if (MODE == 15) ones2(d8f, p, dOn);\n      wgmma_commit();\n      wgmma_wait<0>();\n      if (MODE == 15) {\n        fence_regs(d8f);\n        l0 += d8f[0];\n        l1 += d8f[2];\n      }\n      if (MODE == 14) {\n        fence_regs(rr);\n        l0 += rr[0];\n        l1 += rr[2];\n      }\n      __syncwarp();\n      if (lane == 0) mbar_arrive(re + PF34_BO(st));\n      PF34_ADV(st, ph)\n    } else {\n#pragma unroll\n      for (int k = 0; k < 32; ++k) o[k] = 0.f;\n    }\n    // tiles past this warpgroup\'s rows (the super-item\'s later groups): wait for each stage and release it\n    for (int j = max(U.ta, tbc); j < U.tb; ++j) {\n      mbar_wait(rf + PF34_BO(st), ph);\n      __syncwarp();\n      if (lane == 0) mbar_arrive(re + PF34_BO(st));\n      PF34_ADV(st, ph)\n    }\n    if (MODE == 6) {\n      l0 = 1.f;\n      l1 = 1.f;\n    }\n    if (U.role == 1) sk_write(a, 4 * x + c, o, f0, f1, l0, l1, R0, t, lane);\n    else if (U.role == 2) q_merge(a, x, c, U.sfirst, (int)lds32(sinfo + 24), (int)lds32(sinfo + 28), o, f0, f1, l0, l1, R0, t, lane, w);\n    mbar_wait(gfullb + 8 * qs, (r >> 1) & 1);\n    if (U.role != 1) epilogue(a, Uc, o, l0, l1, sG + (uint32_t)((4 * qs + c) * GT) + (uint32_t)(R0 * 128 + 4 * t), w, g, t, vsc);\n    fence_async_smem();\n    __syncwarp();\n    if (lane == 0) mbar_arrive(qemptyb + 8 * qs);\n  }\n}\n\n#ifndef PF1058_GUARD\n#define PF1058_GUARD 1  // the v5 key-magnitude guard; 0 only in the lab\'s bisect builds\n#endif\n// ------------------------------------------------------------------------------------------------------------------------------- fattnQ16 (PFT-1058)\n// FP16-accumulated QK^T (official rules, Nov 3). Queries carry 8 sl2: the accumulator holds the scores in e4m3 code units (1/8 log2 unit).\nDEV void qh0r16(uint32_t (&d)[16], const uint32_t (&qa)[8], uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\\n}\\n"\n               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]), "=r"(d[4]), "=r"(d[5]), "=r"(d[6]), "=r"(d[7]), "=r"(d[8]), "=r"(d[9]), "=r"(d[10]), "=r"(d[11]), "=r"(d[12]), "=r"(d[13]), "=r"(d[14]), "=r"(d[15])\n               : "r"(qa[0]), "r"(qa[1]), "r"(qa[2]), "r"(qa[3]), "l"(bdesc) : "memory");\n}\nDEV void qh1r16(uint32_t (&d)[16], const uint32_t (&qa)[8], uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k32.f16.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, %20, p, 1, 1;\\n}\\n"\n               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]), "+r"(d[4]), "+r"(d[5]), "+r"(d[6]), "+r"(d[7]), "+r"(d[8]), "+r"(d[9]), "+r"(d[10]), "+r"(d[11]), "+r"(d[12]), "+r"(d[13]), "+r"(d[14]), "+r"(d[15])\n               : "r"(qa[4]), "r"(qa[5]), "r"(qa[6]), "r"(qa[7]), "l"(bdesc) : "memory");\n}\nDEV uint32_t hmax2(uint32_t a, uint32_t b) {\n  uint32_t r;\n  asm("max.f16x2 %0, %1, %2;\\n" : "=r"(r) : "r"(a), "r"(b));\n  return r;\n}\nDEV float h2f(uint32_t h16) {  // the low f16 of a register as f32\n  float v;\n  asm("cvt.f32.f16 %0, %1;\\n" : "=f"(v) : "h"((unsigned short)(h16 & 0xFFFFu)));\n  return v;\n}\n// the f16x2 pattern of the integer code bias cb (exact as a subnormal for |cb| <= 1023, else rounded to the f16 grid: cb is updated to what the\n// pattern holds, so the frame bookkeeping stays consistent with the codes actually produced)\nDEV uint32_t cbias16(float& cb) {\n  uint32_t r;\n  const float v = cb * 5.9604644775390625e-08f;  // cb x 2^-24\n  asm("cvt.rn.f16x2.f32 %0, %1, %1;\\n" : "=r"(r) : "f"(v));\n  cb = h2f(r) * 16777216.f;\n  return r;\n}\n// masked keys (past the causal diagonal) -> -inf (0xFC00): element 4 jj + e lives in register 2 jj + (e >> 1), half e & 1\nDEV void mask_h16(uint32_t (&s)[16], int base) {\n#pragma unroll\n  for (int jj = 0; jj < 8; ++jj)\n#pragma unroll\n    for (int h = 0; h < 2; ++h) {\n      const int lim = base + h;\n      uint32_t v = s[2 * jj + h];\n      if (8 * jj > lim) v = 0xFC00FC00u;\n      else if (8 * jj + 1 > lim) v = (v & 0x0000FFFFu) | 0xFC000000u;  // only the pair\'s upper key (the low half is the row\'s own key) is masked\n      s[2 * jj + h] = v;\n    }\n}\n// codes: v = RN(S\' + c) on the f16 subnormal grid, negatives (and -inf) -> 0\n// JMODE 0: the code constant is the immediate 2^-24 (the scored path: a register operand here measured +16 us at t4f); 1: the runtime 2^(j-24)\ntemplate <int JMODE>\nDEV void codes16(const uint32_t (&s)[16], uint32_t (&v)[16], uint32_t cbb0, uint32_t cbb1, uint32_t kc) {\n#pragma unroll\n  for (int i = 0; i < 16; ++i) {\n    if (JMODE == 0) asm("fma.rn.relu.f16x2 %0, %1, %2, %3;\\n" : "=r"(v[i]) : "r"(s[i]), "r"(0x00010001u), "r"((i & 1) ? cbb1 : cbb0));\n    else asm("fma.rn.relu.f16x2 %0, %1, %2, %3;\\n" : "=r"(v[i]) : "r"(s[i]), "r"(kc), "r"((i & 1) ? cbb1 : cbb0));\n  }\n}\n// v5 guard: the max e4m3 magnitude byte of the gathered keys (0 = every warp\'s max was below 0x60, i.e. |k| < 32) -> the query exponent shift j\nDEV int kguard16(int kb, float ks) {\n  const int e = kb >> 3, m = kb & 7;\n  float kmax = (kb == 0) ? 30.f : ((e == 0) ? (float)m * 0.001953125f : ldexpf(1.f + 0.125f * (float)m, e - 7));\n  float bound = 537.f * ks * kmax;  // ||q\'|| <= (1 + 2^-4) x 8 sl2 ks x 8 = 67.1 ks (unit-RMS queries, e4m3-rounded), ||k|| <= 8 |k|max\n  int j = 0;\n  while (bound > 64000.f && j < 6) {\n    bound *= 0.5f;\n    ++j;\n  }\n  return j;\n}\n// e4m3 query fragments x 2^-j: exponent field minus j (elements below 2^(j - 6) flush to signed zero)\nDEV void qshift16(uint32_t (&qa)[8], int j) {\n#pragma unroll\n  for (int w = 0; w < 8; ++w) {\n    uint32_t x = qa[w], y = 0;\n#pragma unroll\n    for (int b = 0; b < 4; ++b) {\n      const uint32_t v = (x >> (8 * b)) & 0xFFu;\n      const int e = (int)((v >> 3) & 15u);\n      const uint32_t nv = (e > j) ? (v - (uint32_t)(j << 3)) : (v & 0x80u);\n      y |= nv << (8 * b);\n    }\n    qa[w] = y;\n  }\n}\n// the champion\'s cvt_hp byte order: p[4 c + q] = the low bytes of the row (q & 1) pairs of key groups jj = 4 c + 2 (q >> 1), + 1; r0 / r1 = each\n// row\'s per-thread max code pattern\nDEV void pack16(const uint32_t (&v)[16], uint32_t (&p)[8], uint32_t& r0, uint32_t& r1) {\n#pragma unroll\n  for (int c = 0; c < 2; ++c)\n#pragma unroll\n    for (int q = 0; q < 4; ++q) {\n      const int i = 8 * c + 4 * (q >> 1) + (q & 1);\n      asm("prmt.b32 %0, %1, %2, 0x6420;\\n" : "=r"(p[4 * c + q]) : "r"(v[i]), "r"(v[i + 2]));\n    }\n  r0 = umx3(umx3(v[0], v[2], v[4]), umx3(v[6], v[8], v[10]), umax2(v[12], v[14]));\n  r1 = umx3(umx3(v[1], v[3], v[5]), umx3(v[7], v[9], v[11]), umax2(v[13], v[15]));\n}\n// codes past e4m3\'s top (>= 127: 0x7F would be NaN) -> 126 (448): used only when the slow path cannot lower the frame any further\nDEV void sat16(uint32_t (&v)[16]) {\n#pragma unroll\n  for (int i = 0; i < 16; ++i) {\n    uint32_t r;\n    asm("min.u16x2 %0, %1, %2;\\n" : "=r"(r) : "r"(v[i]), "r"(0x007E007Eu));\n    v[i] = r;\n  }\n}\n// the exact first-half frame: each row\'s max score (f16x2 tree, the quad\'s shuffles), the max key at code 8 (OFF0 + DBC) like the champion\'s\n// first half, as an integer code bias; f = the frame in log2 units such that the champion\'s bnb(f) would give the same bias\nDEV void first_h16(const uint32_t (&s)[16], float& f0, float& f1, float& cb0, float& cb1, uint32_t& cbb0, uint32_t& cbb1, float cscale) {\n  uint32_t a = s[0], b = s[1];\n#pragma unroll\n  for (int i = 1; i < 8; ++i) {\n    a = hmax2(a, s[2 * i]);\n    b = hmax2(b, s[2 * i + 1]);\n  }\n  float x0 = fmaxf(h2f(a), h2f(a >> 16)), x1 = fmaxf(h2f(b), h2f(b >> 16));\n  x0 = fmaxf(x0, __shfl_xor_sync(FULLM, x0, 1));\n  x0 = fmaxf(x0, __shfl_xor_sync(FULLM, x0, 2));\n  x1 = fmaxf(x1, __shfl_xor_sync(FULLM, x1, 1));\n  x1 = fmaxf(x1, __shfl_xor_sync(FULLM, x1, 2));\n  x0 = (x0 == -INFINITY) ? 0.f : x0 * cscale;  // cscale = 2^j: the accumulator holds S\' 2^-j under the guard shift\n  x1 = (x1 == -INFINITY) ? 0.f : x1 * cscale;\n  cb0 = rintf(8.f * (PF27_OFF0 + DBC) - x0);\n  cb1 = rintf(8.f * (PF27_OFF0 + DBC) - x1);\n  cbb0 = cbias16(cb0);\n  cbb1 = cbias16(cb1);\n  f0 = (PF27_OFF + DBC) - cb0 * 0.125f;\n  f1 = (PF27_OFF + DBC) - cb1 * 0.125f;\n}\n// the slow path of one half (a code past e4m3\'s top): the champion\'s light exact frame from the f16 code max (an upper bound of the true max\n// code), the shift rounded up to whole codes, O / l rescaled, codes recomputed with the lowered bias\ntemplate <int JMODE>\nDEV void slow_h16(const uint32_t (&s)[16], uint32_t (&p)[8], float (&o)[32], float& l0, float& l1, float& f0, float& f1, float& cb0, float& cb1,\n                  uint32_t& cbb0, uint32_t& cbb1, int& c0, int& c1, uint32_t kc) {\n#pragma unroll 1\n  for (int pass = 0; pass < PF36_PASSES; ++pass) {\n    int q0 = max(c0, __shfl_xor_sync(FULLM, c0, 1)), q1 = max(c1, __shfl_xor_sync(FULLM, c1, 1));\n    q0 = max(q0, __shfl_xor_sync(FULLM, q0, 2));\n    q1 = max(q1, __shfl_xor_sync(FULLM, q1, 2));\n    float v0 = h2f((uint32_t)q0), v1 = h2f((uint32_t)q1);\n    v0 = fmaf(v0, 16777216.f * 1.0009765625f, 0.5f);\n    v1 = fmaf(v1, 16777216.f * 1.0009765625f, 0.5f);\n    v0 = (v0 > PF36_VX) ? v0 * 0.998046875f : v0;\n    v1 = (v1 > PF36_VX) ? v1 * 0.998046875f : v1;\n    const float n0 = fmaxf(0.f, ceilf(v0 - (float)(PF27_CTI - 1))), n1 = fmaxf(0.f, ceilf(v1 - (float)(PF27_CTI - 1)));  // whole codes\n    const float ob0 = cb0, ob1 = cb1;\n    cb0 -= n0;\n    cb1 -= n1;\n    cbb0 = cbias16(cb0);\n    cbb1 = cbias16(cb1);\n    const float a0 = ex2a((cb0 - ob0) * 0.125f), a1 = ex2a((cb1 - ob1) * 0.125f);  // the change the f16 grid actually holds\n#pragma unroll\n    for (int k = 0; k < 32; ++k) o[k] *= (k & 2) ? a1 : a0;\n    l0 *= a0;\n    l1 *= a1;\n    f0 = (PF27_OFF + DBC) - cb0 * 0.125f;\n    f1 = (PF27_OFF + DBC) - cb1 * 0.125f;\n    uint32_t v[16], r0, r1;\n    codes16<JMODE>(s, v, cbb0, cbb1, kc);\n    if (pass == PF36_PASSES - 1) sat16(v);  // beyond the bias grid\'s reach (|scores| of thousands of log2 units): P saturates at 448, stays finite\n    pack16(v, p, r0, r1);\n    c0 = lanemax(r0);\n    c1 = lanemax(r1);\n    if (!__any_sync(FULLM, (c0 >= 127) || (c1 >= 127))) break;\n  }\n}\n// one half-step (tile j, half H), as q_step<15>: QK(j, H) + PV(previous half) + its ones row sums in flight; the raise pending from the previous\n// tile applied first; codes under PV; the previous stage released after PV when H == 0\ntemplate <int H, bool FIRST, bool INTERIOR, int JMODE>\nDEV void q_step16(uint32_t (&s)[16], uint32_t (&p)[8], float (&o)[32], float& l0, float& l1, float& f0, float& f1, float& cb0, float& cb1,\n                  uint32_t& cbb0, uint32_t& cbb1, int& pc0, int& pc1, const uint32_t (&qa)[8], uint64_t dK0, uint64_t dV0, uint64_t dOn, uint32_t rf,\n                  uint32_t re, int& st, uint32_t& ph, int j, int pmin, int pb, int lane, uint32_t kc) {\n  constexpr int VQ = VT;  // the ring\'s V^T stage stride (PF34_VO)\n  int stc = st;\n  uint32_t phc = ph;\n  if (H == 0) {\n    PF34_ADV(stc, phc)\n    mbar_wait(rf + PF34_BO(stc), phc);\n  }\n  wgmma_fence();\n  qh0r16(s, qa, PF34D(dK0, PF34_KO(stc) + H * (4096 >> 4)));\n  qh1r16(s, qa, PF34D(dK0, PF34_KO(stc) + H * (4096 >> 4) + 2));\n  wgmma_commit();\n  if (FIRST) pv64z(o, p[0], p[1], p[2], p[3], PF34D(dV0, PF34_VO(st) + (H ? 0 : 4)));\n  else pv64(o, p[0], p[1], p[2], p[3], PF34D(dV0, PF34_VO(st) + (H ? 0 : 4)));\n  pv64(o, p[4], p[5], p[6], p[7], PF34D(dV0, PF34_VO(st) + (H ? 2 : 6)));\n  float d8[4];\n  ones2(d8, p, dOn);\n  wgmma_commit();\n  const int kb = BN * j + 64 * H;\n  float al0 = 1.f, al1 = 1.f;\n  bool rz = false;\n  if (H == 0) {\n    rz = (pc0 & 0x10000) != 0;\n    if (rz) {\n      pc0 &= 0xFFFF;\n      pc0 = max(pc0, __shfl_xor_sync(FULLM, pc0, 1));\n      pc0 = max(pc0, __shfl_xor_sync(FULLM, pc0, 2));\n      pc1 = max(pc1, __shfl_xor_sync(FULLM, pc1, 1));\n      pc1 = max(pc1, __shfl_xor_sync(FULLM, pc1, 2));\n      const float n0 = (pc0 > PF27_CTI) ? (float)(pc0 - (PF27_CTI - 1)) : 0.f, n1 = (pc1 > PF27_CTI) ? (float)(pc1 - (PF27_CTI - 1)) : 0.f;  // codes\n      const float ob0 = cb0, ob1 = cb1;\n      cb0 -= n0;\n      cb1 -= n1;\n      cbb0 = cbias16(cb0);  // cb0 / cb1 become the biases the f16 grid holds (exact below 2048 codes; coarser far beyond any real score range)\n      cbb1 = cbias16(cb1);\n      al0 = ex2a((cb0 - ob0) * 0.125f);  // the frame change actually applied to the codes (<= 0 log2 units)\n      al1 = ex2a((cb1 - ob1) * 0.125f);\n      f0 = (PF27_OFF + DBC) - cb0 * 0.125f;\n      f1 = (PF27_OFF + DBC) - cb1 * 0.125f;\n      pc0 = 0;\n      pc1 = 0;\n    }\n  }\n  wgmma_wait<1>();  // QK(j, H) done; PV(previous half) may still run\n  if (!INTERIOR && kb + 63 > pmin) mask_h16(s, pb - kb);\n  uint32_t v[16];\n  codes16<JMODE>(s, v, cbb0, cbb1, kc);\n  wgmma_wait<0>();  // PV(previous half) done: O and P free\n  fence_regs(d8);\n  l0 += d8[0];\n  l1 += d8[2];\n  if (rz) {\n    l0 *= al0;\n    l1 *= al1;\n    if (!FIRST)\n#pragma unroll\n      for (int k = 0; k < 32; ++k) o[k] *= (k & 2) ? al1 : al0;\n  }\n  if (H == 0) {\n    __syncwarp();\n    if (lane == 0) mbar_arrive(re + PF34_BO(st));\n    st = stc;\n    ph = phc;\n  }\n  uint32_t r0, r1;\n  pack16(v, p, r0, r1);\n  if (__any_sync(FULLM, ((umax2(r0, r1) + (uint32_t)(0x00010001u * (127 - PF27_CTI))) & 0xFF80FF80u) != 0u)) {\n    int c0 = lanemax(r0), c1 = lanemax(r1);\n    if (__any_sync(FULLM, (c0 >= 127) || (c1 >= 127))) slow_h16<JMODE>(s, p, o, l0, l1, f0, f1, cb0, cb1, cbb0, cbb1, c0, c1, kc);\n    pc0 = max(pc0 & 0xFFFF, c0) | (pc0 & 0x10000);\n    pc1 = max(pc1, c1);\n    if (__any_sync(FULLM, ((pc0 & 0xFFFF) > PF27_CTI) || (pc1 > PF27_CTI))) pc0 |= 0x10000;\n  }\n}\n\n// one unit\'s own tiles (the first half\'s exact frame, the half-step loop, the last PV): JMODE 0 keeps the code constant an immediate\ntemplate <int JMODE>\nDEV void run_unit16(uint32_t (&qa)[8], float (&o)[32], float& l0, float& l1, float& f0, float& f1, float& cb0, float& cb1, uint32_t& cbb0, uint32_t& cbb1,\n                    uint64_t dK0, uint64_t dV0, uint64_t dOn, uint32_t rf, uint32_t re, int& st, uint32_t& ph, const Unit& U, int tbc, int pmin, int pb,\n                    int lane, uint32_t kc, float cscale) {\n  constexpr int VQ = VT;\n    uint32_t s[16];\n    uint32_t p[8];\n    int pc0 = 0, pc1 = 0;\n    {\n      mbar_wait(rf + PF34_BO(st), ph);\n      wgmma_fence();\n      qh0r16(s, qa, PF34D(dK0, PF34_KO(st)));\n      qh1r16(s, qa, PF34D(dK0, PF34_KO(st) + 2));\n      wgmma_commit();\n      wgmma_wait<0>();\n      const int kb = BN * U.ta;\n      if (kb + 63 > pmin) mask_h16(s, pb - kb);\n      first_h16(s, f0, f1, cb0, cb1, cbb0, cbb1, cscale);\n      uint32_t v[16], r0, r1;\n      codes16<JMODE>(s, v, cbb0, cbb1, kc);\n      pack16(v, p, r0, r1);\n      pc0 = 0;  // the first half\'s frame is its own max: no raise pending\n      pc1 = 0;\n      l0 = l1 = 0.f;\n      {\n        int c0 = lanemax(r0), c1 = lanemax(r1);\n        if (__any_sync(FULLM, (c0 >= 127) || (c1 >= 127))) {  // only when the bias grid is coarser than the 23-code headroom (|cb| >= 2^15 codes)\n          float o0[32];\n#pragma unroll\n          for (int k = 0; k < 32; ++k) o0[k] = 0.f;\n          slow_h16<JMODE>(s, p, o0, l0, l1, f0, f1, cb0, cb1, cbb0, cbb1, c0, c1, kc);\n        }\n      }\n    }\n    q_step16<1, true, false, JMODE>(s, p, o, l0, l1, f0, f1, cb0, cb1, cbb0, cbb1, pc0, pc1, qa, dK0, dV0, dOn, rf, re, st, ph, U.ta, pmin, pb, lane, kc);\n    const int jm = max(U.ta + 1, min(tbc, (pmin >= 127) ? (pmin - 127) / BN + 1 : 0));\n#pragma unroll 1\n    for (int j = U.ta + 1; j < jm; ++j) {\n      q_step16<0, false, true, JMODE>(s, p, o, l0, l1, f0, f1, cb0, cb1, cbb0, cbb1, pc0, pc1, qa, dK0, dV0, dOn, rf, re, st, ph, j, pmin, pb, lane, kc);\n      q_step16<1, false, true, JMODE>(s, p, o, l0, l1, f0, f1, cb0, cb1, cbb0, cbb1, pc0, pc1, qa, dK0, dV0, dOn, rf, re, st, ph, j, pmin, pb, lane, kc);\n    }\n#pragma unroll 1\n    for (int j = jm; j < tbc; ++j) {\n      q_step16<0, false, false, JMODE>(s, p, o, l0, l1, f0, f1, cb0, cb1, cbb0, cbb1, pc0, pc1, qa, dK0, dV0, dOn, rf, re, st, ph, j, pmin, pb, lane, kc);\n      q_step16<1, false, false, JMODE>(s, p, o, l0, l1, f0, f1, cb0, cb1, cbb0, cbb1, pc0, pc1, qa, dK0, dV0, dOn, rf, re, st, ph, j, pmin, pb, lane, kc);\n    }\n    wgmma_fence();\n    pv64(o, p[0], p[1], p[2], p[3], PF34D(dV0, PF34_VO(st) + 4));\n    pv64(o, p[4], p[5], p[6], p[7], PF34D(dV0, PF34_VO(st) + 6));\n    float d8f[4];\n    ones2(d8f, p, dOn);\n    wgmma_commit();\n    wgmma_wait<0>();\n    fence_regs(d8f);\n    l0 += d8f[0];\n    l1 += d8f[2];\n    __syncwarp();\n    if (lane == 0) mbar_arrive(re + PF34_BO(st));\n    PF34_ADV(st, ph)\n}\n\n__global__ void __launch_bounds__(640, 1) fattnQ16(const __grid_constant__ FArgs a, const __grid_constant__ Maps tm) {\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  constexpr int VQ = VT;\n  const uint32_t sK = (su32(smem_raw) + 1023u) & ~1023u, sV = sK + SQ * KT, sQ = sV + SQ * VQ, sG = sQ + 8 * QT;\n  const uint32_t fullb = sG + 8 * GT, emptyb = fullb + 8 * SQ, qfullb = emptyb + 8 * SQ, qemptyb = qfullb + 16, gfullb = qemptyb + 16;\n  const uint32_t sinfo = gfullb + 16;  // 32 B of slot info, then (at +128) the 1 KB of e4m3 1.0 for the ones wgmma\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int G = gridDim.x, x = blockIdx.x;\n  const int nsg = (a.n_grp + 3) >> 2;\n  if (tid == 0) {\n    for (int i = 0; i < SQ; ++i) {\n      mbar_init(fullb + 8 * i, 1);\n      mbar_init(emptyb + 8 * i, 16);\n    }\n    for (int i = 0; i < 2; ++i) {\n      mbar_init(qfullb + 8 * i, 1);\n      mbar_init(qemptyb + 8 * i, 16);\n      mbar_init(gfullb + 8 * i, 1);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n  if (a.sched == 1 && tid == 32) q_slot(a, nsg, x, G, sinfo);\n  if (tid < 256) sts32(sinfo + 128 + 4 * tid, 0x38383838u);\n  fence_async_smem();\n  __syncthreads();\n  if (warp < 4) {\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" ::"n"(24) : "memory");\n    if (warp == 0 && lane == 0) {\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.k) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.vt) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.q) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.g) : "memory");\n      int st = 0, n = 0;\n      uint32_t ph = 0;\n      bool waited = false;\n      Unit U;\n      for (int r = 0; q_unit(a, nsg, sinfo, x, G, r, U); ++r) {\n        const int qs = r & 1;\n        if (r >= 2) mbar_wait(qemptyb + 8 * qs, ((r >> 1) - 1) & 1);\n        mbar_expect_tx(qfullb + 8 * qs, 4 * QT);\n        for (int c = 0; c < 4; ++c) tma3d(sQ + (uint32_t)((4 * qs + c) * QT), &tm.q, qfullb + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0 + 8 * c);\n        mbar_expect_tx(gfullb + 8 * qs, 4 * GT);\n        for (int c = 0; c < 4; ++c) tma3d(sG + (uint32_t)((4 * qs + c) * GT), &tm.g, gfullb + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0 + 8 * c);\n        if (!waited) {\n          pdl_wait();\n          waited = true;\n        }\n        for (int j = U.ta; j < U.tb; ++j) {\n          if (n >= SQ) mbar_wait(emptyb + 8 * st, ph ^ 1);\n          const int kb = BN * j;\n          mbar_expect_tx(fullb + 8 * st, KT + VT);\n          tma3d(sK + st * KT, &tm.k, fullb + 8 * st, 0, U.h, U.b * a.WDP + kb);\n          tma2d(sV + st * VQ, &tm.vt, fullb + 8 * st, kb, (U.b * a.Hkv + U.h) * 64);\n          ++n;\n          if (++st == SQ) { st = 0; ph ^= 1; }\n        }\n      }\n      if (!waited) pdl_wait();\n    }\n    return;\n  }\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(PFQ_REG) : "memory");\n  const int cw = __shfl_sync(FULLM, warp - 4, 0);\n  const int c = cw >> 2, w = cw & 3;\n  const int g = lane >> 2, t = lane & 3;\n  const float vsc = __ldg(a.vs), ksv = __ldg(a.ks);\n  const uint64_t dK0 = desc64(sK), dV0 = desc128(sV);\n  const uint32_t rf = fullb, re = emptyb;\n  const int R0 = 16 * w + g;\n  uint32_t dOnL = (((sinfo + 128) & 0x3FFFF) >> 4) | (8u << 16);\n  asm volatile("" : "+r"(dOnL));\n  const uint64_t dOn = (uint64_t)dOnL | (16ull << 32);\n  int st = 0;\n  uint32_t ph = 0;\n#if PF1058_GUARD == 1 || PF1058_GUARD == 3\n  int jq = -1;                  // v5 guard: the query exponent shift, read once from the gather\'s key byte max (after griddepcontrol.wait)\n  uint32_t kc = 0x00010001u;    // the code fma constant 2^(jq - 24) in both halves\n  float cscale = 1.f;           // 2^jq\n#elif PF1058_GUARD == 2\n  int jq = -1;                  // lab bisect build only: the guard\'s wait / load / shift, but the code constant stays an immediate\n  constexpr uint32_t kc = 0x00010001u;\n  float cscale = 1.f;\n#else\n  constexpr int jq = 0;         // lab bisect build only (PF1058_GUARD=0): no guard, v4\'s arithmetic\n  constexpr uint32_t kc = 0x00010001u;\n  constexpr float cscale = 1.f;\n#endif\n  Unit U;\n  for (int r = 0; q_unit(a, nsg, sinfo, x, G, r, U); ++r) {\n    const int qs = r & 1;\n    Unit Uc = U;\n    Uc.i0 += 8 * c;\n    Uc.pmin += 8 * c;\n    const int pmin = Uc.pmin;\n    const int tbc = min(U.tb, (pmin + 8 + BN - 1) >> 7);  // this warpgroup\'s own last tile + 1\n    const int pb = pmin + 2 * w - 2 * t;\n    float o[32];\n    float f0 = -INFINITY, f1 = -INFINITY, l0 = 0.f, l1 = 0.f, cb0 = 0.f, cb1 = 0.f;\n    uint32_t cbb0 = 0u, cbb1 = 0u;\n    mbar_wait(qfullb + 8 * qs, (r >> 1) & 1);\n    uint32_t qa[8];\n    pf34_qload(qa, sQ + (uint32_t)((4 * qs + c) * QT), w, lane);\n    if (U.ta < tbc) {\n#if PF1058_GUARD == 1\n      if (jq < 0) {  // the gather (this grid\'s PDL primary) wrote the key byte max before completing; the first K/V stage below cannot be ready earlier\n        pdl_wait();\n        jq = kguard16((int)ld_acquire((const unsigned*)a.kmax), ksv);\n        kc = 0x00010001u << jq;\n        cscale = (float)(1 << jq);\n      }\n      if (jq > 0) qshift16(qa, jq);\n#elif PF1058_GUARD == 2\n      if (jq < 0) {  // lab bisect: as 1, but kc stays the immediate (j > 0 would be wrong here)\n        pdl_wait();\n        jq = kguard16((int)ld_acquire((const unsigned*)a.kmax), ksv);\n        cscale = (float)(1 << jq);\n      }\n      if (jq > 0) qshift16(qa, jq);\n#elif PF1058_GUARD == 3\n      if (jq < 0) {  // lab bisect: no wait, no load; the runtime constant from the scale alone\n        jq = kguard16(0, ksv);\n        kc = 0x00010001u << jq;\n        cscale = (float)(1 << jq);\n      }\n      if (jq > 0) qshift16(qa, jq);\n#endif\n      if (jq == 0) run_unit16<0>(qa, o, l0, l1, f0, f1, cb0, cb1, cbb0, cbb1, dK0, dV0, dOn, rf, re, st, ph, U, tbc, pmin, pb, lane, kc, cscale);\n      else run_unit16<1>(qa, o, l0, l1, f0, f1, cb0, cb1, cbb0, cbb1, dK0, dV0, dOn, rf, re, st, ph, U, tbc, pmin, pb, lane, kc, cscale);\n    } else {\n#pragma unroll\n      for (int k = 0; k < 32; ++k) o[k] = 0.f;\n    }\n    for (int j = max(U.ta, tbc); j < U.tb; ++j) {\n      mbar_wait(rf + PF34_BO(st), ph);\n      __syncwarp();\n      if (lane == 0) mbar_arrive(re + PF34_BO(st));\n      PF34_ADV(st, ph)\n    }\n    if (U.role == 1) sk_write(a, 4 * x + c, o, f0, f1, l0, l1, R0, t, lane);\n    else if (U.role == 2) q_merge(a, x, c, U.sfirst, (int)lds32(sinfo + 24), (int)lds32(sinfo + 28), o, f0, f1, l0, l1, R0, t, lane, w);\n    mbar_wait(gfullb + 8 * qs, (r >> 1) & 1);\n    if (U.role != 1) epilogue(a, Uc, o, l0, l1, sG + (uint32_t)((4 * qs + c) * GT) + (uint32_t)(R0 * 128 + 4 * t), w, g, t, vsc);\n    fence_async_smem();\n    __syncwarp();\n    if (lane == 0) mbar_arrive(qemptyb + 8 * qs);\n  }\n}\n}  // namespace pf27\n\n\n\n#ifndef PF27_KERNELS_ONLY\nstatic PFN_cuTensorMapEncodeTiled_v12000 pf27_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    void* ptr = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q));\n    TORCH_CHECK(ptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);\n  }\n  return fn;\n}\nstatic void pf27_map(CUtensorMap* m, void* base, int rank, const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,\n                     CUtensorMapSwizzle sw) {\n  const cuuint32_t estr[3] = {1, 1, 1};\n  CUresult r = pf27_encode()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, base, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,\n                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);\n}\nstatic void pf27_vt_map(CUtensorMap* m, const torch::Tensor& vt, int box_rows) {\n  const int64_t WDP = vt.size(3);\n  const cuuint64_t dims[2] = {(cuuint64_t)WDP, (cuuint64_t)(vt.size(0) * vt.size(1) * 64)};\n  const cuuint64_t strides[1] = {(cuuint64_t)WDP};\n  const cuuint32_t box[2] = {pf27::BN, (cuuint32_t)box_rows};\n  pf27_map(m, vt.data_ptr(), 2, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);\n}\nstatic size_t pf27_smem_a() { return (size_t)(PF27_DB == 2 ? 9 * 1024 : 0) + (PF27_TC ? 1088 : 0) + 6 * pf27::SA * 8192 + 6 * pf27::QT + 6 * pf27::GT + 8 * (6 * pf27::SA + 18) + 96 + 1024; }\n\nstatic size_t pf27_smem_q(int mode) { return (size_t)pf27::SQ * (mode == 14 ? 17408 : 16384) + 8 * pf27::QT + 8 * pf27::GT + 16 * pf27::SQ + 48 + 128 + 1024 + 1024; }\ntemplate <typename K>\nstatic void pf27_launch(K kern, size_t smem, int G, int threads, const pf27::FArgs& a, const pf27::Maps& m, int pdl) {\n  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(G);\n  cfg.blockDim = dim3(threads);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, a, m));\n}\n\n// kind 0 = fattnA (3 consumer warpgroups), 1 = fattnP (2); sched 0 snake, 1 stream-K\nvoid pf27_attn(torch::Tensor q8, torch::Tensor kd, torch::Tensor vt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor gate,\n               torch::Tensor out, torch::Tensor part, torch::Tensor flags, int64_t L, int64_t kind, int64_t npoly, int64_t sched, double sl2,\n               double eps, int64_t grid, int64_t pdl, torch::Tensor kmaxw) {\n  TORCH_CHECK(kmaxw.dtype() == torch::kInt32 && kmaxw.numel() == 1, "kmaxw int32 [1]");\n  pf27::FArgs a;\n  a.B = (int)kd.size(0);\n  a.WDP = (int)kd.size(1);\n  a.Hkv = (int)kd.size(2);\n  a.L = (int)L;\n  a.n_grp = (int)((L + 7) / 8);\n  a.n_items = a.B * a.Hkv * a.n_grp;\n  a.sched = (int)sched;\n  const int64_t T = (int64_t)a.B * L, hq = 8 * a.Hkv;\n  TORCH_CHECK(kd.dim() == 4 && kd.size(3) == 64 && kd.is_contiguous(), "kd [B, WDP, Hkv, 64]");\n  TORCH_CHECK(vt.dim() == 4 && vt.size(0) == a.B && vt.size(1) == a.Hkv && vt.size(2) == 64 && vt.size(3) == a.WDP && vt.is_contiguous(), "vt");\n  TORCH_CHECK(a.WDP % 128 == 0, "WDP");\n  TORCH_CHECK(q8.size(0) == T && q8.size(1) == hq && q8.size(2) == 64 && q8.is_contiguous(), "q8 [T, Hq, 64]");\n  TORCH_CHECK(gate.dim() == 2 && gate.size(0) == T && gate.size(1) == hq * 64 && gate.stride(1) == 1 && (gate.stride(0) * 2) % 16 == 0 &&\n              ((uintptr_t)gate.data_ptr() & 15) == 0 && gate.element_size() == 2, "gate bf16 [T, Hq * 64], 16-byte aligned rows");\n  TORCH_CHECK(out.dim() == 2 && out.size(0) == T && out.size(1) == hq * 64 && out.is_contiguous(), "out");\n  TORCH_CHECK(seq.dtype() == torch::kInt32 && seq.numel() == a.B, "seq");\n  const int NWG = kind == 0 ? 3 : 2;  // kind 0: fattnA; 1: fattnP; 2: fattnP LEAN\n  int G;\n  if (sched == 1) {\n    G = (int)grid;\n    TORCH_CHECK(part.numel() >= (int64_t)NWG * G * 64 * pf27::PW && flags.numel() >= NWG * G, "stream-K workspaces");\n  } else {\n    G = (int)std::min<int64_t>(grid, (a.n_items + NWG - 1) / NWG);\n  }\n  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());\n  a.part = part.data_ptr<float>();\n  a.flags = reinterpret_cast<unsigned*>(flags.data_ptr<int>());\n  a.seq = seq.data_ptr<int>();\n  a.ks = ks.data_ptr<float>();\n  a.vs = vs.data_ptr<float>();\n  a.sl2 = (float)sl2;\n  a.eps = (float)eps;\n  a.kmax = kmaxw.data_ptr<int>();\n  pf27::Maps m;\n  {\n    const cuuint64_t dims[3] = {64, (cuuint64_t)a.Hkv, (cuuint64_t)a.B * a.WDP};\n    const cuuint64_t strides[2] = {64, (cuuint64_t)a.Hkv * 64};\n    const cuuint32_t box[3] = {64, 1, pf27::BN};\n    pf27_map(&m.k, kd.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_64B);\n  }\n  pf27_vt_map(&m.vt, vt, 64);\n  {\n    const cuuint64_t dims[3] = {64, (cuuint64_t)hq, (cuuint64_t)T};\n    const cuuint64_t strides[2] = {64, (cuuint64_t)hq * 64};\n    const cuuint32_t box[3] = {64, 8, 8};\n    pf27_map(&m.q, q8.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_64B);\n  }\n  {\n    const cuuint64_t dims[3] = {128, (cuuint64_t)hq, (cuuint64_t)T};\n    const cuuint64_t strides[2] = {128, (cuuint64_t)gate.stride(0) * 2};\n    const cuuint32_t box[3] = {128, 8, 8};\n    pf27_map(&m.g, gate.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);\n  }\n  if (kind == 7 || kind == 8) {  // PFT-013 fattnQ: 4 consumer warpgroups on one shared ring, 256 rows (4 groups) per unit; 8: PFT-1058 fattnQ16\n    const int nsg = (a.n_grp + 3) / 4;\n    a.n_items = a.B * a.Hkv * nsg;\n    int GQ;\n    if (sched == 1) {\n      GQ = (int)grid;\n      TORCH_CHECK(part.numel() >= (int64_t)4 * GQ * 64 * pf27::PW && flags.numel() >= 4 * GQ, "fattnQ stream-K workspaces");\n    } else {\n      GQ = (int)std::min<int64_t>(grid, a.n_items);\n    }\n    if (kind == 8) pf27_launch(pf27::fattnQ16, pf27_smem_q(15), GQ, 640, a, m, (int)pdl);\n    else pf27_launch(pf27::fattnQ<15>, pf27_smem_q(15), GQ, 640, a, m, (int)pdl);\n    return;\n  }\n  if (kind == 0 && npoly == 0) { pf27_launch(pf27::fattnA<0>, pf27_smem_a(), G, 512, a, m, (int)pdl); return; }\n  TORCH_CHECK(false, "pf27_attn: kind not built into this extension");\n}\n\nvoid pf27_gather(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor kd, torch::Tensor vt, int64_t L,\n                 torch::Tensor kmaxw) {\n  TORCH_CHECK(kmaxw.dtype() == torch::kInt32 && kmaxw.numel() == 1, "kmaxw int32 [1]");\n  const int B = (int)seq.size(0);\n  const int WDP = (int)kd.size(1);\n  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.size(-2) == 2 && kc.size(-1) == 64, "pools [pages, page, 2, 64]");\n  TORCH_CHECK(kd.size(0) == B && kd.size(2) == 2 && WDP % 128 == 0 && vt.size(3) == WDP, "kd / vt");\n  TORCH_CHECK(pt.dtype() == torch::kInt32 && pt.is_contiguous() && seq.dtype() == torch::kInt32, "pt / seq int32");\n  const int page = (int)kc.size(1), cpr = WDP / 128;\n  CUtensorMap m;\n  pf27_vt_map(&m, vt, 128);\n  pf27::gwin<<<B * cpr, 256, 32768 + 1024, at::cuda::getCurrentCUDAStream()>>>(\n      (const uint4*)kc.data_ptr(), (const uint4*)vc.data_ptr(), pt.data_ptr<int>(), (int)pt.size(1), page, seq.data_ptr<int>(), (int)L,\n      1 << 30, (uint4*)kd.data_ptr(), WDP, cpr, m, kmaxw.data_ptr<int>());\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n#endif\n'
_PF29_EXT = {}
_PF29_LOCK = threading.Lock()
PF29_MODE = 2            # PFT-003: fattnA on every full layer (PFT-001's dispatch); 0: off (pf_v12's FA3 chain on every full layer); 1: the shape rule below; 2: lab only: the kernel on EVERY full layer with the model's geometry
PF29_SK_MIN_CTX = 2048   # INTEGRATE-1 (PFT-001 verifier repair; was 16384): stream-K from this many cached keys (page-table width x page size - q_len); the snake order below (items of a few tiles make the stream-K slots uneven)
PF29_MIN_T = 256         # INTEGRATE-1: below this many tokens (B x q_len) a full layer keeps FA3 (shapes only; fattnA's persistent schedules lose there: q_len 1 +66%, 64 +4..9%, 128 +2..5%; T 753 / 3012 / 16384 unchanged)
PF29_BIG_L = 8192        # q_len from which the kernel takes a full layer at any context (first turn: 16384; ctx 0 uses the snake order)
PF29_SMALL_T = (512, 1024)  # tokens range (one request: q_len) in which it takes a full layer with ctx >= PF29_SK_MIN_CTX (turn 1: 753); T 3012 (turn 4) stays on FA3
PF29_CAP_ROWS = 1 << 20  # largest B x WDP the per-call dense copies may have (2 x 128 B per row: 256 MiB)
PF13_ON = True          # PFT-013: fattnQ (kind 7) on full layers whose shapes give it enough work (below); fattnA (kind 0) otherwise
PF13_MIN_ITEMS = 125     # super-items (B x 2 KV heads x ceil(ceil(q_len / 8) / 4)): ~1 per SM; fewer and long (B 1-2 at ctx 80K-160K) is a stream-K tail (t1f -1.4%)
PF13_MIN_STAGES = 64     # 128-key stages per CTA (shapes only: the page-table width x page size as every request's context); small grids lose 12-22%
PF29_FLAGS_CU = ["-O3", "-gencode=arch=compute_90a,code=sm_90a"]
PF1113_ON = True        # PFT-1113: wattn16 (FP16-accumulated QK^T) on sliding layers
PF1113_MAX_KS = 2.0  # for 0 < kv_scale <= this: with |k| < 32 (the guard) the FP16 scores stay below 537 x 2 x 32 < 65504
PF1058_ON = True        # PFT-1058: fattnQ16 (FP16-accumulated QK^T, official rules of Nov 3) instead of fattnQ<15> on full layers
PF1058_MIN_ITEMS = 48  # super-items from which fattnQ16 takes a full layer (shapes only): 48 = t1f (fattnQ16 218.8 us vs fattnA 263.3, call6b)
PF1058_MAX_KS = 4.0  # ... for 0 < kv_scale <= this (config only): the folded e4m3 queries stay well inside e4m3's range


# PF-033 (c): a wave-aware rule for FULL layers. FA3 (pack-GQA, 192 packed rows per tile) runs batch x 2 KV heads x ceil(q_len / PF33_FA3_QPOS) tiles on the SMs in waves; when the last
# wave is mostly empty (fill = tiles / (waves x SMs) below PF33_FILL_MAX) the persistent kernel is faster (PF-029: -14% at B 3 x 753, -19% at q_len 1024 / 2048, -6% at 4096, at ctx 80000)
# and where FA3 fills its waves (turn 4: 256 tiles = 1.94 waves, fill 0.97) FA3 stays. Only ctx >= PF29_SK_MIN_CTX (stream-K), T >= PF29_SMALL_T[0] and q_len >= PF33_FILL_MIN_L.
PF33_FILL_ON = True
PF33_FILL_MAX = 0.9
PF33_FA3_QPOS = 24
PF33_FILL_MIN_L = 256


def _pf33_fa3_fill(batch, length, sms):
    """How well FA3's tiles fill their waves of SMs: tiles / (waves x sms), shapes only."""
    tiles = batch * 2 * ((length + PF33_FA3_QPOS - 1) // PF33_FA3_QPOS)
    waves = (tiles + sms - 1) // sms
    return tiles / (waves * sms)


def _pf29_ext():
    with _PF29_LOCK:
        if "ext" not in _PF29_EXT:
            name = "pf029_fattn_" + hashlib.sha1((_PF29_CU + _PF29_CPP + " ".join(PF29_FLAGS_CU)).encode()).hexdigest()[:12]
            _PF29_EXT["ext"] = load_inline(name=name, cpp_sources=_PF29_CPP, cuda_sources=_PF29_CU, functions=["pf27_attn", "pf27_gather"],
                                           extra_cuda_cflags=PF29_FLAGS_CU, verbose=False)
    return _PF29_EXT["ext"]


def _pf29_state(dev):
    """Pure data: the stream-K flags (3 warpgroup slots per SM; zero between calls, the owners clear them) and the SM count (the persistent grid)."""
    sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
    return {"flags": torch.zeros((4 * sms,), dtype=torch.int32, device=dev), "sms": sms,
            "kmax": torch.zeros((1,), dtype=torch.int32, device=dev)}  # PFT-1058 v5: the gathered keys' max magnitude byte (zeroed by the prologue each call)


def _pf29_plan(cfg, data, qkv, state):
    """None: pf_v12's chain (PF-015 gather + FA3 + norm-gate). Else the persistent kernel's schedule: 1 stream-K, 0 snake. A full-attention layer with the model's attention
    geometry (16 q heads, 2 kv heads, head dim 64), contiguous FP8 pools, int32 page table / lengths, FP32 scales and a bf16 qkv whose gate rows are 16-byte aligned; then a rule
    on shapes only (batch, q_len, the page table's width x page size = the longest context): no value of the data decides."""
    if PF29_MODE == 0 or cfg["window"] or state is None or "pf29" not in state or abs(cfg["kv_scale"]) >= PF36_MAX_KV_SCALE:
        return None
    kc, vc, pt, cs = data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"]
    if not (cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2 and cfg["head_dim"] == 64
            and kc.dtype == PF_FP8 and vc.dtype == PF_FP8 and kc.is_contiguous() and vc.is_contiguous() and kc.dim() == 4
            and tuple(kc.shape[-2:]) == (2, 64) and tuple(vc.shape[-2:]) == (2, 64) and kc.shape[1] == vc.shape[1]
            and pt.dtype == torch.int32 and pt.dim() == 2 and pt.is_contiguous() and cs.dtype == torch.int32 and cs.is_contiguous()
            and data["k_scale"].dtype == torch.float32 and data["v_scale"].dtype == torch.float32
            and data["k_scale"].numel() == 1 and data["v_scale"].numel() == 1
            and qkv.dtype == torch.bfloat16 and qkv.stride(1) == 1 and qkv.stride(0) % 8 == 0 and qkv.data_ptr() % 16 == 0):
        return None
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    s_max = pt.shape[1] * cfg["page_size"]
    ctx = s_max - length
    if batch * ((s_max + 135 + 127) // 128 * 128) > PF29_CAP_ROWS or ctx < 0:
        return None
    sched = 1 if ctx >= PF29_SK_MIN_CTX else 0
    if tokens < PF29_MIN_T:
        return None
    if PF29_MODE == 2 or length >= PF29_BIG_L:
        return sched
    if batch == 1 and PF29_SMALL_T[0] <= tokens <= PF29_SMALL_T[1] and sched == 1:
        return 1
    if (PF33_FILL_ON and sched == 1 and tokens >= PF29_SMALL_T[0] and length >= PF33_FILL_MIN_L
            and _pf33_fa3_fill(batch, length, state["pf29"]["sms"]) < PF33_FILL_MAX):  # PF-033 (c)
        return 1
    return None


def _pf13_kind(batch, length, ctx, sms, min_items=PF13_MIN_ITEMS):
    """PFT-013: 7 = fattnQ, 0 = fattnA, from shapes only (ctx = page-table width x page size - q_len, the same bound _pf29_plan uses)."""
    if not PF13_ON:
        return 0
    nsg = ((length + 7) // 8 + 3) // 4
    items = batch * 2 * nsg
    stages = batch * 2 * sum((ctx + 32 * m + 159) // 128 for m in range(nsg))
    return 7 if (items >= min_items and stages >= PF13_MIN_STAGES * sms) else 0


def _pf29_attention(data, q8, gate, cfg, state, sched, kind16=False):
    """rmsnorm(attention) * sigmoid(gate), bf16 [T, 1024], for a full layer (after the prologue): the dense gather, then the persistent kernel (PDL) with the norm-gate fused."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    dev = q8.device
    s_max = data["page_table"].shape[1] * cfg["page_size"]
    wdp = (s_max + 135 + 127) // 128 * 128
    kd = torch.empty((batch, wdp, 2, 64), dtype=PF_FP8, device=dev)
    vt = torch.empty((batch, 2, 64, wdp), dtype=PF_FP8, device=dev)
    sms, flags, kmaxw = state["pf29"]["sms"], state["pf29"]["flags"], state["pf29"]["kmax"]
    kind = _pf13_kind(batch, length, s_max - length, sms)
    if kind16:
        kind = 8  # PFT-1058: fattnQ16 on the fold-carrying queries (from PF1058_MIN_ITEMS super-items: it beats fattnA at 48, t1f)
    part = torch.empty(((4 if kind >= 7 else 3) * sms * 64 * 66 if sched == 1 else 1,), dtype=torch.float32, device=dev)
    out = torch.empty((tokens, 16 * 64), dtype=torch.bfloat16, device=dev)
    ext = _pf29_ext()
    ext.pf27_gather(data["k_cache"], data["v_cache"], data["page_table"], data["cache_seqlens"], kd, vt, length, kmaxw)
    ext.pf27_attn(q8.view(tokens, 16, 64), kd, vt, data["cache_seqlens"], data["k_scale"], data["v_scale"], gate, out, part, flags, length, kind, 0, sched,
                  cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634, PF_RMS_EPS, sms, 1, kmaxw)
    return out


def _pf29_warm(dev, state):
    """Load both kernels (and set their shared-memory attribute) on tiny synthetic tensors, both schedules, before any graph capture; leaves the flags at zero."""
    ext = _pf29_ext()
    sms, flags = state["pf29"]["sms"], state["pf29"]["flags"]
    for batch, length, ctx, page in ((1, 64, 300, 1), (2, 40, 3000, 64)):
        tokens = batch * length
        pages = (ctx + length + page - 1) // page + 1
        kc = torch.zeros((batch * pages, page, 2, 64), dtype=PF_FP8, device=dev)
        vc = torch.zeros((batch * pages, page, 2, 64), dtype=PF_FP8, device=dev)
        pt = torch.arange(batch * pages, dtype=torch.int32, device=dev).view(batch, pages)
        cs = torch.full((batch,), ctx + length, dtype=torch.int32, device=dev)
        q8 = torch.zeros((tokens, 16, 64), dtype=PF_FP8, device=dev)
        qkv = torch.zeros((tokens, 2304), dtype=torch.bfloat16, device=dev)
        one = torch.ones((), dtype=torch.float32, device=dev)
        wdp = (pages * page + 135 + 127) // 128 * 128
        kd = torch.empty((batch, wdp, 2, 64), dtype=PF_FP8, device=dev)
        vt = torch.empty((batch, 2, 64, wdp), dtype=PF_FP8, device=dev)
        part = torch.empty((4 * sms * 64 * 66,), dtype=torch.float32, device=dev)
        out = torch.empty((tokens, 1024), dtype=torch.bfloat16, device=dev)
        for sched in (1, 0):
            for kind in (0, 7, 8):  # PFT-013: fattnQ too (its shared-memory attribute set before any capture); PFT-1058: fattnQ16
                ext.pf27_gather(kc, vc, pt, cs, kd, vt, length, state["pf29"]["kmax"])
                ext.pf27_attn(q8, kd, vt, cs, one, one, qkv[:, 1280:], out, part, flags, length, kind, 0, sched, 1.0, PF_RMS_EPS, sms, 1, state["pf29"]["kmax"])
    torch.cuda.synchronize()
    flags.zero_()
    torch.cuda.synchronize()



######################################################################################################################
# SECTION: PFT-046 the large-scale fallback: query projection fused with its QK-norm, stable all-key attention
######################################################################################################################
# Outside a conservative kv_scale window the softmax is so sharp that the bf16 rounding of the raw query projection (before its norm) moves the routing past the
# rules' 0.05, and the fast attention kernels' frames leave their windows. Config-selected, so the default scale never launches a kernel of this section.
#   pf46_query: q, k, v = x @ W (bf16 operands, FP32 accumulation) -> per-head RMSNorm -> RoPE on sliding layers, all inside one kernel; only bf16 normalized queries and the new FP8 rows leave it.
#   pf46_attn:  every key of the window / context, read from the paged FP8 pool (k_scale / v_scale applied), FP32 logits, softmax statistics and weighted sums,
#               per-head RMSNorm x sigmoid(gate) fused, bf16 out. No workspace outside the kernel's own shared memory: statistics reset per block.
_PF46_CPP = ("void pf46_query(torch::Tensor x, torch::Tensor w, torch::Tensor q, torch::Tensor pos, torch::Tensor cs, torch::Tensor kc, torch::Tensor vc, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double eps, double factor, int64_t rope);\n"
             "void pf46_attn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, "
             "torch::Tensor gate, torch::Tensor out, int64_t length, int64_t page, int64_t window, double sm, double eps);")
_PF46_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#define PF46_QTH 64    // one thread per output column of a (token, q head)
#define PF46_ATH 128   // attention: keys dealt to threads, 7 blocks per SM fit the shared memory below

__global__ void __launch_bounds__(PF46_QTH)
pf46_query_k(const uint32_t* __restrict__ x, long xs_u32, const uint32_t* __restrict__ w, long ws_u32, __nv_bfloat16* __restrict__ q, const int64_t* __restrict__ pos,
             const float* __restrict__ cs, uint8_t* __restrict__ kc, uint8_t* __restrict__ vc, const int64_t* __restrict__ loc, const float* __restrict__ ksp, const float* __restrict__ vsp,
             float eps, float factor, int rope) {
  __shared__ float raw[PF46_QTH];
  __shared__ float rstd_s;
  const int d = threadIdx.x;
  const long t = blockIdx.x / 20;
  const int h = blockIdx.x - (int)t * 20;  // the qkv row's heads: 16 q, 2 k, 2 v
  const uint32_t* xr = x + t * xs_u32;
  const uint32_t* wr = w + (h * 64 + d) * ws_u32;
  float acc = 0.f;
  for (int j = 0; j < 4096; ++j) {  // 2 bf16 per word; a bf16 is the top half of the FP32 of the same value
    const uint32_t a = xr[j], b = wr[j];
    acc = fmaf(__uint_as_float(a << 16), __uint_as_float(b << 16), acc);
    acc = fmaf(__uint_as_float(a & 0xffff0000u), __uint_as_float(b & 0xffff0000u), acc);
  }
  raw[d] = acc;
  __syncthreads();
  if (h < 18 && d == 0) {
    float ss = 0.f;
    for (int i = 0; i < PF46_QTH; ++i) ss = fmaf(raw[i], raw[i], ss);
    rstd_s = rsqrtf(ss / 64.f + eps);
  }
  __syncthreads();
  float v = raw[d];
  if (h < 18) {  // QK-norm, then RoPE on sliding layers
    const float rstd = rstd_s;
    v *= rstd;
    if (rope) {
      const int64_t p = pos[t];
      const int f = d >> 1;
      const float c = cs[p * 64 + f], s = cs[p * 64 + 32 + f];
      const float e = raw[d & ~1] * rstd, o = raw[d | 1] * rstd;
      v = (d & 1) ? e * s + o * c : e * c - o * s;
    }
  }
  if (h < 16) {
    q[(t * 16 + h) * 64 + d] = __float2bfloat16_rn(v * factor);
  } else {  // the new rows: FP32 / scale straight to E4M3 (no bf16 step: at large scales most rows sit in E4M3's subnormal range, where a double rounding moves them)
    const bool is_v = h >= 18;
    const float y = v / *(is_v ? vsp : ksp);
    const __nv_fp8x2_storage_t p = __nv_cvt_float2_to_fp8x2(make_float2(y, 0.f), __NV_SATFINITE, __NV_E4M3);
    (is_v ? vc : kc)[loc[t] * 128 + (h & 1) * 64 + d] = (uint8_t)p;
  }
}

__device__ __forceinline__ float pf46_e4m3(int b) {
  const int c = b & 0x7f, e = c >> 3, m = c & 7;
  float f;
  if (c == 0x7f) f = __uint_as_float(0x7fc00000u);
  else if (e == 0) f = (float)m * 0.001953125f;  // m / 8 x 2^-6
  else f = __uint_as_float(((uint32_t)(e + 120) << 23) | ((uint32_t)m << 20));
  return (b & 0x80) ? -f : f;
}

__global__ void __launch_bounds__(PF46_ATH)
pf46_attn_k(const __nv_bfloat16* __restrict__ q, const uint32_t* __restrict__ kc, const uint32_t* __restrict__ vc, const int32_t* __restrict__ pt, long pt_stride,
            const int32_t* __restrict__ seq, const float* __restrict__ ksp, const float* __restrict__ vsp, const __nv_bfloat16* __restrict__ gate, long gate_stride,
            __nv_bfloat16* __restrict__ out, int length, int page, int window, float sm, float eps) {
  __shared__ float lut[256];
  __shared__ float qs[64];
  __shared__ float tops[PF46_ATH];
  __shared__ float part[PF46_ATH][64];
  __shared__ float dens[PF46_ATH];
  __shared__ float res[64];
  __shared__ float glob_s[2];
  const int th = threadIdx.x;
  const long t = blockIdx.x >> 4;
  const int h = blockIdx.x & 15, kvh = h >> 3;
  const long b = t / length;
  const int pq = seq[b] + (int)(t - b * length);  // this token's position: causal inside the block
  const int first = window > 0 && pq - window + 1 > 0 ? pq - window + 1 : 0;
  const int n = pq - first + 1;
  const float ks = *ksp, vs = *vsp;
  lut[2 * th] = pf46_e4m3(2 * th);
  lut[2 * th + 1] = pf46_e4m3(2 * th + 1);
  if (th < 64) qs[th] = __bfloat162float(q[(t * 16 + h) * 64 + th]);
  __syncthreads();
  // pass 1: the largest logit of this query, so the second pass's exponentials cannot overflow or lose the winner
  float top = -__uint_as_float(0x7f800000u);
  for (int j = th; j < n; j += PF46_ATH) {
    const int p = first + j;
    const long row = (long)pt[b * pt_stride + p / page] * page + p % page;
    const uint32_t* kr = kc + row * 32 + kvh * 16;
    float l = 0.f;
    for (int wi = 0; wi < 16; ++wi) {
      const uint32_t u = kr[wi];
#pragma unroll
      for (int y = 0; y < 4; ++y) l = fmaf(qs[wi * 4 + y], lut[(u >> (8 * y)) & 255] * ks, l);
    }
    top = fmaxf(top, l * sm);
  }
  tops[th] = top;
  __syncthreads();
  if (th == 0) {
    float m = tops[0];
    for (int i = 1; i < PF46_ATH; ++i) m = fmaxf(m, tops[i]);
    glob_s[0] = m;
  }
  __syncthreads();
  const float gtop = glob_s[0];
  // pass 2: FP32 softmax statistics and weighted sums, every key
  float acc[64];
  for (int d = 0; d < 64; ++d) acc[d] = 0.f;
  float den = 0.f;
  for (int j = th; j < n; j += PF46_ATH) {
    const int p = first + j;
    const long row = (long)pt[b * pt_stride + p / page] * page + p % page;
    const uint32_t* kr = kc + row * 32 + kvh * 16;
    const uint32_t* vr = vc + row * 32 + kvh * 16;
    float l = 0.f;
    for (int wi = 0; wi < 16; ++wi) {
      const uint32_t u = kr[wi];
#pragma unroll
      for (int y = 0; y < 4; ++y) l = fmaf(qs[wi * 4 + y], lut[(u >> (8 * y)) & 255] * ks, l);
    }
    const float pr = expf(l * sm - gtop);
    den += pr;
    for (int wi = 0; wi < 16; ++wi) {
      const uint32_t u = vr[wi];
#pragma unroll
      for (int y = 0; y < 4; ++y) acc[wi * 4 + y] = fmaf(pr, lut[(u >> (8 * y)) & 255] * vs, acc[wi * 4 + y]);
    }
  }
  dens[th] = den;
  for (int d = 0; d < 64; ++d) part[th][d] = acc[d];
  __syncthreads();
  if (th < 64) {  // fixed order merge; one thread per column
    float dn = 0.f, s = 0.f;
    for (int i = 0; i < PF46_ATH; ++i) { dn += dens[i]; s += part[i][th]; }
    res[th] = s / dn;
  }
  __syncthreads();
  if (th == 0) {
    float ss = 0.f;
    for (int i = 0; i < 64; ++i) ss = fmaf(res[i], res[i], ss);
    glob_s[1] = rsqrtf(ss / 64.f + eps);
  }
  __syncthreads();
  if (th < 64) {
    const float g = __bfloat162float(gate[t * gate_stride + h * 64 + th]);
    const float sg = 1.f / (1.f + expf(-g));
    out[(t * 16 + h) * 64 + th] = __float2bfloat16_rn(res[th] * glob_s[1] * sg);
  }
}

void pf46_query(torch::Tensor x, torch::Tensor w, torch::Tensor q, torch::Tensor pos, torch::Tensor cs, torch::Tensor kc, torch::Tensor vc, torch::Tensor loc, torch::Tensor ks, torch::Tensor vs, double eps, double factor, int64_t rope) {
  pf46_query_k<<<dim3((unsigned)(x.size(0) * 20)), dim3(PF46_QTH), 0, at::cuda::getCurrentCUDAStream()>>>(
      (const uint32_t*)x.data_ptr(), x.stride(0) / 2, (const uint32_t*)w.data_ptr(), w.stride(0) / 2, (__nv_bfloat16*)q.data_ptr(), (const int64_t*)pos.data_ptr(),
      (const float*)cs.data_ptr(), (uint8_t*)kc.data_ptr(), (uint8_t*)vc.data_ptr(), (const int64_t*)loc.data_ptr(), (const float*)ks.data_ptr(), (const float*)vs.data_ptr(),
      (float)eps, (float)factor, (int)rope);
}

void pf46_attn(torch::Tensor q, torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor gate,
               torch::Tensor out, int64_t length, int64_t page, int64_t window, double sm, double eps) {
  pf46_attn_k<<<dim3((unsigned)(q.size(0) * 16)), dim3(PF46_ATH), 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)q.data_ptr(), (const uint32_t*)kc.data_ptr(), (const uint32_t*)vc.data_ptr(), (const int32_t*)pt.data_ptr(), pt.stride(0),
      (const int32_t*)seq.data_ptr(), (const float*)ks.data_ptr(), (const float*)vs.data_ptr(), (const __nv_bfloat16*)gate.data_ptr(), gate.stride(0),
      (__nv_bfloat16*)out.data_ptr(), (int)length, (int)page, (int)window, (float)sm, (float)eps);
}
"""
_PF46_EXT = {}
_PF46_LOCK = threading.Lock()
PF46_SAFE_MAX = 1.5  # a call stays on the production path only for 0 < kv_scale <= this (config only: the device scales stay authoritative for the arithmetic). Measured in lab/reports/PFT-046b: production margins reach 0.57 at 1.5, 0.66 at 2, fail from 6 and on every negative scale


def _pf46_ext():
    with _PF46_LOCK:
        if "ext" not in _PF46_EXT:
            name = "pf46_fb_" + hashlib.sha1((_PF46_CU + _PF46_CPP).encode()).hexdigest()[:12]
            _PF46_EXT["ext"] = load_inline(name=name, cpp_sources=_PF46_CPP, cuda_sources=_PF46_CU, functions=["pf46_query", "pf46_attn"],
                                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _PF46_EXT["ext"]


def _pf46_use(cfg, state):
    scale = float(cfg["kv_scale"])
    return state is not None and not 0.0 < scale <= PF46_SAFE_MAX


def _pf46_attention(data, qkv, gate, cfg, state):
    tokens, length, d = cfg["tokens"], cfg["q_len"], cfg["head_dim"]
    hq = cfg["num_q_heads"]
    rope = bool(cfg["rope_theta"])
    cos_sin = _pf_cos_sin(cfg["rope_theta"], d, qkv.device) if rope else qkv
    q = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    out = torch.empty((tokens, hq * d), dtype=torch.bfloat16, device=qkv.device)
    ext = _pf46_ext()
    ext.pf46_query(data["attn_input"].contiguous(), state["dense"]["qkv_gate"], q, data["positions"], cos_sin, data["k_cache"], data["v_cache"], data["cache_loc"],
                   data["k_scale"], data["v_scale"], PF_RMS_EPS, cfg["qk_scale_factor"], 1 if rope else 0)
    ext.pf46_attn(q, data["k_cache"], data["v_cache"], data["page_table"], data["seq_lens"], data["k_scale"], data["v_scale"], gate, out,
                  length, cfg["page_size"], cfg["window"], cfg["sm_scale"], PF_RMS_EPS)
    return out


def _pf46_warm(state, dev):
    """Load both kernels on tiny synthetic tensors, so that neither is first launched inside a graph capture."""
    ext = _pf46_ext()
    x = torch.zeros((1, PF_HIDDEN), dtype=torch.bfloat16, device=dev)
    q = torch.zeros((1, 1024), dtype=torch.bfloat16, device=dev)
    out = torch.zeros((1, 1024), dtype=torch.bfloat16, device=dev)
    pos = torch.zeros((1,), dtype=torch.int64, device=dev)
    kc = torch.zeros((1, 1, 2, 64), dtype=torch.uint8, device=dev).view(PF_FP8)
    pt = torch.zeros((1, 1), dtype=torch.int32, device=dev)
    seq = torch.zeros((1,), dtype=torch.int32, device=dev)
    one = torch.ones((), dtype=torch.float32, device=dev)
    ext.pf46_query(x, state["dense"]["qkv_gate"], q, pos, _pf_cos_sin(PF_ROPE_THETA, 64, dev), kc, kc, pos, one, one, PF_RMS_EPS, 5.4730064863875, 1)
    ext.pf46_attn(q, kc, kc, pt, seq, one, one, q, out, 1, 1, 0, 0.125, PF_RMS_EPS)
    torch.cuda.synchronize()


def _pf_attention(data, qkv, cfg, state=None):
    """SGLang's MuseSpark1xAttention between the projections (baseline.py), its prologue fused (_pf_prologue_k): bf16 [T, 1024]. PF-015: full-attention layers may read a dense gathered
    copy of the pool (state["pf15"], _pf15_dense) instead of the paged cache."""
    batch, length, tokens = cfg["batch"], cfg["q_len"], cfg["tokens"]
    hq, hkv, d = cfg["num_q_heads"], cfg["num_kv_heads"], cfg["head_dim"]
    gate = qkv[:, hq * d + 2 * hkv * d:]
    if _pf46_use(cfg, state):  # PFT-046: large scales: the fused query projection and stable attention (a config rule: the default scale never takes it)
        return _pf46_attention(data, qkv, gate, cfg, state)
    # PF-V14: the sliding layers (T <= PF28_MAX_T) leave here, before the prologue, because PF-028's kernel runs the prologue itself; full layers go on to
    # pf_v13's prologue, then PF-029's shape rule (_pf29_plan) and FA3 below
    if _pf28_use(cfg, data, state) and _pf28_ok(qkv, data, cfg, state):  # PF-028: the sliding chain with its dense-window gather beside the prologue (one kernel)
        return _pf28_attention(data, qkv, cfg, state)
    k_cache, v_cache = data["k_cache"], data["v_cache"]
    scaled = cfg["kv_scale"] != 1.0
    q8 = torch.empty((tokens, hq * d), dtype=PF_FP8, device=qkv.device)
    n_rows = tokens * (hq + 2 * hkv)
    rope = bool(cfg["rope_theta"])
    cos_sin = _pf_cos_sin(cfg["rope_theta"], d, qkv.device) if rope else qkv
    sched29 = _pf29_plan(cfg, data, qkv, state)  # PF-029: full layers where the shape rule says so: the persistent kernel (stream-K / snake), norm-gate fused
    # PFT-1058: fattnQ16 (FP16-accumulated QK^T) takes fattnQ's shapes on full layers with the default-range cache scale (config only); its queries
    # carry the softmax scale in e4m3 code units, folded by the prologue (0 = the champion's bytes)
    s_max29 = data["page_table"].shape[1] * cfg["page_size"]
    kind16 = (PF1058_ON and sched29 is not None and _pf11_ok(qkv, data, cfg) and 0.0 < float(cfg["kv_scale"]) <= PF1058_MAX_KS
              and _pf13_kind(batch, length, s_max29 - length, state["pf29"]["sms"], PF1058_MIN_ITEMS) == 7)
    w16 = _pf1113_use(cfg) and _pf11_ok(qkv, data, cfg) and _pf25_use(cfg, data, qkv, state)  # PFT-1113: wattn16 on this sliding layer
    qfold = 8.0 * cfg["sm_scale"] * cfg["qk_scale_factor"] * 1.4426950408889634 if (kind16 or w16) else 0.0
    kmaxw = state["pf29"]["kmax"] if (state is not None and "pf29" in state) else torch.zeros((1,), dtype=torch.int32, device=qkv.device)
    if _pf11_ok(qkv, data, cfg):
        _pf11_ext().pf11_prologue(qkv, q8, data["positions"], cos_sin, k_cache, v_cache, data["cache_loc"], data["k_scale"],
                                  data["v_scale"], PF_RMS_EPS, 1 if rope else 0, PF11_WARPS_SMALL if tokens < PF11_BIG_T else PF11_WARPS_BIG, qfold, kmaxw)
    else:
        block_m = 8 if tokens * (hq + hkv) < 8192 else 16
        _pf_prologue_k[(triton.cdiv(n_rows, block_m),)](
            qkv, q8, data["positions"], cos_sin, k_cache, v_cache, data["cache_loc"], data["k_scale"], data["v_scale"], PF_RMS_EPS,
            qkv.stride(0), n_rows, NUM_Q_HEADS=hq, NUM_KV_HEADS=hkv, D=d, BLOCK_M=block_m, HAS_ROPE=rope, num_warps=4)
    if _pf25_use(cfg, data, qkv, state):  # PF-025: sliding layers: the window kernel, norm-gate fused (FA3 below keeps the full layers)
        return _pf25_attention(data, q8, gate, cfg, state, w16)
    if sched29 is not None:
        return _pf29_attention(data, q8, gate, cfg, state, sched29, kind16)
    window = cfg["window"]
    descale = {}
    if scaled:
        descale = dict(k_descale=data["k_scale"].reshape(1, 1).expand(batch, hkv),
                       v_descale=data["v_scale"].reshape(1, 1).expand(batch, hkv))
    if _pf15_dense(cfg, data, state):  # PF-015: the dense scratch (gathered after the prologue above, which wrote the new rows into the pool) and FA3's TMA path: no page table
        kd, vd = _pf15_gather(data, cfg, state)
        out = flash_attn_with_kvcache(
            q=q8.view(tokens, hq, d), k_cache=kd, v_cache=vd,
            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
            window_size=(-1, -1), scheduler_metadata=data["scheduler_metadata"], **descale)
    else:
        out = flash_attn_with_kvcache(
            q=q8.view(tokens, hq, d), k_cache=k_cache, v_cache=v_cache, page_table=data["page_table"],
            cache_seqlens=data["cache_seqlens"], cu_seqlens_q=data["cu_seqlens_q"], max_seqlen_q=length,
            softmax_scale=cfg["sm_scale"] * cfg["qk_scale_factor"], causal=True,
            window_size=(window - 1, 0) if window else (-1, -1), scheduler_metadata=data["scheduler_metadata"], **descale)
    if isinstance(out, tuple):
        out = out[0]
    return rms_norm_gate(out.reshape(tokens, hq * d).to(torch.bfloat16), gate, None, head_dim=d, eps=PF_RMS_EPS,
                         has_norm=True)


def _pf_fake_input(batch, q_len, layer, ctx, dev, page=1):
    """A synthetic step of the given shape (random cache and stream; synthetic data only): prepare()'s warm-up runs every
    kernel path once on these, so lazy compiles (Triton, SGLang's JIT ops) and shape plans happen before any timed call."""
    gen = torch.Generator(device=dev).manual_seed(4242 + 64 * batch + q_len)
    tokens = batch * q_len
    seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
    max_pages = (ctx + q_len + page - 1) // page
    page_table = torch.arange(batch * max_pages, dtype=torch.int32, device=dev).view(batch, max_pages)
    positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
    pos = positions.view(batch, q_len)
    cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
    shape = (batch * max_pages, page, 2, 64)
    k_cache = torch.randn(shape, generator=gen, device=dev).to(PF_FP8)
    v_cache = torch.randn(shape, generator=gen, device=dev).to(PF_FP8)
    stream = torch.randn((tokens, PF_HIDDEN), generator=gen, device=dev)
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + PF_RMS_EPS)).to(torch.bfloat16)
    sliding = layer == "sliding"
    return {
        "stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
        "cache_seqlens": (seq + q_len).to(torch.int32),
        "cu_seqlens_q": torch.arange(0, tokens + 1, q_len, dtype=torch.int32, device=dev),
        "scheduler_metadata": None, "k_cache": k_cache, "v_cache": v_cache,
        "k_scale": torch.ones((), dtype=torch.float32, device=dev), "v_scale": torch.ones((), dtype=torch.float32, device=dev),
        "page_table": page_table, "seq_lens": seq.to(torch.int32),
        "local_start": torch.zeros((1,), dtype=torch.int32, device=dev),
        "config": {"batch": batch, "q_len": q_len, "tokens": tokens, "hidden": PF_HIDDEN, "num_q_heads": 16,
                   "num_kv_heads": 2, "head_dim": 64, "page_size": page, "window": 2048 if sliding else 0,
                   "rope_theta": PF_ROPE_THETA if sliding else 0.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125,
                   "kv_scale": 1.0, "n_experts": PF_N_EXPERTS, "top_k": PF_TOP_K, "local_experts": 32},
    }


def _pf_sgl_warm(dev):
    """Compile (or load from SGLang's JIT cache) the SGLang glue ops' kernels the layer launches, every configuration a prefill
    shape can pick: the boundary's two launch configs (T < / >= 192), the routing's two (T <= / > 2048), rms_norm_gate; and the
    RoPE table. (The layer's own Triton kernels compile in prepare()'s warm-up calls.)"""
    with torch.cuda.device(dev):
        for m in (1, 256):
            branch = torch.zeros((m, PF_HIDDEN), dtype=torch.bfloat16, device=dev)
            stream = torch.zeros((m, PF_HIDDEN), dtype=torch.float32, device=dev)
            w = torch.ones((PF_HIDDEN,), dtype=torch.bfloat16, device=dev)
            c = torch.ones((PF_HIDDEN,), dtype=torch.float32, device=dev)
            _pf_norm_residual(branch, stream, PF_POST_EPS, PF_RMS_EPS, post_norm_is_input_scale=False, post_weight=None,
                              pre_weight=w, alpha=c, beta=c)
            _pf_norm_residual(branch, stream, PF_POST_EPS, PF_RMS_EPS, post_norm_is_input_scale=True, post_weight=w,
                              pre_weight=w, alpha=c, beta=c)
        for m in (256, 4096):
            _pf_routing(torch.zeros((m, PF_N_EXPERTS), dtype=torch.float32, device=dev),
                        torch.zeros((PF_N_EXPERTS,), dtype=torch.float32, device=dev), PF_TOP_K, 1.0,
                        router_output_multiplier=PF_ROUTER_MULT, router_score_division_eps=PF_ROUTE_EPS)
        _pf_cos_sin(PF_ROPE_THETA, 64, dev)  # the RoPE table (a model constant), made once
        x = torch.zeros((8, 1024), dtype=torch.bfloat16, device=dev)
        rms_norm_gate(x, x, None, head_dim=64, eps=PF_RMS_EPS, has_norm=True)
        torch.cuda.synchronize()


# (batch, q_len, layer, ctx, page) of prepare()'s warm-up: both layers, T divisible by 16 or not, several requests, 64-token pages,
# multi-pass lane routes (T > 512), the PF-002 MoE: every kernel family the timed shapes and tests run is
# compiled or first loaded here
PF_WARM = ((1, 256, "sliding", 600, 1), (1, 256, "full", 600, 1), (1, 200, "sliding", 600, 1), (1, 200, "full", 600, 1),
           (2, 300, "sliding", 300, 1), (3, 200, "full", 300, 64), (1, 1024, "full", 0, 1), (1, 1023, "sliding", 600, 1))


def _pf_warm(state, dev):
    _PF15_FORCE[0] = True  # PF-015: the full-attention warm-up calls also run the dense path (FA3's TMA kernels and the gather are loaded here, not inside a capture)
    try:
        for batch, q_len, layer, ctx, page in PF_WARM:
            kernel_fn(_pf_fake_input(batch, q_len, layer, ctx, dev, page), state)
    finally:
        _PF15_FORCE[0] = False
    torch.cuda.synchronize()


def _pf_prepare_common(weights):
    """Everything but the experts: the dense projections (BF16, as given), the router's BF16 hi / lo split (transposed for
    torch.mm), the glue's tensors."""
    router = weights["router"].float()
    hi = router.to(torch.bfloat16)
    lo = (router - hi.float()).to(torch.bfloat16)
    return {"dense": {name: weights[name].contiguous() for name in PF_DENSE},
            "router_hi_t": hi.t().contiguous(), "router_lo_t": lo.t().contiguous(), "router_cat_t": torch.cat([hi, lo], 0).t().contiguous(),
            "glue": _pf_glue(weights)}


def prepare(weights: Weights):
    dev = weights["qkv_gate"].device
    moe_w = {"w13": weights["w13"], "w13_sf": weights["w13_sf"], "w13_gs": weights["w13_gs"], "w2": weights["w2"],
             "w2_sf": weights["w2_sf"], "w2_gs": weights["w2_gs"], "post_norm_w": weights["post_expert_norm"]}
    gen = _lane_gen(moe_w)
    lane_build = _Build(_m3_ext, gen)  # nvcc for the lane's two extensions, PF-002's extension and SGLang's JIT glue in parallel
    tail_build = _Build(_t6_ext, gen)
    sgl_build = _Build(_pf_sgl_warm, dev)
    pf3_build = _Build(pf3_prepare, dev)  # PF-003: extension + cuBLASLt plans + numeric self-check
    pf10_build = _Build(_pf10_ext)  # PF-010: the MoE aux kernels
    pf11_build = _Build(_pf11_ext)  # PF-011: the CUDA prologue
    pf15_build = _Build(_pf15_ext)  # PF-015: the dense-KV gather
    pf14_build = _Build(_pf14_ext)  # PF-014: the coalesced-store boundary kernels
    pf16_build = _Build(_pf16_ext)  # PFT-016: the s1-free boundary pair
    pf508_build = _Build(_pf508_ext)
    pf25_build = _Build(_pf25_ext)  # PF-025: the sliding layers' window attention
    pf28_build = _Build(_pf28_ext)  # PF-028: the fused prologue + gather kernel
    pf46_build = _Build(_pf46_ext)  # PFT-046: the large-scale fallback
    pf29_build = _Build(_pf29_ext)  # PF-029: the full layers' persistent attention
    pf2_build = _Build(_pf2_build, not (_pf2_fast_scales(weights["w13_sf"][:32].view(torch.uint8))
                                        and _pf2_fast_scales(weights["w2_sf"][:32].view(torch.uint8))))
    lane = _lane_prepare(moe_w, gen=gen, ext=lane_build, tail_ext=tail_build)
    lane.update(_pf_cold_copies(moe_w))
    del lane["xs"], lane["inter"]  # P3: the activation buffers are per call (_pf_lane_run)
    state = _pf_prepare_common(weights)
    state["moe"] = {"lane": lane}
    pf2_build.result()
    state["pf2"] = _pf2_prepare_moe(weights)
    _pf442_small_ext(state["pf2"]["gen"])
    state["glue"]["pre_expert_pf2"] = _pf54_apply(state["pf2"], state["glue"]["pre_expert"])  # PFT-054
    sgl_build.result()
    pf3_build.result()
    pf10_build.result()
    pf11_build.result()
    pf14_build.result()
    pf16_build.result()
    _pf11_warm(dev)
    pf15_build.result()
    _pf15_warm(dev)
    state["pf15"] = _pf15_scratch(dev)  # PF-015: the dense K / V scratch of full-attention layers
    pf508_build.result()
    pf25_build.result()
    state["pf25"] = _pf25_state(dev)  # PF-025: split flags (self-resetting) + the SM count
    _pf25_warm(dev, state)
    pf28_build.result()
    _pf28_warm(dev)
    pf29_build.result()
    state["pf29"] = _pf29_state(dev)  # PF-029: stream-K flags (self-resetting) + the SM count
    _pf29_warm(dev, state)
    pf46_build.result()
    _pf46_warm(state, dev)
    _pf_side_stream(dev)
    _pf_side_stream(dev, 1)
    _pf_warm(state, dev)
    torch.cuda.synchronize()
    return state


def _pf12_route_moe(h, data, state, tokens):
    """PF-012: the router, the routing (SGLang's float ops, + this GPU's local ids) and the MoE's route kernels on the high-priority side stream, the pooler GEMM on this one (the chain hides under
    it); returns (the MoE output y, topk_ids). tokens >= PF12_V6_MIN_T: ONE N = 512 [hi; lo] GEMM (torch.mm, FP32 out) + pf2_route_logits; below it: ONE bmm over S K-chunks of h and the router
    (FP32 partials [S, T, 512]; no split-K reduce kernel: its 512-thread CTAs cannot sit beside the single-wave pooler's resident CTAs and would land after it) + pf2_route_logits_p (the S partials
    added in a fixed order, hi and lo separately, then hi + lo)."""
    dense, glue = state["dense"], state["glue"]
    rb = _pf2_route_alloc(tokens, h.device, state["pf2"]["grid"])  # main stream, before the fork
    main, side = torch.cuda.current_stream(), _pf_side_stream(h.device)
    side.wait_stream(main)
    with torch.cuda.stream(side):
        if tokens >= PF12_V6_MIN_T:
            l512 = pf3_router512(h, state["router_cat_t"], lambda: torch.mm(h, state["router_cat_t"], out_dtype=torch.float32))  # PF-035
            topk_weights, topk_ids, local_ids = _pf2_route_logits(l512, glue["bias"], data["local_start"], state["pf2"], c0=0)
        else:
            S = PF12_CHUNKS_SMALL if tokens < PF12_SMALL_T else PF12_CHUNKS
            parts = pf3_router_bmm(h, state["router_cat_t"], S, lambda: torch.bmm(h.view(tokens, S, PF_HIDDEN // S).transpose(0, 1), state["router_cat_t"].view(S, PF_HIDDEN // S, 512),
                                                                                   out_dtype=torch.float32))  # PF-035
            topk_weights, topk_ids, local_ids = _pf2_route_logits_p(parts, glue["bias"], data["local_start"], state["pf2"])
        _pf2_route_run(local_ids, rb, state["pf2"], pdl=PF9_ROUTE_PDL)
    pooled = _pf_gemm(h, dense["pooler"])
    main.wait_stream(side)
    if not torch.cuda.is_current_stream_capturing():
        for t in (topk_weights, topk_ids, local_ids):
            t.record_stream(main)
    y = _pf2_moe(pooled, local_ids, topk_weights, state["pf2"], norm_w=glue["pre_expert_pf2"], norm_eps=PF_RMS_EPS, rb=rb)  # all-reduce: identity
    return y, topk_ids


def kernel_fn(data: Inputs, state):
    cfg = data["config"]
    tokens = cfg["tokens"]
    dense, glue = state["dense"], state["glue"]
    qkv = _pf_gemm(data["attn_input"], dense["qkv_gate"])
    att = _pf_attention(data, qkv, cfg, state)
    a = _pf_gemm(att, dense["o"])  # the all-reduce: identity
    stream = data["stream"].contiguous()
    h, s1 = _pf16_b1(a, stream, glue, tokens)  # PFT-016 (s1 = rstd1 [T] there) / PF-014 (SGLang's boundary kernel below T 192)
    if tokens >= PF2_MIN_T and (tokens >= PF12_V6_MIN_T or (PF12_CHUNKS and PF12_CHUNKS_SMALL)):  # PF-012: the merged / chunked router (its own side-stream chain; the pair path below is pf_v8's, untouched)
        y, topk_ids = _pf12_route_moe(h, data, state, tokens)
        f = _pf_gemm(y, dense["unpooler"])
        hidden, s2 = _pf16_b2(f, s1, a, stream, glue, tokens)
        return hidden, s2, topk_ids
    # the router (hi / lo GEMMs, FP32 logits), the routing and (PF-009) the MoE's route kernels on side streams, overlapping the pooler on this one
    big = tokens >= PF2_MIN_T
    rb = _pf2_route_alloc(tokens, h.device, state["pf2"]["grid"]) if big and PF9_ROUTE_SIDE else None  # main stream, before the fork
    main, side = torch.cuda.current_stream(), _pf_side_stream(h.device)
    side.wait_stream(main)
    side2 = None
    if PF9_ROUTER_SPLIT:  # the lo GEMM on its own stream: it depends only on h, like the hi GEMM
        side2 = _pf_side_stream(h.device, 1)
        side2.wait_stream(main)
    pooled = None
    if not PF9_ROUTER_FIRST:
        pooled = _pf_gemm(h, dense["pooler"])
    with torch.cuda.stream(side):
        if side2 is not None:
            with torch.cuda.stream(side2):
                lo = torch.mm(h, state["router_lo_t"], out_dtype=torch.float32)
            logits = torch.mm(h, state["router_hi_t"], out_dtype=torch.float32)
            side.wait_stream(side2)
            if not torch.cuda.is_current_stream_capturing():
                lo.record_stream(side)
            logits += lo
        else:
            logits = torch.mm(h, state["router_hi_t"], out_dtype=torch.float32)
            logits += torch.mm(h, state["router_lo_t"], out_dtype=torch.float32)
    if pooled is None:
        pooled = _pf_gemm(h, dense["pooler"])
    with torch.cuda.stream(side):
        topk_weights, topk_ids, _ = _pf_routing(logits, glue["bias"], PF_TOP_K, 1.0, router_output_multiplier=PF_ROUTER_MULT,
                                                router_score_division_eps=PF_ROUTE_EPS)
        local_ids = (topk_ids - data["local_start"]) % PF_N_EXPERTS
        if rb is not None:  # PF-009: the route needs only local_ids; it runs here, under the pooler GEMM (the join below precedes the gather)
            local_ids = _pf2_route_run(local_ids, rb, state["pf2"], pdl=PF9_ROUTE_PDL)
    main.wait_stream(side)
    if not torch.cuda.is_current_stream_capturing():
        for t in (topk_weights, topk_ids, local_ids):
            t.record_stream(main)
    if big:
        # the pre-expert RMSNorm (SGLang: F.rms_norm, effective weight 1 + w in bf16) runs inside the MoE's gather: each token's normalized
        # row goes straight to its local routes' rows (FP32 statistics, bf16 rows, as F.rms_norm)
        y = _pf2_moe(pooled, local_ids, topk_weights, state["pf2"], norm_w=glue["pre_expert_pf2"], norm_eps=PF_RMS_EPS, rb=rb)  # all-reduce: identity
    else:
        p = torch.empty_like(pooled)
        _pf_rmsnorm_k[(tokens,)](pooled, glue["pre_expert"], p, PF_RMS_EPS, H=PF_D_EXPERT, num_warps=8)
        y = _pf_experts(p, local_ids, topk_weights, state)  # the all-reduce: identity
    if tokens <= PF_SLICED_MAX_TOKENS:  # PF-033 (b): static dispatch on the token count (TASK.md's T <= 8 rule); every prefill shape (T >= 512) takes the else branch
        f = F.pad(_pf_gemm(y, dense["unpooler"][:PF_UNPOOL_SLICE]), (0, PF_HIDDEN - PF_UNPOOL_SLICE))
    else:
        f = _pf_gemm(y, dense["unpooler"])
    hidden, s2 = _pf16_b2(f, s1, a, stream, glue, tokens)
    return hidden, s2, topk_ids

PF508_MOE = True
PF508_ATTN = False

_PF508_SHARED_CU = '#undef PF25_S\n#define PF25_S 6\n\n#ifndef PF25_LOCAL_CHECK\n#include <stdint.h>\n#include <math.h>\n#include <cuda.h>\n#include <cuda_runtime.h>\n#endif\n#ifndef PF25_KERNELS_ONLY\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAException.h>\n#include <cudaTypedefs.h>\n#endif\n\n#define DEV __device__ __forceinline__\n#ifndef PF25_S\n#define PF25_S 3\n#endif\n#ifndef PF25_PREG\n#define PF25_PREG 32\n#endif\n#ifndef PF25_CREG\n#define PF25_CREG 160\n#endif\n#ifndef PF25_EPI\n#define PF25_EPI 1\n#endif\n#ifndef PF25_FRM\n#define PF25_FRM 1\n#endif\n#ifndef PF25_EARLY\n#define PF25_EARLY 1\n#endif\n#define FULLM 0xffffffffu\n// PFT-005b direct-bits P: 1 = ones-wgmma row sums waited at once, 2 = retired by the next tile\'s wait\n#ifndef PF25_DB\n#define PF25_DB 1\n#endif\n#define PF25_DBC 6.947500000f\n\nnamespace pf25 {\nconstexpr int BN = 128;     // keys per tile\nconstexpr int KT = 8192;    // K tile [128 keys][64 B] (64B swizzle)\nconstexpr int VT = 8192;    // V^T tile [64 dims][128 key slots] (128B swizzle; the 16-key slot order of the QK accumulator)\nconstexpr int QT = 4096;    // Q tile [64 rows = 8 positions x 8 q heads][64 B] (64B swizzle)\nconstexpr int GT = 8192;    // gate tile [64 rows = 8 positions x 8 q heads][64 bf16 = 128 B] (128B swizzle), loaded with the unit\'s Q tile\nconstexpr int S = PF25_S;   // ring stages per consumer warpgroup\nconstexpr int PW = 66;      // cross-CTA split partial row: O[64], m, l (FP32)\nconstexpr int PAD = 135;    // rows past a request\'s window that a tile can read (zero-filled by the gather)\nconstexpr int HB = 2048;    // in-CTA partial (NSPL 3): float4 [9][128 threads] = 18 KB in warpgroup 0\'s K ring\nconstexpr float FRAME_C = 24.f;  // FRM 1: a tile\'s P frame never sits more than 24 (log2 units) below the running max (|rescale| <= 2^24)\nstatic_assert(S * KT >= 9 * HB, "the in-CTA partial lives in warpgroup 0\'s K ring");\n\nstruct WArgs {\n  uint16_t* out;              // bf16 [T, Hq * 64]\n  float* part;                // cross-CTA split partials: [n_items][64][PW]\n  unsigned* flags;            // cross-CTA split flags: [n_items], 0 between calls (self-resetting)\n  const int* seq;             // cache_seqlens [B] (cached + L)\n  const float* ks;\n  const float* vs;\n  int B, L, Hkv, WDP, n_grp, n_items, n_units, NSPL, wl;\n  float sl2;                  // softmax scale x log2(e) (k_scale applied in-kernel)\n  float eps;                  // the norm-gate\'s RMSNorm eps\n};\nstruct Maps { CUtensorMap k, vt, q, g; };\nstruct Unit { int k, part, b, h, i0, pmin, T0, nt, ta, tb; };\n\nDEV uint32_t su32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\nDEV void mbar_init(uint32_t bar, uint32_t cnt) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" ::"r"(bar), "r"(cnt) : "memory"); }\nDEV void mbar_wait(uint32_t bar, uint32_t ph) {\n  uint32_t ok = 0;\n  while (!ok) {\n    asm volatile("{\\n .reg .pred p;\\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"\n                 : "=r"(ok) : "r"(bar), "r"(ph) : "memory");\n  }\n}\nDEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" ::"r"(bar) : "memory"); }\nDEV void mbar_expect_tx(uint32_t bar, uint32_t tx) {\n  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\\n" ::"r"(bar), "r"(tx) : "memory");\n}\nDEV void tma3d(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1, int c2) {\n  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\\n"\n               ::"r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1), "r"(c2) : "memory");\n}\nDEV void tma2d(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\\n"\n               ::"r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");\n}\nDEV void tma_store2d(const CUtensorMap* m, uint32_t src, int c0, int c1) {\n  asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], [%1];\\n" ::"l"(m), "r"(src), "r"(c0), "r"(c1)\n               : "memory");\n}\nDEV void bulk_commit() { asm volatile("cp.async.bulk.commit_group;\\n" ::: "memory"); }\nDEV void bulk_wait_read0() { asm volatile("cp.async.bulk.wait_group.read 0;\\n" ::: "memory"); }\nDEV void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\\n" ::: "memory"); }\nDEV void wgmma_fence() { asm volatile("wgmma.fence.sync.aligned;\\n" ::: "memory"); }\nDEV void wgmma_commit() { asm volatile("wgmma.commit_group.sync.aligned;\\n" ::: "memory"); }\ntemplate <int N> DEV void wgmma_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\\n" ::"n"(N) : "memory"); }\nDEV void pdl_wait() { asm volatile("griddepcontrol.wait;\\n" ::: "memory"); }\nDEV void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory"); }\nDEV uint64_t desc64(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(512 >> 4) << 32) | (2ull << 62); }\nDEV uint64_t desc128(uint32_t a) { return (uint64_t)((a & 0x3FFFF) >> 4) | (1ull << 16) | ((uint64_t)(1024 >> 4) << 32) | (1ull << 62); }\nDEV void sts128(uint32_t addr, uint4 v) {\n  asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\\n" ::"r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");\n}\nDEV void sts4f(uint32_t addr, float x, float y, float z, float w) {\n  asm volatile("st.shared.v4.f32 [%0], {%1, %2, %3, %4};\\n" ::"r"(addr), "f"(x), "f"(y), "f"(z), "f"(w) : "memory");\n}\nDEV float4 lds4f(uint32_t addr) {\n  float4 v;\n  asm volatile("ld.shared.v4.f32 {%0, %1, %2, %3}, [%4];\\n" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(addr) : "memory");\n  return v;\n}\nDEV uint32_t lds32(uint32_t addr) {\n  uint32_t v;\n  asm volatile("ld.shared.b32 %0, [%1];\\n" : "=r"(v) : "r"(addr) : "memory");\n  return v;\n}\n// 4 floats -> 4 e4m3 bytes (x0 lowest), round to nearest even, saturating\n// PFT028B_SAT: z = sat(1 - y / 512) (y = L8 + 127 - c <= 135 here, so z > 0.5); e = bits 0x80000000 - (bits(z) << 8) = FP32 Mitchell 2^(y - 127), +0 at z = 1\n// (masked keys); the native conversion rounds e to e4m3, so subnormal P codes are correctly rounded and the top code is 0x7E (satfinite)\nDEV float zsat(float s, float a, float b) {\n  float z;\n  asm("fma.rn.sat.f32 %0, %1, %2, %3;\\n" : "=f"(z) : "f"(s), "f"(a), "f"(b));\n  return z;\n}\nDEV float zexp(float z) {\n  uint32_t e;\n  asm("mad.lo.u32 %0, %1, 0xFFFFFF00, 0x80000000;\\n" : "=r"(e) : "r"(__float_as_uint(z)));\n  return __uint_as_float(e);\n}\nDEV uint32_t pk4(float x0, float x1, float x2, float x3) {\n#if PF25_DB\n  uint32_t r;\n  asm("{\\n .reg .b16 lo, hi;\\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\\n mov.b32 %0, {lo, hi};\\n}\\n"\n      : "=r"(r) : "f"(zexp(x0)), "f"(zexp(x1)), "f"(zexp(x2)), "f"(zexp(x3)));\n  return r;\n#else\n  uint32_t r;\n  asm volatile("{\\n .reg .b16 lo, hi;\\n cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\\n cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\\n"\n               " mov.b32 %0, {lo, hi};\\n}\\n"\n               : "=r"(r) : "f"(x0), "f"(x1), "f"(x2), "f"(x3));\n  return r;\n#endif\n}\nDEV void ldsm4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {\n  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\\n"\n               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr) : "memory");\n}\nDEV void stsm4(uint32_t addr, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {\n  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1, %2, %3, %4};\\n" ::"r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)\n               : "memory");\n}\nDEV float ex2a(float x) {\n  float y;\n  asm("ex2.approx.ftz.f32 %0, %1;\\n" : "=f"(y) : "f"(x));\n  return y;\n}\nDEV float rsqa(float x) {\n  float y;\n  asm("rsqrt.approx.f32 %0, %1;\\n" : "=f"(y) : "f"(x));\n  return y;\n}\n// the fast epilogue\'s reciprocal: one MUFU.RCP (PTX: max error 1 ulp over the full range; ftz: subnormal inputs / outputs flush to 0)\nDEV float rcpa(float x) {\n  float y;\n  asm("rcp.approx.ftz.f32 %0, %1;\\n" : "=f"(y) : "f"(x));\n  return y;\n}\nDEV uint32_t bf2(float lo, float hi) {  // two floats -> bf16x2 (round to nearest even), lo in the low half\n  uint32_t r;\n  asm("cvt.rn.bf16x2.f32 %0, %2, %1;\\n" : "=r"(r) : "f"(lo), "f"(hi));\n  return r;\n}\nDEV void stg_u32(void* p, uint32_t v) { asm volatile("st.global.u32 [%0], %1;\\n" ::"l"(p), "r"(v) : "memory"); }\nDEV float2 ldcg_f2(const float* p) {\n  float2 v;\n  asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];\\n" : "=f"(v.x), "=f"(v.y) : "l"(p) : "memory");\n  return v;\n}\nDEV float ldcg_f(const float* p) {\n  float v;\n  asm volatile("ld.global.cg.f32 %0, [%1];\\n" : "=f"(v) : "l"(p) : "memory");\n  return v;\n}\nDEV void stcg_f2(float* p, float x, float y) { asm volatile("st.global.cg.v2.f32 [%0], {%1, %2};\\n" ::"l"(p), "f"(x), "f"(y) : "memory"); }\nDEV void stcg_f(float* p, float x) { asm volatile("st.global.cg.f32 [%0], %1;\\n" ::"l"(p), "f"(x) : "memory"); }\nDEV unsigned ld_acquire(const unsigned* p) {\n  unsigned v;\n  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\\n" : "=r"(v) : "l"(p) : "memory");\n  return v;\n}\nDEV void red_release_add(unsigned* p, unsigned v) { asm volatile("red.release.gpu.global.add.u32 [%0], %1;\\n" ::"l"(p), "r"(v) : "memory"); }\nDEV void st_relaxed(unsigned* p, unsigned v) { asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\\n" ::"l"(p), "r"(v) : "memory"); }\nDEV void nbar_sync(uint32_t id, uint32_t n) { asm volatile("bar.sync %0, %1;\\n" ::"r"(id), "r"(n) : "memory"); }\nDEV void nbar_arrive(uint32_t id, uint32_t n) { asm volatile("bar.arrive %0, %1;\\n" ::"r"(id), "r"(n) : "memory"); }\nDEV void nsleep() { asm volatile("nanosleep.u32 32;\\n" ::: "memory"); }\n\nDEV void qk0(float (&d)[64], uint64_t adesc, uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]), "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15]), "=f"(d[16]), "=f"(d[17]), "=f"(d[18]), "=f"(d[19]), "=f"(d[20]), "=f"(d[21]), "=f"(d[22]), "=f"(d[23]), "=f"(d[24]), "=f"(d[25]), "=f"(d[26]), "=f"(d[27]), "=f"(d[28]), "=f"(d[29]), "=f"(d[30]), "=f"(d[31]), "=f"(d[32]), "=f"(d[33]), "=f"(d[34]), "=f"(d[35]), "=f"(d[36]), "=f"(d[37]), "=f"(d[38]), "=f"(d[39]), "=f"(d[40]), "=f"(d[41]), "=f"(d[42]), "=f"(d[43]), "=f"(d[44]), "=f"(d[45]), "=f"(d[46]), "=f"(d[47]), "=f"(d[48]), "=f"(d[49]), "=f"(d[50]), "=f"(d[51]), "=f"(d[52]), "=f"(d[53]), "=f"(d[54]), "=f"(d[55]), "=f"(d[56]), "=f"(d[57]), "=f"(d[58]), "=f"(d[59]), "=f"(d[60]), "=f"(d[61]), "=f"(d[62]), "=f"(d[63])\n               : "l"(adesc), "l"(bdesc) : "memory");\n}\nDEV void qk1(float (&d)[64], uint64_t adesc, uint64_t bdesc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])\n               : "l"(adesc), "l"(bdesc) : "memory");\n}\nDEV void pv64(float (&d)[32], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, {%32, %33, %34, %35}, %36, p, 1, 1;\\n}\\n"\n               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])\n               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc) : "memory");\n}\n\n\nDEV int unit_of(int s, int r, int S3) { return r * S3 + ((r & 1) ? (S3 - 1 - s) : s); }\n// the work unit of warpgroup c of CTA x in round r (false: none left). Item k = (request b, KV head h, 8 positions from i0), longest windows first.\n// NSPL 1: item = unit (snake rounds); NSPL 2: item = unit / 2, part = unit & 1, every unit in round 0; NSPL 3 (one round): warpgroups 0 / 1 of CTA x\n// take item x\'s parts 0 / 1, warpgroup 2 of CTA x takes part x & 1 of item G + x / 2. Part 0 = the item\'s first nt / 2 tiles, part 1 = the rest (the\n// causal edge). Dense row coordinates: pmin = the own key of position i0; the item\'s keys = [T0, T0 + 128 nt).\nDEV bool unit_at(const WArgs& a, int c, int x, int G, int r, Unit& U) {\n  const int k = unit_of(x, r, G);\n  if (k >= a.n_items) return false;\n  U.k = k; U.part = 0;\n  const int nbh = a.B * a.Hkv;\n  const int q = k / nbh, bh = k - q * nbh;\n  U.b = bh / a.Hkv; U.h = bh - U.b * a.Hkv;\n  U.i0 = 24 * (a.n_grp - 1 - q);\n  const int sc = a.seq[U.b] - a.L;\n  const int w0 = max(0, sc - a.wl);\n  U.pmin = sc - w0 + U.i0;\n  U.T0 = max(0, U.pmin - a.wl) & ~15;\n  U.nt = (U.pmin + 24 - U.T0 + BN - 1) / BN;\n  U.ta = 0; U.tb = U.nt;\n  return true;\n}\n\nDEV void cvt_p(const float (&s)[64], uint32_t (&p)[16]) {\n#pragma unroll\n  for (int c = 0; c < 4; ++c) {\n    p[4 * c + 0] = pk4(s[16 * c + 0], s[16 * c + 1], s[16 * c + 4], s[16 * c + 5]);\n    p[4 * c + 1] = pk4(s[16 * c + 2], s[16 * c + 3], s[16 * c + 6], s[16 * c + 7]);\n    p[4 * c + 2] = pk4(s[16 * c + 8], s[16 * c + 9], s[16 * c + 12], s[16 * c + 13]);\n    p[4 * c + 3] = pk4(s[16 * c + 10], s[16 * c + 11], s[16 * c + 14], s[16 * c + 15]);\n  }\n}\n// element 4 jj + e = (row g + 8 (e >> 1), tile key 8 jj + 2 t + (e & 1)); base = (dense position of row g) - 2 t - (tile start)\n// causal: masked iff 8 jj + (e & 1) > base + (e >> 1)   (key after the row\'s own key)\nDEV void mask_c(float (&s)[64], int base) {\n#pragma unroll\n  for (int jj = 0; jj < 16; ++jj)\n#pragma unroll\n    for (int e = 0; e < 4; ++e) s[4 * jj + e] = (8 * jj + (e & 1) > base + (e >> 1)) ? -INFINITY : s[4 * jj + e];\n}\n// window: masked iff 8 jj + (e & 1) < base + (e >> 1), base = the causal base - (W - 1)   (key older than the row\'s window)\nDEV void mask_w(float (&s)[64], int base) {\n#pragma unroll\n  for (int jj = 0; jj < 16; ++jj)\n#pragma unroll\n    for (int e = 0; e < 4; ++e) s[4 * jj + e] = (8 * jj + (e & 1) < base + (e >> 1)) ? -INFINITY : s[4 * jj + e];\n}\n// m = the running row max, f = the frame O and l are kept in (log2 units). FRM 0 (FA3 / PF-022): f = m, P quantized against the running max.\n// FRM 1: f = the tile\'s own row max (clamped to >= m - FRAME_C): every tile\'s P uses e4m3\'s whole range (P <= 2^8, no saturation); O and l are\n// rescaled by the same factor 2^(f_old - f_new) (<= 2^FRAME_C), which cancels exactly in O / l.\ntemplate <int FRM>\nDEV void max_fin(float mx0, float mx1, float& m0, float& m1, float& f0, float& f1, float& al0, float& al1, float& nb0, float& nb1, float sl2) {\n  mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 1));\n  mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 1));\n  mx0 = fmaxf(mx0, __shfl_xor_sync(FULLM, mx0, 2));\n  mx1 = fmaxf(mx1, __shfl_xor_sync(FULLM, mx1, 2));\n  if constexpr (FRM == 0) {\n    const float mn0 = fmaxf(m0, mx0 * sl2), mn1 = fmaxf(m1, mx1 * sl2);\n    const float mu0 = (mn0 == -INFINITY) ? 0.f : mn0, mu1 = (mn1 == -INFINITY) ? 0.f : mn1;\n    al0 = ex2a(m0 - mu0);\n    al1 = ex2a(m1 - mu1);\n    m0 = mn0;\n    m1 = mn1;\n    f0 = mn0;\n    f1 = mn1;\n    nb0 = 8.f - mu0;  // FA3\'s FP8 max_offset 8: P <= 2^8\n    nb1 = 8.f - mu1;\n  } else {\n    const float t0 = mx0 * sl2, t1 = mx1 * sl2;  // this tile\'s row max\n    m0 = fmaxf(m0, t0);\n    m1 = fmaxf(m1, t1);\n    const float fn0 = fmaxf(t0, m0 - FRAME_C), fn1 = fmaxf(t1, m1 - FRAME_C);  // -inf only while every key so far is masked\n    const float fu0 = (fn0 == -INFINITY) ? 0.f : fn0, fu1 = (fn1 == -INFINITY) ? 0.f : fn1;\n    al0 = ex2a(f0 - fu0);  // f = -inf before the first key: 0\n    al1 = ex2a(f1 - fu1);\n    f0 = fn0;\n    f1 = fn1;\n    nb0 = 8.f - fu0;  // max_offset 8 against the frame: P <= 2^8\n    nb1 = 8.f - fu1;\n  }\n}\n// PF-018 KIND 3 / PF-022 ORD 0: chain row max, exps in place, FP32 FADD sums over the whole tile\ntemplate <int FRM>\nDEV void sm_a(float (&s)[64], float& m0, float& m1, float& f0, float& f1, float& l0, float& l1, float& al0, float& al1, float sl2) {\n  float mx0 = fmaxf(s[0], s[1]), mx1 = fmaxf(s[2], s[3]);\n#pragma unroll\n  for (int jj = 1; jj < 16; ++jj) {\n    mx0 = fmaxf(mx0, fmaxf(s[4 * jj], s[4 * jj + 1]));\n    mx1 = fmaxf(mx1, fmaxf(s[4 * jj + 2], s[4 * jj + 3]));\n  }\n  float nb0, nb1;\n  max_fin<FRM>(mx0, mx1, m0, m1, f0, f1, al0, al1, nb0, nb1, sl2);\n#if PF25_DB\n  // PFT028B_SAT: z = sat(1 - y / 512), y = L8 + 127 - c, L8 = s sl2 + nb (<= 8 against the frame), c = 7 - DBC = 0.0525 (pk4 encodes z)\n  const float sA = sl2 * -0.001953125f, B0 = (392.f - PF25_DBC - nb0) * 0.001953125f, B1 = (392.f - PF25_DBC - nb1) * 0.001953125f;\n#pragma unroll\n  for (int i = 0; i < 64; ++i) s[i] = zsat(s[i], sA, (i & 2) ? B1 : B0);\n#else\n  float sa0 = 0.f, sa1 = 0.f, sb0 = 0.f, sb1 = 0.f;\n#pragma unroll\n  for (int i = 0; i < 64; ++i) {\n    const float e = ex2a(fmaf(s[i], sl2, (i & 2) ? nb1 : nb0));\n    s[i] = e;\n    if (i & 2) { if (i & 4) sb1 += e; else sa1 += e; }\n    else       { if (i & 4) sb0 += e; else sa0 += e; }\n  }\n  l0 = fmaf(l0, al0, sa0 + sb0);\n  l1 = fmaf(l1, al1, sa1 + sb1);\n#endif\n}\n// one tile\'s masks + softmax; kb = the tile\'s first dense row, pb = the dense position of row g - 2 t\ntemplate <int FRM>\nDEV void soft_a(float (&s)[64], float& m0, float& m1, float& f0, float& f1, float& l0, float& l1, float& al0, float& al1, float sl2, int kb, int pmin,\n                int pb, int wl) {\n  if (kb + (BN - 1) > pmin) mask_c(s, pb - kb);\n  if (kb < pmin + 7 - wl) mask_w(s, pb - kb - wl);\n  sm_a<FRM>(s, m0, m1, f0, f1, l0, l1, al0, al1, sl2);\n}\n#if PF25_DB\nDEV void ones4(float (&d)[4], const uint32_t (&p)[16], uint64_t desc) {\n  asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 0, 0;\\n"\n               "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\\n}\\n"\n               : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(p[0]), "r"(p[1]), "r"(p[2]), "r"(p[3]), "l"(desc) : "memory");\n#pragma unroll\n  for (int c = 1; c < 4; ++c)\n    asm volatile("{\\n .reg .pred p;\\n setp.ne.b32 p, 1, 0;\\n"\n                 "wgmma.mma_async.sync.aligned.m64n8k32.f32.e4m3.e4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, %8, p, 1, 1;\\n}\\n"\n                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(p[4 * c]), "r"(p[4 * c + 1]), "r"(p[4 * c + 2]), "r"(p[4 * c + 3]), "l"(desc)\n                 : "memory");\n}\nDEV void fence4(float (&d)[4]) { asm volatile("" : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])::"memory"); }\n#endif\nDEV void pv4(float (&o)[32], const uint32_t (&p)[16], uint64_t dv) {\n  pv64(o, p[0], p[1], p[2], p[3], dv);\n  pv64(o, p[4], p[5], p[6], p[7], dv + 2);\n  pv64(o, p[8], p[9], p[10], p[11], dv + 4);\n  pv64(o, p[12], p[13], p[14], p[15], dv + 6);\n}\n\ntemplate <int EPI, int FRM, int EARLY>\n__global__ void __launch_bounds__(512, 1) wattn(const __grid_constant__ WArgs a, const __grid_constant__ Maps tm) {\n  extern __shared__ __align__(1024) uint8_t smem_raw[];\n  uint8_t* smem = smem_raw + ((1024 - (su32(smem_raw) & 1023)) & 1023);\n  const uint32_t sK = su32(smem), sV = sK + S * KT, sQ = sV + S * VT, sG = sQ + 6 * QT;\n  const uint32_t fullb = sG + 6 * GT, emptyb = fullb + 24 * S, qfullb = emptyb + 24 * S, qemptyb = qfullb + 48, gfullb = qemptyb + 48;\n#if PF25_DB\n  const uint32_t onesb = (gfullb + 48 + 127) & ~127u;\n#endif\n  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;\n  const int G = gridDim.x, x = blockIdx.x;\n  if (tid == 0) {\n    for (int i = 0; i < 3 * S; ++i) {\n      mbar_init(fullb + 8 * i, 1);\n      mbar_init(emptyb + 8 * i, 12);  // one arrive per consumer warp of the ring\'s warpgroup\n    }\n    for (int i = 0; i < 6; ++i) {\n      mbar_init(qfullb + 8 * i, 1);\n      mbar_init(qemptyb + 8 * i, 4);\n      mbar_init(gfullb + 8 * i, 1);\n    }\n    asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory");\n  }\n#if PF25_DB\n  if (tid < 256) asm volatile("st.shared.b32 [%0], %1;\\n" ::"r"(onesb + 4 * tid), "r"(0x38383838u) : "memory");\n  fence_async_smem();\n#endif\n  __syncthreads();\n  // PDL: griddepcontrol.wait = the gather (and everything before it) is complete and visible. EARLY 1: only the reads of the gather\'s output (the\n  // K / V tile TMAs) wait; the first unit\'s seq decode and Q / gate TMAs read the prologue\'s q8, the GEMM\'s gate and inputs, all complete before the\n  // gather started (it is launched without PDL); warp 3 waits too, so this grid never completes before the gather.\n  if (!EARLY) pdl_wait();\n  if (warp < 4) {\n    // ------------------------------------------------------------------------------------------------ producers: warp c feeds warpgroup c\n    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\\n" ::"n"(PF25_PREG) : "memory");\n    if (warp < 3 && lane == 0) {\n      const int c = warp;\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.k) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.vt) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.q) : "memory");\n      asm volatile("prefetch.tensormap [%0];\\n" ::"l"(&tm.g) : "memory");\n      const uint32_t rK = sK, rV = sV, rQ = sQ + 2 * c * QT, rG = sG + 2 * c * GT;\n      const uint32_t rf = fullb, re = emptyb, qf = qfullb + 16 * c, qe = qemptyb + 16 * c, gf = gfullb + 16 * c;\n      int st = 0, n = 0;\n      uint32_t ph = 0;\n      bool waited = !EARLY;\n      Unit U;\n      for (int r = 0; unit_at(a, c, x, G, r, U); ++r) {\n        U.i0 += 8 * c;\n        const int qs = r & 1;\n        if (r >= 2) mbar_wait(qe + 8 * qs, ((r >> 1) - 1) & 1);  // unit r - 2 released its Q / gate slot (after its epilogue)\n        if (EARLY != 2) {  // EARLY 1: q8 is complete before the previous kernel starts\n          mbar_expect_tx(qf + 8 * qs, QT);\n          tma3d(rQ + qs * QT, &tm.q, qf + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0);\n        }\n        mbar_expect_tx(gf + 8 * qs, GT);\n        tma3d(rG + qs * GT, &tm.g, gf + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0);\n        if (!waited) {\n          pdl_wait();\n          waited = true;\n        }\n        if (EARLY == 2) {  // EARLY 2 (PF-028): q8 is written by the kernel this one follows (the fused prologue + gather): the Q tile waits for it, the gate tile (a GEMM output) does not\n          mbar_expect_tx(qf + 8 * qs, QT);\n          tma3d(rQ + qs * QT, &tm.q, qf + 8 * qs, 0, 8 * U.h, U.b * a.L + U.i0);\n        }\n        if (c == 0) for (int j = U.ta; j < U.tb; ++j) {\n          if (n >= S) mbar_wait(re + 8 * st, ph ^ 1);\n          const int kb = U.T0 + BN * j;\n          mbar_expect_tx(rf + 8 * st, KT + VT);\n          tma3d(rK + st * KT, &tm.k, rf + 8 * st, 0, U.h, U.b * a.WDP + kb);\n          tma2d(rV + st * VT, &tm.vt, rf + 8 * st, kb, (U.b * a.Hkv + U.h) * 64);\n          ++n;\n          if (++st == S) { st = 0; ph ^= 1; }\n        }\n      }\n      if (!waited) pdl_wait();\n    } else if (EARLY && warp == 3) {\n      pdl_wait();\n    }\n    return;\n  }\n\n  // -------------------------------------------------------------------------------------------------- consumers: warpgroup c = 64 rows\n  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(PF25_CREG) : "memory");\n  const int cw = __shfl_sync(FULLM, warp - 4, 0);  // warp-uniform to the compiler\n  const int c = cw >> 2, w = cw & 3;\n  const int g = lane >> 2, t = lane & 3;\n  const float sl2 = a.sl2 * __ldg(a.ks);\n  const float vsc = __ldg(a.vs);\n  const uint64_t dK0 = desc64(sK), dV0 = desc128(sV), dQ0 = desc64(sQ + 2 * c * QT);\n  const uint32_t rf = fullb, re = emptyb, qf = qfullb + 16 * c, qe = qemptyb + 16 * c, gf = gfullb + 16 * c;\n#if PF25_DB\n  const uint64_t dOn = (uint64_t)((onesb & 0x3FFFF) >> 4) | (8ull << 16) | (16ull << 32);\n#endif\n  const int R0 = 16 * w + g;  // this thread\'s rows R0, R0 + 8 of the unit\'s 64 (row = 8 x position + head)\n  const uint32_t pin = sK + (uint32_t)(32 * w + lane) * 16;  // NSPL 3 in-CTA partial slot of this thread (warpgroup 0\'s K ring)\n  int st = 0;\n  uint32_t ph = 0;\n  Unit U;\n  for (int r = 0; unit_at(a, c, x, G, r, U); ++r) {\n    U.i0 += 8 * c; U.pmin += 8 * c;\n    const int qs = r & 1;\n    const uint64_t dQ = dQ0 + (uint64_t)(qs * (QT >> 4));\n    const int pb = U.pmin + 2 * w - 2 * t;  // dense position of row g (row g + 8: + 1), minus 2 t\n    float o[32];\n#pragma unroll\n    for (int k = 0; k < 32; ++k) o[k] = 0.f;\n    float m0 = -INFINITY, m1 = -INFINITY, f0 = -INFINITY, f1 = -INFINITY, l0 = 0.f, l1 = 0.f;\n    mbar_wait(qf + 8 * qs, (r >> 1) & 1);\n    if (U.tb > U.ta) {\n      float s[64];\n      uint32_t p[16];\n      float al0, al1;\n      int kb = U.T0 + BN * U.ta;\n      mbar_wait(rf + 8 * st, ph);\n      wgmma_fence();\n      qk0(s, dQ, dK0 + (uint64_t)(st * (KT >> 4)));\n      qk1(s, dQ + 2, dK0 + (uint64_t)(st * (KT >> 4) + 2));\n      wgmma_commit();\n      wgmma_wait<0>();\n      soft_a<FRM>(s, m0, m1, f0, f1, l0, l1, al0, al1, sl2, kb, U.pmin, pb, a.wl);\n      cvt_p(s, p);\n#if PF25_DB\n      {\n        float d8[4];\n        wgmma_fence();\n        ones4(d8, p, dOn);\n        wgmma_commit();\n        wgmma_wait<0>();\n        fence4(d8);\n        l0 = fmaf(l0, al0, d8[0]);\n        l1 = fmaf(l1, al1, d8[2]);\n      }\n#endif\n#pragma unroll 1\n      for (int j = U.ta + 1; j < U.tb; ++j) {\n        int st1 = st + 1;\n        uint32_t ph1 = ph;\n        if (st1 == S) { st1 = 0; ph1 ^= 1; }\n        mbar_wait(rf + 8 * st1, ph1);\n        wgmma_fence();\n        qk0(s, dQ, dK0 + (uint64_t)(st1 * (KT >> 4)));\n        qk1(s, dQ + 2, dK0 + (uint64_t)(st1 * (KT >> 4) + 2));\n        wgmma_commit();\n        pv4(o, p, dV0 + (uint64_t)(st * (VT >> 4)));\n        wgmma_commit();\n        kb = U.T0 + BN * j;\n        wgmma_wait<1>();  // QK(j) done; PV(j-1) may still run\n        soft_a<FRM>(s, m0, m1, f0, f1, l0, l1, al0, al1, sl2, kb, U.pmin, pb, a.wl);\n        wgmma_wait<0>();  // PV(j-1) done: O and the P registers are free\n#pragma unroll\n        for (int k = 0; k < 32; ++k) o[k] *= (k & 2) ? al1 : al0;\n        __syncwarp();\n        if (lane == 0) mbar_arrive(re + 8 * st);\n        st = st1;\n        ph = ph1;\n        cvt_p(s, p);\n#if PF25_DB\n        {\n          float d8[4];\n          wgmma_fence();\n          ones4(d8, p, dOn);\n          wgmma_commit();\n          wgmma_wait<0>();\n          fence4(d8);\n          l0 = fmaf(l0, al0, d8[0]);\n          l1 = fmaf(l1, al1, d8[2]);\n        }\n#endif\n      }\n      wgmma_fence();\n      pv4(o, p, dV0 + (uint64_t)(st * (VT >> 4)));\n      wgmma_commit();\n      wgmma_wait<0>();\n      __syncwarp();\n      if (lane == 0) mbar_arrive(re + 8 * st);\n      if (++st == S) { st = 0; ph ^= 1; }\n    }\n#if !PF25_DB\n    l0 += __shfl_xor_sync(FULLM, l0, 1);\n    l1 += __shfl_xor_sync(FULLM, l1, 1);\n    l0 += __shfl_xor_sync(FULLM, l0, 2);\n    l1 += __shfl_xor_sync(FULLM, l1, 2);\n#endif\n    bool epi = true;\n    if (a.NSPL >= 2) {\n      const bool incta = (a.NSPL == 3) && (c < 2);\n      if (U.part == 0) {\n        epi = false;\n        if (incta) {  // part 0 of an in-CTA item (warpgroup 0): FP32 (O and l in frame f, f, l) into its own idle K ring, then named barrier 4\n#pragma unroll\n          for (int k4 = 0; k4 < 8; ++k4) sts4f(pin + k4 * HB, o[4 * k4], o[4 * k4 + 1], o[4 * k4 + 2], o[4 * k4 + 3]);\n          sts4f(pin + 8 * HB, f0, f1, l0, l1);\n          __threadfence_block();\n          nbar_arrive(4, 256);\n        } else {  // part 0 of a cross-CTA item: FP32 partial -> L2, then the flag (one release-add per warp)\n          float* pp = a.part + (size_t)U.k * (64 * PW);\n#pragma unroll\n          for (int r2 = 0; r2 < 2; ++r2) {\n            float* pr = pp + (R0 + 8 * r2) * PW;\n#pragma unroll\n            for (int jj = 0; jj < 8; ++jj) stcg_f2(pr + 8 * jj + 2 * t, o[4 * jj + 2 * r2], o[4 * jj + 2 * r2 + 1]);\n            if (t == 0) {\n              stcg_f(pr + 64, r2 ? f1 : f0);\n              stcg_f(pr + 65, r2 ? l1 : l0);\n            }\n          }\n          __syncwarp();\n          if (lane == 0) {\n            __threadfence();\n            red_release_add(a.flags + U.k, 1u);\n          }\n        }\n      } else if (incta) {  // part 1 of an in-CTA item (warpgroup 1, the owner): merge part 0 (first), then part 1, in FP32\n        nbar_sync(4, 256);\n        const float4 ml = lds4f(pin + 8 * HB);\n        float4 ov[8];\n#pragma unroll\n        for (int k4 = 0; k4 < 8; ++k4) ov[k4] = lds4f(pin + k4 * HB);\n        const float mm0 = fmaxf(ml.x, f0), mm1 = fmaxf(ml.y, f1);\n        const float fa0 = (ml.x == -INFINITY) ? 0.f : ex2a(ml.x - mm0), fb0 = (f0 == -INFINITY) ? 0.f : ex2a(f0 - mm0);\n        const float fa1 = (ml.y == -INFINITY) ? 0.f : ex2a(ml.y - mm1), fb1 = (f1 == -INFINITY) ? 0.f : ex2a(f1 - mm1);\n#pragma unroll\n        for (int k4 = 0; k4 < 8; ++k4) {\n          o[4 * k4 + 0] = fmaf(ov[k4].x, fa0, o[4 * k4 + 0] * fb0);\n          o[4 * k4 + 1] = fmaf(ov[k4].y, fa0, o[4 * k4 + 1] * fb0);\n          o[4 * k4 + 2] = fmaf(ov[k4].z, fa1, o[4 * k4 + 2] * fb1);\n          o[4 * k4 + 3] = fmaf(ov[k4].w, fa1, o[4 * k4 + 3] * fb1);\n        }\n        l0 = fmaf(ml.z, fa0, l0 * fb0);\n        l1 = fmaf(ml.w, fa1, l1 * fb1);\n      } else {  // part 1 of a cross-CTA item (the owner): wait for part 0\'s four warps, merge in a fixed order (part 0, then part 1)\n        float* pp = a.part + (size_t)U.k * (64 * PW);\n        if (lane == 0) {\n          while (ld_acquire(a.flags + U.k) < 4u) nsleep();\n        }\n        __syncwarp();\n#pragma unroll\n        for (int r2 = 0; r2 < 2; ++r2) {\n          const float* pr = pp + (R0 + 8 * r2) * PW;\n          const float ma = ldcg_f(pr + 64), la = ldcg_f(pr + 65);\n          const float mb = r2 ? f1 : f0, lb = r2 ? l1 : l0;\n          const float mm = fmaxf(ma, mb);\n          const float fa = (ma == -INFINITY) ? 0.f : ex2a(ma - mm), fb = (mb == -INFINITY) ? 0.f : ex2a(mb - mm);\n#pragma unroll\n          for (int jj = 0; jj < 8; ++jj) {\n            const float2 v = ldcg_f2(pr + 8 * jj + 2 * t);\n            o[4 * jj + 2 * r2] = fmaf(v.x, fa, o[4 * jj + 2 * r2] * fb);\n            o[4 * jj + 2 * r2 + 1] = fmaf(v.y, fa, o[4 * jj + 2 * r2 + 1] * fb);\n          }\n          if (r2) l1 = fmaf(la, fa, lb * fb);\n          else l0 = fmaf(la, fa, lb * fb);\n        }\n        nbar_sync(1 + c, 128);  // the warpgroup\'s four warps have read the partial\n        if (w == 0 && lane == 0) st_relaxed(a.flags + U.k, 0u);  // self-reset for the next call\n      }\n    }\n    mbar_wait(gf + 8 * qs, (r >> 1) & 1);  // the gate tile (issued with the Q tile, long landed)\n    if (epi) {\n      // epilogue: O * v_scale / l, per-head RMSNorm (FP32), * sigmoid(gate), bf16; the gate from shared memory (128B swizzle: 16-byte chunk\n      // jj of row R sits at chunk jj ^ (R & 7) = jj ^ g; the 16 loads are bank-conflict-free)\n      const uint32_t gsm = sG + (uint32_t)((2 * c + qs) * GT) + (uint32_t)(R0 * 128 + 4 * t);\n      uint32_t gv[16];\n#pragma unroll\n      for (int r2 = 0; r2 < 2; ++r2)\n#pragma unroll\n        for (int jj = 0; jj < 8; ++jj) gv[8 * r2 + jj] = lds32(gsm + (uint32_t)(r2 * 1024 + ((jj ^ g) << 4)));\n      const int hq = 8 * U.h + g;\n#pragma unroll\n      for (int r2 = 0; r2 < 2; ++r2) {\n        const int pos = U.i0 + 2 * w + r2;  // warp-uniform\n        if (pos < a.L) {\n          const size_t tok = (size_t)U.b * a.L + pos;\n          const float lr = r2 ? l1 : l0;\n          const float inv = (EPI == 1) ? vsc * rcpa(lr) : vsc / lr;\n          float xv[16];\n          float ss = 0.f;\n#pragma unroll\n          for (int jj = 0; jj < 8; ++jj) {\n            xv[2 * jj] = o[4 * jj + 2 * r2] * inv;\n            xv[2 * jj + 1] = o[4 * jj + 2 * r2 + 1] * inv;\n            ss = fmaf(xv[2 * jj], xv[2 * jj], ss);\n            ss = fmaf(xv[2 * jj + 1], xv[2 * jj + 1], ss);\n          }\n          ss += __shfl_xor_sync(FULLM, ss, 1);\n          ss += __shfl_xor_sync(FULLM, ss, 2);\n          const float rs = rsqa(ss * (1.f / 64.f) + a.eps);\n          uint16_t* op = a.out + tok * (size_t)(8 * a.Hkv * 64) + hq * 64 + 2 * t;\n#pragma unroll\n          for (int jj = 0; jj < 8; ++jj) {\n            const uint32_t gw = gv[8 * r2 + jj];\n            const float g0 = __uint_as_float(gw << 16), g1 = __uint_as_float(gw & 0xffff0000u);\n            float y0, y1;\n            if (EPI == 1) {\n              y0 = xv[2 * jj] * rs * rcpa(1.f + ex2a(-g0 * 1.4426950408889634f));\n              y1 = xv[2 * jj + 1] * rs * rcpa(1.f + ex2a(-g1 * 1.4426950408889634f));\n            } else {\n              y0 = xv[2 * jj] * rs / (1.f + ex2a(-g0 * 1.4426950408889634f));\n              y1 = xv[2 * jj + 1] * rs / (1.f + ex2a(-g1 * 1.4426950408889634f));\n            }\n            stg_u32(op + 8 * jj, bf2(y0, y1));\n          }\n        }\n      }\n    }\n    fence_async_smem();  // the generic reads of the gate slot precede the producer\'s next TMA write into it\n    __syncwarp();\n    if (lane == 0) mbar_arrive(qe + 8 * qs);\n  }\n}\n\n// the exact dense-window gather (PF-022\'s, unchanged): dense row r of request b <-> key w0 + r (w0 = max(0, cached - wl)), r < WD = cache_seqlens - w0;\n// rows [WD, WD + PAD) zero (finite bytes for every tile the attention reads); K rows -> kd [B, WDP, 2, 64]; V rows -> smem -> ldmatrix.x4.trans / PRMT /\n// stmatrix.x4 -> V^T [128 rows = (head, dim)][128 key slots] (128B swizzle, the QK accumulator\'s 16-key slot order) -> one TMA 2D store at (chunk, request)\n__global__ void __launch_bounds__(256) gwin(const uint4* __restrict__ kp, const uint4* __restrict__ vp, const int* __restrict__ pt, int pt_stride,\n                                            int page, const int* __restrict__ seqlens, int L, int wl, uint4* __restrict__ kd, int WDP, int cpr,\n                                            const __grid_constant__ CUtensorMap vtmap) {\n  pdl_trigger();  // the attention kernel may launch (its threads wait for this grid in griddepcontrol.wait)\n  extern __shared__ __align__(1024) uint8_t g_raw[];\n  uint8_t* gs = g_raw + ((1024 - (su32(g_raw) & 1023)) & 1023);\n  const uint32_t sv = su32(gs), svt = sv + 16384;\n  const int b = blockIdx.x / cpr, cb = blockIdx.x - b * cpr, c0 = cb * 128;\n  const int sq = seqlens[b], sc = sq - L, w0 = max(0, sc - wl), WD = sq - w0;\n  if (c0 >= WD + PAD) return;\n  const int tid = threadIdx.x, cc = tid & 7, warp = tid >> 5, lane = tid & 31;\n  const int* ptb = pt + (long long)b * pt_stride;\n  uint4 kv[4], vv[4];\n#pragma unroll\n  for (int i = 0; i < 4; ++i) {\n    const int r = c0 + (tid >> 3) + 32 * i;\n    kv[i] = make_uint4(0, 0, 0, 0);\n    vv[i] = make_uint4(0, 0, 0, 0);\n    if (r < WD) {\n      const int key = w0 + r;\n      const long long src = (page == 1) ? (long long)ptb[key] : (long long)ptb[key / page] * page + (key % page);\n      kv[i] = __ldg(kp + src * 8 + cc);\n      vv[i] = __ldg(vp + src * 8 + cc);\n    }\n  }\n#pragma unroll\n  for (int i = 0; i < 4; ++i) {\n    const int rl = (tid >> 3) + 32 * i;\n    kd[((long long)b * WDP + c0 + rl) * 8 + cc] = kv[i];\n    sts128(sv + rl * 128 + ((cc ^ (rl & 7)) << 4), vv[i]);\n  }\n  __syncthreads();\n  {\n    const int kg = warp & 3, hh = warp >> 2;\n    const int sm = lane >> 3, sr = lane & 7;\n    const int sn = 2 * sr + ((sm & 1) ^ (sr >> 2));\n    const uint32_t sel0 = ((lane >> 2) < 4) ? 0x6420u : 0x7531u, sel1 = sel0 ^ 0x1111u;\n#pragma unroll\n    for (int dg = 0; dg < 4; ++dg) {\n      uint32_t r0, r1, r2, r3;\n      ldsm4t(sv + (uint32_t)(32 * kg + lane) * 128u + ((uint32_t)((4 * hh + dg) ^ (lane & 7)) << 4), r0, r1, r2, r3);\n      const int row = 64 * hh + 16 * dg + sn, chunk = 2 * kg + (sm >> 1);\n      stsm4(svt + (uint32_t)row * 128u + ((uint32_t)(chunk ^ (row & 7)) << 4), __byte_perm(r0, r1, sel0), __byte_perm(r0, r1, sel1),\n            __byte_perm(r2, r3, sel0), __byte_perm(r2, r3, sel1));\n    }\n  }\n  fence_async_smem();\n  __syncthreads();\n  if (tid == 0) {\n    tma_store2d(&vtmap, svt, c0, b * 128);\n    bulk_commit();\n    bulk_wait_read0();\n  }\n}\n}  // namespace pf25\n\n#ifdef PF25_LOCAL_CHECK\ntemplate __global__ void pf25::wattn<1, 0, 0>(const pf25::WArgs, const pf25::Maps);\ntemplate __global__ void pf25::wattn<1, 1, 1>(const pf25::WArgs, const pf25::Maps);\ntemplate __global__ void pf25::wattn<2, 0, 0>(const pf25::WArgs, const pf25::Maps);\n#endif\n\n#ifndef PF25_KERNELS_ONLY\nstatic PFN_cuTensorMapEncodeTiled_v12000 pf25_encode() {\n  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;\n  if (!fn) {\n    void* ptr = nullptr;\n    cudaDriverEntryPointQueryResult q;\n    C10_CUDA_CHECK(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &ptr, 12000, cudaEnableDefault, &q));\n    TORCH_CHECK(ptr && q == cudaDriverEntryPointSuccess, "cuTensorMapEncodeTiled unavailable");\n    fn = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(ptr);\n  }\n  return fn;\n}\nstatic void pf25_map(CUtensorMap* m, void* base, int rank, const cuuint64_t* dims, const cuuint64_t* strides, const cuuint32_t* box,\n                     CUtensorMapSwizzle sw) {\n  const cuuint32_t estr[3] = {1, 1, 1};\n  CUresult r = pf25_encode()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, base, dims, strides, box, estr, CU_TENSOR_MAP_INTERLEAVE_NONE, sw,\n                             CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);\n  TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", (int)r);\n}\nstatic void pf25_vt_map(CUtensorMap* m, const torch::Tensor& vt, int box_rows) {\n  const int64_t WDP = vt.size(3);\n  const cuuint64_t dims[2] = {(cuuint64_t)WDP, (cuuint64_t)(vt.size(0) * vt.size(1) * 64)};\n  const cuuint64_t strides[1] = {(cuuint64_t)WDP};\n  const cuuint32_t box[2] = {pf25::BN, (cuuint32_t)box_rows};\n  pf25_map(m, vt.data_ptr(), 2, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);\n}\nstatic size_t pf25_smem() { return (size_t)(PF25_DB ? 1152 : 0) + 2 * pf25::S * 8192 + 6 * pf25::QT + 6 * pf25::GT + 8 * (6 * pf25::S + 18) + 1024; }\n\nvoid pf25_attn(torch::Tensor q8, torch::Tensor kd, torch::Tensor vt, torch::Tensor seq, torch::Tensor ks, torch::Tensor vs, torch::Tensor gate,\n               torch::Tensor out, torch::Tensor part, torch::Tensor flags, int64_t L, int64_t window, int64_t nspl, double sl2, double eps,\n               int64_t grid, int64_t pdl) {\n  pf25::WArgs a;\n  a.B = (int)kd.size(0);\n  a.WDP = (int)kd.size(1);\n  a.Hkv = (int)kd.size(2);\n  a.L = (int)L;\n  a.wl = (int)window - 1;\n  nspl = 1;\n  a.n_grp = (int)((L + 23) / 24);\n  a.n_items = a.B * a.Hkv * a.n_grp;\n  a.NSPL = (int)nspl;\n  a.n_units = (nspl == 1) ? a.n_items : 2 * a.n_items;\n  const int64_t T = (int64_t)a.B * L, hq = 8 * a.Hkv;\n  TORCH_CHECK(nspl >= 1 && nspl <= 3, "nspl");\n  TORCH_CHECK(kd.dim() == 4 && kd.size(3) == 64 && kd.is_contiguous(), "kd [B, WDP, Hkv, 64]");\n  TORCH_CHECK(vt.dim() == 4 && vt.size(0) == a.B && vt.size(1) == a.Hkv && vt.size(2) == 64 && vt.size(3) == a.WDP && vt.is_contiguous(), "vt");\n  TORCH_CHECK(a.WDP % 128 == 0 && a.WDP >= L + window - 1 + pf25::PAD, "WDP");\n  TORCH_CHECK(q8.size(0) == T && q8.size(1) == hq && q8.size(2) == 64 && q8.is_contiguous(), "q8 [T, Hq, 64]");\n  TORCH_CHECK(gate.dim() == 2 && gate.size(0) == T && gate.size(1) == hq * 64 && gate.stride(1) == 1 && (gate.stride(0) * 2) % 16 == 0 &&\n              ((uintptr_t)gate.data_ptr() & 15) == 0 && gate.element_size() == 2, "gate bf16 [T, Hq * 64], 16-byte aligned rows");\n  TORCH_CHECK(out.dim() == 2 && out.size(0) == T && out.size(1) == hq * 64 && out.is_contiguous(), "out");\n  TORCH_CHECK(seq.dtype() == torch::kInt32 && seq.numel() == a.B, "seq");\n  if (nspl >= 2) TORCH_CHECK(part.numel() >= (int64_t)a.n_items * 64 * pf25::PW && flags.numel() >= a.n_items, "split workspaces");\n  a.out = reinterpret_cast<uint16_t*>(out.data_ptr());\n  a.part = part.data_ptr<float>();\n  a.flags = reinterpret_cast<unsigned*>(flags.data_ptr<int>());\n  a.seq = seq.data_ptr<int>();\n  a.ks = ks.data_ptr<float>();\n  a.vs = vs.data_ptr<float>();\n  a.sl2 = (float)sl2;\n  a.eps = (float)eps;\n  pf25::Maps m;\n  {\n    const cuuint64_t dims[3] = {64, (cuuint64_t)a.Hkv, (cuuint64_t)a.B * a.WDP};\n    const cuuint64_t strides[2] = {64, (cuuint64_t)a.Hkv * 64};\n    const cuuint32_t box[3] = {64, 1, pf25::BN};\n    pf25_map(&m.k, kd.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_64B);\n  }\n  pf25_vt_map(&m.vt, vt, 64);\n  {\n    const cuuint64_t dims[3] = {64, (cuuint64_t)hq, (cuuint64_t)T};\n    const cuuint64_t strides[2] = {64, (cuuint64_t)hq * 64};\n    const cuuint32_t box[3] = {64, 8, 8};\n    pf25_map(&m.q, q8.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_64B);\n  }\n  {\n    const cuuint64_t dims[3] = {128, (cuuint64_t)hq, (cuuint64_t)T};\n    const cuuint64_t strides[2] = {128, (cuuint64_t)gate.stride(0) * 2};\n    const cuuint32_t box[3] = {128, 8, 8};\n    pf25_map(&m.g, gate.data_ptr(), 3, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B);\n  }\n  int G;\n  if (nspl == 3) {\n    G = (int)std::min<int64_t>(grid, a.n_items);\n    TORCH_CHECK(2 * (a.n_items - G) <= G, "NSPL 3 needs n_items <= 1.5 x grid");\n  } else {\n    G = (int)std::min<int64_t>(grid, a.n_units);\n    TORCH_CHECK(nspl == 1 || a.n_units <= 3 * G, "NSPL 2 needs every unit in the first round");\n  }\n  auto kern = pf25::wattn<PF25_EPI, PF25_FRM, PF25_EARLY>;\n  const size_t smem = pf25_smem();\n  C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(G);\n  cfg.blockDim = dim3(512);\n  cfg.dynamicSmemBytes = smem;\n  cfg.stream = at::cuda::getCurrentCUDAStream();\n  cudaLaunchAttribute attr[1];\n  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;\n  attr[0].val.programmaticStreamSerializationAllowed = 1;\n  cfg.attrs = attr;\n  cfg.numAttrs = pdl ? 1 : 0;\n  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, a, m));\n}\n\nvoid pf25_gather(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor kd, torch::Tensor vt, int64_t L, int64_t window) {\n  const int B = (int)seq.size(0);\n  const int WDP = (int)kd.size(1);\n  TORCH_CHECK(kc.is_contiguous() && vc.is_contiguous() && kc.size(-2) == 2 && kc.size(-1) == 64, "pools [pages, page, 2, 64]");\n  TORCH_CHECK(kd.size(0) == B && kd.size(2) == 2 && WDP % 128 == 0 && vt.size(3) == WDP, "kd / vt");\n  TORCH_CHECK(pt.dtype() == torch::kInt32 && pt.is_contiguous() && seq.dtype() == torch::kInt32, "pt / seq int32");\n  const int page = (int)kc.size(1), cpr = WDP / 128;\n  CUtensorMap m;\n  pf25_vt_map(&m, vt, 128);\n  pf25::gwin<<<B * cpr, 256, 32768 + 1024, at::cuda::getCurrentCUDAStream()>>>(\n      (const uint4*)kc.data_ptr(), (const uint4*)vc.data_ptr(), pt.data_ptr<int>(), (int)pt.size(1), page, seq.data_ptr<int>(), (int)L,\n      (int)window - 1, (uint4*)kd.data_ptr(), WDP, cpr, m);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n#endif\n'
######################################################################################################################
# SECTION: PFT-1113 wattn16, the sliding layers' window kernel with FP16-accumulated QK^T (lab/micro/pft1113_patch.py, lab/reports/PFT-1113)
######################################################################################################################
# Built at import from the champion's _PF25_CU / _PF508_SHARED_CU / _PF28_CU (templates + generator; the champion's kernels stay byte-identical).
# wattn16: QK^T accumulated in FP16 on queries carrying 8 sl2 k_scale (scores in e4m3 code units); per pair c = relu(RN(S' + cb)), c << 7 = f16
# Mitchell 2^((c - 64)/8 - 7), cvt e4m3x2.f16x2 (e4m3 subnormals as the SAT encoder). A gather slot >= 0x60 (|k| >= 32) -> the FP32 SAT body.
def _w16_qk(scale_d):  # wgmma m64n128k32.f16.e4m3.e4m3, A (queries) and B (keys) from shared memory, 32 f16x2 accumulator registers
    outs = ", ".join(f"%{i}" for i in range(32))
    cons = ", ".join(('"=r"' if scale_d == 0 else '"+r"') + f"(d[{i}])" for i in range(32))
    return (f'  asm volatile("{{\\n .reg .pred p;\\n setp.ne.b32 p, {scale_d}, 0;\\n"\n'
            f'               "wgmma.mma_async.sync.aligned.m64n128k32.f16.e4m3.e4m3 {{{outs}}}, %32, %33, p, 1, 1;\\n}}\\n"\n'
            f'               : {cons}\n               : "l"(adesc), "l"(bdesc) : "memory");\n')


_W16_HELPERS = r'''
// ---------------------------------------------------------------------------------------------- wattn16 (PFT-1113): FP16-accumulated QK^T
DEV void w16_qk0(uint32_t (&d)[32], uint64_t adesc, uint64_t bdesc) {
@@QK0@@}
DEV void w16_qk1(uint32_t (&d)[32], uint64_t adesc, uint64_t bdesc) {
@@QK1@@}
DEV uint32_t w16_hmax2(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("max.f16x2 %0, %1, %2;\n" : "=r"(r) : "r"(a), "r"(b));
  return r;
}
DEV unsigned w16_ldcg(const int* p) {  // L2 load: after griddepcontrol.wait the primary grid's writes are visible (no acquire needed)
  unsigned v;
  asm volatile("ld.global.cg.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
  return v;
}
DEV float w16_h2f(uint32_t h16) {  // the low f16 of a register as f32
  float v;
  asm("cvt.f32.f16 %0, %1;\n" : "=f"(v) : "h"((unsigned short)(h16 & 0xFFFFu)));
  return v;
}
// masked keys -> -inf (0xFC00): element (row g + 8 h, key 8 jj + 2 t + e) is half e of register 2 jj + h; base = (dense position of row g) - 2 t -
// (tile start). Causal: masked iff 8 jj + e > base + h; window (base - (W - 1)): masked iff 8 jj + e < base + h
DEV void w16_mask_c(uint32_t (&s)[32], int base) {
#pragma unroll
  for (int jj = 0; jj < 16; ++jj)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int lim = base + h;
      uint32_t v = s[2 * jj + h];
      if (8 * jj > lim) v = 0xFC00FC00u;
      else if (8 * jj + 1 > lim) v = (v & 0x0000FFFFu) | 0xFC000000u;  // only the pair's upper key is past the row's own key
      s[2 * jj + h] = v;
    }
}
DEV void w16_mask_w(uint32_t (&s)[32], int base) {
#pragma unroll
  for (int jj = 0; jj < 16; ++jj)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int lim = base + h;
      uint32_t v = s[2 * jj + h];
      if (8 * jj + 1 < lim) v = 0xFC00FC00u;
      else if (8 * jj < lim) v = (v & 0xFFFF0000u) | 0x0000FC00u;  // only the pair's lower key is older than the window
      s[2 * jj + h] = v;
    }
}
// each row's max score: f16 max trees over the thread's 16 registers per row, then the two rows as one f16x2 through the quad's shuffles
DEV void w16_rmax(const uint32_t (&s)[32], float& x0, float& x1) {
  uint32_t a[8], b[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    a[i] = w16_hmax2(s[4 * i], s[4 * i + 2]);
    b[i] = w16_hmax2(s[4 * i + 1], s[4 * i + 3]);
  }
#pragma unroll
  for (int n = 4; n >= 1; n >>= 1)
#pragma unroll
    for (int i = 0; i < n; ++i) {
      a[i] = w16_hmax2(a[i], a[i + n]);
      b[i] = w16_hmax2(b[i], b[i + n]);
    }
  uint32_t lo, hi;
  asm("prmt.b32 %0, %1, %2, 0x5410;\n" : "=r"(lo) : "r"(a[0]), "r"(b[0]));  // (row g, row g + 8): the low halves
  asm("prmt.b32 %0, %1, %2, 0x7632;\n" : "=r"(hi) : "r"(a[0]), "r"(b[0]));  // the high halves
  uint32_t m = w16_hmax2(lo, hi);
  m = w16_hmax2(m, __shfl_xor_sync(FULLM, m, 1));
  m = w16_hmax2(m, __shfl_xor_sync(FULLM, m, 2));
  x0 = w16_h2f(m);
  x1 = w16_h2f(m >> 16);
}
// the f16x2 pattern of the integer code bias cb x 2^-24 (exact for |cb| <= 2047; beyond, cb becomes the value the f16 grid holds, so the frame
// bookkeeping stays consistent with the codes actually produced)
DEV uint32_t w16_cbias(float& cb) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %1;\n" : "=r"(r) : "f"(cb * 5.9604644775390625e-08f));
  cb = w16_h2f(r) * 16777216.f;
  return r;
}
// one tile's masks, row max, FRM 1 frame and codes, in place (PV(j - 1) may still run). ENC 1: s = the f16 Mitchell values of P; ENC 0: the codes
template <int ENC>
DEV void w16_soft(uint32_t (&s)[32], float& m0, float& m1, float& f0, float& f1, float& al0, float& al1, int kb, int pmin, int pb, int wl) {
  if (kb + (BN - 1) > pmin) w16_mask_c(s, pb - kb);
  if (kb < pmin + 7 - wl) w16_mask_w(s, pb - kb - wl);
  float x0, x1;
  w16_rmax(s, x0, x1);
  constexpr float TOP = ENC ? 184.f : 120.f;  // the frame's code, P = 2^8 (ENC 1: e4m3 code 120 + 64, so c >= 0 down to 2^-15 before the relu)
  m0 = fmaxf(m0, x0);  // the running max, code units
  m1 = fmaxf(m1, x1);
  const float fn0 = fmaxf(x0, m0 - 8.f * FRAME_C), fn1 = fmaxf(x1, m1 - 8.f * FRAME_C);  // -inf only while every key so far is masked
  float cb0 = (fn0 == -INFINITY) ? 0.f : rintf(TOP - fn0), cb1 = (fn1 == -INFINITY) ? 0.f : rintf(TOP - fn1);
  const uint32_t cbb0 = w16_cbias(cb0), cbb1 = w16_cbias(cb1);
  const float fu0 = (fn0 == -INFINITY) ? 0.f : (TOP - cb0) * 0.125f, fu1 = (fn1 == -INFINITY) ? 0.f : (TOP - cb1) * 0.125f;  // log2 units
  al0 = ex2a(f0 - fu0);  // f = -inf before the first key: 0
  al1 = ex2a(f1 - fu1);
  f0 = (fn0 == -INFINITY) ? -INFINITY : fu0;
  f1 = (fn1 == -INFINITY) ? -INFINITY : fu1;
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    uint32_t v;
    asm("fma.rn.relu.f16x2 %0, %1, %2, %3;\n" : "=r"(v) : "r"(s[i]), "r"(0x00010001u), "r"((i & 1) ? cbb1 : cbb0));
    s[i] = ENC ? (v << 7) : v;  // ENC 1: each half's code (< 512) shifted into the f16 exponent / mantissa, no carry between the halves
  }
}
DEV uint32_t w16_pk(uint32_t a, uint32_t b) {  // two f16x2 -> 4 e4m3 bytes (a's low half lowest), round to nearest even, saturating
  uint32_t r;
  asm("{\n .reg .b16 lo, hi;\n cvt.rn.satfinite.e4m3x2.f16x2 lo, %1;\n cvt.rn.satfinite.e4m3x2.f16x2 hi, %2;\n mov.b32 %0, {lo, hi};\n}\n"
      : "=r"(r) : "r"(a), "r"(b));
  return r;
}
// the PV wgmma's P registers in cvt_p's byte order: p[4 c + q] = row (q & 1), key groups jj = 4 c + 2 (q >> 1) and + 1
template <int ENC>
DEV void w16_cvt(const uint32_t (&s)[32], uint32_t (&p)[16]) {
#pragma unroll
  for (int c = 0; c < 4; ++c)
#pragma unroll
    for (int q = 0; q < 4; ++q) {
      const int i = 8 * c + 4 * (q >> 1) + (q & 1);
      if (ENC) p[4 * c + q] = w16_pk(s[i], s[i + 2]);
      else asm("prmt.b32 %0, %1, %2, 0x6420;\n" : "=r"(p[4 * c + q]) : "r"(s[i]), "r"(s[i + 2]));
    }
}
'''
# the guard slots: loaded right after griddepcontrol.wait, before the Q-tile wait, and reduced once the unit has a tile (the latency overlaps the fill)
_W16_SUBS = [
    ("template <int EPI, int FRM, int EARLY>\n__global__ void __launch_bounds__(512, 1) wattn(const __grid_constant__ WArgs a, const __grid_constant__ Maps tm) {\n",
     "template <int ENC>\n__global__ void __launch_bounds__(512, 1) wattn16(const __grid_constant__ WArgs a, const __grid_constant__ Maps tm, const int* __restrict__ kmax, int nk) {\n"
     "  constexpr int EPI = PF25_EPI, FRM = PF25_FRM, EARLY = PF25_EARLY;\n"
     "  static_assert(PF25_FRM == 1 && PF25_DB == 1, \"wattn16 is the FRM 1 direct-bits body\");\n"),
    ("  const float sl2 = a.sl2 * __ldg(a.ks);\n",
     "  const float sl2 = 0.125f;  // the guard's FP32 body: the queries carry 8 sl2 k_scale (the prologue's fold), so the logit is S / 8\n"),
    ("  int st = 0;\n  uint32_t ph = 0;\n  Unit U;\n",
     "  int st = 0;\n  uint32_t ph = 0;\n  int guard = -1;  // the key-magnitude guard: -1 unread, 0 the f16 body, 1 the FP32 SAT body\n  Unit U;\n"),
    ("    mbar_wait(qf + 8 * qs, (r >> 1) & 1);\n    if (U.tb > U.ta) {\n",
     "    int gv[8];\n"
     "    if (guard < 0) {\n"
     "      pdl_wait();  // the gather (this grid's PDL primary) has completed: every gather CTA's slot is written and visible\n"
     "#pragma unroll\n"
     "      for (int u = 0; u < 8; ++u) gv[u] = (32 * u + lane < nk) ? (int)w16_ldcg(kmax + 32 * u + lane) : 0;\n"
     "    }\n"
     "    mbar_wait(qf + 8 * qs, (r >> 1) & 1);\n    if (U.tb > U.ta) {\n"
     "      if (guard < 0) {  // the same slots for every warp: the choice is uniform across each warpgroup\n"
     "        int mb = 0;\n"
     "#pragma unroll\n"
     "        for (int u = 0; u < 8; ++u) mb = max(mb, gv[u]);\n"
     "        for (int i = 256 + lane; i < nk; i += 32) mb = max(mb, (int)w16_ldcg(kmax + i));\n"
     "        guard = (__reduce_max_sync(FULLM, mb) >= 0x60) ? 1 : 0;\n"
     "      }\n"),
]
_W16_F16 = [("      float s[64];\n", "      uint32_t s[32];\n"), ("qk0(s, ", "w16_qk0(s, "), ("qk1(s, ", "w16_qk1(s, "),
            ("soft_a<FRM>(s, m0, m1, f0, f1, l0, l1, al0, al1, sl2, kb, U.pmin, pb, a.wl);", "w16_soft<ENC>(s, m0, m1, f0, f1, al0, al1, kb, U.pmin, pb, a.wl);"),
            ("cvt_p(s, p);", "w16_cvt<ENC>(s, p);")]
# a gather CTA's guard slot: the max e4m3 magnitude byte of the K rows it loaded (kv = 0 for rows it does not load)
_W16_KMAX = ("  __shared__ int w16_wmx[8];\n"
             "  {  // PFT-1113: the max e4m3 magnitude byte of the K rows this CTA loaded (wattn16 runs its FP32 body from 0x60: |k| >= 32, or NaN)\n"
             "    uint32_t mx = 0u;\n#pragma unroll\n    for (int i = 0; i < 4; ++i) {\n"
             "      mx = __vmaxu4(mx, kv[i].x & 0x7F7F7F7Fu);\n      mx = __vmaxu4(mx, kv[i].y & 0x7F7F7F7Fu);\n"
             "      mx = __vmaxu4(mx, kv[i].z & 0x7F7F7F7Fu);\n      mx = __vmaxu4(mx, kv[i].w & 0x7F7F7F7Fu);\n    }\n"
             "    const int mb = max(max((int)(mx & 0xFFu), (int)((mx >> 8) & 0xFFu)), max((int)((mx >> 16) & 0xFFu), (int)(mx >> 24)));\n"
             "    const int wm = __reduce_max_sync(0xffffffffu, mb);\n    if (lane == 0) w16_wmx[warp] = wm;\n  }\n")
_W16_SLOT = ("  if (tid == 0) {  // PFT-1113: this CTA's guard slot, written on every call (nothing to reset)\n    int m = w16_wmx[0];\n"
             "#pragma unroll\n    for (int i = 1; i < 8; ++i) m = max(m, w16_wmx[i]);\n    @SLOT@ = m;\n  }\n")
_W16_LOADS = "      kv[i] = __ldg(kp + src * 8 + cc);\n      vv[i] = __ldg(vp + src * 8 + cc);\n    }\n  }\n"
_W16_SYNC = "    sts128(sv + rl * 128 + ((cc ^ (rl & 7)) << 4), vv[i]);\n  }\n  __syncthreads();\n"
_W16_GWIN = [
    ("__global__ void __launch_bounds__(256) gwin(", "__global__ void __launch_bounds__(256) gwin16("),
    ("const __grid_constant__ CUtensorMap vtmap) {\n", "const __grid_constant__ CUtensorMap vtmap, int* __restrict__ kmx) {\n"),
    ("  if (c0 >= WD + PAD) return;\n", "  if (c0 >= WD + PAD) {\n    if (threadIdx.x == 0) kmx[blockIdx.x] = 0;  // every CTA writes its guard slot\n    return;\n  }\n"),
    (_W16_LOADS, _W16_LOADS + _W16_KMAX), (_W16_SYNC, _W16_SYNC + _W16_SLOT.replace("@SLOT@", "kmx[blockIdx.x]")),
]
_W16_HOST = [
    ("void pf25_attn(torch::Tensor q8,", "void pf25_attn16(torch::Tensor q8,"),
    ("               int64_t grid, int64_t pdl) {\n",
     "               int64_t grid, int64_t pdl, int64_t enc, torch::Tensor kmx) {\n"
     "  TORCH_CHECK(kmx.dtype() == torch::kInt32 && kmx.numel() >= 1 && kmx.is_cuda() && kmx.is_contiguous(), \"kmx: the gather's guard slots\");\n"),
    ("  auto kern = pf25::wattn<PF25_EPI, PF25_FRM, PF25_EARLY>;\n",
     "#ifdef PF1113_LAB\n  auto kern = (enc == 0) ? pf25::wattn16<0> : pf25::wattn16<1>;  // the lab's code-domain arm\n#else\n"
     "  TORCH_CHECK(enc == 1, \"wattn16: encoder 1 only\");\n  auto kern = pf25::wattn16<1>;\n#endif\n"),
    ("  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, a, m));\n",
     "  C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, kern, a, m, (const int*)kmx.data_ptr<int>(), (int)kmx.numel()));\n"),
]
_W16_GHOST = [
    ("void pf25_gather(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor kd, torch::Tensor vt, int64_t L, int64_t window) {\n",
     "void pf25_gather16(torch::Tensor kc, torch::Tensor vc, torch::Tensor pt, torch::Tensor seq, torch::Tensor kd, torch::Tensor vt, int64_t L, int64_t window,\n"
     "                   torch::Tensor kmx) {\n"),
    ("  const int page = (int)kc.size(1), cpr = WDP / 128;\n",
     "  const int page = (int)kc.size(1), cpr = WDP / 128;\n"
     "  TORCH_CHECK(kmx.dtype() == torch::kInt32 && kmx.is_contiguous() && kmx.numel() == (int64_t)B * cpr, \"kmx: one guard slot per gather CTA\");\n"),
    ("  pf25::gwin<<<", "  pf25::gwin16<<<"),
    ("(uint4*)kd.data_ptr(), WDP, cpr, m);\n", "(uint4*)kd.data_ptr(), WDP, cpr, m, kmx.data_ptr<int>());\n"),
]
def _w16_sub(text, subs, what, every=False):  # each anchor exactly once (every: at least once, all replaced)
    for old, new in subs:
        n = text.count(old)
        assert n >= 1 if every else n == 1, (what, old[:60], n)
        text = text.replace(old, new)
    return text


def _w16_cut(src, start, end):
    a = src.index(start)
    return src[a:src.index(end, a)]


def _w16_kernel(src):
    """wattn16<ENC> from the source's wattn: the champion's FP32 tile block (the guard's body) beside its f16 transcription."""
    k = _w16_cut(src, "template <int EPI, int FRM, int EARLY>\n__global__", "\n// the exact dense-window gather")
    head = "    if (U.tb > U.ta) {\n"
    t0 = k.index(head + "      float s[64];")
    t1 = k.index("#if !PF25_DB\n    l0 += __shfl_xor_sync", t0)
    inner = k[t0 + len(head):t1 - len("    }\n")]
    assert k[t1 - len("    }\n"):t1] == "    }\n"
    ind = lambda b: "".join(("  " + ln) if ln.strip() and not ln.startswith("#") else ln for ln in b.splitlines(True))  # noqa: E731
    blk = head + "      if (guard) {\n" + ind(inner) + "      } else {\n" + ind(_w16_sub(inner, _W16_F16, "f16 block", True)) + "      }\n    }\n"
    return _w16_sub(k[:t0] + blk + k[t1:], _W16_SUBS, "wattn16")


def _w16_patch(src):
    """The window module plus wattn16 / gwin16 (inside namespace pf25) and their host launchers; the champion's kernels are untouched."""
    ns = "}  // namespace pf25\n"
    helpers = _W16_HELPERS.replace("@@QK0@@", _w16_qk(0)).replace("@@QK1@@", _w16_qk(1))
    gwin = _w16_sub(_w16_cut(src, "__global__ void __launch_bounds__(256) gwin(", ns), _W16_GWIN, "gwin16")
    out = src.replace(ns, helpers + "\n" + _w16_kernel(src) + "\n" + gwin + ns)
    host = _w16_sub(_w16_cut(src, "void pf25_attn(torch::Tensor q8,", "void pf25_gather("), _W16_HOST, "pf25_attn16")
    ghost = _w16_sub(_w16_cut(src, "void pf25_gather(torch::Tensor kc,", "#endif"), _W16_GHOST, "pf25_gather16")
    i = out.index("void pf25_gather(")
    out = out[:i] + host + out[i:]
    j = out.index("#endif", out.index("void pf25_gather(torch::Tensor kc,"))
    return out[:j] + ghost + out[j:]


def _w16_patch_cpp(cpp):  # the two declarations: pf25_attn's and pf25_gather's with the new names and arguments
    a, g = (ln for ln in cpp.splitlines() if ln.startswith(("void pf25_attn(", "void pf25_gather(")))
    return (cpp + a.replace("pf25_attn(", "pf25_attn16(").replace("int64_t pdl);", "int64_t pdl, int64_t enc, torch::Tensor kmx);") + "\n"
            + g.replace("pf25_gather(", "pf25_gather16(").replace("int64_t window);", "int64_t window, torch::Tensor kmx);") + "\n")


_W16_PF28 = [
    ("  int pt_stride, page, L, wl, WDP, cpr, n_g;\n};", "  int pt_stride, page, L, wl, WDP, cpr, n_g;\n  int* kmx;  // PFT-1113: one guard slot per gather CTA\n};"),
    ("  float eps;\n  int ntok, L, wl, WDP;\n};",
     "  float eps;\n  float qfold;  // PFT-1113: != 0: the queries carry qfold x k_scale (the softmax scale in e4m3 code units) for wattn16\n  int ntok, L, wl, WDP;\n};"),
    ("  if (c0 >= WD + PAD) return;\n", "  if (c0 >= WD + PAD) {\n    if (threadIdx.x == 0) g.kmx[id] = 0;  // every gather CTA writes its guard slot\n    return;\n  }\n"),
    # the slot covers the CACHED rows (kv = 0 for new and pad rows): the prologue writes the new rows, k / k_scale of a unit-RMS key, and since the
    # folded queries carry k_scale their FP16 scores stay below ~570 whatever the scale
    ("      vv[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);\n    }\n  }\n", "      vv[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);\n    }\n  }\n" + _W16_KMAX),
    (_W16_SYNC, _W16_SYNC + _W16_SLOT.replace("@SLOT@", "g.kmx[id]")),
    ("    if (s < 4) {\n      p.q8[", "    if (s < 4) {\n"
     "      if (p.qfold != 0.f) {  // PFT-1113: the softmax scale in e4m3 code units, folded before the query's single e4m3 rounding (after RoPE)\n"
     "        const float qf = p.qfold * ks;\n#pragma unroll\n        for (int i = 0; i < 8; ++i) out[i] = __fmul_rn(out[i], qf);\n      }\n      p.q8["),
    ("              int64_t window) {\n  const int ntok", "              int64_t window, double qfold, torch::Tensor kmx) {\n  const int ntok"),
    ("  pf28_gargs(g, kc, vc, pt, seq, qkv, vs, kd, vt, L, window);\n", "  pf28_gargs(g, kc, vc, pt, seq, qkv, vs, kd, vt, L, window);\n"
     "  TORCH_CHECK(kmx.dtype() == torch::kInt32 && kmx.is_contiguous() && kmx.numel() == g.n_g, \"kmx: one guard slot per gather CTA\");\n"
     "  g.kmx = kmx.data_ptr<int>();\n"),
    ("  p.eps = (float)eps;\n", "  p.eps = (float)eps;\n  p.qfold = (float)qfold;\n"),
]


def _w16_patch28(src):
    return _w16_sub(src, _W16_PF28, "pf28")


def _w16_patch28_cpp(cpp):
    return _w16_sub(cpp, [("double eps, int64_t L, int64_t window);", "double eps, int64_t L, int64_t window, double qfold, torch::Tensor kmx);")], "pf28 cpp")
_PF25_CU, _PF508_SHARED_CU, _PF25_CPP = _w16_patch(_PF25_CU), _w16_patch(_PF508_SHARED_CU), _w16_patch_cpp(_PF25_CPP)
_PF28_CU, _PF28_CPP = _w16_patch28(_PF28_CU), _w16_patch28_cpp(_PF28_CPP)

_PF508_EXT = None

def _pf508_ext():
    global _PF508_EXT
    if _PF508_EXT is None:
        name = "pf508_shared_" + hashlib.sha1(_PF508_SHARED_CU.encode()).hexdigest()[:12]
        _PF508_EXT = load_inline(name=name, cpp_sources=_PF25_CPP, cuda_sources=_PF508_SHARED_CU, functions=["pf25_attn", "pf25_gather", "pf25_attn16", "pf25_gather16"], extra_cuda_cflags=PF25_FLAGS_CU, verbose=False)
    return _PF508_EXT
