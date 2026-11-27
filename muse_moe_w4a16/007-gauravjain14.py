# okc: problem=muse_moe_w4a16
# MOEI STACK_3a: t3/NRUN/moe_stack_v5b.py + DLM_CF (mk_cf.py --bake) + src/mk_s3.py a: CF_W at bs8 only (bs16: v5b's wf guard + CF BF2/RSQ/SSQL1)
# cf (DLM r13, cdl/DLM/moe_board/mk_cf.py) = base + DLM_CF: the bs 2-16 SSQ combine's post-poll latency chain, bit-identical:
#   split rows' BF16 rounding by packed F2FP (DLM_CF_BF2), the 8 slots' rsqrt hoisted branch-free (DLM_CF_RSQ), slot sums
#   through L1 (DLM_CF_SSQL1), the unit's post-norm weights from wf[c] (DLM_CF_W); baked (escape DLM_NO_CF)
# SS (t3/SS/mk_ss.py): per-kernel code-shape knobs SS_K<bs> and per-kernel NVRTC options SS_O<bs> / SS_OPT; baked: SS_O16=8,SS_K32=18432
# tn (TN, 2026-11-03) = BASE + t3/TN/mk_tn.py: knob guards (SU_EPN / LATE9 / LATE9_CFG / E2_KSXNT1 / SPLW / L2_CLD), DV_PEW / DV_PGW, EN_TOK / EN_TOKM (all off = BASE SASS); EN part left out; baked: DV_PEW,DV_PGW,DV_PEWM=4,DV_PGWM=4
# moe_il_6 (IL bake, 2026-11-03) = moe_il_4.py with MOE_IL,MOE_IL_M=2,MOE_IL_K=53248 on by default (escape MOE_NO_IL = the base's SASS). Only moe_8_8_1_3_8 (bs129-256) changes: per-path consumer item loop + non-blocking early next record + carried stage count (t3/IL/NOTES.md).
# il3 (IL, 2026-11-03) = BASE + t3/IL/mk_il3.py: MOE_IL per-path consumer item loop for the (8,8,1) MW 4 / 8 kernels (off by default: default build = BASE's SASS)
# ec_final3 (EC, 2026-11-03) = moe_i2.py + t3/EC/mk_ec_final3.py: moe1t (bs1) end chain EC_OF + EC_UP1 + EC_R4 baked on (escape EC_NO_B1END = the base's moe1t); main kernels byte-identical
# moe_i2 (B1, 2026-11-03) = moe_su_8.py + t3/B1/mk_b1.py (WP-B1X switches + MOE1T_RF) with MOE1T_RF, MOE1T_XHC, MOE1T_XLEAN=2 baked on (escapes MOE1T_NO_*): only the bs1 kernel moe1t changes
# x (WP-B1X) = su_8 + dev/wpb1x_mk3402.py: moe1t exchange switches MOE1T_XHC / MOE1T_XRA=1|2 / MOE1T_XLEAN (+ timing bounds
#   MOE1T_XNOX / XNODEP / XNOLD / XNOPR) and dev/moe_v2000.py's MOE1T_BCPS / MOE1T_BCPS_ZA; all off by default (default build = base SASS). kda_ws/docs/findings/wpb1x.md.
# su_8 (planner bake) = moe_su_5.py with defines baked in: SU_EP,SU_EPN=1,SU_EPP,SU_EPPM=2,MOE_FT_PAR,MOE_FT_PARM=1 -- SU candidate O: D with 1 prologue stage
# v4111 (planner bake) = moe_v4101.py with defines baked in: MOE_FT_GSD,MOE_FT_CFG=4 -- WP-FAST bs32 GSD only
# v4101 (WP-FAST) = moe_v1514.py + startup switches MOE_FT_* for the bs8 / bs16 / bs32 kernels (dev/wpfast_mk4100.py; all off).
# v1514 (planner, line B) = dev/moe_v3910.py verbatim (v1513 + WP-HELP MOE_HELP_ED,MOE_HELP_KM=2: leaner bs129-256 epilogue loops; bs256 +0.11% over 28 copy-passes).
# v3910 (planner bake) = moe_v3905.py with defines baked in: MOE_HELP_ED,MOE_HELP_KM=2 -- WP-HELP epilogue diet (bs129-256 kernel only)
# v3905 (WP-HELP) = moe_v1513.py + MOE_HELP_PSW, MOE_HELP_ED, MOE_HELP_P2 (+ P2S, P2V, P2O), MOE_HELP_EL (off by default); see dev/wphelp_mk3905.py.
# v1513 (planner, line B) = dev/moe_v3702.py verbatim (v1512 + WP-MIX mix5: MOE_WPMIX=1, heavy/light expert interleave in the bs65-256 queue, 5 smallest kept last; bs128 +0.48, bs256 +0.62 in WP-MIX run 1).
# v3702 (planner bake) = moe_v3700.py with defines baked in: MOE_WPMIX=1 -- WP-MIX interleave largest/smallest over all but the 5 smallest (kept at the end), bs65-256
# v3700 (WP-MIX) = moe_v1512.py + MOE_WPMIX order switches + MOE_WPMIX_TR (all off by default); see dev/wpmix_mk3700.py.
# v1512 (planner, line B) = dev/moe_v3101.py verbatim (okc header first; same code as v1511 = v1510 + WP-W0 MOE_W0_RA/ET for the (4,2,1) 1-group item end; escape MOE_NO_W0).
# v3101 (WP-W0) = v3100 with MOE_W0_RA + MOE_W0_ET on the bs9-16 kernel baked in (escape MOE_NO_W0); see dev/wpw0_mk3101.py.
# v3100 (WP-W0) = v1510 + MOE_W0_* consumer item-end switches, all off; see dev/wpw0_mk3100.py.
# v1510 (planner integration) = v1509 + WP-CGS2's dev/moe_v2714.py change (bs9-16 (4,2,1) KRS 2-way last-round k-split, on by default; escape MOE_NO_CGS2KS).
# v1509 (planner bake) = moe_v1508.py with defines baked in: MOE_LATE9=1500,MOE_LATE9_CFG=1 -- v1508 + WP-COLD LATE9 (bs8 only: warps 9-11 start their roles 1.5 us late)
# v1508 (planner bake) = moe_v1508u.py with defines baked in: MOE_END_RO,MOE_CGS_ROK=514 -- v1507 + WP-CGS loop-exact bs17-32 ready-order combine
# v1508u (planner integration, unbaked) = v1507 + WP-CGS switches (dev/moe_v2602.py: MOE_END_RO + MOE_CGS_ROK, MOE_CGS_DZ, MOE_CGS_TMK;
#   all off) + WP-COLD switches (dev/moe_v2200.py: MOE_LATE9 etc.; off). Default build = v1507.
# v1507 (planner bake) = moe_v2401.py with defines baked in: MOE_S5R,MOE_S5R_NO16,MOE_S5R_NO8 -- v1506 + WP-S5R 5-bit per-row-base scales for the bs<=8 kernel (auto S6 fallback)
# v2401 (WP-S5R) = v1506 + MOE_S5R (off by default; default and fallback builds = v1506's SASS): 5-bit block scales with a
#   per-row base, lossless (prepare() falls back to S6O when a row's non-zero scale bytes span more than 31), for the
#   (4,*,1) WBLK configs (bs 2-16) and the bs 17-32 config (8,4,1,*,1). See kda_ws/docs/findings/wps5r.md.
#   Sub-switches: MOE_S5R_NO16 (not the (4,2,1) bs 9-16 kernel), MOE_S5R_NO8 (not the bs 17-32 kernel), MOE_S5R_BOUND
#   (timing only: 5-bit stage bytes, S6O decode), MOE_S5R_IMADHI, MOE_S5R_NOPIN, MOE_S5R_ROTA (decode code variants).
# v1506 (planner integration) = dev/moe_v2305.py verbatim (v1504 + WP-IT2 MOE_IT2_XS / MOE_IT2_S6E / MOE_IT_XSF, escape MOE_NO_WPIT2).
# v2305 (WP-IT2, BAKED) = v2304 with MOE_IT2_XS + MOE_IT2_S6E + MOE_IT_XSF on by default (escape MOE_NO_WPIT2 = v1504's SASS):
#   bs17-32 items of <= 8 tokens stage past activation row 8 and skip the item-end bar.sync; the XS kernels' staging
#   issues only the item's token groups' stores (one branch per group instead of stores predicated on the count).
# v2304 (WP-IT2) = v2300 + MOE_IT_XSF (off; default = v1504 SASS): the XS kernels' staging as one branch per token group
#   (no predicated-off STS): every item issues its own stores only; MOE_IT_XSF_M mask (1 (8,8,1), 2 bs17-32).
# v2300 (WP-IT2) = v1504 + switches for the bs17-32 kernel moe_8_4_1_4_1, all off by default (default = v1504 SASS):
#   bounds MOE_IT2_BS / BST / BF / BH (timing only); MOE_IT2_XS (items of <= 8 tokens stage past activation row 8 and
#   skip the item-end bar.sync), MOE_IT2_XSB, MOE_IT2_S6E (x64 in the epilogue's scale), MOE_IT2_TMG (scratch spill).
# v1504 (planner integration) = v1503 (v1502 + WP-TUNE W075 + WU0) + WP-IT's v2107 (MOE_IT_XS + MOE_IT_S6E + MOE_WPA_TMG_ALL on by
#   default, escape MOE_NO_WPIT): (8,8,1) item transition for bs65-256.
# v1503 (planner bake) = moe_v1502.py with defines baked in: MOE_NO_WPE2S,MOE_E2_SPLF,MOE_E2_KSXNT1=4,MOE_SPLW=(KW>1?0.75f:1.0f),MOE_GATHER_MIN0=(MW<8?9:5) -- v1502 + WP-TUNE W075 (bs8 split rule) + WU0 (bs128 no warm-up)
# v1502 (planner bake) = moe_v1502u.py with defines baked in: MOE_L2_CLD=3,MOE_L2_CLDI -- v1501 + WP-L2 late claim (CLD3 + CLDI)
# v1502u (planner integration, unbaked) = v1501 + WP-L2's MOE_L2_CLD=D / MOE_L2_CLDI switches (from dev/moe_v1401.py, off here;
#   baked on as CLD=3 + CLDI in v1502: bs65-512 (8,8,1) kernels' late next-item claim as a bounded atom.inc).
# v1501 (planner integration) = v1033 (bs65-128 on (8,8,1)) + v1111's (4,*,1) INC2 claim (escape MOE_NO_ED2) + v1310's
#   moe1t (MOE1T_FXSS + MOE1T_CTRE + MOE1T_OLATE baked on; escapes MOE1T_NO_FXSS / _NO_CTRE / _NO_OLATE).
# v1033 (planner) = v1002 with bs 65-128 on the (8, 8, 1) 64-token config (no duplicated weight streams for 33-64-token experts)
# v1002 (WP-DS, BAKED) = v1001 with candidate A's codes on by default (escape MOE_NO_WPDS = v969's SASS in all kernels):
#   MOE_DS41 = MOE_DS81 = 100000002 (1-group tiles of the MW >= 2 (8,4,1) / (8,8,1) kernels: the last chunk's jj 2-3 MMAs
#   carried into the next stage's block), MOE_DS42 = MOE_DS82 = MOE_DS42M1 = 100000012 (2-group tiles of those kernels and
#   of the MW 1 bs17-32 kernel: + odd-jj MMAs into a second accumulator set, folded in after the item). (4,*,1), moe1,
#   moe1t kernels byte-identical to v969. bench2 jm100 vs v969 (4 runs): bs32 +0.24..0.28%, bs128 +0.12..0.16%,
#   bs256 -0.1..+0.4% (controls -0.4..+0.1%); kda_ws/docs/findings/wpds.md.
# v1001 (WP-DS) = v969 + MOE_DS*: source-level arrangements of the one-k-warp configs' mma.sync stage body (decode /
#   HMUL2 / MMA order, from dev/wpds_occ.py) plus cross-stage pipelining (DEF: the last 64-k chunk's MMAs run at the
#   start of the next stage's block, fragments carried in registers across the slot release + wait; zero fragments
#   before an item's first stage, the last ones flushed after the item's loop), for the (8,*,1) kernels only. Every
#   switch off by default (= v969 SASS in all kernels). MOE_DS41, MOE_DS42, MOE_DS81, MOE_DS82 =
#   1<ORD><DORD><SCL><WLD><XLD><MO><SPL><DEF> (9 digits, leading 1) select the variant for the (8,NT,1) kernels with
#   MW >= 2 (bs33-512), 1- / 2-token-group tiles; MOE_DS41M1 / MOE_DS42M1 the same for the MW 1 kernel (bs17-32).
#   Knob meanings: dev/wpds_occ.py header. 100000000 = v969's arrangement (same SASS).
# v969 (WP-RT, BAKED for integration) = v984 (team base) + four startup switches of the one-k-warp kernels (bs17-512), on by
#   default (escape MOE_NO_WPRT = v984's code); consumer stage loops byte-identical to v984's (producer loop of the MW 4
#   kernel: the same modulo registers). Measured on the v719 base (dev/moe_v960-v968.py, kda_ws/docs/findings/wprt.md):
#   MOE_RT_FR    warp 0 ranks the experts with 10 bit-serial ballots over the counts (was 32 shuffles + compares):
#                ranking 0.55 -> 0.2 us
#   MOE_RT_PL    the consumers' pair list 4 entries per thread per round, all smem loads of a round before its stores
#   MOE_RT_INIT  the mbarrier inits + fences on warp 11 lane 0 (tid 0's fence.mbarrier_init waited for its hoisted ids
#                loads): init barrier 0.83 -> 0.63 us
#   MOE_RT_WREL  (XREL kernels, MW >= 2: bs33-128) the producer's first stage copy waits until this CTA's signaler has
#                released its gather (a gpu release fence waits for the SM's in-flight TMA loads): bs128 last release
#                7.22 -> 6.13 us, all-CTA gather barrier 7.82 -> 6.78
#   Chain (wprt_run13, trace build): routing tables bs32 2.75 -> 2.15, bs128 2.74 -> 2.30, bs256 3.20 -> 2.56 us; first data
#   bs128 wgmma CTAs 8.85 -> 7.50, mma CTAs 7.74 -> 7.17, bs32 mma CTAs 5.29 -> 4.88, bs256 12.16 -> 11.68.
# v984 (WP-A, BAKED) = v719 + MOE_WPA_TMG + MOE_WPA_TMGS on by default for moe_8_4_1_4_4 (bs65-128) only; escape
#   MOE_NO_WPA2 = v719's kernels. Items with more than 12 tokens send tokens 12 .. n-1 out of the held ring slot by bulk
#   stores into a per-CTA global scratch, the slot is released once the stores have read it, and those tokens come back
#   by bulk loads after the 12 copied past the ring (FP32: bitwise the same outputs). WP-A wpa_run10 / 11: bs128 +0.36 ..
#   +0.43% (4 copies, controls -0.18 / -0.22%); the 64-token kernel gained ~0 and keeps v719's code.
# v982 (WP-A) = v981 + MOE_WPA_TMGS (with MOE_WPA_TMG): the scratch reloads are waited for with the suspend-hinted
#   try_wait (mbar_sleep), not a polling loop that takes issue slots from the consumers.
# v981 (WP-A) = v980 + MOE_WPA_TMG2 (with MOE_WPA_TMG): the tokens back from the scratch double-buffered in two halves of
#   the room past the ring (second mbarrier at BUFB - 8), the next chunk loading while the other half runs.
# v980 (WP-A) = v719 + MOE_WPA_TMG (off by default; without it the source compiles to v719's kernels): items with more
#   tokens than fit past the ring send tokens F32T .. n - 1 out of the held slot by bulk stores into a per-CTA global
#   scratch (P.w2h, unused without MOE_F16_NT4), so the slot is released once the bulk engine has read it; those tokens
#   come back by bulk loads into the room past the ring after the copied ones (FP32: bitwise the same outputs).
#   MOE_WPA_ET: epilogue-item clock64 stamps (diagnostic, dev/wpa_et.py).
# v719 (WP-A) = v944 + MOE_WPA_TMP (on by default, escape MOE_NO_WPA): in the asynchronous-epilogue configs (8, 4, 1) / (8, 8, 1) at
#   MW <= 8 the item's held last ring slot is released early: its first min(n, F32T) FP32 staged token rows (12 / 14 / 15
#   at MW 4-8 / 2 / 1) go past the ring by one bulk smem -> smem copy (warp 10 lane 0; the consumers fence their staging
#   writes to the async proxy) while warps 10-11 do the tokens past F32T from the slot; then the slot is released and the
#   copied tokens' epilogue runs from the copy (FP32: bitwise the same outputs). The RW = 8 kernels are 1-CTA cluster
#   kernels (the smem -> smem copy traps otherwise). Ported from dev/moe_v716.py (MOE_WPA_TMC + MOE_WPA_TMP; WP-A
#   wpa_run4-6 vs v730: bs32 +0.36%, bs128 +0.33%, bs256 +0.19%, kda_ws/docs/findings/wpa.md).
# v944 (WP-WG, BAKED) = v916 + WP-WG's wgmma switches (dev/moe_v940-v943.py) with MOE_WGSN on for the NT 4, MW >= 4
#   kernel (moe_8_4_1_4_4, bs65-128) by default; escape MOE_NO_WPWG = v916's kernels. MOE_WGSN: the wgmma items of that
#   kernel through their own stage loop (MOE_RUN_ITEM_WGS): after the stage's last commit group, the next slot's full
#   barrier is waited and its weight / scale words loaded (LDS) while the last groups run, then wait 0 and the slot
#   release; the item's last slot stays held for the epilogue. bench2 bs128 vs v894 x2 (wpwg_run2 / run3): 1.0043 /
#   1.0046 (control copies 0.9987 / 0.9985); every other kernel is v916's. It also re-allocates that kernel's mma.sync
#   loops (1-group loop 513 -> 508 instr; not byte-identical): part of the gain may be that schedule.
#   Other switches (off): MOE_WGSM=<mask> (commit groups at 16-k granularity, MW >= 4 kernels; MOE_WGSM_WAIT,
#   MOE_WGSM_NT8, MOE_WGSM_RMAJ), MOE_WGSN_PRE=P, MOE_WGSN_NT, MOE_WGS_MW, MOE_WGD (32-bit descriptor low words): all
#   measured neutral or slower (kda_ws/docs/findings/wpwg.md).
# v916 (WP-E2, BAKED) = v915 with MOE_E2_EWG2 on by default (escape MOE_NO_WPE2G = v894's kernels): only moe_4_2_1 (bs9-16)
#   differs from v894; its consumer and producer stage loops are byte-identical to v894's. bench2 bs16 vs v894 x2: +0.29 /
#   +0.62% (run 31, EWG), -0.07 / +0.30 / +0.17% and +0.01 / +0.23 / +0.37% (run 32, two passes): mean +0.24% (control
#   copies 0.9963-0.9993); the other v910-v915 switches stay off (see kda_ws/docs/findings/wpe2.md section 8).
# v915 (WP-E2) = v914 + MOE_E2_EWG2 (off by default): MOE_E2_EWG for the 16-token tiles only ((4,2,1), bs9-16): the
#   SSQ epilogue's post-norm weights through the read-only path. The consumers' combine polls (acquire: L1 invalidated)
#   run while the epilogue warps store the CTA's last tile, so its plain nw1 load went to L2 on the end chain: last
#   tile's epilogue stores 0.99 -> 0.50 us (run 31; no-load bound 0.38). (4,2,1) loops byte-identical to v894.
# v914 (WP-E2) = v913 + MOE_E2_BK=n (TIMING BOUND, invalid outputs; inside e2_tok): each thread loads only n of its 4
#   column groups of every pair (BK=2: half the bytes per token, BK=1: a quarter): what spreading a token's combine over
#   2 / 4 SMs could gain at most (the token combine is bound by one SM's L2 bandwidth); MOE_E2_EU2 (EU4; EUM: 4 for
#   the 16-token tiles, else 2) / MOE_E2_EW1: the SSQ epilogue's store loop unrolled by 2 (4); MOE_E2_EWG: its
#   post-norm weights through the read-only path; MOE_E2_EWZ (TIMING BOUND, invalid outputs): no weight load / its post-norm weight load hoisted (bs8 / bs16 last tile's chain)
# v913 (WP-E2) = v912 + (inside e2_tok, off by default) MOE_E2_FTW: each pair lane loads its own top-k weight after the
#   compaction (v752 shuffled it in, so the compaction waited ~0.5 us for that L2 load before the polls); MOE_E2_FPA:
#   a pair's poll tries one acquire load first and spins (relaxed, then acquire) only if the tile is not done: one L2
#   round trip instead of two when it is (the bs128-512 tail, where tokens are claimed after their tiles finish);
#   MOE_E2_FPF: the spin's closing acquire load replaced by fence.acq_rel.gpu (relaxed load + fence = acquire pattern),
#   in e2_tok and (MOE_E2_FPF4) in the bs2-16 fast units' polls; MOE_E2_FLD: a round's loads (every pair of the group,
#   BF16 rows and the split pairs' fp32 KRED rows) issued before any of them is used: run 26's traces show the group's
#   pairs loaded one after the other (a 4-pair round 1.6 us vs 0.86 for 2 pairs)
# v912 (WP-E2) = v911 + MOE_E2_TOKF (off by default): the one-k-warp configs' token combine (bs 17-512) moved into the
#   __noinline__ e2_tok, so the kernels' stage loops no longer depend on the combine's code (ptxas re-schedules them on
#   any change after the loop; with the call boundary every combine variant has the same loops); inside it the
#   switches MOE_E2_FCG4 (4 pairs per round), MOE_E2_FTG (pairs by tile, polled per group), MOE_E2_FORD (claims in
#   last-pair order); MOE_E2_TKA bits: which pre-loop values the call passes (1: tsplit / psplit, 2: the counter base)
# v911 (WP-E2) = v910 + (off by default) MOE_E2_ORD2: the one-k-warp configs' token claims in the order of each token's
#   last pair (tile order, about completion order; deterministic bitmap + popcount ranking at the combine entry), so
#   CTAs take tokens that are ready instead of waiting on index order; MOE_E2_TG: the token's pairs sorted by tile and
#   polled per pair group (each group's tiles, then its loads and reduction), so the groups whose tiles finished early
#   are reduced while the last tile is still running
# v910 (WP-E2) = v894 + MOE_E2T stamps in the one-k-warp configs' SHFL token combine (per token: start, every pair's poll,
#   after the poll barrier, after each pair group's barrier, before / after the output store); default build = v894's
# v894 (WP-E2, BAKED) = v893 with MOE_E2_KRS + MOE_E2_SPE on by default (escape MOE_NO_WPE2K = v837's kernels): the bs 2-8
#   (4,1,1) k pieces add into one self-cleaning fp32 row per split pair and the fast units' split part loads with the
#   rest of the unit's data; only moe_4_1_1 differs from v837 (consumer / producer loops = v837's modulo register names).
# v893 (WP-E2) = v892 + MOE_E2_SPE (with MOE_E2_KRS; off by default): the fast units' split part without its chain of
#   round trips: the split lane list (incl. its top-k weight loads) and the post-norm weight rows before the tile polls,
#   the first two split slots' rows loaded in the same round trip as the non-split pairs' data
# v892 (WP-E2) = v891 with the KRS combine read written as v837's slice loop with its extra slices dead (the (4,1,1) consumer
#   loop stays v837's modulo register names; the dead slice loads are dropped by the compiler)
# v891 (WP-E2) = v890 + MOE_E2_KRS (off by default; default build = v837's code): the bs 2-8 (4,1,1) k pieces red.add
#   (FP32) into ONE row per split pair of a persistent buffer state["ykz"][2][256][4096] instead of KSX partial slices,
#   so a combine unit reads 16 KB per split pair instead of KSX x 16 KB (the split part was L2-bandwidth-bound: ~1.1-1.5
#   us per slot). Self-cleaning without in-call ordering: the (4,1,1) kernel keeps its own parity word ypar (ctr[PAR_WORD
#   + 1], flipped by the last CTA to start through CB[7]); a call adds into ykz[ypar], records its split rows [psplit, P)
#   in ctr[PAR_WORD + 2 + 2 ypar], and its idle-at-start epilogue warps zero the rows the previous (4,1,1) call recorded
#   in ykz[1 - ypar]: at the start of every (4,1,1) call ykz[ypar] is all zero (kernel boundaries order the zeroing).
#   + MOE_E2_SPU2: the split-slot loop takes two slots per round trip.
# v890 (WP-E2) = v837 + MOE_E2T end-phase trace stamps (off by default: the default build is v837's code); same layout as
#   v750's (dev/wpe2_probe.py), + per fast unit words 14 / 15: split slots, split part done.
# v837 (WP-32, BAKED for integration) = v814 + WP-32's bs17-32 switches (dev/moe_v830-v836.py) with MOE_WP32_FST on by
#   default (escape MOE_NO_WP32 = v814's kernels; only moe_8_4_1_4_1, the (8,4,1) MW 1 bs17-32 kernel, differs from v814):
#   right after the routing's bitmap barrier (~1.7 us) producer warp 8 bar.arrive's the tables barrier (a named barrier 2
#   for the other 11 warps) and calls the __noinline__ wp32_fst (consumer stage loops byte-identical to v814): the first
#   item's expert (item blockIdx.x: tile blockIdx.x / 32 in the tile table's count-desc / index-asc order, row block
#   blockIdx.x % 32) by tile0 + 1 redux.sync.max steps over (count << 5 | 31 - lane) keys and, for an mma.sync (<= 16
#   token, XDIR) tile, that item's first NS stages issued stage by stage (record + arrive.expect_tx, weights, scales, the
#   stage's x rows straight from x in token order); warp 8 then waits rtd and the producer loop starts that item at
#   stage NS. First data 7.1 -> 6.0 us; bench2 bs32 +0.8..1.1% (wp32_run5/6). Other switches (off): MOE_WP32_TR item
#   trace (dev/wp32_probe.py), MOE_WP32_NODEP / FSTNX timing bounds, FDRY / FSTW / FSTD (measured losses).
# v814 (WP-B1, BAKED) = v815 (v801 + moe1t fetcher switches) with MOE1T_FLEAN, MOE1T_F2, MOE1T_FDLY=500 on by default
#   (escapes MOE1T_NO_FLEAN, MOE1T_NO_F2, MOE1T_NO_FDLY; with all three the build is v813's generic fetcher, not v801's):
#   two fetcher warps (10, 11; 384 threads) poll 16 words per lane each with base pointers computed once per expert, every
#   load issued before the first tag check, the last expert's first poll 500 ns after this CTA's own items; MOE1T_XN stays
#   off. Every other kernel = v801
# v815 (WP-B1) = v813 + MOE1T_FLEAN: the poll round with per-lane base pointers computed once per expert (loads at
#   immediate offsets 512 m, stores at 256 m + one of 4 per-lane swizzle bases): judge SASS of v813's round was
#   ~940 instructions (each load recomputed its address); checks in reverse load order (as FREV); off by default
# v813 (WP-B1) = v810 + MOE1T_F2: two intermediate-fetcher warps (10, 11; 384 threads), each polling 16 words per
#   lane (64 registers of loads, which ptxas then issues before the first tag check; v801's single warp holds 32 and
#   interleaves) and storing them; MOE1T_FREV: the tag checks walk the words in reverse load order, so the first
#   check needs the LAST load and every load issues before the warp's first scoreboard stall (judge SASS of v801:
#   [MOE1T_FDLY=<ns>: the last expert's first poll delayed, as v568]
#   half the 32 loads issued after the first check -> two round trips per poll round); both off by default
# v810 (WP-B1) = v801 + MOE1T_XN (off by default; the default build is v801's code): moe1t's k order inside a warp's
#   512-k slice becomes k = 512 w + 64 i + 16 tig + 4 st + 2 ps + h (was 512 w + 128 tig + 16 i + ...): the four tig
#   lanes' 16-k blocks are adjacent, so the consumers' B-fragment loads from the natural-order token row are
#   bank-conflict free (the old order had the 4 tig lanes 256 B apart: 4-way conflicts, ncu: 77% MIO throttle on
#   that line, ~1.1 us before stage 0); the intermediate buffer is natural order too (no swizzle, cheaper fetcher
#   stores). Same codes and scale bytes per lane, a different lossless permutation in prepare().
# v801 (WP-E2, BAKED for integration) = v800 with the bs 2-8 (4,1,1) k-split last round on by default: MOE_E2_KSXNT1 4
#   (the split tiles' down items in four 2-stage k pieces, fp32 partial slices), MOE_E2_KSPL (only the last round's
#   ceil(r / 32) tiles, when ceil(4 r / grid) < 4), MOE_E2_SPLF (split tokens stay on the fast combine units). Escape
#   MOE_NO_WPE2S = v764's kernels. Only the (4,1,1) kernel differs from v764 (every other kernel byte-identical).
# v800 (WP-E2) = v764 + a k split of the bs 2-16 configs' last round, all off by default (default build = v764's code):
#   MOE_KSXK2 2|4 (existing: KSX-way k pieces for the two-k-warp configs' split tiles, fp32 partial slices) with
#   MOE_E2_KSPL   only the last round's tiles are split (ceil(r / 32) tiles, r = items mod grid), and only when the
#                 r items' KSX-way pieces end before a full round (ceil(KSX r / grid) < KSX)
#   MOE_E2_SPLF   split tokens stay on the fast (token, 1024-column) units: a compact rolled loop over the token's
#                 split slots (held in lanes) loads every k slice of the full fp32 row, rounds it to BF16 (as full-k
#                 pairs' y is), reduces its sum of squares with one CTA barrier; the slow token body stays dead at
#                 compile time (KREDS' loss: it became live)
#   (+ v657's fix: with the early start the epilogue warps read the split tile after the routing)
# v764 (WP-N, BAKED for integration) = v763 with MOE_WPN_1TNB on by default (escape MOE_NO_WPN1T = v752's kernels): only
#   the bs1 kernel moe1t changes (slot hand-offs consumers -> warp 9 -> producer on named barriers, elected-lane
#   producer); every other kernel is byte-identical to v752
# v763 (WP-N) = v752 + MOE_WPN_1TNB (off by default; the default build is v752's code): in moe1t (bs1, with REL1) the two
#   hand-offs of a ring slot are hardware named barriers instead of sleeping try_waits: the 8 consumer warps bar.arrive
#   (id 4 + slot, 288) once their partials are stored, warp 9 bar.syncs on it (no 200 ns suspend), sums them and
#   bar.arrives (id 4 + NS + slot, 64); the producer, now a warp-wide loop, bar.syncs on that and one elect.sync lane
#   posts the expected bytes and issues the stage's copy (no waterfall)
#   MOE_WPN_L3M (off by default) the bs17-32 kernel ((8,4,1) MW 1, which v749 keeps at v730's code) gets the LEAN3
#   elected-lane producer loop and the combined weight + scale blocks, with mbarrier slot waits (lane 0 try_wait +
#   __syncwarp) instead of NBAR, so the consumers' code (mbarrier releases) is unchanged
# v752 (WP-E2, BAKED for integration) = v749 + the end-of-call combine without local memory, on by default (escape
#   MOE_NO_WPE2 = v749's kernels):
#   MOE_E2_SSQW  (bs 2-16 fast units) per-slot arrays instead of runtime-indexed plist / wl (which lived on the stack:
#                after the acquire polls' L1 invalidations every read was an L2 round trip), warp 0 polls one lane per
#                slot (relaxed spin, one acquire), one barrier, every load issued before its first use, the 8 slots'
#                shuffle reductions interleaved
#   MOE_E2_SHFL  (bs 17-512 token combine) v730's rolled pair-group loop with the token's pairs held in lanes (lane j:
#                pair j, weight, tile; read by __shfl_sync), one polling lane per pair, nw1 once per CTA
#   MOE_E2_ECL   the next claim's atomic issued once the token's tiles are seen, read after its stores (one barrier)
#   No main kernel keeps a stack frame / local memory any more. Numerics unchanged (same loads, same FP32 order).
# v749 (WP-N, BAKED for integration) = v748 + MOE_WPN_LEAN4 on by default in the 64-token config (bs129-512): the lean
#   loop's steady stages (the slot's previous stage belongs to the same item, and not the item's last stage) run in a
#   sub-loop with no record, no held-slot bookkeeping and an immediate 288-thread barrier count. MOE_WPN_L4ALL: LEAN4 in
#   the (8,4,1) MW 2 / 4 kernels too (wpn_run11's variant); MOE_NO_WPN: every kernel = v730. Kernels that differ from
#   v730: (8,4,1) MW 2 / 4 (= v748's) and (8,8,1); bs1-32 byte-identical to v730.
# v748 (WP-N, BAKED for integration) = v747 with MOE_WPN_NBAR, MOE_WPN_LEAN, MOE_WPN_LWSC, MOE_WPN_LEAN3, MOE_WPN_MW1OFF on by
# default (escape MOE_NO_WPN = v730's kernels). Only the one-k-warp kernels of bs33-512 change ((8,4,1) MW 2 / 4, (8,8,1));
# every other kernel (bs1-32 included) is byte-identical to v730:
#   NBAR   ring-slot release on hardware named barriers (ids 4 + slot): the 8 consumer warps (an item's held last slot:
#          the 2 epilogue warps) bar.arrive, the producer bar.syncs (288 / 96 threads) before refilling the slot
#   LEAN3  once every remaining stage of an item needs no activation wait, the producer runs them in a tight loop in
#          which one elect.sync-elected lane writes the record (first / last stage only), posts the expected bytes and
#          issues the stage's copies from warp-uniform per-item descriptors (ELECT + R2UR + UBLKCP: no per-copy
#          ELECT / BRA.U.ANY waterfall loops, whose divergent issue slowed the producer's SMSP's consumer warps)
#   LWSC   the 32-token config's weights + 6-bit scales as one combined block per stage (the existing lossless
#          wc13_6 / wc2_6 layout of the 64-token config)
# v747 (WP-N) = v746 + MOE_WPN_L3P (with LEAN3; off by default, the default build is v730's code): a down item's stage
#   whose intermediate chunks are not yet known ready polls the tile's chunk counters (16 lanes, one ballot, as the full
#   path) before the lean check, so a ready item enters the elected-lane loop from that stage (its first stage included)
# v746 (WP-N) = v745 + (off by default; the default build is v730's code):
#   MOE_WPN_L3T     LEAN3 loop trims: the record written in a branch (not predicated register moves every stage), the
#                   named-barrier sync with an immediate thread count (two call sites instead of a packed register count)
#   MOE_WPN_MW1OFF  NBAR / LEAN off in the (8,4,1) MW 1 kernel (bs17-32): that kernel keeps v730's code
# v745 (WP-N) = v744 + (off by default; the default build is v730's code):
#   MOE_WPN_HALFW  (timing, wrong results) the one-k-warp configs' full-path weight copy moves half the bytes (rows 0-127):
#                  the producer's instructions unchanged, half the bulk-copy bytes it issues
#   MOE_WPN_SPLITW (with the full path) the weights as two 16 KB copies (lanes 0 and 2): the same bytes, one copy more
#   MOE_WPN_NBC8   MOE_WPN_NBAR's named-barrier release only in the 64-token config (bs129-512)
# v744 (WP-N) = v743 + MOE_WPN_LEAN3 (with MOE_WPN_LEAN, MOE_WPN_NBAR, MOE_WPN_LWSC; off by default, the default build is
#   v730's code): once every remaining stage of an item is lean, the producer runs them in a tight loop in which ONE lane
#   (elect.sync) writes the record (first / last stage), posts the expected bytes and issues the stage's copies (the
#   combined weights + scales block, the activation block or the 4 wgmma k chunks) from warp-uniform per-item
#   descriptors: ptxas emits ELECT + R2UR + UBLKCP per copy instead of the ~15-instruction ELECT / BRA.U.ANY waterfall
# v743 (WP-N) = v742 + MOE_WPN_LEAN2 (with MOE_WPN_LEAN and MOE_WPN_NBAR; off by default, the default build is v730's
#   code): once every remaining stage of an item is lean (gate/up gathered; down: all its remaining intermediate chunks
#   seen ready), the producer runs them in a tight inner loop (slot, barrier and record bookkeeping only: no per-stage
#   path selection, early / dependency / gather checks)
# v742 (WP-N) = v741 + (all off by default; the default build is v730's code):
#   MOE_WPN_LEAN   the asynchronous-epilogue one-k-warp configs' producer: every stage whose activations need no wait (gate/up
#                  once gathered, down once its intermediate chunks are seen ready) takes a lean path: one slot wait (named
#                  barrier with MOE_WPN_NBAR, else the mbarrier), the record only at an item's first / last stage, the
#                  expect-tx, and ALL the stage's bulk copies (weights, scales, activations) in one lane-parallel copy whose
#                  per-lane descriptor (source, stride, slot offset, bytes, policy) is computed once per item; the other
#                  stages keep the full path
#   MOE_WPN_LWSC   (with LEAN) the 32-token config's weights and 6-bit scales as one combined block per stage (the 64-token
#                  config's lossless WSC layout, wc13_6 / wc2_6): one copy fewer per stage
#   MOE_WPN_PBL n  (timing) n iterations of a non-unrolled 4-LOP3 loop per producer stage (dynamic instructions with a tiny
#                  code footprint, against MOE_WPN_PBUSY's unrolled block)
# v741 (WP-N) = v740 + MOE_WPN_NBAR (off by default; the default build is v730's code): in the asynchronous-epilogue
#   one-k-warp configs ((8,4,1) bs17-128, (8,8,1) bs129-512) a ring slot's release is a hardware named barrier
#   (id MOE_WPN_NBID + slot): the 8 consumer warps (or, for an item's held last slot, the 2 epilogue warps) bar.arrive
#   after their last read, the producer bar.syncs (288 or 96 threads) before refilling the slot: no try_wait polls or
#   NANOSLEEP.SYNCS wake-ups on SMSP0, hardware wake. MOE_WPN_NBF: + fence.proxy.async.shared::cta after the producer's
#   bar.sync (generic-proxy reads ordered before the async-proxy refill; CUTLASS's mbarrier release has no fence).
# v740 (WP-N) = v730 + diagnostics of the producer's cost on its SMSP (all off by default; the default build is v730's code):
#   MOE_WPN_TRACE   per CTA, the first 256 stages: producer slot-acquired / copies-issued clock64, every consumer warp's
#                   data-ready / compute-done clock64, stage meta (ctr[(1 << 20) + 65536 + (cta * 256 + stage) * 20 ..]),
#                   word 19: the producer's empty-slot wait iterations (try_wait returns false) for that stage
#   MOE_WPN_PBUSY n (timing) n extra producer instructions per stage after the copies, 4 independent chains; MOE_WPN_PBK
#                   0 = LOP3 (ALU pipe), 1 = FFMA (FMA pipe), 2 = IMAD, 3 = MUFU.EX2 (XU pipe), 4 = SHFL (MIO)
#   MOE_WPN_PRE n   (timing) the PBUSY instructions before the slot wait instead (right after the previous stage's copies)
#   MOE_WPN_NOREC   (timing) the stage record (3 STS.128) written only at an item's first and last stages
# v730 (planner integration) = v695 (WP-Z: SDEC, GDIV32/GDIV32B, EHOIST, bs129-512 KRED tail split) + WP-W v664 MOE_WPW_FSW
# (shorter SwiGLU in the asynchronous epilogue of (8,4,1)/(8,8,1)) on by default; MOE_NO_FSW turns FSW off
# v695 (WP-Z, BAKED for integration) = v694 with MOE_WZ_SDEC, MOE_WZ_GDIV32, MOE_WZ_GDIV32B, MOE_WZ_EHOIST and the
# bs129-512 tail split MOE_KSX8 4 / MOE_SPLW8 0.6f on by default (escape switch MOE_NO_WPZ = v655's kernels). Only the
# (8, 4, 1) kernels (bs 17-128) and the (8, 8, 1) kernels (bs 129-512) differ from v655:
#   SDEC     the k-split queue decode, the producer's stage count / k offset and the consumers' stage count use each
#            branch's compile-time KS2 / KSX (v655 called a 16-bit division subroutine per down item on the producer)
#   GDIV32/B the gathers' pair ranges and the KRED zeroing ranges in 32-bit arithmetic (no 64-bit division calls on
#            the cold startup paths)
#   EHOIST   the epilogue warps' full-k down-item store loop hoisted out of the k-split branch
#   KSX8 4, SPLW8 0.6f  (8, 8, 1): the last ceil(0.6 * grid / 16) tiles' down items in 4 k pieces; the pieces add fp32
#            rows into one zeroed accumulator row per pair (WP-K's KRED, the zeroing by the GCP warps 9-11 after their
#            gather, before their CB[3] release); the combine reads that row. FP32 accumulation throughout.
# v694 (WP-Z) = v693 + MOE_WZ_EHOIST: the epilogue warps' down-item store loop with the full-k branch hoisted (the
# full-k loop is v655's; k-split pieces take a separate loop)
# v693 (WP-Z, bs256) = v692 + MOE_WZ_KSXR (bisection mask of the split path's roles; default 31 = v692) + MOE_WZ_GDIV32B
# (the consumers' gather pair range and its KRED zeroing range in 32-bit arithmetic: the (8,4,1) kernels' cold startup
# path calls the 64-bit division subroutine 4 times)
# v692 (WP-Z, bs256) = v691 + MOE_WZ_SDEC: the split path's item decode / stage counts without runtime divisions
# (v656's `rb = j / kss`, `16 / (KW * kss)`, `ks * (16 / kss)` became a 16-bit division subroutine call per down item
# on the starved producer; here each branch uses its compile-time KS2 / KSX). Default (KSX8 1) = v655's kernels.
# v691 (WP-Z, bs256) = v690 + WP-K's v656 KRED split path for the GCP config (MOE_KSX8 > 1, MOE_DSPL8; default
# KSX8 1 = v655's kernels) + MOE_WZ_GDIV32: the GCP gather's pair range (and v656's zeroing range) with 32-bit
# arithmetic (v655 calls the 64-bit division subroutine twice on the cold startup path; the values are the same:
# np_all * grid < 2^31).
# v690 (WP-Z, bs256) = v655 + startup switches for the 64-token GCP config (8, 8, 1), all off by default (defaults
# compile to v655's kernels):
#   MOE_WZ_GTR     (trace builds) GCP gather stamps in the MOE_TRS signal-trace words: plr seen, rows landed, rows
#                  converted, released (dev/wpz_start.py prints them)
#   MOE_WZ_WDELAY  the producer issues no weights until this CTA's own GCP gather is released (warp 9 arrives on
#                  the otherwise unused eis mbarrier after its red.release): the gather's x reads and its release
#                  (a gpu-scope fence that waits for the SM's in-flight TMA loads) no longer sit behind the first
#                  stages' weight burst.
# v655 (WP-K, BAKED for integration) = v654 with MOE_KRED, MOE_XDIR, MOE_XREL and MOE_GATHER_MIN0 5 on by default
# (escape switch MOE_NO_WPK = v567's kernels). All four touch only the (8, 4, 1) kernels (bs 17-128); every other
# kernel is byte-identical to v567. wpk_run4/5 (jm 100 reps, 4 copies vs v567 x2): bs32 x1.017..1.021, bs128
# x1.005..1.008.
# v654 (WP-K) = v653 + MOE_XREL (off by default): in the (8, 4, 1) gathering config the gather's gpu-scope release
# (CB[3] += 1) moves from consumer thread 0 to the signaler warp (idle until the first item ends), which waits on the
# rdy mbarrier the consumers arrive on after their gather barrier; a gpu release (MEMBAR) waits behind the SM's
# in-flight loads, which MOE_XDIR makes 3 stages deeper at that moment, and blocked consumer warp 0 there.
# v653 (WP-K) = v567 + both WP-K switches (each off by default): MOE_XDIR (v651) and MOE_KRED (v652)
# v651 (WP-K) = v567 + MOE_XDIR (off by default; without it the source compiles to v567's kernels): in the one-k-warp
# 32-token config (8, 4, 1) (gathering config, bs 17-128; MOE_XDIR_MW limits it to MW <= that, e.g. 1 = bs 17-32) a
# CTA's FIRST item, when it is a gate/up item of an mma.sync tile (< WGMIN token groups), takes its activation rows
# straight from x (one 512-B bulk copy per token row per stage, as the bs 2-16 configs do) once the pair list is
# built (mbarrier plr, arrived by the consumers before they gather), so neither its x copies nor its later stages'
# weights wait for the all-CTA gather barrier (whose writers' red.release sits behind the SM's in-flight loads).
# Later items keep the gathered rows. Consumers, layouts and routing unchanged.
# v652 (WP-K) = v567 + MOE_KRED (off by default; without it the source compiles to v567's kernels): in the one-k-warp
# 32-token config (8, 4, 1) (bs 17-128, a gathering config) the k-split tail down pieces ADD their fp32 rows into one
# accumulator row per pair (red.global.add.v4.f32 into ypart slice 0, fire-and-forget, no fence or atomic return)
# instead of storing KSX separate partials; the split pairs' accumulator rows are zeroed by the consumers in the
# gather phase (ordered before every piece by the gather's release / the producers' acquires); the combine reads one
# fp32 row per split pair instead of KSX. Signals and counts unchanged. (FP32 accumulation; the add order of the
# 4 pieces varies from call to call.)
# v567 (WP-B1, BAKED for a judge check) = v563 with MOE1T_WARM on by default. M = 1 runs the two-phase kernel moe1t
# (escape: define MOE1_NO_TWO for v610's moe1); moe1t defaults HSUS, REL1, WARM (escapes MOE1T_NO_HSUS, MOE1T_NO_REL1,
# MOE1T_NO_WARM); off: S6, TAGSS, TOUCH, TAIL2 (measured losses). Main kernels: v610's source, unchanged.
# v563 (WP-B1) = v562 + two moe1t defaults (escape switches MOE1T_NO_HSUS, MOE1T_NO_REL1): HSUS = warps 9 and 10 wait
# with a 200 ns suspend hint (their hot spins took issue slots from the consumer warps on SMSPs 1 and 2); REL1 = the
# partial slots are the ring slots: a consumer warp arrives once per stage (pfull), warp 9 releases the slot (empty)
# v562 (WP-B1) = v561 + MOE1T_TAIL2: stage blocks laid out [scales][k half 0 words][k half 1 words]; each CTA's last
# stage is copied in two halves on two mbarriers, so the consumers compute its first half while the second lands
# v561 (WP-B1) = v560 + MOE1T_S6 (6-bit block scales in moe1t: 35 KB stages, the S6O pair decode; used when every
# scale is 0 or 0x40..0x7F), MOE1T_WARM (a discarded first loop iteration on the empty ring warms the stage code) and
# MOE1T_TAGSS (per-CTA sums of squares as epoch-tagged words: no atomics, no arrival counter or fence at the end),
# MOE1T_TOUCH (each CTA's own lines of the tagged buffers written at entry, so polls hit L2 instead of DRAM)
# v560 (WP-B1) = v610 + a two-phase one-token kernel (moe1t, MOE1_TWO on by default; escape: define MOE1_NO_TWO):
# phase A gate/up items of 16 rows x full K, phase B down rows of 16 x full K, epoch-tagged intermediates, a
# distributed combine; BF16 x / intermediate / dequantized weights, FP32 accumulation as everywhere
# v610 (planner) = v496 + WP-L v304 (MOE_GCP, GCP_NT=8 baked) + WP-1C v499 (MOE1_DSEL baked)
# v304 (WP-L) = v496 + WP-L switches, all off by default: MOE_WREMAP (helper warps on physical warps 0-3), MOE_GCP
# (+ MOE_GCP_NT: the gather on warps 9-11 via cp.async for the configs with >= MOE_GCP_NT token groups)
"""Routed NVFP4 experts on Hopper in one persistent CUDA kernel (compiled in-process with NVRTC).

prepare() permutes each local expert's packed E2M1 codes and E4M3 block scales into the order the
kernel's TMA stages and mma.sync fragments read them: a lossless bit and byte permutation, the
same NVFP4 values in the same number of bytes. Nothing is dequantized ahead of time.

One launch per call, one CTA per SM:
  routing   every CTA builds the same per-expert pair lists and token tiles (largest experts
            first) in shared memory from topk_ids, deterministically.
  experts   a dynamic queue of items: (token tile, block of weight rows, k-split) of the gate/up
            GEMM, then of the down GEMM. A producer warp streams an item's weights, scales and
            activation rows into a shared-memory ring with cp.async.bulk; eight consumer warps
            unpack E2M1 to BF16 in registers (exact: E2M1 x E4M3 fits BF16), run mma.sync
            m16n8k16 with FP32 accumulation and apply the FP32 global scale after. Gate/up items
            end with SwiGLU and write the BF16 intermediate; a down item streams its weights,
            waits for its tile's gate/up items, then writes FP32 partial outputs.
  combine   once every down item is done: per token, each local expert output's RMSNorm
            (scaled by 1 + w first), weighted by its routing weight and summed, in BF16.
Work counters live in a small workspace that the last CTA to finish resets for the next call.
"""

import ctypes
import re
from typing import TypedDict

import torch


class Weights(TypedDict):
    w13: torch.Tensor          # uint8 [256, 2I, H/2], gate rows [0, I) then up rows [I, 2I), packed E2M1
    w13_sf: torch.Tensor       # float8_e4m3fn [256, 2I, H/16]
    w13_gs: torch.Tensor       # float32 [256]
    w2: torch.Tensor           # uint8 [256, H, I/2]
    w2_sf: torch.Tensor        # float8_e4m3fn [256, H, I/16]
    w2_gs: torch.Tensor        # float32 [256]
    post_norm_w: torch.Tensor  # bfloat16 [H], the post-expert RMSNorm's weight (applied as 1 + w)


class Config(TypedDict):
    bs: int           # tokens, M
    d_hidden: int     # H = 4096, the width the MoE block runs its experts at
    d_expert: int     # I = 4096
    n_experts: int    # 256 experts in the model
    local_start: int  # this GPU computes experts [local_start, local_start + local_count)
    local_count: int  # 32: one GPU under 8-way expert parallelism
    top_k: int        # 8
    sharding: str     # "ep8"


class Inputs(TypedDict):
    hidden_states: torch.Tensor  # bfloat16 [M, H]
    topk_ids: torch.Tensor       # int32 [M, 8], global expert ids (0-255)
    topk_weights: torch.Tensor   # float32 [M, 8]
    config: Config


H = 4096
I = 4096
TOPK = 8
NLOCAL = 32
MAX_M = 512          # larger batches take the PyTorch path
ONE_TOKEN = True     # M = 1: the fused one-token kernel

NS_MAX = 4           # ring stages: as many as shared memory holds, at most this
CTR_WORDS = 16384    # workspace counters: [0] queue head, [1] down items done, [2] CTAs done, [3] gathered, [8..] per tile x k chunk
SMEM_MAX = 232448

CUDA_SRC = r"""#ifndef MOES_NO_1PU
#define MOES_1PU
#endif
#ifndef DLM_NO_CF
#define DLM_CF
#endif
#define SS_O16 8
#define SS_K32 18432
#define DV_PEW
#define DV_PGW
#define DV_PEWM 4
#define DV_PGWM 4
#ifndef MOE_NO_IL
#define MOE_IL
#define MOE_IL_M 2
#define MOE_IL_K 53248
#endif
#define SU_EP
#ifndef SU_EPN
#define SU_EPN 1
#endif
#define SU_EPP
#define SU_EPPM 2
#define MOE_FT_PAR
#define MOE_FT_PARM 3
#define MOE_FT_GSD
#define MOE_FT_CFG 4
#define MOE_HELP_ED
#define MOE_HELP_KM 2
#define MOE_WPMIX 1
#ifndef MOE_NO_W0  // (v3101, WP-W0: bs9-16 (4,2,1) item end: 32-bit record stores + buffer test before the slot release)
#ifndef MOE_W0_RA
#define MOE_W0_RA
#define MOE_W0_RA_M 2
#endif
#ifndef MOE_W0_ET
#define MOE_W0_ET
#define MOE_W0_ET_M 2
#endif
#endif
#ifndef MOE_NO_CGS2KS  // (v2714: the (4,2,1) k-split last round, 2-way pieces, KRS buffer)
#ifndef MOE_E2_KSXNT2
#define MOE_E2_KSXNT2 2
#endif
#endif
#ifndef MOE_LATE9
#define MOE_LATE9 1500
#endif
#ifndef MOE_LATE9_CFG
#define MOE_LATE9_CFG 1
#endif
#define MOE_END_RO
#define MOE_CGS_ROK 514
#define MOE_S5R
#define MOE_S5R_NO16
#define MOE_S5R_NO8
#if defined(MOE_S5R) && !defined(MOE_S5R_FIT)
#undef MOE_S5R  // (MOE_S5R: a row of these weights does not fit the 5-bit layout: the S6O build, = the default one)
#endif
#define MOE_NO_WPE2S
#define MOE_E2_SPLF
#ifndef MOE_E2_KSXNT1
#define MOE_E2_KSXNT1 4
#endif
#ifndef MOE_SPLW
#define MOE_SPLW (KW>1?0.75f:1.0f)
#endif
#define MOE_GATHER_MIN0 (MW<8?9:5)
#ifndef MOE_L2_CLD
#define MOE_L2_CLD 3
#endif
#define MOE_L2_CLDI
// v2305 (WP-IT2): bs17-32 / (8,8,1) item-end staging (MOE_NO_WPIT2: off)
#ifndef MOE_NO_WPIT2
#ifndef MOE_IT2_XS
#define MOE_IT2_XS
#endif
#ifndef MOE_NO_WPIT
#ifndef MOE_IT2_S6E
#define MOE_IT2_S6E
#endif
#endif
#ifndef MOE_IT_XSF
#define MOE_IT_XSF
#endif
#endif
// v2107 (WP-IT): the (8,8,1) item transition (MOE_NO_WPIT: off)
#ifndef MOE_NO_WPIT
#define MOE_IT_XS
#define MOE_IT_S6E
#ifndef MOE_WPA_TMG_ALL
#define MOE_WPA_TMG_ALL
#endif
#endif

// v969 (WP-RT): startup switches of the one-k-warp kernels (MOE_NO_WPRT: off)
#ifndef MOE_NO_WPRT
#define MOE_RT_FR
#define MOE_RT_PL
#define MOE_RT_INIT
#define MOE_RT_WREL
#endif
// v944 (WP-WG): the bs65-128 (8,4,1) kernel's wgmma items through MOE_WGSN (MOE_NO_WPWG: off)
#ifndef MOE_NO_WPWG
#define MOE_WGSN
#ifndef MOE_WGSN_NT
#define MOE_WGSN_NT 4
#endif
#endif
// v764 (WP-N): moe1t slot hand-offs on named barriers (MOE_NO_WPN1T: off)
#ifndef MOE_NO_WPN1T
#define MOE_WPN_1TNB
#endif
// v748 (WP-N): named-barrier slot release + lean elected-lane producer loop for the one-k-warp kernels of bs33-512
// (MOE_NO_WPN: off)
#ifndef MOE_NO_WPN
#define MOE_WPN_NBAR
#define MOE_WPN_LEAN
#define MOE_WPN_LWSC
#define MOE_WPN_LEAN3
#define MOE_WPN_MW1OFF
#define MOE_WPN_LEAN4
#endif
// v730: WP-W FSW baked in (MOE_NO_FSW: off)
#ifndef MOE_NO_WP32  // (v837, WP-32: the bs17-32 fast start)
#define MOE_WP32_FST
#endif
#ifndef MOE_NO_WPE2K  // (v894, WP-E2: see the header)
#define MOE_E2_KRS
#define MOE_E2_SPE
#endif
#ifndef MOE_NO_WPE2G  // (v916, WP-E2: see the header)
#define MOE_E2_EWG2
#endif
#ifndef MOE_NO_WPE2S  // (v801, WP-E2: the bs 2-8 k-split last round)
#define MOE_E2_KSXNT1 4
#define MOE_E2_KSPL
#define MOE_E2_SPLF
#endif
#ifndef MOE_NO_WPE2  // (v752, WP-E2: see the header)
#define MOE_E2_SSQW
#define MOE_E2_SHFL
#define MOE_E2_ECL
#endif
#ifndef MOE_NO_FSW
#define MOE_WPW_FSW
#endif
// v655 (WP-K): wpq.md levers #4 (MOE_KRED: split pieces add into one fp32 row per pair) and #5 (MOE_XDIR + MOE_XREL:
// the first item's x rows straight from x, the gather's gpu release on the signaler warp; MOE_GATHER_MIN0 5: no
// warm-up stage in the (8, 4, 1) kernels) baked in; MOE_NO_WPK turns all four off
#ifndef MOE_NO_WPZ  // (v695, WP-Z: see the header)
#define MOE_WZ_SDEC
#define MOE_WZ_GDIV32
#define MOE_WZ_GDIV32B
#define MOE_WZ_EHOIST
#ifndef MOE_KSX8
#define MOE_KSX8 4
#endif
#ifndef MOE_SPLW8
#define MOE_SPLW8 0.6f
#endif
#endif
#ifndef MOE_NO_WPK
#define MOE_KRED
#define MOE_XDIR
#define MOE_XREL
#ifndef MOE_GATHER_MIN0
#define MOE_GATHER_MIN0 5
#endif
#endif
// v610 (planner integration): WP-L MOE_GCP + MOE_GCP_NT 8 baked in (bs256 +0.3%)
#ifndef MOE_NO_GCP
#define MOE_GCP
#define MOE_GCP_NT 8
#endif

// v499 (WP-1C) = v497 with MOE1_DSEL baked in (escape switch MOE1_NO_DSEL); MOE1_EFL / MOE1_TRS stay off
//   (wp1c_run8/9: DSEL +0.4..+1.2% bs1 over v496's control copies, 4 measurements; EFL no gain)
#ifndef MOE1_NO_DSEL
#define MOE1_DSEL
#endif
// v497 (WP-1C) = v496 + one-token-kernel switches (BF16 / FP32 as v496):
//   MOE1_DSEL (with MOE1_DN): the down stage's two scales of a row-group pair in ONE BF16 pair register (one PRMT +
//     one IMAD per row-group pair instead of two each), applied by the multiplies' operand selectors (dequant_o)
//   MOE1_EFL: at the expert's last unit in this CTA each down half goes to yacc right after its stage (WP-1's
//     MOE_W1EFL idea): the last unit's 16 KB flush no longer sits after its last stage
//   MOE1_TRS: (timing) per-stage ready / computed globaltimer stamps of warps 0 and 5 in trc[4096 ..]
// v496 (WP-1C) = v365 + two one-token-kernel (moe1) changes, both BF16 / FP32-accumulation like v365:
//   MOE1_ABAR: the SwiGLU's first CTA barrier off the critical path: warp 1 bar.syncs on the k-warps' partials
//     (named barrier 2), computes the 32 intermediates and bar.arrives on barrier 3; the other warps only arrive on
//     barrier 2, go on to the first down stage (full-barrier wait, words and scales loaded) and bar.sync on barrier 3
//     just before reading their B fragments (wp1c_run5/6 with DN: bs1 +1.8-2.1% vs v601)
//   MOE1_DN: WP-1's v400 MOE_W1DN: w2 slices re-laid in prepare() so a lane's 8 k values of a row share one scale
//     block: one scale word per row-group pair in the down stage, the B fragments one LDS.128 (-64 instr per stage)
//   escape switches: MOE1_NO_ABAR, MOE1_NO_DN
#ifndef MOE1_NO_ABAR
#define MOE1_ABAR
#endif
#ifndef MOE1_NO_DN
#define MOE1_DN
#endif
// v365 (WP-S merge) = WP-E's v475 (BF16-only) with MOE_S6O + MOE_S6X baked in, plus WP-S's v363 items baked in:
//   MOE_WPS_SEPI  barrier-free item epilogue on warps 10-11 for the bs <= 8 and bs 9-16 configs (consumers release
//                 the last slot at once, stage their accumulators -- MOE_S6O's x64 already applied at the item end --
//                 in dedicated buffers and arrive on an mbarrier; warps 10-11 do the rest of the epilogue)
//   MOE_WPS_WBLK  those configs' stage weights + scales (the S6O-packed bytes) as one block per (expert, item, stage)
//   MOE_WPS_ESUS / MOE_WPS_SSUS  200 ns suspend hints for the epilogue warps' and the signaler's waits
// (switches off: MOE_NO_S6O, MOE_NO_S6X, MOE_NO_WPS_SEPI, MOE_NO_WPS_WBLK, MOE_NO_WPS_SUS)
#ifndef MOE_NO_S6O
#define MOE_S6O
#endif
#ifndef MOE_NO_S6X
#define MOE_S6X
#endif
#ifndef MOE_NO_WPS_SEPI
#define MOE_WPS_SEPI
#endif
#ifndef MOE_NO_WPS_WBLK
#define MOE_WPS_WBLK
#endif
#ifndef MOE_NO_WPS_SUS
#ifndef MOE_WPS_ESUS
#define MOE_WPS_ESUS 200
#endif
#ifndef MOE_WPS_SSUS
#define MOE_WPS_SSUS 200
#endif
#endif
// v475 = v472 with v601's rule (no MOE_F16 / MOE_F16_NT4: BF16 operands, FP32 accumulation everywhere); MOE_S6O +
// MOE_S6X then give 6-bit scales with the BF16 S6O decode to every main-kernel config, BF16 wgmma tiles included
// v470 (WP-E, energy and bytes at bs128/256) = v200 + switches, all off by default:
//   MOE_CLK   per CTA, consumer thread 0's (globaltimer, clock64) at its start, at up to 13 item starts
//             and at its end, in ctr[40000 + 32 cta ..] (the in-kernel SM clock; timing only)
//   MOE_ZPAD  padded token columns of the one-k-warp configs' tensor tiles read exact zeros: the
//             mma.sync B fragments of the last group's padding lanes come from a zeroed 1 KB past the
//             ring, and the wgmma tiles' padding rows of the gathered x and the intermediate are
//             written as zeros (data-dependent tensor power under the power cap)
#if defined(MOE_S6O) && defined(MOE_HSPL)
#error "MOE_S6O: the MOE_HSPL half items' epilogue does not apply the 6-bit configs' product factor"
#endif
// v169 = v166 with the measured gains of 2026-10-25 on by default: routing ids and global scales
// loaded before the first barriers (MOE_HOIST), post-norm weights in shared memory for the
// one-group configs (MOE_NW1S), two counter sets chosen by a parity word instead of the end
// arrival and reset (MOE_PAR), producer warpgroup at 72 registers (MOE_PREG).
#define MOE_HOIST
#define MOE_NW1S
#define MOE_PREG 72
#ifndef MOE_NO_PAR  // (v195: MOE_NO_PAR, an A/B of the two counter sets)
#define MOE_PAR
#endif
// v171: + MOE_YLOC (one-token kernel: contiguous unit blocks per CTA, down partials summed per
// CTA in shared memory and added into yacc once per expert: ~3x fewer global atomics)
#define MOE_YLOC
// v172: + MOE_W13F (one-token kernel: each unit's gate/up stage stored contiguous, a lossless
// repack in prepare(): 2 copies per stage instead of 8) and 128 one-token CTAs (every CTA then has
// exactly one unit per local expert: 128 units per expert)
#define MOE_W13F
// v177: + MOE_F16 (the 64-token config's wgmma tiles on FP16 operands and FP16 accumulators: the
// same NVFP4 codes re-laid for an FP16 decode in prepare(); activations BF16-valued, held as FP16)
// (v601 rule: BF16 wherever SGLang uses BF16) MOE_F16 stays undefined
// v200: the 16-token config's post-norm weights in the 16 KB gap before the ring (MOE_NW1GAP: bs16 +0.8-1.0%)
// (MOE_BOT1 measured -1.7% at bs16 on judge-matched routings: off)
#ifndef MOE_NO_NW1GAP
#define MOE_NW1GAP
#endif
// v198: bs 9-16 on 16-token tiles (4, 2, 1) with the fast combine (MOE_SSQ_KW2); MOE_DEADACC (the token groups
// above an item's count dead through its stage loop) and MOE_STAGE_NTL (the epilogue stages only the item's groups)
#ifndef MOE_NO_SSQ_KW2
#define MOE_SSQ_KW2
#endif
#ifndef MOE_NO_DEADACC
#define MOE_DEADACC
#endif
#ifndef MOE_NO_STAGE_NTL
#define MOE_STAGE_NTL
#endif
#ifndef MOE_NO_EARLY_NT2
#define MOE_EARLY_NT2
#endif
// v196: the early start on the bs 8-16 config with the two counter sets kept and 2 early stages
// (judge-matched routings: bs16 +0.8..1.0%, bs8 flat)
#ifndef MOE_NO_EARLY_ALL
#define MOE_EARLY_ALL
#define MOE_EARLY_PAR
#ifndef MOE_EARLY_NS
#define MOE_EARLY_NS 2
#endif
#endif
// v195: MOE_NO_PAR (A/B switch) and MOE_EARLY_PAR (the two counter sets with the early start)
// v194: the early start's scale copies sized by SRG (6-bit scales), so MOE_EARLY_ALL can run the bs 8-16 config
// v192: + MOE_F16_NT4 (the 32-token config's wgmma tiles on FP16 operands and accumulators too) and bs 17-32
// on the 32-token config (8, 4, 1) instead of (8, 2, 1): judge-matched routings, bs32 +1.1..1.5%, bs128 +0..0.2%
// (v601 rule: BF16 wherever SGLang uses BF16) MOE_F16_NT4 stays undefined
// the main kernel streams weights with plain bulk copies unless MOE_TMAP_MAIN (tensor maps)
#ifndef MOE_TMAP_MAIN
#define MOE_NO_TMAP
#endif
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
#define DEVI __device__ __forceinline__
#ifdef MOE_IT_BS
#define MOE_IT_BSV true
#else
#define MOE_IT_BSV false
#endif
#ifdef MOE_IT_BST
#define MOE_IT_BSTV true
#else
#define MOE_IT_BSTV false
#endif
#ifdef MOE_IT_BF
#define MOE_IT_BFV true
#else
#define MOE_IT_BFV false
#endif
#ifdef MOE_IT_XS
#define MOE_IT_XSV true
#else
#define MOE_IT_XSV false
#endif
#ifdef MOE_IT_XSB
#define MOE_IT_XSBV true
#else
#define MOE_IT_XSBV false
#endif
#ifdef MOE_IT_S6E
#define MOE_IT_S6EV true
#else
#define MOE_IT_S6EV false
#endif
#ifdef MOE_IT_XSF
#ifndef MOE_IT_XSF_M
#define MOE_IT_XSF_M 3
#endif
#else
#define MOE_IT_XSF_M 0
#endif
#ifdef MOE_CGS_DZ
#ifndef MOE_CGS_DZ_M
#define MOE_CGS_DZ_M 1
#endif
#ifndef MOE_CGS_DZF
#define MOE_CGS_DZF 0
#endif
#else
#define MOE_CGS_DZ_M 0
#define MOE_CGS_DZF 0
#endif
// (MOE_CGS_DZ, WP-CGS) the kernels whose item paths zero their own accumulator groups (used inside moe_body, after ITX)
#define CDZK ((((MOE_CGS_DZ_M) & 1) && ITX) || (((MOE_CGS_DZ_M) & 2) && IT2X))
#ifdef MOE_IT2_BS
#define MOE_IT2_BSV true
#else
#define MOE_IT2_BSV false
#endif
#ifdef MOE_IT2_BST
#define MOE_IT2_BSTV true
#else
#define MOE_IT2_BSTV false
#endif
#ifdef MOE_IT2_BF
#define MOE_IT2_BFV true
#else
#define MOE_IT2_BFV false
#endif
#ifdef MOE_IT2_XS
#define MOE_IT2_XSV true
#else
#define MOE_IT2_XSV false
#endif
#ifdef MOE_IT2_XSB
#ifndef MOE_IT2_XS
#error "MOE_IT2_XSB needs MOE_IT2_XS"
#endif
#define MOE_IT2_XSBV true
#else
#define MOE_IT2_XSBV false
#endif
#ifdef MOE_IT2_S6E
#ifndef MOE_IT_S6E
#error "MOE_IT2_S6E needs MOE_IT_S6E"
#endif
#define MOE_IT2_S6EV true
#else
#define MOE_IT2_S6EV false
#endif
// (WP-IT2) the bs17-32 kernel (8,4,1) MW 1 (used inside moe_body)
#define IT2K (AEPI && KW == 1 && NT == 4 && MW == 1)
// (MOE_IT2_XS) its items of <= 8 tokens stage past the slot's first 8 activation rows
#define IT2X (IT2K && MOE_IT2_XSV && !MOE_XB0V && HASWG && WGMIN == 3 && MOE_WPA_BUFB > 0)
#define IT2XOFF (WB + SB + 8 * XP)
// (MOE_IT_S6E) the x64 of MOE_S6O applied by the epilogue warps (the (8,8,1) TMP kernels; used inside moe_body)
#define ITE (S6 && MOE_S6OV && (ITK || (MOE_IT2_S6EV && IT2K)) && !MOE_XB0V && MW <= 8 && MOE_WPA_BUFB > 0)
// (WP-W0) consumer item-end trims; kernel class bits: 1 (4,1,1) SEPI, 2 (4,2,1) SEPI, 4 (8,4,1) MW1, 8 (8,8,1) MW<=8
#define W0KB (SEPIC ? (NT == 1 ? 1 : 2) : (IT2K ? 4 : ((ITK && MW == 4) ? 8 : ((ITK && MW == 8) ? 16 : 0))))
#ifdef MOE_W0_S6E
#ifndef MOE_W0_S6E_M
#define MOE_W0_S6E_M 3
#endif
#else
#undef MOE_W0_S6E_M
#define MOE_W0_S6E_M 0
#endif
#define W0SEK (SEPIC && S6 && MOE_S6OV && ((MOE_W0_S6E_M) & W0KB))  // (MOE_W0_S6E: x64 by the SEPI epilogue warps)
#ifdef MOE_W0_SA
#ifndef MOE_W0_SA_M
#define MOE_W0_SA_M 31
#endif
#ifndef MOE_W0_SA_S
#define MOE_W0_SA_S 7
#endif
#else
#undef MOE_W0_SA_M
#define MOE_W0_SA_M 0
#define MOE_W0_SA_S 0
#endif
#define W0SA(site) (((MOE_W0_SA_M) & W0KB) && ((MOE_W0_SA_S) & (site)))
#ifdef MOE_W0_ET
#ifndef MOE_W0_ET_M
#define MOE_W0_ET_M 3
#endif
#else
#undef MOE_W0_ET_M
#define MOE_W0_ET_M 0
#endif
#define W0ETK ((MOE_W0_ET_M) & W0KB)
#ifndef MOE_W0_ETF
#define MOE_W0_ETF 0
#endif
#ifndef MOE_W0_RW
#define MOE_W0_RW 0
#endif
#ifdef MOE_W0_TS
#ifndef MOE_W0_TSB
#define MOE_W0_TSB (1 << 22)
#endif
DEVI u32 w0_clk() { u64 t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t)); return (u32)t; }
#define W0TS(k, q) do { if ((warp == 0 || warp == 7) && lane == 0 && (q) < 64) P.ctr[MOE_W0_TSB + (blockIdx.x * 64 + (q)) * 16 + (warp ? 8 : 0) + (k)] = (int)w0_clk(); } while (0)
#define W0TSV(k, q, v) do { if ((warp == 0 || warp == 7) && lane == 0 && (q) < 64) P.ctr[MOE_W0_TSB + (blockIdx.x * 64 + (q)) * 16 + (warp ? 8 : 0) + (k)] = (int)(v); } while (0)
#else
#define W0TS(k, q) do { } while (0)
#define W0TSV(k, q, v) do { } while (0)
#endif
#ifdef MOE_W0_RA
#ifndef MOE_W0_RA_M
#define MOE_W0_RA_M 3
#endif
#define MOE_W0_RAV ((MOE_W0_RA_M) & W0KB)
#else
#define MOE_W0_RAV false
#endif
#ifdef MOE_W0_SX
#define W0SXK (SEPIC && S6 && MOE_S6OV && !W0SEK)  // (MOE_W0_SX: x64 at the SEPI staging store)
#else
#define W0SXK false
#endif
#ifdef MOE_W0_CS
#ifndef MOE_W0_CS_M
#define MOE_W0_CS_M 28
#endif
#else
#undef MOE_W0_CS_M
#define MOE_W0_CS_M 0
#endif
#define W0CSK (AEPI && !SEPIC && ((MOE_W0_CS_M) & W0KB))  // (MOE_W0_CS: no per-item aq_slot store)
#ifndef MOE_W0_CSK
#define MOE_W0_CSK 0
#endif
#ifdef MOE_W0_QM
#ifndef MOE_W0_QM_M
#define MOE_W0_QM_M 28
#endif
#else
#undef MOE_W0_QM_M
#define MOE_W0_QM_M 0
#endif
#ifndef MOE_W0_QMF
#define MOE_W0_QMF 0
#endif
#define W0QMK (AEPI && !SEPIC && ((MOE_W0_QM_M) & W0KB))
#ifdef MOE_W0_HP
#ifndef MOE_W0_HP_M
#define MOE_W0_HP_M 3
#endif
#else
#undef MOE_W0_HP_M
#define MOE_W0_HP_M 0
#endif
#ifndef MOE_W0_HPF
#define MOE_W0_HPF 0
#endif
#ifndef MOE_W0_HPP
#define MOE_W0_HPP 0
#endif
#ifndef MOE_W0_HPP2
#define MOE_W0_HPP2 MOE_W0_HPP  // (the bs9-16 kernel's position)
#endif
#define W0HPPOS (W0KB == 2 ? (MOE_W0_HPP2) : (MOE_W0_HPP))
#ifdef MOE_W0_RH
#define W0RHK (SEPIC && NT == 1 && SEPN == 2)
#else
#define W0RHK false
#endif
#ifndef MOE_W0_RHW
#define MOE_W0_RHW 0
#endif
#ifdef MOE_W0_EB
#ifndef MOE_W0_EB_M
#define MOE_W0_EB_M 3
#endif
#else
#undef MOE_W0_EB_M
#define MOE_W0_EB_M 0
#endif
#ifndef MOE_W0_EBF
#define MOE_W0_EBF 0
#endif
#ifndef MOE_W0_EBP
#define MOE_W0_EBP 0
#endif
#define W0EBK (SEPIC && ((MOE_W0_EB_M) & W0KB))
#define W0EBT() do { if constexpr (W0EBK) { const u32 eba = smem_addr(&aq_full[2 + q_epi % SEPN]), ebp = ((q_epi / SEPN) & 1) ^ 1;                        w0eb = ((MOE_W0_EBF) & 1) ? mbar_test(eba, ebp) : mbar_try(eba, ebp); } } while (0)
#ifndef MOE_W0_HPK
#define MOE_W0_HPK 0  // (codegen-form knobs: 1 the flag laundered after the test, 2 the flag cleared before the head's wait, 4 a u32 flag)
#endif
#define W0HPK ((MOE_W0_HP_M) & W0KB)
#define W0HPT() do { if constexpr (W0HPK) { w0hp = ((MOE_W0_HPF) & 1) ? mbar_test(smem_addr(&bars[it % NS]), (it / NS) & 1) : mbar_try(smem_addr(&bars[it % NS]), (it / NS) & 1);                                             if constexpr (((MOE_W0_HPK) & 1) != 0) { u32 hpt = w0hp ? 1u : 0u; asm volatile("" : "+r"(hpt)); w0hp = hpt; } } } while (0)
#ifndef MOE_W0_CSW
#define MOE_W0_CSW 2  // (who re-presets the queue entries after a warm-up stage: 1 consumer tid 0, 2 the producer; 0 nobody: codegen probe only)
#endif
#define W0CSR (ST1 % NS)                                  // (every item's stage count mod NS)
#define W0CSV(i, w) (((w) + W0CSR - 1 + (i) * W0CSR + 2 * NS) % NS)  // (queue entry i's slot; w = warm-up stages)
#ifdef MOE_W0_CSS
#define W0CSSK (W0CSK && W0CSR == 0)
#else
#define W0CSSK false
#endif
#ifdef MOE_IT_GC
#ifndef MOE_IT_GCN
#define MOE_IT_GCN 12
#endif
#define ITG ITE  // (MOE_IT_GC: the same kernels)
#endif
#ifdef MOE_IT_DB
#ifndef MOE_IT_S6E
#error "MOE_IT_DB needs MOE_IT_S6E"
#endif
#define ITD ITE  // (MOE_IT_DB: the same kernels)
DEVI u32 it_pk(float lo, float hi) { u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
#endif

struct __align__(16) StageInfo { int item, phase, tile, rb, ks, st, last, n, p0, e, pad0, pad1; };

DEVI u32 smem_addr(const void* p) {
  u32 r;
  asm volatile("{ .reg .u64 t; cvta.to.shared.u64 t, %1; cvt.u32.u64 %0, t; }" : "=r"(r) : "l"(p));
  return r;
}
// (WP-W0 MOE_W0_SA) the compiler's own conversion: foldable into 32-bit shared-window arithmetic
template <bool C> DEVI u32 w0_sa(const void* p) {
  if constexpr (C) return (u32)__cvta_generic_to_shared(p);
  else return smem_addr(p);
}
DEVI float u2f(u32 x) { float f; asm("mov.b32 %0, %1;" : "=f"(f) : "r"(x)); return f; }
DEVI void mbar_init(u32 bar, u32 count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count) : "memory");
}
DEVI void mbar_arrive_tx(u32 bar, u32 bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEVI void mbar_arrive(u32 bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEVI void mbar_arrive_n(u32 bar, u32 n) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(n) : "memory"); }
DEVI bool mbar_test(u32 bar, u32 parity) {  // (v1305) non-blocking
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
DEVI bool mbar_try(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(bar), "r"(parity) : "memory");
  return ok != 0;
}
// try_wait with a suspend-time hint (ns): the thread sleeps until the phase completes instead of
// re-polling, so a waiting warp does not take issue slots from the consumers on its scheduler.
#ifndef MOE_SUSPEND
#define MOE_SUSPEND 1000000
#endif
DEVI bool mbar_try_s(u32 bar, u32 parity) {
  u32 ok;
  asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
               : "=r"(ok) : "r"(bar), "r"(parity), "n"(MOE_SUSPEND) : "memory");
  return ok != 0;
}
#ifdef MOE_SUSPEND_ALL
DEVI void mbar_wait(u32 bar, u32 parity) { while (!mbar_try_s(bar, parity)) {} }
#else
DEVI void mbar_wait(u32 bar, u32 parity) { while (!mbar_try(bar, parity)) {} }
#endif
// for the producer and signaler warps, which share schedulers with consumer warps
DEVI void mbar_sleep(u32 bar, u32 parity) {
#ifdef MOE_NO_SUSPEND_PS
  while (!mbar_try(bar, parity)) {}
#else
  while (!mbar_try_s(bar, parity)) {}
#endif
}
template <int HINT> DEVI void mbar_sleep_h(u32 bar, u32 parity) {
  u32 ok = 0;
  while (!ok)
    asm volatile("{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2, %3; selp.u32 %0, 1, 0, p; }"
                 : "=r"(ok) : "r"(bar), "r"(parity), "n"(HINT) : "memory");
}
#ifndef MOE_WPS_SSUS
#define MOE_WPS_SSUS MOE_SUSPEND
#endif
#ifndef MOE_WPS_ESUS
#define MOE_WPS_ESUS MOE_SUSPEND
#endif
DEVI void bulk_g2s(u32 dst, const void* src, u32 bytes, u32 bar, u64 pol) {
#ifdef MOE_NO_HINT
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
#else
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
#endif
}
// One tiled tensor-map copy (4-D box) into shared memory, completing on an mbarrier.
DEVI void tma_4d(u32 dst, u64 tmap, int c0, int c1, int c2, int c3, u32 bar, u64 pol) {
  asm volatile("cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
               " [%0], [%1, {%2, %3, %4, %5}], [%6], %7;"
               :: "r"(dst), "l"(tmap), "r"(c0), "r"(c1), "r"(c2), "r"(c3), "r"(bar), "l"(pol) : "memory");
}
DEVI void prefetch_l2(const void* src, u32 bytes) {
  asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}
DEVI u64 policy_evict_first() { u64 p; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI u64 policy_evict_last() { u64 p; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p)); return p; }
DEVI int ld_acquire(const int* p) {
  int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
DEVI int ld_relaxed(const int* p) {
  int v; asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v;
}
#ifdef MOE_E2_FPF
#define MOE_ACQ_CLOSE(ptr) asm volatile("fence.acq_rel.gpu;" ::: "memory")
#else
#define MOE_ACQ_CLOSE(ptr) (void)ld_acquire(ptr)
#endif
#ifdef MOE_E2_FPF4
#define MOE_ACQ_CLOSE4(ptr) asm volatile("fence.acq_rel.gpu;" ::: "memory")
#else
#define MOE_ACQ_CLOSE4(ptr) (void)ld_acquire(ptr)
#endif
DEVI void red_release_add(int* p, int v) {
  asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}
DEVI u32 gtimer() { u32 t; asm volatile("mov.u32 %0, %globaltimer_lo;" : "=r"(t)); return t; }
#ifdef MOE_FT_TS
// (WP-FAST MOE_FT_TS) a globaltimer read ordered after every earlier memory instruction of the thread (memory clobber)
DEVI u32 ft_gt() { u32 t; asm volatile("mov.u32 %0, %globaltimer_lo;" : "=r"(t) :: "memory"); return t; }
#define FTS(k) do { reinterpret_cast<volatile u32*>(P.ctr)[50000 + blockIdx.x * 64 + (k)] = ft_gt(); } while (0)
#define FTV(k, v) do { reinterpret_cast<volatile u32*>(P.ctr)[50000 + blockIdx.x * 64 + (k)] = (u32)(v); } while (0)
#else
#define FTS(k) do {} while (0)
#define FTV(k, v) do {} while (0)
#endif
#ifndef MOE_FT_CFG
#define MOE_FT_CFG 7
#endif
// (WP-FAST) this config's bit of MOE_FT_CFG (macros, not constexpr locals: unused locals re-schedule other kernels)
#define FTKB (RW == 4 ? (NT == 1 ? 1 : (NT == 2 ? 2 : 0)) : ((RW == 8 && NT == 4 && MW == 1) ? 4 : 0))
#define FTON (((MOE_FT_CFG) & FTKB) != 0)
#ifdef MOE_FT_GSD
#define FT_GSDV FTON
#else
#define FT_GSDV false
#endif
#ifdef MOE_FT_INIT
#define FT_INITV (FTON && KW == 2 && EARLY)
#else
#define FT_INITV false
#endif
#ifdef MOE_FT_PAR
#ifndef MOE_FT_PARM
#define MOE_FT_PARM (MOE_FT_CFG)
#endif
#define FT_PARV ((((MOE_FT_PARM) & FTKB) != 0) && PARV)
#ifndef MOE_FT_PARDM
#define MOE_FT_PARDM 0
#endif
#define FT_PARDV ((((MOE_FT_PARDM) & FTKB) != 0) && PARV && !EARLY && !FT_PARV)
#else
#define FT_PARDV false
#define FT_PARV false
#endif
#ifdef MOE_FT_NW0
#define FT_NW0V (FTON && SEPIC)
#else
#define FT_NW0V false
#endif
#ifdef MOE_FT_EIDS
#ifndef MOE_FT_EIDSM
#define MOE_FT_EIDSM (MOE_FT_CFG)
#endif
#define FT_EIDSV ((((MOE_FT_EIDSM) & FTKB) != 0) && EARLY)
#else
#define FT_EIDSV false
#endif
#ifdef MOE_FT_TRP
#define FT_TRPV (FTON && EARLY)
#else
#define FT_TRPV false
#endif
#ifdef MOE_FT_E4
#define FT_E4V (FTON && EARLY)
#define FT_E4N (MOE_FT_E4)
#else
#define FT_E4V false
#define FT_E4N 2
#endif
#ifdef MOE_FT_CDL
#define FT_CDLV (FTON && EARLY)
#define FT_CDLN (MOE_FT_CDL)
#else
#define FT_CDLV false
#define FT_CDLN 0
#endif
// (SU SU_EP) the early-start producer's first item + first SU_EPN stages right after the init barrier (see t3/SU)
#ifdef SU_EP
#ifndef SU_EPM
#define SU_EPM 3
#endif
#ifndef SU_EPN
#define SU_EPN 2
#endif
#define SUEPV ((((SU_EPM) & FTKB) != 0) && EARLY && WBLKC)
#else
#define SUEPV false
#endif
#ifdef SU_EPP
#ifndef SU_EPPM
#define SU_EPPM 3
#endif
#define SUEPPV (SUEPV && (((SU_EPPM) & FTKB) != 0))
#else
#define SUEPPV false
#endif
#ifdef SU_F32
#ifndef SU_F32N
#define SU_F32N 2
#endif
#endif
#ifdef SU_NW0
#ifndef SU_NW0M
#define SU_NW0M 1
#endif
#define SUNW0V ((((SU_NW0M) & FTKB) != 0) && SEPIC)
#else
#define SUNW0V false
#endif
#if defined(MOE_TRACE)
// event trace: per CTA, consumer thread 0 at [0, 256) and producer lane 0 at [256, 512) words of
// ctr + 32768; word 0 of each half counts its events, then (code << 24 | item, globaltimer) pairs
__shared__ int tr_n[2];  // events so far per half (shared memory: no global round trip per event)
DEVI void trace_ev(int* ctr, int half, int code1, int item) {
  int* b = ctr + 32768 + blockIdx.x * 512 + half * 256;
  const int n = code1 == 0 ? 0 : tr_n[half];
  if (code1 == 0) tr_n[1] = 0;
  // the producer half's words from 192 on hold its startup stamps
  if (n < (half ? 95 : 127)) { b[1 + 2 * n] = (code1 << 24) | (item & 0xFFFFFF); b[2 + 2 * n] = (int)gtimer(); b[0] = n + 1; tr_n[half] = n + 1; }
}
#define MOE_TR(half, code, item) trace_ev(P.ctr, half, code, item)
#elif defined(MOE_WP32_TR)
// (v831 MOE_WP32_TR) the same event trace with its two counters in the dynamic header (scal[6], scal[7]): a static
// __shared__ array moves the dynamic shared memory off its 1024-byte alignment (the wgmma tiles' layouts broke)
DEVI void trace_ev2(int* ctr, int* trn, int half, int code, int item) {
  int* b = ctr + 32768 + blockIdx.x * 512 + half * 256;
  const int n = code == 0 ? 0 : trn[half];
  if (code == 0) trn[1] = 0;
  if (n < (half ? 95 : 127)) { b[1 + 2 * n] = (code << 24) | (item & 0xFFFFFF); b[2 + 2 * n] = (int)gtimer(); b[0] = n + 1; trn[half] = n + 1; }
}
#define MOE_TR(half, code, item) trace_ev2(P.ctr, scal + 6, half, code, item)  // (scal[6], scal[7]: free; 12/13 = the combine's claims)
#else
#define MOE_TR(half, code, item)
#endif
// consumer item events carry the token groups and phase (MOE_TRN) for dev/trace_ntl.py
#ifdef MOE_TRN
#define MOE_TRI(item) ((item) | (ntl << 16) | ((f.phase == 2) << 23))
#else
#define MOE_TRI(item) (item)
#endif
#ifdef MOE_WPN_TRACE
#define MOE_WPN_TB (1048576 + 65536)
DEVI u32 wclk() { u64 t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t)); return (u32)t; }
#endif
#ifdef MOE_WPN_PBUSY
#ifndef MOE_WPN_PBK
#define MOE_WPN_PBK 0
#endif
// (WP-N timing probe) n producer instructions in 4 independent chains of one pipe class
DEVI void wpn_busy(int it, int* sink) {
  u32 b0 = it, b1 = it + 1, b2 = it + 2, b3 = it + 3;
#pragma unroll
  for (int k = 0; k < (MOE_WPN_PBUSY) / 4; ++k) {
    if (MOE_WPN_PBK == 0) {
      asm volatile("xor.b32 %0, %0, %4; xor.b32 %1, %1, %4; xor.b32 %2, %2, %4; xor.b32 %3, %3, %4;"
                   : "+r"(b0), "+r"(b1), "+r"(b2), "+r"(b3) : "r"(k + it));
    } else if (MOE_WPN_PBK == 1) {
      asm volatile("fma.rn.f32 %0, %0, %0, %0; fma.rn.f32 %1, %1, %1, %1; fma.rn.f32 %2, %2, %2, %2; fma.rn.f32 %3, %3, %3, %3;"
                   : "+r"(b0), "+r"(b1), "+r"(b2), "+r"(b3));
    } else if (MOE_WPN_PBK == 2) {
      asm volatile("mad.lo.u32 %0, %0, %4, %0; mad.lo.u32 %1, %1, %4, %1; mad.lo.u32 %2, %2, %4, %2; mad.lo.u32 %3, %3, %4, %3;"
                   : "+r"(b0), "+r"(b1), "+r"(b2), "+r"(b3) : "r"(k + it));
    } else if (MOE_WPN_PBK == 3) {
      asm volatile("ex2.approx.ftz.f32 %0, %0; ex2.approx.ftz.f32 %1, %1; ex2.approx.ftz.f32 %2, %2; ex2.approx.ftz.f32 %3, %3;"
                   : "+r"(b0), "+r"(b1), "+r"(b2), "+r"(b3));
    } else {
      asm volatile("shfl.sync.bfly.b32 %0, %0, 1, 31, -1; shfl.sync.bfly.b32 %1, %1, 2, 31, -1; shfl.sync.bfly.b32 %2, %2, 4, 31, -1; shfl.sync.bfly.b32 %3, %3, 8, 31, -1;"
                   : "+r"(b0), "+r"(b1), "+r"(b2), "+r"(b3));
    }
  }
  if ((b0 ^ b1 ^ b2 ^ b3) == 0x7fffffffu) *sink = 0;  // (keeps the chains)
}
#endif
// (MOE_WPN_NBAR) hardware named barriers for the ring's empty slots
#ifndef MOE_WPN_NBID
#define MOE_WPN_NBID 4
#endif
DEVI void nb_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" :: "r"(id), "r"(n) : "memory"); }
DEVI void nb_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#ifdef MOE_WPN_PBL
DEVI void wpn_busyl(int it, int* sink) {
  u32 b0 = it, b1 = it + 1, b2 = it + 2, b3 = it + 3;
#pragma unroll 1
  for (int k = 0; k < (MOE_WPN_PBL); ++k)
    asm volatile("xor.b32 %0, %0, %4; xor.b32 %1, %1, %4; xor.b32 %2, %2, %4; xor.b32 %3, %3, %4;"
                 : "+r"(b0), "+r"(b1), "+r"(b2), "+r"(b3) : "r"(k + it));
  if ((b0 ^ b1 ^ b2 ^ b3) == 0x7fffffffu) *sink = 0;
}
#endif
template <bool B, class T, class F> struct wpn_cond { using type = T; };
template <class T, class F> struct wpn_cond<false, T, F> { using type = F; };
#ifdef MOE_WPN_L4ALL
#define MOE_WPN_L4V true
#else
#define MOE_WPN_L4V false
#endif
#ifdef MOE_WPN_L3M
#define MOE_WPN_L3MV true
#else
#define MOE_WPN_L3MV false
#endif
DEVI bool elect_one() {  // (MOE_WPN_LEAN3) one lane of a converged warp
  u32 p;
  asm volatile("{ .reg .pred e; elect.sync _|e, 0xffffffff; selp.u32 %0, 1, 0, e; }" : "=r"(p));
  return p != 0;
}
DEVI u32 ctimer() { u64 t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t)); return (u32)(t >> 4); }
#ifdef MOE_E2T
#define E2C(k) do { reinterpret_cast<u32*>(P.ctr)[100000 + blockIdx.x * 32 + (k)] = gtimer(); } while (0)
#define E2CV(k, v) do { reinterpret_cast<u32*>(P.ctr)[100000 + blockIdx.x * 32 + (k)] = (u32)(v); } while (0)
#define E2TM(tile, k) atomicMax(reinterpret_cast<unsigned*>(P.ctr) + 110000 + (tile) * 8 + (k), gtimer())
#define E2TA(tile, k) atomicAdd(reinterpret_cast<unsigned*>(P.ctr) + 110000 + (tile) * 8 + (k), 1u)
#define E2U(base, u, k, v) do { reinterpret_cast<u32*>(P.ctr)[(base) + (u) * 16 + (k)] = (u32)(v); } while (0)
#define E2UD(base, u, k, dep) do { asm volatile("{ .reg .pred p; setp.eq.u32 p, %0, 0x7fbfffff; @p trap; }" :: "r"(__float_as_uint(dep)) : "memory"); E2U(base, u, k, gtimer()); } while (0)
#else
#define E2C(k) do {} while (0)
#define E2CV(k, v) do {} while (0)
#define E2TM(tile, k) do {} while (0)
#define E2TA(tile, k) do {} while (0)
#define E2U(base, u, k, v) do {} while (0)
#endif
DEVI void consumer_sync() { asm volatile("bar.sync 1, 256;" ::: "memory"); }
DEVI void group_sync(int id, int n) { asm volatile("bar.sync %0, %1;" :: "r"(id), "r"(n) : "memory"); }
#ifdef MOE_HMUL_NONE
DEVI u32 bmul2(u32 a, u32 b) { return a; }
#elif defined(MOE_FMUL_T)  // (timing only: an FP32 multiply in the multiply's place)
DEVI u32 bmul2(u32 a, u32 b) { return __float_as_uint(__uint_as_float(a) * __uint_as_float(b)); }
#elif defined(MOE_NO_HMUL)
DEVI u32 bmul2(u32 a, u32 b) { return a ^ b; }
#elif defined(MOE_BFMA)
// a * b as a fused multiply-add with a -0 addend: the same bits as the product (zeros keep their sign)
__constant__ u32 c_nz2 = 0x80008000u;
DEVI u32 bmul2(u32 a, u32 b) { u32 d; asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c_nz2)); return d; }
#else
DEVI u32 bmul2(u32 a, u32 b) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
#endif
#ifdef MOE_HELP_P2
// (WP-HELP MOE_HELP_P2) the two producers' issued-stage words (shared memory, CTA scope)
#ifdef MOE_HELP_P2V
DEVI int hp_ld_acq(u32 a) { int v; asm volatile("ld.volatile.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
DEVI void hp_st_rel(u32 a, int v) { asm volatile("st.volatile.shared::cta.s32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
#else
DEVI int hp_ld_acq(u32 a) { int v; asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];" : "=r"(v) : "r"(a) : "memory"); return v; }
DEVI void hp_st_rel(u32 a, int v) { asm volatile("st.release.cta.shared::cta.s32 [%0], %1;" :: "r"(a), "r"(v) : "memory"); }
#endif
DEVI void hp_wait_ge(u32 a, int v) { while (hp_ld_acq(a) < v) __nanosleep(20); }
#endif
DEVI u16 f2bf(float f) { u16 r; asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(r) : "f"(f)); return r; }
#ifndef MOE_NO_WPA
#ifndef MOE_WPA_TMP
#define MOE_WPA_TMP  // (v719 baked: WP-A's early slot release via the bulk smem -> smem copy)
#endif
#endif
#ifdef MOE_WPA_TMP
// (v719) bytes past the ring for the epilogue warps' copy (the host's _smem_bytes adds the same); FP32 rows of RB + 4
#define MOE_WPA_BUFB ((AEPI && KW == 1 && RW == 8 && !F16R && !F16MSV) ? (NT == 4 ? (MW == 1 ? 16384 : (MW == 2 ? 15360 : (MW <= 4 ? 13312 : 0))) : ((NT == 8 && MW <= 8) ? 13312 : 0)) : 0)
#define MOE_F32T ((MOE_WPA_BUFB - 16) / ((RB + 4) * 4))  // (the last 16 bytes hold the bulk copy's mbarrier)
#define MOE_WPA_EB 15  // (named barrier of the two epilogue warps)
#endif
#if defined(MOE_WPA_ET)
DEVI u32 wpa_clk() { u64 t; asm volatile("mov.u64 %0, %clock64;" : "=l"(t)); return (u32)t; }
#define MOE_WPA_ETB (1048576 + 65536 + 132 * 256 * 20 + 64)
#define MOE_WET(k) do { if (et == 0 && qe < 64) P.ctr[MOE_WPA_ETB + (blockIdx.x * 64 + qe) * 8 + (k)] = (int)wpa_clk(); } while (0)
#else
#define MOE_WET(k) do { } while (0)
#endif
#define MOE_WPA_GSCR (64 * 1040)  // (v980 MOE_WPA_TMG: bytes of global scratch per CTA)
#ifndef MOE_NO_WPA2
#ifndef MOE_WPA_TMG
#define MOE_WPA_TMG  // (v984 baked)
#endif
#ifndef MOE_WPA_TMGS
#define MOE_WPA_TMGS
#endif
#ifndef MOE_WPA_TMG_ALL
#define MOE_WPA_TMG_MW4  // (v984: the bs65-128 kernel only)
#endif
#endif
#ifdef MOE_WPA_TMGS
#define MOE_TMGW mbar_sleep  // (v982: reload waits suspend)
#else
#define MOE_TMGW mbar_wait
#endif
#if defined(MOE_WPA_TMG) && defined(MOE_WPA_TMG_MW4)
#define MOE_TMGV (NT == 4 && MW == 4)
#elif defined(MOE_WPA_TMG)
#define MOE_TMGV (MW >= 4)  // (the bs 65-512 kernels: the bs32 one keeps v719's code)
#else
#define MOE_TMGV false
#endif
#ifndef MOE_CGS_TMK
#define MOE_CGS_TMK 0
#endif
#define TMKB(b) (IT2K && (((MOE_CGS_TMK) >> (b)) & 1))  // (WP-CGS knobs of the bs17-32 kernel's TMG code)
#ifdef MOE_IT2_TMG
#if !defined(MOE_WPA_TMG) || defined(MOE_WPA_TMG_MW4)
#error "MOE_IT2_TMG needs MOE_WPA_TMG with MOE_WPA_TMG_ALL"
#endif
#undef MOE_TMGV
#define MOE_TMGV (MW >= 4 || (NT == 4 && MW == 1))  // (MOE_IT2_TMG: the bs17-32 kernel too)
#endif
DEVI void mma16816(float* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__constant__ u32 c_s16 = 16u;
// Scale bytes w = [s_g(kk), s_g8(kk), s_g(kk+1), s_g8(kk+1)]: BF16 pair (s, s) = s * 2^118.
#ifdef MOE_FAST_SCALES
// Every local scale is zero or a normal, positive E4M3 (checked in prepare): its exponent and
// mantissa bits land in BF16's with the exponent offset by 238 = 2^118 / 2^-120 rebiased.
// IM: the shift-and-add as a multiply-add on the FMA pipe (pays off when few MMAs share it)
template <int K, bool IM = false> DEVI u32 scale_of(u32 w) {
#ifdef MOE_NO_SCALE
  return w + K;
#endif
  u32 x;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | (K << 8) | K));
  return x * (IM ? c_s16 : 16u) + 0x77007700u;
}
#else
DEVI u32 scale_pair(u32 b);
template <int K, bool IM = false> DEVI u32 scale_of(u32 w) { return scale_pair((w >> (8 * K)) & 0xFF); }
#endif
// 6-bit scales (MOE_S6): field IDX (0..15) of a lane's 96-bit word triple holds E4M3 byte - 0x40;
// (f << 4) + 0x7B00 per half is the fast path's (byte << 4) + 0x7700, the BF16 s * 2^118.
__constant__ u32 c_m6 = 0x00100010u;
template <int IDX> DEVI u32 scale6(u32 w0, u32 w1, u32 w2) {
  constexpr int o = 6 * IDX, wi = o / 32, sh = o % 32;
  const u32 lo = wi == 0 ? w0 : wi == 1 ? w1 : w2;
  u32 f;
  if constexpr (sh <= 26) {
    f = (lo >> sh) & 63u;
  } else {
    const u32 hi = wi == 0 ? w1 : w2;
    f = __funnelshift_r(lo, hi, sh) & 63u;
  }
  return f * c_m6 + 0x7B007B00u;
}
// E4M3 block scale -> BF16 pair (s, s) holding s * 2^118 (exact; subnormal scales included).
DEVI u32 scale_pair(u32 b) {
#ifdef MOE_NO_DEQ
  return b * 0x00100010u;
#endif
  float f = u2f(((b & 0x80u) << 24) | ((b & 0x7Fu) << 20));  // s * 2^-120
  f = f * 6.6461399789245794e35f;                             // * 2^119
  f = f * 6.6461399789245794e35f;                             // * 2^119
  u32 r; asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(r) : "f"(f)); return r;
}

// One packed word = 8 E2M1 codes = one m16n8k16 A fragment. Each code's bits sit where the
// shift-and-mask below moves them to a BF16 sign bit, exponent's two low bits and mantissa's
// top bit: the BF16 is the E2M1 value * 2^-126 (subnormal for 0.5), times scale_pair's
// s * 2^118 gives E2M1 * s * 2^-8, exact in BF16.
#define M_BF 0x81C081C0u
DEVI u32 rotl(u32 x, u32 r) { u32 d; asm("shf.l.wrap.b32 %0, %1, %1, %2;" : "=r"(d) : "r"(x), "r"(r)); return d; }
#ifndef MOE_DEQ_IM
#define MOE_DEQ_IM 2
#endif
// 16 and 64, read from constant memory so the multiplies stay multiplies (IMAD, FMA pipe)
__constant__ u32 c_shl[2] = {16u, 64u};
#ifndef MOE_DQW
#define MOE_DQW 0
#endif
#ifndef MOE_DQH
#define MOE_DQH 0
#endif
__constant__ u32 c_rot[2] = {1u << 10, 1u << 14};
__constant__ u32 c_roth[2] = {1u << 10, 1u << 14};  // (a separate copy: kept apart, the two multiplies do not fuse into one IMAD.WIDE)
DEVI void dequant(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
#ifdef MOE_NO_DEQ
  a0 = q; a1 = q ^ sg; a2 = q + sg8; a3 = q; return;
#endif
  // 8 codes from 7 ALU ops and 2 multiplies. The masked bits of the rotations by 4 and 6 never wrap,
  // so those two are left shifts: multiplies by 16 and 64 on the FMA pipe, beside the ALU.
  u32 o0 = q & M_BF;
#if MOE_DEQ_IM >= 1
  u32 o1 = (q * c_shl[0]) & M_BF;
#else
  u32 o1 = rotl(q, 4) & M_BF;
#endif
#if MOE_DQH >= 1
  // (MOE_DQH: a rotation as a multiply (low word) and a high multiply, both on the FMA pipe, their
  // OR folded into the mask's LOP3: the ALU pipe, the decode's bottleneck, does one op instead of two)
  u32 o2 = ((q * c_rot[0]) | __umulhi(q, c_roth[0])) & M_BF;
#elif MOE_DQW >= 1
  // (MOE_DQW: the rotations as 32x32->64 multiplies on the FMA pipe, hi | lo folded into the mask's LOP3)
  const unsigned long long w10 = (unsigned long long)q * c_rot[0];
  u32 o2 = ((u32)w10 | (u32)(w10 >> 32)) & M_BF;
#else
  u32 o2 = rotl(q, 10) & M_BF;
#endif
#if MOE_DQH >= 2
  u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (((q * c_rot[1]) | __umulhi(q, c_roth[1])) & 0x01000100u);
#elif MOE_DQW >= 2
  const unsigned long long w14 = (unsigned long long)q * c_rot[1];
  u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (((u32)w14 | (u32)(w14 >> 32)) & 0x01000100u);
#elif MOE_DEQ_IM >= 2
  u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
#else
  u32 o3 = (rotl(q, 6) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
#endif
  a0 = bmul2(o0, sg);
  a1 = bmul2(o1, sg8);
  a2 = bmul2(o2, sg);
  a3 = bmul2(o3, sg8);
}

// MOE_BSEL (8-bit-scale mma.sync stages): one register holds a row's scales of two consecutive 64-k
// chunks (bytes J, J + 2 of the scale word), each multiply takes its chunk's half by an operand
// selector (HMUL2.BF16 R, R, R.H0_H0 / .H1_H1): one PRMT and one IMAD per two scale pairs
template <int J> DEVI u32 scale2_b(u32 w) {
  u32 x;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | ((J + 2) << 8) | J));
  return x * c_s16 + 0x77007700u;
}
template <int H> DEVI u32 bmul2s(u32 a, u32 b) {  // a * (b.h, b.h) in BF16
#if defined(MOE_NO_HMUL) || defined(MOE_HMUL_NONE)
  return a ^ b;
#else
  u32 d;
  if constexpr (H == 0) asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.bf16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  return d;
#endif
}
template <int H> DEVI void dequant_bs(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
  const u32 o0 = q & M_BF;
  const u32 o1 = (q * c_shl[0]) & M_BF;
  const u32 o2 = rotl(q, 10) & M_BF;
  const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
  a0 = bmul2s<H>(o0, sg); a1 = bmul2s<H>(o1, sg8); a2 = bmul2s<H>(o2, sg); a3 = bmul2s<H>(o3, sg8);
}

// (MOE_S6O: the decodes taking one scale-pair register on the 6-bit configs)
#define MOE_DQO(...) do { if constexpr (S6V && MOE_S6OV) dequant_o4(__VA_ARGS__); else dequant(__VA_ARGS__); } while (0)
#define MOE_DQHO(...) do { if constexpr (S6V && MOE_S6OV) dequant_ho4(__VA_ARGS__); else dequant_h(__VA_ARGS__); } while (0)
#define MOE_DQKO(...) do { if constexpr (S6V && MOE_S6OV) dequant_ho4(__VA_ARGS__); else MOE_DQK(__VA_ARGS__); } while (0)
// ---- wgmma (m64nNk16, A from registers, B from 128B-swizzled K-major shared memory) ----
DEVI u64 wg_desc(u32 saddr) {
  // start address >> 4, leading-dimension offset 1 (unused for swizzled K-major), stride offset
  // 1024 B (8 rows of 128 B) >> 4, 128-byte swizzle
  return (u64)((saddr & 0x3FFFF) >> 4) | ((u64)1 << 16) | ((u64)(1024 >> 4) << 32) | ((u64)1 << 62);
}
// (MOE_WD32: the descriptor of 16-k step jj as a 32-bit add on the low word and the constant high
// word: 2 jj never carries out of the 14-bit address field, so no 64-bit add with carry per wgmma)
DEVI u64 wg_descj(u32 saddr, int jj) {
  const u32 lo = (((saddr & 0x3FFFF) >> 4) | (1u << 16)) + 2u * jj;
  u64 d; asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(0x40000040u)); return d;
}
DEVI u64 wg_dlo(u32 lo) { u64 d; asm("mov.b64 %0, {%1, %2};" : "=l"(d) : "r"(lo), "r"(0x40000040u)); return d; }
DEVI void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEVI void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEVI void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
template <int NT> DEVI void wgmma_n8(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, %8, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n16(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n24(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n32(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n40(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19}, {%20,%21,%22,%23}, %24, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n48(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n56(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27}, {%28,%29,%30,%31}, %32, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgmma_n64(float (&acc)[NT][4], const u32* a, u64 desc) {
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, p, 1, 1, 0; }"
               : "+f"(acc[0][0]), "+f"(acc[0][1]), "+f"(acc[0][2]), "+f"(acc[0][3]), "+f"(acc[1][0]), "+f"(acc[1][1]), "+f"(acc[1][2]), "+f"(acc[1][3]), "+f"(acc[2][0]), "+f"(acc[2][1]), "+f"(acc[2][2]), "+f"(acc[2][3]), "+f"(acc[3][0]), "+f"(acc[3][1]), "+f"(acc[3][2]), "+f"(acc[3][3]), "+f"(acc[4][0]), "+f"(acc[4][1]), "+f"(acc[4][2]), "+f"(acc[4][3]), "+f"(acc[5][0]), "+f"(acc[5][1]), "+f"(acc[5][2]), "+f"(acc[5][3]), "+f"(acc[6][0]), "+f"(acc[6][1]), "+f"(acc[6][2]), "+f"(acc[6][3]), "+f"(acc[7][0]), "+f"(acc[7][1]), "+f"(acc[7][2]), "+f"(acc[7][3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// (MOE_F16T, timing: FP16 inputs and FP16 accumulators, d[n8 group][row g / g + 8] as f16x2)
#ifdef MOE_F16
#define MOE_SCH scale_of_h
#define MOE_DQF dequant_h
#ifdef MOE_HSEL
#define MOE_DQK(...) (((kk) & 1) ? dequant_hs<1>(__VA_ARGS__) : dequant_hs<0>(__VA_ARGS__))
#else
#define MOE_DQK dequant_h
#endif
#else
#define MOE_SCH scale_of_t
#define MOE_DQF dequant
#define MOE_DQK dequant
#endif
template <int K> DEVI u32 scale_of_t(u32 w) { return scale_of<K, false>(w); }
template <int NT> DEVI void wgh_n24(u32 (&d)[NT][2], const u32* a, u64 desc) {
#ifdef MOE_NO_WGMMA
  d[0][0] ^= a[0] ^ a[1] ^ a[2] ^ a[3] ^ (u32)desc; return;  // (timing only: no tensor work)
#endif
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n24k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5}, {%6,%7,%8,%9}, %10, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n32(u32 (&d)[NT][2], const u32* a, u64 desc) {
#ifdef MOE_NO_WGMMA
  d[0][0] ^= a[0] ^ a[1] ^ a[2] ^ a[3] ^ (u32)desc; return;  // (timing only: no tensor work)
#endif
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n40(u32 (&d)[NT][2], const u32* a, u64 desc) {
#ifdef MOE_NO_WGMMA
  d[0][0] ^= a[0] ^ a[1] ^ a[2] ^ a[3] ^ (u32)desc; return;  // (timing only: no tensor work)
#endif
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n40k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9}, {%10,%11,%12,%13}, %14, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n48(u32 (&d)[NT][2], const u32* a, u64 desc) {
#ifdef MOE_NO_WGMMA
  d[0][0] ^= a[0] ^ a[1] ^ a[2] ^ a[3] ^ (u32)desc; return;  // (timing only: no tensor work)
#endif
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n48k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11}, {%12,%13,%14,%15}, %16, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n56(u32 (&d)[NT][2], const u32* a, u64 desc) {
#ifdef MOE_NO_WGMMA
  d[0][0] ^= a[0] ^ a[1] ^ a[2] ^ a[3] ^ (u32)desc; return;  // (timing only: no tensor work)
#endif
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n56k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13}, {%14,%15,%16,%17}, %18, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
template <int NT> DEVI void wgh_n64(u32 (&d)[NT][2], const u32* a, u64 desc) {
#ifdef MOE_NO_WGMMA
  d[0][0] ^= a[0] ^ a[1] ^ a[2] ^ a[3] ^ (u32)desc; return;  // (timing only: no tensor work)
#endif
  asm volatile("{ .reg .pred p; setp.ne.b32 p, 1, 0; wgmma.mma_async.sync.aligned.m64n64k16.f16.f16.f16 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0; }"
               : "+r"(d[0][0]), "+r"(d[0][1]), "+r"(d[1][0]), "+r"(d[1][1]), "+r"(d[2][0]), "+r"(d[2][1]), "+r"(d[3][0]), "+r"(d[3][1]), "+r"(d[4][0]), "+r"(d[4][1]), "+r"(d[5][0]), "+r"(d[5][1]), "+r"(d[6][0]), "+r"(d[6][1]), "+r"(d[7][0]), "+r"(d[7][1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(desc));
}
// ---- MOE_F16 (the 64-token config's wgmma tiles): FP16 operands and accumulators ----
// The words of these tiles use the _POSH bit layout: each half's sign at 15 and E2M1 magnitude at
// 11..9, so the FP16 is E2M1 * 2^-14 (0.5 a subnormal), times the scale pair's s * 2^7: E2M1 * s *
// 2^-7 exactly. 7 ALU ops (as the BF16 decode) and 3 multiplies (the shifts that never wrap).
__constant__ u32 c_h16[3] = {4u, 64u, 512u};
#if defined(MOE_NO_HMUL) || defined(MOE_HMUL_NONE)
DEVI u32 hmul2(u32 a, u32 b) { return a ^ b; }  // (timing only)
#else
DEVI u32 hmul2(u32 a, u32 b) { u32 d; asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
#endif
// MOE_F16S: the _POSS layout, every part a plain shift: 6 ALU ops and 4 multiplies (q >> 3 as the
// high word of q * 2^29), one ALU op fewer than _POSH's rotation
__constant__ u32 c_h29 = 1u << 29;
DEVI void dec16(u32 q, u32& o0, u32& o1, u32& o2, u32& o3) {
#ifdef MOE_F16S
  const u32 q4 = q * c_h16[0], q64 = q * c_h16[1], q512 = q * c_h16[2], qr3 = __umulhi(q, c_h29);
  o0 = q512 & 0x8E008E00u;
  o1 = (qr3 & 0x08000800u) | (q4 & 0x86008600u);
  o2 = q64 & 0x8E008E00u;
  o3 = (qr3 & 0x02000200u) | (q & 0x8C008C00u);
#else
  const u32 q4 = q * c_h16[0], q64 = q * c_h16[1], q512 = q * c_h16[2];
  const u32 r13 = rotl(q, 13);
  o0 = (q & 0x8C008C00u) | (q4 & 0x02000200u);
  o1 = (r13 & 0x0A000A00u) | (q4 & 0x84008400u);
  o2 = q64 & 0x8E008E00u;
  o3 = q512 & 0x8E008E00u;
#endif
}
DEVI void dequant_h(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
#ifdef MOE_NO_DEQ
  a0 = q; a1 = q ^ sg; a2 = q + sg8; a3 = q; return;  // (timing only)
#endif
  u32 o0, o1, o2, o3;
  dec16(q, o0, o1, o2, o3);
  a0 = hmul2(o0, sg); a1 = hmul2(o1, sg8); a2 = hmul2(o2, sg); a3 = hmul2(o3, sg8);
}
// E4M3 block scale byte K (normal, positive, or zero with zero codes) -> FP16 pair (s * 2^7, s * 2^7):
// (b << 7) + 0x2000 is s exactly, + 7 << 10 the 2^7
__constant__ u32 c_h128 = 128u;
template <int K> DEVI u32 scale_of_h(u32 w) {
  u32 x;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | (K << 8) | K));
  return x * c_h128 + 0x3C003C00u;
}
// MOE_HSEL: one register holds a row's scales of two consecutive 64-k chunks (bytes 2 h + J of the
// scale word w = [s_g(kk), s_g8(kk), s_g(kk+1), s_g8(kk+1)] in half h), and each multiply takes its
// chunk's half by an operand selector (HMUL2 R, R, R.H0_H0 / .H1_H1): one PRMT and one IMAD per two
// scale pairs instead of per pair
template <int J> DEVI u32 scale2_h(u32 w) {
  u32 x;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | ((J + 2) << 8) | J));
  return x * c_h128 + 0x3C003C00u;
}
template <int H> DEVI u32 hmul2s(u32 a, u32 b) {  // a * (b.h, b.h)
#if defined(MOE_NO_HMUL) || defined(MOE_HMUL_NONE)
  return a ^ b;
#else
  u32 d;
  if constexpr (H == 0) asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {l, l}; mul.rn.f16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  else asm("{ .reg .b16 l, h; .reg .b32 t; mov.b32 {l, h}, %2; mov.b32 t, {h, h}; mul.rn.f16x2 %0, %1, t; }" : "=r"(d) : "r"(a), "r"(b));
  return d;
#endif
}
template <int H> DEVI void dequant_hs(u32 q, u32 sg, u32 sg8, u32& a0, u32& a1, u32& a2, u32& a3) {
#ifdef MOE_NO_DEQ
  a0 = q; a1 = q ^ sg; a2 = q + sg8; a3 = q; return;  // (timing only)
#endif
  u32 o0, o1, o2, o3;
  dec16(q, o0, o1, o2, o3);
  a0 = hmul2s<H>(o0, sg); a1 = hmul2s<H>(o1, sg8); a2 = hmul2s<H>(o2, sg); a3 = hmul2s<H>(o3, sg8);
}
// 6-bit scale field IDX (as scale6) -> FP16 pair (s * 2^7, s * 2^7): byte b = f + 0x40, (b << 7) + 0x3C00 =
// (f << 7) + 0x5C00 per half. A field at bit sh <= 7 of its word: masked in place and moved by the
// multiply itself (one LOP3 and one IMAD, as the 8-bit path's PRMT and IMAD); the top field: one shift.
__constant__ u32 c_m6h[8] = {0x00800080u, 0x00400040u, 0x00200020u, 0x00100010u, 0x00080008u, 0x00040004u, 0x00020002u, 0x00010001u};
template <int IDX> DEVI u32 scale6h(u32 w0, u32 w1, u32 w2) {
  constexpr int o = 6 * IDX, wi = o / 32, sh = o % 32;
  const u32 lo = wi == 0 ? w0 : wi == 1 ? w1 : w2;
  if constexpr (sh <= 7) {
    return (lo & (63u << sh)) * c_m6h[sh] + 0x5C005C00u;
  } else if constexpr (sh == 26) {
    return (lo >> 26) * c_m6h[0] + 0x5C005C00u;
  } else if constexpr (sh <= 26) {
    return ((lo >> sh) & 63u) * c_m6h[0] + 0x5C005C00u;
  } else {
    const u32 hi = wi == 0 ? w1 : w2;
    return (__funnelshift_r(lo, hi, sh) & 63u) * c_m6h[0] + 0x5C005C00u;
  }
}
// MOE_S6O: 6-bit scales (f = E4M3 byte - 0x40) laid out so that one LOP3 gives a register holding two
// scales, row g's in the low half and row g + 8's in the high half, which the multiplies select
// (HMUL2 R, R, R.H0_H0 / .H1_H1). The exponent offset is chosen so the field and the constant only OR
// and the largest octave stays finite: BF16 0x7800 | f << 4 = s * 2^112, FP16 0x4000 | f << 7 = s, both
// giving products E2M1 * s * 2^-14, 64x the 8-bit paths' 2^-8 (the item's accumulators are scaled by 64).
// A lane's 3 words hold its 8 (row group, 64-k chunk) pairs P(rg, kk):
//   w0: [4..9] / [20..25] P(0,0) lo / hi, [10..15] / [26..31] P(1,0), [0..3] / [16..19] P(0,3) bits 0-3
//   w1: the same for P(0,1), P(1,1) and P(1,3) bits 0-3
//   w2: [4..9] / [20..25] P(0,2), [10..15] / [26..31] P(1,2), [0..1] / [16..17] P(0,3) bits 4-5,
//       [2..3] / [18..19] P(1,3) bits 4-5
// R[rg * 4 + kk] = P(rg, kk): 13 ALU ops and 4 multiplies for 16 scales (8-bit path: 16 PRMT + 16 IMAD).
__constant__ u32 c_s6o[7] = {16u, 256u, 64u, 8u, 128u, 2048u, 512u};
__constant__ u32 c_s6oc[2] = {0x78007800u, 0x40004000u};
#define MOE_S6O_HF 64.0f
DEVI void s6o_bf(u32 w0, u32 w1, u32 w2, u32 (&R)[8]) {
  constexpr u32 M6 = 0x03F003F0u, NB = 0x00F000F0u;
  const u32 C = c_s6oc[0];  // (the OR constant from the constant bank: LOP3 takes one immediate, the mask)
  R[0] = (w0 & M6) | C;
  R[4] = ((w0 >> 6) & M6) | C;
  R[1] = (w1 & M6) | C;
  R[5] = ((w1 >> 6) & M6) | C;
  R[2] = (w2 & M6) | C;
  R[6] = ((w2 >> 6) & M6) | C;
  const u32 vg = ((w0 * c_s6o[0]) & NB) | ((w2 * c_s6o[1]) & ~NB);
  R[3] = (vg & M6) | C;
  const u32 vh = ((w1 * c_s6o[0]) & NB) | ((w2 * c_s6o[2]) & ~NB);
  R[7] = (vh & M6) | C;
}
DEVI void s6o_h(u32 w0, u32 w1, u32 w2, u32 (&R)[8]) {
  constexpr u32 M7 = 0x1F801F80u, NB = 0x07800780u;
  const u32 C = c_s6oc[1];
  R[0] = ((w0 * c_s6o[3]) & M7) | C;
  R[4] = ((w0 >> 3) & M7) | C;
  R[1] = ((w1 * c_s6o[3]) & M7) | C;
  R[5] = ((w1 >> 3) & M7) | C;
  R[2] = ((w2 * c_s6o[3]) & M7) | C;
  R[6] = ((w2 >> 3) & M7) | C;
  const u32 vg = ((w0 * c_s6o[4]) & NB) | ((w2 * c_s6o[5]) & ~NB);
  R[3] = (vg & M7) | C;
  const u32 vh = ((w1 * c_s6o[4]) & NB) | ((w2 * c_s6o[6]) & ~NB);
  R[7] = (vh & M7) | C;
}
// the decodes with one scale-pair register (row g's scale in the low half, row g + 8's in the high half)
DEVI void dequant_o(u32 q, u32 R, u32& a0, u32& a1, u32& a2, u32& a3) {
#ifdef MOE_NO_DEQ
  a0 = q; a1 = q ^ R; a2 = q + R; a3 = q; return;
#endif
  const u32 o0 = q & M_BF;
  const u32 o1 = (q * c_shl[0]) & M_BF;
  const u32 o2 = rotl(q, 10) & M_BF;
  const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
  a0 = bmul2s<0>(o0, R); a1 = bmul2s<1>(o1, R); a2 = bmul2s<0>(o2, R); a3 = bmul2s<1>(o3, R);
}
DEVI void dequant_ho(u32 q, u32 R, u32& a0, u32& a1, u32& a2, u32& a3) {
#ifdef MOE_NO_DEQ
  a0 = q; a1 = q ^ R; a2 = q + R; a3 = q; return;
#endif
  u32 o0, o1, o2, o3;
  dec16(q, o0, o1, o2, o3);
  a0 = hmul2s<0>(o0, R); a1 = hmul2s<1>(o1, R); a2 = hmul2s<0>(o2, R); a3 = hmul2s<1>(o3, R);
}
#ifdef MOE_S6O
#define MOE_S6OV true
#else
#define MOE_S6OV false
#endif
DEVI void dequant_o4(u32 q, u32 R, u32, u32& a0, u32& a1, u32& a2, u32& a3) { dequant_o(q, R, a0, a1, a2, a3); }
DEVI void dequant_ho4(u32 q, u32 R, u32, u32& a0, u32& a1, u32& a2, u32& a3) { dequant_ho(q, R, a0, a1, a2, a3); }
#ifdef MOE_S5R
// MOE_S5R (WP-S5R, v2400): 5-bit block scales for the two-k-warp (4, *, 1) configs (bs 2-16, WBLK blocks), lossless:
// per weight row a base b (its smallest non-zero scale byte) and per scale f = byte - b in 5 bits (prepare() falls
// back to S6O when any row's non-zero bytes span more than 31). The pair register is the S6O one,
// 0x7800 + ((byte - 0x40) << 4) per BF16 half, built as C + (f << 4) with the item's C register of the lane's row group
// (C = 0x7800 + ((b - 0x40) << 4) per half, from the 256 bytes past the item's first stage's 2560 scale bytes).
// A warp's 320 scale bytes per stage: [lane][W0, W1] (256 B, one LDS.64) and per lane pair one shared word S (64 B).
// P(rg, kk) = the pair register of row group rg (rows g / g + 8) and 64-k chunk kk; fields lo at x, hi at x + 16:
//   W0: P(0,0) at x = 1, P(1,0) at x = 6, P(1,1) at x = 11, bits 0 / 16 = bit 4 of P(0,2)'s lo / hi field;
//   W1: P(0,1) at x = 1, P(1,2) at x = 6, P(1,3) at x = 11, bits 0 / 16 = bit 4 of P(0,3)'s fields;
//   S rotated right by 8 (lane & 3): [0..3] / [16..19] P(0,3) bits 0-3, [4..7] / [20..23] P(0,2) bits 0-3 (the other
//   lane's bytes rotate to [8..15] / [24..31]).
// Row group 0's pairs shift left with the add (IMAD), row group 1's right (LEA.HI). 21 ops for 16 scales (S6O: 17):
// 15 ALU (10 LOP3, 4 LEA.HI, 1 SHF) and 6 IMAD (S6O: 13 and 4).
#if defined(MOE_S5R_FIT)
#define MOE_S5RV true
#else
#define MOE_S5RV false
#endif
#ifdef MOE_S5R_BOUND
#define MOE_S5RBV true  // (timing only: the 5-bit stage bytes, the consumers' S6O decode on them: wrong results)
#else
#define MOE_S5RBV false
#endif
__constant__ u32 c_s5r[6] = {8u, 0x40000000u, 0x02000000u, 256u, 16u, 1u};  // (<< 3, >> 2, >> 7, << 8, << 4, x 1)
DEVI u32 s5_madhi(u32 a, u32 b, u32 c) {
  u32 d;
  asm("mad.hi.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
  return d;
}
#ifndef MOE_S5R_IMADHI
// (row group 1's right shifts and adds as LEA.HI on the ALU pipe; MOE_S5R_IMADHI: as IMAD.HI, whose 64-bit addend
// {c1 : 0} the register allocator rebuilds with two moves per use at these register counts: +8 issue per stage)
#define S5HI(a, i, k, c) (((a) >> (k)) + (c))
#else
#define S5HI(a, i, k, c) s5_madhi((a), c_s5r[i], (c))
#endif
DEVI void s5r_bf(u32 w0, u32 w1, u32 sw, u32 rot, u32 c0, u32 c1, u32 (&R)[8]) {
  R[0] = (w0 & 0x003E003Eu) * c_s5r[0] + c0;
  R[4] = S5HI(w0 & 0x07C007C0u, 1, 2, c1);
  R[1] = (w1 & 0x003E003Eu) * c_s5r[0] + c0;
  R[5] = S5HI(w0 & 0xF800F800u, 2, 7, c1);
  const u32 sr = __funnelshift_r(sw, sw, rot);
  R[2] = (sr & 0x00F000F0u) * c_s5r[5] + ((w0 & 0x00010001u) * c_s5r[3] + c0);  // (the add on the IMAD pipe)
  R[6] = S5HI(w1 & 0x07C007C0u, 1, 2, c1);
  R[3] = (sr & 0x000F000Fu) * c_s5r[4] + ((w1 & 0x00010001u) * c_s5r[3] + c0);
  R[7] = S5HI(w1 & 0xF800F800u, 2, 7, c1);
}
#else
#define MOE_S5RV false
#define MOE_S5RBV false
#endif
// FP16 mma.sync m16n8k16 with FP16 accumulators (MOE_F16MS): D = 2 half2 registers, rows g / g + 8
DEVI void mma16816h(u32* c, u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
      : "+r"(c[0]), "+r"(c[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// BF16 pair -> FP16 pair, exact (the values keep their BF16 precision; FP16 holds them in range)
DEVI u32 bf2h2(u32 v) {
  const float lo = __uint_as_float(v << 16), hi = __uint_as_float(v & 0xFFFF0000u);
  u32 d; asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(d) : "f"(hi), "f"(lo)); return d;
}
DEVI void h2f2(u32 v, float& lo, float& hi) {  // f16x2 -> two floats
  asm("{ .reg .b16 l, h; mov.b32 {l, h}, %2; cvt.f32.f16 %0, l; cvt.f32.f16 %1, h; }" : "=f"(lo), "=f"(hi) : "r"(v));
}
// (MOE_CGS_DZ) an item path's own token groups zeroed; the rest defined without an instruction (opaque value)
template <int KK, int NT> DEVI void cdz_zero(float (&acc)[2][NT][4]) {
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < KK && b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
  if constexpr (((MOE_CGS_DZF) & 128) != 0) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < KK && b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) asm volatile("" : "+f"(acc[a][b][c]));
  }
}
template <int B0, int NT> DEVI void cdz_undef(float (&acc)[2][NT][4]) {  // groups >= B0
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = B0; b < NT; ++b) {
      if constexpr (((MOE_CGS_DZF) & 16) != 0) {
        float u[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][b][c] = u[c];
      } else if constexpr (((MOE_CGS_DZF) & 2) != 0) {
        asm volatile("" : "=f"(acc[a][b][0]), "=f"(acc[a][b][1]), "=f"(acc[a][b][2]), "=f"(acc[a][b][3]));
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) asm volatile("" : "=f"(acc[a][b][c]));
      }
    }
}
template <int NT> DEVI void pin_acc(float (&acc)[2][NT][4]) {
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) asm volatile("" : "+f"(acc[a][b][c]) :: "memory");
}

// Position of original k (0..63 within a 64-k chunk) in the mma k order the weights use: step jj,
// position p, with k = 16 * ((p % 8) / 2) + 4 * jj + (p % 2) + 2 * (p >= 8).
DEVI int kperm_pos(int k) {
  const int tg = k >> 4, jj = (k >> 2) & 3, r = k & 3;
  return 16 * jj + 2 * tg + (r & 1) + ((r >> 1) << 3);
}
// Element offset, inside a tile of T rows, of row i's activation k (0..4095) in the wgmma B layout:
// [k chunk of 256][4 chunks of 64][T rows][64 positions, 16-byte groups swizzled by row % 8].
DEVI int wg_xoff(int i, int k, int T) {
  const int q = kperm_pos(k & 63);
  const int pc = (q >> 3) ^ (i & 7);
  return ((k >> 6) * T + i) * 64 + pc * 8 + (q & 7);
}

// wgmma stage (all 8 consumer warps on the same 256 k): per 64-k chunk, unpack the warp's 2 x 16
// rows to A fragments (double buffered), then one m64n(8*NTL)k16 per row group and 16-k step; the
// warpgroup's 4 warps supply the 64 rows. B is the stage's activations, already laid out for wgmma.
// (MOE_WGSM, v940: commit groups at 16-k step granularity, see the header; template recursion keeps every
// step's registers and every group's wgmma list compile-time)
__host__ __device__ constexpr int wgs_gs(int mask, int t) { int g = 0; for (int i = 0; i < t; ++i) if ((mask >> i) & 1) g = i + 1; return g; }
template <int JJ> DEVI u32 wgs_q(const uint4& q) {
  if constexpr (JJ == 0) return q.x; else if constexpr (JJ == 1) return q.y; else if constexpr (JJ == 2) return q.z; else return q.w;
}
template <int NT, int NTL>
DEVI void wgs_mma(float (&acc)[NT][4], const u32* a, u64 d) {
  if constexpr (NTL == 1) wgmma_n8<NT>(acc, a, d);
  else if constexpr (NTL == 2) wgmma_n16<NT>(acc, a, d);
  else if constexpr (NTL == 3) wgmma_n24<NT>(acc, a, d);
  else if constexpr (NTL == 4) wgmma_n32<NT>(acc, a, d);
  else if constexpr (NTL == 5) wgmma_n40<NT>(acc, a, d);
  else if constexpr (NTL == 6) wgmma_n48<NT>(acc, a, d);
  else if constexpr (NTL == 7) wgmma_n56<NT>(acc, a, d);
  else wgmma_n64<NT>(acc, a, d);
}
#ifndef MOE_WGSM_WAIT
#define MOE_WGSM_WAIT 1
#endif
// the wgmmas of steps U..T (one group)
template <int NT, int NTL, int U, int T1>
DEVI void wgs_issue1(float (&acc)[NT][4], u32 (&A)[16][2][4], int r, u32 xaddr, int T) {
  if constexpr (U <= T1) {
#ifdef MOE_WGD
    const u64 d = wg_dlo((xaddr >> 4) + 0x10000u + (u32)((U >> 2) * T * 8 + 2 * (U & 3)));
#else
    const u64 d = wg_desc(xaddr + (U >> 2) * T * 128) + 2 * (U & 3);
#endif
    wgs_mma<NT, NTL>(acc, A[U][r], d);
    wgs_issue1<NT, NTL, U + 1, T1>(acc, A, r, xaddr, T);
  }
}
template <int NT, int NTL, int U, int T1>
DEVI void wgs_issue(float (&acc)[2][NT][4], u32 (&A)[16][2][4], u32 xaddr, int T) {
#ifdef MOE_WGSM_RMAJ
  if constexpr (U == 0 || U > 0) {  // (the whole group: row group 0's chain, then row group 1's)
    wgs_issue1<NT, NTL, U, T1>(acc[0], A, 0, xaddr, T);
    wgs_issue1<NT, NTL, U, T1>(acc[1], A, 1, xaddr, T);
  }
#else
  if constexpr (U <= T1) {
#ifdef MOE_WGD
    const u64 d = wg_dlo((xaddr >> 4) + 0x10000u + (u32)((U >> 2) * T * 8 + 2 * (U & 3)));
#else
    const u64 d = wg_desc(xaddr + (U >> 2) * T * 128) + 2 * (U & 3);
#endif
    wgs_mma<NT, NTL>(acc[0], A[U][0], d);
    wgs_mma<NT, NTL>(acc[1], A[U][1], d);
    wgs_issue<NT, NTL, U + 1, T1>(acc, A, xaddr, T);
  }
#endif
}
template <int NT, int NTL, bool S6V, int MASK, int TS, int TE = 16>
DEVI void wgs_step(float (&acc)[2][NT][4], u32 (&A)[16][2][4], const uint4 (&qw)[2][4], const u32 (&R6)[8],
                   uint2 sv0, uint2 sv1, u32 s6w0, u32 s6w1, u32 s6w2, u32 xaddr, int T) {
  if constexpr (TS < TE) {
    constexpr int kk = TS >> 2, jj = TS & 3;
    constexpr bool SIM = NTL == 1;
    u32 sg0, sg80, sg1, sg81;
    if constexpr (S6V) {
      if constexpr (MOE_S6OV) { sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
      else { sg0 = scale6<2 * kk>(s6w0, s6w1, s6w2); sg80 = scale6<2 * kk + 1>(s6w0, s6w1, s6w2); sg1 = scale6<8 + 2 * kk>(s6w0, s6w1, s6w2); sg81 = scale6<9 + 2 * kk>(s6w0, s6w1, s6w2); }
    } else {
      const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
      if constexpr (kk & 1) { sg0 = scale_of<2, SIM>(sw0); sg80 = scale_of<3, SIM>(sw0); sg1 = scale_of<2, SIM>(sw1); sg81 = scale_of<3, SIM>(sw1); }
      else { sg0 = scale_of<0, SIM>(sw0); sg80 = scale_of<1, SIM>(sw0); sg1 = scale_of<0, SIM>(sw1); sg81 = scale_of<1, SIM>(sw1); }
    }
    MOE_DQO(wgs_q<jj>(qw[0][kk]), sg0, sg80, A[TS][0][0], A[TS][0][1], A[TS][0][2], A[TS][0][3]);
    MOE_DQO(wgs_q<jj>(qw[1][kk]), sg1, sg81, A[TS][1][0], A[TS][1][1], A[TS][1][2], A[TS][1][3]);
    if constexpr ((MASK >> TS) & 1) {
      wg_fence();
      wgs_issue<NT, NTL, wgs_gs(MASK, TS), TS>(acc, A, xaddr, T);
      wg_commit();
      if constexpr (TS < 15) wg_wait<MOE_WGSM_WAIT>();
    }
    wgs_step<NT, NTL, S6V, MASK, TS + 1, TE>(acc, A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2, xaddr, T);
  }
}
// (MOE_WGSN_PRE: decode steps TS..TE-1 only)
template <int NTL, bool S6V, int TS, int TE>
DEVI void wgs_dec(u32 (&A)[16][2][4], const uint4 (&qw)[2][4], const u32 (&R6)[8], uint2 sv0, uint2 sv1, u32 s6w0, u32 s6w1, u32 s6w2) {
  if constexpr (TS < TE) {
    constexpr int kk = TS >> 2, jj = TS & 3;
    constexpr bool SIM = NTL == 1;
    u32 sg0, sg80, sg1, sg81;
    if constexpr (S6V) {
      if constexpr (MOE_S6OV) { sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
      else { sg0 = scale6<2 * kk>(s6w0, s6w1, s6w2); sg80 = scale6<2 * kk + 1>(s6w0, s6w1, s6w2); sg1 = scale6<8 + 2 * kk>(s6w0, s6w1, s6w2); sg81 = scale6<9 + 2 * kk>(s6w0, s6w1, s6w2); }
    } else {
      const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
      if constexpr (kk & 1) { sg0 = scale_of<2, SIM>(sw0); sg80 = scale_of<3, SIM>(sw0); sg1 = scale_of<2, SIM>(sw1); sg81 = scale_of<3, SIM>(sw1); }
      else { sg0 = scale_of<0, SIM>(sw0); sg80 = scale_of<1, SIM>(sw0); sg1 = scale_of<0, SIM>(sw1); sg81 = scale_of<1, SIM>(sw1); }
    }
    MOE_DQO(wgs_q<jj>(qw[0][kk]), sg0, sg80, A[TS][0][0], A[TS][0][1], A[TS][0][2], A[TS][0][3]);
    MOE_DQO(wgs_q<jj>(qw[1][kk]), sg1, sg81, A[TS][1][0], A[TS][1][1], A[TS][1][2], A[TS][1][3]);
    wgs_dec<NTL, S6V, TS + 1, TE>(A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2);
  }
}
template <bool S6V>
DEVI void wgs_r6(u32 (&R6)[8], u32 s6w0, u32 s6w1, u32 s6w2) {
  if constexpr (S6V && MOE_S6OV) s6o_bf(s6w0, s6w1, s6w2, R6);
  else {
#pragma unroll
    for (int i = 0; i < 8; ++i) R6[i] = 0u;
  }
}
// (MOE_WGSN: one stage's groups from register words, steps P..15 (steps < P already decoded into A); no final wait)
template <int NT, int NTL, bool S6V, int MASK, int P>
DEVI void wgs_body(float (&acc)[2][NT][4], u32 (&A)[16][2][4], const uint4 (&qw)[2][4], const u32 (&R6)[8],
                   uint2 sv0, uint2 sv1, u32 s6w0, u32 s6w1, u32 s6w2, u32 xaddr, int T) {
  static_assert(P == 0 || (MASK & ((1 << (P - 1)) - 1)) == 0, "MOE_WGSN_PRE: no group may close before step P - 1");
  if constexpr (P > 0 && ((MASK >> (P - 1)) & 1)) {  // (the group closing at the last pre-decoded step)
    wg_fence();
    wgs_issue<NT, NTL, 0, P - 1>(acc, A, xaddr, T);
    wg_commit();
    wg_wait<MOE_WGSM_WAIT>();
  }
  wgs_step<NT, NTL, S6V, MASK, P, 16>(acc, A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2, xaddr, T);
}
template <int NT, int NTL, bool S6V, int MASK>
DEVI void stage_compute_wgs(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                            u32 xaddr, int T) {
  static_assert((MASK >> 15) & 1, "the last step closes a group");
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  uint2 sv0 = make_uint2(0u, 0u), sv1 = make_uint2(0u, 0u);
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
  if constexpr (S6V) {
    s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  } else {
    sv0 = *reinterpret_cast<const uint2*>(sclb);
    sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  }
  u32 R6[8];
  if constexpr (S6V && MOE_S6OV) s6o_bf(s6w0, s6w1, s6w2, R6);
  else {
#pragma unroll
    for (int i = 0; i < 8; ++i) R6[i] = 0u;
  }
  u32 A[16][2][4];
  wgs_step<NT, NTL, S6V, MASK, 0>(acc, A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2, xaddr, T);
  wg_wait<0>();
  pin_acc<NT>(acc);
}
#ifdef MOE_WGSM
#define MOE_WGSMM (MOE_WGSM)
#else
#define MOE_WGSMM 0x8888
#endif
#ifdef MOE_WGSM_NT8  // (the 64-token config's mask, when it differs: 0x8080 serializes its wgmma, C7512)
#define MOE_WGSMM8 (MOE_WGSM_NT8)
#else
#define MOE_WGSMM8 MOE_WGSMM
#endif
#ifdef MOE_S5R
template <int NT, int NTL, bool S6V = false, bool SPL = false, bool S5 = false>
DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                           u32 xaddr, int T, const unsigned char* sclbs = nullptr, u32 s5rot = 0u, u32 s5c0 = 0u, u32 s5c1 = 0u) {
  static_assert(!S5 || (S6V && !SPL && MOE_S6OV), "MOE_S5R: the S6O body");
#else
template <int NT, int NTL, bool S6V = false, bool SPL = false>
DEVI void stage_compute_wg(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                           u32 xaddr, int T) {
  constexpr bool S5 = false;
#endif
  if constexpr (SPL) { stage_compute_wgs<NT, NTL, S6V, (NT >= 8 ? MOE_WGSMM8 : MOE_WGSMM)>(acc, wbase, sclb, xaddr, T); return; }
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  uint2 sv0, sv1;
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
#ifdef MOE_S5R
  u32 s5w0 = 0u, s5w1 = 0u, s5s = 0u;
  if constexpr (S5) {
    const uint2 s5w = *reinterpret_cast<const uint2*>(sclb);
    s5w0 = s5w.x; s5w1 = s5w.y;
    s5s = *reinterpret_cast<const u32*>(sclbs);
  } else
#endif
  if constexpr (S6V) {
    s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  } else {
    sv0 = *reinterpret_cast<const uint2*>(sclb);
    sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  }
  u32 R6[8];  // (MOE_S6O: the stage's 8 scale-pair registers)
#ifdef MOE_S5R
  if constexpr (S5) s5r_bf(s5w0, s5w1, s5s, s5rot, s5c0, s5c1, R6);
  else
#endif
  if constexpr (S6V && MOE_S6OV) s6o_bf(s6w0, s6w1, s6w2, R6);
  u32 A[2][2][4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
    constexpr bool SIM = NTL == 1;
    u32 sg0, sg80, sg1, sg81;
    if constexpr (S6V) {
      if constexpr (MOE_S6OV) { sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
      else if (kk == 0) { sg0 = scale6<0>(s6w0, s6w1, s6w2); sg80 = scale6<1>(s6w0, s6w1, s6w2); sg1 = scale6<8>(s6w0, s6w1, s6w2); sg81 = scale6<9>(s6w0, s6w1, s6w2); }
      else if (kk == 1) { sg0 = scale6<2>(s6w0, s6w1, s6w2); sg80 = scale6<3>(s6w0, s6w1, s6w2); sg1 = scale6<10>(s6w0, s6w1, s6w2); sg81 = scale6<11>(s6w0, s6w1, s6w2); }
      else if (kk == 2) { sg0 = scale6<4>(s6w0, s6w1, s6w2); sg80 = scale6<5>(s6w0, s6w1, s6w2); sg1 = scale6<12>(s6w0, s6w1, s6w2); sg81 = scale6<13>(s6w0, s6w1, s6w2); }
      else { sg0 = scale6<6>(s6w0, s6w1, s6w2); sg80 = scale6<7>(s6w0, s6w1, s6w2); sg1 = scale6<14>(s6w0, s6w1, s6w2); sg81 = scale6<15>(s6w0, s6w1, s6w2); }
    } else {
    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
    sg0 = (kk & 1) ? scale_of<2, SIM>(sw0) : scale_of<0, SIM>(sw0);
    sg80 = (kk & 1) ? scale_of<3, SIM>(sw0) : scale_of<1, SIM>(sw0);
    sg1 = (kk & 1) ? scale_of<2, SIM>(sw1) : scale_of<0, SIM>(sw1);
    sg81 = (kk & 1) ? scale_of<3, SIM>(sw1) : scale_of<1, SIM>(sw1);
    }
    u32 (&Ab)[2][4][4] = A[kk & 1];
    MOE_DQO(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
    MOE_DQO(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
    MOE_DQO(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
    MOE_DQO(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
    MOE_DQO(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
    MOE_DQO(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
    MOE_DQO(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
    MOE_DQO(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
    wg_fence();
#ifdef MOE_WGD
    const u32 dl0 = (xaddr >> 4) + 0x10000u + (u32)(kk * T * 8);
#define MOE_WGDJ wg_dlo(dl0 + 2u * jj)
#else
    const u64 d0 = wg_desc(xaddr + kk * T * 128);
#define MOE_WGDJ (d0 + 2 * jj)
#endif
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        if constexpr (NTL == 1) wgmma_n8<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 2) wgmma_n16<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 3) wgmma_n24<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 4) wgmma_n32<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 5) wgmma_n40<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 6) wgmma_n48<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else if constexpr (NTL == 7) wgmma_n56<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
        else wgmma_n64<NT>(acc[r], Ab[r][jj], MOE_WGDJ);
      }
    }
    wg_commit();
    wg_wait<1>();
  }
#undef MOE_WGDJ
  wg_wait<0>();
  pin_acc<NT>(acc);
}
template <int NT, int NTL, bool S6V = false>
DEVI void stage_compute_wgh(u32 (&hacc)[2][NT][2], const unsigned char* wbase, const unsigned char* sclb,
                           u32 xaddr, int T) {
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  uint2 sv0, sv1;
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
  if constexpr (S6V) {
    s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  } else {
    sv0 = *reinterpret_cast<const uint2*>(sclb);
    sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  }
  u32 R6[8];  // (MOE_S6O: the stage's 8 scale-pair registers)
  if constexpr (S6V && MOE_S6OV) s6o_h(s6w0, s6w1, s6w2, R6);
  u32 A[2][2][4][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
    constexpr bool SIM = NTL == 1;
    u32 sg0, sg80, sg1, sg81;
    if constexpr (S6V) {
      if constexpr (MOE_S6OV) { sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
      else if (kk == 0) { sg0 = scale6h<0>(s6w0, s6w1, s6w2); sg80 = scale6h<1>(s6w0, s6w1, s6w2); sg1 = scale6h<8>(s6w0, s6w1, s6w2); sg81 = scale6h<9>(s6w0, s6w1, s6w2); }
      else if (kk == 1) { sg0 = scale6h<2>(s6w0, s6w1, s6w2); sg80 = scale6h<3>(s6w0, s6w1, s6w2); sg1 = scale6h<10>(s6w0, s6w1, s6w2); sg81 = scale6h<11>(s6w0, s6w1, s6w2); }
      else if (kk == 2) { sg0 = scale6h<4>(s6w0, s6w1, s6w2); sg80 = scale6h<5>(s6w0, s6w1, s6w2); sg1 = scale6h<12>(s6w0, s6w1, s6w2); sg81 = scale6h<13>(s6w0, s6w1, s6w2); }
      else { sg0 = scale6h<6>(s6w0, s6w1, s6w2); sg80 = scale6h<7>(s6w0, s6w1, s6w2); sg1 = scale6h<14>(s6w0, s6w1, s6w2); sg81 = scale6h<15>(s6w0, s6w1, s6w2); }
    } else {
    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
#if defined(MOE_HSEL) && defined(MOE_F16)
    sg0 = scale2_h<0>(sw0); sg80 = scale2_h<1>(sw0); sg1 = scale2_h<0>(sw1); sg81 = scale2_h<1>(sw1);
#else
    sg0 = (kk & 1) ? MOE_SCH<2>(sw0) : MOE_SCH<0>(sw0);
    sg80 = (kk & 1) ? MOE_SCH<3>(sw0) : MOE_SCH<1>(sw0);
    sg1 = (kk & 1) ? MOE_SCH<2>(sw1) : MOE_SCH<0>(sw1);
    sg81 = (kk & 1) ? MOE_SCH<3>(sw1) : MOE_SCH<1>(sw1);
#endif
    }
    u32 (&Ab)[2][4][4] = A[kk & 1];
#ifdef MOE_WD32
#define MOE_DJ wg_descj(xaddr + kk * T * 128, jj)
#else
#define MOE_DJ (d0 + 2 * jj)
#endif
    MOE_DQKO(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
    MOE_DQKO(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
    MOE_DQKO(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
    MOE_DQKO(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
    MOE_DQKO(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
    MOE_DQKO(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
    MOE_DQKO(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
    MOE_DQKO(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
    wg_fence();
#ifndef MOE_WD32
    const u64 d0 = wg_desc(xaddr + kk * T * 128);
#endif
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        if constexpr (NTL == 3) wgh_n24<NT>(hacc[r], Ab[r][jj], MOE_DJ);
        else if constexpr (NTL == 4) wgh_n32<NT>(hacc[r], Ab[r][jj], MOE_DJ);
        else if constexpr (NTL == 5) wgh_n40<NT>(hacc[r], Ab[r][jj], MOE_DJ);
        else if constexpr (NTL == 6) wgh_n48<NT>(hacc[r], Ab[r][jj], MOE_DJ);
        else if constexpr (NTL == 7) wgh_n56<NT>(hacc[r], Ab[r][jj], MOE_DJ);
        else wgh_n64<NT>(hacc[r], Ab[r][jj], MOE_DJ);
      }
    }
    wg_commit();
    wg_wait<1>();
  }
  wg_wait<0>();
}

// ---- MOE_WGX: a whole wgmma item with the wgmma pipeline running across stage boundaries ----
// stage_compute_wg drains its wgmma groups at the end of every stage (wait 0), so each stage starts
// with the tensor cores idle for this warpgroup while the next stage's weights are read and its
// first 64-k chunk is decoded. Here the groups keep flowing: the next stage's weights are loaded
// while the last two groups run, and a slot is released once its last group has completed (the
// next stage's first group committed, wait 1). The item's last slot stays held for the epilogue.
template <bool S6V>
DEVI void wg_load(uint4 (&qw)[2][4], uint2& sv0, uint2& sv1, u32& s6w0, u32& s6w1, u32& s6w2,
                  const unsigned char* wbase, const unsigned char* sclb) {
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  if constexpr (S6V) {
    s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  } else {
    sv0 = *reinterpret_cast<const uint2*>(sclb);
    sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  }
}
template <int kk, bool S6V>
DEVI void wg_dec(u32 (&Ab)[2][4][4], const uint4 (&qw)[2][4], uint2 sv0, uint2 sv1, u32 s6w0, u32 s6w1, u32 s6w2) {
  static_assert(!(S6V && MOE_S6OV), "MOE_S6O: the MOE_WGX path keeps the scale6 layout");
  const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
  u32 sg0, sg80, sg1, sg81;
  if constexpr (S6V) {
    sg0 = scale6<2 * kk>(s6w0, s6w1, s6w2); sg80 = scale6<2 * kk + 1>(s6w0, s6w1, s6w2);
    sg1 = scale6<8 + 2 * kk>(s6w0, s6w1, s6w2); sg81 = scale6<9 + 2 * kk>(s6w0, s6w1, s6w2);
  } else {
    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
    sg0 = (kk & 1) ? scale_of<2>(sw0) : scale_of<0>(sw0);
    sg80 = (kk & 1) ? scale_of<3>(sw0) : scale_of<1>(sw0);
    sg1 = (kk & 1) ? scale_of<2>(sw1) : scale_of<0>(sw1);
    sg81 = (kk & 1) ? scale_of<3>(sw1) : scale_of<1>(sw1);
  }
  dequant(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
  dequant(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
  dequant(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
  dequant(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
  dequant(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
  dequant(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
  dequant(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
  dequant(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
}
template <int NT, int NTL>
DEVI void wg_issue(float (&acc)[2][NT][4], u32 (&Ab)[2][4][4], u64 d0) {
  wg_fence();
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if constexpr (NTL == 2) wgmma_n16<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
      else if constexpr (NTL == 3) wgmma_n24<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
      else if constexpr (NTL == 4) wgmma_n32<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
      else if constexpr (NTL == 5) wgmma_n40<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
      else if constexpr (NTL == 6) wgmma_n48<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
      else if constexpr (NTL == 7) wgmma_n56<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
      else wgmma_n64<NT>(acc[r], Ab[r][jj], d0 + 2 * jj);
    }
  }
  wg_commit();
}
template <int NT, int NTL, bool S6V, int NS, int STAGE, int XOFF>
DEVI void item_compute_wg(float (&acc)[2][NT][4], const unsigned char* stages, u64* bars, int& s, u32& ph,
                          int nst, u32 woff, u32 soff, int T, int lane) {
  uint4 qw[2][4];
  uint2 sv0 = make_uint2(0u, 0u), sv1 = make_uint2(0u, 0u);
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
  u32 A[2][2][4][4];
  const unsigned char* sbase = stages + s * STAGE;
  wg_load<S6V>(qw, sv0, sv1, s6w0, s6w1, s6w2, sbase + woff, sbase + soff);
  int sp = s;
  wg_dec<0, S6V>(A[0], qw, sv0, sv1, s6w0, s6w1, s6w2);
  // (no group is in flight across the loop's back edge, so ptxas keeps the pipeline: the next
  // stage's first chunk is decoded while this stage's last group runs, then wait 0)
#pragma unroll 1
  for (int st = 0; st < nst; ++st) {
    const u32 xaddr = smem_addr(sbase + XOFF);
    wg_issue<NT, NTL>(acc, A[0], wg_desc(xaddr));
    wg_dec<1, S6V>(A[1], qw, sv0, sv1, s6w0, s6w1, s6w2);
    wg_issue<NT, NTL>(acc, A[1], wg_desc(xaddr + 1 * T * 128));
    wg_wait<1>();
    wg_dec<2, S6V>(A[0], qw, sv0, sv1, s6w0, s6w1, s6w2);
    wg_issue<NT, NTL>(acc, A[0], wg_desc(xaddr + 2 * T * 128));
    wg_wait<1>();
    wg_dec<3, S6V>(A[1], qw, sv0, sv1, s6w0, s6w1, s6w2);
    wg_issue<NT, NTL>(acc, A[1], wg_desc(xaddr + 3 * T * 128));
    const bool more = st + 1 < nst;
    if (more) {  // the next stage's weights, while this stage's last two groups run
      sp = s;
      if (++s == NS) { s = 0; ph ^= 1; }
      mbar_wait(smem_addr(&bars[s]), ph);
      sbase = stages + s * STAGE;
      wg_load<S6V>(qw, sv0, sv1, s6w0, s6w1, s6w2, sbase + woff, sbase + soff);
    }
    wg_wait<1>();
    if (more) wg_dec<0, S6V>(A[0], qw, sv0, sv1, s6w0, s6w1, s6w2);
    wg_wait<0>();
    if (more) {  // this stage's groups are done: its slot is free
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(&bars[NS + sp]));
    }
  }
  wg_wait<0>();
  pin_acc<NT>(acc);
}

// ---- MOE_WGP (MOE_F16 tiles): U stages per loop iteration with the wgmma pipeline running across
// their boundaries: stage u + 1's weights are read and its first 64-k chunk decoded while stage u's
// last two groups run; a slot is released once its last group has completed. The pipeline drains
// (wait 0) only once per U stages, so no group is in flight across the loop's back edge (ptxas
// would serialize every wgmma otherwise). The item's last slot stays held for the epilogue.
template <int kk>
DEVI void wgh_dec(u32 (&Ab)[2][4][4], const uint4 (&qw)[2][4], uint2 sv0, uint2 sv1) {
  const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
  const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
  const u32 sg0 = (kk & 1) ? MOE_SCH<2>(sw0) : MOE_SCH<0>(sw0);
  const u32 sg80 = (kk & 1) ? MOE_SCH<3>(sw0) : MOE_SCH<1>(sw0);
  const u32 sg1 = (kk & 1) ? MOE_SCH<2>(sw1) : MOE_SCH<0>(sw1);
  const u32 sg81 = (kk & 1) ? MOE_SCH<3>(sw1) : MOE_SCH<1>(sw1);
  MOE_DQF(q0.x, sg0, sg80, Ab[0][0][0], Ab[0][0][1], Ab[0][0][2], Ab[0][0][3]);
  MOE_DQF(q0.y, sg0, sg80, Ab[0][1][0], Ab[0][1][1], Ab[0][1][2], Ab[0][1][3]);
  MOE_DQF(q0.z, sg0, sg80, Ab[0][2][0], Ab[0][2][1], Ab[0][2][2], Ab[0][2][3]);
  MOE_DQF(q0.w, sg0, sg80, Ab[0][3][0], Ab[0][3][1], Ab[0][3][2], Ab[0][3][3]);
  MOE_DQF(q1.x, sg1, sg81, Ab[1][0][0], Ab[1][0][1], Ab[1][0][2], Ab[1][0][3]);
  MOE_DQF(q1.y, sg1, sg81, Ab[1][1][0], Ab[1][1][1], Ab[1][1][2], Ab[1][1][3]);
  MOE_DQF(q1.z, sg1, sg81, Ab[1][2][0], Ab[1][2][1], Ab[1][2][2], Ab[1][2][3]);
  MOE_DQF(q1.w, sg1, sg81, Ab[1][3][0], Ab[1][3][1], Ab[1][3][2], Ab[1][3][3]);
}
template <int NT, int NTL>
DEVI void wgh_issue(u32 (&hacc)[2][NT][2], u32 (&Ab)[2][4][4], u64 d0) {
  wg_fence();
#pragma unroll
  for (int jj = 0; jj < 4; ++jj) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      if constexpr (NTL == 3) wgh_n24<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
      else if constexpr (NTL == 4) wgh_n32<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
      else if constexpr (NTL == 5) wgh_n40<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
      else if constexpr (NTL == 6) wgh_n48<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
      else if constexpr (NTL == 7) wgh_n56<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
      else wgh_n64<NT>(hacc[r], Ab[r][jj], d0 + 2 * jj);
    }
  }
  wg_commit();
}
template <int NT, int NTL, int U, int NS, int STAGE, int XOFF>
DEVI void item_compute_wgh(u32 (&hacc)[2][NT][2], const unsigned char* stages, u64* bars, int& s, u32& ph,
                           int nst, u32 woff, u32 soff, int T, int lane) {
  uint4 qw[2][4];
  uint2 sv0, sv1;
  u32 A[2][2][4][4];
#pragma unroll 1
  for (int st = 0; st < nst; st += U) {
    if (st > 0) {  // the previous block's last slot (its groups drained), then this block's first stage
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
      if (++s == NS) { s = 0; ph ^= 1; }
      mbar_wait(smem_addr(&bars[s]), ph);
    }
    int sp = s;
#pragma unroll
    for (int u = 0; u < U; ++u) {
      if (u > 0) {
        sp = s;
        if (++s == NS) { s = 0; ph ^= 1; }
        mbar_wait(smem_addr(&bars[s]), ph);
      }
      const unsigned char* sbase = stages + s * STAGE;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        qw[0][kk] = *reinterpret_cast<const uint4*>(sbase + woff + kk * 512);
        qw[1][kk] = *reinterpret_cast<const uint4*>(sbase + woff + 2048 + kk * 512);
      }
      sv0 = *reinterpret_cast<const uint2*>(sbase + soff);
      sv1 = *reinterpret_cast<const uint2*>(sbase + soff + 256);
      const u32 xaddr = smem_addr(sbase + XOFF);
      if (u > 0) wg_wait<1>();  // the previous stage's third group: A[0] free
      wgh_dec<0>(A[0], qw, sv0, sv1);
      wgh_issue<NT, NTL>(hacc, A[0], wg_desc(xaddr));
      if (u > 0) {  // the previous stage's last group: its slot is free
        wg_wait<1>();
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_addr(&bars[NS + sp]));
      }
      wgh_dec<1>(A[1], qw, sv0, sv1);
      wgh_issue<NT, NTL>(hacc, A[1], wg_desc(xaddr + 1 * T * 128));
      wg_wait<1>();
      wgh_dec<2>(A[0], qw, sv0, sv1);
      wgh_issue<NT, NTL>(hacc, A[0], wg_desc(xaddr + 2 * T * 128));
      wg_wait<1>();
      wgh_dec<3>(A[1], qw, sv0, sv1);
      wgh_issue<NT, NTL>(hacc, A[1], wg_desc(xaddr + 3 * T * 128));
    }
    wg_wait<0>();
  }
}

// One stage of one consumer warp: 2 row groups x 256 k of weights against NTL token tiles. The
// stage's weight words and scales go to registers first, so their shared-memory latency overlaps;
// activation fragments are fetched one 64-k chunk ahead.
// (MOE_ZPAD, ZP: the last token group's activation fragments from xlast, which is a zeroed area for
// the lanes whose token is padding)
template <int NT, int NTL, bool S6V = false, bool ZP = false>
DEVI void stage_compute(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                        const unsigned char* xbase, int XP, const unsigned char* xlast = nullptr) {
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  uint2 sv0, sv1;
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
  if constexpr (S6V) {
    s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  } else {
    sv0 = *reinterpret_cast<const uint2*>(sclb);
    sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  }
  u32 R6[8];  // (MOE_S6O: the stage's 8 scale-pair registers)
  if constexpr (S6V && MOE_S6OV) s6o_bf(s6w0, s6w1, s6w2, R6);
  uint4 bx[2][NTL][2];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    const unsigned char* xp = (ZP && nt == NTL - 1) ? xlast : xbase + nt * 8 * XP;
#ifdef MOE_NO_BLDS
    bx[0][nt][0] = qw[0][nt & 3]; bx[0][nt][1] = qw[1][nt & 3];
#else
    bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
    bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
#endif
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    if (kk < 3) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
        const unsigned char* xp = ((ZP && nt == NTL - 1) ? xlast : xbase + nt * 8 * XP) + (kk + 1) * 128;
#ifdef MOE_NO_BLDS
        bx[(kk + 1) & 1][nt][0] = qw[1][(kk + nt) & 3]; bx[(kk + 1) & 1][nt][1] = qw[0][(kk + nt) & 3];
#else
        bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
        bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
#endif
      }
    }
    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
    constexpr bool SIM = NTL == 1;
    u32 sg0, sg80, sg1, sg81;
    if constexpr (S6V) {
      // byte j of a lane's 8 per row group: (kk / 2) * 4 + (kk % 2) * 2 + (row + 8); rg 1 at 8 + j
      if constexpr (MOE_S6OV) { sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
      else if (kk == 0) { sg0 = scale6<0>(s6w0, s6w1, s6w2); sg80 = scale6<1>(s6w0, s6w1, s6w2); sg1 = scale6<8>(s6w0, s6w1, s6w2); sg81 = scale6<9>(s6w0, s6w1, s6w2); }
      else if (kk == 1) { sg0 = scale6<2>(s6w0, s6w1, s6w2); sg80 = scale6<3>(s6w0, s6w1, s6w2); sg1 = scale6<10>(s6w0, s6w1, s6w2); sg81 = scale6<11>(s6w0, s6w1, s6w2); }
      else if (kk == 2) { sg0 = scale6<4>(s6w0, s6w1, s6w2); sg80 = scale6<5>(s6w0, s6w1, s6w2); sg1 = scale6<12>(s6w0, s6w1, s6w2); sg81 = scale6<13>(s6w0, s6w1, s6w2); }
      else { sg0 = scale6<6>(s6w0, s6w1, s6w2); sg80 = scale6<7>(s6w0, s6w1, s6w2); sg1 = scale6<14>(s6w0, s6w1, s6w2); sg81 = scale6<15>(s6w0, s6w1, s6w2); }
    } else {
    const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
#if defined(MOE_BSEL) && defined(MOE_FAST_SCALES)
    sg0 = scale2_b<0>(sw0); sg80 = scale2_b<1>(sw0); sg1 = scale2_b<0>(sw1); sg81 = scale2_b<1>(sw1);
#else
    sg0 = (kk & 1) ? scale_of<2, SIM>(sw0) : scale_of<0, SIM>(sw0);
    sg80 = (kk & 1) ? scale_of<3, SIM>(sw0) : scale_of<1, SIM>(sw0);
    sg1 = (kk & 1) ? scale_of<2, SIM>(sw1) : scale_of<0, SIM>(sw1);
    sg81 = (kk & 1) ? scale_of<3, SIM>(sw1) : scale_of<1, SIM>(sw1);
#endif
    }
    u32 A[2][4][4];
#if defined(MOE_BSEL) && defined(MOE_FAST_SCALES)
#define MOE_DQB(...) do { if constexpr (S6V && MOE_S6OV) dequant_o4(__VA_ARGS__); else if constexpr (S6V) dequant(__VA_ARGS__); else if ((kk) & 1) dequant_bs<1>(__VA_ARGS__); else dequant_bs<0>(__VA_ARGS__); } while (0)
#else
#define MOE_DQB(...) do { if constexpr (S6V && MOE_S6OV) dequant_o4(__VA_ARGS__); else dequant(__VA_ARGS__); } while (0)
#endif
    MOE_DQB(q0.x, sg0, sg80, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
    MOE_DQB(q0.y, sg0, sg80, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
    MOE_DQB(q0.z, sg0, sg80, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);
    MOE_DQB(q0.w, sg0, sg80, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);
    MOE_DQB(q1.x, sg1, sg81, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
    MOE_DQB(q1.y, sg1, sg81, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
    MOE_DQB(q1.z, sg1, sg81, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);
    MOE_DQB(q1.w, sg1, sg81, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
      const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#ifdef MOE_MMA_SINK
          asm volatile("" :: "r"(A[r][jj][0]), "r"(A[r][jj][1]), "r"(A[r][jj][2]), "r"(A[r][jj][3]), "r"(B[2 * jj]), "r"(B[2 * jj + 1]));
#elif defined(MOE_NO_MMA)
          acc[r][nt][jj] += u2f(A[r][jj][0] ^ A[r][jj][1] ^ A[r][jj][2] ^ A[r][jj][3] ^ B[2 * jj] ^ B[2 * jj + 1]);
#else
#ifdef MOE_SPLITACC
          if (jj & 1) mma16816(acc2[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
          else
#endif
          mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
#endif
    }
  }
}
#ifdef MOE_S5R
// (MOE_S5R) stage_compute's S6O body with the 5-bit scales: the lane's own words (LDS.64 at sclb), its pair's shared
// word (at sclbs), the lane rotation and the item's two C registers
template <int NT, int NTL>
DEVI void stage_compute5(float (&acc)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb, const unsigned char* sclbs,
                         u32 rot, u32 c0, u32 c1, const unsigned char* xbase, int XP) {
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  const uint2 s5w = *reinterpret_cast<const uint2*>(sclb);
  const u32 s5s = *reinterpret_cast<const u32*>(sclbs);
  u32 R6[8];
  s5r_bf(s5w.x, s5w.y, s5s, rot, c0, c1, R6);
  uint4 bx[2][NTL][2];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    const unsigned char* xp = xbase + nt * 8 * XP;
    bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
    bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    if (kk < 3) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
        const unsigned char* xp = xbase + nt * 8 * XP + (kk + 1) * 128;
        bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
        bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
      }
    }
    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
    const u32 sg0 = R6[kk], sg1 = R6[4 + kk];
    u32 A[2][4][4];
    dequant_o(q0.x, sg0, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
    dequant_o(q0.y, sg0, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
    dequant_o(q0.z, sg0, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);
    dequant_o(q0.w, sg0, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);
    dequant_o(q1.x, sg1, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
    dequant_o(q1.y, sg1, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
    dequant_o(q1.z, sg1, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);
    dequant_o(q1.w, sg1, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
      const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          mma16816(acc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
    }
  }
}
#endif

// ---- WP-DS (v1001): variant arrangements of stage_compute's S6O body for the (8,*,1) kernels (MOE_DS*) ----
template <int J> DEVI u32 ds_w(const uint4& q) {
  if constexpr (J == 0) return q.x; else if constexpr (J == 1) return q.y; else if constexpr (J == 2) return q.z; else return q.w;
}
DEVI u32 ds_wd(const uint4& q, int j) { return j == 0 ? q.x : (j == 1 ? q.y : (j == 2 ? q.z : q.w)); }
// the decode's ops (= dequant_o): o0 = q & M; o1 = (q * 16) & M; o2 = rotl(q, 10) & M;
// o3 = ((q * 64) & 0x80C080C0) | (rotl(q, 14) & 0x01000100); a_i = o_i * scale (H0 for 0, 2; H1 for 1, 3)
DEVI void ds_ints(u32 q, u32 (&o)[4], int dord) {
  if (dord == 1 || dord == 3) {
    o[3] = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
    o[0] = q & M_BF; o[1] = (q * c_shl[0]) & M_BF; o[2] = rotl(q, 10) & M_BF;
  } else if (dord == 4) {
    const u32 t = q * c_shl[1], u = rotl(q, 14);
    o[0] = q & M_BF; o[1] = (q * c_shl[0]) & M_BF; o[2] = rotl(q, 10) & M_BF;
    o[3] = (t & 0x80C080C0u) | (u & 0x01000100u);
  } else {
    o[0] = q & M_BF; o[1] = (q * c_shl[0]) & M_BF; o[2] = rotl(q, 10) & M_BF;
    o[3] = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
  }
}
DEVI void ds_muls(const u32 (&o)[4], u32 R, u32* a, int dord) {
  if (dord == 1 || dord == 3) { a[3] = bmul2s<1>(o[3], R); a[0] = bmul2s<0>(o[0], R); a[1] = bmul2s<1>(o[1], R); a[2] = bmul2s<0>(o[2], R); }
  else if (dord == 5) { a[3] = bmul2s<1>(o[3], R); a[2] = bmul2s<0>(o[2], R); a[1] = bmul2s<1>(o[1], R); a[0] = bmul2s<0>(o[0], R); }
  else { a[0] = bmul2s<0>(o[0], R); a[1] = bmul2s<1>(o[1], R); a[2] = bmul2s<0>(o[2], R); a[3] = bmul2s<1>(o[3], R); }
}
DEVI void ds_dec(u32 q, u32 R, u32* a, int dord) {
  if (dord == 2) {
    const u32 o0 = q & M_BF; a[0] = bmul2s<0>(o0, R);
    const u32 o1 = (q * c_shl[0]) & M_BF; a[1] = bmul2s<1>(o1, R);
    const u32 o2 = rotl(q, 10) & M_BF; a[2] = bmul2s<0>(o2, R);
    const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u); a[3] = bmul2s<1>(o3, R);
  } else if (dord == 3) {
    const u32 o3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u); a[3] = bmul2s<1>(o3, R);
    const u32 o0 = q & M_BF; a[0] = bmul2s<0>(o0, R);
    const u32 o1 = (q * c_shl[0]) & M_BF; a[1] = bmul2s<1>(o1, R);
    const u32 o2 = rotl(q, 10) & M_BF; a[2] = bmul2s<0>(o2, R);
  } else {
    u32 o[4];
    ds_ints(q, o, dord);
    ds_muls(o, R, a, dord);
  }
}
// scale pair of (row group rg, chunk kk) from the lane's 3 S6O words (= s6o_bf's R[rg * 4 + kk])
DEVI u32 ds_r6(u32 w0, u32 w1, u32 w2, int rg, int kk) {
  constexpr u32 M6 = 0x03F003F0u, NB = 0x00F000F0u;
  const u32 C = c_s6oc[0];
  if (kk < 3) { const u32 w = kk == 0 ? w0 : (kk == 1 ? w1 : w2); return (rg ? ((w >> 6) & M6) : (w & M6)) | C; }
  if (rg == 0) { const u32 vg = ((w0 * c_s6o[0]) & NB) | ((w2 * c_s6o[1]) & ~NB); return (vg & M6) | C; }
  const u32 vh = ((w1 * c_s6o[0]) & NB) | ((w2 * c_s6o[2]) & ~NB);
  return (vh & M6) | C;
}

// DEF (cross-stage pipelining): the last chunk's A fragments and x fragments, whose MMAs run in the next stage's block
template <int NTL> struct DsCarry { u32 A[2][4][4]; uint4 b[NTL][2]; };
template <int NTL> DEVI void ds_czero(DsCarry<NTL>& c) {
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int e = 0; e < 4; ++e) c.A[r][j][e] = 0u;
#pragma unroll
  for (int n = 0; n < NTL; ++n) { c.b[n][0] = make_uint4(0u, 0u, 0u, 0u); c.b[n][1] = make_uint4(0u, 0u, 0u, 0u); }
}
// the carried MMAs (DEF 1: all 4 jj of the chunk; DEF 2: jj 2-3), MO order as in the stage
template <int MO, int SPL, int DEF, int NT, int NTL>
DEVI void ds_cmma(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& c) {
  constexpr int J0 = DEF == 2 ? 2 : 0;
  auto m1 = [&](int r, int jj, int nt) {
    const uint4 b0 = c.b[nt][0], b1 = c.b[nt][1];
    const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    if (SPL && (jj & 1)) mma16816(acc2[r][nt], c.A[r][jj][0], c.A[r][jj][1], c.A[r][jj][2], c.A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
    else mma16816(acc[r][nt], c.A[r][jj][0], c.A[r][jj][1], c.A[r][jj][2], c.A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
  };
  if (MO == 0 || MO == 1) {
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
      for (int jj = J0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r) m1(r, jj, nt);
  } else {
#pragma unroll
    for (int jj = J0; jj < 4; ++jj)
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt) m1(r, jj, nt);
  }
}
#ifdef MOE_S5R
template <int ORD, int DORD, int SCL, int WLD, int XLD, int MO, int SPL, int DEF, int NT, int NTL, bool S5 = false>
DEVI void stage_ds(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                   const unsigned char* xbase, int XP, DsCarry<NTL>& cr, const unsigned char* sclbs = nullptr, u32 s5rot = 0u,
                   u32 s5c0 = 0u, u32 s5c1 = 0u) {
  static_assert(!S5 || SCL != 1, "MOE_S5R: the stage's 8 pairs up front");
#else
template <int ORD, int DORD, int SCL, int WLD, int XLD, int MO, int SPL, int DEF, int NT, int NTL>
DEVI void stage_ds(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                   const unsigned char* xbase, int XP, DsCarry<NTL>& cr) {
  constexpr bool S5 = false;
#endif
  uint4 qw[2][4];
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
  if (SCL == 2 && !S5) { s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8); }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk)
    if (WLD == 0 || kk < WLD) {
      qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
      qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
    }
  u32 R6[8];
#ifdef MOE_S5R
  if constexpr (S5) {
    const uint2 s5w = *reinterpret_cast<const uint2*>(sclb);
    const u32 s5s = *reinterpret_cast<const u32*>(sclbs);
    s5r_bf(s5w.x, s5w.y, s5s, s5rot, s5c0, s5c1, R6);
  } else
#endif
  {
  if (SCL != 2) { s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8); }
  if (SCL != 1) s6o_bf(s6w0, s6w1, s6w2, R6);
  }
  uint4 bx[4][NTL][2];
  constexpr int XA = XLD == 1 ? 4 : (XLD == 2 ? 2 : (XLD == 3 ? 0 : 1));  // chunks loaded before the loop
#pragma unroll
  for (int c = 0; c < XA; ++c)
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      bx[c][nt][0] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + c * 128);
      bx[c][nt][1] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + c * 128 + 16);
    }
  if (DEF) ds_cmma<MO, SPL, DEF, NT, NTL>(acc, acc2, cr);  // (the previous stage's carried MMAs)
  u32 A[4][2][4][4];  // [chunk][rg][jj][reg]
  u32 Rc[4][2];
  auto rsel = [&](int kk, int rg) -> u32 { return SCL == 1 ? Rc[kk][rg] : R6[rg * 4 + kk]; };
  auto mma1 = [&](int kk, int rg, int jj, int nt) {
    if (DEF && kk == 3 && jj >= (DEF == 2 ? 2 : 0)) return;  // (carried to the next stage)
    const uint4 b0 = bx[kk][nt][0], b1 = bx[kk][nt][1];
    const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
    if (SPL && (jj & 1)) mma16816(acc2[rg][nt], A[kk][rg][jj][0], A[kk][rg][jj][1], A[kk][rg][jj][2], A[kk][rg][jj][3], B[2 * jj], B[2 * jj + 1]);
    else mma16816(acc[rg][nt], A[kk][rg][jj][0], A[kk][rg][jj][1], A[kk][rg][jj][2], A[kk][rg][jj][3], B[2 * jj], B[2 * jj + 1]);
  };
  auto mmaw = [&](int kk, int rg, int jj) {  // one word's MMAs (all token groups)
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) mma1(kk, rg, jj, nt);
  };
  auto mmas = [&](int kk) {  // a chunk's MMAs in MO order
    if (MO == 0) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj)
#pragma unroll
          for (int r = 0; r < 2; ++r) mma1(kk, r, jj, nt);
    } else if (MO == 1) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) mma1(kk, r, jj, nt);
    } else if (MO == 2) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
          for (int r = 0; r < 2; ++r) mma1(kk, r, jj, nt);
    } else {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int nt = 0; nt < NTL; ++nt) mma1(kk, r, jj, nt);
    }
  };
  auto dec = [&](int kk, int rg, int jj) { ds_dec(ds_wd(qw[rg][kk], jj), rsel(kk, rg), A[kk][rg][jj], DORD); };
  auto decall = [&](int kk) {  // a chunk's 8 decodes, v969 order (or jj-major for ORD 7)
    if (ORD == 7) {
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r) dec(kk, r, jj);
    } else {
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) dec(kk, r, jj);
    }
  };
  auto pre = [&](int kk) {  // per-chunk loads ahead and the chunk's scale pairs
    if (WLD > 0 && kk + WLD < 4) {
      qw[0][kk + WLD] = *reinterpret_cast<const uint4*>(wbase + (kk + WLD) * 512);
      qw[1][kk + WLD] = *reinterpret_cast<const uint4*>(wbase + 2048 + (kk + WLD) * 512);
    }
    const int xn = XLD == 0 ? kk + 1 : (XLD == 2 ? kk + 2 : (XLD == 3 ? kk : 99));
    if (xn < 4) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
        bx[xn][nt][0] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + xn * 128);
        bx[xn][nt][1] = *reinterpret_cast<const uint4*>(xbase + nt * 8 * XP + xn * 128 + 16);
      }
    }
  };
  auto scl = [&](int kk) { if (SCL == 1) { Rc[kk][0] = ds_r6(s6w0, s6w1, s6w2, 0, kk); Rc[kk][1] = ds_r6(s6w0, s6w1, s6w2, 1, kk); } };
  constexpr int LAG = ORD == 5 ? 1 : (ORD == 6 ? 2 : (ORD == 9 ? 4 : 0));
  if (ORD == 4 || ORD == 8) { scl(0); decall(0); }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    pre(kk);
    if (ORD == 0 || ORD == 7) { scl(kk); decall(kk); mmas(kk); }
    else if (ORD == 1) {
      scl(kk);
#pragma unroll
      for (int jj = 0; jj < 4; ++jj) { dec(kk, 0, jj); dec(kk, 1, jj); mmaw(kk, 0, jj); mmaw(kk, 1, jj); }
    } else if (ORD == 2) {
      scl(kk);
#pragma unroll
      for (int r = 0; r < 2; ++r) {
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) dec(kk, r, jj);
#pragma unroll
        for (int nt = 0; nt < NTL; ++nt)
#pragma unroll
          for (int jj = 0; jj < 4; ++jj) mma1(kk, r, jj, nt);
      }
    } else if (ORD == 3) {
      scl(kk);
      u32 o[2][4][4];
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) ds_ints(ds_wd(qw[r][kk], jj), o[r][jj], DORD);
#pragma unroll
      for (int r = 0; r < 2; ++r)
#pragma unroll
        for (int jj = 0; jj < 4; ++jj) ds_muls(o[r][jj], rsel(kk, r), A[kk][r][jj], DORD);
      mmas(kk);
    } else if (ORD == 4) {
      if (kk < 3) { scl(kk + 1); decall(kk + 1); }
      mmas(kk);
    } else if (ORD == 8) {
      if (kk < 3) scl(kk + 1);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        if (kk < 3) dec(kk + 1, i & 1, i >> 1);
        mmaw(kk, i & 1, i >> 1);
      }
    } else {  // word lag LAG, jj-major word order
      scl(kk);
#pragma unroll
      for (int i = 0; i < 8 + LAG; ++i) {
        if (i < 8) dec(kk, i & 1, i >> 1);
        if (i >= LAG) mmaw(kk, (i - LAG) & 1, (i - LAG) >> 1);
      }
    }
  }
  if (DEF) {
#pragma unroll
    for (int r = 0; r < 2; ++r)
#pragma unroll
      for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int e = 0; e < 4; ++e) cr.A[r][j][e] = A[3][r][j][e];
#pragma unroll
    for (int n = 0; n < NTL; ++n) { cr.b[n][0] = bx[3][n][0]; cr.b[n][1] = bx[3][n][1]; }
  }
}

#ifndef MOE_NO_WPDS  // (v1002: candidate A's codes by default)
#ifndef MOE_DS41
#define MOE_DS41 100000002
#endif
#ifndef MOE_DS42
#define MOE_DS42 100000012
#endif
#ifndef MOE_DS81
#define MOE_DS81 100000002
#endif
#ifndef MOE_DS82
#define MOE_DS82 100000012
#endif
#ifndef MOE_DS42M1
#define MOE_DS42M1 100000012
#endif
#endif
#ifndef MOE_DS41
#define MOE_DS41 0
#endif
#ifndef MOE_DS42
#define MOE_DS42 0
#endif
#ifndef MOE_DS81
#define MOE_DS81 0
#endif
#ifndef MOE_DS82
#define MOE_DS82 0
#endif
#ifndef MOE_DS41M1
#define MOE_DS41M1 0
#endif
#ifndef MOE_DS42M1
#define MOE_DS42M1 0
#endif
__host__ __device__ constexpr int ds_code(int rw, int kw, int nt, int k, int mw) {
  return (rw != 8 || kw != 1) ? 0 : (mw == 1 ? (nt == 4 ? (k == 1 ? MOE_DS41M1 : (k == 2 ? MOE_DS42M1 : 0)) : 0)
         : (nt == 4 ? (k == 1 ? MOE_DS41 : (k == 2 ? MOE_DS42 : 0)) : (nt == 8 ? (k == 1 ? MOE_DS81 : (k == 2 ? MOE_DS82 : 0)) : 0)));
}
__host__ __device__ constexpr int ds_def(int c) { return c >= 100000000 ? c % 10 : 0; }
template <int C, int NT, int NTL>
DEVI void stage_ds_c(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                     const unsigned char* xbase, int XP, DsCarry<NTL>& cr) {
  static_assert(C >= 100000000 && C < 200000000, "MOE_DS*: 1<ORD><DORD><SCL><WLD><XLD><MO><SPL><DEF>");
  stage_ds<(C / 10000000) % 10, (C / 1000000) % 10, (C / 100000) % 10, (C / 10000) % 10, (C / 1000) % 10, (C / 100) % 10,
           (C / 10) % 10, C % 10, NT, NTL>(acc, acc2, wbase, sclb, xbase, XP, cr);
}
#ifdef MOE_S5R
template <int C, int NT, int NTL>
DEVI void stage_ds_c5(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const unsigned char* wbase, const unsigned char* sclb,
                      const unsigned char* sclbs, u32 rot, u32 c0, u32 c1, const unsigned char* xbase, int XP, DsCarry<NTL>& cr) {
  stage_ds<(C / 10000000) % 10, (C / 1000000) % 10, (C / 100000) % 10, (C / 10000) % 10, (C / 1000) % 10, (C / 100) % 10,
           (C / 10) % 10, C % 10, NT, NTL, true>(acc, acc2, wbase, sclb, xbase, XP, cr, sclbs, rot, c0, c1);
}
#endif
// after an item's stage loop: the carried MMAs (DEF), then (SPL) the second accumulator set into the first
template <int C, int NT, int NTL>
DEVI void ds_flush(float (&acc)[2][NT][4], float (&acc2)[2][NT][4], const DsCarry<NTL>& cr) {
  if constexpr (C != 0 && ds_def(C) != 0) ds_cmma<(C / 100) % 10, (C / 10) % 10, C % 10, NT, NTL>(acc, acc2, cr);
  if constexpr (C != 0 && (C / 10) % 10 != 0) {
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NTL; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) { acc[a][b][c] += acc2[a][b][c]; acc2[a][b][c] = 0.f; }
  }
}

// MOE_F16MS: stage_compute on FP16 operands (the _POSH words, FP16 activations) into FP16 accumulators
// (hacc as the wgmma tiles keep them: [row group][n8 group][rows g / g + 8 as half2])
template <int NT, int NTL, bool S6V = false, bool ZP = false>
DEVI void stage_compute_h(u32 (&hacc)[2][NT][2], const unsigned char* wbase, const unsigned char* sclb,
                          const unsigned char* xbase, int XP, const unsigned char* xlast = nullptr) {
  uint4 qw[2][4];
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    qw[0][kk] = *reinterpret_cast<const uint4*>(wbase + kk * 512);
    qw[1][kk] = *reinterpret_cast<const uint4*>(wbase + 2048 + kk * 512);
  }
  uint2 sv0, sv1;
  u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;
  if constexpr (S6V) {
    s6w0 = *reinterpret_cast<const u32*>(sclb); s6w1 = *reinterpret_cast<const u32*>(sclb + 4); s6w2 = *reinterpret_cast<const u32*>(sclb + 8);
  } else {
    sv0 = *reinterpret_cast<const uint2*>(sclb);
    sv1 = *reinterpret_cast<const uint2*>(sclb + 256);
  }
  u32 R6[8];  // (MOE_S6O: the stage's 8 scale-pair registers)
  if constexpr (S6V && MOE_S6OV) s6o_h(s6w0, s6w1, s6w2, R6);
  uint4 bx[2][NTL][2];
#pragma unroll
  for (int nt = 0; nt < NTL; ++nt) {
    const unsigned char* xp = (ZP && nt == NTL - 1) ? xlast : xbase + nt * 8 * XP;
    bx[0][nt][0] = *reinterpret_cast<const uint4*>(xp);
    bx[0][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
  }
#pragma unroll
  for (int kk = 0; kk < 4; ++kk) {
    if (kk < 3) {
#pragma unroll
      for (int nt = 0; nt < NTL; ++nt) {
        const unsigned char* xp = ((ZP && nt == NTL - 1) ? xlast : xbase + nt * 8 * XP) + (kk + 1) * 128;
        bx[(kk + 1) & 1][nt][0] = *reinterpret_cast<const uint4*>(xp);
        bx[(kk + 1) & 1][nt][1] = *reinterpret_cast<const uint4*>(xp + 16);
      }
    }
    const uint4 q0 = qw[0][kk], q1 = qw[1][kk];
    u32 sg0, sg80, sg1, sg81;
    if constexpr (S6V) {
      if constexpr (MOE_S6OV) { sg0 = sg80 = R6[kk]; sg1 = sg81 = R6[4 + kk]; }
      else if (kk == 0) { sg0 = scale6h<0>(s6w0, s6w1, s6w2); sg80 = scale6h<1>(s6w0, s6w1, s6w2); sg1 = scale6h<8>(s6w0, s6w1, s6w2); sg81 = scale6h<9>(s6w0, s6w1, s6w2); }
      else if (kk == 1) { sg0 = scale6h<2>(s6w0, s6w1, s6w2); sg80 = scale6h<3>(s6w0, s6w1, s6w2); sg1 = scale6h<10>(s6w0, s6w1, s6w2); sg81 = scale6h<11>(s6w0, s6w1, s6w2); }
      else if (kk == 2) { sg0 = scale6h<4>(s6w0, s6w1, s6w2); sg80 = scale6h<5>(s6w0, s6w1, s6w2); sg1 = scale6h<12>(s6w0, s6w1, s6w2); sg81 = scale6h<13>(s6w0, s6w1, s6w2); }
      else { sg0 = scale6h<6>(s6w0, s6w1, s6w2); sg80 = scale6h<7>(s6w0, s6w1, s6w2); sg1 = scale6h<14>(s6w0, s6w1, s6w2); sg81 = scale6h<15>(s6w0, s6w1, s6w2); }
    } else {
      const u32 sw0 = kk < 2 ? sv0.x : sv0.y, sw1 = kk < 2 ? sv1.x : sv1.y;
      sg0 = (kk & 1) ? scale_of_h<2>(sw0) : scale_of_h<0>(sw0);
      sg80 = (kk & 1) ? scale_of_h<3>(sw0) : scale_of_h<1>(sw0);
      sg1 = (kk & 1) ? scale_of_h<2>(sw1) : scale_of_h<0>(sw1);
      sg81 = (kk & 1) ? scale_of_h<3>(sw1) : scale_of_h<1>(sw1);
    }
    u32 A[2][4][4];
    MOE_DQHO(q0.x, sg0, sg80, A[0][0][0], A[0][0][1], A[0][0][2], A[0][0][3]);
    MOE_DQHO(q0.y, sg0, sg80, A[0][1][0], A[0][1][1], A[0][1][2], A[0][1][3]);
    MOE_DQHO(q0.z, sg0, sg80, A[0][2][0], A[0][2][1], A[0][2][2], A[0][2][3]);
    MOE_DQHO(q0.w, sg0, sg80, A[0][3][0], A[0][3][1], A[0][3][2], A[0][3][3]);
    MOE_DQHO(q1.x, sg1, sg81, A[1][0][0], A[1][0][1], A[1][0][2], A[1][0][3]);
    MOE_DQHO(q1.y, sg1, sg81, A[1][1][0], A[1][1][1], A[1][1][2], A[1][1][3]);
    MOE_DQHO(q1.z, sg1, sg81, A[1][2][0], A[1][2][1], A[1][2][2], A[1][2][3]);
    MOE_DQHO(q1.w, sg1, sg81, A[1][3][0], A[1][3][1], A[1][3][2], A[1][3][3]);
#pragma unroll
    for (int nt = 0; nt < NTL; ++nt) {
      const uint4 b0 = bx[kk & 1][nt][0], b1 = bx[kk & 1][nt][1];
      const u32 B[8] = {b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w};
#pragma unroll
      for (int jj = 0; jj < 4; ++jj)
#pragma unroll
        for (int r = 0; r < 2; ++r)
          mma16816h(hacc[r][nt], A[r][jj][0], A[r][jj][1], A[r][jj][2], A[r][jj][3], B[2 * jj], B[2 * jj + 1]);
    }
  }
}

// Work-queue order: every gate/up item (tile-major), then every down item (tile-major).
DEVI void decode_item(int item, int ntiles, int B1, int B2, int& phase, int& tile, int& idx) {
  const int n1 = ntiles * B1;
  if (item < n1) { phase = 1; tile = item / B1; idx = item - tile * B1; }
  else { phase = 2; tile = (item - n1) / B2; idx = item - n1 - tile * B2; }
}
// Down items of tiles from tsplit on are split KSX ways in k instead of KS2: the queue's last
// wave is short, so CTAs finish together.
DEVI void decode_item2(int item, int ntiles, int tsplit, int NRB1, int NRB2, int KS2, int KSX,
                       int& phase, int& tile, int& rb, int& ks, int& kss) {
  const int n1 = ntiles * NRB1;
  if (item < n1) { phase = 1; tile = item / NRB1; rb = item - tile * NRB1; ks = 0; kss = 1; return; }
  phase = 2;
  int j = item - n1;
  const int na = tsplit * NRB2 * KS2;
#ifdef MOE_WZ_SDEC
  if (j < na) { kss = KS2; tile = j / (NRB2 * KS2); j -= tile * NRB2 * KS2; rb = j / KS2; ks = j - rb * KS2; }
  else { kss = KSX; j -= na; const int t2 = j / (NRB2 * KSX); j -= t2 * NRB2 * KSX; tile = tsplit + t2; rb = j / KSX; ks = j - rb * KSX; }
#else
  if (j < na) { kss = KS2; tile = j / (NRB2 * KS2); j -= tile * NRB2 * KS2; }
  else { kss = KSX; j -= na; const int t2 = j / (NRB2 * KSX); j -= t2 * NRB2 * KSX; tile = tsplit + t2; }
  rb = j / kss; ks = j - rb * kss;
#endif
}

struct Params {
  const u16* x; const int* ids; const float* topk_w; int M; int local_start;
  const u32* w13; const unsigned char* s13; const float* gs13;
  const u32* w2; const unsigned char* s2; const float* gs2; const float* nw1;
  u16* inter; float* ypart; u16* out; int* ctr; int pmax;
  u16* xs;  // NT >= 2: the gate/up activations gathered per tile, stage-major like the intermediate
  float* ssq;  // [pmax][64]: per pair and 64-row slot, the sum of squares of y * (1 + w), full-k items
  // tensor maps of this config's stage boxes (RGS row groups x KW k chunks): w13, s13, w2, s2
  const unsigned char* tmap;
  u16* yh;  // [pmax][4096] BF16 down output of pairs whose down items span all of k (as SGLang keeps it)
  // the 64-token config's stage blocks: per expert, k chunk and 256-row block, the 32 KB of weights
  // then their 4 KB of scales (one copy per stage)
  const unsigned char* wc13; const unsigned char* wc2;
  const unsigned char* wc13h; const unsigned char* wc2h;  // (MOE_F16: the same blocks with _POSH words)
  const u32* w13h; const u32* w2h;  // (MOE_F16_NT4: w13 / w2 words with _POSH bit positions)
  const unsigned char* wb13; const unsigned char* wb2;  // (MOE_WPS_WBLK: [expert][item][stage][weights | scales])
};
// Constant-bank values used later in a call fetched at its start: a first use behind the weight
// stream waits microseconds for its constant-cache line (the one-token kernel's first stage took
// 3.5 us instead of 1).
DEVI void warm_consts() {
  u32 c0, c1, c2;
  asm volatile("ld.const.u32 %0, [c_shl];" : "=r"(c0));
  asm volatile("ld.const.u32 %0, [c_shl+4];" : "=r"(c1));
  asm volatile("ld.const.u32 %0, [c_s16];" : "=r"(c2));
  asm volatile("" :: "r"(c0), "r"(c1), "r"(c2));
}
#define WARM_P(f) asm volatile("" :: "l"((u64)(f)))
DEVI void st_bf4(u16* p, float4 v) {
  const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
  *reinterpret_cast<uint2*>(p) = make_uint2(lo, hi);
}
DEVI float4 ld_bf4(const u16* p) {
  const uint2 u = __ldcg(reinterpret_cast<const uint2*>(p));
  return make_float4(u2f(u.x << 16), u2f(u.x & 0xFFFF0000u), u2f(u.y << 16), u2f(u.y & 0xFFFF0000u));
}
DEVI float4 bf_round4(float4 v) {  // v as stored in BF16
  return make_float4(u2f((u32)f2bf(v.x) << 16), u2f((u32)f2bf(v.y) << 16), u2f((u32)f2bf(v.z) << 16), u2f((u32)f2bf(v.w) << 16));
}
#if defined(DLM_CF) || defined(DLM_CF_BF2)
// (DLM_CF_BF2) bf_round4 by two packed RN conversions (F2FP) instead of four F2F: the same BF16 values
DEVI float4 bf_round4p(float4 v) {
  u32 lo, hi;
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(lo) : "f"(v.y), "f"(v.x));
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(hi) : "f"(v.w), "f"(v.z));
  return make_float4(u2f(lo << 16), u2f(lo & 0xFFFF0000u), u2f(hi << 16), u2f(hi & 0xFFFF0000u));
}
#define DLM_BFR bf_round4p
#else
#define DLM_BFR bf_round4
#endif

// Register split after the role dispatch: the launch gives 168 per thread (384 threads), so the
// producer warpgroup's release must cover the consumers' increase: 128 (168 - PREG) >= 256 (CREG - 168).
#ifndef MOE_PREG
#define MOE_PREG 64
#endif
#ifndef MOE_CREG
#define MOE_CREG 216
#endif
#define MOE_STR2(x) #x
#define MOE_STR(x) MOE_STR2(x)
#ifndef MOE_WGMIN
#define MOE_WGMIN 3  // (judge lab, v141: 3 +0.8% at bs256 over 5)
#endif
// MOE_NO_COMPUTE: consumers wait for and release every stage without decoding it (timing of the
// data movement alone; the outputs are garbage)
#ifdef MOE_XB0
#define MOE_XB0V true
#else
#define MOE_XB0V false
#endif
#ifdef MOE_NO_COMPUTE
#define MOE_NOC true
#else
#define MOE_NOC false
#endif
// RW row-warps x KW k-warps = 8 consumer warps, each owning 2 row groups (32 rows) and 256 k of
// every stage. A stage: RB = 32*RW rows x KW*256 k of weights (32 KB) + scales (4 KB) + up to
// 8*NT activation rows.
#ifdef MOE_FT_E4
// (WP-FAST MOE_FT_E4) the early-start producer's extra first stages s0 .. s1 - 1 of its first item (records, expected
// bytes, the WBLK weight block, this lane's x row); separate so its registers do not move the kernel's allocation
__device__ __noinline__ void ft_e4x(int* info, u32 st0, u32 b0, const unsigned char* wsrc, u32 wbs, u32 wby, const u16* xrow,
                                    u32 xoff, u32 xbytes, int xstep, int stage, int4 itrn, int p0, int e, int st1, int s0,
                                    int s1, u64 polw, u64 polx) {
  const int lane = threadIdx.x & 31;
#pragma unroll 1
  for (int st = s0; st < s1; ++st) {
    const u32 full = b0 + st * 8;
    if (lane == 0) {
      int4* fi = reinterpret_cast<int4*>(info + st * 12);
      fi[0] = make_int4(itrn.x, 1, itrn.y, itrn.z);
      fi[1] = make_int4(0, st, st == st1 - 1, itrn.w);
      fi[2] = make_int4(p0, e, 0, 0);
      mbar_arrive_tx(full, wby + itrn.w * xbytes);
      bulk_g2s(st0 + st * stage, wsrc + (size_t)st * wbs, wby, full, polw);
    }
    __syncwarp();
    if (xoff != 0xffffffffu) bulk_g2s(st0 + st * stage + xoff, xrow + st * xstep, xbytes, full, polx);
  }
  __syncwarp();
}
#endif
#ifdef SU_EP
// (SU SU_EPF 1) the early-start producer's prologue (see moe_body's SU_EP block) as a separate function: its code is
// out of the routing warps' fall-through path and its registers do not move the kernel's allocation
template <int NRB1_, int ST1_, int STAGE_, int WBY0_, int WBY_, int WBS_, int XOFF_, int XP_, int XB_, int XST_, int SUE_>
__device__ __noinline__ void su_epf(int4 hv0, int4 hv1, int M, int lstart, int item, unsigned char* info, u32 st0, u32 b0,
                                    u32 eisb, const unsigned char* wb, const u16* x
#ifdef MOE_FT_TS
                                    , u32* fts
#endif
                                    ) {
  const int lane = threadIdx.x & 31;
  u32 em = 0;
  if (lane < M) {
    const int ev[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = ev[j] - lstart;
      em |= (unsigned)e < 32u ? 1u << e : 0u;
    }
  }
  const u32 act = __reduce_or_sync(0xffffffffu, em);
#ifdef MOE_FT_TS
  if (lane == 0) fts[25] = ft_gt();
#endif
  if (item < NRB1_ * __popc(act)) {
    const int tile = item / NRB1_, rb = item - tile * NRB1_;
    const u32 own = __ballot_sync(0xffffffffu, ((act >> lane) & 1u) && __popc(act & ((1u << lane) - 1u)) == tile);
    const int e = __ffs(own) - 1;
    const u32 bme = __ballot_sync(0xffffffffu, (em >> e) & 1u);
    const int n = __popc(bme);
    const int p0 = (int)__reduce_add_sync(0xffffffffu, (u32)__popc(em & ((1u << e) - 1u)));
    const int r = ((bme >> lane) & 1u) ? __popc(bme & ((1u << lane) - 1u)) : -1;
#ifdef MOE_FT_TS
    if (lane == 0) fts[26] = ft_gt();
#endif
    const u64 polw = policy_evict_first(), polx = policy_evict_last();
    const unsigned char* src = wb + (size_t)(e * NRB1_ + rb) * ST1_ * WBS_;
#if defined(SU_EPU) && SU_EPU == 1
#pragma unroll 1
#endif
    for (int st = 0; st < SUE_; ++st) {
      const u32 full = b0 + st * 8;
      if (lane == 0) {
        int4* fi = reinterpret_cast<int4*>(info + st * 48);
        fi[0] = make_int4(item, 1, tile, rb);
        fi[1] = make_int4(0, st, st == ST1_ - 1, n);
        fi[2] = make_int4(p0, e, 0, 0);
        mbar_arrive_tx(full, (st == 0 ? WBY0_ : WBY_) + n * XB_);
        bulk_g2s(st0 + st * STAGE_, src + (size_t)st * WBS_, st == 0 ? WBY0_ : WBY_, full, polw);
      }
      __syncwarp();
      if (r >= 0) bulk_g2s(st0 + st * STAGE_ + XOFF_ + r * XP_, x + (size_t)lane * 4096 + st * XST_, XB_, full, polx);
#ifdef MOE_FT_TS
      __syncwarp();
      if (lane == 0 && st < 2) fts[27 + st] = ft_gt();
#endif
    }
  }
  __syncwarp();
  if (lane == 0) {
    mbar_arrive(eisb);
#ifdef MOE_FT_TS
    fts[29] = ft_gt();
#endif
  }
}
#endif
#ifdef MOE_WP32_FST
// (v831 MOE_WP32_FST) warp 8, right after the routing bitmaps: the CTA's first item's first ns stages (records, expected
// bytes, weights + scales, x rows) when that item's tile has at most cmax tokens (an mma.sync / XDIR tile). A separate
// function: its registers do not move the kernel's allocation (inlined, the consumer stage loops were re-scheduled).
__device__ __noinline__ void wp32_fst(const u32* bm, const u32* w13, const unsigned char* s13, const u16* x, int M,
                                      unsigned char* info, u32 st0, u32 b0, int item, int nrb1, int ns, int stage,
                                      int wb, int sb, int srg, int rgs, int xp, int cmax, int dry
#ifdef MOE_WP32_TR
                                      , int* tst
#endif
#ifdef MOE_FT_TS
                                      , u32* fts
#endif
#ifdef MOE_S5R
                                      , int s5cr
#endif
                                      ) {
  const int lane = threadIdx.x & 31;
#ifdef MOE_WP32_TR
#define WP32_ST(k) do { if (lane == 0) tst[k] = (int)gtimer(); } while (0)
#else
#define WP32_ST(k) do {} while (0)
#endif
  if (!dry) WP32_ST(0);
#ifdef SU_F32
  const bool live = (dry & 1) == 0;
  u32 bml;
  if (dry & 2) {  // (SU_F32) bm = the routing ids: this warp's own per-expert token bitmaps
    const int lstart = dry >> 8;
    u32 em = 0;
    if (lane < M) {
      const int4 v0 = reinterpret_cast<const int4*>(bm)[lane * 2], v1 = reinterpret_cast<const int4*>(bm)[lane * 2 + 1];
      const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int e = ev[j] - lstart;
        em |= (unsigned)e < 32u ? 1u << e : 0u;
      }
    }
    bml = em;  // lane t: token t's experts -> lane e: expert e's tokens (5-round butterfly transpose)
#pragma unroll
    for (int j = 16; j > 0; j >>= 1) {
      const u32 m = j == 16 ? 0x0000FFFFu : (j == 8 ? 0x00FF00FFu : (j == 4 ? 0x0F0F0F0Fu : (j == 2 ? 0x33333333u : 0x55555555u)));
      const u32 y = __shfl_xor_sync(0xffffffffu, bml, j);
      bml = (lane & j) ? ((bml & ~m) | ((y >> j) & m)) : ((bml & m) | ((y & m) << j));
    }
#ifdef MOE_FT_TS
    if (lane == 0) fts[25] = ft_gt();
#endif
  } else {
    bml = bm[lane];
  }
  const int st_lo = (dry >> 4) & 15;
#else
  const bool live = dry == 0;
  const u32 bml = bm[lane];
  constexpr int st_lo = 0;
#endif
  const int c = __popc(bml);  // (MW 1: one bitmap word per expert; tiles of <= 32 tokens: one tile per expert)
  const int tile0 = item / nrb1, rb0 = item - tile0 * nrb1;
#ifdef MOE_WP32_FSLOW
  int rank = 0;
#pragma unroll 1
  for (int j = 0; j < 32; ++j) {
    const int cj = __shfl_sync(0xffffffffu, c, j);
    rank += (cj > c) || (cj == c && j < lane);
  }
  const u32 own = __ballot_sync(0xffffffffu, c > 0 && c <= cmax && rank == tile0);
  WP32_ST(1);
  if (own == 0u) return;
  const int e0 = __ffs(own) - 1;
  const int p0 = __reduce_add_sync(0xffffffffu, (c > 0 && rank < tile0) ? c : 0);  // (the routing's pair offset)
#else
  // (v835) the tile0-th expert in the tile table's order (count desc, index asc): tile0 + 1 max steps over unique keys
  int key = c > 0 ? (c << 5) | (31 - lane) : -1;
  int p0 = 0, mx = -1;
#pragma unroll 1
  for (int k = 0; k <= tile0; ++k) {
    mx = __reduce_max_sync(0xffffffffu, key);
    if (mx < 0) break;
    if (k < tile0) { p0 += mx >> 5; if (lane == 31 - (mx & 31)) key = -1; }
  }
  if (live) WP32_ST(1);
#ifdef MOE_FT_TS
  if (live && lane == 0) fts[26] = ft_gt();
#endif
#ifdef MOE_WP32_FSTW
  if (live && mx < 0) return;  // (v836 FSTW: wgmma tiles too, without their x rows)
#else
  if (live && (mx < 0 || (mx >> 5) > cmax)) return;
#endif
  const int e0 = 31 - (mx & 31);
#endif
  const u32 bme = __shfl_sync(0xffffffffu, bml, e0);
  const int n = __popc(bme);
#ifdef MOE_WP32_FSTW
  const bool wgt = n > cmax;
  const int r = (live && !wgt && lane < M && ((bme >> lane) & 1u)) ? __popc(bme & ((1u << lane) - 1u)) : -1;
  const u32 xbytes = wgt ? 4 * ((n + 7) & ~7) * 128 : n * 512;
#else
  const int r = (live && lane < M && ((bme >> lane) & 1u)) ? __popc(bme & ((1u << lane) - 1u)) : -1;  // this token's tile row
  const u32 xbytes = n * 512;
#endif
  const u64 polw = policy_evict_first(), polx = policy_evict_last();
  const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(w13 + (size_t)e0 * (8192 * 512)) + (size_t)rb0 * rgs * 2048;
  const unsigned char* ssrc = s13 + (size_t)e0 * (8192 * srg) + (size_t)rb0 * rgs * srg;
  // stage by stage, as the producer loop would: record + arrival, weights, scales, the stage's x rows (the SM's TMA
  // unit takes the copies in order, so stage 0 completes first)
#pragma unroll 1
  for (int st = st_lo; st < ns; ++st) {
    const u32 full = b0 + st * 8;
    if (lane == 0 && live) {
      int4* fi = reinterpret_cast<int4*>(info + st * 48);
      fi[0] = make_int4(item, 1, tile0, rb0);
      fi[1] = make_int4(0, st, 0, n);
      fi[2] = make_int4(p0, e0, 0, 0);
#ifdef MOE_WP32_FSTNX
      mbar_arrive_tx(full, wb + sb);  // (timing only: the first stages without their x rows)
#elif defined(MOE_S5R)
      mbar_arrive_tx(full, wb + (s5cr ? sb - sb / 6 + (st == 0 ? s5cr : 0) : sb) + xbytes);  // (MOE_S5R: 5-bit scales)
#else
      mbar_arrive_tx(full, wb + sb + xbytes);
#endif
      bulk_g2s(st0 + st * stage, wsrc + (size_t)st * 512 * 2048, rgs * 2048, full, polw);
#ifdef MOE_S5R
      bulk_g2s(st0 + st * stage + wb, ssrc + (size_t)st * 512 * srg, s5cr ? rgs * srg - rgs * srg / 6 + (st == 0 ? s5cr : 0) : rgs * srg, full, polw);
#else
      bulk_g2s(st0 + st * stage + wb, ssrc + (size_t)st * 512 * srg, rgs * srg, full, polw);
#endif
    }
    if (st == 0 && live) WP32_ST(2);
    __syncwarp();
#ifndef MOE_WP32_FSTNX
    if (r >= 0) bulk_g2s(st0 + st * stage + wb + sb + r * xp, x + (size_t)lane * 4096 + st * 256, 512, full, polx);
#endif
    if (st == 0 && live) WP32_ST(3);
#ifdef MOE_FT_TS
    if (st < 2 && live && lane == 0) fts[27 + st] = ft_gt();
#ifdef SU_F32
    if (st == 2 && live && lane == 0) fts[37] = ft_gt();  // (SU_F32 trace: stage 2 issued)
#endif
#endif
  }
  __syncwarp();
  if (live) WP32_ST(4);
#undef WP32_ST
}
#endif
#if defined(MOE_WP32_FST) && defined(MOE_WP32_FSTW)
// (v836 MOE_WP32_FSTW) the producer, a wgmma first tile: once every CTA's gather is released, the first ns stages'
// gathered x chunks (4 lanes, the wgmma k-chunk layout); noinline: the kernel's allocation stays as without it
__device__ __noinline__ void wp32_fstx(const int* cb3, int grid, const unsigned char* xg, u32 st0, u32 b0, int ns,
                                       int stage, int wbsb, int t, u32 bytes) {
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    while (ld_acquire(cb3) < grid) {}
    asm volatile("fence.proxy.async.global;" ::: "memory");
  }
  __syncwarp();
  const u64 polx = policy_evict_last();
#pragma unroll 1
  for (int sf = 0; sf < ns; ++sf)
    if (lane < 4) bulk_g2s(st0 + sf * stage + wbsb + lane * t * 128, xg + ((size_t)(sf * 4 + lane) * t) * 128, bytes, b0 + sf * 8, polx);
  __syncwarp();
}
#endif

#ifdef MOE_E2_TOKF
// (v912 MOE_E2_TOKF) the one-k-warp configs' token combine (SHFL pair lanes, ECL early claims, CG pairs per round)
template <int MW, int T, int NRB2, int KS2, int KSXM, int NK2, int CG, bool TILEDONE, bool HSPLW, int TKA, int PAROFF>
__device__ __noinline__ void e2_tok(const signed char* lid, const u32* bm, const int* wpre, const int* off, const int* ftile,
                                    int* scal, float* rbuf, const u16* yh, const float* ypart, int pmax, const float* nw1,
                                    const float* topk_w, u16* out, int* ctr, int M, int tsplit_a, int psplit_a, int* cb_a) {
  struct { int* ctr; } P{ctr};  // (the trace macros' P.ctr)
  (void)P;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int tsplit = (TKA & 1) ? tsplit_a : reinterpret_cast<volatile int*>(scal)[4];
  const int psplit = (TKA & 1) ? psplit_a : reinterpret_cast<volatile int*>(scal)[5];
  int* const CB = (TKA & 2) ? cb_a : ctr + (PAROFF ? reinterpret_cast<volatile int*>(scal)[14] * PAROFF : 0);
  int* const cnt2 = CB + 8192;
#ifdef MOE_E2_FORD
  // claim index -> token in the order of the token's last pair (pairs are in tile order, about completion order)
  u16* ordr;
  {
    u32* obits = reinterpret_cast<u32*>(rbuf + 128);  // [<= 160] bitmap of token keys (t: no local pair; M + last pair)
    int* opre = reinterpret_cast<int*>(obits + 160);  // [<= 160] exclusive popcount prefix
    ordr = reinterpret_cast<u16*>(opre + 160);        // [M] claim index -> token
    const int nkw = (M + scal[3] + 31) >> 5;
    for (int i = tid; i < nkw; i += 256) obits[i] = 0u;
    consumer_sync();
    int key[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = tid + 256 * j;
      if (t < M) {
        int L = -1;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          const int e = lid[t * 8 + sl];
          if (e >= 0) {
            const u32 word = bm[e * MW + (t >> 5)];
            L = max(L, off[e] + wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u)));
          }
        }
        key[j] = L < 0 ? t : M + L;
        atomicOr(&obits[key[j] >> 5], 1u << (key[j] & 31));
      }
    }
    consumer_sync();
    if (warp == 0) {
      int base = 0;
      for (int w0 = 0; w0 < nkw; w0 += 32) {
        const int w = w0 + lane;
        const int c = w < nkw ? __popc(obits[w]) : 0;
        int sc = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int a = __shfl_up_sync(0xffffffffu, sc, d); if (lane >= d) sc += a; }
        if (w < nkw) opre[w] = base + sc - c;
        base += __shfl_sync(0xffffffffu, sc, 31);
      }
    }
    consumer_sync();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = tid + 256 * j;
      if (t < M) ordr[opre[key[j] >> 5] + __popc(obits[key[j] >> 5] & ((1u << (key[j] & 31)) - 1u))] = (u16)t;
    }
    consumer_sync();
  }
#endif
  float4 w4s[4];  // (this thread's post-norm weights, the same for every token)
#pragma unroll
  for (int k = 0; k < 4; ++k) w4s[k] = *reinterpret_cast<const float4*>(nw1 + (tid + 256 * k) * 4);
  if (tid == 0) scal[8] = atomicAdd(CB + 4, 1);
  consumer_sync();
  int ci = scal[8];
  consumer_sync();
  for (int epar = 0; ci < M; epar ^= 1) {
#ifdef MOE_E2_FORD
    const int t = (int)ordr[ci];
#else
    const int t = ci;
#endif
#ifdef MOE_E2T
    if (tid == 0) { E2U(120000, t, 0, blockIdx.x + 1); E2U(120000, t, 1, gtimer()); }
#endif
    // the token's pairs compacted into lanes (lane j of every warp: pair j, its weight and tile)
    int np, pl = 0, tlq = -1, slq = 0;
    float wq = 0.f;
    {
      const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
      const u32 vm = __ballot_sync(0xffffffffu, e >= 0);
      np = __popc(vm);
      int pv = 0, tv = -1;
      float wv = 0.f;
      if (e >= 0) {
        const u32 word = bm[e * MW + (t >> 5)];
        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));  // rank in the expert
        pv = off[e] + pr;
#ifndef MOE_E2_FTW
        wv = topk_w[t * 8 + lane];
#endif
        tv = ftile[e] + pr / T;
      }
      const int src = lane < np ? (int)__fns(vm, 0, lane + 1) : 0;
      pl = __shfl_sync(0xffffffffu, pv, src);
#ifndef MOE_E2_FTW
      wq = __shfl_sync(0xffffffffu, wv, src);
#else
      (void)wv;
#endif
      tlq = __shfl_sync(0xffffffffu, tv, src);
      slq = src;
      if (lane >= np) tlq = -1;
    }
#ifdef MOE_E2_FTG
    {  // the pairs sorted by tile (later tiles finish later): rank by (tile, lane), then gather
      int rk = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ti = __shfl_sync(0xffffffffu, tlq, i);
        if (i < np && lane < np && (ti < tlq || (ti == tlq && i < lane))) ++rk;
      }
      int sj = lane;
#pragma unroll
      for (int j = 0; j < 8; ++j) { const int rj = __shfl_sync(0xffffffffu, rk, j); if (j < np && lane < np && rj == lane) sj = j; }
      pl = __shfl_sync(0xffffffffu, pl, sj);
#ifndef MOE_E2_FTW
      wq = __shfl_sync(0xffffffffu, wq, sj);
#endif
      tlq = __shfl_sync(0xffffffffu, tlq, sj);
      slq = __shfl_sync(0xffffffffu, slq, sj);
      if (lane >= np) tlq = -1;
    }
#ifdef MOE_E2_FTW
    if (lane < np) wq = topk_w[t * 8 + slq];  // (needed only at the reduction: in flight during the polls and loads)
#endif
    int enxt = M;
#else
#ifdef MOE_E2_FTW
    if (lane < np) wq = topk_w[t * 8 + slq];
#endif
    if (TILEDONE && warp == 0 && tlq >= 0) {  // (one polling lane per pair)
      const int want = NRB2 * (tlq >= tsplit ? KSXM : KS2) * (HSPLW ? 2 : 1);
#ifndef MOE_NO_WORK
#ifdef MOE_E2_FPA
      if (ld_acquire(&cnt2[tlq]) < want) {
        while (ld_relaxed(&cnt2[tlq]) < want) {}
        MOE_ACQ_CLOSE(&cnt2[tlq]);
      }
#else
      while (ld_relaxed(&cnt2[tlq]) < want) {}
      MOE_ACQ_CLOSE(&cnt2[tlq]);
#endif
#endif
#ifdef MOE_E2T
      E2U(120000, t, 6 + lane, tlq | ((tlq >= tsplit ? 1 : 0) << 15) | (want << 16));
      E2U(180000, t, lane, gtimer());
      E2U(180000, t, 8 + lane, want);
#endif
    }
    if constexpr (TILEDONE) consumer_sync();
#ifdef MOE_E2T
    if (tid == 0) { E2U(120000, t, 2, gtimer()); E2U(120000, t, 5, np); }
#endif
    int enxt = M;
    if (tid == 0) enxt = atomicAdd(CB + 4, 1);
#endif
    float accv[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) accv[k] = 0.f;
    int rnd = 0;
    for (int q0 = 0; q0 < np; q0 += CG, ++rnd) {
#ifdef MOE_E2_FTG
      // this group's tiles (one polling lane per pair), then its loads and reduction
      if (TILEDONE && warp == 0 && tlq >= 0 && lane >= q0 && lane < q0 + CG) {
        const int want = NRB2 * (tlq >= tsplit ? KSXM : KS2) * (HSPLW ? 2 : 1);
#ifndef MOE_NO_WORK
#ifdef MOE_E2_FPA
        if (ld_acquire(&cnt2[tlq]) < want) {
          while (ld_relaxed(&cnt2[tlq]) < want) {}
          MOE_ACQ_CLOSE(&cnt2[tlq]);
        }
#else
        while (ld_relaxed(&cnt2[tlq]) < want) {}
        MOE_ACQ_CLOSE(&cnt2[tlq]);
#endif
#endif
#ifdef MOE_E2T
        E2U(120000, t, 6 + lane, tlq | ((tlq >= tsplit ? 1 : 0) << 15) | (want << 16));
        E2U(180000, t, lane, gtimer());
        E2U(180000, t, 8 + lane, want);
#endif
      }
      if constexpr (TILEDONE) consumer_sync();
#ifdef MOE_E2T
      if (tid == 0 && rnd == 0) { E2U(120000, t, 2, gtimer()); E2U(120000, t, 5, np); }
#endif
      if (rnd == 0 && tid == 0) enxt = atomicAdd(CB + 4, 1);
#endif
      float v[CG][16];
      float ss[CG];
#ifdef MOE_E2_FLD
      static_assert(NK2 == 1, "MOE_E2_FLD: one fp32 row per split pair (KRED)");
      uint2 rb[CG][4];
      float4 rf[CG][4];
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {  // (loads only: nothing waits for them until all are issued)
        const int p = __shfl_sync(0xffffffffu, pl, (q0 + gq) & 31);
        const bool live = q0 + gq < np;
        const bool spl = p >= psplit && KSXM > 1;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int n = (tid + 256 * k) * 4;
          rb[gq][k] = make_uint2(0u, 0u);
          rf[gq][k] = make_float4(0.f, 0.f, 0.f, 0.f);
          if (live && !spl) rb[gq][k] = __ldcg(reinterpret_cast<const uint2*>(yh + (size_t)p * 4096 + n));
          if (live && spl) rf[gq][k] = __ldcg(reinterpret_cast<const float4*>(ypart + (size_t)p * 4096 + n));
        }
      }
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        ss[gq] = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const uint2 u2 = rb[gq][k];
          const float4 f4 = rf[gq][k];
          float4 y = make_float4(u2f(u2.x << 16) + f4.x, u2f(u2.x & 0xFFFF0000u) + f4.y, u2f(u2.y << 16) + f4.z, u2f(u2.y & 0xFFFF0000u) + f4.w);
          const float4 w = w4s[k];
          v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;
          ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
                    v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
        }
      }
#else
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        ss[gq] = 0.f;
        const int p = __shfl_sync(0xffffffffu, pl, (q0 + gq) & 31);
        const bool live = q0 + gq < np;
        const int kp = p >= psplit ? KSXM : KS2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int n = (tid + 256 * k) * 4;
          float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
#ifndef MOE_E2_BK
#define MOE_E2_BK 4
#endif
          if (live && kp == 1 && k < MOE_E2_BK) y = ld_bf4(yh + (size_t)p * 4096 + n);
#pragma unroll
          for (int k2 = 0; k2 < NK2; ++k2)
            if (live && kp > 1 && k2 < kp && k < MOE_E2_BK) {
              const float4 u = __ldcg(reinterpret_cast<const float4*>(ypart + ((size_t)k2 * pmax + p) * 4096 + n));
              y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
            }
          const float4 w = w4s[k];
          v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;
          ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
                    v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
        }
      }
#endif
#pragma unroll
      for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
      if (lane == 0)
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
      consumer_sync();
#ifdef MOE_E2T
      if (tid == 0 && rnd < 8) E2UD(236000, t, rnd, rbuf[(rnd & 1) * 32 + 7]);
#endif
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        if (q0 + gq < np) {
          float tot = 0.f;
#pragma unroll
          for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
          const float gw = __shfl_sync(0xffffffffu, wq, (q0 + gq) & 31);
          const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
#pragma unroll
          for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
        }
      }
    }
#ifdef MOE_E2T
    if (tid == 0) E2UD(120000, t, 3, accv[0] + accv[15]);
#endif
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int n = (tid + 256 * k) * 4;
      const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
      const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
      *reinterpret_cast<uint2*>(out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
    }
#ifdef MOE_E2T
    if (tid == 0) E2U(120000, t, 4, gtimer());
#endif
    if (tid == 0) scal[12 + epar] = enxt;
    consumer_sync();
    ci = scal[12 + epar];
  }
}
#endif

// (SS, t3/SS/mk_ss.py) per-kernel neutral code-shape knobs: SS_K<bs> = the knob word of that scored kernel
#ifndef SS_K8
#define SS_K8 0
#endif
#ifndef SS_K16
#define SS_K16 0
#endif
#ifndef SS_K32
#define SS_K32 0
#endif
#ifndef SS_K128
#define SS_K128 0
#endif
#ifndef SS_K256
#define SS_K256 0
#endif
template <int RW, int NT, int KS2, int NS, int MW>
__host__ __device__ constexpr unsigned ss_kw() {
  return (RW == 4 && NT == 1 && KS2 == 1 && MW == 1) ? (unsigned)(SS_K8)
       : (RW == 4 && NT == 2 && KS2 == 1 && MW == 1) ? (unsigned)(SS_K16)
       : (RW == 8 && NT == 4 && KS2 == 1 && MW == 1) ? (unsigned)(SS_K32)
       : (RW == 8 && NT == 8 && KS2 == 1 && MW == 4) ? (unsigned)(SS_K128)
       : (RW == 8 && NT == 8 && KS2 == 1 && MW == 8) ? (unsigned)(SS_K256) : 0u;
}
#define SSB(i) (((SSK) >> (i)) & 1u)
#define SSM(i) if constexpr (SSB(i)) asm volatile("" ::: "memory");
template <int RW, int NT, int KS2, int NS, int MW>
__device__ __forceinline__ void moe_body(const Params& P) {
  constexpr unsigned SSK = ss_kw<RW, NT, KS2, NS, MW>();
  constexpr int KW = 8 / RW;
#ifndef MOE_GATHER_MIN0
#define MOE_GATHER_MIN0 4
#endif
#ifndef MOE_NO_WG4
#define MOE_WG4  // (judge lab, v147: wgmma for 3-4 token groups at bs128 +1.5%)
#endif
#ifdef MOE_WG4
  constexpr bool WG4 = true;   // wgmma for the 32-token config's 3-4 group tiles
#else
  constexpr bool WG4 = false;
#endif
#ifndef MOE_WARM_ALL
#define MOE_WARM_ALL 0
#endif
#ifndef MOE_NO_WARM
  // instruction-cache warm-up stage before the first item, where the gather leaves the consumers
  // idle long enough (bs 8-32 measured 2-2.6% slower with it)
  constexpr bool WARM = NT >= MOE_GATHER_MIN0 || MOE_WARM_ALL;
#else
  constexpr bool WARM = false;
#endif
#ifndef MOE_NO_DEPI
  // epilogue straight from the accumulators (no staging) for the 16-token-tile config (bs 17-32):
  // +0.7% there; the 32/64-token configs measured 1.4-4% slower with it
  constexpr bool DEPI = KW == 1 && NT <= 2;
#else
  constexpr bool DEPI = false;
#endif
  // Asynchronous epilogue (the 64-token config): the consumers stage an item's accumulators and
  // hand the slot to warps 10-11, which store the outputs, free the slot and post the signal while
  // the consumers go on to the next item.
#ifndef MOE_NO_WSC
#if defined(MOE_WPN_LWSC) && !defined(MOE_WSC_NT)
#define MOE_WSC_NT 4  // (MOE_WPN_LWSC: the 32-token config's combined blocks too)
#endif
#ifndef MOE_WSC_NT
#define MOE_WSC_NT 8
#endif
#if defined(MOE_WPN_MW1OFF)
  constexpr bool WSC = KW == 1 && NT >= MOE_WSC_NT && !(NT == 4 && MW == 1 && MOE_WSC_NT == 4 && !MOE_WPN_L3MV);  // (MW1OFF: bs17-32 keeps two copies)
#else
  constexpr bool WSC = KW == 1 && NT >= MOE_WSC_NT;  // (weights and scales of a stage in one copy)
#endif
#else
  constexpr bool WSC = false;
#endif
#ifndef MOE_NO_AEPI
#ifndef MOE_AEPI_NT
#define MOE_AEPI_NT 4  // (judge lab, v146: bs128 +0.5-0.8%)
#endif
#ifndef MOE_AEPI_KW2
#define MOE_AEPI_KW2 0
#endif
  constexpr bool AEPI = (KW == 1 || (KW == 2 && MOE_AEPI_KW2)) && NT >= MOE_AEPI_NT && !DEPI;
  constexpr bool ITK = AEPI && KW == 1 && NT == 8;  // (WP-IT: the (8,8,1) 64-token kernels)
#ifdef MOE_WPW_FSW
  constexpr bool FSWC = AEPI;  // (MOE_WPW_FSW: the asynchronous epilogue's short SwiGLU)
#endif
#else
  constexpr bool AEPI = false;
  constexpr bool ITK = false;
#endif
#ifndef MOE_GATHER_MIN
#define MOE_GATHER_MIN 4
#endif
#ifdef MOE_XW
  // MOE_XW (configs without gathered activations or the asynchronous epilogue): warp 10 issues a
  // gate/up stage's per-token activation rows, so the producer issues only weights and scales; the
  // producer hands it each slot through xq[slot] once the slot is free and its record written.
  constexpr bool XW = !AEPI && NT < MOE_GATHER_MIN && !(NT == 1 && KW == 4 && MW == 1);
#else
  constexpr bool XW = false;
#endif
  constexpr int RB = 32 * RW;
  constexpr int RGS = RB / 16;
  constexpr int KST = 256 * KW;
  constexpr int T = 8 * NT;
  constexpr int XP = KST * 2 + 16;
  constexpr int WB = RGS * 2048 * KW;
  // Tiles with at least WGMIN 8-token groups run on wgmma (needs every warp on the same k, KW = 1);
  // their activations are 128B-swizzled K-major; smaller tiles keep mma.sync and row-major rows.
#ifndef MOE_WGMIN4
#define MOE_WGMIN4 3
#endif
  constexpr int WGMIN = (KW == 1 && NT >= 8) ? MOE_WGMIN : ((KW == 1 && NT == 4 && WG4) ? MOE_WGMIN4 : 99);
  constexpr bool HASWG = WGMIN < 99;
#ifndef MOE_WGS_MW
#define MOE_WGS_MW 4  // (v941: the MOE_WGSM / MOE_WGSN paths only in the kernels with MW >= this: bs 65-512)
#endif
#ifdef MOE_WGSM
  constexpr bool WGSPL = HASWG && MW >= MOE_WGS_MW;
#else
  constexpr bool WGSPL = false;
#endif
#if defined(MOE_F16) || defined(MOE_F16T)
  // MOE_F16: the 64-token config's wgmma tiles on FP16 operands and FP16 accumulators (half the
  // accumulator registers the tensor cores read and write: decode and tensor work overlap better);
  // MOE_F16T the same instructions on the BF16 operands (timing only)
#ifdef MOE_F16_NT4
  constexpr bool F16V = HASWG && NT >= 4;  // (MOE_F16_NT4: the 32-token config's wgmma tiles too)
#else
  constexpr bool F16V = HASWG && NT >= 8;
#endif
#else
  constexpr bool F16V = false;
#endif
#ifdef MOE_WGP
  constexpr int WGPU = MOE_WGP;  // (MOE_WGP: stages per pipelined block of the FP16 wgmma tiles)
#else
  constexpr int WGPU = 1;
#endif
#ifdef MOE_F16
  constexpr bool F16R = F16V;  // (real FP16 operands: weights, activations, intermediate)
#else
  constexpr bool F16R = false;
#endif
#ifdef MOE_F16MS
  // (MOE_F16MS: the FP16 configs' mma.sync tiles (1-2 token groups) on FP16 operands and accumulators too:
  // every tile of the config takes the _POSH words, FP16 activations and an FP16 intermediate)
  constexpr bool F16MSV = F16R && KW == 1 && NT >= 4;
#else
  constexpr bool F16MSV = false;
#endif
#ifdef MOE_S6
#ifdef MOE_S6X
  constexpr bool S6 = KW == 2 || (KW == 1 && NT >= 4);  // (MOE_S6X: also the one-k-warp configs of bs 17-256, wgmma and WSC blocks included)
#elif defined(MOE_S6_WG)
  constexpr bool S6 = !(NT == 1 && KW == 4 && MW == 1) && !(KW == 1 && NT >= MOE_WSC_NT);  // (not the early start; WSC's blocks hold 8-bit scales)
#else
#ifdef MOE_S6_KW1
  constexpr bool S6 = WGMIN >= 99 && !(NT == 1 && KW == 4 && MW == 1);  // (not wgmma, not the early-start config)
#else
  constexpr bool S6 = KW == 2;  // (bs 8-16 config: H200 +1.3%; the one-k-warp bs 32 config -1.4%)
#endif
#endif
#else
  constexpr bool S6 = false;
#endif
  constexpr int SRG = S6 ? 192 : 256;  // scale bytes per row group (6-bit: a pair's lanes hold 12 bytes each)
  constexpr int SB = RGS * SRG * KW;
#ifdef MOE_ZPAD
  constexpr bool ZPV = KW == 1 && NT >= 4;  // (MOE_ZPAD: the one-k-warp configs; 1 KB of zeros past the ring)
#else
  constexpr bool ZPV = false;
#endif
  // mma.sync covers at most 4 token groups per call: larger tiles must take the wgmma path
  static_assert(!HASWG || (WGMIN >= 2 && WGMIN <= 5), "token groups 5..8 need wgmma");
#ifdef MOE_XB0  // (ablation with MOE_NO_X: stages without the activation bytes; staging in slot 0)
  constexpr int XB = 0;
#else
#if defined(MOE_HSPL) || defined(MOE_XB2)  // (MOE_XB2: the larger stages alone, an A/B of the layout)
  constexpr int XB = HASWG ? (T * XP > T * 512 ? T * XP : T * 512) : T * XP * (KW == 2 && RW == 4 && NT == 1 ? 2 : 1);  // (half items: two blocks)
#else
  constexpr int XB = HASWG ? (T * XP > T * 512 ? T * XP : T * 512) : T * XP;
#endif
#endif
  constexpr int STAGE = HASWG ? (WB + SB + XB + 1023) / 1024 * 1024 : (WB + SB + XB + 127) / 128 * 128;
  // (MOE_IT_XS) items of <= 16 tokens stage past the slot's first 16 activation rows
  constexpr bool ITX = ITK && MOE_IT_XSV && !MOE_XB0V && MW <= 8 && HASWG && WGMIN == 3;
  constexpr int ITXOFF = WB + SB + 16 * XP;
  static_assert(!ITX || (ITXOFF % 128 == 0 && ITXOFF + 16 * (RB + 4) * 4 <= STAGE), "MOE_IT_XS: the staging past row 16 must fit");
  static_assert(!IT2X || (IT2XOFF % 128 == 0 && IT2XOFF + 8 * (RB + 4) * 4 <= STAGE), "MOE_IT2_XS: the staging past row 8 must fit");
  constexpr int RED = (KW - 1) * RW * 1024 * NT;
  constexpr int NRB1 = 8192 / RB, NRB2 = 4096 / RB;
  constexpr int ST1 = 16 / KW;
  constexpr int ST2 = 16 / (KW * KS2);
  constexpr int MAXP = MW * 32 * 8;
  constexpr int MAXT = 32 + MAXP / T;
  constexpr int WP = RGS * 2048 / 4096 > 0 ? RGS * 2048 / 4096 : 1;  // 4 KB weight pieces per k chunk
  constexpr int WPB = RGS * 2048 / WP;
  static_assert(ST2 >= 1, "k split");
  // the last tiles' down items: split 4 ways in k when every warp shares the k range
#ifndef MOE_KSX1
#define MOE_KSX1 4
#endif
#ifdef MOE_WP32_NODEP
#define MOE_WP32_DEPN 0  // (MOE_WP32_NODEP, timing only: the down stages' chunk polls run, every count passes)
#else
#define MOE_WP32_DEPN (512 / RB)
#endif
#ifndef MOE_KSX8
#define MOE_KSX8 1  // (judge lab, v141 + WGMIN 3: no tail split +0.8% at bs256; 2 was best before the asynchronous epilogue)
#endif
  // (2 ways for the 64-token config: +1% at bs256 over 4; 4 elsewhere)
#ifndef MOE_KSX2
#define MOE_KSX2 MOE_KSX1
#endif
#ifndef MOE_KSXK2
#define MOE_KSXK2 0
#endif
  // k split of the last wave's down items: per config (MOE_KSX2: the 16-token config; MOE_KSXK2:
  // the two-k-warp configs, 0 = none beyond KS2)
#ifdef MOE_E2_KSXNT1
  // (v800 MOE_E2_KSXNT1 / NT2: the two-k-warp configs' k split per config, 8-token (bs 2-8) / 16-token (bs 9-16) tiles)
#ifndef MOE_E2_KSXNT2
#define MOE_E2_KSXNT2 0
#endif
  constexpr int KSXK2C = KW != 2 ? 0 : (NT == 1 ? MOE_E2_KSXNT1 : MOE_E2_KSXNT2);
  constexpr int KSX = KW == 1 ? (NT >= 8 ? MOE_KSX8 : (NT <= 2 ? MOE_KSX2 : MOE_KSX1)) : (KSXK2C > KS2 ? KSXK2C : KS2);
#else
  constexpr int KSX = KW == 1 ? (NT >= 8 ? MOE_KSX8 : (NT <= 2 ? MOE_KSX2 : MOE_KSX1)) : (MOE_KSXK2 > KS2 ? MOE_KSXK2 : KS2);
#endif
  constexpr int KSM = KSX > KS2 ? KSX : KS2;  // partial buffers
  // (v693 MOE_WZ_KSXR mask: which roles compile the k-split path -- 1 producer, 2 consumer stage count, 4 epilogue
  // warps, 8 combine, 16 GCP zeroing; the others use KS2. For code-presence bisection with no split items only.)
#ifndef MOE_WZ_KSXR
#define MOE_WZ_KSXR 31
#endif
#define MOE_KSXP (((MOE_WZ_KSXR) & 1) ? KSX : KS2)
#define MOE_KSXC (((MOE_WZ_KSXR) >> 1) & 1 ? KSX : KS2)
#define MOE_KSXE (((MOE_WZ_KSXR) >> 2) & 1 ? KSX : KS2)
#define MOE_KSXM (((MOE_WZ_KSXR) >> 3) & 1 ? KSX : KS2)
  // KW = 1 configs (many tiles): a token is combined once its own tiles are done; otherwise after
  // the whole queue (one counter)
  constexpr bool TILEDONE = KW <= 2;
#ifdef MOE_HSPL
  // MOE_HSPL f (bs 8-16 config only): when the last round of whole items is at most f of a wave,
  // the queue's last r down items each become two 64-row halves (4 k chunks per stage, the 8 warps
  // as 2 row warps x 4 k warps): full k, so each half leaves final y and its one 64-row
  // sum-of-squares slot and every token keeps the fast combine
  constexpr bool HSPLC = KW == 2 && RW == 4 && NT == 1;
#else
  constexpr bool HSPLC = false;
#endif
  // (bisection switches: the producer's, consumers' and completion counts' parts)
#ifdef MOE_HSPL_NOP
  constexpr bool HSPLP = false;
#else
  constexpr bool HSPLP = HSPLC;
#endif
#ifdef MOE_HSPL_NOQ
  constexpr bool HSPLQ = false;
#else
  constexpr bool HSPLQ = HSPLC;
#endif
#ifdef MOE_HSPL_NOW
  constexpr bool HSPLW = false;
#else
  constexpr bool HSPLW = HSPLC;
#endif
  // single-group tiles (small batches): full-k down items leave sums of squares for a fast combine
#ifndef MOE_NO_SSQ
#ifndef MOE_SSQ_NT
#define MOE_SSQ_NT 1
#endif
#ifdef MOE_SSQ_KW2
  // (v191: also the two-k-warp configs' 16-token tiles, (4, 2, 1): their direct epilogue is off, so they can)
  constexpr bool SSQ = (NT <= MOE_SSQ_NT || (KW == 2 && NT <= 2)) && KS2 == 1;
#else
  constexpr bool SSQ = NT <= MOE_SSQ_NT && KS2 == 1;  // (k-split down items leave partials: no sums of squares)
#endif
#else
  constexpr bool SSQ = false;
#endif

#ifdef MOE_WPS_WBLK
  constexpr bool WBLKC = KW == 2 && RW == 4 && MW == 1 && !HSPLC;
#else
  constexpr bool WBLKC = false;
#endif
#ifdef MOE_S5R
  // (MOE_S5R) the WBLK configs' stage blocks in global: [32 KB words | 2560 B 5-bit scales | 256 B item C registers],
  // the C registers copied at an item's first stage only; the shared-memory slot layout is unchanged
  // (v2401: also the bs 17-32 config (8, 4, 1, *, 1), whose scales come from s13c5 / s2c5: per (k chunk, 16 row groups)
  // [2560 B 5-bit | 512 B C registers ([rw][g][rg])], s13c6's strides; its wgmma, 2-group (WP-DS) and 1-group stages)
  // (macros, not constexpr locals: unused locals alone re-schedule the routing code of the configs that do not use them)
#ifdef MOE_S5R_NO8
#define S5P8 false
#else
#define S5P8 (S6 && MOE_S5RV && KW == 1 && RW == 8 && NT == 4 && MW == 1 && !WSC && !F16R && !HSPLC)
#endif
#ifdef MOE_S5R_NO16
#define S5P4 (WBLKC && NT == 1)  // (MOE_S5R_NO16: the bs 9-16 kernel keeps S6O)
#else
#define S5P4 (WBLKC)
#endif
#define S5P (S6 && MOE_S5RV && (S5P4 || S5P8))      // (producer: 5-bit blocks)
#define S5C (S5P && !MOE_S5RBV)                     // (consumers: the 5-bit decode)
#define SB5 (S5P ? SB - SB / 6 : SB)                // (scale bytes copied per stage)
#define S5CR (S5P ? (S5P4 ? 256 : 512) : 0)         // (C register bytes at an item's first stage)
#define WBS5 (WB + SB5 + S5CR)                      // (a WBLK block's stride in global)
  static_assert(!S5P || (SB == 3072 && RGS == 2 * RW && RW * KW == 8), "MOE_S5R: the (4, *, 1) WBLK and (8, 4, 1) configs");
#endif
#ifdef MOE_WPS_SEPI
#ifndef MOE_WPS_SEPI_MASK
#define MOE_WPS_SEPI_MASK 3
#endif
  constexpr bool SEPIC = KW == 2 && RW == 4 && NT <= 2 && MW == 1 && !HSPLC && !AEPI && SSQ && !MOE_XB0V && ((MOE_WPS_SEPI_MASK >> (NT - 1)) & 1);
#else
  constexpr bool SEPIC = false;
#endif
#ifdef MOE_WPN_NBAR
  // (MOE_WPN_NBAR) slot releases on named barriers: the asynchronous-epilogue one-k-warp configs only
#ifdef MOE_WPN_NBC8
#undef NBC
#define NBC (AEPI && KW == 1 && !XW && !SEPIC && !DEPI && !MOE_XB0V && NS <= 4 && NT >= 8)
#elif defined(MOE_WPN_MW1OFF)
#undef NBC
#define NBC (AEPI && KW == 1 && !XW && !SEPIC && !DEPI && !MOE_XB0V && NS <= 4 && !(NT == 4 && MW == 1))
#else
#undef NBC
#define NBC (AEPI && KW == 1 && !XW && !SEPIC && !DEPI && !MOE_XB0V && NS <= 4)
#endif
#else
#undef NBC
#define NBC (false)
#endif
#ifdef MOE_WPN_LEAN
#ifdef MOE_WPN_NBC8
#undef LEANC
#define LEANC (AEPI && KW == 1 && NT >= 8 && !XW && !HSPLP && !MOE_XB0V) // (MOE_WPN_LEAN, with NBC8: the 64-token config only)
#elif defined(MOE_WPN_MW1OFF)
#undef LEANC
#define LEANC (AEPI && KW == 1 && NT >= MOE_GATHER_MIN && !XW && !HSPLP && !MOE_XB0V && !(NT == 4 && MW == 1 && !MOE_WPN_L3MV))
#else
#undef LEANC
#define LEANC (AEPI && KW == 1 && NT >= MOE_GATHER_MIN && !XW && !HSPLP && !MOE_XB0V) // (MOE_WPN_LEAN)
#endif
#else
#undef LEANC
#define LEANC (false)
#endif
#ifdef MOE_WPN_LEAN3
#undef LEAN3C
#define LEAN3C (LEANC && WSC && (NBC || (MOE_WPN_L3MV && NT == 4 && MW == 1))) // (MOE_WPN_LEAN3: needs NBAR and the combined blocks)
#ifndef MOE_L2_CLMW
#define MOE_L2_CLMW 4
#endif
#ifndef MOE_L2_CLMIN
#define MOE_L2_CLMIN 8
#endif
#ifdef MOE_L2_CLD
#undef MOE_L2_CLDV
#define MOE_L2_CLDV (KW == 1 && NT >= 4 && MW >= MOE_L2_CLMW && LEAN3C && !MOE_PNEXT && MOE_PD == 0)  // (WP-L2: late claim)
#else
#undef MOE_L2_CLDV
#define MOE_L2_CLDV false
#endif
#else
#undef LEAN3C
#define LEAN3C (false)
#endif
  // (MOE_WPS_SEPI buffers: NT 1, two past the ring and NW1S, rows of RB + 4 floats, record after the staging;
  // NT 2, one in the gap before the ring, rows of RB floats, record 256 bytes below the gap)
  constexpr int SEPN = NT == 1 ? 2 : 1;
  constexpr int SEPSP = NT == 1 ? RB + 4 : RB;
  constexpr int SEPB = NT == 1 ? (KW * T * (RB + 4) * 4 + 48 + 127) / 128 * 128 : 0;
  constexpr int SEPR = NT == 1 ? KW * T * (RB + 4) * 4 : -256;
  constexpr int NSIG = 4;
  extern __shared__ __align__(128) unsigned char smem[];
#ifndef MOE_NEWHDR
  // (the ring's barriers and stage records first: bs 8-16 measured 1-2% faster with this layout
  // than with them at the end of the header, v83 against v85-v103)
  // (5 stages: the barriers stay at 0 and the records after them move up; 4 or fewer: v83's layout)
  static_assert(NS <= 5, "the header holds at most 5 ring stages");
  static_assert(NS <= 4 || !AEPI, "5 ring stages: no asynchronous-epilogue queue in the header");
  constexpr bool H5 = NS == 5;
  u64* bars = reinterpret_cast<u64*>(smem);                     // full[NS], empty[NS]
  u64* epi = reinterpret_cast<u64*>(smem + (H5 ? 80 : 64));     // [NSIG] item outputs stored
  u64* sfree = reinterpret_cast<u64*>(smem + (H5 ? 112 : 96));  // [NSIG] signal slot free
  StageInfo* info = reinterpret_cast<StageInfo*>(smem + (H5 ? 144 : 128));  // [NS]
  int2* sinfo = reinterpret_cast<int2*>(smem + (H5 ? 384 : 320));           // [NSIG] (phase, tile)
  int* scal = reinterpret_cast<int*>(smem + (H5 ? 416 : 352));  // [16] ntiles, n1, total, P
  int* ftile = reinterpret_cast<int*>(smem + (H5 ? 480 : 416)); // [32] first tile of each expert
  int* off = reinterpret_cast<int*>(smem + (H5 ? 608 : 544));   // [32]
  u64* rdy = reinterpret_cast<u64*>(smem + (H5 ? 736 : 672));   // pair list (and gather) done
  u64* rtd = reinterpret_cast<u64*>(smem + (H5 ? 744 : 688));   // routing tables (tiles, scal) done
  u64* plr = reinterpret_cast<u64*>(smem + (H5 ? 760 : 752));   // pair list done (MOE_GOFF: for the gathering warps 9-11)
  u64* eis = reinterpret_cast<u64*>(smem + (H5 ? 752 : 696));   // early start: the first stages issued
  float* gsm = reinterpret_cast<float*>(smem + 768);            // [64] gate/up then down global scales x 2^8
#else
  static_assert(NS <= 5, "the header holds at most 5 ring stages");
  u64* epi = reinterpret_cast<u64*>(smem);                      // [NSIG] item outputs stored
  u64* sfree = reinterpret_cast<u64*>(smem + 32);               // [NSIG] signal slot free
  int2* sinfo = reinterpret_cast<int2*>(smem + 64);             // [NSIG] (phase, tile)
  u64* rdy = reinterpret_cast<u64*>(smem + 96);                 // pair list (and gather) done
  u64* rtd = reinterpret_cast<u64*>(smem + 104);                // routing tables (tiles, scal) done
  u64* eis = reinterpret_cast<u64*>(smem + 112);                // early start: the first stages issued
  u64* plr = reinterpret_cast<u64*>(smem + 120);                // pair list done (MOE_GOFF)
  int* scal = reinterpret_cast<int*>(smem + 128);               // [16] ntiles, n1, total, P
  int* ftile = reinterpret_cast<int*>(smem + 192);              // [32] first tile of each expert
  int* off = reinterpret_cast<int*>(smem + 320);                // [32]
  float* gsm = reinterpret_cast<float*>(smem + 448);            // [64] gate/up then down global scales x 2^8
  u64* bars = reinterpret_cast<u64*>(smem + 704);               // full[NS], empty[NS]
  StageInfo* info = reinterpret_cast<StageInfo*>(smem + 704 + 16 * NS);  // [NS]
#endif
#ifndef MOE_NEWHDR
  u64* aq_full = reinterpret_cast<u64*>(smem + 704);            // [NS] staged item ready for the epilogue warps
  int* aq_slot = reinterpret_cast<int*>(smem + 736);            // [NS] its ring slot (-1: the end)
#else
  u64* aq_full = reinterpret_cast<u64*>(smem + 960);
  int* aq_slot = reinterpret_cast<int*>(smem + 992);
#endif
  u64* xq = aq_full;                                            // [NS] (MOE_XW) slot handed to warp 10
  u32* bm = reinterpret_cast<u32*>(smem + 1024);                // [32][MW] token bitmaps per expert
  int* wpre = reinterpret_cast<int*>(bm + 32 * MW);             // [32][MW] exclusive popcount prefix
  int4* tiles = reinterpret_cast<int4*>(wpre + 32 * MW);        // [MAXT] (expert, first pair, tokens, -)
  u16* pair_tok = reinterpret_cast<u16*>(tiles + MAXT);         // [MAXP]
  signed char* lid = reinterpret_cast<signed char*>(pair_tok + MAXP);  // [MAXP] local expert of (t, slot)
  constexpr int ROUTE_BYTES = (32 * MW * 8 + MAXT * 16 + MAXP * 3 + 127) / 128 * 128;
  // (and the ring past an 8 KB gap in the two-k-warp configs: v83's layout exactly)
#ifndef MOE_NO_REDPAD
  constexpr int RPAD = (KW - 1) * RW * 1024 * NT;
#else
  constexpr int RPAD = 0;
#endif
  unsigned char* stages = smem + (1024 + ROUTE_BYTES + (2 * RPAD + 127) / 128 * 128 + 1023) / 1024 * 1024;

#ifdef MOE_WREMAP
  // v302 MOE_WREMAP: logical warps 8-11 (producer, signaler, epilogue warps) on physical warps 0-3 and the consumers on
  // physical warps 4-11 (still whole warpgroups), so each scheduler's helper warp is its lowest (oldest) warp: an A/B
  // of whether the starved producer gets issue priority over the two consumer warps it shares SMSP0 with
  const int tid = (int)((threadIdx.x + 256u) % 384u), lane = tid & 31, warp = tid >> 5;
#else
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
#endif
  const int M = P.M;
#if defined(MOE_HELP_PSW) || defined(MOE_HELP_ED) || defined(MOE_HELP_P2) || defined(MOE_HELP_EL)
  // (WP-HELP) switches of the (8,8,1) MW 4 / 8 kernels (MOE_HELP_KM); macros: an unused constexpr flips moe_4_2_1_4_1 on line A
#ifndef MOE_HELP_KM
#define MOE_HELP_KM 3
#endif
#define HKMV (RW == 8 && NT == 8 && ((MW == 4 && ((MOE_HELP_KM) & 1)) || (MW == 8 && ((MOE_HELP_KM) & 2))))
#endif
#ifdef MOE_HELP_PSW
  // (MOE_HELP_PSW) the producer role on warp 9 (SMSP1), the signaler role on warp 8 (SMSP0); the GCP gather by warps 8, 10, 11
#define HPSW HKMV
#endif
#ifdef MOE_HELP_P2
#define HP2V HKMV
#ifdef MOE_HELP_P2S
#define HP2CV false
#else
#define HP2CV HKMV
#endif
#endif
  if (tid == 0) MOE_TR(0, 0, 0);
  if (tid == 0) FTS(0);
  if (tid == 0) E2C(0);
#if defined(MOE_WCC) && MOE_WCC == 2
  // (WP-COLD MOE_WCC 2: the two constant lines loaded at entry by tid 352, consumed after the warpgroup's setmaxnreg.dec)
  u32 wcc0 = 0, wcc1 = 0;
  if (tid == 352) { asm volatile("ld.const.u32 %0, [c_shl];" : "=r"(wcc0)); asm volatile("ld.const.u32 %0, [c_s6oc];" : "=r"(wcc1)); }
#endif
#ifdef MOE_CLK
  u32* clkb = reinterpret_cast<u32*>(P.ctr) + 40000 + blockIdx.x * 32;
  int clk_n = 0;
  if (tid == 0) { clkb[0] = gtimer(); clkb[1] = (u32)clock64(); }
#endif
  unsigned char* zbase = stages + NS * STAGE;  // (MOE_ZPAD: 1 KB of zeros)
  if constexpr (ZPV) { if (tid < 64) reinterpret_cast<uint4*>(zbase)[tid] = make_uint4(0u, 0u, 0u, 0u); }
#ifdef MOE_XPF
  // This CTA's share of the activation rows, prefetched into L2 at once: the gather (or the
  // producer's row copies) then reads L2 instead of cold HBM.
  if (tid == 0) {
    const int r0 = (int)((long long)M * blockIdx.x / gridDim.x), r1 = (int)((long long)M * (blockIdx.x + 1) / gridDim.x);
    if (r1 > r0) prefetch_l2(P.x + (size_t)r0 * 4096, (u32)(r1 - r0) * 8192);
  }
#endif
#ifdef MOE_PROBE  // first-time stamps (globaltimer): start, pair list, first weights issued, first data, last epilogue, end
#define PRB(k) do { reinterpret_cast<u32*>(P.ctr)[20000 + blockIdx.x * 16 + (k)] = (u32)gtimer(); } while (0)
  if (tid == 0) PRB(0);
#else
#define PRB(k) do {} while (0)
#endif
#ifdef MOE_TIMING
  u32* tdbg = reinterpret_cast<u32*>(P.ctr) + 12288 + blockIdx.x * 16;
  if (tid == 0) { tdbg[0] = gtimer(); for (int k = 0; k < 8; ++k) tdbg[4 + k] = 0; tdbg[11] = ctimer(); }
#endif

  // ------------------------------ routing (every CTA) ------------------------------
#ifdef MOE_NO_ROUTE
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) { mbar_init(smem_addr(&bars[s]), 1); mbar_init(smem_addr(&bars[NS + s]), 8); }
    scal[0] = 0; scal[1] = 0; scal[2] = 0; scal[3] = 0; scal[4] = 0; scal[5] = 0;
  }
  __syncthreads();
  if (M > 0) goto route_done;
#endif
#ifdef MOE_EARLY_ALL
#ifdef MOE_EARLY_NT2
  constexpr bool EARLY = (NT == 1 || (NT == 2 && KW == 2)) && MW == 1;  // (v198: also the 16-token bs 9-16 config)
#else
  constexpr bool EARLY = NT == 1 && MW == 1;
#endif
#else
  constexpr bool EARLY = NT == 1 && KW == 4 && MW == 1;
#endif
  // MOE_PAR: two counter sets, the call's set chosen by a parity word. Every CTA zeroes a slice of
  // the other set (the previous call's, done) at start, and the last CTA to start flips the parity
  // for the next call; no CTA waits on an arrival or resets anything at the end.
#ifdef MOE_PAR
#ifdef MOE_EARLY_PAR
  constexpr bool PARV = true;  // (v195: also with the early start: the producer and signaler take the set after rtd)
#else
  constexpr bool PARV = !EARLY;
#endif
#else
  constexpr bool PARV = false;
#endif
#ifndef MOE_PAR_OFF
#define MOE_PAR_OFF 65536  // (trace builds move it past the trace words: 262144)
#endif
  constexpr int PAR_OFF = MOE_PAR_OFF, PAR_WORD = MOE_PAR_OFF + 16384;
  int par_r = 0;
#ifdef MOE_FT_PAR
  int ft_paro = 0;  // (WP-FAST MOE_FT_PARDM) this CTA's start count, from the routing's atomic
#endif
  if (PARV && tid == 0) par_r = __ldcg(P.ctr + PAR_WORD);
#ifdef MOE_E2_KRS
#define MOE_E2_KRSV (SEPIC && KSX > KS2 && PARV)
#ifdef MOE_E2_KRS_NOR
#define MOE_E2_KRS_NORV true
#else
#define MOE_E2_KRS_NORV false
#endif
#ifdef MOE_E2_KRS_NOE
#define MOE_E2_KRS_NOEV true
#else
#define MOE_E2_KRS_NOEV false
#endif
  int ypar_r = 0;
#ifndef MOE_E2_KRS_NOR
  if (MOE_E2_KRSV && tid == 0) ypar_r = __ldcg(P.ctr + PAR_WORD + 1);  // (v891: the (4,1,1) kernel's own buffer parity)
#endif
#else
#define MOE_E2_KRSV false
#endif
  int* CB = P.ctr;  // this call's counters
#ifdef MOE_HOIST
  // The routing ids (this thread's first token) and the global scales are loaded before the
  // barriers below, so the two cold HBM round trips overlap; the scales reach shared memory after
  // the bitmaps (first read in an epilogue, microseconds later).
  int4 hv0 = make_int4(0, 0, 0, 0), hv1 = hv0;
  {
#ifdef MOE_FT_EIDS
    // (WP-FAST MOE_FT_EIDS) the early-start producer's own tokens (lane < M) too
    const int t = (FT_EIDSV && warp == 8) ? lane : warp * 32 + lane;
    if (t < M && (warp < 8 || !EARLY || (FT_EIDSV && warp == 8))) { hv0 = reinterpret_cast<const int4*>(P.ids)[t * 2]; hv1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1]; }
#else
    const int t = (SUEPV && warp == 8) ? lane : warp * 32 + lane;
    if (t < M && (warp < 8 || !EARLY || (SUEPV && warp == 8))) { hv0 = reinterpret_cast<const int4*>(P.ids)[t * 2]; hv1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1]; }
#endif
  }
#ifdef MOE_FT_GSD
  // (WP-FAST MOE_FT_GSD) the raw scale here, its x 256 at the store after the bitmaps (nothing waits for the load before)
  const float hgs = tid < 64 ? (tid < 32 ? P.gs13[tid] : P.gs2[tid - 32]) * (FT_GSDV ? 1.f : 256.f) : 0.f;
#else
  const float hgs = tid < 64 ? (tid < 32 ? P.gs13[tid] : P.gs2[tid - 32]) * 256.f : 0.f;
#endif
#endif
  for (int i = tid; i < 32 * MW; i += blockDim.x) bm[i] = 0u;
#ifndef MOE_HOIST
  if (tid < 64) gsm[tid] = tid < 32 ? P.gs13[tid] * 256.f : P.gs2[tid - 32] * 256.f;
#endif
#ifdef MOE_RT_INIT
  if (tid == ((KW == 1 || FT_INITV || SUEPV) ? 352 : 0)) {  // (v969: warp 11, no global loads in flight before the init fence; WP-FAST MOE_FT_INIT: also KW 2)
#else
  if (tid == 0) {
#endif
    for (int s = 0; s < NS; ++s) {
      mbar_init(smem_addr(&bars[s]), 1);
      mbar_init(smem_addr(&bars[NS + s]), 8);
    }
#ifdef MOE_HELP_P2
    if constexpr (HP2V) {
      mbar_init(smem_addr(smem + 48), 1);  // (MOE_HELP_P2: the sub-loop hand-off; no signaler, epi / sfree unused)
    } else
#endif
    for (int s = 0; s < NSIG; ++s) {
      mbar_init(smem_addr(&epi[s]), 8);
      mbar_init(smem_addr(&sfree[s]), 1);
    }
    if constexpr (AEPI)
      for (int s = 0; s < NS; ++s) mbar_init(smem_addr(&aq_full[s]), 8);
    if constexpr (W0CSK) {
      static_assert(!W0CSK || (ST1 % NS == W0CSR && (16 / (KW * KS2)) % NS == W0CSR && (16 / (KW * KSX)) % NS == W0CSR && !HSPLC),
                    "MOE_W0_CS: every item's stage count must be the same mod NS");
      for (int s = 0; s < NS; ++s) aq_slot[s] = W0CSV(s, 0);  // (MOE_W0_CS: queue entry s's last slot, no warm-up)
    }
#ifdef MOE_WPA_TMP
    if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V) mbar_init(smem_addr(stages + NS * STAGE + (ZPV ? 1024 : 0) + MOE_WPA_BUFB - 16), 1);
#ifdef MOE_WPA_TMG2
    if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V && MOE_TMGV) mbar_init(smem_addr(stages + NS * STAGE + (ZPV ? 1024 : 0) + MOE_WPA_BUFB - 8), 1);
#endif
#endif
    if constexpr (SEPIC) {  // (MOE_WPS_SEPI: buffer b staged [b] (8 warps), read [2 + b] (2 epilogue warps))
      mbar_init(smem_addr(&aq_full[0]), 8); mbar_init(smem_addr(&aq_full[1]), 8);
      mbar_init(smem_addr(&aq_full[2]), 2); mbar_init(smem_addr(&aq_full[3]), 2);
    }
    if constexpr (XW)
      for (int s = 0; s < NS; ++s) mbar_init(smem_addr(&xq[s]), 1);
    mbar_init(smem_addr(rdy), 1);
    mbar_init(smem_addr(rtd), 1);
    mbar_init(smem_addr(eis), 1);
    mbar_init(smem_addr(plr), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  if (tid == 0) FTS(1);
#ifdef SU_EP
  if constexpr (SUEPV && !SUEPPV) {
#if defined(SU_EPF) && SU_EPF == 1
    if (warp == 8) {
#ifdef MOE_S5R
      su_epf<NRB1, ST1, STAGE, WB + (S5P ? SB5 + S5CR : SB), WB + (S5P ? SB5 : SB), S5P ? WBS5 : WB + SB, WB + SB, XP, KST * 2, KW * 256,
             ((NS < ST1 ? NS : ST1) < (SU_EPN) ? (NS < ST1 ? NS : ST1) : (SU_EPN))>
#else
      su_epf<NRB1, ST1, STAGE, WB + SB, WB + SB, WB + SB, WB + SB, XP, KST * 2, KW * 256,
             ((NS < ST1 ? NS : ST1) < (SU_EPN) ? (NS < ST1 ? NS : ST1) : (SU_EPN))>
#endif
          (hv0, hv1, M, P.local_start, (int)blockIdx.x, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
           smem_addr(eis), reinterpret_cast<const unsigned char*>(P.wb13), P.x
#ifdef MOE_FT_TS
           , reinterpret_cast<u32*>(P.ctr) + 50000 + blockIdx.x * 64
#endif
           );
    }
    if constexpr (false) {  // (the inline form below, unused with SU_EPF 1)
#else
    if (warp == 8) {
#endif
      // (SU_EP) this warp's first item from its own token ids (hoisted at entry): the per-expert counts, index-order
      // tiles and offsets of the routing, as the old early path; its first stages go out before any routing code runs
      // (T >= M in these configs: every expert has at most one tile, so the first item needs no per-expert scan: the
      // tile-th active expert in index order, its token bitmap, the pairs of the experts before it)
      static_assert(!SUEPV || (RW == 4 && (NT == 1 || NT == 2)), "SU_EP: the bs 2-8 / 9-16 configs (M <= T)");
      u32 em = 0;
      if (lane < M) {
        const int ev[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int e = ev[j] - P.local_start;
          em |= (unsigned)e < 32u ? 1u << e : 0u;
        }
      }
      const u32 act = __reduce_or_sync(0xffffffffu, em);  // the active local experts = the tiles, in index order
      if (lane == 0) FTS(25);
      const int sitem = (int)blockIdx.x;
      if (sitem < NRB1 * __popc(act)) {
        const int tile = sitem / NRB1, rb = sitem - tile * NRB1;
        const u32 own = __ballot_sync(0xffffffffu, ((act >> lane) & 1u) && __popc(act & ((1u << lane) - 1u)) == tile);
        const int e = __ffs(own) - 1;
        const u32 bme = __ballot_sync(0xffffffffu, (em >> e) & 1u);  // (lane t = token t; em = 0 past M)
        const int n = __popc(bme);
        const int p0 = (int)__reduce_add_sync(0xffffffffu, (u32)__popc(em & ((1u << e) - 1u)));  // pairs before expert e
        const int r = ((bme >> lane) & 1u) ? __popc(bme & ((1u << lane) - 1u)) : -1;
        if (lane == 0) FTS(26);
        const u64 spol_w = policy_evict_first();
        const u64 spol_x = policy_evict_last();
        const u32 sstage0 = smem_addr(stages), sbars0 = smem_addr(bars);
        constexpr int SUE = (NS < ST1 ? NS : ST1) < (SU_EPN) ? (NS < ST1 ? NS : ST1) : (SU_EPN);
#if defined(SU_EPU) && SU_EPU == 1
#pragma unroll 1
#endif
        for (int st = 0; st < SUE; ++st) {
          const u32 full = sbars0 + st * 8;
          if (lane == 0) {
            int4* fi = reinterpret_cast<int4*>(&info[st]);
            fi[0] = make_int4(sitem, 1, tile, rb);
            fi[1] = make_int4(0, st, st == ST1 - 1, n);
            fi[2] = make_int4(p0, e, 0, 0);
#ifdef MOE_S5R
            mbar_arrive_tx(full, WB + (S5P ? SB5 + (st == 0 ? S5CR : 0) : SB) + n * KST * 2);
            if constexpr (S5P) bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * WBS5, WB + SB5 + (st == 0 ? S5CR : 0), full, spol_w);
            else bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
#else
            mbar_arrive_tx(full, WB + SB + n * KST * 2);
            bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
#endif
          }
          __syncwarp();
          if (r >= 0)
            bulk_g2s(sstage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, spol_x);
#ifdef MOE_FT_TS
          __syncwarp();
          if (lane == 0 && st < 2) FTS(27 + st);
#endif
        }
      }
      __syncwarp();
      if (lane == 0) { mbar_arrive(smem_addr(eis)); FTS(29); }
    }
  }
#endif
#ifdef MOE_FT_CDL
  if (FT_CDLV && warp < 8) { const u32 t0 = gtimer(); while ((int)(gtimer() - t0) < FT_CDLN) {} }  // (WP-FAST MOE_FT_CDL)
#endif
#if defined(MOE_WP32_FST) && defined(SU_F32)
  // (SU_F32) warp 8 issues the fast-start stages [0, SU_F32N) from its own ids right after the init barrier
  if constexpr (NT >= MOE_GATHER_MIN && KW == 1 && NT == 4 && MW == 1 && !NBC && !EARLY) {
    if (warp == 8)
      wp32_fst(reinterpret_cast<const u32*>(P.ids), P.w13, P.s13, P.x, M, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
               (int)blockIdx.x, NRB1, (SU_F32N) < NS ? (SU_F32N) : NS, STAGE, WB, SB, SRG, RGS, XP, HASWG ? 8 * (WGMIN - 1) : 32, 2 | (P.local_start << 8)
#ifdef MOE_WP32_TR
               , P.ctr + 32768 + blockIdx.x * 512 + 470
#endif
#ifdef MOE_FT_TS
               , reinterpret_cast<u32*>(P.ctr) + 50000 + blockIdx.x * 64
#endif
#ifdef MOE_S5R
               , S5P ? S5CR : 0
#endif
               );
  }
#endif
#if defined(MOE_WP32_FST) && defined(MOE_WP32_FDRY)
  // (v836 MOE_WP32_FDRY) warp 8 (no routing tokens at MW 1) runs the fast-start call dry while the ids load
  if constexpr (NT >= MOE_GATHER_MIN && KW == 1 && NT == 4 && MW == 1 && !NBC && !EARLY) {
    if (warp == 8)
      wp32_fst(bm, P.w13, P.s13, P.x, M, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
               (int)blockIdx.x, NRB1, NS, STAGE, WB, SB, SRG, RGS, XP, HASWG ? 8 * (WGMIN - 1) : 32, 1
#ifdef MOE_WP32_TR
               , P.ctr + 32768 + blockIdx.x * 512 + 470
#endif
#ifdef MOE_FT_TS
               , reinterpret_cast<u32*>(P.ctr) + 50000 + blockIdx.x * 64
#endif
#ifdef MOE_S5R
               , S5P ? S5CR : 0
#endif
               );
  }
#endif
  // With the early start (bs 1 config), routing runs on warps 0-7 (named barriers) and the
  // producer warpgroup does not wait for it; otherwise every warp takes part.
  // (not at bs 8-16: with this header layout their early start measured 1.3-1.5% slower)
  if (warp < 8 || !EARLY) {
  // Token bitmaps per expert without atomics: a warp takes 32 tokens (one bitmap word), each lane
  // its token's local-expert mask, and 32 ballots give the word of every expert.
  for (int t0 = warp * 32; t0 < MW * 32; t0 += (EARLY ? 8 : 12) * 32) {
    const int t = t0 + lane;
    u32 em = 0;
    if (t < M) {
#ifdef MOE_HOIST
      int4 v0 = hv0, v1 = hv1;
      if (t0 != warp * 32) { v0 = reinterpret_cast<const int4*>(P.ids)[t * 2]; v1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1]; }
#else
      const int4 v0 = reinterpret_cast<const int4*>(P.ids)[t * 2], v1 = reinterpret_cast<const int4*>(P.ids)[t * 2 + 1];
#endif
      const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        const int e = ev[j] - P.local_start;
        const bool loc = (unsigned)e < 32u;
        lid[t * 8 + j] = loc ? (signed char)e : (signed char)-1;
        em |= loc ? 1u << e : 0u;
      }
    }
    u32 mine = 0;
    if constexpr (true) {
      u32 x = em;
#pragma unroll
      for (int j = 16; j > 0; j >>= 1) {
        const u32 m = j == 16 ? 0x0000ffffu : (j == 8 ? 0x00ff00ffu : (j == 4 ? 0x0f0f0f0fu : (j == 2 ? 0x33333333u : 0x55555555u)));
        const u32 y = __shfl_xor_sync(0xffffffffu, x, j);
        x = (lane & j) ? ((x & ~m) | ((y >> j) & m)) : ((x & m) | ((y & m) << j));
      }
      mine = x;
    } else {
#pragma unroll
      for (int e = 0; e < 32; ++e) {
        const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
        if (lane == e) mine = b;
      }
    }
    bm[lane * MW + (t0 >> 5)] = mine;
  }
#ifdef MOE_HOIST
#ifdef MOE_FT_GSD
  if (tid < 64) gsm[tid] = FT_GSDV ? hgs * 256.f : hgs;
#else
  if (tid < 64) gsm[tid] = hgs;
#endif
#endif
  if (PARV && tid == 0) scal[14] = par_r;
#ifdef MOE_E2_KRS
  if (MOE_E2_KRSV && tid == 0) scal[11] = ypar_r;
#endif
  if constexpr (EARLY) consumer_sync(); else __syncthreads();
  if (tid == 0) FTS(2);
  if constexpr (PARV) {
    const int par = scal[14];
    CB = P.ctr + par * PAR_OFF;
    int* OB = P.ctr + (1 - par) * PAR_OFF;
    // (with the early start only warps 0-7 are here)
    for (int i = blockIdx.x * (EARLY ? 256 : (int)blockDim.x) + tid; i < 8192 + 256; i += (int)gridDim.x * (EARLY ? 256 : (int)blockDim.x)) OB[i] = 0;
    if (!FT_PARV && (EARLY ? tid == 32 : (warp == 9 && lane == 0))) {  // (the signaler, idle until the first item ends; warp 1 with the early start)
      if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - par);
      FTS(34);
    }
#ifdef MOE_FT_PAR
    if (FT_PARDV && warp == 9 && lane == 0) ft_paro = atomicAdd(CB + 6, 1);  // (MOE_FT_PARDM: consumed by the signaler)
#endif
#ifdef MOE_E2_KRS
    if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV) {  // (v891: the last CTA to start flips the (4,1,1) buffer parity)
      if (!FT_PARV && (EARLY ? tid == 33 : (warp == 9 && lane == 1))) {
        if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]);
      }
    }
#endif
  }
  if (tid == 0) MOE_TR(0, 10, 0);
  if (tid == 0) FTS(33);
#ifdef MOE_WP32_FST
#define MOE_FSTV (NT >= MOE_GATHER_MIN && KW == 1 && NT == 4 && MW == 1 && !NBC && !EARLY)
#ifdef MOE_WP32_FSTD
#define MOE_FSTDV true
#else
#define MOE_FSTDV false
#endif
  if constexpr (MOE_FSTV && !MOE_FSTDV) {
    static_assert(!MOE_FSTV || (KST == 256 && sizeof(StageInfo) == 48 && ST1 > NS), "wp32_fst: one-k-warp stages, 48-byte records");
    if (warp == 8) {
      asm volatile("bar.arrive 2, 384;" ::: "memory");  // (v832: the tables barrier, without waiting for it)
      if (lane == 0) MOE_TR(1, 40, 0);
#ifdef SU_F32
      if ((SU_F32N) < NS)
#else
      if (lane == 0) FTS(25);
#endif
      wp32_fst(bm, P.w13, P.s13, P.x, M, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
               (int)blockIdx.x, NRB1, NS, STAGE, WB, SB, SRG, RGS, XP, HASWG ? 8 * (WGMIN - 1) : 32,
#ifdef SU_F32
               ((SU_F32N) < NS ? (SU_F32N) : 0) << 4
#else
               0
#endif
#ifdef MOE_WP32_TR
               , P.ctr + 32768 + blockIdx.x * 512 + 456
#endif
#ifdef MOE_FT_TS
               , reinterpret_cast<u32*>(P.ctr) + 50000 + blockIdx.x * 64
#endif
#ifdef MOE_S5R
               , S5P ? S5CR : 0
#endif
               );
      if (lane == 0) MOE_TR(1, 41, 0);
      if (lane == 0) FTS(29);
    }
  }
#endif
#ifdef MOE_TIMING
  if (tid == 0) reinterpret_cast<u32*>(P.ctr)[14420 + blockIdx.x * 4 + 2] = gtimer();
#endif
  if (warp == 0) {
    int c = 0;
    for (int w = 0; w < MW; ++w) {
      wpre[lane * MW + w] = c;
      c += __popc(bm[lane * MW + w]);
    }
    const int nt = (c + T - 1) / T;
    // Largest experts first (load balance), except with single-group tiles, where every tile is
    // about the same size and index order saves the ranking's latency at startup.
    int rank = lane;
#ifndef MOE_NOSORT
    if constexpr (NT > 1 && !EARLY) {  // (the early start's producer derives its first item from index-order tiles)
#if defined(MOE_RT_FR) && !defined(MOE_RANK_ASC)
      {  // (v969) rank = #lanes with a larger count, or an equal count and a lower index: bit-serial ballots
        u32 gtm = 0u, eqm = 0xffffffffu;
#pragma unroll
        for (int b = 9; b >= 0; --b) {  // (counts <= 512)
          const bool one = (c >> b) & 1;
          const u32 B = __ballot_sync(0xffffffffu, one);
          if (one) eqm &= B; else { gtm |= eqm & B; eqm &= ~B; }
        }
        rank = __popc(gtm) + __popc(eqm & ((1u << lane) - 1u));
      }
#else
      rank = 0;
      for (int j = 0; j < 32; ++j) {
        const int cj = __shfl_sync(0xffffffffu, c, j);
#ifdef MOE_RANK_ASC  // (diagnostic) smallest tiles first
        rank += (cj > 0 && (c == 0 || cj < c)) || (cj == c && j < lane);
#else
        rank += (cj > c) || (cj == c && j < lane);
#endif
      }
#endif
#ifdef MOE_RANK_SF
      // (the first wave from the smallest experts: just enough of them, one tile each, for every CTA's
      // first gate/up item; then the rest largest first, so the queue still ends on small items)
      if (NT >= MOE_RANK_SF) {
        const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
        const int nf = min(nz, ((int)gridDim.x + NRB1 - 1) / NRB1);
        if (rank < nz) rank = rank >= nz - nf ? rank - (nz - nf) : rank + nf;
      }
#endif
#ifdef MOE_RANK_MIX
      // (heavy and light experts interleaved: largest, smallest, 2nd largest, ... so every wave
      // mixes compute-heavy and memory-bound tiles instead of all-heavy first waves)
      if (NT >= MOE_RANK_MIX) {
        const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
        if (rank < nz) rank = rank < (nz + 1) / 2 ? 2 * rank : 2 * (nz - 1 - rank) + 1;
      }
#endif
#ifdef MOE_WPMIX
#ifndef MOE_WPMIX_K
#define MOE_WPMIX_K 5
#endif
#ifndef MOE_WPMIX_HT
#define MOE_WPMIX_HT 16
#endif
#ifndef MOE_WPMIX_NT
#define MOE_WPMIX_NT 8
#endif
#ifndef MOE_WPMIX_MW
#define MOE_WPMIX_MW 8
#endif
      // (WP-MIX) heavy (wgmma) and light experts mixed over the queue; the K smallest stay at its end (the split tail)
      if constexpr (NT >= MOE_WPMIX_NT && MW <= MOE_WPMIX_MW) {
        const int nz = __popc(__ballot_sync(0xffffffffu, c > 0));
        if constexpr ((MOE_WPMIX) == 1) {
          const int m = nz - min((int)(MOE_WPMIX_K), nz);
          if (rank < m) rank = rank < (m + 1) / 2 ? 2 * rank : 2 * (m - 1 - rank) + 1;
        } else {
          const int h = __popc(__ballot_sync(0xffffffffu, c > (MOE_WPMIX_HT)));  // (ranks 0 .. h - 1)
          const int m = nz - min((int)(MOE_WPMIX_K), nz - h), l = m - h;
          if (rank < m && h > 0 && l > 0)
            rank = rank < h ? rank + (rank * l) / h : (rank - h) + min(h, ((rank - h + 1) * h + l - 1) / l);
        }
      }
#endif
    }
#endif
    // pairs and tiles before this expert in rank order: an exclusive scan in rank space (the
    // counts move to their rank through shared memory)
    int2* rk = reinterpret_cast<int2*>(tiles);  // tiles[] (>= 32 entries) is written only after this
    rk[rank] = make_int2(c, nt);
    __syncwarp();
    const int2 mine = rk[lane];  // lane = rank here
    int sc = mine.x, st = mine.y;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, st, d);
      if (lane >= d) { sc += a; st += b; }
    }
    __syncwarp();
    rk[lane] = make_int2(sc - mine.x, st - mine.y);
    __syncwarp();
    const int2 ex = rk[rank];
    const int o = ex.x, to = ex.y;
    __syncwarp();
    ftile[lane] = to;
    off[lane] = o;
#ifdef MOE_E2_KRS
    for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), MOE_E2_KRSV ? o + k * T + scal[11] * MAXP : 0);
#else
    for (int k = 0; k < nt; ++k) tiles[to + k] = make_int4(lane, o + k * T, min(T, c - k * T), 0);
#endif
    int tot_t = nt, tot_p = c;
    for (int s = 16; s > 0; s >>= 1) {
      tot_t += __shfl_xor_sync(0xffffffffu, tot_t, s);
      tot_p += __shfl_xor_sync(0xffffffffu, tot_p, s);
    }
    __syncwarp();
    if (lane == 0) {
#ifndef MOE_SPLW
#define MOE_SPLW 1.0f
#endif
      // about MOE_SPLW waves of down items, taken from the last (smallest) tiles, split KSX ways
#ifdef MOE_DSPL
      // (MOE_DSPL f: split only when the last round of whole items is at most f of a wave, and only
      // as many of the last tiles' down items as that round holds)
      int nspl = 0;
      if (KSX > KS2) {
        const int nall = (NRB1 + NRB2 * KS2) * tot_t, r = nall % (int)gridDim.x;
        if (r > 0 && r <= (int)(MOE_DSPL * gridDim.x)) nspl = min(tot_t, (r + NRB2 * KS2 - 1) / (NRB2 * KS2));
      }
#elif defined(MOE_DSPL8)
      // (v656 MOE_DSPL8 f: MOE_DSPL's rule for the 64-token config only: split only the last round's tiles when that
      // round is at most f of a wave; other configs keep MOE_SPLW)
      int nspl = KSX > KS2 ? min(tot_t, (int)ceilf(MOE_SPLW * gridDim.x / (NRB2 * KS2))) : 0;
      if constexpr (NT >= 8 && KSX > KS2) {
        const int nall = (NRB1 + NRB2 * KS2) * tot_t, r = nall % (int)gridDim.x;
        nspl = (r > 0 && r <= (int)(MOE_DSPL8 * gridDim.x)) ? min(tot_t, (r + NRB2 * KS2 - 1) / (NRB2 * KS2)) : 0;
      }
#elif defined(MOE_SPLW8)
      // (v691 MOE_SPLW8 f: the 64-token config's split amount in waves of down items; other configs keep MOE_SPLW)
#ifdef MOE_E2_KSPL
      int nspl = KSX > KS2 ? min(tot_t, (int)ceilf((NT >= 8 ? MOE_SPLW8 : MOE_SPLW) * gridDim.x / (NRB2 * KS2))) : 0;
      if constexpr (KW == 2 && KSX > KS2) {
        // (v800 MOE_E2_KSPL) the two-k-warp configs: only the last round's tiles, when its KSX-way pieces end early
        const int nall = (NRB1 + NRB2 * KS2) * tot_t, r = nall % (int)gridDim.x;
        nspl = (r > 0 && (KSX * r + (int)gridDim.x - 1) / (int)gridDim.x < KSX) ? min(tot_t, (r + NRB2 * KS2 - 1) / (NRB2 * KS2)) : 0;
#ifdef MOE_E2_KSPLOFF
        nspl = r < 0 ? 1 : 0;  // (code-cost measurement: the split build with no split tiles)
#endif
      }
#elif defined(MOE_S2_SPLW2)
      // (v2700 MOE_S2_SPLW2 f: the (4,2,1) config's split amount in waves of down items)
      const int nspl = KSX > KS2 ? min(tot_t, (int)ceilf((NT >= 8 ? MOE_SPLW8 : (NT == 2 ? (float)(MOE_S2_SPLW2) : MOE_SPLW)) * gridDim.x / (NRB2 * KS2))) : 0;
#else
      const int nspl = KSX > KS2 ? min(tot_t, (int)ceilf((NT >= 8 ? MOE_SPLW8 : MOE_SPLW) * gridDim.x / (NRB2 * KS2))) : 0;
#endif
#else
      const int nspl = KSX > KS2 ? min(tot_t, (int)ceilf(MOE_SPLW * gridDim.x / (NRB2 * KS2))) : 0;
#endif
      const int tsplit = tot_t - nspl;
      scal[0] = tot_t;
      scal[1] = NRB1 * tot_t;
      scal[2] = NRB1 * tot_t + NRB2 * KS2 * tsplit + NRB2 * KSX * nspl;
      scal[3] = tot_p;
      scal[4] = tsplit;
      scal[5] = nspl > 0 ? tiles[tsplit].y : tot_p;  // first pair with KSX partials
#ifdef MOE_E2_KRS
      if (MOE_E2_KRSV && !MOE_E2_KRS_NORV && blockIdx.x == 0) {  // (v891: this call's split rows, zeroed by the next (4,1,1) call)
        P.ctr[PAR_WORD + 2 + 2 * scal[11]] = scal[5];
        P.ctr[PAR_WORD + 3 + 2 * scal[11]] = tot_p;
      }
#endif
#ifdef MOE_HSPL
      {
        int nh = 0;
        if (HSPLC && KSX == KS2 && KS2 == 1) {
          const int nall = (NRB1 + NRB2) * tot_t, r = nall % (int)gridDim.x;
#ifdef MOE_HSPL_ALL
          nh = NRB2 * tot_t;  // (every down item as two halves)
          (void)r;
#else
          if (r > 0 && r <= (int)(MOE_HSPL * gridDim.x)) nh = min(r, NRB2 * tot_t);
#endif
        }
        scal[11] = nh;
        scal[2] += nh;  // each split down item is two items
      }
#endif
    }
  }
#ifdef MOE_WP32_FST
  if constexpr (MOE_FSTV && !MOE_FSTDV) { if (warp != 8) asm volatile("bar.sync 2, 384;" ::: "memory"); } else  // (v832: warp 8 arrived)
#endif
  if constexpr (EARLY) consumer_sync(); else __syncthreads();
  if (tid == 0) mbar_arrive(smem_addr(rtd));  // the producer reads the tables after this
  }
  if (tid == 0) MOE_TR(0, 11, 0);
  if (tid == 0) FTS(3);
#ifdef MOE_TIMING
  if (tid == 0) reinterpret_cast<u32*>(P.ctr)[14420 + blockIdx.x * 4 + 0] = gtimer();
#endif
  constexpr bool GATHER = NT >= MOE_GATHER_MIN;  // gate/up activations gathered tile-major first
#ifdef MOE_XDIR
#ifndef MOE_XDIR_MW
#define MOE_XDIR_MW 16
#endif
  // (v651 MOE_XDIR) the first item's rows straight from x: a macro, not a new constexpr local (locals alone
  // re-schedule other configs' kernels)
#define MOE_XDIRV (GATHER && KW == 1 && NT == 4 && MW <= MOE_XDIR_MW)
#endif
#ifdef MOE_XREL
#define MOE_XRELV (GATHER && KW == 1 && NT == 4)
#endif
#ifdef MOE_RT_WREL
#define MOE_RT_WRELV (MOE_XRELV && MW > 1)  // (v969: the XREL kernels except bs17-32's, whose first copies are wp32_fst's)
#endif
#ifdef MOE_KRED
  // (v652 MOE_KRED) macros, not new constexpr locals (locals alone re-schedule other configs' kernels)
#define MOE_KREDV (AEPI && !SSQ && !SEPIC && KW == 1 && KS2 == 1 && KSX > KS2 && GATHER && !GOFF)  // (the zeroing: the consumers' gather, or GCP's warps 9-11; v656)
#define MOE_KSMC (MOE_KREDV ? 1 : KSM)
#else
#define MOE_KSMC KSM
#endif
  // The rest of routing (pair list, gather) runs on the consumer warps: the producer warpgroup
  // leaves now, so the first item's weights stream meanwhile; rdy releases the activation copies.
#ifndef MOE_GOFF_R
#define MOE_GOFF_R 1  // (rows per batch of the offloaded gather: its 64-register warps)
#endif
#ifdef MOE_GOFF
  constexpr bool GOFF = GATHER;  // the gather on warps 9-11, beside the consumers' warm-up stage
#else
  constexpr bool GOFF = false;
#endif
#ifdef MOE_GCP
  // v300 MOE_GCP: warps 9-11 gather (cp.async of the CTA's activation rows into the x regions of ring slots
  // 1..NS-1, which no copy writes before every CTA's gather is released; then convert and store from shared
  // memory with a few registers each), so the consumers start the cold warm-up stage right after the pair list
#ifndef MOE_GCP_NT
#define MOE_GCP_NT 1  // (v302: the smallest tile size it applies to; 8 = the 64-token config only)
#endif
  constexpr bool GCP = GATHER && !GOFF && NT >= MOE_GCP_NT;
#else
  constexpr bool GCP = false;
#endif
      // (the gather as a function of the thread, the thread count and rows per batch: the consumer
  // warps or, with MOE_GOFF, warps 9-11 while the consumers run the warm-up stage)
#ifdef MOE_GOFF
  auto gather_rows = [&](const int gt, const int nthr) {
    constexpr int GR = MOE_GOFF_R, GH = 6;
    const int np_all = scal[3];
    const int pb = (int)((long long)np_all * blockIdx.x / gridDim.x);
    const int pe = (int)((long long)np_all * (blockIdx.x + 1) / gridDim.x);
    // Rows in groups of GR: every load of the group is issued before any store, so the rows'
    // HBM latencies overlap (the compiler cannot reorder loads of x past stores to xs).
    int tile = 0;
    for (int pg = pb; pg < pe; pg += GR) {
      uint4 val[GR][GH];
      int tl[GR], ri[GR];
      bool wg[GR];
#pragma unroll
      for (int r = 0; r < GR; ++r) {
        const int p = pg + r;
        tl[r] = 0; ri[r] = 0; wg[r] = false;
        if (p < pe) {
          while (tile + 1 < scal[0] && tiles[tile + 1].y <= p) ++tile;
          tl[r] = tile; ri[r] = p - tiles[tile].y;
          wg[r] = HASWG && (tiles[tile].z + 7) / 8 >= WGMIN;
          const u16* srow = P.x + (size_t)pair_tok[p] * 4096;
#pragma unroll
          for (int h = 0; h < GH; ++h) {
            const int ch = gt + nthr * h;
            if (ch >= 512) break;
            if (wg[r]) {
              // wgmma B layout: per 64-k chunk, row i's 128 bytes in the weights' k order,
              // 16-byte groups swizzled by i % 8
              const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri[r] & 7);
              u32 v[4];
#pragma unroll
              for (int e2 = 0; e2 < 4; ++e2) {
                const int qp = lc * 8 + e2 * 2;
                const int jj = qp >> 4, pp = qp & 15;
                const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
                v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + k));
              }
              val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);
            } else {
              val[r][h] = __ldg(reinterpret_cast<const uint4*>(srow) + ch);
            }
          }
        }
      }
#pragma unroll
      for (int r = 0; r < GR; ++r) {
        if (pg + r < pe) {
#pragma unroll
          for (int h = 0; h < GH; ++h) {
            const int ch = gt + nthr * h;
            if (ch >= 512) break;
            if (wg[r]) {
              const int c64 = ch >> 3, pc = ch & 7;
              u16* dtile = P.xs + (size_t)tl[r] * (16 / KW) * T * XP / 2;
              uint4 vv = val[r][h];
              if constexpr (F16R) { vv.x = bf2h2(vv.x); vv.y = bf2h2(vv.y); vv.z = bf2h2(vv.z); vv.w = bf2h2(vv.w); }
              *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri[r]) * 64 + pc * 8) = vv;
            } else {
              unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tl[r] * (16 / KW) * T + ri[r]) * XP;
              const int st = ch / (KST / 8), w = ch - st * (KST / 8);
              uint4 vv = val[r][h];
              if constexpr (F16MSV) { vv.x = bf2h2(vv.x); vv.y = bf2h2(vv.y); vv.z = bf2h2(vv.z); vv.w = bf2h2(vv.w); }
              *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
            }
          }
        }
      }
    }
  };
#endif
  if (warp < 8) {
#ifdef MOE_RT_PL
    if constexpr (KW == 1) {  // (v969: the one-k-warp kernels; 4 entries per round, every load before the stores)
#pragma unroll 1
    for (int i0 = tid; i0 < M * 8; i0 += 1024) {
      int ev[4], pv[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) ev[u] = i0 + 256 * u < M * 8 ? (int)lid[i0 + 256 * u] : -1;
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int t = (i0 + 256 * u) >> 3;
        pv[u] = 0;
        if (ev[u] >= 0) {
          const u32 word = bm[ev[u] * MW + (t >> 5)];
          pv[u] = off[ev[u]] + wpre[ev[u] * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
        }
      }
#pragma unroll
      for (int u = 0; u < 4; ++u)
        if (ev[u] >= 0) pair_tok[pv[u]] = (u16)((i0 + 256 * u) >> 3);
    }
    } else
#endif
    for (int i = tid; i < M * 8; i += 256) {
      const int e = lid[i];
      if (e >= 0) {
        const int t = i >> 3;
        const u32 word = bm[e * MW + (t >> 5)];
        const int p = off[e] + wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
        pair_tok[p] = (u16)t;
      }
    }
    consumer_sync();
    if (tid == 0) MOE_TR(0, 12, 0);
    if (tid == 0) FTS(4);
    if (tid == 0) PRB(1);
#ifdef MOE_TIMING
    if (tid == 0) reinterpret_cast<u32*>(P.ctr)[14420 + blockIdx.x * 4 + 3] = gtimer();
#endif
    if constexpr (GOFF || GCP) {
      if (tid == 0) mbar_arrive(smem_addr(plr));  // (warps 9-11 gather; the consumers go on to the warm-up stage)
    } else if constexpr (GATHER) {
#ifdef MOE_XDIR
      if (MOE_XDIRV && tid == 0) mbar_arrive(smem_addr(plr));  // (v651: the pair list for the producer's direct first-item rows)
#endif
#ifdef MOE_KRED
      if constexpr (MOE_KREDV) {
        // (v652) this CTA's slice of the split pairs' accumulator rows (ypart slice 0, pairs psplit .. P) zeroed; the
        // gather's barrier and release below order it before every piece's adds
        const int nz = (scal[3] - scal[5]) * 1024;
#ifdef MOE_WZ_GDIV32B
        const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;  // (v693: 32-bit)
#else
        const int zb = (int)((long long)nz * blockIdx.x / gridDim.x), ze = (int)((long long)nz * (blockIdx.x + 1) / gridDim.x);
#endif
        float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
        for (int i = zb + tid; i < ze; i += 256) yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
      }
#endif
      // This CTA's share of the pairs: their activation rows, gathered into the gate/up GEMM's
      // stage-major layout [tile][stage][T rows][XP bytes]; then count this CTA done.
      const int np_all = scal[3];
#ifdef MOE_WZ_GDIV32B
      const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;  // (v693: 32-bit, no division call)
#else
      const int pb = (int)((long long)np_all * blockIdx.x / gridDim.x);
#endif
#ifdef MOE_WZ_GDIV32B
      const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
#else
      const int pe = (int)((long long)np_all * (blockIdx.x + 1) / gridDim.x);
#endif
      // Rows in groups of 4: every load of the group is issued before any store, so the rows'
      // HBM latencies overlap (the compiler cannot reorder loads of x past stores to xs).
      int tile = 0;
      for (int pg = pb; pg < pe; pg += 4) {
        uint4 val[4][2];
        int tl[4], ri[4];
        bool wg[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          const int p = pg + r;
          tl[r] = 0; ri[r] = 0; wg[r] = false;
          if (p < pe) {
            while (tile + 1 < scal[0] && tiles[tile + 1].y <= p) ++tile;
            tl[r] = tile; ri[r] = p - tiles[tile].y;
            wg[r] = HASWG && (tiles[tile].z + 7) / 8 >= WGMIN;
            const u16* srow = P.x + (size_t)pair_tok[p] * 4096;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int ch = tid + 256 * h;
              if (wg[r]) {
                // wgmma B layout: per 64-k chunk, row i's 128 bytes in the weights' k order,
                // 16-byte groups swizzled by i % 8
                const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri[r] & 7);
                u32 v[4];
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                  const int qp = lc * 8 + e2 * 2;
                  const int jj = qp >> 4, pp = qp & 15;
                  const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
                  v[e2] = __ldg(reinterpret_cast<const unsigned int*>(srow + k));
                }
                val[r][h] = make_uint4(v[0], v[1], v[2], v[3]);
              } else {
                val[r][h] = __ldg(reinterpret_cast<const uint4*>(srow) + ch);
              }
            }
          }
        }
#pragma unroll
        for (int r = 0; r < 4; ++r) {
          if (pg + r < pe) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
              const int ch = tid + 256 * h;
              if (wg[r]) {
                const int c64 = ch >> 3, pc = ch & 7;
                u16* dtile = P.xs + (size_t)tl[r] * (16 / KW) * T * XP / 2;
                uint4 vv = val[r][h];
                if constexpr (F16R) { vv.x = bf2h2(vv.x); vv.y = bf2h2(vv.y); vv.z = bf2h2(vv.z); vv.w = bf2h2(vv.w); }
                *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri[r]) * 64 + pc * 8) = vv;
              } else {
                unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tl[r] * (16 / KW) * T + ri[r]) * XP;
                const int st = ch / (KST / 8), w = ch - st * (KST / 8);
                uint4 vv = val[r][h];
                if constexpr (F16MSV) { vv.x = bf2h2(vv.x); vv.y = bf2h2(vv.y); vv.z = bf2h2(vv.z); vv.w = bf2h2(vv.w); }  // (MOE_F16MS)
                *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
              }
            }
          }
        }
      }
      if constexpr (ZPV && HASWG) {
        // (MOE_ZPAD) the padding rows of this CTA's wgmma tiles (tile t on CTA t mod grid) as zeros: the
        // tiles' stage copies take whole 8-row groups
        for (int t = blockIdx.x; t < scal[0]; t += gridDim.x) {
          const int nn = tiles[t].z, ng = (nn + 7) >> 3;
          if (ng >= WGMIN && (nn & 7)) {
            u16* dtile = P.xs + (size_t)t * (16 / KW) * T * XP / 2;
            for (int o = tid; o < (8 * ng - nn) * 512; o += 256) {
              const int ri = nn + (o >> 9), ch = o & 511;
              *reinterpret_cast<uint4*>(dtile + ((size_t)(ch >> 3) * T + ri) * 64 + (ch & 7) * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
          }
        }
      }
      consumer_sync();
      if (tid == 0) MOE_TR(0, 13, 0);
      if (tid == 0) FTS(35);
      // cumulative release: the CTA's gathered rows (ordered by the barrier) before the count
      if (tid == 0) PRB(8);
#ifdef MOE_XREL
      if (!MOE_XRELV && tid == 0) red_release_add(CB + 3, 1);  // (MOE_XREL: the signaler releases it after rdy)
#else
      if (tid == 0) red_release_add(CB + 3, 1);
#endif
#ifdef MOE_TGATH
      // and per tile, the rows it gathered: a producer's first item waits for its own tile only
      if (tid < 32) {
        for (int t = lane; t < scal[0]; t += 32) {
          const int4 tt = tiles[t];
          const int lo = max(pb, tt.y), hi = min(pe, tt.y + tt.z);
          if (hi > lo) red_release_add(CB + 4096 + t, hi - lo);
        }
      }
#endif
    }
    if (tid == 0) mbar_arrive(smem_addr(rdy));
  }
#ifdef MOE_NO_ROUTE
route_done:
#endif
#if defined(MOE_NO_WORK)
  const int ntiles = scal[0], n1 = 0, total = 0, tsplit = scal[4], psplit = scal[5];
#elif defined(MOE_ONLY_G1)
  const int ntiles = scal[0], n1 = scal[1], total = scal[1], tsplit = scal[4], psplit = scal[5];
#else
  int ntiles = 0, n1 = 0, total = 0, tsplit = 0, psplit = 0;
#ifdef MOE_WP32_FST
  if constexpr (MOE_FSTV && !MOE_FSTDV) { if (warp == 8) { if (lane == 0) mbar_sleep(smem_addr(rtd), 0); __syncwarp(); if (lane == 0) MOE_TR(1, 42, 0); } }  // (v832)
#ifdef MOE_FT_TS
  if constexpr (MOE_FSTV && !MOE_FSTDV) { if (warp == 8 && lane == 0) FTS(30); }
#endif
#endif
  if (warp < 8 || !EARLY) { ntiles = scal[0]; n1 = scal[1]; total = scal[2]; tsplit = scal[4]; psplit = scal[5]; }
#ifdef MOE_HSPL
  const int nhs = HSPLP ? scal[11] : 0;  // down items split into 64-row halves (the queue's last)
#endif
#endif
#ifdef MOE_TIMING
  if (tid == 0) tdbg[1] = gtimer();
#endif
  int* head = CB;
  int* done2 = CB + 1;
  int* cnt1 = CB + 8;
  int* cnt2 = CB + 8192;  // per tile: down items done

  // Registers move from the producer warpgroup (warps 8-11: producer, signaler, two idle) to the
  // two consumer warpgroups. The consumer code is reachable only after the increase.
  if (warp >= 8) {
#ifdef SU_EPP
    if constexpr (SUEPPV) {
  #if defined(SU_EPF) && SU_EPF == 1
      if (warp == 8) {
  #ifdef MOE_S5R
        su_epf<NRB1, ST1, STAGE, WB + (S5P ? SB5 + S5CR : SB), WB + (S5P ? SB5 : SB), S5P ? WBS5 : WB + SB, WB + SB, XP, KST * 2, KW * 256,
               ((NS < ST1 ? NS : ST1) < (SU_EPN) ? (NS < ST1 ? NS : ST1) : (SU_EPN))>
  #else
        su_epf<NRB1, ST1, STAGE, WB + SB, WB + SB, WB + SB, WB + SB, XP, KST * 2, KW * 256,
               ((NS < ST1 ? NS : ST1) < (SU_EPN) ? (NS < ST1 ? NS : ST1) : (SU_EPN))>
  #endif
            (hv0, hv1, M, P.local_start, (int)blockIdx.x, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
             smem_addr(eis), reinterpret_cast<const unsigned char*>(P.wb13), P.x
  #ifdef MOE_FT_TS
             , reinterpret_cast<u32*>(P.ctr) + 50000 + blockIdx.x * 64
  #endif
             );
      }
      if constexpr (false) {  // (the inline form below, unused with SU_EPF 1)
  #else
      if (warp == 8) {
  #endif
        // (SU_EP) this warp's first item from its own token ids (hoisted at entry): the per-expert counts, index-order
        // tiles and offsets of the routing, as the old early path; its first stages go out before any routing code runs
        // (T >= M in these configs: every expert has at most one tile, so the first item needs no per-expert scan: the
        // tile-th active expert in index order, its token bitmap, the pairs of the experts before it)
        static_assert(!SUEPV || (RW == 4 && (NT == 1 || NT == 2)), "SU_EP: the bs 2-8 / 9-16 configs (M <= T)");
        u32 em = 0;
        if (lane < M) {
          const int ev[8] = {hv0.x, hv0.y, hv0.z, hv0.w, hv1.x, hv1.y, hv1.z, hv1.w};
  #pragma unroll
          for (int j = 0; j < 8; ++j) {
            const int e = ev[j] - P.local_start;
            em |= (unsigned)e < 32u ? 1u << e : 0u;
          }
        }
        const u32 act = __reduce_or_sync(0xffffffffu, em);  // the active local experts = the tiles, in index order
        if (lane == 0) FTS(25);
        const int sitem = (int)blockIdx.x;
        if (sitem < NRB1 * __popc(act)) {
          const int tile = sitem / NRB1, rb = sitem - tile * NRB1;
          const u32 own = __ballot_sync(0xffffffffu, ((act >> lane) & 1u) && __popc(act & ((1u << lane) - 1u)) == tile);
          const int e = __ffs(own) - 1;
          const u32 bme = __ballot_sync(0xffffffffu, (em >> e) & 1u);  // (lane t = token t; em = 0 past M)
          const int n = __popc(bme);
          const int p0 = (int)__reduce_add_sync(0xffffffffu, (u32)__popc(em & ((1u << e) - 1u)));  // pairs before expert e
          const int r = ((bme >> lane) & 1u) ? __popc(bme & ((1u << lane) - 1u)) : -1;
          if (lane == 0) FTS(26);
          const u64 spol_w = policy_evict_first();
          const u64 spol_x = policy_evict_last();
          const u32 sstage0 = smem_addr(stages), sbars0 = smem_addr(bars);
          constexpr int SUE = (NS < ST1 ? NS : ST1) < (SU_EPN) ? (NS < ST1 ? NS : ST1) : (SU_EPN);
  #if defined(SU_EPU) && SU_EPU == 1
  #pragma unroll 1
  #endif
          for (int st = 0; st < SUE; ++st) {
            const u32 full = sbars0 + st * 8;
            if (lane == 0) {
              int4* fi = reinterpret_cast<int4*>(&info[st]);
              fi[0] = make_int4(sitem, 1, tile, rb);
              fi[1] = make_int4(0, st, st == ST1 - 1, n);
              fi[2] = make_int4(p0, e, 0, 0);
  #ifdef MOE_S5R
              mbar_arrive_tx(full, WB + (S5P ? SB5 + (st == 0 ? S5CR : 0) : SB) + n * KST * 2);
              if constexpr (S5P) bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * WBS5, WB + SB5 + (st == 0 ? S5CR : 0), full, spol_w);
              else bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
  #else
              mbar_arrive_tx(full, WB + SB + n * KST * 2);
              bulk_g2s(sstage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, spol_w);
  #endif
            }
            __syncwarp();
            if (r >= 0)
              bulk_g2s(sstage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, spol_x);
  #ifdef MOE_FT_TS
            __syncwarp();
            if (lane == 0 && st < 2) FTS(27 + st);
  #endif
          }
        }
        __syncwarp();
        if (lane == 0) { mbar_arrive(smem_addr(eis)); FTS(29); }
      }
    }
  #endif
  #ifdef MOE_FT_CDL
    if (FT_CDLV && warp < 8) { const u32 t0 = gtimer(); while ((int)(gtimer() - t0) < FT_CDLN) {} }  // (WP-FAST MOE_FT_CDL)

#endif
    if constexpr (((SSK >> 21) & 3u) == 1u) asm volatile("setmaxnreg.dec.sync.aligned.u32 72;" ::: "memory");
    else if constexpr (((SSK >> 21) & 3u) == 2u) asm volatile("setmaxnreg.dec.sync.aligned.u32 56;" ::: "memory");
    else if constexpr (((SSK >> 21) & 3u) == 3u) asm volatile("setmaxnreg.dec.sync.aligned.u32 48;" ::: "memory");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 " MOE_STR(MOE_PREG) ";" ::: "memory");
    SSM(12)
    if (lane == 0) FTS(20 + warp - 8);
#ifdef MOE_LATE9
    {  // (WP-COLD MOE_LATE9 = ns: warps 9-11 spin before their roles, so their cold role code is fetched after the
       // routing / producer start; MOE_LATE9_CFG = config mask as MOE_WCC_CFG)
#ifndef MOE_LATE9_CFG
#define MOE_LATE9_CFG 31
#endif
      constexpr int L9B = RW == 2 ? 16 : (RW == 4 ? (NT == 1 ? 1 : 2) : (NT == 4 ? 4 : 8));
      if ((MOE_LATE9_CFG & L9B) && warp >= 9) { const u32 t0 = gtimer(); while ((int)(gtimer() - t0) < (MOE_LATE9)) {} }
    }
#endif
#ifndef MOE_WCC_CFG
#define MOE_WCC_CFG 31
#endif
#if defined(MOE_WCC) && MOE_WCC == 1
    // (WP-COLD MOE_WCC 1: warp 11 loads the consumers' two module-constant lines after the routing; MOE_WCC_CFG = config
    // mask: 1 (4,1,1) bs8, 2 (4,2,1) bs16, 4 (8,4,1) bs17-64, 8 (8,8,1) bs65+, 16 (2,1,1))
    constexpr int WCCB = RW == 2 ? 16 : (RW == 4 ? (NT == 1 ? 1 : 2) : (NT == 4 ? 4 : 8));
    if ((MOE_WCC_CFG & WCCB) && tid == 352) {
      u32 c0, c1;
      asm volatile("ld.const.u32 %0, [c_shl];" : "=r"(c0));
      asm volatile("ld.const.u32 %0, [c_s6oc];" : "=r"(c1));
      if (M < 0) P.ctr[0] = (int)(c0 + c1);  // (never taken; keeps ptxas from deleting the loads)
    }
#elif defined(MOE_WCC) && MOE_WCC == 2
    if (tid == 352 && M < 0) P.ctr[0] = (int)(wcc0 + wcc1);  // (never taken)
#endif
#if defined(MOE_FT_TS) && defined(MOE_FT_POLL)
    if (warp == 11) {
      // (WP-FAST diagnostic) lane l < 2 NS: barrier l (full[l] / empty[l - NS]) phase 0; l = 2 NS: full[0] phase 1
      // (stage NS landed), polled once phase 0 of that barrier was seen; stamps 40 + l; gives up 15 us after its start
      // (the warp's own role, e.g. an epilogue warp's, waits meanwhile)
      const u32 b0a = smem_addr(bars);
      const int l = lane;
      bool want = l < 2 * NS + 1;
      const u32 ba = b0a + 8u * (u32)(l < 2 * NS ? l : l - 2 * NS);
      const u32 par = l < 2 * NS ? 0u : 1u;
      bool armed = l < 2 * NS;
      const u32 t0 = ft_gt();
      while (__any_sync(0xffffffffu, want)) {
        const u32 seen = __ballot_sync(0xffffffffu, !want && l < 2);
        if (!armed && ((seen >> (l - 2 * NS)) & 1u)) armed = true;
        if (want && armed) {
          u32 ok;
          asm volatile("{ .reg .pred p; mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2; selp.u32 %0, 1, 0, p; }"
                       : "=r"(ok) : "r"(ba), "r"(par) : "memory");
          if (ok) { FTS(40 + l); want = false; }
        }
        if ((int)(ft_gt() - t0) > 15000) want = false;
        __nanosleep(20);
      }
    }
#endif
#ifdef MOE_WP32_FST
    if (warp == 8 && lane == 0) MOE_TR(1, 43, 0);
#endif
#ifdef MOE_GOFF
    if constexpr (GOFF) {
      if (warp >= 9) {
        // This CTA's share of the pairs' activation rows, gathered (as the consumers would) while
        // the consumers run the warm-up stage; then the CTA counts itself done.
        if (lane == 0) mbar_sleep(smem_addr(plr), 0);
        __syncwarp();
        gather_rows(tid - 288, 96);
        group_sync(3, 96);
        if (tid == 288) { PRB(8); red_release_add(CB + 3, 1); }
      }
    }
#endif
#ifdef MOE_GCP
    if constexpr (GCP) {
#ifdef MOE_HELP_PSW
      if (HPSW ? (warp >= 8 && warp != 9) : warp >= 9) {
#else
      if (warp >= 9) {
#endif
        // This CTA's share of the pairs' activation rows: cp.async (16 B per thread and chunk, no registers held)
        // into the x regions of slots 1..NS-1 (RPS rows of 8 KB each), then per row the stage-major layout
        // (wgmma tiles: swizzled K-major FP16) stored from shared memory; then the CTA counts itself gathered.
        constexpr int RPS = XB / 8192, CAP = RPS * (NS - 1);
        static_assert(CAP >= 1, "MOE_GCP: no room for a gathered row in the ring's x regions");
#ifdef MOE_HELP_PSW
        const int gt = HPSW && warp == 8 ? tid - 256 : tid - 288;
#else
        const int gt = tid - 288;
#endif
        if (lane == 0) mbar_sleep(smem_addr(plr), 0);
        __syncwarp();
#if defined(MOE_WZ_GTR) && defined(MOE_TRACE)
        int* wzg = P.ctr + 32768 + 160 * 512 + blockIdx.x * 192;
#define WZG(k) do { if (gt == 0) { wzg[1 + 2 * (k)] = (k) << 24; wzg[2 + 2 * (k)] = (int)gtimer(); wzg[0] = (k) + 1; } } while (0)
#else
#define WZG(k) do {} while (0)
#endif
        WZG(0);
        const int np_all = scal[3];
#ifdef MOE_WZ_GDIV32
        const int pb = np_all * (int)blockIdx.x / (int)gridDim.x;  // (v691: no 64-bit division call)
        const int pe = np_all * ((int)blockIdx.x + 1) / (int)gridDim.x;
#else
        const int pb = (int)((long long)np_all * blockIdx.x / gridDim.x);
        const int pe = (int)((long long)np_all * (blockIdx.x + 1) / gridDim.x);
#endif
        const int ntl_all = scal[0];
        int tile = 0;
        for (int q0 = pb; q0 < pe; q0 += CAP) {
          const int nr = min(CAP, pe - q0);
          for (int i = gt; i < nr * 512; i += 96) {
            const int r = i >> 9, ch = i & 511;
            const u32 dst = smem_addr(stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192 + ch * 16);
            const u16* src = P.x + (size_t)pair_tok[q0 + r] * 4096 + ch * 8;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
          }
          asm volatile("cp.async.commit_group;" ::: "memory");
          asm volatile("cp.async.wait_group 0;" ::: "memory");
          group_sync(3, 96);
          if (q0 == pb) WZG(1);
          for (int r = 0; r < nr; ++r) {
            const int p = q0 + r;
            while (tile + 1 < ntl_all && tiles[tile + 1].y <= p) ++tile;
            const int ri = p - tiles[tile].y;
            const bool wg = HASWG && (tiles[tile].z + 7) / 8 >= WGMIN;
            const unsigned char* srow = stages + (1 + r / RPS) * STAGE + WB + SB + (r % RPS) * 8192;
            for (int ch = gt; ch < 512; ch += 96) {
              if (wg) {
                if constexpr (RW == 8 && KW == 1 && NT == 8 && MW == 8) {
                  uint4 vv = *reinterpret_cast<const uint4*>(srow + ch * 16);
                  if constexpr (F16R) {
                    vv.x = bf2h2(vv.x); vv.y = bf2h2(vv.y);
                    vv.z = bf2h2(vv.z); vv.w = bf2h2(vv.w);
                  }
                  const int c64 = ch >> 3, pc = ch & 7;
                  u16* dtile = P.xs + (size_t)tile * (16 / KW) * T * XP / 2;
                  u32* drow = reinterpret_cast<u32*>(dtile + ((size_t)c64 * T + ri) * 64);
                  const u32 v[4] = {vv.x, vv.y, vv.z, vv.w};
#pragma unroll
                  for (int j = 0; j < 4; ++j)
                    drow[(((4 * (pc & 1) + j) ^ (ri & 7)) * 4) + (pc >> 1)] = v[j];
                } else {
                const int c64 = ch >> 3, pc = ch & 7, lc = pc ^ (ri & 7);
                u32 v[4];
#pragma unroll
                for (int e2 = 0; e2 < 4; ++e2) {
                  const int qp = lc * 8 + e2 * 2;
                  const int jj = qp >> 4, pp = qp & 15;
                  const int k = c64 * 64 + 16 * ((pp & 7) >> 1) + 4 * jj + ((pp >> 3) << 1);
                  v[e2] = *reinterpret_cast<const u32*>(srow + k * 2);
                  if constexpr (F16R) v[e2] = bf2h2(v[e2]);
                }
                u16* dtile = P.xs + (size_t)tile * (16 / KW) * T * XP / 2;
                *reinterpret_cast<uint4*>(dtile + ((size_t)c64 * T + ri) * 64 + pc * 8) = make_uint4(v[0], v[1], v[2], v[3]);
                }
              } else {
                unsigned char* dst = reinterpret_cast<unsigned char*>(P.xs) + ((size_t)tile * (16 / KW) * T + ri) * XP;
                const int st = ch / (KST / 8), w = ch - st * (KST / 8);
                uint4 vv = *reinterpret_cast<const uint4*>(srow + ch * 16);
                if constexpr (F16MSV) { vv.x = bf2h2(vv.x); vv.y = bf2h2(vv.y); vv.z = bf2h2(vv.z); vv.w = bf2h2(vv.w); }  // (as the consumers' gather)
                *reinterpret_cast<uint4*>(dst + (size_t)st * T * XP + w * 16) = vv;
              }
            }
          }
          group_sync(3, 96);  // (the scratch rows read before the next batch lands there)
          if (q0 == pb) WZG(2);
        }
#ifdef MOE_KRED
        if constexpr (MOE_KREDV && (((MOE_WZ_KSXR) >> 4) & 1)) {
          // (v656) this CTA's slice of the split pairs' accumulator rows zeroed, ordered before the release below
          const int nz = (scal[3] - scal[5]) * 1024;
#ifdef MOE_WZ_GDIV32
          const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
#else
          const int zb = (int)((long long)nz * blockIdx.x / gridDim.x), ze = (int)((long long)nz * (blockIdx.x + 1) / gridDim.x);
#endif
          float4* yz = reinterpret_cast<float4*>(P.ypart + (size_t)scal[5] * 4096);
          for (int i = zb + gt; i < ze; i += 96) yz[i] = make_float4(0.f, 0.f, 0.f, 0.f);
          group_sync(3, 96);
        }
#endif
        // the scratch's generic reads before the async-proxy copies that later fill these slots
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (gt == 0) {
#ifdef MOE_TRACE
          P.ctr[32768 + 160 * 512 + 160 * 192 + 160 * 80 + blockIdx.x * 16 + 15] = (int)gtimer();  // (gather done)
#endif
          PRB(8); red_release_add(CB + 3, 1);
          WZG(3);
#ifdef MOE_WZ_WDELAY
          mbar_arrive(smem_addr(eis));  // (v690: the producer's first weights wait for this release)
#endif
        }
      }
    }
#endif
#ifdef MOE_TRACE
    u32 pst[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const u32 pgt = gtimer();
    pst[0] = (u32)clock64();
#endif
    if (warp >= 10) {
#if defined(MOE_WCC) && MOE_WCC == 3
      {  // (WP-COLD MOE_WCC 3: the same loads at the start of warps 10-11's role, by tid 352)
        constexpr int WCCB = RW == 2 ? 16 : (RW == 4 ? (NT == 1 ? 1 : 2) : (NT == 4 ? 4 : 8));
        if ((MOE_WCC_CFG & WCCB) && tid == 352) {
          u32 c0, c1;
          asm volatile("ld.const.u32 %0, [c_shl];" : "=r"(c0));
          asm volatile("ld.const.u32 %0, [c_s6oc];" : "=r"(c1));
          if (M < 0) P.ctr[0] = (int)(c0 + c1);
        }
      }
#endif
      if constexpr (AEPI || SEPIC) {
        // ------------------------------ epilogue warps ------------------------------
        const int et = tid - 320;
        if constexpr (SSB(10)) asm volatile("" :: "r"(et));
        // The staged epilogue's stores, thread t0 of nthr: SwiGLU into the intermediate (gate/up
        // items) or y / its fp32 partials (down items), from the item's staged accumulators.
#ifdef MOE_E2_KRS
        int e2yp = 0;  // (v891: the (4,1,1) buffer parity, read after the routing)
#endif
        auto epi_stores = [&](const StageInfo& f, const float* stg, int t0, int nthr) {
          constexpr int SP = SEPIC ? SEPSP : RB + 4;
          const int ntl = (f.n + 7) >> 3;
              const int nn = f.n;
              if (f.phase == 1) {
                // gate rows 16 j + 0..7 and up rows 16 j + 8..15 of the item give intermediate 8 j + 0..7
                const float gsc = gsm[f.e] * (W0SEK ? 64.f : 1.f);  // (MOE_W0_S6E: MOE_S6O's x64 here)
#ifdef MOE_WPW_FSW
                const float gke = -1.4426950408889634f * gsc;  // (exp(-g gsc) = 2^(g gke))
                const float gs2 = gsc * gsc;
#endif
                auto swiglu2 = [&](int tok, int row) -> u32 {  // rows row, row + 1 (gate) and +8 (up)
                  float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#ifdef MOE_WPW_FSW
                  constexpr int K2A = (FSWC && KW == 1) ? 1 : 0;  // (FSW, one k-warp: loaded below instead)
#else
                  constexpr int K2A = 0;
#endif
#pragma unroll
                  for (int k2 = K2A; k2 < KW; ++k2) {
                    const float* r = stg + (k2 * T + tok) * SP + row;
                    const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);
                    g0 += gv.x; g1 += gv.y; u0 += uv.x; u1 += uv.y;
                  }
#ifdef MOE_WPW_FSW
                  if constexpr (FSWC) {
                    float e0, e1, r0, r1;
                    if constexpr (KW == 1) {  // (one k-warp: the staged values themselves, no adds into zeros)
                      const float* rr = stg + tok * SP + row;
                      const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
                      g0 = gv.x; g1 = gv.y; u0 = uv.x; u1 = uv.y;
                    }
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(g0 * gke));
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(g1 * gke));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(1.f + e0));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(1.f + e1));
                    return (u32)f2bf((g0 * u0) * (gs2 * r0)) | ((u32)f2bf((g1 * u1) * (gs2 * r1)) << 16);
                  }
#endif
                  g0 *= gsc; g1 *= gsc; u0 *= gsc; u1 *= gsc;
                  return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
                };
                if (HASWG && ntl >= WGMIN) {
                  // the down GEMM runs this tile on wgmma: per 64-k chunk and token, 8 swizzled 16-byte
                  // groups; group pc holds positions 8 lc .. 8 lc + 7 (lc = pc ^ token % 8), i.e. k pairs
                  // 16 e + 4 (lc / 2) + 2 (lc % 2) + {0, 1}
                  u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
                  const int nr = ZPV ? (nn + 7) & ~7 : nn;  // (MOE_ZPAD: the padding tokens' rows as zeros)
#ifdef MOE_WPW_FSW
                  // (o = t0 + k nthr: pc fixed, the (chunk, token) pair stepped by nthr / 8 <= nr tokens)
                  const int pc = t0 & 7, rst = nthr >> 3;
                  int c64l = (t0 >> 3) / nr, tok = (t0 >> 3) - ((t0 >> 3) / nr) * nr;
                  for (; c64l < RB / 128; tok += rst, c64l += tok >= nr ? 1 : 0, tok -= tok >= nr ? nr : 0) {
#else
                  for (int o = t0; o < nr * (RB / 16); o += nthr) {
                    const int pc = o & 7, rest = o >> 3;
                    const int c64l = rest / nr, tok = rest - c64l * nr;
#endif
                    const int lc = pc ^ (tok & 7);
                    u32 h[4] = {0u, 0u, 0u, 0u};
                    if (!ZPV || tok < nn) {
#pragma unroll
                    for (int e2 = 0; e2 < 4; ++e2) {
                      const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
                      h[e2] = swiglu2(tok, 16 * (il >> 3) + (il & 7));
                    }
                    }
                    const int c64g = (RB / 128) * f.rb + c64l;
                    if constexpr (F16R) { h[0] = bf2h2(h[0]); h[1] = bf2h2(h[1]); h[2] = bf2h2(h[2]); h[3] = bf2h2(h[3]); }
                    *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
                  }
                } else {
                  // [tile][stage of KST k][T rows][XP bytes]: the down GEMM's stage arrives in one copy
                  for (int o = t0; o < nn * (RB / 16); o += nthr) {
                    const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
                    u32 h[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) h[q] = swiglu2(tok, 16 * j8 + 2 * q);
                    if constexpr (F16MSV) { h[0] = bf2h2(h[0]); h[1] = bf2h2(h[1]); h[2] = bf2h2(h[2]); h[3] = bf2h2(h[3]); }  // (MOE_F16MS)
                    const int ig = (RB / 2) * f.rb + 8 * j8;
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
                        (((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
                  }
                }
              } else {
                const float gsc = gsm[32 + f.e] * (W0SEK ? 64.f : 1.f);  // (MOE_W0_S6E)
                float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
        if constexpr (SSQ) {
                // An item over the whole k range holds its rows' final y: it also leaves, per token and
                // 64-row slot, the sum of squares of y * (1 + w), so the combine needs no row reduction.
                // A half-warp covers one slot (RB / 4 is a multiple of 16), reduced by shuffles.
                const bool full_k = (f.tile >= tsplit ? MOE_KSXE : KS2) == 1;
                const int lim = nn * (RB / 4);
#ifdef MOE_E2_EW1
                // (v914) one column group per thread when nthr == RB / 4: its post-norm weights loaded once, first
                const float4 w1h = *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * (t0 % (RB / 4)));
#endif
#if defined(MOE_E2_EUM)
#pragma unroll (NT == 2 ? 4 : 2)
#elif defined(MOE_E2_EU4)
#pragma unroll 4
#elif defined(MOE_E2_EU2)
#pragma unroll 2
#endif
                for (int o0 = 0; o0 < lim; o0 += nthr) {
                  const int o = o0 + t0;
                  const bool live = o < lim;
                  const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
                  float sq = 0.f;
                  if (live) {
                    float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
                    for (int k2 = 1; k2 < KW; ++k2) {
                      const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
                      v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
                    }
                    v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
                    if (full_k) {
                      v = bf_round4(v);
                      st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
                    } else {
#ifdef MOE_E2_KRS
                      if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NOEV)  // (v891) the piece adds into the pair's one row of ykz[ypar]
                        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(P.ypart + ((size_t)e2yp * MAXP + f.p0 + tok) * 4096 + f.rb * RB + 4 * r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
                      else
#endif
                      *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
                    }
                    if (full_k) {
#ifdef MOE_E2_EW1
                      const float4 w = (nthr == RB / 4) ? w1h : *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);
#elif defined(MOE_E2_EWG)
                      const float4 w = __ldg(reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4));  // (v914: read-only path)
#elif defined(MOE_E2_EWG2)
                      const float4 w = NT == 2 ? __ldg(reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4))  // (v915)
                                               : *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);
#elif defined(MOE_E2_EWZ)
                      const float4 w = make_float4(1.f, 1.f, 1.f, 1.f);  // (v914 TIMING BOUND: no post-norm weight load)
#else
                      const float4 w = *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);
#endif
                      const float a = v.x * w.x, b = v.y * w.y, c = v.z * w.z, d = v.w * w.w;
                      sq = a * a + b * b + c * c + d * d;
                    }
                  }
                  if (full_k) {
#pragma unroll
                    for (int s2 = 8; s2 > 0; s2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s2);
                    if (live && (lane & 15) == 0) P.ssq[(size_t)(f.p0 + tok) * 64 + (f.rb * RB + 4 * r4) / 64] = sq;
                  }
                }
        } else {
                const bool full_k = (f.tile >= tsplit ? MOE_KSXE : KS2) == 1;
#ifdef MOE_WZ_EHOIST
                // (v694) the full-k loop on its own (as v655 compiles it); split pieces take the loop below
                if (full_k) {
                  for (int o = t0; o < nn * (RB / 4); o += nthr) {
                    const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
                    float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
                    for (int k2 = 1; k2 < KW; ++k2) {
                      const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
                      v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
                    }
                    v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
                    st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
                  }
                } else
#endif
                for (int o = t0; o < nn * (RB / 4); o += nthr) {
                  const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
                  float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
                  for (int k2 = 1; k2 < KW; ++k2) {
                    const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
                    v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
                  }
                  v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
                  if (full_k) st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
#ifdef MOE_KRED
                  else if (MOE_KREDV)  // (v652) added into the pair's one accumulator row
                    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#endif
                  else *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
                }
        }
              }
        };
        if constexpr (SEPIC) {
#ifndef MOE_E2_NOFIX
          if constexpr (EARLY && KSX > KS2) {
#else
          if constexpr (false) {  // (code-cost bisection only: valid without split items)
#endif
            // (v657 / v800) with the early start warps 8-11 skip the routing: a k-split build needs the split tile here
            // (KSX == KS2 builds never read it: every down item is full k)
            if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
            __syncwarp();
            tsplit = scal[4];
          }
#ifdef MOE_E2_KRS
          if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NOEV) {
            // (v891) zero the rows the previous (4,1,1) call added into (ykz[1 - ypar]): this CTA's slice
            e2yp = scal[11];
            const int r0 = __ldcg(P.ctr + PAR_WORD + 2 + 2 * (1 - e2yp)), r1 = __ldcg(P.ctr + PAR_WORD + 3 + 2 * (1 - e2yp));
            if (r1 > r0) {
              float4* z = reinterpret_cast<float4*>(P.ypart + ((size_t)(1 - e2yp) * MAXP + r0) * 4096);
              const int nz = (r1 - r0) * 1024;
              const int zb = nz * (int)blockIdx.x / (int)gridDim.x, ze = nz * ((int)blockIdx.x + 1) / (int)gridDim.x;
              for (int i = zb + et; i < ze; i += 64) z[i] = make_float4(0.f, 0.f, 0.f, 0.f);
            }
          }
#endif
          unsigned char* sepi0 = NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384;
          for (int qe = 0;; ++qe) {
            const int b = qe % SEPN;
            const unsigned char* sb = sepi0 + b * SEPB;
            mbar_sleep_h<MOE_WPS_ESUS>(smem_addr(&aq_full[b]), (qe / SEPN) & 1);
            const StageInfo f = W0RHK ? reinterpret_cast<const StageInfo*>(stages - 1024)[qe & 3] : *reinterpret_cast<const StageInfo*>(sb + SEPR);
            const int j = qe % NSIG;
            if (f.item >= 0) {
#ifdef MOE_E2T
              if (lane == 0 && f.phase >= 2) E2TM(f.tile, 6);
#endif
              epi_stores(f, reinterpret_cast<const float*>(sb), et, 64);
              __syncwarp();
#ifdef MOE_E2T
              if (lane == 0 && f.phase >= 2) E2TM(f.tile, 1);
#endif
              if (lane == 0) mbar_arrive(smem_addr(&aq_full[2 + b]));  // (the buffer is read)
              if (et == 0) {
                mbar_sleep(smem_addr(&sfree[j]), ((qe / NSIG) & 1) ^ 1);
                sinfo[j] = make_int2(f.phase, f.phase == 1 ? f.tile * 16 + f.rb * RB / 512 : f.tile);
              }
            } else if (et == 0) {
              mbar_sleep(smem_addr(&sfree[j]), ((qe / NSIG) & 1) ^ 1);
              sinfo[j] = make_int2(-1, 0);
            }
            __syncwarp();
            if (lane == 0) mbar_arrive_n(smem_addr(&epi[j]), 4);
            if (f.item < 0) break;
          }
          if (lane == 0) E2C(8 + warp - 10);
          return;
        }
        int q_sig = 0;
#ifdef MOE_WPA_TMP
        u32 tmc_ph = 0u;  // (v719: the bulk copy mbarrier's phase)
#ifdef MOE_WPA_TMG2
        u32 tmc_ph2 = 0u;  // (v981: the room's second half's mbarrier)
#endif
#endif
        for (int qe = 0;; ++qe) {
          mbar_sleep(smem_addr(&aq_full[qe % NS]), (qe / NS) & 1);
          const int sl = aq_slot[qe % NS];
          const int j = q_sig % NSIG;
          if (sl >= 0) {
            const StageInfo f = info[sl];
#ifdef MOE_WPA_ET
            if (et == 0 && qe < 64) P.ctr[MOE_WPA_ETB + (blockIdx.x * 64 + qe) * 8] = f.phase | (((f.n + 7) >> 3) << 8) | (f.n << 16);
            MOE_WET(1);
#endif
#if defined(MOE_IT_BH) || defined(MOE_IT_BE)
#ifndef MOE_IT_BHM
#define MOE_IT_BHM 3
#endif
            const bool itbh = ITK && ((MOE_IT_BHM >> (f.phase - 1)) & 1);  // (MOE_IT_BHM: which items)
            if (itbh) {  // (WP-IT timing bounds: the held slot released at the wake)
              __syncwarp();
              if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);
              else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
            }
#endif
#ifdef MOE_IT2_BH
            constexpr bool it2bh = IT2K;  // (MOE_IT2_BH, timing only: the held slot released at the wake)
            if constexpr (it2bh) {
              __syncwarp();
              if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);
              else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
            }
#endif
#ifdef MOE_IT_BE
            if constexpr (ITK) {} else
#endif
#ifdef MOE_IT_DB
            if (ITD && f.phase == 2 && (f.tile >= tsplit ? MOE_KSXE : KS2) == 1) {
              // (MOE_IT_DB) BF16 y rows staged by the consumers: one bulk copy per token, release after the reads
              const unsigned char* sbf = stages + sl * STAGE + (ITX && f.n <= 16 ? ITXOFF : 0);
              for (int tok = et; tok < f.n; tok += 64)
                asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], 512;"
                             :: "l"(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB), "r"(smem_addr(sbf + tok * 528)) : "memory");
              asm volatile("cp.async.bulk.commit_group;" ::: "memory");
              asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
              __syncwarp();
              if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);  // (this warp's copies have read the slot)
              else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);
              asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");  // (the writes complete before the item's signal)
            } else
#endif
#ifdef MOE_WPA_TMP
            if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V) {
              // (v719) the first nb tokens by the bulk copy past the ring, the rest straight from the slot meanwhile
              unsigned char* const wbuf = stages + NS * STAGE + (ZPV ? 1024 : 0);
              constexpr int SP = RB + 4;
              const float* const stg = reinterpret_cast<const float*>(stages + sl * STAGE + (ITX && f.n <= 16 ? ITXOFF : 0) + (IT2X && f.n <= 8 ? IT2XOFF : 0));
              // gate/up epilogue (FSW math, as epi_stores) of tokens [tlo, thi) from FP32 rows at src
              auto wpa_g1 = [&](const StageInfo& f, const float* src, int tlo, int thi) {
                const int nn = f.n, ntl = (nn + 7) >> 3;
#ifdef MOE_HELP_ED
                if constexpr (HKMV) {
                  // (WP-HELP MOE_HELP_ED) the same elements per thread and the same math, strength-reduced
#ifdef MOE_IT_S6E
                  const float gsc = gsm[f.e] * (ITE ? 64.f : 1.f);
#else
                  const float gsc = gsm[f.e];
#endif
                  const float gke = -1.4426950408889634f * gsc;
                  const float gs2 = gsc * gsc;
                  auto sw2 = [&](const float* rr) -> u32 {  // rows rr[0], rr[1] (gate) and rr[8], rr[9] (up)
                    const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
                    const float g0 = gv.x, g1 = gv.y, u0 = uv.x, u1 = uv.y;
                    float e0, e1, r0, r1;
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(g0 * gke));
                    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(g1 * gke));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(1.f + e0));
                    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(1.f + e1));
                    return (u32)f2bf((g0 * u0) * (gs2 * r0)) | ((u32)f2bf((g1 * u1) * (gs2 * r1)) << 16);
                  };
                  if (HASWG && ntl >= WGMIN) {
                    // wgmma layout: thread (t8, pc) takes tokens tlo + t8 + 8 i of both 64-k chunks; lc = pc ^ (tok & 7) is
                    // fixed, so the 4 rows of a 16-byte group are 128 c + 32 e2 + 16 (lc >> 2) + (2 lc & 7)
                    static_assert(RB / 128 == 2, "MOE_HELP_ED: two 64-k chunks per item");
                    u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
                    const int nr = ZPV ? (nn + 7) & ~7 : nn;
                    const int th = min(thi, nr);
                    const int pc = et & 7, tk0 = tlo + (et >> 3);
                    const int lc = pc ^ (tk0 & 7);
                    const int rb0 = 16 * (lc >> 2) + ((2 * lc) & 7);
#pragma unroll 1
                    for (int c64l = 0; c64l < 2; ++c64l) {
                      const float* s = src + tk0 * SP + 128 * c64l + rb0;
                      uint4* d = reinterpret_cast<uint4*>(dt + ((size_t)((RB / 128) * f.rb + c64l) * T + tk0) * 64 + pc * 8);
                      for (int tok = tk0; tok < th; tok += 8, s += 8 * SP, d += 64) {
                        u32 h[4] = {0u, 0u, 0u, 0u};
                        if (!ZPV || tok < nn) {
#pragma unroll
                          for (int e2 = 0; e2 < 4; ++e2) h[e2] = sw2(s + 32 * e2);
                        }
                        *d = make_uint4(h[0], h[1], h[2], h[3]);
                      }
                    }
                  } else {
                    // [tile][stage of KST k][T rows][XP bytes]: thread (t4, j8) takes tokens tlo + t4 + 4 i
                    static_assert(RB / 16 == 16, "MOE_HELP_ED: 16 groups of 8 intermediates per item row");
                    const int te = min(thi, nn);
                    const int j8 = et & 15, tk0 = tlo + (et >> 4);
                    const int ig = (RB / 2) * f.rb + 8 * j8;
                    const float* s = src + tk0 * SP + 16 * j8;
                    unsigned char* d = reinterpret_cast<unsigned char*>(P.inter) + (((size_t)f.tile * (16 / KW) + ig / KST) * T + tk0) * XP + (ig % KST) * 2;
                    for (int tok = tk0; tok < te; tok += 4, s += 4 * SP, d += 4 * XP) {
                      u32 h[4];
#pragma unroll
                      for (int q = 0; q < 4; ++q) h[q] = sw2(s + 2 * q);
                      *reinterpret_cast<uint4*>(d) = make_uint4(h[0], h[1], h[2], h[3]);
                    }
                  }
                  return;
                }
#endif
#ifdef MOE_IT_S6E
                const float gsc = gsm[f.e] * (ITE ? 64.f : 1.f);  // (MOE_IT_S6E: MOE_S6O's x64 here)
#else
                const float gsc = gsm[f.e];
#endif
                const float gke = -1.4426950408889634f * gsc;  // (exp(-g gsc) = 2^(g gke))
                const float gs2 = gsc * gsc;
                auto ld2 = [&](int tok, int row) -> u32 {  // rows row, row + 1 (gate) and + 8 (up)
                  const float* rr = src + tok * SP + row;
                  const float2 gv = *reinterpret_cast<const float2*>(rr), uv = *reinterpret_cast<const float2*>(rr + 8);
                  const float g0 = gv.x, g1 = gv.y, u0 = uv.x, u1 = uv.y;
                  float e0, e1, r0, r1;
                  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e0) : "f"(g0 * gke));
                  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e1) : "f"(g1 * gke));
                  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r0) : "f"(1.f + e0));
                  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r1) : "f"(1.f + e1));
                  return (u32)f2bf((g0 * u0) * (gs2 * r0)) | ((u32)f2bf((g1 * u1) * (gs2 * r1)) << 16);
                };
                if (HASWG && ntl >= WGMIN) {
                  // (the down GEMM's wgmma layout: per 64-k chunk and token, 8 swizzled 16-byte groups)
                  u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
                  const int nr = ZPV ? (nn + 7) & ~7 : nn;
                  const int len = min(thi, nr) - tlo;
                  const int pc = et & 7;
                  for (int o = et; o < len * (RB / 16); o += 64) {
                    const int rest = o >> 3, c64l = rest >= len ? 1 : 0, tok = tlo + rest - (c64l ? len : 0);  // (RB / 128 = 2)
                    const int lc = pc ^ (tok & 7);
                    u32 h[4] = {0u, 0u, 0u, 0u};
                    if (!ZPV || tok < nn) {
#pragma unroll
                      for (int e2 = 0; e2 < 4; ++e2) {
                        const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
                        h[e2] = ld2(tok, 16 * (il >> 3) + (il & 7));
                      }
                    }
                    const int c64g = (RB / 128) * f.rb + c64l;
                    *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
                  }
                } else {
                  // [tile][stage of KST k][T rows][XP bytes]
                  const int te = min(thi, nn);
                  for (int o = et + tlo * (RB / 16); o < te * (RB / 16); o += 64) {
                    const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
                    u32 h[4];
#pragma unroll
                    for (int q = 0; q < 4; ++q) h[q] = ld2(tok, 16 * j8 + 2 * q);
                    const int ig = (RB / 2) * f.rb + 8 * j8;
                    *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
                        (((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
                  }
                }
              };
              // down epilogue (the non-SSQ store loop of epi_stores) of tokens [tlo, thi)
              auto wpa_g2 = [&](const StageInfo& f, const float* src, int tlo, int thi) {
#ifdef MOE_IT_S6E
                const float gsc = gsm[32 + f.e] * (ITE ? 64.f : 1.f);  // (MOE_IT_S6E: MOE_S6O's x64 here)
#else
                const float gsc = gsm[32 + f.e];
#endif
                const bool full_k = (f.tile >= tsplit ? MOE_KSXE : KS2) == 1;
                float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
                const int te = min(thi, f.n);
#ifdef MOE_HELP_ED
                if constexpr (HKMV) {
                  // (WP-HELP MOE_HELP_ED) thread et keeps its 4 rows 4 et .. 4 et + 3 (RB / 4 == 64 threads) for tokens tlo ..
                  static_assert(RB / 4 == 64, "MOE_HELP_ED: one float4 column per epilogue thread");
                  const float* s = src + tlo * SP + 4 * et;
                  if (full_k) {
                    u16* d = P.yh + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et;
                    for (int tok = tlo; tok < te; ++tok, s += SP, d += 4096) {
                      float4 v = *reinterpret_cast<const float4*>(s);
                      v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
                      const u32 lo = (u32)f2bf(v.x) | ((u32)f2bf(v.y) << 16), hi = (u32)f2bf(v.z) | ((u32)f2bf(v.w) << 16);
                      asm volatile("st.global.v2.b32 [%0], {%1, %2};" :: "l"(d), "r"(lo), "r"(hi) : "memory");
                    }
                  } else {
#ifdef MOE_KRED
                    float* yr = MOE_KREDV ? P.ypart + (size_t)(f.p0 + tlo) * 4096 + f.rb * RB + 4 * et : yb + (size_t)tlo * 4096 + 4 * et;
#else
                    float* yr = yb + (size_t)tlo * 4096 + 4 * et;
#endif
                    for (int tok = tlo; tok < te; ++tok, s += SP, yr += 4096) {
                      float4 v = *reinterpret_cast<const float4*>(s);
                      v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
                      if (false) {}
#ifdef MOE_KRED
                      else if (MOE_KREDV)
                        asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                     :: "l"(yr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#endif
                      else *reinterpret_cast<float4*>(yr) = v;
                    }
                  }
                  return;
                }
#endif
                if (full_k) {  // (as MOE_WZ_EHOIST: the full-k loop on its own)
                  for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
                    const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
                    float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
                    v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
                    st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
                  }
                } else
                for (int o = et + tlo * (RB / 4); o < te * (RB / 4); o += 64) {
                  const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
                  float4 v = *reinterpret_cast<const float4*>(src + tok * SP + 4 * r4);
                  v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
                  if (false) {}
#ifdef MOE_KRED
                  else if (MOE_KREDV)
                    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                                 :: "l"(P.ypart + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#endif
                  else *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
                }
              };
              int nn = f.n;
              if constexpr (TMKB(2)) asm volatile("" : "+r"(nn));
              const int nb = min(nn, (int)(MOE_F32T));
              const u32 bytes = (u32)(nb * (SP * 4));
              const u32 cb = smem_addr(wbuf + MOE_WPA_BUFB - 16);
              group_sync(MOE_WPA_EB, 64);  // (both epilogue warps are done reading the previous copy)
#ifdef MOE_IT_GC
              const bool itgc = ITG && nn <= MOE_IT_GCN;
              if (itgc) {
                // (MOE_IT_GC) tokens [0, nb) to the room by generic loads / stores: no async-proxy read of the staging
                const float4* s4 = reinterpret_cast<const float4*>(stg);
                float4* d4 = reinterpret_cast<float4*>(wbuf);
                for (int i = et; i < nb * (SP / 4); i += 64) d4[i] = s4[i];
                // (the room's generic writes ordered before a later item's bulk copy into the room: async-proxy WAW)
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                group_sync(MOE_WPA_EB, 64);  // (every read of the slot has returned; the room's rows are written)
              }
#else
              constexpr bool itgc = false;
#endif
#ifdef MOE_WPA_TMG
              [[maybe_unused]] float* gscr = reinterpret_cast<float*>(const_cast<u32*>(P.w2h)) + (size_t)blockIdx.x * (MOE_WPA_GSCR / 4);
              if constexpr (TMKB(4)) asm volatile("" : "+l"(gscr));
#endif
#ifdef MOE_HELP_EL
              const int eld = HKMV ? ((q_sig & 1) << 5) : 0;  // (MOE_HELP_EL: this item's lead thread, warp 10 / 11 lane 0)
#else
              constexpr int eld = 0;
#endif
              if (et == eld && !itgc) {
                mbar_arrive_tx(cb, bytes);
                asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(smem_addr(wbuf)), "r"(smem_addr(stg)), "r"(bytes), "r"(cb) : "memory");
#ifdef MOE_WPA_TMG
                if (MOE_TMGV && nn > nb) {
                  // (v980) tokens nb .. nn - 1 to the scratch by bulk stores (chunks of nb rows), then their source reads
                  if (TMKB(6) && nn - nb <= nb) {
                    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                 :: "l"(gscr), "r"(smem_addr(stg + nb * SP)), "r"((u32)((nn - nb) * (SP * 4))) : "memory");
                  } else if constexpr (TMKB(1)) {
#pragma unroll 1
                    for (int t0 = nb; t0 < nn; t0 += nb) {
                      const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
                      asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                   :: "l"(gscr + (size_t)(t0 - nb) * SP), "r"(smem_addr(stg + t0 * SP)), "r"(cbytes) : "memory");
                    }
                  } else
                  for (int t0 = nb; t0 < nn; t0 += nb) {
                    const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
                    asm volatile("cp.async.bulk.global.shared::cta.bulk_group [%0], [%1], %2;"
                                 :: "l"(gscr + (size_t)(t0 - nb) * SP), "r"(smem_addr(stg + t0 * SP)), "r"(cbytes) : "memory");
                  }
                  asm volatile("cp.async.bulk.commit_group;" ::: "memory");
                  asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
                }
#endif
              }
              if constexpr (MOE_TMGV) {
                if (nn > nb) group_sync(MOE_WPA_EB, 64);  // (warp 10 lane 0's bulk stores have read the slot)
                if constexpr (TMKB(3)) {  // (code presence: v1507's direct-from-slot call, never taken)
                  if (P.M < 0 && nn > nb) {
                    if (f.phase == 1) wpa_g1(f, stg, nb, 1 << 20);
                    else wpa_g2(f, stg, nb, 1 << 20);
                  }
                }
              } else {
              if (nn > nb) {
                if (f.phase == 1) wpa_g1(f, stg, nb, 1 << 20);
                else wpa_g2(f, stg, nb, 1 << 20);
              }
              }
              if (!itgc) {
              mbar_wait(cb, tmc_ph);
              tmc_ph ^= 1u;
              }
              MOE_WET(2);
              __syncwarp();
#ifdef MOE_IT_BH
              if (itbh) {} else
#endif
#ifdef MOE_IT2_BH
              if constexpr (it2bh) {} else
#endif
              if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);  // (MOE_WPN_NBAR: the 2 epilogue warps + the producer)
              else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);  // (two warps: the slot's 8 arrivals)
              MOE_WET(3);
              const float* cpy = reinterpret_cast<const float*>(wbuf);
#ifdef MOE_WPA_TMG2
              if (MOE_TMGV && nn > nb) {
                // (v981) halves of hn rows: half h holds tokens [bh, bh + ch); after a half is run, it reloads the next chunk
                const int hn = nb / 2;
                const u32 cb2 = smem_addr(wbuf + MOE_WPA_BUFB - 8);
                if (et == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");  // (the stores' writes are complete)
                int bq0 = 0, cq0 = hn, bq1 = hn, cq1 = nb - hn, nxt = nb;
                bool wq0 = false, wq1 = false;
                for (int h = 0;; h ^= 1) {
                  const int bh = h ? bq1 : bq0, ch = h ? cq1 : cq0;
                  if (ch <= 0) break;
                  if (h ? wq1 : wq0) {
                    if (h) { MOE_TMGW(cb2, tmc_ph2); tmc_ph2 ^= 1u; } else { MOE_TMGW(cb, tmc_ph); tmc_ph ^= 1u; }
                  }
                  const float* hs = cpy + (size_t)(h * hn - bh) * SP;  // (token bh at the half's first row)
                  if (f.phase == 1) wpa_g1(f, hs, bh, bh + ch);
                  else wpa_g2(f, hs, bh, bh + ch);
                  group_sync(MOE_WPA_EB, 64);  // (half h is read by both warps)
                  int nc2 = 0;
                  if (nxt < nn) {
                    nc2 = min(hn, nn - nxt);
                    if (et == 0) {
                      const u32 hb = h ? cb2 : cb;
                      mbar_arrive_tx(hb, (u32)(nc2 * (SP * 4)));
                      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                                   :: "r"(smem_addr(cpy + (size_t)h * hn * SP)), "l"(gscr + (size_t)(nxt - nb) * SP), "r"((u32)(nc2 * (SP * 4))), "r"(hb) : "memory");
                    }
                  }
                  if (h) { bq1 = nxt; cq1 = nc2; wq1 = nc2 > 0; } else { bq0 = nxt; cq0 = nc2; wq0 = nc2 > 0; }
                  nxt += nc2;
                }
              } else
#endif
#ifdef MOE_WPA_TMG
              if constexpr (MOE_TMGV && TMKB(0)) {
                // (WP-CGS TMK 1) the room's chunk and the reloaded chunks through one call site
                for (int t0 = 0;; t0 += nb) {
                  const float* ck = cpy - (size_t)t0 * SP;  // (row t0 of the token numbering at the room's start)
                  if (f.phase == 1) wpa_g1(f, ck, t0, t0 + nb);
                  else wpa_g2(f, ck, t0, t0 + nb);
                  if (t0 + nb >= nn) break;
                  if (t0 == 0 && et == 0) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");  // (the stores' writes are complete)
                  const int t1 = t0 + nb;
                  const u32 cbytes = (u32)(min(nb, nn - t1) * (SP * 4));
                  group_sync(MOE_WPA_EB, 64);  // (the room is read by both warps; the stores are complete)
                  if (et == 0) {
                    mbar_arrive_tx(cb, cbytes);
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                                 :: "r"(smem_addr(wbuf)), "l"(gscr + (size_t)(t1 - nb) * SP), "r"(cbytes), "r"(cb) : "memory");
                  }
                  if constexpr (TMKB(5)) mbar_wait(cb, tmc_ph); else MOE_TMGW(cb, tmc_ph);
                  tmc_ph ^= 1u;
                }
              } else
#endif
              {
              if (f.phase == 1) wpa_g1(f, cpy, 0, nb);
              else wpa_g2(f, cpy, 0, nb);
              }
#ifdef MOE_WPA_TMG
#ifdef MOE_WPA_TMG2
              if constexpr (false)
#else
              if constexpr (MOE_TMGV && !TMKB(0))
#endif
              if (nn > nb) {
                // (v980) the rest back from the scratch, nb rows at a time into the room
                if (et == eld) asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");  // (the stores' writes are complete)
                for (int t0 = nb; t0 < nn; t0 += nb) {
                  const u32 cbytes = (u32)(min(nb, nn - t0) * (SP * 4));
                  group_sync(MOE_WPA_EB, 64);  // (the room is read by both warps; the stores are complete)
                  if (et == eld) {
                    mbar_arrive_tx(cb, cbytes);
                    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                                 :: "r"(smem_addr(wbuf)), "l"(gscr + (size_t)(t0 - nb) * SP), "r"(cbytes), "r"(cb) : "memory");
                  }
                  if constexpr (TMKB(5)) mbar_wait(cb, tmc_ph); else MOE_TMGW(cb, tmc_ph);
                  tmc_ph ^= 1u;
                  const float* ck = cpy - (size_t)t0 * SP;  // (row t0 of the token numbering at the room's start)
                  if (f.phase == 1) wpa_g1(f, ck, t0, t0 + nb);
                  else wpa_g2(f, ck, t0, t0 + nb);
                }
              }
#endif
            } else
#endif
            {
            epi_stores(f, reinterpret_cast<const float*>(stages + (MOE_XB0V ? 0 : sl) * STAGE), et, 64);
            MOE_WET(2);
            __syncwarp();
#ifdef MOE_IT_BH
            if (itbh) {} else
#endif
            if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sl, 96);  // (MOE_WPN_NBAR: the 2 epilogue warps + the producer)
            else if (lane == 0) mbar_arrive_n(smem_addr(&bars[NS + sl]), 4);  // (two warps: the slot's 8 arrivals)
            MOE_WET(3);
            }
            MOE_WET(4);
#ifdef MOE_HELP_P2
            if constexpr (HP2V) {
              // (MOE_HELP_P2) both epilogue warps' stores of the item, then its counter (the signaler's release)
              static_assert(!HP2V || (TILEDONE && !HSPLW), "MOE_HELP_P2: per-tile down counters, no half items");
              group_sync(MOE_WPA_EB, 64);
              if (et == 32) red_release_add(f.phase == 1 ? &cnt1[f.tile * 16 + f.rb * RB / 512] : &cnt2[f.tile], 1);
            } else
#endif
            if (et == 0) {
              mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
              sinfo[j] = make_int2(f.phase, f.phase == 1 ? f.tile * 16 + f.rb * RB / 512 : f.tile);
            }
#ifdef MOE_HELP_P2
          } else if constexpr (HP2V) {
#endif
          } else if (et == 0) {
            mbar_sleep(smem_addr(&sfree[j]), ((q_sig / NSIG) & 1) ^ 1);
            sinfo[j] = make_int2(-1, 0);
          }
#ifdef MOE_HELP_P2
          if constexpr (!HP2V) {
#endif
          __syncwarp();
          if (lane == 0) mbar_arrive_n(smem_addr(&epi[j]), 4);
#ifdef MOE_HELP_P2
          }
#endif
          ++q_sig;
          if (sl < 0) break;
        }
        if (et == 0) PRB(7);
      } else if constexpr (XW) {
        if (warp == 10) {
          // ------------------------------ activation rows (MOE_XW) ------------------------------
          const u64 pol_xw = policy_evict_last();
          bool routed = false;
          for (int it2 = 0;; ++it2) {
            const int s2 = it2 % NS;
#ifdef MOE_XW_SPIN
            if (lane == 0) mbar_wait(smem_addr(&xq[s2]), (it2 / NS) & 1);
#else
            if (lane == 0) mbar_sleep(smem_addr(&xq[s2]), (it2 / NS) & 1);
#endif
            __syncwarp();
            const int4 r0 = reinterpret_cast<const int4*>(&info[s2])[0];  // item, phase, tile, rb
            if (r0.x < 0) break;
            if (r0.y == 1) {
              const int4 r1 = reinterpret_cast<const int4*>(&info[s2])[1];  // ks, st, last, n
              const int p0 = reinterpret_cast<const int*>(&info[s2])[8];
              if (!routed) {
                if (lane == 0) mbar_sleep(smem_addr(rdy), 0);
                __syncwarp();
                routed = true;
              }
              const int kc0 = r1.y * KW;
              unsigned char* sb2 = stages + s2 * STAGE + WB + SB;
              const u32 full2 = smem_addr(&bars[s2]);
              for (int r = lane; r < r1.w; r += 32)
                bulk_g2s(smem_addr(sb2 + r * XP), P.x + (size_t)pair_tok[p0 + r] * 4096 + kc0 * 256, KST * 2, full2, pol_xw);
            }
          }
        }
      }
      return;
    }
#ifdef MOE_HELP_PSW
  if (warp == (HPSW ? 9 : 8)) {
#else
  if (warp == 8) {
#endif
    // ------------------------------ producer ------------------------------
    SSM(8)
#ifdef MOE_WP32_FST
    if constexpr (MOE_FSTV && MOE_FSTDV) {  // (v834 MOE_WP32_FSTD: after the warpgroup's setmaxnreg.dec)
        wp32_fst(bm, P.w13, P.s13, P.x, M, reinterpret_cast<unsigned char*>(info), smem_addr(stages), smem_addr(bars),
                 (int)blockIdx.x, NRB1, NS, STAGE, WB, SB, SRG, RGS, XP, HASWG ? 8 * (WGMIN - 1) : 32, 0
  #ifdef MOE_WP32_TR
                 , P.ctr + 32768 + blockIdx.x * 512 + 456
  #endif
#ifdef MOE_FT_TS
                 , reinterpret_cast<u32*>(P.ctr) + 50000 + blockIdx.x * 64
#endif
#ifdef MOE_S5R
                 , S5P ? S5CR : 0
#endif
                 );
    }
#endif
    const u64 pol_w = policy_evict_first();
    const u64 pol_x = policy_evict_last();
    const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);
    if constexpr (SSB(9)) asm volatile("" :: "r"(stage0), "r"(bars0));
#ifdef MOE_HELP_P2
#define HP_GO smem_addr(smem + 48)
#define HP_PA smem_addr(smem + 56)
#define HP_PB smem_addr(smem + 60)
#define HP_D reinterpret_cast<int4*>(smem + 64)
    if constexpr (HP2CV) { if (lane == 0) { hp_st_rel(HP_PA, -1000000); hp_st_rel(HP_PB, -1000000); } }
#endif
#ifndef MOE_NO_TMAP
    // a stage's weights and scales: one tensor-map copy each (lanes 0 and 1)
    const u64 tmap0 = reinterpret_cast<u64>(P.tmap) + (lane & 1) * 128;
    if (lane < 4) asm volatile("prefetch.tensormap [%0];" :: "l"(reinterpret_cast<u64>(P.tmap) + lane * 128) : "memory");
#endif
#ifdef MOE_TRACE
    pst[1] = (u32)clock64();
#endif
    int it = 0;
    int item = 0;
#ifdef MOE_TIMING
    u32 p_empty = 0, p_dep = 0, p_claim = 0, p_poll = 0;
    const u32 p_t0 = ctimer();
#endif
    bool gathered = false, routed = false;
#ifdef MOE_PROBE
    bool p_first = false;
#endif
    int gtile = -1;  // MOE_TGATH: the gate/up tile last known gathered
    // The first wave is static (CTA b takes item b); the queue hands out items from gridDim on.
    item = blockIdx.x;
    int early = 0;
    if (lane == 0) FTS(24);
#ifdef MOE_WP32_FST
    if (lane == 0) MOE_TR(1, 44, 0);
#endif
    int nb_le = -1000;  // (MOE_WPN_NBAR with LEAN) the stage index of the last item-ending stage
    u32 nb_held = 0;  // (MOE_WPN_NBAR) bit s: the stage last issued into slot s ends its item (the epilogue warps release it)
#ifdef MOE_TRACE
    u32 est[16];
    for (int k = 0; k < 16; ++k) est[k] = 0;
    est[12] = gtimer();
#endif
#ifndef MOE_NO_EARLY
#ifdef MOE_GEARLY2
    if constexpr (GATHER) {
      // Gathering configs: the first item's first stages' weights go out once this CTA's own
      // gather is released (that release waits for every load this SM has in flight), before the
      // wait for every CTA's gather; their activation copies follow it (in the loop).
      if (item < n1) {
        if (lane == 0) mbar_sleep(smem_addr(rdy), 0);
        __syncwarp();
        routed = true;
        const int tile = item / NRB1, rb = item - tile * NRB1;
        const int4 tl = tiles[tile];
        early = NS < ST1 ? NS : ST1;
        const bool wgt = HASWG && (tl.z + 7) / 8 >= WGMIN;
        const unsigned char* esrc = reinterpret_cast<const unsigned char*>(P.w13 + (size_t)tl.x * (8192 * 512));
        const unsigned char* essrc = P.s13 + (size_t)tl.x * (8192 * 256);
        for (int st = 0; st < early; ++st) {
          const u32 full = bars0 + st * 8;
          if (lane == 0) {
            int4* fi = reinterpret_cast<int4*>(&info[st]);
            fi[0] = make_int4(item, 1, tile, rb);
            fi[1] = make_int4(0, st, st == ST1 - 1, tl.z);
            fi[2] = make_int4(tl.y, tl.x, 0, 0);
            mbar_arrive_tx(full, WB + SB + (wgt ? 4 * ((tl.z + 7) & ~7) * 128 : tl.z * XP));
          }
          __syncwarp();
          if (lane < KW * 2) {
            const int kw = lane >> 1;
            const size_t blk = (size_t)(st * KW + kw) * 512 + rb * RGS;
            if (lane & 1) bulk_g2s(stage0 + st * STAGE + WB + kw * RGS * 256, essrc + blk * 256, RGS * 256, full, pol_w);
            else bulk_g2s(stage0 + st * STAGE + kw * RGS * 2048, esrc + blk * 2048, RGS * 2048, full, pol_w);
          }
        }
      }
    }
#endif
    if constexpr (EARLY && !GATHER && !HASWG && !SUEPV) {
      // bs 1 config: this warp works out its first item from the token ids
      // itself (same per-expert counts, index-order tiles and offsets as the routing) and issues
      // its first stages while warps 0-7 are still routing.
      u32 em = 0;
      if (lane < M) {
#ifdef MOE_FT_EIDS
        const int4 v0 = FT_EIDSV ? hv0 : reinterpret_cast<const int4*>(P.ids)[lane * 2], v1 = FT_EIDSV ? hv1 : reinterpret_cast<const int4*>(P.ids)[lane * 2 + 1];
#else
        const int4 v0 = reinterpret_cast<const int4*>(P.ids)[lane * 2], v1 = reinterpret_cast<const int4*>(P.ids)[lane * 2 + 1];
#endif
        const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int e = ev[j] - P.local_start;
          em |= (unsigned)e < 32u ? 1u << e : 0u;
        }
      }
      u32 mybm = 0;
#ifdef MOE_FT_TRP
      if constexpr (FT_TRPV) {
        // (WP-FAST MOE_FT_TRP) lane t holds token t's expert mask: a 32 x 32 bit transpose (5 shuffle rounds) gives lane
        // e the expert's token bitmap
        u32 x = em;
#pragma unroll
        for (int j = 16; j > 0; j >>= 1) {
          const u32 m = j == 16 ? 0x0000FFFFu : (j == 8 ? 0x00FF00FFu : (j == 4 ? 0x0F0F0F0Fu : (j == 2 ? 0x33333333u : 0x55555555u)));
          const u32 y = __shfl_xor_sync(0xffffffffu, x, j);
          x = (lane & j) ? ((x & ~m) | ((y >> j) & m)) : ((x & m) | ((y & m) << j));
        }
        mybm = x;
      } else
#endif
      {
#pragma unroll
      for (int e = 0; e < 32; ++e) {
        const u32 b = __ballot_sync(0xffffffffu, (em >> e) & 1u);
        if (lane == e) mybm = b;
      }
      }
      if (lane == 0) FTS(25);
      const int c = __popc(mybm), ntl = (c + T - 1) / T;
      int sc = c, stt = ntl;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        const int a = __shfl_up_sync(0xffffffffu, sc, d), b = __shfl_up_sync(0xffffffffu, stt, d);
        if (lane >= d) { sc += a; stt += b; }
      }
      const int tot_t = __shfl_sync(0xffffffffu, stt, 31);
      const int ft_e = stt - ntl, off_e = sc - c;
      if (item < NRB1 * tot_t) {
        const int tile = item / NRB1, rb = item - tile * NRB1;
        const u32 own = __ballot_sync(0xffffffffu, ntl > 0 && ft_e <= tile && tile < ft_e + ntl);
        const int e = __ffs(own) - 1;
        const int c_e = __shfl_sync(0xffffffffu, c, e), ft = __shfl_sync(0xffffffffu, ft_e, e);
        const int p0 = __shfl_sync(0xffffffffu, off_e, e) + (tile - ft) * T;
        const u32 bme = __shfl_sync(0xffffffffu, mybm, e);
        const int kt = tile - ft, n = min(T, c_e - kt * T);
        const int r = (lane < M && ((bme >> lane) & 1u)) ? __popc(bme & ((1u << lane) - 1u)) - kt * T : -1;
#ifndef MOE_EARLY_NS
#define MOE_EARLY_NS 99
#endif
        // (MOE_EARLY_NS: stages issued ahead of the routing, fewer than the ring flood HBM less)
        if (lane == 0) FTS(26);
        early = min(min(NS, ST1), MOE_EARLY_NS);
        const unsigned char* esrc = reinterpret_cast<const unsigned char*>(P.w13 + (size_t)e * (8192 * 512));
        const unsigned char* essrc = P.s13 + (size_t)e * (8192 * SRG);  // (v194: SRG, the 6-bit scales' 192 B per row group too)
        for (int st = 0; st < early; ++st) {
          const u32 full = bars0 + st * 8;
          if (lane == 0) {
            int4* fi = reinterpret_cast<int4*>(&info[st]);
            fi[0] = make_int4(item, 1, tile, rb);
            fi[1] = make_int4(0, st, st == ST1 - 1, n);
            fi[2] = make_int4(p0, e, 0, 0);
#ifdef MOE_S5R
            mbar_arrive_tx(full, WB + (S5P ? SB5 + (st == 0 ? S5CR : 0) : SB) + n * KST * 2);  // (MOE_S5R: 5-bit blocks)
#else
            mbar_arrive_tx(full, WB + SB + n * KST * 2);
#endif
          }
          __syncwarp();
#ifdef MOE_TRACE
          __syncwarp();
          if (st < 4) est[st * 3] = gtimer();
#endif
#ifndef MOE_NO_TMAP
          if (lane < 2) tma_4d(stage0 + st * STAGE + (lane ? WB : 0), tmap0, 0, rb * RGS, st * KW, e, full, pol_w);
#else
          if constexpr (WBLKC) {
#ifdef MOE_S5R
            if (lane == 0) {
              if constexpr (S5P) bulk_g2s(stage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * WBS5, WB + SB5 + (st == 0 ? S5CR : 0), full, pol_w);
              else bulk_g2s(stage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, pol_w);
            }
#else
            if (lane == 0) bulk_g2s(stage0 + st * STAGE, P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + st) * (WB + SB), WB + SB, full, pol_w);
#endif
          } else
          if (lane < KW * 2) {
            const int kw = lane >> 1;
            const size_t blk = (size_t)(st * KW + kw) * 512 + rb * RGS;
            if (lane & 1) bulk_g2s(stage0 + st * STAGE + WB + kw * RGS * SRG, essrc + blk * SRG, RGS * SRG, full, pol_w);
            else bulk_g2s(stage0 + st * STAGE + kw * RGS * 2048, esrc + blk * 2048, RGS * 2048, full, pol_w);
          }
#endif
#ifdef MOE_TRACE
          __syncwarp();
          if (st < 4) est[st * 3 + 1] = gtimer();
#endif
          if (r >= 0 && r < n)
            bulk_g2s(stage0 + st * STAGE + WB + SB + r * XP, P.x + (size_t)lane * 4096 + st * KW * 256, KST * 2, full, pol_x);
#ifdef MOE_FT_TS
          __syncwarp();
          if (lane == 0 && st < 2) FTS(27 + st);
#endif
#ifdef MOE_TRACE
          __syncwarp();
          if (st < 4) est[st * 3 + 2] = gtimer();
#endif
        }
#ifdef MOE_FT_E4
        if constexpr (FT_E4V && WBLKC) {
          // (WP-FAST MOE_FT_E4) the consumers may start (eis), then stages early .. n - 1 of the first item in a
          // __noinline__ call (inlined, any form re-allocated the consumer stage loops)
          __syncwarp();
          if (lane == 0) { mbar_arrive(smem_addr(eis)); FTS(29); }
          const int ft_e2 = min(min(NS, ST1), FT_E4N);
#ifdef MOE_S5R
          const u32 ft_wbs = S5P ? WBS5 : WB + SB, ft_wby = S5P ? WB + SB5 : WB + SB;
#else
          const u32 ft_wbs = WB + SB, ft_wby = WB + SB;
#endif
          if (ft_e2 > early)
            ft_e4x(reinterpret_cast<int*>(info), stage0, bars0, P.wb13 + (size_t)(e * NRB1 + rb) * ST1 * ft_wbs, ft_wbs, ft_wby,
                   P.x + (size_t)lane * 4096, r >= 0 && r < n ? WB + SB + r * XP : 0xffffffffu, KST * 2, KW * 256, STAGE,
                   make_int4(item, tile, rb, n), p0, e, ST1, early, ft_e2, pol_w, pol_x);
          early = ft_e2 > early ? ft_e2 : early;
        }
#endif
      }
    }
#endif
#ifndef MOE_NO_EIS
    if constexpr (EARLY && !SUEPV) {  // the consumers start computing only now: their compute starved this issue
      __syncwarp();
#ifdef MOE_FT_E4
      if (!FT_E4V || early == 0)
#endif
      if (lane == 0) mbar_arrive(smem_addr(eis));
      if (!FT_E4V && lane == 0) FTS(29);
    }
#endif
    if constexpr (EARLY) {
#ifdef MOE_TRACE
      est[13] = gtimer();
#endif
      if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
      __syncwarp();
#ifdef MOE_TRACE
      est[14] = gtimer();
#endif
      if (lane == 0) FTS(30);
      ntiles = scal[0]; n1 = scal[1]; total = scal[2]; tsplit = scal[4]; psplit = scal[5];
#ifdef SU_EP
      if constexpr (SUEPV) {  // (SU_EP: the prologue issued the first SUE stages when the first item is a gate/up item)
        constexpr int SUE = (NS < ST1 ? NS : ST1) < (SU_EPN) ? (NS < ST1 ? NS : ST1) : (SU_EPN);
        early = item < n1 ? SUE : 0;
      }
#endif
      if constexpr (PARV) {  // (v195: this call's counter set, chosen during the routing)
        CB = P.ctr + scal[14] * PAR_OFF;
        head = CB; done2 = CB + 1; cnt1 = CB + 8; cnt2 = CB + 8192;
      }
    }
#ifndef MOE_PD
#define MOE_PD 0
#endif
    // L2 prefetch of the weights and scales MOE_PD stages ahead, into the next item when this one
    // ends sooner: HBM keeps streaming while the shared-memory ring is held by consumers.
    auto item_src = [&](int itm, const unsigned char*& w, const unsigned char*& sc, int& nrg, int& rbo, int& kc, int& ns) {
      int ph2, tl2, ks2, kss2;
      decode_item2(itm, ntiles, tsplit, NRB1, NRB2, KS2, KSX, ph2, tl2, rbo, ks2, kss2);
      if (ph2 == 1) { kc = 0; ns = ST1; }
      else { kc = ks2 * (16 / kss2); ns = 16 / (KW * kss2); }
      const int e2 = tiles[tl2].x;
      nrg = ph2 == 1 ? 512 : 256;
      w = reinterpret_cast<const unsigned char*>(ph2 == 1 ? P.w13 + (size_t)e2 * (8192 * 512) : P.w2 + (size_t)e2 * (4096 * 512));
      sc = ph2 == 1 ? P.s13 + (size_t)e2 * (8192 * 256) : P.s2 + (size_t)e2 * (4096 * 256);
    };
    auto prefetch_stage = [&](const unsigned char* w, const unsigned char* sc, int nrg, int rbo, int kc0) {
      for (int pc = lane; pc < KW * 2; pc += 32) {
        const int kw = pc >> 1;
        const size_t blk = (size_t)(kc0 + kw) * nrg + rbo * RGS;
        if (pc & 1) prefetch_l2(sc + blk * 256, RGS * 256);
        else prefetch_l2(w + blk * 2048, RGS * 2048);
      }
    };
#ifdef MOE_SDELAY
    // (ablation: the producer's first weight copies held back MOE_SDELAY ns: does the start matter?)
    if (lane == 0) { const u32 t0 = gtimer(); while (gtimer() - t0 < (u32)(MOE_SDELAY)) {} }
    __syncwarp();
#endif
    if constexpr (WARM) {
      // A warm-up stage first: no copies, the first item's token-group count. The consumers run the
      // real stage loop of that size once on whatever slot 0 holds, so its code is in the
      // instruction cache when the first data lands (a cold first stage measured 3-5k cycles more).
      if (item < total && early == 0) {
        int ph2, tl2, rb2, ks2, kss2;
        decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, MOE_KSXP, ph2, tl2, rb2, ks2, kss2);
        if (lane == 0) {
          int4* fi = reinterpret_cast<int4*>(&info[0]);
          fi[0] = make_int4(-2, 1, tl2, 0);
          fi[1] = make_int4(0, 0, 1, tiles[tl2].z);
          fi[2] = make_int4(0, 0, 0, 0);
          if constexpr (W0CSK && MOE_W0_CSW == 2)  // (MOE_W0_CS: the warm-up stage shifts every item's last slot by one;
            for (int i = 0; i < NS; ++i) aq_slot[i] = W0CSV(i, 1);  // written before the arrival the consumers acquire)
          mbar_arrive(smem_addr(&bars[0]));
        }
        __syncwarp();
        it = 1;
      }
    }
#ifdef MOE_WZ_WDELAY
    if constexpr (GCP) {  // (v690) no weights in flight while this CTA's gather runs and releases
      if (lane == 0) mbar_sleep(smem_addr(eis), 0);
      __syncwarp();
    }
#endif
#ifndef MOE_PNEXT
#define MOE_PNEXT 0
#endif
    // MOE_PNEXT: the next item is decoded during this one (before a mid-item slot wait, where the
    // producer is ahead anyway), so an item boundary costs a few instructions
    int pn_item = -1, pn_pack = 0;  // (phase - 1 | tile << 1 | rb << 11 | ks << 18 | kss << 24)
#ifdef MOE_XDEFER
    // MOE_XDEFER: the first stages' activation copies deferred while the gather runs, so the weights
    // of every initially free slot are issued first (they land during the gather)
    int ndq = 0, dq_it[2], dq_kc[2];
#endif
    for (;;) {
      if constexpr (SSB(17)) asm volatile("" : "+r"(it), "+r"(item));
      if (item >= total) {
        const int s = it % NS;
        const u32 ph = (it / NS) & 1;
        if constexpr (NBC) {
          if (it >= NS) nb_sync(MOE_WPN_NBID + s, (LEANC ? it - NS == nb_le : (nb_held >> s) & 1) ? 96 : 288);
#ifdef MOE_WPN_NBF
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        }
#ifdef MOE_HELP_P2
        if constexpr (HP2CV) {  // (warp 9 leaves its loop)
          if (lane == 0) { HP_D[2] = make_int4(0, 0, -1, 0); mbar_arrive(HP_GO); }
        }
#endif
        if (lane == 0) {
          if constexpr (!NBC) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
          info[s].item = -1;
          mbar_arrive(smem_addr(&bars[s]));
          if constexpr (XW) mbar_arrive(smem_addr(&xq[s]));
          PRB(6);
        }
        break;
      }
      int next;
#ifdef MOE_TRACE
      if (it == 0) pst[2] = (u32)clock64();
      if (lane == 0) MOE_TR(1, 4, item);
#endif
      // The next item, claimed ahead so its latency hides behind this item. Inline PTX: a plain
      // atomicAdd here is warp-aggregated by the compiler, whose shuffle of the result made the
      // producer wait for the round trip before issuing this item's stages.
#ifdef MOE_L2_CLD
#ifdef MOE_L2_CLDI  // (atom.inc: not warp-aggregated by ptxas, so the producer does not wait for the result at the claim)
#define MOE_L2_CLAIM() asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }" \
                   : "=r"(next) : "r"(lane), "l"(head) : "memory")
#else
#define MOE_L2_CLAIM() asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }" \
                   : "=r"(next) : "r"(lane), "l"(head) : "memory")
#endif
      if constexpr (!MOE_L2_CLDV) {
#ifndef MOE_NO_ED2
      if constexpr (KW == 2) {  // (v1111: (4,*,1) kernels; a bounded inc is not warp-aggregated by ptxas)
        asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }"
                     : "=r"(next) : "r"(lane), "l"(head) : "memory");
      } else
#endif
      asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
                   : "=r"(next) : "r"(lane), "l"(head) : "memory");
      }
#else
#ifndef MOE_NO_ED2
      if constexpr (KW == 2) {  // (v1111: (4,*,1) kernels; a bounded inc is not warp-aggregated by ptxas)
        asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.inc.u32 %0, [%2], 0x7fffffff; }"
                     : "=r"(next) : "r"(lane), "l"(head) : "memory");
      } else
#endif
      asm volatile("{ .reg .pred p; setp.eq.u32 p, %1, 0; @p atom.global.add.u32 %0, [%2], 1; }"
                   : "=r"(next) : "r"(lane), "l"(head) : "memory");
#endif
#ifdef MOE_TRACE
      if (lane == 0) MOE_TR(1, 18, item);
#endif
#if defined(MOE_WP32_TR) && !defined(MOE_TRACE)
      if (lane == 0) MOE_TR(1, 4, item);
#endif
#ifdef MOE_TRACE
      if (it == 0) pst[3] = (u32)clock64();
#endif
      int phase, tile, rb, ks, kss;
      int hh = 0;  // MOE_HSPL: 0 whole item, 1 / 2 the low / high 64-row half
      if (MOE_PNEXT && pn_item == item) {
        phase = (pn_pack & 1) + 1; tile = (pn_pack >> 1) & 1023; rb = (pn_pack >> 11) & 127; ks = (pn_pack >> 18) & 63; kss = pn_pack >> 24;
      } else if constexpr (MOE_KSXP == KS2) {
        int idx;
        decode_item(item, ntiles, NRB1, NRB2 * KS2, phase, tile, idx);
        if (phase == 1) { rb = idx; ks = 0; kss = 1; } else { rb = idx / KS2; ks = idx - rb * KS2; kss = KS2; }
#ifdef MOE_HSPL
        if (HSPLP && phase == 2 && nhs > 0) {
          const int j = item - n1, fw = total - n1 - 2 * nhs;  // whole down items, then halves
          if (j >= fw) {
            const int jj = fw + ((j - fw) >> 1);
            tile = jj / NRB2; rb = jj - tile * NRB2; hh = 1 + ((j - fw) & 1);
          }
        }
#endif
      } else {
        decode_item2(item, ntiles, tsplit, NRB1, NRB2, KS2, MOE_KSXP, phase, tile, rb, ks, kss);
      }
#ifdef MOE_WZ_SDEC
      const int nst = phase == 1 ? ST1 : (HSPLP && hh ? 4 : (kss == MOE_KSXP ? 16 / (KW * MOE_KSXP) : 16 / (KW * KS2)));
#else
      const int nst = phase == 1 ? ST1 : (HSPLP && hh ? 4 : 16 / (KW * kss));
#endif
#ifdef MOE_L2_CLD
      // (WP-L2) late claim: stage ccl of this item claims the next one (<= 0: here, as before); one register, 1 << 20 once claimed
      int ccl = MOE_L2_CLDV && nst >= MOE_L2_CLMIN ? nst - 1 - (MOE_L2_CLD) : 0;
      if constexpr (MOE_L2_CLDV) { if (ccl <= 0) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
#endif
#ifdef MOE_TRACE
      if (it == 0) pst[4] = (u32)clock64();
#endif
      const int4 tl = tiles[tile];
      const int e = tl.x, p0 = tl.y, n = tl.z;
      const int nrg_tot = phase == 1 ? 512 : 256;
      const bool f16t = F16R && HASWG && (F16MSV || (n + 7) / 8 >= WGMIN);  // (FP16 tile: the _POSH words)
      const unsigned char* wsrc = reinterpret_cast<const unsigned char*>(
          phase == 1 ? (f16t ? P.w13h : P.w13) + (size_t)e * (8192 * 512) : (f16t ? P.w2h : P.w2) + (size_t)e * (4096 * 512));
      const unsigned char* ssrc = phase == 1 ? P.s13 + (size_t)e * (8192 * SRG) : P.s2 + (size_t)e * (4096 * SRG);
#ifdef MOE_WZ_SDEC
      const int kc_item = phase == 1 ? 0 : ks * (kss == MOE_KSXP ? 16 / MOE_KSXP : 16 / KS2);
#else
      const int kc_item = phase == 1 ? 0 : ks * (16 / kss);
#endif
      // activation rows this lane copies (r = lane, lane + 32)
      const u16* xrow0 = nullptr;  // set at the item's first stage, once the pair list is ready
      const u16* xrow1 = nullptr;
      bool nx_known = false;
      const unsigned char* nw = nullptr;
      const unsigned char* nsc = nullptr;
      int nnrg = 0, nrbo = 0, nkc = 0, nns = 0;
      u32 rmask = 0;
      // This lane's piece of every stage (the weights or scales of k chunk lane / 2): a source
      // advanced by one stage's k per stage and a fixed offset in the slot. Computed once per item
      // so a stage costs the producer (which shares a scheduler with two consumer warps) a few adds.
      const int pkw = lane >> 1;
      const bool pscl = lane & 1;
      // (a half item: 4 k chunks of its 4 row groups per stage)
      const int crg = HSPLP && hh ? RGS / 2 : RGS, ckw = HSPLP && hh ? 4 : KW, crb = rb * RGS + (HSPLP && hh ? (hh - 1) * (RGS / 2) : 0);
      const unsigned char* csrc = pscl ? ssrc + ((size_t)(kc_item + pkw) * nrg_tot + crb) * SRG
                                       : wsrc + ((size_t)(kc_item + pkw) * nrg_tot + crb) * 2048;
#ifdef MOE_WPN_LEAN
      typename wpn_cond<LEANC, u32, size_t>::type cstep = (typename wpn_cond<LEANC, u32, size_t>::type)ckw * nrg_tot * (pscl ? SRG : 2048);
      u32 cdst = pscl ? WB + pkw * crg * SRG : pkw * crg * 2048;
      u32 cbytes = pscl ? crg * SRG : crg * 2048;
      // (MOE_WPN_LEAN) this lane's copy of every lean stage: lanes [0, LX0) the weights and scales (one combined block
      // with WSC), lanes LX0.. the activations (one block, or the 4 wgmma k chunks); csrc advances by cstep per stage
#undef LX0
#define LX0 (WSC ? 1 : 2)
      u32 ltx = 0;
      int lnl = 0;
      u32 lrdy = 0;  // (bit k: a lean stage at k chunk k needs no activation wait)
      if constexpr (LEANC) {
        const bool wgl = HASWG && (n + 7) / 8 >= WGMIN;
        lnl = LX0 + (wgl ? 4 : 1);
        ltx = WB + SB + (wgl ? 4 * ((n + 7) & ~7) * 128 : n * XP);
        if (LEAN3C) {
        } else if (lane >= LX0) {
          const int c = (lane - LX0) & 3;
          const unsigned char* xb = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * (16 / KW) * T * XP;
          if (wgl) {
            csrc = xb + ((size_t)(kc_item * 4 + c) * T) * 128;
            cstep = KW * 4 * T * 128; cdst = WB + SB + c * T * 128; cbytes = ((n + 7) & ~7) * 128;
          } else {
            csrc = xb + (size_t)(kc_item / KW) * T * XP;
            cstep = T * XP; cdst = WB + SB; cbytes = n * XP;
          }
        } else if constexpr (WSC) {
          const int nrx = phase == 1 ? 32 : 16;
          csrc = (phase == 1 ? P.wc13 : P.wc2) + ((size_t)(e * 16 + kc_item) * nrx + rb) * (WB + SB);
          cstep = KW * nrx * (WB + SB); cdst = 0; cbytes = WB + SB;
        }
      }
#else
      const size_t cstep = (size_t)ckw * nrg_tot * (pscl ? SRG : 2048);
      const u32 cdst = pscl ? WB + pkw * crg * SRG : pkw * crg * 2048;
      const u32 cbytes = pscl ? crg * SRG : crg * 2048;
#endif
#ifdef MOE_XDIR
      // (v651) the CTA's first item (the static first wave: item == blockIdx.x), a gate/up item of an mma.sync tile:
      // its rows from x after the pair list, no wait for the all-CTA gather
      const bool xdir = MOE_XDIRV && item == (int)blockIdx.x && phase == 1 && !(HASWG && (n + 7) / 8 >= WGMIN);
      if (xdir) {
        if (lane == 0) mbar_sleep(smem_addr(plr), 0);
        __syncwarp();
        if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
      }
#endif
#ifdef MOE_TRACE
      if (lane == 0) MOE_TR(1, 19, item);
#endif
#ifdef MOE_WPN_LEAN
      if constexpr (LEANC) lrdy = phase == 1 && gathered && !xdir ? 0xffffffffu : 0u;
#endif
#ifdef MOE_WP32_FST
      int st_first = 0;
      if (MOE_FSTV && MOE_XDIRV && item == (int)blockIdx.x && phase == 1) {  // (v836: issued by wp32_fst)
#ifdef MOE_WP32_FSTW
        if (!xdir)
          wp32_fstx(CB + 3, (int)gridDim.x, reinterpret_cast<const unsigned char*>(P.xs) + (size_t)tile * (16 / KW) * T * XP,
                    stage0, bars0, NS, STAGE, WB + SB, T, ((n + 7) & ~7) * 128);
        st_first = NS; it += NS; csrc += NS * cstep;
#else
        if (xdir) { st_first = NS; it += NS; csrc += NS * cstep; }
#endif
      }
      for (int st = st_first; st < nst; ++st, ++it) {
#else
      for (int st = 0; st < nst; ++st, ++it) {
#endif
#ifdef MOE_L2_CLD
        if constexpr (MOE_L2_CLDV) { if (st >= ccl) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
#endif
        u32 nb_was = 0;  // (MOE_WPN_NBAR) the slot's previous stage ended its item
#ifdef MOE_WPN_LEAN
        if constexpr (NBC && LEANC) {
          static_assert(!LEANC || (ST1 >= NS && 16 / (KW * MOE_KSXP) >= NS && 16 / (KW * KS2) >= NS), "LEAN: items of >= NS stages");
          nb_was = it - NS == nb_le;
          if (st == nst - 1) nb_le = it;
        } else
#endif
        if constexpr (NBC) {
          const int sh = it % NS;
          nb_was = (nb_held >> sh) & 1;
          nb_held = (nb_held & ~(1u << sh)) | ((st == nst - 1 ? 1u : 0u) << sh);
        }
        if (it < early) {  // weights issued before the routing tables (or the gather) were ready
          if constexpr (GATHER) {
            if (!gathered) {
              if (lane == 0) {
                while (ld_acquire(CB + 3) < (int)gridDim.x) {}
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              __syncwarp();
              gathered = true;
            }
            const int se = it % NS;
            const u32 fulle = bars0 + se * 8, sbe = stage0 + se * STAGE;
            const unsigned char* xre = reinterpret_cast<const unsigned char*>(P.xs) + (size_t)tile * (16 / KW) * T * XP;
            if (HASWG && (n + 7) / 8 >= WGMIN) {
              if (lane < 4)
                bulk_g2s(sbe + WB + SB + lane * T * 128, xre + ((size_t)(st * KW * 4 + lane) * T) * 128, ((n + 7) & ~7) * 128, fulle, pol_x);
            } else if (lane == 0) {
              bulk_g2s(sbe + WB + SB, xre + (size_t)st * T * XP, n * XP, fulle, pol_x);
            }
          }
          csrc += cstep;
          continue;
        }
        if (MOE_PNEXT && st == nst / 2) {
          const int nxt = (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);
          pn_item = nxt;
          if (nxt < total) {
            int p2, t2, r2, k2, q2;
            if constexpr (KSX == KS2) {
              int idx;
              decode_item(nxt, ntiles, NRB1, NRB2 * KS2, p2, t2, idx);
              if (p2 == 1) { r2 = idx; k2 = 0; q2 = 1; } else { r2 = idx / KS2; k2 = idx - r2 * KS2; q2 = KS2; }
            } else {
              decode_item2(nxt, ntiles, tsplit, NRB1, NRB2, KS2, KSX, p2, t2, r2, k2, q2);
            }
            pn_pack = (p2 - 1) | (t2 << 1) | (r2 << 11) | (k2 << 18) | (q2 << 24);
          }
        }
        const int s = it % NS;
        const u32 ph = (it / NS) & 1;
        unsigned char* sbase = stages + s * STAGE;
        const u32 full = bars0 + s * 8;
        const int kc0 = kc_item + st * (HSPLP && hh ? 4 : KW);
#if MOE_PD > 0
        if (st == 0 && item < total) {
          // this item's first stages were not prefetched when it was claimed ahead late: do them now
        }
        {
          const int sp = st + MOE_PD;
          if (sp < nst) {
            prefetch_stage(wsrc, ssrc, nrg_tot, rb, kc_item + sp * KW);
          } else {
            if (!nx_known) {
              const int nxt = (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);
              nx_known = true;
              if (nxt < total) item_src(nxt, nw, nsc, nnrg, nrbo, nkc, nns);
              else nns = 0;
            }
            if (sp - nst < nns) prefetch_stage(nw, nsc, nnrg, nrbo, nkc + (sp - nst) * KW);
          }
        }
#endif
#ifdef MOE_WPN_LEAN
        if constexpr (LEAN3C) {
#ifdef MOE_WPN_LEAN3
          // (MOE_WPN_LEAN3) the item's remaining stages, every copy from one elected lane
          const u32 lrest3 = ((1u << (nst - st)) - 1u) << kc0;
#ifdef MOE_WPN_L3P
          if (phase == 2 && ((lrdy >> kc0) & 1) == 0) {  // (the full path's poll for this stage, done here: rmask / lrdy updated)
            const bool ok = lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= 512 / RB;
            rmask = __ballot_sync(0xffffffffu, ok);
            lrdy = rmask;
            if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
            __syncwarp();
          }
#endif
          if ((lrdy & lrest3) == lrest3) {
            const bool wgl = HASWG && (n + 7) / 8 >= WGMIN;
            const int nrx = phase == 1 ? 32 : 16;
            const unsigned char* wq = (phase == 1 ? P.wc13 : P.wc2) + ((size_t)(e * 16 + kc0) * nrx + rb) * (WB + SB);
            const u32 wqs = KW * nrx * (WB + SB);
            const unsigned char* xbq = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) + (size_t)tile * (16 / KW) * T * XP;
            const unsigned char* xq = wgl ? xbq + ((size_t)(kc0 * 4) * T) * 128 : xbq + (size_t)(kc0 / KW) * T * XP;
            const u32 xqs = wgl ? KW * 4 * T * 128 : T * XP;
            const u32 xqb = wgl ? ((n + 7) & ~7) * 128 : n * XP;
            const u32 ltx3 = WB + SB + (wgl ? 4 * xqb : xqb);
            int sl = s, stl = st;
            u32 fl = full;
            u32 ph3 = ph;  // (MOE_WPN_L3M: the slot's empty-barrier parity)
            for (;;) {
#ifdef MOE_WPN_LEAN4
#ifdef MOE_L2_CLD
              const int l4e = MOE_L2_CLDV && ccl < nst - 1 ? ccl : nst - 1;  // (WP-L2: the sub-loop stops at the claim stage)
              if ((MOE_WPN_L4V || NT >= 8) && stl >= NS && stl < l4e) {
#else
              if ((MOE_WPN_L4V || NT >= 8) && stl >= NS && stl < nst - 1) {  // (steady: stage it - NS is this item's, released by the 8 consumer warps)
#endif
#ifdef MOE_HELP_P2
                if constexpr (HP2CV) {
                  // (MOE_HELP_P2) stages it0 + k, k = 0 .. cnt - 1: even k here, odd k on warp 9
#ifdef MOE_L2_CLD
                  const int cnt = l4e - stl;
#else
                  const int cnt = nst - 1 - stl;
#endif
#ifdef MOE_HELP_P2O
                  constexpr bool P2O = true;
#else
                  constexpr bool P2O = false;
#endif
                  const int it0 = it, sl0 = sl, nb2 = P2O ? cnt : cnt >> 1;  // (P2O: warp 9 always has stage k = 0)
                  if (nb2 > 0 && lane == 0) {
                    const u64 wqa = reinterpret_cast<u64>(wq), xqa = reinterpret_cast<u64>(xq);
                    HP_D[0] = make_int4((int)(u32)wqa, (int)(u32)(wqa >> 32), (int)(u32)xqa, (int)(u32)(xqa >> 32));
                    HP_D[1] = make_int4((int)wqs, (int)xqs, (int)xqb, (int)ltx3);
                    HP_D[2] = make_int4(wgl ? 1 : 0, sl0, cnt, it0);
                    mbar_arrive(HP_GO);
                  }
                  static_assert(!HP2V || NS == 3, "MOE_HELP_P2: (sk + 2) mod NS by one subtraction");
                  int sk = sl0 + (P2O ? 2 : 0);
                  if (sk >= NS) sk -= NS;
                  const unsigned char* wk = wq + (P2O ? 2 * (size_t)wqs : 0);
                  const unsigned char* xk = xq + (P2O ? 2 * (size_t)xqs : 0);
                  for (int k = P2O ? 2 : 0; k < cnt; k += P2O ? 3 : 2) {
                    if (!P2O && k >= NS) hp_wait_ge(HP_PB, it0 + k - NS);  // (stage it0 + k - NS, the slot's previous one, is warp 9's; every lane polls)
                    asm volatile("bar.sync %0, 288;" :: "r"(MOE_WPN_NBID + sk) : "memory");
                    if (elect_one()) {
                      const u32 fk = bars0 + sk * 8;
#ifdef MOE_WPN_TRACE
                      if (it0 + k < 256) { P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it0 + k) * 20] = (int)wclk(); P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it0 + k) * 20 + 19] = 0; }
#endif
                      mbar_arrive_tx(fk, ltx3);
                      const u32 sd = stage0 + sk * STAGE;
                      bulk_g2s(sd, wk, WB + SB, fk, pol_w);
                      if (wgl) {
#pragma unroll
                        for (int c = 0; c < 4; ++c) bulk_g2s(sd + WB + SB + c * T * 128, xk + c * T * 128, xqb, fk, pol_x);
                      } else {
                        bulk_g2s(sd + WB + SB, xk, xqb, fk, pol_x);
                      }
#ifdef MOE_WPN_TRACE
                      if (it0 + k < 256) P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it0 + k) * 20 + 1] = (int)wclk();
#endif
                    }
                    __syncwarp();
                    if constexpr (P2O) {
                      wk += 3 * (size_t)wqs; xk += 3 * (size_t)xqs;  // (the same slot)
                    } else {
                      if (lane == 0) hp_st_rel(HP_PA, it0 + k);
                      wk += 2 * (size_t)wqs; xk += 2 * (size_t)xqs;
                      sk += 2;
                      if (sk >= NS) sk -= NS;
                    }
                  }
                  wq += (size_t)cnt * wqs; xq += (size_t)cnt * xqs;
                  it += cnt; stl += cnt;
                  sl = sl0 + cnt;
                  while (sl >= NS) sl -= NS;
                  fl = bars0 + sl * 8;
                  if (P2O) hp_wait_ge(HP_PB, it0);  // (warp 9's stages of this sub-loop issued: this warp is the only producer again)
                  else if (nb2 > 0) hp_wait_ge(HP_PB, it0 + 2 * nb2 - 1);  // (every stage of warp 9's half issued: this warp is the only producer again)
                } else
#endif
                for (;;) {
                  asm volatile("bar.sync %0, 288;" :: "r"(MOE_WPN_NBID + sl) : "memory");
                  if (elect_one()) {
#ifdef MOE_WPN_TRACE
                    if (it < 256) { P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20] = (int)wclk(); P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 19] = 0; }
#endif
                    mbar_arrive_tx(fl, ltx3);
                    const u32 sd = stage0 + sl * STAGE;
                    bulk_g2s(sd, wq, WB + SB, fl, pol_w);
                    if (wgl) {
#pragma unroll
                      for (int c = 0; c < 4; ++c) bulk_g2s(sd + WB + SB + c * T * 128, xq + c * T * 128, xqb, fl, pol_x);
                    } else {
                      bulk_g2s(sd + WB + SB, xq, xqb, fl, pol_x);
                    }
#ifdef MOE_WPN_TRACE
                    if (it < 256) P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 1] = (int)wclk();
#endif
                  }
                  __syncwarp();
                  wq += wqs; xq += xqs;
                  ++it; ++stl;
                  if (++sl == NS) sl = 0;
                  fl = bars0 + sl * 8;
#ifdef MOE_L2_CLD
                  if (stl == l4e) break;
#else
                  if (stl == nst - 1) break;
#endif
                }
                nb_was = 0;   // (stage it - NS is this item's)
                nb_le = it;   // (the stage below ends the item)
              }
#endif
#ifdef MOE_L2_CLD
              if constexpr (MOE_L2_CLDV) { if (stl >= ccl) { MOE_L2_CLAIM(); ccl = 1 << 20; } }
#endif
#ifdef MOE_WPN_L3T
              if (it >= NS) {
                if (nb_was) asm volatile("bar.sync %0, 96;" :: "r"(MOE_WPN_NBID + sl) : "memory");
                else asm volatile("bar.sync %0, 288;" :: "r"(MOE_WPN_NBID + sl) : "memory");
              }
#else
              if constexpr (NBC) { if (it >= NS) nb_sync(MOE_WPN_NBID + sl, nb_was ? 96 : 288); }
              else { if (lane == 0) mbar_sleep(bars0 + (NS + sl) * 8, ph3 ^ 1); __syncwarp(); }
#endif
#ifdef MOE_WPN_NBF
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
              if (elect_one()) {
#ifdef MOE_WPN_TRACE
                if (it < 256) { P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20] = (int)wclk(); P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 19] = 0; }
#endif
#ifdef MOE_WPN_L3T
                if (__builtin_expect(stl == 0 || stl == nst - 1, 0)) {
#else
                if (stl == 0 || stl == nst - 1) {
#endif
                  int4* fi = reinterpret_cast<int4*>(&info[sl]);
                  fi[0] = make_int4(item, phase, tile, rb);
                  fi[1] = make_int4(ks, stl, stl == nst - 1, n);
                  fi[2] = make_int4(p0, e, hh, 0);
                }
                mbar_arrive_tx(fl, ltx3);
                const u32 sd = stage0 + sl * STAGE;
                bulk_g2s(sd, wq, WB + SB, fl, pol_w);
                if (wgl) {
#pragma unroll
                  for (int c = 0; c < 4; ++c) bulk_g2s(sd + WB + SB + c * T * 128, xq + c * T * 128, xqb, fl, pol_x);
                } else {
                  bulk_g2s(sd + WB + SB, xq, xqb, fl, pol_x);
                }
#ifdef MOE_WPN_TRACE
                if (it < 256) P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 1] = (int)wclk();
#endif
              }
              __syncwarp();
              wq += wqs; xq += xqs;
              ++it;
              if (++stl == nst) break;
              if (++sl == NS) { sl = 0; ph3 ^= 1; }
              fl = bars0 + sl * 8;
              nb_was = it - NS == nb_le;
              if (stl == nst - 1) nb_le = it;
            }
            st = nst - 1; --it;  // (the stage loop's increments end the item)
            continue;
          }
#endif
        } else if constexpr (LEANC) {
#ifdef MOE_WPN_LEAN2
          static_assert(!LEANC || KW == 1, "LEAN2: one k chunk per stage");
          const u32 lrest = ((1u << (nst - st)) - 1u) << kc0;  // (the item's remaining chunks)
          if (NBC && (lrdy & lrest) == lrest) {
            int sl = s, stl = st;
            u32 fl = full;
            for (;;) {
              if (it >= NS) nb_sync(MOE_WPN_NBID + sl, nb_was ? 96 : 288);
#ifdef MOE_WPN_NBF
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
              if (lane == 0) {
#ifdef MOE_WPN_TRACE
                if (it < 256) { P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20] = (int)wclk(); P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 19] = 0; }
#endif
                if (stl == 0 || stl == nst - 1) {
                  int4* fi = reinterpret_cast<int4*>(&info[sl]);
                  fi[0] = make_int4(item, phase, tile, rb);
                  fi[1] = make_int4(ks, stl, stl == nst - 1, n);
                  fi[2] = make_int4(p0, e, hh, 0);
                }
                mbar_arrive_tx(fl, ltx);
              }
              __syncwarp();
              if (lane < LX0) bulk_g2s(stage0 + sl * STAGE + cdst, csrc, cbytes, fl, pol_w);
              else if (lane < lnl) bulk_g2s(stage0 + sl * STAGE + cdst, csrc, cbytes, fl, pol_x);
              csrc += cstep;
#ifdef MOE_WPN_TRACE
              __syncwarp();
              if (lane == 0 && it < 256) P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 1] = (int)wclk();
#endif
              ++it;
              if (++stl == nst) break;
              if (++sl == NS) sl = 0;
              fl = bars0 + sl * 8;
              nb_was = it - NS == nb_le;
              if (stl == nst - 1) nb_le = it;
            }
            st = nst - 1; --it;  // (the stage loop's increments end the item)
            continue;
          }
#endif
          if ((lrdy >> kc0) & 1) {  // (KW 1: one k chunk per stage; gate/up once gathered, down once the chunk is ready)
            if constexpr (NBC) {
              if (it >= NS) nb_sync(MOE_WPN_NBID + s, nb_was ? 96 : 288);
#ifdef MOE_WPN_NBF
              asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
            }
            if (lane == 0) {
              if constexpr (!NBC) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
#ifdef MOE_WPN_TRACE
              if (it < 256) { P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20] = (int)wclk(); P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 19] = 0; }
#endif
              if (st == 0 || st == nst - 1) {  // (the consumers read an item's first record, the epilogue warps its last)
                int4* fi = reinterpret_cast<int4*>(&info[s]);
                fi[0] = make_int4(item, phase, tile, rb);
                fi[1] = make_int4(ks, st, st == nst - 1, n);
                fi[2] = make_int4(p0, e, hh, 0);
              }
              mbar_arrive_tx(full, ltx);
            }
            __syncwarp();  // (the slot wait and the expected bytes before any lane's copy)
            if (lane < LX0) bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_w);
            else if (lane < lnl) bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_x);
            csrc += cstep;
#ifdef MOE_WPN_TRACE
            __syncwarp();
            if (lane == 0 && it < 256) P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 1] = (int)wclk();
#endif
#ifdef MOE_WPN_PBL
            wpn_busyl(it, P.ctr);
#endif
            continue;
          }
        }
#endif
#if defined(MOE_WPN_PBUSY) && defined(MOE_WPN_PRE)
        wpn_busy(it, P.ctr);
#endif
        if constexpr (NBC) {
          if (it >= NS) nb_sync(MOE_WPN_NBID + s, nb_was ? 96 : 288);
#ifdef MOE_WPN_NBF
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        }
#if defined(DV_PEW) && !defined(MOE_WPN_TRACE) && !defined(MOE_TIMING)
#ifndef DV_PEWM
#define DV_PEWM 31  // (TN: config mask as MOE_LATE9_CFG: 1 (4,1,1) bs2-8, 2 (4,2,1) bs9-16, 4 (8,4,1) bs17-64, 8 (8,8,1), 16 (2,1,1))
#endif
        constexpr bool DVPW = ((DV_PEWM) & (RW == 2 ? 16 : (RW == 4 ? (NT == 1 ? 1 : 2) : (NT == 4 ? 4 : 8)))) != 0;
        if constexpr (!NBC && DVPW) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);  // (DV_PEW) every lane: warp-uniform wait
#endif
        if (lane == 0) {
#ifdef MOE_TIMING
          const u32 tp0 = ctimer();
#endif
#ifdef MOE_WPN_TRACE
          { u32 nw_ = 0; if (!NBC) while (!mbar_try_s(smem_addr(&bars[NS + s]), ph ^ 1)) ++nw_;
            if (it < 256) { P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20] = (int)wclk(); P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 19] = (int)nw_; } }
#elif !defined(DV_PEW) || defined(MOE_TIMING)
          if constexpr (!NBC) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);
#else
          if constexpr (!NBC && !DVPW) mbar_sleep(smem_addr(&bars[NS + s]), ph ^ 1);  // (DV_PEWM: kernels outside the mask)
#endif
#ifdef MOE_TIMING
          p_empty += ctimer() - tp0;
#endif
#ifdef MOE_RT_WREL
          if (MOE_RT_WRELV && it == 0) mbar_sleep(smem_addr(eis), 0);  // (v969: first copy after this CTA's gather release)
#endif
#ifdef MOE_TRACE
          if (it == 0) pst[5] = (u32)clock64();
          MOE_TR(1, 5, item * 16 + st);
#endif
#if defined(MOE_WP32_TR) && !defined(MOE_TRACE)
          if (lane == 0 && st == 0) MOE_TR(1, 5, item * 16);
#endif
#ifdef MOE_WPN_NOREC
          if (st == 0 || st == nst - 1)
#endif
          {
          int4* fi = reinterpret_cast<int4*>(&info[s]);
          fi[0] = make_int4(item, phase, tile, rb);
          fi[1] = make_int4(ks, st, st == nst - 1, n);
          fi[2] = make_int4(p0, e, hh, 0);
          }
#ifdef MOE_NO_LOAD
          mbar_arrive(full);
#else
#ifdef MOE_NO_X
          mbar_arrive_tx(full, WB + SB);
#else
          const bool wgt = HASWG && (n + 7) / 8 >= WGMIN;
#ifdef MOE_XDIR
#ifdef MOE_WPN_HALFW
          mbar_arrive_tx(full, (KW == 1 && !WSC ? WB / 2 : WB) + SB + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || (GATHER && !xdir) ? n * XP * (HSPLP && hh ? 2 : 1) : n * KST * 2)));
#else
#ifdef MOE_S5R
          mbar_arrive_tx(full, WB + (S5P ? SB5 + (st == 0 ? S5CR : 0) : SB) + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || (GATHER && !xdir) ? n * XP * (HSPLP && hh ? 2 : 1) : n * KST * 2)));
#else
          mbar_arrive_tx(full, WB + SB + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || (GATHER && !xdir) ? n * XP * (HSPLP && hh ? 2 : 1) : n * KST * 2)));
#endif
#endif
#else
          mbar_arrive_tx(full, WB + SB + (wgt ? 4 * ((n + 7) & ~7) * 128 : (phase == 2 || GATHER ? n * XP * (HSPLP && hh ? 2 : 1) : n * KST * 2)));
#endif
#endif
#endif
        }
        __syncwarp();
#ifdef MOE_NO_LOAD
#ifdef MOE_WPN_TRACE
        if (lane == 0 && it < 256) P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 1] = (int)wclk();
#endif
        continue;
#endif
#ifndef MOE_NO_TMAP
        if (lane < 2) tma_4d(stage0 + s * STAGE + (lane ? WB : 0), tmap0 + (phase == 2 ? 256 : 0), 0, rb * RGS, kc0, e, full, pol_w);
#else
#ifdef MOE_PDELAY
        if (lane == 0) __nanosleep(MOE_PDELAY);
        __syncwarp();
#endif
        if constexpr (WSC) {
          static_assert(!WSC || (WB == 32768 && (SB == 4096 || SB == 3072) && RGS == 16), "combined stage blocks: 16 row groups, one k chunk");
          if (lane == 0)
            bulk_g2s(stage0 + s * STAGE, (phase == 1 ? (F16R && (F16MSV || (n + 7) / 8 >= WGMIN) ? P.wc13h : P.wc13) + ((size_t)(e * 16 + kc0) * 32 + rb) * (WB + SB)
                                                     : (F16R && (F16MSV || (n + 7) / 8 >= WGMIN) ? P.wc2h : P.wc2) + ((size_t)(e * 16 + kc0) * 16 + rb) * (WB + SB)), WB + SB, full, pol_w);
#ifdef MOE_WPN_LEAN
          if constexpr (LEANC) csrc += cstep;
#endif
        } else {
        if constexpr (WBLKC) {
#ifdef MOE_S5R
          if constexpr (S5P) {
            if (lane == 0)
              bulk_g2s(stage0 + s * STAGE, (phase == 1 ? P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + kc0 / KW) * WBS5
                                                       : P.wb2 + ((size_t)(e * NRB2 + rb) * ST2 + kc0 / KW) * WBS5), WB + SB5 + (st == 0 ? S5CR : 0), full, pol_w);
          } else
#endif
          if (lane == 0)
            bulk_g2s(stage0 + s * STAGE, (phase == 1 ? P.wb13 + ((size_t)(e * NRB1 + rb) * ST1 + kc0 / KW) * (WB + SB)
                                                     : P.wb2 + ((size_t)(e * NRB2 + rb) * ST2 + kc0 / KW) * (WB + SB)), WB + SB, full, pol_w);
        } else
#if defined(MOE_WPN_HALFW)
        if (lane < ckw * 2) bulk_g2s(stage0 + s * STAGE + cdst, csrc, (KW == 1 && lane == 0) ? cbytes / 2 : cbytes, full, pol_w);
#elif defined(MOE_WPN_SPLITW)
        if (lane < ckw * 2 || (KW == 1 && lane == 2))
          bulk_g2s(stage0 + s * STAGE + (KW == 1 && lane == 2 ? WB / 2 : cdst),
                   KW == 1 && lane == 2 ? csrc - (size_t)nrg_tot * 2048 + WB / 2 : csrc,  // (lane 2: k chunk + 1's pointer; lane 0's + 16 KB)
                   (KW == 1 && (lane == 0 || lane == 2)) ? WB / 2 : cbytes, full, pol_w);
#elif defined(MOE_S5R)
        if (lane < ckw * 2) bulk_g2s(stage0 + s * STAGE + cdst, csrc, (S5P && pscl) ? (u32)(SB5 + (st == 0 ? S5CR : 0)) : cbytes, full, pol_w);
#else
        if (lane < ckw * 2) bulk_g2s(stage0 + s * STAGE + cdst, csrc, cbytes, full, pol_w);
#endif
        csrc += cstep;
        }
#endif
#ifdef MOE_TRACE
        __syncwarp();
        if (lane == 0) MOE_TR(1, 24, item * 16 + st);
#endif
#ifdef MOE_PROBE
        if (lane == 0 && !p_first) { PRB(2); p_first = true; }
#endif
#ifdef MOE_FT_TS
        if (lane == 0 && early > 0 && it == early) FTS(31);
        if (lane == 0 && it == NS) FTS(32);
#endif
#ifdef MOE_TRACE
        if (it == 0) pst[6] = (u32)clock64();
#endif
        if (phase == 2) {
          // chunks of the intermediate this stage reads: known ready (rmask) or polled
          u32 need = ((1u << (HSPLP && hh ? 4 : KW)) - 1u) << kc0;
          if ((rmask & need) != need) {
#ifdef MOE_TIMING
            const u32 tq0 = ctimer();
#endif
            const bool ok = lane < 16 && ld_acquire(&cnt1[tile * 16 + lane]) >= MOE_WP32_DEPN;
            rmask = __ballot_sync(0xffffffffu, ok);
#ifdef MOE_WPN_LEAN
            if constexpr (LEANC) lrdy = rmask;
#endif
#ifdef MOE_TIMING
            p_poll += ctimer() - tq0;
#endif
            if (lane == 0) asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          if (lane == 0 && (rmask & need) != need) {
#ifdef MOE_TIMING
            const u32 td0 = ctimer();
#endif
            MOE_TR(1, 6, item);
            for (int kw = 0; kw < (HSPLP && hh ? 4 : KW); ++kw)
              while (ld_acquire(&cnt1[tile * 16 + kc0 + kw]) < MOE_WP32_DEPN) {}
            MOE_TR(1, 7, item);
#ifdef MOE_TIMING
            p_dep += ctimer() - td0;
#endif
            asm volatile("fence.proxy.async.global;" ::: "memory");
          }
          __syncwarp();
        }
#ifndef MOE_NO_X
#ifdef MOE_XDIR
        if (xdir) {
          if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
        } else
#endif
        if (phase == 2 || GATHER) {
          bool xdef = false;
          if (phase == 1 && !gathered) {
#ifdef MOE_XDEFER
            int rd = 0;
            if (lane == 0) rd = ld_acquire(CB + 3) >= (int)gridDim.x;
            rd = __shfl_sync(0xffffffffu, rd, 0);
            if (!rd && it + 1 < NS && ndq < 2 && !(HSPLP && hh)) { dq_it[ndq] = it; dq_kc[ndq] = kc0; ++ndq; xdef = true; }
            if (!xdef) {
#endif
#ifdef MOE_TGATH
            if (tile != gtile) {  // (a new tile: every CTA done gathering, or this tile's rows)
              int all = 0;
              if (lane == 0) {
                all = ld_acquire(CB + 3) >= (int)gridDim.x;
                if (!all) while (ld_acquire(CB + 4096 + tile) < n) {}
                asm volatile("fence.proxy.async.global;" ::: "memory");
              }
              gathered = __shfl_sync(0xffffffffu, all, 0) != 0;
              gtile = tile;
            }
#else
#if defined(DV_PGW) && !defined(MOE_TRACE)
#ifndef DV_PGWM
#define DV_PGWM 31  // (TN: config mask of the kernels that take DV_PGW, as DV_PEWM)
#endif
            if constexpr (((DV_PGWM) & (RW == 2 ? 16 : (RW == 4 ? (NT == 1 ? 1 : 2) : (NT == 4 ? 4 : 8)))) != 0) {
            while (!__all_sync(0xffffffffu, ld_acquire(CB + 3) >= (int)gridDim.x)) {}  // (DV_PGW) warp-uniform poll
            if (lane == 0) { asm volatile("fence.proxy.async.global;" ::: "memory"); PRB(9); }
            __syncwarp();
            } else {
            if (lane == 0) {
              MOE_TR(1, 25, item);
              while (ld_acquire(CB + 3) < (int)gridDim.x) {}
              asm volatile("fence.proxy.async.global;" ::: "memory");
              PRB(9);
              MOE_TR(1, 26, item);
            }
            __syncwarp();
            }
#else
            if (lane == 0) {
              MOE_TR(1, 25, item);
              while (ld_acquire(CB + 3) < (int)gridDim.x) {}
              asm volatile("fence.proxy.async.global;" ::: "memory");
              PRB(9);
              MOE_TR(1, 26, item);
            }
            __syncwarp();
#endif
            gathered = true;
#ifdef MOE_WPN_LEAN
            if constexpr (LEANC) lrdy = 0xffffffffu;
#endif
#endif
#ifdef MOE_XDEFER
            {  // the deferred stages' activations (this item's: same tile and token count)
              const unsigned char* xrd = reinterpret_cast<const unsigned char*>(P.xs) + (size_t)tile * (16 / KW) * T * XP;
              for (int q = 0; q < ndq; ++q) {
                const int sq = dq_it[q] % NS;
                unsigned char* sbq = stages + sq * STAGE;
                const u32 fq = bars0 + sq * 8;
                if (HASWG && (n + 7) / 8 >= WGMIN) {
                  if (lane < 4)
                    bulk_g2s(smem_addr(sbq + WB + SB + lane * T * 128), xrd + ((size_t)(dq_kc[q] * 4 + lane) * T) * 128,
                             ((n + 7) & ~7) * 128, fq, pol_x);
                } else if (lane == 0) {
                  bulk_g2s(smem_addr(sbq + WB + SB), xrd + (size_t)(dq_kc[q] / KW) * T * XP, n * XP, fq, pol_x);
                }
              }
              ndq = 0;
            }
            }
#endif
          }
          const unsigned char* xreg = reinterpret_cast<const unsigned char*>(phase == 2 ? P.inter : P.xs) +
                                      (size_t)tile * (16 / KW) * T * XP;
          if (xdef) {
          } else if (HASWG && (n + 7) / 8 >= WGMIN) {
            if (lane < 4)  // chunk lane of this stage's 4 x 64 k
              bulk_g2s(smem_addr(sbase + WB + SB + lane * T * 128), xreg + ((size_t)(kc0 * 4 + lane) * T) * 128,
                       ((n + 7) & ~7) * 128, full, pol_x);
          } else if (HSPLP && hh) {
            // (a half item's stage: the intermediate's two stage blocks of this 4-chunk k range)
            if (lane < 2) bulk_g2s(smem_addr(sbase + WB + SB + lane * T * XP), xreg + (size_t)(kc0 / KW + lane) * T * XP, n * XP, full, pol_x);
          } else if (lane == 0) {
            bulk_g2s(smem_addr(sbase + WB + SB), xreg + (size_t)(kc0 / KW) * T * XP, n * XP, full, pol_x);
          }
        } else if constexpr (!XW) {
          if (st == 0 || (early > 0 && it == early)) {
            if (!routed) {
              if (lane == 0) mbar_sleep(smem_addr(rdy), 0);
              __syncwarp();
              routed = true;
            }
            if (lane < n) xrow0 = P.x + (size_t)pair_tok[p0 + lane] * 4096;
            if (lane + 32 < n) xrow1 = P.x + (size_t)pair_tok[p0 + lane + 32] * 4096;
          }
          if (xrow0) bulk_g2s(smem_addr(sbase + WB + SB + lane * XP), xrow0 + kc0 * 256, KST * 2, full, pol_x);
          if (xrow1) bulk_g2s(smem_addr(sbase + WB + SB + (lane + 32) * XP), xrow1 + kc0 * 256, KST * 2, full, pol_x);
        }
#endif
#ifdef MOE_WPN_TRACE
        __syncwarp();
        if (lane == 0 && it < 256) P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it) * 20 + 1] = (int)wclk();
#endif
#if defined(MOE_WPN_PBUSY) && !defined(MOE_WPN_PRE)
        wpn_busy(it, P.ctr);
#endif
#ifdef MOE_WPN_PBL
        wpn_busyl(it, P.ctr);
#endif
        if constexpr (XW) {  // (the slot's record is written and its expected bytes posted)
          if (lane == 0) mbar_arrive(smem_addr(&xq[s]));
        }
      }
#ifdef MOE_TIMING
      const u32 tn0 = ctimer();
#endif
#ifdef MOE_L2_CLD
      if constexpr (MOE_L2_CLDV) { if (ccl < (1 << 20)) MOE_L2_CLAIM(); }
#endif
      item = MOE_PNEXT ? pn_item : (int)gridDim.x + __shfl_sync(0xffffffffu, next, 0);
#ifdef MOE_TIMING
      if (item >= 0) p_claim += ctimer() - tn0;
#endif
    }
#ifdef MOE_TRACE
    if (lane == 0) {
      int* eb = P.ctr + 32768 + 160 * 512 + 160 * 192 + 160 * 80 + blockIdx.x * 16;
      for (int k = 0; k < 15; ++k) eb[k] = (int)est[k];
    }
    if (lane == 0) {
      int* b = P.ctr + 32768 + blockIdx.x * 512 + 256 + 192;
      b[0] = (int)pgt;
      for (int k = 1; k < 7; ++k) b[k] = (int)(pst[k] - pst[0]);
    }
#endif
#ifdef MOE_TIMING
    if (lane == 0) {
      tdbg[7] = p_empty; tdbg[8] = p_dep;
      u32* pt = reinterpret_cast<u32*>(P.ctr) + 14420 + blockIdx.x * 4;
      pt[1] = p_poll;
#ifdef MOE_TIMP
      u32* pq = reinterpret_cast<u32*>(P.ctr) + 16384 + 1100 + blockIdx.x * 4;
      pq[0] = ctimer() - p_t0; pq[1] = p_claim; pq[2] = (u32)it;
#endif
    }
#endif
    return;
  }

#ifdef MOE_HELP_PSW
  if (warp == (HPSW ? 8 : 9)) {
#else
  if (warp == 9) {
#endif
    // ------------------------------ signaler ------------------------------
    SSM(11)
    // Publishes finished items (gate/up: per tile; down: total) once their outputs are stored,
    // off the consumers' critical path.
    if constexpr (EARLY && PARV) {  // (v195: the counter set, known after the routing tables)
      if (lane == 0) mbar_sleep(smem_addr(rtd), 0);
      __syncwarp();
      CB = P.ctr + scal[14] * PAR_OFF;
      done2 = CB + 1; cnt1 = CB + 8; cnt2 = CB + 8192;
    }
#ifdef MOE_XREL
    if constexpr (MOE_XRELV) {  // (v654) this CTA's gather, ordered by the consumers' barrier and rdy, released here
      if (lane == 0) { mbar_sleep(smem_addr(rdy), 0); red_release_add(CB + 3, 1);
#ifdef MOE_RT_WREL
        if (MOE_RT_WRELV) mbar_arrive(smem_addr(eis));  // (v969: the producer's first copies may go now)
#endif
        FTS(36);
      }
    }
#endif
#ifdef MOE_FT_PAR
    if constexpr (FT_PARDV) {
      if (lane == 0 && ft_paro == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - scal[14]);
    }
    if constexpr (FT_PARV) {
      // (WP-FAST MOE_FT_PAR) this CTA's start counted and the last CTA's parity flips, here instead of in the routing
      // (the routing barrier waited for these atomics' round trip); scal[14] / scal[11] were set during the routing
      if (lane == 0) { if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - scal[14]); FTS(34); }
#ifdef MOE_E2_KRS
      if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV) {
        if (lane == 1) { if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]); }
      }
#endif
    }
#endif
#ifdef MOE_HELP_P2
    if constexpr (HP2V && !HP2CV) return;  // (MOE_HELP_P2S: no second producer, no signaler)
    if constexpr (HP2CV) {
      // (MOE_HELP_P2) the second producer: the odd stages of each steady sub-loop warp 8 hands over
      const u64 pol_w = policy_evict_first();
      const u64 pol_x = policy_evict_last();
      const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);
      const u32 hp_go = smem_addr(smem + 48), hp_pa = smem_addr(smem + 56), hp_pb = smem_addr(smem + 60);
      const int4* const hp_d = reinterpret_cast<const int4*>(smem + 64);
      for (u32 hph = 0;; hph ^= 1u) {
        if (lane == 0) mbar_sleep(hp_go, hph);
        __syncwarp();
        const int4 d0 = hp_d[0], d1 = hp_d[1], d2 = hp_d[2];
        const int cnt = d2.z;
        if (cnt < 0) break;
        const unsigned char* wq = reinterpret_cast<const unsigned char*>(((u64)(u32)d0.y << 32) | (u64)(u32)d0.x);
        const unsigned char* xq = reinterpret_cast<const unsigned char*>(((u64)(u32)d0.w << 32) | (u64)(u32)d0.z);
        const u32 wqs = (u32)d1.x, xqs = (u32)d1.y, xqb = (u32)d1.z, ltx3 = (u32)d1.w;
        const bool wgl = d2.x != 0;
        const int sl0 = d2.y, it0 = d2.w;
#ifdef MOE_HELP_P2O
        constexpr bool P2O = true;
#else
        constexpr bool P2O = false;
#endif
        int sk = sl0 + (P2O ? 0 : 1);
        if (sk >= NS) sk -= NS;
        const unsigned char* wk = wq + (P2O ? 0 : wqs);
        const unsigned char* xk = xq + (P2O ? 0 : xqs);
        int kst = 1;  // (P2O: k = 0, 1, 3, 4, 6, ...: steps 1, 2, 1, 2, ..)
        for (int k = P2O ? 0 : 1; k < cnt; k += P2O ? 0 : 2) {
          if (!P2O && k >= NS) hp_wait_ge(hp_pa, it0 + k - NS);  // (stage it0 + k - NS, the slot's previous one, is warp 8's; every lane polls)
          asm volatile("bar.sync %0, 288;" :: "r"(MOE_WPN_NBID + sk) : "memory");
          if (elect_one()) {
            const u32 fk = bars0 + sk * 8;
#ifdef MOE_WPN_TRACE
            if (it0 + k < 256) { P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it0 + k) * 20] = (int)wclk(); P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it0 + k) * 20 + 19] = 0; }
#endif
            mbar_arrive_tx(fk, ltx3);
            const u32 sd = stage0 + sk * STAGE;
            bulk_g2s(sd, wk, WB + SB, fk, pol_w);
            if (wgl) {
#pragma unroll
              for (int c = 0; c < 4; ++c) bulk_g2s(sd + WB + SB + c * T * 128, xk + c * T * 128, xqb, fk, pol_x);
            } else {
              bulk_g2s(sd + WB + SB, xk, xqb, fk, pol_x);
            }
#ifdef MOE_WPN_TRACE
            if (it0 + k < 256) P.ctr[MOE_WPN_TB + (blockIdx.x * 256 + it0 + k) * 20 + 1] = (int)wclk();
#endif
          }
          __syncwarp();
          if constexpr (P2O) {
            k += kst; sk += kst;
            if (sk >= NS) sk -= NS;
            wk += kst * (size_t)wqs; xk += kst * (size_t)xqs;
            kst = 3 - kst;
          } else {
            if (lane == 0) hp_st_rel(hp_pb, it0 + k);
            wk += 2 * (size_t)wqs; xk += 2 * (size_t)xqs;
            sk += 2;
            if (sk >= NS) sk -= NS;
          }
        }
        if constexpr (P2O) { if (lane == 0) hp_st_rel(hp_pb, it0); }  // (this sub-loop's stages issued)
      }
      return;
    }
#endif
    if (lane == 0) {
      for (int q = 0;; ++q) {
        const int j = q % NSIG;
        mbar_sleep_h<MOE_WPS_SSUS>(smem_addr(&epi[j]), (q / NSIG) & 1);
        const int2 si = sinfo[j];
        mbar_arrive(smem_addr(&sfree[j]));
        if (si.x < 0) break;
        // The release is cumulative: the consumers' stores, seen through the CTA-scope barrier
        // above, are visible to whoever acquires the counter.
#ifdef MOE_SIGFENCE
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
#endif
        // (MOE_HSPL: a whole down item counts 2 on its tile, a half 1)
#ifdef MOE_E2T
        const u32 e2w = gtimer();
#endif
        red_release_add(si.x == 1 ? &cnt1[si.y] : (TILEDONE ? &cnt2[si.y] : done2), HSPLW && TILEDONE && si.x >= 2 ? (si.x == 3 ? 1 : 2) : 1);
#ifdef MOE_E2T
        if (si.x != 1) {
          E2TM(si.y, 3);
          atomicMax(reinterpret_cast<unsigned*>(P.ctr) + 110000 + si.y * 8 + 2, e2w);
          E2TA(si.y, 4);
        }
#endif
      }
      E2C(10);
    }
    return;
  }
  return;
  }
  if constexpr (((SSK >> 19) & 3u) == 1u) asm volatile("setmaxnreg.inc.sync.aligned.u32 208;" ::: "memory");
  else if constexpr (((SSK >> 19) & 3u) == 2u) asm volatile("setmaxnreg.inc.sync.aligned.u32 200;" ::: "memory");
  else if constexpr (((SSK >> 19) & 3u) == 3u) asm volatile("setmaxnreg.inc.sync.aligned.u32 192;" ::: "memory");
  else asm volatile("setmaxnreg.inc.sync.aligned.u32 " MOE_STR(MOE_CREG) ";" ::: "memory");
  SSM(0)
  if (tid == 0) FTS(5);
  if (tid == 0) MOE_TR(0, 15, 0);
#ifndef MOE_NO_EIS
  if constexpr (EARLY) mbar_wait(smem_addr(eis), 0);
#endif
  if (tid == 0) FTS(6);

  // ------------------------------ consumers ------------------------------
  const int kw = warp % KW, rw = warp / KW;
  int q_item = 0, q_epi = 0;
  int q_em = 0;  // (MOE_W0_QM: q_epi % NS)
#ifdef MOE_PROBE
  bool c_first_seen = false;
#endif
#ifdef MOE_FT_TS
  int ft_ni = 0;
#endif
  auto post_signal = [&](int phase, int tile, int rb) {
    const int j = q_item % NSIG;
    if (warp == 0 && lane == 0) {
      mbar_wait(smem_addr(&sfree[j]), ((q_item / NSIG) & 1) ^ 1);
      sinfo[j] = make_int2(phase, phase == 1 ? tile * 16 + rb * RB / 512 : tile);
    }
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_addr(&epi[j]));
    ++q_item;
  };
  const int g = lane >> 2, tig = lane & 3;
  if constexpr (SSB(1)) asm volatile("" :: "r"(kw), "r"(rw), "r"(g), "r"(tig));
#ifdef MOE_PIN
  // (the stage loop's per-thread slot offsets, computed once and opaque to the compiler, so it keeps
  // them in registers instead of rebuilding them from %tid / %laneid inside the loop)
  u32 pin_w, pin_s, pin_x;
  asm volatile("mov.u32 %0, %1;" : "=r"(pin_w) : "r"((u32)((kw * RGS + rw * 2) * 2048 + lane * 16)));
  asm volatile("mov.u32 %0, %1;" : "=r"(pin_s) : "r"((u32)(WB + (kw * RGS + rw * 2) * SRG + lane * (S6 ? 12 : 8))));
  asm volatile("mov.u32 %0, %1;" : "=r"(pin_x) : "r"((u32)(WB + SB + g * XP + kw * 512 + tig * 32)));
#define MOE_WOFF pin_w
#define MOE_SOFF pin_s
#define MOE_XOFF pin_x
#else
#define MOE_WOFF ((kw * RGS + rw * 2) * 2048 + lane * 16)
#define MOE_SOFF (WB + (kw * RGS + rw * 2) * SRG + lane * (S6 ? 12 : 8))
#define MOE_XOFF (WB + SB + g * XP + kw * 512 + tig * 32)
#endif
#ifdef MOE_S5R
  // (MOE_S5R) the lane's 5-bit scale words (own pair, its lane pair's shared word), the item's C registers, the rotation
#ifndef MOE_S5R_NOPIN
  // (the two lane offsets and the rotation in registers opaque to the compiler, which otherwise rebuilds them in the
  // two-group loop; MOE_S5R_NOPIN: plain expressions)
  u32 pin_s5 = 0u, pin_s5s = 0u;
  if constexpr (S5C) {
    asm volatile("mov.u32 %0, %1;" : "=r"(pin_s5) : "r"((u32)(WB + (kw * RW + rw) * 320 + lane * 8)));
    asm volatile("mov.u32 %0, %1;" : "=r"(pin_s5s) : "r"((u32)(WB + (kw * RW + rw) * 320 + 256 + (lane >> 1) * 4)));
  }
#define MOE_SOFF5 pin_s5
#define MOE_SOFF5S pin_s5s
#else
#define MOE_SOFF5 (WB + (kw * RW + rw) * 320 + lane * 8)
#define MOE_SOFF5S (WB + (kw * RW + rw) * 320 + 256 + (lane >> 1) * 4)
#endif
#define MOE_COFF5 (WB + 2560 + rw * 64 + g * 8)
#ifdef MOE_S5R_ROTA
  // (MOE_S5R_ROTA: the rotation by the own words' shared-memory address, whose low 5 bits are 8 (lane & 3))
#define MOE_S5ROT(p) smem_addr(p)
#elif !defined(MOE_S5R_NOPIN)
  u32 s5rot = 0u;
  if constexpr (S5C) asm volatile("mov.u32 %0, %1;" : "=r"(s5rot) : "r"((u32)lane << 3));
#define MOE_S5ROT(p) s5rot
#else
  const u32 s5rot = (u32)lane << 3;
#define MOE_S5ROT(p) s5rot
#endif
#define MOE_S5BR(K) else if constexpr (S5C) stage_compute5<NT, (K)>(acc, wbase, sbase + MOE_SOFF5, sbase + MOE_SOFF5S, MOE_S5ROT(sbase + MOE_SOFF5), s5c0, s5c1, sbase + MOE_XOFF, XP);
#define MOE_S5DS(K) else if constexpr (MOE_DSKV(K) && S5C) stage_ds_c5<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, wbase, sbase + MOE_SOFF5, sbase + MOE_SOFF5S, MOE_S5ROT(sbase + MOE_SOFF5), s5c0, s5c1, sbase + MOE_XOFF, XP, ds_cr);
#define MOE_S5WG(K) else if constexpr (HASWG && S5C) stage_compute_wg<NT, (K) - 100, S6, WGSPL, true>(acc, wbase, sbase + MOE_SOFF5, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T, sbase + MOE_SOFF5S, MOE_S5ROT(sbase + MOE_SOFF5), s5c0, s5c1);
#else
#define MOE_S5BR(K)
#define MOE_S5DS(K)
#define MOE_S5WG(K)
#endif
#ifdef MOE_TIMING
  u32 c_wait = 0, c_epi = 0, c_items = 0, c_comp = 0, c_stages = 0, c_red = 0, c_store = 0, c_sig = 0, wcomp = 0, c_loop = 0, c_rel = 0, c_istart = 0, c_iend = 0, c_first = 0;
  const u32 c_loop0 = ctimer();
#endif
  float acc[2][NT][4], acc2[2][NT][4];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b)
#pragma unroll
      for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }
  u32 hacc[2][NT][2];
#pragma unroll
  for (int a = 0; a < 2; ++a)
#pragma unroll
    for (int b = 0; b < NT; ++b) { hacc[a][b][0] = 0u; hacc[a][b][1] = 0u; }
#ifdef MOE_NW1S
  // (single-group configs: the post-norm weights in shared memory past the ring, copied while the
  // first stage is on its way; the down epilogue reads them there instead of from L2. The first
  // epilogue's consumer barrier orders these stores before its reads.)
#ifdef MOE_NW1GAP
  constexpr bool NW1G = SSQ && NT == 2 && KW == 2 && 2 * RPAD >= 16384 && !SEPIC;  // (the 16-token config: the gap before the ring)
#else
  constexpr bool NW1G = false;
#endif
  if constexpr ((SSQ && NT == 1) || NW1G) {  // (v191: the room past the ring exists for the one-group configs only)
    float4* nw1s4 = reinterpret_cast<float4*>(NW1G ? stages - 16384 : stages + NS * STAGE);
#if defined(MOE_FT_NW0) || defined(SU_NW0)
    // (WP-FAST MOE_FT_NW0) with SEPI nothing reads this copy (the epilogue warps read P.nw1); MOE_FT_NW0K form: 0 the copy
    // under a never-true runtime test (its code stays in place), 1 left out at compile time (SU_NW0: the same, own mask)
#ifndef MOE_FT_NW0K
#define MOE_FT_NW0K 0
#endif
    if (!(FT_NW0V || SUNW0V) || ((MOE_FT_NW0K) == 0 && M < 0))
#endif
    for (int i = tid; i < 1024; i += 256) nw1s4[i] = reinterpret_cast<const float4*>(P.nw1)[i];
  }
#endif
  if (tid == 0) FTS(7);
  SSM(2)
  int it = 0;
  bool w0eb = false;  // (MOE_W0_EB: this item's staging buffer already seen free)
  typename wpn_cond<((MOE_W0_HPK) & 4) != 0, u32, bool>::type w0hp = 0;  // (MOE_W0_HP: the next item's first-stage barrier already seen complete)
#ifdef MOE_WPN_TRACE
  int* wtr = P.ctr + MOE_WPN_TB + blockIdx.x * (256 * 20);
#define MOE_WTR0(st) if (lane == 0 && it + (st) < 256) wtr[(it + (st)) * 20 + 2 + 2 * warp] = (int)wclk();
#define MOE_WTR1(st) if (lane == 0 && it + (st) < 256) { wtr[(it + (st)) * 20 + 3 + 2 * warp] = (int)wclk(); if (warp == 0) wtr[(it + (st)) * 20 + 18] = (st) | (nst << 8) | (ntl << 16) | (f.phase << 24); }
#else
#define MOE_WTR0(st)
#define MOE_WTR1(st)
#endif
#ifdef MOE_IL
  // (IL, t3/IL/mk_il1.py) per-path consumer item loop of the (8,8,1) MW 4 / 8 kernels (see the patch's docstring)
#ifndef MOE_IL_M
#define MOE_IL_M 3
#endif
#ifndef MOE_IL_K
#define MOE_IL_K 0
#endif
#define ILK (S6 && MOE_S6OV && ITX && !MOE_XB0V && NBC && !F16V && !CDZK && !W0CSK && !W0QMK && !SEPIC && ((((MOE_IL_M) >> (MW / 8)) & 1) != 0))
#define ILB(b) ((((MOE_IL_K) >> (b)) & 1) != 0)
  if constexpr (ILK) {
    static_assert(!ILK || (KW == 1 && NT == 8 && AEPI && HASWG && WGMIN == 3 && !WGSPL && MOE_WPA_BUFB > 0 && ITE), "IL: the (8,8,1) MW 4 / 8 kernels");
#if ((MOE_IL_K) & 1)
    u32 il_w, il_s, il_x;
    asm volatile("mov.u32 %0, %1;" : "=r"(il_w) : "r"((u32)((kw * RGS + rw * 2) * 2048 + lane * 16)));
    asm volatile("mov.u32 %0, %1;" : "=r"(il_s) : "r"((u32)(WB + (kw * RGS + rw * 2) * SRG + lane * (S6 ? 12 : 8))));
    asm volatile("mov.u32 %0, %1;" : "=r"(il_x) : "r"((u32)(WB + SB + g * XP + kw * 512 + tig * 32)));
#define IL_WOFF il_w
#define IL_SOFF il_s
#define IL_XOFF il_x
#else
#define IL_WOFF MOE_WOFF
#define IL_SOFF MOE_SOFF
#define IL_XOFF MOE_XOFF
#endif
    int s = 0, qm = 0;
    u32 ph = 0;
    StageInfo f;
#if ((MOE_IL_K) & 8192)
    u32 il_t;  // (the thread's staging row offset in floats: [(kw * T + tok) * (RB + 4) + row])
    asm volatile("mov.u32 %0, %1;" : "=r"(il_t) : "r"((u32)((kw * T + 2 * tig) * (RB + 4) + 32 * rw + g)));
#else
    constexpr u32 il_t = 0;
#endif
    mbar_wait(smem_addr(&bars[0]), 0);
    f = info[0];
    int nst = (WARM && f.item == -2) ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * MOE_KSXC) : 16 / (KW * KS2)));
// the item's stages (= the old loop's MOE_RUN_ITEM_TOP for these kernels): the last slot stays held
#define IL_STAGES(K)                                                                                      \
    DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr;                                                      \
    if constexpr ((K) < 100) ds_czero(ds_cr);                                                             \
    for (int st = 0; st < nst; ++st) {                                                                    \
      if (st > 0) {  /* the previous stage's release and this stage's wait */                            \
        nb_arrive(MOE_WPN_NBID + s, 288);                                                                 \
        if (++s == NS) { s = 0; ph ^= 1; }                                                                \
        mbar_wait(smem_addr(&bars[s]), ph);                                                               \
      }                                                                                                   \
      const unsigned char* sbase = stages + s * STAGE;                                                    \
      const unsigned char* wbase = sbase + IL_WOFF;                                                       \
      const unsigned char* sclb = sbase + IL_SOFF;                                                        \
      if constexpr ((K) >= 100) stage_compute_wg<NT, (K) - 100, S6, WGSPL>(acc, wbase, sclb, smem_addr(sbase + WB + SB), T); \
      else stage_ds_c<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, wbase, sclb, sbase + IL_XOFF, XP, ds_cr); \
      __syncwarp();                                                                                       \
    }                                                                                                     \
    if constexpr ((K) < 100) ds_flush<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, ds_cr);
// the item end (the old loop's AEPI + MOE_IT_XS + MOE_IT_XSF item end, for exactly KN token groups)
#define IL_ZERO(KN)  /* all NT groups, as the old item end: the wgmma stages pin every group (pin_acc) */  \
    _Pragma("unroll") for (int a = 0; a < 2; ++a)                                                         \
      _Pragma("unroll") for (int b = 0; b < (ILB(10) ? (KN) : NT); ++b)                                   \
        _Pragma("unroll") for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
#define IL_END(KN)                                                                                        \
    {                                                                                                     \
      constexpr int SP = RB + 4;                                                                          \
      float* stg = reinterpret_cast<float*>(stages + s * STAGE + ((KN) <= 2 ? ITXOFF : 0)) + (ILB(13) ? il_t : 0); \
      if constexpr ((KN) > 2) consumer_sync();  /* every warp is done reading the slot */                \
      _Pragma("unroll") for (int b = 0; b < (KN); ++b)                                                    \
        _Pragma("unroll") for (int a = 0; a < 2; ++a)                                                     \
          _Pragma("unroll") for (int c = 0; c < 4; ++c)                                                   \
            stg[ILB(13) ? (b * 8 + (c & 1)) * SP + 16 * a + 8 * (c >> 1) : (kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c]; \
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");                                        \
      __syncwarp();                                                                                       \
      if (warp == 0 && lane == 0) aq_slot[qm] = s;                                                        \
      if (lane == 0) mbar_arrive(w0_sa<ILB(9)>(&aq_full[qm]));                                            \
      if constexpr (ILB(1)) qm = qm == NS - 1 ? 0 : qm + 1;                                               \
      else { if (++qm == NS) qm = 0; }                                                                    \
    }
#define IL_NST() (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * MOE_KSXC) : 16 / (KW * KS2)))
#define IL_SAME(KN) (ILB(6) ? (f.item >= 0 && (unsigned)(f.n - 8 * ((KN) - 1) - 1) < 8u) : (f.item >= 0 && ((f.n + 7) >> 3) == (KN)))
#define IL_NEXT()                                                                                         \
      if (++s == NS) { s = 0; ph ^= 1; }                                                                  \
      mbar_wait(smem_addr(&bars[s]), ph);                                                                 \
      f = info[s];
#define IL_PATH(K)                                                                                        \
    {                                                                                                     \
      constexpr int KN = (K) >= 100 ? (K) - 100 : (K);                                                    \
      constexpr bool LOOP = !((K) >= 100 && ILB(3)) && !ILB(11);                                          \
      if constexpr (ILB(2)) { IL_ZERO(KN) }                                                               \
      bool wm = warm;                                                                                     \
      for (;;) {                                                                                          \
        IL_STAGES(K)                                                                                      \
        if (wm) {  /* warm-up stage: results dropped (its slot was released at the top) */               \
          _Pragma("unroll") for (int a = 0; a < 2; ++a)                                                   \
            _Pragma("unroll") for (int b = 0; b < NT; ++b)                                                \
              _Pragma("unroll") for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }  \
          __syncwarp();                                                                                   \
          IL_NEXT()                                                                                       \
        } else if constexpr (ILB(12)) {  /* the next record first, then the held slot's item end */      \
          int sn = s + 1;                                                                                 \
          u32 phn = ph;                                                                                   \
          if (sn == NS) { sn = 0; phn ^= 1; }                                                             \
          StageInfo fn;                                                                                   \
          bool rd = true;                                                                                 \
          if constexpr (ILB(14)) rd = mbar_test(smem_addr(&bars[sn]), phn);                               \
          else mbar_wait(smem_addr(&bars[sn]), phn);                                                      \
          if (rd) fn = info[sn];                                                                          \
          IL_END(KN)                                                                                      \
          IL_ZERO(KN)                                                                                     \
          if constexpr (ILB(14)) { if (!rd) { mbar_wait(smem_addr(&bars[sn]), phn); fn = info[sn]; } }    \
          s = sn; ph = phn; f = fn;                                                                       \
        } else {                                                                                          \
          IL_END(KN)                                                                                      \
          if constexpr (ILB(8)) { IL_NEXT() IL_ZERO(KN) } else { IL_ZERO(KN) IL_NEXT() }                  \
        }                                                                                                 \
        wm = false;                                                                                       \
        if constexpr (!LOOP) break;                                                                       \
        else {                                                                                            \
          if constexpr (ILB(7) || ILB(15)) nst = IL_NST();                                                \
          if constexpr (ILB(16)) { if (f.item < 0) goto il_end; }                                         \
          const bool stay = IL_SAME(KN);                                                                  \
          if (ILB(4) ? !__builtin_expect(stay, 1) : !stay) break;                                         \
          if constexpr (!ILB(7) && !ILB(15)) nst = IL_NST();                                              \
        }                                                                                                 \
      }                                                                                                   \
    }
    if constexpr (ILB(16)) { if (f.item < 0 && !(WARM && f.item == -2)) goto il_end; }
    for (;;) {
      const bool warm = WARM && f.item == -2;
      if (!ILB(16) && f.item < 0 && !warm) {  // the end, through the epilogue warps' queue
        __syncwarp();
        if (warp == 0 && lane == 0) aq_slot[qm] = -1;
        if (lane == 0) mbar_arrive(smem_addr(&aq_full[qm]));
        break;
      }
      if (warm) nb_arrive(MOE_WPN_NBID + s, 288);
      const int ntl = (f.n + 7) >> 3;
      if constexpr (!ILB(15)) nst = warm ? 1 : IL_NST();
      if constexpr (ILB(5)) {
        switch (ntl) {
          case 1: IL_PATH(1) break;
          case 2: IL_PATH(2) break;
          case 3: IL_PATH(103) break;
          case 4: IL_PATH(104) break;
          case 5: IL_PATH(105) break;
          case 6: IL_PATH(106) break;
          case 7: IL_PATH(107) break;
          default: IL_PATH(108) break;
        }
      } else if (ntl >= WGMIN) {
        switch (ntl) {
          case 3: IL_PATH(103) break;
          case 4: IL_PATH(104) break;
          case 5: IL_PATH(105) break;
          case 6: IL_PATH(106) break;
          case 7: IL_PATH(107) break;
          default: IL_PATH(108) break;
        }
      } else {
        switch (ntl) {
          case 1: IL_PATH(1) break;
          default: IL_PATH(2) break;
        }
      }
    }
il_end:  // (MOE_IL_K 65536) the end, through the epilogue warps' queue
    if constexpr (ILB(16)) {
      __syncwarp();
      if (warp == 0 && lane == 0) aq_slot[qm] = -1;
      if (lane == 0) mbar_arrive(smem_addr(&aq_full[qm]));
    }
#undef IL_STAGES
#undef IL_ZERO
#undef IL_END
#undef IL_NST
#undef IL_SAME
#undef IL_NEXT
#undef IL_PATH
#undef IL_WOFF
#undef IL_SOFF
#undef IL_XOFF
  } else
#endif
  for (;;) {
    int s, ntl;
    u32 ph;
    StageInfo f;
#ifdef MOE_TIMING
    u32 tw0;
#endif
#ifdef MOE_TIMN  // per (phase, token groups): warp 0's compute and wait cycles, items, epilogue
    const u32 cc0 = c_comp, cw0 = c_wait, cf0 = c_first;
#endif
#ifdef MOE_TIMING
    const u32 tl0 = ctimer();
#endif
    // Stage info read and dispatched once per item, except for KW = 1 with a k split, where the
    // per-stage loop measures faster.
    // Stage info read and dispatched once per item (every config)
    if constexpr (true) {
    s = it % NS;
    ph = (it / NS) & 1;
    if constexpr (SSB(16)) asm volatile("" : "+r"(s), "+r"(ph));
#ifdef MOE_TIMING
    tw0 = ctimer();
#endif
#ifdef MOE_FT_TS
    if (tid == 0 && ft_ni < 2) FTS(8 + 2 * ft_ni);
#endif
    if constexpr (W0HPK && ((MOE_W0_HPK) & 2) != 0) {
      const bool hp0 = w0hp; w0hp = 0;
      if (!hp0) mbar_wait(w0_sa<W0SA(2)>(&bars[s]), ph);
    } else {
    if (!(W0HPK && w0hp)) mbar_wait(w0_sa<W0SA(2)>(&bars[s]), ph);
    if constexpr (W0HPK) w0hp = 0;
    }
    W0TS(5, q_epi);
    if constexpr (MOE_W0_EBP == 1) W0EBT();
#ifdef MOE_TIMING
    const u32 tis = ctimer();
    c_wait += tis - tw0;
    if (it == 0 && tid == 0) tdbg[15] = gtimer();  // first stage's data in shared memory
#endif
    f = info[s];
    SSM(3)
    const bool warm = WARM && f.item == -2;
    if (f.item < 0 && !warm) {
      if constexpr (SEPIC) {  // (MOE_WPS_SEPI: the end record through the next buffer)
        const int b = q_epi % SEPN;
        unsigned char* sb = (NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384) + b * SEPB;
        mbar_wait(smem_addr(&aq_full[2 + b]), ((q_epi / SEPN) & 1) ^ 1);
        if (warp == 0 && lane == 0) (W0RHK ? reinterpret_cast<StageInfo*>(stages - 1024) + (q_epi & 3) : reinterpret_cast<StageInfo*>(sb + SEPR))->item = -1;
        __syncwarp();
        if (lane == 0) mbar_arrive(smem_addr(&aq_full[b]));
      } else
      if constexpr (AEPI) {  // the end, through the epilogue warps' queue
        __syncwarp();
        if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = -1;
        if (lane == 0) mbar_arrive(smem_addr(&aq_full[q_epi % NS]));
      } else {
        post_signal(-1, 0, 0);
      }
      break;
    }
    // (the warm-up stage's slot is released at once: its data is never used, so the producer may
    // refill it while the warm-up computes on it)
    if constexpr (NBC) { if (warm) nb_arrive(MOE_WPN_NBID + s, 288); }
    else if (warm && lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
    if constexpr (SSB(4)) asm volatile("" : "+r"(f.n));
    ntl = (f.n + 7) >> 3;
#ifdef MOE_S5R
    u32 s5c0 = 0u, s5c1 = 0u;  // (MOE_S5R: the item's C registers, row groups rw * 2 and rw * 2 + 1, rows g / g + 8)
    if constexpr (S5C) {
      const uint2 c5 = *reinterpret_cast<const uint2*>(stages + s * STAGE + MOE_COFF5);
      s5c0 = c5.x; s5c1 = c5.y;
    }
#endif
    // (MOE_ZPAD: this lane's token in the item's last group is padding)
    const bool zpl = ZPV && g >= f.n - 8 * (ntl - 1);
#ifdef MOE_CLK
    if (tid == 0 && !warm && clk_n < 14) { clkb[2 + 2 * clk_n] = gtimer(); clkb[3 + 2 * clk_n] = (u32)clock64(); ++clk_n; }
#endif
    if (tid == 0) MOE_TR(0, 1, MOE_TRI(f.item));
#ifdef MOE_WPMIX_TR
    if (tid == 0) {  // (no registers live across the stage loops: the count and the start stamp go through global memory)
      volatile int* tc = P.ctr + 300000 + 132 * 256 + (int)blockIdx.x;
      const int n0 = *tc;
      if (n0 < 64) P.ctr[300000 + ((int)blockIdx.x * 64 + n0) * 4 + 2] = (int)gtimer();
    }
#endif
#ifdef MOE_PROBE
    if (tid == 0 && !warm && !c_first_seen) { PRB(3); c_first_seen = true; }
#endif
#ifdef MOE_FT_TS
    if (ft_ni < 2) {
      if (tid == 0) { FTS(9 + 2 * ft_ni); if (ft_ni == 0) FTV(63, f.n | (f.tile << 8) | (f.phase << 16)); }
      if (ft_ni == 0 && lane == 0) FTS(12 + warp);
    }
    ++ft_ni;
#endif
#ifdef MOE_HSPL
    if (__builtin_expect(HSPLQ && f.pad0 != 0, 0)) {
      // A half down item (bs 8-16 config): self-contained, so the whole items' loop and epilogue
      // stay exactly as they were. The 8 warps as 2 row warps x 4 k warps over its 4 row groups x
      // 4 k chunks per stage; 4 stages; final y and the half's one 64-row sum-of-squares slot.
      const int hq = f.pad0;
      const int kq = kw + 2 * (rw >> 1), rq = rw & 1;
      const int wq = kq * (RGS / 2) + rq * 2, xq = (kq >> 1) * T * XP + (kq & 1) * 512;
      for (int st = 0;;) {
        const unsigned char* sbase = stages + s * STAGE;
        stage_compute<NT, 1, S6>(acc, acc2, sbase + wq * 2048 + lane * 16, sbase + WB + wq * SRG + lane * (S6 ? 12 : 8),
                                 sbase + WB + SB + g * XP + xq + tig * 32, XP);
        __syncwarp();
        if (++st == 4) break;
        if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
        if (++s == NS) { s = 0; ph ^= 1; }
        mbar_wait(smem_addr(&bars[s]), ph);
      }
      it += 4;
      {
        constexpr int SP = RB + 4;
        float* stg = reinterpret_cast<float*>(stages + s * STAGE);
        consumer_sync();  // every warp is done reading the slot
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c)
              stg[(kq * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rq + a) + g + 8 * (c >> 1)] = acc[a][b][c];
        consumer_sync();
        const float gsc = gsm[32 + f.e];
        const int nn = f.n, row0 = f.rb * RB + (hq - 1) * 64, lim = nn * 16;
        for (int o0 = 0; o0 < lim; o0 += 256) {
          const int o = o0 + tid;
          const bool live = o < lim;
          const int tok = o >> 4, r4 = o & 15;
          float sq = 0.f;
          if (live) {
            float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
            for (int k2 = 1; k2 < 4; ++k2) {
              const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
              v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
            }
            v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
            v = bf_round4(v);
            st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + row0 + 4 * r4, v);
            const float4 w = *reinterpret_cast<const float4*>(P.nw1 + row0 + 4 * r4);
            const float a = v.x * w.x, b = v.y * w.y, c = v.z * w.z, d = v.w * w.w;
            sq = a * a + b * b + c * c + d * d;
          }
#pragma unroll
          for (int s2 = 8; s2 > 0; s2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s2);
          if (live && (lane & 15) == 0) P.ssq[(size_t)(f.p0 + tok) * 64 + row0 / 64] = sq;
        }
      }
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));  // staging read: the slot is free
      post_signal(3, f.tile, f.rb);  // (3: a half down item, counted 1 of its tile's 2 per block)
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
      continue;
    }
#endif
#ifdef MOE_WZ_SDEC
    const int nst = warm ? 1 : (f.phase == 1 ? ST1 : (f.tile >= tsplit ? 16 / (KW * MOE_KSXC) : 16 / (KW * KS2)));
#else
    const int nst = warm ? 1 : (f.phase == 1 ? ST1 : 16 / (KW * (f.tile >= tsplit ? KSX : KS2)));
#endif
#ifdef MOE_PI_MARK
    if (tid == 0) atomicAdd(P.ctr + 13000, 1);
#endif
#ifdef MOE_TIMING
#define MOE_T(x) x
#else
#define MOE_T(x)
#endif
    // All of the item's stages with the token-group count fixed at compile time: the stage info
    // is read and dispatched once per item. K = NTL for mma.sync, 100 + NTL for wgmma. The
    // item's last slot stays held for the epilogue's staging.
// Multi-group tiles: the loop waits at its top, so the (fully unrolled) stage body is emitted once
// (the bottom-tested form below is inverted by the compiler, which duplicates the body). Single-
// group tiles keep the bottom-tested form, which measures faster there.
#ifdef MOE_WGX
#define MOE_WGXV true
#else
#define MOE_WGXV false
#endif
#ifdef MOE_BOT1
#define MOE_BOT1V true
#else
#define MOE_BOT1V false
#endif
#ifndef MOE_WGSN_NT
#define MOE_WGSN_NT 8  // (v942: MOE_WGSN only in the configs with NT <= this)
#endif
#ifdef MOE_WGSN
#define MOE_WGSNV true
#ifdef MOE_WGSM
#define MOE_WGSN_M (MOE_WGSM)
#else
#define MOE_WGSN_M 0x8888
#endif
#ifndef MOE_WGSN_PRE
#define MOE_WGSN_PRE 0
#endif
#else
#define MOE_WGSNV false
#define MOE_WGSN_M 0x8888
#define MOE_WGSN_PRE 0
#endif
// (MOE_WGSN, v941: see the header; the item's last slot stays held for the epilogue as in MOE_RUN_ITEM_TOP)
#define MOE_RUN_ITEM_WGS(K)                                                                              \
    {                                                                                                    \
      const unsigned char* sbase = stages + s * STAGE;                                                   \
      uint4 qw[2][4];                                                                                    \
      uint2 sv0 = make_uint2(0u, 0u), sv1 = make_uint2(0u, 0u);                                          \
      u32 s6w0 = 0, s6w1 = 0, s6w2 = 0;                                                                  \
      u32 R6[8];                                                                                         \
      u32 A[16][2][4];                                                                                   \
      wg_load<S6>(qw, sv0, sv1, s6w0, s6w1, s6w2, sbase + MOE_WOFF, sbase + MOE_SOFF);                   \
      wgs_r6<S6>(R6, s6w0, s6w1, s6w2);                                                                  \
      wgs_dec<(K) - 100, S6, 0, MOE_WGSN_PRE>(A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2);                    \
      for (int st = 0; st < nst; ++st) {                                                                 \
        MOE_T(const u32 tc0 = ctimer(); if (st == 0) c_istart += tc0 - tis; u32 twn = 0;)                \
        wgs_body<NT, (K) - 100, S6, MOE_WGSN_M, MOE_WGSN_PRE>(acc, A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2, smem_addr(sbase + WB + SB), T); \
        if (st + 1 < nst) {                                                                              \
          const int sp = s;                                                                              \
          if (++s == NS) { s = 0; ph ^= 1; }                                                             \
          MOE_T(const u32 tw1 = ctimer();)                                                               \
          mbar_wait(smem_addr(&bars[s]), ph);                                                            \
          MOE_T(twn = ctimer() - tw1; c_wait += twn;)                                                    \
          sbase = stages + s * STAGE;                                                                    \
          wg_load<S6>(qw, sv0, sv1, s6w0, s6w1, s6w2, sbase + MOE_WOFF, sbase + MOE_SOFF);               \
          wgs_r6<S6>(R6, s6w0, s6w1, s6w2);                                                              \
          wgs_dec<(K) - 100, S6, 0, MOE_WGSN_PRE>(A, qw, R6, sv0, sv1, s6w0, s6w1, s6w2);                \
          wg_wait<0>();                                                                                  \
          __syncwarp();                                                                                  \
          if constexpr (NBC) nb_arrive(MOE_WPN_NBID + sp, 288);                                          \
          else if (lane == 0) mbar_arrive(smem_addr(&bars[NS + sp]));                                    \
        } else {                                                                                         \
          wg_wait<0>();                                                                                  \
          __syncwarp();                                                                                  \
        }                                                                                                \
        pin_acc<NT>(acc);                                                                                \
        MOE_T(c_comp += ctimer() - tc0 - twn; c_stages += 1; if (lane == 0) wcomp += ctimer() - tc0 - twn; if (st == 0) c_first += ctimer() - tc0 - twn;) \
      }                                                                                                  \
    }
#define MOE_DSKV(K) ((K) < 100 && ds_code(RW, KW, NT, (K), MW) != 0 && S6 && MOE_S6OV && !ZPV && !MOE_XB0V && !F16MSV)
#define MOE_RUN_ITEM(K)                                                                                  \
    if constexpr (CDZK && !((MOE_CGS_DZF) & (8 | 64))) cdz_zero<((K) >= 100 ? (K) - 100 : (K)), NT>(acc);  \
    if constexpr (NT == 1 || ((K) == 1 && MOE_BOT1V)) { MOE_RUN_ITEM_BOT(K) }                            \
    else if constexpr ((K) >= 100 && MOE_WGSNV && HASWG && MW >= MOE_WGS_MW && NT <= MOE_WGSN_NT && !F16V && !MOE_NOC && !MOE_XB0V) { MOE_RUN_ITEM_WGS(K) } \
    else if constexpr ((K) >= 100 && MOE_WGXV && !MOE_NOC && !MOE_XB0V) {                               \
      item_compute_wg<NT, (K) - 100, S6, NS, STAGE, WB + SB>(acc, stages, bars, s, ph, nst, MOE_WOFF, MOE_SOFF, T, lane); \
    } else if constexpr ((K) >= 100 && F16V && WGPU > 1 && !S6 && !MOE_NOC && !MOE_XB0V) {             \
      if (nst % WGPU == 0) {                                                                             \
        item_compute_wgh<NT, (K) - 100, WGPU, NS, STAGE, WB + SB>(hacc, stages, bars, s, ph, nst, MOE_WOFF, MOE_SOFF, T, lane); \
      } else { MOE_RUN_ITEM_TOP(K) }                                                                     \
    } else { MOE_RUN_ITEM_TOP(K) }
#define MOE_RUN_ITEM_BOT(K)                                                                              \
    DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr;                                                     \
    static_assert(!(MOE_DSKV(K) && ds_def(ds_code(RW, KW, NT, (K), MW)) != 0), "MOE_DS DEF: not with MOE_BOT1"); \
    for (int st = 0;;) {                                                                                 \
      MOE_T(const u32 tc0 = ctimer();)                                                                   \
      MOE_WTR0(st)                                                                                       \
      const unsigned char* sbase = stages + s * STAGE;                                                   \
      const unsigned char* wbase = sbase + MOE_WOFF;                                                     \
      const unsigned char* sclb = sbase + MOE_SOFF;                                                      \
      if constexpr (MOE_NOC) {                                                                           \
      } else if constexpr ((K) >= 100) {                                                                 \
        if constexpr (HASWG && F16V) stage_compute_wgh<NT, (K) - 100, S6>(hacc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); \
        MOE_S5WG(K) \
        else if constexpr (HASWG) stage_compute_wg<NT, (K) - 100, S6, WGSPL>(acc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); \
      } else {                                                                                           \
        if constexpr (F16MSV) stage_compute_h<NT, (K), S6, ZPV && !MOE_XB0V>(hacc, wbase, sclb, (MOE_XB0V ? stages - WB - SB - g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); \
        MOE_S5DS(K) \
        else if constexpr (MOE_DSKV(K)) stage_ds_c<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, wbase, sclb, sbase + MOE_XOFF, XP, ds_cr); \
        MOE_S5BR(K) \
        else stage_compute<NT, (K), S6, ZPV && !MOE_XB0V>(acc, acc2, wbase, sclb, (MOE_XB0V ? stages - WB - SB - g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); \
      }                                                                                                  \
      __syncwarp();                                                                                      \
      SSM(5)                                                                                             \
      MOE_WTR1(st)                                                                                       \
      MOE_T(c_comp += ctimer() - tc0; c_stages += 1; if (lane == 0) wcomp += ctimer() - tc0;)            \
      if (++st == nst) break;                                                                            \
      if constexpr (NBC) nb_arrive(MOE_WPN_NBID + s, 288);                                               \
      else if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));                                         \
      if (++s == NS) { s = 0; ph ^= 1; }                                                                 \
      MOE_T(tw0 = ctimer();)                                                                             \
      mbar_wait(smem_addr(&bars[s]), ph);                                                                \
      MOE_T(c_wait += ctimer() - tw0;)                                                                   \
    }
#define MOE_RUN_ITEM_TOP(K)                                                                              \
    DsCarry<((K) >= 1 && (K) <= 4) ? (K) : 1> ds_cr;                                                     \
    if constexpr (MOE_DSKV(K) && ds_def(ds_code(RW, KW, NT, (K), MW)) != 0) ds_czero(ds_cr);             \
    for (int st = 0; st < nst; ++st) {                                                                   \
      if (st > 0) {  /* the previous stage's release and this stage's wait */                           \
        SSM(7)                                                                                           \
        MOE_T(const u32 tr0 = ctimer();)                                                                 \
        if constexpr (NBC) nb_arrive(MOE_WPN_NBID + s, 288);                                             \
        else if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));                                       \
        if (++s == NS) { s = 0; ph ^= 1; }                                                               \
        MOE_T(tw0 = ctimer(); c_rel += tw0 - tr0;)                                                       \
        mbar_wait(smem_addr(&bars[s]), ph);                                                              \
        MOE_T(c_wait += ctimer() - tw0;)                                                                 \
      }                                                                                                  \
      MOE_T(const u32 tc0 = ctimer(); if (st == 0) c_istart += tc0 - tis;)                               \
      MOE_WTR0(st)                                                                                       \
      const unsigned char* sbase = stages + s * STAGE;                                                   \
      const unsigned char* wbase = sbase + MOE_WOFF;                                                     \
      const unsigned char* sclb = sbase + MOE_SOFF;                                                      \
      if constexpr (MOE_NOC) {                                                                           \
      } else if constexpr ((K) >= 100) {                                                                 \
        if constexpr (HASWG && F16V) stage_compute_wgh<NT, (K) - 100, S6>(hacc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); \
        MOE_S5WG(K) \
        else if constexpr (HASWG) stage_compute_wg<NT, (K) - 100, S6, WGSPL>(acc, wbase, sclb, smem_addr((MOE_XB0V ? stages : sbase) + WB + SB), T); \
      } else {                                                                                           \
        if constexpr (F16MSV) stage_compute_h<NT, (K), S6, ZPV && !MOE_XB0V>(hacc, wbase, sclb, (MOE_XB0V ? stages - WB - SB - g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); \
        MOE_S5DS(K) \
        else if constexpr (MOE_DSKV(K)) stage_ds_c<ds_code(RW, KW, NT, (K), MW), NT, (K)>(acc, acc2, wbase, sclb, sbase + MOE_XOFF, XP, ds_cr); \
        MOE_S5BR(K) \
        else stage_compute<NT, (K), S6, ZPV && !MOE_XB0V>(acc, acc2, wbase, sclb, (MOE_XB0V ? stages - WB - SB - g * XP - kw * 512 - tig * 32 + WB + SB : sbase) + MOE_XOFF, XP, zpl ? zbase : sbase + MOE_XOFF + ((K) - 1) * 8 * XP); \
      }                                                                                                  \
      __syncwarp();                                                                                      \
      SSM(6)                                                                                             \
      MOE_WTR1(st)                                                                                       \
      MOE_T(c_comp += ctimer() - tc0; c_stages += 1; if (lane == 0) wcomp += ctimer() - tc0; if (st == 0) c_first += ctimer() - tc0;) \
    }  \
    if constexpr (MOE_DSKV(K)) ds_flush<ds_code(RW, KW, NT, (K), MW), NT, ((K) >= 1 && (K) <= 4) ? (K) : 1>(acc, acc2, ds_cr);
    if constexpr (CDZK && ((MOE_CGS_DZF) & (1 | 8))) {
      if constexpr ((MOE_CGS_DZF) & 8) {
#pragma unroll
        for (int b = 0; b < NT; ++b) {
          if (b < ntl) {
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
              for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
          } else {
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
              for (int c = 0; c < 4; ++c) asm volatile("" : "=f"(acc[a][b][c]));
          }
        }
      } else {
        cdz_undef<0, NT>(acc);
      }
    }
#define CDZ_CASE(K) if constexpr (CDZK && ((MOE_CGS_DZF) & 64) && !((MOE_CGS_DZF) & 8)) cdz_zero<((K) >= 100 ? (K) - 100 : (K)), NT>(acc);
    if (!warm) W0TS(6, q_epi);
    if constexpr (W0RHK) {  // (MOE_W0_RH: the record into entry q % 4 of the array in the gap before the ring)
      static_assert(!W0RHK || 2 * RPAD >= 1024, "MOE_W0_RH: the gap before the ring");
      if (!warm && warp == (MOE_W0_RHW) && lane == 0) reinterpret_cast<StageInfo*>(stages - 1024)[q_epi & 3] = f;
    }
    if constexpr (MOE_W0_EBP == 0) { if (!warm) W0EBT(); }
    if constexpr (SSB(14)) asm volatile("" : "+r"(ntl));
    if (HASWG && ntl >= WGMIN) {
      if constexpr (HASWG) {
        switch (ntl) {
          case 2: if constexpr (WGMIN <= 2) { CDZ_CASE(102) MOE_RUN_ITEM(102) } break;  // (no code for paths WGMIN rules out)
          case 3:
#ifdef MOE_W3AS4
            // (MOE_W3AS4: 17-24 token tiles on n32 wgmmas; the 8 padded columns read stale shared
            // memory, but wgmma columns are independent and only real tokens are stored)
            if constexpr (WGMIN <= 3 && F16V) { MOE_RUN_ITEM(104) } else
#endif
            if constexpr (WGMIN <= 3) { CDZ_CASE(103) MOE_RUN_ITEM(103) } break;
          case 4: if constexpr (WGMIN <= 4) { CDZ_CASE(104) MOE_RUN_ITEM(104) } break;
          case 5: if constexpr (NT >= 5) { CDZ_CASE(105) MOE_RUN_ITEM(105) } break;
          case 6: if constexpr (NT >= 6) { CDZ_CASE(106) MOE_RUN_ITEM(106) } break;
          case 7: if constexpr (NT >= 7) { CDZ_CASE(107) MOE_RUN_ITEM(107) } break;
          default: if constexpr (NT >= 8) { CDZ_CASE(108) MOE_RUN_ITEM(108) } break;
        }
      }
    } else {
#ifdef MOE_DEADACC
#define MOE_DEAD_ABOVE(K)                                                                                \
      if constexpr ((K) < NT && CDZK) {                                                                  \
        if constexpr ((MOE_CGS_DZF) & 4) cdz_undef<((K) < NT ? (K) : 0), NT>(acc);                       \
        _Pragma("unroll") for (int a = 0; a < 2; ++a)                                                    \
          _Pragma("unroll") for (int b = (K); b < NT; ++b)                                               \
            _Pragma("unroll") for (int c = 0; c < 4; ++c) acc2[a][b][c] = 0.f;                           \
      } else if constexpr ((K) < NT) {                                                                   \
        _Pragma("unroll") for (int a = 0; a < 2; ++a)                                                    \
          _Pragma("unroll") for (int b = (K); b < NT; ++b)                                               \
            _Pragma("unroll") for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }   \
      }
#else
#define MOE_DEAD_ABOVE(K)
#endif
      switch (ntl) {
        case 1: CDZ_CASE(1) MOE_RUN_ITEM(1) MOE_DEAD_ABOVE(1) break;
        case 2: if constexpr (NT >= 2) { CDZ_CASE(2) MOE_RUN_ITEM(2) MOE_DEAD_ABOVE(2) } break;
        case 3: if constexpr (NT >= 3 && (!HASWG || WGMIN > 3)) { CDZ_CASE(3) MOE_RUN_ITEM(3) MOE_DEAD_ABOVE(3) } break;  // (none for wgmma's sizes)
        default: if constexpr (NT >= 4 && (!HASWG || WGMIN > 4)) { CDZ_CASE((NT < 4 ? NT : 4)) MOE_RUN_ITEM((NT < 4 ? NT : 4)) MOE_DEAD_ABOVE((NT < 4 ? NT : 4)) } break;
      }
#undef CDZ_CASE
#undef MOE_DEAD_ABOVE
    }
#undef MOE_RUN_ITEM
#undef MOE_RUN_ITEM_BOT
#undef MOE_RUN_ITEM_TOP
#undef MOE_RUN_ITEM_WGS
#undef MOE_DSKV
    it += nst;
    SSM(13)
    if constexpr (F16V) {
      if (F16MSV || ntl >= WGMIN) {  // the f16 accumulators into the fp32 layout the epilogues read
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < NT; ++b) {
            h2f2(hacc[a][b][0], acc[a][b][0], acc[a][b][1]);
            h2f2(hacc[a][b][1], acc[a][b][2], acc[a][b][3]);
            if constexpr (F16R) {
              // (2^-7 products against the 2^-8 the epilogues expect; MOE_S6O's 6-bit configs: MOE_S6O_HF)
              constexpr float hf = (S6 && MOE_S6OV) ? MOE_S6O_HF : 0.5f;
              acc[a][b][0] *= hf; acc[a][b][1] *= hf; acc[a][b][2] *= hf; acc[a][b][3] *= hf;
            }
            hacc[a][b][0] = 0u; hacc[a][b][1] = 0u;
          }
      }
    }
    if (!warm) { W0TS(0, q_epi); W0TSV(7, q_epi, f.phase | (ntl << 8) | (f.n << 16)); }
    if constexpr (W0HPPOS == 1) { if (!warm) W0HPT(); }
#ifdef MOE_IT_S6E
    if constexpr (S6 && MOE_S6OV && !ITE && !W0SEK && !W0SXK) {
#else
    if constexpr (S6 && MOE_S6OV) {
#endif
      // (MOE_S6O: the BF16 tiles' products are E2M1 * s * 2^-14: 64x the 8-bit path's 2^-8)
      if (!(F16MSV || (F16V && ntl >= WGMIN))) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[a][b][c] *= 64.f;
      }
    }
    if (warm) {  // (warm-up stage: results dropped, slot released)
      if (tid == 0) MOE_TR(0, 16, 0);  // (trace: the warm-up stage's compute done)
      if constexpr (W0CSK && WARM && MOE_W0_CSW == 1) {  // (MOE_W0_CS: one warm-up stage shifts every item's last slot by one)
        if (tid == 0)
          for (int i = 0; i < NS; ++i) aq_slot[i] = W0CSV(i, 1);
      }
      if constexpr (CDZK && ((MOE_CGS_DZF) & 32)) {
        cdz_undef<0, NT>(acc);
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc2[a][b][c] = 0.f;
      } else
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#pragma unroll
          for (int c = 0; c < 4; ++c) { acc[a][b][c] = 0.f; acc2[a][b][c] = 0.f; }
      __syncwarp();
      continue;
    }
#ifdef MOE_TIMING
    c_iend += ctimer();  // (minus the epilogue start below)
#endif
#ifdef MOE_TIMN
    if (tid == 0) {
      int* tn = P.ctr + 16100 + ((f.phase - 1) * 9 + ntl) * 4;
      atomicAdd(tn, (int)(c_comp - cc0)); atomicAdd(tn + 1, (int)(c_wait - cw0)); atomicAdd(tn + 2, 1);
    }
#endif
#ifdef MOE_TIMF  // per (phase, ntl): first-stage compute cycles, and the item's index on this CTA
    if (tid == 0) { int* tf = P.ctr + 16384 + 900 + ((f.phase - 1) * 9 + ntl) * 4; atomicAdd(tf, (int)(c_first - cf0)); atomicAdd(tf + 1, 1); if (c_items == 0) { atomicAdd(tf + 2, (int)(c_first - cf0)); atomicAdd(tf + 3, 1); } }
#endif
#ifdef MOE_TIMW  // per warp: wgmma-item compute cycles by phase (warp's own c_comp delta)
    if (lane == 0 && HASWG && ntl >= WGMIN) atomicAdd(P.ctr + 16384 + 800 + (f.phase - 1) * 8 + warp, (int)(c_comp - cc0));
#endif
    } else {
    s = it % NS;
    ph = (it / NS) & 1;
#ifdef MOE_TIMING
    tw0 = ctimer();
#endif
    mbar_wait(smem_addr(&bars[s]), ph);
#ifdef MOE_TIMING
    c_wait += ctimer() - tw0;
    if (it == 0 && tid == 0) tdbg[15] = gtimer();  // first stage's data in shared memory
#endif
    f = info[s];
    if (f.item < 0) {
      post_signal(-1, 0, 0);
      break;
    }
    if (tid == 0 && f.st == 0) MOE_TR(0, 1, f.item);
    ntl = (f.n + 7) >> 3;
#ifdef MOE_TIMING
    const u32 tc0 = ctimer();
#endif
    const unsigned char* sbase = stages + s * STAGE;
    const unsigned char* wbase = sbase + (kw * RGS + rw * 2) * 2048 + lane * 16;
    const unsigned char* sclb = sbase + WB + (kw * RGS + rw * 2) * 256 + lane * 8;
    const unsigned char* xbase = (MOE_XB0V ? stages : sbase) + WB + SB + g * XP + kw * 512 + tig * 32;
    if (MOE_NOC) {
    } else if (HASWG && ntl >= WGMIN) {
      if constexpr (HASWG) {
        const u32 xaddr = smem_addr((MOE_XB0V ? stages : sbase) + WB + SB);
        switch (ntl) {
          case 3: stage_compute_wg<NT, 3>(acc, wbase, sclb, xaddr, T); break;
          case 4: stage_compute_wg<NT, 4>(acc, wbase, sclb, xaddr, T); break;
          case 5: if constexpr (NT >= 5) stage_compute_wg<NT, 5>(acc, wbase, sclb, xaddr, T); break;
          case 6: if constexpr (NT >= 6) stage_compute_wg<NT, 6>(acc, wbase, sclb, xaddr, T); break;
          case 7: if constexpr (NT >= 7) stage_compute_wg<NT, 7>(acc, wbase, sclb, xaddr, T); break;
          default: if constexpr (NT >= 8) stage_compute_wg<NT, 8>(acc, wbase, sclb, xaddr, T); break;
        }
      }
    } else {
      switch (ntl) {
        case 1: stage_compute<NT, 1>(acc, acc2, wbase, sclb, xbase, XP); break;
        case 2: if constexpr (NT >= 2) stage_compute<NT, 2>(acc, acc2, wbase, sclb, xbase, XP); break;
        case 3: if constexpr (NT >= 3) stage_compute<NT, 3>(acc, acc2, wbase, sclb, xbase, XP); break;
        default: if constexpr (NT >= 4) stage_compute<NT, (NT < 4 ? NT : 4)>(acc, acc2, wbase, sclb, xbase, XP); break;
      }
    }
    __syncwarp();
#ifdef MOE_TIMING
    c_comp += ctimer() - tc0; c_stages += 1;
    if (lane == 0) wcomp += ctimer() - tc0;
#endif
    if (lane == 0 && !f.last) mbar_arrive(smem_addr(&bars[NS + s]));
    ++it;
    if (!f.last) continue;
    }

    // ------------------------------ item epilogue ------------------------------
    // The item's last stage slot stays held. Each warp stages its fp32 accumulators there
    // (token-major, one copy per k-warp); then all 256 consumer threads sum the k-warps, apply
    // SwiGLU or the global scale and write 16-byte coalesced stores, and the slot is released.
#ifdef MOE_SPLITACC
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) { acc[a][b][c] += acc2[a][b][c]; acc2[a][b][c] = 0.f; }
#endif
#ifdef MOE_TIMING
    const u32 te0 = ctimer();
    c_iend -= te0;
#endif
    if (tid == 0) MOE_TR(0, 2, MOE_TRI(f.item));
#ifdef MOE_E2T
    if (tid == 0) { E2C(1); if (f.phase >= 2) E2TM(f.tile, 0); }
#endif
    if constexpr (SEPIC) {
      // (MOE_WPS_SEPI) no CTA barrier: the last slot is free once this warp is done with it, the accumulators go to
      // buffer q_epi % SEPN, and warps 10-11 take the rest of the epilogue
      const int b = q_epi % SEPN;
      unsigned char* sb = (NT == 1 ? stages + NS * STAGE + 16384 : stages - 16384) + b * SEPB;
      if constexpr (W0ETK) {  // (MOE_W0_ET: the buffer test first, waited on only if it failed; MOE_W0_ETF form bits)
        const u32 wb = w0_sa<W0SA(1)>(&aq_full[2 + b]);
        const u32 wp = ((q_epi / SEPN) & 1) ^ 1;
        if constexpr (((MOE_W0_ETF) & 2) != 0) {  // (release first, then the test)
          __syncwarp();
          if (lane == 0) mbar_arrive(w0_sa<W0SA(1)>(&bars[NS + s]));
        }
        bool fr = ((MOE_W0_ETF) & 1) ? mbar_test(wb, wp) : mbar_try(wb, wp);
        if constexpr (((MOE_W0_ETF) & 2) == 0) {
          __syncwarp();
          if (lane == 0) mbar_arrive(w0_sa<W0SA(1)>(&bars[NS + s]));
        }
        if constexpr (((MOE_W0_ETF) & 4) != 0) { while (!fr) fr = mbar_try(wb, wp); }
        else if (!fr) mbar_wait(wb, wp);
      } else {
      __syncwarp();
      if (lane == 0) mbar_arrive(w0_sa<W0SA(1)>(&bars[NS + s]));
      W0TS(1, q_epi);
      if (!(W0EBK && w0eb)) mbar_wait(w0_sa<W0SA(1)>(&aq_full[2 + b]), ((q_epi / SEPN) & 1) ^ 1);
      }
      W0TS(2, q_epi);
      if constexpr (W0HPPOS == 0) W0HPT();
      {
        float* stg = reinterpret_cast<float*>(sb);
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b2 = 0; b2 < NT; ++b2)
            if (b2 == 0 || b2 < ntl)
#pragma unroll
            for (int c = 0; c < 4; ++c)
              stg[(kw * T + b2 * 8 + 2 * tig + (c & 1)) * SEPSP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = W0SXK ? acc[a][b2][c] * 64.f : acc[a][b2][c];
      }
#ifdef MOE_W0_RWB
      if (warp == (MOE_W0_RW)) {  // (MOE_W0_RWB: a branch; the block is opaque to if-conversion)
        asm volatile("" ::: "memory");
        if (lane == 0) {
          if constexpr (MOE_W0_RAV) {
            const u32 ra = (u32)__cvta_generic_to_shared(sb + SEPR);
            const int4* fp = reinterpret_cast<const int4*>(&f);
            asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(ra), "r"(fp[0].x), "r"(fp[0].y), "r"(fp[0].z), "r"(fp[0].w) : "memory");
            asm volatile("st.shared.v4.b32 [%0 + 16], {%1, %2, %3, %4};" :: "r"(ra), "r"(fp[1].x), "r"(fp[1].y), "r"(fp[1].z), "r"(fp[1].w) : "memory");
            asm volatile("st.shared.v4.b32 [%0 + 32], {%1, %2, %3, %4};" :: "r"(ra), "r"(fp[2].x), "r"(fp[2].y), "r"(fp[2].z), "r"(fp[2].w) : "memory");
          } else *reinterpret_cast<StageInfo*>(sb + SEPR) = f;
        }
      }
#else
      if constexpr (W0RHK) {} else  // (MOE_W0_RH: written at the item's head)
      if (warp == (MOE_W0_RW) && lane == 0) {
        if constexpr (MOE_W0_RAV) {
          const u32 ra = (u32)__cvta_generic_to_shared(sb + SEPR);
          const int4* fp = reinterpret_cast<const int4*>(&f);
          asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};" :: "r"(ra), "r"(fp[0].x), "r"(fp[0].y), "r"(fp[0].z), "r"(fp[0].w) : "memory");
          asm volatile("st.shared.v4.b32 [%0 + 16], {%1, %2, %3, %4};" :: "r"(ra), "r"(fp[1].x), "r"(fp[1].y), "r"(fp[1].z), "r"(fp[1].w) : "memory");
          asm volatile("st.shared.v4.b32 [%0 + 32], {%1, %2, %3, %4};" :: "r"(ra), "r"(fp[2].x), "r"(fp[2].y), "r"(fp[2].z), "r"(fp[2].w) : "memory");
        } else *reinterpret_cast<StageInfo*>(sb + SEPR) = f;
      }
#endif
      W0TS(3, q_epi);
      __syncwarp();
      if (lane == 0) mbar_arrive(w0_sa<W0SA(1)>(&aq_full[b]));
      W0TS(4, q_epi);
      if constexpr (W0HPPOS == 2) W0HPT();
#ifdef MOE_E2T
      if (lane == 0 && f.phase >= 2) E2TM(f.tile, 5);
#endif
      ++q_epi;
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b2 = 0; b2 < NT; ++b2)
#pragma unroll
          for (int c = 0; c < 4; ++c) acc[a][b2][c] = 0.f;
      if (tid == 0) MOE_TR(0, 3, MOE_TRI(f.item));
      continue;
    }
    if constexpr (DEPI) {
      // One k-warp: each output's accumulators are in one thread (gate and up rows of an
      // intermediate in the same fragment), so the warp stores its rows straight from registers:
      // no staging, no consumer barrier, and the slot is released before the stores.
      static_assert(!SSQ, "the direct epilogue writes no sum-of-squares slots");
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));
      const int nn = f.n;
      if (f.phase == 1) {
        const float gsc = gsm[f.e];
        const bool wgd = HASWG && ntl >= WGMIN;  // (the tile's down GEMM runs on wgmma: its layout)
        unsigned char* ib = reinterpret_cast<unsigned char*>(P.inter) + (size_t)f.tile * (16 / KW) * T * XP;
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int cl = 0; cl < 2; ++cl) {
              const int tok = b * 8 + 2 * tig + cl;
              if (tok < nn) {
                const float g0 = acc[a][b][cl] * gsc, u0 = acc[a][b][2 + cl] * gsc;
                const u16 h = f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0);
                const int ig = (RB / 2) * f.rb + 8 * (2 * rw + a) + g;
                if (wgd) reinterpret_cast<u16*>(ib)[wg_xoff(tok, ig, T)] = h;
                else *reinterpret_cast<u16*>(ib + ((size_t)(ig / KST) * T + tok) * XP + (ig % KST) * 2) = h;
              }
            }
      } else {
        const float gsc = gsm[32 + f.e];
        const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
          for (int b = 0; b < NT; ++b)
#pragma unroll
            for (int c = 0; c < 4; ++c) {
              const int tok = b * 8 + 2 * tig + (c & 1);
              if (tok < nn) {
                const int orow = f.rb * RB + 16 * (2 * rw + a) + g + 8 * (c >> 1);
                const float v = acc[a][b][c] * gsc;
                if (full_k) P.yh[(size_t)(f.p0 + tok) * 4096 + orow] = f2bf(v);
                else P.ypart[((size_t)f.ks * P.pmax + f.p0 + tok) * 4096 + orow] = v;
              }
            }
      }
    } else {
    {
      constexpr int SP = RB + 4;  // floats per staged token row; the +4 keeps fragment stores conflict-free
      static_assert(MOE_XB0V || KW * T * SP * 4 <= STAGE, "epilogue staging must fit in one stage slot");
      const bool itxs = ITX && ntl <= 2;  // (MOE_IT_XS: staged past the stage's activation rows)
      const bool it2xs = IT2X && ntl == 1;  // (MOE_IT2_XS: the same past row 8 in the bs17-32 kernel)
      float* stg = reinterpret_cast<float*>(stages + (MOE_XB0V ? 0 : (W0CSSK ? NS - 1 : s)) * STAGE + (itxs ? ITXOFF : 0) + (it2xs ? IT2XOFF : 0));
      W0TS(1, q_epi);
      if constexpr (!(ITK && MOE_IT_BSV) && !(IT2K && MOE_IT2_BSV)) { if (MOE_IT_XSBV || (IT2K && MOE_IT2_XSBV) || !(itxs || it2xs)) consumer_sync(); }  // every warp is done reading the slot
#ifdef MOE_IT_DB
      if (ITD && f.phase == 2 && (f.tile >= tsplit ? MOE_KSXE : KS2) == 1) {
        // (MOE_IT_DB) the full-k down item's BF16 y rows, [tok][528 B]: stmatrix.trans of the 4 8x8 blocks of (a, c / 2)
        const float sc = gsm[32 + f.e] * 64.f;
        const u32 sb0 = smem_addr(stg) + (lane & 7) * 528 + (16 * (2 * rw + (lane >> 4)) + 8 * ((lane >> 3) & 1)) * 2;
#pragma unroll
        for (int b = 0; b < NT; ++b)
          if (b < ntl)
            asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
                         :: "r"(sb0 + b * 8 * 528), "r"(it_pk(acc[0][b][0] * sc, acc[0][b][1] * sc)), "r"(it_pk(acc[0][b][2] * sc, acc[0][b][3] * sc)),
                            "r"(it_pk(acc[1][b][0] * sc, acc[1][b][1] * sc)), "r"(it_pk(acc[1][b][2] * sc, acc[1][b][3] * sc)) : "memory");
      } else
#endif
      if constexpr ((ITX && (MOE_IT_XSF_M & 1)) || (IT2X && (MOE_IT_XSF_M & 2))) {
        // (MOE_IT_XSF) token group outer, one branch per group: no predicated-off stores of the empty groups
        constexpr int XG = ITX ? 2 : 1;  // (the XS items' groups)
#pragma unroll
        for (int b = 0; b < XG; ++b)
          if (b < ntl)
#pragma unroll
          for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int c = 0; c < 4; ++c)
              stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
        if (!(itxs || it2xs)) {
#pragma unroll
          for (int b = XG; b < NT; ++b)
            if (b < ntl)
#pragma unroll
            for (int a = 0; a < 2; ++a)
#pragma unroll
              for (int c = 0; c < 4; ++c)
                stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
        }
      } else
      if (!((ITK && MOE_IT_BSTV) || (IT2K && MOE_IT2_BSTV)) || P.M < 0)  // (MOE_IT_BST / MOE_IT2_BST: runtime-false guard, timing only)
#pragma unroll
      for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < NT; ++b)
#ifdef MOE_STAGE_NTL
          if (NT == 1 || b < ntl)  // (the item's token groups only: the epilogue reads its nn tokens)
#endif
#pragma unroll
          for (int c = 0; c < 4; ++c)
#ifdef MOE_IT_BSH
            if (!ITK || a == 0 || P.M < 0)  // (MOE_IT_BSH: timing only, half the staging stores: row group 0 of each warp)
#endif
            stg[(kw * T + b * 8 + 2 * tig + (c & 1)) * SP + 16 * (2 * rw + a) + g + 8 * (c >> 1)] = acc[a][b][c];
      if constexpr (AEPI) {
        W0TS(2, q_epi);
        if constexpr (W0HPPOS == 0) W0HPT();
#ifdef MOE_WPA_TMP
        // (v719) the staging writes, read by the epilogue's bulk copy (async proxy)
#ifdef MOE_IT_GC
        if constexpr (ITG && MOE_IT_GCN >= 64) {} else  // (MOE_IT_GC: no async-proxy reader of the staging)
        if (!(ITG && f.n <= MOE_IT_GCN))
#endif
        if constexpr (MOE_WPA_BUFB > 0 && !MOE_XB0V && !(ITK && MOE_IT_BFV) && !(IT2K && MOE_IT2_BFV)) asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        W0TS(3, q_epi);
        __syncwarp();
        if constexpr (W0CSK) {  // (MOE_W0_CS: the entry already holds this slot; MOE_W0_CSK: codegen-form knobs)
          if constexpr (((MOE_W0_CSK) & 1) != 0) asm volatile("" :: "r"(s));
          if constexpr (((MOE_W0_CSK) & 2) != 0) asm volatile("" :: "r"(q_epi % NS));
          if constexpr (((MOE_W0_CSK) & 4) != 0) asm volatile("" :: "r"(s), "r"(q_epi % NS));
          if constexpr (((MOE_W0_CSK) & 8) != 0) asm volatile("" ::: "memory");
          if constexpr (((MOE_W0_CSK) & 16) != 0) { if (P.M < 0 && warp == 0 && lane == 0) aq_slot[q_epi % NS] = s; }  // (never: M >= 1)
          if constexpr (((MOE_W0_CSK) & 32) != 0) { if (P.M < 0) aq_slot[q_epi % NS] = s; }  // (never)
          if constexpr (((MOE_W0_CSK) & 64) != 0) __syncwarp();
        } else
#ifdef MOE_IT_AQW
        if (warp == (ITK ? (MOE_IT_AQW) : 0) && lane == 0) aq_slot[q_epi % NS] = s;  // (MOE_IT_AQW: not the critical warp 0)
#else
        if (warp == 0 && lane == 0) aq_slot[q_epi % NS] = s;
#endif
#ifdef MOE_WPA_ET
        if (warp == 0 && lane == 0 && q_epi < 64) P.ctr[MOE_WPA_ETB + (blockIdx.x * 64 + q_epi) * 8 + 5] = (int)wpa_clk();
#endif
        if (lane == 0) mbar_arrive(w0_sa<W0SA(4)>(&aq_full[W0QMK ? q_em : q_epi % NS]));
        W0TS(4, q_epi);
        if constexpr (W0HPPOS == 2) W0HPT();
        ++q_epi;
        if constexpr (W0QMK) {
          if constexpr (((MOE_W0_QMF) & 1) != 0) q_em = q_em == NS - 1 ? 0 : q_em + 1;
          else { ++q_em; if (q_em == NS) q_em = 0; }
        }
#ifdef MOE_TIMING
        c_red += ctimer() - te0;
#endif
      } else {
      consumer_sync();
#ifdef MOE_TIMING
      const u32 te2 = ctimer();
      c_red += te2 - te0;
#endif
      const int nn = f.n;
      if (f.phase == 1) {
        // gate rows 16 j + 0..7 and up rows 16 j + 8..15 of the item give intermediate 8 j + 0..7
        const float gsc = gsm[f.e];
        auto swiglu2 = [&](int tok, int row) -> u32 {  // rows row, row + 1 (gate) and +8 (up)
          float g0 = 0.f, g1 = 0.f, u0 = 0.f, u1 = 0.f;
#pragma unroll
          for (int k2 = 0; k2 < KW; ++k2) {
            const float* r = stg + (k2 * T + tok) * SP + row;
            const float2 gv = *reinterpret_cast<const float2*>(r), uv = *reinterpret_cast<const float2*>(r + 8);
            g0 += gv.x; g1 += gv.y; u0 += uv.x; u1 += uv.y;
          }
          g0 *= gsc; g1 *= gsc; u0 *= gsc; u1 *= gsc;
          return (u32)f2bf(__fdividef(g0, 1.f + __expf(-g0)) * u0) | ((u32)f2bf(__fdividef(g1, 1.f + __expf(-g1)) * u1) << 16);
        };
        if (HASWG && ntl >= WGMIN) {
          // the down GEMM runs this tile on wgmma: per 64-k chunk and token, 8 swizzled 16-byte
          // groups; group pc holds positions 8 lc .. 8 lc + 7 (lc = pc ^ token % 8), i.e. k pairs
          // 16 e + 4 (lc / 2) + 2 (lc % 2) + {0, 1}
          u16* dt = P.inter + (size_t)f.tile * (16 / KW) * T * XP / 2;
          const int nr = ZPV ? (nn + 7) & ~7 : nn;  // (MOE_ZPAD: the padding tokens' rows as zeros)
          for (int o = tid; o < nr * (RB / 16); o += 256) {
            const int pc = o & 7, rest = o >> 3;
            const int c64l = rest / nr, tok = rest - c64l * nr;
            const int lc = pc ^ (tok & 7);
            u32 h[4] = {0u, 0u, 0u, 0u};
            if (!ZPV || tok < nn) {
#pragma unroll
            for (int e2 = 0; e2 < 4; ++e2) {
              const int il = 64 * c64l + 16 * e2 + 4 * (lc >> 1) + 2 * (lc & 1);
              h[e2] = swiglu2(tok, 16 * (il >> 3) + (il & 7));
            }
            }
            const int c64g = (RB / 128) * f.rb + c64l;
            if constexpr (F16R) { h[0] = bf2h2(h[0]); h[1] = bf2h2(h[1]); h[2] = bf2h2(h[2]); h[3] = bf2h2(h[3]); }
            *reinterpret_cast<uint4*>(dt + ((size_t)c64g * T + tok) * 64 + pc * 8) = make_uint4(h[0], h[1], h[2], h[3]);
          }
        } else {
          // [tile][stage of KST k][T rows][XP bytes]: the down GEMM's stage arrives in one copy
          for (int o = tid; o < nn * (RB / 16); o += 256) {
            const int tok = o / (RB / 16), j8 = o - tok * (RB / 16);
            u32 h[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) h[q] = swiglu2(tok, 16 * j8 + 2 * q);
            if constexpr (F16MSV) { h[0] = bf2h2(h[0]); h[1] = bf2h2(h[1]); h[2] = bf2h2(h[2]); h[3] = bf2h2(h[3]); }  // (MOE_F16MS)
            const int ig = (RB / 2) * f.rb + 8 * j8;
            *reinterpret_cast<uint4*>(reinterpret_cast<unsigned char*>(P.inter) +
                (((size_t)f.tile * (16 / KW) + ig / KST) * T + tok) * XP + (ig % KST) * 2) = make_uint4(h[0], h[1], h[2], h[3]);
          }
        }
      } else {
        const float gsc = gsm[32 + f.e];
        float* yb = P.ypart + (size_t)f.ks * P.pmax * 4096 + (size_t)f.p0 * 4096 + f.rb * RB;
if constexpr (SSQ) {
        // An item over the whole k range holds its rows' final y: it also leaves, per token and
        // 64-row slot, the sum of squares of y * (1 + w), so the combine needs no row reduction.
        // A half-warp covers one slot (RB / 4 is a multiple of 16), reduced by shuffles.
        const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
        const int lim = nn * (RB / 4);
        for (int o0 = 0; o0 < lim; o0 += 256) {
          const int o = o0 + tid;
          const bool live = o < lim;
          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
          float sq = 0.f;
          if (live) {
            float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
            for (int k2 = 1; k2 < KW; ++k2) {
              const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
              v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
            }
            v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
            if (full_k) {
              v = bf_round4(v);
              st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
            } else {
              *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
            }
            if (full_k) {
#ifdef MOE_NW1S
              const float4 w = *reinterpret_cast<const float4*>((NT == 1 ? reinterpret_cast<const float*>(stages + NS * STAGE) : NW1G ? reinterpret_cast<const float*>(stages - 16384) : P.nw1) + f.rb * RB + 4 * r4);
#else
              const float4 w = *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);
#endif
              const float a = v.x * w.x, b = v.y * w.y, c = v.z * w.z, d = v.w * w.w;
              sq = a * a + b * b + c * c + d * d;
            }
          }
          if (full_k) {
#pragma unroll
            for (int s2 = 8; s2 > 0; s2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s2);
            if (live && (lane & 15) == 0) P.ssq[(size_t)(f.p0 + tok) * 64 + (f.rb * RB + 4 * r4) / 64] = sq;
          }
        }
#ifdef MOE_FIXUP
        if (!full_k) {
          // k-split item: the last of its parts sums the parts' fp32 rows into y and the 64-row
          // sums of squares, so the token keeps the combine's fast path
          const int kq = f.tile >= tsplit ? KSX : KS2;
          __threadfence();
          consumer_sync();
          if (tid == 0) scal[10] = atomicAdd(CB + 6144 + f.tile * NRB2 + f.rb, 1) == kq - 1;
          consumer_sync();
          if (scal[10]) {
            __threadfence();
            for (int o0 = 0; o0 < lim; o0 += 256) {
              const int o = o0 + tid;
              const bool live = o < lim;
              const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
              float sq = 0.f;
              if (live) {
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int k2 = 0; k2 < kq; ++k2) {
                  const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + f.p0 + tok) * 4096 + f.rb * RB + 4 * r4));
                  v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
                }
                v = bf_round4(v);
                st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
                const float4 w = *reinterpret_cast<const float4*>(P.nw1 + f.rb * RB + 4 * r4);
                const float a = v.x * w.x, b = v.y * w.y, c = v.z * w.z, d = v.w * w.w;
                sq = a * a + b * b + c * c + d * d;
              }
#pragma unroll
              for (int s2 = 8; s2 > 0; s2 >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s2);
              if (live && (lane & 15) == 0) P.ssq[(size_t)(f.p0 + tok) * 64 + (f.rb * RB + 4 * r4) / 64] = sq;
            }
          }
        }
#endif
} else {
        const bool full_k = (f.tile >= tsplit ? KSX : KS2) == 1;
        for (int o = tid; o < nn * (RB / 4); o += 256) {
          const int tok = o / (RB / 4), r4 = o - tok * (RB / 4);
          float4 v = *reinterpret_cast<const float4*>(stg + tok * SP + 4 * r4);
#pragma unroll
          for (int k2 = 1; k2 < KW; ++k2) {
            const float4 w = *reinterpret_cast<const float4*>(stg + (k2 * T + tok) * SP + 4 * r4);
            v.x += w.x; v.y += w.y; v.z += w.z; v.w += w.w;
          }
          v.x *= gsc; v.y *= gsc; v.z *= gsc; v.w *= gsc;
          if (full_k) st_bf4(P.yh + (size_t)(f.p0 + tok) * 4096 + f.rb * RB + 4 * r4, v);
          else *reinterpret_cast<float4*>(yb + (size_t)tok * 4096 + 4 * r4) = v;
        }
}
      }
#ifdef MOE_TIMING
      c_store += ctimer() - te2;
#endif
      }
    }
    if constexpr (!AEPI) {
    __syncwarp();
    if (lane == 0) mbar_arrive(smem_addr(&bars[NS + s]));  // staging read: the slot is free
    }
    }
#ifdef MOE_TIMING
    const u32 te3 = ctimer();
#endif
    if constexpr (!AEPI) post_signal(f.phase, f.tile, f.rb);
#ifdef MOE_TIMING
    c_sig += ctimer() - te3;
#endif
    if constexpr (CDZK) {  // (MOE_CGS_DZ: the next item's path zeroes its own groups; the rest opaque)
      if constexpr (!((MOE_CGS_DZF) & (1 | 8))) cdz_undef<0, NT>(acc);
    } else
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int b = 0; b < NT; ++b)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[a][b][c] = 0.f;
#ifdef MOE_TIMING
    c_epi += ctimer() - te0; c_items += 1;
    c_loop += ctimer() - tl0;
#endif
#ifdef MOE_TIMN
    if (tid == 0) atomicAdd(P.ctr + 16100 + ((f.phase - 1) * 9 + ntl) * 4 + 3, (int)(ctimer() - te0));
#endif
    if (tid == 0) MOE_TR(0, 3, MOE_TRI(f.item));
#ifdef MOE_WPMIX_TR
    if (tid == 0) {  // (the warm-up stage never reaches the item end)
      volatile int* tc = P.ctr + 300000 + 132 * 256 + (int)blockIdx.x;
      const int n0 = *tc;
      if (n0 < 64) {
        int* tr = P.ctr + 300000 + ((int)blockIdx.x * 64 + n0) * 4;
        tr[0] = f.item; tr[1] = f.phase | (min(f.ks, 15) << 4) | (ntl << 8) | (f.tile << 16); tr[3] = (int)gtimer();
      }
      *tc = n0 + 1;
    }
#endif
  }

#ifdef MOE_TIMING
  if (tid == 0) {
    tdbg[2] = gtimer(); tdbg[11] = ctimer() - tdbg[11];
    tdbg[4] = c_wait; tdbg[5] = c_epi; tdbg[6] = c_items; tdbg[9] = c_comp; tdbg[10] = c_stages;
    tdbg[12] = c_red; tdbg[13] = c_store; tdbg[14] = c_sig;
    reinterpret_cast<u32*>(P.ctr)[16384 + blockIdx.x] = c_loop;  // (timing builds: dev/abl.py sizes ctr)
    reinterpret_cast<u32*>(P.ctr)[16384 + 160 + blockIdx.x] = ctimer() - c_loop0;
    reinterpret_cast<u32*>(P.ctr)[16384 + 320 + blockIdx.x] = c_rel;
    reinterpret_cast<u32*>(P.ctr)[16384 + 480 + blockIdx.x] = c_istart;
    reinterpret_cast<u32*>(P.ctr)[16384 + 640 + blockIdx.x] = 0u - c_iend;
  }
  if (lane == 0) {
    reinterpret_cast<u32*>(P.ctr)[15000 + blockIdx.x * 8 + warp] = wcomp;
  }
#endif
  // ------------------------------ combine ------------------------------
#ifdef MOE_NO_COMBINE
  if (M > 0) goto done_combine;
#endif
  {
  // A token is combined as soon as the down items of its tiles are done, not after the last
  // item of the whole queue: most of the combine overlaps the other CTAs' remaining work.
  // [2][4][8] partial sums (with the asynchronous epilogue: past the last slot's staging bytes,
  // which an epilogue warp may still be reading)
  float* rbuf = reinterpret_cast<float*>(stages + (AEPI ? (MOE_XB0V ? 0 : (NS - 1) * STAGE) + (KW * T * (RB + 4) * 4 + 127) / 128 * 128 : 0));
  static_assert(MOE_XB0V || !AEPI || (KW * T * (RB + 4) * 4 + 127) / 128 * 128 + 256 <= STAGE, "combine scratch past the staging bytes");
  if (tid == 0) MOE_TR(0, 8, 0);
  if (tid == 0) E2C(4);
  if constexpr (!TILEDONE) {
#ifndef MOE_NO_WORK
    if (tid == 0) {
      while (ld_acquire(done2) < total - n1) {}
    }
#endif
    consumer_sync();
    if (tid == 0) MOE_TR(0, 20, 0);
  }
  // a token whose pairs all come from full-k items has its sums of squares ready (fast path)
  auto token_fast = [&](int t) -> bool {
    bool fast = true;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int e = lid[t * 8 + sl];
      if (e >= 0) {
        const u32 word = bm[e * MW + (t >> 5)];
        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
        const int tl = ftile[e] + pr / T;
#ifndef MOE_FIXUP
        fast = fast && (tl >= tsplit ? MOE_KSXM : KS2) == 1;
#else
        (void)tl;  // (k-split items' fixers leave full y and slot sums)
#endif
      }
    }
    return fast;
  };
  // Combine work is claimed from a counter (tokens here; units below), so the CTAs that finish
  // their items first take it and each token is combined as soon as its tiles are done, instead
  // of waiting for a fixed CTA that may itself be among the last to finish.
#ifdef MOE_DYN_SSQ
  constexpr bool DYN = true;  // (also the single-group configs' fast units: claimed, not pinned to CTA u mod grid)
#elif !defined(MOE_NO_DYNCOMB)
  constexpr bool DYN = !SSQ;
#else
  constexpr bool DYN = false;
#endif
  auto claim = [&](int* ctr_word, int static_first, int static_step, int& prev) -> int {
    if constexpr (!DYN) { prev = prev < 0 ? static_first : prev + static_step; return prev; }
    if (tid == 0) scal[8] = atomicAdd(ctr_word, 1);
    consumer_sync();
    const int v = scal[8];
    consumer_sync();
    return v;
  };
#ifdef MOE_END_RO
#ifndef MOE_END_RO_MW
#define MOE_END_RO_MW 1
#endif
#define MOE_END_ROV (KW == 1 && !SSQ && DYN && KS2 == 1 && MW <= MOE_END_RO_MW)  // (v1200 MOE_END_RO)
#endif
#ifdef MOE_END_PB
#ifndef MOE_END_PB_MW
#define MOE_END_PB_MW 1
#endif
#define MOE_END_PBV (KW == 1 && !SSQ && DYN && KS2 == 1 && MW <= MOE_END_PB_MW)  // (v1207 MOE_END_PB)
#ifndef MOE_END_PBP
#define MOE_END_PBP 7  // (parts: 1 sort by tile, 2 first poll for round 0 only, 4 next-round polls; 2 needs 4)
#endif
#endif
#ifdef MOE_E2_SPLF
#define MOE_E2_SPLFV (KSX > KS2)  // (v800: split tokens stay on the fast units)
#else
#define MOE_E2_SPLFV false
#endif
  int tprev = -1;
#ifdef MOE_E2_SPLF
  if constexpr (!(SSQ && MOE_E2_SPLFV)) {  // (v800 MOE_E2_SPLF: the slow token body stays dead in the fast-unit configs)
#endif
#ifdef MOE_E2_ORD2
  // (v911 MOE_E2_ORD2) claim index -> token in the order of the token's last pair
  static_assert(SSQ || MOE_XB0V || !AEPI || (KW * T * (RB + 4) * 4 + 127) / 128 * 128 + 2816 <= STAGE, "MOE_E2_ORD2 scratch");
  u16* ordr = nullptr;
  if constexpr (!SSQ) {
  u32* obits = reinterpret_cast<u32*>(rbuf + 128);  // [<= 160] bitmap of token keys (t: no local pair; M + last pair)
  int* opre = reinterpret_cast<int*>(obits + 160);  // [<= 160] exclusive popcount prefix
  ordr = reinterpret_cast<u16*>(opre + 160);   // [M] claim index -> token
  {
    const int nkw = (M + scal[3] + 31) >> 5;
    for (int i = tid; i < nkw; i += 256) obits[i] = 0u;
    consumer_sync();
    int key[2] = {0, 0};
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = tid + 256 * j;
      if (t < M) {
        int L = -1;
#pragma unroll
        for (int sl = 0; sl < 8; ++sl) {
          const int e = lid[t * 8 + sl];
          if (e >= 0) {
            const u32 word = bm[e * MW + (t >> 5)];
            L = max(L, off[e] + wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u)));
          }
        }
        key[j] = L < 0 ? t : M + L;
        atomicOr(&obits[key[j] >> 5], 1u << (key[j] & 31));
      }
    }
    consumer_sync();
    if (warp == 0) {
      int base = 0;
      for (int w0 = 0; w0 < nkw; w0 += 32) {
        const int w = w0 + lane;
        const int c = w < nkw ? __popc(obits[w]) : 0;
        int s = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) { const int a = __shfl_up_sync(0xffffffffu, s, d); if (lane >= d) s += a; }
        if (w < nkw) opre[w] = base + s - c;
        base += __shfl_sync(0xffffffffu, s, 31);
      }
    }
    consumer_sync();
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int t = tid + 256 * j;
      if (t < M) ordr[opre[key[j] >> 5] + __popc(obits[key[j] >> 5] & ((1u << (key[j] & 31)) - 1u))] = (u16)t;
    }
    consumer_sync();
  }
  }
#endif
#ifdef MOE_E2_TOKF
#ifndef MOE_E2_TKA
#define MOE_E2_TKA 3
#endif
  if constexpr (KW == 1 && !SSQ && DYN && KS2 == 1) {
#ifdef MOE_E2_FORD
    static_assert(MOE_XB0V || !AEPI || (KW * T * (RB + 4) * 4 + 127) / 128 * 128 + 2816 <= STAGE, "MOE_E2_FORD scratch");
#endif
#ifdef MOE_E2_FCG4
    constexpr int CGT = MOE_KSMC > 2 ? 2 : 4;
#else
    constexpr int CGT = 2;
#endif
    e2_tok<MW, T, NRB2, KS2, MOE_KSXM, (((MOE_WZ_KSXR) >> 3) & 1 ? MOE_KSMC : 1), CGT, TILEDONE, HSPLW, MOE_E2_TKA, (PARV ? PAR_OFF : 0)>(
        lid, bm, wpre, off, ftile, scal, rbuf, P.yh, P.ypart, P.pmax, P.nw1, P.topk_w, P.out, P.ctr, M, tsplit, psplit, CB);
  } else {
#endif
#ifdef MOE_E2_SHFL
  float4 w4s[4];  // (v752 MOE_E2_SHFL: this thread's post-norm weights, the same for every token)
#pragma unroll
  for (int k = 0; k < 4; ++k) w4s[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
#endif
  // (v911) codegen knobs of the one-k-warp token combine (semantically neutral; chosen per kernel so that its stage
  // loops stay identical to v894's: ptxas re-schedules the loop on unrelated changes after it)
#ifndef MOE_E2_KN1
#define MOE_E2_KN1 0
#endif
#ifndef MOE_E2_KN4
#define MOE_E2_KN4 0
#endif
#ifndef MOE_E2_KN8
#define MOE_E2_KN8 0
#endif
#define MOE_KN (KW != 1 || SSQ ? 0 : MW == 1 ? (MOE_E2_KN1) : MW == 4 ? (MOE_E2_KN4) : MW == 8 ? (MOE_E2_KN8) : 0)
#define MOE_KNB(b) ((((MOE_KN) >> (b)) & 1) != 0)
#ifdef MOE_E2_FUN
  // (v911 MOE_E2_FUN) the token combine's inputs re-read from shared memory at its entry: no value from before the
  // stage loop is used after it (the loop's live-out set no longer depends on the combine's code)
  const int tsplit_f = reinterpret_cast<volatile int*>(scal)[4];
  const int psplit_f = reinterpret_cast<volatile int*>(scal)[5];
  int* cbl = P.ctr + (PARV ? reinterpret_cast<volatile int*>(scal)[14] * PAR_OFF : 0);
  int* const cnt2l = cbl + 8192;
#define MOE_TSPL tsplit_f
#define MOE_PSPL psplit_f
#define MOE_CBL cbl
#define MOE_CNT2L cnt2l
#elif defined(MOE_E2_LND)
  // (v911 MOE_E2_LND) the token combine's counter pointers through an opaque copy: no address arithmetic shared with
  // the code before the stage loop (NVVM's CSE of the counter base otherwise moves a 64-bit value across the loop)
  int* cbl = CB;
  asm volatile("" : "+l"(cbl));
  int* const cnt2l = cbl + 8192;
#define MOE_CBL cbl
#define MOE_CNT2L cnt2l
#else
  int* cbl = CB;
  if constexpr (MOE_KNB(1)) asm volatile("" : "+l"(cbl));
  int* const cnt2l = cbl + 8192;
#define MOE_CBL cbl
#define MOE_CNT2L cnt2l
#endif
#ifndef MOE_TSPL
#define MOE_TSPL tsplit
#define MOE_PSPL psplit
#endif
#ifdef MOE_E2_ECL
  // (v752 MOE_E2_ECL) the next claim's atomic is issued once this token's tiles are seen and read after its stores
  // (one barrier), so its round trip hides behind the token's loads and the CTA exits right after its last store
  int ci = SSQ ? blockIdx.x : claim(MOE_CBL + 4, blockIdx.x, gridDim.x, tprev);
  for (int epar = 0; ci < M; epar ^= 1) {
#ifdef MOE_E2_ORD2
    const int t = SSQ ? ci : (int)ordr[ci];
#else
    const int t = ci;
#endif
    if constexpr (SSQ) { if (token_fast(t)) { ci += (int)gridDim.x; continue; } }
#ifdef MOE_E2T
    if (tid == 0) { E2U(120000, t, 0, blockIdx.x + 1); E2U(120000, t, 1, gtimer()); }
#endif
#else
  for (int t = SSQ ? blockIdx.x : claim(CB + 4, blockIdx.x, gridDim.x, tprev); t < M;
       t = SSQ ? t + (int)gridDim.x : claim(CB + 4, blockIdx.x, gridDim.x, tprev)) {
    if constexpr (SSQ) { if (token_fast(t)) continue; }
#endif
    int plist[8];
    float wl[8];
#ifdef MOE_E2_SHFL
    // (v752 MOE_E2_SHFL) the token's pairs compacted into lanes (lane j of every warp: pair j, its weight and tile)
    // instead of runtime-indexed arrays: v730 kept plist / wl on the stack, and after the polls' L1 invalidations
    // every read of them was an L2 round trip
    (void)plist; (void)wl;
    int np, pl = 0, tlq = -1;
    float wq = 0.f;
    {
      const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
      const u32 vm = __ballot_sync(0xffffffffu, e >= 0);
      np = __popc(vm);
      int pv = 0, tv = -1;
      float wv = 0.f;
      if (e >= 0) {
        const u32 word = bm[e * MW + (t >> 5)];
        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));  // rank in the expert
        pv = off[e] + pr;
        wv = P.topk_w[t * 8 + lane];
        tv = ftile[e] + pr / T;
      }
      const int src = lane < np ? (int)__fns(vm, 0, lane + 1) : 0;
      pl = __shfl_sync(0xffffffffu, pv, src);
      wq = __shfl_sync(0xffffffffu, wv, src);
      tlq = __shfl_sync(0xffffffffu, tv, src);
      if (lane >= np) tlq = -1;
    }
    if constexpr (MOE_KNB(4)) asm volatile("" : "+r"(np));
    if constexpr (MOE_KNB(5)) asm volatile("" : "+r"(pl), "+f"(wq));
#ifdef MOE_END_PB
    if constexpr (MOE_END_PBV && (MOE_END_PBP & 1)) {  // (v1207) the pairs sorted by tile: rank by (tile, lane), then gather
      int rk = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ti = __shfl_sync(0xffffffffu, tlq, i);
        if (i < np && lane < np && (ti < tlq || (ti == tlq && i < lane))) ++rk;
      }
      int sj = lane;
#pragma unroll
      for (int j = 0; j < 8; ++j) { const int rj = __shfl_sync(0xffffffffu, rk, j); if (j < np && lane < np && rj == lane) sj = j; }
      pl = __shfl_sync(0xffffffffu, pl, sj);
      wq = __shfl_sync(0xffffffffu, wq, sj);
      tlq = __shfl_sync(0xffffffffu, tlq, sj);
      if (lane >= np) tlq = -1;
    }
#endif
#if defined(MOE_E2_TG) && !defined(MOE_E2_TGP)
    {  // (v911 MOE_E2_TG) the pairs sorted by tile (later tiles finish later): rank by (tile, lane), then gather
      int rk = 0;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int ti = __shfl_sync(0xffffffffu, tlq, i);
        if (i < np && lane < np && (ti < tlq || (ti == tlq && i < lane))) ++rk;
      }
      int sj = lane;
#pragma unroll
      for (int j = 0; j < 8; ++j) { const int rj = __shfl_sync(0xffffffffu, rk, j); if (j < np && lane < np && rj == lane) sj = j; }
      pl = __shfl_sync(0xffffffffu, pl, sj);
      wq = __shfl_sync(0xffffffffu, wq, sj);
      tlq = __shfl_sync(0xffffffffu, tlq, sj);
      if (lane >= np) tlq = -1;
    }
#endif
#if !defined(MOE_E2_TG) || defined(MOE_E2_TGS)
#if defined(MOE_END_RO)
    if (TILEDONE && !MOE_END_ROV && warp == 0 && tlq >= 0) {  // (one polling lane per pair)
#elif defined(MOE_END_PB)
    if (TILEDONE && warp == 0 && tlq >= 0 && (!(MOE_END_PBV && (MOE_END_PBP & 2)) || lane < 2)) {  // (v1207: round 0's pairs)
#else
    if (TILEDONE && warp == 0 && tlq >= 0) {  // (one polling lane per pair)
#endif
      const int want = NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
#ifndef MOE_NO_WORK
      while (ld_relaxed(&MOE_CNT2L[tlq]) < want) {}
      (void)ld_acquire(&MOE_CNT2L[tlq]);
#endif
#ifdef MOE_E2T
      E2U(120000, t, 6 + lane, tlq | ((tlq >= MOE_TSPL ? 1 : 0) << 15) | (want << 16));
      E2U(180000, t, lane, gtimer());
      E2U(180000, t, 8 + lane, want);
#endif
    }
#endif
#else
    int np = 0;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int e = lid[t * 8 + sl];
      plist[sl] = 0;
      wl[sl] = 0.f;
      if (e >= 0) {
        const u32 word = bm[e * MW + (t >> 5)];
        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));  // rank in the expert
        plist[np] = off[e] + pr;
        wl[np] = P.topk_w[t * 8 + sl];
        if (TILEDONE && tid == np * 32) {  // one warp per pair: the polls run side by side
          const int tl = ftile[e] + pr / T;
          const int want = NRB2 * (tl >= tsplit ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
#ifndef MOE_NO_WORK
          while (ld_acquire(&cnt2[tl]) < want) {}
#endif
        }
        ++np;
      }
    }
#endif
#if !defined(MOE_E2_TG) || defined(MOE_E2_TGS)
#ifdef MOE_END_RO
    if constexpr (TILEDONE && !MOE_END_ROV) consumer_sync();
#else
    if constexpr (TILEDONE) consumer_sync();
#endif
#endif
#ifdef MOE_E2T
#ifdef MOE_END_RO
    if (!MOE_END_ROV && tid == 0) { E2U(120000, t, 2, gtimer()); E2U(120000, t, 5, np); }
#else
    if (tid == 0) { E2U(120000, t, 2, gtimer()); E2U(120000, t, 5, np); }
#endif
#endif
#ifdef MOE_E2_ECL
    int enxt = M;
#if !defined(MOE_E2_TG) || defined(MOE_E2_TGS)
#ifdef MOE_END_RO
    if (!SSQ && DYN && !MOE_END_ROV && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
#else
    if (!SSQ && DYN && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
#endif
#endif
#endif
    float accv[16];
#if defined(MOE_END_RO) && defined(MOE_CGS_ROK)
    if constexpr (!(MOE_END_ROV && ((MOE_CGS_ROK) & 256)))
#endif
#pragma unroll
    for (int k = 0; k < 16; ++k) accv[k] = 0.f;
    // (full-k one-k-warp configs, BF16 rows: two pairs per barrier beats pair by pair)
#ifdef MOE_END_RO
    if constexpr (MOE_END_ROV) {
      // (v1200 MOE_END_RO, ported by WP-CGS) ready-order rounds: warp 0 polls the token's pending tiles (one lane per
      // pair, relaxed spin until at least one is done, then an acquire per done lane) and publishes their mask; after
      // one CTA barrier the CTA reduces those pairs two per round (as the CG = 2 rounds) and polls the rest again.
      // MOE_END_ROK / MOE_CGS_ROK: semantically neutral codegen knobs (dev/wpcgs_mk2600.py).
#ifndef MOE_END_ROK
#define MOE_END_ROK 0
#endif
#ifndef MOE_CGS_ROK
#define MOE_CGS_ROK 0
#endif
      static_assert(!MOE_END_ROV || (KW == 1 && KS2 == 1), "MOE_END_RO: one-k-warp full-k configs");
      if constexpr (((MOE_CGS_ROK) & 256) != 0) {
#pragma unroll
        for (int k = 0; k < 16; ++k) accv[k] = 0.f;
      }
      u32 left = (1u << np) - 1u;
      int rnd = 0;
#ifdef MOE_E2_ECL
      if (np == 0 && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
#endif
      int lnr = lane;
      if constexpr ((MOE_END_ROK) & 1) asm volatile("mov.u32 %0, %%laneid;" : "=r"(lnr));
      const int* pap = MOE_CNT2L;
      if constexpr ((MOE_END_ROK) & 2) {
        pap = MOE_CNT2L + (tlq >= 0 ? tlq : 0);
        asm volatile("" : "+l"(pap));
      }
      const u32 mbit = 1u << lnr;
      const int want0 = NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
      int tidr = tid;
      if constexpr ((MOE_CGS_ROK) & 1) asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidr));
      for (;;) {
        if constexpr (((MOE_CGS_ROK) & 512) == 0) { if (left == 0u) break; }
        if (warp == 0) {
          const bool mine = ((MOE_END_ROK) & 4) ? (left & mbit) != 0u : ((left >> lnr) & 1u) != 0u;
          const int want = ((MOE_END_ROK) & 8) ? want0 : NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
          const int* pa = ((MOE_END_ROK) & 2) ? pap : &MOE_CNT2L[tlq];
          u32 rm;
#ifdef MOE_NO_WORK
          rm = __ballot_sync(0xffffffffu, mine);
#else
          do {
            rm = __ballot_sync(0xffffffffu, mine && ld_relaxed(pa) >= want);
          } while (rm == 0u && (((MOE_CGS_ROK) & 512) == 0 || left != 0u));  // (512: np may be 0 in the bottom-tested form)
          if (((MOE_END_ROK) & 4) ? (rm & mbit) != 0u : ((rm >> lnr) & 1u) != 0u) (void)ld_acquire(pa);
#endif
#ifdef MOE_E2T
          if ((rm >> lane) & 1u) {
            E2U(120000, t, 6 + lane, tlq | ((tlq >= MOE_TSPL ? 1 : 0) << 15) | (want << 16));
            E2U(180000, t, lane, gtimer());
            E2U(180000, t, 8 + lane, want);
          }
#endif
          if (lane == 0) scal[15] = (int)rm;
        }
        consumer_sync();
        u32 rmask = (u32)scal[15];
        if constexpr ((MOE_CGS_ROK) & 16) asm volatile("" : "+r"(rmask));
        left &= ~rmask;
#ifdef MOE_E2T
        if (tid == 0 && left == 0u) { E2U(120000, t, 2, gtimer()); E2U(120000, t, 5, np); }
#endif
#ifdef MOE_E2_ECL
        if (left == 0u && (((MOE_CGS_ROK) & 512) == 0 || rmask != 0u) && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);  // (once every tile of the token is seen)
#endif
        u32 mq = rmask;
        while (mq != 0u) {
          int qv[2];
          qv[0] = __ffs(mq) - 1;
          mq &= mq - 1u;
          qv[1] = mq != 0u ? __ffs(mq) - 1 : -1;
          if (mq != 0u) mq &= mq - 1u;
          if constexpr ((MOE_CGS_ROK) & 32) asm volatile("" : "+r"(qv[0]), "+r"(qv[1]));
          float v[2][16];
          float ss[2];
#pragma unroll
          for (int gq = 0; gq < 2; ++gq) {
            ss[gq] = 0.f;
            const bool live = qv[gq] >= 0;
            const int p = __shfl_sync(0xffffffffu, pl, live ? qv[gq] : 0);
            const int kp = p >= MOE_PSPL ? MOE_KSXM : KS2;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int n = (tidr + 256 * k) * 4;
              float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
              if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);
#pragma unroll
              for (int k2 = 0; k2 < (((MOE_WZ_KSXR) >> 3) & 1 ? MOE_KSMC : 1); ++k2)
                if (live && kp > 1 && k2 < kp) {
                  const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));
                  y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
                }
              const float4 w = ((MOE_CGS_ROK) & 2) ? *reinterpret_cast<const float4*>(P.nw1 + n) : w4s[k];
              v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;
              ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
                        v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
            }
          }
          if constexpr ((MOE_CGS_ROK) & 4) asm volatile("" ::: "memory");
          if constexpr ((MOE_CGS_ROK) & 8) {
#pragma unroll
            for (int gq = 0; gq < 2; ++gq)
#pragma unroll
              for (int s2 = 16; s2 > 0; s2 >>= 1) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
          } else {
#pragma unroll
            for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
              for (int gq = 0; gq < 2; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
          }
          if (lane == 0)
#pragma unroll
            for (int gq = 0; gq < 2; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
          consumer_sync();
#ifdef MOE_E2T
          if (tid == 0 && rnd < 8) E2UD(236000, t, rnd, rbuf[(rnd & 1) * 32 + 7]);
#endif
#pragma unroll
          for (int gq = 0; gq < 2; ++gq) {
            if (qv[gq] >= 0) {
              float tot = 0.f;
              if constexpr ((MOE_CGS_ROK) & 64) {
                const float4 ra = *reinterpret_cast<const float4*>(rbuf + (rnd & 1) * 32 + gq * 8);
                const float4 rb = *reinterpret_cast<const float4*>(rbuf + (rnd & 1) * 32 + gq * 8 + 4);
                tot = ((((((ra.x + ra.y) + ra.z) + ra.w) + rb.x) + rb.y) + rb.z) + rb.w;
              } else {
#pragma unroll
                for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
              }
              const float gw = __shfl_sync(0xffffffffu, wq, qv[gq]);
              float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
              if constexpr ((MOE_CGS_ROK) & 128) asm volatile("" : "+f"(r));
#pragma unroll
              for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
            }
          }
          ++rnd;
        }
        if constexpr (((MOE_CGS_ROK) & 512) != 0) { if (left == 0u) break; }
      }
    } else
#endif
    if constexpr (KW > 1 || KS2 == 1) {
    // Pairs in groups of CG: their loads fly together and one barrier reduces all their sums of
    // squares (rbuf [2][4][8], alternating groups).
#ifdef MOE_E2_CG4S
    constexpr int CG = MOE_KSMC > 2 ? 2 : 4;  // (v911: one fp32 row per split pair under KRED: 4 pairs per round)
#else
    constexpr int CG = (KSM > 2 || KW == 1) ? 2 : 4;
#endif
    int rnd = 0;
    for (int q0 = 0; q0 < np; q0 += CG, ++rnd) {
#if defined(MOE_E2_TG) && !defined(MOE_E2_TGS)
      // (v911) this group's tiles (one polling lane per pair), then its loads and reduction
      if (TILEDONE && warp == 0 && tlq >= 0 && lane >= q0 && lane < q0 + CG) {
        const int want = NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
#ifndef MOE_NO_WORK
        while (ld_relaxed(&MOE_CNT2L[tlq]) < want) {}
        (void)ld_acquire(&MOE_CNT2L[tlq]);
#endif
#ifdef MOE_E2T
        E2U(120000, t, 6 + lane, tlq | ((tlq >= MOE_TSPL ? 1 : 0) << 15) | (want << 16));
        E2U(180000, t, lane, gtimer());
        E2U(180000, t, 8 + lane, want);
#endif
      }
      if constexpr (TILEDONE) consumer_sync();
#ifdef MOE_E2_ECL
      if (rnd == 0 && !SSQ && DYN && tid == 0) enxt = atomicAdd(MOE_CBL + 4, 1);
#endif
#endif
      float v[CG][16];
      float ss[CG];
      int tidn = tid;
      if constexpr (MOE_KNB(6)) asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tidn));
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        ss[gq] = 0.f;
#ifdef MOE_E2_SHFL
        const int p = __shfl_sync(0xffffffffu, pl, (q0 + gq) & 31);
#else
        int p = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) if (j == q0 + gq) p = plist[j];
#endif
        const bool live = q0 + gq < np;
        const int kp = p >= MOE_PSPL ? MOE_KSXM : KS2;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int n = (tidn + 256 * k) * 4;
          float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
          if (live && kp == 1) y = ld_bf4(P.yh + (size_t)p * 4096 + n);
#pragma unroll
          for (int k2 = 0; k2 < (((MOE_WZ_KSXR) >> 3) & 1 ? MOE_KSMC : 1); ++k2)
            if (live && kp > 1 && k2 < kp) {
              const float4 u = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n));
              y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
            }
#ifdef MOE_E2_SHFL
          const float4 w = w4s[k];
#else
          const float4 w = *reinterpret_cast<const float4*>(P.nw1 + n);
#endif
          v[gq][4 * k + 0] = y.x * w.x; v[gq][4 * k + 1] = y.y * w.y; v[gq][4 * k + 2] = y.z * w.z; v[gq][4 * k + 3] = y.w * w.w;
          ss[gq] += v[gq][4 * k] * v[gq][4 * k] + v[gq][4 * k + 1] * v[gq][4 * k + 1] +
                    v[gq][4 * k + 2] * v[gq][4 * k + 2] + v[gq][4 * k + 3] * v[gq][4 * k + 3];
        }
      }
      if constexpr (MOE_KNB(3)) asm volatile("" ::: "memory");
      if constexpr (MOE_KNB(7)) {  // (bit 7: the same butterflies, pair-major)
#pragma unroll
        for (int gq = 0; gq < CG; ++gq)
#pragma unroll
          for (int s2 = 16; s2 > 0; s2 >>= 1) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
      } else {
#pragma unroll
      for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
      }
      if (lane == 0)
#pragma unroll
        for (int gq = 0; gq < CG; ++gq) rbuf[(rnd & 1) * 32 + gq * 8 + warp] = ss[gq];
#ifdef MOE_END_PB
      if constexpr (MOE_END_PBV && (MOE_END_PBP & 4)) {  // (v1207) the next round's tiles, ordered before its loads by this barrier
        if (TILEDONE && warp == 0 && tlq >= 0 && lane >= q0 + CG && lane < q0 + 2 * CG) {
          const int want = NRB2 * (tlq >= MOE_TSPL ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
#ifndef MOE_NO_WORK
          while (ld_relaxed(&MOE_CNT2L[tlq]) < want) {}
          (void)ld_acquire(&MOE_CNT2L[tlq]);
#endif
#ifdef MOE_E2T
          E2U(120000, t, 6 + lane, tlq | ((tlq >= MOE_TSPL ? 1 : 0) << 15) | (want << 16));
          E2U(180000, t, lane, gtimer());
          E2U(180000, t, 8 + lane, want);
#endif
        }
      }
#endif
      consumer_sync();
#ifdef MOE_E2T
      if (tid == 0 && rnd < 8) E2UD(236000, t, rnd, rbuf[(rnd & 1) * 32 + 7]);
#endif
#pragma unroll
      for (int gq = 0; gq < CG; ++gq) {
        if (q0 + gq < np) {
          float tot = 0.f;
          if constexpr (MOE_KNB(2)) {
            const float4 ra = *reinterpret_cast<const float4*>(rbuf + (rnd & 1) * 32 + gq * 8);
            const float4 rb = *reinterpret_cast<const float4*>(rbuf + (rnd & 1) * 32 + gq * 8 + 4);
            tot = ((((((ra.x + ra.y) + ra.z) + ra.w) + rb.x) + rb.y) + rb.z) + rb.w;
          } else {
#pragma unroll
          for (int w = 0; w < 8; ++w) tot += rbuf[(rnd & 1) * 32 + gq * 8 + w];
          }
#ifdef MOE_E2_SHFL
          const float gw = __shfl_sync(0xffffffffu, wq, (q0 + gq) & 31);
#else
          float gw = 0.f;
#pragma unroll
          for (int j = 0; j < 8; ++j) if (j == q0 + gq) gw = wl[j];
#endif
#ifdef MOE_E2_P1
          const float r = rsqrtf(tot * (1.f / 4096.f) + 1.1e-8f) * gw;
#else
          float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
          if constexpr (MOE_KNB(0)) asm volatile("" : "+f"(r));
#endif
#pragma unroll
          for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
        }
      }
    }
    } else {
    // KW = 1 configs: pair by pair, the next pair's loads in flight during this pair's reduction
    float4 cur[4 * KSM];
    auto load_pair = [&](int p, float4* dst) {
      const int kp = p >= psplit ? KSX : KS2;  // partials of this pair
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int n = (tid + 256 * k) * 4;
#pragma unroll
        for (int k2 = 0; k2 < KSM; ++k2)
          dst[k * KSM + k2] = kp == 1 ? (k2 == 0 ? ld_bf4(P.yh + (size_t)p * 4096 + n) : make_float4(0.f, 0.f, 0.f, 0.f))
                              : k2 < kp ? __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + n))
                                        : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    };
    if (np > 0) load_pair(plist[0], cur);
    for (int q = 0; q < np; ++q) {
      float v[16];
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float4 y = cur[k * KSM];
#pragma unroll
        for (int k2 = 1; k2 < KSM; ++k2) {
          const float4 u = cur[k * KSM + k2];
          y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
        }
        const float4 w = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
        v[4 * k + 0] = y.x * w.x; v[4 * k + 1] = y.y * w.y; v[4 * k + 2] = y.z * w.z; v[4 * k + 3] = y.w * w.w;
        ss += v[4 * k] * v[4 * k] + v[4 * k + 1] * v[4 * k + 1] + v[4 * k + 2] * v[4 * k + 2] + v[4 * k + 3] * v[4 * k + 3];
      }
      int pn = 0;
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == q + 1) pn = plist[j];
      if (q + 1 < np) load_pair(pn, cur);  // next pair's loads fly during this pair's reduction
#pragma unroll
      for (int s2 = 16; s2 > 0; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);
      if (lane == 0) rbuf[(q & 1) * 8 + warp] = ss;
      consumer_sync();
      float tot = 0.f;
#pragma unroll
      for (int w = 0; w < 8; ++w) tot += rbuf[(q & 1) * 8 + w];
      float gw = 0.f;
#pragma unroll
      for (int j = 0; j < 8; ++j) if (j == q) gw = wl[j];
      const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * gw;
#pragma unroll
      for (int k = 0; k < 16; ++k) accv[k] += r * v[k];
    }
    }
#ifdef MOE_E2T
    if (tid == 0) E2UD(120000, t, 3, accv[0] + accv[15]);
#endif
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int n = (tid + 256 * k) * 4;
      const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
      const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
      *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
    }
#ifdef MOE_E2T
    if (tid == 0) E2U(120000, t, 4, gtimer());
#endif
#ifdef MOE_E2_ECL
    if constexpr (SSQ || !DYN) {
      ci += (int)gridDim.x;
    } else {
      if (tid == 0) scal[12 + epar] = enxt;
      consumer_sync();
      ci = scal[12 + epar];
    }
#endif
  }
#ifdef MOE_E2_TOKF
  }
#endif
#ifdef MOE_E2_SPLF
  }
#endif
  if constexpr (SSQ) {
  // Fast tokens: an elementwise pass in (token, 1024-column) units spread over every CTA. Each
  // warp sums a pair's 64 slot sums itself, so no barrier is needed beyond the tiles' polls.
#ifdef MOE_E2_SSQW
  // (v752 MOE_E2_SSQW) per-slot arrays (no runtime-indexed plist / wl: no local memory), warp 0 polls the token's
  // tiles (lane sl: slot sl; relaxed spin, then one acquire), one barrier, every load issued before its first use,
  // the 8 slots' sum-of-squares reductions interleaved (same values, same FP32 order as v730)
  int uprev = -1;
  for (int u = claim(CB + 5, blockIdx.x, gridDim.x, uprev); u < M * 4; u = claim(CB + 5, blockIdx.x, gridDim.x, uprev)) {
    const int t = u >> 2, c = u & 3;
#ifdef MOE_E2T
    if (tid == 0) { E2U(140000, u, 0, blockIdx.x + 1); E2U(140000, u, 1, gtimer()); }
#endif
#ifdef MOE_E2_SPLF
    if constexpr (!MOE_E2_SPLFV) { if (!token_fast(t)) continue; }
#else
    if (!token_fast(t)) continue;
#endif
    int pp[8];
    float ww[8];
    int tl_l = -1;
#ifdef MOE_E2_SPLF
    if constexpr (MOE_E2_SPLFV) {
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int e = lid[t * 8 + sl];
      pp[sl] = -1;
      ww[sl] = 0.f;
      if (e >= 0) {
        const u32 word = bm[e * MW + (t >> 5)];
        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
        const int tls = ftile[e] + pr / T;
        if (tls < tsplit) {  // (MOE_E2_SPLF: split slots take the loop below)
          pp[sl] = off[e] + pr;
          ww[sl] = P.topk_w[t * 8 + sl];
        }
        if (lane == sl) tl_l = tls;
      }
    }
    } else
#endif
    {
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int e = lid[t * 8 + sl];
      pp[sl] = -1;
      ww[sl] = 0.f;
      if (e >= 0) {
        const u32 word = bm[e * MW + (t >> 5)];
        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
        pp[sl] = off[e] + pr;
        ww[sl] = P.topk_w[t * 8 + sl];
        if (lane == sl) tl_l = ftile[e] + pr / T;
      }
    }
    }
#if defined(MOE_E2_SPE) && defined(MOE_E2_SPLF)
    // (v893 MOE_E2_SPE) the split slots' lane list, their top-k weights and the post-norm weight rows: independent of
    // the tiles' completion, so they load before the polls
      int ns = 0, spl_p = 0;
      float spl_w = 0.f;
      float4 wf[4];
      if constexpr (MOE_E2_SPLFV) {
        const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
        int pv = 0, ok = 0;
        float wv = 0.f;
        if (e >= 0) {
          const u32 word = bm[e * MW + (t >> 5)];
          const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
  #ifdef MOE_E2_KRS
        // (v892: the split pair's row in ykz[ypar]: tiles[].w = the tile's first pair + ypar * MAXP, set by the routing)
        if (ftile[e] + pr / T >= tsplit) { ok = 1; pv = tiles[ftile[e] + pr / T].w + pr % T; wv = P.topk_w[t * 8 + lane]; }
#else
        if (ftile[e] + pr / T >= tsplit) { ok = 1; pv = off[e] + pr; wv = P.topk_w[t * 8 + lane]; }
#endif
        }
        const u32 vm = __ballot_sync(0xffffffffu, ok);
        ns = __popc(vm);
        const int src = lane < ns ? (int)__fns(vm, 0, lane + 1) : 0;
        spl_p = __shfl_sync(0xffffffffu, pv, src);
        spl_w = __shfl_sync(0xffffffffu, wv, src);
#pragma unroll
        for (int k = 0; k < 4; ++k) wf[k] = *reinterpret_cast<const float4*>(P.nw1 + k * 1024 + tid * 4);
      }
#endif
#ifdef MOE_E2T
    const u32 e2vm = __ballot_sync(0xffffffffu, tl_l >= 0);
#endif
#if !defined(MOE_E2T) && !defined(MOE_NO_WORK)
    if constexpr (RW == 4 && KW == 2 && MW == 1 && NT == 1) {
      if (TILEDONE && warp == 0) {
        const int* const ecpc = &cnt2[tl_l >= 0 ? tl_l : 0];
        const int want = tl_l >= 0 ? NRB2 * (tl_l >= tsplit ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1) : 0;
        while (!__all_sync(0xffffffffu, ld_relaxed(ecpc) >= want)) {}
        MOE_ACQ_CLOSE4(ecpc);
      }
    } else
#endif
    if (TILEDONE && warp == 0 && tl_l >= 0) {  // (one polling lane per slot and CTA)
      const int want = NRB2 * (tl_l >= tsplit ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
#ifndef MOE_NO_WORK
      while (ld_relaxed(&cnt2[tl_l]) < want) {}
      MOE_ACQ_CLOSE4(&cnt2[tl_l]);
#endif
#ifdef MOE_E2T
      const int j = __popc(e2vm & ((1u << lane) - 1u));
      E2U(140000, u, 6 + j, tl_l | (want << 16));
      E2U(200000, u, j, gtimer());
      E2U(200000, u, 8 + j, want);
#endif
    }
    if constexpr (TILEDONE) consumer_sync();
#ifdef MOE_E2T
    if (tid == 0) { E2U(140000, u, 2, gtimer()); E2U(140000, u, 5, __popc(e2vm)); }
#endif
    const int n = c * 1024 + tid * 4;
#if defined(MOE_E2_SPE) && defined(MOE_E2_SPLF)
    // (v893) the first two split slots' summed rows (ykz[ypar], tiles[].w) in the same round trip as the other loads
    float4 ya[4], yb[4];
    if constexpr (MOE_E2_SPLFV) {
      const int sp0 = __shfl_sync(0xffffffffu, spl_p, 0), sp1 = __shfl_sync(0xffffffffu, spl_p, 1);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ya[k] = ns > 0 ? __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)sp0 * 4096 + k * 1024 + tid * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
        yb[k] = ns > 1 ? __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)sp1 * 4096 + k * 1024 + tid * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    }
#endif
    uint2 yv[8];
    float sv[8], sv2[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      yv[sl] = make_uint2(0u, 0u);
      sv[sl] = 0.f;
      sv2[sl] = 0.f;
      if (pp[sl] >= 0) {
        yv[sl] = __ldcg(reinterpret_cast<const uint2*>(P.yh + (size_t)pp[sl] * 4096 + n));
#if defined(DLM_CF) || defined(DLM_CF_SSQL1)
        // (DLM_CF_SSQL1) the pair's 64 slot sums through L1 (after the polls' acquire): the CTA's 8 warps share one fill
        sv[sl] = __ldca(P.ssq + (size_t)pp[sl] * 64 + lane);
        sv2[sl] = __ldca(P.ssq + (size_t)pp[sl] * 64 + 32 + lane);
#else
        sv[sl] = __ldcg(P.ssq + (size_t)pp[sl] * 64 + lane);
        sv2[sl] = __ldcg(P.ssq + (size_t)pp[sl] * 64 + 32 + lane);
#endif
      }
    }
#if (defined(DLM_CF) || defined(DLM_CF_W)) && defined(MOE_E2_SPE) && defined(MOE_E2_SPLF)
    // (DLM_CF_W) this unit's post-norm weights are wf[c], loaded before the polls
    float4 w;
    if constexpr (MOE_E2_SPLFV && NT == 1) w = c == 0 ? wf[0] : (c == 1 ? wf[1] : (c == 2 ? wf[2] : wf[3]));  // (MOEI: bs16 keeps the guard)
    else w = *reinterpret_cast<const float4*>(P.nw1 + n);
#else
    const float4 w = *reinterpret_cast<const float4*>(P.nw1 + n);
#endif
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) sv[sl] += sv2[sl];
#pragma unroll
    for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
      for (int sl = 0; sl < 8; ++sl) sv[sl] += __shfl_xor_sync(0xffffffffu, sv[sl], s2);
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#if defined(DLM_CF) || defined(DLM_CF_RSQ)
    // (DLM_CF_RSQ) the 8 slots' scales first, branch-free (MUFU.RSQ without the denormal fix-up: the argument is >= 1e-8),
    // then the FMAs: the 8 reciprocal square roots overlap instead of one per slot block (same values; idle slots add 0)
    float rr[8];
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      float q;
      asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(q) : "f"(sv[sl] * (1.f / 4096.f) + 1e-8f));
      rr[sl] = pp[sl] >= 0 ? q * ww[sl] : 0.f;
    }
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const float r = rr[sl];
      a.x += r * (u2f(yv[sl].x << 16) * w.x); a.y += r * (u2f(yv[sl].x & 0xFFFF0000u) * w.y);
      a.z += r * (u2f(yv[sl].y << 16) * w.z); a.w += r * (u2f(yv[sl].y & 0xFFFF0000u) * w.w);
    }
#else
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      if (pp[sl] >= 0) {
        const float r = rsqrtf(sv[sl] * (1.f / 4096.f) + 1e-8f) * ww[sl];
        a.x += r * (u2f(yv[sl].x << 16) * w.x); a.y += r * (u2f(yv[sl].x & 0xFFFF0000u) * w.y);
        a.z += r * (u2f(yv[sl].y << 16) * w.z); a.w += r * (u2f(yv[sl].y & 0xFFFF0000u) * w.w);
      }
    }
#endif
#ifdef MOE_E2T
    if (tid == 0) { E2UD(232000, u, 0, a.x + a.y + a.z + a.w); }
#endif
#if defined(MOE_E2_SPE) && defined(MOE_E2_SPLF)
    if constexpr (MOE_E2_SPLFV) {
      if (ns > 0) {
        static_assert(1024 + 8 * 256 * 16 <= STAGE, "MOE_E2_SPLF scratch in ring slot 0");
        float* rb2 = reinterpret_cast<float*>(stages);            // [8 split slots][8 warps]
        float4* yb4 = reinterpret_cast<float4*>(stages + 1024);   // [8 split slots][256 threads]
        {
          float ssa = 0.f, ssb = 0.f;
          float4 yca = ya[0], ycb = yb[0];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float4 y = DLM_BFR(ya[k]), z = DLM_BFR(yb[k]);
            if (k == c) { yca = y; ycb = z; }
            const float a0 = y.x * wf[k].x, a1 = y.y * wf[k].y, a2 = y.z * wf[k].z, a3 = y.w * wf[k].w;
            ssa += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
            const float b0 = z.x * wf[k].x, b1 = z.y * wf[k].y, b2 = z.z * wf[k].z, b3 = z.w * wf[k].w;
            ssb += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
          }
          yb4[tid] = yca;
          yb4[256 + tid] = ycb;
#pragma unroll
          for (int s2 = 16; s2 > 0; s2 >>= 1) { ssa += __shfl_xor_sync(0xffffffffu, ssa, s2); ssb += __shfl_xor_sync(0xffffffffu, ssb, s2); }
          if (lane == 0) { rb2[warp] = ssa; rb2[8 + warp] = ssb; }
        }
#pragma unroll 1
        for (int q = 2; q < ns; ++q) {  // (a third or later split slot: rare)
          const int p = __shfl_sync(0xffffffffu, spl_p, q);
          float4 yk[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) yk[k] = __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)p * 4096 + k * 1024 + tid * 4));
          float ssp = 0.f;
          float4 yc = yk[0];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float4 y = DLM_BFR(yk[k]);
            if (k == c) yc = y;
            const float a0 = y.x * wf[k].x, a1 = y.y * wf[k].y, a2 = y.z * wf[k].z, a3 = y.w * wf[k].w;
            ssp += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
          }
          yb4[q * 256 + tid] = yc;
#pragma unroll
          for (int s2 = 16; s2 > 0; s2 >>= 1) ssp += __shfl_xor_sync(0xffffffffu, ssp, s2);
          if (lane == 0) rb2[q * 8 + warp] = ssp;
        }
        consumer_sync();
#pragma unroll 1
        for (int q = 0; q < ns; ++q) {
          float tot = 0.f;
#pragma unroll
          for (int w2 = 0; w2 < 8; ++w2) tot += rb2[q * 8 + w2];
          const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * __shfl_sync(0xffffffffu, spl_w, q);
          const float4 y = yb4[q * 256 + tid];
          a.x += r * (y.x * w.x); a.y += r * (y.y * w.y); a.z += r * (y.z * w.z); a.w += r * (y.w * w.w);
        }
#ifdef MOE_E2T
        if (tid == 0) { E2U(140000, u, 15, gtimer()); E2U(140000, u, 14, ns); }
#endif
      }
    }
#elif defined(MOE_E2_SPLF)
    if constexpr (MOE_E2_SPLFV) {
      // (v800 MOE_E2_SPLF) the token's split slots compacted into lanes: lane j holds the j-th split pair and weight
      int ns = 0, spl_p = 0;
      float spl_w = 0.f;
      {
        const int e = lane < 8 ? (int)lid[t * 8 + lane] : -1;
        int pv = 0, ok = 0;
        float wv = 0.f;
        if (e >= 0) {
          const u32 word = bm[e * MW + (t >> 5)];
          const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
  #ifdef MOE_E2_KRS
        // (v892: the split pair's row in ykz[ypar]: tiles[].w = the tile's first pair + ypar * MAXP, set by the routing)
        if (ftile[e] + pr / T >= tsplit) { ok = 1; pv = tiles[ftile[e] + pr / T].w + pr % T; wv = P.topk_w[t * 8 + lane]; }
#else
        if (ftile[e] + pr / T >= tsplit) { ok = 1; pv = off[e] + pr; wv = P.topk_w[t * 8 + lane]; }
#endif
        }
        const u32 vm = __ballot_sync(0xffffffffu, ok);
        ns = __popc(vm);
        const int src = lane < ns ? (int)__fns(vm, 0, lane + 1) : 0;
        spl_p = __shfl_sync(0xffffffffu, pv, src);
        spl_w = __shfl_sync(0xffffffffu, wv, src);
      }
#ifdef MOE_E2T
      if (tid == 0) { E2UD(232000, u, 4, spl_w); }
#endif
      if (ns > 0) {
        // (v800 MOE_E2_SPLF) split pairs: thread tid's 16 columns k * 1024 + 4 tid of the full row (every k slice
        // summed, rounded to BF16), their sum of squares through one CTA barrier; this unit's 4 columns (k = c) kept
        // in shared memory (the ring is idle in the combine): one load round trip per split pair, compact code
        static_assert(1024 + 8 * 256 * 16 <= STAGE, "MOE_E2_SPLF scratch in ring slot 0");
        float* rb2 = reinterpret_cast<float*>(stages);            // [8 split slots][8 warps]
        float4* yb4 = reinterpret_cast<float4*>(stages + 1024);   // [8 split slots][256 threads]
        float4 wf[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) wf[k] = *reinterpret_cast<const float4*>(P.nw1 + k * 1024 + tid * 4);
#if defined(MOE_E2_KRS) && defined(MOE_E2_SPU2) && !defined(MOE_E2_KRS_NOC)
        // (v891 MOE_E2_KRS + SPU2) one summed fp32 row per split pair (ykz[ypar]), two split slots per load round trip
        const float* yrow = P.ypart + (size_t)scal[11] * MAXP * 4096;
#pragma unroll 1
        for (int q = 0; q < ns; q += 2) {
          const bool two = q + 1 < ns;
          const int p0 = __shfl_sync(0xffffffffu, spl_p, q), p1 = __shfl_sync(0xffffffffu, spl_p, (q + 1) & 31);
          float4 ya[4], yb[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            ya[k] = __ldcg(reinterpret_cast<const float4*>(yrow + (size_t)p0 * 4096 + k * 1024 + tid * 4));
            yb[k] = two ? __ldcg(reinterpret_cast<const float4*>(yrow + (size_t)p1 * 4096 + k * 1024 + tid * 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
          }
          float ssa = 0.f, ssb = 0.f;
          float4 yca = ya[0], ycb = yb[0];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float4 y = bf_round4(ya[k]), z = bf_round4(yb[k]);
            if (k == c) { yca = y; ycb = z; }
            const float a0 = y.x * wf[k].x, a1 = y.y * wf[k].y, a2 = y.z * wf[k].z, a3 = y.w * wf[k].w;
            ssa += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
            const float b0 = z.x * wf[k].x, b1 = z.y * wf[k].y, b2 = z.z * wf[k].z, b3 = z.w * wf[k].w;
            ssb += b0 * b0 + b1 * b1 + b2 * b2 + b3 * b3;
          }
          yb4[q * 256 + tid] = yca;
          if (two) yb4[(q + 1) * 256 + tid] = ycb;
#pragma unroll
          for (int s2 = 16; s2 > 0; s2 >>= 1) { ssa += __shfl_xor_sync(0xffffffffu, ssa, s2); ssb += __shfl_xor_sync(0xffffffffu, ssb, s2); }
          if (lane == 0) { rb2[q * 8 + warp] = ssa; if (two) rb2[(q + 1) * 8 + warp] = ssb; }
        }
#elif defined(MOE_E2_KRS) && !defined(MOE_E2_KRS_NOC)
#pragma unroll 1
        for (int q = 0; q < ns; ++q) {
          const int p = __shfl_sync(0xffffffffu, spl_p, q);
          float4 yk[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) yk[k] = __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)p * 4096 + k * 1024 + tid * 4));
#pragma unroll
          for (int k2 = 1; k2 < KSX; ++k2)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float4 v2 = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + k * 1024 + tid * 4));
              if (k2 < 0) { yk[k].x += v2.x; yk[k].y += v2.y; yk[k].z += v2.z; yk[k].w += v2.w; }
            }
          float ssp = 0.f;
          float4 yc = yk[0];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float4 y = bf_round4(yk[k]);
            if (k == c) yc = y;
            const float a0 = y.x * wf[k].x, a1 = y.y * wf[k].y, a2 = y.z * wf[k].z, a3 = y.w * wf[k].w;
            ssp += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
          }
          yb4[q * 256 + tid] = yc;
#ifdef MOE_E2T
          if (tid == 0 && q == 0) { E2UD(232000, u, 1, ssp); }
#endif
#pragma unroll
          for (int s2 = 16; s2 > 0; s2 >>= 1) ssp += __shfl_xor_sync(0xffffffffu, ssp, s2);
          if (lane == 0) rb2[q * 8 + warp] = ssp;
#ifdef MOE_E2T
          if (tid == 0) { E2UD(232000, u, 2, ssp); }
#endif
        }
#else
#pragma unroll 1
        for (int q = 0; q < ns; ++q) {
          const int p = __shfl_sync(0xffffffffu, spl_p, q);
          float4 yk[4];
#pragma unroll
          for (int k = 0; k < 4; ++k) yk[k] = __ldcg(reinterpret_cast<const float4*>(P.ypart + (size_t)p * 4096 + k * 1024 + tid * 4));
#pragma unroll
          for (int k2 = 1; k2 < KSX; ++k2)
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const float4 v2 = __ldcg(reinterpret_cast<const float4*>(P.ypart + ((size_t)k2 * P.pmax + p) * 4096 + k * 1024 + tid * 4));
              yk[k].x += v2.x; yk[k].y += v2.y; yk[k].z += v2.z; yk[k].w += v2.w;
            }
          float ssp = 0.f;
          float4 yc = yk[0];
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const float4 y = bf_round4(yk[k]);
            if (k == c) yc = y;
            const float a0 = y.x * wf[k].x, a1 = y.y * wf[k].y, a2 = y.z * wf[k].z, a3 = y.w * wf[k].w;
            ssp += a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
          }
          yb4[q * 256 + tid] = yc;
#pragma unroll
          for (int s2 = 16; s2 > 0; s2 >>= 1) ssp += __shfl_xor_sync(0xffffffffu, ssp, s2);
          if (lane == 0) rb2[q * 8 + warp] = ssp;
        }
#endif
        consumer_sync();
#ifdef MOE_E2T
        if (tid == 0) { E2UD(232000, u, 3, rb2[0]); }
#endif
#pragma unroll 1
        for (int q = 0; q < ns; ++q) {
          float tot = 0.f;
#pragma unroll
          for (int w2 = 0; w2 < 8; ++w2) tot += rb2[q * 8 + w2];
          const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * __shfl_sync(0xffffffffu, spl_w, q);
          const float4 y = yb4[q * 256 + tid];
          a.x += r * (y.x * w.x); a.y += r * (y.y * w.y); a.z += r * (y.z * w.z); a.w += r * (y.w * w.w);
        }
#ifdef MOE_E2T
        if (tid == 0) { E2U(140000, u, 15, gtimer()); E2U(140000, u, 14, ns); }
#endif
      }
    }
#endif
    const u32 lo = (u32)f2bf(a.x) | ((u32)f2bf(a.y) << 16);
    const u32 hi = (u32)f2bf(a.z) | ((u32)f2bf(a.w) << 16);
#ifdef MOE_E2T
    if (tid == 0) E2U(140000, u, 3, gtimer());
#endif
    *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
#ifdef MOE_E2T
    if (tid == 0) E2U(140000, u, 4, gtimer());
#endif
  }
#else
  int uprev = -1;
  for (int u = claim(CB + 5, blockIdx.x, gridDim.x, uprev); u < M * 4; u = claim(CB + 5, blockIdx.x, gridDim.x, uprev)) {
    const int t = u >> 2, c = u & 3;
    if (!token_fast(t)) continue;
    int plist[8];
    float wl[8];
    int np = 0;
#pragma unroll
    for (int sl = 0; sl < 8; ++sl) {
      const int e = lid[t * 8 + sl];
      plist[sl] = 0;
      wl[sl] = 0.f;
      if (e >= 0) {
        const u32 word = bm[e * MW + (t >> 5)];
        const int pr = wpre[e * MW + (t >> 5)] + __popc(word & ((1u << (t & 31)) - 1u));
        plist[np] = off[e] + pr;
        wl[np] = P.topk_w[t * 8 + sl];
        if (TILEDONE && tid == np * 32) {
          const int tl = ftile[e] + pr / T;
          const int want = NRB2 * (tl >= tsplit ? MOE_KSXM : KS2) * (HSPLW ? 2 : 1);
#ifndef MOE_NO_WORK
          while (ld_acquire(&cnt2[tl]) < want) {}
#endif
        }
        ++np;
      }
    }
    if constexpr (TILEDONE) consumer_sync();
    const int n = c * 1024 + tid * 4;
    float4 yv[8];
    float sv[8][2];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      if (q < np) {
        yv[q] = ld_bf4(P.yh + (size_t)plist[q] * 4096 + n);
        sv[q][0] = __ldcg(P.ssq + (size_t)plist[q] * 64 + lane);
        sv[q][1] = __ldcg(P.ssq + (size_t)plist[q] * 64 + 32 + lane);
      }
    }
    const float4 w = *reinterpret_cast<const float4*>(P.nw1 + n);
    float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int q = 0; q < 8; ++q) {
      if (q < np) {
        float ss = sv[q][0] + sv[q][1];
#pragma unroll
        for (int s2 = 16; s2 > 0; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);
        const float r = rsqrtf(ss * (1.f / 4096.f) + 1e-8f) * wl[q];
        a.x += r * (yv[q].x * w.x); a.y += r * (yv[q].y * w.y); a.z += r * (yv[q].z * w.z); a.w += r * (yv[q].w * w.w);
      }
    }
    const u32 lo = (u32)f2bf(a.x) | ((u32)f2bf(a.y) << 16);
    const u32 hi = (u32)f2bf(a.z) | ((u32)f2bf(a.w) << 16);
    *reinterpret_cast<uint2*>(P.out + (size_t)t * 4096 + n) = make_uint2(lo, hi);
  }
#endif
  }
  }
#ifdef MOE_NO_COMBINE
done_combine:
#endif
  if (tid == 0) MOE_TR(0, 9, 0);
  if (tid == 0) E2C(5);
  if (tid == 0) PRB(5);
#ifdef MOE_TIMING
  if (tid == 0) tdbg[3] = gtimer();
#endif
  // ------------------------------ reset for the next call ------------------------------
  // One acquire-release arrival per CTA: its uses of the counters happen before it, and the last
  // CTA's resets (ordered after its arrival by the barrier) happen after everyone's; kernel
  // completion publishes them to the next call. The last CTA's 256 consumer threads zero the
  // counters together: one thread's serial stores sat on the kernel's critical path.
  if constexpr (!PARV) {
  if (tid == 0) {
    int prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(P.ctr + 2) : "memory");
    scal[9] = prev == (int)gridDim.x - 1;
  }
  consumer_sync();
  if (scal[9]) {
    for (int i = tid; i < ntiles * 16; i += 256) cnt1[i] = 0;
    for (int i = tid; i < ntiles; i += 256) cnt2[i] = 0;
#ifdef MOE_FIXUP
    for (int i = tid; i < ntiles * NRB2; i += 256) P.ctr[6144 + i] = 0;
#endif
#ifdef MOE_TGATH
    for (int i = tid; i < ntiles; i += 256) P.ctr[4096 + i] = 0;
#endif
    if (tid < 6) P.ctr[tid] = 0;  // queue head, down items done, CTAs done, gathered, combine claims
  }
  }
  if (tid == 0) PRB(4);
  if (tid == 0) E2C(6);
#ifdef MOE_CLK
  if (tid == 0) { clkb[30] = gtimer(); clkb[31] = (u32)clock64(); }
#endif
}

// ------------------------------ one token (M = 1) ------------------------------
// Every local expert of the token is split into 128 units of 32 intermediate values. A unit runs
// its 64 gate/up rows (4 stages, the token's row resident in shared memory), then those 32 values'
// share of the down projection (2 stages from a slice-major copy of w2), and adds its partial down
// output into yacc. No CTA waits for another one until the last one combines: under a streaming
// load a cross-CTA signal takes microseconds to be seen.
struct Params1 {
  const u16* x; const int* ids; const float* topk_w;
  const float* gs13; const float* gs2; const float* nw1;
  const unsigned char* w2f; const unsigned char* s2f;
  u16* out; int* ctr; float* yacc; const unsigned char* tmap;
  int local_start;
  int* trc;  // MOE_TRACE1: per CTA 16 globaltimer stamps
  const unsigned char* w13; const unsigned char* s13;
  const unsigned char* w13f; const unsigned char* s13f;  // MOE_W13F: per unit and stage, contiguous
};
#ifdef MOE_TRACE1
#define TR1(k) do { if (tid == 0) P.trc[blockIdx.x * 16 + (k)] = (int)gtimer(); } while (0)
#else
#define TR1(k)
#endif
DEVI void red_v4(float* p, float4 v) {
#ifdef MOE_NO_RED  // timing only: the down partials are dropped
  if (v.x == 1.2345f) *p = v.y;
#else
  asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
               :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#endif
}
#ifndef MOE_YR
#define MOE_YR 1
#endif
#ifdef MOE1_TRS  // (timing) per-stage stamps: [4096 + (2 CTA + w5) * 64 + 2 it + k], k 0 ready, 1 computed
#define TRS1(k) do { if (lane == 0 && (warp == 0 || warp == 5) && it < 32) P.trc[4096 + (blockIdx.x * 2 + (warp == 5)) * 64 + 2 * it + (k)] = (int)gtimer(); } while (0)
#else
#define TRS1(k)
#endif
template <int NS>
__device__ __forceinline__ void moe1_body(const Params1& P) {
  constexpr int YR = MOE_YR;  // yacc replicas: fewer adds queue on any one line
  constexpr int STAGE = 36864, WB = 32768;
#if defined(MOE_S6) && defined(MOE_S6_1)
  constexpr bool S61 = true;  // 6-bit scales: 3 KB per stage instead of 4 (the slot keeps its size)
#else
  constexpr bool S61 = false;
#endif
  constexpr int SBY = S61 ? 3072 : 4096;
  extern __shared__ __align__(128) unsigned char smem[];
  u64* bars = reinterpret_cast<u64*>(smem);            // full[8], empty[8], x
  float* red = reinterpret_cast<float*>(smem + 256);   // [4 k-warps][64 rows] gate/up partials
  u32* inter = reinterpret_cast<u32*>(smem + 1280);    // [16] the unit's 32 intermediate values (bf16 pairs)
  int* flag = reinterpret_cast<int*>(smem + 1344);
  float* rsum = reinterpret_cast<float*>(smem + 1536); // [2][8][4] combine sums of squares
  float* cw = reinterpret_cast<float*>(smem + 1792);   // [8] per local expert: top-k weight, [8] down scale
  float* ystg = reinterpret_cast<float*>(smem + 2048); // [8 warps][256] down rows of a stage
  unsigned char* xres = smem + 10240;                  // the token's row
  unsigned char* stages = smem + 18432;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  // the token's local experts: every warp derives them from the ids (no barrier on a global load)
  const int4 v0 = reinterpret_cast<const int4*>(P.ids)[0], v1 = reinterpret_cast<const int4*>(P.ids)[1];
  if (tid == 0) {
    for (int s = 0; s < NS; ++s) { mbar_init(smem_addr(&bars[s]), 1); mbar_init(smem_addr(&bars[8 + s]), 8); }
    mbar_init(smem_addr(&bars[16]), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  u64 elist = 0;   // 5 bits per local expert, in slot order
  u32 slist = 0;   // 3 bits per local expert: its top-k slot
  int ne = 0;
  {
    const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = ev[j] - P.local_start;
      if ((unsigned)e < 32u) { elist |= (u64)e << (5 * ne); slist |= (u32)j << (3 * ne); ++ne; }
    }
  }
  const int nu = ne * 128;
  TR1(0);
#ifndef MOE_NO_WARMC
  if (warp == 0) {  // one warp per SM: the constant cache is the SM's
    warm_consts();
    WARM_P(P.x); WARM_P(P.ids); WARM_P(P.topk_w); WARM_P(P.gs13); WARM_P(P.gs2); WARM_P(P.nw1); WARM_P(P.w2f);
    WARM_P(P.s2f); WARM_P(P.out); WARM_P(P.ctr); WARM_P(P.yacc); WARM_P(P.tmap); WARM_P(P.local_start);
    WARM_P(P.trc); WARM_P(P.w13); WARM_P(P.s13);
  }
#endif
  if (warp == 8) {
    // ------------------------------ producer ------------------------------
    const u64 pol_w = policy_evict_first();
    const u32 stage0 = smem_addr(stages), bars0 = smem_addr(bars);
    const u64 tmap0 = reinterpret_cast<u64>(P.tmap) + (lane & 1) * 128;
    if (lane == 0) {
      mbar_arrive_tx(smem_addr(&bars[16]), 8192);
      bulk_g2s(smem_addr(xres), P.x, 8192, smem_addr(&bars[16]), policy_evict_last());
    }
    int it = 0;
#ifdef MOE_YLOC
    const int ub = (int)((long long)blockIdx.x * nu / gridDim.x), ue = (int)((long long)(blockIdx.x + 1) * nu / gridDim.x);
    for (int u = ub; u < ue; ++u) {
#else
    for (int u = blockIdx.x; u < nu; u += gridDim.x) {
#endif
      const int q = u >> 7, j = u & 127;
      const int e = (int)((elist >> (5 * q)) & 31);
      const unsigned char* w2u = P.w2f + (size_t)(e * 128 + j) * 65536;
      const unsigned char* s2u = P.s2f + (size_t)(e * 128 + j) * (2 * SBY);
      for (int st = 0; st < 6; ++st, ++it) {
        const int s = it % NS;
        const u32 ph = (it / NS) & 1;
        const u32 full = bars0 + s * 8;
        if (lane == 0) {
          mbar_sleep(bars0 + (8 + s) * 8, ph ^ 1);
          mbar_arrive_tx(full, WB + SBY);
        }
        __syncwarp();
        const u32 dst = stage0 + s * STAGE;
        if (st < 4) {
#ifdef MOE_W13F
          // the unit's gate/up rows stored stage-contiguous: one copy each for weights and scales
          if (lane == 0) bulk_g2s(dst, P.w13f + ((size_t)(e * 128 + j) * 4 + st) * 32768, 32768, full, pol_w);
          else if (lane == 1) bulk_g2s(dst + WB, P.s13f + ((size_t)(e * 128 + j) * 4 + st) * 4096, 4096, full, pol_w);
#elif !defined(MOE_FUSED_TMAP)
          // 4 k chunks x (weights, scales): plain bulk copies (tensor-map copies measure slower)
          if (lane < 8) {
            const int kc = st * 4 + (lane >> 1);
            const size_t blk = (size_t)kc * 512 + j * 4;
            if (lane & 1) bulk_g2s(dst + WB + (lane >> 1) * (SBY / 4), P.s13 + (size_t)e * (8192 * (SBY / 16)) + blk * (SBY / 16), SBY / 4, full, pol_w);
            else bulk_g2s(dst + (lane >> 1) * 8192, P.w13 + (size_t)e * (8192 * 2048) + blk * 2048, 8192, full, pol_w);
          }
#else
          if (lane < 2) tma_4d(dst + (lane ? WB : 0), tmap0, 0, j * 4, st * 4, e, full, pol_w);
#endif
        } else if (lane == 0) {
          bulk_g2s(dst, w2u + (st - 4) * 32768, 32768, full, pol_w);
        } else if (lane == 1) {
          bulk_g2s(dst + WB, s2u + (st - 4) * SBY, SBY, full, pol_w);
        }
      }
    }
    return;
  }
  if (warp > 8) return;
  // ------------------------------ consumers ------------------------------
  const int kw = warp & 3, rw = warp >> 2;
  const int g = lane >> 2, tig = lane & 3;

  mbar_wait(smem_addr(&bars[16]), 0);
  TR1(1);
  int it = 0;
  int un = 0;
  // what the combine reads besides yacc, loaded at the start of this CTA's last unit so the loads
  // are back when it ends (cw0, cw1 stored to cw before the arrival)
  float4 wv[4];
  float cw0 = 0.f, cw1 = 0.f;
  bool pre = false;
#ifdef MOE_YLOC
  // MOE_YLOC: the CTA's units are a contiguous block (mostly one expert's); each warp adds its rows'
  // down partials into this CTA's fp32 copy of y in shared memory and adds that into yacc once per
  // expert (when the next unit's expert differs, or after the last unit): ~3x fewer global atomics.
  float* yl = reinterpret_cast<float*>(stages + NS * STAGE);
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    *reinterpret_cast<float4*>(yl + h * 2048 + warp * 256 + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
    *reinterpret_cast<float4*>(yl + h * 2048 + warp * 256 + 128 + lane * 4) = make_float4(0.f, 0.f, 0.f, 0.f);
  }
  const int ub = (int)((long long)blockIdx.x * nu / gridDim.x), ue = (int)((long long)(blockIdx.x + 1) * nu / gridDim.x);
  for (int u = ub; u < ue; ++u, ++un) {
    const int q = u >> 7;
    if (u + 1 >= ue) {
#else
  for (int u = blockIdx.x; u < nu; u += gridDim.x, ++un) {
    const int q = u >> 7;
    if (u + (int)gridDim.x >= nu) {
#endif
#pragma unroll
      for (int k = 0; k < 4; ++k) wv[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
      if (tid < ne) {
        cw0 = P.topk_w[(slist >> (3 * tid)) & 7];
        cw1 = P.gs2[(int)((elist >> (5 * tid)) & 31)] * 256.f;
      }
      pre = true;
    }
    const int e = (int)((elist >> (5 * q)) & 31);
    const float gs1 = P.gs13[e] * 256.f;
    float acc[2][1][4], acc2[2][1][4];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
      for (int c = 0; c < 4; ++c) { acc[a][0][c] = 0.f; acc2[a][0][c] = 0.f; }
    // gate/up: 64 rows (4 row groups; this warp 2 of them and 256 k of each 1024-k stage)
#pragma unroll 1
    for (int st = 0; st < 4; ++st, ++it) {
      const int s = it % NS;
      mbar_wait(smem_addr(&bars[s]), (it / NS) & 1);
      TRS1(0);
      const unsigned char* sbase = stages + s * STAGE;
#ifndef MOE_F_NOCOMP
      stage_compute<1, 1, S61>(acc, acc2, sbase + (kw * 4 + rw * 2) * 2048 + lane * 16, sbase + WB + (kw * 4 + rw * 2) * (SBY / 16) + lane * (S61 ? 12 : 8),
                          xres + (st * 4 + kw) * 512 + tig * 32, 0);
#endif
      __syncwarp();
      TRS1(1);
      if (lane == 0) mbar_arrive(smem_addr(&bars[8 + s]));
    }
    if (un < 4) TR1(2 + 3 * un);
    // reduce the k-warps' partials (the token is column 0: lanes tig == 0), then SwiGLU
    if (tig == 0) {
#pragma unroll
      for (int a = 0; a < 2; ++a) {
        red[kw * 64 + 16 * (2 * rw + a) + g] = acc[a][0][0];
        red[kw * 64 + 16 * (2 * rw + a) + g + 8] = acc[a][0][2];
      }
    }
#ifdef MOE1_ABAR
    constexpr int ABW = 1;  // (the SwiGLU warp: not on the producer's SMSP)
    if (warp == ABW) {
      asm volatile("bar.sync 2, 256;" ::: "memory");  // every k-warp's partials are in
      if (lane < 16) {
        u32 h2[2];
#pragma unroll
        for (int k = 0; k < 2; ++k) {
          const int v = 2 * lane + k, rg = 16 * (v >> 3) + (v & 7);
          float gt = 0.f, up = 0.f;
#pragma unroll
          for (int k2 = 0; k2 < 4; ++k2) { gt += red[k2 * 64 + rg]; up += red[k2 * 64 + rg + 8]; }
          gt *= gs1; up *= gs1;
          h2[k] = f2bf(__fdividef(gt, 1.f + __expf(-gt)) * up);
        }
        inter[lane] = h2[0] | (h2[1] << 16);
      }
      __syncwarp();
      asm volatile("bar.arrive 3, 256;" ::: "memory");  // the intermediates are out
    } else {
      asm volatile("bar.arrive 2, 256;" ::: "memory");
    }
    u32 b00 = 0, b01 = 0, b10 = 0, b11 = 0;
#ifdef MOE1_DN
    if (warp == ABW) { const uint4 bq = *reinterpret_cast<const uint4*>(inter + 4 * tig); b00 = bq.x; b01 = bq.y; b10 = bq.z; b11 = bq.w; }
#else
    if (warp == ABW) { b00 = inter[tig]; b01 = inter[tig + 4]; b10 = inter[8 + tig]; b11 = inter[12 + tig]; }
#endif
#else
    consumer_sync();
    if (tid < 16) {
      // values 2 tid, 2 tid + 1: group q' = tid / 4 (gate rows 16 q' + i, up rows 16 q' + 8 + i)
      u32 h2[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        const int v = 2 * tid + k, rg = 16 * (v >> 3) + (v & 7);
        float gt = 0.f, up = 0.f;
#pragma unroll
        for (int k2 = 0; k2 < 4; ++k2) { gt += red[k2 * 64 + rg]; up += red[k2 * 64 + rg + 8]; }
        gt *= gs1; up *= gs1;
        h2[k] = f2bf(__fdividef(gt, 1.f + __expf(-gt)) * up);
      }
      inter[tid] = h2[0] | (h2[1] << 16);
    }
    consumer_sync();
    if (un < 4) TR1(3 + 3 * un);
    // B fragments of the down GEMM's two k16 steps (every column the token: all equal)
#ifdef MOE1_DN
    // (MOE1_DN) lane tig's k slots of both steps are intermediate values 8 tig .. 8 tig + 7 (words 4 tig ..)
    const uint4 bq = *reinterpret_cast<const uint4*>(inter + 4 * tig);
    const u32 b00 = bq.x, b01 = bq.y, b10 = bq.z, b11 = bq.w;
#else
    const u32 b00 = inter[tig], b01 = inter[tig + 4], b10 = inter[8 + tig], b11 = inter[12 + tig];
#endif
#endif
    // down: 2 stages of 2048 rows x 32 k; this warp 256 rows (8 row-group pairs) of each
#ifdef MOE1_EFL
    const bool efl = u + 1 >= ue || ((u + 1) >> 7) != q;  // (this expert's last unit in this CTA)
#endif
#pragma unroll 1
    for (int h = 0; h < 2; ++h, ++it) {
      const int s = it % NS;
      mbar_wait(smem_addr(&bars[s]), (it / NS) & 1);
      TRS1(0);
      const unsigned char* sbase = stages + s * STAGE;
      float* yw = ystg + warp * 256;
#ifndef MOE_F_NOCOMP
      {
        // the stage's words and scales first (a store to ystg ahead of a load would order it
        // after the store), then every row group's two steps, then the stores
        uint4 qv[8];
        uint2 sv[8];
        u32 s6[4][3];
#ifdef MOE1_DN
        static_assert(!S61, "MOE1_DN: 8-bit scales only");
        u32 sv4[8];  // (MOE1_DN) one scale word (r2, rowhalf bytes) per row-group pair
#pragma unroll
        for (int rp = 0; rp < 8; ++rp) {
          qv[rp] = *reinterpret_cast<const uint4*>(sbase + (warp * 8 + rp) * 512 + lane * 16);
          sv4[rp] = *reinterpret_cast<const u32*>(sbase + WB + (warp * 8 + rp) * 64 + g * 8 + (tig >> 1) * 4);
        }
#else
#pragma unroll
        for (int rp = 0; rp < 8; ++rp) {
          qv[rp] = *reinterpret_cast<const uint4*>(sbase + (warp * 8 + rp) * 512 + lane * 16);
          if constexpr (S61) {
            if ((rp & 1) == 0)
#pragma unroll
              for (int w3 = 0; w3 < 3; ++w3) s6[rp >> 1][w3] = *reinterpret_cast<const u32*>(sbase + WB + (warp * 4 + (rp >> 1)) * 96 + g * 12 + w3 * 4);
          } else {
            sv[rp] = *reinterpret_cast<const uint2*>(sbase + WB + (warp * 8 + rp) * 64 + g * 8);
          }
        }
#endif
#ifdef MOE1_ABAR
        if (h == 0 && warp != ABW) {
          asm volatile("bar.sync 3, 256;" ::: "memory");  // the intermediates (warp ABW's arrival)
          if (un < 4) TR1(3 + 3 * un);
#ifdef MOE1_DN
          const uint4 bq = *reinterpret_cast<const uint4*>(inter + 4 * tig);
          b00 = bq.x; b01 = bq.y; b10 = bq.z; b11 = bq.w;
#else
          b00 = inter[tig]; b01 = inter[tig + 4]; b10 = inter[8 + tig]; b11 = inter[12 + tig];
#endif
        }
#endif
        float co[16][2];
#pragma unroll
        for (int rp = 0; rp < 8; ++rp) {
#pragma unroll
          for (int r2 = 0; r2 < 2; ++r2) {
            const u32 w0 = r2 ? qv[rp].z : qv[rp].x, w1 = r2 ? qv[rp].w : qv[rp].y;
            float c[4] = {0.f, 0.f, 0.f, 0.f};
            u32 a0, a1, a2, a3;
            u32 t0, t1, t2, t3;
            if constexpr (S61) {
              // fields (rp & 1) * 8 + r2 * 4 + byte of the pair's 96 bits
              const u32* w6 = s6[rp >> 1];
              const int base = (rp & 1) * 8 + r2 * 4;
              t0 = base == 0 ? scale6<0>(w6[0], w6[1], w6[2]) : base == 4 ? scale6<4>(w6[0], w6[1], w6[2]) : base == 8 ? scale6<8>(w6[0], w6[1], w6[2]) : scale6<12>(w6[0], w6[1], w6[2]);
              t1 = base == 0 ? scale6<1>(w6[0], w6[1], w6[2]) : base == 4 ? scale6<5>(w6[0], w6[1], w6[2]) : base == 8 ? scale6<9>(w6[0], w6[1], w6[2]) : scale6<13>(w6[0], w6[1], w6[2]);
              t2 = base == 0 ? scale6<2>(w6[0], w6[1], w6[2]) : base == 4 ? scale6<6>(w6[0], w6[1], w6[2]) : base == 8 ? scale6<10>(w6[0], w6[1], w6[2]) : scale6<14>(w6[0], w6[1], w6[2]);
              t3 = base == 0 ? scale6<3>(w6[0], w6[1], w6[2]) : base == 4 ? scale6<7>(w6[0], w6[1], w6[2]) : base == 8 ? scale6<11>(w6[0], w6[1], w6[2]) : scale6<15>(w6[0], w6[1], w6[2]);
            } else {
#if defined(MOE1_DN) && defined(MOE1_DSEL) && defined(MOE_FAST_SCALES)
              // (MOE1_DSEL) bytes 2 r2, 2 r2 + 1 (rows g, g + 8) -> one BF16 pair (s_g, s_g8) * 2^118
              u32 x;
              if (r2) asm("prmt.b32 %0, %1, 0, 0x4342;" : "=r"(x) : "r"(sv4[rp]));
              else asm("prmt.b32 %0, %1, 0, 0x4140;" : "=r"(x) : "r"(sv4[rp]));
              t0 = x * c_s16 + 0x77007700u;
              t1 = t2 = t3 = t0;
#elif defined(MOE1_DN)
              t0 = r2 ? scale_of<2, true>(sv4[rp]) : scale_of<0, true>(sv4[rp]);
              t1 = r2 ? scale_of<3, true>(sv4[rp]) : scale_of<1, true>(sv4[rp]);
              t2 = t0; t3 = t1;
#else
              const u32 sw = r2 ? sv[rp].y : sv[rp].x;
              t0 = scale_of<0, true>(sw); t1 = scale_of<1, true>(sw); t2 = scale_of<2, true>(sw); t3 = scale_of<3, true>(sw);
#endif
            }
#if defined(MOE1_DN) && defined(MOE1_DSEL) && defined(MOE_FAST_SCALES)
            dequant_o(w0, t0, a0, a1, a2, a3);
            mma16816(c, a0, a1, a2, a3, b00, b01);
            dequant_o(w1, t0, a0, a1, a2, a3);
            mma16816(c, a0, a1, a2, a3, b10, b11);
#else
            dequant(w0, t0, t1, a0, a1, a2, a3);
            mma16816(c, a0, a1, a2, a3, b00, b01);
            dequant(w1, t2, t3, a0, a1, a2, a3);
            mma16816(c, a0, a1, a2, a3, b10, b11);
#endif
            co[rp * 2 + r2][0] = c[0];
            co[rp * 2 + r2][1] = c[2];
          }
        }
        if (tig == 0) {
#pragma unroll
          for (int q = 0; q < 16; ++q) { yw[q * 16 + g] = co[q][0]; yw[q * 16 + g + 8] = co[q][1]; }
        }
      }
#endif
      __syncwarp();
      TRS1(1);
      if (lane == 0) mbar_arrive(smem_addr(&bars[8 + s]));
#ifdef MOE_YLOC
      {  // (this lane's 8 of the warp's rows: only it reads and writes them)
        float* yo = yl + h * 2048 + warp * 256;
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          float4 a = *reinterpret_cast<const float4*>(yo + hb * 128 + lane * 4);
          const float4 b = *reinterpret_cast<const float4*>(yw + hb * 128 + lane * 4);
          a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w;
#ifdef MOE1_EFL
          if (efl) {  // (the expert's last unit here: this half's rows are final)
            red_v4(P.yacc + (q * YR + (blockIdx.x & (YR - 1))) * 4096 + h * 2048 + warp * 256 + hb * 128 + lane * 4, a);
            a = make_float4(0.f, 0.f, 0.f, 0.f);
          }
#endif
          *reinterpret_cast<float4*>(yo + hb * 128 + lane * 4) = a;
        }
      }
#else
      float* ya = P.yacc + (q * YR + (blockIdx.x & (YR - 1))) * 4096 + h * 2048 + warp * 256;
      red_v4(ya + lane * 4, *reinterpret_cast<const float4*>(yw + lane * 4));
      red_v4(ya + 128 + lane * 4, *reinterpret_cast<const float4*>(yw + 128 + lane * 4));
#endif
      __syncwarp();
    }
#if defined(MOE_YLOC) && !defined(MOE1_EFL)
    if (u + 1 >= ue || ((u + 1) >> 7) != q) {  // this expert's last unit here: its sums into yacc
#pragma unroll
      for (int h = 0; h < 2; ++h)
#pragma unroll
        for (int hb = 0; hb < 2; ++hb) {
          float* yo = yl + h * 2048 + warp * 256 + hb * 128 + lane * 4;
          red_v4(P.yacc + (q * YR + (blockIdx.x & (YR - 1))) * 4096 + h * 2048 + warp * 256 + hb * 128 + lane * 4,
                 *reinterpret_cast<const float4*>(yo));
          *reinterpret_cast<float4*>(yo) = make_float4(0.f, 0.f, 0.f, 0.f);
        }
    }
#endif
    if (un < 4) TR1(4 + 3 * un);
#ifdef MOE_ECOMB
    consumer_sync();  // this unit's adds (every warp) before the count (cumulative release)
    if (tid == 0) red_release_add(P.ctr + 8 + q, 1);
#endif
  }
  // ------------------------------ combine (the last CTA) ------------------------------
  if (!pre) {  // (no unit here)
#pragma unroll
    for (int k = 0; k < 4; ++k) wv[k] = *reinterpret_cast<const float4*>(P.nw1 + (tid + 256 * k) * 4);
    if (tid < ne) {
      cw0 = P.topk_w[(slist >> (3 * tid)) & 7];
      cw1 = P.gs2[(int)((elist >> (5 * tid)) & 31)] * 256.f;
    }
  }
  if (tid < ne) { cw[tid] = cw0; cw[8 + tid] = cw1; }
#ifdef MOE_ECOMB
  // Early combine: CTAs done with their units claim experts in order; each waits for its expert's
  // 128 units, adds the expert's normalized output into oacc, and the last expert's combiner writes
  // out = oacc + its own share. Experts that finish early are combined while others still stream.
  // ctr: [0] arrivals, [1] experts combined, [2] experts added to oacc, [3] claims, [8 + q] units of q
  float* oacc = P.yacc + 8 * YR * 4096;
  if (ne == 0 && blockIdx.x == 0) {
#pragma unroll
    for (int k = 0; k < 4; ++k) *reinterpret_cast<uint2*>(P.out + (tid + 256 * k) * 4) = make_uint2(0u, 0u);
  }
  consumer_sync();
  for (;;) {
    if (tid == 0) *flag = atomicAdd(P.ctr + 3, 1);
    consumer_sync();
    const int qx = *flag;
    consumer_sync();
    if (qx >= ne) break;
    if (tid == 0) { while (ld_acquire(P.ctr + 8 + qx) < 128) {} }
    consumer_sync();
    const float gsc = cw[8 + qx];
    float v[16];
    float ss = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int r = 0; r < YR; ++r) {
        const float4 u = __ldcg(reinterpret_cast<const float4*>(P.yacc + (qx * YR + r) * 4096 + (tid + 256 * k) * 4));
        y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
      }
      v[4 * k] = y.x * gsc * wv[k].x; v[4 * k + 1] = y.y * gsc * wv[k].y;
      v[4 * k + 2] = y.z * gsc * wv[k].z; v[4 * k + 3] = y.w * gsc * wv[k].w;
#pragma unroll
      for (int i2 = 0; i2 < 4; ++i2) ss += v[4 * k + i2] * v[4 * k + i2];
    }
#pragma unroll
    for (int r = 0; r < YR; ++r)
#pragma unroll
      for (int k = 0; k < 4; ++k)
        __stcg(reinterpret_cast<float4*>(P.yacc + (qx * YR + r) * 4096 + (tid + 256 * k) * 4), make_float4(0.f, 0.f, 0.f, 0.f));
#pragma unroll
    for (int s2 = 16; s2 > 0; s2 >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, s2);
    if (lane == 0) rsum[warp] = ss;
    if (tid == 0) rsum[16] = __int_as_float(atomicAdd(P.ctr + 1, 1));  // experts combined before this one
    consumer_sync();
    float tot = 0.f;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += rsum[w];
    const int before = __float_as_int(rsum[16]);
    const float rr = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * cw[qx];
    consumer_sync();
    if (before < ne - 1) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        red_v4(oacc + (tid + 256 * k) * 4, make_float4(rr * v[4 * k], rr * v[4 * k + 1], rr * v[4 * k + 2], rr * v[4 * k + 3]));
      consumer_sync();  // every thread's adds before the count (cumulative release)
      if (tid == 0) red_release_add(P.ctr + 2, 1);
    } else {
      // the last expert: the others' shares are in oacc once their adds are counted
      if (tid == 0) { while (ld_acquire(P.ctr + 2) < ne - 1) {} }
      consumer_sync();
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int n = (tid + 256 * k) * 4;
        float4 o = ne > 1 ? __ldcg(reinterpret_cast<const float4*>(oacc + n)) : make_float4(0.f, 0.f, 0.f, 0.f);
        o.x += rr * v[4 * k]; o.y += rr * v[4 * k + 1]; o.z += rr * v[4 * k + 2]; o.w += rr * v[4 * k + 3];
        const u32 lo = (u32)f2bf(o.x) | ((u32)f2bf(o.y) << 16), hi = (u32)f2bf(o.z) | ((u32)f2bf(o.w) << 16);
        *reinterpret_cast<uint2*>(P.out + n) = make_uint2(lo, hi);
        if (ne > 1) __stcg(reinterpret_cast<float4*>(oacc + n), make_float4(0.f, 0.f, 0.f, 0.f));
      }
      if (tid < ne) P.ctr[8 + tid] = 0;
      if (tid == 0) { P.ctr[1] = 0; P.ctr[2] = 0; }
    }
  }
  // arrivals: the last CTA resets the claim counter (every claim, the failing ones included, is done)
  if (tid == 0) {
    int prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(P.ctr) : "memory");
    if (prev == (int)gridDim.x - 1) { P.ctr[0] = 0; P.ctr[3] = 0; }
  }
  TR1(15);
}
#else
  consumer_sync();  // the CTA's adds before thread 0's release (cumulative)
  if (tid == 0) {
    int prev;
    asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;" : "=r"(prev) : "l"(P.ctr) : "memory");
    *flag = prev == (int)gridDim.x - 1;
  }
  TR1(14);
  consumer_sync();
  if (!*flag) return;
  TR1(10);
  // Experts in groups of 4: a group's rows are loaded together and one barrier reduces all their
  // sums of squares (rsum [2][8 warps][4], alternating groups).
  float accv[16];
#pragma unroll
  for (int k = 0; k < 16; ++k) accv[k] = 0.f;
  for (int q0 = 0, rnd = 0; q0 < ne; q0 += 4, ++rnd) {
    float v[4][16], ss[4];
#pragma unroll
    for (int gq = 0; gq < 4; ++gq) {
      const int q = q0 + gq;
      ss[gq] = 0.f;
      const bool live = q < ne;
      const float gsc = live ? cw[8 + q] : 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        // (no store to yacc until every load of the group is issued: a store behind a load of the
        // same address waits for it, and every later load behind the store)
        float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
        if (live) {
#pragma unroll
          for (int r = 0; r < YR; ++r) {
            const float4 u = __ldcg(reinterpret_cast<const float4*>(P.yacc + (q * YR + r) * 4096 + (tid + 256 * k) * 4));
            y.x += u.x; y.y += u.y; y.z += u.z; y.w += u.w;
          }
        }
        v[gq][4 * k] = y.x * gsc * wv[k].x; v[gq][4 * k + 1] = y.y * gsc * wv[k].y;
        v[gq][4 * k + 2] = y.z * gsc * wv[k].z; v[gq][4 * k + 3] = y.w * gsc * wv[k].w;
#pragma unroll
        for (int i = 0; i < 4; ++i) ss[gq] += v[gq][4 * k + i] * v[gq][4 * k + i];
      }
    }
    if (rnd == 0) TR1(11);
    // zero this group's rows for the next call
#pragma unroll
    for (int gq = 0; gq < 4; ++gq)
      if (q0 + gq < ne)
#pragma unroll
        for (int r = 0; r < YR; ++r)
#pragma unroll
          for (int k = 0; k < 4; ++k)
            __stcg(reinterpret_cast<float4*>(P.yacc + ((q0 + gq) * YR + r) * 4096 + (tid + 256 * k) * 4), make_float4(0.f, 0.f, 0.f, 0.f));
#pragma unroll
    for (int s2 = 16; s2 > 0; s2 >>= 1)
#pragma unroll
      for (int gq = 0; gq < 4; ++gq) ss[gq] += __shfl_xor_sync(0xffffffffu, ss[gq], s2);
    if (lane == 0)
#pragma unroll
      for (int gq = 0; gq < 4; ++gq) rsum[(rnd & 1) * 32 + warp * 4 + gq] = ss[gq];
    consumer_sync();
    if (rnd == 0) TR1(12);
#pragma unroll
    for (int gq = 0; gq < 4; ++gq) {
      const int q = q0 + gq;
      if (q < ne) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += rsum[(rnd & 1) * 32 + w * 4 + gq];
        const float r = rsqrtf(tot * (1.f / 4096.f) + 1e-8f) * cw[q];
#pragma unroll
        for (int k = 0; k < 16; ++k) accv[k] += r * v[gq][k];
      }
    }
  }
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const int n = (tid + 256 * k) * 4;
    const u32 lo = (u32)f2bf(accv[4 * k]) | ((u32)f2bf(accv[4 * k + 1]) << 16);
    const u32 hi = (u32)f2bf(accv[4 * k + 2]) | ((u32)f2bf(accv[4 * k + 3]) << 16);
    *reinterpret_cast<uint2*>(P.out + n) = make_uint2(lo, hi);
  }
  if (tid == 0) *P.ctr = 0;  // for the next call (ordered before it by the kernel boundary)
  TR1(15);
}
#endif
extern "C" __global__ void __launch_bounds__(288, 1) moe1_3(Params1 p) { moe1_body<3>(p); }
extern "C" __global__ void __launch_bounds__(288, 1) moe1_4(Params1 p) { moe1_body<4>(p); }
extern "C" __global__ void __launch_bounds__(288, 1) moe1_5(Params1 p) { moe1_body<5>(p); }

// ------------------------------ one token, two phases (WP-B1, v560 MOE1_TWO) ------------------------------
// 128 CTAs x 11 warps (0-7 consumers, 8 producer, 9 epilogue, 10 intermediate fetcher). Every stage is one
// 36 KB block of 16 weight rows x the full K = 4096 (32 KB of E2M1 words, 4 KB of E4M3 scales): consumer warp w
// takes k [512 w, 512 w + 512) of it, its B fragments (the token's 512 values, or the expert's intermediate)
// resident in 64 registers, and leaves 16 FP32 row partials in shared memory; warp 9 reduces them.
//   phase A (local experts in order): CTA b's 4 items per expert = gate rows 8 j .. 8 j + 7 and the same up rows,
//     j = 4 b + k; warp 9 applies SwiGLU and stores the item's 8 BF16 intermediates as four 8-byte words
//     (pair, epoch): readers check freshness per word, no fence or counter on the critical path.
//   phase B (same order): CTA b owns output rows [32 b, 32 b + 32) of every expert (2 stages); warp 10 polls the
//     expert's 4096 epoch-tagged intermediates into shared memory, the consumers load their B fragments from it.
//   combine: per expert, each CTA adds its rows' sum of squares into ss[call parity]; one grid-wide count
//     (monotonic: call c waits for 128 (c + 1), its epoch is c + 1); every CTA writes its own 32 output rows.
// (WP-B1c baked moe1t switches; escapes MOE1T_NO_<name>)
#ifndef MOE1T_NO_FXSS
#define MOE1T_FXSS
#endif
#ifndef MOE1T_NO_CTRE
#define MOE1T_CTRE
#endif
#ifndef MOE1T_NO_OLATE
#define MOE1T_OLATE
#endif
// (B1 baked: MOE1T_RF, MOE1T_XHC, MOE1T_XLEAN=2; escapes MOE1T_NO_<name> give v4111's moe1t)
// (EC baked: the bs1 end chain EC_OF + EC_UP1 + EC_R4 in moe1t's warp 9; escape EC_NO_B1END gives the base's moe1t)
#ifndef EC_NO_B1END
#define EC_OF
#define EC_UP1
#define EC_R4
#endif
#ifndef MOE1T_NO_RF
#define MOE1T_RF
#endif
#ifndef MOE1T_NO_XHC
#define MOE1T_XHC
#endif
#ifndef MOE1T_NO_XLEAN
#define MOE1T_XLEAN 2
#endif
struct Params1T {
  const u16* x; const int* ids; const float* topk_w;
  const float* gs13; const float* gs2; const float* nw1;
  const unsigned char* wa; const unsigned char* wb;  // [32][512 items][36864], [32][256 row blocks][36864]
  u16* out; int* ctr; float* ss; unsigned long long* ib;  // ctr[0] arrivals (monotonic), ss [2][8], ib [8][512][4]
  int local_start;
  int* trc;
};
#ifndef MOE1T_NO_HSUS
#define MOE1T_HSUS
#endif
#ifndef MOE1T_NO_FLEAN
#define MOE1T_FLEAN
#endif
#ifndef MOE1T_NO_F2
#define MOE1T_F2
#endif
#ifndef MOE1T_NO_FDLY
#define MOE1T_FDLY 500
#endif
#if defined(MOE1T_TOBS) && !defined(MOE1T_TRACE)
#error "MOE1T_TOBS: trace builds only"
#endif
#if defined(MOE1T_SIGW) && (defined(MOE1T_TOBS) || defined(MOE1T_TAIL2) || defined(MOE1T_PIPE2))
#error "MOE1T_SIGW: not with TOBS (both are warp 12), TAIL2, PIPE2"
#endif
#if defined(MOE1T_SIGB) && (defined(MOE1T_COLS) || defined(MOE1T_XN) || !defined(MOE1T_FLEAN))
#error "MOE1T_SIGB: not with COLS / XN, needs FLEAN"
#endif
#if defined(MOE1T_F2) && (defined(MOE1T_TOBS) || defined(MOE1T_SIGW))
#define MOE1T_THREADS 416
#define MOE1T_FW 2
#elif defined(MOE1T_F2)
#define MOE1T_THREADS 384
#define MOE1T_FW 2
#else
#define MOE1T_THREADS 352
#define MOE1T_FW 1
#endif
#ifndef MOE1T_NO_WARM
#define MOE1T_WARM
#endif
#ifndef MOE1T_NO_REL1
#define MOE1T_REL1
#endif
#ifdef MOE1T_HSUS
#define HWAIT(b, p) mbar_sleep_h<200>(b, p)
#else
#define HWAIT(b, p) mbar_wait(b, p)
#endif
#ifdef MOE1T_REL1
#define REL1V true
#else
#define REL1V false
#endif
#ifdef MOE1T_TAIL2
#define T2V true
#else
#define T2V false
#endif
#ifdef MOE1T_WBL
#define MOE1T_WBLV MOE1T_WBL
#if !defined(MOE_WPN_1TNB) || defined(MOE1T_TAIL2)
#error "MOE1T_WBL: needs the MOE_WPN_1TNB producer, not with MOE1T_TAIL2"
#endif
#else
#define MOE1T_WBLV 0
#endif
#if defined(MOE1T_PIPE2) && defined(MOE1T_S6)
#error "MOE1T_PIPE2: 8-bit scales only"
#endif
#if defined(MOE1T_CTRE) && !defined(MOE1T_FXSS)
#error "MOE1T_CTRE: needs MOE1T_FXSS (v1002's counter is the arrival barrier)"
#endif
#if defined(MOE1T_MPOLL) && (!defined(MOE1T_FXSS) || defined(MOE1T_EPRE))
#error "MOE1T_MPOLL: with MOE1T_FXSS, not with MOE1T_EPRE"
#endif
#if defined(MOE1T_EPRE) && !defined(MOE1T_FXSS)
#error "MOE1T_EPRE: needs MOE1T_FXSS"
#endif
#if defined(MOE1T_COLS) && defined(MOE1T_XN)
#error "MOE1T_COLS: not with MOE1T_XN"
#endif
#if defined(MOE1T_BL4) && defined(MOE1T_XN)
#error "MOE1T_BL4: not with MOE1T_XN"
#endif
#if defined(MOE1T_BCPS) && (defined(MOE1T_BL4) || defined(MOE1T_XN) || defined(MOE1T_COLS) || defined(MOE1T_PIPE))
#error "MOE1T_BCPS (v2000): not with BL4 (use MOE1T_BCPS_ZA), XN, COLS, PIPE"
#endif
#if defined(MOE1T_BCPS_ZA) && !defined(MOE1T_BCPS)
#error "MOE1T_BCPS_ZA: needs MOE1T_BCPS"
#endif
#if defined(MOE1T_XRA) + defined(MOE1T_XNOX) + defined(MOE1T_XNODEP) + defined(MOE1T_XNOLD) + defined(MOE1T_XNOPR) + defined(MOE1T_XLEAN) > 1 || (defined(MOE1T_XHC) && (defined(MOE1T_XRA) || defined(MOE1T_XNOX) || defined(MOE1T_XNODEP) || defined(MOE1T_XNOLD) || defined(MOE1T_XNOPR)))
#error "WP-B1X: one of MOE1T_XRA / XNOX / XNODEP / XNOLD / XNOPR / XLEAN (MOE1T_XHC only with XLEAN)"
#endif
#if (defined(MOE1T_XHC) || defined(MOE1T_XRA) || defined(MOE1T_XNOX) || defined(MOE1T_XNODEP) || defined(MOE1T_XNOLD) || defined(MOE1T_XNOPR) || defined(MOE1T_XLEAN)) && (!defined(MOE1T_FXSS) || !defined(MOE1T_FLEAN) || MOE1T_FW != 2 || defined(MOE1T_XN) || defined(MOE1T_SIGB) || defined(MOE1T_FLATE) || defined(MOE1T_F0DLY) || defined(MOE1T_TOUCH) || defined(MOE1T_COLS) || defined(MOE1T_NODEP))
#error "WP-B1X exchange switches: need FXSS + FLEAN + F2; not with XN, SIGB, FLATE, F0DLY, TOUCH, COLS, NODEP"
#endif
#if defined(MOE1T_XRA) && !(MOE1T_XRA == 1 || MOE1T_XRA == 2)
#error "MOE1T_XRA: 1 (warp 9 releases) or 2 (the fetcher releases)"
#endif
#ifdef MOE1T_TRACE
#define TRE(k) do { P.trc[28672 + blockIdx.x * 32 + (k)] = (int)gtimer(); } while (0)
#define TRT(k) do { P.trc[blockIdx.x * 32 + (k)] = (int)gtimer(); } while (0)
#define TRTV(k, v) do { P.trc[blockIdx.x * 32 + (k)] = (v); } while (0)
#ifdef MOE1T_TRLITE
#define TRS2(k)
#else
#define TRS2(k) do { if (lane == 0 && (warp == 0 || warp == 5) && it < 32) P.trc[4096 + (blockIdx.x * 2 + (warp == 5)) * 64 + 2 * it + (k)] = (int)gtimer(); } while (0)
#endif
#else
#define TRT(k)
#define TRE(k)
#define TRTV(k, v)
#define TRS2(k)
#endif
// bytes A and A + 1 of w (rows g and g + 8 of one 16-k block) -> one BF16 pair (s_g, s_g8) * 2^118
template <int A> DEVI u32 spair(u32 w) {
#ifdef MOE_FAST_SCALES
  u32 x;
  asm("prmt.b32 %0, %1, 0, %2;" : "=r"(x) : "r"(w), "n"(0x4040 | ((A + 1) << 8) | A));
  return x * c_s16 + 0x77007700u;
#else
  return (scale_pair((w >> (8 * A)) & 0xFFu) & 0xFFFFu) | (scale_pair((w >> (8 * A + 8)) & 0xFFu) & 0xFFFF0000u);
#endif
}
DEVI void st_relaxed_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("st.relaxed.gpu.global.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
DEVI uint4 ld_relaxed_2x64(const unsigned long long* p) {  // two 8-byte words, each read whole
  unsigned long long a, b;
  asm volatile("ld.relaxed.gpu.global.v2.u64 {%0, %1}, [%2];" : "=l"(a), "=l"(b) : "l"(p) : "memory");
  return make_uint4((u32)a, (u32)(a >> 32), (u32)b, (u32)(b >> 32));
}
DEVI void red_add_f32(float* p, float v) { asm volatile("red.relaxed.gpu.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
DEVI float ld_relaxed_f32(const float* p) { float v; asm volatile("ld.relaxed.gpu.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory"); return v; }
DEVI unsigned long long ld_relaxed_u64(const unsigned long long* p) {
  unsigned long long v; asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v;
}
DEVI int ld_relaxed_s32(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
#ifdef MOE1T_FXSS
#if defined(MOE1T_TAGSS) || !defined(MOE1T_FLEAN)
#error "MOE1T_FXSS: needs MOE1T_FLEAN, not with MOE1T_TAGSS"
#endif
DEVI void red_add_u64(unsigned long long* p, unsigned long long v) {
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}
DEVI void red_add_s32(int* p, int v) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
#endif
#if defined(MOE1T_SIGB) || defined(MOE1T_SIGW)
DEVI void st_rel_cta(const volatile int* p, int v) {
  asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(smem_addr((const void*)p)), "r"(v) : "memory");
}
DEVI int ld_acq_cta(const volatile int* p) {
  int v; asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_addr((const void*)p)) : "memory"); return v;
}
#endif
#ifdef MOE1T_FXSS
DEVI u32 bf2maxabs(u32 m, u32 a, u32 b) {  // per bf16 half: max(m, |a|, |b|) (m >= 0)
  u32 d;
  asm("{ .reg .b32 t, u; and.b32 t, %2, 0x7FFF7FFF; and.b32 u, %3, 0x7FFF7FFF; max.bf16x2 t, t, u; max.bf16x2 %0, %1, t; }"
      : "=r"(d) : "r"(m), "r"(a), "r"(b));
  return d;
}
#endif
#ifdef MOE1T_BCPS
// ---- MOE1T_BCPS (WP-BCPS, dev/moe_v1700.py): block-column post-scale stage (moe1t layout, 8-bit scales) ----
// dequant_o's integer ops without the multiplies: BF16 pairs E2M1 * 2^-126 (exact; 0.5 subnormal, -0 kept)
DEVI void bc_dec(u32 q, u32& a0, u32& a1, u32& a2, u32& a3) {
  a0 = q & M_BF;
  a1 = (q * c_shl[0]) & M_BF;
  a2 = rotl(q, 10) & M_BF;
  a3 = ((q * c_shl[1]) & 0x80C080C0u) | (rotl(q, 14) & 0x01000100u);
}
DEVI void bc_mma0(float (&d)[4], u32 a0, u32 a1, u32 a2, u32 a3, u32 b0, u32 b1) {  // D = A B (C = 0)
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}
// scale byte B of w -> FP32 s * 2^104. MOE_FAST_SCALES (zero or normal positive E4M3): the byte's 7 bits at [26:20] OR
// 0x70000000 (exponent e4 + 224); a zero scale's block has zero codes, so its 2^97 is harmless. Otherwise exact for any
// E4M3: (sign, bits) at FP32 [31], [26:20] = s * 2^-120 (subnormals included), times 2^112 twice.
__constant__ u32 c_bcs[3] = {1u << 20, 1u << 12, 1u << 4};
__constant__ u32 c_bcor = 0x70000000u;
template <int B> DEVI float bc_scf(u32 w) {
#ifdef MOE_FAST_SCALES
  u32 t;
  if constexpr (B == 0) t = w * c_bcs[0];
  else if constexpr (B == 1) t = w * c_bcs[1];
  else if constexpr (B == 2) t = w * c_bcs[2];
  else t = w >> 4;
  return __uint_as_float((t & 0x07F00000u) | c_bcor);
#else
  const u32 b = (w >> (8 * B)) & 0xFFu;
  float f = __uint_as_float(((b & 0x80u) << 24) | ((b & 0x7Fu) << 20));
  return f * 5.192296858534828e33f * 5.192296858534828e33f;  // (* 2^112 * 2^112)
#endif
}
#define BC_XS 0x57805780u  // (BF16 pair 2^48, 2^48: the B fragments' exact pre-scale)
#define BC_DQF 1.4901161193847656e-08f  // (2^-26: the stage output is E2M1 * s * x' * 2^-22 with x' = x * 2^48 = E2M1 * s * x * 2^26)
DEVI u32 bc_xs(u32 v) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(v), "r"(BC_XS)); return d; }
DEVI u32 bc_xm(u32 v, u32 m) { u32 d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(v), "r"(m)); return d; }  // (m: 2^48 or 0)
// One consumer warp's stage (as stage_two): y0 / y1 = rows g / g + 8 over this lane's 8 blocks only (the 4 quad lanes'
// sums are added by the caller); xb = the BCPS fragments (lane g == 2 tig: its tig's 128 k of x * 2^48, else zeros).
DEVI void stage_bcps1t(float& y0, float& y1, const unsigned char* wp, const unsigned char* sp, const u32 (&xb)[64]) {
  uint4 qw[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) qw[i] = *reinterpret_cast<const uint4*>(wp + i * 512);
  const uint4 sv = *reinterpret_cast<const uint4*>(sp);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const u32 sw = (i >> 1) == 0 ? sv.x : (i >> 1) == 1 ? sv.y : (i >> 1) == 2 ? sv.z : sv.w;
    const float s0 = (i & 1) ? bc_scf<2>(sw) : bc_scf<0>(sw);
    const float s1 = (i & 1) ? bc_scf<3>(sw) : bc_scf<1>(sw);
    u32 a0, a1, a2, a3;
    float d[4];
    bc_dec(qw[i].x, a0, a1, a2, a3);
    bc_mma0(d, a0, a1, a2, a3, xb[8 * i], xb[8 * i + 1]);
    bc_dec(qw[i].y, a0, a1, a2, a3);
    mma16816(d, a0, a1, a2, a3, xb[8 * i + 2], xb[8 * i + 3]);
    bc_dec(qw[i].z, a0, a1, a2, a3);
    mma16816(d, a0, a1, a2, a3, xb[8 * i + 4], xb[8 * i + 5]);
    bc_dec(qw[i].w, a0, a1, a2, a3);
    mma16816(d, a0, a1, a2, a3, xb[8 * i + 6], xb[8 * i + 7]);
    y0 = fmaf(d[0], s0, y0);
    y1 = fmaf(d[2], s1, y1);
  }
}
#endif
#if defined(MOE1T_XHC) || defined(MOE1T_XRA) || defined(MOE1T_XNOX) || defined(MOE1T_XNODEP) || defined(MOE1T_XNOLD) || defined(MOE1T_XNOPR) || defined(MOE1T_XLEAN)
// ---- WP-B1X: per-expert arrival words, [2 call parities][8 experts] 128-byte lines at float offset 1536 of ss
// (word 0 the count of CTAs whose items are out, word 1 (MOE1T_XRA) max |h| as BF16 bits); CTA 0 zeroes the other
// parity's lines for the next call, as FXSS does with its words ----
DEVI void x_red_add_s32(int* p, int v) { asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEVI void x_red_rel_add_s32(int* p, int v) { asm volatile("red.release.gpu.global.add.s32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEVI void x_red_max_u32(unsigned* p, unsigned v) { asm volatile("red.relaxed.gpu.global.max.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory"); }
DEVI int x_ld_rlx_s32(const int* p) { int v; asm volatile("ld.relaxed.gpu.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
DEVI void x_fence_acq_rel_gpu() { asm volatile("fence.acq_rel.gpu;" ::: "memory"); }
DEVI uint4 x_ld_rlx_v4(const void* p) {
  uint4 v; asm volatile("ld.relaxed.gpu.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory"); return v;
}
DEVI void x_st_rlx_v4(void* p, u32 a, u32 b, u32 c, u32 d) {
  asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(p), "r"(a), "r"(b), "r"(c), "r"(d) : "memory");
}
DEVI void x_st_rel_cta(volatile int* p, int v) { asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(smem_addr((const void*)p)), "r"(v) : "memory"); }
DEVI u32 x_bfmax3(u32 m, u32 a, u32 b) { u32 d; asm("{ .reg .b32 t; max.bf16x2 t, %1, %2; max.bf16x2 %0, %3, t; }" : "=r"(d) : "r"(a), "r"(b), "r"(m)); return d; }
DEVI u32 x_bfmin3(u32 m, u32 a, u32 b) { u32 d; asm("{ .reg .b32 t; min.bf16x2 t, %1, %2; min.bf16x2 %0, %3, t; }" : "=r"(d) : "r"(a), "r"(b), "r"(m)); return d; }
DEVI int x_ld_acq_cta(volatile int* p) { int v; asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_addr((const void*)p)) : "memory"); return v; }
#endif
#if defined(MOE1T_TRACE) && defined(MOE1T_TRLITE)
#define MOE1T_XTRS  // (WP-B1X: per-expert fetch stats in trc[4096 + 128 b + 32 (warp - 10) + 8 q + j], the area TRLITE leaves unused)
#define XT_CNT() xt_cnt = gtimer();
#define XT_REL() xt_rel = gtimer();
#define XT_RS() do { xt_l = gtimer(); if (xt_r == 0) xt_f = xt_l; ++xt_r; } while (0);
#define XT_WREL(q) if ((q) < 4) P.trc[4096 + blockIdx.x * 128 + 64 + (q)] = (int)gtimer();
#else
#define XT_CNT()
#define XT_REL()
#define XT_RS()
#define XT_WREL(q)
#endif

// One consumer warp's share of a stage: 16 rows x 512 k = 32 words per lane (8 LDS.128, each one 16-k scale block
// of rows g and g + 8), one LDS.128 of scales, 32 mma.sync against the resident B fragments xb (two accumulators).
// (MOE1T_TAIL2: block i at wp + (i / 4) * 16384 + (i % 4) * 512, and the second k half only after barB's phase parB)
template <bool S6, bool T2>
DEVI void stage_two(float (&c0)[4], float (&c1)[4], const unsigned char* wp, const unsigned char* sp, const u32 (&xb)[64],
                    u32 barB = 0, u32 parB = 0) {
  uint4 qw[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    if constexpr (T2) {
      if (i == 4) mbar_wait(barB, parB);
      qw[i] = *reinterpret_cast<const uint4*>(wp + (i >> 2) * 16384 + (i & 3) * 512);
    } else {
      qw[i] = *reinterpret_cast<const uint4*>(wp + i * 512);
    }
  }
  uint4 sv;
  u32 R6[8];
  if constexpr (S6) {  // (MOE1T_S6: the lane's 12 bytes, block i's pair = s6o_bf's R[i])
    const u32* s3 = reinterpret_cast<const u32*>(sp);
    s6o_bf(s3[0], s3[1], s3[2], R6);
  } else {
    sv = *reinterpret_cast<const uint4*>(sp);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    u32 R;
    if constexpr (S6) {
      R = R6[i];
    } else {
      const u32 sw = (i >> 1) == 0 ? sv.x : (i >> 1) == 1 ? sv.y : (i >> 1) == 2 ? sv.z : sv.w;
      R = (i & 1) ? spair<2>(sw) : spair<0>(sw);
    }
    u32 a0, a1, a2, a3;
    dequant_o(qw[i].x, R, a0, a1, a2, a3);
    mma16816(c0, a0, a1, a2, a3, xb[8 * i], xb[8 * i + 1]);
    dequant_o(qw[i].y, R, a0, a1, a2, a3);
    mma16816(c1, a0, a1, a2, a3, xb[8 * i + 2], xb[8 * i + 3]);
    dequant_o(qw[i].z, R, a0, a1, a2, a3);
    mma16816(c0, a0, a1, a2, a3, xb[8 * i + 4], xb[8 * i + 5]);
    dequant_o(qw[i].w, R, a0, a1, a2, a3);
    mma16816(c1, a0, a1, a2, a3, xb[8 * i + 6], xb[8 * i + 7]);
  }
}

// (v1305 MOE1T_PIPE) stage_two with a hook after block PB: the previous stage's epilogue runs inside this stage's body
template <bool S6, int PB, class Epi>
DEVI void stage_two_p(float (&c0)[4], float (&c1)[4], const unsigned char* wp, const unsigned char* sp, const u32 (&xb)[64], Epi&& epi) {
  uint4 qw[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) qw[i] = *reinterpret_cast<const uint4*>(wp + i * 512);
  uint4 sv;
  u32 R6[8];
  if constexpr (S6) {
    const u32* s3 = reinterpret_cast<const u32*>(sp);
    s6o_bf(s3[0], s3[1], s3[2], R6);
  } else {
    sv = *reinterpret_cast<const uint4*>(sp);
  }
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    u32 R;
    if constexpr (S6) {
      R = R6[i];
    } else {
      const u32 sw = (i >> 1) == 0 ? sv.x : (i >> 1) == 1 ? sv.y : (i >> 1) == 2 ? sv.z : sv.w;
      R = (i & 1) ? spair<2>(sw) : spair<0>(sw);
    }
    u32 a0, a1, a2, a3;
    dequant_o(qw[i].x, R, a0, a1, a2, a3);
    mma16816(c0, a0, a1, a2, a3, xb[8 * i], xb[8 * i + 1]);
    dequant_o(qw[i].y, R, a0, a1, a2, a3);
    mma16816(c1, a0, a1, a2, a3, xb[8 * i + 2], xb[8 * i + 3]);
    dequant_o(qw[i].z, R, a0, a1, a2, a3);
    mma16816(c0, a0, a1, a2, a3, xb[8 * i + 4], xb[8 * i + 5]);
    dequant_o(qw[i].w, R, a0, a1, a2, a3);
    mma16816(c1, a0, a1, a2, a3, xb[8 * i + 6], xb[8 * i + 7]);
    if (i == PB) epi();
  }
}

// (v1308 MOE1T_PIPE2) stage_two_p with blocks 0, 1 and the scale word carried in; hooks after blocks PB (the previous
// stage's epilogue) and PB2 (the next stage's wait + first loads)
DEVI uint4 lds128v(u32 a) {
  uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v;
}
template <int PB, int PB2, class Epi, class Nxt>
DEVI void stage_two_q(float (&c0)[4], float (&c1)[4], const unsigned char* wp, const uint4 q0, const uint4 q1, const uint4 sv,
                      const u32 (&xb)[64], Epi&& epi, Nxt&& nxt) {
  uint4 qw[8];
  qw[0] = q0; qw[1] = q1;
#pragma unroll
  for (int i = 2; i < 8; ++i) qw[i] = *reinterpret_cast<const uint4*>(wp + i * 512);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const u32 sw = (i >> 1) == 0 ? sv.x : (i >> 1) == 1 ? sv.y : (i >> 1) == 2 ? sv.z : sv.w;
    const u32 R = (i & 1) ? spair<2>(sw) : spair<0>(sw);
    u32 a0, a1, a2, a3;
    dequant_o(qw[i].x, R, a0, a1, a2, a3);
    mma16816(c0, a0, a1, a2, a3, xb[8 * i], xb[8 * i + 1]);
    dequant_o(qw[i].y, R, a0, a1, a2, a3);
    mma16816(c1, a0, a1, a2, a3, xb[8 * i + 2], xb[8 * i + 3]);
    dequant_o(qw[i].z, R, a0, a1, a2, a3);
    mma16816(c0, a0, a1, a2, a3, xb[8 * i + 4], xb[8 * i + 5]);
    dequant_o(qw[i].w, R, a0, a1, a2, a3);
    mma16816(c1, a0, a1, a2, a3, xb[8 * i + 6], xb[8 * i + 7]);
    if (i == PB) epi();
    if (i == PB2) nxt();
  }
}

#ifndef SS_K1
#define SS_K1 0
#endif
#define SSB1(i) (((SSK1) >> (i)) & 1u)
#define SSM1(i) if constexpr (SSB1(i)) asm volatile("" ::: "memory");
template <int NS, bool S6>
__device__ __forceinline__ void moe1t_body(const Params1T& P) {
  constexpr unsigned SSK1 = (NS == 4 && !S6) ? (unsigned)(SS_K1) : 0u;
  constexpr int STAGE = S6 ? 35840 : 36864, WB = 32768;
  constexpr int SLN = S6 ? 12 : 16;  // scale bytes per lane
  constexpr bool T2 = T2V;
  constexpr int SB = SLN * 256;  // (MOE1T_TAIL2: the scales first, then the two k halves)
  constexpr float DQF = S6 ? 16384.f : 256.f;  // (the decode's 2^-8, or the S6O pair's 2^-14)
#if defined(MOE1T_BCPS) && !defined(MOE1T_XN)
  constexpr int BCM = (S6 || T2) ? 0 : MOE1T_BCPS;  // (MOE1T_BCPS: 1 both phases, 2 phase B only; 8-bit scales, no TAIL2)
  constexpr float DQFA = BCM == 1 ? BC_DQF : DQF, DQFB = BCM ? BC_DQF : DQF;
#define BC_ST(x) (BCM ? bc_xs(x) : (x))
#else
  constexpr int BCM = 0;
#define BC_ST(x) (x)
#endif
  extern __shared__ __align__(128) unsigned char smem[];
  u64* bars = reinterpret_cast<u64*>(smem);  // [0, NS) full, [8, 8 + NS) empty, 16 x, 17-20 pfull, 21-24 pempty, 25-26 ifull, 27-28 iempty
  volatile int* scal = reinterpret_cast<volatile int*>(smem + 256);  // [0] epoch, [2] experts whose items this CTA stored
#ifdef MOE1T_FXSS
  volatile u32* hmxs = reinterpret_cast<volatile u32*>(smem + 320);  // [8 experts][2 fetcher warps] max |h| (bf16 bits)
#endif
  float* part = reinterpret_cast<float*>(smem + 512);   // [4 slots (REL1: NS ring slots)][8 warps][16 rows] stage partials
  float* yv = reinterpret_cast<float*>(smem + 3072);    // [8 experts][32 rows] normalized-input rows of this CTA
  constexpr bool REL1 = REL1V;
  unsigned char* xres = smem + 4096;                    // the token's row (8 KB)
  unsigned char* ibuf = smem + 12288;                   // [2][8 KB] an expert's intermediate, B-fragment order (swizzled)
  unsigned char* stages = smem + 28672;
#ifdef MOE1T_BCPS
  unsigned char* zr = stages + NS * STAGE;  // (MOE1T_BCPS: 256 zero bytes after the ring, the off lanes' B fragments)
#endif
#define BAR(i) smem_addr(&bars[i])
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int4 v0 = reinterpret_cast<const int4*>(P.ids)[0], v1 = reinterpret_cast<const int4*>(P.ids)[1];
  const int nb1_eid = (NS == 4 && !S6) ? P.ids[lane & 7] - P.local_start : 32;

  if (tid == 0) {
    TRT(0);
#ifdef MOE1T_TRACE
    { u32 smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid)); TRTV(31, (int)smid); }  // (v1301)
#endif
#ifdef MOES_1IN
#pragma unroll 1
#endif
    for (int s = 0; s < NS; ++s) { mbar_init(BAR(s), 1); mbar_init(BAR(8 + s), REL1 ? 1 : 8); }
    mbar_init(BAR(16), 1);
    if (REL1) {
#ifdef MOES_1IN
#pragma unroll 1
#endif
      for (int s = 0; s < NS; ++s) mbar_init(BAR(17 + s), 8);
    } else {
      for (int s = 0; s < 4; ++s) { mbar_init(BAR(17 + s), 8); mbar_init(BAR(21 + s), 1); }
    }
    for (int s = 0; s < 2; ++s) { mbar_init(BAR(25 + s), MOE1T_FW); mbar_init(BAR(27 + s), 8); }
    mbar_init(BAR(29), 1);
    scal[2] = 0;
#ifdef MOE1T_DRYF
    scal[6] = 0;
#endif
#ifdef MOE1T_SIGW
    for (int s = 0; s < NS; ++s) scal[32 + s] = 0;  // (MOE1T_SIGW: per slot, 1 + the last stage index that has landed)
#endif
#ifdef MOE1T_SIGB
    for (int s = 36; s < 56; ++s) scal[s] = 0;  // (MOE1T_SIGB: [36 + 2 fw + b] 'full' by fetcher warp, [40 + 2 w + b] 'loaded' by consumer warp)
#endif
#ifdef MOE1T_FLATE
    scal[3] = 0;  // (MOE1T_FLATE: phase-A items this CTA has stored)
#endif
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
#ifdef MOE1T_BCPS
  if (BCM && tid < 16) reinterpret_cast<uint4*>(zr)[tid] = make_uint4(0u, 0u, 0u, 0u);
#endif
  __syncthreads();
  u64 elist = 0;
  u32 slist = 0;
  int ne = 0;
#ifdef MOE1T_EDISP
  // (WP-COLD MOE1T_EDISP: each role computes the expert list after its dispatch; the empty asm makes its copy of the ids
  // opaque, so the computation (which waits for the ids' HBM load) cannot be hoisted above the role's far jump)
#define MOE1T_ELIST() do { \
    int4 u0 = v0, u1 = v1; \
    asm volatile("" : "+r"(u0.x), "+r"(u0.y), "+r"(u0.z), "+r"(u0.w), "+r"(u1.x), "+r"(u1.y), "+r"(u1.z), "+r"(u1.w)); \
    const int ev[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w}; \
    _Pragma("unroll") \
    for (int j = 0; j < 8; ++j) { \
      const int e = ev[j] - P.local_start; \
      if ((unsigned)e < 32u) { elist |= (u64)e << (5 * ne); slist |= (u32)j << (3 * ne); ++ne; } \
    } \
  } while (0)
#elif defined(MOE1T_EDISP1)
  // (MOE1T_EDISP1: only the producer computes its list after its dispatch; the other roles share the computation, now
  // placed after the producer's block)
#define MOE1T_ELIST1() do {     int4 u0 = v0, u1 = v1;     asm volatile("" : "+r"(u0.x), "+r"(u0.y), "+r"(u0.z), "+r"(u0.w), "+r"(u1.x), "+r"(u1.y), "+r"(u1.z), "+r"(u1.w));     const int ev[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};     _Pragma("unroll")     for (int j = 0; j < 8; ++j) {       const int e = ev[j] - P.local_start;       if ((unsigned)e < 32u) { elist |= (u64)e << (5 * ne); slist |= (u32)j << (3 * ne); ++ne; }     }   } while (0)
#define MOE1T_ELIST() do {} while (0)
#else
  if constexpr (NS == 4 && !S6) {
    const bool valid = lane < 8 && (unsigned)nb1_eid < 32u;
    const u32 active = __ballot_sync(0xffffffffu, valid);
    const int rank = __popc(active & ((1u << lane) - 1u));
    const u64 ep = valid ? (u64)(u32)nb1_eid << (5 * rank) : 0ull;
    const u32 lo = __reduce_or_sync(0xffffffffu, (u32)ep);
    const u32 high = __reduce_or_sync(0xffffffffu, (u32)(ep >> 32));
    elist = (u64)lo | ((u64)high << 32);
    slist = __reduce_or_sync(0xffffffffu, valid ? (u32)lane << (3 * rank) : 0u);
    ne = __popc(active);
  } else {
    const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = ev[j] - P.local_start;
      if ((unsigned)e < 32u) { elist |= (u64)e << (5 * ne); slist |= (u32)j << (3 * ne); ++ne; }
    }
  }
#define MOE1T_ELIST() do {} while (0)
#endif
  const int blk = blockIdx.x;
#ifdef MOE1T_LATEW
  // (WP-COLD MOE1T_LATEW = warp mask: those warps sleep MOE1T_LATEWD ns before the role dispatch, so their cold code
  // fetch does not compete with the producer's)
#ifdef MOE1T_LATEWS
  if ((MOE1T_LATEW >> warp) & 1) { const u32 t0 = gtimer(); while ((int)(gtimer() - t0) < (MOE1T_LATEWD)) {} }  // (spin: exact)
#else
  if ((MOE1T_LATEW >> warp) & 1) __nanosleep(MOE1T_LATEWD);
#endif
#endif
#ifndef MOE1T_PLAST
  if (warp == 8) {
    MOE1T_ELIST();
#if defined(MOE1T_EDISP1) && !defined(MOE1T_EDISP1X)
    MOE1T_ELIST1();
#endif
    // ------------------------------ producer: one bulk copy per stage ------------------------------
    SSM1(3)
#ifdef MOE_WPN_1TNB
    if constexpr (REL1) {  // (MOE_WPN_1TNB: warp-wide loop, named-barrier slot waits, one elected lane issues)
      const u64 pol = policy_evict_first();
      if (elect_one()) {
        mbar_arrive_tx(BAR(16), 8192);
        bulk_g2s(smem_addr(xres), P.x, 8192, BAR(16), policy_evict_last());
#if defined(MOE1T_DRYF) && !defined(MOE1T_DRYF2)
        scal[6] = 1;  // (MOE1T_DRYF: the consumers' dry pass may start)
#endif
      }
      __syncwarp();
#ifdef MOE1T_EDISP1X
      MOE1T_ELIST1();  // (MOE1T_EDISP1X: after the token row's copy, which needs no routing)
#endif
      int it = 0;
#ifdef MOES_1PH
#pragma unroll 1
#endif
      for (int ph = 0; ph < 2; ++ph)
        for (int q = 0; q < ne; ++q) {
          const int e = (int)((elist >> (5 * q)) & 31);
#if MOE1T_WBLV == 1
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 512 + 4 * blk) * STAGE;
          constexpr size_t BST = STAGE;  // (MOE1T_WBL: the stride between a CTA's phase-B blocks)
#elif MOE1T_WBLV == 2
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + blk) * STAGE;
          const size_t BST = ph == 0 ? (size_t)STAGE : (size_t)128 * STAGE;
#else
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + 2 * blk) * STAGE;
          constexpr size_t BST = STAGE;
#endif
#ifdef MOES_1PU
#pragma unroll 1
#endif
          for (int k = 0; k < (ph == 0 ? 4 : 2); ++k, ++it) {
            const int s = it % NS;
            if (it >= NS) asm volatile("bar.sync %0, 64;" :: "r"(4 + NS + s) : "memory");
#ifdef MOE1T_S0DLY
            if (it == 1) {  // (MOE1T_S0DLY: stage 0 ahead of the rest of the initial burst)
              const u32 t0 = gtimer();
              while ((int)(gtimer() - t0) < MOE1T_S0DLY) __nanosleep(32);
            }
#endif
            if (elect_one()) {
              if (T2 && it == 6 * ne - 1) {
                mbar_arrive_tx(BAR(29), SB + 16384);
                bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * STAGE, SB + 16384, BAR(29), pol);
                mbar_arrive_tx(BAR(s), 16384);
                bulk_g2s(smem_addr(stages + s * STAGE + SB + 16384), src + (size_t)k * STAGE + SB + 16384, 16384, BAR(s), pol);
              } else {
                mbar_arrive_tx(BAR(s), STAGE);
                bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * BST, STAGE, BAR(s), pol);
              }
#ifdef MOE1T_TRACE
              if (it < 32) P.trc[20480 + blockIdx.x * 32 + it] = (int)gtimer();  // (v1301: copy issued)
#endif
#ifdef MOE1T_DRYF2
              if (it == NS - 1) scal[6] = 1;  // (MOE1T_DRYF2: after the initial burst's copies)
#endif
            }
            __syncwarp();
          }
        }
      if (lane == 0) TRT(3);
      return;
    }
#endif
    if (lane == 0) {
      const u64 pol = policy_evict_first();
      mbar_arrive_tx(BAR(16), 8192);
      bulk_g2s(smem_addr(xres), P.x, 8192, BAR(16), policy_evict_last());
      int it = 0;
#ifdef MOES_1PH
#pragma unroll 1
#endif
      for (int ph = 0; ph < 2; ++ph)
        for (int q = 0; q < ne; ++q) {
          const int e = (int)((elist >> (5 * q)) & 31);
#if MOE1T_WBLV == 1
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 512 + 4 * blk) * STAGE;
          constexpr size_t BST = STAGE;  // (MOE1T_WBL: the stride between a CTA's phase-B blocks)
#elif MOE1T_WBLV == 2
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + blk) * STAGE;
          const size_t BST = ph == 0 ? (size_t)STAGE : (size_t)128 * STAGE;
#else
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + 2 * blk) * STAGE;
          constexpr size_t BST = STAGE;
#endif
#ifdef MOES_1PU
#pragma unroll 1
#endif
          for (int k = 0; k < (ph == 0 ? 4 : 2); ++k, ++it) {
            const int s = it % NS;
            mbar_sleep(BAR(8 + s), ((it / NS) & 1) ^ 1);
            if (T2 && it == 6 * ne - 1) {  // (the CTA's last stage: scales + k half 0 on barrier 29, k half 1 on the slot's)
              mbar_arrive_tx(BAR(29), SB + 16384);
              bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * STAGE, SB + 16384, BAR(29), pol);
              mbar_arrive_tx(BAR(s), 16384);
              bulk_g2s(smem_addr(stages + s * STAGE + SB + 16384), src + (size_t)k * STAGE + SB + 16384, 16384, BAR(s), pol);
            } else {
              mbar_arrive_tx(BAR(s), STAGE);
              bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * STAGE, STAGE, BAR(s), pol);
            }
          }
        }
      TRT(3);
    }
    return;
  }
#endif
#if defined(MOE1T_EDISP1) && !defined(MOE1T_EDISP)
  {
    const int ev[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int e = ev[j] - P.local_start;
      if ((unsigned)e < 32u) { elist |= (u64)e << (5 * ne); slist |= (u32)j << (3 * ne); ++ne; }
    }
  }
#endif
  if (warp < 8) {
    MOE1T_ELIST();
    // ------------------------------ consumers ------------------------------
    const int g = lane >> 2, tig = lane & 3;
    SSM1(0)
    if constexpr (SSB1(1)) asm volatile("" :: "r"(g), "r"(tig));
#ifndef MOE_NO_WARMC
    if (warp == 1) {
      warm_consts();
      WARM_P(P.x); WARM_P(P.ids); WARM_P(P.topk_w); WARM_P(P.gs13); WARM_P(P.gs2); WARM_P(P.nw1); WARM_P(P.wa);
      WARM_P(P.wb); WARM_P(P.out); WARM_P(P.ctr); WARM_P(P.ss); WARM_P(P.ib); WARM_P(P.local_start); WARM_P(P.trc);
    }
#endif
    u32 xb[64];
    const int na = 4 * ne, nt = 6 * ne;
    if constexpr (SSB1(2)) asm volatile("" :: "r"(na), "r"(nt));
#ifdef MOE1T_COLS
    int nl = 0;  // (MOE1T_COLS: the next expert whose fragments are not loaded yet)
#endif
#if defined(MOE1T_PIPE2) && !defined(MOE1T_PIPE)
#error "MOE1T_PIPE2: needs MOE1T_PIPE"
#endif
#ifdef MOE1T_PIPE
#if !defined(MOE_WPN_1TNB) || !defined(MOE1T_REL1) || defined(MOE1T_TAIL2)
#error "MOE1T_PIPE: with the 1TNB / REL1 slot hand-offs, not with TAIL2"
#endif
    // (MOE1T_PIPE: the previous stage's partials, written inside the next stage's body)
    bool pnd = false;
    float pa0 = 0.f, pa1 = 0.f, pb0 = 0.f, pb1 = 0.f;
    u32 paddr = 0;
    int pbar = 0;
    u32 ptig = 0;  // (the lanes holding the stage's B column: tig == column / 2)
#ifdef MOE1T_PIPE2
    // (MOE1T_PIPE2: the next stage's blocks 0, 1 and scale word, loaded in this stage's tail; nq: they are loaded)
    uint4 nq0 = make_uint4(0, 0, 0, 0), nq1 = nq0, nsv = nq0;
    bool nq = false;
#endif
    auto pepi = [&]() {
      if (pnd) {
        const float va = pa0 + pa1, vb = pb0 + pb1;
#ifdef MOE1T_COLS
        asm volatile("{ .reg .pred p; setp.eq.u32 p, %0, %4; @p st.shared.f32 [%1], %2; @p st.shared.f32 [%1+32], %3; }"
                     :: "r"(tig), "r"(paddr), "f"(va), "f"(vb), "r"(ptig));
#else
        asm volatile("{ .reg .pred p; setp.eq.u32 p, %0, 0; @p st.shared.f32 [%1], %2; @p st.shared.f32 [%1+32], %3; }"
                     :: "r"(tig), "r"(paddr), "f"(va), "f"(vb));
#endif
        asm volatile("bar.arrive %0, 288;" :: "r"(pbar));
      }
    };
#endif
#ifdef MOE1T_WARM
    // (MOE1T_WARM: a first iteration it = -1, right at entry, runs the stage on whatever slot 0 holds without waits
    // or signals, so the stage loop's code is fetched while the memory system is still idle; result discarded)
    constexpr int IT0 = -1;
#ifdef MOES_1XZ
#pragma unroll
    for (int m = 0; m < 64; ++m) asm volatile("" : "=r"(xb[m]));
#else
#pragma unroll
    for (int m = 0; m < 64; ++m) xb[m] = 0u;
#endif
#ifdef MOE1T_DRYF
    while (scal[6] == 0) {}  // (MOE1T_DRYF: after the producer's first issue)
#endif
#else
    constexpr int IT0 = 0;
#endif
#pragma unroll 1
    for (int it = IT0; it < nt; ++it) {
      const bool dry = IT0 < 0 && it < 0;
      if (it == 0) {  // the token's row as the phase-A B fragments
        mbar_wait(BAR(16), 0);
        if (warp == 0 && lane == 0) TRT(1);
#ifdef MOE1T_XN
        const unsigned char* xp = xres + 1024 * warp + 32 * tig;  // (XN: block i of this lane at 128 i, adjacent tig lanes)
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          const uint4 v = *reinterpret_cast<const uint4*>(xp + 128 * (m >> 1) + 16 * (m & 1));
#else
        // (MOE1T_BCPS = 1: only lanes g == 2 tig hold the row, as x * 2^48: every lane loads as today (the row load's
        // timing is load-bearing, wpb1c.md: BL4) and the multiplier is 2^48 or 0; MOE1T_BCPS_ZA: the rest read the zero area)
#ifdef MOE1T_BCPS_ZA
        const unsigned char* xp = (BCM == 1 && g != 2 * tig) ? zr : xres + (512 * warp + 128 * tig) * 2;
        constexpr u32 xm = 0x57805780u;
#else
        const unsigned char* xp = xres + (512 * warp + 128 * tig) * 2;
#ifdef MOE1T_BCPS
        const u32 xm = g == 2 * tig ? 0x57805780u : 0u;
#endif
#endif
#ifdef MOE1T_BL4
        if (lane < 4)  // (MOE1T_BL4: B column 0 = lanes 0-3; the other columns are never read back)
#endif
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          const uint4 v = *reinterpret_cast<const uint4*>(xp + 16 * m);
#endif
#if defined(MOE1T_BCPS) && !defined(MOE1T_XN)
          if constexpr (BCM == 1) {
            xb[4 * m] = bc_xm(v.x, xm); xb[4 * m + 1] = bc_xm(v.y, xm); xb[4 * m + 2] = bc_xm(v.z, xm); xb[4 * m + 3] = bc_xm(v.w, xm);
          } else
#endif
          {
          xb[4 * m] = v.x; xb[4 * m + 1] = v.y; xb[4 * m + 2] = v.z; xb[4 * m + 3] = v.w;
          }
        }
      }
#ifdef MOE1T_COLS
      // (MOE1T_COLS: the next expert's fragments into its own column as soon as its intermediate is in ibuf; blocking
      // only when its first stage is next and it is not loaded yet)
      if (it >= 0) {
        const bool need = nl < ne && it >= na + 2 * nl;  // expert nl's first stage is this one
        if (nl < ne && (nl < 7 || it >= na)) {
          bool rdy;
          if (need) { mbar_wait(BAR(25 + (nl & 1)), (nl >> 1) & 1); rdy = true; }
          else rdy = __all_sync(0xFFFFFFFFu, mbar_test(BAR(25 + (nl & 1)), (nl >> 1) & 1));
          if (rdy) {
            const int cn = nl < 7 ? nl + 1 : 0;
            if (g == cn) {
              const unsigned char* ip = ibuf + (nl & 1) * 8192 + (warp * 4 + tig) * 256;
#pragma unroll
              for (int m = 0; m < 16; ++m) {
                const uint4 v = *reinterpret_cast<const uint4*>(ip + 16 * (m ^ tig));
                xb[4 * m] = v.x; xb[4 * m + 1] = v.y; xb[4 * m + 2] = v.z; xb[4 * m + 3] = v.w;
              }
            }
            __syncwarp();
            if (lane == 0) mbar_arrive(BAR(27 + (nl & 1)));
#ifdef MOE1T_TRACE
            if (warp == 0 && lane == 0 && nl < 4) TRT(4 + nl);
#endif
            ++nl;
          }
        }
      }
      if (false) {
#else
      else if (it >= na && ((it - na) & 1) == 0) {  // a phase-B expert starts: its intermediate as the B fragments
#endif
        const int qb = (it - na) >> 1;
#ifdef MOE1T_SIGB
        while (ld_acq_cta(scal + 36 + (qb & 1)) != qb + 1 || (MOE1T_FW == 2 && ld_acq_cta(scal + 38 + (qb & 1)) != qb + 1)) {}
        if (false)
#endif
        mbar_wait(BAR(25 + (qb & 1)), (qb >> 1) & 1);
#ifdef MOE1T_XN
        const unsigned char* ip = ibuf + (qb & 1) * 8192 + 1024 * warp + 32 * tig;  // (XN: natural order, as the token row)
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          const uint4 v = *reinterpret_cast<const uint4*>(ip + 128 * (m >> 1) + 16 * (m & 1));
#else
#ifdef MOE1T_BCPS
        // (MOE1T_BCPS: only lanes g == 2 tig hold the intermediate (the fetchers stored it as x * 2^48); the rest read zeros)
        const unsigned char* ip = (BCM && g != 2 * tig) ? zr : ibuf + (qb & 1) * 8192 + (warp * 4 + tig) * 256;
#else
        const unsigned char* ip = ibuf + (qb & 1) * 8192 + (warp * 4 + tig) * 256;
#endif
#ifdef MOE1T_BL4
        if (lane < 4)  // (MOE1T_BL4)
#endif
#ifdef MOE1T_RF
        if (P.local_start != -77777)
#endif
#pragma unroll
        for (int m = 0; m < 16; ++m) {
          const uint4 v = *reinterpret_cast<const uint4*>(ip + 16 * (m ^ tig));
#endif
          xb[4 * m] = v.x; xb[4 * m + 1] = v.y; xb[4 * m + 2] = v.z; xb[4 * m + 3] = v.w;
        }
        __syncwarp();
#ifdef MOE1T_SIGB
        if (lane == 0) st_rel_cta(scal + 40 + 2 * warp + (qb & 1), qb + 1);
        if (false)
#endif
        if (lane == 0) mbar_arrive(BAR(27 + (qb & 1)));
#ifdef MOE1T_TRACE
        if (warp == 0 && lane == 0 && qb < 4) TRT(4 + qb);
#endif
      }
      const int s = dry ? 0 : it % NS;
      const bool lastst = T2 && it == nt - 1;
#ifdef MOE1T_PIPE2
      if (nq) asm volatile("" ::: "memory");  // (this thread waited on the stage's barrier in the previous stage's tail)
      else
#endif
#ifdef MOE1T_SIGW
      if (!dry) {
        const u32 fa = smem_addr((const void*)(scal + 32 + s));
        u32 v;
        do { asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(v) : "r"(fa) : "memory"); } while (v != (u32)(it + 1));
      }
      if (false)
#endif
      if (!dry) mbar_wait(lastst ? BAR(29) : BAR(s), lastst ? 0 : (it / NS) & 1);
      TRS2(0);
      float c0[4] = {0.f, 0.f, 0.f, 0.f}, c1[4] = {0.f, 0.f, 0.f, 0.f};
#ifndef MOE1T_NOCOMP
      const unsigned char* sb = stages + s * STAGE;
#if defined(MOE1T_PIPE2)
      {
        static_assert(!S6 || true, "");
        const u32 wsa = smem_addr(sb + warp * 4096 + lane * 16), ssa = smem_addr(sb + WB + warp * 32 * SLN + lane * SLN);
        if (!nq) { nq0 = lds128v(wsa); nq1 = lds128v(wsa + 512); nsv = lds128v(ssa); }  // (stage 0, the dry pass)
        const int itn = it + 1;
        auto pnxt = [&]() {
          nq = false;
          if (!dry && itn < nt) {
            const int sn = itn % NS;
            asm volatile("{ .reg .pred p; LAB_W%=: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1; @!p bra LAB_W%=; }"
                         :: "r"(BAR(sn)), "r"((u32)((itn / NS) & 1)));
            const u32 nb = smem_addr(stages + sn * STAGE);
            nq0 = lds128v(nb + warp * 4096 + lane * 16); nq1 = lds128v(nb + warp * 4096 + lane * 16 + 512);
            nsv = lds128v(nb + WB + warp * 32 * SLN + lane * SLN);
            nq = true;
          }
        };
        stage_two_q<MOE1T_PIPE, MOE1T_PIPE2>(c0, c1, sb + warp * 4096 + lane * 16, nq0, nq1, nsv, xb, pepi, pnxt);
        (void)ssa;
      }
      pnd = false;
      if (false)
#elif defined(MOE1T_PIPE)
      stage_two_p<S6, MOE1T_PIPE>(c0, c1, sb + warp * 4096 + lane * 16, sb + WB + warp * 32 * SLN + lane * SLN, xb, pepi);
      pnd = false;
      if (false)
#endif
#ifdef MOE1T_BCPS
      float y0 = 0.f, y1 = 0.f;  // (MOE1T_BCPS: this lane's own blocks, rows g / g + 8)
      const bool bcs = BCM == 1 || (BCM == 2 && it >= na);
#endif
      if constexpr (T2)
        stage_two<S6, true>(c0, c1, sb + SB + warp * 2048 + lane * 16, sb + warp * 32 * SLN + lane * SLN, xb, dry ? BAR(29) : BAR(s), dry ? 1 : (it / NS) & 1);
      else if constexpr (BCM == 0)
        stage_two<S6, false>(c0, c1, sb + warp * 4096 + lane * 16, sb + WB + warp * 32 * SLN + lane * SLN, xb);
#ifdef MOE1T_BCPS
      else {
        // (BCM 2: phase A on today's stage; the dry warm-up iteration runs both bodies)
        if (BCM == 2 && (!bcs || dry)) stage_two<S6, false>(c0, c1, sb + warp * 4096 + lane * 16, sb + WB + warp * 32 * SLN + lane * SLN, xb);
        if (bcs || dry) stage_bcps1t(y0, y1, sb + warp * 4096 + lane * 16, sb + WB + warp * 32 * SLN + lane * SLN, xb);
      }
#endif
#endif
      __syncwarp();
      if (dry) {
#ifdef MOE1T_BCPS
        if constexpr (BCM != 0) {
          if ((c0[0] == 1.2345e-37f && c1[2] == 1.2345e-37f) || y0 == 1.2345e-37f) part[warp] = c0[1] + y1;
        } else
#endif
        if (c0[0] == 1.2345e-37f && c1[2] == 1.2345e-37f) part[warp] = c0[1];  // (keeps the dry stage's math)
        continue;
      }
      if (!REL1 && lane == 0) mbar_arrive(BAR(8 + s));
      TRS2(1);
      const int sl = REL1 ? s : it & 3;
      if (!REL1) mbar_wait(BAR(21 + sl), ((it >> 2) & 1) ^ 1);
#ifdef MOE1T_PIPE
      // (MOE1T_PIPE: this stage's partials go out inside the next stage's body; the CTA's last stage's right after the loop)
#ifdef MOE1T_COLS
      {
        const int qx = (it - na) >> 1;
        const int cn = it < na ? 0 : (qx < 7 ? qx + 1 : 0);
        const bool od = cn & 1;
        pa0 = od ? c0[1] : c0[0]; pa1 = od ? c1[1] : c1[0]; pb0 = od ? c0[3] : c0[2]; pb1 = od ? c1[3] : c1[2];
        ptig = (u32)(cn >> 1);
      }
#else
      pa0 = c0[0]; pa1 = c1[0]; pb0 = c0[2]; pb1 = c1[2];
#endif
      pnd = true;
      paddr = smem_addr(part + (sl * 8 + warp) * 16 + g); pbar = 4 + sl;
      continue;
#endif
#ifdef MOE1T_COLS
      {
        const int qx = (it - na) >> 1;
        const int cn = it < na ? 0 : (qx < 7 ? qx + 1 : 0);  // (MOE1T_COLS: this stage's B column)
        if (tig == (cn >> 1)) {
          float* pp = part + (sl * 8 + warp) * 16;
          pp[g] = (cn & 1) ? c0[1] + c1[1] : c0[0] + c1[0];
          pp[g + 8] = (cn & 1) ? c0[3] + c1[3] : c0[2] + c1[2];
        }
      }
#else
#ifdef MOE1T_BCPS
      if (BCM && bcs) {
        // (MOE1T_BCPS: the quad's 4 lanes hold disjoint blocks. Lane t even keeps row g and sends row g + 8, odd the
        // reverse; after xor 1 and xor 2 lane t holds the full row g + 8 (t & 1))
        const bool od = tig & 1;
        float sr = (od ? y1 : y0) + __shfl_xor_sync(0xFFFFFFFFu, od ? y0 : y1, 1);
        sr += __shfl_xor_sync(0xFFFFFFFFu, sr, 2);
        if (tig < 2) part[(sl * 8 + warp) * 16 + g + 8 * tig] = sr;
      } else
#endif
      if (tig == 0) {
        float* pp = part + (sl * 8 + warp) * 16;
        pp[g] = c0[0] + c1[0];
        pp[g + 8] = c0[2] + c1[2];
      }
#endif
      __syncwarp();
#ifdef MOE_WPN_1TNB
      if constexpr (REL1) asm volatile("bar.arrive %0, 288;" :: "r"(4 + sl) : "memory");
      else
#endif
      if (lane == 0) mbar_arrive(BAR(17 + sl));
    }
#ifdef MOE1T_PIPE
    __syncwarp();
    pepi();  // (the last stage's partials)
#endif
#ifdef MOE1T_TRACE
    if (warp == 0 && lane == 0) TRT(22);
    if (lane == 0) TRE(warp);
#endif
    return;
  }
  if (warp == 10 || (MOE1T_FW == 2 && warp == 11)) {
    MOE1T_ELIST();
    // ------------------------------ intermediate fetcher(s) ------------------------------
    SSM1(5)
    // (MOE1T_F2: warp 10 takes the words m 0..15 of every lane, warp 11 m 16..31)
    constexpr int NWL = 32 / MOE1T_FW;
    const int mb = (warp - 10) * NWL;
    const bool tw = warp == 10;  // (the warp that stamps the trace)
    asm volatile("bar.sync 2, %0;" :: "n"(32 + 32 * MOE1T_FW) : "memory");
    const u32 ep = (u32)scal[0];
    int rounds = 0;
    for (int q = 0; q < ne; ++q) {
#ifdef MOE1T_XTRS
      u32 xt_go = 0, xt_cnt = 0, xt_f = 0, xt_l = 0, xt_rel = 0;
      int xt_r = 0;
#endif
#if defined(MOE1T_XHC) || defined(MOE1T_XRA)
      int* const hcq = reinterpret_cast<int*>(P.ss + 1536) + (((ep & 1u) ^ 1u) * 8 + q) * 32;  // (WP-B1X: this call's count / max of expert q)
#endif
#if defined(MOE1T_XRA) && MOE1T_XRA == 2
      // (MOE1T_XRA 2: CTA-scope acquire of warp 9's st.release.cta, then warp 10 lane 0's red.release.gpu publishes this
      // CTA's items (cumulative: warp 9's item stores and max red precede it in causality order))
      while (x_ld_acq_cta(scal + 2) <= q) __nanosleep(64);
      if (warp == 10 && lane == 0) { x_red_rel_add_s32(hcq, 1); XT_REL() }
      if (false)
#endif
      while (scal[2] <= q) __nanosleep(64);  // this CTA's own items of the expert are out
#ifdef MOE1T_FLATE
      if (q < ne - 1) while (scal[3] < 4 * (q + 1) + MOE1T_FLATE) __nanosleep(64);  // (that many items into the next expert)
#endif
#ifdef MOE1T_F0DLY
      if (q == 0 && ne > 1) {  // (MOE1T_F0DLY: the first expert's first poll later, past the CTAs' A(0) store spread)
        const u32 t0 = gtimer();
        while ((int)(gtimer() - t0) < MOE1T_F0DLY) __nanosleep(64);
      }
#endif
#if defined(MOE1T_FDLY) && !defined(MOE1T_XHC) && !defined(MOE1T_XRA) && !defined(MOE1T_XNOX) && !defined(MOE1T_XNODEP) && !defined(MOE1T_XNOLD) && !defined(MOE1T_XNOPR)
      if (q == ne - 1) {  // (MOE1T_FDLY: the last expert's first poll that many ns later, so one round sees every CTA)
        const u32 t0 = gtimer();
        while ((int)(gtimer() - t0) < MOE1T_FDLY) __nanosleep(64);
      }
#endif
#ifdef MOE1T_TRACE
      if (tw && lane == 0 && q < 4) TRT(8 + q);
#endif
#ifdef MOE1T_SIGB
      if (q >= 2) {  // (MOE1T_SIGB: every consumer warp has loaded expert q - 2 from this buffer)
        bool ok = false;
        while (!ok) {
          ok = true;
#pragma unroll
          for (int w = 0; w < 8; ++w) ok = ok && ld_acq_cta(scal + 40 + 2 * w + (q & 1)) >= q - 1;
          if (!ok) __nanosleep(64);
        }
      }
      if (false)
#endif
      HWAIT(BAR(27 + (q & 1)), ((q >> 1) & 1) ^ 1);  // the buffer's previous expert is loaded by every consumer
      const unsigned long long* src = P.ib + (size_t)q * 2048;
      unsigned char* dst = ibuf + (q & 1) * 8192;
      u32 pend = NWL == 32 ? 0xFFFFFFFFu : (1u << NWL) - 1u;  // bit m: bytes 512 (mb + m) + 16 lane of the expert's 16 KB
#ifdef MOE1T_XTRS
      xt_go = gtimer();
#endif
#ifdef MOE1T_XHC
      {  // (MOE1T_XHC: warp 10 waits until all 128 CTAs have counted this expert's items (relaxed reds issued after their
         // stores); the epoch-checked rounds below then usually need one round. The count is only a hint.)
        if (warp == 10) { while (x_ld_rlx_s32(hcq) < (int)gridDim.x) {} }
        asm volatile("bar.sync 14, 64;" ::: "memory");
        XT_CNT()
      }
#endif
#if defined(MOE1T_XRA) || defined(MOE1T_XNOX)
      // (the epoch-checked FLEAN rounds below stay compiled and run with pend = 0 (opaque), i.e. zero rounds, so the
      // kernel keeps the base's register budget and consumer stage-loop schedule; they store xhmx0 as the max |h|)
      u32 xhmx0;
      {
#ifdef MOE1T_XRA
        // (MOE1T_XRA: the count reaches 128 only after every CTA's release, each after its items and its max |h| red;
        // warp 10's relaxed polls + fence.acq_rel.gpu are the acquire, bar.sync 14 orders warp 11's loads after it. Then
        // exactly one round of relaxed loads: 8 KB, item 256 (warp - 10) + 32 m + lane, 8 values each.)
        if (warp == 10) { while (x_ld_rlx_s32(hcq) < (int)gridDim.x) {} x_fence_acq_rel_gpu(); }
        asm volatile("bar.sync 14, 64;" ::: "memory");
        XT_CNT()
        XT_RS()
        const unsigned char* gsx = reinterpret_cast<const unsigned char*>(P.ib) + (size_t)q * 16384 + 4096 * (warp - 10) + 16 * lane;
        uint4 vx[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) vx[m] = x_ld_rlx_v4(gsx + 512 * m);
        const u32 hmg = (u32)x_ld_rlx_s32(hcq + 1);
        // item i = 256 (warp - 10) + 32 m + lane -> block i >> 4 = 16 (warp - 10) + 2 m + (lane >> 4), chunk (i & 15) ^ (block & 3)
        unsigned char* const sx0 = dst + 256 * (16 * (warp - 10) + (lane >> 4)) + 16 * ((lane & 15) ^ ((lane >> 4) & 3));
        unsigned char* const sx1 = dst + 256 * (16 * (warp - 10) + (lane >> 4)) + 16 * ((lane & 15) ^ (((lane >> 4) + 2) & 3));
#pragma unroll
        for (int m = 0; m < 8; ++m)
          *reinterpret_cast<uint4*>(((m & 1) ? sx1 : sx0) + 512 * m) = make_uint4(BC_ST(vx[m].x), BC_ST(vx[m].y), BC_ST(vx[m].z), BC_ST(vx[m].w));
        xhmx0 = hmg;  // (FXSS: max |h| of the whole expert, the same word in every CTA)
#else
        // (MOE1T_XNOX, timing bound only: no exchange; ibuf keeps whatever it holds)
        xhmx0 = 0x3F80u;
#endif
        asm volatile("mov.b32 %0, 0;" : "=r"(pend));
      }
#endif
#if defined(MOE1T_XNODEP) || defined(MOE1T_XNOPR)
      u32 xnd;  // (MOE1T_XNODEP: an opaque true, so the tag compares stay compiled as in the base)
      asm volatile("mov.b32 %0, 1;" : "=r"(xnd));
#endif
#ifdef MOE1T_FLEAN
      {
        const unsigned char* lb = reinterpret_cast<const unsigned char*>(src) + 512 * mb + 16 * lane;  // (load m at + 512 m)
#ifdef MOE1T_XN
        unsigned char* sb0 = dst + 256 * mb + 8 * lane;  // (natural order: word m at + 256 m)
#define FLEAN_DST(m) (sb0 + 256 * (m))
#else
        // word m of lane l: item j = 16 (mb + m) + l / 2 at ((m' >> 2) * 4 + (m' & 3)) * 256 + 16 ((l >> 1) ^ (m' & 3)) + 8 (l & 1),
        // m' = mb + m: per-lane bases for the four values of m' & 3 (mb is a multiple of 16)
        unsigned char* sbk[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) sbk[k] = dst + 256 * mb + 16 * ((lane >> 1) ^ k) + 8 * (lane & 1);
#define FLEAN_DST(m) (sbk[(m) & 3] + 256 * (m))
#endif
#ifdef MOE1T_FXSS
#if defined(MOE1T_XRA) || defined(MOE1T_XNOX)
        u32 hmx = xhmx0;  // (WP-B1X: the max from the arrival word / the bound's constant)
#elif defined(MOE1T_XNOLD)
        u32 hmx = 0x3F80u;  // (MOE1T_XNOLD diagnostic: a fixed max)
#else
        u32 hmx = 0;  // (MOE1T_FXSS: max |h| of this lane's words, per bf16 half)
#endif
#endif
#ifdef MOE1T_XLEAN
        uint4 v[NWL];  // (MOE1T_XLEAN: kept across rounds; a word is not reloaded once fresh)
#endif
        while (__any_sync(0xFFFFFFFFu, pend != 0)) {
          XT_RS()
#ifndef MOE1T_XLEAN
          uint4 v[NWL];
#endif
#ifdef MOE1T_XNOPR
#pragma unroll
          for (int m = 0; m < NWL; ++m) if ((pend >> m) & 1u) v[m] = *reinterpret_cast<const uint4*>(xres + ((512 * (mb + m) + 16 * lane) & 8191));  // (XNOPR diagnostic: shared-memory data)
#else
#pragma unroll
          for (int m = 0; m < NWL; ++m) if ((pend >> m) & 1u) v[m] = ld_relaxed_2x64(reinterpret_cast<const unsigned long long*>(lb + 512 * m));
#endif
#ifdef MOE1T_XNOLD
          {  // (MOE1T_XNOLD diagnostic: the round's loads folded into one register; no checks, no stores, one round)
            u32 acc = 0;
#pragma unroll
            for (int m = 0; m < NWL; ++m) acc ^= v[m].x ^ v[m].y ^ v[m].z ^ v[m].w;
            if (acc == 0x9E3779B9u) hmx ^= 1u;
            asm volatile("mov.b32 %0, 0;" : "=r"(pend));  // (the checks below stay compiled, run with nothing pending)
          }
#endif
#if defined(MOE1T_XLEAN) && MOE1T_XLEAN + 0 == 2
#pragma unroll
          for (int mr = 0; mr < NWL; ++mr) {  // (MOE1T_XLEAN=2: the base's round without the per-word max)
            const int m = NWL - 1 - mr;
            if (((pend >> m) & 1u) && v[m].y == ep && v[m].w == ep) {
              pend &= ~(1u << m);
              *reinterpret_cast<uint2*>(FLEAN_DST(m)) = make_uint2(BC_ST(v[m].x), BC_ST(v[m].z));
            }
          }
          ++rounds;
        }
        {  // every word is fresh: FXSS's max |h| = max(|max h|, |min h|) once
          u32 xmx = 0xFF80FF80u, xmn = 0x7F807F80u;
#pragma unroll
          for (int m = 0; m < NWL; ++m) { xmx = x_bfmax3(xmx, v[m].x, v[m].z); xmn = x_bfmin3(xmn, v[m].x, v[m].z); }
          const u32 a = xmx & 0x7FFF7FFFu, b = xmn & 0x7FFF7FFFu;
          hmx = max(max(a & 0xFFFFu, a >> 16), max(b & 0xFFFFu, b >> 16));
        }
#elif defined(MOE1T_XLEAN)
#pragma unroll
          for (int mr = 0; mr < NWL; ++mr) {  // (MOE1T_XLEAN: both 8-byte words carry this call's epoch: the test above)
            const int m = NWL - 1 - mr;
            if (((v[m].y ^ ep) | (v[m].w ^ ep)) == 0u) pend &= ~(1u << m);
          }
          ++rounds;
        }
        {  // every word is fresh: its value (from the round that found it fresh) to ibuf, FXSS's max |h| = max(|max h|, |min h|)
          u32 xmx = 0xFF80FF80u, xmn = 0x7F807F80u;
#pragma unroll
          for (int m = 0; m < NWL; ++m) {
            *reinterpret_cast<uint2*>(FLEAN_DST(m)) = make_uint2(BC_ST(v[m].x), BC_ST(v[m].z));
            xmx = x_bfmax3(xmx, v[m].x, v[m].z);
            xmn = x_bfmin3(xmn, v[m].x, v[m].z);
          }
          const u32 a = xmx & 0x7FFF7FFFu, b = xmn & 0x7FFF7FFFu;
          hmx = max(max(a & 0xFFFFu, a >> 16), max(b & 0xFFFFu, b >> 16));
        }
#else
#pragma unroll
          for (int mr = 0; mr < NWL; ++mr) {
            const int m = NWL - 1 - mr;
#if defined(MOE1T_XNODEP) || defined(MOE1T_XNOPR)
            if (((pend >> m) & 1u) && ((v[m].y == ep && v[m].w == ep) || xnd)) {  // (MOE1T_XNODEP, timing bound only: one round, words taken fresh or not)
#else
            if (((pend >> m) & 1u) && v[m].y == ep && v[m].w == ep) {
#endif
              pend &= ~(1u << m);
              *reinterpret_cast<uint2*>(FLEAN_DST(m)) = make_uint2(BC_ST(v[m].x), BC_ST(v[m].z));  // (BCPS: x * 2^48)
#ifdef MOE1T_FXSS
              hmx = bf2maxabs(hmx, v[m].x, v[m].z);
#endif
            }
          }
          ++rounds;
        }
#endif
#undef FLEAN_DST
#ifdef MOE1T_FXSS
        {  // the warp's max |h| (exact: a max has no rounding, so every CTA gets the same value)
          const u32 wm = __reduce_max_sync(0xFFFFFFFFu, max(hmx & 0xFFFFu, hmx >> 16));
          if (lane == 0) hmxs[2 * q + (warp - 10)] = wm;
        }
#endif
      }
      if (false)
#endif
      while (__any_sync(0xFFFFFFFFu, pend != 0)) {
        uint4 v[NWL];
#pragma unroll
        for (int m = 0; m < NWL; ++m) if ((pend >> m) & 1u) v[m] = ld_relaxed_2x64(src + 64 * (mb + m) + 2 * lane);
#pragma unroll
        for (int mr = 0; mr < NWL; ++mr) {
#ifdef MOE1T_FREV
          const int m = NWL - 1 - mr;
#else
          const int m = mr;
#endif
#ifdef MOE1T_NODEP  // (timing only: the intermediate words are taken as they are, fresh or not)
          if ((pend >> m) & 1u) {
#else
          if (((pend >> m) & 1u) && v[m].y == ep && v[m].w == ep) {
#endif
            pend &= ~(1u << m);
#ifdef MOE1T_XN
            *reinterpret_cast<uint2*>(dst + 256 * (mb + m) + 8 * lane) = make_uint2(v[m].x, v[m].z);  // (XN: natural order)
#else
            const int j = 16 * (mb + m) + (lane >> 1), h = lane & 1;
            const int w = j >> 6, tg = (j >> 4) & 3, mm = j & 15;
            *reinterpret_cast<uint2*>(dst + ((w * 4 + tg) * 16 + (mm ^ tg)) * 16 + 8 * h) = make_uint2(BC_ST(v[m].x), BC_ST(v[m].z));
#endif
          }
        }
        ++rounds;
      }
      __syncwarp();
#ifdef MOE1T_SIGB
      if (lane == 0) st_rel_cta(scal + 36 + 2 * (warp - 10) + (q & 1), q + 1);
      if (false)
#endif
      if (lane == 0) mbar_arrive(BAR(25 + (q & 1)));
#ifdef MOE1T_XTRS
      if (lane == 0 && q < 4) {  // (go, count seen, first round, last round, done, rounds, release)
        int* xs = P.trc + 4096 + blockIdx.x * 128 + (warp - 10) * 32 + q * 8;
        xs[0] = (int)xt_go; xs[1] = (int)xt_cnt; xs[2] = (int)xt_f; xs[3] = (int)xt_l; xs[4] = (int)gtimer(); xs[5] = xt_r; xs[6] = (int)xt_rel;
      }
#endif
#ifdef MOE1T_TRACE
      if (tw && lane == 0 && q < 4) TRT(12 + q);
      if (!tw && lane == 0 && q < 4) TRT(27 + q);  // (MOE1T_F2: warp 11's fetch done)
#endif
    }
#ifdef MOE1T_TRACE
    if (tw && lane == 0) TRTV(26, rounds);
#endif
    return;
  }
#ifdef MOE1T_SIGW
  if (warp == 12) {  // (MOE1T_SIGW: the consumers' data-ready signal)
    MOE1T_ELIST();
    if (lane == 0) {
      const int ntt = 6 * ne;
      for (int it = 0; it < ntt; ++it) {
        const int s = it % NS;
        mbar_sleep_h<1000000>(BAR(s), (it / NS) & 1);
        asm volatile("st.release.cta.shared.u32 [%0], %1;" :: "r"(smem_addr((const void*)(scal + 32 + s))), "r"(it + 1) : "memory");
      }
    }
    return;
  }
#endif
#ifdef MOE1T_TOBS
  if (warp == 12) {  // (MOE1T_TOBS: when each stage's bytes have landed; never arrives on anything)
    MOE1T_ELIST();
    if (lane == 0) {
      const int ntt = 6 * ne;
      for (int it = 0; it < ntt && it < 32; ++it) {
        const int s = it % NS;
        const u32 t0 = gtimer();
        bool ok = false;
        while (!ok && (int)(gtimer() - t0) < 100000) ok = mbar_try_s(BAR(s), (it / NS) & 1);
        P.trc[24576 + blockIdx.x * 32 + it] = ok ? (int)gtimer() : 0;
      }
    }
    return;
  }
#endif
  if (warp == 9) {
    MOE1T_ELIST();
    // ------------------------------ epilogues and the combine ------------------------------
    SSM1(4)
#ifdef MOE1T_TOUCH
    // (MOE1T_TOUCH: this CTA's own lines of the tagged buffers written at entry (zero = stale tag): after the judge's
    // L2 flush a poll of a line nobody has written yet misses to DRAM behind the weight stream; written lines are
    // L2-resident, so the readers' polls hit. Same lanes and addresses as the real stores, so they stay ordered.)
    if (lane < 8 && !(lane & 1))
      for (int q = 0; q < ne; ++q)
#pragma unroll
        for (int k = 0; k < 4; ++k) st_relaxed_u64(P.ib + ((size_t)(q * 512 + 4 * blk + k) * 4 + (lane >> 1)), 0ull);
#ifdef MOE1T_TAGSS
    if (lane == 0)
      for (int q = 0; q < ne; ++q) st_relaxed_u64(reinterpret_cast<unsigned long long*>(P.ss) + q * 128 + blk, 0ull);
#endif
#endif
#ifdef MOE1T_OWARM
    P.out[32 * blk + lane] = 0;  // (MOE1T_OWARM: the final store below overwrites it, same thread)
#endif
    int c = 0;
#ifdef MOE1T_TAGSS
    // (MOE1T_TAGSS: ctr[0] is the call index, written by CTA 0 once it has seen every CTA's sums of this call)
    if (lane == 0) c = ld_relaxed_s32(P.ctr);
#else
#ifdef MOES_1DV
    if (lane == 0) c = (int)((unsigned)ld_relaxed_s32(P.ctr) / gridDim.x);
#else
    if (lane == 0) c = ld_relaxed_s32(P.ctr) / (int)gridDim.x;
#endif
#if defined(MOE1T_CTRE) && defined(MOE1T_FXSS)
    if (lane == 0) red_add_s32(P.ctr, 1);  // (MOE1T_CTRE: after this thread's read of the same word)
#endif
#endif
    c = __shfl_sync(0xFFFFFFFFu, c, 0);
    const u32 ep = (u32)(c + 1);
    if (lane == 0) scal[0] = (int)ep;
    __syncwarp();
    asm volatile("bar.sync 2, %0;" :: "n"(32 + 32 * MOE1T_FW) : "memory");
    TRT(2);
    const int par = c & 1;
#ifdef MOE1T_FXSS
    // (MOE1T_FXSS: [2 parities][8 experts] words {count:8 | fixed-point sum of squares:56} at float offset 512 of ss,
    // G_e = sum_r (1 + w_r)^2 |W2_e[r]|^2 at float offset 1024 + e)
    unsigned long long* fxw = reinterpret_cast<unsigned long long*>(P.ss + 512);
    if (blk == 0 && lane < 8) fxw[(par ^ 1) * 8 + lane] = 0ull;
#if defined(MOE1T_XHC) || defined(MOE1T_XRA)
    if (blk == 0 && lane < 8) reinterpret_cast<unsigned long long*>(P.ss + 1536)[((par ^ 1) * 8 + lane) * 16] = 0ull;  // (WP-B1X: the next call's count / max words)
#endif
    float gG = 0.f, fsc = 0.f;
#elif !defined(MOE1T_TAGSS)
    if (blk == 0 && lane < 8) P.ss[(par ^ 1) * 8 + lane] = 0.f;
#endif  // the next call's sums (this one's were zeroed by the last)
    float gA = 0.f, gB = 0.f, twq = 0.f;
    if (lane < ne) {
      const int e = (int)((elist >> (5 * lane)) & 31);
#ifdef MOE1T_BCPS
      gA = P.gs13[e] * DQFA; gB = P.gs2[e] * DQFB;
#else
      gA = P.gs13[e] * DQF; gB = P.gs2[e] * DQF;
#endif
      twq = P.topk_w[(slist >> (3 * lane)) & 7];
#ifdef MOE1T_FXSS
      gG = P.ss[1024 + e];
#endif
    }
    const float nwv = P.nw1[32 * blk + lane];
    int it = 0;
#ifdef MOE1T_XRA
    u32 xhm = 0;  // (MOE1T_XRA: this lane's max |h| bits over the expert's items)
#endif
    for (int q = 0; q < ne; ++q) {
      const float gs1 = __shfl_sync(0xFFFFFFFFu, gA, q);
#ifdef MOES_1SU
#pragma unroll 1
#endif
      for (int k = 0; k < 4; ++k, ++it) {
        const int sl = REL1 ? it % NS : it & 3;
#ifdef MOE_WPN_1TNB
        if constexpr (REL1) asm volatile("bar.sync %0, 288;" :: "r"(4 + sl) : "memory");
        else
#endif
        HWAIT(BAR(17 + sl), REL1 ? (it / NS) & 1 : (it >> 2) & 1);
        float v = 0.f;
        if (lane < 16) {
#pragma unroll
          for (int w = 0; w < 8; ++w) v += part[(sl * 8 + w) * 16 + lane];
        }
        __syncwarp();
#ifdef MOE_WPN_1TNB
        if constexpr (REL1) asm volatile("bar.arrive %0, 64;" :: "r"(4 + NS + sl) : "memory");
        else
#endif
        if (lane == 0) mbar_arrive(REL1 ? BAR(8 + sl) : BAR(21 + sl));  // (REL1: the ring slot itself)
        v *= gs1;
        const float up = __shfl_down_sync(0xFFFFFFFFu, v, 8);
        const u32 hb = f2bf(__fdividef(v, 1.f + __expf(-v)) * up);
        const u32 hn = __shfl_down_sync(0xFFFFFFFFu, hb, 1);
#ifdef MOE1T_XRA
        {  // (MOE1T_XRA: the item's 8 BF16 values, rows 0..7, as one untagged 16-byte store by lane 0)
          const u32 pr = hb | (hn << 16);
          const u32 p1 = __shfl_sync(0xFFFFFFFFu, pr, 2), p2 = __shfl_sync(0xFFFFFFFFu, pr, 4), p3 = __shfl_sync(0xFFFFFFFFu, pr, 6);
          if (lane == 0) x_st_rlx_v4(reinterpret_cast<unsigned char*>(P.ib) + (size_t)q * 16384 + 16 * (4 * blk + k), pr, p1, p2, p3);
          if (lane < 8) xhm = max(xhm, hb & 0x7FFFu);
        }
        if (false)
#endif
        if (lane < 8 && !(lane & 1))
          st_relaxed_u64(P.ib + ((size_t)(q * 512 + 4 * blk + k) * 4 + (lane >> 1)), ((unsigned long long)ep << 32) | (hb | (hn << 16)));
#ifdef MOE1T_FLATE
        if (lane == 0) scal[3] = 4 * q + k + 1;
#endif
      }
      __syncwarp();
#ifdef MOE1T_XHC
      if (lane == 0) x_red_add_s32(reinterpret_cast<int*>(P.ss + 1536) + (par * 8 + q) * 32, 1);  // (MOE1T_XHC: relaxed, a hint only)
#endif
#ifdef MOE1T_XRA
      {
        const u32 hmw = __reduce_max_sync(0xFFFFFFFFu, xhm);
        xhm = 0;
        int* hcw = reinterpret_cast<int*>(P.ss + 1536) + (par * 8 + q) * 32;
        if (lane == 0) x_red_max_u32(reinterpret_cast<unsigned*>(hcw + 1), hmw);
#if MOE1T_XRA == 1
        if (lane == 0) { x_red_rel_add_s32(hcw, 1); XT_WREL(q) }  // (release: lane 0's 4 item stores and its max red precede it)
      }
#else
      }
      if (lane == 0) x_st_rel_cta(scal + 2, q + 1);  // (MOE1T_XRA 2: released at CTA scope to the fetcher, which releases at gpu scope)
      if (false)
#endif
#endif
      if (lane == 0) scal[2] = q + 1;
#ifdef MOE1T_TRACE
      if (lane == 0 && q < 4) TRT(16 + q);
#endif
    }
#ifdef EC_R4
    const float ecnw0 = __shfl_sync(0xFFFFFFFFu, nwv, lane & 15), ecnw1 = __shfl_sync(0xFFFFFFFFu, nwv, 16 + (lane & 15));
#endif
    for (int q = 0; q < ne; ++q) {
      const float g2 = __shfl_sync(0xFFFFFFFFu, gB, q);
      float ssp = 0.f;
#ifdef MOE1T_FXSS
      // (v1301: the fixed-point scale of expert q from its max |h| (the fetchers stored it before the B(q) fragments
      // were released to the consumers, who arrive on the partial barriers this loop waits on) -- read after the first
      // stage's barrier below, computed here as a lambda-free block to keep it off the end chain)
      float fxs = 0.f;
#endif
#ifdef MOES_1SB
#pragma unroll 1
#endif
      for (int t = 0; t < 2; ++t, ++it) {
        const int sl = REL1 ? it % NS : it & 3;
#ifdef MOE_WPN_1TNB
        if constexpr (REL1) asm volatile("bar.sync %0, 288;" :: "r"(4 + sl) : "memory");
        else
#endif
        HWAIT(BAR(17 + sl), REL1 ? (it / NS) & 1 : (it >> 2) & 1);
        const bool fin = q == ne - 1 && t == 1;
        if (fin && lane == 0) TRE(8);
#ifdef MOE1T_OLATE
        if (fin) P.out[32 * blk + lane] = 0;  // (MOE1T_OLATE: the final store below, same thread, overwrites it)
#endif
#if defined(MOE1T_WARMF) && defined(MOE1T_FXSS)
        if (fin && lane == 0) { const unsigned long long wv = ld_relaxed_u64(fxw + par * 8 + q); asm volatile("" :: "l"(wv)); }
#endif
        float v = 0.f;
        if (lane < 16) {
#pragma unroll
          for (int w = 0; w < 8; ++w) v += part[(sl * 8 + w) * 16 + lane];
        }
        __syncwarp();
#ifdef MOE_WPN_1TNB
        if constexpr (REL1) asm volatile("bar.arrive %0, 64;" :: "r"(4 + NS + sl) : "memory");
        else
#endif
        if (lane == 0) mbar_arrive(REL1 ? BAR(8 + sl) : BAR(21 + sl));  // (REL1: the ring slot itself)
        if (fin && lane == 0) TRE(9);
#ifdef EC_R4
        const float nw = t == 0 ? ecnw0 : ecnw1;  // (EC_R4: precomputed)
#else
        const float nw = __shfl_sync(0xFFFFFFFFu, nwv, 16 * t + (lane & 15));
#endif
        v = v * g2 * nw;
        if (lane < 16) { yv[q * 32 + 16 * t + lane] = v; ssp += v * v; }
        if (fin && lane == 0) TRE(10);
#ifdef MOE1T_FXSS
        if (t == 0) {  // (after B(q)'s first stage barrier: the fetchers' max |h| of expert q is visible)
          const u32 hb = MOE1T_FW == 2 ? max((u32)hmxs[2 * q], (u32)hmxs[2 * q + 1]) : (u32)hmxs[2 * q];
          const float hm = __uint_as_float(hb << 16);
          const float U = 8192.f * __shfl_sync(0xFFFFFFFFu, gG, q) * hm * hm;
          const int ex = (int)((__float_as_uint(U) >> 23) & 0xFFu) - 126;  // U < 2^ex
          const int S = min(max(53 - ex, -120), 120);
          fxs = __uint_as_float((u32)(S + 127) << 23);
          if (lane == q) fsc = __uint_as_float((u32)(127 - S) << 23);
        }
#endif
      }
#ifdef MOE1T_TRACE
      if (lane == 0 && q == ne - 1) TRT(21);
#endif
#ifdef EC_R4
#pragma unroll
      for (int o = 8; o > 0; o >>= 1) ssp += __shfl_xor_sync(0xFFFFFFFFu, ssp, o);  // (EC_R4: lanes 16-31 add zeros)
#else
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ssp += __shfl_xor_sync(0xFFFFFFFFu, ssp, o);
#endif
      if (q == ne - 1 && lane == 0) TRE(11);
#ifdef MOE1T_TAGSS
      // (MOE1T_TAGSS: the CTA's sum of squares of expert q as one 8-byte (sum, epoch) word in slot [q][CTA])
      if (lane == 0) st_relaxed_u64(reinterpret_cast<unsigned long long*>(P.ss) + q * 128 + blk, ((unsigned long long)ep << 32) | __float_as_uint(ssp));
#elif defined(MOE1T_FXSS)
      {
        // U = 2 * 4096 * G * max|h|^2 >= 2 * the expert's whole sum of squares (Cauchy-Schwarz per row), the same in
        // every CTA; S: U * 2^S < 2^53, so the sum of all 128 terms (<= U / 2 up to rounding) stays < 2^53, below the
        // count field at bit 56 (each term is also clamped there, which the bound never reaches)
        unsigned long long fx = __float2ull_rn(ssp * fxs);  // (v1301: fxs = 2^S_q, computed after B(q)'s first stage)
        fx = min(fx, (1ull << 53) - 1ull);
#if defined(MOE1T_XNOX) || defined(MOE1T_XNODEP) || defined(MOE1T_XNOLD) || defined(MOE1T_XNOPR)
        fx = min(fx, (1ull << 49) - 1ull);  // (timing bounds: garbage intermediates must not reach the count field)
#endif
        if (lane == 0) red_add_u64(fxw + par * 8 + q, (1ull << 56) + fx);
        if (q == ne - 1 && lane == 0) TRE(12);
      }
#else
      if (lane == 0) red_add_f32(P.ss + par * 8 + q, ssp);
      if (q == ne - 1 && lane == 0) TRE(12);
#endif
    }
    float s8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#ifdef MOE1T_TAGSS
    if (lane == 0) TRT(23);
    {
      // every CTA's word of every expert, lane l the CTAs l + 32 k; stale ones re-read until all carry this epoch
      const unsigned long long* sb2 = reinterpret_cast<const unsigned long long*>(P.ss);
      u32 pend = ne >= 8 ? 0xFFFFFFFFu : (1u << (4 * ne)) - 1u;
      float acc8[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
      while (__any_sync(0xFFFFFFFFu, pend != 0)) {
        unsigned long long w[32];
#pragma unroll
        for (int b = 0; b < 32; ++b) if ((pend >> b) & 1u) w[b] = ld_relaxed_u64(sb2 + (b >> 2) * 128 + lane + 32 * (b & 3));
#pragma unroll
        for (int b = 0; b < 32; ++b)
          if (((pend >> b) & 1u) && (u32)(w[b] >> 32) == ep) { acc8[b >> 2] += __uint_as_float((u32)w[b]); pend &= ~(1u << b); }
      }
#pragma unroll
      for (int q = 0; q < 8; ++q) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc8[q] += __shfl_xor_sync(0xFFFFFFFFu, acc8[q], o);
        s8[q] = acc8[q];
      }
    }
    if (lane == 0) {
      TRT(24);
      if (blk == 0) asm volatile("st.relaxed.gpu.global.s32 [%0], %1;" :: "l"(P.ctr), "r"(c + 1) : "memory");  // the next call's index
    }
#elif defined(MOE1T_FXSS)
    // (MOE1T_FXSS: no fence, no counter wait, no reload: lane q polls expert q's word until all 128 terms are in it;
    // the arrival counter only advances the call index (relaxed))
    if (lane == 0) {
      TRT(23);
#ifndef MOE1T_CTRE
      red_add_s32(P.ctr, 1);
#endif
    }
    float sme = 0.f;
#ifdef MOE1T_EPRE
    // (MOE1T_EPRE: experts 0 .. ne - 2 first (lane q polls word q), folded into o; then lane 0 polls the last word)
    float oe = 0.f;
    if (lane < ne - 1) {
      const unsigned long long* wq = fxw + par * 8 + lane;
      unsigned long long w;
      do { w = ld_relaxed_u64(wq); } while ((u32)(w >> 56) < gridDim.x);
      sme = twq * rsqrtf((float)(w & 0x00FFFFFFFFFFFFFFull) * fsc * (1.f / 4096.f) + 1e-8f);
    }
    __syncwarp();
#pragma unroll
    for (int q = 0; q < 7; ++q) {
      const float tq = __shfl_sync(0xFFFFFFFFu, sme, q);
      if (q < ne - 1) oe += tq * yv[q * 32 + lane];
    }
    const float yl = yv[(ne - 1) * 32 + lane];
    const float twl = __shfl_sync(0xFFFFFFFFu, twq, ne - 1), fsl = __shfl_sync(0xFFFFFFFFu, fsc, ne - 1);
    float tl = 0.f;
    if (lane == 0) {
      const unsigned long long* wq = fxw + par * 8 + ne - 1;
      unsigned long long w;
      do { w = ld_relaxed_u64(wq); } while ((u32)(w >> 56) < gridDim.x);
      tl = twl * rsqrtf((float)(w & 0x00FFFFFFFFFFFFFFull) * fsl * (1.f / 4096.f) + 1e-8f);
    }
    __syncwarp();
    if (lane == 0) { TRT(24); TRE(13); }
    oe += __shfl_sync(0xFFFFFFFFu, tl, 0) * yl;
    P.out[32 * blk + lane] = f2bf(oe);
    if (lane == 0) TRE(14);
    if (lane == 0) TRT(25);
    if (true) return;
#else
#ifdef MOE1T_MPOLL
    if (lane < ne - 1) {
      const unsigned long long* wq = fxw + par * 8 + lane;
      unsigned long long w;
      do { w = ld_relaxed_u64(wq); } while ((u32)(w >> 56) < gridDim.x);
      sme = (float)(w & 0x00FFFFFFFFFFFFFFull) * fsc;
    } else if (lane == ne - 1) {  // (MOE1T_MPOLL: two staggered polls of the last word in flight)
      const unsigned long long* wq = fxw + par * 8 + lane;
      unsigned long long wa = ld_relaxed_u64(wq), wb;
      { const u32 t0 = gtimer(); while ((int)(gtimer() - t0) < MOE1T_MPOLL) {} }
      wb = ld_relaxed_u64(wq);
      unsigned long long w;
      while (true) {
        if ((u32)(wa >> 56) >= gridDim.x) { w = wa; break; }
        wa = ld_relaxed_u64(wq);
        if ((u32)(wb >> 56) >= gridDim.x) { w = wb; break; }
        wb = ld_relaxed_u64(wq);
      }
      sme = (float)(w & 0x00FFFFFFFFFFFFFFull) * fsc;
    }
#else
#ifdef EC_OF
    __syncwarp();  // (EC_OF: rows 16-31 of the last expert were stored by lanes 0-15)
    float ecy[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) ecy[q] = yv[q * 32 + lane];
    float ecf = 0.f;
#endif
#ifdef EC_UP1
    unsigned long long ecw;
    {  // (EC_UP1: warp-uniform poll: every lane loads (lanes >= ne word 0), exit by vote)
      const unsigned long long* wq = fxw + par * 8 + (lane < ne ? lane : 0);
      do { ecw = ld_relaxed_u64(wq); } while (!__all_sync(0xFFFFFFFFu, lane >= ne || (u32)(ecw >> 56) >= gridDim.x));
    }
#endif
    if (lane < ne) {
#ifdef EC_UP1
      const unsigned long long w = ecw;
#else
      const unsigned long long* wq = fxw + par * 8 + lane;
      unsigned long long w;
      do { w = ld_relaxed_u64(wq); } while ((u32)(w >> 56) < gridDim.x);
#endif
      sme = (float)(w & 0x00FFFFFFFFFFFFFFull) * fsc;
#ifdef EC_OF
      {  // (EC_OF: this lane's expert factor; the argument is >= 1e-8, so the ftz form equals rsqrtf)
        float r;
        asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(sme * (1.f / 4096.f) + 1e-8f));
        ecf = twq * r;
      }
#endif
    }
#endif
    __syncwarp();
    if (lane == 0) { TRT(24); TRE(13); }
#endif
#else
    if (lane == 0) {
      TRT(23);
      red_release_add(P.ctr, 1);
      const int want = (c + 1) * (int)gridDim.x;
      while (ld_acquire(P.ctr) < want) {}
      TRT(24); TRE(13);
    }
    if (lane == 0) {
#pragma unroll
      for (int q = 0; q < 8; ++q) s8[q] = ld_relaxed_f32(P.ss + par * 8 + q);
    }
#endif
    __syncwarp();
    float o = 0.f;
#if defined(EC_OF) && defined(MOE1T_FXSS) && !defined(MOE1T_MPOLL) && !defined(MOE1T_EPRE)
    {
      float fv[8];
#pragma unroll
      for (int q = 0; q < 8; ++q) fv[q] = __shfl_sync(0xFFFFFFFFu, ecf, q);
#pragma unroll
      for (int q = 0; q < 8; ++q) o = q < ne ? fmaf(fv[q], ecy[q], o) : o;  // (same FMUL / FFMA order as below)
    }
    if (false)
#endif
#pragma unroll
    for (int q = 0; q < 8; ++q) {
#ifdef MOE1T_FXSS
      const float sq = __shfl_sync(0xFFFFFFFFu, sme, q);
#else
      const float sq = __shfl_sync(0xFFFFFFFFu, s8[q], 0);
#endif
      const float tw = __shfl_sync(0xFFFFFFFFu, twq, q);
      if (q < ne) o += tw * rsqrtf(sq * (1.f / 4096.f) + 1e-8f) * yv[q * 32 + lane];
    }
    if (lane == 0) TRE(15);
    P.out[32 * blk + lane] = f2bf(o);
    if (lane == 0) TRE(14);
    if (lane == 0) TRT(25);
  }
#ifdef MOE1T_PLAST
  if (warp == 8) {
    MOE1T_ELIST();
#if defined(MOE1T_EDISP1) && !defined(MOE1T_EDISP1X)
    MOE1T_ELIST1();
#endif
    // ------------------------------ producer: one bulk copy per stage ------------------------------
#ifdef MOE_WPN_1TNB
    if constexpr (REL1) {  // (MOE_WPN_1TNB: warp-wide loop, named-barrier slot waits, one elected lane issues)
      const u64 pol = policy_evict_first();
      if (elect_one()) {
        mbar_arrive_tx(BAR(16), 8192);
        bulk_g2s(smem_addr(xres), P.x, 8192, BAR(16), policy_evict_last());
      }
      __syncwarp();
      int it = 0;
#ifdef MOES_1PH
#pragma unroll 1
#endif
      for (int ph = 0; ph < 2; ++ph)
        for (int q = 0; q < ne; ++q) {
          const int e = (int)((elist >> (5 * q)) & 31);
#if MOE1T_WBLV == 1
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 512 + 4 * blk) * STAGE;
          constexpr size_t BST = STAGE;  // (MOE1T_WBL: the stride between a CTA's phase-B blocks)
#elif MOE1T_WBLV == 2
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + blk) * STAGE;
          const size_t BST = ph == 0 ? (size_t)STAGE : (size_t)128 * STAGE;
#else
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + 2 * blk) * STAGE;
          constexpr size_t BST = STAGE;
#endif
#ifdef MOES_1PU
#pragma unroll 1
#endif
          for (int k = 0; k < (ph == 0 ? 4 : 2); ++k, ++it) {
            const int s = it % NS;
            if (it >= NS) asm volatile("bar.sync %0, 64;" :: "r"(4 + NS + s) : "memory");
#ifdef MOE1T_S0DLY
            if (it == 1) {  // (MOE1T_S0DLY: stage 0 ahead of the rest of the initial burst)
              const u32 t0 = gtimer();
              while ((int)(gtimer() - t0) < MOE1T_S0DLY) __nanosleep(32);
            }
#endif
            if (elect_one()) {
              if (T2 && it == 6 * ne - 1) {
                mbar_arrive_tx(BAR(29), SB + 16384);
                bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * STAGE, SB + 16384, BAR(29), pol);
                mbar_arrive_tx(BAR(s), 16384);
                bulk_g2s(smem_addr(stages + s * STAGE + SB + 16384), src + (size_t)k * STAGE + SB + 16384, 16384, BAR(s), pol);
              } else {
                mbar_arrive_tx(BAR(s), STAGE);
                bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * BST, STAGE, BAR(s), pol);
              }
#ifdef MOE1T_TRACE
              if (it < 32) P.trc[20480 + blockIdx.x * 32 + it] = (int)gtimer();  // (v1301: copy issued)
#endif
#ifdef MOE1T_DRYF2
              if (it == NS - 1) scal[6] = 1;  // (MOE1T_DRYF2: after the initial burst's copies)
#endif
            }
            __syncwarp();
          }
        }
      if (lane == 0) TRT(3);
      return;
    }
#endif
    if (lane == 0) {
      const u64 pol = policy_evict_first();
      mbar_arrive_tx(BAR(16), 8192);
      bulk_g2s(smem_addr(xres), P.x, 8192, BAR(16), policy_evict_last());
      int it = 0;
#ifdef MOES_1PH
#pragma unroll 1
#endif
      for (int ph = 0; ph < 2; ++ph)
        for (int q = 0; q < ne; ++q) {
          const int e = (int)((elist >> (5 * q)) & 31);
#if MOE1T_WBLV == 1
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 512 + 4 * blk) * STAGE;
          constexpr size_t BST = STAGE;  // (MOE1T_WBL: the stride between a CTA's phase-B blocks)
#elif MOE1T_WBLV == 2
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + blk) * STAGE;
          const size_t BST = ph == 0 ? (size_t)STAGE : (size_t)128 * STAGE;
#else
          const unsigned char* src = ph == 0 ? P.wa + ((size_t)e * 512 + 4 * blk) * STAGE : P.wb + ((size_t)e * 256 + 2 * blk) * STAGE;
          constexpr size_t BST = STAGE;
#endif
#ifdef MOES_1PU
#pragma unroll 1
#endif
          for (int k = 0; k < (ph == 0 ? 4 : 2); ++k, ++it) {
            const int s = it % NS;
            mbar_sleep(BAR(8 + s), ((it / NS) & 1) ^ 1);
            if (T2 && it == 6 * ne - 1) {  // (the CTA's last stage: scales + k half 0 on barrier 29, k half 1 on the slot's)
              mbar_arrive_tx(BAR(29), SB + 16384);
              bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * STAGE, SB + 16384, BAR(29), pol);
              mbar_arrive_tx(BAR(s), 16384);
              bulk_g2s(smem_addr(stages + s * STAGE + SB + 16384), src + (size_t)k * STAGE + SB + 16384, 16384, BAR(s), pol);
            } else {
              mbar_arrive_tx(BAR(s), STAGE);
              bulk_g2s(smem_addr(stages + s * STAGE), src + (size_t)k * STAGE, STAGE, BAR(s), pol);
            }
          }
        }
      TRT(3);
    }
    return;
  }
#endif
#undef MOE1T_ELIST
#undef BAR
#undef BC_ST
}
#ifdef MOE1T_MAXREG  // (v1300: pin moe1t's register budget, so a switch elsewhere in the kernel leaves the stage loop's allocation alone)
#define MOE1T_LB __maxnreg__(MOE1T_MAXREG)
#else
#define MOE1T_LB __launch_bounds__(MOE1T_THREADS, 1)
#endif
extern "C" __global__ void MOE1T_LB moe1t_3(Params1T p) { moe1t_body<3, false>(p); }
#ifdef SS_R1  // (SS: moe1t_4 only, its own register cap)
extern "C" __global__ void __maxnreg__(SS_R1) moe1t_4(Params1T p) { moe1t_body<4, false>(p); }
#else
extern "C" __global__ void MOE1T_LB moe1t_4(Params1T p) { moe1t_body<4, false>(p); }
#endif
extern "C" __global__ void MOE1T_LB moe1t_5(Params1T p) { moe1t_body<5, false>(p); }
extern "C" __global__ void MOE1T_LB moe1t6_4(Params1T p) { moe1t_body<4, true>(p); }
extern "C" __global__ void MOE1T_LB moe1t6_5(Params1T p) { moe1t_body<5, true>(p); }

#ifdef MOE_WPA_TMP
#define MOE_CLU_8 __cluster_dims__(1, 1, 1)  // (v719: 1-CTA clusters, for the bulk smem -> smem copy)
#else
#define MOE_CLU_8
#endif
#define MOE_CLU_4
#define MOE_CLU_2
#define INST(RW, NT, KS2, NS, MW)                                                                   \
  extern "C" __global__ void __launch_bounds__(384, 1) MOE_CLU_##RW moe_##RW##_##NT##_##KS2##_##NS##_##MW(Params p) { \
    moe_body<RW, NT, KS2, NS, MW>(p);                                                               \
  }
"""


SMEM_PAD = {}  # (ablation) "rw,nt" -> extra dynamic shared memory bytes, unused (a smaller L1 carve-out)
HSPL = False  # mirrors MOE_HSPL (the bs 8-16 config's stages hold two activation blocks)
GRID = {}  # (ablation: CTA count by batch size; default every SM)
XB0 = False  # (ablation: stages sized without activations, with MOE_XB0)
GATHER_MIN = 4  # token groups from which gate/up activations are gathered tile-major (with MOE_GATHER_MIN)
WG4 = True  # wgmma for the 32-token config too (the kernel's MOE_WG4: a lab A/B sets MOE_NO_WG4 with WG4 False)


def _has_wg(rw, nt):
    return rw == 8 and nt >= (4 if WG4 else 8)


S6 = True  # 6-bit block scales (lossless for scales 0x40..0x7F) for the two-k-warp configs (bs 8-16)
S6_KW1 = False  # also the one-k-warp configs without wgmma (bs 32; measured -1.4%)
S6_1 = False  # also the one-token kernel


S6_WG = False  # also the wgmma configs except the 64-token one (its stage blocks hold 8-bit scales), with MOE_S6_WG


def _s6_cfg(rw, nt, mw=0):
    if not S6 or (rw == 2 and nt == 1 and mw == 1):
        return False
    if S6_WG and nt < 8:
        return True
    if "#define MOE_S6X" in CUDA_SRC and rw == 8 and nt >= 4:  # (MOE_S6X: the one-k-warp configs of bs 17-256)
        return True
    return rw == 4 or (S6_KW1 and not _has_wg(rw, nt))


def _stage_bytes(rw, nt, mw=0):
    kw = 8 // rw
    rgs = 2 * rw
    wb, sb = rgs * 2048 * kw, rgs * (192 if _s6_cfg(rw, nt, mw) else 256) * kw
    xb = 8 * nt * (256 * kw * 2 + 16)
    if HSPL and kw == 2 and rw == 4 and nt == 1:
        xb *= 2  # (MOE_HSPL half items: two intermediate blocks per stage)
    if XB0:
        return (wb + sb + 1023) // 1024 * 1024 if _has_wg(rw, nt) else (wb + sb + 127) // 128 * 128
    if _has_wg(rw, nt):  # wgmma tiles: 1 KB aligned stages, room for either activation layout
        return (wb + sb + max(xb, 8 * nt * 512) + 1023) // 1024 * 1024
    return (wb + sb + xb + 127) // 128 * 128


def _wpa_bufb(rw, nt, mw):
    # (v719) mirrors the kernel's MOE_WPA_BUFB (AEPI configs: one k-warp, NT >= MOE_AEPI_NT = 4)
    import re
    if not (not ("#define MOE_NO_WPA" in CUDA_SRC)) or rw != 8 or "#define MOE_NO_AEPI" in CUDA_SRC:
        return 0
    if nt == 4:
        return 16384 if mw == 1 else (15360 if mw == 2 else (13312 if mw <= 4 else 0))
    if nt == 8:
        return 13312 if mw <= 8 else 0
    return 0


def _smem_bytes(rw, nt, ns, mw):
    kw = 8 // rw
    t = 8 * nt
    maxp = mw * 32 * 8
    maxt = 32 + maxp // t
    route = (32 * mw * 8 + maxt * 16 + maxp * 3 + 127) // 128 * 128
    red = 0 if "#define MOE_NO_REDPAD" in CUDA_SRC else (kw - 1) * rw * 1024 * nt
    nw1s = 16384 if "#define MOE_NW1S" in CUDA_SRC and nt == 1 else 0  # (MOE_NW1S: post-norm weights past the ring)
    if "#define MOE_WPS_SEPI" in CUDA_SRC and rw == 4 and nt == 1 and mw == 1 and not "#define MOE_WPS_SEPI_MASK 2" in CUDA_SRC:
        nw1s += 2 * ((2 * 8 * 132 * 4 + 48 + 127) // 128 * 128)  # (two epilogue staging buffers)
    pad = SMEM_PAD.get(f"{rw},{nt}", 0) if isinstance(SMEM_PAD, dict) else 0  # (ablation: unused shared memory)
    zpad = 1024 if "#define MOE_ZPAD" in CUDA_SRC and kw == 1 and nt >= 4 else 0  # (MOE_ZPAD: zeros past the ring)
    zpad += _wpa_bufb(rw, nt, mw)  # (v719 MOE_WPA_TMP: the epilogue warps' copy room past the ring)
    return (1024 + route + (2 * red + 127) // 128 * 128 + 1023) // 1024 * 1024 + ns * _stage_bytes(rw, nt, mw) + nw1s + pad + zpad


# (largest M, (RW, NT, KS2)) per batch-size bucket; stages are as many as shared memory holds (<= 4).
BUCKETS = [
    (1, (2, 1, 1)),
    (8, (4, 1, 1)),
    (16, (4, 2, 1)),   # (v198: 16-token tiles: an expert with 9-16 tokens streams its weights once)
    (32, (8, 4, 1)),   # (v192: judge-matched routings, whose bs32 experts often exceed 16 tokens: +0.7-0.9% over (8, 2, 1))
    (64, (8, 4, 1)),
    (MAX_M, (8, 8, 1)),   # (v1033: bs 65-128 on the 64-token tiles: an expert with 33-64 tokens streams and decodes its weights once)
]


def _mw(M):
    return 1 if M <= 32 else (2 if M <= 64 else (4 if M <= 128 else (8 if M <= 256 else 16)))


def _kernel_cfg(M):
    for bound, (rw, nt, ks2) in BUCKETS:
        if M <= bound:
            break
    mw = _mw(M)
    ns = NS_MAX
    while ns > 2 and _smem_bytes(rw, nt, ns, mw) > SMEM_MAX:
        ns -= 1
    return rw, nt, ks2, ns, mw


def _all_cfgs():
    out = set()
    for M in (1, 8, 16, 32, 33, 64, 65, 128, 129, 256, 257, MAX_M):
        out.add(_kernel_cfg(M))
    return sorted(out)


class _Cuda:
    """NVRTC-compiled module and driver-API launches on torch's current stream."""

    def __init__(self, src, alt=()):
        from cuda.bindings import driver, nvrtc
        self.driver = driver
        self.module = self._compile(src, [])
        self.alt = {}  # (SS) kernel name -> module of its own NVRTC program (per-kernel options)
        for names, asrc, aopts in alt:
            m = self._compile(asrc, aopts)
            for n in names:
                self.alt[n] = m
        self.funcs = {}

    def _compile(self, src, extra):
        from cuda.bindings import driver, nvrtc
        err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b"moe.cu", 0, [], [])
        self._check(err, "nvrtcCreateProgram")
        major, minor = torch.cuda.get_device_capability()
        arch = f"--gpu-architecture=sm_{major}{minor}{'a' if major >= 9 else ''}".encode()
        opts = [arch, b"-std=c++17"] + list(extra)
        (err,) = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)
        if err != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            _, size = nvrtc.nvrtcGetProgramLogSize(prog)
            log = b" " * size
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC failed:\n" + log.decode(errors="replace"))
        err, size = nvrtc.nvrtcGetCUBINSize(prog)
        self._check(err, "nvrtcGetCUBINSize")
        cubin = b" " * size
        (err,) = nvrtc.nvrtcGetCUBIN(prog, cubin)
        self._check(err, "nvrtcGetCUBIN")
        err, module = driver.cuModuleLoadData(cubin)
        self._check(err, "cuModuleLoadData")
        return module

    @staticmethod
    def _check(err, what):
        if int(err) != 0:
            raise RuntimeError(f"{what} failed: {err}")

    def func(self, name, smem=0):
        if name not in self.funcs:
            d = self.driver
            err, f = d.cuModuleGetFunction(self.alt.get(name, self.module), name.encode())
            self._check(err, f"cuModuleGetFunction({name})")
            if smem > 48 * 1024:
                (err,) = d.cuFuncSetAttribute(
                    f, d.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem)
                self._check(err, "cuFuncSetAttribute")
            self.funcs[name] = f
        return self.funcs[name]

    def launch(self, name, grid, block, smem, params):
        f = self.func(name, smem)
        stream = self.driver.CUstream(torch.cuda.current_stream().cuda_stream)
        argv = (ctypes.c_void_p * 1)(ctypes.addressof(params))
        (err,) = self.driver.cuLaunchKernel(f, grid, 1, 1, block, 1, 1, smem, stream, ctypes.addressof(argv), 0)
        self._check(err, f"launch {name}")


class _ParamsC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p),
        ("M", ctypes.c_int), ("local_start", ctypes.c_int),
        ("w13", ctypes.c_void_p), ("s13", ctypes.c_void_p), ("gs13", ctypes.c_void_p),
        ("w2", ctypes.c_void_p), ("s2", ctypes.c_void_p), ("gs2", ctypes.c_void_p), ("nw1", ctypes.c_void_p),
        ("inter", ctypes.c_void_p), ("ypart", ctypes.c_void_p), ("out", ctypes.c_void_p),
        ("ctr", ctypes.c_void_p), ("pmax", ctypes.c_int), ("xs", ctypes.c_void_p),
        ("ssq", ctypes.c_void_p), ("tmap", ctypes.c_void_p), ("yh", ctypes.c_void_p),
        ("wc13", ctypes.c_void_p), ("wc2", ctypes.c_void_p),
        ("wc13h", ctypes.c_void_p), ("wc2h", ctypes.c_void_p),
        ("w13h", ctypes.c_void_p), ("w2h", ctypes.c_void_p),
        ("wb13", ctypes.c_void_p), ("wb2", ctypes.c_void_p),
    ]


class _Params1C(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p),
        ("gs13", ctypes.c_void_p), ("gs2", ctypes.c_void_p), ("nw1", ctypes.c_void_p),
        ("w2f", ctypes.c_void_p), ("s2f", ctypes.c_void_p),
        ("out", ctypes.c_void_p), ("ctr", ctypes.c_void_p), ("yacc", ctypes.c_void_p), ("tmap", ctypes.c_void_p),
        ("local_start", ctypes.c_int), ("trc", ctypes.c_void_p), ("w13", ctypes.c_void_p), ("s13", ctypes.c_void_p),
        ("w13f", ctypes.c_void_p), ("s13f", ctypes.c_void_p),
    ]


GRID1 = 128  # one-token kernel CTAs: 128 units per local expert, so every CTA gets the same work (0 = every SM)
NS1 = 4   # one-token kernel ring stages (re-swept on shared weights: 4 is ~2% faster than 5)
SMEM1 = 18432 + NS1 * 36864


class _Params1TC(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_void_p), ("ids", ctypes.c_void_p), ("topk_w", ctypes.c_void_p),
        ("gs13", ctypes.c_void_p), ("gs2", ctypes.c_void_p), ("nw1", ctypes.c_void_p),
        ("wa", ctypes.c_void_p), ("wb", ctypes.c_void_p),
        ("out", ctypes.c_void_p), ("ctr", ctypes.c_void_p), ("ss", ctypes.c_void_p), ("ib", ctypes.c_void_p),
        ("local_start", ctypes.c_int), ("trc", ctypes.c_void_p),
    ]


NS1T = 4  # (v560) two-phase one-token kernel: ring stages of 36 KB
GRID1T = 128  # (its CTAs: 4 items and 32 down rows per CTA and expert; the combine needs all of them resident)


def _two():
    return "#define MOE1_NO_TWO" not in CUDA_SRC


def _tail2():
    return "#define MOE1T_TAIL2" in CUDA_SRC


def _s6t():
    return "#define MOE1T_S6" in CUDA_SRC



def _baked(name):
    """(WP-B1c bake) a baked moe1t switch is on unless its MOE1T_NO_ escape is defined"""
    return ("#define MOE1T_NO_" + name[len("MOE1T_"):]) not in CUDA_SRC

def _smem1t(s6=False):
    return 28672 + _ns1t() * (35840 if s6 else 36864) + (256 if "#define MOE1T_BCPS" in CUDA_SRC else 0)  # (BCPS: zero area)


def _ns1t():
    return 5 if "#define MOE1T_NS5" in CUDA_SRC else NS1T  # (v1308 MOE1T_NS5)


def _wbl(wb):
    """(v1303 MOE1T_WBL) the phase-B blocks [count][256 = 2 b + t][stage] moved (bytes unchanged): 1 -> [count][512] with
    CTA b's blocks at 4 b + t (the other two zero, never read), 2 -> [count][t * 128 + b]."""
    import re
    m = re.search(r"#define MOE1T_WBL (\d)", CUDA_SRC)
    if not m:
        return wb
    n, st = wb.shape[0], wb.shape[2]
    v = wb.view(n, 128, 2, st)
    if m.group(1) == "1":
        out = torch.zeros((n, 128, 4, st), dtype=wb.dtype, device=wb.device)
        out[:, :, :2] = v
        return out.view(n, 512, st)
    return v.permute(0, 2, 1, 3).contiguous().view(n, 256, st)


def _ss1t(weights, start, count, dev):
    """(v1300) moe1t's sum-of-squares buffer; with MOE1T_FXSS floats 1024 + e hold G_e = sum_r (1 + w_r)^2 |W2_e[r]|^2
    (the dequantized weights, float64 sum), so that sum_r y_r^2 (1 + w_r)^2 <= G_e |h|^2 bounds the fixed-point scale."""
    ss = torch.zeros(2048, dtype=torch.float32, device=dev)
    if _baked("MOE1T_FXSS"):
        from nvfp4 import dequantize
        nw2 = (1.0 + weights["post_norm_w"].double()) ** 2
        for e in range(count):
            W = dequantize(weights["w2"][start + e], weights["w2_sf"][start + e], weights["w2_gs"][start + e]).double()
            ss[1024 + e] = float(((W * W).sum(1) * nw2).sum())
    return ss


def _pack_two6(blocks):
    """(v561 MOE1T_S6) [count][n][36864] stage blocks -> [count][n][35840]: per warp and lane the 16 scale bytes
    (block i, row half) as 6-bit fields (byte - 0x40, zero scales as 0) in 12 bytes, block i's pair in the place
    s6o_bf decodes as R[i]. None if a scale is outside 0x40..0x7F."""
    so = 0 if _tail2() else 32768  # (MOE1T_TAIL2: scales first)
    sc = blocks[..., so:so + 4096]
    if not bool((((sc >= 0x40) & (sc <= 0x7F)) | (sc == 0)).all()):
        return None
    v = sc.view(*blocks.shape[:2], 8, 32, 8, 2).to(torch.int64)  # [count][n][warp][lane][i][rh]
    f = torch.where(v == 0, torch.zeros_like(v), v - 0x40)
    l = [f[..., i, 0] for i in range(8)]
    h = [f[..., i, 1] for i in range(8)]
    w0 = (l[0] << 4) | (h[0] << 20) | (l[4] << 10) | (h[4] << 26) | (l[3] & 15) | ((h[3] & 15) << 16)
    w1 = (l[1] << 4) | (h[1] << 20) | (l[5] << 10) | (h[5] << 26) | (l[7] & 15) | ((h[7] & 15) << 16)
    w2 = (l[2] << 4) | (h[2] << 20) | (l[6] << 10) | (h[6] << 26) | (l[3] >> 4) | ((l[7] >> 4) << 2) | ((h[3] >> 4) << 16) | ((h[7] >> 4) << 18)
    words = torch.stack((w0, w1, w2), -1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32).contiguous()
    w6 = words.view(*blocks.shape[:2], 3072 // 4).view(torch.uint8)
    if so == 0:
        return torch.cat([w6, blocks[..., 4096:]], -1).contiguous()
    return torch.cat([blocks[..., :32768], w6], -1).contiguous()


def _repack_two(weights, start, count, dev):
    """(v560) the two-phase one-token kernel's stage blocks, a lossless re-layout of the same NVFP4 bytes:
    wa[e][j] (item j = gate rows 8 j .. 8 j + 7 as rows g, the same up rows as rows g + 8) and wb[e][t] (w2 rows
    16 t + g, 16 t + 8 + g), each [32 KB words: warp w (k 512 w ..), block i, lane (g, tig), step st][4 KB scales:
    warp w, lane, block i, row half], k = 512 w + 128 tig + 16 i + 4 st + 2 pairsel + h."""
    wa = torch.empty((count, 512, 36864), dtype=torch.uint8, device=dev)
    wb = torch.empty((count, 256, 36864), dtype=torch.uint8, device=dev)
    for e in range(count):
        for key, dst, rows in (("w13", wa, 8192), ("w2", wb, 4096)):
            packed = weights[key][start + e]
            sb = weights[key + "_sf"][start + e].view(torch.uint8)
            codes = torch.stack((packed & 15, packed >> 4), -1).reshape(rows, 4096)
            codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
            t2 = _tail2()
            xn = "#define MOE1T_XN" in CUDA_SRC
            assert not (xn and t2), "MOE1T_XN: not with MOE1T_TAIL2"
            if xn and key == "w13":  # (XN) k = 512 w + 64 i + 16 tig + 4 st + 2 ps + h: view [rh, j, g, w, i, tig, st, ps, h]
                c = codes.view(2, 512, 8, 8, 8, 4, 4, 2, 2).permute(1, 3, 4, 2, 5, 6, 7, 0, 8)
            elif xn:  # [t, rh, g, w, i, tig, st, ps, h]
                c = codes.view(256, 2, 8, 8, 8, 4, 4, 2, 2).permute(0, 3, 4, 2, 5, 6, 7, 1, 8)
            elif key == "w13" and not t2:  # rows (rh, j, g) -> [j][w][i][g][tig][st][ps][rh][h]
                c = codes.view(2, 512, 8, 8, 4, 8, 4, 2, 2).permute(1, 3, 5, 2, 4, 6, 7, 0, 8)
            elif not t2:  # rows (t, rh, g)
                c = codes.view(256, 2, 8, 8, 4, 8, 4, 2, 2).permute(0, 3, 5, 2, 4, 6, 7, 1, 8)
            elif key == "w13":  # (MOE1T_TAIL2) block i = (ih, i4): [j][ih][w][i4][g][tig][st][ps][rh][h]
                c = codes.view(2, 512, 8, 8, 4, 2, 4, 4, 2, 2).permute(1, 5, 3, 6, 2, 4, 7, 8, 0, 9)
            else:
                c = codes.view(256, 2, 8, 8, 4, 2, 4, 4, 2, 2).permute(0, 5, 3, 6, 2, 4, 7, 8, 1, 9)
            if xn and key == "w13":  # (XN) block b = 32 w + 4 i + tig: view [rh, j, g, w, i, tig] -> [j, w, g, tig, i, rh]
                sc = sb.view(2, 512, 8, 8, 8, 4).permute(1, 3, 2, 5, 4, 0)
            elif xn:
                sc = sb.view(256, 2, 8, 8, 8, 4).permute(0, 3, 2, 5, 4, 1)
            elif key == "w13":
                sc = sb.view(2, 512, 8, 8, 4, 8).permute(1, 3, 2, 4, 5, 0)
            else:
                sc = sb.view(256, 2, 8, 8, 4, 8).permute(0, 3, 2, 4, 5, 1)
            n = rows // 16
            wo, so = (4096, 0) if t2 else (0, 32768)
            dst[e, :, wo:wo + 32768] = _codes_to_words(c.to(torch.int64)).view(torch.uint8).view(n, 32768)
            dst[e, :, so:so + 4096] = sc.reshape(n, 4096)
    return wa, wb


def _smem1():
    return 18432 + NS1 * 36864 + (16384 if "#define MOE_YLOC" in CUDA_SRC else 0)  # (MOE_YLOC: this CTA's y)


_POS = [  # per A register (o) and half (h): bit positions of (sign, m2, m1, m0) in the packed word
    [(15, 8, 7, 6), (31, 24, 23, 22)],     # q & M
    [(11, 4, 3, 2), (27, 20, 19, 18)],     # rotl(q, 4) & M
    [(5, 30, 29, 28), (21, 14, 13, 12)],   # rotl(q, 10) & M
    [(9, 26, 1, 0), (25, 10, 17, 16)],     # rotl(q, 6) & 0x80C080C0 | rotl(q, 14) & 0x01000100
]


_POSH = [  # MOE_F16 words: per A register (o) and half (h), bit positions of (sign, m2, m1, m0)
    [(15, 11, 10, 7), (31, 27, 26, 23)],    # q & 0x8C008C00 | (q << 2) & 0x02000200
    [(13, 30, 8, 28), (29, 14, 24, 12)],    # rotl(q, 13) & 0x0A000A00 | (q << 2) & 0x84008400
    [(9, 5, 4, 3), (25, 21, 20, 19)],       # (q << 6) & 0x8E008E00
    [(6, 2, 1, 0), (22, 18, 17, 16)],       # (q << 9) & 0x8E008E00
]


_POSS = [  # MOE_F16S words: plain shifts only (q << 9, q >> 3 | q << 2, q << 6, q >> 3 | q)
    [(6, 2, 1, 0), (22, 18, 17, 16)],
    [(13, 14, 8, 7), (29, 30, 24, 23)],
    [(9, 5, 4, 3), (25, 21, 20, 19)],
    [(15, 11, 10, 12), (31, 27, 26, 28)],
]


def _gate_up_rows(device):
    """Row order of the repacked w13: group j = gate rows 8j..8j+7, then up rows 8j..8j+7."""
    j = torch.arange(512, device=device).view(512, 1)
    r = torch.arange(16, device=device).view(1, 16)
    return torch.where(r < 8, 8 * j + r, 4096 + 8 * j + (r - 8)).flatten()


def _repack(packed, sf, rows=None, pos=None):
    """packed uint8 [R, 2048], sf fp8 [R, 256] -> (words int32 [R*512], scales uint8 [R*256])."""
    R = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
    sb = sf.view(torch.uint8)
    # A zero block scale makes its 16 values zero whatever their codes: store zero codes.
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    if rows is not None:
        codes, sb = codes[rows], sb[rows]
    # rows: rg, rowhalf, g ; k: kc, kk, tig, jj, pairsel, h
    c = codes.view(R // 16, 2, 8, 16, 4, 4, 4, 2, 2).permute(3, 0, 4, 2, 5, 6, 7, 1, 8)
    c = c.reshape(-1, 8).to(torch.int64)
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):
        o, h = v // 2, v % 2  # v = (pairsel*2 + rowhalf)*2 + h, o = pairsel*2 + rowhalf
        sgn, m2, m1, m0 = (pos or _POS)[o][h]
        cv = c[:, v]
        q |= ((cv >> 3) & 1) << sgn
        q |= ((cv >> 2) & 1) << m2
        q |= ((cv >> 1) & 1) << m1
        q |= (cv & 1) << m0
    words = q.view(torch.int32).view(-1, 2)[:, 0].contiguous()
    # scales: rg, rowhalf, g ; block: kc, kk, tig -> kc, rg, g, tig, kk, rowhalf
    s = sb.reshape(R // 16, 2, 8, 16, 4, 4).permute(3, 0, 2, 5, 4, 1).contiguous().flatten()
    return words, s


def _codes_to_words(c):
    """c int64 [..., 8] codes in (pairsel, rowhalf, h) order -> int32 words (bit positions _POS)."""
    c = c.reshape(-1, 8)
    q = torch.zeros(c.shape[0], dtype=torch.int64, device=c.device)
    for v in range(8):
        o, h = v // 2, v % 2
        sgn, m2, m1, m0 = _POS[o][h]
        cv = c[:, v]
        q |= ((cv >> 3) & 1) << sgn
        q |= ((cv >> 2) & 1) << m2
        q |= ((cv >> 1) & 1) << m1
        q |= (cv & 1) << m0
    return q.view(torch.int32).view(-1, 2)[:, 0].contiguous()


def _repack_w2_slices(packed, sf):
    """w2 of one expert for the one-token kernel: per 32-column slice j of the intermediate,
    [row-group pair rp 128][lane 32][rg % 2][k16 step 2] words in the mma's natural k order
    (k = 32 j + 16 s + 8 pairsel + 2 tig + h), and scales [rp][g][rg % 2][s][rowhalf]."""
    R = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
    sb = sf.view(torch.uint8)
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    # rows: rp, r2, rowhalf, g ; k: j, s, pairsel, tig, h
    c = codes.view(128, 2, 2, 8, 128, 2, 2, 4, 2).permute(4, 0, 3, 7, 1, 5, 6, 2, 8).to(torch.int64)
    words = _codes_to_words(c)
    sc = sb.reshape(128, 2, 2, 8, 128, 2).permute(4, 0, 3, 1, 5, 2).contiguous().flatten()
    return words, sc


def _repack_w2_slices_dn(packed, sf):
    """(v496 MOE1_DN, WP-1's v400 MOE_W1DN) w2 for the one-token kernel with lane tig's k slots of both k16 steps in
    one scale block: k = 32 j + 16 (tig >> 1) + 8 (tig & 1) + 4 s + 2 pairsel + h; words [rp][lane][rg % 2][s] as
    _repack_w2_slices and scales [rp][g][tig >> 1][rg % 2][rowhalf] (same bytes, a lossless permutation)."""
    R = packed.shape[0]
    codes = torch.stack((packed & 15, packed >> 4), -1).reshape(R, 4096)
    sb = sf.view(torch.uint8)
    codes = codes.masked_fill((sb == 0).repeat_interleave(16, dim=1), 0)
    # rows: rp, r2, rowhalf, g ; k: j, tb, tl, s, pairsel, h
    c = codes.view(128, 2, 2, 8, 128, 2, 2, 2, 2, 2).permute(4, 0, 3, 5, 6, 1, 7, 8, 2, 9).to(torch.int64)
    words = _codes_to_words(c)
    sc = sb.reshape(128, 2, 2, 8, 128, 2).permute(4, 0, 3, 5, 1, 2).contiguous().flatten()
    return words, sc


def _par_off():
    import re
    m = re.search(r"#define MOE_PAR_OFF (\d+)\n", CUDA_SRC)
    return int(m.group(1)) if m else 65536


def _f16_blocks(weights, start, count, rows13, dev):
    """MOE_F16: the 64-token config's stage blocks again with _POSH words (same codes, same scales)."""
    if "#define MOE_F16" not in CUDA_SRC or "#define MOE_F16T" in CUDA_SRC and "#define MOE_F16\n" not in CUDA_SRC:
        return {"wc13h": torch.zeros(1, dtype=torch.uint8, device=dev), "wc2h": torch.zeros(1, dtype=torch.uint8, device=dev),
                "w13h": torch.zeros(1, dtype=torch.int32, device=dev), "w2h": torch.zeros(1, dtype=torch.int32, device=dev)}
    wc13h = torch.empty((count, 16, 32, 36864), dtype=torch.uint8, device=dev)
    wc2h = torch.empty((count, 16, 16, 36864), dtype=torch.uint8, device=dev)
    for e in range(count):
        w, sc = _repack(weights["w13"][start + e], weights["w13_sf"][start + e], rows13, _POSS if "#define MOE_F16S" in CUDA_SRC else _POSH)
        wc13h[e] = torch.cat([w.view(torch.uint8).view(16, 32, 32768), sc.view(16, 32, 4096)], -1)
        w, sc = _repack(weights["w2"][start + e], weights["w2_sf"][start + e], None, _POSS if "#define MOE_F16S" in CUDA_SRC else _POSH)
        wc2h[e] = torch.cat([w.view(torch.uint8).view(16, 16, 32768), sc.view(16, 16, 4096)], -1)
    out = {"wc13h": wc13h, "wc2h": wc2h, "w13h": torch.zeros(1, dtype=torch.int32, device=dev), "w2h": torch.zeros(1, dtype=torch.int32, device=dev)}
    _f16_blocks.cache = out  # (MOE_S6X re-uses the words)
    if "#define MOE_F16_NT4" in CUDA_SRC:  # (the 32-token config copies words and scales separately)
        w13h = torch.empty((count, 8192 * 512), dtype=torch.int32, device=dev)
        w2h = torch.empty((count, 4096 * 512), dtype=torch.int32, device=dev)
        for e in range(count):
            w13h[e] = _repack(weights["w13"][start + e], weights["w13_sf"][start + e], rows13, _POSS if "#define MOE_F16S" in CUDA_SRC else _POSH)[0]
            w2h[e] = _repack(weights["w2"][start + e], weights["w2_sf"][start + e], None, _POSS if "#define MOE_F16S" in CUDA_SRC else _POSH)[0]
        out["w13h"], out["w2h"] = w13h, w2h
    return out


_MOD = None
_MODS = {}  # compiled modules by their scale-layout flags (fast scales, 6-bit scales and their configs)
_FAST = False
_S6_REQ = None  # the configured S6, before any weights' eligibility is applied


def _module(fast_scales=None):
    # (one module per flag set: a prepare() of other weights can change them, and a kernel must never
    # get scales in a layout it was not compiled for)
    global _MOD
    fast = _FAST if fast_scales is None else fast_scales
    key = (bool(fast), bool(S6), bool(S6 and S6_KW1), bool(S6 and S6_1), bool(S6 and S5))
    if key not in _MODS:
        src = ("#define MOE_FAST_SCALES\n" if fast else "") + ("#define MOE_S6\n" if S6 else "") + \
              ("#define MOE_S6_KW1\n" if S6 and S6_KW1 else "") + ("#define MOE_S6_1\n" if S6 and S6_1 else "") + \
              ("#define MOE_S5R_FIT\n" if S6 and S5 else "") + CUDA_SRC  # (MOE_S5R: the 5-bit layout fits these weights)
        pre = src
        src += "".join(f"INST({rw}, {nt}, {ks2}, {ns}, {mw})\n" for rw, nt, ks2, ns, mw in _all_cfgs())
        _MODS[key] = _Cuda(src, _ss_programs(pre))
    _MOD = _MODS[key]
    return _MOD


# (SS, t3/SS/mk_ss.py) per-kernel NVRTC options: bs -> option code (overridden by '#define SS_O<bs> <code>' in CUDA_SRC).
# code & 15 = ptxas --register-usage-level + 1 (0: default), & 16 = --def-load-cache=cg, & 32 = -O1.
SS_OPT = {}


def _ss_opts(code):
    o = []
    if code & 15:
        o.append(f"--ptxas-options=--register-usage-level={(code & 15) - 1}".encode())
    if code & 16:
        o.append(b"--ptxas-options=--def-load-cache=cg")
    if code & 32:
        o.append(b"--ptxas-options=-O1")
    return o


def _ss_programs(pre):
    """[(kernel names, source, extra options)] of the kernels that get their own NVRTC program. pre = the module
    source without INST lines (a program of one INST() line compiles that kernel as the full module does)."""
    import re as _re
    codes = dict(SS_OPT)
    for mo in _re.finditer(r"^#define SS_O(\d+) (\d+)\s*$", CUDA_SRC, _re.M):
        codes[int(mo.group(1))] = int(mo.group(2))
    progs = []
    for bs, code in sorted(codes.items()):
        if not code:
            continue
        if bs == 1:  # the one-token kernels (moe1t entries in CUDA_SRC; no INST)
            names = [f"moe1t_{n}" for n in (3, 4, 5)] + [f"moe1t6_{n}" for n in (4, 5)]
            progs.append((names, pre, _ss_opts(code)))
        else:
            cfg = _kernel_cfg(bs)
            progs.append(([_name(cfg)], pre + "INST(%d, %d, %d, %d, %d)\n" % tuple(cfg), _ss_opts(code)))
    return progs


def _pack_s6(s):
    """[count, rows * 256] scale bytes ([kc][row group][lane][8]) -> [count, rows * 192]: per row-group
    pair and lane, 16 fields of 6 bits (byte - 0x40; zero scales, whose codes are zero, as 0) in 12
    bytes, field r * 8 + j at bit 6 (r * 8 + j) of the lane's 96 bits. None if a scale is outside."""
    b = s.view(torch.uint8)
    if not bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all()):
        return None
    count = b.shape[0]
    v = b.view(count, -1, 2, 32, 8).permute(0, 1, 3, 2, 4).reshape(count, -1, 32, 16).to(torch.int64)
    f = torch.where(v == 0, torch.zeros_like(v), v - 0x40)
    words = torch.zeros(v.shape[:-1] + (3,), dtype=torch.int64, device=b.device)
    for idx in range(16):
        o = 6 * idx
        wi, sh = o // 32, o % 32
        words[..., wi] |= (f[..., idx] << sh) & 0xFFFFFFFF
        if sh > 26:
            words[..., wi + 1] |= f[..., idx] >> (32 - sh)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return words.contiguous().view(count, -1).view(torch.uint8)


def _pack_s6o(s):
    """MOE_S6O: as _pack_s6 (6-bit fields f = byte - 0x40, zero scales as 0; None if a scale is outside
    0x40..0x7F), in the layout the kernel's s6o_bf / s6o_h decode: per row-group pair and lane, pairs
    P(rg, kk) = (row g, row g + 8) of 64-k chunk kk in three words (see MOE_S6O in the kernel)."""
    b = s.view(torch.uint8)
    if not bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all()):
        return None
    count = b.shape[0]
    v = b.view(count, -1, 2, 32, 8).permute(0, 1, 3, 2, 4).to(torch.int64)  # [count][rg pair][lane][rg][kk * 2 + row half]
    f = torch.where(v == 0, torch.zeros_like(v), v - 0x40)
    P = lambda rg, kk: (f[..., rg, 2 * kk], f[..., rg, 2 * kk + 1])
    (al, ah), (bl, bh), (cl, ch), (dl, dh) = P(0, 0), P(1, 0), P(0, 1), P(1, 1)
    (el, eh), (fl, fh), (gl, gh), (hl, hh) = P(0, 2), P(1, 2), P(0, 3), P(1, 3)
    w0 = (al << 4) | (ah << 20) | (bl << 10) | (bh << 26) | (gl & 15) | ((gh & 15) << 16)
    w1 = (cl << 4) | (ch << 20) | (dl << 10) | (dh << 26) | (hl & 15) | ((hh & 15) << 16)
    w2 = (el << 4) | (eh << 20) | (fl << 10) | (fh << 26) | (gl >> 4) | ((hl >> 4) << 2) | ((gh >> 4) << 16) | ((hh >> 4) << 18)
    words = torch.stack((w0, w1, w2), -1)
    words = torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)
    return words.contiguous().view(count, -1).view(torch.uint8)


S5R_K = (8, 1 << 30, 1 << 25, 256, 16, 1)  # (the kernel's c_s5r: mad.lo / mad.hi multipliers)
S5 = False  # (MOE_S5R: this prepare's weights in the 5-bit layout; the module then compiles with MOE_S5R_FIT)


def _pack_s5r(s, nrg):
    """MOE_S5R: [count, nrg * 16 * 256] scale bytes in _repack's order ([kc][rg][lane (g, tig)][kk][rh]) ->
    (uint8 [count, 16 * (nrg // 2) * 320] 5-bit words per (kc, row-group pair), int32 [count, nrg // 2, 8, 2] the C
    registers per (row-group pair, g, row group)), or None when a scale is outside 0x40..0x7F (and not 0) or a row's
    non-zero bytes span more than 31. Row (rg, g, rh)'s base b = its smallest non-zero byte; f = byte - b (zero
    scales: 0, their codes are zero); C = 0x7800 + ((b - 0x40) << 4) per BF16 half (rh 0 low, rh 1 high).
    Per (kc, rp) 320 bytes: [lane][W0, W1] then [lane pair][S] in the layout s5r_bf decodes (see MOE_S5R)."""
    b = s.view(torch.uint8)
    if not bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all()):
        return None
    count = b.shape[0]
    v = b.view(count, 16, nrg, 8, 4, 4, 2).to(torch.int64)  # [count][kc][rg][g][tig][kk][rh]
    big = torch.where(v == 0, torch.full_like(v, 255), v).amin(dim=(1, 4, 5))  # [count][rg][g][rh]
    small = torch.where(v == 0, torch.full_like(v, -1), v).amax(dim=(1, 4, 5))
    base = torch.where(small < 0, torch.full_like(big, 0x40), big)
    if bool(((small - base) > 31).any()):
        return None
    f = torch.where(v == 0, torch.zeros_like(v), v - base[:, None, :, :, None, None, :])
    f = f.view(count, 16, nrg // 2, 2, 32, 4, 2)  # [count][kc][rp][rgl][lane][kk][rh]
    P = lambda rgl, kk, rh: f[:, :, :, rgl, :, kk, rh]  # [count][kc][rp][lane]

    w0 = (P(0, 0, 0) << 1) | (P(0, 0, 1) << 17) | (P(1, 0, 0) << 6) | (P(1, 0, 1) << 22) | (P(1, 1, 0) << 11) | \
         (P(1, 1, 1) << 27) | (P(0, 2, 0) >> 4) | ((P(0, 2, 1) >> 4) << 16)
    w1 = (P(0, 1, 0) << 1) | (P(0, 1, 1) << 17) | (P(1, 2, 0) << 6) | (P(1, 2, 1) << 22) | (P(1, 3, 0) << 11) | \
         (P(1, 3, 1) << 27) | (P(0, 3, 0) >> 4) | ((P(0, 3, 1) >> 4) << 16)
    w01 = torch.stack((w0, w1), -1)  # [count][kc][rp][lane][2]
    sp = (P(0, 3, 0) & 15) | ((P(0, 2, 0) & 15) << 4) | ((P(0, 3, 1) & 15) << 16) | ((P(0, 2, 1) & 15) << 20)
    rot = (8 * (torch.arange(32, device=b.device, dtype=torch.int64) & 3)).view(1, 1, 1, 32)
    sl = ((sp << rot) | (sp >> (32 - rot))) & 0xFFFFFFFF  # (rotated left by 8 (lane & 3): the kernel rotates back)
    sw = sl[..., 0::2] | sl[..., 1::2]  # [count][kc][rp][16]
    i32 = lambda t: torch.where(t >= 2 ** 31, t - 2 ** 32, t).to(torch.int32)
    blk = torch.cat([i32(w01).view(count, 16, nrg // 2, 64), i32(sw)], -1).contiguous()  # [count][kc][rp][80 words]
    c = 0x7800 + ((base - 0x40) << 4)  # [count][rg][g][rh]
    cr = i32(c[..., 0] | (c[..., 1] << 16)).view(count, nrg // 2, 2, 8).transpose(2, 3).contiguous()  # [rp][g][rg]
    return blk.view(count, -1).view(torch.uint8), cr


def _s5r_kw1(c, nrg, count):
    """MOE_S5R (v2401): the bs 17-32 config's scale array, s13c6's strides: per (expert, k chunk, 16 row groups)
    [2560 B 5-bit words of its 8 row-group pairs | 512 B C registers ([rw 8][g 8][rg 2])]."""
    s5, cr = c
    sq = s5.view(count, 16, nrg // 16, 2560)
    cq = cr.view(count, 1, nrg // 16, 128).expand(count, 16, nrg // 16, 128).contiguous().view(torch.uint8)
    return torch.cat([sq, cq.view(count, 16, nrg // 16, 512)], -1).contiguous().view(count, -1)


def _s5r_blocks(w13p, w2p, c13, c2, count):
    """MOE_S5R: the (4, *, 1) configs' stage blocks [expert][item rb][stage][32 KB words | kw 2 x rw 4 x 320 B 5-bit
    scales | 256 B C registers of the item's 8 row groups ([rw][g][rg])] (35584 B; the C bytes are copied at an
    item's first stage only), a lossless re-layout of the same NVFP4 bytes."""
    out = []
    for wp, (s5, cr), nrb in ((w13p, c13, 64), (w2p, c2, 32)):
        wq = wp.view(torch.uint8).view(count, 8, 2, nrb, 8, 2048).permute(0, 3, 1, 2, 4, 5).reshape(count, nrb, 8, 32768)
        sq = s5.view(count, 8, 2, nrb, 4, 320).permute(0, 3, 1, 2, 4, 5).reshape(count, nrb, 8, 2560)
        cq = cr.view(count, nrb, 1, 64).expand(count, nrb, 8, 64).contiguous().view(torch.uint8).view(count, nrb, 8, 256)
        out.append(torch.cat([wq, sq, cq], -1).contiguous())
    return out[0], out[1]


def _pack16(v):
    """int64 [..., 16] scale bytes (0x40..0x7F, or 0) -> int32 [..., 3]: field i = byte - 0x40 at bit 6 i."""
    f = torch.where(v == 0, torch.zeros_like(v), v - 0x40)
    words = torch.zeros(v.shape[:-1] + (3,), dtype=torch.int64, device=v.device)
    for idx in range(16):
        o = 6 * idx
        wi, sh = o // 32, o % 32
        words[..., wi] |= (f[..., idx] << sh) & 0xFFFFFFFF
        if sh > 26:
            words[..., wi + 1] |= f[..., idx] >> (32 - sh)
    return torch.where(words >= 2 ** 31, words - 2 ** 32, words).to(torch.int32)


def _pack_s2f6(s2f):
    """One-token kernel's down scales [count, 128 j, 2 st, warp 8, rp 8, g 8, 8 B] -> per warp, rp pair
    and g the pair's 16 bytes in 12 (rp pair 4 x g 8 x 12 B = 384 B per warp)."""
    b = s2f.view(torch.uint8)
    if not bool((((b >= 0x40) & (b <= 0x7F)) | (b == 0)).all()):
        return None
    count = b.shape[0]
    v = b.view(count, 128, 2, 8, 4, 2, 8, 8).permute(0, 1, 2, 3, 4, 6, 5, 7).reshape(count, 128, 2, 8, 4, 8, 16).to(torch.int64)
    return _pack16(v).contiguous().view(count, -1).view(torch.uint8)


def _fast_scales_ok(*scales):
    """True when every scale byte is 0 or a positive normal E4M3 below NaN (0x08..0x7E)."""
    for sc in scales:
        b = sc.view(torch.uint8)
        if not bool((((b >= 0x08) & (b <= 0x7E)) | (b == 0)).all()):
            return False
    return True


def _tensor_maps(w13, s13, w2, s2):
    """Per row-warp count RW: tiled tensor maps (w13, s13, w2, s2) whose box is one stage's weights
    (RGS = 2 RW row groups x KW = 8 / RW k chunks of 2 KB) or scales (256 B blocks), [4][128] bytes."""
    from cuda.bindings import driver as d
    import struct
    out = {}
    for rw in (2, 4, 8):
        rgs, kw = 2 * rw, 8 // rw
        maps = []
        for t, nrg, blk in ((w13, 512, 2048), (s13, 512, 256), (w2, 256, 2048), (s2, 256, 256)):
            err, tm = d.cuTensorMapEncodeTiled(
                d.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT64, d.cuuint32_t(4), t.data_ptr(),
                [d.cuuint64_t(v) for v in (blk // 8, nrg, 16, t.shape[0])],
                [d.cuuint64_t(v) for v in (blk, nrg * blk, 16 * nrg * blk)],
                [d.cuuint32_t(v) for v in (blk // 8, rgs, kw, 1)], [d.cuuint32_t(1)] * 4,
                d.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE, d.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_NONE,
                d.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                d.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE)
            if int(err) != 0:
                raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
            maps.append(b"".join(struct.pack("<Q", int(v)) for v in tm.opaque))
        out[rw] = b"".join(maps)
    order = sorted(out)
    buf = torch.frombuffer(bytearray(b"".join(out[rw] for rw in order)), dtype=torch.uint8).to(w13.device)
    return buf, {rw: i * 512 for i, rw in enumerate(order)}


def _name(cfg):
    return "moe_" + "_".join(str(v) for v in cfg)


def _s6x_blocks(w13p, w2p, s13c6, s2c6, count, dev):
    """MOE_S6X: the 64-token config's combined stage blocks with 6-bit scales: per expert, k chunk and
    256-row block the 32 KB of words then the block's 3 KB of 6-bit scales (35840 bytes, a lossless
    re-layout of the same NVFP4 bytes), for the BF16 (_POS) and FP16 (_POSH) words."""
    z = torch.zeros(1, dtype=torch.uint8, device=dev)
    if "#define MOE_S6X" not in CUDA_SRC or s13c6 is None or s2c6 is None:
        return {"wc13_6": z, "wc2_6": z, "wc13h_6": z, "wc2h_6": z}
    sc13 = s13c6.view(count, 16, 32, 3072)
    sc2 = s2c6.view(count, 16, 16, 3072)
    out = {"wc13_6": torch.cat([w13p.view(torch.uint8).view(count, 16, 32, 32768), sc13], -1).contiguous(),
           "wc2_6": torch.cat([w2p.view(torch.uint8).view(count, 16, 16, 32768), sc2], -1).contiguous()}
    if "#define MOE_F16" in CUDA_SRC:
        f = _f16_blocks.cache
        out["wc13h_6"] = torch.cat([f["wc13h"][..., :32768], sc13], -1).contiguous()
        out["wc2h_6"] = torch.cat([f["wc2h"][..., :32768], sc2], -1).contiguous()
    else:
        out["wc13h_6"], out["wc2h_6"] = z, z
    return out


def prepare(weights):
    dev = weights["w13"].device
    start, count = 0, NLOCAL
    rows13 = _gate_up_rows(dev)
    w13p = torch.empty((count, 8192 * 512), dtype=torch.int32, device=dev)
    s13p = torch.empty((count, 8192 * 256), dtype=torch.uint8, device=dev)
    w2p = torch.empty((count, 4096 * 512), dtype=torch.int32, device=dev)
    s2p = torch.empty((count, 4096 * 256), dtype=torch.uint8, device=dev)
    for e in range(count):
        w13p[e], s13p[e] = _repack(weights["w13"][start + e], weights["w13_sf"][start + e], rows13)
        w2p[e], s2p[e] = _repack(weights["w2"][start + e], weights["w2_sf"][start + e])
    tmaps, tmap_off = _tensor_maps(w13p, s13p, w2p, s2p)
    w2f = torch.empty((count, 4096 * 512), dtype=torch.int32, device=dev)
    s2f = torch.empty((count, 4096 * 256), dtype=torch.uint8, device=dev)
    for e in range(count):
        w2f[e], s2f[e] = (_repack_w2_slices if "#define MOE1_NO_DN" in CUDA_SRC else _repack_w2_slices_dn)(weights["w2"][start + e], weights["w2_sf"][start + e])
    # one-token kernel's gate/up rows, per 64-row unit j and stage (4 k chunks): [j][st][kc 4][rg 4][2 KB]
    if "#define MOE_W13F" in CUDA_SRC:
        w13f = w13p.view(count, 16, 128, 4, 512).permute(0, 2, 1, 3, 4).contiguous().view(count, -1)
        s13f = s13p.view(count, 16, 128, 4, 256).permute(0, 2, 1, 3, 4).contiguous().view(count, -1)
    else:
        w13f, s13f = w13p, s13p
    fast = _fast_scales_ok(s13p, s2p)
    global _FAST, S6, _S6_REQ
    _FAST = fast
    pk6 = _pack_s6o if "#define MOE_S6O\n" in CUDA_SRC else _pack_s6  # (MOE_S6O: the cheap-decode 6-bit layout)
    s13c6, s2c6 = pk6(s13p), pk6(s2p)
    s2f6 = _pack_s2f6(s2f)
    if _S6_REQ is None:
        _S6_REQ = S6
    # 6-bit scales for these weights only when they all fit (decided per prepare, not sticky)
    S6 = bool(_S6_REQ) and not (s13c6 is None or s2c6 is None or s2f6 is None or not fast)
    # (MOE_WPS_WBLK: the (4, *, 1) configs' stage blocks: [expert][item rb][stage][kw0 | kw1 weights, kw0 | kw1 scales],
    # scales in the layout the kernel reads (6-bit when S6, else 8-bit))
    if "#define MOE_WPS_WBLK" in CUDA_SRC:
        sc13, sc2 = (s13c6, s2c6) if S6 else (s13p, s2p)
        srg = sc13.numel() // (count * 8192)
        wb13 = torch.cat([w13p.view(torch.uint8).view(count, 8, 2, 64, 8, 2048).permute(0, 3, 1, 2, 4, 5).reshape(count, 64, 8, 32768),
                          sc13.view(torch.uint8).view(count, 8, 2, 64, 8, srg).permute(0, 3, 1, 2, 4, 5).reshape(count, 64, 8, 16 * srg)], -1).contiguous()
        wb2 = torch.cat([w2p.view(torch.uint8).view(count, 8, 2, 32, 8, 2048).permute(0, 3, 1, 2, 4, 5).reshape(count, 32, 8, 32768),
                         sc2.view(torch.uint8).view(count, 8, 2, 32, 8, srg).permute(0, 3, 1, 2, 4, 5).reshape(count, 32, 8, 16 * srg)], -1).contiguous()
    else:
        wb13 = wb2 = torch.zeros(1, dtype=torch.uint8, device=dev)
    # (MOE_S5R: the (4, *, 1) configs' blocks with 5-bit scales when every row fits, else the S6O blocks above)
    global S5
    S5 = False
    s5x = {}
    if "#define MOE_S5R\n" in CUDA_SRC and S6 and "#define MOE_WPS_WBLK" in CUDA_SRC:
        c13, c2 = _pack_s5r(s13p, 512), _pack_s5r(s2p, 256)
        if c13 is not None and c2 is not None:
            if "#define MOE_S5R_NO16\n" in CUDA_SRC:  # (the bs 9-16 kernel keeps S6O blocks: the bs 2-8 kernel's own copy)
                s5x = dict(zip(("wb13s5", "wb2s5"), _s5r_blocks(w13p, w2p, c13, c2, count)))
            else:
                wb13, wb2 = _s5r_blocks(w13p, w2p, c13, c2, count)
            if "#define MOE_S5R_NO8\n" not in CUDA_SRC:  # (the bs 17-32 kernel's 5-bit scale arrays)
                s5x["s13c5"], s5x["s2c5"] = _s5r_kw1(c13, 512, count), _s5r_kw1(c2, 256, count)
            S5 = True
        print(f"(MOE_S5R: 5-bit scales {'on' if S5 else 'off (a row does not fit): S6O'})", flush=True)
    mod = _module(fast)
    for cfg in _all_cfgs():
        mod.func(_name(cfg), _smem_bytes(*cfg[:2], cfg[3], cfg[4]))
    mod.func(f"moe1_{NS1}", _smem1())
    s6t = False
    if _two():
        wa1t, wb1t = _repack_two(weights, start, count, dev)
        mod.func(f"moe1t_{_ns1t()}", _smem1t())
        if _s6t() and fast:
            wa6, wb6 = _pack_two6(wa1t), _pack_two6(wb1t)
            if wa6 is not None and wb6 is not None:
                wa1t, wb1t, s6t = wa6, wb6, True
                mod.func(f"moe1t6_{_ns1t()}", _smem1t(True))
        wb1t = _wbl(wb1t)
    else:
        wa1t = wb1t = torch.zeros(1, dtype=torch.uint8, device=dev)
    torch.cuda.synchronize()
    wpa_x = {}
    if "#define MOE_WPA_TMG" in CUDA_SRC:  # (v980: per-CTA global scratch of the bulk stores, 64 x 1040 B per CTA)
        wpa_x["wpa_scr"] = torch.empty(torch.cuda.get_device_properties(dev).multi_processor_count * 64 * 1040 // 4, dtype=torch.int32, device=dev)
    return {
        **wpa_x,
        "start": start, "count": count, "sms": torch.cuda.get_device_properties(dev).multi_processor_count,
        "w13": w13p, "s13": s13p, "gs13": weights["w13_gs"][start:start + count].float().contiguous(),
        "w2": w2p, "s2": s2p, "gs2": weights["w2_gs"][start:start + count].float().contiguous(),
        "nw1": (1.0 + weights["post_norm_w"].float()).contiguous(),
        "ctr": torch.zeros(max(max(CTR_WORDS, _par_off() + 16384 + 64) if "#define MOE_PAR" in CUDA_SRC else CTR_WORDS,
                               (1048576 + 65536 + 132 * 256 * 20 + 64) if "#define MOE_WPN_TRACE" in CUDA_SRC else 0,
                               260000 if "#define MOE_E2T" in CUDA_SRC else 0,
                               58600 if "#define MOE_FT_TS" in CUDA_SRC else 0), dtype=torch.int32, device=dev),
        "tmaps": tmaps, "tmap_off": tmap_off,
        "ykz": torch.zeros(2 * 256 * H if "#define MOE_E2_KRS\n" in CUDA_SRC else 1, dtype=torch.float32, device=dev),  # (v891: [ypar][pair][4096])
        "w2f": w2f, "s2f": s2f, "w13f": w13f, "s13f": s13f,
        "s13c6": s13c6 if s13c6 is not None else s13p, "s2c6": s2c6 if s2c6 is not None else s2p,
        "s2f6": s2f6 if s2f6 is not None else s2f,
        # (lossless re-layout of the same NVFP4 bytes: each stage's weights next to its scales)
        "wc13": torch.cat([w13p.view(torch.uint8).view(count, 16, 32, 32768), s13p.view(count, 16, 32, 4096)], -1).contiguous(),
        "wc2": torch.cat([w2p.view(torch.uint8).view(count, 16, 16, 32768), s2p.view(count, 16, 16, 4096)], -1).contiguous(), "yacc": torch.zeros(8 * 8 * 4096, dtype=torch.float32, device=dev),
        **_f16_blocks(weights, start, count, rows13, dev),
        **_s6x_blocks(w13p, w2p, s13c6, s2c6, count, dev),
        "ctr1": torch.zeros(32, dtype=torch.int32, device=dev),
        "wa1t": wa1t, "wb1t": wb1t, "s6t": s6t, "ctr1t": torch.zeros(32, dtype=torch.int32, device=dev),
        "ss1t": _ss1t(weights, start, count, dev), "ib1t": torch.zeros(8 * 512 * 4, dtype=torch.int64, device=dev),
        "trc": torch.zeros(4096 + 2 * 160 * 64 + 8192, dtype=torch.int32, device=dev),  # (v497: + MOE1_TRS per-stage stamps; v1303: + TOBS; v1304: + end stamps)
        "raw": weights,
        "fast": fast, "s6": S6, "s5": S5,  # (the scale layout this state's kernels were compiled for)
        "wb13": wb13, "wb2": wb2, **s5x,
    }


def _torch_path(data, state):
    """Batches past MAX_M: the computation in plain PyTorch, one expert at a time."""
    from nvfp4 import dequantize
    w = state["raw"]
    x = data["hidden_states"]
    lo, cnt = data["config"]["local_start"], data["config"]["local_count"]  # (AUD: the call's local experts, e.g. "full")
    ids = data["topk_ids"].long() - lo
    out = torch.zeros(x.shape, dtype=torch.float32, device=x.device)
    nw1 = state["nw1"]
    for e in range(cnt):
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if tok.numel() == 0:
            continue
        ge = lo + e
        h = x[tok].float() @ dequantize(w["w13"][ge], w["w13_sf"][ge], w["w13_gs"][ge]).T
        inter = (torch.nn.functional.silu(h[:, :I]) * h[:, I:]).to(torch.bfloat16).float()
        y = (inter @ dequantize(w["w2"][ge], w["w2_sf"][ge], w["w2_gs"][ge]).T) * nw1
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, y * data["topk_weights"][tok, slot].unsqueeze(1))
    return out.to(torch.bfloat16)


def kernel_fn(data, state):
    global S6, _FAST, S5
    if "s6" in state:  # (this state's scale layout: its module and its scale tensors agree)
        S6, _FAST, S5 = state["s6"], state["fast"], state.get("s5", False)
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    M = x.shape[0]
    if M > MAX_M and cfg["local_start"] == state["start"] and cfg["local_count"] == state["count"]:
        # (AUD) batches past the kernels' MAX_M tokens: the kernels on MAX_M-token slices and the remainder (a shape-only
        # split: graph-capturable, unlike the PyTorch path's per-expert nonzero)
        return torch.cat([kernel_fn({**data, "hidden_states": x[i:i + MAX_M], "topk_ids": data["topk_ids"][i:i + MAX_M],
                                     "topk_weights": data["topk_weights"][i:i + MAX_M]}, state) for i in range(0, M, MAX_M)])
    if M > MAX_M or cfg["local_start"] != state["start"] or cfg["local_count"] != state["count"]:
        return _torch_path(data, state)
    ids = data["topk_ids"].to(torch.int32).contiguous()
    tw = data["topk_weights"].to(torch.float32).contiguous()
    if M == 1 and ONE_TOKEN:
        out = torch.empty((1, H), dtype=torch.bfloat16, device=x.device)
        if _two():  # (v560 MOE1_TWO)
            p1 = _Params1TC(x.data_ptr(), ids.data_ptr(), tw.data_ptr(), state["gs13"].data_ptr(), state["gs2"].data_ptr(),
                            state["nw1"].data_ptr(), state["wa1t"].data_ptr(), state["wb1t"].data_ptr(), out.data_ptr(),
                            state["ctr1t"].data_ptr(), state["ss1t"].data_ptr(), state["ib1t"].data_ptr(),
                            state["start"], state["trc"].data_ptr())
            s6t = state.get("s6t", False)
            _module().launch(f"moe1t{'6' if s6t else ''}_{_ns1t()}", GRID1T, 352 if "#define MOE1T_NO_F2" in CUDA_SRC else (416 if ("#define MOE1T_TOBS" in CUDA_SRC or "#define MOE1T_SIGW" in CUDA_SRC) else 384), _smem1t(s6t), p1)  # (v814: F2 baked in)
            return out
        p1 = _Params1C(x.data_ptr(), ids.data_ptr(), tw.data_ptr(), state["gs13"].data_ptr(), state["gs2"].data_ptr(),
                       state["nw1"].data_ptr(), state["w2f"].data_ptr(), state["s2f6" if S6 and S6_1 else "s2f"].data_ptr(), out.data_ptr(),
                       state["ctr1"].data_ptr(), state["yacc"].data_ptr(), state["tmaps"].data_ptr() + state["tmap_off"][2],
                       state["start"], state["trc"].data_ptr(), state["w13"].data_ptr(), state["s13c6" if S6 and S6_1 else "s13"].data_ptr(),
                       state["w13f"].data_ptr(), state["s13f"].data_ptr())
        _module().launch(f"moe1_{NS1}", GRID1 or state["sms"], 288, _smem1(), p1)
        return out
    kc = _kernel_cfg(M)
    rw, nt, ks2, ns, mw = kc
    pmax = M * TOPK
    dev = x.device
    T = 8 * nt
    xp = 256 * (8 // rw) * 2 + 16
    tiles_max = NLOCAL + (pmax + T - 1) // T
    inter = torch.empty(tiles_max * (16 // (8 // rw)) * T * xp // 2, dtype=torch.bfloat16, device=dev)
    xs = torch.empty_like(inter) if nt >= GATHER_MIN else inter  # (the kernel's MOE_GATHER_MIN)
    ypart = torch.empty((max(ks2, 8 if rw == 8 else 4), pmax, H), dtype=torch.float32, device=dev)  # (room for MOE_KSXK2 <= 4)
    if "#define MOE_E2_KRS\n" in CUDA_SRC and "#define MOE_NO_WPE2K" not in CUDA_SRC and rw == 4 and mw == 1 and (nt == 1 or (nt == 2 and re.search(r"#define MOE_E2_KSXNT2 [1-9]", CUDA_SRC) and "#define MOE_NO_CGS2KS\n" not in CUDA_SRC)):  # (v2700 / v2714: also the (4,2,1) split build)
        ypart = state["ykz"]  # (v891 MOE_E2_KRS: the (4,1,1) pieces add into this self-cleaning buffer)
    out = torch.empty((M, H), dtype=torch.bfloat16, device=dev)
    ssq = torch.empty(pmax * 64, dtype=torch.float32, device=dev)
    yh = torch.empty((pmax, H), dtype=torch.bfloat16, device=dev)
    s6 = _s6_cfg(rw, nt, mw)
    # (MOE_S5R: the bs 17-32 kernel's 5-bit scale arrays; with MOE_S5R_NO16 the bs 2-8 kernel's own 5-bit WBLK blocks)
    s5k = "s13c5" in state and s6 and (rw, nt, mw) == (8, 4, 1) and "#define MOE_S5R_NO8\n" not in CUDA_SRC
    wbk = "s5" if "wb13s5" in state and (rw, nt) == (4, 1) else ""
    p = _ParamsC(x.data_ptr(), ids.data_ptr(), tw.data_ptr(), M, state["start"],
                 state["w13"].data_ptr(), state["s13c5" if s5k else ("s13c6" if s6 else "s13")].data_ptr(), state["gs13"].data_ptr(),
                 state["w2"].data_ptr(), state["s2c5" if s5k else ("s2c6" if s6 else "s2")].data_ptr(), state["gs2"].data_ptr(), state["nw1"].data_ptr(),
                 inter.data_ptr(), ypart.data_ptr(), out.data_ptr(), state["ctr"].data_ptr(), pmax, xs.data_ptr(),
                 ssq.data_ptr(), state["tmaps"].data_ptr() + state["tmap_off"][rw], yh.data_ptr(),
                 *[state[k + ("_6" if s6 and rw == 8 and nt >= (4 if "#define MOE_WPN_LWSC" in CUDA_SRC and "#define MOE_NO_WPN" not in CUDA_SRC and not (nt == 4 and mw == 1 and "#define MOE_WPN_MW1OFF" in CUDA_SRC and "#define MOE_WPN_L3M" not in CUDA_SRC) else 8) and "#define MOE_S6X" in CUDA_SRC else "")].data_ptr() for k in ("wc13", "wc2", "wc13h", "wc2h")],
                 state["w13h"].data_ptr(), (state["wpa_scr"] if "wpa_scr" in state and rw == 8 else state["w2h"]).data_ptr(), state["wb13" + wbk].data_ptr(), state["wb2" + wbk].data_ptr())
    _module().launch(_name(kc), GRID.get(M, GRID.get(str(M), state["sms"])), 384, _smem_bytes(rw, nt, ns, mw), p)  # (GRID: ablation grid sizes by M)
    return out

# NHP: NT1 combine reuses each thread's existing NW1S startup copy.
_nhp_s=CUDA_SRC.index('#ifdef MOE_E2_SSQW',CUDA_SRC.index('// ------------------------------ combine ------------------------------'))
_nhp_e=CUDA_SRC.index('#else\n  int uprev = -1;',_nhp_s)
_nhp_c=CUDA_SRC[_nhp_s:_nhp_e]
assert _nhp_c.count('P.nw1')==4, _nhp_c.count('P.nw1')  # (MOEI: + CF_W's else branch)
_nhp_c=_nhp_c.replace('P.nw1','(NT == 1 ? reinterpret_cast<const float*>(stages + NS * STAGE) : P.nw1)')
CUDA_SRC=CUDA_SRC[:_nhp_s]+_nhp_c+CUDA_SRC[_nhp_e:]

# NRUN v5: preserve all v4 changes, shared bs8 weights, and isolate the bs16 load guard.
_nrun_v5_original_ss_programs = _ss_programs

def _ss_programs(pre):
    result=[]
    old = """#pragma unroll
        for (int k = 0; k < 4; ++k) wf[k] = *reinterpret_cast<const float4*>((NT == 1 ? reinterpret_cast<const float*>(stages + NS * STAGE) : P.nw1) + k * 1024 + tid * 4);
"""
    for names,source,options in _nrun_v5_original_ss_programs(pre):
        if 'moe_4_2_1_4_1' in names:
            assert source.count(old)==2
            source=source.replace(old,'      if (ns > 0) {\n'+old+'      }\n',1)
        result.append((names,source,options))
    return result


_nrun_micro1_ss_base = _ss_programs
_nrun_micro1_counter_patches = [('    for (int i = blockIdx.x * (EARLY ? 256 : (int)blockDim.x) + tid; i < 8192 + 256; i += (int)gridDim.x * (EARLY ? 256 : (int)blockDim.x)) OB[i] = 0;\n    if (!FT_PARV && (EARLY ? tid == 32 : (warp == 9 && lane == 0))) {  // (the signaler, idle until the first item ends; warp 1 with the early start)\n      if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - par);\n      FTS(34);\n    }\n', '    for (int i = blockIdx.x * (EARLY ? 256 : (int)blockDim.x) + tid; i < 8192 + 256; i += (int)gridDim.x * (EARLY ? 256 : (int)blockDim.x)) OB[i] = 0;\n    if (!FT_PARV && (EARLY ? tid == 32 : (warp == 9 && lane == 0))) {  // (the signaler, idle until the first item ends; warp 1 with the early start)\n      if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) {\n        atomicExch(P.ctr + PAR_WORD, 1 - par);\n#ifdef MOE_E2_KRS\n        if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV && !FT_PARDV)\n          atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]);\n#endif\n      }\n      FTS(34);\n    }\n'), ('#ifdef MOE_E2_KRS\n    if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV) {  // (v891: the last CTA to start flips the (4,1,1) buffer parity)\n      if (!FT_PARV && (EARLY ? tid == 33 : (warp == 9 && lane == 1))) {\n        if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]);\n      }\n', '#ifdef MOE_E2_KRS\n    if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV) {  // (v891: the last CTA to start flips the (4,1,1) buffer parity)\n      if (FT_PARDV && !FT_PARV && (EARLY ? tid == 33 : (warp == 9 && lane == 1))) {\n        if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]);\n      }\n'), ("      // (WP-FAST MOE_FT_PAR) this CTA's start counted and the last CTA's parity flips, here instead of in the routing\n      // (the routing barrier waited for these atomics' round trip); scal[14] / scal[11] were set during the routing\n      if (lane == 0) { if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD, 1 - scal[14]); FTS(34); }\n#ifdef MOE_E2_KRS\n      if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV) {\n        if (lane == 1) { if (atomicAdd(CB + 7, 1) == (int)gridDim.x - 1) atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]); }\n      }\n#endif\n    }\n#endif\n", "      // (WP-FAST MOE_FT_PAR) this CTA's start counted and the last CTA's parity flips, here instead of in the routing\n      // (the routing barrier waited for these atomics' round trip); scal[14] / scal[11] were set during the routing\n      if (lane == 0) {\n        if (atomicAdd(CB + 6, 1) == (int)gridDim.x - 1) {\n          atomicExch(P.ctr + PAR_WORD, 1 - scal[14]);\n#ifdef MOE_E2_KRS\n          if constexpr (MOE_E2_KRSV && !MOE_E2_KRS_NORV)\n            atomicExch(P.ctr + PAR_WORD + 1, 1 - scal[11]);\n#endif\n        }\n        FTS(34);\n      }\n    }\n#endif\n")]

def _ss_programs(pre):
    target = _name(_kernel_cfg(16))
    result = []
    for names, source, options in _nrun_micro1_ss_base(pre):
        if target in names:
            assert names == [target]
            for old, new in _nrun_micro1_counter_patches:
                assert source.count(old) == 1
                source = source.replace(old, new)
        result.append((names, source, options))
    return result


_nrun_srcmap_ss_base = _ss_programs

def _nrun_srcmap_source(source):
    for count in ('np','ns'):
        old = f'const int src = lane < {count} ? (int)__fns(vm, 0, lane + 1) : 0;'
        assert source.count(old) == 2
        new = f"""const int src_rank = __popc(vm & ((1u << lane) - 1u));
      const u32 src_map = __reduce_or_sync(0xffffffffu,
          ((vm >> lane) & 1u) ? (u32)lane << (3 * src_rank) : 0u);
      const int src = lane < {count} ? (int)((src_map >> (3 * lane)) & 7u) : 0;"""
        source = source.replace(old,new)
    return source

def _ss_programs(pre):
    target16 = _name(_kernel_cfg(16))
    result = []
    for names, source, options in _nrun_srcmap_ss_base(pre):
        if target16 in names:
            assert names == [target16]
            source = _nrun_srcmap_source(source)
        result.append((names, source, options))
    for bs in (128,256):
        cfg = _kernel_cfg(bs)
        result.append(([_name(cfg)], _nrun_srcmap_source(pre) + 'INST(%d,%d,%d,%d,%d)\n' % tuple(cfg), []))
    return result


# NB1: exact static 8-bit routing-mask to packed 3-bit source-slot map.
_nb1_lut_ss_base = _ss_programs
_nb1_lut_decl = '__device__ __constant__ __align__(128) u32 nb1_srcmap_lut[256] = {\n  0x00000000u, 0x00000000u, 0x00000001u, 0x00000008u, 0x00000002u, 0x00000010u, 0x00000011u, 0x00000088u,\n  0x00000003u, 0x00000018u, 0x00000019u, 0x000000c8u, 0x0000001au, 0x000000d0u, 0x000000d1u, 0x00000688u,\n  0x00000004u, 0x00000020u, 0x00000021u, 0x00000108u, 0x00000022u, 0x00000110u, 0x00000111u, 0x00000888u,\n  0x00000023u, 0x00000118u, 0x00000119u, 0x000008c8u, 0x0000011au, 0x000008d0u, 0x000008d1u, 0x00004688u,\n  0x00000005u, 0x00000028u, 0x00000029u, 0x00000148u, 0x0000002au, 0x00000150u, 0x00000151u, 0x00000a88u,\n  0x0000002bu, 0x00000158u, 0x00000159u, 0x00000ac8u, 0x0000015au, 0x00000ad0u, 0x00000ad1u, 0x00005688u,\n  0x0000002cu, 0x00000160u, 0x00000161u, 0x00000b08u, 0x00000162u, 0x00000b10u, 0x00000b11u, 0x00005888u,\n  0x00000163u, 0x00000b18u, 0x00000b19u, 0x000058c8u, 0x00000b1au, 0x000058d0u, 0x000058d1u, 0x0002c688u,\n  0x00000006u, 0x00000030u, 0x00000031u, 0x00000188u, 0x00000032u, 0x00000190u, 0x00000191u, 0x00000c88u,\n  0x00000033u, 0x00000198u, 0x00000199u, 0x00000cc8u, 0x0000019au, 0x00000cd0u, 0x00000cd1u, 0x00006688u,\n  0x00000034u, 0x000001a0u, 0x000001a1u, 0x00000d08u, 0x000001a2u, 0x00000d10u, 0x00000d11u, 0x00006888u,\n  0x000001a3u, 0x00000d18u, 0x00000d19u, 0x000068c8u, 0x00000d1au, 0x000068d0u, 0x000068d1u, 0x00034688u,\n  0x00000035u, 0x000001a8u, 0x000001a9u, 0x00000d48u, 0x000001aau, 0x00000d50u, 0x00000d51u, 0x00006a88u,\n  0x000001abu, 0x00000d58u, 0x00000d59u, 0x00006ac8u, 0x00000d5au, 0x00006ad0u, 0x00006ad1u, 0x00035688u,\n  0x000001acu, 0x00000d60u, 0x00000d61u, 0x00006b08u, 0x00000d62u, 0x00006b10u, 0x00006b11u, 0x00035888u,\n  0x00000d63u, 0x00006b18u, 0x00006b19u, 0x000358c8u, 0x00006b1au, 0x000358d0u, 0x000358d1u, 0x001ac688u,\n  0x00000007u, 0x00000038u, 0x00000039u, 0x000001c8u, 0x0000003au, 0x000001d0u, 0x000001d1u, 0x00000e88u,\n  0x0000003bu, 0x000001d8u, 0x000001d9u, 0x00000ec8u, 0x000001dau, 0x00000ed0u, 0x00000ed1u, 0x00007688u,\n  0x0000003cu, 0x000001e0u, 0x000001e1u, 0x00000f08u, 0x000001e2u, 0x00000f10u, 0x00000f11u, 0x00007888u,\n  0x000001e3u, 0x00000f18u, 0x00000f19u, 0x000078c8u, 0x00000f1au, 0x000078d0u, 0x000078d1u, 0x0003c688u,\n  0x0000003du, 0x000001e8u, 0x000001e9u, 0x00000f48u, 0x000001eau, 0x00000f50u, 0x00000f51u, 0x00007a88u,\n  0x000001ebu, 0x00000f58u, 0x00000f59u, 0x00007ac8u, 0x00000f5au, 0x00007ad0u, 0x00007ad1u, 0x0003d688u,\n  0x000001ecu, 0x00000f60u, 0x00000f61u, 0x00007b08u, 0x00000f62u, 0x00007b10u, 0x00007b11u, 0x0003d888u,\n  0x00000f63u, 0x00007b18u, 0x00007b19u, 0x0003d8c8u, 0x00007b1au, 0x0003d8d0u, 0x0003d8d1u, 0x001ec688u,\n  0x0000003eu, 0x000001f0u, 0x000001f1u, 0x00000f88u, 0x000001f2u, 0x00000f90u, 0x00000f91u, 0x00007c88u,\n  0x000001f3u, 0x00000f98u, 0x00000f99u, 0x00007cc8u, 0x00000f9au, 0x00007cd0u, 0x00007cd1u, 0x0003e688u,\n  0x000001f4u, 0x00000fa0u, 0x00000fa1u, 0x00007d08u, 0x00000fa2u, 0x00007d10u, 0x00007d11u, 0x0003e888u,\n  0x00000fa3u, 0x00007d18u, 0x00007d19u, 0x0003e8c8u, 0x00007d1au, 0x0003e8d0u, 0x0003e8d1u, 0x001f4688u,\n  0x000001f5u, 0x00000fa8u, 0x00000fa9u, 0x00007d48u, 0x00000faau, 0x00007d50u, 0x00007d51u, 0x0003ea88u,\n  0x00000fabu, 0x00007d58u, 0x00007d59u, 0x0003eac8u, 0x00007d5au, 0x0003ead0u, 0x0003ead1u, 0x001f5688u,\n  0x00000facu, 0x00007d60u, 0x00007d61u, 0x0003eb08u, 0x00007d62u, 0x0003eb10u, 0x0003eb11u, 0x001f5888u,\n  0x00007d63u, 0x0003eb18u, 0x0003eb19u, 0x001f58c8u, 0x0003eb1au, 0x001f58d0u, 0x001f58d1u, 0x00fac688u,\n};\n'

def _nb1_lut_source(source):
    anchor = 'typedef unsigned int u32;\n'
    assert source.count(anchor) == 1
    source = source.replace(anchor, anchor + _nb1_lut_decl, 1)
    for count in ('np','ns'):
        old = f'const int src = lane < {count} ? (int)__fns(vm, 0, lane + 1) : 0;'
        assert source.count(old) == 2
        new = f'''const u32 src_map = nb1_srcmap_lut[vm];
      const int src = lane < {count} ? (int)((src_map >> (3 * lane)) & 7u) : 0;'''
        source = source.replace(old, new)
    return source

def _ss_programs(pre):
    configs = [_kernel_cfg(bs) for bs in (8,)]
    targets = {_name(cfg): cfg for cfg in configs}
    found = set()
    result = []
    for names, source, options in _nb1_lut_ss_base(pre):
        changed = [name for name in names if name in targets]
        kept = [name for name in names if name not in targets]
        if kept:
            result.append((kept, source, options))
        if changed:
            result.append((changed, _nb1_lut_source(source), options))
            found.update(changed)
    for name, cfg in targets.items():
        if name not in found:
            result.append(([name], _nb1_lut_source(pre) + 'INST(%d,%d,%d,%d,%d)\n' % tuple(cfg), []))
    return result
